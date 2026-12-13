"""Evaluate/adapt DINOv3 NYUv2 depth checkpoints on local NYUDepth2-C.

The adaptation losses operate on the 256-channel pre-decoding depth-bin logits.
Depth maps are decoded only for metric computation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from tasks.depth.eata_fisher import ewc_loss, load_eata_fisher
from tta_library.spa import (
    gaussian_noise_view,
    low_frequency_mask_view,
    metric_depth_l1_loss,
)

NORM_TYPES = (nn.BatchNorm2d, nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm)
DEFAULT_CORRUPTIONS = (
    "brightness",
    "dark",
    "contrast",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "elastic_transform",
    "color_quant",
    "gaussian_noise",
    "impulse_noise",
    "shot_noise",
    "iso_noise",
    "pixelate",
    "jpeg_compression",
)


def parse_csv(value: str, *, allowed: Iterable[str] | None = None) -> list[str]:
    if value == "all":
        if allowed is None:
            raise ValueError("'all' requires an allowed list")
        return list(allowed)
    out = [part.strip() for part in value.split(",") if part.strip()]
    if allowed is not None:
        unknown = sorted(set(out) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown values: {unknown}; allowed={list(allowed)}")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dinov3-repo", type=Path, default=Path("external/dinov3"))
    parser.add_argument("--backbone", default="dinov3_vitb16")
    parser.add_argument(
        "--backbone-weights",
        type=Path,
        default=Path("checkpoints/pretrained/dinov3_vitb16_pretrain.pth"),
    )
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--nyu-root", type=Path, default=Path("data/NYU"))
    parser.add_argument("--nyuc-root", type=Path, default=Path("data/nyudepth2-c"))
    parser.add_argument("--index-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=["no_adapt", "tent", "eata", "eata_fisher_fallback", "sar", "sar_fallback", "kl", "spa"],
        required=True,
    )
    parser.add_argument(
        "--kl-independent-drop-path",
        "--consistency-independent-drop-path",
        dest="kl_independent_drop_path",
        action="store_true",
        help="use independent Bernoulli sample drop so stochastic depth remains active at batch size one",
    )
    parser.add_argument(
        "--consistency-anchor-mode",
        choices=["full", "stochastic"],
        default="full",
        help="anchor path used by KL; full preserves the main-table FATE protocol",
    )
    parser.add_argument(
        "--consistency-anchor-requires-grad",
        action="store_true",
        help="allow gradients through the anchor branch; default preserves stop-gradient",
    )
    parser.add_argument(
        "--kl-direction",
        choices=("teacher_to_student", "student_to_teacher"),
        default="teacher_to_student",
    )
    parser.add_argument("--corruptions", default="all")
    parser.add_argument("--severities", default="5")
    parser.add_argument("--max-samples-per-domain", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--episodic", action="store_true")
    parser.add_argument("--eata-margin", type=float, default=-1.0)
    parser.add_argument("--eata-d-margin", type=float, default=0.05)
    parser.add_argument("--eata-fisher-path", type=Path, default=None)
    parser.add_argument("--fisher-alpha", type=float, default=2000.0)
    parser.add_argument("--sar-margin", type=float, default=-1.0)
    parser.add_argument("--sar-rho", type=float, default=0.05)
    parser.add_argument("--sar-reset-threshold", type=float, default=0.2)
    parser.add_argument("--spa-alpha", type=float, default=0.2)
    parser.add_argument("--spa-mask-ratio", type=float, default=0.2)
    parser.add_argument("--spa-gamma", type=float, default=0.1)
    parser.add_argument("--spa-regression-weight", type=float, default=0.01)
    parser.add_argument("--eval-log-interval", type=int, default=500)
    parser.add_argument("--no-save-per-sample", action="store_true")
    return parser.parse_args()


def setup_dinov3(args: argparse.Namespace):
    repo = args.dinov3_repo.resolve()
    sys.path.insert(0, str(repo))
    from dinov3.eval.depth.config import DepthConfig

    config_path = args.config or (repo / "dinov3/eval/depth/configs/config-nyu.yaml")
    base_config = OmegaConf.load(config_path)
    structured_config = OmegaConf.structured(DepthConfig)
    cfg = OmegaConf.to_object(
        OmegaConf.merge(
            structured_config,
            base_config,
            OmegaConf.create(
                {
                    "model": {"dino_hub": args.backbone},
                    "datasets": {"root": str(args.nyu_root), "test": "NYU:split=VAL"},
                    "load_from": str(args.source_checkpoint),
                    "output_dir": str(args.output_dir),
                    "model_dtype": None,
                    "eval": {"use_tta": False},
                    "n_gpus": 1,
                    "bs": args.batch_size,
                    "seed": args.seed,
                }
            ),
        )
    )
    return cfg


def load_depther(args: argparse.Namespace, cfg):
    from dinov3.eval.depth.models import (
        BackboneLayersSet,
        DecoderConfig,
        make_depther_from_config,
    )

    if not os.getenv("FATE_PREPARED") and not args.backbone_weights.is_file():
        raise FileNotFoundError(args.backbone_weights)
    if not args.source_checkpoint.is_file():
        raise FileNotFoundError(args.source_checkpoint)
    checkpoint = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    checkpoint_state = checkpoint.get("model", checkpoint)
    conv_weight = checkpoint_state.get("decoder.conv_depth.weight")
    if conv_weight is None:
        conv_weight = checkpoint_state.get("conv_depth.weight")
    if conv_weight is None:
        raise RuntimeError("Source checkpoint does not contain decoder.conv_depth.weight")
    backbone_out_layers = "LAST" if int(conv_weight.shape[1]) == 768 else "FOUR_EVEN_INTERVALS"
    norm_prefix = "decoder.batchnorm_layer."
    norm_keys = {key[len(norm_prefix) :] for key in checkpoint_state if key.startswith(norm_prefix)}
    if not norm_keys:
        norm_prefix = "batchnorm_layer."
        norm_keys = {key[len(norm_prefix) :] for key in checkpoint_state if key.startswith(norm_prefix)}
    if "running_mean" in norm_keys or "running_var" in norm_keys:
        decoder_norm = "syncbn"
    elif "weight" in norm_keys or "bias" in norm_keys:
        decoder_norm = "groupnorm"
    else:
        decoder_norm = "identity"

    backbone = torch.hub.load(
        str(args.dinov3_repo.resolve()),
        args.backbone,
        source="local",
        pretrained=not bool(os.getenv("FATE_PREPARED")),
        weights=str(args.backbone_weights.resolve()),
        drop_path_rate=args.drop_path_rate,
    )
    decoder = DecoderConfig(
        min_depth=cfg.decoder_head.min_depth,
        max_depth=cfg.decoder_head.max_depth,
        bins_strategy=cfg.decoder_head.bins_strategy,
        norm_strategy=cfg.decoder_head.norm_strategy,
        backbone_out_layers=BackboneLayersSet(backbone_out_layers),
        type="linear",
        n_output_channels=256,
        use_batchnorm=decoder_norm == "syncbn",
        use_cls_token=False,
    )
    depther = make_depther_from_config(
        backbone=backbone,
        config=decoder,
        checkpoint_path=None,
        autocast_dtype=torch.float32,
        freeze_backbone=False,
    )
    if decoder_norm == "groupnorm":
        channels = int(depther.decoder.channels)
        groups = min(32, channels)
        while channels % groups:
            groups -= 1
        depther.decoder.batchnorm_layer = nn.GroupNorm(groups, channels)
    if any(key.startswith("encoder.") or key.startswith("decoder.") for key in checkpoint_state):
        depther.load_state_dict(checkpoint_state, strict=True)
    else:
        depther.decoder.load_state_dict(checkpoint_state, strict=True)
    depther._exploratory_decoder_config = {
        "backbone_out_layers": backbone_out_layers,
        "decoder_norm": decoder_norm,
        "checkpoint_conv_in_channels": int(conv_weight.shape[1]),
    }
    depther.cuda()
    return depther


class NYUCDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], nyu_root: Path, nyuc_root: Path):
        self.rows = rows
        self.nyu_root = nyu_root
        self.nyuc_root = nyuc_root
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(self.nyuc_root / row["image_rel"]).convert("RGB")
        depth = Image.open(self.nyu_root / row["depth_rel"])
        image_tensor = self.normalize(self.to_tensor(image))
        depth_array = np.asarray(depth, dtype=np.float32) / 1000.0
        depth_tensor = torch.from_numpy(depth_array).unsqueeze(0)
        return image_tensor, depth_tensor, idx


def load_index(
    index_path: Path, corruptions: list[str], severities: list[int], max_samples_per_domain: int
) -> dict[tuple[str, int], list[dict[str, str]]]:
    by_domain: dict[tuple[str, int], list[dict[str, str]]] = {
        (c, s): [] for c in corruptions for s in severities
    }
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            corruption = row["corruption"]
            severity = int(row["severity"])
            key = (corruption, severity)
            if key not in by_domain:
                continue
            if max_samples_per_domain and len(by_domain[key]) >= max_samples_per_domain:
                continue
            by_domain[key].append(row)
    missing = [f"{c}/{s}" for (c, s), rows in by_domain.items() if not rows]
    if missing:
        raise RuntimeError(f"No rows found for domains: {missing}")
    return by_domain


def forward_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    with model.autocast_ctx():
        feats = model.encoder(images)
        logits = model.decoder(feats)
    return logits.float()


def logits_to_depth(model: nn.Module, logits: torch.Tensor) -> torch.Tensor:
    with model.autocast_ctx():
        return model.features_to_depth(logits).float()


def depth_probabilities(logits: torch.Tensor) -> torch.Tensor:
    weights = F.relu(logits) + 0.1
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)


def entropy_map(logits: torch.Tensor) -> torch.Tensor:
    probs = depth_probabilities(logits).clamp_min(1e-8)
    return -(probs * probs.log()).sum(dim=1)


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    return entropy_map(logits).mean()


def sample_entropy(logits: torch.Tensor) -> torch.Tensor:
    return entropy_map(logits).flatten(1).mean(dim=1)


def pixel_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    detach_target: bool = True,
) -> torch.Tensor:
    student_probs = depth_probabilities(student_logits)
    teacher_probs = depth_probabilities(teacher_logits)
    if detach_target:
        teacher_probs = teacher_probs.detach()
    return (
        F.kl_div(
            student_probs.clamp_min(1e-8).log(),
            teacher_probs,
            reduction="none",
        )
        .sum(dim=1)
        .mean()
    )


def pixel_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    detach_target: bool = True,
) -> torch.Tensor:
    student_probs = depth_probabilities(student_logits)
    student_log_probs = student_probs.clamp_min(1e-8).log()
    teacher_log_probs = depth_probabilities(teacher_logits).clamp_min(1e-8).log()
    if detach_target:
        teacher_log_probs = teacher_log_probs.detach()
    return (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=1).mean()


def collect_norm_affine_params(model: nn.Module, method: str):
    params = []
    names = []
    for module_name, module in model.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in ("weight", "bias"):
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError(f"No norm affine parameters found for {method}")
    return params, names


def configure_adaptation_model(model: nn.Module, method: str):
    model.eval()
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, NORM_TYPES):
            module.requires_grad_(True)
    params, names = collect_norm_affine_params(model, method)
    return params, names


def keep_batchnorm_eval(model: nn.Module):
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()


def enable_independent_sample_drop(model: nn.Module) -> int:
    enabled = 0
    for module in model.modules():
        if hasattr(module, "independent_sample_drop"):
            module.independent_sample_drop = True
            enabled += 1
    if enabled == 0:
        raise RuntimeError(
            "No DINOv3 blocks support independent sample drop. "
            "Use the local DINOv3 implementation with independent_sample_drop support."
        )
    return enabled


class SAMLite(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        if rho < 0:
            raise ValueError("rho must be non-negative")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for param in group["params"]:
                if param.grad is None:
                    continue
                self.state[param]["old_p"] = param.data.clone()
                perturb = (torch.pow(param, 2) if group["adaptive"] else 1.0) * param.grad * scale.to(param)
                param.add_(perturb)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False, step=True):
        for group in self.param_groups:
            for param in group["params"]:
                if "old_p" in self.state[param]:
                    param.data = self.state[param].pop("old_p")
        if step:
            self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        terms = [
            ((torch.abs(param) if group["adaptive"] else 1.0) * param.grad).norm(p=2).to(shared_device)
            for group in self.param_groups
            for param in group["params"]
            if param.grad is not None
        ]
        if not terms:
            return torch.tensor(0.0, device=shared_device)
        return torch.norm(torch.stack(terms), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


class DepthAdapter:
    def __init__(self, model: nn.Module, method: str, args: argparse.Namespace):
        self.model = model
        self.method = method
        self.args = args
        self.source_state = copy.deepcopy(model.state_dict())
        self.optimizer = None
        self.optimizer_state = None
        self.current_probs = None
        self.sar_ema = None
        self.param_names: list[str] = []
        self.params: list[nn.Parameter] = []
        self.losses: list[float] = []
        self.grad_norms: list[float] = []
        self.update_norms: list[float] = []
        self.num_selected = 0
        self.num_reliable = 0
        self.num_used = 0
        self.sar_first_steps = 0
        self.sar_second_steps = 0
        self.sar_restores = 0
        self.sar_resets = 0
        self.sar_first_fallbacks = 0
        self.sar_second_fallbacks = 0
        self.eata_fallback_batches = 0
        self.eata_fallback_samples = 0
        self.entropy_losses: list[float] = []
        self.ewc_losses: list[float] = []
        self.fishers: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        self.fisher_metadata: dict[str, Any] | None = None
        self.configure()

    def _snapshot_params(self) -> list[torch.Tensor]:
        return [param.detach().clone() for param in self.params]

    def _grad_norm(self, device: torch.device) -> torch.Tensor:
        grad_sq = sum(
            (param.grad.detach().float().square().sum() for param in self.params if param.grad is not None),
            torch.zeros((), device=device),
        )
        return grad_sq.sqrt()

    def _update_norm(self, before: list[torch.Tensor], device: torch.device) -> torch.Tensor:
        with torch.no_grad():
            update_sq = sum(
                ((param - old).float().square().sum() for param, old in zip(self.params, before)),
                torch.zeros((), device=device),
            )
        return update_sq.sqrt()

    def _record_update(
        self,
        loss: torch.Tensor,
        grad_norm: torch.Tensor,
        update_norm: torch.Tensor,
    ) -> None:
        self.losses.append(float(loss.detach().item()))
        self.grad_norms.append(float(grad_norm.detach().item()))
        self.update_norms.append(float(update_norm.detach().item()))

    def configure(self):
        self.model.load_state_dict(self.source_state, strict=True)
        self.current_probs = None
        self.sar_ema = None
        if self.method == "no_adapt":
            self.model.eval()
            self.model.requires_grad_(False)
            self.optimizer = None
            self.optimizer_state = None
            self.param_names = []
            return
        params, names = configure_adaptation_model(self.model, self.method)
        self.params = params
        if self.method == "kl" and getattr(self.args, "kl_independent_drop_path", False):
            enabled = enable_independent_sample_drop(self.model)
            print(f"Enabled independent sample drop in {enabled} DINOv3 blocks", flush=True)
        if self.method in {"sar", "sar_fallback"}:
            self.optimizer = SAMLite(
                params, torch.optim.SGD, lr=self.args.lr, momentum=0.9, rho=self.args.sar_rho
            )
        else:
            self.optimizer = torch.optim.SGD(params, lr=self.args.lr, momentum=0.9)
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.param_names = names
        if self.method == "eata_fisher_fallback":
            if self.args.eata_fisher_path is None:
                raise RuntimeError("--eata-fisher-path is required for eata_fisher_fallback")
            self.fishers, self.fisher_metadata = load_eata_fisher(
                self.args.eata_fisher_path,
                self.model,
                self.param_names,
                expected_source_checkpoint=self.args.source_checkpoint,
            )

    def reset_domain(self):
        self.model.load_state_dict(self.source_state, strict=True)
        self.current_probs = None
        self.sar_ema = None
        if self.optimizer is not None and self.optimizer_state is not None:
            self.optimizer.load_state_dict(self.optimizer_state)
        if self.method == "no_adapt":
            self.model.eval()
        else:
            configure_adaptation_model(self.model, self.method)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.method == "no_adapt":
            self.model.eval()
            with torch.no_grad():
                return forward_logits(self.model, images)
        if self.args.episodic:
            self.reset_domain()
        out = None
        for _ in range(self.args.steps):
            if self.method == "tent":
                out = self._tent_step(images)
            elif self.method == "eata":
                out = self._eata_step(images)
            elif self.method == "eata_fisher_fallback":
                out = self._eata_fisher_fallback_step(images)
            elif self.method == "sar":
                out = self._sar_step(images)
            elif self.method == "sar_fallback":
                out = self._sar_fallback_step(images)
            elif self.method == "kl":
                out = self._kl_step(images)
            elif self.method == "spa":
                out = self._spa_step(images)
            else:
                raise ValueError(self.method)
        assert out is not None
        return out

    @torch.enable_grad()
    def _tent_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        logits = forward_logits(self.model, images)
        loss = entropy_loss(logits)
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(logits.shape[0])
        self.num_used += int(logits.shape[0])
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before, images.device)
        self.optimizer.zero_grad(set_to_none=True)
        self._record_update(loss, grad_norm, update_norm)
        return logits.detach()

    @torch.enable_grad()
    def _eata_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        logits = forward_logits(self.model, images)
        sample_ent = sample_entropy(logits)
        margin = self.args.eata_margin if self.args.eata_margin > 0 else 0.4 * math.log(logits.shape[1])
        reliable = sample_ent < margin
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(reliable.sum().item())
        probs = depth_probabilities(logits).mean(dim=(2, 3))
        selected_ent = sample_ent[reliable]
        selected_probs = probs[reliable]
        if self.current_probs is not None and selected_probs.numel() > 0:
            cosine = F.cosine_similarity(self.current_probs.unsqueeze(0), selected_probs, dim=1)
            nonredundant = torch.abs(cosine) < self.args.eata_d_margin
            selected_ent = selected_ent[nonredundant]
            selected_probs = selected_probs[nonredundant]
        if selected_probs.numel() > 0:
            with torch.no_grad():
                batch_prob = selected_probs.mean(dim=0)
                if self.current_probs is None:
                    self.current_probs = batch_prob.detach()
                else:
                    self.current_probs = 0.9 * self.current_probs + 0.1 * batch_prob.detach()
        if selected_ent.numel() > 0:
            self.num_used += int(selected_ent.numel())
            coeff = 1.0 / torch.exp(selected_ent.detach() - margin)
            loss = (selected_ent * coeff).mean()
            before = self._snapshot_params()
            loss.backward()
            grad_norm = self._grad_norm(images.device)
            self.optimizer.step()
            update_norm = self._update_norm(before, images.device)
            self._record_update(loss, grad_norm, update_norm)
        self.optimizer.zero_grad(set_to_none=True)
        return logits.detach()

    @torch.enable_grad()
    def _eata_fisher_fallback_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None and self.fishers is not None
        self.model.eval()
        logits = forward_logits(self.model, images)
        sample_ent = sample_entropy(logits)
        margin = self.args.eata_margin if self.args.eata_margin > 0 else 0.4 * math.log(logits.shape[1])
        reliable = sample_ent < margin
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(reliable.sum().item())
        probs = depth_probabilities(logits).mean(dim=(2, 3))
        selected_ent = sample_ent[reliable]
        selected_probs = probs[reliable]
        if self.current_probs is not None and selected_probs.numel() > 0:
            cosine = F.cosine_similarity(self.current_probs.unsqueeze(0), selected_probs, dim=1)
            nonredundant = torch.abs(cosine) < self.args.eata_d_margin
            selected_ent = selected_ent[nonredundant]
            selected_probs = selected_probs[nonredundant]
        if selected_ent.numel() == 0:
            selected_ent = sample_ent
            selected_probs = probs
            self.eata_fallback_batches += 1
            self.eata_fallback_samples += int(logits.shape[0])
        with torch.no_grad():
            batch_prob = selected_probs.mean(dim=0)
            self.current_probs = (
                batch_prob.detach()
                if self.current_probs is None
                else 0.9 * self.current_probs + 0.1 * batch_prob.detach()
            )
        self.num_used += int(selected_ent.numel())
        coeff = 1.0 / torch.exp(selected_ent.detach() - margin)
        entropy_term = (selected_ent * coeff).mean()
        ewc_term = ewc_loss(self.model, self.fishers, self.args.fisher_alpha)
        loss = entropy_term + ewc_term
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before, images.device)
        self.optimizer.zero_grad(set_to_none=True)
        self.entropy_losses.append(float(entropy_term.detach().item()))
        self.ewc_losses.append(float(ewc_term.detach().item()))
        self._record_update(loss, grad_norm, update_norm)
        return logits.detach()

    @torch.enable_grad()
    def _sar_step(self, images: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.optimizer, SAMLite)
        self.model.eval()
        logits = forward_logits(self.model, images)
        margin = self.args.sar_margin if self.args.sar_margin > 0 else 0.4 * math.log(logits.shape[1])
        ent = sample_entropy(logits)
        reliable = ent < margin
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(reliable.sum().item())
        if not reliable.any():
            self.optimizer.zero_grad(set_to_none=True)
            return logits.detach()
        before = self._snapshot_params()
        loss = ent[reliable].mean()
        loss.backward()
        self.sar_first_steps += 1
        self.optimizer.first_step(zero_grad=True)

        logits_second = forward_logits(self.model, images)
        ent_second = sample_entropy(logits_second)[reliable]
        reliable_second = ent_second < margin
        if reliable_second.any():
            loss_second = ent_second[reliable_second].mean()
            self.num_used += int(reliable_second.sum().item())
            with torch.no_grad():
                val = float(loss_second.detach().item())
                self.sar_ema = val if self.sar_ema is None else 0.9 * self.sar_ema + 0.1 * val
            loss_second.backward()
            grad_norm = self._grad_norm(images.device)
            self.optimizer.second_step(zero_grad=True, step=True)
            self.sar_second_steps += 1
            self.sar_restores += 1
            update_norm = self._update_norm(before, images.device)
            self._record_update(loss_second, grad_norm, update_norm)
        else:
            self.optimizer.second_step(zero_grad=True, step=False)
            self.sar_restores += 1
        if any("old_p" in self.optimizer.state[param] for param in self.params):
            raise RuntimeError("SAR failed to restore perturbed parameters")
        if self.sar_ema is not None and self.sar_ema < self.args.sar_reset_threshold:
            self.sar_resets += 1
            self.reset_domain()
        return logits.detach()

    @torch.enable_grad()
    def _sar_fallback_step(self, images: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.optimizer, SAMLite)
        self.model.eval()
        logits = forward_logits(self.model, images)
        margin = self.args.sar_margin if self.args.sar_margin > 0 else 0.4 * math.log(logits.shape[1])
        entropy = sample_entropy(logits)
        reliable = entropy < margin
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(reliable.sum().item())
        first_mask = reliable
        if not first_mask.any():
            first_mask = torch.ones_like(reliable, dtype=torch.bool)
            self.sar_first_fallbacks += 1
        before = self._snapshot_params()
        entropy[first_mask].mean().backward()
        self.sar_first_steps += 1
        self.optimizer.first_step(zero_grad=True)

        second_logits = forward_logits(self.model, images)
        second_entropy = sample_entropy(second_logits)[first_mask]
        second_reliable = second_entropy < margin
        if not second_reliable.any():
            second_reliable = torch.ones_like(second_entropy, dtype=torch.bool)
            self.sar_second_fallbacks += 1
        second_loss = second_entropy[second_reliable].mean()
        self.num_used += int(second_reliable.sum().item())
        value = float(second_loss.detach().item())
        self.sar_ema = value if self.sar_ema is None else 0.9 * self.sar_ema + 0.1 * value
        second_loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.second_step(zero_grad=True, step=True)
        self.sar_second_steps += 1
        self.sar_restores += 1
        update_norm = self._update_norm(before, images.device)
        self._record_update(second_loss, grad_norm, update_norm)
        if any("old_p" in self.optimizer.state[param] for param in self.params):
            raise RuntimeError("SAR fallback failed to restore perturbed parameters")
        if self.sar_ema < self.args.sar_reset_threshold:
            self.sar_resets += 1
            self.reset_domain()
        return logits.detach()

    @torch.enable_grad()
    # Equation (4) compares depth-bin probabilities before metric decoding.
    def _kl_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        stopgrad_anchor = not self.args.consistency_anchor_requires_grad
        if self.args.consistency_anchor_mode == "full":
            if stopgrad_anchor:
                with torch.no_grad():
                    anchor_logits = forward_logits(self.model, images)
            else:
                anchor_logits = forward_logits(self.model, images)
            prediction_logits = anchor_logits
        elif self.args.consistency_anchor_mode == "stochastic":
            with torch.no_grad():
                prediction_logits = forward_logits(self.model, images)
            self.model.train()
            keep_batchnorm_eval(self.model)
            if stopgrad_anchor:
                with torch.no_grad():
                    anchor_logits = forward_logits(self.model, images)
            else:
                anchor_logits = forward_logits(self.model, images)
        else:
            raise ValueError(f"Unknown consistency anchor mode: {self.args.consistency_anchor_mode}")
        before = self._snapshot_params()
        self.model.train()
        keep_batchnorm_eval(self.model)
        student_logits = forward_logits(self.model, images)
        if self.args.kl_direction == "teacher_to_student":
            loss = pixel_kl(student_logits, anchor_logits, detach_target=stopgrad_anchor)
        else:
            loss = pixel_reverse_kl(student_logits, anchor_logits, detach_target=stopgrad_anchor)
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before, images.device)
        self.optimizer.zero_grad(set_to_none=True)
        self._record_update(loss, grad_norm, update_norm)
        return prediction_logits.detach()

    @torch.enable_grad()
    def _spa_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        with torch.no_grad():
            teacher_logits = forward_logits(self.model, images)
            teacher_depth = logits_to_depth(self.model, teacher_logits)
        weak_inputs = (
            low_frequency_mask_view(images, alpha=self.args.spa_alpha, mask_ratio=self.args.spa_mask_ratio),
            gaussian_noise_view(images, gamma=self.args.spa_gamma),
        )
        losses = []
        for weak_images in weak_inputs:
            weak_logits = forward_logits(self.model, weak_images)
            weak_depth = logits_to_depth(self.model, weak_logits)
            losses.append(
                metric_depth_l1_loss(
                    weak_depth,
                    teacher_depth,
                    weight=self.args.spa_regression_weight,
                )
            )
        loss = torch.stack(losses).sum()
        before = self._snapshot_params()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before, images.device)
        self.optimizer.zero_grad(set_to_none=True)
        count = int(images.shape[0])
        self.num_selected += count
        self.num_reliable += count
        self.num_used += count
        self._record_update(loss, grad_norm, update_norm)
        return teacher_logits.detach()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "num_updates": len(self.losses),
            "mean_adaptation_loss": float(np.mean(self.losses)) if self.losses else None,
            "mean_soft_kl": float(np.mean(self.losses)) if self.losses and self.method == "kl" else None,
            "mean_spa_metric_depth_l1": float(np.mean(self.losses))
            if self.losses and self.method == "spa"
            else None,
            "mean_grad_norm": float(np.mean(self.grad_norms)) if self.grad_norms else None,
            "mean_update_norm": float(np.mean(self.update_norms)) if self.update_norms else None,
            "num_selected": self.num_selected,
            "num_reliable": self.num_reliable,
            "num_used": self.num_used,
            "sar_first_steps": self.sar_first_steps,
            "sar_second_steps": self.sar_second_steps,
            "sar_restores": self.sar_restores,
            "sar_resets": self.sar_resets,
            "sar_first_fallbacks": self.sar_first_fallbacks,
            "sar_second_fallbacks": self.sar_second_fallbacks,
            "eata_fallback_batches": self.eata_fallback_batches,
            "eata_fallback_samples": self.eata_fallback_samples,
            "mean_entropy_loss": float(np.mean(self.entropy_losses)) if self.entropy_losses else None,
            "mean_ewc_loss": float(np.mean(self.ewc_losses)) if self.ewc_losses else None,
            "fisher_metadata": self.fisher_metadata,
            "num_adapt_param_tensors": len(self.param_names),
            "first_adapt_params": self.param_names[:8],
        }


def evaluate_domain(
    *,
    adapter: DepthAdapter,
    rows: list[dict[str, str]],
    nyu_root: Path,
    nyuc_root: Path,
    corruption: str,
    severity: int,
    args: argparse.Namespace,
    eval_mask_type: str,
):
    from dinov3.eval.depth.datasets.datasets_utils import _EvalCropType, make_valid_mask
    from dinov3.eval.depth.metrics import DEPTH_METRICS, calculate_depth_metrics

    dataset = NYUCDataset(rows, nyu_root=nyu_root, nyuc_root=nyuc_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    metrics = [metric for metric in DEPTH_METRICS if metric.name in ("a1", "abs_rel", "rmse")]
    accum: dict[str, list[float]] = {metric.name: [] for metric in metrics}
    per_sample: list[dict[str, float | int | str]] = []
    start = time.time()
    for step, (images, gt, indices) in enumerate(loader, start=1):
        images = images.cuda(non_blocking=True)
        gt = gt.cuda(non_blocking=True)
        logits = adapter.forward(images)
        pred = logits_to_depth(adapter.model, logits)
        gt = torch.where(torch.logical_or(gt >= 10.0, gt <= 0.001), torch.zeros_like(gt), gt)
        valid_mask = make_valid_mask(gt, eval_crop=_EvalCropType(eval_mask_type), ignored_value=0.0)
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[2:], mode="bilinear", align_corners=False)
        pred = pred.clamp(min=0.001, max=10.0)
        values = calculate_depth_metrics(gt, pred, valid_mask, list_metrics=metrics)
        sample_record: dict[str, float | int | str] = {
            "corruption": corruption,
            "severity": severity,
            "step": step,
        }
        for metric in metrics:
            value = float(getattr(values, metric.name).detach().cpu())
            accum[metric.name].append(value)
            sample_record[metric.name] = value
        if not args.no_save_per_sample:
            per_sample.append(sample_record)
        if args.eval_log_interval > 0 and (
            step == 1 or step % args.eval_log_interval == 0 or step == len(loader)
        ):
            elapsed = time.time() - start
            summary = " ".join(f"{name}={np.nanmean(vals):.4f}" for name, vals in accum.items())
            print(
                f"[{args.method}] {corruption}/{severity} "
                f"{step}/{len(loader)} elapsed={elapsed:.1f}s {summary}",
                flush=True,
            )
    result = {name: float(np.nanmean(vals)) for name, vals in accum.items()}
    result.update(
        {
            "corruption": corruption,
            "severity": severity,
            "num_samples": len(dataset),
            "seconds": time.time() - start,
        }
    )
    return result, per_sample


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_file = args.index_file or (args.nyuc_root / "index.tsv")
    corruptions = parse_csv(args.corruptions, allowed=DEFAULT_CORRUPTIONS)
    severities = [int(x) for x in parse_csv(args.severities)]
    cfg = setup_dinov3(args)
    depther = load_depther(args, cfg)
    adapter = DepthAdapter(depther, args.method, args)
    by_domain = load_index(index_file, corruptions, severities, args.max_samples_per_domain)
    eval_mask_type = cfg.transforms.eval.eval_mask

    print(
        json.dumps(
            {
                "method": args.method,
                "source_checkpoint": str(args.source_checkpoint),
                "nyuc_root": str(args.nyuc_root),
                "index_file": str(index_file),
                "corruptions": corruptions,
                "severities": severities,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "drop_path_rate": args.drop_path_rate,
                "kl_independent_drop_path": args.kl_independent_drop_path,
                "consistency_anchor_mode": args.consistency_anchor_mode,
                "consistency_stopgrad_anchor": not args.consistency_anchor_requires_grad,
                "prediction_timing": "online_prequential",
                "kl_direction": args.kl_direction,
                "num_adapt_params": sum(p.numel() for p in depther.parameters() if p.requires_grad),
                "num_param_tensors": len(adapter.param_names),
                "first_param_names": adapter.param_names[:10],
            },
            indent=2,
        ),
        flush=True,
    )

    domain_results = []
    per_sample_all = []
    for corruption in corruptions:
        for severity in severities:
            adapter.reset_domain()
            rows = by_domain[(corruption, severity)]
            result, per_sample = evaluate_domain(
                adapter=adapter,
                rows=rows,
                nyu_root=args.nyu_root,
                nyuc_root=args.nyuc_root,
                corruption=corruption,
                severity=severity,
                args=args,
                eval_mask_type=eval_mask_type,
            )
            domain_results.append(result)
            per_sample_all.extend(per_sample)
            print(f"[{args.method}] completed {corruption}/{severity}: {result}", flush=True)

    mean_result = {
        metric: float(np.nanmean([row[metric] for row in domain_results]))
        for metric in ("abs_rel", "rmse", "a1")
    }
    output = {
        "method": args.method,
        "prediction_timing": "online_prequential",
        "kl_direction": args.kl_direction,
        "kl_independent_drop_path": args.kl_independent_drop_path,
        "consistency_anchor_mode": args.consistency_anchor_mode,
        "consistency_stopgrad_anchor": not args.consistency_anchor_requires_grad,
        "soft_kl_probability": "task_native_linear_relu_plus_0.1",
        "baseline_entropy_probability": "task_native_linear_relu_plus_0.1",
        "spa_protocol": {
            "paper_section": "monocular_3d_object_detection_regression_extension",
            "alpha": args.spa_alpha,
            "mask_ratio": args.spa_mask_ratio,
            "gamma": args.spa_gamma,
            "metric_depth_l1_weight": args.spa_regression_weight,
            "optimizer": "SGD(momentum=0.9)",
            "prediction_timing": "pre_update",
            "target_gt_or_eval_mask_used_for_adaptation": False,
        }
        if args.method == "spa"
        else None,
        "decoder_config": getattr(depther, "_exploratory_decoder_config", None),
        "adaptation_diagnostics": adapter.diagnostics(),
        "mean": mean_result,
        "domains": domain_results,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        | {
            "index_file": str(index_file),
        },
    }
    (args.output_dir / f"results_{args.method}.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    if per_sample_all:
        with (args.output_dir / f"per_sample_{args.method}.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["corruption", "severity", "step", "abs_rel", "rmse", "a1"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(per_sample_all)
    print("====== Summary ======", flush=True)
    print(json.dumps({"method": args.method, "mean": mean_result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
