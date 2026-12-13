"""VFM-neutral monocular depth TTA for bin-depth source checkpoints."""

from __future__ import annotations

import argparse
import bisect
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.vfm_depth import VFMDepthModel
from tasks.depth.eata_fisher import ewc_loss, load_eata_fisher
from tta_library.spa import (
    gaussian_noise_view,
    low_frequency_mask_view,
    metric_depth_l1_loss,
)

NORM_TYPES = (nn.BatchNorm2d, nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm)
DEFAULT_DEGRADE6 = (
    "contrast",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "color_quant",
)
DEFAULT_REST9 = (
    "brightness",
    "dark",
    "elastic_transform",
    "gaussian_noise",
    "impulse_noise",
    "shot_noise",
    "iso_noise",
    "pixelate",
    "jpeg_compression",
)
DEFAULT_ALL15 = DEFAULT_DEGRADE6 + DEFAULT_REST9
VFM_PATCH_MULTIPLE = {"dinov2_vitb14": 14, "beit_base_patch16": 16, "ibot_vitb16": 16}


def now() -> str:
    return time.strftime("%FT%T%z")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_csv(value: str, *, allowed: Iterable[str] | None = None) -> list[str]:
    if value == "all":
        return list(allowed or DEFAULT_ALL15)
    out = [part.strip() for part in value.split(",") if part.strip()]
    if allowed is not None:
        unknown = sorted(set(out) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown values: {unknown}; allowed={list(allowed)}")
    return out


def normalize_image(image: Image.Image) -> torch.Tensor:
    tensor = T.ToTensor()(image)
    return T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))(tensor)


def resize_source_shape(image: Image.Image, input_size: int | tuple[int, int]) -> Image.Image:
    if isinstance(input_size, tuple):
        height, width = input_size
        return image.resize((width, height), Image.BICUBIC)
    return image.resize((input_size, input_size), Image.BICUBIC)


def resize_long_side(image: Image.Image, long_side: int) -> Image.Image:
    width, height = image.size
    scale = float(long_side) / float(max(width, height))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return image.resize((new_width, new_height), Image.BICUBIC)


def pad_to_multiple(image: Image.Image, multiple: int) -> Image.Image:
    if multiple <= 1:
        return image
    width, height = image.size
    padded_width = int(math.ceil(width / multiple) * multiple)
    padded_height = int(math.ceil(height / multiple) * multiple)
    if padded_width == width and padded_height == height:
        return image
    padded = Image.new("RGB", (padded_width, padded_height), (0, 0, 0))
    padded.paste(image, (0, 0))
    return padded


def prepare_input_image(
    image: Image.Image, args: argparse.Namespace, input_size: int | tuple[int, int]
) -> Image.Image:
    if args.resize_mode == "native":
        if args.batch_size != 1:
            raise ValueError("--resize-mode native currently requires --batch-size 1")
        return image
    if args.resize_mode == "square":
        return resize_source_shape(image, input_size)
    if args.batch_size != 1:
        raise ValueError("--resize-mode resize_long currently requires --batch-size 1")
    default_long_side = max(input_size) if isinstance(input_size, tuple) else input_size
    long_side = args.resize_long or default_long_side
    resized = resize_long_side(image, long_side)
    return pad_to_multiple(resized, args.patch_multiple)


def load_vfm_depth_model(
    vfm: str, checkpoint_path: Path, device: str
) -> tuple[VFMDepthModel, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_vfm = payload.get("vfm_id", vfm)
    if ckpt_vfm != vfm:
        raise ValueError(f"Checkpoint VFM mismatch: requested={vfm} checkpoint={ckpt_vfm}")
    if payload.get("head_type") != "bin":
        raise ValueError(f"Depth TTA requires bin depth head, got head_type={payload.get('head_type')!r}")
    checkpoint_img_size = payload.get("img_size", 448)
    if isinstance(checkpoint_img_size, (list, tuple)):
        img_size = tuple(int(value) for value in checkpoint_img_size)
    else:
        img_size = int(checkpoint_img_size)
    model = VFMDepthModel(
        vfm,
        drop_path_rate=float(payload.get("drop_path_rate", 0.1)),
        img_size=img_size,
        backbone_out_layers=str(payload.get("backbone_out_layers", "four_even")),
        head_hidden_channels=int(payload.get("head_hidden_channels", 256)),
        head_type="bin",
        num_depth_bins=int(payload.get("num_depth_bins", 256)),
        bins_strategy=str(payload.get("bins_strategy", "linear")),
        norm_strategy=str(payload.get("norm_strategy", "linear")),
        min_depth=float(payload.get("min_depth", 0.001)),
        max_depth=float(payload.get("max_depth", 10.0)),
    )
    model.backbone.backbone.load_state_dict(payload["backbone"], strict=True)
    model.depth_head.load_state_dict(payload["depth_head"], strict=True)
    model.to(device)
    return model, payload


def pixel_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    return (
        F.kl_div(
            student_logits.log_softmax(dim=1),
            teacher_logits.softmax(dim=1).detach(),
            reduction="none",
        )
        .sum(dim=1)
        .mean()
    )


def pixel_depth_weighted_kl(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, bins: torch.Tensor
) -> torch.Tensor:
    log_bin_weights = bins.clamp_min(1e-12).log().view(1, -1, 1, 1)
    return (
        F.kl_div(
            (student_logits + log_bin_weights).log_softmax(dim=1),
            (teacher_logits + log_bin_weights).softmax(dim=1).detach(),
            reduction="none",
        )
        .sum(dim=1)
        .mean()
    )


def pixel_reverse_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    student_log_probs = student_logits.log_softmax(dim=1)
    student_probs = student_log_probs.exp()
    teacher_log_probs = teacher_logits.log_softmax(dim=1).detach()
    return (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=1).mean()


def task_native_probabilities(model: VFMDepthModel, logits: torch.Tensor) -> torch.Tensor:
    if model.norm_strategy == "linear":
        weights = F.relu(logits) + 0.1
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    if model.norm_strategy == "softmax":
        return logits.softmax(dim=1)
    if model.norm_strategy == "sigmoid":
        weights = logits.sigmoid()
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"Unsupported depth norm strategy: {model.norm_strategy!r}")


def entropy_map(model: VFMDepthModel, logits: torch.Tensor) -> torch.Tensor:
    probs = task_native_probabilities(model, logits).clamp_min(1e-8)
    return -(probs * probs.log()).sum(dim=1)


def entropy_loss(model: VFMDepthModel, logits: torch.Tensor) -> torch.Tensor:
    return entropy_map(model, logits).mean()


def sample_entropy(model: VFMDepthModel, logits: torch.Tensor) -> torch.Tensor:
    return entropy_map(model, logits).flatten(1).mean(dim=1)


def probability_kl(student_probs: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
    return (
        F.kl_div(
            student_probs.clamp_min(1e-8).log(),
            teacher_probs.detach(),
            reduction="none",
        )
        .sum(dim=1)
        .mean()
    )


def probability_reverse_kl(student_probs: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
    student_log_probs = student_probs.clamp_min(1e-8).log()
    teacher_log_probs = teacher_probs.clamp_min(1e-8).log().detach()
    return (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=1).mean()


def collect_norm_affine_params(model: nn.Module, method: str) -> tuple[list[nn.Parameter], list[str]]:
    params: list[nn.Parameter] = []
    names: list[str] = []
    for module_name, module in model.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in {"weight", "bias"}:
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError(f"No norm affine parameters found for {method}")
    return params, names


def configure_adaptation_model(model: nn.Module, method: str) -> tuple[list[nn.Parameter], list[str]]:
    model.eval()
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, NORM_TYPES):
            module.requires_grad_(True)
    return collect_norm_affine_params(model, method)


def keep_batchnorm_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()


class SAMLite(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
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
    def second_step(self, zero_grad: bool = False, step: bool = True) -> None:
        for group in self.param_groups:
            for param in group["params"]:
                if "old_p" in self.state[param]:
                    param.data = self.state[param].pop("old_p")
        if step:
            self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self) -> torch.Tensor:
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

    def load_state_dict(self, state_dict):  # noqa: ANN001
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


class DepthAdapter:
    def __init__(self, model: VFMDepthModel, method: str, args: argparse.Namespace):
        self.model = model
        self.method = "soft_kl" if method == "kl" else method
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

    def configure(self) -> None:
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
        if self.method in {"sar", "sar_fallback"}:
            self.optimizer = SAMLite(
                params, torch.optim.SGD, lr=self.args.lr, momentum=0.9, rho=self.args.sar_rho
            )
        else:
            self.optimizer = torch.optim.SGD(params, lr=self.args.lr, momentum=0.9)
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.param_names = names
        if self.method == "eata_fisher_fallback":
            fisher_path = getattr(self.args, "eata_fisher_path", None)
            if fisher_path is None:
                raise RuntimeError("--eata-fisher-path is required for eata_fisher_fallback")
            self.fishers, self.fisher_metadata = load_eata_fisher(
                Path(fisher_path),
                self.model,
                self.param_names,
                expected_source_checkpoint=Path(self.args.source_checkpoint),
            )

    def reset_domain(self) -> None:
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
                return self.model.forward_logits(images).float()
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
            elif self.method == "soft_kl":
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
        logits = self.model.forward_logits(images).float()
        loss = entropy_loss(self.model, logits)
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
        logits = self.model.forward_logits(images).float()
        sample_ent = sample_entropy(self.model, logits)
        margin = self.args.eata_margin if self.args.eata_margin > 0 else 0.4 * math.log(logits.shape[1])
        reliable = sample_ent < margin
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(reliable.sum().item())
        probs = task_native_probabilities(self.model, logits).mean(dim=(2, 3))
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
                self.current_probs = (
                    batch_prob.detach()
                    if self.current_probs is None
                    else 0.9 * self.current_probs + 0.1 * batch_prob.detach()
                )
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
        logits = self.model.forward_logits(images).float()
        sample_ent = sample_entropy(self.model, logits)
        margin = self.args.eata_margin if self.args.eata_margin > 0 else 0.4 * math.log(logits.shape[1])
        reliable = sample_ent < margin
        self.num_selected += int(logits.shape[0])
        self.num_reliable += int(reliable.sum().item())
        probs = task_native_probabilities(self.model, logits).mean(dim=(2, 3))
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
        logits = self.model.forward_logits(images).float()
        margin = self.args.sar_margin if self.args.sar_margin > 0 else 0.4 * math.log(logits.shape[1])
        ent = sample_entropy(self.model, logits)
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
        logits_second = self.model.forward_logits(images).float()
        ent_second = sample_entropy(self.model, logits_second)[reliable]
        reliable_second = ent_second < margin
        if reliable_second.any():
            loss_second = ent_second[reliable_second].mean()
            self.num_used += int(reliable_second.sum().item())
            with torch.no_grad():
                value = float(loss_second.detach().item())
                self.sar_ema = value if self.sar_ema is None else 0.9 * self.sar_ema + 0.1 * value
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
        logits = self.model.forward_logits(images).float()
        margin = self.args.sar_margin if self.args.sar_margin > 0 else 0.4 * math.log(logits.shape[1])
        entropy = sample_entropy(self.model, logits)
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

        second_logits = self.model.forward_logits(images).float()
        second_entropy = sample_entropy(self.model, second_logits)[first_mask]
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
        with torch.no_grad():
            teacher_logits = self.model.forward_logits(images).float()
            teacher_probs = task_native_probabilities(self.model, teacher_logits)
        before = self._snapshot_params()
        self.model.train()
        keep_batchnorm_eval(self.model)
        student_logits = self.model.forward_logits(images).float()
        student_probs = task_native_probabilities(self.model, student_logits)
        if self.args.kl_direction == "teacher_to_student":
            if self.args.depth_kl_space == "depth_weighted_prob":
                bins = self.model.depth_bins(student_logits.device, student_logits.dtype)
                bin_weights = bins.view(1, -1, 1, 1)
                teacher_weighted = teacher_probs * bin_weights
                student_weighted = student_probs * bin_weights
                teacher_weighted = teacher_weighted / teacher_weighted.sum(dim=1, keepdim=True).clamp_min(
                    1e-8
                )
                student_weighted = student_weighted / student_weighted.sum(dim=1, keepdim=True).clamp_min(
                    1e-8
                )
                loss = probability_kl(student_weighted, teacher_weighted)
            else:
                loss = probability_kl(student_probs, teacher_probs)
        else:
            if self.args.depth_kl_space != "prob":
                raise ValueError("--depth-kl-space is only supported for teacher_to_student KL")
            loss = probability_reverse_kl(student_probs, teacher_probs)
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before, images.device)
        self.optimizer.zero_grad(set_to_none=True)
        self._record_update(loss, grad_norm, update_norm)
        return teacher_logits.detach()

    @torch.enable_grad()
    def _spa_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        with torch.no_grad():
            teacher_logits = self.model.forward_logits(images).float()
            teacher_depth = self.model.logits_to_depth(teacher_logits).float()
        weak_inputs = (
            low_frequency_mask_view(images, alpha=self.args.spa_alpha, mask_ratio=self.args.spa_mask_ratio),
            gaussian_noise_view(images, gamma=self.args.spa_gamma),
        )
        losses = []
        for weak_images in weak_inputs:
            weak_logits = self.model.forward_logits(weak_images).float()
            weak_depth = self.model.logits_to_depth(weak_logits).float()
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
        self.num_selected += int(images.shape[0])
        self.num_reliable += int(images.shape[0])
        self.num_used += int(images.shape[0])
        self._record_update(loss, grad_norm, update_norm)
        return teacher_logits.detach()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "num_updates": len(self.losses),
            "mean_adaptation_loss": float(np.mean(self.losses)) if self.losses else None,
            "mean_soft_kl": float(np.mean(self.losses))
            if self.losses and self.method == "soft_kl"
            else None,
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


class NYUCDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        nyu_root: Path,
        nyuc_root: Path,
        input_size: int,
        args: argparse.Namespace,
    ):
        self.rows = rows
        self.nyu_root = nyu_root
        self.nyuc_root = nyuc_root
        self.input_size = input_size
        self.args = args

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(self.nyuc_root / row["image_rel"]).convert("RGB")
        depth = Image.open(self.nyu_root / row["depth_rel"])
        image_tensor = normalize_image(prepare_input_image(image, self.args, self.input_size))
        depth_tensor = torch.from_numpy(np.asarray(depth, dtype=np.float32) / 1000.0).unsqueeze(0)
        return image_tensor, depth_tensor, idx


def load_nyu_split(path: Path, max_samples: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_number}: expected 3 fields, got {len(fields)}")
            image_rel, depth_rel, _focal = fields
            rows.append({"image_rel": image_rel.strip("/"), "depth_rel": depth_rel.strip("/")})
            if max_samples > 0 and len(rows) >= max_samples:
                break
    if not rows:
        raise RuntimeError(f"No NYUv2 rows found in {path}")
    return rows


class NYUCleanDataset(Dataset):
    def __init__(
        self, rows: list[dict[str, str]], nyu_root: Path, input_size: int, args: argparse.Namespace
    ):
        self.rows = rows
        self.nyu_root = nyu_root
        self.input_size = input_size
        self.args = args

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(self.nyu_root / row["image_rel"]).convert("RGB")
        depth = Image.open(self.nyu_root / row["depth_rel"])
        image_tensor = normalize_image(prepare_input_image(image, self.args, self.input_size))
        depth_tensor = torch.from_numpy(np.asarray(depth, dtype=np.float32) / 1000.0).unsqueeze(0)
        return image_tensor, depth_tensor, idx


def load_nyuc_index(
    index_path: Path, corruptions: list[str], severities: list[int], max_samples_per_domain: int
) -> dict[tuple[str, int], list[dict[str, str]]]:
    by_domain: dict[tuple[str, int], list[dict[str, str]]] = {
        (c, s): [] for c in corruptions for s in severities
    }
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            key = (row["corruption"], int(row["severity"]))
            if key not in by_domain:
                continue
            if max_samples_per_domain > 0 and len(by_domain[key]) >= max_samples_per_domain:
                continue
            by_domain[key].append(row)
    missing = [f"{c}/{s}" for (c, s), rows in by_domain.items() if not rows]
    if missing:
        raise RuntimeError(f"No rows found for NYU-C domains: {missing}")
    return by_domain


def read_timestamp_file(path: Path) -> list[tuple[float, str]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        timestamp, rel_path = line.split()[:2]
        records.append((float(timestamp), rel_path))
    return records


def collect_tum_sequence_pairs(sequence_root: Path, max_time_diff: float) -> list[tuple[str, Path, Path]]:
    rgb_records = read_timestamp_file(sequence_root / "rgb.txt")
    depth_records = read_timestamp_file(sequence_root / "depth.txt")
    depth_times = [timestamp for timestamp, _ in depth_records]
    pairs = []
    used_depth: set[int] = set()
    for rgb_time, rgb_rel in rgb_records:
        index = bisect.bisect_left(depth_times, rgb_time)
        candidates = []
        if index < len(depth_records):
            candidates.append((abs(depth_times[index] - rgb_time), index))
        if index > 0:
            candidates.append((abs(depth_times[index - 1] - rgb_time), index - 1))
        if not candidates:
            continue
        delta, best_index = min(candidates)
        if delta > max_time_diff or best_index in used_depth:
            continue
        used_depth.add(best_index)
        _, depth_rel = depth_records[best_index]
        pairs.append((sequence_root.name, sequence_root / rgb_rel, sequence_root / depth_rel))
    return pairs


def parse_tum_sequences(root: Path, value: str) -> list[str]:
    if value == "all":
        return sorted(path.name for path in root.iterdir() if path.is_dir())
    return [part.strip() for part in value.split(",") if part.strip()]


class TUMRGBDDataset(Dataset):
    def __init__(
        self,
        root: Path,
        sequences: str,
        max_time_diff: float,
        max_samples: int,
        input_size: int,
        args: argparse.Namespace,
    ):
        pairs: list[tuple[str, Path, Path]] = []
        for sequence in parse_tum_sequences(root, sequences):
            sequence_root = root / sequence
            if not sequence_root.is_dir():
                raise FileNotFoundError(sequence_root)
            pairs.extend(collect_tum_sequence_pairs(sequence_root, max_time_diff))
        if not pairs:
            raise RuntimeError(f"No TUM RGB-D pairs found under {root}")
        if max_samples > 0:
            pairs = pairs[:max_samples]
        self.pairs = pairs
        self.input_size = input_size
        self.args = args

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        sequence, image_path, depth_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        raw_depth = np.asarray(Image.open(depth_path), dtype=np.float32)
        depth = raw_depth / 5000.0
        image_tensor = normalize_image(prepare_input_image(image, self.args, self.input_size))
        depth_tensor = torch.from_numpy(depth).unsqueeze(0)
        return image_tensor, depth_tensor, index, sequence, str(image_path)


def find_diode_split_root(root: Path, split: str) -> Path:
    candidate = root / split
    if candidate.is_dir():
        return candidate
    matches = sorted(path for path in root.rglob(split) if path.is_dir())
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find DIODE split {split!r} under {root}")


def collect_diode_pairs(root: Path, split: str, scene: str) -> list[tuple[Path, Path, Path]]:
    split_root = find_diode_split_root(root, split)
    scene_roots = (
        [path for path in (split_root / "indoors", split_root / "outdoor") if path.is_dir()]
        if scene == "all"
        else [split_root / scene]
    )
    pairs = []
    for scene_root in scene_roots:
        if not scene_root.is_dir():
            continue
        for depth_path in sorted(scene_root.rglob("*_depth.npy")):
            stem = depth_path.name[: -len("_depth.npy")]
            image_path = depth_path.with_name(f"{stem}.png")
            mask_path = depth_path.with_name(f"{stem}_depth_mask.npy")
            if image_path.is_file() and mask_path.is_file():
                pairs.append((image_path, depth_path, mask_path))
    if not pairs:
        raise RuntimeError(f"No DIODE samples found under {split_root} scene={scene}")
    return pairs


class DIODEDataset(Dataset):
    def __init__(
        self,
        root: Path,
        split: str,
        scene: str,
        max_samples: int,
        input_size: int,
        args: argparse.Namespace,
    ):
        pairs = collect_diode_pairs(root, split, scene)
        if max_samples > 0:
            pairs = pairs[:max_samples]
        self.pairs = pairs
        self.input_size = input_size
        self.args = args

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, depth_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        depth = np.squeeze(np.load(depth_path).astype(np.float32))
        mask = np.load(mask_path).astype(bool)
        if depth.shape != mask.shape:
            if depth.T.shape == mask.shape:
                depth = depth.T
            else:
                raise RuntimeError(
                    f"DIODE depth/mask shape mismatch: {depth_path} {depth.shape} vs {mask.shape}"
                )
        image_tensor = normalize_image(prepare_input_image(image, self.args, self.input_size))
        depth_tensor = torch.from_numpy(depth).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)
        return image_tensor, depth_tensor, mask_tensor, index, str(image_path)


def nyu_eval_mask(depth: torch.Tensor, mask_type: str) -> torch.Tensor:
    valid = (depth > 0.001) & (depth < 10.0)
    if mask_type != "NYU_EIGEN":
        return valid
    _, _, height, width = depth.shape
    crop = torch.zeros_like(valid)
    y1, y2, x1, x2 = 45, 471, 41, 601
    y1_new = int((y1 / 480) * height)
    y2_new = int((y2 / 480) * height)
    x1_new = int((x1 / 640) * width)
    x2_new = int((x2 / 640) * width)
    crop[:, :, y1_new:y2_new, x1_new:x2_new] = True
    return valid & crop


def sample_metrics(gt: torch.Tensor, pred: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    gt_valid = gt[valid]
    pred_valid = pred[valid]
    if gt_valid.numel() == 0:
        return {name: float("nan") for name in ("abs_rel", "rmse", "a1", "mae")}
    diff = pred_valid - gt_valid
    ratio = torch.maximum(gt_valid / pred_valid, pred_valid / gt_valid)
    return {
        "abs_rel": float((diff.abs() / gt_valid).mean().detach().cpu()),
        "rmse": float(diff.square().mean().sqrt().detach().cpu()),
        "a1": float((ratio < 1.25).float().mean().detach().cpu()),
        "mae": float(diff.abs().mean().detach().cpu()),
    }


def evaluate_loader(
    adapter: DepthAdapter, loader: DataLoader, args: argparse.Namespace, *, valid_mode: str, domain: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    accum = {name: [] for name in ("abs_rel", "rmse", "a1", "mae")}
    per_sample: list[dict[str, Any]] = []
    start = time.time()
    device = next(adapter.model.parameters()).device
    for step, batch in enumerate(loader, start=1):
        images = batch[0].to(device, non_blocking=True)
        gt = batch[1].to(device, non_blocking=True)
        logits = adapter.forward(images)
        pred = adapter.model.logits_to_depth(logits)
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)
        pred = pred.clamp(min=args.min_depth, max=args.max_depth)
        if valid_mode == "diode":
            valid = (
                batch[2].to(device, non_blocking=True).bool()
                & (gt > args.min_depth)
                & (gt < args.max_depth)
            )
            indices = batch[3].tolist()
            image_paths = list(batch[4])
        elif valid_mode == "nyuc":
            valid = nyu_eval_mask(gt, args.nyu_eval_mask)
            indices = batch[2].tolist()
            image_paths = [""] * len(indices)
        else:
            valid = (gt > args.min_depth) & (gt < args.max_depth)
            indices = batch[2].tolist()
            image_paths = list(batch[4])
        for batch_index, sample_index in enumerate(indices):
            metrics = sample_metrics(gt[batch_index], pred[batch_index], valid[batch_index])
            for name, value in metrics.items():
                accum[name].append(value)
            if not args.no_save_per_sample:
                per_sample.append(
                    {"domain": domain, "sample": sample_index, "image": image_paths[batch_index], **metrics}
                )
        if args.eval_log_interval > 0 and (
            step == 1 or step % args.eval_log_interval == 0 or step == len(loader)
        ):
            summary = " ".join(f"{name}={np.nanmean(values):.4f}" for name, values in accum.items())
            print(
                f"[{args.method}] {domain} {step}/{len(loader)} elapsed={time.time() - start:.1f}s {summary}",
                flush=True,
            )
    result = {name: float(np.nanmean(values)) for name, values in accum.items()}
    result.update({"domain": domain, "num_samples": len(loader.dataset), "seconds": time.time() - start})
    return result, per_sample


def dataloader(dataset: Dataset, args: argparse.Namespace) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )


def evaluate_nyuc(
    adapter: DepthAdapter, args: argparse.Namespace, input_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    index_file = args.index_file or (args.nyuc_root / "index.tsv")
    corruptions = parse_csv(args.corruptions, allowed=DEFAULT_ALL15)
    severities = [int(value) for value in parse_csv(args.severities)]
    by_domain = load_nyuc_index(index_file, corruptions, severities, args.max_samples_per_domain)
    domain_results = []
    per_sample_all = []
    for corruption in corruptions:
        for severity in severities:
            adapter.reset_domain()
            rows = by_domain[(corruption, severity)]
            dataset = NYUCDataset(rows, args.nyu_root, args.nyuc_root, input_size, args)
            result, per_sample = evaluate_loader(
                adapter,
                dataloader(dataset, args),
                args,
                valid_mode="nyuc",
                domain=f"{corruption}/{severity}",
            )
            result.update({"corruption": corruption, "severity": severity})
            domain_results.append(result)
            per_sample_all.extend(per_sample)
    mean = {
        name: float(np.nanmean([row[name] for row in domain_results]))
        for name in ("abs_rel", "rmse", "a1", "mae")
    }
    return {
        "mean": mean,
        "domains": domain_results,
        "num_samples": sum(row["num_samples"] for row in domain_results),
    }, per_sample_all


def evaluate_nyu_clean(
    adapter: DepthAdapter, args: argparse.Namespace, input_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load_nyu_split(args.nyu_split, args.max_samples)
    dataset = NYUCleanDataset(rows, args.nyu_root, input_size, args)
    result, per_sample = evaluate_loader(
        adapter,
        dataloader(dataset, args),
        args,
        valid_mode="nyuc",
        domain="nyudepth2_clean",
    )
    mean = {name: result[name] for name in ("abs_rel", "rmse", "a1", "mae")}
    return {"mean": mean, "domains": [result], "num_samples": len(dataset)}, per_sample


def evaluate_tum(
    adapter: DepthAdapter, args: argparse.Namespace, input_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = TUMRGBDDataset(
        args.tum_root, args.tum_sequences, args.tum_max_time_diff, args.max_samples, input_size, args
    )
    result, per_sample = evaluate_loader(
        adapter, dataloader(dataset, args), args, valid_mode="tum", domain=f"tum:{args.tum_sequences}"
    )
    mean = {name: result[name] for name in ("abs_rel", "rmse", "a1", "mae")}
    return {"mean": mean, "domains": [result], "num_samples": len(dataset)}, per_sample


def evaluate_diode(
    adapter: DepthAdapter, args: argparse.Namespace, input_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = DIODEDataset(
        args.diode_root, args.diode_split, args.diode_scene, args.max_samples, input_size, args
    )
    result, per_sample = evaluate_loader(
        adapter, dataloader(dataset, args), args, valid_mode="diode", domain=f"diode:{args.diode_scene}"
    )
    mean = {name: result[name] for name in ("abs_rel", "rmse", "a1", "mae")}
    return {"mean": mean, "domains": [result], "num_samples": len(dataset)}, per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vfm", required=True, choices=["dinov2_vitb14", "beit_base_patch16", "ibot_vitb16"]
    )
    parser.add_argument(
        "--setting",
        required=True,
        choices=[
            "nyudepth2_clean",
            "nyudepth2_c",
            "nyudepth2_c_degrade6",
            "nyudepth2_c_rest9",
            "tum_rgbd",
            "diode",
        ],
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "no_adapt",
            "tent",
            "eata",
            "eata_fisher_fallback",
            "sar",
            "sar_fallback",
            "kl",
            "soft_kl",
            "spa",
        ],
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--log-path", default="")
    parser.add_argument("--gate", default="gate4_task_lr_selection")
    parser.add_argument("--nyu-root", type=Path, default=Path("data/NYU"))
    parser.add_argument("--nyu-split", type=Path, default=Path("data/NYU/nyu_test.txt"))
    parser.add_argument("--nyuc-root", type=Path, default=Path("data/nyudepth2-c-degrade6-fullval-s5"))
    parser.add_argument("--index-file", type=Path, default=None)
    parser.add_argument(
        "--corruptions", default="contrast,defocus_blur,glass_blur,motion_blur,zoom_blur,color_quant"
    )
    parser.add_argument("--severities", default="5")
    parser.add_argument("--nyu-eval-mask", default="NYU_EIGEN", choices=["NYU_EIGEN", "FULL"])
    parser.add_argument("--tum-root", type=Path, default=Path("data/tum_rgbd"))
    parser.add_argument("--tum-sequences", default="all")
    parser.add_argument("--tum-max-time-diff", type=float, default=0.02)
    parser.add_argument("--diode-root", type=Path, default=Path("data/diode"))
    parser.add_argument("--diode-split", default="val")
    parser.add_argument("--diode-scene", default="all", choices=["all", "indoors", "outdoor"])
    parser.add_argument("--input-size", type=int, default=0)
    parser.add_argument("--resize-mode", choices=["square", "resize_long", "native"], default="square")
    parser.add_argument("--resize-long", type=int, default=0)
    parser.add_argument("--patch-multiple", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-samples-per-domain", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--episodic", action="store_true")
    parser.add_argument(
        "--kl-direction", choices=["teacher_to_student", "student_to_teacher"], default="teacher_to_student"
    )
    parser.add_argument("--kl-independent-drop-path", action="store_true")
    parser.add_argument("--depth-kl-space", choices=["prob", "depth_weighted_prob"], default="prob")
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
    parser.add_argument("--min-depth", type=float, default=0.001)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--eval-log-interval", type=int, default=100)
    parser.add_argument("--no-save-per-sample", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    method = "soft_kl" if args.method == "kl" else args.method
    if args.patch_multiple <= 0:
        args.patch_multiple = VFM_PATCH_MULTIPLE[args.vfm]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, checkpoint = load_vfm_depth_model(args.vfm, args.source_checkpoint, device)
        checkpoint_img_size = checkpoint.get("img_size", 448)
        if isinstance(checkpoint_img_size, (list, tuple)):
            checkpoint_img_size = tuple(int(value) for value in checkpoint_img_size)
        else:
            checkpoint_img_size = int(checkpoint_img_size)
        input_size = args.input_size or checkpoint_img_size
        adapter = DepthAdapter(model, method, args)
        if args.setting == "nyudepth2_clean":
            result, per_sample = evaluate_nyu_clean(adapter, args, input_size)
        elif args.setting in {"nyudepth2_c", "nyudepth2_c_degrade6", "nyudepth2_c_rest9"}:
            result, per_sample = evaluate_nyuc(adapter, args, input_size)
        elif args.setting == "tum_rgbd":
            result, per_sample = evaluate_tum(adapter, args, input_size)
        elif args.setting == "diode":
            result, per_sample = evaluate_diode(adapter, args, input_size)
        else:
            raise ValueError(args.setting)

        result_path = args.output_dir / f"results_{method}.json"
        output = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "depth",
            "setting": args.setting,
            "method": method,
            "run_id": args.run_id,
            "prediction_timing": "online_prequential",
            "source_free": True,
            "no_target_labels": True,
            "lr": args.lr,
            "steps": args.steps,
            "resize_mode": args.resize_mode,
            "resize_long": args.resize_long or input_size,
            "patch_multiple": args.patch_multiple,
            "kl_direction": args.kl_direction,
            "depth_kl_space": args.depth_kl_space,
            "kl_independent_drop_path": bool(args.kl_independent_drop_path or method == "soft_kl"),
            "soft_kl_probability": f"task_native_{model.norm_strategy}",
            "baseline_entropy_probability": f"task_native_{model.norm_strategy}",
            "spa_protocol": {
                "paper_section": "monocular_3d_object_detection_regression_extension",
                "alpha": args.spa_alpha,
                "mask_ratio": args.spa_mask_ratio,
                "gamma": args.spa_gamma,
                "metric_depth_l1_weight": args.spa_regression_weight,
                "optimizer": "SGD",
                "momentum": 0.9,
                "prediction_timing": "pre_update",
                "target_labels_used_for_adaptation": False,
            }
            if method == "spa"
            else None,
            "adaptation_diagnostics": adapter.diagnostics(),
            "mean": result["mean"],
            "domains": result["domains"],
            "num_samples": result["num_samples"],
            "seconds": time.time() - started,
            "args": {
                key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            },
        }
        write_json(result_path, output)
        if per_sample:
            with (args.output_dir / f"per_sample_{method}.tsv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["domain", "sample", "image", "abs_rel", "rmse", "a1", "mae"],
                    delimiter="\t",
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(per_sample)
        manifest = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "depth",
            "stage": "target_tta",
            "setting": args.setting,
            "method": method,
            "run_id": args.run_id,
            "status": "completed",
            "gate": args.gate,
            "source_checkpoint": rel(args.source_checkpoint.resolve())
            if args.source_checkpoint.resolve().is_relative_to(ROOT)
            else str(args.source_checkpoint),
            "drop_path_rate": checkpoint.get("drop_path_rate"),
            "depth_head_type": checkpoint.get("head_type"),
            "num_depth_bins": checkpoint.get("num_depth_bins"),
            "lr": args.lr,
            "steps": args.steps,
            "resize_mode": args.resize_mode,
            "resize_long": args.resize_long or input_size,
            "patch_multiple": args.patch_multiple,
            "online": True,
            "source_free": True,
            "no_target_labels": True,
            "kl_independent_drop_path": bool(args.kl_independent_drop_path or method == "soft_kl"),
            "depth_kl_space": args.depth_kl_space,
            "metrics": {
                "abs_rel": result["mean"].get("abs_rel"),
                "rmse": result["mean"].get("rmse"),
                "delta1": result["mean"].get("a1"),
                "mae": result["mean"].get("mae"),
                "num_samples": result["num_samples"],
                "domains": result["domains"],
            },
            "result_path": rel(result_path.resolve())
            if result_path.resolve().is_relative_to(ROOT)
            else str(result_path),
            "output_dir": rel(args.output_dir.resolve())
            if args.output_dir.resolve().is_relative_to(ROOT)
            else str(args.output_dir),
            "log_path": args.log_path,
            "seconds": time.time() - started,
        }
        write_json(args.manifest_path, manifest)
        print(
            json.dumps(
                {
                    "method": method,
                    "setting": args.setting,
                    "mean": result["mean"],
                    "num_samples": result["num_samples"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        manifest = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "depth",
            "stage": "target_tta",
            "setting": args.setting,
            "method": method,
            "run_id": args.run_id,
            "status": "failed",
            "gate": args.gate,
            "source_checkpoint": str(args.source_checkpoint),
            "lr": args.lr,
            "steps": args.steps,
            "depth_kl_space": args.depth_kl_space,
            "blocker": str(exc),
            "output_dir": str(args.output_dir),
            "log_path": args.log_path,
            "seconds": time.time() - started,
        }
        write_json(args.manifest_path, manifest)
        print(json.dumps(manifest, indent=2), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
