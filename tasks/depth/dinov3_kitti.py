#!/usr/bin/env python3
"""DINOv3 KITTI depth model, bin readout and online updates."""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks.depth.eata_fisher import ewc_loss, load_eata_fisher
from tasks.depth.eval_vfm_tta import SAMLite
from tta_library.spa import (
    gaussian_noise_view,
    low_frequency_mask_view,
    metric_depth_l1_loss,
)

NORM_TYPES = (nn.BatchNorm2d, nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm)


def check_cuda_policy() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")


def build_depther(args: argparse.Namespace) -> nn.Module:
    if not args.dinov3_repo.is_dir():
        raise FileNotFoundError(args.dinov3_repo)
    if not os.getenv("FATE_PREPARED") and not args.backbone_weights.is_file():
        raise FileNotFoundError(args.backbone_weights)
    if not args.source_checkpoint.is_file():
        raise FileNotFoundError(args.source_checkpoint)

    sys.path.insert(0, str(args.dinov3_repo.resolve()))
    from dinov3.eval.depth.models import (
        BackboneLayersSet,
        DecoderConfig,
        make_depther_from_config,
    )

    checkpoint = torch.load(str(args.source_checkpoint), map_location="cpu", weights_only=False, mmap=True)
    checkpoint_state = checkpoint.get("model", checkpoint)
    conv_weight = checkpoint_state.get("decoder.conv_depth.weight")
    if conv_weight is None:
        raise RuntimeError("Source checkpoint does not contain decoder.conv_depth.weight")
    inferred_layers = "LAST" if int(conv_weight.shape[1]) == 768 else "FOUR_EVEN_INTERVALS"
    norm_prefix = "decoder.batchnorm_layer."
    norm_keys = {key[len(norm_prefix) :] for key in checkpoint_state if key.startswith(norm_prefix)}
    if "running_mean" in norm_keys or "running_var" in norm_keys:
        inferred_norm = "syncbn"
    elif "weight" in norm_keys or "bias" in norm_keys:
        inferred_norm = "groupnorm"
    else:
        inferred_norm = "identity"
    requested_layers = getattr(args, "backbone_out_layers", "auto")
    requested_batchnorm = getattr(args, "decoder_use_batchnorm", "auto")
    requested_norm = getattr(args, "decoder_norm", "auto")
    backbone_out_layers = inferred_layers if requested_layers == "auto" else requested_layers
    if requested_norm == "auto" and requested_batchnorm != "auto":
        requested_norm = "syncbn" if requested_batchnorm == "true" else "identity"
    decoder_norm = inferred_norm if requested_norm == "auto" else requested_norm

    backbone = torch.hub.load(
        str(args.dinov3_repo.resolve()),
        args.backbone,
        source="local",
        pretrained=not bool(os.getenv("FATE_PREPARED")),
        weights=str(args.backbone_weights.resolve()),
        drop_path_rate=args.drop_path_rate,
    )
    decoder = DecoderConfig(
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        bins_strategy="linear",
        norm_strategy="linear",
        backbone_out_layers=BackboneLayersSet(backbone_out_layers),
        type="linear",
        n_output_channels=256,
        use_batchnorm=decoder_norm == "syncbn",
        use_cls_token=False,
    )
    autocast_dtype = torch.bfloat16 if args.autocast_dtype == "bfloat16" else torch.float32
    model = make_depther_from_config(
        backbone,
        decoder,
        checkpoint_path=None,
        autocast_dtype=autocast_dtype,
        freeze_backbone=False,
    )
    if decoder_norm == "groupnorm":
        channels = int(model.decoder.channels)
        groups = min(32, channels)
        while channels % groups != 0:
            groups -= 1
        model.decoder.batchnorm_layer = nn.GroupNorm(groups, channels)
    if any(key.startswith("encoder.") or key.startswith("decoder.") for key in checkpoint_state):
        model.load_state_dict(checkpoint_state, strict=True)
    else:
        model.decoder.load_state_dict(checkpoint_state, strict=True)
    model._exploratory_decoder_config = {
        "checkpoint_conv_in_channels": int(conv_weight.shape[1]),
        "backbone_out_layers": backbone_out_layers,
        "decoder_norm": decoder_norm,
        "use_batchnorm": decoder_norm == "syncbn",
        "inferred_backbone_out_layers": inferred_layers,
        "inferred_decoder_norm": inferred_norm,
        "inferred_use_batchnorm": inferred_norm == "syncbn",
    }
    return model.cuda()


def forward_scores(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    with model.autocast_ctx():
        return model.decoder(model.encoder(images)).float()


def scores_to_probabilities(scores: torch.Tensor, space: str = "decoder_native") -> torch.Tensor:
    if space == "decoder_native":
        weights = F.relu(scores) + 0.1
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    if space == "historical_raw_softmax":
        return scores.softmax(dim=1)
    raise ValueError(f"Unknown Soft-KL space: {space}")


def scores_to_depth(model: nn.Module, scores: torch.Tensor) -> torch.Tensor:
    with model.autocast_ctx():
        return model.features_to_depth(scores).float()


def collect_norm_affine_params(
    model: nn.Module, adaptation_scope: str = "all_norm"
) -> tuple[list[nn.Parameter], list[str]]:
    params: list[nn.Parameter] = []
    names: list[str] = []
    for module_name, module in model.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        if adaptation_scope == "backbone_norm" and not module_name.startswith("encoder."):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in {"weight", "bias"}:
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError("No norm affine parameters found for Soft-KL")
    return params, names


def configure_norm_adaptation(
    model: nn.Module, adaptation_scope: str = "all_norm"
) -> tuple[list[nn.Parameter], list[str]]:
    model.eval()
    model.requires_grad_(False)
    for module_name, module in model.named_modules():
        if isinstance(module, NORM_TYPES):
            if adaptation_scope == "backbone_norm" and not module_name.startswith("encoder."):
                continue
            module.requires_grad_(True)
    return collect_norm_affine_params(model, adaptation_scope)


def keep_batchnorm_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()


def enable_independent_sample_drop(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        if hasattr(module, "independent_sample_drop"):
            module.independent_sample_drop = True
            count += 1
    if count == 0:
        raise RuntimeError("DINOv3 backbone does not expose independent_sample_drop")
    return count


def configure_tta_drop_path_profile(model: nn.Module, args: argparse.Namespace) -> dict[str, Any]:
    blocks = [module for module in model.modules() if hasattr(module, "sample_drop_ratio")]
    if not blocks:
        raise RuntimeError("DINOv3 backbone does not expose sample_drop_ratio")
    profile = getattr(args, "tta_drop_path_profile", "checkpoint_constant")
    original = [float(module.sample_drop_ratio) for module in blocks]
    if profile == "linear_to_rate":
        rates = torch.linspace(0.0, float(args.drop_path_rate), len(blocks)).tolist()
        for module, rate in zip(blocks, rates):
            module.sample_drop_ratio = float(rate)
    elif profile == "checkpoint_constant":
        rates = original
    else:
        raise ValueError(profile)
    return {
        "profile": profile,
        "num_blocks": len(blocks),
        "original_rates": original,
        "active_rates": rates,
        "active_rate_sum": float(sum(rates)),
        "expected_residual_branch_drops": float(2.0 * sum(rates)),
    }


class DepthAdapter:
    def __init__(self, model: nn.Module, args: argparse.Namespace):
        self.model = model
        self.args = args
        self.drop_path_profile = configure_tta_drop_path_profile(model, args)
        self.source_state = copy.deepcopy(model.state_dict())
        self.params: list[nn.Parameter] = []
        self.param_names: list[str] = []
        self.optimizer: torch.optim.Optimizer | None = None
        self.optimizer_state: dict[str, Any] | None = None
        self.independent_drop_modules = 0
        self.current_probs: torch.Tensor | None = None
        self.sar_ema: float | None = None
        self.diagnostics = {
            "updates": 0,
            "adaptation_loss_sum": 0.0,
            "kl_sum": 0.0,
            "grad_norm_sum": 0.0,
            "param_delta_sum": 0.0,
            "num_selected": 0,
            "num_reliable": 0,
            "num_used": 0,
            "sar_first_steps": 0,
            "sar_second_steps": 0,
            "sar_restores": 0,
            "sar_resets": 0,
            "sar_first_fallbacks": 0,
            "sar_second_fallbacks": 0,
            "eata_fallback_batches": 0,
            "eata_fallback_samples": 0,
            "entropy_loss_sum": 0.0,
            "ewc_loss_sum": 0.0,
            "positive_score_fraction_sum": 0.0,
            "decoder_native_entropy_sum": 0.0,
            "raw_softmax_entropy_sum": 0.0,
            "spatial_support_fraction_sum": 0.0,
        }
        self.fishers: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        self.fisher_metadata: dict[str, Any] | None = None
        self.configure()

    def configure(self) -> None:
        self.model.load_state_dict(self.source_state, strict=True)
        self.current_probs = None
        self.sar_ema = None
        if self.args.method == "no_adapt":
            self.model.eval()
            self.model.requires_grad_(False)
            return
        self.params, self.param_names = configure_norm_adaptation(
            self.model, getattr(self.args, "adaptation_scope", "all_norm")
        )
        if self.args.method == "soft_kl":
            self.independent_drop_modules = enable_independent_sample_drop(self.model)
        if self.args.method in {"sar", "sar_fallback"}:
            self.optimizer = SAMLite(
                self.params,
                torch.optim.SGD,
                lr=self.args.lr,
                momentum=0.9,
                rho=self.args.sar_rho,
            )
        else:
            self.optimizer = torch.optim.SGD(self.params, lr=self.args.lr, momentum=0.9)
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        if self.args.method == "eata_fisher_fallback":
            fisher_path = getattr(self.args, "eata_fisher_path", None)
            if fisher_path is None:
                raise RuntimeError("--eata-fisher-path is required for eata_fisher_fallback")
            self.fishers, self.fisher_metadata = load_eata_fisher(
                Path(fisher_path),
                self.model,
                self.param_names,
                expected_source_checkpoint=Path(self.args.source_checkpoint),
            )

    def reset_scene(self) -> None:
        self.model.load_state_dict(self.source_state, strict=True)
        self.current_probs = None
        self.sar_ema = None
        if self.args.method == "no_adapt":
            self.model.eval()
            return
        configure_norm_adaptation(self.model, getattr(self.args, "adaptation_scope", "all_norm"))
        if self.args.method == "soft_kl":
            enable_independent_sample_drop(self.model)
        assert self.optimizer is not None and self.optimizer_state is not None
        self.optimizer.load_state_dict(self.optimizer_state)

    def _snapshot_params(self) -> list[torch.Tensor]:
        return [param.detach().clone() for param in self.params]

    def _grad_norm(self, device: torch.device) -> torch.Tensor:
        terms = [
            param.grad.detach().float().square().sum() for param in self.params if param.grad is not None
        ]
        return torch.sqrt(torch.stack(terms).sum()) if terms else torch.zeros((), device=device)

    def _update_norm(self, before: list[torch.Tensor]) -> torch.Tensor:
        terms = [(param.detach() - old).float().square().sum() for param, old in zip(self.params, before)]
        return torch.sqrt(torch.stack(terms).sum())

    def _record_update(
        self,
        loss: torch.Tensor,
        grad_norm: torch.Tensor,
        update_norm: torch.Tensor,
    ) -> None:
        self.diagnostics["updates"] += 1
        self.diagnostics["adaptation_loss_sum"] += float(loss.detach().item())
        self.diagnostics["grad_norm_sum"] += float(grad_norm.detach().item())
        self.diagnostics["param_delta_sum"] += float(update_norm.detach().item())

    @staticmethod
    def _sample_entropy(scores: torch.Tensor) -> torch.Tensor:
        probs = scores_to_probabilities(scores, "decoder_native").clamp_min(1e-8)
        return -(probs * probs.log()).sum(dim=1).flatten(1).mean(dim=1)

    def forward(self, images: torch.Tensor, spatial_support: torch.Tensor | None = None) -> torch.Tensor:
        if self.args.method == "no_adapt":
            self.model.eval()
            with torch.no_grad():
                return forward_scores(self.model, images)
        output = None
        for _ in range(self.args.steps):
            if self.args.method == "tent":
                output = self._tent_step(images)
            elif self.args.method == "eata":
                output = self._eata_step(images)
            elif self.args.method == "eata_fisher_fallback":
                output = self._eata_fisher_fallback_step(images)
            elif self.args.method == "sar":
                output = self._sar_step(images)
            elif self.args.method == "sar_fallback":
                output = self._sar_fallback_step(images)
            elif self.args.method == "soft_kl":
                output = self._soft_kl_step(images, spatial_support=spatial_support)
            elif self.args.method == "spa":
                output = self._spa_step(images)
            else:
                raise ValueError(self.args.method)
        assert output is not None
        return output

    @torch.enable_grad()
    def _tent_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        scores = forward_scores(self.model, images)
        entropy = self._sample_entropy(scores)
        loss = entropy.mean()
        count = int(scores.shape[0])
        self.diagnostics["num_selected"] += count
        self.diagnostics["num_reliable"] += count
        self.diagnostics["num_used"] += count
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad(set_to_none=True)
        self._record_update(loss, grad_norm, update_norm)
        return scores.detach()

    @torch.enable_grad()
    def _eata_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        scores = forward_scores(self.model, images)
        entropy = self._sample_entropy(scores)
        margin = self.args.eata_margin if self.args.eata_margin > 0 else 0.4 * math.log(scores.shape[1])
        reliable = entropy < margin
        self.diagnostics["num_selected"] += int(scores.shape[0])
        self.diagnostics["num_reliable"] += int(reliable.sum().item())
        probs = scores_to_probabilities(scores, "decoder_native").mean(dim=(2, 3))
        selected_entropy = entropy[reliable]
        selected_probs = probs[reliable]
        if self.current_probs is not None and selected_probs.numel() > 0:
            cosine = F.cosine_similarity(self.current_probs.unsqueeze(0), selected_probs, dim=1)
            nonredundant = torch.abs(cosine) < self.args.eata_d_margin
            selected_entropy = selected_entropy[nonredundant]
            selected_probs = selected_probs[nonredundant]
        if selected_probs.numel() > 0:
            with torch.no_grad():
                batch_prob = selected_probs.mean(dim=0)
                self.current_probs = (
                    batch_prob.detach()
                    if self.current_probs is None
                    else 0.9 * self.current_probs + 0.1 * batch_prob.detach()
                )
        if selected_entropy.numel() > 0:
            self.diagnostics["num_used"] += int(selected_entropy.numel())
            coeff = 1.0 / torch.exp(selected_entropy.detach() - margin)
            loss = (selected_entropy * coeff).mean()
            before = self._snapshot_params()
            loss.backward()
            grad_norm = self._grad_norm(images.device)
            self.optimizer.step()
            update_norm = self._update_norm(before)
            self._record_update(loss, grad_norm, update_norm)
        self.optimizer.zero_grad(set_to_none=True)
        return scores.detach()

    @torch.enable_grad()
    def _eata_fisher_fallback_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None and self.fishers is not None
        self.model.eval()
        scores = forward_scores(self.model, images)
        entropy = self._sample_entropy(scores)
        margin = self.args.eata_margin if self.args.eata_margin > 0 else 0.4 * math.log(scores.shape[1])
        reliable = entropy < margin
        self.diagnostics["num_selected"] += int(scores.shape[0])
        self.diagnostics["num_reliable"] += int(reliable.sum().item())
        probs = scores_to_probabilities(scores, "decoder_native").mean(dim=(2, 3))
        selected_entropy = entropy[reliable]
        selected_probs = probs[reliable]
        if self.current_probs is not None and selected_probs.numel() > 0:
            cosine = F.cosine_similarity(self.current_probs.unsqueeze(0), selected_probs, dim=1)
            nonredundant = torch.abs(cosine) < self.args.eata_d_margin
            selected_entropy = selected_entropy[nonredundant]
            selected_probs = selected_probs[nonredundant]
        if selected_entropy.numel() == 0:
            selected_entropy = entropy
            selected_probs = probs
            self.diagnostics["eata_fallback_batches"] += 1
            self.diagnostics["eata_fallback_samples"] += int(scores.shape[0])
        with torch.no_grad():
            batch_prob = selected_probs.mean(dim=0)
            self.current_probs = (
                batch_prob.detach()
                if self.current_probs is None
                else 0.9 * self.current_probs + 0.1 * batch_prob.detach()
            )
        self.diagnostics["num_used"] += int(selected_entropy.numel())
        coeff = 1.0 / torch.exp(selected_entropy.detach() - margin)
        entropy_term = (selected_entropy * coeff).mean()
        ewc_term = ewc_loss(self.model, self.fishers, self.args.fisher_alpha)
        loss = entropy_term + ewc_term
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad(set_to_none=True)
        self.diagnostics["entropy_loss_sum"] += float(entropy_term.detach().item())
        self.diagnostics["ewc_loss_sum"] += float(ewc_term.detach().item())
        self._record_update(loss, grad_norm, update_norm)
        return scores.detach()

    @torch.enable_grad()
    def _sar_step(self, images: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.optimizer, SAMLite)
        self.model.eval()
        scores = forward_scores(self.model, images)
        entropy = self._sample_entropy(scores)
        margin = self.args.sar_margin if self.args.sar_margin > 0 else 0.4 * math.log(scores.shape[1])
        reliable = entropy < margin
        self.diagnostics["num_selected"] += int(scores.shape[0])
        self.diagnostics["num_reliable"] += int(reliable.sum().item())
        if not reliable.any():
            self.optimizer.zero_grad(set_to_none=True)
            return scores.detach()
        before = self._snapshot_params()
        entropy[reliable].mean().backward()
        self.diagnostics["sar_first_steps"] += 1
        self.optimizer.first_step(zero_grad=True)
        second_scores = forward_scores(self.model, images)
        second_entropy = self._sample_entropy(second_scores)[reliable]
        reliable_second = second_entropy < margin
        if reliable_second.any():
            second_loss = second_entropy[reliable_second].mean()
            self.diagnostics["num_used"] += int(reliable_second.sum().item())
            value = float(second_loss.detach().item())
            self.sar_ema = value if self.sar_ema is None else 0.9 * self.sar_ema + 0.1 * value
            second_loss.backward()
            grad_norm = self._grad_norm(images.device)
            self.optimizer.second_step(zero_grad=True, step=True)
            self.diagnostics["sar_second_steps"] += 1
            self.diagnostics["sar_restores"] += 1
            update_norm = self._update_norm(before)
            self._record_update(second_loss, grad_norm, update_norm)
        else:
            self.optimizer.second_step(zero_grad=True, step=False)
            self.diagnostics["sar_restores"] += 1
        if any("old_p" in self.optimizer.state[param] for param in self.params):
            raise RuntimeError("SAR failed to restore perturbed parameters")
        if self.sar_ema is not None and self.sar_ema < self.args.sar_reset_threshold:
            self.diagnostics["sar_resets"] += 1
            self.reset_scene()
        return scores.detach()

    @torch.enable_grad()
    def _sar_fallback_step(self, images: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.optimizer, SAMLite)
        self.model.eval()
        scores = forward_scores(self.model, images)
        entropy = self._sample_entropy(scores)
        margin = self.args.sar_margin if self.args.sar_margin > 0 else 0.4 * math.log(scores.shape[1])
        reliable = entropy < margin
        self.diagnostics["num_selected"] += int(scores.shape[0])
        self.diagnostics["num_reliable"] += int(reliable.sum().item())
        first_mask = reliable
        if not first_mask.any():
            first_mask = torch.ones_like(reliable, dtype=torch.bool)
            self.diagnostics["sar_first_fallbacks"] += 1
        before = self._snapshot_params()
        entropy[first_mask].mean().backward()
        self.diagnostics["sar_first_steps"] += 1
        self.optimizer.first_step(zero_grad=True)

        second_scores = forward_scores(self.model, images)
        second_entropy = self._sample_entropy(second_scores)[first_mask]
        second_reliable = second_entropy < margin
        if not second_reliable.any():
            second_reliable = torch.ones_like(second_entropy, dtype=torch.bool)
            self.diagnostics["sar_second_fallbacks"] += 1
        second_loss = second_entropy[second_reliable].mean()
        self.diagnostics["num_used"] += int(second_reliable.sum().item())
        value = float(second_loss.detach().item())
        self.sar_ema = value if self.sar_ema is None else 0.9 * self.sar_ema + 0.1 * value
        second_loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.second_step(zero_grad=True, step=True)
        self.diagnostics["sar_second_steps"] += 1
        self.diagnostics["sar_restores"] += 1
        update_norm = self._update_norm(before)
        self._record_update(second_loss, grad_norm, update_norm)
        if any("old_p" in self.optimizer.state[param] for param in self.params):
            raise RuntimeError("SAR fallback failed to restore perturbed parameters")
        if self.sar_ema < self.args.sar_reset_threshold:
            self.diagnostics["sar_resets"] += 1
            self.reset_scene()
        return scores.detach()

    @torch.enable_grad()
    def _soft_kl_step(
        self, images: torch.Tensor, spatial_support: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.optimizer is not None
        soft_kl_space = getattr(self.args, "soft_kl_space", "decoder_native")
        self.model.eval()
        with torch.no_grad():
            teacher_scores = forward_scores(self.model, images)
            teacher_prob = scores_to_probabilities(teacher_scores, soft_kl_space)

        self.model.train()
        keep_batchnorm_eval(self.model)
        student_scores = forward_scores(self.model, images)
        student_prob = scores_to_probabilities(student_scores, soft_kl_space)
        pixel_kl = F.kl_div(
            student_prob.clamp_min(1e-8).log(),
            teacher_prob.detach(),
            reduction="none",
        ).sum(dim=1)
        if spatial_support is None:
            loss = pixel_kl.mean()
            support_fraction = 1.0
        else:
            support = F.interpolate(
                spatial_support.float(),
                size=pixel_kl.shape[-2:],
                mode="nearest",
            )[:, 0]
            support = support > 0.5
            support_count = support.sum().clamp_min(1)
            loss = pixel_kl.masked_select(support).sum() / support_count
            support_fraction = float(support.float().mean().detach().item())
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm(images.device)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        param_delta = self._update_norm(before)

        self._record_update(loss, grad_norm, param_delta)
        self.diagnostics["kl_sum"] += float(loss.detach().item())
        with torch.no_grad():
            decoder_prob = scores_to_probabilities(teacher_scores, "decoder_native")
            raw_prob = scores_to_probabilities(teacher_scores, "historical_raw_softmax")
            decoder_entropy = -(decoder_prob * decoder_prob.clamp_min(1e-8).log()).sum(dim=1).mean()
            raw_entropy = -(raw_prob * raw_prob.clamp_min(1e-8).log()).sum(dim=1).mean()
            self.diagnostics["positive_score_fraction_sum"] += float(
                (teacher_scores > 0).float().mean().item()
            )
            self.diagnostics["decoder_native_entropy_sum"] += float(decoder_entropy.item())
            self.diagnostics["raw_softmax_entropy_sum"] += float(raw_entropy.item())
            self.diagnostics["spatial_support_fraction_sum"] += support_fraction
        return teacher_scores.detach()

    @torch.enable_grad()
    def _spa_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        with torch.no_grad():
            teacher_scores = forward_scores(self.model, images)
            teacher_depth = scores_to_depth(self.model, teacher_scores)
        weak_inputs = (
            low_frequency_mask_view(images, alpha=self.args.spa_alpha, mask_ratio=self.args.spa_mask_ratio),
            gaussian_noise_view(images, gamma=self.args.spa_gamma),
        )
        losses = []
        for weak_images in weak_inputs:
            weak_scores = forward_scores(self.model, weak_images)
            weak_depth = scores_to_depth(self.model, weak_scores)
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
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad(set_to_none=True)
        count = int(images.shape[0])
        self.diagnostics["num_selected"] += count
        self.diagnostics["num_reliable"] += count
        self.diagnostics["num_used"] += count
        self._record_update(loss, grad_norm, update_norm)
        return teacher_scores.detach()

    def diagnostics_summary(self) -> dict[str, Any]:
        updates = int(self.diagnostics["updates"])
        return {
            "updates": updates,
            "mean_adaptation_loss": self.diagnostics["adaptation_loss_sum"] / updates if updates else None,
            "mean_kl": self.diagnostics["kl_sum"] / updates
            if updates and self.args.method == "soft_kl"
            else None,
            "mean_spa_metric_depth_l1": (
                self.diagnostics["adaptation_loss_sum"] / updates
                if updates and self.args.method == "spa"
                else None
            ),
            "mean_grad_norm": self.diagnostics["grad_norm_sum"] / updates if updates else None,
            "mean_param_delta": self.diagnostics["param_delta_sum"] / updates if updates else None,
            "num_selected": int(self.diagnostics["num_selected"]),
            "num_reliable": int(self.diagnostics["num_reliable"]),
            "num_used": int(self.diagnostics["num_used"]),
            "sar_first_steps": int(self.diagnostics["sar_first_steps"]),
            "sar_second_steps": int(self.diagnostics["sar_second_steps"]),
            "sar_restores": int(self.diagnostics["sar_restores"]),
            "sar_resets": int(self.diagnostics["sar_resets"]),
            "sar_first_fallbacks": int(self.diagnostics["sar_first_fallbacks"]),
            "sar_second_fallbacks": int(self.diagnostics["sar_second_fallbacks"]),
            "eata_fallback_batches": int(self.diagnostics["eata_fallback_batches"]),
            "eata_fallback_samples": int(self.diagnostics["eata_fallback_samples"]),
            "mean_entropy_loss": self.diagnostics["entropy_loss_sum"] / updates if updates else None,
            "mean_ewc_loss": self.diagnostics["ewc_loss_sum"] / updates if updates else None,
            "fisher_metadata": self.fisher_metadata,
            "mean_positive_score_fraction": self.diagnostics["positive_score_fraction_sum"] / updates
            if updates
            else None,
            "mean_decoder_native_entropy": self.diagnostics["decoder_native_entropy_sum"] / updates
            if updates
            else None,
            "mean_raw_softmax_entropy": self.diagnostics["raw_softmax_entropy_sum"] / updates
            if updates
            else None,
            "mean_spatial_support_fraction": self.diagnostics["spatial_support_fraction_sum"] / updates
            if updates
            else None,
            "soft_kl_space": getattr(self.args, "soft_kl_space", "decoder_native"),
            "autocast_dtype": getattr(self.args, "autocast_dtype", "bfloat16"),
            "decoder_config": getattr(self.model, "_exploratory_decoder_config", None),
            "drop_path_profile": self.drop_path_profile,
            "independent_drop_modules": self.independent_drop_modules,
            "num_adapt_param_tensors": len(self.params),
            "adaptation_scope": getattr(self.args, "adaptation_scope", "all_norm"),
            "first_adapt_params": self.param_names[:8],
        }
