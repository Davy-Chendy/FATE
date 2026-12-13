"""Self-bootstrapping test-time adaptation primitives.

The classification adapter follows the SPA ViT recipe. Dense-task evaluators
reuse the geometry-preserving views and provide task-native losses locally.
"""

from __future__ import annotations

import copy
import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm)


def configure_norm_affine(model: nn.Module) -> tuple[list[nn.Parameter], list[str]]:
    """Freeze a model except affine parameters in normalization layers."""

    model.eval()
    model.requires_grad_(False)
    params: list[nn.Parameter] = []
    names: list[str] = []
    for module_name, module in model.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name in ("weight", "bias"):
            param = getattr(module, param_name, None)
            if param is None:
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError("SPA requires at least one normalization affine parameter")
    return params, names


def _center_frequency_mask(
    x: torch.Tensor,
    *,
    alpha: float,
    mask_ratio: float,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"SPA expects BCHW input, got shape={tuple(x.shape)}")
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError(f"mask_ratio must be in [0, 1], got {mask_ratio}")

    batch, channels, height, width = x.shape
    prompt_h = max(1, int(height * alpha))
    prompt_w = max(1, int(width * alpha))
    top = (height - prompt_h) // 2
    left = (width - prompt_w) // 2

    mask = torch.ones((batch, channels, height, width), device=x.device, dtype=x.dtype)
    # Draw the full tensor before selecting the low-frequency window.  This is
    # intentionally the same RNG order as the released classification code.
    keep = torch.empty_like(x).bernoulli_(1.0 - mask_ratio)
    mask[..., top : top + prompt_h, left : left + prompt_w] = keep[
        ..., top : top + prompt_h, left : left + prompt_w
    ]

    # Match the official implementation's Hermitian-symmetry construction so
    # inverse FFT remains real while each frequency pair shares one draw.
    start_h = 1 - (height % 2)
    start_w = 1 - (width % 2)
    sub = mask[..., start_h:, start_w:].clone()
    half_h = sub.shape[-2] // 2
    half_w = sub.shape[-1] // 2
    if half_h:
        sub[..., -half_h:, :] = 1
    sub[..., half_h, :half_w] = 1
    sub = sub * torch.flip(sub, dims=(-2, -1))
    mask[..., start_h:, start_w:] = sub
    return mask


def low_frequency_mask_view(
    x: torch.Tensor,
    *,
    alpha: float = 0.2,
    mask_ratio: float = 0.2,
) -> torch.Tensor:
    """Mask random amplitudes only inside the centered low-frequency region."""

    fft = torch.fft.fft2(x, dim=(-2, -1))
    amplitude = torch.fft.fftshift(torch.abs(fft), dim=(-2, -1))
    phase = torch.angle(fft)
    amplitude = amplitude * _center_frequency_mask(x, alpha=alpha, mask_ratio=mask_ratio)
    amplitude = torch.fft.ifftshift(amplitude, dim=(-2, -1))
    rebuilt = torch.polar(amplitude, phase)
    return torch.fft.ifft2(rebuilt, dim=(-2, -1), s=x.shape[-2:]).real


def gaussian_noise_view(x: torch.Tensor, *, gamma: float = 0.1) -> torch.Tensor:
    """Apply the fixed high-frequency noise branch used by dense SPA tasks."""

    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    noise = torch.randn_like(x)
    return ((1.0 - gamma) * x + gamma * noise).clamp_(-1.0, 1.0)


class LearnablePatchNoise(nn.Module):
    """Per-patch adversarial noise strength from the SPA classification recipe."""

    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        patch_size: tuple[int, int],
        gamma: float = 0.4,
    ) -> None:
        super().__init__()
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        self.image_size = tuple(int(v) for v in image_size)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.gamma = float(gamma)
        grid_h = math.ceil(self.image_size[0] / self.patch_size[0])
        grid_w = math.ceil(self.image_size[1] / self.patch_size[1])
        self.alpha = nn.Parameter(torch.full((grid_h, grid_w), math.sqrt(self.gamma)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape[-2:]) != self.image_size:
            raise ValueError(
                f"classification SPA noise was initialized for {self.image_size}, got {tuple(x.shape[-2:])}"
            )
        patch_h, patch_w = self.patch_size
        strength = self.alpha.square().repeat_interleave(patch_h, 0).repeat_interleave(patch_w, 1)
        strength = strength[: x.shape[-2], : x.shape[-1]].to(device=x.device, dtype=x.dtype)
        strength = strength.view(1, 1, x.shape[-2], x.shape[-1])
        # The released classification implementation samples one patch-noise
        # image and broadcasts it across the batch.
        noise = torch.randn((1, *x.shape[1:]), device=x.device, dtype=x.dtype)
        return ((1.0 - strength) * x + strength * noise).clamp_(-1.0, 1.0)

    @torch.no_grad()
    def constrain_(self) -> None:
        current = self.alpha.square().mean().clamp_min(1e-12)
        self.alpha.mul_(math.sqrt(self.gamma) / current.sqrt())
        self.alpha.clamp_(-1.0, 1.0)


def categorical_kl_per_item(weak_logits: torch.Tensor, strong_logits: torch.Tensor) -> torch.Tensor:
    """KL(strong || weak), leaving all non-class dimensions unreduced."""

    if weak_logits.shape != strong_logits.shape:
        raise ValueError(f"logit shape mismatch: {weak_logits.shape} != {strong_logits.shape}")
    return F.kl_div(
        weak_logits.log_softmax(dim=1),
        strong_logits.detach().softmax(dim=1),
        reduction="none",
    ).sum(dim=1)


def bernoulli_kl_per_entry(weak_logits: torch.Tensor, strong_logits: torch.Tensor) -> torch.Tensor:
    """Bernoulli KL(strong || weak) for independent sigmoid outputs."""

    if weak_logits.shape != strong_logits.shape:
        raise ValueError(f"logit shape mismatch: {weak_logits.shape} != {strong_logits.shape}")
    target = strong_logits.detach().sigmoid().clamp(1e-6, 1.0 - 1e-6)
    weak_log_p = F.logsigmoid(weak_logits)
    weak_log_not_p = F.logsigmoid(-weak_logits)
    return target * (target.log() - weak_log_p) + (1.0 - target) * ((1.0 - target).log() - weak_log_not_p)


def metric_depth_l1_loss(
    weak_depth: torch.Tensor,
    strong_depth: torch.Tensor,
    *,
    weight: float = 0.01,
) -> torch.Tensor:
    """Same-position metric-depth regression consistency used by dense SPA."""

    if weak_depth.shape != strong_depth.shape:
        raise ValueError(f"depth shape mismatch: {weak_depth.shape} != {strong_depth.shape}")
    valid = torch.isfinite(weak_depth) & torch.isfinite(strong_depth.detach())
    if not valid.any():
        raise RuntimeError("SPA depth consistency has no finite prediction pairs")
    return F.l1_loss(weak_depth[valid], strong_depth.detach()[valid]) * weight


def _patch_size_tuple(value: int | Iterable[int]) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    values = tuple(int(v) for v in value)
    if len(values) != 2:
        raise ValueError(f"patch size must have two elements, got {values}")
    return values


class ClassificationSPA(nn.Module):
    """Online prequential SPA adapter for ViT-like image classifiers."""

    def __init__(
        self,
        model: nn.Module,
        *,
        image_size: tuple[int, int] = (224, 224),
        patch_size: int | tuple[int, int] = 16,
        alpha: float = 0.2,
        mask_ratio: float = 0.2,
        gamma: float = 0.4,
        norm_lr: float = 0.01,
        projector_lr: float = 0.05,
        noise_lr: float = 1.0,
        momentum: float = 0.9,
    ) -> None:
        super().__init__()
        required = ("spa_feature_dim", "spa_forward_features", "spa_forward_head")
        missing = [name for name in required if not hasattr(model, name)]
        if missing:
            raise TypeError(f"classification model lacks SPA interface: {missing}")
        self.model = model
        self.alpha = float(alpha)
        self.mask_ratio = float(mask_ratio)
        self.gamma = float(gamma)
        self.norm_params, self.param_names = configure_norm_affine(self.model)

        feature_dim = int(model.spa_feature_dim)
        self.projector = nn.Linear(feature_dim, feature_dim, bias=False).to(next(model.parameters()).device)
        nn.init.eye_(self.projector.weight)
        self.patch_noise = LearnablePatchNoise(
            image_size=tuple(int(v) for v in image_size),
            patch_size=_patch_size_tuple(patch_size),
            gamma=self.gamma,
        ).to(next(model.parameters()).device)
        self.optimizer = torch.optim.SGD(
            [
                {"params": self.norm_params, "lr": norm_lr},
                {"params": self.projector.parameters(), "lr": projector_lr},
            ],
            momentum=momentum,
        )
        self.noise_optimizer = torch.optim.SGD(
            self.patch_noise.parameters(), lr=noise_lr, momentum=momentum
        )
        self._initial_state = copy.deepcopy(self.state_dict())
        self._initial_optimizer = copy.deepcopy(self.optimizer.state_dict())
        self._initial_noise_optimizer = copy.deepcopy(self.noise_optimizer.state_dict())
        self.stats = self._empty_stats()

    @staticmethod
    def _empty_stats() -> dict[str, float | int]:
        return {
            "batches": 0,
            "updates": 0,
            "low_selected": 0,
            "high_selected": 0,
            "empty_batches": 0,
            "loss_sum": 0.0,
            "grad_norm_sum": 0.0,
            "update_norm_sum": 0.0,
        }

    def reset(self) -> None:
        self.load_state_dict(self._initial_state, strict=True)
        self.optimizer.load_state_dict(self._initial_optimizer)
        self.noise_optimizer.load_state_dict(self._initial_noise_optimizer)
        self.stats = self._empty_stats()
        self.model.eval()

    def _weak_logits(self, x: torch.Tensor) -> torch.Tensor:
        features = self.model.spa_forward_features(x)
        return self.model.spa_forward_head(self.projector(features))

    @staticmethod
    def _selected_loss(
        weak_logits: torch.Tensor, strong_logits: torch.Tensor
    ) -> tuple[torch.Tensor | None, int]:
        strong_conf = strong_logits.detach().softmax(dim=1).amax(dim=1)
        weak_conf = weak_logits.detach().softmax(dim=1).amax(dim=1)
        selected = strong_conf > weak_conf
        count = int(selected.sum().item())
        if count == 0:
            return None, 0
        per_item = categorical_kl_per_item(weak_logits, strong_logits)
        return per_item[selected].mean(), count

    @torch.enable_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        self.stats["batches"] += 1
        with torch.no_grad():
            strong_logits = self.model(x)

        low_x = low_frequency_mask_view(x, alpha=self.alpha, mask_ratio=self.mask_ratio)
        high_x = self.patch_noise(x)
        low_logits = self._weak_logits(low_x)
        high_logits = self._weak_logits(high_x)
        low_loss, low_count = self._selected_loss(low_logits, strong_logits)
        high_loss, high_count = self._selected_loss(high_logits, strong_logits)
        self.stats["low_selected"] += low_count
        self.stats["high_selected"] += high_count
        losses = [loss for loss in (low_loss, high_loss) if loss is not None]
        if not losses:
            self.optimizer.zero_grad(set_to_none=True)
            self.noise_optimizer.zero_grad(set_to_none=True)
            self.stats["empty_batches"] += 1
            return strong_logits.detach()

        loss = torch.stack(losses).sum()
        tracked = [*self.norm_params, self.projector.weight]
        before = [param.detach().clone() for param in tracked]
        self.optimizer.zero_grad(set_to_none=True)
        self.noise_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.patch_noise.alpha.grad is not None:
            self.patch_noise.alpha.grad.neg_()
        grad_sq = sum(
            (param.grad.detach().float().square().sum() for param in tracked if param.grad is not None),
            torch.zeros((), device=x.device),
        )
        self.optimizer.step()
        self.noise_optimizer.step()
        self.patch_noise.constrain_()
        with torch.no_grad():
            update_sq = sum(
                ((param - old).float().square().sum() for param, old in zip(tracked, before)),
                torch.zeros((), device=x.device),
            )
        self.stats["updates"] += 1
        self.stats["loss_sum"] += float(loss.detach().item())
        self.stats["grad_norm_sum"] += float(grad_sq.sqrt().item())
        self.stats["update_norm_sum"] += float(update_sq.sqrt().item())
        return strong_logits.detach()
