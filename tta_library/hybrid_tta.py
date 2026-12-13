"""Faithful ViT port of the base Hybrid-TTA method (ICCV 2025).

This module intentionally contains no Hybrid-TTA++ multi-scale/flip path.  It
implements the paper-defined adapter-only efficient update, while retaining
the released code's 10-sample WMA DDSD statistic.  See the workstream handoff
for the two documented corrections to the released implementation.
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class HybridTTAConfig:
    """Published base-method hyperparameters (LR is selected externally)."""

    adapter_rank: int = 5
    mask_ratio: float = 0.6
    mask_patch_size: int = 32
    reconstruction_weight: float = 0.3
    teacher_momentum: float = 0.999
    threshold_momentum: float = 0.999
    wma_window_size: int = 10
    wma_margin: float = 0.1
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    mask_seed: int = 42

    def validate(self) -> None:
        if self.adapter_rank != 5:
            raise ValueError("Hybrid-TTA fixes the AdaptMLP bottleneck rank to 5")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in (0, 1)")
        if self.mask_patch_size != 32:
            raise ValueError("Hybrid-TTA fixes the coarse mask patch size to 32")
        if self.wma_window_size != 10:
            raise ValueError("The released Hybrid-TTA DDSD uses a 10-sample WMA window")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ParallelAdapter(nn.Module):
    """AdaptFormer-style MLP parallel branch used by Hybrid-TTA."""

    def __init__(self, embed_dim: int, rank: int = 5) -> None:
        super().__init__()
        self.down = nn.Linear(embed_dim, rank)
        self.activation = nn.GELU()
        self.up = nn.Linear(rank, embed_dim)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # This is the initialization intended by both the Hybrid-TTA adapter
        # class and AdaptFormer.  The released MiT constructor accidentally
        # overwrites the zero up-projection in a later recursive init pass.
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        with torch.no_grad():
            self.scale.fill_(1.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.activation(self.down(inputs)))


class MLPWithParallelAdapter(nn.Module):
    """Wrap a ViT block MLP without changing its initial source function."""

    def __init__(self, base_mlp: nn.Module, embed_dim: int, rank: int = 5) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        self.adapter = ParallelAdapter(embed_dim, rank)

    def forward(self, inputs: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.base_mlp(inputs, *args, **kwargs) + self.adapter(inputs)

    def forward_list(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """DINOv3 blocks call ``mlp.forward_list`` for nested inputs."""

        if hasattr(self.base_mlp, "forward_list"):
            base_outputs = self.base_mlp.forward_list(inputs)
        else:
            base_outputs = [self.base_mlp(item) for item in inputs]
        return [base + self.adapter(item) for base, item in zip(base_outputs, inputs)]


def _raw_backbone(segmentation_model: nn.Module) -> nn.Module:
    backbone = segmentation_model.backbone
    return getattr(backbone, "backbone", backbone)


def _patch_size(raw_backbone: nn.Module) -> int:
    value = getattr(raw_backbone.patch_embed, "patch_size", None)
    if value is None:
        raise AttributeError("ViT patch_embed.patch_size is required by Hybrid-TTA")
    if isinstance(value, Sequence):
        if len(value) != 2 or int(value[0]) != int(value[1]):
            raise ValueError(f"Hybrid-TTA expects square ViT patches, got {value}")
        value = value[0]
    return int(value)


def insert_parallel_adapters(
    segmentation_model: nn.Module,
    *,
    rank: int = 5,
) -> tuple[list[str], set[int]]:
    """Insert one rank-5 parallel adapter in every ViT block MLP.

    Returns adapter parameter names and the identities of all non-adapter
    parameters inside transformer blocks.  The latter are used to implement
    the paper-defined adapter-only efficient update.
    """

    raw = _raw_backbone(segmentation_model)
    blocks = getattr(raw, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise AttributeError("Hybrid-TTA requires a ViT backbone with .blocks")
    embed_dim = int(getattr(raw, "embed_dim", getattr(raw, "num_features", 0)))
    if embed_dim <= 0:
        raise AttributeError("Cannot infer ViT embedding dimension")

    for block in blocks:
        if isinstance(block.mlp, MLPWithParallelAdapter):
            raise RuntimeError("Hybrid-TTA adapters have already been inserted")
        block.mlp = MLPWithParallelAdapter(block.mlp, embed_dim, rank)

    adapter_names: list[str] = []
    block_non_adapter_ids: set[int] = set()
    for name, parameter in segmentation_model.named_parameters():
        if ".mlp.adapter." in name:
            adapter_names.append(name)
    adapter_ids = {id(parameter) for block in blocks for parameter in block.mlp.adapter.parameters()}
    for block in blocks:
        for parameter in block.parameters():
            if id(parameter) not in adapter_ids:
                block_non_adapter_ids.add(id(parameter))

    if not adapter_names:
        raise RuntimeError("Adapter insertion produced no named parameters")
    return adapter_names, block_non_adapter_ids


@dataclass
class MaskSample:
    token_mask: torch.Tensor
    pixel_mask: torch.Tensor
    coarse_shape: tuple[int, int]
    exact_patch_geometry: bool


class CoarseMaskGenerator:
    """Official 60%/32px random mask, generalized to fixed local geometry."""

    def __init__(self, ratio: float = 0.6, patch_size: int = 32, seed: int = 42) -> None:
        self.ratio = float(ratio)
        self.patch_size = int(patch_size)
        self.rng = np.random.RandomState(int(seed))

    def sample(
        self,
        image_size: tuple[int, int],
        token_size: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MaskSample:
        height, width = (int(image_size[0]), int(image_size[1]))
        token_h, token_w = (int(token_size[0]), int(token_size[1]))
        coarse_h = math.ceil(height / self.patch_size)
        coarse_w = math.ceil(width / self.patch_size)
        count = coarse_h * coarse_w
        masked = int(math.ceil(count * self.ratio))
        indices = self.rng.permutation(count)[:masked]
        coarse = np.zeros(count, dtype=np.float32)
        coarse[indices] = 1.0
        coarse_tensor = torch.from_numpy(coarse.reshape(1, 1, coarse_h, coarse_w))
        pixel_mask = F.interpolate(coarse_tensor, size=(height, width), mode="nearest")
        token_mask = F.interpolate(coarse_tensor, size=(token_h, token_w), mode="nearest")
        return MaskSample(
            token_mask=token_mask.to(device=device, dtype=dtype),
            pixel_mask=pixel_mask.to(device=device, dtype=dtype),
            coarse_shape=(coarse_h, coarse_w),
            exact_patch_geometry=(height % self.patch_size == 0 and width % self.patch_size == 0),
        )


class MIMAReconstructionDecoder(nn.Module):
    """Four-feature SimMIM decoder ported from the official SegFormer neck."""

    def __init__(
        self,
        in_channels: Sequence[int],
        *,
        embedding_dim: int = 768,
        encoder_stride: int,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("Hybrid-TTA MIMA requires exactly four intermediate features")
        self.projections = nn.ModuleList(
            nn.Linear(int(channels), int(embedding_dim)) for channels in in_channels
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 4, embedding_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(embedding_dim, encoder_stride * encoder_stride * 3, kernel_size=1),
            nn.PixelShuffle(encoder_stride),
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        projected = []
        for feature, projection in zip(features, self.projections):
            value = feature.flatten(2).transpose(1, 2)
            value = (
                projection(value)
                .transpose(1, 2)
                .reshape(feature.shape[0], -1, feature.shape[2], feature.shape[3])
            )
            if value.shape[-2:] != target_size:
                value = F.interpolate(value, size=target_size, mode="bilinear", align_corners=False)
            projected.append(value)
        return self.decoder(self.fuse(torch.cat(projected[::-1], dim=1)))


class HybridStudent(nn.Module):
    """Source segmentor plus AdaptMLP, trainable mask token, and MIMA decoder."""

    def __init__(self, segmentation_model: nn.Module, config: HybridTTAConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.segmentation_model = segmentation_model
        self.raw_backbone = _raw_backbone(segmentation_model)
        self.patch_size = _patch_size(self.raw_backbone)
        embed_dim = int(
            getattr(self.raw_backbone, "embed_dim", getattr(self.raw_backbone, "num_features", 0))
        )
        self.adapter_names, self.block_non_adapter_ids = insert_parallel_adapters(
            segmentation_model,
            rank=config.adapter_rank,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reconstruction_decoder = MIMAReconstructionDecoder(
            [embed_dim] * 4,
            embedding_dim=768,
            encoder_stride=self.patch_size,
        )
        self._active_token_mask: torch.Tensor | None = None
        self._mask_hook_handle = None

    def install_mask_hook(self) -> None:
        if self._mask_hook_handle is not None:
            raise RuntimeError("Mask hook is already installed")
        self._mask_hook_handle = self.raw_backbone.patch_embed.register_forward_hook(
            self._replace_masked_tokens
        )

    def remove_mask_hook(self) -> None:
        if self._mask_hook_handle is not None:
            self._mask_hook_handle.remove()
            self._mask_hook_handle = None

    def _replace_masked_tokens(self, _module, _inputs, output: torch.Tensor) -> torch.Tensor:
        mask = self._active_token_mask
        if mask is None:
            return output
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Unsupported patch embedding output type: {type(output)!r}")
        embed_dim = self.mask_token.shape[-1]
        if output.ndim == 4 and output.shape[-1] == embed_dim:  # BHWC
            if tuple(mask.shape[-2:]) != tuple(output.shape[1:3]):
                mask = F.interpolate(mask, size=output.shape[1:3], mode="nearest")
            weight = mask.permute(0, 2, 3, 1).to(dtype=output.dtype)
            token = self.mask_token.reshape(1, 1, 1, embed_dim).to(dtype=output.dtype)
        elif output.ndim == 4 and output.shape[1] == embed_dim:  # BCHW
            if tuple(mask.shape[-2:]) != tuple(output.shape[-2:]):
                mask = F.interpolate(mask, size=output.shape[-2:], mode="nearest")
            weight = mask.to(dtype=output.dtype)
            token = self.mask_token.reshape(1, embed_dim, 1, 1).to(dtype=output.dtype)
        elif output.ndim == 3 and output.shape[-1] == embed_dim:  # BNC
            flat = mask.flatten(2).transpose(1, 2)
            if flat.shape[1] != output.shape[1]:
                raise ValueError(f"Token mask length {flat.shape[1]} != patch tokens {output.shape[1]}")
            weight = flat.to(dtype=output.dtype)
            token = self.mask_token.to(dtype=output.dtype)
        else:
            raise ValueError(f"Unsupported patch embedding shape {tuple(output.shape)}")
        return output * (1.0 - weight) + token * weight

    @contextmanager
    def masking(self, token_mask: torch.Tensor):
        if self._active_token_mask is not None:
            raise RuntimeError("Nested Hybrid-TTA masking contexts are not supported")
        self._active_token_mask = token_mask
        try:
            yield
        finally:
            self._active_token_mask = None

    def extract_features(self, images: torch.Tensor) -> list[torch.Tensor]:
        backbone_wrapper = self.segmentation_model.backbone
        if hasattr(backbone_wrapper, "forward_features_nchw"):
            features = backbone_wrapper.forward_features_nchw(
                images,
                self.segmentation_model.out_indices,
            )
        else:
            features = self.raw_backbone.get_intermediate_layers(
                images,
                n=self.segmentation_model.out_indices,
                reshape=True,
                return_class_token=False,
                norm=True,
            )
        return list(features)

    def logits_from_features(
        self,
        features: Sequence[torch.Tensor],
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        logits = self.segmentation_model.seg_head(features)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        return self.segmentation_model(images)

    def masked_forward(
        self,
        images: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self.masking(token_mask):
            features = self.extract_features(images)
        logits = self.logits_from_features(features, images.shape[-2:])
        reconstruction = self.reconstruction_decoder(features)
        if reconstruction.shape[-2:] != images.shape[-2:]:
            raise RuntimeError(
                f"MIMA reconstruction shape {tuple(reconstruction.shape)} does not match "
                f"input {tuple(images.shape)}"
            )
        return logits, reconstruction


@dataclass(frozen=True)
class DDSDDecision:
    step: int
    mode: str
    segmentation_loss: float
    threshold_before: float
    threshold_after: float
    wma_loss: float | None


class DDSDController:
    """Released-code WMA shift detector with paper-defined FT/AT meanings."""

    def __init__(self, config: HybridTTAConfig) -> None:
        self.momentum = float(config.threshold_momentum)
        self.window_size = int(config.wma_window_size)
        self.margin = float(config.wma_margin)
        self.threshold = 0.0
        self.window: list[float] = []

    def observe(self, segmentation_loss: float) -> DDSDDecision:
        value = float(segmentation_loss)
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite segmentation loss: {value}")
        threshold_before = self.threshold
        self.window.append(value)
        wma_loss = None
        if len(self.window) < self.window_size:
            mode = "full"
        else:
            wma_loss = float(np.mean(self.window[-self.window_size :]))
            # Exact released-code inequality: equality remains full tuning.
            mode = "adapter" if wma_loss < (1.0 + self.margin) * threshold_before else "full"
        self.threshold = self.momentum * threshold_before + (1.0 - self.momentum) * value
        return DDSDDecision(
            step=len(self.window),
            mode=mode,
            segmentation_loss=value,
            threshold_before=threshold_before,
            threshold_after=self.threshold,
            wma_loss=wma_loss,
        )


def masked_rgb_l1(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    pixel_mask: torch.Tensor,
    *,
    valid_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Official masked-region RGB L1, with padding excluded locally."""

    if reconstruction.shape != target.shape:
        raise ValueError(f"reconstruction/target shape mismatch: {reconstruction.shape} vs {target.shape}")
    weight = pixel_mask
    if valid_size is not None:
        valid_h, valid_w = valid_size
        valid = torch.zeros_like(weight)
        valid[:, :, :valid_h, :valid_w] = 1.0
        weight = weight * valid
    denominator = weight.sum() * target.shape[1]
    if denominator.item() <= 0:
        raise RuntimeError("MIMA mask contains no valid pixels")
    return ((reconstruction - target).abs() * weight).sum() / denominator


def _norm(parameters: Iterable[torch.Tensor | None]) -> float:
    terms = [value.detach().float().square().sum() for value in parameters if value is not None]
    if not terms:
        return 0.0
    return float(torch.stack(terms).sum().sqrt().item())


class HybridTTAEngine:
    """One-sample online Hybrid-TTA state machine."""

    def __init__(
        self,
        source_model: nn.Module,
        *,
        learning_rate: float,
        config: HybridTTAConfig | None = None,
        mask_generator: CoarseMaskGenerator | None = None,
    ) -> None:
        self.config = config or HybridTTAConfig()
        self.config.validate()
        if learning_rate <= 0:
            raise ValueError("Hybrid-TTA learning rate must be positive")
        self.student = HybridStudent(source_model, self.config)
        # The strict source loader moves only the pre-existing segmentor.
        # Adapters, mask token and MIMA are attached afterwards, so migrate the
        # completed student before deepcopy/optimizer construction.
        try:
            source_device = next(source_model.parameters()).device
        except StopIteration as error:  # pragma: no cover - a segmentor always has parameters
            raise RuntimeError("Hybrid-TTA source model has no parameters") from error
        self.student.to(device=source_device)
        # Deep-copy only after adapters/MIMA are attached so every teacher
        # parameter has a one-to-one EMA partner.  Install the mask hook only
        # on the student after the copy.
        self.teacher = copy.deepcopy(self.student)
        self.student.install_mask_hook()
        self.teacher.remove_mask_hook()
        self.teacher.requires_grad_(False)
        self.student.eval()
        self.teacher.eval()
        self.mask_generator = mask_generator or CoarseMaskGenerator(
            ratio=self.config.mask_ratio,
            patch_size=self.config.mask_patch_size,
            seed=self.config.mask_seed,
        )
        self.ddsd = DDSDController(self.config)
        self.learning_rate = float(learning_rate)
        self.optimizer = self._new_optimizer()
        self._adapter_ids = {
            id(parameter) for name, parameter in self.student.named_parameters() if ".mlp.adapter." in name
        }
        self._all_student_ids = {id(parameter) for parameter in self.student.parameters()}
        if not self._adapter_ids:
            raise RuntimeError("Hybrid-TTA engine found no adapter parameters")
        self._parameter_groups: dict[str, str] = {}
        for name, parameter in self.student.named_parameters():
            if id(parameter) in self._adapter_ids:
                group = "adapter"
            elif name.startswith("reconstruction_decoder."):
                group = "reconstruction"
            elif name == "mask_token":
                group = "mask_token"
            elif ".seg_head." in name:
                group = "segmentation_head"
            elif name.startswith("segmentation_model.backbone"):
                group = "backbone"
            else:
                group = "full_other"
            self._parameter_groups[name] = group
        self._set_all_student_grad(True)

    def _new_optimizer(self) -> torch.optim.Adam:
        return torch.optim.Adam(
            list(self.student.parameters()),
            lr=self.learning_rate,
            betas=self.config.adam_betas,
            eps=self.config.adam_eps,
            weight_decay=self.config.weight_decay,
        )

    def _set_all_student_grad(self, enabled: bool) -> None:
        for parameter in self.student.parameters():
            parameter.requires_grad_(enabled)

    def _apply_backward_scope(self, mode: str) -> None:
        if mode == "full":
            self._set_all_student_grad(True)
            return
        if mode != "adapter":
            raise ValueError(f"Unknown Hybrid-TTA update mode: {mode}")
        for parameter in self.student.parameters():
            parameter.requires_grad_(id(parameter) in self._adapter_ids)

    @torch.no_grad()
    def _ema_teacher(self) -> None:
        student_parameters = list(self.student.parameters())
        teacher_parameters = list(self.teacher.parameters())
        if len(student_parameters) != len(teacher_parameters):
            raise RuntimeError("Student/teacher parameter lists are not aligned")
        alpha = self.config.teacher_momentum
        for teacher_parameter, student_parameter in zip(teacher_parameters, student_parameters):
            teacher_parameter.mul_(alpha).add_(student_parameter, alpha=1.0 - alpha)

    def parameter_scope(self) -> dict[str, list[str]]:
        adapters: list[str] = []
        full_only: list[str] = []
        for name, parameter in self.student.named_parameters():
            if id(parameter) in self._adapter_ids:
                adapters.append(name)
            else:
                full_only.append(name)
        return {
            "adapter_trainable": adapters,
            "full_additional_trainable": full_only,
            "teacher_frozen": [name for name, _ in self.teacher.named_parameters()],
        }

    def state_modes(self) -> dict[str, bool]:
        return {
            "student_training": self.student.training,
            "teacher_training": self.teacher.training,
        }

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """Predict with the unmasked pre-update EMA teacher."""

        if images.shape[0] != 1:
            raise ValueError("Hybrid-TTA uses the official batch size 1")
        self.student.eval()
        self.teacher.eval()
        return self.teacher.predict(images)

    def adapt(
        self,
        images: torch.Tensor,
        pseudo_labels: torch.Tensor,
        *,
        ignore_index: int = 255,
        valid_size: tuple[int, int] | None = None,
        collect_diagnostics: bool = False,
    ) -> dict[str, object]:
        """Adapt once using a cached hard pre-update teacher pseudo-label."""

        if images.shape[0] != 1:
            raise ValueError("Hybrid-TTA uses the official batch size 1")
        if pseudo_labels.shape != (images.shape[0], images.shape[-2], images.shape[-1]):
            raise ValueError(
                f"pseudo-label shape {tuple(pseudo_labels.shape)} does not match "
                f"image {tuple(images.shape)}"
            )
        pseudo_labels = pseudo_labels.detach().to(device=images.device, dtype=torch.long)
        if valid_size is not None:
            valid_h, valid_w = valid_size
            invalid = torch.ones_like(pseudo_labels, dtype=torch.bool)
            invalid[:, :valid_h, :valid_w] = False
            pseudo_labels = pseudo_labels.masked_fill(invalid, ignore_index)

        self.student.eval()
        self.teacher.eval()
        self._set_all_student_grad(True)
        self.optimizer.zero_grad(set_to_none=True)
        token_h = images.shape[-2] // self.student.patch_size
        token_w = images.shape[-1] // self.student.patch_size
        mask = self.mask_generator.sample(
            tuple(images.shape[-2:]),
            (token_h, token_w),
            device=images.device,
            dtype=images.dtype,
        )
        student_logits, reconstruction = self.student.masked_forward(images, mask.token_mask)
        segmentation_loss = F.cross_entropy(
            student_logits,
            pseudo_labels,
            ignore_index=ignore_index,
        )
        reconstruction_loss = masked_rgb_l1(
            reconstruction,
            images,
            mask.pixel_mask,
            valid_size=valid_size,
        )
        total_loss = segmentation_loss + self.config.reconstruction_weight * reconstruction_loss
        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite Hybrid-TTA loss: seg={segmentation_loss.item()} "
                f"rec={reconstruction_loss.item()}"
            )

        decision = self.ddsd.observe(float(segmentation_loss.detach().item()))
        # The released code also decides after the masked forward, but leaves
        # AT frozen into the next forward, causing a one-sample lag on AT->FT.
        # Restoring full requires_grad after every step preserves the paper's
        # current-instance update semantics without changing DDSD timing.
        self._apply_backward_scope(decision.mode)

        before = None
        teacher_before = None
        if collect_diagnostics:
            before = {
                name: parameter.detach().clone() for name, parameter in self.student.named_parameters()
            }
            teacher_before = {
                name: parameter.detach().clone() for name, parameter in self.teacher.named_parameters()
            }

        total_loss.backward()
        grouped_gradients: dict[str, list[torch.Tensor | None]] = {}
        for name, parameter in self.student.named_parameters():
            grouped_gradients.setdefault(self._parameter_groups[name], []).append(parameter.grad)
        group_grad_norms = {
            f"{group}_grad_norm": _norm(gradients) for group, gradients in grouped_gradients.items()
        }
        adapter_grad_norm = _norm(
            parameter.grad for parameter in self.student.parameters() if id(parameter) in self._adapter_ids
        )
        non_adapter_grad_norm = _norm(
            parameter.grad
            for parameter in self.student.parameters()
            if id(parameter) not in self._adapter_ids
        )
        self.optimizer.step()
        self._ema_teacher()

        diagnostics: dict[str, object] = {
            "segmentation_loss": float(segmentation_loss.detach().item()),
            "reconstruction_loss": float(reconstruction_loss.detach().item()),
            "total_loss": float(total_loss.detach().item()),
            "mode": decision.mode,
            "ddsd": asdict(decision),
            "adapter_grad_norm": adapter_grad_norm,
            "non_adapter_grad_norm": non_adapter_grad_norm,
            "mask_coverage": float(mask.pixel_mask.mean().item()),
            "mask_coarse_shape": list(mask.coarse_shape),
            "mask_exact_patch_geometry": mask.exact_patch_geometry,
            "prediction_timing": "predict_then_adapt_pre_update_teacher",
            **group_grad_norms,
        }
        if before is not None and teacher_before is not None:
            adapter_deltas = []
            non_adapter_deltas = []
            grouped_deltas: dict[str, list[torch.Tensor]] = {}
            for name, parameter in self.student.named_parameters():
                delta = parameter.detach().float() - before[name].float()
                grouped_deltas.setdefault(self._parameter_groups[name], []).append(delta)
                if id(parameter) in self._adapter_ids:
                    adapter_deltas.append(delta)
                else:
                    non_adapter_deltas.append(delta)
            teacher_deltas = [
                parameter.detach().float() - teacher_before[name].float()
                for name, parameter in self.teacher.named_parameters()
            ]
            diagnostics.update(
                {
                    "adapter_update_norm": _norm(adapter_deltas),
                    "non_adapter_update_norm": _norm(non_adapter_deltas),
                    "teacher_update_norm": _norm(teacher_deltas),
                    "detailed_update_event": True,
                    **{f"{group}_update_norm": _norm(deltas) for group, deltas in grouped_deltas.items()},
                }
            )

        self.optimizer.zero_grad(set_to_none=True)
        self._set_all_student_grad(True)
        self.student.eval()
        self.teacher.eval()
        return diagnostics

    def step(
        self,
        images: torch.Tensor,
        *,
        ignore_index: int = 255,
        valid_size: tuple[int, int] | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        """Return the pre-update teacher prediction, then adapt on this image."""

        teacher_logits = self.predict(images)
        pseudo_labels = teacher_logits.argmax(dim=1)
        diagnostics = self.adapt(
            images,
            pseudo_labels,
            ignore_index=ignore_index,
            valid_size=valid_size,
            collect_diagnostics=collect_diagnostics,
        )
        return teacher_logits.detach(), diagnostics

    def close(self) -> None:
        self.student.remove_mask_hook()
