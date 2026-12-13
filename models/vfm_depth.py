"""VFM-neutral monocular depth adapters for NYUv2 source training."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vfm_segmentation import VFMBackboneWithPatchFeatures, get_vfm_out_indices


class VFMDepthHead(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        num_features: int,
        hidden_channels: int,
        min_depth: float,
        max_depth: float,
    ):
        super().__init__()
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
                    nn.GroupNorm(num_groups=min(32, hidden_channels), num_channels=hidden_channels),
                    nn.GELU(),
                )
                for _ in range(num_features)
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels * num_features, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(32, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(32, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        if len(features) != len(self.projections):
            raise RuntimeError(f"Expected {len(self.projections)} depth features, got {len(features)}")
        target_size = features[0].shape[-2:]
        projected = []
        for feature, projection in zip(features, self.projections):
            value = projection(feature)
            if value.shape[-2:] != target_size:
                value = F.interpolate(value, size=target_size, mode="bilinear", align_corners=False)
            projected.append(value)
        logits = self.fuse(torch.cat(projected, dim=1))
        depth = self.min_depth + (self.max_depth - self.min_depth) * torch.sigmoid(logits)
        if depth.shape[-2:] != output_size:
            depth = F.interpolate(depth, size=output_size, mode="bilinear", align_corners=False)
        return depth


class VFMDepthBinHead(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        num_features: int,
        hidden_channels: int,
        num_bins: int,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
                    nn.GroupNorm(num_groups=min(32, hidden_channels), num_channels=hidden_channels),
                    nn.GELU(),
                )
                for _ in range(num_features)
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels * num_features, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(32, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(32, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, self.num_bins, kernel_size=1),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        if len(features) != len(self.projections):
            raise RuntimeError(f"Expected {len(self.projections)} depth features, got {len(features)}")
        target_size = features[0].shape[-2:]
        projected = []
        for feature, projection in zip(features, self.projections):
            value = projection(feature)
            if value.shape[-2:] != target_size:
                value = F.interpolate(value, size=target_size, mode="bilinear", align_corners=False)
            projected.append(value)
        logits = self.fuse(torch.cat(projected, dim=1))
        if logits.shape[-2:] != output_size:
            logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        return logits


class VFMDepthModel(nn.Module):
    def __init__(
        self,
        vfm_id: str,
        *,
        drop_path_rate: float,
        img_size: int,
        backbone_out_layers: str,
        head_hidden_channels: int,
        head_type: str = "continuous",
        num_depth_bins: int = 256,
        bins_strategy: str = "linear",
        norm_strategy: str = "linear",
        min_depth: float = 0.001,
        max_depth: float = 10.0,
    ):
        super().__init__()
        if head_type not in {"continuous", "bin"}:
            raise ValueError(f"Unsupported depth head_type={head_type!r}")
        if bins_strategy not in {"linear", "log"}:
            raise ValueError(f"Unsupported bins_strategy={bins_strategy!r}")
        if norm_strategy not in {"linear", "softmax", "sigmoid"}:
            raise ValueError(f"Unsupported norm_strategy={norm_strategy!r}")
        self.vfm_id = vfm_id
        self.backbone = VFMBackboneWithPatchFeatures(
            vfm_id, drop_path_rate=drop_path_rate, img_size=img_size
        )
        self.out_indices = get_vfm_out_indices(self.backbone, backbone_out_layers)
        self.head_type = head_type
        self.num_depth_bins = int(num_depth_bins)
        self.bins_strategy = bins_strategy
        self.norm_strategy = norm_strategy
        if self.head_type == "bin":
            self.depth_head = VFMDepthBinHead(
                in_channels=self.backbone.embed_dim,
                num_features=len(self.out_indices),
                hidden_channels=head_hidden_channels,
                num_bins=self.num_depth_bins,
            )
        else:
            self.depth_head = VFMDepthHead(
                in_channels=self.backbone.embed_dim,
                num_features=len(self.out_indices),
                hidden_channels=head_hidden_channels,
                min_depth=min_depth,
                max_depth=max_depth,
            )
        self.backbone_out_layers = backbone_out_layers
        self.head_hidden_channels = int(head_hidden_channels)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)

    def depth_bins(self, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
        if self.bins_strategy == "linear":
            return torch.linspace(
                self.min_depth, self.max_depth, self.num_depth_bins, device=device, dtype=dtype
            )
        bins = torch.linspace(
            torch.log(torch.tensor(self.min_depth, device=device, dtype=dtype)),
            torch.log(torch.tensor(self.max_depth, device=device, dtype=dtype)),
            self.num_depth_bins,
            device=device,
            dtype=dtype,
        )
        return torch.exp(bins)

    def _pad_to_patch_grid(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        original_size = images.shape[-2:]
        patch_size = getattr(getattr(self.backbone.backbone, "patch_embed", None), "patch_size", 1)
        if isinstance(patch_size, tuple):
            patch_h, patch_w = int(patch_size[0]), int(patch_size[1])
        else:
            patch_h = patch_w = int(patch_size)
        if patch_h <= 1 and patch_w <= 1:
            return images, original_size
        pad_h = (patch_h - original_size[0] % patch_h) % patch_h
        pad_w = (patch_w - original_size[1] % patch_w) % patch_w
        if pad_h == 0 and pad_w == 0:
            return images, original_size
        return F.pad(images, (0, pad_w, 0, pad_h), mode="replicate"), original_size

    def forward_logits(self, images: torch.Tensor) -> torch.Tensor:
        if self.head_type != "bin":
            raise RuntimeError("forward_logits is only available for bin depth heads")
        padded, output_size = self._pad_to_patch_grid(images)
        features = self.backbone.forward_features_nchw(padded, self.out_indices)
        return self.depth_head(features, output_size=output_size)

    def logits_to_depth(self, logits: torch.Tensor) -> torch.Tensor:
        if self.head_type != "bin":
            raise RuntimeError("logits_to_depth is only available for bin depth heads")
        bins = self.depth_bins(logits.device, logits.dtype)
        if self.norm_strategy == "linear":
            weights = F.relu(logits) + 0.1
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        elif self.norm_strategy == "softmax":
            weights = torch.softmax(logits, dim=1)
        else:
            weights = torch.sigmoid(logits)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return torch.einsum("bkhw,k->bhw", weights, bins).unsqueeze(1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.head_type == "bin":
            return self.logits_to_depth(self.forward_logits(images))
        padded, output_size = self._pad_to_patch_grid(images)
        features = self.backbone.forward_features_nchw(padded, self.out_indices)
        return self.depth_head(features, output_size=output_size)

    def drop_path_modules(self) -> list[tuple[str, float]]:
        return self.backbone.drop_path_modules()

    def checkpoint_payload(
        self, args: Any, metrics: dict[str, Any], trainable_param_names: list[str]
    ) -> dict[str, Any]:
        return {
            "format": "vfm_depth_source_v1",
            "vfm_id": self.vfm_id,
            "backbone": self.backbone.backbone.state_dict(),
            "depth_head": self.depth_head.state_dict(),
            "backbone_out_layers": self.backbone_out_layers,
            "head_hidden_channels": self.head_hidden_channels,
            "head_type": self.head_type,
            "num_depth_bins": self.num_depth_bins,
            "bins_strategy": self.bins_strategy,
            "norm_strategy": self.norm_strategy,
            "min_depth": self.min_depth,
            "max_depth": self.max_depth,
            "metrics": metrics,
            "trainable_scope": args.trainable_scope,
            "trainable_param_names": trainable_param_names,
            "drop_path_rate": args.drop_path_rate,
            "img_size": args.img_size,
            "args": vars(args),
        }
