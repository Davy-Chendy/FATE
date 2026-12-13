"""VFM-neutral semantic segmentation adapters for Cityscapes source training."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    from timm.layers import resize_rel_pos_bias_table
except ImportError as exc:  # pragma: no cover
    raise ImportError("VFM segmentation adapters require timm in the FATE environment") from exc

from models.vfm_classifier import (
    DEFAULTS,
    SUPPORTED_VFMS,
    load_checkpoint,
    strip_prefixes,
)
from tasks.segmentation.train_source import build_segmentation_head

ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def _normalize_img_size(img_size: int | Sequence[int]) -> int | tuple[int, int]:
    if isinstance(img_size, Sequence) and not isinstance(img_size, (str, bytes)):
        if len(img_size) != 2:
            raise ValueError(f"img_size sequence must be (height, width), got {img_size!r}")
        return (int(img_size[0]), int(img_size[1]))
    return int(img_size)


class VFMBackboneWithPatchFeatures(nn.Module):
    """Wrap timm ViT-like VFMs with a common NCHW intermediate feature API."""

    def __init__(self, vfm_id: str, *, drop_path_rate: float, img_size: int | Sequence[int]):
        super().__init__()
        if vfm_id not in SUPPORTED_VFMS:
            raise ValueError(f"Unsupported VFM segmentation backbone: {vfm_id}")
        self.vfm_id = vfm_id
        self.drop_path_rate = float(drop_path_rate)
        self.img_size = _normalize_img_size(img_size)
        self.defaults = DEFAULTS[vfm_id]

        if vfm_id == "dinov2_vitb14":
            self.backbone = timm.create_model(
                self.defaults["model_name"],
                pretrained=False,
                num_classes=0,
                drop_path_rate=self.drop_path_rate,
                dynamic_img_size=True,
            )
            if not os.getenv("FATE_PREPARED"):
                state = load_checkpoint(self.defaults["backbone_path"])
                msg = self.backbone.load_state_dict(state, strict=False)
                unexpected = set(msg.unexpected_keys)
                if msg.missing_keys or unexpected - {"mask_token"}:
                    raise RuntimeError(
                        f"DINOv2 segmentation backbone load mismatch: "
                        f"missing={msg.missing_keys[:8]} unexpected={msg.unexpected_keys[:8]}"
                    )
        elif vfm_id == "beit_base_patch16":
            self.backbone = timm.create_model(
                self.defaults["model_name"],
                pretrained=False,
                num_classes=0,
                drop_path_rate=self.drop_path_rate,
                img_size=self.img_size,
            )
            if not os.getenv("FATE_PREPARED"):
                checkpoint = load_checkpoint(self.defaults["checkpoint_path"])
                state = dict(checkpoint.get("model", checkpoint))
                state.pop("head.weight", None)
                state.pop("head.bias", None)
                target_state = self.backbone.state_dict()
                for key in list(state):
                    if (
                        key.endswith("relative_position_bias_table")
                        and key in target_state
                        and tuple(state[key].shape) != tuple(target_state[key].shape)
                    ):
                        # Structured resize for BEiT relative-position bias when source training
                        # uses Cityscapes-scale crops instead of 224x224 ImageNet crops.
                        block_idx = int(key.split(".")[1])
                        window_size = self.backbone.blocks[block_idx].attn.window_size
                        state[key] = resize_rel_pos_bias_table(
                            state[key], window_size, target_state[key].shape
                        )
                msg = self.backbone.load_state_dict(state, strict=False)
                unexpected = [
                    key for key in msg.unexpected_keys if not key.endswith("relative_position_index")
                ]
                if msg.missing_keys or unexpected:
                    raise RuntimeError(
                        f"BEiT segmentation backbone load mismatch: "
                        f"missing={msg.missing_keys[:8]} unexpected={unexpected[:8]}"
                    )
        elif vfm_id == "ibot_vitb16":
            self.backbone = timm.create_model(
                self.defaults["model_name"],
                pretrained=False,
                num_classes=0,
                drop_path_rate=self.drop_path_rate,
                dynamic_img_size=True,
            )
            if not os.getenv("FATE_PREPARED"):
                checkpoint = load_checkpoint(self.defaults["backbone_path"])
                state = checkpoint.get("state_dict", checkpoint)
                msg = self.backbone.load_state_dict(strip_prefixes(state), strict=False)
                if msg.missing_keys:
                    raise RuntimeError(
                        f"iBOT segmentation backbone load mismatch: missing={msg.missing_keys[:8]}"
                    )

        self.embed_dim = int(getattr(self.backbone, "embed_dim", 768))
        self.n_blocks = len(getattr(self.backbone, "blocks", []))

    def forward_features_nchw(self, x: torch.Tensor, indices: Sequence[int]) -> list[torch.Tensor]:
        features = self.backbone.forward_intermediates(
            x,
            indices=list(indices),
            return_prefix_tokens=False,
            norm=True,
            output_fmt="NCHW",
        )
        if isinstance(features, tuple):
            features = features[1]
        return list(features)

    def drop_path_modules(self) -> list[tuple[str, float]]:
        modules = []
        for name, module in self.named_modules():
            prob = getattr(module, "drop_prob", None)
            if prob is not None and float(prob) > 0:
                modules.append((name, float(prob)))
        return modules


def get_vfm_out_indices(backbone: VFMBackboneWithPatchFeatures, layer_set: str) -> list[int]:
    n_blocks = backbone.n_blocks
    if n_blocks <= 0:
        raise AttributeError("Cannot infer number of VFM backbone blocks")
    if layer_set == "last":
        indices = [n_blocks - 1]
    elif layer_set == "four_last":
        indices = list(range(n_blocks - 4, n_blocks))
    elif layer_set == "four_even":
        indices = [i * (n_blocks // 4) - 1 for i in range(1, 5)]
    else:
        raise ValueError(f"Unknown backbone_out_layers: {layer_set}")
    if any(index < 0 or index >= n_blocks for index in indices):
        raise ValueError(f"Invalid VFM layer indices {indices} for n_blocks={n_blocks}")
    return indices


class VFMSegmentationModel(nn.Module):
    def __init__(
        self,
        vfm_id: str,
        *,
        num_classes: int,
        drop_path_rate: float,
        img_size: int,
        backbone_out_layers: str,
        head_type: str,
        head_dropout: float,
        head_hidden_channels: int,
        head_norm_groups: int,
    ):
        super().__init__()
        self.vfm_id = vfm_id
        self.backbone = VFMBackboneWithPatchFeatures(
            vfm_id, drop_path_rate=drop_path_rate, img_size=img_size
        )
        self.out_indices = get_vfm_out_indices(self.backbone, backbone_out_layers)
        self.head_type = head_type
        self.seg_head = build_segmentation_head(
            head_type,
            [self.backbone.embed_dim] * len(self.out_indices),
            num_classes=num_classes,
            dropout=head_dropout,
            hidden_channels=head_hidden_channels,
            norm_groups=head_norm_groups,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features_nchw(images, self.out_indices)
        logits = self.seg_head(features)
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)

    def drop_path_modules(self) -> list[tuple[str, float]]:
        return self.backbone.drop_path_modules()

    def checkpoint_payload(
        self, args: Any, metrics: dict[str, Any], trainable_param_names: list[str]
    ) -> dict[str, Any]:
        return {
            "format": "vfm_segmentation_source_v1",
            "vfm_id": self.vfm_id,
            "backbone": self.backbone.backbone.state_dict(),
            "seg_head": self.seg_head.state_dict(),
            "head_type": args.head_type,
            "head_hidden_channels": args.head_hidden_channels,
            "head_norm_groups": args.head_norm_groups,
            "num_classes": args.num_classes,
            "metrics": metrics,
            "trainable_scope": args.trainable_scope,
            "trainable_param_names": trainable_param_names,
            "backbone_out_layers": args.backbone_out_layers,
            "drop_path_rate": args.drop_path_rate,
            "img_size": args.img_size,
            "args": vars(args),
        }
