"""Lightweight ImageNet classifiers for the cross-VFM validation matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

try:
    import timm
except ImportError as exc:  # pragma: no cover - exercised in environment checks
    raise ImportError("The VFM classifiers require timm in the FATE environment") from exc


ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_VFMS = {"dinov2_vitb14", "beit_base_patch16", "ibot_vitb16"}

DEFAULTS: dict[str, dict[str, Any]] = {
    "dinov2_vitb14": {
        "family": "dinov2",
        "model_name": "vit_base_patch14_dinov2",
        "backbone_path": "checkpoints/pretrained/dinov2_vitb14_pretrain.pth",
        "head_path": "checkpoints/pretrained/dinov2_vitb14_linear4_head.pth",
        "source_protocol": "official_dinov2_linear4_head_bootstrap",
        "paper_usable_source": False,
    },
    "beit_base_patch16": {
        "family": "beit",
        "model_name": "beit_base_patch16_224",
        "checkpoint_path": "checkpoints/pretrained/beit_base_patch16_224_pt22k_ft22kto1k.pth",
        "source_protocol": "official_beit_in22k_to_in1k_finetuned_bootstrap",
        "paper_usable_source": False,
    },
    "ibot_vitb16": {
        "family": "ibot",
        "model_name": "vit_base_patch16_224",
        "backbone_path": "checkpoints/pretrained/ibot_vitb16_checkpoint_teacher.pth",
        "source_protocol": "backbone_only_no_imagenet_source_head",
        "paper_usable_source": False,
    },
}


def resolve_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_checkpoint(path: str | Path) -> Any:
    resolved = resolve_path(path)
    if resolved is None:
        raise ValueError("checkpoint path is required")
    return torch.load(resolved, map_location="cpu")


def strip_prefixes(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefixes = ("module.", "backbone.")
    out = {}
    for key, value in state.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        out[new_key] = value
    return out


def source_payload(vfm_id: str, source_ckpt: str | Path | None) -> dict[str, Any]:
    if source_ckpt is None:
        return {}
    payload = load_checkpoint(source_ckpt)
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported source checkpoint format: {source_ckpt}")
    payload_vfm = payload.get("vfm_id")
    if payload_vfm is not None and payload_vfm != vfm_id:
        raise ValueError(f"Source checkpoint VFM mismatch: {payload_vfm} != {vfm_id}")
    return payload


class VFMImageNetClassifier(nn.Module):
    """ImageNet classifier wrapper with a common forward/consistency surface."""

    def __init__(
        self,
        vfm_id: str,
        *,
        drop_path_rate: float = 0.0,
        source_ckpt: str | Path | None = None,
        allow_random_head: bool = False,
    ):
        super().__init__()
        if vfm_id not in SUPPORTED_VFMS:
            raise ValueError(f"Unsupported VFM classifier: {vfm_id}")
        self.vfm_id = vfm_id
        self.drop_path_rate = float(drop_path_rate)
        self.defaults = DEFAULTS[vfm_id]
        self.source_ckpt = str(source_ckpt) if source_ckpt is not None else None
        self.allow_random_head = bool(allow_random_head)
        payload = source_payload(vfm_id, source_ckpt)
        self.source_protocol = payload.get("source_protocol", self.defaults["source_protocol"])
        self.paper_usable_source = bool(
            payload.get("paper_usable_source", self.defaults.get("paper_usable_source", False))
        )

        if vfm_id == "dinov2_vitb14":
            self._init_dinov2(payload)
        elif vfm_id == "beit_base_patch16":
            self._init_beit(payload)
        elif vfm_id == "ibot_vitb16":
            self._init_ibot(payload)

    def _init_dinov2(self, payload: dict[str, Any]) -> None:
        self.backbone = timm.create_model(
            self.defaults["model_name"],
            pretrained=False,
            num_classes=0,
            drop_path_rate=self.drop_path_rate,
            dynamic_img_size=True,
        )
        backbone_state = payload.get("backbone_state")
        backbone_path = payload.get("backbone_path", self.defaults["backbone_path"])
        if backbone_state is None:
            backbone_state = load_checkpoint(backbone_path)
        msg = self.backbone.load_state_dict(backbone_state, strict=False)
        unexpected = set(msg.unexpected_keys)
        if msg.missing_keys or unexpected - {"mask_token"}:
            raise RuntimeError(
                f"DINOv2 load mismatch: missing={msg.missing_keys[:8]} unexpected={msg.unexpected_keys[:8]}"
            )

        self.probe = nn.Linear(3840, 1000)
        head_state = payload.get("head_state")
        head_path = payload.get("head_path", self.defaults["head_path"])
        if head_state is None:
            if self.allow_random_head:
                head_path = None
            else:
                head_state = load_checkpoint(head_path)
        if head_state is not None:
            self.probe.load_state_dict(head_state, strict=True)
        self.backbone_path = str(backbone_path)
        self.head_path = None if head_path is None else str(head_path)

    def _init_beit(self, payload: dict[str, Any]) -> None:
        self.backbone = timm.create_model(
            self.defaults["model_name"],
            pretrained=False,
            num_classes=1000,
            drop_path_rate=self.drop_path_rate,
        )
        model_state = payload.get("model_state")
        checkpoint_path = payload.get("checkpoint_path", self.defaults["checkpoint_path"])
        if model_state is None:
            checkpoint = load_checkpoint(checkpoint_path)
            model_state = checkpoint.get("model", checkpoint)
        skip_official_head = self.allow_random_head and "head_state" not in payload
        if skip_official_head:
            model_state = dict(model_state)
            model_state.pop("head.weight", None)
            model_state.pop("head.bias", None)
        msg = self.backbone.load_state_dict(model_state, strict=False)
        missing = set(msg.missing_keys)
        if skip_official_head:
            missing -= {"head.weight", "head.bias"}
        unexpected = [key for key in msg.unexpected_keys if not key.endswith("relative_position_index")]
        if missing or unexpected:
            raise RuntimeError(
                f"BEiT load mismatch: missing={sorted(missing)[:8]} unexpected={unexpected[:8]}"
            )
        self.probe = self.backbone.head
        if "head_state" in payload:
            self.probe.load_state_dict(payload["head_state"], strict=True)
        elif skip_official_head:
            self.probe.reset_parameters()
        self.checkpoint_path = str(checkpoint_path)

    def _init_ibot(self, payload: dict[str, Any]) -> None:
        self.backbone = timm.create_model(
            self.defaults["model_name"],
            pretrained=False,
            num_classes=0,
            drop_path_rate=self.drop_path_rate,
        )
        backbone_state = payload.get("backbone_state")
        backbone_path = payload.get("backbone_path", self.defaults["backbone_path"])
        if backbone_state is None:
            checkpoint = load_checkpoint(backbone_path)
            backbone_state = checkpoint.get("state_dict", checkpoint)
        msg = self.backbone.load_state_dict(strip_prefixes(backbone_state), strict=False)
        if msg.missing_keys:
            raise RuntimeError(f"iBOT backbone load mismatch: missing={msg.missing_keys[:8]}")
        self.probe = nn.Linear(768, 1000)
        if "head_state" in payload:
            self.probe.load_state_dict(payload["head_state"], strict=True)
        elif not self.allow_random_head:
            raise RuntimeError(
                "iBOT ViT-B/16 has a local teacher backbone but no ImageNet-1k source "
                "classification head checkpoint yet."
            )
        self.backbone_path = str(backbone_path)

    def _dinov2_feature(self, x: torch.Tensor) -> torch.Tensor:
        final_tokens, intermediates = self.backbone.forward_intermediates(
            x,
            indices=[8, 9, 10, 11],
            return_prefix_tokens=True,
            norm=True,
            output_fmt="NCHW",
        )
        cls_tokens = []
        for item in intermediates:
            if not isinstance(item, tuple) or len(item) != 2:
                raise RuntimeError("Unexpected DINOv2 intermediate format")
            _patch_map, prefix_tokens = item
            cls_tokens.append(prefix_tokens[:, 0])
        if final_tokens.ndim != 3 or final_tokens.size(1) < 2:
            raise RuntimeError(f"Unexpected DINOv2 token shape: {tuple(final_tokens.shape)}")
        pooled = final_tokens[:, 1:].mean(dim=1)
        return torch.cat([*cls_tokens, pooled], dim=-1)

    @property
    def spa_feature_dim(self) -> int:
        return 3840 if self.vfm_id == "dinov2_vitb14" else 768

    def spa_forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the exact feature consumed by the source classification head."""

        if self.vfm_id == "dinov2_vitb14":
            return self._dinov2_feature(x)
        if self.vfm_id == "beit_base_patch16":
            tokens = self.backbone.forward_features(x)
            return self.backbone.forward_head(tokens, pre_logits=True)
        if self.vfm_id == "ibot_vitb16":
            tokens = self.backbone.forward_features(x)
            return tokens[:, 0] if tokens.ndim == 3 else tokens
        raise AssertionError(self.vfm_id)

    def spa_forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.probe(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.vfm_id == "dinov2_vitb14":
            return self.probe(self._dinov2_feature(x))
        if self.vfm_id == "beit_base_patch16":
            return self.backbone(x)
        if self.vfm_id == "ibot_vitb16":
            tokens = self.backbone.forward_features(x)
            if tokens.ndim == 3:
                tokens = tokens[:, 0]
            return self.probe(tokens)
        raise AssertionError(self.vfm_id)

    def forward_consistency_logits(self, x: torch.Tensor):
        """Return logits for full/stochastic path consistency.

        The generic consistency implementation only requires logits. Patch-token
        losses are intentionally left to task-specific models that expose them.
        """

        return self.forward(x), None

    def drop_path_modules(self) -> list[tuple[str, float]]:
        modules = []
        for name, module in self.named_modules():
            prob = getattr(module, "drop_prob", None)
            if prob is not None and float(prob) > 0:
                modules.append((name, float(prob)))
        return modules

    def source_checkpoint_payload(self, *, include_backbone_state: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": "vfm_classifier_source_v1",
            "vfm_id": self.vfm_id,
            "drop_path_rate": self.drop_path_rate,
            "source_protocol": self.source_protocol,
            "paper_usable_source": self.paper_usable_source,
        }
        if self.vfm_id == "dinov2_vitb14":
            payload.update(
                {
                    "backbone_path": self.backbone_path,
                    "head_path": self.head_path,
                    "head_state": self.probe.state_dict(),
                }
            )
            if include_backbone_state:
                payload["backbone_state"] = self.backbone.state_dict()
        elif self.vfm_id == "beit_base_patch16":
            payload.update({"checkpoint_path": self.checkpoint_path, "head_state": self.probe.state_dict()})
            if include_backbone_state:
                payload["model_state"] = self.backbone.state_dict()
        elif self.vfm_id == "ibot_vitb16":
            payload.update(
                {
                    "backbone_path": self.backbone_path,
                    "head_state": self.probe.state_dict(),
                }
            )
            if include_backbone_state:
                payload["backbone_state"] = self.backbone.state_dict()
        return payload
