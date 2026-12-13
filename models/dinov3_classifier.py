import os

import torch
import torch.nn as nn

from models.dinov3_linear_head import DINOv3LinearClassificationHead

os.environ.setdefault("TORCH_HOME", "checkpoints")


class LinearClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 1000):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_classes)
        self.linear.weight.data.normal_(0.0, 0.01)
        self.linear.bias.data.zero_()

    def forward(self, x):
        return self.linear(x)


def _unwrap_checkpoint_state(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "linear_head", "head", "head_state"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def _load_linear_head_state(head: nn.Module, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = _unwrap_checkpoint_state(checkpoint)
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported head checkpoint format: {checkpoint_path}")

    # LinearClassifier uses linear.weight/bias; nn.Linear uses weight/bias.
    if isinstance(head, LinearClassifier):
        if "weight" in state and "bias" in state:
            state = {
                "linear.weight": state["weight"],
                "linear.bias": state["bias"],
            }
    else:
        if "linear.weight" in state and "linear.bias" in state:
            state = {
                "weight": state["linear.weight"],
                "bias": state["linear.bias"],
            }
    head.load_state_dict(state, strict=True)
    return checkpoint


class DinoV3Classifier(nn.Module):
    def __init__(
        self,
        local_repo="external/dinov3",
        model_name="dinov3_vitb16",
        weights="checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
        probe_repo="yberreby/dinov3-vitb16-lvd1689m-in1k-512x512-linear-clf-probe",
        drop_path_rate=0.0,
        head_type="official",
        head_ckpt=None,
        full_ckpt=None,
    ):
        super().__init__()
        local_repo = os.environ.get("DINOv3_REPO", local_repo)
        weights = os.environ.get("DINOv3_BOOTSTRAP_WEIGHTS", weights)
        self.backbone = torch.hub.load(
            local_repo,
            model_name,
            source="local",
            pretrained=not bool(os.getenv("FATE_PREPARED")),
            weights=weights,
            drop_path_rate=drop_path_rate,
        )
        self.model_name = model_name
        if model_name == "dinov3_vitb16":
            if full_ckpt is not None:
                checkpoint = torch.load(full_ckpt, map_location="cpu")
                if "backbone" not in checkpoint:
                    raise KeyError(f"Backbone+head checkpoint has no 'backbone': {full_ckpt}")
                self.backbone.load_state_dict(checkpoint["backbone"], strict=True)
                head = LinearClassifier(768, 1000)
                if "linear_head" not in checkpoint:
                    raise KeyError(f"Backbone+head checkpoint has no 'linear_head': {full_ckpt}")
                head.load_state_dict(checkpoint["linear_head"], strict=True)
                print(f"Loaded DINOv3 backbone+head checkpoint: {full_ckpt}")
            elif head_ckpt is not None:
                head = LinearClassifier(768, 1000)
                _load_linear_head_state(head, head_ckpt)
                print(f"Loaded linear head checkpoint: {head_ckpt}")
            elif head_type == "linear_random":
                head = LinearClassifier(768, 1000)
            elif head_type == "official":
                head = DINOv3LinearClassificationHead.from_pretrained(probe_repo)
            else:
                raise ValueError(f"Unknown head_type: {head_type}")

        self.probe = head
        print(f"DINOv3 + Probe loaded | Patch size: {self.backbone.patch_size}")

    @property
    def spa_feature_dim(self):
        if self.model_name != "dinov3_vitb16":
            raise RuntimeError(f"SPA classification is not configured for {self.model_name}")
        return 768

    def spa_forward_features(self, x):
        if self.model_name != "dinov3_vitb16":
            raise RuntimeError(f"SPA classification is not configured for {self.model_name}")
        return self.backbone(x=x)

    def spa_forward_head(self, features):
        return self.probe(features)

    def forward(self, x):
        # RGB images have shape [batch, 3, height, width].
        if self.model_name == "dinov3_vitb16":
            inputs = {"x": x}
            features = self.backbone(**inputs)  # class token / pooled features
            logits = self.probe(features)
            return logits
