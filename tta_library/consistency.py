"""FATE for classification, Algorithm 1 in the paper."""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

NORM_LAYERS = (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)


def configure_model(model, independent_drop_path=False):
    """Line 6. Freeze the source model, then enable normalization scale and shift."""
    model.train()
    model.requires_grad_(False)
    for module in model.modules():
        if independent_drop_path and hasattr(module, "independent_sample_drop"):
            module.independent_sample_drop = True
        if isinstance(module, NORM_LAYERS):
            module.requires_grad_(True)
        if isinstance(module, nn.BatchNorm2d):
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
    return model


def collect_params(model):
    params, names = [], []
    for name, layer in model.named_modules():
        if isinstance(layer, NORM_LAYERS):
            for field, parameter in layer.named_parameters():
                if field in ("weight", "bias"):
                    params.append(parameter)
                    names.append(f"{name}.{field}")
    return params, names


def logits(model, images):
    """Read one class distribution per image, with shape [batch, classes]."""
    if hasattr(model, "forward_consistency_logits"):
        output = model.forward_consistency_logits(images)
        return output[0] if isinstance(output, tuple) else output
    tokens = model.backbone.forward_features(images)
    return model.probe(tokens["x_norm_clstoken"])


def consistency_loss(probe, anchor):
    """Forward KL from the fixed full-path distribution to the sampled path."""
    return F.kl_div(probe.log_softmax(dim=1), anchor.softmax(dim=1).detach(), reduction="batchmean")


class ConsistencyTTA(nn.Module):
    """Carry model parameters and optimizer momentum through one unlabeled stream."""

    def __init__(self, model, optimizer, *, save_initial_state=False):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        # Table 1 reloads a fresh source model at every domain boundary.
        self.initial = None
        if save_initial_state:
            self.initial = deepcopy((model.state_dict(), optimizer.state_dict()))

    @torch.enable_grad()
    def forward(self, images):
        # Line 9. Score the current batch with every residual block active.
        self.model.eval()
        with torch.no_grad():
            anchor = logits(self.model, images)

        # Lines 10–11. Sample a path on the same input and compare class logits.
        self.model.train()
        probe = logits(self.model, images)
        loss = consistency_loss(probe, anchor)

        # Line 12. The new parameters take effect on the next batch.
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return anchor.detach()

    def reset(self):
        """Restore both model and optimizer for a new stream."""
        if self.initial is None:
            raise RuntimeError("Set save_initial_state=True to enable reset().")
        model_state, optimizer_state = deepcopy(self.initial)
        self.model.load_state_dict(model_state, strict=True)
        self.optimizer.load_state_dict(optimizer_state)
