"""WHW shallow adapters for the ViT backbones used by RetinaNet.

The official WHW implementation inserts an AdaptFormer-style branch in
parallel with every transformer MLP.  This module keeps that placement while
supporting both backbone layouts used in this repository:

* DINOv3: ``model.backbone.body.blocks``
* timm VFMs: ``model.backbone.body.backbone.blocks``

The source detector checkpoint must be loaded before calling
``attach_whw_vit_adapters``.  The attachment freezes every pre-existing model
parameter and registers only the newly-created adapters as trainable.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

WHW_ADAPTER_ATTRIBUTE = "whw_vit_adapters"


class WHWShallowAdapter(nn.Module):
    """Official WHW/AdaptFormer shallow adapter without a residual add.

    The caller adds the returned tensor in parallel with the block MLP.  The
    zero-initialized up projection makes attachment exactly output preserving.
    """

    def __init__(self, dim: int, *, reduction: int = 32) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")
        bottleneck = int(dim) // int(reduction)
        if bottleneck <= 0:
            raise ValueError(
                f"WHW adapter bottleneck d//r must be positive, got dim={dim}, reduction={reduction}"
            )

        self.dim = int(dim)
        self.reduction = int(reduction)
        self.bottleneck = bottleneck
        self.layer_norm = nn.LayerNorm(self.dim)
        self.down_proj = nn.Linear(self.dim, self.bottleneck)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(self.bottleneck, self.dim)
        self.reset_official_parameters()

    def reset_official_parameters(self) -> None:
        """Apply the initialization used by the official WHW adapter."""

        with torch.no_grad():
            self.layer_norm.reset_parameters()
            nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.layer_norm(tokens)
        tokens = self.down_proj(tokens)
        tokens = self.activation(tokens)
        # Official WHW uses dropout=0 for the full-accuracy Ours setting.
        return self.up_proj(tokens)


@dataclass(frozen=True)
class WHWAdapterParameterReport:
    """Explicit trainable/frozen parameter inventory after attachment."""

    trainable_names: tuple[str, ...]
    frozen_names: tuple[str, ...]
    trainable_numel: int
    frozen_numel: int


@dataclass
class _ForwardFrame:
    enabled: bool
    deltas: list[Tensor]


def _last_normalized_dimension(norm: nn.Module) -> int:
    normalized_shape = getattr(norm, "normalized_shape", None)
    if normalized_shape is None:
        raise TypeError(
            "WHW adapter placement requires each block.norm2 to expose LayerNorm.normalized_shape"
        )
    if isinstance(normalized_shape, int):
        dim = normalized_shape
    else:
        shape = tuple(int(value) for value in normalized_shape)
        if not shape:
            raise ValueError("block.norm2.normalized_shape must not be empty")
        dim = shape[-1]
    if dim <= 0:
        raise ValueError(f"Invalid block embedding dimension: {dim}")
    return int(dim)


def _resolve_vit_blocks(model: nn.Module) -> tuple[str, Sequence[nn.Module]]:
    try:
        body = model.backbone.body
    except AttributeError as exc:
        raise AttributeError("Expected a RetinaNet-like model with model.backbone.body") from exc

    if hasattr(body, "blocks"):
        path = "backbone.body.blocks"
        blocks = body.blocks
    elif hasattr(body, "backbone") and hasattr(body.backbone, "blocks"):
        path = "backbone.body.backbone.blocks"
        blocks = body.backbone.blocks
    else:
        raise AttributeError(
            "Could not find ViT blocks at backbone.body.blocks (DINOv3) or "
            "backbone.body.backbone.blocks (timm VFMs)"
        )

    if not isinstance(blocks, (nn.ModuleList, nn.Sequential, list, tuple)):
        raise TypeError(f"{path} must be an ordered module sequence, got {type(blocks)!r}")
    if len(blocks) == 0:
        raise ValueError(f"{path} is empty")
    for index, block in enumerate(blocks):
        if not isinstance(block, nn.Module):
            raise TypeError(f"{path}[{index}] is not an nn.Module")
        if not isinstance(getattr(block, "norm2", None), nn.Module):
            raise AttributeError(f"{path}[{index}] has no nn.Module norm2")
    return path, blocks


def _reshape_delta_for_tensor(delta: Tensor, target: Tensor) -> Tensor:
    if delta.shape == target.shape:
        return delta
    if delta.numel() != target.numel():
        raise RuntimeError(
            "WHW adapter token count does not match the block output. This can "
            "happen when a training-mode stochastic-depth branch exposes only "
            "a token subset to norm2; keep the frozen backbone in eval mode. "
            f"adapter={tuple(delta.shape)}, output={tuple(target.shape)}"
        )
    if delta.ndim == 0 or target.ndim == 0 or delta.shape[-1] != target.shape[-1]:
        raise RuntimeError(
            "WHW adapter/output feature dimensions differ: "
            f"adapter={tuple(delta.shape)}, output={tuple(target.shape)}"
        )
    return delta.reshape_as(target)


def _add_adapter_deltas(output: Any, deltas: list[Tensor]) -> Any:
    if isinstance(output, Tensor):
        if len(deltas) != 1:
            raise RuntimeError(f"Expected one norm2 invocation for tensor block output, got {len(deltas)}")
        return output + _reshape_delta_for_tensor(deltas[0], output)

    if isinstance(output, (list, tuple)) and all(isinstance(item, Tensor) for item in output):
        output_tensors = list(output)
        if len(deltas) == len(output_tensors) and all(
            delta.numel() == target.numel() for delta, target in zip(deltas, output_tensors)
        ):
            updated = [
                target + _reshape_delta_for_tensor(delta, target)
                for target, delta in zip(output_tensors, deltas)
            ]
        else:
            feature_dims = {int(item.shape[-1]) for item in output_tensors if item.ndim > 0}
            delta_dims = {int(item.shape[-1]) for item in deltas if item.ndim > 0}
            if len(feature_dims) != 1 or delta_dims != feature_dims:
                raise RuntimeError("Cannot map flattened WHW adapter outputs back to block outputs")
            feature_dim = feature_dims.pop()
            flat_delta = torch.cat([item.reshape(-1, feature_dim) for item in deltas], dim=0)
            required_tokens = sum(item.numel() // feature_dim for item in output_tensors)
            if flat_delta.shape[0] != required_tokens:
                raise RuntimeError(
                    "WHW flattened adapter token count does not match list block output; "
                    "the frozen DINOv3 backbone must remain in eval mode"
                )
            updated = []
            offset = 0
            for target in output_tensors:
                token_count = target.numel() // feature_dim
                delta = flat_delta[offset : offset + token_count].reshape_as(target)
                updated.append(target + delta)
                offset += token_count
        return tuple(updated) if isinstance(output, tuple) else updated

    raise TypeError(
        "WHW adapters require each ViT block to return a Tensor or a list/tuple of Tensors, "
        f"got {type(output)!r}"
    )


class WHWViTAdapterController(nn.Module):
    """Own adapters and inject their residuals through scoped forward hooks."""

    def __init__(
        self,
        model: nn.Module,
        blocks: Sequence[nn.Module],
        *,
        block_path: str,
        reduction: int = 32,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_model_ref", weakref.ref(model))
        object.__setattr__(self, "_block_refs", tuple(weakref.ref(block) for block in blocks))
        self.block_path = str(block_path)
        self.reduction = int(reduction)
        self._enabled = bool(enabled)
        self._closed = False
        self._frame_stacks: list[list[_ForwardFrame]] = [[] for _ in blocks]
        self._hook_handles: list[RemovableHandle] = []

        adapters: list[WHWShallowAdapter] = []
        for block in blocks:
            dim = _last_normalized_dimension(block.norm2)
            adapter = WHWShallowAdapter(dim, reduction=self.reduction)
            reference_parameter = next(block.norm2.parameters(), None)
            if reference_parameter is not None:
                adapter.to(device=reference_parameter.device, dtype=reference_parameter.dtype)
            adapters.append(adapter)
        self.adapters = nn.ModuleList(adapters)

        self._register_hooks()
        self._initial_state = self._snapshot_adapter_state()

    def _register_hooks(self) -> None:
        for index, block_ref in enumerate(self._block_refs):
            block = block_ref()
            if block is None:  # pragma: no cover - guarded by the owning model
                raise RuntimeError("ViT block was released during WHW adapter attachment")
            self._hook_handles.append(block.register_forward_pre_hook(self._make_block_pre_hook(index)))
            self._hook_handles.append(
                block.norm2.register_forward_pre_hook(self._make_norm2_pre_hook(index))
            )
            self._hook_handles.append(
                block.register_forward_hook(
                    self._make_block_post_hook(index),
                    always_call=True,
                )
            )

    def _make_block_pre_hook(self, index: int):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...]) -> None:
            self._frame_stacks[index].append(
                _ForwardFrame(enabled=self._enabled and not self._closed, deltas=[])
            )

        return hook

    def _make_norm2_pre_hook(self, index: int):
        def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not self._frame_stacks[index]:
                raise RuntimeError("norm2 ran outside its WHW-managed ViT block forward")
            frame = self._frame_stacks[index][-1]
            if not frame.enabled:
                return
            if not inputs or not isinstance(inputs[0], Tensor):
                raise TypeError("WHW block.norm2 must receive a Tensor as its first argument")
            frame.deltas.append(self.adapters[index](inputs[0]))

        return hook

    def _make_block_post_hook(self, index: int):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not self._frame_stacks[index]:
                raise RuntimeError("WHW ViT block post-hook has no matching forward frame")
            frame = self._frame_stacks[index].pop()
            if output is None or not frame.enabled:
                return output
            if not frame.deltas:
                raise RuntimeError(
                    f"{self.block_path}[{index}] did not call norm2; cannot place WHW adapter"
                )
            return _add_adapter_deltas(output, frame.deltas)

        return hook

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._closed

    def set_enabled(self, enabled: bool) -> None:
        if self._closed and enabled:
            raise RuntimeError("Cannot re-enable a closed WHW adapter controller")
        self._enabled = bool(enabled)

    def _snapshot_adapter_state(self) -> dict[str, Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items()}

    def initial_adapter_state(self) -> dict[str, Tensor]:
        """Return a defensive copy of the small, adapter-only reset state."""

        return {name: value.clone() for name, value in self._initial_state.items()}

    def capture_reset_state(self) -> None:
        """Replace the reset point with the current adapter-only state."""

        self._initial_state = self._snapshot_adapter_state()

    @torch.no_grad()
    def reset(self) -> None:
        """Restore initial adapter parameters and discard their accumulated gradients."""

        current = self.state_dict()
        if current.keys() != self._initial_state.keys():  # pragma: no cover - structural guard
            raise RuntimeError("WHW adapter structure changed after reset state was captured")
        for name, target in current.items():
            target.copy_(self._initial_state[name].to(device=target.device, dtype=target.dtype))
        for parameter in self.parameters():
            parameter.grad = None
        for stack in self._frame_stacks:
            stack.clear()

    def parameter_report(self) -> WHWAdapterParameterReport:
        model = self._model_ref()
        if model is None:  # pragma: no cover - guarded by controller ownership
            raise RuntimeError("Owning detector no longer exists")
        trainable_names: list[str] = []
        frozen_names: list[str] = []
        trainable_numel = 0
        frozen_numel = 0
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                trainable_names.append(name)
                trainable_numel += parameter.numel()
            else:
                frozen_names.append(name)
                frozen_numel += parameter.numel()
        return WHWAdapterParameterReport(
            trainable_names=tuple(trainable_names),
            frozen_names=tuple(frozen_names),
            trainable_numel=trainable_numel,
            frozen_numel=frozen_numel,
        )

    def assert_trainable_scope(self) -> None:
        """Assert that adapters are trainable and every original parameter is frozen."""

        model = self._model_ref()
        if model is None:  # pragma: no cover - guarded by controller ownership
            raise RuntimeError("Owning detector no longer exists")
        adapter_parameter_ids = {id(parameter) for parameter in self.parameters()}
        if not adapter_parameter_ids:
            raise AssertionError("WHW controller has no adapter parameters")
        violations: list[str] = []
        for name, parameter in model.named_parameters():
            is_adapter = id(parameter) in adapter_parameter_ids
            if is_adapter != bool(parameter.requires_grad):
                expected = "trainable" if is_adapter else "frozen"
                violations.append(f"{name} (expected {expected})")
        if violations:
            raise AssertionError("Invalid WHW trainable scope: " + ", ".join(violations[:12]))

    def close(self) -> None:
        """Remove injection hooks; primarily useful when disposing a test model."""

        if self._closed:
            return
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for stack in self._frame_stacks:
            stack.clear()
        self._closed = True
        self._enabled = False

    def extra_repr(self) -> str:
        return (
            f"blocks={len(self.adapters)}, reduction={self.reduction}, "
            f"enabled={self.enabled}, path={self.block_path!r}"
        )


def attach_whw_vit_adapters(
    model: nn.Module,
    *,
    reduction: int = 32,
    enabled: bool = True,
) -> WHWViTAdapterController:
    """Attach WHW adapters after loading a source detector checkpoint.

    This function intentionally does not load a detector checkpoint.  Calling
    it after checkpoint loading prevents adapter keys from weakening strict
    source-checkpoint validation.
    """

    if hasattr(model, WHW_ADAPTER_ATTRIBUTE):
        raise RuntimeError(f"Model already has {WHW_ADAPTER_ATTRIBUTE!r}")
    block_path, blocks = _resolve_vit_blocks(model)
    controller = WHWViTAdapterController(
        model,
        blocks,
        block_path=block_path,
        reduction=reduction,
        enabled=enabled,
    )

    original_parameters = list(model.parameters())
    original_requires_grad = [parameter.requires_grad for parameter in original_parameters]
    try:
        for parameter in original_parameters:
            parameter.requires_grad_(False)
        # Preserve the detector's pre-attachment train/eval state for the new child.
        controller.train(model.training)
        model.add_module(WHW_ADAPTER_ATTRIBUTE, controller)
        for parameter in controller.parameters():
            parameter.requires_grad_(True)
        controller.assert_trainable_scope()
    except Exception:
        controller.close()
        if getattr(model, WHW_ADAPTER_ATTRIBUTE, None) is controller:
            delattr(model, WHW_ADAPTER_ATTRIBUTE)
        for parameter, requires_grad in zip(original_parameters, original_requires_grad):
            parameter.requires_grad_(requires_grad)
        raise
    return controller


__all__ = [
    "WHW_ADAPTER_ATTRIBUTE",
    "WHWAdapterParameterReport",
    "WHWShallowAdapter",
    "WHWViTAdapterController",
    "attach_whw_vit_adapters",
]
