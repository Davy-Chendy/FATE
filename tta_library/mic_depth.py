"""Faithful depth-MIC core for online metric-depth adaptation.

This module intentionally contains no dataset or evaluator code.  The caller
provides a ``forward_depth(model, images)`` bridge that returns continuous
metric depth.  Images are expected to have already undergone the source
model's normal preprocessing (including normalization).

The released MIC code applies masking after patch embedding and contains a
``mask_token.module`` bug.  The depth protocol used here explicitly requires
masked RGB input, so this port zeroes normalized RGB in 4x4 blocks before the
model.  That semantic difference is exposed in diagnostics rather than hidden.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

DepthForward = Callable[[nn.Module, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class MICStepResult:
    """Output of one online MIC sample.

    ``prediction`` is the updated EMA teacher's unmasked metric-depth output,
    i.e. MIC uses adapt-then-predict.  ``trace`` is JSON-serializable apart
    from the prediction tensor itself.
    """

    prediction: torch.Tensor
    trace: dict[str, Any]


def _cpu_source_state(model: nn.Module) -> dict[str, Any]:
    """Clone a model state to CPU without retaining live tensor aliases."""

    # Moving each tensor directly avoids a transient second full model copy on
    # CUDA.  That matters for the native 352x1120 KITTI gate, where student,
    # teacher, gradients, and Adam state already consume substantial memory.
    return {
        name: value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for name, value in model.state_dict().items()
    }


def _tensor_l2_norm(tensors: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    if not tensors:
        return torch.zeros((), device=device, dtype=torch.float32)
    total = torch.zeros((), device=device, dtype=torch.float32)
    for tensor in tensors:
        total = total + tensor.detach().float().square().sum()
    return total.sqrt()


def metric_depth_l1_nonzero_target(
    student_depth: torch.Tensor,
    teacher_depth: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Official MIC L1: mean absolute error where the teacher target is nonzero."""

    if student_depth.shape != teacher_depth.shape:
        raise RuntimeError(
            "Student and teacher metric-depth shapes differ: "
            f"{tuple(student_depth.shape)} vs {tuple(teacher_depth.shape)}"
        )
    valid = teacher_depth != 0
    valid_pixels = int(valid.sum().item())
    if valid_pixels == 0:
        raise RuntimeError("MIC teacher target contains no nonzero depth pixels")
    loss = (student_depth - teacher_depth).abs().masked_select(valid).mean()
    return loss, valid_pixels


class MICDepthAdapter:
    """Masked Image Consistency for a single online metric-depth stream.

    The implementation locks every non-LR method hyperparameter to the
    supplementary material: RGB block size 4, mask ratio 0.5, EMA alpha
    0.999, batch size 1, one Adam update per sample, and L1 consistency in
    continuous metric-depth space.  Student and teacher stay in eval mode, so
    masking is the only stochastic test-time view.
    """

    METHOD = "depth_mic"
    PROTOCOL_VERSION = "depth_mic_protocol_v1"
    OFFICIAL_PATCH_SIZE = 4
    OFFICIAL_MASK_RATIO = 0.5
    OFFICIAL_EMA_ALPHA = 0.999
    MASK_SEMANTICS = "normalized_rgb_4x4_block_zeroing_before_model"
    PREDICTION_TIMING = "adapt_then_predict_updated_ema_teacher"

    def __init__(
        self,
        student: nn.Module,
        forward_depth: DepthForward,
        *,
        lr: float,
        ema_alpha: float = OFFICIAL_EMA_ALPHA,
        mask_ratio: float = OFFICIAL_MASK_RATIO,
        patch_size: int = OFFICIAL_PATCH_SIZE,
        seed: int = 1,
        camera_scale_ratio: float = 1.0,
        adaptation_enabled: bool = True,
        diagnostic_steps: int = 100,
    ) -> None:
        if not callable(forward_depth):
            raise TypeError("forward_depth must be callable")
        if not math.isfinite(float(lr)) or float(lr) < 0.0:
            raise ValueError(f"lr must be finite and non-negative, got {lr!r}")
        if float(camera_scale_ratio) != 1.0:
            raise ValueError(
                "NYU-C/KITTI-C preserve the source camera; "
                f"camera_scale_ratio must be exactly 1.0, got {camera_scale_ratio!r}"
            )
        if int(patch_size) != self.OFFICIAL_PATCH_SIZE:
            raise ValueError(f"Depth MIC fixes patch_size={self.OFFICIAL_PATCH_SIZE}; got {patch_size!r}")
        if float(mask_ratio) != self.OFFICIAL_MASK_RATIO:
            raise ValueError(f"Depth MIC fixes mask_ratio={self.OFFICIAL_MASK_RATIO}; got {mask_ratio!r}")
        if float(ema_alpha) != self.OFFICIAL_EMA_ALPHA:
            raise ValueError(f"Depth MIC fixes ema_alpha={self.OFFICIAL_EMA_ALPHA}; got {ema_alpha!r}")
        if int(diagnostic_steps) < 0:
            raise ValueError("diagnostic_steps must be non-negative")

        self.student = student
        self.forward_depth = forward_depth
        self.lr = float(lr)
        self.ema_alpha = float(ema_alpha)
        self.mask_ratio = float(mask_ratio)
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.camera_scale_ratio = float(camera_scale_ratio)
        self.adaptation_enabled = bool(adaptation_enabled)
        self.diagnostic_steps = int(diagnostic_steps)

        # Eval mode is part of the method, not merely an inference convenience:
        # it prevents DropPath/dropout and buffer updates from becoming a second
        # source of test-time stochasticity.
        self.student.eval()
        self.student.requires_grad_(self.adaptation_enabled)
        self.teacher = copy.deepcopy(self.student)
        self.teacher.eval()
        self.teacher.requires_grad_(False)

        self._assert_parameter_alignment()
        self._source_state = _cpu_source_state(self.student)
        self._mask_generator = torch.Generator(device="cpu")
        self._mask_generator.manual_seed(self.seed)
        self.optimizer: torch.optim.Adam | None = None

        self._num_predictions = 0
        self._num_updates = 0
        self._num_ema_updates = 0
        self._num_resets = 0
        self._diagnostic_trace: list[dict[str, Any]] = []
        self._last_trace: dict[str, Any] | None = None
        self._new_optimizer()

    def _assert_parameter_alignment(self) -> None:
        student = list(self.student.named_parameters())
        teacher = list(self.teacher.named_parameters())
        if not student:
            raise RuntimeError("MIC requires a model with trainable parameters")
        if len(student) != len(teacher):
            raise RuntimeError("Student/teacher parameter counts differ")
        for (student_name, student_param), (teacher_name, teacher_param) in zip(student, teacher):
            if student_name != teacher_name or student_param.shape != teacher_param.shape:
                raise RuntimeError(
                    "Student/teacher parameters are not aligned: "
                    f"{student_name}{tuple(student_param.shape)} vs "
                    f"{teacher_name}{tuple(teacher_param.shape)}"
                )

    def _new_optimizer(self) -> None:
        if not self.adaptation_enabled:
            self.optimizer = None
            return
        params = [parameter for parameter in self.student.parameters()]
        if not params or any(not parameter.requires_grad for parameter in params):
            raise RuntimeError("MIC Adam must contain every student parameter")
        # Do not override Adam defaults: betas=(0.9, 0.999), eps=1e-8,
        # weight_decay=0, amsgrad=False in the audited official implementation.
        self.optimizer = torch.optim.Adam(params, lr=self.lr)

    @staticmethod
    def _validate_depth(depth: torch.Tensor, *, name: str, batch_size: int) -> None:
        if not torch.is_tensor(depth):
            raise TypeError(f"{name} must be a tensor, got {type(depth)!r}")
        if depth.ndim != 4 or depth.shape[0] != batch_size or depth.shape[1] != 1:
            raise RuntimeError(f"{name} must have shape [B,1,H,W], got {tuple(depth.shape)}")
        if not torch.is_floating_point(depth):
            raise RuntimeError(f"{name} must be floating point, got {depth.dtype}")
        if not bool(torch.isfinite(depth).all().item()):
            raise FloatingPointError(f"{name} contains NaN or Inf")

    def make_mask(self, images: torch.Tensor) -> torch.Tensor:
        """Draw one CPU-RNG block mask and move it to ``images.device``.

        The RNG is deliberately independent from PyTorch's global CPU/CUDA
        generators.  ``reset_domain`` does not rewind it.
        """

        if images.ndim != 4 or images.shape[0] != 1:
            raise ValueError(f"Depth MIC requires bs=1 BCHW input, got {tuple(images.shape)}")
        height, width = int(images.shape[-2]), int(images.shape[-1])
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid image shape {tuple(images.shape)}")
        grid_h = math.ceil(height / self.patch_size)
        grid_w = math.ceil(width / self.patch_size)
        values = torch.rand(
            (1, 1, grid_h, grid_w),
            generator=self._mask_generator,
            device="cpu",
            dtype=torch.float32,
        )
        keep = (values > self.mask_ratio).to(dtype=torch.float32)
        mask = keep.repeat_interleave(self.patch_size, dim=2).repeat_interleave(self.patch_size, dim=3)
        mask = mask[:, :, :height, :width]
        return mask.to(device=images.device, dtype=images.dtype, non_blocking=False)

    def _forward_teacher(self, images: torch.Tensor) -> torch.Tensor:
        self.teacher.eval()
        with torch.no_grad():
            depth = self.forward_depth(self.teacher, images).float()
        self._validate_depth(depth, name="teacher metric depth", batch_size=images.shape[0])
        return depth.detach()

    def _forward_student(self, images: torch.Tensor) -> torch.Tensor:
        self.student.eval()
        depth = self.forward_depth(self.student, images).float()
        self._validate_depth(depth, name="student metric depth", batch_size=images.shape[0])
        return depth

    def predict_only(self, images: torch.Tensor) -> torch.Tensor:
        """Return the current unmasked teacher prediction without changing state."""

        if images.ndim != 4 or images.shape[0] != 1:
            raise ValueError(f"Depth MIC requires bs=1 BCHW input, got {tuple(images.shape)}")
        prediction = self._forward_teacher(images)
        self.student.eval()
        self.teacher.eval()
        return prediction

    def _grad_statistics(
        self,
        *,
        capture_detail: bool,
    ) -> tuple[
        torch.Tensor | None,
        int | None,
        int | None,
        list[str] | None,
        bool | None,
    ]:
        # Full-parameter scans force a CUDA synchronization and touch every
        # backbone tensor.  They are gate diagnostics, not part of MIC itself,
        # so keep them to the explicitly requested diagnostic prefix rather
        # than imposing that cost on every selection/full sample.
        if not capture_detail:
            return None, None, None, None, None
        named_parameters = list(self.student.named_parameters())
        gradients = [
            (name, parameter.grad) for name, parameter in named_parameters if parameter.grad is not None
        ]
        device = named_parameters[0][1].device
        grad_norm = _tensor_l2_norm([gradient for _, gradient in gradients], device)
        nonzero_flags = (
            torch.stack([(gradient.detach() != 0).any() for _, gradient in gradients])
            .detach()
            .cpu()
            .tolist()
            if gradients
            else []
        )
        nonzero_names = [name for (name, _), is_nonzero in zip(gradients, nonzero_flags) if is_nonzero]
        nonzero = sum(nonzero_flags)
        finite = not gradients or bool(
            torch.stack([torch.isfinite(gradient.detach()).all() for _, gradient in gradients]).all().item()
        )
        return grad_norm, len(gradients), nonzero, nonzero_names, finite

    def _student_delta_statistics(
        self,
        before: list[torch.Tensor] | None,
    ) -> tuple[float | None, int | None, list[str] | None, bool | None]:
        if before is None:
            return None, None, None, None
        named_parameters = list(self.student.named_parameters())
        device = named_parameters[0][1].device
        squared_norm = torch.zeros((), device=device, dtype=torch.float32)
        changed_terms: list[torch.Tensor] = []
        finite_terms: list[torch.Tensor] = []
        names: list[str] = []
        for (name, parameter), old in zip(named_parameters, before):
            delta = parameter.detach() - old
            squared_norm = squared_norm + delta.float().square().sum()
            changed_terms.append((delta != 0).any())
            finite_terms.append(torch.isfinite(delta).all())
            names.append(name)
        norm = squared_norm.sqrt()
        changed_flags = torch.stack(changed_terms).detach().cpu().tolist()
        changed_names = [name for name, is_changed in zip(names, changed_flags) if is_changed]
        changed = sum(changed_flags)
        finite = bool(torch.stack(finite_terms).all().item())
        return float(norm.item()), changed, changed_names, finite

    @torch.no_grad()
    def _ema_update(
        self,
        *,
        capture_detail: bool,
    ) -> tuple[float | None, float | None, float | None, bool | None]:
        alpha = self.ema_alpha
        first_param = next(self.teacher.parameters())
        delta_squared = torch.zeros((), device=first_param.device, dtype=torch.float32)
        residual_squared = torch.zeros((), device=first_param.device, dtype=torch.float32)
        residual_max_abs = torch.zeros((), device=first_param.device, dtype=torch.float32)
        finite_terms: list[torch.Tensor] = []
        for (teacher_name, teacher_param), (student_name, student_param) in zip(
            self.teacher.named_parameters(), self.student.named_parameters()
        ):
            if teacher_name != student_name:
                raise RuntimeError(f"EMA parameter order mismatch: {teacher_name!r} vs {student_name!r}")
            old_teacher = teacher_param.detach().clone() if capture_detail else None
            # Faithfully preserve the supplementary implementation's FP32
            # evaluation order:
            #   ema[:] = alpha * ema[:] + (1 - alpha) * student[:]
            # `mul_().add_()` is mathematically equivalent, but it has a
            # different intermediate-rounding/FMA path and differs by up to an
            # FP32 ULP for the large LayerScale values used by DINOv3.
            updated_teacher = alpha * teacher_param.detach() + (1.0 - alpha) * student_param.detach()
            teacher_param.copy_(updated_teacher)
            if capture_detail:
                assert old_teacher is not None
                expected = alpha * old_teacher + (1.0 - alpha) * student_param.detach()
                teacher_delta = teacher_param.detach() - old_teacher
                residual = teacher_param.detach() - expected
                delta_squared = delta_squared + teacher_delta.float().square().sum()
                residual_squared = residual_squared + residual.float().square().sum()
                residual_max_abs = torch.maximum(
                    residual_max_abs,
                    residual.detach().float().abs().max(),
                )
                finite_terms.append(torch.isfinite(teacher_param).all())
        self._num_ema_updates += 1
        if not capture_detail:
            return None, None, None, None
        delta_norm = delta_squared.sqrt()
        residual_norm = residual_squared.sqrt()
        finite = bool(torch.stack(finite_terms).all().item())
        return (
            float(delta_norm.item()),
            float(residual_norm.item()),
            float(residual_max_abs.item()),
            finite,
        )

    @torch.enable_grad()
    def step(self, images: torch.Tensor) -> MICStepResult:
        """Adapt on one target image and predict with the updated EMA teacher."""

        if images.ndim != 4 or images.shape[0] != 1:
            raise ValueError(f"Depth MIC requires bs=1 BCHW input, got {tuple(images.shape)}")
        if not torch.is_floating_point(images):
            raise ValueError(f"Depth MIC expects floating normalized RGB, got {images.dtype}")
        if images.shape[1] != 3:
            raise ValueError(f"Depth MIC expects normalized RGB with 3 channels, got {images.shape[1]}")

        step_index = self._num_predictions
        self._num_predictions += 1
        capture_detail = self._num_updates < self.diagnostic_steps

        if not self.adaptation_enabled:
            prediction = self.predict_only(images)
            trace = {
                "step": step_index,
                "adaptation_enabled": False,
                "updated": False,
                "prediction_timing": self.PREDICTION_TIMING,
                "prediction_shape": list(prediction.shape),
                "prediction_finite": bool(torch.isfinite(prediction).all().item()),
                "mask_semantics": self.MASK_SEMANTICS,
            }
            self._last_trace = trace
            return MICStepResult(prediction=prediction, trace=trace)

        assert self.optimizer is not None
        self.student.eval()
        self.teacher.eval()
        self.optimizer.zero_grad(set_to_none=True)

        # The old EMA teacher supplies an unmasked, detached consistency target.
        teacher_target = self._forward_teacher(images)
        mask = self.make_mask(images)
        masked_images = images * mask
        student_depth = self._forward_student(masked_images)
        loss, teacher_nonzero_pixels = metric_depth_l1_nonzero_target(
            student_depth,
            teacher_target,
        )
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"MIC L1 is not finite: {loss.detach().item()}")

        student_before = (
            [parameter.detach().clone() for parameter in self.student.parameters()]
            if capture_detail
            else None
        )
        loss.backward()
        (
            grad_norm,
            grad_tensors,
            nonzero_grad_tensors,
            nonzero_grad_names,
            gradients_finite,
        ) = self._grad_statistics(capture_detail=capture_detail)
        if capture_detail and (
            not gradients_finite or grad_norm is None or not bool(torch.isfinite(grad_norm).item())
        ):
            raise FloatingPointError("MIC student gradients contain NaN or Inf")
        self.optimizer.step()
        self._num_updates += 1

        (
            student_delta,
            changed_tensors,
            changed_parameter_names,
            student_delta_finite,
        ) = self._student_delta_statistics(student_before)
        (
            teacher_delta,
            ema_residual,
            ema_residual_max_abs,
            teacher_finite,
        ) = self._ema_update(capture_detail=capture_detail)

        # Official timing: current output is produced after Adam and EMA, using
        # the updated teacher on the same unmasked RGB image.
        prediction = self._forward_teacher(images)
        prediction_finite = bool(torch.isfinite(prediction).all().item())
        mask_keep_fraction = float(mask.detach().float().mean().item())
        trace = {
            "step": step_index,
            "adaptation_enabled": True,
            "updated": True,
            "diagnostic_detail": capture_detail,
            "loss_metric_depth_l1": float(loss.detach().item()),
            "teacher_nonzero_pixels": teacher_nonzero_pixels,
            "mask_keep_fraction": mask_keep_fraction,
            "mask_fraction": 1.0 - mask_keep_fraction,
            "mask_shape": list(mask.shape),
            "mask_semantics": self.MASK_SEMANTICS,
            "grad_norm": float(grad_norm.detach().item()) if grad_norm is not None else None,
            "grad_parameter_tensors": grad_tensors,
            "nonzero_grad_parameter_tensors": nonzero_grad_tensors,
            "nonzero_grad_parameter_names": nonzero_grad_names,
            "student_delta_norm": student_delta,
            "student_changed_parameter_tensors": changed_tensors,
            "student_changed_parameter_names": changed_parameter_names,
            "teacher_ema_delta_norm": teacher_delta,
            "teacher_ema_residual_norm": ema_residual,
            "teacher_ema_residual_max_abs": ema_residual_max_abs,
            "student_depth_shape": list(student_depth.shape),
            "teacher_target_shape": list(teacher_target.shape),
            "prediction_shape": list(prediction.shape),
            "prediction_timing": self.PREDICTION_TIMING,
            "loss_finite": bool(torch.isfinite(loss).item()),
            "gradients_finite": gradients_finite,
            "student_delta_finite": student_delta_finite,
            "teacher_parameters_finite": teacher_finite,
            "prediction_finite": prediction_finite,
        }
        self._last_trace = trace
        if capture_detail:
            self._diagnostic_trace.append(copy.deepcopy(trace))

        self.optimizer.zero_grad(set_to_none=True)
        self.student.eval()
        self.teacher.eval()
        return MICStepResult(prediction=prediction.detach(), trace=trace)

    def forward(self, images: torch.Tensor) -> MICStepResult:
        return self.step(images)

    __call__ = forward

    def reset_domain(self) -> None:
        """Restore source student/teacher/Adam without rewinding mask RNG."""

        self.student.load_state_dict(self._source_state, strict=True)
        self.teacher.load_state_dict(self._source_state, strict=True)
        self.student.eval()
        self.student.requires_grad_(self.adaptation_enabled)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self._new_optimizer()
        self._num_resets += 1

    def parameter_manifest(self) -> dict[str, Any]:
        student_trainable = [
            name for name, parameter in self.student.named_parameters() if parameter.requires_grad
        ]
        student_frozen = [
            name for name, parameter in self.student.named_parameters() if not parameter.requires_grad
        ]
        teacher_trainable = [
            name for name, parameter in self.teacher.named_parameters() if parameter.requires_grad
        ]
        teacher_frozen = [
            name for name, parameter in self.teacher.named_parameters() if not parameter.requires_grad
        ]
        return {
            "student_trainable_parameter_names": student_trainable,
            "student_frozen_parameter_names": student_frozen,
            "teacher_trainable_parameter_names": teacher_trainable,
            "teacher_frozen_parameter_names": teacher_frozen,
            "student_trainable_parameters": sum(
                parameter.numel() for parameter in self.student.parameters() if parameter.requires_grad
            ),
            "student_frozen_parameters": sum(
                parameter.numel() for parameter in self.student.parameters() if not parameter.requires_grad
            ),
            "teacher_trainable_parameters": sum(
                parameter.numel() for parameter in self.teacher.parameters() if parameter.requires_grad
            ),
            "teacher_frozen_parameters": sum(
                parameter.numel() for parameter in self.teacher.parameters() if not parameter.requires_grad
            ),
        }

    def diagnostics(self) -> dict[str, Any]:
        traces = self._diagnostic_trace
        losses = [float(trace["loss_metric_depth_l1"]) for trace in traces]
        grad_norms = [float(trace["grad_norm"]) for trace in traces]
        student_deltas = [
            float(trace["student_delta_norm"])
            for trace in traces
            if trace["student_delta_norm"] is not None
        ]
        teacher_deltas = [
            float(trace["teacher_ema_delta_norm"])
            for trace in traces
            if trace["teacher_ema_delta_norm"] is not None
        ]
        optimizer_defaults = None
        if self.optimizer is not None:
            group = self.optimizer.param_groups[0]
            optimizer_defaults = {
                "name": "Adam",
                "lr": float(group["lr"]),
                "betas": [float(value) for value in group["betas"]],
                "eps": float(group["eps"]),
                "weight_decay": float(group["weight_decay"]),
                "amsgrad": bool(group["amsgrad"]),
            }
        return {
            "method": self.METHOD,
            "protocol_version": self.PROTOCOL_VERSION,
            "adaptation_enabled": self.adaptation_enabled,
            "batch_size": 1,
            "prediction_timing": self.PREDICTION_TIMING,
            "teacher_target": "old_ema_teacher_unmasked_detached_metric_depth",
            "student_input": self.MASK_SEMANTICS,
            "loss": "continuous_metric_depth_l1",
            "ema_order": "after_adam_before_current_prediction",
            "ema_update_expression": (
                "official_out_of_place_rhs_alpha_teacher_plus_one_minus_alpha_student"
            ),
            "ema_updates_parameters_only": True,
            "student_mode": "eval",
            "teacher_mode": "eval",
            "mask_ratio": self.mask_ratio,
            "patch_size": self.patch_size,
            "ema_alpha": self.ema_alpha,
            "camera_scale_ratio": self.camera_scale_ratio,
            "mask_rng": "independent_cpu_generator_not_reset_at_domain_boundary",
            "mask_seed": self.seed,
            "optimizer": optimizer_defaults,
            "num_predictions": self._num_predictions,
            "num_updates": self._num_updates,
            "num_ema_updates": self._num_ema_updates,
            "num_resets": self._num_resets,
            "diagnostic_steps_requested": self.diagnostic_steps,
            "diagnostic_steps_captured": len(traces),
            "mean_diagnostic_loss": sum(losses) / len(losses) if losses else None,
            "mean_diagnostic_grad_norm": sum(grad_norms) / len(grad_norms) if grad_norms else None,
            "mean_diagnostic_student_delta_norm": (
                sum(student_deltas) / len(student_deltas) if student_deltas else None
            ),
            "mean_diagnostic_teacher_ema_delta_norm": (
                sum(teacher_deltas) / len(teacher_deltas) if teacher_deltas else None
            ),
            "parameter_manifest": self.parameter_manifest(),
            "first_n_step_trace": copy.deepcopy(traces),
            "last_trace": copy.deepcopy(self._last_trace),
        }


__all__ = ["MICDepthAdapter", "MICStepResult", "metric_depth_l1_nonzero_target"]
