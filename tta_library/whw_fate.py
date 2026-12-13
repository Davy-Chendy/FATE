"""Combine WHW feature alignment with the categorical FATE detection loss.

WHW computes the full-path alignment before the sampled-path probe. A logical
batch groups four images for one SGD update to the WHW adapters."""

from __future__ import annotations

import math
import os
from typing import Sequence

import torch

from models.dinov3_detection import detection_forward_with_logits
from tasks.detection2d.eval_tta import (
    _flat_cls_logits,
    detection_soft_kl_loss,
    select_detection_logits,
    set_batchnorm_eval,
)
from tasks.detection2d.eval_whw import WHWOnlineAdapter, _norm
from tasks.detection2d.whw_features import WHW_LOGICAL_BS4_FORWARD

WHW_FATE_METHOD = "WHW_FATE_LOSS"
WHW_FATE_PROTOCOL_VERSION = "det_whw_fate_categorical_adapter_bs4_w05_sel500_v1"
WHW_FATE_LOSS_COMPOSITION = "0.5_whw_image_plus_object_alignment_plus_0.5_paper_fate_categorical_soft_kl"
WHW_WEIGHT = 0.5
FATE_WEIGHT = 0.5
FATE_SCORE_THRESHOLD = 0.001
FATE_MAX_ANCHORS_PER_IMAGE = 4096
FATE_ANCHOR_SELECTION = "score_topk"


def _component_gradient_norm(
    loss: torch.Tensor,
    parameters: Sequence[torch.nn.Parameter],
) -> float:
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    total = 0.0
    for gradient in gradients:
        if gradient is not None:
            total += float(gradient.detach().float().square().sum().item())
    return math.sqrt(total)


def logical_batch_categorical_soft_kl(
    model: torch.nn.Module,
    images: Sequence[torch.Tensor],
    *,
    score_threshold: float = FATE_SCORE_THRESHOLD,
    max_anchors_per_image: int = FATE_MAX_ANCHORS_PER_IMAGE,
) -> tuple[torch.Tensor, int]:
    """Apply the main-table detection FATE loss to canonical per-image forwards.

    The teacher is deterministic ``eval()`` and detached.  The student uses the
    same historical detection FATE train-mode path with deterministic transform
    and batch-normalization state.  Independent sample DropPath is deliberately
    not enabled, matching the paper-facing DINOv3 detection artifacts.
    """

    if not images:
        raise ValueError("WHW+FATE requires a non-empty logical image batch")
    if score_threshold < 0:
        raise ValueError("score_threshold must be non-negative")
    if max_anchors_per_image <= 0:
        raise ValueError("max_anchors_per_image must be positive")

    was_training = model.training
    student_chunks: list[torch.Tensor] = []
    teacher_chunks: list[torch.Tensor] = []
    try:
        for image in images:
            model.eval()
            with torch.no_grad():
                _, teacher_outputs = detection_forward_with_logits(model, [image])
            teacher_logits, selected_indices = select_detection_logits(
                teacher_outputs,
                score_threshold,
                max_anchors_per_image,
                FATE_ANCHOR_SELECTION,
                0,
            )
            if teacher_logits.numel() == 0:
                continue

            model.train()
            model.transform.eval()
            set_batchnorm_eval(model)
            _, student_outputs = detection_forward_with_logits(model, [image])
            student_logits = _flat_cls_logits(student_outputs)[selected_indices]
            if student_logits.shape != teacher_logits.shape:
                raise RuntimeError(
                    "WHW+FATE teacher/student dense-logit shape mismatch: "
                    f"{tuple(teacher_logits.shape)} != {tuple(student_logits.shape)}"
                )
            student_chunks.append(student_logits)
            teacher_chunks.append(teacher_logits.detach())
    finally:
        model.train(was_training)

    if not student_chunks:
        reference = next(parameter for parameter in model.parameters() if parameter.requires_grad)
        return reference.sum() * 0.0, 0

    student = torch.cat(student_chunks, dim=0)
    teacher = torch.cat(teacher_chunks, dim=0)
    loss = detection_soft_kl_loss(student, teacher, "categorical")
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError(f"non-finite WHW+FATE categorical loss: {float(loss.detach())}")
    return loss, int(student.shape[0])


class WHWFATEOnlineAdapter(WHWOnlineAdapter):
    """WHW full-accuracy adapters with the main-table FATE loss."""

    def reset(self) -> None:
        super().reset()
        self.whw_loss_history: list[float] = []
        self.fate_loss_history: list[float] = []
        self.weighted_whw_loss_history: list[float] = []
        self.weighted_fate_loss_history: list[float] = []
        self.fate_selected_anchor_history: list[int] = []
        self.whw_component_grad_history: list[float] = []
        self.fate_component_grad_history: list[float] = []

    def _ensure_histories(self) -> None:
        if hasattr(self, "whw_loss_history"):
            return
        self.whw_loss_history = []
        self.fate_loss_history = []
        self.weighted_whw_loss_history = []
        self.weighted_fate_loss_history = []
        self.fate_selected_anchor_history = []
        self.whw_component_grad_history = []
        self.fate_component_grad_history = []

    def predict_then_adapt(self, images: Sequence[torch.Tensor]):
        self._ensure_histories()
        if not self.adaptation_enabled:
            detections, stats = self._predict_without_adaptation(images)
            self.whw_loss_history.append(0.0)
            self.fate_loss_history.append(0.0)
            self.weighted_whw_loss_history.append(0.0)
            self.weighted_fate_loss_history.append(0.0)
            self.fate_selected_anchor_history.append(0)
            self.whw_component_grad_history.append(0.0)
            self.fate_component_grad_history.append(0.0)
            return detections, {
                **stats,
                "fate_loss": 0.0,
                "fate_selected_anchors": 0,
                "method": WHW_FATE_METHOD,
            }
        if self.model.training:
            raise RuntimeError("WHW+FATE must enter each logical batch in eval mode")

        before = [parameter.detach().clone() for parameter in self.parameters]
        self.optimizer.zero_grad(set_to_none=True)
        autocast_enabled = self.amp and self.device.type == "cuda"
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16 if self.device.type == "cuda" else torch.bfloat16,
            enabled=autocast_enabled,
        ):
            # WHW is deliberately computed first on the deterministic full path.
            batch = self.extractor.target_batch(images)
            whw_loss, alignment_stats = self.aligner(
                batch.image_features,
                batch.object_features,
            )
            # Only the added FATE student forward enters train mode.
            fate_loss, selected_anchors = logical_batch_categorical_soft_kl(
                self.model,
                images,
            )
            weighted_whw_loss = WHW_WEIGHT * whw_loss
            weighted_fate_loss = FATE_WEIGHT * fate_loss
            total_loss = weighted_whw_loss + weighted_fate_loss

        audit_components = os.environ.get("WHW_FATE_AUDIT_COMPONENT_GRADS") == "1"
        whw_component_grad_norm = (
            _component_gradient_norm(weighted_whw_loss, self.parameters) if audit_components else 0.0
        )
        fate_component_grad_norm = (
            _component_gradient_norm(weighted_fate_loss, self.parameters) if audit_components else 0.0
        )
        self.whw_loss_history.append(float(whw_loss.detach()))
        self.fate_loss_history.append(float(fate_loss.detach()))
        self.weighted_whw_loss_history.append(float(weighted_whw_loss.detach()))
        self.weighted_fate_loss_history.append(float(weighted_fate_loss.detach()))
        self.fate_selected_anchor_history.append(int(selected_anchors))
        self.whw_component_grad_history.append(whw_component_grad_norm)
        self.fate_component_grad_history.append(fate_component_grad_norm)

        for name, value in (
            ("WHW alignment", whw_loss),
            ("categorical FATE", fate_loss),
            ("weighted WHW+FATE total", total_loss),
        ):
            if not bool(torch.isfinite(value).item()):
                raise FloatingPointError(f"non-finite {name}: {float(value.detach())}")

        updated = int(float(total_loss.detach()) > 0.0)
        grad_norm = 0.0
        clipped_grad_norm = 0.0
        if updated:
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = _norm(self.parameters, gradients=True)
            torch.nn.utils.clip_grad_norm_(self.parameters, max_norm=5.0)
            for parameter in self.parameters:
                if parameter.grad is not None:
                    parameter.grad.clamp_(min=-5.0, max=5.0)
            clipped_grad_norm = _norm(self.parameters, gradients=True)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

        update_norm = math.sqrt(
            sum(
                float((parameter.detach() - previous).float().square().sum().item())
                for parameter, previous in zip(self.parameters, before)
            )
        )
        if updated and (grad_norm <= 0.0 or update_norm <= 0.0):
            raise RuntimeError(
                f"WHW+FATE update gate failed: grad_norm={grad_norm} update_norm={update_norm}"
            )
        if self.model.training:
            raise RuntimeError("WHW+FATE did not restore the detector to eval mode")
        self.controller.assert_trainable_scope()
        return batch.detections, {
            **alignment_stats,
            "loss": float(total_loss.detach()),
            "whw_loss": float(whw_loss.detach()),
            "fate_loss": float(fate_loss.detach()),
            "weighted_whw_loss": float(weighted_whw_loss.detach()),
            "weighted_fate_loss": float(weighted_fate_loss.detach()),
            "fate_selected_anchors": selected_anchors,
            "whw_component_grad_norm": whw_component_grad_norm,
            "fate_component_grad_norm": fate_component_grad_norm,
            "component_gradient_audit": audit_components,
            "selected_objects": batch.selected_objects,
            "grad_norm": grad_norm,
            "clipped_grad_norm": clipped_grad_norm,
            "update_norm": update_norm,
            "updated": updated,
            "logical_batch_size": batch.batch_size,
            "prediction_forward": WHW_LOGICAL_BS4_FORWARD,
            "adaptation_forward": WHW_LOGICAL_BS4_FORWARD,
            "method": WHW_FATE_METHOD,
        }
