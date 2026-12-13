"""2D detection evaluation and test-time adaptation for KITTI-C, COCO-C, or COCO-O."""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.coco_detection import COCO_CLASSES, COCODetectionDataset
from datasets.kitti_detection import (
    KITTI_CLASSES,
    KITTIDetectionDataset,
    detection_collate_fn,
    discover_kittic_conditions,
)
from datasets.pascal_voc_detection import (
    PascalVOCDetectionDataset,
    coco_label_to_voc_category_id,
)
from models.dinov3_detection import (
    detection_forward_with_logits,
    load_retinanet_dinov3_from_checkpoint,
)
from models.vfm_detection import build_retinanet_vfm
from tasks.detection2d.eata_fisher import ewc_loss, load_eata_fisher
from tta_library.spa import (
    bernoulli_kl_per_entry,
    gaussian_noise_view,
    low_frequency_mask_view,
)
from utils.coco_detection_eval import COCOEvaluator
from utils.detection_metrics import DetectionMAP, KITTIDetectionR40

NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm)
BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)


def load_retinanet_from_checkpoint(args, checkpoint):
    ckpt_args = checkpoint.get("args", {})
    vfm_id = ckpt_args.get("vfm_id")
    if not vfm_id:
        return load_retinanet_dinov3_from_checkpoint(args, checkpoint)

    requested_feature_pyramid = getattr(args, "feature_pyramid", None)
    fixed_size = ckpt_args.get("fixed_size")
    if fixed_size is not None:
        fixed_size = tuple(int(item) for item in fixed_size)
    model = build_retinanet_vfm(
        vfm_id=vfm_id,
        num_classes=args.num_classes
        or checkpoint.get("num_classes", ckpt_args.get("num_classes", len(COCO_CLASSES))),
        drop_path_rate=args.drop_path_rate
        if args.drop_path_rate >= 0
        else ckpt_args.get("drop_path_rate", 0.1),
        out_layer=args.out_layer or ckpt_args.get("out_layer", "last"),
        out_channels=args.out_channels or ckpt_args.get("out_channels", 256),
        norm_groups=args.norm_groups or ckpt_args.get("norm_groups", 32),
        feature_pyramid=ckpt_args.get("feature_pyramid", False)
        if requested_feature_pyramid is None
        else requested_feature_pyramid,
        pyramid_style=getattr(args, "pyramid_style", None) or ckpt_args.get("pyramid_style", "retinanet"),
        min_size=args.min_size or ckpt_args.get("min_size", 384),
        max_size=args.max_size or ckpt_args.get("max_size", 1280),
        size_divisible=ckpt_args.get("size_divisible", 32),
        fixed_size=fixed_size,
        anchor_sizes=args.anchor_sizes or ckpt_args.get("anchor_sizes", [32, 64, 128, 256, 512]),
        anchor_ratios=args.anchor_ratios or ckpt_args.get("anchor_ratios", [0.5, 1.0, 2.0, 3.0]),
        anchor_scales_per_octave=getattr(args, "anchor_scales_per_octave", None)
        or ckpt_args.get("anchor_scales_per_octave", 1),
        bbox_loss_type=getattr(args, "bbox_loss_type", None) or ckpt_args.get("bbox_loss_type", "l1"),
        score_thresh=args.score_thresh if args.score_thresh >= 0 else ckpt_args.get("score_thresh", 0.05),
        nms_thresh=args.nms_thresh if args.nms_thresh >= 0 else ckpt_args.get("nms_thresh", 0.5),
        detections_per_img=args.detections_per_img or ckpt_args.get("detections_per_img", 100),
        fg_iou_thresh=getattr(args, "fg_iou_thresh", None) or ckpt_args.get("fg_iou_thresh", 0.5),
        bg_iou_thresh=getattr(args, "bg_iou_thresh", None) or ckpt_args.get("bg_iou_thresh", 0.4),
        topk_candidates=getattr(args, "topk_candidates", None) or ckpt_args.get("topk_candidates", 1000),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def write_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def should_use_tqdm(args) -> bool:
    if args.progress == "on":
        return True
    if args.progress == "off":
        return False
    return sys.stderr.isatty()


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(dim=-1) * logits.log_softmax(dim=-1)).sum(dim=-1)


def bernoulli_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = logits.sigmoid().clamp(1e-6, 1.0 - 1e-6)
    return -(probs * probs.log() + (1.0 - probs) * (1.0 - probs).log()).mean(dim=-1)


def detection_entropy(logits: torch.Tensor, prob_model: str) -> torch.Tensor:
    if prob_model == "categorical":
        return softmax_entropy(logits)
    if prob_model == "bernoulli":
        return bernoulli_entropy(logits)
    raise ValueError(f"Unknown detection probability model: {prob_model}")


def detection_probabilities(logits: torch.Tensor, prob_model: str) -> torch.Tensor:
    if prob_model == "categorical":
        return logits.softmax(dim=-1)
    if prob_model == "bernoulli":
        return logits.sigmoid()
    raise ValueError(f"Unknown detection probability model: {prob_model}")


def detection_soft_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    prob_model: str,
    *,
    detach_target: bool = True,
) -> torch.Tensor:
    if prob_model == "categorical":
        teacher_probs = teacher_logits.softmax(dim=-1)
        if detach_target:
            teacher_probs = teacher_probs.detach()
        return F.kl_div(student_logits.log_softmax(dim=-1), teacher_probs, reduction="batchmean")
    if prob_model == "bernoulli":
        teacher_probs = teacher_logits.sigmoid()
        if detach_target:
            teacher_probs = teacher_probs.detach()
        bce = F.binary_cross_entropy_with_logits(student_logits, teacher_probs, reduction="none")
        teacher_probs = teacher_probs.clamp(1e-6, 1.0 - 1e-6)
        teacher_entropy = -(
            teacher_probs * teacher_probs.log() + (1.0 - teacher_probs) * (1.0 - teacher_probs).log()
        )
        return (bce - teacher_entropy).mean()
    raise ValueError(f"Unknown detection probability model: {prob_model}")


def set_batchnorm_eval(model: nn.Module):
    for module in model.modules():
        if isinstance(module, BN_TYPES):
            module.eval()


def enable_independent_sample_drop(model: nn.Module) -> int:
    enabled = 0
    for module in model.modules():
        if hasattr(module, "independent_sample_drop"):
            module.independent_sample_drop = True
            enabled += 1
    if enabled == 0:
        raise RuntimeError(
            "No DINOv3 blocks support independent sample drop. "
            "Use the local DINOv3 implementation with independent_sample_drop support."
        )
    return enabled


def disable_rope_train_augment(model: nn.Module) -> int:
    disabled = 0
    for module in model.modules():
        has_rope_aug = False
        for attr in ("shift_coords", "jitter_coords", "rescale_coords"):
            if hasattr(module, attr) and getattr(module, attr) is not None:
                setattr(module, attr, None)
                has_rope_aug = True
        if has_rope_aug:
            disabled += 1
    return disabled


def collect_norm_affine_params(model: nn.Module, method: str):
    model.requires_grad_(False)
    params = []
    names = []
    for module_name, module in model.named_modules():
        if method in ("sar", "sar_fallback"):
            if "blocks.9" in module_name or "blocks.10" in module_name or "blocks.11" in module_name:
                continue
            if "norm." in module_name or module_name == "norm":
                continue
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in ("weight", "bias"):
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError(f"No normalization affine parameters found for {method}")
    return params, names


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        if rho < 0.0:
            raise ValueError(f"Invalid rho: {rho}")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for param in group["params"]:
                if param.grad is None:
                    continue
                self.state[param]["old_p"] = param.data.clone()
                perturb = (torch.pow(param, 2) if group["adaptive"] else 1.0) * param.grad * scale.to(param)
                param.add_(perturb)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for param in group["params"]:
                if param in self.state and "old_p" in self.state[param]:
                    param.data = self.state[param].pop("old_p")
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def restore_step(self, zero_grad=False):
        for group in self.param_groups:
            for param in group["params"]:
                if param in self.state and "old_p" in self.state[param]:
                    param.data = self.state[param].pop("old_p")
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            ((torch.abs(param) if group["adaptive"] else 1.0) * param.grad).norm(p=2).to(shared_device)
            for group in self.param_groups
            for param in group["params"]
            if param.grad is not None
        ]
        if not norms:
            return torch.zeros((), device=shared_device)
        return torch.norm(torch.stack(norms), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def _flat_cls_logits(head_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    logits = head_outputs["cls_logits"]
    return logits.reshape(-1, logits.shape[-1])


def _flat_bbox_regression(head_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    boxes = head_outputs["bbox_regression"]
    return boxes.reshape(-1, boxes.shape[-1])


def select_detection_logits(
    head_outputs: Dict[str, torch.Tensor],
    score_thresh: float,
    max_anchors: int,
    selection: str = "score_topk",
    topk_candidates: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    flat_logits = _flat_cls_logits(head_outputs)
    scores = flat_logits.sigmoid().amax(dim=-1)

    if selection == "native_candidates":
        level_sizes = head_outputs.get("_num_anchors_per_level")
        if level_sizes:
            keep_per_level = []
            num_classes = flat_logits.shape[-1]
            offset = 0
            per_level_topk = topk_candidates if topk_candidates > 0 else max_anchors
            for level_size in level_sizes:
                level_logits = flat_logits[offset : offset + level_size]
                level_scores = level_logits.sigmoid().flatten()
                class_keep = torch.where(level_scores > score_thresh)[0]
                if class_keep.numel() > 0:
                    num_topk = class_keep.numel()
                    if per_level_topk > 0:
                        num_topk = min(num_topk, per_level_topk)
                    _, order = level_scores[class_keep].topk(num_topk)
                    topk_idxs = class_keep[order]
                    anchor_idxs = torch.div(topk_idxs, num_classes, rounding_mode="floor").unique()
                    keep_per_level.append(anchor_idxs + offset)
                offset += level_size
            if keep_per_level:
                keep = torch.cat(keep_per_level)
            else:
                keep = torch.where(scores >= score_thresh)[0]
        else:
            keep = torch.where(scores >= score_thresh)[0]
    elif selection == "score_topk":
        keep = torch.where(scores >= score_thresh)[0]
    else:
        raise ValueError(f"Unknown detection anchor selection: {selection}")

    if keep.numel() == 0:
        return flat_logits.new_zeros((0, flat_logits.shape[-1])), keep
    if max_anchors > 0 and keep.numel() > max_anchors:
        _, order = scores[keep].topk(max_anchors)
        keep = keep[order]
    return flat_logits[keep], keep


def update_ema(ema: Optional[float], new_value: float):
    if ema is None:
        return new_value
    return 0.9 * ema + 0.1 * new_value


def update_model_probs(current_model_probs: Optional[torch.Tensor], new_probs: torch.Tensor):
    if new_probs.numel() == 0:
        return current_model_probs
    with torch.no_grad():
        new_mean = new_probs.mean(dim=0)
        if current_model_probs is None:
            return new_mean
        return 0.9 * current_model_probs + 0.1 * new_mean


class DetectionTTAAdapter:
    def __init__(self, model: nn.Module, args):
        self.model = model
        self.args = args
        self.method = args.method
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = None
        self.current_model_probs = None
        self.sar_ema = None
        self.params = []
        self.param_names = []
        self.fishers: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
        self.fisher_metadata: Optional[Dict[str, Any]] = None
        args.resolved_adapt_optimizer = "none"
        args.independent_drop_modules = 0
        args.disabled_rope_augment_modules = 0

        if self.method == "no_adapt":
            self.model.eval()
            self.optimizer = None
            return

        if self.method in ("soft_kl", "hard_ce", "consistency"):
            self.model.train()
            if self.args.consistency_independent_drop_path:
                enabled = enable_independent_sample_drop(self.model)
                args.independent_drop_modules = enabled
                print(f"Enabled independent sample drop in {enabled} DINOv3 blocks")
            if self.args.disable_rope_train_augment:
                disabled = disable_rope_train_augment(self.model)
                args.disabled_rope_augment_modules = disabled
                print(f"Disabled train-time RoPE coordinate augmentation in {disabled} modules")
            set_batchnorm_eval(self.model)
            params, names = collect_norm_affine_params(self.model, method="consistency")
        else:
            self.model.eval()
            params, names = collect_norm_affine_params(self.model, method=self.method)

        if self.method == "spa" and self.args.detection_prob_model != "bernoulli":
            raise ValueError("SPA detection requires RetinaNet-native Bernoulli/sigmoid probabilities")

        self.params = params
        self.param_names = names

        if self.method in ("sar", "sar_fallback"):
            if args.adapt_optimizer not in ("auto", "sgd"):
                raise ValueError("SAR requires its SGD-based SAM optimizer")
            args.resolved_adapt_optimizer = "sam_sgd"
            self.optimizer = SAM(
                params,
                torch.optim.SGD,
                lr=args.lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                rho=args.sar_rho,
                adaptive=args.sar_adaptive,
            )
        elif args.adapt_optimizer == "sgd" or (
            args.adapt_optimizer == "auto"
            and self.method in ("tent", "eata", "eata_fisher", "eata_fisher_fallback", "spa")
        ):
            args.resolved_adapt_optimizer = "sgd"
            self.optimizer = torch.optim.SGD(
                params,
                lr=args.lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
            )
        else:
            args.resolved_adapt_optimizer = "adam"
            self.optimizer = torch.optim.Adam(
                params, lr=args.lr, betas=(args.beta, 0.999), weight_decay=args.weight_decay
            )
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        if self.method in ("eata_fisher", "eata_fisher_fallback"):
            if not args.eata_fisher_path:
                raise RuntimeError(f"--eata-fisher-path is required for {self.method}")
            self.fishers, self.fisher_metadata = load_eata_fisher(
                Path(args.eata_fisher_path),
                self.model,
                self.param_names,
                expected_source_checkpoint=Path(args.checkpoint),
            )
        print(f"TTA method={self.method} | trainable norm params={sum(p.numel() for p in params):,}")
        print("First trainable params:", names[:8])

    @torch.no_grad()
    def _snapshot_params(self):
        return [param.detach().clone() for param in self.params]

    @torch.no_grad()
    def _grad_norm(self) -> float:
        grads = [param.grad.detach().norm(2) for param in self.params if param.grad is not None]
        if not grads:
            return 0.0
        return float(torch.stack(grads).norm(2).item())

    @torch.no_grad()
    def _update_norm(self, before) -> float:
        deltas = [(param.detach() - old).norm(2) for param, old in zip(self.params, before)]
        if not deltas:
            return 0.0
        return float(torch.stack(deltas).norm(2).item())

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        if self.optimizer is not None and self.optimizer_state is not None:
            self.optimizer.load_state_dict(self.optimizer_state)
        self.current_model_probs = None
        self.sar_ema = None

    def predict(self, images: List[torch.Tensor]):
        if self.method == "no_adapt":
            with torch.no_grad():
                return self.model(images), {}
        if self.method == "tent":
            return self._tent_step(images)
        if self.method == "eata":
            return self._eata_step(images)
        if self.method == "eata_fisher":
            return self._eata_fisher_step(images)
        if self.method == "eata_fisher_fallback":
            return self._eata_fisher_fallback_step(images)
        if self.method == "sar":
            return self._sar_step(images)
        if self.method == "sar_fallback":
            return self._sar_fallback_step(images)
        if self.method in ("soft_kl", "hard_ce", "consistency"):
            return self._consistency_step(images)
        if self.method == "spa":
            return self._spa_step(images)
        raise ValueError(f"Unknown method: {self.method}")

    @torch.enable_grad()
    def _tent_step(self, images: List[torch.Tensor]):
        self.optimizer.zero_grad()
        detections, head_outputs = detection_forward_with_logits(self.model, images)
        logits, _ = select_detection_logits(
            head_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if logits.numel() == 0:
            return detections, {"selected": 0, "loss": float("nan")}
        entropies = detection_entropy(logits, self.args.detection_prob_model)
        loss = entropies.mean()
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad()
        selected = int(logits.shape[0])
        return detections, {
            "selected": selected,
            "reliable": selected,
            "used": selected,
            "loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }

    @torch.enable_grad()
    def _eata_step(self, images: List[torch.Tensor]):
        self.optimizer.zero_grad()
        detections, head_outputs = detection_forward_with_logits(self.model, images)
        logits, _ = select_detection_logits(
            head_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if logits.numel() == 0:
            return detections, {"selected": 0, "reliable": 0, "used": 0, "loss": float("nan")}

        entropies = detection_entropy(logits, self.args.detection_prob_model)
        reliable = entropies < self.args.eata_margin
        filtered_logits = logits[reliable]
        filtered_entropies = entropies[reliable]
        if filtered_logits.numel() == 0:
            return detections, {
                "selected": int(logits.shape[0]),
                "reliable": 0,
                "used": 0,
                "loss": float("nan"),
            }

        if self.current_model_probs is not None:
            probs = detection_probabilities(filtered_logits, self.args.detection_prob_model)
            similarities = F.cosine_similarity(self.current_model_probs.unsqueeze(0), probs, dim=1)
            non_redundant = torch.abs(similarities) < self.args.eata_d_margin
            filtered_logits = filtered_logits[non_redundant]
            filtered_entropies = filtered_entropies[non_redundant]

        probs_for_update = (
            detection_probabilities(filtered_logits, self.args.detection_prob_model)
            if filtered_logits.numel()
            else logits.new_zeros((0, logits.shape[-1]))
        )
        self.current_model_probs = update_model_probs(self.current_model_probs, probs_for_update.detach())
        if filtered_entropies.numel() == 0:
            return detections, {
                "selected": int(logits.shape[0]),
                "reliable": int(reliable.sum().item()),
                "used": 0,
                "loss": float("nan"),
            }

        coeff = 1.0 / torch.exp(filtered_entropies.detach() - self.args.eata_margin)
        loss = (filtered_entropies * coeff).mean()
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad()
        return detections, {
            "selected": int(logits.shape[0]),
            "reliable": int(reliable.sum().item()),
            "used": int(filtered_entropies.numel()),
            "loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }

    @torch.enable_grad()
    def _eata_fisher_fallback_step(self, images: List[torch.Tensor]):
        assert self.fishers is not None
        self.optimizer.zero_grad()
        detections, head_outputs = detection_forward_with_logits(self.model, images)
        logits, _ = select_detection_logits(
            head_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if logits.numel() == 0:
            return detections, {
                "selected": 0,
                "reliable": 0,
                "used": 0,
                "eata_fallback_batches": 0,
                "eata_fallback_samples": 0,
                "loss": float("nan"),
            }

        entropies = detection_entropy(logits, self.args.detection_prob_model)
        reliable = entropies < self.args.eata_margin
        filtered_entropies = entropies[reliable]
        filtered_probs = detection_probabilities(logits[reliable], self.args.detection_prob_model)
        if self.current_model_probs is not None and filtered_probs.numel() > 0:
            similarities = F.cosine_similarity(self.current_model_probs.unsqueeze(0), filtered_probs, dim=1)
            non_redundant = torch.abs(similarities) < self.args.eata_d_margin
            filtered_entropies = filtered_entropies[non_redundant]
            filtered_probs = filtered_probs[non_redundant]

        fallback = filtered_entropies.numel() == 0
        if fallback:
            filtered_entropies = entropies
            filtered_probs = detection_probabilities(logits, self.args.detection_prob_model)
        self.current_model_probs = update_model_probs(self.current_model_probs, filtered_probs.detach())

        coeff = 1.0 / torch.exp(filtered_entropies.detach() - self.args.eata_margin)
        entropy_term = (filtered_entropies * coeff).mean()
        ewc_term = ewc_loss(self.model, self.fishers, self.args.fisher_alpha)
        loss = entropy_term + ewc_term
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad()
        return detections, {
            "selected": int(logits.shape[0]),
            "reliable": int(reliable.sum().item()),
            "used": int(filtered_entropies.numel()),
            "eata_fallback_batches": int(fallback),
            "eata_fallback_samples": int(logits.shape[0]) if fallback else 0,
            "entropy_loss": float(entropy_term.detach().item()),
            "ewc_loss": float(ewc_term.detach().item()),
            "loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }

    @torch.enable_grad()
    def _eata_fisher_step(self, images: List[torch.Tensor]):
        """Canonical Fisher-EATA: an empty filtered set is a no-update step."""
        assert self.fishers is not None
        self.optimizer.zero_grad()
        detections, head_outputs = detection_forward_with_logits(self.model, images)
        logits, _ = select_detection_logits(
            head_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if logits.numel() == 0:
            return detections, {
                "selected": 0,
                "reliable": 0,
                "used": 0,
                "loss": float("nan"),
            }

        entropies = detection_entropy(logits, self.args.detection_prob_model)
        reliable = entropies < self.args.eata_margin
        filtered_entropies = entropies[reliable]
        filtered_probs = detection_probabilities(logits[reliable], self.args.detection_prob_model)
        if self.current_model_probs is not None and filtered_probs.numel() > 0:
            similarities = F.cosine_similarity(self.current_model_probs.unsqueeze(0), filtered_probs, dim=1)
            non_redundant = torch.abs(similarities) < self.args.eata_d_margin
            filtered_entropies = filtered_entropies[non_redundant]
            filtered_probs = filtered_probs[non_redundant]

        if filtered_entropies.numel() == 0:
            return detections, {
                "selected": int(logits.shape[0]),
                "reliable": int(reliable.sum().item()),
                "used": 0,
                "loss": float("nan"),
            }

        self.current_model_probs = update_model_probs(self.current_model_probs, filtered_probs.detach())
        coeff = 1.0 / torch.exp(filtered_entropies.detach() - self.args.eata_margin)
        entropy_term = (filtered_entropies * coeff).mean()
        ewc_term = ewc_loss(self.model, self.fishers, self.args.fisher_alpha)
        loss = entropy_term + ewc_term
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad()
        return detections, {
            "selected": int(logits.shape[0]),
            "reliable": int(reliable.sum().item()),
            "used": int(filtered_entropies.numel()),
            "entropy_loss": float(entropy_term.detach().item()),
            "ewc_loss": float(ewc_term.detach().item()),
            "loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }

    @torch.enable_grad()
    def _sar_step(self, images: List[torch.Tensor]):
        self.optimizer.zero_grad()
        detections, head_outputs = detection_forward_with_logits(self.model, images)
        logits, selected_indices = select_detection_logits(
            head_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if logits.numel() == 0:
            return detections, {"selected": 0, "used": 0, "loss": float("nan")}
        entropies = detection_entropy(logits, self.args.detection_prob_model)
        reliable = entropies < self.args.sar_margin
        if reliable.sum() == 0:
            return detections, {
                "selected": int(logits.shape[0]),
                "reliable": 0,
                "used": 0,
                "sar_first_steps": 0,
                "sar_second_steps": 0,
                "sar_restores": 0,
                "loss": float("nan"),
            }

        first_indices = selected_indices[reliable]
        before = self._snapshot_params()
        loss = entropies[reliable].mean()
        loss.backward()
        self.optimizer.first_step(zero_grad=True)

        _, head_outputs_second = detection_forward_with_logits(self.model, images)
        flat_logits_second = _flat_cls_logits(head_outputs_second)
        logits_second = flat_logits_second[first_indices]
        entropies_second = detection_entropy(logits_second, self.args.detection_prob_model)
        reliable_second = entropies_second < self.args.sar_margin
        if reliable_second.sum() == 0:
            self.optimizer.restore_step(zero_grad=True)
            return detections, {
                "selected": int(logits.shape[0]),
                "reliable": int(reliable.sum().item()),
                "used": 0,
                "sar_first_steps": 1,
                "sar_second_steps": 0,
                "sar_restores": 1,
                "loss": float("nan"),
            }

        loss_second = entropies_second[reliable_second].mean()
        if not torch.isfinite(loss_second):
            self.optimizer.restore_step(zero_grad=True)
            return detections, {"selected": int(logits.shape[0]), "used": 0, "loss": float("nan")}
        self.sar_ema = update_ema(self.sar_ema, float(loss_second.detach().item()))
        loss_second.backward()
        grad_norm = self._grad_norm()
        self.optimizer.second_step(zero_grad=True)
        update_norm = self._update_norm(before)
        reset = 0
        if self.sar_ema is not None and self.sar_ema < self.args.sar_reset_constant:
            self.reset()
            reset = 1
        return detections, {
            "selected": int(logits.shape[0]),
            "reliable": int(reliable.sum().item()),
            "used": int(reliable_second.sum().item()),
            "loss": float(loss_second.detach().item()),
            "ema": float(self.sar_ema) if self.sar_ema is not None else float("nan"),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
            "sar_first_steps": 1,
            "sar_second_steps": 1,
            "sar_restores": 1,
            "sar_resets": reset,
        }

    @torch.enable_grad()
    def _sar_fallback_step(self, images: List[torch.Tensor]):
        self.optimizer.zero_grad()
        detections, head_outputs = detection_forward_with_logits(self.model, images)
        logits, selected_indices = select_detection_logits(
            head_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if logits.numel() == 0:
            return detections, {
                "selected": 0,
                "reliable": 0,
                "used": 0,
                "sar_first_fallbacks": 0,
                "sar_second_fallbacks": 0,
                "sar_first_steps": 0,
                "sar_second_steps": 0,
                "sar_restores": 0,
                "loss": float("nan"),
            }

        entropies = detection_entropy(logits, self.args.detection_prob_model)
        reliable = entropies < self.args.sar_margin
        first_mask = reliable
        first_fallback = not bool(first_mask.any())
        if first_fallback:
            first_mask = torch.ones_like(reliable, dtype=torch.bool)
        first_indices = selected_indices[first_mask]
        before = self._snapshot_params()
        entropies[first_mask].mean().backward()
        self.optimizer.first_step(zero_grad=True)

        _, second_outputs = detection_forward_with_logits(self.model, images)
        second_logits = _flat_cls_logits(second_outputs)[first_indices]
        second_entropies = detection_entropy(second_logits, self.args.detection_prob_model)
        second_reliable = second_entropies < self.args.sar_margin
        second_fallback = not bool(second_reliable.any())
        if second_fallback:
            second_reliable = torch.ones_like(second_reliable, dtype=torch.bool)
        second_loss = second_entropies[second_reliable].mean()
        if not torch.isfinite(second_loss):
            self.optimizer.restore_step(zero_grad=True)
            raise RuntimeError("Non-finite SAR fallback second-step loss")
        self.sar_ema = update_ema(self.sar_ema, float(second_loss.detach().item()))
        second_loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.second_step(zero_grad=True)
        update_norm = self._update_norm(before)
        if any("old_p" in self.optimizer.state[param] for param in self.params):
            raise RuntimeError("SAR fallback failed to restore perturbed parameters")
        reset = 0
        ema_value = float(self.sar_ema) if self.sar_ema is not None else float("nan")
        if self.sar_ema is not None and self.sar_ema < self.args.sar_reset_constant:
            self.reset()
            reset = 1
        return detections, {
            "selected": int(logits.shape[0]),
            "reliable": int(reliable.sum().item()),
            "used": int(second_reliable.sum().item()),
            "sar_first_fallbacks": int(first_fallback),
            "sar_second_fallbacks": int(second_fallback),
            "sar_first_steps": 1,
            "sar_second_steps": 1,
            "sar_restores": 1,
            "sar_resets": reset,
            "loss": float(second_loss.detach().item()),
            "ema": ema_value,
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }

    @torch.enable_grad()
    # Equations (4) and (5). The full path selects matching class-logit rows.
    # Reuse their indices on the probe and skip the update for an empty set.
    def _consistency_step(self, images: List[torch.Tensor]):
        self.optimizer.zero_grad()
        was_training = self.model.training
        self.model.eval()
        stopgrad_anchor = not self.args.consistency_anchor_requires_grad
        if self.args.consistency_anchor_mode == "full":
            if stopgrad_anchor:
                with torch.no_grad():
                    prediction_detections, anchor_outputs = detection_forward_with_logits(
                        self.model, images
                    )
            else:
                prediction_detections, anchor_outputs = detection_forward_with_logits(self.model, images)
        elif self.args.consistency_anchor_mode == "stochastic":
            with torch.no_grad():
                prediction_detections, _ = detection_forward_with_logits(self.model, images)
            self.model.train()
            self.model.transform.eval()
            set_batchnorm_eval(self.model)
            if stopgrad_anchor:
                with torch.no_grad():
                    _, anchor_outputs = detection_forward_with_logits(self.model, images)
            else:
                _, anchor_outputs = detection_forward_with_logits(self.model, images)
        else:
            raise ValueError(f"Unknown consistency anchor mode: {self.args.consistency_anchor_mode}")
        anchor_logits, selected_indices = select_detection_logits(
            anchor_outputs,
            self.args.tta_score_thresh,
            self.args.max_tta_anchors,
            self.args.detection_anchor_selection,
            self.args.topk_candidates,
        )
        if anchor_logits.numel() == 0:
            self.model.train(was_training)
            return prediction_detections, {"selected": 0, "loss": float("nan")}

        self.model.train()
        # Keep stochastic depth/drop-path active, but make the detection transform
        # deterministic.  Otherwise torchvision's training transform randomly
        # chooses a different min_size for the student forward, changing the
        # number of anchors and invalidating teacher-selected indices.
        self.model.transform.eval()
        set_batchnorm_eval(self.model)
        _, student_outputs = detection_forward_with_logits(self.model, images)
        student_logits = _flat_cls_logits(student_outputs)[selected_indices]
        if self.method == "hard_ce":
            if self.args.detection_prob_model == "categorical":
                labels = anchor_logits.detach().argmax(dim=-1)
                loss = F.cross_entropy(student_logits, labels)
            else:
                teacher_targets = (
                    anchor_logits.detach().sigmoid() >= self.args.consistency_hard_thresh
                ).float()
                loss = F.binary_cross_entropy_with_logits(student_logits, teacher_targets, reduction="mean")
        else:
            loss = detection_soft_kl_loss(
                student_logits,
                anchor_logits,
                self.args.detection_prob_model,
                detach_target=stopgrad_anchor,
            )
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad()
        self.model.train(was_training)
        prediction_detections = [
            {key: value.detach() for key, value in detection.items()} for detection in prediction_detections
        ]
        return prediction_detections, {
            "selected": int(anchor_logits.shape[0]),
            "loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }

    def _spa_weak_views(self, images: List[torch.Tensor]) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
        mean = images[0].new_tensor(self.model.transform.image_mean).view(-1, 1, 1)
        std = images[0].new_tensor(self.model.transform.image_std).view(-1, 1, 1)
        low_images = []
        high_images = []
        for image in images:
            normalized = ((image - mean) / std).unsqueeze(0)
            low = low_frequency_mask_view(
                normalized,
                alpha=self.args.spa_alpha,
                mask_ratio=self.args.spa_mask_ratio,
            )[0]
            high = gaussian_noise_view(normalized, gamma=self.args.spa_gamma)[0]
            # The torchvision transform will apply the source normalization
            # again, so map both weak views back to its input space first.
            low_images.append(low * std + mean)
            high_images.append(high * std + mean)
        return low_images, high_images

    @torch.enable_grad()
    def _spa_step(self, images: List[torch.Tensor]):
        assert self.optimizer is not None
        self.model.eval()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_detections, teacher_outputs = detection_forward_with_logits(self.model, images)
        teacher_logits = _flat_cls_logits(teacher_outputs)
        teacher_boxes = _flat_bbox_regression(teacher_outputs)
        strong_conf = teacher_logits.sigmoid().amax(dim=-1)
        reliable = strong_conf > self.args.spa_confidence_threshold

        losses = []
        branch_counts = []
        for weak_images in self._spa_weak_views(images):
            _, weak_outputs = detection_forward_with_logits(self.model, weak_images)
            weak_logits = _flat_cls_logits(weak_outputs)
            weak_boxes = _flat_bbox_regression(weak_outputs)
            if weak_logits.shape != teacher_logits.shape or weak_boxes.shape != teacher_boxes.shape:
                raise RuntimeError(
                    "SPA detection weak/strong anchor mismatch: "
                    f"cls={weak_logits.shape}/{teacher_logits.shape}, "
                    f"box={weak_boxes.shape}/{teacher_boxes.shape}"
                )
            weak_conf = weak_logits.detach().sigmoid().amax(dim=-1)
            selected = reliable & (strong_conf > weak_conf)
            selected_count = int(selected.sum().item())
            branch_counts.append(selected_count)
            if selected_count:
                cls_loss = bernoulli_kl_per_entry(weak_logits, teacher_logits).mean(dim=-1)[selected].mean()
                box_loss = F.l1_loss(weak_boxes[selected], teacher_boxes.detach()[selected])
                losses.append(cls_loss + self.args.spa_regression_weight * box_loss)

        if not losses:
            self.optimizer.zero_grad(set_to_none=True)
            return teacher_detections, {
                "selected": int(reliable.sum().item()),
                "reliable": int(reliable.sum().item()),
                "used": 0,
                "spa_low_selected": branch_counts[0],
                "spa_high_selected": branch_counts[1],
                "spa_empty_events": 1,
                "loss": float("nan"),
                "updated": 0,
            }

        loss = torch.stack(losses).sum()
        before = self._snapshot_params()
        loss.backward()
        grad_norm = self._grad_norm()
        self.optimizer.step()
        update_norm = self._update_norm(before)
        self.optimizer.zero_grad(set_to_none=True)
        return teacher_detections, {
            "selected": int(reliable.sum().item()),
            "reliable": int(reliable.sum().item()),
            "used": sum(branch_counts),
            "spa_low_selected": branch_counts[0],
            "spa_high_selected": branch_counts[1],
            "spa_empty_events": 0,
            "loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "updated": 1,
        }


def discover_cococ_conditions(root: str, severity: int, split: str) -> List[str]:
    root_path = os.path.abspath(root)
    if not os.path.isdir(root_path):
        return []
    conditions = []
    for name in sorted(os.listdir(root_path)):
        image_dir = os.path.join(root_path, name, str(severity), split)
        if os.path.isdir(image_dir):
            conditions.append(name)
    return conditions


def discover_cocoo_conditions(root: str, split: str) -> List[str]:
    root_path = os.path.abspath(root)
    if not os.path.isdir(root_path):
        return []
    conditions = []
    for name in sorted(os.listdir(root_path)):
        domain_root = os.path.join(root_path, name)
        image_dir = os.path.join(domain_root, split)
        ann_file = os.path.join(domain_root, "annotations", f"instances_{split}.json")
        if os.path.isdir(image_dir) and os.path.isfile(ann_file):
            conditions.append(name)
    return conditions


def resolve_conditions(args) -> List[str]:
    spec = (args.conditions or "all").strip()
    if spec in ("clean", "source"):
        return [spec]
    if args.dataset == "coco":
        available = discover_cococ_conditions(args.cococ_root, args.severity, args.split)
        label = "COCO-C"
    elif args.dataset == "coco-o":
        available = discover_cocoo_conditions(args.cocoo_root, args.split)
        label = "COCO-O"
    elif args.dataset == "pascal":
        available = discover_cococ_conditions(args.pascalc_root, args.severity, "JPEGImages")
        label = "Pascal-C"
    else:
        available = discover_kittic_conditions(args.kittic_root)
        label = "KITTI-C"
    if spec in ("all", "common"):
        return available
    requested = [item.strip() for item in spec.split(",") if item.strip()]
    valid = set(available) | {"clean", "source"}
    unknown = [item for item in requested if item not in valid]
    if unknown:
        raise ValueError(f"Unknown {label} condition(s): {unknown}. Available: {available}")
    return requested


def make_loader(args, condition: str):
    if args.dataset in ("coco", "coco-o"):
        if condition in ("clean", "source"):
            root = args.coco_root
            ann_file = os.path.join(root, "annotations", f"instances_{args.split}.json")
        elif args.dataset == "coco-o":
            root = os.path.join(args.cocoo_root, condition)
            ann_file = os.path.join(root, "annotations", f"instances_{args.split}.json")
        else:
            root = os.path.join(args.cococ_root, condition, str(args.severity))
            ann_file = os.path.join(args.coco_root, "annotations", f"instances_{args.split}.json")
        dataset = COCODetectionDataset(
            root=root,
            split=args.split,
            ann_file=ann_file,
            random_flip_prob=0.0,
            max_samples=args.max_samples,
        )
    elif args.dataset == "pascal":
        if condition in ("clean", "source"):
            image_root = None
        else:
            image_root = os.path.join(args.pascalc_root, condition, str(args.severity), "JPEGImages")
        dataset = PascalVOCDetectionDataset(
            root=args.pascal_root,
            image_root=image_root,
            year=args.pascal_year,
            split=args.split,
            max_samples=args.max_samples,
            label_to_category_id=coco_label_to_voc_category_id(COCO_CLASSES),
        )
    else:
        if condition in ("clean", "source"):
            root = args.kitti_root
        else:
            root = os.path.join(args.kittic_root, condition)
        dataset = KITTIDetectionDataset(
            root=root,
            split=args.split,
            classes=KITTI_CLASSES,
            random_flip_prob=0.0,
            max_samples=args.max_samples,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=detection_collate_fn,
    )
    return dataset, loader


def evaluate_condition(model, adapter: DetectionTTAAdapter, loader, device, args):
    if args.dataset in ("coco", "coco-o", "pascal"):
        evaluator = COCOEvaluator(loader.dataset.coco, loader.dataset.label_to_category_id)
        kitti_evaluator = None
    else:
        evaluator = DetectionMAP(KITTI_CLASSES)
        kitti_evaluator = None if args.disable_kitti_r40_eval else KITTIDetectionR40(KITTI_CLASSES)
    selected_values = []
    reliable_values = []
    used_values = []
    loss_values = []
    grad_norm_values = []
    update_norm_values = []
    updated_values = []
    entropy_loss_values = []
    ewc_loss_values = []
    counter_keys = (
        "eata_fallback_batches",
        "eata_fallback_samples",
        "sar_first_fallbacks",
        "sar_second_fallbacks",
        "sar_first_steps",
        "sar_second_steps",
        "sar_restores",
        "sar_resets",
        "spa_low_selected",
        "spa_high_selected",
        "spa_empty_events",
    )
    counter_totals = {key: 0 for key in counter_keys}
    use_progress = should_use_tqdm(args)
    iterator = tqdm(loader, desc=f"Eval {args.method}", leave=False, disable=not use_progress)
    for batch_idx, (images, targets) in enumerate(iterator, start=1):
        if args.max_batches > 0 and batch_idx > args.max_batches:
            break
        images = [image.to(device, non_blocking=True) for image in images]
        outputs, stats = adapter.predict(images)
        evaluator.update(outputs, targets)
        if kitti_evaluator is not None:
            kitti_evaluator.update(outputs, targets)
        if "selected" in stats:
            selected_values.append(stats["selected"])
        if "reliable" in stats:
            reliable_values.append(stats["reliable"])
        if "used" in stats:
            used_values.append(stats["used"])
        if "loss" in stats and not math.isnan(stats["loss"]):
            loss_values.append(stats["loss"])
        if "grad_norm" in stats:
            grad_norm_values.append(stats["grad_norm"])
        if "update_norm" in stats:
            update_norm_values.append(stats["update_norm"])
        if "updated" in stats:
            updated_values.append(stats["updated"])
        if "entropy_loss" in stats:
            entropy_loss_values.append(stats["entropy_loss"])
        if "ewc_loss" in stats:
            ewc_loss_values.append(stats["ewc_loss"])
        for key in counter_keys:
            counter_totals[key] += int(stats.get(key, 0))
        if not use_progress and args.log_every > 0 and batch_idx % args.log_every == 0:
            print(f"{args.method} eval step {batch_idx}/{len(loader)}", flush=True)
    metrics = evaluator.compute()
    if kitti_evaluator is not None:
        metrics.update(kitti_evaluator.compute())
    metrics["tta_stats"] = {
        "mean_selected": float(np.mean(selected_values)) if selected_values else 0.0,
        "mean_reliable": float(np.mean(reliable_values)) if reliable_values else 0.0,
        "mean_used": float(np.mean(used_values)) if used_values else 0.0,
        "mean_loss": float(np.mean(loss_values)) if loss_values else float("nan"),
        "mean_grad_norm": float(np.mean(grad_norm_values)) if grad_norm_values else 0.0,
        "mean_update_norm": float(np.mean(update_norm_values)) if update_norm_values else 0.0,
        "num_updates": int(sum(updated_values)),
        "mean_entropy_loss": float(np.mean(entropy_loss_values)) if entropy_loss_values else None,
        "mean_ewc_loss": float(np.mean(ewc_loss_values)) if ewc_loss_values else None,
        **counter_totals,
    }
    if adapter.fisher_metadata is not None:
        metadata_keys = (
            "artifact_path",
            "objective",
            "source_checkpoint",
            "source_checkpoint_sha256",
            "fisher_size",
            "seed",
            "fisher_mean",
            "fisher_max",
            "fisher_positive_fraction",
            "max_reference_delta",
        )
        metrics["tta_stats"]["fisher_metadata"] = {
            key: adapter.fisher_metadata.get(key) for key in metadata_keys
        }
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="KITTI-C/COCO-C/COCO-O test-time adaptation for DINOv3 RetinaNet."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="kitti", choices=["kitti", "coco", "coco-o", "pascal"])
    parser.add_argument("--kitti-root", default="data/KITTI")
    parser.add_argument("--kittic-root", default="data/kitti-c")
    parser.add_argument("--coco-root", default="data/COCO2017")
    parser.add_argument("--cococ-root", default="data/COCO-C")
    parser.add_argument("--cocoo-root", default="data/COCO-O/ood_coco")
    parser.add_argument("--pascal-root", default="data/pascal_voc/VOCdevkit")
    parser.add_argument("--pascalc-root", default="data/pascal_voc/Pascal-C")
    parser.add_argument("--pascal-year", default="2007")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", default="outputs/detection_tta")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--method",
        default="no_adapt",
        choices=[
            "no_adapt",
            "tent",
            "eata",
            "eata_fisher",
            "eata_fisher_fallback",
            "sar",
            "sar_fallback",
            "soft_kl",
            "hard_ce",
            "consistency",
            "spa",
        ],
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--spa-alpha", type=float, default=0.2)
    parser.add_argument("--spa-mask-ratio", type=float, default=0.2)
    parser.add_argument("--spa-gamma", type=float, default=0.1)
    parser.add_argument("--spa-confidence-threshold", type=float, default=0.4)
    parser.add_argument("--spa-regression-weight", type=float, default=0.01)
    parser.add_argument(
        "--adapt-optimizer",
        default="auto",
        choices=["auto", "adam", "sgd"],
        help="optimizer for trainable norm affine parameters; auto preserves the historical method-specific choice",
    )
    parser.add_argument("--tta-score-thresh", type=float, default=0.05)
    parser.add_argument("--max-tta-anchors", type=int, default=4096)
    parser.add_argument(
        "--detection-anchor-selection",
        default="score_topk",
        choices=["score_topk", "native_candidates"],
        help="anchor logits used for detection TTA; score_topk preserves the historical protocol",
    )
    parser.add_argument("--eata-margin", type=float, default=-1.0)
    parser.add_argument("--eata-d-margin", type=float, default=0.05)
    parser.add_argument("--eata-fisher-path", default=None)
    parser.add_argument("--fisher-alpha", type=float, default=2000.0)
    parser.add_argument("--sar-margin", type=float, default=-1.0)
    parser.add_argument("--sar-reset-constant", type=float, default=0.2)
    parser.add_argument("--sar-rho", type=float, default=0.05)
    parser.add_argument("--sar-adaptive", action="store_true")
    parser.add_argument(
        "--detection-prob-model",
        default="bernoulli",
        choices=["bernoulli", "categorical"],
        help="probability model for RetinaNet dense classification logits during TTA; Bernoulli matches sigmoid focal training",
    )
    parser.add_argument(
        "--consistency-hard-thresh",
        type=float,
        default=0.5,
        help="sigmoid threshold for hard consistency targets when using the Bernoulli detection model",
    )
    parser.add_argument(
        "--consistency-independent-drop-path",
        action="store_true",
        help="use independent Bernoulli sample drop so stochastic depth remains active at batch size one",
    )
    parser.add_argument(
        "--consistency-anchor-mode",
        choices=["full", "stochastic"],
        default="full",
        help="anchor path used by consistency loss; full preserves the main-table FATE protocol",
    )
    parser.add_argument(
        "--consistency-anchor-requires-grad",
        action="store_true",
        help="allow gradients through the anchor branch; default preserves stop-gradient",
    )
    parser.add_argument(
        "--disable-rope-train-augment",
        action="store_true",
        help="disable train-mode RoPE coordinate shift/jitter/rescale for pure stochastic-depth diagnostics",
    )
    parser.add_argument("--dinov3-repo", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--drop-path-rate", type=float, default=-1.0)
    parser.add_argument("--out-layer", default=None)
    parser.add_argument("--out-channels", type=int, default=0)
    parser.add_argument("--norm-groups", type=int, default=0)
    parser.add_argument("--feature-pyramid", dest="feature_pyramid", action="store_true", default=None)
    parser.add_argument("--no-feature-pyramid", dest="feature_pyramid", action="store_false")
    parser.add_argument("--pyramid-style", default=None, choices=["retinanet", "simple_p2p6"])
    parser.add_argument("--min-size", type=int, default=0)
    parser.add_argument("--max-size", type=int, default=0)
    parser.add_argument("--anchor-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--anchor-ratios", nargs="+", type=float, default=None)
    parser.add_argument("--anchor-scales-per-octave", type=int, default=0)
    parser.add_argument(
        "--bbox-loss-type", default=None, choices=["l1", "smooth_l1", "giou", "diou", "ciou"]
    )
    parser.add_argument("--score-thresh", type=float, default=-1.0)
    parser.add_argument("--nms-thresh", type=float, default=-1.0)
    parser.add_argument("--detections-per-img", type=int, default=0)
    parser.add_argument("--fg-iou-thresh", type=float, default=0.0)
    parser.add_argument("--bg-iou-thresh", type=float, default=0.0)
    parser.add_argument("--topk-candidates", type=int, default=0)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--reset-each-condition", action="store_true")
    parser.add_argument("--disable-kitti-r40-eval", action="store_true")
    parser.add_argument("--progress", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.dataset in ("coco", "coco-o") and args.split == "val":
        args.split = "val2017"
    num_classes_for_margin = (
        len(COCO_CLASSES) if args.dataset in ("coco", "coco-o", "pascal") else len(KITTI_CLASSES)
    )
    entropy_classes_for_margin = 2 if args.detection_prob_model == "bernoulli" else num_classes_for_margin
    if args.eata_margin < 0:
        args.eata_margin = 0.4 * math.log(entropy_classes_for_margin)
    if args.sar_margin < 0:
        args.sar_margin = 0.4 * math.log(entropy_classes_for_margin)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = load_retinanet_from_checkpoint(args, checkpoint).to(device)
    supports_independent_sample_drop = any(
        hasattr(module, "independent_sample_drop") for module in model.modules()
    )
    if (
        args.method in ("soft_kl", "hard_ce", "consistency")
        and args.batch_size == 1
        and args.drop_path_rate != 0
        and supports_independent_sample_drop
        and not args.consistency_independent_drop_path
    ):
        print(
            "WARNING: using DINOv3 fixed-count sample drop at detection batch size one, "
            "which keeps the only sample and removes the intended stochastic path. "
            "Pass --consistency-independent-drop-path for the corrected protocol.",
            flush=True,
        )

    conditions = resolve_conditions(args)
    run_name = args.run_name or f"{args.dataset}_det_{args.method}_{args.split}"
    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)
    adapter = DetectionTTAAdapter(model, args)
    write_json(os.path.join(output_dir, "args.json"), vars(args))
    if args.method == "spa":
        write_json(
            os.path.join(output_dir, "spa_protocol.json"),
            {
                "paper_section": "monocular_3d_object_detection",
                "extension": "RetinaNet 2D detection with native independent Bernoulli anchors",
                "alpha": args.spa_alpha,
                "mask_ratio": args.spa_mask_ratio,
                "gamma": args.spa_gamma,
                "confidence_threshold": args.spa_confidence_threshold,
                "classification_loss": "KL(strong Bernoulli || weak Bernoulli)",
                "box_regression_loss": f"L1 times {args.spa_regression_weight:g}",
                "optimizer": args.resolved_adapt_optimizer,
                "momentum": args.momentum,
                "prediction_timing": "pre_update",
                "empty_selection": "canonical_no_op",
                "target_annotations_used_for_adaptation": False,
            },
        )
    summary_rows = []
    for condition in conditions:
        if args.reset_each_condition:
            adapter.reset()
        dataset, loader = make_loader(args, condition)
        print(f"Condition={condition} | samples={len(dataset)} | method={args.method}")
        metrics = evaluate_condition(model, adapter, loader, device, args)
        metrics["condition"] = condition
        write_json(os.path.join(output_dir, f"{condition}_metrics.json"), metrics)
        if "COCO_bbox_AP" in metrics:
            print(
                f"{condition}: COCO_AP={metrics['COCO_bbox_AP']:.3f} "
                f"mAP50={metrics['mAP50']:.3f} mAP75={metrics['mAP75']:.3f} "
                f"selected={metrics['tta_stats']['mean_selected']:.1f}"
            )
        else:
            print(
                f"{condition}: mAP50={metrics['mAP50']:.3f} "
                f"mAP75={metrics['mAP75']:.3f} selected={metrics['tta_stats']['mean_selected']:.1f}"
            )
        if "KITTI2D_R40_moderate" in metrics:
            print(
                f"{condition}: KITTI2D_R40 easy/mod/hard="
                f"{metrics['KITTI2D_R40_easy']:.3f}/"
                f"{metrics['KITTI2D_R40_moderate']:.3f}/"
                f"{metrics['KITTI2D_R40_hard']:.3f}"
            )
        summary_rows.append(
            (
                condition,
                metrics.get("COCO_bbox_AP", float("nan")),
                metrics["mAP50"],
                metrics["mAP75"],
                metrics.get("KITTI2D_R40_moderate", float("nan")),
                metrics["tta_stats"]["mean_selected"],
            )
        )

    valid_coco_ap = [row[1] for row in summary_rows if not math.isnan(row[1])]
    mean_coco_ap = sum(valid_coco_ap) / len(valid_coco_ap) if valid_coco_ap else float("nan")
    mean_map50 = sum(row[2] for row in summary_rows) / max(1, len(summary_rows))
    mean_map75 = sum(row[3] for row in summary_rows) / max(1, len(summary_rows))
    valid_r40 = [row[4] for row in summary_rows if not math.isnan(row[4])]
    mean_r40 = sum(valid_r40) / len(valid_r40) if valid_r40 else float("nan")
    with open(os.path.join(output_dir, "summary.tsv"), "w", encoding="utf-8") as f:
        f.write("condition\tCOCO_bbox_AP\tmAP50\tmAP75\tKITTI2D_R40_moderate\tmean_selected\n")
        for condition, coco_ap, map50, map75, r40_mod, selected in summary_rows:
            f.write(
                f"{condition}\t{coco_ap:.6f}\t{map50:.6f}\t{map75:.6f}\t{r40_mod:.6f}\t{selected:.3f}\n"
            )
        f.write(f"mean\t{mean_coco_ap:.6f}\t{mean_map50:.6f}\t{mean_map75:.6f}\t{mean_r40:.6f}\t0.000\n")
    print(
        f"Mean COCO_AP={mean_coco_ap:.3f} | Mean mAP50={mean_map50:.3f} | "
        f"Mean mAP75={mean_map75:.3f} | Mean KITTI2D_R40_mod={mean_r40:.3f} | output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
