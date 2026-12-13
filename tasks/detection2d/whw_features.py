"""Detector-specific features for the faithful WHW torchvision RetinaNet port."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import torch
from torch import nn
from torchvision.models.detection import RetinaNet
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops import boxes as box_ops

WHW_LOGICAL_BS4_FORWARD = "canonical_per_image_forwards_one_joint_update_per_logical_batch"
WHW_TRUE_STACK_DIAGNOSTIC = "diagnostic_true_stacked_rectangular_padding"


@dataclass
class WHWTargetBatch:
    """Pre-update detections and differentiable WHW alignment features."""

    detections: list[dict[str, torch.Tensor]]
    image_features: "OrderedDict[str, torch.Tensor]"
    object_features: dict[int, torch.Tensor]
    selected_objects: int
    batch_size: int
    forward_protocol: str = WHW_LOGICAL_BS4_FORWARD


@dataclass
class WHWSourceBatch:
    image_features: "OrderedDict[str, torch.Tensor]"
    object_features: dict[int, torch.Tensor]
    selected_objects: int
    batch_size: int
    forward_protocol: str = WHW_LOGICAL_BS4_FORWARD


def _as_feature_dict(
    features: torch.Tensor | Mapping[str, torch.Tensor],
) -> "OrderedDict[str, torch.Tensor]":
    if torch.is_tensor(features):
        return OrderedDict([("0", features)])
    return OrderedDict((str(name), value) for name, value in features.items())


def _retinanet_detections_and_whw_objects(
    model: RetinaNet,
    image_list,
    features: Mapping[str, torch.Tensor],
    *,
    object_score_threshold: float,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    feature_list = list(features.values())
    head_outputs = model.head(feature_list)
    anchors = model.anchor_generator(image_list, feature_list)
    num_locations_per_level = [feature.shape[-2] * feature.shape[-1] for feature in feature_list]
    total_locations = sum(num_locations_per_level)
    anchors_per_location = head_outputs["cls_logits"].shape[1] // total_locations
    num_anchors_per_level = [locations * anchors_per_location for locations in num_locations_per_level]
    split_outputs: Dict[str, List[torch.Tensor]] = {
        key: list(value.split(num_anchors_per_level, dim=1)) for key, value in head_outputs.items()
    }
    split_anchors = [list(anchor_set.split(num_anchors_per_level)) for anchor_set in anchors]
    native_detections = model.postprocess_detections(split_outputs, split_anchors, image_list.image_sizes)

    # The official one-stage supplement assigns exactly one class to each
    # dense location/anchor via argmax(sigmoid), then thresholds at 0.3.  The
    # native RetinaNet AP branch above intentionally remains unchanged and may
    # retain multiple anchor-class pairs.  This separate branch applies the
    # checkpoint-native box decode, class-wise NMS and detections/image cap to
    # the single-class WHW object candidates.
    object_detections: list[dict[str, torch.Tensor]] = []
    for image_index, image_shape in enumerate(image_list.image_sizes):
        boxes_per_image: list[torch.Tensor] = []
        scores_per_image: list[torch.Tensor] = []
        labels_per_image: list[torch.Tensor] = []
        for regression_level, logits_level, anchors_level in zip(
            split_outputs["bbox_regression"],
            split_outputs["cls_logits"],
            split_anchors[image_index],
        ):
            probabilities = logits_level[image_index].sigmoid()
            scores, labels = probabilities.max(dim=-1)
            anchor_indices = torch.where(scores > object_score_threshold)[0]
            if anchor_indices.numel() == 0:
                continue
            selected_scores = scores[anchor_indices]
            num_topk = min(int(anchor_indices.numel()), int(model.topk_candidates))
            selected_scores, order = selected_scores.topk(num_topk)
            anchor_indices = anchor_indices[order]
            selected_labels = labels[anchor_indices]
            selected_boxes = model.box_coder.decode_single(
                regression_level[image_index][anchor_indices],
                anchors_level[anchor_indices],
            )
            selected_boxes = box_ops.clip_boxes_to_image(selected_boxes, image_shape)
            boxes_per_image.append(selected_boxes)
            scores_per_image.append(selected_scores)
            labels_per_image.append(selected_labels)
        if boxes_per_image:
            boxes = torch.cat(boxes_per_image, dim=0)
            scores = torch.cat(scores_per_image, dim=0)
            labels = torch.cat(labels_per_image, dim=0)
            keep = box_ops.batched_nms(boxes, scores, labels, model.nms_thresh)
            keep = keep[: model.detections_per_img]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        else:
            reference = split_outputs["bbox_regression"][0][image_index]
            boxes = reference.new_empty((0, 4))
            scores = reference.new_empty((0,))
            labels = torch.empty((0,), dtype=torch.long, device=reference.device)
        object_detections.append({"boxes": boxes, "scores": scores, "labels": labels})
    return native_detections, object_detections


def _retinanet_source_proposals(
    model: RetinaNet,
    image_list,
    features: Mapping[str, torch.Tensor],
) -> list[torch.Tensor]:
    """Build the RetinaNet analogue of the official source RPN proposals.

    The official R-CNN collector does not pool source GT boxes.  It pools
    detector proposals, then uses GT only to assign a class at IoU > 0.5.
    RetinaNet has no RPN, so its class-agnostic bbox-regressed anchors are
    ranked by max native sigmoid confidence, clipped, class-agnostically NMSed
    with the checkpoint threshold, and retained up to the checkpoint's
    top-k-candidate count (1000 for the reference detectors).
    """

    feature_list = list(features.values())
    head_outputs = model.head(feature_list)
    anchors = model.anchor_generator(image_list, feature_list)
    num_locations_per_level = [feature.shape[-2] * feature.shape[-1] for feature in feature_list]
    total_locations = sum(num_locations_per_level)
    anchors_per_location = head_outputs["cls_logits"].shape[1] // total_locations
    num_anchors_per_level = [locations * anchors_per_location for locations in num_locations_per_level]
    split_logits = list(head_outputs["cls_logits"].split(num_anchors_per_level, dim=1))
    split_regression = list(head_outputs["bbox_regression"].split(num_anchors_per_level, dim=1))
    split_anchors = [list(anchor_set.split(num_anchors_per_level)) for anchor_set in anchors]

    proposals: list[torch.Tensor] = []
    for image_index, image_shape in enumerate(image_list.image_sizes):
        boxes_per_level: list[torch.Tensor] = []
        scores_per_level: list[torch.Tensor] = []
        for logits_level, regression_level, anchors_level in zip(
            split_logits, split_regression, split_anchors[image_index]
        ):
            scores = logits_level[image_index].sigmoid().amax(dim=-1)
            topk = min(int(scores.numel()), int(model.topk_candidates))
            scores, indices = scores.topk(topk)
            boxes = model.box_coder.decode_single(
                regression_level[image_index][indices], anchors_level[indices]
            )
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)
            keep = box_ops.remove_small_boxes(boxes, min_size=1.0e-2)
            boxes_per_level.append(boxes[keep])
            scores_per_level.append(scores[keep])
        if boxes_per_level:
            boxes = torch.cat(boxes_per_level, dim=0)
            scores = torch.cat(scores_per_level, dim=0)
            keep = box_ops.nms(boxes, scores, model.nms_thresh)
            boxes = boxes[keep[: int(model.topk_candidates)]]
        else:  # pragma: no cover - RetinaNet always has feature levels
            boxes = feature_list[0].new_empty((0, 4))
        proposals.append(boxes)
    return proposals


def _match_and_sample_source_proposals(
    proposals: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    *,
    generator: torch.Generator,
    iou_threshold: float = 0.5,
    per_class_limit: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the released source collector's GT assignment and classwise cap."""

    if proposals.ndim != 2 or proposals.shape[-1] != 4:
        raise ValueError(f"source proposals must be [N,4], got {tuple(proposals.shape)}")
    if gt_boxes.ndim != 2 or gt_boxes.shape[-1] != 4 or gt_labels.ndim != 1:
        raise ValueError("source GT boxes/labels have invalid shapes")
    if gt_boxes.shape[0] != gt_labels.shape[0]:
        raise ValueError("source GT box/label count mismatch")
    if per_class_limit <= 0:
        raise ValueError("per_class_limit must be positive")
    if proposals.numel() == 0 or gt_boxes.numel() == 0:
        return proposals.new_empty((0, 4)), gt_labels.new_empty((0,))

    maximum_iou, matched_gt = box_ops.box_iou(proposals, gt_boxes).max(dim=1)
    foreground = maximum_iou > float(iou_threshold)
    foreground_boxes = proposals[foreground]
    foreground_labels = gt_labels[matched_gt[foreground]]
    selected_chunks: list[torch.Tensor] = []
    for label in foreground_labels.unique(sorted=True):
        indices = torch.where(foreground_labels == label)[0]
        if indices.numel() > per_class_limit:
            permutation = torch.randperm(int(indices.numel()), generator=generator)
            indices = indices[permutation[:per_class_limit].to(indices.device)]
        selected_chunks.append(indices)
    if not selected_chunks:
        return proposals.new_empty((0, 4)), gt_labels.new_empty((0,))
    selected = torch.cat(selected_chunks)
    return foreground_boxes[selected], foreground_labels[selected]


def _group_features_by_label(
    features: torch.Tensor,
    labels: torch.Tensor,
    destination: dict[int, list[torch.Tensor]],
) -> None:
    if features.shape[0] != labels.shape[0]:
        raise ValueError(f"object feature/label count mismatch: {features.shape[0]} != {labels.shape[0]}")
    for raw_label in labels.unique(sorted=True):
        label = int(raw_label.item())
        destination.setdefault(label, []).append(features[labels == raw_label])


class WHWRetinaNetFeatureExtractor(nn.Module):
    """Extract FPN image features and RoI-aligned object features.

    The target object-selection branch follows the official one-stage
    supplement: assign each anchor its argmax sigmoid class, keep candidates
    with ``max_c p_c > 0.3``, decode boxes, and then apply the checkpoint-native
    class-wise NMS and detections/image cap.  The native RetinaNet AP branch is
    computed separately and remains unchanged.

    A logical batch is four consecutive samples, but every sample uses the
    detector's canonical per-image transform and forward.  The four live
    feature graphs are concatenated before WHW computes one joint alignment
    loss and the caller performs one optimizer step.  There is deliberately no
    public true-stack switch: shared rectangular padding changes global ViT
    attention and breaks source-detector parity.
    """

    def __init__(
        self,
        model: RetinaNet,
        *,
        object_score_threshold: float = 0.3,
        roi_output_size: int = 7,
        roi_sampling_ratio: int = 0,
        canonical_scale: int = 224,
        canonical_level: int = 4,
    ):
        super().__init__()
        self.model = model
        self.object_score_threshold = float(object_score_threshold)
        self.roi_output_size = int(roi_output_size)
        self.roi_sampling_ratio = int(roi_sampling_ratio)
        self.canonical_scale = int(canonical_scale)
        self.canonical_level = int(canonical_level)
        self._pooler: MultiScaleRoIAlign | None = None
        self._feature_names: list[str] | None = None

    @property
    def feature_names(self) -> list[str]:
        if self._feature_names is None:
            raise RuntimeError("feature names are unknown until the first forward")
        return list(self._feature_names)

    def _ensure_pooler(self, feature_names: Sequence[str]) -> MultiScaleRoIAlign:
        names = [str(name) for name in feature_names]
        if self._pooler is None:
            self._feature_names = names
            self._pooler = MultiScaleRoIAlign(
                featmap_names=names,
                output_size=self.roi_output_size,
                sampling_ratio=self.roi_sampling_ratio,
                canonical_scale=self.canonical_scale,
                canonical_level=self.canonical_level,
            )
        elif names != self._feature_names:
            raise RuntimeError(f"FPN feature names changed: {names} != {self._feature_names}")
        return self._pooler

    @staticmethod
    def _image_means(
        features: Mapping[str, torch.Tensor],
    ) -> "OrderedDict[str, torch.Tensor]":
        return OrderedDict((name, tensor.mean(dim=(-2, -1))) for name, tensor in features.items())

    def _pool_objects(
        self,
        features: Mapping[str, torch.Tensor],
        boxes: Sequence[torch.Tensor],
        image_shapes: Sequence[Tuple[int, int]],
    ) -> torch.Tensor:
        total = sum(int(item.shape[0]) for item in boxes)
        channels = int(next(iter(features.values())).shape[1])
        if total == 0:
            reference = next(iter(features.values()))
            return reference.new_empty((0, channels))
        pooler = self._ensure_pooler(features.keys())
        pooled = pooler(features, list(boxes), list(image_shapes))
        return pooled.mean(dim=(-2, -1))

    def _target_forward_batch(self, images: Sequence[torch.Tensor]) -> WHWTargetBatch:
        """Audit-only rectangular true-stack forward.

        The public logical-bs4 path never calls this method with more than one
        image.  It remains private solely so the gate can quantify the padding
        effect of a true stack without exposing it as an adaptation protocol.
        """

        if not images:
            raise ValueError("WHW diagnostic target batch cannot be empty")
        original_sizes = [(int(image.shape[-2]), int(image.shape[-1])) for image in images]
        image_list, _ = self.model.transform(list(images), None)
        features = _as_feature_dict(self.model.backbone(image_list.tensors))
        means = self._image_means(features)
        # The RetinaNet head is frozen and its discrete boxes/classes only
        # select RoIs.  Detaching this branch preserves predictions exactly
        # while avoiding an unnecessary dense-anchor autograd graph.
        with torch.no_grad():
            inference_features = OrderedDict((name, value.detach()) for name, value in features.items())
            transformed_detections, object_detections = _retinanet_detections_and_whw_objects(
                self.model,
                image_list,
                inference_features,
                object_score_threshold=self.object_score_threshold,
            )

        selected_boxes: list[torch.Tensor] = []
        selected_labels: list[torch.Tensor] = []
        for detection in object_detections:
            selected_boxes.append(detection["boxes"].detach())
            selected_labels.append(detection["labels"].detach())
        pooled = self._pool_objects(features, selected_boxes, image_list.image_sizes)
        grouped: dict[int, list[torch.Tensor]] = {}
        offset = 0
        for labels in selected_labels:
            count = int(labels.numel())
            _group_features_by_label(pooled[offset : offset + count], labels, grouped)
            offset += count
        object_features = {label: torch.cat(chunks, dim=0) for label, chunks in grouped.items()}

        # postprocess assigns resized boxes into each result dict, so use shallow
        # dict copies to retain transformed boxes for RoIAlign above.
        original_detections = self.model.transform.postprocess(
            [dict(item) for item in transformed_detections],
            image_list.image_sizes,
            original_sizes,
        )
        return WHWTargetBatch(
            detections=original_detections,
            image_features=means,
            object_features=object_features,
            selected_objects=sum(int(labels.numel()) for labels in selected_labels),
            batch_size=len(images),
            forward_protocol=(WHW_LOGICAL_BS4_FORWARD if len(images) == 1 else WHW_TRUE_STACK_DIAGNOSTIC),
        )

    def _target_forward_one(self, image: torch.Tensor) -> WHWTargetBatch:
        current = self._target_forward_batch([image])
        if current.batch_size != 1:
            raise RuntimeError("WHW canonical target forward must contain exactly one image")
        return current

    def target_batch(self, images: Sequence[torch.Tensor]) -> WHWTargetBatch:
        """Run a logical batch as canonical per-image forwards.

        Each returned detection and its WHW image/object features come from the
        same pre-update forward.  Concatenating the differentiable features
        keeps all per-image graphs alive for one joint logical-batch loss.
        """

        if not images:
            raise ValueError("WHW target batch cannot be empty")

        detections: list[dict[str, torch.Tensor]] = []
        image_chunks: "OrderedDict[str, list[torch.Tensor]]" = OrderedDict()
        object_chunks: dict[int, list[torch.Tensor]] = {}
        selected_objects = 0
        for image in images:
            current = self._target_forward_one(image)
            detections.extend(current.detections)
            selected_objects += current.selected_objects
            for name, tensor in current.image_features.items():
                image_chunks.setdefault(name, []).append(tensor)
            for label, tensor in current.object_features.items():
                object_chunks.setdefault(label, []).append(tensor)
        return WHWTargetBatch(
            detections=detections,
            image_features=OrderedDict(
                (name, torch.cat(chunks, dim=0)) for name, chunks in image_chunks.items()
            ),
            object_features={label: torch.cat(chunks, dim=0) for label, chunks in object_chunks.items()},
            selected_objects=selected_objects,
            batch_size=len(images),
        )

    def _source_forward_one(
        self,
        image: torch.Tensor,
        target: Mapping[str, torch.Tensor],
        *,
        generator: torch.Generator,
    ) -> WHWSourceBatch:
        transform_targets = [{"boxes": target["boxes"], "labels": target["labels"]}]
        image_list, resized_targets = self.model.transform([image], transform_targets)
        if resized_targets is None:
            raise RuntimeError("RetinaNet transform unexpectedly discarded source targets")
        if int(image_list.tensors.shape[0]) != 1 or len(resized_targets) != 1:
            raise RuntimeError("WHW canonical source forward must contain exactly one image")
        features = _as_feature_dict(self.model.backbone(image_list.tensors))
        means = self._image_means(features)
        with torch.no_grad():
            proposals = _retinanet_source_proposals(
                self.model,
                image_list,
                OrderedDict((name, value.detach()) for name, value in features.items()),
            )
        boxes: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        for current_proposals, target in zip(proposals, resized_targets):
            current_boxes, current_labels = _match_and_sample_source_proposals(
                current_proposals.detach(),
                target["boxes"].detach(),
                target["labels"].detach(),
                generator=generator,
                iou_threshold=0.5,
                per_class_limit=100,
            )
            boxes.append(current_boxes)
            labels.append(current_labels)
        pooled = self._pool_objects(features, boxes, image_list.image_sizes)
        grouped: dict[int, list[torch.Tensor]] = {}
        offset = 0
        for current_labels in labels:
            count = int(current_labels.numel())
            _group_features_by_label(pooled[offset : offset + count], current_labels, grouped)
            offset += count
        return WHWSourceBatch(
            image_features=means,
            object_features={label: torch.cat(chunks, dim=0) for label, chunks in grouped.items()},
            selected_objects=sum(int(value.numel()) for value in labels),
            batch_size=1,
        )

    @torch.no_grad()
    def source_batch(
        self,
        images: Sequence[torch.Tensor],
        targets: Sequence[Mapping[str, torch.Tensor]],
        *,
        generator: torch.Generator,
    ) -> WHWSourceBatch:
        """Collect one logical source batch through canonical per-image forwards."""

        if len(images) != len(targets) or not images:
            raise ValueError("source images/targets must have equal non-zero length")
        image_chunks: "OrderedDict[str, list[torch.Tensor]]" = OrderedDict()
        object_chunks: dict[int, list[torch.Tensor]] = {}
        for image, target in zip(images, targets):
            current = self._source_forward_one(image, target, generator=generator)
            for name, tensor in current.image_features.items():
                image_chunks.setdefault(name, []).append(tensor)
            for label, tensor in current.object_features.items():
                object_chunks.setdefault(label, []).append(tensor)
        return WHWSourceBatch(
            image_features=OrderedDict(
                (name, torch.cat(chunks, dim=0)) for name, chunks in image_chunks.items()
            ),
            object_features={label: torch.cat(chunks, dim=0) for label, chunks in object_chunks.items()},
            selected_objects=sum(
                int(tensor.shape[0]) for chunks in object_chunks.values() for tensor in chunks
            ),
            batch_size=len(images),
        )
