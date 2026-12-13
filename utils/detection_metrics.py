from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

import torch
from torchvision.ops import box_iou


def _to_cpu_prediction(prediction: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        "boxes": prediction["boxes"].detach().cpu(),
        "scores": prediction["scores"].detach().cpu(),
        "labels": prediction["labels"].detach().cpu(),
    }


def _to_cpu_target(target: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        "boxes": target["boxes"].detach().cpu(),
        "labels": target["labels"].detach().cpu(),
        "image_id": target["image_id"].detach().cpu(),
    }


def _voc_ap(recalls: torch.Tensor, precisions: torch.Tensor) -> float:
    if recalls.numel() == 0:
        return float("nan")
    mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
    for idx in range(mpre.numel() - 1, 0, -1):
        mpre[idx - 1] = torch.maximum(mpre[idx - 1], mpre[idx])
    changing = torch.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[changing + 1] - mrec[changing]) * mpre[changing + 1]).sum().item())


KITTI_2D_IOU_THRESHOLDS = {
    "Car": 0.7,
    "Pedestrian": 0.5,
    "Cyclist": 0.5,
}

KITTI_DIFFICULTIES = {
    "easy": {"min_height": 40.0, "max_occlusion": 0, "max_truncation": 0.15},
    "moderate": {"min_height": 25.0, "max_occlusion": 1, "max_truncation": 0.30},
    "hard": {"min_height": 25.0, "max_occlusion": 2, "max_truncation": 0.50},
}


def _to_cpu_kitti_target(target: Dict[str, object]) -> Dict[str, object]:
    boxes = target["boxes"].detach().cpu()
    num_boxes = boxes.shape[0]
    return {
        "boxes": boxes,
        "labels": target["labels"].detach().cpu(),
        "truncation": target.get("truncation", torch.zeros((num_boxes,), dtype=torch.float32))
        .detach()
        .cpu(),
        "occlusion": target.get("occlusion", torch.zeros((num_boxes,), dtype=torch.int64)).detach().cpu(),
        "dontcare_boxes": target.get("dontcare_boxes", torch.zeros((0, 4), dtype=torch.float32))
        .detach()
        .cpu(),
        "image_id": target["image_id"].detach().cpu(),
    }


def _ap_r40(recalls: torch.Tensor, precisions: torch.Tensor) -> float:
    if recalls.numel() == 0:
        return 0.0
    precision_envelope = torch.flip(torch.cummax(torch.flip(precisions, dims=[0]), dim=0).values, dims=[0])
    recall_points = torch.arange(1, 41, dtype=torch.float32) / 40.0
    sampled = []
    for recall in recall_points:
        valid = precision_envelope[recalls >= recall]
        sampled.append(valid.max() if valid.numel() else torch.tensor(0.0))
    return float(torch.stack(sampled).mean().item())


def _intersection_over_detection(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.new_zeros((0,))
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
    det_area = ((box[2] - box[0]).clamp_min(0) * (box[3] - box[1]).clamp_min(0)).clamp_min(1e-12)
    return inter / det_area


class DetectionMAP:
    """Small dependency-free AP evaluator for KITTI-style internal comparisons."""

    def __init__(self, class_names: Sequence[str], iou_thresholds: Iterable[float] = (0.5, 0.75)):
        self.class_names = tuple(class_names)
        self.iou_thresholds = tuple(float(thr) for thr in iou_thresholds)
        self.predictions: List[Dict[str, torch.Tensor]] = []
        self.targets: List[Dict[str, torch.Tensor]] = []

    def update(self, predictions: List[Dict[str, torch.Tensor]], targets: List[Dict[str, torch.Tensor]]):
        self.predictions.extend(_to_cpu_prediction(pred) for pred in predictions)
        self.targets.extend(_to_cpu_target(target) for target in targets)

    def compute(self) -> Dict[str, object]:
        per_threshold = {}
        for threshold in self.iou_thresholds:
            aps = self._compute_threshold(threshold)
            valid = [ap for ap in aps.values() if not torch.isnan(torch.tensor(ap))]
            mean_ap = sum(valid) / len(valid) if valid else float("nan")
            per_threshold[f"AP{int(round(threshold * 100)):02d}"] = {
                "mAP": mean_ap * 100.0,
                "per_class": {name: aps[idx] * 100.0 for idx, name in enumerate(self.class_names)},
            }

        primary = per_threshold.get("AP50", next(iter(per_threshold.values())))
        return {
            "mAP50": primary["mAP"],
            "mAP75": per_threshold.get("AP75", {"mAP": float("nan")})["mAP"],
            "per_threshold": per_threshold,
            "num_images": len(self.targets),
            "num_predictions": int(sum(pred["boxes"].shape[0] for pred in self.predictions)),
            "num_targets": int(sum(target["boxes"].shape[0] for target in self.targets)),
        }

    def _compute_threshold(self, iou_threshold: float) -> Dict[int, float]:
        target_by_class = defaultdict(dict)
        npos_by_class = defaultdict(int)
        for image_index, target in enumerate(self.targets):
            for class_idx in range(len(self.class_names)):
                keep = target["labels"] == class_idx
                boxes = target["boxes"][keep]
                if boxes.numel() == 0:
                    continue
                target_by_class[class_idx][image_index] = {
                    "boxes": boxes,
                    "matched": torch.zeros((boxes.shape[0],), dtype=torch.bool),
                }
                npos_by_class[class_idx] += boxes.shape[0]

        ap_by_class: Dict[int, float] = {}
        for class_idx in range(len(self.class_names)):
            npos = npos_by_class[class_idx]
            if npos == 0:
                ap_by_class[class_idx] = float("nan")
                continue

            class_predictions = []
            for image_index, prediction in enumerate(self.predictions):
                keep = prediction["labels"] == class_idx
                for box, score in zip(prediction["boxes"][keep], prediction["scores"][keep]):
                    class_predictions.append((float(score.item()), image_index, box))
            class_predictions.sort(key=lambda item: item[0], reverse=True)

            true_pos = torch.zeros((len(class_predictions),), dtype=torch.float32)
            false_pos = torch.zeros((len(class_predictions),), dtype=torch.float32)
            for pred_idx, (_, image_index, box) in enumerate(class_predictions):
                gt_record = target_by_class[class_idx].get(image_index)
                if gt_record is None:
                    false_pos[pred_idx] = 1.0
                    continue
                ious = box_iou(box.view(1, 4), gt_record["boxes"]).squeeze(0)
                best_iou, best_gt = ious.max(dim=0)
                if best_iou >= iou_threshold and not gt_record["matched"][best_gt]:
                    true_pos[pred_idx] = 1.0
                    gt_record["matched"][best_gt] = True
                else:
                    false_pos[pred_idx] = 1.0

            if len(class_predictions) == 0:
                ap_by_class[class_idx] = 0.0
                continue
            cum_tp = torch.cumsum(true_pos, dim=0)
            cum_fp = torch.cumsum(false_pos, dim=0)
            recalls = cum_tp / max(float(npos), 1.0)
            precisions = cum_tp / torch.clamp(cum_tp + cum_fp, min=1e-12)
            ap_by_class[class_idx] = _voc_ap(recalls, precisions)
        return ap_by_class


class KITTIDetectionR40:
    """KITTI-style 2D AP_R40 evaluator for train/val split diagnostics.

    This mirrors the core KITTI 2D protocol closely enough for source-model
    selection: class-specific IoU thresholds, Easy/Moderate/Hard filters,
    small detection filtering, ignored same-class objects, and DontCare areas.
    """

    def __init__(
        self,
        class_names: Sequence[str],
        class_iou_thresholds: Dict[str, float] = KITTI_2D_IOU_THRESHOLDS,
        difficulties: Dict[str, Dict[str, float]] = KITTI_DIFFICULTIES,
        dontcare_overlap: float = 0.5,
    ):
        self.class_names = tuple(class_names)
        self.class_iou_thresholds = dict(class_iou_thresholds)
        self.difficulties = difficulties
        self.dontcare_overlap = float(dontcare_overlap)
        self.predictions: List[Dict[str, torch.Tensor]] = []
        self.targets: List[Dict[str, object]] = []

    def update(self, predictions: List[Dict[str, torch.Tensor]], targets: List[Dict[str, object]]):
        self.predictions.extend(_to_cpu_prediction(pred) for pred in predictions)
        self.targets.extend(_to_cpu_kitti_target(target) for target in targets)

    def compute(self) -> Dict[str, object]:
        per_class: Dict[str, Dict[str, float]] = {}
        per_difficulty: Dict[str, float] = {}
        for class_idx, class_name in enumerate(self.class_names):
            per_class[class_name] = {}
            min_iou = self.class_iou_thresholds.get(class_name, 0.5)
            for difficulty_name, difficulty in self.difficulties.items():
                ap = self._compute_class_difficulty(class_idx, min_iou, difficulty)
                per_class[class_name][difficulty_name] = ap * 100.0

        for difficulty_name in self.difficulties:
            values = [
                per_class[class_name][difficulty_name]
                for class_name in self.class_names
                if not torch.isnan(torch.tensor(per_class[class_name][difficulty_name]))
            ]
            per_difficulty[difficulty_name] = sum(values) / len(values) if values else float("nan")

        return {
            "KITTI2D_R40": {
                "mAP": per_difficulty,
                "per_class": per_class,
                "iou_thresholds": {
                    class_name: self.class_iou_thresholds.get(class_name, 0.5)
                    for class_name in self.class_names
                },
            },
            "KITTI2D_R40_easy": per_difficulty.get("easy", float("nan")),
            "KITTI2D_R40_moderate": per_difficulty.get("moderate", float("nan")),
            "KITTI2D_R40_hard": per_difficulty.get("hard", float("nan")),
        }

    def _compute_class_difficulty(
        self, class_idx: int, min_iou: float, difficulty: Dict[str, float]
    ) -> float:
        target_records = {}
        npos = 0
        for image_index, target in enumerate(self.targets):
            boxes = target["boxes"]
            labels = target["labels"]
            truncation = target["truncation"]
            occlusion = target["occlusion"]
            same_class = labels == class_idx
            heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
            valid = (
                same_class
                & (heights >= float(difficulty["min_height"]))
                & (occlusion <= int(difficulty["max_occlusion"]))
                & (truncation <= float(difficulty["max_truncation"]))
            )
            ignored = same_class & ~valid
            valid_boxes = boxes[valid]
            ignored_boxes = boxes[ignored]
            target_records[image_index] = {
                "valid_boxes": valid_boxes,
                "ignored_boxes": ignored_boxes,
                "matched": torch.zeros((valid_boxes.shape[0],), dtype=torch.bool),
                "dontcare_boxes": target["dontcare_boxes"],
            }
            npos += int(valid_boxes.shape[0])

        if npos == 0:
            return float("nan")

        class_predictions = []
        for image_index, prediction in enumerate(self.predictions):
            keep = prediction["labels"] == class_idx
            for box, score in zip(prediction["boxes"][keep], prediction["scores"][keep]):
                class_predictions.append((float(score.item()), image_index, box))
        class_predictions.sort(key=lambda item: item[0], reverse=True)
        if not class_predictions:
            return 0.0

        true_pos = []
        false_pos = []
        min_height = float(difficulty["min_height"])
        for _, image_index, box in class_predictions:
            record = target_records[image_index]
            if (box[3] - box[1]).clamp_min(0) < min_height:
                continue

            valid_boxes = record["valid_boxes"]
            matched = record["matched"]
            if valid_boxes.numel() > 0:
                ious = box_iou(box.view(1, 4), valid_boxes).squeeze(0)
                best_iou, best_gt = ious.max(dim=0)
                if best_iou >= min_iou and not matched[best_gt]:
                    true_pos.append(1.0)
                    false_pos.append(0.0)
                    matched[best_gt] = True
                    continue

            ignored_boxes = record["ignored_boxes"]
            if ignored_boxes.numel() > 0:
                ignored_iou = box_iou(box.view(1, 4), ignored_boxes).max().item()
                if ignored_iou >= min_iou:
                    continue

            dontcare_boxes = record["dontcare_boxes"]
            if dontcare_boxes.numel() > 0:
                dontcare_overlap = _intersection_over_detection(box, dontcare_boxes).max().item()
                if dontcare_overlap >= self.dontcare_overlap:
                    continue

            true_pos.append(0.0)
            false_pos.append(1.0)

        if not true_pos:
            return 0.0
        true_pos_tensor = torch.tensor(true_pos, dtype=torch.float32)
        false_pos_tensor = torch.tensor(false_pos, dtype=torch.float32)
        cum_tp = torch.cumsum(true_pos_tensor, dim=0)
        cum_fp = torch.cumsum(false_pos_tensor, dim=0)
        recalls = cum_tp / max(float(npos), 1.0)
        precisions = cum_tp / torch.clamp(cum_tp + cum_fp, min=1e-12)
        return _ap_r40(recalls, precisions)
