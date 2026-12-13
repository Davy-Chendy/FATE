from __future__ import annotations

import contextlib
import io
from typing import Dict, List, Mapping

import torch

try:
    from pycocotools.cocoeval import COCOeval
except Exception as exc:  # pragma: no cover
    COCOeval = None
    _COCOEVAL_IMPORT_ERROR = exc
else:
    _COCOEVAL_IMPORT_ERROR = None


def _box_xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    xywh = boxes.clone()
    xywh[:, 2] = (boxes[:, 2] - boxes[:, 0]).clamp_min(0)
    xywh[:, 3] = (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
    xywh[:, 0] = boxes[:, 0]
    xywh[:, 1] = boxes[:, 1]
    return xywh


class COCOEvaluator:
    """Small COCO bbox evaluator wrapper around pycocotools.COCOeval."""

    def __init__(self, coco_gt, label_to_category_id: Mapping[int, int]):
        if COCOeval is None:
            raise RuntimeError(f"pycocotools is required for COCOeval: {_COCOEVAL_IMPORT_ERROR}")
        self.coco_gt = coco_gt
        self.label_to_category_id = {int(k): int(v) for k, v in label_to_category_id.items()}
        self.results: List[Dict[str, object]] = []
        self.image_ids: List[int] = []

    def update(self, predictions: List[Dict[str, torch.Tensor]], targets: List[Dict[str, torch.Tensor]]):
        for prediction, target in zip(predictions, targets):
            image_id = int(target["image_id"].reshape(-1)[0].item())
            self.image_ids.append(image_id)
            boxes = prediction["boxes"].detach().cpu()
            scores = prediction["scores"].detach().cpu()
            labels = prediction["labels"].detach().cpu()
            if boxes.numel() == 0:
                continue
            xywh = _box_xyxy_to_xywh(boxes)
            for box, score, label in zip(xywh, scores, labels):
                category_id = self.label_to_category_id.get(int(label.item()))
                if category_id is None:
                    continue
                self.results.append(
                    {
                        "image_id": image_id,
                        "category_id": category_id,
                        "bbox": [float(v) for v in box.tolist()],
                        "score": float(score.item()),
                    }
                )

    def compute(self) -> Dict[str, object]:
        unique_image_ids = sorted(set(self.image_ids))
        if not self.results:
            return {
                "COCO_bbox_AP": 0.0,
                "mAP50": 0.0,
                "mAP75": 0.0,
                "COCO_bbox_APs": 0.0,
                "COCO_bbox_APm": 0.0,
                "COCO_bbox_APl": 0.0,
                "num_images": len(unique_image_ids),
                "num_predictions": 0,
            }
        coco_dt = self.coco_gt.loadRes(self.results)
        coco_eval = COCOeval(self.coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = unique_image_ids
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        stats = coco_eval.stats.tolist()
        return {
            "COCO_bbox_AP": float(stats[0] * 100.0),
            "mAP50": float(stats[1] * 100.0),
            "mAP75": float(stats[2] * 100.0),
            "COCO_bbox_APs": float(stats[3] * 100.0),
            "COCO_bbox_APm": float(stats[4] * 100.0),
            "COCO_bbox_APl": float(stats[5] * 100.0),
            "COCO_bbox_AR1": float(stats[6] * 100.0),
            "COCO_bbox_AR10": float(stats[7] * 100.0),
            "COCO_bbox_AR100": float(stats[8] * 100.0),
            "num_images": len(unique_image_ids),
            "num_predictions": len(self.results),
        }
