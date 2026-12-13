from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

try:
    from pycocotools.coco import COCO
except Exception as exc:  # pragma: no cover - import checked at runtime
    COCO = None
    _COCO_IMPORT_ERROR = exc
else:
    _COCO_IMPORT_ERROR = None

COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


def apply_random_photometric_distortion(
    image: Image.Image, strength: float = 0.2, hue: float = 0.04
) -> Image.Image:
    brightness = 1.0 + random.uniform(-strength, strength)
    saturation = 1.0 + random.uniform(-strength, strength)
    contrast = 1.0 + random.uniform(-strength, strength)
    hue_delta = random.uniform(-hue, hue)
    if random.random() < 0.5:
        image = F.adjust_brightness(image, brightness)
    if random.random() < 0.5:
        image = F.adjust_contrast(image, contrast)
    if random.random() < 0.5:
        image = F.adjust_saturation(image, saturation)
    if random.random() < 0.5:
        image = F.adjust_hue(image, hue_delta)
    return image


class COCODetectionDataset(Dataset):
    """COCO2017 detection dataset in torchvision detection target format.

    Labels are contiguous 0..79 for torchvision RetinaNet training; the original
    sparse COCO category ids are kept through category_id_to_label and
    label_to_category_id for COCOeval conversion.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        split: str = "train2017",
        ann_file: Optional[str | os.PathLike] = None,
        random_flip_prob: float = 0.0,
        photometric_prob: float = 0.0,
        photometric_strength: float = 0.2,
        photometric_hue: float = 0.04,
        max_samples: int = 0,
        filter_empty: bool = False,
        min_box_size: float = 1.0,
    ):
        if COCO is None:
            raise RuntimeError(f"pycocotools is required for COCO detection: {_COCO_IMPORT_ERROR}")
        self.root = Path(root)
        self.split = split
        self.image_root = self.root / split
        self.ann_file = (
            Path(ann_file) if ann_file else self.root / "annotations" / f"instances_{split}.json"
        )
        if not self.image_root.is_dir():
            raise FileNotFoundError(f"COCO image directory not found: {self.image_root}")
        if not self.ann_file.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {self.ann_file}")
        self.coco = COCO(str(self.ann_file))
        self.cat_ids = sorted(self.coco.getCatIds())
        if len(self.cat_ids) != len(COCO_CLASSES):
            raise RuntimeError(f"Expected 80 COCO categories, found {len(self.cat_ids)} in {self.ann_file}")
        self.category_id_to_label = {cat_id: idx for idx, cat_id in enumerate(self.cat_ids)}
        self.label_to_category_id = {idx: cat_id for cat_id, idx in self.category_id_to_label.items()}
        ids = sorted(self.coco.imgs.keys())
        if filter_empty:
            ids = [image_id for image_id in ids if self.coco.getAnnIds(imgIds=[image_id], iscrowd=None)]
        if max_samples > 0:
            ids = ids[:max_samples]
        self.ids = ids
        self.random_flip_prob = float(random_flip_prob)
        self.photometric_prob = float(photometric_prob)
        self.photometric_strength = float(photometric_strength)
        self.photometric_hue = float(photometric_hue)
        self.min_box_size = float(min_box_size)
        self.classes = COCO_CLASSES

    def __len__(self) -> int:
        return len(self.ids)

    def get_height_width(self, index: int) -> Tuple[int, int]:
        info = self.coco.imgs[int(self.ids[index])]
        return int(info["height"]), int(info["width"])

    def _image_path(self, info: Dict[str, object]) -> Path:
        return self.image_root / str(info["file_name"])

    def __getitem__(self, index: int):
        image_id = int(self.ids[index])
        info = self.coco.imgs[image_id]
        image = Image.open(self._image_path(info)).convert("RGB")
        width, height = image.size
        ann_ids = self.coco.getAnnIds(imgIds=[image_id], iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)
        boxes: List[List[float]] = []
        labels: List[int] = []
        areas: List[float] = []
        iscrowd: List[int] = []
        for ann in anns:
            if int(ann.get("iscrowd", 0)) == 1:
                continue
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = max(0.0, min(x, float(width)))
            y1 = max(0.0, min(y, float(height)))
            x2 = max(0.0, min(x + w, float(width)))
            y2 = max(0.0, min(y + h, float(height)))
            if x2 - x1 < self.min_box_size or y2 - y1 < self.min_box_size:
                continue
            category_id = int(ann["category_id"])
            if category_id not in self.category_id_to_label:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.category_id_to_label[category_id])
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            iscrowd.append(0)
        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            area_tensor = torch.tensor(areas, dtype=torch.float32)
            iscrowd_tensor = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)
            iscrowd_tensor = torch.zeros((0,), dtype=torch.int64)

        if self.random_flip_prob > 0.0 and random.random() < self.random_flip_prob:
            image = F.hflip(image)
            if boxes_tensor.numel() > 0:
                flipped = boxes_tensor.clone()
                flipped[:, 0] = width - boxes_tensor[:, 2]
                flipped[:, 2] = width - boxes_tensor[:, 0]
                boxes_tensor = flipped
        if self.photometric_prob > 0.0 and random.random() < self.photometric_prob:
            image = apply_random_photometric_distortion(
                image,
                strength=self.photometric_strength,
                hue=self.photometric_hue,
            )
        target: Dict[str, object] = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": area_tensor,
            "iscrowd": iscrowd_tensor,
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
            "sample_id": str(image_id),
        }
        return F.to_tensor(image), target
