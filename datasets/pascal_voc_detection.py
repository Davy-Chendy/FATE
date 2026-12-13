from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Mapping, Optional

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


VOC_CLASSES = (
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)

COCO_TO_VOC = {
    "airplane": "aeroplane",
    "bicycle": "bicycle",
    "bird": "bird",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "dining table": "diningtable",
    "dog": "dog",
    "horse": "horse",
    "motorcycle": "motorbike",
    "person": "person",
    "potted plant": "pottedplant",
    "sheep": "sheep",
    "couch": "sofa",
    "train": "train",
    "tv": "tvmonitor",
}


def coco_label_to_voc_category_id(coco_classes: tuple[str, ...]) -> Mapping[int, int]:
    voc_name_to_category = {name: idx + 1 for idx, name in enumerate(VOC_CLASSES)}
    mapping: Dict[int, int] = {}
    for coco_label, coco_name in enumerate(coco_classes):
        voc_name = COCO_TO_VOC.get(coco_name)
        if voc_name is not None:
            mapping[coco_label] = voc_name_to_category[voc_name]
    return mapping


class PascalVOCDetectionDataset(Dataset):
    """Pascal VOC detection dataset with a COCO-style evaluator view.

    The DINOv3 detector is trained on 80 COCO classes. For VOC evaluation,
    predictions are filtered through ``label_to_category_id`` so only COCO
    classes that correspond to VOC categories are submitted to COCOeval.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        image_root: str | os.PathLike | None = None,
        year: str = "2007",
        split: str = "test",
        max_samples: int = 0,
        min_box_size: float = 1.0,
        label_to_category_id: Optional[Mapping[int, int]] = None,
    ):
        if COCO is None:
            raise RuntimeError(f"pycocotools is required for Pascal VOC COCOeval: {_COCO_IMPORT_ERROR}")
        self.root = Path(root)
        self.year = year
        self.split = split
        self.voc_root = self._resolve_voc_root(self.root, year)
        self.annotation_root = self.voc_root / "Annotations"
        self.clean_image_root = self.voc_root / "JPEGImages"
        self.image_root = Path(image_root) if image_root else self.clean_image_root
        self.split_file = self.voc_root / "ImageSets" / "Main" / f"{split}.txt"
        if not self.annotation_root.is_dir():
            raise FileNotFoundError(self.annotation_root)
        if not self.image_root.is_dir():
            raise FileNotFoundError(self.image_root)
        if not self.split_file.is_file():
            raise FileNotFoundError(self.split_file)
        ids = [
            line.strip().split()[0]
            for line in self.split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if max_samples > 0:
            ids = ids[:max_samples]
        self.ids = ids
        self.min_box_size = float(min_box_size)
        self.voc_name_to_label = {name: idx for idx, name in enumerate(VOC_CLASSES)}
        self.category_id_to_label = {idx + 1: idx for idx in range(len(VOC_CLASSES))}
        self.label_to_category_id = dict(
            label_to_category_id or {idx: idx + 1 for idx in range(len(VOC_CLASSES))}
        )
        self.classes = VOC_CLASSES
        self.coco = self._build_coco()

    @staticmethod
    def _resolve_voc_root(root: Path, year: str) -> Path:
        candidates = [
            root / f"VOC{year}",
            root / "VOCdevkit" / f"VOC{year}",
            root,
        ]
        for candidate in candidates:
            if (candidate / "Annotations").is_dir() and (candidate / "ImageSets" / "Main").is_dir():
                return candidate
        return candidates[0]

    def __len__(self) -> int:
        return len(self.ids)

    def _image_path(self, sample_id: str) -> Path:
        for suffix in (".jpg", ".jpeg", ".png"):
            path = self.image_root / f"{sample_id}{suffix}"
            if path.is_file():
                return path
        return self.image_root / f"{sample_id}.jpg"

    def _parse_annotation(self, sample_id: str) -> tuple[list[list[float]], list[int], tuple[int, int]]:
        ann_path = self.annotation_root / f"{sample_id}.xml"
        tree = ET.parse(ann_path)
        root = tree.getroot()
        size = root.find("size")
        width = int(size.findtext("width", "0")) if size is not None else 0
        height = int(size.findtext("height", "0")) if size is not None else 0
        boxes: list[list[float]] = []
        labels: list[int] = []
        for obj in root.findall("object"):
            difficult = int(obj.findtext("difficult", "0") or 0)
            if difficult == 1:
                continue
            name = obj.findtext("name", "")
            if name not in self.voc_name_to_label:
                continue
            box = obj.find("bndbox")
            if box is None:
                continue
            x1 = float(box.findtext("xmin", "0")) - 1.0
            y1 = float(box.findtext("ymin", "0")) - 1.0
            x2 = float(box.findtext("xmax", "0")) - 1.0
            y2 = float(box.findtext("ymax", "0")) - 1.0
            x1 = max(0.0, min(x1, float(width)))
            y1 = max(0.0, min(y1, float(height)))
            x2 = max(0.0, min(x2, float(width)))
            y2 = max(0.0, min(y2, float(height)))
            if x2 - x1 < self.min_box_size or y2 - y1 < self.min_box_size:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.voc_name_to_label[name])
        return boxes, labels, (height, width)

    def _build_coco(self):
        images = []
        annotations = []
        ann_id = 1
        for image_id, sample_id in enumerate(self.ids, start=1):
            boxes, labels, (height, width) = self._parse_annotation(sample_id)
            images.append(
                {"id": image_id, "file_name": f"{sample_id}.jpg", "height": height, "width": width}
            )
            for box, label in zip(boxes, labels):
                x1, y1, x2, y2 = box
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": label + 1,
                        "bbox": [x1, y1, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
        categories = [{"id": idx + 1, "name": name} for idx, name in enumerate(VOC_CLASSES)]
        dataset = {
            "info": {"description": "Pascal VOC converted to COCO-style evaluation"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        coco = COCO()
        coco.dataset = dataset
        coco.createIndex()
        return coco

    def __getitem__(self, index: int):
        sample_id = self.ids[index]
        image = Image.open(self._image_path(sample_id)).convert("RGB")
        boxes, labels, (height, width) = self._parse_annotation(sample_id)
        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            area_tensor = (boxes_tensor[:, 2] - boxes_tensor[:, 0]).clamp_min(0) * (
                boxes_tensor[:, 3] - boxes_tensor[:, 1]
            ).clamp_min(0)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)
        target: Dict[str, object] = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([index + 1], dtype=torch.int64),
            "area": area_tensor,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
            "sample_id": sample_id,
        }
        return F.to_tensor(image), target
