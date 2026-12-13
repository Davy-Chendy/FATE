import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

KITTI_CLASSES = ("Car", "Pedestrian", "Cyclist")
KITTI_CLASS_TO_IDX = {name: idx for idx, name in enumerate(KITTI_CLASSES)}


def resolve_kitti_split_root(root: str) -> str:
    """Accept either the KITTI root or a split/corruption root."""
    if os.path.isdir(os.path.join(root, "image_2")) and os.path.isdir(os.path.join(root, "label_2")):
        return root
    training_root = os.path.join(root, "training")
    if os.path.isdir(os.path.join(training_root, "image_2")) and os.path.isdir(
        os.path.join(training_root, "label_2")
    ):
        return training_root
    raise FileNotFoundError(f"Cannot find KITTI image_2/label_2 under {root}")


def discover_kittic_conditions(root: str) -> List[str]:
    conditions = []
    if not os.path.isdir(root):
        return conditions
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        if os.path.isdir(os.path.join(path, "image_2")) and os.path.isdir(os.path.join(path, "label_2")):
            conditions.append(name)
    return conditions


def read_split_ids(split_root: str, split: str) -> List[str]:
    split_path = os.path.join(split_root, "ImageSets", f"{split}.txt")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"KITTI split file not found: {split_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    if not ids:
        raise RuntimeError(f"KITTI split is empty: {split_path}")
    return ids


def apply_random_photometric_distortion(
    image: Image.Image,
    strength: float = 0.2,
    hue: float = 0.04,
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


def parse_kitti_label_file(
    label_path: str,
    classes: Sequence[str] = KITTI_CLASSES,
    min_box_size: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    boxes, labels, _, _, _ = parse_kitti_label_file_detailed(label_path, classes, min_box_size)
    return boxes, labels


def parse_kitti_label_file_detailed(
    label_path: str,
    classes: Sequence[str] = KITTI_CLASSES,
    min_box_size: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    boxes = []
    labels = []
    truncations = []
    occlusions = []
    dontcare_boxes = []
    if not os.path.exists(label_path):
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
            torch.zeros((0,), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
            torch.zeros((0, 4), dtype=torch.float32),
        )

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            fields = line.strip().split()
            if len(fields) < 8:
                continue
            cls_name = fields[0]
            x1, y1, x2, y2 = map(float, fields[4:8])
            if x2 - x1 < min_box_size or y2 - y1 < min_box_size:
                continue
            if cls_name == "DontCare":
                dontcare_boxes.append([x1, y1, x2, y2])
                continue
            if cls_name not in class_to_idx:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(class_to_idx[cls_name])
            truncations.append(float(fields[1]))
            occlusions.append(int(float(fields[2])))

    if not boxes:
        boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
        labels_tensor = torch.zeros((0,), dtype=torch.int64)
        trunc_tensor = torch.zeros((0,), dtype=torch.float32)
        occ_tensor = torch.zeros((0,), dtype=torch.int64)
    else:
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        trunc_tensor = torch.tensor(truncations, dtype=torch.float32)
        occ_tensor = torch.tensor(occlusions, dtype=torch.int64)
    dontcare_tensor = (
        torch.tensor(dontcare_boxes, dtype=torch.float32)
        if dontcare_boxes
        else torch.zeros((0, 4), dtype=torch.float32)
    )
    return boxes_tensor, labels_tensor, trunc_tensor, occ_tensor, dontcare_tensor


class KITTIDetectionDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "val",
        classes: Sequence[str] = KITTI_CLASSES,
        random_flip_prob: float = 0.0,
        photometric_prob: float = 0.0,
        photometric_strength: float = 0.2,
        photometric_hue: float = 0.04,
        max_samples: int = 0,
    ):
        self.root = root
        self.split_root = resolve_kitti_split_root(root)
        self.split = split
        self.classes = tuple(classes)
        self.random_flip_prob = random_flip_prob
        self.photometric_prob = photometric_prob
        self.photometric_strength = photometric_strength
        self.photometric_hue = photometric_hue
        self.ids = read_split_ids(self.split_root, split)
        if max_samples > 0:
            self.ids = self.ids[:max_samples]

    def __len__(self) -> int:
        return len(self.ids)

    def _paths_for_id(self, sample_id: str) -> Tuple[str, str]:
        image_path = os.path.join(self.split_root, "image_2", f"{sample_id}.png")
        if not os.path.exists(image_path):
            image_path = os.path.join(self.split_root, "image_2", f"{sample_id}.jpg")
        label_path = os.path.join(self.split_root, "label_2", f"{sample_id}.txt")
        return image_path, label_path

    def get_height_width(self, index: int) -> Tuple[int, int]:
        sample_id = self.ids[index]
        image_path, _ = self._paths_for_id(sample_id)
        with Image.open(image_path) as image:
            width, height = image.size
        return height, width

    def __getitem__(self, index: int):
        sample_id = self.ids[index]
        image_path, label_path = self._paths_for_id(sample_id)
        image = Image.open(image_path).convert("RGB")
        boxes, labels, truncations, occlusions, dontcare_boxes = parse_kitti_label_file_detailed(
            label_path, self.classes
        )
        width, height = image.size

        if self.random_flip_prob > 0.0 and random.random() < self.random_flip_prob:
            image = F.hflip(image)
            if boxes.numel() > 0:
                flipped = boxes.clone()
                flipped[:, 0] = width - boxes[:, 2]
                flipped[:, 2] = width - boxes[:, 0]
                boxes = flipped
            if dontcare_boxes.numel() > 0:
                flipped = dontcare_boxes.clone()
                flipped[:, 0] = width - dontcare_boxes[:, 2]
                flipped[:, 2] = width - dontcare_boxes[:, 0]
                dontcare_boxes = flipped
        if self.photometric_prob > 0.0 and random.random() < self.photometric_prob:
            image = apply_random_photometric_distortion(
                image,
                strength=self.photometric_strength,
                hue=self.photometric_hue,
            )

        image_tensor = F.to_tensor(image)
        area = (boxes[:, 2] - boxes[:, 0]).clamp_min(0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
        target: Dict[str, object] = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(sample_id)], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((boxes.shape[0],), dtype=torch.int64),
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
            "truncation": truncations,
            "occlusion": occlusions,
            "dontcare_boxes": dontcare_boxes,
            "sample_id": sample_id,
        }
        return image_tensor, target


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def move_targets_to_device(targets: List[Dict[str, torch.Tensor]], device: torch.device):
    return [
        {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
        for target in targets
    ]


def subset_without_empty_targets(
    dataset: KITTIDetectionDataset, max_samples: Optional[int] = None
) -> List[int]:
    indices = []
    for idx, sample_id in enumerate(dataset.ids):
        _, label_path = dataset._paths_for_id(sample_id)
        boxes, _ = parse_kitti_label_file(label_path, dataset.classes)
        if boxes.numel() > 0:
            indices.append(idx)
        if max_samples is not None and len(indices) >= max_samples:
            break
    return indices
