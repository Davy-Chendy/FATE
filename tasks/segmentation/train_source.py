"""Full-parameter DINOv3 source training for semantic segmentation."""

import argparse
import glob
import json
import math
import os
import random
from typing import Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

CITYSCAPES_CLASSES = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)

DATASET_DEFAULT_ROOTS = {
    "cityscapes": "data/segment-tta/cityscapes",
    "cityscapes_c": "data/segment-tta/cityscapes-c",
    "acdc": "data/segment-tta/acdc",
    "foggy_zurich": "data/segment-tta/foggy-zurich",
    "bdd100k": "data/segment-tta/bdd100k",
    "wilddash2": "data/segment-tta/wilddash2/public_v2p0",
    "nighttime_driving": "data/nighttime_driving/NighttimeDrivingTest",
    "dark_zurich_kaggle": "data/dark_zurich_kaggle_small",
}
ACDC_CONDITIONS = ("fog", "night", "rain", "snow")
NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)

FOGGY_ZURICH_ID_TO_TRAIN_ID = np.full(256, 255, dtype=np.uint8)
for _label_id, _train_id in (
    (7, 0),
    (8, 1),
    (11, 2),
    (12, 3),
    (13, 4),
    (17, 5),
    (19, 6),
    (20, 7),
    (21, 8),
    (22, 9),
    (23, 10),
    (24, 11),
    (25, 12),
    (26, 13),
    (27, 14),
    (28, 15),
    (31, 16),
    (32, 17),
    (33, 18),
):
    FOGGY_ZURICH_ID_TO_TRAIN_ID[_label_id] = _train_id

WILDDASH2_CATEGORY_ID_TO_TRAIN_ID = np.full(256, 255, dtype=np.uint8)
for _label_id, _train_id in (
    (7, 0),  # road
    (8, 1),  # sidewalk
    (11, 2),  # building
    (12, 3),  # wall
    (13, 4),  # fence
    (17, 5),  # pole
    (46, 5),  # utility pole
    (19, 6),  # traffic light
    (20, 7),  # traffic sign front
    (53, 7),  # traffic sign any
    (54, 7),  # traffic sign back
    (21, 8),  # vegetation
    (22, 9),  # terrain
    (23, 10),  # sky
    (24, 11),  # person
    (25, 12),  # rider
    (47, 12),  # motorcyclist
    (48, 12),  # bicyclist
    (49, 12),  # other rider
    (26, 13),  # car
    (34, 13),  # pickup
    (35, 13),  # van
    (27, 14),  # truck
    (28, 15),  # bus
    (31, 16),  # on rails / train
    (32, 17),  # motorcycle
    (33, 18),  # bicycle
):
    WILDDASH2_CATEGORY_ID_TO_TRAIN_ID[_label_id] = _train_id


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def count_parameters(params: Iterable[torch.nn.Parameter]) -> int:
    return sum(p.numel() for p in params)


def build_scheduler(
    optimizer,
    total_steps: int,
    warmup_fraction: float,
    warmup_iters: int = 0,
    warmup_ratio: float = 1e-6,
):
    warmup_steps = warmup_iters if warmup_iters > 0 else int(total_steps * warmup_fraction)

    def lr_lambda(step):
        if step < warmup_steps:
            alpha = float(step) / float(max(1, warmup_steps))
            return warmup_ratio + (1.0 - warmup_ratio) * alpha
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def collect_backbone_trainable_params(backbone: nn.Module, trainable_scope: str):
    if trainable_scope == "full":
        backbone.requires_grad_(True)
        named_params = list(backbone.named_parameters())
        return [p for _, p in named_params], [name for name, _ in named_params]

    if trainable_scope != "head_norm":
        raise ValueError(f"Unknown trainable_scope: {trainable_scope}")

    backbone.requires_grad_(False)
    params = []
    names = []
    for module_name, module in backbone.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in ("weight", "bias"):
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)

    if not params:
        raise RuntimeError("No normalization parameters found for trainable_scope=head_norm")
    return params, names


def _resize_pair(image: Image.Image, mask: Image.Image, size_hw: Tuple[int, int]):
    height, width = size_hw
    image = image.resize((width, height), Image.BICUBIC)
    mask = mask.resize((width, height), Image.NEAREST)
    return image, mask


def _pad_pair(image: Image.Image, mask: Image.Image, size_hw: Tuple[int, int], ignore_index: int):
    target_h, target_w = size_hw
    width, height = image.size
    padded_w = max(width, target_w)
    padded_h = max(height, target_h)
    if padded_w == width and padded_h == height:
        return image, mask
    padded_image = Image.new("RGB", (padded_w, padded_h), (0, 0, 0))
    padded_mask = Image.new("L", (padded_w, padded_h), ignore_index)
    padded_image.paste(image, (0, 0))
    padded_mask.paste(mask, (0, 0))
    return padded_image, padded_mask


def _random_crop_pair(image: Image.Image, mask: Image.Image, size_hw: Tuple[int, int]):
    crop_h, crop_w = size_hw
    width, height = image.size
    left = random.randint(0, max(0, width - crop_w))
    top = random.randint(0, max(0, height - crop_h))
    box = (left, top, left + crop_w, top + crop_h)
    return image.crop(box), mask.crop(box)


def _random_crop_pair_with_cat_max_ratio(
    image: Image.Image,
    mask: Image.Image,
    size_hw: Tuple[int, int],
    ignore_index: int,
    cat_max_ratio: float,
    max_retry: int = 10,
):
    if cat_max_ratio <= 0.0 or cat_max_ratio >= 1.0:
        return _random_crop_pair(image, mask, size_hw)

    crop = _random_crop_pair(image, mask, size_hw)
    for _ in range(max_retry):
        candidate = _random_crop_pair(image, mask, size_hw)
        mask_array = np.asarray(candidate[1], dtype=np.int64)
        labels, counts = np.unique(mask_array, return_counts=True)
        valid_counts = counts[labels != ignore_index]
        if valid_counts.size == 0 or valid_counts.max() / valid_counts.sum() < cat_max_ratio:
            return candidate
        crop = candidate
    return crop


def _center_crop_pair(image: Image.Image, mask: Image.Image, size_hw: Tuple[int, int]):
    crop_h, crop_w = size_hw
    width, height = image.size
    left = max(0, (width - crop_w) // 2)
    top = max(0, (height - crop_h) // 2)
    box = (left, top, left + crop_w, top + crop_h)
    return image.crop(box), mask.crop(box)


def _maybe_color_jitter(image: Image.Image, strength: float):
    if strength <= 0.0:
        return image
    for enhancer_cls in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        if random.random() < 0.5:
            factor = 1.0 + random.uniform(-strength, strength)
            image = enhancer_cls(image).enhance(factor)
    return image


def normalize_image(image: Image.Image, mean: Sequence[float], std: Sequence[float]):
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


class SegmentationPairDataset(Dataset):
    def __init__(
        self,
        dataset: str,
        root: str,
        split: str,
        crop_size: Tuple[int, int],
        resize_size: Tuple[int, int],
        is_train: bool,
        acdc_condition: str = "fog",
        scale_range: Tuple[float, float] = (0.5, 2.0),
        random_flip_prob: float = 0.5,
        color_jitter: float = 0.0,
        ignore_index: int = 255,
        cat_max_ratio: float = 0.75,
        eval_resize: bool = True,
        max_samples: int = 0,
    ):
        self.dataset = dataset
        self.root = root
        self.split = split
        self.crop_size = crop_size
        self.resize_size = resize_size
        self.is_train = is_train
        self.scale_range = scale_range
        self.random_flip_prob = random_flip_prob
        self.color_jitter = color_jitter
        self.ignore_index = ignore_index
        self.cat_max_ratio = cat_max_ratio
        self.eval_resize = eval_resize
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.samples = self._discover_samples(acdc_condition)
        if max_samples > 0:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise FileNotFoundError(f"No {dataset} {split} image/mask pairs found under {root}")

    def _discover_samples(self, acdc_condition: str):
        if self.dataset == "cityscapes":
            return self._discover_cityscapes()
        if self.dataset == "acdc":
            return self._discover_acdc(acdc_condition)
        if self.dataset == "foggy_zurich":
            return self._discover_foggy_zurich()
        if self.dataset == "bdd100k":
            return self._discover_bdd100k()
        if self.dataset == "wilddash2":
            return self._discover_wilddash2()
        if self.dataset == "nighttime_driving":
            return self._discover_nighttime_driving()
        if self.dataset == "dark_zurich_kaggle":
            return self._discover_dark_zurich_kaggle()
        raise ValueError(f"Unknown dataset: {self.dataset}")

    def _discover_cityscapes(self):
        img_root = os.path.join(self.root, "leftImg8bit", self.split)
        ann_root = os.path.join(self.root, "gtFine", self.split)
        image_paths = sorted(glob.glob(os.path.join(img_root, "**", "*_leftImg8bit.png"), recursive=True))
        samples = []
        for image_path in image_paths:
            rel = os.path.relpath(image_path, img_root)
            mask_rel = rel.replace("_leftImg8bit.png", "_gtFine_labelTrainIds.png")
            mask_path = os.path.join(ann_root, mask_rel)
            if os.path.exists(mask_path):
                samples.append((image_path, mask_path))
        return samples

    def _discover_wilddash2(self):
        if self.split not in ("train", "training", "val", "validation", "all"):
            raise ValueError("WildDash2 split must be one of train/training/val/validation/all")

        split_files = []
        if self.split in ("train", "training", "all"):
            split_files.append(os.path.join(self.root, "random_split", "training.txt"))
        if self.split in ("val", "validation", "all"):
            split_files.append(os.path.join(self.root, "random_split", "validation.txt"))

        keys = []
        for split_file in split_files:
            with open(split_file, "r", encoding="utf-8") as handle:
                keys.extend(line.strip() for line in handle if line.strip())

        with open(os.path.join(self.root, "panoptic.json"), "r", encoding="utf-8") as handle:
            panoptic = json.load(handle)
        annotations = {
            os.path.splitext(annotation["file_name"])[0]: annotation
            for annotation in panoptic["annotations"]
        }

        samples = []
        for key in keys:
            image_path = os.path.join(self.root, "anonymized", f"{key}.jpg")
            if not os.path.isfile(image_path):
                image_path = os.path.join(self.root, "images", f"{key}.jpg")
            mask_path = os.path.join(self.root, "panoptic", f"{key}.png")
            annotation = annotations.get(key)
            if not os.path.isfile(image_path) or not os.path.isfile(mask_path) or annotation is None:
                continue
            segment_ids = []
            train_ids = []
            for segment in annotation["segments_info"]:
                train_id = int(WILDDASH2_CATEGORY_ID_TO_TRAIN_ID[int(segment["category_id"])])
                if train_id == self.ignore_index:
                    continue
                segment_ids.append(int(segment["id"]))
                train_ids.append(train_id)
            if segment_ids:
                order = np.argsort(np.asarray(segment_ids, dtype=np.uint32))
                segment_ids = np.asarray(segment_ids, dtype=np.uint32)[order]
                train_ids = np.asarray(train_ids, dtype=np.uint8)[order]
            else:
                segment_ids = np.asarray([], dtype=np.uint32)
                train_ids = np.asarray([], dtype=np.uint8)
            samples.append((image_path, mask_path, "wilddash2_panoptic", segment_ids, train_ids))
        return samples

    def _discover_acdc(self, acdc_condition: str):
        conditions = ACDC_CONDITIONS if acdc_condition == "all" else (acdc_condition,)
        samples = []
        for condition in conditions:
            if condition not in ACDC_CONDITIONS:
                raise ValueError(f"Unknown ACDC condition: {condition}")
            img_root = os.path.join(self.root, "rgb_anon", condition, self.split)
            ann_root = os.path.join(self.root, "gt", condition, self.split)
            image_paths = sorted(glob.glob(os.path.join(img_root, "**", "*_rgb_anon.png"), recursive=True))
            for image_path in image_paths:
                rel = os.path.relpath(image_path, img_root)
                mask_rel = rel.replace("_rgb_anon.png", "_gt_labelTrainIds.png")
                mask_path = os.path.join(ann_root, mask_rel)
                if os.path.exists(mask_path):
                    samples.append((image_path, mask_path))
        return samples

    def _discover_foggy_zurich(self):
        image_root = os.path.join(self.root, "RGB")
        list_path = os.path.join(self.root, "lists_file_names", "RGB_testv2_filenames.txt")
        if os.path.isfile(list_path):
            with open(list_path, "r", encoding="utf-8") as handle:
                image_paths = [os.path.join(self.root, line.strip()) for line in handle if line.strip()]
        else:
            image_paths = sorted(glob.glob(os.path.join(image_root, "**", "*.png"), recursive=True))

        samples = []
        for image_path in image_paths:
            if not os.path.isfile(image_path):
                continue
            rel = os.path.relpath(image_path, image_root)
            train_id_path = os.path.join(self.root, "gt_labelTrainIds", rel)
            label_id_path = os.path.join(self.root, "gt_labelIds", rel)
            if os.path.isfile(train_id_path):
                samples.append((image_path, train_id_path, "train_ids"))
            elif os.path.isfile(label_id_path):
                samples.append((image_path, label_id_path, "label_ids"))
        return samples

    def _discover_bdd100k(self):
        image_roots = [
            os.path.join(self.root, "images", "10k", self.split),
            os.path.join(self.root, "images", "100k", self.split),
            os.path.join(self.root, "images", self.split),
        ]
        ann_roots = [
            os.path.join(self.root, "labels", "sem_seg", "masks", self.split),
            os.path.join(self.root, "labels", "sem_seg", self.split),
            os.path.join(self.root, "sem_seg", "masks", self.split),
        ]
        image_root = next((path for path in image_roots if os.path.isdir(path)), image_roots[0])
        ann_root = next((path for path in ann_roots if os.path.isdir(path)), ann_roots[0])
        image_paths = sorted(
            glob.glob(os.path.join(image_root, "**", "*.jpg"), recursive=True)
            + glob.glob(os.path.join(image_root, "**", "*.png"), recursive=True)
        )
        samples = []
        for image_path in image_paths:
            rel = os.path.relpath(image_path, image_root)
            mask_rel = os.path.splitext(rel)[0] + ".png"
            mask_path = os.path.join(ann_root, mask_rel)
            if os.path.exists(mask_path):
                samples.append((image_path, mask_path))
        return samples

    def _discover_nighttime_driving(self):
        image_root = os.path.join(self.root, "leftImg8bit", self.split, "night")
        ann_root = os.path.join(self.root, "gtCoarse_daytime_trainvaltest", self.split, "night")
        image_paths = sorted(glob.glob(os.path.join(image_root, "*_leftImg8bit.png")))
        samples = []
        for image_path in image_paths:
            mask_name = os.path.basename(image_path).replace(
                "_leftImg8bit.png",
                "_gtCoarse_labelTrainIds.png",
            )
            mask_path = os.path.join(ann_root, mask_name)
            if os.path.exists(mask_path):
                samples.append((image_path, mask_path))
        return samples

    def _discover_dark_zurich_kaggle(self):
        candidate_roots = [
            os.path.join(self.root, "colormaps", "colormaps-20240815T085009Z-001", "colormaps"),
            os.path.join(
                self.root,
                "colormaps-20240815T085009Z-001",
                "colormaps-20240815T085009Z-001",
                "colormaps",
            ),
        ]
        base_root = next((path for path in candidate_roots if os.path.isdir(path)), candidate_roots[0])
        image_roots = [
            os.path.join(base_root, "night", "images"),
            os.path.join(base_root, "night", "night_images"),
        ]
        ann_roots = [
            os.path.join(base_root, "night", "labels"),
            os.path.join(base_root, "labels"),
        ]
        image_root = next((path for path in image_roots if os.path.isdir(path)), image_roots[0])
        ann_root = next((path for path in ann_roots if os.path.isdir(path)), ann_roots[0])
        image_paths = sorted(glob.glob(os.path.join(image_root, "*_rgb_anon.png")))
        samples = []
        for image_path in image_paths:
            mask_name = os.path.basename(image_path).replace("_rgb_anon.png", "_gt_labelIds.png")
            mask_path = os.path.join(ann_root, mask_name)
            if os.path.exists(mask_path):
                samples.append((image_path, mask_path, "label_ids"))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path, mask_path = sample[:2]
        mask_encoding = sample[2] if len(sample) > 2 else "train_ids"
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)
        if mask_encoding == "label_ids":
            mask = Image.fromarray(FOGGY_ZURICH_ID_TO_TRAIN_ID[np.asarray(mask, dtype=np.uint8)])
        elif mask_encoding == "wilddash2_panoptic":
            segment_ids, train_ids = sample[3], sample[4]
            panoptic_rgb = np.asarray(mask.convert("RGB"), dtype=np.uint32)
            panoptic_ids = (
                panoptic_rgb[:, :, 0] + panoptic_rgb[:, :, 1] * 256 + panoptic_rgb[:, :, 2] * 256 * 256
            )
            mask_array = np.full(panoptic_ids.shape, self.ignore_index, dtype=np.uint8)
            if len(segment_ids) > 0:
                positions = np.searchsorted(segment_ids, panoptic_ids)
                valid = positions < len(segment_ids)
                clipped = np.minimum(positions, max(0, len(segment_ids) - 1))
                matched = valid & (segment_ids[clipped] == panoptic_ids)
                mask_array[matched] = train_ids[positions[matched]]
            mask = Image.fromarray(mask_array)

        if self.is_train:
            if self.scale_range[0] != 1.0 or self.scale_range[1] != 1.0:
                ratio = random.uniform(self.scale_range[0], self.scale_range[1])
                width, height = image.size
                scaled_size = (max(1, int(round(height * ratio))), max(1, int(round(width * ratio))))
                image, mask = _resize_pair(image, mask, scaled_size)
            if random.random() < self.random_flip_prob:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            image = _maybe_color_jitter(image, self.color_jitter)
            image, mask = _pad_pair(image, mask, self.crop_size, self.ignore_index)
            image, mask = _random_crop_pair_with_cat_max_ratio(
                image,
                mask,
                self.crop_size,
                self.ignore_index,
                self.cat_max_ratio,
            )
        elif self.eval_resize:
            image, mask = _resize_pair(image, mask, self.resize_size)

        image_tensor = normalize_image(image, self.mean, self.std)
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        return image_tensor, mask_tensor


class PatchLinearSegmentationHead(nn.Module):
    def __init__(self, in_channels: Sequence[int], num_classes: int, dropout: float = 0.1):
        super().__init__()
        channels = sum(in_channels)
        self.dropout = nn.Dropout2d(dropout)
        self.norm = nn.BatchNorm2d(channels)
        self.classifier = nn.Conv2d(channels, num_classes, kernel_size=1)
        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.classifier.bias, 0.0)

    def forward(self, features: Sequence[torch.Tensor]):
        target_size = features[0].shape[-2:]
        resized = [
            F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            if feat.shape[-2:] != target_size
            else feat
            for feat in features
        ]
        x = torch.cat(resized, dim=1)
        x = self.dropout(x)
        x = self.norm(x)
        return self.classifier(x)


def _resolve_group_count(channels: int, requested_groups: int):
    groups = min(max(1, requested_groups), channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class PatchMLPGNSegmentationHead(nn.Module):
    def __init__(
        self,
        in_channels: Sequence[int],
        num_classes: int,
        dropout: float = 0.1,
        hidden_channels: int = 256,
        norm_groups: int = 32,
    ):
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Conv2d(channels, hidden_channels, kernel_size=1) for channels in in_channels]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels * len(in_channels), hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_resolve_group_count(hidden_channels, norm_groups), hidden_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=1)
        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.classifier.bias, 0.0)

    def forward(self, features: Sequence[torch.Tensor]):
        target_size = features[0].shape[-2:]
        projected = []
        for feat, projection in zip(features, self.projections):
            x = projection(feat)
            if x.shape[-2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            projected.append(x)
        x = torch.cat(projected, dim=1)
        x = self.fuse(x)
        return self.classifier(x)


def build_segmentation_head(
    head_type: str,
    in_channels: Sequence[int],
    num_classes: int,
    dropout: float,
    hidden_channels: int,
    norm_groups: int,
):
    if head_type in ("linear_bn", "PatchLinearSegmentationHead"):
        return PatchLinearSegmentationHead(in_channels, num_classes=num_classes, dropout=dropout)
    if head_type in ("mlp_gn", "PatchMLPGNSegmentationHead"):
        return PatchMLPGNSegmentationHead(
            in_channels,
            num_classes=num_classes,
            dropout=dropout,
            hidden_channels=hidden_channels,
            norm_groups=norm_groups,
        )
    raise ValueError(f"Unknown segmentation head type: {head_type}")


def get_backbone_out_indices(backbone: nn.Module, layer_set: str):
    n_blocks = getattr(backbone, "n_blocks", None)
    if n_blocks is None and hasattr(backbone, "blocks"):
        n_blocks = len(backbone.blocks)
    if n_blocks is None:
        raise AttributeError("Cannot infer number of DINOv3 backbone blocks")

    if layer_set == "last":
        out_indices = [n_blocks - 1]
    elif layer_set == "four_last":
        out_indices = list(range(n_blocks - 4, n_blocks))
    elif layer_set == "four_even":
        if n_blocks == 24:
            out_indices = [4, 11, 17, 23]
        else:
            out_indices = [i * (n_blocks // 4) - 1 for i in range(1, 5)]
    else:
        raise ValueError(f"Unknown backbone_out_layers: {layer_set}")

    if any(index < 0 or index >= n_blocks for index in out_indices):
        raise ValueError(f"Invalid backbone layer indices {out_indices} for n_blocks={n_blocks}")
    return out_indices


class DinoV3SegmentationModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        backbone_out_layers: str,
        head_dropout: float,
        head_type: str = "linear_bn",
        head_hidden_channels: int = 256,
        head_norm_groups: int = 32,
    ):
        super().__init__()
        self.backbone = backbone
        self.out_indices = get_backbone_out_indices(backbone, backbone_out_layers)
        embed_dim = getattr(backbone, "embed_dim", 768)
        self.head_type = head_type
        self.seg_head = build_segmentation_head(
            head_type,
            [embed_dim] * len(self.out_indices),
            num_classes=num_classes,
            dropout=head_dropout,
            hidden_channels=head_hidden_channels,
            norm_groups=head_norm_groups,
        )

    def forward(self, images: torch.Tensor):
        features = self.backbone.get_intermediate_layers(
            images,
            n=self.out_indices,
            reshape=True,
            return_class_token=False,
            norm=True,
        )
        logits = self.seg_head(features)
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


def segmentation_metrics_from_logits(logits, masks, num_classes: int, ignore_index: int):
    preds = logits.argmax(dim=1)
    valid = masks != ignore_index
    if valid.sum() == 0:
        device = logits.device
        zeros = torch.zeros(num_classes, device=device)
        return zeros, zeros, zeros
    preds = preds[valid]
    labels = masks[valid]
    intersect = preds[preds == labels]
    area_intersect = torch.bincount(intersect, minlength=num_classes).float()
    area_pred = torch.bincount(preds, minlength=num_classes).float()
    area_label = torch.bincount(labels, minlength=num_classes).float()
    return area_intersect, area_pred, area_label


def finalize_metrics(area_intersect, area_pred, area_label):
    area_union = area_pred + area_label - area_intersect
    valid = area_union > 0
    iou = area_intersect / area_union.clamp_min(1.0)
    acc = area_intersect.sum() / area_label.sum().clamp_min(1.0)
    miou = iou[valid].mean() if valid.any() else torch.zeros((), device=iou.device)
    return {
        "mIoU": miou.item() * 100.0,
        "pixel_acc": acc.item() * 100.0,
        "per_class_iou": (iou * 100.0).detach().cpu().tolist(),
    }


def _slide_starts(length: int, crop: int, stride: int):
    if length <= crop:
        return [0]
    starts = list(range(0, length - crop + 1, stride))
    last = length - crop
    if starts[-1] != last:
        starts.append(last)
    return starts


@torch.no_grad()
def sliding_window_predict(
    model,
    image: torch.Tensor,
    num_classes: int,
    crop_size: Tuple[int, int],
    stride: Tuple[int, int],
):
    if image.size(0) != 1:
        raise ValueError("Sliding-window evaluation expects eval batch size 1")
    crop_h, crop_w = crop_size
    stride_h, stride_w = stride
    _, _, height, width = image.shape
    scores = torch.zeros((1, num_classes, height, width), device=image.device, dtype=torch.float32)
    counts = torch.zeros((1, 1, height, width), device=image.device, dtype=torch.float32)

    for top in _slide_starts(height, crop_h, stride_h):
        for left in _slide_starts(width, crop_w, stride_w):
            bottom = min(top + crop_h, height)
            right = min(left + crop_w, width)
            crop = image[:, :, top:bottom, left:right]
            valid_h, valid_w = crop.shape[-2:]
            pad_h = crop_h - valid_h
            pad_w = crop_w - valid_w
            if pad_h > 0 or pad_w > 0:
                crop = F.pad(crop, (0, pad_w, 0, pad_h), value=0.0)
            crop_scores = model(crop).softmax(dim=1)[:, :, :valid_h, :valid_w]
            scores[:, :, top:bottom, left:right] += crop_scores
            counts[:, :, top:bottom, left:right] += 1.0

    return scores / counts.clamp_min(1.0)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: str,
    num_classes: int,
    ignore_index: int,
    max_batches: int = 0,
    eval_mode: str = "slide",
    crop_size: Tuple[int, int] = (512, 512),
    stride: Tuple[int, int] = (384, 384),
):
    model.eval()
    area_intersect = torch.zeros(num_classes, device=device)
    area_pred = torch.zeros(num_classes, device=device)
    area_label = torch.zeros(num_classes, device=device)
    for batch_idx, (images, masks) in enumerate(tqdm(loader, desc="Eval", leave=False), start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if eval_mode == "slide":
            logits = sliding_window_predict(model, images, num_classes, crop_size, stride)
        elif eval_mode == "resize":
            logits = model(images)
        else:
            raise ValueError(f"Unknown eval mode: {eval_mode}")
        batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
            logits,
            masks,
            num_classes,
            ignore_index,
        )
        area_intersect += batch_intersect
        area_pred += batch_pred
        area_label += batch_label
    return finalize_metrics(area_intersect, area_pred, area_label)


def build_checkpoint(
    epoch,
    global_step,
    model,
    args,
    metrics,
    best_miou,
    trainable_param_names,
    optimizer=None,
    scheduler=None,
):
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "backbone": model.backbone.state_dict(),
        "seg_head": model.seg_head.state_dict(),
        "head_type": args.head_type,
        "head_hidden_channels": args.head_hidden_channels,
        "head_norm_groups": args.head_norm_groups,
        "num_classes": args.num_classes,
        "classes": CITYSCAPES_CLASSES,
        "metrics": metrics,
        "best_miou": best_miou,
        "trainable_scope": args.trainable_scope,
        "trainable_param_names": trainable_param_names,
        "backbone_out_layers": args.backbone_out_layers,
        "args": vars(args),
    }
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    return checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Full fine-tuning for DINOv3 semantic segmentation.")
    parser.add_argument(
        "--dataset",
        default="cityscapes",
        choices=["cityscapes", "acdc", "bdd100k", "wilddash2", "nighttime_driving", "dark_zurich_kaggle"],
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument(
        "--val-dataset",
        default=None,
        choices=["cityscapes", "acdc", "bdd100k", "wilddash2", "nighttime_driving", "dark_zurich_kaggle"],
    )
    parser.add_argument("--val-data-root", default=None)
    parser.add_argument("--val-split", default="val")
    parser.add_argument(
        "--acdc-condition", default="fog", help="fog/night/rain/snow/all; used when dataset=acdc"
    )
    parser.add_argument("--val-acdc-condition", default=None, help="defaults to --acdc-condition")
    parser.add_argument("--dinov3-repo", default="external/dinov3")
    parser.add_argument("--model-name", default="dinov3_vitb16")
    parser.add_argument("--weights", default="checkpoints/pretrained/dinov3_vitb16_pretrain.pth")
    parser.add_argument("--output-dir", default="checkpoints/runs/full_dinov3_segmentation")
    parser.add_argument("--crop-size", nargs=2, type=int, default=[512, 512], metavar=("H", "W"))
    parser.add_argument("--eval-size", nargs=2, type=int, default=None, metavar=("H", "W"))
    parser.add_argument("--eval-stride", nargs=2, type=int, default=None, metavar=("H", "W"))
    parser.add_argument("--eval-mode", default="slide", choices=["slide", "resize"])
    parser.add_argument("--scale-range", nargs=2, type=float, default=[0.5, 2.0], metavar=("MIN", "MAX"))
    parser.add_argument("--random-flip-prob", type=float, default=0.5)
    parser.add_argument("--cat-max-ratio", type=float, default=0.75)
    parser.add_argument("--color-jitter", type=float, default=0.0)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument(
        "--backbone-out-layers", default="four_even", choices=["last", "four_last", "four_even"]
    )
    parser.add_argument("--head-type", default="linear_bn", choices=["linear_bn", "mlp_gn"])
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--head-hidden-channels", type=int, default=256)
    parser.add_argument("--head-norm-groups", type=int, default=32)
    parser.add_argument("--num-classes", type=int, default=19)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--max-iters",
        type=int,
        default=40000,
        help="optimizer steps to run, matching DINOv3 segmentation configs; set <=0 to use --epochs",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=5000,
        help="run validation and save a checkpoint every N optimizer steps in --max-iters mode",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr-backbone", type=float, default=6e-5)
    parser.add_argument("--lr-head", type=float, default=6e-4)
    parser.add_argument("--trainable-scope", default="full", choices=["full", "head_norm"])
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--warmup-iters", type=int, default=1500)
    parser.add_argument("--warmup-ratio", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--keep-last", type=int, default=5)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def resolve_data_root(dataset: str, root: str):
    return root or DATASET_DEFAULT_ROOTS[dataset]


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    args.data_root = resolve_data_root(args.dataset, args.data_root)
    args.val_dataset = args.val_dataset or args.dataset
    if args.val_data_root is None:
        args.val_data_root = (
            args.data_root
            if args.val_dataset == args.dataset
            else resolve_data_root(args.val_dataset, None)
        )
    else:
        args.val_data_root = resolve_data_root(args.val_dataset, args.val_data_root)
    args.val_acdc_condition = args.val_acdc_condition or args.acdc_condition
    crop_size = tuple(args.crop_size)
    eval_size = tuple(args.eval_size or args.crop_size)
    eval_stride = tuple(args.eval_stride or [max(1, eval_size[0] * 3 // 4), max(1, eval_size[1] * 3 // 4)])
    scale_range = tuple(args.scale_range)

    if crop_size[0] % 16 != 0 or crop_size[1] % 16 != 0:
        raise ValueError("--crop-size must be divisible by the DINOv3 patch size 16")
    if eval_size[0] % 16 != 0 or eval_size[1] % 16 != 0:
        raise ValueError("--eval-size must be divisible by the DINOv3 patch size 16")
    if eval_stride[0] <= 0 or eval_stride[1] <= 0:
        raise ValueError("--eval-stride values must be positive")
    if args.eval_mode == "slide" and args.eval_batch_size != 1:
        raise ValueError("--eval-batch-size must be 1 when --eval-mode=slide")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading backbone: {args.model_name}")
    backbone = torch.hub.load(
        args.dinov3_repo,
        args.model_name,
        source="local",
        weights=args.weights,
        drop_path_rate=args.drop_path_rate,
    ).to(device)
    model = DinoV3SegmentationModel(
        backbone,
        num_classes=args.num_classes,
        backbone_out_layers=args.backbone_out_layers,
        head_dropout=args.head_dropout,
        head_type=args.head_type,
        head_hidden_channels=args.head_hidden_channels,
        head_norm_groups=args.head_norm_groups,
    ).to(device)

    backbone_trainable_params, backbone_trainable_names = collect_backbone_trainable_params(
        model.backbone,
        args.trainable_scope,
    )
    head_trainable_params = list(model.seg_head.parameters())
    head_trainable_names = [f"seg_head.{name}" for name, _ in model.seg_head.named_parameters()]
    trainable_params = backbone_trainable_params + head_trainable_params
    trainable_param_names = backbone_trainable_names + head_trainable_names

    print(f"Trainable scope: {args.trainable_scope}")
    print(f"Backbone output layers: {model.out_indices}")
    print(
        f"Segmentation head: {args.head_type} | dropout={args.head_dropout} | "
        f"hidden={args.head_hidden_channels} | groups={args.head_norm_groups}"
    )
    print(
        "Trainable backbone tensors: "
        f"{len(backbone_trainable_params)} ({count_parameters(backbone_trainable_params):,} params)"
    )
    print(
        "Trainable head tensors: "
        f"{len(head_trainable_params)} ({count_parameters(head_trainable_params):,} params)"
    )

    train_dataset = SegmentationPairDataset(
        dataset=args.dataset,
        root=args.data_root,
        split=args.train_split,
        crop_size=crop_size,
        resize_size=eval_size,
        is_train=True,
        acdc_condition=args.acdc_condition,
        scale_range=scale_range,
        random_flip_prob=args.random_flip_prob,
        color_jitter=args.color_jitter,
        ignore_index=args.ignore_index,
        cat_max_ratio=args.cat_max_ratio,
    )
    val_dataset = SegmentationPairDataset(
        dataset=args.val_dataset,
        root=args.val_data_root,
        split=args.val_split,
        crop_size=crop_size,
        resize_size=eval_size,
        is_train=False,
        acdc_condition=args.val_acdc_condition,
        scale_range=scale_range,
        random_flip_prob=0.0,
        color_jitter=0.0,
        ignore_index=args.ignore_index,
        cat_max_ratio=1.0,
        eval_resize=(args.eval_mode == "resize"),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_trainable_params, "lr": args.lr_backbone},
            {"params": head_trainable_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    effective_steps_per_epoch = args.max_train_batches if args.max_train_batches > 0 else len(train_loader)
    if effective_steps_per_epoch <= 0:
        raise RuntimeError("Training dataloader has no batches")
    if args.max_iters > 0:
        total_steps = args.max_iters
        eval_every = args.eval_every
        training_mode = "max_iters"
    else:
        total_steps = effective_steps_per_epoch * args.epochs
        eval_every = effective_steps_per_epoch
        training_mode = "epochs"
    if total_steps <= 0:
        raise ValueError("Training length must be positive; set --max-iters > 0 or --epochs > 0")
    if eval_every <= 0:
        raise ValueError("--eval-every must be positive")
    scheduler = build_scheduler(
        optimizer,
        total_steps,
        args.warmup_fraction,
        args.warmup_iters,
        args.warmup_ratio,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    start_epoch = 0
    global_step = 0
    best_miou = -1.0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        model.backbone.load_state_dict(checkpoint["backbone"], strict=True)
        model.seg_head.load_state_dict(checkpoint["seg_head"], strict=True)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", checkpoint.get("step", 0))
        best_miou = checkpoint.get("best_miou", checkpoint.get("metrics", {}).get("mIoU", -1.0))
        print(f"Resumed from {args.resume} at step {global_step} (epoch {start_epoch})")

    scope_suffix = "" if args.trainable_scope == "full" else f"_{args.trainable_scope}"
    length_suffix = f"it{args.max_iters}" if args.max_iters > 0 else f"ep{args.epochs}"
    run_id = (
        f"{args.dataset}_{args.head_type}_drop{args.drop_path_rate}_crop{crop_size[0]}x{crop_size[1]}"
        f"_{length_suffix}_seed{args.seed}{scope_suffix}"
    )
    best_path = os.path.join(args.output_dir, f"best_{run_id}.pth")
    config_path = os.path.join(args.output_dir, f"config_{run_id}.json")
    write_json(
        config_path,
        {
            "args": vars(args),
            "run_id": run_id,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "classes": CITYSCAPES_CLASSES,
            "trainable_param_names": trainable_param_names,
            "training_mode": training_mode,
            "total_steps": total_steps,
            "effective_steps_per_epoch": effective_steps_per_epoch,
            "eval_every": eval_every,
        },
    )
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Val samples: {len(val_dataset):,}")
    print(f"Training mode: {training_mode} | total_steps: {total_steps:,} | eval_every: {eval_every:,}")
    print(f"Effective steps per data pass: {effective_steps_per_epoch:,}")
    print(f"Eval mode: {args.eval_mode} | crop: {eval_size} | stride: {eval_stride}")
    print(f"Run id: {run_id}")

    train_iter = iter(train_loader)
    loader_epoch = global_step // effective_steps_per_epoch
    steps_in_loader_epoch = global_step % effective_steps_per_epoch
    total_loss = 0.0
    total_pixels = 0
    total_correct = 0
    window_steps = 0
    pbar = tqdm(total=total_steps, initial=global_step, desc="Train")
    current_epoch = start_epoch
    while global_step < total_steps:
        if steps_in_loader_epoch >= effective_steps_per_epoch:
            loader_epoch += 1
            steps_in_loader_epoch = 0
            train_iter = iter(train_loader)
        try:
            images, masks = next(train_iter)
        except StopIteration:
            loader_epoch += 1
            steps_in_loader_epoch = 0
            train_iter = iter(train_loader)
            images, masks = next(train_iter)

        steps_in_loader_epoch += 1
        current_epoch = loader_epoch + 1
        model.train()

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1

        with torch.no_grad():
            valid = masks != args.ignore_index
            preds = logits.argmax(dim=1)
            total_correct += (preds[valid] == masks[valid]).sum().item()
            total_pixels += valid.sum().item()

        total_loss += loss.item()
        window_steps += 1
        pbar.update(1)
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            pix_acc=f"{100.0 * total_correct / max(1, total_pixels):.2f}",
            lr_bb=f"{optimizer.param_groups[0]['lr']:.2e}",
            lr_head=f"{optimizer.param_groups[1]['lr']:.2e}",
        )

        should_eval = (global_step % eval_every == 0) or (global_step == total_steps)
        if should_eval:
            avg_loss = total_loss / max(1, window_steps)
            train_pixel_acc = 100.0 * total_correct / max(1, total_pixels)
            metrics = evaluate(
                model,
                val_loader,
                device,
                args.num_classes,
                args.ignore_index,
                max_batches=args.max_val_batches,
                eval_mode=args.eval_mode,
                crop_size=eval_size,
                stride=eval_stride,
            )
            metrics.update(
                {
                    "epoch": current_epoch,
                    "global_step": global_step,
                    "train_loss": avg_loss,
                    "train_pixel_acc": train_pixel_acc,
                    "training_mode": training_mode,
                }
            )
            epoch_float = global_step / float(effective_steps_per_epoch)
            print(
                f"Step {global_step:06d}/{total_steps:06d} | epoch~{epoch_float:.2f} | "
                f"loss {avg_loss:.4f} | train_pix {train_pixel_acc:.2f} | "
                f"val_mIoU {metrics['mIoU']:.2f} | val_pix {metrics['pixel_acc']:.2f}"
            )

            if metrics["mIoU"] > best_miou:
                best_miou = metrics["mIoU"]
                torch.save(
                    build_checkpoint(
                        current_epoch,
                        global_step,
                        model,
                        args,
                        metrics,
                        best_miou,
                        trainable_param_names,
                        optimizer,
                        scheduler,
                    ),
                    best_path,
                )
                print(f"New best checkpoint saved: {best_path}")

            ckpt_path = os.path.join(
                args.output_dir,
                f"ckpt_{run_id}_step{global_step:06d}_miou{metrics['mIoU']:.2f}.pth",
            )
            torch.save(
                build_checkpoint(
                    current_epoch,
                    global_step,
                    model,
                    args,
                    metrics,
                    best_miou,
                    trainable_param_names,
                    optimizer,
                    scheduler,
                ),
                ckpt_path,
            )
            if args.keep_last > 0:
                ckpts = sorted(glob.glob(os.path.join(args.output_dir, f"ckpt_{run_id}_step*.pth")))
                for old_ckpt in ckpts[: -args.keep_last]:
                    os.remove(old_ckpt)

            total_loss = 0.0
            total_pixels = 0
            total_correct = 0
            window_steps = 0
            model.train()
    pbar.close()

    final_name = f"finetune_seg_{run_id}_miou{best_miou:.2f}.pth"
    final_path = os.path.join(args.output_dir, final_name)
    final_backbone_state = model.backbone.state_dict()
    final_head_state = model.seg_head.state_dict()
    if os.path.exists(best_path):
        best_checkpoint = torch.load(best_path, map_location="cpu")
        final_backbone_state = best_checkpoint["backbone"]
        final_head_state = best_checkpoint["seg_head"]
    torch.save(
        {
            "backbone": final_backbone_state,
            "seg_head": final_head_state,
            "head_type": args.head_type,
            "head_hidden_channels": args.head_hidden_channels,
            "head_norm_groups": args.head_norm_groups,
            "num_classes": args.num_classes,
            "classes": CITYSCAPES_CLASSES,
            "best_miou": best_miou,
            "global_step": global_step,
            "epoch": current_epoch,
            "trainable_scope": args.trainable_scope,
            "trainable_param_names": trainable_param_names,
            "backbone_out_layers": args.backbone_out_layers,
            "args": vars(args),
        },
        final_path,
    )
    print(f"Finished. Best val mIoU = {best_miou:.3f}. Saved: {final_path}")
    print(f"Best matched backbone+seg_head checkpoint: {best_path}")


if __name__ == "__main__":
    main()
