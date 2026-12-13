#!/usr/bin/env python3
"""Finetune on KITTI Eigen using raw RGB frames and aligned depth maps."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DINOV3_REPO = ROOT / "external" / "dinov3"
DEFAULT_BACKBONE_WEIGHTS = ROOT / "checkpoints" / "pretrained" / "dinov3_vitb16_pretrain.pth"
DEFAULT_KITTI_RAW_ROOT = Path("data/KITTI_RAW")
DEFAULT_KITTI_DEPTH_ROOT = Path("data/KITTI_DEPTH")
STAGE = "source_preparation"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

GARG_CROP = (0.40810811, 0.99189189, 0.03594771, 0.96405229)
EIGEN_CROP = (0.3324324, 0.91351351, 0.03594771, 0.96405229)


class ProtocolError(RuntimeError):
    pass


@dataclass(frozen=True)
class KittiRecord:
    image: Path
    depth: Path
    source_line: str
    focal: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DINOv3-B KITTI Eigen depth source smoke trainer",
    )
    parser.add_argument("--kitti-root", type=Path, default=Path("data/KITTI"))
    parser.add_argument("--image-root", type=Path, default=DEFAULT_KITTI_RAW_ROOT)
    parser.add_argument("--train-depth-root", type=Path, default=DEFAULT_KITTI_DEPTH_ROOT / "train")
    parser.add_argument("--val-depth-root", type=Path, default=DEFAULT_KITTI_DEPTH_ROOT / "val")
    parser.add_argument(
        "--train-split", type=Path, default=ROOT / "data/kitti_depth/bts/eigen_train_files_with_gt.txt"
    )
    parser.add_argument(
        "--val-split", type=Path, default=ROOT / "data/kitti_depth/bts/eigen_test_files_with_gt.txt"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/runs/depth_kitti")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--log-json", type=Path, default=None)

    parser.add_argument("--dinov3-repo", type=Path, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--backbone", type=str, default="dinov3_vitb16")
    parser.add_argument("--backbone-weights", type=Path, default=DEFAULT_BACKBONE_WEIGHTS)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument(
        "--backbone-out-layers",
        choices=("LAST", "FOUR_LAST", "FOUR_EVEN_INTERVALS"),
        default="LAST",
    )
    parser.add_argument("--use-batchnorm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--decoder-norm",
        choices=("auto", "syncbn", "identity", "groupnorm"),
        default="auto",
        help="auto preserves --use-batchnorm compatibility; groupnorm uses GN(32, channels)",
    )
    parser.add_argument("--model-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--input-height", type=int, default=352)
    parser.add_argument("--input-width", type=int, default=704)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=321)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--gradient-clip", type=float, default=35.0)
    parser.add_argument("--warmup-iters", type=int, default=0)
    parser.add_argument(
        "--scheduler-total-iters",
        type=int,
        default=None,
        help="Optional full-run scheduler horizon for protocol-matched truncated smoke runs.",
    )

    parser.add_argument("--min-depth", type=float, default=0.001)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--train-min-depth", type=float, default=1.0)
    parser.add_argument("--eval-crop", choices=("garg", "eigen", "none"), default="garg")
    parser.add_argument("--do-kb-crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depth-unit", type=str, default="256", help="'256', '1000', '1', or 'auto'")
    parser.add_argument("--strict-unit-check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-horizontal-flip-prob", type=float, default=0.5)

    parser.add_argument(
        "--dry-run", action="store_true", help="Check data/protocol/model config without training."
    )
    return parser.parse_args()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n", encoding="utf-8"
    )


def resolve_existing_path(roots: list[Path], token: str, split_path: Path) -> Path:
    candidates = []
    token_path = Path(token)
    if token_path.is_absolute():
        candidates.append(token_path)
    else:
        candidates.extend(root / token_path for root in roots)
        candidates.append(split_path.parent / token_path)
        candidates.append(ROOT / token_path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def read_split(
    split_path: Path,
    *,
    image_roots: list[Path],
    depth_roots: list[Path],
    limit: int = 0,
) -> tuple[list[KittiRecord], dict[str, Any]]:
    if not split_path.exists():
        raise ProtocolError(f"Missing split file: {split_path}")
    records: list[KittiRecord] = []
    skipped_none_depth = 0
    with split_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 2:
                raise ProtocolError(f"{split_path}:{line_no} must contain at least image and depth paths")
            if fields[1].lower() in {"none", "null", "nan"}:
                skipped_none_depth += 1
                continue
            image_path = resolve_existing_path(image_roots, fields[0], split_path)
            depth_path = resolve_existing_path(depth_roots, fields[1], split_path)
            focal = None
            if len(fields) >= 3:
                try:
                    focal = float(fields[2])
                except ValueError:
                    focal = None
            records.append(KittiRecord(image=image_path, depth=depth_path, source_line=line, focal=focal))
            if limit > 0 and len(records) >= limit:
                break
    if not records:
        raise ProtocolError(f"Split file has no usable rows: {split_path}")
    return records, {"skipped_none_depth": skipped_none_depth}


def verify_records(
    records: Iterable[KittiRecord], *, name: str, max_missing_report: int = 8
) -> dict[str, Any]:
    records = list(records)
    missing_images = [str(r.image) for r in records if not r.image.exists()]
    missing_depths = [str(r.depth) for r in records if not r.depth.exists()]
    bad_depth_ext = [
        str(r.depth)
        for r in records
        if r.depth.exists() and r.depth.suffix.lower() not in {".png", ".npy", ".npz"}
    ]
    report = {
        "name": name,
        "num_records": len(records),
        "missing_images": missing_images[:max_missing_report],
        "missing_depths": missing_depths[:max_missing_report],
        "bad_depth_extensions": bad_depth_ext[:max_missing_report],
    }
    if missing_images or missing_depths:
        raise ProtocolError(f"{name} split references missing KITTI files; see manifest for examples")
    if bad_depth_ext:
        raise ProtocolError(f"{name} split contains unsupported depth extensions; expected png/npy/npz")
    return report


def load_depth_raw(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return np.asarray(Image.open(path)).astype(np.float32)
    if suffix == ".npy":
        return np.asarray(np.load(path)).astype(np.float32)
    if suffix == ".npz":
        payload = np.load(path)
        key = payload.files[0]
        return np.asarray(payload[key]).astype(np.float32)
    raise ProtocolError(f"Unsupported depth file extension: {path}")


def load_depth_meters(path: Path, scale: float) -> np.ndarray:
    depth = np.squeeze(load_depth_raw(path)).astype(np.float32)
    if depth.ndim != 2:
        raise ProtocolError(f"Depth file is not HxW after squeeze: {path} shape={depth.shape}")
    if scale <= 0:
        raise ProtocolError(f"Invalid depth scale divisor: {scale}")
    return depth / scale


def raw_depth_stats(records: list[KittiRecord], *, max_samples: int = 16) -> dict[str, Any]:
    stats = []
    for record in records[:max_samples]:
        raw = load_depth_raw(record.depth)
        arr = np.squeeze(raw).astype(np.float32)
        finite = arr[np.isfinite(arr)]
        nonzero = finite[finite > 0]
        values = nonzero if nonzero.size else finite
        if values.size == 0:
            stats.append({"path": str(record.depth), "empty": True})
            continue
        stats.append(
            {
                "path": str(record.depth),
                "shape": list(arr.shape),
                "raw_min": float(np.min(values)),
                "raw_p50": float(np.percentile(values, 50)),
                "raw_p95": float(np.percentile(values, 95)),
                "raw_max": float(np.max(values)),
                "meters_if_div1_p95": float(np.percentile(values / 1.0, 95)),
                "meters_if_div256_p95": float(np.percentile(values / 256.0, 95)),
                "meters_if_div1000_p95": float(np.percentile(values / 1000.0, 95)),
                "nonzero_fraction": float(nonzero.size / max(1, finite.size)),
            }
        )
    return {"num_samples": len(stats), "samples": stats}


def parse_depth_unit(
    unit: str, stats: dict[str, Any], *, max_depth: float, strict: bool
) -> tuple[float, dict[str, Any]]:
    if unit != "auto":
        try:
            scale = float(unit)
        except ValueError as exc:
            raise ProtocolError("--depth-unit must be '256', '1000', '1', or 'auto'") from exc
        return scale, {"mode": "explicit", "scale_divisor": scale}

    p95s = [
        sample.get("raw_p95") for sample in stats.get("samples", []) if sample.get("raw_p95") is not None
    ]
    if not p95s:
        raise ProtocolError("Cannot infer depth unit from empty depth samples")
    median_raw_p95 = float(np.median(np.asarray(p95s, dtype=np.float32)))
    plausible = []
    for scale in (1.0, 256.0, 1000.0):
        meters = median_raw_p95 / scale
        if 1.0 <= meters <= max_depth * 1.05:
            plausible.append((scale, meters))
    report = {
        "mode": "auto",
        "median_raw_p95": median_raw_p95,
        "plausible_scales": [{"scale_divisor": scale, "p95_m": meters} for scale, meters in plausible],
    }
    if len(plausible) == 1:
        return plausible[0][0], report
    if strict:
        raise ProtocolError(
            "Depth unit is ambiguous under --depth-unit auto; rerun with explicit --depth-unit 256/1000/1"
        )
    if plausible:
        return plausible[0][0], report
    raise ProtocolError("Depth unit could not be inferred; rerun with explicit --depth-unit")


def resize_depth_tensor(depth_m: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
    tensor = torch.from_numpy(depth_m.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=size_hw, mode="nearest")
    return resized.squeeze(0)


def image_to_tensor(image: Image.Image, size_hw: tuple[int, int] | None = None) -> torch.Tensor:
    if size_hw is not None:
        h, w = size_hw
        image = image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    else:
        image = image.convert("RGB")
    arr = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]
    return (tensor - mean) / std


def kb_crop_image_depth(image: Image.Image, depth_m: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    width, height = image.size
    top = max(0, height - 352)
    left = max(0, int((width - 1216) / 2))
    bottom = min(height, top + 352)
    right = min(width, left + 1216)
    return image.crop((left, top, right, bottom)), depth_m[top:bottom, left:right]


def random_crop_image_depth(
    image: Image.Image,
    depth_m: np.ndarray,
    size_hw: tuple[int, int],
) -> tuple[Image.Image, np.ndarray]:
    crop_h, crop_w = size_hw
    width, height = image.size
    if height < crop_h or width < crop_w:
        image = image.resize((crop_w, crop_h), Image.Resampling.BICUBIC)
        depth = resize_depth_tensor(depth_m, size_hw).squeeze(0).numpy()
        return image, depth
    top = random.randint(0, height - crop_h)
    left = random.randint(0, width - crop_w)
    return image.crop((left, top, left + crop_w, top + crop_h)), depth_m[
        top : top + crop_h, left : left + crop_w
    ]


class KittiDepthTrainDataset(Dataset):
    def __init__(
        self,
        records: list[KittiRecord],
        *,
        input_size: tuple[int, int],
        depth_scale: float,
        horizontal_flip_prob: float,
        do_kb_crop: bool,
    ):
        self.records = records
        self.input_size = input_size
        self.depth_scale = depth_scale
        self.horizontal_flip_prob = horizontal_flip_prob
        self.do_kb_crop = do_kb_crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        record = self.records[index]
        image = Image.open(record.image).convert("RGB")
        depth_m = load_depth_meters(record.depth, self.depth_scale)
        if self.do_kb_crop:
            image, depth_m = kb_crop_image_depth(image, depth_m)
        image, depth_m = random_crop_image_depth(image, depth_m, self.input_size)
        if self.horizontal_flip_prob > 0 and random.random() < self.horizontal_flip_prob:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            depth_m = np.flip(depth_m, axis=1).copy()
        image_tensor = image_to_tensor(image)
        depth_tensor = torch.from_numpy(depth_m.astype(np.float32))[None]
        return image_tensor, depth_tensor, str(record.image)


class KittiDepthEvalDataset(Dataset):
    def __init__(
        self,
        records: list[KittiRecord],
        *,
        input_size: tuple[int, int],
        depth_scale: float,
        do_kb_crop: bool,
    ):
        self.records = records
        self.input_size = input_size
        self.depth_scale = depth_scale
        self.do_kb_crop = do_kb_crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        record = self.records[index]
        image = Image.open(record.image).convert("RGB")
        depth_m = load_depth_meters(record.depth, self.depth_scale)
        if self.do_kb_crop:
            image, depth_m = kb_crop_image_depth(image, depth_m)
        image_tensor = image_to_tensor(image, self.input_size)
        depth_tensor = torch.from_numpy(depth_m.astype(np.float32))[None]
        meta = {"image": str(record.image), "depth": str(record.depth), "source_line": record.source_line}
        return image_tensor, depth_tensor, meta


def make_train_valid_mask(depth: torch.Tensor, *, min_depth: float, max_depth: float) -> torch.Tensor:
    return torch.isfinite(depth) & (depth > min_depth) & (depth < max_depth)


def make_eval_crop_mask(
    h: int,
    w: int,
    *,
    eval_crop: str,
    do_kb_crop: bool,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.ones((h, w), dtype=torch.bool, device=device)
    if do_kb_crop:
        kb_top = max(0, h - 352)
        kb_left = max(0, (w - 1216) // 2)
        kb_mask = torch.zeros_like(mask)
        kb_mask[kb_top : min(h, kb_top + 352), kb_left : min(w, kb_left + 1216)] = True
        mask &= kb_mask
    if eval_crop != "none":
        y1, y2, x1, x2 = GARG_CROP if eval_crop == "garg" else EIGEN_CROP
        top = int(y1 * h)
        bottom = int(y2 * h)
        left = int(x1 * w)
        right = int(x2 * w)
        crop_mask = torch.zeros_like(mask)
        crop_mask[top:bottom, left:right] = True
        mask &= crop_mask
    return mask[None, None]


def metric_dict(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    pred = pred[mask].float()
    target = target[mask].float()
    pred = torch.clamp(pred, min=1e-6)
    target = torch.clamp(target, min=1e-6)
    thresh = torch.maximum(target / pred, pred / target)
    abs_rel = torch.mean(torch.abs(target - pred) / target)
    sq_rel = torch.mean(((target - pred) ** 2) / target)
    rmse = torch.sqrt(torch.mean((target - pred) ** 2))
    log_rmse = torch.sqrt(torch.mean((torch.log(target) - torch.log(pred)) ** 2))
    return {
        "abs_rel": float(abs_rel.item()),
        "sq_rel": float(sq_rel.item()),
        "rmse": float(rmse.item()),
        "log_rmse": float(log_rmse.item()),
        "a1": float((thresh < 1.25).float().mean().item()),
        "a2": float((thresh < 1.25**2).float().mean().item()),
        "a3": float((thresh < 1.25**3).float().mean().item()),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    min_depth: float,
    max_depth: float,
    eval_crop: str,
    do_kb_crop: bool,
    already_kb_cropped: bool,
    max_batches: int = 0,
) -> dict[str, Any]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    valid_pixels = 0
    for batch_idx, (images, depth_gt, _meta) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        depth_gt = depth_gt.to(device, non_blocking=True)
        pred = model(images).float()
        if pred.shape[-2:] != depth_gt.shape[-2:]:
            pred = F.interpolate(pred, size=depth_gt.shape[-2:], mode="bilinear", align_corners=False)
        pred = torch.clamp(pred, min=min_depth, max=max_depth)
        _, _, h, w = depth_gt.shape
        crop_mask = make_eval_crop_mask(
            h,
            w,
            eval_crop=eval_crop,
            do_kb_crop=do_kb_crop and not already_kb_cropped,
            device=device,
        )
        valid_mask = torch.isfinite(depth_gt) & (depth_gt > min_depth) & (depth_gt < max_depth) & crop_mask
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue
        metrics = metric_dict(pred, depth_gt, valid_mask)
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + value
        count += 1
        valid_pixels += n_valid
    model.train()
    if count == 0:
        raise ProtocolError("Evaluation produced zero valid KITTI pixels after masks/crops")
    return {
        "num_batches": count,
        "valid_pixels": valid_pixels,
        "metrics": {key: value / count for key, value in sorted(sums.items())},
    }


def check_cuda_policy(device_arg: str) -> None:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise ProtocolError("CUDA requested but torch.cuda.is_available() is false")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    if not args.dinov3_repo.exists():
        raise ProtocolError(f"Missing local DINOv3 repo: {args.dinov3_repo}")
    if not args.backbone_weights.exists():
        raise ProtocolError(f"Missing DINOv3-B backbone weights: {args.backbone_weights}")
    sys.path.insert(0, str(args.dinov3_repo))
    from dinov3.eval.depth.models import (
        BackboneLayersSet,
        DecoderConfig,
        make_depther_from_config,
    )

    backbone = torch.hub.load(
        str(args.dinov3_repo),
        args.backbone,
        source="local",
        pretrained=True,
        weights=str(args.backbone_weights),
        drop_path_rate=args.drop_path_rate,
    )
    decoder_norm = args.decoder_norm
    if decoder_norm == "auto":
        decoder_norm = "syncbn" if args.use_batchnorm else "identity"
    decoder_cfg = DecoderConfig(
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        bins_strategy="linear",
        norm_strategy="linear",
        backbone_out_layers=BackboneLayersSet(args.backbone_out_layers),
        type="linear",
        n_output_channels=256,
        use_batchnorm=decoder_norm == "syncbn",
        use_cls_token=False,
    )
    autocast_dtype = torch.bfloat16 if args.model_dtype == "bfloat16" else torch.float32
    model = make_depther_from_config(
        backbone,
        decoder_cfg,
        checkpoint_path=None,
        autocast_dtype=autocast_dtype,
        freeze_backbone=False,
    )
    if decoder_norm == "groupnorm":
        channels = int(model.decoder.channels)
        groups = min(32, channels)
        while channels % groups != 0:
            groups -= 1
        model.decoder.batchnorm_layer = torch.nn.GroupNorm(groups, channels)
    model._exploratory_decoder_norm = decoder_norm
    model.to(device)
    model.train()
    return model


def build_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer):
    sys.path.insert(0, str(args.dinov3_repo))
    from dinov3.eval.depth.schedulers import build_scheduler as dinov3_build_scheduler

    total_iters = args.scheduler_total_iters or args.max_iters
    warmup = args.warmup_iters
    if warmup <= 0:
        warmup = min(max(1, total_iters // 3), total_iters)
    return dinov3_build_scheduler(
        "WarmupOneCycleLR",
        optimizer=optimizer,
        lr=args.lr,
        total_iter=total_iters,
        constructor_kwargs={"warmup_iters": warmup},
    )


def build_loss(args: argparse.Namespace):
    sys.path.insert(0, str(args.dinov3_repo))
    from dinov3.eval.depth.loss import SigLoss

    return SigLoss(warm_up=True, warm_iter=min(100, max(1, args.max_iters)))


def save_checkpoint(
    output_dir: Path,
    iteration: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dinov3_repo: Path,
) -> Path:
    sys.path.insert(0, str(dinov3_repo))
    from dinov3.eval.depth.checkpoint_utils import (
        save_checkpoint as dinov3_save_checkpoint,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    dinov3_save_checkpoint(str(output_dir), iteration, model, optimizer)
    return output_dir / f"model_{iteration:08d}.pth"


def protocol_payload(
    args: argparse.Namespace, run_dir: Path, depth_scale: float, unit_report: dict[str, Any]
) -> dict[str, Any]:
    return {
        "line_status": STAGE,
        "paper_usable_source": False,
        "source": "KITTI Eigen metric-depth source candidate",
        "model": {
            "vfm": "dinov3_b16",
            "backbone": args.backbone,
            "backbone_weights": args.backbone_weights,
            "drop_path_rate": args.drop_path_rate,
            "decoder": "linear_256_channels",
            "backbone_out_layers": args.backbone_out_layers,
            "use_batchnorm": args.use_batchnorm,
            "decoder_norm": args.decoder_norm
            if args.decoder_norm != "auto"
            else ("syncbn" if args.use_batchnorm else "identity"),
        },
        "protocol": {
            "split": "KITTI Eigen split supplied by --train-split/--val-split",
            "input_size_hw": [args.input_height, args.input_width],
            "max_depth_m": args.max_depth,
            "eval_min_depth_m": args.min_depth,
            "train_valid_mask": f"depth > {args.train_min_depth} and depth < {args.max_depth}",
            "eval_valid_mask": f"depth > {args.min_depth} and depth < {args.max_depth}",
            "do_kb_crop": args.do_kb_crop,
            "eval_crop": args.eval_crop,
            "depth_scale_divisor": depth_scale,
            "depth_unit_report": unit_report,
        },
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "betas": [args.beta1, args.beta2],
            "weight_decay": args.weight_decay,
            "gradient_clip": args.gradient_clip,
            "scheduler": "WarmupOneCycleLR",
            "max_iters": args.max_iters,
            "scheduler_total_iters": args.scheduler_total_iters or args.max_iters,
        },
        "paths": {
            "run_dir": run_dir,
            "train_split": args.train_split,
            "val_split": args.val_split,
            "kitti_root": args.kitti_root,
            "image_root": args.image_root,
            "train_depth_root": args.train_depth_root,
            "val_depth_root": args.val_depth_root,
        },
    }


def train(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    run_id = args.run_id or time.strftime("dinov3b_kitti_%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_id
    log_json = args.log_json or (run_dir / "summary.json")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "line_status": STAGE,
        "run_id": run_id,
        "args": vars(args),
        "status": "initializing",
    }

    try:
        image_roots = [args.image_root, args.kitti_root]
        train_depth_roots = [args.train_depth_root, args.val_depth_root, args.kitti_root, args.image_root]
        val_depth_roots = [args.val_depth_root, args.train_depth_root, args.kitti_root, args.image_root]
        train_records, train_split_meta = read_split(
            args.train_split,
            image_roots=image_roots,
            depth_roots=train_depth_roots,
            limit=args.max_train_samples,
        )
        val_records, val_split_meta = read_split(
            args.val_split,
            image_roots=image_roots,
            depth_roots=val_depth_roots,
            limit=args.max_val_samples,
        )
        manifest["train_split_check"] = verify_records(train_records, name="train")
        manifest["val_split_check"] = verify_records(val_records, name="val")
        manifest["train_split_check"].update(train_split_meta)
        manifest["val_split_check"].update(val_split_meta)
        stats = raw_depth_stats(train_records)
        depth_scale, unit_report = parse_depth_unit(
            args.depth_unit,
            stats,
            max_depth=args.max_depth,
            strict=args.strict_unit_check,
        )
        manifest["depth_raw_stats"] = stats
        manifest["protocol"] = protocol_payload(args, run_dir, depth_scale, unit_report)
        manifest["status"] = "protocol_ready"
        write_json(log_json, manifest)

        if args.dry_run:
            print(json.dumps(manifest, indent=2, sort_keys=True, default=json_default))
            return 0

        check_cuda_policy(args.device)
        device = torch.device(args.device)
        train_dataset = KittiDepthTrainDataset(
            train_records,
            input_size=(args.input_height, args.input_width),
            depth_scale=depth_scale,
            horizontal_flip_prob=args.train_horizontal_flip_prob,
            do_kb_crop=args.do_kb_crop,
        )
        val_dataset = KittiDepthEvalDataset(
            val_records,
            input_size=(args.input_height, args.input_width),
            depth_scale=depth_scale,
            do_kb_crop=args.do_kb_crop,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=max(0, min(args.num_workers, 2)),
            pin_memory=device.type == "cuda",
        )
        if len(train_loader) == 0:
            raise ProtocolError("Train loader is empty; lower --batch-size or check split")

        model = build_model(args, device)
        criterion = build_loss(args)
        trainable = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": trainable,
                    "lr": args.lr,
                    "betas": (args.beta1, args.beta2),
                    "weight_decay": args.weight_decay,
                }
            ]
        )
        scheduler = build_scheduler(args, optimizer)
        manifest["model_params"] = {
            "trainable": int(sum(p.numel() for p in trainable)),
            "total": int(sum(p.numel() for p in model.parameters())),
        }
        manifest["status"] = "training_started"
        write_json(log_json, manifest)

        step = 0
        train_iter = iter(train_loader)
        losses = []
        latest_eval = None
        while step < args.max_iters:
            try:
                images, depth_gt, _paths = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, depth_gt, _paths = next(train_iter)
            images = images.to(device, non_blocking=True)
            depth_gt = depth_gt.to(device, non_blocking=True)
            valid_mask = make_train_valid_mask(
                depth_gt,
                min_depth=args.train_min_depth,
                max_depth=args.max_depth,
            )
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                raise ProtocolError("Training batch has zero valid KITTI depth pixels under train mask")

            # evaluate() leaves the depther in eval mode; restore stochastic depth
            # and normalization training behavior before every optimizer step.
            model.train()
            optimizer.zero_grad(set_to_none=True)
            pred = model(images).float()
            if pred.shape[-2:] != depth_gt.shape[-2:]:
                pred = F.interpolate(pred, size=depth_gt.shape[-2:], mode="bilinear", align_corners=False)
            pred = torch.clamp(pred, min=args.min_depth, max=args.max_depth)
            loss = criterion(pred, depth_gt, valid_mask)
            if not torch.isfinite(loss):
                raise ProtocolError(f"Non-finite loss at step {step + 1}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip)
            optimizer.step()
            scheduler.step()

            step += 1
            losses.append(float(loss.item()))
            if step == 1 or step % 10 == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"[KITTI source] step={step}/{args.max_iters} "
                    f"loss={loss.item():.5f} grad_norm={float(grad_norm):.3f} lr={lr:.3e} valid={n_valid}",
                    flush=True,
                )

            should_eval = args.eval_every > 0 and (step == args.max_iters or step % args.eval_every == 0)
            if should_eval:
                latest_eval = evaluate(
                    model,
                    val_loader,
                    device=device,
                    min_depth=args.min_depth,
                    max_depth=args.max_depth,
                    eval_crop=args.eval_crop,
                    do_kb_crop=args.do_kb_crop,
                    already_kb_cropped=args.do_kb_crop,
                )
                print(f"[KITTI source] eval step={step} {latest_eval['metrics']}", flush=True)
                manifest["latest_eval"] = latest_eval
                write_json(log_json, manifest)

            should_save = args.save_every > 0 and (step == args.max_iters or step % args.save_every == 0)
            if should_save:
                ckpt_path = save_checkpoint(run_dir, step, model, optimizer, args.dinov3_repo)
                manifest["latest_checkpoint"] = ckpt_path
                write_json(log_json, manifest)

        full_training = (
            args.max_train_samples == 0
            and args.max_val_samples == 0
            and args.max_val_batches == 0
            and args.max_iters == args.scheduler_total_iters
        )
        manifest["status"] = "completed_training" if full_training else "completed_smoke"
        manifest["loss"] = {"first": losses[0], "last": losses[-1], "mean": float(np.mean(losses))}
        manifest["latest_eval"] = latest_eval
        manifest["paper_usable_source"] = False
        write_json(log_json, manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True, default=json_default))
        return 0

    except ProtocolError as exc:
        manifest["status"] = "blocked_protocol_gate"
        manifest["error"] = str(exc)
        write_json(log_json, manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True, default=json_default))
        return 2


def main() -> int:
    args = parse_args()
    if args.input_height <= 0 or args.input_width <= 0:
        raise SystemExit("--input-height and --input-width must be positive")
    if args.batch_size <= 0 or args.max_iters <= 0:
        raise SystemExit("--batch-size and --max-iters must be positive")
    if args.scheduler_total_iters is not None and args.scheduler_total_iters < args.max_iters:
        raise SystemExit("--scheduler-total-iters must be greater than or equal to --max-iters")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
