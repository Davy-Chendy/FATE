#!/usr/bin/env python3
"""VFM-neutral full-parameter NYUv2 source training for monocular depth."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.vfm_depth import VFMDepthModel
from tasks.segmentation.train_source import (
    collect_backbone_trainable_params,
    count_parameters,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def now() -> str:
    return time.strftime("%FT%T%z")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_status(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = ["event", "status", "run_id", "value", "time"]
    payload = {field: row.get(field, "") for field in fields}
    payload["time"] = payload["time"] or now()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow(payload)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_fraction: float,
    warmup_iters: int,
    warmup_ratio: float,
):
    warmup_steps = warmup_iters if warmup_iters > 0 else int(total_steps * warmup_fraction)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            alpha = float(step) / float(max(1, warmup_steps))
            return warmup_ratio + (1.0 - warmup_ratio) * alpha
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def parse_split(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_number}: expected 3 fields, got {len(fields)}")
            image_rel, depth_rel, _focal = fields
            pairs.append((image_rel.strip("/"), depth_rel.strip("/")))
    return pairs


def normalize_image(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def depth_to_tensor(depth: Image.Image) -> torch.Tensor:
    array = np.asarray(depth, dtype=np.float32) / 1000.0
    return torch.from_numpy(array).unsqueeze(0)


def resize_pair(
    image: Image.Image, depth: Image.Image, size: tuple[int, int]
) -> tuple[Image.Image, Image.Image]:
    height, width = size
    return image.resize((width, height), Image.BICUBIC), depth.resize((width, height), Image.NEAREST)


def pad_pair(
    image: Image.Image, depth: Image.Image, size: tuple[int, int]
) -> tuple[Image.Image, Image.Image]:
    target_h, target_w = size
    width, height = image.size
    padded_w = max(width, target_w)
    padded_h = max(height, target_h)
    if padded_w == width and padded_h == height:
        return image, depth
    padded_image = Image.new("RGB", (padded_w, padded_h), (0, 0, 0))
    padded_depth = Image.new(depth.mode, (padded_w, padded_h), 0)
    padded_image.paste(image, (0, 0))
    padded_depth.paste(depth, (0, 0))
    return padded_image, padded_depth


def random_crop_pair(
    image: Image.Image, depth: Image.Image, size: tuple[int, int]
) -> tuple[Image.Image, Image.Image]:
    crop_h, crop_w = size
    width, height = image.size
    left = random.randint(0, max(0, width - crop_w))
    top = random.randint(0, max(0, height - crop_h))
    box = (left, top, left + crop_w, top + crop_h)
    return image.crop(box), depth.crop(box)


def center_crop_pair(
    image: Image.Image, depth: Image.Image, size: tuple[int, int]
) -> tuple[Image.Image, Image.Image]:
    crop_h, crop_w = size
    width, height = image.size
    left = max(0, (width - crop_w) // 2)
    top = max(0, (height - crop_h) // 2)
    box = (left, top, left + crop_w, top + crop_h)
    return image.crop(box), depth.crop(box)


def maybe_color_jitter(image: Image.Image, strength: float) -> Image.Image:
    if strength <= 0:
        return image
    for enhancer_cls in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        if random.random() < 0.5:
            image = enhancer_cls(image).enhance(1.0 + random.uniform(-strength, strength))
    return image


class NYUDepthSourceDataset(Dataset):
    def __init__(
        self,
        *,
        root: Path,
        split_file: str,
        img_size: int,
        is_train: bool,
        max_samples: int,
        scale_range: tuple[float, float],
        random_flip_prob: float,
        color_jitter: float,
    ):
        self.root = root
        self.rows = parse_split(root / split_file)
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        self.img_size = int(img_size)
        self.is_train = bool(is_train)
        self.scale_range = scale_range
        self.random_flip_prob = float(random_flip_prob)
        self.color_jitter = float(color_jitter)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        image_rel, depth_rel = self.rows[idx]
        image = Image.open(self.root / image_rel).convert("RGB")
        depth = Image.open(self.root / depth_rel)
        if self.is_train:
            scale = random.uniform(*self.scale_range)
            base = int(round(self.img_size * scale))
            resize_h = max(base, self.img_size)
            resize_w = max(base, self.img_size)
            image, depth = resize_pair(image, depth, (resize_h, resize_w))
            image, depth = pad_pair(image, depth, (self.img_size, self.img_size))
            image, depth = random_crop_pair(image, depth, (self.img_size, self.img_size))
            if random.random() < self.random_flip_prob:
                image = ImageOps.mirror(image)
                depth = ImageOps.mirror(depth)
            image = maybe_color_jitter(image, self.color_jitter)
            image_tensor = normalize_image(image)
            depth_tensor = depth_to_tensor(depth)
            return image_tensor, depth_tensor

        input_image = image.resize((self.img_size, self.img_size), Image.BICUBIC)
        image_tensor = normalize_image(input_image)
        depth_tensor = depth_to_tensor(depth)
        return image_tensor, depth_tensor


def valid_depth_mask(depth: torch.Tensor, min_depth: float, max_depth: float) -> torch.Tensor:
    return torch.logical_and(depth > min_depth, depth < max_depth)


def depth_loss(
    pred: torch.Tensor, target: torch.Tensor, min_depth: float, max_depth: float
) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)
    pred = pred.clamp(min=min_depth, max=max_depth)
    mask = valid_depth_mask(target, min_depth, max_depth)
    if not bool(mask.any()):
        return pred.sum() * 0.0
    pred_valid = pred[mask]
    target_valid = target[mask]
    log_diff = torch.log(pred_valid) - torch.log(target_valid)
    silog = torch.sqrt(
        torch.clamp((log_diff.square().mean() - 0.85 * log_diff.mean().square()), min=0.0) + 1e-6
    )
    abs_rel = torch.mean(torch.abs(pred_valid - target_valid) / target_valid)
    return silog + 0.5 * abs_rel


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    *,
    min_depth: float,
    max_depth: float,
    max_batches: int,
) -> dict[str, Any]:
    model.eval()
    abs_rel_values: list[float] = []
    rmse_values: list[float] = []
    delta1_values: list[float] = []
    num_samples = 0
    for step, (images, depth) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        pred = model(images)
        if pred.shape[-2:] != depth.shape[-2:]:
            pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        pred = pred.clamp(min=min_depth, max=max_depth)
        mask = valid_depth_mask(depth, min_depth, max_depth)
        for sample_idx in range(pred.shape[0]):
            sample_mask = mask[sample_idx]
            if not bool(sample_mask.any()):
                continue
            p = pred[sample_idx][sample_mask]
            g = depth[sample_idx][sample_mask]
            ratio = torch.maximum(p / g, g / p)
            abs_rel_values.append(float((torch.abs(p - g) / g).mean().detach().cpu()))
            rmse_values.append(float(torch.sqrt(torch.mean((p - g).square())).detach().cpu()))
            delta1_values.append(float((ratio < 1.25).float().mean().detach().cpu()))
            num_samples += 1
        if max_batches > 0 and step >= max_batches:
            break
    if not abs_rel_values:
        raise RuntimeError("No valid NYUv2 depth pixels during evaluation")
    return {
        "AbsRel": float(np.mean(abs_rel_values)),
        "RMSE": float(np.mean(rmse_values)),
        "delta1": float(np.mean(delta1_values)),
        "num_samples": num_samples,
    }


@torch.no_grad()
def stochastic_delta(model: nn.Module, batch: torch.Tensor, device: str) -> float:
    sample = batch[:1].to(device, non_blocking=True)
    model.eval()
    full = model(sample).detach()
    model.train()
    stochastic = model(sample).detach()
    return float((full - stochastic).abs().mean().item())


def trainable_count(params: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(p.numel() for p in params))


def default_img_size(vfm: str) -> int:
    return 448


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vfm", required=True, choices=["dinov2_vitb14", "beit_base_patch16", "ibot_vitb16"]
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--nyu-root", type=Path, default=Path("data/NYU"))
    parser.add_argument("--output-root", default="checkpoints/runs")
    parser.add_argument("--img-size", type=int, default=0)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument(
        "--backbone-out-layers", default="four_even", choices=["last", "four_last", "four_even"]
    )
    parser.add_argument("--head-hidden-channels", type=int, default=256)
    parser.add_argument("--head-type", default="continuous", choices=["continuous", "bin"])
    parser.add_argument("--num-depth-bins", type=int, default=256)
    parser.add_argument("--bins-strategy", default="linear", choices=["linear", "log"])
    parser.add_argument("--norm-strategy", default="linear", choices=["linear", "softmax", "sigmoid"])
    parser.add_argument("--trainable-scope", default="full", choices=["full", "head_norm"])
    parser.add_argument("--max-iters", type=int, default=12000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--warmup-iters", type=int, default=500)
    parser.add_argument("--warmup-ratio", type=float, default=1e-6)
    parser.add_argument("--scale-range", nargs=2, type=float, default=[1.0, 1.5])
    parser.add_argument("--random-flip-prob", type=float, default=0.5)
    parser.add_argument("--color-jitter", type=float, default=0.1)
    parser.add_argument("--min-depth", type=float, default=0.001)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--amp-dtype", default="bf16", choices=["none", "fp16", "bf16"])
    parser.add_argument("--max-absrel-for-passed", type=float, default=10.0)
    parser.add_argument("--paper-usable-source", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    set_seed(args.seed)
    args.img_size = args.img_size or default_img_size(args.vfm)

    output_dir = ROOT / args.output_root / args.vfm / "depth" / "source" / args.run_id
    log_dir = ROOT / args.output_root / "logs" / args.vfm / "depth" / "source" / args.run_id
    status_path = log_dir / "status.tsv"
    manifest_path = (
        ROOT
        / args.output_root
        / "manifests"
        / f"{args.vfm}__depth__source__source_head_train__{args.run_id}.json"
    )
    source_checkpoint = output_dir / "source_checkpoint.pth"
    for path in (output_dir, log_dir, manifest_path.parent):
        path.mkdir(parents=True, exist_ok=True)
    write_status(status_path, {"event": "start", "status": "running", "run_id": args.run_id})

    try:
        if (
            not (args.nyu_root / "nyu_train.txt").is_file()
            or not (args.nyu_root / "nyu_test.txt").is_file()
        ):
            raise FileNotFoundError(f"NYUv2 split files not found under {args.nyu_root}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = VFMDepthModel(
            args.vfm,
            drop_path_rate=args.drop_path_rate,
            img_size=args.img_size,
            backbone_out_layers=args.backbone_out_layers,
            head_hidden_channels=args.head_hidden_channels,
            head_type=args.head_type,
            num_depth_bins=args.num_depth_bins,
            bins_strategy=args.bins_strategy,
            norm_strategy=args.norm_strategy,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
        ).to(device)
        backbone_params, backbone_names = collect_backbone_trainable_params(
            model.backbone, args.trainable_scope
        )
        head_params = list(model.depth_head.parameters())
        head_names = [f"depth_head.{name}" for name, _ in model.depth_head.named_parameters()]
        trainable_params = backbone_params + head_params
        trainable_names = [f"backbone.{name}" for name in backbone_names] + head_names

        train_dataset = NYUDepthSourceDataset(
            root=args.nyu_root,
            split_file="nyu_train.txt",
            img_size=args.img_size,
            is_train=True,
            max_samples=args.max_train_samples,
            scale_range=tuple(args.scale_range),
            random_flip_prob=args.random_flip_prob,
            color_jitter=args.color_jitter,
        )
        val_dataset = NYUDepthSourceDataset(
            root=args.nyu_root,
            split_file="nyu_test.txt",
            img_size=args.img_size,
            is_train=False,
            max_samples=0,
            scale_range=(1.0, 1.0),
            random_flip_prob=0.0,
            color_jitter=0.0,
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
        if len(train_loader) <= 0:
            raise RuntimeError("Training dataloader has no batches")

        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr_backbone},
                {"params": head_params, "lr": args.lr_head},
            ],
            weight_decay=args.weight_decay,
        )
        scheduler = build_scheduler(
            optimizer,
            args.max_iters,
            args.warmup_fraction,
            args.warmup_iters,
            args.warmup_ratio,
        )
        amp_dtype = None
        if args.amp_dtype == "bf16":
            amp_dtype = torch.bfloat16
        elif args.amp_dtype == "fp16":
            amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and args.amp_dtype == "fp16"))

        config = {
            "args": vars(args) | {"nyu_root": str(args.nyu_root)},
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "trainable_param_names": trainable_names,
            "trainable_backbone_params": trainable_count(backbone_params),
            "trainable_head_params": trainable_count(head_params),
            "drop_path_modules": model.drop_path_modules()[:16],
            "depth_head_type": args.head_type,
            "num_depth_bins": args.num_depth_bins if args.head_type == "bin" else 1,
            "bins_strategy": args.bins_strategy,
            "norm_strategy": args.norm_strategy,
        }
        write_json(output_dir / "config.json", config)

        train_iter = iter(train_loader)
        best_absrel = float("inf")
        last_metrics: dict[str, Any] = {}
        sd_delta = None
        total_loss = 0.0
        window_steps = 0
        nonfinite_loss_skips = 0
        pbar = tqdm(total=args.max_iters, desc=f"{args.vfm} depth source")
        for step in range(1, args.max_iters + 1):
            try:
                images, depth = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, depth = next(train_iter)
            images = images.to(device, non_blocking=True)
            depth = depth.to(device, non_blocking=True)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=(device == "cuda" and amp_dtype is not None)
            ):
                pred = model(images)
                loss = depth_loss(pred.float(), depth, args.min_depth, args.max_depth)
            if not torch.isfinite(loss.detach()):
                nonfinite_loss_skips += 1
                pbar.update(1)
                pbar.set_postfix(loss="nonfinite_skip", lr_bb=f"{optimizer.param_groups[0]['lr']:.2e}")
                if nonfinite_loss_skips <= 8 or nonfinite_loss_skips % 50 == 0:
                    write_status(
                        status_path,
                        {
                            "event": "nonfinite_loss_skip",
                            "status": "running",
                            "run_id": args.run_id,
                            "value": nonfinite_loss_skips,
                        },
                    )
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())
            window_steps += 1
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr_bb=f"{optimizer.param_groups[0]['lr']:.2e}")

            if sd_delta is None:
                sd_delta = stochastic_delta(model, images.detach(), device)
                write_status(
                    status_path,
                    {
                        "event": "stochastic_delta",
                        "status": "running",
                        "run_id": args.run_id,
                        "value": sd_delta,
                    },
                )

            if step % args.eval_every == 0 or step == args.max_iters:
                metrics = evaluate(
                    model,
                    val_loader,
                    device,
                    min_depth=args.min_depth,
                    max_depth=args.max_depth,
                    max_batches=args.max_val_batches,
                )
                metrics.update(
                    {
                        "global_step": step,
                        "train_loss": total_loss / max(1, window_steps),
                        "nonfinite_loss_skips": nonfinite_loss_skips,
                        "train_samples": len(train_dataset),
                        "val_samples": len(val_dataset),
                    }
                )
                last_metrics = metrics
                write_json(output_dir / f"metrics_step{step:06d}.json", metrics)
                write_status(
                    status_path,
                    {
                        "event": "eval",
                        "status": "running",
                        "run_id": args.run_id,
                        "value": metrics.get("AbsRel"),
                    },
                )
                if float(metrics["AbsRel"]) < best_absrel:
                    best_absrel = float(metrics["AbsRel"])
                    torch.save(
                        model.checkpoint_payload(args, metrics, trainable_names),
                        output_dir / "best_checkpoint.pth",
                    )
                total_loss = 0.0
                window_steps = 0
                model.train()
        pbar.close()

        if not last_metrics:
            last_metrics = evaluate(
                model,
                val_loader,
                device,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                max_batches=args.max_val_batches,
            )
        if (output_dir / "best_checkpoint.pth").exists():
            best_payload = torch.load(
                output_dir / "best_checkpoint.pth", map_location="cpu", weights_only=False
            )
            torch.save(best_payload, source_checkpoint)
            checkpoint_metrics = best_payload.get("metrics", last_metrics)
        else:
            checkpoint_metrics = last_metrics
            torch.save(
                model.checkpoint_payload(args, checkpoint_metrics, trainable_names), source_checkpoint
            )

        status = (
            "passed"
            if float(checkpoint_metrics.get("AbsRel", float("inf"))) <= args.max_absrel_for_passed
            and (sd_delta or 0.0) > 0
            else "failed"
        )
        source_protocol = "full_parameter_nyuv2_source_training"
        if args.head_type == "bin":
            source_protocol += f"_bin{args.num_depth_bins}"
        if args.max_iters <= 100:
            source_protocol += "_smoke"
        payload = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "depth",
            "stage": "source_task_head_training",
            "run_id": args.run_id,
            "status": status,
            "paper_usable_source": bool(args.paper_usable_source and status == "passed"),
            "source_protocol": source_protocol,
            "train_scope": args.trainable_scope,
            "depth_head_type": args.head_type,
            "num_depth_bins": args.num_depth_bins if args.head_type == "bin" else 1,
            "bins_strategy": args.bins_strategy,
            "norm_strategy": args.norm_strategy,
            "source_dataset": "NYUv2 train",
            "parity_metric": "NYUv2 val AbsRel/RMSE/delta1",
            "parity": {
                "AbsRel": checkpoint_metrics.get("AbsRel"),
                "RMSE": checkpoint_metrics.get("RMSE"),
                "delta1": checkpoint_metrics.get("delta1"),
                "num_samples": checkpoint_metrics.get("num_samples"),
            },
            "metrics": checkpoint_metrics,
            "lr_backbone": args.lr_backbone,
            "lr_head": args.lr_head,
            "trained_steps": args.max_iters,
            "nonfinite_loss_skips": nonfinite_loss_skips,
            "max_absrel_for_passed": args.max_absrel_for_passed,
            "trainable_backbone_params": count_parameters(backbone_params),
            "trainable_head_params": count_parameters(head_params),
            "drop_path_rate": args.drop_path_rate,
            "stochastic_diagnostic": {"full_vs_stochastic_mean_abs": sd_delta},
            "source_checkpoint": rel(source_checkpoint),
            "output_dir": rel(output_dir),
            "log_dir": rel(log_dir),
            "status_file": rel(status_path),
            "seconds": time.time() - started,
        }
        if status != "passed":
            payload["blocker"] = "source AbsRel or stochastic-path delta failed sanity threshold"
        write_json(manifest_path, payload)
        write_status(
            status_path,
            {
                "event": "end",
                "status": status,
                "run_id": args.run_id,
                "value": checkpoint_metrics.get("AbsRel"),
            },
        )
        print(json.dumps(payload, indent=2))
        return 0 if status == "passed" else 1
    except Exception as exc:
        source_protocol = "full_parameter_nyuv2_source_training"
        if args.head_type == "bin":
            source_protocol += f"_bin{args.num_depth_bins}"
        if args.max_iters <= 100:
            source_protocol += "_smoke"
        payload = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "depth",
            "stage": "source_task_head_training",
            "run_id": args.run_id,
            "status": "failed",
            "paper_usable_source": False,
            "source_protocol": source_protocol,
            "train_scope": args.trainable_scope,
            "depth_head_type": args.head_type,
            "num_depth_bins": args.num_depth_bins if args.head_type == "bin" else 1,
            "bins_strategy": args.bins_strategy,
            "norm_strategy": args.norm_strategy,
            "source_dataset": "NYUv2 train",
            "parity_metric": "NYUv2 val AbsRel/RMSE/delta1",
            "drop_path_rate": args.drop_path_rate,
            "blocker": str(exc),
            "output_dir": rel(output_dir),
            "log_dir": rel(log_dir),
            "status_file": rel(status_path),
            "seconds": time.time() - started,
        }
        write_json(manifest_path, payload)
        write_status(
            status_path, {"event": "end", "status": "failed", "run_id": args.run_id, "value": str(exc)}
        )
        print(json.dumps(payload, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
