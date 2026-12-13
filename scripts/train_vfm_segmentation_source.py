#!/usr/bin/env python3
"""VFM-neutral Cityscapes source training for semantic segmentation."""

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
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.vfm_segmentation import VFMSegmentationModel
from tasks.segmentation.train_source import (
    CITYSCAPES_CLASSES,
    DATASET_DEFAULT_ROOTS,
    SegmentationPairDataset,
    collect_backbone_trainable_params,
    count_parameters,
    evaluate,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def now() -> str:
    return time.strftime("%FT%T%z")


def write_status(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = ["event", "status", "run_id", "value", "time"]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        if not exists:
            writer.writeheader()
        payload = {key: row.get(key, "") for key in fields}
        payload["time"] = payload["time"] or now()
        writer.writerow(payload)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def default_img_size(vfm: str) -> int:
    if vfm == "dinov2_vitb14":
        return 518
    return 512


def stochastic_delta(model: nn.Module, batch: torch.Tensor, device: str) -> float:
    sample = batch[:1].to(device, non_blocking=True)
    with torch.no_grad():
        model.eval()
        full = model(sample).detach()
        model.train()
        stochastic = model(sample).detach()
    return float((full - stochastic).abs().mean().item())


def trainable_count(params: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(p.numel() for p in params))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vfm", required=True, choices=["dinov2_vitb14", "beit_base_patch16", "ibot_vitb16"]
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data-root", default="data/segment-tta/cityscapes")
    parser.add_argument("--output-root", default="checkpoints/runs")
    parser.add_argument("--dataset", default="cityscapes", choices=["cityscapes"])
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--img-size", type=int, default=0)
    parser.add_argument("--eval-size", type=int, default=0)
    parser.add_argument("--eval-stride", type=int, default=0)
    parser.add_argument("--scale-range", nargs=2, type=float, default=[0.5, 2.0])
    parser.add_argument("--random-flip-prob", type=float, default=0.5)
    parser.add_argument("--cat-max-ratio", type=float, default=0.75)
    parser.add_argument("--color-jitter", type=float, default=0.0)
    parser.add_argument("--num-classes", type=int, default=19)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument(
        "--backbone-out-layers", default="four_even", choices=["last", "four_last", "four_even"]
    )
    parser.add_argument("--head-type", default="mlp_gn", choices=["linear_bn", "mlp_gn"])
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--head-hidden-channels", type=int, default=256)
    parser.add_argument("--head-norm-groups", type=int, default=32)
    parser.add_argument("--trainable-scope", default="full", choices=["full", "head_norm"])
    parser.add_argument("--max-iters", type=int, default=40000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr-backbone", type=float, default=6e-5)
    parser.add_argument("--lr-head", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--warmup-iters", type=int, default=1500)
    parser.add_argument("--warmup-ratio", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--amp-dtype", default="bf16", choices=["none", "fp16", "bf16"])
    parser.add_argument("--min-miou-for-passed", type=float, default=0.0)
    parser.add_argument("--paper-usable-source", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    set_seed(args.seed)

    args.img_size = args.img_size or default_img_size(args.vfm)
    args.eval_size = args.eval_size or args.img_size
    args.eval_stride = args.eval_stride or max(1, args.eval_size * 3 // 4)
    args.data_root = args.data_root or DATASET_DEFAULT_ROOTS["cityscapes"]

    output_dir = ROOT / args.output_root / args.vfm / "segmentation" / "source" / args.run_id
    log_dir = ROOT / args.output_root / "logs" / args.vfm / "segmentation" / "source" / args.run_id
    status_path = log_dir / "status.tsv"
    manifest_path = (
        ROOT
        / args.output_root
        / "manifests"
        / f"{args.vfm}__segmentation__source__source_head_train__{args.run_id}.json"
    )
    source_checkpoint = output_dir / "source_checkpoint.pth"
    for path in (output_dir, log_dir, manifest_path.parent):
        path.mkdir(parents=True, exist_ok=True)
    write_status(status_path, {"event": "start", "status": "running", "run_id": args.run_id})

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = VFMSegmentationModel(
            args.vfm,
            num_classes=args.num_classes,
            drop_path_rate=args.drop_path_rate,
            img_size=args.img_size,
            backbone_out_layers=args.backbone_out_layers,
            head_type=args.head_type,
            head_dropout=args.head_dropout,
            head_hidden_channels=args.head_hidden_channels,
            head_norm_groups=args.head_norm_groups,
        ).to(device)
        backbone_params, backbone_names = collect_backbone_trainable_params(
            model.backbone, args.trainable_scope
        )
        head_params = list(model.seg_head.parameters())
        head_names = [f"seg_head.{name}" for name, _ in model.seg_head.named_parameters()]
        trainable_params = backbone_params + head_params
        trainable_names = [f"backbone.{name}" for name in backbone_names] + head_names

        train_dataset = SegmentationPairDataset(
            dataset=args.dataset,
            root=args.data_root,
            split=args.train_split,
            crop_size=(args.img_size, args.img_size),
            resize_size=(args.eval_size, args.eval_size),
            is_train=True,
            scale_range=tuple(args.scale_range),
            random_flip_prob=args.random_flip_prob,
            color_jitter=args.color_jitter,
            ignore_index=args.ignore_index,
            cat_max_ratio=args.cat_max_ratio,
        )
        val_dataset = SegmentationPairDataset(
            dataset=args.dataset,
            root=args.data_root,
            split=args.val_split,
            crop_size=(args.img_size, args.img_size),
            resize_size=(args.eval_size, args.eval_size),
            is_train=False,
            scale_range=tuple(args.scale_range),
            random_flip_prob=0.0,
            color_jitter=0.0,
            ignore_index=args.ignore_index,
            cat_max_ratio=1.0,
            eval_resize=False,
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
        effective_steps = args.max_train_batches if args.max_train_batches > 0 else len(train_loader)
        if effective_steps <= 0:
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
        criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
        amp_dtype = None
        if args.amp_dtype == "bf16":
            amp_dtype = torch.bfloat16
        elif args.amp_dtype == "fp16":
            amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and args.amp_dtype == "fp16"))

        config = {
            "args": vars(args),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "classes": CITYSCAPES_CLASSES,
            "trainable_param_names": trainable_names,
            "trainable_backbone_params": trainable_count(backbone_params),
            "trainable_head_params": trainable_count(head_params),
            "drop_path_modules": model.drop_path_modules()[:16],
        }
        write_json(output_dir / "config.json", config)

        train_iter = iter(train_loader)
        total_loss = 0.0
        window_steps = 0
        nonfinite_loss_skips = 0
        best_miou = -1.0
        last_metrics: dict[str, Any] = {}
        sd_delta = None
        pbar = tqdm(total=args.max_iters, desc=f"{args.vfm} seg source")
        for step in range(1, args.max_iters + 1):
            try:
                images, masks = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, masks = next(train_iter)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=(device == "cuda" and amp_dtype is not None)
            ):
                logits = model(images)
                loss = criterion(logits.float(), masks)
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
                    args.num_classes,
                    args.ignore_index,
                    max_batches=args.max_val_batches,
                    eval_mode="slide",
                    crop_size=(args.eval_size, args.eval_size),
                    stride=(args.eval_stride, args.eval_stride),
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
                        "value": metrics.get("mIoU"),
                    },
                )
                if float(metrics["mIoU"]) > best_miou:
                    best_miou = float(metrics["mIoU"])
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
                args.num_classes,
                args.ignore_index,
                max_batches=args.max_val_batches,
                eval_mode="slide",
                crop_size=(args.eval_size, args.eval_size),
                stride=(args.eval_stride, args.eval_stride),
            )
            best_miou = float(last_metrics["mIoU"])
        if (output_dir / "best_checkpoint.pth").exists():
            best_payload = torch.load(output_dir / "best_checkpoint.pth", map_location="cpu")
            torch.save(best_payload, source_checkpoint)
            checkpoint_metrics = best_payload.get("metrics", last_metrics)
        else:
            checkpoint_metrics = last_metrics
            torch.save(
                model.checkpoint_payload(args, checkpoint_metrics, trainable_names), source_checkpoint
            )

        status = (
            "passed"
            if float(checkpoint_metrics.get("mIoU", -1.0)) >= args.min_miou_for_passed
            and (sd_delta or 0.0) > 0
            else "failed"
        )
        source_protocol = "full_parameter_cityscapes_source_training"
        if args.max_iters <= 100:
            source_protocol += "_smoke"
        payload = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "segmentation",
            "stage": "source_task_head_training",
            "run_id": args.run_id,
            "status": status,
            "paper_usable_source": bool(args.paper_usable_source and status == "passed"),
            "source_protocol": source_protocol,
            "train_scope": args.trainable_scope,
            "source_dataset": "Cityscapes train",
            "parity_metric": "Cityscapes val mIoU",
            "parity": {
                "mIoU": checkpoint_metrics.get("mIoU"),
                "pixel_acc": checkpoint_metrics.get("pixel_acc"),
                "num_samples": len(val_dataset),
            },
            "metrics": checkpoint_metrics,
            "lr_backbone": args.lr_backbone,
            "lr_head": args.lr_head,
            "trained_steps": args.max_iters,
            "nonfinite_loss_skips": nonfinite_loss_skips,
            "min_miou_for_passed": args.min_miou_for_passed,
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
            payload["blocker"] = "source mIoU or stochastic-path delta failed sanity threshold"
        write_json(manifest_path, payload)
        write_status(
            status_path,
            {
                "event": "end",
                "status": status,
                "run_id": args.run_id,
                "value": checkpoint_metrics.get("mIoU"),
            },
        )
        print(json.dumps(payload, indent=2))
        return 0 if status == "passed" else 1
    except Exception as exc:
        payload = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "segmentation",
            "stage": "source_task_head_training",
            "run_id": args.run_id,
            "status": "failed",
            "paper_usable_source": False,
            "source_protocol": "full_parameter_cityscapes_source_training",
            "train_scope": args.trainable_scope,
            "source_dataset": "Cityscapes train",
            "parity_metric": "Cityscapes val mIoU",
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
