#!/usr/bin/env python3
"""Lightweight neutral ImageNet source-head training for VFM classifiers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from datasets.vfm_image_transforms import (
    build_imagenet_eval_transform,
    build_imagenet_train_transform,
)
from models.vfm_classifier import VFMImageNetClassifier
from utils.metrics import accuracy

NORM_TYPES = (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)


def resolve_imagenet_root(value: str | None) -> Path:
    candidates = []
    if value:
        candidates.append(Path(value))
    candidates.extend([Path("data/ImageNet"), Path("data/ImageNet")])
    for root in candidates:
        if (root / "train").is_dir() and (root / "val").is_dir():
            return root
    raise FileNotFoundError("Could not find ImageNet root with train/ and val/")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def write_status(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["event", "status", "value", "time"],
            delimiter="\t",
            lineterminator="\n",
        )
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in writer.fieldnames})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(
    root: Path,
    vfm: str,
    target_size: int,
    batch_size: int,
    workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = datasets.ImageFolder(
        str(root / "train"),
        transform=build_imagenet_train_transform(vfm, target_size=target_size),
    )
    val_dataset = datasets.ImageFolder(
        str(root / "val"),
        transform=build_imagenet_eval_transform(vfm, target_size=target_size, corruption=False),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, val_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, max_batches: int) -> dict[str, float]:
    model.eval()
    total = 0
    top1_sum = 0.0
    top5_sum = 0.0
    for batch_idx, (images, target) in enumerate(loader, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        output = model(images)
        top1, top5 = accuracy(output, target, topk=(1, 5))
        batch = images.size(0)
        total += batch
        top1_sum += float(top1[0].item()) * batch
        top5_sum += float(top5[0].item()) * batch
    if total == 0:
        raise RuntimeError("Validation loader produced no samples")
    return {
        "top1": top1_sum / total,
        "top5": top5_sum / total,
        "num_samples": float(total),
    }


def stochastic_delta(model: VFMImageNetClassifier, loader: DataLoader) -> float:
    images, _target = next(iter(loader))
    images = images.cuda(non_blocking=True)
    with torch.no_grad():
        model.eval()
        full_logits = model(images)
        model.train()
        drop_logits = model(images)
    return float((full_logits - drop_logits).abs().mean().item())


def configure_trainable_params(
    model: VFMImageNetClassifier,
    train_scope: str,
    lr_backbone: float,
    lr_head: float,
) -> tuple[list[dict[str, Any]], list[str], int, int]:
    if not hasattr(model, "probe"):
        raise RuntimeError(f"{model.vfm_id} classifier has no trainable probe/head")

    head_param_ids = {id(param) for param in model.probe.parameters()}
    model.requires_grad_(False)
    backbone_named_params = [
        (name, param) for name, param in model.named_parameters() if id(param) not in head_param_ids
    ]

    if train_scope == "full":
        for _name, param in backbone_named_params:
            param.requires_grad_(True)
    elif train_scope == "head_norm":
        for module_name, module in model.named_modules():
            if not isinstance(module, NORM_TYPES):
                continue
            for param_name, param in module.named_parameters(recurse=False):
                if id(param) in head_param_ids or param_name not in {"weight", "bias"}:
                    continue
                param.requires_grad_(True)
    elif train_scope != "head_only":
        raise ValueError(f"Unknown train_scope: {train_scope}")

    model.probe.requires_grad_(True)
    backbone_trainable = [(name, param) for name, param in backbone_named_params if param.requires_grad]
    head_trainable = [
        (f"probe.{name}", param) for name, param in model.probe.named_parameters() if param.requires_grad
    ]
    if train_scope in {"full", "head_norm"} and not backbone_trainable:
        raise RuntimeError(f"No backbone parameters selected for train_scope={train_scope}")
    if not head_trainable:
        raise RuntimeError("No head/probe parameters selected for source training")

    param_groups: list[dict[str, Any]] = []
    if backbone_trainable:
        param_groups.append({"params": [param for _name, param in backbone_trainable], "lr": lr_backbone})
    param_groups.append({"params": [param for _name, param in head_trainable], "lr": lr_head})
    trainable_names = [name for name, _param in backbone_trainable] + [
        name for name, _param in head_trainable
    ]
    backbone_count = sum(param.numel() for _name, param in backbone_trainable)
    head_count = sum(param.numel() for _name, param in head_trainable)
    return param_groups, trainable_names, backbone_count, head_count


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float) -> LambdaLR:
    warmup_steps = int(total_steps * warmup_fraction)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vfm", required=True)
    parser.add_argument("--output-root", default="runs/source")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--init-source-ckpt", default=None)
    parser.add_argument("--target-size", type=int, default=224)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=10)
    parser.add_argument("--max-val-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-scope", choices=("full", "head_norm", "head_only"), default="full")
    parser.add_argument("--lr", type=float, default=None, help="Deprecated alias for --lr-head.")
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--min-stochastic-delta", type=float, default=1e-7)
    parser.add_argument("--min-top1", type=float, default=0.0)
    parser.add_argument(
        "--mark-paper-usable-source",
        action="store_true",
        help="Record a completed source training run in the manifest.",
    )
    parser.add_argument(
        "--allow-random-head",
        action="store_true",
        help="Allow a random ImageNet head when no source head checkpoint exists; source-training only.",
    )
    return parser.parse_args()


def source_protocol(args: argparse.Namespace) -> str:
    if args.init_source_ckpt:
        suffix = "from_bootstrap"
    elif args.allow_random_head:
        suffix = "from_random_head"
    else:
        suffix = "from_default_head"
    if args.train_scope == "full":
        prefix = "full_parameter_source_training"
    elif args.train_scope == "head_norm":
        prefix = "head_norm_source_training"
    else:
        prefix = "head_only_source_training"
    if args.max_train_batches > 0:
        prefix += "_smoke"
    return f"{prefix}_{suffix}"


def main() -> int:
    args = parse_args()
    if args.lr is not None:
        args.lr_head = args.lr
    set_seed(args.seed)
    start = time.time()
    source_dir = ROOT / args.output_root / args.vfm / "classification" / "source" / args.run_id
    log_dir = ROOT / args.output_root / "logs" / args.vfm / "classification" / "source" / args.run_id
    source_ckpt = source_dir / "source_checkpoint.pth"
    status_path = log_dir / "status.tsv"
    result_path = log_dir / "source_head_train_smoke.json"
    manifest_path = (
        ROOT
        / args.output_root
        / "manifests"
        / f"{args.vfm}__classification__source__source_head_train__{args.run_id}.json"
    )
    for path in (source_dir, log_dir, manifest_path.parent):
        path.mkdir(parents=True, exist_ok=True)

    write_status(
        status_path,
        {"event": "start", "status": "running", "value": args.run_id, "time": time.strftime("%FT%T%z")},
    )
    try:
        data_root = resolve_imagenet_root(args.data_root)
        train_loader, val_loader = build_loaders(
            data_root,
            args.vfm,
            args.target_size,
            args.batch_size,
            args.workers,
        )
        model = VFMImageNetClassifier(
            args.vfm,
            drop_path_rate=args.drop_path_rate,
            source_ckpt=args.init_source_ckpt,
            allow_random_head=args.allow_random_head,
        ).cuda()
        param_groups, trainable_names, backbone_param_count, head_param_count = configure_trainable_params(
            model,
            args.train_scope,
            args.lr_backbone,
            args.lr_head,
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        total_steps = len(train_loader) * args.epochs
        if args.max_train_batches > 0:
            total_steps = min(len(train_loader), args.max_train_batches) * args.epochs
        scheduler = build_scheduler(optimizer, total_steps, args.warmup_fraction)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        steps = 0
        last_loss = None
        model.train()
        for epoch in range(args.epochs):
            iterator = tqdm(train_loader, desc=f"source-head epoch {epoch + 1}/{args.epochs}", leave=False)
            for batch_idx, (images, target) in enumerate(iterator, start=1):
                if args.max_train_batches > 0 and batch_idx > args.max_train_batches:
                    break
                images = images.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                model.train()
                output = model(images)
                # Algorithm 1, lines 2–4. Update the backbone and task head on the labeled sampled path.
                loss = criterion(output, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                steps += 1
                last_loss = float(loss.item())
                iterator.set_postfix(loss=f"{last_loss:.4f}")

        parity = evaluate(model, val_loader, args.max_val_batches)
        delta = stochastic_delta(model, val_loader)
        payload_ckpt = model.source_checkpoint_payload(
            include_backbone_state=args.train_scope in {"full", "head_norm"}
        )
        protocol = source_protocol(args)
        blockers = []
        if delta <= args.min_stochastic_delta:
            blockers.append(f"stochastic diagnostic delta too small: {delta:.6g}")
        if steps <= 0:
            blockers.append(f"no source-head training steps completed: steps={steps}")
        if parity["top1"] < args.min_top1:
            blockers.append(
                f"source parity Top-1 below threshold: {parity['top1']:.4f} < {args.min_top1:.4f}"
            )
        status = "passed" if not blockers else "blocked"
        blocker = None if status == "passed" else "; ".join(blockers)
        paper_usable_source = (
            status == "passed"
            and args.max_train_batches == 0
            and args.max_val_batches == 0
            and args.drop_path_rate > 0
            and args.train_scope == "full"
            and steps > 0
            and args.mark_paper_usable_source
        )
        payload_ckpt.update(
            {
                "source_protocol": protocol,
                "paper_usable_source": paper_usable_source,
                "trained_steps": steps,
                "init_source_ckpt": args.init_source_ckpt,
                "train_scope": args.train_scope,
                "trainable_param_names": trainable_names,
            }
        )
        torch.save(payload_ckpt, source_ckpt)
        payload = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "classification",
            "stage": "source_task_head_training",
            "gate": "gate1_classification_source_training_smoke",
            "run_id": args.run_id,
            "status": status,
            "blocker": blocker,
            "paper_usable_source": paper_usable_source,
            "source_protocol": protocol,
            "train_scope": args.train_scope,
            "drop_path_rate": args.drop_path_rate,
            "lr_backbone": args.lr_backbone,
            "lr_head": args.lr_head,
            "weight_decay": args.weight_decay,
            "warmup_fraction": args.warmup_fraction,
            "seed": args.seed,
            "min_top1": args.min_top1,
            "source_checkpoint": rel(source_ckpt),
            "init_source_ckpt": args.init_source_ckpt,
            "allow_random_head": args.allow_random_head,
            "data_root": str(data_root),
            "trained_steps": steps,
            "trainable_backbone_params": backbone_param_count,
            "trainable_head_params": head_param_count,
            "last_loss": last_loss,
            "parity": parity,
            "stochastic_diagnostic": {
                "full_vs_stochastic_mean_abs": delta,
                "drop_path_modules": model.drop_path_modules(),
            },
            "seconds": time.time() - start,
            "log_dir": rel(log_dir),
            "status_file": rel(status_path),
        }
        result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        write_status(
            status_path,
            {
                "event": "end",
                "status": status,
                "value": f"steps={steps},top1={parity['top1']:.4f},delta={delta:.6g}",
                "time": time.strftime("%FT%T%z"),
            },
        )
        print(json.dumps(payload, indent=2))
        return 0 if status == "passed" else 2
    except Exception as exc:
        payload = {
            "schema_version": 1,
            "vfm_id": args.vfm,
            "task": "classification",
            "stage": "source_task_head_training",
            "gate": "gate1_classification_source_training_smoke",
            "run_id": args.run_id,
            "status": "blocked",
            "blocker": str(exc),
            "paper_usable_source": False,
            "seconds": time.time() - start,
            "log_dir": rel(log_dir),
            "status_file": rel(status_path),
        }
        result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        write_status(
            status_path,
            {"event": "end", "status": "blocked", "value": str(exc), "time": time.strftime("%FT%T%z")},
        )
        print(json.dumps(payload, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
