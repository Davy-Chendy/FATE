#!/usr/bin/env python3
"""Finetune on KITTI Eigen using raw RGB frames and aligned depth maps."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.vfm_depth import VFMDepthModel
from scripts.train_dinov3_kitti_depth import (
    DEFAULT_KITTI_DEPTH_ROOT,
    DEFAULT_KITTI_RAW_ROOT,
    STAGE,
    KittiDepthEvalDataset,
    KittiDepthTrainDataset,
    ProtocolError,
    check_cuda_policy,
    evaluate,
    json_default,
    make_train_valid_mask,
    parse_depth_unit,
    raw_depth_stats,
    read_split,
    verify_records,
    write_json,
)
from tasks.segmentation.train_source import collect_backbone_trainable_params

DEFAULT_DINOV3_REPO = ROOT / "external" / "dinov3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VFM KITTI Eigen depth source trainer")
    parser.add_argument(
        "--vfm", required=True, choices=["dinov2_vitb14", "beit_base_patch16", "ibot_vitb16"]
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--kitti-root", type=Path, default=DEFAULT_KITTI_RAW_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_KITTI_RAW_ROOT)
    parser.add_argument("--train-depth-root", type=Path, default=DEFAULT_KITTI_DEPTH_ROOT / "train")
    parser.add_argument("--val-depth-root", type=Path, default=DEFAULT_KITTI_DEPTH_ROOT / "val")
    parser.add_argument(
        "--train-split", type=Path, default=ROOT / "data/kitti_depth/bts/eigen_train_files_with_gt.txt"
    )
    parser.add_argument(
        "--val-split", type=Path, default=ROOT / "data/kitti_depth/bts/eigen_test_files_with_gt.txt"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/runs/depth_kitti_vfm")
    parser.add_argument("--log-json", type=Path, default=None)

    parser.add_argument("--dinov3-repo", type=Path, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--model-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument(
        "--backbone-out-layers", default="four_even", choices=["last", "four_last", "four_even"]
    )
    parser.add_argument("--head-hidden-channels", type=int, default=256)
    parser.add_argument("--head-type", default="continuous", choices=["continuous", "bin"])
    parser.add_argument("--num-depth-bins", type=int, default=256)
    parser.add_argument("--bins-strategy", default="linear", choices=["linear", "log"])
    parser.add_argument("--norm-strategy", default="linear", choices=["linear", "softmax", "sigmoid"])
    parser.add_argument("--trainable-scope", default="full", choices=["full", "head_norm"])

    parser.add_argument("--input-height", type=int, default=352)
    parser.add_argument("--input-width", type=int, default=1120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=64)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=321)

    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--gradient-clip", type=float, default=35.0)
    parser.add_argument("--warmup-iters", type=int, default=0)
    parser.add_argument("--warmup-ratio", type=float, default=1e-6)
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
    parser.add_argument("--depth-unit", default="256", help="'256', '1000', '1', or 'auto'")
    parser.add_argument("--strict-unit-check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-horizontal-flip-prob", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer):
    total_iters = args.scheduler_total_iters or args.max_iters
    warmup = args.warmup_iters
    if warmup <= 0:
        warmup = min(max(1, total_iters // 3), total_iters)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            alpha = float(step) / float(max(1, warmup))
            return args.warmup_ratio + (1.0 - args.warmup_ratio) * alpha
        progress = float(step - warmup) / float(max(1, total_iters - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_loss(args: argparse.Namespace):
    if not args.dinov3_repo.exists():
        raise ProtocolError(f"Missing local DINOv3 repo for SigLoss: {args.dinov3_repo}")
    sys.path.insert(0, str(args.dinov3_repo))
    from dinov3.eval.depth.loss import SigLoss

    return SigLoss(warm_up=True, warm_iter=min(100, max(1, args.max_iters)))


def trainable_count(params: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(param.numel() for param in params))


def build_model(args: argparse.Namespace, device: torch.device) -> VFMDepthModel:
    img_size = (args.input_height, args.input_width)
    model = VFMDepthModel(
        args.vfm,
        drop_path_rate=args.drop_path_rate,
        img_size=img_size,
        backbone_out_layers=args.backbone_out_layers,
        head_hidden_channels=args.head_hidden_channels,
        head_type=args.head_type,
        num_depth_bins=args.num_depth_bins,
        bins_strategy=args.bins_strategy,
        norm_strategy=args.norm_strategy,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )
    model.to(device)
    model.train()
    return model


def checkpoint_payload(
    args: argparse.Namespace,
    model: VFMDepthModel,
    metrics: dict[str, Any],
    trainable_names: list[str],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    args.img_size = [args.input_height, args.input_width]
    payload = model.checkpoint_payload(args, metrics, trainable_names)
    payload["format"] = "vfm_depth_kitti_exploratory_source_v1"
    payload["line_status"] = STAGE
    payload["paper_usable_source"] = False
    payload["source_protocol"] = protocol
    return payload


def protocol_payload(
    args: argparse.Namespace, run_dir: Path, depth_scale: float, unit_report: dict[str, Any]
) -> dict[str, Any]:
    return {
        "line_status": STAGE,
        "paper_usable_source": False,
        "source": "KITTI Eigen metric-depth source candidate",
        "model": {
            "vfm": args.vfm,
            "drop_path_rate": args.drop_path_rate,
            "depth_head": args.head_type,
            "head_hidden_channels": args.head_hidden_channels,
            "backbone_out_layers": args.backbone_out_layers,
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
            "lr_backbone": args.lr_backbone,
            "lr_head": args.lr_head,
            "betas": [args.beta1, args.beta2],
            "weight_decay": args.weight_decay,
            "gradient_clip": args.gradient_clip,
            "scheduler": "warmup_cosine",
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
    run_id = args.run_id or time.strftime(f"{args.vfm}_kitti_%Y%m%d_%H%M%S")
    run_dir = args.output_dir / args.vfm / run_id
    log_json = args.log_json or (run_dir / "summary.json")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "line_status": STAGE,
        "run_id": run_id,
        "vfm": args.vfm,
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
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=max(0, min(args.num_workers, 2)),
            pin_memory=device.type == "cuda",
        )
        if len(train_loader) == 0:
            raise ProtocolError("Train loader is empty; lower --batch-size or check split")

        model = build_model(args, device)
        criterion = build_loss(args)
        backbone_params, backbone_names = collect_backbone_trainable_params(
            model.backbone, args.trainable_scope
        )
        head_params = list(model.depth_head.parameters())
        head_names = [f"depth_head.{name}" for name, _ in model.depth_head.named_parameters()]
        trainable_params = backbone_params + head_params
        trainable_names = [f"backbone.{name}" for name in backbone_names] + head_names
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": backbone_params,
                    "lr": args.lr_backbone,
                    "betas": (args.beta1, args.beta2),
                    "weight_decay": args.weight_decay,
                },
                {
                    "params": head_params,
                    "lr": args.lr_head,
                    "betas": (args.beta1, args.beta2),
                    "weight_decay": args.weight_decay,
                },
            ]
        )
        scheduler = build_scheduler(args, optimizer)
        amp_dtype = torch.bfloat16 if args.model_dtype == "bfloat16" else None

        manifest["model_params"] = {
            "trainable_backbone": trainable_count(backbone_params),
            "trainable_head": trainable_count(head_params),
            "total": int(sum(p.numel() for p in model.parameters())),
        }
        manifest["drop_path_modules"] = model.drop_path_modules()[:16]
        manifest["status"] = "training_started"
        write_json(log_json, manifest)

        step = 0
        train_iter = iter(train_loader)
        losses: list[float] = []
        latest_eval = None
        best_abs_rel = float("inf")
        best_path = run_dir / "best_checkpoint.pth"
        while step < args.max_iters:
            try:
                images, depth_gt, _paths = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, depth_gt, _paths = next(train_iter)
            images = images.to(device, non_blocking=True)
            depth_gt = depth_gt.to(device, non_blocking=True)
            valid_mask = make_train_valid_mask(
                depth_gt, min_depth=args.train_min_depth, max_depth=args.max_depth
            )
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                raise ProtocolError("Training batch has zero valid KITTI depth pixels under train mask")

            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype is not None)
            ):
                pred = model(images).float()
                if pred.shape[-2:] != depth_gt.shape[-2:]:
                    pred = F.interpolate(
                        pred, size=depth_gt.shape[-2:], mode="bilinear", align_corners=False
                    )
                pred = torch.clamp(pred, min=args.min_depth, max=args.max_depth)
                loss = criterion(pred, depth_gt, valid_mask)
            if not torch.isfinite(loss):
                raise ProtocolError(f"Non-finite loss at step {step + 1}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.gradient_clip)
            optimizer.step()
            scheduler.step()

            step += 1
            losses.append(float(loss.item()))
            if step == 1 or step % 10 == 0:
                print(
                    f"[KITTI VFM source] vfm={args.vfm} step={step}/{args.max_iters} "
                    f"loss={loss.item():.5f} grad_norm={float(grad_norm):.3f} "
                    f"lr_bb={optimizer.param_groups[0]['lr']:.3e} lr_head={optimizer.param_groups[1]['lr']:.3e} "
                    f"valid={n_valid}",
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
                    max_batches=args.max_val_batches,
                )
                print(
                    f"[KITTI VFM source] vfm={args.vfm} eval step={step} {latest_eval['metrics']}",
                    flush=True,
                )
                manifest["latest_eval"] = latest_eval
                write_json(log_json, manifest)
                abs_rel = float(latest_eval["metrics"]["abs_rel"])
                if abs_rel < best_abs_rel:
                    best_abs_rel = abs_rel
                    run_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        checkpoint_payload(args, model, latest_eval, trainable_names, manifest["protocol"]),
                        best_path,
                    )

            should_save = args.save_every > 0 and (step == args.max_iters or step % args.save_every == 0)
            if should_save:
                run_dir.mkdir(parents=True, exist_ok=True)
                save_path = run_dir / f"checkpoint_step{step:08d}.pth"
                torch.save(
                    checkpoint_payload(
                        args, model, latest_eval or {}, trainable_names, manifest["protocol"]
                    ),
                    save_path,
                )
                manifest["latest_checkpoint"] = save_path
                write_json(log_json, manifest)

        manifest["status"] = "completed_smoke" if args.max_iters <= 500 else "completed_training"
        manifest["loss"] = {"first": losses[0], "last": losses[-1], "mean": float(np.mean(losses))}
        manifest["latest_eval"] = latest_eval
        manifest["best_checkpoint"] = best_path if best_path.exists() else None
        manifest["paper_usable_source"] = False
        write_json(log_json, manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True, default=json_default), flush=True)
        return 0

    except Exception as exc:
        manifest["status"] = "blocked_protocol_gate" if isinstance(exc, ProtocolError) else "failed"
        manifest["error"] = str(exc)
        manifest["paper_usable_source"] = False
        write_json(log_json, manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True, default=json_default), flush=True)
        return 2 if isinstance(exc, ProtocolError) else 1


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
