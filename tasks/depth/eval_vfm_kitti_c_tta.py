#!/usr/bin/env python3
"""Exploratory KITTI-C depth TTA for KITTI-source VFM bin checkpoints."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tasks.cli import parse_tta_args
from tasks.depth.eval_dinov3_kitti_c_tta import (
    ALL_CORRUPTIONS,
    METRIC_KEYS,
    STAGE,
    KittiCDataset,
    KittiRecord,
    audit_domains,
    kb_box,
    load_depth_meters,
    original_garg_mask,
    read_records,
    resolve_kitti_c_root,
    sample_metrics,
)
from tasks.depth.eval_vfm_tta import (
    DepthAdapter as GenericDepthAdapter,
)
from tasks.depth.eval_vfm_tta import (
    configure_adaptation_model,
    keep_batchnorm_eval,
    load_vfm_depth_model,
)

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vfm", required=True, choices=("dinov2_vitb14", "beit_base_patch16", "ibot_vitb16")
    )
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--kitti-c-root", type=Path, default=Path("data/robodepth-kitti-c/kitti_c"))
    parser.add_argument(
        "--val-split", type=Path, default=ROOT / "data/kitti_depth/bts/eigen_test_files_with_gt.txt"
    )
    parser.add_argument("--val-depth-root", type=Path, default=Path("data/KITTI_DEPTH/val"))
    parser.add_argument("--train-depth-root", type=Path, default=Path("data/KITTI_DEPTH/train"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=(
            "no_adapt",
            "fate",
            "tent",
            "eata",
            "eata_fisher_fallback",
            "sar",
            "sar_fallback",
            "spa",
        ),
        required=True,
    )
    parser.add_argument("--corruptions", default="contrast")
    parser.add_argument("--severities", default="5")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--input-height", type=int, default=0, help="0 derives the value from checkpoint metadata"
    )
    parser.add_argument(
        "--input-width", type=int, default=0, help="0 derives the value from checkpoint metadata"
    )
    parser.add_argument("--max-samples-per-domain", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--episodic", action="store_true")
    parser.add_argument(
        "--kl-direction", choices=("teacher_to_student", "student_to_teacher"), default="teacher_to_student"
    )
    parser.add_argument("--depth-kl-space", choices=("prob", "depth_weighted_prob"), default="prob")
    parser.add_argument("--eata-margin", type=float, default=-1.0)
    parser.add_argument("--eata-d-margin", type=float, default=0.05)
    parser.add_argument("--eata-fisher-path", type=Path, default=None)
    parser.add_argument("--fisher-alpha", type=float, default=2000.0)
    parser.add_argument("--sar-margin", type=float, default=-1.0)
    parser.add_argument("--sar-rho", type=float, default=0.05)
    parser.add_argument("--sar-reset-threshold", type=float, default=0.2)
    parser.add_argument("--spa-alpha", type=float, default=0.2)
    parser.add_argument("--spa-mask-ratio", type=float, default=0.2)
    parser.add_argument("--spa-gamma", type=float, default=0.1)
    parser.add_argument("--spa-regression-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--min-depth", type=float, default=0.001)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--eval-log-interval", type=int, default=40)
    parser.add_argument("--no-save-per-sample", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    return parse_tta_args(parser, "depth")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def check_cuda_policy() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")


def native_probabilities(model: nn.Module, logits: torch.Tensor) -> torch.Tensor:
    strategy = getattr(model, "norm_strategy")
    if strategy == "linear":
        weights = F.relu(logits) + 0.1
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    if strategy == "softmax":
        return logits.softmax(dim=1)
    if strategy == "sigmoid":
        weights = logits.sigmoid()
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"Unsupported norm_strategy={strategy!r}")


class TaskNativeDepthAdapter:
    def __init__(self, model: nn.Module, method: str, args: argparse.Namespace):
        self.model = model
        self.method = method
        self.args = args
        self.source_state = copy.deepcopy(model.state_dict())
        self.optimizer: torch.optim.Optimizer | None = None
        self.optimizer_state: dict[str, Any] | None = None
        self.params: list[nn.Parameter] = []
        self.param_names: list[str] = []
        self.losses: list[float] = []
        self.grad_norms: list[float] = []
        self.update_norms: list[float] = []
        self.configure()

    def configure(self) -> None:
        self.model.load_state_dict(self.source_state, strict=True)
        if self.method == "no_adapt":
            self.model.eval().requires_grad_(False)
            return
        self.params, self.param_names = configure_adaptation_model(self.model, self.method)
        self.optimizer = torch.optim.SGD(self.params, lr=self.args.lr, momentum=0.9)
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())

    def reset_domain(self) -> None:
        self.model.load_state_dict(self.source_state, strict=True)
        if self.method == "no_adapt":
            self.model.eval().requires_grad_(False)
            return
        self.params, self.param_names = configure_adaptation_model(self.model, self.method)
        assert self.optimizer is not None and self.optimizer_state is not None
        self.optimizer.load_state_dict(self.optimizer_state)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.method == "no_adapt":
            self.model.eval()
            with torch.no_grad():
                return self.model.forward_logits(images).float()
        output = None
        for _ in range(self.args.steps):
            output = self._fate_step(images)
        assert output is not None
        return output

    @torch.enable_grad()
    def _fate_step(self, images: torch.Tensor) -> torch.Tensor:
        assert self.optimizer is not None
        self.model.eval()
        with torch.no_grad():
            teacher_logits = self.model.forward_logits(images).float()
            teacher_prob = native_probabilities(self.model, teacher_logits)
        before = [param.detach().clone() for param in self.params]
        self.model.train()
        keep_batchnorm_eval(self.model)
        student_logits = self.model.forward_logits(images).float()
        student_prob = native_probabilities(self.model, student_logits)
        loss = (
            F.kl_div(student_prob.clamp_min(1e-8).log(), teacher_prob, reduction="none").sum(dim=1).mean()
        )
        loss.backward()
        grad_sq = sum(
            (param.grad.detach().float().square().sum() for param in self.params if param.grad is not None),
            torch.zeros((), device=images.device),
        )
        self.optimizer.step()
        with torch.no_grad():
            update_sq = sum(
                ((param - old).float().square().sum() for param, old in zip(self.params, before)),
                torch.zeros((), device=images.device),
            )
        self.optimizer.zero_grad(set_to_none=True)
        self.losses.append(float(loss.detach().item()))
        self.grad_norms.append(float(grad_sq.sqrt().item()))
        self.update_norms.append(float(update_sq.sqrt().item()))
        return teacher_logits.detach()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "num_updates": len(self.losses),
            "mean_soft_kl": float(np.mean(self.losses)) if self.losses else None,
            "mean_grad_norm": float(np.mean(self.grad_norms)) if self.grad_norms else None,
            "mean_update_norm": float(np.mean(self.update_norms)) if self.update_norms else None,
            "num_adapt_param_tensors": len(self.param_names),
            "first_adapt_params": self.param_names[:8],
        }


def evaluate_domain(
    adapter: GenericDepthAdapter,
    records: list[KittiRecord],
    root: Path,
    corruption: str,
    severity: int,
    input_hw: tuple[int, int],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    dataset = KittiCDataset(records, root, corruption, severity, input_hw)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    rows: list[dict[str, Any]] = []
    start = time.time()
    for step, (images, _support, indices, image_paths) in enumerate(loader, start=1):
        images = images.cuda(non_blocking=True)
        logits = adapter.forward(images)
        pred_batch = adapter.model.logits_to_depth(logits)
        for batch_index, record_index in enumerate(indices.tolist()):
            record = records[record_index]
            gt_np = load_depth_meters(record.depth)
            gt_h, gt_w = gt_np.shape
            top, bottom, left, right = kb_box(gt_h, gt_w)
            crop_gt = torch.from_numpy(gt_np[top:bottom, left:right]).cuda(non_blocking=True)
            pred = F.interpolate(
                pred_batch[batch_index : batch_index + 1],
                size=crop_gt.shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            pred = pred.clamp(args.min_depth, args.max_depth)
            garg = torch.from_numpy(original_garg_mask(gt_h, gt_w)[top:bottom, left:right]).cuda(
                non_blocking=True
            )
            valid = garg & torch.isfinite(crop_gt) & (crop_gt > args.min_depth) & (crop_gt < args.max_depth)
            rows.append(
                {
                    "split_line": record.split_line,
                    "corruption": corruption,
                    "severity": severity,
                    "image": image_paths[batch_index],
                    "valid_pixels": int(valid.sum().item()),
                    **sample_metrics(crop_gt, pred, valid),
                }
            )
        if args.eval_log_interval > 0 and (
            step == 1 or step % args.eval_log_interval == 0 or step == len(loader)
        ):
            print(
                f"[{args.method}] {corruption}/{severity} batch={step}/{len(loader)} samples={len(rows)} abs_rel={np.nanmean([row['abs_rel'] for row in rows]):.6f}",
                flush=True,
            )
    return rows, time.time() - start


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.steps <= 0:
        raise SystemExit("--batch-size and --steps must be positive")
    corruptions = parse_csv(args.corruptions)
    unknown = sorted(set(corruptions) - set(ALL_CORRUPTIONS) - {"clean"})
    if unknown:
        raise SystemExit(f"Unknown KITTI-C corruptions: {unknown}")
    severities = [int(value) for value in parse_csv(args.severities)]
    if any(value not in range(1, 6) for value in severities):
        raise SystemExit("--severities must contain values from 1 to 5")
    domains = [(corruption, 0) for corruption in corruptions if corruption == "clean"]
    domains.extend(
        (corruption, severity)
        for corruption in corruptions
        if corruption != "clean"
        for severity in severities
    )

    payload = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    checkpoint_size = payload.get("img_size", [352, 1120])
    if not isinstance(checkpoint_size, (list, tuple)) or len(checkpoint_size) != 2:
        checkpoint_size = [int(checkpoint_size), int(checkpoint_size)]
    input_hw = (
        args.input_height or int(checkpoint_size[0]),
        args.input_width or int(checkpoint_size[1]),
    )
    if input_hw != tuple(int(value) for value in checkpoint_size):
        raise RuntimeError(
            f"Input size {input_hw} does not match source checkpoint protocol {checkpoint_size}"
        )
    if (
        abs(float(payload.get("min_depth", -1)) - args.min_depth) > 1e-9
        or abs(float(payload.get("max_depth", -1)) - args.max_depth) > 1e-9
    ):
        raise RuntimeError("Evaluation min/max depth does not match checkpoint metadata")

    root = resolve_kitti_c_root(args.kitti_c_root)
    records, split_report = read_records(args.val_split, (args.val_depth_root, args.train_depth_root))
    if args.max_samples_per_domain > 0:
        records = records[: args.max_samples_per_domain]
    audit = audit_domains(records, root, domains)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "data_audit.json",
        {"split": split_report, "selected_records": len(records), **audit},
    )
    if not audit["complete"]:
        raise RuntimeError("KITTI-C audit failed; see data_audit.json")

    protocol = {
        "line_status": STAGE,
        "source": f"KITTI Eigen metric-depth {args.vfm} final source checkpoint",
        "target": "official RoboDepth KITTI-C archive",
        "samples_per_domain": len(records),
        "split_policy": "BTS Eigen test rows with available KITTI metric GT (652 of 697)",
        "input_preprocessing": f"source-matched scaled KB crop, then resize to {input_hw[0]}x{input_hw[1]}",
        "valid_mask": f"original-coordinate KB crop intersected with Garg crop and {args.min_depth} < depth < {args.max_depth}m",
        "depth_unit": "KITTI uint16 PNG divided by 256",
        "metric_scaling": "metric prediction; no median scaling",
        "metric_aggregation": "per-image metrics averaged over samples",
        "prediction_timing": "online prequential prediction before update",
        "spa": (
            {
                "paper_section": "monocular_3d_object_detection_regression_extension",
                "alpha": args.spa_alpha,
                "mask_ratio": args.spa_mask_ratio,
                "gamma": args.spa_gamma,
                "metric_depth_l1_weight": args.spa_regression_weight,
                "optimizer": "SGD(momentum=0.9)",
                "target_gt_or_eval_mask_used_for_adaptation": False,
            }
            if args.method == "spa"
            else "not used"
        ),
        "reset_policy": "reset source model and optimizer at each corruption/severity boundary",
        "adaptation_scope": "normalization affine parameters only",
        "soft_kl_distribution": f"source-decoder-native {payload.get('norm_strategy')} bin probabilities",
        "baseline_entropy_distribution": f"source-decoder-native {payload.get('norm_strategy')} bin probabilities",
        "baseline_optimizer": "SGD momentum=0.9; SAR uses SAM rho=0.05 over SGD",
        "baseline_margin": "canonical 0.4*log(256); fixed, not target-tuned",
        "eata_fisher_fallback": (
            {
                "artifact": str(args.eata_fisher_path),
                "alpha": args.fisher_alpha,
                "empty_selection_fallback": "use complete current batch",
            }
            if args.method == "eata_fisher_fallback"
            else "not used"
        ),
        "sar_fallback": args.method == "sar_fallback",
        "checkpoint_format": payload.get("format"),
    }
    write_json(args.output_dir / "protocol.json", protocol)
    if args.audit_only:
        return 0

    check_cuda_policy()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, _ = load_vfm_depth_model(args.vfm, args.source_checkpoint, "cuda")
    adapter = GenericDepthAdapter(model, args.method, args)
    all_rows: list[dict[str, Any]] = []
    domain_results: list[dict[str, Any]] = []
    for corruption, severity in domains:
        adapter.reset_domain()
        rows, seconds = evaluate_domain(adapter, records, root, corruption, severity, input_hw, args)
        all_rows.extend(rows)
        domain_results.append(
            {
                "corruption": corruption,
                "severity": severity,
                "num_samples": len(rows),
                "seconds": seconds,
                **{key: float(np.nanmean([row[key] for row in rows])) for key in METRIC_KEYS},
            }
        )
    mean = {key: float(np.nanmean([row[key] for row in all_rows])) for key in METRIC_KEYS}
    result = {
        "status": "completed",
        "line_status": STAGE,
        "method": args.method,
        "mean": mean,
        "num_samples": len(all_rows),
        "num_domains": len(domains),
        "domains": domain_results,
        "adaptation_diagnostics": adapter.diagnostics(),
        "protocol": protocol,
        "args": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
    }
    write_json(args.output_dir / f"results_{args.method}.json", result)
    if not args.no_save_per_sample:
        fields = ("split_line", "corruption", "severity", "image", "valid_pixels", *METRIC_KEYS)
        with (args.output_dir / f"per_sample_{args.method}.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_rows)
    print(
        json.dumps(
            {"method": args.method, "mean": mean, "diagnostics": result["adaptation_diagnostics"]}, indent=2
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
