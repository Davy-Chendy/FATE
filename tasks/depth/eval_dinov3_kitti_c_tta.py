#!/usr/bin/env python3
"""Exploratory KITTI-source DINOv3 depth TTA on RoboDepth KITTI-C."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from tasks.cli import parse_tta_args
from tasks.depth.dinov3_kitti import (
    DepthAdapter,
    build_depther,
    check_cuda_policy,
    scores_to_depth,
)

ROOT = Path(__file__).resolve().parents[2]
STAGE = "evaluation"
GARG_CROP = (0.40810811, 0.99189189, 0.03594771, 0.96405229)
ALL_CORRUPTIONS = (
    "brightness",
    "dark",
    "fog",
    "frost",
    "snow",
    "contrast",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "elastic_transform",
    "color_quant",
    "gaussian_noise",
    "impulse_noise",
    "shot_noise",
    "iso_noise",
    "pixelate",
    "jpeg_compression",
)
METRIC_KEYS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3", "mae")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dinov3-repo", type=Path, default=ROOT / "external/dinov3")
    parser.add_argument("--backbone", default="dinov3_vitb16")
    parser.add_argument(
        "--backbone-weights",
        type=Path,
        default=ROOT / "checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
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
    parser.add_argument("--corruptions", default=",".join(ALL_CORRUPTIONS))
    parser.add_argument("--severities", default="1,2,3,4,5")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--input-height", type=int, default=352)
    parser.add_argument("--input-width", type=int, default=1120)
    parser.add_argument("--max-samples-per-domain", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=1)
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
    parser.add_argument(
        "--adaptation-scope",
        choices=("all_norm", "backbone_norm"),
        default="all_norm",
    )
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument(
        "--tta-drop-path-profile",
        choices=("checkpoint_constant", "linear_to_rate"),
        default="checkpoint_constant",
    )
    parser.add_argument(
        "--backbone-out-layers",
        choices=("auto", "LAST", "FOUR_LAST", "FOUR_EVEN_INTERVALS"),
        default="auto",
    )
    parser.add_argument(
        "--decoder-use-batchnorm",
        choices=("auto", "true", "false"),
        default="auto",
    )
    parser.add_argument(
        "--decoder-norm",
        choices=("auto", "syncbn", "identity", "groupnorm"),
        default="auto",
    )
    parser.add_argument("--autocast-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument(
        "--soft-kl-space",
        choices=("decoder_native", "historical_raw_softmax"),
        default="decoder_native",
        help="historical_raw_softmax is diagnostic-only compatibility with the legacy NYU-C evaluator",
    )
    parser.add_argument(
        "--soft-kl-spatial-support",
        choices=("full", "garg"),
        default="full",
        help="garg checks the crop geometry using image dimensions",
    )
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
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_kitti_c_root(path: Path) -> Path:
    candidates = (path, path / "kitti_c")
    for candidate in candidates:
        if (candidate / "contrast").is_dir() or (candidate / "clean").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find extracted RoboDepth kitti_c under {path}")


@dataclass(frozen=True)
class KittiRecord:
    split_line: int
    image_rel: Path
    depth: Path


def read_records(
    split_path: Path, depth_roots: tuple[Path, ...]
) -> tuple[list[KittiRecord], dict[str, Any]]:
    records: list[KittiRecord] = []
    skipped_without_dense_gt = 0
    missing_depths: list[str] = []
    lines = split_path.read_text(encoding="utf-8").splitlines()
    for line_index, raw_line in enumerate(lines):
        fields = raw_line.split()
        if len(fields) < 2:
            continue
        if fields[1].lower() == "none":
            skipped_without_dense_gt += 1
            continue
        candidates = [root / fields[1] for root in depth_roots]
        depth = next((candidate for candidate in candidates if candidate.is_file()), None)
        if depth is None:
            missing_depths.append(" | ".join(str(candidate) for candidate in candidates))
            continue
        records.append(KittiRecord(line_index, Path(fields[0]), depth))
    if missing_depths:
        raise FileNotFoundError(
            f"Missing {len(missing_depths)} KITTI metric GT files; first={missing_depths[0]}"
        )
    if not records:
        raise RuntimeError(f"No KITTI records with metric GT in {split_path}")
    return records, {
        "split_rows": len(lines),
        "records_with_metric_gt": len(records),
        "skipped_without_dense_gt": skipped_without_dense_gt,
        "depth_roots": [str(root) for root in depth_roots],
    }


def domain_image_path(root: Path, corruption: str, severity: int, image_rel: Path) -> Path:
    if corruption == "clean":
        return root / "clean" / "kitti_data" / image_rel
    return root / corruption / str(severity) / "kitti_data" / image_rel


def kb_box(height: int, width: int) -> tuple[int, int, int, int]:
    top = max(0, height - 352)
    left = max(0, int((width - 1216) / 2))
    return top, min(height, top + 352), left, min(width, left + 1216)


def crop_archive_like_source(
    image: Image.Image, gt_hw: tuple[int, int], input_hw: tuple[int, int]
) -> Image.Image:
    gt_h, gt_w = gt_hw
    top, bottom, left, right = kb_box(gt_h, gt_w)
    archive_w, archive_h = image.size
    archive_box = (
        max(0, int(round(left * archive_w / gt_w))),
        max(0, int(round(top * archive_h / gt_h))),
        min(archive_w, int(round(right * archive_w / gt_w))),
        min(archive_h, int(round(bottom * archive_h / gt_h))),
    )
    if archive_box[2] <= archive_box[0] or archive_box[3] <= archive_box[1]:
        raise RuntimeError(
            f"Invalid scaled KB crop {archive_box} for archive image {image.size} and GT {gt_hw}"
        )
    input_h, input_w = input_hw
    return image.crop(archive_box).resize((input_w, input_h), Image.Resampling.BICUBIC)


class KittiCDataset(Dataset):
    def __init__(
        self,
        records: list[KittiRecord],
        root: Path,
        corruption: str,
        severity: int,
        input_hw: tuple[int, int],
    ):
        self.records = records
        self.root = root
        self.corruption = corruption
        self.severity = severity
        self.input_hw = input_hw
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image_path = domain_image_path(self.root, self.corruption, self.severity, record.image_rel)
        image = Image.open(image_path).convert("RGB")
        with Image.open(record.depth) as depth_image:
            gt_w, gt_h = depth_image.size
        image = crop_archive_like_source(image, (gt_h, gt_w), self.input_hw)
        top, bottom, left, right = kb_box(gt_h, gt_w)
        support = original_garg_mask(gt_h, gt_w)[top:bottom, left:right]
        input_h, input_w = self.input_hw
        support_image = Image.fromarray(support.astype(np.uint8) * 255)
        support_image = support_image.resize((input_w, input_h), Image.Resampling.NEAREST)
        support_tensor = torch.from_numpy(np.asarray(support_image, dtype=np.uint8).copy() > 0)[None]
        return self.normalize(self.to_tensor(image)), support_tensor, index, str(image_path)


def audit_domains(
    records: list[KittiRecord],
    root: Path,
    domains: list[tuple[str, int]],
) -> dict[str, Any]:
    report: dict[str, Any] = {"expected_per_domain": len(records), "domains": {}, "missing": []}
    archive_shapes: set[tuple[int, int]] = set()
    sampled_shapes = 0
    for corruption, severity in domains:
        key = f"{corruption}/{severity}" if corruption != "clean" else "clean"
        present = 0
        for record in records:
            path = domain_image_path(root, corruption, severity, record.image_rel)
            if path.is_file():
                present += 1
                if sampled_shapes < 8:
                    with Image.open(path) as image:
                        archive_shapes.add((image.height, image.width))
                    sampled_shapes += 1
            elif len(report["missing"]) < 20:
                report["missing"].append(str(path))
        report["domains"][key] = present
    report["archive_shapes_hw"] = [list(shape) for shape in sorted(archive_shapes)]
    report["complete"] = not report["missing"] and all(
        count == len(records) for count in report["domains"].values()
    )
    return report


def load_depth_meters(path: Path) -> np.ndarray:
    depth = np.asarray(Image.open(path), dtype=np.float32) / 256.0
    if depth.ndim != 2:
        raise RuntimeError(f"Expected HxW KITTI depth PNG: {path} shape={depth.shape}")
    return depth


def original_garg_mask(height: int, width: int) -> np.ndarray:
    top = int(GARG_CROP[0] * height)
    bottom = int(GARG_CROP[1] * height)
    left = int(GARG_CROP[2] * width)
    right = int(GARG_CROP[3] * width)
    mask = np.zeros((height, width), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def sample_metrics(gt: torch.Tensor, pred: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    gt = gt[valid].float()
    pred = pred[valid].float()
    if gt.numel() == 0:
        return {key: float("nan") for key in METRIC_KEYS}
    diff = pred - gt
    ratio = torch.maximum(gt / pred, pred / gt)
    return {
        "abs_rel": float((diff.abs() / gt).mean().cpu()),
        "sq_rel": float((diff.square() / gt).mean().cpu()),
        "rmse": float(diff.square().mean().sqrt().cpu()),
        "rmse_log": float((pred.log() - gt.log()).square().mean().sqrt().cpu()),
        "a1": float((ratio < 1.25).float().mean().cpu()),
        "a2": float((ratio < 1.25**2).float().mean().cpu()),
        "a3": float((ratio < 1.25**3).float().mean().cpu()),
        "mae": float(diff.abs().mean().cpu()),
    }


def evaluate_domain(
    adapter: DepthAdapter,
    records: list[KittiRecord],
    root: Path,
    corruption: str,
    severity: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    dataset = KittiCDataset(
        records,
        root,
        corruption,
        severity,
        (args.input_height, args.input_width),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    rows: list[dict[str, Any]] = []
    start = time.time()
    for step, (images, spatial_support, indices, image_paths) in enumerate(loader, start=1):
        images = images.cuda(non_blocking=True)
        support = (
            spatial_support.cuda(non_blocking=True) if args.soft_kl_spatial_support == "garg" else None
        )
        scores = adapter.forward(images, spatial_support=support)
        pred_batch = scores_to_depth(adapter.model, scores)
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
            )[0, 0].clamp(min=args.min_depth, max=args.max_depth)
            garg = torch.from_numpy(original_garg_mask(gt_h, gt_w)[top:bottom, left:right]).cuda(
                non_blocking=True
            )
            valid = garg & torch.isfinite(crop_gt) & (crop_gt > args.min_depth) & (crop_gt < args.max_depth)
            metrics = sample_metrics(crop_gt, pred, valid)
            rows.append(
                {
                    "split_line": record.split_line,
                    "corruption": corruption,
                    "severity": severity,
                    "image": image_paths[batch_index],
                    "valid_pixels": int(valid.sum().item()),
                    **metrics,
                }
            )
        if args.eval_log_interval > 0 and (
            step == 1 or step % args.eval_log_interval == 0 or step == len(loader)
        ):
            mean_abs_rel = float(np.nanmean([row["abs_rel"] for row in rows]))
            print(
                f"[{args.method}] {corruption}/{severity} batch={step}/{len(loader)} "
                f"samples={len(rows)} abs_rel={mean_abs_rel:.6f}",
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
        "source": "KITTI Eigen metric-depth DINOv3-B final checkpoint",
        "target": "official RoboDepth KITTI-C archive",
        "target_domains": [f"{corruption}/{severity}" for corruption, severity in domains],
        "samples_per_domain": len(records),
        "split_policy": "BTS Eigen test rows with available KITTI metric GT (652 of 697)",
        "archive_geometry": "official RoboDepth images generated at 192x640",
        "input_preprocessing": (
            f"source-matched scaled KB crop on the official 192x640 archive, then resize to "
            f"{args.input_height}x{args.input_width}"
        ),
        "metric_resolution": "KITTI metric GT native resolution",
        "valid_mask": f"original-coordinate KB crop intersected with Garg crop and {args.min_depth} < depth < {args.max_depth}m",
        "depth_unit": "KITTI uint16 PNG divided by 256",
        "metric_scaling": "metric prediction; no median scaling",
        "metric_aggregation": "per-image metrics averaged over samples, matching public Eigen evaluation style",
        "prediction_timing": "online prequential prediction before update",
        "spa": (
            {
                "paper_section": "monocular_3d_object_detection_regression_extension",
                "alpha": args.spa_alpha,
                "mask_ratio": args.spa_mask_ratio,
                "gamma": args.spa_gamma,
                "metric_depth_l1_weight": args.spa_regression_weight,
                "optimizer": "SGD(momentum=0.9)",
                "target_gt_or_garg_mask_used_for_adaptation": False,
            }
            if args.method == "spa"
            else "not used"
        ),
        "reset_policy": "reset source model and optimizer at each corruption/severity boundary",
        "adaptation_scope": args.adaptation_scope,
        "baseline_entropy_distribution": "DINOv3 linear-bin probabilities: normalize(ReLU(scores)+0.1)",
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
        "soft_kl_distribution": (
            "DINOv3 linear-bin probabilities: normalize(ReLU(scores)+0.1)"
            if args.soft_kl_space == "decoder_native"
            else "diagnostic-only legacy NYU-C compatibility: softmax(raw scores)"
        ),
        "soft_kl_space": args.soft_kl_space,
        "soft_kl_spatial_support": args.soft_kl_spatial_support,
        "autocast_dtype": args.autocast_dtype,
        "tta_drop_path_profile": args.tta_drop_path_profile,
    }
    write_json(args.output_dir / "protocol.json", protocol)
    print(json.dumps({"protocol": protocol, "data_audit": audit}, indent=2), flush=True)
    if args.audit_only:
        return 0

    check_cuda_policy()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_depther(args)
    adapter = DepthAdapter(model, args)

    all_rows: list[dict[str, Any]] = []
    domain_results: list[dict[str, Any]] = []
    for corruption, severity in domains:
        adapter.reset_scene()
        rows, seconds = evaluate_domain(adapter, records, root, corruption, severity, args)
        all_rows.extend(rows)
        result = {
            "corruption": corruption,
            "severity": severity,
            "num_samples": len(rows),
            "seconds": seconds,
            **{key: float(np.nanmean([row[key] for row in rows])) for key in METRIC_KEYS},
        }
        domain_results.append(result)
        print(f"[{args.method}] completed {corruption}/{severity}: {result}", flush=True)

    mean = {key: float(np.nanmean([row[key] for row in all_rows])) for key in METRIC_KEYS}
    checkpoint_payload = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    checkpoint_iteration = (
        checkpoint_payload.get("iteration") if isinstance(checkpoint_payload, dict) else None
    )
    result = {
        "status": "completed",
        "line_status": STAGE,
        "method": args.method,
        "mean": mean,
        "num_samples": len(all_rows),
        "num_domains": len(domains),
        "domains": domain_results,
        "adaptation_diagnostics": adapter.diagnostics_summary(),
        "checkpoint_iteration": checkpoint_iteration,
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
