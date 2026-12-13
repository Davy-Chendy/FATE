#!/usr/bin/env python3
"""Faithful MIC evaluation on the reference KITTI-C severity-5 Eigen stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tasks.depth.eval_dinov3_kitti_c_tta import (
    ALL_CORRUPTIONS,
    KittiCDataset,
    audit_domains,
    kb_box,
    load_depth_meters,
    original_garg_mask,
    read_records,
    resolve_kitti_c_root,
    sample_metrics,
)
from tasks.depth.mic_backends import load_dinov3_kitti_backend, load_generic_backend
from tasks.depth.mic_gpu import validate_single_cuda_binding
from tasks.depth.mic_provenance import (
    COMPLETION_MARKER,
    COMPLETION_SCHEMA_VERSION,
    mic_implementation_fingerprints,
    validate_checkpoint,
    validate_data_fingerprint,
    validate_phase_contract,
)
from tta_library.mic_depth import MICDepthAdapter

ROOT = Path(__file__).resolve().parents[2]
VFM_IDS = ("dinov3_vitb16", "dinov2_vitb14", "beit_base_patch16", "ibot_vitb16")
SELECTION_CORRUPTIONS = (
    "fog",
    "contrast",
    "defocus_blur",
    "gaussian_noise",
    "color_quant",
    "pixelate",
)
SPLIT_SHA256 = "22bc01266c08dbb1275e0b9e6a824e89ea2dab0b9021341ebb39573d7addceac"
PROTOCOL_VERSION = "depth_mic_protocol_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vfm", required=True, choices=VFM_IDS)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=ROOT / "experiments/manifests/depth_mic_protocol_v1.json",
    )
    parser.add_argument("--kitti-c-root", type=Path, default=Path("data/robodepth-kitti-c/kitti_c"))
    parser.add_argument(
        "--val-split",
        type=Path,
        default=ROOT / "data/kitti_depth/bts/eigen_test_files_with_gt.txt",
    )
    parser.add_argument("--expected-split-sha256", default=SPLIT_SHA256)
    parser.add_argument("--val-depth-root", type=Path, default=Path("data/KITTI_DEPTH/val"))
    parser.add_argument("--train-depth-root", type=Path, default=Path("data/KITTI_DEPTH/train"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corruptions", default=",".join(SELECTION_CORRUPTIONS))
    parser.add_argument("--severity", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--max-samples-per-domain", type=int, default=0)
    parser.add_argument("--expected-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--disable-adaptation", action="store_true")
    parser.add_argument("--parity-check", action="store_true")
    parser.add_argument("--diagnostic-steps", type=int, default=10)
    parser.add_argument("--eval-log-interval", type=int, default=40)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--job-key", required=True)
    parser.add_argument("--phase", choices=("gate", "selection", "full"), required=True)
    # Fixed reference DINOv3 KITTI construction settings.
    parser.add_argument("--dinov3-repo", type=Path, default=ROOT / "external/dinov3")
    parser.add_argument("--backbone", default="dinov3_vitb16")
    parser.add_argument(
        "--backbone-weights",
        type=Path,
        default=ROOT / "checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
    )
    parser.set_defaults(
        input_height=352,
        input_width=1120,
        min_depth=0.001,
        max_depth=80.0,
        drop_path_rate=0.1,
        tta_drop_path_profile="checkpoint_constant",
        backbone_out_layers="auto",
        decoder_use_batchnorm="auto",
        decoder_norm="auto",
        autocast_dtype="bfloat16",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(f"{label} fingerprint mismatch: expected={expected} actual={actual} path={path}")
    return actual


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_jsonl(handle, payload: dict[str, Any]) -> None:  # noqa: ANN001
    handle.write(json.dumps(json_ready(payload), sort_keys=True, allow_nan=False) + "\n")


def load_locked_contract(args: argparse.Namespace) -> tuple[str, str]:
    manifest = json.loads(args.protocol_manifest.read_text(encoding="utf-8"))
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(
            "MIC protocol-manifest version mismatch: "
            f"{manifest.get('protocol_version')!r} != {PROTOCOL_VERSION!r}"
        )
    checkpoint = manifest["source_checkpoints"]["kitti_c_s5"][args.vfm]
    manifest_sha = str(checkpoint["sha256"]).lower()
    if args.expected_checkpoint_sha256.lower() != manifest_sha:
        raise RuntimeError(
            "CLI checkpoint SHA does not match the locked protocol manifest: "
            f"{args.expected_checkpoint_sha256} != {manifest_sha}"
        )
    checkpoint_fingerprint = validate_checkpoint(
        args.source_checkpoint,
        expected_path=checkpoint["path"],
        expected_sha256=manifest_sha,
        repo_root=ROOT,
    )
    split = manifest["datasets"]["kitti_c_s5"]["data_fingerprints"]["eigen_test_split"]
    split_fingerprint = validate_data_fingerprint(
        args.val_split,
        expected_path=split["path"],
        expected_sha256=split["sha256"],
        base_dir=ROOT,
    )
    return checkpoint_fingerprint.sha256, split_fingerprint.sha256


def parse_corruptions(value: str) -> list[str]:
    corruptions = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(corruptions) - set(ALL_CORRUPTIONS))
    if unknown or not corruptions:
        raise ValueError(f"Invalid KITTI-C corruptions: unknown={unknown} value={value!r}")
    return corruptions


def build_backend(args: argparse.Namespace):  # noqa: ANN201
    if args.vfm == "dinov3_vitb16":
        return load_dinov3_kitti_backend(args)
    return load_generic_backend(args.vfm, args.source_checkpoint, "cuda")


def input_hw_for_backend(args: argparse.Namespace, backend) -> tuple[int, int]:  # noqa: ANN001
    if args.vfm == "dinov3_vitb16":
        return 352, 1120
    size = backend.input_size
    if not isinstance(size, tuple) or len(size) != 2:
        raise RuntimeError(f"Promoted KITTI checkpoint must declare [height,width], got {size}")
    input_hw = int(size[0]), int(size[1])
    if input_hw != (352, 1120):
        raise RuntimeError(f"Promoted KITTI geometry changed unexpectedly: {input_hw}")
    return input_hw


def main() -> int:
    args = parse_args()
    if args.batch_size != 1:
        raise SystemExit("MIC official protocol requires --batch-size 1")
    if args.lr <= 0 and not args.disable_adaptation:
        raise SystemExit("MIC adaptation requires a positive --lr")
    if args.parity_check and not args.disable_adaptation:
        raise SystemExit("--parity-check is only valid with --disable-adaptation")
    gpu_binding = validate_single_cuda_binding(torch)
    implementation_contract = mic_implementation_fingerprints(ROOT)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "completion.json").exists():
        raise RuntimeError(f"Refusing to overwrite completed artifact: {args.output_dir}")
    corruptions = parse_corruptions(args.corruptions)
    expected_per_domain = args.max_samples_per_domain or 652
    inferred_expected = len(corruptions) * expected_per_domain
    expected_samples = args.expected_samples or inferred_expected
    phase_contract = validate_phase_contract(
        json.loads(args.protocol_manifest.read_text(encoding="utf-8")),
        dataset="kitti_c_s5",
        phase=args.phase,
        corruptions=corruptions,
        severity=args.severity,
        max_samples_per_domain=args.max_samples_per_domain,
        expected_samples=expected_samples,
    )
    checkpoint_sha, split_sha = load_locked_contract(args)
    if args.expected_split_sha256.lower() != split_sha:
        raise RuntimeError(
            "CLI KITTI Eigen split SHA does not match the locked protocol manifest: "
            f"{args.expected_split_sha256} != {split_sha}"
        )
    root = resolve_kitti_c_root(args.kitti_c_root)
    records, split_report = read_records(args.val_split, (args.val_depth_root, args.train_depth_root))
    if args.max_samples_per_domain > 0:
        records = records[: args.max_samples_per_domain]
    if len(records) != expected_per_domain:
        raise RuntimeError(
            f"KITTI record-count mismatch: expected={expected_per_domain} actual={len(records)}"
        )
    domains = [(corruption, args.severity) for corruption in corruptions]
    data_audit = audit_domains(records, root, domains)
    if not data_audit["complete"]:
        raise RuntimeError(f"KITTI-C data audit failed: {data_audit}")

    if expected_samples != inferred_expected:
        raise RuntimeError(
            f"Expected-sample contract mismatch: argument={expected_samples} inferred={inferred_expected}"
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    backend = build_backend(args)
    input_hw = input_hw_for_backend(args, backend)
    adapter = MICDepthAdapter(
        backend.model,
        backend.forward_depth,
        lr=args.lr,
        ema_alpha=0.999,
        mask_ratio=0.5,
        patch_size=4,
        seed=args.seed,
        camera_scale_ratio=1.0,
        adaptation_enabled=not args.disable_adaptation,
        diagnostic_steps=args.diagnostic_steps,
    )

    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "method": "mic_disabled" if args.disable_adaptation else "mic",
        "phase": args.phase,
        "phase_contract": phase_contract,
        "run_id": args.run_id,
        "job_key": args.job_key,
        "vfm": args.vfm,
        "dataset": "kitti_eigen_to_kitti_c_s5",
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "source_checkpoint_sha256": checkpoint_sha,
        "eigen_split": str(args.val_split.resolve()),
        "eigen_split_sha256": split_sha,
        "split_report": split_report,
        "data_audit": data_audit,
        "backend": backend.name,
        "backend_metadata": backend.metadata,
        "corruptions": corruptions,
        "severity": args.severity,
        "samples_per_domain": expected_per_domain,
        "expected_samples": expected_samples,
        "batch_size": 1,
        "sample_order": "BTS Eigen rows with metric GT in original order; shuffle=False",
        "input_preprocessing": "reference 352x1120 scaled KB crop",
        "eval": "native metric GT /256, KB crop, Garg crop, finite and 0.001<depth<80m, no median scaling",
        "train_depth_mask_not_used": "source training depth>1m is distinct and absent from target adaptation/evaluation mask",
        "camera_scale_alignment_ratio": 1.0,
        "gpu_binding": gpu_binding,
        "implementation_fingerprints": implementation_contract,
        "reset": "source student, source teacher, and fresh Adam at every corruption boundary; mask RNG remains continuous",
        "prediction_timing": "official adapt-then-predict (post-Adam/post-EMA teacher on current unmasked image)",
        "optimizer": "Adam(lr=selected, betas=(0.9,0.999), eps=1e-8, weight_decay=0, amsgrad=False)",
        "trainable": "all student backbone and depth head/decoder parameters",
        "teacher": "frozen eval-mode EMA, parameter EMA only; buffers fixed",
        "loss": "dense L1 between continuous metric-depth student(masked RGB) and detached teacher(unmasked RGB)",
        "mask": {"placement": "normalized RGB input", "patch_size": 4, "ratio": 0.5, "mask_value": 0.0},
        "seed": args.seed,
        "lr": args.lr,
        "parameter_manifest": adapter.parameter_manifest(),
    }
    atomic_json(args.output_dir / "protocol.json", json_ready(protocol))

    trace_path = args.output_dir / "adaptation_trace.jsonl"
    sample_path = args.output_dir / "per_sample_mic.jsonl"
    domain_results: list[dict[str, Any]] = []
    total_samples = 0
    parity_max_abs = 0.0
    parity_max_rel = 0.0
    started = time.time()
    with (
        trace_path.open("w", encoding="utf-8") as trace_handle,
        sample_path.open("w", encoding="utf-8") as sample_handle,
    ):
        for corruption, severity in domains:
            adapter.reset_domain()
            dataset = KittiCDataset(records, root, corruption, severity, input_hw)
            loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False,
            )
            metric_values: dict[str, list[float]] = {}
            domain_started = time.time()
            for step, (images, _spatial_support, indices, image_paths) in enumerate(loader, start=1):
                images = images.cuda(non_blocking=True)
                reference = None
                if args.parity_check:
                    with torch.no_grad():
                        reference = backend.forward_depth(backend.model, images).float()
                result = adapter.step(images)
                prediction = result.prediction.float()
                if reference is not None:
                    difference = (prediction - reference).abs()
                    parity_max_abs = max(parity_max_abs, float(difference.max().item()))
                    relative = difference / reference.abs().clamp_min(1e-8)
                    parity_max_rel = max(parity_max_rel, float(relative.max().item()))

                record_index = int(indices.item())
                record = records[record_index]
                sample_id = f"split_line={record.split_line}:{record.image_rel}"
                gt_np = load_depth_meters(record.depth)
                gt_h, gt_w = gt_np.shape
                top, bottom, left, right = kb_box(gt_h, gt_w)
                crop_gt = torch.from_numpy(gt_np[top:bottom, left:right]).cuda(non_blocking=True)
                pred = F.interpolate(
                    prediction,
                    size=crop_gt.shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].clamp(args.min_depth, args.max_depth)
                garg = torch.from_numpy(original_garg_mask(gt_h, gt_w)[top:bottom, left:right]).cuda(
                    non_blocking=True
                )
                valid = (
                    garg & torch.isfinite(crop_gt) & (crop_gt > args.min_depth) & (crop_gt < args.max_depth)
                )
                valid_pixels = int(valid.sum().item())
                if valid_pixels <= 0:
                    raise RuntimeError(
                        f"KITTI evaluation mask is empty for {corruption}/{severity}/{sample_id}"
                    )
                metrics = sample_metrics(crop_gt, pred, valid)
                nonfinite_metrics = {
                    name: value for name, value in metrics.items() if not math.isfinite(value)
                }
                if nonfinite_metrics:
                    raise FloatingPointError(
                        f"Non-finite KITTI metrics for {corruption}/{severity}/{sample_id}: "
                        f"{nonfinite_metrics}"
                    )
                for name, value in metrics.items():
                    metric_values.setdefault(name, []).append(value)
                trace = dict(result.trace or {})
                trace.update(
                    {
                        "domain": f"{corruption}/{severity}",
                        "domain_step": step,
                        "sample_id": sample_id,
                        "global_sample": total_samples,
                    }
                )
                write_jsonl(trace_handle, trace)
                write_jsonl(
                    sample_handle,
                    {
                        "domain": f"{corruption}/{severity}",
                        "sample_id": sample_id,
                        "split_line": record.split_line,
                        "image": image_paths[0],
                        "valid_pixels": valid_pixels,
                        **metrics,
                    },
                )
                total_samples += 1
                if args.eval_log_interval > 0 and (
                    step == 1 or step % args.eval_log_interval == 0 or step == len(loader)
                ):
                    trace_handle.flush()
                    sample_handle.flush()
                    mean_abs_rel = float(np.mean(metric_values["abs_rel"]))
                    print(
                        f"[MIC] {args.vfm} KITTI {corruption}/s{severity} "
                        f"{step}/{len(loader)} abs_rel={mean_abs_rel:.6f}",
                        flush=True,
                    )
            domain_results.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    "num_samples": len(dataset),
                    "seconds": time.time() - domain_started,
                    **{name: float(np.mean(values)) for name, values in metric_values.items()},
                }
            )

    if total_samples != expected_samples:
        raise RuntimeError(
            f"Final sample-count mismatch: expected={expected_samples} actual={total_samples}"
        )
    metric_keys = [key for key in metric_values if isinstance(domain_results[0].get(key), float)]
    mean = {key: float(np.mean([row[key] for row in domain_results])) for key in metric_keys}
    diagnostics = adapter.diagnostics()
    if not args.disable_adaptation and diagnostics.get("num_updates") != total_samples:
        raise RuntimeError(
            f"MIC update-count mismatch: samples={total_samples} updates={diagnostics.get('num_updates')}"
        )
    result_payload = {
        "status": "completed",
        "method": "mic_disabled" if args.disable_adaptation else "mic",
        "protocol_version": PROTOCOL_VERSION,
        "vfm": args.vfm,
        "dataset": "kitti_eigen_to_kitti_c_s5",
        "mean": mean,
        "domains": domain_results,
        "num_samples": total_samples,
        "num_domains": len(domain_results),
        "seconds": time.time() - started,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "adaptation_diagnostics": diagnostics,
        "no_adapt_parity": {
            "enabled": args.parity_check,
            "max_abs": parity_max_abs if args.parity_check else None,
            "max_rel": parity_max_rel if args.parity_check else None,
        },
        "protocol": protocol,
    }
    result_path = args.output_dir / "results_mic.json"
    atomic_json(result_path, json_ready(result_payload))
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "completed",
        "complete": True,
        "completion_marker": COMPLETION_MARKER,
        "job_key": args.job_key,
        "protocol_version": PROTOCOL_VERSION,
        "run_id": args.run_id,
        "expected_sample_count": expected_samples,
        "sample_count": total_samples,
        "result_jsonl_path": sample_path.name,
        "result_jsonl_sha256": sha256_file(sample_path),
        "expected_samples": expected_samples,
        "actual_samples": total_samples,
        "results": result_path.name,
        "results_sha256": sha256_file(result_path),
        "trace": trace_path.name,
        "trace_sha256": sha256_file(trace_path),
        "per_sample": sample_path.name,
        "per_sample_sha256": sha256_file(sample_path),
        "implementation_fingerprints": implementation_contract,
        "completed_at": time.strftime("%FT%T%z"),
    }
    atomic_json(args.output_dir / "completion.json", completion)
    print(json.dumps({"mean": mean, "completion": completion}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
