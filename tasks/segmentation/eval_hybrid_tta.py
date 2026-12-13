"""Standalone evaluator for the base Hybrid-TTA segmentation workstream."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from tasks.segmentation.eval_tta import (
    iter_sliding_crops,
    load_model,
    make_segmentation_loader,
    resolve_cityscapes_c_corruptions,
    resolve_conditions,
)
from tasks.segmentation.train_source import (
    finalize_metrics,
    segmentation_metrics_from_logits,
)
from tta_library.hybrid_tta import HybridTTAConfig, HybridTTAEngine
from tta_library.hybrid_tta_provenance import (
    EXPECTED_STREAM_SAMPLE_IDS_SHA256,
    PROTOCOL_VERSION,
    capture_code_provenance,
    dataset_cell,
    sha256_file,
)

PROMOTED_DATA_ROOTS = {
    "acdc": "data/segment-tta/acdc",
    "cityscapes_c": "data/segment-tta/cityscapes-c",
    "wilddash2": "data/segment-tta/wilddash2/public_v2p0",
}


def state_fingerprint(state: dict[str, torch.Tensor], prefixes: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    selected = 0
    for name in sorted(state):
        if not name.startswith(prefixes) and ".mlp.adapter." not in name:
            continue
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
        selected += 1
    if selected == 0:
        raise RuntimeError("No method-specific Hybrid-TTA tensors found for fingerprinting")
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sample_id(sample: tuple[Any, ...], root: str) -> str:
    """Keep sample IDs independent of the local storage location."""
    return Path(sample[0]).relative_to(root).as_posix()


def ordered_ids_fingerprint(ids: list[str]) -> str:
    digest = hashlib.sha256()
    for value in ids:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def aggregate_diagnostics(destination: dict[str, Any], source: dict[str, Any]) -> None:
    destination["update_steps"] += 1
    destination[f"{source['mode']}_steps"] += 1
    for key in (
        "segmentation_loss",
        "reconstruction_loss",
        "total_loss",
        "adapter_grad_norm",
        "non_adapter_grad_norm",
        "backbone_grad_norm",
        "segmentation_head_grad_norm",
        "reconstruction_grad_norm",
        "mask_token_grad_norm",
    ):
        destination[f"{key}_sum"] += float(source[key])
    if source.get("detailed_update_event"):
        destination["detailed_update_events"] += 1
        for key in (
            "adapter_update_norm",
            "backbone_update_norm",
            "segmentation_head_update_norm",
            "reconstruction_update_norm",
            "mask_token_update_norm",
            "teacher_update_norm",
        ):
            destination[f"{key}_sum"] += float(source[key])
    coverage = float(source["mask_coverage"])
    destination["mask_coverage_sum"] += coverage
    destination["mask_coverage_min"] = min(destination["mask_coverage_min"], coverage)
    destination["mask_coverage_max"] = max(destination["mask_coverage_max"], coverage)
    destination["non_exact_mask_geometry_steps"] += int(not source["mask_exact_patch_geometry"])


def empty_diagnostics() -> dict[str, Any]:
    return {
        "update_steps": 0,
        "full_steps": 0,
        "adapter_steps": 0,
        "segmentation_loss_sum": 0.0,
        "reconstruction_loss_sum": 0.0,
        "total_loss_sum": 0.0,
        "adapter_grad_norm_sum": 0.0,
        "non_adapter_grad_norm_sum": 0.0,
        "backbone_grad_norm_sum": 0.0,
        "segmentation_head_grad_norm_sum": 0.0,
        "reconstruction_grad_norm_sum": 0.0,
        "mask_token_grad_norm_sum": 0.0,
        "detailed_update_events": 0,
        "adapter_update_norm_sum": 0.0,
        "backbone_update_norm_sum": 0.0,
        "segmentation_head_update_norm_sum": 0.0,
        "reconstruction_update_norm_sum": 0.0,
        "mask_token_update_norm_sum": 0.0,
        "teacher_update_norm_sum": 0.0,
        "mask_coverage_sum": 0.0,
        "mask_coverage_min": float("inf"),
        "mask_coverage_max": float("-inf"),
        "non_exact_mask_geometry_steps": 0,
    }


def finalize_diagnostics(values: dict[str, Any]) -> dict[str, Any]:
    result = dict(values)
    count = int(result["update_steps"])
    for key in (
        "segmentation_loss",
        "reconstruction_loss",
        "total_loss",
        "adapter_grad_norm",
        "non_adapter_grad_norm",
        "backbone_grad_norm",
        "segmentation_head_grad_norm",
        "reconstruction_grad_norm",
        "mask_token_grad_norm",
        "mask_coverage",
    ):
        result[f"{key}_mean"] = result[f"{key}_sum"] / max(1, count)
    detailed_count = int(result["detailed_update_events"])
    for key in (
        "adapter_update_norm",
        "backbone_update_norm",
        "segmentation_head_update_norm",
        "reconstruction_update_norm",
        "mask_token_update_norm",
        "teacher_update_norm",
    ):
        result[f"{key}_mean"] = result[f"{key}_sum"] / max(1, detailed_count)
    if count == 0:
        result["mask_coverage_min"] = None
        result["mask_coverage_max"] = None
    return result


def parameter_scope_summary(engine: HybridTTAEngine) -> dict[str, Any]:
    scope = engine.parameter_scope()
    sizes = dict(engine.student.named_parameters())
    return {
        "adapter_trainable_names": scope["adapter_trainable"],
        "adapter_trainable_tensors": len(scope["adapter_trainable"]),
        "adapter_trainable_parameters": sum(sizes[name].numel() for name in scope["adapter_trainable"]),
        "full_additional_trainable_names": scope["full_additional_trainable"],
        "full_additional_trainable_tensors": len(scope["full_additional_trainable"]),
        "full_additional_trainable_parameters": sum(
            sizes[name].numel() for name in scope["full_additional_trainable"]
        ),
        "teacher_frozen_names": scope["teacher_frozen"],
        "teacher_all_frozen": all(not parameter.requires_grad for parameter in engine.teacher.parameters()),
    }


def padded_crop_from_image(
    image: torch.Tensor,
    coordinates: tuple[int, int, int, int, int, int],
    crop_size: tuple[int, int],
) -> torch.Tensor:
    top, left, bottom, right, valid_h, valid_w = coordinates
    crop = image[:, :, top:bottom, left:right]
    pad_h = crop_size[0] - valid_h
    pad_w = crop_size[1] - valid_w
    if pad_h > 0 or pad_w > 0:
        crop = F.pad(crop, (0, pad_w, 0, pad_h), value=0.0)
    return crop


def hybrid_sliding_predict_then_adapt(
    engine: HybridTTAEngine,
    image: torch.Tensor,
    *,
    num_classes: int,
    crop_size: tuple[int, int],
    stride: tuple[int, int],
    ignore_index: int,
    disable_adaptation: bool,
    parity_reference: torch.nn.Module | None,
    collect_detailed_update: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]], dict[str, float]]:
    """Predict every crop first, then adapt in the identical crop order."""

    if image.shape[0] != 1:
        raise ValueError("Hybrid-TTA slide evaluation requires batch size 1")
    _, _, height, width = image.shape
    scores = torch.zeros((1, num_classes, height, width), device=image.device, dtype=torch.float32)
    counts = torch.zeros((1, 1, height, width), device=image.device, dtype=torch.float32)
    cached: list[tuple[tuple[int, int, int, int, int, int], torch.Tensor]] = []
    parity = {"comparisons": 0.0, "max_abs_diff": 0.0}

    # This entire loop must complete before the first optimizer step.  It
    # matches the reference evaluator's full-image prequential unit.
    with torch.no_grad():
        for top, left, bottom, right, valid_h, valid_w, crop in iter_sliding_crops(
            image, crop_size, stride
        ):
            teacher_logits = engine.predict(crop)
            if parity_reference is not None:
                reference_logits = parity_reference(crop)
                difference = float((teacher_logits.float() - reference_logits.float()).abs().max().item())
                parity["comparisons"] += 1
                parity["max_abs_diff"] = max(parity["max_abs_diff"], difference)
            crop_scores = teacher_logits[:, :, :valid_h, :valid_w].softmax(dim=1)
            scores[:, :, top:bottom, left:right] += crop_scores
            counts[:, :, top:bottom, left:right] += 1.0
            coordinates = (top, left, bottom, right, valid_h, valid_w)
            cached.append((coordinates, teacher_logits.argmax(dim=1).cpu()))

    diagnostics: list[dict[str, Any]] = []
    if not disable_adaptation:
        for update_index, (coordinates, pseudo_cpu) in enumerate(cached):
            crop = padded_crop_from_image(image, coordinates, crop_size)
            valid_size = (coordinates[4], coordinates[5])
            diagnostics.append(
                engine.adapt(
                    crop,
                    pseudo_cpu,
                    ignore_index=ignore_index,
                    valid_size=valid_size,
                    collect_diagnostics=(collect_detailed_update and update_index == 0),
                )
            )
    return scores / counts.clamp_min(1.0), diagnostics, parity


def split_name(args: argparse.Namespace) -> str:
    if args.dataset == "acdc":
        return args.acdc_split
    if args.dataset == "cityscapes_c":
        return args.cityscapes_c_split
    return args.wilddash2_split


def conditions_for(args: argparse.Namespace) -> list[str]:
    if args.dataset == "acdc":
        return resolve_conditions(args.conditions)
    if args.dataset == "cityscapes_c":
        return resolve_cityscapes_c_corruptions(args.conditions)
    if args.conditions not in ("all", "wilddash2"):
        raise ValueError("WildDash2 has one stream; use --conditions wilddash2")
    return ["wilddash2"]


def build_engine(
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[HybridTTAEngine, dict[str, Any], torch.nn.Module | None]:
    # A condition reset restores all method state, including random
    # MIMA initialization and mask RNG.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    source_model, resolved = load_model(args, checkpoint)
    source_model = source_model.to(device).eval()
    parity_reference = copy.deepcopy(source_model).eval() if args.parity_check else None
    config = HybridTTAConfig(mask_seed=args.seed)
    engine = HybridTTAEngine(
        source_model,
        learning_rate=args.learning_rate,
        config=config,
    )
    return engine, resolved, parity_reference


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("Hybrid-TTA data/eval runs require CUDA; use --allow-cpu only for tests")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    checkpoint_path = Path(args.checkpoint).resolve()
    code_provenance = capture_code_provenance()
    if code_provenance["bundle_sha256"] != args.expected_code_bundle_sha256:
        raise RuntimeError(
            "Hybrid-TTA code changed between launch and evaluation: "
            f"{code_provenance['bundle_sha256']} != {args.expected_code_bundle_sha256}"
        )
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if args.expected_checkpoint_sha256 and checkpoint_sha256 != args.expected_checkpoint_sha256:
        raise RuntimeError(
            f"Checkpoint SHA256 mismatch: {checkpoint_sha256} != {args.expected_checkpoint_sha256}"
        )
    noadapt_reference = {"checkpoint": str(checkpoint_path)}
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    conditions = conditions_for(args)
    if args.parity_check and not args.disable_adaptation:
        raise ValueError("--parity-check requires --disable-adaptation")
    if args.batch_size != 1:
        raise ValueError("Hybrid-TTA official batch size is fixed at 1")
    if args.eval_mode != "slide":
        raise ValueError("Promoted segmentation protocol requires --eval-mode slide")
    selected_root = {
        "acdc": args.acdc_root,
        "cityscapes_c": args.cityscapes_c_root,
        "wilddash2": args.wilddash2_root,
    }[args.dataset]
    if args.eval_stride is None:
        args.eval_stride = [
            args.eval_size[0] * 3 // 4,
            args.eval_size[1] * 3 // 4,
        ]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    records: list[dict[str, Any]] = []
    all_sample_ids: list[str] = []
    total_evaluated = 0
    total_diagnostics = empty_diagnostics()
    global_parity = {"comparisons": 0, "max_abs_diff": 0.0}
    resolved_model = None
    scope_summary = None
    initial_method_fingerprints: list[str] = []

    for condition_index, condition in enumerate(conditions):
        engine, resolved, parity_reference = build_engine(args, checkpoint, device)
        resolved_model = resolved_model or resolved
        if resolved != resolved_model:
            raise RuntimeError("Resolved model changed across condition resets")
        scope = parameter_scope_summary(engine)
        scope_summary = scope_summary or scope
        if scope != scope_summary:
            raise RuntimeError("Hybrid-TTA parameter scope changed across condition resets")
        method_fingerprint = state_fingerprint(
            engine.student.state_dict(),
            prefixes=("mask_token", "reconstruction_decoder."),
        )
        initial_method_fingerprints.append(method_fingerprint)

        dataset, loader = make_segmentation_loader(args, condition)
        dataset_samples = len(dataset)
        if args.max_samples > 0:
            dataset.samples = dataset.samples[: args.max_samples]
        selected_ids = [sample_id(item, selected_root) for item in dataset.samples]
        all_sample_ids.extend(selected_ids)

        area_intersect = torch.zeros(args.num_classes, device=device)
        area_pred = torch.zeros(args.num_classes, device=device)
        area_label = torch.zeros(args.num_classes, device=device)
        condition_diagnostics = empty_diagnostics()
        evaluated = 0
        output_shapes: set[tuple[int, ...]] = set()
        progress = tqdm(
            loader,
            desc=f"Hybrid-TTA {args.dataset}/{condition}",
            leave=False,
        )
        for images, masks in progress:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            prediction, step_diagnostics, parity = hybrid_sliding_predict_then_adapt(
                engine,
                images,
                num_classes=args.num_classes,
                crop_size=tuple(args.eval_size),
                stride=tuple(args.eval_stride),
                ignore_index=args.ignore_index,
                disable_adaptation=args.disable_adaptation,
                parity_reference=parity_reference,
                collect_detailed_update=(condition_diagnostics["update_steps"] == 0),
            )
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("Non-finite Hybrid-TTA prediction")
            output_shapes.add(tuple(prediction.shape))
            batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
                prediction,
                masks,
                args.num_classes,
                args.ignore_index,
            )
            area_intersect += batch_intersect
            area_pred += batch_pred
            area_label += batch_label
            for values in step_diagnostics:
                aggregate_diagnostics(condition_diagnostics, values)
                aggregate_diagnostics(total_diagnostics, values)
            global_parity["comparisons"] += int(parity["comparisons"])
            global_parity["max_abs_diff"] = max(
                global_parity["max_abs_diff"], float(parity["max_abs_diff"])
            )
            evaluated += images.shape[0]
            total_evaluated += images.shape[0]
            if args.progress_file:
                atomic_write_json(
                    Path(args.progress_file),
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "condition": condition,
                        "condition_index": condition_index,
                        "condition_evaluated_samples": evaluated,
                        "total_evaluated_samples": total_evaluated,
                        "updated_at_unix": time.time(),
                    },
                )
            progress.set_postfix(
                samples=evaluated,
                full=condition_diagnostics["full_steps"],
                adapter=condition_diagnostics["adapter_steps"],
            )

        metrics = finalize_metrics(area_intersect, area_pred, area_label)
        records.append(
            {
                "condition": condition,
                "split": split_name(args),
                "dataset_samples": dataset_samples,
                "evaluated_samples": evaluated,
                "sample_ids": selected_ids,
                "sample_ids_sha256": ordered_ids_fingerprint(selected_ids),
                "first_sample_id": selected_ids[0],
                "last_sample_id": selected_ids[-1],
                "metrics": metrics,
                "diagnostics": finalize_diagnostics(condition_diagnostics),
                "output_shapes": [list(shape) for shape in sorted(output_shapes)],
                "method_initialization_sha256": method_fingerprint,
                "reset_before_condition": True,
            }
        )
        engine.close()
        del engine, parity_reference, loader, dataset
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.expected_samples > 0 and total_evaluated != args.expected_samples:
        raise RuntimeError(f"Expected {args.expected_samples} evaluated samples, got {total_evaluated}")
    if len(set(initial_method_fingerprints)) != 1:
        raise RuntimeError("Condition reset did not reproduce method initialization")
    if args.parity_check and global_parity["max_abs_diff"] > args.parity_atol:
        raise RuntimeError(
            f"No-adapt parity failed: max_abs_diff={global_parity['max_abs_diff']:.9g} "
            f"> atol={args.parity_atol:.9g}"
        )

    mean_miou = sum(record["metrics"]["mIoU"] for record in records) / len(records)
    mean_pixel_acc = sum(record["metrics"]["pixel_acc"] for record in records) / len(records)
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    stream_cell = dataset_cell(phase=args.phase, dataset=args.dataset)
    sample_ids_sha256 = ordered_ids_fingerprint(all_sample_ids)
    expected_sample_ids_sha256 = EXPECTED_STREAM_SAMPLE_IDS_SHA256[stream_cell]
    if sample_ids_sha256 != expected_sample_ids_sha256:
        raise RuntimeError(
            f"Promoted sample order/membership changed for {stream_cell}: "
            f"{sample_ids_sha256} != {expected_sample_ids_sha256}"
        )
    result = {
        "status": "completed",
        "method": "hybrid_tta",
        "variant": "base",
        "protocol_version": PROTOCOL_VERSION,
        "code_provenance": code_provenance,
        "phase": args.phase,
        "job_key": args.job_key,
        "dataset": args.dataset,
        "conditions": conditions,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "data_roots": {args.dataset: str(selected_root)},
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_checkpoint_format": checkpoint.get("format", "legacy_dinov3_segmentation"),
        "source_noadapt_reference": noadapt_reference,
        "resolved_model": resolved_model,
        "method_config": HybridTTAConfig(mask_seed=args.seed).to_dict(),
        "optimizer": {
            "type": "Adam",
            "learning_rate": args.learning_rate,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.0,
            "scheduler": None,
        },
        "protocol": {
            "batch_size": 1,
            "prediction_timing": "predict_then_adapt",
            "prediction_unit": "all_sliding_crops_before_updates_for_one_image",
            "prediction_source": "pre_update_unmasked_ema_teacher",
            "student_input": "masked_normalized_rgb",
            "teacher_input": "unmasked_normalized_rgb",
            "pseudo_label": "hard_argmax_no_confidence_filter",
            "model_mode": "eval",
            "reset_boundary": "each_condition_or_corruption",
            "eval_mode": "slide",
            "eval_size": list(args.eval_size),
            "eval_stride": list(args.eval_stride),
            "ignore_index": args.ignore_index,
            "cityscapes_c_severity": args.cityscapes_c_severity,
            "no_multiscale_or_flip": True,
            "target_labels_used_for_adaptation": False,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        },
        "parameter_scope": scope_summary,
        "method_initialization_sha256": initial_method_fingerprints[0],
        "records": records,
        "evaluated_samples": total_evaluated,
        "sample_ids_sha256": sample_ids_sha256,
        "expected_sample_ids_sha256": expected_sample_ids_sha256,
        "first_sample_id": all_sample_ids[0],
        "last_sample_id": all_sample_ids[-1],
        "diagnostics": finalize_diagnostics(total_diagnostics),
        "no_adapt_parity": {
            "enabled": args.parity_check,
            "comparisons": global_parity["comparisons"],
            "max_abs_diff": global_parity["max_abs_diff"],
            "atol": args.parity_atol,
            "passed": (not args.parity_check or global_parity["max_abs_diff"] <= args.parity_atol),
            "promoted_reference": noadapt_reference,
            "comparison_scope": (
                "exact crop logits against an unmodified deepcopy of the same reference "
                "checkpoint on the canonical prefix; the bound reference artifact is the "
                "existing full ACDC NoAdapt run and is not rerun"
            ),
        },
        "final": {
            "mean_mIoU": mean_miou,
            "mean_pixel_acc": mean_pixel_acc,
        },
        "peak_cuda_memory_bytes": peak_memory,
        "completed_at_unix": time.time(),
    }
    if not math.isfinite(mean_miou) or not math.isfinite(mean_pixel_acc):
        raise FloatingPointError("Non-finite final segmentation metric")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Base Hybrid-TTA segmentation evaluator")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-code-bundle-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--progress-file", default=None)
    parser.add_argument("--job-key", required=True)
    parser.add_argument(
        "--phase", required=True, choices=["parity", "smoke10", "smoke100", "selection", "full"]
    )
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--dataset", required=True, choices=["acdc", "cityscapes_c", "wilddash2"])
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--expected-samples", type=int, default=0)
    parser.add_argument("--disable-adaptation", action="store_true")
    parser.add_argument("--parity-check", action="store_true")
    parser.add_argument("--parity-atol", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-mode", default="slide", choices=["slide"])
    parser.add_argument("--eval-size", nargs=2, type=int, required=True)
    parser.add_argument("--eval-stride", nargs=2, type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=19)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--allow-cpu", action="store_true")

    parser.add_argument("--acdc-root", default=PROMOTED_DATA_ROOTS["acdc"])
    parser.add_argument("--acdc-split", default="train", choices=["train", "val"])
    parser.add_argument("--cityscapes-c-root", default=PROMOTED_DATA_ROOTS["cityscapes_c"])
    parser.add_argument("--cityscapes-c-severity", type=int, default=5)
    parser.add_argument("--cityscapes-c-split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--wilddash2-root", default=PROMOTED_DATA_ROOTS["wilddash2"])
    parser.add_argument("--wilddash2-split", default="validation", choices=["validation"])

    # Fields consumed by the shared strict source-checkpoint loader.
    parser.add_argument("--dinov3-repo", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--drop-path-rate", type=float, default=-1.0)
    parser.add_argument("--backbone-out-layers", default=None)
    parser.add_argument("--head-type", default=None)
    parser.add_argument("--head-dropout", type=float, default=-1.0)
    parser.add_argument("--head-hidden-channels", type=int, default=None)
    parser.add_argument("--head-norm-groups", type=int, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    output = Path(args.output).resolve()
    atomic_write_json(output, result)
    print(
        f"completed samples={result['evaluated_samples']} "
        f"mIoU={result['final']['mean_mIoU']:.6f} output={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
