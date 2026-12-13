"""Evaluate WHW on the three detection benchmarks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from datasets.coco_detection import COCO_CLASSES
from models.whw_vit_adapters import attach_whw_vit_adapters
from tasks.detection2d.eval_tta import (
    load_retinanet_from_checkpoint,
    make_loader,
)
from tasks.detection2d.whw_features import (
    WHW_LOGICAL_BS4_FORWARD,
    WHWRetinaNetFeatureExtractor,
)
from tta_library.whw import (
    COCO_LABEL_TO_CATEGORY_ID,
    WHW_ROI_ALIGN,
    WHW_SOURCE_BOX_RULE,
    WHW_SOURCE_SAMPLE_POLICY,
    WHW_TARGET_BOX_RULE,
    WHWFeatureAligner,
    load_source_cache,
    optimizer_for_whw,
    protocol_json,
    sha256_file,
)
from utils.coco_detection_eval import COCOEvaluator

COCOC_CONDITIONS = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)
COCOO_COUNTS = {
    "cartoon": 1996,
    "handmake": 961,
    "painting": 954,
    "sketch": 992,
    "tattoo": 918,
    "weather": 961,
}
PASCALC_COUNT = 4952
WHW_TARGET_BS1_FORWARD = "canonical_single_image_forward_one_update_per_image"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _conditions(args: argparse.Namespace) -> list[str]:
    specification = args.conditions.strip()
    if specification not in {"all", "common"}:
        requested = [item.strip() for item in specification.split(",") if item.strip()]
        if not requested:
            raise ValueError("--conditions resolved to an empty list")
        return requested
    if args.dataset in {"coco", "pascal"}:
        return list(COCOC_CONDITIONS)
    if args.dataset == "coco-o":
        return list(COCOO_COUNTS)
    raise ValueError(f"WHW does not support dataset={args.dataset!r}")


def _full_expected_count(dataset: str, condition: str) -> int:
    if dataset == "coco":
        return 5000
    if dataset == "pascal":
        return PASCALC_COUNT
    if dataset == "coco-o":
        return COCOO_COUNTS[condition]
    raise ValueError(dataset)


def _expected_processed_count(args: argparse.Namespace, dataset_size: int) -> int:
    count = dataset_size
    if args.max_batches > 0:
        count = min(count, args.max_batches * args.batch_size)
    return count


def _sample_id(target: Mapping[str, Any]) -> str:
    return str(target.get("sample_id", ""))


def _logical_batch_record(
    *,
    batch_index: int,
    targets: Sequence[Mapping[str, Any]],
    evaluated_count: int,
) -> dict[str, Any]:
    if evaluated_count < 0 or evaluated_count > len(targets):
        raise ValueError(f"evaluated_count {evaluated_count} is invalid for batch size {len(targets)}")
    sample_ids = [_sample_id(target) for target in targets]
    return {
        "logical_batch_index": int(batch_index),
        "actual_size": len(targets),
        "sample_ids": sample_ids,
        "evaluated_count": int(evaluated_count),
        "evaluated_sample_ids": sample_ids[:evaluated_count],
        "lookahead_count": len(targets) - evaluated_count,
        "lookahead_sample_ids": sample_ids[evaluated_count:],
    }


def _norm(parameters: Sequence[torch.nn.Parameter], *, gradients: bool) -> float:
    total = 0.0
    for parameter in parameters:
        value = parameter.grad if gradients else parameter.detach()
        if value is not None:
            total += float(value.float().square().sum().item())
    return math.sqrt(total)


class WHWOnlineAdapter:
    """Full-accuracy WHW: predict first, then update once per logical batch."""

    def __init__(
        self,
        model,
        source_payload: Mapping[str, Any],
        *,
        lr: float,
        device: torch.device,
        amp: bool,
        adaptation_enabled: bool,
        target_batching_protocol: str = WHW_LOGICAL_BS4_FORWARD,
    ) -> None:
        self.model = model
        self.device = device
        self.amp = bool(amp)
        self.adaptation_enabled = bool(adaptation_enabled)
        self.target_batching_protocol = str(target_batching_protocol)
        self.controller = attach_whw_vit_adapters(model, reduction=32, enabled=True)
        self.controller.assert_trainable_scope()
        self.extractor = WHWRetinaNetFeatureExtractor(model, object_score_threshold=0.3)
        self.aligner = WHWFeatureAligner(source_payload, device=device)
        self.parameters = list(self.controller.parameters())
        self.lr = float(lr)
        self.optimizer = optimizer_for_whw(self.parameters, lr=self.lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and device.type == "cuda")
        self.controller.set_enabled(self.adaptation_enabled)

    def reset(self) -> None:
        self.controller.reset()
        self.aligner.reset()
        self.optimizer = optimizer_for_whw(self.parameters, lr=self.lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and self.device.type == "cuda")
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        self.controller.set_enabled(self.adaptation_enabled)
        self.controller.assert_trainable_scope()

    @torch.no_grad()
    def _predict_without_adaptation(self, images: Sequence[torch.Tensor]):
        batch = self.extractor.target_batch(images)
        return batch.detections, {
            "loss": 0.0,
            "image_loss": 0.0,
            "object_loss": 0.0,
            "selected_objects": batch.selected_objects,
            "grad_norm": 0.0,
            "clipped_grad_norm": 0.0,
            "update_norm": 0.0,
            "updated": 0,
            "logical_batch_size": batch.batch_size,
            "prediction_forward": self.target_batching_protocol,
            "adaptation_forward": "disabled",
        }

    def predict_then_adapt(self, images: Sequence[torch.Tensor]):
        if not self.adaptation_enabled:
            return self._predict_without_adaptation(images)
        if self.model.training:
            raise RuntimeError("WHW freezes the source detector in eval mode")
        before = [parameter.detach().clone() for parameter in self.parameters]
        self.optimizer.zero_grad(set_to_none=True)
        autocast_enabled = self.amp and self.device.type == "cuda"
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16 if self.device.type == "cuda" else torch.bfloat16,
            enabled=autocast_enabled,
        ):
            batch = self.extractor.target_batch(images)
            loss, alignment_stats = self.aligner(batch.image_features, batch.object_features)
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"non-finite WHW loss: {float(loss.detach())}")

        updated = int(float(loss.detach()) > 0.0)
        grad_norm = 0.0
        clipped_grad_norm = 0.0
        if updated:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = _norm(self.parameters, gradients=True)
            # Released Swin path applies both global-norm clipping in the
            # evaluator and the optimizer wrapper's element-wise value clip.
            torch.nn.utils.clip_grad_norm_(self.parameters, max_norm=5.0)
            for parameter in self.parameters:
                if parameter.grad is not None:
                    parameter.grad.clamp_(min=-5.0, max=5.0)
            clipped_grad_norm = _norm(self.parameters, gradients=True)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        update_norm = math.sqrt(
            sum(
                float((parameter.detach() - previous).float().square().sum().item())
                for parameter, previous in zip(self.parameters, before)
            )
        )
        if updated and (grad_norm <= 0.0 or update_norm <= 0.0):
            raise RuntimeError(f"WHW update gate failed: grad_norm={grad_norm} update_norm={update_norm}")
        if self.model.training:
            raise RuntimeError("WHW forward/update changed the frozen detector to train mode")
        self.controller.assert_trainable_scope()
        return batch.detections, {
            **alignment_stats,
            "selected_objects": batch.selected_objects,
            "grad_norm": grad_norm,
            "clipped_grad_norm": clipped_grad_norm,
            "update_norm": update_norm,
            "updated": updated,
            "logical_batch_size": batch.batch_size,
            "prediction_forward": self.target_batching_protocol,
            "adaptation_forward": self.target_batching_protocol,
        }


def _evaluate_condition(
    adapter: WHWOnlineAdapter,
    loader,
    device: torch.device,
    args: argparse.Namespace,
    *,
    requested_sample_count: int | None = None,
) -> tuple[dict[str, Any], int]:
    evaluator = COCOEvaluator(loader.dataset.coco, loader.dataset.label_to_category_id)
    if requested_sample_count is None:
        requested_sample_count = len(loader.dataset)
    requested_sample_count = int(requested_sample_count)
    if requested_sample_count <= 0:
        raise ValueError("requested_sample_count must be positive")
    loss_values: list[float] = []
    image_loss_values: list[float] = []
    object_loss_values: list[float] = []
    grad_values: list[float] = []
    clipped_grad_values: list[float] = []
    update_values: list[float] = []
    selected_values: list[int] = []
    image_update_values: list[int] = []
    object_update_values: list[int] = []
    object_feature_values: list[int] = []
    num_updates = 0
    num_images = 0
    num_forwarded_images = 0
    partial_batches = 0
    num_batches = 0
    logical_batch_sizes: list[int] = []
    logical_batch_provenance: list[dict[str, Any]] = []
    start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for batch_index, (images, targets) in enumerate(loader, start=1):
        if args.max_batches > 0 and batch_index > args.max_batches:
            break
        remaining = requested_sample_count - num_images
        if remaining <= 0:
            break
        evaluated_in_batch = min(len(images), remaining)
        if len(images) != args.batch_size:
            partial_batches += 1
        logical_batch_sizes.append(len(images))
        logical_batch_provenance.append(
            _logical_batch_record(
                batch_index=batch_index,
                targets=targets,
                evaluated_count=evaluated_in_batch,
            )
        )
        images = [image.to(device, non_blocking=True) for image in images]
        outputs, stats = adapter.predict_then_adapt(images)
        if len(outputs) != len(images):
            raise RuntimeError(f"WHW output count {len(outputs)} != input count {len(images)}")
        for output in outputs:
            if output["boxes"].ndim != 2 or output["boxes"].shape[-1] != 4:
                raise RuntimeError(f"invalid WHW box output shape: {tuple(output['boxes'].shape)}")
            for name in ("boxes", "scores"):
                if not torch.isfinite(output[name]).all():
                    raise FloatingPointError(f"non-finite WHW output tensor: {name}")
        evaluator.update(outputs[:evaluated_in_batch], targets[:evaluated_in_batch])
        num_images += evaluated_in_batch
        num_forwarded_images += len(images)
        num_batches += 1
        loss_values.append(float(stats["loss"]))
        image_loss_values.append(float(stats["image_loss"]))
        object_loss_values.append(float(stats["object_loss"]))
        grad_values.append(float(stats["grad_norm"]))
        clipped_grad_values.append(float(stats["clipped_grad_norm"]))
        update_values.append(float(stats["update_norm"]))
        selected_values.append(int(stats["selected_objects"]))
        image_update_values.append(int(stats.get("image_updates", 0)))
        object_update_values.append(int(stats.get("object_updates", 0)))
        object_feature_values.append(int(stats.get("object_features", 0)))
        num_updates += int(stats["updated"])
        if args.log_every > 0 and batch_index % args.log_every == 0:
            print(
                f"WHW {batch_index}/{len(loader)} batches, evaluated={num_images}, "
                f"forwarded={num_forwarded_images}, "
                f"loss={stats['loss']:.6g}, updates={num_updates}",
                flush=True,
            )
    metrics = evaluator.compute()
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    metrics["tta_stats"] = {
        "method": "WHW_Ours",
        "prediction_timing": "predict_then_adapt_pre_update",
        "gate_prefix_policy": (
            getattr(
                args,
                "gate_prefix_policy",
                "evaluate_requested_prefix_forward_complete_logical_batches",
            )
        ),
        "logical_batch_size": args.batch_size,
        "prediction_forward": getattr(args, "target_batching_protocol", WHW_LOGICAL_BS4_FORWARD),
        "adaptation_forward": getattr(args, "target_batching_protocol", WHW_LOGICAL_BS4_FORWARD),
        "num_batches": num_batches,
        "num_partial_batches": partial_batches,
        "no_partial_batches": partial_batches == 0,
        "num_updates": num_updates,
        "requested_sample_count": requested_sample_count,
        "evaluated_sample_count": num_images,
        "forwarded_sample_count": num_forwarded_images,
        "lookahead_sample_count": num_forwarded_images - num_images,
        "logical_batch_sizes_observed": logical_batch_sizes,
        "evaluated_sample_ids": [
            sample_id for record in logical_batch_provenance for sample_id in record["evaluated_sample_ids"]
        ],
        "forwarded_sample_ids": [
            sample_id for record in logical_batch_provenance for sample_id in record["sample_ids"]
        ],
        "lookahead_sample_ids": [
            sample_id for record in logical_batch_provenance for sample_id in record["lookahead_sample_ids"]
        ],
        "logical_batch_provenance": logical_batch_provenance,
        "mean_loss": float(np.mean(loss_values)) if loss_values else 0.0,
        "mean_image_loss": float(np.mean(image_loss_values)) if image_loss_values else 0.0,
        "mean_object_loss": float(np.mean(object_loss_values)) if object_loss_values else 0.0,
        "mean_grad_norm": float(np.mean(grad_values)) if grad_values else 0.0,
        "mean_clipped_grad_norm": (float(np.mean(clipped_grad_values)) if clipped_grad_values else 0.0),
        "mean_update_norm": float(np.mean(update_values)) if update_values else 0.0,
        "mean_selected_objects": (float(np.mean(selected_values)) if selected_values else 0.0),
        "mean_image_stat_updates": (float(np.mean(image_update_values)) if image_update_values else 0.0),
        "mean_object_stat_updates": (float(np.mean(object_update_values)) if object_update_values else 0.0),
        "mean_aligned_object_features": (
            float(np.mean(object_feature_values)) if object_feature_values else 0.0
        ),
        "peak_memory_bytes": peak_memory,
        "elapsed_seconds": time.monotonic() - start,
        "amp": args.amp,
    }
    return metrics, num_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-stats", required=True)
    parser.add_argument("--expected-source-stats-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", default=None)
    parser.add_argument("--dataset", required=True, choices=["coco", "coco-o", "pascal"])
    parser.add_argument("--coco-root", default="data/COCO2017")
    parser.add_argument("--cococ-root", default="data/COCO-C")
    parser.add_argument("--cocoo-root", default="data/COCO-O/ood_coco")
    parser.add_argument("--pascal-root", default="data/pascal_voc/VOCdevkit")
    parser.add_argument("--pascalc-root", default="data/pascal_voc/Pascal-C")
    parser.add_argument("--pascal-year", default="2007")
    parser.add_argument("--split", default="val")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--phase", required=True, choices=["gate", "selection", "full"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--disable-adaptation", action="store_true")
    parser.add_argument(
        "--experimental-target-bs1",
        action="store_true",
        help=(
            "Opt in to the isolated WHW target-batch-size ablation. The default "
            "official WHW path still rejects every batch size other than four."
        ),
    )
    parser.add_argument(
        "--protocol-version",
        default=None,
        help="Required fresh protocol key for --experimental-target-bs1 only.",
    )
    parser.add_argument(
        "--experimental-selection-samples",
        type=int,
        default=0,
        help=(
            "Fixed COCO-C Gaussian-S5 prefix for an isolated bs1 LR-selection "
            "ablation. This is rejected by the official bs4 path and by full runs."
        ),
    )
    # Neutral checkpoint-loader overrides.  Non-neutral values are rejected by
    # the queue; defaults make the checkpoint payload authoritative.
    parser.add_argument("--dinov3-repo", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--drop-path-rate", type=float, default=-1.0)
    parser.add_argument("--out-layer", default=None)
    parser.add_argument("--out-channels", type=int, default=0)
    parser.add_argument("--norm-groups", type=int, default=0)
    parser.set_defaults(feature_pyramid=None)
    parser.add_argument("--pyramid-style", default=None)
    parser.add_argument("--min-size", type=int, default=0)
    parser.add_argument("--max-size", type=int, default=0)
    parser.add_argument("--anchor-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--anchor-ratios", nargs="+", type=float, default=None)
    parser.add_argument("--anchor-scales-per-octave", type=int, default=0)
    parser.add_argument("--bbox-loss-type", default=None)
    parser.add_argument("--score-thresh", type=float, default=-1.0)
    parser.add_argument("--nms-thresh", type=float, default=-1.0)
    parser.add_argument("--detections-per-img", type=int, default=0)
    parser.add_argument("--fg-iou-thresh", type=float, default=0.0)
    parser.add_argument("--bg-iou-thresh", type=float, default=0.0)
    parser.add_argument("--topk-candidates", type=int, default=0)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.set_defaults(reset_each_condition=True, disable_kitti_r40_eval=True)
    return parser.parse_args()


def configure_target_batch_protocol(args: argparse.Namespace) -> str | None:
    """Validate the opt-in batch ablation without changing the official default."""
    if args.experimental_target_bs1:
        if args.batch_size != 1:
            raise ValueError("--experimental-target-bs1 requires --batch-size 1")
        if not args.protocol_version or "bs1" not in args.protocol_version.lower():
            raise ValueError(
                "--experimental-target-bs1 requires a fresh --protocol-version containing 'bs1'"
            )
        args.target_batching_protocol = WHW_TARGET_BS1_FORWARD
        args.gate_prefix_policy = "evaluate_requested_prefix_exact_no_lookahead"
        run_protocol_version = str(args.protocol_version)
    elif args.batch_size != 4:
        raise ValueError("DET_WHW smoke, selection, and full runs require --batch-size 4")
    else:
        if args.protocol_version is not None:
            raise ValueError("--protocol-version is reserved for isolated experimental variants")
        args.target_batching_protocol = WHW_LOGICAL_BS4_FORWARD
        args.gate_prefix_policy = "evaluate_requested_prefix_forward_complete_logical_batches"
        run_protocol_version = None
    return run_protocol_version


def configure_experimental_selection_prefix(args: argparse.Namespace) -> bool:
    """Apply an explicitly isolated bs1 selection prefix, never the official path."""
    shortened = args.experimental_selection_samples > 0
    if not shortened:
        return False
    if (
        not args.experimental_target_bs1
        or args.phase != "selection"
        or args.max_samples > 0
        or args.max_batches > 0
    ):
        raise ValueError(
            "--experimental-selection-samples is only valid for an isolated "
            "bs1 selection with no other truncation flags"
        )
    if args.experimental_selection_samples > 5000:
        raise ValueError("--experimental-selection-samples cannot exceed 5000")
    args.max_samples = int(args.experimental_selection_samples)
    return True


def main() -> None:
    args = parse_args()
    run_protocol_version = configure_target_batch_protocol(args)
    shortened_bs1_selection = configure_experimental_selection_prefix(args)
    if args.severity != 5 and args.dataset in {"coco", "pascal"}:
        raise ValueError("DET_WHW reference detection protocol requires severity 5")
    if (
        args.phase in {"selection", "full"}
        and (args.max_samples > 0 or args.max_batches > 0)
        and not shortened_bs1_selection
    ):
        raise ValueError("selection/full phases cannot truncate the target stream")
    if (
        not args.experimental_target_bs1
        and args.phase == "gate"
        and args.max_samples == 10
        and args.max_batches > 0
    ):
        raise ValueError("gate10 uses exactly three full logical bs4 batches; omit --max-batches")
    if args.phase in {"selection", "full"} and args.disable_adaptation:
        raise ValueError("selection/full phases require WHW adaptation")
    if args.phase == "full" and args.conditions not in {"all", "common"}:
        raise ValueError("full phase must evaluate the complete reference condition set")
    if args.lr <= 0:
        raise ValueError("WHW learning rate must be positive")
    if args.phase == "selection":
        if args.dataset != "coco" or args.conditions != "gaussian_noise":
            raise ValueError("WHW LR selection is exactly COCO-C gaussian_noise severity-5")
    _set_seed(args.seed)
    if args.dataset in {"coco", "coco-o"} and args.split == "val":
        args.split = "val2017"
    if args.dataset == "pascal" and args.split == "val":
        args.split = "test"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_sha = sha256_file(args.checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha != args.expected_checkpoint_sha256:
        raise ValueError(
            f"checkpoint SHA256 mismatch: {checkpoint_sha} != {args.expected_checkpoint_sha256}"
        )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if list(checkpoint.get("classes") or []) != list(COCO_CLASSES):
        raise ValueError("checkpoint class mapping is not the reference COCO mapping")
    source_payload, source_report = load_source_cache(
        args.source_stats,
        expected_artifact_sha256=args.expected_source_stats_sha256,
        checkpoint_path=args.checkpoint,
        expected_checkpoint_sha256=checkpoint_sha,
        expected_class_names=COCO_CLASSES,
        expected_feature_names=["p2", "p3", "p4", "p5", "p6"],
        expected_source_sample_count=2000,
        expected_sampling_seed=2021,
        expected_source_sample_policy=WHW_SOURCE_SAMPLE_POLICY,
        expected_label_to_category_id=COCO_LABEL_TO_CATEGORY_ID,
        expected_source_box_rule=WHW_SOURCE_BOX_RULE,
        expected_target_box_rule=WHW_TARGET_BOX_RULE,
        expected_roi_align=WHW_ROI_ALIGN,
        expected_object_labels=range(len(COCO_CLASSES)),
    )
    if source_payload.get("source_statistics_forward") != WHW_LOGICAL_BS4_FORWARD:
        raise ValueError(
            "source-statistics forward protocol mismatch: "
            f"{source_payload.get('source_statistics_forward')!r} != "
            f"{WHW_LOGICAL_BS4_FORWARD!r}"
        )
    source_statistics_batch_size = int(source_payload.get("logical_batch_size", -1))
    if source_statistics_batch_size != 4:
        raise ValueError("source-statistics cache is not the verified bs4 cache")
    if not args.experimental_target_bs1 and source_statistics_batch_size != args.batch_size:
        raise ValueError("source-statistics logical batch size is not four")
    if run_protocol_version is None:
        run_protocol_version = str(source_payload["protocol_version"])
    model = load_retinanet_from_checkpoint(args, checkpoint).to(device).eval()
    adapter = WHWOnlineAdapter(
        model,
        source_payload,
        lr=args.lr,
        device=device,
        amp=args.amp,
        adaptation_enabled=not args.disable_adaptation,
        target_batching_protocol=args.target_batching_protocol,
    )
    report = adapter.controller.parameter_report()
    adapter_initial_state_sha256 = _state_sha256(adapter.controller.initial_adapter_state())
    conditions = _conditions(args)
    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "args.json", vars(args))
    _write_json(
        output_dir / "protocol.json",
        {
            "method": "WHW_Ours",
            "official_upstream_commit": "aebb6fdd29fa595e89a75c567d859e868cc0ae85",
            "official_variant": "Ours_full_accuracy_not_Ours-Skip",
            "port": "faithful_torchvision_retinanet",
            "protocol_version": run_protocol_version,
            "batch_size": args.batch_size,
            "batching": args.target_batching_protocol,
            "prediction_forward": args.target_batching_protocol,
            "adaptation_forward": args.target_batching_protocol,
            "source_statistics_forward": WHW_LOGICAL_BS4_FORWARD,
            "source_statistics_batch_size": source_statistics_batch_size,
            "experimental_target_bs1": args.experimental_target_bs1,
            "experimental_selection_sample_count": (
                args.experimental_selection_samples if shortened_bs1_selection else None
            ),
            "promotion_allowed": not args.experimental_target_bs1,
            "only_changed_from_official_target_protocol": (
                (
                    "target_batch_size_resulting_update_frequency_and_fixed_selection_prefix"
                    if shortened_bs1_selection
                    else "target_batch_size_and_resulting_update_frequency"
                )
                if args.experimental_target_bs1
                else None
            ),
            "prediction_timing": "predict_then_adapt",
            "target_annotations_used_for_adaptation": False,
            "source_images_available_during_target_adaptation": False,
            "target_probability": "native_retinanet_sigmoid_bernoulli",
            "target_object_rule": WHW_TARGET_BOX_RULE,
            "source_object_rule": WHW_SOURCE_BOX_RULE,
            "optimizer": {
                "type": "SGD",
                "lr": args.lr,
                "momentum": 0.9,
                "weight_decay": 0.05,
                "weight_decay_scope": "all_adapter_parameters_in_one_group",
                "nesterov": False,
            },
            "gradient_clip": {"global_norm": 5.0, "per_element_value": 5.0},
            "ema_gamma": 128,
            "frequency_weight": "min(log(max_count/class_count)+0.01,10)^2",
            "source_cache": json.loads(protocol_json(source_payload)),
            "source_cache_report": source_report,
            "checkpoint_sha256": checkpoint_sha,
            "trainable_names": list(report.trainable_names),
            "trainable_numel": report.trainable_numel,
            "adapter_initialization_seed": args.seed,
            "adapter_initial_state_sha256": adapter_initial_state_sha256,
            "frozen_names": list(report.frozen_names),
            "frozen_numel": report.frozen_numel,
            "reset": "adapter_optimizer_and_target_statistics_each_condition",
            "adaptation_enabled": not args.disable_adaptation,
            "gate10_forward_policy": (
                "requested10_evaluated10_forwarded10_no_lookahead"
                if args.experimental_target_bs1
                else "requested10_evaluated10_forwarded12_last2_lookahead_three_full_logical_bs4_batches"
            ),
            "gate_prefix_policy": args.gate_prefix_policy,
        },
    )

    rows: list[dict[str, Any]] = []
    total_images = 0
    total_forwarded_images = 0
    total_lookahead_images = 0
    total_partial_batches = 0
    expected_counts: dict[str, int] = {}
    forwarded_counts: dict[str, int] = {}
    lookahead_counts: dict[str, int] = {}
    condition_batch_provenance: dict[str, list[dict[str, Any]]] = {}
    logical_batch_provenance: list[dict[str, Any]] = []
    logical_batch_sizes_observed: list[int] = []
    evaluated_sample_ids: list[str] = []
    forwarded_sample_ids: list[str] = []
    lookahead_sample_ids: list[str] = []
    for condition in conditions:
        adapter.reset()
        full_expected = _full_expected_count(args.dataset, condition)
        requested_dataset_size = (
            min(full_expected, args.max_samples) if args.max_samples > 0 else full_expected
        )
        expected_processed = _expected_processed_count(args, requested_dataset_size)
        gate10_lookahead = (
            not args.experimental_target_bs1
            and args.phase == "gate"
            and args.max_samples == 10
            and expected_processed == 10
        )
        forwarded_dataset_size = 12 if gate10_lookahead else requested_dataset_size
        loader_args = argparse.Namespace(**vars(args))
        if gate10_lookahead:
            loader_args.max_samples = forwarded_dataset_size
        dataset, loader = make_loader(loader_args, condition)
        if len(dataset) != forwarded_dataset_size:
            raise RuntimeError(
                f"{condition} dataset count {len(dataset)} != forwarded expectation "
                f"{forwarded_dataset_size}"
            )
        expected_counts[condition] = expected_processed
        print(
            f"WHW condition={condition} requested={expected_processed} "
            f"forward_limit={len(dataset)} lr={args.lr:g} "
            f"adaptation={not args.disable_adaptation}",
            flush=True,
        )
        metrics, processed = _evaluate_condition(
            adapter,
            loader,
            device,
            args,
            requested_sample_count=expected_processed,
        )
        if processed != expected_processed or metrics.get("num_images") != expected_processed:
            raise RuntimeError(
                f"{condition} processed/evaluator count mismatch: "
                f"{processed}/{metrics.get('num_images')} != {expected_processed}"
            )
        tta_stats = metrics["tta_stats"]
        forwarded = int(tta_stats["forwarded_sample_count"])
        lookahead = int(tta_stats["lookahead_sample_count"])
        expected_forwarded = 12 if gate10_lookahead else expected_processed
        if forwarded != expected_forwarded or lookahead != expected_forwarded - expected_processed:
            raise RuntimeError(
                f"{condition} forwarded/lookahead mismatch: "
                f"{forwarded}/{lookahead} != "
                f"{expected_forwarded}/{expected_forwarded - expected_processed}"
            )
        if gate10_lookahead and (
            list(tta_stats["logical_batch_sizes_observed"]) != [4, 4, 4]
            or int(tta_stats["num_partial_batches"]) != 0
        ):
            raise RuntimeError("gate10 did not execute exactly three full logical bs4 batches")
        forwarded_counts[condition] = forwarded
        lookahead_counts[condition] = lookahead
        condition_records = [dict(record) for record in tta_stats["logical_batch_provenance"]]
        condition_batch_provenance[condition] = condition_records
        logical_batch_provenance.extend(dict(record) for record in condition_records)
        logical_batch_sizes_observed.extend(tta_stats["logical_batch_sizes_observed"])
        evaluated_sample_ids.extend(tta_stats["evaluated_sample_ids"])
        forwarded_sample_ids.extend(tta_stats["forwarded_sample_ids"])
        lookahead_sample_ids.extend(tta_stats["lookahead_sample_ids"])
        total_forwarded_images += forwarded
        total_lookahead_images += lookahead
        total_partial_batches += int(tta_stats["num_partial_batches"])
        metrics["condition"] = condition
        metrics["expected_num_images"] = expected_processed
        _write_json(output_dir / f"{condition}_metrics.json", metrics)
        rows.append(
            {
                "condition": condition,
                "COCO_bbox_AP": metrics["COCO_bbox_AP"],
                "mAP50": metrics["mAP50"],
                "mAP75": metrics["mAP75"],
                "num_images": processed,
                "num_updates": metrics["tta_stats"]["num_updates"],
                "mean_loss": metrics["tta_stats"]["mean_loss"],
                "peak_memory_bytes": metrics["tta_stats"]["peak_memory_bytes"],
            }
        )
        total_images += processed

    summary_path = output_dir / "summary.tsv"
    fieldnames = list(rows[0])
    with open(summary_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(
            {
                "condition": "mean",
                "COCO_bbox_AP": float(np.mean([row["COCO_bbox_AP"] for row in rows])),
                "mAP50": float(np.mean([row["mAP50"] for row in rows])),
                "mAP75": float(np.mean([row["mAP75"] for row in rows])),
                "num_images": total_images,
                "num_updates": sum(int(row["num_updates"]) for row in rows),
                "mean_loss": float(np.mean([row["mean_loss"] for row in rows])),
                "peak_memory_bytes": max(int(row["peak_memory_bytes"]) for row in rows),
            }
        )
    if args.phase == "selection":
        dataset_key = "coco_c_gaussian_s5_selection"
    elif args.phase == "full" and args.dataset == "coco":
        dataset_key = "coco_c_full15_s5"
    elif args.phase == "full" and args.dataset == "pascal":
        dataset_key = "pascal_c_full15_s5"
    elif args.phase == "full":
        dataset_key = "coco_o_six_domains"
    else:
        dataset_key = f"{args.dataset}_{','.join(conditions)}_gate{total_images}"
    expected_total = sum(expected_counts.values())
    if total_images != expected_total:
        raise RuntimeError(f"total sample count {total_images} != expected {expected_total}")
    completion = {
        "status": "completed",
        "method": "WHW_Ours",
        "phase": args.phase,
        "dataset": args.dataset,
        "dataset_key": dataset_key,
        "conditions": conditions,
        "condition_sample_counts": {str(row["condition"]): int(row["num_images"]) for row in rows},
        "expected_condition_sample_counts": expected_counts,
        "condition_forwarded_sample_counts": forwarded_counts,
        "condition_lookahead_sample_counts": lookahead_counts,
        "condition_logical_batch_provenance": condition_batch_provenance,
        "lr": args.lr,
        "seed": args.seed,
        "protocol_version": run_protocol_version,
        "job_key": (
            f"WHW_Ours/{checkpoint.get('args', {}).get('vfm_id') or 'dinov3_vitb16'}/"
            f"{dataset_key}/{args.lr:g}/{args.seed}/{run_protocol_version}"
        ),
        "checkpoint_sha256": checkpoint_sha,
        "source_stats_sha256": source_report["artifact_sha256"],
        "expected_source_stats_sha256": args.expected_source_stats_sha256,
        "adapter_initial_state_sha256": adapter_initial_state_sha256,
        "summary": str(summary_path.resolve()),
        "summary_sha256": sha256_file(summary_path),
        "sample_count": total_images,
        "expected_sample_count": expected_total,
        "requested_sample_count": expected_total,
        "evaluated_sample_count": total_images,
        "forwarded_sample_count": total_forwarded_images,
        "lookahead_sample_count": total_lookahead_images,
        "logical_batch_sizes_observed": logical_batch_sizes_observed,
        "num_partial_batches": total_partial_batches,
        "no_partial_batches": total_partial_batches == 0,
        "evaluated_sample_ids": evaluated_sample_ids,
        "forwarded_sample_ids": forwarded_sample_ids,
        "lookahead_sample_ids": lookahead_sample_ids,
        "logical_batch_provenance": logical_batch_provenance,
        "adaptation_enabled": not args.disable_adaptation,
        "batch_size": args.batch_size,
        "batching": args.target_batching_protocol,
        "prediction_forward": args.target_batching_protocol,
        "adaptation_forward": args.target_batching_protocol,
        "source_statistics_forward": WHW_LOGICAL_BS4_FORWARD,
        "source_statistics_batch_size": source_statistics_batch_size,
        "experimental_target_bs1": args.experimental_target_bs1,
        "experimental_selection_sample_count": (
            args.experimental_selection_samples if shortened_bs1_selection else None
        ),
        "promotion_allowed": not args.experimental_target_bs1,
        "gate_prefix_policy": args.gate_prefix_policy,
    }
    _write_json(output_dir / "completion.json", completion)
    print(json.dumps(completion, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
