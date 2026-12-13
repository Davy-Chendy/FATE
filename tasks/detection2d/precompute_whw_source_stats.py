"""Precompute deployment-time source statistics for the WHW RetinaNet port."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.coco_detection import COCO_CLASSES, COCODetectionDataset
from datasets.kitti_detection import detection_collate_fn
from tasks.detection2d.eval_tta import load_retinanet_from_checkpoint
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
    RunningCovariance,
    build_source_cache_payload,
    save_source_cache,
    sha256_file,
    validate_source_cache,
)


def _loader_args() -> SimpleNamespace:
    """Neutral overrides: checkpoint payload remains the architecture authority."""

    return SimpleNamespace(
        num_classes=0,
        drop_path_rate=-1.0,
        out_layer=None,
        out_channels=0,
        norm_groups=0,
        feature_pyramid=None,
        pyramid_style=None,
        min_size=0,
        max_size=0,
        anchor_sizes=None,
        anchor_ratios=None,
        anchor_scales_per_octave=0,
        bbox_loss_type=None,
        score_thresh=-1.0,
        nms_thresh=-1.0,
        detections_per_img=0,
        fg_iou_thresh=0.0,
        bg_iou_thresh=0.0,
        topk_candidates=0,
        dinov3_repo=None,
        model_name=None,
        weights=None,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--coco-root", default="data/COCO2017")
    parser.add_argument("--source-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expected-checkpoint-sha256", default=None)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    if args.source_samples != 2000:
        raise ValueError(
            "The primary DET_WHW protocol is paper-first and requires exactly 2000 source images; "
            "the released-code 5001-image behavior is audit-only, not silently interchangeable"
        )
    if args.batch_size != 4:
        raise ValueError("DET_WHW source statistics require logical --batch-size 4")
    if args.seed != 2021:
        raise ValueError("DET_WHW source-statistics sampling seed is fixed to 2021")
    _set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint_sha = sha256_file(args.checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha != args.expected_checkpoint_sha256:
        raise ValueError(
            f"checkpoint SHA256 mismatch: {checkpoint_sha} != {args.expected_checkpoint_sha256}"
        )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if list(checkpoint.get("classes") or []) != list(COCO_CLASSES):
        raise ValueError("source checkpoint COCO class mapping mismatch")
    model = load_retinanet_from_checkpoint(_loader_args(), checkpoint).to(device).eval()
    model.requires_grad_(False)
    extractor = WHWRetinaNetFeatureExtractor(model)

    dataset = COCODetectionDataset(
        args.coco_root,
        split="train2017",
        random_flip_prob=0.0,
        photometric_prob=0.0,
        max_samples=args.source_samples,
        filter_empty=False,
    )
    if len(dataset) != args.source_samples:
        raise RuntimeError(f"expected {args.source_samples} source samples, found {len(dataset)}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=detection_collate_fn,
    )

    image_accumulators: dict[str, RunningCovariance] = {}
    object_accumulators: dict[int, RunningCovariance] = {}
    seen_ids: list[str] = []
    object_generator = torch.Generator(device="cpu").manual_seed(args.seed)
    selected_object_count = 0
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device, non_blocking=True) for image in images]
        device_targets = [
            {
                **target,
                "boxes": target["boxes"].to(device, non_blocking=True),
                "labels": target["labels"].to(device, non_blocking=True),
            }
            for target in targets
        ]
        batch = extractor.source_batch(
            images,
            device_targets,
            generator=object_generator,
        )
        if batch.batch_size != args.batch_size or len(images) != args.batch_size:
            raise RuntimeError("WHW source-statistics logical batch size changed from four")
        selected_object_count += batch.selected_objects
        for name, values in batch.image_features.items():
            image_accumulators.setdefault(name, RunningCovariance(values.shape[1])).update(values)
        for label, values in batch.object_features.items():
            object_accumulators.setdefault(label, RunningCovariance(values.shape[1])).update(values)
        seen_ids.extend(str(target["sample_id"]) for target in targets)
        if args.log_every > 0 and batch_index % args.log_every == 0:
            print(
                f"WHW source stats: {len(seen_ids)}/{len(dataset)} images, "
                f"object classes={len(object_accumulators)}",
                flush=True,
            )

    expected_ids = [str(image_id) for image_id in dataset.ids]
    if seen_ids != expected_ids:
        raise RuntimeError("source sample order/IDs changed during collection")
    missing_classes = [label for label in range(len(COCO_CLASSES)) if label not in object_accumulators]
    if missing_classes:
        raise RuntimeError(f"source statistics lack COCO classes: {missing_classes}")
    if list(image_accumulators) != list(WHW_ROI_ALIGN["feature_levels"]):
        raise RuntimeError(
            f"source FPN levels {list(image_accumulators)} != {WHW_ROI_ALIGN['feature_levels']}"
        )
    image_statistics = {name: accumulator.finalize() for name, accumulator in image_accumulators.items()}
    object_statistics = {label: object_accumulators[label].finalize() for label in range(len(COCO_CLASSES))}
    payload = build_source_cache_payload(
        checkpoint_path=args.checkpoint,
        checkpoint_sha256=checkpoint_sha,
        sample_ids=seen_ids,
        sampling_seed=args.seed,
        class_names=COCO_CLASSES,
        label_to_category_id=dataset.label_to_category_id,
        image_statistics=image_statistics,
        object_statistics=object_statistics,
        source_box_rule=WHW_SOURCE_BOX_RULE,
        target_box_rule=WHW_TARGET_BOX_RULE,
        roi_align=WHW_ROI_ALIGN,
        source_sample_policy=WHW_SOURCE_SAMPLE_POLICY,
    )
    payload["logical_batch_size"] = args.batch_size
    payload["source_statistics_forward"] = WHW_LOGICAL_BS4_FORWARD
    validate_source_cache(
        payload,
        checkpoint_path=args.checkpoint,
        expected_class_names=COCO_CLASSES,
        expected_feature_names=list(image_statistics),
        expected_source_sample_count=2000,
        expected_sampling_seed=2021,
        expected_source_sample_policy=WHW_SOURCE_SAMPLE_POLICY,
        expected_label_to_category_id=COCO_LABEL_TO_CATEGORY_ID,
        expected_source_box_rule=WHW_SOURCE_BOX_RULE,
        expected_target_box_rule=WHW_TARGET_BOX_RULE,
        expected_roi_align=WHW_ROI_ALIGN,
        expected_object_labels=range(len(COCO_CLASSES)),
    )
    save_source_cache(args.output, payload)
    artifact_sha = sha256_file(args.output)
    sidecar = {
        "status": "completed",
        "artifact": str(Path(args.output).resolve()),
        "artifact_sha256": artifact_sha,
        "source_checkpoint": str(Path(args.checkpoint).resolve()),
        "source_checkpoint_sha256": checkpoint_sha,
        "source_sample_count": len(seen_ids),
        "source_sample_ids_sha256": payload["source_sample_ids_sha256"],
        "source_sampling_seed": args.seed,
        "source_sample_policy": payload["source_sample_policy"],
        "logical_batch_size": args.batch_size,
        "batching": WHW_LOGICAL_BS4_FORWARD,
        "source_statistics_forward": WHW_LOGICAL_BS4_FORWARD,
        "amp": False,
        "compute_dtype": "float32",
        "source_box_rule": payload["source_box_rule"],
        "target_box_rule": payload["target_box_rule"],
        "roi_align": payload["roi_align"],
        "selected_source_objects": selected_object_count,
        "image_shapes": {
            name: list(statistic["mean"].shape) for name, statistic in image_statistics.items()
        },
        "object_shapes": {
            str(label): list(statistic["mean"].shape) for label, statistic in object_statistics.items()
        },
        "protocol_version": payload["protocol_version"],
        "official_upstream_commit": payload["official_upstream_commit"],
    }
    sidecar_path = f"{args.output}.json"
    temporary = f"{sidecar_path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(sidecar, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, sidecar_path)
    print(json.dumps(sidecar, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
