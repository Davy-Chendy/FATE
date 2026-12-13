#!/usr/bin/env python3
"""Compute a source-checkpoint-bound Fisher for Bernoulli RetinaNet EATA."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.coco_detection import COCODetectionDataset
from datasets.kitti_detection import detection_collate_fn
from models.dinov3_detection import detection_forward_with_logits
from tasks.detection2d.eata_fisher import FISHER_OBJECTIVE, SCHEMA_VERSION, sha256_file
from tasks.detection2d.eval_tta import (
    collect_norm_affine_params,
    load_retinanet_from_checkpoint,
    select_detection_logits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, default=Path("data/COCO2017"))
    parser.add_argument("--split", default="train2017")
    parser.add_argument("--fisher-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--tta-score-thresh", type=float, default=0.001)
    parser.add_argument("--max-tta-anchors", type=int, default=4096)
    parser.add_argument("--pseudo-thresh", type=float, default=0.5)
    return parser.parse_args()


def model_args(checkpoint: Path) -> argparse.Namespace:
    return argparse.Namespace(
        checkpoint=str(checkpoint),
        dinov3_repo=None,
        model_name=None,
        weights=None,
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
        num_classes=0,
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.fisher_size <= 0 or args.batch_size <= 0:
        raise ValueError("Fisher size and batch size must be positive")
    if args.batch_size != 1:
        raise ValueError("Detection Fisher is protocol-locked to batch size one")
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.time()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = load_retinanet_from_checkpoint(model_args(args.checkpoint), checkpoint).cuda()
    model.eval()
    params, names = collect_norm_affine_params(model, method="eata_fisher_fallback")
    named_params = dict(zip(names, params))
    references = {name: param.detach().float().cpu().clone() for name, param in named_params.items()}
    fisher_sums = {
        name: torch.zeros_like(param, dtype=torch.float32, device=param.device)
        for name, param in named_params.items()
    }
    missing_gradient_steps = {name: 0 for name in names}

    dataset = COCODetectionDataset(
        root=args.coco_root,
        split=args.split,
        random_flip_prob=0.0,
        photometric_prob=0.0,
    )
    if args.fisher_size > len(dataset):
        raise ValueError(f"Fisher size {args.fisher_size} exceeds source dataset size {len(dataset)}")
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator)[: args.fisher_size].tolist()
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=detection_collate_fn,
    )

    losses = []
    sample_ids = []
    selected_counts = []
    gradient_batches = 0
    zero_candidate_sample_indices = []
    for step, (images, targets) in enumerate(loader, start=1):
        images = [image.cuda(non_blocking=True) for image in images]
        _, head_outputs = detection_forward_with_logits(model, images)
        logits, _ = select_detection_logits(
            head_outputs,
            args.tta_score_thresh,
            args.max_tta_anchors,
            "score_topk",
            1000,
        )
        sample_ids.extend(str(target["sample_id"]) for target in targets)
        if logits.numel() == 0:
            zero_candidate_sample_indices.append(indices[step - 1])
            losses.append(0.0)
            selected_counts.append(0)
            for name in names:
                missing_gradient_steps[name] += 1
            model.zero_grad(set_to_none=True)
            if step == 1 or step % 100 == 0 or step == len(loader):
                print(
                    f"detection fisher step={step}/{len(loader)} loss=0.000000 anchors=0 "
                    "(zero candidate contribution)",
                    flush=True,
                )
            continue
        pseudo_targets = (logits.detach().sigmoid() >= args.pseudo_thresh).float()
        loss = F.binary_cross_entropy_with_logits(logits, pseudo_targets, reduction="mean")
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite Fisher pseudo BCE at step {step}")
        loss.backward()
        for name, param in named_params.items():
            if param.grad is None:
                missing_gradient_steps[name] += 1
                continue
            fisher_sums[name].add_(param.grad.detach().float().square())
        model.zero_grad(set_to_none=True)
        gradient_batches += 1
        losses.append(float(loss.detach().item()))
        selected_counts.append(int(logits.shape[0]))
        if step == 1 or step % 100 == 0 or step == len(loader):
            print(
                f"detection fisher step={step}/{len(loader)} loss={losses[-1]:.6f} "
                f"anchors={selected_counts[-1]}",
                flush=True,
            )

    entries = {}
    all_values = []
    zero_fisher_parameter_names = []
    fisher_denominator_samples = len(sample_ids)
    if fisher_denominator_samples != args.fisher_size:
        raise RuntimeError(
            f"Detection Fisher processed {fisher_denominator_samples} samples, expected {args.fisher_size}"
        )
    for name in names:
        fisher = (fisher_sums[name] / fisher_denominator_samples).cpu()
        if not torch.isfinite(fisher).all():
            raise RuntimeError(f"Invalid Fisher for {name}")
        if not bool((fisher > 0).any()):
            zero_fisher_parameter_names.append(name)
        entries[name] = {"fisher": fisher, "reference": references[name]}
        all_values.append(fisher.flatten())
    flat = torch.cat(all_values)
    if not bool((flat > 0).any()):
        raise RuntimeError("Detection Fisher is zero for every adaptation parameter")

    sample_hash = hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "line_status": "source_preparation",
        "objective": FISHER_OBJECTIVE,
        "probability_model": "retinanet_independent_bernoulli",
        "pseudo_label_rule": f"sigmoid_probability_gte_{args.pseudo_thresh}",
        "source_dataset": f"COCO2017/{args.split}",
        "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": sha256_file(args.checkpoint),
        "fisher_size": len(sample_ids),
        "fisher_batch_size": 1,
        "gradient_batches": gradient_batches,
        "fisher_denominator_samples": fisher_denominator_samples,
        "zero_candidate_samples": len(zero_candidate_sample_indices),
        "zero_candidate_sample_indices": zero_candidate_sample_indices,
        "seed": args.seed,
        "adaptation_scope": "normalization_affine",
        "anchor_selection": "score_topk",
        "tta_score_thresh": args.tta_score_thresh,
        "max_tta_anchors": args.max_tta_anchors,
        "parameter_names": names,
        "zero_fisher_parameter_names": zero_fisher_parameter_names,
        "missing_gradient_steps": missing_gradient_steps,
        "num_parameter_tensors": len(names),
        "num_parameter_values": int(flat.numel()),
        "mean_source_pseudo_bce": float(np.mean(losses)),
        "mean_selected_anchors": float(np.mean(selected_counts)),
        "fisher_min": float(flat.min().item()),
        "fisher_max": float(flat.max().item()),
        "fisher_mean": float(flat.mean().item()),
        "fisher_positive_fraction": float((flat > 0).float().mean().item()),
        "sample_identifier_sha256": sample_hash,
        "sample_indices": indices,
        "seconds": time.time() - started,
    }
    artifact = {**metadata, "entries": entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(artifact, temporary)
    os.replace(temporary, args.output)
    write_json(args.output.with_suffix(".json"), {**metadata, "artifact_path": str(args.output)})
    print(
        json.dumps(
            {
                key: value
                for key, value in metadata.items()
                if key not in {"sample_indices", "parameter_names"}
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
