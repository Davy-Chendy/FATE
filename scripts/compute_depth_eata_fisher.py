#!/usr/bin/env python3
"""Precompute checkpoint-bound task-native Fisher artifacts for depth EATA."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_dinov3_kitti_depth import image_to_tensor, read_split
from scripts.train_vfm_depth_source import normalize_image, parse_split
from tasks.depth.dinov3_kitti import (
    build_depther,
    configure_norm_adaptation,
    forward_scores,
    scores_to_probabilities,
)
from tasks.depth.eata_fisher import (
    FISHER_OBJECTIVE,
    SCHEMA_VERSION,
    sha256_file,
    task_native_pseudo_nll,
)
from tasks.depth.eval_vfm_tta import (
    configure_adaptation_model,
    load_vfm_depth_model,
    task_native_probabilities,
)

VFMS = ("dinov3b", "dinov2_vitb14", "beit_base_patch16", "ibot_vitb16")


class NYUFisherImages(Dataset):
    def __init__(self, root: Path, input_hw: tuple[int, int]):
        self.root = root
        self.rows = parse_split(root / "nyu_train.txt")
        self.input_hw = input_hw

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        image_rel, _depth_rel = self.rows[index]
        image = Image.open(self.root / image_rel).convert("RGB")
        height, width = self.input_hw
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        return normalize_image(image), image_rel


class KITTIFisherImages(Dataset):
    def __init__(self, records: list[Any], input_hw: tuple[int, int], do_kb_crop: bool):
        self.records = records
        self.input_hw = input_hw
        self.do_kb_crop = do_kb_crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        image_path = self.records[index].image
        image = Image.open(image_path).convert("RGB")
        if self.do_kb_crop:
            width, height = image.size
            top = max(0, height - 352)
            left = max(0, int((width - 1216) / 2))
            image = image.crop((left, top, min(width, left + 1216), min(height, top + 352)))
        return image_to_tensor(image, self.input_hw), str(image_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vfm", choices=VFMS, required=True)
    parser.add_argument("--source-dataset", choices=("kitti", "nyu"), required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fisher-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--input-height", type=int, default=0)
    parser.add_argument("--input-width", type=int, default=0)
    parser.add_argument("--nyu-root", type=Path, default=Path("data/NYU"))
    parser.add_argument("--kitti-root", type=Path, default=Path("data/KITTI_RAW"))
    parser.add_argument("--image-root", type=Path, default=Path("data/KITTI_RAW"))
    parser.add_argument("--train-depth-root", type=Path, default=Path("data/KITTI_DEPTH/train"))
    parser.add_argument("--val-depth-root", type=Path, default=Path("data/KITTI_DEPTH/val"))
    parser.add_argument(
        "--kitti-train-split",
        type=Path,
        default=ROOT / "data/kitti_depth/bts/eigen_train_files_with_gt.txt",
    )
    parser.add_argument("--do-kb-crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dinov3-repo", type=Path, default=ROOT / "external/dinov3")
    parser.add_argument("--backbone", default="dinov3_vitb16")
    parser.add_argument(
        "--backbone-weights",
        type=Path,
        default=ROOT / "checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
    )
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--adaptation-scope", choices=("all_norm", "backbone_norm"), default="all_norm")
    parser.add_argument("--autocast-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    return parser.parse_args()


def check_cuda_policy() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")


def input_hw(args: argparse.Namespace, checkpoint: dict[str, Any] | None) -> tuple[int, int]:
    if args.input_height > 0 and args.input_width > 0:
        return args.input_height, args.input_width
    if checkpoint is not None:
        size = checkpoint.get("img_size", 448)
        if isinstance(size, (list, tuple)):
            return int(size[0]), int(size[1])
        return int(size), int(size)
    return (352, 1120) if args.source_dataset == "kitti" else (416, 544)


def build_source_dataset(args: argparse.Namespace, size_hw: tuple[int, int]) -> Dataset:
    if args.source_dataset == "nyu":
        return NYUFisherImages(args.nyu_root, size_hw)
    records, _metadata = read_split(
        args.kitti_train_split,
        image_roots=[args.image_root, args.kitti_root],
        depth_roots=[args.train_depth_root, args.val_depth_root, args.kitti_root, args.image_root],
        limit=0,
    )
    return KITTIFisherImages(records, size_hw, args.do_kb_crop)


def sample_subset(dataset: Dataset, count: int, seed: int) -> tuple[Subset, list[int]]:
    if count <= 0:
        raise ValueError("--fisher-size must be positive")
    if len(dataset) < count:
        raise RuntimeError(
            f"Source dataset has {len(dataset)} samples, fewer than requested Fisher size {count}"
        )
    generator = np.random.default_rng(seed)
    indices = generator.choice(len(dataset), size=count, replace=False).tolist()
    return Subset(dataset, indices), indices


def build_model(args: argparse.Namespace) -> tuple[nn.Module, dict[str, Any] | None]:
    if args.vfm != "dinov3b":
        return load_vfm_depth_model(args.vfm, args.source_checkpoint, "cuda")
    dino_args = argparse.Namespace(
        dinov3_repo=args.dinov3_repo,
        backbone=args.backbone,
        backbone_weights=args.backbone_weights,
        source_checkpoint=args.source_checkpoint,
        drop_path_rate=args.drop_path_rate,
        backbone_out_layers="auto",
        decoder_use_batchnorm="auto",
        decoder_norm="auto",
        autocast_dtype=args.autocast_dtype,
        min_depth=0.001,
        max_depth=80.0 if args.source_dataset == "kitti" else 10.0,
    )
    return build_depther(dino_args), None


def forward_probabilities(model: nn.Module, vfm: str, images: torch.Tensor) -> torch.Tensor:
    if vfm == "dinov3b":
        return scores_to_probabilities(forward_scores(model, images), "decoder_native")
    return task_native_probabilities(model, model.forward_logits(images).float())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    check_cuda_policy()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.time()

    model, checkpoint = build_model(args)
    size_hw = input_hw(args, checkpoint)
    dataset = build_source_dataset(args, size_hw)
    subset, indices = sample_subset(dataset, args.fisher_size, args.seed)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    if args.vfm == "dinov3b":
        params, names = configure_norm_adaptation(model, args.adaptation_scope)
    else:
        params, names = configure_adaptation_model(model, "eata_fisher_fallback")
    named_params = dict(zip(names, params))
    references = {name: param.detach().float().cpu().clone() for name, param in named_params.items()}
    fisher_sums = {
        name: torch.zeros_like(param, dtype=torch.float32, device=param.device)
        for name, param in named_params.items()
    }
    missing_gradient_steps = {name: 0 for name in named_params}

    model.eval()
    losses: list[float] = []
    sample_ids: list[str] = []
    steps = 0
    samples = 0
    for steps, (images, identifiers) in enumerate(loader, start=1):
        images = images.cuda(non_blocking=True)
        probabilities = forward_probabilities(model, args.vfm, images)
        loss = task_native_pseudo_nll(probabilities)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite Fisher source loss at step {steps}")
        loss.backward()
        for name, param in named_params.items():
            if param.grad is None:
                # Some backbones expose normalization layers that are not on the
                # depth forward path (for example BEiT's classification fc_norm).
                # Their exact Fisher is zero, but they must remain in the artifact
                # so its parameter set still matches the online optimizer.
                missing_gradient_steps[name] += 1
                continue
            fisher_sums[name].add_(param.grad.detach().float().square())
        model.zero_grad(set_to_none=True)
        batch_samples = int(images.shape[0])
        samples += batch_samples
        losses.append(float(loss.detach().item()))
        sample_ids.extend(str(item) for item in identifiers)
        if steps == 1 or steps % 25 == 0 or steps == len(loader):
            print(
                f"fisher vfm={args.vfm} source={args.source_dataset} step={steps}/{len(loader)} "
                f"samples={samples}/{args.fisher_size} loss={losses[-1]:.6f}",
                flush=True,
            )

    entries = {}
    all_values = []
    zero_fisher_parameter_names = []
    for name in names:
        fisher = (fisher_sums[name] / max(1, steps)).cpu()
        if not torch.isfinite(fisher).all():
            raise RuntimeError(f"Invalid Fisher for {name}")
        if not bool((fisher > 0).any()):
            zero_fisher_parameter_names.append(name)
        entries[name] = {"fisher": fisher, "reference": references[name]}
        all_values.append(fisher.flatten())
    flat = torch.cat(all_values)
    if not bool((flat > 0).any()):
        raise RuntimeError("Fisher is zero for every adaptation parameter")
    sample_hash = hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "line_status": "source_preparation",
        "objective": FISHER_OBJECTIVE,
        "vfm": args.vfm,
        "source_dataset": args.source_dataset,
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "source_checkpoint_sha256": sha256_file(args.source_checkpoint),
        "fisher_size": samples,
        "fisher_batch_size": args.batch_size,
        "gradient_batches": steps,
        "seed": args.seed,
        "input_size_hw": list(size_hw),
        "adaptation_scope": args.adaptation_scope,
        "parameter_names": names,
        "zero_fisher_parameter_names": zero_fisher_parameter_names,
        "missing_gradient_steps": missing_gradient_steps,
        "num_parameter_tensors": len(names),
        "num_parameter_values": int(flat.numel()),
        "mean_source_pseudo_nll": float(np.mean(losses)),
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
    write_json(args.output.with_suffix(".json"), {**metadata, "artifact_path": str(args.output.resolve())})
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
