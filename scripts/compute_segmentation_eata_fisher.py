#!/usr/bin/env python3
"""Build an exact-source, pixel-pseudo-CE Fisher for segmentation EATA."""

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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks.segmentation.eata_fisher import FISHER_OBJECTIVE, SCHEMA_VERSION, sha256_file
from tasks.segmentation.eval_tta import collect_eata_params, load_model
from tasks.segmentation.train_source import SegmentationPairDataset

LINE_STATUS = "source_preparation"


class DeterministicCityscapesCrops(Dataset):
    """Apply the source crop transform with a stable RNG seed per selected image."""

    def __init__(self, dataset: SegmentationPairDataset, indices: list[int], seed: int):
        self.dataset = dataset
        self.indices = indices
        self.seed = seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, str]:
        source_index = self.indices[item]
        crop_seed = self.seed * 1_000_003 + source_index
        rng_state = random.getstate()
        try:
            random.seed(crop_seed)
            image, _mask = self.dataset[source_index]
        finally:
            random.setstate(rng_state)
        image_path = str(Path(self.dataset.samples[source_index][0]).resolve())
        identifier = f"index={source_index}\tseed={crop_seed}\timage={image_path}"
        return image, identifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cityscapes-root", type=Path, default=Path("data/segment-tta/cityscapes"))
    parser.add_argument("--input-size", type=int, required=True)
    parser.add_argument("--fisher-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=321)
    return parser.parse_args()


def model_args(checkpoint: Path, input_size: int) -> argparse.Namespace:
    return argparse.Namespace(
        checkpoint=str(checkpoint),
        drop_path_rate=0.0,
        num_classes=None,
        backbone_out_layers=None,
        head_dropout=-1.0,
        head_type=None,
        head_hidden_channels=None,
        head_norm_groups=None,
        model_name=None,
        weights=None,
        dinov3_repo=None,
        eval_size=[input_size, input_size],
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.batch_size != 1:
        raise ValueError("Segmentation Fisher is protocol-locked to batch size one")
    if args.workers != 0:
        raise ValueError("Deterministic source-crop Fisher requires --workers 0")
    if args.fisher_size <= 0 or args.input_size <= 0:
        raise ValueError("Fisher size and input size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    args.cityscapes_root = args.cityscapes_root.resolve()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.time()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, resolved_model = load_model(model_args(args.checkpoint, args.input_size), checkpoint)
    model = model.cuda().eval()
    params, names = collect_eata_params(model)
    named_params = dict(zip(names, params))
    references = {name: param.detach().float().cpu().clone() for name, param in named_params.items()}
    fisher_sums = {
        name: torch.zeros_like(param, dtype=torch.float32, device=param.device)
        for name, param in named_params.items()
    }
    missing_gradient_steps = {name: 0 for name in names}

    size = (args.input_size, args.input_size)
    source_dataset = SegmentationPairDataset(
        dataset="cityscapes",
        root=str(args.cityscapes_root),
        split="train",
        crop_size=size,
        resize_size=size,
        is_train=True,
        scale_range=(1.0, 1.0),
        random_flip_prob=0.0,
        color_jitter=0.0,
        ignore_index=255,
        cat_max_ratio=1.0,
    )
    if args.fisher_size > len(source_dataset):
        raise ValueError(
            f"Fisher size {args.fisher_size} exceeds Cityscapes train size {len(source_dataset)}"
        )
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(source_dataset), generator=generator)[: args.fisher_size].tolist()
    fisher_dataset = DeterministicCityscapesCrops(source_dataset, indices, args.seed)
    loader = DataLoader(
        fisher_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    losses: list[float] = []
    sample_ids: list[str] = []
    for step, (images, identifiers) in enumerate(loader, start=1):
        images = images.cuda(non_blocking=True)
        logits = model(images)
        pseudo_labels = logits.detach().argmax(dim=1)
        loss = F.cross_entropy(logits, pseudo_labels, reduction="mean")
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite source pseudo CE at Fisher step {step}")
        loss.backward()
        for name, param in named_params.items():
            if param.grad is None:
                missing_gradient_steps[name] += 1
                continue
            fisher_sums[name].add_(param.grad.detach().float().square())
        model.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().item()))
        sample_ids.extend(str(identifier) for identifier in identifiers)
        if step == 1 or step % 100 == 0 or step == len(loader):
            print(
                f"segmentation fisher step={step}/{len(loader)} loss={losses[-1]:.6f}",
                flush=True,
            )

    if len(sample_ids) != args.fisher_size:
        raise RuntimeError(f"Processed {len(sample_ids)} Fisher samples, expected {args.fisher_size}")
    entries = {}
    all_values = []
    zero_fisher_parameter_names = []
    for name in names:
        fisher = (fisher_sums[name] / args.fisher_size).cpu()
        if not torch.isfinite(fisher).all():
            raise RuntimeError(f"Invalid Fisher for {name}")
        if not bool((fisher > 0).any()):
            zero_fisher_parameter_names.append(name)
        entries[name] = {"fisher": fisher, "reference": references[name]}
        all_values.append(fisher.flatten())
    flat = torch.cat(all_values)
    if not bool((flat > 0).any()):
        raise RuntimeError("Segmentation Fisher is zero for every adaptation parameter")

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "line_status": LINE_STATUS,
        "objective": FISHER_OBJECTIVE,
        "source_dataset": "Cityscapes/train",
        "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": sha256_file(args.checkpoint),
        "fisher_size": len(sample_ids),
        "fisher_batch_size": 1,
        "fisher_denominator_samples": len(sample_ids),
        "seed": args.seed,
        "input_size_hw": [args.input_size, args.input_size],
        "source_transform": "scale1_no_flip_no_jitter_seeded_random_crop",
        "adaptation_scope": "normalization_affine",
        "parameter_names": names,
        "zero_fisher_parameter_names": zero_fisher_parameter_names,
        "missing_gradient_steps": missing_gradient_steps,
        "num_parameter_tensors": len(names),
        "num_parameter_values": int(flat.numel()),
        "mean_source_pseudo_ce": float(np.mean(losses)),
        "fisher_min": float(flat.min().item()),
        "fisher_max": float(flat.max().item()),
        "fisher_mean": float(flat.mean().item()),
        "fisher_positive_fraction": float((flat > 0).float().mean().item()),
        "sample_identifier_sha256": hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest(),
        "sample_indices": indices,
        "resolved_model": resolved_model,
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
                if key not in {"parameter_names", "sample_indices", "resolved_model"}
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
