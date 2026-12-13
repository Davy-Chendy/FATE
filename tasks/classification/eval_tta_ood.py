"""Evaluate ImageNet-trained DINOv3 TTA on natural ImageNet distribution shifts."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.imagenet_c_dataset import prepare_test_data
from datasets.imagenet_ood_dataset import IMAGENET_TRANSFORM, MappedImageFolder, imagenet_class_to_idx
from models.dinov3_classifier import DinoV3Classifier
from models.vfm_classifier import SUPPORTED_VFMS, VFMImageNetClassifier
from tasks.classification.eval_tta import validate
from tta_library import consistency, eata, sar, spa, tent
from tta_library.sam import SAM

DATASETS = {
    "imagenet-r": Path("data/imagenet-r"),
    "imagenet-sketch": Path("data/imagenet-sketch"),
    "imagenet-a": Path("data/imagenet-a"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--imagenet-root", type=Path, default=Path("data/ImageNet"))
    parser.add_argument("--full-ckpt", type=Path, default=None)
    parser.add_argument("--source-ckpt", type=Path, default=None)
    parser.add_argument("--model", default="dinov3")
    parser.add_argument("--resize-interpolation", choices=("bilinear", "bicubic"), default="bicubic")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--method", choices=("no_adapt", "tent", "eata", "sar", "spa", "consistency"), required=True
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--drop-path-rate", type=float, default=-1.0)
    parser.add_argument("--fisher-size", type=int, default=2000)
    parser.add_argument("--fisher-alpha", type=float, default=2000.0)
    parser.add_argument("--e-margin", type=float, default=0.4 * math.log(1000))
    parser.add_argument("--d-margin", type=float, default=0.05)
    parser.add_argument("--sar-margin-e0", type=float, default=0.4 * math.log(1000))
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--print-freq", type=int, default=200)
    parser.add_argument("--spa-norm-lr", type=float, default=0.01)
    parser.add_argument("--spa-projector-lr", type=float, default=0.05)
    parser.add_argument("--spa-noise-lr", type=float, default=1.0)
    parser.add_argument("--spa-momentum", type=float, default=0.9)
    parser.add_argument("--spa-alpha", type=float, default=0.2)
    parser.add_argument("--spa-mask-ratio", type=float, default=0.2)
    parser.add_argument("--spa-gamma", type=float, default=0.4)
    return parser.parse_args()


def method_lr(args: argparse.Namespace) -> float:
    if args.lr > 0:
        return args.lr
    if args.method == "consistency":
        return 1e-2
    if args.method == "spa":
        return args.spa_norm_lr
    return 1e-3


def build_model(args: argparse.Namespace):
    if args.drop_path_rate >= 0:
        drop_path_rate = args.drop_path_rate
    else:
        drop_path_rate = 0.1 if args.method == "consistency" else 0.0
    if args.model == "dinov3":
        if args.full_ckpt is None:
            raise ValueError("--full-ckpt is required for model=dinov3")
        model = DinoV3Classifier(
            drop_path_rate=drop_path_rate,
            full_ckpt=str(args.full_ckpt),
        ).cuda()
    elif args.model in SUPPORTED_VFMS:
        model = VFMImageNetClassifier(
            args.model,
            drop_path_rate=drop_path_rate,
            source_ckpt=args.source_ckpt,
        ).cuda()
    else:
        raise ValueError(f"Unsupported classification model: {args.model}")
    lr = method_lr(args)
    if args.method == "no_adapt":
        return model, lr, drop_path_rate, 0
    if args.method == "tent":
        model = tent.configure_model(model)
        params, names = tent.collect_params(model)
        return (
            tent.Tent(model, torch.optim.SGD(params, lr=lr, momentum=0.9)),
            lr,
            drop_path_rate,
            len(names),
        )
    if args.method == "sar":
        model = sar.configure_model(model)
        params, names = sar.collect_params(model)
        optimizer = SAM(params, torch.optim.SGD, lr=lr, momentum=0.9)
        return sar.SAR(model, optimizer, margin_e0=args.sar_margin_e0), lr, drop_path_rate, len(names)
    if args.method == "spa":
        patch_size = getattr(model.backbone, "patch_size", None)
        if patch_size is None:
            patch_size = getattr(getattr(model.backbone, "patch_embed", None), "patch_size", 16)
        wrapped = spa.ClassificationSPA(
            model,
            image_size=(224, 224),
            patch_size=patch_size,
            alpha=args.spa_alpha,
            mask_ratio=args.spa_mask_ratio,
            gamma=args.spa_gamma,
            norm_lr=args.spa_norm_lr,
            projector_lr=args.spa_projector_lr,
            noise_lr=args.spa_noise_lr,
            momentum=args.spa_momentum,
        )
        return wrapped, lr, drop_path_rate, len(wrapped.param_names)
    if args.method == "consistency":
        model = consistency.configure_model(model)
        params, names = consistency.collect_params(model)
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        wrapped = consistency.ConsistencyTTA(model, optimizer)
        return wrapped, lr, drop_path_rate, len(names)
    if args.method == "eata":
        model = eata.configure_model(model)
        params, names = eata.collect_params(model)
        fishers = compute_fishers(model, params, args)
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        wrapped = eata.EATA(
            model,
            optimizer,
            fishers,
            args.fisher_alpha,
            e_margin=args.e_margin,
            d_margin=args.d_margin,
        )
        return wrapped, lr, drop_path_rate, len(names)
    raise ValueError(args.method)


def compute_fishers(model, params, args: argparse.Namespace):
    fisher_args = argparse.Namespace(
        corruption="original",
        data=str(args.imagenet_root),
        data_corruption="",
        level=5,
        test_batch_size=args.batch_size,
        workers=args.workers,
        if_shuffle=True,
        model=args.model,
    )
    dataset, loader = prepare_test_data(fisher_args)
    dataset.set_dataset_size(args.fisher_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    optimizer = torch.optim.SGD(params, lr=1e-3)
    loss_fn = nn.CrossEntropyLoss().cuda()
    fishers = {}
    for step, (images, _) in enumerate(loader, start=1):
        images = images.cuda(non_blocking=True)
        outputs = model(images)
        pseudo = outputs.detach().argmax(dim=1)
        loss_fn(outputs, pseudo).backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            square = parameter.grad.detach().clone().square()
            previous = fishers.get(name)
            total = square if previous is None else previous[0] + square
            fishers[name] = [total, parameter.detach().clone()]
        optimizer.zero_grad()
    for name, (fisher, reference) in fishers.items():
        fishers[name] = [fisher / max(1, step), reference]
    return fishers


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = args.dataset_root or DATASETS[args.dataset]
    dataset = MappedImageFolder(
        root,
        imagenet_class_to_idx(args.imagenet_root),
        vfm_id=args.model,
        transform=IMAGENET_TRANSFORM if args.resize_interpolation == "bilinear" else None,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    model, lr, drop_path_rate, num_param_tensors = build_model(args)
    eval_args = argparse.Namespace(
        max_batches=args.max_batches,
        print_freq=args.print_freq,
        skip_ece=False,
        analysis_trace_path=None,
        analysis_trace_every=50,
        analysis_trace_max_records=0,
    )
    start = time.time()
    top1, top5, ece, _domain_metrics = validate(model, loader, eval_args)
    result = {
        "dataset": args.dataset,
        "resize_interpolation": args.resize_interpolation,
        "dataset_root": str(root),
        "num_samples": min(len(dataset), args.batch_size * args.max_batches)
        if args.max_batches
        else len(dataset),
        "num_classes": len(dataset.classes),
        "method": args.method,
        "top1": float(top1),
        "top5": float(top5),
        "ece": float(ece),
        "lr": lr,
        "drop_path_rate": drop_path_rate,
        "num_adapt_param_tensors": num_param_tensors,
        "seconds": time.time() - start,
        "source_checkpoint": str(args.full_ckpt) if args.full_ckpt else None,
        "neutral_source_checkpoint": str(args.source_ckpt) if args.source_ckpt else None,
        "model": args.model,
        "spa_protocol": {
            "paper_section": "image_classification",
            "alpha": args.spa_alpha,
            "mask_ratio": args.spa_mask_ratio,
            "gamma": args.spa_gamma,
            "norm_lr": args.spa_norm_lr,
            "projector_lr": args.spa_projector_lr,
            "noise_lr": args.spa_noise_lr,
            "momentum": args.spa_momentum,
            "prediction_timing": "pre_update",
            "empty_selection": "no_op",
        }
        if args.method == "spa"
        else None,
        "spa_stats": model.stats if args.method == "spa" else None,
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
