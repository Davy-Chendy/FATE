from __future__ import annotations

"""Full-parameter DINOv3 source training for 2D object detection."""

import argparse
import glob
import json
import math
import os
import random
import sys
from bisect import bisect_right
from collections import defaultdict
from datetime import timedelta
from typing import Iterable

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, RandomSampler, Sampler, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from datasets.coco_detection import COCO_CLASSES, COCODetectionDataset
from datasets.kitti_detection import (
    KITTI_CLASSES,
    KITTIDetectionDataset,
    detection_collate_fn,
    move_targets_to_device,
    parse_kitti_label_file,
)
from models.dinov3_detection import build_detection_checkpoint, build_retinanet_dinov3
from models.vfm_detection import build_retinanet_vfm
from utils.coco_detection_eval import COCOEvaluator
from utils.detection_metrics import DetectionMAP, KITTIDetectionR40


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def save_checkpoint_atomic(payload, path: str):
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def build_scheduler(optimizer, total_steps: int, warmup_steps: int, warmup_ratio: float = 1e-3):
    def lr_lambda(step: int):
        if step < warmup_steps:
            alpha = step / max(1, warmup_steps)
            return warmup_ratio + (1.0 - warmup_ratio) * alpha
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def count_parameters(params: Iterable[torch.nn.Parameter]) -> int:
    return sum(param.numel() for param in params)


def init_distributed_mode(args) -> torch.device:
    args.distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requires CUDA")
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(minutes=args.ddp_timeout_minutes),
        )
        dist.barrier()
        return torch.device("cuda", args.local_rank)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_main_process(args) -> bool:
    return int(getattr(args, "rank", 0)) == 0


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


def main_print(args, *values, **kwargs):
    if is_main_process(args):
        print(*values, **kwargs)


def should_use_tqdm(args) -> bool:
    if not is_main_process(args):
        return False
    if args.progress == "on":
        return True
    if args.progress == "off":
        return False
    return sys.stderr.isatty()


def configure_trainable_params(model: torch.nn.Module, trainable_scope: str):
    if trainable_scope == "full":
        model.requires_grad_(True)
    elif trainable_scope == "head":
        model.requires_grad_(False)
        model.backbone.proj.requires_grad_(True)
        model.head.requires_grad_(True)
    else:
        raise ValueError(f"Unknown trainable_scope: {trainable_scope}")

    backbone_params = []
    head_params = []
    backbone_names = []
    head_names = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone.body."):
            backbone_params.append(param)
            backbone_names.append(name)
        else:
            head_params.append(param)
            head_names.append(name)
    return backbone_params, head_params, backbone_names + head_names


def auto_resume_candidates(run_dir: str):
    candidates = []
    last_path = os.path.join(run_dir, "last.pth")
    if os.path.exists(last_path):
        candidates.append(last_path)
    candidates.extend(
        sorted(glob.glob(os.path.join(run_dir, "ckpt_kitti_det_seed*_epoch*.pth")), reverse=True)
    )
    seen = set()
    unique = []
    for path in candidates:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    class_names,
    max_batches: int = 0,
    compute_kitti_r40: bool = True,
    use_tqdm: bool = True,
    log_every: int = 0,
    evaluator_name: str = "internal",
    coco_gt=None,
    coco_label_to_category_id=None,
):
    model.eval()
    if evaluator_name == "coco":
        evaluator = COCOEvaluator(coco_gt, coco_label_to_category_id)
        kitti_evaluator = None
    else:
        evaluator = DetectionMAP(class_names)
        kitti_evaluator = KITTIDetectionR40(class_names) if compute_kitti_r40 else None
    iterator = tqdm(loader, desc="Eval", leave=False, disable=not use_tqdm)
    for batch_idx, (images, targets) in enumerate(iterator, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break
        images = [image.to(device, non_blocking=True) for image in images]
        outputs = model(images)
        evaluator.update(outputs, targets)
        if kitti_evaluator is not None:
            kitti_evaluator.update(outputs, targets)
        if not use_tqdm and log_every > 0 and batch_idx % log_every == 0:
            print(f"Eval step {batch_idx}/{len(loader)}", flush=True)
    metrics = evaluator.compute()
    if kitti_evaluator is not None:
        metrics.update(kitti_evaluator.compute())
    return metrics


class DistributedWeightedSampler(Sampler[int]):
    def __init__(self, weights, num_replicas: int, rank: int, seed: int = 0):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.weights) / float(self.num_replicas)))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=generator
        ).tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)


class GroupedBatchSampler(Sampler):
    """Batch samples with similar aspect ratios, following common detection recipes."""

    def __init__(self, sampler: Sampler[int], group_ids, batch_size: int, drop_last: bool = False):
        self.sampler = sampler
        self.group_ids = torch.as_tensor(group_ids, dtype=torch.int64)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def __iter__(self):
        buffers: dict[int, list[int]] = defaultdict(list)
        for idx in self.sampler:
            group_id = int(self.group_ids[int(idx)])
            buffers[group_id].append(int(idx))
            if len(buffers[group_id]) == self.batch_size:
                yield buffers[group_id]
                buffers[group_id] = []
        if not self.drop_last:
            for group_id in sorted(buffers):
                if buffers[group_id]:
                    yield buffers[group_id]

    def __len__(self):
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        return int(math.ceil(len(self.sampler) / float(self.batch_size)))


def create_aspect_ratio_groups(dataset, k: int):
    if k < 0:
        return None
    bins = [2**x for x in torch.linspace(-1, 1, steps=2 * k + 1).tolist()]
    groups = []
    for idx in range(len(dataset)):
        height, width = dataset.get_height_width(idx)
        aspect = float(width) / max(1.0, float(height))
        group = bisect_right(bins, aspect)
        groups.append(group)
    return groups


def build_balanced_weights(dataset: KITTIDetectionDataset, strength: float):
    class_counts = torch.zeros((len(dataset.classes),), dtype=torch.float64)
    sample_labels = []
    for sample_id in dataset.ids:
        _, label_path = dataset._paths_for_id(sample_id)
        _, labels = parse_kitti_label_file(label_path, dataset.classes)
        sample_labels.append(labels)
        if labels.numel() > 0:
            class_counts += torch.bincount(labels, minlength=len(dataset.classes)).double()

    total = class_counts.sum().clamp_min(1.0)
    class_weights = total / (len(dataset.classes) * class_counts.clamp_min(1.0))
    weights = []
    for labels in sample_labels:
        if labels.numel() == 0:
            weights.append(1.0)
            continue
        present = torch.unique(labels)
        weights.append(float(1.0 + strength * class_weights[present].sum().item()))
    return weights


def build_balanced_sampler(dataset: KITTIDetectionDataset, strength: float, args):
    weights = build_balanced_weights(dataset, strength)
    if getattr(args, "distributed", False):
        return DistributedWeightedSampler(
            weights, num_replicas=args.world_size, rank=args.rank, seed=args.seed
        )
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def make_loader(args, split: str, is_train: bool):
    if args.dataset == "coco":
        dataset = COCODetectionDataset(
            root=args.data_root,
            split=split,
            random_flip_prob=args.random_flip_prob if is_train else 0.0,
            photometric_prob=args.photometric_prob if is_train else 0.0,
            photometric_strength=args.photometric_strength,
            photometric_hue=args.photometric_hue,
            max_samples=args.max_train_samples if is_train else args.max_val_samples,
            filter_empty=False,
        )
    else:
        dataset = KITTIDetectionDataset(
            root=args.data_root,
            split=split,
            classes=KITTI_CLASSES,
            random_flip_prob=args.random_flip_prob if is_train else 0.0,
            photometric_prob=args.photometric_prob if is_train else 0.0,
            photometric_strength=args.photometric_strength,
            photometric_hue=args.photometric_hue,
            max_samples=args.max_train_samples if is_train else args.max_val_samples,
        )
    batch_size = args.batch_size if is_train else args.eval_batch_size
    if is_train:
        if args.balanced_sampling and args.dataset != "kitti":
            raise ValueError("balanced_sampling is only implemented for KITTI; disable it for COCO")
        if args.balanced_sampling:
            sampler = build_balanced_sampler(dataset, args.balanced_sampling_strength, args)
        elif getattr(args, "distributed", False):
            sampler = DistributedSampler(dataset, shuffle=True)
        else:
            sampler = RandomSampler(dataset)
        group_ids = create_aspect_ratio_groups(dataset, args.aspect_ratio_group_factor)
        if group_ids is not None and batch_size > 1:
            batch_sampler = GroupedBatchSampler(sampler, group_ids, batch_size=batch_size, drop_last=False)
            loader = DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                num_workers=args.workers,
                pin_memory=torch.cuda.is_available(),
                collate_fn=detection_collate_fn,
            )
            return dataset, loader, sampler
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            collate_fn=detection_collate_fn,
        )
        return dataset, loader, sampler

    # Evaluation is performed only on the main process. Keep the validation
    # loader non-distributed so metrics cover the full validation set instead
    # of just rank0 shard.
    sampler = None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=detection_collate_fn,
    )
    return dataset, loader, sampler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Full fine-tuning for DINOv3 RetinaNet on KITTI or COCO detection."
    )
    parser.add_argument("--dataset", default="kitti", choices=["kitti", "coco"])
    parser.add_argument("--data-root", default="data/KITTI")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--dinov3-repo", default="external/dinov3")
    parser.add_argument("--model-name", default="dinov3_vitb16")
    parser.add_argument("--weights", default="checkpoints/pretrained/dinov3_vitb16_pretrain.pth")
    parser.add_argument(
        "--vfm-id", default="", choices=["", "dinov2_vitb14", "beit_base_patch16", "ibot_vitb16"]
    )
    parser.add_argument("--output-dir", default="checkpoints/runs/full_dinov3_detection")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=0,
        help="stop cleanly after this epoch while keeping the scheduler configured for --epochs; 0 disables",
    )
    parser.add_argument("--max-iters", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--out-layer", default="last")
    parser.add_argument("--out-channels", type=int, default=256)
    parser.add_argument("--norm-groups", type=int, default=32)
    parser.add_argument("--feature-pyramid", action="store_true")
    parser.add_argument("--pyramid-style", default="retinanet", choices=["retinanet", "simple_p2p6"])
    parser.add_argument("--min-size", nargs="+", type=int, default=[384])
    parser.add_argument("--max-size", type=int, default=1280)
    parser.add_argument("--size-divisible", type=int, default=32)
    parser.add_argument("--fixed-size", nargs=2, type=int, default=None)
    parser.add_argument("--anchor-sizes", nargs="+", type=int, default=[32, 64, 128, 256, 512])
    parser.add_argument("--anchor-ratios", nargs="+", type=float, default=[0.5, 1.0, 2.0, 3.0])
    parser.add_argument("--anchor-scales-per-octave", type=int, default=1)
    parser.add_argument(
        "--bbox-loss-type", default="l1", choices=["l1", "smooth_l1", "giou", "diou", "ciou"]
    )
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--nms-thresh", type=float, default=0.5)
    parser.add_argument("--detections-per-img", type=int, default=100)
    parser.add_argument("--fg-iou-thresh", type=float, default=0.5)
    parser.add_argument("--bg-iou-thresh", type=float, default=0.4)
    parser.add_argument("--topk-candidates", type=int, default=1000)
    parser.add_argument("--trainable-scope", default="full", choices=["full", "head"])
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-iters", type=int, default=500)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--random-flip-prob", type=float, default=0.5)
    parser.add_argument("--photometric-prob", type=float, default=0.0)
    parser.add_argument("--photometric-strength", type=float, default=0.2)
    parser.add_argument("--photometric-hue", type=float, default=0.04)
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument("--balanced-sampling-strength", type=float, default=1.0)
    parser.add_argument("--aspect-ratio-group-factor", type=int, default=-1)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--eval-every-epoch", type=int, default=1)
    parser.add_argument("--save-every-epoch", type=int, default=1)
    parser.add_argument("--save-numbered-every-epoch", type=int, default=5)
    parser.add_argument("--best-metric", default="KITTI2D_R40_moderate")
    parser.add_argument("--disable-kitti-r40-eval", action="store_true")
    parser.add_argument("--progress", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-log-every", type=int, default=0)
    parser.add_argument(
        "--init-model-from",
        default="",
        help="load model weights from a checkpoint before training, without restoring optimizer/scheduler state",
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--ddp-timeout-minutes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dataset == "coco":
        if args.train_split == "train":
            args.train_split = "train2017"
        if args.val_split == "val":
            args.val_split = "val2017"
        args.classes = list(COCO_CLASSES)
        if args.num_classes <= 0:
            args.num_classes = len(COCO_CLASSES)
        if args.best_metric == "KITTI2D_R40_moderate":
            args.best_metric = "COCO_bbox_AP"
        args.disable_kitti_r40_eval = True
    else:
        args.classes = list(KITTI_CLASSES)
        if args.num_classes <= 0:
            args.num_classes = len(KITTI_CLASSES)
    set_seed(args.seed)

    device = init_distributed_mode(args)
    model_label = args.vfm_id or args.model_name
    run_name = args.run_name or (
        f"{args.dataset}_retinanet_{model_label}_dp{args.drop_path_rate:g}_"
        f"bs{args.batch_size}_ep{args.epochs}_s{args.seed}"
    ).replace(".", "p")
    run_dir = os.path.join(args.output_dir, run_name)
    if is_main_process(args):
        os.makedirs(run_dir, exist_ok=True)
        write_json(os.path.join(run_dir, "args.json"), vars(args))

    train_dataset, train_loader, train_sampler = make_loader(args, args.train_split, is_train=True)
    val_dataset, val_loader, _ = make_loader(args, args.val_split, is_train=False)
    main_print(
        args,
        f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)} | "
        f"distributed={args.distributed} world_size={args.world_size}",
    )

    if args.vfm_id:
        model = build_retinanet_vfm(
            vfm_id=args.vfm_id,
            num_classes=args.num_classes,
            drop_path_rate=args.drop_path_rate,
            out_layer=args.out_layer,
            out_channels=args.out_channels,
            norm_groups=args.norm_groups,
            feature_pyramid=args.feature_pyramid,
            pyramid_style=args.pyramid_style,
            min_size=args.min_size,
            max_size=args.max_size,
            size_divisible=args.size_divisible,
            fixed_size=tuple(args.fixed_size) if args.fixed_size is not None else None,
            anchor_sizes=args.anchor_sizes,
            anchor_ratios=args.anchor_ratios,
            anchor_scales_per_octave=args.anchor_scales_per_octave,
            bbox_loss_type=args.bbox_loss_type,
            score_thresh=args.score_thresh,
            nms_thresh=args.nms_thresh,
            detections_per_img=args.detections_per_img,
            fg_iou_thresh=args.fg_iou_thresh,
            bg_iou_thresh=args.bg_iou_thresh,
            topk_candidates=args.topk_candidates,
        ).to(device)
    else:
        model = build_retinanet_dinov3(
            dinov3_repo=args.dinov3_repo,
            model_name=args.model_name,
            weights=args.weights,
            num_classes=args.num_classes,
            drop_path_rate=args.drop_path_rate,
            out_layer=args.out_layer,
            out_channels=args.out_channels,
            norm_groups=args.norm_groups,
            feature_pyramid=args.feature_pyramid,
            pyramid_style=args.pyramid_style,
            min_size=args.min_size,
            max_size=args.max_size,
            anchor_sizes=args.anchor_sizes,
            anchor_ratios=args.anchor_ratios,
            anchor_scales_per_octave=args.anchor_scales_per_octave,
            bbox_loss_type=args.bbox_loss_type,
            score_thresh=args.score_thresh,
            nms_thresh=args.nms_thresh,
            detections_per_img=args.detections_per_img,
            fg_iou_thresh=args.fg_iou_thresh,
            bg_iou_thresh=args.bg_iou_thresh,
            topk_candidates=args.topk_candidates,
        ).to(device)

    backbone_params, head_params, trainable_names = configure_trainable_params(model, args.trainable_scope)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": args.head_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    if args.max_train_batches > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_train_batches)
    total_steps = args.max_iters if args.max_iters > 0 else max(1, steps_per_epoch * args.epochs)
    scheduler = build_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=min(args.warmup_iters, total_steps // 2)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    main_print(
        args,
        f"Trainable params: {count_parameters([p for group in param_groups for p in group['params']]):,}",
    )
    main_print(
        args,
        f"Backbone params: {count_parameters(backbone_params):,} | Head/proj params: {count_parameters(head_params):,}",
    )

    best_score = -1.0
    global_step = 0
    start_epoch = 1
    if args.init_model_from and args.resume:
        raise ValueError("--init-model-from and --resume are mutually exclusive")
    if args.init_model_from:
        checkpoint = torch.load(args.init_model_from, map_location="cpu")
        state_dict = checkpoint.get("model", checkpoint.get("state_dict"))
        if state_dict is None:
            raise KeyError(f"Checkpoint {args.init_model_from} has neither 'model' nor 'state_dict'")
        model.load_state_dict(state_dict, strict=True)
        best_score = float(checkpoint.get("best_score", checkpoint.get("best_map50", best_score)))
        main_print(
            args,
            f"Initialized model weights from {args.init_model_from}; baseline best_{args.best_metric}={best_score:.3f}",
        )
    resume_paths = [args.resume] if args.resume else []
    if args.auto_resume and not resume_paths:
        resume_paths = auto_resume_candidates(run_dir)
    for resume_path in resume_paths:
        if not resume_path:
            continue
        try:
            checkpoint = torch.load(resume_path, map_location="cpu")
        except Exception as exc:
            if args.resume:
                raise
            main_print(args, f"WARNING: failed to load resume checkpoint {resume_path}: {exc}")
            continue
        model.load_state_dict(checkpoint["model"], strict=True)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        else:
            main_print(args, f"WARNING: resume checkpoint has no optimizer state: {resume_path}")
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        else:
            main_print(args, f"WARNING: resume checkpoint has no scheduler state: {resume_path}")
        if "scaler" in checkpoint and checkpoint["scaler"] is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_score = float(checkpoint.get("best_score", checkpoint.get("best_map50", best_score)))
        main_print(
            args,
            f"Resumed from {resume_path}: epoch={checkpoint.get('epoch', 0)} "
            f"global_step={global_step} best_{args.best_metric}={best_score:.3f}",
        )
        break

    if args.distributed:
        # Detection losses can skip some head parameters on batches with no matched
        # positives for a level/class, so DDP must tolerate unused parameters.
        model = DDP(model, device_ids=[args.local_rank], find_unused_parameters=True)

    for epoch in range(start_epoch, args.epochs + 1):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        use_progress = should_use_tqdm(args)
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", disable=not use_progress)
        for batch_idx, (images, targets) in enumerate(progress, start=1):
            if args.max_train_batches > 0 and batch_idx > args.max_train_batches:
                break
            if args.max_iters > 0 and global_step >= args.max_iters:
                break
            images = [image.to(device, non_blocking=True) for image in images]
            targets = move_targets_to_device(targets, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                loss_dict = model(images, targets)
                loss = sum(loss_value for loss_value in loss_dict.values())
            scaler.scale(loss).backward()
            if args.clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for group in param_groups for p in group["params"]], args.clip_grad_norm
                )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            running_loss += float(loss.detach().item())
            cls_loss = float(loss_dict.get("classification", torch.tensor(0.0)).detach().item())
            bbox_loss = float(loss_dict.get("bbox_regression", torch.tensor(0.0)).detach().item())
            avg_loss = running_loss / batch_idx
            current_lr = optimizer.param_groups[0]["lr"]
            if use_progress:
                progress.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    cls=f"{cls_loss:.4f}",
                    bbox=f"{bbox_loss:.4f}",
                    lr=f"{current_lr:.2e}",
                )
            elif (
                is_main_process(args)
                and args.log_every > 0
                and (batch_idx % args.log_every == 0 or batch_idx == steps_per_epoch)
            ):
                print(
                    f"Epoch {epoch}/{args.epochs} step {batch_idx}/{steps_per_epoch} "
                    f"loss={avg_loss:.4f} cls={cls_loss:.4f} bbox={bbox_loss:.4f} lr={current_lr:.2e}",
                    flush=True,
                )

        metrics = {}
        should_eval = args.eval_every_epoch > 0 and epoch % args.eval_every_epoch == 0
        if should_eval and is_main_process(args):
            metrics = evaluate(
                unwrap_model(model),
                val_loader,
                device,
                KITTI_CLASSES,
                max_batches=args.max_val_batches,
                compute_kitti_r40=not args.disable_kitti_r40_eval,
                use_tqdm=should_use_tqdm(args),
                log_every=args.eval_log_every,
                evaluator_name="coco" if args.dataset == "coco" else "internal",
                coco_gt=getattr(val_dataset, "coco", None),
                coco_label_to_category_id=getattr(val_dataset, "label_to_category_id", None),
            )
            message = f"Epoch {epoch} val mAP50={metrics.get('mAP50', float('nan')):.3f} mAP75={metrics.get('mAP75', float('nan')):.3f}"
            if "COCO_bbox_AP" in metrics:
                message += f" COCO_AP={metrics['COCO_bbox_AP']:.3f} APs/m/l={metrics['COCO_bbox_APs']:.3f}/{metrics['COCO_bbox_APm']:.3f}/{metrics['COCO_bbox_APl']:.3f}"
            if "KITTI2D_R40_moderate" in metrics:
                message += (
                    f" KITTI2D_R40 easy/mod/hard="
                    f"{metrics['KITTI2D_R40_easy']:.3f}/"
                    f"{metrics['KITTI2D_R40_moderate']:.3f}/"
                    f"{metrics['KITTI2D_R40_hard']:.3f}"
                )
            print(message, flush=True)
            if "KITTI2D_R40" in metrics:
                per_class = metrics["KITTI2D_R40"]["per_class"]
                class_summary = " | ".join(
                    f"{name}:E/M/H={vals['easy']:.2f}/{vals['moderate']:.2f}/{vals['hard']:.2f}"
                    for name, vals in per_class.items()
                )
                print(f"Epoch {epoch} KITTI2D_R40 per-class {class_summary}", flush=True)
            write_json(os.path.join(run_dir, f"metrics_epoch{epoch:03d}.json"), metrics)
            score = metrics.get(args.best_metric, metrics.get("mAP50", -1.0))
            if score > best_score:
                best_score = score
                checkpoint = build_detection_checkpoint(
                    unwrap_model(model),
                    args,
                    metrics,
                    epoch,
                    global_step,
                    best_score,
                    optimizer,
                    scheduler,
                    scaler,
                )
                best_path = os.path.join(run_dir, f"best_{args.dataset}_det_seed{args.seed}.pth")
                save_checkpoint_atomic(checkpoint, best_path)
                print(
                    f"Saved best checkpoint: {best_path} ({args.best_metric}={best_score:.3f})", flush=True
                )
        if args.distributed:
            dist.barrier()

        if args.save_every_epoch > 0 and epoch % args.save_every_epoch == 0 and is_main_process(args):
            checkpoint = build_detection_checkpoint(
                unwrap_model(model),
                args,
                metrics,
                epoch,
                global_step,
                best_score,
                optimizer,
                scheduler,
                scaler,
            )
            if args.save_numbered_every_epoch > 0 and (
                epoch % args.save_numbered_every_epoch == 0 or epoch == args.epochs
            ):
                numbered_path = os.path.join(
                    run_dir, f"ckpt_{args.dataset}_det_seed{args.seed}_epoch{epoch:03d}.pth"
                )
                save_checkpoint_atomic(checkpoint, numbered_path)
            save_checkpoint_atomic(checkpoint, os.path.join(run_dir, "last.pth"))
        if args.distributed:
            dist.barrier()

        if args.max_iters > 0 and global_step >= args.max_iters:
            break
        if args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch:
            main_print(
                args,
                f"Stopped at requested epoch {epoch}; resume with the same --epochs setting to continue.",
            )
            break

    main_print(args, f"Training complete. best {args.best_metric}={best_score:.3f} | run_dir={run_dir}")
    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
