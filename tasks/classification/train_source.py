"""Full-parameter DINOv3 source training for ImageNet classification."""

import argparse
import copy
import glob
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from tqdm import tqdm


class LinearClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 1000):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_classes)
        self.linear.weight.data.normal_(0.0, 0.01)
        self.linear.bias.data.zero_()

    def forward(self, x):
        return self.linear(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_train_transform(target_size: int, crop_scale_min: float):
    return T.Compose(
        [
            T.RandomResizedCrop(
                target_size,
                scale=(crop_scale_min, 1.0),
                ratio=(0.75, 1.333),
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def make_eval_transform(target_size: int):
    return T.Compose(
        [
            T.Resize(target_size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(target_size),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def extract_cls_token(backbone: nn.Module, images: torch.Tensor, use_drop_path: bool) -> torch.Tensor:
    if use_drop_path:
        backbone.train()
    else:
        backbone.eval()
    feats = backbone(images)
    if isinstance(feats, dict):
        feats = feats["x_norm_clstoken"]
    return feats


@torch.no_grad()
def evaluate(head: nn.Module, backbone: nn.Module, loader: DataLoader, device: str) -> float:
    head.eval()
    backbone.eval()
    correct, total = 0, 0
    for images, targets in tqdm(loader, desc="Eval", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        cls = extract_cls_token(backbone, images, use_drop_path=False)
        outputs = head(cls)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return correct / total * 100.0


def build_scheduler(optimizer, total_steps: int, warmup_fraction: float):
    warmup_steps = int(total_steps * warmup_fraction)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def kl_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    student = student_logits / temperature
    teacher = teacher_logits / temperature
    return F.kl_div(
        student.log_softmax(dim=1),
        teacher.softmax(dim=1).detach(),
        reduction="batchmean",
    ) * (temperature**2)


NORM_TYPES = (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)


def unwrap_model(module: nn.Module) -> nn.Module:
    return module.module if isinstance(module, nn.DataParallel) else module


def count_parameters(params) -> int:
    return sum(p.numel() for p in params)


def collect_backbone_trainable_params(backbone: nn.Module, trainable_scope: str):
    if trainable_scope == "full":
        backbone.requires_grad_(True)
        named_params = list(backbone.named_parameters())
        return [p for _, p in named_params], [name for name, _ in named_params]

    if trainable_scope == "head_only":
        backbone.requires_grad_(False)
        return [], []

    if trainable_scope != "head_norm":
        raise ValueError(f"Unknown trainable_scope: {trainable_scope}")

    backbone.requires_grad_(False)
    params = []
    names = []
    for module_name, module in backbone.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in ("weight", "bias"):
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)

    if not params:
        raise RuntimeError("No normalization parameters found for trainable_scope=head_norm")
    return params, names


def build_checkpoint(
    epoch: int,
    backbone: nn.Module,
    head: nn.Module,
    args,
    acc: float,
    best_acc: float,
    trainable_param_names,
    optimizer=None,
    scheduler=None,
):
    checkpoint = {
        "epoch": epoch,
        "backbone": unwrap_model(backbone).state_dict(),
        "linear_head": unwrap_model(head).state_dict(),
        "acc": acc,
        "best_acc": best_acc,
        "trainable_scope": args.trainable_scope,
        "trainable_param_names": trainable_param_names,
        "args": vars(args),
    }
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    return checkpoint


def _empty_grad_stats():
    return {"dot": 0.0, "ce_norm_sq": 0.0, "kl_norm_sq": 0.0, "numel": 0}


def _accumulate_grad_stats(stats, ce_grad, kl_grad):
    ce_flat = ce_grad.detach().float().reshape(-1)
    kl_flat = kl_grad.detach().float().reshape(-1)
    stats["dot"] += torch.dot(ce_flat, kl_flat).item()
    stats["ce_norm_sq"] += torch.dot(ce_flat, ce_flat).item()
    stats["kl_norm_sq"] += torch.dot(kl_flat, kl_flat).item()
    stats["numel"] += ce_flat.numel()


def _finalize_grad_stats(stats):
    ce_norm = math.sqrt(stats["ce_norm_sq"])
    kl_norm = math.sqrt(stats["kl_norm_sq"])
    denom = ce_norm * kl_norm
    cosine = stats["dot"] / denom if denom > 0 else None
    return {
        "dot": stats["dot"],
        "ce_grad_norm": ce_norm,
        "kl_grad_norm": kl_norm,
        "cosine": cosine,
        "numel": stats["numel"],
    }


def grad_similarity_stats(ce_grads, kl_grads, param_names):
    buckets = {
        "total": _empty_grad_stats(),
        "backbone": _empty_grad_stats(),
        "head": _empty_grad_stats(),
    }
    for name, ce_grad, kl_grad in zip(param_names, ce_grads, kl_grads):
        if ce_grad is None or kl_grad is None:
            continue
        bucket_name = "head" if name.startswith("linear_head.") else "backbone"
        _accumulate_grad_stats(buckets["total"], ce_grad, kl_grad)
        _accumulate_grad_stats(buckets[bucket_name], ce_grad, kl_grad)
    return {name: _finalize_grad_stats(stats) for name, stats in buckets.items()}


def compute_grad_similarity_record(
    backbone,
    head,
    images,
    targets,
    drop_logits,
    ce_loss,
    trainable_params,
    trainable_param_names,
    epoch,
    step_in_epoch,
    global_step,
    optimizer,
    temperature: float,
):
    with torch.no_grad():
        clean_cls = extract_cls_token(backbone, images, use_drop_path=False)
        clean_logits = head(clean_cls)
    backbone.train()
    head.train()

    loss_kl = kl_loss(drop_logits, clean_logits, temperature)
    ce_grads = torch.autograd.grad(
        ce_loss,
        trainable_params,
        retain_graph=True,
        allow_unused=True,
    )
    kl_grads = torch.autograd.grad(
        loss_kl,
        trainable_params,
        retain_graph=True,
        allow_unused=True,
    )
    stats = grad_similarity_stats(ce_grads, kl_grads, trainable_param_names)
    return {
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "batch_size": images.size(0),
        "ce_loss": ce_loss.detach().item(),
        "kl_loss": loss_kl.detach().item(),
        "lr_backbone": optimizer.param_groups[0]["lr"],
        "lr_head": optimizer.param_groups[1]["lr"],
        "total": stats["total"],
        "backbone": stats["backbone"],
        "head": stats["head"],
    }


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Full fine-tuning for DINOv3 + linear head.")
    parser.add_argument("--data-root", default="data/ImageNet")
    parser.add_argument("--dinov3-repo", default="external/dinov3")
    parser.add_argument("--model-name", default="dinov3_vitb16")
    parser.add_argument("--weights", default="checkpoints/pretrained/dinov3_vitb16_pretrain.pth")
    parser.add_argument("--output-dir", default="checkpoints/runs/full_dinov3_linear")
    parser.add_argument("--target-size", type=int, default=224)
    parser.add_argument("--crop-scale-min", type=float, default=0.08)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument(
        "--trainable-scope",
        default="full",
        choices=["full", "head_norm", "head_only"],
        help="full trains the whole backbone + head; head_norm trains backbone norm layers + head; head_only trains only the linear head",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--keep-last", type=int, default=5)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--data-parallel",
        action="store_true",
        help="use torch.nn.DataParallel over all visible CUDA devices",
    )
    parser.add_argument(
        "--enable-grad-sim-logging",
        action="store_true",
        help="record CE(f(z_drop)) and KL(f(z), f(z_drop)) gradient cosine metrics during training",
    )
    parser.add_argument(
        "--grad-log-every",
        type=int,
        default=1,
        help="record gradient metrics every N training steps when logging is enabled",
    )
    parser.add_argument(
        "--grad-log-dir",
        default=None,
        help="directory for gradient similarity metrics; default is output-dir/grad_similarity/<run_id>",
    )
    parser.add_argument(
        "--grad-kl-temperature",
        type=float,
        default=1.0,
        help="temperature used by KL(f(z), f(z_drop)) gradient logging",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading backbone: {args.model_name}")
    backbone = torch.hub.load(
        args.dinov3_repo,
        args.model_name,
        source="local",
        weights=args.weights,
        drop_path_rate=args.drop_path_rate,
    ).to(device)

    embed_dim = getattr(backbone, "embed_dim", 768)
    head = LinearClassifier(embed_dim).to(device)
    backbone_trainable_params, backbone_trainable_names = collect_backbone_trainable_params(
        backbone,
        args.trainable_scope,
    )
    head_trainable_params = list(head.parameters())
    head_trainable_names = [f"linear_head.{name}" for name, _ in head.named_parameters()]
    trainable_params = backbone_trainable_params + head_trainable_params
    trainable_param_names = backbone_trainable_names + head_trainable_names

    print(f"Trainable scope: {args.trainable_scope}")
    print(
        "Trainable backbone tensors: "
        f"{len(backbone_trainable_params)} ({count_parameters(backbone_trainable_params):,} params)"
    )
    print(
        "Trainable head tensors: "
        f"{len(head_trainable_params)} ({count_parameters(head_trainable_params):,} params)"
    )
    if args.trainable_scope != "full":
        preview = ", ".join(backbone_trainable_names[:12])
        suffix = " ..." if len(backbone_trainable_names) > 12 else ""
        print(f"Backbone trainable names: {preview}{suffix}")

    train_dataset = ImageFolder(
        root=os.path.join(args.data_root, "train"),
        transform=make_train_transform(args.target_size, args.crop_scale_min),
    )
    val_dataset = ImageFolder(
        root=os.path.join(args.data_root, "val"),
        transform=make_eval_transform(args.target_size),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_trainable_params, "lr": args.lr_backbone},
            {"params": head_trainable_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = build_scheduler(optimizer, total_steps, args.warmup_fraction)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    start_epoch = 0
    best_acc = 0.0
    best_head_state = copy.deepcopy(head.state_dict())
    best_path = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        backbone.load_state_dict(checkpoint["backbone"], strict=True)
        head.load_state_dict(checkpoint["linear_head"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        best_acc = checkpoint.get("best_acc", checkpoint.get("acc", 0.0))
        best_head_state = copy.deepcopy(head.state_dict())
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    if args.data_parallel:
        if device != "cuda" or torch.cuda.device_count() <= 1:
            print(
                "--data-parallel requested, but fewer than 2 CUDA devices are visible; using single device."
            )
        else:
            print(f"Using DataParallel on {torch.cuda.device_count()} visible GPUs.")
            backbone = nn.DataParallel(backbone)
            head = nn.DataParallel(head)

    scope_suffix = "" if args.trainable_scope == "full" else f"_{args.trainable_scope}"
    run_id = f"drop{args.drop_path_rate}_ep{args.epochs}_seed{args.seed}{scope_suffix}"
    best_path = os.path.join(args.output_dir, f"best_{run_id}.pth")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Run id: {run_id}")

    grad_log_file = None
    if args.enable_grad_sim_logging:
        if args.grad_log_every <= 0:
            raise ValueError("--grad-log-every must be > 0 when gradient logging is enabled")
        grad_log_dir = args.grad_log_dir or os.path.join(args.output_dir, "grad_similarity", run_id)
        os.makedirs(grad_log_dir, exist_ok=True)
        grad_metrics_path = os.path.join(grad_log_dir, "grad_metrics.jsonl")
        grad_config_path = os.path.join(grad_log_dir, "grad_config.json")
        write_json(
            grad_config_path,
            {
                "args": vars(args),
                "run_id": run_id,
                "metrics_path": grad_metrics_path,
                "losses": {
                    "ce": "CE(f(z_drop), y) with the training label smoothing setting",
                    "kl": "KL(f(z), f(z_drop)); clean teacher logits are computed in eval/no_grad mode",
                },
                "recorded_values": "dot, norms, and cosine of the two full trainable-parameter gradients",
                "trainable_param_count": count_parameters(trainable_params),
                "trainable_tensor_count": len(trainable_params),
                "trainable_param_names": trainable_param_names,
            },
        )
        grad_log_file = open(grad_metrics_path, "w", encoding="utf-8", buffering=1)
        print(f"Gradient similarity metrics: {grad_metrics_path}")

    for epoch in range(start_epoch, args.epochs):
        backbone.train()
        head.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step_idx, (images, targets) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            cls = extract_cls_token(backbone, images, use_drop_path=True)
            outputs = head(cls)
            loss = criterion(outputs, targets)

            optimizer.zero_grad(set_to_none=True)
            global_step = epoch * len(train_loader) + step_idx
            if grad_log_file is not None and global_step % args.grad_log_every == 0:
                record = compute_grad_similarity_record(
                    backbone,
                    head,
                    images,
                    targets,
                    outputs,
                    loss,
                    trainable_params,
                    trainable_param_names,
                    epoch + 1,
                    step_idx,
                    global_step,
                    optimizer,
                    args.grad_kl_temperature,
                )
                grad_log_file.write(json.dumps(record, sort_keys=True) + "\n")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                max_norm=1.0,
            )
            # Algorithm 1, lines 2–4. Finetune using labels while stochastic depth is active.
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr_bb=f"{optimizer.param_groups[0]['lr']:.2e}",
                lr_head=f"{optimizer.param_groups[1]['lr']:.2e}",
                head_norm=f"{torch.norm(unwrap_model(head).linear.weight, p=2).item():.1f}",
            )

        acc = evaluate(head, backbone, val_loader, device)
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch + 1:03d} | Acc {acc:.4f} | Avg Loss {avg_loss:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_head_state = copy.deepcopy(unwrap_model(head).state_dict())
            torch.save(
                build_checkpoint(
                    epoch + 1,
                    backbone,
                    head,
                    args,
                    acc,
                    best_acc,
                    trainable_param_names,
                    optimizer,
                    scheduler,
                ),
                best_path,
            )
            print(f"New best checkpoint saved: {best_path}")

        ckpt_path = os.path.join(
            args.output_dir,
            f"ckpt_{run_id}_epoch{epoch + 1:03d}_acc{acc:.2f}.pth",
        )
        torch.save(
            build_checkpoint(
                epoch + 1,
                backbone,
                head,
                args,
                acc,
                best_acc,
                trainable_param_names,
                optimizer,
                scheduler,
            ),
            ckpt_path,
        )

        ckpts = sorted(glob.glob(os.path.join(args.output_dir, f"ckpt_{run_id}_epoch*.pth")))
        for old_ckpt in ckpts[: -args.keep_last]:
            os.remove(old_ckpt)

    if args.trainable_scope == "full":
        final_name = f"finetune_drop{args.drop_path_rate}_acc{best_acc:.2f}.pth"
    else:
        final_name = f"finetune_{args.trainable_scope}_drop{args.drop_path_rate}_acc{best_acc:.2f}.pth"
    final_path = os.path.join(args.output_dir, final_name)
    torch.save(
        {
            "backbone": unwrap_model(backbone).state_dict(),
            "linear_head": best_head_state,
            "best_acc": best_acc,
            "trainable_scope": args.trainable_scope,
            "trainable_param_names": trainable_param_names,
            "args": vars(args),
        },
        final_path,
    )
    print(f"Finished. Best val acc = {best_acc:.3f}%. Saved: {final_path}")
    print(f"Best matched backbone+head checkpoint: {best_path}")
    if grad_log_file is not None:
        grad_log_file.close()


if __name__ == "__main__":
    main()
