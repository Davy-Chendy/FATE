"""Semantic segmentation evaluation and test-time adaptation."""

import argparse
import copy
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from tasks.segmentation.eata_fisher import ewc_loss, load_eata_fisher
from tasks.segmentation.train_source import (
    ACDC_CONDITIONS,
    DATASET_DEFAULT_ROOTS,
    DinoV3SegmentationModel,
    SegmentationPairDataset,
    _slide_starts,
    evaluate,
    finalize_metrics,
    segmentation_metrics_from_logits,
    write_json,
)
from tta_library.spa import (
    categorical_kl_per_item,
    gaussian_noise_view,
    low_frequency_mask_view,
)

CITYSCAPES_C_CORRUPTIONS = (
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
NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)
BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1)


def set_batchnorm_eval(model: nn.Module):
    for module in model.modules():
        if isinstance(module, BN_TYPES):
            module.eval()


def collect_norm_affine_params(model: nn.Module, context: str):
    model.requires_grad_(False)
    params = []
    names = []
    for module_name, module in model.named_modules():
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in ("weight", "bias"):
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError(f"No normalization affine parameters found for {context}")
    return params, names


def collect_tent_params(model: nn.Module):
    model.eval()
    return collect_norm_affine_params(model, "TENT")


def collect_eata_params(model: nn.Module):
    model.eval()
    return collect_norm_affine_params(model, "EATA")


def collect_sar_params(model: nn.Module):
    model.eval()
    model.requires_grad_(False)
    params = []
    names = []
    for module_name, module in model.named_modules():
        # Match the ACDC SAR implementation's conservative norm scope.
        if "layer4" in module_name:
            continue
        if "blocks.9" in module_name or "blocks.10" in module_name or "blocks.11" in module_name:
            continue
        if "norm." in module_name or module_name == "norm":
            continue
        if not isinstance(module, NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name not in ("weight", "bias"):
                continue
            param.requires_grad_(True)
            params.append(param)
            names.append(f"{module_name}.{param_name}" if module_name else param_name)
    if not params:
        raise RuntimeError("No normalization affine parameters found for SAR")
    return params, names


def collect_spa_params(model: nn.Module):
    model.eval()
    return collect_norm_affine_params(model, "SPA")


def enable_independent_sample_drop(model: nn.Module):
    enabled = 0
    for module in model.modules():
        if hasattr(module, "independent_sample_drop"):
            module.independent_sample_drop = True
            enabled += 1
    if enabled == 0:
        raise RuntimeError(
            "No DINOv3 blocks support independent sample drop. "
            "Use the local DINOv3 implementation with independent_sample_drop support."
        )
    return enabled


def collect_consistency_params(model: nn.Module, independent_drop_path: bool = False):
    if independent_drop_path:
        enabled = enable_independent_sample_drop(model)
        print(f"Enabled independent sample drop in {enabled} DINOv3 blocks")
    model.train()
    set_batchnorm_eval(model)
    return collect_norm_affine_params(model, "consistency TTA")


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization wrapper used by segmentation SAR."""

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        if rho < 0.0:
            raise ValueError(f"Invalid rho, should be non-negative: {rho}")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for param in group["params"]:
                if param.grad is None:
                    continue
                self.state[param]["old_p"] = param.data.clone()
                if group["adaptive"]:
                    perturb = torch.pow(param, 2) * param.grad * scale.to(param)
                else:
                    perturb = param.grad * scale.to(param)
                param.add_(perturb)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for param in group["params"]:
                if param in self.state and "old_p" in self.state[param]:
                    param.data = self.state[param].pop("old_p")
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def restore_step(self, zero_grad=False):
        for group in self.param_groups:
            for param in group["params"]:
                if param in self.state and "old_p" in self.state[param]:
                    param.data = self.state[param].pop("old_p")
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            ((torch.abs(param) if group["adaptive"] else 1.0) * param.grad).norm(p=2).to(shared_device)
            for group in self.param_groups
            for param in group["params"]
            if param.grad is not None
        ]
        if not norms:
            return torch.zeros((), device=shared_device)
        return torch.norm(torch.stack(norms), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def resolve_conditions(spec: str):
    spec = (spec or "all").strip()
    if spec in ("all", "common"):
        return list(ACDC_CONDITIONS)
    conditions = [name.strip() for name in spec.split(",") if name.strip()]
    unknown = [name for name in conditions if name not in ACDC_CONDITIONS]
    if unknown:
        raise ValueError(f"Unknown ACDC condition(s): {unknown}. Valid: {ACDC_CONDITIONS}")
    return conditions


def resolve_cityscapes_c_corruptions(spec: str):
    spec = (spec or "common").strip()
    if spec in ("all", "common"):
        return list(CITYSCAPES_C_CORRUPTIONS)
    corruptions = [name.strip() for name in spec.split(",") if name.strip()]
    unknown = [name for name in corruptions if name not in CITYSCAPES_C_CORRUPTIONS]
    if unknown:
        raise ValueError(
            f"Unknown Cityscapes-C corruption(s): {unknown}. Valid: {CITYSCAPES_C_CORRUPTIONS}"
        )
    return corruptions


def load_model(args, checkpoint):
    if checkpoint.get("format") == "vfm_segmentation_source_v1":
        from models.vfm_segmentation import VFMSegmentationModel

        ckpt_args = checkpoint.get("args", {})
        vfm_id = checkpoint["vfm_id"]
        drop_path_rate = args.drop_path_rate
        if drop_path_rate < 0:
            drop_path_rate = checkpoint.get("drop_path_rate", ckpt_args.get("drop_path_rate", 0.1))
        num_classes = args.num_classes or checkpoint.get("num_classes", ckpt_args.get("num_classes", 19))
        backbone_out_layers = args.backbone_out_layers or checkpoint.get(
            "backbone_out_layers",
            ckpt_args.get("backbone_out_layers", "four_even"),
        )
        head_dropout = args.head_dropout
        if head_dropout < 0:
            head_dropout = ckpt_args.get("head_dropout", 0.1)
        head_type = args.head_type or checkpoint.get("head_type", ckpt_args.get("head_type", "mlp_gn"))
        head_hidden_channels = args.head_hidden_channels or checkpoint.get(
            "head_hidden_channels",
            ckpt_args.get("head_hidden_channels", 256),
        )
        head_norm_groups = args.head_norm_groups or checkpoint.get(
            "head_norm_groups",
            ckpt_args.get("head_norm_groups", 32),
        )
        img_size = int(checkpoint.get("img_size", ckpt_args.get("img_size", args.eval_size[0])))
        print(
            f"Loading VFM segmentation source: {vfm_id} | drop_path_rate={drop_path_rate} | img_size={img_size}"
        )
        model = VFMSegmentationModel(
            vfm_id,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
            img_size=img_size,
            backbone_out_layers=backbone_out_layers,
            head_type=head_type,
            head_dropout=head_dropout,
            head_hidden_channels=head_hidden_channels,
            head_norm_groups=head_norm_groups,
        )
        model.backbone.backbone.load_state_dict(checkpoint["backbone"], strict=True)
        model.seg_head.load_state_dict(checkpoint["seg_head"], strict=True)
        return model, {
            "vfm_id": vfm_id,
            "drop_path_rate": drop_path_rate,
            "num_classes": num_classes,
            "backbone_out_layers": backbone_out_layers,
            "head_dropout": head_dropout,
            "head_type": head_type,
            "head_hidden_channels": head_hidden_channels,
            "head_norm_groups": head_norm_groups,
            "img_size": img_size,
            "checkpoint_format": "vfm_segmentation_source_v1",
        }

    ckpt_args = checkpoint.get("args", {})
    model_name = args.model_name or ckpt_args.get("model_name", "dinov3_vitb16")
    weights = args.weights or ckpt_args.get(
        "weights",
        "checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
    )
    dinov3_repo = args.dinov3_repo or ckpt_args.get("dinov3_repo", "external/dinov3")
    drop_path_rate = args.drop_path_rate
    if drop_path_rate < 0:
        drop_path_rate = ckpt_args.get("drop_path_rate", 0.0)
    num_classes = args.num_classes or checkpoint.get("num_classes", ckpt_args.get("num_classes", 19))
    backbone_out_layers = args.backbone_out_layers or checkpoint.get(
        "backbone_out_layers",
        ckpt_args.get("backbone_out_layers", "four_even"),
    )
    head_dropout = args.head_dropout
    if head_dropout < 0:
        head_dropout = ckpt_args.get("head_dropout", 0.1)
    head_type = args.head_type or checkpoint.get("head_type", ckpt_args.get("head_type", "linear_bn"))
    if head_type == "PatchLinearSegmentationHead":
        head_type = "linear_bn"
    if head_type == "PatchMLPGNSegmentationHead":
        head_type = "mlp_gn"
    head_hidden_channels = args.head_hidden_channels or checkpoint.get(
        "head_hidden_channels",
        ckpt_args.get("head_hidden_channels", 256),
    )
    head_norm_groups = args.head_norm_groups or checkpoint.get(
        "head_norm_groups",
        ckpt_args.get("head_norm_groups", 32),
    )

    print(f"Loading backbone: {model_name} | drop_path_rate={drop_path_rate} | head_type={head_type}")
    backbone = torch.hub.load(
        dinov3_repo,
        model_name,
        source="local",
        pretrained=not bool(os.getenv("FATE_PREPARED")),
        weights=weights,
        drop_path_rate=drop_path_rate,
    )
    model = DinoV3SegmentationModel(
        backbone,
        num_classes=num_classes,
        backbone_out_layers=backbone_out_layers,
        head_dropout=head_dropout,
        head_type=head_type,
        head_hidden_channels=head_hidden_channels,
        head_norm_groups=head_norm_groups,
    )
    model.backbone.load_state_dict(checkpoint["backbone"], strict=True)
    model.seg_head.load_state_dict(checkpoint["seg_head"], strict=True)
    return model, {
        "model_name": model_name,
        "weights": weights,
        "dinov3_repo": dinov3_repo,
        "drop_path_rate": drop_path_rate,
        "num_classes": num_classes,
        "backbone_out_layers": backbone_out_layers,
        "head_dropout": head_dropout,
        "head_type": head_type,
        "head_hidden_channels": head_hidden_channels,
        "head_norm_groups": head_norm_groups,
    }


def make_segmentation_loader(args, condition: str):
    if args.dataset == "acdc":
        dataset_name = "acdc"
        root = args.acdc_root
        split = args.acdc_split
        acdc_condition = condition
    elif args.dataset == "foggy_zurich":
        dataset_name = "foggy_zurich"
        root = args.foggy_zurich_root
        split = "test"
        acdc_condition = "fog"
    elif args.dataset == "cityscapes_c":
        dataset_name = "cityscapes"
        root = os.path.join(
            args.cityscapes_c_root,
            f"severity_{args.cityscapes_c_severity}",
            condition,
        )
        split = args.cityscapes_c_split
        acdc_condition = "fog"
    elif args.dataset == "bdd100k":
        dataset_name = "bdd100k"
        root = args.bdd100k_root
        split = args.bdd100k_split
        acdc_condition = "fog"
    elif args.dataset == "wilddash2":
        dataset_name = "wilddash2"
        root = args.wilddash2_root
        split = args.wilddash2_split
        acdc_condition = "fog"
    elif args.dataset == "nighttime_driving":
        dataset_name = "nighttime_driving"
        root = args.nighttime_driving_root
        split = args.nighttime_driving_split
        acdc_condition = "fog"
    elif args.dataset == "dark_zurich_kaggle":
        dataset_name = "dark_zurich_kaggle"
        root = args.dark_zurich_kaggle_root
        split = "test"
        acdc_condition = "fog"
    else:
        raise ValueError(f"Unsupported evaluation dataset: {args.dataset}")

    dataset = SegmentationPairDataset(
        dataset=dataset_name,
        root=root,
        split=split,
        crop_size=tuple(args.eval_size),
        resize_size=tuple(args.eval_size),
        is_train=False,
        acdc_condition=acdc_condition,
        ignore_index=args.ignore_index,
        eval_resize=(args.eval_mode == "resize"),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return dataset, loader


def prepare_pseudo_labels(
    teacher_logits: torch.Tensor,
    ignore_index: int,
    valid_size=None,
    entropy_threshold: float = -1.0,
):
    pseudo = teacher_logits.detach().argmax(dim=1)
    if entropy_threshold > 0:
        entropy = softmax_entropy(teacher_logits.detach())
        pseudo = pseudo.masked_fill(entropy > entropy_threshold, ignore_index)
    if valid_size is not None:
        valid_h, valid_w = valid_size
        if valid_h < pseudo.shape[-2] or valid_w < pseudo.shape[-1]:
            pad_mask = torch.ones_like(pseudo, dtype=torch.bool)
            pad_mask[:, :valid_h, :valid_w] = False
            pseudo = pseudo.masked_fill(pad_mask, ignore_index)
    return pseudo


def prepare_entropy_filtered_pseudo_labels(
    logits: torch.Tensor,
    ignore_index: int,
    margin_e0: float,
    valid_size=None,
    base_mask: torch.Tensor = None,
):
    entropies = softmax_entropy(logits.detach())
    reliable_mask = entropies < margin_e0
    if base_mask is not None:
        reliable_mask = reliable_mask & base_mask
    if valid_size is not None:
        valid_h, valid_w = valid_size
        if valid_h < reliable_mask.shape[-2] or valid_w < reliable_mask.shape[-1]:
            pad_mask = torch.ones_like(reliable_mask, dtype=torch.bool)
            pad_mask[:, :valid_h, :valid_w] = False
            reliable_mask = reliable_mask & ~pad_mask
    pseudo = logits.detach().argmax(dim=1)
    pseudo = pseudo.masked_fill(~reliable_mask, ignore_index)
    ratio = reliable_mask.float().mean().item()
    return pseudo, reliable_mask, ratio


def segmentation_pseudo_ce_loss(
    student_logits: torch.Tensor,
    pseudo_labels: torch.Tensor,
    ignore_index: int,
):
    if pseudo_labels.shape[-2:] != student_logits.shape[-2:]:
        pseudo_labels = (
            F.interpolate(
                pseudo_labels.unsqueeze(1).float(),
                size=student_logits.shape[-2:],
                mode="nearest",
            )
            .squeeze(1)
            .long()
        )
    valid = pseudo_labels != ignore_index
    if not valid.any():
        return student_logits.sum() * 0.0
    return F.cross_entropy(student_logits, pseudo_labels, ignore_index=ignore_index)


@torch.enable_grad()
def forward_and_adapt_tent_pseudo_ce(model, images, pseudo_labels, optimizer, ignore_index: int):
    model.eval()
    student_logits = model(images)
    loss = segmentation_pseudo_ce_loss(student_logits, pseudo_labels, ignore_index)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach()


def update_model_probs(current_model_probs, new_probs: torch.Tensor):
    if new_probs.numel() == 0:
        return current_model_probs
    with torch.no_grad():
        new_mean = new_probs.mean(dim=0)
        if current_model_probs is None:
            return new_mean.detach()
        return 0.9 * current_model_probs + 0.1 * new_mean.detach()


@torch.enable_grad()
def forward_and_adapt_eata(
    model,
    images,
    optimizer,
    margin_e0: float,
    d_margin: float,
    state: dict,
    valid_size=None,
    teacher_logits: torch.Tensor = None,
    fishers=None,
    fisher_alpha: float = 0.0,
):
    model.eval()
    if teacher_logits is None:
        with torch.no_grad():
            teacher_logits = model(images)
    else:
        teacher_logits = teacher_logits.detach()

    student_logits = model(images)
    if valid_size is not None:
        valid_h, valid_w = valid_size
        teacher_logits = teacher_logits[:, :, :valid_h, :valid_w]
        student_logits = student_logits[:, :, :valid_h, :valid_w]

    channels = student_logits.shape[1]
    student_flat = student_logits.permute(0, 2, 3, 1).reshape(-1, channels)
    teacher_flat = teacher_logits.permute(0, 2, 3, 1).reshape(-1, channels)
    teacher_entropies = softmax_entropy(teacher_logits).reshape(-1)
    total_count = int(teacher_entropies.numel())
    reliable = teacher_entropies < margin_e0
    reliable_count = int(reliable.sum().item())
    if reliable_count == 0:
        optimizer.zero_grad(set_to_none=True)
        diagnostics = {
            "total_pixels": total_count,
            "reliable_pixels": 0,
            "used_pixels": 0,
            "empty_reliable_events": 1,
            "empty_redundancy_events": 0,
            "update_steps": 0,
            "entropy_loss_sum": 0.0,
            "ewc_loss_sum": 0.0,
            "grad_norm_sum": 0.0,
            "update_norm_sum": 0.0,
        }
        return student_logits.sum() * 0.0, reliable_count, 0, diagnostics

    filtered_student = student_flat[reliable]
    filtered_teacher_probs = teacher_flat[reliable].softmax(dim=-1)
    current_probs = state.get("current_model_probs") if state is not None else None
    if current_probs is not None:
        similarities = F.cosine_similarity(current_probs.unsqueeze(0), filtered_teacher_probs, dim=1)
        non_redundant = torch.abs(similarities) < d_margin
        filtered_student = filtered_student[non_redundant]
        filtered_teacher_probs = filtered_teacher_probs[non_redundant]

    used_count = int(filtered_student.shape[0])
    if state is not None:
        state["current_model_probs"] = update_model_probs(
            current_probs,
            filtered_teacher_probs.detach(),
        )
    if used_count == 0:
        optimizer.zero_grad(set_to_none=True)
        diagnostics = {
            "total_pixels": total_count,
            "reliable_pixels": reliable_count,
            "used_pixels": 0,
            "empty_reliable_events": 0,
            "empty_redundancy_events": 1,
            "update_steps": 0,
            "entropy_loss_sum": 0.0,
            "ewc_loss_sum": 0.0,
            "grad_norm_sum": 0.0,
            "update_norm_sum": 0.0,
        }
        return student_logits.sum() * 0.0, reliable_count, used_count, diagnostics

    entropies = softmax_entropy(filtered_student)
    coeff = 1.0 / torch.exp(entropies.detach() - margin_e0)
    entropy_loss = (entropies * coeff).mean()
    regularizer = entropy_loss.new_zeros(())
    if fishers is not None:
        regularizer = ewc_loss(model, fishers, fisher_alpha)
    loss = entropy_loss + regularizer
    optimizer.zero_grad(set_to_none=True)
    trainable_params = [param for group in optimizer.param_groups for param in group["params"]]
    before = [param.detach().clone() for param in trainable_params]
    loss.backward()
    grad_terms = [
        param.grad.detach().float().square().sum() for param in trainable_params if param.grad is not None
    ]
    grad_norm = float(torch.stack(grad_terms).sum().sqrt().item()) if grad_terms else 0.0
    optimizer.step()
    update_terms = [
        (param.detach().float() - old.float()).square().sum()
        for param, old in zip(trainable_params, before)
    ]
    update_norm = float(torch.stack(update_terms).sum().sqrt().item()) if update_terms else 0.0
    diagnostics = {
        "total_pixels": total_count,
        "reliable_pixels": reliable_count,
        "used_pixels": used_count,
        "empty_reliable_events": 0,
        "empty_redundancy_events": 0,
        "update_steps": 1,
        "entropy_loss_sum": float(entropy_loss.detach().item()),
        "ewc_loss_sum": float(regularizer.detach().item()),
        "grad_norm_sum": grad_norm,
        "update_norm_sum": update_norm,
    }
    return loss.detach(), reliable_count, used_count, diagnostics


@torch.enable_grad()
def forward_and_adapt_sar(
    model,
    images,
    optimizer,
    margin_e0: float,
    ignore_index: int,
    valid_size=None,
    teacher_logits: torch.Tensor = None,
):
    optimizer.zero_grad()
    model.eval()
    if teacher_logits is None:
        with torch.no_grad():
            teacher_logits = model(images)
    else:
        teacher_logits = teacher_logits.detach()
    pseudo_1, reliable_mask_1, ratio_1 = prepare_entropy_filtered_pseudo_labels(
        teacher_logits,
        ignore_index,
        margin_e0,
        valid_size=valid_size,
    )
    if not reliable_mask_1.any():
        optimizer.zero_grad()
        return torch.zeros((), device=images.device), ratio_1, 0.0

    logits_first = model(images)
    loss_first = segmentation_pseudo_ce_loss(logits_first, pseudo_1, ignore_index)
    loss_value = float(loss_first.detach().item())
    if math.isnan(loss_value):
        optimizer.zero_grad()
        return loss_first.detach(), ratio_1, 0.0

    loss_first.backward()
    optimizer.first_step(zero_grad=True)

    with torch.no_grad():
        logits_second_teacher = model(images)
        pseudo_2, reliable_mask_2, ratio_2 = prepare_entropy_filtered_pseudo_labels(
            logits_second_teacher,
            ignore_index,
            margin_e0,
            valid_size=valid_size,
            base_mask=reliable_mask_1,
        )
    if not reliable_mask_2.any():
        optimizer.restore_step(zero_grad=True)
        return loss_first.detach(), ratio_1, ratio_2

    logits_second = model(images)
    loss_second = segmentation_pseudo_ce_loss(logits_second, pseudo_2, ignore_index)
    loss_value = float(loss_second.detach().item())
    if math.isnan(loss_value):
        optimizer.restore_step(zero_grad=True)
        return loss_second.detach(), ratio_1, ratio_2

    loss_second.backward()
    optimizer.second_step(zero_grad=True)
    return loss_second.detach(), ratio_1, ratio_2


def iter_sliding_crops(image: torch.Tensor, crop_size, stride):
    crop_h, crop_w = crop_size
    stride_h, stride_w = stride
    _, _, height, width = image.shape
    for top in _slide_starts(height, crop_h, stride_h):
        for left in _slide_starts(width, crop_w, stride_w):
            bottom = min(top + crop_h, height)
            right = min(left + crop_w, width)
            crop = image[:, :, top:bottom, left:right]
            valid_h, valid_w = crop.shape[-2:]
            pad_h = crop_h - valid_h
            pad_w = crop_w - valid_w
            if pad_h > 0 or pad_w > 0:
                crop = F.pad(crop, (0, pad_w, 0, pad_h), value=0.0)
            yield top, left, bottom, right, valid_h, valid_w, crop


def empty_eata_diagnostics():
    return {
        "total_pixels": 0,
        "reliable_pixels": 0,
        "used_pixels": 0,
        "empty_reliable_events": 0,
        "empty_redundancy_events": 0,
        "update_steps": 0,
        "entropy_loss_sum": 0.0,
        "ewc_loss_sum": 0.0,
        "grad_norm_sum": 0.0,
        "update_norm_sum": 0.0,
    }


def merge_eata_diagnostics(destination: dict, source: dict):
    for key in destination:
        destination[key] += source.get(key, 0)


def empty_spa_diagnostics():
    return {
        "calls": 0,
        "total_pixels": 0,
        "low_selected_pixels": 0,
        "high_selected_pixels": 0,
        "empty_events": 0,
        "update_steps": 0,
        "loss_sum": 0.0,
        "grad_norm_sum": 0.0,
        "update_norm_sum": 0.0,
    }


def merge_spa_diagnostics(destination: dict, source: dict):
    for key in destination:
        destination[key] += source.get(key, 0)


@torch.enable_grad()
def forward_and_adapt_spa(
    model,
    images,
    optimizer,
    *,
    alpha: float,
    mask_ratio: float,
    gamma: float,
    confidence_threshold: float,
    valid_size=None,
    teacher_logits: torch.Tensor = None,
):
    model.eval()
    if teacher_logits is None:
        with torch.no_grad():
            teacher_logits = model(images)
    else:
        teacher_logits = teacher_logits.detach()

    if valid_size is not None:
        valid_h, valid_w = valid_size
        strong_logits = teacher_logits[:, :, :valid_h, :valid_w]
    else:
        strong_logits = teacher_logits
    strong_conf = strong_logits.softmax(dim=1).amax(dim=1)
    total_pixels = int(strong_conf.numel())

    losses = []
    selected_counts = []
    weak_images = (
        low_frequency_mask_view(images, alpha=alpha, mask_ratio=mask_ratio),
        gaussian_noise_view(images, gamma=gamma),
    )
    for weak_images_branch in weak_images:
        weak_logits = model(weak_images_branch)
        if valid_size is not None:
            weak_logits = weak_logits[:, :, :valid_h, :valid_w]
        weak_conf = weak_logits.detach().softmax(dim=1).amax(dim=1)
        selected = (strong_conf > confidence_threshold) & (strong_conf > weak_conf)
        selected_count = int(selected.sum().item())
        selected_counts.append(selected_count)
        if selected_count:
            losses.append(categorical_kl_per_item(weak_logits, strong_logits)[selected].mean())

    diagnostics = empty_spa_diagnostics()
    diagnostics["calls"] = 1
    diagnostics["total_pixels"] = total_pixels
    diagnostics["low_selected_pixels"], diagnostics["high_selected_pixels"] = selected_counts
    if not losses:
        optimizer.zero_grad(set_to_none=True)
        diagnostics["empty_events"] = 1
        return strong_logits.sum() * 0.0, diagnostics

    loss = torch.stack(losses).sum()
    trainable = [param for group in optimizer.param_groups for param in group["params"]]
    before = [param.detach().clone() for param in trainable]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_terms = [
        param.grad.detach().float().square().sum() for param in trainable if param.grad is not None
    ]
    grad_norm = float(torch.stack(grad_terms).sum().sqrt().item()) if grad_terms else 0.0
    optimizer.step()
    update_terms = [
        (param.detach().float() - old.float()).square().sum() for param, old in zip(trainable, before)
    ]
    update_norm = float(torch.stack(update_terms).sum().sqrt().item()) if update_terms else 0.0
    diagnostics["update_steps"] = 1
    diagnostics["loss_sum"] = float(loss.detach().item())
    diagnostics["grad_norm_sum"] = grad_norm
    diagnostics["update_norm_sum"] = update_norm
    return loss.detach(), diagnostics


def sliding_window_tta_predict(model, image, args, optimizer, eata_state=None, eata_fishers=None):
    if image.size(0) != 1:
        raise ValueError("Sliding-window TTA expects batch size 1")
    _, _, height, width = image.shape
    scores = torch.zeros((1, args.num_classes, height, width), device=image.device, dtype=torch.float32)
    counts = torch.zeros((1, 1, height, width), device=image.device, dtype=torch.float32)
    cached_targets = []
    loss_sum = 0.0
    loss_count = 0
    adaptation_diagnostics = empty_spa_diagnostics() if args.method == "spa" else empty_eata_diagnostics()

    model.eval()
    with torch.no_grad():
        for top, left, bottom, right, valid_h, valid_w, crop in iter_sliding_crops(
            image,
            tuple(args.eval_size),
            tuple(args.eval_stride),
        ):
            teacher_logits = model(crop)
            crop_scores = teacher_logits[:, :, :valid_h, :valid_w].softmax(dim=1)
            scores[:, :, top:bottom, left:right] += crop_scores
            counts[:, :, top:bottom, left:right] += 1.0

            if args.method == "tent":
                target = prepare_pseudo_labels(
                    teacher_logits,
                    args.ignore_index,
                    valid_size=(valid_h, valid_w),
                    entropy_threshold=args.pseudo_entropy_threshold,
                )
            elif args.method in ("eata", "eata_fisher"):
                target = teacher_logits.detach()
            elif args.method == "sar":
                target = teacher_logits.detach()
            elif args.method == "spa":
                target = teacher_logits.detach()
            elif args.method in ("consistency", "eata-c") and args.consistency_loss == "hard_ce":
                target = prepare_pseudo_labels(
                    teacher_logits,
                    args.ignore_index,
                    valid_size=(valid_h, valid_w),
                    entropy_threshold=args.pseudo_entropy_threshold,
                )
            elif args.method in ("consistency", "eata-c") and args.consistency_loss == "soft_kl":
                target = teacher_logits.detach()
            else:
                raise ValueError(
                    f"Unknown sliding-window TTA method/loss: {args.method}/{args.consistency_loss}"
                )
            cached_targets.append((top, left, bottom, right, valid_h, valid_w, target.cpu()))

    for _ in range(args.adapt_steps):
        for top, left, bottom, right, valid_h, valid_w, target_cpu in cached_targets:
            crop = image[:, :, top:bottom, left:right]
            pad_h = args.eval_size[0] - valid_h
            pad_w = args.eval_size[1] - valid_w
            if pad_h > 0 or pad_w > 0:
                crop = F.pad(crop, (0, pad_w, 0, pad_h), value=0.0)

            target = target_cpu.to(image.device, non_blocking=True)
            if args.method == "tent":
                loss = forward_and_adapt_tent_pseudo_ce(
                    model,
                    crop,
                    target,
                    optimizer,
                    args.ignore_index,
                )
            elif args.method == "sar":
                loss, _, _ = forward_and_adapt_sar(
                    model,
                    crop,
                    optimizer,
                    args.sar_margin_e0,
                    args.ignore_index,
                    valid_size=(valid_h, valid_w),
                    teacher_logits=target,
                )
            elif args.method in ("eata", "eata_fisher"):
                loss, _, _, step_diagnostics = forward_and_adapt_eata(
                    model,
                    crop,
                    optimizer,
                    args.eata_margin_e0,
                    args.eata_d_margin,
                    eata_state,
                    valid_size=(valid_h, valid_w),
                    teacher_logits=target,
                    fishers=eata_fishers,
                    fisher_alpha=args.eata_fisher_alpha if eata_fishers is not None else 0.0,
                )
                merge_eata_diagnostics(adaptation_diagnostics, step_diagnostics)
            elif args.method == "spa":
                loss, step_diagnostics = forward_and_adapt_spa(
                    model,
                    crop,
                    optimizer,
                    alpha=args.spa_alpha,
                    mask_ratio=args.spa_mask_ratio,
                    gamma=args.spa_gamma,
                    confidence_threshold=args.spa_confidence_threshold,
                    valid_size=(valid_h, valid_w),
                    teacher_logits=target,
                )
                merge_spa_diagnostics(adaptation_diagnostics, step_diagnostics)
            elif args.method in ("consistency", "eata-c"):
                teacher_logits = target if args.consistency_loss == "soft_kl" else None
                pseudo_labels = target if args.consistency_loss == "hard_ce" else None
                _, loss = forward_and_adapt_consistency(
                    model,
                    crop,
                    optimizer,
                    args.consistency_temperature,
                    args.consistency_loss,
                    args.ignore_index,
                    teacher_logits=teacher_logits,
                    pseudo_labels=pseudo_labels,
                )
            else:
                raise ValueError(f"Unknown sliding-window TTA method: {args.method}")
            loss_sum += loss.detach().item()
            loss_count += 1

    return scores / counts.clamp_min(1.0), loss_sum, loss_count, adaptation_diagnostics


def evaluate_tent_condition(model, loader, device, args, optimizer):
    model.eval()
    area_intersect = torch.zeros(args.num_classes, device=device)
    area_pred = torch.zeros(args.num_classes, device=device)
    area_label = torch.zeros(args.num_classes, device=device)
    loss_sum = 0.0
    loss_count = 0

    pbar = tqdm(loader, desc="TENT pseudo CE", leave=False)
    for batch_idx, (images, masks) in enumerate(pbar, start=1):
        if args.max_batches > 0 and batch_idx > args.max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if args.eval_mode == "slide":
            logits, batch_loss_sum, batch_loss_count, _ = sliding_window_tta_predict(
                model,
                images,
                args,
                optimizer,
            )
            loss_sum += batch_loss_sum
            loss_count += batch_loss_count
            last_loss = batch_loss_sum / max(1, batch_loss_count)
        else:
            model.eval()
            with torch.no_grad():
                logits = model(images)
                pseudo_labels = prepare_pseudo_labels(
                    logits,
                    args.ignore_index,
                    entropy_threshold=args.pseudo_entropy_threshold,
                )
            loss = None
            for _ in range(args.adapt_steps):
                loss = forward_and_adapt_tent_pseudo_ce(
                    model,
                    images,
                    pseudo_labels,
                    optimizer,
                    args.ignore_index,
                )
            last_loss = loss.detach().item() if loss is not None else 0.0
            if loss is not None:
                loss_sum += last_loss
                loss_count += 1

        batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
            logits,
            masks,
            args.num_classes,
            args.ignore_index,
        )
        area_intersect += batch_intersect
        area_pred += batch_pred
        area_label += batch_label

        pbar.set_postfix(ce=f"{last_loss:.4f}")

    metrics = finalize_metrics(area_intersect, area_pred, area_label)
    metrics["tent_pseudo_ce"] = loss_sum / max(1, loss_count)
    return metrics


def evaluate_eata_condition(model, loader, device, args, optimizer, fishers=None):
    model.eval()
    area_intersect = torch.zeros(args.num_classes, device=device)
    area_pred = torch.zeros(args.num_classes, device=device)
    area_label = torch.zeros(args.num_classes, device=device)
    loss_sum = 0.0
    loss_count = 0
    diagnostics = empty_eata_diagnostics()
    eata_state = {"current_model_probs": None}

    pbar = tqdm(loader, desc="EATA entropy", leave=False)
    for batch_idx, (images, masks) in enumerate(pbar, start=1):
        if args.max_batches > 0 and batch_idx > args.max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if args.eval_mode == "slide":
            logits, batch_loss_sum, batch_loss_count, batch_diagnostics = sliding_window_tta_predict(
                model,
                images,
                args,
                optimizer,
                eata_state=eata_state,
                eata_fishers=fishers,
            )
            merge_eata_diagnostics(diagnostics, batch_diagnostics)
            loss_sum += batch_loss_sum
            loss_count += batch_loss_count
            last_loss = batch_loss_sum / max(1, batch_loss_count)
        else:
            model.eval()
            with torch.no_grad():
                logits = model(images)
            loss = None
            for _ in range(args.adapt_steps):
                loss, _reliable_count, _used_count, step_diagnostics = forward_and_adapt_eata(
                    model,
                    images,
                    optimizer,
                    args.eata_margin_e0,
                    args.eata_d_margin,
                    eata_state,
                    teacher_logits=logits,
                    fishers=fishers,
                    fisher_alpha=args.eata_fisher_alpha if fishers is not None else 0.0,
                )
                merge_eata_diagnostics(diagnostics, step_diagnostics)
            last_loss = loss.detach().item() if loss is not None else 0.0
            if loss is not None:
                loss_sum += last_loss
                loss_count += 1

        batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
            logits,
            masks,
            args.num_classes,
            args.ignore_index,
        )
        area_intersect += batch_intersect
        area_pred += batch_pred
        area_label += batch_label

        pbar.set_postfix(ent=f"{last_loss:.4f}")

    metrics = finalize_metrics(area_intersect, area_pred, area_label)
    metrics["eata_entropy"] = loss_sum / max(1, loss_count)
    metrics["eata_margin_e0"] = args.eata_margin_e0
    metrics["eata_d_margin"] = args.eata_d_margin
    metrics["eata_total_pixels"] = diagnostics["total_pixels"]
    metrics["eata_reliable_pixels"] = diagnostics["reliable_pixels"]
    metrics["eata_used_pixels"] = diagnostics["used_pixels"]
    metrics["eata_empty_reliable_events"] = diagnostics["empty_reliable_events"]
    metrics["eata_empty_redundancy_events"] = diagnostics["empty_redundancy_events"]
    metrics["eata_update_steps"] = diagnostics["update_steps"]
    metrics["eata_entropy_loss_sum"] = diagnostics["entropy_loss_sum"]
    metrics["eata_ewc_loss_sum"] = diagnostics["ewc_loss_sum"]
    metrics["eata_grad_norm_sum"] = diagnostics["grad_norm_sum"]
    metrics["eata_update_norm_sum"] = diagnostics["update_norm_sum"]
    metrics["eata_empty_selection_policy"] = "canonical_no_op"
    return metrics


def evaluate_sar_condition(model, loader, device, args, optimizer):
    model.eval()
    area_intersect = torch.zeros(args.num_classes, device=device)
    area_pred = torch.zeros(args.num_classes, device=device)
    area_label = torch.zeros(args.num_classes, device=device)
    loss_sum = 0.0
    loss_count = 0

    pbar = tqdm(loader, desc="SAR pseudo CE", leave=False)
    for batch_idx, (images, masks) in enumerate(pbar, start=1):
        if args.max_batches > 0 and batch_idx > args.max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if args.eval_mode == "slide":
            logits, batch_loss_sum, batch_loss_count, _ = sliding_window_tta_predict(
                model,
                images,
                args,
                optimizer,
            )
            loss_sum += batch_loss_sum
            loss_count += batch_loss_count
            last_loss = batch_loss_sum / max(1, batch_loss_count)
        else:
            model.eval()
            with torch.no_grad():
                logits = model(images)
            loss = None
            for _ in range(args.adapt_steps):
                loss, _, _ = forward_and_adapt_sar(
                    model,
                    images,
                    optimizer,
                    args.sar_margin_e0,
                    args.ignore_index,
                    teacher_logits=logits,
                )
            last_loss = loss.detach().item() if loss is not None else 0.0
            if loss is not None:
                loss_sum += last_loss
                loss_count += 1

        batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
            logits,
            masks,
            args.num_classes,
            args.ignore_index,
        )
        area_intersect += batch_intersect
        area_pred += batch_pred
        area_label += batch_label

        pbar.set_postfix(ce=f"{last_loss:.4f}")

    metrics = finalize_metrics(area_intersect, area_pred, area_label)
    metrics["sar_pseudo_ce"] = loss_sum / max(1, loss_count)
    metrics["sar_margin_e0"] = args.sar_margin_e0
    return metrics


def evaluate_spa_condition(model, loader, device, args, optimizer):
    model.eval()
    area_intersect = torch.zeros(args.num_classes, device=device)
    area_pred = torch.zeros(args.num_classes, device=device)
    area_label = torch.zeros(args.num_classes, device=device)
    diagnostics = empty_spa_diagnostics()

    pbar = tqdm(loader, desc="SPA consistency", leave=False)
    for batch_idx, (images, masks) in enumerate(pbar, start=1):
        if args.max_batches > 0 and batch_idx > args.max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if args.eval_mode == "slide":
            logits, _, _, batch_diagnostics = sliding_window_tta_predict(
                model,
                images,
                args,
                optimizer,
            )
            merge_spa_diagnostics(diagnostics, batch_diagnostics)
        else:
            model.eval()
            with torch.no_grad():
                logits = model(images)
            for _ in range(args.adapt_steps):
                _, step_diagnostics = forward_and_adapt_spa(
                    model,
                    images,
                    optimizer,
                    alpha=args.spa_alpha,
                    mask_ratio=args.spa_mask_ratio,
                    gamma=args.spa_gamma,
                    confidence_threshold=args.spa_confidence_threshold,
                    teacher_logits=logits,
                )
                merge_spa_diagnostics(diagnostics, step_diagnostics)

        batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
            logits,
            masks,
            args.num_classes,
            args.ignore_index,
        )
        area_intersect += batch_intersect
        area_pred += batch_pred
        area_label += batch_label
        mean_loss = diagnostics["loss_sum"] / max(1, diagnostics["update_steps"])
        pbar.set_postfix(loss=f"{mean_loss:.4f}")

    metrics = finalize_metrics(area_intersect, area_pred, area_label)
    metrics["spa_loss"] = diagnostics["loss_sum"] / max(1, diagnostics["update_steps"])
    metrics["spa_diagnostics"] = diagnostics
    metrics["spa_empty_selection_policy"] = "canonical_no_op"
    return metrics


def segmentation_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float):
    student = student_logits / temperature
    teacher = teacher_logits.detach() / temperature
    pixel_kl = torch.nn.functional.kl_div(
        student.log_softmax(dim=1),
        teacher.softmax(dim=1),
        reduction="none",
    ).sum(dim=1)
    return pixel_kl.mean() * (temperature**2)


@torch.enable_grad()
# Equation (4). A one-hot pixel anchor makes the forward KL a cross-entropy.
def forward_and_adapt_consistency(
    model,
    images,
    optimizer,
    temperature: float,
    loss_name: str,
    ignore_index: int,
    teacher_logits: torch.Tensor = None,
    pseudo_labels: torch.Tensor = None,
):
    if teacher_logits is None:
        with torch.no_grad():
            model.eval()
            teacher_logits = model(images)
    else:
        teacher_logits = teacher_logits.detach()

    if loss_name == "hard_ce" and pseudo_labels is None:
        pseudo_labels = prepare_pseudo_labels(teacher_logits, ignore_index)

    model.train()
    set_batchnorm_eval(model)
    student_logits = model(images)
    if loss_name == "soft_kl":
        loss = segmentation_kl_loss(student_logits, teacher_logits, temperature)
    elif loss_name == "hard_ce":
        loss = segmentation_pseudo_ce_loss(student_logits, pseudo_labels, ignore_index)
    else:
        raise ValueError(f"Unknown consistency loss: {loss_name}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return teacher_logits.detach(), loss.detach()


@torch.no_grad()
def predict_eval_logits(model, images):
    model.eval()
    return model(images)


def evaluate_consistency_condition(model, loader, device, args, optimizer):
    model.eval()
    area_intersect = torch.zeros(args.num_classes, device=device)
    area_pred = torch.zeros(args.num_classes, device=device)
    area_label = torch.zeros(args.num_classes, device=device)
    loss_sum = 0.0
    loss_count = 0

    pbar = tqdm(loader, desc=f"Consistency {args.consistency_loss}", leave=False)
    for batch_idx, (images, masks) in enumerate(pbar, start=1):
        if args.max_batches > 0 and batch_idx > args.max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if args.eval_mode == "slide":
            teacher_logits, batch_loss_sum, batch_loss_count, _ = sliding_window_tta_predict(
                model,
                images,
                args,
                optimizer,
            )
            loss_sum += batch_loss_sum
            loss_count += batch_loss_count
            last_loss = batch_loss_sum / max(1, batch_loss_count)
        else:
            teacher_logits = predict_eval_logits(model, images)
            pseudo_labels = None
            if args.consistency_loss == "hard_ce":
                pseudo_labels = prepare_pseudo_labels(
                    teacher_logits,
                    args.ignore_index,
                    entropy_threshold=args.pseudo_entropy_threshold,
                )
            loss = None
            for _ in range(args.adapt_steps):
                _, loss = forward_and_adapt_consistency(
                    model,
                    images,
                    optimizer,
                    args.consistency_temperature,
                    args.consistency_loss,
                    args.ignore_index,
                    teacher_logits=teacher_logits,
                    pseudo_labels=pseudo_labels,
                )
            last_loss = loss.item() if loss is not None else 0.0
            if loss is not None:
                loss_sum += last_loss
                loss_count += 1

        batch_intersect, batch_pred, batch_label = segmentation_metrics_from_logits(
            teacher_logits,
            masks,
            args.num_classes,
            args.ignore_index,
        )
        area_intersect += batch_intersect
        area_pred += batch_pred
        area_label += batch_label

        pbar.set_postfix(loss=f"{last_loss:.4f}")

    metrics = finalize_metrics(area_intersect, area_pred, area_label)
    metrics["consistency_loss"] = loss_sum / max(1, loss_count)
    metrics["consistency_loss_name"] = args.consistency_loss
    return metrics


def evaluate_condition(model, loader, device, args, optimizer=None, eata_fishers=None):
    if args.method == "no_adapt":
        return evaluate(
            model,
            loader,
            device,
            args.num_classes,
            args.ignore_index,
            max_batches=args.max_batches,
            eval_mode=args.eval_mode,
            crop_size=tuple(args.eval_size),
            stride=tuple(args.eval_stride),
        )
    if args.method == "tent":
        if optimizer is None:
            raise ValueError("TENT requires an optimizer")
        return evaluate_tent_condition(model, loader, device, args, optimizer)
    if args.method in ("eata", "eata_fisher"):
        if optimizer is None:
            raise ValueError("EATA requires an optimizer")
        return evaluate_eata_condition(model, loader, device, args, optimizer, fishers=eata_fishers)
    if args.method == "sar":
        if optimizer is None:
            raise ValueError("SAR requires an optimizer")
        return evaluate_sar_condition(model, loader, device, args, optimizer)
    if args.method == "spa":
        if optimizer is None:
            raise ValueError("SPA requires an optimizer")
        return evaluate_spa_condition(model, loader, device, args, optimizer)
    if args.method in ("consistency", "eata-c"):
        if optimizer is None:
            raise ValueError("consistency requires an optimizer")
        return evaluate_consistency_condition(model, loader, device, args, optimizer)
    raise ValueError(f"Unknown method: {args.method}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate/TTA DINOv3 semantic segmentation.")
    parser.add_argument(
        "--checkpoint", required=True, help="checkpoint from tasks.segmentation.train_source"
    )
    parser.add_argument(
        "--method",
        default="consistency",
        choices=["no_adapt", "tent", "eata", "eata_fisher", "sar", "spa", "consistency", "eata-c"],
    )
    parser.add_argument(
        "--dataset",
        default="acdc",
        choices=[
            "acdc",
            "foggy_zurich",
            "cityscapes_c",
            "bdd100k",
            "wilddash2",
            "nighttime_driving",
            "dark_zurich_kaggle",
        ],
    )
    parser.add_argument("--acdc-root", default=DATASET_DEFAULT_ROOTS["acdc"])
    parser.add_argument("--acdc-split", default="train", choices=["train", "val"])
    parser.add_argument("--foggy-zurich-root", default=DATASET_DEFAULT_ROOTS["foggy_zurich"])
    parser.add_argument("--cityscapes-c-root", default=DATASET_DEFAULT_ROOTS["cityscapes_c"])
    parser.add_argument("--cityscapes-c-severity", type=int, default=5)
    parser.add_argument("--cityscapes-c-split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--bdd100k-root", default=DATASET_DEFAULT_ROOTS["bdd100k"])
    parser.add_argument("--bdd100k-split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--wilddash2-root", default=DATASET_DEFAULT_ROOTS["wilddash2"])
    parser.add_argument(
        "--wilddash2-split", default="validation", choices=["train", "training", "val", "validation", "all"]
    )
    parser.add_argument("--nighttime-driving-root", default=DATASET_DEFAULT_ROOTS["nighttime_driving"])
    parser.add_argument("--nighttime-driving-split", default="test", choices=["test"])
    parser.add_argument("--dark-zurich-kaggle-root", default=DATASET_DEFAULT_ROOTS["dark_zurich_kaggle"])
    parser.add_argument("--conditions", default="fog,night,rain,snow")
    parser.add_argument("--output-dir", default="outputs/segmentation_tta")
    parser.add_argument("--eval-mode", default="slide", choices=["slide", "resize"])
    parser.add_argument("--eval-size", nargs=2, type=int, default=[512, 512], metavar=("H", "W"))
    parser.add_argument("--eval-stride", nargs=2, type=int, default=None, metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--dinov3-repo", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument(
        "--drop-path-rate",
        type=float,
        default=0.0,
        help="drop path used while constructing the eval model; set -1 to reuse checkpoint args",
    )
    parser.add_argument(
        "--backbone-out-layers", default=None, choices=[None, "last", "four_last", "four_even"]
    )
    parser.add_argument("--head-type", default=None, choices=["linear_bn", "mlp_gn"])
    parser.add_argument(
        "--head-dropout",
        type=float,
        default=-1.0,
        help="head dropout used while constructing the eval model; default reuses checkpoint args",
    )
    parser.add_argument("--head-hidden-channels", type=int, default=None)
    parser.add_argument("--head-norm-groups", type=int, default=None)
    parser.add_argument("--tent-lr", type=float, default=7.5e-6)
    parser.add_argument("--tent-betas", nargs=2, type=float, default=[0.9, 0.999])
    parser.add_argument("--eata-lr", type=float, default=7.5e-6)
    parser.add_argument("--eata-betas", nargs=2, type=float, default=[0.9, 0.999])
    parser.add_argument("--eata-margin-e0", type=float, default=-1.0)
    parser.add_argument("--eata-d-margin", type=float, default=0.05)
    parser.add_argument("--eata-fisher-path", default=None)
    parser.add_argument("--eata-fisher-alpha", type=float, default=2000.0)
    parser.add_argument("--eata-momentum", type=float, default=0.9)
    parser.add_argument("--sar-lr", type=float, default=7.5e-6)
    parser.add_argument("--sar-momentum", type=float, default=0.9)
    parser.add_argument("--sar-rho", type=float, default=0.05)
    parser.add_argument("--sar-adaptive", action="store_true")
    parser.add_argument("--sar-margin-e0", type=float, default=0.1 * math.log(19))
    parser.add_argument("--spa-lr", type=float, default=1e-4)
    parser.add_argument("--spa-betas", nargs=2, type=float, default=[0.9, 0.999])
    parser.add_argument("--spa-alpha", type=float, default=0.2)
    parser.add_argument("--spa-mask-ratio", type=float, default=0.2)
    parser.add_argument("--spa-gamma", type=float, default=0.1)
    parser.add_argument("--spa-confidence-threshold", type=float, default=0.2)
    parser.add_argument("--consistency-lr", type=float, default=1.5625e-4)
    parser.add_argument("--consistency-momentum", type=float, default=0.9)
    parser.add_argument(
        "--consistency-independent-drop-path",
        action="store_true",
        help="use independent Bernoulli sample drop so stochastic depth remains active at batch size one",
    )
    parser.add_argument(
        "--consistency-loss",
        default="soft_kl",
        choices=["soft_kl", "hard_ce"],
        help="soft_kl is dropout-KL consistency; hard_ce is a pseudo-label CE ablation",
    )
    parser.add_argument("--consistency-temperature", type=float, default=1.0)
    parser.add_argument(
        "--pseudo-entropy-threshold",
        type=float,
        default=-1.0,
        help="if >0, ignore pixels whose teacher entropy is above this threshold",
    )
    parser.add_argument("--adapt-steps", type=int, default=1)
    parser.add_argument("--revisits", type=int, default=1)
    parser.add_argument(
        "--reset-each-condition",
        action="store_true",
        help="restore checkpoint weights before each condition/revisit",
    )
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.eval_size[0] % 16 != 0 or args.eval_size[1] % 16 != 0:
        print(
            "Warning: --eval-size is not divisible by 16. "
            "This is expected for some non-DINOv3 VFMs such as DINOv2 ViT-B/14."
        )
    if args.eval_stride is None:
        args.eval_stride = [max(1, args.eval_size[0] * 3 // 4), max(1, args.eval_size[1] * 3 // 4)]
    if args.eval_mode == "slide" and args.batch_size != 1:
        raise ValueError("--batch-size must be 1 when --eval-mode=slide")
    if args.adapt_steps <= 0:
        raise ValueError("--adapt-steps must be positive")
    if args.method == "eata_fisher" and not args.eata_fisher_path:
        raise ValueError("--eata-fisher-path is required for --method eata_fisher")
    if args.eata_fisher_alpha < 0:
        raise ValueError("--eata-fisher-alpha must be non-negative")
    if (
        args.method in ("consistency", "eata-c")
        and args.batch_size == 1
        and args.drop_path_rate > 0
        and not args.consistency_independent_drop_path
    ):
        raise ValueError(
            "DINOv3 fixed-count sample drop is inactive at batch size one. "
            "Use --consistency-independent-drop-path for segmentation consistency TTA."
        )
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(
        f"Eval mode: {args.eval_mode} | size: {tuple(args.eval_size)} | stride: {tuple(args.eval_stride)}"
    )
    print(f"TTA loss: method={args.method} | consistency_loss={args.consistency_loss}")
    if args.pseudo_entropy_threshold > 0:
        print(f"Pseudo-label entropy threshold: {args.pseudo_entropy_threshold}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model, resolved_model = load_model(args, checkpoint)
    args.num_classes = int(resolved_model["num_classes"])
    model = model.to(device)
    initial_state = None
    if args.reset_each_condition:
        initial_state = copy.deepcopy(model.state_dict())

    tent_params = None
    tent_param_names = None
    eata_param_names = None
    eata_fishers = None
    eata_fisher_metadata = None
    sar_param_names = None
    spa_param_names = None
    consistency_param_names = None
    optimizer = None
    if args.eata_margin_e0 < 0:
        args.eata_margin_e0 = 0.4 * math.log(args.num_classes)
    if args.method == "tent":
        tent_params, tent_param_names = collect_tent_params(model)
        optimizer = torch.optim.Adam(tent_params, lr=args.tent_lr, betas=tuple(args.tent_betas))
        print(f"TENT trainable tensors: {len(tent_params)}")
        print(
            "TENT params preview:",
            ", ".join(tent_param_names[:12]) + (" ..." if len(tent_param_names) > 12 else ""),
        )
    elif args.method in ("eata", "eata_fisher"):
        eata_params, eata_param_names = collect_eata_params(model)
        if args.method == "eata_fisher":
            eata_fishers, eata_fisher_metadata = load_eata_fisher(
                Path(args.eata_fisher_path),
                model,
                eata_param_names,
                expected_source_checkpoint=Path(args.checkpoint),
            )
            optimizer = torch.optim.SGD(eata_params, lr=args.eata_lr, momentum=args.eata_momentum)
            print(
                f"Fisher-EATA trainable tensors: {len(eata_params)} | margin={args.eata_margin_e0:.6f} "
                f"| alpha={args.eata_fisher_alpha:g} | optimizer=SGD(momentum={args.eata_momentum:g})"
            )
        else:
            optimizer = torch.optim.Adam(eata_params, lr=args.eata_lr, betas=tuple(args.eata_betas))
            print(f"EATA trainable tensors: {len(eata_params)} | margin={args.eata_margin_e0:.6f}")
        print(
            "EATA params preview:",
            ", ".join(eata_param_names[:12]) + (" ..." if len(eata_param_names) > 12 else ""),
        )
    elif args.method == "sar":
        sar_params, sar_param_names = collect_sar_params(model)
        optimizer = SAM(
            sar_params,
            torch.optim.Adam,
            lr=args.sar_lr,
            betas=(args.sar_momentum, 0.999),
            rho=args.sar_rho,
            adaptive=args.sar_adaptive,
        )
        print(f"SAR trainable tensors: {len(sar_params)}")
        print(
            "SAR params preview:",
            ", ".join(sar_param_names[:12]) + (" ..." if len(sar_param_names) > 12 else ""),
        )
    elif args.method == "spa":
        spa_params, spa_param_names = collect_spa_params(model)
        optimizer = torch.optim.Adam(spa_params, lr=args.spa_lr, betas=tuple(args.spa_betas))
        print(
            f"SPA trainable tensors: {len(spa_params)} | lr={args.spa_lr:g} | "
            f"alpha={args.spa_alpha:g} | mask={args.spa_mask_ratio:g} | gamma={args.spa_gamma:g}"
        )
        print(
            "SPA params preview:",
            ", ".join(spa_param_names[:12]) + (" ..." if len(spa_param_names) > 12 else ""),
        )
    elif args.method in ("consistency", "eata-c"):
        consistency_params, consistency_param_names = collect_consistency_params(
            model,
            independent_drop_path=args.consistency_independent_drop_path,
        )
        optimizer = torch.optim.SGD(
            consistency_params,
            lr=args.consistency_lr,
            momentum=args.consistency_momentum,
        )
        print(f"Consistency trainable tensors: {len(consistency_params)}")
        print(
            "Consistency params preview:",
            ", ".join(consistency_param_names[:12]) + (" ..." if len(consistency_param_names) > 12 else ""),
        )
    else:
        model.eval()

    if args.dataset == "acdc":
        conditions = resolve_conditions(args.conditions)
    elif args.dataset == "cityscapes_c":
        conditions = resolve_cityscapes_c_corruptions(args.conditions)
    elif args.dataset == "bdd100k":
        conditions = ["bdd100k"]
    elif args.dataset == "wilddash2":
        conditions = ["wilddash2"]
    elif args.dataset == "nighttime_driving":
        conditions = ["night"]
    elif args.dataset == "dark_zurich_kaggle":
        conditions = ["night"]
    else:
        conditions = ["foggy_zurich"]
    all_results = []
    for revisit in range(args.revisits):
        print(f"=== Revisit {revisit + 1}/{args.revisits} ===")
        for condition in conditions:
            if initial_state is not None:
                model.load_state_dict(initial_state, strict=True)
                if args.method == "tent":
                    tent_params, _ = collect_tent_params(model)
                    optimizer = torch.optim.Adam(tent_params, lr=args.tent_lr, betas=tuple(args.tent_betas))
                elif args.method in ("eata", "eata_fisher"):
                    eata_params, _ = collect_eata_params(model)
                    if args.method == "eata_fisher":
                        optimizer = torch.optim.SGD(
                            eata_params,
                            lr=args.eata_lr,
                            momentum=args.eata_momentum,
                        )
                    else:
                        optimizer = torch.optim.Adam(
                            eata_params, lr=args.eata_lr, betas=tuple(args.eata_betas)
                        )
                elif args.method == "sar":
                    sar_params, _ = collect_sar_params(model)
                    optimizer = SAM(
                        sar_params,
                        torch.optim.Adam,
                        lr=args.sar_lr,
                        betas=(args.sar_momentum, 0.999),
                        rho=args.sar_rho,
                        adaptive=args.sar_adaptive,
                    )
                elif args.method == "spa":
                    spa_params, _ = collect_spa_params(model)
                    optimizer = torch.optim.Adam(
                        spa_params,
                        lr=args.spa_lr,
                        betas=tuple(args.spa_betas),
                    )
                elif args.method in ("consistency", "eata-c"):
                    consistency_params, _ = collect_consistency_params(
                        model,
                        independent_drop_path=args.consistency_independent_drop_path,
                    )
                    optimizer = torch.optim.SGD(
                        consistency_params,
                        lr=args.consistency_lr,
                        momentum=args.consistency_momentum,
                    )

            dataset, loader = make_segmentation_loader(args, condition)
            if args.dataset == "acdc":
                split = args.acdc_split
            elif args.dataset == "cityscapes_c":
                split = args.cityscapes_c_split
            elif args.dataset == "bdd100k":
                split = args.bdd100k_split
            elif args.dataset == "wilddash2":
                split = args.wilddash2_split
            elif args.dataset == "nighttime_driving":
                split = args.nighttime_driving_split
            elif args.dataset == "dark_zurich_kaggle":
                split = "test"
            else:
                split = "test"
            print(
                f"Dataset: {args.dataset} | condition: {condition} | "
                f"samples={len(dataset):,} | split={split}"
            )
            metrics = evaluate_condition(
                model,
                loader,
                device,
                args,
                optimizer,
                eata_fishers=eata_fishers,
            )
            record = {
                "revisit": revisit + 1,
                "condition": condition,
                "samples": len(dataset),
                "method": args.method,
                "metrics": metrics,
            }
            all_results.append(record)
            msg = f"{condition}: mIoU {metrics['mIoU']:.2f} | pixel_acc {metrics['pixel_acc']:.2f}"
            if "tent_entropy" in metrics:
                msg += f" | tent_entropy {metrics['tent_entropy']:.4f}"
            if "tent_pseudo_ce" in metrics:
                msg += f" | tent_pseudo_ce {metrics['tent_pseudo_ce']:.4f}"
            if "eata_entropy" in metrics:
                msg += f" | eata_entropy {metrics['eata_entropy']:.4f}"
            if "sar_pseudo_ce" in metrics:
                msg += f" | sar_pseudo_ce {metrics['sar_pseudo_ce']:.4f}"
            if "spa_loss" in metrics:
                msg += f" | spa_loss {metrics['spa_loss']:.4f}"
            if "consistency_kl" in metrics:
                msg += f" | consistency_kl {metrics['consistency_kl']:.4f}"
            if "consistency_loss" in metrics:
                msg += f" | consistency_{metrics.get('consistency_loss_name', 'loss')} {metrics['consistency_loss']:.4f}"
            print(msg)

    final_revisit = args.revisits
    final_records = [record for record in all_results if record["revisit"] == final_revisit]
    mean_miou = sum(record["metrics"]["mIoU"] for record in final_records) / max(1, len(final_records))
    mean_pixel_acc = sum(record["metrics"]["pixel_acc"] for record in final_records) / max(
        1, len(final_records)
    )
    summary = {
        "args": vars(args),
        "checkpoint": args.checkpoint,
        "resolved_model": resolved_model,
        "tent_param_names": tent_param_names,
        "eata_param_names": eata_param_names,
        "eata_fisher_metadata": eata_fisher_metadata,
        "sar_param_names": sar_param_names,
        "spa_param_names": spa_param_names,
        "spa_protocol": {
            "paper_section": "image_segmentation",
            "alpha": args.spa_alpha,
            "mask_ratio": args.spa_mask_ratio,
            "gamma": args.spa_gamma,
            "confidence_threshold": args.spa_confidence_threshold,
            "optimizer": "Adam",
            "lr": args.spa_lr,
            "prediction_timing": "pre_update",
            "empty_selection": "canonical_no_op",
        }
        if args.method == "spa"
        else None,
        "consistency_param_names": consistency_param_names,
        "records": all_results,
        "final_revisit": {
            "mean_mIoU": mean_miou,
            "mean_pixel_acc": mean_pixel_acc,
        },
    }
    output_path = os.path.join(args.output_dir, f"tta_{args.method}_results.json")
    write_json(output_path, summary)
    print(f"Final revisit mean mIoU: {mean_miou:.2f}")
    print(f"Final revisit mean pixel_acc: {mean_pixel_acc:.2f}")
    print(f"Saved results: {output_path}")


if __name__ == "__main__":
    main()
