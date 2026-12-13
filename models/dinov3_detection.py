from __future__ import annotations

import math
import os
from collections import OrderedDict
from functools import partial
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torchvision.models.detection import RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetHead


def _resolve_group_count(channels: int, requested_groups: int) -> int:
    groups = min(max(1, requested_groups), channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class DinoV3DetectionBackbone(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        out_layer: str = "last",
        out_channels: int = 256,
        norm_groups: int = 32,
        feature_pyramid: bool = False,
        pyramid_style: str = "retinanet",
    ):
        super().__init__()
        self.body = backbone
        self.out_layer = out_layer
        self.out_channels = out_channels
        self.feature_pyramid = feature_pyramid
        self.pyramid_style = pyramid_style
        embed_dim = getattr(backbone, "embed_dim", 768)
        groups = _resolve_group_count(out_channels, norm_groups)
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )
        if self.feature_pyramid:
            if self.pyramid_style == "retinanet":
                self.p3 = nn.Sequential(
                    nn.ConvTranspose2d(out_channels, out_channels, kernel_size=2, stride=2, bias=False),
                    nn.GroupNorm(groups, out_channels),
                    nn.GELU(),
                )
                self.p5 = self._downsample_block(out_channels, groups)
                self.p6 = self._downsample_block(out_channels, groups)
                self.p7 = self._downsample_block(out_channels, groups)
            elif self.pyramid_style == "simple_p2p6":
                self.simple_p2 = self._simple_stage(embed_dim, out_channels, norm_groups, scale=4.0)
                self.simple_p3 = self._simple_stage(embed_dim, out_channels, norm_groups, scale=2.0)
                self.simple_p4 = self._simple_stage(embed_dim, out_channels, norm_groups, scale=1.0)
                self.simple_p5 = self._simple_stage(embed_dim, out_channels, norm_groups, scale=0.5)
                self.simple_p6 = self._downsample_block(out_channels, groups)
            else:
                raise ValueError(f"Unknown pyramid_style: {self.pyramid_style}")

    @staticmethod
    def _downsample_block(channels: int, groups: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )

    @staticmethod
    def _simple_stage(
        in_channels: int,
        out_channels: int,
        norm_groups: int,
        scale: float,
    ) -> nn.Sequential:
        layers: List[nn.Module] = []
        stage_channels = in_channels
        if scale == 4.0:
            mid_channels = max(out_channels, in_channels // 2)
            up_channels = max(out_channels, in_channels // 4)
            layers.extend(
                [
                    nn.ConvTranspose2d(in_channels, mid_channels, kernel_size=2, stride=2, bias=False),
                    nn.GroupNorm(_resolve_group_count(mid_channels, norm_groups), mid_channels),
                    nn.GELU(),
                    nn.ConvTranspose2d(mid_channels, up_channels, kernel_size=2, stride=2, bias=False),
                    nn.GroupNorm(_resolve_group_count(up_channels, norm_groups), up_channels),
                    nn.GELU(),
                ]
            )
            stage_channels = up_channels
        elif scale == 2.0:
            up_channels = max(out_channels, in_channels // 2)
            layers.extend(
                [
                    nn.ConvTranspose2d(in_channels, up_channels, kernel_size=2, stride=2, bias=False),
                    nn.GroupNorm(_resolve_group_count(up_channels, norm_groups), up_channels),
                    nn.GELU(),
                ]
            )
            stage_channels = up_channels
        elif scale == 1.0:
            pass
        elif scale == 0.5:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            raise ValueError(f"Unsupported simple pyramid scale: {scale}")

        out_groups = _resolve_group_count(out_channels, norm_groups)
        layers.extend(
            [
                nn.Conv2d(stage_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(out_groups, out_channels),
                nn.GELU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(out_groups, out_channels),
                nn.GELU(),
            ]
        )
        return nn.Sequential(*layers)

    def _out_index(self) -> int:
        n_blocks = getattr(self.body, "n_blocks", None)
        if n_blocks is None and hasattr(self.body, "blocks"):
            n_blocks = len(self.body.blocks)
        if n_blocks is None:
            raise AttributeError("Cannot infer number of DINOv3 backbone blocks")
        if self.out_layer == "last":
            return n_blocks - 1
        if self.out_layer.startswith("block"):
            return int(self.out_layer.replace("block", ""))
        raise ValueError(f"Unknown detection out_layer: {self.out_layer}")

    def forward(self, images: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        features = self.body.get_intermediate_layers(
            images,
            n=[self._out_index()],
            reshape=True,
            return_class_token=False,
            norm=True,
        )[0]
        p4 = self.proj(features)
        if not self.feature_pyramid:
            return OrderedDict([("0", p4)])
        if self.pyramid_style == "simple_p2p6":
            p2 = self.simple_p2(features)
            p3 = self.simple_p3(features)
            p4 = self.simple_p4(features)
            p5 = self.simple_p5(features)
            p6 = self.simple_p6(p5)
            return OrderedDict([("p2", p2), ("p3", p3), ("p4", p4), ("p5", p5), ("p6", p6)])
        p3 = self.p3(p4)
        p5 = self.p5(p4)
        p6 = self.p6(p5)
        p7 = self.p7(p6)
        return OrderedDict([("p3", p3), ("p4", p4), ("p5", p5), ("p6", p6), ("p7", p7)])


def build_retinanet_dinov3(
    dinov3_repo: str,
    model_name: str,
    weights: str,
    num_classes: int,
    drop_path_rate: float = 0.1,
    out_layer: str = "last",
    out_channels: int = 256,
    norm_groups: int = 32,
    feature_pyramid: bool = False,
    pyramid_style: str = "retinanet",
    min_size: int | Sequence[int] = 384,
    max_size: int = 1280,
    anchor_sizes: Sequence[int] = (32, 64, 128, 256, 512),
    anchor_ratios: Sequence[float] = (0.5, 1.0, 2.0, 3.0),
    anchor_scales_per_octave: int = 1,
    bbox_loss_type: str = "l1",
    score_thresh: float = 0.05,
    nms_thresh: float = 0.5,
    detections_per_img: int = 100,
    fg_iou_thresh: float = 0.5,
    bg_iou_thresh: float = 0.4,
    topk_candidates: int = 1000,
) -> RetinaNet:
    backbone = torch.hub.load(
        dinov3_repo,
        model_name,
        source="local",
        pretrained=not bool(os.getenv("FATE_PREPARED")),
        weights=weights,
        drop_path_rate=drop_path_rate,
    )
    detection_backbone = DinoV3DetectionBackbone(
        backbone,
        out_layer=out_layer,
        out_channels=out_channels,
        norm_groups=norm_groups,
        feature_pyramid=feature_pyramid,
        pyramid_style=pyramid_style,
    )

    def expand_anchor_sizes(base_size: int) -> Tuple[int, ...]:
        if anchor_scales_per_octave <= 1:
            return (int(base_size),)
        return tuple(
            int(round(float(base_size) * math.pow(2.0, scale_idx / float(anchor_scales_per_octave))))
            for scale_idx in range(anchor_scales_per_octave)
        )

    if feature_pyramid:
        if len(anchor_sizes) == 1:
            sizes = (expand_anchor_sizes(int(anchor_sizes[0])),) * 5
        else:
            sizes = tuple(expand_anchor_sizes(int(size)) for size in anchor_sizes)
        aspect_ratios = tuple(tuple(anchor_ratios) for _ in sizes)
    else:
        sizes = (tuple(anchor_sizes),)
        aspect_ratios = (tuple(anchor_ratios),)
    anchor_generator = AnchorGenerator(
        sizes=sizes,
        aspect_ratios=aspect_ratios,
    )
    num_anchors = anchor_generator.num_anchors_per_location()[0]
    norm_layer = partial(nn.GroupNorm, _resolve_group_count(out_channels, norm_groups))
    head = RetinaNetHead(
        out_channels,
        num_anchors,
        num_classes,
        norm_layer=norm_layer,
    )
    if bbox_loss_type not in {"l1", "smooth_l1", "giou", "diou", "ciou"}:
        raise ValueError(f"Unsupported RetinaNet bbox_loss_type: {bbox_loss_type}")
    head.regression_head._loss_type = bbox_loss_type
    model = RetinaNet(
        detection_backbone,
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        anchor_generator=anchor_generator,
        head=head,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        detections_per_img=detections_per_img,
        fg_iou_thresh=fg_iou_thresh,
        bg_iou_thresh=bg_iou_thresh,
        topk_candidates=topk_candidates,
    )
    return model


def detection_forward_with_logits(model: RetinaNet, images: List[torch.Tensor]):
    original_image_sizes: List[Tuple[int, int]] = []
    for image in images:
        original_image_sizes.append((int(image.shape[-2]), int(image.shape[-1])))

    image_list, _ = model.transform(images, None)
    features = model.backbone(image_list.tensors)
    if isinstance(features, torch.Tensor):
        features = OrderedDict([("0", features)])
    feature_list = list(features.values())
    head_outputs = model.head(feature_list)
    anchors = model.anchor_generator(image_list, feature_list)

    num_anchors_per_level = [feature.size(2) * feature.size(3) for feature in feature_list]
    total_locations = sum(num_anchors_per_level)
    anchors_per_location = head_outputs["cls_logits"].size(1) // total_locations
    num_anchors_per_level = [
        num_locations * anchors_per_location for num_locations in num_anchors_per_level
    ]

    split_head_outputs: Dict[str, List[torch.Tensor]] = {}
    for key, value in head_outputs.items():
        split_head_outputs[key] = list(value.split(num_anchors_per_level, dim=1))
    split_anchors = [list(anchor_set.split(num_anchors_per_level)) for anchor_set in anchors]

    detections = model.postprocess_detections(split_head_outputs, split_anchors, image_list.image_sizes)
    detections = model.transform.postprocess(detections, image_list.image_sizes, original_image_sizes)
    head_outputs = dict(head_outputs)
    head_outputs["_num_anchors_per_level"] = num_anchors_per_level
    return detections, head_outputs


def build_detection_checkpoint(
    model: nn.Module,
    args,
    metrics,
    epoch: int,
    global_step: int,
    best_map50: float,
    optimizer=None,
    scheduler=None,
    scaler=None,
):
    checkpoint = {
        "model": model.state_dict(),
        "args": vars(args),
        "metrics": metrics,
        "epoch": epoch,
        "global_step": global_step,
        "best_map50": best_map50,
        "best_score": best_map50,
        "best_metric": getattr(args, "best_metric", "mAP50"),
        "num_classes": args.num_classes,
        "classes": getattr(args, "classes", None),
    }
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
    return checkpoint


def load_retinanet_dinov3_from_checkpoint(args, checkpoint):
    ckpt_args = checkpoint.get("args", {})
    requested_feature_pyramid = getattr(args, "feature_pyramid", None)
    model = build_retinanet_dinov3(
        dinov3_repo=args.dinov3_repo or ckpt_args.get("dinov3_repo", "external/dinov3"),
        model_name=args.model_name or ckpt_args.get("model_name", "dinov3_vitb16"),
        weights=args.weights
        or ckpt_args.get(
            "weights",
            "checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
        ),
        num_classes=args.num_classes or checkpoint.get("num_classes", ckpt_args.get("num_classes", 3)),
        drop_path_rate=args.drop_path_rate
        if args.drop_path_rate >= 0
        else ckpt_args.get("drop_path_rate", 0.1),
        out_layer=args.out_layer or ckpt_args.get("out_layer", "last"),
        out_channels=args.out_channels or ckpt_args.get("out_channels", 256),
        norm_groups=args.norm_groups or ckpt_args.get("norm_groups", 32),
        feature_pyramid=ckpt_args.get("feature_pyramid", False)
        if requested_feature_pyramid is None
        else requested_feature_pyramid,
        pyramid_style=getattr(args, "pyramid_style", None) or ckpt_args.get("pyramid_style", "retinanet"),
        min_size=args.min_size or ckpt_args.get("min_size", 384),
        max_size=args.max_size or ckpt_args.get("max_size", 1280),
        anchor_sizes=args.anchor_sizes or ckpt_args.get("anchor_sizes", [32, 64, 128, 256, 512]),
        anchor_ratios=args.anchor_ratios or ckpt_args.get("anchor_ratios", [0.5, 1.0, 2.0, 3.0]),
        anchor_scales_per_octave=getattr(args, "anchor_scales_per_octave", None)
        or ckpt_args.get("anchor_scales_per_octave", 1),
        bbox_loss_type=getattr(args, "bbox_loss_type", None) or ckpt_args.get("bbox_loss_type", "l1"),
        score_thresh=args.score_thresh if args.score_thresh >= 0 else ckpt_args.get("score_thresh", 0.05),
        nms_thresh=args.nms_thresh if args.nms_thresh >= 0 else ckpt_args.get("nms_thresh", 0.5),
        detections_per_img=args.detections_per_img or ckpt_args.get("detections_per_img", 100),
        fg_iou_thresh=getattr(args, "fg_iou_thresh", None) or ckpt_args.get("fg_iou_thresh", 0.5),
        bg_iou_thresh=getattr(args, "bg_iou_thresh", None) or ckpt_args.get("bg_iou_thresh", 0.4),
        topk_candidates=getattr(args, "topk_candidates", None) or ckpt_args.get("topk_candidates", 1000),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return model
