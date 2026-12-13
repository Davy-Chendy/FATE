"""VFM-neutral RetinaNet adapters for COCO source detection training."""

from __future__ import annotations

import math
from collections import OrderedDict
from functools import partial
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torchvision.models.detection import RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetHead

from models.dinov3_detection import _resolve_group_count
from models.vfm_segmentation import VFMBackboneWithPatchFeatures, get_vfm_out_indices


class VFMDetectionBackbone(nn.Module):
    """Wrap ViT-like VFMs with the feature dict expected by torchvision RetinaNet."""

    def __init__(
        self,
        vfm_id: str,
        *,
        drop_path_rate: float,
        img_size: int,
        out_layer: str = "last",
        out_channels: int = 256,
        norm_groups: int = 32,
        feature_pyramid: bool = False,
        pyramid_style: str = "retinanet",
    ):
        super().__init__()
        self.body = VFMBackboneWithPatchFeatures(vfm_id, drop_path_rate=drop_path_rate, img_size=img_size)
        self.out_layer = out_layer
        self.out_channels = int(out_channels)
        self.feature_pyramid = bool(feature_pyramid)
        self.pyramid_style = pyramid_style
        self.out_indices = get_vfm_out_indices(self.body, self._layer_set(out_layer))
        embed_dim = int(self.body.embed_dim)
        groups = _resolve_group_count(self.out_channels, norm_groups)
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, self.out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, self.out_channels),
            nn.GELU(),
        )
        if self.feature_pyramid:
            if self.pyramid_style == "retinanet":
                self.p3 = nn.Sequential(
                    nn.ConvTranspose2d(
                        self.out_channels, self.out_channels, kernel_size=2, stride=2, bias=False
                    ),
                    nn.GroupNorm(groups, self.out_channels),
                    nn.GELU(),
                )
                self.p5 = self._downsample_block(self.out_channels, groups)
                self.p6 = self._downsample_block(self.out_channels, groups)
                self.p7 = self._downsample_block(self.out_channels, groups)
            elif self.pyramid_style == "simple_p2p6":
                self.simple_p2 = self._simple_stage(embed_dim, self.out_channels, norm_groups, scale=4.0)
                self.simple_p3 = self._simple_stage(embed_dim, self.out_channels, norm_groups, scale=2.0)
                self.simple_p4 = self._simple_stage(embed_dim, self.out_channels, norm_groups, scale=1.0)
                self.simple_p5 = self._simple_stage(embed_dim, self.out_channels, norm_groups, scale=0.5)
                self.simple_p6 = self._downsample_block(self.out_channels, groups)
            else:
                raise ValueError(f"Unknown pyramid_style: {self.pyramid_style}")

    @staticmethod
    def _layer_set(out_layer: str) -> str:
        if out_layer in {"last", "four_last", "four_even"}:
            return out_layer
        if out_layer.startswith("block"):
            return "last"
        raise ValueError(f"Unknown detection out_layer: {out_layer}")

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
        layers: list[nn.Module] = []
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

    def forward(self, images: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        features = self.body.forward_features_nchw(images, self.out_indices)[-1]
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


def _expand_anchor_sizes(base_size: int, anchor_scales_per_octave: int) -> Tuple[int, ...]:
    if anchor_scales_per_octave <= 1:
        return (int(base_size),)
    return tuple(
        int(round(float(base_size) * math.pow(2.0, scale_idx / float(anchor_scales_per_octave))))
        for scale_idx in range(anchor_scales_per_octave)
    )


def build_retinanet_vfm(
    *,
    vfm_id: str,
    num_classes: int,
    drop_path_rate: float = 0.1,
    out_layer: str = "last",
    out_channels: int = 256,
    norm_groups: int = 32,
    feature_pyramid: bool = False,
    pyramid_style: str = "retinanet",
    min_size: int | Sequence[int] = 384,
    max_size: int = 1280,
    size_divisible: int = 32,
    fixed_size: tuple[int, int] | None = None,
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
    if isinstance(min_size, Sequence) and not isinstance(min_size, (str, bytes)):
        img_size = int(max(min_size))
    else:
        img_size = int(min_size)
    if fixed_size is not None:
        img_size = int(max(fixed_size))
    detection_backbone = VFMDetectionBackbone(
        vfm_id,
        drop_path_rate=drop_path_rate,
        img_size=img_size,
        out_layer=out_layer,
        out_channels=out_channels,
        norm_groups=norm_groups,
        feature_pyramid=feature_pyramid,
        pyramid_style=pyramid_style,
    )
    if feature_pyramid:
        if len(anchor_sizes) == 1:
            sizes = (_expand_anchor_sizes(int(anchor_sizes[0]), anchor_scales_per_octave),) * 5
        else:
            sizes = tuple(
                _expand_anchor_sizes(int(size), anchor_scales_per_octave) for size in anchor_sizes
            )
        aspect_ratios = tuple(tuple(anchor_ratios) for _ in sizes)
    else:
        sizes = (tuple(anchor_sizes),)
        aspect_ratios = (tuple(anchor_ratios),)
    anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=aspect_ratios)
    num_anchors = anchor_generator.num_anchors_per_location()[0]
    norm_layer = partial(nn.GroupNorm, _resolve_group_count(out_channels, norm_groups))
    head = RetinaNetHead(out_channels, num_anchors, num_classes, norm_layer=norm_layer)
    if bbox_loss_type not in {"l1", "smooth_l1", "giou", "diou", "ciou"}:
        raise ValueError(f"Unsupported RetinaNet bbox_loss_type: {bbox_loss_type}")
    head.regression_head._loss_type = bbox_loss_type
    kwargs = {}
    kwargs["size_divisible"] = int(size_divisible)
    if fixed_size is not None:
        kwargs["fixed_size"] = tuple(int(item) for item in fixed_size)
    return RetinaNet(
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
        **kwargs,
    )
