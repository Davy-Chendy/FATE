"""Metric-depth forward bridges for the faithful MIC depth port.

The existing depth evaluators intentionally use different model construction and
autocast paths.  MIC consumes continuous metric depth, so this module keeps those
paths intact instead of forcing every checkpoint through a new common model API.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

MetricDepthForward = Callable[[nn.Module, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LoadedMICBackend:
    model: nn.Module
    forward_depth: MetricDepthForward
    name: str
    input_size: int | tuple[int, int]
    metadata: dict


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dinov3_runtime_fingerprint(repo: Path, backbone_weights: Path, *, config: Path | None = None) -> dict:
    """Fingerprint the DINOv3 implementation used for this run."""

    repo = repo.resolve(strict=True)
    source_root = repo / "dinov3"
    files = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".yml"}
    )
    tree_digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(repo).as_posix()
        size = path.stat().st_size
        total_bytes += size
        tree_digest.update(relative.encode("utf-8") + b"\0")
        tree_digest.update(str(size).encode("ascii") + b"\0")
        tree_digest.update(_sha256_file(path).encode("ascii") + b"\n")
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain=v1"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    weights = backbone_weights.resolve()
    result = {
        "repo": str(repo),
        "git_head": head,
        "git_status_porcelain_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
        "python_yaml_tree_sha256": tree_digest.hexdigest(),
        "python_yaml_file_count": len(files),
        "python_yaml_total_bytes": total_bytes,
        "backbone_weights": str(weights),
        "backbone_weights_sha256": _sha256_file(weights) if weights.is_file() else None,
    }
    if config is not None:
        config_path = config.resolve(strict=True)
        result.update(config=str(config_path), config_sha256=_sha256_file(config_path))
    return result


def generic_metric_depth(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Match the generic VFM evaluator's logits-to-metric-depth path exactly."""

    logits = model.forward_logits(images).float()
    return model.logits_to_depth(logits).float()


def dinov3_nyu_metric_depth(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Match the reference DINOv3 NYU evaluator, including its autocast context."""

    from tasks.depth.eval_tta_nyudepth2_c import forward_logits, logits_to_depth

    return logits_to_depth(model, forward_logits(model, images)).float()


def dinov3_kitti_metric_depth(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Match the reference DINOv3 KITTI evaluator, including its autocast context."""

    from tasks.depth.dinov3_kitti import forward_scores, scores_to_depth

    return scores_to_depth(model, forward_scores(model, images)).float()


def load_generic_backend(vfm: str, checkpoint: Path, device: str = "cuda") -> LoadedMICBackend:
    from tasks.depth.eval_vfm_tta import load_vfm_depth_model

    model, payload = load_vfm_depth_model(vfm, checkpoint, device)
    raw_size = payload.get("img_size", 448)
    if isinstance(raw_size, (list, tuple)):
        input_size: int | tuple[int, int] = tuple(int(value) for value in raw_size)
    else:
        input_size = int(raw_size)
    return LoadedMICBackend(
        model=model,
        forward_depth=generic_metric_depth,
        name="generic_vfm_metric_depth",
        input_size=input_size,
        metadata={
            "forward": "forward_logits().float() -> logits_to_depth().float()",
            "autocast": "none beyond the source model implementation",
        },
    )


def load_dinov3_nyu_backend(args: argparse.Namespace) -> LoadedMICBackend:
    from tasks.depth.eval_tta_nyudepth2_c import load_depther, setup_dinov3

    cfg = setup_dinov3(args)
    model = load_depther(args, cfg)
    config_path = args.config or (args.dinov3_repo / "dinov3/eval/depth/configs/config-nyu.yaml")
    return LoadedMICBackend(
        model=model,
        forward_depth=dinov3_nyu_metric_depth,
        name="dinov3_nyu_native_metric_depth",
        input_size=(480, 640),
        metadata={
            "forward": "existing NYU forward_logits -> logits_to_depth",
            "eval_mask": str(cfg.transforms.eval.eval_mask),
            "decoder_config": getattr(model, "_exploratory_decoder_config", None),
            "runtime_fingerprint": dinov3_runtime_fingerprint(
                args.dinov3_repo, args.backbone_weights, config=config_path
            ),
        },
    )


def load_dinov3_kitti_backend(args: argparse.Namespace) -> LoadedMICBackend:
    from tasks.depth.dinov3_kitti import build_depther

    model = build_depther(args)
    return LoadedMICBackend(
        model=model,
        forward_depth=dinov3_kitti_metric_depth,
        name="dinov3_kitti_metric_depth",
        input_size=(int(args.input_height), int(args.input_width)),
        metadata={
            "forward": "existing KITTI forward_scores -> scores_to_depth",
            "autocast_dtype": args.autocast_dtype,
            "decoder_config": getattr(model, "_exploratory_decoder_config", None),
            "runtime_fingerprint": dinov3_runtime_fingerprint(args.dinov3_repo, args.backbone_weights),
        },
    )
