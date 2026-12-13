"""Checkpoint-bound Fisher utilities for semantic-segmentation EATA."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

SCHEMA_VERSION = 1
FISHER_OBJECTIVE = "task_native_segmentation_pixel_pseudo_ce"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_eata_fisher(
    path: Path,
    model: nn.Module,
    param_names: list[str],
    *,
    expected_source_checkpoint: Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Segmentation EATA Fisher artifact not found: {path}")
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported segmentation Fisher schema: {artifact.get('schema_version')}")
    if artifact.get("objective") != FISHER_OBJECTIVE:
        raise RuntimeError(f"Unexpected segmentation Fisher objective: {artifact.get('objective')!r}")

    stored_checkpoint = Path(str(artifact.get("source_checkpoint", ""))).resolve()
    expected_checkpoint = expected_source_checkpoint.resolve()
    if stored_checkpoint != expected_checkpoint:
        raise RuntimeError(
            f"Fisher source checkpoint mismatch: artifact={stored_checkpoint} expected={expected_checkpoint}"
        )
    expected_sha256 = sha256_file(expected_checkpoint)
    if artifact.get("source_checkpoint_sha256") != expected_sha256:
        raise RuntimeError("Fisher source checkpoint SHA256 does not match the requested checkpoint")

    entries = artifact.get("entries")
    if not isinstance(entries, dict):
        raise RuntimeError("Segmentation Fisher artifact has no entries dictionary")
    expected_names = set(param_names)
    actual_names = set(entries)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise RuntimeError(f"Fisher parameter mismatch: missing={missing[:5]} extra={extra[:5]}")

    model_params = dict(model.named_parameters())
    loaded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    max_reference_delta = 0.0
    positive_values = 0
    for name in param_names:
        if name not in model_params:
            raise RuntimeError(f"Fisher parameter is absent from model: {name}")
        entry = entries[name]
        fisher = entry["fisher"].float()
        reference = entry["reference"].float()
        param = model_params[name]
        if fisher.shape != param.shape or reference.shape != param.shape:
            raise RuntimeError(
                f"Fisher shape mismatch for {name}: fisher={tuple(fisher.shape)} "
                f"reference={tuple(reference.shape)} param={tuple(param.shape)}"
            )
        if not torch.isfinite(fisher).all() or bool((fisher < 0).any()):
            raise RuntimeError(f"Invalid Fisher values for {name}")
        positive_values += int((fisher > 0).sum().item())
        delta = float((param.detach().float().cpu() - reference).abs().max().item())
        max_reference_delta = max(max_reference_delta, delta)
        loaded[name] = (
            fisher.to(device=param.device, non_blocking=True),
            reference.to(device=param.device, non_blocking=True),
        )
    if positive_values == 0:
        raise RuntimeError("Segmentation Fisher is zero for every adaptation parameter")
    if max_reference_delta > 1e-5:
        raise RuntimeError(
            f"Fisher reference does not match loaded source model: max_delta={max_reference_delta}"
        )

    metadata = {key: value for key, value in artifact.items() if key != "entries"}
    metadata["artifact_path"] = str(path.resolve())
    metadata["max_reference_delta"] = max_reference_delta
    return loaded, metadata


def ewc_loss(
    model: nn.Module,
    fishers: dict[str, tuple[torch.Tensor, torch.Tensor]],
    alpha: float,
) -> torch.Tensor:
    model_params = dict(model.named_parameters())
    terms = []
    for name, (fisher, reference) in fishers.items():
        param = model_params[name]
        terms.append((fisher * (param.float() - reference).square()).sum())
    if not terms:
        raise RuntimeError("Cannot compute EWC loss with an empty segmentation Fisher")
    return float(alpha) * torch.stack(terms).sum()
