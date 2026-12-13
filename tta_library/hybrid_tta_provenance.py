"""Shared immutable identity and code-provenance helpers for SEG_HYBRID_TTA."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "seg_hybrid_tta_v2"

# Each digest binds the ordered stream of dataset-relative image IDs.
EXPECTED_STREAM_SAMPLE_IDS_SHA256 = {
    "acdc_fog_first10": "ba932eb7463d5ed594fd5cb541635ad5b001fc93938f5c5ab967727f3cc86239",
    "acdc_fog_first100": "330bbd40a88dc3b19f731731975b99255d4b6898f1956a73c03930b0550369b3",
    "acdc_train_fog_night_rain_snow": "f1103f5300e5df90bc86cf35424b8a59062cecb9f484512387fc75311b891f96",
    "cityscapes_c_s5_val_all15": "b846acf73c54468c10c13279bb3b7773c0000db17e9facbee196d0c7c3f2a8fb",
    "wilddash2_validation": "71efa9091b330058487973522983cadeddadda3c84b7bd2bc152b1850d8d1066",
}

# Track the implementation and data loading code used by each run.
CODE_DEPENDENCIES = (
    "tta_library/hybrid_tta_provenance.py",
    "tta_library/hybrid_tta.py",
    "tasks/cli.py",
    "tasks/segmentation/eval_hybrid_tta.py",
    "tasks/segmentation/eval_tta.py",
    "tasks/segmentation/train_source.py",
    "tasks/segmentation/eata_fisher.py",
    "tta_library/spa.py",
    "models/vfm_segmentation.py",
    "models/vfm_classifier.py",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def capture_code_provenance(root: Path = ROOT) -> dict[str, Any]:
    files: dict[str, str] = {}
    bundle = hashlib.sha256()
    for relative in CODE_DEPENDENCIES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Hybrid-TTA code dependency is missing: {path}")
        fingerprint = sha256_file(path)
        files[relative] = fingerprint
        bundle.update(relative.encode("utf-8"))
        bundle.update(b"\0")
        bundle.update(fingerprint.encode("ascii"))
        bundle.update(b"\n")
    dinov3_root = root / "external" / "dinov3"
    external_files: dict[str, str] = {}
    for path in sorted(dinov3_root.rglob("*.py")):
        relative = str(path.relative_to(dinov3_root))
        fingerprint = sha256_file(path)
        external_files[relative] = fingerprint
        bundle.update(b"dinov3\0")
        bundle.update(relative.encode("utf-8"))
        bundle.update(b"\0")
        bundle.update(fingerprint.encode("ascii"))
        bundle.update(b"\n")
    runtime = {
        "python": sys.version,
        "torch": importlib.metadata.version("torch"),
        "timm": importlib.metadata.version("timm"),
        "numpy": importlib.metadata.version("numpy"),
        "Pillow": importlib.metadata.version("Pillow"),
    }
    for name, version in sorted(runtime.items()):
        bundle.update(b"runtime\0")
        bundle.update(name.encode("utf-8"))
        bundle.update(b"\0")
        bundle.update(version.encode("utf-8"))
        bundle.update(b"\n")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "bundle_sha256": bundle.hexdigest(),
        "files": files,
        "external_code": {
            "dinov3_root": str(dinov3_root),
            "dinov3_python_files": external_files,
        },
        "runtime": runtime,
    }


def canonical_lr(value: float) -> str:
    return f"{value:.12g}"


def dataset_cell(*, phase: str, dataset: str) -> str:
    if phase in ("selection", "smoke100"):
        return "acdc_fog_first100"
    if phase in ("parity", "smoke10"):
        return "acdc_fog_first10"
    if dataset == "cityscapes_c":
        return "cityscapes_c_s5_val_all15"
    if dataset == "acdc":
        return "acdc_train_fog_night_rain_snow"
    if dataset == "wilddash2":
        return "wilddash2_validation"
    raise ValueError(f"Unsupported Hybrid-TTA dataset: {dataset}")


def canonical_job_key(
    *,
    vfm: str,
    dataset: str,
    phase: str,
    learning_rate: float,
    seed: int,
) -> str:
    return "/".join(
        [
            "hybrid_tta",
            vfm,
            dataset_cell(phase=phase, dataset=dataset),
            f"lr={canonical_lr(learning_rate)}",
            f"seed={seed}",
            PROTOCOL_VERSION,
            phase,
        ]
    )


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip("-")


def canonical_run_id(
    *,
    vfm: str,
    dataset: str,
    phase: str,
    learning_rate: float,
    seed: int,
) -> str:
    key = canonical_job_key(
        vfm=vfm,
        dataset=dataset,
        phase=phase,
        learning_rate=learning_rate,
        seed=seed,
    )
    key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    cell = dataset_cell(phase=phase, dataset=dataset)
    return f"{_slug(phase)}-{_slug(vfm)}-{_slug(cell)}-lr{_slug(canonical_lr(learning_rate))}-{key_hash}"
