"""Write the MIC result file first and record its digest in the completion manifest."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

SHA256_CHUNK_BYTES = 8 * 1024 * 1024
COMPLETION_SCHEMA_VERSION = "depth_mic_completion_v1"
COMPLETION_MARKER = "DEPTH_MIC_COMPLETE_V1"
MIC_IMPLEMENTATION_SOURCE_PATHS = (
    Path("tta_library/mic_depth.py"),
    Path("tasks/cli.py"),
    Path("tasks/depth/mic_backends.py"),
    Path("tasks/depth/mic_gpu.py"),
    Path("tasks/depth/mic_provenance.py"),
    Path("tasks/depth/eval_mic_nyuc.py"),
    Path("tasks/depth/eval_mic_kitti_c.py"),
    Path("tasks/depth/eval_tta_nyudepth2_c.py"),
    Path("tasks/depth/eval_vfm_tta.py"),
    Path("tasks/depth/eval_vfm_kitti_c_tta.py"),
    Path("tasks/depth/eval_dinov3_kitti_c_tta.py"),
    Path("tasks/depth/dinov3_kitti.py"),
    Path("models/vfm_classifier.py"),
    Path("models/vfm_segmentation.py"),
    Path("models/vfm_depth.py"),
    Path("tasks/segmentation/train_source.py"),
    Path("fate/recipes.py"),
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_JOB_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_COMPLETION_RESERVED_FIELDS = frozenset(
    {
        "schema_version",
        "status",
        "complete",
        "completion_marker",
        "job_key",
        "expected_sample_count",
        "sample_count",
        "result_jsonl_path",
        "result_jsonl_sha256",
    }
)


class ProvenanceError(RuntimeError):
    """Raised when an artifact does not match its locked provenance."""


@dataclass(frozen=True)
class FileFingerprint:
    """A verified file identity."""

    path: Path
    sha256: str
    size_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class CompletionValidation:
    """Validated completion metadata returned to a queue controller."""

    manifest_path: Path
    result_jsonl_path: Path
    job_key: str
    sample_count: int
    result_jsonl_sha256: str
    manifest: dict[str, Any]


def mic_implementation_fingerprints(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fingerprint every local source file that can affect a MIC result."""

    root = (
        Path(__file__).resolve().parents[2] if repo_root is None else Path(repo_root).resolve(strict=True)
    )
    fingerprints: dict[str, dict[str, Any]] = {}
    for relative in MIC_IMPLEMENTATION_SOURCE_PATHS:
        path = (root / relative).resolve(strict=True)
        fingerprints[relative.as_posix()] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return fingerprints


def validate_phase_contract(
    manifest: Mapping[str, Any],
    *,
    dataset: str,
    phase: str,
    corruptions: Iterable[str],
    severity: int,
    max_samples_per_domain: int,
    expected_samples: int,
) -> dict[str, Any]:
    """Bind an evaluator CLI to the manifest's gate/selection/full stream."""

    try:
        record = manifest["datasets"][dataset]
    except (KeyError, TypeError) as error:
        raise ProvenanceError(f"missing dataset contract: {dataset}") from error
    corruption_list = [str(value) for value in corruptions]
    if len(corruption_list) != len(set(corruption_list)):
        raise ProvenanceError("duplicate corruptions are forbidden")
    locked_severity = int(record["severity"])
    if int(severity) != locked_severity:
        raise ProvenanceError(f"severity mismatch: actual={severity} locked={locked_severity}")
    samples_per_corruption = int(record["samples_per_corruption"])
    if phase == "gate":
        expected_corruptions = [str(record["selection"]["corruptions"][0])]
        if max_samples_per_domain not in (10, 100):
            raise ProvenanceError(
                f"gate max_samples_per_domain must be 10 or 100, got {max_samples_per_domain}"
            )
        locked_expected_samples = max_samples_per_domain
    elif phase in ("selection", "full"):
        section = record[phase]
        expected_corruptions = [str(value) for value in section["corruptions"]]
        if max_samples_per_domain != 0:
            raise ProvenanceError(f"{phase} must use the complete per-domain stream")
        locked_expected_samples = int(section["expected_sample_count"])
    else:
        raise ProvenanceError(f"unknown MIC phase: {phase!r}")
    if corruption_list != expected_corruptions:
        raise ProvenanceError(
            f"{phase} corruptions/order mismatch: actual={corruption_list} locked={expected_corruptions}"
        )
    if int(expected_samples) != locked_expected_samples:
        raise ProvenanceError(
            f"{phase} sample-count mismatch: actual={expected_samples} locked={locked_expected_samples}"
        )
    return {
        "dataset": dataset,
        "phase": phase,
        "severity": locked_severity,
        "corruptions": expected_corruptions,
        "samples_per_domain": max_samples_per_domain or samples_per_corruption,
        "expected_samples": locked_expected_samples,
    }


def sha256_file(path: str | os.PathLike[str], *, chunk_size: int = SHA256_CHUNK_BYTES) -> str:
    """Hash *path* without loading the artifact into memory."""

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    candidate = Path(path)
    if not candidate.is_file():
        raise ProvenanceError(f"cannot fingerprint missing/non-file artifact: {candidate}")
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_sha256(expected_sha256: str) -> str:
    value = str(expected_sha256).strip().lower()
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"expected a 64-character SHA256 hex digest, got {expected_sha256!r}")
    return value


def _resolve_path(path: str | os.PathLike[str], *, base_dir: str | os.PathLike[str] | None) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        root = Path.cwd() if base_dir is None else Path(base_dir).expanduser()
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError) as error:
        raise ProvenanceError(f"missing provenance artifact: {candidate}") from error
    if not resolved.is_file():
        raise ProvenanceError(f"provenance artifact is not a regular file: {resolved}")
    return resolved


def validate_file_fingerprint(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_path: str | os.PathLike[str] | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    label: str = "artifact",
) -> FileFingerprint:
    """Hard-check an optional exact path and a mandatory SHA256 digest.

    Relative ``path`` and ``expected_path`` values are both interpreted under
    ``base_dir``.  Path comparison uses resolved paths, preventing a caller
    from silently substituting a byte-identical checkpoint at another path.
    """

    expected_digest = _normalise_sha256(expected_sha256)
    resolved = _resolve_path(path, base_dir=base_dir)
    if expected_path is not None:
        expected_resolved = _resolve_path(expected_path, base_dir=base_dir)
        if resolved != expected_resolved:
            raise ProvenanceError(f"{label} path mismatch: actual={resolved} expected={expected_resolved}")
    actual_digest = sha256_file(resolved)
    if actual_digest != expected_digest:
        raise ProvenanceError(f"{label} SHA256 mismatch: actual={actual_digest} expected={expected_digest}")
    return FileFingerprint(
        path=resolved,
        sha256=actual_digest,
        size_bytes=resolved.stat().st_size,
    )


def validate_checkpoint(
    path: str | os.PathLike[str],
    *,
    expected_path: str | os.PathLike[str],
    expected_sha256: str,
    repo_root: str | os.PathLike[str],
) -> FileFingerprint:
    """Validate both the locked repository path and bytes of a source checkpoint."""

    return validate_file_fingerprint(
        path,
        expected_path=expected_path,
        expected_sha256=expected_sha256,
        base_dir=repo_root,
        label="source checkpoint",
    )


def validate_data_fingerprint(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_path: str | os.PathLike[str] | None = None,
    base_dir: str | os.PathLike[str] | None = None,
) -> FileFingerprint:
    """Validate a dataset index or split file before evaluating any samples."""

    return validate_file_fingerprint(
        path,
        expected_path=expected_path,
        expected_sha256=expected_sha256,
        base_dir=base_dir,
        label="data index/split",
    )


def _job_component(name: str, value: Any) -> str:
    text = str(value).strip()
    if not _JOB_COMPONENT_RE.fullmatch(text):
        raise ValueError(f"{name} must match {_JOB_COMPONENT_RE.pattern!r}, got {value!r}")
    return text


def canonical_lr(lr: str | int | float | Decimal) -> str:
    """Return one collision-resistant scientific-notation representation of an LR."""

    if isinstance(lr, bool):
        raise ValueError("learning rate cannot be boolean")
    try:
        value = Decimal(str(lr))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"invalid learning rate: {lr!r}") from error
    if not value.is_finite() or value <= 0:
        raise ValueError(f"learning rate must be finite and positive, got {lr!r}")
    value = value.normalize()
    exponent = value.adjusted()
    mantissa = value.scaleb(-exponent).normalize()
    return f"{format(mantissa, 'f')}e{exponent}"


def make_job_key(
    *,
    method: str,
    vfm: str,
    dataset: str,
    lr: str | int | float | Decimal,
    seed: int,
    protocol_version: str,
) -> str:
    """Build the required method/VFM/dataset/LR/seed/protocol unique key."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return "/".join(
        (
            _job_component("method", method),
            _job_component("vfm", vfm),
            _job_component("dataset", dataset),
            f"lr={canonical_lr(lr)}",
            f"seed={seed}",
            f"protocol={_job_component('protocol_version', protocol_version)}",
        )
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    """Serialize one JSON object and atomically replace ``path``."""

    if not isinstance(payload, Mapping):
        raise TypeError("JSON artifact payload must be a mapping")
    text = json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    _atomic_write_text(Path(path), text)


def atomic_write_jsonl(path: str | os.PathLike[str], records: Iterable[Mapping[str, Any]]) -> int:
    """Atomically replace a JSONL artifact and return its record count."""

    lines: list[str] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"JSONL record {index} must be a mapping")
        lines.append(json.dumps(dict(record), sort_keys=True, allow_nan=False, ensure_ascii=False))
    _atomic_write_text(Path(path), "".join(f"{line}\n" for line in lines))
    return len(lines)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def load_json_object(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a finite JSON object, translating parse failures to ProvenanceError."""

    candidate = Path(path)
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ProvenanceError(f"invalid JSON artifact: {candidate}: {error}") from error
    if not isinstance(payload, dict):
        raise ProvenanceError(f"JSON artifact must contain an object: {candidate}")
    return payload


def load_jsonl_objects(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load a finite, blank-line-free JSONL file."""

    candidate = Path(path)
    records: list[dict[str, Any]] = []
    try:
        with candidate.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ProvenanceError(f"blank JSONL record at {candidate}:{line_number}")
                try:
                    record = json.loads(line, parse_constant=_reject_json_constant)
                except (json.JSONDecodeError, ValueError) as error:
                    raise ProvenanceError(
                        f"invalid JSONL record at {candidate}:{line_number}: {error}"
                    ) from error
                if not isinstance(record, dict):
                    raise ProvenanceError(f"JSONL record must be an object at {candidate}:{line_number}")
                records.append(record)
    except (OSError, UnicodeError) as error:
        raise ProvenanceError(f"cannot read JSONL artifact: {candidate}: {error}") from error
    return records


def write_completed_run(
    *,
    manifest_path: str | os.PathLike[str],
    result_jsonl_path: str | os.PathLike[str],
    job_key: str,
    records: Iterable[Mapping[str, Any]],
    expected_sample_count: int,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically commit a complete MIC run, with the JSON manifest written last."""

    if (
        isinstance(expected_sample_count, bool)
        or not isinstance(expected_sample_count, int)
        or expected_sample_count < 0
    ):
        raise ValueError("expected_sample_count must be a non-negative integer")
    materialized = list(records)
    if len(materialized) != expected_sample_count:
        raise ProvenanceError(
            f"refusing completion marker: records={len(materialized)} expected={expected_sample_count}"
        )
    manifest = Path(manifest_path)
    result = Path(result_jsonl_path)
    extra = {} if metadata is None else dict(metadata)
    overlap = sorted(_COMPLETION_RESERVED_FIELDS.intersection(extra))
    if overlap:
        raise ValueError(f"metadata cannot override completion fields: {overlap}")
    atomic_write_jsonl(result, materialized)
    result_digest = sha256_file(result)
    relative_result = os.path.relpath(result.resolve(), start=manifest.parent.resolve())
    payload: dict[str, Any] = {
        **extra,
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "completed",
        "complete": True,
        "completion_marker": COMPLETION_MARKER,
        "job_key": str(job_key),
        "expected_sample_count": expected_sample_count,
        "sample_count": len(materialized),
        "result_jsonl_path": relative_result,
        "result_jsonl_sha256": result_digest,
    }
    atomic_write_json(manifest, payload)
    return payload


def validate_completed_run(
    *,
    manifest_path: str | os.PathLike[str],
    expected_job_key: str,
    expected_sample_count: int,
    result_jsonl_path: str | os.PathLike[str] | None = None,
) -> CompletionValidation:
    """Apply the strict parse/count/marker/fingerprint completion criterion."""

    manifest_candidate = Path(manifest_path).resolve()
    payload = load_json_object(manifest_candidate)
    if payload.get("schema_version") != COMPLETION_SCHEMA_VERSION:
        raise ProvenanceError("completion schema_version mismatch")
    if payload.get("status") != "completed":
        raise ProvenanceError("completion status is not 'completed'")
    if payload.get("complete") is not True:
        raise ProvenanceError("completion boolean marker is absent")
    if payload.get("completion_marker") != COMPLETION_MARKER:
        raise ProvenanceError("completion marker mismatch")
    if payload.get("job_key") != expected_job_key:
        raise ProvenanceError(
            f"completion job key mismatch: {payload.get('job_key')!r} != {expected_job_key!r}"
        )
    if (
        isinstance(expected_sample_count, bool)
        or not isinstance(expected_sample_count, int)
        or expected_sample_count < 0
    ):
        raise ValueError("expected_sample_count must be a non-negative integer")
    if payload.get("expected_sample_count") != expected_sample_count:
        raise ProvenanceError("recorded expected sample count mismatch")
    if payload.get("sample_count") != expected_sample_count:
        raise ProvenanceError("recorded sample count mismatch")

    recorded_result = payload.get("result_jsonl_path")
    if not isinstance(recorded_result, str) or not recorded_result:
        raise ProvenanceError("completion manifest has no result_jsonl_path")
    recorded_candidate = Path(recorded_result)
    if not recorded_candidate.is_absolute():
        recorded_candidate = manifest_candidate.parent / recorded_candidate
    try:
        recorded_resolved = recorded_candidate.resolve(strict=True)
    except (FileNotFoundError, OSError) as error:
        raise ProvenanceError(f"missing completed JSONL artifact: {recorded_candidate}") from error
    if result_jsonl_path is not None:
        try:
            explicit_result = Path(result_jsonl_path).resolve(strict=True)
        except (FileNotFoundError, OSError) as error:
            raise ProvenanceError(
                f"missing expected completed JSONL artifact: {result_jsonl_path}"
            ) from error
        if explicit_result != recorded_resolved:
            raise ProvenanceError(
                f"completed JSONL path mismatch: {recorded_resolved} != {explicit_result}"
            )

    expected_digest = _normalise_sha256(str(payload.get("result_jsonl_sha256", "")))
    actual_digest = sha256_file(recorded_resolved)
    if actual_digest != expected_digest:
        raise ProvenanceError(f"completed JSONL SHA256 mismatch: {actual_digest} != {expected_digest}")
    records = load_jsonl_objects(recorded_resolved)
    if len(records) != expected_sample_count:
        raise ProvenanceError(f"completed JSONL count mismatch: {len(records)} != {expected_sample_count}")
    return CompletionValidation(
        manifest_path=manifest_candidate,
        result_jsonl_path=recorded_resolved,
        job_key=expected_job_key,
        sample_count=len(records),
        result_jsonl_sha256=actual_digest,
        manifest=payload,
    )


def is_completed_run(**kwargs: Any) -> bool:
    """Return whether ``validate_completed_run`` accepts the run."""

    try:
        validate_completed_run(**kwargs)
    except (ProvenanceError, ValueError, TypeError):
        return False
    return True


__all__ = [
    "COMPLETION_MARKER",
    "COMPLETION_SCHEMA_VERSION",
    "CompletionValidation",
    "FileFingerprint",
    "ProvenanceError",
    "atomic_write_json",
    "atomic_write_jsonl",
    "canonical_lr",
    "is_completed_run",
    "load_json_object",
    "load_jsonl_objects",
    "make_job_key",
    "sha256_file",
    "validate_checkpoint",
    "validate_completed_run",
    "validate_data_fingerprint",
    "validate_file_fingerprint",
    "write_completed_run",
]
