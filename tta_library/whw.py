"""WHW image and object feature statistics for RetinaNet.

The target mean uses gamma=128. Class-frequency weights are clipped and
then squared, following the released implementation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

WHW_CACHE_FORMAT = "whw_retinanet_source_stats_v1"
WHW_PROTOCOL_VERSION = "det_whw_retinanet_paper2000_logicalbs4_v3"
WHW_SOURCE_SAMPLE_POLICY = "paper_first_2000_sorted_coco_train2017"
WHW_SOURCE_BOX_RULE = (
    "retinanet_bbox_regressed_source_proposals_topk1000_per_level_"
    "class_agnostic_nms0p5_topk1000_gt_iou_gt0p5_"
    "seeded_max100_per_gt_class_per_image"
)
WHW_TARGET_BOX_RULE = "native_retinanet_post_nms_argmax_sigmoid_gt_0p3"
WHW_ROI_ALIGN = {
    "feature_levels": ["p2", "p3", "p4", "p5", "p6"],
    "output_size": 7,
    "sampling_ratio": 0,
    "canonical_scale": 224,
    "canonical_level": 4,
    "spatial_reduction": "mean_hw",
}
COCO_CATEGORY_IDS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
)
COCO_LABEL_TO_CATEGORY_ID = {index: category_id for index, category_id in enumerate(COCO_CATEGORY_IDS)}


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sample_ids_sha256(sample_ids: Sequence[str]) -> str:
    payload = "".join(f"{sample_id}\n" for sample_id in sample_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class RunningCovariance:
    """Numerically stable full-covariance accumulator.

    Accumulation is performed in float64 on CPU.  The final tensors are cast to
    float32 because the detector and the released WHW implementation use
    float32 statistics during adaptation.
    """

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        self.dimension = int(dimension)
        self.count = 0
        self.mean = torch.zeros(self.dimension, dtype=torch.float64)
        self.m2 = torch.zeros((self.dimension, self.dimension), dtype=torch.float64)

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().to(device="cpu", dtype=torch.float64)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        if values.ndim != 2 or values.shape[1] != self.dimension:
            raise ValueError(f"expected [N,{self.dimension}] values, got {tuple(values.shape)}")
        batch_count = int(values.shape[0])
        if batch_count == 0:
            return
        batch_mean = values.mean(dim=0)
        centered = values - batch_mean
        batch_m2 = centered.transpose(0, 1).matmul(centered)
        if self.count == 0:
            self.count = batch_count
            self.mean.copy_(batch_mean)
            self.m2.copy_(batch_m2)
            return
        new_count = self.count + batch_count
        delta = batch_mean - self.mean
        self.m2.add_(batch_m2)
        self.m2.add_(torch.outer(delta, delta), alpha=self.count * batch_count / new_count)
        self.mean.add_(delta, alpha=batch_count / new_count)
        self.count = new_count

    def finalize(self) -> dict[str, Any]:
        if self.count < 2:
            raise RuntimeError(f"at least two observations are required for covariance, got {self.count}")
        covariance = self.m2 / float(self.count - 1)
        return {
            "count": self.count,
            "mean": self.mean.to(torch.float32),
            "covariance": covariance.to(torch.float32),
        }


def build_source_cache_payload(
    *,
    checkpoint_path: str | os.PathLike[str],
    checkpoint_sha256: str,
    sample_ids: Sequence[str],
    sampling_seed: int,
    class_names: Sequence[str],
    label_to_category_id: Mapping[int, int],
    image_statistics: Mapping[str, Mapping[str, Any]],
    object_statistics: Mapping[int, Mapping[str, Any]],
    source_box_rule: str,
    target_box_rule: str,
    roi_align: Mapping[str, Any],
    source_sample_policy: str = WHW_SOURCE_SAMPLE_POLICY,
    protocol_version: str = WHW_PROTOCOL_VERSION,
) -> dict[str, Any]:
    normalized_ids = [str(item) for item in sample_ids]
    return {
        "format": WHW_CACHE_FORMAT,
        "protocol_version": str(protocol_version),
        "method": "WHW_Ours",
        "port": "torchvision_retinanet_faithful_port",
        "source_checkpoint": str(Path(checkpoint_path).resolve()),
        "source_checkpoint_sha256": str(checkpoint_sha256),
        "source_sample_count": len(normalized_ids),
        "source_sample_ids": normalized_ids,
        "source_sample_ids_sha256": sample_ids_sha256(normalized_ids),
        "source_sampling_seed": int(sampling_seed),
        "source_sample_policy": str(source_sample_policy),
        "class_names": [str(item) for item in class_names],
        "label_to_category_id": {str(int(key)): int(value) for key, value in label_to_category_id.items()},
        "image_feature_names": list(image_statistics.keys()),
        "source_box_rule": str(source_box_rule),
        "target_box_rule": str(target_box_rule),
        "roi_align": dict(roi_align),
        "statistics": {
            "image": dict(image_statistics),
            "object": {str(int(key)): dict(value) for key, value in object_statistics.items()},
        },
        "official_source_samples_paper": 2000,
        "official_source_samples_released_code_actual": 5001,
        "official_upstream_commit": "aebb6fdd29fa595e89a75c567d859e868cc0ae85",
    }


def save_source_cache(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    """Atomically save a cache produced before target deployment."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def _validate_statistic(name: str, statistic: Mapping[str, Any]) -> int:
    if set(statistic) < {"count", "mean", "covariance"}:
        raise ValueError(f"{name} lacks count/mean/covariance")
    count = int(statistic["count"])
    mean = statistic["mean"]
    covariance = statistic["covariance"]
    if not torch.is_tensor(mean) or mean.ndim != 1:
        raise ValueError(f"{name}.mean must be a rank-one tensor")
    if not torch.is_tensor(covariance) or covariance.shape != (mean.numel(), mean.numel()):
        raise ValueError(
            f"{name}.covariance shape {getattr(covariance, 'shape', None)} does not match "
            f"mean dimension {mean.numel()}"
        )
    if count < 2:
        raise ValueError(f"{name}.count must be >=2, got {count}")
    if not torch.isfinite(mean).all() or not torch.isfinite(covariance).all():
        raise ValueError(f"{name} contains non-finite values")
    return int(mean.numel())


def validate_source_cache(
    payload: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str] | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_class_names: Sequence[str] | None = None,
    expected_feature_names: Sequence[str] | None = None,
    expected_source_sample_count: int | None = None,
    expected_sampling_seed: int | None = None,
    expected_source_sample_policy: str | None = None,
    expected_label_to_category_id: Mapping[int, int] | None = None,
    expected_source_box_rule: str | None = None,
    expected_target_box_rule: str | None = None,
    expected_roi_align: Mapping[str, Any] | None = None,
    expected_object_labels: Sequence[int] | None = None,
    protocol_version: str = WHW_PROTOCOL_VERSION,
) -> dict[str, Any]:
    if payload.get("format") != WHW_CACHE_FORMAT:
        raise ValueError(f"unexpected WHW cache format: {payload.get('format')!r}")
    if payload.get("protocol_version") != protocol_version:
        raise ValueError(
            f"WHW protocol mismatch: {payload.get('protocol_version')!r} != {protocol_version!r}"
        )
    sample_ids = [str(item) for item in payload.get("source_sample_ids", [])]
    if int(payload.get("source_sample_count", -1)) != len(sample_ids):
        raise ValueError("source sample count does not match source_sample_ids")
    if payload.get("source_sample_ids_sha256") != sample_ids_sha256(sample_ids):
        raise ValueError("source sample ID fingerprint mismatch")
    if expected_source_sample_count is not None and len(sample_ids) != expected_source_sample_count:
        raise ValueError(f"source sample count {len(sample_ids)} != {expected_source_sample_count}")
    if expected_sampling_seed is not None and int(payload.get("source_sampling_seed", -1)) != int(
        expected_sampling_seed
    ):
        raise ValueError(
            f"source sampling seed {payload.get('source_sampling_seed')!r} != {expected_sampling_seed}"
        )
    if (
        expected_source_sample_policy is not None
        and payload.get("source_sample_policy") != expected_source_sample_policy
    ):
        raise ValueError("source sample policy mismatch")

    recorded_mapping = {
        int(key): int(value) for key, value in dict(payload.get("label_to_category_id") or {}).items()
    }
    if expected_label_to_category_id is not None:
        expected_mapping = {int(key): int(value) for key, value in expected_label_to_category_id.items()}
        if recorded_mapping != expected_mapping:
            raise ValueError("source label_to_category_id mapping mismatch")
    if expected_source_box_rule is not None and payload.get("source_box_rule") != expected_source_box_rule:
        raise ValueError("source box/proposal rule mismatch")
    if expected_target_box_rule is not None and payload.get("target_box_rule") != expected_target_box_rule:
        raise ValueError("target box rule mismatch")
    if expected_roi_align is not None and dict(payload.get("roi_align") or {}) != dict(expected_roi_align):
        raise ValueError("RoIAlign protocol mismatch")

    recorded_sha = str(payload.get("source_checkpoint_sha256", ""))
    if checkpoint_path is not None:
        recorded_path = Path(str(payload.get("source_checkpoint", ""))).resolve()
        requested_path = Path(checkpoint_path).resolve()
        if recorded_path != requested_path:
            raise ValueError(
                f"source checkpoint path mismatch: cache={recorded_path} requested={requested_path}"
            )
        actual_sha = sha256_file(checkpoint_path)
        if recorded_sha != actual_sha:
            raise ValueError(
                f"source checkpoint fingerprint mismatch: cache={recorded_sha} actual={actual_sha}"
            )
    if expected_checkpoint_sha256 is not None and recorded_sha != expected_checkpoint_sha256:
        raise ValueError(
            f"source checkpoint fingerprint mismatch: {recorded_sha} != {expected_checkpoint_sha256}"
        )
    if expected_class_names is not None and list(payload.get("class_names", [])) != list(
        expected_class_names
    ):
        raise ValueError("class mapping/name mismatch")
    image_names = list(payload.get("image_feature_names", []))
    if expected_feature_names is not None and image_names != list(expected_feature_names):
        raise ValueError(f"image feature names mismatch: {image_names} != {list(expected_feature_names)}")

    statistics = payload.get("statistics")
    if not isinstance(statistics, Mapping):
        raise ValueError("cache statistics are missing")
    image_stats = statistics.get("image", {})
    object_stats = statistics.get("object", {})
    if list(image_stats.keys()) != image_names:
        raise ValueError("image_feature_names do not match statistics.image keys/order")
    image_dimensions = {
        name: _validate_statistic(f"image[{name}]", statistic) for name, statistic in image_stats.items()
    }
    object_dimensions = {
        str(key): _validate_statistic(f"object[{key}]", statistic)
        for key, statistic in object_stats.items()
    }
    if expected_object_labels is not None:
        recorded_labels = {int(key) for key in object_stats}
        expected_labels = {int(label) for label in expected_object_labels}
        if recorded_labels != expected_labels:
            raise ValueError(
                f"object-statistic labels mismatch: {sorted(recorded_labels)} != {sorted(expected_labels)}"
            )
    return {
        "checkpoint_sha256": recorded_sha,
        "sample_count": len(sample_ids),
        "sample_ids_sha256": payload["source_sample_ids_sha256"],
        "image_dimensions": image_dimensions,
        "object_dimensions": object_dimensions,
        "source_sampling_seed": int(payload.get("source_sampling_seed", -1)),
        "source_sample_policy": payload.get("source_sample_policy"),
        "source_box_rule": payload.get("source_box_rule"),
        "target_box_rule": payload.get("target_box_rule"),
        "roi_align": dict(payload.get("roi_align") or {}),
    }


def load_source_cache(
    path: str | os.PathLike[str],
    *,
    expected_artifact_sha256: str | None = None,
    **validation_kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    artifact_sha256 = sha256_file(path)
    if expected_artifact_sha256 is not None and artifact_sha256 != expected_artifact_sha256:
        raise ValueError(
            f"source-statistics artifact fingerprint mismatch: {artifact_sha256} != "
            f"{expected_artifact_sha256}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"WHW source cache must be a dict, got {type(payload).__name__}")
    report = validate_source_cache(payload, **validation_kwargs)
    report["artifact_path"] = str(Path(path).resolve())
    report["artifact_sha256"] = artifact_sha256
    return payload, report


@dataclass(frozen=True)
class WHWAlignmentConfig:
    ema_gamma: float = 128.0
    covariance_regularizer_divisor: float = 30.0
    image_loss_weight: float = 1.0
    object_loss_weight: float = 1.0
    frequency_weight: bool = True
    frequency_offset: float = 0.01
    frequency_cap: float = 10.0
    max_accepted_loss: float = 1.0e5

    def __post_init__(self) -> None:
        if self.ema_gamma <= 0:
            raise ValueError("ema_gamma must be positive")
        if self.covariance_regularizer_divisor <= 0:
            raise ValueError("covariance_regularizer_divisor must be positive")


@dataclass
class _Distribution:
    source_mean: torch.Tensor
    covariance_cholesky: torch.Tensor


def _prepare_distribution(
    statistic: Mapping[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    regularizer_divisor: float,
) -> _Distribution:
    source_mean = statistic["mean"].to(device=device, dtype=dtype)
    covariance = statistic["covariance"].to(device=device, dtype=dtype)
    scale = covariance.max().detach() / float(regularizer_divisor)
    if not bool(torch.isfinite(scale)) or float(scale) <= 0.0:
        raise ValueError(f"invalid covariance regularizer scale: {float(scale)}")
    stabilized = covariance + torch.eye(source_mean.numel(), device=device, dtype=dtype) * scale
    try:
        cholesky = torch.linalg.cholesky(stabilized)
    except RuntimeError as error:
        raise ValueError("source covariance is not positive definite after WHW regularization") from error
    return _Distribution(source_mean=source_mean, covariance_cholesky=cholesky)


def equal_covariance_symmetric_kl(
    source_mean: torch.Tensor,
    target_mean: torch.Tensor,
    covariance_cholesky: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Gaussian KL when source and target covariance are identical."""

    delta = (target_mean - source_mean).unsqueeze(-1)
    solved = torch.cholesky_solve(delta, covariance_cholesky)
    return 0.5 * (delta.transpose(-2, -1).matmul(solved)).reshape(())


class WHWFeatureAligner:
    """Stateful WHW target-statistics update and feature-alignment loss."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        config: WHWAlignmentConfig | None = None,
    ):
        self.config = config or WHWAlignmentConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        statistics = payload["statistics"]
        self.image_distributions = {
            str(name): _prepare_distribution(
                statistic,
                device=self.device,
                dtype=self.dtype,
                regularizer_divisor=self.config.covariance_regularizer_divisor,
            )
            for name, statistic in statistics["image"].items()
        }
        self.object_distributions = {
            int(name): _prepare_distribution(
                statistic,
                device=self.device,
                dtype=self.dtype,
                regularizer_divisor=self.config.covariance_regularizer_divisor,
            )
            for name, statistic in statistics["object"].items()
        }
        self.num_classes = len(payload["class_names"])
        self.reset()

    def reset(self) -> None:
        self.target_image_means = {
            name: distribution.source_mean.detach().clone()
            for name, distribution in self.image_distributions.items()
        }
        self.target_object_means = {
            label: distribution.source_mean.detach().clone()
            for label, distribution in self.object_distributions.items()
        }
        self.object_counts = torch.zeros(self.num_classes, dtype=torch.long, device="cpu")

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_image_means": {
                key: value.detach().cpu() for key, value in self.target_image_means.items()
            },
            "target_object_means": {
                str(key): value.detach().cpu() for key, value in self.target_object_means.items()
            },
            "object_counts": self.object_counts.clone(),
        }

    def _candidate_mean(self, previous: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        values = values.to(dtype=self.dtype)
        return previous + (values - previous.unsqueeze(0)).sum(dim=0) / self.config.ema_gamma

    def _accepted(self, loss: torch.Tensor) -> bool:
        return bool(torch.isfinite(loss).item()) and float(loss.detach()) < self.config.max_accepted_loss

    def __call__(
        self,
        image_features: Mapping[str, torch.Tensor],
        object_features: Mapping[int, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if list(image_features.keys()) != list(self.image_distributions.keys()):
            raise ValueError(
                f"image feature levels/order mismatch: {list(image_features)} != "
                f"{list(self.image_distributions)}"
            )
        image_losses: list[torch.Tensor] = []
        image_updates = 0
        for name, values in image_features.items():
            distribution = self.image_distributions[name]
            if values.ndim != 2 or values.shape[1] != distribution.source_mean.numel():
                raise ValueError(f"invalid image feature shape for {name}: {tuple(values.shape)}")
            candidate = self._candidate_mean(self.target_image_means[name], values)
            loss = equal_covariance_symmetric_kl(
                distribution.source_mean, candidate, distribution.covariance_cholesky
            )
            if self._accepted(loss):
                image_losses.append(loss)
                self.target_image_means[name] = candidate.detach()
                image_updates += 1

        object_losses: list[torch.Tensor] = []
        object_updates = 0
        object_feature_count = 0
        frequency_weights: dict[int, float] = {}
        for raw_label in sorted(object_features):
            label = int(raw_label)
            values = object_features[raw_label]
            if values.ndim != 2:
                raise ValueError(f"object[{label}] must be rank two, got {tuple(values.shape)}")
            count = int(values.shape[0])
            if count == 0:
                continue
            if label not in self.object_distributions:
                raise ValueError(f"source object statistics missing class {label}")
            distribution = self.object_distributions[label]
            if values.shape[1] != distribution.source_mean.numel():
                raise ValueError(f"invalid object feature shape for class {label}: {tuple(values.shape)}")
            self.object_counts[label] += count
            object_feature_count += count
            candidate = self._candidate_mean(self.target_object_means[label], values)
            loss = equal_covariance_symmetric_kl(
                distribution.source_mean, candidate, distribution.covariance_cholesky
            )
            weight = 1.0
            if self.config.frequency_weight:
                maximum = int(self.object_counts.max().item())
                class_count = int(self.object_counts[label].item())
                code_weight = min(
                    math.log(maximum / class_count) + self.config.frequency_offset,
                    self.config.frequency_cap,
                )
                weight = code_weight**2
                loss = loss * weight
            frequency_weights[label] = float(weight)
            if self._accepted(loss):
                object_losses.append(loss)
                self.target_object_means[label] = candidate.detach()
                object_updates += 1

        zero_reference = next(iter(image_features.values()))
        zero = zero_reference.sum() * 0.0
        image_loss = torch.stack(image_losses).sum() if image_losses else zero
        object_loss = torch.stack(object_losses).sum() if object_losses else zero
        total = self.config.image_loss_weight * image_loss + self.config.object_loss_weight * object_loss
        return total, {
            "image_loss": float(image_loss.detach()),
            "object_loss": float(object_loss.detach()),
            "loss": float(total.detach()),
            "image_updates": image_updates,
            "object_updates": object_updates,
            "object_features": object_feature_count,
            "frequency_weights": frequency_weights,
            "object_counts": self.object_counts.tolist(),
        }


def optimizer_for_whw(
    parameters: Iterable[torch.nn.Parameter],
    *,
    lr: float,
) -> torch.optim.SGD:
    """Released Swin/COCO optimizer for full-accuracy ``Ours``."""
    return torch.optim.SGD(
        list(parameters),
        lr=float(lr),
        momentum=0.9,
        weight_decay=0.05,
        nesterov=False,
    )


def protocol_json(payload: Mapping[str, Any]) -> str:
    """Return a compact JSON summary suitable for logs/completion markers."""

    summary = {
        "format": payload["format"],
        "protocol_version": payload["protocol_version"],
        "source_checkpoint": payload["source_checkpoint"],
        "source_checkpoint_sha256": payload["source_checkpoint_sha256"],
        "source_sample_count": payload["source_sample_count"],
        "source_sample_ids_sha256": payload["source_sample_ids_sha256"],
        "source_sampling_seed": payload["source_sampling_seed"],
        "source_box_rule": payload["source_box_rule"],
        "target_box_rule": payload["target_box_rule"],
        "official_upstream_commit": payload["official_upstream_commit"],
    }
    return json.dumps(summary, sort_keys=True)
