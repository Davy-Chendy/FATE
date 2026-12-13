"""Evaluate the combined FATE and WHW detection objective."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from tasks.detection2d import eval_whw as base
from tta_library.whw import WHW_PROTOCOL_VERSION
from tta_library.whw_fate import (
    FATE_ANCHOR_SELECTION,
    FATE_MAX_ANCHORS_PER_IMAGE,
    FATE_SCORE_THRESHOLD,
    FATE_WEIGHT,
    WHW_FATE_LOSS_COMPOSITION,
    WHW_FATE_METHOD,
    WHW_FATE_PROTOCOL_VERSION,
    WHW_WEIGHT,
    WHWFATEOnlineAdapter,
)

_BASE_WRITE_JSON = base._write_json
_BASE_EVALUATE_CONDITION = base._evaluate_condition


def _configure_short_bs4_selection(args) -> bool:
    """Allow only the predeclared 500-image Gaussian selection prefix."""

    shortened = int(args.experimental_selection_samples) > 0
    if not shortened:
        return False
    if (
        args.experimental_target_bs1
        or args.batch_size != 4
        or args.phase != "selection"
        or args.dataset != "coco"
        or args.conditions != "gaussian_noise"
        or args.max_samples > 0
        or args.max_batches > 0
        or int(args.experimental_selection_samples) != 500
    ):
        raise ValueError(
            "WHW+FATE shortened selection is exactly the deterministic first "
            "500 COCO-C Gaussian-S5 images at logical batch size four"
        )
    args.max_samples = 500
    return True


def _metadata_writer(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    updated: dict[str, Any] = dict(payload)
    if destination.name == "protocol.json":
        updated.update(
            {
                "method": WHW_FATE_METHOD,
                "protocol_version": WHW_FATE_PROTOCOL_VERSION,
                "composition": WHW_FATE_LOSS_COMPOSITION,
                "base_whw_method": "WHW_Ours",
                "fate_reference": (
                    "paper_facing_detection_categorical_soft_kl_selected_retinanet_class_logits"
                ),
                "loss_weights": {
                    "whw": WHW_WEIGHT,
                    "categorical_soft_kl": FATE_WEIGHT,
                },
                "weight_note": (
                    "0.5:0.5 preserves a 1:1 relative ratio and halves the "
                    "unweighted summed gradient before clipping"
                ),
                "fate_teacher": "deterministic_eval_stop_gradient",
                "fate_student": ("historical_main_table_train_mode_transform_and_bn_eval"),
                "fate_score_threshold": FATE_SCORE_THRESHOLD,
                "fate_max_anchors_per_image": FATE_MAX_ANCHORS_PER_IMAGE,
                "fate_anchor_selection": FATE_ANCHOR_SELECTION,
                "fate_probability_model": ("categorical_softmax_over_selected_retinanet_class_logits"),
                "independent_sample_drop": False,
                "trainable_scope": "whw_adapters_only",
                "optimizer_scope": "canonical_whw_sgd_on_adapters",
                "legacy_fate_or_whw_files_modified": False,
                "component_gradient_audit": (os.environ.get("WHW_FATE_AUDIT_COMPONENT_GRADS") == "1"),
                "promotion_allowed": False,
            }
        )
    elif destination.name.endswith("_metrics.json"):
        stats = dict(updated.get("tta_stats") or {})
        stats.update(
            {
                "method": WHW_FATE_METHOD,
                "protocol_version": WHW_FATE_PROTOCOL_VERSION,
                "composition": WHW_FATE_LOSS_COMPOSITION,
            }
        )
        updated["tta_stats"] = stats
    elif destination.name == "completion.json":
        old_key = str(updated.get("job_key") or "")
        parts = old_key.split("/")
        if len(parts) != 6:
            raise RuntimeError(f"unexpected base WHW job key: {old_key!r}")
        parts[0] = WHW_FATE_METHOD
        parts[-1] = WHW_FATE_PROTOCOL_VERSION
        updated.update(
            {
                "method": WHW_FATE_METHOD,
                "protocol_version": WHW_FATE_PROTOCOL_VERSION,
                "job_key": "/".join(parts),
                "composition": WHW_FATE_LOSS_COMPOSITION,
                "base_source_cache_protocol_version": WHW_PROTOCOL_VERSION,
                "promotion_allowed": False,
            }
        )
    _BASE_WRITE_JSON(destination, updated)


def _evaluate_condition(adapter, *args, **kwargs):
    metrics, count = _BASE_EVALUATE_CONDITION(adapter, *args, **kwargs)
    stats = metrics["tta_stats"]
    histories = (
        ("mean_whw_loss", adapter.whw_loss_history),
        ("mean_fate_loss", adapter.fate_loss_history),
        ("mean_weighted_whw_loss", adapter.weighted_whw_loss_history),
        ("mean_weighted_fate_loss", adapter.weighted_fate_loss_history),
        ("mean_fate_selected_anchors", adapter.fate_selected_anchor_history),
        ("mean_whw_component_grad_norm", adapter.whw_component_grad_history),
        ("mean_fate_component_grad_norm", adapter.fate_component_grad_history),
    )
    stats.update(
        {
            "method": WHW_FATE_METHOD,
            "protocol_version": WHW_FATE_PROTOCOL_VERSION,
            "composition": WHW_FATE_LOSS_COMPOSITION,
            **{name: float(np.mean(values)) if values else 0.0 for name, values in histories},
        }
    )
    return metrics, count


def main() -> None:
    base.WHWOnlineAdapter = WHWFATEOnlineAdapter
    base.configure_experimental_selection_prefix = _configure_short_bs4_selection
    base._write_json = _metadata_writer
    base._evaluate_condition = _evaluate_condition
    base.main()


if __name__ == "__main__":
    main()
