"""Run the official DINOv3 NYUv2 depth entrypoint with local backbone weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dinov3-repo", type=Path, required=True)
    parser.add_argument("--backbone", default="dinov3_vitb16")
    parser.add_argument("--backbone-weights", type=Path, required=True)
    parser.add_argument("--drop-path-rate", type=float, default=0.0)
    parser.add_argument("depth_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    repo = args.dinov3_repo.resolve()
    weights = args.backbone_weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    sys.path.insert(0, str(repo))

    from dinov3.eval.depth import run as depth_run
    from dinov3.run.init import job_context

    def load_local_model_and_context(model_config, output_dir):
        if model_config.dino_hub != args.backbone:
            raise ValueError(f"Expected model.dino_hub={args.backbone}, got {model_config.dino_hub!r}")
        model = torch.hub.load(
            str(repo),
            args.backbone,
            source="local",
            pretrained=True,
            weights=str(weights),
            drop_path_rate=args.drop_path_rate,
        )
        model.cuda()
        model.eval()
        return model, {"autocast_dtype": torch.float}

    depth_run.load_model_and_context = load_local_model_and_context
    eval_args = depth_run.cli_parser(args.depth_args)
    with job_context(output_dir=eval_args["output_dir"]):
        depth_run.benchmark_launcher(eval_args=eval_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
