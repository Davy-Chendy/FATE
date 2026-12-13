"""Build a source training command from the task defaults and backbone overrides."""

import tomllib

from .config import CONFIG, MODELS, ROOT
from .recipes import command


def distributed(argv, processes):
    return [
        argv[0],
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={processes}",
        *argv[1:],
    ]


def official_nyu(cfg, data, output):
    """DINOv3 uses the original depth trainer and OmegaConf overrides."""
    repo = ROOT / "external/dinov3"
    argv = command(
        "tasks.depth.run_official_nyu",
        dinov3_repo=repo,
        backbone=MODELS["dinov3"],
        backbone_weights=ROOT / "checkpoints/pretrained/dinov3_vitb16_pretrain.pth",
        drop_path_rate=cfg["drop_path_rate"],
    )
    argv += [
        f"config={repo}/dinov3/eval/depth/configs/config-nyu.yaml",
        "model.dino_hub=dinov3_vitb16",
        "train_backbone=true",
        f"datasets.root={data}",
        f"bs={cfg['bs']}",
        f"n_gpus={cfg['n_gpus']}",
        f"seed={cfg['seed']}",
        f"scheduler.total_iter={cfg['total_iter']}",
        f"eval.eval_interval={cfg['eval_interval']}",
        "eval.use_tta=true",
        f"output_dir={output}",
    ]
    return distributed(argv, cfg["n_gpus"])


def training_command(task, backbone, paths):
    recipe = tomllib.loads((CONFIG / "source" / f"{task}.toml").read_text())
    cfg = {**recipe["common"], **recipe[backbone]}
    model = MODELS[backbone]
    v3 = backbone == "dinov3"
    output = paths["output"] / "source" / task / backbone
    if task == "detection":
        argv = command(
            "tasks.detection2d.train_source",
            data_root=paths["coco"],
            vfm_id=None if v3 else model,
            output_dir=output,
            run_name="coco",
            **cfg,
        )
        return distributed(argv, 2) if v3 else argv
    if task == "depth_outdoor":
        raw = paths["kitti-raw"]
        depth = paths["kitti-depth"]
        splits = paths["kitti-splits"]
        module = "train_dinov3_kitti_depth" if v3 else "train_vfm_kitti_depth"
        return command(
            "scripts." + module,
            vfm=None if v3 else model,
            output_dir=output,
            run_id="eigen",
            kitti_root=raw,
            image_root=raw,
            train_depth_root=depth / "train",
            val_depth_root=depth / "val",
            train_split=splits / "eigen_train_files_with_gt.txt",
            val_split=splits / "eigen_test_files_with_gt.txt",
            **cfg,
        )
    if v3:
        if task == "depth_indoor":
            return official_nyu(cfg, paths["nyu"], output)
        if task == "classification":
            return command(
                "tasks.classification.train_source", data_root=paths["imagenet"], output_dir=output, **cfg
            )
        return command(
            "tasks.segmentation.train_source",
            data_root=paths["cityscapes"],
            val_data_root=paths["cityscapes"],
            output_dir=output,
            **cfg,
        )
    cfg.update(vfm=model, run_id="full", output_root=paths["output"] / "source")
    if task == "classification":
        return command("scripts.train_vfm_classification_source_head", data_root=paths["imagenet"], **cfg)
    if task == "segmentation":
        return command(
            "scripts.train_vfm_segmentation_source",
            data_root=paths["cityscapes"],
            paper_usable_source=True,
            **cfg,
        )
    return command("scripts.train_vfm_depth_source", nyu_root=paths["nyu"], paper_usable_source=True, **cfg)
