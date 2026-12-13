"""Data preparation and local prerequisites for a Table 1 run."""

from .config import ROOT
from .recipes import command

GENERATORS = {
    "nyu-c": ("tasks.depth.prepare_nyudepth2_c", "nyu", "nyu_root"),
    "cityscapes-c": ("scripts.prepare_cityscapes_c", "cityscapes", "cityscapes_root"),
    "coco-c": ("tasks.detection2d.prepare_coco_c", "coco", "coco_root"),
    "pascal-c": ("tasks.detection2d.prepare_pascal_c", "pascal", "voc_root"),
}


def prepare_command(target, paths):
    module, source, flag = GENERATORS[target]
    return command(module, **{flag: paths[source]}, output_root=paths[target])


def check_paths(run, paths, cache):
    required = [run.target]
    required.extend(
        {
            "nyu-c": ["nyu"],
            "kitti-c": ["kitti-depth", "kitti-splits"],
            "pascal-c": ["pascal"],
            "coco-c": ["coco"],
        }.get(run.target, [])
    )

    if run.method == "eata" and run.task == "classification":
        required.append("imagenet")
    if cache and not cache.is_file():
        required.append(
            {
                "segmentation": "cityscapes",
                "detection": "coco",
                "depth_indoor": "nyu",
                "depth_outdoor": "kitti-raw",
            }[run.source]
        )

    missing = [f"{name} = {paths[name]}" for name in dict.fromkeys(required) if not paths[name].is_dir()]
    if missing:
        hint = (
            f" Generate {run.target} with python -m fate prepare --target {run.target}."
            if run.target in GENERATORS
            else ""
        )
        raise FileNotFoundError(
            "Check configs/paths.local.toml and docs/data.md for " + ", ".join(missing) + "." + hint
        )
    if run.backbone == "dinov3" and not (ROOT / "external/dinov3/hubconf.py").is_file():
        raise FileNotFoundError("Run python -m scripts.setup_dinov3 to prepare the DINOv3 implementation.")
