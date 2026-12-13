"""Translate a Table 1 row into the original task evaluator's arguments."""

import json
import sys

from .config import CONFIG, sha256

MIC = json.loads((CONFIG / "mic.json").read_text())
STATIC = "noadapt"


def command(module, **kwargs):
    """Use argument lists so paths with spaces work on every entry point."""
    argv = [sys.executable, "-m", module]
    for key, value in kwargs.items():
        if value is None or value is False:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.extend(map(str, value if isinstance(value, (tuple, list)) else [value]))
    return argv


def classification(r, paths, ckpt, out, cache, smoke):
    method = {"noadapt": "no_adapt", "fate": "consistency"}.get(r.method, r.method)
    v3 = r.backbone == "dinov3"
    args = dict(
        method=method,
        model="dinov3" if v3 else r.model,
        seed=2021,
        max_batches=2 if smoke else 0,
        workers=4,
    )
    if r.method == "spa":
        args.update(spa_norm_lr=r.lr, spa_projector_lr=5 * r.lr, spa_noise_lr=100 * r.lr)
    drop = 0.1 if r.method == "fate" else 0.0
    if r.target != "imagenet-c":
        args.update(
            dataset=r.target,
            dataset_root=paths[r.target],
            imagenet_root=paths["imagenet"],
            output_dir=out,
            lr=r.lr,
            drop_path_rate=drop,
        )
        # The DINOv3 A/R source and FATE runs used torchvision's bilinear
        # Resize(256). The cross-backbone comparison runs used bicubic resize.
        args["resize_interpolation"] = "bilinear" if v3 and r.method in {STATIC, "fate"} else "bicubic"
        args["full_ckpt" if v3 else "source_ckpt"] = ckpt
        return command("tasks.classification.eval_tta_ood", **args)

    # The ImageNet-C runner uses the original underscore-style flags.
    args.update(
        data=paths["imagenet"], output=out, gpu=0, corruptions="gaussian_noise" if smoke else "common"
    )
    if method in ("tent", "eata", "sar"):
        args["baseline_lr"] = r.lr
    argv = command("tasks.classification.eval_tta", **args)
    return argv + [
        "--exp_type",
        "normal",
        "--test_batch_size",
        "64",
        "--data_corruption",
        str(paths[r.target]),
        "--full_ckpt" if v3 else "--source_ckpt",
        str(ckpt),
        "--drop_path_rate",
        str(drop),
        "--consistency_lr",
        str(r.lr),
    ]


def segmentation(r, paths, ckpt, out, cache, smoke):
    edge = 1008 if r.backbone == "dinov2" else 1024
    conditions = {"acdc": "fog,night,rain,snow", "cityscapes-c": "common", "wilddash2": "wilddash2"}
    args = dict(
        checkpoint=ckpt,
        dataset=r.target.replace("-", "_"),
        conditions=conditions[r.target],
        eval_size=[edge] * 2,
        eval_stride=[edge * 3 // 4] * 2,
    )
    args[r.target + "-root"] = paths[r.target]
    if r.method == "hybrid-tta":
        from tta_library.hybrid_tta_provenance import capture_code_provenance

        if smoke and r.target != "acdc":
            raise ValueError("Use acdc for the ten-image Hybrid-TTA example.")
        if smoke:
            args["conditions"] = "fog"
        return command(
            "tasks.segmentation.eval_hybrid_tta",
            **args,
            expected_checkpoint_sha256=r.checkpoint["sha256"],
            expected_code_bundle_sha256=capture_code_provenance()["bundle_sha256"],
            phase="smoke10" if smoke else "full",
            job_key=r.key,
            output=out / "hybrid.json",
            learning_rate=r.lr,
            seed=42,
            max_samples=10 if smoke else 0,
            expected_samples=10 if smoke else r.samples,
        )
    method = {"noadapt": "no_adapt", "fate": "consistency", "eata": "eata_fisher"}.get(r.method, r.method)
    if r.method != STATIC:
        args[("consistency" if r.method == "fate" else r.method) + "_lr"] = r.lr
    if r.method == "fate":
        args.update(
            consistency_loss="hard_ce",
            drop_path_rate=0.1 if r.backbone == "dinov3" else -1,
            consistency_independent_drop_path=r.backbone == "dinov3",
        )
    return command(
        "tasks.segmentation.eval_tta",
        **args,
        method=method,
        output_dir=out,
        reset_each_condition=True,
        max_batches=1 if smoke else 0,
        seed=2021,
        eata_fisher_path=cache,
        workers=2,
    )


def mic_manifest(r, paths, ckpt, out):
    """Bind the portable MIC stream specification to the local checkpoint and splits."""
    spec = json.loads(json.dumps(MIC))
    indoor = r.target == "nyu-c"
    name = "nyu_c_s5" if indoor else "kitti_c_s5"
    spec["source_checkpoints"] = {name: {r.model: {"path": str(ckpt), "sha256": r.checkpoint["sha256"]}}}
    data = spec["datasets"][name]["data_fingerprints"]
    if indoor:
        data["corruption_index"]["path"] = str(paths["nyu-c"] / "index.tsv")
        data["clean_test_split"]["path"] = str(paths["nyu"] / "nyu_test.txt")
    else:
        data["eigen_test_split"]["path"] = str(paths["kitti-splits"] / "eigen_test_files_with_gt.txt")
    (out / "mic.json").write_text(json.dumps(spec, indent=2))


def depth(r, paths, ckpt, out, cache, smoke):
    indoor = r.target == "nyu-c"
    v3 = r.backbone == "dinov3"
    stream = MIC["datasets"]["nyu_c_s5" if indoor else "kitti_c_s5"]
    domains = stream["selection"]["corruptions"][:1] if smoke else stream["full"]["corruptions"]
    args = dict(
        source_checkpoint=ckpt,
        output_dir=out,
        lr=r.lr,
        batch_size=1,
        corruptions=",".join(domains),
        max_samples_per_domain=1 if smoke else 0,
    )
    if indoor:
        args.update(nyu_root=paths["nyu"], nyuc_root=paths["nyu-c"])
    else:
        args.update(
            kitti_c_root=paths["kitti-c"],
            val_split=paths["kitti-splits"] / "eigen_test_files_with_gt.txt",
            val_depth_root=paths["kitti-depth"] / "val",
            train_depth_root=paths["kitti-depth"] / "train",
        )
    if r.method == "mic":
        args.update(max_samples_per_domain=10 if smoke else 0)
        return command(
            "tasks.depth.eval_mic_nyuc" if indoor else "tasks.depth.eval_mic_kitti_c",
            **args,
            vfm=r.model,
            expected_checkpoint_sha256=r.checkpoint["sha256"],
            protocol_manifest=out / "mic.json",
            phase="gate" if smoke else "full",
            seed=1,
            run_id="mic",
            job_key=r.key,
            expected_samples=10 if smoke else r.samples,
        )
    method = {
        "noadapt": "no_adapt",
        "fate": "kl" if indoor and v3 else "soft_kl",
        "eata": "eata_fisher_fallback",
        "sar": "sar_fallback",
    }.get(r.method, r.method)
    args.update(method=method, eata_fisher_path=cache, seed=321, severities=5)
    if not v3:
        args["vfm"] = r.model
    if indoor:
        module = "eval_tta_nyudepth2_c" if v3 else "eval_vfm_tta"
        if v3:
            args["kl_independent_drop_path"] = r.method == "fate"
        else:
            args.update(
                setting="nyudepth2_c",
                run_id="nyu",
                manifest_path=out / "manifest.json",
                nyu_split=paths["nyu"] / "nyu_test.txt",
                gate="gate5_full_run",
            )
    else:
        module = "eval_dinov3_kitti_c_tta" if v3 else "eval_vfm_kitti_c_tta"
    return command("tasks.depth." + module, **args)


def detection(r, paths, ckpt, out, cache, smoke):
    dataset = {"coco-c": "coco", "coco-o": "coco-o", "pascal-c": "pascal"}[r.target]
    args = dict(
        checkpoint=ckpt,
        dataset=dataset,
        lr=r.lr,
        seed=2021,
        coco_root=paths["coco"],
        cococ_root=paths["coco-c"],
        cocoo_root=paths["coco-o"],
        pascal_root=paths["pascal"],
        pascalc_root=paths["pascal-c"],
        split="test" if dataset == "pascal" else "val2017",
        output_dir=out,
        run_name="eval",
    )
    if r.method in ("whw", "fate+whw"):
        module = "eval_whw_fate" if r.method == "fate+whw" else "eval_whw"
        return command(
            "tasks.detection2d." + module,
            **args,
            batch_size=4,
            drop_path_rate=0.1,
            phase="gate" if smoke else "full",
            max_batches=1 if smoke else 0,
            source_stats=cache,
            expected_checkpoint_sha256=r.checkpoint["sha256"],
            expected_source_stats_sha256=sha256(cache) if cache.is_file() else "<source-stats-sha256>",
        )
    method = {"noadapt": "no_adapt", "eata": "eata_fisher", "sar": "sar_fallback", "fate": "soft_kl"}.get(
        r.method, r.method
    )
    return command(
        "tasks.detection2d.eval_tta",
        **args,
        method=method,
        reset_each_condition=True,
        detection_prob_model="categorical" if r.method in ("fate", STATIC) else "bernoulli",
        adapt_optimizer="adam" if r.method == "fate" else "sgd",
        tta_score_thresh=0.05 if r.method == "spa" else 0.001,
        eata_fisher_path=cache,
        max_batches=1 if smoke else 0,
        workers=2,
    )


def auxiliary(r, paths, ckpt):
    """EATA Fisher diagonals and WHW feature statistics use the same source weights."""
    folder = paths["output"] / "source_stats" / r.source / r.backbone
    if r.method in ("whw", "fate+whw"):
        path = folder / "whw.pth"
        return path, command(
            "tasks.detection2d.precompute_whw_source_stats",
            checkpoint=ckpt,
            output=path,
            coco_root=paths["coco"],
            expected_checkpoint_sha256=r.checkpoint["sha256"],
        )
    if r.method != "eata" or r.task == "classification":
        return None, None
    path = folder / "fisher.pth"
    if r.task == "segmentation":
        args = dict(
            checkpoint=ckpt,
            cityscapes_root=paths["cityscapes"],
            input_size=1008 if r.backbone == "dinov2" else 1024,
        )
    elif r.task == "detection":
        args = dict(checkpoint=ckpt, coco_root=paths["coco"])
    else:
        args = dict(
            vfm="dinov3b" if r.backbone == "dinov3" else r.model,
            source_dataset="nyu" if r.target == "nyu-c" else "kitti",
            source_checkpoint=ckpt,
            nyu_root=paths["nyu"],
            image_root=paths["kitti-raw"],
            kitti_root=paths["kitti-raw"],
            train_depth_root=paths["kitti-depth"] / "train",
            val_depth_root=paths["kitti-depth"] / "val",
            kitti_train_split=paths["kitti-splits"] / "eigen_train_files_with_gt.txt",
        )
    return path, command(f"scripts.compute_{r.task}_eata_fisher", **args, output=path)


EVALUATORS = {
    "classification": classification,
    "segmentation": segmentation,
    "depth": depth,
    "detection": detection,
}
