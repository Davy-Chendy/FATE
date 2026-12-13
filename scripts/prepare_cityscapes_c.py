#!/usr/bin/env python
"""Generate Cityscapes-C images from Cityscapes leftImg8bit images."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from imagecorruptions import corrupt, get_corruption_names
from PIL import Image
from tqdm import tqdm


def patch_imagecorruptions_compat():
    """Adapt imagecorruptions to newer skimage/numpy APIs."""

    import imagecorruptions.corruptions as corruptions_module
    from skimage.filters import gaussian as skimage_gaussian

    if not hasattr(np, "float_"):
        np.float_ = np.float64

    def gaussian_compat(
        image,
        sigma=1.0,
        *,
        mode="nearest",
        cval=0,
        preserve_range=False,
        truncate=4.0,
        multichannel=None,
        channel_axis=None,
        output=None,
        out=None,
    ):
        if multichannel is not None and channel_axis is None:
            channel_axis = -1 if multichannel else None
        if output is not None and out is None:
            out = output
        return skimage_gaussian(
            image,
            sigma=sigma,
            mode=mode,
            cval=cval,
            preserve_range=preserve_range,
            truncate=truncate,
            channel_axis=channel_axis,
            out=out,
        )

    corruptions_module.gaussian = gaussian_compat


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Cityscapes-C corruptions.")
    parser.add_argument("--cityscapes-root", default="data/segment-tta/cityscapes")
    parser.add_argument("--output-root", default="data/segment-tta/cityscapes-c")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--severity", type=int, default=5, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--corruptions", default="common")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_corruptions(spec: str):
    if spec in ("common", "all"):
        return list(get_corruption_names("common"))
    valid = set(get_corruption_names("common"))
    names = [name.strip() for name in spec.split(",") if name.strip()]
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise ValueError(f"Unknown corruption(s): {unknown}. Valid: {sorted(valid)}")
    return names


def link_gtfine(cityscapes_root: Path, corruption_root: Path):
    target = (cityscapes_root / "gtFine").resolve(strict=True)
    link = corruption_root / "gtFine"
    corruption_root.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.is_symlink() and not link.exists():
            raise FileNotFoundError(f"Check the gtFine symlink at {link}")
        return
    link.symlink_to(target, target_is_directory=True)


def build_tasks(args, corruption: str):
    source_root = Path(args.cityscapes_root) / "leftImg8bit" / args.split
    target_root = (
        Path(args.output_root) / f"severity_{args.severity}" / corruption / "leftImg8bit" / args.split
    )
    image_paths = sorted(source_root.glob("**/*_leftImg8bit.png"))
    tasks = []
    for image_path in image_paths:
        rel = image_path.relative_to(source_root)
        output_path = target_root / rel
        if output_path.exists() and not args.overwrite:
            continue
        tasks.append((str(image_path), str(output_path), corruption, args.severity))
    return tasks


def corrupt_one(task):
    image_path, output_path, corruption, severity = task
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(Image.open(image_path).convert("RGB"))
    corrupted = corrupt(image, corruption_name=corruption, severity=severity)
    Image.fromarray(corrupted.astype(np.uint8)).save(output)
    return output_path


def main():
    patch_imagecorruptions_compat()
    args = parse_args()
    cityscapes_root = Path(args.cityscapes_root)
    output_root = Path(args.output_root)
    corruptions = resolve_corruptions(args.corruptions)
    source_root = cityscapes_root / "leftImg8bit" / args.split
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)

    total_written = 0
    for corruption in corruptions:
        corruption_root = output_root / f"severity_{args.severity}" / corruption
        link_gtfine(cityscapes_root, corruption_root)
        tasks = build_tasks(args, corruption)
        if not tasks:
            print(f"{corruption}: already complete")
            continue
        print(f"{corruption}: generating {len(tasks)} images")
        if args.workers <= 1:
            for task in tqdm(tasks, desc=corruption):
                corrupt_one(task)
        else:
            with Pool(args.workers) as pool:
                for _ in tqdm(pool.imap_unordered(corrupt_one, tasks), total=len(tasks), desc=corruption):
                    pass
        total_written += len(tasks)
    print(f"Done. New images written: {total_written}")


if __name__ == "__main__":
    main()
