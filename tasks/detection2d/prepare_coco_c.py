"""Generate a local COCO-C style corrupted COCO2017 val split.

This prepares corrupted images while reusing the original COCO annotations.
It intentionally writes to a separate output root so the clean COCO2017 layout
stays untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_CORRUPTIONS = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)


def patch_imagecorruptions_for_new_skimage() -> None:
    """Compatibility shim for imagecorruptions 1.1.2 on newer dependencies."""

    try:
        import imagecorruptions.corruptions as corruptions
        import skimage.filters
    except Exception:
        return

    if not hasattr(corruptions.np, "float_"):
        corruptions.np.float_ = np.float64

    def gaussian(image, sigma=1, multichannel=None, **kwargs):
        if multichannel is not None and "channel_axis" not in kwargs:
            kwargs["channel_axis"] = -1 if multichannel else None
        return skimage.filters.gaussian(image, sigma=sigma, **kwargs)

    corruptions.gaussian = gaussian


def parse_csv(value: str, allowed: tuple[str, ...] | None = None) -> list[str]:
    if value == "all":
        if allowed is None:
            raise ValueError("'all' requires an allowed list")
        return list(allowed)
    out = [part.strip() for part in value.split(",") if part.strip()]
    if allowed is not None:
        unknown = sorted(set(out) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown corruptions: {unknown}; allowed={list(allowed)}")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/COCO2017"))
    parser.add_argument("--output-root", type=Path, default=Path("data/COCO-C"))
    parser.add_argument("--split", default="val2017")
    parser.add_argument("--corruptions", default="all")
    parser.add_argument("--severities", default="5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--skip-index-metadata",
        action="store_true",
        help="Write only corrupted images. Useful for parallel disjoint shards.",
    )
    return parser.parse_args()


def validate_clean_split(coco_root: Path, split: str) -> list[Path]:
    image_root = coco_root / split
    annotation_path = coco_root / "annotations" / f"instances_{split}.json"
    if not image_root.is_dir():
        raise FileNotFoundError(image_root)
    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)
    images = sorted(image_root.glob("*.jpg"))
    if split == "val2017" and len(images) != 5000:
        raise RuntimeError(f"Expected 5000 val2017 images, found {len(images)}")
    if split == "train2017" and len(images) != 118287:
        raise RuntimeError(f"Expected 118287 train2017 images, found {len(images)}")
    return images


def save_corrupted(array: np.ndarray, output_path: Path, quality: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(output_path, quality=quality)


def main() -> int:
    args = parse_args()
    np.random.seed(args.seed)
    patch_imagecorruptions_for_new_skimage()
    from imagecorruptions import corrupt

    corruptions = parse_csv(args.corruptions, DEFAULT_CORRUPTIONS)
    severities = [int(x) for x in parse_csv(args.severities)]
    images = validate_clean_split(args.coco_root, args.split)
    if args.limit > 0:
        images = images[: args.limit]
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= index < num_shards")
    images = images[args.shard_index :: args.num_shards]

    args.output_root.mkdir(parents=True, exist_ok=True)
    index_path = args.output_root / "index.tsv"
    metadata_path = args.output_root / "metadata.json"
    start = time.time()
    total = len(images) * len(corruptions) * len(severities)
    written = 0
    skipped = 0
    records = []

    for corruption in corruptions:
        for severity in severities:
            for image_idx, image_path in enumerate(images, start=1):
                rel = Path(corruption) / str(severity) / args.split / image_path.name
                output_path = args.output_root / rel
                if output_path.is_file():
                    skipped += 1
                else:
                    image = Image.open(image_path).convert("RGB")
                    array = np.asarray(image)
                    corrupted = corrupt(array, corruption_name=corruption, severity=severity)
                    save_corrupted(corrupted, output_path, args.jpeg_quality)
                    written += 1
                records.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "split": args.split,
                        "image_id": image_path.stem,
                        "image_rel": str(rel),
                        "clean_image_rel": str(Path(args.split) / image_path.name),
                        "annotation_rel": f"annotations/instances_{args.split}.json",
                    }
                )
                done = written + skipped
                if args.log_interval > 0 and (done == 1 or done % args.log_interval == 0 or done == total):
                    elapsed = time.time() - start
                    rate = done / max(elapsed, 1e-6)
                    eta = (total - done) / max(rate, 1e-6)
                    print(
                        f"progress {done}/{total} corruption={corruption} severity={severity} "
                        f"image={image_idx}/{len(images)} written={written} skipped={skipped} "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                        flush=True,
                    )

    if not args.skip_index_metadata:
        with index_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "corruption",
                    "severity",
                    "split",
                    "image_id",
                    "image_rel",
                    "clean_image_rel",
                    "annotation_rel",
                ],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(records)

    metadata = {
        "coco_root": str(args.coco_root),
        "output_root": str(args.output_root),
        "split": args.split,
        "corruptions": corruptions,
        "severities": severities,
        "num_clean_images": len(images),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "num_records": len(records),
        "written": written,
        "skipped": skipped,
        "seconds": time.time() - start,
        "index": str(index_path),
        "annotation": str(args.coco_root / "annotations" / f"instances_{args.split}.json"),
    }
    if not args.skip_index_metadata:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
