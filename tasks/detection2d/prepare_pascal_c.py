"""Generate Pascal-C style corrupted VOC2007 test images.

This follows the same imagecorruptions protocol used for COCO-C, while reusing
the clean VOC annotations for evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from tasks.detection2d.prepare_coco_c import (
    DEFAULT_CORRUPTIONS,
    parse_csv,
    patch_imagecorruptions_for_new_skimage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-root", type=Path, default=Path("data/pascal_voc/VOCdevkit"))
    parser.add_argument("--output-root", type=Path, default=Path("data/pascal_voc/Pascal-C"))
    parser.add_argument("--year", default="2007")
    parser.add_argument("--split", default="test")
    parser.add_argument("--corruptions", default="all")
    parser.add_argument("--severities", default="5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def resolve_voc_root(root: Path, year: str) -> Path:
    candidates = [root / f"VOC{year}", root / "VOCdevkit" / f"VOC{year}", root]
    for candidate in candidates:
        if (candidate / "JPEGImages").is_dir() and (candidate / "ImageSets" / "Main").is_dir():
            return candidate
    raise FileNotFoundError(f"No VOC{year} layout found under {root}")


def load_split_images(voc_root: Path, split: str) -> list[Path]:
    split_file = voc_root / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(split_file)
    ids = [
        line.strip().split()[0]
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    images = [voc_root / "JPEGImages" / f"{sample_id}.jpg" for sample_id in ids]
    missing = [path for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} VOC images; first={missing[0]}")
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

    voc_root = resolve_voc_root(args.voc_root, args.year)
    corruptions = parse_csv(args.corruptions, DEFAULT_CORRUPTIONS)
    severities = [int(x) for x in parse_csv(args.severities)]
    images = load_split_images(voc_root, args.split)
    if args.limit > 0:
        images = images[: args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    index_path = args.output_root / "index.tsv"
    metadata_path = args.output_root / "metadata.json"
    records = []
    start = time.time()
    total = len(images) * len(corruptions) * len(severities)
    written = 0
    skipped = 0
    for corruption in corruptions:
        for severity in severities:
            image_root = args.output_root / corruption / str(severity) / "JPEGImages"
            for image_idx, image_path in enumerate(images, start=1):
                output_path = image_root / image_path.name
                if output_path.is_file():
                    skipped += 1
                else:
                    image = Image.open(image_path).convert("RGB")
                    corrupted = corrupt(np.asarray(image), corruption_name=corruption, severity=severity)
                    save_corrupted(corrupted, output_path, args.jpeg_quality)
                    written += 1
                records.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "split": args.split,
                        "image_id": image_path.stem,
                        "image_rel": str(output_path.relative_to(args.output_root)),
                        "clean_image_rel": str(image_path.relative_to(voc_root)),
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
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["corruption", "severity", "split", "image_id", "image_rel", "clean_image_rel"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(records)
    metadata = {
        "voc_root": str(voc_root),
        "output_root": str(args.output_root),
        "year": args.year,
        "split": args.split,
        "corruptions": corruptions,
        "severities": severities,
        "num_clean_images": len(images),
        "num_records": len(records),
        "written": written,
        "skipped": skipped,
        "seconds": time.time() - start,
        "index": str(index_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
