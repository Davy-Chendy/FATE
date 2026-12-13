"""Generate NYU-C using RoboDepth corruptions and NYUv2 test pairs.

Keep the scene layout under each corruption and severity. The index joins
each RGB file to its original metric depth map by relative path.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Iterable

import imagecorruptions.corruptions as imagecorruptions_impl
import numpy as np
from imagecorruptions import corrupt
from PIL import Image, ImageOps
from skimage.filters import gaussian as skimage_gaussian

NYUC_CORRUPTIONS = (
    "brightness",
    "dark",
    "contrast",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "elastic_transform",
    "color_quant",
    "gaussian_noise",
    "impulse_noise",
    "shot_noise",
    "iso_noise",
    "pixelate",
    "jpeg_compression",
)


def gaussian_compat(image, sigma=1, multichannel=None, **kwargs):
    """Compatibility shim for imagecorruptions with newer scikit-image.

    imagecorruptions 1.1.2 still calls skimage.filters.gaussian(...,
    multichannel=True), while scikit-image >=0.20 replaced that argument with
    channel_axis.
    """

    if multichannel is not None and "channel_axis" not in kwargs:
        kwargs["channel_axis"] = -1 if multichannel else None
    return skimage_gaussian(image, sigma=sigma, **kwargs)


imagecorruptions_impl.gaussian = gaussian_compat


def parse_csv(value: str, *, allowed: Iterable[str] | None = None) -> list[str]:
    if value == "all":
        if allowed is None:
            raise ValueError("'all' requires an allowed list")
        return list(allowed)
    out = [part.strip() for part in value.split(",") if part.strip()]
    if allowed is not None:
        unknown = sorted(set(out) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown values: {unknown}; allowed={list(allowed)}")
    return out


def load_nyu_pairs(nyu_root: Path, split_file: Path, limit: int = 0) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with split_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed NYU split line: {line!r}")
            rgb_rel, depth_rel = parts[:2]
            focal = parts[2] if len(parts) > 2 else ""
            rgb_path = nyu_root / rgb_rel
            depth_path = nyu_root / depth_rel
            if not rgb_path.is_file():
                raise FileNotFoundError(rgb_path)
            if not depth_path.is_file():
                raise FileNotFoundError(depth_path)
            rows.append({"rgb_rel": rgb_rel, "depth_rel": depth_rel, "focal": focal})
            if limit and len(rows) >= limit:
                break
    return rows


def poisson_gaussian_noise(x: np.ndarray, severity_index: int) -> Image.Image:
    c_poisson = 10 * [60, 25, 12, 5, 3][severity_index]
    x01 = np.array(x, dtype=np.float32) / 255.0
    x_noisy = np.clip(np.random.poisson(x01 * c_poisson) / c_poisson, 0, 1) * 255
    c_gauss = 0.1 * [0.08, 0.12, 0.18, 0.26, 0.38][severity_index]
    x01 = np.array(x_noisy, dtype=np.float32) / 255.0
    x_noisy = np.clip(x01 + np.random.normal(size=x01.shape, scale=c_gauss), 0, 1) * 255
    return Image.fromarray(np.uint8(x_noisy))


def imadjust(x: np.ndarray, a: float, b: float, c: float, d: float, gamma: float = 1.0) -> np.ndarray:
    denom = max(b - a, 1e-12)
    return (((x - a) / denom) ** gamma) * (d - c) + c


def low_light(image: np.ndarray, severity: int) -> Image.Image:
    c = [0.60, 0.50, 0.40, 0.30, 0.20][severity - 1]
    x01 = np.array(image, dtype=np.float32) / 255.0
    x_scaled = imadjust(x01, float(x01.min()), float(x01.max()), 0.0, c, gamma=2.0) * 255
    return poisson_gaussian_noise(x_scaled, severity - 1)


def color_quant(image: Image.Image, severity: int) -> Image.Image:
    bits = 5 - severity + 1
    return ImageOps.posterize(image, bits)


def iso_noise(image: np.ndarray, severity: int) -> Image.Image:
    c_poisson = 25
    x01 = np.array(image, dtype=np.float32) / 255.0
    x_noisy = np.clip(np.random.poisson(x01 * c_poisson) / c_poisson, 0, 1) * 255
    c_gauss = 0.7 * [0.08, 0.12, 0.18, 0.26, 0.38][severity - 1]
    x01 = np.array(x_noisy, dtype=np.float32) / 255.0
    x_noisy = np.clip(x01 + np.random.normal(size=x01.shape, scale=c_gauss), 0, 1) * 255
    return Image.fromarray(np.uint8(x_noisy))


def apply_corruption(image: Image.Image, corruption: str, severity: int) -> Image.Image:
    arr = np.asarray(image.convert("RGB"))
    if corruption == "dark":
        return low_light(arr, severity)
    if corruption == "color_quant":
        return color_quant(image.convert("RGB"), severity)
    if corruption == "iso_noise":
        return iso_noise(arr, severity)
    corrupted = corrupt(arr, corruption_name=corruption, severity=severity)
    return Image.fromarray(np.uint8(corrupted)).convert("RGB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nyu-root", type=Path, default=Path("data/NYU"))
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("data/NYU-C"))
    parser.add_argument("--corruptions", default="all")
    parser.add_argument("--severities", default="5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-interval", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    split_file = args.split_file or (args.nyu_root / "nyu_test.txt")
    corruptions = parse_csv(args.corruptions, allowed=NYUC_CORRUPTIONS)
    severities = [int(x) for x in parse_csv(args.severities)]
    if any(sev < 1 or sev > 5 for sev in severities):
        raise ValueError(f"severities must be in [1,5], got {severities}")

    random.seed(args.seed)
    np.random.seed(args.seed)

    pairs = load_nyu_pairs(args.nyu_root, split_file, limit=args.limit)
    args.output_root.mkdir(parents=True, exist_ok=True)
    index_path = args.output_root / "index.tsv"
    metadata_path = args.output_root / "metadata.json"

    written = 0
    skipped = 0
    records: list[dict[str, str | int]] = []
    total = len(pairs) * len(corruptions) * len(severities)

    for corruption in corruptions:
        for severity in severities:
            for pair in pairs:
                rgb_rel = pair["rgb_rel"]
                out_rel = Path(corruption) / str(severity) / rgb_rel
                out_path = args.output_root / out_rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.exists() and not args.force:
                    skipped += 1
                else:
                    image = Image.open(args.nyu_root / rgb_rel).convert("RGB")
                    corrupted = apply_corruption(image, corruption, severity)
                    corrupted.save(out_path, quality=95)
                    written += 1
                records.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "rgb_rel": rgb_rel,
                        "depth_rel": pair["depth_rel"],
                        "focal": pair["focal"],
                        "image_rel": str(out_rel),
                    }
                )
                done = written + skipped
                if args.log_interval > 0 and done % args.log_interval == 0:
                    print(
                        f"prepared {done}/{total} images (written={written}, skipped={skipped})",
                        flush=True,
                    )

    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["corruption", "severity", "rgb_rel", "depth_rel", "focal", "image_rel"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(records)

    metadata = {
        "dataset": "NYUDepth2-C-local",
        "source_nyu_root": str(args.nyu_root),
        "split_file": str(split_file),
        "output_root": str(args.output_root),
        "corruptions": corruptions,
        "severities": severities,
        "num_clean_images": len(pairs),
        "num_records": len(records),
        "written": written,
        "skipped": skipped,
        "seed": args.seed,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
