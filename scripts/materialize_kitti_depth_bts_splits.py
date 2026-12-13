#!/usr/bin/env python3
"""Materialize BTS KITTI Eigen split files for KITTI depth training and evaluation."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_URL_PREFIX = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bts-zip", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/kitti_depth/bts")
    parser.add_argument("--smoke-train-drive", default="2011_09_26_drive_0001")
    parser.add_argument("--smoke-val-drive", default="2011_09_26_drive_0002")
    parser.add_argument("--max-smoke-train", type=int, default=96)
    parser.add_argument("--max-smoke-val", type=int, default=24)
    return parser.parse_args()


def load_split(zf: zipfile.ZipFile, filename: str) -> list[str]:
    text = zf.read(f"bts-master/train_test_inputs/{filename}").decode("utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def drive_from_line(line: str) -> str:
    image_path = line.split()[0]
    return image_path.split("/")[1].replace("_sync", "")


def has_depth(line: str) -> bool:
    fields = line.split()
    return len(fields) >= 2 and fields[1].lower() not in {"none", "null", "nan"}


def archive_url_for_drive(drive: str) -> str:
    return f"{RAW_URL_PREFIX}/{drive}/{drive}_sync.zip"


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    with zipfile.ZipFile(args.bts_zip) as zf:
        train = load_split(zf, "eigen_train_files_with_gt.txt")
        val = load_split(zf, "eigen_test_files_with_gt.txt")

    train_valid = [line for line in train if has_depth(line)]
    val_valid = [line for line in val if has_depth(line)]
    smoke_train = [line for line in train_valid if drive_from_line(line) == args.smoke_train_drive][
        : args.max_smoke_train
    ]
    smoke_val = [line for line in val_valid if drive_from_line(line) == args.smoke_val_drive][
        : args.max_smoke_val
    ]
    if not smoke_train:
        raise RuntimeError(f"No smoke train rows for {args.smoke_train_drive}")
    if not smoke_val:
        raise RuntimeError(f"No smoke val rows for {args.smoke_val_drive}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_lines(args.out_dir / "eigen_train_files_with_gt.txt", train)
    write_lines(args.out_dir / "eigen_test_files_with_gt.txt", val)
    write_lines(args.out_dir / "eigen_train_smoke_files_with_gt.txt", smoke_train)
    write_lines(args.out_dir / "eigen_val_smoke_files_with_gt.txt", smoke_val)

    all_drives = sorted({drive_from_line(line) for line in train_valid + val_valid})
    smoke_drives = sorted({drive_from_line(line) for line in smoke_train + smoke_val})
    write_lines(
        args.out_dir / "raw_archives_all.txt", [archive_url_for_drive(drive) for drive in all_drives]
    )
    write_lines(
        args.out_dir / "raw_archives_smoke.txt", [archive_url_for_drive(drive) for drive in smoke_drives]
    )

    manifest = {
        "schema_version": 1,
        "line_status": "source_preparation",
        "source": "BTS KITTI Eigen split files",
        "train_rows": len(train),
        "train_rows_with_depth": len(train_valid),
        "val_rows": len(val),
        "val_rows_with_depth": len(val_valid),
        "smoke_train_rows": len(smoke_train),
        "smoke_val_rows": len(smoke_val),
        "smoke_drives": smoke_drives,
        "all_raw_drives": all_drives,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
