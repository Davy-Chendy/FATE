"""Resolve local paths separately from the published scientific settings."""

import csv
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
HUB = "Davy-Chendy/FATE"
REVISION = "0b9c25b7d1609c6d9ddb02fbebc9d8e0e7266d69"
MODELS = {
    "dinov3": "dinov3_vitb16",
    "dinov2": "dinov2_vitb14",
    "beit": "beit_base_patch16",
    "ibot": "ibot_vitb16",
}


def read_tsv(name):
    with (CONFIG / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_paths():
    base = tomllib.loads((CONFIG / "paths.toml").read_text())
    local = Path(os.getenv("FATE_PATHS", CONFIG / "paths.local.toml"))
    if local.is_file() or "FATE_PATHS" in os.environ:
        updates = tomllib.loads(local.read_text())
        base["datasets"].update(updates.pop("datasets", {}))
        base.update(updates)
    roots = {k: (ROOT / Path(base[k]).expanduser()).resolve() for k in ("data", "weights", "output")}
    roots.update({k: roots["data"] / Path(v).expanduser() for k, v in base["datasets"].items()})
    return roots


@dataclass(frozen=True)
class Run:
    task: str
    backbone: str
    target: str
    method: str
    lr: float
    samples: int
    metric: str
    reference: float

    @property
    def key(self):
        return f"{self.target}/{self.backbone}/{self.method}"

    @property
    def source(self):
        return {"nyu-c": "depth_indoor", "kitti-c": "depth_outdoor"}.get(self.target, self.task)

    @property
    def model(self):
        return MODELS[self.backbone]

    @property
    def checkpoint(self):
        return CHECKPOINTS[self.source, self.backbone]


CHECKPOINTS = {(r["task"], r["backbone"]): r for r in read_tsv("checkpoints.tsv") if r["role"] == "main"}
TABLE = [
    Run(**{**r, "lr": float(r["lr"]), "samples": int(r["samples"]), "reference": float(r["reference"])})
    for r in read_tsv("table1.tsv")
]


def weights(run, paths, download=False):
    """Fetch one prepared checkpoint and check its identity before loading."""
    meta = run.checkpoint
    path = paths["weights"] / meta["file"]
    if not path.is_file() and download:
        from huggingface_hub import hf_hub_download

        hf_hub_download(HUB, meta["file"], revision=REVISION, local_dir=paths["weights"])
    if not path.is_file():
        raise FileNotFoundError(f"Place {meta['file']} under {paths['weights']} or pass --download.")
    if path.stat().st_size != int(meta["bytes"]) or sha256(path) != meta["sha256"]:
        raise ValueError(f"Verify the SHA-256 of {path} against configs/checkpoints.tsv.")
    return path
