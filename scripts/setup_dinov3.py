"""Check out the DINOv3 revision and apply the FATE training and sampling patch."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/dinov3"
PATCH = ROOT / "patches/dinov3.patch"
COMMIT = "6e50ab28b75133230b6cc3a846a8adc3c300b27d"


def git(*args, **kw):
    return subprocess.run(["git", "-C", str(SOURCE), *args], check=True, **kw)


def main():
    if not SOURCE.exists():
        SOURCE.mkdir(parents=True)
        git("init", "-q")
        git("remote", "add", "origin", "https://github.com/facebookresearch/dinov3.git")
    if not (SOURCE / ".git").exists():
        raise SystemExit("Choose an empty external/dinov3 directory or a Git checkout.")
    if not (SOURCE / "dinov3").is_dir():
        git("fetch", "--depth", "1", "origin", COMMIT)
        git("checkout", "--detach", COMMIT)
    if git("rev-parse", "HEAD", capture_output=True, text=True).stdout.strip() != COMMIT:
        raise SystemExit(f"Use DINOv3 revision {COMMIT} in {SOURCE}")
    try:
        git("apply", "--reverse", "--check", str(PATCH), capture_output=True)
    except subprocess.CalledProcessError:
        git("apply", "--check", str(PATCH))
        git("apply", str(PATCH))
    print("DINOv3 ready", COMMIT)


if __name__ == "__main__":
    main()
