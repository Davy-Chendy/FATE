"""Run a single paper setting, a filtered suite, or a source recipe."""

import argparse
import math
import os
import shlex
import subprocess
import time

from .config import MODELS, ROOT, TABLE, local_paths, weights
from .data import GENERATORS, check_paths, prepare_command
from .recipes import EVALUATORS, auxiliary, mic_manifest
from .results import report, score, write_json


def execute(argv, dry_run, prepared=True):
    print(shlex.join(argv), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    env.pop("FATE_PREPARED", None)
    if prepared:
        env["FATE_PREPARED"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "external/dinov3"), env.get("PYTHONPATH", "")]
    )
    subprocess.run(argv, cwd=ROOT, env=env, check=True)


def run_one(run, p, args):
    smoke = args.smoke
    base = p["output"] / ("smoke" if smoke else "table1") / run.key
    ckpt = p["weights"] / run.checkpoint["file"]
    cache, prep = auxiliary(run, p, ckpt)
    if not args.dry_run:
        if (base / "score.json").exists() and not args.rerun:
            print(f"Already complete: {run.key}")
            return
        check_paths(run, p, cache)
        ckpt = weights(run, p, args.download)
    if cache and not cache.exists():
        if not args.dry_run:
            cache.parent.mkdir(parents=True, exist_ok=True)
        execute(prep, args.dry_run)
    # Keep each attempt separate, including interrupted streams and short checks.
    out = base / ("preview" if args.dry_run else f"run-{time.time_ns()}")
    argv = EVALUATORS[run.task](run, p, ckpt, out, cache, smoke)
    if not args.dry_run:
        out.mkdir(parents=True)
        if run.method == "mic":
            mic_manifest(run, p, ckpt, out)
        write_json(
            out / "command.json", {"argv": argv, "key": run.key, "checkpoint": run.checkpoint["sha256"]}
        )
    start = time.monotonic()
    execute(argv, args.dry_run)
    if args.dry_run:
        return
    value, count = score(run, out)
    if not math.isfinite(value):
        raise ValueError(f"Inspect the metric and inputs for {run.key}.")
    if smoke:
        print("Short check complete", run.key)
        return
    if count != run.samples:
        raise ValueError(f"{run.key} scored {count} samples. Expected {run.samples}.")
    write_json(
        base / "score.json",
        dict(
            key=run.key,
            metric=run.metric,
            value=value,
            samples=count,
            reference=run.reference,
            lr=run.lr,
            checkpoint=run.checkpoint["sha256"],
            seconds=time.monotonic() - start,
            attempt=out.name,
        ),
    )
    print(f"{run.key}  {run.metric} {value:.5f}  reference {run.reference:.5f}  samples {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("run", "suite", "list", "fetch"):
        cli = actions.add_parser(action)
        single = action in ("run", "fetch")
        cli.add_argument("--backbone", choices=MODELS, required=single)
        cli.add_argument("--target", choices=sorted({r.target for r in TABLE}), required=single)
        if action != "fetch":
            cli.add_argument(
                "--method", choices=sorted({r.method for r in TABLE}), default="fate" if single else None
            )
            cli.add_argument("--task", choices=sorted({r.task for r in TABLE}))
        if action in ("run", "suite"):
            cli.add_argument("--dry-run", action="store_true", help="Print commands only")
            cli.add_argument("--download", action="store_true", help="Download missing source checkpoints")
            cli.add_argument("--rerun", action="store_true", help="Evaluate completed cases again")
            cli.set_defaults(smoke=False)
            if single:
                cli.add_argument("--smoke", action="store_true", help="Run a short functional check")
    generate = actions.add_parser("prepare")
    generate.add_argument("--target", choices=GENERATORS, required=True)
    generate.add_argument("--dry-run", action="store_true")
    actions.add_parser("report")
    train = actions.add_parser("train")
    train.add_argument("--backbone", choices=MODELS, required=True)
    train.add_argument("--task", choices=sorted({r.source for r in TABLE}), required=True)
    train.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    p = local_paths()
    if args.action == "prepare":
        return execute(prepare_command(args.target, p), args.dry_run, prepared=False)
    if args.action == "report":
        return report(p["output"] / "table1")
    if args.action == "train":
        from .source import training_command

        return execute(training_command(args.task, args.backbone, p), args.dry_run, prepared=False)
    matches = [
        r
        for r in TABLE
        if all(
            getattr(args, k, None) in (None, getattr(r, k))
            for k in ("target", "backbone", "method", "task")
        )
    ]
    if not matches:
        parser.error("Choose a combination listed by python -m fate list.")
    if args.action == "fetch":
        print(weights(matches[0], p, True))
        return
    for r in matches:
        if args.action == "list":
            print(f"{r.key:<42} lr={r.lr:<9g}  {r.metric}={r.reference:g}")
        else:
            run_one(r, p, args)
    if args.action == "suite" and not args.dry_run:
        report(p["output"] / "table1")


if __name__ == "__main__":
    main()
