"""Read native task outputs and export comparable Table 1 scores."""

import csv
import json
import statistics

from .config import TABLE


def load(path):
    return json.loads(path.read_text())


def one(root, pattern):
    files = list(root.rglob(pattern))
    if len(files) != 1:
        raise ValueError(f"Expected one {pattern} under {root}, found {len(files)}.")
    return files[0]


def score(run, root):
    if run.task == "classification":
        if run.target == "imagenet-c":
            result = load(one(root, "summary.json"))
            return result["average_top1"], result["num_samples"]
        result = load(root / "result.json")
        return result["top1"], result["num_samples"]
    if run.task == "segmentation":
        if run.method == "hybrid-tta":
            result = load(root / "hybrid.json")
            return result["final"]["mean_mIoU"], result["evaluated_samples"]
        result = load(one(root, "tta_*_results.json"))
        return result["final_revisit"]["mean_mIoU"], sum(x["samples"] for x in result["records"])
    if run.task == "depth":
        result = load(one(root, "results_*.json"))
        count = result.get("num_samples")
        if count is None:
            count = sum(d["num_samples"] for d in result["domains"])
        return result["mean"]["abs_rel"], count
    path = one(root, "summary.tsv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if rows[-1]["condition"] != "mean":
        raise ValueError(f"Expected a final mean row in {path}")
    count = rows[-1].get("num_images")
    if count is None:
        count = sum(load(path.parent / (d["condition"] + "_metrics.json"))["num_images"] for d in rows[:-1])
    return float(rows[-1]["COCO_bbox_AP"]), int(count)


def write_json(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False)
    temp = path.with_suffix(".tmp")
    temp.write_text(data + "\n")
    temp.replace(path)


def report(root):
    """Keep measured values separate from the published reference."""
    root.mkdir(parents=True, exist_ok=True)
    measured = {}
    for run in TABLE:
        result_path = root / run.key / "score.json"
        if result_path.exists():
            record = load(result_path)
            if (
                record["samples"] != run.samples
                or record["checkpoint"] != run.checkpoint["sha256"]
                or record["key"] != run.key
                or record["lr"] != run.lr
            ):
                raise ValueError(f"Check the saved configuration in {result_path}.")
            measured[run.key] = record["value"]
    groups = {}
    with (root / "scores.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["target", "backbone", "method", "metric", "reference", "measured", "delta"])
        for r in TABLE:
            val = measured.get(r.key)
            writer.writerow(
                [
                    r.target,
                    r.backbone,
                    r.method,
                    r.metric,
                    r.reference,
                    val if val is not None else "",
                    val - r.reference if val is not None else "",
                ]
            )
            groups.setdefault((r.task, r.method), []).append(r)
    lines = [
        "# Table 1",
        "",
        f"{len(measured)} of {len(TABLE)} results collected.",
        "",
        "Means use complete task rows. Each target and backbone pair has equal weight.",
        "",
        "| Task | Method | Metric | Coverage | Reference | Measured |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for (task, method), rows in groups.items():
        values = [measured[r.key] for r in rows if r.key in measured]
        digits = 4 if task == "depth" else 2
        reference = statistics.mean(r.reference for r in rows)
        avg = f"{statistics.mean(values):.{digits}f}" if len(values) == len(rows) else "—"
        lines.append(
            f"| {task} | {method} | {rows[0].metric} | {len(values)}/{len(rows)} | {reference:.{digits}f} | {avg} |"
        )
    (root / "table1.md").write_text("\n".join(lines) + "\n")
    print(f"Collected {len(measured)}/{len(TABLE)} results in {root}")
