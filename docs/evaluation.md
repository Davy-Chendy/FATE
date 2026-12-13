# Evaluate Table 1

Use the [data guide](data.md) to prepare the selected target. A run uses one GPU. Set `CUDA_VISIBLE_DEVICES` to choose it. DINOv3 uses the pinned implementation installed by `python -m scripts.setup_dinov3`.

## Choose a run

```bash
python -m fate list --target imagenet-r
python -m fate run --backbone dinov3 --target imagenet-r --smoke --download
python -m fate suite --backbone dinov2 --method fate --dry-run
python -m fate suite --backbone dinov2 --method fate --download
python -m fate report
```

Each [Table 1 entry](../configs/table1.tsv) fixes a target, backbone, method, learning rate, sample count and reference metric. The [recipe builder](../fate/recipes.py) passes those settings to the task evaluator. `run` defaults to FATE. `suite` accepts any combination of `--task`, `--target`, `--method` and `--backbone`.

On ImageNet-A and ImageNet-R, the DINOv3 FATE and NoAdapt recipes use bilinear resize. The other recipes use bicubic resize. Each output records the chosen interpolation.

## Weights and source statistics

`--download` fetches missing files from a [fixed revision](https://huggingface.co/Davy-Chendy/FATE/tree/0b9c25b7d1609c6d9ddb02fbebc9d8e0e7266d69). To stage a file separately, run `python -m fate fetch --target acdc --backbone dinov3`. Manual downloads follow the [same layout](../configs/checkpoints.tsv) under `checkpoints/fate/`. The runner checks the size and SHA-256 before evaluation.

| Method | Preparation |
| --- | --- |
| FATE, NoAdapt, Tent, SAR, SPA | Start from the source checkpoint and target data. |
| EATA | Estimate the Fisher diagonal on 2,000 source examples. Classification uses ImageNet validation. The other tasks use the matching training split and cache statistics in `runs/source_stats/`. |
| Hybrid-TTA | Use the segmentation split in its original order. The short check uses ten ACDC fog images. |
| MIC | Match the [split and corruption index](../configs/mic.json) for the chosen depth target. |
| WHW, FATE+WHW | Compute feature statistics on 2,000 COCO training images once per backbone. Both methods share this cache and use FP32. |

The runner prepares statistics on the first request. Depth uses the task-specific EATA and SAR fallback variants. Detection uses the SAR fallback variant. Each evaluator records its resolved settings alongside the metrics.

## Read the outputs

- `runs/smoke/` holds short checks. Each check uses a small prefix of the stream.
- `runs/table1/<target>/<backbone>/<method>/` holds one folder per attempt. Each contains `command.json` and native task metrics. The runner saves `score.json` after checking the sample count and metric.
- `runs/table1/scores.tsv` pairs each measurement with its paper value and signed difference. `runs/table1/table1.md` reports coverage for 28 rows and computes the mean when a row is complete.

Repeat a suite command to pick up the remaining cases. An interrupted case starts from its source checkpoint. Add `--rerun` to evaluate completed cases again. The attempt folders retain earlier measurements.

## Short checks on one GPU

These example measurements use FATE with DINOv2-B/14 on an NVIDIA A100 PCIe 40 GB, Python 3.11, PyTorch 2.11 and CUDA 13.0. Times include process startup with local weights. Memory values are the highest device readings sampled every 0.4 seconds.

| Target | `--smoke` time | Sampled device memory |
| --- | ---: | ---: |
| ImageNet-A | 8.1 s | 7,553 MiB |
| ACDC | 21.2 s | 4,233 MiB |
| NYU-C | 5.5 s | 3,905 MiB |
| COCO-O | 9.7 s | 6,301 MiB |

A full ImageNet-A FATE run took about 80 seconds in this environment. Repeated runs scored 43.31–43.33% top-1, a range of two images out of 7,500.
