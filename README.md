<div align="center">
  <img src="assets/fate.png" width="286" alt="Saber, Rin and Sakura gathering around a laptop">
  <h1>FATE</h1>
  <p><strong>Finetuning Vision Foundation Models to Unleash the Unified Test-Time Learning Ability</strong></p>
  <p>Deyu Chen*, Guohao Chen*, Shuaicheng Niu*, Qing Du, Mingkui Tan<br>
  <strong>AAAI-27</strong> · * Equal contribution</p>
  <p><a href="https://huggingface.co/Davy-Chendy/FATE">Checkpoints</a> ·
  <a href="docs/data.md">Data</a> ·
  <a href="docs/method.md">Algorithm 1</a> ·
  <a href="docs/source.md">Source training</a> ·
  <a href="#citation">Citation</a></p>
</div>

FATE trains a backbone and task head with stochastic depth. At test time, the model predicts with its full path, then uses the same input to bring a sampled path closer to that prediction.

## Quick start

Use Python 3.11 and a CUDA GPU for the benchmarks. The last command checks prediction, adaptation and reset on CPU.

```bash
git clone https://github.com/Davy-Chendy/FATE.git
cd FATE
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m fate.smoke
```

Extract [ImageNet-A](https://github.com/hendrycks/natural-adv-examples) into `data/imagenet-a/`, with one directory per synset, e.g. `data/imagenet-a/n01498041/`. For an existing dataset, set its [local path](docs/data.md).

```bash
python -m fate run --backbone dinov2 --target imagenet-a --download
python -m fate run --backbone dinov2 --target imagenet-a --method noadapt
python -m fate report
```

The first run downloads the DINOv2-B/14 classifier and verifies its SHA-256. Compare the two scores in `runs/table1/scores.tsv` with the paper's top-1 accuracy on 7,500 images.

| Backbone | Target | NoAdapt | FATE |
| --- | --- | ---: | ---: |
| DINOv2-B/14 | ImageNet-A | 33.93% | **43.33%** |

## Reproduce Table 1

[Browse all 308 settings](configs/table1.tsv) across `dinov3`, `dinov2`, `beit` and `ibot`. Each task includes NoAdapt, Tent, EATA, SAR, SPA and FATE.

| Task | Targets | Additional methods | Metric |
| --- | --- | --- | --- |
| Classification | `imagenet-c`, `imagenet-r`, `imagenet-a` | | Top-1 ↑ |
| Segmentation | `acdc`, `cityscapes-c`, `wilddash2` | `hybrid-tta` | mIoU ↑ |
| Depth | `nyu-c`, `kitti-c` | `mic` | AbsRel ↓ |
| Detection | `coco-c`, `coco-o`, `pascal-c` | `whw`, `fate+whw` | AP ↑ |

For DINOv3, run `python -m scripts.setup_dinov3` once. Prepare the [data for your methods](docs/data.md), then select a single result or a group.

```bash
python -m fate list --task detection --backbone dinov2
python -m fate run --target coco-o --backbone dinov2 --method fate+whw --download
python -m fate suite --task segmentation --method fate --download
```

`python -m fate suite --download` runs the full table. Add `--dry-run` to preview commands, or use `run --smoke` for a short check. See the [evaluation guide](docs/evaluation.md) for source statistics, run times and outputs.

## Citation

```bibtex
@inproceedings{chen2027fate,
  title     = {{FATE}: Finetuning Vision Foundation Models to Unleash the Unified Test-Time Learning Ability},
  author    = {Chen, Deyu and Chen, Guohao and Niu, Shuaicheng and Du, Qing and Tan, Mingkui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

[Implementation credits and upstream terms](docs/credits.md)
