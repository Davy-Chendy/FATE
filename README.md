<div align="center">
  <img src="assets/fate.png" width="286" alt="Saber, Rin and Sakura gathering around a laptop">
  <h1>FATE</h1>
  <p><strong>Finetuning Vision Foundation Models to Unleash the Unified Test-Time Learning Ability</strong></p>
  <p>Deyu Chen*, Guohao Chen*, Shuaicheng Niu*, Qing Du, Mingkui Tan<br>
  <strong>AAAI-27</strong> · * Equal contribution</p>
  <p><a href="#quick-start">Quick start</a> ·
  <a href="https://huggingface.co/Davy-Chendy/FATE">Checkpoints</a> ·
  <a href="docs/data.md">Data</a> ·
  <a href="#reproduce-table-1">Table 1</a> ·
  <a href="docs/source.md">Source training</a> ·
  <a href="docs/method.md">Algorithm 1</a> ·
  <a href="#citation">Citation</a></p>
</div>

[FATE](tta_library/fate.py) finetunes a vision backbone and its task head with stochastic depth. At test time, the full model predicts each batch. FATE uses that prediction to supervise a sampled path on the same images, updating only the normalization scales and shifts for the next batch.

![Figure 1. FATE uses labeled examples during finetuning. At test time, the full path provides the anchor and a sampled path provides the probe for a source-free update.](assets/method.png)

## <img src="assets/saber.png" width="56" hspace="4" align="middle" alt="">Quick start

On ImageNet-R, FATE improves the top-1 accuracy of DINOv3-B/16 from 56.76% to **71.06%** (Table 1).

Use Python 3.11 and a CUDA GPU.

```bash
git clone https://github.com/Davy-Chendy/FATE.git
cd FATE
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.setup_dinov3
```

Extract the [ImageNet-R archive (2.2 GB)](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar) into `data/`, or [set the path to an existing `imagenet-r/` folder](docs/data.md).

```bash
python -m fate run --backbone dinov3 --target imagenet-r --download
python -m fate run --backbone dinov3 --target imagenet-r --method noadapt
python -m fate report
```

`runs/table1/scores.tsv` lists your NoAdapt and FATE scores on all 30,000 images.

For a [CPU example](docs/method.md#check-one-update) with synthetic inputs, run `python -m fate.smoke`.

## <img src="assets/rin.png" width="56" hspace="4" align="middle" alt="">Reproduce Table 1

[Browse all 308 settings](configs/table1.tsv) across `dinov3`, `dinov2`, `beit` and `ibot`. Each task includes NoAdapt, Tent, EATA, SAR, SPA and FATE.

| Task | Targets | Additional methods | Metric |
| --- | --- | --- | --- |
| Classification | `imagenet-c`, `imagenet-r`, `imagenet-a` | | Top-1 ↑ |
| Segmentation | `acdc`, `cityscapes-c`, `wilddash2` | `hybrid-tta` | mIoU ↑ |
| Depth | `nyu-c`, `kitti-c` | `mic` | AbsRel ↓ |
| Detection | `coco-c`, `coco-o`, `pascal-c` | `whw`, `fate+whw` | AP ↑ |

Prepare the [data for your methods](docs/data.md), then run a single setting or a suite.

```bash
python -m fate list --task detection --backbone dinov2
python -m fate run --target coco-o --backbone dinov2 --method fate+whw --download
python -m fate suite --task segmentation --method fate --download
```

`python -m fate suite --download` runs the full table. Add `--dry-run` to preview commands, or use `run --smoke` for a short check. See the [evaluation guide](docs/evaluation.md) for source statistics, run times and outputs.

## <img src="assets/sakura.png" width="56" hspace="4" align="middle" alt="">Citation

```bibtex
@inproceedings{chen2027fate,
  title     = {{FATE}: Finetuning Vision Foundation Models to Unleash the Unified Test-Time Learning Ability},
  author    = {Chen, Deyu and Chen, Guohao and Niu, Shuaicheng and Du, Qing and Tan, Mingkui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

[Implementation credits and upstream terms](docs/credits.md)
