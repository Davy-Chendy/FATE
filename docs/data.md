# Prepare the data

Start with the target for your run. The [default paths](../configs/paths.toml) use `data/` as the dataset root. To reuse a local dataset, copy the template and edit the matching entries.

```bash
cp configs/paths.toml configs/paths.local.toml
```

For example, these settings put the dataset root in your home directory and point ImageNet-A at a subdirectory.

```toml
data = "~/datasets"
weights = "checkpoints/fate"
output = "runs"

[datasets]
imagenet-a = "imagenet-a"
```

Paths inside `[datasets]` can also be absolute. The three top-level entries resolve from the repository root. Git ignores `configs/paths.local.toml`. Set `FATE_PATHS` to select another local TOML file.

## Classification

| Key | Source and layout | Images |
| --- | --- | ---: |
| `imagenet-a` | [ImageNet-A](https://github.com/hendrycks/natural-adv-examples) · `<synset>/<image>` | 7,500 |
| `imagenet-r` | [ImageNet-R](https://github.com/hendrycks/imagenet-r) · `<synset>/<image>` | 30,000 |
| `imagenet-c` | [ImageNet-C](https://github.com/hendrycks/robustness) · `<corruption>/5/<synset>/<image>` | 750,000 |

ImageNet-A and ImageNet-R use the [ImageNet-1K class order](../configs/imagenet1k.txt). For EATA, set `imagenet` to [ImageNet-1K](https://www.image-net.org/) with `val/<synset>/`. Source training also uses `train/<synset>/`.

## Segmentation

| Key | Source and layout | Images |
| --- | --- | ---: |
| `acdc` | [ACDC](https://acdc.vision.ee.ethz.ch/) · `rgb_anon/<weather>/train/` and `gt/<weather>/train/` for fog, night, rain and snow | 1,600 |
| `cityscapes-c` | `severity_5/<corruption>/` with `leftImg8bit/val/` and `gtFine/val/` | 7,500 |
| `wilddash2` | [WildDash2](https://wilddash.cc/) · `anonymized/`, `panoptic/`, `panoptic.json` and `random_split/validation.txt` | 638 |

Set `cityscapes` to [Cityscapes](https://www.cityscapes-dataset.com/) with `leftImg8bit/` and `gtFine/`. Generate `*_gtFine_labelTrainIds.png` with [cityscapesScripts](https://github.com/mcordts/cityscapesScripts). Cityscapes-C uses the validation split. EATA and source training use the training split.

```bash
python -m fate prepare --target cityscapes-c
```

## Depth

| Key | Source and layout | Images |
| --- | --- | ---: |
| `nyu-c` | `index.tsv` and `<corruption>/5/<scene>/<image>` | 9,810 |
| `kitti-c` | [RoboDepth KITTI-C](https://github.com/worldbench/RoboDepth/blob/main/docs/DATA_PREPARE.md) · `<corruption>/5/kitti_data/<image-path>` | 11,736 |

**NYUv2.** Place the RGB and depth pairs in `nyu` with [BTS](https://github.com/cleinc/bts) split files. Each row gives a relative RGB path, a relative depth path and a focal length. Evaluation uses `nyu_test.txt` with 654 pairs. EATA and source training use `nyu_train.txt`.

```bash
python -m fate prepare --target nyu-c
```

**KITTI Eigen.** Put [KITTI depth maps](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) under `kitti-depth/train/` and `kitti-depth/val/`. Use `eigen_test_files_with_gt.txt` in `kitti-splits`. The evaluation uses the 652 entries with metric ground truth across 18 corruptions. EATA and source training also use [raw frames](https://www.cvlibs.net/datasets/kitti/raw_data.php) under `kitti-raw/<date>/<drive>/` and `eigen_train_files_with_gt.txt`.

To create both split files in the default location, download the [BTS master archive](https://github.com/cleinc/bts/archive/refs/heads/master.zip) and run the command below. For a custom location, add `--out-dir` with the value of `kitti-splits`.

```bash
python -m scripts.materialize_kitti_depth_bts_splits --bts-zip bts-master.zip
```

## Detection

| Key | Source and layout | Images |
| --- | --- | ---: |
| `coco-c` | `<corruption>/5/val2017/` plus COCO validation annotations | 75,000 |
| `coco-o` | [COCO-O](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o) · `<domain>/val2017/` and `<domain>/annotations/instances_val2017.json` | 6,782 |
| `pascal-c` | `<corruption>/5/JPEGImages/` plus VOC 2007 annotations and test split | 74,280 |

Set `coco` to [COCO 2017](https://cocodataset.org/#download) with `val2017/` and `annotations/instances_val2017.json`. EATA, WHW, FATE+WHW and source training also use `train2017/` and `annotations/instances_train2017.json`. Set `pascal` to [VOCdevkit](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/) containing `VOC2007/{JPEGImages,Annotations,ImageSets/Main}`.

```bash
python -m fate prepare --target coco-c
python -m fate prepare --target pascal-c
```

The four generation commands write severity 5 to the configured target directories. Use `--dry-run` to inspect the paths first.
