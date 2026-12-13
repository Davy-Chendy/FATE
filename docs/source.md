# Source finetuning

For direct Table 1 evaluation, `--download` loads the [finetuned source checkpoints](https://huggingface.co/Davy-Chendy/FATE). To train a source model yourself, choose one of the 20 settings below.

## Pretrained backbones

Save the upstream weights in `checkpoints/pretrained/` using these filenames. The [digest list](../configs/pretrained.sha256) identifies the exact initializations.

| Name | Upstream model | Local filename |
| --- | --- | --- |
| `dinov3` | [DINOv3 ViT-B/16, LVD-1689M](https://github.com/facebookresearch/dinov3) | `dinov3_vitb16_pretrain.pth` |
| `dinov2` | [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) | `dinov2_vitb14_pretrain.pth` |
| `beit` | [BEiT Base, 224, ImageNet-22K to 1K](https://github.com/microsoft/unilm/tree/master/beit) | `beit_base_patch16_224_pt22k_ft22kto1k.pth` |
| `ibot` | [iBOT ViT-B/16 teacher](https://github.com/bytedance/ibot) | `ibot_vitb16_checkpoint_teacher.pth` |

Run `python -m scripts.setup_dinov3` for DINOv3 and KITTI training. This fetches the [pinned DINOv3 revision](https://github.com/facebookresearch/dinov3/tree/6e50ab28b75133230b6cc3a846a8adc3c300b27d) and applies the [stochastic depth and depth training changes](../patches/dinov3.patch).

## Train one model

Set the source directories in [your local paths file](data.md). Each [TOML recipe](../configs/source) combines shared task settings with the section named for your backbone. The backbone and head train together with stochastic depth at 0.1.

```bash
python -m fate train --task classification --backbone dinov2 --dry-run
python -m fate train --task classification --backbone dinov2
```

| Recipe | Data | Schedule | Checkpoint used for evaluation |
| --- | --- | --- | --- |
| [`classification`](../configs/source/classification.toml) | ImageNet-1K train and val | 10 epochs | DINOv3 best validation accuracy, other backbones final epoch |
| [`segmentation`](../configs/source/segmentation.toml) | Cityscapes train and val | 40,000 steps | Best validation mIoU |
| [`depth_indoor`](../configs/source/depth_indoor.toml) | NYUv2 | 38,400 steps | DINOv3 step 4,800, other backbones best AbsRel |
| [`depth_outdoor`](../configs/source/depth_outdoor.toml) | KITTI Eigen | 144,750 steps | DINOv3 and DINOv2 final step, BEiT and iBOT best AbsRel |
| [`detection`](../configs/source/detection.toml) | COCO 2017 train and val | 12 epochs | Best validation AP |

Training writes checkpoints and logs under `runs/source/`. DINOv3 indoor depth and detection use two visible GPUs through `torch.distributed.run`. The other recipes use one GPU. Each `--dry-run` prints the native trainer and all recipe overrides.

The published files contain the source model and task head with the settings required for inference. The [checkpoint index](../configs/checkpoints.tsv) lists their filenames, sizes and SHA-256 values. The `control/` folder holds a separate DINOv3 classification run trained with stochastic depth set to zero.
