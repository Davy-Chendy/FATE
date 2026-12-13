# Credits

## Backbones

FATE uses [DINOv3](https://github.com/facebookresearch/dinov3), [DINOv2](https://github.com/facebookresearch/dinov2), [BEiT](https://github.com/microsoft/unilm/tree/master/beit) and [iBOT](https://github.com/bytedance/ibot). The [checkpoint repository](https://huggingface.co/Davy-Chendy/FATE/tree/main/licenses) includes the upstream model terms. DINOv3 materials and derivatives are distributed under the [DINOv3 License](../licenses/DINOv3.md).

## Adaptation methods

| Implementation | Reference | Upstream terms |
| --- | --- | --- |
| [Tent](../tta_library/tent.py) | [Wang et al., ICLR 2021](https://github.com/DequanWang/tent) | [MIT](../licenses/tent.txt) |
| [EATA](../tta_library/eata.py) | [Niu et al., ICML 2022](https://github.com/mr-eggplant/EATA) | [License](../licenses/EATA.txt) |
| [SAR](../tta_library/sar.py) | [Niu et al., ICLR 2023](https://github.com/mr-eggplant/SAR) | [BSD 3-Clause](../licenses/SAR.txt) |
| [SAM optimizer](../tta_library/sam.py) | [David Samuel's PyTorch implementation](https://github.com/davda54/sam) | [MIT](../licenses/SAM.txt) |

- [SPA](../tta_library/spa.py) follows Niu et al., *Self-Bootstrapping for Versatile Test-Time Adaptation*.
- [Hybrid-TTA](../tta_library/hybrid_tta.py) follows Park et al., *Hybrid-TTA: Continual Test-Time Adaptation via Dynamic Domain Shift Detection*.
- [MIC](../tta_library/mic_depth.py) follows Sójka et al., *Adaptive Monocular Depth Estimation with Masked Image Consistency*.
- [WHW](../tta_library/whw.py) follows Yoo et al., *What, How, and When Should Object Detectors Update in Continually Changing Test Domains?*

The [data guide](data.md) links each benchmark and its preparation instructions.

## Artwork

The [method overview](../assets/method.png) is Figure 1 from the FATE paper. The README stickers are AI-generated fan art of Saber, Rin Tohsaka and Sakura Matou from TYPE-MOON's *Fate/stay night*.
