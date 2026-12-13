# Algorithm 1 in the code

Start with [`FATE.forward`](../tta_library/fate.py). It returns the full-path logits for the current batch and updates the model for the next one.

| Lines | Operation | Implementation |
| --- | --- | --- |
| 1–5 | Sample residual paths during supervised finetuning. Optimize the backbone and task head together. | [Source settings](../configs/source) · [ImageNet loop](../scripts/train_vfm_classification_source_head.py) |
| 6 | Restore source weights and enable updates to normalization scale and shift. | [`configure_model` and `collect_params`](../tta_library/fate.py) |
| 7–9 | Run the current full model in evaluation mode. Keep the prediction as a fixed anchor. | [`FATE.forward`](../tta_library/fate.py) |
| 10–11 | Turn on stochastic depth for the same images. Pair corresponding prediction units. | [Task readouts](#task-readouts) |
| 12 | Minimize KL from the detached anchor to the sampled path. Carry the update into the next batch. | [`fate_loss`](../tta_library/fate.py) · [Gradient test](../tests/test_fate.py) |

## Task readouts

| Task | One prediction unit | Where to read |
| --- | --- | --- |
| Classification | Class probabilities for one image | [`logits`](../tta_library/fate.py) |
| Segmentation | Pixel class with a one-hot anchor. Its KL objective reduces to cross-entropy. | [`forward_and_adapt_fate`](../tasks/segmentation/eval_tta.py) |
| Depth | Depth-bin probabilities at one spatial position | [`DepthAdapter._fate_step`](../tasks/depth/eval_vfm_tta.py) · [DINOv3 indoor](../tasks/depth/eval_tta_nyudepth2_c.py) · [DINOv3 outdoor](../tasks/depth/dinov3_kitti.py) |
| Detection | Class probabilities at a location selected by the full-path detector | [`DetectionTTAAdapter._fate_step`](../tasks/detection2d/eval_tta.py) |

[FATE+WHW](../tta_library/fate_whw.py) updates the WHW adapters. It combines equal weights of feature alignment and categorical FATE loss over a logical batch of four images.

## Check one update

```bash
python -m fate.smoke
python -m unittest discover -s tests
```

The [CPU example](../fate/smoke.py) uses a tiny residual branch with stochastic depth. It checks the emitted prediction against the original forward pass, records the tensors that changed and restores model and optimizer state. The gradient test checks the KL direction and the fixed anchor.
