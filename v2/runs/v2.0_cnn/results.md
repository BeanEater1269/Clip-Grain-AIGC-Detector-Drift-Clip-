# v2.0_cnn (model E): CLIP + grain CNN, trained jointly

Frozen CLIP ViT-L/14 (768 numbers) plus a small CNN on high-pass filtered pixels (128 numbers),
combined by a 896 → 128 → 128 → 1 head. CNN and head are trained together with DCPT; a CNN-only
head (128 → 1) gets its own DCPT loss at weight 0.3. Branch dropout: CNN off 25%, CLIP off 10%.
Random 256 crops in training, full 512 image at val/test/prediction. Epoch 8 kept, threshold 0.47
(chosen on val, rule `balanced`).

**Verdict: more accurate on clean outside images (best judge clean score so far), but not more
robust: under damage it ties with A and loses more from damage than A does.**

| | A `v2.0_base` | E `v2.0_cnn` | E vs A |
|---|---|---|---|
| Val accuracy (clean) | 95.6% | 95.4% (at 0.5) | about the same |
| Internal test accuracy / AUC | 95.4% / 0.991 | 95.5% / 0.991 | +0.1 |
| Internal test, real called fake / fake missed | 4.6% / 4.6% | 3.5% / 5.4% | −1.1 / +0.8 |
| Internal test, mean of 15 damages | 94.3% | 94.2% | −0.1 |
| **Judge clean accuracy / AUC** | 88.9% / 0.976 | **90.1% / 0.980** | **+1.1** |
| Judge clean, real called fake / fake missed | 18.0% / 4.1% | 16.5% / 3.4% | −1.5 / −0.7 |
| Judge clean, A right E wrong / E right A wrong | | 98 / 139 | McNemar p = 0.009 |
| **Judge damaged accuracy / AUC** | **87.5%** / 0.971 | 86.8% / 0.972 | −0.7 |
| Judge damaged, real called fake / fake missed | 21.1% / 3.9% | 22.1% / 4.4% | +1.0 / +0.5 |
| Judge damaged, A right E wrong / E right A wrong | | 158 / 132 | p = 0.14 (tie) |
| Drop clean → damaged | −1.4 | −3.3 | E loses more |
| Right→wrong / wrong→right when damaged | 154 / 102 | 180 / 61 | |
| Damage types where worse than A | | 10 of 15 (2 better, 3 tied) | |

Judge damaged by type (accuracy; ~240 images each, so each is only known to about ±4 points):

| Damage | A | E | E clean → damaged |
|---|---|---|---|
| jpeg_q90 | 88.4% | 86.2% | 89.7 → 86.2 |
| jpeg_q70 | 88.3% | 87.5% | 90.3 → 87.5 |
| jpeg_q50 | 83.7% | 83.3% | 88.0 → 83.3 |
| jpeg_q30 | 86.9% | 86.1% | 91.8 → 86.1 |
| blur_s0.5 | 90.6% | 88.1% | 88.5 → 88.1 |
| blur_s1.0 | 86.1% | 83.7% | 85.6 → 83.7 |
| blur_s2.0 | 89.5% | 89.1% | 92.9 → 89.1 |
| resize_0.5 | 88.0% | **91.0%** | 91.0 → 91.0 |
| resize_0.25 | 89.2% | 87.9% | 90.4 → 87.9 |
| noise_s0.02 | 90.4% | 87.7% | 91.2 → 87.7 |
| noise_s0.05 | 84.6% | 84.6% | 90.6 → 84.6 |
| noise_s0.1 | 84.3% | 82.6% | 91.5 → 82.6 |
| color_up | 84.0% | 84.0% | 89.6 → 84.0 |
| color_down | 90.0% | 90.0% | 88.8 → 90.0 |
| crop80 | 88.0% | **89.3%** | 90.5 → 89.3 |

CNN-only head (diagnostic, not used for decisions; accuracy at 0.5 since it has no val threshold):

| | AUC | accuracy at 0.5 | real called fake / fake missed |
|---|---|---|---|
| Val, epoch 8 (all 16 versions) | 0.703 | | |
| Internal test, clean | 0.762 | 68.5% | 45.7% / 17.3% |
| Internal test, all 16 versions | 0.704 | | |
| Judge clean | 0.744 | 62.3% | 60.7% / 14.6% |
| Judge damaged | 0.721 | 62.7% | 57.9% / 16.7% |

The CNN's own AUC barely drops from our test to the judge set, so it learned a signal that
carries over to new sources rather than a shortcut from our data. Damage lowers it only a little,
but it shifts the main score enough to push more judge reals over the threshold (16.5% → 22.1%).

Training per epoch (main val all-16 AUC / CNN-only val all-16 AUC): 1: 0.9805 / 0.565,
2: 0.9814 / 0.531, 3: 0.9847 / 0.580, 4: 0.9855 / 0.580, 5: 0.9863 / 0.644, 6: 0.9872 / 0.684,
7: 0.9869 / 0.695, **8: 0.9874 / 0.703**, 9: 0.9859 / 0.723, 10: 0.9872 / 0.738. About 6 min train +
7 min val per epoch, 2.0 GiB GPU memory. Only epoch 8 was saved.

See [../../EXPERIMENTS.md](../../EXPERIMENTS.md), section E.

Files: `model.pt`, `run.json`, `eval/test.json`, `eval/test_errors.csv`,
`eval/external_judge_coco_dalle3.json`, `eval/external_judge_coco_dalle3_random1.json` (+ prediction
CSVs, with `p_cnn_*` columns for the CNN-only score); logs in `D:/TechJam-v2-data/logs/`
(`train_v2.0_cnn.log`, `eval_v2.0_cnn_test.log`, `eval_v2.0_cnn_judge.log`,
`eval_v2.0_cnn_judge_random1.log`). No `eval/val.json`: val was scored during training only.
