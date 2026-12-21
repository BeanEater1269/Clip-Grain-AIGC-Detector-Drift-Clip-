# v2.0_drift (model D): CLIP + CLIP drift

Signal `drift`: add a tiny fixed noise pattern to the image (σ = 1% of the pixel range, seed 1234),
run CLIP again, and take the cosine similarity between the two CLIP readings (1 number). No pixel
signals, no xcorr. Everything else identical to `v2.0_base`. Epoch 8 kept, threshold 0.36 (chosen
on val).

**Verdict: no gain on our own data, worse on the judge set (more reals called fake), clean and
damaged. Dropped.**

| | A `v2.0_base` | D `v2.0_drift` | D vs A |
|---|---|---|---|
| Val accuracy (clean) | 95.6% | 95.2% | −0.4 |
| Internal test accuracy / AUC | 95.4% / 0.991 | 95.0% / 0.990 | −0.4 |
| Internal test, mean of 15 damages | 94.3% | 94.0% | −0.3 |
| Judge clean accuracy / AUC | 88.9% / 0.976 | 86.9% / 0.970 | −2.0 |
| Judge clean, real called fake / fake missed | 18.0% / 4.1% | 21.8% / 4.5% | +3.8 / +0.4 |
| Judge damaged accuracy / AUC | 87.5% / — | 85.3% / 0.963 | −2.2 |
| Judge damaged, real called fake / fake missed | 21.1% / 3.9% | 24.3% / 5.0% | +3.2 / +1.1 |
| Drop clean → damaged | −1.4 | −1.5 | about the same |
| Right→wrong / wrong→right when damaged | 154 / 102 | 156 / 100 | about the same |
| Damage types where worse than A | — | 11 of 15 | |
| Judge damaged, `blur_s0.5` | 90.6% | 83.6% | −7.0 |
| Judge damaged, `noise_s0.1` | 84.3% | 79.6% | −4.7 |
| Judge damaged, `jpeg_q30` | 86.9% | 82.0% | −4.9 |
| Judge damaged, `color_up` | 84.0% | 83.2% | −0.8 |

Per-damage numbers use ~250 images each, so each is only known to about ±4 points.

Drift on its own barely separates real from fake: clean-image AUC 0.57 on val (0.60 on test),
0.53 over all 16 versions; median 0.970 real vs 0.963 fake on val, with a spread (std ≈ 0.043)
about six times the gap.

See [../../EXPERIMENTS.md](../../EXPERIMENTS.md), section D.

Files: `eval/val.json`, `eval/test.json`, `eval/external_judge_coco_dalle3.json`,
`eval/external_judge_coco_dalle3_random1.json`; drift values at
`D:/TechJam-v2-data/cache/v2.0/features/<split>/drift.npz`; logs in `D:/TechJam-v2-data/logs/`
(`drift_v2.0.log`, `train_v2.0_drift.log`, `judge_*_v2.0_drift.log`).
