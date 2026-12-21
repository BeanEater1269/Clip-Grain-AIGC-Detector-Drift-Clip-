# v2.0_pixel (model B): CLIP + 4 pixel signals

Signals: Laplacian variance, DCT low-band energy, DCT high-band energy, noise variance (greyscale,
v1's formulas). Everything else identical to `v2.0_base`. Epoch 5 kept, threshold 0.70 (chosen on val).

**Verdict: no gain internally, worse on the judge set. Dropped; kept only as a reference checkpoint.**

| | A `v2.0_base` | B `v2.0_pixel` | B vs A |
|---|---|---|---|
| Internal test accuracy / AUC | 95.4% / 0.991 | 95.3% / 0.991 | same |
| Internal test, mean of 15 damages | 94.3% | 93.9% | −0.4 |
| Judge clean accuracy / AUC | 88.9% / 0.976 | 85.6% / 0.965 | −3.3 |
| Judge clean, real called fake | 18.0% | 24.2% | +6.2 |
| Judge clean, fake missed | 4.1% | 4.7% | +0.6 |
| Judge damaged (1 random damage) accuracy | 87.5% | 84.1% | −3.4 |
| Judge damaged, real called fake | 21.1% | 26.6% | +5.5 |
| Judge damaged, `color_up` | 84.0% | 81.2% | −2.8 |

Worse than A on 14 of 15 damage types (all except `color_down`).

Why, and what was decided: see [../../EXPERIMENTS.md](../../EXPERIMENTS.md), section B.

Files: `eval/val.json`, `eval/test.json`, `eval/external_judge_coco_dalle3.json`,
`eval/external_judge_coco_dalle3_random1.json`; signal values at
`D:/TechJam-v2-data/cache/v2.0/features/<split>/pixel.npz`.
