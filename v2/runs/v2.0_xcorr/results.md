# v2.0_xcorr (model C): CLIP + cross-channel noise correlation

Signal `xcorr`: corr(R,G), corr(G,B), corr(R,B) of the per-channel noise residuals (channel minus a
σ=1 Gaussian blur), on the colour 512×512 image CLIP sees. No pixel signals, no drift. Everything
else identical to `v2.0_base`. Epoch 9 kept, threshold 0.50 (chosen on val).

**Verdict: overall a tie with the base model (all differences within noise); clearly better on
brightened images (`color_up`) and slightly more stable under damage.**

| | A `v2.0_base` | C `v2.0_xcorr` | C vs A |
|---|---|---|---|
| Internal test accuracy / AUC | 95.4% / 0.991 | 94.9% / 0.990 | −0.5 |
| Internal test, mean of 15 damages | 94.3% | 93.9% | −0.4 |
| Judge clean accuracy / AUC | 88.9% / 0.976 | 88.6% / 0.973 | −0.4 |
| Judge clean, real called fake / fake missed | 18.0% / 4.1% | 18.5% / 4.4% | about the same |
| Judge damaged accuracy | 87.5% | 87.3% | −0.2 |
| Judge damaged, real called fake / fake missed | 21.1% / 3.9% | 20.3% / 5.1% | −0.8 / +1.2 |
| Drop clean → damaged | −1.4 | −1.2 | smaller |
| Right→wrong / wrong→right when damaged | 154 / 102 | 126 / 81 | fewer flips |
| Judge damaged, `color_up` | 84.0% (reals called fake 31.6%) | **87.2%** (23.1%) | **+3.2** |
| Judge damaged, `noise_s0.1` | 84.3% | 85.5% | +1.2 |
| Judge damaged, `resize_0.25` | 89.2% | 85.8% | −3.4 |

Per-damage numbers use ~250 images each, so each is only known to about ±4 points.

Signal values are squeezed (0.97–0.99 for almost every image; clean `xcorr_rg` median 0.981 real
vs 0.979 fake on train), as expected after the resize to 512 and the JPEG-95 4:2:0 pass.

See [../../EXPERIMENTS.md](../../EXPERIMENTS.md), section C.

Files: `eval/val.json`, `eval/test.json`, `eval/external_judge_coco_dalle3.json`,
`eval/external_judge_coco_dalle3_random1.json`; signal values at
`D:/TechJam-v2-data/cache/v2.0/features/<split>/xcorr.npz`.
