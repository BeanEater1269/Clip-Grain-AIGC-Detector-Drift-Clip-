# v2 experiments log

One entry per trained model on manifest `v2.0` (40k images, 20k real / 20k fake; see
`configs/sources.yaml`). Every model uses the same setup unless noted:

- frozen CLIP ViT-L/14 + `ConcatClassifier` (768 [+ signals] → 128 → 128 → 1); E adds a small
  trainable CNN (see section E)
- DCPT: clean + 1 random of 15 damaged versions per image, plus a consistency term
- 10 epochs, seed 42; the epoch with the best val AUC over all 16 versions is kept
- threshold chosen **on val** (rule `balanced`); test and the judge set are never used to choose anything
- train/val use the size-balancing shrink plan (`scripts/02_manifest/plan_shrink.py`); test is untouched
- judge set = `external_test/judge_coco_dalle3` (1,808 COCO val2017 reals at 200px, 1,808 DALL·E 3 fakes),
  scored once per model, clean and with one fixed random damage per image (`--variants random1`;
  the damage depends only on the file name, so every model sees the identical damaged set)

## Results so far

| | A `v2.0_base` | B `v2.0_pixel` | C `v2.0_xcorr` | D `v2.0_drift` | E `v2.0_cnn` |
|---|---|---|---|---|---|
| Inputs | CLIP | CLIP + 4 pixel signals | CLIP + 3 cross-channel correlations | CLIP + CLIP drift | CLIP + grain CNN (trained jointly) |
| Epoch kept / threshold | 5 / 0.40 | 5 / 0.70 | 9 / 0.50 | 8 / 0.36 | 8 / 0.47 |
| Val accuracy (clean) | 95.6% | 95.0% | 95.4% | 95.2% | 95.4%* |
| Internal test accuracy / AUC | 95.4% / 0.991 | 95.3% / 0.991 | 94.9% / 0.990 | 95.0% / 0.990 | **95.5% / 0.991** |
| Internal test, mean of 15 damages | 94.3% | 93.9% | 93.9% | 94.0% | 94.2% |
| **Judge clean accuracy** | **88.9%** | 85.6% | 88.6% | 86.9% | **90.1%** |
| Judge clean AUC | 0.976 | 0.965 | 0.973 | 0.970 | **0.980** |
| Judge clean: real called fake / fake missed | 18.0% / 4.1% | 24.2% / 4.7% | 18.5% / 4.4% | 21.8% / 4.5% | **16.5% / 3.4%** |
| **Judge damaged accuracy** | **87.5%** | 84.1% | 87.3% | 85.3% | 86.8% |
| Judge damaged: real called fake / fake missed | 21.1% / 3.9% | 26.6% / 5.2% | 20.3% / 5.1% | 24.3% / 5.0% | 22.1% / 4.4% |
| Judge damaged, `color_up` only | 84.0% | 81.2% | **87.2%** | 83.2% | 84.0% |

\* E's val accuracy is at 0.5 (from the training log); the others are at their val-chosen threshold.

Reference, v1 (HEAD `checkpoints/final_model.pt`, old data, CLIP + 4 pixel + drift): judge clean
73.8% at threshold 0.5, with 44.5% of reals called fake and 8.0% of fakes missed.

## A: `v2.0_base` (control)

CLIP only, no extra signals. The new data and preprocessing alone moved the judge score from v1's
73.8% to 88.9%, and cut reals called fake from 44.5% to 18.0%.

- Under one random damage per judge image, accuracy drops only 1.4 points (88.9% → 87.5%); 154 images
  went right→wrong, 102 wrong→right.
- Worst damages: brighter colours (`color_up`: +20% brightness, contrast and saturation; 32% of
  reals called fake), strong noise, JPEG quality 50/30. Blur and resize do no harm. The same damages
  are also the worst on the internal test.
- **Remaining weak spot: small real photos.** 18% of the judge's 200px COCO reals are called fake,
  vs 4.6% of reals on our own test.
- Details: `runs/v2.0_base/judge_damaged_results.md`.

## B: `v2.0_pixel`: pixel signals don't help (dropped)

CLIP + v1's 4 pixel signals (Laplacian variance, DCT low/high band energy, noise variance; greyscale).

- **No gain internally** (test 95.3% vs 95.4%), **worse outside**: judge clean −3.3 points, damaged
  −3.4, with ~6 points more reals called fake. Worse than A on 14 of 15 damage types.
- Likely why: CLIP already captures what these measure, so they add nothing on our data, while their
  sharpness/detail/noise statistics don't carry over to the judge reals (200px COCO JPEGs enlarged to
  512, i.e. very low detail). B appears to have learned a "low detail + these noise stats → fake"
  pattern from our sources that doesn't hold for COCO.
- Consistent with v1, where the same signals gave only a small, uneven robustness gain.
- Kept as a checkpoint for reference; **not** used going forward. Drift was not added on top of B;
  it was later tried on its own as model D.
- Side observation: signal medians on **test** are much higher than on train/val (sharpness 274 vs
  140, noise 0.86 vs 0.36) because test is never shrunk. Expected by design, but it shows these
  signals directly "see" shrinking and resizing.

## C: `v2.0_xcorr`: cross-channel noise correlation (overall a tie with A; helps `color_up`)

CLIP + 3 numbers: correlation of the per-channel noise residuals (each of R, G, B minus a slightly
blurred copy), corr(R,G), corr(G,B), corr(R,B), computed on the same colour 512×512 image CLIP sees.

- Idea: camera sensors capture one colour per pixel and fill in the other two from neighbours
  (demosaicing), which links the fine grain across channels in a regular way; generators output RGB
  directly. A global brightness/saturation change barely moves this, so it might help with
  `color_up`, unlike a "how colourful" signal.
- Known risk: the resize to 512 and the final JPEG-95 (4:2:0 halves colour resolution) weaken
  pixel-level sensor traces and can make channel residuals correlated for every image; what is left
  may partly reflect JPEG history. The A-vs-C judge comparison is the test.

**Result (epoch 9, threshold 0.50):**

- As feared, the values are squeezed: 0.97–0.99 for nearly every image, and the real/fake medians
  differ only slightly (clean `xcorr_rg` 0.981 real vs 0.979 fake on train).
- **Overall it's a tie with A.** Internal test −0.5 points (94.9% vs 95.4%), judge clean −0.4
  (88.6% vs 88.9%), judge damaged −0.2 (87.3% vs 87.5%). Every difference is inside the noise
  (judge accuracy is only known to about ±1 point at n = 3,616).
- **It does what it was meant to on `color_up`:** 87.2% vs A's 84.0%, with reals called fake 23.1%
  vs 31.6%. It also loses less under damage overall: clean→damaged −1.2 points vs −1.4, and
  126 right→wrong flips vs 154. Caveat: only ~250 images per damage type, so ±4 points.
- Trade-off: slightly fewer reals called fake under damage (20.3% vs 21.1%) but slightly more fakes
  missed (5.1% vs 3.9%).
- Unlike B, it doesn't hurt generalisation, but it doesn't fix the main weak spot either: 18.5% of
  the judge's small COCO reals are still called fake (A: 18.0%).
- Details: `runs/v2.0_xcorr/results.md`.

## D: `v2.0_drift`: CLIP drift doesn't help (dropped)

CLIP + 1 number: add a tiny fixed noise pattern (σ = 1% of the pixel range, seed 1234) to the
image, run CLIP again, and take the cosine similarity between the two CLIP readings. Idea (a
simplified, non-learned take on RA-Det): CLIP's reading of a real photo is "stable" and barely
moves; a fake's might be more fragile. Unlike the other signals it needs a second CLIP pass per
image, in training (done once for all 640k cached files: ~4.5 h on the 4060) and at every
prediction (2× the CLIP time).

- **Weak on its own:** sorting val images by drift alone gives AUC 0.57 on clean images and 0.53
  over all 16 versions. Fakes do move slightly more (median 0.963 vs 0.970 for reals), but the
  spread between images (std ≈ 0.043) is about six times that gap.
- Likely why it weakens under damage: damage changes how much the nudge moves CLIP for reals and
  fakes alike. A blurred image has no fine detail, so the nudge stands out and drift drops; a noisy
  image already has grain, so the nudge adds little. Those swings bury the small real/fake gap.
- **No gain internally** (test 95.0% vs 95.4%, inside the noise), **worse outside**: judge clean
  86.9% vs 88.9% (−2.0), with reals called fake 21.8% vs 18.0% (+3.8, intervals barely touch);
  judge damaged 85.3% vs 87.5% (−2.2), reals called fake 24.3% vs 21.1%. Worse than A on 11 of 15
  damage types; largest losses on `blur_s0.5` (−7.0), `jpeg_q30` (−4.9), `noise_s0.1` (−4.7).
  Not more stable under damage either (drop −1.5 vs −1.4; flips 156/100 vs 154/102).
- Not tested, but a likely explanation: the judge's COCO reals are 200px images enlarged to 512,
  i.e. smooth like blurred images, so their drift looks "fake-like", and our training reals were
  mostly larger. The same small-real-photo weak spot that hurt B.
- Matches v1, where drift was part of the final model but its benefit was never clearly shown.
- Kept as a checkpoint for reference; **not** used going forward.
- Details: `runs/v2.0_drift/results.md`.

## E: `v2.0_cnn`: CLIP + grain CNN (more accurate on clean images, not more robust)

CLIP's 768 numbers plus 128 numbers from a small CNN that reads the image's fine grain, trained
together (CLIP stays frozen; the CNN and the head learn jointly).

- **CNN input:** high-pass filtered pixels (each channel minus a Gaussian-blurred copy, σ = 1, ×10),
  so it sees grain and edges, not colours or objects. Same JPEG-95 512×512 image CLIP sees.
- **CNN:** 4 stages of two 3×3 conv + BatchNorm + ReLU (widths 32/64/128/128, stage 1 keeps full
  resolution), global average → 128 numbers, LayerNorm. 583k learned values.
- **Head:** dropout 0.1 → (768 + 128) → 128 → 128 → 1. Plus a small CNN-only head (128 → 1).
- **Branch dropout:** in training the CNN branch is switched off 25% of the time and CLIP 10% (never
  both; the same switch for an image's clean and damaged copy), so the head can't rely on one side.
- **Loss:** DCPT on the main score + 0.3 × DCPT on the CNN-only score, so the CNN must learn
  something useful by itself.
- **Training:** random 256×256 crops (same position in the clean and damaged copy); val, test and
  prediction use the full 512 image. Batch 16 images, AdamW lr 1e-3, fp32, 10 epochs (~2.3 h on the
  4060). Epoch chosen by main val all-16 AUC, as for the other models.
- Code: `src/cnn_branch.py`, `scripts/05_train/train_fused.py`; `evaluate.py`, `eval_external.py`
  and `src/predictor.py` handle `model_type: fused_cnn` runs and also report the CNN-only score.

**Result (epoch 8, threshold 0.47):**

- **Best judge clean score so far:** 90.1% vs A's 88.9%, AUC 0.980 vs 0.976, reals called fake
  16.5% vs 18.0%, fakes missed 3.4% vs 4.1%. Image by image against A: E fixed 139 judge images A got
  wrong and broke 98 (McNemar p = 0.009), so the gain is unlikely to be chance, though modest.
- **Not more robust.** Judge damaged 86.8% vs A's 87.5% (A wins 158 images, E 132; p = 0.14, a tie).
  Damaged AUC 0.972 vs 0.971. But damage costs E more: clean → damaged −3.3 points vs A's −1.4,
  180 right→wrong vs 154, and only 61 wrong→right vs 102. Worse than A on 10 of 15 damage types
  (better on 2, tied on 3); largest losses from damage on `noise_s0.1` (−8.9 vs E clean), `color_up`,
  and JPEG 30/50, i.e. damages that change the fine grain the CNN reads.
- Internal test: a tie with A (95.5% vs 95.4%; mean of 15 damages 94.2% vs 94.3%).
- **The CNN learned a real signal, not a shortcut from our data.** Its own score (CNN-only head)
  has AUC 0.762 on the internal test and 0.744 on the judge set (0.721 damaged), so it carries
  over to new sources. Its accuracy at 0.5 is poor (61% of judge reals called fake, 46% on our own
  test) because 0.5 is a bad cutoff for that head, which only serves as a diagnostic.
- The CNN alone was still improving at epoch 10 (val all-16 AUC 0.703 at the kept epoch 8, 0.738
  at epoch 10); the main score had levelled off. Only the selected epoch was saved.
- Kept as a checkpoint. Best choice if clean accuracy matters most; A remains the steadier model
  under damage.
- Details: `runs/v2.0_cnn/results.md`.

## Final choice: E (`v2.0_cnn`)

E is the final v2 model and the default in `scripts/infer.py`.

- **Why E:** the only model that beat A on the outside judge set, and the win is unlikely to be
  chance (clean 90.1% vs 88.9%, AUC 0.980 vs 0.976, reals called fake 16.5% vs 18.0%; McNemar
  p = 0.009). On our internal test it matches A, clean and under all 15 damages (95.5% clean,
  94.2% mean of 15; A 95.4% / 94.3%).
- **Its limitation:** on the damaged judge set it ties A (86.8% vs 87.5%, p = 0.14) and loses
  more from damage (−3.3 vs −1.4 points), mostly by calling more judge reals fake (22.1% vs 21.1%),
  across most damage types, light ones included (e.g. JPEG q90: 24.8% vs 18.8%).
- **Most likely cause: a gap in the training data, not tested yet.** The extra loss appears only on
  the judge set, whose reals are small 200px COCO photos enlarged to 512, and not on our internal
  test, where E holds up under every damage type. Our training has few small, enlarged real photos
  that are also damaged, and the CNN reads fine detail, which such images have little of.
- **Next steps (not done):** (1) add small/enlarged real photos with damage on top to training and
  retrain E; (2) blend A and E by how damaged an image looks (a small damage detector routing
  between them, or a learned gate inside E); (3) train longer: E's CNN-only score was still rising
  at epoch 10.

## E on AIGCDetectBenchmark (500 real + 500 fake per subset)

Academic benchmark ([Ekko-zn/AIGCDetectBenchmark](https://github.com/Ekko-zn/AIGCDetectBenchmark),
17 subsets, each with its own real photos). We scored a **sample, not the full set: 500 real +
500 fake images per subset, 17,000 in total** (about ±1 point on the mean), range-fetched from the
official zip (`scripts/01_download/aigcdetectbench_sample.py`, sample list in
`external_test/aigcdetectbench_s500/sample_500.csv`). Clean images only, model E, val-chosen
threshold 0.47, nothing tuned on the benchmark. Per-subset table:
`scripts/06_eval/bench_by_subset.py` → `runs/v2.0_cnn/eval/bench_aigcdetectbench_s500.json`.

| Subset | Seen family* | Acc | Real acc | Fake acc | AUC | CNN-only: reals called fake (at 0.5) |
|---|---|---:|---:|---:|---:|---:|
| GauGAN |  | 93.1 | 86.8 | 99.4 | 0.995 | 73% |
| VQDM |  | 83.9 | 77.8 | 90.0 | 0.924 | 39% |
| BigGAN |  | 83.9 | 73.8 | 94.0 | 0.946 | 71% |
| SDXL | yes | 83.3 | 89.2 | 77.4 | 0.931 | 35% |
| CycleGAN |  | 82.4 | 72.8 | 92.0 | 0.930 | 58% |
| SD 1.5 |  | 80.8 | 81.2 | 80.4 | 0.879 | 36% |
| SD 1.4 | yes | 80.7 | 80.8 | 80.6 | 0.874 | 42% |
| Wukong |  | 80.1 | 77.6 | 82.6 | 0.882 | 39% |
| Glide |  | 76.9 | 78.4 | 75.4 | 0.863 | 37% |
| ProGAN |  | 76.3 | 53.6 | 99.0 | 0.933 | 87% |
| ADM |  | 75.6 | 80.4 | 70.8 | 0.838 | 35% |
| DALL·E 2 | yes | 74.6 | 93.0 | 56.2 | 0.884 | 22% |
| WhichFaceIsReal |  | 73.6 | 48.6 | 98.6 | 0.929 | 92% |
| Midjourney | yes | 70.8 | 76.2 | 65.4 | 0.798 | 37% |
| StarGAN |  | 66.3 | 33.4 | 99.2 | 0.936 | 97% |
| StyleGAN | yes | 66.1 | 65.6 | 66.6 | 0.727 | 85% |
| StyleGAN2 | yes | 61.4 | 69.2 | 53.6 | 0.685 | 81% |
| **Mean, 17 subsets** | | 77.0 | 72.8 | 81.2 | 0.880 | 57% |
| Mean, 11 unseen families | | 79.4 | 69.5 | 89.2 | 0.914 | 60% |
| Mean, 6 seen families | | 72.8 | 79.0 | 66.6 | 0.817 | 50% |

\* a generator family that also appears (different images, often a different version) in v2.0
training: Midjourney, DALL·E 2, SDXL, SD 1.4 (CIFAKE), StyleGAN (we trained on StyleGAN-XL).

**Published means on the full benchmark** (methods trained on ProGAN + LSUN, so its ProGAN subset is
in-distribution for them; from the re-run in [arXiv 2504.01396](https://arxiv.org/pdf/2504.01396)):
CNNSpot 70.8, LGrad 75.3, **UnivFD 78.4**, DIRE 68.7–71.5, **PatchCraft 89.3**. E's 77.0 is level
with UnivFD (also CLIP-based) and well behind PatchCraft.

- **Fakes are mostly caught; real photos are the weak spot** (fake acc 81.2%, real acc 72.8%). On
  ProGAN, StarGAN and WhichFaceIsReal E catches ~99% of fakes and ranks well (AUC > 0.92), but
  calls half or more of their reals fake at our threshold.
- **Small real photos:** ProGAN (LSUN) and StarGAN (CelebA) reals are 256px, enlarged to 512. The
  CNN-only score calls 87% and 97% of them fake: the same weakness as on the judge set's 200px COCO
  reals, and further support for the data explanation in "Final choice".
- **Real faces:** StarGAN and WhichFaceIsReal reals are faces (CelebA, FFHQ); v2.0 training
  deliberately left out CelebA-HQ/FFHQ reals, so close-up real faces are rare.
- **"Seen" families did worse than unseen ones** (72.8% vs 79.4%): the benchmark's StyleGAN 1/2,
  older Midjourney and 256px DALL·E 2 differ from the versions we trained on.

## Considered and not tried

- **Chroma noise** (noise in the JPEG colour channels vs brightness): skipped. With every image
  JPEG-compressed at 4:2:0, and reals arriving as JPEGs while most fakes were PNGs, it would mostly
  measure JPEG history, which is the shortcut the JPEG-95 step exists to remove.
- **"How colourful" signals** (saturation, colourfulness): skipped. They change directly under
  `color_up` and could make "brightened real → fake" worse.
