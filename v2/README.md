# CLIP-Grain AIGC Detector (v2) — AI-generated image detection

v2 continues the project after the TikTok TechJam 2026 hackathon (Track 5: robust
detection of AI-generated images under real-world transformations). v1, the hackathon
submission, lives at the repo root and is unchanged.

**Final model (model E, run `v2.0_cnn`):** a frozen CLIP ViT-L/14 backbone plus a small
CNN that reads the image's fine grain (high-pass filtered pixels). The CNN and the
classifier head are trained together with DCPT, so the model gives the same answer for
an image and for a damaged copy of it (JPEG, blur, noise, resize, colour, crop).

v2 rebuilt the data pipeline so it can't silently mislabel images, trained on a new 40k
image set (20k real / 20k fake), and tested five models against an outside set built like
the judges' (COCO real photos vs DALL·E 3). This README is the only doc for v2; per-model
details are in [EXPERIMENTS.md](EXPERIMENTS.md). It's command-line only; there is no web demo.

```bash
cd v2
python scripts/infer.py path/to/folder --out predictions.json   # uses model E by default
python scripts/infer.py path/to/image.jpg
```

---

## Contents
0. [Results and final model](#results-and-final-model)
1. [Why v2 exists](#why-v2-exists)
2. [Training data: what changed from v1](#training-data-what-changed-from-v1)
3. [Layout](#layout)
4. [Setup](#setup)
5. [The pipeline, step by step](#the-pipeline-step-by-step)
6. [sources.yaml](#sourcesyaml)
7. [Signals: what they are and how to add one](#signals-what-they-are-and-how-to-add-one)
8. [Training (DCPT)](#training-dcpt)
9. [How we measure accuracy](#how-we-measure-accuracy)
10. [Outside test sets](#outside-test-sets)
11. [Runs](#runs)
12. [Preprocessing decisions](#preprocessing-decisions)
13. [What changed from v1](#what-changed-from-v1)
14. [Future work](#future-work)
15. [License](#license)

---

## Results and final model

We trained five models on the same data (manifest `v2.0`: 40k images from SID-Set,
AIGIBench, CIFAKE, Unsplash, Flickr30k, Community Forensics and WildFake), all with
frozen CLIP ViT-L/14 + DCPT, and changed one thing at a time:

| Model | What's added to CLIP | Internal test: clean / mean of 15 damages | Judge set: clean / AUC | Judge set: damaged | Verdict |
|---|---|---|---|---|---|
| A `v2.0_base` | nothing (control) | 95.4% / 94.3% | 88.9% / 0.976 | **87.5%** | steadiest under damage |
| B `v2.0_pixel` | 4 pixel signals (sharpness, DCT, noise) | 95.3% / 93.9% | 85.6% / 0.965 | 84.1% | worse outside, dropped |
| C `v2.0_xcorr` | 3 colour-channel noise correlations | 94.9% / 93.9% | 88.6% / 0.973 | 87.3% | tie with A |
| D `v2.0_drift` | CLIP drift (v1's signal) | 95.0% / 94.0% | 86.9% / 0.970 | 85.3% | worse outside, dropped |
| **E `v2.0_cnn`** | **small grain CNN, trained jointly** | **95.5% / 94.2%** | **90.1% / 0.980** | 86.8% | **final model** |

The judge set is 1,808 COCO val2017 real photos (200px) + 1,808 WildFake DALL·E 3 fakes;
"damaged" applies one fixed random damage of the 15 to each image, identical for every model.
v1 (the hackathon model) scored 73.8% on the same clean set, with 44.5% of real photos called
fake; v2's new data and pipeline alone brought that to 88.9% / 18.0% (model A).

**Why E is the final model**
- It's the only model that beat the CLIP-only control on the outside set, and the win is
  unlikely to be chance: 90.1% vs 88.9%, AUC 0.980 vs 0.976, real photos called fake 16.5%
  vs 18.0%, fakes missed 3.4% vs 4.1% (image by image: E fixes 139, breaks 98; McNemar p = 0.009).
- On our internal test it's as robust as A: 95.5% clean and 94.2% averaged over 15 damage types.
- Its CNN learned a real signal rather than a shortcut from our data: the CNN alone separates
  real from fake about as well on the outside set (AUC 0.744) as on our own test (0.762).

**Limitation**
- On the damaged outside set E ties A (86.8% vs 87.5%, p = 0.14, not a significant difference)
  and loses more from damage (−3.3 vs −1.4 points), mainly by calling more real photos fake
  (22.1% vs 21.1%), across most damage types, light ones included.
- We believe the main cause is our training data, though we haven't tested a fix yet. The extra
  loss appears only on the outside set, whose real photos are small 200px images enlarged to
  512, and not on our internal test, where E holds up under every damage type. Our training set
  has few small, enlarged real photos that are also damaged, and the CNN reads fine detail,
  which such images have little of.
- If heavy damage is the main concern, A (`--run v2.0_base`) is the steadier choice.

**Academic benchmark: AIGCDetectBenchmark (sample of 500 real + 500 fake per subset)**

We also scored E on [AIGCDetectBenchmark](https://github.com/Ekko-zn/AIGCDetectBenchmark), the
standard academic test set (17 subsets: ProGAN, StyleGAN, BigGAN, GauGAN, ADM, GLIDE, Midjourney,
SD 1.4/1.5, SDXL, DALL·E 2, Wukong, …). **This is a sample, not the full benchmark: 500 real + 500
fake images per subset, 17,000 in total**, so the mean is accurate to about ±1 point. Clean images,
our own val-chosen threshold, nothing tuned on the benchmark.

| Detector (average accuracy over subsets) | |
|---|---:|
| CNNSpot | 70.8% |
| LGrad | 75.3% |
| **E (ours), 500+500 per subset** | **77.0%** (AUC 0.880) |
| UnivFD (CLIP-based) | 78.4% |
| PatchCraft | 89.3% |

Published numbers are on the full benchmark, for methods trained on ProGAN + LSUN (from the
re-run in [arXiv 2504.01396](https://arxiv.org/pdf/2504.01396)). E is level with UnivFD and well
behind PatchCraft. Its weak spot is again **real photos** (72.8% right vs 81.2% for fakes): small
256px reals (ProGAN, StarGAN) and real faces (StarGAN, WhichFaceIsReal), which our training data
lacks. Per-subset table: [EXPERIMENTS.md](EXPERIMENTS.md#e-on-aigcdetectbenchmark-500-real--500-fake-per-subset).

Full numbers: [EXPERIMENTS.md](EXPERIMENTS.md) and `runs/<run>/results.md`.

## Why v2 exists

v1 had two problems, both in the data and evaluation rather than in the model:

1. **2,505 real photos were labeled fake.** The Imagen3 and StyleGAN-XL downloads each
   came with `0_real/` and `1_fake/` folders, and the hand-merged manifest labeled both
   folders fake. In v2, labels come only from an explicit folder → label map, and any
   folder that isn't mapped stops the build.
2. **The headline number didn't measure the real problem.** The in-house test split
   scored 97%, but on the judge's COCO/DALL·E 3 set the model called **44.5% of real
   photos fake** (AUC 0.90). In v2, an outside test set is part of the standard
   evaluation, reported per class.

## Training data: what changed from v1

| | v1 (hackathon) | v2 (manifest `v2.0`) |
|---|---|---|
| Size | 30,000 (15k real / 15k fake): 24k train / 3k val / 3k test | 40,000 (19,999 real / 20,001 fake), all used: 32k train / 4k val / 4k test |
| Sources | 4: SID-Set, CIFAKE, WildFake, AIGIBench (Imagen 3, StyleGAN-XL) | 7 datasets: adds Unsplash, Flickr30k, Community Forensics, plus more AIGIBench and WildFake generators |
| Where the reals come from | about 80% SID-Set | 5 sources, largest share 35% (SID-Set) |
| Fake generators | 6 | 18 (diffusion, GAN, VQ/masked-image models) |
| Labels | guessed from folder names, hand-merged CSV; 2,505 reals labelled fake | explicit folder → label map; unmapped folder stops the build |
| Image size vs label | not controlled | size-balanced so every size range is ~50/50 real/fake (below) |
| Clean-up | not documented | duplicates, unreadable files and outside-test overlap removed; same image under both labels stops the build |
| File format | cache saved as JPEG q100 | one JPEG q95 pass for training **and** inference, so PNG fakes and JPEG reals look the same to the model |

**v2.0 sources** (images are not in the repo; `scripts/01_download/` fetches them, and each
dataset keeps its own terms; Unsplash images may not be redistributed):

| Source | Real | Fake | What the fakes are | Terms |
|---|---:|---:|---|---|
| SID-Set | 7,000 | 5,000 | FLUX | CC-BY-4.0 |
| AIGIBench | 2,000 | 5,000 | Midjourney, Imagen 3, SDXL, SD3, StyleGAN-XL (1k each) | CC-BY-NC-SA-4.0 |
| Unsplash Lite | 5,999 | — | — | Unsplash dataset terms, no redistribution |
| Flickr30k | 4,000 | — | — | non-commercial research |
| CIFAKE | 1,000 | 1,000 | SD 1.4 (32px) | MIT |
| Community Forensics | — | 3,000 | community SD models, GANs, pixel/latent diffusion | CC-BY-NC-SA-4.0 |
| WildFake | — | 6,000 | DALL·E 2, GigaGAN (2k each); VQ-VAE, MAGE, VQGAN, MAE (500 each) | research release |

**Size balancing (new in v2).** Before balancing, 1024px+ images were 10,112 fakes vs 417
reals, and 160–255px images were 1,000 fakes vs 29 reals, so "small = fake" was a free
shortcut, and a fatal one on the judge set, whose reals are all 200px.
[`plan_shrink.py`](scripts/02_manifest/plan_shrink.py) shrinks chosen train/val images (never
enlarges) until each size range is about 50/50: 6,172 reals and 7,513 fakes were shrunk and
re-saved as JPEG at a random quality 60–98 (same draw for both classes), and 2,231 large fakes
were resized. The test split is left as it came.
[`manifest_v2.0_shortcuts.csv`](data/manifests/manifest_v2.0_shortcuts.csv) lists format, JPEG
quality, size and aspect ratio per folder, so any leftover shortcut is visible.

**Known gap:** few real photos that are small, enlarged *and* damaged, which is where model E
calls the most real photos fake (see [Future work](#future-work)).

## Layout

```
v2/
  README.md                  this file -- all v2 docs
  EXPERIMENTS.md             every trained model, its results and why it was kept or dropped
  requirements.txt
  configs/sources.yaml       every training dataset + its folder->label map
  src/                       shared library (imported by every script)
    paths.py                   every on-disk location
    transforms.py              512px standardization + the 15 robustness variants
    preprocess.py              training_clean() / inference_clean(), side by side
    clip_backbone.py           CLIP loading, embedding, drift nudge
    signals.py                 THE signal registry
    features.py                strict loading/joining of features + manifest labels
    models.py                  ConcatClassifier (signal_dim=0 = plain-CLIP baseline)
    cnn_branch.py              model E: high-pass grain CNN + fused head, crop/grid data loaders
    metrics.py                 per-class metrics, CIs, threshold choice, prevalence maths
    runs.py                    run folders (model.pt + run.json)
    predictor.py               inference path shared by infer.py and eval_external.py
  scripts/
    01_download/               downloaders / extractors per source (_template.py)
    02_manifest/               build_manifest.py, verify_data.py
    03_cache/                  build_cache.py
    04_features/               extract_embeddings.py, compute_signals.py, compute_drift.py
    05_train/                  train.py (CLIP [+ signals]), train_fused.py (CLIP + CNN, model E)
    06_eval/                   evaluate.py (in-house split), eval_external.py (outside sets)
    utils/                     check_alignment.py, import_v1_run.py
    infer.py                   CLI inference (default run: v2.0_cnn)
  data/                      gitignored except manifests
    raw/<source>/...           downloads, untouched
    manifests/                 manifest_<version>.csv + .lock.json (tracked in git)
    cache/<version>/           images/ and features/, one folder per manifest version
  external_test/<set>/       outside test sets (images gitignored, SET.yaml tracked)
  runs/<run_name>/           model.pt, run.json, eval/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r v2/requirements.txt
cd v2                             # all commands below run from v2/
```
The first use of CLIP downloads ViT-L/14 (~1.7 GB) from Hugging Face. After that it's cached.

**Where the big data lives.** `raw/` and `cache/` can sit on another drive. Put the
folder in `configs/data_root.txt` (one line, gitignored, per machine), e.g.
`D:/TechJam-v2-data`, or set the env var `V2_DATA_ROOT`. Without either, they live in
`v2/data/`. Manifests always stay in `v2/data/manifests/` (in git), and their paths are
relative to `raw/`, so moving the data never changes a manifest.

**Local zips.** `scripts/01_download/extract_local_zip.py` samples images out of an
archive you already have (e.g. the WildFake zips) without unzipping all of it. It is
seeded, splits the count evenly across subfolders, skips duplicates and broken files,
and records exactly which members it took in `raw/<source>/_members.txt`.

**Hugging Face sources** take two steps. `hf_download_files.py` fetches named data files
(`.zip`/`.parquet`/... only, never code or weights) pinned to a full commit sha into
`<data root>/downloads/`, with sha256s logged; the HF cache is kept under the data root
too. Then `extract_local_zip.py` (zips) or `parquet_to_raw.py` (parquet image columns,
optional `--where label=0` filters) samples the images into `raw/<source>/`.

## The pipeline, step by step

Every artifact is tied to a **manifest version** (e.g. `v2.0`). A new dataset choice
means a new manifest version, and everything downstream is rebuilt under
`data/cache/<version>/`.

| # | Command | Reads | Writes |
|---|---|---|---|
| 1 | `scripts/01_download/<source>.py` | the internet | `data/raw/<source>/` |
| 2 | `scripts/02_manifest/build_manifest.py --version v2.0` | `sources.yaml`, `data/raw/` | `data/manifests/manifest_v2.0.csv` + `.lock.json` |
| 2b | `scripts/02_manifest/verify_data.py --version v2.0` | manifest | counts + contact sheets to **look at** |
| 3 | `scripts/03_cache/build_cache.py --version v2.0` | manifest, raw | `cache/v2.0/images/<split>/<img_id>/<variant>.jpg` |
| 4a | `scripts/04_features/extract_embeddings.py --version v2.0` | cached images | `features/<split>/clip_l14.npz` |
| 4b | `scripts/04_features/compute_signals.py --version v2.0` | cached images | `features/<split>/pixel.npz` (+ any new pixel group) |
| 4c | `scripts/04_features/compute_drift.py --version v2.0` | images + 4a | `features/<split>/drift.npz` |
| ✓ | `scripts/utils/check_alignment.py --version v2.0` | all of the above | pass/fail |
| 5 | `scripts/05_train/train.py --version v2.0 --signals pixel,drift --run-name v2.0_cd` | features + manifest | `runs/v2.0_cd/` |
| 5E | `scripts/05_train/train_fused.py --version v2.0 --run-name v2.0_cnn` (model E) | CLIP features + cached images + manifest | `runs/v2.0_cnn/` |
| 6a | `scripts/06_eval/evaluate.py --run v2.0_cd` | test split | `runs/v2.0_cd/eval/test.json` |
| 6b | `scripts/06_eval/eval_external.py --run v2.0_cd --set <set> --variants all` | `external_test/<set>/` | `runs/v2.0_cd/eval/external_<set>.json` |
| — | `scripts/infer.py [--run <run>] <folder or image>` (default `v2.0_cnn`) | any images | `predictions.json` / stdout |

Steps 4a and 4b are independent and can run in parallel. 4c needs 4a.

### What each step does

**1. Download.** Each source has its own script. It writes the dataset under
`data/raw/<source>/` **in the dataset's own folder structure**, and never sorts images
into real/fake by hand. It also records the URL, date and command in `_download.json`.
The contract is in `scripts/01_download/_template.py`.

**2. Manifest.** Reads `sources.yaml` and walks each `status: ready` source. Every image
gets its label from the folder map. It then:
- decodes every file, dropping unreadable ones;
- hashes them (sha1) and drops exact duplicates, plus anything already in `external_test/`;
- stops if the same image appears under both labels;
- applies the per-folder caps;
- splits 80/10/10, balanced by source + generator + label, per image and before any augmentation exists.

`img_id = <source>_<sha1 prefix>`, so IDs are stable across machines. The `.lock.json`
stores the CSV's sha256: every later step refuses a manifest that was edited by hand
afterwards.

**2b. Verify.** Prints the real:fake balance and the share of real photos from each
source (v1: about 80% from SID-Set), and writes a thumbnail grid per folder captioned
with its label. **Open the grids before going further.**

**3. Cache.** Per image: crop to square → fakes larger than 512 get a small random crop →
resize to 512 → 15 variants (JPEG q90/70/50/30, blur σ0.5/1/2, resize ×0.5/×0.25,
noise 2/5/10%, colour ±20%, 80% crop) → 16 JPEGs, all written by one encoder at quality 95 (`ENCODER_JPEG_QUALITY`; inference applies the identical pass, so PNG fakes and JPEG reals reach CLIP in the same format). All randomness is
seeded per `img_id`, so rebuilding gives byte-identical files. Re-running skips
finished images.

**4a. Embeddings.** CLIP ViT-L/14 image embedding (768-dim) for every cached file.
Iterates the manifest's IDs, not a folder listing. **Stores no labels.**

**4b/4c. Signals.** See [Signals](#signals-what-they-are-and-how-to-add-one).

**✓ Alignment check.** Loads every split exactly as training will, and stops on any
mismatch: wrong manifest, missing variant, signal file out of step, NaN values. Run it
before every training run.

**5. Train.** See [Training](#training-dcpt). Produces a self-contained run folder.

**6. Evaluate.** See [How we measure accuracy](#how-we-measure-accuracy).

## sources.yaml

This file lists every training dataset and **how each of its folders is labeled**.
It replaces the four places v1 kept this information:

| | v1 | v2 (`sources.yaml`) |
|---|---|---|
| Which datasets | whatever folders were in `data/raw/`, plus a hand-merged CSV | listed under `sources:` |
| Real or fake | guessed from a folder named exactly `real`/`fake`, else set by hand | explicit `folders:` map; an unmapped folder stops the build |
| How many | `SAMPLE_CAPS` hard-coded in the script | `cap:` per folder |
| Generator name | `GENERATOR_FAMILIES` hard-coded | `generator_family:` per folder |
| Provenance | prose in `docs/dataset-plan.md` | `url`, `license`, `download` (required) |
| Kept out of training | not tracked | `held_out:` list; build refuses any overlap |

```yaml
sources:
  imagen3:
    status: ready                         # pending sources are ignored
    url: https://...
    license: CC-BY-4.0
    download: scripts/01_download/imagen3.py
    folders:                              # relative to data/raw/imagen3/
      1_fake: {label: 1, generator_family: imagen3, cap: 2500}
      0_real: {label: 0, generator_family: real,    cap: 1000}
    exclude: []
```
**Adding a dataset:** write its downloader → add an entry → `build_manifest.py --version <new> --dry-run` → check counts → build → `verify_data.py` → look at the grids → steps 3 onward.

## Signals: what they are and how to add one

All signals are defined in **`src/signals.py`** (`SIGNAL_GROUPS`). A group is a few numbers per
cached image variant, stored in `features/<split>/<group>.npz`.

| Group | Columns | What it measures | Kind |
|---|---|---|---|
| `pixel` | `laplacian_var` | sharpness (variance of the Laplacian) | pixel |
| | `dct_low_energy`, `dct_high_energy` | low- vs high-frequency energy (2-D DCT, top-left 25% = low) | pixel |
| | `noise_variance` | sensor-like noise level (Immerkaer 1996) | pixel |
| `drift` | `clip_drift` | how far the CLIP embedding moves under a tiny fixed noise nudge (cosine). Real photos are expected to move less (a simplified RA-Det idea) | clip |
| `xcorr` | `xcorr_rg`, `xcorr_gb`, `xcorr_rb` | correlation of the R/G/B noise residuals (channel minus a σ=1 blur): a camera-demosaicing trace that a global colour change barely moves. Computed on the **colour** image (`input="rgb"`) | pixel |

**Which signals actually help** is tracked in [EXPERIMENTS.md](EXPERIMENTS.md). The
`pixel` and `drift` groups each made the outside (judge) score *worse* on the v2 data and are not
used; `xcorr` ties with CLIP alone. None of the hand-made signals beat CLIP alone; the learned
grain CNN (model E) did, and is the final model.

**Where signals sit in the flow:** they're computed in step 4 on the *cached 512px pixels*
of all 16 variants, so the model sees how each signal changes under degradation.
In training, each group is z-scored with **train-split** mean/std, which are saved into
`run.json`, then concatenated onto the CLIP embedding. At inference, `src/predictor.py`
computes the same groups with the same functions, live.

**Adding a pixel signal:**
1. Write `fn(gray) -> tuple` in `src/signals.py` and register it:
   `"my_sig": SignalGroup(columns=("a", "b"), kind="pixel", fn=my_fn)`.
   For a colour signal, write `fn(rgb)` (an (H, W, 3) float array) and add `input="rgb"`.
2. `python scripts/04_features/compute_signals.py --version v2.0 --groups my_sig`
3. `python scripts/05_train/train.py ... --signals pixel,drift,my_sig --run-name v2.0_cd_mysig`
4. Compare against the run without it **on the outside test set**, not just in-house.

Inference needs no change: the run's `signal_groups` tell `predictor.py` what to compute.
A signal that needs CLIP (kind `clip`) needs a branch in `predictor.py` and its own feature script.

v1 lesson: LIQE (a learned quality score) made results slightly worse and was dropped.
Each signal has to earn its place empirically.

## Training (DCPT)

`scripts/05_train/train.py`. For every image in a batch, take its **clean** version and
**one random altered** version (of 15), score both, and minimise

```
BCE(clean, label) + BCE(altered, label) + w · symmetricKL(p_clean, p_altered)
```

`w` ramps 0 → 1 over the first 25% of steps. The KL term is what makes the model give
the same answer before and after degradation.

- `--signals pixel,drift` is the v1 final model; `--signals none` is the plain-CLIP
  baseline (same training); `--signals pixel` is the no-drift ablation.
- Each epoch reports val accuracy/AUC on clean images and AUC over all 16 variants. By
  default the **best epoch by val all-16 AUC** is kept (`--select last` keeps the final one).
- **The decision threshold is chosen on val** (`--threshold-rule balanced` maximises
  balanced accuracy; `fpr --max-real-fpr 0.05` caps how many real photos get called
  fake) and stored in `run.json`.
- Seeded (`--seed`). Features are loaded once into memory (~1.2 GB for 24k train images).

**Model E (`train_fused.py`)** uses the same DCPT loss and epoch/threshold rules, with these
differences:
- the CNN reads the cached JPEGs (high-pass: each channel minus a σ=1 blur, ×10); CLIP's part
  still comes from the saved embeddings
- training uses random 256px crops, at the same position in the clean and damaged copy;
  val/test/inference use the full 512 image
- a CNN-only head gets its own DCPT loss (weight 0.3), so the CNN must learn something by itself
- branch dropout: the CNN is switched off 25% of the time and CLIP 10%, so the head can't lean
  on one side only
- 10 epochs take ~2.3 h on an RTX 4060 laptop GPU (fp32, batch 16, 12 loader workers)

## How we measure accuracy

**Rules:**
1. **Report per class, never accuracy alone:** *real FPR* (real photos called fake) and
   *fake FNR* (fakes missed), per real source and per generator. v1's single accuracy
   number hid that 44% of outside real photos were called fake.
2. **AUC** (threshold-free ranking quality) next to the thresholded rates.
3. **Pick the threshold on val, then apply it once to test and outside sets.** Never tune
   on a test set. `infer.py --threshold` can override it for experiments, but reported
   numbers use the run's threshold.
4. **Show 95% intervals:** Wilson for rates, stratified bootstrap for AUC. With 500 images
   per class a rate is known to about ±4 points; with 100 to about ±8–10.
5. **Clean and all 15 variants:** robustness is the clean → mean-of-15 gap.
6. **In-house and outside, side by side.** The in-house split shares sources with
   training, so it measures fit. The outside sets measure generalisation, and the gap
   between the two is the number to shrink.

**Why outside test sets are balanced (e.g. 500 real / 500 fake), not 9:1:** at 9:1 there
are only 100 fakes, about 20 per generator, which is too few to say anything per
generator, and the fake miss rate is only known to about ±6–10 points. Balanced sets
measure both per-class rates well. Performance at any real-world mix is then
**calculated**, not sampled: `metrics.py` projects precision and accuracy at 1:1, 9:1
and 99:1 from FPR/TPR, so every report already includes them.

`evaluate.py` (in-house test split) and `eval_external.py` (outside sets) both print and
save these numbers, plus a CSV of every misclassified image or every prediction.

## Outside test sets

`external_test/<set>/` contains `real/<source>/...`, `fake/<generator>/...` and a
`SET.yaml` (provenance; template in `external_test/SET.template.yaml`).

- **Sources used here must be listed in `held_out:`** in `sources.yaml`. The manifest
  builder then refuses to train on them, and also drops any training image whose hash
  matches an outside-set image.
- Once a set is used for a reported number, mark it `status: frozen` and don't change it.
- Sets:
  - `judge_coco_dalle3` (in use): 1,808 COCO val2017 reals (200px) vs 1,808 WildFake DALL·E 3
    fakes, built like the judges' set (v1 reference: AUC 0.90, 44.5% of real photos called fake
    at 0.5). Scored clean and with `--variants random1` (one fixed random damage per image).
  - `aigcdetectbench_s500` (in use): AIGCDetectBenchmark sample, 500 real + 500 fake from each of
    its 17 subsets (17,000 images), range-fetched from the official zip without downloading it
    (`scripts/01_download/aigcdetectbench_sample.py`; fixed list in `sample_500.csv`). Clean only.
    `scripts/06_eval/bench_by_subset.py` gives the per-subset table (each subset vs its own reals).
  - `outside_1k` (not built): about 500 real (≥2–3 sources) / 500 fake (~5 generators × 100),
    from sources not used in training or in the judge set.

**v1 baseline on the same sets:** `scripts/utils/import_v1_run.py` wraps v1's committed
model as `runs/v1_final_model/`, so `eval_external.py --run v1_final_model --set <set>`
gives the before/after with identical code. It matches v1's own predictions to a mean
difference of 0.001 (v2 seeds the drift nudge; v1 drew fresh noise each time).

## Runs

`runs/<run_name>/` is self-contained:
- `model.pt`
- `run.json`: manifest version + sha256, backbone, signal groups/columns, train
  normalization mean/std, threshold + rule, selected epoch, hyperparameters, per-epoch
  history, git commit
- `eval/`: `test.json`, `external_<set>.json`, plus error/prediction CSVs (gitignored)

`evaluate.py` refuses to run if the manifest changed since training. `infer.py` needs only
the run folder. Name runs `<manifest version>_<model>[_<variant>]`, e.g. `v2.0_cd`,
`v2.0_base`, `v2.0_cd_fpr05`.

## Preprocessing decisions

Carried over from v1 (originally `docs/pipeline-decisions.md`, condensed here).

- **512×512 working resolution.** CLIP resizes to 224 internally anyway. 512 exists so the
  degradations and pixel signals act at roughly real-photo scale. Downsampling is
  preferred to upsampling: upscaled images look soft, and that softness can become a
  shortcut that tracks the label rather than the content.
- **Center-crop to square, never squash or pad.** CLIP crops to square internally, but the
  pixel signals don't. If real photos stayed rectangular and fakes square, aspect ratio
  would become a free shortcut. A center crop leaves no visible trace; squashing and
  padding do.
- **Fake-only jitter crop (training cache only).** Fakes larger than 512 keep a random
  90–100% of the frame before resizing, so every 1024px fake isn't shrunk by the identical
  ratio (a DCT-visible fingerprint). It never runs at inference, where the label isn't known.
- **Inference path:** fix EXIF rotation → crop to square → resize 512. Deterministic.
- **Excluded by design:** partially edited images (e.g. SID-Set's tampered class), since
  detecting a small edited region is a different task.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Labels | folder-name guess + hand-merged CSV; also stored in embeddings files | `sources.yaml` folder map → manifest only |
| Manifest | absolute paths from two laptops, editable | relative paths, sha1 IDs, lock file, immutable per version |
| File mismatch | warning, keep going | hard error (`features.py`, `check_alignment.py`) |
| Cache randomness | unseeded | seeded per image, byte-reproducible |
| Drift nudge | fresh random noise per call | fixed seeded pattern, deterministic predictions |
| Normalization stats at inference | recomputed from train stats files | stored in `run.json` |
| Threshold | fixed 0.5 | chosen on val, stored per run |
| Train scripts | one copy per model | one `train.py --signals ...` |
| Models | base / concat / FiLM / LIQE variants | concat (+ `--signals none` baseline) and the fused CLIP + grain CNN (final); FiLM and LIQE dropped |
| Evaluation | in-house split, accuracy-led | in-house + outside sets, per class, with CIs and prevalence projection |
| Web demo | yes | no (CLI only) |
| `extract_embeddings` on transformers 5 | missing a version guard | one shared `Clip.embed()` |

## Future work

Not done; in rough order of expected value:

- **Fix the data gap behind E's limitation:** add small, enlarged real photos with damage on top
  (the case where E calls the most real photos fake), plus real face photos (AIGCDetectBenchmark's
  StarGAN and WhichFaceIsReal reals are mostly called fake), then retrain E.
- **Route by damage:** a small damage detector on the CLIP features that blends E (sharper on
  clean images) with A (steadier under damage), or a learned gate inside E that turns the CNN
  down when the grain looks unreliable.
- **Train E longer:** its CNN-only score was still rising at epoch 10.
- **Build `outside_1k`**, a second outside set with more generators, so the final choice doesn't
  rest on one outside set.
- **Speed:** embedding extraction is CPU-bound (~24 img/s, ~7 h for 640k files); background
  loaders and GPU-side preprocessing should roughly halve it. The `--variants random1` judge
  evaluation builds all 15 damages per image and keeps one.

## License

The code is under [PolyForm Noncommercial 1.0.0](../LICENSE) with one added restriction: it may not be used to train AI models. Personal, research and educational use is fine; commercial use or selling needs permission. The datasets listed in
[Training data](#training-data-what-changed-from-v1) are not included and keep their own licenses; CLIP
ViT-L/14 weights are OpenAI's (MIT) and are downloaded at run time.
