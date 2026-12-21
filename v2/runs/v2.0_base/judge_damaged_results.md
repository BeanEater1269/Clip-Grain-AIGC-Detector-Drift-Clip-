# v2.0_base: judge set with one random damage per image

Model: `v2.0_base`, frozen CLIP ViT-L/14 + classifier (DCPT, no extra signals). Epoch 5, threshold 0.40 chosen on val.

The evaluation script had no "one random damage per image" mode, so it was added
(`--variants random1` in `scripts/06_eval/eval_external.py`). The run itself took a few minutes.

Under damage, the base model drops only about 1.4 points on the judge set (88.9% → 87.5%), and almost
all of that loss is real photos being called fake.

## Judge set: each image with one random damage (out of 15)

| | Clean | Damaged | Change |
|---|---|---|---|
| Accuracy | 88.9% | 87.5% | −1.4 |
| AUC | 0.976 | 0.971 | −0.006 |
| Real photos called fake | 18.0% | 21.1% | +3.1 |
| DALL·E 3 fakes missed | 4.1% | 3.9% | about the same |

- **Images that changed answer when damaged:** 154 went from right to wrong, 102 from wrong to right,
  so 52 net worse out of 3,616.
- **Same threshold as before:** 0.40, chosen on val. Nothing was tuned on the judge set.
- **Fixed damage per image:** the damage each image gets depends only on its file name, so later models
  (B, C) get the exact same damaged set.

## By damage type (about 240 images each, same images clean vs damaged)

| Effect | Damage types | Accuracy change |
|---|---|---|
| Hurts most | brighter colours (`color_up`) | 91.2% → 84.0% (real photos called fake: 32%) |
| | strong noise (0.1 / 0.05) | −4.6 / −2.8 |
| | JPEG quality 50 / 30 | −3.9 / −3.7 |
| Small effect | JPEG 90, noise 0.02, crop 80% | −0.8 to −2.1 |
| No harm | blur (all three strengths), resize 50% / 25%, darker colours, JPEG 70 | −0 to +2.4 |

## What this tells us

- **Fake detection is very robust:** only about 4% of DALL·E 3 fakes are missed under any damage.
- **The weak spot is the same as on clean images, small real photos.** Brightening, heavy noise and heavy
  JPEG make COCO reals look more "fake" to the model.
- **The pattern matches the internal test:** colour-up and noise were also the worst there. That's
  consistent, not something odd about the judge set.

**Compared with v1:** the only v1 damaged-judge number on record
(`validation_result/coco_dalle3_auc_comparison.json`, an older v1 model and a different set of damages)
was 77.8% accuracy with 40.8% of reals called fake, against 87.5% and 21.1% here. It's a rough
comparison, not like-for-like.

## Files

- Results: [eval/external_judge_coco_dalle3_random1.json](eval/external_judge_coco_dalle3_random1.json),
  plus `eval/external_judge_coco_dalle3_random1_predictions.csv` showing each image's damage and scores
  (gitignored).
- Script change: [scripts/06_eval/eval_external.py](../../scripts/06_eval/eval_external.py).

The base model is now the control: clean, internal test, and damaged judge results.

## Next step

Model B, CLIP + pixel signals: run the pixel signals on the CPU, then train and run the same three
evaluations (about 20 minutes on the GPU).
