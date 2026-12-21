"""
Scores a run on an OUTSIDE test set: images from sources never used in training.
This is the number that tells you whether the model generalises -- v1 scored 97% on its
in-house test split and ~74% on the judge's COCO/DALL-E 3 set.

Set layout (external_test/<set>/):
    real/<group>/...   label 0; <group> = where the real photos came from (e.g. coco)
    fake/<group>/...   label 1; <group> = generator (e.g. midjourney_v6)
    SET.yaml           provenance: sources, urls, licenses, counts (see external_test/README.md)
Images directly under real/ or fake/ get group "unspecified".
Alternatively pass --labels-csv with columns: path,label[,group] (paths relative to the CSV).

Images go through exactly the inference path (src/predictor.py): crop square, resize
512, CLIP, signals. --variants all additionally applies the 15 robustness transforms
in memory (seeded per file) and scores each, for a clean-vs-degraded comparison.

Reports per class with 95% CIs, per group (each real source / each generator), and
projected precision at 9:1 and 99:1 real:fake. Writes
runs/<run>/eval/external_<set>.json and external_<set>_predictions.csv.

Usage:
    python scripts/06_eval/eval_external.py --run v2.0_concat_drift --set judge_coco_dalle3
    python scripts/06_eval/eval_external.py --run v2.0_concat_drift --set outside_1k --variants all
    python scripts/06_eval/eval_external.py --run v1_final_model --set judge_coco_dalle3   # v1 baseline
    python scripts/06_eval/eval_external.py --run v2.0_base --set judge_coco_dalle3 --variants random1

--variants random1: every image is scored clean AND with ONE of the 15 damages, picked at
random per image. The pick is seeded by the file name only (not the run), so every model
is tested on the identical damaged set. Results go to external_<set>_random1.json/.csv
(the clean-only files are left alone), with a clean-vs-damaged comparison, accuracy per
damage type, and how many predictions changed when damaged.

Fused (CLIP + grain CNN) runs also report the CNN-only aux head ("cnn_only" in the JSON,
p_cnn_* columns in the CSV): AUC, and accuracy at 0.5 since that head has no val threshold.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from metrics import fmt_row, safe_auc, slice_table, summarize  # noqa: E402
from predictor import Predictor  # noqa: E402
from preprocess import inference_clean, rng_for  # noqa: E402
from runs import now_utc  # noqa: E402
from transforms import VARIANT_NAMES, build_all_variants  # noqa: E402


def collect(set_dir: Path, labels_csv: str | None) -> pd.DataFrame:
    if labels_csv:
        df = pd.read_csv(labels_csv)
        base = Path(labels_csv).parent
        df["path"] = [str((base / p).resolve()) for p in df["path"]]
        if "group" not in df:
            df["group"] = "unspecified"
        return df[["path", "label", "group"]]
    rows = []
    for cls, label in (("real", 0), ("fake", 1)):
        root = set_dir / cls
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in paths.IMG_EXTS:
                rel = p.relative_to(root).parts
                rows.append({"path": str(p), "label": label, "group": rel[0] if len(rel) > 1 else "unspecified"})
    if not rows:
        raise SystemExit(f"no images under {set_dir}/real or {set_dir}/fake")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", required=True, help="folder name under external_test/, or a path")
    ap.add_argument("--labels-csv", default=None)
    ap.add_argument("--variants", choices=["clean", "all", "random1"], default="clean")
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()

    set_dir = Path(args.set) if Path(args.set).exists() else paths.EXTERNAL_TEST / args.set
    set_name = set_dir.name
    df = collect(set_dir, args.labels_csv)
    pred = Predictor(args.run)
    thr = pred.threshold
    random1 = args.variants == "random1"
    variants = VARIANT_NAMES if args.variants == "all" else (["clean", "damaged"] if random1 else ["clean"])
    chosen = [None] * len(df)
    print(f"run {pred.cfg['run_name']} | set {set_name}: {int((df.label == 0).sum())} real, "
          f"{int((df.label == 1).sum())} fake | variants {len(variants)} | threshold {thr:.4f}")

    probs = np.full((len(df), len(variants)), np.nan)
    fused = getattr(pred, "is_fused", False)
    probs_cnn = np.full((len(df), len(variants)), np.nan) if fused else None
    ok = np.ones(len(df), dtype=bool)
    for i in tqdm(range(0, len(df), args.chunk), desc="scoring"):
        idx, imgs = [], []
        for k in range(i, min(i + args.chunk, len(df))):
            try:
                with Image.open(df.path.iloc[k]) as im:
                    clean = inference_clean(im)
            except Exception as e:
                print(f"  skip unreadable {df.path.iloc[k]}: {e}")
                ok[k] = False
                continue
            if random1:
                name = Path(df.path.iloc[k]).name
                pick = int(rng_for(name, salt=7).integers(1, len(VARIANT_NAMES)))
                chosen[k] = VARIANT_NAMES[pick]
                vs = {"clean": clean, "damaged": build_all_variants(clean, rng_for(name))[chosen[k]]}
            else:
                vs = build_all_variants(clean, rng_for(df.path.iloc[k])) if len(variants) > 1 else {"clean": clean}
            idx.append(k)
            imgs.extend(vs[v] for v in variants)
        if idx:
            p, _ = pred.predict_standardized(imgs)
            probs[idx] = p.reshape(len(idx), len(variants))
            if fused:
                probs_cnn[idx] = np.asarray(pred.last_cnn_only).reshape(len(idx), len(variants))

    chosen = np.array(chosen, dtype=object)[ok]
    df, probs = df[ok].reset_index(drop=True), probs[ok]
    if fused:
        probs_cnn = probs_cnn[ok]
    y, groups = df["label"].to_numpy().astype(int), df["group"].to_numpy().astype(str)
    keyed = np.array([f"{'real' if l == 0 else 'fake'}/{g}" for l, g in zip(y, groups)])

    clean = summarize(y, probs[:, 0], thr)
    print("\n" + fmt_row("CLEAN", clean))
    by_group = slice_table("By group (clean):", y, probs[:, 0], keyed, thr)
    result = {"run": pred.cfg["run_name"], "set": set_name, "evaluated_utc": now_utc(), "threshold": thr,
              "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
              "clean": clean, "by_group": by_group}
    pa = clean["at_run_threshold"].get("at_prevalence", {})
    if pa:
        print("\nProjected at other real:fake mixes (clean):")
        for k, v in pa.items():
            print(f"  {k:<16} precision(fake)={v['precision_fake']:.3f}  accuracy={v['accuracy']:.3f}")

    if random1:
        dmg = summarize(y, probs[:, 1], thr)
        print(fmt_row("DAMAGED (1 random)", dmg))
        right_c, right_d = (probs[:, 0] >= thr) == y, (probs[:, 1] >= thr) == y
        flips = {"broken_by_damage": int((right_c & ~right_d).sum()),
                 "fixed_by_damage": int((~right_c & right_d).sum())}
        print(f"\nwhen damaged: {flips['broken_by_damage']} right->wrong, {flips['fixed_by_damage']} wrong->right")
        print("\nBy damage type (same images, clean vs damaged):")
        per_damage = {}
        for v in VARIANT_NAMES[1:]:
            m = chosen == v
            if not m.any():
                continue
            r, f_ = m & (y == 0), m & (y == 1)
            per_damage[v] = {"n": int(m.sum()), "clean_acc": float(right_c[m].mean()),
                             "damaged_acc": float(right_d[m].mean()),
                             "damaged_real_fpr": float((probs[r, 1] >= thr).mean()) if r.any() else None,
                             "damaged_fake_fnr": float((probs[f_, 1] < thr).mean()) if f_.any() else None}
            d = per_damage[v]
            print(f"  {v:<12} n={d['n']:>4}  acc clean {d['clean_acc']:.3f} -> damaged {d['damaged_acc']:.3f}  "
                  f"| real called fake {d['damaged_real_fpr']:.3f}, fake missed {d['damaged_fake_fnr']:.3f}")
        result.update({"damaged_random1": dmg, "flips": flips, "per_damage": per_damage,
                       "by_group_damaged": slice_table("By group (damaged):", y, probs[:, 1], keyed, thr)})

    if len(variants) > 1 and not random1:
        per_variant = {v: summarize(y, probs[:, j], thr, with_ci=False) for j, v in enumerate(variants)}
        print("\nPer variant:")
        for v, s in per_variant.items():
            print("  " + fmt_row(v, s))
        m_auc = float(np.mean([per_variant[v]["auc"] for v in variants[1:]]))
        m_acc = float(np.mean([per_variant[v]["at_run_threshold"]["accuracy"] for v in variants[1:]]))
        result["per_variant"] = per_variant
        result["robustness"] = {"clean_auc": clean["auc"], "mean15_auc": m_auc, "gap_auc": clean["auc"] - m_auc,
                                "clean_acc": clean["at_run_threshold"]["accuracy"], "mean15_acc": m_acc,
                                "all16_auc": safe_auc(np.repeat(y, len(variants)), probs.reshape(-1))}
        print(f"\nRobustness: clean auc {clean['auc']:.4f} | mean of 15 auc {m_auc:.4f} | gap {clean['auc'] - m_auc:+.4f}")

    if fused:
        cnn = {"threshold": 0.5, "clean": summarize(y, probs_cnn[:, 0], 0.5)}
        print("\n" + fmt_row("CNN-ONLY clean @0.5", cnn["clean"]))
        cnn["by_group"] = slice_table("CNN-only by group (clean, @0.5):", y, probs_cnn[:, 0], keyed, 0.5)
        if random1:
            cnn["damaged_random1"] = summarize(y, probs_cnn[:, 1], 0.5)
            print(fmt_row("CNN-ONLY damaged @0.5", cnn["damaged_random1"]))
        result["cnn_only"] = cnn

    out_dir = pred.run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"external_{set_name}" + ("_random1" if random1 else "")
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2))
    with open(out_dir / f"{tag}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "group"] + [f"p_{v}" for v in variants] + (["damage"] if random1 else [])
                   + ([f"p_cnn_{v}" for v in variants] if fused else []))
        for k in range(len(df)):
            w.writerow([df.path[k], int(y[k]), groups[k]] + [f"{x:.6f}" for x in probs[k]]
                       + ([chosen[k]] if random1 else [])
                       + ([f"{x:.6f}" for x in probs_cnn[k]] if fused else []))
    print(f"\nwrote {out_dir / (tag + '.json')} (+ _predictions.csv)")


if __name__ == "__main__":
    main()
