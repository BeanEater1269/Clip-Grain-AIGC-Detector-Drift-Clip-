"""
Evaluates a run on its own manifest's held-out split (default: test) -- the "in-house"
number. Same sources as training, so it measures fit, not generalisation; always read
it next to eval_external.py's outside-set numbers.

Refuses to run if the manifest changed since the run was trained (sha256 mismatch).

Reports, at the run's val-chosen threshold (plus reference thresholds in the JSON):
  - clean images: AUC [95% CI], accuracy, real FPR [CI], fake FNR [CI],
    projected precision/accuracy at 1:1, 9:1 and 99:1 real:fake
  - each of the 15 variants, and the clean -> mean-of-15 robustness gap
  - by source and by generator_family (clean images)
Writes runs/<run>/eval/<split>.json and eval/<split>_errors.csv (all variants).

Usage:
    python scripts/06_eval/evaluate.py --run v2.0_concat_drift
    python scripts/06_eval/evaluate.py --run v2.0_concat_drift --split val

Fused (CLIP + grain CNN, model_type "fused_cnn") runs re-read the cached JPEGs for the CNN
(GPU only) and also report the CNN-only aux head (AUC; accuracy at 0.5, since that head has
no val-chosen threshold) under "cnn_only" in the JSON.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import features as feat  # noqa: E402
import paths  # noqa: E402
from clip_backbone import device_default  # noqa: E402
from metrics import fmt_row, safe_auc, slice_table, summarize, write_errors_csv  # noqa: E402
from models import score_grid  # noqa: E402
from runs import load_run, now_utc  # noqa: E402
from transforms import VARIANT_NAMES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under runs/ or a path")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--workers", type=int, default=12, help="fused runs: image-loading workers")
    args = ap.parse_args()

    device = device_default()
    model, cfg, rdir = load_run(args.run, device)
    version = cfg["manifest_version"]
    if feat.manifest_sha256(version) != cfg["manifest_sha256"]:
        raise SystemExit(f"manifest_{version} changed since this run was trained -- results would be meaningless")

    data = feat.load_split(version, args.split, cfg["signal_groups"], cfg["backbone"])
    p_cnn = None
    if cfg.get("model_type") == "fused_cnn":
        if not str(device).startswith("cuda"):
            raise SystemExit("fused run needs the GPU (CUDA not available)")
        from cnn_branch import score_grid_fused
        p, p_cnn = score_grid_fused(model, data.emb, paths.images_dir(version) / args.split, data.img_ids,
                                    VARIANT_NAMES, device, workers=args.workers, desc=f"scoring {args.split}",
                                    precision=cfg.get("hparams", {}).get("precision", "fp32"))
    else:
        sig = feat.normalize(data.signals_raw, cfg["signal_mean"], cfg["signal_std"])
        p = score_grid(model, data.emb, sig, device)          # (n_img, 16)
    y, thr = data.labels, float(cfg["threshold"])
    print(f"run {cfg['run_name']} | manifest {version} | split {args.split} | "
          f"{len(y)} images | threshold {thr:.4f} ({cfg['threshold_rule']})")

    clean = summarize(y, p[:, 0], thr)
    print("\n" + fmt_row("CLEAN", clean))

    per_variant = {}
    print("\nPer variant:")
    for j, v in enumerate(VARIANT_NAMES):
        per_variant[v] = summarize(y, p[:, j], thr, with_ci=False)
        print("  " + fmt_row(v, per_variant[v]))
    alt = VARIANT_NAMES[1:]
    mean_acc = float(np.mean([per_variant[v]["at_run_threshold"]["accuracy"] for v in alt]))
    mean_auc = float(np.mean([per_variant[v]["auc"] for v in alt]))
    robust = {"clean_acc": clean["at_run_threshold"]["accuracy"], "clean_auc": clean["auc"],
              "mean15_acc": mean_acc, "mean15_auc": mean_auc,
              "gap_acc": clean["at_run_threshold"]["accuracy"] - mean_acc, "gap_auc": clean["auc"] - mean_auc,
              "all16_auc": safe_auc(np.repeat(y, len(VARIANT_NAMES)), p.reshape(-1))}
    print(f"\nRobustness: clean acc {robust['clean_acc']:.4f} auc {robust['clean_auc']:.4f} | "
          f"mean of 15 acc {mean_acc:.4f} auc {mean_auc:.4f} | gap acc {robust['gap_acc']:+.4f} "
          f"auc {robust['gap_auc']:+.4f}")

    by_source = slice_table("By source (clean):", y, p[:, 0], data.source, thr)
    by_family = slice_table("By generator_family (clean):", y, p[:, 0], data.family, thr)

    cnn_only = None
    if p_cnn is not None:
        cc = summarize(y, p_cnn[:, 0], 0.5, with_ci=False)
        cv = {v: summarize(y, p_cnn[:, j], 0.5, with_ci=False) for j, v in enumerate(VARIANT_NAMES)}
        cnn_only = {"threshold": 0.5, "clean": cc, "per_variant": cv,
                    "mean15_acc": float(np.mean([cv[v]["at_run_threshold"]["accuracy"] for v in alt])),
                    "mean15_auc": float(np.mean([cv[v]["auc"] for v in alt])),
                    "all16_auc": safe_auc(np.repeat(y, len(VARIANT_NAMES)), p_cnn.reshape(-1))}
        print("\n" + fmt_row("CNN-ONLY clean @0.5", cc))
        print(f"CNN-only: mean of 15 acc {cnn_only['mean15_acc']:.4f} auc {cnn_only['mean15_auc']:.4f} | "
              f"all-16 auc {cnn_only['all16_auc']:.4f}")
        slice_table("CNN-only by source (clean, @0.5):", y, p_cnn[:, 0], data.source, 0.5)

    pa = clean["at_run_threshold"].get("at_prevalence", {})
    if pa:
        print("\nProjected at other real:fake mixes (clean, from FPR/TPR):")
        for k, v in pa.items():
            print(f"  {k:<16} precision(fake)={v['precision_fake']:.3f}  accuracy={v['accuracy']:.3f}")

    errors = []
    root = paths.images_dir(version) / args.split
    for j, v in enumerate(VARIANT_NAMES):
        wrong = (p[:, j] >= thr) != (y == 1)
        for i in np.nonzero(wrong)[0]:
            errors.append({"img_id": data.img_ids[i], "variant": v, "source": data.source[i],
                           "generator_family": data.family[i], "label": int(y[i]), "prob": float(p[i, j]),
                           "path": str(root / data.img_ids[i] / f"{v}.jpg")})
    out_dir = rdir / "eval"
    write_errors_csv(out_dir / f"{args.split}_errors.csv", errors)
    result = {"run": cfg["run_name"], "split": args.split, "manifest_version": version,
              "evaluated_utc": now_utc(), "threshold": thr, "clean": clean, "robustness": robust,
              "per_variant": per_variant, "by_source": by_source, "by_generator_family": by_family}
    if cnn_only is not None:
        result["cnn_only"] = cnn_only
    (out_dir / f"{args.split}.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out_dir / (args.split + '.json')} and {len(errors)} error rows to {args.split}_errors.csv")


if __name__ == "__main__":
    main()
