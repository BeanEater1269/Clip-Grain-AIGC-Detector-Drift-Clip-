"""
Per-subset table for a benchmark set whose real AND fake images are grouped by subset
(e.g. AIGCDetectBenchmark: real/<subset>/..., fake/<subset>/...), in the format papers use:
each subset is scored against its OWN real photos.

Reads runs/<run>/eval/external_<set>_predictions.csv (written by eval_external.py) and the
run's val-chosen threshold. No new scoring.

    python scripts/06_eval/bench_by_subset.py --run v2.0_cnn --set aigcdetectbench_s500
    python scripts/06_eval/bench_by_subset.py --run v2.0_cnn --set aigcdetectbench_s500 --pcol p_cnn_clean --threshold 0.5

Writes runs/<run>/eval/bench_<set>.json (bench_<set>_<pcol>.json for --pcol other than p_clean) and prints a markdown table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

# Generator families that also appear (different images) in v2.0 training.
SEEN_FAMILY = {"Midjourney", "DALLE2", "sd_xl", "stable_diffusion_v_1_4", "stylegan", "stylegan2"}


def row(df, thr, pcol):
    y, p = df["label"].to_numpy(), df[pcol].to_numpy()
    pred = (p >= thr).astype(int)
    r = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
         "acc": float((pred == y).mean()),
         "real_acc": float((pred[y == 0] == 0).mean()),
         "fake_acc": float((pred[y == 1] == 1).mean())}
    both = len(set(y)) == 2
    r["auc"] = float(roc_auc_score(y, p)) if both else None
    r["ap"] = float(average_precision_score(y, p)) if both else None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--pcol", default="p_clean")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the run's val threshold (e.g. 0.5 for the CNN-only head)")
    args = ap.parse_args()

    ev = paths.RUNS / args.run / "eval"
    df = pd.read_csv(ev / f"external_{args.set}_predictions.csv")
    thr = json.loads((ev / f"external_{args.set}.json").read_text())["threshold"]
    if args.threshold is not None:
        thr = args.threshold

    out = {"run": args.run, "set": args.set, "threshold": thr, "pcol": args.pcol, "subsets": {}}
    for g, sub in df.groupby("group"):
        out["subsets"][g] = row(sub, thr, args.pcol) | {"seen_family": g in SEEN_FAMILY}
        out["subsets"][g + "@0.5"] = {"acc": row(sub, 0.5, args.pcol)["acc"]}
    subs = {k: v for k, v in out["subsets"].items() if not k.endswith("@0.5")}

    def mean_of(keys, m):
        vals = [subs[k][m] for k in keys]
        return float(np.mean(vals))
    groups = {"all": list(subs), "seen_family": [k for k in subs if subs[k]["seen_family"]],
              "unseen_family": [k for k in subs if not subs[k]["seen_family"]]}
    out["mean"] = {g: {m: mean_of(ks, m) for m in ("acc", "real_acc", "fake_acc", "auc", "ap")}
                   | {"acc@0.5": float(np.mean([out["subsets"][k + "@0.5"]["acc"] for k in ks])),
                      "n_subsets": len(ks)}
                   for g, ks in groups.items()}
    suffix = "" if args.pcol == "p_clean" else "_" + args.pcol
    (ev / f"bench_{args.set}{suffix}.json").write_text(json.dumps(out, indent=2))

    print(f"run {args.run}  set {args.set}  threshold {thr:.4f}  ({args.pcol})\n")
    print("| Subset | seen family | Acc | Acc@0.5 | Real acc | Fake acc | AUC | AP |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for k, v in sorted(subs.items(), key=lambda kv: kv[0].lower()):
        print(f"| {k} | {'yes' if v['seen_family'] else ''} | {v['acc']*100:.1f} | "
              f"{out['subsets'][k + '@0.5']['acc']*100:.1f} | {v['real_acc']*100:.1f} | "
              f"{v['fake_acc']*100:.1f} | {v['auc']:.4f} | {v['ap']:.4f} |")
    for g, m in out["mean"].items():
        print(f"| **mean {g}** ({m['n_subsets']}) | | {m['acc']*100:.1f} | {m['acc@0.5']*100:.1f} | "
              f"{m['real_acc']*100:.1f} | {m['fake_acc']*100:.1f} | {m['auc']:.4f} | {m['ap']:.4f} |")


if __name__ == "__main__":
    main()
