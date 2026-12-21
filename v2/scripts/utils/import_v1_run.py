"""
Wraps v1's final model as a v2 run (runs/v1_final_model/), so eval_external.py can score
v1 and v2 on the SAME outside sets with the SAME code -- the fair before/after.

Takes the v1 checkpoint from git (default: HEAD:checkpoints/final_model.pt -- the
committed one; the uncommitted working copy from the 20-epoch run trained on mismatched
data and should not be used) and recomputes v1's normalization stats from v1's
committed train stats files (data/cache/stats/train_signals.npz + train_drift.npz),
exactly as v1's inference did. Threshold 0.5, as in v1.

Known difference: v2's drift nudge uses a fixed seeded noise pattern; v1 drew fresh
noise each call. Drift values differ slightly, so scores may differ from v1's own
output at the third decimal or so.

Usage:
    python scripts/utils/import_v1_run.py
    python scripts/utils/import_v1_run.py --git-rev c2ee83d --run-name v1_pre_relabel
"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from runs import now_utc  # noqa: E402

REPO = paths.V2_ROOT.parent
PIXEL = ["laplacian_var", "dct_low_energy", "dct_high_energy", "noise_variance"]


def git_bytes(rev: str, rel: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{rev}:{rel}"], cwd=REPO)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--git-rev", default="HEAD")
    ap.add_argument("--checkpoint", default="checkpoints/final_model.pt", help="path inside the v1 repo")
    ap.add_argument("--stats-dir", default="data/cache/stats", help="v1 stats dir inside the repo, at --git-rev")
    ap.add_argument("--run-name", default="v1_final_model")
    args = ap.parse_args()

    state = torch.load(io.BytesIO(git_bytes(args.git_rev, args.checkpoint)), map_location="cpu")
    sig = np.load(io.BytesIO(git_bytes(args.git_rev, f"{args.stats_dir}/train_signals.npz")), allow_pickle=True)
    drift = np.load(io.BytesIO(git_bytes(args.git_rev, f"{args.stats_dir}/train_drift.npz")), allow_pickle=True)
    cols = np.stack([sig[c] for c in PIXEL] + [drift["clip_drift"]], axis=1).astype(np.float64)
    mean, std = cols.mean(0), cols.std(0)
    std[std == 0] = 1.0

    clip_dim = state["net.0.weight"].shape[1] - 5
    d = paths.RUNS / args.run_name
    d.mkdir(parents=True, exist_ok=True)
    torch.save(state, d / "model.pt")
    rec = {
        "run_name": args.run_name,
        "imported_from": f"v1 {args.git_rev}:{args.checkpoint}",
        "manifest_version": "v1", "manifest_sha256": None,
        "backbone": "l14", "clip_dim": int(clip_dim),
        "signal_groups": ["pixel", "drift"], "signal_columns": PIXEL + ["clip_drift"],
        "signal_mean": mean.tolist(), "signal_std": std.tolist(),
        "threshold": 0.5, "threshold_rule": "fixed",
        "created_utc": now_utc(),
        "note": "v1 model wrapped for comparison only; evaluate.py can't run on it (no v2 manifest).",
    }
    (d / "run.json").write_text(json.dumps(rec, indent=2))
    print(f"wrote {d} (clip_dim {clip_dim}, 5 signals, threshold 0.5)")


if __name__ == "__main__":
    main()
