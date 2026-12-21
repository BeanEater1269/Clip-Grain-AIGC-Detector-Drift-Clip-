"""
Size-balancing shrink plan: decides, ONCE and reproducibly, which train/val images get
shrunk before the normal crop -> 512 path, to what size, and at what JPEG quality.

    python scripts/02_manifest/plan_shrink.py --version v2.0
    -> data/manifests/shrink_plan_v2.0.csv  (+ .lock.json)

WHY: native image size differs by class (e.g. 160-255px: 29 reals vs 1,000 fakes; 1024px+:
417 reals vs 10,112 fakes). The model could learn "small = fake" -- fatal on the judge
set, whose reals are all 200px. This plan reshapes train and val so that, in every size
range, real and fake counts are ~50/50: size then carries no label information.

"Size" = the side of the square image after crop-to-square (= the short side), i.e. how
much real pixel detail the image has before it's resized to 512.

RULES
  - Only train and val are planned. Test is never touched (honest score on images as
    they came). Each split is planned separately, so val stays independent of train.
  - Never enlarge: a target is at most 0.85 x the image's own side, so every planned
    image is genuinely shrunk.
  - CIFAKE (32px, already 1k real vs 1k fake) is never touched; anything under 128px is
    left alone.
  - Small ranges (128-159, 160-255, 256-383, 384-511): shrink + JPEG at a random quality
    60-98, drawn the same way for both classes. ~40% of each class ends up here by
    shrinking (TARGET_SHRINK), mainly 160-383 where the judge's 200px reals sit.
  - Large ranges (512-767, 768-1023, 1024+): resize only, no extra JPEG -- just evens out
    "fakes are 1024, reals are ~700".

HOW (per split, per class)
  1. Common target histogram F over the size ranges, as SHARES (so the two classes, which
     differ in size by at most a few images, get the same shape):
       small ranges: SMALL_WEIGHTS x S, with S picked so on average ~40% of each class is
                     shrunk into them;
       large ranges: the remainder, shaped by the smaller of the two classes' native
                     counts per range, so neither class has to enlarge anything.
  2. Fill ranges from the largest down. A range first keeps its own native images (random
     ones if it has more than it needs); the rest of its quota is drawn at random from
     still-unassigned images that are larger. Unused native images flow down to smaller
     ranges. Every image ends up counted exactly once, in the range where it finally sits.
  3. Exact target side: uniform in [range low, min(range high, 0.85 x own side)].

The script prints before/after counts per range and REFUSES to write the plan if any
range ends up outside 45-55% fake. Deterministic (--seed).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from features import load_manifest  # noqa: E402

# (name, low, high inclusive, kind)
RANGES = [
    ("128-159", 128, 159, "small"),
    ("160-255", 160, 255, "small"),
    ("256-383", 256, 383, "small"),
    ("384-511", 384, 511, "small"),
    ("512-767", 512, 767, "large"),
    ("768-1023", 768, 1023, "large"),
    ("1024+", 1024, 10 ** 6, "large"),
]
SMALL_WEIGHTS = np.array([0.10, 0.35, 0.35, 0.20])   # share of the small-range total per small range
TARGET_SHRINK = 0.40          # average share of each class shrunk INTO the small ranges
MAX_RATIO = 0.85              # target side <= 0.85 x own side
MIN_SIDE = 128                # images below this (CIFAKE) are never planned
JPEG_Q = (60, 98)             # inclusive, small ranges only
BALANCE_TOL = 0.05            # every range must end at 50% +- 5% fake


def range_of(side: int) -> int:
    for i, (_, lo, hi, _) in enumerate(RANGES):
        if lo <= side <= hi:
            return i
    return -1                 # below 128 -> not planned


def target_histogram(n_by_class: dict, native: dict) -> dict:
    """Common shape (shares) -> per-class integer counts per range."""
    R = len(RANGES)
    small_idx = [i for i, r in enumerate(RANGES) if r[3] == "small"]
    large_idx = [i for i, r in enumerate(RANGES) if r[3] == "large"]
    # shares relative to class size
    nat_share = {c: native[c] / n_by_class[c] for c in native}
    small_native = np.mean([nat_share[c][small_idx].sum() for c in nat_share])
    s_share = min(0.95, TARGET_SHRINK + small_native)          # small-range total share
    large_share = 1.0 - s_share
    # large shape: per-range minimum of the classes' native TAIL shares (top-down), so the
    # target never asks a class for more large images than it natively has above a size.
    tails = {c: np.cumsum(nat_share[c][::-1])[::-1] for c in nat_share}   # tails[c][i] = share with range >= i
    min_tail = np.minimum(*[tails[c] for c in tails])
    lt = min_tail[large_idx]                                    # tail shares at 512, 768, 1024
    scale = large_share / lt[0] if lt[0] > 0 else 0.0
    if scale > 1.0 + 1e-9:
        raise SystemExit("not enough large images in one class to fill the large ranges -- lower TARGET_SHRINK")
    lt = lt * scale
    shares = np.zeros(R)
    for k, i in enumerate(large_idx):
        shares[i] = lt[k] - (lt[k + 1] if k + 1 < len(lt) else 0.0)
    shares[small_idx] = SMALL_WEIGHTS / SMALL_WEIGHTS.sum() * s_share
    out = {}
    for c, n in n_by_class.items():
        cnt = np.floor(shares * n).astype(int)
        cnt[small_idx[1]] += n - cnt.sum()                      # rounding remainder -> 160-255
        out[c] = cnt
    return out


def plan_split(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    d = d.copy()
    d["side"] = d[["width", "height"]].min(axis=1)
    d["native_range"] = d["side"].map(range_of)
    plan = d[d["native_range"] >= 0]
    n_by_class = {c: int((plan["label"] == c).sum()) for c in (0, 1)}
    native = {c: np.bincount(plan.loc[plan["label"] == c, "native_range"], minlength=len(RANGES))
              for c in (0, 1)}
    F = target_histogram(n_by_class, native)

    d["final_range"] = d["native_range"]
    d["action"] = "keep"
    d["target_side"] = pd.NA
    d["jpeg_q"] = pd.NA
    for c in (0, 1):
        g = plan[plan["label"] == c]
        unassigned = set(g.index)
        for i in reversed(range(len(RANGES))):                  # largest range first
            name, lo, hi, kind = RANGES[i]
            need = int(F[c][i])
            own = sorted(j for j in unassigned if g.at[j, "native_range"] == i)
            keep = list(rng.choice(own, size=min(need, len(own)), replace=False)) if own else []
            unassigned -= set(keep)
            need -= len(keep)
            if need > 0:
                bigger = sorted(j for j in unassigned if g.at[j, "native_range"] > i)
                if len(bigger) < need:
                    raise SystemExit(f"label {c}: range {name} needs {need} more images but only "
                                     f"{len(bigger)} larger ones are left")
                moved = rng.choice(bigger, size=need, replace=False)
                for j in moved:
                    side = int(g.at[j, "side"])
                    top = min(hi, int(MAX_RATIO * side))
                    assert top >= lo, (j, side, name)
                    d.at[j, "target_side"] = int(rng.integers(lo, top + 1))
                    d.at[j, "final_range"] = i
                    if kind == "small":
                        d.at[j, "action"] = "shrink_jpeg"
                        d.at[j, "jpeg_q"] = int(rng.integers(JPEG_Q[0], JPEG_Q[1] + 1))
                    else:
                        d.at[j, "action"] = "resize"
                unassigned -= set(moved)
        if unassigned:
            raise SystemExit(f"label {c}: {len(unassigned)} images left unassigned (bug)")
    return d


def report(d: pd.DataFrame, split: str) -> list:
    names = [r[0] for r in RANGES]
    rows, bad = [], []
    for i, nm in enumerate(names):
        nr = int(((d["native_range"] == i) & (d["label"] == 0)).sum())
        nf = int(((d["native_range"] == i) & (d["label"] == 1)).sum())
        fr = int(((d["final_range"] == i) & (d["label"] == 0)).sum())
        ff = int(((d["final_range"] == i) & (d["label"] == 1)).sum())
        pct_before = 100 * nf / (nr + nf) if nr + nf else float("nan")
        pct_after = 100 * ff / (fr + ff) if fr + ff else float("nan")
        rows.append([nm, nr, nf, f"{pct_before:.0f}%", fr, ff, f"{pct_after:.1f}%"])
        if fr + ff and abs(ff / (fr + ff) - 0.5) > BALANCE_TOL:
            bad.append(f"{split} {nm}: {pct_after:.1f}% fake")
    t = pd.DataFrame(rows, columns=["size range", "real before", "fake before", "fake% before",
                                    "real after", "fake after", "fake% after"])
    print(f"\n=== {split} ===")
    print(t.to_string(index=False))
    for c, nm in ((0, "real"), (1, "fake")):
        g = d[d["label"] == c]
        a = g["action"].value_counts()
        print(f"  {nm}: {len(g)} images | shrink+JPEG {a.get('shrink_jpeg', 0)} "
              f"({100 * a.get('shrink_jpeg', 0) / len(g):.1f}%) | resize only {a.get('resize', 0)} "
              f"| untouched {a.get('keep', 0)}")
    s = d[d["action"] == "shrink_jpeg"]
    if len(s):
        print("  shrink+JPEG by source (share of each source's images):")
        share = (s.groupby(["label", "source"]).size() / d.groupby(["label", "source"]).size()).dropna()
        print("    " + share.mul(100).round(0).astype(int).astype(str).add("%").to_string().replace("\n", "\n    "))
        print(f"  JPEG quality: real median {s[s.label == 0].jpeg_q.median()}, fake median {s[s.label == 1].jpeg_q.median()}")
    return bad


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df = load_manifest(args.version)
    parts, bad = [], []
    for k, split in enumerate(("train", "val")):
        d = plan_split(df[df["split"] == split], np.random.default_rng([args.seed, k]))
        bad += report(d, split)
        parts.append(d)
    test = df[df["split"] == "test"].assign(action="keep", target_side=pd.NA, jpeg_q=pd.NA)
    out = pd.concat(parts + [test])
    out = out[["img_id", "split", "label", "source", "folder", "width", "height", "action", "target_side", "jpeg_q"]]
    out = out.sort_values("img_id").reset_index(drop=True)

    if bad:
        raise SystemExit("\nNOT BALANCED -- plan not written:\n  " + "\n  ".join(bad))
    print("\nevery size range is within 50% +- 5% fake in train and val.")
    if args.dry_run:
        print("--dry-run: nothing written")
        return
    csv = paths.MANIFESTS / f"shrink_plan_{args.version}.csv"
    out.to_csv(csv, index=False)
    lock = {"version": args.version, "created_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": sha256_file(paths.manifest_path(args.version)),
            "plan_sha256": sha256_file(csv), "seed": args.seed,
            "settings": {"ranges": RANGES, "small_weights": SMALL_WEIGHTS.tolist(), "target_shrink": TARGET_SHRINK,
                         "max_ratio": MAX_RATIO, "min_side": MIN_SIDE, "jpeg_q": JPEG_Q},
            "counts": out.groupby(["split", "label", "action"]).size().rename(lambda x: str(x)).to_dict()}
    lock["counts"] = {"|".join(map(str, k)): int(v) for k, v in
                      out.groupby(["split", "label", "action"]).size().items()}
    csv.with_suffix(".lock.json").write_text(json.dumps(lock, indent=2))
    print(f"wrote {csv} and {csv.with_suffix('.lock.json').name}")


if __name__ == "__main__":
    main()
