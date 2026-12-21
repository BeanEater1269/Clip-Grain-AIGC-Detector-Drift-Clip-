"""
Computes every registered PIXEL signal group (src/signals.py) over all cached files:
    data/cache/<version>/features/<split>/<group>.npz
        img_ids (N,), variant (N,), one (N,) array per column

Pure pixel math on the 512x512 cached JPEGs -- no labels, no CLIP. CPU-bound, so it
runs in a process pool and can run in parallel with extract_embeddings.py.

Adding a signal: register it in src/signals.py, then
    python scripts/04_features/compute_signals.py --version v2.0 --groups <name>

Usage:
    python scripts/04_features/compute_signals.py --version v2.0            # all pixel groups
    python scripts/04_features/compute_signals.py --version v2.0 --groups pixel --workers 12
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from features import load_manifest  # noqa: E402
from signals import SIGNAL_GROUPS, pixel_input  # noqa: E402
from transforms import VARIANT_NAMES  # noqa: E402


def compute_one(job: tuple) -> list:
    path, groups = job
    with Image.open(path) as im:
        im.load()
        arrays = {}
        out = []
        for g in groups:
            kind = SIGNAL_GROUPS[g].input
            if kind not in arrays:
                arrays[kind] = pixel_input(g, im)
            out.extend(SIGNAL_GROUPS[g].fn(arrays[kind]))
    return out


def main() -> None:
    pixel_groups = [g for g, s in SIGNAL_GROUPS.items() if s.kind == "pixel"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--groups", default=",".join(pixel_groups))
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    groups = args.groups.split(",")
    bad = [g for g in groups if g not in pixel_groups]
    if bad:
        raise SystemExit(f"not pixel groups: {bad} (pixel groups: {pixel_groups})")

    df = load_manifest(args.version)
    for split in args.splits.split(","):
        ids = sorted(df.loc[df["split"] == split, "img_id"])
        if not ids:
            continue
        root = paths.images_dir(args.version) / split
        keys = [(i, v) for i in ids for v in VARIANT_NAMES]
        jobs = [(str(root / i / f"{v}.jpg"), groups) for i, v in keys]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            vals = np.array(list(tqdm(pool.map(compute_one, jobs, chunksize=64), total=len(jobs),
                                      desc=f"  {split}")), dtype=np.float64)
        col = 0
        for g in groups:
            cols = SIGNAL_GROUPS[g].columns
            out = paths.features_dir(args.version) / split / f"{g}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, img_ids=np.array([k[0] for k in keys]), variant=np.array([k[1] for k in keys]),
                     **{c: vals[:, col + j] for j, c in enumerate(cols)})
            col += len(cols)
            print(f"  wrote {out}: {len(keys)} rows x {len(cols)} cols")


if __name__ == "__main__":
    main()
