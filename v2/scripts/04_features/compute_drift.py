"""
The CLIP-drift signal ("drift" group): for every cached file, add a tiny FIXED noise
pattern (src/clip_backbone.py nudge_image), re-embed, and store the cosine similarity
to that file's own embedding. Real photos are expected to move less than fakes
(a simplified, non-learned take on RA-Det).
    data/cache/<version>/features/<split>/drift.npz : img_ids, variant, clip_drift

Needs extract_embeddings.py's output (reuses those embeddings; only the nudged copy
gets a new CLIP pass). Roughly the same GPU time as extract_embeddings.py.

Usage:
    python scripts/04_features/compute_drift.py --version v2.0
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from clip_backbone import (BACKBONES, DEFAULT_BACKBONE, NUDGE_SEED, NUDGE_SIGMA_FRAC,  # noqa: E402
                           Clip, cosine_rows, nudge_image)

_NOISE = {}


def fast_nudge(image: Image.Image) -> Image.Image:
    """Same output as nudge_image, but the fixed noise pattern is generated once per shape
    instead of once per image (that regeneration was most of the CPU time)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.shape not in _NOISE:
        _NOISE[arr.shape] = np.random.default_rng(NUDGE_SEED).normal(0.0, NUDGE_SIGMA_FRAC * 255.0, arr.shape)
    return Image.fromarray(np.clip(arr + _NOISE[arr.shape], 0, 255).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--backbone", choices=sorted(BACKBONES), default=DEFAULT_BACKBONE)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda", help="cuda (default; stops if no GPU) or cpu")
    ap.add_argument("--cpu-threads", type=int, default=2, help="max CPU threads torch may use")
    ap.add_argument("--workers", type=int, default=6, help="threads that load + nudge images")
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda but torch can't see a GPU -- refusing to fall back to CPU")
    clip = Clip(args.backbone, device=args.device, batch_size=args.batch_size)
    if clip.device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"device: {clip.device}")
    pool = ThreadPoolExecutor(max_workers=args.workers)
    for split in args.splits.split(","):
        fdir = paths.features_dir(args.version) / split
        emb_path = fdir / f"clip_{args.backbone}.npz"
        if not emb_path.exists():
            print(f"  (skipping {split}: {emb_path} missing -- run extract_embeddings.py)")
            continue
        npz = np.load(emb_path, allow_pickle=True)
        ids, var, emb = npz["img_ids"].astype(str), npz["variant"].astype(str), npz["embeddings"]
        root = paths.images_dir(args.version) / split
        drift = np.zeros(len(ids), dtype=np.float32)
        step = args.batch_size * 4
        for i in tqdm(range(0, len(ids), step), desc=f"  {split}"):
            sl = slice(i, i + step)
            files = [root / a / f"{b}.jpg" for a, b in zip(ids[sl], var[sl])]
            nudged = list(pool.map(lambda f: fast_nudge(Image.open(f).convert("RGB")), files))
            if i == 0:  # prove the shortcut is bit-identical to the reference nudge
                ref = nudge_image(Image.open(files[0]).convert("RGB"))
                if not np.array_equal(np.asarray(ref), np.asarray(nudged[0])):
                    raise SystemExit("fast_nudge differs from nudge_image -- stopping")
            drift[sl] = cosine_rows(emb[sl], clip.embed(nudged))
        out = fdir / "drift.npz"
        np.savez(out, img_ids=ids, variant=var, clip_drift=drift)
        print(f"  wrote {out}: mean={drift.mean():.4f} std={drift.std():.4f}")


if __name__ == "__main__":
    main()
