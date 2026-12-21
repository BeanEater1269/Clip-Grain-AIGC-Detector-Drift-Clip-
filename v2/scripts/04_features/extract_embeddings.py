"""
Frozen CLIP embeddings for every cached file:
    data/cache/<version>/features/<split>/clip_<backbone>.npz
        img_ids (N,), variant (N,), embeddings (N, D)

Iterates the MANIFEST's img_ids for each split (not a folder glob), so the output can
only ever describe the manifest it was built from. Stores NO labels -- labels are
always joined from the manifest at train/eval time (see src/features.py for why).

Usage:
    python scripts/04_features/extract_embeddings.py --version v2.0
    python scripts/04_features/extract_embeddings.py --version v2.0 --splits train --batch-size 128
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from clip_backbone import BACKBONES, DEFAULT_BACKBONE, Clip  # noqa: E402
from features import load_manifest  # noqa: E402
from transforms import VARIANT_NAMES  # noqa: E402


def cached_files(version: str, split: str, img_ids) -> list:
    root = paths.images_dir(version) / split
    files = [(i, v, root / i / f"{v}.jpg") for i in img_ids for v in VARIANT_NAMES]
    missing = [str(p) for _, _, p in files if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} cached file(s) missing, e.g. {missing[:3]} -- run build_cache.py")
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--backbone", choices=sorted(BACKBONES), default=DEFAULT_BACKBONE)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda", help="cuda (default; stops if no GPU) or cpu")
    ap.add_argument("--cpu-threads", type=int, default=2,
                    help="max CPU threads torch may use (image decode/resize happens on CPU)")
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda but torch can't see a GPU -- refusing to fall back to CPU")
    df = load_manifest(args.version)
    clip = Clip(args.backbone, device=args.device, batch_size=args.batch_size)
    if clip.device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"device: {clip.device}, backbone: {args.backbone} ({clip.dim}-dim)")

    for split in args.splits.split(","):
        ids = sorted(df.loc[df["split"] == split, "img_id"])
        if not ids:
            print(f"  (no images in split {split})")
            continue
        files = cached_files(args.version, split, ids)
        emb = np.zeros((len(files), clip.dim), dtype=np.float32)
        step = args.batch_size * 4
        for i in tqdm(range(0, len(files), step), desc=f"  {split}"):
            chunk = files[i:i + step]
            imgs = [Image.open(p).convert("RGB") for _, _, p in chunk]
            emb[i:i + len(chunk)] = clip.embed(imgs)
        out = paths.features_dir(args.version) / split / f"clip_{args.backbone}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, img_ids=np.array([f[0] for f in files]), variant=np.array([f[1] for f in files]),
                 embeddings=emb)
        print(f"  wrote {out}: {emb.shape}")


if __name__ == "__main__":
    main()
