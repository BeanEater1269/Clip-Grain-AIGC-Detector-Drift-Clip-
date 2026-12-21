"""
Near-duplicate check: are any images in folder(s) A visually the same photo as an image
in folder(s) B -- even if resized or recompressed (which a sha1 check can't see)?

Typical use: make sure no training image is a copy of a judge-set image.

    python scripts/utils/near_dup_check.py \
        --a "D:/TechJam-v2-data/raw/flickr30k/real" \
        --b "C:/Users/<you>/Downloads/Validation_New_2" --b-glob "img*.jpg"

Method: CLIP ViT-L/14 embeddings, cosine similarity, report every A image whose best
match in B is >= --threshold (default 0.90; in our checks different photos of similar
scenes top out around 0.85-0.88, re-encoded copies of one photo score ~0.97+).
--out writes the flagged pairs as CSV so build-time exclusion can use them; --sheet
writes side-by-side thumbnails of the closest pairs to eyeball.

Embeddings for B are cached next to --out (or not at all) -- B is usually the judge set
and is reused across checks.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from clip_backbone import Clip, device_default  # noqa: E402


def collect(dirs: list, pattern: str) -> list:
    files = []
    for d in dirs:
        files += [p for p in sorted(Path(d).rglob(pattern)) if p.suffix.lower() in paths.IMG_EXTS]
    return files


def embed(clip: Clip, files: list, bs: int = 128) -> np.ndarray:
    out = []
    for i in range(0, len(files), bs):
        out.append(clip.embed([Image.open(f).convert("RGB") for f in files[i:i + bs]]))
        print(f"\r  embedded {min(i + bs, len(files))}/{len(files)}", end="", flush=True)
    print()
    e = np.concatenate(out).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, action="append", help="folder(s) to check (recursive)")
    ap.add_argument("--b", required=True, action="append", help="reference folder(s), e.g. the judge set")
    ap.add_argument("--a-glob", default="*")
    ap.add_argument("--b-glob", default="*")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--out", type=Path, help="CSV of flagged pairs")
    ap.add_argument("--sheet", type=Path, help="JPEG of the 8 closest pairs")
    args = ap.parse_args()

    A, B = collect(args.a, args.a_glob), collect(args.b, args.b_glob)
    if not A or not B:
        raise SystemExit(f"no images found (A={len(A)}, B={len(B)})")
    print(f"A: {len(A)} images | B: {len(B)} images")
    clip = Clip("l14", device_default(), batch_size=64)
    ea, eb = embed(clip, A), embed(clip, B)

    best, arg = np.empty(len(A), np.float32), np.empty(len(A), int)
    for i in range(0, len(A), 4096):
        s = ea[i:i + 4096] @ eb.T
        best[i:i + 4096], arg[i:i + 4096] = s.max(1), s.argmax(1)
    flagged = np.where(best >= args.threshold)[0]
    print(f"best-match cosine: median {np.median(best):.3f}, 99th pct {np.percentile(best, 99):.3f}, "
          f"max {best.max():.3f}")
    print(f"FLAGGED (>= {args.threshold}): {len(flagged)} of {len(A)}")
    for i in flagged[np.argsort(-best[flagged])][:20]:
        print(f"  {best[i]:.3f}  {A[i]}  ~  {B[arg[i]]}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["a_path", "b_path", "cosine"])
            for i in flagged:
                w.writerow([str(A[i]), str(B[arg[i]]), f"{best[i]:.4f}"])
        print(f"wrote {args.out}")
    if args.sheet:
        top = np.argsort(-best)[:8]
        T = 160
        sheet = Image.new("RGB", (T * 2, T * len(top)), "white")
        for r, i in enumerate(top):
            for c, f in enumerate((A[i], B[arg[i]])):
                im = Image.open(f).convert("RGB")
                im.thumbnail((T, T))
                sheet.paste(im, (c * T, r * T))
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.sheet, quality=90)
        print(f"wrote {args.sheet} (left: A, right: closest B; top = most similar)")


if __name__ == "__main__":
    main()
