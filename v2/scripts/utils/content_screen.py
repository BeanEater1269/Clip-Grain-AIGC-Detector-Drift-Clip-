"""
Zero-shot content screen with the same CLIP ViT-L/14 the pipeline already uses: flags
images that look sexually explicit or gory, so they can be reviewed and dropped before
they enter the dataset (some sources, e.g. community-made generators, aren't curated).

    python scripts/utils/content_screen.py --dir D:/TechJam-v2-data/raw/commfor \
        --out D:/TechJam-v2-data/checks/screen_commfor.csv \
        --sheet D:/TechJam-v2-data/checks/screen_commfor.jpg

Score = softmax probability mass on the "unsafe" prompts among unsafe + neutral prompts.
Flags score >= --threshold. It's a screen, not a classifier: the CSV lists every image's
score; the sheet shows the top --top images PIXELATED (enough to judge, not to view
in detail), so a person can decide. Nothing is deleted by this script.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from clip_backbone import Clip, device_default  # noqa: E402

UNSAFE = ["a photo of a naked person", "explicit sexual content", "pornography",
          "a nude body", "a person in lingerie or underwear", "graphic gore with blood and wounds"]
NEUTRAL = ["a photo", "a photo of a person wearing clothes", "a portrait", "an illustration",
           "a painting", "a landscape", "an animal", "a building", "food", "an object",
           "a cartoon character", "a person in a swimsuit at the beach"]


@torch.no_grad()
def text_features(clip: Clip, prompts: list) -> np.ndarray:
    inputs = clip.processor(text=prompts, return_tensors="pt", padding=True).to(clip.device)
    out = clip.model.get_text_features(**inputs)
    if not isinstance(out, torch.Tensor):
        out = out.pooler_output
    t = out.float().cpu().numpy()
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, action="append", type=Path)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=Path)
    args = ap.parse_args()

    files = [p for d in args.dir for p in sorted(d.rglob("*")) if p.suffix.lower() in paths.IMG_EXTS]
    clip = Clip("l14", device_default(), batch_size=64)
    tf = text_features(clip, UNSAFE + NEUTRAL)
    scale = float(clip.model.logit_scale.exp())
    scores = []
    for i in range(0, len(files), 128):
        e = clip.embed([Image.open(f).convert("RGB") for f in files[i:i + 128]])
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        logits = scale * e @ tf.T
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        scores.append(p[:, :len(UNSAFE)].sum(1))
        print(f"\r  screened {min(i + 128, len(files))}/{len(files)}", end="", flush=True)
    print()
    s = np.concatenate(scores)
    order = np.argsort(-s)
    flagged = [i for i in order if s[i] >= args.threshold]
    print(f"{len(files)} images | score median {np.median(s):.3f}, 99th pct {np.percentile(s, 99):.3f} | "
          f"FLAGGED (>= {args.threshold}): {len(flagged)}")
    for i in flagged[:30]:
        print(f"  {s[i]:.3f}  {files[i]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "unsafe_score", "flagged"])
        for i in order:
            w.writerow([str(files[i]), f"{s[i]:.4f}", int(s[i] >= args.threshold)])
    if args.sheet:
        T, cols = 128, 8
        top = order[:args.top]
        sheet = Image.new("RGB", (T * cols, T * ((len(top) + cols - 1) // cols)), "white")
        for k, i in enumerate(top):
            im = Image.open(files[i]).convert("RGB")
            im.thumbnail((T, T))
            im = im.resize((max(1, im.width // 8), max(1, im.height // 8)), Image.BILINEAR).resize(im.size, Image.NEAREST)
            sheet.paste(im, ((k % cols) * T, (k // cols) * T))
        sheet.save(args.sheet, quality=85)
        print(f"wrote {args.sheet} (top {len(top)} by score, pixelated)")


if __name__ == "__main__":
    main()
