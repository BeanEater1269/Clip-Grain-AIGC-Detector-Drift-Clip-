"""
Command-line inference with a trained run.

  Folder -> writes JSON: {"summary": {...}, "predictions": [{image_path, pred, prediction, confidence}]}
  File   -> prints P(AI-generated), the label, and the confidence in that label.

pred       = raw P(AI-generated).
prediction = FAKE if pred >= the run's threshold (chosen on val, stored in run.json), else REAL.
confidence = pred if FAKE else 1 - pred.

Default run: v2.0_cnn (model E, the final v2 model: frozen CLIP ViT-L/14 + a small grain
CNN; a GPU is recommended, CPU works but is slow). Any other run works with --run, e.g.
--run v2.0_base (CLIP only, the steadier model under damage).

Only the run folder is needed (model.pt + run.json carry the threshold and any
normalization stats). First use downloads CLIP ViT-L/14 (~1.7 GB) from Hugging Face.

Usage:
    python scripts/infer.py path/to/folder --out predictions.json
    python scripts/infer.py path/to/image.jpg
    python scripts/infer.py path/to/folder --run v2.0_base            # another run
    python scripts/infer.py path/to/folder --threshold 0.5            # override
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import paths  # noqa: E402
from predictor import Predictor  # noqa: E402

DEFAULT_RUN = "v2.0_cnn"   # final v2 model (model E); see README "Results and final model"


def load(p: Path):
    try:
        with Image.open(p) as im:
            im.load()
            return im.copy()
    except Exception as e:
        print(f"  skip {p}: {e}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--run", default=DEFAULT_RUN,
                    help=f"run name under runs/ or a path to a run folder (default {DEFAULT_RUN})")
    ap.add_argument("--out", default="predictions.json")
    ap.add_argument("--threshold", type=float, default=None, help="override the run's threshold")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    pred = Predictor(args.run)
    thr = pred.threshold if args.threshold is None else args.threshold
    path = Path(args.path)
    if not path.exists():
        raise SystemExit(f"not found: {path}")

    if path.is_file():
        im = load(path)
        if im is None:
            raise SystemExit(1)
        p = float(pred.predict([im])[0][0])
        label = "FAKE" if p >= thr else "REAL"
        print(f"image:             {path}\nP(AI-generated):   {p:.4f}\nprediction:        {label}  "
              f"(threshold {thr:.4f})\nconfidence:        {p if label == 'FAKE' else 1 - p:.4f}")
        return

    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in paths.IMG_EXTS)
    if not files:
        raise SystemExit(f"no images under {path}")
    out = []
    for i in range(0, len(files), args.batch):
        chunk = [(f, load(f)) for f in files[i:i + args.batch]]
        chunk = [(f, im) for f, im in chunk if im is not None]
        if not chunk:
            continue
        probs, _ = pred.predict([im for _, im in chunk])
        for (f, _), p in zip(chunk, probs):
            p = float(p)
            label = "FAKE" if p >= thr else "REAL"
            out.append({"image_path": str(f), "pred": p, "prediction": label,
                        "confidence": p if label == "FAKE" else 1 - p})
        print(f"  {min(i + args.batch, len(files))}/{len(files)}")
    n_fake = sum(r["prediction"] == "FAKE" for r in out)
    summary = {"run": pred.cfg["run_name"], "threshold": thr, "n": len(out), "n_fake": n_fake,
               "n_real": len(out) - n_fake, "fake_rate": n_fake / max(len(out), 1)}
    Path(args.out).write_text(json.dumps({"summary": summary, "predictions": out}, indent=2))
    print(f"wrote {args.out}: {n_fake} FAKE / {len(out) - n_fake} REAL")


if __name__ == "__main__":
    main()
