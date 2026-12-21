"""
Human check of a manifest BEFORE anything expensive runs on it.

Writes one contact sheet per (source, folder, label) -- a grid of random thumbnails,
captioned with the label the manifest gives them -- into
data/manifests/manifest_<version>_preview/. Open them and look: a folder of obvious
real photos captioned FAKE is exactly what v1 shipped without noticing.

Also prints counts, real:fake balance per split, the share of reals coming from each
source (v1 had ~80% of reals from one source), image-size stats per folder, and a
SHORTCUT table: per folder and per class, file format (JPEG/PNG share), estimated JPEG
quality, short-side percentiles and share of square images -- anything that differs
sharply between real and fake is something the model could learn instead of "real vs
fake". Saved as manifest_<version>_shortcuts.csv.

Usage:
    python scripts/02_manifest/verify_data.py --version v2.0
    python scripts/02_manifest/verify_data.py --version v2.0 --per-sheet 48
"""
import argparse
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from features import load_manifest  # noqa: E402

THUMB = 160
# IJG standard luminance quantization table (quality 50), natural order.
_STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
             14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
             49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]


def header_info(path: Path) -> tuple:
    """(format, estimated JPEG quality or None) from the file header -- no full decode.
    Quality is estimated by matching the luminance table's scale to the IJG formula, so
    it's approximate (exact for libjpeg-style encoders, rough for cameras/others)."""
    try:
        with Image.open(path) as im:
            fmt = im.format
            q = None
            if fmt == "JPEG" and getattr(im, "quantization", None):
                t = im.quantization.get(0)
                if t is not None and len(t) == 64:
                    scale = 100.0 * sum(t) / sum(_STD_LUMA)
                    q = (200 - scale) / 2 if scale <= 100 else 5000 / scale
                    q = max(1, min(100, round(q)))
            return fmt, q
    except Exception:
        return "ERROR", None


def shortcut_table(df):
    with ThreadPoolExecutor(16) as pool:
        info = list(tqdm(pool.map(header_info, [paths.RAW / p for p in df["path"]], chunksize=64),
                         total=len(df), desc="headers"))
    d = df.assign(fmt=[i[0] for i in info], q=[i[1] for i in info],
                  short=df[["width", "height"]].min(axis=1),
                  square=(df["width"] == df["height"]))

    def summarise(g):
        jq = g["q"].dropna()
        return {"n": len(g), "jpeg_%": round(100 * (g["fmt"] == "JPEG").mean(), 1),
                "png_%": round(100 * (g["fmt"] == "PNG").mean(), 1),
                "jpeg_q_p10": jq.quantile(.1) if len(jq) else None, "jpeg_q_med": jq.median() if len(jq) else None,
                "short_p10": int(g["short"].quantile(.1)), "short_med": int(g["short"].median()),
                "short_p90": int(g["short"].quantile(.9)), "square_%": round(100 * g["square"].mean(), 1)}

    rows =[{"source": s, "folder": f, "label": l, **summarise(g)} for (s, f, l), g in d.groupby(["source", "folder", "label"])]
    rows += [{"source": "ALL", "folder": "REAL" if l == 0 else "FAKE", "label": l, **summarise(g)}
             for l, g in d.groupby("label")]
    t = pd.DataFrame(rows).sort_values(["label", "source", "folder"]).reset_index(drop=True)
    # short-side buckets per class: does any size range belong to one class only?
    bins = [0, 64, 160, 256, 384, 512, 768, 1024, 10 ** 6]
    names = ["<64", "64-159", "160-255", "256-383", "384-511", "512-767", "768-1023", "1024+"]
    b = pd.crosstab(pd.cut(d["short"], bins, right=False, labels=names), d["label"].map({0: "real", 1: "fake"}))
    return t, b


def contact_sheet(img_paths: list, title: str, out: Path) -> None:
    cols = 8
    rows = math.ceil(len(img_paths) / cols)
    sheet = Image.new("RGB", (cols * THUMB, rows * THUMB + 28), "white")
    ImageDraw.Draw(sheet).text((6, 6), title, fill="black")
    for i, p in enumerate(img_paths):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB, THUMB))
                sheet.paste(im, ((i % cols) * THUMB, 28 + (i // cols) * THUMB))
        except Exception:
            pass
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--per-sheet", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_manifest(args.version)
    print("Counts (label x split):")
    print(df.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())

    reals = df[df["label"] == 0]
    if len(reals):
        print("\nShare of REAL images by source (aim: no single source dominates):")
        print((reals["source"].value_counts(normalize=True) * 100).round(1).astype(str).add("%").to_string())
    fakes = df[df["label"] == 1]
    if len(fakes):
        print("\nShare of FAKE images by generator_family:")
        print((fakes["generator_family"].value_counts(normalize=True) * 100).round(1).astype(str).add("%").to_string())

    print("\nImage size by source/folder (median w x h, min short side):")
    g = df.assign(short=df[["width", "height"]].min(axis=1)).groupby(["source", "folder", "label"])
    print(g.agg(n=("img_id", "size"), w=("width", "median"), h=("height", "median"),
                min_short=("short", "min")).to_string())

    print("\nSHORTCUT CHECK -- format, JPEG quality, size, squareness per folder and per class:")
    t, buckets = shortcut_table(df)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.to_string(index=False))
        print("\nShort side buckets (count of images per class):")
        print(buckets.to_string())
    t.to_csv(paths.MANIFESTS / f"manifest_{args.version}_shortcuts.csv", index=False)

    out_dir = paths.MANIFESTS / f"manifest_{args.version}_preview"
    groups = list(df.groupby(["source", "folder", "label"]))
    for (src, folder, label), grp in tqdm(groups, desc="contact sheets"):
        sample = grp.sample(n=min(args.per_sheet, len(grp)), random_state=args.seed)
        tag = "FAKE" if label == 1 else "REAL"
        title = f"{src} / {folder}  -- manifest says {tag}  ({len(grp)} images, showing {len(sample)})"
        safe = f"{src}__{folder}".replace("/", "_").replace("\\", "_")
        contact_sheet([paths.RAW / p for p in sample["path"]], title, out_dir / f"{tag}__{safe}.jpg")
    print(f"\nwrote {len(groups)} contact sheet(s) to {out_dir} -- open them and check the labels by eye.")


if __name__ == "__main__":
    main()
