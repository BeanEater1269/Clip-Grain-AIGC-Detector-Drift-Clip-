"""
Unsplash Lite -> raw/unsplash/real/<photo_id>.jpg

    python scripts/01_download/unsplash_lite.py --n 6000

1. Uses the official Unsplash Lite research dataset zip (metadata tables only, no
   images): https://unsplash.com/data/lite/latest -> unsplash-datasets.s3.amazonaws.com.
   Expected at <data root>/downloads/unsplash_lite/ (downloaded with curl; its sha256 is
   recorded in _download.json).
2. Filters photos.tsv000 to ones that are very likely REAL camera photos, because a
   generated image or 3D render in the real class is a label error:
     - EXIF camera make present (shot on a camera),
     - submitted before 2022 (before AI image generators were mainstream),
     - description / AI caption doesn't mention render / 3D / illustration / CGI / AI.
3. Seeded random sample of --n, then downloads each from images.unsplash.com resized
   server-side so the LONG side is --long-side px (default 1080), JPEG --quality.
   Full-size originals are 4000px+, which would make real photos systematically much
   more downscaled than the 512-1024px fakes (a size shortcut; see README).

Safety: only https://images.unsplash.com/ URLs are fetched; responses must be
image/jpeg under 20 MB and fully decode in Pillow; 4 parallel connections, retries with
backoff; resumable. Licence: Unsplash Lite terms allow downloading + training ML
models internally, NOT redistributing the images -- they stay out of git (raw/ is
gitignored) and must not be shared.
"""
import argparse
import hashlib
import io
import json
import random
import sys
import time
import urllib.request
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

Image.MAX_IMAGE_PIXELS = 64_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)
ZIP_NAME = "unsplash-research-dataset-lite-latest.zip"
HOST = "https://images.unsplash.com/"
EXCLUDE_WORDS = r"(?i)\b(?:3d|render|rendering|rendered|illustration|cgi|digital art|ai generated|ai-generated|midjourney|stable diffusion)\b"


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    text = df["photo_description"].fillna("") + " " + df["ai_description"].fillna("")
    keep = (df["exif_camera_make"].notna()
            & (df["photo_submitted_at"].str[:4].astype(int) < 2022)
            & ~text.str.contains(EXCLUDE_WORDS, regex=True)
            & df["photo_image_url"].str.startswith(HOST))
    return df[keep]


def fetch(job: tuple) -> str | None:
    url, out = job
    if out.exists():
        return None
    err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                if not r.geturl().startswith(HOST):
                    return f"{url}: redirected off-host"
                if r.headers.get_content_type() != "image/jpeg":
                    return f"{url}: content-type {r.headers.get_content_type()}"
                data = r.read(20_000_001)
            if len(data) > 20_000_000:
                return f"{url}: over 20 MB"
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                if im.format != "JPEG":
                    return f"{url}: not a JPEG"
            tmp = out.with_suffix(".jpg.part")
            tmp.write_bytes(data)
            tmp.replace(out)
            return None
        except Exception as e:  # network hiccup or bad image -> retry, then give up
            err = e
            time.sleep(2 ** attempt)
    return f"{url}: {err}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--long-side", type=int, default=1080)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    zpath = paths.DATA_ROOT / "downloads" / "unsplash_lite" / ZIP_NAME
    if not zpath.exists():
        raise SystemExit(f"{zpath} missing -- download it first:\n  curl -L -o \"{zpath}\" "
                         f"https://unsplash.com/data/lite/latest")
    zsha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    with zipfile.ZipFile(zpath) as z:
        df = pd.read_csv(z.open("photos.tsv000"), sep="\t", low_memory=False)
    ok = eligible(df).sort_values("photo_id")
    print(f"photos.tsv000: {len(df)} photos, {len(ok)} pass the real-photo filter")
    if len(ok) < args.n:
        raise SystemExit(f"only {len(ok)} eligible, asked for {args.n}")
    ids = ok["photo_id"].tolist()
    random.Random(args.seed).shuffle(ids)
    url_of = dict(zip(ok["photo_id"], ok["photo_image_url"]))

    dest = paths.RAW / "unsplash" / "real"
    dest.mkdir(parents=True, exist_ok=True)
    params = f"?fm=jpg&q={args.quality}&fit=max&w={args.long_side}&h={args.long_side}"
    taken, failed, pos = 0, [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        while taken < args.n and pos < len(ids):
            batch = ids[pos:pos + (args.n - taken)]
            pos += len(batch)
            jobs = [(url_of[i] + params, dest / f"{i.replace('/', '_')}.jpg") for i in batch]
            errs = list(pool.map(fetch, jobs))
            failed += [e for e in errs if e]
            taken = len(list(dest.glob("*.jpg")))
            print(f"  {taken}/{args.n} downloaded ({len(failed)} failed so far)", flush=True)
    if taken < args.n:
        raise SystemExit(f"only {taken} downloaded")

    (paths.RAW / "unsplash" / "_download.json").write_text(json.dumps({
        "source": "unsplash", "folders": {"real": {
            "method": "unsplash_lite.py", "dataset_zip": ZIP_NAME, "dataset_zip_sha256": zsha,
            "dataset_url": "https://unsplash.com/data/lite/latest", "licence": "Unsplash Lite dataset terms "
            "(download + internal ML training allowed; no redistribution)",
            "filter": {"exif_camera_make": "present", "submitted_before": 2022, "exclude_words": EXCLUDE_WORDS},
            "n_photos_in_table": len(df), "n_eligible": len(ok), "n": taken, "failed": failed[:50],
            "url_params": params, "seed": args.seed,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv)}},
    }, indent=2))
    print(f"unsplash/real: {taken} images -> {dest}")


if __name__ == "__main__":
    main()
