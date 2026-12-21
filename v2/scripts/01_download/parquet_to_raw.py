"""
Sample images out of downloaded parquet shards (Hugging Face "image" columns) into
raw/<source>/<folder>/.

    python scripts/01_download/parquet_to_raw.py --source flickr30k --folder real --n 3000 \
        --parquet "<data root>/downloads/lmms-lab-encoder__flickr30k/data/test-00000-of-00009.parquet"

Optional --where "<column>=<value>" (repeatable) keeps only matching rows, e.g.
--where label=0 for SID-Set reals. --name-col picks a column for the output file name
(else the row index is used). --exclude-stems FILE skips rows whose output name (without
extension) is listed in FILE, one per line -- e.g. photos already taken from another
source under the same Open Images id; files already on disk with such a name are deleted.

Deterministic: rows are shuffled with a seed derived from (source, folder, seed) and
taken in that order. Every image is fully decoded with Pillow (decompression-bomb
warnings are errors) before it is written; the ORIGINAL bytes are saved unchanged with
the extension of their real format. Resumable. Writes raw/<source>/_download.json.
"""
import argparse
import io
import json
import random
import re
import sys
import warnings
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

Image.MAX_IMAGE_PIXELS = 64_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}


def image_bytes(cell):
    """HF image cells are {'bytes': ..., 'path': ...} structs (or raw bytes)."""
    if isinstance(cell, dict):
        return cell.get("bytes")
    return cell if isinstance(cell, (bytes, bytearray)) else None


def decode_ok(data: bytes):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return im.format if im.size[0] > 0 and im.size[1] > 0 else None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--parquet", required=True, action="append", type=Path)
    ap.add_argument("--image-col", default="image")
    ap.add_argument("--name-col", default=None)
    ap.add_argument("--where", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-stems", type=Path, default=None)
    ap.add_argument("--origin", default="")
    args = ap.parse_args()
    for s in (args.source, args.folder):
        if _SAFE.search(s) or s.startswith("."):
            raise SystemExit("--source/--folder must be [A-Za-z0-9._-]")
    where = [w.split("=", 1) for w in args.where]
    exclude = set()
    if args.exclude_stems:
        exclude = {ln.strip() for ln in args.exclude_stems.read_text(encoding="utf-8").splitlines() if ln.strip()}

    # 1. Index candidate rows (cheap columns only).
    cand = []
    for f in args.parquet:
        meta_cols = [c for c, _ in where] + ([args.name_col] if args.name_col else [])
        t = pq.read_table(f, columns=meta_cols) if meta_cols else None
        n_rows = pq.ParquetFile(f).metadata.num_rows
        for r in range(n_rows):
            if all(str(t.column(c)[r].as_py()) == v for c, v in where):
                name = str(t.column(args.name_col)[r].as_py()) if args.name_col else f"{f.stem}_{r}"
                cand.append((str(f), r, name))
    if len(cand) < args.n:
        raise SystemExit(f"only {len(cand)} matching rows, asked for {args.n}")
    rng = random.Random(zlib.crc32(f"{args.source}|{args.folder}|{args.seed}".encode()))
    rng.shuffle(cand)

    # 2. Take the first n usable rows in shuffled order. Rows are processed in batches
    #    grouped by parquet file so only ONE file's image column is in memory at a time
    #    (a shard can be ~0.5 GB); a batch that loses rows to bad/duplicate images is
    #    topped up from the next shuffled candidates.
    dest = paths.RAW / args.source / args.folder
    dest.mkdir(parents=True, exist_ok=True)
    taken, bad, seen, pos, n_excluded = [], 0, set(), 0, 0
    while len(taken) < args.n and pos < len(cand):
        batch = cand[pos:pos + (args.n - len(taken))]
        pos += len(batch)
        by_file = {}
        for f, r, name in batch:
            by_file.setdefault(f, []).append((r, name))
        for f in sorted(by_file):
            col = None
            for r, name in sorted(by_file[f]):
                base = name.rsplit(".", 1)[0] if Path(name).suffix.lower() in paths.IMG_EXTS else name
                stem = (_SAFE.sub("_", base).strip("._") or "x")[:120]
                existing = list(dest.glob(stem + ".*"))
                if stem in exclude:
                    for e in existing:
                        e.unlink()
                    n_excluded += 1
                    continue
                if existing:
                    taken.append(existing[0].name)
                    continue
                if col is None:
                    col = pq.read_table(f, columns=[args.image_col]).column(args.image_col)
                data = image_bytes(col[r].as_py())
                h = zlib.crc32(data) if data else None
                fmt = decode_ok(data) if data and h not in seen else None
                if not fmt or fmt not in EXT:
                    bad += 1
                    continue
                seen.add(h)
                out = dest / (stem + EXT[fmt])
                tmp = out.with_suffix(out.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(out)
                taken.append(out.name)
            del col
        print(f"  {len(taken)}/{args.n} taken", flush=True)
    if len(taken) < args.n:
        raise SystemExit(f"only {len(taken)} usable images, asked for {args.n}")

    meta_path = paths.RAW / args.source / "_download.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"source": args.source, "folders": {}}
    meta["folders"][args.folder] = {
        "method": "parquet_to_raw", "origin": args.origin, "n": len(taken), "skipped_bad_or_dup": bad,
        "excluded_by_list": n_excluded,
        "exclude_stems_file": str(args.exclude_stems) if args.exclude_stems else None,
        "parquet": [Path(p).name for p in map(str, args.parquet)], "where": args.where, "seed": args.seed,
        "extracted_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv)}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"{args.source}/{args.folder}: {len(taken)} images (skipped {bad} bad/dup, "
          f"{n_excluded} excluded by list) -> {dest}")


if __name__ == "__main__":
    main()
