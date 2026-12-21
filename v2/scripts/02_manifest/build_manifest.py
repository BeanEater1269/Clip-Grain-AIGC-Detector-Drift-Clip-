"""
Builds data/manifests/manifest_<version>.csv from configs/sources.yaml.

Steps:
  1. For each `status: ready` source, walk data/raw/<source>/ and assign every image a
     label from the explicit `folders` map. Unmapped folders STOP the build.
  2. Decode every image (drops unreadable files, records width/height) and sha1 it.
  3. Drop exact duplicates (same sha1) -- within the manifest, and against any images
     already in external_test/ so the outside test can't leak into training.
  4. Apply per-folder caps (seeded random sample).
  5. Split train/val/test, stratified by source + generator_family + label, at the
     image level, before any augmentation exists.
  6. Write the CSV (paths relative to data/raw/) + a .lock.json with its sha256 and
     counts. Downstream scripts refuse to mix artifacts from different manifests.

Columns: img_id, path, source, folder, generator_family, label, split, sha1, width, height
img_id = <source>_<first 12 hex of sha1>: content-based, stable across machines.

Usage:
    python scripts/02_manifest/build_manifest.py --version v2.0
    python scripts/02_manifest/build_manifest.py --version v2.0 --dry-run
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from runs import now_utc, sha256_file  # noqa: E402


def load_config() -> dict:
    cfg = yaml.safe_load(paths.SOURCES_YAML.read_text(encoding="utf-8")) or {}
    cfg.setdefault("sources", {})
    cfg.setdefault("held_out", [])
    return cfg


def validate_config(cfg: dict) -> dict:
    ready = {n: s for n, s in (cfg["sources"] or {}).items() if (s or {}).get("status") == "ready"}
    errors = []
    for name in set(cfg["held_out"] or []) & set(cfg["sources"] or {}):
        errors.append(f"'{name}' is both a training source and held_out for external tests")
    for name, s in ready.items():
        for key in ("url", "license", "download", "folders"):
            if not s.get(key):
                errors.append(f"{name}: missing required field '{key}'")
        for folder, spec in (s.get("folders") or {}).items():
            if spec.get("label") not in (0, 1):
                errors.append(f"{name}/{folder}: label must be 0 or 1")
            fam = spec.get("generator_family")
            if not fam:
                errors.append(f"{name}/{folder}: generator_family required")
            elif (spec.get("label") == 0) != (fam == "real"):
                errors.append(f"{name}/{folder}: generator_family must be 'real' iff label is 0")
    if errors:
        raise SystemExit("sources.yaml errors:\n  " + "\n  ".join(errors))
    return ready


def scan_source(name: str, spec: dict) -> list:
    root = paths.RAW / name
    if not root.exists():
        raise SystemExit(f"{name}: {root} does not exist -- download it first")
    folders = {PurePosixPath(k.strip("/")): v for k, v in spec["folders"].items()}
    excludes = [PurePosixPath(e.strip("/")) for e in spec.get("exclude") or []]

    def under(rel: PurePosixPath, base: PurePosixPath) -> bool:
        return rel == base or base in rel.parents

    rows, unmapped = [], {}
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in paths.IMG_EXTS:
            continue
        rel = PurePosixPath(p.relative_to(root).as_posix())
        if any(under(rel, e) for e in excludes):
            continue
        # most specific (deepest) mapped folder wins
        match = max((f for f in folders if under(rel, f)), key=lambda f: len(f.parts), default=None)
        if match is None:
            unmapped[str(rel.parent)] = unmapped.get(str(rel.parent), 0) + 1
            continue
        fs = folders[match]
        rows.append({"path": f"{name}/{rel}", "source": name, "folder": str(match),
                     "generator_family": fs["generator_family"], "label": int(fs["label"]),
                     "_cap": fs.get("cap")})
    if unmapped:
        listing = "\n    ".join(f"{k}  ({v} images)" for k, v in sorted(unmapped.items())[:20])
        raise SystemExit(f"{name}: images in folders not mapped in sources.yaml "
                         f"(map them or add to exclude):\n    {listing}")
    missing = [str(f) for f in folders if not any(r["folder"] == str(f) for r in rows)]
    if missing:
        raise SystemExit(f"{name}: mapped folder(s) contain no images: {missing}")
    return rows


def inspect(path_str: str) -> tuple:
    """(sha1, width, height) or (None, None, None) if it won't fully decode."""
    try:
        data = Path(path_str).read_bytes()
        with Image.open(path_str) as im:
            im.load()
            w, h = im.size
        return hashlib.sha1(data).hexdigest(), w, h
    except Exception:
        return None, None, None


def external_test_hashes() -> set:
    files = [p for p in paths.EXTERNAL_TEST.rglob("*") if p.suffix.lower() in paths.IMG_EXTS]
    return {hashlib.sha1(p.read_bytes()).hexdigest() for p in files}


def apply_caps(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = []
    for (_, _), g in df.groupby(["source", "folder"], sort=True):
        cap = g["_cap"].iloc[0]
        if cap is not None and not pd.isna(cap) and len(g) > int(cap):
            g = g.sample(n=int(cap), random_state=seed)
        parts.append(g)
    return pd.concat(parts).sort_values("img_id").reset_index(drop=True)


def add_split(df: pd.DataFrame, fr: dict, seed: int) -> pd.DataFrame:
    key = df["source"] + "|" + df["generator_family"] + "|" + df["label"].astype(str)
    small = key.value_counts()
    small = small[small < 10]
    if len(small):
        raise SystemExit(f"strata too small to split (<10 images): {small.to_dict()}")
    hold = fr["val"] + fr["test"]
    tr, rest = train_test_split(df.index, test_size=hold, stratify=key, random_state=seed)
    va, te = train_test_split(rest, test_size=fr["test"] / hold, stratify=key.loc[rest], random_state=seed)
    df = df.copy()
    df["split"] = "train"
    df.loc[va, "split"] = "val"
    df.loc[te, "split"] = "test"
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="manifest version tag, e.g. v2.0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="scan + report, write nothing")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_csv, out_lock = paths.manifest_path(args.version), paths.manifest_lock_path(args.version)
    if out_csv.exists() and not (args.overwrite or args.dry_run):
        raise SystemExit(f"{out_csv} exists. Manifests are immutable once used -- pick a new "
                         f"--version (or --overwrite if nothing was built from it yet).")

    cfg = load_config()
    ready = validate_config(cfg)
    if not ready:
        raise SystemExit("no sources with status: ready in configs/sources.yaml -- nothing to build")
    split_cfg = cfg.get("split", {})
    seed = int(split_cfg.get("seed", 0))
    fr = {k: float(split_cfg.get(k, d)) for k, d in (("train", .8), ("val", .1), ("test", .1))}
    if abs(sum(fr.values()) - 1) > 1e-6:
        raise SystemExit(f"split fractions must sum to 1: {fr}")

    rows = []
    for name, spec in ready.items():
        r = scan_source(name, spec)
        print(f"  {name}: {len(r)} images in {len(spec['folders'])} mapped folder(s)")
        rows.extend(r)
    df = pd.DataFrame(rows)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        info = list(tqdm(pool.map(inspect, [str(paths.RAW / p) for p in df["path"]], chunksize=64),
                         total=len(df), desc="decode+hash"))
    df[["sha1", "width", "height"]] = pd.DataFrame(info, index=df.index)
    bad = df["sha1"].isna()
    if bad.any():
        print(f"  dropped {int(bad.sum())} unreadable file(s), e.g. {df.loc[bad, 'path'].head(3).tolist()}")
    df = df[~bad].copy()
    df["width"], df["height"] = df["width"].astype(int), df["height"].astype(int)

    # Exact-duplicate removal. A sha1 appearing under BOTH labels is a labeling conflict.
    conflict = df.groupby("sha1")["label"].nunique()
    conflict = conflict[conflict > 1]
    if len(conflict):
        ex = df[df["sha1"].isin(conflict.index)][["path", "label"]].head(6).to_string(index=False)
        raise SystemExit(f"{len(conflict)} identical image(s) labeled both real and fake:\n{ex}")
    dup = df["sha1"].duplicated()
    if dup.any():
        print(f"  dropped {int(dup.sum())} exact duplicate(s)")
    df = df[~dup].copy()
    ext = external_test_hashes()
    leak = df["sha1"].isin(ext)
    if leak.any():
        print(f"  dropped {int(leak.sum())} image(s) also present in external_test/")
    df = df[~leak].copy()

    df["img_id"] = df["source"] + "_" + df["sha1"].str[:12]
    if df["img_id"].duplicated().any():
        raise SystemExit("img_id collision (12-hex sha1 prefix) -- widen the prefix")

    df = apply_caps(df, seed)
    df = add_split(df, fr, seed)
    cols = ["img_id", "path", "source", "folder", "generator_family", "label", "split", "sha1", "width", "height"]
    df = df[cols]

    print("\nCounts (source / generator_family / label x split):")
    print(df.groupby(["source", "generator_family", "label", "split"]).size().unstack(fill_value=0).to_string())
    print("\nTotals by label x split:")
    print(df.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    lock = {
        "version": args.version,
        "created_utc": now_utc(),
        "manifest_sha256": sha256_file(out_csv),
        "sources_yaml_sha256": sha256_file(paths.SOURCES_YAML),
        "n_images": int(len(df)),
        "counts": {f"{s}|{g}|{l}|{sp}": int(n) for (s, g, l, sp), n in
                   df.groupby(["source", "generator_family", "label", "split"]).size().items()},
    }
    out_lock.write_text(json.dumps(lock, indent=2))
    print(f"\nwrote {out_csv} ({len(df)} rows) and {out_lock.name}")
    print("next: python scripts/02_manifest/verify_data.py --version", args.version)


if __name__ == "__main__":
    main()
