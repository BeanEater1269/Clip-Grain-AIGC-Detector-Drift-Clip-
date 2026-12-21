"""
Turns a manifest into the pixel cache training reads:
    data/cache/<version>/images/<split>/<img_id>/<variant>.jpg   (16 files per image)

Per image: training_clean() (crop to square; then EITHER the planned shrink from
shrink_plan_<version>.csv -- resize down to the planned size, plus a JPEG save at the
planned quality for small targets -- OR, for unplanned fakes >512, the seeded jitter crop;
resize to 512) -> the 15 robustness variants -> every one saved with
transforms.encode_jpeg() at ENCODER_JPEG_QUALITY, the same final JPEG pass inference
applies (so PNG fakes and JPEG reals reach the encoder in the same format).
The shrink plan (scripts/02_manifest/plan_shrink.py, fixed seed) must exist and its lock
must name the current manifest's sha256. The encoder quality and the plan's sha256 are
recorded in images/_cache_info.json; a later run with a different quality or plan refuses
to mix into the same cache.

Randomness (jitter crop, noise variants) is seeded per img_id, so rebuilding the cache
gives identical files. Images whose 16 files already exist are skipped (resumable).

Unlike v1, failures do NOT silently rewrite the manifest. They're reported and the
script exits non-zero; build_manifest.py already drops unreadable files, so a failure
here means something changed on disk and is worth looking at.

Usage:
    python scripts/03_cache/build_cache.py --version v2.0
    python scripts/03_cache/build_cache.py --version v2.0 --workers 12
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402
from features import load_manifest, manifest_sha256  # noqa: E402
from preprocess import rng_for, training_clean  # noqa: E402
from transforms import ENCODER_JPEG_QUALITY, VARIANT_NAMES, build_all_variants, encode_jpeg  # noqa: E402


def load_shrink_plan(version: str, df) -> tuple[dict, str]:
    """{img_id: (target_side or None, jpeg_q or None)} for planned images + plan sha256.
    Refuses a plan built from a different manifest or edited by hand."""
    import hashlib
    import pandas as pd
    csv = paths.MANIFESTS / f"shrink_plan_{version}.csv"
    lock = csv.with_suffix(".lock.json")
    if not csv.exists() or not lock.exists():
        raise SystemExit(f"{csv.name} missing -- run scripts/02_manifest/plan_shrink.py --version {version}")
    lk = json.loads(lock.read_text())
    sha = hashlib.sha256(csv.read_bytes()).hexdigest()
    if lk["plan_sha256"] != sha:
        raise SystemExit(f"{csv.name} doesn't match its lock (edited?) -- re-run plan_shrink.py")
    if lk["manifest_sha256"] != manifest_sha256(version):
        raise SystemExit(f"{csv.name} was built from a different manifest -- re-run plan_shrink.py")
    plan = pd.read_csv(csv)
    m = df[["img_id", "split"]].merge(plan[["img_id", "split"]], on=["img_id", "split"], how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        raise SystemExit(f"{csv.name} and the manifest list different images/splits -- re-run plan_shrink.py")
    if (plan["split"].eq("test") & plan["action"].ne("keep")).any():
        raise SystemExit("shrink plan touches the test split -- refusing")
    out = {}
    for r in plan[plan["action"] != "keep"].itertuples():
        q = None if pd.isna(r.jpeg_q) else int(r.jpeg_q)
        out[r.img_id] = (int(r.target_side), q)
    return out, sha


def process(job: tuple) -> str | None:
    raw_path, out_dir, img_id, label, shrink_to, shrink_q = job
    out_dir = Path(out_dir)
    if all((out_dir / f"{v}.jpg").exists() for v in VARIANT_NAMES):
        return None
    try:
        rng = rng_for(img_id)
        with Image.open(raw_path) as im:
            clean = training_clean(im, is_real=(label == 0), rng=rng,
                                   shrink_to=shrink_to, shrink_jpeg_q=shrink_q)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, img in build_all_variants(clean, rng).items():
            (out_dir / f"{name}.jpg").write_bytes(encode_jpeg(img))
        return None
    except Exception as e:
        return f"{raw_path}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = load_manifest(args.version)
    root = paths.images_dir(args.version)
    root.mkdir(parents=True, exist_ok=True)
    info_path = root / "_cache_info.json"
    plan, plan_sha = load_shrink_plan(args.version, df)
    info = {"encoder_jpeg_quality": ENCODER_JPEG_QUALITY, "shrink_plan_sha256": plan_sha}
    if info_path.exists() and json.loads(info_path.read_text()) != info:
        raise SystemExit(f"{info_path} says {info_path.read_text().strip()} but this code uses {info}. "
                         f"Delete {root} and rebuild -- mixing them would mix differently prepared images.")
    info_path.write_text(json.dumps(info))
    jobs = [(str(paths.RAW / r.path), str(root / r.split / r.img_id), r.img_id, int(r.label),
             *plan.get(r.img_id, (None, None))) for r in df.itertuples()]
    print(f"{len(jobs)} images; {len(plan)} follow the shrink plan "
          f"({sum(q is not None for _, q in plan.values())} with the extra JPEG save)")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        errors = [e for e in tqdm(pool.map(process, jobs, chunksize=16), total=len(jobs), desc="cache") if e]

    print(f"\ncached {len(jobs) - len(errors)}/{len(jobs)} images x {len(VARIANT_NAMES)} files -> {root}")
    if errors:
        print(f"{len(errors)} FAILED:\n  " + "\n  ".join(errors[:20]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
