"""
Every on-disk location in v2, in one place. Scripts import from here instead of
hard-coding "data/cache/..." strings, so the layout can only be described once.

All paths are relative to the v2/ root, whatever directory a script is run from.
"""
import os
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent.parent

CONFIGS = V2_ROOT / "configs"
SOURCES_YAML = CONFIGS / "sources.yaml"

DATA = V2_ROOT / "data"
MANIFESTS = DATA / "manifests"        # manifest_<version>.csv + .lock.json (small, in git)


def _data_root() -> Path:
    """Where the BIG folders (raw/ and cache/) live. Defaults to v2/data/, but can be
    moved to another drive per machine without touching code:
      1. env var V2_DATA_ROOT, else
      2. first line of configs/data_root.txt (gitignored, one per machine), else
      3. v2/data/
    Manifest paths are relative to RAW, so moving the root never changes a manifest."""
    env = os.environ.get("V2_DATA_ROOT", "").strip()
    if env:
        return Path(env)
    f = CONFIGS / "data_root.txt"
    if f.exists():
        line = f.read_text(encoding="utf-8").strip().splitlines()
        if line and line[0].strip():
            return Path(line[0].strip())
    return DATA


DATA_ROOT = _data_root()
RAW = DATA_ROOT / "raw"               # raw/<source>/<folder>/...  (as downloaded)
CACHE = DATA_ROOT / "cache"


def cache_dir(manifest_version: str) -> Path:
    """Everything derived from one manifest lives under its own version folder, so a
    new manifest can never be silently mixed with features from an old one."""
    return CACHE / manifest_version


def images_dir(manifest_version: str) -> Path:
    return cache_dir(manifest_version) / "images"     # images/<split>/<img_id>/<variant>.jpg


def features_dir(manifest_version: str) -> Path:
    return cache_dir(manifest_version) / "features"   # features/<split>/<group>.npz


def manifest_path(manifest_version: str) -> Path:
    return MANIFESTS / f"manifest_{manifest_version}.csv"


def manifest_lock_path(manifest_version: str) -> Path:
    return MANIFESTS / f"manifest_{manifest_version}.lock.json"


# Outside test sets: images live on the data drive (<data root>/external_test/<set>/{real,fake}/...);
# each set's SET.yaml provenance file is also kept in git at v2/external_test/<set>/SET.yaml.
EXTERNAL_TEST = DATA_ROOT / "external_test"
RUNS = V2_ROOT / "runs"                              # runs/<run_name>/{model.pt,run.json,eval/}

SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
