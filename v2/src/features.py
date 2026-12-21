"""
Loads one split's cached features, joined to the manifest, with STRICT alignment.

What went wrong in v1, and the rule that replaces it:
  - v1 baked labels into the embeddings .npz (shared via Google Drive). Training read
    labels from there, so a stale embeddings file silently carried stale labels.
    -> v2 feature files hold NO labels. Labels come from the manifest, every time.
  - v1 merged embeddings + signals and only WARNED when rows didn't match, so a run
    silently trained on 10,558 of 24,000 images and validated on 169 of 3,000.
    -> v2 raises unless every file has exactly the same (img_id, variant) keys, every
       image has all 16 variants, and the img_ids equal the manifest's for that split.

Feature file layout (all written by scripts/04_features/*):
  features/<split>/clip_<backbone>.npz : img_ids, variant, embeddings (N, D)
  features/<split>/<group>.npz         : img_ids, variant, <one array per column>
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from signals import SIGNAL_GROUPS, columns_for
from transforms import VARIANT_NAMES

N_VAR = len(VARIANT_NAMES)
_VAR_INDEX = {v: i for i, v in enumerate(VARIANT_NAMES)}


class AlignmentError(SystemExit):
    pass


@dataclass
class SplitData:
    """Images x variants, in VARIANT_NAMES order (index 0 = clean)."""
    img_ids: np.ndarray        # (n_img,)
    labels: np.ndarray         # (n_img,) int, from the manifest
    source: np.ndarray         # (n_img,)
    family: np.ndarray         # (n_img,)
    emb: np.ndarray            # (n_img, 16, D) float32
    signals_raw: np.ndarray    # (n_img, 16, S) float64, S may be 0
    signal_columns: list


def manifest_sha256(version: str) -> str:
    """sha256 of the manifest CSV, verified against its .lock.json (hand-edited
    manifests are how v1's labels went wrong -- edits must go through sources.yaml)."""
    import json

    from runs import sha256_file
    p, lock = paths.manifest_path(version), paths.manifest_lock_path(version)
    sha = sha256_file(p)
    if not lock.exists():
        raise AlignmentError(f"{lock} missing -- rebuild the manifest with build_manifest.py")
    if json.loads(lock.read_text())["manifest_sha256"] != sha:
        raise AlignmentError(f"{p} was modified after build_manifest.py wrote it (sha256 differs "
                             f"from {lock.name}). Change sources.yaml and rebuild instead.")
    return sha


def load_manifest(version: str) -> pd.DataFrame:
    p = paths.manifest_path(version)
    if not p.exists():
        raise SystemExit(f"manifest not found: {p} (run scripts/02_manifest/build_manifest.py)")
    manifest_sha256(version)
    df = pd.read_csv(p)
    if df["img_id"].duplicated().any():
        raise AlignmentError(f"{p} has duplicate img_id values")
    return df


def _sorted_keys(npz, path: Path) -> np.ndarray:
    """Row order that sorts by (img_id, VARIANT_NAMES index); validates completeness."""
    ids = npz["img_ids"].astype(str)
    var = npz["variant"].astype(str)
    unknown = set(var) - set(_VAR_INDEX)
    if unknown:
        raise AlignmentError(f"{path}: unknown variant names {sorted(unknown)[:5]}")
    vidx = np.array([_VAR_INDEX[v] for v in var])
    order = np.lexsort((vidx, ids))
    ids_s, vidx_s = ids[order], vidx[order]
    n_img = len(np.unique(ids_s))
    if len(ids_s) != n_img * N_VAR or not np.array_equal(vidx_s, np.tile(np.arange(N_VAR), n_img)):
        raise AlignmentError(f"{path}: not every image has exactly the {N_VAR} variants "
                             f"({len(ids_s)} rows for {n_img} images)")
    return order


def _load_npz(path: Path):
    if not path.exists():
        raise SystemExit(f"missing feature file: {path}")
    return np.load(path, allow_pickle=True)


def load_split(version: str, split: str, groups: list, backbone: str = "l14",
               manifest: pd.DataFrame | None = None) -> SplitData:
    manifest = load_manifest(version) if manifest is None else manifest
    fdir = paths.features_dir(version) / split
    m = manifest[manifest["split"] == split].set_index("img_id")

    emb_path = fdir / f"clip_{backbone}.npz"
    emb_npz = _load_npz(emb_path)
    order = _sorted_keys(emb_npz, emb_path)
    ids = emb_npz["img_ids"].astype(str)[order]
    img_ids = ids[::N_VAR]

    # 1. Feature img_ids must equal the manifest's split membership exactly.
    want, have = set(m.index.astype(str)), set(img_ids)
    if want != have:
        raise AlignmentError(
            f"{emb_path}: img_ids do not match manifest_{version} split '{split}' -- "
            f"{len(want - have)} in manifest but not features, {len(have - want)} in features "
            f"but not manifest. Features were built from a different manifest; rebuild them.")
    emb = emb_npz["embeddings"][order].astype(np.float32).reshape(len(img_ids), N_VAR, -1)

    # 2. Every signal file must have exactly the same keys, in the same sorted order.
    cols = columns_for(groups)
    sig_blocks = []
    for g in groups:
        gpath = fdir / f"{g}.npz"
        gnpz = _load_npz(gpath)
        gorder = _sorted_keys(gnpz, gpath)
        if not np.array_equal(gnpz["img_ids"].astype(str)[gorder], ids):
            raise AlignmentError(f"{gpath}: (img_id, variant) keys differ from {emb_path}")
        block = np.stack([gnpz[c][gorder] for c in SIGNAL_GROUPS[g].columns], axis=1)
        sig_blocks.append(block.astype(np.float64))
    signals = (np.concatenate(sig_blocks, axis=1) if sig_blocks
               else np.zeros((len(ids), 0))).reshape(len(img_ids), N_VAR, len(cols))
    if not np.isfinite(signals).all():
        raise AlignmentError(f"{fdir}: non-finite signal values")

    rows = m.loc[img_ids]
    return SplitData(
        img_ids=img_ids,
        labels=rows["label"].to_numpy().astype(int),
        source=rows["source"].to_numpy().astype(str),
        family=rows["generator_family"].to_numpy().astype(str),
        emb=emb, signals_raw=signals, signal_columns=cols,
    )


def train_norm_stats(train: SplitData) -> tuple[list, list]:
    """Mean/std over ALL train rows (every variant) -- never computed on val/test."""
    s = train.signals_raw.shape[-1]
    if s == 0:
        return [], []
    flat = train.signals_raw.reshape(-1, s)
    mean, std = flat.mean(axis=0), flat.std(axis=0)
    std[std == 0] = 1.0
    return mean.tolist(), std.tolist()


def normalize(signals_raw: np.ndarray, mean, std) -> np.ndarray:
    if signals_raw.shape[-1] == 0:
        return signals_raw.astype(np.float32)
    return ((signals_raw - np.asarray(mean)) / np.asarray(std)).astype(np.float32)
