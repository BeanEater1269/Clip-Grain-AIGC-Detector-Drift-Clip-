"""
Download specific DATA files from a Hugging Face dataset repo, pinned to one commit.

    python scripts/01_download/hf_download_files.py --repo yanbax/CIFAKE_autotrain_compatible \
        --revision f67ae8dedee6bb83e7523f6ce3b715a12147a200 --file train.zip

Files land in <data root>/downloads/<owner>__<name>/<path in repo>, NOT in raw/: they
are archives/parquet shards that a second script (extract_local_zip.py or
parquet_to_raw.py) samples images out of.

Safety rules this script enforces:
  - Only data file types (.zip .parquet .tsv .csv .json .txt) -- never code, pickles or
    model weights, and nothing is ever executed or imported from the download.
  - Uses plain file download (hf_hub_download); no `datasets.load_dataset`, so no
    dataset loading scripts / trust_remote_code.
  - --revision must be a full 40-char commit sha, so a teammate gets the same bytes.
  - The Hugging Face cache (HF_HOME) is put under the data root, so nothing large is
    written to the system drive.
  - Each file's sha256 + size is appended to downloads/<repo>/_files.json.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

ALLOWED = {".zip", ".parquet", ".tsv", ".csv", ".json", ".txt"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="dataset repo id, owner/name")
    ap.add_argument("--revision", required=True, help="full commit sha")
    ap.add_argument("--file", required=True, action="append", help="path inside the repo (repeatable)")
    args = ap.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise SystemExit("--revision must be a full 40-character commit sha")
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", args.repo):
        raise SystemExit("--repo must look like owner/name")
    for f in args.file:
        pp = PurePosixPath(f)
        if pp.is_absolute() or ".." in pp.parts or pp.suffix.lower() not in ALLOWED:
            raise SystemExit(f"refusing '{f}': only relative paths to {sorted(ALLOWED)} files")

    os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "hf_home"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import hf_hub_download  # after HF_HOME is set

    out = paths.DATA_ROOT / "downloads" / args.repo.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "_files.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for f in args.file:
        p = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename=f,
                                 revision=args.revision, local_dir=out))
        log[f] = {"bytes": p.stat().st_size, "sha256": sha256(p), "revision": args.revision,
                  "url": f"https://huggingface.co/datasets/{args.repo}/blob/{args.revision}/{f}",
                  "downloaded_utc": datetime.now(timezone.utc).isoformat()}
        print(f"{f}: {log[f]['bytes'] / 1e6:.1f} MB -> {p}")
    log_path.write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
