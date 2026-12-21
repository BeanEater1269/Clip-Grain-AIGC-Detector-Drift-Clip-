"""
TEMPLATE -- copy to scripts/01_download/<source_name>.py once a source is agreed.
STATUS: PENDING (sources not decided yet; see configs/sources.yaml).

Contract every downloader must follow:
  1. Write ONLY under data/raw/<source_name>/, keeping the dataset's own folder
     structure (e.g. 0_real/, 1_fake/). Do NOT re-sort images into real/fake by hand --
     labels are assigned by configs/sources.yaml `folders`, nowhere else.
  2. Be deterministic: fixed seed / fixed subset, so a teammate gets the same files.
  3. Skip files that already exist (resumable).
  4. Write data/raw/<source_name>/_download.json: url, revision/commit if any, date,
     n files, and the exact command used.
  5. Never download a source listed under `held_out` in sources.yaml into data/raw/
     (those belong in external_test/).

Then add the source to configs/sources.yaml with status: ready and run
    python scripts/02_manifest/build_manifest.py --version <v> --dry-run

Usage (once filled in):
    python scripts/01_download/<source_name>.py --n 2500
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

SOURCE_NAME = "TODO"          # must match the key in configs/sources.yaml
URL = "TODO"
LICENSE = "TODO"


def download(out_root: Path, n: int, seed: int) -> int:
    """TODO: fetch up to n files into out_root/<dataset's own subfolders>/. Return count."""
    raise NotImplementedError("source not decided yet -- fill in once agreed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_root = paths.RAW / SOURCE_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    count = download(out_root, args.n, args.seed)
    (out_root / "_download.json").write_text(json.dumps({
        "source": SOURCE_NAME, "url": URL, "license": LICENSE, "n_files": count, "seed": args.seed,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv),
    }, indent=2))
    print(f"{SOURCE_NAME}: {count} files in {out_root}")


if __name__ == "__main__":
    main()
