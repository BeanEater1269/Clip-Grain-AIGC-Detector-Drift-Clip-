"""
Pre-flight check before training: loads every split exactly the way train.py will and
fails loudly on any mismatch -- manifest edited after build, features built from a
different manifest, missing variants, signal files out of step with embeddings,
non-finite values. Prints per-split counts and label balance when everything lines up.

Usage:
    python scripts/utils/check_alignment.py --version v2.0
    python scripts/utils/check_alignment.py --version v2.0 --signals pixel
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import features as feat  # noqa: E402
from signals import SIGNAL_GROUPS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--signals", default=",".join(SIGNAL_GROUPS))
    ap.add_argument("--backbone", default="l14")
    args = ap.parse_args()

    groups = [] if args.signals == "none" else args.signals.split(",")
    manifest = feat.load_manifest(args.version)
    print(f"manifest_{args.version}: {len(manifest)} images, sha256 {feat.manifest_sha256(args.version)[:16]}...")
    for split in ("train", "val", "test"):
        d = feat.load_split(args.version, split, groups, args.backbone, manifest)
        print(f"  {split:<5} OK  {len(d.img_ids):>6} images x 16 variants | emb dim {d.emb.shape[-1]} | "
              f"signals {len(d.signal_columns)} | real {int((d.labels == 0).sum())} / fake {int((d.labels == 1).sum())}")
    print("all splits aligned.")


if __name__ == "__main__":
    main()
