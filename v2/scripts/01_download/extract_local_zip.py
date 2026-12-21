"""
Sample images out of a zip archive into raw/<source>/<folder>/, without unzipping (or,
for a remote zip, downloading) the whole archive.

  --zip PATH                          a local zip (e.g. the WildFake zips)
  --hf-zip OWNER/NAME@SHA:PATH.zip    a zip inside a Hugging Face dataset repo; only the
                                      zip index + the chosen members are fetched (HTTP
                                      range reads), pinned to a full commit sha

    python scripts/01_download/extract_local_zip.py --zip "C:/.../GAN_based.zip" \
        --source wildfake_gigagan --take "GAN_based/Advanced/GigaGAN/=gigagan:2000"

--take "<prefix inside zip>=<folder under raw/<source>/>:<count>"   (repeatable)

How images are picked (deterministic: same zip + args -> same files):
  - Only members under <prefix> with an image extension are considered.
  - The count is split EVENLY across the leaf directories under <prefix>, so one big
    subfolder (e.g. VQVAE's 50k faces vs 5k scenes) can't dominate. If a leaf has too
    few images, the shortfall moves to the others.
  - Within a leaf, members are shuffled with a seed derived from (source, prefix, seed).
  - Members with the same (CRC32, size) as one already taken are skipped (zip-level
    duplicates, e.g. a folder copied as "<name>_new").
  - --name-regex keeps only members whose FILE NAME matches (e.g. one family of reals).

Safety:
  - Member names are NEVER used as filesystem paths: output names are rebuilt from a
    sanitized [A-Za-z0-9._-] version of the path below <prefix>, flattened with "__".
  - Members over --max-mb are skipped (zip-bomb guard); every image is fully decoded with
    Pillow before it is written, with decompression-bomb warnings promoted to errors.
  - Resumable: files already on disk are counted, not rewritten.

Writes raw/<source>/_download.json (one entry per folder: where from, args, counts) and
raw/<source>/_members_<folder>.txt (the exact zip members taken, for reproducibility).
Several runs can fill different folders of the same source.
"""
import argparse
import io
import os
import json
import random
import re
import sys
import warnings
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

Image.MAX_IMAGE_PIXELS = 64_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def parse_take(s: str) -> tuple:
    try:
        prefix, rest = s.rsplit("=", 1)
        folder, n = rest.rsplit(":", 1)
        prefix = prefix.strip().strip("/") + "/"
        folder = folder.strip()
        if not folder or _SAFE.search(folder) or folder.startswith("."):
            raise ValueError
        return prefix, folder, int(n)
    except ValueError:
        raise SystemExit(f"bad --take {s!r}; expected '<zip prefix>=<folder>:<count>' "
                         f"with folder made of [A-Za-z0-9._-]")


def safe_name(rel: str) -> str:
    parts = [(_SAFE.sub("_", p).strip("._") or "x") for p in PurePosixPath(rel).parts]
    name = "__".join(parts)
    stem, dot, ext = name.rpartition(".")
    return (stem[:150] + dot + ext.lower()) if dot else name[:150]


def verify_image(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return im.size[0] > 0 and im.size[1] > 0
    except Exception:
        return False


def even_quotas(groups: dict, n: int) -> dict:
    """Split n across groups as evenly as possible, capped by each group's size."""
    quota, remaining, open_g = {g: 0 for g in groups}, n, sorted(groups)
    while remaining > 0 and open_g:
        share = max(1, remaining // len(open_g))
        for g in list(open_g):
            add = min(share, len(groups[g]) - quota[g], remaining)
            quota[g] += add
            remaining -= add
            if quota[g] >= len(groups[g]):
                open_g.remove(g)
            if remaining == 0:
                break
    return quota


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path)
    src.add_argument("--hf-zip", help="OWNER/NAME@<40-char sha>:path/in/repo.zip")
    ap.add_argument("--name-regex", default=None, help="keep only members whose file name matches")
    ap.add_argument("--source", required=True, help="raw/<source>/ name, must match sources.yaml")
    ap.add_argument("--take", required=True, action="append")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-mb", type=float, default=40.0)
    ap.add_argument("--origin", default="", help="free text: where the zip came from")
    args = ap.parse_args()

    if _SAFE.search(args.source):
        raise SystemExit("--source must be [A-Za-z0-9._-]")
    takes = [parse_take(t) for t in args.take]
    out_root = paths.RAW / args.source
    out_root.mkdir(parents=True, exist_ok=True)

    if args.zip:
        st = args.zip.stat()
        where_from = {"zip_name": args.zip.name, "zip_bytes": st.st_size,
                      "zip_mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()}
        zf = zipfile.ZipFile(args.zip)
    else:
        m = re.fullmatch(r"([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)@([0-9a-f]{40}):([A-Za-z0-9._/ -]+\.zip)", args.hf_zip)
        if not m or ".." in m.group(3).split("/"):
            raise SystemExit("--hf-zip must be OWNER/NAME@<40-char sha>:path/to/file.zip")
        os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "hf_home"))
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from huggingface_hub import HfFileSystem
        repo, rev, zpath = m.groups()
        where_from = {"hf_repo": repo, "revision": rev, "zip_path": zpath,
                      "url": f"https://huggingface.co/datasets/{repo}/blob/{rev}/{zpath}"}
        zf = zipfile.ZipFile(HfFileSystem().open(f"datasets/{repo}@{rev}/{zpath}", "rb", block_size=1 << 20))
    name_re = re.compile(args.name_regex) if args.name_regex else None
    infos = [i for i in zf.infolist() if not i.is_dir()
             and (name_re is None or name_re.fullmatch(PurePosixPath(i.filename).name))]
    seen_crc, taken_members, summary = set(), [], []

    for prefix, folder, n in takes:
        groups = defaultdict(list)
        for i in infos:
            if i.filename.startswith(prefix) and PurePosixPath(i.filename).suffix.lower() in paths.IMG_EXTS:
                groups[str(PurePosixPath(i.filename).parent)].append(i)
        if not groups:
            raise SystemExit(f"no images under '{prefix}' in {args.zip.name}")
        total = sum(len(v) for v in groups.values())
        if total < n:
            raise SystemExit(f"'{prefix}' has only {total} images, asked for {n}")
        rng = random.Random(zlib.crc32(f"{args.source}|{prefix}|{args.seed}".encode()))
        for g in sorted(groups):
            groups[g].sort(key=lambda i: i.filename)
            rng.shuffle(groups[g])
        quota = even_quotas(groups, n)

        dest = out_root / folder
        dest.mkdir(parents=True, exist_ok=True)
        got = defaultdict(int)
        skipped = {"dup": 0, "too_big": 0, "bad_image": 0}
        # Pass over leaves; a leaf that runs out of usable members hands its shortfall on.
        pending = dict(quota)
        cursors = {g: 0 for g in groups}
        while sum(pending.values()) > 0:
            progressed = False
            for g in sorted(groups):
                while pending[g] > 0 and cursors[g] < len(groups[g]):
                    i = groups[g][cursors[g]]
                    cursors[g] += 1
                    key = (i.CRC, i.file_size)
                    if key in seen_crc:
                        skipped["dup"] += 1
                        continue
                    if i.file_size > args.max_mb * 1e6:
                        skipped["too_big"] += 1
                        continue
                    out = dest / safe_name(i.filename[len(prefix):])
                    if not out.exists():
                        data = zf.read(i)
                        if not verify_image(data):
                            skipped["bad_image"] += 1
                            continue
                        tmp = out.with_suffix(out.suffix + ".part")
                        tmp.write_bytes(data)
                        tmp.replace(out)
                    seen_crc.add(key)
                    taken_members.append(f"{folder}\t{i.filename}\t{out.name}")
                    pending[g] -= 1
                    got[g] += 1
                    progressed = True
                if pending[g] > 0 and cursors[g] >= len(groups[g]):
                    # hand shortfall to leaves that still have members
                    others = [o for o in sorted(groups) if cursors[o] < len(groups[o]) and o != g]
                    if others:
                        pending[others[0]] += pending[g]
                    pending[g] = 0
            if not progressed and sum(pending.values()) > 0:
                break
        n_got = sum(got.values())
        print(f"{folder}: {n_got}/{n} from '{prefix}'  per leaf: "
              + ", ".join(f"{PurePosixPath(g).relative_to(prefix.rstrip('/'))}={c}" for g, c in sorted(got.items()))
              + f"  skipped: {skipped}")
        summary.append({"prefix": prefix, "folder": folder, "requested": n, "taken": n_got,
                        "per_leaf": dict(got), "skipped": skipped, "available": total})
        (out_root / f"_members_{folder}.txt").write_text(
            "folder\tzip_member\tsaved_as\n" + "\n".join(t for t in taken_members if t.startswith(folder + "\t")) + "\n",
            encoding="utf-8")
        if n_got < n:
            raise SystemExit(f"{folder}: only {n_got} usable images, asked for {n}")

    meta_path = out_root / "_download.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if "folders" not in meta:   # older single-run layout -> keep it under its folders
        old = meta
        meta = {"source": args.source, "folders": {t["folder"]: {**{k: v for k, v in old.items() if k != "takes"}, "take": t}
                                                    for t in old.get("takes", [])}}
    for t in summary:
        meta["folders"][t["folder"]] = {
            "method": "extract_local_zip", "origin": args.origin, **where_from,
            "name_regex": args.name_regex, "seed": args.seed, "take": t,
            "extracted_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv)}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{args.source}: done -> {out_root}")


if __name__ == "__main__":
    main()
