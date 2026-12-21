"""
Community Forensics-Small (HF OwensLab/CommunityForensics-Small, CC-BY-NC-SA-4.0)
-> raw/commfor/<group>/<model>__<image_name>      FAKES ONLY

    python scripts/01_download/commfor_small.py meta                 # 1. metadata of all shards
    python scripts/01_download/commfor_small.py select               # 2. choose rows + shards
    python scripts/01_download/commfor_small.py fetch                # 3. download shards, extract, delete
    python scripts/utils/content_screen.py --dir <raw>/commfor --out <checks>/screen_commfor.csv
    python scripts/01_download/commfor_small.py replace --screen <checks>/screen_commfor.csv
    python scripts/01_download/commfor_small.py fetch                # 4. fetch the replacements

Why fakes only: its real side is LAION/COCO/FFHQ/... -- COCO is the judge set's real
source and LAION has known safety problems.

1. meta   reads only the small metadata columns of every shard (no images) by HTTP
          range reads -> checks/commfor_small_meta.parquet.
2. select picks rows, deterministically (--seed):
          - label 1 (fake), nsfw_flag False (SD safety checker), and model names
            without adult-content words;
          - "systematic" (community fine-tunes of Stable Diffusion): --n-sys images from
            the --sys-shards shards holding the most distinct generators, round-robin
            over generators (<= --per-model each), so it is many generators, few each;
          - "manual" (hand-picked GAN / pixel-diffusion / latent-diffusion / other
            architectures): the fewest shards that cover every manual generator, then a
            per-architecture quota spread evenly over its generators.
          -> checks/commfor_selection.csv
3. fetch  downloads only the needed shards (each shard is ONE parquet row group, so a
          single image can't be read without the whole shard), pinned to --revision,
          writes the selected images after a full Pillow decode, deletes each shard.
4. replace drops every image the content screen flagged (deletes the file, records it in
          checks/commfor_excluded.csv so it is never picked again) and picks a
          replacement row: same generator if it has an unused row in the already-chosen
          shards, else another generator of the same group. Re-run fetch, then screen
          again.
Safety: plain file download of parquet only; no dataset scripts / remote code.
"""
import argparse
import io
import json
import os
import random
import re
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

REPO = "OwensLab/CommunityForensics-Small"
REVISION = "6c539a534c07917307c381f5af4053c6091b5278"
CHECKS = paths.DATA_ROOT / "checks"
META = CHECKS / "commfor_small_meta.parquet"
SELECTION = CHECKS / "commfor_selection.csv"
EXCLUDED = CHECKS / "commfor_excluded.csv"
META_COLS = ["image_name", "format", "resolution", "model_name", "nsfw_flag", "real_source",
             "subset", "label", "architecture"]
ADULT = (r"(?i)nsfw|unsafe|uncensor|explicit|hentai|porn|nud[ei]|naked|sexy|erotic|lewd|ecchi|r18|18\+|xxx"
         r"|boob|bikini|lingerie|onlyfans|waifu|spic[ey]|gasm|seductive|fetish")
MANUAL_QUOTA = {"GAN": 400, "PixDiff": 250, "LatDiff": 200, "Other": 150}
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
Image.MAX_IMAGE_PIXELS = 64_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)


def hf_env():
    os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "hf_home"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def cmd_meta(args):
    hf_env()
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfFileSystem
    base = f"datasets/{REPO}@{REVISION}/data"
    files = sorted(p for p in HfFileSystem().ls(base, detail=False) if p.endswith(".parquet"))

    def one(p):
        t = pq.ParquetFile(HfFileSystem().open(p, "rb", block_size=1 << 20)).read(columns=META_COLS)
        t = t.append_column("shard", pa.array([p.split("/")[-1]] * t.num_rows))
        return t.append_column("row", pa.array(range(t.num_rows)))

    with ThreadPoolExecutor(8) as ex:
        tabs = list(ex.map(one, files))
    CHECKS.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(tabs), META)
    print(f"{len(files)} shards -> {META}")


def cmd_select(args):
    t = pq.read_table(META)
    res = t.column("resolution")
    d = t.drop(["resolution"]).to_pandas()
    d["width"] = pc.list_element(res, 0).to_numpy(zero_copy_only=False)
    d["height"] = pc.list_element(res, 1).to_numpy(zero_copy_only=False)
    f = d[(d.label == 1) & (~d.nsfw_flag) & (~d.model_name.str.contains(ADULT, regex=True))]
    rng = random.Random(args.seed)

    sysf = f[f.subset == "Systematic"]
    per_shard = sysf.groupby("shard").model_name.nunique().sort_values(ascending=False, kind="stable")
    sys_shards = list(per_shard.index[:args.sys_shards])
    pool = sysf[sysf.shard.isin(sys_shards)]
    by_model = {m: list(g.index) for m, g in pool.groupby("model_name")}
    for m in sorted(by_model):
        rng.shuffle(by_model[m])
    models = sorted(by_model)
    rng.shuffle(models)
    picked = []
    for k in range(args.per_model):
        for m in models:
            if len(picked) >= args.n_sys:
                break
            if k < len(by_model[m]):
                picked.append(by_model[m][k])
    if len(picked) < args.n_sys:
        raise SystemExit(f"only {len(picked)} systematic rows available")
    sel = [f.loc[picked].assign(group="systematic_latdiff")]

    man = f[f.subset == "Manual"]
    need, man_shards = set(man.model_name), []
    while need:
        best = max(sorted(man.shard.unique()),
                   key=lambda s: len(need & set(man[man.shard == s].model_name)))
        man_shards.append(best)
        need -= set(man[man.shard == best].model_name)
    mpool = man[man.shard.isin(man_shards)]
    for arch, quota in MANUAL_QUOTA.items():
        a = mpool[mpool.architecture == arch]
        groups = {m: list(g.index) for m, g in a.groupby("model_name")}
        for m in sorted(groups):
            rng.shuffle(groups[m])
        names, take, k = sorted(groups), [], 0
        while len(take) < quota:
            added = False
            for m in names:
                if len(take) < quota and k < len(groups[m]):
                    take.append(groups[m][k])
                    added = True
            if not added:
                raise SystemExit(f"manual {arch}: only {len(take)} rows")
            k += 1
        sel.append(f.loc[take].assign(group=f"manual_{arch.lower()}"))

    out = pd.concat(sel)
    out.to_csv(SELECTION, index=False)
    print(f"selected {len(out)} rows from {out.shard.nunique()} shards -> {SELECTION}")
    print(out.groupby("group").agg(images=("row", "size"), generators=("model_name", "nunique")).to_string())


def base_names(sel: pd.DataFrame) -> pd.Series:
    return pd.Series([_SAFE.sub("_", f"{m}__{n}").strip("._")[:150]
                      for m, n in zip(sel.model_name, sel.image_name)], index=sel.index)


def out_names(sel: pd.DataFrame) -> pd.Series:
    """<model>__<image_name>; the same image_name can repeat within one generator (two
    "009864.png" from different sampling runs), so clashing names get shard + row
    appended, for every member of the clash."""
    names = base_names(sel)
    clash = pd.DataFrame({"g": sel.group, "n": names}).duplicated(keep=False)
    for i in sel.index[clash.to_numpy()]:
        stem, dot, ext = names[i].rpartition(".")
        names[i] = f"{stem}__{Path(sel.at[i, 'shard']).stem}_r{sel.at[i, 'row']}{dot}{ext}"
    return names


def load_filtered_meta() -> pd.DataFrame:
    t = pq.read_table(META)
    res = t.column("resolution")
    d = t.drop(["resolution"]).to_pandas()
    d["width"] = pc.list_element(res, 0).to_numpy(zero_copy_only=False)
    d["height"] = pc.list_element(res, 1).to_numpy(zero_copy_only=False)
    return d[(d.label == 1) & (~d.nsfw_flag) & (~d.model_name.str.contains(ADULT, regex=True))]


def cmd_replace(args):
    if not args.screen:
        raise SystemExit("--screen <content_screen.py CSV> required")
    sel = pd.read_csv(SELECTION)
    scr = pd.read_csv(args.screen)
    flagged_files = {Path(p) for p in scr.loc[scr.flagged == 1, "path"]}
    # also drop anything from a generator whose NAME now matches the adult-content filter
    # (the filter can be widened between rounds)
    names_now = out_names(sel)
    for i in sel.index[sel.model_name.str.contains(ADULT, regex=True)]:
        f = paths.RAW / "commfor" / sel.at[i, "group"] / names_now[i]
        hits = list(f.parent.glob(Path(names_now[i]).stem + ".*"))
        flagged_files |= set(hits) if hits else {f}
    dest_root = paths.RAW / "commfor"
    # map each flagged file back to its selection row by the name fetch gave it
    names = out_names(sel)
    key = {(g, Path(n).stem): i for i, g, n in zip(sel.index, sel.group, names)}
    by_file = {}
    for f in flagged_files:
        i = key.get((f.parent.name, f.stem))
        if i is None:
            raise SystemExit(f"can't map {f} to a selection row")
        by_file[f] = i
    drop = sel.loc[list(by_file.values())]
    excl = pd.read_csv(EXCLUDED) if EXCLUDED.exists() else pd.DataFrame(columns=["shard", "row"])
    excl = pd.concat([excl, drop[["shard", "row"]].assign(reason="content_screen")]).drop_duplicates(["shard", "row"])
    excl.to_csv(EXCLUDED, index=False)
    used = set(zip(sel.shard, sel.row)) | set(zip(excl.shard, excl.row))
    pool = load_filtered_meta()
    unused = pd.Series([(s_, r_) not in used for s_, r_ in zip(pool.shard, pool.row)], index=pool.index)
    pool = pool[pool.shard.isin(set(sel.shard)) & unused]
    rng = random.Random(args.seed + 1)
    keep = sel.drop(index=drop.index)
    adds, n_same = [], 0
    for _, r in drop.sort_values(["group", "model_name", "row"]).iterrows():
        grp_pool = pool[(pool.subset == ("Systematic" if r.group.startswith("systematic") else "Manual"))]
        if r.group.startswith("manual_"):
            grp_pool = grp_pool[grp_pool.architecture.str.lower() == r.group.split("_", 1)[1]]
        same = grp_pool[grp_pool.model_name == r.model_name]
        src = same if len(same) else grp_pool
        if not len(src):
            raise SystemExit(f"no replacement for {r.group}/{r.model_name}")
        n_same += len(same) > 0
        pick = src.index[rng.randrange(len(src))]
        adds.append(pool.loc[[pick]].assign(group=r.group))
        pool = pool.drop(index=pick)
    new = pd.concat([keep] + adds)
    new.to_csv(SELECTION, index=False)
    for f in by_file:
        if f.exists():
            f.unlink()
    print(f"dropped {len(drop)} flagged images, picked {len(adds)} replacements "
          f"({n_same} from the same generator) -> run 'fetch'")


def cmd_fetch(args):
    hf_env()
    from huggingface_hub import hf_hub_download
    sel = pd.read_csv(SELECTION)
    dl_dir = paths.DATA_ROOT / "downloads" / REPO.replace("/", "__")
    dest_root = paths.RAW / "commfor"
    counts, bad = defaultdict(int), []
    # Output name = <model>__<image_name>; the same image_name can repeat within one
    # generator (e.g. two "009864.png" from different sampling runs), so clashing names
    # get the shard + row appended, for every member of the clash.
    sel["out_name"] = out_names(sel)
    for i in sel.index[sel.out_name != base_names(sel)]:
        old = dest_root / sel.at[i, "group"] / base_names(sel.loc[[i]]).iloc[0]
        if old.exists():          # written under a clashing name by an earlier run
            old.unlink()
    for shard, rows in sel.groupby("shard"):
        todo = []
        for r in rows.itertuples():
            out = dest_root / r.group / r.out_name
            if out.exists():
                counts[r.group] += 1
            else:
                todo.append((r, out))
        if not todo:
            continue
        p = Path(hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f"data/{shard}",
                                 revision=REVISION, local_dir=dl_dir))
        col = pq.read_table(p, columns=["image_data"]).column("image_data")
        for r, out in todo:
            data = col[int(r.row)].as_py()
            try:
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    fmt = im.format
            except Exception as e:
                bad.append(f"{shard}:{r.row}: {e}")
                continue
            ext = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(fmt)
            if ext is None:
                bad.append(f"{shard}:{r.row}: format {fmt}")
                continue
            out = out.with_suffix(ext) if out.suffix.lower() != ext else out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            counts[r.group] += 1
        del col
        p.unlink()
        print(f"{shard}: done ({sum(counts.values())}/{len(sel)} so far), shard deleted", flush=True)

    (dest_root / "_download.json").write_text(json.dumps({
        "source": "commfor", "repo": REPO, "revision": REVISION, "licence": "CC-BY-NC-SA-4.0",
        "url": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
        "selection_csv": str(SELECTION), "per_group": counts, "bad": bad,
        "filters": {"label": 1, "nsfw_flag": False, "model_name_excludes": ADULT},
        "downloaded_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv)}, indent=2))
    print(f"commfor: {dict(counts)}  bad: {len(bad)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["meta", "select", "fetch", "replace"])
    ap.add_argument("--screen", type=Path, default=None, help="content_screen.py CSV (for replace)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sys", type=int, default=2000)
    ap.add_argument("--sys-shards", type=int, default=10)
    ap.add_argument("--per-model", type=int, default=3)
    args = ap.parse_args()
    {"meta": cmd_meta, "select": cmd_select, "fetch": cmd_fetch, "replace": cmd_replace}[args.step](args)


if __name__ == "__main__":
    main()
