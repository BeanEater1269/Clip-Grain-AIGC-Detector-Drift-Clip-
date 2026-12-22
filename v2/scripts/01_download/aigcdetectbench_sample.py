"""
Outside test set: a sample of AIGCDetectBenchmark (github.com/Ekko-zn/AIGCDetectBenchmark),
range-fetched from the official 36.4 GB test_set.zip on ModelScope WITHOUT downloading it:
reads the zip's index, then pulls only the sampled members (HTTP Range), checks each CRC32.

    python scripts/01_download/aigcdetectbench_sample.py
        -> <data root>/external_test/aigcdetectbench_s500/{real,fake}/<subset>/[<category>__]<name>

The sample (500 real + 500 fake per subset, 17 subsets, numpy seed 0, split evenly over a
subset's categories) is fixed in external_test/aigcdetectbench_s500/sample_500.csv (in git);
--resample rebuilds it from the zip index. Resumable: existing files are skipped.
Then: eval_external.py --set aigcdetectbench_s500, bench_by_subset.py for the per-subset table.
"""
import argparse
import csv
import io
import struct
import sys
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import paths  # noqa: E402

SET = "aigcdetectbench_s500"
SAMPLE_CSV = Path(__file__).resolve().parents[2] / "external_test" / SET / "sample_500.csv"


API = ("https://modelscope.cn/api/v1/datasets/aemilia/AIGCDetectionBenchmark/repo"
       "?Revision=master&FilePath=AIGCDetectionBenchMark/test_set.zip")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range, with a small block cache."""
    BLOCK = 1 << 20

    def __init__(self, url):
        self.s = requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        assert r.status_code == 206, r.status_code
        self.url = r.url
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0
        self.cache = {}
        self.span = (0, b"")

    def prefetch(self, a, b):
        b = min(b, self.size - 1)
        for _ in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    self.span = (a, r.content)
                    return
            except requests.RequestException:
                pass
        raise OSError(f"range {a}-{b} failed")

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            a = i * self.BLOCK
            b = min(a + self.BLOCK, self.size) - 1
            for _ in range(5):
                try:
                    r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                    if r.status_code == 206 and len(r.content) == b - a + 1:
                        break
                except requests.RequestException:
                    pass
            else:
                raise OSError(f"range {a}-{b} failed")
            self.cache[i] = r.content
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        a, buf = self.span
        if a <= self.pos and self.pos + n <= a + len(buf):
            o = self.pos - a
            self.pos += n
            return buf[o:o + n]
        out = bytearray()
        while n:
            i, o = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)



def fetch(sample_csv, out_dir, workers=16):
    out = Path(out_dir).resolve()
    hf = HttpFile(API); zf = zipfile.ZipFile(hf); url = hf.url
    with open(sample_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tl = threading.local()
    def sess():
        if not hasattr(tl, "s"): tl.s = requests.Session()
        return tl.s
    def job(r):
        p = PurePosixPath(r["dest"])
        if p.is_absolute() or ".." in p.parts or p.suffix.lower() not in IMG_EXT:
            raise SystemExit(f"unsafe dest {r['dest']}")
        target = (out / r["dest"]).resolve()
        if out not in target.parents: raise SystemExit(f"unsafe resolved path {target!r} for {r['dest']!r}")
        if target.exists(): return 0
        zi = zf.getinfo(r["name"])
        a = zi.header_offset; b = a + 30 + len(zi.orig_filename.encode()) + 1024 + zi.compress_size
        for _ in range(6):
            try:
                resp = sess().get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if resp.status_code == 206: break
            except requests.RequestException: pass
        else: raise OSError(f"fetch failed {r['name']}")
        buf = resp.content
        assert buf[:4] == b"PK\x03\x04"
        nlen, xlen = struct.unpack("<HH", buf[26:30]); off = 30 + nlen + xlen
        comp = buf[off:off + zi.compress_size]; assert len(comp) == zi.compress_size
        if zi.compress_type == zipfile.ZIP_STORED: data = comp
        elif zi.compress_type == zipfile.ZIP_DEFLATED: data = zlib.decompress(comp, -15)
        else: raise ValueError(zi.compress_type)
        assert zlib.crc32(data) == zi.CRC and len(data) == zi.file_size, r["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part"); tmp.write_bytes(data); tmp.replace(target)
        return len(data)
    done = 0; nbytes = 0
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(job, r) for r in rows]):
            nbytes += fut.result(); done += 1
            if done % 500 == 0: print(f"{done}/{len(rows)}  {nbytes/1e9:.2f} GB", flush=True)
    print(f"done {done}/{len(rows)}, {nbytes/1e9:.2f} GB new")


def resample(n=500, seed=0):
    zf = zipfile.ZipFile(HttpFile(API))
    d = pd.DataFrame([zi.filename for zi in zf.infolist() if not zi.is_dir()], columns=["name"])
    p = d.name.str.split("/")
    d["subset"] = p.str[1]
    d["cat"] = p.apply(lambda x: x[2] if len(x) == 5 else "")
    d["cls"] = p.apply(lambda x: x[-2])
    d["base"] = p.str[-1]
    rng = np.random.default_rng(seed)
    rows = []
    for (_, _), g in d.groupby(["subset", "cls"]):
        cats = sorted(g.cat.unique())
        per, extra = divmod(n, len(cats))
        take = []
        for i, ct in enumerate(cats):
            gg = g[g.cat == ct]
            take.append(gg.sample(min(len(gg), per + (1 if i < extra else 0)),
                                  random_state=int(rng.integers(1e9))))
        t = pd.concat(take)
        if len(t) < n:
            rest = g.drop(t.index)
            t = pd.concat([t, rest.sample(min(n - len(t), len(rest)), random_state=1)])
        rows.append(t)
    s = pd.concat(rows)
    lab = {"0_real": "real", "1_fake": "fake"}
    s["dest"] = [f"{lab[c]}/{sub}/{(ct + '__') if ct else ''}{b}"
                 for c, sub, ct, b in zip(s.cls, s.subset, s.cat, s.base)]
    assert s.dest.is_unique
    s[["name", "dest", "subset", "cat", "cls"]].to_csv(SAMPLE_CSV, index=False)
    print(f"wrote {SAMPLE_CSV} ({len(s)} images)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resample", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.resample or not SAMPLE_CSV.exists():
        resample()
    fetch(SAMPLE_CSV, paths.EXTERNAL_TEST / SET, a.workers)
