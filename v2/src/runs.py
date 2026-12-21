"""
A "run" = one trained model, self-contained in runs/<name>/:
  model.pt   -- ConcatClassifier state_dict
  run.json   -- everything needed to use or reproduce it: manifest version + sha256,
                backbone, signal groups/columns, the TRAIN normalization mean/std,
                the decision threshold chosen on val, hyperparameters, history.
  eval/      -- outputs of evaluate.py / eval_external.py

Because the normalization stats live in run.json, infer.py needs only the run folder
(v1's inference needed the full train stats .npz files to recompute them).
"""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

import paths
from models import ConcatClassifier


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=paths.V2_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_dir(name: str) -> Path:
    return paths.RUNS / name


def save_run(name: str, model: torch.nn.Module, record: dict, overwrite: bool = False) -> Path:
    d = run_dir(name)
    if (d / "run.json").exists() and not overwrite:
        raise SystemExit(f"{d} already exists -- pick a new --run-name or pass --overwrite")
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "model.pt")
    record = {**record, "created_utc": now_utc(), "git_commit": git_commit()}
    (d / "run.json").write_text(json.dumps(record, indent=2))
    return d


def load_run(run: str | Path, device: str = "cpu") -> tuple:
    d = Path(run)
    if not d.exists():
        d = run_dir(str(run))
    cfg = json.loads((d / "run.json").read_text())
    if cfg.get("model_type") == "fused_cnn":          # model E: CLIP + learned grain CNN
        from cnn_branch import FusedClassifier
        model = FusedClassifier(**cfg["fused"])
    else:
        model = ConcatClassifier(clip_dim=cfg["clip_dim"], signal_dim=len(cfg["signal_columns"]))
    model.load_state_dict(torch.load(d / "model.pt", map_location=device))
    return model.to(device).eval(), cfg, d
