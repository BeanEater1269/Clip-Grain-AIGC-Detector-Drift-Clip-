"""
Evaluation metrics. Convention: label 1 = fake (positive), label 0 = real.

Reporting rules this module exists to enforce (see README "How we measure accuracy"):
  - Always per class: real FPR (real called fake) and fake FNR (fake missed), never
    accuracy alone -- accuracy hid v1's real-photo problem.
  - Every rate comes with a 95% Wilson interval; AUC with a bootstrap interval.
  - The threshold is chosen on VAL (choose_threshold) and stored in run.json; test and
    external sets are scored at that threshold, plus fixed reference thresholds.
  - Any real:fake prevalence (e.g. 9:1) is projected from FPR/TPR, not by collecting a
    skewed test set.
"""
import csv
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

REFERENCE_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
PREVALENCES = {"1:1": 0.5, "9:1 real:fake": 0.1, "99:1 real:fake": 0.01}


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def safe_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    return float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else float("nan")


def bootstrap_auc_ci(labels, probs, n_boot: int = 1000, seed: int = 0) -> tuple:
    if len(np.unique(labels)) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    aucs = []
    for _ in range(n_boot):  # stratified resample keeps both classes present
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(labels[idx], probs[idx]))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))


def at_threshold(labels: np.ndarray, probs: np.ndarray, t: float) -> dict:
    pred = probs >= t
    real, fake = labels == 0, labels == 1
    fp, tn = int((pred & real).sum()), int((~pred & real).sum())
    fn, tp = int((~pred & fake).sum()), int((pred & fake).sum())
    n_real, n_fake = fp + tn, fn + tp
    out = {
        "threshold": t,
        "accuracy": (tp + tn) / max(n_real + n_fake, 1),
        "real_fpr": fp / n_real if n_real else float("nan"),
        "real_fpr_ci": wilson(fp, n_real),
        "fake_fnr": fn / n_fake if n_fake else float("nan"),
        "fake_fnr_ci": wilson(fn, n_fake),
    }
    if n_real and n_fake:
        out["balanced_accuracy"] = 1 - (out["real_fpr"] + out["fake_fnr"]) / 2
        tpr, fpr = 1 - out["fake_fnr"], out["real_fpr"]
        out["at_prevalence"] = {}
        for name, pi in PREVALENCES.items():  # pi = fraction of images that are fake
            prec = tpr * pi / (tpr * pi + fpr * (1 - pi)) if (tpr * pi + fpr * (1 - pi)) else float("nan")
            acc = tpr * pi + (1 - fpr) * (1 - pi)
            out["at_prevalence"][name] = {"precision_fake": prec, "accuracy": acc}
    return out


def summarize(labels: np.ndarray, probs: np.ndarray, threshold: float, with_ci: bool = True) -> dict:
    labels, probs = np.asarray(labels).astype(int), np.asarray(probs, dtype=np.float64)
    out = {"n": int(len(labels)), "n_real": int((labels == 0).sum()), "n_fake": int((labels == 1).sum()),
           "auc": safe_auc(labels, probs)}
    if with_ci:
        out["auc_ci"] = bootstrap_auc_ci(labels, probs)
    out["at_run_threshold"] = at_threshold(labels, probs, threshold)
    out["at_reference_thresholds"] = {str(t): at_threshold(labels, probs, t) for t in REFERENCE_THRESHOLDS}
    return out


def choose_threshold(labels: np.ndarray, probs: np.ndarray, rule: str = "balanced",
                     max_real_fpr: float = 0.05) -> float:
    """Pick the decision threshold on VAL.
    balanced : maximise balanced accuracy (TPR - FPR, Youden's J).
    fpr      : lowest threshold whose real FPR <= max_real_fpr (protects real photos).
    fixed    : 0.5."""
    if rule == "fixed" or len(np.unique(labels)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(labels, probs)
    thr = np.clip(thr, 0.0, 1.0)
    if rule == "balanced":
        return float(thr[int(np.argmax(tpr - fpr))])
    if rule == "fpr":
        ok = np.where(fpr <= max_real_fpr)[0]
        return float(thr[ok[-1]]) if len(ok) else 1.0
    raise ValueError(f"unknown threshold rule {rule}")


def fmt_row(name: str, s: dict) -> str:
    a = s["at_run_threshold"]
    lo, hi = a["real_fpr_ci"]
    flo, fhi = a["fake_fnr_ci"]
    return (f"{name:<22} n={s['n']:>6}  auc={s['auc']:.4f}  acc={a['accuracy']:.4f}  "
            f"realFPR={a['real_fpr']:.3f} [{lo:.3f},{hi:.3f}]  "
            f"fakeFNR={a['fake_fnr']:.3f} [{flo:.3f},{fhi:.3f}]")


def slice_table(title: str, labels, probs, keys, threshold: float) -> dict:
    """One summary per distinct key (source / generator / variant). Fake-only or
    real-only slices still report the rate that is defined for them."""
    print(f"\n{title}")
    out = {}
    for k in sorted(set(keys)):
        m = keys == k
        out[k] = summarize(labels[m], probs[m], threshold, with_ci=False)
        print("  " + fmt_row(str(k), out[k]))
    return out


def write_errors_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["img_id", "variant", "source", "generator_family", "label", "prob", "path"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
