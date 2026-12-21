"""
Trains the classifier head with DCPT (Degradation-Consistent Paired Training).

Each step, for every image in the batch: take its clean embedding+signals and ONE
random altered variant (of the 15) of the same image, score both, and minimise
    BCE(clean, label) + BCE(altered, label) + w * symmetric_KL(clean, altered)
where w ramps from 0 to --consistency-max-weight over the first 25% of steps.

One script for every model (v1 had a copy per model):
    --signals pixel,drift   the v1 "final model" (CLIP + 4 pixel signals + drift)
    --signals none          plain-CLIP baseline (same DCPT, no signals)
    --signals pixel         ablation without drift

After training: the epoch with the best val AUC (mean over all 16 variants) is kept
(--select last to keep the final epoch), and the decision threshold is chosen on val
(--threshold-rule) and stored in run.json with the train normalization stats.

Usage:
    python scripts/05_train/train.py --version v2.0 --signals pixel,drift --run-name v2.0_concat_drift
    python scripts/05_train/train.py --version v2.0 --signals none --run-name v2.0_base --epochs 10
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import features as feat  # noqa: E402
import paths  # noqa: E402
from clip_backbone import BACKBONES, device_default  # noqa: E402
from metrics import choose_threshold, safe_auc  # noqa: E402
from models import ConcatClassifier, score_grid  # noqa: E402
from runs import save_run  # noqa: E402


def symmetric_kl(la: torch.Tensor, lb: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    pa, pb = torch.sigmoid(la).clamp(eps, 1 - eps), torch.sigmoid(lb).clamp(eps, 1 - eps)
    kab = pa * torch.log(pa / pb) + (1 - pa) * torch.log((1 - pa) / (1 - pb))
    kba = pb * torch.log(pb / pa) + (1 - pb) * torch.log((1 - pb) / (1 - pa))
    return ((kab + kba) / 2).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="manifest version the features were built from")
    ap.add_argument("--signals", default="pixel,drift", help="comma list of signal groups, or 'none'")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--backbone", choices=sorted(BACKBONES), default="l14")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--consistency-max-weight", type=float, default=1.0)
    ap.add_argument("--select", choices=["best", "last"], default="best")
    ap.add_argument("--threshold-rule", choices=["balanced", "fpr", "fixed"], default="balanced")
    ap.add_argument("--max-real-fpr", type=float, default=0.05, help="for --threshold-rule fpr")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_default()
    groups = [] if args.signals in ("", "none") else args.signals.split(",")

    manifest = feat.load_manifest(args.version)
    train = feat.load_split(args.version, "train", groups, args.backbone, manifest)
    val = feat.load_split(args.version, "val", groups, args.backbone, manifest)
    mean, std = feat.train_norm_stats(train)
    print(f"device {device} | signals {train.signal_columns or 'none'} | "
          f"train {len(train.img_ids)} imgs ({train.labels.mean():.1%} fake) | "
          f"val {len(val.img_ids)} imgs ({val.labels.mean():.1%} fake)")

    tr_emb, va_emb = torch.from_numpy(train.emb), torch.from_numpy(val.emb)
    tr_sig = torch.from_numpy(feat.normalize(train.signals_raw, mean, std))
    va_sig = torch.from_numpy(feat.normalize(val.signals_raw, mean, std))
    tr_lab = torch.from_numpy(train.labels).float()
    n, n_var = tr_emb.shape[:2]

    model = ConcatClassifier(tr_emb.shape[-1], len(train.signal_columns), args.hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs
    ramp = max(int(total * 0.25), 1)
    has_sig = tr_sig.shape[-1] > 0

    history, best = [], (-1.0, None, None)
    step = 0
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        tot = 0.0
        for i in tqdm(range(0, n, args.batch_size), desc=f"epoch {epoch}/{args.epochs}", leave=False):
            idx = perm[i:i + args.batch_size]
            alt = torch.randint(1, n_var, (len(idx),))
            ce, ae = tr_emb[idx, 0].to(device), tr_emb[idx, alt].to(device)
            cs = tr_sig[idx, 0].to(device) if has_sig else None
            as_ = tr_sig[idx, alt].to(device) if has_sig else None
            y = tr_lab[idx].to(device)
            lc, la = model(ce, cs), model(ae, as_)
            w = min(step / ramp, 1.0) * args.consistency_max_weight
            loss = (F.binary_cross_entropy_with_logits(lc, y) + F.binary_cross_entropy_with_logits(la, y)
                    + w * symmetric_kl(lc, la))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            step += 1

        p = score_grid(model, va_emb, va_sig, device)
        lab = val.labels
        clean_auc = safe_auc(lab, p[:, 0])
        all_auc = safe_auc(np.repeat(lab, n_var), p.reshape(-1))
        clean_acc = float(((p[:, 0] >= 0.5) == lab).mean())
        rec = {"epoch": epoch, "loss": tot / steps_per_epoch, "val_clean_acc@0.5": clean_acc,
               "val_clean_auc": clean_auc, "val_all16_auc": all_auc}
        history.append(rec)
        print(f"epoch {epoch}: loss {rec['loss']:.4f} | val clean acc {clean_acc:.4f} "
              f"auc {clean_auc:.4f} | val all-16 auc {all_auc:.4f}")
        if args.select == "last" or best[2] is None or all_auc > best[0]:
            best = (all_auc, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    p = score_grid(model, va_emb, va_sig, device)
    thr = choose_threshold(np.repeat(val.labels, n_var), p.reshape(-1), args.threshold_rule, args.max_real_fpr)
    print(f"\nkept epoch {best[1]} (--select {args.select}); threshold {thr:.4f} "
          f"chosen on val by rule '{args.threshold_rule}'")

    info_path = paths.images_dir(args.version) / "_cache_info.json"
    if not info_path.exists():
        raise SystemExit(f"{info_path} missing -- rebuild the cache with build_cache.py")
    enc_q = json.loads(info_path.read_text())["encoder_jpeg_quality"]

    record = {
        "run_name": args.run_name,
        "manifest_version": args.version,
        "manifest_sha256": feat.manifest_sha256(args.version),
        "backbone": args.backbone,
        "clip_dim": int(tr_emb.shape[-1]),
        "encoder_jpeg_quality": enc_q,   # Predictor applies the same JPEG pass at inference
        "signal_groups": groups,
        "signal_columns": train.signal_columns,
        "signal_mean": mean,
        "signal_std": std,
        "threshold": thr,
        "threshold_rule": args.threshold_rule,
        "max_real_fpr": args.max_real_fpr if args.threshold_rule == "fpr" else None,
        "selected_epoch": best[1],
        "n_train_images": int(n),
        "n_val_images": int(len(val.img_ids)),
        "hparams": {k: getattr(args, k) for k in ("epochs", "batch_size", "lr", "hidden_dim",
                                                 "consistency_max_weight", "select", "seed")},
        "device": device,
        "history": history,
    }
    d = save_run(args.run_name, model, record, overwrite=args.overwrite)
    print(f"saved {d}/model.pt + run.json\nnext: python scripts/06_eval/evaluate.py --run {args.run_name}")


if __name__ == "__main__":
    main()
