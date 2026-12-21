"""
Trains model E: frozen CLIP + learned grain CNN (src/cnn_branch.py), jointly, with DCPT.

Each step, for every image in the batch: its clean cached file and ONE random damaged
file (of 15), cut at the SAME random --crop x --crop position. Both go through
CLIP (saved embeddings) + CNN (live pixels) -> main score and CNN-only score. Loss:
    DCPT(main) + --aux-weight * DCPT(CNN-only)
    DCPT(x) = BCE(clean) + BCE(damaged) + w * symmetric_KL(clean, damaged)
w ramps 0 -> --consistency-max-weight over the first 25% of steps (as train.py).
Learns: CNN + head + aux head. CLIP is frozen (only its saved numbers are read).

After each epoch val is scored on the FULL 512 files, all 16 variants. Kept: the epoch
with the best MAIN val all-16 AUC (same rule as train.py); threshold chosen on val.

Usage:
    python scripts/05_train/train_fused.py --version v2.0 --run-name v2.0_cnn
    smoke test:  ... --run-name smoke_cnn --limit-train 500 --limit-val 200 --epochs 1
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed for deterministic cuBLAS

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import features as feat  # noqa: E402
import paths  # noqa: E402
from cnn_branch import FusedClassifier, PairDataset, score_grid_fused  # noqa: E402
from metrics import choose_threshold, safe_auc  # noqa: E402
from runs import save_run  # noqa: E402
from transforms import VARIANT_NAMES, WORKING_RES  # noqa: E402


def symmetric_kl(la: torch.Tensor, lb: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    pa, pb = torch.sigmoid(la).clamp(eps, 1 - eps), torch.sigmoid(lb).clamp(eps, 1 - eps)
    kab = pa * torch.log(pa / pb) + (1 - pa) * torch.log((1 - pa) / (1 - pb))
    kba = pb * torch.log(pb / pa) + (1 - pb) * torch.log((1 - pb) / (1 - pa))
    return ((kab + kba) / 2).mean()


def dcpt(lc, la, y, w):
    return (F.binary_cross_entropy_with_logits(lc, y) + F.binary_cross_entropy_with_logits(la, y)
            + w * symmetric_kl(lc, la))


class EpochSampler(torch.utils.data.Sampler):
    """Yields (i, alt, top, left) per image; a fresh, seeded draw every epoch. Lives in the
    main process, so the draw doesn't depend on worker scheduling."""

    def __init__(self, n: int, n_var: int, crop: int, seed: int):
        self.n, self.n_var, self.crop, self.seed, self.epoch = n, n_var, crop, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        perm = torch.randperm(self.n, generator=g).tolist()
        alt = torch.randint(1, self.n_var, (self.n,), generator=g).tolist()
        hi = WORKING_RES - self.crop + 1
        tl = torch.randint(0, hi, (self.n, 2), generator=g).tolist()
        return iter([(i, alt[i], tl[i][0], tl[i][1]) for i in perm])


def subset(n: int, k: int | None, labels: np.ndarray, seed: int) -> np.ndarray:
    if not k or k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    half = k // 2
    pick = [rng.choice(np.nonzero(labels == c)[0], half if c else k - half, replace=False) for c in (0, 1)]
    return np.sort(np.concatenate(pick))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--backbone", default="l14")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="images per step (x2 files: clean + damaged). 64 overflows the 4060's 8 GB at fp32")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--p-drop-cnn", type=float, default=0.25)
    ap.add_argument("--p-drop-clip", type=float, default=0.10)
    ap.add_argument("--p-drop", type=float, default=0.10)
    ap.add_argument("--consistency-max-weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-batch", type=int, default=16)
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                    help="bf16 = mixed precision (weights stay fp32), ~1.7x faster")
    ap.add_argument("--limit-train", type=int, default=None, help="smoke test: use only this many train images")
    ap.add_argument("--limit-val", type=int, default=None, help="smoke test: use only this many val images")
    ap.add_argument("--select", choices=["best", "last"], default="best")
    ap.add_argument("--threshold-rule", choices=["balanced", "fpr", "fixed"], default="balanced")
    ap.add_argument("--max-real-fpr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available -- refusing to train the CNN on CPU")
    device = "cuda"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    manifest = feat.load_manifest(args.version)
    train = feat.load_split(args.version, "train", [], args.backbone, manifest)
    val = feat.load_split(args.version, "val", [], args.backbone, manifest)
    tr_idx = subset(len(train.img_ids), args.limit_train, train.labels, args.seed)
    va_idx = subset(len(val.img_ids), args.limit_val, val.labels, args.seed + 1)
    tr_ids, tr_emb, tr_lab = train.img_ids[tr_idx], torch.from_numpy(train.emb[tr_idx]), train.labels[tr_idx]
    va_ids, va_emb, va_lab = val.img_ids[va_idx], val.emb[va_idx], val.labels[va_idx]
    n, n_var = len(tr_ids), len(VARIANT_NAMES)
    print(f"train {n} imgs ({tr_lab.mean():.1%} fake) | val {len(va_ids)} imgs | crop {args.crop} | "
          f"workers {args.workers} | aux weight {args.aux_weight}")

    img_root = paths.images_dir(args.version)
    cfg_model = {"clip_dim": int(tr_emb.shape[-1]), "hidden_dim": args.hidden_dim, "widths": [32, 64, 128, 128],
                 "p_drop_cnn": args.p_drop_cnn, "p_drop_clip": args.p_drop_clip, "p_drop": args.p_drop}
    model = FusedClassifier(**cfg_model).to(device)
    n_cnn = sum(p.numel() for p in model.cnn.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"learned values: CNN {n_cnn:,} | total {n_all:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    sampler = EpochSampler(n, n_var, args.crop, args.seed)
    dl = torch.utils.data.DataLoader(PairDataset(img_root / "train", tr_ids, VARIANT_NAMES, args.crop),
                                     batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                                     pin_memory=True, persistent_workers=False,   # exit before val starts its own (Windows commit limit)
                                     prefetch_factor=4 if args.workers else None, drop_last=False)
    mask_gen = torch.Generator().manual_seed(args.seed + 7)
    tr_lab_t = torch.from_numpy(tr_lab).float()
    steps_per_epoch = len(dl)
    total = steps_per_epoch * args.epochs
    ramp = max(int(total * 0.25), 1)

    history, best = [], (-1.0, None, None, None)
    step = 0
    for epoch in range(1, args.epochs + 1):
        sampler.epoch = epoch
        model.train()
        t0 = time.time()
        tot, n_seen, ok_main, ok_aux = 0.0, 0, 0, 0
        for i, alt, pc, pa in tqdm(dl, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            y = tr_lab_t[i].to(device)
            ec = tr_emb[i, 0].to(device, non_blocking=True)
            ea = tr_emb[i, alt].to(device, non_blocking=True)
            masks = model.branch_masks(len(i), device, mask_gen)
            # clean + damaged in ONE forward so BatchNorm sees both
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                lm, lx = model(torch.cat([ec, ea]), torch.cat([pc, pa]).to(device, non_blocking=True),
                               (torch.cat([masks[0], masks[0]]), torch.cat([masks[1], masks[1]])))
            lm, lx = lm.float(), lx.float()
            b = len(i)
            w = min(step / ramp, 1.0) * args.consistency_max_weight
            loss = dcpt(lm[:b], lm[b:], y, w) + args.aux_weight * dcpt(lx[:b], lx[b:], y, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * b
            n_seen += b
            ok_main += int(((lm[:b] > 0).float() == y).sum())
            ok_aux += int(((lx[:b] > 0).float() == y).sum())
            step += 1
        t_train = time.time() - t0

        t1 = time.time()
        pm, px = score_grid_fused(model, va_emb, img_root / "val", va_ids, VARIANT_NAMES, device,
                                  args.val_batch, args.workers, desc="val", precision=args.precision)
        t_val = time.time() - t1
        rep = np.repeat(va_lab, n_var)
        rec = {"epoch": epoch, "loss": tot / n_seen,
               "train_clean_acc_main": ok_main / n_seen, "train_clean_acc_cnn_only": ok_aux / n_seen,
               "val_clean_acc@0.5": float(((pm[:, 0] >= 0.5) == va_lab).mean()),
               "val_clean_auc": safe_auc(va_lab, pm[:, 0]), "val_all16_auc": safe_auc(rep, pm.reshape(-1)),
               "val_cnn_only_clean_acc@0.5": float(((px[:, 0] >= 0.5) == va_lab).mean()),
               "val_cnn_only_clean_auc": safe_auc(va_lab, px[:, 0]),
               "val_cnn_only_all16_auc": safe_auc(rep, px.reshape(-1)),
               "train_seconds": t_train, "val_seconds": t_val}
        history.append(rec)
        print(f"epoch {epoch}: loss {rec['loss']:.4f} | MAIN train acc {rec['train_clean_acc_main']:.4f} "
              f"val clean acc {rec['val_clean_acc@0.5']:.4f} auc {rec['val_clean_auc']:.4f} all-16 auc "
              f"{rec['val_all16_auc']:.4f} | CNN-only train acc {rec['train_clean_acc_cnn_only']:.4f} "
              f"val acc {rec['val_cnn_only_clean_acc@0.5']:.4f} auc {rec['val_cnn_only_clean_auc']:.4f} "
              f"all-16 auc {rec['val_cnn_only_all16_auc']:.4f} | {t_train:.0f}s train + {t_val:.0f}s val | "
              f"peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        if args.select == "last" or best[2] is None or rec["val_all16_auc"] > best[0]:
            best = (rec["val_all16_auc"], epoch,
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, pm)

    model.load_state_dict(best[2])
    thr = choose_threshold(np.repeat(va_lab, n_var), best[3].reshape(-1), args.threshold_rule, args.max_real_fpr)
    print(f"\nkept epoch {best[1]} (--select {args.select}); threshold {thr:.4f} "
          f"chosen on val by rule '{args.threshold_rule}'")

    enc_q = json.loads((img_root / "_cache_info.json").read_text())["encoder_jpeg_quality"]
    record = {
        "run_name": args.run_name,
        "model_type": "fused_cnn",
        "fused": cfg_model,
        "manifest_version": args.version,
        "manifest_sha256": feat.manifest_sha256(args.version),
        "backbone": args.backbone,
        "clip_dim": cfg_model["clip_dim"],
        "encoder_jpeg_quality": enc_q,
        "signal_groups": [], "signal_columns": [], "signal_mean": [], "signal_std": [],
        "threshold": thr,
        "threshold_rule": args.threshold_rule,
        "max_real_fpr": args.max_real_fpr if args.threshold_rule == "fpr" else None,
        "selected_epoch": best[1],
        "n_train_images": int(n),
        "n_val_images": int(len(va_ids)),
        "smoke_test": bool(args.limit_train or args.limit_val),
        "hparams": {k: getattr(args, k) for k in ("epochs", "batch_size", "lr", "weight_decay", "hidden_dim",
                                                 "crop", "aux_weight", "consistency_max_weight", "select", "precision",
                                                 "seed", "limit_train", "limit_val")},
        "device": device,
        "history": history,
    }
    d = save_run(args.run_name, model, record, overwrite=args.overwrite)
    print(f"saved {d}/model.pt + run.json")


if __name__ == "__main__":
    main()
