"""
Scores raw images with a trained run. Used by scripts/infer.py and
scripts/06_eval/eval_external.py -- one code path, so they can't disagree.

Per image: inference_clean() (crop square, resize 512) -> the run's final JPEG pass
(to_encoder_input at run.json "encoder_jpeg_quality", exactly what build_cache.py wrote
for training; v1 runs have none) -> CLIP embedding -> every
signal group the run was trained with (pixel groups from pixels, drift from a second
CLIP pass on the nudged image) -> z-score with the run's stored train stats -> logit.
Fused runs (model E, src/cnn_branch.py): CLIP embedding + the grain CNN on the same
JPEG-passed pixels; the CNN-only score of each batch is kept in .last_cnn_only.
"""
import numpy as np
import torch

from clip_backbone import Clip, device_default, nudge_image
from features import normalize
from preprocess import inference_clean
from runs import load_run
from signals import SIGNAL_GROUPS, compute_pixel_group, drift_from_embeddings
from transforms import to_encoder_input


class Predictor:
    def __init__(self, run: str, device: str | None = None, clip: Clip | None = None):
        self.device = device or device_default()
        self.model, self.cfg, self.run_dir = load_run(run, self.device)
        self.clip = clip or Clip(self.cfg["backbone"], self.device, batch_size=32)
        self.groups = self.cfg["signal_groups"]
        self.threshold = float(self.cfg["threshold"])
        self.jpeg_q = self.cfg.get("encoder_jpeg_quality")   # None for imported v1 runs
        self.is_fused = self.cfg.get("model_type") == "fused_cnn"
        self.last_cnn_only = None   # fused runs: CNN-only P(fake) of the last batch (diagnostic)

    def features(self, std_images: list) -> tuple:
        """std_images must already be standardized 512x512 RGB."""
        if self.jpeg_q is not None:
            std_images = [to_encoder_input(im, self.jpeg_q) for im in std_images]
        emb = self.clip.embed(std_images)
        blocks = []
        for g in self.groups:
            kind = SIGNAL_GROUPS[g].kind
            if kind == "pixel":
                blocks.append(compute_pixel_group(g, std_images))
            elif g == "drift":
                nudged = self.clip.embed([nudge_image(im) for im in std_images])
                blocks.append(drift_from_embeddings(emb, nudged))
            else:
                raise SystemExit(f"no inference implementation for clip-kind group '{g}'")
        raw = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(std_images), 0))
        return emb, raw

    @torch.no_grad()
    def predict_standardized(self, std_images: list) -> tuple:
        if self.is_fused:
            return self._predict_fused(std_images)
        emb, raw = self.features(std_images)
        sig = normalize(raw, self.cfg["signal_mean"], self.cfg["signal_std"])
        logits = self.model(torch.tensor(emb, device=self.device),
                            torch.tensor(sig, device=self.device) if sig.shape[1] else None)
        return torch.sigmoid(logits).cpu().numpy(), raw

    def _predict_fused(self, std_images: list, sub_batch: int = 16) -> tuple:
        """Model E: CLIP embedding + the grain CNN on the SAME pixels (after the JPEG pass,
        i.e. exactly the decoded cached files it was trained on)."""
        from cnn_branch import pil_to_u8
        if self.jpeg_q is not None:
            std_images = [to_encoder_input(im, self.jpeg_q) for im in std_images]
        emb = torch.tensor(self.clip.embed(std_images), device=self.device)
        main, aux = [], []
        for i in range(0, len(std_images), sub_batch):
            px = torch.stack([pil_to_u8(im) for im in std_images[i:i + sub_batch]]).to(self.device)
            lm, la = self.model(emb[i:i + sub_batch], px)
            main.append(torch.sigmoid(lm).cpu())
            aux.append(torch.sigmoid(la).cpu())
        self.last_cnn_only = torch.cat(aux).numpy()
        return torch.cat(main).numpy(), np.zeros((len(std_images), 0))

    def predict(self, images: list) -> tuple:
        """images: PIL images of any size/mode. Returns (P(fake) array, raw signals)."""
        return self.predict_standardized([inference_clean(im) for im in images])
