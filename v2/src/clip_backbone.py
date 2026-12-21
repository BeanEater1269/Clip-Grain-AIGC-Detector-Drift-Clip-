"""
Frozen CLIP backbone: loading, embedding, and the drift probe's nudge.

One implementation shared by extract_embeddings.py, compute_drift.py, infer.py and
eval_external.py. In v1, extract_embeddings.py lacked the transformers>=5 guard that
clip_drift.py and webdemo/inference.py had, so the three could disagree.
"""
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

BACKBONES = {
    "l14": ("openai/clip-vit-large-patch14", 768),
}
DEFAULT_BACKBONE = "l14"

# Drift probe: half the smallest robustness-noise setting (0.02). A fixed, seeded
# pattern -- v1 drew fresh random noise every call, so the same image could get a
# slightly different drift value (and prediction) on every run.
NUDGE_SIGMA_FRAC = 0.01
NUDGE_SEED = 1234


def device_default() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Clip:
    def __init__(self, backbone: str = DEFAULT_BACKBONE, device: str | None = None, batch_size: int = 64):
        name, self.dim = BACKBONES[backbone]
        self.backbone = backbone
        self.device = device or device_default()
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def embed(self, images: list) -> np.ndarray:
        out_chunks = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i:i + self.batch_size], return_tensors="pt").to(self.device)
            out = self.model.get_image_features(**inputs)
            if not isinstance(out, torch.Tensor):  # transformers>=5 wraps the tensor
                out = out.pooler_output
            out_chunks.append(out.float().cpu().numpy())
        return np.concatenate(out_chunks, axis=0) if out_chunks else np.zeros((0, self.dim), np.float32)


def nudge_image(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(NUDGE_SEED).normal(0.0, NUDGE_SIGMA_FRAC * 255.0, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
    return (num / den).astype(np.float32)
