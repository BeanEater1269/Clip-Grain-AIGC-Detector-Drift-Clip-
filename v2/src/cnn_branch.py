"""
Model E ("fused_cnn"): frozen CLIP embedding + a small learned "grain" CNN, trained jointly.

    cached 512 JPEG -+-> CLIP (frozen, embeddings already on disk) ---------------> 768 -+
                     +-> HighPass -> GrainCNN (learned) -> 128 -+--------------------------+-> head -> MAIN logit
                                                                +-> aux (Linear 128->1) -> CNN-only logit

- HighPass: each colour channel minus a Gaussian blur (sigma=1, the same residual as the
  xcorr signal). Fixed, not learned: removes the picture content so the CNN can only use
  fine texture (where camera vs generator traces live) -- the part CLIP doesn't see.
- GrainCNN: 4 stages of two 3x3 conv+BN+ReLU layers, widths 32/64/128/128. Stage 1 keeps
  full resolution (no stride) so single-pixel grain is seen; stages 2-4 halve the size.
  Global average -> 128 numbers, so any input size works (256 crops in training, full
  512 at test).
- Branch dropout (training only): per image, the whole CNN branch is zeroed with
  p_drop_cnn and the whole CLIP branch with p_drop_clip (never both), plus plain dropout
  on the joined vector. Stops the head leaning only on the CNN, which -- unlike frozen
  CLIP -- is fitted to the training images and looks more reliable on them than it is.
- aux head: a CNN-only score with its own DCPT loss (train_fused.py), so the CNN has to
  be a detector on its own and its stand-alone quality is visible every epoch. Not used
  for the final answer.

Pixels in: uint8 tensors (B, 3, H, W), exactly the decoded cached JPEGs (the Predictor
feeds the identical pixels: inference_clean -> to_encoder_input).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HP_SIGMA = 1.0
HP_SCALE = 10.0     # residuals are ~0.01-0.05 of the [0,1] range; bring them to ~unit scale


def _gauss_kernel(sigma: float) -> torch.Tensor:
    r = int(np.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


class HighPass(nn.Module):
    """x - gaussian_blur(x), per channel. x: float (B, 3, H, W) in [0, 1]."""

    def __init__(self, sigma: float = HP_SIGMA):
        super().__init__()
        k = _gauss_kernel(sigma)
        self.r = len(k) // 2
        self.register_buffer("kh", k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("kv", k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = F.conv2d(F.pad(x, (self.r, self.r, 0, 0), mode="reflect"), self.kh, groups=3)
        b = F.conv2d(F.pad(b, (0, 0, self.r, self.r), mode="reflect"), self.kv, groups=3)
        return (x - b) * HP_SCALE


def _stage(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class GrainCNN(nn.Module):
    def __init__(self, widths=(32, 64, 128, 128)):
        super().__init__()
        self.hp = HighPass()
        stages, cin = [], 3
        for i, w in enumerate(widths):
            stages.append(_stage(cin, w, 1 if i == 0 else 2))
            cin = w
        self.body = nn.Sequential(*stages)
        self.out_dim = cin

    def forward(self, pixels_u8: torch.Tensor) -> torch.Tensor:
        x = pixels_u8.float() / 255.0
        return self.body(self.hp(x)).mean(dim=(2, 3))


class FusedClassifier(nn.Module):
    def __init__(self, clip_dim: int = 768, hidden_dim: int = 128, widths=(32, 64, 128, 128),
                 p_drop_cnn: float = 0.25, p_drop_clip: float = 0.10, p_drop: float = 0.10):
        super().__init__()
        self.cnn = GrainCNN(tuple(widths))
        c = self.cnn.out_dim
        self.cnn_norm = nn.LayerNorm(c)
        self.head = nn.Sequential(
            nn.Dropout(p_drop),
            nn.Linear(clip_dim + c, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.aux = nn.Linear(c, 1)
        self.p_drop_cnn, self.p_drop_clip = p_drop_cnn, p_drop_clip

    def branch_masks(self, n: int, device, generator: torch.Generator | None = None) -> tuple:
        """(keep_clip, keep_cnn), each (n, 1) of 0/1. Never drops both for one image."""
        r = torch.rand(n, 2, generator=generator).to(device)
        keep_cnn = (r[:, :1] >= self.p_drop_cnn).float()
        keep_clip = torch.maximum((r[:, 1:] >= self.p_drop_clip).float(), 1 - keep_cnn)
        return keep_clip, keep_cnn

    def forward(self, emb: torch.Tensor, pixels_u8: torch.Tensor, masks: tuple | None = None) -> tuple:
        """Returns (main_logit, cnn_only_logit). masks only matter in training mode; pass
        the SAME masks for an image's clean and damaged copy (DCPT pair)."""
        g = self.cnn_norm(self.cnn(pixels_u8))
        aux = self.aux(g).squeeze(-1)
        if self.training and masks is not None:
            keep_clip, keep_cnn = masks
            emb, g = emb * keep_clip, g * keep_cnn
        return self.head(torch.cat([emb, g], dim=-1)).squeeze(-1), aux


# ---------------------------------------------------------------- data

def load_u8(path: Path, crop: tuple | None = None) -> torch.Tensor:
    """Decode a cached JPEG to a uint8 (3, H, W) tensor; crop = (top, left, size)."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    if crop is not None:
        t, l, s = crop
        a = a[t:t + s, l:l + s]
    return torch.from_numpy(np.array(a, copy=True)).permute(2, 0, 1)   # own, writable memory


def pil_to_u8(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1)


class PairDataset(torch.utils.data.Dataset):
    """Training pairs. The sampler yields (i, alt_variant_index, top, left); returns
    (i, alt, clean crop, damaged crop) from the SAME crop position."""

    def __init__(self, root: Path, img_ids, variant_names, crop: int):
        self.root, self.ids, self.vn, self.crop = Path(root), list(img_ids), list(variant_names), crop

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        i, alt, t, l = key
        d = self.root / self.ids[i]
        c = (t, l, self.crop)
        return i, alt, load_u8(d / f"{self.vn[0]}.jpg", c), load_u8(d / f"{self.vn[alt]}.jpg", c)


class GridDataset(torch.utils.data.Dataset):
    """Every (image, variant) of a split at full size, for scoring."""

    def __init__(self, root: Path, img_ids, variant_names):
        self.root, self.ids, self.vn = Path(root), list(img_ids), list(variant_names)

    def __len__(self):
        return len(self.ids) * len(self.vn)

    def __getitem__(self, k):
        i, v = divmod(k, len(self.vn))
        return i, v, load_u8(self.root / self.ids[i] / f"{self.vn[v]}.jpg")


@torch.no_grad()
def score_grid_fused(model: FusedClassifier, emb: np.ndarray, root: Path, img_ids, variant_names,
                     device: str, batch_size: int = 16, workers: int = 8, desc: str = "scoring",
                     precision: str = "fp32") -> tuple:
    """(main P(fake), CNN-only P(fake)), each (n_img, n_variant), on the cached files."""
    from tqdm import tqdm
    was = model.training
    model.eval()
    n, v = len(img_ids), len(variant_names)
    main, aux = np.zeros((n, v), np.float32), np.zeros((n, v), np.float32)
    emb_t = torch.as_tensor(emb)
    dl = torch.utils.data.DataLoader(GridDataset(root, img_ids, variant_names), batch_size=batch_size,
                                     num_workers=workers, pin_memory=True,
                                     persistent_workers=False, prefetch_factor=4 if workers else None)
    for i, vi, px in tqdm(dl, desc=desc, leave=False):
        e = emb_t[i, vi].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            lm, la = model(e, px.to(device, non_blocking=True))
        lm, la = lm.float(), la.float()
        main[i.numpy(), vi.numpy()] = torch.sigmoid(lm).cpu().numpy()
        aux[i.numpy(), vi.numpy()] = torch.sigmoid(la).cpu().numpy()
    model.train(was)
    return main, aux
