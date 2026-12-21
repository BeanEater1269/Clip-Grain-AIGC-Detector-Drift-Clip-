"""
THE SIGNAL REGISTRY -- the one place a hand-engineered signal is defined.

A "signal group" is a set of numbers computed per cached image variant and stored in
data/cache/<version>/features/<split>/<group>.npz with columns (img_ids, variant, <cols>).
Training/eval/inference pick groups by name (--signals pixel,drift), look up their
columns here, and z-score them with the TRAIN split's mean/std (saved into run.json).

Two kinds:
  kind="pixel" -- pure function of the 512x512 pixels (greyscale by default; a group with
                  input="rgb" gets the colour image as an (H, W, 3) float array). Computed by
                  scripts/04_features/compute_signals.py, and at inference by
                  compute_pixel_group() below. Same function both places, by construction.
  kind="clip"  -- needs CLIP forward passes. Currently only "drift"
                  (scripts/04_features/compute_drift.py + drift_from_embeddings()).

To add a new pixel signal:
  1. Write fn(gray: np.ndarray[H,W] float64) -> tuple[float, ...].
  2. Register it in SIGNAL_GROUPS with its column names.
  3. python scripts/04_features/compute_signals.py --version <v> --groups <name>
  4. Train with --signals pixel,drift,<name>. Inference picks it up from run.json.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.fft
import scipy.ndimage
from PIL import Image

# ---------------------------------------------------------------------------
# Pixel signals (v1's "B-signals", unchanged math)
# ---------------------------------------------------------------------------

DCT_LOW_BAND_FRAC = 0.25
_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def laplacian_variance(gray: np.ndarray) -> float:
    """Sharpness: variance of the Laplacian response."""
    return float(scipy.ndimage.laplace(gray).var())


def dct_band_energies(gray: np.ndarray) -> tuple[float, float]:
    """Low/high frequency energy split of the 2D DCT, per pixel."""
    h, w = gray.shape
    dct = scipy.fft.dctn(gray, type=2, norm="ortho")
    lh, lw = max(1, int(h * DCT_LOW_BAND_FRAC)), max(1, int(w * DCT_LOW_BAND_FRAC))
    total = float(np.sum(dct ** 2))
    low = float(np.sum(dct[:lh, :lw] ** 2))
    return low / (h * w), (total - low) / (h * w)


def noise_variance(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise estimator, squared to a variance."""
    h, w = gray.shape
    conv = scipy.ndimage.convolve(gray, _NOISE_KERNEL, mode="reflect")
    sigma = np.sqrt(np.pi / 2) * np.sum(np.abs(conv)) / (6 * max(h - 2, 1) * max(w - 2, 1))
    return float(sigma ** 2)


def pixel_stats(gray: np.ndarray) -> tuple:
    low, high = dct_band_energies(gray)
    return laplacian_variance(gray), low, high, noise_variance(gray)


# ---------------------------------------------------------------------------
# Colour signal: cross-channel noise correlation (v2, model C -- see EXPERIMENTS.md)
# ---------------------------------------------------------------------------
XCORR_SIGMA = 1.0     # blur used to split each channel into content + fine-grain residual
XCORR_BORDER = 4      # px ignored at each edge (filter edge effects)


def channel_noise_correlation(rgb: np.ndarray) -> tuple[float, float, float]:
    """corr(R,G), corr(G,B), corr(R,B) of the per-channel noise residuals.

    Residual = channel - Gaussian-blurred channel (sigma XCORR_SIGMA): what's left is the fine
    grain. A camera fills in two of three colours per pixel from neighbours (demosaicing),
    which links that grain across channels in a regular way; generators output RGB directly.
    Pearson correlation is unchanged by scaling or shifting a channel, so a global
    brightness/contrast change barely moves it. Flat images (zero residual) give 0.
    """
    res = rgb - scipy.ndimage.gaussian_filter(rgb, sigma=(XCORR_SIGMA, XCORR_SIGMA, 0))
    b = XCORR_BORDER
    r, g, bl = (res[b:-b, b:-b, c].ravel() for c in range(3))

    def corr(x, y):
        x, y = x - x.mean(), y - y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        return float((x * y).sum() / den) if den > 0 else 0.0

    return corr(r, g), corr(g, bl), corr(r, bl)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SignalGroup:
    columns: tuple
    kind: str                      # "pixel" | "clip"
    fn: Callable | None = None     # pixel kind only: image array -> tuple matching columns
    input: str = "gray"            # pixel kind only: "gray" (H, W) or "rgb" (H, W, 3), float64


SIGNAL_GROUPS: dict[str, SignalGroup] = {
    "pixel": SignalGroup(
        columns=("laplacian_var", "dct_low_energy", "dct_high_energy", "noise_variance"),
        kind="pixel", fn=pixel_stats),
    "drift": SignalGroup(columns=("clip_drift",), kind="clip"),
    "xcorr": SignalGroup(
        columns=("xcorr_rg", "xcorr_gb", "xcorr_rb"),
        kind="pixel", fn=channel_noise_correlation, input="rgb"),
    # "my_signal": SignalGroup(columns=("a", "b"), kind="pixel", fn=my_fn),
}


def columns_for(groups: list) -> list:
    unknown = [g for g in groups if g not in SIGNAL_GROUPS]
    if unknown:
        raise SystemExit(f"unknown signal group(s) {unknown}; registered: {sorted(SIGNAL_GROUPS)}")
    return [c for g in groups for c in SIGNAL_GROUPS[g].columns]


def to_gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float64)


def to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float64)


def pixel_input(group: str, image: Image.Image) -> np.ndarray:
    """The array a pixel group's fn expects (greyscale or colour)."""
    return to_rgb_array(image) if SIGNAL_GROUPS[group].input == "rgb" else to_gray(image)


def compute_pixel_group(group: str, images: list) -> np.ndarray:
    """(N, n_cols) raw values for one pixel group, in-memory (inference path)."""
    sg = SIGNAL_GROUPS[group]
    assert sg.kind == "pixel", f"{group} is not a pixel group"
    return np.array([sg.fn(pixel_input(group, im)) for im in images], dtype=np.float64).reshape(len(images), -1)


def drift_from_embeddings(embeddings: np.ndarray, nudged_embeddings: np.ndarray) -> np.ndarray:
    from clip_backbone import cosine_rows
    return cosine_rows(embeddings, nudged_embeddings).reshape(-1, 1)
