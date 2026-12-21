"""
Shape/resolution standardization + the 15 robustness variants.

Carried over from v1 src/transforms.py with two changes:
  1. Every random step takes an explicit numpy Generator, so the cache is reproducible
     (v1 used the global RNG, so re-running build_cache.py gave different noise/jitter).
  2. EVERY image the encoder sees is a JPEG at one fixed quality (ENCODER_JPEG_QUALITY),
     at training AND inference. build_cache.py saves all 16 variants with encode_jpeg();
     the Predictor runs to_encoder_input() on every standardized image before CLIP and the
     pixel signals. Why: most fakes arrive as PNG and most real photos as JPEG, so without
     this the encoder could separate the classes by "has JPEG compression or not" instead
     of by content ("Fake or JPEG?", arXiv 2403.17608). Because the same step runs on
     every image at test time too, a single fixed quality is correct here -- it is a
     normalisation, not an augmentation. (The jpeg_q* VARIANTS still apply their own,
     heavier damage first; this final pass sits on top of them.)

Why 512, why crop-to-square, why the fake-only jitter crop: see v2/README.md,
"Preprocessing decisions".
"""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

WORKING_RES = 512

# Quality of the final JPEG pass every encoder input gets (see module docstring).
# 95 is a typical camera/web quality: strong enough to give PNG fakes the same 8x8
# compression texture real photos have, light enough to keep most fine detail.
# Changing it means rebuilding the cache (build_cache.py checks).
ENCODER_JPEG_QUALITY = 95

# Order matters only for readability -- consumers always key by name.
VARIANT_NAMES = (
    ["clean"]
    + [f"jpeg_q{q}" for q in (90, 70, 50, 30)]
    + [f"blur_s{s}" for s in (0.5, 1.0, 2.0)]
    + [f"resize_{s}" for s in (0.5, 0.25)]
    + [f"noise_s{s}" for s in (0.02, 0.05, 0.1)]
    + ["color_up", "color_down", "crop80"]
)


# ---------------------------------------------------------------------------
# Standardization -- runs once per image, builds the "clean" baseline.
# ---------------------------------------------------------------------------

def crop_to_square(image: Image.Image) -> Image.Image:
    """Center-crop to the shorter side. Never squash, never pad."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def jitter_crop_square(image: Image.Image, rng: np.random.Generator, min_keep: float = 0.90) -> Image.Image:
    """TRAINING-CACHE ONLY, fakes larger than WORKING_RES only. Keeps a random
    [min_keep, 1.0] of the frame so every 1024px fake isn't resized by the identical
    ratio (a DCT-visible fingerprint). Never used at inference -- no label there."""
    w, _ = image.size
    side = int(w * rng.uniform(min_keep, 1.0))
    left = top = (w - side) // 2
    return image.crop((left, top, left + side, top + side))


def resize_to_working(image: Image.Image, size: int = WORKING_RES) -> Image.Image:
    return image.resize((size, size), Image.BICUBIC)


# ---------------------------------------------------------------------------
# The 6 transform families -> 15 variants. Input is always the clean 512x512 image.
# ---------------------------------------------------------------------------

def t_jpeg_compress(image: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def t_gaussian_blur(image: Image.Image, sigma: float) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=sigma))


def t_resize_down_up(image: Image.Image, scale: float) -> Image.Image:
    w, h = image.size
    small = image.resize((max(int(w * scale), 1), max(int(h * scale), 1)), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)


def t_gaussian_noise(image: Image.Image, sigma_frac: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    arr = arr + rng.normal(0.0, sigma_frac * 255.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def t_color_jitter(image: Image.Image, pct: float) -> Image.Image:
    out = image
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        out = enhancer(out).enhance(1.0 + pct)
    return out


def t_center_crop(image: Image.Image, keep: float = 0.80) -> Image.Image:
    w, h = image.size
    cw, ch = int(w * keep), int(h * keep)
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)


def encode_jpeg(image: Image.Image, quality: int = ENCODER_JPEG_QUALITY) -> bytes:
    """The one JPEG encoder used for encoder inputs (explicit 4:2:0 subsampling so the
    bytes don't depend on PIL's defaults)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=2)
    return buf.getvalue()


def to_encoder_input(image: Image.Image, quality: int = ENCODER_JPEG_QUALITY) -> Image.Image:
    """What the encoder actually sees: the image round-tripped through encode_jpeg().
    Decoding the file build_cache.py wrote gives the identical pixels."""
    return Image.open(io.BytesIO(encode_jpeg(image, quality))).convert("RGB")


def build_all_variants(clean: Image.Image, rng: np.random.Generator) -> dict:
    """clean must already be square and WORKING_RES. Returns all 16 (clean included)."""
    v = {"clean": clean}
    for q in (90, 70, 50, 30):
        v[f"jpeg_q{q}"] = t_jpeg_compress(clean, q)
    for s in (0.5, 1.0, 2.0):
        v[f"blur_s{s}"] = t_gaussian_blur(clean, s)
    for s in (0.5, 0.25):
        v[f"resize_{s}"] = t_resize_down_up(clean, s)
    for s in (0.02, 0.05, 0.1):
        v[f"noise_s{s}"] = t_gaussian_noise(clean, s, rng)
    v["color_up"] = t_color_jitter(clean, 0.20)
    v["color_down"] = t_color_jitter(clean, -0.20)
    v["crop80"] = t_center_crop(clean, 0.80)
    assert list(v) == VARIANT_NAMES, "variant list drifted from VARIANT_NAMES"
    return v
