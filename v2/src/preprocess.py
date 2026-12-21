"""
The two ways an image gets standardized to 512x512 -- kept side by side in one file so
the training-cache path and the inference path can't quietly diverge (in v1 they lived
in build_cache.py and webdemo/inference.py respectively).

  training_clean()  -- used by build_cache.py, knows the label.
  inference_clean() -- used by infer.py / eval_external.py, does NOT know the label,
                       so every image takes the "real" path (no fake-only jitter).
"""
import io
import zlib

import numpy as np
from PIL import Image, ImageOps

from transforms import WORKING_RES, crop_to_square, jitter_crop_square, resize_to_working


def rng_for(key: str, salt: int = 0) -> np.random.Generator:
    """Deterministic per-image RNG (stable across runs and machines, unlike hash())."""
    return np.random.default_rng(zlib.crc32(key.encode("utf-8")) + salt)


def _to_rgb(image: Image.Image) -> Image.Image:
    # Phone photos carry EXIF rotation; PIL doesn't apply it on open.
    return ImageOps.exif_transpose(image).convert("RGB")


def training_clean(image: Image.Image, is_real: bool, rng: np.random.Generator,
                   shrink_to: int | None = None, shrink_jpeg_q: int | None = None) -> Image.Image:
    """Crop to square -> [planned shrink] -> resize to 512.

    shrink_to / shrink_jpeg_q come from the size-balancing shrink plan
    (scripts/02_manifest/plan_shrink.py; train/val only, both classes): the square is
    resized DOWN to shrink_to px and, if shrink_jpeg_q is set, saved as a JPEG at that
    quality and decoded again -- like a photo that was downsized and re-saved before it
    reached us. Planned images skip the fake-only jitter crop: their shrink size is
    already random, which is what the jitter exists for.
    """
    image = _to_rgb(image)
    if image.width != image.height:
        image = crop_to_square(image)
    if shrink_to is not None:
        if shrink_to >= image.width:
            raise ValueError(f"shrink plan asks for {shrink_to}px but the image is only {image.width}px")
        image = image.resize((shrink_to, shrink_to), Image.BICUBIC)
        if shrink_jpeg_q is not None:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=int(shrink_jpeg_q), subsampling=2)
            buf.seek(0)
            image = Image.open(buf).convert("RGB")
    elif not is_real and image.width > WORKING_RES:
        image = jitter_crop_square(image, rng)
    return resize_to_working(image)


def inference_clean(image: Image.Image) -> Image.Image:
    image = _to_rgb(image)
    if image.width != image.height:
        image = crop_to_square(image)
    if image.size != (WORKING_RES, WORKING_RES):
        image = resize_to_working(image)
    return image
