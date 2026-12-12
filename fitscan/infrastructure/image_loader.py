"""Loads images from disk. Implements IImageLoader."""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from fitscan.domain.exceptions import ImageQualityError

# Largest decoded image accepted: twice a 30 MP phone capture. A small
# compressed file can declare enormous dimensions (a decompression bomb), and
# OpenCV would allocate the full bitmap before anything else could object.
MAX_IMAGE_PIXELS = int(os.getenv("FITSCAN_MAX_IMAGE_PIXELS", str(60 * 1024 * 1024)))


class ImageLoader:
    """Loads images from disk. Implements IImageLoader."""

    MIN_DIMENSION = 480
    MAX_FILE_SIZE_MB = 10

    def load(self, path: Path) -> np.ndarray:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if path.stat().st_size > self.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise ImageQualityError(f"Image exceeds {self.MAX_FILE_SIZE_MB}MB limit.")
        self._check_pixel_budget(path)
        image = cv2.imread(str(path))
        if image is None:
            raise ImageQualityError(f"Could not decode image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _check_pixel_budget(path: Path) -> None:
        """Reject images whose declared dimensions exceed `MAX_IMAGE_PIXELS`.

        Reads only the header (Pillow's `open` is lazy), so the check costs no
        decode. Files Pillow cannot identify are rejected too: they are not
        the photo formats the service accepts.
        """
        try:
            with Image.open(path) as header:
                width, height = header.size
        except Image.DecompressionBombError as exc:
            raise ImageQualityError(
                "Image is too large. Upload a normal camera photo."
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise ImageQualityError(
                "Could not read the image. Upload a JPEG or PNG photo."
            ) from exc
        if width * height > MAX_IMAGE_PIXELS:
            raise ImageQualityError(
                f"Image is too large ({width}x{height}). Upload a normal camera photo."
            )

    # Laplacian-variance reference resolution. The blur metric scales
    # inversely with image dimensions for the same physical sharpness - a
    # sharp 16MP phone photo scores ~20 while a sharp 1MP web upload
    # scores ~200. Downsample to this max-side before measuring so the
    # threshold lands consistently regardless of camera megapixel count.
    BLUR_REFERENCE_MAX_SIDE = 1024

    BLUR_MIN_SCORE = 80

    def validate_quality(self, image: np.ndarray) -> tuple[bool, str]:
        h, w = image.shape[:2]
        if h < self.MIN_DIMENSION or w < self.MIN_DIMENSION:
            return (
                False,
                f"Image too small: {w}x{h}. Minimum {self.MIN_DIMENSION}px.",
            )
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        max_side = max(h, w)
        if max_side > self.BLUR_REFERENCE_MAX_SIDE:
            scale = self.BLUR_REFERENCE_MAX_SIDE / max_side
            gray = cv2.resize(
                gray,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < self.BLUR_MIN_SCORE:
            return (
                False,
                f"Image too blurry (score: {blur_score:.1f}). Retake photo.",
            )
        return True, "OK"
