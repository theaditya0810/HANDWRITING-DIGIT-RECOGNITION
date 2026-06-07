"""
preprocess.py
-------------
Shared preprocessing pipeline used by all three input modes.
Converts any image (numpy array or PIL Image) into the exact format
the CNN model expects: (1, 28, 28, 1) float32 array, white digit on black bg.
"""

import numpy as np
import cv2
from PIL import Image


def preprocess_image(image) -> np.ndarray:
    """
    Prepare an image for model inference.

    Parameters
    ----------
    image : np.ndarray (H x W or H x W x C) or PIL.Image.Image
        The raw digit image.

    Returns
    -------
    np.ndarray of shape (1, 28, 28, 1) with values in [0, 1].
    """
    # ── Convert PIL → NumPy if needed ──────────────────────────────────────
    if isinstance(image, Image.Image):
        image = np.array(image)

    # ── Convert to grayscale ────────────────────────────────────────────────
    if image.ndim == 3:
        if image.shape[2] == 4:          # RGBA → RGB first
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ── Resize to 28×28 ─────────────────────────────────────────────────────
    image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)

    # ── Ensure white digit on black background (MNIST convention) ───────────
    # If the image background is mostly bright, invert it.
    if np.mean(image) > 127:
        image = cv2.bitwise_not(image)

    # ── Normalize to [0, 1] ─────────────────────────────────────────────────
    image = image.astype(np.float32) / 255.0

    # ── Reshape to (1, 28, 28, 1) for model.predict() ───────────────────────
    image = image.reshape(1, 28, 28, 1)

    return image


def preprocess_canvas(image) -> np.ndarray:
    """
    Special preprocessing for Pygame canvas drawings.

    Unlike a cropped ROI, the canvas has a digit drawn somewhere on a large
    black surface. This function:
      1. Finds the tight bounding box of all drawn (non-black) pixels
      2. Crops to that bounding box with padding
      3. Centres the crop in a square canvas
      4. Resizes to 28×28 — matching exactly how MNIST images are formatted

    This fixes misclassification of ring-shaped digits like "0" that would
    otherwise be crushed when the full canvas is naively resized to 28×28.

    Parameters
    ----------
    image : np.ndarray (H x W x 3) — the raw Pygame canvas surface array

    Returns
    -------
    np.ndarray of shape (1, 28, 28, 1) with values in [0, 1].
    """
    # ── Convert to grayscale ─────────────────────────────────────────────────
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # ── Threshold: find drawn pixels ─────────────────────────────────────────
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    # ── Find bounding box of all non-zero pixels ──────────────────────────────
    coords = cv2.findNonZero(thresh)

    if coords is None:
        # Nothing drawn — return blank 28×28
        return np.zeros((1, 28, 28, 1), dtype=np.float32)

    x, y, w, h = cv2.boundingRect(coords)

    # ── Add padding (10% of the larger dimension, min 10px) ──────────────────
    pad = max(10, int(max(w, h) * 0.15))
    x1  = max(0, x - pad)
    y1  = max(0, y - pad)
    x2  = min(gray.shape[1], x + w + pad)
    y2  = min(gray.shape[0], y + h + pad)

    crop = gray[y1:y2, x1:x2]

    # ── Make it square by padding shorter side ───────────────────────────────
    ch, cw = crop.shape
    if ch != cw:
        size   = max(ch, cw)
        square = np.zeros((size, size), dtype=np.uint8)
        y_off  = (size - ch) // 2
        x_off  = (size - cw) // 2
        square[y_off:y_off + ch, x_off:x_off + cw] = crop
        crop = square

    # ── Resize to 28×28 ──────────────────────────────────────────────────────
    resized = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)

    # ── Normalize ─────────────────────────────────────────────────────────────
    result = resized.astype(np.float32) / 255.0
    return result.reshape(1, 28, 28, 1)


def preprocess_for_display(image: np.ndarray) -> np.ndarray:
    """
    Return a 28×28 uint8 numpy array suitable for display (not inference).
    Useful for debugging — shows what the model actually receives.
    """
    img = preprocess_image(image)   # (1, 28, 28, 1)
    img = (img[0, :, :, 0] * 255).astype(np.uint8)
    return img
