"""
mode_file.py  —  Input Mode 3: Image / PDF File Input
------------------------------------------------------
Accepts an image (PNG, JPG, BMP) or a PDF.
Detects digit regions automatically, predicts, and
shows an annotated output.

Usage:
    python mode_file.py path/to/image.png
"""

import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join("model", "digit_model.keras")
OUTPUT_PATH = "output_annotated.png"

# Contour filtering
MIN_AREA    = 150
MAX_AREA    = 250_000

# BGR Colors
GREEN  = (72, 199, 142)
YELLOW = (88, 214, 246)
RED    = (110, 110, 252)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at '{MODEL_PATH}'.")
        sys.exit(1)
    return tf.keras.models.load_model(MODEL_PATH)


def pdf_to_images(pdf_path: str) -> list:
    try:
        import fitz
        doc    = fitz.open(pdf_path)
        images = []
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
            images.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        doc.close()
        return images
    except Exception as e:
        print(f"[ERROR] PDF processing failed: {e}")
        return []


def detect_and_predict(model, image: np.ndarray):
    """Detect digits in image, predict, and annotate."""
    annotated = image.copy()
    gray      = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred   = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold to isolate dark text on light background
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 12
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found_count = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if MIN_AREA < (w * h) < MAX_AREA and 5 < w < 800 and 5 < h < 800:
            found_count += 1
            # Extract ROI with padding
            pad = 15
            roi = thresh[max(0, y-pad):min(gray.shape[0], y+h+pad),
                         max(0, x-pad):min(gray.shape[1], x+w+pad)]

            if roi.size == 0: continue

            # Preprocess Roi to 28x28
            roi_resized = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
            p_data      = roi_resized.astype(np.float32) / 255.0
            p_data      = p_data.reshape(1, 28, 28, 1)

            scores = model.predict(p_data, verbose=0)[0]
            digit  = np.argmax(scores)
            conf   = scores[digit]

            color = GREEN if conf > 0.85 else (YELLOW if conf > 0.6 else RED)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label = f"{digit} ({conf*100:.1f}%)"
            cv2.putText(annotated, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    print(f"[INFO] Found {found_count} possible digits.")
    return annotated


def run(file_path: str = None):
    if not file_path:
        if len(sys.argv) < 2:
            print("Usage: python mode_file.py <path_to_file>")
            return
        file_path = sys.argv[1]

    if not os.path.exists(file_path):
        print(f"[ERROR] File not found: {file_path}")
        return

    model = load_model()
    ext   = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        images = pdf_to_images(file_path)
    else:
        # Load image with PIL to handle various formats correctly
        img_pil = Image.open(file_path).convert("RGB")
        images  = [cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)]

    if not images:
        print("[ERROR] No images to process.")
        return

    results = [detect_and_predict(model, img) for img in images]

    # Combine results if multi-page
    final = np.vstack(results) if len(results) > 1 else results[0]

    # Save
    cv2.imwrite(OUTPUT_PATH, final)
    print(f"[SUCCESS] Result saved to {OUTPUT_PATH}")

    # FORCE DISPLAY
    cv2.namedWindow("Digit Recognition Result", cv2.WINDOW_NORMAL)
    cv2.imshow("Digit Recognition Result", final)
    print("[INFO] Window opened. Press any key in the WINDOW to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
