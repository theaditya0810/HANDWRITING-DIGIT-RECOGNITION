"""
mode_camera.py  —  Input Mode 2: OpenCV Live Camera Feed
---------------------------------------------------------
Hold a handwritten digit (on paper) inside the green ROI box.
The model predicts continuously every second.

Controls:
    Q        → Quit
    SPACE    → Force an immediate prediction

Usage (standalone):
    python mode_camera.py

Or launch from the main menu:
    python main.py  →  choose option 2
"""

import os
import sys
import time
import numpy as np
import cv2
import tensorflow as tf

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH      = os.path.join("model", "digit_model.keras")
WINDOW_NAME     = "Digit Recognizer — Camera  |  Q: Quit  |  SPACE: Predict"
PREDICT_EVERY   = 1.0      # seconds between auto-predictions
ROI_SIZE        = 280      # ROI box size in pixels

# ─────────────────────────────────────────────────────────────────────────────
# Colour palette (BGR)
# ─────────────────────────────────────────────────────────────────────────────
GREEN   = (72, 199, 142)
YELLOW  = (88, 214, 246)
RED     = (110, 110, 252)
WHITE   = (255, 255, 255)
PANEL   = (30, 30, 50)
ACCENT  = (237, 179, 99)


# ─────────────────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at '{MODEL_PATH}'.")
        print("[INFO]  Please run  python train_model.py  first.")
        sys.exit(1)
    print("[INFO] Loading model ...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Model loaded. Starting camera ...")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing — designed for real camera (dark digit on light paper)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_roi_for_camera(roi: np.ndarray) -> np.ndarray:
    """
    Convert a camera ROI containing a handwritten digit to the 28×28 format
    the CNN expects (white digit on black background).

    Steps:
    1. Grayscale
    2. Gaussian blur (reduce noise)
    3. Adaptive threshold → clean binary image (handles uneven lighting)
    4. Find bounding box of digit strokes + crop + square-pad
    5. Resize to 28×28
    6. Normalise to [0, 1]
    """
    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi.copy()

    # Blur to reduce camera noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold → white digit on black bg regardless of lighting
    thresh  = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,         # BINARY_INV = dark strokes become white
        blockSize=25, C=10
    )

    # Small morphological closing to connect broken pen strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # ── Find digit bounding box ───────────────────────────────────────────────
    coords = cv2.findNonZero(closed)

    if coords is None or len(coords) < 50:
        # Not enough foreground pixels → nothing drawn yet
        return None

    x, y, w, h = cv2.boundingRect(coords)

    # Reject tiny noise blobs
    if w < 15 or h < 15:
        return None

    # Padding
    pad = max(12, int(max(w, h) * 0.18))
    x1  = max(0, x - pad)
    y1  = max(0, y - pad)
    x2  = min(closed.shape[1], x + w + pad)
    y2  = min(closed.shape[0], y + h + pad)
    crop = closed[y1:y2, x1:x2]

    # Make square
    ch, cw = crop.shape
    size   = max(ch, cw)
    square = np.zeros((size, size), dtype=np.uint8)
    yo     = (size - ch) // 2
    xo     = (size - cw) // 2
    square[yo:yo + ch, xo:xo + cw] = crop

    # Resize to 28×28 and normalise
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    result  = resized.astype(np.float32) / 255.0
    return result.reshape(1, 28, 28, 1)


# ─────────────────────────────────────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────────────────────────────────────
def confidence_color(conf: float):
    if conf >= 0.85: return GREEN
    if conf >= 0.60: return YELLOW
    return RED


def draw_roi_box(frame: np.ndarray) -> tuple:
    """Draw the green ROI box centred in frame. Returns (frame, (x1,y1,x2,y2))."""
    h, w = frame.shape[:2]
    x1 = (w - ROI_SIZE) // 2
    y1 = (h - ROI_SIZE) // 2
    x2 = x1 + ROI_SIZE
    y2 = y1 + ROI_SIZE

    # Glow rings
    cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (50, 150, 50), 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (40, 130, 40), 1)

    # Corner markers
    L = 20
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                               (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx * L, cy), GREEN, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * L), GREEN, 3)

    cv2.putText(frame, "Hold digit inside the box",
                (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 1, cv2.LINE_AA)
    return frame, (x1, y1, x2, y2)


def draw_side_panel(canvas: np.ndarray, result: dict, cam_w: int, panel_w: int = 300):
    """Draw dark results panel to the right of the camera feed."""
    h = canvas.shape[0]
    px = cam_w + 10

    if result:
        dig    = result["digit"]
        conf   = result["confidence"]
        scores = result["scores"]
        color  = confidence_color(conf)

        # Big digit
        cv2.putText(canvas, str(dig), (px + 10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 5, color, 8, cv2.LINE_AA)
        cv2.putText(canvas, "Predicted Digit", (px + 5, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Confidence : {conf*100:.2f}%", (px + 5, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Score      : {scores[dig]:.6f}", (px + 5, 228),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv2.LINE_AA)

        # Top-5 bars
        cv2.putText(canvas, "All Scores:", (px + 5, 268),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, ACCENT, 1, cv2.LINE_AA)
        top5    = np.argsort(scores)[::-1][:5]
        bar_max = panel_w - 70
        for i, idx in enumerate(top5):
            by      = 285 + i * 33
            bw      = int(bar_max * float(scores[idx]))
            bc      = color if i == 0 else (99, 120, 200)
            cv2.rectangle(canvas, (px + 5, by),
                          (px + 5 + bar_max, by + 18), (50, 50, 80), -1)
            cv2.rectangle(canvas, (px + 5, by),
                          (px + 5 + max(bw, 2), by + 18), bc, -1)
            cv2.putText(canvas, f"  {idx}: {scores[idx]*100:.1f}%",
                        (px + 5, by + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)

        cv2.putText(canvas, f">> Final: {dig}",
                    (px + 5, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    else:
        for i, msg in enumerate([
            "No digit detected.",
            "",
            "Tips:",
            "- Hold paper close",
            "- Write digit LARGE",
            "- Good lighting",
            "- Dark pen on white paper",
        ]):
            cv2.putText(canvas, msg, (px + 8, 60 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE if i < 2 else GREEN,
                        1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def run():
    model = load_model()
    cap   = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    PANEL_W        = 300
    result         = None
    last_pred_time = 0.0

    print("[INFO] Camera running.")
    print("[INFO] Write a digit on white paper and hold it in the GREEN box.")
    print("[INFO] Press SPACE to force predict, Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        frame, (x1, y1, x2, y2) = draw_roi_box(frame)
        roi = frame[y1:y2, x1:x2].copy()

        # ── Auto-predict ──────────────────────────────────────────────────────
        now = time.time()
        force = False

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break
        if key == ord(" "):
            force = True

        if force or (now - last_pred_time >= PREDICT_EVERY):
            processed = preprocess_roi_for_camera(roi)
            if processed is not None:
                scores = model.predict(processed, verbose=0)[0]
                digit  = int(np.argmax(scores))
                conf   = float(scores[digit])
                result = {"digit": digit, "confidence": conf, "scores": scores}
            else:
                result = None          # nothing detected — clear panel
            last_pred_time = now

        # ── Compose display ───────────────────────────────────────────────────
        h, w = frame.shape[:2]
        canvas = np.zeros((h, w + PANEL_W, 3), dtype=np.uint8)
        canvas[:, :w]  = frame
        canvas[:, w:]  = PANEL

        draw_side_panel(canvas, result, w, PANEL_W)

        cv2.putText(canvas, "Q: Quit  |  SPACE: Predict now",
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 140), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, canvas)

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera mode closed.")


if __name__ == "__main__":
    run()
