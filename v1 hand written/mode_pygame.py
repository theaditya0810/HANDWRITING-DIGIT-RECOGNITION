"""
mode_pygame.py  —  Input Mode 1: Pygame Drawing Canvas
-------------------------------------------------------
Draw a digit with your mouse, then press SPACE to get the model's prediction.

Controls:
  Left-click + drag  → Draw
  SPACE              → Predict
  C                  → Clear canvas
  ESC / close window → Quit

Usage (standalone):
    python mode_pygame.py

Or launch from the main menu:
    python main.py  →  choose option 1
"""

import os
import sys
import numpy as np
import pygame
import tensorflow as tf
from utils.preprocess import preprocess_canvas

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH     = os.path.join("model", "digit_model.keras")
CANVAS_SIZE    = 480          # drawing area (square)
PANEL_HEIGHT   = 200          # results panel below canvas
WIN_WIDTH      = CANVAS_SIZE
WIN_HEIGHT     = CANVAS_SIZE + PANEL_HEIGHT
BRUSH_RADIUS   = 18
BG_COLOR       = (15, 15, 25)       # very dark navy
CANVAS_COLOR   = (0, 0, 0)          # black drawing surface
DRAW_COLOR     = (255, 255, 255)    # white brush
PANEL_COLOR    = (22, 22, 40)
ACCENT         = (99, 179, 237)     # blue accent
GREEN          = (72, 199, 142)
YELLOW         = (246, 214, 88)
RED            = (252, 110, 110)
WHITE          = (255, 255, 255)
GRAY           = (160, 160, 180)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at '{MODEL_PATH}'.")
        print("[INFO]  Please run  python train_model.py  first.")
        sys.exit(1)
    print("[INFO] Loading model ...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Model loaded successfully.")
    return model


def predict(model, surface: pygame.Surface):
    """
    Convert the Pygame canvas surface to a numpy array,
    preprocess it, run inference, and return full scores.
    """
    # Grab only the drawing area (top CANVAS_SIZE × CANVAS_SIZE pixels)
    sub = surface.subsurface((0, 0, CANVAS_SIZE, CANVAS_SIZE))
    raw = pygame.surfarray.array3d(sub)          # (W, H, 3) in Pygame
    raw = np.transpose(raw, (1, 0, 2))           # → (H, W, 3) for OpenCV/PIL

    processed = preprocess_canvas(raw)            # (1, 28, 28, 1)
    scores     = model.predict(processed, verbose=0)[0]  # shape (10,)
    digit      = int(np.argmax(scores))
    confidence = float(scores[digit])
    return digit, confidence, scores


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────
def draw_rounded_rect(surf, color, rect, radius=12):
    pygame.draw.rect(surf, color, rect, border_radius=radius)


def draw_bar(surf, x, y, w, h, value, color, label, font_sm):
    """Draw a single horizontal bar for the score chart."""
    bar_w = int(w * value)
    bg_rect  = pygame.Rect(x, y, w, h)
    bar_rect = pygame.Rect(x, y, max(bar_w, 2), h)
    draw_rounded_rect(surf, (40, 40, 60), bg_rect, radius=4)
    draw_rounded_rect(surf, color, bar_rect, radius=4)
    lbl = font_sm.render(f"{label}: {value*100:.1f}%", True, WHITE)
    surf.blit(lbl, (x + w + 8, y))


def run():
    model = load_model()
    pygame.init()
    pygame.display.set_caption("✏️  Handwritten Digit Recognizer — Draw Mode")
    screen  = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
    canvas  = pygame.Surface((WIN_WIDTH, WIN_HEIGHT))

    # Fonts
    try:
        font_lg = pygame.font.SysFont("Segoe UI", 64, bold=True)
        font_md = pygame.font.SysFont("Segoe UI", 26, bold=True)
        font_sm = pygame.font.SysFont("Segoe UI", 16)
        font_xs = pygame.font.SysFont("Segoe UI", 14)
    except Exception:
        font_lg = pygame.font.SysFont(None, 72)
        font_md = pygame.font.SysFont(None, 32)
        font_sm = pygame.font.SysFont(None, 20)
        font_xs = pygame.font.SysFont(None, 18)

    # State
    drawing      = False
    prediction   = None      # (digit, confidence, scores)
    status_msg   = "Draw a digit, then press SPACE to predict"

    def clear_canvas():
        canvas.fill(BG_COLOR)
        # Draw canvas area
        pygame.draw.rect(canvas, CANVAS_COLOR, (0, 0, CANVAS_SIZE, CANVAS_SIZE))

    clear_canvas()
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
                if event.key == pygame.K_c:
                    clear_canvas()
                    prediction = None
                    status_msg = "Canvas cleared — draw a digit!"
                if event.key == pygame.K_SPACE:
                    status_msg = "Predicting ..."
                    screen.blit(canvas, (0, 0))
                    pygame.display.flip()
                    prediction = predict(model, canvas)
                    status_msg = (
                        f"Prediction: {prediction[0]}  "
                        f"(confidence {prediction[1]*100:.1f}%)"
                    )
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if event.pos[1] < CANVAS_SIZE:
                    drawing = True
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drawing = False
            if event.type == pygame.MOUSEMOTION and drawing:
                mx, my = event.pos
                if my < CANVAS_SIZE:
                    pygame.draw.circle(canvas, DRAW_COLOR, (mx, my), BRUSH_RADIUS)

        # ── Render ────────────────────────────────────────────────────────────
        screen.blit(canvas, (0, 0))

        # Panel background
        panel_rect = pygame.Rect(0, CANVAS_SIZE, WIN_WIDTH, PANEL_HEIGHT)
        draw_rounded_rect(screen, PANEL_COLOR, panel_rect, radius=0)

        # Divider line
        pygame.draw.line(screen, ACCENT, (0, CANVAS_SIZE), (WIN_WIDTH, CANVAS_SIZE), 2)

        if prediction:
            digit, confidence, scores = prediction
            top3 = np.argsort(scores)[::-1][:3]         # top-3 digits

            # Big predicted digit
            conf_color = GREEN if confidence > 0.85 else (YELLOW if confidence > 0.6 else RED)
            digit_surf = font_lg.render(str(digit), True, conf_color)
            screen.blit(digit_surf, (20, CANVAS_SIZE + 8))

            # Label
            pred_lbl = font_md.render("Predicted Digit", True, GRAY)
            screen.blit(pred_lbl, (20, CANVAS_SIZE + 78))

            # Top-3 bars
            bar_x, bar_y = 130, CANVAS_SIZE + 12
            bar_w, bar_h = 260, 16
            for rank, idx in enumerate(top3):
                bar_color = (conf_color if rank == 0 else ACCENT)
                draw_bar(screen, bar_x, bar_y + rank * 36, bar_w, bar_h,
                         float(scores[idx]), bar_color, str(idx), font_sm)

            # Confidence label
            conf_txt = font_sm.render(
                f"Confidence: {confidence*100:.2f}%  |  Score: {scores[digit]:.4f}",
                True, WHITE
            )
            screen.blit(conf_txt, (130, CANVAS_SIZE + 130))

            # Full score row
            all_txt = "  ".join(
                f"{i}:{scores[i]*100:.0f}%" for i in range(10)
            )
            all_surf = font_xs.render(all_txt, True, GRAY)
            screen.blit(all_surf, (10, CANVAS_SIZE + 165))

        else:
            # Hint text
            hint = font_md.render(status_msg, True, GRAY)
            screen.blit(hint, (10, CANVAS_SIZE + 80))

        # Controls hint
        ctrl = font_xs.render(
            "SPACE: Predict    C: Clear    ESC: Quit", True, (80, 80, 110)
        )
        screen.blit(ctrl, (10, CANVAS_SIZE + PANEL_HEIGHT - 22))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    run()
