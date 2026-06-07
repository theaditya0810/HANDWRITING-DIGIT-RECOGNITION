# ✏️ Handwritten Digit Recognizer

A Python machine learning project that trains a **Convolutional Neural Network (CNN)** on the **MNIST** and **EMNIST** datasets to recognize handwritten digits (0–9).

It has **three input modes** — all accessible from a single menu.

---

## 📁 Project Structure

```
magnetic-curiosity/
├── main.py               ← Start here!
├── train_model.py        ← Train the CNN model
├── mode_pygame.py        ← Mode 1: Draw with mouse
├── mode_camera.py        ← Mode 2: Webcam live feed
├── mode_file.py          ← Mode 3: Image / PDF file input
├── requirements.txt      ← Python dependencies
├── utils/
│   └── preprocess.py     ← Shared image preprocessing
├── model/
│   └── digit_model.keras ← Saved model (after training)
└── samples/              ← Put test images/PDFs here
```

---

## ⚙️ Setup

### 1. Install Python dependencies

Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

This downloads MNIST + EMNIST, trains the CNN (~5–15 min), and saves `model/digit_model.keras`.
A training curve plot is saved to `model/training_curves.png`.

---

## 🚀 Running the App

```bash
python main.py
```

You'll see a menu — pick a mode:

---

## 🎮 Mode 1 — Pygame Drawing Canvas

Draw a digit with your mouse on a black canvas.

| Key | Action |
|-----|--------|
| Left-click + drag | Draw |
| `SPACE` | Predict digit |
| `C` | Clear canvas |
| `ESC` | Quit |

**Output shown:** Predicted digit (big), confidence %, similarity score, top-3 bar chart, all-digit scores.

---

## 📷 Mode 2 — OpenCV Webcam

Hold a handwritten digit inside the **green ROI box**.

| Key | Action |
|-----|--------|
| Automatic | Predicts every 1 second |
| `SPACE` | Force immediate prediction |
| `Q` | Quit |

**Output shown:** Predicted digit, confidence %, score, top-5 horizontal bars on a side panel.

---

## 📄 Mode 3 — Image / PDF File Input

Pass any image or PDF via the menu (or directly):

```bash
python mode_file.py samples/test_digit.png
python mode_file.py samples/digit_sheet.pdf
```

**Supported formats:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.pdf`

**Output:** `output_annotated.png` — displays bounding boxes around each detected digit, labelled with the predicted digit, confidence %, and score.

---

## 🧠 Model Architecture

```
Input (28×28×1)
  → Conv2D(32) + BatchNorm + Conv2D(32) + MaxPool + Dropout(0.25)
  → Conv2D(64) + BatchNorm + Conv2D(64) + MaxPool + Dropout(0.25)
  → Flatten → Dense(256) + BatchNorm + Dropout(0.5)
  → Dense(10, softmax)
```

- **Training data:** MNIST (60k) + EMNIST Digits (240k) with data augmentation
- **Target accuracy:** ≥ 97% on combined test set

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `tensorflow` | CNN model training & inference |
| `numpy` | Numerical operations |
| `opencv-python` | Camera & image processing |
| `pygame` | Drawing canvas |
| `Pillow` | Image loading/conversion |
| `PyMuPDF` | PDF rendering |
| `emnist` | EMNIST dataset loader |
| `matplotlib` | Training curve plots |
