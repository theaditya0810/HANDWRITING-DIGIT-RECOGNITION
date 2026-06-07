# HANDWRITING-DIGIT-RECOGNITION
A deep learning-based system that automatically recognizes handwritten digits (0–9) from multiple input sources and converts them into digital format. 
Now I have everything from the PDF. Here's the complete, accurate GitHub description based on the actual project:

---

Repository About (one-liner):
> CNN-based Handwritten Digit Recognition System trained on MNIST + EMNIST. Supports 3 input modes — Pygame canvas, webcam, and image/PDF file. 99.40% validation accuracy. No GPU required.

---

**README.md:**

---

## ✍️ Handwritten Digit Recognition System

A deep learning-based system that automatically recognizes handwritten digits (0–9) from multiple input sources and converts them into digital format. 
---

### 📌 Overview

Manually converting handwritten data into digital format is time-consuming and error-prone. This system automates that process using a CNN model trained on MNIST and EMNIST datasets, capable of recognizing handwritten digits across three different real-world input methods.

---

### 🏗️ System Architecture

```
Input (Pygame Canvas / Webcam / Image or PDF File)
            ↓
Image Preprocessing
(Grayscale → Resize 28×28 → Threshold → Normalize)
            ↓
CNN Model (TensorFlow / Keras)
            ↓
Predicted Digit + Confidence Score
```

---

### 🖥️ Input Modes

The system supports three ways to provide handwritten digit input:

| Mode | Description |
|---|---|
| `[1] Pygame` | Draw a digit on an interactive digital canvas using your mouse |
| `[2] Camera` | Show a handwritten digit to your webcam for real-time recognition |
| `[3] File` | Upload a PNG, JPG, or PDF file containing handwritten digits |

Run the application:
```bash
python main.py
```

---

### 🧠 How It Works

**Step 1 — Image Preprocessing**
Input images are converted to grayscale, resized to 28×28 pixels (matching MNIST format), thresholded to binary (black and white), and normalized — removing noise, adjusting brightness, and standardizing the input.

**Step 2 — CNN Model**
A Convolutional Neural Network (CNN) built with TensorFlow/Keras learns spatial features — edges, curves, and digit shapes — from training data. The model uses multiple Conv2D, MaxPooling, and Dense layers.

**Step 3 — Training Dataset**
The model is trained on a combination of MNIST (70,000 handwritten digit samples) and EMNIST (Extended MNIST, covering diverse handwriting styles across both digits and letters).

**Step 4 — Prediction**
The trained model predicts the digit class (0–9) and outputs a confidence score. Early stopping and model checkpointing ensure the best-performing weights are saved.

---

### 📊 Training Results

| Epoch | Train Accuracy | Val Accuracy | Val Loss | Status |
|---|---|---|---|---|
| 1 | 93.23% | 98.40% | 0.0554 | Model Saved |
| 5 | 98.37% | 99.06% | 0.0320 | Model Saved |
| 8 | 98.76% | 99.36% | 0.0235 | Model Saved |
| 11 | 98.94% | **99.40%** | 0.0225 | ✅ Best Model Saved |
| 15 | 99.14% | 99.33% | 0.0251 | Early Stopping |

- **Best Validation Accuracy: 99.40%** (Epoch 11)
- **Early stopping** triggered at Epoch 15 to prevent overfitting
- **Model checkpointing** saved only the best-performing weights

---

### 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras (CNN) |
| Image Processing | OpenCV, Pillow |
| Interactive GUI | Pygame (drawing canvas) |
| PDF Handling | PyMuPDF (fitz) |
| Data & Arrays | NumPy, SciPy |
| Dataset Management | TensorFlow Datasets (TFDS) |
| Visualization | Matplotlib |
| Model Evaluation | Scikit-learn |
| Language | Python 3.10+ |
| Datasets | MNIST + EMNIST |

---

 ⚙️ Setup & Installation

**First-time setup:**
```bash
# Clone the repository
git clone https://github.com/theaditya0810/handwriting-digit-recognition.git
cd handwriting-digit-recognition

# Install dependencies
pip install -r requirements.txt

# Train the model (required before first use)
python train_model.py
```

**Run the application:**
```bash
python main.py
```

---

### 📁 Project Structure

```
handwriting-digit-recognition/
├── main.py              # Entry point — interactive mode menu
├── train_model.py       # CNN model training + checkpointing
├── mode_pygame.py       # Input Mode 1: Draw on canvas
├── mode_camera.py       # Input Mode 2: Webcam recognition
├── mode_file.py         # Input Mode 3: Image / PDF input
├── preprocess.py        # Image preprocessing utilities
├── model/
│   └── digit_model.keras  # Saved best-performing model
├── requirements.txt
└── README.md
```

---

### 🔮 Future Scope

- Full handwritten text recognition (alphabets + words, not just digits)
- Multilingual support including Hindi and regional scripts
- OCR integration for automated form and document processing
- Real-time tablet and smartphone input support
- Web and mobile app deployment
- Transfer learning and data augmentation for further accuracy gains

---

### 📄 References

- LeCun et al., "Gradient-Based Learning Applied to Document Recognition," IEEE, 1998
- Baldominos et al., "A Survey of Handwritten Character Recognition with MNIST and EMNIST," Applied Sciences, 2019
- Siddique et al., "Recognition of Handwritten Digit using CNN in Python with TensorFlow," arXiv, 2019
- TensorFlow Documentation — https://www.tensorflow.org
- Keras Documentation — https://keras.io

---

Every detail here — the 3 input modes, epoch-by-epoch accuracy table, exact libraries, file structure, and future scope — is drawn directly from your submitted project report.
