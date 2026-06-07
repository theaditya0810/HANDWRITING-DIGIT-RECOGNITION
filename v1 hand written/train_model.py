"""
train_model.py
--------------
Trains a CNN on MNIST + EMNIST (digits split) and saves the model.

Usage:
    python train_model.py

The trained model is saved to: model/digit_model.keras
Training typically takes 5-15 minutes depending on your hardware.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "digit_model.keras")
EPOCHS     = 20
BATCH_SIZE = 128


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load & merge datasets
# ─────────────────────────────────────────────────────────────────────────────
def load_mnist():
    """Load the classic MNIST dataset (60k train / 10k test)."""
    print("[INFO] Loading MNIST ...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    return x_train, y_train, x_test, y_test


def load_emnist_digits():
    """
    Load EMNIST Digits split.
    Tries three methods in order:
      1. emnist package (v0.0)
      2. tensorflow_datasets
      3. None (fall back to MNIST only)
    Returns arrays in the same shape as MNIST: (N, 28, 28).
    """
    # ── Method 1: emnist package ─────────────────────────────────────────────
    try:
        from emnist import extract_training_samples, extract_test_samples
        print("[INFO] Loading EMNIST Digits via emnist package ...")
        x_train, y_train = extract_training_samples("digits")
        x_test,  y_test  = extract_test_samples("digits")
        # EMNIST images are transposed relative to MNIST — fix that
        x_train = np.transpose(x_train, (0, 2, 1))
        x_test  = np.transpose(x_test,  (0, 2, 1))
        print(f"[INFO] EMNIST: {len(x_train)} train, {len(x_test)} test samples.")
        return x_train, y_train, x_test, y_test
    except Exception as e1:
        print(f"[INFO] emnist package failed ({e1}), trying tensorflow-datasets ...")

    # ── Method 2: tensorflow_datasets ────────────────────────────────────────
    try:
        import tensorflow_datasets as tfds
        print("[INFO] Loading EMNIST Digits via tensorflow-datasets ...")
        ds_train, ds_test = tfds.load(
            "emnist/digits",
            split=["train", "test"],
            as_supervised=True,
        )
        def ds_to_numpy(ds):
            imgs, labels = [], []
            for img, lbl in tfds.as_numpy(ds):
                imgs.append(img[:, :, 0])   # drop channel dim → (28,28)
                labels.append(int(lbl))
            return np.array(imgs), np.array(labels)

        x_train, y_train = ds_to_numpy(ds_train)
        x_test,  y_test  = ds_to_numpy(ds_test)
        # tfds EMNIST is already correctly oriented
        print(f"[INFO] EMNIST (tfds): {len(x_train)} train, {len(x_test)} test samples.")
        return x_train, y_train, x_test, y_test
    except Exception as e2:
        print(f"[WARNING] tensorflow-datasets also failed ({e2}).")
        print("[WARNING] Training on MNIST only (still achieves ~99% accuracy).")
        return None, None, None, None



def prepare_data():
    """Merge MNIST + EMNIST, normalise, and reshape."""
    x_train_m, y_train_m, x_test_m, y_test_m = load_mnist()
    x_train_e, y_train_e, x_test_e, y_test_e = load_emnist_digits()

    if x_train_e is not None:
        x_train = np.concatenate([x_train_m, x_train_e], axis=0)
        y_train = np.concatenate([y_train_m, y_train_e], axis=0)
        x_test  = np.concatenate([x_test_m,  x_test_e],  axis=0)
        y_test  = np.concatenate([y_test_m,  y_test_e],  axis=0)
        print(f"[INFO] Combined dataset: {len(x_train)} train / {len(x_test)} test samples.")
    else:
        x_train, y_train = x_train_m, y_train_m
        x_test,  y_test  = x_test_m,  y_test_m
        print(f"[INFO] MNIST only: {len(x_train)} train / {len(x_test)} test samples.")

    # Normalise to [0, 1] and reshape for CNN
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test  = x_test.reshape(-1, 28, 28, 1)

    return x_train, y_train, x_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Build the CNN
# ─────────────────────────────────────────────────────────────────────────────
def build_model() -> keras.Model:
    """
    CNN architecture:
        Conv2D(32) → BatchNorm → Conv2D(32) → MaxPool → Dropout(0.25)
        Conv2D(64) → BatchNorm → Conv2D(64) → MaxPool → Dropout(0.25)
        Flatten → Dense(256) → BatchNorm → Dropout(0.5) → Dense(10, softmax)
    """
    model = keras.Sequential([
        # Block 1
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ], name="digit_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Train
# ─────────────────────────────────────────────────────────────────────────────
def train():
    os.makedirs(MODEL_DIR, exist_ok=True)

    x_train, y_train, x_test, y_test = prepare_data()

    # Data augmentation (slight rotation / zoom to improve real-world accuracy)
    data_aug = keras.Sequential([
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.05, 0.05),
    ])

    model = build_model()

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True,
                      verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True,
                        verbose=1),
    ]

    print("\n[INFO] Starting training ...\n")
    history = model.fit(
        data_aug(x_train, training=True),   # apply augmentation on-the-fly
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Final evaluation ─────────────────────────────────────────────────────
    print("\n[INFO] Evaluating on test set ...")
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n{'='*50}")
    print(f"  Final Test Accuracy : {acc*100:.2f}%")
    print(f"  Final Test Loss     : {loss:.4f}")
    print(f"  Model saved to      : {MODEL_PATH}")
    print(f"{'='*50}\n")

    # ── Plot training curves ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],     label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(history.history["loss"],     label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(True)

    plot_path = os.path.join(MODEL_DIR, "training_curves.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.show()
    print(f"[INFO] Training curves saved to {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
