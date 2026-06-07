"""
main.py  —  Handwritten Digit Recognizer  (Entry Point)
--------------------------------------------------------
Run this file to launch the interactive menu.

    python main.py

From the menu, choose one of the three input modes:
    1 → Pygame  : Draw a digit with your mouse
    2 → Camera  : Use your webcam to show a digit
    3 → File    : Provide an image or PDF file path

First-time setup:
    pip install -r requirements.txt
    python train_model.py
"""

import os
import sys


# ─────────────────────────────────────────────────────────────────────────────
# Banner
# ─────────────────────────────────────────────────────────────────────────────
BANNER = r"""
╔══════════════════════════════════════════════════════════╗
║       Handwritten Digit Recognizer  v1.0                 ║
║       CNN trained on MNIST + EMNIST Digits               ║
╠══════════════════════════════════════════════════════════╣
║  [1]  Pygame  — Draw with mouse                          ║
║  [2]  Camera  — Show digit to webcam                     ║
║  [3]  File    — Image (PNG/JPG/PDF) input                ║
║  [T]  Train   — (Re)train the model                      ║
║  [Q]  Quit                                               ║
╚══════════════════════════════════════════════════════════╝
"""

MODEL_PATH = os.path.join("model", "digit_model.keras")


def check_model():
    if not os.path.exists(MODEL_PATH):
        print("\n⚠️  No trained model found!")
        print("   Please run training first:\n")
        print("       python train_model.py\n")
        choice = input("   Would you like to train now? [Y/n]: ").strip().lower()
        if choice in ("", "y", "yes"):
            import train_model
            train_model.train()
        else:
            print("   Exiting. Run  python train_model.py  to train the model.")
            sys.exit(0)


def main():
    while True:
        print(BANNER)

        if os.path.exists(MODEL_PATH):
            print(f"  ✅  Model found: {MODEL_PATH}\n")
        else:
            print(f"  ⚠️   Model NOT found — choose [T] to train first.\n")

        choice = input("  Enter choice (1/2/3/T/Q): ").strip().lower()

        if choice == "1":
            check_model()
            from mode_pygame import run
            run()

        elif choice == "2":
            check_model()
            from mode_camera import run
            run()

        elif choice == "3":
            check_model()
            file_path = input(
                "\n  Enter path to image or PDF file: "
            ).strip().strip('"').strip("'")
            if not file_path:
                print("[WARNING] No file path entered.")
                continue
            from mode_file import run
            run(file_path)

        elif choice == "t":
            import train_model
            train_model.train()

        elif choice in ("q", "quit", "exit"):
            print("\n  Goodbye! 👋\n")
            sys.exit(0)

        else:
            print("\n  Invalid choice. Please enter 1, 2, 3, T, or Q.\n")


if __name__ == "__main__":
    main()
