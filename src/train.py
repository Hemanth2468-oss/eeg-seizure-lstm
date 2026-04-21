"""
train.py
--------
End-to-end training and evaluation script for the EEG seizure LSTM.

Usage
-----
    python src/train.py --data data/"Epileptic Seizure Recognition.csv"

Optional arguments:
    --epochs     Number of training epochs       (default: 20)
    --batch      Batch size                       (default: 32)
    --threshold  Decision threshold               (default: 0.35)
    --save       Path to save the trained model   (default: models/eeg_lstm_model.h5)
    --no-save    Skip saving the model
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
)

# Allow running from project root or from src/
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing import build_pipeline
from model import build_lstm_model


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the EEG seizure LSTM model."
    )
    p.add_argument("--data",      required=True,                  help="Path to dataset CSV")
    p.add_argument("--epochs",    type=int,   default=20,         help="Training epochs")
    p.add_argument("--batch",     type=int,   default=32,         help="Batch size")
    p.add_argument("--threshold", type=float, default=0.35,       help="Decision threshold")
    p.add_argument("--save",      default="models/eeg_lstm_model.h5")
    p.add_argument("--no-save",   action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
#  Evaluation helpers
# ─────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, threshold: float = 0.35) -> dict:
    """Return a dict of classification metrics at the given threshold."""
    prob = model.predict(X_test, verbose=0).flatten()
    pred = (prob > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    metrics = {
        "accuracy":    accuracy_score(y_test, pred),
        "sensitivity": recall_score(y_test, pred, pos_label=1, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "auc":         roc_auc_score(y_test, prob),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }
    return metrics


def print_metrics(metrics: dict, threshold: float) -> None:
    print(f"\n{'='*50}")
    print(f"  EVALUATION RESULTS  (threshold = {threshold})")
    print(f"{'='*50}")
    print(f"  Accuracy     : {metrics['accuracy']*100:.2f}%")
    print(f"  Sensitivity  : {metrics['sensitivity']*100:.2f}%")
    print(f"  Specificity  : {metrics['specificity']*100:.2f}%")
    print(f"  AUC-ROC      : {metrics['auc']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TP={metrics['TP']}  FP={metrics['FP']}")
    print(f"    FN={metrics['FN']}  TN={metrics['TN']}")
    print(f"{'='*50}\n")


def plot_training_curves(history, save_path: str = None) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["loss"],         label="Train")
    ax1.plot(history.history["val_loss"],      label="Validation", linestyle="--")
    ax1.set_title("Binary Cross-Entropy Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(history.history["accuracy"],     label="Train")
    ax2.plot(history.history["val_accuracy"], label="Validation", linestyle="--")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved → {save_path}")
    plt.show()


def plot_confusion_matrix(metrics: dict, save_path: str = None) -> None:
    cm = np.array([
        [metrics["TN"], metrics["FP"]],
        [metrics["FN"], metrics["TP"]],
    ])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Predicted Non-Seizure", "Predicted Seizure"],
                yticklabels=["Actual Non-Seizure",    "Actual Seizure"])
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── 1. Preprocessing ───────────────────────────────────────
    print("\n[1/3] Preprocessing dataset...")
    pipeline = build_pipeline(args.data)

    X_train      = pipeline["X_train"]
    X_test       = pipeline["X_test"]
    y_train      = pipeline["y_train"]
    y_test       = pipeline["y_test"]
    class_weight = pipeline["class_weight"]

    # ── 2. Build + train model ─────────────────────────────────
    print("\n[2/3] Building and training LSTM model...")
    model = build_lstm_model(input_shape=(4, 1))
    model.summary()

    history = model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch,
        validation_data=(X_test, y_test),
        class_weight=class_weight,
        verbose=1,
    )

    # ── 3. Evaluate ────────────────────────────────────────────
    print("\n[3/3] Evaluating on test set...")
    metrics = evaluate(model, X_test, y_test, threshold=args.threshold)
    print_metrics(metrics, threshold=args.threshold)
    print(classification_report(
        y_test,
        (model.predict(X_test, verbose=0).flatten() > args.threshold).astype(int),
        target_names=["Non-Seizure", "Seizure"],
    ))

    # ── Save model ─────────────────────────────────────────────
    if not args.no_save:
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        model.save(args.save)
        print(f"Model saved → {args.save}")

    # ── Plots ──────────────────────────────────────────────────
    plot_training_curves(history, save_path="models/training_curves.png")
    plot_confusion_matrix(metrics, save_path="models/confusion_matrix.png")


if __name__ == "__main__":
    main()
