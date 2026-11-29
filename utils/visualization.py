"""
Visualization utilities for model performance, evaluation plots, and predictions.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import config


def plot_training_history(history_dict: Dict[str, List[float]], save_dir: Path = config.OUTPUTS_DIR):
    """
    Plots training vs validation accuracy and loss, saving high-resolution figures.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict.get("accuracy", [])) + 1)

    # 1. Accuracy Plot
    plt.figure(figsize=(8, 5))
    if "accuracy" in history_dict:
        plt.plot(epochs, history_dict["accuracy"], "b-o", label="Training Accuracy", linewidth=2)
    if "val_accuracy" in history_dict:
        plt.plot(epochs, history_dict["val_accuracy"], "g-s", label="Validation Accuracy", linewidth=2)
    plt.title("Xception Model: Training vs Validation Accuracy", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_dir / "accuracy.png", dpi=300)
    plt.close()

    # 2. Loss Plot
    plt.figure(figsize=(8, 5))
    if "loss" in history_dict:
        plt.plot(epochs, history_dict["loss"], "r-o", label="Training Loss", linewidth=2)
    if "val_loss" in history_dict:
        plt.plot(epochs, history_dict["val_loss"], "m-s", label="Validation Loss", linewidth=2)
    plt.title("Xception Model: Training vs Validation Loss", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (Categorical Crossentropy)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_dir / "loss.png", dpi=300)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = config.CLASSES,
    save_path: Path = config.CONFUSION_MATRIX_PATH
):
    """
    Generates and saves a clean, annotated confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    display_names = [config.CLASS_LABELS.get(c, c) for c in class_names]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        cbar=True,
        linewidths=0.5,
        linecolor="gray"
    )
    plt.title("Confusion Matrix — Xception Model Evaluation", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=12, labelpad=10)
    plt.ylabel("Ground Truth Class", fontsize=12, labelpad=10)
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def create_prediction_bar_chart(probabilities: Dict[str, float]) -> plt.Figure:
    """
    Creates a stylized horizontal bar chart showing confidence per tumor category.
    """
    categories = list(probabilities.keys())
    scores = [probabilities[c] * 100 for c in categories]
    display_labels = [config.CLASS_LABELS.get(c, c) for c in categories]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    y_positions = np.arange(len(categories))
    
    # Highlight top prediction with vibrant blue, others with muted teal/gray
    max_idx = np.argmax(scores)
    colors = ["#1f77b4" if i == max_idx else "#90caf9" for i in range(len(scores))]

    bars = ax.barh(y_positions, scores, color=colors, height=0.55, edgecolor="none")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(display_labels, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence Percentage (%)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Add score annotations at end of bars
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#0d47a1"
        )

    plt.tight_layout()
    return fig
