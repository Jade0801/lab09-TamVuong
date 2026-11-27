"""Scores, the summary table, the learning curve and the confusion matrix."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from tickets_data import LABELS

METHOD_NAMES = {
    "majority": "Most common label",
    "tfidf": "TF-IDF + logistic regression",
    "ft_head_only": "DistilBERT, head only",
    "ft_full": "DistilBERT, whole model",
}


def accuracy_and_f1(y_true, y_pred) -> tuple[float, float]:
    """Accuracy and macro F1 (all four labels count equally)."""
    y_true = [str(label) for label in y_true]
    y_pred = [str(label) for label in y_pred]
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return float(acc), float(f1)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and range of validation accuracy over seeds, per method and size."""
    return (
        results.groupby(["method", "n_train"])
        .agg(
            acc_mean=("val_accuracy", "mean"),
            acc_min=("val_accuracy", "min"),
            acc_max=("val_accuracy", "max"),
            f1_mean=("val_macro_f1", "mean"),
            runs=("seed", "count"),
        )
        .reset_index()
    )


def plot_learning_curve(summary: pd.DataFrame, path) -> None:
    """Validation accuracy against training examples; band = range over seeds."""
    plt.switch_backend("Agg")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for method in METHOD_NAMES:
        part = summary[summary["method"] == method].sort_values("n_train")
        if part.empty:
            continue
        ax.plot(
            part["n_train"], part["acc_mean"], marker="o", label=METHOD_NAMES[method]
        )
        ax.fill_between(part["n_train"], part["acc_min"], part["acc_max"], alpha=0.2)
    ax.set_xlabel("Number of training examples")
    ax.set_ylabel("Validation accuracy (mean, band = range over seeds)")
    ax.set_title("Learning curve: fine-tuning against the baselines")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, path, title: str) -> np.ndarray:
    """Save a confusion matrix (rows = true queue, columns = predicted queue)."""
    plt.switch_backend("Agg")
    y_true = [str(label) for label in y_true]
    y_pred = [str(label) for label in y_pred]
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=30, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("True queue")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return matrix
