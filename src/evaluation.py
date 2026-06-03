"""Precision-recall metrics and threshold optimization."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def find_optimal_threshold(y_true, y_proba, metric: str = "f1", min_recall: float | None = None):
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve returns len(thresholds) = len(precision) - 1
    p = precision[:-1]
    r = recall[:-1]
    t = thresholds

    if metric == "f1":
        scores = 2 * p * r / (p + r + 1e-12)
    elif metric == "precision":
        scores = p
    elif metric == "recall":
        scores = r
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if min_recall is not None:
        valid = r >= min_recall
        if not np.any(valid):
            best_idx = int(np.argmax(r))
        else:
            masked_scores = np.where(valid, scores, -np.inf)
            best_idx = int(np.argmax(masked_scores))
    else:
        best_idx = int(np.argmax(scores))

    return float(t[best_idx]), float(p[best_idx]), float(r[best_idx])


def evaluate_at_threshold(y_true, y_proba, threshold: float):
    y_pred = (y_proba >= threshold).astype(int)
    report = classification_report(y_true, y_pred, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    return y_pred, report, cm


def print_metrics(y_true, y_proba, threshold: float, title: str = "Model"):
    y_pred, report, cm = evaluate_at_threshold(y_true, y_proba, threshold)
    ap = average_precision_score(y_true, y_proba)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = float("nan")

    print(f"\n{'=' * 60}")
    print(f"{title} (threshold={threshold:.4f})")
    print(f"{'=' * 60}")
    print(f"Average Precision (PR-AUC): {ap:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("\nConfusion matrix [TN FP / FN TP]:")
    print(cm)
    print("\nClassification report:")
    print(report)
    return {"ap": ap, "roc_auc": auc, "cm": cm}


def plot_precision_recall(y_true, y_proba, output_path: Path | None = None, title: str = "Precision-Recall"):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, lw=2, label=f"AP = {ap:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        print(f"Saved PR curve: {output_path}")
    return fig
