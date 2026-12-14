"""Metrics and plots shared by all models (classical and neural)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)

from .utils import CLASS_NAMES  # noqa: E402


# ---------------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p),
            "macro_recall": float(r), "macro_f1": float(f), "weighted_f1": float(fw)}


def per_class_report(y_true, y_pred, class_names=CLASS_NAMES) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    return pd.DataFrame({"class": class_names, "precision": p, "recall": r, "f1": f, "support": s})


def cross_entropy_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits - logits.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y)), y].mean())


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def top_confusions(cm: np.ndarray, class_names=CLASS_NAMES, k: int = 10) -> pd.DataFrame:
    """Largest off-diagonal cells (true -> predicted)."""
    rows = []
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i, j] > 0:
                rows.append({"true_class": class_names[i], "predicted_class": class_names[j],
                             "count": int(cm[i, j]),
                             "share_of_true_class": float(cm[i, j] / cm[i].sum())})
    df = pd.DataFrame(rows, columns=["true_class", "predicted_class", "count", "share_of_true_class"])
    if df.empty:
        return df
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)


# ------------------------------------------------------------------------ plots
def plot_confusion_matrix(y_true, y_pred, path, title, class_names=CLASS_NAMES):
    """Side-by-side raw counts and row-normalised (= per-class recall)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0], cbar=False,
                xticklabels=class_names, yticklabels=class_names)
    axes[0].set_title("Counts")
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", ax=axes[1], cbar=False,
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
    axes[1].set_title("Row-normalised (recall per true class)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=60)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return cm


def plot_misclassified(x_img, y_true, y_pred, probs, path, n=25, seed=0, class_names=CLASS_NAMES):
    """Grid of misclassified images; the most confident mistakes are shown first."""
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return
    if probs is not None:
        conf = probs[wrong, y_pred[wrong]]
        wrong = wrong[np.argsort(-conf)]
    else:
        wrong = np.random.default_rng(seed).permutation(wrong)
    wrong = wrong[:n]
    cols = 5
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.6))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        ax.imshow(x_img[i], cmap="gray")
        c = f" ({probs[i, y_pred[i]]:.2f})" if probs is not None else ""
        ax.set_title(f"true: {class_names[y_true[i]]}\npred: {class_names[y_pred[i]]}{c}", fontsize=8)
    fig.suptitle("Misclassified test images (most confident errors first; confidence in brackets)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pair_examples(x_img, y_true, y_pred, pairs, path, per_pair=8, class_names=CLASS_NAMES):
    """One row of examples for each (true, predicted) confusion pair."""
    fig, axes = plt.subplots(len(pairs), per_pair, figsize=(per_pair * 1.6, len(pairs) * 1.9))
    axes = np.atleast_2d(axes)
    for r, (a, b) in enumerate(pairs):
        idx = np.where((y_true == a) & (y_pred == b))[0][:per_pair]
        for c in range(per_pair):
            axes[r, c].axis("off")
            if c < len(idx):
                axes[r, c].imshow(x_img[idx[c]], cmap="gray")
        axes[r, 0].set_title(f"true {class_names[a]} -> pred {class_names[b]}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_learning_curves(history: dict, path, title):
    """Train vs validation loss and accuracy for one model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(history["loss"]) + 1)
    axes[0].plot(ep, history["loss"], label="train")
    axes[0].plot(ep, history["val_loss"], label="validation")
    axes[0].set(xlabel="epoch", ylabel="loss (Keras-reported)", title="Loss")
    axes[1].plot(ep, history["accuracy"], label="train")
    axes[1].plot(ep, history["val_accuracy"], label="validation")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_learning_curve_grid(histories: dict, path):
    """Small multiples: train/val loss for every experiment."""
    n = len(histories)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.8), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, h) in zip(axes.ravel(), histories.items()):
        ax.axis("on")
        ep = np.arange(1, len(h["loss"]) + 1)
        ax.plot(ep, h["loss"], label="train")
        ax.plot(ep, h["val_loss"], label="val")
        ax.set_title(f"{name}\nbest val acc {max(h['val_accuracy']):.4f}", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle("Learning curves for all experiments (Keras loss incl. any L2 penalty)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_val_accuracy_overlay(histories: dict, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, h in histories.items():
        ax.plot(np.arange(1, len(h["val_accuracy"]) + 1), h["val_accuracy"], label=name, lw=1.2)
    ax.set(xlabel="epoch", ylabel="validation accuracy", title="Validation accuracy, all experiments")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, path, value_col="test_accuracy"):
    d = df.sort_values(value_col)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(d) + 1.5))
    ax.barh(d["model"], d[value_col])
    for y, v in enumerate(d[value_col]):
        ax.text(v + 0.003, y, f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(value_col.replace("_", " "))
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
