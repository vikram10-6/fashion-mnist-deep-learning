"""Task 1: exploratory data analysis on the TRAINING split only."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .utils import CLASS_NAMES, save_json  # noqa: E402


def row_hashes(x: np.ndarray) -> np.ndarray:
    """Hash every image so exact duplicates can be found cheaply."""
    flat = np.ascontiguousarray(x.reshape(len(x), -1))
    return np.array([hash(r.tobytes()) for r in flat])


def duplicate_stats(x: np.ndarray, y: np.ndarray) -> dict:
    h = row_hashes(x)
    s = pd.Series(h)
    dup_mask = s.duplicated(keep=False).to_numpy()
    conflicting = 0
    if dup_mask.any():
        g = pd.DataFrame({"h": h[dup_mask], "y": y[dup_mask]}).groupby("h")["y"].nunique()
        conflicting = int((g > 1).sum())
    return {"n_images_in_duplicate_groups": int(dup_mask.sum()),
            "n_duplicate_groups_with_conflicting_labels": conflicting}


def cross_split_duplicates(x_a: np.ndarray, x_b: np.ndarray) -> int:
    """Number of images in x_b that also occur (exactly) in x_a."""
    return int(np.isin(row_hashes(x_b), row_hashes(x_a)).sum())


def data_quality(x: np.ndarray, y: np.ndarray) -> dict:
    flat = x.reshape(len(x), -1)
    ink = (flat > 0).mean(axis=1)
    return {
        "n_images": int(len(x)), "image_shape": list(x.shape[1:]), "dtype": str(x.dtype),
        "pixel_min": int(flat.min()), "pixel_max": int(flat.max()),
        "pixel_mean": float(flat.mean() / 255), "pixel_std": float(flat.std() / 255),
        "share_zero_pixels": float((flat == 0).mean()),
        "n_pixel_positions_always_zero": int((flat.max(axis=0) == 0).sum()),
        "n_nan": int(np.isnan(flat.astype(np.float32)).sum()),
        "n_labels_out_of_range": int(((y < 0) | (y > 9)).sum()),
        "n_images_all_zero": int((flat.max(axis=1) == 0).sum()),
        "ink_coverage_min": float(ink.min()), "ink_coverage_max": float(ink.max()),
        **duplicate_stats(x, y),
    }


def run_eda(x: np.ndarray, y: np.ndarray, y_val: np.ndarray, figures_dir, out_dir, seed: int = 0) -> dict:
    """Produce EDA figures + data_quality.json + class_counts.csv."""
    figures_dir = str(figures_dir)
    counts_train = np.bincount(y, minlength=10)
    counts_val = np.bincount(y_val, minlength=10)
    pd.DataFrame({"class": CLASS_NAMES, "train_count": counts_train, "val_count": counts_val}) \
        .to_csv(f"{out_dir}/class_counts.csv", index=False)

    # 1 class distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=CLASS_NAMES, y=counts_train, ax=ax, color="steelblue")
    ax.set(ylabel="training images", title="Class distribution (training split)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{figures_dir}/eda_class_distribution.png", dpi=130); plt.close(fig)

    # 2 sample grid: 8 random examples per class
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(10, 8, figsize=(9, 12))
    for c in range(10):
        idx = rng.choice(np.where(y == c)[0], 8, replace=False)
        for j, i in enumerate(idx):
            axes[c, j].imshow(x[i], cmap="gray"); axes[c, j].axis("off")
        axes[c, 0].set_title(CLASS_NAMES[c], fontsize=8, loc="left")
    fig.suptitle("Random examples per class (training split)")
    fig.tight_layout(); fig.savefig(f"{figures_dir}/eda_sample_images.png", dpi=110); plt.close(fig)

    # 3 pixel value histogram + one image as numbers' heatmap
    flat = x.reshape(len(x), -1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(flat.ravel()[::7], bins=64, color="slategray", log=True)
    axes[0].set(xlabel="pixel value (0-255)", ylabel="count (log)", title="Pixel intensity histogram")
    axes[1].imshow(x[0], cmap="gray"); axes[1].set_title(f"One image as 28x28 uint8 grid\n({CLASS_NAMES[y[0]]})")
    axes[1].axis("off")
    fig.tight_layout(); fig.savefig(f"{figures_dir}/eda_pixel_values.png", dpi=130); plt.close(fig)

    # 4 mean image per class
    means = np.stack([x[y == c].mean(axis=0) for c in range(10)])
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for c, ax in enumerate(axes.ravel()):
        ax.imshow(means[c], cmap="gray"); ax.set_title(CLASS_NAMES[c], fontsize=9); ax.axis("off")
    fig.suptitle("Mean image per class")
    fig.tight_layout(); fig.savefig(f"{figures_dir}/eda_mean_images.png", dpi=130); plt.close(fig)

    # 5 cosine similarity of class-mean images -> which categories look alike
    mf = means.reshape(10, -1)
    mf = mf / np.linalg.norm(mf, axis=1, keepdims=True)
    sim = mf @ mf.T
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(sim, annot=True, fmt=".2f", cmap="viridis", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title("Cosine similarity between class-mean images")
    fig.tight_layout(); fig.savefig(f"{figures_dir}/eda_class_similarity.png", dpi=130); plt.close(fig)
    off = [(CLASS_NAMES[i], CLASS_NAMES[j], float(sim[i, j])) for i in range(10) for j in range(i + 1, 10)]
    off.sort(key=lambda t: -t[2])

    # 6 ink coverage per class (proxy for 'how much of the frame the product fills')
    ink = (flat > 0).mean(axis=1)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(x=np.array(CLASS_NAMES)[y], y=ink, ax=ax, order=CLASS_NAMES, color="lightsteelblue")
    ax.set(ylabel="share of non-zero pixels", title="Ink coverage by class"); ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{figures_dir}/eda_ink_coverage.png", dpi=130); plt.close(fig)

    dq = data_quality(x, y)
    dq["most_similar_class_pairs_by_mean_image_cosine"] = [list(t) for t in off[:5]]
    save_json(dq, f"{out_dir}/data_quality.json")
    return dq
