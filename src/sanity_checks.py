"""Task 3: sanity checks and pipeline verification.

Every check returns a dict with: check, expected, observed, status (PASS/WARN/FAIL)
and details. Status thresholds are heuristics documented next to each check.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import cross_entropy_from_logits  # noqa: E402
from .models import ExperimentConfig, build_mlp, no_regularisation  # noqa: E402
from .train import train_model  # noqa: E402
from .utils import N_CLASSES, SEED  # noqa: E402


def expected_initial_loss(n_classes: int = N_CLASSES) -> float:
    """Uniform prediction over C classes -> cross-entropy = ln(C)."""
    return float(np.log(n_classes))


# 1 ------------------------------------------------------------ initial loss
def check_initial_loss(cfg: ExperimentConfig, X, y, seed: int = SEED, n: int = 5000) -> list[dict]:
    """Observed initial CE (before any update) vs ln(10), for two final-layer inits.

    Threshold: PASS if |observed - ln(10)| < 0.25 (heuristic, see REPORT.md).
    """
    from dataclasses import replace

    exp = expected_initial_loss()
    out = []
    for init in ("glorot", "small"):
        c = replace(no_regularisation(cfg), final_init=init)
        model = build_mlp(c, X.shape[1], seed=seed)
        logits = model.predict(X[:n], batch_size=1024, verbose=0)
        obs = cross_entropy_from_logits(logits, y[:n])
        out.append({
            "check": f"initial loss ({init} final-layer init)",
            "expected": exp, "observed": obs,
            "status": "PASS" if abs(obs - exp) < 0.25 else "WARN",
            "details": f"|obs-exp|={abs(obs - exp):.3f}",
        })
    return out


# 2 ----------------------------------------------------------- gradient flow
def check_gradient_flow(cfg: ExperimentConfig, X, y, fig_path, seed: int = SEED,
                        batch: int = 256, lr: float = 0.01) -> dict:
    """Gradient norm of every trainable variable + one manual SGD step must lower the loss."""
    import tensorflow as tf
    from tensorflow import keras

    model = build_mlp(no_regularisation(cfg), X.shape[1], seed=seed)
    xb, yb = tf.constant(X[:batch]), tf.constant(y[:batch])
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    with tf.GradientTape() as tape:
        loss_before = loss_fn(yb, model(xb, training=True))
    grads = tape.gradient(loss_before, model.trainable_variables)
    names = [v.path if hasattr(v, "path") else v.name for v in model.trainable_variables]
    norms = [float(tf.norm(g)) if g is not None else 0.0 for g in grads]
    finite = all(np.isfinite(n) for n in norms)
    nonzero = all(n > 0 for n in norms)

    for v, g in zip(model.trainable_variables, grads):
        v.assign_sub(lr * g)
    loss_after = loss_fn(yb, model(xb, training=True))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(norms)), np.log10(np.maximum(norms, 1e-12)))
    ax.set_xticks(range(len(norms)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set(ylabel="log10 gradient L2 norm", title="Gradient norm per trainable variable (initial weights)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(fig_path, dpi=130); plt.close(fig)

    ok = finite and nonzero and float(loss_after) < float(loss_before)
    return {
        "check": "gradient flow + one SGD step",
        "expected": "all gradients finite and non-zero; loss decreases after one small step",
        "observed": f"min/max grad norm = {min(norms):.2e}/{max(norms):.2e}; "
                    f"loss {float(loss_before):.4f} -> {float(loss_after):.4f}",
        "status": "PASS" if ok else "FAIL",
        "details": dict(zip(names, norms)),
    }


# 3 ------------------------------------------------------- can the model learn?
def check_learning(cfg: ExperimentConfig, X_tr, y_tr, X_val, y_val, seed: int = SEED,
                   epochs: int = 3) -> dict:
    """After a few epochs the loss must be clearly below ln(C) and val accuracy >> chance."""
    _, hist, row = train_model(no_regularisation(cfg), X_tr, y_tr, X_val, y_val, seed, max_epochs=epochs)
    exp = expected_initial_loss()
    ok = hist["loss"][-1] < 0.8 * exp and row["val_accuracy"] > 3.0 / N_CLASSES
    return {
        "check": f"model learns ({epochs} epochs on the full training split)",
        "expected": f"train loss well below ln(10)={exp:.3f}; val accuracy >> 10 % (chance)",
        "observed": f"train loss {hist['loss'][0]:.3f} -> {hist['loss'][-1]:.3f}; val acc {row['val_accuracy']:.4f}",
        "status": "PASS" if ok else "FAIL",
        "details": "",
    }


# 4 -------------------------------------------------- tiny-subset overfitting
def check_overfit_small_batch(cfg: ExperimentConfig, X, y, fig_path, n_list=(8, 16),
                              seed: int = SEED, epochs: int = 500) -> list[dict]:
    """Memorise 8 and 16 samples with all regularisation disabled.

    PASS if train accuracy == 1.0 and final loss < 0.05.
    """
    from tensorflow import keras

    rng = np.random.default_rng(seed)
    results, curves = [], {}
    for n in n_list:
        idx = rng.choice(len(X), n, replace=False)
        xs, ys = X[idx], y[idx]
        c = no_regularisation(cfg)
        model = build_mlp(c, X.shape[1], seed=seed)
        hist = model.fit(xs, ys, batch_size=n, epochs=epochs, shuffle=False, verbose=0)
        loss_curve = [float(v) for v in hist.history["loss"]]
        acc = float((model.predict(xs, verbose=0).argmax(1) == ys).mean())
        first_perfect = next((i + 1 for i, v in enumerate(
            hist.history.get("accuracy", hist.history.get("sparse_categorical_accuracy", []))) if v >= 1.0), None)
        curves[n] = loss_curve
        ok = acc == 1.0 and loss_curve[-1] < 0.05
        results.append({
            "check": f"overfit {n} samples (no regularisation)",
            "expected": "train accuracy 100 %, loss -> ~0",
            "observed": f"train acc {acc:.3f}; loss {loss_curve[0]:.3f} -> {loss_curve[-1]:.4f}; "
                        f"first epoch with 100 % acc: {first_perfect}",
            "status": "PASS" if ok else "FAIL",
            "details": "",
        })
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, c in curves.items():
        ax.plot(range(1, len(c) + 1), c, label=f"{n} samples")
    ax.set(xlabel="epoch (= 1 full-batch step)", ylabel="training loss", yscale="log",
           title="Small-batch overfitting experiment")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_path, dpi=130); plt.close(fig)
    return results


# 5 ----------------------------------------------------------- label shuffling
def check_label_shuffle(cfg: ExperimentConfig, X_tr, y_tr, X_val, y_val, seed: int = SEED,
                        n: int = 10000, epochs: int = 5) -> dict:
    """Train on randomly permuted labels: validation accuracy must stay near chance.

    A model that still scores well here would indicate leakage or a bug.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_tr), min(n, len(X_tr)), replace=False)
    y_shuf = rng.permutation(y_tr[idx])
    _, _, row = train_model(no_regularisation(cfg), X_tr[idx], y_shuf, X_val, y_val, seed, max_epochs=epochs)
    return {
        "check": "label-shuffle control",
        "expected": "validation accuracy ~ chance (10 %)",
        "observed": f"val acc {row['val_accuracy']:.4f} (train acc {row['train_accuracy']:.4f})",
        "status": "PASS" if row["val_accuracy"] < 0.15 else "FAIL",
        "details": "",
    }


# 6 ------------------------------------------------------ preprocessing / leakage
def check_preprocessing_and_split(splits, prep) -> list[dict]:
    """Preprocessor fitted on training split only; splits disjoint; test still locked."""
    tr_mean = float((splits.x_train.reshape(len(splits.x_train), -1) / 255.0).mean(dtype=np.float64))
    pool = np.concatenate([splits.x_train, splits.x_val])
    pool_mean = float((pool.reshape(len(pool), -1) / 255.0).mean(dtype=np.float64))
    overlap = len(set(splits.train_idx.tolist()) & set(splits.val_idx.tolist()))
    return [
        {"check": "preprocessor fitted on training split only",
         "expected": f"fit size == {len(splits.x_train)} (training images)",
         "observed": f"fit size {prep.n_fit_}; fitted mean {prep.mean_:.6f} vs train mean {tr_mean:.6f} "
                     f"(train+val mean would be {pool_mean:.6f})",
         "status": "PASS" if prep.n_fit_ == len(splits.x_train) and abs(prep.mean_ - tr_mean) < 1e-6 else "FAIL",
         "details": prep.state()},
        {"check": "train / validation index overlap",
         "expected": "0", "observed": str(overlap), "status": "PASS" if overlap == 0 else "FAIL", "details": ""},
        {"check": "official test set untouched during development",
         "expected": "locked; 0 reads before model selection",
         "observed": f"unlocked={splits.test_unlocked}; log={splits.test_access_log}",
         "status": "PASS" if not splits.test_unlocked and not splits.test_access_log else "FAIL",
         "details": ""},
    ]
