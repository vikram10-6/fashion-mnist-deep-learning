"""Training loop, experiment runner and model selection (Task 4)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .evaluation import cross_entropy_from_logits
from .models import ExperimentConfig, build_mlp
from .utils import SEED, Timer, save_json


def _normalise_history(h: dict) -> dict:
    """Make history keys uniform across Keras versions."""
    out = {}
    for k, v in h.items():
        key = k
        if "acc" in k and not k.startswith("val_"):
            key = "accuracy"
        elif "acc" in k:
            key = "val_accuracy"
        out[key] = [float(x) for x in v]
    return out


def train_model(cfg: ExperimentConfig, X_train, y_train, X_val, y_val, seed: int = SEED,
                max_epochs: int | None = None, verbose: int = 0):
    """Train one configuration. Returns (model, history, summary row)."""
    from tensorflow import keras

    epochs = max_epochs or cfg.epochs
    if max_epochs:
        cfg = _with_epochs(cfg, epochs)
    steps = int(np.ceil(len(X_train) / cfg.batch_size))
    model = build_mlp(cfg, X_train.shape[1], seed=seed, steps_per_epoch=steps)

    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience,
                                               restore_best_weights=True)]
    if cfg.lr_schedule == "plateau":
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                           patience=2, min_lr=1e-6))
    with Timer() as t_fit:
        hist = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                         batch_size=cfg.batch_size, callbacks=callbacks, shuffle=True,
                         verbose=verbose)
    history = _normalise_history(hist.history)

    # Final numbers are computed from logits (pure cross-entropy, NO L2 penalty) so that
    # all experiments are comparable; Keras-reported losses include the L2 term.
    with Timer() as t_pred:
        val_logits = model.predict(X_val, batch_size=1024, verbose=0)
    tr_logits = model.predict(X_train, batch_size=1024, verbose=0)
    val_acc = float((val_logits.argmax(1) == y_val).mean())
    tr_acc = float((tr_logits.argmax(1) == y_train).mean())
    row = {
        "experiment": cfg.name, "seed": seed,
        "val_accuracy": val_acc, "val_loss_ce": cross_entropy_from_logits(val_logits, y_val),
        "train_accuracy": tr_acc, "train_loss_ce": cross_entropy_from_logits(tr_logits, y_train),
        "generalisation_gap": tr_acc - val_acc,
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"]) + 1),
        "params": int(model.count_params()),
        "train_time_s": t_fit.elapsed, "val_predict_time_s": t_pred.elapsed,
    }
    return model, history, row


def _with_epochs(cfg: ExperimentConfig, epochs: int) -> ExperimentConfig:
    from dataclasses import replace
    return replace(cfg, epochs=epochs)


def run_experiments(configs, X_train, y_train, X_val, y_val, hist_dir, seed: int = SEED,
                    max_epochs: int | None = None, prior_rows: list | None = None,
                    prior_histories: dict | None = None):
    """Run a list of configs sequentially. Returns (DataFrame, histories, models)."""
    rows, histories, models = list(prior_rows or []), dict(prior_histories or {}), {}
    for cfg in configs:
        print(f"[experiment] {cfg.name} ...", flush=True)
        model, hist, row = train_model(cfg, X_train, y_train, X_val, y_val, seed, max_epochs)
        row.update({"change": cfg.change, "why": cfg.why, "expected": cfg.expected,
                    "reference": cfg.reference})
        rows.append(row)
        histories[cfg.name] = hist
        models[cfg.name] = model
        save_json(hist, f"{hist_dir}/{cfg.name}.json")
        print(f"    val_acc={row['val_accuracy']:.4f} gap={row['generalisation_gap']:.4f} "
              f"epochs={row['epochs_run']} time={row['train_time_s']:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    # Actual outcome relative to each experiment's reference
    acc = df.set_index("experiment")["val_accuracy"]
    gap = df.set_index("experiment")["generalisation_gap"]
    outcomes = []
    for _, r in df.iterrows():
        if r["reference"] and r["reference"] in acc.index:
            outcomes.append(f"val acc {r['val_accuracy']:.4f} "
                            f"({r['val_accuracy'] - acc[r['reference']]:+.4f} vs {r['reference']}); "
                            f"gap {r['generalisation_gap']:.4f} "
                            f"({r['generalisation_gap'] - gap[r['reference']]:+.4f})")
        else:
            outcomes.append(f"val acc {r['val_accuracy']:.4f} (reference run)")
    df["actual_outcome"] = outcomes
    return df, histories, models


def select_best(df: pd.DataFrame) -> str:
    """Model selection rule: highest validation accuracy; ties -> fewer parameters."""
    d = df.sort_values(["val_accuracy", "params"], ascending=[False, True])
    return str(d.iloc[0]["experiment"])


def seed_study(cfg: ExperimentConfig, X_train, y_train, X_val, y_val, seeds=(1, 2, 3),
               max_epochs: int | None = None) -> pd.DataFrame:
    """Re-train the selected config with different seeds (validation only)."""
    rows = []
    for s in seeds:
        _, _, row = train_model(cfg, X_train, y_train, X_val, y_val, seed=s, max_epochs=max_epochs)
        rows.append({"seed": s, "val_accuracy": row["val_accuracy"], "epochs_run": row["epochs_run"]})
        print(f"[seed study] seed={s} val_acc={row['val_accuracy']:.4f}", flush=True)
    return pd.DataFrame(rows)


def time_inference(model, X, repeats: int = 3) -> float:
    """Median wall-clock seconds to predict all of X."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X, batch_size=1024, verbose=0)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))
