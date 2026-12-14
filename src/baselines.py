"""Task 2: dummy baselines and classical ML models (same data for all)."""
from __future__ import annotations

import warnings

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .evaluation import classification_metrics
from .utils import SEED, Timer

LR_MAX_ITER = 200


def build_baselines(seed: int = SEED, n_trees: int = 100) -> dict:
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Dummy (stratified random)": DummyClassifier(strategy="stratified", random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=LR_MAX_ITER, C=1.0),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_trees, n_jobs=-1, random_state=seed),
    }


def run_baselines(X_train, y_train, X_val, y_val, seed: int = SEED, n_trees: int = 100):
    """Fit every baseline on the training split, score on the validation split.

    Returns (DataFrame of validation results, dict of fitted models).
    """
    models, rows = build_baselines(seed, n_trees), []
    for name, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Timer() as t_fit:
                model.fit(X_train, y_train)
        with Timer() as t_pred:
            y_pred = model.predict(X_val)
        m = classification_metrics(y_val, y_pred)
        note = ""
        if name == "Logistic Regression":
            converged = int(model.n_iter_.max()) < LR_MAX_ITER
            note = "converged" if converged else f"NOT converged in {LR_MAX_ITER} iterations"
        elif any("onverge" in str(w.message) for w in caught):
            note = "convergence warning"
        rows.append({
            "model": name,
            "val_accuracy": m["accuracy"], "val_macro_precision": m["macro_precision"],
            "val_macro_recall": m["macro_recall"], "val_macro_f1": m["macro_f1"],
            "train_time_s": t_fit.elapsed, "val_predict_time_s": t_pred.elapsed,
            "note": note,
        })
        print(f"[baseline] {name}: val_acc={m['accuracy']:.4f} fit={t_fit.elapsed:.1f}s {note}")
    return pd.DataFrame(rows), models
