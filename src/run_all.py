"""End-to-end pipeline.  Usage (from the repository root):

    python -m src.run_all                      # full run on Fashion-MNIST
    python -m src.run_all --smoke              # ~1-2 min plumbing test on SYNTHETIC data
    python -m src.run_all --skip-nn            # classical part only (no TensorFlow needed)

The notebook calls the same `step_*` functions one by one.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, eda, evaluation
from .data_loader import Preprocessor, load_raw, make_splits
from .utils import (CLASS_NAMES, SEED, Timer, environment_info, output_dirs, save_json,
                    set_global_seed, tf_available)


class Ctx:
    """Mutable container passed between pipeline steps."""

    def __init__(self, source="auto", data_dir="data", out_dir="outputs", seed=SEED,
                 smoke=False, skip_nn=False, max_epochs=None, n_trees=100, seeds=(1, 2, 3)):
        self.source, self.data_dir, self.seed = source, data_dir, seed
        self.smoke, self.skip_nn, self.max_epochs = smoke, skip_nn, max_epochs
        self.n_trees, self.seeds = n_trees, seeds
        self.dirs = output_dirs(out_dir)
        self.out = self.dirs["root"]
        self.fig = self.dirs["figures"]
        self.sanity = []


def make_ctx(**kw) -> Ctx:
    ctx = Ctx(**kw)
    if ctx.smoke:
        ctx.source = "synthetic"
        ctx.max_epochs = ctx.max_epochs or 2
        ctx.n_trees = 20
        ctx.seeds = (1,)
    set_global_seed(ctx.seed)
    save_json(environment_info(), ctx.out / "environment.json")
    return ctx


# ------------------------------------------------------------------ steps 1-3
def step_load_and_split(ctx: Ctx):
    raw = load_raw(ctx.source, ctx.data_dir)
    ctx.raw_source = raw.source
    val_size = 600 if ctx.smoke else 6000
    ctx.splits = make_splits(raw, val_size=val_size, seed=ctx.seed)
    np.savez_compressed(ctx.out / "split_indices.npz", train_idx=ctx.splits.train_idx.astype(np.int32),
                        val_idx=ctx.splits.val_idx.astype(np.int32))
    print(f"Data source: {raw.source}")
    print(f"train {ctx.splits.x_train.shape} | val {ctx.splits.x_val.shape} | test LOCKED")
    if ctx.smoke:
        (ctx.out / "SMOKE_TEST_SYNTHETIC_DATA.txt").write_text(
            "These outputs come from SYNTHETIC data and exist only to test the code. "
            "They are NOT Fashion-MNIST results.\n")
    return ctx


def step_eda(ctx: Ctx):
    s = ctx.splits
    ctx.data_quality = eda.run_eda(s.x_train, s.y_train, s.y_val, ctx.fig, ctx.out)
    return ctx.data_quality


def step_preprocess(ctx: Ctx):
    s = ctx.splits
    ctx.prep = Preprocessor().fit(s.x_train)  # TRAIN ONLY
    ctx.X_train, ctx.y_train = ctx.prep.transform(s.x_train), s.y_train
    ctx.X_val, ctx.y_val = ctx.prep.transform(s.x_val), s.y_val
    save_json(ctx.prep.state(), ctx.out / "preprocessor_state.json")
    return ctx.prep.state()


# --------------------------------------------------------------------- step 4
def step_baselines(ctx: Ctx):
    df, models = baselines.run_baselines(ctx.X_train, ctx.y_train, ctx.X_val, ctx.y_val,
                                         ctx.seed, ctx.n_trees)
    df.to_csv(ctx.out / "baselines_val.csv", index=False)
    ctx.baseline_df, ctx.baseline_models = df, models
    return df


# --------------------------------------------------------------------- step 5
def step_sanity(ctx: Ctx):
    from . import sanity_checks as sc
    from .models import stage1_experiments

    ref_cfg = next(c for c in stage1_experiments() if c.name == "E02_mlp_256_128")
    checks = sc.check_preprocessing_and_split(ctx.splits, ctx.prep)
    checks += sc.check_initial_loss(ref_cfg, ctx.X_train, ctx.y_train, ctx.seed)
    checks.append(sc.check_gradient_flow(ref_cfg, ctx.X_train, ctx.y_train,
                                         ctx.fig / "sanity_gradient_norms.png", ctx.seed))
    checks += sc.check_overfit_small_batch(ref_cfg, ctx.X_train, ctx.y_train,
                                           ctx.fig / "sanity_overfit_small_batch.png", seed=ctx.seed,
                                           epochs=200 if ctx.smoke else 500)
    checks.append(sc.check_label_shuffle(ref_cfg, ctx.X_train, ctx.y_train, ctx.X_val, ctx.y_val, ctx.seed,
                                         n=2000 if ctx.smoke else 10000))
    checks.append(sc.check_learning(ref_cfg, ctx.X_train, ctx.y_train, ctx.X_val, ctx.y_val, ctx.seed))
    ctx.sanity = checks
    save_json(checks, ctx.out / "sanity_checks.json")
    for c in checks:
        print(f"[sanity] {c['status']:4s} {c['check']}: {c['observed']}")
    return checks


# --------------------------------------------------------------------- step 6
def step_experiments(ctx: Ctx):
    from .models import stage1_experiments, stage2_experiments
    from .train import run_experiments, select_best

    configs = stage1_experiments()
    if ctx.smoke:
        configs = configs[:4]
    df1, hist1, models1 = run_experiments(configs, ctx.X_train, ctx.y_train, ctx.X_val, ctx.y_val,
                                          ctx.dirs["histories"], ctx.seed, ctx.max_epochs)
    best1 = select_best(df1)
    best1_cfg = next(c for c in configs if c.name == best1)
    print(f"[selection] best stage-1 config: {best1}")
    stage2 = stage2_experiments(best1_cfg)
    rows1 = df1.drop(columns=["actual_outcome"]).to_dict("records")
    df, hist, models2 = run_experiments(stage2, ctx.X_train, ctx.y_train, ctx.X_val, ctx.y_val,
                                        ctx.dirs["histories"], ctx.seed, ctx.max_epochs,
                                        prior_rows=rows1, prior_histories=hist1)
    ctx.exp_df, ctx.histories = df, hist
    ctx.models = {**models1, **models2}
    ctx.all_configs = {c.name: c for c in configs + stage2}
    ctx.best_name = select_best(df)
    ctx.best_cfg = ctx.all_configs[ctx.best_name]
    df.to_csv(ctx.out / "experiments.csv", index=False)
    save_json({"selected": ctx.best_name, "rule": "highest validation accuracy; ties -> fewer parameters",
               "config": ctx.best_cfg.__dict__}, ctx.out / "selection.json")
    evaluation.plot_learning_curve_grid(hist, ctx.fig / "learning_curves_all_experiments.png")
    evaluation.plot_val_accuracy_overlay(hist, ctx.fig / "val_accuracy_overlay.png")
    evaluation.plot_learning_curves(hist[ctx.best_name], ctx.fig / "learning_curves_final_model.png",
                                    f"Selected model: {ctx.best_name}")
    print(f"[selection] FINAL selected model (validation only): {ctx.best_name}")
    return df


def step_seed_study(ctx: Ctx):
    from .train import seed_study

    df = seed_study(ctx.best_cfg, ctx.X_train, ctx.y_train, ctx.X_val, ctx.y_val,
                    seeds=ctx.seeds, max_epochs=ctx.max_epochs)
    df.to_csv(ctx.out / "seed_study.csv", index=False)
    return df


# --------------------------------------------------------------------- step 7
def step_final_eval(ctx: Ctx):
    """Unlock the test set and evaluate everything exactly once."""
    s = ctx.splits
    s.unlock_test("model selection finished; final evaluation")
    x_test_img, y_test = s.get_test("final evaluation of all models")
    X_test = ctx.prep.transform(x_test_img)
    ctx.x_test_img, ctx.y_test, ctx.X_test = x_test_img, y_test, X_test

    metrics_rows, comp_rows = [], []
    val_df = ctx.baseline_df.set_index("model")
    preds = {}
    for name, model in ctx.baseline_models.items():
        with Timer() as t:
            y_pred = model.predict(X_test)
        m = evaluation.classification_metrics(y_test, y_pred)
        preds[name] = y_pred
        size_mb = len(pickle.dumps(model)) / 1e6
        metrics_rows.append({"model": name, "split": "validation",
                             **{k: val_df.loc[name, f"val_{k}"] if f"val_{k}" in val_df.columns else np.nan
                                for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}})
        metrics_rows.append({"model": name, "split": "test", **m})
        comp_rows.append({"model": name, "type": "baseline" if name.startswith("Dummy") else "classical ML",
                          "params": np.nan, "val_accuracy": val_df.loc[name, "val_accuracy"],
                          "test_accuracy": m["accuracy"], "test_macro_precision": m["macro_precision"],
                          "test_macro_recall": m["macro_recall"], "test_macro_f1": m["macro_f1"],
                          "train_time_s": val_df.loc[name, "train_time_s"],
                          "test_predict_time_s": t.elapsed, "model_size_mb": size_mb})

    if not ctx.skip_nn:
        from .train import time_inference

        model = ctx.models[ctx.best_name]
        logits = model.predict(X_test, batch_size=1024, verbose=0)
        probs = evaluation.softmax(logits)
        y_pred = probs.argmax(1)
        ctx.nn_pred, ctx.nn_probs = y_pred, probs
        m = evaluation.classification_metrics(y_test, y_pred)
        row = ctx.exp_df.set_index("experiment").loc[ctx.best_name]
        nn_name = f"MLP (selected: {ctx.best_name})"
        ctx.nn_name = nn_name
        preds[nn_name] = y_pred
        total_search = float(ctx.exp_df["train_time_s"].sum())
        metrics_rows.append({"model": nn_name, "split": "validation", "accuracy": row["val_accuracy"],
                             "macro_precision": np.nan, "macro_recall": np.nan, "macro_f1": np.nan})
        metrics_rows.append({"model": nn_name, "split": "test", **m})
        comp_rows.append({"model": nn_name, "type": "neural network", "params": int(row["params"]),
                          "val_accuracy": row["val_accuracy"], "test_accuracy": m["accuracy"],
                          "test_macro_precision": m["macro_precision"], "test_macro_recall": m["macro_recall"],
                          "test_macro_f1": m["macro_f1"], "train_time_s": row["train_time_s"],
                          "test_predict_time_s": time_inference(model, X_test),
                          "model_size_mb": row["params"] * 4 / 1e6})
        save_json({"total_experiment_search_time_s": total_search,
                   "n_experiments": int(len(ctx.exp_df))}, ctx.out / "search_cost.json")

    metrics = pd.DataFrame(metrics_rows)
    comp = pd.DataFrame(comp_rows)
    metrics.to_csv(ctx.out / "metrics.csv", index=False)
    comp.to_csv(ctx.out / "model_comparison.csv", index=False)
    evaluation.plot_model_comparison(comp, ctx.fig / "model_comparison_test.png")
    ctx.metrics, ctx.comp, ctx.test_preds = metrics, comp, preds

    # confusion matrix for NN and for the best classical model (chosen on VALIDATION accuracy)
    classical = ctx.baseline_df[~ctx.baseline_df["model"].str.startswith("Dummy")]
    ctx.best_classical = classical.sort_values("val_accuracy", ascending=False).iloc[0]["model"]
    evaluation.plot_confusion_matrix(y_test, preds[ctx.best_classical],
                                     ctx.fig / "confusion_matrix_best_classical_test.png",
                                     f"{ctx.best_classical} - test set")
    # Leakage audit (done only now so that the test set stays untouched during development)
    pool = np.concatenate([s.x_train, s.x_val])
    audit = {"exact_duplicates_of_test_images_in_train_val": eda.cross_split_duplicates(pool, x_test_img),
             "test_class_counts": np.bincount(y_test, minlength=10).tolist(),
             "test_access_log": s.test_access_log}
    save_json(audit, ctx.out / "test_audit.json")
    print(comp[["model", "val_accuracy", "test_accuracy", "test_macro_f1"]].to_string(index=False))
    return comp


# --------------------------------------------------------------------- step 8
def step_error_analysis(ctx: Ctx):
    if ctx.skip_nn:
        name, y_pred, probs = ctx.best_classical, ctx.test_preds[ctx.best_classical], None
    else:
        name, y_pred, probs = ctx.nn_name, ctx.nn_pred, ctx.nn_probs
    y = ctx.y_test
    cm = evaluation.plot_confusion_matrix(y, y_pred, ctx.fig / "confusion_matrix_nn_test.png",
                                          f"{name} - test set")
    pc = evaluation.per_class_report(y, y_pred)
    pc.to_csv(ctx.out / "per_class_test.csv", index=False)
    top = evaluation.top_confusions(cm, k=10)
    top.to_csv(ctx.out / "top_confusions.csv", index=False)
    evaluation.plot_misclassified(ctx.x_test_img, y, y_pred, probs, ctx.fig / "misclassified_nn_test.png")
    pairs, seen = [], set()
    for _, r in top.iterrows():
        a, b = CLASS_NAMES.index(r["true_class"]), CLASS_NAMES.index(r["predicted_class"])
        if len(pairs) < 4:
            pairs.append((a, b))
    if pairs:
        evaluation.plot_pair_examples(ctx.x_test_img, y, y_pred, pairs, ctx.fig / "confusion_pairs_nn_test.png")
    ctx.error_model_name = name
    return pc, top


# --------------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="auto", choices=["auto", "keras", "idx", "synthetic"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None, help="default: outputs (outputs_smoke with --smoke)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic-data plumbing test")
    ap.add_argument("--skip-nn", action="store_true", help="skip all TensorFlow parts")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--no-report", action="store_true", help="do not fill REPORT.md / PRESENTATION_NOTES.md")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or ("outputs_smoke" if args.smoke else "outputs")
    if not args.skip_nn and not tf_available():
        raise SystemExit("TensorFlow is not installed. `pip install -r requirements.txt` or use --skip-nn.")
    ctx = make_ctx(source=args.source, data_dir=args.data_dir, out_dir=out_dir, seed=args.seed,
                   smoke=args.smoke, skip_nn=args.skip_nn, max_epochs=args.max_epochs)
    if ctx.smoke:
        print("=" * 70 + "\nSMOKE TEST on SYNTHETIC data - results are meaningless.\n" + "=" * 70)

    step_load_and_split(ctx)
    step_eda(ctx)
    step_preprocess(ctx)
    step_baselines(ctx)
    if not ctx.skip_nn:
        step_sanity(ctx)
        step_experiments(ctx)
        step_seed_study(ctx)
    step_final_eval(ctx)
    step_error_analysis(ctx)
    if not (args.no_report or ctx.smoke):
        from .fill_report import fill_all
        fill_all(ctx.out)
    print(f"\nDone. Outputs in {ctx.out}/")


if __name__ == "__main__":
    main()
