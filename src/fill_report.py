"""Insert MEASURED results into REPORT.md and PRESENTATION_NOTES.md.

Each result block in those files is delimited by
    <!-- BEGIN:name --> ... <!-- END:name -->
and is replaced by a table generated from the CSV/JSON files in outputs/.
If the source file does not exist the block is left as "NOT EXECUTED".
Nothing here computes or invents numbers: it only formats files written by the pipeline.

    python -m src.fill_report [--out-dir outputs] [--report REPORT.md --notes PRESENTATION_NOTES.md]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .utils import load_json

NOT_RUN = "_NOT EXECUTED - run `python -m src.run_all` to generate this result._"
VERDICT_THRESHOLD_PP = 1.0  # pre-specified before running: NN "justified" if >= 1 pp test-accuracy gain


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def df_to_md(df: pd.DataFrame, cols=None, rename=None) -> str:
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    if rename:
        df = df.rename(columns=rename)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v).replace("|", "/").replace("\n", " ") for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def _csv(out: Path, name: str):
    p = out / name
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None
    return df if len(df) else None


def render_blocks(out: Path) -> dict:
    b: dict[str, str] = {}
    if (out / "data_quality.json").exists():
        dq = load_json(out / "data_quality.json")
        rows = [(k, v) for k, v in dq.items() if not isinstance(v, list) or k == "image_shape"]
        b["data_quality"] = df_to_md(pd.DataFrame(rows, columns=["property", "measured value"]))
        pairs = dq.get("most_similar_class_pairs_by_mean_image_cosine", [])
        if pairs:
            b["similar_pairs"] = df_to_md(pd.DataFrame(pairs, columns=["class A", "class B", "cosine similarity of mean images"]))
    if (df := _csv(out, "class_counts.csv")) is not None:
        b["class_counts"] = df_to_md(df)
    if (df := _csv(out, "baselines_val.csv")) is not None:
        b["baselines"] = df_to_md(df, rename={"val_accuracy": "val acc", "val_macro_precision": "val macro-P",
                                              "val_macro_recall": "val macro-R", "val_macro_f1": "val macro-F1",
                                              "train_time_s": "fit time (s)", "val_predict_time_s": "predict time (s)"})
    if (out / "sanity_checks.json").exists():
        rows = [{"check": c["check"], "expected": _fmt(c["expected"]), "observed": _fmt(c["observed"]),
                 "status": c["status"]} for c in load_json(out / "sanity_checks.json")]
        b["sanity"] = df_to_md(pd.DataFrame(rows))
    if (df := _csv(out, "experiments.csv")) is not None:
        b["experiments"] = df_to_md(df, cols=["experiment", "change", "expected", "actual_outcome",
                                              "val_accuracy", "train_accuracy", "generalisation_gap",
                                              "epochs_run", "params", "train_time_s"],
                                    rename={"val_accuracy": "val acc", "train_accuracy": "train acc",
                                            "generalisation_gap": "gap", "epochs_run": "epochs",
                                            "train_time_s": "time (s)", "actual_outcome": "actual outcome"})
    if (out / "selection.json").exists():
        sel = load_json(out / "selection.json")
        b["selection"] = f"Selected on validation accuracy only: **{sel['selected']}** (rule: {sel['rule']}).\n\n" \
                         f"Configuration: `{sel['config']}`"
    if (df := _csv(out, "seed_study.csv")) is not None:
        b["seed_study"] = (df_to_md(df) + f"\n\nMean validation accuracy {df['val_accuracy'].mean():.4f}, "
                           f"std {df['val_accuracy'].std(ddof=0):.4f} over {len(df)} seed(s).")
    if (df := _csv(out, "model_comparison.csv")) is not None:
        b["model_comparison"] = df_to_md(df, cols=["model", "type", "val_accuracy", "test_accuracy",
                                                   "test_macro_precision", "test_macro_recall", "test_macro_f1"],
                                         rename={"val_accuracy": "val acc", "test_accuracy": "test acc",
                                                 "test_macro_precision": "test macro-P",
                                                 "test_macro_recall": "test macro-R", "test_macro_f1": "test macro-F1"})
        b["cost"] = df_to_md(df, cols=["model", "params", "train_time_s", "test_predict_time_s", "model_size_mb"],
                             rename={"train_time_s": "train time (s)", "test_predict_time_s": "predict 10k test imgs (s)",
                                     "model_size_mb": "size (MB)"})
        if (out / "search_cost.json").exists():
            sc = load_json(out / "search_cost.json")
            b["cost"] += (f"\n\nTotal training time of all {sc['n_experiments']} neural-network experiments "
                          f"(the cost of *finding* the model): {sc['total_experiment_search_time_s']:.0f} s.")
        nn = df[df["type"] == "neural network"]
        cl = df[df["type"] == "classical ML"]
        if len(nn) and len(cl):
            best_c = cl.sort_values("test_accuracy", ascending=False).iloc[0]
            d = (nn.iloc[0]["test_accuracy"] - best_c["test_accuracy"]) * 100
            ok = d >= VERDICT_THRESHOLD_PP
            b["verdict"] = (f"Test-accuracy difference NN minus best classical model ({best_c['model']}): "
                            f"**{d:+.2f} percentage points**. Pre-specified decision threshold: "
                            f"{VERDICT_THRESHOLD_PP:.1f} pp. Threshold met: **{'yes' if ok else 'no'}**. "
                            f"NN fit time {nn.iloc[0]['train_time_s']:.0f} s vs {best_c['train_time_s']:.0f} s "
                            f"for {best_c['model']}.")
    if (df := _csv(out, "metrics.csv")) is not None:
        b["metrics_all"] = df_to_md(df)
    if (df := _csv(out, "per_class_test.csv")) is not None:
        b["per_class"] = df_to_md(df)
    if (df := _csv(out, "top_confusions.csv")) is not None:
        b["confusions"] = df_to_md(df)
    if (out / "test_audit.json").exists():
        a = load_json(out / "test_audit.json")
        b["audit"] = (f"- Exact duplicates of test images found in train+val: **{a['exact_duplicates_of_test_images_in_train_val']}**\n"
                      f"- Test class counts: {a['test_class_counts']}\n- Test-set access log: {a['test_access_log']}")
    return b


def fill_file(path: Path, blocks: dict) -> list[str]:
    text = path.read_text(encoding="utf-8")
    filled = []
    for name, md in blocks.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->)(.*?)(<!-- END:{name} -->)", re.S)
        if pat.search(text):
            text = pat.sub(lambda m: f"{m.group(1)}\n{md}\n{m.group(3)}", text)
            filled.append(name)
    path.write_text(text, encoding="utf-8")
    return filled


def fill_all(out_dir="outputs", report="REPORT.md", notes="PRESENTATION_NOTES.md"):
    out = Path(out_dir)
    blocks = render_blocks(out)
    for p in (report, notes):
        if Path(p).exists():
            done = fill_file(Path(p), blocks)
            print(f"[fill_report] {p}: filled {len(done)} block(s): {', '.join(done)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--report", default="REPORT.md")
    ap.add_argument("--notes", default="PRESENTATION_NOTES.md")
    a = ap.parse_args()
    fill_all(a.out_dir, a.report, a.notes)
