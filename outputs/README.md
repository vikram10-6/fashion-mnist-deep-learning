# outputs/

Everything in this folder is **generated** by `python -m src.run_all`.

As packaged, `metrics.csv` and `model_comparison.csv` contain only their header row:
the full Fashion-MNIST experiments had **not been executed** when this repository was
assembled (the build environment had no internet access and no TensorFlow). After you run
the pipeline, commit the generated files here so the lecturer can see your measured results.

Expected contents after a full run: `data_quality.json`, `class_counts.csv`, `baselines_val.csv`,
`sanity_checks.json`, `experiments.csv`, `selection.json`, `seed_study.csv`, `metrics.csv`,
`model_comparison.csv`, `per_class_test.csv`, `top_confusions.csv`, `test_audit.json`,
`search_cost.json`, `environment.json`, `preprocessor_state.json`, `split_indices.npz`,
`histories/*.json` and `figures/*.png`.
