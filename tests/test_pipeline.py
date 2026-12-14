"""Pipeline tests.  Run from the repository root:  python -m pytest -q

* Tests without TensorFlow run anywhere (data loading, split guard, preprocessing,
  baselines, metrics, plots, report filling).
* Tests marked `needs_tf` are skipped automatically if TensorFlow is missing.
All data here is SYNTHETIC; no test asserts anything about Fashion-MNIST accuracy.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import evaluation, fill_report  # noqa: E402
from src.data_loader import (Preprocessor, make_splits, make_synthetic, read_idx,  # noqa: E402
                             write_idx)
from src.utils import tf_available  # noqa: E402

needs_tf = pytest.mark.skipif(not tf_available(), reason="TensorFlow not installed")


@pytest.fixture(scope="module")
def splits():
    return make_splits(make_synthetic(3000, 500), val_size=300, seed=1)


def test_idx_roundtrip(tmp_path):
    a = np.random.default_rng(0).integers(0, 255, (7, 28, 28), dtype=np.uint8)
    write_idx(tmp_path / "x.gz", a)
    assert (read_idx(tmp_path / "x.gz") == a).all()


def test_split_is_stratified_and_disjoint(splits):
    assert not set(splits.train_idx) & set(splits.val_idx)
    assert len(splits.train_idx) + len(splits.val_idx) == 3000
    counts = np.bincount(splits.y_val, minlength=10)
    assert counts.min() >= counts.max() - 1  # stratified


def test_test_set_is_guarded(splits):
    s = make_splits(make_synthetic(1000, 200), val_size=100)
    with pytest.raises(PermissionError):
        s.get_test()
    s.unlock_test("unit test")
    x, y = s.get_test("unit test")
    assert len(x) == 200 and len(s.test_access_log) == 2


def test_preprocessor_uses_training_statistics_only(splits):
    p = Preprocessor()
    with pytest.raises(RuntimeError):
        p.transform(splits.x_val)
    p.fit(splits.x_train)
    assert p.n_fit_ == len(splits.x_train)
    Xt = p.transform(splits.x_train)
    assert abs(Xt.mean()) < 1e-3 and abs(Xt.std() - 1) < 1e-3
    assert Xt.shape[1] == 784 and Xt.dtype == np.float32
    # validation data must NOT be re-standardised to mean 0 / std 1 by its own statistics
    before = (p.mean_, p.std_)
    p.transform(splits.x_val)
    assert before == (p.mean_, p.std_)


def test_metrics_and_confusions():
    y = np.array([0, 0, 1, 1, 2, 2])
    yp = np.array([0, 1, 1, 1, 2, 0])
    m = evaluation.classification_metrics(y, yp)
    assert m["accuracy"] == pytest.approx(4 / 6)
    cm = np.zeros((10, 10), int)
    cm[6, 0], cm[0, 6], cm[2, 4] = 50, 10, 30
    top = evaluation.top_confusions(cm, k=2)
    assert top.iloc[0]["true_class"] == "Shirt" and top.iloc[0]["predicted_class"] == "T-shirt/top"


def test_cross_entropy_of_uniform_logits_is_ln10():
    assert evaluation.cross_entropy_from_logits(np.zeros((50, 10)), np.arange(50) % 10) == pytest.approx(np.log(10))


def test_plots_run(tmp_path, splits):
    rng = np.random.default_rng(0)
    y = splits.y_val
    yp = np.where(rng.random(len(y)) < 0.3, rng.integers(0, 10, len(y)), y)
    probs = evaluation.softmax(rng.normal(size=(len(y), 10)))
    evaluation.plot_confusion_matrix(y, yp, tmp_path / "cm.png", "t")
    evaluation.plot_misclassified(splits.x_val, y, yp, probs, tmp_path / "mis.png")
    evaluation.plot_pair_examples(splits.x_val, y, yp, [(0, 1), (2, 3)], tmp_path / "pairs.png")
    h = {"loss": [2, 1, .5], "val_loss": [2, 1.1, .7], "accuracy": [.1, .5, .8], "val_accuracy": [.1, .4, .7]}
    evaluation.plot_learning_curves(h, tmp_path / "lc.png", "t")
    evaluation.plot_learning_curve_grid({"a": h, "b": h}, tmp_path / "grid.png")
    evaluation.plot_val_accuracy_overlay({"a": h}, tmp_path / "ov.png")
    assert (tmp_path / "pairs.png").exists() and (tmp_path / "grid.png").exists()


def test_fill_report_replaces_only_marked_blocks(tmp_path):
    md = tmp_path / "r.md"
    md.write_text("keep\n<!-- BEGIN:x -->\nold\n<!-- END:x -->\nkeep2\n")
    assert fill_report.fill_file(md, {"x": "NEW", "missing": "Z"}) == ["x"]
    t = md.read_text()
    assert "NEW" in t and "old" not in t and "keep2" in t


# --------------------------------------------------------------- TensorFlow tests
@needs_tf
def test_initial_loss_close_to_ln10_with_small_final_init(splits):
    from src.models import ExperimentConfig, build_mlp
    p = Preprocessor().fit(splits.x_train)
    X = p.transform(splits.x_train)
    m = build_mlp(ExperimentConfig("t", hidden=(64,), final_init="small"), 784)
    loss = evaluation.cross_entropy_from_logits(m.predict(X, verbose=0), splits.y_train)
    assert abs(loss - np.log(10)) < 0.1


@needs_tf
def test_can_memorise_16_samples(splits):
    from src.models import ExperimentConfig, build_mlp
    X = Preprocessor().fit(splits.x_train).transform(splits.x_train)[:16]
    y = splits.y_train[:16]
    m = build_mlp(ExperimentConfig("t", hidden=(256, 128)), 784)
    m.fit(X, y, batch_size=16, epochs=300, verbose=0)
    assert (m.predict(X, verbose=0).argmax(1) == y).all()
