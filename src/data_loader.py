"""Data loading, splitting and preprocessing for Fashion-MNIST.

Key design points (see REPORT.md, Task 1 and Task 3):
* The official test set is wrapped in a *guard*: it cannot be read until
  `Splits.unlock_test()` is called, and every access is logged.
* The `Preprocessor` is fitted on the training split only.
* A synthetic generator exists ONLY for smoke-testing the pipeline offline.
  Results from it are never Fashion-MNIST results.
"""
from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .utils import N_CLASSES, SEED

BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
IDX_FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


# --------------------------------------------------------------------- IDX I/O
def read_idx(path) -> np.ndarray:
    """Parse a (gzipped) IDX file with uint8 payload."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = struct.unpack(">I", data[:4])[0]
    ndim, dtype_code = magic & 0xFF, (magic >> 8) & 0xFF
    if dtype_code != 0x08:
        raise ValueError(f"Unsupported IDX dtype code {dtype_code:#x}")
    shape = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    arr = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim)
    return arr.reshape(shape).copy()


def write_idx(path, arr: np.ndarray) -> None:
    """Write a uint8 array as gzipped IDX (used by tests)."""
    arr = np.asarray(arr, dtype=np.uint8)
    header = struct.pack(">I", 0x0800 | arr.ndim) + struct.pack(">" + "I" * arr.ndim, *arr.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + arr.tobytes())


def download_idx(data_dir) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in IDX_FILES.values():
        target = data_dir / fname
        if not target.exists():
            print(f"Downloading {fname} ...")
            urllib.request.urlretrieve(BASE_URL + fname, target)


# ------------------------------------------------------------------ raw loading
@dataclass
class RawData:
    x_train: np.ndarray  # (N, 28, 28) uint8
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    source: str


def make_synthetic(n_train: int = 6000, n_test: int = 1000, seed: int = 0) -> RawData:
    """Class-prototype + noise images. SMOKE-TEST ONLY - not Fashion-MNIST."""
    rng = np.random.default_rng(seed)
    protos = [np.kron(rng.random((7, 7)), np.ones((4, 4))) for _ in range(N_CLASSES)]

    def gen(n):
        y = (np.arange(n) % N_CLASSES).astype(np.int64)
        rng.shuffle(y)
        x = np.stack([protos[c] for c in y]) + rng.normal(0, 0.45, size=(n, 28, 28))
        return (np.clip(x, 0, 1) * 255).astype(np.uint8), y

    xtr, ytr = gen(n_train)
    xte, yte = gen(n_test)
    return RawData(xtr, ytr, xte, yte, source="SYNTHETIC (smoke test only)")


def load_raw(source: str = "auto", data_dir: str = "data") -> RawData:
    """Load Fashion-MNIST. source: auto | keras | idx | synthetic."""
    if source == "synthetic":
        return make_synthetic()
    if source in ("auto", "keras"):
        try:
            from tensorflow.keras.datasets import fashion_mnist

            (xtr, ytr), (xte, yte) = fashion_mnist.load_data()
            return _checked(RawData(xtr, ytr.astype(np.int64), xte, yte.astype(np.int64),
                                    "Fashion-MNIST via tf.keras.datasets"))
        except Exception as exc:  # no TF or no network
            if source == "keras":
                raise
            print(f"[data_loader] Keras loader unavailable ({exc!r}); trying IDX download.")
    data_dir = Path(data_dir)
    if not all((data_dir / f).exists() for f in IDX_FILES.values()):
        download_idx(data_dir)
    arrays = {k: read_idx(data_dir / f) for k, f in IDX_FILES.items()}
    return _checked(RawData(arrays["x_train"], arrays["y_train"].astype(np.int64),
                            arrays["x_test"], arrays["y_test"].astype(np.int64),
                            f"Fashion-MNIST via IDX files in {data_dir}"))


def _checked(raw: RawData) -> RawData:
    assert raw.x_train.shape == (60000, 28, 28), raw.x_train.shape
    assert raw.x_test.shape == (10000, 28, 28), raw.x_test.shape
    assert raw.x_train.dtype == np.uint8
    return raw


# --------------------------------------------------------------- preprocessing
class Preprocessor:
    """Scale to [0,1], flatten to 784, standardise with a *scalar* mean/std.

    Statistics are computed from the data passed to `fit` (the training split
    only). A scalar (global) mean/std is used instead of per-pixel statistics
    because border pixels are almost constant, so per-pixel std would
    amplify noise.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.n_fit_ = None

    def fit(self, x_uint8: np.ndarray) -> "Preprocessor":
        x = x_uint8.reshape(len(x_uint8), -1).astype(np.float32) / 255.0
        self.mean_ = float(x.mean(dtype=np.float64))
        self.std_ = float(x.std(dtype=np.float64))
        self.n_fit_ = int(len(x))
        return self

    def transform(self, x_uint8: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        x = x_uint8.reshape(len(x_uint8), -1).astype(np.float32) / 255.0
        return ((x - self.mean_) / self.std_).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean_, "std": self.std_, "n_samples_fitted_on": self.n_fit_}


# ----------------------------------------------------------------------- splits
class Splits:
    """Train / validation images plus a guarded official test set."""

    def __init__(self, x_train, y_train, x_val, y_val, x_test, y_test,
                 train_idx, val_idx, seed, source):
        self.x_train, self.y_train = x_train, y_train
        self.x_val, self.y_val = x_val, y_val
        self.train_idx, self.val_idx = train_idx, val_idx
        self.seed, self.source = seed, source
        self._x_test, self._y_test = x_test, y_test
        self._unlocked = False
        self.test_access_log: list[str] = []

    @property
    def test_unlocked(self) -> bool:
        return self._unlocked

    def unlock_test(self, reason: str) -> None:
        """Call exactly once, after model selection is finished."""
        self._unlocked = True
        self.test_access_log.append(f"UNLOCK: {reason}")

    def get_test(self, purpose: str = "final evaluation"):
        if not self._unlocked:
            raise PermissionError(
                "The official test set is locked until model selection is finished. "
                "Call Splits.unlock_test(reason) first."
            )
        self.test_access_log.append(f"READ: {purpose}")
        return self._x_test, self._y_test


def make_splits(raw: RawData, val_size: int = 6000, seed: int = SEED) -> Splits:
    """Stratified train/validation split of the official training set."""
    idx = np.arange(len(raw.y_train))
    train_idx, val_idx = train_test_split(
        idx, test_size=val_size, stratify=raw.y_train, random_state=seed
    )
    return Splits(
        raw.x_train[train_idx], raw.y_train[train_idx],
        raw.x_train[val_idx], raw.y_train[val_idx],
        raw.x_test, raw.y_test, train_idx, val_idx, seed, raw.source,
    )
