"""Shared helpers: seeding, paths, timing, JSON, environment capture."""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

SEED = 42
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
N_CLASSES = len(CLASS_NAMES)


def set_global_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed python, numpy and (if installed) TensorFlow/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # noqa: WPS433

        tf.keras.utils.set_random_seed(seed)
        # Op determinism can raise on some GPU kernels, so it is only forced on CPU-only machines.
        if deterministic and not tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.enable_op_determinism()
            except Exception:  # older TF or already enabled
                pass
    except ImportError:
        pass


def tf_available() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except ImportError:
        return False


class Timer:
    """Context manager: `with Timer() as t: ...; t.elapsed`."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
        return False


class _Encoder(json.JSONEncoder):
    def default(self, o):  # noqa: D401
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_Encoder)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def output_dirs(out_dir) -> dict:
    out = Path(out_dir)
    dirs = {"root": out, "figures": out / "figures", "histories": out / "histories"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def environment_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
    }
    for mod in ("pandas", "sklearn", "matplotlib", "seaborn", "tensorflow", "keras"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            info[mod] = "not installed"
    try:
        import tensorflow as tf
        info["tf_gpus"] = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception:
        info["tf_gpus"] = []
    return info
