"""Task 4: dense (MLP) architectures and the experiment plan (Keras).

Experiments change ONE thing at a time relative to a named reference so that
each comparison is interpretable. The 'expected' text is a hypothesis written
BEFORE running; actual outcomes are measured by `train.run_experiments`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .utils import N_CLASSES, SEED


@dataclass
class ExperimentConfig:
    name: str
    hidden: tuple = (128,)
    activation: str = "relu"
    dropout: float = 0.0
    l2: float = 0.0
    batch_norm: bool = False
    optimizer: str = "adam"          # adam | sgd
    lr: float = 1e-3
    lr_schedule: str = "constant"    # constant | cosine | plateau
    batch_size: int = 128
    epochs: int = 40
    patience: int = 6                # early stopping on val_loss
    final_init: str = "glorot"       # glorot | small
    reference: str = ""              # experiment this one is compared against
    change: str = ""
    why: str = ""
    expected: str = ""


def build_mlp(cfg: ExperimentConfig, input_dim: int = 784, n_classes: int = N_CLASSES,
              seed: int = SEED, steps_per_epoch: int = 422, compile_model: bool = True):
    """Sequential MLP that outputs *logits* (softmax is folded into the loss)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import initializers, layers, regularizers

    keras.utils.set_random_seed(seed)
    reg = regularizers.l2(cfg.l2) if cfg.l2 > 0 else None
    hidden_init = "he_normal" if cfg.activation == "relu" else "glorot_uniform"

    model = keras.Sequential(name=cfg.name.replace("+", "_").replace(" ", "_"))
    model.add(keras.Input(shape=(input_dim,)))
    for i, units in enumerate(cfg.hidden, start=1):
        model.add(layers.Dense(units, kernel_initializer=hidden_init, kernel_regularizer=reg,
                               use_bias=not cfg.batch_norm, name=f"dense_{i}"))
        if cfg.batch_norm:
            model.add(layers.BatchNormalization(name=f"bn_{i}"))
        model.add(layers.Activation(cfg.activation, name=f"act_{i}"))
        if cfg.dropout > 0:
            model.add(layers.Dropout(cfg.dropout, name=f"dropout_{i}"))
    final_init = (initializers.RandomNormal(stddev=0.01) if cfg.final_init == "small"
                  else "glorot_uniform")
    model.add(layers.Dense(n_classes, kernel_initializer=final_init, kernel_regularizer=reg,
                           name="logits"))
    if compile_model:
        model.compile(
            optimizer=make_optimizer(cfg, steps_per_epoch),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
    return model


def make_optimizer(cfg: ExperimentConfig, steps_per_epoch: int):
    from tensorflow import keras

    lr = cfg.lr
    if cfg.lr_schedule == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=cfg.lr, decay_steps=cfg.epochs * steps_per_epoch)
    if cfg.optimizer == "adam":
        return keras.optimizers.Adam(learning_rate=lr)
    if cfg.optimizer == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer {cfg.optimizer}")


# ------------------------------------------------------------------ experiments
def stage1_experiments() -> list[ExperimentConfig]:
    """Stage 1: one-factor-at-a-time study around a 2-hidden-layer ReLU MLP."""
    C = ExperimentConfig
    ref = "E02_mlp_256_128"
    return [
        C("E00_linear_softmax", hidden=(), reference="",
          change="No hidden layer (multinomial logistic regression trained with Adam).",
          why="Separates the benefit of non-linear hidden layers from the benefit of the optimiser.",
          expected="About the same as sklearn Logistic Regression."),
        C("E01_mlp_128", hidden=(128,), reference="E00_linear_softmax",
          change="Add one hidden layer of 128 ReLU units.",
          why="Test whether non-linear features help at all.",
          expected="Clear gain over the linear model; some overfitting."),
        C("E02_mlp_256_128", hidden=(256, 128), reference="E01_mlp_128",
          change="Two hidden layers (256, 128).",
          why="More capacity / hierarchical features.",
          expected="Small gain over E01 (diminishing returns); larger train-val gap."),
        C("E03_mlp_256_128_tanh", hidden=(256, 128), activation="tanh", reference=ref,
          change="ReLU -> tanh.",
          why="Check sensitivity to activation function.",
          expected="Similar or slightly worse accuracy, slower convergence."),
        C("E04_lr_1e-2", hidden=(256, 128), lr=1e-2, reference=ref,
          change="Adam learning rate 1e-3 -> 1e-2.",
          why="Learning rate is usually the most sensitive hyper-parameter.",
          expected="Noisier curves and worse validation accuracy."),
        C("E05_lr_1e-4", hidden=(256, 128), lr=1e-4, reference=ref,
          change="Adam learning rate 1e-3 -> 1e-4.",
          why="Other side of the learning-rate bracket.",
          expected="Slow, stable convergence; possibly under-trained after 40 epochs."),
        C("E06_sgd_momentum", hidden=(256, 128), optimizer="sgd", lr=0.05, reference=ref,
          change="Adam -> SGD with momentum 0.9 (lr 0.05).",
          why="Compare adaptive vs. plain momentum optimisation.",
          expected="Comparable final accuracy, slower early progress."),
        C("E07_dropout_0.3", hidden=(256, 128), dropout=0.3, reference=ref,
          change="Dropout 0.3 after each hidden layer.",
          why="Reduce overfitting seen in E02.",
          expected="Smaller train-val gap; validation accuracy equal or slightly higher."),
        C("E08_l2_1e-4", hidden=(256, 128), l2=1e-4, reference=ref,
          change="L2 weight penalty 1e-4.",
          why="Alternative regulariser.",
          expected="Smaller gap; small or no accuracy change."),
        C("E09_batchnorm", hidden=(256, 128), batch_norm=True, reference=ref,
          change="BatchNorm before each activation.",
          why="Faster, more stable optimisation.",
          expected="Faster convergence; possibly more overfitting."),
        C("E10_mlp_512_256_128_drop", hidden=(512, 256, 128), dropout=0.3, reference="E07_dropout_0.3",
          change="Wider/deeper (512, 256, 128) with dropout 0.3.",
          why="Check whether more capacity pays off once regularised.",
          expected="Little or no gain (diminishing returns for flattened-pixel MLPs)."),
    ]


def stage2_experiments(best: ExperimentConfig) -> list[ExperimentConfig]:
    """Stage 2 (adaptive): learning-rate strategy on the best stage-1 config."""
    return [
        replace(best, name=f"{best.name}+cosine", lr_schedule="cosine", reference=best.name,
                change="Constant LR -> cosine decay to 0.",
                why="Annealing usually gives a better final minimum.",
                expected="Small gain (<= ~0.5 pp) and smoother end of training."),
        replace(best, name=f"{best.name}+plateau", lr_schedule="plateau", reference=best.name,
                change="Constant LR -> halve LR when val loss plateaus (2 epochs).",
                why="Adaptive annealing without choosing a schedule length.",
                expected="Small gain; ends training with lower LR."),
    ]


def no_regularisation(cfg: ExperimentConfig) -> ExperimentConfig:
    """Config for the small-batch overfitting diagnostic (regularisation off)."""
    return replace(cfg, dropout=0.0, l2=0.0, batch_norm=False, lr_schedule="constant",
                   name=cfg.name + "_noreg")
