"""Shared code: loads the UCI HAR dataset. Used by all the numbered scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("UCI HAR Dataset")
OUTPUTS = Path("outputs")   # figures and results tables
MODELS = Path("models")     # saved models
OUTPUTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

SEED = 42
ACTIVITIES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]

# The nine raw signals: 3 sensor readings x 3 axes
CHANNELS = [f"{kind}_{axis}" for kind in ("total_acc", "body_acc", "body_gyro")
            for axis in "xyz"]


def read_table(path):
    if not path.exists():
        raise SystemExit(f"Cannot find '{path}'. Put the 'UCI HAR Dataset' folder "
                         "next to these scripts and run them from that folder.")
    return np.loadtxt(path, dtype="float32")


def load_labels(part):
    """Activity of each window. The files use 1-6; we change this to 0-5."""
    return read_table(DATA / part / f"y_{part}.txt").ravel().astype(int) - 1


def load_volunteers(part):
    """Which volunteer (1-30) produced each window."""
    return read_table(DATA / part / f"subject_{part}.txt").ravel().astype(int)


def load_features(part):
    """The 561 engineered features (Random Forest input): windows x 561."""
    return read_table(DATA / part / f"X_{part}.txt")


def load_signals(part):
    """The raw signals (CNN input): windows x 128 time steps x 9 channels."""
    folder = DATA / part / "Inertial Signals"
    signals = [read_table(folder / f"{c}_{part}.txt") for c in CHANNELS]
    return np.stack(signals, axis=-1).astype("float32")


def validation_mask(volunteers, how_many=4):
    """Pick 4 whole training volunteers for validation.

    Neighbouring windows overlap by 50%, so a random split of windows would put
    almost identical data on both sides. Holding out whole people avoids that.
    """
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(np.unique(volunteers), size=how_many, replace=False)
    print("Validation volunteers:", sorted(chosen.tolist()))
    return np.isin(volunteers, chosen)