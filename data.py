"""Load the data and work out the answer we want to predict (RUL).

RUL = Remaining Useful Life = how many cycles (flights) are left before failure.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + SENSORS

# Early in its life an engine looks healthy whether it has 300 or 150 cycles
# left, so the sensors cannot tell those apart. We cap RUL at 125, which means
# "125 or more". 125 is a common choice for this dataset, not a law.
RUL_CAP = 125


def _read(name):
    path = DATA_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run: python download_data.py")
    return pd.read_csv(path, sep=r"\s+", header=None)


def load_train():
    """100 engines, each recorded from healthy all the way to failure."""
    df = _read("train_FD001.txt")
    df.columns = COLUMNS
    last_cycle = df.groupby("engine")["cycle"].transform("max")
    df["rul"] = (last_cycle - df["cycle"]).clip(upper=RUL_CAP)
    return df


def load_test():
    """100 different engines, each cut off at some point BEFORE failure."""
    df = _read("test_FD001.txt")
    df.columns = COLUMNS
    return df


def load_test_answers():
    """True RUL at the last recorded cycle of each test engine (not capped)."""
    answers = _read("RUL_FD001.txt")[0]
    answers.index = range(1, len(answers) + 1)
    answers.index.name = "engine"
    return answers
