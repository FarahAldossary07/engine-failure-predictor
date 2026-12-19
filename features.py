"""Turn raw sensor rows into model inputs."""
from data import SENSORS


def useful_sensors(train):
    """Drop sensors that never change: they carry no information."""
    return [s for s in SENSORS if train[s].nunique() > 1]


def build_features(df, sensors):
    """Return one row of model inputs for each row of df.

    Rule: only use the current and PAST cycles of the same engine. Using future
    cycles would be data leakage, because they don't exist yet in real life.
    """
    features = df[sensors].copy()

    # Every engine has its own normal level, so a reading that is fine for one can
    # be a warning sign for another. Compare each engine's recent average (10
    # cycles, to smooth out noise) with the average of its own history so far.
    for s in sensors:
        by_engine = df.groupby("engine")[s]
        recent = by_engine.transform(lambda x: x.rolling(10, min_periods=1).mean())
        normal = by_engine.transform(lambda x: x.expanding().mean())
        features[s + "_change"] = recent - normal

    return features
