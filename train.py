"""Compare models, then train the best one.

python train.py          compare models with cross-validation (use this freely)
python train.py --final  train the final model and score it on the test engines
"""
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from data import RUL_CAP, load_test, load_test_answers, load_train
from features import build_features, useful_sensors

HERE = Path(__file__).parent


def make_models():
    return {
        "Always guess the average": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=20, random_state=42, n_jobs=-1
        ),
    }


FINAL_MODEL = "Random forest"
ALERT_AT = 30  # flag an engine for maintenance at this many cycles left


def predict(model, X):
    """RUL can't be negative, and the model only knows 'up to the cap'."""
    return np.clip(model.predict(X), 0, RUL_CAP)


def compare(train, X):
    """5-fold cross-validation, split by ENGINE and not by row.

    Rows from one engine are nearly identical to each other. If the same engine
    were in both halves, the model could memorise it and the score would lie.
    """
    print("Cross-validation on the training engines (lower is better)\n")
    print(f"{'Model':<28}{'RMSE':>8}{'MAE':>8}")
    for name, model in make_models().items():
        rmse, mae = [], []
        for fit, check in GroupKFold(n_splits=5).split(X, groups=train["engine"]):
            model.fit(X.iloc[fit], train["rul"].iloc[fit])
            guess = predict(model, X.iloc[check])
            rmse.append(root_mean_squared_error(train["rul"].iloc[check], guess))
            mae.append(mean_absolute_error(train["rul"].iloc[check], guess))
        print(f"{name:<28}{np.mean(rmse):>8.1f}{np.mean(mae):>8.1f}")
    print("\nHappy with your features? Run: python train.py --final")


def final(train, X, sensors):
    """Train on all training engines, then score once on the 100 test engines."""
    test = load_test()
    truth = load_test_answers()
    # Build features on the full history first, THEN keep each engine's last row.
    X_last = build_features(test, sensors).loc[test.groupby("engine")["cycle"].idxmax()]

    print("Test engines: one prediction each, at the last recorded cycle\n")
    print(f"{'Model':<28}{'RMSE':>8}{'MAE':>8}")
    scores = {}
    for name, model in make_models().items():
        model.fit(X, train["rul"])
        guess = predict(model, X_last)
        scores[name] = root_mean_squared_error(truth, guess)
        print(f"{name:<28}{scores[name]:>8.1f}{mean_absolute_error(truth, guess):>8.1f}")
        if name == FINAL_MODEL:
            joblib.dump({"model": model, "sensors": sensors}, HERE / "model.joblib")
            save_plot(truth, guess)
            final_guess = guess

    base = scores["Always guess the average"]
    cut = 100 * (1 - scores[FINAL_MODEL] / base)
    print(f"\n{FINAL_MODEL} cuts RMSE by {cut:.0f}% compared with guessing the average.")
    report_alerts(truth, final_guess)
    print("Saved model.joblib and results.png")


def report_alerts(truth, guess):
    """The practical question: do we catch the engines that are about to fail?"""
    failing = truth.to_numpy() <= ALERT_AT
    flagged = guess <= ALERT_AT
    print(f"Engines with {ALERT_AT} or fewer cycles left: {failing.sum()}. "
          f"Caught {(failing & flagged).sum()}, missed {(failing & ~flagged).sum()}, "
          f"false alarms {(~failing & flagged).sum()}.")


def save_plot(truth, guess):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(truth, guess, alpha=0.7, color="#2a6f97")
    ax.plot([0, 150], [0, 150], "--", color="grey", label="Perfect prediction")
    ax.set(xlabel="True cycles left", ylabel="Predicted cycles left",
           title="Predicted vs true life left, 100 test engines")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "results.png", dpi=150)
    plt.close(fig)


def prepare():
    train = load_train()
    sensors = useful_sensors(train)
    return train, build_features(train, sensors), sensors


if __name__ == "__main__":
    train, X, sensors = prepare()
    if "--final" in sys.argv:
        final(train, X, sensors)
    else:
        compare(train, X)
