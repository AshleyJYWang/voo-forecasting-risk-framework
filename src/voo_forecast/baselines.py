import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    brier_score_loss,
    log_loss
)

def walk_forward_regression_baselines(y, min_train=60, rolling_window=120):
    """
    Builds simple walk-forward regression baselines.

    For each month t, prediction uses only data before t.

    Baselines:
    - expanding_mean: mean of all past observed targets
    - rolling_mean: mean of recent rolling window
    - zero_return: always predicts 0%
    """

    y = y.copy()

    out = pd.DataFrame(index=y.index)
    out["actual"] = y

    out["pred_expanding_mean"] = y.expanding(min_periods=min_train).mean().shift(1)
    out["pred_rolling_mean"] = y.rolling(
        window=rolling_window,
        min_periods=min_train,
    ).mean().shift(1)
    out["pred_zero"] = 0.0

    return out


def walk_forward_probability_baselines(y_binary, min_train=60, rolling_window=120):
    """
    Builds simple walk-forward probability baselines.

    y_binary must be 0/1.

    For each month t, prediction uses only data before t.

    Baselines:
    - expanding_prob: historical event frequency before t
    - rolling_prob: recent rolling event frequency
    """

    y = y_binary.copy()

    out = pd.DataFrame(index=y.index)
    out["actual"] = y

    out["pred_expanding_prob"] = y.expanding(min_periods=min_train).mean().shift(1)
    out["pred_rolling_prob"] = y.rolling(
        window=rolling_window,
        min_periods=min_train,
    ).mean().shift(1)

    return out


def evaluate_regression_baselines(pred_df):
    """
    Evaluates regression baselines.
    """

    rows = []

    for pred_col in [c for c in pred_df.columns if c.startswith("pred_")]:
        temp = pred_df[["actual", pred_col]].dropna()

        if len(temp) == 0:
            continue

        y_true = temp["actual"]
        y_pred = temp[pred_col]

        rmse = mean_squared_error(y_true, y_pred) ** 0.5
        mae = mean_absolute_error(y_true, y_pred)

        # Directional accuracy: did the model predict positive/negative correctly?
        direction_acc = np.mean(np.sign(y_true) == np.sign(y_pred))

        rows.append({
            "baseline": pred_col,
            "n_obs": len(temp),
            "mean_actual": y_true.mean(),
            "mean_pred": y_pred.mean(),
            "mae": mae,
            "rmse": rmse,
            "direction_accuracy": direction_acc,
        })

    return pd.DataFrame(rows).sort_values("rmse")

def evaluate_probability_baselines(pred_df):
    """
    Evaluates probability baselines for binary events.

    Handles cases where y_true only contains one class.
    """

    rows = []

    for pred_col in [c for c in pred_df.columns if c.startswith("pred_")]:
        temp = pred_df[["actual", pred_col]].dropna()

        if len(temp) == 0:
            continue

        y_true = temp["actual"].astype(int)
        p = temp[pred_col].clip(1e-6, 1 - 1e-6)

        # Important:
        # labels=[0, 1] fixes sklearn error when y_true only has one class.
        ll = log_loss(y_true, p, labels=[0, 1])

        rows.append({
            "baseline": pred_col,
            "n_obs": len(temp),
            "event_count": int(y_true.sum()),
            "non_event_count": int((1 - y_true).sum()),
            "event_rate": y_true.mean(),
            "mean_pred_prob": p.mean(),
            "brier_score": brier_score_loss(y_true, p),
            "log_loss": ll,
            "accuracy_at_50pct": np.mean((p >= 0.5).astype(int) == y_true),
        })

    return pd.DataFrame(rows).sort_values("brier_score")

def latest_baseline_forecast(df):
    """
    Produces latest baseline forecast using all completed historical labels.
    """

    forecast = {}

    # Return forecasts
    for target in ["target_return_12m", "target_return_24m"]:
        y = df[target].dropna()

        forecast[target] = {
            "available_history_months": len(y),
            "expanding_mean": y.mean(),
            "rolling_10y_mean": y.tail(120).mean(),
            "median": y.median(),
            "p25": y.quantile(0.25),
            "p75": y.quantile(0.75),
        }

    # Probability forecasts
    binary_targets = [
        "target_negative_12m",
        "target_negative_24m",
        "target_drawdown_10pct_12m",
        "target_drawdown_20pct_12m",
        "target_drawdown_30pct_24m",
    ]

    for target in binary_targets:
        y = df[target].dropna()

        forecast[target] = {
            "available_history_months": len(y),
            "expanding_probability": y.mean(),
            "rolling_10y_probability": y.tail(120).mean(),
        }

    return forecast
