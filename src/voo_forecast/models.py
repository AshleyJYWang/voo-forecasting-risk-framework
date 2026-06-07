import re

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    brier_score_loss,
    log_loss
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def infer_horizon_months(target_name):
    """
    Extracts horizon from names like:
    - target_return_12m
    - target_max_drawdown_24m
    - target_drawdown_10pct_12m
    """
    match = re.search(r"_(\d+)m$", target_name)
    if not match:
        raise ValueError(f"Cannot infer horizon from target name: {target_name}")

    return int(match.group(1))


def get_horizon_aware_train_data(df, feature_cols, target_col, test_date, horizon_months):
    """
    Horizon-aware training.

    If predicting a 12-month target at test_date, we should only train on rows
    whose 12-month outcome would already be known by test_date.

    Example:
      test_date = 2024-12-31, horizon = 12
      latest usable training row = 2023-12-31
    """

    latest_train_date = test_date - pd.DateOffset(months=horizon_months)

    train = df.loc[df.index <= latest_train_date, feature_cols + [target_col]].copy()
    train = train.dropna(subset=[target_col])

    X_train = train[feature_cols]
    y_train = train[target_col]

    return X_train, y_train


def make_regression_models():
    """
    Simple regularized models.
    """

    models = {
        "historical_mean": None,

        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),

        "elastic_net": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=0.01, l1_ratio=0.20, max_iter=20000)),
        ]),
    }

    return models


def make_probability_models():
    """
    Logistic regression for probabilities.
    Keep class_weight=None for better probability calibration.
    """

    models = {
        "historical_probability": None,

        "logistic": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=0.50,
                penalty="l2",
                solver="lbfgs",
                max_iter=20000,
                class_weight=None,
            )),
        ]),
    }

    return models


def walk_forward_regression(df, feature_cols, target_col, min_train_months=80):
    """
    Horizon-aware walk-forward regression.
    """

    horizon = infer_horizon_months(target_col)
    models = make_regression_models()

    rows = []

    for test_date in df.index:
        actual = df.loc[test_date, target_col]

        # For evaluation, skip rows where actual future outcome is unknown.
        if pd.isna(actual):
            continue

        X_train, y_train = get_horizon_aware_train_data(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            test_date=test_date,
            horizon_months=horizon,
        )

        if len(y_train) < min_train_months:
            continue

        X_test = df.loc[[test_date], feature_cols]

        row = {
            "date": test_date,
            "target": target_col,
            "horizon_months": horizon,
            "actual": actual,
            "n_train": len(y_train),
        }

        # Historical mean baseline
        row["pred_historical_mean"] = y_train.mean()

        # ML predictions
        for model_name, model in models.items():
            if model_name == "historical_mean":
                continue

            model.fit(X_train, y_train)
            row[f"pred_{model_name}"] = model.predict(X_test)[0]

        rows.append(row)

    return pd.DataFrame(rows)


def walk_forward_probability(df, feature_cols, target_col, min_train_months=80):
    """
    Horizon-aware walk-forward probability model.
    """

    horizon = infer_horizon_months(target_col)
    models = make_probability_models()

    rows = []

    for test_date in df.index:
        actual = df.loc[test_date, target_col]

        # For evaluation, skip rows where actual future outcome is unknown.
        if pd.isna(actual):
            continue

        X_train, y_train = get_horizon_aware_train_data(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            test_date=test_date,
            horizon_months=horizon,
        )

        if len(y_train) < min_train_months:
            continue

        X_test = df.loc[[test_date], feature_cols]

        row = {
            "date": test_date,
            "target": target_col,
            "horizon_months": horizon,
            "actual": actual,
            "n_train": len(y_train),
        }

        # Historical event probability baseline
        hist_prob = y_train.mean()
        row["pred_historical_probability"] = hist_prob

        # Logistic model
        # If training has only one class, logistic cannot fit.
        # In that case, use historical probability.
        if y_train.nunique() < 2:
            row["pred_logistic"] = hist_prob
        else:
            model = models["logistic"]
            model.fit(X_train, y_train.astype(int))
            row["pred_logistic"] = model.predict_proba(X_test)[0, 1]

        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_regression_predictions(pred_df):
    """
    Evaluate regression model predictions.
    """

    rows = []

    pred_cols = [c for c in pred_df.columns if c.startswith("pred_")]

    for target, group in pred_df.groupby("target"):
        for pred_col in pred_cols:
            temp = group[["actual", pred_col]].dropna()

            if len(temp) == 0:
                continue

            y_true = temp["actual"]
            y_pred = temp[pred_col]

            rows.append({
                "target": target,
                "model": pred_col,
                "n_obs": len(temp),
                "mean_actual": y_true.mean(),
                "mean_pred": y_pred.mean(),
                "mae": mean_absolute_error(y_true, y_pred),
                "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
                "corr": y_true.corr(y_pred),
                "direction_accuracy": np.mean(np.sign(y_true) == np.sign(y_pred)),
            })

    return pd.DataFrame(rows).sort_values(["target", "rmse"])


def evaluate_probability_predictions(pred_df):
    """
    Evaluate probability predictions.
    """

    rows = []

    pred_cols = [c for c in pred_df.columns if c.startswith("pred_")]

    for target, group in pred_df.groupby("target"):
        for pred_col in pred_cols:
            temp = group[["actual", pred_col]].dropna()

            if len(temp) == 0:
                continue

            y_true = temp["actual"].astype(int)
            p = temp[pred_col].clip(1e-6, 1 - 1e-6)

            rows.append({
                "target": target,
                "model": pred_col,
                "n_obs": len(temp),
                "event_count": int(y_true.sum()),
                "event_rate": y_true.mean(),
                "mean_pred_prob": p.mean(),
                "brier_score": brier_score_loss(y_true, p),
                "log_loss": log_loss(y_true, p, labels=[0, 1]),
                "accuracy_at_50pct": np.mean((p >= 0.5).astype(int) == y_true),
            })

    return pd.DataFrame(rows).sort_values(["target", "brier_score"])


def latest_regression_forecast(df, feature_cols, target_col, min_train_months=80):
    """
    Fit model using all horizon-observable data and predict latest row.
    """

    latest_date = df.index.max()
    horizon = infer_horizon_months(target_col)

    X_train, y_train = get_horizon_aware_train_data(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        test_date=latest_date,
        horizon_months=horizon,
    )

    X_latest = df.loc[[latest_date], feature_cols]

    result = {
        "latest_date": latest_date,
        "target": target_col,
        "horizon_months": horizon,
        "n_train": len(y_train),
        "historical_mean": y_train.mean() if len(y_train) > 0 else np.nan,
    }

    if len(y_train) < min_train_months:
        result["ridge"] = np.nan
        result["elastic_net"] = np.nan
        return result

    for model_name, model in make_regression_models().items():
        if model_name == "historical_mean":
            continue

        model.fit(X_train, y_train)
        result[model_name] = model.predict(X_latest)[0]

    return result


def latest_probability_forecast(df, feature_cols, target_col, min_train_months=80):
    """
    Fit logistic model using all horizon-observable data and predict latest row.
    """

    latest_date = df.index.max()
    horizon = infer_horizon_months(target_col)

    X_train, y_train = get_horizon_aware_train_data(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        test_date=latest_date,
        horizon_months=horizon,
    )

    X_latest = df.loc[[latest_date], feature_cols]

    hist_prob = y_train.mean() if len(y_train) > 0 else np.nan

    result = {
        "latest_date": latest_date,
        "target": target_col,
        "horizon_months": horizon,
        "n_train": len(y_train),
        "historical_probability": hist_prob,
    }

    if len(y_train) < min_train_months or y_train.nunique() < 2:
        result["logistic"] = hist_prob
        return result

    model = make_probability_models()["logistic"]
    model.fit(X_train, y_train.astype(int))
    result["logistic"] = model.predict_proba(X_latest)[0, 1]

    return result