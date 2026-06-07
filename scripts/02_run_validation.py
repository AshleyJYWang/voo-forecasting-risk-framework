from pathlib import Path

import numpy as np
import pandas as pd

from voo_forecast.config import (
    YAHOO_ONLY_DATA_PATH,
    YAHOO_CLEANED_DATA_PATH,
    YAHOO_FRED_DATA_PATH,
    PROCESSED_DIR,
    FEATURE_COLS,
    REGRESSION_TARGETS,
    PROBABILITY_TARGETS,
)

from voo_forecast.baselines import (
    walk_forward_regression_baselines,
    walk_forward_probability_baselines,
    evaluate_regression_baselines,
    evaluate_probability_baselines,
    latest_baseline_forecast,
)

from voo_forecast.models import (
    walk_forward_regression,
    walk_forward_probability,
    evaluate_regression_predictions,
    evaluate_probability_predictions,
    latest_regression_forecast,
    latest_probability_forecast,
)

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

MIN_TRAIN_MONTHS_BASELINE = 60
ROLLING_WINDOW = 120

MIN_TRAIN_MONTHS_MODEL = 80

def load_validation_dataset():
    """
    Prefer the final Yahoo + FRED dataset.
    Fall back to cleaned Yahoo-only dataset if needed.
    """

    if YAHOO_FRED_DATA_PATH.exists():
        path = YAHOO_FRED_DATA_PATH
    elif YAHOO_CLEANED_DATA_PATH.exists():
        path = YAHOO_CLEANED_DATA_PATH
    elif YAHOO_ONLY_DATA_PATH.exists():
        path = YAHOO_ONLY_DATA_PATH
    else:
        raise FileNotFoundError(
            "No modeling dataset found. Run scripts/01_build_dataset.py first."
        )

    print(f"Loading dataset from: {path}")

    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    return df


def repair_probability_targets(df):
    """
    Rebuild binary probability targets so rows with unknown future outcomes
    stay NaN instead of accidentally becoming 0.
    """

    df = df.copy()

    df["target_negative_12m"] = np.where(
        df["target_return_12m"].notna(),
        (df["target_return_12m"] < 0).astype(float),
        np.nan,
    )

    df["target_negative_24m"] = np.where(
        df["target_return_24m"].notna(),
        (df["target_return_24m"] < 0).astype(float),
        np.nan,
    )

    df["target_drawdown_10pct_12m"] = np.where(
        df["target_max_drawdown_12m"].notna(),
        (df["target_max_drawdown_12m"] <= -0.10).astype(float),
        np.nan,
    )

    df["target_drawdown_20pct_12m"] = np.where(
        df["target_max_drawdown_12m"].notna(),
        (df["target_max_drawdown_12m"] <= -0.20).astype(float),
        np.nan,
    )

    df["target_drawdown_30pct_24m"] = np.where(
        df["target_max_drawdown_24m"].notna(),
        (df["target_max_drawdown_24m"] <= -0.30).astype(float),
        np.nan,
    )

    return df


def check_required_columns(df):
    missing_features = [col for col in FEATURE_COLS if col not in df.columns]
    missing_regression_targets = [col for col in REGRESSION_TARGETS if col not in df.columns]
    missing_probability_targets = [col for col in PROBABILITY_TARGETS if col not in df.columns]

    missing = missing_features + missing_regression_targets + missing_probability_targets

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def run_baseline_validation(df):
    print("\n==============================")
    print("Running Step 2 baseline validation")
    print("==============================")

    regression_results = {}

    for target in REGRESSION_TARGETS:
        print(f"\nRegression baseline target: {target}")

        pred_df = walk_forward_regression_baselines(
            df[target],
            min_train=MIN_TRAIN_MONTHS_BASELINE,
            rolling_window=ROLLING_WINDOW,
        )

        eval_df = evaluate_regression_baselines(pred_df)

        regression_results[target] = {
            "predictions": pred_df,
            "evaluation": eval_df,
        }

    probability_results = {}

    for target in PROBABILITY_TARGETS:
        print(f"\nProbability baseline target: {target}")

        pred_df = walk_forward_probability_baselines(
            df[target],
            min_train=MIN_TRAIN_MONTHS_BASELINE,
            rolling_window=ROLLING_WINDOW,
        )

        eval_df = evaluate_probability_baselines(pred_df)

        probability_results[target] = {
            "predictions": pred_df,
            "evaluation": eval_df,
        }

    forecast = latest_baseline_forecast(df)
    forecast_df = pd.DataFrame(forecast).T

    all_reg_evals = []
    for target, result in regression_results.items():
        temp = result["evaluation"].copy()
        temp.insert(0, "target", target)
        all_reg_evals.append(temp)

    all_prob_evals = []
    for target, result in probability_results.items():
        temp = result["evaluation"].copy()
        temp.insert(0, "target", target)
        all_prob_evals.append(temp)

    reg_eval_df = pd.concat(all_reg_evals, axis=0)
    prob_eval_df = pd.concat(all_prob_evals, axis=0)

    forecast_df.to_csv(PROCESSED_DIR / "step2_latest_baseline_forecast.csv")
    reg_eval_df.to_csv(PROCESSED_DIR / "step2_regression_baseline_evaluation.csv", index=False)
    prob_eval_df.to_csv(PROCESSED_DIR / "step2_probability_baseline_evaluation.csv", index=False)

    print("\nSaved Step 2 outputs:")
    print(PROCESSED_DIR / "step2_latest_baseline_forecast.csv")
    print(PROCESSED_DIR / "step2_regression_baseline_evaluation.csv")
    print(PROCESSED_DIR / "step2_probability_baseline_evaluation.csv")


def run_model_validation(df):
    print("\n==============================")
    print("Running Step 4 model validation")
    print("==============================")

    all_regression_preds = []

    for target in REGRESSION_TARGETS:
        print(f"\nRegression model target: {target}")

        pred_df = walk_forward_regression(
            df=df,
            feature_cols=FEATURE_COLS,
            target_col=target,
            min_train_months=MIN_TRAIN_MONTHS_MODEL,
        )

        all_regression_preds.append(pred_df)

    regression_pred_df = pd.concat(all_regression_preds, axis=0, ignore_index=True)
    regression_eval_df = evaluate_regression_predictions(regression_pred_df)

    all_probability_preds = []

    for target in PROBABILITY_TARGETS:
        print(f"\nProbability model target: {target}")

        pred_df = walk_forward_probability(
            df=df,
            feature_cols=FEATURE_COLS,
            target_col=target,
            min_train_months=MIN_TRAIN_MONTHS_MODEL,
        )

        all_probability_preds.append(pred_df)

    probability_pred_df = pd.concat(all_probability_preds, axis=0, ignore_index=True)
    probability_eval_df = evaluate_probability_predictions(probability_pred_df)

    latest_rows = []

    for target in REGRESSION_TARGETS:
        latest_rows.append(
            latest_regression_forecast(
                df=df,
                feature_cols=FEATURE_COLS,
                target_col=target,
                min_train_months=MIN_TRAIN_MONTHS_MODEL,
            )
        )

    for target in PROBABILITY_TARGETS:
        latest_rows.append(
            latest_probability_forecast(
                df=df,
                feature_cols=FEATURE_COLS,
                target_col=target,
                min_train_months=MIN_TRAIN_MONTHS_MODEL,
            )
        )

    latest_forecast_df = pd.DataFrame(latest_rows)

    walk_forward_predictions = pd.concat(
        [
            regression_pred_df.assign(task="regression"),
            probability_pred_df.assign(task="probability"),
        ],
        axis=0,
        ignore_index=True,
    )

    regression_eval_df.to_csv(
        PROCESSED_DIR / "step4_regression_model_evaluation.csv",
        index=False,
    )

    probability_eval_df.to_csv(
        PROCESSED_DIR / "step4_probability_model_evaluation.csv",
        index=False,
    )

    latest_forecast_df.to_csv(
        PROCESSED_DIR / "step4_latest_model_forecast.csv",
        index=False,
    )

    walk_forward_predictions.to_csv(
        PROCESSED_DIR / "step4_walk_forward_predictions.csv",
        index=False,
    )

    print("\nSaved Step 4 outputs:")
    print(PROCESSED_DIR / "step4_regression_model_evaluation.csv")
    print(PROCESSED_DIR / "step4_probability_model_evaluation.csv")
    print(PROCESSED_DIR / "step4_latest_model_forecast.csv")
    print(PROCESSED_DIR / "step4_walk_forward_predictions.csv")


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_validation_dataset()
    df = repair_probability_targets(df)

    print("Dataset shape:", df.shape)
    print("Date range:", df.index.min(), "to", df.index.max())

    check_required_columns(df)

    run_baseline_validation(df)
    run_model_validation(df)

    print("\nValidation complete.")


if __name__ == "__main__":
    main()