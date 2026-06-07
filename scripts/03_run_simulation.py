"""
Run Monte Carlo simulation and stress tests.

Inputs:
- data/processed/voo_model_monthly_yahoo_fred.csv

Outputs:
- data/processed/step7_monte_carlo_outcomes.csv
- data/processed/step7_monte_carlo_summary.csv
- data/processed/step7_probability_summary.csv
- data/processed/step8_stress_test_results.csv
- reports/tables/monte_carlo_summary.csv
- reports/tables/probability_summary.csv
- reports/tables/stress_test_results.csv
"""

import pandas as pd

from voo_forecast import config as cfg
from voo_forecast.simulation import run_monte_carlo_simulation
from voo_forecast.stress import run_stress_tests


REGIME_MATCH_COLS = [
    "regime_momentum",
    "regime_vix",
    "regime_oil",
]


def load_final_dataset():
    """
    Prefer the final Yahoo + FRED dataset.
    Fall back to Yahoo cleaned only if needed.
    """

    if cfg.YAHOO_FRED_DATA_PATH.exists():
        path = cfg.YAHOO_FRED_DATA_PATH
    elif cfg.YAHOO_CLEANED_DATA_PATH.exists():
        path = cfg.YAHOO_CLEANED_DATA_PATH
    else:
        raise FileNotFoundError(
            "No modeling dataset found. Run scripts/01_build_dataset.py first."
        )

    print("Loading dataset:", path)

    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    return df


def main():
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_final_dataset()

    feature_cols = [col for col in cfg.FEATURE_COLS if col in df.columns]
    regime_cols = [col for col in REGIME_MATCH_COLS if col in df.columns]

    missing_features = [col for col in cfg.FEATURE_COLS if col not in df.columns]
    if missing_features:
        print("Warning: missing feature columns:")
        print(missing_features)

    missing_regimes = [col for col in REGIME_MATCH_COLS if col not in df.columns]
    if missing_regimes:
        raise ValueError(
            f"Missing regime columns: {missing_regimes}. "
            "Re-run scripts/01_build_dataset.py to create regime labels."
        )

    random_seed = getattr(cfg, "RANDOM_SEED", 42)

    print("Running Monte Carlo simulation...")
    results = run_monte_carlo_simulation(
        df=df,
        feature_cols=feature_cols,
        regime_match_cols=regime_cols,
        months=cfg.MONTHS,
        n_sims=20000,
        initial_investment=cfg.INITIAL_INVESTMENT,
        monthly_contribution=cfg.MONTHLY_CONTRIBUTION,
        random_seed=random_seed,
    )

    outcomes = results["outcomes"]
    summary = results["summary"]
    probability_summary = results["probability_summary"]

    outcomes.to_csv(
        cfg.PROCESSED_DIR / "step7_monte_carlo_outcomes.csv",
        index=False,
    )

    summary.to_csv(
        cfg.PROCESSED_DIR / "step7_monte_carlo_summary.csv",
    )

    probability_summary.to_csv(
        cfg.PROCESSED_DIR / "step7_probability_summary.csv",
        index=False,
    )

    if "sample_paths" in results:
        results["sample_paths"].to_csv(
            cfg.PROCESSED_DIR / "step7_sample_paths.csv",
            index=False,
        )

    summary.to_csv(cfg.TABLES_DIR / "monte_carlo_summary.csv")
    probability_summary.to_csv(
        cfg.TABLES_DIR / "probability_summary.csv",
        index=False,
    )

    print("Running stress tests...")
    stress_results = run_stress_tests(
        df=df,
        starting_price=float(df["voo_price"].iloc[-1]),
        initial_investment=cfg.INITIAL_INVESTMENT,
        monthly_contribution=cfg.MONTHLY_CONTRIBUTION,
        months=cfg.MONTHS,
        base_24m_return=0.233,
    )

    stress_results.to_csv(
        cfg.PROCESSED_DIR / "step8_stress_test_results.csv",
        index=False,
    )

    stress_results.to_csv(
        cfg.TABLES_DIR / "stress_test_results.csv",
        index=False,
    )

    print("Saved Monte Carlo and stress-test outputs.")
    print("\nProbability summary:")
    print(probability_summary)

    print("\nStress-test summary:")
    print(stress_results[
        [
            "scenario",
            "source",
            "scenario_voo_return_24m",
            "max_drawdown",
            "ending_value",
            "ending_gain",
            "ending_below_contributions",
        ]
    ])


if __name__ == "__main__":
    main()