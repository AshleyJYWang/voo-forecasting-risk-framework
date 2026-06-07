"""
Generate final policy report.

Inputs:
- data/processed/voo_model_monthly_yahoo_fred.csv
- data/processed/step7_probability_summary.csv
- data/processed/step8_stress_test_results.csv

Outputs:
- reports/tables/final_forecast_table.csv
- reports/tables/policy_dashboard.csv
- reports/tables/policy_recommendations.csv
- reports/tables/cash_deployment_plan.csv
- reports/final_report.md
"""

import numpy as np
import pandas as pd

from voo_forecast import config as cfg
from voo_forecast.policy import (
    classify_policy_zone,
    action_from_policy_zone,
    build_policy_dashboard,
    build_policy_recommendations,
    build_cash_deployment_plan,
    build_investment_policy_statement,
)

from voo_forecast.reporting import fmt_pct, fmt_money


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {path}\n"
            "Run earlier scripts first."
        )


def load_final_dataset():
    if cfg.YAHOO_FRED_DATA_PATH.exists():
        path = cfg.YAHOO_FRED_DATA_PATH
    elif cfg.YAHOO_CLEANED_DATA_PATH.exists():
        path = cfg.YAHOO_CLEANED_DATA_PATH
    else:
        raise FileNotFoundError(
            "No modeling dataset found. Run scripts/01_build_dataset.py first."
        )

    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    return df


def get_probability_metric(prob_summary, metric_name, fallback=np.nan):
    temp = prob_summary[prob_summary["metric"] == metric_name]

    if temp.empty:
        return fallback

    return float(temp.iloc[0]["probability"])


def build_final_forecast_table(df, prob_summary):
    """
    Build final forecast table from completed historical outcomes and simulation outputs.

    This intentionally uses stable historical/probability estimates rather than
    pretending that complex ML models beat the baseline.
    """

    completed_12m = df["target_return_12m"].dropna()
    completed_24m = df["target_return_24m"].dropna()

    completed_dd12 = df["target_max_drawdown_12m"].dropna()
    completed_dd24 = df["target_max_drawdown_24m"].dropna()

    neg12 = df["target_negative_12m"].dropna()
    neg24 = df["target_negative_24m"].dropna()

    drawdown10_12 = df["target_drawdown_10pct_12m"].dropna()
    drawdown20_12 = df["target_drawdown_20pct_12m"].dropna()
    drawdown30_24 = df["target_drawdown_30pct_24m"].dropna()

    rows = [
        {
            "target": "target_return_12m",
            "metric": "Expected 12-month return",
            "final_value": completed_12m.tail(120).mean(),
            "method": "10-year rolling historical mean",
            "confidence": "medium",
        },
        {
            "target": "target_return_24m",
            "metric": "Expected 24-month return",
            "final_value": completed_24m.tail(120).mean(),
            "method": "10-year rolling historical mean",
            "confidence": "medium",
        },
        {
            "target": "target_negative_12m",
            "metric": "Probability 12-month return is negative",
            "final_value": neg12.tail(120).mean(),
            "method": "10-year rolling historical event rate",
            "confidence": "medium-low",
        },
        {
            "target": "target_negative_24m",
            "metric": "Probability 24-month return is negative",
            "final_value": neg24.tail(120).mean(),
            "method": "10-year rolling historical event rate",
            "confidence": "low because 24m negative events are rare",
        },
        {
            "target": "target_max_drawdown_12m",
            "metric": "Expected max drawdown over next 12 months",
            "final_value": completed_dd12.tail(120).mean(),
            "method": "10-year rolling historical mean",
            "confidence": "medium",
        },
        {
            "target": "target_max_drawdown_24m",
            "metric": "Expected max drawdown over next 24 months",
            "final_value": completed_dd24.tail(120).mean(),
            "method": "10-year rolling historical mean",
            "confidence": "medium",
        },
        {
            "target": "target_drawdown_10pct_12m",
            "metric": "Probability of -10% drawdown within 12 months",
            "final_value": drawdown10_12.tail(120).mean(),
            "method": "10-year rolling historical event rate",
            "confidence": "medium",
        },
        {
            "target": "target_drawdown_20pct_12m",
            "metric": "Probability of -20% drawdown within 12 months",
            "final_value": drawdown20_12.tail(120).mean(),
            "method": "10-year rolling historical event rate",
            "confidence": "medium-low",
        },
        {
            "target": "target_drawdown_30pct_24m",
            "metric": "Probability of -30% drawdown within 24 months",
            "final_value": drawdown30_24.tail(120).mean(),
            "method": "10-year rolling historical event rate",
            "confidence": "low because extreme drawdown events are rare",
        },
    ]

    final_forecast = pd.DataFrame(rows)

    # Add formatted value for readable report.
    final_forecast["final_value_pct"] = final_forecast["final_value"].apply(fmt_pct)

    return final_forecast


def get_forecast_value(final_forecast, target):
    temp = final_forecast[final_forecast["target"] == target]

    if temp.empty:
        return np.nan

    return float(temp.iloc[0]["final_value"])


def main():
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_final_dataset()

    prob_path_processed = cfg.PROCESSED_DIR / "step7_probability_summary.csv"
    prob_path_reports = cfg.TABLES_DIR / "probability_summary.csv"

    if prob_path_processed.exists():
        prob_summary = pd.read_csv(prob_path_processed)
    elif prob_path_reports.exists():
        prob_summary = pd.read_csv(prob_path_reports)
    else:
        raise FileNotFoundError(
            "Missing probability summary. Run scripts/03_run_simulation.py first."
        )

    stress_path_processed = cfg.PROCESSED_DIR / "step8_stress_test_results.csv"
    stress_path_reports = cfg.TABLES_DIR / "stress_test_results.csv"

    if stress_path_processed.exists():
        stress = pd.read_csv(stress_path_processed)
    elif stress_path_reports.exists():
        stress = pd.read_csv(stress_path_reports)
    else:
        raise FileNotFoundError(
            "Missing stress-test results. Run scripts/03_run_simulation.py first."
        )

    latest_date = df.index.max()
    latest_row = df.loc[latest_date]

    final_forecast = build_final_forecast_table(df, prob_summary)

    expected_12m_return = get_forecast_value(final_forecast, "target_return_12m")
    expected_24m_return = get_forecast_value(final_forecast, "target_return_24m")
    prob_negative_24m = get_forecast_value(final_forecast, "target_negative_24m")

    mc_prob_account_ends_below = get_probability_metric(
        prob_summary,
        "Probability account ends below total contributions",
    )

    mc_prob_drawdown20_24m = get_probability_metric(
        prob_summary,
        "Probability VOO has -20% drawdown during 24m",
    )

    mc_prob_drawdown30_24m = get_probability_metric(
        prob_summary,
        "Probability VOO has -30% drawdown during 24m",
    )

    current_drawdown = float(latest_row["spy_drawdown_from_12m_high"])
    above_10m_ma = bool(latest_row["spy_above_10m_ma"] == 1)
    vix = float(latest_row["vix"])
    latest_voo_price = float(latest_row["voo_price"])

    policy_zone, policy_score = classify_policy_zone(
        expected_24m_return=expected_24m_return,
        prob_negative_24m=prob_negative_24m,
        prob_drawdown20_24m=mc_prob_drawdown20_24m,
        current_drawdown=current_drawdown,
        above_10m_ma=above_10m_ma,
        vix=vix,
    )

    policy_action = action_from_policy_zone(policy_zone)

    policy_dashboard = build_policy_dashboard(
        latest_voo_price=latest_voo_price,
        current_drawdown=current_drawdown,
        above_10m_ma=above_10m_ma,
        vix=vix,
        expected_12m_return=expected_12m_return,
        expected_24m_return=expected_24m_return,
        prob_negative_24m=prob_negative_24m,
        prob_account_below=mc_prob_account_ends_below,
        prob_drawdown20_24m=mc_prob_drawdown20_24m,
    )

    policy_recommendations = build_policy_recommendations(
        monthly_contribution=cfg.MONTHLY_CONTRIBUTION,
        policy_zone=policy_zone,
        policy_score=policy_score,
        current_drawdown=current_drawdown,
        prob_negative_24m=prob_negative_24m,
        prob_drawdown20_24m=mc_prob_drawdown20_24m,
        prob_drawdown30_24m=mc_prob_drawdown30_24m,
    )

    cash_deployment_plan = build_cash_deployment_plan(
        current_drawdown=current_drawdown,
        crash_cash_available=0.0,
    )

    policy_statement = build_investment_policy_statement(
        latest_date=latest_date.date(),
        latest_voo_price=latest_voo_price,
        expected_12m_return=expected_12m_return,
        expected_24m_return=expected_24m_return,
        prob_negative_24m=prob_negative_24m,
        prob_account_below=mc_prob_account_ends_below,
        prob_drawdown20_24m=mc_prob_drawdown20_24m,
        monthly_contribution=cfg.MONTHLY_CONTRIBUTION,
        policy_zone=policy_zone,
        policy_score=policy_score,
        policy_action=policy_action,
    )

    final_forecast.to_csv(
        cfg.TABLES_DIR / "final_forecast_table.csv",
        index=False,
    )

    policy_dashboard.to_csv(
        cfg.TABLES_DIR / "policy_dashboard.csv",
        index=False,
    )

    policy_recommendations.to_csv(
        cfg.TABLES_DIR / "policy_recommendations.csv",
        index=False,
    )

    cash_deployment_plan.to_csv(
        cfg.TABLES_DIR / "cash_deployment_plan.csv",
        index=False,
    )

    # Also save important policy outputs to processed for continuity with notebook history.
    final_forecast.to_csv(
        cfg.PROCESSED_DIR / "step14_final_forecast_table.csv",
        index=False,
    )

    policy_dashboard.to_csv(
        cfg.PROCESSED_DIR / "step9_policy_dashboard.csv",
        index=False,
    )

    policy_recommendations.to_csv(
        cfg.PROCESSED_DIR / "step9_policy_recommendations.csv",
        index=False,
    )

    report_text = f"""# Final Policy Report

    Latest model date: {latest_date.date()}

    Latest VOO price: {fmt_money(latest_voo_price)}

    ## Final Forecast Summary

    - Expected 12-month return: {fmt_pct(expected_12m_return)}
    - Expected 24-month return: {fmt_pct(expected_24m_return)}
    - Probability 24-month return is negative: {fmt_pct(prob_negative_24m)}
    - Probability account ends below contributions: {fmt_pct(mc_prob_account_ends_below)}
    - Probability of -20% VOO drawdown within 24 months: {fmt_pct(mc_prob_drawdown20_24m)}
    - Probability of -30% VOO drawdown within 24 months: {fmt_pct(mc_prob_drawdown30_24m)}

    ## Policy Zone

    - Zone: **{policy_zone}**
    - Score: {policy_score}
    - Action: {policy_action}

    ## Interpretation

    This framework should not be used as a high-confidence market-timing system. The main conclusion is that simple historical baselines were difficult to beat, so the model is most useful as a risk-awareness and behavior-control framework.

    For long-term money, disciplined monthly VOO buying is reasonable. For money needed in the next few years, VOO is not appropriate because a 10–30% drawdown can happen during the investment window.

    ## Investment Policy Statement

    ```text
    {policy_statement}
"""
    (cfg.REPORTS_DIR / "final_report.md").write_text(report_text, encoding="utf-8")

    print("Saved final policy outputs:")
    print(cfg.TABLES_DIR / "final_forecast_table.csv")
    print(cfg.TABLES_DIR / "policy_dashboard.csv")
    print(cfg.TABLES_DIR / "policy_recommendations.csv")
    print(cfg.TABLES_DIR / "cash_deployment_plan.csv")
    print(cfg.REPORTS_DIR / "final_report.md")

    print("\nFinal policy dashboard:")
    print(policy_dashboard)
        
if __name__ == "__main__":
    main()