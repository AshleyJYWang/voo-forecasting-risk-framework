
"""
Stress testing utilities.

These functions are standalone and do not depend on notebook globals.
"""

import numpy as np
import pandas as pd

from voo_forecast.config import (
    INITIAL_INVESTMENT,
    MONTHLY_CONTRIBUTION,
    MONTHS,
)


def simulate_plan_from_returns(
    monthly_returns,
    starting_price,
    initial_investment=INITIAL_INVESTMENT,
    monthly_contribution=MONTHLY_CONTRIBUTION,
):
    """
    Simulate:
    - Initial investment at month 0
    - Monthly contribution at beginning of each month
    - Then apply that month's return
    """

    monthly_returns = np.asarray(monthly_returns, dtype=float)
    months = len(monthly_returns)

    account_values = np.zeros(months + 1)
    contributions = np.zeros(months + 1)
    price_path = np.zeros(months + 1)

    account_values[0] = initial_investment
    contributions[0] = initial_investment
    price_path[0] = starting_price

    for month in range(1, months + 1):
        r = monthly_returns[month - 1]

        contributions[month] = contributions[month - 1] + monthly_contribution

        account_before_return = account_values[month - 1] + monthly_contribution
        account_values[month] = account_before_return * (1 + r)

        price_path[month] = price_path[month - 1] * (1 + r)

    running_peak = np.maximum.accumulate(price_path)
    drawdown_path = price_path / running_peak - 1.0

    account_surplus = account_values - contributions

    result = {
        "ending_value": account_values[-1],
        "total_contributed": contributions[-1],
        "ending_gain": account_values[-1] - contributions[-1],
        "ending_return_on_contributed": account_values[-1] / contributions[-1] - 1.0,
        "ending_voo_price": price_path[-1],
        "voo_price_return_24m": price_path[-1] / price_path[0] - 1.0,
        "max_drawdown": drawdown_path.min(),
        "worst_account_surplus": account_surplus.min(),
        "ever_below_contributions": account_surplus.min() < 0,
        "ending_below_contributions": account_values[-1] < contributions[-1],
    }

    path = pd.DataFrame(
        {
            "month": np.arange(months + 1),
            "account_value": account_values,
            "cumulative_contributions": contributions,
            "voo_price": price_path,
            "drawdown": drawdown_path,
            "account_surplus": account_surplus,
        }
    )

    return result, path


def get_forward_returns_from_start_date(
    df,
    start_date,
    months=MONTHS,
    price_col="spy_price",
):
    """
    Extract future monthly returns after a given start date.

    If exact start_date is not in the index, use nearest previous month-end.
    """

    start_date = pd.to_datetime(start_date)

    eligible_dates = df.index[df.index <= start_date]

    if len(eligible_dates) == 0:
        raise ValueError(f"No eligible date found before {start_date}")

    chosen_start = eligible_dates.max()

    monthly_returns = df[price_col].pct_change()

    start_pos = df.index.get_loc(chosen_start)
    end_pos = start_pos + months

    if end_pos >= len(df):
        raise ValueError(
            f"Not enough future data after {chosen_start.date()} "
            f"for a {months}-month path."
        )

    path_returns = monthly_returns.iloc[start_pos + 1 : start_pos + months + 1].values

    if len(path_returns) != months or np.any(pd.isna(path_returns)):
        raise ValueError(f"Invalid return path for {chosen_start}")

    return chosen_start, path_returns


def monthly_rate_from_total_return(total_return, months=MONTHS):
    """
    Convert total return into constant monthly return.
    """

    return (1 + total_return) ** (1 / months) - 1


def make_constant_return_path(total_return, months=MONTHS):
    """
    Constant monthly return path that compounds to total_return.
    """

    monthly_return = monthly_rate_from_total_return(total_return, months)
    return np.repeat(monthly_return, months)


def make_linear_drawdown_recovery_path(
    drawdown,
    final_total_return,
    bottom_month,
    months=MONTHS,
):
    """
    Synthetic path:
    - Decline linearly to drawdown by bottom_month
    - Then recover/decline to final_total_return by final month
    """

    prices = np.ones(months + 1)

    bottom_price = 1 + drawdown

    for month in range(1, bottom_month + 1):
        prices[month] = 1.0 + (bottom_price - 1.0) * (month / bottom_month)

    final_price = 1 + final_total_return
    recovery_months = months - bottom_month

    if recovery_months > 0:
        recovery_monthly = (final_price / bottom_price) ** (1 / recovery_months) - 1

        for month in range(bottom_month + 1, months + 1):
            prices[month] = prices[month - 1] * (1 + recovery_monthly)

    returns = prices[1:] / prices[:-1] - 1.0

    return returns


def make_melt_up_then_crash_path(
    melt_up_return=0.25,
    crash=-0.30,
    final_total_return=-0.0375,
    months=MONTHS,
):
    """
    Synthetic path:
    - First 8 months melt up
    - Next 6 months crash
    - Remaining months recover/decline to final_total_return
    """

    prices = np.ones(months + 1)

    melt_months = 8
    crash_months = 6
    recovery_months = months - melt_months - crash_months

    melt_monthly = (1 + melt_up_return) ** (1 / melt_months) - 1

    for month in range(1, melt_months + 1):
        prices[month] = prices[month - 1] * (1 + melt_monthly)

    crash_final = prices[melt_months] * (1 + crash)
    crash_monthly = (crash_final / prices[melt_months]) ** (1 / crash_months) - 1

    for month in range(melt_months + 1, melt_months + crash_months + 1):
        prices[month] = prices[month - 1] * (1 + crash_monthly)

    final_price = 1 + final_total_return

    if recovery_months > 0:
        recovery_monthly = (
            final_price / prices[melt_months + crash_months]
        ) ** (1 / recovery_months) - 1

        for month in range(melt_months + crash_months + 1, months + 1):
            prices[month] = prices[month - 1] * (1 + recovery_monthly)

    returns = prices[1:] / prices[:-1] - 1.0

    return returns


def run_stress_tests(
    df,
    starting_price,
    initial_investment=INITIAL_INVESTMENT,
    monthly_contribution=MONTHLY_CONTRIBUTION,
    months=MONTHS,
    base_24m_return=0.233,
):
    """
    Run historical and synthetic stress tests.
    """

    historical_scenarios = {
        "historical_2007_pre_GFC_peak": "2007-10-31",
        "historical_2008_crisis": "2008-08-31",
        "historical_2011_euro_debt_US_downgrade": "2011-07-31",
        "historical_2018_Q4_selloff": "2018-09-30",
        "historical_2020_covid_crash": "2020-02-29",
        "historical_2021_2022_inflation_bear": "2021-12-31",
        "historical_2023_AI_bull": "2023-01-31",
        "historical_2024_current_like": "2024-02-29",
    }

    rows = []

    for scenario_name, start_date in historical_scenarios.items():
        try:
            chosen_start, returns = get_forward_returns_from_start_date(
                df=df,
                start_date=start_date,
                months=months,
                price_col="spy_price",
            )

            result, _ = simulate_plan_from_returns(
                monthly_returns=returns,
                starting_price=starting_price,
                initial_investment=initial_investment,
                monthly_contribution=monthly_contribution,
            )

            result["scenario"] = scenario_name
            result["source"] = "historical"
            result["historical_start_date"] = chosen_start
            result["scenario_voo_return_24m"] = np.prod(1 + returns) - 1

            rows.append(result)

        except Exception as exc:
            print(f"Skipping {scenario_name}: {exc}")

    synthetic_scenarios = {
        "synthetic_flat_0pct": make_constant_return_path(0.00, months),
        "synthetic_step6_base_case": make_constant_return_path(base_24m_return, months),
        "synthetic_steady_plus_12pct": make_constant_return_path(0.12, months),
        "synthetic_steady_plus_24pct": make_constant_return_path(0.24, months),
        "synthetic_immediate_minus_10_recover_to_plus_8": make_linear_drawdown_recovery_path(
            drawdown=-0.10,
            final_total_return=0.08,
            bottom_month=3,
            months=months,
        ),
        "synthetic_immediate_minus_20_recover_to_flat": make_linear_drawdown_recovery_path(
            drawdown=-0.20,
            final_total_return=0.00,
            bottom_month=4,
            months=months,
        ),
        "synthetic_immediate_minus_30_partial_recovery": make_linear_drawdown_recovery_path(
            drawdown=-0.30,
            final_total_return=-0.10,
            bottom_month=6,
            months=months,
        ),
        "synthetic_1973_style_slow_minus_40": make_linear_drawdown_recovery_path(
            drawdown=-0.40,
            final_total_return=-0.20,
            bottom_month=18,
            months=months,
        ),
        "synthetic_melt_up_then_crash": make_melt_up_then_crash_path(
            melt_up_return=0.25,
            crash=-0.30,
            final_total_return=-0.0375,
            months=months,
        ),
    }

    for scenario_name, returns in synthetic_scenarios.items():
        result, _ = simulate_plan_from_returns(
            monthly_returns=returns,
            starting_price=starting_price,
            initial_investment=initial_investment,
            monthly_contribution=monthly_contribution,
        )

        result["scenario"] = scenario_name
        result["source"] = "synthetic"
        result["historical_start_date"] = pd.NaT
        result["scenario_voo_return_24m"] = np.prod(1 + returns) - 1

        rows.append(result)

    stress_results = pd.DataFrame(rows)

    stress_results = stress_results.sort_values("ending_gain").reset_index(drop=True)

    return stress_results