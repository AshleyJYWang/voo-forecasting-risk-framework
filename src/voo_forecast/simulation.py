def robust_scaled_distance(X_hist, x_current):
    """
    Robust distance using median/IQR.
    """

    med = X_hist.median(axis=0)
    q25 = X_hist.quantile(0.25, axis=0)
    q75 = X_hist.quantile(0.75, axis=0)
    iqr = (q75 - q25).replace(0, np.nan)

    std = X_hist.std(axis=0).replace(0, np.nan)
    scale = iqr.fillna(std).fillna(1.0)

    X_scaled = (X_hist - med) / scale
    x_scaled = (x_current - med) / scale

    diff = X_scaled - x_scaled

    return np.sqrt((diff ** 2).mean(axis=1))


def summarize_numeric(series):
    return pd.Series({
        "mean": series.mean(),
        "std": series.std(),
        "p01": series.quantile(0.01),
        "p05": series.quantile(0.05),
        "p10": series.quantile(0.10),
        "p25": series.quantile(0.25),
        "median": series.quantile(0.50),
        "p75": series.quantile(0.75),
        "p90": series.quantile(0.90),
        "p95": series.quantile(0.95),
        "p99": series.quantile(0.99),
        "min": series.min(),
        "max": series.max(),
    })

import numpy as np
import pandas as pd


def robust_scaled_distance(X_hist, x_current):
    """
    Distance between historical rows and today's row,
    scaled by median/IQR so one noisy feature does not dominate.
    """
    med = X_hist.median(axis=0)
    q25 = X_hist.quantile(0.25, axis=0)
    q75 = X_hist.quantile(0.75, axis=0)

    iqr = (q75 - q25).replace(0, np.nan)
    std = X_hist.std(axis=0).replace(0, np.nan)
    scale = iqr.fillna(std).fillna(1.0)

    X_scaled = (X_hist - med) / scale
    x_scaled = (x_current - med) / scale

    diff = X_scaled - x_scaled
    return np.sqrt((diff**2).mean(axis=1))


def summarize_numeric(series):
    """
    Create percentile summary for one numeric simulation output.
    """
    return pd.Series(
        {
            "mean": series.mean(),
            "std": series.std(),
            "p01": series.quantile(0.01),
            "p05": series.quantile(0.05),
            "p10": series.quantile(0.10),
            "p25": series.quantile(0.25),
            "median": series.quantile(0.50),
            "p75": series.quantile(0.75),
            "p90": series.quantile(0.90),
            "p95": series.quantile(0.95),
            "p99": series.quantile(0.99),
            "min": series.min(),
            "max": series.max(),
        }
    )


def build_historical_forward_paths(df, months=24, price_col="spy_price"):
    """
    Build historical forward return paths.

    Example:
    For each month in history, collect the next 24 monthly SPY returns.
    Each row becomes one possible historical future path.
    """
    monthly_returns = df[price_col].pct_change()

    valid_start_dates = []
    path_rows = []

    dates = list(df.index)

    for i, start_date in enumerate(dates):
        end_i = i + months

        if end_i >= len(dates):
            continue

        future_returns = monthly_returns.iloc[i + 1 : i + months + 1].values

        if len(future_returns) != months:
            continue

        if np.any(pd.isna(future_returns)):
            continue

        valid_start_dates.append(start_date)
        path_rows.append(future_returns)

    path_matrix = np.array(path_rows)
    valid_start_dates = pd.Index(valid_start_dates)

    return valid_start_dates, path_matrix


def get_analog_path_matrix(
    df,
    valid_start_dates,
    path_matrix,
    feature_cols,
    analog_k=40,
):
    """
    Find historical periods most similar to the latest market setup.
    Return the 24-month return paths that followed those periods.
    """
    latest_date = df.index.max()

    candidate_features = df.loc[valid_start_dates, feature_cols].copy()
    current_features = df.loc[latest_date, feature_cols].copy()

    medians = candidate_features.median(axis=0)
    candidate_features = candidate_features.fillna(medians)
    current_features = current_features.fillna(medians)

    distances = robust_scaled_distance(candidate_features, current_features)

    analog_rank_df = pd.DataFrame(
        {
            "start_date": valid_start_dates,
            "analog_distance": distances.values,
        }
    ).sort_values("analog_distance")

    analog_dates = pd.Index(analog_rank_df.head(analog_k)["start_date"])

    analog_indices = [valid_start_dates.get_loc(d) for d in analog_dates]

    analog_path_matrix = path_matrix[analog_indices]

    return analog_path_matrix, analog_rank_df


def get_regime_path_matrix(
    df,
    valid_start_dates,
    path_matrix,
    regime_match_cols,
    min_paths=10,
):
    """
    Find historical paths that match today's broad regime.

    If too few matches exist, fall back to all historical paths.
    """
    latest_date = df.index.max()
    current_regime_values = df.loc[latest_date, regime_match_cols].to_dict()

    regime_mask = pd.Series(True, index=valid_start_dates)

    for col in regime_match_cols:
        regime_mask = regime_mask & (
            df.loc[valid_start_dates, col].astype(str)
            == str(current_regime_values[col])
        )

    regime_dates = valid_start_dates[regime_mask.values]
    regime_indices = [valid_start_dates.get_loc(d) for d in regime_dates]

    regime_path_matrix = path_matrix[regime_indices]

    if len(regime_path_matrix) < min_paths:
        regime_path_matrix = path_matrix.copy()

    return regime_path_matrix, current_regime_values


def simulate_account_paths(
    simulated_return_paths,
    latest_voo_price,
    initial_investment=3500.0,
    monthly_contribution=170.0,
):
    """
    Simulate account value and VOO price paths.

    Contribution assumption:
    - Initial investment happens at month 0.
    - Monthly contribution is added at the beginning of each month.
    - That contribution participates in that month's return.
    """
    n_sims, months = simulated_return_paths.shape

    account_values = np.zeros((n_sims, months + 1))
    cumulative_contributions = np.zeros((n_sims, months + 1))
    market_price_paths = np.zeros((n_sims, months + 1))

    account_values[:, 0] = initial_investment
    cumulative_contributions[:, 0] = initial_investment
    market_price_paths[:, 0] = latest_voo_price

    for m in range(1, months + 1):
        r = simulated_return_paths[:, m - 1]

        market_price_paths[:, m] = market_price_paths[:, m - 1] * (1 + r)

        cumulative_contributions[:, m] = (
            cumulative_contributions[:, m - 1] + monthly_contribution
        )

        account_before_return = account_values[:, m - 1] + monthly_contribution
        account_values[:, m] = account_before_return * (1 + r)

    return account_values, cumulative_contributions, market_price_paths


def run_monte_carlo_simulation(
    df,
    feature_cols,
    regime_match_cols,
    months=24,
    n_sims=20000,
    initial_investment=3500.0,
    monthly_contribution=170.0,
    source_weights=None,
    analog_k=40,
    random_seed=42,
):
    """
    Main Monte Carlo function.

    Returns:
    - outcomes
    - summary
    - probability_summary
    - sample_paths
    - analog_rank_df
    """
    if source_weights is None:
        source_weights = {
            "all_history": 0.50,
            "analog": 0.30,
            "regime": 0.20,
        }

    latest_date = df.index.max()
    latest_voo_price = df.loc[latest_date, "voo_price"]

    valid_start_dates, path_matrix = build_historical_forward_paths(
        df=df,
        months=months,
        price_col="spy_price",
    )

    analog_path_matrix, analog_rank_df = get_analog_path_matrix(
        df=df,
        valid_start_dates=valid_start_dates,
        path_matrix=path_matrix,
        feature_cols=feature_cols,
        analog_k=analog_k,
    )

    regime_path_matrix, current_regime_values = get_regime_path_matrix(
        df=df,
        valid_start_dates=valid_start_dates,
        path_matrix=path_matrix,
        regime_match_cols=regime_match_cols,
    )

    rng = np.random.default_rng(random_seed)

    source_names = list(source_weights.keys())
    source_probs = np.array([source_weights[s] for s in source_names], dtype=float)
    source_probs = source_probs / source_probs.sum()

    source_to_matrix = {
        "all_history": path_matrix,
        "analog": analog_path_matrix,
        "regime": regime_path_matrix,
    }

    simulated_return_paths = np.zeros((n_sims, months))
    simulated_sources = []

    for sim in range(n_sims):
        source = rng.choice(source_names, p=source_probs)
        pool = source_to_matrix[source]

        sampled_idx = rng.integers(0, len(pool))
        simulated_return_paths[sim, :] = pool[sampled_idx, :]
        simulated_sources.append(source)

    simulated_sources = np.array(simulated_sources)

    account_values, cumulative_contributions, market_price_paths = simulate_account_paths(
        simulated_return_paths=simulated_return_paths,
        latest_voo_price=latest_voo_price,
        initial_investment=initial_investment,
        monthly_contribution=monthly_contribution,
    )

    total_contributed = initial_investment + monthly_contribution * months

    ending_values = account_values[:, -1]
    ending_gains = ending_values - total_contributed
    ending_return_on_contributed = ending_values / total_contributed - 1.0

    ending_voo_prices = market_price_paths[:, -1]
    voo_price_returns_24m = ending_voo_prices / latest_voo_price - 1.0

    running_market_peak = np.maximum.accumulate(market_price_paths, axis=1)
    market_drawdowns = market_price_paths / running_market_peak - 1.0
    max_market_drawdown = market_drawdowns.min(axis=1)

    account_surplus_vs_contributions = account_values - cumulative_contributions
    min_account_surplus = account_surplus_vs_contributions.min(axis=1)

    ever_below_contributions = min_account_surplus < 0
    ending_below_contributions = ending_values < total_contributed

    outcomes = pd.DataFrame(
        {
            "sim_id": np.arange(n_sims),
            "source": simulated_sources,
            "ending_value": ending_values,
            "total_contributed": total_contributed,
            "ending_gain": ending_gains,
            "ending_return_on_contributed": ending_return_on_contributed,
            "ending_voo_price": ending_voo_prices,
            "voo_price_return_24m": voo_price_returns_24m,
            "max_market_drawdown": max_market_drawdown,
            "min_account_surplus": min_account_surplus,
            "ever_below_contributions": ever_below_contributions,
            "ending_below_contributions": ending_below_contributions,
        }
    )

    summary = pd.DataFrame(
        {
            "ending_value": summarize_numeric(outcomes["ending_value"]),
            "ending_gain": summarize_numeric(outcomes["ending_gain"]),
            "ending_return_on_contributed": summarize_numeric(
                outcomes["ending_return_on_contributed"]
            ),
            "ending_voo_price": summarize_numeric(outcomes["ending_voo_price"]),
            "voo_price_return_24m": summarize_numeric(
                outcomes["voo_price_return_24m"]
            ),
            "max_market_drawdown": summarize_numeric(
                outcomes["max_market_drawdown"]
            ),
            "min_account_surplus": summarize_numeric(
                outcomes["min_account_surplus"]
            ),
        }
    )

    probability_summary = pd.DataFrame(
        [
            {
                "metric": "Probability account ends below total contributions",
                "probability": outcomes["ending_below_contributions"].mean(),
            },
            {
                "metric": "Probability account is ever below contributions during 24m",
                "probability": outcomes["ever_below_contributions"].mean(),
            },
            {
                "metric": "Probability VOO price is lower after 24m",
                "probability": (outcomes["voo_price_return_24m"] < 0).mean(),
            },
            {
                "metric": "Probability VOO has -10% drawdown during 24m",
                "probability": (outcomes["max_market_drawdown"] <= -0.10).mean(),
            },
            {
                "metric": "Probability VOO has -20% drawdown during 24m",
                "probability": (outcomes["max_market_drawdown"] <= -0.20).mean(),
            },
            {
                "metric": "Probability VOO has -30% drawdown during 24m",
                "probability": (outcomes["max_market_drawdown"] <= -0.30).mean(),
            },
            {
                "metric": "Probability ending gain is at least $500",
                "probability": (outcomes["ending_gain"] >= 500).mean(),
            },
            {
                "metric": "Probability ending gain is at least $1,000",
                "probability": (outcomes["ending_gain"] >= 1000).mean(),
            },
        ]
    )

    probability_summary["probability_pct"] = probability_summary["probability"].apply(
        lambda x: f"{x * 100:.1f}%"
    )

    sample_paths = build_sample_paths(
        rng=rng,
        account_values=account_values,
        cumulative_contributions=cumulative_contributions,
        market_price_paths=market_price_paths,
        simulated_sources=simulated_sources,
        sample_path_count=200,
    )

    return {
        "outcomes": outcomes,
        "summary": summary,
        "probability_summary": probability_summary,
        "sample_paths": sample_paths,
        "analog_rank": analog_rank_df,
        "current_regime_values": current_regime_values,
    }


def build_sample_paths(
    rng,
    account_values,
    cumulative_contributions,
    market_price_paths,
    simulated_sources,
    sample_path_count=200,
):
    """
    Save only a small number of paths so the CSV does not become huge.
    """
    n_sims = account_values.shape[0]
    months = account_values.shape[1] - 1

    sample_path_count = min(sample_path_count, n_sims)
    sample_ids = rng.choice(np.arange(n_sims), size=sample_path_count, replace=False)

    sample_path_rows = []

    for sim_id in sample_ids:
        for m in range(months + 1):
            sample_path_rows.append(
                {
                    "sim_id": sim_id,
                    "month": m,
                    "source": simulated_sources[sim_id],
                    "account_value": account_values[sim_id, m],
                    "cumulative_contributions": cumulative_contributions[sim_id, m],
                    "voo_price": market_price_paths[sim_id, m],
                }
            )

    return pd.DataFrame(sample_path_rows)