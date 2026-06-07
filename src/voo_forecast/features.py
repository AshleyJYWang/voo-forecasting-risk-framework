def safe_pct_change(series, periods):
    return series.pct_change(periods)


def future_return(price_series, months):
    """
    Future return over N monthly periods.
    """
    return price_series.shift(-months) / price_series - 1.0


def future_max_drawdown(price_series, months):
    """
    Maximum drawdown over next N months using monthly prices.
    """
    values = []

    for i in range(len(price_series)):
        window = price_series.iloc[i : i + months + 1]

        if len(window) < months + 1:
            values.append(np.nan)
            continue

        running_max = window.cummax()
        drawdowns = window / running_max - 1.0
        values.append(drawdowns.min())

    return pd.Series(values, index=price_series.index)

import numpy as np
import pandas as pd


def build_yahoo_features(prices_monthly):
    spy = prices_monthly["SPY"]
    voo = prices_monthly["VOO"]
    gspc = prices_monthly["^GSPC"]

    vix = prices_monthly["^VIX"]
    tnx = prices_monthly["^TNX"]
    irx = prices_monthly["^IRX"]

    hyg = prices_monthly["HYG"]
    lqd = prices_monthly["LQD"]
    iwm = prices_monthly["IWM"]
    qqq = prices_monthly["QQQ"]
    rsp = prices_monthly["RSP"]
    oil = prices_monthly["CL=F"]
    dxy = prices_monthly["DX-Y.NYB"]

    features = pd.DataFrame(index=prices_monthly.index)

    features["spy_price"] = spy
    features["voo_price"] = voo
    features["sp500_index"] = gspc

    features["spy_return_1m"] = safe_pct_change(spy, 1)
    features["spy_return_3m"] = safe_pct_change(spy, 3)
    features["spy_return_6m"] = safe_pct_change(spy, 6)
    features["spy_return_12m"] = safe_pct_change(spy, 12)

    features["spy_vol_3m_ann"] = features["spy_return_1m"].rolling(3).std() * np.sqrt(12)
    features["spy_vol_6m_ann"] = features["spy_return_1m"].rolling(6).std() * np.sqrt(12)
    features["spy_vol_12m_ann"] = features["spy_return_1m"].rolling(12).std() * np.sqrt(12)

    features["spy_drawdown_from_12m_high"] = spy / spy.rolling(12).max() - 1.0
    features["spy_drawdown_from_36m_high"] = spy / spy.rolling(36).max() - 1.0

    features["spy_10m_ma"] = spy.rolling(10).mean()
    features["spy_above_10m_ma"] = (spy > features["spy_10m_ma"]).astype(float)
    features["spy_distance_to_10m_ma"] = spy / features["spy_10m_ma"] - 1.0

    features["vix"] = vix
    features["vix_change_3m"] = vix - vix.shift(3)

    features["treasury_10y_yahoo"] = tnx
    features["tbill_13w_yahoo"] = irx
    features["yield_curve_10y_13w"] = tnx - irx
    features["treasury_10y_change_3m"] = tnx - tnx.shift(3)

    features["hyg_lqd_ratio"] = hyg / lqd
    features["hyg_lqd_return_3m"] = safe_pct_change(features["hyg_lqd_ratio"], 3)
    features["hyg_lqd_return_6m"] = safe_pct_change(features["hyg_lqd_ratio"], 6)

    features["rsp_spy_ratio"] = rsp / spy
    features["rsp_spy_return_6m"] = safe_pct_change(features["rsp_spy_ratio"], 6)

    features["iwm_spy_ratio"] = iwm / spy
    features["iwm_spy_return_6m"] = safe_pct_change(features["iwm_spy_ratio"], 6)

    features["qqq_spy_ratio"] = qqq / spy
    features["qqq_spy_return_6m"] = safe_pct_change(features["qqq_spy_ratio"], 6)

    features["oil_price"] = oil
    features["oil_return_3m"] = safe_pct_change(oil, 3)
    features["oil_return_12m"] = safe_pct_change(oil, 12)

    features["dollar_index"] = dxy
    features["dollar_return_3m"] = safe_pct_change(dxy, 3)
    features["dollar_return_12m"] = safe_pct_change(dxy, 12)

    return features

def build_targets(spy):
    targets = pd.DataFrame(index=spy.index)

    targets["target_return_1m"] = future_return(spy, 1)
    targets["target_return_3m"] = future_return(spy, 3)
    targets["target_return_6m"] = future_return(spy, 6)
    targets["target_return_12m"] = future_return(spy, 12)
    targets["target_return_24m"] = future_return(spy, 24)

    targets["target_negative_12m"] = np.where(
        targets["target_return_12m"].notna(),
        (targets["target_return_12m"] < 0).astype(float),
        np.nan,
    )

    targets["target_negative_24m"] = np.where(
        targets["target_return_24m"].notna(),
        (targets["target_return_24m"] < 0).astype(float),
        np.nan,
    )

    targets["target_max_drawdown_12m"] = future_max_drawdown(spy, 12)
    targets["target_max_drawdown_24m"] = future_max_drawdown(spy, 24)

    targets["target_drawdown_10pct_12m"] = np.where(
        targets["target_max_drawdown_12m"].notna(),
        (targets["target_max_drawdown_12m"] <= -0.10).astype(float),
        np.nan,
    )

    targets["target_drawdown_20pct_12m"] = np.where(
        targets["target_max_drawdown_12m"].notna(),
        (targets["target_max_drawdown_12m"] <= -0.20).astype(float),
        np.nan,
    )

    targets["target_drawdown_30pct_24m"] = np.where(
        targets["target_max_drawdown_24m"].notna(),
        (targets["target_max_drawdown_24m"] <= -0.30).astype(float),
        np.nan,
    )

    return targets