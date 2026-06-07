"""
Build the final monthly VOO/SPY modeling dataset.

Outputs:
- data/raw/yahoo_prices_daily.csv
- data/raw/fred_all_raw_combined.csv
- data/processed/voo_model_monthly_yahoo_only.csv
- data/processed/voo_model_monthly_yahoo_fred.csv
"""

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from voo_forecast.config import (
    START_DATE,
    END_DATE,
    RAW_DIR,
    PROCESSED_DIR,
    TICKERS,
    YAHOO_ONLY_DATA_PATH,
    YAHOO_FRED_DATA_PATH,
)

from voo_forecast.data import (
    download_yahoo_adjusted_close,
    get_fred_client,
    download_one_fred_series,
)

from voo_forecast.features import (
    build_yahoo_features,
    build_targets,
)


FRED_SERIES = {
    "DGS10": "fred_treasury_10y",
    "DGS2": "fred_treasury_2y",
    "FEDFUNDS": "fred_fed_funds",
    "CPIAUCSL": "fred_cpi",
    "CORESTICKM159SFRBATL": "fred_sticky_cpi_yoy",
    "UNRATE": "fred_unemployment_rate",
    "PAYEMS": "fred_nonfarm_payrolls",
    "VIXCLS": "fred_vix",
    "BAMLH0A0HYM2": "fred_high_yield_spread",
    "T10YIE": "fred_breakeven_10y",
}


def download_fred_macro_data(use_cache=True):
    """
    Download all FRED macro series using fredapi and combine them.
    """

    fred = get_fred_client()
    series_list = []

    for series_id, clean_name in FRED_SERIES.items():
        print(f"FRED: {series_id} -> {clean_name}")

        s = download_one_fred_series(
            fred=fred,
            series_id=series_id,
            start=START_DATE,
            end=END_DATE,
            use_cache=use_cache,
        )

        s.name = clean_name
        series_list.append(s)

    fred_raw = pd.concat(series_list, axis=1).sort_index()
    fred_raw.index.name = "date"

    out_path = RAW_DIR / "fred_all_raw_combined.csv"
    fred_raw.to_csv(out_path)

    print("Saved:", out_path)
    print("FRED shape:", fred_raw.shape)

    return fred_raw


def build_fred_macro_features(fred_raw):
    """
    Convert raw daily/monthly FRED data to monthly macro features.

    Important:
    All macro features are lagged by one month to reduce look-ahead bias.
    """

    fred_monthly = fred_raw.resample("ME").last()

    macro = pd.DataFrame(index=fred_monthly.index)

    macro["fred_treasury_10y"] = fred_monthly["fred_treasury_10y"]
    macro["fred_treasury_2y"] = fred_monthly["fred_treasury_2y"]
    macro["fred_yield_curve_10y_2y"] = (
        macro["fred_treasury_10y"] - macro["fred_treasury_2y"]
    )

    macro["fred_fed_funds"] = fred_monthly["fred_fed_funds"]
    macro["fred_fed_funds_change_6m"] = (
        macro["fred_fed_funds"] - macro["fred_fed_funds"].shift(6)
    )

    macro["fred_treasury_10y_change_3m"] = (
        macro["fred_treasury_10y"] - macro["fred_treasury_10y"].shift(3)
    )

    macro["fred_cpi_yoy"] = fred_monthly["fred_cpi"].pct_change(12) * 100

    macro["fred_cpi_3m_annualized"] = (
        (fred_monthly["fred_cpi"] / fred_monthly["fred_cpi"].shift(3)) ** 4 - 1
    ) * 100

    macro["fred_sticky_cpi_yoy"] = fred_monthly["fred_sticky_cpi_yoy"]

    macro["fred_unemployment_rate"] = fred_monthly["fred_unemployment_rate"]

    macro["fred_unemployment_change_3m"] = (
        macro["fred_unemployment_rate"] - macro["fred_unemployment_rate"].shift(3)
    )

    macro["fred_unemployment_change_12m"] = (
        macro["fred_unemployment_rate"] - macro["fred_unemployment_rate"].shift(12)
    )

    macro["fred_payroll_growth_3m_annualized"] = (
        (
            fred_monthly["fred_nonfarm_payrolls"]
            / fred_monthly["fred_nonfarm_payrolls"].shift(3)
        )
        ** 4
        - 1
    ) * 100

    macro["fred_payroll_growth_12m"] = (
        fred_monthly["fred_nonfarm_payrolls"].pct_change(12) * 100
    )

    macro["fred_vix"] = fred_monthly["fred_vix"]

    macro["fred_high_yield_spread"] = fred_monthly["fred_high_yield_spread"]

    macro["fred_high_yield_spread_change_3m"] = (
        macro["fred_high_yield_spread"] - macro["fred_high_yield_spread"].shift(3)
    )

    macro["fred_breakeven_10y"] = fred_monthly["fred_breakeven_10y"]

    macro["fred_real_10y_proxy"] = (
        macro["fred_treasury_10y"] - macro["fred_breakeven_10y"]
    )

    macro["fred_real_10y_proxy_change_3m"] = (
        macro["fred_real_10y_proxy"] - macro["fred_real_10y_proxy"].shift(3)
    )

    macro_lagged = macro.shift(1)
    macro_lagged.columns = [f"{col}_lag1m" for col in macro_lagged.columns]

    return macro_lagged


def repair_probability_targets(df):
    """
    Rebuild binary probability targets so unknown future outcomes remain NaN.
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


def add_regime_labels(df):
    """
    Add broad market regime labels used in simulation/policy.
    """

    df = df.copy()

    df["regime_momentum"] = np.where(
        df["spy_above_10m_ma"] == 1,
        "above_10m_ma",
        "below_10m_ma",
    )

    df["regime_vix"] = pd.cut(
        df["vix"],
        bins=[-np.inf, 15, 25, np.inf],
        labels=["low_vix_<15", "normal_vix_15_25", "high_vix_>25"],
    ).astype(str)

    df["regime_10y_yield"] = pd.cut(
        df["treasury_10y_yahoo"],
        bins=[-np.inf, 3, 4.5, np.inf],
        labels=["low_10y_<3", "mid_10y_3_4.5", "high_10y_>4.5"],
    ).astype(str)

    df["regime_yield_curve"] = np.where(
        df["yield_curve_10y_13w"] < 0,
        "inverted_curve",
        "positive_curve",
    )

    df["regime_credit"] = np.where(
        df["hyg_lqd_return_6m"] < 0,
        "credit_weakening",
        "credit_improving",
    )

    df["regime_breadth"] = np.where(
        df["rsp_spy_return_6m"] > 0,
        "equal_weight_leading",
        "cap_weight_leading",
    )

    df["regime_tech"] = np.where(
        df["qqq_spy_return_6m"] > 0,
        "tech_leading",
        "tech_lagging",
    )

    df["regime_oil"] = pd.cut(
        df["oil_return_12m"],
        bins=[-np.inf, -0.20, 0.20, np.inf],
        labels=["oil_down_20pct", "oil_normal", "oil_up_20pct"],
    ).astype(str)

    return df


def main():
    load_dotenv()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Yahoo data...")
    prices_daily = download_yahoo_adjusted_close(TICKERS, START_DATE, END_DATE)
    prices_daily.to_csv(RAW_DIR / "yahoo_prices_daily.csv")

    print("Building Yahoo monthly features...")
    prices_monthly = prices_daily.resample("ME").last()

    features = build_yahoo_features(prices_monthly)
    targets = build_targets(prices_monthly["SPY"])

    yahoo_dataset = features.join(targets)
    yahoo_dataset = repair_probability_targets(yahoo_dataset)
    yahoo_dataset = add_regime_labels(yahoo_dataset)

    required_cols = [
        "spy_price",
        "voo_price",
        "spy_return_12m",
        "spy_vol_12m_ann",
        "vix",
        "treasury_10y_yahoo",
        "hyg_lqd_ratio",
    ]

    yahoo_dataset = yahoo_dataset.dropna(subset=required_cols)
    yahoo_dataset.to_csv(YAHOO_ONLY_DATA_PATH, index_label="Date")

    print("Saved Yahoo-only dataset:", YAHOO_ONLY_DATA_PATH)
    print("Yahoo-only shape:", yahoo_dataset.shape)

    print("Downloading FRED macro data...")
    fred_raw = download_fred_macro_data(use_cache=True)

    print("Building lagged FRED macro features...")
    fred_macro = build_fred_macro_features(fred_raw)

    final_dataset = yahoo_dataset.join(fred_macro, how="left")
    final_dataset = repair_probability_targets(final_dataset)
    final_dataset = add_regime_labels(final_dataset)

    final_dataset.to_csv(YAHOO_FRED_DATA_PATH, index_label="Date")

    print("Saved final Yahoo + FRED dataset:", YAHOO_FRED_DATA_PATH)
    print("Final shape:", final_dataset.shape)
    print(final_dataset.tail())


if __name__ == "__main__":
    main()