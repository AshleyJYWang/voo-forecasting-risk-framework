from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

START_DATE = "1993-01-01"
END_DATE = pd.Timestamp.today().strftime("%Y-%m-%d")

YAHOO_ONLY_DATA_PATH = PROCESSED_DIR / "voo_model_monthly_yahoo_only.csv"
YAHOO_CLEANED_DATA_PATH = PROCESSED_DIR / "voo_model_monthly_yahoo_only_cleaned.csv"
YAHOO_FRED_DATA_PATH = PROCESSED_DIR / "voo_model_monthly_yahoo_fred.csv"

TICKERS = [
    "SPY",
    "VOO",
    "^GSPC",
    "^VIX",
    "^TNX",
    "^IRX",
    "HYG",
    "LQD",
    "IWM",
    "QQQ",
    "RSP",
    "CL=F",
    "DX-Y.NYB",
]

REGRESSION_TARGETS = [
    "target_return_12m",
    "target_return_24m",
    "target_max_drawdown_12m",
    "target_max_drawdown_24m",
]

PROBABILITY_TARGETS = [
    "target_negative_12m",
    "target_negative_24m",
    "target_drawdown_10pct_12m",
    "target_drawdown_20pct_12m",
    "target_drawdown_30pct_24m",
]

FEATURE_COLS = [
    "spy_return_3m",
    "spy_return_6m",
    "spy_return_12m",
    "spy_drawdown_from_12m_high",
    "spy_drawdown_from_36m_high",
    "spy_distance_to_10m_ma",
    "spy_vol_6m_ann",
    "spy_vol_12m_ann",
    "vix",
    "vix_change_3m",
    "treasury_10y_yahoo",
    "tbill_13w_yahoo",
    "yield_curve_10y_13w",
    "treasury_10y_change_3m",
    "hyg_lqd_ratio",
    "hyg_lqd_return_6m",
    "rsp_spy_return_6m",
    "iwm_spy_return_6m",
    "qqq_spy_return_6m",
    "oil_return_3m",
    "oil_return_12m",
    "dollar_return_3m",
    "dollar_return_12m",
]

INITIAL_INVESTMENT = 3500.0
MONTHLY_CONTRIBUTION = 170.0
MONTHS = 24
RANDOM_SEED = 42