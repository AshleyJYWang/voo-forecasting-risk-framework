import pandas as pd
import yfinance as yf
import os
import time
from fredapi import Fred
from voo_forecast.config import START_DATE, END_DATE, RAW_DIR

def download_yahoo_adjusted_close(tickers, start, end):
    """
    Download adjusted daily close data from Yahoo Finance.

    auto_adjust=True means the returned Close is adjusted for dividends/splits.
    """
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = tickers

    close.index = pd.to_datetime(close.index)
    close = close.sort_index()

    return close


def normalize_yield_series(s):
    """
    Yahoo yield index tickers are inconsistent.
    ^TNX is often quoted as 10x the yield, e.g. 44.5 = 4.45%.
    This normalizes obvious 10x yield series.
    """
    s = s.copy()

    median_val = s.dropna().median()

    if median_val > 20:
        return s / 10.0

    return s

import pandas as pd


def load_monthly_dataset(path):
    return pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()


def save_dataset(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def get_fred_client():
    api_key = os.getenv("FRED_API_KEY")

    if not api_key:
        raise RuntimeError(
            "FRED_API_KEY not found.\n"
            "Set it in terminal:\n"
            'export FRED_API_KEY="your_key_here"\n'
            "Then restart Jupyter."
        )

    return Fred(api_key=api_key)


def download_one_fred_series(
    fred,
    series_id,
    start=START_DATE,
    end=END_DATE,
    max_retries=3,
    sleep_seconds=3,
    use_cache=True,
):
    """
    Download one FRED series through fredapi and cache it.
    """

    cache_path = RAW_DIR / f"fred_{series_id}.csv"

    if use_cache and cache_path.exists():
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        cached = cached.set_index("date")[series_id]
        cached.name = series_id
        print(f"Loaded {series_id} from cache, rows={len(cached)}")
        return cached

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            print(f"Downloading {series_id}, attempt {attempt}/{max_retries}")

            s = fred.get_series(
                series_id,
                observation_start=start,
                observation_end=end,
            )

            s.index = pd.to_datetime(s.index)
            s = s.sort_index()
            s.name = series_id

            out = s.rename("value").reset_index()
            out.columns = ["date", series_id]
            out.to_csv(cache_path, index=False)

            print(f"Downloaded {series_id}, rows={len(s)}")
            return s

        except Exception as e:
            last_error = e
            print(f"Failed {series_id}: {e}")
            time.sleep(sleep_seconds * attempt)

    raise RuntimeError(f"Failed to download {series_id}") from last_error