import pandas as pd

RETURN_TARGETS = [
    "target_return_12m",
    "target_return_24m",
]

PROBABILITY_TARGETS = [
    "target_negative_12m",
    "target_negative_24m",
    "target_drawdown_10pct_12m",
    "target_drawdown_20pct_12m",
    "target_drawdown_30pct_24m",
]

DRAWDOWN_TARGETS = [
    "target_max_drawdown_12m",
    "target_max_drawdown_24m",
]

def fmt_pct(x):
    if pd.isna(x):
        return ""
    return f"{x * 100:.1f}%"


def fmt_money(x):
    if pd.isna(x):
        return ""
    return f"${x:,.0f}"

def format_pct(x):
    if pd.isna(x):
        return ""

    return f"{x * 100:.1f}%"


def classify_signal(row):
    """
    Human-readable interpretation.
    """

    target = row["target"]
    value = row["blended_forecast"]

    if pd.isna(value):
        return "insufficient data"

    if target in RETURN_TARGETS:
        if value >= 0.20:
            return "strong positive expected return"
        elif value >= 0.08:
            return "moderate positive expected return"
        elif value >= 0.00:
            return "low positive expected return"
        else:
            return "negative expected return"

    if target in PROBABILITY_TARGETS:
        if value >= 0.40:
            return "high risk"
        elif value >= 0.20:
            return "elevated risk"
        elif value >= 0.10:
            return "moderate risk"
        else:
            return "low risk"

    if target in DRAWDOWN_TARGETS:
        if value <= -0.20:
            return "large expected drawdown risk"
        elif value <= -0.12:
            return "moderate drawdown risk"
        else:
            return "normal drawdown risk"

    return ""
