import pandas as pd

from voo_forecast.features import future_return, future_max_drawdown


def test_future_return_one_period():
    s = pd.Series([100.0, 110.0, 121.0])
    result = future_return(s, 1)

    assert round(result.iloc[0], 2) == 0.10
    assert round(result.iloc[1], 2) == 0.10
    assert pd.isna(result.iloc[2])


def test_future_max_drawdown():
    s = pd.Series([100.0, 90.0, 95.0, 80.0])
    result = future_max_drawdown(s, 2)

    assert round(result.iloc[0], 2) == -0.10
    assert round(result.iloc[1], 2) == -0.16
    assert pd.isna(result.iloc[2])