import pandas as pd

from voo_forecast.models import get_horizon_aware_train_data


def test_horizon_aware_training_excludes_unknown_future_labels():
    dates = pd.date_range("2020-01-31", periods=36, freq="ME")

    df = pd.DataFrame(
        {
            "feature": range(36),
            "target_return_12m": range(36),
        },
        index=dates,
    )

    X_train, y_train = get_horizon_aware_train_data(
        df=df,
        feature_cols=["feature"],
        target_col="target_return_12m",
        test_date=pd.Timestamp("2022-12-31"),
        horizon_months=12,
    )

    assert y_train.index.max() <= pd.Timestamp("2021-12-31")
    assert X_train.index.max() <= pd.Timestamp("2021-12-31")