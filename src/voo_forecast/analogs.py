
def robust_scale_against_history(X_hist, x_latest):
    """
    Robust scaling using median and IQR from historical candidate set.

    This avoids letting one extreme feature dominate the distance calculation.
    """

    med = X_hist.median(axis=0)
    q25 = X_hist.quantile(0.25, axis=0)
    q75 = X_hist.quantile(0.75, axis=0)
    iqr = q75 - q25

    # Avoid division by zero.
    iqr = iqr.replace(0, np.nan)

    # If IQR is missing/zero, fall back to std; then 1.
    std = X_hist.std(axis=0).replace(0, np.nan)
    scale = iqr.fillna(std).fillna(1.0)

    X_scaled = (X_hist - med) / scale
    latest_scaled = (x_latest - med) / scale

    return X_scaled, latest_scaled



def robust_scaled_distance(X_hist, x_current):
    """
    Distance with median/IQR scaling.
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



def get_nearest_analogs(df, feature_cols, target_col, latest_date, k_max=40):
    """
    Find historical rows most similar to the latest row.

    Candidate rows must have known target value.
    """

    candidates = df[df[target_col].notna()].copy()

    if len(candidates) == 0:
        return pd.DataFrame()

    X_hist = candidates[feature_cols].copy()
    x_latest = df.loc[latest_date, feature_cols].copy()

    # Median imputation using only candidate history.
    medians = X_hist.median(axis=0)
    X_hist = X_hist.fillna(medians)
    x_latest = x_latest.fillna(medians)

    X_scaled, latest_scaled = robust_scale_against_history(X_hist, x_latest)

    diff = X_scaled - latest_scaled
    distances = np.sqrt((diff ** 2).mean(axis=1))

    analogs = candidates.copy()
    analogs["analog_distance"] = distances
    analogs["target"] = target_col
    analogs["rank"] = analogs["analog_distance"].rank(method="first")

    analogs = analogs.sort_values("analog_distance").head(k_max)

    keep_cols = (
        ["target", "rank", "analog_distance"]
        + feature_cols
        + [target_col]
    )

    return analogs[keep_cols]



def analog_predict(
    df,
    feature_cols,
    target_col,
    test_date,
    k,
):
    """
    Predict target at test_date by averaging k nearest historical analogs.
    """

    candidates = get_horizon_aware_candidate_data(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        test_date=test_date,
    )

    if len(candidates) < MIN_TRAIN_MONTHS:
        return np.nan, np.nan, 0

    X_hist = candidates[feature_cols].copy()
    y_hist = candidates[target_col].copy()

    x_current = df.loc[test_date, feature_cols].copy()

    # Impute using historical candidate medians only
    medians = X_hist.median(axis=0)
    X_hist = X_hist.fillna(medians)
    x_current = x_current.fillna(medians)

    distances = robust_scaled_distance(X_hist, x_current)

    temp = pd.DataFrame({
        "distance": distances,
        "target": y_hist,
    }).sort_values("distance")

    top_k = temp.head(k)

    if len(top_k) == 0:
        return np.nan, np.nan, 0

    pred_mean = top_k["target"].mean()
    median_distance = top_k["distance"].median()

    return pred_mean, median_distance, len(top_k)


def walk_forward_analog_predictions(df, feature_cols, feature_set_name, target_col):
    """
    Walk-forward analog predictions for one feature set and target.
    """

    rows = []

    for test_date in df.index:
        actual = df.loc[test_date, target_col]

        if pd.isna(actual):
            continue

        candidates = get_horizon_aware_candidate_data(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            test_date=test_date,
        )

        if len(candidates) < MIN_TRAIN_MONTHS:
            continue

        row = {
            "date": test_date,
            "target": target_col,
            "feature_set": feature_set_name,
            "actual": actual,
            "n_train": len(candidates),
            "pred_historical_baseline": candidates[target_col].mean(),
        }

        for k in K_ANALOGS:
            pred, median_distance, n_used = analog_predict(
                df=df,
                feature_cols=feature_cols,
                target_col=target_col,
                test_date=test_date,
                k=k,
            )

            row[f"pred_analog_k{k}"] = pred
            row[f"analog_k{k}_median_distance"] = median_distance
            row[f"analog_k{k}_n_used"] = n_used

        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_regression(pred_df):
    rows = []

    pred_cols = [
        c for c in pred_df.columns
        if c.startswith("pred_")
    ]

    for (target, feature_set), group in pred_df.groupby(["target", "feature_set"]):
        for pred_col in pred_cols:
            temp = group[["actual", pred_col]].dropna()

            if len(temp) == 0:
                continue

            y_true = temp["actual"]
            y_pred = temp[pred_col]

            rows.append({
                "target": target,
                "feature_set": feature_set,
                "model": pred_col,
                "n_obs": len(temp),
                "mean_actual": y_true.mean(),
                "mean_pred": y_pred.mean(),
                "mae": mean_absolute_error(y_true, y_pred),
                "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
                "corr": y_true.corr(y_pred),
                "direction_accuracy": np.mean(np.sign(y_true) == np.sign(y_pred)),
            })

    return pd.DataFrame(rows).sort_values(["target", "rmse"])


def evaluate_probability(pred_df):
    rows = []

    pred_cols = [
        c for c in pred_df.columns
        if c.startswith("pred_")
    ]

    for (target, feature_set), group in pred_df.groupby(["target", "feature_set"]):
        for pred_col in pred_cols:
            temp = group[["actual", pred_col]].dropna()

            if len(temp) == 0:
                continue

            y_true = temp["actual"].astype(int)
            p = temp[pred_col].clip(1e-6, 1 - 1e-6)

            rows.append({
                "target": target,
                "feature_set": feature_set,
                "model": pred_col,
                "n_obs": len(temp),
                "event_count": int(y_true.sum()),
                "event_rate": y_true.mean(),
                "mean_pred_prob": p.mean(),
                "brier_score": brier_score_loss(y_true, p),
                "log_loss": log_loss(y_true, p, labels=[0, 1]),
                "accuracy_at_50pct": np.mean((p >= 0.5).astype(int) == y_true),
            })

    return pd.DataFrame(rows).sort_values(["target", "brier_score"])
