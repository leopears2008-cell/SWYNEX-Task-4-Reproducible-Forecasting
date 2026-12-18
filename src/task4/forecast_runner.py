"""Chronological holdout splitting, leakage-free baselines, and future forecasting."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .config import MODEL_DISPLAY_NAMES, ForecastConfig


FORECAST_PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "forecast_date",
    "sku",
    "forecast_type",
    "forecast_horizon",
    "model_name",
    "is_selected_model",
    "actual_units",
    "predicted_units",
    "forecast_error",
    "absolute_error",
    "squared_error",
    "promotion",
    "forecast_configuration_version",
)

FORECAST_COMPARISON_COLUMNS: tuple[str, ...] = (
    "forecast_date",
    "sku",
    "forecast_type",
    "forecast_horizon",
    "actual_units",
    "moving_average_forecast",
    "last_value_forecast",
    "selected_model_name",
    "selected_predicted_units",
    "moving_average_abs_error",
    "last_value_abs_error",
    "promotion",
    "forecast_configuration_version",
)


class InsufficientHistoryError(ValueError):
    """Raised when a SKU lacks sufficient history for splitting or windowing."""


@dataclass(frozen=True)
class ChronologicalSplitResult:
    """Leakage-free per-SKU chronological train and test partitions."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    split_summary_df: pd.DataFrame
    train_ratio: float


@dataclass(frozen=True)
class ForecastBundle:
    """Combined historical holdout and future forecast outputs."""

    holdout_wide_df: pd.DataFrame
    future_wide_df: pd.DataFrame
    predictions_df: pd.DataFrame
    comparison_df: pd.DataFrame
    split_result: ChronologicalSplitResult
    excluded_holdout_rows: int


def _prepare_sorted_sku_frame(
    df: pd.DataFrame,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> pd.DataFrame:
    """Return a copy sorted strictly by ``sku`` ascending then parsed ``date`` ascending."""
    if df is None or len(df) == 0:
        raise InsufficientHistoryError("Cannot forecast on an empty dataset.")

    required = {date_col, sku_col, units_col, promo_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for forecasting: {sorted(missing)}")

    working = df.copy()
    working[sku_col] = working[sku_col].astype(str)
    working["_parsed_date"] = pd.to_datetime(
        working[date_col], format="%Y-%m-%d", errors="raise"
    )
    return working.sort_values(
        by=[sku_col, "_parsed_date"], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)


def chronological_split_per_sku(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    min_train_obs: int = 1,
    min_test_obs: int = 1,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> ChronologicalSplitResult:
    """Split each SKU's sorted series chronologically without shuffling."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be strictly in (0, 1); got {train_ratio}.")
    if min_train_obs < 1 or min_test_obs < 1:
        raise ValueError("min_train_obs and min_test_obs must both be >= 1.")

    sorted_df = _prepare_sorted_sku_frame(
        df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for sku, sku_group in sorted_df.groupby(sku_col, sort=True):
        sku_sorted = sku_group.sort_values("_parsed_date", kind="mergesort").reset_index(drop=True)
        n_total = len(sku_sorted)
        n_train = math.floor(n_total * train_ratio)
        n_test = n_total - n_train

        if n_train < min_train_obs or n_test < min_test_obs:
            raise InsufficientHistoryError(
                f"SKU '{sku}' has {n_total} observations (train={n_train}, test={n_test}), "
                f"below min_train_obs={min_train_obs}, min_test_obs={min_test_obs}."
            )

        train_sku = sku_sorted.iloc[:n_train].copy()
        test_sku = sku_sorted.iloc[n_train:].copy()

        max_train_dt = train_sku["_parsed_date"].max()
        min_test_dt = test_sku["_parsed_date"].min()
        if not (max_train_dt < min_test_dt):
            raise AssertionError(
                f"Chronological leakage detected for SKU '{sku}': "
                f"train max {max_train_dt} >= test min {min_test_dt}."
            )

        summary_rows.append(
            {
                "sku": sku,
                "total_records": n_total,
                "train_records": n_train,
                "test_records": n_test,
                "train_start_date": train_sku["_parsed_date"].min().strftime("%Y-%m-%d"),
                "train_end_date": max_train_dt.strftime("%Y-%m-%d"),
                "test_start_date": min_test_dt.strftime("%Y-%m-%d"),
                "test_end_date": test_sku["_parsed_date"].max().strftime("%Y-%m-%d"),
            }
        )
        train_parts.append(train_sku.drop(columns=["_parsed_date"]))
        test_parts.append(test_sku.drop(columns=["_parsed_date"]))

    return ChronologicalSplitResult(
        train_df=pd.concat(train_parts, ignore_index=True),
        test_df=pd.concat(test_parts, ignore_index=True),
        split_summary_df=pd.DataFrame(summary_rows),
        train_ratio=train_ratio,
    )


def _validate_train_test_causality(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify per-SKU causality: every SKU's max training date precedes its min test date."""
    if len(train_df) == 0 or len(test_df) == 0:
        raise InsufficientHistoryError("Both train_df and test_df must be non-empty.")

    train_sorted = _prepare_sorted_sku_frame(
        train_df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    test_sorted = _prepare_sorted_sku_frame(
        test_df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )

    missing_skus = set(test_sorted[sku_col].unique()) - set(train_sorted[sku_col].unique())
    if missing_skus:
        raise InsufficientHistoryError(f"Test SKUs lack training history: {sorted(missing_skus)}")

    for sku in sorted(test_sorted[sku_col].unique()):
        max_train = train_sorted.loc[train_sorted[sku_col] == sku, "_parsed_date"].max()
        min_test = test_sorted.loc[test_sorted[sku_col] == sku, "_parsed_date"].min()
        if not (max_train < min_test):
            raise ValueError(
                f"Chronological order violation for SKU '{sku}': "
                f"train max ({max_train.strftime('%Y-%m-%d')}) >= test min ({min_test.strftime('%Y-%m-%d')})."
            )
    return train_sorted, test_sorted


def last_value_holdout_forecast(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> pd.Series:
    """One-step-ahead Last-Value baseline: Forecast(t) = Actual(t-1) per SKU."""
    train_sorted, test_sorted = _validate_train_test_causality(
        train_df, test_df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    predictions: list[pd.Series] = []

    for sku, test_sku in test_sorted.groupby(sku_col, sort=True):
        train_sku = train_sorted.loc[train_sorted[sku_col] == sku]
        combined = pd.concat(
            [train_sku.assign(_is_test=False), test_sku.assign(_is_test=True)],
            ignore_index=True,
        ).sort_values("_parsed_date", kind="mergesort")
        combined["_pred"] = combined[units_col].astype(float).shift(1)
        predictions.append(combined.loc[combined["_is_test"], "_pred"])

    result = pd.concat(predictions).reset_index(drop=True)
    result.name = "last_value_forecast"
    return result


def moving_average_holdout_forecast(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window: int = 3,
    strict_history: bool = False,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> pd.Series:
    """One-step-ahead Moving-Average baseline: Mean(previous k observations) per SKU."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"Moving-average window must be a positive integer >= 1; got {window!r}.")

    train_sorted, test_sorted = _validate_train_test_causality(
        train_df, test_df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    predictions: list[pd.Series] = []

    for sku, test_sku in test_sorted.groupby(sku_col, sort=True):
        train_sku = train_sorted.loc[train_sorted[sku_col] == sku]
        if strict_history and len(train_sku) < window:
            raise InsufficientHistoryError(
                f"SKU '{sku}' has {len(train_sku)} training observations, fewer than window={window}."
            )
        combined = pd.concat(
            [train_sku.assign(_is_test=False), test_sku.assign(_is_test=True)],
            ignore_index=True,
        ).sort_values("_parsed_date", kind="mergesort")
        combined["_pred"] = (
            combined[units_col]
            .astype(float)
            .rolling(window=window, min_periods=window)
            .mean()
            .shift(1)
        )
        predictions.append(combined.loc[combined["_is_test"], "_pred"])

    result = pd.concat(predictions).reset_index(drop=True)
    result.name = "moving_average_forecast"
    return result


def generate_holdout_wide_forecasts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ma_window: int = 3,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> pd.DataFrame:
    """Generate paired historical holdout forecasts for both baselines."""
    _, test_sorted = _validate_train_test_causality(
        train_df, test_df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    lv_preds = last_value_holdout_forecast(
        train_df, test_sorted, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    ma_preds = moving_average_holdout_forecast(
        train_df,
        test_sorted,
        window=ma_window,
        date_col=date_col,
        sku_col=sku_col,
        units_col=units_col,
        promo_col=promo_col,
    )

    return pd.DataFrame(
        {
            "forecast_date": test_sorted[date_col].astype(str).to_numpy(),
            "sku": test_sorted[sku_col].astype(str).to_numpy(),
            "actual_units": test_sorted[units_col].astype("int64").to_numpy(),
            "last_value_forecast": np.round(lv_preds.to_numpy(dtype=float), 6),
            "moving_average_forecast": np.round(ma_preds.to_numpy(dtype=float), 6),
            "promotion": test_sorted[promo_col].astype("int64").to_numpy(),
        }
    )


def generate_future_wide_forecasts(
    clean_df: pd.DataFrame,
    horizon: int = 1,
    ma_window: int = 3,
    date_col: str = "date",
    sku_col: str = "sku",
    units_col: str = "units",
    promo_col: str = "promotion",
) -> pd.DataFrame:
    """Generate out-of-sample future forecasts per SKU without inventing actuals or promotions.

    For ``horizon=1``, each SKU's forecast at ``last_observed_date + 1 day`` uses
    actual observed history up to the final available date. If ``horizon > 1``,
    subsequent horizons roll forward recursively from prior baseline predictions.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"forecast_horizon must be a positive integer >= 1; got {horizon!r}.")
    if isinstance(ma_window, bool) or not isinstance(ma_window, int) or ma_window < 1:
        raise ValueError(f"moving_average_window must be a positive integer >= 1; got {ma_window!r}.")

    sorted_df = _prepare_sorted_sku_frame(
        clean_df, date_col=date_col, sku_col=sku_col, units_col=units_col, promo_col=promo_col
    )
    future_rows: list[dict[str, object]] = []

    for sku, sku_grp in sorted_df.groupby(sku_col, sort=True):
        sku_sorted = sku_grp.sort_values("_parsed_date", kind="mergesort").reset_index(drop=True)
        history_units = sku_sorted[units_col].astype(float).tolist()
        if len(history_units) < ma_window:
            raise InsufficientHistoryError(
                f"SKU '{sku}' has {len(history_units)} observations, fewer than "
                f"moving_average_window={ma_window} for future forecasting."
            )

        last_dt = sku_sorted["_parsed_date"].iloc[-1]
        lv_buffer = list(history_units)
        ma_buffer = list(history_units)

        for step in range(1, horizon + 1):
            forecast_dt = (last_dt + pd.Timedelta(days=step)).strftime("%Y-%m-%d")
            lv_pred = float(lv_buffer[-1])
            ma_pred = float(np.mean(ma_buffer[-ma_window:]))
            lv_buffer.append(lv_pred)
            ma_buffer.append(ma_pred)

            future_rows.append(
                {
                    "forecast_date": forecast_dt,
                    "sku": str(sku),
                    "forecast_horizon": step,
                    "actual_units": np.nan,
                    "last_value_forecast": round(lv_pred, 6),
                    "moving_average_forecast": round(ma_pred, 6),
                    "promotion": np.nan,
                }
            )

    return pd.DataFrame(future_rows)


def run_forecasting_pipeline(
    clean_df: pd.DataFrame,
    config: ForecastConfig,
) -> ForecastBundle:
    """Execute full configured chronological holdout + future baseline forecasting."""
    split_result = chronological_split_per_sku(
        clean_df,
        train_ratio=config.train_ratio,
        min_train_obs=config.min_train_obs,
        min_test_obs=config.min_test_obs,
        date_col=config.date_column,
        sku_col=config.sku_column,
        units_col=config.target_column,
        promo_col=config.promotion_column,
    )

    holdout_wide_df = generate_holdout_wide_forecasts(
        split_result.train_df,
        split_result.test_df,
        ma_window=config.moving_average_window,
        date_col=config.date_column,
        sku_col=config.sku_column,
        units_col=config.target_column,
        promo_col=config.promotion_column,
    )

    valid_holdout_mask = (
        holdout_wide_df["actual_units"].notna()
        & holdout_wide_df["last_value_forecast"].notna()
        & holdout_wide_df["moving_average_forecast"].notna()
    )
    excluded_holdout_rows = int((~valid_holdout_mask).sum())
    paired_holdout_df = holdout_wide_df.loc[valid_holdout_mask].copy().reset_index(drop=True)
    if len(paired_holdout_df) == 0:
        raise InsufficientHistoryError(
            "Zero valid paired holdout observations remain after filtering warm-up NaNs."
        )

    future_wide_df = generate_future_wide_forecasts(
        clean_df,
        horizon=config.forecast_horizon,
        ma_window=config.moving_average_window,
        date_col=config.date_column,
        sku_col=config.sku_column,
        units_col=config.target_column,
        promo_col=config.promotion_column,
    )

    model_col_map = {
        "moving_average_baseline": "moving_average_forecast",
        "last_value_baseline": "last_value_forecast",
    }
    selected_display = MODEL_DISPLAY_NAMES[config.selected_model]
    selected_col = model_col_map[config.selected_model]

    # Build unified long predictions DataFrame (historical holdout + future forecasts).
    long_parts: list[pd.DataFrame] = []
    for model_key in config.forecast_model_names:
        col_name = model_col_map[model_key]
        display_name = MODEL_DISPLAY_NAMES[model_key]
        is_selected = model_key == config.selected_model

        # Historical holdout rows (horizon = 1 one-step-ahead rolling origin)
        actual = paired_holdout_df["actual_units"].to_numpy(dtype=float)
        predicted = paired_holdout_df[col_name].to_numpy(dtype=float)
        err = actual - predicted
        holdout_part = pd.DataFrame(
            {
                "forecast_date": paired_holdout_df["forecast_date"].astype(str),
                "sku": paired_holdout_df["sku"].astype(str),
                "forecast_type": "historical_holdout",
                "forecast_horizon": 1,
                "model_name": display_name,
                "is_selected_model": is_selected,
                "actual_units": paired_holdout_df["actual_units"].astype(float),
                "predicted_units": np.round(predicted, 6),
                "forecast_error": np.round(err, 6),
                "absolute_error": np.round(np.abs(err), 6),
                "squared_error": np.round(err ** 2, 6),
                "promotion": paired_holdout_df["promotion"].astype(float),
                "forecast_configuration_version": config.configuration_version,
            },
            columns=list(FORECAST_PREDICTIONS_COLUMNS),
        )
        long_parts.append(holdout_part)

        # Future forecast rows (actual_units and errors remain NaN)
        future_part = pd.DataFrame(
            {
                "forecast_date": future_wide_df["forecast_date"].astype(str),
                "sku": future_wide_df["sku"].astype(str),
                "forecast_type": "future_forecast",
                "forecast_horizon": future_wide_df["forecast_horizon"].astype("int64"),
                "model_name": display_name,
                "is_selected_model": is_selected,
                "actual_units": np.nan,
                "predicted_units": np.round(future_wide_df[col_name].to_numpy(dtype=float), 6),
                "forecast_error": np.nan,
                "absolute_error": np.nan,
                "squared_error": np.nan,
                "promotion": np.nan,
                "forecast_configuration_version": config.configuration_version,
            },
            columns=list(FORECAST_PREDICTIONS_COLUMNS),
        )
        long_parts.append(future_part)

    predictions_df = (
        pd.concat(long_parts, ignore_index=True)
        .sort_values(
            by=["forecast_type", "model_name", "sku", "forecast_date", "forecast_horizon"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    # Build wide comparison table (historical holdout + future forecasts).
    holdout_comp = pd.DataFrame(
        {
            "forecast_date": paired_holdout_df["forecast_date"].astype(str),
            "sku": paired_holdout_df["sku"].astype(str),
            "forecast_type": "historical_holdout",
            "forecast_horizon": 1,
            "actual_units": paired_holdout_df["actual_units"].astype(float),
            "moving_average_forecast": paired_holdout_df["moving_average_forecast"].astype(float),
            "last_value_forecast": paired_holdout_df["last_value_forecast"].astype(float),
            "selected_model_name": selected_display,
            "selected_predicted_units": paired_holdout_df[selected_col].astype(float),
            "moving_average_abs_error": np.round(
                np.abs(
                    paired_holdout_df["actual_units"].to_numpy(dtype=float)
                    - paired_holdout_df["moving_average_forecast"].to_numpy(dtype=float)
                ),
                6,
            ),
            "last_value_abs_error": np.round(
                np.abs(
                    paired_holdout_df["actual_units"].to_numpy(dtype=float)
                    - paired_holdout_df["last_value_forecast"].to_numpy(dtype=float)
                ),
                6,
            ),
            "promotion": paired_holdout_df["promotion"].astype(float),
            "forecast_configuration_version": config.configuration_version,
        },
        columns=list(FORECAST_COMPARISON_COLUMNS),
    )

    future_comp = pd.DataFrame(
        {
            "forecast_date": future_wide_df["forecast_date"].astype(str),
            "sku": future_wide_df["sku"].astype(str),
            "forecast_type": "future_forecast",
            "forecast_horizon": future_wide_df["forecast_horizon"].astype("int64"),
            "actual_units": np.nan,
            "moving_average_forecast": future_wide_df["moving_average_forecast"].astype(float),
            "last_value_forecast": future_wide_df["last_value_forecast"].astype(float),
            "selected_model_name": selected_display,
            "selected_predicted_units": future_wide_df[selected_col].astype(float),
            "moving_average_abs_error": np.nan,
            "last_value_abs_error": np.nan,
            "promotion": np.nan,
            "forecast_configuration_version": config.configuration_version,
        },
        columns=list(FORECAST_COMPARISON_COLUMNS),
    )

    comparison_df = (
        pd.concat([holdout_comp, future_comp], ignore_index=True)
        .sort_values(
            by=["forecast_type", "sku", "forecast_date", "forecast_horizon"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    return ForecastBundle(
        holdout_wide_df=paired_holdout_df,
        future_wide_df=future_wide_df,
        predictions_df=predictions_df,
        comparison_df=comparison_df,
        split_result=split_result,
        excluded_holdout_rows=excluded_holdout_rows,
    )
