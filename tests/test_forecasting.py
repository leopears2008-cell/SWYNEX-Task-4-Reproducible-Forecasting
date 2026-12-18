"""Tests for chronological forecasting baselines, SKU isolation, leakage, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from task4.config import get_repo_root, load_forecast_config
from task4.data_loader import load_csv
from task4.data_validator import sort_chronologically, validate_dataframe
from task4.forecast_runner import (
    FORECAST_COMPARISON_COLUMNS,
    FORECAST_PREDICTIONS_COLUMNS,
    chronological_split_per_sku,
    generate_future_wide_forecasts,
    generate_holdout_wide_forecasts,
    run_forecasting_pipeline,
)
from task4.metrics import (
    FORECAST_BY_SKU_COLUMNS,
    FORECAST_METRICS_COLUMNS,
    compute_forecast_by_sku_table,
    compute_overall_metrics_table,
    compute_verified_metrics,
)


REPO_ROOT = get_repo_root()
CONFIG_PATH = REPO_ROOT / "config" / "task4_forecast_config.json"
PRACTICE_DATA = REPO_ROOT / "data" / "raw" / "practice-data.csv"


def _load_clean_practice() -> pd.DataFrame:
    raw = load_csv(PRACTICE_DATA)
    validated, _ = validate_dataframe(raw)
    return sort_chronologically(validated)


def test_chronological_split_and_zero_leakage() -> None:
    clean_df = _load_clean_practice()
    split_res = chronological_split_per_sku(clean_df, train_ratio=0.8)

    for _, row in split_res.split_summary_df.iterrows():
        assert row["train_end_date"] < row["test_start_date"]

    base_fc = generate_holdout_wide_forecasts(split_res.train_df, split_res.test_df, ma_window=3)

    # Perturb final test observation per SKU; earlier forecasts must be strictly invariant.
    pert_test = split_res.test_df.copy()
    last_dates = pert_test.groupby("sku")["date"].transform("max")
    pert_test.loc[pert_test["date"] == last_dates, "units"] = 99999
    pert_fc = generate_holdout_wide_forecasts(split_res.train_df, pert_test, ma_window=3)

    earlier_mask = base_fc["forecast_date"] < base_fc.groupby("sku")["forecast_date"].transform("max")
    assert np.allclose(
        base_fc.loc[earlier_mask, "last_value_forecast"],
        pert_fc.loc[earlier_mask, "last_value_forecast"],
    )
    assert np.allclose(
        base_fc.loc[earlier_mask, "moving_average_forecast"],
        pert_fc.loc[earlier_mask, "moving_average_forecast"],
    )


def test_sku_isolation() -> None:
    clean_df = _load_clean_practice()
    split_res = chronological_split_per_sku(clean_df, train_ratio=0.8)
    base_fc = generate_holdout_wide_forecasts(split_res.train_df, split_res.test_df, ma_window=3)

    pert_train = split_res.train_df.copy()
    pert_train.loc[pert_train["sku"] == "SKU-02", "units"] = 7777
    pert_fc = generate_holdout_wide_forecasts(pert_train, split_res.test_df, ma_window=3)

    sku1_base = base_fc.loc[base_fc["sku"] == "SKU-01"].reset_index(drop=True)
    sku1_pert = pert_fc.loc[pert_fc["sku"] == "SKU-01"].reset_index(drop=True)
    pd.testing.assert_frame_equal(sku1_base, sku1_pert)


def test_baseline_formulas_and_future_forecast_separation() -> None:
    clean_df = _load_clean_practice()
    cfg = load_forecast_config(CONFIG_PATH)
    bundle = run_forecasting_pipeline(clean_df, cfg)

    assert list(bundle.predictions_df.columns) == list(FORECAST_PREDICTIONS_COLUMNS)
    assert list(bundle.comparison_df.columns) == list(FORECAST_COMPARISON_COLUMNS)

    holdout = bundle.predictions_df.loc[bundle.predictions_df["forecast_type"] == "historical_holdout"]
    future = bundle.predictions_df.loc[bundle.predictions_df["forecast_type"] == "future_forecast"]

    assert len(holdout) == 66  # 33 paired rows x 2 models
    assert len(future) == 6     # 3 SKUs x horizon=1 x 2 models
    assert holdout["actual_units"].notna().all()
    assert holdout["absolute_error"].notna().all()
    assert future["actual_units"].isna().all()
    assert future["absolute_error"].isna().all()
    assert future["promotion"].isna().all()

    # Check exact future forecast formula for SKU-01
    sku1_tail = clean_df.loc[clean_df["sku"] == "SKU-01"].tail(3)
    expected_lv = float(sku1_tail["units"].iloc[-1])
    expected_ma = round(float(sku1_tail["units"].mean()), 6)
    sku1_fut = bundle.future_wide_df.loc[bundle.future_wide_df["sku"] == "SKU-01"].iloc[0]
    assert sku1_fut["forecast_date"] == "2026-02-24"
    assert np.isclose(sku1_fut["last_value_forecast"], expected_lv)
    assert np.isclose(sku1_fut["moving_average_forecast"], expected_ma)


def test_metrics_match_verified_task3_baselines() -> None:
    clean_df = _load_clean_practice()
    cfg = load_forecast_config(CONFIG_PATH)
    bundle = run_forecasting_pipeline(clean_df, cfg)

    metrics_df = compute_overall_metrics_table(bundle.predictions_df, cfg)
    by_sku_df = compute_forecast_by_sku_table(bundle.predictions_df, clean_df, cfg)

    assert list(metrics_df.columns) == list(FORECAST_METRICS_COLUMNS)
    assert list(by_sku_df.columns) == list(FORECAST_BY_SKU_COLUMNS)

    ma = metrics_df.loc[metrics_df["model_name"] == "Moving-Average Baseline"].iloc[0]
    lv = metrics_df.loc[metrics_df["model_name"] == "Last-Value Baseline"].iloc[0]
    assert bool(ma["is_selected_model"]) is True
    assert bool(lv["is_selected_model"]) is False
    assert ma["observation_count"] == 33
    assert lv["observation_count"] == 33
    assert np.isclose(ma["mae"], 3.7374)
    assert np.isclose(ma["rmse"], 4.7666)
    assert np.isclose(lv["mae"], 4.6970)
    assert np.isclose(lv["rmse"], 5.6702)


def test_sklearn_and_numpy_metric_parity() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 17.0, 30.0, 44.0])
    res = compute_verified_metrics(y_true, y_pred)
    assert res.parity_verified is True
    assert np.isclose(res.mae, 2.25)
    assert np.isclose(res.rmse, np.sqrt(7.25))


def test_multi_horizon_future_forecast_supported() -> None:
    clean_df = _load_clean_practice()
    fut2 = generate_future_wide_forecasts(clean_df, horizon=2, ma_window=3)
    assert len(fut2) == 6  # 3 SKUs x 2 horizons
    assert sorted(fut2["forecast_horizon"].unique().tolist()) == [1, 2]
