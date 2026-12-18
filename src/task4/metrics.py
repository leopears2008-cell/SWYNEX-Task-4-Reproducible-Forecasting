"""Evaluation metrics for historical holdout forecasts (separate from future forecasts)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from .config import MODEL_DISPLAY_NAMES, ForecastConfig


FORECAST_METRICS_COLUMNS: tuple[str, ...] = (
    "model_name",
    "is_selected_model",
    "mae",
    "rmse",
    "smape",
    "mean_error",
    "max_absolute_error",
    "observation_count",
    "forecast_configuration_version",
)

FORECAST_BY_SKU_COLUMNS: tuple[str, ...] = (
    "sku",
    "model_name",
    "is_selected_model",
    "mae",
    "rmse",
    "smape",
    "mean_error",
    "max_absolute_error",
    "holdout_observation_count",
    "latest_observed_date",
    "next_forecast_date",
    "next_forecast_horizon",
    "next_predicted_units",
    "forecast_configuration_version",
)


@dataclass(frozen=True)
class MetricVerificationResult:
    """Verified MAE/RMSE result cross-checked between sklearn and NumPy."""

    mae: float
    rmse: float
    smape: float
    observation_count: int
    parity_verified: bool


def compute_verified_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    tol: float = 1e-12,
) -> MetricVerificationResult:
    """Compute MAE, RMSE (via sklearn.metrics + NumPy parity check) and sMAPE."""
    true_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)

    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {true_arr.shape} and y_pred {pred_arr.shape}."
        )
    if true_arr.size == 0:
        return MetricVerificationResult(
            mae=float("nan"),
            rmse=float("nan"),
            smape=float("nan"),
            observation_count=0,
            parity_verified=True,
        )
    if np.isnan(true_arr).any() or np.isnan(pred_arr).any():
        raise ValueError("Cannot compute metrics on arrays containing NaN values.")

    sk_mae = float(mean_absolute_error(true_arr, pred_arr))
    sk_rmse = float(root_mean_squared_error(true_arr, pred_arr))

    errors = true_arr - pred_arr
    ind_mae = float(np.mean(np.abs(errors)))
    ind_rmse = float(np.sqrt(np.mean(errors ** 2)))

    if not (
        np.isclose(sk_mae, ind_mae, rtol=tol, atol=tol)
        and np.isclose(sk_rmse, ind_rmse, rtol=tol, atol=tol)
    ):
        raise AssertionError(
            f"Metric verification failed: sklearn=({sk_mae}, {sk_rmse}) vs "
            f"independent=({ind_mae}, {ind_rmse})."
        )

    denom = np.abs(true_arr) + np.abs(pred_arr)
    ratios = np.where(denom == 0.0, 0.0, (2.0 * np.abs(errors)) / denom)
    smape = float(np.mean(ratios) * 100.0)

    return MetricVerificationResult(
        mae=sk_mae,
        rmse=sk_rmse,
        smape=smape,
        observation_count=int(true_arr.size),
        parity_verified=True,
    )


def compute_overall_metrics_table(
    predictions_df: pd.DataFrame,
    config: ForecastConfig,
) -> pd.DataFrame:
    """Evaluate historical holdout rows ONLY (never future forecast rows)."""
    holdout_df = predictions_df.loc[
        predictions_df["forecast_type"] == "historical_holdout"
    ].copy()
    if len(holdout_df) == 0:
        raise ValueError("No historical_holdout predictions available for evaluation.")

    rows: list[dict[str, object]] = []
    for model_key in config.forecast_model_names:
        display_name = MODEL_DISPLAY_NAMES[model_key]
        is_selected = model_key == config.selected_model
        grp = holdout_df.loc[holdout_df["model_name"] == display_name]
        if len(grp) == 0:
            rows.append(
                {
                    "model_name": display_name,
                    "is_selected_model": is_selected,
                    "mae": float("nan"),
                    "rmse": float("nan"),
                    "smape": float("nan"),
                    "mean_error": float("nan"),
                    "max_absolute_error": float("nan"),
                    "observation_count": 0,
                    "forecast_configuration_version": config.configuration_version,
                }
            )
            continue

        verified = compute_verified_metrics(
            grp["actual_units"].to_numpy(dtype=float),
            grp["predicted_units"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "model_name": display_name,
                "is_selected_model": is_selected,
                "mae": round(verified.mae, 4),
                "rmse": round(verified.rmse, 4),
                "smape": round(verified.smape, 4),
                "mean_error": round(float(grp["forecast_error"].mean()), 4),
                "max_absolute_error": round(float(grp["absolute_error"].max()), 4),
                "observation_count": verified.observation_count,
                "forecast_configuration_version": config.configuration_version,
            }
        )

    return pd.DataFrame(rows, columns=list(FORECAST_METRICS_COLUMNS))


def compute_forecast_by_sku_table(
    predictions_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    config: ForecastConfig,
) -> pd.DataFrame:
    """Summarize per-SKU holdout accuracy and next-step future forecast per model."""
    holdout_df = predictions_df.loc[
        predictions_df["forecast_type"] == "historical_holdout"
    ].copy()
    future_df = predictions_df.loc[
        predictions_df["forecast_type"] == "future_forecast"
    ].copy()

    latest_dates = (
        clean_df.assign(
            _sku=clean_df[config.sku_column].astype(str),
            _date=clean_df[config.date_column].astype(str),
        )
        .groupby("_sku", sort=True)["_date"]
        .max()
        .to_dict()
    )

    skus = sorted(clean_df[config.sku_column].astype(str).unique().tolist())
    rows: list[dict[str, object]] = []

    for sku in skus:
        for model_key in config.forecast_model_names:
            display_name = MODEL_DISPLAY_NAMES[model_key]
            is_selected = model_key == config.selected_model
            h_grp = holdout_df.loc[
                (holdout_df["sku"] == sku) & (holdout_df["model_name"] == display_name)
            ]
            f_grp = future_df.loc[
                (future_df["sku"] == sku)
                & (future_df["model_name"] == display_name)
                & (future_df["forecast_horizon"] == 1)
            ]

            verified = compute_verified_metrics(
                h_grp["actual_units"].to_numpy(dtype=float),
                h_grp["predicted_units"].to_numpy(dtype=float),
            )
            next_date = str(f_grp["forecast_date"].iloc[0]) if len(f_grp) > 0 else ""
            next_pred = (
                round(float(f_grp["predicted_units"].iloc[0]), 6)
                if len(f_grp) > 0
                else float("nan")
            )

            rows.append(
                {
                    "sku": sku,
                    "model_name": display_name,
                    "is_selected_model": is_selected,
                    "mae": round(verified.mae, 4) if verified.observation_count > 0 else float("nan"),
                    "rmse": round(verified.rmse, 4) if verified.observation_count > 0 else float("nan"),
                    "smape": round(verified.smape, 4) if verified.observation_count > 0 else float("nan"),
                    "mean_error": round(float(h_grp["forecast_error"].mean()), 4)
                    if verified.observation_count > 0
                    else float("nan"),
                    "max_absolute_error": round(float(h_grp["absolute_error"].max()), 4)
                    if verified.observation_count > 0
                    else float("nan"),
                    "holdout_observation_count": verified.observation_count,
                    "latest_observed_date": latest_dates.get(sku, ""),
                    "next_forecast_date": next_date,
                    "next_forecast_horizon": 1,
                    "next_predicted_units": next_pred,
                    "forecast_configuration_version": config.configuration_version,
                }
            )

    return pd.DataFrame(rows, columns=list(FORECAST_BY_SKU_COLUMNS))
