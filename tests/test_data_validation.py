"""Tests for strict schema, domain, uniqueness, and chronological sorting validation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from task4.config import get_repo_root
from task4.data_loader import load_csv
from task4.data_validator import (
    DuplicateKeyError,
    EmptyDatasetError,
    InvalidDateError,
    InvalidDomainValueError,
    InvalidSkuError,
    MissingColumnsError,
    MissingValuesError,
    detect_daily_gaps,
    sort_chronologically,
    validate_dataframe,
    verify_record_preservation,
)


PRACTICE_DATA = get_repo_root() / "data" / "raw" / "practice-data.csv"


def test_normal_practice_data_passes_all_validation() -> None:
    raw = load_csv(PRACTICE_DATA)
    validated, report = validate_dataframe(raw)
    clean = sort_chronologically(validated)
    assert verify_record_preservation(raw, clean) is True
    assert report.row_count == 160
    assert report.duplicate_key_count == 0
    assert all(v == 0 for v in report.missing_value_counts.values())
    assert report.distinct_skus == ("SKU-01", "SKU-02", "SKU-03")
    assert report.promotion_values == (0, 1)
    assert detect_daily_gaps(clean)["total_calendar_gaps"] == 0


def test_empty_dataframe_rejected() -> None:
    empty_df = pd.DataFrame(columns=["date", "sku", "units", "promotion"])
    with pytest.raises(EmptyDatasetError):
        validate_dataframe(empty_df)


def test_missing_required_column_rejected() -> None:
    bad_df = pd.DataFrame([{"date": "2026-01-01", "sku": "SKU-01", "units": 10}])
    with pytest.raises(MissingColumnsError):
        validate_dataframe(bad_df)


@pytest.mark.parametrize("col_to_null", ["date", "sku", "units", "promotion"])
def test_missing_values_rejected_without_imputation(col_to_null: str) -> None:
    df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-01", "units": 15, "promotion": 0},
            {"date": "2026-01-02", "sku": "SKU-01", "units": 18, "promotion": 1},
        ]
    )
    df.loc[1, col_to_null] = np.nan
    with pytest.raises(MissingValuesError):
        validate_dataframe(df)


@pytest.mark.parametrize("bad_units", [-1, -10, 12.5, "twenty"])
def test_invalid_units_rejected(bad_units: object) -> None:
    df = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": bad_units, "promotion": 0}]
    )
    with pytest.raises(InvalidDomainValueError):
        validate_dataframe(df)


@pytest.mark.parametrize("bad_promo", [-1, 2, 0.5, "yes"])
def test_invalid_promotion_rejected(bad_promo: object) -> None:
    df = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": bad_promo}]
    )
    with pytest.raises(InvalidDomainValueError):
        validate_dataframe(df)


@pytest.mark.parametrize("bad_date", ["2026-02-30", "01-01-2026", "2026/01/01", "not-a-date"])
def test_invalid_dates_rejected(bad_date: str) -> None:
    df = pd.DataFrame(
        [{"date": bad_date, "sku": "SKU-01", "units": 20, "promotion": 0}]
    )
    with pytest.raises(InvalidDateError):
        validate_dataframe(df)


def test_blank_or_padded_sku_rejected() -> None:
    df_blank = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "   ", "units": 20, "promotion": 0}]
    )
    with pytest.raises(InvalidSkuError):
        validate_dataframe(df_blank)


def test_duplicate_sku_date_rejected() -> None:
    df_dup = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-01", "units": 22, "promotion": 1},
        ]
    )
    with pytest.raises(DuplicateKeyError):
        validate_dataframe(df_dup)


def test_unsorted_records_sorted_chronologically_per_sku() -> None:
    unsorted = pd.DataFrame(
        [
            {"date": "2026-01-03", "sku": "SKU-02", "units": 12, "promotion": 0},
            {"date": "2026-01-02", "sku": "SKU-01", "units": 20, "promotion": 1},
            {"date": "2026-01-01", "sku": "SKU-01", "units": 10, "promotion": 0},
        ]
    )
    validated, _ = validate_dataframe(unsorted)
    sorted_df = sort_chronologically(validated)
    assert sorted_df[["sku", "date"]].to_dict(orient="records") == [
        {"sku": "SKU-01", "date": "2026-01-01"},
        {"sku": "SKU-01", "date": "2026-01-02"},
        {"sku": "SKU-02", "date": "2026-01-03"},
    ]
    assert verify_record_preservation(unsorted, sorted_df) is True
