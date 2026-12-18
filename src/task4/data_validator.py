"""Strict schema, domain, key, chronological sorting, and gap validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any
import numpy as np
import pandas as pd

from .config import ForecastConfig, to_posix_relative
from .data_loader import compute_sha256, load_csv, verify_input_hash


REQUIRED_COLUMNS: tuple[str, ...] = ("date", "sku", "units", "promotion")
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(ValueError):
    """Base exception raised when input data fails validation."""


class MissingColumnsError(ValidationError):
    """Raised when one or more required columns are missing."""


class EmptyDatasetError(ValidationError):
    """Raised when the loaded dataset contains zero rows."""


class MissingValuesError(ValidationError):
    """Raised when required columns contain null or blank values."""


class InvalidDateError(ValidationError):
    """Raised when date values cannot be parsed as strict ISO YYYY-MM-DD."""


class InvalidSkuError(ValidationError):
    """Raised when SKU identifiers are blank or invalid."""


class DuplicateKeyError(ValidationError):
    """Raised when duplicate (sku, date) combinations exist."""


class InvalidDomainValueError(ValidationError):
    """Raised when units or promotion values violate domain constraints."""


@dataclass(frozen=True)
class ValidationReport:
    """Summary of schema, domain, and uniqueness checks on an input DataFrame."""

    row_count: int
    column_names: tuple[str, ...]
    missing_value_counts: dict[str, int]
    duplicate_key_count: int
    distinct_skus: tuple[str, ...]
    min_date: str
    max_date: str
    units_min: int
    units_max: int
    promotion_values: tuple[int, ...]


def validate_dataframe(
    df: pd.DataFrame,
    config: ForecastConfig | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate schema, missing values, ISO dates, SKU text, domains, and unique keys.

    Never silently imputes missing values, drops invalid rows, or coerces bad values.
    """
    date_col = config.date_column if config else "date"
    sku_col = config.sku_column if config else "sku"
    units_col = config.target_column if config else "units"
    promo_col = config.promotion_column if config else "promotion"
    required_cols = (date_col, sku_col, units_col, promo_col)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise MissingColumnsError(
            f"Missing required column(s): {missing_cols}. Expected columns: {list(required_cols)}."
        )

    if len(df) == 0:
        raise EmptyDatasetError("Input dataset contains 0 records; cannot proceed.")

    working = df.copy()

    # 1. Reject missing/null values before any parsing or transformation.
    null_counts = {col: int(working[col].isna().sum()) for col in required_cols}
    cols_with_nulls = {col: count for col, count in null_counts.items() if count > 0}
    if cols_with_nulls:
        raise MissingValuesError(
            f"Missing (NaN/null) values detected in required columns: {cols_with_nulls}."
        )

    # 2. Preserve SKU values strictly as clean non-empty strings.
    raw_sku = working[sku_col].astype("string")
    sku_series = raw_sku.str.strip()
    if (sku_series == "").any():
        bad_rows = working.index[sku_series == ""].tolist()
        raise InvalidSkuError(f"Blank SKU identifier(s) found at row index(es): {bad_rows}.")
    if (sku_series != raw_sku).any():
        raise InvalidSkuError("SKU values contain leading or trailing whitespace.")
    working[sku_col] = sku_series

    # 3. Validate strict ISO YYYY-MM-DD calendar dates.
    date_strings = working[date_col].astype("string").str.strip()
    if (date_strings == "").any():
        raise InvalidDateError("Blank date string(s) detected.")
    if not date_strings.str.match(ISO_DATE_PATTERN).all():
        bad_dates = date_strings[~date_strings.str.match(ISO_DATE_PATTERN)].tolist()[:5]
        raise InvalidDateError(
            f"Date values must follow ISO YYYY-MM-DD format. Invalid sample(s): {bad_dates}."
        )
    try:
        parsed_dates = pd.to_datetime(date_strings, format="%Y-%m-%d", errors="raise")
    except Exception as exc:
        raise InvalidDateError(f"Invalid calendar date encountered: {exc}") from exc
    working[date_col] = date_strings
    working["_parsed_date"] = parsed_dates

    # 4. Validate non-negative whole-integer demand units.
    numeric_units = pd.to_numeric(working[units_col], errors="coerce")
    invalid_units_mask = (
        numeric_units.isna()
        | ~np.isfinite(numeric_units)
        | (numeric_units % 1 != 0)
    )
    if invalid_units_mask.any():
        bad_units = working.loc[invalid_units_mask, units_col].tolist()[:5]
        raise InvalidDomainValueError(
            f"Column '{units_col}' must contain finite whole integers. Invalid sample(s): {bad_units}."
        )
    if (numeric_units < 0).any():
        bad_units = numeric_units[numeric_units < 0].tolist()[:5]
        raise InvalidDomainValueError(
            f"Column '{units_col}' cannot contain negative values. Found: {bad_units}."
        )
    working[units_col] = numeric_units.astype("int64")

    # 5. Validate binary promotion indicator strictly in {0, 1}.
    numeric_promo = pd.to_numeric(working[promo_col], errors="coerce")
    invalid_promo_mask = (
        numeric_promo.isna()
        | ~np.isfinite(numeric_promo)
        | (numeric_promo % 1 != 0)
        | ~numeric_promo.isin([0, 1])
    )
    if invalid_promo_mask.any():
        bad_promos = working.loc[invalid_promo_mask, promo_col].tolist()[:5]
        raise InvalidDomainValueError(
            f"Column '{promo_col}' must contain binary values 0 or 1. Found: {bad_promos}."
        )
    working[promo_col] = numeric_promo.astype("int64")

    # 6. Reject duplicate (sku, date) combinations.
    dup_mask = working.duplicated(subset=[sku_col, "_parsed_date"], keep=False)
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        sample_dups = (
            working.loc[dup_mask, [sku_col, date_col]]
            .drop_duplicates()
            .to_dict(orient="records")[:5]
        )
        raise DuplicateKeyError(
            f"Duplicate ({sku_col}, {date_col}) combination(s) detected "
            f"({dup_count} conflicting rows). Sample keys: {sample_dups}."
        )

    report = ValidationReport(
        row_count=len(working),
        column_names=tuple(df.columns.tolist()),
        missing_value_counts=null_counts,
        duplicate_key_count=0,
        distinct_skus=tuple(sorted(working[sku_col].unique().tolist())),
        min_date=working["_parsed_date"].min().strftime("%Y-%m-%d"),
        max_date=working["_parsed_date"].max().strftime("%Y-%m-%d"),
        units_min=int(working[units_col].min()),
        units_max=int(working[units_col].max()),
        promotion_values=tuple(sorted(int(v) for v in working[promo_col].unique().tolist())),
    )
    return working, report


def sort_chronologically(
    validated_df: pd.DataFrame,
    sku_column: str = "sku",
    date_column: str = "date",
) -> pd.DataFrame:
    """Sort validated records strictly by ``sku`` ascending, then ``date`` ascending."""
    working = validated_df.copy()
    if "_parsed_date" not in working.columns:
        working["_parsed_date"] = pd.to_datetime(
            working[date_column], format="%Y-%m-%d", errors="raise"
        )

    sorted_df = (
        working.sort_values(
            by=[sku_column, "_parsed_date"],
            ascending=[True, True],
            kind="mergesort",
        )
        .drop(columns=["_parsed_date"])
        .reset_index(drop=True)
    )
    ordered_cols = [c for c in REQUIRED_COLUMNS if c in sorted_df.columns] + [
        c for c in sorted_df.columns if c not in REQUIRED_COLUMNS
    ]
    return sorted_df[ordered_cols]


def verify_record_preservation(
    original_df: pd.DataFrame,
    sorted_df: pd.DataFrame,
    sku_column: str = "sku",
    date_column: str = "date",
    units_column: str = "units",
    promo_column: str = "promotion",
) -> bool:
    """Verify chronological sorting preserved every original record with exact values."""
    if len(original_df) != len(sorted_df):
        raise AssertionError(
            f"Record count mismatch: input={len(original_df)}, output={len(sorted_df)}."
        )

    cols = [date_column, sku_column, units_column, promo_column]
    orig_norm = original_df[cols].copy()
    sort_norm = sorted_df[cols].copy()

    orig_norm[sku_column] = orig_norm[sku_column].astype(str)
    sort_norm[sku_column] = sort_norm[sku_column].astype(str)
    orig_norm[date_column] = orig_norm[date_column].astype(str)
    sort_norm[date_column] = sort_norm[date_column].astype(str)
    orig_norm[units_column] = orig_norm[units_column].astype("int64")
    sort_norm[units_column] = sort_norm[units_column].astype("int64")
    orig_norm[promo_column] = orig_norm[promo_column].astype("int64")
    sort_norm[promo_column] = sort_norm[promo_column].astype("int64")

    orig_sorted = orig_norm.sort_values(by=[sku_column, date_column], kind="mergesort").reset_index(drop=True)
    sort_sorted = sort_norm.sort_values(by=[sku_column, date_column], kind="mergesort").reset_index(drop=True)

    if not orig_sorted.equals(sort_sorted):
        raise AssertionError("Sorted working dataset diverges from original input records.")
    return True


def detect_daily_gaps(
    clean_df: pd.DataFrame,
    sku_column: str = "sku",
    date_column: str = "date",
) -> dict[str, Any]:
    """Detect missing internal calendar dates independently per SKU."""
    working = clean_df[[sku_column, date_column]].copy()
    working[sku_column] = working[sku_column].astype(str)
    working["_parsed_date"] = pd.to_datetime(working[date_column], format="%Y-%m-%d", errors="raise")

    sku_gaps: dict[str, list[str]] = {}
    total_gaps = 0

    for sku in sorted(working[sku_column].unique().tolist()):
        sku_dates = (
            working.loc[working[sku_column] == sku, "_parsed_date"]
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        )
        missing_dates: list[str] = []
        for idx in range(1, len(sku_dates)):
            prev_dt = sku_dates.iloc[idx - 1]
            next_dt = sku_dates.iloc[idx]
            delta = (next_dt - prev_dt).days
            if delta > 1:
                for offset in range(1, delta):
                    missing_dates.append((prev_dt + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"))
        sku_gaps[sku] = missing_dates
        total_gaps += len(missing_dates)

    return {
        "total_calendar_gaps": total_gaps,
        "missing_dates_by_sku": sku_gaps,
    }


def prepare_working_dataset(
    input_path: Path,
    working_path: Path,
    expected_sha256: str | None = None,
    verify_hash: bool = True,
    config: ForecastConfig | None = None,
    base_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load immutable raw input, verify hash & rules, and export separate working CSV."""
    sku_col = config.sku_column if config else "sku"
    date_col = config.date_column if config else "date"
    units_col = config.target_column if config else "units"
    promo_col = config.promotion_column if config else "promotion"

    if verify_hash and expected_sha256:
        actual_sha256 = verify_input_hash(input_path, expected_sha256)
        hash_verified = True
    else:
        actual_sha256 = compute_sha256(input_path)
        hash_verified = expected_sha256 is not None and actual_sha256 == expected_sha256.strip().lower()

    raw_df = load_csv(input_path, sku_column=sku_col)
    validated_df, report = validate_dataframe(raw_df, config=config)
    clean_df = sort_chronologically(validated_df, sku_column=sku_col, date_column=date_col)
    parity_ok = verify_record_preservation(
        raw_df,
        clean_df,
        sku_column=sku_col,
        date_column=date_col,
        units_column=units_col,
        promo_column=promo_col,
    )
    gap_info = detect_daily_gaps(clean_df, sku_column=sku_col, date_column=date_col)

    working_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(working_path, index=False)

    summary: dict[str, Any] = {
        "input_path": to_posix_relative(input_path, base_dir),
        "input_sha256": actual_sha256,
        "hash_verified": hash_verified,
        "working_dataset_path": to_posix_relative(working_path, base_dir),
        "validation_report": report,
        "raw_preserved_parity": parity_ok,
        "gap_info": gap_info,
    }
    return clean_df, summary
