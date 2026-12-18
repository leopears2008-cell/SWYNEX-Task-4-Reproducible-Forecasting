"""Reproducibility verification harness comparing two independent pipeline runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import pandas as pd

from .data_loader import compute_sha256


COMPARED_CSV_KEYS: tuple[str, ...] = (
    "forecast_predictions",
    "forecast_comparison",
    "forecast_metrics",
    "forecast_by_sku",
    "working_dataset",
)


@dataclass(frozen=True)
class ReproducibilityReport:
    """Structured result of comparing two independent runs on identical inputs/config."""

    input_hash: str
    config_hash: str
    configuration_version: str
    execution_status: str
    first_run_output_hashes: dict[str, str]
    second_run_output_hashes: dict[str, str]
    dataframe_equality_checks: dict[str, bool]
    equality_result: bool
    differences_found: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_hash": self.input_hash,
            "config_hash": self.config_hash,
            "configuration_version": self.configuration_version,
            "execution_status": self.execution_status,
            "first_run_output_hashes": dict(self.first_run_output_hashes),
            "second_run_output_hashes": dict(self.second_run_output_hashes),
            "dataframe_equality_checks": dict(self.dataframe_equality_checks),
            "equality_result": self.equality_result,
            "differences_found": list(self.differences_found),
        }


def _read_csv_for_comparison(path: Path) -> pd.DataFrame:
    """Read a generated CSV with explicit text preservation on string identifiers."""
    return pd.read_csv(
        path,
        dtype={
            "sku": "string",
            "date": "string",
            "forecast_date": "string",
            "forecast_type": "string",
            "model_name": "string",
            "selected_model_name": "string",
            "forecast_configuration_version": "string",
        },
    )


def compare_run_outputs(
    input_hash: str,
    config_hash: str,
    configuration_version: str,
    run1_paths: dict[str, Path],
    run2_paths: dict[str, Path],
) -> ReproducibilityReport:
    """Compare all generated CSVs and JSON metadata across two independent runs."""
    run1_hashes: dict[str, str] = {}
    run2_hashes: dict[str, str] = {}
    df_checks: dict[str, bool] = {}
    differences: list[str] = []

    all_keys = sorted(set(run1_paths.keys()) | set(run2_paths.keys()))
    for key in all_keys:
        p1 = run1_paths.get(key)
        p2 = run2_paths.get(key)
        if p1 is None or not p1.exists():
            differences.append(f"Run 1 missing output '{key}'.")
            continue
        if p2 is None or not p2.exists():
            differences.append(f"Run 2 missing output '{key}'.")
            continue

        h1 = compute_sha256(p1)
        h2 = compute_sha256(p2)
        run1_hashes[key] = h1
        run2_hashes[key] = h2
        if h1 != h2:
            differences.append(f"SHA-256 mismatch for '{key}': run1={h1} vs run2={h2}.")

        if key in COMPARED_CSV_KEYS:
            df1 = _read_csv_for_comparison(p1)
            df2 = _read_csv_for_comparison(p2)
            try:
                pd.testing.assert_frame_equal(df1, df2, check_exact=True)
                df_checks[key] = True
            except AssertionError as exc:
                df_checks[key] = False
                differences.append(f"DataFrame inequality in '{key}': {exc}")

    equality_result = (
        len(differences) == 0
        and len(df_checks) == len(COMPARED_CSV_KEYS)
        and all(df_checks.values())
    )
    status = "PASSED" if equality_result else "FAILED"

    return ReproducibilityReport(
        input_hash=input_hash,
        config_hash=config_hash,
        configuration_version=configuration_version,
        execution_status=status,
        first_run_output_hashes=run1_hashes,
        second_run_output_hashes=run2_hashes,
        dataframe_equality_checks=df_checks,
        equality_result=equality_result,
        differences_found=differences,
    )
