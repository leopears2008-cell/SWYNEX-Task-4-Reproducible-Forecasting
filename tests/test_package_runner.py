"""Integration and CLI tests for the Task 04 reproducible forecasting package."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from task4.config import get_repo_root, load_forecast_config
from task4.data_loader import compute_sha256
from task4.package_runner import run_reproducible_package


REPO_ROOT = get_repo_root()
CONFIG_PATH = REPO_ROOT / "config" / "task4_forecast_config.json"
PRACTICE_DATA = REPO_ROOT / "data" / "raw" / "practice-data.csv"


def test_end_to_end_package_runner_preserves_original_and_writes_all_outputs() -> None:
    cfg = load_forecast_config(CONFIG_PATH)
    pre_hash = compute_sha256(PRACTICE_DATA)
    assert pre_hash == cfg.dataset_sha256

    result = run_reproducible_package(config_path=CONFIG_PATH, with_validation=True)
    post_hash = compute_sha256(PRACTICE_DATA)
    assert post_hash == pre_hash

    assert result.reproducibility_report.equality_result is True
    assert result.validation_results_df is not None
    assert (result.validation_results_df["pass_fail"] == "PASS").all()

    expected_outputs = [
        REPO_ROOT / "outputs" / "forecasts" / "forecast_predictions.csv",
        REPO_ROOT / "outputs" / "forecasts" / "forecast_comparison.csv",
        REPO_ROOT / "outputs" / "forecasts" / "forecast_by_sku.csv",
        REPO_ROOT / "outputs" / "metrics" / "forecast_metrics.csv",
        REPO_ROOT / "outputs" / "metadata" / "forecast_run_metadata.json",
        REPO_ROOT / "outputs" / "metadata" / "reproducibility_report.json",
        REPO_ROOT / "outputs" / "metadata" / "input_manifest.json",
        REPO_ROOT / "data" / "processed" / "working_dataset.csv",
        REPO_ROOT / "validation" / "validation-results.csv",
    ]
    for path in expected_outputs:
        assert path.exists(), f"Missing expected output: {path}"

    repro_json = json.loads(
        (REPO_ROOT / "outputs" / "metadata" / "reproducibility_report.json").read_text(encoding="utf-8")
    )
    assert repro_json["execution_status"] == "PASSED"
    assert repro_json["equality_result"] is True


def test_cli_execution_succeeds_from_repo_root() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "task4.package_runner", "--skip-validation"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert "Task 04 pipeline succeeded" in proc.stdout
    assert "reproducible=True" in proc.stdout


def test_cli_fails_cleanly_on_missing_config(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "task4.package_runner", "--config", str(tmp_path / "missing.json")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "ConfigNotFoundError" in proc.stderr
