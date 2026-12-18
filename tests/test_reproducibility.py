"""Tests for configuration validation, config changes, and two-run reproducibility."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import pytest

from task4.config import (
    ConfigNotFoundError,
    InvalidConfigError,
    get_repo_root,
    load_forecast_config,
    validate_config_dict,
)
from task4.data_loader import InputHashMismatchError
from task4.package_runner import execute_single_run
from task4.reproducibility import compare_run_outputs


REPO_ROOT = get_repo_root()
CONFIG_PATH = REPO_ROOT / "config" / "task4_forecast_config.json"
PRACTICE_DATA = REPO_ROOT / "data" / "raw" / "practice-data.csv"


def test_two_consecutive_runs_are_identical(tmp_path: Path) -> None:
    cfg = load_forecast_config(CONFIG_PATH)

    run1 = execute_single_run(
        config=cfg,
        base_dir=REPO_ROOT,
        output_root_override=tmp_path / "run1",
        working_path_override=tmp_path / "run1" / "working_dataset.csv",
    )
    run2 = execute_single_run(
        config=cfg,
        base_dir=REPO_ROOT,
        output_root_override=tmp_path / "run2",
        working_path_override=tmp_path / "run2" / "working_dataset.csv",
    )

    report = compare_run_outputs(
        input_hash=run1.data_summary["input_sha256"],
        config_hash=cfg.config_sha256,
        configuration_version=cfg.configuration_version,
        run1_paths=run1.output_paths,
        run2_paths=run2.output_paths,
    )

    assert report.execution_status == "PASSED"
    assert report.equality_result is True
    assert report.differences_found == []
    assert all(report.dataframe_equality_checks.values())
    assert report.first_run_output_hashes == report.second_run_output_hashes


def test_missing_config_raises_config_not_found(tmp_path: Path) -> None:
    with pytest.raises(ConfigNotFoundError):
        load_forecast_config(tmp_path / "missing_config.json")


@pytest.mark.parametrize("bad_horizon", [0, -1, True, "2", 1.5])
def test_invalid_forecast_horizon_rejected(bad_horizon: object) -> None:
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["forecast_horizon"] = bad_horizon
    with pytest.raises(InvalidConfigError):
        validate_config_dict(raw)


@pytest.mark.parametrize("bad_window", [0, -3, False, "3"])
def test_invalid_moving_average_window_rejected(bad_window: object) -> None:
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["moving_average_window"] = bad_window
    with pytest.raises(InvalidConfigError):
        validate_config_dict(raw)


def test_configuration_change_changes_outputs_deterministically(tmp_path: Path) -> None:
    base_raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg1 = validate_config_dict(base_raw)

    mod_raw = dict(base_raw)
    mod_raw["forecast_horizon"] = 2
    mod_raw["selected_model"] = "last_value_baseline"
    cfg2 = validate_config_dict(mod_raw)

    assert cfg1.config_sha256 != cfg2.config_sha256

    r1 = execute_single_run(
        config=cfg1,
        base_dir=REPO_ROOT,
        output_root_override=tmp_path / "c1",
        working_path_override=tmp_path / "c1" / "working.csv",
    )
    r2 = execute_single_run(
        config=cfg2,
        base_dir=REPO_ROOT,
        output_root_override=tmp_path / "c2",
        working_path_override=tmp_path / "c2" / "working.csv",
    )

    fut1 = r1.forecast_bundle.predictions_df.loc[
        r1.forecast_bundle.predictions_df["forecast_type"] == "future_forecast"
    ]
    fut2 = r2.forecast_bundle.predictions_df.loc[
        r2.forecast_bundle.predictions_df["forecast_type"] == "future_forecast"
    ]
    assert len(fut1) == 6
    assert len(fut2) == 12
    assert r2.metadata["selected_model"] == "last_value_baseline"


def test_pipeline_rejects_input_hash_mismatch(tmp_path: Path) -> None:
    cfg = load_forecast_config(CONFIG_PATH)
    tampered = tmp_path / "tampered_input.csv"
    shutil.copyfile(PRACTICE_DATA, tampered)
    with tampered.open("a", encoding="utf-8") as handle:
        handle.write("2026-02-24,SKU-01,30,0\n")

    out_dir = tmp_path / "tampered_out"
    with pytest.raises(InputHashMismatchError):
        execute_single_run(
            config=cfg,
            base_dir=REPO_ROOT,
            output_root_override=out_dir,
            working_path_override=tmp_path / "tampered_work.csv",
            input_path_override=tampered,
        )
    assert not out_dir.exists()
