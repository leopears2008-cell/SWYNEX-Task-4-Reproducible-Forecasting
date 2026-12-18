"""Tests for data loading, SKU text preservation, and SHA-256 verification."""

from __future__ import annotations

from pathlib import Path
import shutil
import pytest

from task4.config import get_repo_root, load_forecast_config
from task4.data_loader import (
    EmptyInputFileError,
    InputHashMismatchError,
    compute_sha256,
    load_csv,
    load_data_dictionary,
    verify_input_hash,
)


REPO_ROOT = get_repo_root()
CONFIG_PATH = REPO_ROOT / "config" / "task4_forecast_config.json"
PRACTICE_DATA = REPO_ROOT / "data" / "raw" / "practice-data.csv"
DATA_DICT = REPO_ROOT / "data" / "raw" / "data-dictionary.csv"


def test_practice_data_loads_with_sku_preserved_as_string() -> None:
    df = load_csv(PRACTICE_DATA)
    assert len(df) == 160
    assert list(df.columns) == ["date", "sku", "units", "promotion"]
    assert str(df["sku"].dtype) == "string"
    assert sorted(df["sku"].unique().tolist()) == ["SKU-01", "SKU-02", "SKU-03"]


def test_input_sha256_matches_saved_configuration() -> None:
    cfg = load_forecast_config(CONFIG_PATH)
    digest = verify_input_hash(PRACTICE_DATA, cfg.dataset_sha256)
    assert digest == cfg.dataset_sha256


def test_input_hash_mismatch_raises(tmp_path: Path) -> None:
    cfg = load_forecast_config(CONFIG_PATH)
    tampered = tmp_path / "tampered.csv"
    shutil.copyfile(PRACTICE_DATA, tampered)
    with tampered.open("a", encoding="utf-8") as handle:
        handle.write("2026-02-24,SKU-01,25,0\n")

    assert compute_sha256(tampered) != cfg.dataset_sha256
    with pytest.raises(InputHashMismatchError):
        verify_input_hash(tampered, cfg.dataset_sha256)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "does_not_exist.csv")


def test_zero_byte_csv_raises_empty_input_file_error(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(EmptyInputFileError):
        load_csv(empty)


def test_data_dictionary_loads_cleanly() -> None:
    dd = load_data_dictionary(DATA_DICT)
    assert len(dd) == 4
    assert list(dd["field"]) == ["date", "sku", "units", "promotion"]
