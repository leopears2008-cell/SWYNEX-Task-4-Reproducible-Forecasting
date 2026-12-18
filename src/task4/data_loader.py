"""CSV loading, SHA-256 verification, and input manifest generation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
import pandas as pd

from .config import to_posix_relative


class DataLoadError(Exception):
    """Raised when an input file cannot be found or parsed as CSV."""


class EmptyInputFileError(DataLoadError):
    """Raised when an input CSV file is 0 bytes or lacks a header."""


class InputHashMismatchError(DataLoadError):
    """Raised when the input file SHA-256 digest does not match the configured hash."""


def compute_sha256(file_path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``file_path``."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path.as_posix()}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_input_hash(file_path: str | Path, expected_sha256: str) -> str:
    """Verify ``file_path`` matches ``expected_sha256`` and return the actual digest."""
    actual_sha256 = compute_sha256(file_path)
    expected_norm = expected_sha256.strip().lower()
    if actual_sha256 != expected_norm:
        raise InputHashMismatchError(
            f"Input SHA-256 mismatch for '{Path(file_path).as_posix()}': "
            f"expected {expected_norm}, observed {actual_sha256}."
        )
    return actual_sha256


def load_csv(file_path: str | Path, sku_column: str = "sku") -> pd.DataFrame:
    """Load an immutable CSV file while preserving ``sku`` strictly as text.

    Raises:
        FileNotFoundError: If ``file_path`` is missing.
        EmptyInputFileError: If the file is 0 bytes or has no CSV header.
        DataLoadError: If CSV parsing fails.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path.as_posix()}")

    if path.stat().st_size == 0:
        raise EmptyInputFileError(f"Input file is empty (0 bytes): {path.as_posix()}")

    try:
        df = pd.read_csv(
            path,
            dtype={sku_column: "string"},
            keep_default_na=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise EmptyInputFileError(
            f"Input CSV has no header or data: {path.as_posix()}"
        ) from exc
    except Exception as exc:
        raise DataLoadError(f"Failed to read CSV file '{path.as_posix()}': {exc}") from exc

    return df


def load_data_dictionary(file_path: str | Path) -> pd.DataFrame:
    """Load the official data-dictionary CSV preserving all text columns."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Data dictionary file not found: {path.as_posix()}")
    return pd.read_csv(path, dtype="string")


def build_input_manifest(
    input_path: Path,
    working_path: Path,
    actual_sha256: str,
    expected_sha256: str | None,
    hash_verified: bool,
    row_count: int,
    columns: list[str],
    data_dictionary_path: Path | None = None,
    base_dir: Path | None = None,
    working_display_path: str | None = None,
) -> dict[str, Any]:
    """Create a deterministic input provenance manifest dictionary."""
    working_sha256 = compute_sha256(working_path) if working_path.exists() else None
    manifest: dict[str, Any] = {
        "dataset_is_synthetic": True,
        "dataset_description": "Swynex Technologies simulated demand forecasting practice dataset (synthetic).",
        "original_input": {
            "path": to_posix_relative(input_path, base_dir),
            "sha256": actual_sha256,
            "expected_sha256": expected_sha256.lower() if expected_sha256 else None,
            "hash_verified": hash_verified,
            "file_size_bytes": int(input_path.stat().st_size),
            "row_count": int(row_count),
            "columns": list(columns),
            "immutable_original_preserved": True,
        },
        "working_dataset": {
            "path": working_display_path or to_posix_relative(working_path, base_dir),
            "sha256": working_sha256,
            "row_count": int(row_count),
        },
    }
    if data_dictionary_path is not None and data_dictionary_path.exists():
        manifest["data_dictionary"] = {
            "path": to_posix_relative(data_dictionary_path, base_dir),
            "sha256": compute_sha256(data_dictionary_path),
        }
    return manifest
