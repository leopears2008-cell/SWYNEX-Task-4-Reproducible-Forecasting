"""Configuration loading, hashing, and strict validation for Task 04."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


SUPPORTED_MODELS: tuple[str, ...] = (
    "moving_average_baseline",
    "last_value_baseline",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "moving_average_baseline": "Moving-Average Baseline",
    "last_value_baseline": "Last-Value Baseline",
}


class ConfigError(ValueError):
    """Base exception raised for missing or invalid forecasting configuration."""


class ConfigNotFoundError(FileNotFoundError, ConfigError):
    """Raised when the JSON configuration file does not exist."""


class InvalidConfigError(ConfigError):
    """Raised when configuration fields violate schema or domain constraints."""


@dataclass(frozen=True)
class ForecastConfig:
    """Validated, immutable configuration for reproducible Task 04 forecasting."""

    project_name: str
    task_number: str
    configuration_version: str
    dataset_is_synthetic: bool
    dataset_path: str
    dataset_sha256: str
    data_dictionary_path: str
    working_dataset_path: str
    target_column: str
    date_column: str
    sku_column: str
    promotion_column: str
    forecast_model_names: tuple[str, ...]
    selected_model: str
    moving_average_window: int
    forecast_horizon: int
    chronological_split: dict[str, Any]
    missing_value_policy: dict[str, Any]
    validation_rules: dict[str, Any]
    output_directory: str
    output_files: dict[str, str]
    model_specifications: dict[str, Any]
    config_sha256: str
    raw_dict: dict[str, Any]

    @property
    def train_ratio(self) -> float:
        return float(self.chronological_split["train_ratio"])

    @property
    def min_train_obs(self) -> int:
        return int(self.chronological_split.get("min_train_obs", 1))

    @property
    def min_test_obs(self) -> int:
        return int(self.chronological_split.get("min_test_obs", 1))

    @property
    def verify_input_sha256(self) -> bool:
        return bool(self.validation_rules.get("verify_input_sha256", True))

    @property
    def required_columns(self) -> tuple[str, ...]:
        cols = self.validation_rules.get(
            "required_columns",
            [self.date_column, self.sku_column, self.target_column, self.promotion_column],
        )
        return tuple(str(c) for c in cols)


def get_repo_root() -> Path:
    """Return the repository root directory containing ``src/task4``."""
    return Path(__file__).resolve().parent.parent.parent


def resolve_repo_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a relative path against ``base_dir`` (defaulting to repo root)."""
    root = base_dir or get_repo_root()
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def to_posix_relative(file_path: Path, base_dir: Path | None = None) -> str:
    """Return a clean POSIX path relative to ``base_dir`` when inside it."""
    root = (base_dir or get_repo_root()).resolve()
    try:
        return file_path.resolve().relative_to(root).as_posix()
    except ValueError:
        return file_path.as_posix()


def compute_canonical_json_sha256(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest from canonicalized JSON."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidConfigError(
            f"Configuration field '{field_name}' must be a positive integer >= 1; got {value!r}."
        )
    return value


def validate_config_dict(raw: dict[str, Any]) -> ForecastConfig:
    """Validate raw JSON config dictionary and return an immutable ``ForecastConfig``."""
    if not isinstance(raw, dict):
        raise InvalidConfigError("Configuration root must be a JSON object.")

    required_keys = [
        "project_name",
        "task_number",
        "configuration_version",
        "dataset_path",
        "dataset_sha256",
        "working_dataset_path",
        "target_column",
        "date_column",
        "sku_column",
        "promotion_column",
        "forecast_model_names",
        "selected_model",
        "moving_average_window",
        "forecast_horizon",
        "chronological_split",
        "missing_value_policy",
        "validation_rules",
        "output_directory",
    ]
    missing = [key for key in required_keys if key not in raw]
    if missing:
        raise InvalidConfigError(f"Missing required configuration field(s): {missing}.")

    ma_window = _require_positive_int(raw["moving_average_window"], "moving_average_window")
    horizon = _require_positive_int(raw["forecast_horizon"], "forecast_horizon")

    model_names = raw["forecast_model_names"]
    if not isinstance(model_names, list) or not model_names:
        raise InvalidConfigError("'forecast_model_names' must be a non-empty list of model names.")
    model_names_tuple = tuple(str(m) for m in model_names)
    unsupported = [m for m in model_names_tuple if m not in SUPPORTED_MODELS]
    if unsupported:
        raise InvalidConfigError(
            f"Unsupported forecast model(s): {unsupported}. Supported: {list(SUPPORTED_MODELS)}."
        )

    selected_model = str(raw["selected_model"])
    if selected_model not in model_names_tuple:
        raise InvalidConfigError(
            f"'selected_model' ({selected_model!r}) must be one of {list(model_names_tuple)}."
        )

    split_cfg = raw["chronological_split"]
    if not isinstance(split_cfg, dict) or "train_ratio" not in split_cfg:
        raise InvalidConfigError("'chronological_split' must be an object containing 'train_ratio'.")
    train_ratio = split_cfg["train_ratio"]
    if isinstance(train_ratio, bool) or not isinstance(train_ratio, (int, float)):
        raise InvalidConfigError(f"'train_ratio' must be numeric; got {train_ratio!r}.")
    if not (0.0 < float(train_ratio) < 1.0):
        raise InvalidConfigError(f"'train_ratio' must be strictly in (0, 1); got {train_ratio!r}.")
    if split_cfg.get("shuffle", False) is not False:
        raise InvalidConfigError("Chronological split forbids shuffling ('shuffle' must be false).")
    _require_positive_int(split_cfg.get("min_train_obs", 1), "chronological_split.min_train_obs")
    _require_positive_int(split_cfg.get("min_test_obs", 1), "chronological_split.min_test_obs")

    missing_policy = raw["missing_value_policy"]
    if not isinstance(missing_policy, dict):
        raise InvalidConfigError("'missing_value_policy' must be a JSON object.")
    if missing_policy.get("silent_imputation", False) is not False:
        raise InvalidConfigError("Configuration forbids silent imputation ('silent_imputation' must be false).")
    if missing_policy.get("silent_drop", False) is not False:
        raise InvalidConfigError("Configuration forbids silent record dropping ('silent_drop' must be false).")

    val_rules = raw["validation_rules"]
    if not isinstance(val_rules, dict):
        raise InvalidConfigError("'validation_rules' must be a JSON object.")

    dataset_sha = str(raw["dataset_sha256"]).strip().lower()
    if val_rules.get("verify_input_sha256", True) and len(dataset_sha) != 64:
        raise InvalidConfigError(
            f"'dataset_sha256' must be a 64-character hex SHA-256 digest; got {dataset_sha!r}."
        )

    output_files = raw.get(
        "output_files",
        {
            "forecast_predictions": f"{raw['output_directory']}/forecasts/forecast_predictions.csv",
            "forecast_comparison": f"{raw['output_directory']}/forecasts/forecast_comparison.csv",
            "forecast_by_sku": f"{raw['output_directory']}/forecasts/forecast_by_sku.csv",
            "forecast_metrics": f"{raw['output_directory']}/metrics/forecast_metrics.csv",
            "forecast_run_metadata": f"{raw['output_directory']}/metadata/forecast_run_metadata.json",
            "reproducibility_report": f"{raw['output_directory']}/metadata/reproducibility_report.json",
            "input_manifest": f"{raw['output_directory']}/metadata/input_manifest.json",
        },
    )

    config_sha = compute_canonical_json_sha256(raw)

    return ForecastConfig(
        project_name=str(raw["project_name"]),
        task_number=str(raw["task_number"]),
        configuration_version=str(raw["configuration_version"]),
        dataset_is_synthetic=bool(raw.get("dataset_is_synthetic", True)),
        dataset_path=str(raw["dataset_path"]),
        dataset_sha256=dataset_sha,
        data_dictionary_path=str(raw.get("data_dictionary_path", "data/raw/data-dictionary.csv")),
        working_dataset_path=str(raw["working_dataset_path"]),
        target_column=str(raw["target_column"]),
        date_column=str(raw["date_column"]),
        sku_column=str(raw["sku_column"]),
        promotion_column=str(raw["promotion_column"]),
        forecast_model_names=model_names_tuple,
        selected_model=selected_model,
        moving_average_window=ma_window,
        forecast_horizon=horizon,
        chronological_split=dict(split_cfg),
        missing_value_policy=dict(missing_policy),
        validation_rules=dict(val_rules),
        output_directory=str(raw["output_directory"]),
        output_files={str(k): str(v) for k, v in output_files.items()},
        model_specifications=dict(raw.get("model_specifications", {})),
        config_sha256=config_sha,
        raw_dict=dict(raw),
    )


def load_forecast_config(config_path: str | Path) -> ForecastConfig:
    """Load and validate a Task 04 JSON configuration file."""
    path = Path(config_path)
    if not path.exists() or not path.is_file():
        raise ConfigNotFoundError(f"Configuration file not found: {path.as_posix()}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise InvalidConfigError(f"Failed to read configuration file '{path.as_posix()}': {exc}") from exc

    if not raw_text.strip():
        raise InvalidConfigError(f"Configuration file is empty: {path.as_posix()}")

    try:
        raw_dict = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise InvalidConfigError(
            f"Configuration file '{path.as_posix()}' contains invalid JSON: {exc}"
        ) from exc

    return validate_config_dict(raw_dict)
