# Task 04 Engineering Report — Package Reproducible Forecast

**Organization:** Swynex Technologies — ML Engineer Internship  
**Project:** Simulated Demand Forecasting  
**Task:** Task 04 — Package Reproducible Forecast  
**Configuration Version:** `1.0.0`

---

## 1. Problem Statement

Forecasting pipelines frequently fail reproducibility audits when configuration parameters live inside ad-hoc scripts, raw datasets are altered in place, missing or invalid records are silently coerced, or non-deterministic runtime timestamps change output hashes between runs. Task 04 packages the verified Task 03 chronological demand forecasting baselines into a standalone, reproducible Python package with explicit configuration, strict input integrity checks, automated two-run verification, and complete validation evidence.

---

## 2. Technical Implementation

The `task4` package (`src/task4/`) separates responsibilities into seven focused modules:

- `config.py`: Loads and validates `config/task4_forecast_config.json`, enforces positive integer `moving_average_window` and `forecast_horizon`, checks `train_ratio` bounds and `shuffle=false`, forbids silent imputation/dropping, and computes a canonical JSON SHA-256 (`5da4ab005a2ea9a2466471ef1b694026c640ce29a5aad82c37b54c67b53eab22`).
- `data_loader.py`: Preserves `sku` as `string` dtype, enforces SHA-256 verification against the expected digest (`493261720c19661447f1f1b9633a262fc0f0c373771622e0c071172c427c3082`), rejects missing or 0-byte CSVs, and builds `input_manifest.json`.
- `data_validator.py`: Rejects missing columns, 0-row tables, nulls, blank/whitespace-padded SKUs, invalid ISO `YYYY-MM-DD` dates, negative or fractional `units`, non-binary `promotion` values, and duplicate `(sku, date)` keys. Sorts deterministically via `mergesort`, verifies 1:1 record parity with raw input, checks daily calendar gaps, and writes `data/processed/working_dataset.csv`.
- `forecast_runner.py`: Reuses the Task 03 per-SKU chronological 80:20 holdout split (`max(train_date) < min(test_date)`) and implements both **Moving-Average Baseline (`k=3`)** and **Last-Value Baseline**. Clearly tags `historical_holdout` vs `future_forecast` (`horizon=1`) rows without fabricating future actuals or promotion flags.
- `metrics.py`: Computes MAE and RMSE using `sklearn.metrics` cross-checked against independent NumPy formulas (`tol=1e-12`), plus sMAPE, bias (`mean_error`), and max absolute error exclusively on `historical_holdout` rows.
- `reproducibility.py`: Executes strict two-run comparison (`pandas.testing.assert_frame_equal(..., check_exact=True)` + SHA-256 digest matching across all generated CSVs and JSONs) and creates `reproducibility_report.json`.
- `package_runner.py`: Orchestrates the CLI (`python -m task4.package_runner`), runs two-run verification before committing canonical outputs, and executes the `T01–T05` validation suite.

---

## 3. Data Processing

- **Immutable Input:** `data/raw/practice-data.csv` (160 synthetic records, 3,866 bytes, SHA-256 `493261720c19661447f1f1b9633a262fc0f0c373771622e0c071172c427c3082`).
- **Working Dataset:** `data/processed/working_dataset.csv` (160 rows, SHA-256 `ee43bd9293aa74a0e2d99c45ae42c5d7c64958f04ea3606b08c421b257dce635`).
- **SKU Breakdown:**
  - `SKU-01`: 54 records (`2026-01-01` to `2026-02-23`), 43 train / 11 holdout.
  - `SKU-02`: 53 records (`2026-01-01` to `2026-02-22`), 42 train / 11 holdout.
  - `SKU-03`: 53 records (`2026-01-01` to `2026-02-22`), 42 train / 11 holdout.
- **Integrity Checks:** 0 missing values, 0 duplicate `(sku, date)` keys, 0 internal calendar gaps, `units` in `[15, 41]`, `promotion` in `{0, 1}`.

---

## 4. Forecasting Methodology & Configuration Management

- **Selected Model:** `moving_average_baseline` (`Moving-Average Baseline`, trailing window $k=3$).
- **Comparison Model:** `last_value_baseline` (`Last-Value Baseline`, lag $1$).
- These baselines are deterministic statistical rules rather than serialized ML model weights; storing their exact formula parameters, split rule, validation constraints, and `configuration_version` (`1.0.0`) guarantees exact reconstruction on any compatible Python environment.

---

## 5. Output Descriptions & Observed Results

| Output Artifact | Path | Rows / Purpose |
| :--- | :--- | :--- |
| Forecast Predictions | `outputs/forecasts/forecast_predictions.csv` | 72 rows (66 holdout + 6 future `h=1`) |
| Forecast Comparison | `outputs/forecasts/forecast_comparison.csv` | 36 paired rows (33 holdout + 3 future `h=1`) |
| Forecast by SKU | `outputs/forecasts/forecast_by_sku.csv` | 6 rows (3 SKUs × 2 models + next-day prediction) |
| Overall Metrics | `outputs/metrics/forecast_metrics.csv` | Moving-Average MAE `3.7374`, RMSE `4.7666`; Last-Value MAE `4.6970`, RMSE `5.6702` |
| Run Metadata | `outputs/metadata/forecast_run_metadata.json` | Deterministic config, split, environment & output SHA-256s |
| Reproducibility Report | `outputs/metadata/reproducibility_report.json` | Run 1 vs Run 2 comparison (`PASSED`, `differences_found: []`) |
| Input Manifest | `outputs/metadata/input_manifest.json` | Raw input, data dictionary & working dataset provenance |

---

## 6. Validation & Reproducibility Results

- **Validation Suite (`validation/validation-results.csv`):** 5 / 5 cases **PASS** (`T01` Normal input, `T02` Missing/empty input, `T03` 5 constraint violations, `T04` Two-run reproducibility, `T05` Input hash mismatch & invalid horizon).
- **Reproducibility Comparison:** Run 1 and Run 2 produced **identical SHA-256 digests** across all 7 artifacts (`forecast_predictions`, `forecast_comparison`, `forecast_by_sku`, `forecast_metrics`, `working_dataset`, `forecast_run_metadata`, `input_manifest`) and passed `pandas.testing.assert_frame_equal(..., check_exact=True)` on all 5 CSV outputs.
- **Automated Pytest Suite:** 50 / 50 tests passed (`evidence/test_results.log`).

---

## 7. Technical Observations & Limitations

1. **Moving-Average Outperforms Persistence:** On the 33-row historical holdout, Moving-Average (`k=3`) lowers MAE by `20.4%` (`3.7374` vs `4.6970`) and RMSE by `15.9%` (`4.7666` vs `5.6702`) relative to Last-Value.
2. **Determinism Requires Metadata Discipline:** Removing volatile execution timestamps and random IDs from serialized metadata was essential to ensure byte-level hash parity between consecutive runs.
3. **Limitations:** See [`reports/limitations.md`](limitations.md) for synthetic sample size, univariate baseline, and one-step horizon constraints.
