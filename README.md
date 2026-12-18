# SWYNEX Task 04 — Package Reproducible Forecast

**Organization:** Swynex Technologies — ML Engineer Internship  
**Task:** Task 04 — Package Reproducible Forecast  
**Project:** Simulated Demand Forecasting  
**Repository:** [SWYNEX-Task-4-Reproducible-Forecasting](https://github.com/leopears2008-cell/SWYNEX-Task-4-Reproducible-Forecasting)  
**Prior Task Reference:** [Task-3-Demand-Forecast-Error-Analysis](https://github.com/leopears2008-cell/Task-3-Demand-Forecast-Error-Analysis)

> **Synthetic Practice Data Disclaimer:** All datasets (`data/raw/practice-data.csv`) used in this project are **synthetic internship practice data** created solely for simulated demand forecasting evaluation. Nothing in this repository represents real client demand, production inventory, or live deployment metrics.

---

## 1. Objective

Package the verified chronological demand forecasting baselines from Tasks 01–03 into a **self-contained, configuration-driven, deterministically reproducible** Python package that:

1. Stores explicit model, split, validation, and output configuration in `config/task4_forecast_config.json`.
2. Enforces strict SHA-256 verification and immutability on the fixed original dataset (`data/raw/practice-data.csv`).
3. Reproduces identical forecasts, evaluation metrics, working data, and metadata across consecutive runs.
4. Clearly separates historical holdout predictions (with actuals and errors) from out-of-sample future forecasts (where actual demand is unknown and never invented).
5. Validates normal, missing/empty, constraint-violating, and config/hash-mismatch failure modes with observable log evidence.

---

## 2. Problem Statement

Ad-hoc forecasting scripts often suffer from silent data mutations, unrecorded hyperparameters, hidden future leakage, changing timestamps inside output artifacts, and irreproducible runs. Task 04 solves this by locking the entire data-to-forecast workflow behind a versioned JSON configuration, immutable input hashing, strict validation guards, deterministic sorting/evaluation, and an automated two-run verification harness (`RUN 1` vs `RUN 2`).

---

## 3. Project Architecture

```text
config/task4_forecast_config.json + data/raw/practice-data.csv
   │
   ▼  (1) Load & Validate Config (src/task4/config.py)
   │      - Checks horizon >= 1, window >= 1, selected_model, split, no silent imputation
   ▼  (2) Verify Input SHA-256 & Load Raw CSV (src/task4/data_loader.py)
   │      - Preserves `sku` as text; rejects tampered/missing/0-byte files
   ▼  (3) Validate Schema, Domains & Keys + Sort (src/task4/data_validator.py)
   │      - Rejects nulls, negative units, promo ∉ {0,1}, bad ISO dates, duplicate (sku, date)
   │      - Writes separate working copy: data/processed/working_dataset.csv
   ▼  (4) Chronological Holdout + Future Forecast (src/task4/forecast_runner.py)
   │      - Per-SKU 80:20 chronological split (max train_date < min test_date)
   │      - Moving-Average (k=3) [selected] & Last-Value [comparison]
   │      - Separate historical_holdout vs future_forecast (horizon=1 day)
   ▼  (5) Verified Holdout Metrics (src/task4/metrics.py)
   │      - sklearn.metrics cross-checked against independent NumPy within 1e-12
   ▼  (6) Two-Run Reproducibility Verification (src/task4/reproducibility.py)
          - Executes RUN 1 and RUN 2 independently; asserts exact DataFrame & SHA-256 parity
```

---

## 4. Dataset Description

- **Source file (immutable):** `data/raw/practice-data.csv` (160 records, 3,866 bytes)
- **SHA-256:** `493261720c19661447f1f1b9633a262fc0f0c373771622e0c071172c427c3082`
- **Data dictionary:** `data/raw/data-dictionary.csv`
- **Working copy:** `data/processed/working_dataset.csv` (sorted ascending by `sku`, `date`; 1:1 record parity verified)
- **SKUs covered:** `SKU-01` (54 rows: `2026-01-01` to `2026-02-23`), `SKU-02` (53 rows: `2026-01-01` to `2026-02-22`), `SKU-03` (53 rows: `2026-01-01` to `2026-02-22`)
- **Calendar gaps:** `0` internal missing dates across all SKUs; `0` missing values; `0` duplicate `(sku, date)` keys.

| Field | Example | Type Contract | Constraints |
| :--- | :--- | :--- | :--- |
| `date` | `2026-01-01` | ISO `YYYY-MM-DD` string | Valid calendar date; strictly monotonic after sort |
| `sku` | `SKU-01` | Text (`string` dtype) | Non-empty, no leading/trailing spaces; never coerced to numeric |
| `units` | `21` | Non-negative `int64` | Finite whole integer `>= 0` |
| `promotion` | `0` | Binary `int64` | Strictly in `{0, 1}` |

---

## 5. Forecasting Methodology

Both models are **deterministic statistical baselines** carried forward from Tasks 02 and 03 (not serialized trained ML weights; they are reconstructed deterministically from `config/task4_forecast_config.json` and chronological history):

1. **Moving-Average Baseline (Selected Default, `window = 3`):**
   $$\hat{y}_{s,t} = \frac{1}{3} \sum_{i=1}^{3} y_{s,t-i}$$
   Implemented per SKU using `.rolling(window=3, min_periods=3).mean().shift(1)` so only strictly prior observations (`t-3`, `t-2`, `t-1`) are used.
2. **Last-Value Baseline (Comparison Model):**
   $$\hat{y}_{s,t} = y_{s,t-1}$$
   Implemented per SKU using `.shift(1)`.

- **Chronological Split:** Per-SKU `floor(0.8 * n)` training (`SKU-01`: 43, `SKU-02`: 42, `SKU-03`: 42) and `n - floor(0.8 * n)` holdout (`11` rows per SKU = `33` paired holdout rows total).
- **Future Forecasting (`forecast_horizon = 1` day):** Generates next-day predictions after each SKU's final observed date (`2026-02-24` for `SKU-01`; `2026-02-23` for `SKU-02` and `SKU-03`). `actual_units`, `forecast_error`, `absolute_error`, `squared_error`, and `promotion` remain `NaN` for future rows. Neither baseline uses `promotion` as a predictor.

---

## 6. Configuration Management

All runtime settings live in [`config/task4_forecast_config.json`](config/task4_forecast_config.json) (version `1.0.0`, canonical SHA-256 `5da4ab005a2ea9a2466471ef1b694026c640ce29a5aad82c37b54c67b53eab22`):

- Dataset path, expected SHA-256 digest, working path, and column contracts (`date`, `sku`, `units`, `promotion`).
- `selected_model`: `"moving_average_baseline"` (with `"last_value_baseline"` preserved for paired comparison).
- `moving_average_window`: `3`; `forecast_horizon`: `1`.
- `chronological_split`: `train_ratio = 0.8`, `shuffle = false`.
- `missing_value_policy`: `strategy = "reject_missing"`, `silent_imputation = false`, `silent_drop = false`.
- `validation_rules`: strict schema, ISO dates, integer non-negative units, binary promotion, unique `(sku, date)` keys, and `verify_input_sha256 = true`.

---

## 7. Reproducibility Process

`run_reproducible_package()` executes two isolated runs (`RUN 1` and `RUN 2`) in fresh temporary directories using the identical fixed input and configuration, then calls `compare_run_outputs()`:

1. Asserts exact DataFrame equality (`pandas.testing.assert_frame_equal(..., check_exact=True)`) on `forecast_predictions.csv`, `forecast_comparison.csv`, `forecast_metrics.csv`, `forecast_by_sku.csv`, and `working_dataset.csv`.
2. Compares SHA-256 digests of every CSV and JSON artifact (`forecast_run_metadata.json`, `input_manifest.json`) across `RUN 1` and `RUN 2`.
3. Deliberately excludes volatile wall-clock timestamps and random execution UUIDs from generated outputs so both runs remain byte-for-byte identical.
4. Persists `outputs/metadata/reproducibility_report.json` (`execution_status: "PASSED"`, `equality_result: true`, `differences_found: []`).

---

## 8. Validation Cases

Executed against the schema in `validation/validation-template.csv` and recorded in [`validation/validation-results.csv`](validation/validation-results.csv):

| Test ID | Test Case | Status | Evidence |
| :--- | :--- | :---: | :--- |
| `T01` | Normal input (`practice-data.csv`, 160 rows) | **PASS** | `evidence/normal_case.log` |
| `T02` | Missing or empty input (missing file, 0-byte CSV, 0-row CSV) | **PASS** | `evidence/missing_input_case.log` |
| `T03` | Constraint violations (negative units, promo=2, invalid date `2026-02-30`, duplicate key, NaN units) | **PASS** | `evidence/invalid_input_case.log` |
| `T04` | Fixed-input reproducibility (`RUN 1` vs `RUN 2` strict equality & SHA-256 parity) | **PASS** | `evidence/reproducibility_test.log` |
| `T05` | Input SHA-256 mismatch & invalid `forecast_horizon` (`0`) rejection | **PASS** | `tests/test_data_loader.py`, `tests/test_reproducibility.py` |

---

## 9. Evaluation Metrics & Actual Outputs

### Historical Holdout Evaluation (`n = 33` paired rows, `2026-02-12` to `2026-02-23`)

| Model | Selected | MAE | RMSE | sMAPE (%) | Mean Error | Max Abs Error | Observations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Moving-Average Baseline (`k=3`)** | **Yes** | **3.7374** | **4.7666** | **11.3376** | 0.7677 | 14.0 | 33 |
| Last-Value Baseline | No | 4.6970 | 5.6702 | 14.2944 | 0.3333 | 14.0 | 33 |

### Per-SKU Holdout Metrics & Next-Day (`horizon = 1`) Future Forecasts

| SKU | Model | MAE | RMSE | Holdout n | Latest Observed Date | Next Forecast Date | Predicted Units |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | Moving-Average Baseline | 3.8182 | 5.3992 | 11 | `2026-02-23` | `2026-02-24` | `35.0` |
| `SKU-01` | Last-Value Baseline | 4.8182 | 6.3030 | 11 | `2026-02-23` | `2026-02-24` | `30.0` |
| `SKU-02` | Moving-Average Baseline | 3.7273 | 4.6374 | 11 | `2026-02-22` | `2026-02-23` | `36.666667` |
| `SKU-02` | Last-Value Baseline | 4.8182 | 5.2829 | 11 | `2026-02-22` | `2026-02-23` | `38.0` |
| `SKU-03` | Moving-Average Baseline | 3.6667 | 4.1839 | 11 | `2026-02-22` | `2026-02-23` | `33.333333` |
| `SKU-03` | Last-Value Baseline | 4.4545 | 5.3683 | 11 | `2026-02-22` | `2026-02-23` | `37.0` |

### Generated Output Artifacts

- `outputs/forecasts/forecast_predictions.csv` (72 rows: 66 `historical_holdout` + 6 `future_forecast`)
- `outputs/forecasts/forecast_comparison.csv` (36 paired rows: 33 `historical_holdout` + 3 `future_forecast`)
- `outputs/forecasts/forecast_by_sku.csv` (6 rows: per-SKU holdout metrics + next-day forecast)
- `outputs/metrics/forecast_metrics.csv` (2 rows: overall baseline comparison)
- `outputs/metadata/forecast_run_metadata.json`
- `outputs/metadata/reproducibility_report.json`
- `outputs/metadata/input_manifest.json`

---

## 10. Project Structure

```text
SWYNEX-Task-4-Reproducible-Forecasting/
├── .github/workflows/tests.yml
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── pytest.ini
├── requirements.txt
├── config/
│   └── task4_forecast_config.json
├── data/
│   ├── raw/
│   │   ├── data-dictionary.csv
│   │   └── practice-data.csv
│   └── processed/
│       └── working_dataset.csv
├── src/
│   └── task4/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── data_validator.py
│       ├── forecast_runner.py
│       ├── metrics.py
│       ├── package_runner.py
│       └── reproducibility.py
├── outputs/
│   ├── forecasts/
│   │   ├── forecast_by_sku.csv
│   │   ├── forecast_comparison.csv
│   │   └── forecast_predictions.csv
│   ├── metrics/
│   │   └── forecast_metrics.csv
│   └── metadata/
│       ├── forecast_run_metadata.json
│       ├── input_manifest.json
│       └── reproducibility_report.json
├── validation/
│   ├── validation-results.csv
│   ├── validation-template.csv
│   └── validation_report.md
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_data_validation.py
│   ├── test_forecasting.py
│   ├── test_package_runner.py
│   └── test_reproducibility.py
├── evidence/
│   ├── invalid_input_case.log
│   ├── missing_input_case.log
│   ├── normal_case.log
│   ├── reproducibility_test.log
│   └── test_results.log
└── reports/
    ├── assumptions.md
    ├── limitations.md
    └── task4_report.md
```

---

## 11. Installation, Execution & Testing (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies and package in editable mode
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# 3. Execute the reproducible forecasting pipeline & validation suite
python -m task4.package_runner

# 4. Run the automated pytest suite
python -m pytest -v
```

*Note:* If running without editable install (`pip install -e .`), set `$env:PYTHONPATH = "src"` before invoking `python -m task4.package_runner`.

---

## 12. Assumptions & Limitations

Full technical details are documented in:
- [`reports/task4_report.md`](reports/task4_report.md) — Complete engineering report and verification evidence
- [`reports/assumptions.md`](reports/assumptions.md) — Modeling, data, split, and reproducibility decisions
- [`reports/limitations.md`](reports/limitations.md) — Scope, synthetic dataset, horizon, and covariate boundaries
