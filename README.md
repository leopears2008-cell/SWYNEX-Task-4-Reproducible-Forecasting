<div align="center">

# 📦 SWYNEX Task 04 — Package Reproducible Forecast

### Configuration-driven · Hash-verified · Deterministically reproducible demand forecasting

<br>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Processing-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Cross--Check-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Metrics-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Tested-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

[![Tests](https://github.com/leopears2008-cell/SWYNEX-Task-4-Reproducible-Forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/leopears2008-cell/SWYNEX-Task-4-Reproducible-Forecasting/actions/workflows/tests.yml)
![Reproducibility](https://img.shields.io/badge/Reproducibility-RUN%201%20%3D%20RUN%202-success?style=flat-square)
![Validation](https://img.shields.io/badge/Validation%20Cases-5%2F5%20PASS-brightgreen?style=flat-square)
![Data](https://img.shields.io/badge/Data-Synthetic%20Practice-orange?style=flat-square)
![Config](https://img.shields.io/badge/Config-v1.0.0-blueviolet?style=flat-square)
![Internship](https://img.shields.io/badge/Swynex%20Technologies-ML%20Engineer%20Internship-black?style=flat-square)

<br>

**🏢 Organization:** Swynex Technologies — ML Engineer Internship  
**📌 Task:** Task 04 — Package Reproducible Forecast  
**🧪 Project:** Simulated Demand Forecasting  

[📂 Repository](https://github.com/leopears2008-cell/SWYNEX-Task-4-Reproducible-Forecasting) · [⬅️ Prior Task (Task 03)](https://github.com/leopears2008-cell/Task-3-Demand-Forecast-Error-Analysis) · [📄 Full Report](reports/task4_report.md) · [🧾 Validation Results](validation/validation-results.csv)

</div>

---

> [!IMPORTANT]
> **🧬 Synthetic Practice Data Disclaimer**
> All datasets (`data/raw/practice-data.csv`) used in this project are **synthetic internship practice data** created solely for simulated demand forecasting evaluation. Nothing in this repository represents real client demand, production inventory, or live deployment metrics.

---

## 📑 Table of Contents

1. [✨ At a Glance](#-at-a-glance)
2. [🎯 Objective](#-objective)
3. [❓ Problem Statement](#-problem-statement)
4. [🏗️ Project Architecture](#️-project-architecture)
5. [🗃️ Dataset Description](#️-dataset-description)
6. [📈 Forecasting Methodology](#-forecasting-methodology)
7. [⚙️ Configuration Management](#️-configuration-management)
8. [🔁 Reproducibility Process](#-reproducibility-process)
9. [🧪 Validation Cases](#-validation-cases)
10. [📊 Evaluation Metrics & Actual Outputs](#-evaluation-metrics--actual-outputs)
11. [🗂️ Project Structure](#️-project-structure)
12. [🚀 Installation, Execution & Testing](#-installation-execution--testing)
13. [📚 Assumptions & Limitations](#-assumptions--limitations)
14. [🧭 Task Lineage](#-task-lineage)

---

## ✨ At a Glance

| | |
| :--- | :--- |
| 🔒 **Immutable input** | Fixed dataset verified by SHA-256 before every run |
| ⚙️ **Config-driven** | Every model, split, validation, and output setting lives in one versioned JSON file |
| 🔁 **Deterministic** | `RUN 1` and `RUN 2` produce identical DataFrames and identical SHA-256 digests |
| 🧱 **Strict validation** | Rejects nulls, negative units, invalid promotions, bad dates, and duplicate keys |
| 🔮 **Honest forecasting** | Historical holdout (with actuals) is kept separate from future forecasts (actuals never invented) |
| 🧮 **Verified metrics** | `sklearn.metrics` cross-checked against independent NumPy within `1e-12` |
| 🧾 **Evidence trail** | Observable logs for normal, missing, invalid, and reproducibility cases |

### 🏆 Headline Result

| Selected Model | MAE | RMSE | sMAPE (%) | Holdout Rows |
| :--- | :---: | :---: | :---: | :---: |
| **Moving-Average Baseline (`k=3`)** | **3.7374** | **4.7666** | **11.3376** | 33 |

---

## 🎯 Objective

Package the verified chronological demand forecasting baselines from Tasks 01–03 into a **self-contained, configuration-driven, deterministically reproducible** Python package that:

1. Stores explicit model, split, validation, and output configuration in `config/task4_forecast_config.json`.
2. Enforces strict SHA-256 verification and immutability on the fixed original dataset (`data/raw/practice-data.csv`).
3. Reproduces identical forecasts, evaluation metrics, working data, and metadata across consecutive runs.
4. Clearly separates historical holdout predictions (with actuals and errors) from out-of-sample future forecasts (where actual demand is unknown and never invented).
5. Validates normal, missing/empty, constraint-violating, and config/hash-mismatch failure modes with observable log evidence.

---

## ❓ Problem Statement

Ad-hoc forecasting scripts often suffer from:

| ⚠️ Common Failure | ✅ How Task 04 Addresses It |
| :--- | :--- |
| Silent data mutations | Immutable input protected by SHA-256 verification; separate working copy |
| Unrecorded hyperparameters | All settings stored in a versioned JSON configuration |
| Hidden future leakage | Strictly prior observations only; chronological split with no shuffling |
| Changing timestamps inside outputs | Volatile timestamps and random UUIDs deliberately excluded |
| Irreproducible runs | Automated two-run verification harness (`RUN 1` vs `RUN 2`) |

Task 04 solves this by locking the entire data-to-forecast workflow behind a versioned JSON configuration, immutable input hashing, strict validation guards, deterministic sorting/evaluation, and an automated two-run verification harness.

---

## 🏗️ Project Architecture

### 🧭 End-to-End Flow

```mermaid
flowchart TD
    A[("📄 config/task4_forecast_config.json")] --> C
    B[("🗄️ data/raw/practice-data.csv")] --> C

    C["1️⃣ Load & Validate Config<br/><i>src/task4/config.py</i>"]
    C --> D["2️⃣ Verify Input SHA-256 & Load Raw CSV<br/><i>src/task4/data_loader.py</i>"]
    D --> E["3️⃣ Validate Schema, Domains & Keys + Sort<br/><i>src/task4/data_validator.py</i>"]
    E --> F[("💾 data/processed/working_dataset.csv")]
    E --> G["4️⃣ Chronological Holdout + Future Forecast<br/><i>src/task4/forecast_runner.py</i>"]
    G --> H["5️⃣ Verified Holdout Metrics<br/><i>src/task4/metrics.py</i>"]
    H --> I["6️⃣ Two-Run Reproducibility Verification<br/><i>src/task4/reproducibility.py</i>"]
    I --> J[("📦 outputs/ forecasts · metrics · metadata")]

    style A fill:#fff3e0,stroke:#f57c00
    style B fill:#fff3e0,stroke:#f57c00
    style F fill:#e8f5e9,stroke:#2e7d32
    style J fill:#e8f5e9,stroke:#2e7d32
    style I fill:#e3f2fd,stroke:#1565c0
```

### 🔍 Stage-by-Stage Responsibilities

<details>
<summary><b>1️⃣ Load & Validate Config</b> — <code>src/task4/config.py</code></summary>

<br>

- Checks `forecast_horizon >= 1` and `moving_average_window >= 1`.
- Checks `selected_model`, the chronological split settings, and the no-silent-imputation policy.
- Invalid configuration is rejected before any data is touched.

</details>

<details>
<summary><b>2️⃣ Verify Input SHA-256 & Load Raw CSV</b> — <code>src/task4/data_loader.py</code></summary>

<br>

- Verifies the input file against the expected SHA-256 digest from the configuration.
- Preserves `sku` as text (never coerced to numeric).
- Rejects tampered, missing, and 0-byte files.

</details>

<details>
<summary><b>3️⃣ Validate Schema, Domains & Keys + Sort</b> — <code>src/task4/data_validator.py</code></summary>

<br>

- Rejects nulls, negative units, `promotion` outside `{0, 1}`, bad ISO dates, and duplicate `(sku, date)` keys.
- Sorts ascending by `sku`, `date`.
- Writes a **separate** working copy to `data/processed/working_dataset.csv`; the raw file is never modified.

</details>

<details>
<summary><b>4️⃣ Chronological Holdout + Future Forecast</b> — <code>src/task4/forecast_runner.py</code></summary>

<br>

- Per-SKU 80:20 chronological split (max train date < min test date).
- Moving-Average (`k=3`) is the selected model; Last-Value is the comparison model.
- Outputs `historical_holdout` and `future_forecast` rows separately (`forecast_horizon = 1` day).

</details>

<details>
<summary><b>5️⃣ Verified Holdout Metrics</b> — <code>src/task4/metrics.py</code></summary>

<br>

- Computes MAE, RMSE, sMAPE, mean error, and max absolute error.
- `sklearn.metrics` results are cross-checked against an independent NumPy implementation within `1e-12`.

</details>

<details>
<summary><b>6️⃣ Two-Run Reproducibility Verification</b> — <code>src/task4/reproducibility.py</code></summary>

<br>

- Executes `RUN 1` and `RUN 2` independently.
- Asserts exact DataFrame equality and SHA-256 parity across artifacts.

</details>

---

## 🗃️ Dataset Description

| Property | Value |
| :--- | :--- |
| 📄 **Source file (immutable)** | `data/raw/practice-data.csv` (160 records, 3,866 bytes) |
| 🔐 **SHA-256** | `493261720c19661447f1f1b9633a262fc0f0c373771622e0c071172c427c3082` |
| 📘 **Data dictionary** | `data/raw/data-dictionary.csv` |
| 🛠️ **Working copy** | `data/processed/working_dataset.csv` (sorted ascending by `sku`, `date`; 1:1 record parity verified) |

### 🏷️ SKU Coverage

| SKU | Rows | Date Range |
| :--- | :---: | :--- |
| `SKU-01` | 54 | `2026-01-01` → `2026-02-23` |
| `SKU-02` | 53 | `2026-01-01` → `2026-02-22` |
| `SKU-03` | 53 | `2026-01-01` → `2026-02-22` |

### ✅ Data Quality Summary

| Check | Result |
| :--- | :---: |
| Internal calendar gaps (all SKUs) | `0` |
| Missing values | `0` |
| Duplicate `(sku, date)` keys | `0` |

### 📖 Schema & Type Contract

| Field | Example | Type Contract | Constraints |
| :--- | :--- | :--- | :--- |
| `date` | `2026-01-01` | ISO `YYYY-MM-DD` string | Valid calendar date; strictly monotonic after sort |
| `sku` | `SKU-01` | Text (`string` dtype) | Non-empty, no leading/trailing spaces; never coerced to numeric |
| `units` | `21` | Non-negative `int64` | Finite whole integer `>= 0` |
| `promotion` | `0` | Binary `int64` | Strictly in `{0, 1}` |

---

## 📈 Forecasting Methodology

Both models are **deterministic statistical baselines** carried forward from Tasks 02 and 03. They are **not** serialized trained ML weights; they are reconstructed deterministically from `config/task4_forecast_config.json` and chronological history.

### 🥇 Moving-Average Baseline (Selected Default, `window = 3`)

$$\hat{y}_{s,t} = \frac{1}{3} \sum_{i=1}^{3} y_{s,t-i}$$

Implemented per SKU using:

```python
.rolling(window=3, min_periods=3).mean().shift(1)
```

Only strictly prior observations (`t-3`, `t-2`, `t-1`) are used.

### 🥈 Last-Value Baseline (Comparison Model)

$$\hat{y}_{s,t} = y_{s,t-1}$$

Implemented per SKU using `.shift(1)`.

### ✂️ Chronological Split

```mermaid
flowchart LR
    subgraph TRAIN["🟦 Training window (earliest 80%)"]
        T1["SKU-01: 43 rows"]
        T2["SKU-02: 42 rows"]
        T3["SKU-03: 42 rows"]
    end
    subgraph TEST["🟧 Holdout window (latest 20%)"]
        H1["11 rows per SKU<br/>33 paired rows total"]
    end
    subgraph FUT["🟩 Future forecast"]
        F1["horizon = 1 day<br/>actuals unknown"]
    end
    TRAIN -->|"max train date &lt; min test date"| TEST
    TEST -->|"after final observed date"| FUT
```

- **Training:** per-SKU `floor(0.8 * n)` rows (`SKU-01`: 43, `SKU-02`: 42, `SKU-03`: 42).
- **Holdout:** `n - floor(0.8 * n)` rows (`11` rows per SKU = `33` paired holdout rows total).
- **Shuffling:** disabled (`shuffle = false`).

### 🔮 Future Forecasting (`forecast_horizon = 1` day)

Generates next-day predictions after each SKU's final observed date:

| SKU | Final Observed Date | Forecast Date |
| :--- | :---: | :---: |
| `SKU-01` | `2026-02-23` | `2026-02-24` |
| `SKU-02` | `2026-02-22` | `2026-02-23` |
| `SKU-03` | `2026-02-22` | `2026-02-23` |

> [!NOTE]
> For future rows, `actual_units`, `forecast_error`, `absolute_error`, `squared_error`, and `promotion` remain `NaN`. Actual demand is **never invented**. Neither baseline uses `promotion` as a predictor.

---

## ⚙️ Configuration Management

All runtime settings live in [`config/task4_forecast_config.json`](config/task4_forecast_config.json).

| Property | Value |
| :--- | :--- |
| 🏷️ **Version** | `1.0.0` |
| 🔐 **Canonical SHA-256** | `5da4ab005a2ea9a2466471ef1b694026c640ce29a5aad82c37b54c67b53eab22` |

### 🧩 Configuration Sections

| Section | What It Controls |
| :--- | :--- |
| 📂 **Dataset & paths** | Dataset path, expected SHA-256 digest, working path, column contracts (`date`, `sku`, `units`, `promotion`) |
| 🤖 **Model selection** | `selected_model = "moving_average_baseline"` (with `"last_value_baseline"` preserved for paired comparison) |
| 🔢 **Model parameters** | `moving_average_window = 3`; `forecast_horizon = 1` |
| ✂️ **Chronological split** | `train_ratio = 0.8`, `shuffle = false` |
| 🚫 **Missing-value policy** | `strategy = "reject_missing"`, `silent_imputation = false`, `silent_drop = false` |
| 🛡️ **Validation rules** | Strict schema, ISO dates, integer non-negative units, binary promotion, unique `(sku, date)` keys, `verify_input_sha256 = true` |

---

## 🔁 Reproducibility Process

`run_reproducible_package()` executes two isolated runs (`RUN 1` and `RUN 2`) in fresh temporary directories using the identical fixed input and configuration, then calls `compare_run_outputs()`.

```mermaid
sequenceDiagram
    autonumber
    participant P as run_reproducible_package()
    participant R1 as RUN 1 (fresh temp dir)
    participant R2 as RUN 2 (fresh temp dir)
    participant C as compare_run_outputs()
    participant O as reproducibility_report.json

    P->>R1: Fixed input + identical config
    R1-->>P: Forecasts, metrics, working data, metadata
    P->>R2: Fixed input + identical config
    R2-->>P: Forecasts, metrics, working data, metadata
    P->>C: Outputs of both runs
    C->>C: assert_frame_equal(check_exact=True) on 5 CSVs
    C->>C: Compare SHA-256 of every CSV and JSON artifact
    C-->>O: execution_status PASSED, equality_result true
```

### ✅ What Gets Verified

1. **Exact DataFrame equality** (`pandas.testing.assert_frame_equal(..., check_exact=True)`) on:
   - `forecast_predictions.csv`
   - `forecast_comparison.csv`
   - `forecast_metrics.csv`
   - `forecast_by_sku.csv`
   - `working_dataset.csv`
2. **SHA-256 digest comparison** of every CSV and JSON artifact (including `forecast_run_metadata.json` and `input_manifest.json`) across `RUN 1` and `RUN 2`.
3. **No volatile content:** wall-clock timestamps and random execution UUIDs are deliberately excluded from generated outputs, so both runs remain byte-for-byte identical.
4. **Persisted report:** `outputs/metadata/reproducibility_report.json`

```json
{
  "execution_status": "PASSED",
  "equality_result": true,
  "differences_found": []
}
```

---

## 🧪 Validation Cases

Executed against the schema in `validation/validation-template.csv` and recorded in [`validation/validation-results.csv`](validation/validation-results.csv).

| Test ID | Test Case | Status | Evidence |
| :--- | :--- | :---: | :--- |
| `T01` | Normal input (`practice-data.csv`, 160 rows) | ✅ **PASS** | `evidence/normal_case.log` |
| `T02` | Missing or empty input (missing file, 0-byte CSV, 0-row CSV) | ✅ **PASS** | `evidence/missing_input_case.log` |
| `T03` | Constraint violations (negative units, promo=2, invalid date `2026-02-30`, duplicate key, NaN units) | ✅ **PASS** | `evidence/invalid_input_case.log` |
| `T04` | Fixed-input reproducibility (`RUN 1` vs `RUN 2` strict equality & SHA-256 parity) | ✅ **PASS** | `evidence/reproducibility_test.log` |
| `T05` | Input SHA-256 mismatch & invalid `forecast_horizon` (`0`) rejection | ✅ **PASS** | `tests/test_data_loader.py`, `tests/test_reproducibility.py` |

<details>
<summary><b>🔎 Failure modes covered (expand)</b></summary>

<br>

| Failure Mode | Covered By |
| :--- | :---: |
| Missing file | `T02` |
| 0-byte CSV | `T02` |
| 0-row CSV | `T02` |
| Negative units | `T03` |
| `promotion = 2` | `T03` |
| Invalid calendar date (`2026-02-30`) | `T03` |
| Duplicate `(sku, date)` key | `T03` |
| NaN units | `T03` |
| Input SHA-256 mismatch | `T05` |
| `forecast_horizon = 0` | `T05` |

</details>

---

## 📊 Evaluation Metrics & Actual Outputs

### 🏁 Historical Holdout Evaluation

`n = 33` paired rows, `2026-02-12` to `2026-02-23`

| Model | Selected | MAE | RMSE | sMAPE (%) | Mean Error | Max Abs Error | Observations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Moving-Average Baseline (`k=3`)** | ✅ **Yes** | **3.7374** | **4.7666** | **11.3376** | 0.7677 | 14.0 | 33 |
| Last-Value Baseline | ❌ No | 4.6970 | 5.6702 | 14.2944 | 0.3333 | 14.0 | 33 |

### 🧮 Per-SKU Holdout Metrics & Next-Day (`horizon = 1`) Future Forecasts

| SKU | Model | MAE | RMSE | Holdout n | Latest Observed Date | Next Forecast Date | Predicted Units |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | Moving-Average Baseline | 3.8182 | 5.3992 | 11 | `2026-02-23` | `2026-02-24` | `35.0` |
| `SKU-01` | Last-Value Baseline | 4.8182 | 6.3030 | 11 | `2026-02-23` | `2026-02-24` | `30.0` |
| `SKU-02` | Moving-Average Baseline | 3.7273 | 4.6374 | 11 | `2026-02-22` | `2026-02-23` | `36.666667` |
| `SKU-02` | Last-Value Baseline | 4.8182 | 5.2829 | 11 | `2026-02-22` | `2026-02-23` | `38.0` |
| `SKU-03` | Moving-Average Baseline | 3.6667 | 4.1839 | 11 | `2026-02-22` | `2026-02-23` | `33.333333` |
| `SKU-03` | Last-Value Baseline | 4.4545 | 5.3683 | 11 | `2026-02-22` | `2026-02-23` | `37.0` |

### 📌 Key Takeaways

- The **Moving-Average Baseline (`k=3`)** has lower MAE, RMSE, and sMAPE than Last-Value in the overall holdout comparison, which is why it is the selected default.
- In every per-SKU holdout comparison, Moving-Average has lower MAE and RMSE than Last-Value.
- Both models share the same maximum absolute error of `14.0` on the holdout.

### 📦 Generated Output Artifacts

| Artifact | Contents |
| :--- | :--- |
| `outputs/forecasts/forecast_predictions.csv` | 72 rows: 66 `historical_holdout` + 6 `future_forecast` |
| `outputs/forecasts/forecast_comparison.csv` | 36 paired rows: 33 `historical_holdout` + 3 `future_forecast` |
| `outputs/forecasts/forecast_by_sku.csv` | 6 rows: per-SKU holdout metrics + next-day forecast |
| `outputs/metrics/forecast_metrics.csv` | 2 rows: overall baseline comparison |
| `outputs/metadata/forecast_run_metadata.json` | Run metadata (no volatile timestamps) |
| `outputs/metadata/reproducibility_report.json` | `RUN 1` vs `RUN 2` verification result |
| `outputs/metadata/input_manifest.json` | Input file manifest |

---

## 🗂️ Project Structure

<details>
<summary><b>📁 Click to expand the full repository tree</b></summary>

<br>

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

</details>

### 🧱 Folder Guide

| Folder | Purpose |
| :--- | :--- |
| ⚙️ `config/` | Versioned JSON configuration |
| 🗄️ `data/` | Immutable raw input and generated working copy |
| 🧠 `src/task4/` | Package source: config, loading, validation, forecasting, metrics, runner, reproducibility |
| 📦 `outputs/` | Forecasts, metrics, and metadata artifacts |
| 🧪 `validation/` | Validation template, results, and report |
| ✅ `tests/` | Automated pytest suite |
| 🧾 `evidence/` | Observable logs backing each validation case |
| 📚 `reports/` | Engineering report, assumptions, and limitations |

---

## 🚀 Installation, Execution & Testing

> 🪟 Commands below are for **Windows PowerShell**.

### 1️⃣ Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2️⃣ Install dependencies and the package in editable mode

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### 3️⃣ Execute the reproducible forecasting pipeline & validation suite

```powershell
python -m task4.package_runner
```

### 4️⃣ Run the automated pytest suite

```powershell
python -m pytest -v
```

> [!TIP]
> If running without the editable install (`pip install -e .`), set `$env:PYTHONPATH = "src"` before invoking `python -m task4.package_runner`.

---

## 📚 Assumptions & Limitations

Full technical details are documented in:

| Document | Description |
| :--- | :--- |
| 📘 [`reports/task4_report.md`](reports/task4_report.md) | Complete engineering report and verification evidence |
| 📝 [`reports/assumptions.md`](reports/assumptions.md) | Modeling, data, split, and reproducibility decisions |
| ⚠️ [`reports/limitations.md`](reports/limitations.md) | Scope, synthetic dataset, horizon, and covariate boundaries |

---

## 🧭 Task Lineage

```mermaid
flowchart LR
    T1["Task 01<br/>Baselines"] --> T2["Task 02<br/>Chronological baselines"]
    T2 --> T3["Task 03<br/>Error analysis"]
    T3 --> T4["📦 Task 04<br/>Reproducible package"]
    style T4 fill:#fff3e0,stroke:#f57c00,stroke-width:2px
```

Task 04 packages the verified chronological baselines from Tasks 01–03. See the prior work in [Task-3-Demand-Forecast-Error-Analysis](https://github.com/leopears2008-cell/Task-3-Demand-Forecast-Error-Analysis).

---

<div align="center">

**Built for the Swynex Technologies ML Engineer Internship**  
*Synthetic practice data only. No real client, inventory, or production metrics.*

⭐ Deterministic · 🔒 Verified · 🔁 Reproducible

</div>
