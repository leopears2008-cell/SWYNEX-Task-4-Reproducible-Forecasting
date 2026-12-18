# Task 04 Assumptions & Engineering Decisions

**Organization:** Swynex Technologies — ML Engineer Internship  
**Task:** Task 04 — Package Reproducible Forecast (`Simulated Demand Forecasting`)

---

1. **Synthetic Practice Data:**  
   `data/raw/practice-data.csv` (160 rows, 4 columns) is treated strictly as synthetic internship practice data. An immutable copy is preserved under `data/raw/`, verified by SHA-256 (`493261720c19661447f1f1b9633a262fc0f0c373771622e0c071172c427c3082`), and never overwritten by preprocessing.

2. **SKU Independence & Text Preservation:**  
   `sku` identifiers (`SKU-01`, `SKU-02`, `SKU-03`) are preserved strictly as text (`string` dtype). Chronological sorting, 80:20 splitting, rolling windows, and future forecasting operate independently per SKU so one SKU's history never influences another SKU.

3. **Daily Observations & Chronological Integrity:**  
   Dates are strictly ISO `YYYY-MM-DD` daily timestamps. Records are sorted deterministically (`mergesort` on `sku`, `date`) before splitting. Training observations strictly precede holdout observations for every SKU (`max(train_date) < min(test_date)`).

4. **Moving-Average Window (`k = 3`) & Selected Model:**  
   Consistent with Task 03 evaluation, `moving_average_baseline` with trailing window `k = 3` is configured as the default `selected_model`, while `last_value_baseline` is retained in all comparison outputs for benchmark verification. Both are deterministic statistical rules reconstructed from configuration rather than serialized ML weight binaries.

5. **Forecast Horizon (`h = 1` day default):**  
   Future forecasting defaults to `forecast_horizon = 1` calendar day after each SKU's latest observed date (`2026-02-24` for `SKU-01`; `2026-02-23` for `SKU-02` and `SKU-03`). Future `actual_units` and error fields are kept as `NaN` and never fabricated. If a user configures `forecast_horizon > 1`, baselines roll forward recursively using prior predictions.

6. **Missing-Value & Anomaly Handling:**  
   Missing values, empty files, malformed dates, negative or fractional `units`, non-binary `promotion` flags, and duplicate `(sku, date)` keys are **never silently imputed, coerced, or dropped**. Validation fails fast with explicit typed exceptions.

7. **Promotion Treatment:**  
   `promotion` is validated as binary `{0, 1}` and preserved in historical holdout records for traceability, but neither baseline uses `promotion` as an explanatory feature. Future `promotion` values are left as `NaN` because future promotional schedules are not assumed available.

8. **Chronological Evaluation Separation:**  
   Evaluation metrics (`forecast_metrics.csv` and holdout columns in `forecast_by_sku.csv`) are computed exclusively over `historical_holdout` observations (`n = 33` paired rows) using `sklearn.metrics` cross-checked against independent NumPy formulas within `1e-12` tolerance. Future forecast rows are strictly excluded from metric aggregation.

9. **Deterministic Metadata for Reproducibility:**  
   Volatile wall-clock timestamps and random execution UUIDs are intentionally omitted from generated CSVs and JSON metadata (`forecast_run_metadata.json`, `input_manifest.json`) so two runs on identical input and configuration produce byte-identical outputs and matching SHA-256 digests.
