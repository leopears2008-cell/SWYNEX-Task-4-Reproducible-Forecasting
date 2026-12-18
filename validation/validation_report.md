# Validation Report — Task 04: Package Reproducible Forecast

**Cases Passed:** 5 / 5  
**Template Schema:** `validation/validation-template.csv`  
**Results CSV:** `validation/validation-results.csv`

| test_id | test_case | expected | observed | pass_fail | evidence |
| :--- | :--- | :--- | :--- | :---: | :--- |
| T01 | Normal input | Dataset loads with verified SHA-256, schema passes, holdout & future forecasts save, and config is recorded. | Loaded 160 rows (hash_verified=True); saved 66 holdout + 6 future rows; MA(MAE=3.7374, RMSE=4.7666), LV(MAE=4.697, RMSE=5.6702). | **PASS** | `evidence/normal_case.log` |
| T02 | Missing or empty input | Clear validation/load errors for missing and empty inputs; zero fabricated forecasts. | Missing -> FileNotFoundError; 0-byte -> EmptyInputFileError; 0-row -> EmptyDatasetError; no outputs created. | **PASS** | `evidence/missing_input_case.log` |
| T03 | Constraint violation | Reject negative units, promotion outside {0,1}, invalid dates, duplicate (sku, date), and missing values without silent repair. | All 5 invalid scenarios rejected cleanly (InvalidDomainValueError x2, InvalidDateError, DuplicateKeyError, MissingValuesError). | **PASS** | `evidence/invalid_input_case.log` |
| T04 | Fixed-input reproducibility (Run 1 vs Run 2) | Two consecutive runs with identical input and config produce identical CSVs, JSONs, and SHA-256 digests. | status=PASSED; equality_result=True; df_checks_passed=5/5; differences=0. | **PASS** | `evidence/reproducibility_test.log` |
| T05 | Input hash mismatch and invalid forecast horizon | InputHashMismatchError on modified data and ConfigError on invalid horizon (<= 0). | Tampered CSV -> InputHashMismatchError; Horizon=0 -> InvalidConfigError. | **PASS** | `tests/test_data_loader.py, tests/test_reproducibility.py` |
