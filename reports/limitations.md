# Task 04 Known Limitations

**Organization:** Swynex Technologies — ML Engineer Internship  
**Task:** Task 04 — Package Reproducible Forecast (`Simulated Demand Forecasting`)

---

1. **Small Synthetic Dataset:**  
   `data/raw/practice-data.csv` contains 160 total records across 53–54 daily observations per SKU, yielding 33 paired holdout observations (11 per SKU). Small sample sizes increase evaluation metric variance compared to multi-year retail datasets.

2. **Only Three SKUs:**  
   The dataset covers only `SKU-01`, `SKU-02`, and `SKU-03`, which does not capture heterogeneous long-tail, intermittent-demand, or cold-start SKU behaviors found in large product catalogs.

3. **Limited Historical Window:**  
   With fewer than eight weeks of daily history (`2026-01-01` to `2026-02-23`), annual seasonality, holiday effects, and long-term structural shifts cannot be modeled or validated.

4. **No External Predictors Used:**  
   Both Moving-Average and Last-Value baselines are univariate and ignore `promotion` as well as external covariates (price changes, weather, holidays, stockouts, or marketing spend).

5. **One-Step Baseline & Multi-Step Degradation:**  
   The default configuration forecasts `1` day ahead (`forecast_horizon = 1`). When configured for multi-day horizons (`h > 1`), recursive roll-forward of a Moving-Average or Last-Value baseline flattens predictions and cannot capture future promotional spikes.

6. **Forecast Uncertainty Not Quantified:**  
   Outputs provide deterministic point forecasts (`predicted_units`) without prediction intervals or probabilistic quantiles.

7. **No Real-World Production Deployment:**  
   This package is designed and validated exclusively on synthetic internship practice data. It is not connected to live ERP/POS databases, automated scheduling, or production monitoring systems, and no real-world business impact is claimed.
