# Weather Heroes — Urban Temperature Analysis & Forecasting

An interactive Python/Streamlit application for urban temperature analysis, data-quality auditing, time-series diagnostics, and out-of-sample forecasting. It extends an original collaborative university project with a reproducible synthetic-data and statistical modeling workflow.

![Application overview with simulated stations](screenshots/main_page.png)

*Dashboard overview using simulated observations. Station coordinates are illustrative.*

## Research question

How much does accounting for daily seasonality improve short-term temperature forecasts compared with persistence and nonseasonal autoregressive models? The demo compares four forecast approaches and reports errors on held-out observations rather than in-sample fit.

## Key features

- Interactive temperature series, distribution plots, and spatial station map.
- Reproducible synthetic data and a corrupted variant with missing values, missing timestamps, duplicates, and injected spikes.
- Data quality report, validation, deduplication and anomaly flags.
- Regular 30-minute grid, short-gap interpolation and explicit missing-value tracking.
- ADF unit-root test, robust STL decomposition, ACF/PACF and ARMA residual diagnostics (Ljung–Box).
- Naive, Seasonal Naive, automatically AIC-selected ARMA, and seasonal ARIMA forecasts.
- Rolling-origin backtesting with training-only preprocessing, common test windows, MAE/RMSE, CSV exports and prediction intervals for statistical forecasts.

## Quick start

Python 3.11 or 3.12 recommended.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The clean synthetic dataset loads by default. Switch to **Synthetic quality demo** to inspect defective observations, or upload a semicolon-delimited file. Run **Model Evaluation** from the navigation, select a station, then click **Run backtesting**. The first run may take a few seconds.

## Data

Both included CSVs contain **fictional** stations and simulated temperatures; neither contains original university measurements. The clean dataset comprises 51,840 half-hourly measurements from 12 simulated stations, June 1–August 29, 2025 (90 days). Station locations are illustrative; LCZ labels and urban/rural offsets are generated, not measured.

The corrupted dataset has 51,744 rows, with 259 blank temperature values, 120 removed timestamps, 24 duplicate rows and 36 injected spikes. The quality heuristic flags 35 of those spikes in this particular dataset; it deliberately does not automatically remove plausible weather events.

Generate both datasets from fixed seeds:

```bash
python scripts/generate_synthetic_weather.py
```

Expected schema: `p_id;time;station;ta;lon;lat;lcz;humidity` (temperature °C, humidity %, timestamp format DD.MM.YYYY HH:MM). The observation key is station + timestamp. Duplicate handling keeps the first occurrence; physical range checks are fixed rules.

### Data quality audit

![Data quality report](screenshots/data_quality.png)

The audit counts malformed records, duplicate station/time keys, missing intervals and suspected spikes, then reports issues by station. The 51,461 retained records in the quality demo are observed records after fixed validation and deduplication, not an interpolated time series.

## Time-series diagnostics

Robust STL decomposes the series into a trend, recurring daily cycle and residuals. The ADF test checks the unit-root null for original and differenced series. ACF/PACF supports analysis of temporal dependence; lag 48 corresponds to a full day.

![ADF test results for original and differenced temperature series](screenshots/ADF-test.png)

![STL seasonal decomposition](screenshots/STL.png)

<details>
<summary>ACF and PACF</summary>

![ACF and PACF](screenshots/ACF_PACF.png)

</details>

## Models and evaluation protocol

| Model | Specification |
|---|---|
| Naive | Persist last observed value |
| Seasonal Naive | Repeat the previous 48 half-hourly observations |
| ARMA | Select among (0,0), (1,0), (2,0), (1,1) by AIC on training data only |
| SARIMA | Fixed (1,0,0)(0,1,0)[48], i.e. nonseasonal AR with daily seasonal differencing |

The default rolling-origin experiment uses the final three nonoverlapping 24-hour test windows, maximum 14 days of training history per origin. Models are re-fitted each window. Training gaps of at most four consecutive intervals are interpolated using only the training window. Remaining gaps break continuity; the model uses the latest complete training segment. The origin must be observed. Actual test targets are never interpolated; missing observations are excluded from all metrics. If any model fails a fold, that common fold is excluded for all models and disclosed. MAE and RMSE are measured in °C, pooled over observed targets.

### Example results (Synthetic Urban 01)

| Model | Clean MAE | Clean RMSE | Quality MAE | Quality RMSE |
|---|---:|---:|---:|---:|
| Naive | 3.404 | 4.143 | 3.440 | 4.171 |
| Seasonal Naive | 1.606 | 1.974 | 1.593 | 1.965 |
| ARMA | 2.273 | 2.815 | 2.297 | 2.833 |
| SARIMA | 0.991 | 1.270 | 0.992 | 1.274 |

All three folds succeeded. Clean: 144 scored timestamps/model; quality: 142. In this example SARIMA has approximately 38% lower MAE than Seasonal Naive on clean data. The seasonal structure is built into the generator, so this is a demonstration of the methodology rather than evidence of real-world forecasting accuracy.

![Measured benchmark results on Synthetic Urban 01](figures/model_evaluation.png)

### Interactive evaluation

![Model evaluation page](screenshots/model_evaluation.png)

*The interface shows the interactive model comparison. The reproducible benchmark values and setup are provided in the table above and the committed result files.*

<details>
<summary>Forecast versus observed values in the three held-out windows</summary>

![Held-out forecast windows](screenshots/model_evaluation_2.png)

</details>

### Future forecasting

![SARIMA forecast and prediction interval](screenshots/forecast_sarima.png)

*Example SARIMA forecast; the shaded area is a model-based 95% prediction interval.*

Predictions, fold logs and metric tables are included in `results/clean/` and `results/quality/`. Reproduce the experiment:

```bash
python scripts/evaluate.py --output results/run/clean
python scripts/evaluate.py --dataset synthetic_weather_quality --output results/run/quality
python scripts/plot_results.py
```

## Project structure

```text
app.py                 # dashboard and dataset loading
preprocessing.py       # validation and quality report
time_series.py         # regularization, stationarity and STL
forecasting.py         # model fitting, backtesting and scoring
pages/                 # interactive Streamlit pages
data/                  # synthetic demo datasets
results/               # example backtest outputs
scripts/               # data generator, evaluation CLI, result plots
tests/                 # automated tests
figures/               # measured result visualization
assets/                # original dashboard styles
screenshots/           # actual Streamlit interface captures
```

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests cover malformed data, duplicate keys, missing timestamps, gap policies, statistical diagnostics, forecast timestamp alignment, statistical model predictions, exclusion of missing test targets, and a check that changing future values does not affect an earlier fold's predictions. A GitHub Actions workflow runs tests on Python 3.11 and 3.12.

## Limitations and future work

- Synthetic data cannot establish real-world model performance or validate urban heat-island claims.
- The example is a single station and a short period; broader multi-station, multi-season evaluation and a final independent holdout are needed.
- The restricted ARMA search and fixed SARIMA configuration prioritize runtime and interpretability over optimal tuning.
- ADF tests a unit-root null, not all forms of nonstationarity. STL and ACF in the diagnostics page use retrospective interpolation for exploration, never test-target imputation.
- Intervals depend on model assumptions and do not account for exogenous weather forecasts. No meteorological calibration is claimed.
- The 30-minute grid assumes a stable sampling interval; real data may need timezone/DST handling. Long or off-grid gaps may make a window unusable.
- Map tiles require network connectivity. The point map represents station temperatures, not a continuous spatial heat field.

## Credits

Original university project: Svetlana Sobolevskaia and He Zhizhou (University of Bamberg). This portfolio extension adds the synthetic dataset, quality pipeline, statistical diagnostics, forecasting comparisons and reproducibility tooling with AI coding assistance. Original collaborators are credited; no original university dataset or Git history is distributed here.
