# Enhanced Forecasting Evaluation

## Dataset

- Synthetic retail demand dataset
- 10 SKUs
- 365 daily observations per SKU
- 3,650 total dataset observations

## Evaluation Protocol

- Training: 255 observations per SKU
- Validation: 54 observations per SKU
- Testing: 56 observations per SKU
- Forecasting horizon: one step ahead
- Evaluation: rolling forecast origin
- Random seed: 42

All forecasting models receive the same available historical
observations before each prediction.

Random Forest complexity is selected from 100, 200 and 300
trees using validation MAE, followed by RMSE and model size
as tie-breaking criteria.

The selected model is refitted using training and validation
data. Model parameters remain fixed during test evaluation.

## Results

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Random Forest | 5.920660 | 7.334179 | 10.935026 |
| Seasonal naive | 6.242857 | 7.791703 | 12.052112 |
| Naive | 10.001786 | 11.997426 | 28.025530 |
| Moving average | 10.251276 | 12.128382 | 39.618093 |

Reported metrics are averaged across the ten SKU series.

Each model generates 560 test predictions, giving 2,240
predictions across the four models. No test observations
have zero demand.

The standalone Random Forest experiment reproduces the
Random Forest results from the comparison experiment.

## Validation

- Forecasting-specific tests: 24 passed
- Experimental tests: 237 passed
- Complete repository tests: 611 passed

## Reproduction

    python -m experiments.runners.run_forecasting_comparison
    python -m experiments.runners.run_ml_experiment

## Scope and Limitations

These results relate exclusively to synthetic demand data.
They do not establish forecasting superiority on real-world
retail data or statistical significance between models.

The current CSV files contain per-SKU aggregated metrics.
Individual forecast records will be introduced in the
subsequent enhanced evaluation.

The original v1.0.0 results remain preserved unchanged.

## Enhanced Dual-Dataset Forecasting Evaluation

Both synthetic and M5 datasets were evaluated using
the matched rolling one-step-ahead protocol.

Each dataset comprises ten time series, with 255 training,
54 validation and 56 test observations per series.

Each dataset produces 2,240 test forecasts, giving
4,480 forecast records across the two datasets.

### Comparative MASE Results

| Model | Synthetic | M5 |
|---|---:|---:|
| Random Forest | 0.979758 | 0.999622 |
| Seasonal naive | 1.040151 | 1.037924 |
| Naive | 2.192510 | 1.095180 |
| Moving average | 2.340751 | 0.943931 |

Random Forest achieves the lowest mean MASE in the
synthetic environment, while moving average achieves
the lowest mean MASE on the selected M5 series.

MASE uses a seven-day historical seasonal-naive scaling
denominator calculated from pre-test observations.

All ten series in each dataset have defined MASE values.

M5 contains 272 zero-sales observations among the 560
test observations per model. Positive-sales-only MAPE
therefore uses 288 observations per model.

The original corrected synthetic MAE, RMSE and MAPE
results were independently reproduced.

Individual forecasts and validation records are now
available within the enhanced evaluation pipeline.

M5 observation-level outputs remain local under
data/processed/m5/forecasting.

The comparative results are descriptive and should not
be interpreted as statistically significant differences
or generalisable superiority across retail environments.
