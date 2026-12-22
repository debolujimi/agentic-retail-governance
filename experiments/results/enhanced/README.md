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
