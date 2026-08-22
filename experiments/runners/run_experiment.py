from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.baselines.forecasting import (
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.metrics.evaluation import (
    evaluate_forecast,
)


def run_baseline_experiment(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:

    results: list[dict] = []

    for sku in dataframe["sku"].unique():

        sku_data = (
            dataframe[
                dataframe["sku"] == sku
            ]
            .sort_values("date")
        )

        demand = sku_data[
            "demand"
        ].tolist()

        split_index = int(
            len(demand)
            * config.train_ratio
        )

        train = demand[
            :split_index
        ]

        test = demand[
            split_index:
        ]

        horizon = min(
            config.forecast_horizon,
            len(test),
        )

        actual = test[
            :horizon
        ]

        models = {
            "NAIVE": naive_forecast,
            "MOVING_AVERAGE": (
                moving_average_forecast
            ),
            "SEASONAL_NAIVE": (
                seasonal_naive_forecast
            ),
        }

        for model_name, model in models.items():

            if model_name == "MOVING_AVERAGE":

                predicted = model(
                    train,
                    horizon,
                    window=7,
                )

            elif model_name == "SEASONAL_NAIVE":

                predicted = model(
                    train,
                    horizon,
                    season_length=7,
                )

            else:

                predicted = model(
                    train,
                    horizon,
                )

            metrics = evaluate_forecast(
                actual,
                predicted,
            )

            results.append(
                {
                    "sku": sku,
                    "model": model_name,
                    "mae": metrics.mae,
                    "rmse": metrics.rmse,
                    "mape": metrics.mape,
                }
            )

    return pd.DataFrame(
        results
    )


def main() -> None:

    config = ExperimentConfig()

    config.validate()

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    result_path = Path(
        "experiments/results/baseline_results.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    results = run_baseline_experiment(
        dataframe,
        config,
    )

    result_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        result_path,
        index=False,
    )

    print(
        results.groupby("model")[
            ["mae", "rmse", "mape"]
        ].mean()
    )

    print(
        f"\nResults saved to: {result_path}"
    )


if __name__ == "__main__":
    main()