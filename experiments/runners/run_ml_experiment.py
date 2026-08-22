from __future__ import annotations

import pandas as pd

from experiments.metrics.forecasting_metrics import (
    forecasting_metrics,
)
from experiments.models.ml_forecaster import (
    MLForecaster,
)


def main() -> None:

    baseline_path = (
        "experiments/results/baseline_results.csv"
    )

    # The actual experimental demand data should be
    # loaded from the same dataset used by the baseline.
    #
    # Replace this path with the canonical experiment
    # dataset once established.
    data_path = (
        "experiments/data/experiment_dataset.csv"
    )

    data = pd.read_csv(
        data_path
    )

    demand = data["demand"]

    split_index = int(
        len(demand) * 0.8
    )

    train = demand.iloc[
        :split_index
    ]

    test = demand.iloc[
        split_index:
    ]

    model = MLForecaster()

    model.fit(
        train
    )

    predictions = model.predict(
        demand.iloc[
            :split_index + len(test)
        ]
    )

    predictions = predictions[
        -len(test):
    ]

    metrics = forecasting_metrics(
        test.to_numpy(),
        predictions,
    )

    result = pd.DataFrame(
        [
            {
                "model": "RANDOM_FOREST",
                **metrics,
            }
        ]
    )

    output_path = (
        "experiments/results/ml_results.csv"
    )

    result.to_csv(
        output_path,
        index=False,
    )

    print(result)

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()