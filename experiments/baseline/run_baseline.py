from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.runners.run_experiment import (
    run_baseline_experiment,
)
from experiments.configs.experiment_config import (
    ExperimentConfig,
)


def main() -> None:

    config = ExperimentConfig()
    config.validate()

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    output_path = Path(
        "experiments/results/baseline_results.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    results = run_baseline_experiment(
        dataframe=dataframe,
        config=config,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print("\nBaseline experiment completed.")
    print()
    print(
        results.groupby("model")[
            ["mae", "rmse", "mape"]
        ].mean()
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()