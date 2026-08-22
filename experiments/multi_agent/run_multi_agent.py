from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.multi_agent.retail_system import (
    RetailMultiAgentSystem,
)


def main() -> None:

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    output_path = Path(
        "experiments/results/multi_agent_results.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    system = RetailMultiAgentSystem()

    results: list[dict] = []

    for sku in dataframe["sku"].unique():

        sku_data = (
            dataframe[
                dataframe["sku"] == sku
            ]
            .sort_values("date")
        )

        demand = (
            sku_data["demand"]
            .tail(7)
            .tolist()
        )

        current_stock = float(
            demand[-1] * 2
        )

        result = system.execute(
            demand=demand,
            current_stock=current_stock,
        )

        results.append(
            {
                "sku": sku,
                **result,
            }
        )

    results_df = pd.DataFrame(
        results
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(results_df)

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()