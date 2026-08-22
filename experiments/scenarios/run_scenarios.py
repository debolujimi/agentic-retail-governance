from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.scenarios.scenario_definitions import (
    SCENARIOS,
)


def main() -> None:

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    results = []

    for scenario_name, parameters in (
        SCENARIOS.items()
    ):

        for sku in dataframe["sku"].unique():

            sku_data = dataframe[
                dataframe["sku"] == sku
            ]

            base_demand = float(
                sku_data["demand"]
                .tail(7)
                .mean()
            )

            demand = (
                base_demand
                * parameters[
                    "demand_multiplier"
                ]
            )

            stock = (
                base_demand
                * 2
                * parameters[
                    "stock_multiplier"
                ]
            )

            reorder_point = (
                demand + 10.0
            )

            order_required = (
                stock < reorder_point
            )

            quantity = (
                max(
                    reorder_point - stock,
                    0.0,
                )
                if order_required
                else 0.0
            )

            results.append(
                {
                    "scenario": scenario_name,
                    "sku": sku,
                    "demand": demand,
                    "stock": stock,
                    "reorder_point":
                        reorder_point,
                    "order_required":
                        order_required,
                    "order_quantity":
                        quantity,
                }
            )

    output_path = Path(
        "experiments/results/"
        "scenario_results.csv"
    )

    pd.DataFrame(
        results
    ).to_csv(
        output_path,
        index=False,
    )

    print(
        pd.DataFrame(results)
        .groupby("scenario")
        [
            [
                "demand",
                "stock",
                "order_quantity",
            ]
        ]
        .mean()
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()