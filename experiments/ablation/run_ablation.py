from __future__ import annotations

from pathlib import Path

import pandas as pd


def run_configuration(
    demand: list[float],
    current_stock: float,
    coordination: bool,
    governance: bool,
    resilience: bool,
) -> dict:

    forecast = (
        sum(demand) / len(demand)
    )

    reorder_point = (
        forecast + 10.0
    )

    order_required = (
        current_stock < reorder_point
    )

    quantity = (
        max(
            reorder_point
            - current_stock,
            0.0,
        )
        if order_required
        else 0.0
    )

    if governance and quantity > 50:
        approval = "REQUIRED"
    else:
        approval = "NOT_REQUIRED"

    if coordination:
        execution = "COORDINATED"
    else:
        execution = "DIRECT"

    if resilience:
        recovery = "ENABLED"
    else:
        recovery = "DISABLED"

    return {
        "forecast": forecast,
        "order_required": order_required,
        "quantity": quantity,
        "approval": approval,
        "execution": execution,
        "recovery": recovery,
    }


def main() -> None:

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    configurations = [
        {
            "name": "FULL_SYSTEM",
            "coordination": True,
            "governance": True,
            "resilience": True,
        },
        {
            "name": "NO_COORDINATION",
            "coordination": False,
            "governance": True,
            "resilience": True,
        },
        {
            "name": "NO_GOVERNANCE",
            "coordination": True,
            "governance": False,
            "resilience": True,
        },
        {
            "name": "NO_RESILIENCE",
            "coordination": True,
            "governance": True,
            "resilience": False,
        },
        {
            "name": "SINGLE_AGENT",
            "coordination": False,
            "governance": False,
            "resilience": False,
        },
    ]

    results = []

    for configuration in configurations:

        for sku in dataframe["sku"].unique():

            sku_data = dataframe[
                dataframe["sku"] == sku
            ]

            demand = (
                sku_data["demand"]
                .tail(7)
                .tolist()
            )

            current_stock = (
                demand[-1] * 2
            )

            result = run_configuration(
                demand=demand,
                current_stock=current_stock,
                coordination=configuration[
                    "coordination"
                ],
                governance=configuration[
                    "governance"
                ],
                resilience=configuration[
                    "resilience"
                ],
            )

            results.append(
                {
                    "configuration":
                        configuration["name"],
                    "sku": sku,
                    **result,
                }
            )

    output_path = Path(
        "experiments/results/"
        "ablation_results.csv"
    )

    pd.DataFrame(
        results
    ).to_csv(
        output_path,
        index=False,
    )

    print(
        pd.DataFrame(results)
        .groupby("configuration")
        [
            ["quantity"]
        ]
        .mean()
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()