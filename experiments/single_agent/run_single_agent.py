from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
)

from experiments.single_agent.inventory_agent import (
    SingleInventoryAgent,
)


def run_single_agent_experiment(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:

    config = InventoryPolicyConfig()

    agent = SingleInventoryAgent(
        config=config,
    )

    results: list[dict] = []

    for sku in dataframe["sku"].unique():

        sku_data = (
            dataframe[
                dataframe["sku"] == sku
            ]
            .sort_values("date")
        )

        recent = sku_data.tail(7)

        daily_demand = float(
            recent["demand"].mean()
        )

        forecast = daily_demand

        current_stock = float(
            recent["demand"].iloc[-1] * 2
        )

        decision = agent.decide(
            sku=sku,
            current_stock=current_stock,
            forecast_demand=forecast,
            daily_demand=daily_demand,
        )

        results.append(
            {
                "sku": sku,
                "current_stock": decision.current_stock,
                "forecast_demand": decision.forecast_demand,
                "reorder_point": decision.reorder_point,
                "quantity": decision.quantity,
                "decision": decision.decision,
            }
        )

    return pd.DataFrame(results)


def main() -> None:

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    output_path = Path(
        "experiments/results/single_agent_results.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    results = run_single_agent_experiment(
        dataframe
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(results)

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()