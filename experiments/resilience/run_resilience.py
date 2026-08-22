from __future__ import annotations

from pathlib import Path

import pandas as pd


class ResilientAgent:

    def __init__(
        self,
        fail: bool = False,
    ) -> None:

        self.fail = fail

    def execute(
        self,
        quantity: float,
    ) -> dict:

        if self.fail:
            raise RuntimeError(
                "Simulated agent failure."
            )

        return {
            "status": "SUCCESS",
            "quantity": quantity,
        }


def execute_with_recovery(
    quantity: float,
    fail: bool,
) -> dict:

    primary = ResilientAgent(
        fail=fail
    )

    try:

        result = primary.execute(
            quantity
        )

        return {
            **result,
            "recovered": False,
        }

    except RuntimeError:

        fallback = ResilientAgent(
            fail=False
        )

        result = fallback.execute(
            quantity
        )

        return {
            **result,
            "recovered": True,
        }


def main() -> None:

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    results: list[dict] = []

    for failure_condition in [
        False,
        True,
    ]:

        for sku in dataframe["sku"].unique():

            sku_data = dataframe[
                dataframe["sku"] == sku
            ]

            quantity = float(
                sku_data["demand"]
                .tail(7)
                .mean()
            )

            result = execute_with_recovery(
                quantity=quantity,
                fail=failure_condition,
            )

            results.append(
                {
                    "sku": sku,
                    "failure_condition":
                        failure_condition,
                    **result,
                }
            )

    output_path = Path(
        "experiments/results/"
        "resilience_results.csv"
    )

    pd.DataFrame(
        results
    ).to_csv(
        output_path,
        index=False,
    )

    print(
        pd.DataFrame(results)
        .groupby(
            "failure_condition"
        )["recovered"]
        .mean()
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()