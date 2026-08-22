from __future__ import annotations

from pathlib import Path

import pandas as pd


def evaluate_governance(
    quantity: float,
    threshold: float,
) -> dict:

    approval_required = (
        quantity >= threshold
    )

    if approval_required:

        status = "HUMAN_APPROVAL_REQUIRED"

    else:

        status = "AUTO_APPROVED"

    return {
        "quantity": quantity,
        "threshold": threshold,
        "approval_required": approval_required,
        "status": status,
    }


def main() -> None:

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    results: list[dict] = []

    thresholds = [
        20.0,
        50.0,
        100.0,
    ]

    for threshold in thresholds:

        for sku in dataframe["sku"].unique():

            sku_data = dataframe[
                dataframe["sku"] == sku
            ]

            quantity = float(
                sku_data["demand"]
                .tail(7)
                .mean()
            )

            result = evaluate_governance(
                quantity=quantity,
                threshold=threshold,
            )

            results.append(
                {
                    "sku": sku,
                    **result,
                }
            )

    output_path = Path(
        "experiments/results/"
        "governance_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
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
            ["threshold", "status"]
        )
        .size()
        .reset_index(
            name="count"
        )
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()