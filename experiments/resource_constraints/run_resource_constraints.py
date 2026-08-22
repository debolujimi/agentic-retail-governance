from __future__ import annotations

import time
from pathlib import Path

import pandas as pd


def simulate_execution(
    workload: int,
    resource_level: str,
) -> dict:

    multipliers = {
        "LOW": 0.003,
        "MEDIUM": 0.0015,
        "HIGH": 0.0005,
    }

    if resource_level not in multipliers:
        raise ValueError(
            f"Unknown resource level: "
            f"{resource_level}"
        )

    start = time.perf_counter()

    time.sleep(
        workload
        * multipliers[resource_level]
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    return {
        "resource_level": resource_level,
        "workload": workload,
        "latency_seconds": elapsed,
    }


def main() -> None:

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    workload = len(dataframe)

    results = []

    for resource_level in [
        "LOW",
        "MEDIUM",
        "HIGH",
    ]:

        result = simulate_execution(
            workload=workload,
            resource_level=resource_level,
        )

        results.append(result)

    output_path = Path(
        "experiments/results/"
        "resource_constraint_results.csv"
    )

    pd.DataFrame(
        results
    ).to_csv(
        output_path,
        index=False,
    )

    print(
        pd.DataFrame(results)
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()