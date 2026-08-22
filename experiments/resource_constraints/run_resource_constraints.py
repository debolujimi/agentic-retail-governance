from __future__ import annotations

import statistics
import time
from pathlib import Path

import pandas as pd


RESOURCE_MULTIPLIERS = {
    "LOW": 0.003,
    "MEDIUM": 0.0015,
    "HIGH": 0.0005,
}

RESOURCE_LEVELS = (
    "LOW",
    "MEDIUM",
    "HIGH",
)

DEFAULT_REPETITIONS = 30


def simulate_execution(
    workload: int,
    resource_level: str,
) -> dict:
    """
    Execute one controlled resource-constraint simulation.

    The resource level determines the simulated processing
    multiplier. The elapsed wall-clock time is measured using
    perf_counter().
    """

    if workload <= 0:
        raise ValueError(
            "workload must be greater than zero."
        )

    if resource_level not in RESOURCE_MULTIPLIERS:
        raise ValueError(
            f"Unknown resource level: {resource_level}"
        )

    start = time.perf_counter()

    time.sleep(
        workload
        * RESOURCE_MULTIPLIERS[resource_level]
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


def run_resource_constraint_experiment(
    workload: int,
    repetitions: int = DEFAULT_REPETITIONS,
) -> pd.DataFrame:
    """
    Run the replicated resource-constraint experiment.

    Returns one observation per experimental repetition.
    """

    if workload <= 0:
        raise ValueError(
            "workload must be greater than zero."
        )

    if repetitions <= 0:
        raise ValueError(
            "repetitions must be greater than zero."
        )

    results: list[dict] = []

    for resource_level in RESOURCE_LEVELS:

        for run_id in range(
            1,
            repetitions + 1,
        ):

            result = simulate_execution(
                workload=workload,
                resource_level=resource_level,
            )

            result["run_id"] = run_id

            results.append(result)

    return pd.DataFrame(results)


def summarise_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce descriptive statistics for each resource level.
    """

    required_columns = {
        "resource_level",
        "workload",
        "latency_seconds",
    }

    missing = (
        required_columns
        - set(results.columns)
    )

    if missing:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing)}"
        )

    summary = (
        results
        .groupby("resource_level")[
            "latency_seconds"
        ]
        .agg(
            n="count",
            mean_latency="mean",
            median_latency="median",
            std_latency="std",
            min_latency="min",
            max_latency="max",
        )
        .reset_index()
    )

    return summary


def main() -> None:

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    raw_output_path = Path(
        "experiments/results/"
        "resource_constraint_raw_results.csv"
    )

    summary_output_path = Path(
        "experiments/results/"
        "resource_constraint_results.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    workload = len(dataframe)

    results = run_resource_constraint_experiment(
        workload=workload,
        repetitions=DEFAULT_REPETITIONS,
    )

    summary = summarise_results(
        results
    )

    raw_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        raw_output_path,
        index=False,
    )

    summary.to_csv(
        summary_output_path,
        index=False,
    )

    print(
        "\nRAW EXPERIMENTAL RESULTS"
    )
    print(results)

    print(
        "\nRESOURCE CONSTRAINT SUMMARY"
    )
    print(summary)

    print(
        f"\nRaw results saved to: "
        f"{raw_output_path}"
    )

    print(
        f"Summary results saved to: "
        f"{summary_output_path}"
    )


if __name__ == "__main__":
    main()