from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.simulation.stochastic_simulation import (
    StochasticSimulationConfig,
    run_stochastic_simulation,
    summarise_stochastic_results,
)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

DATASET_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "data"
    / "retail_demand.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "results"
)

RAW_RESULTS_PATH = (
    RESULTS_DIR
    / "robustness_raw_results.csv"
)

SUMMARY_RESULTS_PATH = (
    RESULTS_DIR
    / "robustness_summary.csv"
)


def main() -> None:

    print("=" * 70)
    print(
        "PAPER 5 — STOCHASTIC ROBUSTNESS EXPERIMENT"
    )
    print("=" * 70)

    print(
        "\nLoading retail demand dataset..."
    )

    dataframe = pd.read_csv(
        DATASET_PATH
    )

    print(
        f"  Dataset observations: "
        f"{len(dataframe)}"
    )

    print(
        f"  SKUs: "
        f"{dataframe['sku'].nunique()}"
    )

    simulation_config = (
        StochasticSimulationConfig(
            replications=100,
            random_seed=42,
            demand_noise_std=0.10,
            stock_noise_std=0.10,
            normal_failure_probability=0.02,
            demand_spike_failure_probability=0.10,
            demand_drop_failure_probability=0.01,
            stock_shortage_failure_probability=0.20,
            severe_shortage_failure_probability=0.70,
        )
    )

    print(
        "\nSimulation design:"
    )

    print(
        f"  Replications per cell: "
        f"{simulation_config.replications}"
    )

    print(
        "  Configurations: 5"
    )

    print(
        "  Scenarios: 5"
    )

    print(
        f"  Expected observations: "
        f"{5 * 5 * dataframe['sku'].nunique() * simulation_config.replications}"
    )

    print(
        "\nRunning stochastic simulation..."
    )

    results = (
        run_stochastic_simulation(
            dataframe,
            simulation_config=(
                simulation_config
            ),
        )
    )

    print(
        f"  Observations generated: "
        f"{len(results)}"
    )

    expected_observations = (
        5
        * 5
        * dataframe[
            "sku"
        ].nunique()
        * simulation_config.replications
    )

    if (
        len(results)
        != expected_observations
    ):

        raise RuntimeError(
            "Unexpected simulation size. "
            f"Expected {expected_observations}, "
            f"received {len(results)}."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        RAW_RESULTS_PATH,
        index=False,
    )

    print(
        f"  ✓ Raw results saved: "
        f"{RAW_RESULTS_PATH}"
    )

    summary = (
        summarise_stochastic_results(
            results
        )
    )

    summary.to_csv(
        SUMMARY_RESULTS_PATH,
        index=False,
    )

    print(
        f"  ✓ Summary saved: "
        f"{SUMMARY_RESULTS_PATH}"
    )

    print(
        "\nROBUSTNESS SUMMARY"
    )

    display_columns = [
        "configuration",
        "scenario",
        "observations",
        "operational_completion_rate",
        "failure_rate",
        "failure_incidence_rate",
        "governance_violation_rate",
        "recovery_rate",
    ]

    print(
        summary[
            display_columns
        ]
        .to_string(
            index=False
        )
    )

    print(
        "\nOverall configuration performance:"
    )

    overall = (
        results
        .assign(
            operational_completion=(
                results[
                    "status"
                ]
                .astype(str)
                .str.upper()
                .isin(
                    [
                        "SUCCESS",
                        "RECOVERED",
                    ]
                )
            ),
            failed_operation=(
                results[
                    "status"
                ]
                .astype(str)
                .str.upper()
                .eq(
                    "FAILED"
                )
            ),
        )
        .groupby(
            "configuration"
        )
        .agg(
            observations=(
                "sku",
                "count",
            ),
            completion_rate=(
                "operational_completion",
                "mean",
            ),
            failure_rate=(
                "failed_operation",
                "mean",
            ),
            governance_violations=(
                "governance_violation",
                "mean",
            ),
        )
        .reset_index()
    )

    for column in [
        "completion_rate",
        "failure_rate",
        "governance_violations",
    ]:
        overall[column] = (
            overall[column]
            * 100.0
        )

    print(
        overall.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "STOCHASTIC ROBUSTNESS EXPERIMENT COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()