from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.statistics.robustness_analysis import (
    build_confidence_interval_table,
    run_overall_robustness_analysis,
    run_scenario_robustness_analysis,
    save_results,
    validate_robustness_structure,
)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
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

OVERALL_EFFECTS_PATH = (
    RESULTS_DIR
    / "robustness_paired_effects.csv"
)

SCENARIO_EFFECTS_PATH = (
    RESULTS_DIR
    / "robustness_scenario_effects.csv"
)

CONFIDENCE_INTERVALS_PATH = (
    RESULTS_DIR
    / "robustness_confidence_intervals.csv"
)


def main() -> None:

    print("=" * 70)

    print(
        "PAPER 5 — ROBUSTNESS STATISTICAL ANALYSIS"
    )

    print("=" * 70)

    if not RAW_RESULTS_PATH.exists():

        raise FileNotFoundError(
            "Robustness results not found: "
            f"{RAW_RESULTS_PATH}"
        )

    print(
        "\nLoading stochastic robustness results..."
    )

    dataframe = pd.read_csv(
        RAW_RESULTS_PATH
    )

    print(
        f"  Observations loaded: "
        f"{len(dataframe)}"
    )

    print(
        f"  SKUs: "
        f"{dataframe['sku'].nunique()}"
    )

    print(
        f"  Replications: "
        f"{dataframe['replication'].nunique()}"
    )

    print(
        "\nValidating matched experimental structure..."
    )

    validation = (
        validate_robustness_structure(
            dataframe
        )
    )

    if not validation[
        "valid"
    ]:

        raise ValueError(
            "Robustness experiment validation "
            f"failed: {validation}"
        )

    print(
        "  ✓ Matched stochastic structure valid"
    )

    print(
        f"  Matched environments: "
        f"{validation['matched_environments']}"
    )

    print(
        "  Common-random-number pairing confirmed"
    )

    print(
        "\nRunning overall matched contrasts..."
    )

    overall_results = (
        run_overall_robustness_analysis(
            dataframe,
            n_bootstrap=5000,
            confidence_level=0.95,
            random_seed=42,
        )
    )

    save_results(
        overall_results,
        OVERALL_EFFECTS_PATH,
    )

    print(
        f"  ✓ Saved: "
        f"{OVERALL_EFFECTS_PATH}"
    )

    print(
        "\nRunning scenario-specific contrasts..."
    )

    scenario_results = (
        run_scenario_robustness_analysis(
            dataframe,
            n_bootstrap=5000,
            confidence_level=0.95,
            random_seed=42,
        )
    )

    save_results(
        scenario_results,
        SCENARIO_EFFECTS_PATH,
    )

    print(
        f"  ✓ Saved: "
        f"{SCENARIO_EFFECTS_PATH}"
    )

    confidence_intervals = (
        build_confidence_interval_table(
            overall_results,
            scenario_results,
        )
    )

    save_results(
        confidence_intervals,
        CONFIDENCE_INTERVALS_PATH,
    )

    print(
        f"  ✓ Saved: "
        f"{CONFIDENCE_INTERVALS_PATH}"
    )

    print(
        "\nKEY OVERALL EFFECTS"
    )

    key_metrics = [
        "operational_completion",
        "unrecovered_failure",
        "coordination",
        "governance_compliance",
        "governance_violation",
        "recovery",
    ]

    key_results = (
        overall_results[
            overall_results[
                "metric"
            ]
            .isin(
                key_metrics
            )
        ]
        [
            [
                "configuration",
                "metric",
                "n_pairs",
                "full_system_rate",
                "ablated_rate",
                "architecture_advantage_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "affected_pairs",
            ]
        ]
    )

    print(
        key_results.to_string(
            index=False
        )
    )

    print(
        "\nRESILIENCE EFFECT BY SCENARIO"
    )

    resilience_results = (
        scenario_results[
            (
                scenario_results[
                    "configuration"
                ]
                == "NO_RESILIENCE"
            )
            &
            (
                scenario_results[
                    "metric"
                ]
                == "operational_completion"
            )
        ]
        [
            [
                "scenario",
                "n_pairs",
                "full_system_rate",
                "ablated_rate",
                "architecture_advantage_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "affected_pairs",
            ]
        ]
    )

    print(
        resilience_results.to_string(
            index=False
        )
    )

    print(
        "\nGOVERNANCE EFFECT BY SCENARIO"
    )

    governance_results = (
        scenario_results[
            (
                scenario_results[
                    "configuration"
                ]
                == "NO_GOVERNANCE"
            )
            &
            (
                scenario_results[
                    "metric"
                ]
                == "governance_violation"
            )
        ]
        [
            [
                "scenario",
                "n_pairs",
                "full_system_rate",
                "ablated_rate",
                "architecture_advantage_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "affected_pairs",
            ]
        ]
    )

    print(
        governance_results.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "ROBUSTNESS STATISTICAL ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()