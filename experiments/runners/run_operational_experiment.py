"""
Runner for the Paper 5 operational evaluation.

This runner:

1. Loads the raw ablation experiment.
2. Validates the experimental design.
3. Calculates configuration-level metrics.
4. Calculates configuration × scenario metrics.
5. Calculates ablation effects relative to FULL_SYSTEM.
6. Writes the resulting CSV files to experiments/results/.

The runner intentionally does not modify the raw ablation results.
"""

from __future__ import annotations

import sys
from pathlib import Path


# ---------------------------------------------------------------------
# Project path
# ---------------------------------------------------------------------

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from experiments.metrics.operational_metrics import (
    calculate_ablation_effects,
    calculate_operational_metrics,
    calculate_scenario_metrics,
    load_ablation_results,
    save_metrics,
    validate_experiment_structure,
)


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "results"
)

ABLATION_RESULTS = (
    RESULTS_DIR
    / "ablation_results.csv"
)

OPERATIONAL_METRICS = (
    RESULTS_DIR
    / "operational_metrics.csv"
)

SCENARIO_METRICS = (
    RESULTS_DIR
    / "operational_scenario_metrics.csv"
)

ABLATION_EFFECTS = (
    RESULTS_DIR
    / "ablation_effects.csv"
)


# ---------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------

def run_operational_experiment() -> None:
    """
    Execute the complete operational evaluation pipeline.
    """

    print("=" * 70)
    print(
        "PAPER 5 — OPERATIONAL EXPERIMENT"
    )
    print("=" * 70)

    print(
        "\nProject root:"
    )
    print(
        f"  {PROJECT_ROOT}"
    )

    print(
        "\nLoading raw ablation results..."
    )

    df = load_ablation_results(
        ABLATION_RESULTS
    )

    print(
        f"  Observations loaded: {len(df)}"
    )

    # -------------------------------------------------------------
    # Validate experimental structure
    # -------------------------------------------------------------

    print(
        "\nValidating experimental structure..."
    )

    validation = (
        validate_experiment_structure(df)
    )

    if not validation["valid"]:
        print(
            "\nEXPERIMENT VALIDATION FAILED"
        )

        print(
            "\nMissing configurations:"
        )
        print(
            validation[
                "missing_configurations"
            ]
        )

        print(
            "\nMissing scenarios:"
        )
        print(
            validation[
                "missing_scenarios"
            ]
        )

        print(
            "\nUnexpected configurations:"
        )
        print(
            validation[
                "unexpected_configurations"
            ]
        )

        print(
            "\nUnexpected scenarios:"
        )
        print(
            validation[
                "unexpected_scenarios"
            ]
        )

        raise RuntimeError(
            "The ablation dataset does not match "
            "the expected experimental design."
        )

    print(
        "  ✓ Experimental structure valid"
    )

    # -------------------------------------------------------------
    # Configuration-level metrics
    # -------------------------------------------------------------

    print(
        "\nCalculating configuration-level metrics..."
    )

    operational_metrics = (
        calculate_operational_metrics(df)
    )

    save_metrics(
        operational_metrics,
        OPERATIONAL_METRICS,
    )

    print(
        f"  ✓ Saved: {OPERATIONAL_METRICS}"
    )

    # -------------------------------------------------------------
    # Configuration × scenario metrics
    # -------------------------------------------------------------

    print(
        "\nCalculating scenario-level metrics..."
    )

    scenario_metrics = (
        calculate_scenario_metrics(df)
    )

    save_metrics(
        scenario_metrics,
        SCENARIO_METRICS,
    )

    print(
        f"  ✓ Saved: {SCENARIO_METRICS}"
    )

    # -------------------------------------------------------------
    # Ablation effects
    # -------------------------------------------------------------

    print(
        "\nCalculating ablation effects..."
    )

    ablation_effects = (
        calculate_ablation_effects(
            scenario_metrics
        )
    )

    save_metrics(
        ablation_effects,
        ABLATION_EFFECTS,
    )

    print(
        f"  ✓ Saved: {ABLATION_EFFECTS}"
    )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "OPERATIONAL EVALUATION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nGenerated files:"
    )

    print(
        f"  1. {OPERATIONAL_METRICS.name}"
    )

    print(
        f"  2. {SCENARIO_METRICS.name}"
    )

    print(
        f"  3. {ABLATION_EFFECTS.name}"
    )

    print(
        "\nConfiguration summary:"
    )

    summary_columns = [
    "configuration",
    "observations",
    "nominal_success_rate",
    "operational_completion_rate",
    "failure_rate",
    "order_decision_rate",
    "coordination_rate",
    "governance_compliance_rate",
    "recovery_rate",
    ]

    print(
        operational_metrics[
            summary_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )


if __name__ == "__main__":
    run_operational_experiment()