from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.statistics.statistical_analysis import (
    build_bootstrap_summary,
    build_statistical_summary,
    run_paired_ablation_analysis,
    save_analysis,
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

ABLATION_RESULTS = (
    RESULTS_DIR
    / "ablation_results.csv"
)

PAIRED_EFFECTS_PATH = (
    RESULTS_DIR
    / "paired_ablation_effects.csv"
)

STATISTICAL_SUMMARY_PATH = (
    RESULTS_DIR
    / "statistical_summary.csv"
)

BOOTSTRAP_PATH = (
    RESULTS_DIR
    / "bootstrap_confidence_intervals.csv"
)


def main() -> None:

    print("=" * 70)
    print(
        "PAPER 5 — STATISTICAL ANALYSIS"
    )
    print("=" * 70)

    if not ABLATION_RESULTS.exists():

        raise FileNotFoundError(
            f"Ablation results not found: "
            f"{ABLATION_RESULTS}"
        )

    dataframe = pd.read_csv(
        ABLATION_RESULTS
    )

    print(
        f"\nRaw observations: "
        f"{len(dataframe)}"
    )

    print(
        "Experimental unit: "
        "matched SKU × scenario"
    )

    print(
        "Bootstrap unit: SKU cluster"
    )

    print(
        "\nRunning paired ablation analysis..."
    )

    paired_results = (
        run_paired_ablation_analysis(
            dataframe,
            n_bootstrap=5000,
            confidence_level=0.95,
            random_seed=42,
        )
    )

    statistical_summary = (
        build_statistical_summary(
            paired_results
        )
    )

    bootstrap_summary = (
        build_bootstrap_summary(
            paired_results
        )
    )

    save_analysis(
        paired_results,
        PAIRED_EFFECTS_PATH,
    )

    save_analysis(
        statistical_summary,
        STATISTICAL_SUMMARY_PATH,
    )

    save_analysis(
        bootstrap_summary,
        BOOTSTRAP_PATH,
    )

    print(
        "\nGenerated files:"
    )

    print(
        f"  1. "
        f"{PAIRED_EFFECTS_PATH.name}"
    )

    print(
        f"  2. "
        f"{STATISTICAL_SUMMARY_PATH.name}"
    )

    print(
        f"  3. "
        f"{BOOTSTRAP_PATH.name}"
    )

    print(
        "\nKey paired effects:"
    )

    key_metrics = [
        "operational_completion",
        "coordination",
        "governance_compliance",
        "governance_violation",
        "recovery",
    ]

    display = (
        statistical_summary[
            statistical_summary[
                "metric"
            ].isin(
                key_metrics
            )
        ]
        .copy()
    )

    print(
        display.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "STATISTICAL ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()