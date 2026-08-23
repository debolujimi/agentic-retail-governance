from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.reports.generate_tables import (
    generate_forecasting_table,
    generate_operational_ablation_table,
    generate_robustness_scenario_table,
    generate_matched_effects_table,
    generate_resilience_supplementary_table,
)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

PUBLICATION_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "results"
    / "publication"
)

FIGURES_DIR = (
    PUBLICATION_DIR
    / "figures"
)


def test_forecasting_table_contains_expected_models():

    table = generate_forecasting_table()

    expected_models = {
        "Naive",
        "Moving average",
        "Seasonal naive",
        "Random forest",
    }

    assert set(
        table["Model"]
    ) == expected_models

    assert len(table) == 4


def test_seasonal_naive_has_lowest_mae():

    table = generate_forecasting_table()

    best_model = (
        table
        .sort_values("MAE")
        .iloc[0]
    )

    assert (
        best_model["Model"]
        == "Seasonal naive"
    )


def test_operational_ablation_contains_all_configurations():

    table = (
        generate_operational_ablation_table()
    )

    expected = {
        "Full system",
        "No coordination",
        "No governance",
        "No resilience",
        "Single agent",
    }

    assert set(
        table["Configuration"]
    ) == expected

    assert len(table) == 5


def test_full_system_has_complete_operational_completion():

    table = (
        generate_operational_ablation_table()
    )

    row = table[
        table["Configuration"]
        == "Full system"
    ].iloc[0]

    assert (
        row[
            "Operational completion (%)"
        ]
        == 100.0
    )

    assert (
        row["Failure (%)"]
        == 0.0
    )


def test_no_resilience_reduces_completion():

    table = (
        generate_operational_ablation_table()
    )

    row = table[
        table["Configuration"]
        == "No resilience"
    ].iloc[0]

    assert (
        row[
            "Operational completion (%)"
        ]
        < 100.0
    )

    assert (
        row["Recovery (%)"]
        == 0.0
    )


def test_robustness_table_has_twenty_five_cells():

    table = (
        generate_robustness_scenario_table()
    )

    assert len(table) == 25

    assert (
        table["Configuration"]
        .nunique()
        == 5
    )

    assert (
        table["Scenario"]
        .nunique()
        == 5
    )


def test_matched_effects_contains_resilience_effect():

    table = (
        generate_matched_effects_table()
    )

    rows = table[
        (
            table["Configuration"]
            == "No resilience"
        )
        &
        (
            table["Outcome"]
            == "Operational completion"
        )
    ]

    assert len(rows) == 1

    row = rows.iloc[0]

    assert (
        row[
            "Architecture advantage (pp)"
        ]
        > 0.0
    )


def test_resilience_effect_increases_under_severe_shortage():

    table = (
        generate_resilience_supplementary_table()
    )

    severe = table[
        table["Scenario"]
        == "Severe shortage"
    ].iloc[0]

    normal = table[
        table["Scenario"]
        == "Normal demand"
    ].iloc[0]

    assert (
        severe[
            "Resilience advantage (pp)"
        ]
        >
        normal[
            "Resilience advantage (pp)"
        ]
    )


def test_publication_tables_exist():

    expected_files = [
        "table1_forecasting_performance.csv",
        "table2_operational_ablation.csv",
        "table3_robustness_by_scenario.csv",
        "table4_matched_architecture_effects.csv",
        "tableS1_resilience_scenario_effects.csv",
    ]

    for filename in expected_files:

        path = (
            PUBLICATION_DIR
            / filename
        )

        assert path.exists()

        assert (
            path.stat().st_size
            > 0
        )


def test_publication_figures_exist():

    expected_figures = [
        "figure1_forecasting_performance.png",
        "figure2_resilience_effect_by_scenario.png",
        "figure3_governance_violations.png",
        "figure4_architecture_effects_forest.png",
    ]

    for filename in expected_figures:

        path = (
            FIGURES_DIR
            / filename
        )

        assert path.exists()

        assert (
            path.stat().st_size
            > 10_000
        )