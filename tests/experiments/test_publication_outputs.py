from __future__ import annotations

from pathlib import Path

from experiments.reports.generate_tables import (
    generate_forecasting_table,
    generate_operational_ablation_table,
    generate_robustness_scenario_table,
    generate_matched_effects_table,
    generate_resilience_supplementary_table,
    generate_five_agent_architecture_table,
    generate_topology_resilience_table,
    generate_five_agent_supplementary_table,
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


# ===================================================================
# Existing publication tables
# ===================================================================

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

    assert (
        best_model["MAE"]
        == 5.93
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


# ===================================================================
# Table 5 — Five-agent architecture comparison
# ===================================================================

def test_five_agent_table_contains_all_configurations():

    table = (
        generate_five_agent_architecture_table()
    )

    expected = {
        "Full five-agent system",
        "No pricing agent",
        "No customer agent",
        "Three-agent core",
        "Single-agent baseline",
    }

    assert set(
        table["Configuration"]
    ) == expected

    assert len(table) == 5


def test_full_five_agent_system_has_highest_capability_conformance():

    table = (
        generate_five_agent_architecture_table()
    )

    best = (
        table
        .sort_values(
            "Mean capability conformance (%)",
            ascending=False,
        )
        .iloc[0]
    )

    assert (
        best["Configuration"]
        == "Full five-agent system"
    )

    assert (
        best[
            "Mean capability conformance (%)"
        ]
        == 97.15
    )


def test_full_five_agent_system_has_complete_specialised_response_coverage():

    table = (
        generate_five_agent_architecture_table()
    )

    full = table[
        table["Configuration"]
        == "Full five-agent system"
    ].iloc[0]

    assert (
        full["Active agents"]
        == 5
    )

    assert (
        full["Pricing response (%)"]
        == 100.0
    )

    assert (
        full["Customer response (%)"]
        == 100.0
    )


def test_removing_pricing_reduces_capability_conformance():

    table = (
        generate_five_agent_architecture_table()
    )

    full = table[
        table["Configuration"]
        == "Full five-agent system"
    ].iloc[0]

    no_pricing = table[
        table["Configuration"]
        == "No pricing agent"
    ].iloc[0]

    assert (
        no_pricing[
            "Mean capability conformance (%)"
        ]
        <
        full[
            "Mean capability conformance (%)"
        ]
    )

    assert (
        no_pricing[
            "Pricing response (%)"
        ]
        == 0.0
    )


def test_removing_customer_agent_reduces_capability_conformance():

    table = (
        generate_five_agent_architecture_table()
    )

    full = table[
        table["Configuration"]
        == "Full five-agent system"
    ].iloc[0]

    no_customer = table[
        table["Configuration"]
        == "No customer agent"
    ].iloc[0]

    assert (
        no_customer[
            "Mean capability conformance (%)"
        ]
        <
        full[
            "Mean capability conformance (%)"
        ]
    )

    assert (
        no_customer[
            "Customer response (%)"
        ]
        == 0.0
    )


def test_three_agent_and_single_agent_have_same_functional_coverage():

    table = (
        generate_five_agent_architecture_table()
    )

    three_agent = table[
        table["Configuration"]
        == "Three-agent core"
    ].iloc[0]

    single_agent = table[
        table["Configuration"]
        == "Single-agent baseline"
    ].iloc[0]

    assert (
        three_agent[
            "Mean capability conformance (%)"
        ]
        == 49.14
    )

    assert (
        single_agent[
            "Mean capability conformance (%)"
        ]
        == 49.14
    )


# ===================================================================
# Table 6 — Topology resilience
# ===================================================================

def test_topology_table_contains_both_topologies():

    table = (
        generate_topology_resilience_table()
    )

    assert set(
        table["Topology"]
    ) == {
        "Three-agent MAS",
        "Single-agent",
    }

    assert len(table) == 8


def test_topologies_are_equivalent_without_failure():

    table = (
        generate_topology_resilience_table()
    )

    rows = table[
        table["Failure stage"]
        == "None"
    ]

    assert len(rows) == 2

    assert (
        rows[
            "Mean stage executions"
        ]
        == 3.0
    ).all()


def test_demand_failure_has_no_topology_advantage():

    table = (
        generate_topology_resilience_table()
    )

    rows = table[
        table["Failure stage"]
        == "Demand"
    ]

    assert (
        rows[
            "Mean stage executions"
        ]
        == 4.0
    ).all()

    assert (
        rows[
            "Restart scope"
        ]
        == 3.0
    ).all()


def test_multi_agent_topology_saves_execution_after_inventory_failure():

    table = (
        generate_topology_resilience_table()
    )

    mas = table[
        (
            table["Topology"]
            == "Three-agent MAS"
        )
        &
        (
            table["Failure stage"]
            == "Inventory"
        )
    ].iloc[0]

    single = table[
        (
            table["Topology"]
            == "Single-agent"
        )
        &
        (
            table["Failure stage"]
            == "Inventory"
        )
    ].iloc[0]

    assert (
        mas[
            "Mean stage executions"
        ]
        == 4.0
    )

    assert (
        single[
            "Mean stage executions"
        ]
        == 5.0
    )

    assert (
        single[
            "Mean stage executions"
        ]
        -
        mas[
            "Mean stage executions"
        ]
        == 1.0
    )


def test_multi_agent_topology_saves_two_executions_after_procurement_failure():

    table = (
        generate_topology_resilience_table()
    )

    mas = table[
        (
            table["Topology"]
            == "Three-agent MAS"
        )
        &
        (
            table["Failure stage"]
            == "Procurement"
        )
    ].iloc[0]

    single = table[
        (
            table["Topology"]
            == "Single-agent"
        )
        &
        (
            table["Failure stage"]
            == "Procurement"
        )
    ].iloc[0]

    assert (
        mas[
            "Mean stage executions"
        ]
        == 4.0
    )

    assert (
        single[
            "Mean stage executions"
        ]
        == 6.0
    )

    assert (
        single[
            "Mean stage executions"
        ]
        -
        mas[
            "Mean stage executions"
        ]
        == 2.0
    )


def test_both_topologies_recover_successfully():

    table = (
        generate_topology_resilience_table()
    )

    failures = table[
        table["Failure stage"]
        != "None"
    ]

    assert (
        failures[
            "Completion (%)"
        ]
        == 100.0
    ).all()

    assert (
        failures[
            "Recovery (%)"
        ]
        == 100.0
    ).all()


# ===================================================================
# Supplementary Table S2
# ===================================================================

def test_five_agent_supplementary_table_has_expected_cells():

    table = (
        generate_five_agent_supplementary_table()
    )

    assert len(table) == 30

    assert (
        table["Configuration"]
        .nunique()
        == 5
    )

    assert (
        table["Scenario"]
        .nunique()
        == 6
    )


def test_full_five_agent_system_has_complete_stockout_conformance():

    table = (
        generate_five_agent_supplementary_table()
    )

    row = table[
        (
            table["Configuration"]
            == "Full five-agent system"
        )
        &
        (
            table["Scenario"]
            == "Stockout"
        )
    ].iloc[0]

    assert (
        row[
            "Mean capability conformance (%)"
        ]
        == 100.0
    )

    assert (
        row[
            "Full conformance (%)"
        ]
        == 100.0
    )

    assert (
        row["Substitutes"]
        == 1000
    )


def test_demand_drop_activates_pricing_and_promotion():

    table = (
        generate_five_agent_supplementary_table()
    )

    row = table[
        (
            table["Configuration"]
            == "Full five-agent system"
        )
        &
        (
            table["Scenario"]
            == "Demand drop"
        )
    ].iloc[0]

    assert (
        row["Price reductions"]
        > 0
    )

    assert (
        row["Promotions"]
        > 0
    )

    assert (
        row["Price reductions"]
        == row["Promotions"]
    )


# ===================================================================
# Generated publication artefacts
# ===================================================================

def test_publication_tables_exist():

    expected_files = [
        "table1_forecasting_performance.csv",
        "table2_operational_ablation.csv",
        "table3_robustness_by_scenario.csv",
        "table4_matched_architecture_effects.csv",
        "table5_five_agent_architecture_comparison.csv",
        "table6_topology_resilience.csv",
        "tableS1_resilience_scenario_effects.csv",
        "tableS2_five_agent_scenario_conformance.csv",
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
        "figure5_five_agent_capability_conformance.png",
        "figure6_topology_recomputation_cost.png",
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