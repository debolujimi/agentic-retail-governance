from __future__ import annotations

import pandas as pd

from experiments.runners.run_topology_resilience_experiment import (
    FAILURE_STAGES,
    TOPOLOGIES,
    build_effect_summary,
    build_matched_effects,
    build_summary,
    run_experiment,
    validate_matched_structure,
)


def _sample_dataframe() -> pd.DataFrame:

    rows = []

    for sku, demand in [
        ("SKU-001", 20.0),
        ("SKU-002", 50.0),
    ]:
        for day in range(1, 8):
            rows.append(
                {
                    "date": f"2026-01-{day:02d}",
                    "sku": sku,
                    "demand": demand,
                }
            )

    return pd.DataFrame(rows)


def test_expected_topologies_exist():

    assert {
        topology.value
        for topology in TOPOLOGIES
    } == {
        "THREE_AGENT_CORE",
        "SINGLE_AGENT",
    }


def test_expected_failure_stages_exist():

    assert {
        stage.value
        for stage in FAILURE_STAGES
    } == {
        "NONE",
        "DEMAND",
        "INVENTORY",
        "PROCUREMENT",
    }


def test_small_experiment_has_expected_size():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    # 2 topologies
    # x 6 scenarios
    # x 2 SKUs
    # x 4 failure stages
    # x 2 replications
    assert len(results) == 192


def test_matched_structure_is_valid():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    validate_matched_structure(
        results,
        replications=2,
    )


def test_every_environment_contains_both_topologies():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    counts = (
        results
        .groupby("environment_id")
        .size()
    )

    assert (
        counts == 2
    ).all()


def test_common_random_numbers_are_preserved():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    counts = (
        results
        .groupby("environment_id")[
            "random_multiplier"
        ]
        .nunique()
    )

    assert (
        counts == 1
    ).all()


def test_no_failure_has_no_topology_advantage():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    none = matched[
        matched["failure_stage"]
        == "NONE"
    ]

    assert (
        none["stage_execution_saving"]
        == 0
    ).all()

    assert (
        none["restart_scope_reduction"]
        == 0
    ).all()


def test_demand_failure_has_no_topology_advantage():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    demand = matched[
        matched["failure_stage"]
        == "DEMAND"
    ]

    assert (
        demand["stage_execution_saving"]
        == 0
    ).all()

    assert (
        demand["restart_scope_reduction"]
        == 0
    ).all()


def test_inventory_failure_saves_one_stage():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    inventory = matched[
        matched["failure_stage"]
        == "INVENTORY"
    ]

    assert (
        inventory["stage_execution_saving"]
        == 1
    ).all()

    assert (
        inventory["restart_scope_reduction"]
        == 1
    ).all()


def test_procurement_failure_saves_two_stages():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    procurement = matched[
        matched["failure_stage"]
        == "PROCUREMENT"
    ]

    assert (
        procurement["stage_execution_saving"]
        == 2
    ).all()

    assert (
        procurement["restart_scope_reduction"]
        == 2
    ).all()


def test_final_decisions_are_equivalent_between_topologies():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    assert (
        matched[
            "forecast_mas"
        ]
        == matched[
            "forecast_single"
        ]
    ).all()

    assert (
        matched[
            "inventory_decision_mas"
        ]
        == matched[
            "inventory_decision_single"
        ]
    ).all()

    assert (
        matched[
            "order_quantity_mas"
        ]
        == matched[
            "order_quantity_single"
        ]
    ).all()

    assert (
        matched[
            "procurement_decision_mas"
        ]
        == matched[
            "procurement_decision_single"
        ]
    ).all()


def test_both_topologies_complete_all_recoverable_runs():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    assert (
        results["completed"]
    ).all()


def test_summary_contains_eight_topology_failure_rows():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    summary = build_summary(
        results
    )

    assert len(summary) == 8


def test_effect_summary_has_four_failure_rows():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    effects = build_effect_summary(
        matched
    )

    assert len(effects) == 4


def test_inventory_mas_advantage_rate_is_100_percent():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    effects = build_effect_summary(
        matched
    )

    inventory = (
        effects[
            effects["failure_stage"]
            == "INVENTORY"
        ]
        .iloc[0]
    )

    assert (
        inventory[
            "mean_stage_execution_saving"
        ]
        == 1.0
    )

    assert (
        inventory[
            "mas_advantage_rate"
        ]
        == 100.0
    )


def test_procurement_mas_advantage_rate_is_100_percent():

    results = run_experiment(
        _sample_dataframe(),
        replications=2,
        random_seed=123,
    )

    matched = build_matched_effects(
        results
    )

    effects = build_effect_summary(
        matched
    )

    procurement = (
        effects[
            effects["failure_stage"]
            == "PROCUREMENT"
        ]
        .iloc[0]
    )

    assert (
        procurement[
            "mean_stage_execution_saving"
        ]
        == 2.0
    )

    assert (
        procurement[
            "mas_advantage_rate"
        ]
        == 100.0
    )