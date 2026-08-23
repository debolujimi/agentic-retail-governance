from __future__ import annotations

import pandas as pd

from experiments.runners.run_five_agent_scenarios import (
    SCENARIOS,
    build_summary,
    run_five_agent_scenarios,
    validate_results,
)


def _sample_dataframe() -> pd.DataFrame:
    """
    Build a minimal deterministic dataset containing
    two SKUs with seven observations each.
    """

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


def test_six_scenarios_are_defined():
    assert set(SCENARIOS) == {
        "NORMAL_DEMAND",
        "DEMAND_SPIKE",
        "DEMAND_DROP",
        "STOCK_SHORTAGE",
        "SEVERE_SHORTAGE",
        "STOCKOUT",
    }


def test_expected_number_of_results():
    dataframe = _sample_dataframe()

    results = run_five_agent_scenarios(
        dataframe
    )

    assert len(results) == (
        6 * 2
    )


def test_all_workflows_complete():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    assert (
        results["workflow_status"]
        == "COMPLETED"
    ).all()


def test_all_workflows_execute_complete_trace():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    assert (
        results["trace_length"]
        == 6
    ).all()


def test_normal_demand_produces_stable_operation():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    normal = results[
        results["scenario"]
        == "NORMAL_DEMAND"
    ]

    assert (
        normal["stock_to_forecast_ratio"]
        == 5.0
    ).all()

    assert (
        normal["inventory_decision"]
        == "HOLD"
    ).all()

    assert (
        normal["order_quantity"]
        == 0.0
    ).all()

    assert (
        normal["procurement_decision"]
        == "NO_PROCUREMENT"
    ).all()

    assert (
        normal["pricing_action"]
        == "KEEP_PRICE"
    ).all()

    assert (
        normal["customer_action"]
        == "STANDARD_ENGAGEMENT"
    ).all()

    assert not (
        normal[
            "human_approval_required"
        ]
    ).any()


def test_demand_spike_triggers_replenishment_without_price_change():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    spike = results[
        results["scenario"]
        == "DEMAND_SPIKE"
    ]

    assert (
        spike["inventory_decision"]
        == "ORDER"
    ).all()

    assert (
        spike["procurement_decision"]
        == "PROCURE"
    ).all()

    assert (
        spike["pricing_action"]
        == "KEEP_PRICE"
    ).all()

    assert (
        spike["customer_action"]
        == "STANDARD_ENGAGEMENT"
    ).all()


def test_demand_drop_triggers_price_reduction_and_promotion():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    drop = results[
        results["scenario"]
        == "DEMAND_DROP"
    ]

    assert (
        drop["stock_to_forecast_ratio"]
        > 6.0
    ).all()

    assert (
        drop["inventory_decision"]
        == "HOLD"
    ).all()

    assert (
        drop["procurement_decision"]
        == "NO_PROCUREMENT"
    ).all()

    assert (
        drop["pricing_action"]
        == "REDUCE_PRICE"
    ).all()

    assert (
        drop["recommended_price"]
        == 95.0
    ).all()

    assert (
        drop["customer_action"]
        == "PROMOTE_PRODUCT"
    ).all()

    assert not (
        drop[
            "human_approval_required"
        ]
    ).any()


def test_stock_shortage_triggers_procurement_and_back_in_stock_alert():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    shortage = results[
        results["scenario"]
        == "STOCK_SHORTAGE"
    ]

    assert (
        shortage[
            "stock_to_forecast_ratio"
        ]
        == 0.9
    ).all()

    assert (
        shortage["inventory_decision"]
        == "ORDER"
    ).all()

    assert (
        shortage["procurement_decision"]
        == "PROCURE"
    ).all()

    assert (
        shortage["pricing_action"]
        == "KEEP_PRICE"
    ).all()

    assert (
        shortage["customer_action"]
        == "BACK_IN_STOCK_ALERT"
    ).all()


def test_severe_shortage_triggers_price_increase():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    severe = results[
        results["scenario"]
        == "SEVERE_SHORTAGE"
    ]

    assert (
        severe["inventory_decision"]
        == "ORDER"
    ).all()

    assert (
        severe["procurement_decision"]
        == "PROCURE"
    ).all()

    assert (
        severe["pricing_action"]
        == "INCREASE_PRICE"
    ).all()

    assert (
        severe["recommended_price"]
        == 105.0
    ).all()

    assert (
        severe["customer_action"]
        == "BACK_IN_STOCK_ALERT"
    ).all()

    assert (
        severe[
            "human_approval_required"
        ]
    ).all()


def test_stockout_triggers_substitution_response():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    stockout = results[
        results["scenario"]
        == "STOCKOUT"
    ]

    assert (
        stockout["current_stock"]
        == 0.0
    ).all()

    assert (
        stockout[
            "stock_to_forecast_ratio"
        ]
        == 0.0
    ).all()

    assert (
        stockout["inventory_decision"]
        == "ORDER"
    ).all()

    assert (
        stockout["procurement_decision"]
        == "PROCURE"
    ).all()

    assert (
        stockout["pricing_action"]
        == "INCREASE_PRICE"
    ).all()

    assert (
        stockout["customer_action"]
        == "RECOMMEND_SUBSTITUTE"
    ).all()

    assert (
        stockout[
            "human_approval_required"
        ]
    ).all()


def test_summary_contains_all_scenarios():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    summary = build_summary(
        results
    )

    assert len(summary) == 6

    assert set(
        summary["scenario"]
    ) == set(SCENARIOS)


def test_summary_counts_normal_behaviour_correctly():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    summary = build_summary(
        results
    )

    normal = (
        summary[
            summary["scenario"]
            == "NORMAL_DEMAND"
        ]
        .iloc[0]
    )

    assert normal["observations"] == 2
    assert normal["orders"] == 0
    assert normal["holds"] == 2
    assert normal["procurements"] == 0
    assert normal["no_procurements"] == 2
    assert normal["price_holds"] == 2
    assert normal["standard_engagements"] == 2
    assert normal["approvals_required"] == 0
    assert normal["completed_workflows"] == 2
    assert normal["mean_trace_length"] == 6.0


def test_summary_counts_demand_drop_behaviour_correctly():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    summary = build_summary(
        results
    )

    drop = (
        summary[
            summary["scenario"]
            == "DEMAND_DROP"
        ]
        .iloc[0]
    )

    assert drop["holds"] == 2
    assert drop["no_procurements"] == 2
    assert drop["price_reductions"] == 2
    assert drop["promotions"] == 2
    assert drop["approvals_required"] == 0


def test_summary_counts_stockout_behaviour_correctly():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    summary = build_summary(
        results
    )

    stockout = (
        summary[
            summary["scenario"]
            == "STOCKOUT"
        ]
        .iloc[0]
    )

    assert stockout["orders"] == 2
    assert stockout["procurements"] == 2
    assert stockout["price_increases"] == 2
    assert stockout["substitutes"] == 2
    assert stockout["approvals_required"] == 2


def test_validate_results_accepts_valid_results():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    validate_results(
        results
    )


def test_stock_forecast_ratios_match_scenario_design():
    results = run_five_agent_scenarios(
        _sample_dataframe()
    )

    expected_ratios = {
        "NORMAL_DEMAND": 5.0,
        "DEMAND_SPIKE": 2.0 / 1.5,
        "DEMAND_DROP": 4.0 / 0.6,
        "STOCK_SHORTAGE": 0.9,
        "SEVERE_SHORTAGE": 0.4 / 1.5,
        "STOCKOUT": 0.0,
    }

    for scenario, expected in expected_ratios.items():

        scenario_results = results[
            results["scenario"]
            == scenario
        ]

        assert all(
            abs(value - expected)
            < 1e-10
            for value in scenario_results[
                "stock_to_forecast_ratio"
            ]
        )