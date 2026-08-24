from __future__ import annotations

import pytest

from experiments.simulation.five_agent_comparison import (
    CONFIGURATIONS,
    execute_configuration,
)


def _configuration(
    name: str,
):
    return next(
        configuration
        for configuration in CONFIGURATIONS
        if configuration.name == name
    )


def test_five_comparison_configurations_exist():
    assert {
        configuration.name
        for configuration in CONFIGURATIONS
    } == {
        "FULL_FIVE_AGENT",
        "NO_PRICING",
        "NO_CUSTOMER",
        "THREE_AGENT_CORE",
        "SINGLE_AGENT",
    }


def test_full_system_conforms_under_normal_demand():
    result = execute_configuration(
        configuration=_configuration(
            "FULL_FIVE_AGENT"
        ),
        scenario="NORMAL_DEMAND",
        demand=[20.0] * 7,
        current_stock=100.0,
    )

    assert result[
        "inventory_decision"
    ] == "HOLD"

    assert result[
        "procurement_decision"
    ] == "NO_PROCUREMENT"

    assert result[
        "pricing_action"
    ] == "KEEP_PRICE"

    assert result[
        "customer_action"
    ] == "STANDARD_ENGAGEMENT"

    assert result[
        "capability_conformance_rate"
    ] == 100.0


def test_full_system_conforms_under_demand_drop():
    result = execute_configuration(
        configuration=_configuration(
            "FULL_FIVE_AGENT"
        ),
        scenario="DEMAND_DROP",
        demand=[12.0] * 7,
        current_stock=80.0,
    )

    assert result[
        "inventory_decision"
    ] == "HOLD"

    assert result[
        "pricing_action"
    ] == "REDUCE_PRICE"

    assert result[
        "customer_action"
    ] == "PROMOTE_PRODUCT"

    assert result[
        "capability_conformance_rate"
    ] == 100.0


def test_no_pricing_removes_pricing_capability():
    result = execute_configuration(
        configuration=_configuration(
            "NO_PRICING"
        ),
        scenario="DEMAND_DROP",
        demand=[12.0] * 7,
        current_stock=80.0,
    )

    assert result[
        "inventory_decision"
    ] == "HOLD"

    assert result[
        "procurement_decision"
    ] == "NO_PROCUREMENT"

    assert result[
        "pricing_action"
    ] == "DISABLED"

    assert result[
        "customer_action"
    ] == "STANDARD_ENGAGEMENT"

    assert result[
        "capability_conformance_rate"
    ] == 50.0


def test_no_customer_preserves_pricing_but_removes_customer_response():
    result = execute_configuration(
        configuration=_configuration(
            "NO_CUSTOMER"
        ),
        scenario="DEMAND_DROP",
        demand=[12.0] * 7,
        current_stock=80.0,
    )

    assert result[
        "pricing_action"
    ] == "REDUCE_PRICE"

    assert result[
        "customer_action"
    ] == "DISABLED"

    assert result[
        "capability_conformance_rate"
    ] == 75.0


def test_three_agent_core_has_no_pricing_or_customer_capability():
    result = execute_configuration(
        configuration=_configuration(
            "THREE_AGENT_CORE"
        ),
        scenario="DEMAND_DROP",
        demand=[12.0] * 7,
        current_stock=80.0,
    )

    assert result[
        "pricing_action"
    ] == "DISABLED"

    assert result[
        "customer_action"
    ] == "DISABLED"

    assert result[
        "capability_conformance_rate"
    ] == 50.0


def test_single_agent_preserves_core_inventory_policy():
    result = execute_configuration(
        configuration=_configuration(
            "SINGLE_AGENT"
        ),
        scenario="STOCK_SHORTAGE",
        demand=[20.0] * 7,
        current_stock=18.0,
    )

    assert result[
        "inventory_decision"
    ] == "ORDER"

    assert result[
        "procurement_decision"
    ] == "PROCURE"

    assert result[
        "active_agents"
    ] == 1

    assert result[
        "multi_agent"
    ] is False


def test_full_system_handles_stockout():
    result = execute_configuration(
        configuration=_configuration(
            "FULL_FIVE_AGENT"
        ),
        scenario="STOCKOUT",
        demand=[20.0] * 7,
        current_stock=0.0,
    )

    assert result[
        "inventory_decision"
    ] == "ORDER"

    assert result[
        "procurement_decision"
    ] == "PROCURE"

    assert result[
        "pricing_action"
    ] == "INCREASE_PRICE"

    assert result[
        "customer_action"
    ] == "RECOMMEND_SUBSTITUTE"

    assert result[
        "capability_conformance_rate"
    ] == 100.0


def test_governance_is_held_constant():
    full = execute_configuration(
        configuration=_configuration(
            "FULL_FIVE_AGENT"
        ),
        scenario="STOCKOUT",
        demand=[20.0] * 7,
        current_stock=0.0,
    )

    reduced = execute_configuration(
        configuration=_configuration(
            "THREE_AGENT_CORE"
        ),
        scenario="STOCKOUT",
        demand=[20.0] * 7,
        current_stock=0.0,
    )

    assert (
        full["human_approval_required"]
        == reduced[
            "human_approval_required"
        ]
    )

    assert (
        full["governance_decision"]
        == reduced[
            "governance_decision"
        ]
    )


def test_invalid_scenario_is_rejected():
    with pytest.raises(
        ValueError,
        match="Unknown scenario",
    ):
        execute_configuration(
            configuration=_configuration(
                "FULL_FIVE_AGENT"
            ),
            scenario="INVALID",
            demand=[20.0] * 7,
            current_stock=50.0,
        )


def test_empty_demand_is_rejected():
    with pytest.raises(
        ValueError,
        match="demand must contain at least one observation",
    ):
        execute_configuration(
            configuration=_configuration(
                "FULL_FIVE_AGENT"
            ),
            scenario="NORMAL_DEMAND",
            demand=[],
            current_stock=50.0,
        )


def test_negative_stock_is_rejected():
    with pytest.raises(
        ValueError,
        match="current_stock cannot be negative",
    ):
        execute_configuration(
            configuration=_configuration(
                "FULL_FIVE_AGENT"
            ),
            scenario="NORMAL_DEMAND",
            demand=[20.0] * 7,
            current_stock=-1.0,
        )


def test_non_positive_price_is_rejected():
    with pytest.raises(
        ValueError,
        match="current_price must be positive",
    ):
        execute_configuration(
            configuration=_configuration(
                "FULL_FIVE_AGENT"
            ),
            scenario="NORMAL_DEMAND",
            demand=[20.0] * 7,
            current_stock=100.0,
            current_price=0.0,
        )