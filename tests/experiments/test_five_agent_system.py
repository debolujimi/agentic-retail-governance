from __future__ import annotations

import pytest

from experiments.multi_agent.retail_system import (
    ProcurementAgent,
    RetailMultiAgentSystem,
)


def test_five_agent_system_returns_all_operational_outputs():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[40, 45, 50, 55, 60, 65, 70],
        current_stock=20.0,
        current_price=100.0,
    )

    expected_keys = {
        "forecast",
        "inventory_decision",
        "order_quantity",
        "procurement_decision",
        "pricing_action",
        "current_price",
        "recommended_price",
        "price_change",
        "price_change_pct",
        "customer_action",
        "customer_message",
    }

    assert expected_keys.issubset(result.keys())


def test_demand_agent_output_feeds_inventory_agent():
    system = RetailMultiAgentSystem()

    demand = [
        40.0,
        45.0,
        50.0,
        55.0,
        60.0,
        65.0,
        70.0,
    ]

    result = system.execute(
        demand=demand,
        current_stock=20.0,
        current_price=100.0,
    )

    expected_forecast = sum(demand) / len(demand)

    assert result["forecast"] == expected_forecast


def test_inventory_order_feeds_procurement_agent():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[100.0] * 7,
        current_stock=10.0,
        current_price=100.0,
    )

    assert result["inventory_decision"] == "ORDER"
    assert result["order_quantity"] > 0
    assert result["procurement_decision"] == "PROCURE"


def test_zero_order_produces_no_procurement():
    procurement = ProcurementAgent()

    result = procurement.execute(
        quantity=0.0,
    )

    assert result.decision == "NO_PROCUREMENT"
    assert result.value == 0.0


def test_pricing_responds_to_high_demand_pressure():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[100.0] * 7,
        current_stock=20.0,
        current_price=100.0,
    )

    assert result["pricing_action"] == "INCREASE_PRICE"
    assert result["recommended_price"] == 105.0
    assert result["price_change_pct"] == 5.0


def test_customer_engagement_responds_to_stock_pressure():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[100.0] * 7,
        current_stock=20.0,
        current_price=100.0,
    )

    assert result["inventory_decision"] == "ORDER"
    assert result["customer_action"] == "BACK_IN_STOCK_ALERT"


def test_customer_recommends_substitute_when_stock_is_zero():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[50.0] * 7,
        current_stock=0.0,
        current_price=100.0,
    )

    assert result["customer_action"] == "RECOMMEND_SUBSTITUTE"


def test_excess_inventory_triggers_hold_and_price_reduction():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[20.0] * 7,
        current_stock=150.0,
        current_price=100.0,
    )

    assert result["forecast"] == 20.0

    assert result["inventory_decision"] == "HOLD"
    assert result["order_quantity"] == 0.0

    assert result["procurement_decision"] == "NO_PROCUREMENT"

    assert result["pricing_action"] == "REDUCE_PRICE"
    assert result["recommended_price"] == 95.0
    assert result["price_change_pct"] == -5.0


def test_price_reduction_triggers_product_promotion():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[20.0] * 7,
        current_stock=150.0,
        current_price=100.0,
    )

    assert result["pricing_action"] == "REDUCE_PRICE"
    assert result["customer_action"] == "PROMOTE_PRODUCT"


def test_balanced_conditions_keep_price_stable():
    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[50.0] * 7,
        current_stock=75.0,
        current_price=100.0,
    )

    assert result["pricing_action"] == "KEEP_PRICE"
    assert result["recommended_price"] == 100.0


def test_sufficient_inventory_can_hold_without_price_reduction():
    """
    Five days of forecast demand is above the 4.5-day
    inventory reorder point but below the six-day
    excess-stock pricing threshold.
    """

    system = RetailMultiAgentSystem()

    result = system.execute(
        demand=[20.0] * 7,
        current_stock=100.0,
        current_price=100.0,
    )

    assert result["inventory_decision"] == "HOLD"
    assert result["order_quantity"] == 0.0
    assert result["procurement_decision"] == "NO_PROCUREMENT"

    assert result["pricing_action"] == "KEEP_PRICE"
    assert result["recommended_price"] == 100.0

    assert result["customer_action"] == "STANDARD_ENGAGEMENT"


def test_empty_demand_history_is_rejected():
    system = RetailMultiAgentSystem()

    with pytest.raises(
        ValueError,
        match="Demand history cannot be empty",
    ):
        system.execute(
            demand=[],
            current_stock=50.0,
            current_price=100.0,
        )


@pytest.mark.parametrize(
    "stock",
    [-0.01, -1.0, -100.0],
)
def test_negative_stock_is_rejected(
    stock: float,
):
    system = RetailMultiAgentSystem()

    with pytest.raises(
        ValueError,
        match="current_stock cannot be negative",
    ):
        system.execute(
            demand=[50.0] * 7,
            current_stock=stock,
            current_price=100.0,
        )


@pytest.mark.parametrize(
    "price",
    [0.0, -0.01, -100.0],
)
def test_non_positive_price_is_rejected(
    price: float,
):
    system = RetailMultiAgentSystem()

    with pytest.raises(
        ValueError,
        match="current_price must be positive",
    ):
        system.execute(
            demand=[50.0] * 7,
            current_stock=50.0,
            current_price=price,
        )


def test_procurement_rejects_negative_quantity():
    procurement = ProcurementAgent()

    with pytest.raises(
        ValueError,
        match="Procurement quantity cannot be negative",
    ):
        procurement.execute(
            quantity=-1.0,
        )