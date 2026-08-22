from __future__ import annotations

import pytest

from src.agents.inventory.models import InventorySnapshot
from src.agents.inventory.policy import InventoryDecisionPolicy


def snapshot(
    current_stock: float,
    forecast_demand: float = 40.0,
    safety_stock: float = 10.0,
    reorder_point: float = 30.0,
) -> InventorySnapshot:
    return InventorySnapshot(
        sku="SKU-001",
        current_stock=current_stock,
        forecast_demand=forecast_demand,
        lead_time_days=5,
        safety_stock=safety_stock,
        reorder_point=reorder_point,
    )


def test_policy_orders_when_stock_is_below_reorder_point():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(current_stock=20.0)
    )

    assert decision.decision == "ORDER"
    assert decision.urgency == "HIGH"


def test_policy_orders_when_stock_equals_reorder_point():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(current_stock=30.0)
    )

    assert decision.decision == "ORDER"
    assert decision.urgency == "HIGH"


def test_policy_does_not_order_when_stock_is_above_reorder_point():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(current_stock=50.0)
    )

    assert decision.decision != "ORDER"


def test_policy_monitors_stock_approaching_reorder_point():
    policy = InventoryDecisionPolicy(
        monitor_threshold=1.25,
    )

    decision = policy.evaluate(
        snapshot(current_stock=35.0)
    )

    assert decision.decision == "MONITOR"
    assert decision.urgency == "MEDIUM"


def test_policy_takes_no_action_when_inventory_is_comfortable():
    policy = InventoryDecisionPolicy(
        monitor_threshold=1.25,
    )

    decision = policy.evaluate(
        snapshot(current_stock=60.0)
    )

    assert decision.decision == "NO_ACTION"
    assert decision.urgency == "LOW"


def test_policy_calculates_recommended_order_quantity():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(
            current_stock=20.0,
            forecast_demand=40.0,
            safety_stock=10.0,
        )
    )

    assert decision.recommended_quantity == 30.0


def test_policy_never_recommends_negative_quantity():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(
            current_stock=100.0,
            forecast_demand=20.0,
            safety_stock=5.0,
        )
    )

    assert decision.recommended_quantity == 0.0


def test_policy_preserves_sku():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(current_stock=20.0)
    )

    assert decision.sku == "SKU-001"


def test_policy_provides_rationale():
    policy = InventoryDecisionPolicy()

    decision = policy.evaluate(
        snapshot(current_stock=20.0)
    )

    assert decision.rationale
    assert isinstance(decision.rationale, str)


def test_policy_rejects_invalid_monitor_threshold():
    with pytest.raises(
        ValueError,
        match="Monitor threshold must be greater than 1",
    ):
        InventoryDecisionPolicy(
            monitor_threshold=1.0,
        )


def test_policy_rejects_invalid_snapshot():
    policy = InventoryDecisionPolicy()

    with pytest.raises(TypeError, match="InventorySnapshot"):
        policy.evaluate(None)