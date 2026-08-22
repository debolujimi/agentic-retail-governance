import pytest

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
    calculate_inventory_decision,
)


def test_inventory_policy_orders_when_stock_is_below_reorder_point():

    config = InventoryPolicyConfig(
        lead_time_days=3,
        safety_stock_factor=0.50,
        target_coverage_days=7,
    )

    decision = calculate_inventory_decision(
        forecast_demand=20.0,
        current_stock=30.0,
        config=config,
    )

    assert decision.decision == "ORDER"
    assert decision.order_quantity > 0
    assert decision.reorder_point == pytest.approx(90.0)
    assert decision.target_stock == pytest.approx(140.0)


def test_inventory_policy_holds_when_stock_is_above_reorder_point():

    config = InventoryPolicyConfig(
        lead_time_days=3,
        safety_stock_factor=0.50,
        target_coverage_days=7,
    )

    decision = calculate_inventory_decision(
        forecast_demand=20.0,
        current_stock=100.0,
        config=config,
    )

    assert decision.decision == "HOLD"
    assert decision.order_quantity == 0.0


def test_order_decision_has_positive_quantity():

    config = InventoryPolicyConfig()

    decision = calculate_inventory_decision(
        forecast_demand=50.0,
        current_stock=10.0,
        config=config,
    )

    assert decision.should_order
    assert decision.order_quantity > 0


def test_policy_rejects_negative_forecast():

    config = InventoryPolicyConfig()

    with pytest.raises(ValueError):
        calculate_inventory_decision(
            forecast_demand=-1.0,
            current_stock=10.0,
            config=config,
        )


def test_policy_rejects_negative_inventory():

    config = InventoryPolicyConfig()

    with pytest.raises(ValueError):
        calculate_inventory_decision(
            forecast_demand=20.0,
            current_stock=-1.0,
            config=config,
        )


def test_policy_configuration_is_validated():

    config = InventoryPolicyConfig(
        lead_time_days=0,
    )

    with pytest.raises(ValueError):
        config.validate()