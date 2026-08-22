from __future__ import annotations

import pandas as pd
import pytest

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
    calculate_inventory_decision,
)


def test_inventory_policy_can_be_applied_to_retail_dataframe():

    dataframe = pd.DataFrame(
        {
            "sku": [
                "SKU-001",
                "SKU-001",
                "SKU-001",
            ],
            "date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
            ],
            "demand": [
                20.0,
                22.0,
                18.0,
            ],
        }
    )

    recent_demand = dataframe["demand"].tail(3)

    forecast = float(
        recent_demand.mean()
    )

    current_stock = 20.0

    config = InventoryPolicyConfig(
        lead_time_days=3,
        safety_stock_factor=0.50,
        target_coverage_days=7,
    )

    decision = calculate_inventory_decision(
        forecast_demand=forecast,
        current_stock=current_stock,
        config=config,
    )

    assert decision.decision == "ORDER"
    assert decision.order_quantity > 0
    assert decision.reorder_point > 0
    assert decision.target_stock > 0


def test_inventory_policy_is_deterministic():

    config = InventoryPolicyConfig()

    first = calculate_inventory_decision(
        forecast_demand=20.0,
        current_stock=30.0,
        config=config,
    )

    second = calculate_inventory_decision(
        forecast_demand=20.0,
        current_stock=30.0,
        config=config,
    )

    assert first == second


def test_inventory_policy_order_quantity_is_zero_when_holding():

    config = InventoryPolicyConfig()

    decision = calculate_inventory_decision(
        forecast_demand=20.0,
        current_stock=100.0,
        config=config,
    )

    assert decision.decision == "HOLD"
    assert decision.order_quantity == pytest.approx(0.0)


def test_inventory_policy_responds_to_higher_forecast():

    config = InventoryPolicyConfig()

    low_demand = calculate_inventory_decision(
        forecast_demand=20.0,
        current_stock=30.0,
        config=config,
    )

    high_demand = calculate_inventory_decision(
        forecast_demand=40.0,
        current_stock=30.0,
        config=config,
    )

    assert high_demand.reorder_point > low_demand.reorder_point
    assert high_demand.target_stock > low_demand.target_stock
    assert high_demand.order_quantity > low_demand.order_quantity