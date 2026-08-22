from __future__ import annotations

import pytest

from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)


def test_inventory_snapshot_can_be_created():
    snapshot = InventorySnapshot(
        sku="SKU-001",
        current_stock=50.0,
        forecast_demand=40.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
    )

    assert snapshot.sku == "SKU-001"
    assert snapshot.current_stock == 50.0
    assert snapshot.forecast_demand == 40.0
    assert snapshot.lead_time_days == 5
    assert snapshot.safety_stock == 10.0
    assert snapshot.reorder_point == 30.0


def test_inventory_snapshot_validates_sku():
    with pytest.raises(
        ValueError,
        match="SKU cannot be empty",
    ):
        InventorySnapshot(
            sku="",
            current_stock=50.0,
            forecast_demand=40.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
        )


def test_inventory_snapshot_rejects_negative_stock():
    with pytest.raises(
        ValueError,
        match="Current stock cannot be negative",
    ):
        InventorySnapshot(
            sku="SKU-001",
            current_stock=-1.0,
            forecast_demand=40.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
        )


def test_inventory_snapshot_rejects_negative_forecast():
    with pytest.raises(
        ValueError,
        match="Forecast demand cannot be negative",
    ):
        InventorySnapshot(
            sku="SKU-001",
            current_stock=50.0,
            forecast_demand=-1.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
        )


def test_inventory_snapshot_rejects_invalid_lead_time():
    with pytest.raises(
        ValueError,
        match="Lead time cannot be negative",
    ):
        InventorySnapshot(
            sku="SKU-001",
            current_stock=50.0,
            forecast_demand=40.0,
            lead_time_days=-1,
            safety_stock=10.0,
            reorder_point=30.0,
        )


def test_inventory_snapshot_rejects_negative_safety_stock():
    with pytest.raises(
        ValueError,
        match="Safety stock cannot be negative",
    ):
        InventorySnapshot(
            sku="SKU-001",
            current_stock=50.0,
            forecast_demand=40.0,
            lead_time_days=5,
            safety_stock=-1.0,
            reorder_point=30.0,
        )


def test_inventory_snapshot_rejects_negative_reorder_point():
    with pytest.raises(
        ValueError,
        match="Reorder point cannot be negative",
    ):
        InventorySnapshot(
            sku="SKU-001",
            current_stock=50.0,
            forecast_demand=40.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=-1.0,
        )


def test_inventory_decision_can_be_created():
    decision = InventoryDecision(
        sku="SKU-001",
        decision="ORDER",
        recommended_quantity=25.0,
        urgency="HIGH",
        rationale="Projected inventory falls below reorder point.",
    )

    assert decision.sku == "SKU-001"
    assert decision.decision == "ORDER"
    assert decision.recommended_quantity == 25.0
    assert decision.urgency == "HIGH"
    assert (
        decision.rationale
        == "Projected inventory falls below reorder point."
    )


def test_inventory_decision_supports_no_action():
    decision = InventoryDecision(
        sku="SKU-001",
        decision="NO_ACTION",
        recommended_quantity=0.0,
        urgency="LOW",
        rationale="Inventory position is sufficient.",
    )

    assert decision.decision == "NO_ACTION"
    assert decision.recommended_quantity == 0.0


def test_inventory_decision_supports_monitor():
    decision = InventoryDecision(
        sku="SKU-001",
        decision="MONITOR",
        recommended_quantity=0.0,
        urgency="MEDIUM",
        rationale="Inventory is approaching the reorder point.",
    )

    assert decision.decision == "MONITOR"


def test_inventory_decision_rejects_invalid_decision():
    with pytest.raises(
        ValueError,
        match="Invalid inventory decision",
    ):
        InventoryDecision(
            sku="SKU-001",
            decision="BUY",
            recommended_quantity=10.0,
            urgency="HIGH",
            rationale="Invalid decision.",
        )


def test_inventory_decision_rejects_invalid_urgency():
    with pytest.raises(
        ValueError,
        match="Invalid urgency",
    ):
        InventoryDecision(
            sku="SKU-001",
            decision="ORDER",
            recommended_quantity=10.0,
            urgency="URGENT",
            rationale="Invalid urgency.",
        )


def test_inventory_decision_rejects_negative_quantity():
    with pytest.raises(
        ValueError,
        match="Recommended quantity cannot be negative",
    ):
        InventoryDecision(
            sku="SKU-001",
            decision="ORDER",
            recommended_quantity=-5.0,
            urgency="HIGH",
            rationale="Invalid quantity.",
        )


def test_inventory_decision_requires_rationale():
    with pytest.raises(
        ValueError,
        match="Rationale cannot be empty",
    ):
        InventoryDecision(
            sku="SKU-001",
            decision="ORDER",
            recommended_quantity=10.0,
            urgency="HIGH",
            rationale="",
        )