from __future__ import annotations

import pytest

from src.agents.inventory.actions import (
    InventoryAction,
    InventoryActionService,
)
from src.agents.inventory.models import InventoryDecision


def order_decision() -> InventoryDecision:
    return InventoryDecision(
        sku="SKU-001",
        decision="ORDER",
        recommended_quantity=100.0,
        urgency="HIGH",
        rationale="Stock is below the reorder point.",
    )


def monitor_decision() -> InventoryDecision:
    return InventoryDecision(
        sku="SKU-002",
        decision="MONITOR",
        recommended_quantity=0.0,
        urgency="MEDIUM",
        rationale="Stock is approaching the reorder threshold.",
    )


def no_action_decision() -> InventoryDecision:
    return InventoryDecision(
        sku="SKU-003",
        decision="NO_ACTION",
        recommended_quantity=0.0,
        urgency="LOW",
        rationale="Stock level is healthy.",
    )


def test_action_service_can_be_created():
    service = InventoryActionService()

    assert isinstance(
        service,
        InventoryActionService,
    )


def test_order_decision_creates_replenishment_action():
    service = InventoryActionService()

    action = service.create_action(
        order_decision()
    )

    assert isinstance(
        action,
        InventoryAction,
    )

    assert action.sku == "SKU-001"
    assert action.action == "CREATE_REPLENISHMENT_REQUEST"
    assert action.quantity == 100.0
    assert action.urgency == "HIGH"
    assert action.status == "PENDING_APPROVAL"


def test_monitor_decision_creates_monitor_action():
    service = InventoryActionService()

    action = service.create_action(
        monitor_decision()
    )

    assert action.sku == "SKU-002"
    assert action.action == "MONITOR_INVENTORY"
    assert action.quantity == 0.0
    assert action.urgency == "MEDIUM"
    assert action.status == "READY"


def test_no_action_decision_creates_no_action():
    service = InventoryActionService()

    action = service.create_action(
        no_action_decision()
    )

    assert action.sku == "SKU-003"
    assert action.action == "NO_ACTION"
    assert action.quantity == 0.0
    assert action.urgency == "LOW"
    assert action.status == "NOT_REQUIRED"


def test_action_service_rejects_invalid_decision():
    service = InventoryActionService()

    with pytest.raises(
        TypeError,
        match="InventoryDecision",
    ):
        service.create_action(None)


def test_order_action_requires_approval():
    service = InventoryActionService()

    action = service.create_action(
        order_decision()
    )

    assert action.status == "PENDING_APPROVAL"


def test_action_is_deterministic():
    service = InventoryActionService()

    decision = order_decision()

    first = service.create_action(decision)
    second = service.create_action(decision)

    assert first == second