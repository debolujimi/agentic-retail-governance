from __future__ import annotations

import pytest

from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)
from src.agents.inventory.policy import InventoryDecisionPolicy
from src.agents.inventory.service import InventoryService  # type: ignore[reportMissingImports]

def sample_inventory() -> InventorySnapshot:
    return InventorySnapshot(
        sku="SKU-001",
        current_stock=20.0,
        forecast_demand=80.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
    )

def test_service_can_be_created():
    service = InventoryService()
    assert isinstance(service, InventoryService)

def test_service_uses_default_policy():
    service = InventoryService()
    assert isinstance(service.policy, InventoryDecisionPolicy)

def test_service_accepts_custom_policy():
    policy = InventoryDecisionPolicy(monitor_threshold=1.50)
    service = InventoryService(policy=policy)
    assert service.policy is policy

def test_service_returns_inventory_decision():
    service = InventoryService()
    result = service.evaluate(sample_inventory())
    assert isinstance(result, InventoryDecision)

def test_service_delegates_to_policy():
    policy = InventoryDecisionPolicy()
    service = InventoryService(policy=policy)
    inventory = sample_inventory()
    result = service.evaluate(inventory)
    expected = policy.evaluate(inventory)
    assert result == expected

def test_service_returns_order_decision():
    service = InventoryService()
    result = service.evaluate(sample_inventory())
    assert result.decision == "ORDER"
    assert result.urgency == "HIGH"
    assert result.sku == "SKU-001"

def test_service_rejects_invalid_inventory():
    service = InventoryService()
    with pytest.raises(TypeError, match="InventorySnapshot"):
        service.evaluate(None)

def test_service_rejects_invalid_policy():
    with pytest.raises(
        TypeError,
        match="InventoryDecisionPolicy",
    ):
        InventoryService(
            policy="invalid",
        )

def test_service_is_deterministic():
    service = InventoryService()
    inventory = sample_inventory()
    first = service.evaluate(inventory)
    second = service.evaluate(inventory)
    assert first == second
