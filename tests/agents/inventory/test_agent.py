from __future__ import annotations

import pytest

from src.agents.inventory.agent import InventoryAgent # type: ignore
from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)
from src.agents.inventory.service import InventoryService


def sample_inventory() -> InventorySnapshot:
    return InventorySnapshot(
        sku="SKU-001",
        current_stock=20.0,
        forecast_demand=80.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
    )


def test_agent_can_be_created():
    agent = InventoryAgent()

    assert isinstance(agent, InventoryAgent)


def test_agent_uses_default_inventory_service():
    agent = InventoryAgent()

    assert isinstance(
        agent.inventory_service,
        InventoryService,
    )


def test_agent_accepts_custom_inventory_service():
    service = InventoryService()

    agent = InventoryAgent(
        inventory_service=service,
    )

    assert agent.inventory_service is service


def test_agent_returns_inventory_decision():
    agent = InventoryAgent()

    result = agent.run(
        sample_inventory(),
    )

    assert isinstance(
        result,
        InventoryDecision,
    )


def test_agent_produces_order_decision():
    agent = InventoryAgent()

    result = agent.run(
        sample_inventory(),
    )

    assert result.sku == "SKU-001"
    assert result.decision == "ORDER"
    assert result.urgency == "HIGH"


def test_agent_delegates_to_inventory_service():
    service = InventoryService()

    agent = InventoryAgent(
        inventory_service=service,
    )

    inventory = sample_inventory()

    result = agent.run(inventory)
    expected = service.evaluate(inventory)

    assert result == expected


def test_agent_rejects_invalid_inventory():
    agent = InventoryAgent()

    with pytest.raises(
        TypeError,
        match="InventorySnapshot",
    ):
        agent.run(None)


def test_agent_rejects_invalid_inventory_service():
    with pytest.raises(
        TypeError,
        match="InventoryService",
    ):
        InventoryAgent(
            inventory_service="invalid",
        )


def test_agent_is_deterministic():
    agent = InventoryAgent()

    inventory = sample_inventory()

    first = agent.run(inventory)
    second = agent.run(inventory)

    assert first == second