from __future__ import annotations

import pytest

from src.agents.coordination.registry import ( # type: ignore
    AgentRegistration,
    AgentRegistry,
)


def create_registration(
    agent_id: str = "inventory_agent",
    capabilities: list[str] | None = None,
) -> AgentRegistration:
    return AgentRegistration(
        agent_id=agent_id,
        capabilities=capabilities
        or [
            "INVENTORY_REVIEW",
            "REPLENISHMENT",
        ],
    )


def test_agent_registration_can_be_created():
    registration = create_registration()

    assert isinstance(
        registration,
        AgentRegistration,
    )


def test_agent_registration_preserves_attributes():
    registration = create_registration()

    assert registration.agent_id == "inventory_agent"
    assert registration.capabilities == [
        "INVENTORY_REVIEW",
        "REPLENISHMENT",
    ]


def test_agent_registration_rejects_empty_agent_id():
    with pytest.raises(
        ValueError,
        match="agent_id cannot be empty",
    ):
        create_registration(
            agent_id="",
        )


def test_agent_registration_rejects_whitespace_agent_id():
    with pytest.raises(
        ValueError,
        match="agent_id cannot be empty",
    ):
        create_registration(
            agent_id="   ",
        )


def test_agent_registration_rejects_empty_capability():
    with pytest.raises(
        ValueError,
        match="capability cannot be empty",
    ):
        AgentRegistration(
            agent_id="inventory_agent",
            capabilities=["INVENTORY_REVIEW", ""],
        )


def test_agent_registration_removes_duplicate_capabilities():
    registration = AgentRegistration(
        agent_id="inventory_agent",
        capabilities=[
            "INVENTORY_REVIEW",
            "INVENTORY_REVIEW",
            "REPLENISHMENT",
        ],
    )

    assert registration.capabilities == [
        "INVENTORY_REVIEW",
        "REPLENISHMENT",
    ]


def test_registry_can_be_created():
    registry = AgentRegistry()

    assert isinstance(
        registry,
        AgentRegistry,
    )


def test_registry_registers_agent():
    registry = AgentRegistry()

    registration = create_registration()

    registry.register(
        registration,
    )

    assert registry.get(
        "inventory_agent",
    ) == registration


def test_registry_rejects_invalid_registration():
    registry = AgentRegistry()

    with pytest.raises(
        TypeError,
        match="AgentRegistration",
    ):
        registry.register(None)


def test_registry_rejects_duplicate_agent():
    registry = AgentRegistry()

    registry.register(
        create_registration(),
    )

    with pytest.raises(
        ValueError,
        match="Agent already registered",
    ):
        registry.register(
            create_registration(),
        )


def test_registry_returns_none_for_unknown_agent():
    registry = AgentRegistry()

    assert registry.get(
        "unknown_agent",
    ) is None


def test_registry_contains_registered_agent():
    registry = AgentRegistry()

    registry.register(
        create_registration(),
    )

    assert registry.contains(
        "inventory_agent",
    ) is True


def test_registry_does_not_contain_unknown_agent():
    registry = AgentRegistry()

    assert registry.contains(
        "unknown_agent",
    ) is False


def test_registry_finds_agents_by_capability():
    registry = AgentRegistry()

    registry.register(
        create_registration(
            agent_id="inventory_agent",
            capabilities=[
                "INVENTORY_REVIEW",
                "REPLENISHMENT",
            ],
        ),
    )

    registry.register(
        create_registration(
            agent_id="forecasting_agent",
            capabilities=[
                "FORECAST",
            ],
        ),
    )

    result = registry.find_by_capability(
        "INVENTORY_REVIEW",
    )

    assert result == [
        "inventory_agent",
    ]


def test_registry_finds_multiple_agents_by_capability():
    registry = AgentRegistry()

    registry.register(
        create_registration(
            agent_id="inventory_agent",
            capabilities=[
                "FORECAST",
            ],
        ),
    )

    registry.register(
        create_registration(
            agent_id="forecasting_agent",
            capabilities=[
                "FORECAST",
            ],
        ),
    )

    result = registry.find_by_capability(
        "FORECAST",
    )

    assert result == [
        "inventory_agent",
        "forecasting_agent",
    ]


def test_registry_returns_empty_list_for_unknown_capability():
    registry = AgentRegistry()

    registry.register(
        create_registration(),
    )

    assert registry.find_by_capability(
        "UNKNOWN",
    ) == []


def test_registry_rejects_empty_capability_lookup():
    registry = AgentRegistry()

    with pytest.raises(
        ValueError,
        match="capability cannot be empty",
    ):
        registry.find_by_capability("")


def test_registry_lists_agents_in_registration_order():
    registry = AgentRegistry()

    registry.register(
        create_registration(
            agent_id="inventory_agent",
        ),
    )

    registry.register(
        create_registration(
            agent_id="forecasting_agent",
            capabilities=["FORECAST"],
        ),
    )

    registry.register(
        create_registration(
            agent_id="procurement_agent",
            capabilities=["PROCUREMENT"],
        ),
    )

    assert registry.agent_ids() == [
        "inventory_agent",
        "forecasting_agent",
        "procurement_agent",
    ]


def test_registry_size_is_correct():
    registry = AgentRegistry()

    assert registry.size == 0

    registry.register(
        create_registration(),
    )

    registry.register(
        create_registration(
            agent_id="forecasting_agent",
            capabilities=["FORECAST"],
        ),
    )

    assert registry.size == 2


def test_registry_unregisters_agent():
    registry = AgentRegistry()

    registry.register(
        create_registration(),
    )

    removed = registry.unregister(
        "inventory_agent",
    )

    assert removed == create_registration()
    assert registry.get("inventory_agent") is None
    assert registry.size == 0


def test_unregister_unknown_agent_raises_error():
    registry = AgentRegistry()

    with pytest.raises(
        KeyError,
        match="Agent not found",
    ):
        registry.unregister(
            "unknown_agent",
        )


def test_registry_is_deterministic():
    first = AgentRegistry()
    second = AgentRegistry()

    registration = create_registration()

    first.register(registration)
    second.register(registration)

    assert first.get(
        "inventory_agent",
    ) == second.get(
        "inventory_agent",
    )

    assert first.agent_ids() == second.agent_ids()

