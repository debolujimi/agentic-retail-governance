from __future__ import annotations

import pytest

from src.agents.coordination.delegator import (
    Task,
    TaskDelegator,
)
from src.agents.coordination.executor import ( # type: ignore
    TaskExecutor,
)
from src.agents.coordination.message import (
    AgentMessage,
)
from src.agents.coordination.registry import (
    AgentRegistration,
    AgentRegistry,
)
from src.agents.coordination.bus import (
    MessageBus,
)


class MockAgent:
    """Deterministic agent used for executor tests."""

    def __init__(
        self,
        result: dict | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or {
            "decision": "NO_ACTION",
        }
        self.error = error
        self.received_payloads: list[dict] = []

    def execute(
        self,
        payload: dict,
    ) -> dict:
        self.received_payloads.append(
            payload.copy()
        )

        if self.error is not None:
            raise self.error

        return self.result


def create_task(
    task_id: str = "TASK-001",
    target_agent: str = "inventory_agent",
    payload: dict | None = None,
) -> Task:
    return Task(
        task_id=task_id,
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent=target_agent,
        payload=payload
        or {
            "sku": "SKU-001",
        },
    )


def create_executor(
    agent: MockAgent | None = None,
) -> tuple[
    TaskExecutor,
    TaskDelegator,
    AgentRegistry,
    MessageBus,
    MockAgent,
]:
    delegator = TaskDelegator()
    registry = AgentRegistry()
    message_bus = MessageBus()

    mock_agent = agent or MockAgent()

    registry.register(
        AgentRegistration(
            agent_id="inventory_agent",
            capabilities=[
                "INVENTORY_REVIEW",
            ],
        )
    )

    executor = TaskExecutor(
        delegator=delegator,
        registry=registry,
        message_bus=message_bus,
        agents={
            "inventory_agent": mock_agent,
        },
    )

    return (
        executor,
        delegator,
        registry,
        message_bus,
        mock_agent,
    )


def test_executor_can_be_created():
    (
        executor,
        _,
        _,
        _,
        _,
    ) = create_executor()

    assert isinstance(
        executor,
        TaskExecutor,
    )


def test_executor_rejects_invalid_delegator():
    with pytest.raises(
        TypeError,
        match="TaskDelegator",
    ):
        TaskExecutor(
            delegator=None,
            registry=AgentRegistry(),
            message_bus=MessageBus(),
            agents={},
        )


def test_executor_rejects_invalid_registry():
    with pytest.raises(
        TypeError,
        match="AgentRegistry",
    ):
        TaskExecutor(
            delegator=TaskDelegator(),
            registry=None,
            message_bus=MessageBus(),
            agents={},
        )


def test_executor_rejects_invalid_message_bus():
    with pytest.raises(
        TypeError,
        match="MessageBus",
    ):
        TaskExecutor(
            delegator=TaskDelegator(),
            registry=AgentRegistry(),
            message_bus=None,
            agents={},
        )


def test_executor_rejects_invalid_agent_mapping():
    with pytest.raises(
        TypeError,
        match="agents must be a dictionary",
    ):
        TaskExecutor(
            delegator=TaskDelegator(),
            registry=AgentRegistry(),
            message_bus=MessageBus(),
            agents=None,
        )


def test_execute_task_calls_target_agent():
    (
        executor,
        delegator,
        _,
        _,
        agent,
    ) = create_executor()

    task = delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        task.task_id,
    )

    executor.execute(
        task.task_id,
    )

    assert agent.received_payloads == [
        {
            "sku": "SKU-001",
        }
    ]


def test_execute_returns_completed_task():
    (
        executor,
        delegator,
        _,
        _,
        _,
    ) = create_executor()

    task = delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        task.task_id,
    )

    completed = executor.execute(
        task.task_id,
    )

    assert completed.task_id == "TASK-001"
    assert completed.status == "COMPLETED"
    assert completed.result == {
        "decision": "NO_ACTION",
    }


def test_execute_stores_agent_result():
    agent = MockAgent(
        result={
            "decision": "ORDER",
            "quantity": 100,
        }
    )

    (
        executor,
        delegator,
        _,
        _,
        _,
    ) = create_executor(
        agent=agent,
    )

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        "TASK-001",
    )

    result = executor.execute(
        "TASK-001",
    )

    assert result.result == {
        "decision": "ORDER",
        "quantity": 100,
    }


def test_execute_publishes_success_message():
    (
        executor,
        delegator,
        _,
        message_bus,
        _,
    ) = create_executor()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        "TASK-001",
    )

    executor.execute(
        "TASK-001",
    )

    assert message_bus.pending_count() == 1

    message = message_bus.peek()

    assert isinstance(
        message,
        AgentMessage,
    )

    assert message.sender == "inventory_agent"
    assert message.recipient == "orchestrator"
    assert message.message_type == "TASK_COMPLETED"


def test_execute_success_message_contains_result():
    (
        executor,
        delegator,
        _,
        message_bus,
        _,
    ) = create_executor()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        "TASK-001",
    )

    executor.execute(
        "TASK-001",
    )

    message = message_bus.peek()

    assert message is not None
    assert message.payload["task_id"] == "TASK-001"
    assert message.payload["result"] == {
        "decision": "NO_ACTION",
    }


def test_execute_failed_agent_marks_task_failed():
    agent = MockAgent(
        error=RuntimeError(
            "Agent execution failed."
        )
    )

    (
        executor,
        delegator,
        _,
        _,
        _,
    ) = create_executor(
        agent=agent,
    )

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        "TASK-001",
    )

    failed = executor.execute(
        "TASK-001",
    )

    assert failed.status == "FAILED"
    assert failed.error == (
        "Agent execution failed."
    )


def test_execute_failed_agent_publishes_failure_message():
    agent = MockAgent(
        error=RuntimeError(
            "Agent execution failed."
        )
    )


    (
        executor,
        delegator,
        _,
        message_bus,
        _,
    ) = create_executor(
        agent=agent,
    )

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        "TASK-001",
    )

    executor.execute(
        "TASK-001",
    )

    assert message_bus.pending_count() == 1

    message = message_bus.peek()

    assert message is not None
    assert message.sender == "inventory_agent"
    assert message.recipient == "orchestrator"
    assert message.message_type == "TASK_FAILED"


def test_execute_failure_message_contains_error():
    agent = MockAgent(
        error=RuntimeError(
            "Forecasting service unavailable."
        )
    )

    (
        executor,
        delegator,
        _,
        message_bus,
        _,
    ) = create_executor(
        agent=agent,
    )

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegator.delegate(
        "TASK-001",
    )

    executor.execute(
        "TASK-001",
    )

    message = message_bus.peek()

    assert message is not None
    assert message.payload["task_id"] == "TASK-001"
    assert message.payload["error"] == (
        "Forecasting service unavailable."
    )


def test_execute_unknown_task_raises_key_error():
    (
        executor,
        _,
        _,
        _,
        _,
    ) = create_executor()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        executor.execute(
            "UNKNOWN",
        )


def test_execute_pending_task_requires_delegation():
    (
        executor,
        delegator,
        _,
        _,
        _,
    ) = create_executor()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={},
    )

    with pytest.raises(
        ValueError,
        match="Task must be delegated",
    ):
        executor.execute(
            "TASK-001",
        )


def test_execute_unknown_agent_raises_key_error():
    (
        executor,
        delegator,
        _,
        _,
        _,
    ) = create_executor()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="unknown_agent",
        payload={},
    )

    delegator.delegate(
        "TASK-001",
    )

    with pytest.raises(
        KeyError,
        match="Agent not registered",
    ):
        executor.execute(
            "TASK-001",
        )


def test_execute_requires_registered_agent_implementation():
    delegator = TaskDelegator()
    registry = AgentRegistry()
    message_bus = MessageBus()

    registry.register(
        AgentRegistration(
            agent_id="inventory_agent",
            capabilities=[
                "INVENTORY_REVIEW",
            ],
        )
    )

    executor = TaskExecutor(
        delegator=delegator,
        registry=registry,
        message_bus=message_bus,
        agents={},
    )

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={},
    )

    delegator.delegate(
        "TASK-001",
    )

    with pytest.raises(
        KeyError,
        match="Agent implementation not found",
    ):
        executor.execute(
            "TASK-001",
        )


def test_execute_rejects_agent_without_execute_method():
    delegator = TaskDelegator()
    registry = AgentRegistry()
    message_bus = MessageBus()

    registry.register(
        AgentRegistration(
            agent_id="inventory_agent",
            capabilities=[
                "INVENTORY_REVIEW",
            ],
        )
    )

    executor = TaskExecutor(
        delegator=delegator,
        registry=registry,
        message_bus=message_bus,
        agents={
            "inventory_agent": object(),
        },
    )

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={},
    )

    delegator.delegate(
        "TASK-001",
    )

    with pytest.raises(
        TypeError,
        match="execute",
    ):
        executor.execute(
            "TASK-001",
        )


def test_execute_is_deterministic():
    first_agent = MockAgent(
        result={
            "decision": "ORDER",
        }
    )

    second_agent = MockAgent(
        result={
            "decision": "ORDER",
        }
    )

    (
        first_executor,
        first_delegator,
        _,
        _,
        _,
    ) = create_executor(
        agent=first_agent,
    )

    (
        second_executor,
        second_delegator,
        _,
        _,
        _,
    ) = create_executor(
        agent=second_agent,
    )

    for delegator in (
        first_delegator,
        second_delegator,
    ):
        delegator.create_task(
            task_id="TASK-001",
            task_type="INVENTORY_REVIEW",
            source_agent="orchestrator",
            target_agent="inventory_agent",
            payload={
                "sku": "SKU-001",
            },
        )

        delegator.delegate(
            "TASK-001",
        )

    first_result = first_executor.execute(
        "TASK-001",
    )

    second_result = second_executor.execute(
        "TASK-001",
    )

    assert first_result == second_result
