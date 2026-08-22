from __future__ import annotations

import pytest

from src.agents.coordination.bus import MessageBus
from src.agents.coordination.delegator import Task, TaskDelegator
from src.agents.coordination.message import AgentMessage
from src.agents.coordination.orchestrator import CoordinationOrchestrator  # type: ignore[import-not-found]
from src.agents.coordination.state import SharedState


def create_orchestrator() -> CoordinationOrchestrator:
    return CoordinationOrchestrator(
        message_bus=MessageBus(),
        task_delegator=TaskDelegator(),
        shared_state=SharedState(),
    )


def test_orchestrator_can_be_created():
    orchestrator = create_orchestrator()

    assert isinstance(
        orchestrator,
        CoordinationOrchestrator,
    )


def test_orchestrator_requires_message_bus():
    with pytest.raises(
        TypeError,
        match="MessageBus",
    ):
        CoordinationOrchestrator(
            message_bus=None,
            task_delegator=TaskDelegator(),
            shared_state=SharedState(),
        )


def test_orchestrator_requires_task_delegator():
    with pytest.raises(
        TypeError,
        match="TaskDelegator",
    ):
        CoordinationOrchestrator(
            message_bus=MessageBus(),
            task_delegator=None,
            shared_state=SharedState(),
        )


def test_orchestrator_requires_shared_state():
    with pytest.raises(
        TypeError,
        match="SharedState",
    ):
        CoordinationOrchestrator(
            message_bus=MessageBus(),
            task_delegator=TaskDelegator(),
            shared_state=None,
        )


def test_create_task_returns_task():
    orchestrator = create_orchestrator()

    task = orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
            "horizon": 7,
        },
    )

    assert isinstance(
        task,
        Task,
    )

    assert task.task_id == "TASK-001"
    assert task.status == "PENDING"


def test_create_task_registers_task_with_delegator():
    orchestrator = create_orchestrator()

    task = orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    stored = orchestrator.task_delegator.get_task(
        "TASK-001",
    )

    assert stored == task


def test_create_task_rejects_duplicate_task():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    with pytest.raises(
        ValueError,
        match="Task already exists",
    ):
        orchestrator.create_task(
            task_id="TASK-001",
            task_type="FORECAST",
            source_agent="inventory_agent",
            target_agent="forecasting_agent",
            payload={},
        )


def test_delegate_task_changes_status():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    task = orchestrator.delegate_task(
        "TASK-001",
    )

    assert task.status == "DELEGATED"


def test_delegate_task_publishes_message():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    messages = orchestrator.message_bus.messages

    assert len(messages) == 1

    message = messages[0]

    assert isinstance(
        message,
        AgentMessage,
    )

    assert message.sender == "inventory_agent"
    assert message.recipient == "forecasting_agent"


def test_delegate_message_contains_task_information():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    message = orchestrator.message_bus.messages[0]

    assert message.payload["task_id"] == "TASK-001"
    assert message.payload["task_type"] == "INVENTORY_REVIEW"
    assert message.payload["payload"] == {
        "sku": "SKU-001",
    }


def test_delegate_unknown_task_raises_error():
    orchestrator = create_orchestrator()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        orchestrator.delegate_task(
            "UNKNOWN",
        )


def test_complete_task_updates_task():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    task = orchestrator.complete_task(
        "TASK-001",
        result={
            "forecast": 125.0,
        },
    )

    assert task.status == "COMPLETED"
    assert task.result == {
        "forecast": 125.0,
    }


def test_complete_task_updates_shared_state():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    orchestrator.complete_task(
        "TASK-001",
        result={
            "forecast": 125.0,
        },
    )

    state = orchestrator.shared_state

    assert (
        state.get(
            "TASK-001",
        )
        == {
            "forecast": 125.0,
        }
    )


def test_complete_unknown_task_raises_error():
    orchestrator = create_orchestrator()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        orchestrator.complete_task(
            "UNKNOWN",
            result={},
        )


def test_fail_task_updates_task():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    task = orchestrator.fail_task(
        "TASK-001",
        reason="Forecasting service unavailable.",
    )

    assert task.status == "FAILED"
    assert (
        task.error
        == "Forecasting service unavailable."
    )


def test_fail_task_updates_shared_state():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    orchestrator.fail_task(
        "TASK-001",
        reason="Forecasting service unavailable.",
    )

    state = orchestrator.shared_state

    assert (
        state.get(
            "TASK-001",
        )
        == {
            "error": "Forecasting service unavailable.",
        }
    )


def test_fail_unknown_task_raises_error():
    orchestrator = create_orchestrator()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        orchestrator.fail_task(
            "UNKNOWN",
            reason="Failure.",
        )


def test_pending_tasks_returns_active_tasks():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.create_task(
        task_id="TASK-002",
        task_type="FORECAST",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.create_task(
        task_id="TASK-003",
        task_type="PROCUREMENT",
        source_agent="inventory_agent",
        target_agent="procurement_agent",
        payload={},
    )

    orchestrator.delegate_task(
        "TASK-002",
    )

    orchestrator.complete_task(
        "TASK-003",
        result={
            "approved": True,
        },
    )

    pending = orchestrator.pending_tasks()

    assert {
        task.task_id
        for task in pending
    } == {
        "TASK-001",
        "TASK-002",
    }


def test_end_to_end_successful_coordination():
    orchestrator = create_orchestrator()

    task = orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
            "horizon": 7,
        },
        priority="HIGH",
    )

    assert task.status == "PENDING"

    delegated = orchestrator.delegate_task(
        "TASK-001",
    )

    assert delegated.status == "DELEGATED"

    result = {
        "forecast_demand": 145.0,
        "confidence": 0.91,
    }

    completed = orchestrator.complete_task(
        "TASK-001",
        result=result,
    )

    assert completed.status == "COMPLETED"
    assert completed.result == result

    assert (
        orchestrator.shared_state.get(
            "TASK-001",
        )
        == result
    )

    assert orchestrator.pending_tasks() == []


def test_end_to_end_failed_coordination():
    orchestrator = create_orchestrator()

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    failed = orchestrator.fail_task(
        "TASK-001",
        reason="Target agent unavailable.",
    )

    assert failed.status == "FAILED"

    assert (
        orchestrator.shared_state.get(
            "TASK-001",
        )
        == {
            "error": "Target agent unavailable.",
        }
    )

    assert orchestrator.pending_tasks() == []


def test_multiple_tasks_preserve_creation_order():
    orchestrator = create_orchestrator()

    for task_id in (
        "TASK-001",
        "TASK-002",
        "TASK-003",
    ):
        orchestrator.create_task(
            task_id=task_id,
            task_type="INVENTORY_REVIEW",
            source_agent="inventory_agent",
            target_agent="forecasting_agent",
            payload={},
        )

    pending = orchestrator.pending_tasks()

    assert [
        task.task_id
        for task in pending
    ] == [
        "TASK-001",
        "TASK-002",
        "TASK-003",
    ]


def test_task_count_is_available_through_orchestrator():
    orchestrator = create_orchestrator()

    assert orchestrator.task_count == 0

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    orchestrator.create_task(
        task_id="TASK-002",
        task_type="FORECAST",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    assert orchestrator.task_count == 2


def test_orchestrator_is_deterministic():
    first = create_orchestrator()
    second = create_orchestrator()

    for orchestrator in (
        first,
        second,
    ):
        orchestrator.create_task(
            task_id="TASK-001",
            task_type="INVENTORY_REVIEW",
            source_agent="inventory_agent",
            target_agent="forecasting_agent",
            payload={
                "sku": "SKU-001",
            },
        )

        orchestrator.delegate_task(
            "TASK-001",
        )

        orchestrator.complete_task(
            "TASK-001",
            result={
                "forecast": 100.0,
            },
        )

    assert (
        first.task_delegator.get_task(
            "TASK-001",
        )
        == second.task_delegator.get_task(
            "TASK-001",
        )
    )

    assert (
        first.shared_state.get(
            "TASK-001",
        )
        == second.shared_state.get(
            "TASK-001",
        )
    )

