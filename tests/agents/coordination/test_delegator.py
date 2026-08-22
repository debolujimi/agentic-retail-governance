from __future__ import annotations

import pytest

from src.agents.coordination.delegator import ( # type: ignore
    Task,
    TaskDelegator,
)


def create_task(
    task_id: str = "TASK-001",
    task_type: str = "INVENTORY_REVIEW",
    source_agent: str = "inventory_agent",
    target_agent: str = "forecasting_agent",
    payload: dict | None = None,
    priority: str = "NORMAL",
) -> Task:
    return Task(
        task_id=task_id,
        task_type=task_type,
        source_agent=source_agent,
        target_agent=target_agent,
        payload=payload or {
            "sku": "SKU-001",
            "horizon": 7,
        },
        priority=priority,
    )


def test_task_can_be_created():
    task = create_task()

    assert isinstance(
        task,
        Task,
    )


def test_task_preserves_attributes():
    task = create_task()

    assert task.task_id == "TASK-001"
    assert task.task_type == "INVENTORY_REVIEW"
    assert task.source_agent == "inventory_agent"
    assert task.target_agent == "forecasting_agent"
    assert task.payload == {
        "sku": "SKU-001",
        "horizon": 7,
    }
    assert task.priority == "NORMAL"


def test_task_defaults_to_pending_status():
    task = create_task()

    assert task.status == "PENDING"


def test_task_rejects_empty_task_id():
    with pytest.raises(
        ValueError,
        match="task_id cannot be empty",
    ):
        create_task(task_id="")


def test_task_rejects_empty_task_type():
    with pytest.raises(
        ValueError,
        match="task_type cannot be empty",
    ):
        create_task(task_type="")


def test_task_rejects_empty_source_agent():
    with pytest.raises(
        ValueError,
        match="source_agent cannot be empty",
    ):
        create_task(source_agent="")


def test_task_rejects_empty_target_agent():
    with pytest.raises(
        ValueError,
        match="target_agent cannot be empty",
    ):
        create_task(target_agent="")


def test_task_rejects_invalid_priority():
    with pytest.raises(
        ValueError,
        match="Invalid task priority",
    ):
        create_task(priority="URGENTLY")


def test_task_accepts_high_priority():
    task = create_task(
        priority="HIGH",
    )

    assert task.priority == "HIGH"


def test_delegator_can_be_created():
    delegator = TaskDelegator()

    assert isinstance(
        delegator,
        TaskDelegator,
    )


def test_delegator_creates_task():
    delegator = TaskDelegator()

    task = delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    assert isinstance(
        task,
        Task,
    )

    assert task.task_id == "TASK-001"
    assert task.status == "PENDING"


def test_delegator_stores_created_task():
    delegator = TaskDelegator()

    task = delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    stored = delegator.get_task(
        "TASK-001",
    )

    assert stored == task


def test_delegator_retrieves_unknown_task_as_none():
    delegator = TaskDelegator()

    assert delegator.get_task(
        "UNKNOWN",
    ) is None


def test_delegator_rejects_duplicate_task_id():
    delegator = TaskDelegator()

    delegator.create_task(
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
        delegator.create_task(
            task_id="TASK-001",
            task_type="FORECAST",
            source_agent="inventory_agent",
            target_agent="forecasting_agent",
            payload={},
        )


def test_delegate_marks_task_as_delegated():
    delegator = TaskDelegator()

    task = delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    delegated = delegator.delegate(
        "TASK-001",
    )

    assert delegated.task_id == task.task_id
    assert delegated.status == "DELEGATED"


def test_delegate_unknown_task_raises_error():
    delegator = TaskDelegator()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        delegator.delegate(
            "UNKNOWN",
        )


def test_complete_marks_task_completed():
    delegator = TaskDelegator()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.delegate(
        "TASK-001",
    )

    completed = delegator.complete(
        "TASK-001",
        result={
            "decision": "ORDER",
        },
    )

    assert completed.status == "COMPLETED"
    assert completed.result == {
        "decision": "ORDER",
    }


def test_complete_unknown_task_raises_error():
    delegator = TaskDelegator()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        delegator.complete(
            "UNKNOWN",
            result={},
        )


def test_fail_marks_task_failed():
    delegator = TaskDelegator()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.delegate(
        "TASK-001",
    )

    failed = delegator.fail(
        "TASK-001",
        reason="Forecasting service unavailable.",
    )

    assert failed.status == "FAILED"
    assert (
        failed.error
        == "Forecasting service unavailable."
    )


def test_fail_unknown_task_raises_error():
    delegator = TaskDelegator()

    with pytest.raises(
        KeyError,
        match="Task not found",
    ):
        delegator.fail(
            "UNKNOWN",
            reason="Failure",
        )


def test_pending_tasks_returns_pending_and_delegated_tasks():
    delegator = TaskDelegator()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.create_task(
        task_id="TASK-002",
        task_type="FORECAST",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.create_task(
        task_id="TASK-003",
        task_type="PROCUREMENT",
        source_agent="inventory_agent",
        target_agent="procurement_agent",
        payload={},
    )

    delegator.delegate(
        "TASK-002",
    )

    delegator.complete(
        "TASK-003",
        result={
            "approved": True,
        },
    )

    pending = delegator.pending_tasks()

    assert len(pending) == 2

    assert {
        task.task_id
        for task in pending
    } == {
        "TASK-001",
        "TASK-002",
    }


def test_pending_tasks_are_returned_in_creation_order():
    delegator = TaskDelegator()

    for task_id in [
        "TASK-001",
        "TASK-002",
        "TASK-003",
    ]:
        delegator.create_task(
            task_id=task_id,
            task_type="INVENTORY_REVIEW",
            source_agent="inventory_agent",
            target_agent="forecasting_agent",
            payload={},
        )

    pending = delegator.pending_tasks()

    assert [
        task.task_id
        for task in pending
    ] == [
        "TASK-001",
        "TASK-002",
        "TASK-003",
    ]


def test_completed_task_is_not_pending():
    delegator = TaskDelegator()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.complete(
        "TASK-001",
        result={
            "decision": "NO_ACTION",
        },
    )

    assert delegator.pending_tasks() == []


def test_failed_task_is_not_pending():
    delegator = TaskDelegator()

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.fail(
        "TASK-001",
        reason="Task failed.",
    )

    assert delegator.pending_tasks() == []


def test_task_count_is_correct():
    delegator = TaskDelegator()

    assert delegator.size == 0

    delegator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    delegator.create_task(
        task_id="TASK-002",
        task_type="FORECAST",
        source_agent="inventory_agent",
        target_agent="forecasting_agent",
        payload={},
    )

    assert delegator.size == 2


def test_delegator_is_deterministic():
    first = TaskDelegator()
    second = TaskDelegator()

    for delegator in (
        first,
        second,
    ):
        delegator.create_task(
            task_id="TASK-001",
            task_type="INVENTORY_REVIEW",
            source_agent="inventory_agent",
            target_agent="forecasting_agent",
            payload={
                "sku": "SKU-001",
            },
        )

    assert first.get_task(
        "TASK-001",
    ) == second.get_task(
        "TASK-001",
    )
