from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Task:
    """
    Represents a unit of work delegated between agents.

    A Task is the coordination-layer representation of work that
    moves between agents in the agentic retail system.

    The task lifecycle is:

        PENDING
            ↓
        DELEGATED
            ↓
        COMPLETED

    or:

        PENDING / DELEGATED
            ↓
         FAILED
    """

    task_id: str
    task_type: str
    source_agent: str
    target_agent: str
    payload: dict[str, Any]
    priority: str = "NORMAL"
    status: str = "PENDING"
    result: dict[str, Any] | None = None
    error: str | None = None

    VALID_PRIORITIES = {
        "LOW",
        "NORMAL",
        "HIGH",
        "CRITICAL",
    }

    VALID_STATUSES = {
        "PENDING",
        "DELEGATED",
        "COMPLETED",
        "FAILED",
    }

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str):
            raise TypeError(
                "task_id must be a string."
            )

        if not self.task_id.strip():
            raise ValueError(
                "task_id cannot be empty."
            )

        if not isinstance(self.task_type, str):
            raise TypeError(
                "task_type must be a string."
            )

        if not self.task_type.strip():
            raise ValueError(
                "task_type cannot be empty."
            )

        if not isinstance(self.source_agent, str):
            raise TypeError(
                "source_agent must be a string."
            )

        if not self.source_agent.strip():
            raise ValueError(
                "source_agent cannot be empty."
            )

        if not isinstance(self.target_agent, str):
            raise TypeError(
                "target_agent must be a string."
            )

        if not self.target_agent.strip():
            raise ValueError(
                "target_agent cannot be empty."
            )

        if not isinstance(self.payload, dict):
            raise TypeError(
                "payload must be a dictionary."
            )

        if self.priority not in self.VALID_PRIORITIES:
            raise ValueError(
                f"Invalid task priority: {self.priority}"
            )

        if self.status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid task status: {self.status}"
            )


class TaskDelegator:
    """
    Coordinates the lifecycle of delegated agent tasks.

    The delegator is intentionally deterministic and in-memory at
    this stage. It does not execute the task itself and does not
    communicate with external systems.

    Later, this component can be connected to the message bus,
    shared-state repository, persistence layer, or an external
    workflow/orchestration engine.
    """

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def create_task(
        self,
        task_id: str,
        task_type: str,
        source_agent: str,
        target_agent: str,
        payload: dict[str, Any],
        priority: str = "NORMAL",
    ) -> Task:
        """
        Create and register a new task.

        Newly created tasks always begin in PENDING status.
        """

        if task_id in self._tasks:
            raise ValueError(
                f"Task already exists: {task_id}"
            )

        task = Task(
            task_id=task_id,
            task_type=task_type,
            source_agent=source_agent,
            target_agent=target_agent,
            payload=payload,
            priority=priority,
            status="PENDING",
        )

        self._tasks[task_id] = task

        return task

    def get_task(
        self,
        task_id: str,
    ) -> Task | None:
        """
        Retrieve a task by its identifier.

        Returns None when the task does not exist.
        """

        return self._tasks.get(task_id)

    def delegate(
        self,
        task_id: str,
    ) -> Task:
        """
        Mark a task as delegated.

        The task must already exist.
        """

        task = self._get_required_task(task_id)

        task.status = "DELEGATED"

        return task

    def complete(
        self,
        task_id: str,
        result: dict[str, Any],
    ) -> Task:
        """
        Mark a task as completed and attach its result.
        """

        task = self._get_required_task(task_id)

        if not isinstance(result, dict):
            raise TypeError(
                "result must be a dictionary."
            )

        task.status = "COMPLETED"
        task.result = result
        task.error = None

        return task

    def fail(
        self,
        task_id: str,
        reason: str,
    ) -> Task:
        """
        Mark a task as failed and record the failure reason.
        """

        task = self._get_required_task(task_id)

        if not isinstance(reason, str):
            raise TypeError(
                "reason must be a string."
            )

        if not reason.strip():
            raise ValueError(
                "reason cannot be empty."
            )

        task.status = "FAILED"
        task.error = reason
        task.result = None

        return task

    def pending_tasks(self) -> list[Task]:
        """
        Return all tasks that are still active.

        Both PENDING and DELEGATED tasks are considered active.
        Dictionary insertion order preserves creation order.
        """

        return [
            task
            for task in self._tasks.values()
            if task.status in {
                "PENDING",
                "DELEGATED",
            }
        ]

    @property
    def size(self) -> int:
        """
        Return the total number of registered tasks.
        """

        return len(self._tasks)

    def _get_required_task(
        self,
        task_id: str,
    ) -> Task:
        """
        Retrieve an existing task or raise a consistent error.
        """

        task = self._tasks.get(task_id)

        if task is None:
            raise KeyError(
                f"Task not found: {task_id}"
            )

        return task