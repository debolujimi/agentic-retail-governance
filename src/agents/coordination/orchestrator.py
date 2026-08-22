from __future__ import annotations

from src.agents.coordination.bus import MessageBus
from src.agents.coordination.delegator import (
    Task,
    TaskDelegator,
)
from src.agents.coordination.message import AgentMessage
from src.agents.coordination.state import SharedState


class CoordinationOrchestrator:
    """
    Application-level coordinator for the multi-agent system.

    The orchestrator coordinates task delegation, inter-agent
    messaging, task completion, failure handling, and shared state.

    It deliberately does not contain domain-specific reasoning.
    Individual agents remain responsible for their own decisions.
    """

    def __init__(
        self,
        message_bus: MessageBus,
        task_delegator: TaskDelegator,
        shared_state: SharedState,
    ) -> None:
        """
        Initialise the coordination orchestrator.

        Parameters
        ----------
        message_bus:
            Message transport used for inter-agent communication.

        task_delegator:
            Component responsible for task lifecycle management.

        shared_state:
            Shared coordination state repository.
        """

        if not isinstance(
            message_bus,
            MessageBus,
        ):
            raise TypeError(
                "message_bus must be a MessageBus."
            )

        if not isinstance(
            task_delegator,
            TaskDelegator,
        ):
            raise TypeError(
                "task_delegator must be a TaskDelegator."
            )

        if not isinstance(
            shared_state,
            SharedState,
        ):
            raise TypeError(
                "shared_state must be a SharedState."
            )

        self.message_bus = message_bus
        self.task_delegator = task_delegator
        self.shared_state = shared_state

    def create_task(
        self,
        task_id: str,
        task_type: str,
        source_agent: str,
        target_agent: str,
        payload: dict,
        priority: str = "NORMAL",
    ) -> Task:
        """
        Create and register a coordination task.
        """

        return self.task_delegator.create_task(
            task_id=task_id,
            task_type=task_type,
            source_agent=source_agent,
            target_agent=target_agent,
            payload=payload,
            priority=priority,
        )

    def delegate_task(
        self,
        task_id: str,
    ) -> Task:
        """
        Delegate a task and publish the corresponding
        inter-agent message.
        """

        task = self.task_delegator.delegate(
            task_id,
        )

        message = AgentMessage(
            sender=task.source_agent,
            recipient=task.target_agent,
            message_type="TASK_DELEGATED",
            payload={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "payload": task.payload,
            },
        )

        self.message_bus.publish(
            message,
        )

        return task

    def complete_task(
        self,
        task_id: str,
        result: dict,
    ) -> Task:
        """
        Mark a task as completed and persist its result
        in shared state.
        """

        task = self.task_delegator.complete(
            task_id,
            result=result,
        )

        self.shared_state.set(
            task.task_id,
            result,
        )

        return task

    def fail_task(
        self,
        task_id: str,
        reason: str,
    ) -> Task:
        """
        Mark a task as failed and persist the failure
        information in shared state.
        """

        task = self.task_delegator.fail(
            task_id,
            reason=reason,
        )

        self.shared_state.set(
            task.task_id,
            {
                "error": reason,
            },
        )

        return task

    def pending_tasks(self) -> list[Task]:
        """
        Return tasks that are still pending or delegated.
        """

        return self.task_delegator.pending_tasks()

    @property
    def task_count(self) -> int:
        """
        Return the total number of registered tasks.
        """

        return self.task_delegator.size

