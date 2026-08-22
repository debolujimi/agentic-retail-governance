from __future__ import annotations

from typing import Any

from src.agents.coordination.bus import MessageBus
from src.agents.coordination.delegator import TaskDelegator
from src.agents.coordination.message import AgentMessage
from src.agents.coordination.registry import AgentRegistry
from src.agents.coordination.state import SharedState


class TaskExecutor:
    """
    Executes delegated tasks against registered agent implementations.

    TaskExecutor forms the execution boundary between the coordination
    layer and concrete agent implementations.

    Responsibilities
    ----------------
    1. Validate coordination-layer dependencies.
    2. Retrieve delegated tasks from TaskDelegator.
    3. Resolve the target agent implementation.
    4. Execute the target agent with the task payload.
    5. Record successful execution on the task.
    6. Record failed execution on the task.
    7. Persist execution outcomes in SharedState when supplied.
    8. Publish TASK_COMPLETED or TASK_FAILED messages.

    SharedState is optional for backward compatibility with the original
    coordination-layer API. New application stacks should provide it.
    """

    def __init__(
        self,
        delegator: TaskDelegator,
        registry: AgentRegistry,
        message_bus: MessageBus,
        agents: dict[str, Any],
        shared_state: SharedState | None = None,
    ) -> None:
        """
        Initialise the task executor.

        Parameters
        ----------
        delegator:
            Task lifecycle manager.

        registry:
            Registry containing metadata for available agents.

        message_bus:
            Message transport used for inter-agent communication.

        agents:
            Mapping of registered agent IDs to executable implementations.

        shared_state:
            Optional shared-state repository used to persist execution
            outcomes. It is optional to preserve compatibility with
            existing coordination-layer clients and unit tests.
        """

        if not isinstance(
            delegator,
            TaskDelegator,
        ):
            raise TypeError(
                "delegator must be a TaskDelegator."
            )

        if not isinstance(
            registry,
            AgentRegistry,
        ):
            raise TypeError(
                "registry must be an AgentRegistry."
            )

        if not isinstance(
            message_bus,
            MessageBus,
        ):
            raise TypeError(
                "message_bus must be a MessageBus."
            )

        if not isinstance(
            agents,
            dict,
        ):
            raise TypeError(
                "agents must be a dictionary."
            )

        if (
            shared_state is not None
            and not isinstance(
                shared_state,
                SharedState,
            )
        ):
            raise TypeError(
                "shared_state must be a SharedState."
            )

        self._delegator = delegator
        self._registry = registry
        self._message_bus = message_bus
        self._agents = agents
        self._shared_state = shared_state

    def execute(
        self,
        task_id: str,
    ):
        """
        Execute a delegated task.

        The task must exist and must already have DELEGATED status.

        Successful execution:

            delegated task
                -> target agent
                -> execution result
                -> COMPLETED task
                -> SharedState persistence
                -> TASK_COMPLETED message

        Failed execution:

            delegated task
                -> target agent
                -> execution exception
                -> FAILED task
                -> SharedState persistence
                -> TASK_FAILED message

        Parameters
        ----------
        task_id:
            Identifier of the task to execute.

        Returns
        -------
        Task
            Updated task.

        Raises
        ------
        KeyError
            If the task or target agent cannot be resolved.

        ValueError
            If the task has not been delegated.

        TypeError
            If the registered agent implementation does not expose
            an executable ``execute`` method.
        """

        task = self._delegator.get_task(
            task_id,
        )

        if task is None:
            raise KeyError(
                f"Task not found: {task_id}"
            )

        if task.status != "DELEGATED":
            raise ValueError(
                "Task must be delegated before execution."
            )

        target_agent_id = task.target_agent

        if not self._registry.contains(
            target_agent_id,
        ):
            raise KeyError(
                f"Agent not registered: {target_agent_id}"
            )

        agent = self._agents.get(
            target_agent_id,
        )

        if agent is None:
            raise KeyError(
                f"Agent implementation not found: "
                f"{target_agent_id}"
            )

        execute_method = getattr(
            agent,
            "execute",
            None,
        )

        if not callable(execute_method):
            raise TypeError(
                f"Agent implementation for "
                f"{target_agent_id} must provide an "
                f"execute method."
            )

        try:
            result = execute_method(
                task.payload,
            )

            completed_task = self._delegator.complete(
                task_id,
                result,
            )

            self._persist_success(
                completed_task,
            )

            self._publish_success(
                completed_task,
            )

            return completed_task

        except Exception as exc:
            failed_task = self._delegator.fail(
                task_id,
                str(exc),
            )

            self._persist_failure(
                failed_task,
            )

            self._publish_failure(
                failed_task,
            )

            return failed_task

    def _persist_success(
        self,
        task: Any,
    ) -> None:
        """
        Persist a successful execution outcome.

        The task itself remains the authoritative lifecycle record.
        SharedState stores a serialisable coordination snapshot.
        """

        if self._shared_state is None:
            return

        self._shared_state.set(
            task.task_id,
            {
                "status": "COMPLETED",
                "result": task.result,
            },
        )

    def _persist_failure(
        self,
        task: Any,
    ) -> None:
        """
        Persist a failed execution outcome.
        """

        if self._shared_state is None:
            return

        self._shared_state.set(
            task.task_id,
            {
                "status": "FAILED",
                "error": task.error,
            },
        )

    def _publish_success(
        self,
        task: Any,
    ) -> None:
        """
        Publish a successful task-completion message.
        """

        message = AgentMessage(
            sender=task.target_agent,
            recipient=task.source_agent,
            message_type="TASK_COMPLETED",
            payload={
                "task_id": task.task_id,
                "result": task.result,
            },
        )

        self._message_bus.publish(
            message,
        )

    def _publish_failure(
        self,
        task: Any,
    ) -> None:
        """
        Publish a task-failure message.
        """

        message = AgentMessage(
            sender=task.target_agent,
            recipient=task.source_agent,
            message_type="TASK_FAILED",
            payload={
                "task_id": task.task_id,
                "error": task.error,
            },
        )

        self._message_bus.publish(
            message,
        )