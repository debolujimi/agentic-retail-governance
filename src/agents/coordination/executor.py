from __future__ import annotations

from typing import Any

from src.agents.coordination.bus import MessageBus
from src.agents.coordination.delegator import TaskDelegator
from src.agents.coordination.message import AgentMessage
from src.agents.coordination.registry import AgentRegistry


class TaskExecutor:
    """
    Executes delegated tasks against registered agent implementations.

    TaskExecutor is responsible for the execution boundary between
    the coordination layer and concrete agent implementations.

    Responsibilities
    ----------------
    1. Validate coordination-layer dependencies.
    2. Retrieve delegated tasks from the TaskDelegator.
    3. Resolve the target agent implementation.
    4. Execute the target agent with the task payload.
    5. Record successful or failed execution on the task.
    6. Publish a corresponding coordination message.

    The executor itself does not perform agent discovery. Agent
    discovery and metadata are maintained by AgentRegistry, while
    concrete implementations are supplied through the ``agents``
    mapping.
    """

    def __init__(
        self,
        delegator: TaskDelegator,
        registry: AgentRegistry,
        message_bus: MessageBus,
        agents: dict[str, Any],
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
            Message transport used to publish execution outcomes.

        agents:
            Mapping of registered agent IDs to their concrete
            executable implementations.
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

        self._delegator = delegator
        self._registry = registry
        self._message_bus = message_bus
        self._agents = agents

    def execute(
        self,
        task_id: str,
    ):
        """
        Execute a delegated task.

        The task must exist and must already have DELEGATED status.

        Successful execution:
            - invokes the target agent
            - marks the task COMPLETED
            - stores the returned result
            - publishes TASK_COMPLETED

        Failed execution:
            - marks the task FAILED
            - stores the exception message
            - publishes TASK_FAILED

        Parameters
        ----------
        task_id:
            Identifier of the task to execute.

        Returns
        -------
        Task
            The updated task.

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

            self._publish_success(
                completed_task,
            )

            return completed_task

        except Exception as exc:
            failed_task = self._delegator.fail(
                task_id,
                str(exc),
            )

            self._publish_failure(
                failed_task,
            )

            return failed_task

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

