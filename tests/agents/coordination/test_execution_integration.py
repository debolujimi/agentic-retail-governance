from __future__ import annotations

from src.agents.coordination.bus import MessageBus
from src.agents.coordination.delegator import TaskDelegator
from src.agents.coordination.executor import TaskExecutor
from src.agents.coordination.message import AgentMessage
from src.agents.coordination.orchestrator import (
    CoordinationOrchestrator,
)
from src.agents.coordination.registry import (
    AgentRegistration,
    AgentRegistry,
)
from src.agents.coordination.state import SharedState


class MockInventoryAgent:
    """Deterministic inventory agent for integration tests."""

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


def create_coordination_stack(
    agent: MockInventoryAgent | None = None,
) -> tuple[
    CoordinationOrchestrator,
    TaskExecutor,
    MockInventoryAgent,
]:
    message_bus = MessageBus()
    delegator = TaskDelegator()
    registry = AgentRegistry()
    shared_state = SharedState()

    inventory_agent = (
        agent
        or MockInventoryAgent()
    )

    registry.register(
        AgentRegistration(
            agent_id="inventory_agent",
            capabilities=[
                "INVENTORY_REVIEW",
            ],
        )
    )

    orchestrator = CoordinationOrchestrator(
        message_bus=message_bus,
        task_delegator=delegator,
        shared_state=shared_state,
    )

    executor = TaskExecutor(
        delegator=delegator,
        registry=registry,
        message_bus=message_bus,
        agents={
            "inventory_agent": inventory_agent,
        },
    )

    return (
        orchestrator,
        executor,
        inventory_agent,
    )


def test_end_to_end_execution_success():
    (
        orchestrator,
        executor,
        agent,
    ) = create_coordination_stack(
        agent=MockInventoryAgent(
            result={
                "decision": "ORDER",
                "quantity": 100,
            }
        )
    )

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    completed = executor.execute(
        "TASK-001",
    )

    assert completed.status == "COMPLETED"

    assert completed.result == {
        "decision": "ORDER",
        "quantity": 100,
    }

    assert agent.received_payloads == [
        {
            "sku": "SKU-001",
        }
    ]


def test_end_to_end_execution_failure():
    (
        orchestrator,
        executor,
        agent,
    ) = create_coordination_stack(
        agent=MockInventoryAgent(
            error=RuntimeError(
                "Inventory service unavailable."
            )
        )
    )

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    failed = executor.execute(
        "TASK-001",
    )

    assert failed.status == "FAILED"

    assert failed.error == (
        "Inventory service unavailable."
    )

    assert agent.received_payloads == [
        {
            "sku": "SKU-001",
        }
    ]


def test_successful_execution_publishes_completion_message():
    (
        orchestrator,
        executor,
        _,
    ) = create_coordination_stack(
        agent=MockInventoryAgent(
            result={
                "decision": "ORDER",
                "quantity": 50,
            }
        )
    )

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    executor.execute(
        "TASK-001",
    )

    messages = (
        orchestrator.message_bus.messages
    )

    assert len(messages) == 2

    completion = messages[1]

    assert isinstance(
        completion,
        AgentMessage,
    )

    assert completion.sender == (
        "inventory_agent"
    )

    assert completion.recipient == (
        "orchestrator"
    )

    assert completion.message_type == (
        "TASK_COMPLETED"
    )

    assert completion.payload == {
        "task_id": "TASK-001",
        "result": {
            "decision": "ORDER",
            "quantity": 50,
        },
    }


def test_failed_execution_publishes_failure_message():
    (
        orchestrator,
        executor,
        _,
    ) = create_coordination_stack(
        agent=MockInventoryAgent(
            error=RuntimeError(
                "Inventory service unavailable."
            )
        )
    )

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    executor.execute(
        "TASK-001",
    )

    messages = (
        orchestrator.message_bus.messages
    )

    assert len(messages) == 2

    failure = messages[1]

    assert isinstance(
        failure,
        AgentMessage,
    )

    assert failure.sender == (
        "inventory_agent"
    )

    assert failure.recipient == (
        "orchestrator"
    )

    assert failure.message_type == (
        "TASK_FAILED"
    )

    assert failure.payload == {
        "task_id": "TASK-001",
        "error": (
            "Inventory service unavailable."
        ),
    }


def test_orchestrator_shared_state_can_record_execution_result():
    (
        orchestrator,
        executor,
        _,
    ) = create_coordination_stack(
        agent=MockInventoryAgent(
            result={
                "decision": "ORDER",
                "quantity": 100,
            }
        )
    )

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    completed = executor.execute(
        "TASK-001",
    )

    orchestrator.complete_task(
        completed.task_id,
        completed.result,
    )

    assert (
        orchestrator.shared_state.get(
            "TASK-001",
        )
        == {
            "decision": "ORDER",
            "quantity": 100,
        }
    )


def test_failed_execution_can_be_recorded_in_shared_state():
    (
        orchestrator,
        executor,
        _,
    ) = create_coordination_stack(
        agent=MockInventoryAgent(
            error=RuntimeError(
                "Inventory service unavailable."
            )
        )
    )

    orchestrator.create_task(
        task_id="TASK-001",
        task_type="INVENTORY_REVIEW",
        source_agent="orchestrator",
        target_agent="inventory_agent",
        payload={
            "sku": "SKU-001",
        },
    )

    orchestrator.delegate_task(
        "TASK-001",
    )

    failed = executor.execute(
        "TASK-001",
    )

    orchestrator.fail_task(
        failed.task_id,
        failed.error,
    )

    assert (
        orchestrator.shared_state.get(
            "TASK-001",
        )
        == {
            "error": (
                "Inventory service unavailable."
            ),
        }
    )
