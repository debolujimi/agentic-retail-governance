from src.agents.inventory.actions import InventoryAction
from src.agents.coordination.bus import MessageBus
from src.agents.coordination.delegator import TaskDelegator
from src.agents.coordination.executor import TaskExecutor
from src.agents.coordination.registry import (
    AgentRegistration,
    AgentRegistry,
)
from src.agents.coordination.state import SharedState
from src.agents.coordination.orchestrator import (
    CoordinationOrchestrator,
)
from src.agents.inventory.audit import InventoryAuditService
from src.agents.inventory.governance import (
    InventoryGovernanceService,
)


class MockProcurementAgent:
    """Safe execution agent used for integration testing."""

    def execute(self, payload: dict) -> dict:
        return {
            "status": "EXECUTED",
            "sku": payload["sku"],
            "quantity": payload["quantity"],
        }


def test_approved_inventory_action_can_be_coordinated_and_executed():
    message_bus = MessageBus()
    delegator = TaskDelegator()
    shared_state = SharedState()

    orchestrator = CoordinationOrchestrator(
        message_bus=message_bus,
        task_delegator=delegator,
        shared_state=shared_state,
    )

    registry = AgentRegistry()

    registry.register(
        AgentRegistration(
            agent_id="procurement_agent",
            capabilities=["procurement"],
        )
    )

    procurement_agent = MockProcurementAgent()

    executor = TaskExecutor(
        delegator=delegator,
        registry=registry,
        message_bus=message_bus,
        agents={
            "procurement_agent": procurement_agent,
        },
    )

    governance = InventoryGovernanceService()
    audit = InventoryAuditService()

    # Simulated output from the existing InventoryWorkflow.
    action = InventoryAction(
    sku="SKU-001",
    action="CREATE_REPLENISHMENT_REQUEST",
    quantity=20,
    urgency="HIGH",
    status="PENDING_APPROVAL",
    rationale="Forecast demand exceeds available stock.",
    )

    request = governance.create_request(
        action=action,
    )

    audit.record_approval_requested(
        sku=request.sku,
        action=request.action,
        quantity=request.quantity,
        actor="inventory_agent",
        rationale=request.rationale,
    )

    approved = governance.approve(
        request=request,
        approver="store_manager",
    )

    audit.record_approval(
        sku=approved.sku,
        action=approved.action,
        quantity=approved.quantity,
        actor=approved.approver,
        rationale=approved.decision_reason,
    )

    task = orchestrator.create_task(
        task_id="task-001",
        task_type="PROCUREMENT_ORDER",
        source_agent="inventory_agent",
        target_agent="procurement_agent",
        payload={
            "sku": approved.sku,
            "quantity": approved.quantity,
        },
        priority="HIGH",
    )

    orchestrator.delegate_task(
        task.task_id,
    )

    completed = executor.execute(
        task.task_id,
    )

    assert completed.status == "COMPLETED"
    assert completed.result == {
        "status": "EXECUTED",
        "sku": "SKU-001",
        "quantity": 20,
    }

    assert shared_state.get(
        task.task_id,
    ) is None

    events = audit.events_for_sku(
        "SKU-001",
    )

    assert len(events) == 2
    assert events[0].event_type == "APPROVAL_REQUESTED"
    assert events[1].event_type == "ACTION_APPROVED"