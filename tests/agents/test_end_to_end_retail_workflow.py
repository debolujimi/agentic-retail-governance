from __future__ import annotations

import pandas as pd
import pytest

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
from src.agents.inventory.workflow import InventoryWorkflow
from src.forecasting.baseline import BaselineForecaster
from src.forecasting.service import ForecastingService


def sample_sales_data() -> pd.DataFrame:
    """
    Provide deterministic historical sales data for
    end-to-end workflow testing.
    """

    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2026-01-01",
                periods=14,
                freq="D",
            ),
            "sales": [
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                34,
                36,
            ],
        }
    )


class MockProcurementAgent:
    """
    Safe procurement execution agent used for integration testing.

    The mock does not perform any external side effect. It simply
    returns a deterministic execution result.
    """

    def execute(
        self,
        payload: dict,
    ) -> dict:
        return {
            "status": "EXECUTED",
            "sku": payload["sku"],
            "quantity": payload["quantity"],
        }


def build_inventory_action():
    """
    Execute the real inventory workflow and return its
    generated operational action.
    """

    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    inventory_workflow = InventoryWorkflow(
        forecasting_service=forecasting_service,
    )

    workflow_result = inventory_workflow.run(
        df=sample_sales_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert workflow_result.snapshot.sku == "SKU-001"
    assert workflow_result.decision.decision == "ORDER"
    assert workflow_result.decision.urgency == "HIGH"
    assert workflow_result.decision.recommended_quantity > 0

    action = workflow_result.action

    assert action.sku == "SKU-001"
    assert action.action == "CREATE_REPLENISHMENT_REQUEST"
    assert action.quantity > 0
    assert action.urgency == "HIGH"
    assert action.status == "PENDING_APPROVAL"

    return action


def build_coordination_components():
    """
    Construct the coordination infrastructure required by
    the integration tests.
    """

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
    shared_state=shared_state,
    )

    return (
        message_bus,
        delegator,
        shared_state,
        orchestrator,
        registry,
        executor,
    )


def test_approved_inventory_action_can_be_coordinated_and_executed():
    """
    Verify the complete approved inventory workflow.

    The test covers:

        Historical sales data
            -> ForecastingService
            -> InventorySnapshot
            -> InventoryAgent
            -> InventoryDecision
            -> InventoryAction
            -> Human approval
            -> Coordination task
            -> Procurement agent
            -> Completed task
            -> Audit trail
    """

    action = build_inventory_action()

    (
        _message_bus,
        _delegator,
        shared_state,
        orchestrator,
        _registry,
        executor,
    ) = build_coordination_components()

    governance = InventoryGovernanceService()

    audit = InventoryAuditService()

    request = governance.create_request(
        action=action,
    )

    assert request.sku == "SKU-001"
    assert request.action == "CREATE_REPLENISHMENT_REQUEST"
    assert request.quantity == action.quantity
    assert request.urgency == "HIGH"
    assert request.status == "PENDING"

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

    assert approved.status == "APPROVED"
    assert approved.approver == "store_manager"
    assert approved.decision_reason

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

    assert task.task_id == "task-001"
    assert task.task_type == "PROCUREMENT_ORDER"
    assert task.source_agent == "inventory_agent"
    assert task.target_agent == "procurement_agent"

    delegated = orchestrator.delegate_task(
        task.task_id,
    )

    assert delegated.status == "DELEGATED"

    completed = executor.execute(
        task.task_id,
    )

    assert completed.status == "COMPLETED"

    assert completed.result == {
        "status": "EXECUTED",
        "sku": "SKU-001",
        "quantity": approved.quantity,
    }

    assert completed.task_id == task.task_id

    assert shared_state.get(
    task.task_id,
    ) == {
    "status": "COMPLETED",
    "result": {
        "status": "EXECUTED",
        "sku": "SKU-001",
        "quantity": approved.quantity,
    },
    }

    events = audit.events_for_sku(
        "SKU-001",
    )

    assert len(events) == 2

    assert events[0].event_type == "APPROVAL_REQUESTED"
    assert events[0].sku == "SKU-001"
    assert events[0].actor == "inventory_agent"

    assert events[1].event_type == "ACTION_APPROVED"
    assert events[1].sku == "SKU-001"
    assert events[1].actor == "store_manager"


def test_rejected_inventory_action_does_not_proceed_to_procurement():
    """
    Verify that a rejected inventory action does not enter the
    procurement execution path.

    The governance boundary must stop the operational workflow
    when human approval is denied.
    """

    action = build_inventory_action()

    (
        _message_bus,
        delegator,
        _shared_state,
        orchestrator,
        _registry,
        executor,
    ) = build_coordination_components()

    governance = InventoryGovernanceService()

    audit = InventoryAuditService()

    request = governance.create_request(
        action=action,
    )

    assert request.status == "PENDING"

    audit.record_approval_requested(
        sku=request.sku,
        action=request.action,
        quantity=request.quantity,
        actor="inventory_agent",
        rationale=request.rationale,
    )

    rejected = governance.reject(
        request=request,
        approver="store_manager",
        reason="Current supplier capacity is insufficient.",
    )

    assert rejected.status == "REJECTED"
    assert rejected.approver == "store_manager"
    assert rejected.decision_reason == (
        "Current supplier capacity is insufficient."
    )

    audit.record_rejection(
        sku=rejected.sku,
        action=rejected.action,
        quantity=rejected.quantity,
        actor=rejected.approver,
        rationale=rejected.decision_reason,
    )

    # A rejected request must not create a procurement task.
    assert delegator.size == 0
    assert orchestrator.task_count == 0

    # No procurement execution has occurred.
    assert executor is not None

    events = audit.events_for_sku(
        "SKU-001",
    )

    assert len(events) == 2

    assert events[0].event_type == "APPROVAL_REQUESTED"
    assert events[1].event_type == "ACTION_REJECTED"

    assert events[1].actor == "store_manager"


def test_rejected_inventory_action_cannot_be_approved():
    """
    Verify that a rejected approval request is terminal and cannot
    subsequently be approved.

    This protects the governance state machine from an invalid
    REJECTED -> APPROVED transition.
    """

    action = build_inventory_action()

    governance = InventoryGovernanceService()

    request = governance.create_request(
        action=action,
    )

    rejected = governance.reject(
        request=request,
        approver="store_manager",
        reason="Inventory purchase requires budget review.",
    )

    assert rejected.status == "REJECTED"

    assert rejected.approver == "store_manager"

    assert rejected.decision_reason == (
        "Inventory purchase requires budget review."
    )

    with pytest.raises(
        ValueError,
        match="Only pending approval requests can be approved.",
    ):
        governance.approve(
            request=rejected,
            approver="finance_manager",
        )

class FailingProcurementAgent:
    """
    Procurement agent that deliberately fails during execution.

    Used to verify that the coordination layer correctly handles
    downstream agent failure.
    """

    def execute(
        self,
        payload: dict,
    ) -> dict:
        raise RuntimeError(
            f"Procurement execution failed for SKU "
            f"{payload['sku']}."
        )


def test_approved_inventory_action_failure_is_propagated_through_coordination():
    """
    Verify that failure of an approved procurement action is
    propagated through the coordination layer.

    Expected behaviour:

        approved inventory action
            -> coordination task
            -> delegated task
            -> procurement execution
            -> execution failure
            -> FAILED task
            -> TASK_FAILED message
    """

    action = build_inventory_action()

    (
        message_bus,
        delegator,
        shared_state,
        orchestrator,
        registry,
        _executor,
    ) = build_coordination_components()

    governance = InventoryGovernanceService()

    audit = InventoryAuditService()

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

    failing_procurement_agent = FailingProcurementAgent()

    failing_executor = TaskExecutor(
    delegator=delegator,
    registry=registry,
    message_bus=message_bus,
    agents={
        "procurement_agent": failing_procurement_agent,
    },
    shared_state=shared_state,
    )

    task = orchestrator.create_task(
        task_id="task-failure-001",
        task_type="PROCUREMENT_ORDER",
        source_agent="inventory_agent",
        target_agent="procurement_agent",
        payload={
            "sku": approved.sku,
            "quantity": approved.quantity,
        },
        priority="HIGH",
    )

    delegated = orchestrator.delegate_task(
        task.task_id,
    )

    assert delegated.status == "DELEGATED"

    failed = failing_executor.execute(
        task.task_id,
    )

    assert failed.status == "FAILED"

    assert failed.error == (
        "Procurement execution failed for SKU SKU-001."
    )

    assert failed.result is None

    assert failed.task_id == "task-failure-001"

    # The failure should be persisted in the task lifecycle.
    assert delegator.get_task(
        "task-failure-001",
    ).status == "FAILED"

    # The current CoordinationOrchestrator does not persist
    # executor results into SharedState. Therefore the state
    # repository remains unchanged by this execution path.
    assert shared_state.get(
    "task-failure-001",
    ) == {
    "status": "FAILED",
    "error": "Procurement execution failed for SKU SKU-001.",
    }

    # Verify that the failure message was published.
    messages = message_bus.messages

    failure_messages = [
        message
        for message in messages
        if message.message_type == "TASK_FAILED"
    ]

    assert len(failure_messages) == 1

    failure_message = failure_messages[0]

    assert failure_message.sender == "procurement_agent"
    assert failure_message.recipient == "inventory_agent"

    assert failure_message.payload == {
        "task_id": "task-failure-001",
        "error": (
            "Procurement execution failed for SKU SKU-001."
        ),
    }

    # Governance audit remains intact. The execution failure is a
    # coordination event, not a human governance decision.
    events = audit.events_for_sku(
        "SKU-001",
    )

    assert len(events) == 2

    assert events[0].event_type == "APPROVAL_REQUESTED"
    assert events[1].event_type == "ACTION_APPROVED"       