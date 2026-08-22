from __future__ import annotations

import pytest

from src.agents.inventory.actions import (
    InventoryAction,
    InventoryActionService,
)
from src.agents.inventory.governance import (
    ApprovalRequest,
    InventoryGovernanceService,
)
from src.agents.inventory.models import InventoryDecision


def order_decision() -> InventoryDecision:
    return InventoryDecision(
        sku="SKU-001",
        decision="ORDER",
        recommended_quantity=100.0,
        urgency="HIGH",
        rationale="Stock is below the reorder point.",
    )


def order_action() -> InventoryAction:
    return InventoryActionService().create_action(
        order_decision()
    )


def governance_service() -> InventoryGovernanceService:
    return InventoryGovernanceService()


def pending_request() -> ApprovalRequest:
    return governance_service().create_request(
        order_action()
    )


def test_governance_service_can_be_created():
    service = governance_service()

    assert isinstance(
        service,
        InventoryGovernanceService,
    )


def test_create_request_returns_pending_approval():
    service = governance_service()

    request = service.create_request(
        order_action()
    )

    assert isinstance(
        request,
        ApprovalRequest,
    )

    assert request.sku == "SKU-001"
    assert request.action == "CREATE_REPLENISHMENT_REQUEST"
    assert request.quantity == 100.0
    assert request.urgency == "HIGH"
    assert request.status == "PENDING"


def test_create_request_preserves_rationale():
    service = governance_service()

    action = order_action()

    request = service.create_request(action)

    assert request.rationale == action.rationale


def test_governance_rejects_invalid_action():
    service = governance_service()

    with pytest.raises(
        TypeError,
        match="InventoryAction",
    ):
        service.create_request(None)


def test_governance_rejects_non_pending_action():
    service = governance_service()

    action = InventoryAction(
        sku="SKU-001",
        action="MONITOR_INVENTORY",
        quantity=0.0,
        urgency="MEDIUM",
        status="READY",
        rationale="Continue monitoring inventory.",
    )

    with pytest.raises(
        ValueError,
        match="pending approval",
    ):
        service.create_request(action)


def test_pending_request_can_be_approved():
    service = governance_service()

    request = pending_request()

    approved = service.approve(
        request=request,
        approver="owner-manager",
        reason="Stock shortage confirmed.",
    )

    assert approved.status == "APPROVED"
    assert approved.approver == "owner-manager"
    assert approved.decision_reason == (
        "Stock shortage confirmed."
    )


def test_pending_request_can_be_rejected():
    service = governance_service()

    request = pending_request()

    rejected = service.reject(
        request=request,
        approver="owner-manager",
        reason="Supplier quotation requires review.",
    )

    assert rejected.status == "REJECTED"
    assert rejected.approver == "owner-manager"
    assert rejected.decision_reason == (
        "Supplier quotation requires review."
    )


def test_approval_requires_approver():
    service = governance_service()

    request = pending_request()

    with pytest.raises(
        ValueError,
        match="approver cannot be empty",
    ):
        service.approve(
            request=request,
            approver="",
        )


def test_rejection_requires_reason():
    service = governance_service()

    request = pending_request()

    with pytest.raises(
        ValueError,
        match="rejection reason cannot be empty",
    ):
        service.reject(
            request=request,
            approver="owner-manager",
            reason="",
        )


def test_cannot_approve_already_approved_request():
    service = governance_service()

    request = pending_request()

    approved = service.approve(
        request=request,
        approver="owner-manager",
    )

    with pytest.raises(
        ValueError,
        match="Only pending",
    ):
        service.approve(
            request=approved,
            approver="another-manager",
        )


def test_cannot_reject_already_approved_request():
    service = governance_service()

    request = pending_request()

    approved = service.approve(
        request=request,
        approver="owner-manager",
    )

    with pytest.raises(
        ValueError,
        match="Only pending",
    ):
        service.reject(
            request=approved,
            approver="another-manager",
            reason="Too late.",
        )


def test_cannot_approve_rejected_request():
    service = governance_service()

    request = pending_request()

    rejected = service.reject(
        request=request,
        approver="owner-manager",
        reason="Order not justified.",
    )

    with pytest.raises(
        ValueError,
        match="Only pending",
    ):
        service.approve(
            request=rejected,
            approver="owner-manager",
        )


def test_cannot_reject_rejected_request():
    service = governance_service()

    request = pending_request()

    rejected = service.reject(
        request=request,
        approver="owner-manager",
        reason="Order not justified.",
    )

    with pytest.raises(
        ValueError,
        match="Only pending",
    ):
        service.reject(
            request=rejected,
            approver="another-manager",
            reason="Second rejection.",
        )


def test_governance_rejects_invalid_request():
    service = governance_service()

    with pytest.raises(
        TypeError,
        match="ApprovalRequest",
    ):
        service.approve(
            request=None,
            approver="owner-manager",
        )


def test_approval_is_immutable():
    request = pending_request()

    with pytest.raises(
        AttributeError,
    ):
        request.status = "APPROVED"


def test_governance_decision_is_deterministic():
    service = governance_service()

    request = pending_request()

    first = service.approve(
        request=request,
        approver="owner-manager",
        reason="Approved.",
    )

    second = service.approve(
        request=request,
        approver="owner-manager",
        reason="Approved.",
    )

    assert first == second