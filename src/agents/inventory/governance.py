from __future__ import annotations

from dataclasses import dataclass

from src.agents.inventory.actions import InventoryAction


@dataclass(frozen=True)
class ApprovalRequest:
    """
    Structured human-approval request for an inventory action.

    The approval layer enforces bounded autonomy. An agent may
    recommend an operational action, but execution remains blocked
    until the action has been explicitly approved.
    """

    sku: str
    action: str
    quantity: float
    urgency: str
    status: str
    rationale: str
    approver: str | None = None
    decision_reason: str | None = None

    VALID_STATUSES = {
        "PENDING",
        "APPROVED",
        "REJECTED",
    }

    def __post_init__(self) -> None:
        if not self.sku or not self.sku.strip():
            raise ValueError(
                "SKU cannot be empty."
            )

        if not self.action or not self.action.strip():
            raise ValueError(
                "Action cannot be empty."
            )

        if self.quantity < 0:
            raise ValueError(
                "Approval quantity cannot be negative."
            )

        if self.status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid approval status: {self.status}"
            )

        if not self.rationale or not self.rationale.strip():
            raise ValueError(
                "Approval rationale cannot be empty."
            )

        if self.status == "APPROVED":
            if not self.approver or not self.approver.strip():
                raise ValueError(
                    "Approved requests require an approver."
                )

        if self.status == "REJECTED":
            if not self.approver or not self.approver.strip():
                raise ValueError(
                    "Rejected requests require an approver."
                )

            if (
                not self.decision_reason
                or not self.decision_reason.strip()
            ):
                raise ValueError(
                    "Rejected requests require a decision reason."
                )


class InventoryGovernanceService:
    """
    Governance service responsible for human approval of
    inventory actions.

    This service does not execute procurement or modify inventory.
    It controls whether a proposed action is permitted to proceed.
    """

    def create_request(
        self,
        action: InventoryAction,
    ) -> ApprovalRequest:
        """
        Convert an inventory action into a pending approval request.
        """

        if not isinstance(
            action,
            InventoryAction,
        ):
            raise TypeError(
                "action must be an InventoryAction."
            )

        if action.status != "PENDING_APPROVAL":
            raise ValueError(
                "Only actions pending approval can create "
                "an approval request."
            )

        return ApprovalRequest(
            sku=action.sku,
            action=action.action,
            quantity=action.quantity,
            urgency=action.urgency,
            status="PENDING",
            rationale=action.rationale,
        )

    def approve(
        self,
        request: ApprovalRequest,
        approver: str,
        reason: str = "Approved by authorised human reviewer.",
    ) -> ApprovalRequest:
        """
        Approve a pending inventory action.
        """

        self._validate_request(request)

        if request.status != "PENDING":
            raise ValueError(
                "Only pending approval requests can be approved."
            )

        if not isinstance(approver, str) or not approver.strip():
            raise ValueError(
                "approver cannot be empty."
            )

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "approval reason cannot be empty."
            )

        return ApprovalRequest(
            sku=request.sku,
            action=request.action,
            quantity=request.quantity,
            urgency=request.urgency,
            status="APPROVED",
            rationale=request.rationale,
            approver=approver,
            decision_reason=reason,
        )

    def reject(
        self,
        request: ApprovalRequest,
        approver: str,
        reason: str,
    ) -> ApprovalRequest:
        """
        Reject a pending inventory action.
        """

        self._validate_request(request)

        if request.status != "PENDING":
            raise ValueError(
                "Only pending approval requests can be rejected."
            )

        if not isinstance(approver, str) or not approver.strip():
            raise ValueError(
                "approver cannot be empty."
            )

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "rejection reason cannot be empty."
            )

        return ApprovalRequest(
            sku=request.sku,
            action=request.action,
            quantity=request.quantity,
            urgency=request.urgency,
            status="REJECTED",
            rationale=request.rationale,
            approver=approver,
            decision_reason=reason,
        )

    @staticmethod
    def _validate_request(
        request: ApprovalRequest,
    ) -> None:
        if not isinstance(
            request,
            ApprovalRequest,
        ):
            raise TypeError(
                "request must be an ApprovalRequest."
            )