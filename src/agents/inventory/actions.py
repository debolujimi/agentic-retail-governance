from __future__ import annotations

from dataclasses import dataclass

from src.agents.inventory.models import InventoryDecision


@dataclass(frozen=True)
class InventoryAction:
    """
    Structured operational action generated from an inventory decision.

    The action layer deliberately does not execute external side effects.
    It represents what should happen operationally.
    """

    sku: str
    action: str
    quantity: float
    urgency: str
    status: str
    rationale: str

    VALID_ACTIONS = {
        "CREATE_REPLENISHMENT_REQUEST",
        "MONITOR_INVENTORY",
        "NO_ACTION",
    }

    VALID_STATUSES = {
        "READY",
        "PENDING_APPROVAL",
        "NOT_REQUIRED",
    }

    def __post_init__(self) -> None:
        if not self.sku or not self.sku.strip():
            raise ValueError(
                "SKU cannot be empty."
            )

        if self.action not in self.VALID_ACTIONS:
            raise ValueError(
                f"Invalid inventory action: {self.action}"
            )

        if self.quantity < 0:
            raise ValueError(
                "Action quantity cannot be negative."
            )

        if self.status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid action status: {self.status}"
            )

        if not self.rationale or not self.rationale.strip():
            raise ValueError(
                "Action rationale cannot be empty."
            )


class InventoryActionService:
    """
    Converts an InventoryDecision into a safe operational action.

    This service does not execute external operations. It creates a
    structured representation of the action that can later be passed
    to a procurement system, approval workflow, message bus, or tool.
    """

    def create_action(
        self,
        decision: InventoryDecision,
    ) -> InventoryAction:
        """
        Convert an inventory decision into an operational action.
        """

        if not isinstance(
            decision,
            InventoryDecision,
        ):
            raise TypeError(
                "decision must be an InventoryDecision."
            )

        if decision.decision == "ORDER":

            return InventoryAction(
                sku=decision.sku,
                action="CREATE_REPLENISHMENT_REQUEST",
                quantity=decision.recommended_quantity,
                urgency=decision.urgency,
                status="PENDING_APPROVAL",
                rationale=(
                    "A replenishment request should be created "
                    "based on the inventory order decision."
                ),
            )

        if decision.decision == "MONITOR":

            return InventoryAction(
                sku=decision.sku,
                action="MONITOR_INVENTORY",
                quantity=0.0,
                urgency=decision.urgency,
                status="READY",
                rationale=(
                    "Inventory should continue to be monitored "
                    "because stock is approaching the reorder "
                    "threshold."
                ),
            )

        return InventoryAction(
            sku=decision.sku,
            action="NO_ACTION",
            quantity=0.0,
            urgency=decision.urgency,
            status="NOT_REQUIRED",
            rationale=(
                "No operational inventory action is required."
            ),
        )