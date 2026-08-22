from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class InventoryAuditEvent:
    """
    Immutable audit event representing a significant state transition
    in the inventory decision workflow.

    Audit events provide traceability across agent recommendations,
    operational actions, and human governance decisions.
    """

    event_type: str
    sku: str
    action: str
    quantity: float
    actor: str
    rationale: str
    timestamp: datetime

    VALID_EVENT_TYPES = {
        "ACTION_PROPOSED",
        "APPROVAL_REQUESTED",
        "ACTION_APPROVED",
        "ACTION_REJECTED",
    }

    def __post_init__(self) -> None:
        if self.event_type not in self.VALID_EVENT_TYPES:
            raise ValueError(
                f"Invalid audit event type: {self.event_type}"
            )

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
                "Audit quantity cannot be negative."
            )

        if not self.actor or not self.actor.strip():
            raise ValueError(
                "Audit actor cannot be empty."
            )

        if not self.rationale or not self.rationale.strip():
            raise ValueError(
                "Audit rationale cannot be empty."
            )

        if not isinstance(
            self.timestamp,
            datetime,
        ):
            raise TypeError(
                "Audit timestamp must be a datetime."
            )


class InventoryAuditService:
    """
    In-memory audit service for inventory workflow events.

    The service deliberately does not persist to an external database
    yet. Its responsibility is to establish the domain contract for
    auditability before infrastructure persistence is introduced.
    """

    def __init__(self) -> None:
        self._events: list[InventoryAuditEvent] = []

    def record(
        self,
        event: InventoryAuditEvent,
    ) -> InventoryAuditEvent:
        """
        Record an immutable audit event.
        """

        if not isinstance(
            event,
            InventoryAuditEvent,
        ):
            raise TypeError(
                "event must be an InventoryAuditEvent."
            )

        self._events.append(event)

        return event

    def record_action_proposed(
        self,
        sku: str,
        action: str,
        quantity: float,
        actor: str,
        rationale: str,
    ) -> InventoryAuditEvent:
        """
        Record an agent-generated operational action.
        """

        return self.record(
            InventoryAuditEvent(
                event_type="ACTION_PROPOSED",
                sku=sku,
                action=action,
                quantity=quantity,
                actor=actor,
                rationale=rationale,
                timestamp=self._utc_now(),
            )
        )

    def record_approval_requested(
        self,
        sku: str,
        action: str,
        quantity: float,
        actor: str,
        rationale: str,
    ) -> InventoryAuditEvent:
        """
        Record creation of a human approval request.
        """

        return self.record(
            InventoryAuditEvent(
                event_type="APPROVAL_REQUESTED",
                sku=sku,
                action=action,
                quantity=quantity,
                actor=actor,
                rationale=rationale,
                timestamp=self._utc_now(),
            )
        )

    def record_approval(
        self,
        sku: str,
        action: str,
        quantity: float,
        actor: str,
        rationale: str,
    ) -> InventoryAuditEvent:
        """
        Record human approval of an inventory action.
        """

        return self.record(
            InventoryAuditEvent(
                event_type="ACTION_APPROVED",
                sku=sku,
                action=action,
                quantity=quantity,
                actor=actor,
                rationale=rationale,
                timestamp=self._utc_now(),
            )
        )

    def record_rejection(
        self,
        sku: str,
        action: str,
        quantity: float,
        actor: str,
        rationale: str,
    ) -> InventoryAuditEvent:
        """
        Record human rejection of an inventory action.
        """

        return self.record(
            InventoryAuditEvent(
                event_type="ACTION_REJECTED",
                sku=sku,
                action=action,
                quantity=quantity,
                actor=actor,
                rationale=rationale,
                timestamp=self._utc_now(),
            )
        )

    def events(self) -> tuple[InventoryAuditEvent, ...]:
        """
        Return all recorded events as an immutable tuple.
        """

        return tuple(self._events)

    def events_for_sku(
        self,
        sku: str,
    ) -> tuple[InventoryAuditEvent, ...]:
        """
        Return audit events associated with one SKU.
        """

        if not isinstance(sku, str):
            raise TypeError(
                "sku must be a string."
            )

        return tuple(
            event
            for event in self._events
            if event.sku == sku
        )

    def clear(self) -> None:
        """
        Clear the in-memory audit event collection.

        This method exists for controlled lifecycle management in
        tests and future application scopes.
        """

        self._events.clear()

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(timezone.utc)