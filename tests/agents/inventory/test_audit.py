from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.agents.inventory.audit import (
    InventoryAuditEvent,
    InventoryAuditService,
)


def sample_event(
    event_type: str = "ACTION_PROPOSED",
) -> InventoryAuditEvent:
    return InventoryAuditEvent(
        event_type=event_type,
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="inventory-agent",
        rationale="Stock is below the reorder point.",
        timestamp=datetime.now(timezone.utc),
    )


def create_service() -> InventoryAuditService:
    return InventoryAuditService()


def test_audit_event_can_be_created():
    event = sample_event()

    assert isinstance(
        event,
        InventoryAuditEvent,
    )


def test_audit_event_preserves_values():
    event = sample_event()

    assert event.event_type == "ACTION_PROPOSED"
    assert event.sku == "SKU-001"
    assert event.action == "CREATE_REPLENISHMENT_REQUEST"
    assert event.quantity == 100.0
    assert event.actor == "inventory-agent"
    assert event.rationale == (
        "Stock is below the reorder point."
    )


def test_audit_rejects_invalid_event_type():
    with pytest.raises(
        ValueError,
        match="Invalid audit event type",
    ):
        sample_event("INVALID")


def test_audit_rejects_empty_sku():
    with pytest.raises(
        ValueError,
        match="SKU cannot be empty",
    ):
        InventoryAuditEvent(
            event_type="ACTION_PROPOSED",
            sku="",
            action="CREATE_REPLENISHMENT_REQUEST",
            quantity=100.0,
            actor="inventory-agent",
            rationale="Test.",
            timestamp=datetime.now(timezone.utc),
        )


def test_audit_rejects_negative_quantity():
    with pytest.raises(
        ValueError,
        match="Audit quantity cannot be negative",
    ):
        InventoryAuditEvent(
            event_type="ACTION_PROPOSED",
            sku="SKU-001",
            action="CREATE_REPLENISHMENT_REQUEST",
            quantity=-1.0,
            actor="inventory-agent",
            rationale="Test.",
            timestamp=datetime.now(timezone.utc),
        )


def test_audit_rejects_empty_actor():
    with pytest.raises(
        ValueError,
        match="Audit actor cannot be empty",
    ):
        InventoryAuditEvent(
            event_type="ACTION_PROPOSED",
            sku="SKU-001",
            action="CREATE_REPLENISHMENT_REQUEST",
            quantity=100.0,
            actor="",
            rationale="Test.",
            timestamp=datetime.now(timezone.utc),
        )


def test_audit_rejects_empty_rationale():
    with pytest.raises(
        ValueError,
        match="Audit rationale cannot be empty",
    ):
        InventoryAuditEvent(
            event_type="ACTION_PROPOSED",
            sku="SKU-001",
            action="CREATE_REPLENISHMENT_REQUEST",
            quantity=100.0,
            actor="inventory-agent",
            rationale="",
            timestamp=datetime.now(timezone.utc),
        )


def test_audit_rejects_invalid_timestamp():
    with pytest.raises(
        TypeError,
        match="datetime",
    ):
        InventoryAuditEvent(
            event_type="ACTION_PROPOSED",
            sku="SKU-001",
            action="CREATE_REPLENISHMENT_REQUEST",
            quantity=100.0,
            actor="inventory-agent",
            rationale="Test.",
            timestamp="invalid",
        )


def test_audit_event_is_immutable():
    event = sample_event()

    with pytest.raises(
        AttributeError,
    ):
        event.sku = "SKU-999"


def test_audit_service_can_be_created():
    service = create_service()

    assert isinstance(
        service,
        InventoryAuditService,
    )


def test_audit_service_records_event():
    service = create_service()
    event = sample_event()

    result = service.record(event)

    assert result == event
    assert service.events() == (event,)


def test_audit_service_rejects_invalid_event():
    service = create_service()

    with pytest.raises(
        TypeError,
        match="InventoryAuditEvent",
    ):
        service.record(None)


def test_record_action_proposed():
    service = create_service()

    event = service.record_action_proposed(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="inventory-agent",
        rationale="Stock is below reorder point.",
    )

    assert event.event_type == "ACTION_PROPOSED"
    assert event.sku == "SKU-001"
    assert event.quantity == 100.0
    assert event.actor == "inventory-agent"


def test_record_approval_requested():
    service = create_service()

    event = service.record_approval_requested(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="inventory-agent",
        rationale="Human approval required.",
    )

    assert event.event_type == "APPROVAL_REQUESTED"


def test_record_approval():
    service = create_service()

    event = service.record_approval(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="owner-manager",
        rationale="Approved after reviewing stock.",
    )

    assert event.event_type == "ACTION_APPROVED"
    assert event.actor == "owner-manager"


def test_record_rejection():
    service = create_service()

    event = service.record_rejection(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="owner-manager",
        rationale="Order rejected pending supplier review.",
    )

    assert event.event_type == "ACTION_REJECTED"
    assert event.actor == "owner-manager"


def test_events_are_returned_as_immutable_tuple():
    service = create_service()

    service.record(sample_event())

    events = service.events()

    assert isinstance(events, tuple)
    assert len(events) == 1


def test_events_for_sku_filters_correctly():
    service = create_service()

    service.record(
        sample_event()
    )

    service.record(
        InventoryAuditEvent(
            event_type="ACTION_APPROVED",
            sku="SKU-002",
            action="CREATE_REPLENISHMENT_REQUEST",
            quantity=50.0,
            actor="owner-manager",
            rationale="Approved.",
            timestamp=datetime.now(timezone.utc),
        )
    )

    result = service.events_for_sku("SKU-001")

    assert len(result) == 1
    assert result[0].sku == "SKU-001"


def test_events_for_sku_rejects_invalid_sku():
    service = create_service()

    with pytest.raises(
        TypeError,
        match="sku must be a string",
    ):
        service.events_for_sku(None)


def test_audit_events_preserve_workflow_order():
    service = create_service()

    service.record_action_proposed(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="inventory-agent",
        rationale="Order recommended.",
    )

    service.record_approval_requested(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="inventory-agent",
        rationale="Approval required.",
    )

    service.record_approval(
        sku="SKU-001",
        action="CREATE_REPLENISHMENT_REQUEST",
        quantity=100.0,
        actor="owner-manager",
        rationale="Approved.",
    )

    events = service.events()

    assert [
        event.event_type
        for event in events
    ] == [
        "ACTION_PROPOSED",
        "APPROVAL_REQUESTED",
        "ACTION_APPROVED",
    ]


def test_audit_service_clear_removes_events():
    service = create_service()

    service.record(sample_event())

    assert len(service.events()) == 1

    service.clear()

    assert service.events() == ()


def test_audit_service_is_deterministic_for_explicit_events():
    service = create_service()

    event = sample_event()

    first = service.record(event)
    second = service.record(event)

    assert first == second
    assert service.events() == (
        event,
        event,
    )