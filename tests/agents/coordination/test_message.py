from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.agents.coordination.message import AgentMessage


def test_message_can_be_created():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REPLENISHMENT_REQUEST",
        payload={
            "sku": "SKU-001",
            "quantity": 100.0,
        },
    )

    assert isinstance(
        message,
        AgentMessage,
    )


def test_message_preserves_core_fields():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REPLENISHMENT_REQUEST",
        payload={
            "sku": "SKU-001",
            "quantity": 100.0,
        },
    )

    assert message.sender == "inventory_agent"
    assert message.recipient == "procurement_agent"
    assert message.message_type == "REPLENISHMENT_REQUEST"
    assert message.payload["sku"] == "SKU-001"
    assert message.payload["quantity"] == 100.0


def test_message_generates_message_id():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REPLENISHMENT_REQUEST",
        payload={},
    )

    assert isinstance(
        message.message_id,
        str,
    )

    assert message.message_id


def test_message_generates_correlation_id():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REPLENISHMENT_REQUEST",
        payload={},
    )

    assert isinstance(
        message.correlation_id,
        str,
    )

    assert message.correlation_id


def test_message_timestamp_is_timezone_aware():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REPLENISHMENT_REQUEST",
        payload={},
    )

    assert isinstance(
        message.timestamp,
        datetime,
    )

    assert message.timestamp.tzinfo is not None


def test_message_is_immutable():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REPLENISHMENT_REQUEST",
        payload={},
    )

    with pytest.raises(
        AttributeError,
    ):
        message.sender = "pricing_agent"


def test_message_rejects_empty_sender():
    with pytest.raises(
        ValueError,
        match="sender cannot be empty",
    ):
        AgentMessage(
            sender="",
            recipient="procurement_agent",
            message_type="REQUEST",
            payload={},
        )


def test_message_rejects_empty_recipient():
    with pytest.raises(
        ValueError,
        match="recipient cannot be empty",
    ):
        AgentMessage(
            sender="inventory_agent",
            recipient="",
            message_type="REQUEST",
            payload={},
        )


def test_message_rejects_empty_message_type():
    with pytest.raises(
        ValueError,
        match="message_type cannot be empty",
    ):
        AgentMessage(
            sender="inventory_agent",
            recipient="procurement_agent",
            message_type="",
            payload={},
        )


def test_message_rejects_non_dictionary_payload():
    with pytest.raises(
        TypeError,
        match="payload must be a dictionary",
    ):
        AgentMessage(
            sender="inventory_agent",
            recipient="procurement_agent",
            message_type="REQUEST",
            payload=None,
        )


def test_message_rejects_invalid_timestamp():
    with pytest.raises(
        ValueError,
        match="timezone-aware",
    ):
        AgentMessage(
            sender="inventory_agent",
            recipient="procurement_agent",
            message_type="REQUEST",
            payload={},
            timestamp=datetime.now(),
        )


def test_message_accepts_explicit_correlation_id():
    message = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REQUEST",
        payload={},
        correlation_id="workflow-001",
    )

    assert message.correlation_id == "workflow-001"


def test_messages_have_unique_ids():
    first = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REQUEST",
        payload={},
    )

    second = AgentMessage(
        sender="inventory_agent",
        recipient="procurement_agent",
        message_type="REQUEST",
        payload={},
    )

    assert first.message_id != second.message_id