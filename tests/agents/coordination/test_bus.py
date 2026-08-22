from __future__ import annotations

import pytest

from src.agents.coordination.bus import MessageBus
from src.agents.coordination.message import AgentMessage


def create_message(
    sender: str = "inventory_agent",
    recipient: str = "procurement_agent",
    message_type: str = "REPLENISHMENT_REQUEST",
    payload: dict | None = None,
) -> AgentMessage:
    return AgentMessage(
        sender=sender,
        recipient=recipient,
        message_type=message_type,
        payload=payload or {},
    )


def test_message_bus_can_be_created():
    bus = MessageBus()

    assert isinstance(
        bus,
        MessageBus,
    )


def test_new_message_bus_is_empty():
    bus = MessageBus()

    assert bus.is_empty is True
    assert bus.pending_count() == 0


def test_bus_publishes_message():
    bus = MessageBus()
    message = create_message()

    bus.publish(message)

    assert bus.pending_count() == 1
    assert bus.is_empty is False


def test_bus_rejects_invalid_message():
    bus = MessageBus()

    with pytest.raises(
        TypeError,
        match="AgentMessage",
    ):
        bus.publish(None)


def test_bus_consumes_message():
    bus = MessageBus()
    message = create_message()

    bus.publish(message)

    result = bus.consume()

    assert result == message
    assert bus.is_empty is True


def test_consuming_empty_bus_returns_none():
    bus = MessageBus()

    result = bus.consume()

    assert result is None


def test_bus_preserves_message_order():
    bus = MessageBus()

    first = create_message(
        message_type="FIRST",
    )

    second = create_message(
        message_type="SECOND",
    )

    third = create_message(
        message_type="THIRD",
    )

    bus.publish(first)
    bus.publish(second)
    bus.publish(third)

    assert bus.consume() == first
    assert bus.consume() == second
    assert bus.consume() == third


def test_bus_peek_does_not_consume_message():
    bus = MessageBus()
    message = create_message()

    bus.publish(message)

    result = bus.peek()

    assert result == message
    assert bus.pending_count() == 1
    assert bus.is_empty is False


def test_peek_empty_bus_returns_none():
    bus = MessageBus()

    assert bus.peek() is None


def test_bus_consumes_message_for_specific_recipient():
    bus = MessageBus()

    procurement_message = create_message(
        recipient="procurement_agent",
        message_type="PROCUREMENT_REQUEST",
    )

    pricing_message = create_message(
        recipient="pricing_agent",
        message_type="PRICE_UPDATE",
    )

    bus.publish(procurement_message)
    bus.publish(pricing_message)

    result = bus.consume(
        recipient="pricing_agent",
    )

    assert result == pricing_message
    assert bus.pending_count() == 1
    assert bus.pending_count(
        recipient="procurement_agent",
    ) == 1


def test_recipient_consumption_preserves_other_messages():
    bus = MessageBus()

    first = create_message(
        recipient="pricing_agent",
        message_type="PRICE_REQUEST",
    )

    second = create_message(
        recipient="procurement_agent",
        message_type="PROCUREMENT_REQUEST",
    )

    third = create_message(
        recipient="pricing_agent",
        message_type="PRICE_RESPONSE",
    )

    bus.publish(first)
    bus.publish(second)
    bus.publish(third)

    result = bus.consume(
        recipient="procurement_agent",
    )

    assert result == second
    assert bus.consume() == first
    assert bus.consume() == third


def test_recipient_peek_does_not_consume_message():
    bus = MessageBus()

    message = create_message(
        recipient="pricing_agent",
    )

    bus.publish(message)

    result = bus.peek(
        recipient="pricing_agent",
    )

    assert result == message
    assert bus.pending_count(
        recipient="pricing_agent",
    ) == 1


def test_unknown_recipient_returns_none():
    bus = MessageBus()

    bus.publish(
        create_message(
            recipient="procurement_agent",
        )
    )

    assert (
        bus.consume(
            recipient="unknown_agent",
        )
        is None
    )


def test_bus_rejects_invalid_recipient_for_consume():
    bus = MessageBus()

    with pytest.raises(
        TypeError,
        match="recipient must be a string",
    ):
        bus.consume(
            recipient=123,
        )


def test_bus_rejects_empty_recipient_for_consume():
    bus = MessageBus()

    with pytest.raises(
        ValueError,
        match="recipient cannot be empty",
    ):
        bus.consume(
            recipient="",
        )


def test_bus_rejects_invalid_recipient_for_peek():
    bus = MessageBus()

    with pytest.raises(
        TypeError,
        match="recipient must be a string",
    ):
        bus.peek(
            recipient=123,
        )


def test_bus_rejects_empty_recipient_for_peek():
    bus = MessageBus()

    with pytest.raises(
        ValueError,
        match="recipient cannot be empty",
    ):
        bus.peek(
            recipient="",
        )


def test_bus_counts_messages_for_specific_recipient():
    bus = MessageBus()

    bus.publish(
        create_message(
            recipient="procurement_agent",
        )
    )

    bus.publish(
        create_message(
            recipient="procurement_agent",
        )
    )

    bus.publish(
        create_message(
            recipient="pricing_agent",
        )
    )

    assert (
        bus.pending_count(
            recipient="procurement_agent",
        )
        == 2
    )

    assert (
        bus.pending_count(
            recipient="pricing_agent",
        )
        == 1
    )


def test_bus_rejects_invalid_recipient_for_count():
    bus = MessageBus()

    with pytest.raises(
        TypeError,
        match="recipient must be a string",
    ):
        bus.pending_count(
            recipient=123,
        )


def test_bus_rejects_empty_recipient_for_count():
    bus = MessageBus()

    with pytest.raises(
        ValueError,
        match="recipient cannot be empty",
    ):
        bus.pending_count(
            recipient="",
        )


def test_publish_many_preserves_order():
    bus = MessageBus()

    messages = [
        create_message(message_type="FIRST"),
        create_message(message_type="SECOND"),
        create_message(message_type="THIRD"),
    ]

    bus.publish_many(messages)

    assert bus.consume() == messages[0]
    assert bus.consume() == messages[1]
    assert bus.consume() == messages[2]


def test_publish_many_rejects_non_list():
    bus = MessageBus()

    with pytest.raises(
        TypeError,
        match="messages must be a list",
    ):
        bus.publish_many(
            None,
        )


def test_publish_many_rejects_invalid_message():
    bus = MessageBus()

    messages = [
        create_message(),
        None,
    ]

    with pytest.raises(
        TypeError,
        match="AgentMessage",
    ):
        bus.publish_many(messages)


def test_clear_removes_all_messages():
    bus = MessageBus()

    bus.publish(
        create_message(),
    )

    bus.publish(
        create_message(
            recipient="pricing_agent",
        ),
    )

    assert bus.pending_count() == 2

    bus.clear()

    assert bus.pending_count() == 0
    assert bus.is_empty is True
    assert bus.consume() is None


def test_bus_is_deterministic():
    first_bus = MessageBus()
    second_bus = MessageBus()

    first_message = create_message(
        message_type="REQUEST",
    )

    second_message = create_message(
        message_type="REQUEST",
    )

    first_bus.publish(first_message)
    second_bus.publish(second_message)

    assert first_bus.pending_count() == 1
    assert second_bus.pending_count() == 1

    assert (
        first_bus.consume().message_type
        == second_bus.consume().message_type
    )