from __future__ import annotations

from collections import deque

from src.agents.coordination.message import AgentMessage


class MessageBus:
    """
    In-memory message bus for inter-agent communication.

    The bus provides a deterministic transport abstraction for the
    coordination layer. It does not execute agent logic and does not
    perform external side effects.

    Messages are retained until explicitly consumed.
    """

    def __init__(self) -> None:
        """Initialise an empty message bus."""

        self._messages: deque[AgentMessage] = deque()

    def publish(
        self,
        message: AgentMessage,
    ) -> None:
        """
        Publish a message to the bus.

        Parameters
        ----------
        message:
            AgentMessage to place on the bus.
        """

        if not isinstance(
            message,
            AgentMessage,
        ):
            raise TypeError(
                "message must be an AgentMessage."
            )

        self._messages.append(message)

    def publish_many(
        self,
        messages: list[AgentMessage],
    ) -> None:
        """
        Publish multiple messages in order.

        Parameters
        ----------
        messages:
            Messages to publish.
        """

        if not isinstance(messages, list):
            raise TypeError(
                "messages must be a list."
            )

        for message in messages:
            self.publish(message)

    def consume(
        self,
        recipient: str | None = None,
    ) -> AgentMessage | None:
        """
        Consume the first available message.

        If recipient is supplied, the first message addressed to that
        recipient is returned.

        Parameters
        ----------
        recipient:
            Optional recipient agent name.

        Returns
        -------
        AgentMessage | None
            The next matching message, or None when no matching
            message exists.
        """

        if recipient is not None:
            if not isinstance(recipient, str):
                raise TypeError(
                    "recipient must be a string."
                )

            if not recipient.strip():
                raise ValueError(
                    "recipient cannot be empty."
                )

            for index, message in enumerate(
                self._messages
            ):
                if message.recipient == recipient:
                    del self._messages[index]
                    return message

            return None

        if not self._messages:
            return None

        return self._messages.popleft()

    def peek(
        self,
        recipient: str | None = None,
    ) -> AgentMessage | None:
        """
        Inspect the first available matching message without consuming it.
        """

        if recipient is not None:
            if not isinstance(recipient, str):
                raise TypeError(
                    "recipient must be a string."
                )

            if not recipient.strip():
                raise ValueError(
                    "recipient cannot be empty."
                )

            for message in self._messages:
                if message.recipient == recipient:
                    return message

            return None

        if not self._messages:
            return None

        return self._messages[0]

    def pending_count(
        self,
        recipient: str | None = None,
    ) -> int:
        """
        Return the number of pending messages.

        If recipient is supplied, only messages addressed to that
        recipient are counted.
        """

        if recipient is not None:
            if not isinstance(recipient, str):
                raise TypeError(
                    "recipient must be a string."
                )

            if not recipient.strip():
                raise ValueError(
                    "recipient cannot be empty."
                )

            return sum(
                message.recipient == recipient
                for message in self._messages
            )

        return len(self._messages)

    def clear(self) -> None:
        """
        Remove all pending messages from the bus.
        """

        self._messages.clear()

    @property
    def is_empty(self) -> bool:
        """
        Return True when no messages are pending.
        """

        return not self._messages

    @property
    def messages(self) -> list[AgentMessage]:
        """
        Return a snapshot of all pending messages.

        The returned list is a copy, so callers cannot mutate the
        internal message queue directly.
        """

        return list(self._messages)