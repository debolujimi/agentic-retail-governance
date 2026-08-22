from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass(frozen=True)
class AgentMessage:
    """
    Immutable message exchanged between agents.

    AgentMessage provides the canonical communication contract for
    the multi-agent coordination layer.
    """

    sender: str
    recipient: str
    message_type: str
    payload: dict
    correlation_id: str = field(
        default_factory=lambda: str(uuid4())
    )
    message_id: str = field(
        default_factory=lambda: str(uuid4())
    )
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if not isinstance(self.sender, str):
            raise TypeError(
                "sender must be a string."
            )

        if not self.sender.strip():
            raise ValueError(
                "sender cannot be empty."
            )

        if not isinstance(self.recipient, str):
            raise TypeError(
                "recipient must be a string."
            )

        if not self.recipient.strip():
            raise ValueError(
                "recipient cannot be empty."
            )

        if not isinstance(self.message_type, str):
            raise TypeError(
                "message_type must be a string."
            )

        if not self.message_type.strip():
            raise ValueError(
                "message_type cannot be empty."
            )

        if not isinstance(self.payload, dict):
            raise TypeError(
                "payload must be a dictionary."
            )

        if not isinstance(self.correlation_id, str):
            raise TypeError(
                "correlation_id must be a string."
            )

        if not self.correlation_id.strip():
            raise ValueError(
                "correlation_id cannot be empty."
            )

        if not isinstance(self.message_id, str):
            raise TypeError(
                "message_id must be a string."
            )

        if not self.message_id.strip():
            raise ValueError(
                "message_id cannot be empty."
            )

        if not isinstance(self.timestamp, datetime):
            raise TypeError(
                "timestamp must be a datetime."
            )

        if self.timestamp.tzinfo is None:
            raise ValueError(
                "timestamp must be timezone-aware."
            )