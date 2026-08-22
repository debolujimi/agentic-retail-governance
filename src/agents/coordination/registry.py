from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentRegistration:
    """
    Describes an agent registered with the coordination layer.

    An AgentRegistration contains identity and capability metadata.
    It does not contain the agent implementation itself.
    """

    agent_id: str
    capabilities: list[str]

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str):
            raise TypeError(
                "agent_id must be a string."
            )

        if not self.agent_id.strip():
            raise ValueError(
                "agent_id cannot be empty."
            )

        if not isinstance(self.capabilities, list):
            raise TypeError(
                "capabilities must be a list."
            )

        normalised_capabilities: list[str] = []

        for capability in self.capabilities:
            if not isinstance(capability, str):
                raise TypeError(
                    "capability must be a string."
                )

            if not capability.strip():
                raise ValueError(
                    "capability cannot be empty."
                )

            if capability not in normalised_capabilities:
                normalised_capabilities.append(
                    capability
                )

        object.__setattr__(
            self,
            "capabilities",
            normalised_capabilities,
        )


class AgentRegistry:
    """
    Registry of agents available to the coordination layer.

    The registry maintains deterministic registration order and
    provides capability-based discovery.

    It deliberately stores agent metadata rather than agent
    implementations. This keeps discovery separate from execution.
    """

    def __init__(self) -> None:
        """Initialise an empty agent registry."""

        self._agents: dict[
            str,
            AgentRegistration,
        ] = {}

    def register(
        self,
        registration: AgentRegistration,
    ) -> None:
        """
        Register an agent.

        Parameters
        ----------
        registration:
            Agent metadata to register.
        """

        if not isinstance(
            registration,
            AgentRegistration,
        ):
            raise TypeError(
                "registration must be an AgentRegistration."
            )

        if registration.agent_id in self._agents:
            raise ValueError(
                f"Agent already registered: "
                f"{registration.agent_id}"
            )

        self._agents[
            registration.agent_id
        ] = registration

    def unregister(
        self,
        agent_id: str,
    ) -> AgentRegistration:
        """
        Remove and return a registered agent.
        """

        self._validate_agent_id(
            agent_id,
        )

        if agent_id not in self._agents:
            raise KeyError(
                f"Agent not found: {agent_id}"
            )

        return self._agents.pop(
            agent_id,
        )

    def get(
        self,
        agent_id: str,
    ) -> AgentRegistration | None:
        """
        Return a registered agent, or None if it does not exist.
        """

        self._validate_agent_id(
            agent_id,
        )

        return self._agents.get(
            agent_id,
        )

    def contains(
        self,
        agent_id: str,
    ) -> bool:
        """
        Return True when an agent is registered.
        """

        self._validate_agent_id(
            agent_id,
        )

        return agent_id in self._agents

    def find_by_capability(
        self,
        capability: str,
    ) -> list[str]:
        """
        Return agent IDs supporting a capability.

        Results preserve registration order.
        """

        if not isinstance(
            capability,
            str,
        ):
            raise TypeError(
                "capability must be a string."
            )

        if not capability.strip():
            raise ValueError(
                "capability cannot be empty."
            )

        return [
            agent_id
            for agent_id, registration
            in self._agents.items()
            if capability
            in registration.capabilities
        ]

    def agent_ids(self) -> list[str]:
        """
        Return all registered agent IDs in registration order.
        """

        return list(
            self._agents.keys()
        )

    @property
    def size(self) -> int:
        """
        Return the number of registered agents.
        """

        return len(
            self._agents
        )

    @staticmethod
    def _validate_agent_id(
        agent_id: str,
    ) -> None:
        """
        Validate an agent identifier.
        """

        if not isinstance(
            agent_id,
            str,
        ):
            raise TypeError(
                "agent_id must be a string."
            )

        if not agent_id.strip():
            raise ValueError(
                "agent_id cannot be empty."
            )

