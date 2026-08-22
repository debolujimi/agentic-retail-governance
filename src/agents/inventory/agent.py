from __future__ import annotations

from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)
from src.agents.inventory.service import InventoryService


class InventoryAgent:
    """
    Orchestration layer for the inventory management agent.

    The agent coordinates inventory evaluation but does not contain
    inventory decision rules. Deterministic business rules remain
    encapsulated within InventoryDecisionPolicy through
    InventoryService.

    This separation provides a stable foundation for adding
    forecasting, tool use, explanations, human approval, and
    multi-agent coordination later.
    """

    def __init__(
        self,
        inventory_service: InventoryService | None = None,
    ) -> None:
        """
        Initialise the inventory agent.

        Parameters
        ----------
        inventory_service:
            Inventory application service. When omitted, a default
            InventoryService is created.
        """

        if inventory_service is None:
            inventory_service = InventoryService()

        if not isinstance(
            inventory_service,
            InventoryService,
        ):
            raise TypeError(
                "inventory_service must be an InventoryService."
            )

        self.inventory_service = inventory_service

    def run(
        self,
        inventory: InventorySnapshot,
    ) -> InventoryDecision:
        """
        Execute the inventory agent for one inventory snapshot.

        The agent validates the input and delegates the operational
        decision to InventoryService.

        Parameters
        ----------
        inventory:
            Current inventory state.

        Returns
        -------
        InventoryDecision
            Deterministic inventory recommendation.
        """

        if not isinstance(
            inventory,
            InventorySnapshot,
        ):
            raise TypeError(
                "inventory must be an InventorySnapshot."
            )

        return self.inventory_service.evaluate(
            inventory
        )