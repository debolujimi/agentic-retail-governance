from __future__ import annotations

from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)
from src.agents.inventory.policy import InventoryDecisionPolicy


class InventoryService:
    """
    Application service responsible for evaluating inventory state.

    The service deliberately contains no decision-making logic of its
    own. It delegates inventory decisions to InventoryDecisionPolicy,
    keeping orchestration separate from deterministic business rules.
    """

    def __init__(
        self,
        policy: InventoryDecisionPolicy | None = None,
    ) -> None:
        """
        Initialise the inventory service.

        Parameters
        ----------
        policy:
            Inventory decision policy. When omitted, a default
            InventoryDecisionPolicy is created.
        """

        if policy is None:
            policy = InventoryDecisionPolicy()

        if not isinstance(
            policy,
            InventoryDecisionPolicy,
        ):
            raise TypeError(
                "policy must be an InventoryDecisionPolicy."
            )

        self.policy = policy

    def evaluate(
        self,
        inventory: InventorySnapshot,
    ) -> InventoryDecision:
        """
        Evaluate an inventory snapshot.

        Parameters
        ----------
        inventory:
            Immutable inventory state.

        Returns
        -------
        InventoryDecision
            Deterministic replenishment recommendation.
        """

        if not isinstance(
            inventory,
            InventorySnapshot,
        ):
            raise TypeError(
                "inventory must be an InventorySnapshot."
            )

        return self.policy.evaluate(inventory)
