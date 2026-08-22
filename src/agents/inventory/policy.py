from __future__ import annotations

from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)


class InventoryDecisionPolicy:
    """
    Deterministic policy for converting inventory state into an
    operational replenishment recommendation.
    """

    def __init__(
        self,
        monitor_threshold: float = 1.25,
    ) -> None:
        """
        Initialise the inventory decision policy.
        """

        if monitor_threshold <= 1.0:
            raise ValueError(
                "Monitor threshold must be greater than 1."
            )

        self.monitor_threshold = monitor_threshold

    def evaluate(
        self,
        inventory: InventorySnapshot,
    ) -> InventoryDecision:
        """
        Evaluate inventory state and produce a decision.
        """

        if not isinstance(
            inventory,
            InventorySnapshot,
        ):
            raise TypeError(
                "inventory must be an InventorySnapshot."
            )

        reorder_point = inventory.reorder_point

        monitor_boundary = (
            reorder_point
            * self.monitor_threshold
        )

        if inventory.current_stock <= reorder_point:

            recommended_quantity = max(
                0.0,
                (
                    inventory.forecast_demand
                    + inventory.safety_stock
                    - inventory.current_stock
                ),
            )

            return InventoryDecision(
                sku=inventory.sku,
                decision="ORDER",
                recommended_quantity=float(
                    recommended_quantity
                ),
                urgency="HIGH",
                rationale=(
                    "Current inventory is at or below "
                    "the reorder point."
                ),
            )

        if inventory.current_stock <= monitor_boundary:

            return InventoryDecision(
                sku=inventory.sku,
                decision="MONITOR",
                recommended_quantity=0.0,
                urgency="MEDIUM",
                rationale=(
                    "Current inventory is above the reorder "
                    "point but approaching the monitoring "
                    "threshold."
                ),
            )

        return InventoryDecision(
            sku=inventory.sku,
            decision="NO_ACTION",
            recommended_quantity=0.0,
            urgency="LOW",
            rationale=(
                "Current inventory is comfortably above "
                "the reorder threshold."
            ),
        )