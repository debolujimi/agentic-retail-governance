from __future__ import annotations

from dataclasses import dataclass

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
    calculate_inventory_decision,
)


@dataclass(frozen=True)
class InventoryDecision:
    sku: str
    current_stock: float
    forecast_demand: float
    reorder_point: float
    quantity: float
    decision: str


class SingleInventoryAgent:
    """
    Deterministic single-agent inventory decision model.

    The agent delegates inventory policy calculations to the
    shared deterministic inventory policy.
    """

    def __init__(
        self,
        config: InventoryPolicyConfig | None = None,
    ) -> None:

        self.config = (
            config
            or InventoryPolicyConfig()
        )

        self.config.validate()

    def decide(
        self,
        sku: str,
        current_stock: float,
        forecast_demand: float,
        daily_demand: float,
    ) -> InventoryDecision:

        policy_decision = calculate_inventory_decision(
            forecast_demand=daily_demand,
            current_stock=current_stock,
            config=self.config,
        )

        return InventoryDecision(
            sku=sku,
            current_stock=current_stock,
            forecast_demand=forecast_demand,
            reorder_point=policy_decision.reorder_point,
            quantity=policy_decision.order_quantity,
            decision=policy_decision.decision,
        )