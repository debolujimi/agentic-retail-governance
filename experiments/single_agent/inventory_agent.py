from __future__ import annotations

from dataclasses import dataclass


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

    The agent combines demand forecast, current inventory,
    lead-time demand and safety stock to determine whether
    replenishment is required.
    """

    def __init__(
        self,
        safety_stock: float = 10.0,
        lead_time: int = 3,
    ) -> None:

        if safety_stock < 0:
            raise ValueError(
                "safety_stock must be non-negative."
            )

        if lead_time <= 0:
            raise ValueError(
                "lead_time must be positive."
            )

        self.safety_stock = safety_stock
        self.lead_time = lead_time

    def decide(
        self,
        sku: str,
        current_stock: float,
        forecast_demand: float,
        daily_demand: float,
    ) -> InventoryDecision:

        reorder_point = (
            daily_demand * self.lead_time
            + self.safety_stock
        )

        if current_stock < reorder_point:

            quantity = max(
                forecast_demand + self.safety_stock
                - current_stock,
                0.0,
            )

            decision = "ORDER"

        else:

            quantity = 0.0
            decision = "HOLD"

        return InventoryDecision(
            sku=sku,
            current_stock=current_stock,
            forecast_demand=forecast_demand,
            reorder_point=reorder_point,
            quantity=quantity,
            decision=decision,
        )