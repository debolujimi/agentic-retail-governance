from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InventoryPolicyConfig:
    """
    Configuration parameters for deterministic inventory decisions.
    """

    lead_time_days: int = 3
    safety_stock_factor: float = 0.50
    target_coverage_days: int = 7

    def validate(self) -> None:
        if self.lead_time_days <= 0:
            raise ValueError(
                "lead_time_days must be greater than zero."
            )

        if self.safety_stock_factor < 0:
            raise ValueError(
                "safety_stock_factor cannot be negative."
            )

        if self.target_coverage_days <= 0:
            raise ValueError(
                "target_coverage_days must be greater than zero."
            )


@dataclass(frozen=True)
class InventoryDecision:
    """
    Result produced by the inventory policy.
    """

    decision: str
    order_quantity: float
    reorder_point: float
    target_stock: float

    @property
    def should_order(self) -> bool:
        return self.decision == "ORDER"


def calculate_inventory_decision(
    forecast_demand: float,
    current_stock: float,
    config: InventoryPolicyConfig,
) -> InventoryDecision:
    """
    Calculate a deterministic inventory replenishment decision.

    Parameters
    ----------
    forecast_demand:
        Expected daily demand.

    current_stock:
        Current inventory level.

    config:
        Inventory policy configuration.
    """

    if forecast_demand < 0:
        raise ValueError(
            "forecast_demand cannot be negative."
        )

    if current_stock < 0:
        raise ValueError(
            "current_stock cannot be negative."
        )

    config.validate()

    lead_time_demand = (
        forecast_demand
        * config.lead_time_days
    )

    safety_stock = (
        forecast_demand
        * config.safety_stock_factor
        * config.lead_time_days
    )

    reorder_point = (
        lead_time_demand
        + safety_stock
    )

    target_stock = (
        forecast_demand
        * config.target_coverage_days
    )

    order_quantity = max(
        target_stock - current_stock,
        0.0,
    )

    if current_stock < reorder_point:
        decision = "ORDER"
    else:
        decision = "HOLD"
        order_quantity = 0.0

    return InventoryDecision(
        decision=decision,
        order_quantity=order_quantity,
        reorder_point=reorder_point,
        target_stock=target_stock,
    )