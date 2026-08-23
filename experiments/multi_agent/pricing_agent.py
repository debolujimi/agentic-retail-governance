from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PricingAction(str, Enum):
    KEEP_PRICE = "KEEP_PRICE"
    INCREASE_PRICE = "INCREASE_PRICE"
    REDUCE_PRICE = "REDUCE_PRICE"


@dataclass(frozen=True)
class PricingResult:
    agent: str
    action: PricingAction
    current_price: float
    recommended_price: float
    price_change: float
    price_change_pct: float
    rationale: str


@dataclass(frozen=True)
class PricingPolicyConfig:
    demand_pressure_threshold: float = 1.20
    excess_stock_threshold: float = 6.00
    increase_rate: float = 0.05
    reduction_rate: float = 0.05

    def validate(self) -> None:
        if self.demand_pressure_threshold <= 0:
            raise ValueError(
                "demand_pressure_threshold must be positive."
            )

        if self.excess_stock_threshold <= 0:
            raise ValueError(
                "excess_stock_threshold must be positive."
            )

        if not 0 <= self.increase_rate < 1:
            raise ValueError(
                "increase_rate must be between 0 and 1."
            )

        if not 0 <= self.reduction_rate < 1:
            raise ValueError(
                "reduction_rate must be between 0 and 1."
            )


class PricingAgent:
    """
    Specialised retail pricing agent.

    The agent recommends a price response using forecast demand
    and inventory availability. The implementation is deliberately
    deterministic so that experimental runs are reproducible.
    """

    def __init__(
        self,
        config: PricingPolicyConfig | None = None,
    ) -> None:

        self.config = (
            config
            or PricingPolicyConfig()
        )

        self.config.validate()

    def decide(
        self,
        current_price: float,
        forecast_demand: float,
        current_stock: float,
    ) -> PricingResult:

        if current_price <= 0:
            raise ValueError(
                "current_price must be positive."
            )

        if forecast_demand < 0:
            raise ValueError(
                "forecast_demand cannot be negative."
            )

        if current_stock < 0:
            raise ValueError(
                "current_stock cannot be negative."
            )

        if forecast_demand == 0:
            demand_stock_ratio = 0.0
        else:
            demand_stock_ratio = (
                forecast_demand
                / max(current_stock, 1.0)
            )

        if (
            demand_stock_ratio
            >= self.config.demand_pressure_threshold
        ):
            action = PricingAction.INCREASE_PRICE

            recommended_price = (
                current_price
                * (1 + self.config.increase_rate)
            )

            rationale = (
                "Forecast demand is high relative to "
                "available inventory."
            )

        elif (
            forecast_demand > 0
            and current_stock
            >= (
                forecast_demand
                * self.config.excess_stock_threshold
            )
        ):
            action = PricingAction.REDUCE_PRICE

            recommended_price = (
                current_price
                * (1 - self.config.reduction_rate)
            )

            rationale = (
                "Available inventory is high relative "
                "to forecast demand."
            )

        else:
            action = PricingAction.KEEP_PRICE

            recommended_price = current_price

            rationale = (
                "Demand and inventory conditions do not "
                "justify a price adjustment."
            )

        recommended_price = round(
            recommended_price,
            2,
        )

        price_change = round(
            recommended_price - current_price,
            2,
        )

        price_change_pct = round(
            (
                price_change
                / current_price
            )
            * 100,
            2,
        )

        return PricingResult(
            agent="pricing",
            action=action,
            current_price=current_price,
            recommended_price=recommended_price,
            price_change=price_change,
            price_change_pct=price_change_pct,
            rationale=rationale,
        )