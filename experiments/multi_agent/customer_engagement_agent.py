from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CustomerAction(str, Enum):
    STANDARD_ENGAGEMENT = "STANDARD_ENGAGEMENT"
    PROMOTE_PRODUCT = "PROMOTE_PRODUCT"
    BACK_IN_STOCK_ALERT = "BACK_IN_STOCK_ALERT"
    RECOMMEND_SUBSTITUTE = "RECOMMEND_SUBSTITUTE"


@dataclass(frozen=True)
class CustomerEngagementResult:
    agent: str
    action: CustomerAction
    message: str
    rationale: str


class CustomerEngagementAgent:
    """
    Specialised customer-engagement agent.

    The agent converts the current operational state into a
    deterministic customer-facing response. The implementation is
    deliberately rule-based to preserve reproducibility during
    experimental evaluation.
    """

    def decide(
        self,
        *,
        inventory_decision: str,
        order_quantity: float,
        pricing_action: str,
        current_stock: float,
        forecast_demand: float,
    ) -> CustomerEngagementResult:

        if order_quantity < 0:
            raise ValueError(
                "order_quantity cannot be negative."
            )

        if current_stock < 0:
            raise ValueError(
                "current_stock cannot be negative."
            )

        if forecast_demand < 0:
            raise ValueError(
                "forecast_demand cannot be negative."
            )

        inventory_decision = str(
            inventory_decision
        ).upper()

        pricing_action = str(
            pricing_action
        ).upper()

        # ---------------------------------------------------------
        # Product unavailable or severe stock pressure
        # ---------------------------------------------------------

        if (
            current_stock <= 0
            and forecast_demand > 0
        ):
            return CustomerEngagementResult(
                agent="customer_engagement",
                action=CustomerAction.RECOMMEND_SUBSTITUTE,
                message=(
                    "Recommended alternative product "
                    "while the requested item is unavailable."
                ),
                rationale=(
                    "Current stock is unavailable while "
                    "positive demand remains."
                ),
            )

        # ---------------------------------------------------------
        # Replenishment initiated
        # ---------------------------------------------------------

        if (
            inventory_decision == "ORDER"
            and order_quantity > 0
            and current_stock < forecast_demand
        ):
            return CustomerEngagementResult(
                agent="customer_engagement",
                action=CustomerAction.BACK_IN_STOCK_ALERT,
                message=(
                    "Customer can be notified when "
                    "replenishment restores availability."
                ),
                rationale=(
                    "Inventory replenishment has been initiated "
                    "under stock pressure."
                ),
            )

        # ---------------------------------------------------------
        # Promotional engagement
        # ---------------------------------------------------------

        if pricing_action == "REDUCE_PRICE":
            return CustomerEngagementResult(
                agent="customer_engagement",
                action=CustomerAction.PROMOTE_PRODUCT,
                message=(
                    "Promote the product using the "
                    "recommended reduced price."
                ),
                rationale=(
                    "The pricing agent identified conditions "
                    "appropriate for a promotional response."
                ),
            )

        # ---------------------------------------------------------
        # Normal engagement
        # ---------------------------------------------------------

        return CustomerEngagementResult(
            agent="customer_engagement",
            action=CustomerAction.STANDARD_ENGAGEMENT,
            message=(
                "Continue standard customer engagement."
            ),
            rationale=(
                "No stock, replenishment, or pricing condition "
                "requires specialised customer intervention."
            ),
        )