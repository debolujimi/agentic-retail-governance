from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InventorySnapshot:
    """
    Immutable representation of the inventory state used for
    an inventory decision.

    Parameters
    ----------
    sku:
        Stock-keeping unit identifier.

    current_stock:
        Current available inventory quantity.

    forecast_demand:
        Forecast demand for the relevant planning period.

    lead_time_days:
        Expected replenishment lead time in days.

    safety_stock:
        Minimum buffer inventory required to absorb uncertainty.

    reorder_point:
        Inventory level at which replenishment should normally
        be initiated.
    """

    sku: str
    current_stock: float
    forecast_demand: float
    lead_time_days: int
    safety_stock: float
    reorder_point: float

    def __post_init__(self) -> None:
        if not self.sku or not self.sku.strip():
            raise ValueError(
                "SKU cannot be empty."
            )

        if self.current_stock < 0:
            raise ValueError(
                "Current stock cannot be negative."
            )

        if self.forecast_demand < 0:
            raise ValueError(
                "Forecast demand cannot be negative."
            )

        if self.lead_time_days < 0:
            raise ValueError(
                "Lead time cannot be negative."
            )

        if self.safety_stock < 0:
            raise ValueError(
                "Safety stock cannot be negative."
            )

        if self.reorder_point < 0:
            raise ValueError(
                "Reorder point cannot be negative."
            )


@dataclass(frozen=True)
class InventoryDecision:
    """
    Structured inventory recommendation produced by the
    inventory decision layer.

    Parameters
    ----------
    sku:
        Stock-keeping unit identifier.

    decision:
        Recommended action.

    recommended_quantity:
        Quantity recommended for replenishment.

    urgency:
        Operational urgency of the recommendation.

    rationale:
        Human-readable explanation of the recommendation.
    """

    sku: str
    decision: str
    recommended_quantity: float
    urgency: str
    rationale: str

    VALID_DECISIONS = {
        "ORDER",
        "MONITOR",
        "NO_ACTION",
    }

    VALID_URGENCY = {
        "LOW",
        "MEDIUM",
        "HIGH",
    }

    def __post_init__(self) -> None:
        if not self.sku or not self.sku.strip():
            raise ValueError(
                "SKU cannot be empty."
            )

        if self.decision not in self.VALID_DECISIONS:
            raise ValueError(
                f"Invalid inventory decision: "
                f"{self.decision}"
            )

        if self.urgency not in self.VALID_URGENCY:
            raise ValueError(
                f"Invalid urgency: "
                f"{self.urgency}"
            )

        if self.recommended_quantity < 0:
            raise ValueError(
                "Recommended quantity cannot be negative."
            )

        if not self.rationale or not self.rationale.strip():
            raise ValueError(
                "Rationale cannot be empty."
            )