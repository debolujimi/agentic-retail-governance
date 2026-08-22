from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ForecastPoint:
    """
    Represents a single forecasted observation.
    """

    date: datetime
    prediction: float


@dataclass(frozen=True)
class ForecastResult:
    """
    Standardised result returned by a forecasting model.
    """

    item_id: str
    store_id: str
    horizon: int
    method: str
    predictions: list[ForecastPoint]