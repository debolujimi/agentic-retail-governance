from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.agents.inventory.actions import (
    InventoryAction,
    InventoryActionService,
)
from src.agents.inventory.agent import InventoryAgent
from src.agents.inventory.forecaster import InventoryForecastAdapter
from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)
from src.forecasting.service import ForecastingService


@dataclass(frozen=True)
class InventoryWorkflowResult:
    """
    Complete result produced by the inventory workflow.

    The result preserves each major stage of the inventory
    decision pipeline so that downstream systems can inspect,
    explain, approve, or audit the recommendation.
    """

    snapshot: InventorySnapshot
    decision: InventoryDecision
    action: InventoryAction


class InventoryWorkflow:
    """
    End-to-end orchestration layer for inventory operations.

    The workflow coordinates:

        1. Demand forecasting.
        2. Inventory snapshot construction.
        3. Inventory decision evaluation.
        4. Operational action generation.

    The workflow deliberately contains no inventory business rules.
    Those remain encapsulated within the forecasting, policy,
    service, and action layers.
    """

    def __init__(
        self,
        forecasting_service: ForecastingService,
        inventory_agent: InventoryAgent | None = None,
        action_service: InventoryActionService | None = None,
    ) -> None:
        """
        Initialise the inventory workflow.
        """

        if not isinstance(
            forecasting_service,
            ForecastingService,
        ):
            raise TypeError(
                "forecasting_service must be a ForecastingService."
            )

        if inventory_agent is None:
            inventory_agent = InventoryAgent()

        if not isinstance(
            inventory_agent,
            InventoryAgent,
        ):
            raise TypeError(
                "inventory_agent must be an InventoryAgent."
            )

        if action_service is None:
            action_service = InventoryActionService()

        if not isinstance(
            action_service,
            InventoryActionService,
        ):
            raise TypeError(
                "action_service must be an InventoryActionService."
            )

        self.forecasting_service = forecasting_service
        self.forecast_adapter = InventoryForecastAdapter(
            forecasting_service=forecasting_service,
        )
        self.inventory_agent = inventory_agent
        self.action_service = action_service

    def run(
        self,
        df: pd.DataFrame,
        sku: str,
        current_stock: float,
        lead_time_days: int,
        safety_stock: float,
        reorder_point: float,
        horizon: int,
        methods: list[str] | None = None,
        metric: str = "mae",
        sales_column: str = "sales",
    ) -> InventoryWorkflowResult:
        """
        Execute the complete inventory workflow.
        """

        snapshot = self.forecast_adapter.build_snapshot(
            df=df,
            sku=sku,
            current_stock=current_stock,
            lead_time_days=lead_time_days,
            safety_stock=safety_stock,
            reorder_point=reorder_point,
            horizon=horizon,
            methods=methods,
            metric=metric,
            sales_column=sales_column,
        )

        decision = self.inventory_agent.run(
            snapshot
        )

        action = self.action_service.create_action(
            decision
        )

        return InventoryWorkflowResult(
            snapshot=snapshot,
            decision=decision,
            action=action,
        )