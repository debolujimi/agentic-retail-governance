from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentResult:
    agent: str
    decision: str
    value: float


class DemandSensingAgent:

    def forecast(
        self,
        demand: list[float],
    ) -> AgentResult:

        if not demand:
            raise ValueError(
                "Demand history cannot be empty."
            )

        forecast = sum(demand) / len(demand)

        return AgentResult(
            agent="demand_sensing",
            decision="FORECAST",
            value=forecast,
        )


class InventoryAgent:

    def decide(
        self,
        current_stock: float,
        forecast: float,
        safety_stock: float = 10.0,
    ) -> AgentResult:

        reorder_point = (
            forecast + safety_stock
        )

        if current_stock < reorder_point:

            quantity = (
                reorder_point
                - current_stock
            )

            return AgentResult(
                agent="inventory",
                decision="ORDER",
                value=quantity,
            )

        return AgentResult(
            agent="inventory",
            decision="HOLD",
            value=0.0,
        )


class ProcurementAgent:

    def execute(
        self,
        quantity: float,
    ) -> AgentResult:

        return AgentResult(
            agent="procurement",
            decision="PROCURE",
            value=quantity,
        )


class RetailMultiAgentSystem:

    def __init__(self) -> None:

        self.demand_agent = (
            DemandSensingAgent()
        )

        self.inventory_agent = (
            InventoryAgent()
        )

        self.procurement_agent = (
            ProcurementAgent()
        )

    def execute(
        self,
        demand: list[float],
        current_stock: float,
    ) -> dict:

        forecast = (
            self.demand_agent.forecast(
                demand
            )
        )

        inventory = (
            self.inventory_agent.decide(
                current_stock=current_stock,
                forecast=forecast.value,
            )
        )

        procurement = (
            self.procurement_agent.execute(
                inventory.value
            )
        )

        return {
            "forecast": forecast.value,
            "inventory_decision": inventory.decision,
            "order_quantity": inventory.value,
            "procurement_decision": procurement.decision,
        }