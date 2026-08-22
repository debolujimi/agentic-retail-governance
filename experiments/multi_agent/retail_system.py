from __future__ import annotations

from dataclasses import dataclass

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
    calculate_inventory_decision,
)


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

        forecast = (
            sum(demand) / len(demand)
        )

        return AgentResult(
            agent="demand_sensing",
            decision="FORECAST",
            value=forecast,
        )


class InventoryAgent:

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
        current_stock: float,
        forecast: float,
    ) -> AgentResult:

        decision = calculate_inventory_decision(
            forecast_demand=forecast,
            current_stock=current_stock,
            config=self.config,
        )

        return AgentResult(
            agent="inventory",
            decision=decision.decision,
            value=decision.order_quantity,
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

    def __init__(
        self,
        config: InventoryPolicyConfig | None = None,
    ) -> None:

        self.config = (
            config
            or InventoryPolicyConfig()
        )

        self.demand_agent = (
            DemandSensingAgent()
        )

        self.inventory_agent = (
            InventoryAgent(
                config=self.config
            )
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