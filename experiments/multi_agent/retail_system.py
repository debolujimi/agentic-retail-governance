from __future__ import annotations

from dataclasses import dataclass

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
    calculate_inventory_decision,
)

from experiments.multi_agent.customer_engagement_agent import (
    CustomerEngagementAgent,
)

from experiments.multi_agent.pricing_agent import (
    PricingAgent,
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
            sum(demand)
            / len(demand)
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

        if quantity < 0:
            raise ValueError(
                "Procurement quantity cannot be negative."
            )

        decision = (
            "PROCURE"
            if quantity > 0
            else "NO_PROCUREMENT"
        )

        return AgentResult(
            agent="procurement",
            decision=decision,
            value=quantity,
        )


class RetailMultiAgentSystem:
    """
    Five-agent experimental retail system.

    Operational agents:
    1. Demand Sensing Agent
    2. Inventory Management Agent
    3. Procurement Agent
    4. Pricing Agent
    5. Customer Engagement Agent

    The system remains deterministic to preserve experimental
    reproducibility.
    """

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

        self.pricing_agent = (
            PricingAgent()
        )

        self.customer_agent = (
            CustomerEngagementAgent()
        )

    def execute(
        self,
        demand: list[float],
        current_stock: float,
        current_price: float = 100.0,
    ) -> dict:

        if current_stock < 0:
            raise ValueError(
                "current_stock cannot be negative."
            )

        if current_price <= 0:
            raise ValueError(
                "current_price must be positive."
            )

        # ---------------------------------------------------------
        # Agent 1: Demand sensing
        # ---------------------------------------------------------

        forecast = (
            self.demand_agent.forecast(
                demand
            )
        )

        # ---------------------------------------------------------
        # Agent 2: Inventory management
        # ---------------------------------------------------------

        inventory = (
            self.inventory_agent.decide(
                current_stock=current_stock,
                forecast=forecast.value,
            )
        )

        # ---------------------------------------------------------
        # Agent 3: Procurement
        # ---------------------------------------------------------

        procurement = (
            self.procurement_agent.execute(
                inventory.value
            )
        )

        # ---------------------------------------------------------
        # Agent 4: Pricing
        #
        # Pricing receives the same demand forecast and inventory
        # state but performs a functionally distinct decision.
        # ---------------------------------------------------------

        pricing = (
            self.pricing_agent.decide(
                current_price=current_price,
                forecast_demand=forecast.value,
                current_stock=current_stock,
            )
        )

        # ---------------------------------------------------------
        # Agent 5: Customer engagement
        #
        # Customer engagement responds to the combined downstream
        # operational state.
        # ---------------------------------------------------------

        customer = (
            self.customer_agent.decide(
                inventory_decision=inventory.decision,
                order_quantity=inventory.value,
                pricing_action=pricing.action.value,
                current_stock=current_stock,
                forecast_demand=forecast.value,
            )
        )

        return {
            # Demand
            "forecast": forecast.value,

            # Inventory
            "inventory_decision": inventory.decision,
            "order_quantity": inventory.value,

            # Procurement
            "procurement_decision":
                procurement.decision,

            # Pricing
            "pricing_action":
                pricing.action.value,
            "current_price":
                pricing.current_price,
            "recommended_price":
                pricing.recommended_price,
            "price_change":
                pricing.price_change,
            "price_change_pct":
                pricing.price_change_pct,

            # Customer engagement
            "customer_action":
                customer.action.value,
            "customer_message":
                customer.message,
        }