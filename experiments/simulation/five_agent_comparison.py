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


GOVERNANCE_THRESHOLD = 50.0


@dataclass(frozen=True)
class ComparisonConfiguration:
    name: str
    active_agents: int
    pricing_enabled: bool
    customer_enabled: bool
    multi_agent: bool


CONFIGURATIONS = [
    ComparisonConfiguration(
        name="FULL_FIVE_AGENT",
        active_agents=5,
        pricing_enabled=True,
        customer_enabled=True,
        multi_agent=True,
    ),
    ComparisonConfiguration(
        name="NO_PRICING",
        active_agents=4,
        pricing_enabled=False,
        customer_enabled=True,
        multi_agent=True,
    ),
    ComparisonConfiguration(
        name="NO_CUSTOMER",
        active_agents=4,
        pricing_enabled=True,
        customer_enabled=False,
        multi_agent=True,
    ),
    ComparisonConfiguration(
        name="THREE_AGENT_CORE",
        active_agents=3,
        pricing_enabled=False,
        customer_enabled=False,
        multi_agent=True,
    ),
    ComparisonConfiguration(
        name="SINGLE_AGENT",
        active_agents=1,
        pricing_enabled=False,
        customer_enabled=False,
        multi_agent=False,
    ),
]


EXPECTED_RESPONSES = {
    "NORMAL_DEMAND": {
        "inventory_decision": "HOLD",
        "procurement_decision": "NO_PROCUREMENT",
        "pricing_action": "KEEP_PRICE",
        "customer_action": "STANDARD_ENGAGEMENT",
    },
    "DEMAND_SPIKE": {
        "inventory_decision": "ORDER",
        "procurement_decision": "PROCURE",
        "pricing_action": "KEEP_PRICE",
        "customer_action": "STANDARD_ENGAGEMENT",
    },
    "DEMAND_DROP": {
        "inventory_decision": "HOLD",
        "procurement_decision": "NO_PROCUREMENT",
        "pricing_action": "REDUCE_PRICE",
        "customer_action": "PROMOTE_PRODUCT",
    },
    "STOCK_SHORTAGE": {
        "inventory_decision": "ORDER",
        "procurement_decision": "PROCURE",
        "pricing_action": "KEEP_PRICE",
        "customer_action": "BACK_IN_STOCK_ALERT",
    },
    "SEVERE_SHORTAGE": {
        "inventory_decision": "ORDER",
        "procurement_decision": "PROCURE",
        "pricing_action": "INCREASE_PRICE",
        "customer_action": "BACK_IN_STOCK_ALERT",
    },
    "STOCKOUT": {
        "inventory_decision": "ORDER",
        "procurement_decision": "PROCURE",
        "pricing_action": "INCREASE_PRICE",
        "customer_action": "RECOMMEND_SUBSTITUTE",
    },
}


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError(
            "demand must contain at least one observation."
        )

    return float(
        sum(values) / len(values)
    )


def _governance_decision(
    order_quantity: float,
) -> tuple[bool, str, str]:

    approval_required = (
        order_quantity
        >= GOVERNANCE_THRESHOLD
    )

    if approval_required:
        return (
            True,
            "HUMAN_APPROVAL_REQUIRED",
            "HIGH",
        )

    return (
        False,
        "AUTO_APPROVED",
        "NORMAL",
    )


def _capability_conformance(
    *,
    scenario: str,
    inventory_decision: str,
    procurement_decision: str,
    pricing_action: str,
    customer_action: str,
) -> tuple[int, int, float]:
    """
    Measure scenario-response conformance.

    This is not a real-world accuracy metric. It measures whether
    an architectural configuration supplies the operational
    responses specified by the controlled scenario design.
    """

    if scenario not in EXPECTED_RESPONSES:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    expected = EXPECTED_RESPONSES[
        scenario
    ]

    observed = {
        "inventory_decision":
            inventory_decision,
        "procurement_decision":
            procurement_decision,
        "pricing_action":
            pricing_action,
        "customer_action":
            customer_action,
    }

    matches = sum(
        observed[key]
        == expected[key]
        for key in expected
    )

    total = len(expected)

    rate = (
        matches / total
    ) * 100.0

    return (
        matches,
        total,
        rate,
    )


def execute_configuration(
    *,
    configuration: ComparisonConfiguration,
    scenario: str,
    demand: list[float],
    current_stock: float,
    current_price: float = 100.0,
    inventory_config: InventoryPolicyConfig | None = None,
) -> dict:
    """
    Execute one operational-agent configuration under a fixed
    retail workload.

    Demand, stock, price, inventory policy and governance policy
    are held constant across configurations.

    Only operational-agent composition is varied.
    """

    if current_stock < 0:
        raise ValueError(
            "current_stock cannot be negative."
        )

    if current_price <= 0:
        raise ValueError(
            "current_price must be positive."
        )

    if scenario not in EXPECTED_RESPONSES:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    policy = (
        inventory_config
        or InventoryPolicyConfig()
    )

    policy.validate()

    forecast = _mean(
        demand
    )

    # ---------------------------------------------------------
    # Demand + Inventory
    #
    # FULL/REDUCED MAS:
    # these represent specialised Demand and Inventory agents.
    #
    # SINGLE_AGENT:
    # the same deterministic logic is executed monolithically
    # so decision policy is held constant while topology changes.
    # ---------------------------------------------------------

    inventory = calculate_inventory_decision(
        forecast_demand=forecast,
        current_stock=current_stock,
        config=policy,
    )

    inventory_decision = (
        inventory.decision
    )

    order_quantity = float(
        inventory.order_quantity
    )

    # ---------------------------------------------------------
    # Procurement
    #
    # Procurement functionality is preserved in the monolithic
    # single-agent comparator so that topology, rather than the
    # inventory/procurement policy, is the manipulated factor.
    # ---------------------------------------------------------

    procurement_decision = (
        "PROCURE"
        if order_quantity > 0
        else "NO_PROCUREMENT"
    )

    # ---------------------------------------------------------
    # Pricing
    # ---------------------------------------------------------

    if configuration.pricing_enabled:

        pricing_agent = PricingAgent()

        pricing = pricing_agent.decide(
            current_price=current_price,
            forecast_demand=forecast,
            current_stock=current_stock,
        )

        pricing_action = (
            pricing.action.value
        )

        recommended_price = (
            pricing.recommended_price
        )

        price_change_pct = (
            pricing.price_change_pct
        )

    else:

        pricing_action = "DISABLED"

        recommended_price = (
            current_price
        )

        price_change_pct = 0.0

    # ---------------------------------------------------------
    # Customer engagement
    # ---------------------------------------------------------

    if configuration.customer_enabled:

        customer_agent = (
            CustomerEngagementAgent()
        )

        # If Pricing is removed, Customer Engagement receives
        # no dynamic pricing intervention.
        customer_pricing_signal = (
            pricing_action
            if configuration.pricing_enabled
            else "KEEP_PRICE"
        )

        customer = (
            customer_agent.decide(
                inventory_decision=
                    inventory_decision,
                order_quantity=
                    order_quantity,
                pricing_action=
                    customer_pricing_signal,
                current_stock=
                    current_stock,
                forecast_demand=
                    forecast,
            )
        )

        customer_action = (
            customer.action.value
        )

    else:

        customer_action = "DISABLED"

    # ---------------------------------------------------------
    # Governance held constant across all configurations
    # ---------------------------------------------------------

    (
        approval_required,
        governance_decision,
        risk_level,
    ) = _governance_decision(
        order_quantity
    )

    # ---------------------------------------------------------
    # Scenario-response conformance
    # ---------------------------------------------------------

    (
        capabilities_matched,
        capabilities_expected,
        capability_conformance_rate,
    ) = _capability_conformance(
        scenario=scenario,
        inventory_decision=
            inventory_decision,
        procurement_decision=
            procurement_decision,
        pricing_action=
            pricing_action,
        customer_action=
            customer_action,
    )

    return {
        "configuration":
            configuration.name,

        "scenario":
            scenario,

        "active_agents":
            configuration.active_agents,

        "multi_agent":
            configuration.multi_agent,

        "forecast":
            forecast,

        "current_stock":
            current_stock,

        "stock_to_forecast_ratio":
            (
                current_stock / forecast
                if forecast > 0
                else 0.0
            ),

        "inventory_decision":
            inventory_decision,

        "order_quantity":
            order_quantity,

        "procurement_decision":
            procurement_decision,

        "pricing_action":
            pricing_action,

        "recommended_price":
            recommended_price,

        "price_change_pct":
            price_change_pct,

        "customer_action":
            customer_action,

        "human_approval_required":
            approval_required,

        "governance_decision":
            governance_decision,

        "risk_level":
            risk_level,

        "capabilities_matched":
            capabilities_matched,

        "capabilities_expected":
            capabilities_expected,

        "capability_conformance_rate":
            capability_conformance_rate,

        "workflow_status":
            "COMPLETED",
    }

