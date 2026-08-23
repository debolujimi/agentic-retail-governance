from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from experiments.multi_agent.retail_system import (
    RetailMultiAgentSystem,
)

from src.graph.state import RetailState


SYSTEM = RetailMultiAgentSystem()


def demand_node(
    state: RetailState,
) -> RetailState:
    demand = state.get(
        "sales_data",
        [],
    )

    if not demand:
        raise ValueError(
            "sales_data must contain demand observations."
        )

    forecast = (
        SYSTEM.demand_agent.forecast(
            list(demand)
        )
    )

    trace = list(
        state.get(
            "decision_trace",
            [],
        )
    )

    trace.append(
        {
            "agent": "demand_sensing",
            "decision": forecast.decision,
            "value": forecast.value,
        }
    )

    return {
        **state,
        "demand_forecast": forecast.value,
        "decision_trace": trace,
    }


def inventory_node(
    state: RetailState,
) -> RetailState:
    inventory_data = (
        state.get(
            "inventory_data",
            {},
        )
    )

    current_stock = float(
        inventory_data.get(
            "current_stock",
            0.0,
        )
    )

    forecast = float(
        state["demand_forecast"]
    )

    result = (
        SYSTEM.inventory_agent.decide(
            current_stock=current_stock,
            forecast=forecast,
        )
    )

    trace = list(
        state.get(
            "decision_trace",
            [],
        )
    )

    trace.append(
        {
            "agent": "inventory",
            "decision": result.decision,
            "value": result.value,
        }
    )

    return {
        **state,
        "inventory_recommendation": {
            "decision": result.decision,
            "order_quantity": result.value,
        },
        "decision_trace": trace,
    }


def pricing_node(
    state: RetailState,
) -> RetailState:
    pricing_data = (
        state.get(
            "pricing_data",
            {},
        )
    )

    inventory_data = (
        state.get(
            "inventory_data",
            {},
        )
    )

    current_price = float(
        pricing_data.get(
            "current_price",
            100.0,
        )
    )

    current_stock = float(
        inventory_data.get(
            "current_stock",
            0.0,
        )
    )

    forecast = float(
        state["demand_forecast"]
    )

    result = (
        SYSTEM.pricing_agent.decide(
            current_price=current_price,
            forecast_demand=forecast,
            current_stock=current_stock,
        )
    )

    trace = list(
        state.get(
            "decision_trace",
            [],
        )
    )

    trace.append(
        {
            "agent": "pricing",
            "decision": result.action.value,
            "value": result.recommended_price,
        }
    )

    return {
        **state,
        "pricing_recommendation": {
            "action": result.action.value,
            "current_price": result.current_price,
            "recommended_price":
                result.recommended_price,
            "price_change":
                result.price_change,
            "price_change_pct":
                result.price_change_pct,
            "rationale":
                result.rationale,
        },
        "decision_trace": trace,
    }


def procurement_node(
    state: RetailState,
) -> RetailState:
    inventory = (
        state[
            "inventory_recommendation"
        ]
    )

    quantity = float(
        inventory[
            "order_quantity"
        ]
    )

    result = (
        SYSTEM.procurement_agent.execute(
            quantity
        )
    )

    trace = list(
        state.get(
            "decision_trace",
            [],
        )
    )

    trace.append(
        {
            "agent": "procurement",
            "decision": result.decision,
            "value": result.value,
        }
    )

    return {
        **state,
        "procurement_recommendation": {
            "decision": result.decision,
            "quantity": result.value,
        },
        "decision_trace": trace,
    }


def customer_node(
    state: RetailState,
) -> RetailState:
    inventory = (
        state[
            "inventory_recommendation"
        ]
    )

    pricing = (
        state[
            "pricing_recommendation"
        ]
    )

    inventory_data = (
        state.get(
            "inventory_data",
            {},
        )
    )

    result = (
        SYSTEM.customer_agent.decide(
            inventory_decision=(
                inventory[
                    "decision"
                ]
            ),
            order_quantity=float(
                inventory[
                    "order_quantity"
                ]
            ),
            pricing_action=(
                pricing[
                    "action"
                ]
            ),
            current_stock=float(
                inventory_data.get(
                    "current_stock",
                    0.0,
                )
            ),
            forecast_demand=float(
                state[
                    "demand_forecast"
                ]
            ),
        )
    )

    trace = list(
        state.get(
            "decision_trace",
            [],
        )
    )

    trace.append(
        {
            "agent":
                "customer_engagement",
            "decision":
                result.action.value,
            "value":
                result.message,
        }
    )

    return {
        **state,
        "customer_recommendation": {
            "action": result.action.value,
            "message": result.message,
            "rationale": result.rationale,
        },
        "decision_trace": trace,
    }


def governance_node(
    state: RetailState,
) -> RetailState:
    inventory = (
        state[
            "inventory_recommendation"
        ]
    )

    quantity = float(
        inventory[
            "order_quantity"
        ]
    )

    approval_required = (
        quantity >= 50.0
    )

    trace = list(
        state.get(
            "decision_trace",
            [],
        )
    )

    trace.append(
        {
            "agent": "governance",
            "decision": (
                "HUMAN_APPROVAL_REQUIRED"
                if approval_required
                else "AUTO_APPROVED"
            ),
            "value": quantity,
        }
    )

    return {
        **state,
        "human_approval_required":
            approval_required,
        "risk_level": (
            "HIGH"
            if approval_required
            else "NORMAL"
        ),
        "decision_trace": trace,
    }


def resilience_node(
    state: RetailState,
) -> RetailState:
    warnings = list(
        state.get(
            "warnings",
            [],
        )
    )

    errors = list(
        state.get(
            "errors",
            [],
        )
    )

    workflow_status = (
        "COMPLETED"
        if not errors
        else "RECOVERY_REQUIRED"
    )

    return {
        **state,
        "warnings": warnings,
        "errors": errors,
        "workflow_status":
            workflow_status,
    }


builder = StateGraph(
    RetailState
)

builder.add_node(
    "demand_sensing",
    demand_node,
)

builder.add_node(
    "inventory",
    inventory_node,
)

builder.add_node(
    "pricing",
    pricing_node,
)

builder.add_node(
    "procurement",
    procurement_node,
)

builder.add_node(
    "customer_engagement",
    customer_node,
)

builder.add_node(
    "governance",
    governance_node,
)

builder.add_node(
    "resilience",
    resilience_node,
)


builder.add_edge(
    START,
    "demand_sensing",
)

builder.add_edge(
    "demand_sensing",
    "inventory",
)

builder.add_edge(
    "inventory",
    "pricing",
)

builder.add_edge(
    "pricing",
    "procurement",
)

builder.add_edge(
    "procurement",
    "customer_engagement",
)

builder.add_edge(
    "customer_engagement",
    "governance",
)

builder.add_edge(
    "governance",
    "resilience",
)

builder.add_edge(
    "resilience",
    END,
)


graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "request":
                "Evaluate retail operations",
            "sales_data":
                [
                    40.0,
                    45.0,
                    50.0,
                    55.0,
                    60.0,
                    65.0,
                    70.0,
                ],
            "inventory_data": {
                "current_stock":
                    20.0,
            },
            "pricing_data": {
                "current_price":
                    100.0,
            },
            "decision_trace": [],
            "warnings": [],
            "errors": [],
        }
    )

    print(
        "\nFINAL FIVE-AGENT STATE"
    )

    print(result)