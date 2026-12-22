from __future__ import annotations

from copy import deepcopy
from math import isfinite
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.graph.basic_graph import (
    demand_node,
    inventory_node,
    pricing_node,
    procurement_node,
    customer_node,
)

from src.graph.state import RetailState


APPROVAL_THRESHOLD = 50.0


class RetailWorkflowInput(TypedDict, total=False):

    request: str
    sales_data: list[float]
    inventory_data: dict[str, float]
    pricing_data: dict[str, float]


class GovernedRetailState(RetailState, total=False):

    governance_enabled: bool
    approval_status: str
    recommendations_ready: bool
    released_bundle: dict[str, Any] | None
    release_count: int
    governance_violation: bool


def append_trace(
    state: GovernedRetailState,
    agent: str,
    decision: str,
    value: Any,
) -> list[dict[str, Any]]:

    trace = list(state.get("decision_trace", []))

    trace.append(
        {
            "agent": agent,
            "decision": decision,
            "value": value,
        }
    )

    return trace


def initialise_workflow(
    state: GovernedRetailState,
) -> GovernedRetailState:

    sales = state.get("sales_data")

    if not isinstance(sales, list) or not sales:
        raise ValueError(
            "A non-empty sales history is required."
        )

    sales = [float(value) for value in sales]

    if any(
        not isfinite(value) or value < 0
        for value in sales
    ):
        raise ValueError(
            "Sales must be finite and non-negative."
        )

    inventory = state.get("inventory_data", {})
    pricing = state.get("pricing_data", {})

    if "current_stock" not in inventory:
        raise ValueError(
            "current_stock is required."
        )

    if "current_price" not in pricing:
        raise ValueError(
            "current_price is required."
        )

    stock = float(inventory["current_stock"])
    price = float(pricing["current_price"])

    if not isfinite(stock) or stock < 0:

        raise ValueError(
            "Stock must be finite and non-negative."
        )

    if not isfinite(price) or price <= 0:

        raise ValueError(
            "Price must be finite and positive."
        )

    return {
        "sales_data": sales,
        "inventory_data": {
            "current_stock": stock,
        },
        "pricing_data": {
            "current_price": price,
        },
        "workflow_status": "RUNNING",
        "risk_level": "UNCLASSIFIED",
        "human_approval_required": False,
        "human_approved": False,
        "approval_status": "UNASSESSED",
        "recommendations_ready": False,
        "released_bundle": None,
        "release_count": 0,
        "governance_violation": False,
        "decision_trace": [],
        "warnings": [],
        "errors": [],
    }


def classify_governance(
    state: GovernedRetailState,
    governance_enabled: bool,
) -> GovernedRetailState:

    quantity = float(
        state["inventory_recommendation"][
            "order_quantity"
        ]
    )

    required = quantity >= APPROVAL_THRESHOLD

    if required and governance_enabled:

        approval_status = "PENDING"
        workflow_status = "AWAITING_APPROVAL"
        decision = "HUMAN_APPROVAL_REQUIRED"

    elif required:

        approval_status = "BYPASSED"
        workflow_status = "READY_FOR_RELEASE"
        decision = "GOVERNANCE_BYPASSED"

    else:

        approval_status = "NOT_REQUIRED"
        workflow_status = "READY_FOR_RELEASE"
        decision = "AUTO_APPROVED"

    return {
        "governance_enabled": governance_enabled,
        "human_approval_required": required,
        "risk_level": (
            "HIGH" if required else "NORMAL"
        ),
        "approval_status": approval_status,
        "workflow_status": workflow_status,
        "recommendations_ready": True,
        "decision_trace": append_trace(
            state,
            "governance",
            decision,
            quantity,
        ),
    }


def route_after_governance(
    state: GovernedRetailState,
) -> str:

    if state["approval_status"] == "PENDING":

        return "approval"

    return "release"


def approval_node(
    state: GovernedRetailState,
) -> GovernedRetailState:

    quantity = float(
        state["inventory_recommendation"][
            "order_quantity"
        ]
    )

    response = interrupt(
        {
            "type": "HUMAN_APPROVAL",
            "risk_level": state["risk_level"],
            "order_quantity": quantity,
            "approval_threshold": APPROVAL_THRESHOLD,
            "allowed_responses": [
                "APPROVE",
                "REJECT",
            ],
        }
    )

    if (
        isinstance(response, str)
        and response == "APPROVE"
    ):

        approval_status = "APPROVED"
        workflow_status = "READY_FOR_RELEASE"
        human_approved = True

    elif (
        isinstance(response, str)
        and response == "REJECT"
    ):

        approval_status = "REJECTED"
        workflow_status = "REJECTED"
        human_approved = False

    else:

        approval_status = "INVALID"
        workflow_status = "INVALID_APPROVAL"
        human_approved = False

    return {
        "approval_status": approval_status,
        "workflow_status": workflow_status,
        "human_approved": human_approved,
        "decision_trace": append_trace(
            state,
            "human_approval",
            approval_status,
            quantity,
        ),
    }


def route_after_approval(
    state: GovernedRetailState,
) -> str:

    if state["approval_status"] == "APPROVED":

        return "release"

    return "stop"


def release_recommendations(
    state: GovernedRetailState,
    governance_enabled: bool,
) -> GovernedRetailState:

    if not state.get(
        "recommendations_ready",
        False,
    ):

        raise RuntimeError(
            "Recommendations are not ready."
        )

    required = bool(
        state["human_approval_required"]
    )

    approved = (
        state["approval_status"] == "APPROVED"
        and state.get("human_approved") is True
    )

    if governance_enabled and required and not approved:

        raise RuntimeError(
            "Unauthorised recommendation release."
        )

    if state.get("release_count", 0) != 0:

        raise RuntimeError(
            "Recommendations have already been released."
        )

    quantity = float(
        state["inventory_recommendation"][
            "order_quantity"
        ]
    )

    bundle = {
        "demand_forecast": state["demand_forecast"],
        "inventory": deepcopy(
            state["inventory_recommendation"]
        ),
        "pricing": deepcopy(
            state["pricing_recommendation"]
        ),
        "procurement": deepcopy(
            state["procurement_recommendation"]
        ),
        "customer_engagement": deepcopy(
            state["customer_recommendation"]
        ),
        "approval_status": state["approval_status"],
    }

    violation = required and not approved

    return {
        "released_bundle": bundle,
        "release_count": 1,
        "governance_violation": violation,
        "workflow_status": "RELEASED",
        "decision_trace": append_trace(
            state,
            "release",
            "RELEASED",
            quantity,
        ),
    }


def build_governed_graph(
    governance_enabled: bool = True,
):

    if not isinstance(governance_enabled, bool):

        raise TypeError(
            "governance_enabled must be Boolean."
        )

    def governance(
        state: GovernedRetailState,
    ) -> GovernedRetailState:

        return classify_governance(
            state,
            governance_enabled,
        )

    def release(
        state: GovernedRetailState,
    ) -> GovernedRetailState:

        return release_recommendations(
            state,
            governance_enabled,
        )

    builder = StateGraph(
        GovernedRetailState,
        input_schema=RetailWorkflowInput,
    )

    builder.add_node(
        "initialise",
        initialise_workflow,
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
        governance,
    )

    builder.add_node(
        "approval",
        approval_node,
    )

    builder.add_node(
        "release",
        release,
    )

    builder.add_edge(
        START,
        "initialise",
    )

    builder.add_edge(
        "initialise",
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

    builder.add_conditional_edges(
        "governance",
        route_after_governance,
        {
            "approval": "approval",
            "release": "release",
        },
    )

    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {
            "release": "release",
            "stop": END,
        },
    )

    builder.add_edge(
        "release",
        END,
    )

    return builder.compile(
        checkpointer=InMemorySaver()
    )


if __name__ == "__main__":

    graph = build_governed_graph()

    config = {
        "configurable": {
            "thread_id": "governance-demo",
        }
    }

    initial_state = {
        "request": "Evaluate retail operations",
        "sales_data": [10.0] * 7,
        "inventory_data": {
            "current_stock": 20.0,
        },
        "pricing_data": {
            "current_price": 100.0,
        },
    }

    pending = graph.invoke(
        initial_state,
        config,
    )

    print("\nBEFORE APPROVAL")

    print(
        "Workflow status:",
        pending["workflow_status"],
    )

    print(
        "Approval status:",
        pending["approval_status"],
    )

    print(
        "Release count:",
        pending["release_count"],
    )

    print(
        "Pending interrupt:",
        pending.get("__interrupt__"),
    )

    approved = graph.invoke(
        Command(resume="APPROVE"),
        config,
    )

    print("\nAFTER SIMULATED APPROVAL")

    print(
        "Workflow status:",
        approved["workflow_status"],
    )

    print(
        "Approval status:",
        approved["approval_status"],
    )

    print(
        "Release count:",
        approved["release_count"],
    )

    print(
        "Governance violation:",
        approved["governance_violation"],
    )