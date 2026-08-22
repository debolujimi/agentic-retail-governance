from typing import Any, TypedDict


class RetailState(TypedDict, total=False):
    """
    Shared state for the RAIET agentic retail system.

    The state represents information that can be passed between
    LangGraph nodes and specialised retail agents.
    """

    # Request and workflow
    request: str
    workflow_status: str

    # Data context
    sales_data: Any
    inventory_data: Any
    pricing_data: Any
    procurement_data: Any
    customer_data: Any

    # Agent outputs
    demand_forecast: Any
    inventory_recommendation: Any
    pricing_recommendation: Any
    procurement_recommendation: Any
    customer_recommendation: Any

    # Decision context
    risk_level: str
    human_approval_required: bool
    human_approved: bool

    # Governance
    decision_trace: list[dict[str, Any]]
    warnings: list[str]
    errors: list[str]