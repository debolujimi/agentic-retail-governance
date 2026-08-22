from src.graph.state import RetailState


def test_retail_state():
    state: RetailState = {
        "request": "Analyse today's retail demand",
        "workflow_status": "initiated",
        "risk_level": "low",
        "human_approval_required": False,
        "human_approved": False,
        "decision_trace": [],
        "warnings": [],
        "errors": [],
    }

    assert state["request"] == "Analyse today's retail demand"
    assert state["workflow_status"] == "initiated"