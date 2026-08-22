from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class RetailState(TypedDict):
    message: str


def receive_request(state: RetailState) -> RetailState:
    """Receive an incoming retail request."""
    return {
        "message": f"Received: {state['message']}"
    }


def process_request(state: RetailState) -> RetailState:
    """Process the retail request."""
    return {
        "message": f"{state['message']} -> Request processed"
    }


builder = StateGraph(RetailState)

builder.add_node("receive_request", receive_request)
builder.add_node("process_request", process_request)

builder.add_edge(START, "receive_request")
builder.add_edge("receive_request", "process_request")
builder.add_edge("process_request", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "message": "Analyse today's retail demand"
        }
    )

    print("Final state:")
    print(result)