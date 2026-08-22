from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agents.coordination.bus import (
    MessageBus,
)
from src.agents.coordination.delegator import (
    TaskDelegator,
)
from src.agents.coordination.executor import (
    TaskExecutor,
)
from src.agents.coordination.registry import (
    AgentRegistry,
    AgentRegistration,
)
from src.agents.coordination.state import (
    SharedState,
)
from src.agents.coordination.orchestrator import (
    CoordinationOrchestrator,
)


class ProcurementExperimentAgent:

    def execute(
        self,
        payload: dict,
    ) -> dict:

        return {
            "status": "EXECUTED",
            "sku": payload["sku"],
            "quantity": payload["quantity"],
        }


def main() -> None:

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    message_bus = MessageBus()
    delegator = TaskDelegator()
    registry = AgentRegistry()
    shared_state = SharedState()

    procurement_agent = (
        ProcurementExperimentAgent()
    )

    registry.register(
        AgentRegistration(
            agent_id="procurement_agent",
            capabilities=[
                "PROCUREMENT_ORDER",
            ],
        )
    )

    orchestrator = CoordinationOrchestrator(
        message_bus=message_bus,
        task_delegator=delegator,
        shared_state=shared_state,
    )

    executor = TaskExecutor(
        delegator=delegator,
        registry=registry,
        message_bus=message_bus,
        agents={
            "procurement_agent":
                procurement_agent,
        },
        shared_state=shared_state,
    )

    results: list[dict] = []

    for index, sku in enumerate(
        dataframe["sku"].unique(),
        start=1,
    ):

        task_id = (
            f"coordination-{index:03d}"
        )

        sku_data = dataframe[
            dataframe["sku"] == sku
        ]

        quantity = float(
            sku_data["demand"]
            .tail(7)
            .mean()
        )

        orchestrator.create_task(
            task_id=task_id,
            task_type="PROCUREMENT_ORDER",
            source_agent="inventory_agent",
            target_agent="procurement_agent",
            payload={
                "sku": sku,
                "quantity": quantity,
            },
            priority="HIGH",
        )

        orchestrator.delegate_task(
            task_id
        )

        completed = executor.execute(
            task_id
        )

        results.append(
            {
                "task_id": task_id,
                "sku": sku,
                "status": completed.status,
                "quantity": quantity,
            }
        )

    output_path = Path(
        "experiments/results/"
        "coordination_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        results
    ).to_csv(
        output_path,
        index=False,
    )

    print(
        pd.DataFrame(results)
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()