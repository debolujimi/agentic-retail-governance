from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from experiments.models.inventory_policy import (
    InventoryPolicyConfig,
    calculate_inventory_decision,
)


class Topology(str, Enum):
    THREE_AGENT_CORE = "THREE_AGENT_CORE"
    SINGLE_AGENT = "SINGLE_AGENT"


class FailureStage(str, Enum):
    NONE = "NONE"
    DEMAND = "DEMAND"
    INVENTORY = "INVENTORY"
    PROCUREMENT = "PROCUREMENT"


STAGES = (
    "DEMAND",
    "INVENTORY",
    "PROCUREMENT",
)


@dataclass(frozen=True)
class TopologyResult:
    topology: str
    failure_stage: str

    completed: bool
    recovered: bool

    forecast: float | None
    inventory_decision: str | None
    order_quantity: float | None
    procurement_decision: str | None

    stage_executions: int
    repeated_stage_executions: int
    restart_scope: int

    failure_events: int
    recovery_attempts: int

    trace: tuple[str, ...]


def _forecast(
    demand: list[float],
) -> float:
    if not demand:
        raise ValueError(
            "demand must contain at least one observation."
        )

    return float(
        sum(demand) / len(demand)
    )


def _procurement_decision(
    quantity: float,
) -> str:
    if quantity < 0:
        raise ValueError(
            "quantity cannot be negative."
        )

    return (
        "PROCURE"
        if quantity > 0
        else "NO_PROCUREMENT"
    )


def _validate_failure_stage(
    failure_stage: FailureStage | str,
) -> FailureStage:

    try:
        return FailureStage(
            failure_stage
        )

    except ValueError as exc:
        raise ValueError(
            f"Unknown failure stage: {failure_stage}"
        ) from exc


def run_topology(
    *,
    topology: Topology | str,
    demand: list[float],
    current_stock: float,
    failure_stage: FailureStage | str = FailureStage.NONE,
    recovery_enabled: bool = True,
    inventory_config: InventoryPolicyConfig | None = None,
) -> TopologyResult:
    """
    Execute a functionally equivalent retail workflow under either
    a three-agent topology or a monolithic single-agent topology.

    Both topologies use:
      - identical demand observations,
      - identical forecasting logic,
      - identical inventory policy,
      - identical procurement rule,
      - identical injected failure,
      - identical one-retry recovery allowance.

    The manipulated factor is the scope of recomputation following
    an injected component failure.

    THREE_AGENT_CORE
        Preserves successfully completed upstream agent outputs and
        resumes from the failed component.

    SINGLE_AGENT
        Treats Demand + Inventory + Procurement as one monolithic
        execution unit. Recovery restarts the complete workflow.
    """

    try:
        topology = Topology(
            topology
        )
    except ValueError as exc:
        raise ValueError(
            f"Unknown topology: {topology}"
        ) from exc

    failure_stage = _validate_failure_stage(
        failure_stage
    )

    if current_stock < 0:
        raise ValueError(
            "current_stock cannot be negative."
        )

    if not demand:
        raise ValueError(
            "demand must contain at least one observation."
        )

    config = (
        inventory_config
        or InventoryPolicyConfig()
    )

    config.validate()

    trace: list[str] = []

    stage_executions = 0
    failure_events = 0
    recovery_attempts = 0

    failure_injected = False

    forecast: float | None = None
    inventory_decision: str | None = None
    order_quantity: float | None = None
    procurement_decision: str | None = None

    # ---------------------------------------------------------
    # Helper: inject the requested failure exactly once.
    # ---------------------------------------------------------

    def should_fail(
        stage: str,
    ) -> bool:
        nonlocal failure_injected
        nonlocal failure_events

        if (
            failure_stage.value == stage
            and not failure_injected
        ):
            failure_injected = True
            failure_events += 1

            trace.append(
                f"{stage}:FAILED"
            )

            return True

        return False

    # ---------------------------------------------------------
    # Execute stages starting from a supplied stage index.
    # ---------------------------------------------------------

    def execute_from(
        start_index: int,
    ) -> bool:
        nonlocal forecast
        nonlocal inventory_decision
        nonlocal order_quantity
        nonlocal procurement_decision
        nonlocal stage_executions

        for index in range(
            start_index,
            len(STAGES),
        ):
            stage = STAGES[index]

            stage_executions += 1

            if should_fail(stage):
                return False

            if stage == "DEMAND":
                forecast = _forecast(
                    demand
                )

                trace.append(
                    "DEMAND:SUCCESS"
                )

            elif stage == "INVENTORY":
                if forecast is None:
                    raise RuntimeError(
                        "Inventory stage requires a forecast."
                    )

                inventory = (
                    calculate_inventory_decision(
                        forecast_demand=forecast,
                        current_stock=current_stock,
                        config=config,
                    )
                )

                inventory_decision = (
                    inventory.decision
                )

                order_quantity = float(
                    inventory.order_quantity
                )

                trace.append(
                    "INVENTORY:SUCCESS"
                )

            elif stage == "PROCUREMENT":
                if order_quantity is None:
                    raise RuntimeError(
                        "Procurement stage requires "
                        "an inventory decision."
                    )

                procurement_decision = (
                    _procurement_decision(
                        order_quantity
                    )
                )

                trace.append(
                    "PROCUREMENT:SUCCESS"
                )

        return True

    # ---------------------------------------------------------
    # Initial execution
    # ---------------------------------------------------------

    completed = execute_from(
        0
    )

    # ---------------------------------------------------------
    # No failure or no recovery
    # ---------------------------------------------------------

    if completed:
        return TopologyResult(
            topology=topology.value,
            failure_stage=failure_stage.value,
            completed=True,
            recovered=False,
            forecast=forecast,
            inventory_decision=inventory_decision,
            order_quantity=order_quantity,
            procurement_decision=procurement_decision,
            stage_executions=stage_executions,
            repeated_stage_executions=0,
            restart_scope=0,
            failure_events=failure_events,
            recovery_attempts=0,
            trace=tuple(trace),
        )

    if not recovery_enabled:
        return TopologyResult(
            topology=topology.value,
            failure_stage=failure_stage.value,
            completed=False,
            recovered=False,
            forecast=forecast,
            inventory_decision=inventory_decision,
            order_quantity=order_quantity,
            procurement_decision=procurement_decision,
            stage_executions=stage_executions,
            repeated_stage_executions=0,
            restart_scope=0,
            failure_events=failure_events,
            recovery_attempts=0,
            trace=tuple(trace),
        )

    # ---------------------------------------------------------
    # Recovery
    # ---------------------------------------------------------

    recovery_attempts = 1

    trace.append(
        "RECOVERY:START"
    )

    if topology == Topology.THREE_AGENT_CORE:

        failed_index = STAGES.index(
            failure_stage.value
        )

        # Preserve successfully completed upstream outputs.
        restart_index = failed_index

    else:

        # Monolithic topology restarts the complete workflow.
        restart_index = 0

        # Clear intermediate state to represent full restart.
        forecast = None
        inventory_decision = None
        order_quantity = None
        procurement_decision = None

    restart_scope = (
        len(STAGES)
        - restart_index
    )

    executions_before_retry = (
        stage_executions
    )

    recovered = execute_from(
        restart_index
    )

    repeated_stage_executions = (
        stage_executions
        - executions_before_retry
    )

    trace.append(
        (
            "RECOVERY:SUCCESS"
            if recovered
            else "RECOVERY:FAILED"
        )
    )

    return TopologyResult(
        topology=topology.value,
        failure_stage=failure_stage.value,
        completed=recovered,
        recovered=recovered,
        forecast=forecast,
        inventory_decision=inventory_decision,
        order_quantity=order_quantity,
        procurement_decision=procurement_decision,
        stage_executions=stage_executions,
        repeated_stage_executions=
            repeated_stage_executions,
        restart_scope=restart_scope,
        failure_events=failure_events,
        recovery_attempts=recovery_attempts,
        trace=tuple(trace),
    )