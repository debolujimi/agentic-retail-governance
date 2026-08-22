from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Central configuration for Paper 5 experiments.
    """

    random_seed: int = 42

    train_ratio: float = 0.70

    validation_ratio: float = 0.15

    test_ratio: float = 0.15

    forecast_horizon: int = 7

    inventory_capacity: int = 500

    initial_inventory: int = 250

    reorder_point: int = 100

    safety_stock: int = 40

    lead_time_days: int = 3

    n_skus: int = 10

    n_days: int = 365

    @property
    def split_total(self) -> float:
        return (
            self.train_ratio
            + self.validation_ratio
            + self.test_ratio
        )

    def validate(self) -> None:

        if abs(
            self.split_total - 1.0
        ) > 1e-9:
            raise ValueError(
                "Dataset split ratios must sum to 1."
            )

        if self.forecast_horizon <= 0:
            raise ValueError(
                "forecast_horizon must be positive."
            )

        if self.initial_inventory < 0:
            raise ValueError(
                "initial_inventory cannot be negative."
            )

        if self.reorder_point < 0:
            raise ValueError(
                "reorder_point cannot be negative."
            )

        if self.safety_stock < 0:
            raise ValueError(
                "safety_stock cannot be negative."
            )