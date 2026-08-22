from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42


def generate_retail_dataset(
    n_days: int = 365,
    n_skus: int = 10,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate a deterministic synthetic retail demand dataset.

    The dataset is designed for controlled experimentation of
    forecasting, inventory and procurement agents.
    """

    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        start="2024-01-01",
        periods=n_days,
        freq="D",
    )

    rows: list[dict] = []

    for sku_index in range(1, n_skus + 1):

        sku = f"SKU-{sku_index:03d}"

        base_demand = rng.integers(
            low=20,
            high=100,
        )

        trend = rng.uniform(
            0.01,
            0.08,
        )

        seasonal_amplitude = rng.uniform(
            5,
            25,
        )

        price = rng.uniform(
            10,
            100,
        )

        for day_index, date in enumerate(dates):

            weekly_seasonality = (
                seasonal_amplitude
                * np.sin(
                    2
                    * np.pi
                    * day_index
                    / 7
                )
            )

            trend_component = (
                base_demand
                * trend
                * day_index
                / n_days
            )

            noise = rng.normal(
                0,
                max(2, base_demand * 0.08),
            )

            demand = (
                base_demand
                + weekly_seasonality
                + trend_component
                + noise
            )

            demand = max(
                0,
                round(demand),
            )

            rows.append(
                {
                    "date": date,
                    "sku": sku,
                    "price": round(price, 2),
                    "demand": int(demand),
                }
            )

    return pd.DataFrame(rows)


def save_dataset(
    output_path: str | Path,
    n_days: int = 365,
    n_skus: int = 10,
    seed: int = RANDOM_SEED,
) -> Path:
    """
    Generate and save the experiment dataset.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = generate_retail_dataset(
        n_days=n_days,
        n_skus=n_skus,
        seed=seed,
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    return output_path


if __name__ == "__main__":

    save_dataset(
        "experiments/data/retail_demand.csv"
    )

    print(
        "Retail experiment dataset generated."
    )