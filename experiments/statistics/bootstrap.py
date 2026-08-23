from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    bootstrap_samples: int


def clustered_paired_bootstrap(
    dataframe: pd.DataFrame,
    *,
    difference_column: str,
    cluster_column: str = "sku",
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> BootstrapInterval:
    """
    Estimate a cluster-bootstrap confidence interval
    for a paired mean difference.

    Clusters are resampled with replacement. All rows
    belonging to a selected cluster are retained.

    This preserves within-SKU dependence across scenarios.
    """

    if dataframe.empty:
        raise ValueError(
            "dataframe cannot be empty."
        )

    if difference_column not in dataframe.columns:
        raise ValueError(
            f"Missing difference column: "
            f"{difference_column}"
        )

    if cluster_column not in dataframe.columns:
        raise ValueError(
            f"Missing cluster column: "
            f"{cluster_column}"
        )

    if n_bootstrap <= 0:
        raise ValueError(
            "n_bootstrap must be positive."
        )

    if not 0 < confidence_level < 1:
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    working = (
        dataframe[
            [
                cluster_column,
                difference_column,
            ]
        ]
        .dropna()
        .copy()
    )

    if working.empty:
        raise ValueError(
            "No non-missing observations are available."
        )

    clusters = (
        working[
            cluster_column
        ]
        .drop_duplicates()
        .to_numpy()
    )

    if len(clusters) == 0:
        raise ValueError(
            "No clusters are available."
        )

    estimate = float(
        working[
            difference_column
        ].mean()
    )

    rng = np.random.default_rng(
        random_seed
    )

    bootstrap_estimates: list[float] = []

    for _ in range(n_bootstrap):

        sampled_clusters = rng.choice(
            clusters,
            size=len(clusters),
            replace=True,
        )

        sampled_frames = []

        for cluster in sampled_clusters:

            sampled_frames.append(
                working[
                    working[
                        cluster_column
                    ]
                    == cluster
                ]
            )

        bootstrap_sample = pd.concat(
            sampled_frames,
            ignore_index=True,
        )

        bootstrap_estimates.append(
            float(
                bootstrap_sample[
                    difference_column
                ].mean()
            )
        )

    alpha = (
        1.0
        - confidence_level
    )

    lower_quantile = (
        alpha
        / 2.0
    )

    upper_quantile = (
        1.0
        - lower_quantile
    )

    lower = float(
        np.quantile(
            bootstrap_estimates,
            lower_quantile,
        )
    )

    upper = float(
        np.quantile(
            bootstrap_estimates,
            upper_quantile,
        )
    )

    return BootstrapInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence_level=confidence_level,
        bootstrap_samples=n_bootstrap,
    )