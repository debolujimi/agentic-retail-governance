from __future__ import annotations

import pandas as pd


class ModelSelector:
    """
    Select the best forecasting model from model-comparison results.

    Lower values are considered better for all supported
    forecasting error metrics.
    """

    SUPPORTED_METRICS = {
        "mae",
        "rmse",
        "mape",
        "wape",
    }

    def select(
        self,
        comparison: pd.DataFrame,
        metric: str = "mae",
    ) -> str:
        """
        Select the model with the lowest error.

        Parameters
        ----------
        comparison:
            DataFrame produced by ForecastModelComparator.

        metric:
            Error metric used for model selection.

        Returns
        -------
        str
            Name of the selected forecasting model.
        """

        if comparison.empty:
            raise ValueError(
                "Comparison results cannot be empty."
            )

        if metric not in self.SUPPORTED_METRICS:
            raise ValueError(
                f"Unknown selection metric: {metric}"
            )

        if metric not in comparison.columns:
            raise KeyError(
                f"Metric not found in comparison: {metric}"
            )

        if "model_name" not in comparison.columns:
            raise KeyError(
                "Required column not found: model_name"
            )

        best_index = comparison[metric].idxmin()

        return str(
            comparison.loc[
                best_index,
                "model_name",
            ]
        )