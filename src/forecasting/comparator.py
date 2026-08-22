from __future__ import annotations

import pandas as pd

from src.forecasting.baseline import BaselineForecaster
from src.forecasting.evaluator import ForecastEvaluator
from src.forecasting.pipeline import ForecastingPipeline


class ForecastModelComparator:
    """
    Compare multiple forecasting methods using a common evaluation
    pipeline.

    The comparator provides a model-selection layer above the
    ForecastingPipeline. Each forecasting method is evaluated against
    the same held-out observations and the resulting metrics are
    returned as a pandas DataFrame.
    """

    SUPPORTED_METRICS = {
        "mae",
        "rmse",
        "mape",
        "wape",
    }

    def __init__(
        self,
        model: BaselineForecaster,
        evaluator: ForecastEvaluator | None = None,
    ) -> None:
        """
        Initialise the model comparator.

        Parameters
        ----------
        model:
            Forecasting model used by the pipeline. For the current
            baseline comparison stage this is a BaselineForecaster.

        evaluator:
            Optional forecasting evaluator. If omitted, the default
            ForecastEvaluator is used.
        """

        if model is None:
            raise ValueError(
                "A forecasting model must be provided."
            )

        self.model = model

        self.evaluator = (
            evaluator
            if evaluator is not None
            else ForecastEvaluator()
        )

    def compare(
        self,
        df: pd.DataFrame,
        horizon: int,
        methods: list[str],
        sales_column: str = "sales",
    ) -> pd.DataFrame:
        """
        Evaluate multiple forecasting methods.

        All methods are evaluated against the same holdout horizon.

        Parameters
        ----------
        df:
            Historical sales data.

        horizon:
            Number of observations reserved for evaluation.

        methods:
            Forecasting methods to compare.

        sales_column:
            Name of the sales column.

        Returns
        -------
        pandas.DataFrame
            One row per forecasting method containing the model name
            and evaluation metrics.
        """

        if not methods:
            raise ValueError(
                "At least one forecasting method must be provided."
            )

        results: list[dict[str, float | str]] = []

        for method in methods:

            pipeline = ForecastingPipeline(
                model=self.model,
                evaluator=self.evaluator,
            )

            result = pipeline.run(
                df,
                horizon=horizon,
                method=method,
                sales_column=sales_column,
            )

            results.append(
                {
                    "model_name": result.model_name,
                    "mae": result.metrics["mae"],
                    "rmse": result.metrics["rmse"],
                    "mape": result.metrics["mape"],
                    "wape": result.metrics["wape"],
                }
            )

        return pd.DataFrame(results)

    def select_best(
        self,
        results: pd.DataFrame,
        metric: str = "mae",
    ) -> str:
        """
        Select the best forecasting method according to a metric.

        Forecast error metrics are minimised, therefore the method with
        the lowest value is selected.

        Parameters
        ----------
        results:
            DataFrame produced by compare().

        metric:
            Evaluation metric used for model selection.

        Returns
        -------
        str
            Name of the best-performing forecasting method.
        """

        if metric not in self.SUPPORTED_METRICS:
            raise ValueError(
                f"Unknown evaluation metric: {metric}"
            )

        if results.empty:
            raise ValueError(
                "Cannot select a model from an empty result set."
            )

        if metric not in results.columns:
            raise KeyError(
                f"Evaluation metric not found in results: {metric}"
            )

        if "model_name" not in results.columns:
            raise KeyError(
                "Results must contain a 'model_name' column."
            )

        best_index = results[metric].idxmin()

        return str(
            results.loc[
                best_index,
                "model_name",
            ]
        )