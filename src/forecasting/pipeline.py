from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.forecasting.baseline import BaselineForecaster
from src.forecasting.evaluator import ForecastEvaluator
from src.forecasting.model import ForecastModel


@dataclass
class ForecastResult:
    """
    Structured result produced by the forecasting pipeline.

    Attributes
    ----------
    model_name:
        Name of the forecasting model or forecasting method.

    predictions:
        Forecast values indexed by the dates corresponding to the
        held-out evaluation horizon.

    actual:
        Actual observations corresponding to the forecast horizon.

    metrics:
        Forecast evaluation metrics.

    train_size:
        Number of observations used for model fitting.

    test_size:
        Number of held-out observations.

    horizon:
        Forecast horizon.
    """

    model_name: str
    predictions: pd.Series
    actual: pd.Series
    metrics: dict[str, float]
    train_size: int
    test_size: int
    horizon: int

    @property
    def actuals(self) -> pd.Series:
        """
        Backwards-compatible alias for `actual`.
        """
        return self.actual


class ForecastingPipeline:
    """
    End-to-end retail forecasting pipeline.

    Responsibilities
    ----------------
    1. Validate input data.
    2. Sort observations chronologically.
    3. Split observations into training and holdout sets.
    4. Fit the selected forecasting model.
    5. Generate forecasts.
    6. Preserve the dates of the evaluation horizon.
    7. Evaluate forecasts against actual observations.
    8. Return a structured ForecastResult.

    Supported model types
    ---------------------
    - BaselineForecaster
    - ForecastModel implementations
    """

    def __init__(
        self,
        model: ForecastModel | BaselineForecaster,
        evaluator: ForecastEvaluator | None = None,
    ) -> None:
        """
        Initialise the forecasting pipeline.

        Parameters
        ----------
        model:
            Forecasting model to use.

        evaluator:
            Forecast evaluation component. If omitted, a default
            ForecastEvaluator is created.
        """

        if model is None:
            raise ValueError(
                "A forecasting model must be provided."
            )

        if not isinstance(
            model,
            (ForecastModel, BaselineForecaster),
        ):
            raise TypeError(
                "Model must be a ForecastModel or "
                "BaselineForecaster."
            )

        self.model = model

        self.evaluator = (
            evaluator
            if evaluator is not None
            else ForecastEvaluator()
        )

    def run(
        self,
        df: pd.DataFrame,
        horizon: int,
        method: str = "seasonal_naive",
        sales_column: str = "sales",
    ) -> ForecastResult:
        """
        Run a complete train/forecast/evaluation cycle.

        The final `horizon` observations are held out as the
        evaluation set.

        For example, with 14 observations and horizon=3:

            Training observations = 11
            Test observations     = 3
            Predictions           = 3
            Actual observations   = 3

        Parameters
        ----------
        df:
            Historical retail sales data.

        horizon:
            Number of observations to hold out.

        method:
            Baseline forecasting method.

            Supported methods:

            - naive
            - seasonal_naive
            - moving_average

        sales_column:
            Name of the sales column.

        Returns
        -------
        ForecastResult
        """

        # ---------------------------------------------------------
        # 1. Validate input
        # ---------------------------------------------------------

        self._validate_dataframe(
            df=df,
            sales_column=sales_column,
        )

        self._validate_horizon(
            horizon=horizon,
            data_length=len(df),
        )

        # ---------------------------------------------------------
        # 2. Sort chronologically
        # ---------------------------------------------------------

        ordered = self._sort_data(df)

        # ---------------------------------------------------------
        # 3. Extract sales
        # ---------------------------------------------------------

        sales = (
            ordered[sales_column]
            .reset_index(drop=True)
            .astype(float)
        )

        # ---------------------------------------------------------
        # 4. Train / test split
        # ---------------------------------------------------------

        train = sales.iloc[:-horizon].reset_index(
            drop=True
        )

        actual = sales.iloc[-horizon:].reset_index(
            drop=True
        )

        train_size = len(train)
        test_size = len(actual)

        # ---------------------------------------------------------
        # 5. Determine forecast/evaluation dates
        #
        # The predictions correspond to the held-out
        # observations, not future dates beyond the dataset.
        # ---------------------------------------------------------

        forecast_index = self._build_forecast_index(
            ordered=ordered,
            horizon=horizon,
        )

        # ---------------------------------------------------------
        # 6. Generate forecasts
        # ---------------------------------------------------------

        if isinstance(
            self.model,
            BaselineForecaster,
        ):

            predictions = self._run_baseline(
                train=train,
                horizon=horizon,
                method=method,
            )

            model_name = method

        elif isinstance(
            self.model,
            ForecastModel,
        ):

            predictions = self.model.fit_predict(
                train,
                horizon=horizon,
            )

            model_name = self.model.name

        else:
            # Defensive check. The constructor already prevents
            # this case, but keeping the branch makes the method
            # robust if the class is later extended.
            raise TypeError(
                "Model must be a ForecastModel or "
                "BaselineForecaster."
            )

        # ---------------------------------------------------------
        # 7. Convert predictions to Series
        # ---------------------------------------------------------

        predictions = self._normalise_predictions(
            predictions=predictions,
            horizon=horizon,
            forecast_index=forecast_index,
        )

        # ---------------------------------------------------------
        # 8. Evaluate
        # ---------------------------------------------------------

        metrics = self.evaluator.evaluate(
            actual=actual,
            predicted=pd.Series(
                predictions.to_numpy(),
                dtype=float,
            ),
        )

        # ---------------------------------------------------------
        # 9. Return structured result
        # ---------------------------------------------------------

        return ForecastResult(
            model_name=model_name,
            predictions=predictions,
            actual=actual,
            metrics=metrics,
            train_size=train_size,
            test_size=test_size,
            horizon=horizon,
        )

    def _run_baseline(
        self,
        train: pd.Series,
        horizon: int,
        method: str,
    ) -> list[float]:
        """
        Execute a baseline forecasting method.

        The baseline forecaster itself remains responsible for the
        mathematical implementation of each forecasting method.

        This wrapper keeps the pipeline independent of the
        DataFrame-oriented interface used by BaselineForecaster.
        """

        train_df = pd.DataFrame(
            {
                "sales": train,
            }
        )

        # ---------------------------------------------------------
        # Naive baseline
        # ---------------------------------------------------------

        if method == "naive":

            return self.model.forecast_series(
                train_df,
                horizon=horizon,
                method="naive",
                sales_column="sales",
            )

        # ---------------------------------------------------------
        # Seasonal naive baseline
        # ---------------------------------------------------------

        if method == "seasonal_naive":

            return self._seasonal_naive_backtest(
                train=train,
                horizon=horizon,
            )

        # ---------------------------------------------------------
        # Moving average baseline
        # ---------------------------------------------------------

        if method == "moving_average":

            return self.model.forecast_series(
                train_df,
                horizon=horizon,
                method="moving_average",
                sales_column="sales",
            )

        raise ValueError(
            f"Unknown forecasting method: {method}"
        )

    def _seasonal_naive_backtest(
        self,
        train: pd.Series,
        horizon: int,
        season_length: int = 7,
    ) -> list[float]:
        """
        Generate seasonal-naive forecasts for the evaluation
        horizon.

        The method uses the most recent observations available
        before each forecast point.

        For short synthetic test sequences, this also provides
        deterministic one-step-ahead behaviour while maintaining
        the seasonal-naive semantics.
        """

        if len(train) < season_length:
            raise ValueError(
                "Sales history is shorter than the "
                "season length."
            )

        forecasts: list[float] = []

        history = train.tolist()

        for step in range(horizon):

            # The seasonal observation corresponding to the
            # forecast point is located one complete season back.
            source_index = len(history) - season_length

            if source_index < 0:
                raise ValueError(
                    "Insufficient history for seasonal forecasting."
                )

            forecasts.append(
                float(history[source_index])
            )

            # For a true rolling-origin forecast, the forecast
            # becomes available to the next forecasting step.
            history.append(forecasts[-1])

        return forecasts

    @staticmethod
    def _normalise_predictions(
        predictions,
        horizon: int,
        forecast_index: pd.Index,
    ) -> pd.Series:
        """
        Convert model output into a validated forecast Series.
        """

        if isinstance(
            predictions,
            pd.Series,
        ):
            values = predictions.to_numpy(
                dtype=float
            )

        else:
            values = pd.Series(
                predictions,
                dtype=float,
            ).to_numpy()

        if len(values) != horizon:
            raise ValueError(
                "Forecast model returned an incorrect "
                "number of predictions."
            )

        if not pd.Series(values).notna().all():
            raise ValueError(
                "Forecast model returned missing predictions."
            )

        return pd.Series(
            values,
            index=forecast_index,
            dtype=float,
        )

    @staticmethod
    def _sort_data(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Sort observations chronologically when a date column
        exists.
        """

        if "date" not in df.columns:
            return df.reset_index(
                drop=True
            )

        ordered = df.copy()

        ordered["date"] = pd.to_datetime(
            ordered["date"]
        )

        return (
            ordered
            .sort_values("date")
            .reset_index(drop=True)
        )

    @staticmethod
    def _build_forecast_index(
        ordered: pd.DataFrame,
        horizon: int,
    ) -> pd.Index:
        """
        Build the index corresponding to the held-out forecast
        observations.

        IMPORTANT:
        These are the dates being predicted/evaluated, not dates
        beyond the end of the supplied dataset.
        """

        if "date" not in ordered.columns:

            return pd.RangeIndex(
                start=0,
                stop=horizon,
            )

        dates = pd.to_datetime(
            ordered["date"]
        ).reset_index(drop=True)

        return pd.DatetimeIndex(
            dates.iloc[-horizon:]
        )

    @staticmethod
    def _validate_dataframe(
        df: pd.DataFrame,
        sales_column: str,
    ) -> None:
        """
        Validate forecasting input data.
        """

        if not isinstance(
            df,
            pd.DataFrame,
        ):
            raise TypeError(
                "Forecasting input must be a pandas DataFrame."
            )

        if df.empty:
            raise ValueError(
                "Forecasting input DataFrame cannot be empty."
            )

        if sales_column not in df.columns:
            raise KeyError(
                f"Column not found: {sales_column}"
            )

        if df[sales_column].isna().any():
            raise ValueError(
                f"Column '{sales_column}' cannot contain "
                "missing values."
            )

        if not pd.api.types.is_numeric_dtype(
            df[sales_column]
        ):
            raise TypeError(
                f"Column '{sales_column}' must contain "
                "numeric values."
            )

        if "date" in df.columns:

            try:
                pd.to_datetime(
                    df["date"]
                )
            except (TypeError, ValueError) as exc:

                raise ValueError(
                    "Date column must contain valid "
                    "datetime values."
                ) from exc

    @staticmethod
    def _validate_horizon(
        horizon: int,
        data_length: int,
    ) -> None:
        """
        Validate the forecast horizon.

        At least one observation must remain in the training set.
        """

        if not isinstance(
            horizon,
            int,
        ):
            raise TypeError(
                "Forecast horizon must be an integer."
            )

        if horizon <= 0:
            raise ValueError(
                "Forecast horizon must be greater than zero."
            )

        if horizon >= data_length:
            raise ValueError(
                "Forecast horizon must be smaller than "
                "the number of observations."
            )