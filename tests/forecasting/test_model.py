import pandas as pd
import pytest

from src.forecasting.model import ForecastModel


class DummyForecaster(ForecastModel):
    """
    Minimal concrete implementation used to test the
    ForecastModel contract.
    """

    @property
    def name(self) -> str:
        return "dummy"

    def fit(self, series: pd.Series) -> "DummyForecaster":
        self.validate_series(series)

        self.last_value = float(series.iloc[-1])

        return self

    def predict(self, horizon: int) -> pd.Series:
        self.validate_horizon(horizon)

        return pd.Series(
            [self.last_value] * horizon,
            dtype=float,
        )


def test_model_name():
    model = DummyForecaster()

    assert model.name == "dummy"


def test_fit_returns_model():
    model = DummyForecaster()

    series = pd.Series([10, 20, 30])

    result = model.fit(series)

    assert result is model


def test_predict_returns_requested_horizon():
    model = DummyForecaster()

    series = pd.Series([10, 20, 30])

    model.fit(series)

    result = model.predict(3)

    assert len(result) == 3
    assert result.tolist() == [30.0, 30.0, 30.0]


def test_fit_predict():
    model = DummyForecaster()

    series = pd.Series([10, 20, 30])

    result = model.fit_predict(
        series,
        horizon=2,
    )

    assert result.tolist() == [30.0, 30.0]


def test_empty_series_is_rejected():
    model = DummyForecaster()

    with pytest.raises(ValueError, match="cannot be empty"):
        model.fit(pd.Series(dtype=float))


def test_non_numeric_series_is_rejected():
    model = DummyForecaster()

    series = pd.Series(["10", "20", "30"])

    with pytest.raises(
        TypeError,
        match="must contain numeric values",
    ):
        model.fit(series)


def test_missing_values_are_rejected():
    model = DummyForecaster()

    series = pd.Series([10, None, 30])

    with pytest.raises(
        ValueError,
        match="cannot contain missing values",
    ):
        model.fit(series)


def test_invalid_horizon_is_rejected():
    model = DummyForecaster()

    model.fit(pd.Series([10, 20, 30]))

    with pytest.raises(ValueError, match="greater than zero"):
        model.predict(0)


def test_non_integer_horizon_is_rejected():
    model = DummyForecaster()

    model.fit(pd.Series([10, 20, 30]))

    with pytest.raises(
        TypeError,
        match="must be an integer",
    ):
        model.predict(2.5)