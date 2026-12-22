from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.models.ml_forecaster import MLForecaster


def test_next_forecast_uses_latest_observations(
    monkeypatch,
):

    forecaster = MLForecaster()

    captured = {}

    def fake_predict(features):
        captured["features"] = features.copy()
        return np.array([50.0])

    monkeypatch.setattr(
        forecaster.model,
        "predict",
        fake_predict,
    )

    prediction = forecaster.predict_next(
        [10.0, 20.0, 30.0, 40.0]
    )

    features = captured["features"].iloc[0]

    assert features["lag_1"] == 40.0
    assert features["lag_2"] == 30.0
    assert features["lag_3"] == 20.0
    assert features["rolling_mean_3"] == 30.0

    assert prediction == 50.0


def test_next_forecast_matches_training_feature_definition(
    monkeypatch,
):

    forecaster = MLForecaster()

    history = [10.0, 20.0, 30.0, 40.0]

    captured = {}

    def fake_predict(features):
        captured["features"] = features.copy()
        return np.array([50.0])

    monkeypatch.setattr(
        forecaster.model,
        "predict",
        fake_predict,
    )

    forecaster.predict_next(history)

    extended_history = pd.Series(
        history + [np.nan],
        dtype=float,
    )

    expected = (
        forecaster.build_features(extended_history)
        .iloc[-1][forecaster.feature_columns]
        .to_numpy(dtype=float)
    )

    actual = (
        captured["features"]
        .iloc[0]
        .to_numpy(dtype=float)
    )

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "history",
    [
        [],
        [10.0],
        [10.0, 20.0],
    ],
)
def test_next_forecast_rejects_insufficient_history(
    history,
):

    forecaster = MLForecaster()

    with pytest.raises(ValueError):
        forecaster.predict_next(history)


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_next_forecast_rejects_non_finite_history(
    invalid_value,
):

    forecaster = MLForecaster()

    with pytest.raises(ValueError):
        forecaster.predict_next(
            [10.0, 20.0, invalid_value]
        )


def test_fitted_model_produces_finite_next_forecast():

    history = pd.Series(
        [float(value) for value in range(1, 31)]
    )

    forecaster = MLForecaster(
        n_estimators=10,
        random_state=42,
    )

    forecaster.fit(history)

    prediction = forecaster.predict_next(history)

    assert isinstance(prediction, float)
    assert np.isfinite(prediction)


def test_historical_prediction_remains_compatible():

    history = pd.Series(
        [float(value) for value in range(1, 31)]
    )

    forecaster = MLForecaster(
        n_estimators=10,
        random_state=42,
    )

    forecaster.fit(history)

    predictions = forecaster.predict(history)

    assert len(predictions) == len(history) - 3
    assert np.isfinite(predictions).all()