import pandas as pd
import pytest

from src.data.feature_engineering import RetailFeatureEngineer # type: ignore


def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["A"] * 5,
            "item_id": ["ITEM_1"] * 5,
            "store_id": ["CA_1"] * 5,
            "date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                ]
            ),
            "sales": [10, 20, 30, 40, 50],
            "sell_price": [10.0, 10.0, 11.0, 11.0, 9.0],
        }
    )


def test_add_temporal_features():
    engineer = RetailFeatureEngineer()

    result = engineer.add_temporal_features(sample_data())

    assert "day_of_week" in result.columns
    assert "month" in result.columns
    assert "year" in result.columns
    assert "is_weekend" in result.columns

    assert result.loc[0, "day_of_week"] == 3
    assert result.loc[0, "month"] == 1
    assert result.loc[0, "year"] == 2026
    assert not result.loc[0, "is_weekend"]


def test_add_lag_features():
    engineer = RetailFeatureEngineer()

    result = engineer.add_lag_features(
        sample_data(),
        lags=[1, 2],
    )

    assert "sales_lag_1" in result.columns
    assert "sales_lag_2" in result.columns

    assert pd.isna(result.loc[0, "sales_lag_1"])
    assert result.loc[1, "sales_lag_1"] == 10
    assert result.loc[2, "sales_lag_1"] == 20

    assert pd.isna(result.loc[0, "sales_lag_2"])
    assert pd.isna(result.loc[1, "sales_lag_2"])
    assert result.loc[2, "sales_lag_2"] == 10


def test_lags_are_grouped_by_item_and_store():
    df = pd.DataFrame(
        {
            "id": ["A", "A", "B", "B"],
            "item_id": ["ITEM_1", "ITEM_1", "ITEM_2", "ITEM_2"],
            "store_id": ["CA_1", "CA_1", "CA_1", "CA_1"],
            "date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-01",
                    "2026-01-02",
                ]
            ),
            "sales": [10, 20, 100, 200],
        }
    )

    engineer = RetailFeatureEngineer()

    result = engineer.add_lag_features(df, lags=[1])

    assert pd.isna(result.loc[0, "sales_lag_1"])
    assert result.loc[1, "sales_lag_1"] == 10

    assert pd.isna(result.loc[2, "sales_lag_1"])
    assert result.loc[3, "sales_lag_1"] == 100


def test_add_rolling_features():
    engineer = RetailFeatureEngineer()

    result = engineer.add_rolling_features(
        sample_data(),
        windows=[3],
    )

    assert "sales_rolling_mean_3" in result.columns

    assert pd.isna(result.loc[0, "sales_rolling_mean_3"])
    assert pd.isna(result.loc[1, "sales_rolling_mean_3"])

    assert result.loc[2, "sales_rolling_mean_3"] == 20
    assert result.loc[3, "sales_rolling_mean_3"] == 30
    assert result.loc[4, "sales_rolling_mean_3"] == 40


def test_add_price_features():
    engineer = RetailFeatureEngineer()

    result = engineer.add_price_features(sample_data())

    assert "price_change" in result.columns
    assert "price_change_pct" in result.columns

    assert pd.isna(result.loc[0, "price_change"])
    assert result.loc[1, "price_change"] == 0
    assert result.loc[2, "price_change"] == 1
    assert result.loc[3, "price_change"] == 0
    assert result.loc[4, "price_change"] == -2


def test_features_preserve_row_count():
    engineer = RetailFeatureEngineer()

    df = sample_data()

    result = engineer.create_features(df)

    assert len(result) == len(df)


def test_missing_sales_column_raises_error():
    engineer = RetailFeatureEngineer()

    df = sample_data().drop(columns=["sales"])

    with pytest.raises(KeyError):
        engineer.add_lag_features(df, lags=[1])


def test_missing_date_column_raises_error():
    engineer = RetailFeatureEngineer()

    df = sample_data().drop(columns=["date"])

    with pytest.raises(KeyError):
        engineer.add_temporal_features(df)