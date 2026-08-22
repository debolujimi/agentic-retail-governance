from pathlib import Path

import pandas as pd  # type: ignore
import pytest

from src.data.m5_profiler import M5Profiler


def create_test_dataset(tmp_path: Path) -> Path:
    data_path = tmp_path / "m5"
    data_path.mkdir()

    sales = pd.DataFrame(
        {
            "id": ["A", "B"],
            "item_id": ["ITEM_1", "ITEM_2"],
            "dept_id": ["DEP_1", "DEP_1"],
            "cat_id": ["CAT_1", "CAT_1"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
            "d_1": [2, 5],
            "d_2": [3, 7],
        }
    )

    calendar = pd.DataFrame(
        {
            "d": ["d_1", "d_2"],
            "date": [
                "2011-01-29",
                "2011-01-30",
            ],
        }
    )

    prices = pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "item_id": ["ITEM_1"],
            "wm_yr_wk": [11101],
            "sell_price": [9.58],
        }
    )

    sales.to_csv(
        data_path / "sales_train_validation.csv",
        index=False,
    )

    calendar.to_csv(
        data_path / "calendar.csv",
        index=False,
    )

    prices.to_csv(
        data_path / "sell_prices.csv",
        index=False,
    )

    return data_path


def test_m5_profiler(tmp_path):
    data_path = create_test_dataset(tmp_path)

    profiler = M5Profiler(data_path)
    profile = profiler.profile()

    assert profile.sales_rows == 2
    assert profile.sales_columns == 8
    assert profile.calendar_rows == 2
    assert profile.price_rows == 1

    assert profile.unique_items == 2
    assert profile.unique_stores == 1
    assert profile.unique_departments == 1
    assert profile.unique_categories == 1
    assert profile.unique_states == 1

    assert profile.total_sales == 17

    assert profile.date_start == "2011-01-29"
    assert profile.date_end == "2011-01-30"


def test_m5_profiler_missing_sales_file(tmp_path):
    data_path = tmp_path / "m5"
    data_path.mkdir()

    with pytest.raises(FileNotFoundError):
        M5Profiler(data_path).profile()