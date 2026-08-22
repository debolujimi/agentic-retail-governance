import pandas as pd  # type: ignore

from src.data.m5_preparer import M5Preparer


def test_transform_sales_to_long():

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

    preparer = M5Preparer("data/raw/m5")

    result = preparer.transform_sales_to_long(sales)

    assert len(result) == 4

    assert set(result["d"]) == {"d_1", "d_2"}

    assert "sales" in result.columns

    assert result["sales"].tolist() == [2, 3, 5, 7]

def test_enrich_with_calendar():

    sales = pd.DataFrame(
        {
            "id": ["A"],
            "item_id": ["ITEM_1"],
            "dept_id": ["DEP_1"],
            "cat_id": ["CAT_1"],
            "store_id": ["CA_1"],
            "state_id": ["CA"],
            "d": ["d_1"],
            "sales": [10],
        }
    )

    calendar = pd.DataFrame(
        {
            "d": ["d_1"],
            "date": ["2011-01-29"],
            "wm_yr_wk": [11101],
            "weekday": ["Saturday"],
            "month": [1],
            "year": [2011],
        }
    )

    preparer = M5Preparer("data/raw/m5")

    result = preparer.enrich_with_calendar(
        sales,
        calendar,
    )

    assert len(result) == 1
    assert result.loc[0, "date"] == pd.Timestamp("2011-01-29")
    assert result.loc[0, "wm_yr_wk"] == 11101
    assert result.loc[0, "weekday"] == "Saturday"


def test_enrich_with_prices():

    sales = pd.DataFrame(
        {
            "id": ["A"],
            "item_id": ["ITEM_1"],
            "dept_id": ["DEP_1"],
            "cat_id": ["CAT_1"],
            "store_id": ["CA_1"],
            "state_id": ["CA"],
            "d": ["d_1"],
            "sales": [10],
            "wm_yr_wk": [11101],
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

    preparer = M5Preparer("data/raw/m5")

    result = preparer.enrich_with_prices(
        sales,
        prices,
    )

    assert len(result) == 1
    assert result.loc[0, "sell_price"] == 9.58   