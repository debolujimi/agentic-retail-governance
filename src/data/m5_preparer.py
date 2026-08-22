from __future__ import annotations

from pathlib import Path

import pandas as pd  # type: ignore


class M5Preparer:
    """
    Preparation pipeline for the M5 retail forecasting dataset.

    Responsibilities:
    - Transform M5 wide-format sales data into long format.
    - Enrich sales observations with calendar information.
    - Enrich sales observations with selling-price information.
    """

    def __init__(self, data_path: str | Path):
        self.data_path = Path(data_path)

    def transform_sales_to_long(
        self,
        sales: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Transform M5 wide-format sales data into long format.
        """

        identifier_columns = [
            "id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
        ]

        missing_columns = [
            column
            for column in identifier_columns
            if column not in sales.columns
        ]

        if missing_columns:
            raise KeyError(
                f"Missing required M5 columns: {missing_columns}"
            )

        day_columns = [
            column
            for column in sales.columns
            if str(column).startswith("d_")
        ]

        if not day_columns:
            raise ValueError(
                "No M5 day columns found. Expected columns such as d_1, d_2."
            )

        result = sales.melt(
            id_vars=identifier_columns,
            value_vars=day_columns,
            var_name="d",
            value_name="sales",
        )

        result["_day_number"] = (
            result["d"]
            .str.extract(r"(\d+)", expand=False)
            .astype(int)
        )

        result = (
            result
            .sort_values(
                by=["id", "_day_number"],
                kind="stable",
            )
            .drop(columns="_day_number")
            .reset_index(drop=True)
        )

        return result

    def enrich_with_calendar(
        self,
        sales: pd.DataFrame,
        calendar: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Join M5 sales observations with calendar information using d.
        """

        if "d" not in sales.columns:
            raise KeyError("Sales data must contain column: d")

        if "d" not in calendar.columns:
            raise KeyError("Calendar data must contain column: d")

        result = sales.merge(
            calendar,
            on="d",
            how="left",
            validate="many_to_one",
            suffixes=("", "_calendar"),
        )

        if "date" in result.columns:
            result["date"] = pd.to_datetime(
                result["date"],
                errors="coerce",
            )

        return result

    def enrich_with_prices(
        self,
        sales: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Join M5 selling-price information.

        The M5 price table is keyed by:
        store_id + item_id + wm_yr_wk.
        """

        required_sales_columns = [
            "store_id",
            "item_id",
            "wm_yr_wk",
        ]

        required_price_columns = [
            "store_id",
            "item_id",
            "wm_yr_wk",
            "sell_price",
        ]

        missing_sales = [
            column
            for column in required_sales_columns
            if column not in sales.columns
        ]

        missing_prices = [
            column
            for column in required_price_columns
            if column not in prices.columns
        ]

        if missing_sales:
            raise KeyError(
                f"Sales data missing required columns: {missing_sales}"
            )

        if missing_prices:
            raise KeyError(
                f"Price data missing required columns: {missing_prices}"
            )

        result = sales.merge(
            prices[
                [
                    "store_id",
                    "item_id",
                    "wm_yr_wk",
                    "sell_price",
                ]
            ],
            on=[
                "store_id",
                "item_id",
                "wm_yr_wk",
            ],
            how="left",
            validate="many_to_one",
        )

        return result