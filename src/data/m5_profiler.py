from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd  # type: ignore


@dataclass
class M5Profile:
    """
    Summary profile of the M5 dataset.
    """

    sales_rows: int
    sales_columns: int
    calendar_rows: int
    price_rows: int
    unique_items: int
    unique_stores: int
    unique_departments: int
    unique_categories: int
    unique_states: int
    total_sales: int
    sales_missing_values: int
    price_missing_values: int
    calendar_missing_values: int
    date_start: str
    date_end: str


class M5Profiler:
    """
    Profiles the real M5 dataset without unnecessarily converting
    the entire 120+ MB sales table into long format.
    """

    def __init__(self, data_path: str | Path):
        self.data_path = Path(data_path)

    def profile(self) -> M5Profile:
        sales_path = self.data_path / "sales_train_validation.csv"
        calendar_path = self.data_path / "calendar.csv"
        prices_path = self.data_path / "sell_prices.csv"

        if not sales_path.exists():
            raise FileNotFoundError(
                f"Sales dataset not found: {sales_path}"
            )

        if not calendar_path.exists():
            raise FileNotFoundError(
                f"Calendar dataset not found: {calendar_path}"
            )

        if not prices_path.exists():
            raise FileNotFoundError(
                f"Price dataset not found: {prices_path}"
            )

        sales = pd.read_csv(sales_path)
        calendar = pd.read_csv(calendar_path)
        prices = pd.read_csv(prices_path)

        day_columns = [
            column
            for column in sales.columns
            if str(column).startswith("d_")
        ]

        total_sales = int(
            sales[day_columns]
            .fillna(0)
            .sum()
            .sum()
        )

        return M5Profile(
            sales_rows=len(sales),
            sales_columns=len(sales.columns),
            calendar_rows=len(calendar),
            price_rows=len(prices),
            unique_items=sales["item_id"].nunique(),
            unique_stores=sales["store_id"].nunique(),
            unique_departments=sales["dept_id"].nunique(),
            unique_categories=sales["cat_id"].nunique(),
            unique_states=sales["state_id"].nunique(),
            total_sales=total_sales,
            sales_missing_values=int(sales.isna().sum().sum()),
            price_missing_values=int(prices.isna().sum().sum()),
            calendar_missing_values=int(calendar.isna().sum().sum()),
            date_start=str(calendar["date"].min()),
            date_end=str(calendar["date"].max()),
        )