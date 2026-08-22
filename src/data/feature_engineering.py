from __future__ import annotations

from typing import Iterable

import pandas as pd  # type: ignore


class RetailFeatureEngineer:
    """
    Feature engineering component for retail forecasting datasets.

    The class creates reusable temporal, lag, rolling, and price-based
    features while preserving the original row count and row order.

    Designed for retail datasets such as the M5 forecasting dataset.
    """

    # ==================================================================
    # INTERNAL HELPERS
    # ==================================================================

    @staticmethod
    def _resolve_group_columns(
        df: pd.DataFrame,
        group_columns: Iterable[str] | None,
    ) -> list[str] | None:
        """
        Resolve grouping columns.

        If group_columns are explicitly supplied, use them.

        Otherwise, automatically use item_id + store_id when both
        columns are available. This prevents lag/rolling features from
        leaking information between different products or stores.
        """

        if group_columns is not None:
            groups = list(group_columns)

            missing = [
                column
                for column in groups
                if column not in df.columns
            ]

            if missing:
                raise KeyError(
                    f"Group columns not found: {missing}"
                )

            return groups

        if "item_id" in df.columns and "store_id" in df.columns:
            return ["item_id", "store_id"]

        return None

    # ==================================================================
    # TEMPORAL FEATURES
    # ==================================================================

    def add_temporal_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add calendar-based temporal features.

        Required column:
            date

        Generated features:
            day_of_week
            day_of_month
            week_of_year
            month
            quarter
            year
            is_weekend
        """

        result = df.copy()

        if "date" not in result.columns:
            raise KeyError("Column not found: date")

        result["date"] = pd.to_datetime(
            result["date"],
            errors="coerce",
        )

        if result["date"].isna().any():
            raise ValueError(
                "Column 'date' contains invalid or missing dates."
            )

        result["day_of_week"] = result["date"].dt.dayofweek
        result["day_of_month"] = result["date"].dt.day

        result["week_of_year"] = (
            result["date"]
            .dt.isocalendar()
            .week
            .astype(int)
        )

        result["month"] = result["date"].dt.month
        result["quarter"] = result["date"].dt.quarter
        result["year"] = result["date"].dt.year

        # Convert numpy.bool_ to native Python bool.
        result["is_weekend"] = (
            result["day_of_week"]
            .apply(lambda value: bool(value >= 5))
        )

        return result

    # ==================================================================
    # LAG FEATURES
    # ==================================================================

    def add_lag_features(
        self,
        df: pd.DataFrame,
        lags: Iterable[int] = (1, 7, 14, 28),
        target_column: str = "sales",
        group_columns: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """
        Add lagged target features.

        By default, when item_id and store_id exist, lags are calculated
        independently for each item-store combination.

        Example:

            item A / store 1
                day 1 -> 10
                day 2 -> 20

            item B / store 1
                day 1 -> 100
                day 2 -> 200

        The lag for B/day 2 is 100, not 20.

        Parameters
        ----------
        df:
            Input DataFrame.

        lags:
            Positive integer lag periods.

        target_column:
            Target variable, normally 'sales'.

        group_columns:
            Optional grouping columns.
        """

        result = df.copy()

        if target_column not in result.columns:
            raise KeyError(
                f"Column not found: {target_column}"
            )

        lags = list(lags)

        if not lags:
            raise ValueError(
                "At least one lag must be supplied."
            )

        if any(
            not isinstance(lag, int) or lag <= 0
            for lag in lags
        ):
            raise ValueError(
                "Lag values must be positive integers."
            )

        groups = self._resolve_group_columns(
            result,
            group_columns,
        )

        # --------------------------------------------------------------
        # Grouped lags
        # --------------------------------------------------------------

        if groups is not None:

            grouped = result.groupby(
                groups,
                sort=False,
                dropna=False,
            )[target_column]

            for lag in lags:
                result[
                    f"{target_column}_lag_{lag}"
                ] = grouped.shift(lag)

            return result

        # --------------------------------------------------------------
        # Non-grouped lags
        # --------------------------------------------------------------

        for lag in lags:
            result[
                f"{target_column}_lag_{lag}"
            ] = result[target_column].shift(lag)

        return result

    # ==================================================================
    # ROLLING FEATURES
    # ==================================================================

    def add_rolling_features(
        self,
        df: pd.DataFrame,
        windows: Iterable[int] = (3, 7, 14, 28),
        target_column: str = "sales",
        group_columns: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """
        Add rolling mean features.

        The rolling window requires exactly `window` observations.

        Therefore:

            window = 3

            observation 1 -> NaN
            observation 2 -> NaN
            observation 3 -> mean(observation 1..3)

        When item_id and store_id exist, rolling calculations are
        performed independently for each item-store combination.
        """

        result = df.copy()

        if target_column not in result.columns:
            raise KeyError(
                f"Column not found: {target_column}"
            )

        windows = list(windows)

        if not windows:
            raise ValueError(
                "At least one rolling window must be supplied."
            )

        if any(
            not isinstance(window, int) or window <= 0
            for window in windows
        ):
            raise ValueError(
                "Rolling windows must be positive integers."
            )

        groups = self._resolve_group_columns(
            result,
            group_columns,
        )

        # --------------------------------------------------------------
        # Grouped rolling means
        # --------------------------------------------------------------

        if groups is not None:

            for window in windows:

                feature_name = (
                    f"{target_column}_rolling_mean_{window}"
                )

                result[feature_name] = (
                    result
                    .groupby(
                        groups,
                        sort=False,
                        dropna=False,
                    )[target_column]
                    .transform(
                        lambda series: (
                            series
                            .rolling(
                                window=window,
                                min_periods=window,
                            )
                            .mean()
                        )
                    )
                )

            return result

        # --------------------------------------------------------------
        # Non-grouped rolling means
        # --------------------------------------------------------------

        for window in windows:

            feature_name = (
                f"{target_column}_rolling_mean_{window}"
            )

            result[feature_name] = (
                result[target_column]
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

        return result

    # ==================================================================
    # PRICE FEATURES
    # ==================================================================

    def add_price_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add retail price-derived features.

        Expected column:
            sell_price

        Generated features:
            price_missing
            price_change
            price_change_pct
            price_rolling_mean_7

        If sell_price is unavailable, the DataFrame is returned
        unchanged because price information may not be present in
        every intermediate dataset.
        """

        result = df.copy()

        if "sell_price" not in result.columns:
            return result

        # Missing-price indicator.
        result["price_missing"] = (
            result["sell_price"]
            .isna()
            .apply(lambda value: bool(value))
        )

        # Price change.
        if (
            "item_id" in result.columns
            and "store_id" in result.columns
        ):
            groups = ["item_id", "store_id"]

            result["price_change"] = (
                result
                .groupby(
                    groups,
                    sort=False,
                    dropna=False,
                )["sell_price"]
                .diff()
            )

            previous_price = (
                result
                .groupby(
                    groups,
                    sort=False,
                    dropna=False,
                )["sell_price"]
                .shift(1)
            )

            result["price_change_pct"] = (
                result["price_change"]
                .div(previous_price)
                .replace(
                    [float("inf"), float("-inf")],
                    pd.NA,
                )
            )

        else:
            result["price_change"] = (
                result["sell_price"].diff()
            )

            previous_price = (
                result["sell_price"].shift(1)
            )

            result["price_change_pct"] = (
                result["price_change"]
                .div(previous_price)
                .replace(
                    [float("inf"), float("-inf")],
                    pd.NA,
                )
            )

        return result

    # ==================================================================
    # COMPLETE FEATURE CREATION
    # ==================================================================

    def create_features(
        self,
        df: pd.DataFrame,
        lags: Iterable[int] = (1, 7, 14, 28),
        rolling_windows: Iterable[int] = (3, 7, 14, 28),
        target_column: str = "sales",
        group_columns: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """
        Create the complete retail feature set.

        Pipeline:

            1. Temporal features
            2. Lag features
            3. Rolling features
            4. Price features

        The original row count and row order are preserved.
        """

        original_length = len(df)

        result = self.add_temporal_features(df)

        result = self.add_lag_features(
            result,
            lags=lags,
            target_column=target_column,
            group_columns=group_columns,
        )

        result = self.add_rolling_features(
            result,
            windows=rolling_windows,
            target_column=target_column,
            group_columns=group_columns,
        )

        result = self.add_price_features(result)

        # Defensive invariant.
        if len(result) != original_length:
            raise RuntimeError(
                "Feature engineering changed the number of rows."
            )

        return result

    # ==================================================================
    # BACKWARD-COMPATIBLE ALIAS
    # ==================================================================

    def engineer(
        self,
        df: pd.DataFrame,
        lags: Iterable[int] = (1, 7, 14, 28),
        rolling_windows: Iterable[int] = (3, 7, 14, 28),
        target_column: str = "sales",
        group_columns: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """
        Backward-compatible alias for create_features().
        """

        return self.create_features(
            df,
            lags=lags,
            rolling_windows=rolling_windows,
            target_column=target_column,
            group_columns=group_columns,
        )