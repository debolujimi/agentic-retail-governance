from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.m5_preparer import M5Preparer

from experiments.data.m5_sampling import (
    EXPECTED_STORES,
    IDENTIFIER_COLUMNS,
    MIN_POSITIVE_TRAIN_DAYS,
    RAW_FILES,
    SELECTION_SEED,
    M5Window,
    calculate_sha256,
    load_training_selection,
)


def verify_sampling_manifest(
    raw_dir: Path,
    manifest_path: Path,
    expected_stores: int,
) -> tuple[M5Window, pd.DataFrame]:

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest["schema_version"] != 1:

        raise ValueError(
            "Unsupported sampling manifest version."
        )

    if (
        manifest["selection_seed"] != SELECTION_SEED
        or manifest["minimum_positive_training_days"]
        != MIN_POSITIVE_TRAIN_DAYS
    ):

        raise ValueError(
            "Sampling configuration has changed."
        )

    for filename in RAW_FILES:

        path = raw_dir / filename

        recorded = manifest["raw_files"][filename]

        if (
            path.stat().st_size != recorded["bytes"]
            or calculate_sha256(path)
            != recorded["sha256"]
        ):

            raise ValueError(
                f"Raw dataset integrity check failed: {filename}"
            )

    window, expected_selection = load_training_selection(
        raw_dir / "sales_train_validation.csv"
    )

    expected_window = {
        "train": list(window.train),
        "validation": list(window.validation),
        "test": list(window.test),
    }

    if manifest["window"] != expected_window:

        raise ValueError(
            "Manifest observation window has changed."
        )

    selected = pd.DataFrame(
        manifest["selected_series"]
    )

    if (
        len(selected) != expected_stores
        or manifest["selected_series_count"]
        != expected_stores
    ):

        raise ValueError(
            "Unexpected number of selected series."
        )

    try:

        pd.testing.assert_frame_equal(
            selected.reset_index(drop=True),
            expected_selection.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )

    except AssertionError as exc:

        raise ValueError(
            "Manifest selection differs from "
            "the training-only sampling procedure."
        ) from exc

    return window, selected


def read_selected_sales(
    sales_path: Path,
    selected: pd.DataFrame,
    window: M5Window,
) -> pd.DataFrame:

    required_columns = (
        list(IDENTIFIER_COLUMNS)
        + list(window.days)
    )

    selected_ids = set(
        selected["id"]
    )

    parts = []

    for chunk in pd.read_csv(
        sales_path,
        usecols=required_columns,
        chunksize=2048,
    ):

        matching = chunk[
            chunk["id"].isin(selected_ids)
        ]

        if not matching.empty:

            parts.append(matching)

    if not parts:

        raise ValueError(
            "No selected sales series found."
        )

    sales = pd.concat(
        parts,
        ignore_index=True,
    )

    if (
        len(sales) != len(selected)
        or sales["id"].duplicated().any()
        or set(sales["id"]) != selected_ids
    ):

        raise ValueError(
            "Selected sales series are missing or duplicated."
        )

    values = sales[
        list(window.days)
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.equal(
            values,
            np.floor(values),
        ).all()
    ):

        raise ValueError(
            "M5 unit sales must contain finite, "
            "non-negative integer observations."
        )

    return sales


def read_selected_calendar(
    calendar_path: Path,
    window: M5Window,
) -> pd.DataFrame:

    calendar = pd.read_csv(
        calendar_path,
        usecols=[
            "d",
            "date",
            "wm_yr_wk",
        ],
    )

    calendar = calendar[
        calendar["d"].isin(window.days)
    ].copy()

    if (
        calendar["d"].duplicated().any()
        or set(calendar["d"]) != set(window.days)
    ):

        raise ValueError(
            "Incomplete or duplicated calendar mapping."
        )

    calendar = (
        calendar.set_index("d")
        .loc[list(window.days)]
        .reset_index()
    )

    calendar["date"] = pd.to_datetime(
        calendar["date"],
        errors="raise",
    )

    if (
        calendar["date"].isna().any()
        or calendar["wm_yr_wk"].isna().any()
    ):

        raise ValueError(
            "Calendar contains missing values."
        )

    if not (
        calendar["date"].diff().iloc[1:]
        == pd.Timedelta(days=1)
    ).all():

        raise ValueError(
            "Calendar dates must be consecutive."
        )

    return calendar


def read_selected_prices(
    prices_path: Path,
    selected: pd.DataFrame,
    calendar: pd.DataFrame,
) -> pd.DataFrame:

    pairs = selected[
        ["store_id", "item_id"]
    ].drop_duplicates()

    weeks = set(
        calendar["wm_yr_wk"]
    )

    price_columns = [
        "store_id",
        "item_id",
        "wm_yr_wk",
        "sell_price",
    ]

    parts = []

    for chunk in pd.read_csv(
        prices_path,
        usecols=price_columns,
        chunksize=200000,
    ):

        relevant = chunk[
            chunk["wm_yr_wk"].isin(weeks)
        ]

        relevant = relevant.merge(
            pairs,
            on=["store_id", "item_id"],
            how="inner",
            validate="many_to_one",
        )

        if not relevant.empty:

            parts.append(relevant)

    if parts:

        prices = pd.concat(
            parts,
            ignore_index=True,
        )

    else:

        prices = pd.DataFrame(
            {
                "store_id": pd.Series(dtype=str),
                "item_id": pd.Series(dtype=str),
                "wm_yr_wk": pd.Series(dtype=int),
                "sell_price": pd.Series(dtype=float),
            }
        )

    if prices.duplicated(
        ["store_id", "item_id", "wm_yr_wk"]
    ).any():

        raise ValueError(
            "Duplicate weekly price records detected."
        )

    available = prices[
        "sell_price"
    ].dropna().to_numpy(dtype=float)

    if (
        not np.isfinite(available).all()
        or (available <= 0).any()
    ):

        raise ValueError(
            "Available prices must be finite and positive."
        )

    return prices


def prepare_m5_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    expected_stores: int = EXPECTED_STORES,
) -> tuple[pd.DataFrame, dict]:

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    sampling_path = (
        output_dir / "m5_sampling_manifest.json"
    )

    window, selected = verify_sampling_manifest(
        raw_dir,
        sampling_path,
        expected_stores,
    )

    sales = read_selected_sales(
        raw_dir / "sales_train_validation.csv",
        selected,
        window,
    )

    calendar = read_selected_calendar(
        raw_dir / "calendar.csv",
        window,
    )

    prices = read_selected_prices(
        raw_dir / "sell_prices.csv",
        selected,
        calendar,
    )

    preparer = M5Preparer(raw_dir)

    long_sales = preparer.transform_sales_to_long(
        sales
    )

    enriched = preparer.enrich_with_calendar(
        long_sales,
        calendar,
    )

    enriched = preparer.enrich_with_prices(
        enriched,
        prices,
    )

    partition_map = {
        **{
            day: "TRAIN"
            for day in window.train
        },
        **{
            day: "VALIDATION"
            for day in window.validation
        },
        **{
            day: "TEST"
            for day in window.test
        },
    }

    enriched["partition"] = (
        enriched["d"].map(partition_map)
    )

    enriched["sku"] = enriched["id"]

    enriched["observed_sales"] = (
        enriched["sales"].astype(int)
    )

    # Compatibility with the existing forecasting input.
    # This represents observed sales, not latent demand.
    enriched["demand"] = enriched["observed_sales"]

    enriched["price"] = enriched["sell_price"]

    enriched["price_available"] = (
        enriched["price"].notna()
    )

    columns = [
        "date",
        "sku",
        "price",
        "demand",
        "observed_sales",
        "price_available",
        "partition",
        "d",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "wm_yr_wk",
    ]

    prepared = (
        enriched[columns]
        .sort_values(["store_id", "date"])
        .reset_index(drop=True)
    )

    expected_rows = (
        len(selected) * len(window.days)
    )

    if len(prepared) != expected_rows:

        raise ValueError(
            "Unexpected prepared dataset size."
        )

    if prepared.duplicated(
        ["sku", "date"]
    ).any():

        raise ValueError(
            "Duplicate prepared SKU-date observations."
        )

    if prepared[
        ["date", "demand", "partition"]
    ].isna().any().any():

        raise ValueError(
            "Essential prepared observations are missing."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "retail_sales_sample.csv"
    )

    prepared.to_csv(
        output_path,
        index=False,
    )

    partition_counts = {}

    for partition, group in prepared.groupby(
        "partition"
    ):

        partition_counts[partition] = {
            "observations": len(group),
            "zero_sales": int(
                (group["observed_sales"] == 0).sum()
            ),
            "missing_prices": int(
                group["price"].isna().sum()
            ),
        }

    quality = {
        "schema_version": 1,
        "sampling_manifest_sha256": (
            calculate_sha256(sampling_path)
        ),
        "prepared_dataset_sha256": (
            calculate_sha256(output_path)
        ),
        "observations": len(prepared),
        "unique_series": prepared["sku"].nunique(),
        "unique_stores": prepared["store_id"].nunique(),
        "date_start": str(
            prepared["date"].min().date()
        ),
        "date_end": str(
            prepared["date"].max().date()
        ),
        "partition_counts": partition_counts,
        "missing_prices": int(
            prepared["price"].isna().sum()
        ),
        "positive_sales_without_price": int(
            (
                (prepared["observed_sales"] > 0)
                & prepared["price"].isna()
            ).sum()
        ),
        "sales_measure": "Observed daily unit sales",
        "price_imputation": "None",
    }

    manifest_path = (
        output_dir / "m5_preparation_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            quality,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return prepared, quality


def main() -> None:

    prepared, quality = prepare_m5_dataset(
        raw_dir="data/raw/m5",
        output_dir="data/processed/m5",
    )

    print("=" * 70)
    print("PAPER 5 - M5 DATA PREPARATION")
    print("=" * 70)

    print("\nDataset quality:")

    print(
        json.dumps(
            quality,
            indent=2,
        )
    )

    print("\nObservations per series:")

    print(
        prepared.groupby("sku")
        .size()
        .to_string()
    )

    print("\nPrepared data saved locally.")

    print(
        "data/processed/m5/retail_sales_sample.csv"
    )


if __name__ == "__main__":
    main()