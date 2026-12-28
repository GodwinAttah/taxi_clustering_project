"""Loading and cleaning helpers for the taxi trip dataset."""

from pathlib import Path

import pandas as pd


# ======================== Features used by K-Means =========================
FEATURES = [
    "trip_distance",
    "trip_duration",
    "fare_amount",
    "passenger_count",
]


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load taxi trips from a Parquet file."""
    return pd.read_parquet(file_path)


# ====================== Parse, clean, and filter trips =====================
def preprocess_data(
    data: pd.DataFrame,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Create trip duration, retain useful features, and filter invalid values.

    Quantile bounds are recalculated for each feature after the preceding
    feature's rows have been filtered, matching the supplied cleaning flow.
    """
    # Reject invalid trimming settings before touching the input data.
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")

    # Check the source schema so missing columns produce a useful error.
    required_columns = {
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "trip_distance",
        "fare_amount",
        "passenger_count",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Parse timestamps and calculate trip duration in minutes.
    cleaned = data.copy()
    cleaned["tpep_pickup_datetime"] = pd.to_datetime(
        cleaned["tpep_pickup_datetime"], errors="coerce"
    )
    cleaned["tpep_dropoff_datetime"] = pd.to_datetime(
        cleaned["tpep_dropoff_datetime"], errors="coerce"
    )
    cleaned["trip_duration"] = (
        cleaned["tpep_dropoff_datetime"] - cleaned["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # Keep the clustering inputs, then remove incomplete and nonpositive trips.
    cleaned = cleaned[FEATURES].copy().dropna()
    cleaned = cleaned[
        (cleaned["trip_distance"] > 0)
        & (cleaned["trip_duration"] > 0)
        & (cleaned["fare_amount"] > 0)
        & (cleaned["passenger_count"] > 0)
    ]

    # Trim extreme values per feature; later bounds use rows retained so far.
    for column in FEATURES:
        lower = cleaned[column].quantile(lower_quantile)
        upper = cleaned[column].quantile(upper_quantile)
        cleaned = cleaned[
            (cleaned[column] >= lower) & (cleaned[column] <= upper)
        ]

    return cleaned.copy()
