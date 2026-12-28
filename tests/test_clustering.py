from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Make application modules importable when PyCharm starts pytest from the
# outer workspace folder instead of the nested application directory.
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data_preprocessing import load_data, preprocess_data


# ========================== Data loading test ==============================
# Verify that the supplied Parquet file loads with the expected dataset schema.
def test_load_data_reads_project_parquet():
    data_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "yellow_tripdata_2026-01.parquet"
    )

    data = load_data(data_path)

    assert data.shape == (3_724_889, 20)
    assert "trip_distance" in data.columns
    assert "tpep_pickup_datetime" in data.columns


# ========================== Data cleaning tests ============================
# Confirm that missing data, invalid timestamps, and nonpositive trips are removed.
def test_preprocess_data_removes_missing_and_invalid_records():
    data = pd.DataFrame(
        {
            "tpep_pickup_datetime": [
                "2026-01-01 00:00:00",
                "2026-01-01 00:10:00",
                "2026-01-01 00:20:00",
                "2026-01-01 00:30:00",
                "not-a-timestamp",
                "2026-01-01 00:50:00",
                "2026-01-01 01:00:00",
                "2026-01-01 01:30:00",
            ],
            "tpep_dropoff_datetime": [
                "2026-01-01 00:10:00",
                "2026-01-01 00:20:00",
                "2026-01-01 00:30:00",
                "2026-01-01 00:20:00",
                "2026-01-01 00:45:00",
                "2026-01-01 01:00:00",
                "2026-01-01 01:20:00",
                "2026-01-01 01:30:00",
            ],
            "trip_distance": [2.0, np.nan, -1.0, 3.0, 4.0, 1.0, 8.0, 5.0],
            "fare_amount": [10.0, 12.0, 15.0, 15.0, 20.0, 0.0, 30.0, 18.0],
            "passenger_count": [1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 3.0, 0.0],
        }
    )

    cleaned = preprocess_data(data, lower_quantile=0, upper_quantile=1)

    assert cleaned.index.tolist() == [0, 6]
    assert cleaned.isna().sum().sum() == 0
    assert (cleaned > 0).all().all()
    assert cleaned.columns.tolist() == [
        "trip_distance",
        "trip_duration",
        "fare_amount",
        "passenger_count",
    ]


# Missing source fields should fail early with a clear validation error.
def test_preprocess_data_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        preprocess_data(pd.DataFrame({"trip_distance": [1.0]}))


# =========================== Scaling test ==================================
# Standardization should center each feature and give it unit variance.
def test_standard_scaler_centers_and_scales_features():
    data = np.array([[2, 10], [4, 20], [6, 30]])

    scaled = StandardScaler().fit_transform(data)

    assert np.allclose(scaled.mean(axis=0), [0, 0])
    assert np.allclose(scaled.std(axis=0), [1, 1])


# ========================== K-Means tests ==================================
# Well-separated synthetic groups should produce all three requested labels.
def test_kmeans_creates_three_clusters():
    data = np.array(
        [
            [1, 2], [2, 3], [3, 4],
            [10, 11], [11, 12], [12, 13],
            [20, 21], [21, 22], [22, 23],
        ]
    )
    model = KMeans(n_clusters=3, random_state=42, n_init=10)

    labels = model.fit_predict(data)

    assert len(np.unique(labels)) == 3


# K-Means must reject more clusters than there are observations.
def test_invalid_cluster_count_raises_value_error():
    data = np.array([[1, 2], [3, 4]])
    model = KMeans(n_clusters=3, random_state=42, n_init=10)

    with pytest.raises(ValueError):
        model.fit(data)
