# Taxi trip data quality review

## Dataset overview

The input file is `data/yellow_tripdata_2026-01.parquet`. It contains 3,724,889 trip records and 20 columns covering vendor, pickup and drop-off times, passenger and location identifiers, distance, fare, tips, and surcharges. The pickup timestamps are mostly in January 2026, with a small number of month-boundary records.

No records were removed for this review. The counts below describe flags for investigation, not a final cleaning policy.

## Findings

| Check | Finding | Initial interpretation |
|---|---:|---|
| Missing values | `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge`, and `Airport_fee` each have 1,088,058 missing values (about 29.2%). The exact same rows are missing all five fields; the other 15 columns have no missing values. | This shared pattern may reflect unavailable fields for particular records or vendors, rather than five independent data-entry problems. Keep missingness explicit; do not impute without a reason. |
| Zero trip distance | 125,738 trips (about 3.4%); no negative distances. Of the zero-distance trips, 122,482 have a positive fare. | Could include canceled/very short trips, flat-rate charges, or GPS/reporting issues. Review with duration, fare, and payment context before filtering. |
| Negative fare | 39,463 trips (about 1.1%); 39,445 also have a negative `total_amount`. | Likely includes refunds, reversals, or adjustments (negative fares are concentrated in payment types 2, 3, and 4). They are unusual for trip-cost analysis but are not automatically invalid. |
| Very long distance | 620 trips exceed 50 miles; 162 exceed 100 miles. Maximum is 269,097.48 miles. | Some long intercity trips may be legitimate, but the extreme maximum is implausible for one taxi trip and strongly suggests a data error. Inspect the tail before choosing a threshold; do not discard all long trips automatically. |
| Timestamps | No missing pickup/drop-off timestamps. One trip has drop-off before pickup (11.7 minutes earlier); 45,069 have equal pickup/drop-off times; 35 last longer than 24 hours. | The reversed interval is invalid or mistyped. Equal times may be rounding or very short trips. Multi-day durations paired with short/zero distances are suspicious; inspect before exclusion. |
| Month boundaries | 7 pickups fall outside January; 2,284 drop-offs fall outside January. | A trip can cross the month boundary, and small adjacent-month pickup counts may be file-boundary records. Confirm the intended inclusion rule before filtering on date. |
| Passenger count | 1,088,058 are missing; 14,787 are zero; 7 are above 6 (two 7s, four 8s, one 9). No negative counts. | Zero may mean unknown/unrecorded rather than literally no passengers. Counts above 6 are rare and warrant checking, but can reflect larger vehicles or recording errors. |

## Preprocessing implemented

`data_preprocessing.py` converts pickup and drop-off values to datetimes, derives trip duration in minutes, and keeps `trip_distance`, `trip_duration`, `fare_amount`, and `passenger_count`. It removes rows missing one of these features and rows where any of those values is not positive. It then filters each feature to its 1st–99th percentile range, recalculating each pair of bounds on the rows retained by earlier feature filters. These rules are a first-pass clustering filter; the unusual records above should still be reviewed before treating every removed trip as an error.

After filtering, `main.py` applies Scikit-learn's `StandardScaler` to the four features with `fit_transform` and prints the first five standardized rows. The scaler is fitted on the cleaned dataset.

`clustering.py` evaluates K values from 2 through 10 with the Elbow Method and saves `outputs/elbow_method.png`. It also evaluates each K with a silhouette score on a reproducible sample of up to 5,000 rows. `main.py` selects the K with the highest sampled silhouette score, fits a final K-Means model, and saves the cleaned feature rows and assigned cluster labels to `outputs/clustered_trips.csv`.

On the current dataset, the highest sampled silhouette score was 0.6288 at K=2 (K=3: 0.5736; K=4: 0.5566), while the elbow curve bends more gradually around K=4. The final model therefore uses K=2 based on the stronger silhouette result. It assigned 2,026,002 records to cluster 0 and 342,855 to cluster 1, so the groups are substantially imbalanced and should be inspected before assigning business meaning.

The final run also computes mean distance, duration, fare, and passenger count by cluster and writes `outputs/cluster_summary.csv`. For K=2, cluster 0 averages 1.79 miles, 12.21 minutes, and $13.13; cluster 1 averages 10.74 miles, 37.31 minutes, and $46.92. Both average about 1.2 passengers. This suggests the main split is between shorter, lower-fare and longer, higher-fare trips. `outputs/cluster_visualization.png` shows trip distance versus fare for a deterministic 50,000-row sample, keeping the plot responsive while retaining the full data for model fitting and summaries. The chart shows a clear broad separation with some overlap; it is only a two-feature view of a model trained on four features.
