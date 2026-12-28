"""Application entry point for taxi trip preprocessing."""

from pathlib import Path

from sklearn.preprocessing import StandardScaler

from clustering import (
    create_cluster_summary,
    evaluate_silhouette,
    find_optimal_clusters,
    train_final_model,
    visualize_clusters,
)
from data_preprocessing import load_data, preprocess_data


# ============================== Configuration ==============================
DATA_PATH = Path(__file__).resolve().parent / "data" / "yellow_tripdata_2026-01.parquet"


def main() -> None:
    # ======================== 1. Load and inspect data =======================
    data = load_data(DATA_PATH)

    print("First five raw records:")
    print(data.head())
    print("\nRaw dataset dimensions:", data.shape)
    print("\nAvailable columns:")
    print(data.columns)
    print("\nRaw dataset information:")
    data.info()
    print("\nMissing values by column:")
    print(data.isnull().sum())

    # ======================== 2. Clean trip records =========================
    data = preprocess_data(data)
    print("\nCleaned dataset:", data.shape)

    # ======================= 3. Standardize features ========================
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    print("\nFirst five standardized records:")
    print(scaled_data[:5])

    # ================ 4. Evaluate candidate cluster counts ==================
    inertia_by_k = find_optimal_clusters(scaled_data, show_plot=False)
    print("\nElbow method inertia values:")
    for k, inertia in inertia_by_k.items():
        print(f"K={k}: {inertia:.2f}")

    silhouette_scores = evaluate_silhouette(scaled_data, sample_size=5000)
    selected_k = max(silhouette_scores, key=silhouette_scores.get)
    print(f"\nSelected K from silhouette evaluation: {selected_k}")

    # =================== 5. Fit and save the final model ====================
    kmeans, clustered_data = train_final_model(data, scaled_data, selected_k)
    print("\nClustered records:")
    print(clustered_data.head())
    print("\nFinal model inertia:", f"{kmeans.inertia_:.2f}")
    print("Clustered trips saved to outputs/clustered_trips.csv")

    # =================== 6. Summarize and visualize =========================
    cluster_summary = create_cluster_summary(clustered_data)
    print("\nCluster summary (mean feature values):")
    print(cluster_summary)
    print("Cluster summary saved to outputs/cluster_summary.csv")

    plot_path = visualize_clusters(clustered_data, sample_size=50000, show_plot=False)
    print(f"Cluster visualization saved to {plot_path.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
