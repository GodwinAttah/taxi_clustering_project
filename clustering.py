"""K-Means evaluation helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ============================= Elbow method ================================
def find_optimal_clusters(data, show_plot=True):
    """Fit K-Means for K=2 through 10 and save the elbow plot."""
    # Fit each candidate K and record within-cluster sum of squares (inertia).
    inertia_values = []
    cluster_range = range(2, 11)

    for k in cluster_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(data)
        inertia_values.append(model.inertia_)

    # Save the elbow chart; showing it is optional for noninteractive runs.
    output_path = Path(__file__).resolve().parent / "outputs" / "elbow_method.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(list(cluster_range), inertia_values, marker="o")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Optimal K")
    plt.tight_layout()
    plt.savefig(output_path)
    if show_plot:
        plt.show()
    plt.close()

    return dict(zip(cluster_range, inertia_values))


# ========================== Silhouette evaluation ==========================
def evaluate_silhouette(data, sample_size=5000):
    """Return silhouette scores for K=2 through 10."""
    # Score only a reproducible sample to keep silhouette calculation practical.
    n_samples = len(data)
    if n_samples < 3:
        raise ValueError("At least three observations are required for silhouette evaluation.")

    cluster_range = range(2, min(10, n_samples - 1) + 1)
    evaluation_sample_size = min(sample_size, n_samples)
    scores = {}

    for k in cluster_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(data)
        scores[k] = silhouette_score(
            data,
            labels,
            sample_size=evaluation_sample_size,
            random_state=42,
        )
        print(f"Clusters: {k}, Silhouette Score: {scores[k]:.4f}")

    return scores


# ============================== Final model ================================
def train_final_model(data, scaled_data, n_clusters):
    """Fit the selected K-Means model and attach labels to the input records."""
    # Keep the feature rows and scaled matrix aligned before assigning labels.
    if len(data) != len(scaled_data):
        raise ValueError("data and scaled_data must contain the same number of rows.")

    # Train the final model, then export the cleaned rows with cluster IDs.
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = model.fit_predict(scaled_data)

    clustered_data = data.copy()
    clustered_data["cluster"] = cluster_labels

    output_path = Path(__file__).resolve().parent / "outputs" / "clustered_trips.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clustered_data.to_csv(output_path, index=False)

    return model, clustered_data


# ============================== Cluster means ==============================
def create_cluster_summary(data):
    """Calculate mean trip characteristics for each cluster."""
    # Summarize the original feature values, not their standardized versions.
    summary = data.groupby("cluster").agg(
        {
            "trip_distance": "mean",
            "trip_duration": "mean",
            "fare_amount": "mean",
            "passenger_count": "mean",
        }
    )
    output_path = Path(__file__).resolve().parent / "outputs" / "cluster_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path)
    return summary


# ============================ Cluster scatter plot =========================
def visualize_clusters(data, sample_size=50000, show_plot=True):
    """Save a distance-versus-fare scatter plot, sampling large datasets."""
    # Validate the plotted columns and sample large datasets for responsiveness.
    required_columns = {"trip_distance", "fare_amount", "cluster"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Data is missing columns required for plotting: {missing}")
    if sample_size < 1:
        raise ValueError("sample_size must be greater than zero.")

    plot_data = data
    if len(data) > sample_size:
        plot_data = data.sample(n=sample_size, random_state=42)

    output_path = Path(__file__).resolve().parent / "outputs" / "cluster_visualization.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=plot_data,
        x="trip_distance",
        y="fare_amount",
        hue="cluster",
        palette="viridis",
        alpha=0.5,
        s=12,
        linewidth=0,
    )
    plt.title("NYC Taxi Trip Clusters")
    plt.xlabel("Trip Distance (Miles)")
    plt.ylabel("Fare Amount ($)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()
    return output_path
