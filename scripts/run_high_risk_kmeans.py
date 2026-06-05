from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


DEFAULT_RESULT_DIR = Path("results/asos_step5_top40")
FEATURE_COLUMNS = ["customer_shap", "product_shap"]
LABELS = {
    "customer": "\uace0\uac1d \uc8fc\ub3c4\ud615",
    "product": "\uc0c1\ud488 \uc8fc\ub3c4\ud615",
    "mixed": "\ubcf5\ud569 \uc704\ud5d8\ud615",
    "general": "\uace0\uc704\ud5d8\uad70 \ub0b4 \uc77c\ubc18\ud615",
}


def load_cluster_inputs(result_dir: Path) -> pd.DataFrame:
    """Load customer/product SHAP and row-level predictions, then merge by row_id."""
    shap_df = pd.read_csv(result_dir / "high_risk_customer_product_shap.csv")
    prediction_df = pd.read_csv(result_dir / "xgboost_test_predictions.csv")

    required_shap_cols = {
        "row_id",
        "customer_shap",
        "product_shap",
        "dominant_side",
    }
    required_prediction_cols = {
        "row_id",
        "isReturned",
        "xgboost_return_probability",
        "risk_group",
    }
    missing_shap = sorted(required_shap_cols - set(shap_df.columns))
    missing_prediction = sorted(required_prediction_cols - set(prediction_df.columns))
    if missing_shap:
        raise ValueError(f"Missing SHAP columns: {missing_shap}")
    if missing_prediction:
        raise ValueError(f"Missing prediction columns: {missing_prediction}")

    high_risk_predictions = prediction_df[
        prediction_df["risk_group"] == "high_risk"
    ][["row_id", "isReturned", "xgboost_return_probability"]]
    high_risk_predictions = high_risk_predictions.rename(
        columns={"xgboost_return_probability": "final_return_probability"}
    )

    merged = shap_df.merge(
        high_risk_predictions,
        on="row_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(shap_df):
        raise ValueError(
            f"Merged rows ({len(merged)}) do not match SHAP rows ({len(shap_df)})."
        )
    return merged


def clustering_features(df: pd.DataFrame) -> np.ndarray:
    """Return raw customer/product SHAP values for K-means.

    customer_shap and product_shap are both sums of positive SHAP values, so they
    share the same interpretation unit. We intentionally do not scale them
    because the absolute size difference itself represents different amounts of
    return-risk contribution from customer-side and product-side factors.
    """
    return df[FEATURE_COLUMNS].to_numpy()


def calculate_silhouette_scores(
    features: np.ndarray,
    random_state: int,
    k_values: list[int],
) -> pd.DataFrame:
    """Calculate silhouette scores for k=3,4,5 using raw SHAP features."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(features)
        rows.append(
            {
                "k": k,
                "silhouette_score": silhouette_score(features, labels),
            }
        )
    return pd.DataFrame(rows)


def assign_cluster_labels(cluster_summary: pd.DataFrame) -> dict[int, str]:
    """Assign interpretable labels after inspecting cluster mean SHAP values."""
    summary = cluster_summary.copy()
    summary["total_shap"] = summary["avg_customer_shap"] + summary["avg_product_shap"]
    summary["customer_product_gap"] = (
        summary["avg_customer_shap"] - summary["avg_product_shap"]
    )

    labels: dict[int, str] = {}

    # Lowest total positive SHAP is the relatively mild group inside high risk.
    general_cluster = int(
        summary.sort_values("total_shap", ascending=True).iloc[0]["cluster"]
    )
    labels[general_cluster] = LABELS["general"]

    # Strongest customer-over-product gap is customer-driven.
    remaining = summary[~summary["cluster"].isin(labels.keys())]
    if not remaining.empty:
        customer_cluster = int(
            remaining.sort_values("customer_product_gap", ascending=False).iloc[0][
                "cluster"
            ]
        )
        labels[customer_cluster] = LABELS["customer"]

    # Strongest product-over-customer gap is product-driven.
    remaining = summary[~summary["cluster"].isin(labels.keys())]
    if not remaining.empty:
        product_cluster = int(
            remaining.sort_values("customer_product_gap", ascending=True).iloc[0][
                "cluster"
            ]
        )
        labels[product_cluster] = LABELS["product"]

    # The remaining cluster is interpreted as mixed/complex.
    remaining = summary[~summary["cluster"].isin(labels.keys())]
    if not remaining.empty:
        mixed_cluster = int(
            remaining.sort_values("total_shap", ascending=False).iloc[0]["cluster"]
        )
        labels[mixed_cluster] = LABELS["mixed"]

    return labels


def summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Create cluster-level summary statistics."""
    total_rows = len(df)
    summary = (
        df.groupby("cluster")
        .agg(
            row_count=("row_id", "size"),
            avg_customer_shap=("customer_shap", "mean"),
            avg_product_shap=("product_shap", "mean"),
            avg_final_return_probability=("final_return_probability", "mean"),
            actual_return_rate=("isReturned", "mean"),
            customer_dominant_ratio=(
                "dominant_side",
                lambda values: (values == "customer").mean(),
            ),
            product_dominant_ratio=(
                "dominant_side",
                lambda values: (values == "product").mean(),
            ),
        )
        .reset_index()
    )
    summary["ratio"] = summary["row_count"] / total_rows

    label_map = assign_cluster_labels(summary)
    summary["cluster_label"] = summary["cluster"].map(label_map)

    ordered_cols = [
        "cluster",
        "cluster_label",
        "row_count",
        "ratio",
        "avg_customer_shap",
        "avg_product_shap",
        "avg_final_return_probability",
        "actual_return_rate",
        "customer_dominant_ratio",
        "product_dominant_ratio",
    ]
    return summary[ordered_cols].sort_values("cluster").reset_index(drop=True)


def plot_clusters(
    df: pd.DataFrame,
    model: KMeans,
    output_path: Path,
) -> None:
    """Plot customer/product SHAP points colored by cluster with centroids."""
    centroids = model.cluster_centers_

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(
        df["customer_shap"],
        df["product_shap"],
        c=df["cluster"],
        cmap="tab10",
        s=8,
        alpha=0.45,
        linewidths=0,
    )
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="black",
        marker="X",
        s=180,
        label="Centroid",
    )
    plt.title("K-means Clusters for High-risk Orders")
    plt.xlabel("Customer SHAP")
    plt.ylabel("Product SHAP")
    plt.colorbar(scatter, label="Cluster")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def interpretation_lines(summary: pd.DataFrame) -> list[str]:
    """Generate short interpretation sentences for each cluster."""
    lines = []
    for row in summary.itertuples(index=False):
        lines.append(
            f"Cluster {row.cluster}: {row.cluster_label} | "
            f"avg_customer_shap={row.avg_customer_shap:.4f}, "
            f"avg_product_shap={row.avg_product_shap:.4f}, "
            f"avg_probability={row.avg_final_return_probability:.4f}, "
            f"actual_return_rate={row.actual_return_rate:.4f}"
        )
    return lines


def run_kmeans(result_dir: Path, k: int, random_state: int) -> None:
    merged = load_cluster_inputs(result_dir)
    features = clustering_features(merged)

    silhouette_scores = calculate_silhouette_scores(
        features,
        random_state=random_state,
        k_values=[3, 4, 5],
    )
    silhouette_scores.to_csv(
        result_dir / "kmeans_silhouette_scores.csv",
        index=False,
    )

    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    merged["cluster"] = model.fit_predict(features)

    summary = summarize_clusters(merged)
    label_map = dict(zip(summary["cluster"], summary["cluster_label"]))
    merged["cluster_label"] = merged["cluster"].map(label_map)

    clustered_rows = merged[
        [
            "row_id",
            "customer_shap",
            "product_shap",
            "final_return_probability",
            "isReturned",
            "dominant_side",
            "cluster",
            "cluster_label",
        ]
    ]
    clustered_rows.to_csv(
        result_dir / "high_risk_clustered_rows.csv",
        index=False,
    )
    summary.to_csv(result_dir / "high_risk_cluster_summary.csv", index=False)
    plot_clusters(
        merged,
        model,
        result_dir / "high_risk_kmeans_clusters.png",
    )

    print(f"input_rows: {len(merged)}")
    print(f"kmeans_k: {k}")
    print("\nSilhouette scores:")
    print(silhouette_scores.to_string(index=False))
    print("\nCluster summary:")
    print(summary.to_string(index=False))
    print("\nCluster interpretation:")
    for line in interpretation_lines(summary):
        print(f"- {line}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run K-means clustering on high-risk customer/product SHAP features."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_kmeans(args.result_dir, args.k, args.random_state)


if __name__ == "__main__":
    main()
