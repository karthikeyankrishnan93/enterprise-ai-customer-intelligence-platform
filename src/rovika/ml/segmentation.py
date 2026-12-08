"""Customer segmentation using KMeans clustering."""

import json
import logging
from pathlib import Path
from typing import Any
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from rovika.ml.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "employee_count",
    "monthly_fee",
    "seats_purchased",
    "seats_active",
    "usage_hours_30d",
]

CATEGORICAL_FEATURES = [
    "industry",
    "region",
    "country",
    "plan_type",
    "contract_type",
]

SEGMENT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def _validate_customer_data(
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and prepare customer profile features."""

    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame.")

    if customers.empty:
        raise ValueError("Customer dataset is empty.")

    required_columns = [
        "customer_id",
        *SEGMENT_FEATURES,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in customers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required customer columns: {missing_columns}"
        )

    if customers["customer_id"].isna().any():
        raise ValueError("Customer IDs contain missing values.")

    if customers["customer_id"].duplicated().any():
        raise ValueError("Customer dataset contains duplicate IDs.")

    features = customers[SEGMENT_FEATURES].copy()

    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(
            features[column],
            errors="coerce",
        )

        if np.isinf(
            features[column].dropna().to_numpy(dtype=float)
        ).any():
            raise ValueError(
                f"Feature '{column}' contains infinite values."
            )

    for column in CATEGORICAL_FEATURES:
        features[column] = (
            features[column]
            .astype("object")
            .where(features[column].notna(), np.nan)
        )

    if features.isna().all().any():
        empty_columns = features.columns[
            features.isna().all()
        ].tolist()

        raise ValueError(
            f"Features contain entirely missing columns: {empty_columns}"
        )

    return features.reset_index(drop=True)

def _build_segmentation_pipeline(
    n_clusters: int,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build preprocessing and KMeans clustering pipeline."""

    preprocessor = build_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    clustering_model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=20,
        max_iter=500,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("kmeans", clustering_model),
        ]
    )

def _evaluate_cluster_counts(
    features: pd.DataFrame,
    min_clusters: int,
    max_clusters: int,
    random_state: int,
) -> dict[str, Any]:
    """Calculate inertia and silhouette scores for candidate clusters."""

    if min_clusters < 2:
        raise ValueError("min_clusters must be at least 2.")

    if max_clusters < min_clusters:
        raise ValueError(
            "max_clusters must be greater than or equal to min_clusters."
        )

    if max_clusters >= len(features):
        raise ValueError(
            "max_clusters must be smaller than the number of customers."
        )

    evaluation: dict[str, Any] = {
        "cluster_counts": [],
        "inertia": [],
        "silhouette_scores": [],
    }

    for cluster_count in range(
        min_clusters,
        max_clusters + 1,
    ):
        logger.info(
            "Evaluating KMeans with %d clusters",
            cluster_count,
        )

        pipeline = _build_segmentation_pipeline(
            n_clusters=cluster_count,
            random_state=random_state,
        )

        labels = pipeline.fit_predict(features)

        kmeans_model = pipeline.named_steps["kmeans"]

        score = silhouette_score(
            pipeline.named_steps["preprocessor"].transform(
                features
            ),
            labels,
            metric="euclidean",
        )

        evaluation["cluster_counts"].append(
            cluster_count
        )

        evaluation["inertia"].append(
            float(kmeans_model.inertia_)
        )

        evaluation["silhouette_scores"].append(
            float(score)
        )

        logger.info(
            "Clusters: %d | Inertia: %.2f | Silhouette: %.4f",
            cluster_count,
            kmeans_model.inertia_,
            score,
        )

    return evaluation

def _save_evaluation_charts(
    evaluation: dict[str, Any],
    report_dir: Path,
) -> tuple[Path, Path]:
    """Save elbow and silhouette evaluation charts."""

    cluster_counts = evaluation["cluster_counts"]

    elbow_file = report_dir / "kmeans_elbow_method.png"

    plt.figure(figsize=(9, 5))
    plt.plot(
        cluster_counts,
        evaluation["inertia"],
        marker="o",
    )
    plt.title("KMeans Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(cluster_counts)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(elbow_file, dpi=150)
    plt.close()

    silhouette_file = (
        report_dir / "kmeans_silhouette_scores.png"
    )

    plt.figure(figsize=(9, 5))
    plt.plot(
        cluster_counts,
        evaluation["silhouette_scores"],
        marker="o",
    )
    plt.title("KMeans Silhouette Score")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(cluster_counts)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(silhouette_file, dpi=150)
    plt.close()

    return elbow_file, silhouette_file

def train_customer_segmentation(
    customers: pd.DataFrame,
    artifact_dir: str | Path = "artifacts/ml",
    report_dir: str | Path = "reports/ml",
    min_clusters: int = 2,
    max_clusters: int = 8,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Evaluate KMeans cluster counts and save the best model.

    The best cluster count is selected using the highest
    silhouette score within the configured candidate range.
    """

    features = _validate_customer_data(customers)

    if len(features) < 3:
        raise ValueError(
            "At least three customers are required for segmentation."
        )

    artifact_path = Path(artifact_dir)
    report_path = Path(report_dir)

    artifact_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    evaluation = _evaluate_cluster_counts(
        features=features,
        min_clusters=min_clusters,
        max_clusters=max_clusters,
        random_state=random_state,
    )

    best_index = int(
        np.argmax(evaluation["silhouette_scores"])
    )

    best_cluster_count = evaluation["cluster_counts"][
        best_index
    ]

    best_silhouette_score = evaluation["silhouette_scores"][
        best_index
    ]

    best_pipeline = _build_segmentation_pipeline(
        n_clusters=best_cluster_count,
        random_state=random_state,
    )

    best_pipeline.fit(features)

    cluster_labels = best_pipeline.predict(features)

    model_file = (
        artifact_path / "customer_segmentation_model.joblib"
    )

    assignments_file = (
        report_path / "customer_segments.csv"
    )

    metrics_file = (
        report_path / "customer_segmentation_metrics.json"
    )

    joblib.dump(
        best_pipeline,
        model_file,
    )

    assignments = customers[
        ["customer_id"]
    ].copy().reset_index(drop=True)

    assignments["cluster"] = cluster_labels

    assignments.to_csv(
        assignments_file,
        index=False,
    )

    elbow_file, silhouette_file = _save_evaluation_charts(
        evaluation,
        report_path,
    )

    cluster_distribution = (
        assignments["cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    report = {
        "experiment": "Customer Segmentation",
        "algorithm": "KMeans",
        "customer_count": int(len(features)),
        "feature_count": int(len(SEGMENT_FEATURES)),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "candidate_cluster_counts": evaluation["cluster_counts"],
        "inertia_scores": evaluation["inertia"],
        "silhouette_scores": evaluation["silhouette_scores"],
        "best_cluster_count": int(best_cluster_count),
        "best_silhouette_score": float(best_silhouette_score),
        "cluster_distribution": {
            str(cluster): int(count)
            for cluster, count in cluster_distribution.items()
        },
        "random_state": random_state,
        "saved_model": str(model_file),
        "assignments_file": str(assignments_file),
        "elbow_chart": str(elbow_file),
        "silhouette_chart": str(silhouette_file),
    }

    with metrics_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    logger.info(
        "Best cluster count: %d",
        best_cluster_count,
    )

    logger.info(
        "Best silhouette score: %.4f",
        best_silhouette_score,
    )

    logger.info(
        "Saved segmentation model: %s",
        model_file,
    )

    logger.info(
        "Saved segmentation report: %s",
        metrics_file,
    )

    return report

def run_segmentation_experiment(
    customers_path: str | Path = "data/processed/customers.csv",
    artifact_dir: str | Path = "artifacts/ml",
    report_dir: str | Path = "reports/ml",
) -> dict[str, Any]:
    """Load processed customer data and run segmentation."""

    customers_file = Path(customers_path)

    if not customers_file.is_file():
        raise FileNotFoundError(
            f"Customer dataset not found: {customers_file}"
        )

    customers = pd.read_csv(customers_file)

    return train_customer_segmentation(
        customers=customers,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
    )