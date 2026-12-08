import json
import numpy as np
import pandas as pd
import pytest
from rovika.ml.segmentation import train_customer_segmentation

@pytest.fixture
def customer_data():
    """Create representative customer data for segmentation tests."""
    rng = np.random.default_rng(42)
    rows = 60

    return pd.DataFrame({
        "customer_id": [f"CUST-{i:03d}" for i in range(rows)],
        "employee_count": rng.integers(10, 500, rows),
        "monthly_fee": rng.uniform(100, 2000, rows),
        "seats_purchased": rng.integers(5, 100, rows),
        "seats_active": rng.integers(1, 80, rows),
        "usage_hours_30d": rng.uniform(5, 200, rows),
        "industry": rng.choice(["IT", "Finance", "Retail"], rows),
        "region": rng.choice(["South", "North", "West"], rows),
        "country": rng.choice(["India", "USA", "UK"], rows),
        "plan_type": rng.choice(["Basic", "Standard", "Premium"], rows),
        "contract_type": rng.choice(["Monthly", "Annual"], rows),
    })

def test_segmentation_creates_model_and_outputs(
    customer_data, tmp_path
):
    """Verify model, assignments, metrics and charts are saved."""
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"

    result = train_customer_segmentation(
        customers=customer_data,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
        min_clusters=2,
        max_clusters=4,
        random_state=42,
    )

    assert (artifact_dir / "customer_segmentation_model.joblib").exists()
    assert (report_dir / "customer_segmentation_metrics.json").exists()
    assert (report_dir / "customer_segments.csv").exists()
    assert (report_dir / "kmeans_elbow_method.png").exists()
    assert (report_dir / "kmeans_silhouette_scores.png").exists()

    assert result["best_cluster_count"] in [2, 3, 4]
    assert -1 <= result["best_silhouette_score"] <= 1
    assert sum(result["cluster_distribution"].values()) == len(customer_data)

    assignments = pd.read_csv(report_dir / "customer_segments.csv")

    assert len(assignments) == len(customer_data)
    assert "cluster" in assignments.columns

def test_segmentation_metrics_report_is_valid_json(
    customer_data, tmp_path
):
    """Verify the metrics report contains valid JSON."""
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"

    train_customer_segmentation(
        customers=customer_data,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
        min_clusters=2,
        max_clusters=3,
        random_state=42,
    )

    report_path = report_dir / "customer_segmentation_metrics.json"

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert "best_cluster_count" in report
    assert "best_silhouette_score" in report
    assert "cluster_distribution" in report

def test_segmentation_rejects_empty_dataframe():
    """Verify empty input is rejected."""
    with pytest.raises(ValueError):
        train_customer_segmentation(
            customers=pd.DataFrame(),
            min_clusters=2,
            max_clusters=3,
        )

def test_segmentation_rejects_duplicate_customer_ids(
    customer_data
):
    """Verify duplicate customer IDs are rejected."""
    customer_data.loc[1, "customer_id"] = customer_data.loc[0, "customer_id"]

    with pytest.raises(ValueError):
        train_customer_segmentation(
            customers=customer_data,
            min_clusters=2,
            max_clusters=3,
        )

def test_segmentation_rejects_missing_required_column(
    customer_data
):
    """Verify missing feature columns are rejected."""
    customer_data = customer_data.drop(columns=["monthly_fee"])

    with pytest.raises(ValueError):
        train_customer_segmentation(
            customers=customer_data,
            min_clusters=2,
            max_clusters=3,
        )