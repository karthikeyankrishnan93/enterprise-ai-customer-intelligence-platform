import json
import joblib
import numpy as np
import pandas as pd
import pytest
from rovika.ml.revenue import train_revenue_models

@pytest.fixture
def revenue_data():
    """Create sample customer features and revenue targets."""

    rng = np.random.default_rng(42)
    rows = 60

    features = pd.DataFrame(
        {
            "employee_count": rng.integers(5, 200, rows),
            "monthly_fee": rng.uniform(200, 2000, rows),
            "usage_hours_30d": rng.uniform(10, 200, rows),
            "industry": rng.choice(
                ["Technology", "Healthcare", "Retail"],
                rows,
            ),
            "region": rng.choice(
                ["South", "North", "West"],
                rows,
            ),
        }
    )

    target = pd.Series(
        (
            5000
            + features["monthly_fee"] * 8
            + features["employee_count"] * 25
            + rng.normal(0, 500, rows)
        ),
        name="total_revenue",
    )

    return features, target

def test_train_revenue_models_saves_artifacts(
    revenue_data,
    tmp_path,
):
    """Verify training, model saving and report generation."""

    features, target = revenue_data

    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"

    result = train_revenue_models(
        features=features,
        target=target,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
        test_size=0.20,
        random_state=42,
        cv_splits=3,
    )

    model_file = artifact_dir / "revenue_model.joblib"
    metrics_file = report_dir / "revenue_model_metrics.json"

    assert model_file.is_file()
    assert metrics_file.is_file()

    assert result["best_model"] in [
        "Linear Regression",
        "Ridge",
        "Lasso",
    ]

    assert len(result["model_comparison"]) == 3

    saved_model = joblib.load(model_file)
    predictions = saved_model.predict(features.iloc[:5])

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()

    with metrics_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_report = json.load(file)

    assert saved_report["best_model"] == result["best_model"]
    assert saved_report["target"] == "total_revenue"

def test_revenue_model_rejects_empty_features(tmp_path):
    """Reject an empty feature dataset."""

    features = pd.DataFrame()
    target = pd.Series(dtype=float)

    with pytest.raises(ValueError, match="empty"):
        train_revenue_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
        )

def test_revenue_model_rejects_mismatched_lengths(
    revenue_data,
    tmp_path,
):
    """Reject features and targets with different row counts."""

    features, target = revenue_data

    with pytest.raises(
        ValueError,
        match="different row counts",
    ):
        train_revenue_models(
            features,
            target.iloc[:-1],
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
        )

def test_revenue_model_rejects_missing_target(
    revenue_data,
    tmp_path,
):
    """Reject missing target values."""

    features, target = revenue_data
    target.iloc[0] = np.nan

    with pytest.raises(
        ValueError,
        match="missing values",
    ):
        train_revenue_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
        )

def test_revenue_model_rejects_duplicate_columns(
    revenue_data,
    tmp_path,
):
    """Reject duplicate feature column names."""

    features, target = revenue_data

    features["monthly_fee_copy"] = features["monthly_fee"]
    features.columns = [
        "monthly_fee" if column == "monthly_fee_copy" else column
        for column in features.columns
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate feature column",
    ):
        train_revenue_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
        )