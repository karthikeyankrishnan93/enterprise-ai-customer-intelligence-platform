import json
import joblib
import numpy as np
import pandas as pd
import pytest
from rovika.ml.churn import train_churn_models

@pytest.fixture
def churn_data():
    """Create sample customer features and binary churn targets."""

    rng = np.random.default_rng(42)
    rows = 100

    employee_count = rng.integers(5, 200, rows)
    monthly_fee = rng.uniform(200, 2000, rows)
    usage_hours = rng.uniform(10, 200, rows)

    churn_probability = (
        0.25
        + (employee_count < 40) * 0.20
        + (usage_hours < 50) * 0.25
    )

    churn_probability = np.clip(
        churn_probability,
        0.05,
        0.90,
    )

    target = pd.Series(
        rng.binomial(1, churn_probability),
        name="churned",
    )

    if target.nunique() != 2:
        target.iloc[0] = 0
        target.iloc[1] = 1

    features = pd.DataFrame(
        {
            "employee_count": employee_count,
            "monthly_fee": monthly_fee,
            "usage_hours_30d": usage_hours,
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

    return features, target

def test_train_churn_models_saves_artifacts(
    churn_data,
    tmp_path,
):
    """Verify training, model saving and report generation."""

    features, target = churn_data

    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"

    result = train_churn_models(
        features=features,
        target=target,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
        test_size=0.20,
        random_state=42,
        cv_splits=3,
    )

    model_file = artifact_dir / "churn_model.joblib"
    metrics_file = report_dir / "churn_model_metrics.json"

    assert model_file.is_file()
    assert metrics_file.is_file()

    assert result["best_model"] in [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]

    assert len(result["model_comparison"]) == 4

    saved_model = joblib.load(model_file)

    predictions = saved_model.predict(features.iloc[:5])
    probabilities = saved_model.predict_proba(
        features.iloc[:5]
    )[:, 1]

    assert len(predictions) == 5
    assert len(probabilities) == 5
    assert np.isfinite(probabilities).all()

    with metrics_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved_report = json.load(file)

    assert saved_report["best_model"] == result["best_model"]
    assert saved_report["target"] == "churned"

def test_churn_model_rejects_empty_features(tmp_path):
    """Reject an empty feature dataset."""

    features = pd.DataFrame()
    target = pd.Series(dtype=int)

    with pytest.raises(ValueError, match="empty"):
        train_churn_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
        )

def test_churn_model_rejects_mismatched_lengths(
    churn_data,
    tmp_path,
):
    """Reject features and targets with different row counts."""

    features, target = churn_data

    with pytest.raises(
        ValueError,
        match="different row counts",
    ):
        train_churn_models(
            features,
            target.iloc[:-1],
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
            cv_splits=3,
        )

def test_churn_model_rejects_missing_target(
    churn_data,
    tmp_path,
):
    """Reject missing target values."""

    features, target = churn_data
    target.iloc[0] = np.nan

    with pytest.raises(
        ValueError,
        match="missing values",
    ):
        train_churn_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
            cv_splits=3,
        )

def test_churn_model_rejects_non_binary_target(
    churn_data,
    tmp_path,
):
    """Reject target values other than zero and one."""

    features, target = churn_data
    target.iloc[0] = 2

    with pytest.raises(
        ValueError,
        match="binary values",
    ):
        train_churn_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
            cv_splits=3,
        )

def test_churn_model_rejects_single_class(
    churn_data,
    tmp_path,
):
    """Reject a target containing only one class."""

    features, target = churn_data
    target[:] = 0

    with pytest.raises(
        ValueError,
        match="both classes",
    ):
        train_churn_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
            cv_splits=3,
        )

def test_churn_model_rejects_duplicate_columns(
    churn_data,
    tmp_path,
):
    """Reject duplicate feature column names."""

    features, target = churn_data

    features["monthly_fee_copy"] = features["monthly_fee"]
    features.columns = [
        "monthly_fee" if column == "monthly_fee_copy" else column
        for column in features.columns
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate feature column",
    ):
        train_churn_models(
            features,
            target,
            artifact_dir=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
            cv_splits=3,
        )