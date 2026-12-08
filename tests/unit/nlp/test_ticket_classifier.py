"""Test TF-IDF ticket classification."""

import json
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from rovika.nlp.ticket_classifier import TicketClassifier

@pytest.fixture
def classifier(tmp_path):
    """Create a classifier with temporary output directories."""
    return TicketClassifier(
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
        report_dir=tmp_path / "reports",
    )

@pytest.fixture
def sample_data():
    """Create sample ticket records for classification."""
    records = []

    examples = [
        (
            "The application crashes when opening the dashboard",
            "Technical",
            "High",
            "Negative",
            "Incident",
        ),
        (
            "Please explain the invoice payment details",
            "Billing",
            "Medium",
            "Neutral",
            "Question",
        ),
        (
            "Thank you for resolving my account access issue",
            "Account",
            "Low",
            "Positive",
            "Request",
        ),
        (
            "We need a new dashboard export feature",
            "Feature Request",
            "Medium",
            "Neutral",
            "Request",
        ),
        (
            "I want to share general feedback about the service",
            "General",
            "Low",
            "Positive",
            "Complaint",
        ),
    ]

    for index in range(40):
        example = examples[index % len(examples)]

        records.append(
            {
                "ticket_id": f"TKT{index:04d}",
                "ticket_text": f"{example[0]}. Reference number {index}.",
                "category": example[1],
                "priority": example[2],
                "sentiment": example[3],
                "intent": example[4],
            }
        )

    return pd.DataFrame(records)

def save_jsonl(data, file_path):
    """Save test records in JSON Lines format."""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:
        for record in data.to_dict(orient="records"):
            file.write(json.dumps(record) + "\n")

def test_load_split(classifier, sample_data):
    """Check that a JSONL split loads correctly."""
    save_jsonl(
        sample_data,
        classifier.data_dir / "support_tickets_train.jsonl",
    )

    loaded = classifier.load_split("train")

    assert len(loaded) == len(sample_data)
    assert "ticket_text" in loaded.columns
    assert "category" in loaded.columns

def test_load_split_missing_file(classifier):
    """Check missing split handling."""
    with pytest.raises(FileNotFoundError):
        classifier.load_split("train")

def test_load_split_empty_file(classifier):
    """Check empty split handling."""
    classifier.data_dir.mkdir(parents=True, exist_ok=True)

    file_path = classifier.data_dir / "support_tickets_train.jsonl"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        classifier.load_split("train")

def test_load_split_invalid_json(classifier):
    """Check invalid JSON handling."""
    classifier.data_dir.mkdir(parents=True, exist_ok=True)

    file_path = classifier.data_dir / "support_tickets_train.jsonl"
    file_path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        classifier.load_split("train")

def test_load_split_missing_columns(classifier):
    """Check missing classification columns."""
    classifier.data_dir.mkdir(parents=True, exist_ok=True)

    file_path = classifier.data_dir / "support_tickets_train.jsonl"
    file_path.write_text(
        json.dumps({"ticket_text": "Sample ticket"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing columns"):
        classifier.load_split("train")

def test_build_pipeline(classifier):
    """Check TF-IDF and Logistic Regression pipeline."""
    pipeline = classifier.build_pipeline()

    assert isinstance(
        pipeline.named_steps["tfidf"],
        TfidfVectorizer,
    )
    assert isinstance(
        pipeline.named_steps["classifier"],
        LogisticRegression,
    )

def test_train_model(classifier, sample_data):
    """Check model training and validation metrics."""
    train_data = sample_data.iloc[:30].copy()
    validation_data = sample_data.iloc[30:].copy()

    metrics = classifier.train_model(
        train_data,
        validation_data,
        "category",
    )

    assert "category" in classifier.models
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["weighted_f1"] <= 1
    assert "confusion_matrix" in metrics
    assert "classification_report" in metrics

def test_train_model_single_class(classifier, sample_data):
    """Check that training rejects a single-class target."""
    train_data = sample_data.iloc[:10].copy()
    validation_data = sample_data.iloc[10:15].copy()

    train_data["category"] = "Billing"

    with pytest.raises(ValueError, match="fewer than two classes"):
        classifier.train_model(
            train_data,
            validation_data,
            "category",
        )

def test_save_models(classifier, sample_data):
    """Check that trained model artifacts are saved."""
    train_data = sample_data.iloc[:30].copy()
    validation_data = sample_data.iloc[30:].copy()

    classifier.train_model(
        train_data,
        validation_data,
        "category",
    )

    classifier.save_models()

    model_path = (
        classifier.artifact_dir / "tfidf_category_model.joblib"
    )

    assert model_path.exists()
    assert model_path.stat().st_size > 0

def test_save_metrics(classifier, sample_data):
    """Check that validation metrics are saved as JSON."""
    train_data = sample_data.iloc[:30].copy()
    validation_data = sample_data.iloc[30:].copy()

    classifier.train_model(
        train_data,
        validation_data,
        "category",
    )

    classifier.save_metrics()

    report_path = (
        classifier.report_dir / "tfidf_classification_metrics.json"
    )

    assert report_path.exists()

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert "category" in report
    assert "accuracy" in report["category"]