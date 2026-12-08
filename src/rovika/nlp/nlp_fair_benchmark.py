"""Fair same-test-set benchmark: TF-IDF vs DistilBERT."""

import json
import logging
from pathlib import Path

import joblib
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from rovika.nlp.distilbert_dataset import (
    LABEL_COLUMNS,
    TEST_FILE,
    create_dataloaders,
    load_jsonl,
    prepare_datasets,
)
from rovika.nlp.distilbert_evaluation import (
    get_device,
    load_trained_model,
    evaluate_model,
)
from rovika.nlp.ticket_classifier import ARTIFACT_DIR

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "reports" / "nlp" / "fair_benchmark"
REPORT_PATH = REPORT_DIR / "tfidf_vs_distilbert_test.json"

BATCH_SIZE = 8


def calculate_metrics(y_true, y_pred, labels):
    """Calculate identical metrics for both models."""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    # Load the exact same held-out test records.
    test_records = load_jsonl(TEST_FILE)

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        _tokenizer,
        label_mappings,
    ) = prepare_datasets()

    if len(test_records) != len(test_dataset):
        raise ValueError("TF-IDF and DistilBERT test sample counts differ.")

    tfidf_ids = [str(record["ticket_id"]) for record in test_records]
    distilbert_ids = [
        str(record["ticket_id"]) for record in test_dataset.records
    ]

    if tfidf_ids != distilbert_ids:
        raise ValueError("Test ticket IDs or ordering do not match.")

    logger.info("Verified identical test records: %s", len(test_records))

    test_texts = [record["ticket_text"] for record in test_records]

    # Evaluate the four saved TF-IDF models.
    tfidf_results = {}

    for column in LABEL_COLUMNS:
        model_path = ARTIFACT_DIR / f"tfidf_{column}_model.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"TF-IDF model not found: {model_path}"
            )

        model = joblib.load(model_path)
        predictions = model.predict(test_texts)

        actual = [str(record[column]).strip() for record in test_records]
        class_labels = sorted(
            str(label) for label in label_mappings[column]
        )

        tfidf_results[column] = calculate_metrics(
            actual,
            predictions,
            class_labels,
        )

    # Evaluate DistilBERT on the same test records.
    _, _, test_loader = create_dataloaders(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        batch_size=BATCH_SIZE,
    )

    device = get_device()

    distilbert_model, checkpoint = load_trained_model(
        label_mappings=label_mappings,
        device=device,
    )

    distilbert_report = evaluate_model(
        model=distilbert_model,
        test_loader=test_loader,
        label_mappings=label_mappings,
        device=device,
    )

    distilbert_results = {}

    for column in LABEL_COLUMNS:
        metrics = distilbert_report["tasks"][column]

        distilbert_results[column] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        }

    # Save a transparent comparison report.
    report = {
        "comparison": "TF-IDF vs DistilBERT",
        "dataset": TEST_FILE.name,
        "test_sample_count": len(test_records),
        "same_test_records_verified": True,
        "label_columns": LABEL_COLUMNS,
        "distilbert_checkpoint_epoch": checkpoint.get("epoch"),
        "tasks": {},
    }

    for column in LABEL_COLUMNS:
        tfidf = tfidf_results[column]
        distilbert = distilbert_results[column]

        report["tasks"][column] = {
            "tfidf": tfidf,
            "distilbert": distilbert,
            "macro_f1_difference_distilbert_minus_tfidf": (
                distilbert["macro_f1"] - tfidf["macro_f1"]
            ),
            "higher_macro_f1": (
                "DistilBERT"
                if distilbert["macro_f1"] > tfidf["macro_f1"]
                else "TF-IDF"
                if tfidf["macro_f1"] > distilbert["macro_f1"]
                else "Tie"
            ),
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== FAIR NLP BENCHMARK ==========")
    print(f"Test dataset: {TEST_FILE.name}")
    print(f"Same test records verified: {len(test_records)}")

    for column, results in report["tasks"].items():
        print(f"\n{column.upper()}")
        print("Metric          TF-IDF       DistilBERT")

        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            print(
                f"{metric:<15}"
                f"{results['tfidf'][metric]:<13.4f}"
                f"{results['distilbert'][metric]:.4f}"
            )

        print(f"Higher Macro F1: {results['higher_macro_f1']}")

    print(f"\nReport saved: {REPORT_PATH}")
    print("Fair benchmark completed successfully.")


if __name__ == "__main__":
    main()
