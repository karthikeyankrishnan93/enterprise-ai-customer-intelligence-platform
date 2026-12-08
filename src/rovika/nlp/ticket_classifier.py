"""Train and evaluate TF-IDF ticket classification models."""

import json
import logging
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "nlp" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "nlp"
REPORT_DIR = PROJECT_ROOT / "reports" / "nlp"

LABEL_COLUMNS = ["category", "priority", "sentiment", "intent"]

RANDOM_STATE = 42

logger = logging.getLogger(__name__)

class TicketClassifier:
    """Train separate TF-IDF models for ticket classification targets."""

    def __init__(
        self,
        data_dir=DATA_DIR,
        artifact_dir=ARTIFACT_DIR,
        report_dir=REPORT_DIR,
    ):
        self.data_dir = Path(data_dir)
        self.artifact_dir = Path(artifact_dir)
        self.report_dir = Path(report_dir)

        self.models = {}
        self.metrics = {}

    def load_split(self, split_name):
        """Load one JSONL dataset split."""
        file_path = (
            self.data_dir / f"support_tickets_{split_name}.jsonl"
        )

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset split not found: {file_path}"
            )

        records = []

        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {file_path}, "
                        f"line {line_number}."
                    ) from exc

        if not records:
            raise ValueError(
                f"Dataset split is empty: {file_path}"
            )

        data = pd.DataFrame(records)

        required_columns = {"ticket_text", *LABEL_COLUMNS}
        missing_columns = required_columns - set(data.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns in {split_name} split: "
                f"{sorted(missing_columns)}"
            )

        if data["ticket_text"].isna().any():
            raise ValueError(
                f"Missing ticket text in {split_name} split."
            )

        logger.info(
            "Loaded %s records from %s split.",
            len(data),
            split_name,
        )

        return data

    @staticmethod
    def build_pipeline():
        """Create the TF-IDF and Logistic Regression pipeline."""
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=30000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def train_model(self, train_data, validation_data, label_column):
        """Train one target model and evaluate on validation data."""
        logger.info("Training classifier for %s.", label_column)

        x_train = train_data["ticket_text"].astype(str)
        y_train = train_data[label_column]

        x_validation = validation_data["ticket_text"].astype(str)
        y_validation = validation_data[label_column]

        if y_train.nunique() < 2:
            raise ValueError(
                f"Training data has fewer than two classes "
                f"for {label_column}."
            )

        model = self.build_pipeline()
        model.fit(x_train, y_train)

        predictions = model.predict(x_validation)

        metrics = {
            "accuracy": round(
                accuracy_score(y_validation, predictions), 4
            ),
            "macro_f1": round(
                f1_score(
                    y_validation,
                    predictions,
                    average="macro",
                    zero_division=0,
                ),
                4,
            ),
            "weighted_f1": round(
                f1_score(
                    y_validation,
                    predictions,
                    average="weighted",
                    zero_division=0,
                ),
                4,
            ),
            "classification_report": classification_report(
                y_validation,
                predictions,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                y_validation,
                predictions,
                labels=sorted(y_train.unique()),
            ).tolist(),
            "confusion_matrix_labels": sorted(y_train.unique()),
            "training_records": len(train_data),
            "validation_records": len(validation_data),
        }

        self.models[label_column] = model
        self.metrics[label_column] = metrics

        logger.info(
            "%s validation accuracy: %.4f, macro F1: %.4f",
            label_column,
            metrics["accuracy"],
            metrics["macro_f1"],
        )

        return metrics

    def save_models(self):
        """Save trained model pipelines."""
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        for label_column, model in self.models.items():
            model_path = (
                self.artifact_dir
                / f"tfidf_{label_column}_model.joblib"
            )

            joblib.dump(model, model_path)
            logger.info("Saved model: %s", model_path)

    def save_metrics(self):
        """Save validation metrics as a JSON report."""
        self.report_dir.mkdir(parents=True, exist_ok=True)

        report_path = (
            self.report_dir / "tfidf_classification_metrics.json"
        )

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(
                self.metrics,
                file,
                indent=4,
                ensure_ascii=False,
            )

        logger.info("Saved classification report: %s", report_path)

    def run(self):
        """Train all classification targets and save results."""
        train_data = self.load_split("train")
        validation_data = self.load_split("validation")

        for label_column in LABEL_COLUMNS:
            self.train_model(
                train_data,
                validation_data,
                label_column,
            )

        self.save_models()
        self.save_metrics()

        return self.metrics

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    classifier = TicketClassifier()
    metrics = classifier.run()

    logger.info("TF-IDF classification completed.")

    for label_column, result in metrics.items():
        logger.info(
            "%s | Accuracy: %.4f | Macro F1: %.4f",
            label_column,
            result["accuracy"],
            result["macro_f1"],
        )

if __name__ == "__main__":
    main()