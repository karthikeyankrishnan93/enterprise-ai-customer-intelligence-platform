"""Evaluate the trained multi-task DistilBERT ticket classifier."""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from rovika.nlp.distilbert_dataset import (
    LABEL_COLUMNS,
    MODEL_NAME,
    create_dataloaders,
    prepare_datasets,
)
from rovika.nlp.distilbert_model import build_distilbert_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "nlp"
    / "distilbert"
    / "best_distilbert_ticket_model.pt"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "nlp" / "distilbert"
REPORT_PATH = REPORT_DIR / "test_evaluation.json"

BATCH_SIZE = 8
MAX_LENGTH = 128

def get_device() -> torch.device:
    """Select CUDA when available; otherwise use CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_trained_model(
    label_mappings: dict[str, dict[str, int]],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the model and load the best saved checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"DistilBERT checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    checkpoint_mappings = checkpoint.get("label_mappings")

    if checkpoint_mappings != label_mappings:
        raise ValueError(
            "Checkpoint label mappings do not match the test dataset mappings"
        )

    model = build_distilbert_model(
        label_mappings=label_mappings,
        model_name=checkpoint.get("model_name", MODEL_NAME),
        dropout=0.3,
        freeze_encoder=False,
        freeze_encoder_layers=checkpoint.get("freeze_encoder_layers", 5),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info(
        "Loaded best checkpoint from epoch %s",
        checkpoint.get("epoch"),
    )

    return model, checkpoint

def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    label_mappings: dict[str, dict[str, int]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all four classification tasks on held-out test data."""

    actual = {column: [] for column in LABEL_COLUMNS}
    predicted = {column: [] for column in LABEL_COLUMNS}

    total_loss = 0.0
    batch_count = 0

    model.eval()

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            labels = {
                column: batch[f"{column}_label"].to(device)
                for column in LABEL_COLUMNS
            }

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.get("loss")

            if loss is not None:
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite loss detected during test evaluation"
                    )

                total_loss += loss.item()
                batch_count += 1

            for column in LABEL_COLUMNS:
                predictions = outputs["logits"][column].argmax(dim=1)

                actual[column].extend(
                    labels[column].detach().cpu().tolist()
                )

                predicted[column].extend(
                    predictions.detach().cpu().tolist()
                )

    if not actual[LABEL_COLUMNS[0]]:
        raise ValueError("Test DataLoader produced no predictions")

    results: dict[str, Any] = {
        "sample_count": len(actual[LABEL_COLUMNS[0]]),
        "tasks": {},
    }

    for column in LABEL_COLUMNS:
        id_to_label = {
            index: label
            for label, index in label_mappings[column].items()
        }

        class_ids = sorted(id_to_label)
        target_names = [
            id_to_label[index]
            for index in class_ids
        ]

        results["tasks"][column] = {
            "accuracy": float(
                accuracy_score(actual[column], predicted[column])
            ),
            "macro_f1": float(
                f1_score(
                    actual[column],
                    predicted[column],
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    actual[column],
                    predicted[column],
                    average="weighted",
                    zero_division=0,
                )
            ),
            "classification_report": classification_report(
                actual[column],
                predicted[column],
                labels=class_ids,
                target_names=target_names,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                actual[column],
                predicted[column],
                labels=class_ids,
            ).tolist(),
            "class_names": target_names,
        }

    results["test_loss"] = (
        float(total_loss / batch_count)
        if batch_count
        else None
    )

    return results

def save_report(report: dict[str, Any]) -> None:
    """Save evaluation metrics as JSON."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    logger.info("Test evaluation report saved: %s", REPORT_PATH)

def main() -> None:
    """Run DistilBERT evaluation on the held-out test dataset."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    device = get_device()
    logger.info("Evaluation device: %s", device)

    logger.info("Preparing datasets")

    (
        _train_dataset,
        _validation_dataset,
        test_dataset,
        _tokenizer,
        label_mappings,
    ) = prepare_datasets()

    _, _, test_loader = create_dataloaders(
        train_dataset=_train_dataset,
        validation_dataset=_validation_dataset,
        test_dataset=test_dataset,
        batch_size=BATCH_SIZE,
    )

    logger.info("Building and loading trained DistilBERT model")

    model, checkpoint = load_trained_model(
        label_mappings=label_mappings,
        device=device,
    )

    logger.info(
        "Evaluating %s test records",
        len(test_dataset),
    )

    report = evaluate_model(
        model=model,
        test_loader=test_loader,
        label_mappings=label_mappings,
        device=device,
    )

    report["model_name"] = checkpoint.get("model_name", MODEL_NAME)
    report["checkpoint_epoch"] = checkpoint.get("epoch")
    report["checkpoint_validation_loss"] = checkpoint.get(
        "validation_loss"
    )

    save_report(report)

    print("\n========== DISTILBERT TEST RESULTS ==========")
    print(f"Test samples: {report['sample_count']}")
    print(f"Test loss: {report['test_loss']}")

    for column, metrics in report["tasks"].items():
        print(f"\n{column.upper()}")
        print(f"Accuracy:   {metrics['accuracy']:.4f}")
        print(f"Macro F1:   {metrics['macro_f1']:.4f}")
        print(f"Weighted F1:{metrics['weighted_f1']:.4f}")
        print("Confusion Matrix:")
        for row in metrics["confusion_matrix"]:
            print(row)

    print("\nEvaluation completed successfully.")

if __name__ == "__main__":
    main()