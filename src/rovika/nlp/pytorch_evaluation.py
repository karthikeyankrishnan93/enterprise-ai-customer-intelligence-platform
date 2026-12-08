import json
import logging
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from rovika.nlp.pytorch_dataset import (
    LABEL_COLUMNS,
    prepare_datasets,
)
from rovika.nlp.pytorch_model import (
    build_model,
    create_dataloaders,
)
from rovika.nlp.pytorch_training import load_best_checkpoint

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts/nlp/pytorch/best_ticket_bilstm.pt"
)

REPORT_DIR = PROJECT_ROOT / "reports/nlp/pytorch"

BATCH_SIZE = 32
RANDOM_STATE = 42

def evaluate_model(
    model: torch.nn.Module,
    test_loader,
    label_mappings: dict[str, dict[str, int]],
    device: str = "cpu",
) -> dict:
    """Evaluate the trained model using the untouched test dataset."""

    selected_device = torch.device(device)
    model = model.to(selected_device)
    model.eval()

    predictions = {
        column: []
        for column in LABEL_COLUMNS
    }

    targets = {
        column: []
        for column in LABEL_COLUMNS
    }

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(selected_device)

            outputs = model(input_ids)

            for column in LABEL_COLUMNS:
                predicted_labels = outputs[column].argmax(dim=1)

                predictions[column].extend(
                    predicted_labels.cpu().tolist()
                )

                targets[column].extend(
                    batch["labels"][column].tolist()
                )

    results = {}

    for column in LABEL_COLUMNS:
        class_mapping = label_mappings[column]

        class_names = [
            label
            for label, index in sorted(
                class_mapping.items(),
                key=lambda item: item[1],
            )
        ]

        number_of_classes = len(class_names)
        class_indices = list(range(number_of_classes))

        accuracy = accuracy_score(
            targets[column],
            predictions[column],
        )

        macro_f1 = f1_score(
            targets[column],
            predictions[column],
            labels=class_indices,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            targets[column],
            predictions[column],
            labels=class_indices,
            average="weighted",
            zero_division=0,
        )

        report = classification_report(
            targets[column],
            predictions[column],
            labels=class_indices,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        matrix = confusion_matrix(
            targets[column],
            predictions[column],
            labels=class_indices,
        )

        results[column] = {
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "class_names": class_names,
            "sample_count": len(targets[column]),
        }

    return results

def save_evaluation_report(results: dict) -> Path:
    """Save evaluation metrics as JSON."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = (
        REPORT_DIR / "pytorch_test_evaluation.json"
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "Evaluation report saved at %s",
        report_path,
    )

    return report_path

def main() -> None:
    """Load the best checkpoint and evaluate on test data."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {CHECKPOINT_PATH}"
        )

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        vocabulary,
        label_mappings,
        embedding_matrix,
    ) = prepare_datasets()

    _, _, test_loader = create_dataloaders(
        train_dataset,
        validation_dataset,
        test_dataset,
        batch_size=BATCH_SIZE,
    )

    model = build_model(
        embedding_matrix=embedding_matrix,
        label_mappings=label_mappings,
    )

    checkpoint = load_best_checkpoint(
        model=model,
        checkpoint_path=CHECKPOINT_PATH,
        device="cpu",
    )

    results = evaluate_model(
        model=model,
        test_loader=test_loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    report_path = save_evaluation_report(results)

    print("\n========== PYTORCH TEST EVALUATION ==========")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    for column, metrics in results.items():
        print(f"\n--- {column.upper()} ---")
        print(f"Accuracy:    {metrics['accuracy']:.4f}")
        print(f"Macro F1:    {metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
        print(f"Samples:     {metrics['sample_count']}")

        print("Confusion Matrix:")
        print(
            np.array(metrics["confusion_matrix"])
        )

    print(f"\nEvaluation report: {report_path}")

if __name__ == "__main__":
    main()