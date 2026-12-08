"""Evaluation pipeline for DistilBERT token-level NER."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from rovika.nlp.distilbert_ner_dataset import (
    BATCH_SIZE,
    ENTITY_TYPES,
    ID_TO_LABEL,
    TEST_FILE,
    create_dataloaders,
    load_jsonl,
    prepare_datasets,
    validate_entities,
)
from rovika.nlp.distilbert_ner_model import (
    build_ner_model,
    forward_ner,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "nlp"
    / "distilbert_ner"
    / "best_distilbert_ner_model.pt"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "nlp"
    / "distilbert_ner"
)

EVALUATION_PATH = REPORT_DIR / "test_evaluation.json"


def configure_logging() -> None:
    """Configure evaluation logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def calculate_metrics(
    gold_entities: set[tuple[str, int, int]],
    predicted_entities: set[tuple[str, int, int]],
) -> dict[str, Any]:
    """Calculate exact-match entity-level metrics."""

    true_positive = len(gold_entities & predicted_entities)
    false_positive = len(predicted_entities - gold_entities)
    false_negative = len(gold_entities - predicted_entities)

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "support": len(gold_entities),
        "predicted_count": len(predicted_entities),
    }


def extract_predicted_entities(
    predicted_labels: list[int],
    offsets: list[tuple[int, int]],
    attention_mask: list[int],
    id_to_label: dict[int, str],
) -> set[tuple[str, int, int]]:
    """Convert predicted BIO token labels into character-level spans."""

    entities: set[tuple[str, int, int]] = set()

    active_type: str | None = None
    active_start: int | None = None
    active_end: int | None = None

    def close_entity() -> None:
        nonlocal active_type, active_start, active_end

        if (
            active_type is not None
            and active_start is not None
            and active_end is not None
            and active_start < active_end
        ):
            entities.add(
                (active_type, active_start, active_end)
            )

        active_type = None
        active_start = None
        active_end = None

    for label_id, offset, mask in zip(
        predicted_labels,
        offsets,
        attention_mask,
    ):
        start, end = offset

        if not mask or start == end:
            close_entity()
            continue

        label = id_to_label.get(int(label_id))

        if label is None:
            raise ValueError(
                f"Unknown NER label ID: {label_id}"
            )

        if label == "O":
            close_entity()
            continue

        prefix, entity_type = label.split("-", maxsplit=1)

        if entity_type not in ENTITY_TYPES:
            raise ValueError(
                f"Unsupported predicted entity type: {entity_type}"
            )

        if prefix == "B":
            close_entity()
            active_type = entity_type
            active_start = start
            active_end = end

        elif prefix == "I":
            if active_type == entity_type:
                active_end = end
            else:
                close_entity()
                active_type = entity_type
                active_start = start
                active_end = end

        else:
            raise ValueError(
                f"Invalid BIO label: {label}"
            )

    close_entity()

    return entities


def load_trained_model(
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the best saved NER checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"NER checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    required_keys = {
        "model_name",
        "model_state_dict",
        "id_to_label",
        "label_to_id",
        "max_length",
        "epoch",
        "validation_loss",
    }

    missing_keys = required_keys - set(checkpoint)

    if missing_keys:
        raise ValueError(
            f"Invalid NER checkpoint. Missing keys: "
            f"{sorted(missing_keys)}"
        )

    checkpoint_labels = {
        int(key): value
        for key, value in checkpoint["id_to_label"].items()
    }

    if checkpoint_labels != ID_TO_LABEL:
        raise ValueError(
            "Checkpoint label mapping does not match "
            "the current NER dataset configuration"
        )

    model = build_ner_model(
        model_name=checkpoint["model_name"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.info(
        "Loaded NER checkpoint: epoch=%s, validation_loss=%.6f",
        checkpoint["epoch"],
        checkpoint["validation_loss"],
    )

    return model, checkpoint


def evaluate_ner_model() -> dict[str, Any]:
    """Evaluate the best NER checkpoint on the untouched test dataset."""

    configure_logging()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Starting DistilBERT NER test evaluation")
    logger.info("Device: %s", device)

    _, _, test_dataset, tokenizer = prepare_datasets()

    _, _, test_loader = create_dataloaders(
        train_dataset=test_dataset,
        validation_dataset=test_dataset,
        test_dataset=test_dataset,
        batch_size=BATCH_SIZE,
    )

    records = load_jsonl(TEST_FILE)

    if len(records) != len(test_dataset):
        raise ValueError(
            "Test record count does not match test dataset length"
        )

    model, checkpoint = load_trained_model(device)

    gold_by_type = {
        entity_type: set()
        for entity_type in ENTITY_TYPES
    }

    predicted_by_type = {
        entity_type: set()
        for entity_type in ENTITY_TYPES
    }

    total_correct_tokens = 0
    total_valid_tokens = 0
    record_index = 0

    for batch in test_loader:
        batch_size = batch["input_ids"].shape[0]

        batch_records = records[
            record_index:record_index + batch_size
        ]

        if len(batch_records) != batch_size:
            raise RuntimeError(
                "Test DataLoader and test records are misaligned"
            )

        texts = [
            record["ticket_text"]
            for record in batch_records
        ]

        encoded = tokenizer(
            texts,
            max_length=checkpoint["max_length"],
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        if not torch.equal(
            encoded["input_ids"],
            batch["input_ids"],
        ):
            raise RuntimeError(
                "Tokenizer output does not match the evaluation dataset"
            )

        if not torch.equal(
            encoded["attention_mask"],
            batch["attention_mask"],
        ):
            raise RuntimeError(
                "Tokenizer attention mask does not match dataset"
            )

        labels = batch["labels"]

        with torch.inference_mode():
            outputs = forward_ner(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            predicted_batch = torch.argmax(
                outputs["logits"],
                dim=-1,
            ).cpu()

        offsets_batch = encoded["offset_mapping"].tolist()
        attention_batch = batch["attention_mask"].tolist()
        gold_labels_batch = labels.tolist()

        for item_index, record in enumerate(batch_records):
            predicted_labels = predicted_batch[item_index].tolist()
            offsets = [
                tuple(offset)
                for offset in offsets_batch[item_index]
            ]
            item_attention = attention_batch[item_index]

            gold_entities = validate_entities(
                record["ticket_text"],
                record["entities"],
            )

            for entity in gold_entities:
                gold_by_type[entity["entity_type"]].add(
                    (
                        entity["entity_type"],
                        entity["start"],
                        entity["end"],
                    )
                )

            predicted_entities = extract_predicted_entities(
                predicted_labels=predicted_labels,
                offsets=offsets,
                attention_mask=item_attention,
                id_to_label=ID_TO_LABEL,
            )

            for entity in predicted_entities:
                predicted_by_type[entity[0]].add(entity)

            for predicted_id, gold_id, mask in zip(
                predicted_labels,
                gold_labels_batch[item_index],
                item_attention,
            ):
                if mask and gold_id != -100:
                    total_valid_tokens += 1

                    if predicted_id == gold_id:
                        total_correct_tokens += 1

        record_index += batch_size

        logger.info(
            "Evaluated %s/%s test records",
            record_index,
            len(records),
        )

    if record_index != len(records):
        raise RuntimeError(
            "Not all test records were evaluated"
        )

    overall_gold = set().union(
        *gold_by_type.values()
    )

    overall_predicted = set().union(
        *predicted_by_type.values()
    )

    per_entity_metrics = {
        entity_type: calculate_metrics(
            gold_entities=gold_by_type[entity_type],
            predicted_entities=predicted_by_type[entity_type],
        )
        for entity_type in ENTITY_TYPES
    }

    overall_metrics = calculate_metrics(
        gold_entities=overall_gold,
        predicted_entities=overall_predicted,
    )

    macro_f1 = sum(
        per_entity_metrics[entity_type]["f1_score"]
        for entity_type in ENTITY_TYPES
    ) / len(ENTITY_TYPES)

    token_accuracy = (
        total_correct_tokens / total_valid_tokens
        if total_valid_tokens
        else 0.0
    )

    report = {
        "model_name": checkpoint["model_name"],
        "task": "Named Entity Recognition",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_validation_loss": checkpoint["validation_loss"],
        "device": str(device),
        "test_records": len(records),
        "evaluation_method": "Exact entity-level span matching",
        "entity_types": list(ENTITY_TYPES),
        "overall": overall_metrics,
        "macro_f1": macro_f1,
        "per_entity": per_entity_metrics,
        "token_accuracy": token_accuracy,
        "valid_token_count": total_valid_tokens,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with EVALUATION_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    logger.info(
        "NER evaluation report saved: %s",
        EVALUATION_PATH,
    )

    return report


if __name__ == "__main__":
    result = evaluate_ner_model()

    print("\n========== NER TEST EVALUATION ==========")
    print(f"Test records: {result['test_records']}")

    print("\nOverall entity-level metrics:")

    for metric in (
        "precision",
        "recall",
        "f1_score",
    ):
        print(
            f"{metric}: {result['overall'][metric]:.4f}"
        )

    print(f"Macro F1: {result['macro_f1']:.4f}")
    print(f"Token accuracy: {result['token_accuracy']:.4f}")

    print("\nPer-entity metrics:")

    for entity_type, metrics in result["per_entity"].items():
        print(
            f"{entity_type}: "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1_score']:.4f}, "
            f"Support={metrics['support']}"
        )

    print(f"\nReport: {EVALUATION_PATH}")
