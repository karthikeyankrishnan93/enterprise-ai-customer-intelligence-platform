"""Dataset and DataLoader utilities for DistilBERT NER."""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "nlp" / "processed"

TRAIN_FILE = DATA_DIR / "support_tickets_train.jsonl"
VALIDATION_FILE = DATA_DIR / "support_tickets_validation.jsonl"
TEST_FILE = DATA_DIR / "support_tickets_test.jsonl"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8

ENTITY_TYPES = ("PERSON", "DATE", "MONEY")

NER_LABELS = (
    "O",
    "B-PERSON",
    "I-PERSON",
    "B-DATE",
    "I-DATE",
    "B-MONEY",
    "I-MONEY",
)

LABEL_TO_ID = {
    label: index
    for index, label in enumerate(NER_LABELS)
}

ID_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_ID.items()
}

NUM_NER_LABELS = len(NER_LABELS)

IGNORE_INDEX = -100

def load_jsonl(file_path: Path) -> list[dict[str, Any]]:
    """Load and validate JSONL ticket records."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"NER dataset file not found: {file_path}"
        )

    records: list[dict[str, Any]] = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {file_path}, line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Record must be a JSON object at line {line_number}"
                )

            required_fields = {
                "ticket_id",
                "ticket_text",
                "entities",
            }

            missing_fields = required_fields - set(record)

            if missing_fields:
                raise ValueError(
                    f"Missing NER fields at line {line_number}: "
                    f"{sorted(missing_fields)}"
                )

            if (
                not isinstance(record["ticket_text"], str)
                or not record["ticket_text"].strip()
            ):
                raise ValueError(
                    f"Invalid ticket_text at line {line_number}"
                )

            if not isinstance(record["entities"], list):
                raise ValueError(
                    f"Entities must be a list at line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(
            f"No records found in {file_path}"
        )

    logger.info(
        "Loaded %s NER records from %s",
        len(records),
        file_path.name,
    )

    return records

def validate_entities(
    ticket_text: str,
    entities: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate entity types, values and character offsets."""

    validated = []

    for index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            raise ValueError(
                f"Entity {index} must be a dictionary"
            )

        entity_type = entity.get("entity_type")
        value = entity.get("value")
        start = entity.get("start")
        end = entity.get("end")

        if entity_type not in ENTITY_TYPES:
            raise ValueError(
                f"Unsupported entity type: {entity_type}"
            )

        if (
            not isinstance(value, str)
            or not value.strip()
            or not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
        ):
            raise ValueError(
                f"Invalid entity fields at index {index}"
            )

        if not (0 <= start < end <= len(ticket_text)):
            raise ValueError(
                f"Entity offsets out of bounds: {value}"
            )

        if ticket_text[start:end] != value:
            raise ValueError(
                f"Entity offset mismatch: {value}"
            )

        validated.append({
            "entity_type": entity_type,
            "value": value,
            "start": start,
            "end": end,
        })

    ordered = sorted(
        validated,
        key=lambda item: item["start"],
    )

    for previous, current in zip(ordered, ordered[1:]):
        if previous["end"] > current["start"]:
            raise ValueError(
                "Overlapping entity annotations detected: "
                f"{previous['value']} and {current['value']}"
            )

    return ordered

def align_bio_labels(
    ticket_text: str,
    entities: list[dict[str, Any]],
    offsets: list[tuple[int, int]],
    attention_mask: list[int],
) -> list[int]:
    """Align character-level entities with tokenizer offsets."""

    labels = [IGNORE_INDEX] * len(offsets)

    validated_entities = validate_entities(
        ticket_text,
        entities,
    )

    token_positions: dict[int, list[int]] = {
        index: []
        for index in range(len(validated_entities))
    }

    for token_index, (token_start, token_end) in enumerate(offsets):

        if not attention_mask[token_index]:
            continue

        if token_start == token_end:
            continue

        matching_entities = []

        for entity_index, entity in enumerate(validated_entities):
            overlaps = (
                token_start < entity["end"]
                and token_end > entity["start"]
            )

            if overlaps:
                matching_entities.append(entity_index)

        if len(matching_entities) > 1:
            raise ValueError(
                "A tokenizer token overlaps multiple entities"
            )

        if not matching_entities:
            labels[token_index] = LABEL_TO_ID["O"]
            continue

        entity_index = matching_entities[0]
        token_positions[entity_index].append(token_index)

    for entity_index, entity in enumerate(validated_entities):
        positions = token_positions[entity_index]

        if not positions:
            raise ValueError(
                "Entity is missing from tokenized sequence or "
                f"was truncated: {entity['value']}"
            )

        covered_characters = set()

        for token_index in positions:
            token_start, token_end = offsets[token_index]

            for character_index in range(
                max(token_start, entity["start"]),
                min(token_end, entity["end"]),
            ):
                if not ticket_text[character_index].isspace():
                    covered_characters.add(character_index)

        expected_characters = {
            character_index
            for character_index in range(
                entity["start"],
                entity["end"],
            )
            if not ticket_text[character_index].isspace()
        }

        if covered_characters != expected_characters:
            raise ValueError(
                "Incomplete token alignment for entity: "
                f"{entity['value']}"
            )

        positions.sort()

        labels[positions[0]] = LABEL_TO_ID[
            f"B-{entity['entity_type']}"
        ]

        for token_index in positions[1:]:
            labels[token_index] = LABEL_TO_ID[
                f"I-{entity['entity_type']}"
            ]

    return labels

class TicketNERDataset(Dataset):
    """PyTorch Dataset for token-level NER training."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerFast,
        max_length: int = MAX_LENGTH,
    ) -> None:

        if max_length <= 0:
            raise ValueError(
                "max_length must be greater than zero"
            )

        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "NER requires a fast tokenizer with offset mappings"
            )

        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

        for index, record in enumerate(records):
            if "ticket_text" not in record or "entities" not in record:
                raise ValueError(
                    f"Missing NER fields in record {index}"
                )

            validate_entities(
                record["ticket_text"],
                record["entities"],
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, torch.Tensor]:

        record = self.records[index]
        ticket_text = record["ticket_text"]

        encoded = self.tokenizer(
            ticket_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offsets = [
            tuple(offset)
            for offset in encoded["offset_mapping"][0].tolist()
        ]

        attention_mask = encoded["attention_mask"][0].tolist()

        labels = align_bio_labels(
            ticket_text=ticket_text,
            entities=record["entities"],
            offsets=offsets,
            attention_mask=attention_mask,
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
        }

def prepare_datasets(
    model_name: str = MODEL_NAME,
    max_length: int = MAX_LENGTH,
) -> tuple[
    TicketNERDataset,
    TicketNERDataset,
    TicketNERDataset,
    PreTrainedTokenizerFast,
]:
    """Prepare NER train, validation and test datasets."""

    train_records = load_jsonl(TRAIN_FILE)
    validation_records = load_jsonl(VALIDATION_FILE)
    test_records = load_jsonl(TEST_FILE)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for NER offset alignment"
        )

    train_dataset = TicketNERDataset(
        train_records,
        tokenizer,
        max_length,
    )

    validation_dataset = TicketNERDataset(
        validation_records,
        tokenizer,
        max_length,
    )

    test_dataset = TicketNERDataset(
        test_records,
        tokenizer,
        max_length,
    )

    logger.info(
        "Prepared NER datasets: train=%s, validation=%s, test=%s",
        len(train_dataset),
        len(validation_dataset),
        len(test_dataset),
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        tokenizer,
    )

def create_dataloaders(
    train_dataset: TicketNERDataset,
    validation_dataset: TicketNERDataset,
    test_dataset: TicketNERDataset,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation and test DataLoaders."""

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero"
        )

    if num_workers < 0:
        raise ValueError(
            "num_workers cannot be negative"
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, validation_loader, test_loader