"""Dataset and DataLoader utilities for multi-task DistilBERT ticket classification."""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "nlp" / "processed"
TRAIN_FILE = DATA_DIR / "support_tickets_train.jsonl"
VALIDATION_FILE = DATA_DIR / "support_tickets_validation.jsonl"
TEST_FILE = DATA_DIR / "support_tickets_test.jsonl"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128

TEXT_COLUMN = "ticket_text"
LABEL_COLUMNS = ["category", "priority", "sentiment", "intent"]

REQUIRED_COLUMNS = {
    "ticket_id",
    TEXT_COLUMN,
    *LABEL_COLUMNS,
}

def load_jsonl(file_path: Path) -> list[dict[str, Any]]:
    """Load and validate records from a JSONL file."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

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

            missing = REQUIRED_COLUMNS.difference(record.keys())

            if missing:
                raise ValueError(
                    f"Missing fields in {file_path}, line {line_number}: "
                    f"{sorted(missing)}"
                )

            if not isinstance(record[TEXT_COLUMN], str) or not record[TEXT_COLUMN].strip():
                raise ValueError(
                    f"Empty or invalid ticket_text in {file_path}, "
                    f"line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"No records found in dataset: {file_path}")

    logger.info("Loaded %s records from %s", len(records), file_path.name)
    return records

def build_label_mappings(
    train_records: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """Create label mappings using training records only."""

    mappings: dict[str, dict[str, int]] = {}

    for column in LABEL_COLUMNS:
        labels = sorted(
            {
                str(record[column]).strip()
                for record in train_records
                if record[column] is not None
            }
        )

        if not labels:
            raise ValueError(f"No training labels found for {column}")

        mappings[column] = {
            label: index for index, label in enumerate(labels)
        }

    return mappings

class TicketDistilBERTDataset(Dataset):
    """PyTorch dataset for multi-task DistilBERT classification."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        label_mappings: dict[str, dict[str, int]],
        max_length: int = MAX_LENGTH,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.label_mappings = label_mappings
        self.max_length = max_length

        if max_length <= 0:
            raise ValueError("max_length must be greater than zero")

        for column in LABEL_COLUMNS:
            if column not in label_mappings:
                raise ValueError(f"Missing label mapping: {column}")

        for index, record in enumerate(records):
            for column in LABEL_COLUMNS:
                label = str(record[column]).strip()

                if label not in label_mappings[column]:
                    raise ValueError(
                        f"Unknown {column} label '{label}' at record {index}. "
                        "Check the training label mappings."
                    )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]

        encoded = self.tokenizer(
            record[TEXT_COLUMN],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }

        for column in LABEL_COLUMNS:
            label = str(record[column]).strip()
            item[f"{column}_label"] = torch.tensor(
                self.label_mappings[column][label],
                dtype=torch.long,
            )

        return item

def prepare_datasets(
    model_name: str = MODEL_NAME,
    max_length: int = MAX_LENGTH,
) -> tuple[
    TicketDistilBERTDataset,
    TicketDistilBERTDataset,
    TicketDistilBERTDataset,
    PreTrainedTokenizerBase,
    dict[str, dict[str, int]],
]:
    """Prepare train, validation and test datasets."""

    train_records = load_jsonl(TRAIN_FILE)
    validation_records = load_jsonl(VALIDATION_FILE)
    test_records = load_jsonl(TEST_FILE)

    label_mappings = build_label_mappings(train_records)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_dataset = TicketDistilBERTDataset(
        train_records, tokenizer, label_mappings, max_length
    )
    validation_dataset = TicketDistilBERTDataset(
        validation_records, tokenizer, label_mappings, max_length
    )
    test_dataset = TicketDistilBERTDataset(
        test_records, tokenizer, label_mappings, max_length
    )

    logger.info(
        "Prepared DistilBERT datasets: train=%s, validation=%s, test=%s",
        len(train_dataset),
        len(validation_dataset),
        len(test_dataset),
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        tokenizer,
        label_mappings,
    )

def create_dataloaders(
    train_dataset: TicketDistilBERTDataset,
    validation_dataset: TicketDistilBERTDataset,
    test_dataset: TicketDistilBERTDataset,
    batch_size: int = 8,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders."""

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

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