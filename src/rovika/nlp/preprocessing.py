"""Load, validate and split support tickets for NLP training."""

import json
import logging
import re
from collections import Counter
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "nlp" / "raw" / "support_tickets_nlp_v2.json"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "nlp" / "processed"

RANDOM_STATE = 42

REQUIRED_FIELDS = {
    "ticket_id",
    "ticket_text",
    "category",
    "priority",
    "sentiment",
    "intent",
    "entities",
}

ALLOWED_ENTITY_TYPES = {"PERSON", "DATE", "MONEY"}

LABEL_COLUMNS = ["category", "priority", "sentiment", "intent"]

logger = logging.getLogger(__name__)

class NLPDataPreprocessor:
    """Prepare validated NLP records and leakage-aware data splits."""

    def __init__(self, dataset_path=DATASET_PATH, output_dir=OUTPUT_DIR):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)

    def load_data(self):
        """Load the source JSON dataset."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"NLP dataset not found: {self.dataset_path}"
            )

        with self.dataset_path.open("r", encoding="utf-8") as file:
            records = json.load(file)

        if not isinstance(records, list) or not records:
            raise ValueError("Dataset must be a non-empty JSON list.")

        logger.info("Loaded %s NLP records.", len(records))
        return records

    @staticmethod
    def normalize_text(ticket_text, entities):
        """Replace annotated entities to identify repeated templates."""
        normalized = ticket_text
        valid_spans = []

        for entity in entities:
            entity_type = entity.get("entity_type")
            start = entity.get("start")
            end = entity.get("end")
            value = entity.get("value")

            if (
                entity_type in ALLOWED_ENTITY_TYPES
                and isinstance(start, int)
                and isinstance(end, int)
                and 0 <= start < end <= len(ticket_text)
                and ticket_text[start:end] == value
            ):
                valid_spans.append((start, end, entity_type))

        for start, end, entity_type in sorted(
            valid_spans, key=lambda item: item[0], reverse=True
        ):
            normalized = (
                normalized[:start]
                + f"<{entity_type}>"
                + normalized[end:]
            )

        return re.sub(r"\s+", " ", normalized).strip()

    def validate_records(self, records):
        """Validate required fields, labels and entity offsets."""
        validated_records = []
        ticket_ids = set()

        for index, record in enumerate(records):
            record_number = index + 1

            if not isinstance(record, dict):
                raise ValueError(
                    f"Record {record_number} must be a JSON object."
                )

            missing_fields = REQUIRED_FIELDS - set(record.keys())

            if missing_fields:
                raise ValueError(
                    f"Record {record_number} is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            ticket_id = record["ticket_id"]
            ticket_text = record["ticket_text"]

            if not isinstance(ticket_id, str) or not ticket_id.strip():
                raise ValueError(
                    f"Record {record_number} has an invalid ticket ID."
                )

            if ticket_id in ticket_ids:
                raise ValueError(f"Duplicate ticket ID: {ticket_id}")

            ticket_ids.add(ticket_id)

            if not isinstance(ticket_text, str) or not ticket_text.strip():
                raise ValueError(
                    f"Record {record_number} has empty ticket text."
                )

            for column in LABEL_COLUMNS:
                if (
                    not isinstance(record[column], str)
                    or not record[column].strip()
                ):
                    raise ValueError(
                        f"Record {record_number} has invalid {column}."
                    )

            entities = record["entities"]

            if not isinstance(entities, list):
                raise ValueError(
                    f"Record {record_number}: entities must be a list."
                )

            for entity in entities:
                if not isinstance(entity, dict):
                    raise ValueError(
                        f"Record {record_number}: invalid entity object."
                    )

                entity_type = entity.get("entity_type")
                value = entity.get("value")
                start = entity.get("start")
                end = entity.get("end")

                if entity_type not in ALLOWED_ENTITY_TYPES:
                    raise ValueError(
                        f"Record {record_number}: invalid entity type."
                    )

                if (
                    not isinstance(value, str)
                    or not value
                    or not isinstance(start, int)
                    or isinstance(start, bool)
                    or not isinstance(end, int)
                    or isinstance(end, bool)
                ):
                    raise ValueError(
                        f"Record {record_number}: invalid entity fields."
                    )

                if not (0 <= start < end <= len(ticket_text)):
                    raise ValueError(
                        f"Record {record_number}: entity span out of bounds."
                    )

                if ticket_text[start:end] != value:
                    raise ValueError(
                        f"Record {record_number}: entity offset mismatch."
                    )

            prepared_record = record.copy()
            prepared_record["normalized_template"] = self.normalize_text(
                ticket_text, entities
            )

            validated_records.append(prepared_record)

        logger.info(
            "Successfully validated %s NLP records.",
            len(validated_records),
        )

        return validated_records

    @staticmethod
    def _group_split(data, test_size, random_state):
        """Split records while keeping identical templates together."""
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state,
        )

        train_indices, test_indices = next(
            splitter.split(
                data,
                groups=data["normalized_template"],
            )
        )

        return (
            data.iloc[train_indices].copy(),
            data.iloc[test_indices].copy(),
        )

    def split_data(self, records):
        """Create group-aware 80/10/10 train, validation and test sets."""
        data = pd.DataFrame(records)

        unique_groups = data["normalized_template"].nunique()

        if unique_groups < 3:
            raise ValueError(
                "At least three unique template groups are required."
            )

        train_validation, test_data = self._group_split(
            data=data,
            test_size=0.10,
            random_state=RANDOM_STATE,
        )

        train_data, validation_data = self._group_split(
            data=train_validation,
            test_size=0.10 / 0.90,
            random_state=RANDOM_STATE,
        )

        train_groups = set(train_data["normalized_template"])
        validation_groups = set(validation_data["normalized_template"])
        test_groups = set(test_data["normalized_template"])

        if train_groups & validation_groups:
            raise RuntimeError("Template leakage detected in train/validation.")

        if train_groups & test_groups:
            raise RuntimeError("Template leakage detected in train/test.")

        if validation_groups & test_groups:
            raise RuntimeError("Template leakage detected in validation/test.")

        logger.info(
            "Split sizes - train: %s, validation: %s, test: %s",
            len(train_data),
            len(validation_data),
            len(test_data),
        )

        return train_data, validation_data, test_data

    def save_splits(self, train_data, validation_data, test_data):
        """Save processed datasets as JSON Lines files."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        splits = {
            "train": train_data,
            "validation": validation_data,
            "test": test_data,
        }

        for split_name, split_data in splits.items():
            output_path = (
                self.output_dir / f"support_tickets_{split_name}.jsonl"
            )

            records = split_data.to_dict(orient="records")

            with output_path.open("w", encoding="utf-8") as file:
                for record in records:
                    file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

            logger.info(
                "Saved %s records to %s",
                len(records),
                output_path,
            )

    def run(self):
        """Run validation, splitting and output generation."""
        records = self.load_data()
        validated_records = self.validate_records(records)

        train_data, validation_data, test_data = self.split_data(
            validated_records
        )

        self.save_splits(
            train_data,
            validation_data,
            test_data,
        )

        return {
            "total_records": len(validated_records),
            "train_records": len(train_data),
            "validation_records": len(validation_data),
            "test_records": len(test_data),
        }

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    preprocessor = NLPDataPreprocessor()
    summary = preprocessor.run()

    logger.info("NLP preprocessing completed.")
    logger.info("Summary: %s", summary)

if __name__ == "__main__":
    main()