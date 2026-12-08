from __future__ import annotations
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "nlp"
    / "raw"
    / "support_tickets_nlp.json"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "nlp"
    / "dataset_audit_report.json"
)

EXPECTED_RECORD_COUNT = 5000

ALLOWED_CATEGORIES = {
    "Technical",
    "Billing",
    "Account",
    "Feature Request",
    "General",
}

ALLOWED_PRIORITIES = {
    "Low",
    "Medium",
    "High",
    "Critical",
}

ALLOWED_SENTIMENTS = {
    "Positive",
    "Neutral",
    "Negative",
}

ALLOWED_INTENTS = {
    "Complaint",
    "Question",
    "Request",
    "Incident",
}

ALLOWED_ENTITY_TYPES = {
    "PERSON",
    "DATE",
    "MONEY",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

def load_dataset() -> list[dict[str, Any]]:
    """Load the generated NLP dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            "Dataset root must contain a JSON list."
        )

    return records

def validate_record(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Validate one ticket and its entity annotations."""

    errors = []

    required_fields = [
        "ticket_id",
        "ticket_text",
        "category",
        "priority",
        "sentiment",
        "intent",
        "entities",
    ]

    for field in required_fields:
        if field not in record or record[field] is None:
            errors.append(f"Missing field: {field}")

    if errors:
        return {
            "valid": False,
            "errors": errors,
        }

    text = record["ticket_text"]

    if not isinstance(text, str) or not text.strip():
        errors.append("Ticket text is empty or invalid.")

    if record["category"] not in ALLOWED_CATEGORIES:
        errors.append("Invalid category.")

    if record["priority"] not in ALLOWED_PRIORITIES:
        errors.append("Invalid priority.")

    if record["sentiment"] not in ALLOWED_SENTIMENTS:
        errors.append("Invalid sentiment.")

    if record["intent"] not in ALLOWED_INTENTS:
        errors.append("Invalid intent.")

    if not isinstance(record["entities"], list):
        errors.append("Entities must be a list.")
    else:
        for entity in record["entities"]:
            if not isinstance(entity, dict):
                errors.append("Entity must be an object.")
                continue

            entity_type = entity.get("entity_type")
            value = entity.get("value")
            start = entity.get("start")
            end = entity.get("end")

            if entity_type not in ALLOWED_ENTITY_TYPES:
                errors.append("Invalid entity type.")
                continue

            if not isinstance(value, str):
                errors.append("Invalid entity value.")
                continue

            if (
                not isinstance(start, int)
                or not isinstance(end, int)
            ):
                errors.append("Entity offsets must be integers.")
                continue

            if not (0 <= start < end <= len(text)):
                errors.append("Entity offsets out of range.")
                continue

            if text[start:end] != value:
                errors.append("Entity value does not match text.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
    }

def distribution(
    records: list[dict[str, Any]],
    field: str,
) -> dict[str, int]:
    """Calculate the frequency distribution of a label."""

    return dict(
        sorted(
            Counter(
                str(record.get(field))
                for record in records
            ).items()
        )
    )

def run_audit() -> dict[str, Any]:
    """Run the complete dataset quality audit."""

    records = load_dataset()

    ticket_ids = [
        record.get("ticket_id")
        for record in records
    ]

    ticket_texts = [
        record.get("ticket_text")
        for record in records
    ]

    duplicate_ids = (
        len(ticket_ids) - len(set(ticket_ids))
    )

    duplicate_texts = (
        len(ticket_texts) - len(set(ticket_texts))
    )

    validation_results = [
        validate_record(record)
        for record in records
    ]

    invalid_records = [
        result
        for result in validation_results
        if not result["valid"]
    ]

    entity_counts = Counter()

    for record in records:
        for entity in record.get("entities", []):
            if isinstance(entity, dict):
                entity_counts[
                    str(entity.get("entity_type"))
                ] += 1

    category_distribution = distribution(
        records,
        "category",
    )

    priority_distribution = distribution(
        records,
        "priority",
    )

    sentiment_distribution = distribution(
        records,
        "sentiment",
    )

    intent_distribution = distribution(
        records,
        "intent",
    )

    unique_template_count = len(
        set(ticket_texts)
    )

    report = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "expected_records": EXPECTED_RECORD_COUNT,
        "actual_records": len(records),
        "record_count_matches": (
            len(records) == EXPECTED_RECORD_COUNT
        ),
        "duplicate_ticket_ids": duplicate_ids,
        "duplicate_ticket_texts": duplicate_texts,
        "unique_ticket_text_count": unique_template_count,
        "invalid_record_count": len(invalid_records),
        "valid_record_count": (
            len(records) - len(invalid_records)
        ),
        "category_distribution": category_distribution,
        "priority_distribution": priority_distribution,
        "sentiment_distribution": sentiment_distribution,
        "intent_distribution": intent_distribution,
        "entity_counts": dict(
            sorted(entity_counts.items())
        ),
        "invalid_record_examples": invalid_records[:10],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return report

def main() -> None:
    """Execute the dataset audit."""

    try:
        logger.info("Starting NLP dataset quality audit.")

        report = run_audit()

        logger.info(
            "Total records: %s",
            report["actual_records"],
        )

        logger.info(
            "Duplicate ticket IDs: %s",
            report["duplicate_ticket_ids"],
        )

        logger.info(
            "Duplicate ticket texts: %s",
            report["duplicate_ticket_texts"],
        )

        logger.info(
            "Valid records: %s",
            report["valid_record_count"],
        )

        logger.info(
            "Invalid records: %s",
            report["invalid_record_count"],
        )

        logger.info(
            "Entity counts: %s",
            report["entity_counts"],
        )

        logger.info(
            "Audit report: %s",
            REPORT_PATH,
        )

        print("\nCATEGORY DISTRIBUTION")
        print(json.dumps(
            report["category_distribution"],
            indent=4,
        ))

        print("\nPRIORITY DISTRIBUTION")
        print(json.dumps(
            report["priority_distribution"],
            indent=4,
        ))

        print("\nSENTIMENT DISTRIBUTION")
        print(json.dumps(
            report["sentiment_distribution"],
            indent=4,
        ))

        print("\nINTENT DISTRIBUTION")
        print(json.dumps(
            report["intent_distribution"],
            indent=4,
        ))

    except (OSError, ValueError, json.JSONDecodeError):
        logger.exception("Dataset audit failed.")
        raise

if __name__ == "__main__":
    main()