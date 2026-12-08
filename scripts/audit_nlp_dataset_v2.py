"""Audit the NLP dataset V2 and generate a validation report."""

import json
import logging
import re
from collections import Counter
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "nlp" / "raw" / "support_tickets_nlp_v2.json"
)
REPORT_PATH = (
    PROJECT_ROOT / "reports" / "nlp" / "dataset_v2_audit_report.json"
)

EXPECTED_RECORD_COUNT = 5000

ALLOWED_LABELS = {
    "category": {
        "Technical",
        "Billing",
        "Account",
        "Feature Request",
        "General",
    },
    "priority": {"Low", "Medium", "High", "Critical"},
    "sentiment": {"Positive", "Neutral", "Negative"},
    "intent": {"Complaint", "Question", "Request", "Incident"},
}

ALLOWED_ENTITY_TYPES = {"PERSON", "DATE", "MONEY"}

REQUIRED_FIELDS = {
    "ticket_id",
    "ticket_text",
    "category",
    "priority",
    "sentiment",
    "intent",
    "entities",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

def load_dataset():
    """Load the JSON dataset without modifying its contents."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Dataset root must be a JSON list.")

    return records

def normalize_ticket_text(ticket_text, entities):
    """
    Replace annotated entity spans with entity-type placeholders.

    This reveals repeated underlying templates despite randomized
    names, dates, and monetary values.
    """
    normalized = ticket_text

    valid_spans = []

    for entity in entities:
        if not isinstance(entity, dict):
            continue

        entity_type = entity.get("entity_type")
        start = entity.get("start")
        end = entity.get("end")

        if (
            entity_type in ALLOWED_ENTITY_TYPES
            and isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(ticket_text)
            and ticket_text[start:end] == entity.get("value")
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

def audit_dataset(records):
    """Run structural, label, NER and template-repetition checks."""

    errors = []
    warnings = []

    ticket_ids = []
    ticket_texts = []
    normalized_templates = []

    label_counts = {
        field: Counter() for field in ALLOWED_LABELS
    }

    entity_counts = Counter()
    records_with_entity_type = Counter()
    invalid_entity_counts = Counter()

    text_lengths = []
    missing_field_counts = Counter()

    for index, record in enumerate(records):
        record_number = index + 1

        if not isinstance(record, dict):
            errors.append(
                f"Record {record_number}: record must be a JSON object."
            )
            continue

        missing_fields = REQUIRED_FIELDS - set(record.keys())

        for field in missing_fields:
            missing_field_counts[field] += 1

        if missing_fields:
            errors.append(
                f"Record {record_number}: missing fields "
                f"{sorted(missing_fields)}."
            )
            continue

        ticket_id = record["ticket_id"]
        ticket_text = record["ticket_text"]

        if not isinstance(ticket_id, str) or not ticket_id.strip():
            errors.append(
                f"Record {record_number}: invalid ticket_id."
            )
        else:
            ticket_ids.append(ticket_id)

        if not isinstance(ticket_text, str) or not ticket_text.strip():
            errors.append(
                f"Record {record_number}: ticket_text must be non-empty."
            )
            continue

        ticket_texts.append(ticket_text)
        text_lengths.append(len(ticket_text))

        for field, allowed_values in ALLOWED_LABELS.items():
            value = record.get(field)

            if value not in allowed_values:
                errors.append(
                    f"Record {record_number}: invalid {field} value "
                    f"{value!r}."
                )
            else:
                label_counts[field][value] += 1

        entities = record.get("entities")

        if not isinstance(entities, list):
            errors.append(
                f"Record {record_number}: entities must be a list."
            )
            continue

        valid_entities_for_template = []

        seen_entity_spans = set()

        for entity_index, entity in enumerate(entities):
            if not isinstance(entity, dict):
                errors.append(
                    f"Record {record_number}, entity {entity_index}: "
                    "entity must be an object."
                )
                continue

            entity_type = entity.get("entity_type")
            value = entity.get("value")
            start = entity.get("start")
            end = entity.get("end")

            if entity_type not in ALLOWED_ENTITY_TYPES:
                invalid_entity_counts["invalid_type"] += 1
                errors.append(
                    f"Record {record_number}: invalid entity type "
                    f"{entity_type!r}."
                )
                continue

            if (
                not isinstance(value, str)
                or not value
                or not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
            ):
                invalid_entity_counts["invalid_fields"] += 1
                errors.append(
                    f"Record {record_number}: invalid fields for "
                    f"{entity_type} entity."
                )
                continue

            if not (0 <= start < end <= len(ticket_text)):
                invalid_entity_counts["invalid_bounds"] += 1
                errors.append(
                    f"Record {record_number}: {entity_type} span "
                    "is outside ticket_text bounds."
                )
                continue

            if ticket_text[start:end] != value:
                invalid_entity_counts["offset_mismatch"] += 1
                errors.append(
                    f"Record {record_number}: {entity_type} span "
                    f"does not match its value {value!r}."
                )
                continue

            span_key = (start, end)

            if span_key in seen_entity_spans:
                invalid_entity_counts["duplicate_spans"] += 1
                errors.append(
                    f"Record {record_number}: duplicate entity span."
                )
                continue

            seen_entity_spans.add(span_key)
            entity_counts[entity_type] += 1
            records_with_entity_type[entity_type] += 1

            valid_entities_for_template.append(entity)

        normalized_templates.append(
            normalize_ticket_text(ticket_text, valid_entities_for_template)
        )

    ticket_id_counts = Counter(ticket_ids)
    ticket_text_counts = Counter(ticket_texts)

    duplicate_ticket_ids = {
        key: count
        for key, count in ticket_id_counts.items()
        if count > 1
    }

    duplicate_ticket_texts = {
        key: count
        for key, count in ticket_text_counts.items()
        if count > 1
    }

    template_counts = Counter(normalized_templates)

    repeated_templates = [
        {
            "normalized_template": template,
            "occurrences": count,
        }
        for template, count in template_counts.most_common(20)
        if count > 1
    ]

    repeated_template_groups = sum(
        1 for count in template_counts.values() if count > 1
    )

    records_in_repeated_templates = sum(
        count for count in template_counts.values() if count > 1
    )

    if text_lengths:
        text_statistics = {
            "minimum_characters": min(text_lengths),
            "maximum_characters": max(text_lengths),
            "average_characters": round(mean(text_lengths), 2),
        }
    else:
        text_statistics = {
            "minimum_characters": 0,
            "maximum_characters": 0,
            "average_characters": 0,
        }

    if len(records) != EXPECTED_RECORD_COUNT:
        errors.append(
            f"Expected {EXPECTED_RECORD_COUNT} records, "
            f"found {len(records)}."
        )

    if duplicate_ticket_ids:
        errors.append("Duplicate ticket IDs were detected.")

    if duplicate_ticket_texts:
        warnings.append("Exact duplicate ticket text was detected.")

    if repeated_template_groups:
        warnings.append(
            "Entity-normalized repeated templates were detected. "
            "Randomized entities do not establish semantic diversity."
        )

    missing_entity_records = {
        entity_type: max(
            0, len(records) - records_with_entity_type[entity_type]
        )
        for entity_type in sorted(ALLOWED_ENTITY_TYPES)
    }

    structural_validation_passed = len(errors) == 0

    return {
        "dataset": str(DATASET_PATH),
        "expected_record_count": EXPECTED_RECORD_COUNT,
        "actual_record_count": len(records),
        "structural_validation_passed": structural_validation_passed,
        "error_count": len(errors),
        "errors": errors[:100],
        "errors_truncated": len(errors) > 100,
        "warning_count": len(warnings),
        "warnings": warnings,
        "duplicate_analysis": {
            "unique_ticket_ids": len(ticket_id_counts),
            "duplicate_ticket_id_groups": len(duplicate_ticket_ids),
            "duplicate_ticket_text_groups": len(duplicate_ticket_texts),
            "exact_duplicate_text_examples": [
                {
                    "ticket_text": text,
                    "occurrences": count,
                }
                for text, count in list(
                    duplicate_ticket_texts.items()
                )[:10]
            ],
        },
        "missing_field_counts": dict(missing_field_counts),
        "label_distributions": {
            field: dict(counts)
            for field, counts in label_counts.items()
        },
        "entity_analysis": {
            "entity_counts": dict(entity_counts),
            "records_with_entity_type": dict(records_with_entity_type),
            "records_missing_entity_type": missing_entity_records,
            "invalid_entity_counts": dict(invalid_entity_counts),
        },
        "text_length_statistics": text_statistics,
        "template_repetition_analysis": {
            "unique_entity_normalized_templates": len(template_counts),
            "repeated_template_groups": repeated_template_groups,
            "records_in_repeated_template_groups": (
                records_in_repeated_templates
            ),
            "top_repeated_templates": repeated_templates,
            "semantic_diversity_requires_review": (
                repeated_template_groups > 0
            ),
            "note": (
                "Entity normalization replaces annotated PERSON, DATE "
                "and MONEY spans. Repeated normalized text indicates "
                "template reuse; it is not, by itself, proof of label "
                "leakage or semantic equivalence."
            ),
        },
        "data_limitations": [
            "The dataset is synthetic.",
            "Labels are generated from scenario metadata and are not "
            "independent human annotations.",
            "Unique ticket text does not prove semantic diversity.",
            "Structural validation does not establish model readiness "
            "or real-world generalization.",
        ],
    }

def main():
    logger.info("Starting NLP dataset Version 2 audit.")

    records = load_dataset()
    report = audit_dataset(records)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    logger.info("Total records: %s", report["actual_record_count"])
    logger.info(
        "Structural validation passed: %s",
        report["structural_validation_passed"],
    )
    logger.info(
        "Unique normalized templates: %s",
        report["template_repetition_analysis"][
            "unique_entity_normalized_templates"
        ],
    )
    logger.info(
        "Repeated normalized template groups: %s",
        report["template_repetition_analysis"][
            "repeated_template_groups"
        ],
    )
    logger.info("Errors: %s", report["error_count"])
    logger.info("Warnings: %s", report["warning_count"])
    logger.info("Audit report: %s", REPORT_PATH)

    if not report["structural_validation_passed"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()