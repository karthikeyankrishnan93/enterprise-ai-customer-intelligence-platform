"""Test NLP dataset preprocessing and splitting."""

import json
import pytest
from rovika.nlp.preprocessing import NLPDataPreprocessor

@pytest.fixture
def preprocessor(tmp_path):
    """Create a preprocessor using temporary paths."""
    dataset_path = tmp_path / "dataset.json"
    output_dir = tmp_path / "processed"

    return NLPDataPreprocessor(
        dataset_path=dataset_path,
        output_dir=output_dir,
    )

@pytest.fixture
def sample_records():
    """Create sample support ticket records."""
    records = []

    for index in range(30):
        person = f"Customer {index}"
        ticket_text = (
            f"Hello support team. My name is {person}. "
            f"We need help with our billing issue number {index}."
        )

        start = ticket_text.index(person)
        end = start + len(person)

        records.append(
            {
                "ticket_id": f"TKT{index:04d}",
                "ticket_text": ticket_text,
                "category": "Billing",
                "priority": "High",
                "sentiment": "Negative",
                "intent": "Complaint",
                "entities": [
                    {
                        "entity_type": "PERSON",
                        "value": person,
                        "start": start,
                        "end": end,
                    }
                ],
            }
        )

    return records

def test_load_data(preprocessor, sample_records):
    """Check that JSON records load correctly."""
    preprocessor.dataset_path.write_text(
        json.dumps(sample_records),
        encoding="utf-8",
    )

    records = preprocessor.load_data()

    assert len(records) == 30
    assert records[0]["ticket_id"] == "TKT0000"

def test_load_data_missing_file(preprocessor):
    """Check that a missing dataset raises an error."""
    with pytest.raises(FileNotFoundError):
        preprocessor.load_data()

def test_validate_records(preprocessor, sample_records):
    """Check valid records and normalized templates."""
    validated = preprocessor.validate_records(sample_records)

    assert len(validated) == 30
    assert "normalized_template" in validated[0]

def test_validate_records_missing_field(preprocessor, sample_records):
    """Check that missing required fields are rejected."""
    sample_records[0].pop("category")

    with pytest.raises(ValueError, match="missing fields"):
        preprocessor.validate_records(sample_records)

def test_validate_records_duplicate_ticket_id(
    preprocessor, sample_records
):
    """Check that duplicate ticket IDs are rejected."""
    sample_records[1]["ticket_id"] = sample_records[0]["ticket_id"]

    with pytest.raises(ValueError, match="Duplicate ticket ID"):
        preprocessor.validate_records(sample_records)

def test_validate_records_invalid_entity_offset(
    preprocessor, sample_records
):
    """Check that incorrect NER offsets are rejected."""
    sample_records[0]["entities"][0]["start"] = 0

    with pytest.raises(ValueError, match="entity offset mismatch"):
        preprocessor.validate_records(sample_records)

def test_validate_records_invalid_entity_type(
    preprocessor, sample_records
):
    """Check that unsupported entity types are rejected."""
    sample_records[0]["entities"][0]["entity_type"] = "LOCATION"

    with pytest.raises(ValueError, match="invalid entity type"):
        preprocessor.validate_records(sample_records)

def test_split_data_preserves_template_groups(
    preprocessor, sample_records
):
    """Check that identical normalized templates stay together."""
    validated = preprocessor.validate_records(sample_records)

    train, validation, test = preprocessor.split_data(validated)

    train_groups = set(train["normalized_template"])
    validation_groups = set(validation["normalized_template"])
    test_groups = set(test["normalized_template"])

    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)

def test_split_data_preserves_all_records(
    preprocessor, sample_records
):
    """Check that splitting does not lose or duplicate records."""
    validated = preprocessor.validate_records(sample_records)

    train, validation, test = preprocessor.split_data(validated)

    total_records = len(train) + len(validation) + len(test)

    assert total_records == len(sample_records)

    split_ids = (
        set(train["ticket_id"])
        | set(validation["ticket_id"])
        | set(test["ticket_id"])
    )

    assert len(split_ids) == len(sample_records)

def test_save_splits(preprocessor, sample_records):
    """Check that all three JSONL split files are saved."""
    validated = preprocessor.validate_records(sample_records)

    train, validation, test = preprocessor.split_data(validated)

    preprocessor.save_splits(train, validation, test)

    expected_files = [
        "support_tickets_train.jsonl",
        "support_tickets_validation.jsonl",
        "support_tickets_test.jsonl",
    ]

    for filename in expected_files:
        output_path = preprocessor.output_dir / filename

        assert output_path.exists()
        assert output_path.stat().st_size > 0

        with output_path.open("r", encoding="utf-8") as file:
            saved_records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        assert len(saved_records) > 0