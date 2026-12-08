"""Unit tests for business data ingestion."""

import json
import pandas as pd
import pytest
from rovika.ingestion.loaders import DataIngestion

@pytest.fixture
def ingestion():
    """Create a DataIngestion instance."""
    return DataIngestion()

@pytest.fixture
def sample_records():
    """Provide sample business records."""
    return [
        {"customer_id": 1, "name": "Arun", "age": 30},
        {"customer_id": 2, "name": "Priya", "age": 28},
    ]

def test_load_csv(ingestion, tmp_path, sample_records):
    """Test loading records from a CSV file."""
    file_path = tmp_path / "customers.csv"
    pd.DataFrame(sample_records).to_csv(file_path, index=False)

    result = ingestion.load_csv(file_path)

    assert len(result) == 2
    assert list(result.columns) == [
        "customer_id", "name", "age"
    ]
    assert result.loc[0, "name"] == "Arun"

def test_load_excel(ingestion, tmp_path, sample_records):
    """Test loading records from an Excel file."""
    file_path = tmp_path / "customers.xlsx"
    pd.DataFrame(sample_records).to_excel(
        file_path,
        index=False,
    )

    result = ingestion.load_excel(file_path)

    assert len(result) == 2
    assert result.loc[1, "name"] == "Priya"

def test_load_json_list(ingestion, tmp_path, sample_records):
    """Test loading a JSON list of records."""
    file_path = tmp_path / "customers.json"
    file_path.write_text(
        json.dumps(sample_records),
        encoding="utf-8",
    )

    result = ingestion.load_json(file_path)

    assert len(result) == 2
    assert result.loc[0, "customer_id"] == 1

def test_load_json_records_object(
    ingestion,
    tmp_path,
    sample_records,
):
    """Test loading JSON containing a records property."""
    file_path = tmp_path / "customers.json"
    file_path.write_text(
        json.dumps({"records": sample_records}),
        encoding="utf-8",
    )

    result = ingestion.load_json(file_path)

    assert len(result) == 2
    assert result.loc[1, "name"] == "Priya"

def test_load_json_single_object(ingestion, tmp_path):
    """Test loading a single JSON object."""
    file_path = tmp_path / "customer.json"
    file_path.write_text(
        json.dumps({"customer_id": 1, "name": "Arun"}),
        encoding="utf-8",
    )

    result = ingestion.load_json(file_path)

    assert len(result) == 1
    assert result.loc[0, "name"] == "Arun"

def test_load_file_csv(ingestion, tmp_path, sample_records):
    """Test automatic CSV format detection."""
    file_path = tmp_path / "customers.csv"
    pd.DataFrame(sample_records).to_csv(file_path, index=False)

    result = ingestion.load_file(file_path)

    assert len(result) == 2

def test_load_file_excel(ingestion, tmp_path, sample_records):
    """Test automatic Excel format detection."""
    file_path = tmp_path / "customers.xlsx"
    pd.DataFrame(sample_records).to_excel(
        file_path,
        index=False,
    )

    result = ingestion.load_file(file_path)

    assert len(result) == 2

def test_load_file_json(ingestion, tmp_path, sample_records):
    """Test automatic JSON format detection."""
    file_path = tmp_path / "customers.json"
    file_path.write_text(
        json.dumps(sample_records),
        encoding="utf-8",
    )

    result = ingestion.load_file(file_path)

    assert len(result) == 2

def test_missing_file_raises_error(ingestion, tmp_path):
    """Test that a missing file raises FileNotFoundError."""
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        ingestion.load_csv(file_path)

def test_directory_path_raises_error(ingestion, tmp_path):
    """Test that a directory cannot be loaded as a file."""
    directory = tmp_path / "customers.csv"
    directory.mkdir()

    with pytest.raises(ValueError, match="Path is not a file"):
        ingestion.load_csv(directory)

def test_unsupported_file_format(ingestion, tmp_path):
    """Test that unsupported file formats are rejected."""
    file_path = tmp_path / "customers.txt"
    file_path.write_text("sample data", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Unsupported file format",
    ):
        ingestion.load_file(file_path)

def test_invalid_json_raises_error(ingestion, tmp_path):
    """Test that malformed JSON raises a decoding error."""
    file_path = tmp_path / "invalid.json"
    file_path.write_text(
        '{"customer_id": 1, invalid}',
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        ingestion.load_json(file_path)

def test_invalid_json_scalar_raises_error(
    ingestion,
    tmp_path,
):
    """Test that JSON scalar values are rejected."""
    file_path = tmp_path / "invalid.json"
    file_path.write_text("123", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="JSON must contain an object or a list",
    ):
        ingestion.load_json(file_path)