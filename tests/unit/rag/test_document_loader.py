"""Unit tests for the RAG document loader."""

import csv
from pathlib import Path
from types import SimpleNamespace
import pytest
from docx import Document as WordDocument
from rovika.rag.document_loader import (
    RAGDocumentLoader,
    RAGDocumentLoaderError,
)

@pytest.fixture
def loader():
    return RAGDocumentLoader()

@pytest.fixture
def text_file(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("This is a company leave policy.", encoding="utf-8")
    return path

@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "customers.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["customer_id", "name", "city"])
        writer.writerow(["101", "Arun", "Coimbatore"])
        writer.writerow(["102", "Priya", "Chennai"])
    return path

@pytest.fixture
def docx_file(tmp_path):
    path = tmp_path / "employee_policy.docx"
    document = WordDocument()
    document.add_heading("Employee Policy", level=1)
    document.add_paragraph("Employees are eligible for leave.")
    document.add_heading("Leave Rules", level=2)
    document.add_paragraph("Annual leave requires approval.")
    document.save(path)
    return path

def test_load_txt_success(loader, text_file):
    units = loader.load_file(text_file)

    assert len(units) == 1
    assert "company leave policy" in units[0]["text"]
    assert units[0]["metadata"]["source_file"] == "policy.txt"
    assert units[0]["metadata"]["file_extension"] == ".txt"

def test_load_csv_success(loader, csv_file):
    units = loader.load_file(csv_file)

    assert len(units) == 2
    assert "customer_id: 101" in units[0]["text"]
    assert "name: Arun" in units[0]["text"]
    assert units[0]["metadata"]["row_number"] == 1
    assert units[1]["metadata"]["row_number"] == 2

def test_load_docx_success(loader, docx_file):
    units = loader.load_file(docx_file)

    assert len(units) >= 1
    combined_text = " ".join(unit["text"] for unit in units)
    assert "Employee Policy" in combined_text
    assert "eligible for leave" in combined_text
    assert "Leave Rules" in combined_text

def test_load_pdf_success(loader, tmp_path, monkeypatch):
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(b"mock-pdf-content")

    mock_page = SimpleNamespace(
        extract_text=lambda: "PDF policy content"
    )
    mock_reader = SimpleNamespace(
        is_encrypted=False,
        pages=[mock_page],
    )

    monkeypatch.setattr(
        "rovika.rag.document_loader.PdfReader",
        lambda *args, **kwargs: mock_reader,
    )

    units = loader.load_file(pdf_path)

    assert len(units) == 1
    assert units[0]["text"] == "PDF policy content"
    assert units[0]["metadata"]["page_number"] == 1

def test_metadata_contains_modified_at(loader, text_file):
    units = loader.load_file(text_file)

    metadata = units[0]["metadata"]
    assert "modified_at" in metadata
    assert metadata["character_count"] > 0

def test_missing_file_raises_error(loader, tmp_path):
    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(tmp_path / "missing.txt")

def test_directory_path_raises_error(loader, tmp_path):
    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(tmp_path)

def test_unsupported_extension_raises_error(loader, tmp_path):
    path = tmp_path / "notes.xlsx"
    path.write_text("some content", encoding="utf-8")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_empty_file_raises_error(loader, tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_file_size_limit_is_enforced(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text("A" * 100, encoding="utf-8")

    loader = RAGDocumentLoader(max_file_size_bytes=10)

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_character_limit_is_enforced(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text("A" * 100, encoding="utf-8")

    loader = RAGDocumentLoader(max_characters=20)

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_invalid_utf8_txt_raises_error(loader, tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_corrupt_pdf_raises_error(loader, tmp_path):
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"This is not a valid PDF")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_encrypted_pdf_raises_error(loader, tmp_path, monkeypatch):
    path = tmp_path / "encrypted.pdf"
    path.write_bytes(b"mock-pdf-content")

    mock_reader = SimpleNamespace(is_encrypted=True, pages=[])

    monkeypatch.setattr(
        "rovika.rag.document_loader.PdfReader",
        lambda *args, **kwargs: mock_reader,
    )

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_csv_headers_with_spaces_are_normalized(loader, tmp_path):
    path = tmp_path / "spaced_headers.csv"
    path.write_text(
        " customer_id , name , city \n101,Arun,Coimbatore\n",
        encoding="utf-8",
    )

    units = loader.load_file(path)

    assert len(units) == 1
    assert "customer_id: 101" in units[0]["text"]
    assert "name: Arun" in units[0]["text"]
    assert "city: Coimbatore" in units[0]["text"]

def test_csv_duplicate_normalized_headers_raise_error(loader, tmp_path):
    path = tmp_path / "duplicate_headers.csv"
    path.write_text("name, name \nArun, Kumar\n", encoding="utf-8")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_csv_blank_header_raises_error(loader, tmp_path):
    path = tmp_path / "blank_header.csv"
    path.write_text("name,,city\nArun,25,Chennai\n", encoding="utf-8")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_csv_without_header_raises_error(loader, tmp_path):
    path = tmp_path / "no_header.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(RAGDocumentLoaderError):
        loader.load_file(path)

def test_loader_rejects_invalid_max_file_size():
    with pytest.raises((ValueError, TypeError)):
        RAGDocumentLoader(max_file_size_bytes=0)

def test_loader_rejects_invalid_max_characters():
    with pytest.raises((ValueError, TypeError)):
        RAGDocumentLoader(max_characters=0)