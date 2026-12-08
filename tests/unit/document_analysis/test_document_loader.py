"""Tests for PDF, DOCX, and TXT document loading."""

from types import SimpleNamespace

import pytest
from docx import Document as DocxDocument

from rovika.document_analysis.document_loader import (
    DocumentLoader,
    DocumentLoaderError,
)


@pytest.fixture
def loader():
    """Create a document loader for tests."""
    return DocumentLoader()


def test_load_txt_file_success(tmp_path, loader):
    """Load a valid TXT file."""
    file_path = tmp_path / "resume.txt"
    file_path.write_text(
        "Arun Kumar is a Python developer with 3 years of experience.",
        encoding="utf-8",
    )

    result = loader.load_file(file_path)

    assert "Arun Kumar" in result["text"]
    assert result["metadata"]["file_name"] == "resume.txt"
    assert result["metadata"]["file_extension"] == ".txt"
    assert result["metadata"]["character_count"] == len(result["text"])


def test_load_txt_file_with_utf8_bom(tmp_path, loader):
    """Load a TXT file containing a UTF-8 BOM."""
    file_path = tmp_path / "resume.txt"
    file_path.write_text(
        "\ufeffPython developer",
        encoding="utf-8",
    )

    result = loader.load_file(file_path)

    assert result["text"] == "Python developer"


def test_load_docx_file_success(tmp_path, loader):
    """Extract text from DOCX paragraphs and tables."""
    file_path = tmp_path / "resume.docx"

    document = DocxDocument()
    document.add_heading("Resume", level=1)
    document.add_paragraph(
        "Arun Kumar is a Python developer with 3 years of experience."
    )

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skill"
    table.rows[0].cells[1].text = "Experience"

    row = table.add_row()
    row.cells[0].text = "Python"
    row.cells[1].text = "3 years"

    document.save(file_path)

    result = loader.load_file(file_path)

    assert "Resume" in result["text"]
    assert "Arun Kumar" in result["text"]
    assert "Python | 3 years" in result["text"]
    assert result["metadata"]["file_name"] == "resume.docx"
    assert result["metadata"]["file_extension"] == ".docx"
    assert result["metadata"]["character_count"] == len(result["text"])


def test_reject_empty_docx(tmp_path, loader):
    """Reject a DOCX file without readable text."""
    file_path = tmp_path / "empty.docx"

    document = DocxDocument()
    document.save(file_path)

    with pytest.raises(DocumentLoaderError, match="No readable text"):
        loader.load_file(file_path)


def test_reject_corrupted_docx(tmp_path, loader):
    """Reject a corrupted DOCX file."""
    file_path = tmp_path / "corrupted.docx"
    file_path.write_bytes(b"invalid docx content")

    with pytest.raises(DocumentLoaderError, match="Unable to read DOCX"):
        loader.load_file(file_path)


def test_load_pdf_file_success(tmp_path, loader, monkeypatch):
    """Extract text and page metadata from a PDF."""
    import rovika.document_analysis.document_loader as module

    file_path = tmp_path / "resume.pdf"
    file_path.write_bytes(b"mock pdf content")

    fake_pages = [
        SimpleNamespace(extract_text=lambda: "Arun Kumar - Page 1"),
        SimpleNamespace(extract_text=lambda: "Python Developer - Page 2"),
    ]

    fake_reader = SimpleNamespace(
        is_encrypted=False,
        pages=fake_pages,
    )

    monkeypatch.setattr(
        module,
        "PdfReader",
        lambda *args, **kwargs: fake_reader,
    )

    result = loader.load_file(file_path)

    assert "[Page 1]" in result["text"]
    assert "[Page 2]" in result["text"]
    assert result["metadata"]["page_count"] == 2
    assert result["metadata"]["file_extension"] == ".pdf"
    assert len(result["pages"]) == 2


def test_load_pdf_with_empty_page(tmp_path, loader, monkeypatch):
    """Handle PDF pages without extractable text."""
    import rovika.document_analysis.document_loader as module

    file_path = tmp_path / "empty_page.pdf"
    file_path.write_bytes(b"mock pdf content")

    fake_reader = SimpleNamespace(
        is_encrypted=False,
        pages=[
            SimpleNamespace(extract_text=lambda: ""),
            SimpleNamespace(extract_text=lambda: "Readable content"),
        ],
    )

    monkeypatch.setattr(
        module,
        "PdfReader",
        lambda *args, **kwargs: fake_reader,
    )

    result = loader.load_file(file_path)

    assert "[Page 1]" not in result["text"]
    assert "[Page 2]" in result["text"]
    assert result["metadata"]["page_count"] == 2


def test_load_missing_file(tmp_path, loader):
    """Reject a file that does not exist."""
    with pytest.raises(DocumentLoaderError, match="does not exist"):
        loader.load_file(tmp_path / "missing.txt")


def test_reject_directory(tmp_path, loader):
    """Reject a directory instead of a file."""
    directory = tmp_path / "folder.txt"
    directory.mkdir()

    with pytest.raises(DocumentLoaderError, match="not a file"):
        loader.load_file(directory)


def test_reject_unsupported_file_format(tmp_path, loader):
    """Reject unsupported document formats."""
    file_path = tmp_path / "resume.csv"
    file_path.write_text("Sample content", encoding="utf-8")

    with pytest.raises(DocumentLoaderError, match="Unsupported file format"):
        loader.load_file(file_path)


def test_reject_empty_file(tmp_path, loader):
    """Reject a zero-byte file."""
    file_path = tmp_path / "empty.txt"
    file_path.write_bytes(b"")

    with pytest.raises(DocumentLoaderError, match="file is empty"):
        loader.load_file(file_path)


def test_reject_file_above_size_limit(tmp_path):
    """Reject files exceeding the configured size limit."""
    loader = DocumentLoader(max_file_size_bytes=5)
    file_path = tmp_path / "large.txt"
    file_path.write_text("This file is too large.", encoding="utf-8")

    with pytest.raises(
        DocumentLoaderError,
        match="maximum allowed file size",
    ):
        loader.load_file(file_path)


def test_reject_document_above_character_limit(tmp_path):
    """Reject extracted text exceeding the character limit."""
    loader = DocumentLoader(max_characters=10)
    file_path = tmp_path / "long.txt"
    file_path.write_text("This document is too long.", encoding="utf-8")

    with pytest.raises(
        DocumentLoaderError,
        match="maximum allowed length",
    ):
        loader.load_file(file_path)


def test_reject_encrypted_pdf(tmp_path, loader, monkeypatch):
    """Reject encrypted PDF documents."""
    import rovika.document_analysis.document_loader as module

    file_path = tmp_path / "encrypted.pdf"
    file_path.write_bytes(b"mock pdf content")

    fake_reader = SimpleNamespace(is_encrypted=True)

    monkeypatch.setattr(
        module,
        "PdfReader",
        lambda *args, **kwargs: fake_reader,
    )

    with pytest.raises(DocumentLoaderError, match="Encrypted PDF"):
        loader.load_file(file_path)


def test_reject_corrupted_pdf(tmp_path, loader, monkeypatch):
    """Handle PDF parsing failures."""
    import rovika.document_analysis.document_loader as module

    file_path = tmp_path / "corrupted.pdf"
    file_path.write_bytes(b"invalid pdf content")

    def raise_pdf_error(*args, **kwargs):
        raise ValueError("Invalid PDF structure")

    monkeypatch.setattr(module, "PdfReader", raise_pdf_error)

    with pytest.raises(DocumentLoaderError, match="Unable to read PDF"):
        loader.load_file(file_path)


def test_load_direct_text_success(loader):
    """Prepare valid text input."""
    result = loader.load_text(
        "Arun Kumar is a Python developer.",
        source_name="resume_input",
    )

    assert result["text"] == "Arun Kumar is a Python developer."
    assert result["metadata"]["file_name"] == "resume_input"
    assert result["metadata"]["character_count"] == len(result["text"])


@pytest.mark.parametrize("invalid_text", ["", "   ", None, 123])
def test_reject_invalid_direct_text(loader, invalid_text):
    """Reject empty or non-string direct input."""
    with pytest.raises(DocumentLoaderError):
        loader.load_text(invalid_text)


def test_reject_direct_text_above_character_limit():
    """Reject direct text exceeding the configured limit."""
    loader = DocumentLoader(max_characters=5)

    with pytest.raises(
        DocumentLoaderError,
        match="maximum allowed length",
    ):
        loader.load_text("More than five characters")


@pytest.mark.parametrize(
    "file_size,max_characters",
    [(0, 100), (100, 0), (-1, 100), (100, -1)],
)
def test_reject_invalid_loader_limits(file_size, max_characters):
    """Reject invalid loader configuration."""
    with pytest.raises(ValueError):
        DocumentLoader(
            max_file_size_bytes=file_size,
            max_characters=max_characters,
        )