"""
Document loader for PDF, DOCX, and TXT files.
"""

import logging
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_CHARACTERS = 100_000


class DocumentLoaderError(Exception):
    """Document loading error."""


class DocumentLoader:
    """Load and extract text from PDF, DOCX, and TXT documents."""

    def __init__(
        self,
        max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
        max_characters: int = MAX_DOCUMENT_CHARACTERS,
    ) -> None:
        """Initialize document loader."""

        if max_file_size_bytes <= 0:
            raise ValueError("Maximum file size must be positive.")

        if max_characters <= 0:
            raise ValueError("Maximum character count must be positive.")

        self.max_file_size_bytes = max_file_size_bytes
        self.max_characters = max_characters

    def load_file(self, file_path: str | Path) -> dict[str, Any]:
        """Load and extract document text."""

        path = Path(file_path)
        self._validate_file(path)

        logger.info("Loading document: %s", path.name)

        try:
            extension = path.suffix.lower()

            if extension == ".pdf":
                result = self._load_pdf(path)
            elif extension == ".docx":
                result = self._load_docx(path)
            else:
                result = self._load_txt(path)

            text = result["text"].strip()

            if not text:
                raise DocumentLoaderError(
                    f"No readable text found in document: {path.name}"
                )

            if len(text) > self.max_characters:
                raise DocumentLoaderError(
                    f"Document exceeds maximum allowed length "
                    f"of {self.max_characters} characters."
                )

            result["text"] = text
            result["metadata"]["file_name"] = path.name
            result["metadata"]["file_extension"] = extension
            result["metadata"]["character_count"] = len(text)

            logger.info(
                "Document loaded successfully: %s characters",
                len(text),
            )

            return result

        except DocumentLoaderError:
            raise
        except Exception as exc:
            logger.exception("Failed to load document: %s", path.name)
            raise DocumentLoaderError(
                f"Unable to load document '{path.name}'."
            ) from exc

    def load_text(
        self,
        text: str,
        source_name: str = "direct_input",
    ) -> dict[str, Any]:
        """Validate and prepare input text."""

        if not isinstance(text, str):
            raise DocumentLoaderError("Document text must be a string.")

        cleaned_text = text.strip()

        if not cleaned_text:
            raise DocumentLoaderError("Document text cannot be empty.")

        if len(cleaned_text) > self.max_characters:
            raise DocumentLoaderError(
                f"Document exceeds maximum allowed length "
                f"of {self.max_characters} characters."
            )

        return {
            "text": cleaned_text,
            "metadata": {
                "file_name": source_name,
                "file_extension": None,
                "page_count": None,
                "character_count": len(cleaned_text),
            },
        }

    def _validate_file(self, path: Path) -> None:
        """Validate document file."""

        if not path.exists():
            raise DocumentLoaderError(f"Document does not exist: {path}")

        if not path.is_file():
            raise DocumentLoaderError(f"Path is not a file: {path}")

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise DocumentLoaderError(
                f"Unsupported file format: {path.suffix}. "
                "Supported formats: PDF, DOCX, and TXT."
            )

        if path.stat().st_size == 0:
            raise DocumentLoaderError("Document file is empty.")

        if path.stat().st_size > self.max_file_size_bytes:
            raise DocumentLoaderError(
                "Document exceeds the maximum allowed file size."
            )

    def _load_txt(self, path: Path) -> dict[str, Any]:
        """Extract text from TXT file."""

        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentLoaderError(
                "TXT document must use UTF-8 encoding."
            ) from exc

        return {
            "text": text,
            "metadata": {
                "page_count": None,
            },
        }

    def _load_docx(self, path: Path) -> dict[str, Any]:
        """Extract text from DOCX paragraphs and tables."""

        try:
            document = DocxDocument(str(path))
            extracted_sections: list[str] = []

            for paragraph in document.paragraphs:
                paragraph_text = paragraph.text.strip()

                if paragraph_text:
                    extracted_sections.append(paragraph_text)

            for table in document.tables:
                for row in table.rows:
                    cell_values = [
                        cell.text.strip().replace("\n", " ")
                        for cell in row.cells
                    ]

                    if any(cell_values):
                        extracted_sections.append(
                            " | ".join(cell_values)
                        )

            return {
                "text": "\n".join(extracted_sections),
                "metadata": {
                    "page_count": None,
                },
            }

        except Exception as exc:
            raise DocumentLoaderError(
                "Unable to read DOCX document. "
                "The file may be damaged or unsupported."
            ) from exc

    def _load_pdf(self, path: Path) -> dict[str, Any]:
        """Extract text from PDF document."""

        try:
            reader = PdfReader(str(path), strict=True)

            if reader.is_encrypted:
                raise DocumentLoaderError(
                    "Encrypted PDF documents are not supported."
                )

            pages = []
            extracted_pages = []

            for page_number, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()

                pages.append(
                    {
                        "page_number": page_number,
                        "text": page_text,
                    }
                )

                if page_text:
                    extracted_pages.append(
                        f"[Page {page_number}]\n{page_text}"
                    )

            return {
                "text": "\n\n".join(extracted_pages),
                "pages": pages,
                "metadata": {
                    "page_count": len(reader.pages),
                },
            }

        except DocumentLoaderError:
            raise
        except Exception as exc:
            raise DocumentLoaderError(
                "Unable to read PDF document. "
                "The file may be damaged or unsupported."
            ) from exc