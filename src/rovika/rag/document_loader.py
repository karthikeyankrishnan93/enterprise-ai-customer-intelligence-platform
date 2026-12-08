"""Document loader for the Rovika RAG knowledge base."""

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from docx import Document as WordDocument
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}

DEFAULT_MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_DOCUMENT_CHARACTERS = 100_000

class RAGDocumentLoaderError(Exception):
    """Raised when a RAG document cannot be loaded or validated."""

class RAGDocumentLoader:
    """Extract text and metadata from supported knowledge documents."""

    def __init__(
        self,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_characters: int = DEFAULT_MAX_DOCUMENT_CHARACTERS,
    ) -> None:
        """Initialize loader with configurable resource limits."""

        if (
            isinstance(max_file_size_bytes, bool)
            or not isinstance(max_file_size_bytes, int)
            or max_file_size_bytes <= 0
        ):
            raise ValueError("Maximum file size must be a positive integer.")

        if (
            isinstance(max_characters, bool)
            or not isinstance(max_characters, int)
            or max_characters <= 0
        ):
            raise ValueError("Maximum character count must be a positive integer.")

        self.max_file_size_bytes = max_file_size_bytes
        self.max_characters = max_characters

    def load_file(self, file_path: str | Path) -> list[dict[str, Any]]:
        """
        Load a supported file and return text units with metadata.

        PDF files produce page-level units.
        DOCX files produce section-level units.
        TXT files produce one text unit.
        CSV files produce row-level units.
        """

        path = Path(file_path)
        self._validate_file(path)

        extension = path.suffix.lower()

        logger.info("Loading RAG document: %s", path.name)

        try:
            if extension == ".pdf":
                units = self._load_pdf(path)
            elif extension == ".docx":
                units = self._load_docx(path)
            elif extension == ".txt":
                units = self._load_txt(path)
            else:
                units = self._load_csv(path)

            if not units:
                raise RAGDocumentLoaderError(
                    f"No readable content found in document: {path.name}"
                )

            total_characters = sum(len(unit["text"]) for unit in units)

            if total_characters > self.max_characters:
                raise RAGDocumentLoaderError(
                    f"Document exceeds maximum allowed length "
                    f"of {self.max_characters} characters."
                )

            modified_at = datetime.fromtimestamp(
                path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat()

            for unit in units:
                unit["metadata"].update(
                    {
                        "source_file": path.name,
                        "file_extension": extension,
                        "modified_at": modified_at,
                        "character_count": len(unit["text"]),
                    }
                )

            logger.info(
                "Loaded %s with %d text units and %d characters.",
                path.name,
                len(units),
                total_characters,
            )

            return units

        except RAGDocumentLoaderError:
            raise

        except Exception as exc:
            logger.exception("Failed to load RAG document: %s", path.name)
            raise RAGDocumentLoaderError(
                f"Unable to load document '{path.name}'."
            ) from exc

    def _validate_file(self, path: Path) -> None:
        """Validate file existence, format, and size."""

        if not path.exists():
            raise RAGDocumentLoaderError(
                f"Document does not exist: {path}"
            )

        if not path.is_file():
            raise RAGDocumentLoaderError(
                f"Path is not a file: {path}"
            )

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise RAGDocumentLoaderError(
                f"Unsupported file format: {path.suffix}. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        if path.stat().st_size == 0:
            raise RAGDocumentLoaderError("Document file is empty.")

        if path.stat().st_size > self.max_file_size_bytes:
            raise RAGDocumentLoaderError(
                "Document exceeds the maximum allowed file size."
            )

    def _load_pdf(self, path: Path) -> list[dict[str, Any]]:
        """Extract readable PDF pages independently."""

        try:
            reader = PdfReader(str(path), strict=True)

            if reader.is_encrypted:
                raise RAGDocumentLoaderError(
                    "Encrypted PDF documents are not supported."
                )

            units = []

            for page_number, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()

                if not page_text:
                    logger.warning(
                        "Skipping empty PDF page %d in %s.",
                        page_number,
                        path.name,
                    )
                    continue

                units.append(
                    {
                        "text": page_text,
                        "metadata": {
                            "page_number": page_number,
                            "section": None,
                            "row_number": None,
                        },
                    }
                )

            return units

        except RAGDocumentLoaderError:
            raise

        except Exception as exc:
            raise RAGDocumentLoaderError(
                "Unable to read PDF document. "
                "The file may be damaged or unsupported."
            ) from exc

    def _load_docx(self, path: Path) -> list[dict[str, Any]]:
        """Extract DOCX paragraphs and tables grouped by heading."""

        document = WordDocument(str(path))

        units = []
        current_section = "Document content"
        current_parts: list[str] = []

        def flush_section() -> None:
            """Save the current non-empty document section."""

            section_text = "\n".join(current_parts).strip()

            if section_text:
                units.append(
                    {
                        "text": section_text,
                        "metadata": {
                            "page_number": None,
                            "section": current_section,
                            "row_number": None,
                        },
                    }
                )

        for paragraph in document.paragraphs:
            paragraph_text = paragraph.text.strip()

            if not paragraph_text:
                continue

            style_name = (
                paragraph.style.name
                if paragraph.style is not None
                else ""
            )

            if style_name.startswith("Heading"):
                flush_section()
                current_parts.clear()
                current_section = paragraph_text

                # Keep the heading in the searchable document text.
                current_parts.append(paragraph_text)
            else:
                current_parts.append(paragraph_text)

        # Include tables in the document text.
        for table_index, table in enumerate(document.tables, start=1):
            table_lines = []

            for row in table.rows:
                values = [
                    cell.text.strip().replace("\n", " ")
                    for cell in row.cells
                ]

                table_lines.append(" | ".join(values))

            table_text = "\n".join(table_lines).strip()

            if table_text:
                current_parts.append(
                    f"[Table {table_index}]\n{table_text}"
                )

        flush_section()

        return units

    def _load_txt(self, path: Path) -> list[dict[str, Any]]:
        """Extract UTF-8 text."""

        try:
            text = path.read_text(encoding="utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise RAGDocumentLoaderError(
                "TXT document must use UTF-8 encoding."
            ) from exc

        if not text:
            return []

        return [
            {
                "text": text,
                "metadata": {
                    "page_number": None,
                    "section": None,
                    "row_number": None,
                },
            }
        ]

    def _load_csv(self, path: Path) -> list[dict[str, Any]]:
        """Extract CSV records as individually searchable text units."""

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                reader = csv.DictReader(file)

                if not reader.fieldnames:
                    raise RAGDocumentLoaderError(
                        "CSV document must contain a header row."
                    )

                # Normalize headers by removing surrounding whitespace.
                headers = [
                    header.strip() if header else ""
                    for header in reader.fieldnames
                ]

                # Every column must have a non-empty header.
                if any(not header for header in headers):
                    raise RAGDocumentLoaderError(
                        "CSV document contains empty column headers."
                    )

                # Detect duplicates after normalization.
                if len(headers) != len(set(headers)):
                    raise RAGDocumentLoaderError(
                        "CSV document contains duplicate column headers."
                    )

                # Ensure DictReader uses the normalized header names.
                reader.fieldnames = headers

                units = []

                for row_number, row in enumerate(reader, start=1):
                    values = []

                    for header in headers:
                        value = row.get(header)

                        if value is not None and str(value).strip():
                            values.append(
                                f"{header}: {str(value).strip()}"
                            )

                    if not values:
                        continue

                    row_text = "\n".join(values)

                    units.append(
                        {
                            "text": row_text,
                            "metadata": {
                                "page_number": None,
                                "section": "CSV data",
                                "row_number": row_number,
                            },
                        }
                    )

                return units

        except RAGDocumentLoaderError:
            raise

        except (UnicodeDecodeError, csv.Error) as exc:
            raise RAGDocumentLoaderError(
                "Unable to parse CSV document."
            ) from exc