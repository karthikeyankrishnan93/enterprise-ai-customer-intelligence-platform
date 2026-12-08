"""Load CSV, Excel and JSON business datasets."""

import json
import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

class DataIngestion:
    """Load supported business data files into DataFrames."""

    SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".json"}

    def load_csv(self, file_path: str | Path) -> pd.DataFrame:
        """Load a CSV file."""
        path = self._validate_file(file_path)

        logger.info("Loading CSV file: %s", path.name)

        try:
            return pd.read_csv(path)
        except Exception:
            logger.exception("Failed to load CSV file: %s", path)
            raise

    def load_excel(
        self,
        file_path: str | Path,
        sheet_name: str | int = 0,
    ) -> pd.DataFrame:
        """Load an Excel worksheet."""
        path = self._validate_file(file_path)

        logger.info("Loading Excel file: %s", path.name)

        try:
            return pd.read_excel(path, sheet_name=sheet_name)
        except Exception:
            logger.exception("Failed to load Excel file: %s", path)
            raise

    def load_json(self, file_path: str | Path) -> pd.DataFrame:
        """Load JSON records into a DataFrame."""
        path = self._validate_file(file_path)

        logger.info("Loading JSON file: %s", path.name)

        try:
            with path.open("r", encoding="utf-8") as file:
                records = json.load(file)

            if isinstance(records, list):
                return pd.DataFrame(records)

            if isinstance(records, dict):
                if isinstance(records.get("records"), list):
                    return pd.DataFrame(records["records"])

                return pd.DataFrame([records])

            raise ValueError(
                "JSON must contain an object or a list of records."
            )

        except Exception:
            logger.exception("Failed to load JSON file: %s", path)
            raise

    def load_file(
        self,
        file_path: str | Path,
        sheet_name: str | int = 0,
    ) -> pd.DataFrame:
        """Load a file based on its extension."""
        path = self._validate_file(file_path)
        extension = path.suffix.lower()

        if extension == ".csv":
            return self.load_csv(path)

        if extension in {".xlsx", ".xls"}:
            return self.load_excel(path, sheet_name)

        if extension == ".json":
            return self.load_json(path)

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    @staticmethod
    def _validate_file(file_path: str | Path) -> Path:
        """Validate the input file path."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Path is not a file: {path}"
            )

        if path.suffix.lower() not in DataIngestion.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: {path.suffix}"
            )

        return path