"""Verify CSV, Excel and JSON data ingestion."""

import logging
from pathlib import Path
from rovika.ingestion.loaders import DataIngestion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)

def main() -> None:
    loader = DataIngestion()

    datasets = {
        "customers": "customers.csv",
        "products": "products.csv",
        "sales": "sales_transactions.xlsx",
        "tickets": "support_tickets.json",
    }

    for name, filename in datasets.items():
        file_path = RAW_DATA_DIR / filename
        dataframe = loader.load_file(file_path)

        print(f"\n{name.upper()}")
        print("-" * 40)
        print(f"Rows: {len(dataframe)}")
        print(f"Columns: {len(dataframe.columns)}")
        print(f"Column names: {list(dataframe.columns)}")

if __name__ == "__main__":
    main()