"""Clean raw business datasets and save processed files."""

import logging
from pathlib import Path
from rovika.ingestion.loaders import DataIngestion
from rovika.ingestion.cleaning import DataCleaner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    loader = DataIngestion()
    cleaner = DataCleaner()

    datasets = {
        "customers": "customers.csv",
        "products": "products.csv",
        "sales": "sales_transactions.xlsx",
        "tickets": "support_tickets.json",
    }

    raw_data = {}

    for name, filename in datasets.items():
        raw_data[name] = loader.load_file(RAW_DIR / filename)

    cleaned_data = {
        "customers": cleaner.clean_customers(raw_data["customers"]),
        "products": cleaner.clean_products(raw_data["products"]),
        "sales": cleaner.clean_sales(raw_data["sales"]),
        "tickets": cleaner.clean_tickets(raw_data["tickets"]),
    }

    cleaned_data["customers"].to_csv(
        PROCESSED_DIR / "customers.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    cleaned_data["products"].to_csv(
        PROCESSED_DIR / "products.csv",
        index=False,
    )

    cleaned_data["sales"].to_excel(
        PROCESSED_DIR / "sales_transactions.xlsx",
        index=False,
        sheet_name="Transactions",
    )

    cleaned_data["tickets"].to_json(
        PROCESSED_DIR / "support_tickets.json",
        orient="records",
        indent=4,
        date_format="iso",
    )

    print("\nDATA CLEANING SUMMARY")
    print("=" * 55)

    for name, dataframe in cleaned_data.items():
        print(f"\n{name.upper()}")
        print(f"Rows after cleaning: {len(dataframe)}")
        print(f"Duplicate records: {dataframe.duplicated().sum()}")
        print(f"Missing values: {dataframe.isna().sum().sum()}")

    print("\nProcessed files saved successfully.")
    print(f"Location: {PROCESSED_DIR}")

if __name__ == "__main__":
    main()