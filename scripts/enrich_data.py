"""Enrich customer data using the World Bank API."""

import logging
from pathlib import Path
import pandas as pd
from rovika.ingestion.enrichment import CountryEnricher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

def main() -> None:
    input_file = PROCESSED_DIR / "customers.csv"
    output_file = PROCESSED_DIR / "customers_enriched.csv"

    customers = pd.read_csv(input_file)

    enricher = CountryEnricher(timeout=10)

    try:
        enriched_customers = enricher.enrich_customers(customers)
    finally:
        enricher.close()

    enriched_customers.to_csv(output_file, index=False)

    print("\nCUSTOMER ENRICHMENT COMPLETED")
    print("=" * 45)
    print(f"Original records: {len(customers)}")
    print(f"Enriched records: {len(enriched_customers)}")
    print(
        "Additional columns:",
        len(enriched_customers.columns) - len(customers.columns),
    )

    print("\nCountry details:")

    display_columns = [
        "country",
        "capital",
        "country_region",
        "country_income_level",
        "country_lending_type",
        "country_latitude",
        "country_longitude",
    ]

    print(
        enriched_customers[display_columns]
        .drop_duplicates()
        .to_string(index=False)
    )

    print(f"\nSaved to: {output_file}")

if __name__ == "__main__":
    main()