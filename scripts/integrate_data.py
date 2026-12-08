"""Integrate customer, sales and product datasets."""

import logging
from pathlib import Path
import pandas as pd
from rovika.ingestion.joins import DataIntegrator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

def main() -> None:
    customers = pd.read_csv(PROCESSED_DIR / "customers.csv")
    sales = pd.read_excel(
        PROCESSED_DIR / "sales_transactions.xlsx"
    )
    products = pd.read_csv(PROCESSED_DIR / "products.csv")

    integrator = DataIntegrator()

    inner_join = integrator.join_customers_sales(
        customers,
        sales,
        how="inner",
    )

    left_join = integrator.join_customers_sales(
        customers,
        sales,
        how="left",
    )

    outer_join = integrator.join_customers_sales(
        customers,
        sales,
        how="outer",
    )

    sales_products = integrator.join_sales_products(
        sales,
        products,
        how="inner",
    )

    customer_summary = integrator.aggregate_sales_by_customer(
        sales
    )

    outputs = {
        "inner_customer_sales.csv": inner_join,
        "left_customer_sales.csv": left_join,
        "outer_customer_sales.csv": outer_join,
        "sales_product_details.csv": sales_products,
        "customer_sales_summary.csv": customer_summary,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(
            PROCESSED_DIR / filename,
            index=False,
        )

        logger.info(
            "Saved %s with %d rows",
            filename,
            len(dataframe),
        )

    assert left_join["customer_id"].nunique() == len(customers)

    assert outer_join["customer_id"].nunique() == len(customers)

    assert sales_products["product_id"].notna().all()

    assert len(customer_summary) == sales["customer_id"].nunique()

    assert round(customer_summary["total_revenue"].sum(), 2) == round(
        sales["total_amount"].sum(), 2
    )

    print("\nJOIN RESULTS")
    print("=" * 45)
    print(f"Inner join rows: {len(inner_join)}")
    print(f"Left join rows: {len(left_join)}")
    print(f"Outer join rows: {len(outer_join)}")
    print(f"Sales-product join rows: {len(sales_products)}")

    print("\nCUSTOMER SALES AGGREGATION")
    print("=" * 45)
    print(f"Customers with sales: {len(customer_summary)}")
    print(
        "Total revenue: "
        f"{customer_summary['total_revenue'].sum():,.2f}"
    )
    print(
        "Total transactions: "
        f"{customer_summary['transaction_count'].sum()}"
    )

    print("\nAll join and aggregation checks passed.")

if __name__ == "__main__":
    main()