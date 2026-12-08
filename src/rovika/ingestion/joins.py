"""Join business datasets and calculate sales aggregates."""

import pandas as pd

class DataIntegrator:
    """Integrate customer, sales and product data."""

    VALID_JOIN_TYPES = {"inner", "left", "outer"}

    @staticmethod
    def _validate_join_type(how: str) -> None:
        if how not in DataIntegrator.VALID_JOIN_TYPES:
            raise ValueError(
                f"Unsupported join type: {how}"
            )

    def join_customers_sales(
        self,
        customers: pd.DataFrame,
        sales: pd.DataFrame,
        how: str = "inner",
    ) -> pd.DataFrame:
        """Join customer records with sales transactions."""
        self._validate_join_type(how)

        return customers.merge(
            sales,
            on="customer_id",
            how=how,
            validate="one_to_many",
            sort=False,
        )

    def join_sales_products(
        self,
        sales: pd.DataFrame,
        products: pd.DataFrame,
        how: str = "inner",
    ) -> pd.DataFrame:
        """Join sales transactions with product details."""
        self._validate_join_type(how)

        return sales.merge(
            products,
            on="product_id",
            how=how,
            validate="many_to_one",
            sort=False,
        )

    def aggregate_sales_by_customer(
        self,
        sales: pd.DataFrame,
    ) -> pd.DataFrame:
        """Calculate customer-level sales metrics."""
        required_columns = {
            "customer_id",
            "transaction_id",
            "quantity",
            "total_amount",
        }

        missing_columns = required_columns - set(sales.columns)

        if missing_columns:
            raise ValueError(
                f"Missing sales columns: {sorted(missing_columns)}"
            )

        return (
            sales.groupby("customer_id")
            .agg(
                transaction_count=("transaction_id", "nunique"),
                total_quantity=("quantity", "sum"),
                total_revenue=("total_amount", "sum"),
                average_transaction_value=("total_amount", "mean"),
            )
            .reset_index()
            .round(
                {
                    "total_revenue": 2,
                    "average_transaction_value": 2,
                }
            )
        )