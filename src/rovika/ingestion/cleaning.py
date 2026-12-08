"""Clean customer, product, sales and support data."""

import logging
import pandas as pd

logger = logging.getLogger(__name__)

class DataCleaner:
    """Clean business datasets and standardize their data types."""

    def _remove_duplicates(
        self,
        dataframe: pd.DataFrame,
        key: str,
    ) -> pd.DataFrame:
        """Remove duplicate records using a business key."""
        if key not in dataframe.columns:
            raise ValueError(f"Missing required column: {key}")

        before = len(dataframe)

        dataframe = dataframe.drop_duplicates(
            subset=[key],
            keep="first",
        ).copy()

        removed = before - len(dataframe)

        logger.info(
            "Removed %d duplicate records using %s",
            removed,
            key,
        )

        return dataframe

    def _clean_numeric(
        self,
        dataframe: pd.DataFrame,
        columns: list[str],
        integer_columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Convert numeric columns and fill missing values."""
        integer_columns = integer_columns or []

        for column in columns:
            if column not in dataframe.columns:
                continue

            dataframe[column] = pd.to_numeric(
                dataframe[column],
                errors="coerce",
            )

            if dataframe[column].notna().any():
                fill_value = dataframe[column].median()
            else:
                fill_value = 0

            dataframe[column] = dataframe[column].fillna(
                fill_value
            )

            if column in integer_columns:
                dataframe[column] = (
                    dataframe[column].round().astype("int64")
                )

        return dataframe

    def _clean_dates(
        self,
        dataframe: pd.DataFrame,
        columns: list[str],
    ) -> pd.DataFrame:
        """Convert date columns and fill invalid dates."""
        for column in columns:
            if column not in dataframe.columns:
                continue

            dataframe[column] = pd.to_datetime(
                dataframe[column],
                errors="coerce",
            )

            valid_dates = dataframe[column].dropna()

            if not valid_dates.empty:
                median_date = valid_dates.sort_values().iloc[
                    len(valid_dates) // 2
                ]

                dataframe[column] = dataframe[column].fillna(
                    median_date
                )

        return dataframe

    def _clean_categories(
        self,
        dataframe: pd.DataFrame,
        columns: list[str],
    ) -> pd.DataFrame:
        """Fill missing categorical values with the mode."""
        for column in columns:
            if column not in dataframe.columns:
                continue

            mode_values = dataframe[column].mode(dropna=True)

            fill_value = (
                mode_values.iloc[0]
                if not mode_values.empty
                else "Unknown"
            )

            dataframe[column] = dataframe[column].fillna(
                fill_value
            )

        return dataframe

    def clean_customers(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean customer records."""
        dataframe = self._remove_duplicates(
            dataframe.copy(),
            "customer_id",
        )

        dataframe = self._clean_numeric(
            dataframe,
            [
                "employee_count",
                "monthly_fee",
                "seats_purchased",
                "seats_active",
                "usage_hours_30d",
                "payment_delays_90d",
                "support_tickets_90d",
                "churned",
            ],
            integer_columns=[
                "employee_count",
                "seats_purchased",
                "seats_active",
                "payment_delays_90d",
                "support_tickets_90d",
                "churned",
            ],
        )

        dataframe = self._clean_dates(
            dataframe,
            [
                "signup_date",
                "last_activity_date",
                "renewal_date",
            ],
        )

        dataframe = self._clean_categories(
            dataframe,
            [
                "company_name",
                "industry",
                "region",
                "country",
                "plan_type",
                "contract_type",
            ],
        )

        return dataframe

    def clean_products(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean product records."""
        dataframe = self._remove_duplicates(
            dataframe.copy(),
            "product_id",
        )

        dataframe = self._clean_numeric(
            dataframe,
            ["unit_price"],
        )

        dataframe = self._clean_categories(
            dataframe,
            ["product_name", "category"],
        )

        if "is_active" in dataframe.columns:
            dataframe["is_active"] = (
                dataframe["is_active"].astype("boolean")
            )

        return dataframe

    def clean_sales(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean sales transaction records."""
        dataframe = self._remove_duplicates(
            dataframe.copy(),
            "transaction_id",
        )

        dataframe = self._clean_numeric(
            dataframe,
            [
                "quantity",
                "unit_price",
                "discount_pct",
                "total_amount",
            ],
            integer_columns=["quantity"],
        )

        dataframe = self._clean_dates(
            dataframe,
            ["transaction_date"],
        )

        dataframe = self._clean_categories(
            dataframe,
            [
                "customer_id",
                "product_id",
                "payment_status",
            ],
        )

        return dataframe

    def clean_tickets(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean support ticket records."""
        dataframe = self._remove_duplicates(
            dataframe.copy(),
            "ticket_id",
        )

        dataframe = self._clean_numeric(
            dataframe,
            ["resolution_hours"],
        )

        dataframe = self._clean_dates(
            dataframe,
            ["created_at"],
        )

        dataframe = self._clean_categories(
            dataframe,
            [
                "customer_id",
                "subject",
                "description",
                "category",
                "priority",
                "sentiment",
                "intent",
                "status",
            ],
        )

        return dataframe