"""Unit tests for business data cleaning."""

import pandas as pd
import pytest
from rovika.ingestion.cleaning import DataCleaner

@pytest.fixture
def cleaner():
    return DataCleaner()

def test_clean_customers_removes_duplicates(cleaner):
    data = pd.DataFrame({
        "customer_id": [1, 1, 2],
        "employee_count": [10, 10, 20],
        "monthly_fee": [1000, 1000, 2000],
        "industry": ["IT", "IT", "Finance"],
        "signup_date": ["2025-01-01", "2025-01-01", "2025-02-01"],
    })

    result = cleaner.clean_customers(data)

    assert len(result) == 2
    assert result["customer_id"].is_unique

def test_clean_customers_handles_missing_values(cleaner):
    data = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "employee_count": ["10", "unknown", "30"],
        "monthly_fee": [1000, None, 3000],
        "industry": ["IT", None, "Finance"],
        "signup_date": [
            "2025-01-01",
            "invalid-date",
            "2025-03-01",
        ],
    })

    result = cleaner.clean_customers(data)

    assert result["employee_count"].isna().sum() == 0
    assert result["monthly_fee"].isna().sum() == 0
    assert result["industry"].isna().sum() == 0
    assert result["signup_date"].isna().sum() == 0
    assert pd.api.types.is_integer_dtype(
        result["employee_count"]
    )

def test_clean_products_removes_duplicates(cleaner):
    data = pd.DataFrame({
        "product_id": [101, 101, 102],
        "product_name": ["CRM", "CRM", "Analytics"],
        "category": ["Software", "Software", "Software"],
        "unit_price": [1000, 1000, 2000],
        "is_active": [True, True, False],
    })

    result = cleaner.clean_products(data)

    assert len(result) == 2
    assert result["product_id"].is_unique
    assert str(result["is_active"].dtype) == "boolean"

def test_clean_sales_converts_numeric_values(cleaner):
    data = pd.DataFrame({
        "transaction_id": [1, 2, 3],
        "quantity": ["2", "invalid", "4"],
        "unit_price": [100, 200, 300],
        "discount_pct": [10, None, 5],
        "total_amount": [180, 400, 1140],
        "transaction_date": [
            "2025-01-01",
            "invalid-date",
            "2025-03-01",
        ],
        "customer_id": [1, 2, 3],
        "product_id": [101, 102, 103],
        "payment_status": ["Paid", "Pending", "Paid"],
    })

    result = cleaner.clean_sales(data)

    assert len(result) == 3
    assert result["quantity"].isna().sum() == 0
    assert result["quantity"].dtype == "int64"
    assert result["discount_pct"].isna().sum() == 0
    assert result["transaction_date"].isna().sum() == 0

def test_clean_tickets_removes_duplicates(cleaner):
    data = pd.DataFrame({
        "ticket_id": [1, 1, 2],
        "customer_id": [101, 101, 102],
        "subject": ["Login issue", "Login issue", None],
        "description": [
            "Cannot login",
            "Cannot login",
            "Payment failed",
        ],
        "category": ["Technical", "Technical", "Billing"],
        "priority": ["High", "High", "Low"],
        "sentiment": ["Negative", "Negative", "Neutral"],
        "intent": ["Complaint", "Complaint", "Question"],
        "status": ["Open", "Open", "Closed"],
        "resolution_hours": [5.5, 5.5, None],
        "created_at": [
            "2025-01-01",
            "2025-01-01",
            "2025-01-03",
        ],
    })

    result = cleaner.clean_tickets(data)

    assert len(result) == 2
    assert result["ticket_id"].is_unique
    assert result["subject"].isna().sum() == 0
    assert result["resolution_hours"].isna().sum() == 0

def test_clean_numeric_invalid_values_use_median(cleaner):
    data = pd.DataFrame({
        "value": [10, "invalid", 30],
    })

    result = cleaner._clean_numeric(
        data.copy(),
        ["value"],
    )

    assert result["value"].tolist() == [10, 20, 30]

def test_clean_numeric_all_missing_values_use_zero(cleaner):
    data = pd.DataFrame({
        "value": [None, "invalid", None],
    })

    result = cleaner._clean_numeric(
        data.copy(),
        ["value"],
    )

    assert result["value"].tolist() == [0, 0, 0]

def test_clean_dates_handles_invalid_dates(cleaner):
    data = pd.DataFrame({
        "created_at": [
            "2025-01-01",
            "invalid-date",
            "2025-03-01",
        ],
    })

    result = cleaner._clean_dates(
        data.copy(),
        ["created_at"],
    )

    assert result["created_at"].isna().sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(
        result["created_at"]
    )

def test_clean_categories_fills_missing_values(cleaner):
    data = pd.DataFrame({
        "industry": ["IT", None, "IT", "Finance"],
    })

    result = cleaner._clean_categories(
        data.copy(),
        ["industry"],
    )

    assert result["industry"].isna().sum() == 0
    assert result.loc[1, "industry"] == "IT"

def test_clean_categories_all_missing_uses_unknown(cleaner):
    data = pd.DataFrame({
        "industry": [None, None],
    })

    result = cleaner._clean_categories(
        data.copy(),
        ["industry"],
    )

    assert result["industry"].tolist() == [
        "Unknown",
        "Unknown",
    ]

def test_duplicate_removal_requires_business_key(cleaner):
    data = pd.DataFrame({
        "name": ["Arun", "Priya"],
    })

    with pytest.raises(
        ValueError,
        match="Missing required column",
    ):
        cleaner._remove_duplicates(data, "customer_id")

def test_cleaning_does_not_modify_original_dataframe(cleaner):
    original = pd.DataFrame({
        "customer_id": [1, 1],
        "employee_count": [10, 10],
        "monthly_fee": [1000, 1000],
        "industry": ["IT", "IT"],
        "signup_date": ["2025-01-01", "2025-01-01"],
    })

    original_copy = original.copy(deep=True)

    cleaner.clean_customers(original)

    pd.testing.assert_frame_equal(original, original_copy)