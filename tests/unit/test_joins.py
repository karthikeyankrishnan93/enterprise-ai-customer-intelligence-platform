"""Unit tests for business data integration."""

import pandas as pd
import pytest
from rovika.ingestion.joins import DataIntegrator

@pytest.fixture
def integrator():
    return DataIntegrator()

@pytest.fixture
def customers():
    return pd.DataFrame({
        "customer_id": [1, 2, 3],
        "company_name": ["Alpha", "Beta", "Gamma"],
    })

@pytest.fixture
def sales():
    return pd.DataFrame({
        "transaction_id": [101, 102, 103],
        "customer_id": [1, 1, 2],
        "product_id": [10, 20, 10],
        "quantity": [2, 3, 1],
        "total_amount": [200.0, 300.0, 150.0],
    })

@pytest.fixture
def products():
    return pd.DataFrame({
        "product_id": [10, 20],
        "product_name": ["CRM", "Analytics"],
        "category": ["Software", "Software"],
    })

def test_customer_sales_inner_join(
    integrator, customers, sales
):
    result = integrator.join_customers_sales(
        customers, sales, how="inner"
    )

    assert len(result) == 3
    assert result["customer_id"].nunique() == 2
    assert "company_name" in result.columns
    assert "transaction_id" in result.columns

def test_customer_sales_left_join(
    integrator, customers, sales
):
    result = integrator.join_customers_sales(
        customers, sales, how="left"
    )

    assert len(result) == 4
    assert 3 in result["customer_id"].values
    assert result.loc[
        result["customer_id"] == 3, "transaction_id"
    ].isna().all()

def test_customer_sales_outer_join(
    integrator, customers, sales
):
    result = integrator.join_customers_sales(
        customers, sales, how="outer"
    )

    assert len(result) == 4
    assert set(result["customer_id"]) == {1, 2, 3}

def test_customer_sales_default_join(
    integrator, customers, sales
):
    result = integrator.join_customers_sales(
        customers, sales
    )

    assert len(result) == 3

def test_sales_products_inner_join(
    integrator, sales, products
):
    result = integrator.join_sales_products(
        sales, products, how="inner"
    )

    assert len(result) == 3
    assert "product_name" in result.columns
    assert result["product_name"].notna().all()

def test_sales_products_left_join(
    integrator, sales, products
):
    result = integrator.join_sales_products(
        sales, products, how="left"
    )

    assert len(result) == 3
    assert result["product_name"].notna().all()

def test_sales_products_outer_join(
    integrator, sales, products
):
    result = integrator.join_sales_products(
        sales, products, how="outer"
    )

    assert len(result) == 3

def test_invalid_customer_sales_join_type(
    integrator, customers, sales
):
    with pytest.raises(
        ValueError,
        match="Unsupported join type",
    ):
        integrator.join_customers_sales(
            customers, sales, how="cross"
        )

def test_invalid_sales_products_join_type(
    integrator, sales, products
):
    with pytest.raises(
        ValueError,
        match="Unsupported join type",
    ):
        integrator.join_sales_products(
            sales, products, how="right"
        )

def test_customer_sales_rejects_duplicate_customer_keys(
    integrator, sales
):
    duplicate_customers = pd.DataFrame({
        "customer_id": [1, 1],
        "company_name": ["Alpha", "Alpha duplicate"],
    })

    with pytest.raises(pd.errors.MergeError):
        integrator.join_customers_sales(
            duplicate_customers, sales
        )

def test_sales_products_rejects_duplicate_product_keys(
    integrator, sales
):
    duplicate_products = pd.DataFrame({
        "product_id": [10, 10],
        "product_name": ["CRM", "CRM duplicate"],
    })

    with pytest.raises(pd.errors.MergeError):
        integrator.join_sales_products(
            sales, duplicate_products
        )

def test_aggregate_sales_by_customer(
    integrator, sales
):
    result = integrator.aggregate_sales_by_customer(sales)

    customer_one = result.loc[
        result["customer_id"] == 1
    ].iloc[0]

    assert customer_one["transaction_count"] == 2
    assert customer_one["total_quantity"] == 5
    assert customer_one["total_revenue"] == 500.0
    assert customer_one["average_transaction_value"] == 250.0

def test_aggregate_sales_returns_all_customers(
    integrator, sales
):
    result = integrator.aggregate_sales_by_customer(sales)

    assert len(result) == 2
    assert set(result["customer_id"]) == {1, 2}

def test_aggregate_sales_missing_columns(integrator):
    invalid_sales = pd.DataFrame({
        "customer_id": [1],
        "transaction_id": [101],
    })

    with pytest.raises(
        ValueError,
        match="Missing sales columns",
    ):
        integrator.aggregate_sales_by_customer(invalid_sales)

def test_aggregate_sales_empty_dataframe(integrator):
    empty_sales = pd.DataFrame({
        "customer_id": pd.Series(dtype="int64"),
        "transaction_id": pd.Series(dtype="int64"),
        "quantity": pd.Series(dtype="int64"),
        "total_amount": pd.Series(dtype="float64"),
    })

    result = integrator.aggregate_sales_by_customer(
        empty_sales
    )

    assert result.empty
    assert "total_revenue" in result.columns