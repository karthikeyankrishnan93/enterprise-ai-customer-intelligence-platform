import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from rovika.ml.preprocessing import (
    build_preprocessor,
    prepare_churn_dataset,
    prepare_revenue_dataset,
)

@pytest.fixture
def customer_data():
    return pd.DataFrame({
        "customer_id": ["C001", "C002", "C003", "C004", "C005", "C006"],
        "industry": ["IT", "Retail", "Finance", "IT", "Retail", "Finance"],
        "region": ["South", "North", "West", "South", "North", "West"],
        "country": ["India"] * 6,
        "signup_date": [
            "2024-01-01",
            "2024-03-15",
            "2025-01-10",
            "2024-06-01",
            "2025-04-01",
            "2024-09-01",
        ],
        "plan_type": ["Premium", "Basic", "Standard", "Premium", "Basic", "Standard"],
        "contract_type": ["Annual", "Monthly", "Annual", "Monthly", "Annual", "Monthly"],
        "employee_count": [100, 250, 500, 120, 300, 450],
        "monthly_fee": [999, 299, 599, 999, 299, 599],
        "seats_purchased": [100, 50, 80, 120, 40, 90],
        "seats_active": [80, 35, 60, 100, 30, 70],
        "usage_hours_30d": [120.5, 35.2, 75.0, 110.0, 20.0, 65.0],
        "payment_delays_90d": [0, 4, 1, 0, 5, 2],
        "support_tickets_90d": [1, 5, 2, 1, 6, 3],
        "last_activity_date": [
            "2026-10-25",
            "2026-09-10",
            "2026-10-01",
            "2026-10-20",
            "2026-08-15",
            "2026-09-25",
        ],
        "renewal_date": ["2027-01-01"] * 6,
        "churned": [0, 1, 0, 0, 1, 0],
    })

@pytest.fixture
def sales_summary():
    return pd.DataFrame({
        "customer_id": ["C001", "C002", "C003", "C004", "C005"],
        "transaction_count": [10, 5, 8, 12, 3],
        "total_quantity": [100, 30, 70, 120, 20],
        "total_revenue": [15000.0, 4000.0, 9000.0, 18000.0, 2500.0],
        "average_transaction_value": [1500.0, 800.0, 1125.0, 1500.0, 833.33],
    })

def test_prepare_churn_dataset_returns_features_and_target(customer_data):
    X, y, numeric_features, categorical_features = (
        prepare_churn_dataset(customer_data)
    )

    assert len(X) == len(customer_data)
    assert len(y) == len(customer_data)
    assert y.name == "churned"
    assert set(y.unique()).issubset({0, 1})
    assert "inactivity_days" in X.columns
    assert "churned" not in X.columns
    assert "last_activity_date" not in X.columns
    assert "renewal_date" not in X.columns
    assert "payment_delays_90d" in numeric_features
    assert "plan_type" in categorical_features

def test_prepare_churn_dataset_rejects_invalid_target(customer_data):
    customer_data.loc[0, "churned"] = 2

    with pytest.raises(ValueError, match="only 0 and 1"):
        prepare_churn_dataset(customer_data)

def test_prepare_churn_dataset_rejects_missing_target(customer_data):
    customer_data.loc[0, "churned"] = np.nan

    with pytest.raises(ValueError, match="missing or invalid"):
        prepare_churn_dataset(customer_data)

def test_prepare_revenue_dataset_returns_customer_level_data(
    customer_data,
    sales_summary,
):
    X, y, numeric_features, categorical_features = (
        prepare_revenue_dataset(customer_data, sales_summary)
    )

    assert len(X) == len(customer_data)
    assert len(y) == len(customer_data)
    assert y.name == "total_revenue"
    assert "total_revenue" not in X.columns
    assert "transaction_count" not in X.columns
    assert "total_quantity" not in X.columns
    assert "average_transaction_value" not in X.columns
    assert "customer_tenure_days" in X.columns
    assert "customer_tenure_days" in numeric_features
    assert "plan_type" in categorical_features

def test_prepare_revenue_dataset_assigns_zero_to_customers_without_sales(
    customer_data,
    sales_summary,
):
    X, y, _, _ = prepare_revenue_dataset(
        customer_data,
        sales_summary,
    )

    assert len(X) == 6
    assert y.iloc[5] == 0.0

def test_prepare_revenue_dataset_rejects_duplicate_customer_ids(
    customer_data,
    sales_summary,
):
    duplicate_customers = pd.concat(
        [customer_data, customer_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate customer IDs"):
        prepare_revenue_dataset(
            duplicate_customers,
            sales_summary,
        )

def test_preprocessor_handles_missing_values_and_unseen_categories(
    customer_data,
):
    X, _, numeric_features, categorical_features = (
        prepare_churn_dataset(customer_data)
    )

    X.loc[0, "monthly_fee"] = np.nan
    X.loc[1, "industry"] = None

    X_train, X_test = train_test_split(
        X,
        test_size=0.33,
        random_state=42,
    )

    X_test = X_test.copy()
    X_test.loc[X_test.index[0], "industry"] = "New Industry"

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features,
                    categorical_features,
                ),
            )
        ]
    )

    transformed_train = pipeline.fit_transform(X_train)
    transformed_test = pipeline.transform(X_test)

    assert transformed_train.shape[0] == len(X_train)
    assert transformed_test.shape[0] == len(X_test)
    assert transformed_train.shape[1] == transformed_test.shape[1]
    assert np.isfinite(transformed_train).all()
    assert np.isfinite(transformed_test).all()

def test_preprocessor_rejects_empty_feature_groups():
    with pytest.raises(ValueError, match="At least one"):
        build_preprocessor([], [])

def test_preprocessor_rejects_duplicate_feature_names():
    with pytest.raises(ValueError, match="must not appear"):
        build_preprocessor(
            ["monthly_fee"],
            ["monthly_fee"],
        )