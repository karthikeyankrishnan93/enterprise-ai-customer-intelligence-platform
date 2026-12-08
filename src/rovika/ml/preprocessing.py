from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_CUTOFF_DATE = pd.Timestamp("2026-10-31")


CUSTOMER_NUMERIC_FEATURES = [
    "employee_count",
    "monthly_fee",
    "seats_purchased",
    "seats_active",
    "usage_hours_30d",
]

CUSTOMER_CATEGORICAL_FEATURES = [
    "industry",
    "region",
    "country",
    "plan_type",
    "contract_type",
]

CHURN_NUMERIC_FEATURES = CUSTOMER_NUMERIC_FEATURES + [
    "payment_delays_90d",
    "support_tickets_90d",
    "inactivity_days",
]

REVENUE_NUMERIC_FEATURES = CUSTOMER_NUMERIC_FEATURES + [
    "customer_tenure_days",
]

CHURN_CATEGORICAL_FEATURES = CUSTOMER_CATEGORICAL_FEATURES
REVENUE_CATEGORICAL_FEATURES = CUSTOMER_CATEGORICAL_FEATURES


def _validate_columns(
    dataframe: pd.DataFrame,
    required_columns: Sequence[str],
    dataset_name: str,
) -> None:
    """Validate that the required columns exist."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            f"{dataset_name} must be a pandas DataFrame."
        )

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{missing_columns}"
        )


def _prepare_customer_features(
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Create common customer features without using target information."""

    required_columns = (
        CUSTOMER_NUMERIC_FEATURES
        + CUSTOMER_CATEGORICAL_FEATURES
        + ["signup_date", "last_activity_date"]
    )

    _validate_columns(
        customers,
        required_columns,
        "Customer dataset",
    )

    dataframe = customers.copy()

    dataframe["signup_date"] = pd.to_datetime(
        dataframe["signup_date"],
        errors="coerce",
    )

    dataframe["last_activity_date"] = pd.to_datetime(
        dataframe["last_activity_date"],
        errors="coerce",
    )

    for column in CUSTOMER_NUMERIC_FEATURES:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

    for column in CUSTOMER_CATEGORICAL_FEATURES:
        values = dataframe[column].astype(object)

        values = values.where(
            pd.notna(values),
            np.nan,
        )

        values = values.apply(
            lambda value: (
                value.strip()
                if isinstance(value, str)
                else value
            )
        )

        dataframe[column] = values.replace("", np.nan)

    dataframe["customer_tenure_days"] = (
        DATA_CUTOFF_DATE - dataframe["signup_date"]
    ).dt.days

    dataframe["inactivity_days"] = (
        DATA_CUTOFF_DATE - dataframe["last_activity_date"]
    ).dt.days

    return dataframe


def prepare_churn_dataset(
    customers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Prepare customer features and churn target."""

    _validate_columns(
        customers,
        ["churned"],
        "Customer dataset",
    )

    dataframe = _prepare_customer_features(customers)

    target = pd.to_numeric(
        dataframe["churned"],
        errors="coerce",
    )

    if target.isna().any():
        raise ValueError(
            "Churn target contains missing or invalid values."
        )

    unique_targets = set(target.unique())

    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            "Churn target must contain only 0 and 1."
        )

    feature_columns = (
        CHURN_NUMERIC_FEATURES
        + CHURN_CATEGORICAL_FEATURES
    )

    X = dataframe[feature_columns].copy()
    y = target.astype(int).rename("churned")

    return (
        X,
        y,
        CHURN_NUMERIC_FEATURES.copy(),
        CHURN_CATEGORICAL_FEATURES.copy(),
    )


def prepare_revenue_dataset(
    customers: pd.DataFrame,
    customer_sales: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Prepare customer-level revenue prediction data."""

    _validate_columns(
        customers,
        ["customer_id"],
        "Customer dataset",
    )

    _validate_columns(
        customer_sales,
        ["customer_id", "total_revenue"],
        "Customer sales dataset",
    )

    if customers["customer_id"].duplicated().any():
        raise ValueError(
            "Customer dataset contains duplicate customer IDs."
        )

    if customer_sales["customer_id"].duplicated().any():
        raise ValueError(
            "Customer sales dataset contains duplicate customer IDs."
        )

    customer_features = _prepare_customer_features(customers)

    revenue_data = customer_features.merge(
        customer_sales[["customer_id", "total_revenue"]],
        on="customer_id",
        how="left",
        validate="one_to_one",
    )

    revenue_data["total_revenue"] = pd.to_numeric(
        revenue_data["total_revenue"],
        errors="coerce",
    ).fillna(0)

    if not np.isfinite(revenue_data["total_revenue"]).all():
        raise ValueError(
            "Revenue target contains invalid numerical values."
        )

    feature_columns = (
        REVENUE_NUMERIC_FEATURES
        + REVENUE_CATEGORICAL_FEATURES
    )

    X = revenue_data[feature_columns].copy()
    y = revenue_data["total_revenue"].astype(float).rename(
        "total_revenue"
    )

    return (
        X,
        y,
        REVENUE_NUMERIC_FEATURES.copy(),
        REVENUE_CATEGORICAL_FEATURES.copy(),
    )


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> ColumnTransformer:
    """Build a preprocessing pipeline for numerical and categorical data."""

    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)

    if not numeric_features and not categorical_features:
        raise ValueError(
            "At least one numerical or categorical feature is required."
        )

    all_features = numeric_features + categorical_features

    if len(all_features) != len(set(all_features)):
        raise ValueError(
            "Feature names must not appear in both feature groups."
        )

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )

        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )