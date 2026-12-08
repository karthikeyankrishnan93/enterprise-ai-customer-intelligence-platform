"""Revenue prediction model training and evaluation."""

import json
import logging
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rovika.ml.preprocessing import (
    build_preprocessor,
    prepare_revenue_dataset,
)

logger = logging.getLogger(__name__)

RANDOM_STATE = 42

def _get_feature_groups(
    features: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature columns."""

    numeric_features = features.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_features = features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    if not numeric_features and not categorical_features:
        raise ValueError("No supported feature columns were found.")

    return numeric_features, categorical_features

def _build_pipeline(
    features: pd.DataFrame,
    estimator: Any,
) -> TransformedTargetRegressor:
    """Build a preprocessing and regression pipeline."""

    numeric_features, categorical_features = _get_feature_groups(
        features
    )

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )

    return TransformedTargetRegressor(
        regressor=pipeline,
        transformer=StandardScaler(),
    )

def _calculate_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate regression evaluation metrics."""

    return {
        "mae": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "r2": float(
            r2_score(actual, predicted)
        ),
    }

def train_revenue_models(
    features: pd.DataFrame,
    target: pd.Series,
    artifact_dir: str | Path = "artifacts/ml",
    report_dir: str | Path = "reports/ml",
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """
    Train and compare Linear Regression, Ridge and Lasso.

    Feature preprocessing and target scaling are fitted within
    each training fold to prevent data leakage.
    """

    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")

    if not isinstance(target, (pd.Series, pd.DataFrame)):
        raise TypeError("target must be a pandas Series or DataFrame.")

    if isinstance(target, pd.DataFrame):
        if target.shape[1] != 1:
            raise ValueError(
                "Target must contain exactly one column."
            )
        target = target.iloc[:, 0]

    if features.empty:
        raise ValueError("Feature dataset is empty.")

    if len(features) != len(target):
        raise ValueError(
            "Features and target have different row counts."
        )

    if features.columns.duplicated().any():
        raise ValueError(
            "Duplicate feature column names are not allowed."
        )

    if target.isna().any():
        raise ValueError("Target contains missing values.")

    target = pd.to_numeric(target, errors="coerce")

    if target.isna().any():
        raise ValueError(
            "Target contains non-numeric values."
        )

    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError(
            "Target contains infinite values."
        )

    if len(features) < max(cv_splits, 5):
        raise ValueError(
            "Not enough rows for the requested cross-validation."
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if cv_splits < 2:
        raise ValueError(
            "cv_splits must be at least 2."
        )

    features = features.reset_index(drop=True).copy()
    target = target.reset_index(drop=True).astype(float)

    artifact_path = Path(artifact_dir)
    report_path = Path(report_dir)

    artifact_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(
            alpha=0.01,
            max_iter=100000,
            tol=1e-4,
        ),
    }

    cross_validation = KFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    results: dict[str, Any] = {}
    trained_pipelines: dict[str, Any] = {}

    for model_name, estimator in models.items():
        logger.info(
            "Training and evaluating %s",
            model_name,
        )

        model = _build_pipeline(
            X_train,
            estimator,
        )

        cv_results = cross_validate(
            estimator=model,
            X=X_train,
            y=y_train,
            cv=cross_validation,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(X_test)

        holdout_metrics = _calculate_metrics(
            y_test,
            predictions,
        )

        results[model_name] = {
            "cross_validation": {
                "rmse_mean": float(
                    -cv_results["test_rmse"].mean()
                ),
                "rmse_std": float(
                    cv_results["test_rmse"].std()
                ),
                "mae_mean": float(
                    -cv_results["test_mae"].mean()
                ),
                "r2_mean": float(
                    cv_results["test_r2"].mean()
                ),
            },
            "holdout": holdout_metrics,
        }

        trained_pipelines[model_name] = model

        logger.info(
            "%s | CV RMSE: %.2f | Test RMSE: %.2f | Test R2: %.4f",
            model_name,
            results[model_name]["cross_validation"]["rmse_mean"],
            holdout_metrics["rmse"],
            holdout_metrics["r2"],
        )

    best_model_name = min(
        results,
        key=lambda name: (
            results[name]["cross_validation"]["rmse_mean"]
        ),
    )

    best_model = trained_pipelines[best_model_name]

    model_file = (
        artifact_path / "revenue_model.joblib"
    )

    metrics_file = (
        report_path / "revenue_model_metrics.json"
    )

    joblib.dump(
        best_model,
        model_file,
    )

    report = {
        "experiment": "Customer Revenue Prediction",
        "target": "total_revenue",
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "cross_validation_folds": cv_splits,
        "random_state": random_state,
        "target_scaling": "StandardScaler inside TransformedTargetRegressor",
        "selection_metric": "cross_validation_rmse",
        "best_model": best_model_name,
        "model_comparison": results,
        "saved_model": str(model_file),
    }

    with metrics_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    logger.info(
        "Best revenue model: %s",
        best_model_name,
    )

    logger.info(
        "Saved model: %s",
        model_file,
    )

    logger.info(
        "Saved metrics: %s",
        metrics_file,
    )

    return report

def run_revenue_experiment(
    customers_path: str | Path = "data/processed/customers.csv",
    sales_summary_path: str | Path = (
        "data/processed/customer_sales_summary.csv"
    ),
    artifact_dir: str | Path = "artifacts/ml",
    report_dir: str | Path = "reports/ml",
) -> dict[str, Any]:
    """Load processed datasets and run the revenue experiment."""

    customers_file = Path(customers_path)
    sales_file = Path(sales_summary_path)

    if not customers_file.is_file():
        raise FileNotFoundError(
            f"Customer dataset not found: {customers_file}"
        )

    if not sales_file.is_file():
        raise FileNotFoundError(
            f"Sales summary dataset not found: {sales_file}"
        )

    customers = pd.read_csv(customers_file)
    sales_summary = pd.read_csv(sales_file)

    (
        features,
        target,
        numeric_features,
        categorical_features,
    ) = prepare_revenue_dataset(
        customers,
        sales_summary,
    )

    logger.info(
        "Revenue dataset prepared: %d rows, %d features",
        len(features),
        len(features.columns),
    )

    logger.info(
        "Numeric features: %d | Categorical features: %d",
        len(numeric_features),
        len(categorical_features),
    )

    return train_revenue_models(
        features=features,
        target=target,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
    )