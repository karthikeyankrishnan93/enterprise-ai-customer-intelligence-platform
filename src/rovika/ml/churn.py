"""Customer churn classification model training and evaluation."""

import json
import logging
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from rovika.ml.preprocessing import (
    build_preprocessor,
    prepare_churn_dataset,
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
) -> Pipeline:
    """Build a preprocessing and classification pipeline."""

    numeric_features, categorical_features = _get_feature_groups(
        features
    )

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )

def _calculate_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    """Calculate classification metrics."""

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    )

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(
                actual,
                predicted,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                actual,
                predicted,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                actual,
                predicted,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(actual, probabilities)
        ),
        "confusion_matrix": matrix.tolist(),
    }

def _validate_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    cv_splits: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate churn features and binary target."""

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

    unique_values = set(target.unique())

    if not unique_values.issubset({0, 1}):
        raise ValueError(
            "Churn target must contain only binary values 0 and 1."
        )

    class_counts = target.value_counts()

    if len(class_counts) != 2:
        raise ValueError(
            "Churn target must contain both classes 0 and 1."
        )

    if class_counts.min() < cv_splits + 1:
        raise ValueError(
            "Not enough minority-class samples for the requested "
            "stratified cross-validation."
        )

    return (
        features.reset_index(drop=True).copy(),
        target.reset_index(drop=True).astype(int),
    )

def train_churn_models(
    features: pd.DataFrame,
    target: pd.Series,
    artifact_dir: str | Path = "artifacts/ml",
    report_dir: str | Path = "reports/ml",
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """
    Train and compare four churn classification algorithms.

    Model selection uses mean cross-validation F1-score.
    All preprocessing is fitted inside each training fold.
    """

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if cv_splits < 2:
        raise ValueError(
            "cv_splits must be at least 2."
        )

    features, target = _validate_dataset(
        features,
        target,
        cv_splits,
    )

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
        stratify=target,
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = (
        negative_count / positive_count
        if positive_count > 0
        else 1.0
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    cross_validation = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )

    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
    }

    results: dict[str, Any] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in models.items():
        logger.info(
            "Training and evaluating %s",
            model_name,
        )

        pipeline = _build_pipeline(
            X_train,
            estimator,
        )

        cv_results = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cross_validation,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        holdout_metrics = _calculate_metrics(
            y_test,
            predictions,
            probabilities,
        )

        results[model_name] = {
            "cross_validation": {
                "f1_mean": float(
                    cv_results["test_f1"].mean()
                ),
                "f1_std": float(
                    cv_results["test_f1"].std()
                ),
                "roc_auc_mean": float(
                    cv_results["test_roc_auc"].mean()
                ),
                "precision_mean": float(
                    cv_results["test_precision"].mean()
                ),
                "recall_mean": float(
                    cv_results["test_recall"].mean()
                ),
            },
            "holdout": holdout_metrics,
        }

        trained_pipelines[model_name] = pipeline

        logger.info(
            "%s | CV F1: %.4f | Test F1: %.4f | Test ROC-AUC: %.4f",
            model_name,
            results[model_name]["cross_validation"]["f1_mean"],
            holdout_metrics["f1"],
            holdout_metrics["roc_auc"],
        )

    best_model_name = max(
        results,
        key=lambda name: (
            results[name]["cross_validation"]["f1_mean"]
        ),
    )

    best_model = trained_pipelines[best_model_name]

    model_file = (
        artifact_path / "churn_model.joblib"
    )

    metrics_file = (
        report_path / "churn_model_metrics.json"
    )

    joblib.dump(
        best_model,
        model_file,
    )

    report = {
        "experiment": "Customer Churn Classification",
        "target": "churned",
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "class_distribution": {
            "not_churned": int((target == 0).sum()),
            "churned": int((target == 1).sum()),
        },
        "training_class_distribution": {
            "not_churned": negative_count,
            "churned": positive_count,
        },
        "cross_validation_folds": cv_splits,
        "random_state": random_state,
        "selection_metric": "cross_validation_f1",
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
        "Best churn model: %s",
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

def run_churn_experiment(
    customers_path: str | Path = "data/processed/customers.csv",
    artifact_dir: str | Path = "artifacts/ml",
    report_dir: str | Path = "reports/ml",
) -> dict[str, Any]:
    """Load customer data and run the churn experiment."""

    customers_file = Path(customers_path)

    if not customers_file.is_file():
        raise FileNotFoundError(
            f"Customer dataset not found: {customers_file}"
        )

    customers = pd.read_csv(customers_file)

    (
        features,
        target,
        numeric_features,
        categorical_features,
    ) = prepare_churn_dataset(customers)

    logger.info(
        "Churn dataset prepared: %d rows, %d features",
        len(features),
        len(features.columns),
    )

    logger.info(
        "Numeric features: %d | Categorical features: %d",
        len(numeric_features),
        len(categorical_features),
    )

    return train_churn_models(
        features=features,
        target=target,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
    )