from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelService:
    """Loads saved ML/NLP models once and provides prediction methods."""

    def __init__(self) -> None:
        self.churn_model = self._load("artifacts/ml/churn_model.joblib")
        self.revenue_model = self._load("artifacts/ml/revenue_model.joblib")
        self.segmentation_model = self._load(
            "artifacts/ml/customer_segmentation_model.joblib"
        )

        self.ticket_models = {
            "category": self._load(
                "artifacts/nlp/tfidf_category_model.joblib"
            ),
            "priority": self._load(
                "artifacts/nlp/tfidf_priority_model.joblib"
            ),
            "sentiment": self._load(
                "artifacts/nlp/tfidf_sentiment_model.joblib"
            ),
            "intent": self._load(
                "artifacts/nlp/tfidf_intent_model.joblib"
            ),
        }

    @staticmethod
    def _load(relative_path: str) -> Any:
        model_path = PROJECT_ROOT / relative_path

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        return joblib.load(model_path)

    @staticmethod
    def _prepare_input(
        model: Any,
        payload: dict[str, Any],
    ) -> pd.DataFrame:
        expected_features = list(model.feature_names_in_)

        missing_features = [
            feature
            for feature in expected_features
            if feature not in payload
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        return pd.DataFrame(
            [{feature: payload[feature] for feature in expected_features}]
        )

    def predict_churn(self, payload: dict[str, Any]) -> dict[str, Any]:
        features = self._prepare_input(self.churn_model, payload)

        prediction = int(self.churn_model.predict(features)[0])

        result = {
            "churn_prediction": prediction,
            "churn_label": "Churn" if prediction == 1 else "No Churn",
        }

        if hasattr(self.churn_model, "predict_proba"):
            probabilities = self.churn_model.predict_proba(features)[0]
            result["churn_probability"] = float(probabilities[1])

        return result

    def predict_revenue(self, payload: dict[str, Any]) -> dict[str, Any]:
        features = self._prepare_input(self.revenue_model, payload)

        prediction = float(self.revenue_model.predict(features)[0])

        return {
            "predicted_revenue": prediction,
        }

    def predict_segment(self, payload: dict[str, Any]) -> dict[str, Any]:
        features = self._prepare_input(self.segmentation_model, payload)

        prediction = int(self.segmentation_model.predict(features)[0])

        return {
            "segment": prediction,
        }

    def predict_ticket(self, ticket_text: str) -> dict[str, str]:
        if not isinstance(ticket_text, str) or not ticket_text.strip():
            raise ValueError("Ticket text must not be empty.")

        text = [ticket_text.strip()]

        return {
            label: str(model.predict(text)[0])
            for label, model in self.ticket_models.items()
        }


@lru_cache(maxsize=1)
def get_model_service() -> ModelService:
    """Return one cached model service instance."""
    return ModelService()
