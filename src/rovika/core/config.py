"""Centralized application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Load and validate application settings from environment variables."""

    # Application settings
    app_name: str = "Rovika Enterprise AI Platform"
    app_env: str = "development"
    debug: bool = False

    # LLM settings
    groq_api_key: SecretStr = Field(default=SecretStr(""))
    groq_model: str = "openai/gpt-oss-120b"

    # API security
    api_key: SecretStr = Field(default=SecretStr(""))
    reviewer_api_key: SecretStr = Field(default=SecretStr(""))

    # PostgreSQL settings
    database_url: str = (
        "postgresql+psycopg://postgres:password@localhost:5432/rovika_db"
    )

    # Qdrant vector database settings
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr = Field(default=SecretStr(""))
    qdrant_collection_name: str = "rovika_knowledge_base"

    # Embedding settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, gt=0)

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()