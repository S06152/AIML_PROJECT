
from dataclasses import dataclass
from typing import Any, Mapping

import streamlit as st


@dataclass(frozen=True)
class AppConfig:
    app_name: str
    environment: str
    groq_api_key: str
    groq_model: str
    huggingface_token: str
    embedding_model: str
    qdrant_url: str
    qdrant_api_key: str
    opensearch_url: str
    opensearch_username: str
    opensearch_password: str


def _section(name: str) -> Mapping[str, Any]:
    """Read a configuration section without exposing its values."""
    try:
        value = st.secrets.get(name, {})
        return value if isinstance(value, Mapping) else {}
    except Exception:
        return {}


def load_config() -> AppConfig:
    """Load application configuration from Streamlit Secrets."""

    app = _section("app")
    groq = _section("groq")
    huggingface = _section("huggingface")
    qdrant = _section("qdrant")
    opensearch = _section("opensearch")

    return AppConfig(
        app_name=str(app.get("name", "Enterprise RAG Platform")),
        environment=str(app.get("environment", "development")),

        groq_api_key=str(groq.get("api_key", "")),
        groq_model=str(
            groq.get("model", "openai/gpt-oss-20b")
        ),

        huggingface_token=str(
            huggingface.get("token", "")
        ),
        embedding_model=str(
            huggingface.get(
                "embedding_model",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        ),

        qdrant_url=str(qdrant.get("url", "")),
        qdrant_api_key=str(qdrant.get("api_key", "")),

        opensearch_url=str(opensearch.get("url", "")),
        opensearch_username=str(
            opensearch.get("username", "")
        ),
        opensearch_password=str(
            opensearch.get("password", "")
        ),
    )
