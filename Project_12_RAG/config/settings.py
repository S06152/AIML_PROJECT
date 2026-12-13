
from dataclasses import dataclass
import streamlit as st


@dataclass(frozen=True)
class AppConfig:
    app_name: str
    environment: str
    groq_api_key: str
    groq_model: str
    embedding_model: str
    chroma_persist_directory: str
    chroma_collection_name: str


def _get_section(name: str) -> dict:
    try:
        return dict(st.secrets.get(name, {}))
    except Exception:
        return {}


def load_config() -> AppConfig:
    app = _get_section("app")
    groq = _get_section("groq")
    embeddings = _get_section("embeddings")
    chroma = _get_section("chroma")

    return AppConfig(
        app_name=app.get(
            "name",
            "Enterprise RAG Platform"
        ),
        environment=app.get(
            "environment",
            "development"
        ),
        groq_api_key=groq.get("api_key", ""),
        groq_model=groq.get(
            "model",
            "openai/gpt-oss-20b"
        ),
        embedding_model=embeddings.get(
            "model",
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        chroma_persist_directory=chroma.get(
            "persist_directory",
            "data/chroma"
        ),
        chroma_collection_name=chroma.get(
            "collection_name",
            "enterprise_rag_documents"
        ),
    )
