
def run_self_tests() -> list[dict]:
    """Run lightweight tests inside the Streamlit Cloud app."""

    results = []

    def record(name, passed, detail):
        results.append({
            "test": name,
            "result": "PASS" if passed else "FAIL",
            "detail": detail,
        })

    try:
        from rag_platform.config import load_config

        config = load_config()
        record(
            "Configuration loading",
            config.app_name != "",
            "Application configuration can be loaded."
        )
    except Exception as exc:
        record(
            "Configuration loading",
            False,
            str(exc)
        )

    try:
        from rag_platform.health_checks import CloudHealthChecker

        checker = CloudHealthChecker()
        record(
            "Health checker initialization",
            checker is not None,
            "Health checker initialized successfully."
        )
    except Exception as exc:
        record(
            "Health checker initialization",
            False,
            str(exc)
        )

    try:
        from rag_platform.config import AppConfig

        sample = AppConfig(
            app_name="Test",
            environment="test",
            groq_api_key="",
            groq_model="openai/gpt-oss-20b",
            huggingface_token="",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            qdrant_url="",
            qdrant_api_key="",
            opensearch_url="",
            opensearch_username="",
            opensearch_password="",
        )

        record(
            "Configuration model",
            sample.groq_model == "openai/gpt-oss-20b",
            "Configuration model validation succeeded."
        )
    except Exception as exc:
        record(
            "Configuration model",
            False,
            str(exc)
        )

    return results
