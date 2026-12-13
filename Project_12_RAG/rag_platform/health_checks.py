
from dataclasses import dataclass

import httpx

from rag_platform.config import AppConfig
from rag_platform.vector_store import ChromaVectorStore


@dataclass
class CheckResult:
    service: str
    status: str
    message: str


class CloudHealthChecker:
    def __init__(self, config: AppConfig):
        self.config = config

    def check_groq(self) -> CheckResult:
        if not self.config.groq_api_key:
            return CheckResult(
                "Groq",
                "NOT_CONFIGURED",
                "Groq API key is missing."
            )

        try:
            response = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={
                    "Authorization":
                        f"Bearer {self.config.groq_api_key}"
                },
                timeout=15,
            )
            response.raise_for_status()

            return CheckResult(
                "Groq",
                "CONNECTED",
                "Groq API is reachable."
            )

        except Exception as exc:
            return CheckResult(
                "Groq",
                "ERROR",
                str(exc)
            )

    def check_chroma(self) -> CheckResult:
        try:
            store = ChromaVectorStore(
                persist_directory=(
                    self.config.chroma_persist_directory
                ),
                collection_name=(
                    self.config.chroma_collection_name
                ),
            )

            count = store.count()

            return CheckResult(
                "ChromaDB",
                "CONNECTED",
                f"Collection is accessible. Documents: {count}"
            )

        except Exception as exc:
            return CheckResult(
                "ChromaDB",
                "ERROR",
                str(exc)
            )

    def run_all(self) -> list[CheckResult]:
        return [
            self.check_groq(),
            self.check_chroma(),
        ]
