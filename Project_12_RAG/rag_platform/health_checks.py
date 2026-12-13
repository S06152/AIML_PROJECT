
from dataclasses import dataclass
from typing import Optional

import httpx

from rag_platform.config import AppConfig


@dataclass
class CheckResult:
    service: str
    status: str
    message: str


class CloudHealthChecker:
    """Checks external cloud services over HTTPS."""

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

    def _request(
        self,
        service: str,
        url: str,
        headers: Optional[dict] = None,
        auth: Optional[tuple] = None,
    ) -> CheckResult:
        if not url:
            return CheckResult(
                service, "NOT CONFIGURED",
                "Service URL or credentials are missing."
            )

        try:
            response = httpx.get(
                url,
                headers=headers,
                auth=auth,
                timeout=self.timeout,
                follow_redirects=True,
            )

            if response.status_code in (200, 201):
                return CheckResult(
                    service, "CONNECTED",
                    "Service responded successfully."
                )

            if response.status_code in (401, 403):
                return CheckResult(
                    service, "AUTHENTICATION FAILED",
                    "The service rejected the credentials."
                )

            return CheckResult(
                service, "ERROR",
                f"HTTP status: {response.status_code}"
            )

        except httpx.TimeoutException:
            return CheckResult(
                service, "TIMEOUT",
                "The service did not respond before timeout."
            )

        except httpx.RequestError:
            return CheckResult(
                service, "CONNECTION FAILED",
                "Could not connect. Check the URL and network access."
            )

    def check_groq(self, config: AppConfig) -> CheckResult:
        if not config.groq_api_key:
            return CheckResult(
                "Groq", "NOT CONFIGURED",
                "Add the Groq API key in Streamlit Secrets."
            )

        return self._request(
            "Groq",
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {config.groq_api_key}"
            },
        )

    def check_huggingface(
        self, config: AppConfig
    ) -> CheckResult:
        if not config.huggingface_token:
            return CheckResult(
                "Hugging Face", "NOT CONFIGURED",
                "Add the Hugging Face token in Streamlit Secrets."
            )

        return self._request(
            "Hugging Face",
            "https://huggingface.co/api/whoami-v2",
            headers={
                "Authorization": f"Bearer {config.huggingface_token}"
            },
        )

    def check_qdrant(self, config: AppConfig) -> CheckResult:
        if not config.qdrant_url:
            return CheckResult(
                "Qdrant", "NOT CONFIGURED",
                "Add the Qdrant Cloud URL in Streamlit Secrets."
            )

        headers = {}
        if config.qdrant_api_key:
            headers["api-key"] = config.qdrant_api_key

        return self._request(
            "Qdrant",
            f"{config.qdrant_url.rstrip('/')}/collections",
            headers=headers,
        )

    def check_opensearch(
        self, config: AppConfig
    ) -> CheckResult:
        if not config.opensearch_url:
            return CheckResult(
                "OpenSearch", "NOT CONFIGURED",
                "Add the OpenSearch endpoint in Streamlit Secrets."
            )

        auth = None
        if config.opensearch_username:
            auth = (
                config.opensearch_username,
                config.opensearch_password,
            )

        return self._request(
            "OpenSearch",
            config.opensearch_url.rstrip("/") + "/",
            auth=auth,
        )

    def run_all(self, config: AppConfig) -> list[CheckResult]:
        return [
            self.check_groq(config),
            self.check_huggingface(config),
            self.check_qdrant(config),
            self.check_opensearch(config),
        ]
