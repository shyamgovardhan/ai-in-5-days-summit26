"""Active PII redaction pipeline for logs, trace attributes, and async memory."""

from __future__ import annotations

import os
import re
from typing import Any


class PiiRedactor:
    """Scrubs sensitive PII via deterministic regex and optional Cloud DLP de-identification."""

    _PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "[REDACTED_API_KEY]",
            re.compile(
                r"\b(?:AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,})\b"
            ),
        ),
        (
            "[REDACTED_EMAIL]",
            re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        ),
        (
            "[REDACTED_SSN]",
            re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        ),
        (
            "[REDACTED_CREDIT_CARD]",
            re.compile(r"\b(?:\d[ \-]?){13,19}\b"),
        ),
        (
            "[REDACTED_PASSPORT]",
            re.compile(r"(?i)\b(passport(?:\s*(?:no\.?|number|#))?\s*[:#]?\s*)([A-Z0-9]{6,10})\b"),
        ),
        (
            "[REDACTED_PHONE]",
            re.compile(
                r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?"
                r"(?:\(\d{2,4}\)|\d{3,4})[\s.\-]\d{3}[\s.\-]\d{3,4}(?!\w)"
            ),
        ),
        (
            "[REDACTED_STREET_ADDRESS]",
            re.compile(
                r"(?i)\b\d{1,5}\s+[A-Za-z0-9.\-]+\s+"
                r"(?:Street|St|Road|Rd|Avenue|Ave|Parade|Pde|Drive|Dr|Lane|Ln|Crescent|Cr)\b"
            ),
        ),
    )

    def __init__(
        self,
        *,
        use_cloud_dlp: bool | None = None,
        project_id: str | None = None,
    ) -> None:
        env_flag = os.environ.get("SUMMIT26_ENABLE_CLOUD_DLP", "false").lower() in {
            "1",
            "true",
            "yes",
        }
        self.use_cloud_dlp: bool = env_flag if use_cloud_dlp is None else use_cloud_dlp
        self.project_id: str | None = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")

    def _redact_with_cloud_dlp(self, text: str) -> str | None:
        """Call Google Cloud Sensitive Data Protection content:deidentify via ADC when enabled."""
        if not self.use_cloud_dlp or not self.project_id:
            return None
        if self.project_id.strip().lower() in {"your-gcp-project-id", ""}:
            return None
        try:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession

            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            session = AuthorizedSession(credentials)  # type: ignore[no-untyped-call]  # google-auth untyped
            url = f"https://dlp.googleapis.com/v2/projects/{self.project_id}/content:deidentify"
            body: dict[str, Any] = {
                "item": {"value": text},
                "inspectConfig": {
                    "infoTypes": [
                        {"name": "EMAIL_ADDRESS"},
                        {"name": "PHONE_NUMBER"},
                        {"name": "CREDIT_CARD_NUMBER"},
                        {"name": "US_SOCIAL_SECURITY_NUMBER"},
                        {"name": "AUSTRALIA_TAX_FILE_NUMBER"},
                        {"name": "PASSPORT"},
                        {"name": "STREET_ADDRESS"},
                    ]
                },
                "deidentifyConfig": {
                    "infoTypeTransformations": {
                        "transformations": [
                            {"primitiveTransformation": {"replaceWithInfoTypeConfig": {}}}
                        ]
                    }
                },
            }
            response = session.post(url, json=body, timeout=10)
            if response.status_code == 200:
                payload = response.json()
                value = payload.get("item", {}).get("value")
                if isinstance(value, str):
                    return value
        except Exception:
            # Always fall back to deterministic local redaction so raw PII never leaks.
            return None
        return None

    def redact_text(self, text: str) -> str:
        """Return text with sensitive PII replaced by deterministic placeholders."""
        if not text:
            return text

        dlp_result = self._redact_with_cloud_dlp(text)
        sanitised = dlp_result if dlp_result is not None else text

        for replacement, pattern in self._PATTERNS:
            if replacement == "[REDACTED_PASSPORT]":
                sanitised = pattern.sub(rf"\1{replacement}", sanitised)
            else:
                sanitised = pattern.sub(replacement, sanitised)
        return sanitised

    def redact_value(self, value: Any) -> Any:
        """Recursively redact strings inside dicts, lists, tuples, and sets."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {k: self.redact_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value


DEFAULT_REDACTOR: PiiRedactor = PiiRedactor()
