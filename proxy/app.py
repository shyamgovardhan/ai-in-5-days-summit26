"""Hardened FastAPI proxy bridging REST clients to Vertex AI Agent Engine with A2UI parsing."""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = str(_ROOT_DIR / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import google.auth  # noqa: E402
import google.auth.transport.requests  # noqa: E402
import requests  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from summit26.observability import ObservabilityConfigurer  # noqa: E402
from summit26.pii import DEFAULT_REDACTOR  # noqa: E402


class QueryRequest(BaseModel):
    """Inbound proxy query schema."""

    model_config = ConfigDict(extra="forbid")
    message: str = Field(..., min_length=1)
    user_id: str = Field(default="default_user", min_length=1)
    session_id: str | None = None


class QueryResponse(BaseModel):
    """Outbound proxy response preserving text fallback and parsed A2UI operations."""

    model_config = ConfigDict(extra="forbid")
    text: str
    a2ui_messages: list[dict[str, Any]] = Field(default_factory=list)


class SummitA2uiProxyService:
    """Object-oriented A2UI proxy with fail-closed validation, PII redaction, and tracing."""

    def __init__(self) -> None:
        self._logger = ObservabilityConfigurer.configure_structured_logging("summit26.proxy")
        self._tracer = ObservabilityConfigurer.configure_tracing("summit26-a2ui-proxy")

    @staticmethod
    def resolve_reasoning_engine_url() -> str:
        """Resolve and validate REASONING_ENGINE_URL from environment (fail-closed)."""
        raw_url = os.getenv("REASONING_ENGINE_URL", "").strip()
        if (
            not raw_url
            or "your-gcp-project-id" in raw_url
            or "your-agent-engine-id" in raw_url
            or "<" in raw_url
            or not raw_url.startswith("https://")
        ):
            raise HTTPException(
                status_code=500,
                detail="Server configuration error: valid HTTPS REASONING_ENGINE_URL is required.",
            )
        return raw_url

    @staticmethod
    def resolve_cors_origins() -> list[str]:
        """Parse comma-separated CORS origins from CORS_ALLOWED_ORIGINS."""
        raw = os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080")
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    async def chat(self, req: QueryRequest) -> QueryResponse:
        """Forward query to Vertex AI Agent Engine with ADC auth, tracing, and A2UI parsing."""
        engine_url = self.resolve_reasoning_engine_url()
        with self._tracer.start_as_current_span("proxy.chat"):
            self._logger.info(
                "Proxy chat request received",
                extra={
                    "event_type": "proxy_chat_request",
                    "redacted_message": DEFAULT_REDACTOR.redact_text(req.message),
                },
            )
            try:
                credentials, _ = google.auth.default()
                credentials.refresh(  # type: ignore[no-untyped-call]  # google-auth untyped
                    google.auth.transport.requests.Request()
                )
            except Exception as exc:
                self._logger.error(
                    "Failed to acquire ADC credentials",
                    extra={"event_type": "proxy_auth_error", "error": str(exc)},
                )
                raise HTTPException(status_code=500, detail=f"Authentication error: {exc}") from exc

            headers = ObservabilityConfigurer.inject_trace_headers(
                {
                    "Authorization": f"Bearer {credentials.token}",
                    "Content-Type": "application/json",
                }
            )
            payload: dict[str, Any] = {
                "input": {
                    "message": req.message,
                    "user_id": req.user_id,
                }
            }
            if req.session_id:
                payload["input"]["session_id"] = req.session_id

            try:
                response = requests.post(
                    engine_url, headers=headers, json=payload, stream=True, timeout=60
                )
            except requests.RequestException as exc:
                self._logger.error(
                    "Vertex AI Reasoning Engine connection failed",
                    extra={"event_type": "proxy_upstream_error", "error": str(exc)},
                )
                raise HTTPException(
                    status_code=502, detail=f"Vertex AI connection error: {exc}"
                ) from exc

            if response.status_code != 200:
                raise HTTPException(
                    status_code=response.status_code,
                    detail="Vertex AI Reasoning Engine returned an error.",
                )

            final_text = ""
            a2ui_messages: list[dict[str, Any]] = []
            raw_a2ui_blobs: list[bytes] = []

            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line.decode("utf-8"))
                    content = chunk.get("content", {})
                    if content.get("role") != "model":
                        continue
                    for part in content.get("parts", []):
                        if part.get("text"):
                            final_text = str(part["text"])
                        elif "inline_data" in part and part["inline_data"].get("data"):
                            b64_data = str(part["inline_data"]["data"])
                            padded = b64_data + "=" * ((4 - len(b64_data) % 4) % 4)
                            decoded = base64.b64decode(padded)
                            raw_a2ui_blobs.append(decoded)
                            start_tag = b"<a2a_datapart_json>"
                            end_tag = b"</a2a_datapart_json>"
                            if start_tag in decoded and end_tag in decoded:
                                start_idx = decoded.find(start_tag) + len(start_tag)
                                end_idx = decoded.find(end_tag)
                                a2ui_data = json.loads(decoded[start_idx:end_idx].decode("utf-8"))
                                if a2ui_data.get("kind") == "data" and isinstance(
                                    a2ui_data.get("data"), dict
                                ):
                                    a2ui_messages.append(a2ui_data["data"])
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError) as exc:
                    self._logger.warning(
                        "Failed to parse upstream stream chunk",
                        extra={"event_type": "proxy_chunk_warning", "error": str(exc)},
                    )

            combined_parts = [final_text] + [blob.decode("utf-8") for blob in raw_a2ui_blobs]
            combined_text = "\n\n".join(part for part in combined_parts if part)
            self._logger.info(
                "Proxy chat request completed",
                extra={
                    "event_type": "proxy_chat_complete",
                    "text_length": len(combined_text),
                    "a2ui_message_count": len(a2ui_messages),
                },
            )
            return QueryResponse(text=combined_text, a2ui_messages=a2ui_messages)

    async def healthz(self) -> dict[str, str]:
        """Return proxy liveness status."""
        return {"status": "healthy"}

    def build_app(self) -> FastAPI:
        """Build the configured FastAPI proxy application."""
        proxy_app = FastAPI(
            title="Summit26 A2UI Proxy API",
            description=(
                "Hardened proxy forwarding queries to Vertex AI Agent Engine with A2UI parsing."
            ),
            version="2.0.0",
        )
        origins = self.resolve_cors_origins()
        allow_creds = "*" not in origins
        proxy_app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=allow_creds,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "traceparent", "tracestate"],
        )
        proxy_app.add_api_route("/chat", self.chat, methods=["POST"], response_model=QueryResponse)
        proxy_app.add_api_route("/healthz", self.healthz, methods=["GET"])
        return proxy_app


_PROXY_SERVICE = SummitA2uiProxyService()
app: FastAPI = _PROXY_SERVICE.build_app()
