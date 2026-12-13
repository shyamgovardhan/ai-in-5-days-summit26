"""FastAPI web dashboard serving the Summit26 Stitch UI with Agent Engine or local ADK mode."""

from __future__ import annotations

import base64
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = str(_ROOT_DIR / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import requests  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from google.genai import types  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from summit26.agent import RunnerFactory  # noqa: E402
from summit26.config import SummitConfig  # noqa: E402
from summit26.memory import DEFAULT_MEMORY_CONSOLIDATOR  # noqa: E402
from summit26.observability import ObservabilityConfigurer  # noqa: E402
from summit26.pii import DEFAULT_REDACTOR  # noqa: E402
from summit26.secrets import DEFAULT_SECRET_RESOLVER  # noqa: E402


class PromptRequest(BaseModel):
    """Inbound dashboard chat payload."""

    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(..., min_length=1)
    user_id: str = Field(default="web_commuter")
    session_id: str | None = None


class ChatResponse(BaseModel):
    """Outbound dashboard response maintaining exact parity with web/index.html."""

    model_config = ConfigDict(extra="forbid")
    text: str
    a2ui_data: dict[str, Any] = Field(default_factory=dict)
    session_id: str = ""
    trace_url: str = ""


class SummitWebServer:
    """Object-oriented FastAPI server for the Summit26 live demo dashboard."""

    def __init__(self, web_dir: Path | None = None) -> None:
        DEFAULT_SECRET_RESOLVER.load_dotenv_if_present()
        self._web_dir = web_dir or Path(__file__).resolve().parent
        self._logger = ObservabilityConfigurer.configure_structured_logging("summit26.web")
        self._tracer = ObservabilityConfigurer.configure_tracing("summit26-web-dashboard")

    def _discover_agent_engine_id(
        self,
        project_id: str,
        location: str,
        token: str,
    ) -> str | None:
        display_name = os.getenv("AGENT_ENGINE_DISPLAY_NAME", "ai_in_5_days_summit26")
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1beta1/"
            f"projects/{project_id}/locations/{location}/reasoningEngines"
        )
        headers = ObservabilityConfigurer.inject_trace_headers(
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        )
        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code != 200:
                self._logger.error(
                    "Reasoning Engine discovery failed",
                    extra={
                        "event_type": "agent_engine_discovery_error",
                        "status_code": response.status_code,
                    },
                )
                return None
            engines: list[dict[str, Any]] = response.json().get("reasoningEngines", [])
            matching = [e for e in engines if e.get("displayName") == display_name]
            if not matching:
                return None
            matching.sort(key=lambda item: str(item.get("createTime", "")), reverse=True)
            resource_name = str(matching[0].get("name", ""))
            return resource_name.split("/")[-1] or None
        except requests.RequestException as exc:
            self._logger.error(
                "Exception during Agent Engine discovery",
                extra={"event_type": "agent_engine_discovery_exception", "error": str(exc)},
            )
            return None

    @staticmethod
    def _extract_a2ui_from_bytes(data_bytes: bytes) -> dict[str, Any] | None:
        start_tag = b"<a2a_datapart_json>"
        end_tag = b"</a2a_datapart_json>"
        if start_tag not in data_bytes or end_tag not in data_bytes:
            return None
        start_idx = data_bytes.find(start_tag) + len(start_tag)
        end_idx = data_bytes.find(end_tag)
        parsed = json.loads(data_bytes[start_idx:end_idx].decode("utf-8"))
        if isinstance(parsed, dict) and parsed.get("kind") == "data" and "data" in parsed:
            parsed = parsed["data"]
        if isinstance(parsed, dict) and isinstance(parsed.get("surfaceUpdate"), dict):
            return dict(parsed["surfaceUpdate"])
        return None

    async def _run_local_adk_turn(self, request: PromptRequest, session_id: str) -> ChatResponse:
        runner = RunnerFactory.create_runner()
        existing = await runner.session_service.get_session(
            app_name="summit26",
            user_id=request.user_id,
            session_id=session_id,
        )
        if existing is None:
            await runner.session_service.create_session(
                app_name="summit26",
                user_id=request.user_id,
                session_id=session_id,
            )

        content = types.Content(role="user", parts=[types.Part(text=request.prompt)])
        fallback_text = ""
        a2ui_payload: dict[str, Any] = {}

        async for event in runner.run_async(
            user_id=request.user_id,
            session_id=session_id,
            new_message=content,
        ):
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                if part.text:
                    fallback_text = part.text
                elif part.inline_data and part.inline_data.data:
                    extracted = self._extract_a2ui_from_bytes(part.inline_data.data)
                    if extracted is not None:
                        a2ui_payload = extracted

        await DEFAULT_MEMORY_CONSOLIDATOR.flush()
        return ChatResponse(
            text=fallback_text,
            a2ui_data=a2ui_payload,
            session_id=session_id,
            trace_url="",
        )

    def _run_agent_engine_turn(self, request: PromptRequest, session_id: str) -> ChatResponse:
        import google.auth
        import google.auth.transport.requests

        try:
            project_id = SummitConfig.validate_live_project_id(os.getenv("GOOGLE_CLOUD_PROJECT"))
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        location = os.getenv("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
        try:
            credentials, _ = google.auth.default()
            credentials.refresh(  # type: ignore[no-untyped-call]  # google-auth untyped
                google.auth.transport.requests.Request()
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ADC authentication error: {exc}") from exc

        token = str(credentials.token or "")
        agent_engine_id = (os.getenv("AGENT_ENGINE_ID") or "").strip()
        if not agent_engine_id or agent_engine_id.startswith("your-"):
            discovered = self._discover_agent_engine_id(project_id, location, token)
            if not discovered:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "AGENT_ENGINE_ID is unset and auto-discovery found no matching deployment."
                    ),
                )
            agent_engine_id = discovered

        endpoint_url = (
            f"https://{location}-aiplatform.googleapis.com/v1beta1/"
            f"projects/{project_id}/locations/{location}/"
            f"reasoningEngines/{agent_engine_id}:streamQuery"
        )
        headers = ObservabilityConfigurer.inject_trace_headers(
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        )
        payload = {"input": {"message": request.prompt, "user_id": request.user_id}}

        try:
            response = requests.post(
                endpoint_url, headers=headers, json=payload, stream=True, timeout=60
            )
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502, detail=f"Agent Engine connection error: {exc}"
            ) from exc

        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail="Agent Engine returned an error response.",
            )

        fallback_text = ""
        a2ui_payload: dict[str, Any] = {}
        for line in response.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line.decode("utf-8"))
                parts = chunk.get("content", {}).get("parts", [])
                for part in parts:
                    if part.get("text"):
                        fallback_text = str(part["text"])
                    elif "inline_data" in part and part["inline_data"].get("data"):
                        b64 = (
                            str(part["inline_data"]["data"])
                            .strip()
                            .replace("\n", "")
                            .replace("\r", "")
                        )
                        b64 += "=" * ((4 - len(b64) % 4) % 4)
                        try:
                            raw_bytes = base64.b64decode(b64)
                        except ValueError:
                            raw_bytes = base64.urlsafe_b64decode(b64)
                        extracted = self._extract_a2ui_from_bytes(raw_bytes)
                        if extracted is not None:
                            a2ui_payload = extracted
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError) as err:
                self._logger.warning(
                    "Skipped malformed stream chunk",
                    extra={"event_type": "web_stream_parse_warning", "error": str(err)},
                )

        trace_url = (
            f"https://console.cloud.google.com/vertex-ai/agents/agent-engines/"
            f"locations/{location}/agent-engines/{agent_engine_id}/playground?project={project_id}"
        )
        return ChatResponse(
            text=fallback_text,
            a2ui_data=a2ui_payload,
            session_id=session_id,
            trace_url=trace_url,
        )

    async def chat(self, request: PromptRequest) -> ChatResponse:
        """Handle dashboard chat requests via local ADK Runner or Vertex AI Agent Engine."""
        session_id = request.session_id or str(uuid.uuid4())
        with self._tracer.start_as_current_span("web.chat") as span:
            span.set_attribute("summit26.session_id", session_id)
            self._logger.info(
                "Received dashboard chat request",
                extra={
                    "event_type": "web_chat_request",
                    "session_id": session_id,
                    "redacted_prompt": DEFAULT_REDACTOR.redact_text(request.prompt),
                },
            )
            local_mode = os.getenv("SUMMIT26_LOCAL_MODE", "false").lower() in {
                "1",
                "true",
                "yes",
            }
            if local_mode:
                return await self._run_local_adk_turn(request, session_id)
            return self._run_agent_engine_turn(request, session_id)

    async def serve_index(self) -> HTMLResponse:
        """Serve web/index.html with Maps API key dynamically injected from SecretResolver."""
        index_path = self._web_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        html_content = index_path.read_text(encoding="utf-8")
        maps_key = DEFAULT_SECRET_RESOLVER.resolve_maps_api_key()
        html_content = html_content.replace("__MAPS_API_KEY_PLACEHOLDER__", maps_key)
        return HTMLResponse(content=html_content)

    async def healthz(self) -> dict[str, str]:
        """Return container liveness status."""
        return {"status": "healthy"}

    def build_app(self) -> FastAPI:
        """Construct the configured FastAPI application."""
        fastapi_app = FastAPI(
            title="Summit26 Route Optimiser Live Demo",
            description=(
                "Visual frontend for the Summit26 Multi-Agent Route and Shopping Optimiser."
            ),
            version="2.0.0",
        )
        fastapi_app.add_api_route("/chat", self.chat, methods=["POST"], response_model=ChatResponse)
        fastapi_app.add_api_route(
            "/", self.serve_index, methods=["GET"], response_class=HTMLResponse
        )
        fastapi_app.add_api_route("/healthz", self.healthz, methods=["GET"])

        static_dir = self._web_dir / "static"
        if static_dir.is_dir():
            fastapi_app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
        return fastapi_app


_WEB_SERVER = SummitWebServer()
app: FastAPI = _WEB_SERVER.build_app()

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
