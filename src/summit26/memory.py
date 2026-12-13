"""Persistent session storage and non-blocking async memory consolidation with PII scrubbing."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.memory import BaseMemoryService, InMemoryMemoryService
from google.adk.memory.vertex_ai_memory_bank_service import VertexAiMemoryBankService
from google.adk.sessions import DatabaseSessionService, Session

from summit26.config import DEFAULT_CONFIG, SummitConfig
from summit26.observability import ObservabilityConfigurer
from summit26.pii import DEFAULT_REDACTOR, PiiRedactor


class SessionMemoryFactory:
    """Factory creating persistent ADK session and long-term memory services."""

    @staticmethod
    def create_persistent_session_service(db_url: str | None = None) -> DatabaseSessionService:
        """Create a persistent DatabaseSessionService backed by async SQLite or Cloud SQL."""
        return DatabaseSessionService(db_url=db_url or DEFAULT_CONFIG.session_db_url)

    @staticmethod
    def create_memory_service(
        *,
        use_vertex_memory_bank: bool | None = None,
        project_id: str | None = None,
        location: str | None = None,
        agent_engine_id: str | None = None,
    ) -> BaseMemoryService:
        """Create the long-term memory service (local InMemory or Vertex AI Memory Bank).

        When ``SUMMIT26_USE_VERTEX_MEMORY_BANK=true``, validates Google Cloud project ID
        and ``AGENT_ENGINE_ID`` (fail-closed on empty or placeholder values) before
        returning ``VertexAiMemoryBankService``.
        """
        env_flag = os.environ.get("SUMMIT26_USE_VERTEX_MEMORY_BANK", "false").lower() in {
            "1",
            "true",
            "yes",
        }
        enable_vertex = env_flag if use_vertex_memory_bank is None else use_vertex_memory_bank
        if enable_vertex:
            resolved_project = SummitConfig.validate_live_project_id(
                project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")
            )
            resolved_location = (
                location or os.environ.get("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
            ).strip()
            resolved_engine = (agent_engine_id or os.environ.get("AGENT_ENGINE_ID", "")).strip()
            if (
                not resolved_engine
                or resolved_engine.startswith("your-")
                or "<" in resolved_engine
                or ">" in resolved_engine
            ):
                raise ValueError(
                    "A valid AGENT_ENGINE_ID must be configured when "
                    "SUMMIT26_USE_VERTEX_MEMORY_BANK=true."
                )
            return VertexAiMemoryBankService(
                project=resolved_project,
                location=resolved_location,
                agent_engine_id=resolved_engine,
            )
        return InMemoryMemoryService()


class SessionPiiScrubber:
    """Deep-clones an ADK Session and redacts PII across state, text, and tool payloads."""

    def __init__(self, redactor: PiiRedactor | None = None) -> None:
        self._redactor = redactor or DEFAULT_REDACTOR

    def scrub_session(self, session: Session) -> Session:
        """Return a deep copy of session with all PII tokens redacted."""
        cloned = copy.deepcopy(session)
        if cloned.state:
            cloned.state = self._redactor.redact_value(cloned.state)
        for event in cloned.events:
            content = event.content
            if not content or not content.parts:
                continue
            for part in content.parts:
                if part.text:
                    part.text = self._redactor.redact_text(part.text)
                if part.function_call and part.function_call.args:
                    part.function_call.args = self._redactor.redact_value(part.function_call.args)
                if part.function_response and part.function_response.response:
                    part.function_response.response = self._redactor.redact_value(
                        part.function_response.response
                    )
        return cloned


class AsyncMemoryConsolidator:
    """Schedules non-blocking background tasks to scrub PII and persist session memories."""

    def __init__(
        self,
        *,
        redactor: PiiRedactor | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._scrubber = SessionPiiScrubber(redactor or DEFAULT_REDACTOR)
        self._logger = logger or ObservabilityConfigurer.configure_structured_logging(
            "summit26.memory"
        )
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    def schedule_consolidation(
        self,
        memory_service: BaseMemoryService,
        session: Session,
    ) -> asyncio.Task[Any]:
        """Fire a non-blocking asyncio background task to scrub and persist session memory."""
        task: asyncio.Task[Any] = asyncio.create_task(
            self._consolidate(memory_service, session),
            name=f"summit26-memory-{session.id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def _consolidate(
        self,
        memory_service: BaseMemoryService,
        session: Session,
    ) -> None:
        try:
            scrubbed = self._scrubber.scrub_session(session)
            await memory_service.add_session_to_memory(scrubbed)
            self._logger.info(
                "Consolidated PII-scrubbed session into long-term memory",
                extra={
                    "event_type": "memory_consolidated",
                    "session_id": session.id,
                    "event_count": len(scrubbed.events),
                },
            )
        except Exception as exc:
            self._logger.warning(
                "Background memory consolidation failed",
                extra={
                    "event_type": "memory_consolidation_error",
                    "session_id": session.id,
                    "error": str(exc),
                },
            )

    async def flush(self) -> None:
        """Await all in-flight background memory consolidation tasks."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def after_agent_callback(self, callback_context: CallbackContext) -> None:
        """ADK after_agent_callback hook scheduling non-blocking memory persistence."""
        inv_ctx = getattr(callback_context, "_invocation_context", None)
        if inv_ctx is None:
            return None
        memory_service = getattr(inv_ctx, "memory_service", None)
        session = getattr(inv_ctx, "session", None)
        if memory_service is not None and session is not None:
            self.schedule_consolidation(memory_service, session)
        return None


DEFAULT_MEMORY_CONSOLIDATOR: AsyncMemoryConsolidator = AsyncMemoryConsolidator()
