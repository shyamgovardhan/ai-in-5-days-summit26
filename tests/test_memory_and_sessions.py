"""Integration tests for persistent SQLite sessions and non-blocking async memory consolidation."""

from __future__ import annotations

from pathlib import Path

import pytest
from google.adk.events import Event
from google.adk.memory import InMemoryMemoryService
from google.adk.memory.vertex_ai_memory_bank_service import VertexAiMemoryBankService
from google.genai import types

from summit26.memory import AsyncMemoryConsolidator, SessionMemoryFactory


class TestPersistentSessionsAndAsyncMemory:
    """Verify durable session state across restarts and PII-scrubbed async memory recall."""

    async def test_sqlite_session_persistence_and_async_memory_consolidation(
        self,
        tmp_path: Path,
    ) -> None:
        db_file = tmp_path / "test_summit26.db"
        db_url = f"sqlite+aiosqlite:///{db_file}"

        service_one = SessionMemoryFactory.create_persistent_session_service(db_url=db_url)
        session = await service_one.create_session(
            app_name="summit26",
            user_id="commuter_syd",
            session_id="sess_001",
            state={"user:home_suburb": "Mortdale"},
        )
        user_event = Event(
            invocation_id="inv_1",
            author="user",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "Plan my Biryani route to Mortdale; my contact is "
                            "commuter@example.com and card 4532-1234-5678-9012."
                        )
                    )
                ],
            ),
        )
        await service_one.append_event(session, user_event)

        # Open a brand-new DatabaseSessionService pointing to the same SQLite file
        service_two = SessionMemoryFactory.create_persistent_session_service(db_url=db_url)
        reloaded = await service_two.get_session(
            app_name="summit26",
            user_id="commuter_syd",
            session_id="sess_001",
        )
        assert reloaded is not None
        assert reloaded.state["user:home_suburb"] == "Mortdale"
        assert len(reloaded.events) == 1

        # Schedule non-blocking background memory consolidation with PII scrubbing
        memory_service = SessionMemoryFactory.create_memory_service()
        consolidator = AsyncMemoryConsolidator()
        task = consolidator.schedule_consolidation(memory_service, reloaded)
        assert not task.done()
        await consolidator.flush()
        assert task.done()

        recalled = await memory_service.search_memory(
            app_name="summit26",
            user_id="commuter_syd",
            query="Biryani Mortdale",
        )
        assert len(recalled.memories) >= 1
        recalled_text = " ".join(
            part.text or ""
            for mem in recalled.memories
            if mem.content and mem.content.parts
            for part in mem.content.parts
        )
        assert "Biryani" in recalled_text
        assert "commuter@example.com" not in recalled_text
        assert "4532-1234-5678-9012" not in recalled_text
        assert "[REDACTED_EMAIL]" in recalled_text
        assert "[REDACTED_CREDIT_CARD]" in recalled_text

    def test_memory_factory_supports_local_and_fail_closed_vertex_memory_bank(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SUMMIT26_USE_VERTEX_MEMORY_BANK", "false")
        monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
        local_mem = SessionMemoryFactory.create_memory_service()
        assert isinstance(local_mem, InMemoryMemoryService)

        with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
            SessionMemoryFactory.create_memory_service(
                use_vertex_memory_bank=True,
                project_id="your-gcp-project-id",
                agent_engine_id="12345",
            )

        with pytest.raises(ValueError, match="AGENT_ENGINE_ID"):
            SessionMemoryFactory.create_memory_service(
                use_vertex_memory_bank=True,
                project_id="valid-demo-project",
                agent_engine_id="your-agent-engine-id",
            )

        vertex_mem = SessionMemoryFactory.create_memory_service(
            use_vertex_memory_bank=True,
            project_id="valid-demo-project",
            location="australia-southeast1",
            agent_engine_id="123456789",
        )
        assert isinstance(vertex_mem, VertexAiMemoryBankService)
