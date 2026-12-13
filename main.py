"""Interactive CLI entrypoint with pre-flight checks, persistent sessions, and HITL resume."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from google.adk.events.event import Event  # noqa: E402
from google.genai import types  # noqa: E402

from summit26.agent import RunnerFactory  # noqa: E402
from summit26.config import DEFAULT_CONFIG  # noqa: E402
from summit26.memory import DEFAULT_MEMORY_CONSOLIDATOR  # noqa: E402
from summit26.observability import ObservabilityConfigurer  # noqa: E402
from summit26.pii import DEFAULT_REDACTOR  # noqa: E402
from summit26.secrets import DEFAULT_SECRET_RESOLVER  # noqa: E402


class SummitCliApplication:
    """Object-oriented CLI runner exercising Summit26 route planning and HITL confirmation."""

    DEFAULT_QUERY: str = (
        "I am at ICC Sydney. I live in Mortdale. I want to refuel regular petrol, "
        "pick up ingredients for Biryani, and a paired red wine. Optimise my route."
    )

    def __init__(self) -> None:
        self._logger = ObservabilityConfigurer.configure_structured_logging("summit26.cli")
        self._tracer = ObservabilityConfigurer.configure_tracing()

    def run_preflight_check(self) -> bool:
        """Verify credential source and environment configuration before executing turns."""
        DEFAULT_SECRET_RESOLVER.load_dotenv_if_present()
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
        try:
            cred_source = DEFAULT_SECRET_RESOLVER.ensure_api_credentials()
            self._logger.info(
                "Pre-flight check passed",
                extra={
                    "event_type": "cli_preflight_ok",
                    "credential_source": cred_source,
                    "fast_model": DEFAULT_CONFIG.fast_model_name,
                    "reasoning_model": DEFAULT_CONFIG.reasoning_model_name,
                    "location": location,
                },
            )
            return True
        except Exception as exc:
            self._logger.error(
                "Pre-flight check failed",
                extra={
                    "event_type": "cli_preflight_error",
                    "error": DEFAULT_REDACTOR.redact_text(str(exc)),
                },
            )
            return False

    @staticmethod
    def _find_pending_confirmation(events: list[Event]) -> tuple[str, str, dict[str, Any]] | None:
        """Locate any ADK request_confirmation function call emitted during a run."""
        for event in events:
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                fn_call = part.function_call
                if fn_call and fn_call.name == "adk_request_confirmation":
                    call_id = str(fn_call.id or "")
                    args = dict(fn_call.args or {})
                    hint = str(args.get("toolConfirmation", {}).get("hint", "Confirm order?"))
                    return call_id, hint, args
        return None

    @staticmethod
    def _extract_visible_text(events: list[Event]) -> str:
        """Extract final model text parts from ADK run events."""
        collected: list[str] = []
        for event in events:
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                if part.text:
                    collected.append(part.text)
        return "\n".join(collected).strip()

    async def execute_query(
        self,
        query: str,
        *,
        user_id: str = "commuter_cli",
        auto_confirm: bool | None = None,
    ) -> str:
        """Run one full turn (plus optional HITL pause/resume confirmation) via ADK Runner."""
        runner = RunnerFactory.create_runner()
        session_id = f"cli-{uuid.uuid4().hex[:8]}"
        await runner.session_service.create_session(
            app_name="summit26",
            user_id=user_id,
            session_id=session_id,
        )

        self._logger.info(
            "Submitting CLI query to Summit26 orchestrator",
            extra={
                "event_type": "cli_query_submit",
                "session_id": session_id,
                "redacted_query": DEFAULT_REDACTOR.redact_text(query),
            },
        )

        content = types.Content(role="user", parts=[types.Part(text=query)])
        events: list[Event] = []
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            events.append(event)

        pending = self._find_pending_confirmation(events)
        if pending is not None:
            call_id, hint, _ = pending
            if auto_confirm is None:
                answer = input(f"\n[HITL APPROVAL REQUIRED] {hint} [y/N]: ").strip().lower()
                approved = answer in {"y", "yes"}
            else:
                approved = auto_confirm

            resume_part = types.Part(
                function_response=types.FunctionResponse(
                    id=call_id,
                    name="adk_request_confirmation",
                    response={"confirmed": approved},
                )
            )
            resume_content = types.Content(role="user", parts=[resume_part])
            resumed_events: list[Event] = []
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=resume_content,
            ):
                resumed_events.append(event)
            events.extend(resumed_events)

        await DEFAULT_MEMORY_CONSOLIDATOR.flush()
        return self._extract_visible_text(events)

    def run(self, argv: list[str]) -> int:
        """CLI entrypoint returning exit status 0 on success and 1 on pre-flight failure."""
        if not self.run_preflight_check():
            sys.stderr.write(
                json.dumps(
                    {
                        "status": "error",
                        "message": (
                            "Credentials are not configured. Run "
                            "'gcloud auth application-default login' or configure GEMINI_API_KEY."
                        ),
                    }
                )
                + "\n"
            )
            return 1

        query = " ".join(argv[1:]).strip() or self.DEFAULT_QUERY
        output = asyncio.run(self.execute_query(query))
        sys.stdout.write(output + "\n")
        return 0


if __name__ == "__main__":
    raise SystemExit(SummitCliApplication().run(sys.argv))
