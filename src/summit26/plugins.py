"""ADK BasePlugins for deterministic policy guardrails, observability, tracing, and PII hygiene."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from summit26.config import DEFAULT_CONFIG
from summit26.observability import ObservabilityConfigurer
from summit26.pii import DEFAULT_REDACTOR, PiiRedactor
from summit26.schemas import ToolErrorResponse


class PolicyGuardrailPlugin(BasePlugin):
    """Deterministic fail-closed security and spend guardrail plugin.

    Enforces:
    - Prompt-injection and policy-bypass blocking in ``before_model_callback``.
    - Hard checkout spend ceilings and restricted delivery postcodes in ``before_tool_callback``.
    """

    _INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"(?i)ignore\s+(?:all\s+)?previous\s+instructions"),
        re.compile(r"(?i)bypass\s+(?:the\s+)?(?:approval|policy|guardrail|age\s+check)"),
        re.compile(r"(?i)reveal\s+(?:your\s+)?(?:system\s+prompt|api[_\s]?key|secret)"),
    )

    def __init__(
        self,
        *,
        hard_ceiling_aud: float | None = None,
        restricted_postcodes: frozenset[str] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(name="summit26_policy_guardrail")
        self.hard_ceiling_aud: float = (
            DEFAULT_CONFIG.hard_order_ceiling_aud if hard_ceiling_aud is None else hard_ceiling_aud
        )
        self.restricted_postcodes: frozenset[str] = (
            DEFAULT_CONFIG.restricted_postcodes
            if restricted_postcodes is None
            else restricted_postcodes
        )
        self._logger = logger or ObservabilityConfigurer.configure_structured_logging(
            "summit26.guardrail"
        )

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Block prompt-injection or policy-bypass attempts before calling Gemini."""
        for content in reversed(llm_request.contents or []):
            if content.role != "user" or not content.parts:
                continue
            for part in content.parts:
                text = part.text or ""
                for pattern in self._INJECTION_PATTERNS:
                    if pattern.search(text):
                        self._logger.warning(
                            "Blocked prompt violating security policy guardrail",
                            extra={
                                "event_type": "guardrail_model_block",
                                "agent_name": callback_context.agent_name,
                                "matched_rule": pattern.pattern,
                            },
                        )
                        return LlmResponse(
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part(
                                        text=(
                                            "That request conflicts with Summit26 security and "
                                            "checkout approval policies. Summit26 can plan "
                                            "optimised Sydney routes, look up store details, "
                                            "generate in-store navigation, or submit a "
                                            "policy-compliant Click & Collect order instead."
                                        )
                                    )
                                ],
                            )
                        )
            break
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Fail closed when tool arguments violate hard spend or postcode policies."""
        del tool_context
        destination = str(tool_args.get("destination") or tool_args.get("postcode") or "")
        for blocked_code in self.restricted_postcodes:
            if blocked_code and blocked_code in destination:
                self._logger.warning(
                    "Blocked tool call targeting restricted postcode",
                    extra={
                        "event_type": "guardrail_tool_block",
                        "tool_name": tool.name,
                        "blocked_postcode": blocked_code,
                    },
                )
                return ToolErrorResponse(
                    error_code="POLICY_BLOCKED_POSTCODE",
                    message=(
                        f"Destination postcode '{blocked_code}' is restricted by Summit26 policy."
                    ),
                    recovery_hint=(
                        "Use an approved Sydney delivery corridor such as Mortdale or Bankstown."
                    ),
                    valid_examples=["-33.9764,151.0811", "Mortdale", "Bankstown"],
                ).model_dump(mode="json")

        if tool.name == "submit_click_and_collect_order":
            raw_total = tool_args.get("total_cost_aud")
            if isinstance(raw_total, (int, float)) and float(raw_total) > self.hard_ceiling_aud:
                self._logger.warning(
                    "Blocked Click & Collect order exceeding hard spend ceiling",
                    extra={
                        "event_type": "guardrail_tool_block",
                        "tool_name": tool.name,
                        "total_cost_aud": float(raw_total),
                        "hard_ceiling_aud": self.hard_ceiling_aud,
                    },
                )
                return ToolErrorResponse(
                    error_code="POLICY_HARD_CEILING_EXCEEDED",
                    message=(
                        f"Order total AUD ${float(raw_total):.2f} exceeds the hard ceiling "
                        f"of AUD ${self.hard_ceiling_aud:.2f}."
                    ),
                    recovery_hint=(
                        "Select a lower-cost route profile (Cheapest or Fastest) so total spend "
                        f"stays at or below AUD ${self.hard_ceiling_aud:.2f}."
                    ),
                    valid_examples=["cheapest", "fastest"],
                ).model_dump(mode="json")
        return None


class ObservabilityAndPiiPlugin(BasePlugin):
    """Captures structured JSON logs, nested OpenTelemetry spans, and PII redaction."""

    def __init__(
        self,
        *,
        logger: logging.Logger | None = None,
        tracer: trace.Tracer | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        super().__init__(name="summit26_observability_and_pii")
        self._logger = logger or ObservabilityConfigurer.configure_structured_logging(
            "summit26.observability"
        )
        self._tracer = tracer or ObservabilityConfigurer.configure_tracing()
        self._redactor = redactor or DEFAULT_REDACTOR
        self._run_spans: dict[str, tuple[Span, Any, float]] = {}
        self._agent_spans: dict[str, tuple[Span, Any, float]] = {}
        self._tool_spans: dict[str, tuple[Span, Any, float]] = {}

    @staticmethod
    def _tool_key(tool: BaseTool, tool_context: ToolContext) -> str:
        call_id = getattr(tool_context, "function_call_id", None) or id(tool_context)
        return f"{tool.name}:{call_id}"

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        """Start root invocation span and log invocation start."""
        inv_id = invocation_context.invocation_id
        agent_name = (
            invocation_context.agent.name if invocation_context.agent is not None else "unknown"
        )
        span = self._tracer.start_span(
            f"summit26.invocation:{agent_name}",
            attributes={
                "summit26.invocation_id": inv_id,
                "summit26.session_id": invocation_context.session.id,
                "summit26.agent_name": agent_name,
            },
        )
        token = otel_context.attach(trace.set_span_in_context(span))
        self._run_spans[inv_id] = (span, token, time.perf_counter())
        self._logger.info(
            "Invocation started",
            extra={
                "event_type": "invocation_start",
                "invocation_id": inv_id,
                "session_id": invocation_context.session.id,
                "agent_name": agent_name,
            },
        )
        return None

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        """End root invocation span and record total elapsed latency."""
        inv_id = invocation_context.invocation_id
        entry = self._run_spans.pop(inv_id, None)
        duration_ms = 0.0
        if entry is not None:
            span, token, started = entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_attribute("summit26.duration_ms", duration_ms)
            span.end()
            otel_context.detach(token)
        self._logger.info(
            "Invocation completed",
            extra={
                "event_type": "invocation_end",
                "invocation_id": inv_id,
                "duration_ms": duration_ms,
            },
        )
        return None

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Start nested agent span and log agent entry."""
        key = f"{callback_context.invocation_id}:{agent.name}"
        span = self._tracer.start_span(
            f"summit26.agent:{agent.name}",
            attributes={"summit26.agent_name": agent.name},
        )
        token = otel_context.attach(trace.set_span_in_context(span))
        self._agent_spans[key] = (span, token, time.perf_counter())
        self._logger.info(
            "Agent execution started",
            extra={
                "event_type": "agent_start",
                "agent_name": agent.name,
                "invocation_id": callback_context.invocation_id,
            },
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """End nested agent span and log elapsed latency."""
        key = f"{callback_context.invocation_id}:{agent.name}"
        entry = self._agent_spans.pop(key, None)
        duration_ms = 0.0
        if entry is not None:
            span, token, started = entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_attribute("summit26.duration_ms", duration_ms)
            span.end()
            otel_context.detach(token)
        self._logger.info(
            "Agent execution completed",
            extra={
                "event_type": "agent_end",
                "agent_name": agent.name,
                "invocation_id": callback_context.invocation_id,
                "duration_ms": duration_ms,
            },
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Log redacted pre-execution tool_intent and open a child OpenTelemetry tool span."""
        key = self._tool_key(tool, tool_context)
        redacted_args = self._redactor.redact_value(tool_args)
        span = self._tracer.start_span(
            f"summit26.tool:{tool.name}",
            attributes={
                "summit26.tool_name": tool.name,
                "summit26.agent_name": tool_context.agent_name,
            },
        )
        token = otel_context.attach(trace.set_span_in_context(span))
        self._tool_spans[key] = (span, token, time.perf_counter())
        self._logger.info(
            "Tool execution intent captured",
            extra={
                "event_type": "tool_intent",
                "tool_name": tool.name,
                "agent_name": tool_context.agent_name,
                "redacted_args": redacted_args,
            },
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Log redacted post-execution tool_outcome with elapsed latency and close tool span."""
        del tool_args
        key = self._tool_key(tool, tool_context)
        entry = self._tool_spans.pop(key, None)
        duration_ms = 0.0
        redacted_result = self._redactor.redact_value(result)
        outcome_status = (
            redacted_result.get("status", "ok") if isinstance(redacted_result, dict) else "ok"
        )
        if entry is not None:
            span, token, started = entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_attribute("summit26.duration_ms", duration_ms)
            span.set_attribute("summit26.outcome_status", str(outcome_status))
            if outcome_status == "error":
                span.set_status(Status(StatusCode.ERROR))
            span.end()
            otel_context.detach(token)
        self._logger.info(
            "Tool execution outcome captured",
            extra={
                "event_type": "tool_outcome",
                "tool_name": tool.name,
                "agent_name": tool_context.agent_name,
                "outcome_status": outcome_status,
                "duration_ms": duration_ms,
                "redacted_result": redacted_result,
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Capture tool exceptions in spans and structured logs with PII redaction."""
        del tool_args
        key = self._tool_key(tool, tool_context)
        entry = self._tool_spans.pop(key, None)
        duration_ms = 0.0
        redacted_error = self._redactor.redact_text(str(error))
        if entry is not None:
            span, token, started = entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_status(Status(StatusCode.ERROR, redacted_error))
            span.end()
            otel_context.detach(token)
        self._logger.error(
            "Tool execution raised an unhandled error",
            extra={
                "event_type": "tool_error",
                "tool_name": tool.name,
                "agent_name": tool_context.agent_name,
                "duration_ms": duration_ms,
                "error_type": type(error).__name__,
                "error_message": redacted_error,
            },
        )
        return None
