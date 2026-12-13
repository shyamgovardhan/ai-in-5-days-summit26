"""Structured JSON logging and OpenTelemetry distributed tracing for Summit26."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

from opentelemetry import trace
from opentelemetry.propagate import inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from pythonjsonlogger.json import JsonFormatter


class TraceContextJsonFormatter(JsonFormatter):
    """JSON log formatter enriching every record with OpenTelemetry trace and span IDs."""

    def add_fields(
        self,
        log_data: dict[str, Any],
        record: logging.LogRecord,
        message_dict: dict[str, Any],
    ) -> None:
        super().add_fields(log_data, record, message_dict)
        log_data.setdefault("severity", record.levelname)
        log_data.setdefault("logger", record.name)
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        if span_ctx and span_ctx.is_valid:
            log_data["trace_id"] = format(span_ctx.trace_id, "032x")
            log_data["span_id"] = format(span_ctx.span_id, "016x")
        else:
            log_data.setdefault("trace_id", None)
            log_data.setdefault("span_id", None)


class AsyncioShutdownNoiseFilter(logging.Filter):
    """Suppress benign aiohttp teardown logs emitted when CLI event loops exit."""

    SUPPRESSED_PREFIXES: tuple[str, ...] = (
        "Unclosed client session",
        "Unclosed connector",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        """Allow all asyncio log records except known benign aiohttp shutdown noise."""
        return not record.getMessage().startswith(self.SUPPRESSED_PREFIXES)


class ObservabilityConfigurer:
    """Configures structured JSON loggers and OpenTelemetry tracing safely."""

    _tracing_initialised: bool = False
    _asyncio_filter_installed: bool = False

    @classmethod
    def install_asyncio_shutdown_filter(cls) -> None:
        """Attach AsyncioShutdownNoiseFilter once to Python's asyncio logger."""
        if cls._asyncio_filter_installed:
            return
        asyncio_logger = logging.getLogger("asyncio")
        if not any(
            isinstance(existing, AsyncioShutdownNoiseFilter) for existing in asyncio_logger.filters
        ):
            asyncio_logger.addFilter(AsyncioShutdownNoiseFilter())
        cls._asyncio_filter_installed = True

    @classmethod
    def configure_structured_logging(
        cls,
        logger_name: str = "summit26",
        *,
        level: str | None = None,
        stream: Any | None = None,
    ) -> logging.Logger:
        """Create or update a structured JSON logger with trace correlation."""
        cls.install_asyncio_shutdown_filter()
        resolved_level = (level or os.environ.get("SUMMIT26_LOG_LEVEL", "INFO")).upper()
        logger = logging.getLogger(logger_name)
        logger.setLevel(getattr(logging, resolved_level, logging.INFO))
        logger.propagate = False

        if not logger.handlers or stream is not None:
            if stream is not None:
                logger.handlers.clear()
            handler = logging.StreamHandler(stream or sys.stderr)
            formatter = TraceContextJsonFormatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                rename_fields={"asctime": "timestamp", "levelname": "severity"},
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    @classmethod
    def configure_tracing(
        cls,
        service_name: str = "summit26-route-optimiser",
        *,
        exporter: SpanExporter | None = None,
        force_reset: bool = False,
    ) -> trace.Tracer:
        """Configure OpenTelemetry TracerProvider with fail-open auxiliary exporters.

        Preserves PII hygiene by setting ``ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false``
        when unset in the process environment.
        """
        os.environ.setdefault("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "false")
        cls.install_asyncio_shutdown_filter()

        if cls._tracing_initialised and not force_reset and exporter is None:
            return trace.get_tracer(service_name)

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))

        if exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        else:
            if os.environ.get("SUMMIT26_OTEL_CONSOLE", "false").lower() in {
                "1",
                "true",
                "yes",
            }:
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

            if os.environ.get("SUMMIT26_ENABLE_CLOUD_TRACE", "false").lower() in {
                "1",
                "true",
                "yes",
            }:
                cls._attach_cloud_trace_exporter(provider)

        trace.set_tracer_provider(provider)
        cls._instrument_genai_fail_open()
        cls._tracing_initialised = True
        return trace.get_tracer(service_name)

    @staticmethod
    def _attach_cloud_trace_exporter(provider: TracerProvider) -> None:
        """Attach Google Cloud Trace exporter in fail-open mode."""
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

            project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
            if project_id and project_id.lower() != "your-gcp-project-id":
                provider.add_span_processor(
                    BatchSpanProcessor(CloudTraceSpanExporter(project_id=project_id))
                )
        except Exception:
            # Auxiliary telemetry export is fail-open so agent traffic never blocks.
            return

    @staticmethod
    def _instrument_genai_fail_open() -> None:
        """Instrument google-genai SDK calls if optional instrumentation package is installed."""
        try:
            from opentelemetry.instrumentation.google_genai import (
                GoogleGenAiSdkInstrumentor,
            )

            instrumentor = GoogleGenAiSdkInstrumentor()
            if not instrumentor.is_instrumented_by_opentelemetry:
                instrumentor.instrument()
        except Exception:
            return

    @staticmethod
    def inject_trace_headers(headers: dict[str, str]) -> dict[str, str]:
        """Inject W3C traceparent and tracestate headers into outbound HTTP headers."""
        carrier = dict(headers)
        inject(carrier)
        return carrier
