from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from typing import Any, Generator

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export import ConsoleSpanExporter

from config.settings import Settings


_configure_lock = threading.Lock()
_configured = False
_logger = logging.getLogger("nutrition_agent")


def configure_telemetry(settings: Settings) -> None:
    global _configured

    if _configured:
        return
    with _configure_lock:
        if _configured:
            return
        if settings.applicationinsights_connection_string:
            from azure.monitor.opentelemetry import configure_azure_monitor

            configure_azure_monitor(
                connection_string=settings.applicationinsights_connection_string
            )
        elif settings.otel_console_exporter:
            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
            trace.set_tracer_provider(provider)
        _configured = True


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Generator[Any, None, None]:
    with trace.get_tracer("demo-agentic-ai").start_as_current_span(name) as current:
        for key, value in (attributes or {}).items():
            if value is not None:
                current.set_attribute(key, value)
        yield current


def log_event(level: int, event: str, **fields: Any) -> None:
    payload = {"event": event, **fields}
    _logger.log(level, json.dumps(payload, sort_keys=True, default=str))


def record_exception(current_span: Any, exc: Exception, error_code: str) -> None:
    current_span.set_attribute("error.code", error_code)
    current_span.set_status(trace.Status(trace.StatusCode.ERROR, error_code))
    current_span.record_exception(exc)
