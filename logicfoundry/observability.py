"""Per-process metrics and optional OpenTelemetry export. No document content in labels."""

import os, time, threading
from collections import defaultdict
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor


def instrument(app, name):
    provider = TracerProvider(
        resource=Resource.create({"service.name": "logicfoundry-" + name})
    )
    if os.getenv("LF_TRACE_CONSOLE") == "1":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=provider, excluded_urls="health/.*,metrics"
    )
