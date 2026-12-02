"""Shared set-up for the examples: send this app's OpenTelemetry traces to NexAITrace, and choose the model.

Environment:
  NEXAITRACE_KEY        a project's ingestion key (nxt_...), from NexAITrace's Projects page (required)
  NEXAITRACE_ENDPOINT   your NexAITrace (default http://localhost:8000)
  OPENAI_API_KEY        use the real OpenAI API (ANTHROPIC_API_KEY for the Anthropic example). Without it, the example
                        uses the small fake model server in fake_model.py: no API key, no cost, a fixed answer.
  MODEL                 the model name to ask for (default gpt-4o-mini, or claude-haiku-4-5 for Anthropic)

In your own app you only need the tracing part: the TracerProvider with the OTLP/HTTP exporter (or the standard
OTEL_EXPORTER_OTLP_* variables, see https://nexaitrace.com/docs/frameworks).
"""

import os
import sys

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from fake_model import FakeLLM

QUESTION = "What's the weather in Paris?"
FAIL = "--fail" in sys.argv  # make the tool fail, to see a failed run in NexAITrace


def weather(city: str) -> str:
    """The one tool every example gives its agent."""
    if FAIL:
        raise RuntimeError("weather service unavailable (example failure)")
    return f"Sunny, 21 C in {city}"


class Example:
    """`with Example("langgraph-example") as ex:` sets up tracing, and a model: ex.base_url, ex.api_key, ex.model."""

    def __init__(self, service: str, provider: str = "openai"):
        self.service, self.provider_name = service, provider
        self.endpoint = os.environ.get("NEXAITRACE_ENDPOINT", "http://localhost:8000").rstrip("/")
        self.fake = None

    def __enter__(self):
        key = os.environ.get("NEXAITRACE_KEY", "").strip()
        if not key:
            sys.exit("Set NEXAITRACE_KEY to a project's ingestion key (nxt_...) first.")
        self.tracer_provider = TracerProvider(resource=Resource.create({"service.name": self.service,
                                                                       "service.version": "examples"}))
        self.tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
            endpoint=f"{self.endpoint}/v1/traces", headers={"Authorization": f"Bearer {key}"})))
        trace.set_tracer_provider(self.tracer_provider)

        real_key = os.environ.get("ANTHROPIC_API_KEY" if self.provider_name == "anthropic" else "OPENAI_API_KEY")
        default_model = "claude-haiku-4-5" if self.provider_name == "anthropic" else "gpt-4o-mini"
        self.model = os.environ.get("MODEL", default_model)
        if real_key:
            self.base_url, self.api_key = None, real_key  # the SDK's own default address
        else:
            self.fake = FakeLLM().__enter__()
            self.base_url = self.fake.base if self.provider_name == "anthropic" else self.fake.openai_url
            self.api_key = "fake"
            print(f"No {'ANTHROPIC' if self.provider_name == 'anthropic' else 'OPENAI'}_API_KEY: using the local "
                  "fake model server.")
        return self

    def __exit__(self, *exc):
        self.tracer_provider.shutdown()  # sends the last spans before the program ends
        if self.fake:
            self.fake.__exit__(*exc)
        print(f"Done. Open {self.endpoint} → Traces to see the run (service {self.service}).")
        return False
