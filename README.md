# NexAITrace examples

Small, runnable AI agents that send their traces to [NexAITrace](https://nexaitrace.com), self-hosted monitoring for
AI agents and LLM apps. Each one is a weather agent with one tool, set up the way that framework's users normally
instrument it. Run it, then open NexAITrace to see the run step by step: model calls, the tool, time, tokens and
cost. Add `--fail` to make the tool fail and see how NexAITrace shows it.

No model API key? Each example then uses a small fake model server included here (`python/fake_model.py`): real HTTP
model calls, no key, no cost, a fixed answer.

## 1. Run NexAITrace
```bash
curl -O https://nexaitrace.com/install/docker-compose.yml
curl -o .env https://nexaitrace.com/install/env.example
# in .env: NEXAITRACE_SECRET_KEY, POSTGRES_PASSWORD, NEXAITRACE_ADMIN_EMAIL, NEXAITRACE_ADMIN_PASSWORD, and
# NEXAITRACE_FIRST_PROJECT=examples with NEXAITRACE_FIRST_PROJECT_KEY=nxt_<random> (see the comments in .env)
docker compose up -d
```
Full steps: [quick start](https://nexaitrace.com/docs/quick-start). Using an AI coding agent? Point it at
[install/AGENTS.md](https://nexaitrace.com/install/AGENTS.md).

## 2. Run an example
```bash
cd python
pip install -r requirements.txt          # Python 3.10+
export NEXAITRACE_ENDPOINT=http://localhost:8000
export NEXAITRACE_KEY=nxt_...            # the project's ingestion key
python langgraph_agent.py                # add --fail for a failing run
```
PowerShell: `$env:NEXAITRACE_KEY = "nxt_..."`. Set `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`) to use a real model.

| Example | Framework and instrumentation | With `--fail` NexAITrace shows | Guide |
|---|---|---|---|
| `langgraph_agent.py` | LangChain / LangGraph, OpenLLMetry | a failed run with the tool's error | [guide](https://nexaitrace.com/guides/langgraph) |
| `openai_agents_sdk.py` | OpenAI Agents SDK, OpenInference | "answered after its last tool failed" (the SDK gives the error to the model) | [guide](https://nexaitrace.com/guides/openai-agents-sdk) |
| `pydantic_ai_agent.py` | Pydantic AI, built-in OpenTelemetry | a failed run with the tool's error | [guide](https://nexaitrace.com/guides/pydantic-ai) |
| `llamaindex_agent.py` | LlamaIndex FunctionAgent, OpenInference | "answered after its last tool failed" | [guide](https://nexaitrace.com/guides/llamaindex) |
| `anthropic_agent.py` | Anthropic SDK (Claude), its built-in OpenTelemetry + two app spans | a failed run with the tool's error | [guide](https://nexaitrace.com/guides/anthropic-claude) |
| `semantic_kernel_agent.py` | Semantic Kernel (Python), built-in GenAI telemetry | "answered after its last tool failed" | [guide](https://nexaitrace.com/guides/semantic-kernel) |
| `crewai_agent.py` | CrewAI, OpenInference (own environment: `requirements-crewai.txt`) | "answered after its last tool failed" | [guide](https://nexaitrace.com/guides/crewai) |
| `gateway_openai.py` | No OpenTelemetry: the LLM gateway (change one base URL). Needs a real `OPENAI_API_KEY` | every model call, with tokens and cost | [docs](https://nexaitrace.com/docs/gateway) |

The first seven were run against NexAITrace 0.2.4 with the fake model server (healthy and `--fail`) and recorded as
the table says. `gateway_openai.py` forwards to the real OpenAI API, so it has no fake mode.

MCP tool calls: see [`mcp/`](mcp/). More frameworks and the details of each set-up:
[nexaitrace.com/docs/frameworks](https://nexaitrace.com/docs/frameworks).

## In your own app
You only need the tracing part of `python/nexaitrace_setup.py` (a `TracerProvider` with the OTLP/HTTP exporter), or
the standard environment variables:
```bash
OTEL_SERVICE_NAME=my-agent
OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
OTEL_EXPORTER_OTLP_ENDPOINT=https://<your-nexaitrace-host>
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Bearer%20nxt_xxxxxxxx
```

## About
NexAITrace is made by NexSevai Technologies, India. These examples are MIT licensed; NexAITrace itself is
proprietary, with a free Community edition. Questions: hello@nexsevai.com
