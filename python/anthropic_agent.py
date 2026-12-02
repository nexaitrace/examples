"""Your own agent loop with the Anthropic SDK (Claude), traced to NexAITrace.

The Anthropic SDK records its own OpenTelemetry span for every model call. Because the agent loop is your own code,
add two spans of your own (GenAI conventions): one around each request (invoke_agent) and one per tool call
(execute_tool). Then NexAITrace sees the whole run, the tools and their failures.

    python anthropic_agent.py            a healthy run (ANTHROPIC_API_KEY for the real API)
    python anthropic_agent.py --fail     the tool fails: the run shows in red, with the tool's error
Guide: https://nexaitrace.com/guides/anthropic-claude
"""

import anthropic
from opentelemetry import trace

from nexaitrace_setup import QUESTION, Example, weather

TOOLS = [{"name": "get_weather", "description": "Current weather for a city",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def ask(client, model: str, question: str) -> str:
    tracer = trace.get_tracer("weather-app")
    with tracer.start_as_current_span("invoke_agent weather-agent", attributes={
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "weather-agent"}):
        messages = [{"role": "user", "content": question}]
        for _ in range(5):
            reply = client.messages.create(model=model, max_tokens=512, system="You answer weather questions.",
                                           messages=messages, tools=TOOLS)
            calls = [b for b in reply.content if b.type == "tool_use"]
            if not calls:
                return "".join(b.text for b in reply.content if b.type == "text")
            messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in reply.content]})
            results = []
            for call in calls:
                with tracer.start_as_current_span(f"execute_tool {call.name}", attributes={
                        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call.name}):
                    results.append({"type": "tool_result", "tool_use_id": call.id, "content": weather(**call.input)})
            messages.append({"role": "user", "content": results})
        raise RuntimeError("too many steps")


with Example("anthropic-example", provider="anthropic") as ex:
    client = anthropic.Anthropic(base_url=ex.base_url, api_key=ex.api_key, max_retries=0)
    print(ask(client, ex.model, QUESTION))
