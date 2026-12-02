"""A Pydantic AI agent with one tool, using Pydantic AI's built-in OpenTelemetry (no Logfire account needed).

    python pydantic_ai_agent.py          a healthy run
    python pydantic_ai_agent.py --fail   the tool fails: the run shows in red, with the tool's error
Guide: https://nexaitrace.com/guides/pydantic-ai
"""

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from nexaitrace_setup import QUESTION, Example, weather

with Example("pydantic-ai-example") as ex:
    Agent.instrument_all()  # uses the global tracer provider set up by Example
    model = OpenAIChatModel(ex.model, provider=OpenAIProvider(base_url=ex.base_url, api_key=ex.api_key))
    agent = Agent(model, name="weather-agent", instructions="You answer weather questions.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Current weather for a city."""
        return weather(city)

    print(agent.run_sync(QUESTION).output)
