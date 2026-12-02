"""An OpenAI Agents SDK agent with one tool, traced to NexAITrace (OpenInference) instead of OpenAI's dashboard.

    python openai_agents_sdk.py          a healthy run
    python openai_agents_sdk.py --fail   the tool fails; by default the SDK gives the error to the model, which still
                                         answers: NexAITrace flags the run "answered after its last tool failed"
Guide: https://nexaitrace.com/guides/openai-agents-sdk
"""

from agents import Agent, Runner, function_tool, set_default_openai_client
from openai import AsyncOpenAI
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

from nexaitrace_setup import QUESTION, Example, weather


@function_tool
def get_weather(city: str) -> str:
    """Current weather for a city."""
    return weather(city)


with Example("openai-agents-example") as ex:
    OpenAIAgentsInstrumentor().instrument()  # replaces the SDK's own exporter: nothing goes to OpenAI's dashboard
    set_default_openai_client(AsyncOpenAI(base_url=ex.base_url, api_key=ex.api_key, max_retries=0),
                              use_for_tracing=False)
    agent = Agent(name="weather-agent", instructions="You answer weather questions.", model=ex.model,
                  tools=[get_weather])
    print(Runner.run_sync(agent, QUESTION).final_output)
