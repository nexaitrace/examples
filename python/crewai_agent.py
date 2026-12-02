"""A CrewAI crew with one tool, traced to NexAITrace with OpenInference, with CrewAI's own telemetry switched off.

Install CrewAI in its own environment (it needs older openai and pydantic versions): see requirements-crewai.txt.

    python crewai_agent.py               a healthy run
    python crewai_agent.py --fail        the tool fails; CrewAI gives the error to the agent, which still answers:
                                         NexAITrace flags the run "answered after its last tool failed"
Guide: https://nexaitrace.com/guides/crewai
"""

import os

# Otherwise CrewAI sends anonymous usage data to CrewAI, and LiteLLM (inside CrewAI) downloads its model price list
# at start-up. Set before crewai is imported.
for _name, _value in {"CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_DISABLE_TRACKING": "true",
                      "CREWAI_TRACING_ENABLED": "false", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}.items():
    os.environ.setdefault(_name, _value)

from crewai import LLM, Agent, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402
from openinference.instrumentation.crewai import CrewAIInstrumentor  # noqa: E402
from openinference.instrumentation.openai import OpenAIInstrumentor  # noqa: E402

from nexaitrace_setup import Example, weather  # noqa: E402


@tool("get_weather")
def get_weather(city: str) -> str:
    """Current weather for a city."""
    return weather(city)


with Example("crewai-example") as ex:
    CrewAIInstrumentor().instrument()
    OpenAIInstrumentor().instrument()  # CrewAI calls OpenAI models through the OpenAI SDK
    llm = LLM(model=ex.model, base_url=ex.base_url, api_key=ex.api_key)
    agent = Agent(role="Weather reporter", goal="Answer weather questions accurately", backstory="You report the weather.",
                  tools=[get_weather], llm=llm, max_iter=3, verbose=False)
    task = Task(description="What's the weather in {city}?", expected_output="A one-line weather report", agent=agent)
    print(Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"city": "Paris"}).raw)
