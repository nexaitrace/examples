"""A LlamaIndex FunctionAgent with one tool, traced to NexAITrace with OpenInference.

    python llamaindex_agent.py           a healthy run
    python llamaindex_agent.py --fail    the tool fails; LlamaIndex gives the error to the model, which still answers:
                                         NexAITrace flags the run "answered after its last tool failed"
Guide: https://nexaitrace.com/guides/llamaindex
"""

import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

from nexaitrace_setup import QUESTION, Example, weather


def get_weather(city: str) -> str:
    """Current weather for a city."""
    return weather(city)


with Example("llamaindex-example") as ex:
    LlamaIndexInstrumentor().instrument()
    # The agent streams; without include_usage the API sends no token counts, and NexAITrace shows no cost.
    llm = OpenAI(model=ex.model, api_base=ex.base_url, api_key=ex.api_key, max_retries=0,
                 additional_kwargs={"stream_options": {"include_usage": True}})
    agent = FunctionAgent(tools=[FunctionTool.from_defaults(get_weather)], llm=llm,
                          system_prompt="You answer weather questions.")

    async def ask() -> str:  # the agent runs inside an event loop
        return str(await agent.run(QUESTION))

    print(asyncio.run(ask()))
