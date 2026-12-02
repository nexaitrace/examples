"""A Semantic Kernel agent with one function, using Semantic Kernel's built-in GenAI telemetry.

    python semantic_kernel_agent.py          a healthy run
    python semantic_kernel_agent.py --fail   the function fails; Semantic Kernel gives the error to the model, which
                                             still answers: NexAITrace flags the run "answered after its last tool
                                             failed"
Guide: https://nexaitrace.com/guides/semantic-kernel
"""

import asyncio
import os

# Must be set before semantic_kernel is imported. (Not the ..._SENSITIVE variant, which records prompts.)
os.environ.setdefault("SEMANTICKERNEL_EXPERIMENTAL_GENAI_ENABLE_OTEL_DIAGNOSTICS", "true")

from openai import AsyncOpenAI  # noqa: E402
from semantic_kernel.agents import ChatCompletionAgent  # noqa: E402
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion  # noqa: E402
from semantic_kernel.functions import kernel_function  # noqa: E402

from nexaitrace_setup import QUESTION, Example, weather  # noqa: E402


class WeatherPlugin:
    @kernel_function(name="get_weather", description="Current weather for a city.")
    def get_weather(self, city: str) -> str:
        return weather(city)


async def ask(ex) -> str:
    service = OpenAIChatCompletion(ai_model_id=ex.model,
                                   async_client=AsyncOpenAI(base_url=ex.base_url, api_key=ex.api_key))
    agent = ChatCompletionAgent(service=service, name="weather-agent", instructions="You answer weather questions.",
                                plugins=[WeatherPlugin()])
    return str((await agent.get_response(messages=QUESTION)).content)


with Example("semantic-kernel-example") as ex:
    print(asyncio.run(ask(ex)))
