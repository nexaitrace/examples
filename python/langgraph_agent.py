"""A LangChain / LangGraph agent with one tool, traced to NexAITrace with OpenLLMetry's LangChain instrumentor.

    python langgraph_agent.py            a healthy run: model -> tool -> model -> answer
    python langgraph_agent.py --fail     the tool fails: the run shows in red, with the tool's error
Guide: https://nexaitrace.com/guides/langgraph
"""

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from opentelemetry.instrumentation.langchain import LangchainInstrumentor

from nexaitrace_setup import QUESTION, Example, weather


@tool
def get_weather(city: str) -> str:
    """Current weather for a city."""
    return weather(city)


with Example("langgraph-example") as ex:
    LangchainInstrumentor().instrument()
    model = ChatOpenAI(model=ex.model, base_url=ex.base_url, api_key=ex.api_key, max_retries=0)
    agent = create_agent(model, tools=[get_weather], system_prompt="You answer weather questions.")
    reply = agent.invoke({"messages": [{"role": "user", "content": QUESTION}]})
    print(reply["messages"][-1].content)
