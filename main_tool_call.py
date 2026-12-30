import json

from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from langchain_tavily import TavilySearch

tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return tavily.search(query, max_results=3)


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {"messages": [HumanMessage(content="What is the weather in Tokyo?")]}
    )

    # Option 1: Readable step-by-step output
    for msg in result["messages"]:
        msg.pretty_print()

    # Option 2: Pretty JSON (uncomment to use instead)
    # print(
    #     json.dumps(
    #         result,
    #         indent=2,
    #         default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o),
    #     )
    # )


if __name__ == "__main__":
    main()