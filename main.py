from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()


class Source(BaseModel):
    """
    Schema Source used by the agent
    """

    url: str = Field(description="URL of the source")


class AgentResponse(BaseModel):
    """
    Schema Agent response
    """

    answer: str = Field(description="Agents Answer to the query")
    sources: List[Source] = Field(
        default_factory=list,
        description="Sources that the agent used to generate the answer",
    )


@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet
    :param query: query to search for
    :returns: search result
    """
    return "Last trump's act"


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
tools = [search]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="Tell me news about trump")]}
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
