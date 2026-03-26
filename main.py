from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet
    :param query: query to search for
    :returns: search result
    """
    return "News of trump"


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="Tell me news about trump")]}
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
