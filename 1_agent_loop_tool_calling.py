from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from langsmith import traceable

load_dotenv()
MAX_ITERATIONS = 5


@tool
def get_product_price(product: str) -> float:
    """
    Returns the price given a product
    :param product: product name
    :returns: price given a product
    """
    print(f"Executing get_product_price for {product}")
    prices = {"laptop": 200, "mobile": 300, "desktop": 400}

    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount: str) -> float:
    """
    Applies the discount to a price
    :param price: Price to apply
    :param discount: Discount to apply
    :returns: New price
    """
    print(f"Executing apply_discount for {price}")
    discount_types = {"bronze": 5, "silver": 10, "gold": 15}
    discount = discount_types.get(discount, 0)
    return round(price * (1 - discount / 100), 2)


@traceable(name="Agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tool_dict = {t.name: t for t in tools}
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
    llm_with_tools = llm.bind_tools(tools=tools)

    print(f"Question: {question}")
    messages = [
        SystemMessage(
            content="You are a helpful assistant of a shop. You have access to a catalog of products by tool. "
            "Also you have a tool to apply discounts."
            "You must follow this rules:"
            "1. Never assume a price"
            "2. Always use your tools"
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        response = llm_with_tools.invoke(messages)
        tool_calls = response.tool_calls

        if not tool_calls:
            return response.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")

        print(f"Iteration: {iteration}")
        print(f"Tool: {tool_name}")

        tool_use = tool_dict.get(tool_name)
        tool_result = tool_use.invoke(tool_args)

        messages.append(response)
        messages.append(
            ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])
        )

    return None


if __name__ == "__main__":
    print("Starting to apply discount")
    print()

    result = run_agent(
        question="What is the price of the laptop when aplying the silver discount?"
    )
    print(result)
