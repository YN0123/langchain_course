from dotenv import load_dotenv

load_dotenv()

import ollama
from langfuse import observe

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


@observe(as_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"  >>Executing get_product_price with product={product}")
    prices = {"laptop": 1300.0, "phone": 500.0, "tablet": 300.0}
    return prices.get(product, 0)


@observe(as_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tirs: bronze, silver, gold, platinum"""
    print(f"  >>Executing apply_discount(price={price}, discount_tier={discount_tier})")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23, "platinum": 34}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The name of the product to look up.",
                    }
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "The price to apply the discount to.",
                    },
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier to apply. Available tiers: bronze, silver, gold, platinum.",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]


@observe(name="ollama Chat")
def ollama_chat_traced(messages):
    """Send messages to the Ollama model and return the response."""
    response = ollama.chat(model=MODEL, messages=messages, tools=tools_for_llm)
    return response


# ---Agent Loop---


@observe(name="agent_loop")
def run_agent(question: str):
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }

    print(f"question: {question}")
    print("=" * 50)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful shopping assistant."
                "you have access to product catalog tools."
                "and a discount tool.¥n¥n"
                "STRICT_RULES - you must folloe thesr exactly:¥n"
                "1. NEVER guess or assume product prices."
                "You MUST call get_product_price first to get the real price.¥n"
                "2. Only call apply discount after you have received "
                "a real price from get_product_price. Pass the extract price"
                "returned by get_product_price - do NOT pass a made-up number.¥n"
                "3. NEVER calculate the discount yourself using math."
                "Always use the apply_discount tool to calculate the final price.¥n"
                "4. if the discount tier is not specified in the question, "
                "you MUST ask the user for it. - do NOT assume one¥n"
            ),
        },
        {"role": "user", "content": question},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"-----Iteration {iteration}-----")

        response = ollama_chat_traced(messages=messages)
        ai_message = response["message"]

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"[Tool Selected] {tool_name} with args={tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found.")
        observation = tool_to_use.invoke(tool_args)
        print(f"[Tool Observation] {observation}")

        messages.append(ai_message)
        messages.append({"role": "tool", "content": str(observation)})

    print("ERROR: Maximum iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("hello")
    print()
    result = run_agent(
        "What is the price of a laptop after applying the gold discount?"
    )
