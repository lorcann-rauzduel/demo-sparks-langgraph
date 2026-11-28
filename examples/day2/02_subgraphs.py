"""An agent added as a node of a parent graph.

The parent and the agent share the "messages" key. The agent, made with create_agent,
is a compiled graph. stream(subgraphs=True) shows its inner steps.
Run: uv run --env-file .env python examples/day2/02_subgraphs.py
"""

import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8
)


def multiply(a: float, b: float) -> float:
    """Multiply a by b."""
    return a * b


def add(a: float, b: float) -> float:
    """Add a and b."""
    return a + b


math_agent = create_agent(
    model, tools=[multiply, add], system_prompt="You do arithmetic with your tools."
)


# Shared key: the agent is added as a node, no wrapper
def check(state: MessagesState) -> dict:
    last = state["messages"][-1]
    print(f"    check: the agent answered {last.content!r}")
    return {}


parent = StateGraph(MessagesState)
parent.add_node("math_agent", math_agent)
parent.add_node("check", check)
parent.add_edge(START, "math_agent")
parent.add_edge("math_agent", "check")
parent.add_edge("check", END)
shared = parent.compile()


if __name__ == "__main__":
    for namespace, update in shared.stream(
        {"messages": [HumanMessage("Multiply 6 by 7, then add 8.")]},
        stream_mode="updates",
        subgraphs=True,
    ):
        for node, values in update.items():
            where = namespace[0].split(":")[0] if namespace else "parent"
            if values and "messages" in values:
                message = values["messages"][-1]
                calls = [
                    f"{c['name']}({c['args']})"
                    for c in getattr(message, "tool_calls", [])
                ]
                print(f"  [{where}] {node}: {calls or message.content}")
            else:
                print(f"  [{where}] {node}")
