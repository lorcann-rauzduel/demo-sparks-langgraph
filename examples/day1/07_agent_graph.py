"""An agent built by hand as a graph: a model node, a tool node, and a loop between them.

Same structure as LangChain Academy, module 1, "agent" notebook.
Run: uv run --env-file ../../.env python 07_agent_graph.py "Multiply 3 by 4, then add 5, then divide by 2."
"""
import os
import sys

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def multiply(a: float, b: float) -> float:
    """Multiply a by b."""
    return a * b


def add(a: float, b: float) -> float:
    """Add a and b."""
    return a + b


def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return a / b


tools = [multiply, add, divide]
model = init_chat_model(os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8)
model_with_tools = model.bind_tools(tools)

SYSTEM = SystemMessage("You are an assistant that does arithmetic with the tools you are given.")


def assistant(state: MessagesState) -> dict:
    return {"messages": [model_with_tools.invoke([SYSTEM] + state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)  # tool call -> "tools", otherwise -> END
builder.add_edge("tools", "assistant")  # the loop
graph = builder.compile()

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Multiply 3 by 4, then add 5, then divide by 2."
    print(graph.get_graph().draw_mermaid())
    for update in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, values in update.items():
            message = values["messages"][-1]
            calls = [f"{c['name']}({c['args']})" for c in getattr(message, "tool_calls", [])]
            print(f"--- {node}: {calls or message.content}")
