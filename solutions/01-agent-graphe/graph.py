"""Agent built by hand as a graph: model node, tool node, tools_condition and the edge back to the model.

Run: uv run --env-file .env python solutions/01-agent-graphe/graph.py "How many words are in 'the graph decides the order'? Then multiply that by 3."
Studio: uv run langgraph dev
"""
import os
import sys

from langchain.chat_models import init_chat_model
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


def multiply(a: float, b: float) -> float:
    """Multiply a by b."""
    return a * b


tools = [count_words, multiply]
model = init_chat_model(os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8)
model_with_tools = model.bind_tools(tools)


def assistant(state: MessagesState) -> dict:
    return {"messages": [model_with_tools.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")
graph = builder.compile()

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "How many words are in 'the graph decides the order'? Then multiply that by 3."
    print(graph.get_graph().draw_mermaid())
    for update in graph.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
        for node, values in update.items():
            message = values["messages"][-1]
            calls = [f"{c['name']}({c['args']})" for c in getattr(message, "tool_calls", [])]
            print(f"--- {node}: {calls or message.content}")
