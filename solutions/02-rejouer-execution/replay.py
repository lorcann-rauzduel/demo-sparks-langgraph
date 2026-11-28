"""Time travel on a hand-built agent: history, replay from a past checkpoint, fork with a modified state.

Run: uv run --env-file .env python solutions/02-rejouer-execution/replay.py
"""
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


tools = [count_words]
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
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "1"}}


def show(update: dict) -> None:
    for node, values in update.items():
        message = values["messages"][-1]
        calls = [f"{c['name']}({c['args']})" for c in getattr(message, "tool_calls", [])]
        print(f"--- {node}: {calls or message.content}")


graph.invoke({"messages": [HumanMessage("How many words are in 'one two three'?")]}, config)

print("=== history, newest first")
history = list(graph.get_state_history(config))
for snapshot in history:
    last = snapshot.values.get("messages", [])[-1:]
    print(snapshot.metadata["step"], snapshot.next, [m.content or m.tool_calls for m in last])

before_model = history[-2]  # step 0: the request is in the state, the model is next
print("\n=== replay from step", before_model.metadata["step"])
for update in graph.stream(None, before_model.config, stream_mode="updates"):
    show(update)

human = before_model.values["messages"][0]
fork_config = graph.update_state(
    before_model.config, {"messages": [HumanMessage("How many words are in 'a b c d e f'?", id=human.id)]}
)
print("\n=== fork")
for update in graph.stream(None, fork_config, stream_mode="updates"):
    show(update)

print("\ncheckpoints in the thread:", len(list(graph.get_state_history(config))))
