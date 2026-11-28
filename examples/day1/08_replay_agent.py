"""Time travel on the hand-built agent: read the history, replay from a past checkpoint, then fork it.

Same steps as LangChain Academy, module 3, "time-travel" notebook.
Run: uv run --env-file ../../.env python 08_replay_agent.py
"""
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from importlib import import_module

builder = import_module("07_agent_graph").builder
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "1"}}


def last(values: dict) -> str:
    message = values["messages"][-1] if values.get("messages") else None
    if message is None:
        return "-"
    calls = [f"{c['name']}({c['args']})" for c in getattr(message, "tool_calls", [])]
    return str(calls or message.content)[:60]


# 1. Run once with a checkpointer.
graph.invoke({"messages": [HumanMessage("Multiply 2 by 3.")]}, config)

# 2. Read the history, newest first: one checkpoint per super-step.
history = list(graph.get_state_history(config))
print("=== history")
for snapshot in history:
    print(f"step={snapshot.metadata['step']:>2}  next={snapshot.next}  last={last(snapshot.values)}")

# 3. Replay from the checkpoint taken just before the model's first call.
before_model = next(s for s in history if s.next == ("assistant",) and s.metadata["step"] == 0)
print("\n=== replay from step 0, checkpoint", before_model.config["configurable"]["checkpoint_id"][:13])
for update in graph.stream(None, before_model.config, stream_mode="updates"):
    for node, values in update.items():
        print(f"--- {node}: {last(values)}")

# 4. Fork: change the question at that checkpoint, then continue from the new checkpoint.
human = before_model.values["messages"][0]
fork_config = graph.update_state(before_model.config, {"messages": [HumanMessage("Multiply 5 by 3.", id=human.id)]})
print("\n=== fork, new checkpoint", fork_config["configurable"]["checkpoint_id"][:13])
for update in graph.stream(None, fork_config, stream_mode="updates"):
    for node, values in update.items():
        print(f"--- {node}: {last(values)}")

print("\n=== checkpoints in the thread:", len(list(graph.get_state_history(config))))
