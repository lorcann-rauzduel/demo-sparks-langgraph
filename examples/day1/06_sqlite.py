"""The same graph with a SQLite checkpointer: the history survives a restart."""
import sqlite3
from importlib import import_module

from langgraph.checkpoint.sqlite import SqliteSaver

builder = import_module("04_correction_loop").builder

connection = sqlite3.connect("checkpoints.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(connection))

config = {"configurable": {"thread_id": "leave-sqlite"}}
if not graph.get_state(config).values:
    graph.invoke({"topic": "Leave"}, config)
print("checkpoints on disk:", len(list(graph.get_state_history(config))))
