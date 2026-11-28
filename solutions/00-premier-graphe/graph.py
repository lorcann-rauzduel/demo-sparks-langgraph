"""A graph without any model: three nodes, fixed edges, a field that is overwritten and a field that accumulates."""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    text: str                                 # overwritten by each node
    log: Annotated[list[str], operator.add]   # accumulated


def first(state: State) -> dict:
    return {"text": state["text"] + " -> first", "log": ["first"]}


def second(state: State) -> dict:
    return {"text": state["text"] + " -> second", "log": ["second"]}


def third(state: State) -> dict:
    return {"text": state["text"] + " -> third", "log": ["third"]}


builder = StateGraph(State)
builder.add_node("first", first)
builder.add_node("second", second)
builder.add_node("third", third)
builder.add_edge(START, "first")
builder.add_edge("first", "second")
builder.add_edge("second", "third")
builder.add_edge("third", END)
graph = builder.compile()

if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    print(graph.invoke({"text": "start", "log": []}))
