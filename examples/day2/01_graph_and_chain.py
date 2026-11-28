"""An LCEL chain called inside a node of a graph.

The compiled graph is a Runnable: it has invoke, stream and batch, like a chain.
Run: uv run --env-file .env python examples/day2/01_graph_and_chain.py
"""

import os
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8
)


class State(TypedDict):
    text: str
    summary: str
    words: int


# An LCEL chain inside a node: the prompt reads "text" from the state,
# the node puts the chain's output in "summary"
chain = (
    ChatPromptTemplate.from_template("Summarize in one short sentence:\n\n{text}")
    | model
    | StrOutputParser()
)


def summarize(state: State) -> dict:
    return {"summary": chain.invoke(state)}


def count_words(state: State) -> dict:
    return {"words": len(state["summary"].split())}


builder = StateGraph(State)
builder.add_node("summarize", summarize)
builder.add_node("count_words", count_words)
builder.add_edge(START, "summarize")
builder.add_edge("summarize", "count_words")
builder.add_edge("count_words", END)
graph = builder.compile()

if __name__ == "__main__":
    texts = [
        (
            "LangGraph runs a graph of nodes that share a state. Each node returns an update, "
            "and the edges decide which node runs next."
        ),
        "A checkpointer saves the state after each step, so a run can stop and resume later.",
    ]
    print("graph.invoke:", graph.invoke({"text": texts[0]}))
    for state in graph.batch([{"text": t} for t in texts]):
        print("graph.batch:", state["summary"], f"({state['words']} words)")
