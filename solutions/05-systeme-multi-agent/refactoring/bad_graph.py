"""A research graph that works but ignores the good practices of the afternoon.

Its Mermaid diagram and state fields are in ../schema-a-refaire/ (written by export.py).
Run: uv run --env-file .env python solutions/05-systeme-multi-agent/refactoring/bad_graph.py
"""

import operator
from typing import Annotated

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Send

from common import (
    QUESTION,
    count_words,
    download_page,
    extract_urls,
    make_table,
    model,
    web_search,
)

CHECKPOINTER = "aucun : un plantage fait tout recommencer"


class State(MessagesState):
    criteria: list[str]
    sections: Annotated[list[str], operator.add]
    report: str


# Un seul agent qui cherche, lit, compte, met en forme et rédige.
assistant = create_agent(
    model,
    tools=[web_search, download_page, count_words, extract_urls, make_table],
    system_prompt="You research, compare, format and write. Use your tools as much as needed.",
)


def plan(state: State) -> dict:
    text = model.invoke(
        f"List the comparison criteria in this question, one per line:\n{state['messages'][0].content}"
    ).text
    return {"criteria": [line.strip("-• ").strip() for line in text.splitlines() if line.strip()]}


def need_more(state: State):
    # Le modèle décide seul s'il faut continuer : aucune limite de tours.
    answer = model.invoke(
        "Here is the research so far. Is it enough to answer the question? Answer yes or no.\n\n"
        + "\n".join(m.text for m in state["messages"])
    ).text.lower()
    if "yes" not in answer:
        return "assistant"
    return [Send("write_section", {"criterion": c, "messages": state["messages"]}) for c in state["criteria"]]


def write_section(task: dict) -> dict:
    # Chaque rédacteur relit tous les résultats bruts et écrit sa partie de son côté.
    raw = "\n".join(m.text for m in task["messages"])
    text = model.invoke(f"Write the section of the report about '{task['criterion']}' from this research:\n{raw}").text
    return {"sections": [text]}


def assemble(state: State) -> dict:
    return {"report": "\n\n".join(state["sections"])}


def maybe_verify(state: State):
    # La vérification n'a lieu que si le modèle le juge utile.
    answer = model.invoke(f"Should this report be fact-checked? Answer yes or no.\n\n{state['report']}").text.lower()
    return "verify" if "yes" in answer else END


def verify(state: State) -> dict:
    checked = model.invoke(f"Fact-check and correct this report:\n\n{state['report']}").text
    return {"report": checked}


builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("assistant", assistant)
builder.add_node("write_section", write_section)
builder.add_node("assemble", assemble)
builder.add_node("verify", verify)
builder.add_edge(START, "plan")
builder.add_edge("plan", "assistant")
builder.add_conditional_edges("assistant", need_more, ["assistant", "write_section"])
builder.add_edge("write_section", "assemble")
builder.add_conditional_edges("assemble", maybe_verify, ["verify", END])
builder.add_edge("verify", END)
graph = builder.compile()

if __name__ == "__main__":
    for update in graph.stream({"messages": [HumanMessage(QUESTION)]}, stream_mode="updates"):
        for node, values in update.items():
            size = sum(len(m.text) for m in values.get("messages", [])) if values else 0
            print(f"--- {node}: {list(values) if values else ''} {f'({size} characters of messages)' if size else ''}")
            if node in ("assemble", "verify"):
                print(values["report"][:1500])
