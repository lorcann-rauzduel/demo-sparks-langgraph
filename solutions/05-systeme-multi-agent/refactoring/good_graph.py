"""The same research task, redesigned with the good practices of the afternoon.

Its Mermaid diagram and state fields are in ./corrige/ (written by export.py).
Run: uv run --env-file .env python solutions/05-systeme-multi-agent/refactoring/good_graph.py
"""

import operator
import re
import sqlite3
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send
from pydantic import BaseModel, Field

from common import QUESTION, model, web_search

MAX_ROUNDS = 2
MAX_REWRITES = 1
CHECKPOINTER = "SqliteSaver (fichier research.db), un thread par recherche"


class Board(TypedDict):
    question: str
    brief: str
    criteria: list[str]
    topics: list[str]
    notes: Annotated[list[dict], operator.add]
    rounds: int
    report: str
    missing: list[str]
    rewrites: int


class Plan(BaseModel):
    brief: str = Field(description="Two sentences: what must be found and what the answer must contain.")
    criteria: list[str] = Field(description="The comparison criteria, short names.")


class Decision(BaseModel):
    done: bool
    topics: list[str] = Field(default_factory=list, description="At most three new precise topics.")


# Un chercheur spécialisé : un seul outil, deux recherches au plus, relance si l'appel échoue.
researcher = create_agent(
    model,
    tools=[web_search],
    system_prompt="You research one topic. Make one or two searches, then stop and say 'done'.",
    middleware=[
        ModelRetryMiddleware(max_retries=3),
        ToolCallLimitMiddleware(tool_name="web_search", run_limit=2),
    ],
)


def write_brief(state: Board) -> dict:
    plan = model.with_structured_output(Plan).invoke(f"Question: {state['question']}")
    return {
        "brief": plan.brief,
        "criteria": plan.criteria,
        "rounds": 0,
        "rewrites": 0,
        "notes": [],
    }


def supervisor(state: Board) -> dict:
    if state["rounds"] >= MAX_ROUNDS:  # borne écrite dans le code
        return {"topics": []}
    if not state["notes"]:  # premier tour : un sujet par critère, décidé par le code
        question = state["question"]
        return {
            "topics": [f"{c} — {question}" for c in state["criteria"]][:3],
            "rounds": 1,
        }
    notes = "\n".join(f"- {n['topic']}: {n['summary']}" for n in state["notes"]) or "none yet"
    decision = model.with_structured_output(Decision).invoke(
        f"Brief: {state['brief']}\nNotes:\n{notes}\nAre the notes enough? If not, give new topics."
    )
    return {
        "topics": [] if decision.done else decision.topics[:3],
        "rounds": state["rounds"] + 1,
    }


def assign(state: Board):
    if not state["topics"]:
        return "write_report"
    return [Send("research", {"topic": t}) for t in state["topics"]]


def research(task: dict) -> dict:
    result = researcher.invoke({"messages": [HumanMessage(task["topic"])]})
    raw = "\n".join(m.text for m in result["messages"] if m.type == "tool")
    summary = model.invoke(
        f"Topic: {task['topic']}\nResults:\n{raw}\n\nWrite the facts in at most 80 words, "
        "each followed by its URL in brackets. Use only URLs from the results. Answer in plain text."
    ).text
    return {"notes": [{"topic": task["topic"], "summary": summary}]}  # seule la note va au tableau


def write_report(state: Board) -> dict:
    notes = "\n\n".join(f"## {n['topic']}\n{n['summary']}" for n in state["notes"])
    fix = f"\nThe previous version missed: {', '.join(state['missing'])}." if state.get("missing") else ""
    report = model.invoke(
        f"Brief: {state['brief']}\nCriteria: {', '.join(state['criteria'])}\nNotes:\n{notes}\n\n"
        "Write a comparison table with one row per criterion, then one sentence per criterion "
        f"with its URL in brackets. Use only facts from the notes. Answer in plain text.{fix}"
    ).text
    return {"report": report, "rewrites": state["rewrites"] + (1 if fix else 0)}


def check(state: Board) -> dict:
    # Vérification fixe, sans modèle : chaque critère est traité et au moins une source est citée.
    text = state["report"].lower()
    missing = [c for c in state["criteria"] if c.lower() not in text]
    if not re.search(r"https?://", text):
        missing.append("sources")
    return {"missing": missing}


def after_check(state: Board):
    return "write_report" if state["missing"] and state["rewrites"] < MAX_REWRITES else END


retry = RetryPolicy(max_attempts=3)
builder = StateGraph(Board)
builder.add_node("write_brief", write_brief, retry_policy=retry)
builder.add_node("supervisor", supervisor, retry_policy=retry)
builder.add_node("research", research, retry_policy=retry)
builder.add_node("write_report", write_report, retry_policy=retry)
builder.add_node("check", check)
builder.add_edge(START, "write_brief")
builder.add_edge("write_brief", "supervisor")
builder.add_conditional_edges("supervisor", assign, ["research", "write_report"])
builder.add_edge("research", "supervisor")
builder.add_edge("write_report", "check")
builder.add_conditional_edges("check", after_check, ["write_report", END])
graph = builder.compile()

if __name__ == "__main__":
    final = {}
    app = builder.compile(checkpointer=SqliteSaver(sqlite3.connect("research.db", check_same_thread=False)))
    config = {"configurable": {"thread_id": "comparison"}}
    for update in app.stream({"question": QUESTION}, config, stream_mode="updates"):
        for node, values in update.items():
            shown = {k: v for k, v in values.items() if k not in ("report", "notes", "brief")}
            if node == "research":
                shown = f"note of {len(values['notes'][0]['summary'].split())} words on {values['notes'][0]['topic']!r}"
            print(f"--- {node}: {shown}")
            final.update(values)
    print("\n" + final["report"][:2500])
