"""Shared state: a research system in the style of LangChain's Open Deep Research.

The state is the board every node reads and writes: the brief, the notes, the round counter.
A supervisor reads the board and picks the next topics, researchers run in parallel (Send),
each one adds a compressed note to the board (reducer), and a single writer produces the report.
A fixed check (no model) verifies the report; on a problem, the writer gets one more try.
With a SQLite checkpointer, a run stopped in the middle (Ctrl+C, crash) resumes where it stopped.
Run: uv run --env-file .env python solutions/05-systeme-multi-agent/graph.py ["question"] [--thread ID]
Resume: uv run --env-file .env python solutions/05-systeme-multi-agent/graph.py --resume [--thread ID]
"""

import operator
import os
import re
import sqlite3
import sys
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send
from pydantic import BaseModel, Field

model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"),
    temperature=0,
    max_retries=8,
    timeout=60,
)
MAX_ROUNDS = 2
MAX_REWRITES = 1
URL = re.compile(r"https?://[^\s\]\)>,]+")


def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    if os.environ.get("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        results = TavilySearch(max_results=4).invoke(query)["results"]
        rows = [(r["title"], r["url"], r["content"]) for r in results]
    else:
        from ddgs import DDGS

        rows = []
        for backend in ("bing", "duckduckgo", "brave"):
            try:
                results = DDGS(timeout=20).text(query, max_results=4, backend=backend)
            except Exception:  # noqa: BLE001, S112 - le moteur gratuit échoue parfois, on essaie le suivant
                continue
            rows = [(r["title"], r["href"], r["body"]) for r in results]
            break
    if not rows:
        return "No results. Try a shorter query."
    return "\n".join(f"- {title}\n  {url}\n  {text[:300]}" for title, url, text in rows)


class Board(TypedDict):
    question: str
    brief: str
    topics: list[str]
    notes: Annotated[list[dict], operator.add]
    rounds: int
    report: str
    problems: list[str]
    rewrites: int


class ResearchTask(TypedDict):
    topic: str


class Decision(BaseModel):
    done: bool = Field(
        description="True when the notes are enough to answer the brief."
    )
    topics: list[str] = Field(
        default_factory=list, description="At most three new precise topics."
    )


researcher = create_agent(
    model,
    tools=[web_search],
    # Relance si le modèle produit un appel d'outil invalide, et deux recherches au plus.
    middleware=[
        ModelRetryMiddleware(max_retries=3),
        ToolCallLimitMiddleware(tool_name="web_search", run_limit=2),
    ],
    system_prompt="You research one topic. Make one or two searches, then stop and say 'done'.",
)


COMPRESS_INSTRUCTIONS = (
    "Write the facts that answer the topic in at most 100 words. "
    "After each fact, give its URL in brackets. Use only URLs from the results. Answer in plain text without calling any tool."
)


def compress(topic: str, raw_results: str) -> str:
    """Turn raw search results into a short note that keeps its sources."""
    return model.invoke(
        f"Topic: {topic}\n\nSearch results:\n{raw_results}\n\n{COMPRESS_INSTRUCTIONS}"
    ).text


def write_brief(state: Board) -> dict:
    brief = model.invoke(
        "Rewrite this question as a research brief of two sentences: what must be found, "
        f"and what the final answer must contain.\n\nQuestion: {state['question']}"
    ).text
    return {"brief": brief, "rounds": 0, "notes": [], "rewrites": 0, "problems": []}


def supervisor(state: Board) -> dict:
    if state["rounds"] >= MAX_ROUNDS:
        return {"topics": []}
    notes = (
        "\n".join(f"- {n['topic']}: {n['summary']}" for n in state["notes"])
        or "none yet"
    )
    decision = model.with_structured_output(Decision).invoke(
        f"Brief: {state['brief']}\n\nNotes on the board:\n{notes}\n\n"
        "Decide if the notes answer the brief. If not, give at most three new precise topics "
        "that are not already covered."
    )
    topics = [] if decision.done else decision.topics[:3]
    return {"topics": topics, "rounds": state["rounds"] + 1}


def assign(state: Board):
    if not state["topics"]:
        return "write_report"
    return [
        Send("research", {"topic": t}) for t in state["topics"]
    ]


def research(task: ResearchTask) -> dict:
    result = researcher.invoke({"messages": [HumanMessage(task["topic"])]})
    raw = "\n".join(m.text for m in result["messages"] if m.type == "tool")
    # Seule la note résumée est écrite au tableau, pas les résultats bruts.
    return {
        "notes": [{"topic": task["topic"], "summary": compress(task["topic"], raw)}]
    }


def write_report(state: Board) -> dict:
    notes = "\n\n".join(f"## {n['topic']}\n{n['summary']}" for n in state["notes"])
    # Une erreur que le modèle peut corriger : le problème est écrit dans l'état, et on revient au rédacteur.
    fix = (
        "\nFix these problems of the previous version: " + "; ".join(state["problems"])
        if state["problems"]
        else ""
    )
    report = model.invoke(
        f"Brief: {state['brief']}\n\nNotes:\n{notes}\n\n"
        "Write the final answer in at most 200 words. Keep the URLs in brackets after each fact. "
        f"Use only facts from the notes. Answer in plain text without calling any tool.{fix}"
    ).text
    return {"report": report, "rewrites": state["rewrites"] + (1 if fix else 0)}


def check(state: Board) -> dict:
    """Fixed check, written in code: sources cited, no invented URL, short enough."""
    cited = set(URL.findall(state["report"]))
    known = {u for n in state["notes"] for u in URL.findall(n["summary"])}
    problems = []
    if not cited:
        problems.append("no source is cited")
    if invented := cited - known:
        problems.append(
            f"these URLs are not in the notes: {', '.join(sorted(invented))}"
        )
    if len(state["report"].split()) > 250:
        problems.append("the answer is longer than 250 words")
    return {"problems": problems}


def after_check(state: Board):
    return (
        "write_report"
        if state["problems"] and state["rewrites"] < MAX_REWRITES
        else END
    )


builder = StateGraph(Board)
# Un appel au modèle peut échouer : LangGraph rejoue le nœud jusqu'à trois fois.
retry = RetryPolicy(max_attempts=3)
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
graph = builder.compile()  # Studio fournit sa propre persistance

if __name__ == "__main__":
    args = sys.argv[1:]
    thread = args[args.index("--thread") + 1] if "--thread" in args else "demo"
    positional = [a for a in args if not a.startswith("--") and a != thread]
    question = (
        positional[0]
        if positional
        else "Which companies say they use DSPy in production, and for what?"
    )
    # Checkpoints dans un fichier SQLite : ils survivent à l'arrêt du programme.
    app = builder.compile(
        checkpointer=SqliteSaver(
            sqlite3.connect("research.db", check_same_thread=False)
        )
    )
    config = {"configurable": {"thread_id": thread}}
    start = None if "--resume" in args else {"question": question}
    if start is None:
        print(f"resuming thread {thread!r}, next: {app.get_state(config).next}")
    for update in app.stream(start, config, stream_mode="updates"):
        for node, values in update.items():
            if node == "__metadata__":
                continue
            if node == "supervisor":
                print(
                    f"--- supervisor (round {values.get('rounds', '-')}): {values['topics'] or 'done'}"
                )
            elif node == "research":
                note = values["notes"][0]
                print(
                    f"--- research: {note['topic']!r}, note of {len(note['summary'].split())} words"
                )
            elif node == "check":
                print(f"--- check: {values['problems'] or 'ok'}")
            else:
                print(f"--- {node}")
    print("\n" + app.get_state(config).values["report"])
