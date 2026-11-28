"""Terminal entry point: run a research, or resume one that stopped in the middle.

uv run --env-file .env deep-research "question" [--thread ID]
uv run --env-file .env deep-research --resume --thread ID
"""

import argparse
import sqlite3

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from deep_research.graph import build_graph
from deep_research.settings import Settings
from deep_research.web_search import web_search

DEFAULT_QUESTION = "Which companies say they use DSPy in production, and for what?"


def main() -> None:
    parser = argparse.ArgumentParser(prog="deep-research")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--thread", default="default", help="one thread per research")
    parser.add_argument("--resume", action="store_true", help="resume the thread where it stopped")
    args = parser.parse_args()

    settings = Settings.from_env()
    model = init_chat_model(settings.model, temperature=0, max_retries=8, timeout=60)
    # Les checkpoints vont dans un fichier SQLite : ils survivent à un arrêt du programme.
    checkpointer = SqliteSaver(sqlite3.connect(settings.checkpoint_db, check_same_thread=False))
    app = build_graph(model, settings, web_search).compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": args.thread}}

    if args.resume:
        # invoke ou stream avec None : LangGraph repart du dernier checkpoint du thread.
        print(f"resuming thread {args.thread!r}, next: {app.get_state(config).next}")
        start = None
    else:
        start = {"messages": [HumanMessage(args.question)]}

    for update in app.stream(start, config, stream_mode="updates"):
        for node, values in update.items():
            print(describe(node, values))
    print("\n" + app.get_state(config).values["report"])


def describe(node: str, values: dict | None) -> str:
    """One line per node, to follow the run in the terminal."""
    values = values or {}
    if node == "supervisor":
        return f"--- supervisor (round {values.get('rounds', 'max')}): {values.get('topics') or 'done'}"
    if node == "research":
        note = values["notes"][0]
        return f"--- research: {note['topic']!r}, note of {len(note['summary'].split())} words"
    if node == "check":
        return f"--- check: {values['problems'] or 'ok'}"
    return f"--- {node}"


if __name__ == "__main__":
    main()
