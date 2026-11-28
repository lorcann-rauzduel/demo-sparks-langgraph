"""Activity solution: a supervisor that delegates to two subagents called as tools.

Each subagent gets only its task, works in its own context, and returns only its final answer.
Run: uv run --env-file .env python solutions/04-sous-agent/graph.py ["question"]
"""

import os
import sys

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

model = init_chat_model(os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8, timeout=60)


def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    from ddgs import DDGS

    for backend in ("bing", "duckduckgo", "brave"):
        try:
            results = DDGS(timeout=20).text(query, max_results=4, backend=backend)
        except Exception:  # noqa: BLE001, S112 - le moteur gratuit échoue parfois, on essaie le suivant
            continue
        return "\n".join(f"- {r['title']}\n  {r['href']}\n  {r['body'][:300]}" for r in results)
    return "No results. Try a shorter query."


def multiply(a: float, b: float) -> float:
    """Multiply a by b."""
    return a * b


def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return a / b


researcher = create_agent(
    model,
    tools=[web_search],
    system_prompt="You find one fact on the web. Answer with the fact, a number if asked, and its URL.",
    middleware=[ModelRetryMiddleware(max_retries=3), ToolCallLimitMiddleware(tool_name="web_search", run_limit=2)],
)
calculator = create_agent(
    model,
    tools=[multiply, divide],
    system_prompt="You compute with your tools only. Answer with the result.",
    middleware=[ModelRetryMiddleware(max_retries=3)],
)


def run(agent, name: str, task: str) -> str:
    result = agent.invoke({"messages": [HumanMessage(task)]})  # le sous-agent ne reçoit que sa tâche
    print(f"    [{name}] {task!r}: {len(result['messages'])} messages kept inside")
    return result["messages"][-1].text  # seule la réponse finale remonte


@tool
def ask_researcher(task: str) -> str:
    """Find one precise fact on the web, with its source. Give a self-contained task."""
    return run(researcher, "researcher", task)


@tool
def ask_calculator(task: str) -> str:
    """Do an arithmetic computation. Give the numbers in the task."""
    return run(calculator, "calculator", task)


supervisor = create_agent(
    model,
    tools=[ask_researcher, ask_calculator],
    system_prompt=(
        "You answer by delegating. Facts come from ask_researcher, every computation from ask_calculator. "
        "Never compute or recall facts yourself. Answer in two sentences and cite the source URL."
    ),
)

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "How many times larger is the population of France than that of Belgium?"
    for update in supervisor.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, values in update.items():
            message = values["messages"][-1]
            calls = [f"{c['name']}({c['args']})" for c in getattr(message, "tool_calls", [])]
            print(f"--- {node}: {calls or message.text[:500]}")
