"""Subagent pattern: a supervisor agent calls a research agent as a tool.

The research agent gets only the topic, searches the web in its own context,
and returns a short summary with its sources. The supervisor never sees the raw search results.
Run: uv run --env-file .env python examples/day2/03_research_subagent.py
"""

import os

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8
)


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


researcher = create_agent(
    model,
    tools=[web_search],
    # Relance si le modèle produit un appel d'outil invalide, et deux recherches au plus.
    middleware=[
        ModelRetryMiddleware(max_retries=3),
        ToolCallLimitMiddleware(tool_name="web_search", run_limit=2),
    ],
    name="researcher",
    system_prompt=(
        "You research one topic. Make at most two searches. "
        "Answer in at most 120 words, then list the URLs you used."
    ),
)


@tool
def research(topic: str) -> str:
    """Research one precise topic on the web and return a short summary with sources."""
    result = researcher.invoke({"messages": [HumanMessage(topic)]})
    searches = sum(1 for m in result["messages"] if m.type == "tool")
    print(
        f"    [researcher] {topic!r}: {len(result['messages'])} messages, {searches} searches"
    )
    # Seul le dernier message remonte au superviseur.
    return result["messages"][-1].text


supervisor = create_agent(
    model,
    tools=[research],
    system_prompt=(
        "You answer questions that need recent facts. You never answer from memory. "
        "Split the question into one to three precise topics and call research once per topic, "
        "then answer in at most 150 words and cite the URLs."
    ),
)

if __name__ == "__main__":
    question = "What are the current LangGraph options for a subgraph's checkpointer, and when should each be used?"
    for update in supervisor.stream(
        {"messages": [HumanMessage(question)]}, stream_mode="updates"
    ):
        for node, values in update.items():
            message = values["messages"][-1]
            calls = [
                f"{c['name']}({c['args']})" for c in getattr(message, "tool_calls", [])
            ]
            text = calls or message.text[:600]
            print(f"--- {node}: {text}")
