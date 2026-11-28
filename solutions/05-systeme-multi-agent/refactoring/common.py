"""Shared pieces of the two research graphs: the model and the real tools."""

import os
import re
import urllib.request

from langchain.chat_models import init_chat_model

model = init_chat_model(os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=2)
QUESTION = "Compare LangGraph, CrewAI and AutoGen on license, persistence of state and streaming support."


def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    from ddgs import DDGS

    for backend in ("bing", "duckduckgo", "brave"):
        try:
            results = DDGS(timeout=20).text(query, max_results=4, backend=backend)
        except Exception:  # noqa: BLE001, S112
            continue
        return "\n".join(f"- {r['title']}\n  {r['href']}\n  {r['body'][:300]}" for r in results)
    return "No results. Try a shorter query."


def download_page(url: str) -> str:
    """Download a web page and return its first 3000 characters of text."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(request, timeout=20).read().decode("utf-8", "ignore")
    return re.sub(r"<[^>]+>|\s+", " ", html)[:3000]


def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


def extract_urls(text: str) -> list[str]:
    """Return the URLs found in a text."""
    return re.findall(r"https?://[^\s\])>,]+", text)


def make_table(rows: list[list[str]]) -> str:
    """Format rows as a Markdown table; the first row is the header."""
    lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([lines[0], "|" + "---|" * len(rows[0]), *lines[1:]])
