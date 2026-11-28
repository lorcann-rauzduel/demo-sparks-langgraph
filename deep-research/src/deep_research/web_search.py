"""The only tool of the researchers: a web search that never raises."""

import os


def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    if os.environ.get("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        results = TavilySearch(max_results=4).invoke(query)["results"]
        rows = [(r["title"], r["url"], r["content"]) for r in results]
    else:
        # Sans clé Tavily : la bibliothèque gratuite ddgs, qui essaie trois moteurs.
        from ddgs import DDGS

        rows = []
        for backend in ("bing", "duckduckgo", "brave"):
            try:
                results = DDGS(timeout=20).text(query, max_results=4, backend=backend)
            except Exception:  # noqa: BLE001, S112 - le moteur gratuit échoue parfois, on essaie le suivant
                continue
            rows = [(r["title"], r["href"], r["body"]) for r in results]
            break
    # Un texte, jamais une exception : une exception dans un outil arrêterait l'agent.
    if not rows:
        return "No results. Try a shorter query."
    return "\n".join(f"- {title}\n  {url}\n  {text[:300]}" for title, url, text in rows)
