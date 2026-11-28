"""The same job given to create_agent: it decides alone whether to search and what to cite."""
from langchain.agents import create_agent
from langchain.tools import tool

from common import cited_sources, model, search

searched: set[str] = set()


@tool
def search_documents(query: str) -> str:
    """Search the company documents. Each passage starts with its source file."""
    passages = search(query, k=3)
    searched.update(p["source"] for p in passages)
    return "\n\n".join(f"[{p['source']}] {p['text']}" for p in passages)


agent = create_agent(model, tools=[search_documents])
request = ("Write a welcome guide for new consultants, in French, with one short section per company policy (leave, remote work, expenses, security). "
           "Cite the source file after each paragraph, written as [file.md].")
result = agent.invoke({"messages": [{"role": "user", "content": request}]})

calls = [c["name"] for m in result["messages"] for c in (getattr(m, "tool_calls", None) or [])]
draft = result["messages"][-1].content
print("tool calls     :", calls)
print("cited sources  :", sorted(cited_sources(draft)))
print("found by search:", sorted(searched))
print("cited but never found:", sorted(cited_sources(draft) - searched))
print("---\n" + draft)
