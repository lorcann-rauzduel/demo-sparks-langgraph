"""One section of the guide as a graph: search (data step), write (model step), check (fixed step)."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common import check_draft, model, search


class State(TypedDict):
    topic: str
    passages: list[dict]
    draft: str
    problems: list[str]


def search_documents(state: State) -> dict:
    return {"passages": search(state["topic"], k=3)}


def write_section(state: State) -> dict:
    context = "\n\n".join(f"[{p['source']}] {p['text']}" for p in state["passages"])
    answer = model.invoke(
        f"Write the section '{state['topic']}' of a welcome guide for new consultants, in French, "
        f"2 short paragraphs, using only these passages:\n{context}\n"
        "End each paragraph with its source file written as [file.md].")
    return {"draft": answer.content}


def check_sources(state: State) -> dict:
    return {"problems": check_draft(state["draft"], state["passages"])}


builder = StateGraph(State)
builder.add_node("search_documents", search_documents)
builder.add_node("write_section", write_section)
builder.add_node("check_sources", check_sources)
builder.add_edge(START, "search_documents")
builder.add_edge("search_documents", "write_section")
builder.add_edge("write_section", "check_sources")
builder.add_edge("check_sources", END)
graph = builder.compile()

if __name__ == "__main__":
    import sys
    topic = sys.argv[1] if len(sys.argv) > 1 else "Remote work"
    for step in graph.stream({"topic": topic}, stream_mode="updates"):
        for node, update in step.items():
            print(f"--- {node}: {sorted(update)}")
    final = graph.invoke({"topic": topic})
    print("problems:", final["problems"] or "none")
    print(final["draft"])
