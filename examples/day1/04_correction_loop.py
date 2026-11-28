"""The section graph plus a bounded correction loop, compiled with a checkpointer."""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from common import check_draft, model, search

MAX_ATTEMPTS = 3


class State(TypedDict):
    topic: str
    passages: list[dict]
    draft: str
    problems: list[str]
    attempts: int


def context(state: State) -> str:
    return "\n\n".join(f"[{p['source']}] {p['text']}" for p in state["passages"])


def search_documents(state: State) -> dict:
    return {"passages": search(state["topic"], k=3)}


def write_section(state: State) -> dict:
    answer = model.invoke(
        f"Write the section '{state['topic']}' of a welcome guide for new consultants, in French, "
        f"2 short paragraphs, using only these passages:\n{context(state)}\n"
        "End each paragraph with its source file written as [file.md].")
    return {"draft": answer.content, "attempts": 1}


def check_sources(state: State) -> dict:
    return {"problems": check_draft(state["draft"], state["passages"])}


def rewrite_section(state: State) -> dict:
    answer = model.invoke(
        f"Passages:\n{context(state)}\n\nDraft:\n{state['draft']}\n\n"
        f"The check found these problems: {state['problems']}\n"
        "Rewrite the draft to fix them, in French. End each paragraph with its source file written as [file.md].")
    return {"draft": answer.content, "attempts": state["attempts"] + 1}


def after_check(state: State) -> str:
    if not state["problems"]:
        return END
    if state["attempts"] >= MAX_ATTEMPTS:
        return END
    return "rewrite_section"


builder = StateGraph(State)
builder.add_node("search_documents", search_documents)
builder.add_node("write_section", write_section)
builder.add_node("check_sources", check_sources)
builder.add_node("rewrite_section", rewrite_section)
builder.add_edge(START, "search_documents")
builder.add_edge("search_documents", "write_section")
builder.add_edge("write_section", "check_sources")
builder.add_conditional_edges("check_sources", after_check, ["rewrite_section", END])
builder.add_edge("rewrite_section", "check_sources")
graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    import sys
    topic = sys.argv[1] if len(sys.argv) > 1 else "Leave"
    config = {"configurable": {"thread_id": f"section-{topic}"}}
    for step in graph.stream({"topic": topic}, config, stream_mode="updates"):
        for node, update in step.items():
            print(f"--- {node}: attempts={update.get('attempts', '')} problems={update.get('problems', '')}")
    final = graph.get_state(config).values
    print("problems:", final["problems"] or "none", "| attempts:", final["attempts"])
    print(final["draft"])
