"""Solution of the activity "Chaîne dans un nœud".

classify (an LCEL chain called inside a node) -> check (fixed step in Python).
The compiled graph is run with batch on three requests.
Run from the repository root: uv run --env-file .env python solutions/03a-chaine-noeud/graph.py
"""

import os
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8
)
CATEGORIES = ["billing", "technical", "account", "other"]


class State(TypedDict):
    request: str
    category: str
    valid: bool


chain = (
    ChatPromptTemplate.from_template(
        "Classify this support request into one of: billing, technical, account, other. "
        "Answer with the category only.\n\n{request}"
    )
    | model
    | StrOutputParser()
)


def classify(state: State) -> dict:
    return {"category": chain.invoke(state).strip().lower()}


def check(state: State) -> dict:
    """Fixed step: is the category one of the allowed values?"""
    return {"valid": state["category"] in CATEGORIES}


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("check", check)
builder.add_edge(START, "classify")
builder.add_edge("classify", "check")
builder.add_edge("check", END)
graph = builder.compile()

if __name__ == "__main__":
    requests = [
        "I was charged twice for my subscription this month.",
        "The app crashes when I open the settings page.",
        "How do I change the email address of my account?",
    ]
    for state in graph.batch([{"request": r} for r in requests]):
        print(f"{state['category']:<10} valid={state['valid']}  <- {state['request']}")
