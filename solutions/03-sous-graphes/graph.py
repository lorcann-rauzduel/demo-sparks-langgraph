"""Activity solution "Sous-graphes": an agent added as a node, then a fixed step.

agent (create_agent as a node, shares "messages" with the parent) -> check (fixed step).
Run: uv run --env-file .env python solutions/03-sous-graphes/graph.py
"""

import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8
)


def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


def multiply(a: float, b: float) -> float:
    """Multiply a by b."""
    return a * b


class State(MessagesState):
    is_number: bool


agent = create_agent(
    model,
    tools=[count_words, multiply],
    system_prompt="Never count or compute yourself: always use your tools. Answer with the number only.",
)


def check(state: State) -> dict:
    """Fixed step after the agent: is the answer a number?"""
    answer = state["messages"][-1].content.strip()
    return {"is_number": answer.replace(".", "", 1).isdigit()}


builder = StateGraph(State)
builder.add_node("agent", agent)  # partage la clé messages avec le parent
builder.add_node("check", check)
builder.add_edge(START, "agent")
builder.add_edge("agent", "check")
builder.add_edge("check", END)
graph = builder.compile()

if __name__ == "__main__":
    request = "how many words in 'the graph decides the order' times three"
    for namespace, update in graph.stream(
        {"messages": [HumanMessage(request)]}, stream_mode="updates", subgraphs=True
    ):
        for node, values in update.items():
            if node == "check":
                print(f"--- check: {values}")
            elif values and "messages" in values:
                message = values["messages"][-1]
                calls = [
                    f"{c['name']}({c['args']})"
                    for c in getattr(message, "tool_calls", [])
                ]
                print(
                    f"--- {'agent/' if namespace else ''}{node}: {calls or message.content}"
                )
