"""The research graph: brief, supervisor, researchers in parallel, one writer, a fixed check.

It follows LangChain's Open Deep Research, without the clarification step,
and with a check written in code, which Open Deep Research does not have.
"""

from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send

from deep_research.report_check import find_problems
from deep_research.settings import Settings
from deep_research.state import Board, Decision, ResearchTask

COMPRESS_INSTRUCTIONS = (
    "Write the facts that answer the topic in at most 100 words. "
    "After each fact, give its URL in brackets. Use only URLs from the results. "
    "Answer in plain text without calling any tool."
)


def after_supervisor(state: Board) -> str | list[Send]:
    """One Send per topic: LangGraph runs these researchers in parallel. No topic: write the report."""
    if not state["topics"]:
        return "write_report"
    return [Send("research", {"topic": topic}) for topic in state["topics"]]


def after_check(state: Board, max_rewrites: int) -> str:
    """Back to the writer only if there is a problem and a rewrite is still allowed."""
    if state["problems"] and state["rewrites"] < max_rewrites:
        return "write_report"
    return END


def build_graph(model: BaseChatModel, settings: Settings, search: Callable[[str], str]) -> StateGraph:
    """Build the graph, not compiled: the caller chooses the checkpointer."""
    researcher = create_agent(
        model,
        tools=[search],
        middleware=[
            # Relance l'appel au modèle s'il échoue, par exemple sur un appel d'outil mal formé.
            ModelRetryMiddleware(max_retries=3),
            # La limite de recherches est dans le code, pas dans le prompt.
            ToolCallLimitMiddleware(tool_name=search.__name__, run_limit=settings.max_searches),
        ],
        system_prompt="You research one topic. Make one or two searches, then stop and say 'done'.",
    )

    def write_brief(state: Board) -> dict[str, Any]:
        question = state["messages"][-1].text  # le dernier message, celui de l'utilisateur
        brief = model.invoke(
            "Rewrite this question as a research brief of two sentences: what must be found, "
            f"and what the final answer must contain.\n\nQuestion: {question}"
        ).text
        # Avec le reducer, notes: [] n'efface rien : la clé part vide de toute façon.
        return {"brief": brief, "rounds": 0, "notes": [], "rewrites": 0, "problems": []}

    def supervisor(state: Board) -> dict[str, Any]:
        # La borne d'abord, en code : au-delà, on n'appelle même pas le modèle.
        if state["rounds"] >= settings.max_rounds:
            return {"topics": []}
        notes = "\n".join(f"- {n['topic']}: {n['summary']}" for n in state["notes"]) or "none yet"
        decision = model.with_structured_output(Decision).invoke(
            f"Brief: {state['brief']}\n\nNotes on the board:\n{notes}\n\n"
            "Decide if the notes answer the brief. If not, give at most three new precise topics "
            "that are not already covered."
        )
        topics = [] if decision.done else decision.topics[: settings.max_topics]
        return {"topics": topics, "rounds": state["rounds"] + 1}

    def research(task: ResearchTask) -> dict[str, Any]:
        result = researcher.invoke({"messages": [HumanMessage(task["topic"])]})
        # Les résultats bruts restent dans ce nœud : seule la note résumée va dans l'état.
        raw = "\n".join(m.text for m in result["messages"] if m.type == "tool")
        summary = model.invoke(
            f"Topic: {task['topic']}\n\nSearch results:\n{raw}\n\n{COMPRESS_INSTRUCTIONS}"
        ).text
        return {"notes": [{"topic": task["topic"], "summary": summary}]}

    def write_report(state: Board) -> dict[str, Any]:
        notes = "\n\n".join(f"## {n['topic']}\n{n['summary']}" for n in state["notes"])
        # Les problèmes trouvés par la vérification sont dans l'état : le rédacteur les corrige.
        fix = (
            "\nFix these problems of the previous version: " + "; ".join(state["problems"])
            if state["problems"]
            else ""
        )
        report = model.invoke(
            f"Brief: {state['brief']}\n\nNotes:\n{notes}\n\n"
            "Write the final answer in at most 200 words. Keep the URLs in brackets after each fact. "
            f"Use only facts from the notes. Answer in plain text without calling any tool.{fix}"
        ).text
        return {"report": report, "rewrites": state["rewrites"] + (1 if fix else 0)}

    def check(state: Board) -> dict[str, Any]:
        problems = find_problems(state["report"], [n["summary"] for n in state["notes"]], settings.max_words)
        if problems and state["rewrites"] < settings.max_rewrites:
            return {"problems": problems}
        # Le rapport part à l'utilisateur comme un message du modèle.
        return {"problems": problems, "messages": [AIMessage(state["report"])]}

    builder = StateGraph(Board)
    # Un appel au modèle peut échouer : LangGraph rejoue le nœud jusqu'à trois fois.
    retry = RetryPolicy(max_attempts=3)
    builder.add_node("write_brief", write_brief, retry_policy=retry)
    builder.add_node("supervisor", supervisor, retry_policy=retry)
    builder.add_node("research", research, retry_policy=retry)
    builder.add_node("write_report", write_report, retry_policy=retry)
    builder.add_node("check", check)
    builder.add_edge(START, "write_brief")
    builder.add_edge("write_brief", "supervisor")
    builder.add_conditional_edges("supervisor", after_supervisor, ["research", "write_report"])
    # Les chercheurs lancés ensemble finissent dans la même étape : le superviseur ne repart qu'une fois.
    builder.add_edge("research", "supervisor")
    builder.add_edge("write_report", "check")
    builder.add_conditional_edges(
        "check", lambda state: after_check(state, settings.max_rewrites), ["write_report", END]
    )
    return builder
