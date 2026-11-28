"""Supervisor and workers on a shared state.

The state is the board every node reads and writes: the brief, the notes, the round counter.
A supervisor reads the board and picks the next topics, researchers run in parallel (Send),
each one adds a short note to the board (reducer), and a single writer produces the report.
The full system, with a fixed check, retries and a checkpointer, is the solution
of the final activity: solutions/05-systeme-multi-agent/graph.py.
Run: uv run --env-file .env python examples/day2/04_deep_research.py ["question"]
"""

import operator
import os
import sys
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

# max_retries relance les erreurs passagères (réseau, limite par minute), pas un quota journalier épuisé.
# timeout : un appel bloqué échoue au bout de 60 secondes au lieu de faire attendre tout le graphe.
model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"),
    temperature=0,
    max_retries=8,
    timeout=60,
)
# La borne du superviseur est écrite dans le code, pas laissée au modèle.
MAX_ROUNDS = 5


# Une fonction Python ordinaire devient un outil quand on la passe à create_agent :
# son nom, ses paramètres et sa docstring sont ce que voit le modèle.
def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and snippets."""
    if os.environ.get("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        results = TavilySearch(max_results=4).invoke(query)["results"]
        rows = [(r["title"], r["url"], r["content"]) for r in results]
    else:
        # Sans clé Tavily, on passe par la bibliothèque gratuite ddgs, et on essaie trois moteurs.
        from ddgs import DDGS

        rows = []
        for backend in ("bing", "duckduckgo", "brave"):
            try:
                results = DDGS(timeout=20).text(query, max_results=4, backend=backend)
            except Exception:  # noqa: BLE001, S112 - le moteur gratuit échoue parfois, on essaie le suivant
                continue
            rows = [(r["title"], r["href"], r["body"]) for r in results]
            break
    # On renvoie un texte, jamais une exception : une exception dans un outil arrêterait l'agent.
    if not rows:
        return "No results. Try a shorter query."
    return "\n".join(f"- {title}\n  {url}\n  {text[:300]}" for title, url, text in rows)


# Le tableau partagé : tous les nœuds du graphe principal lisent et écrivent cet état.
# Hériter de MessagesState ajoute la clé messages, l'échange avec l'utilisateur :
# sa question entre par là, le rapport repart par là. C'est aussi ce que lit la vue Chat de Studio.
class Board(MessagesState):
    brief: str  # écrit une fois, relu par le superviseur et le rédacteur
    topics: list[str]  # les sujets du tour en cours, remplacés à chaque tour
    # Le reducer operator.add : plusieurs chercheurs écrivent dans la même étape,
    # et leurs listes de notes s'ajoutent au lieu de s'écraser.
    # Sans lui, LangGraph lève InvalidUpdateError dès le deuxième chercheur.
    notes: Annotated[list[dict], operator.add]
    rounds: int  # le compteur de tours du superviseur
    report: str


# L'entrée d'un chercheur : ce n'est pas le tableau, seulement son sujet.
# Send lui passe ce petit dictionnaire, ce qui isole son contexte.
class ResearchTask(TypedDict):
    topic: str


# La sortie structurée du superviseur : le modèle doit remplir ces deux champs.
# Les descriptions des Field sont lues par le modèle, elles font partie du prompt.
class Decision(BaseModel):
    done: bool = Field(
        description="True when the notes are enough to answer the brief."
    )
    topics: list[str] = Field(
        default_factory=list, description="At most three new precise topics."
    )


# Le chercheur est un agent : un modèle qui appelle web_search en boucle.
researcher = create_agent(
    model,
    tools=[web_search],
    middleware=[
        # Relance l'appel au modèle s'il échoue, par exemple sur un appel d'outil mal formé.
        ModelRetryMiddleware(max_retries=3),
        # Deux recherches au plus par chercheur : la limite du coût est dans le code.
        ToolCallLimitMiddleware(tool_name="web_search", run_limit=2),
    ],
    system_prompt="You research one topic. Make one or two searches, then stop and say 'done'.",
)


COMPRESS_INSTRUCTIONS = (
    "Write the facts that answer the topic in at most 100 words. "
    "After each fact, give its URL in brackets. Use only URLs from the results. Answer in plain text without calling any tool."
)


# Un appel au modèle séparé, après l'agent : il réduit des milliers de caractères
# de résultats bruts à une note de 100 mots qui garde ses sources.
def compress(topic: str, raw_results: str) -> str:
    """Turn raw search results into a short note that keeps its sources."""
    return model.invoke(
        f"Topic: {topic}\n\nSearch results:\n{raw_results}\n\n{COMPRESS_INSTRUCTIONS}"
    ).text


# Premier nœud : un appel au modèle réécrit la question en brief.
def write_brief(state: Board) -> dict:
    question = state["messages"][-1].text  # le dernier message, celui de l'utilisateur
    brief = model.invoke(
        "Rewrite this question as a research brief of two sentences: what must be found, "
        f"and what the final answer must contain.\n\nQuestion: {question}"
    ).text
    # Un nœud renvoie seulement les clés qu'il change. Avec le reducer, notes: [] n'efface rien :
    # il ajoute une liste vide, la clé part vide de toute façon.
    return {"brief": brief, "rounds": 0, "notes": []}


def supervisor(state: Board) -> dict:
    # La borne d'abord, en code : au-delà de MAX_ROUNDS, on n'appelle même pas le modèle.
    if state["rounds"] >= MAX_ROUNDS:
        return {"topics": []}
    notes = (
        "\n".join(f"- {n['topic']}: {n['summary']}" for n in state["notes"])
        or "none yet"
    )
    # with_structured_output : le modèle répond par un objet Decision, pas par du texte libre.
    # Le code peut donc lire decision.done et decision.topics sans analyser une phrase.
    decision = model.with_structured_output(Decision).invoke(
        f"Brief: {state['brief']}\n\nNotes on the board:\n{notes}\n\n"
        "Decide if the notes answer the brief. If not, give at most three new precise topics "
        "that are not already covered."
    )
    # [:3] : le prompt demande trois sujets au plus, et le code le garantit.
    topics = [] if decision.done else decision.topics[:3]
    return {"topics": topics, "rounds": state["rounds"] + 1}


# La fonction de routage après le superviseur. Elle renvoie soit un nom de nœud,
# soit une liste de Send : un Send par sujet, et LangGraph lance tous ces chercheurs en parallèle.
def assign(state: Board):
    if not state["topics"]:
        return "write_report"
    return [Send("research", {"topic": t}) for t in state["topics"]]


# Le nœud research reçoit le dictionnaire du Send ({"topic": ...}), pas le tableau.
def research(task: ResearchTask) -> dict:
    result = researcher.invoke({"messages": [HumanMessage(task["topic"])]})
    # Les résultats bruts sont dans les messages d'outil de l'agent. Ils restent ici, dans ce nœud.
    raw = "\n".join(m.text for m in result["messages"] if m.type == "tool")
    # Seule la note résumée est écrite au tableau. On renvoie une liste d'une note :
    # le reducer la colle aux notes des autres chercheurs.
    return {
        "notes": [{"topic": task["topic"], "summary": compress(task["topic"], raw)}]
    }


# Un seul nœud écrit le rapport, en un appel, à partir du brief et de toutes les notes.
def write_report(state: Board) -> dict:
    notes = "\n\n".join(f"## {n['topic']}\n{n['summary']}" for n in state["notes"])
    report = model.invoke(
        f"Brief: {state['brief']}\n\nNotes:\n{notes}\n\n"
        "Write the final answer in at most 200 words. Keep the URLs in brackets after each fact. "
        "Use only facts from the notes. Answer in plain text without calling any tool."
    ).text
    # Le rapport va dans report, et repart aussi vers l'utilisateur comme message du modèle.
    return {"report": report, "messages": [AIMessage(report)]}


builder = StateGraph(Board)
builder.add_node("write_brief", write_brief)
builder.add_node("supervisor", supervisor)
builder.add_node("research", research)
builder.add_node("write_report", write_report)
builder.add_edge(START, "write_brief")
builder.add_edge("write_brief", "supervisor")
# Le troisième argument liste les destinations possibles de assign, pour le dessin du graphe.
builder.add_conditional_edges("supervisor", assign, ["research", "write_report"])
# Les chercheurs lancés ensemble finissent dans la même étape : le superviseur ne repart
# qu'une fois, quand toutes leurs notes sont au tableau.
builder.add_edge("research", "supervisor")
builder.add_edge("write_report", END)
graph = builder.compile()

if __name__ == "__main__":
    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Which companies say they use DSPy in production, and for what?"
    )
    final = {}
    # stream_mode="updates" : après chaque nœud, on reçoit {nom du nœud: ce qu'il a renvoyé}.
    for update in graph.stream(
        {"messages": [HumanMessage(question)]}, stream_mode="updates"
    ):
        for node, values in update.items():
            if node == "supervisor":
                # Quand la borne est atteinte, le superviseur ne renvoie pas rounds : on affiche « max ».
                print(
                    f"--- supervisor (round {values.get('rounds', 'max')}): {values['topics'] or 'done'}"
                )
            elif node == "research":
                note = values["notes"][0]
                print(
                    f"--- research: {note['topic']!r}, note of {len(note['summary'].split())} words"
                )
            else:
                print(f"--- {node}")
            final.update(values)
    print("\n" + final["report"])
