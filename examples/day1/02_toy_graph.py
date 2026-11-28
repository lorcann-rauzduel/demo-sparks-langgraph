"""A graph without any model: three nodes, fixed edges, a field that is overwritten and a field that accumulates."""
# Protections ajoutées : LangGraph ne vérifie pas ce que renvoie un nœud. Une clé mal
# écrite ({"tex": ...}) est ignorée sans erreur, un mauvais type ({"text": 42}) accepté.
#   1. Les nœuds renvoient Update (et non dict) : Pylance / pyright le signalent dans l'éditeur.
#   2. checked() valide chaque mise à jour avec Pydantic à l'exécution (ValidationError).
import operator
from collections.abc import Callable
from functools import wraps
from typing import Annotated, TypedDict, TypeVar, cast

from langgraph.graph import END, START, StateGraph
from pydantic import ConfigDict, TypeAdapter, with_config


class State(TypedDict):
    text: str                                 # overwritten by each node
    log: Annotated[list[str], operator.add]   # accumulated


# Ce qu'un nœud a le droit de renvoyer : les clés de State, toutes facultatives
# (total=False), aucune autre (extra="forbid"). À tenir à jour avec State.
@with_config(ConfigDict(extra="forbid"))
class Update(TypedDict, total=False):
    text: str
    log: list[str]


check_update = TypeAdapter(Update)
Node = TypeVar("Node", bound=Callable[..., Update])


def checked(node: Node) -> Node:
    """Valide la mise à jour renvoyée par le nœud (strict=True : 42 n'est pas converti
    en "42"). Même signature que le nœud : add_node exige un paramètre nommé state."""
    @wraps(node)
    def wrapper(state: State) -> Update:
        return check_update.validate_python(node(state), strict=True)
    return cast(Node, wrapper)


def first(state: State) -> Update:
    return {"text": "first", "log": ["first"]}


def second(state: State) -> Update:
    # Essayez {"text": 5} : checked() lève une ValidationError, au lieu d'écrire 5 dans l'état.
    return {"text": "second", "log": ["second"]}


def third(state: State) -> Update:
    return {"text": "third", "log": ["third"]}


builder = StateGraph(State)
builder.add_node("first", checked(first))
builder.add_node("second", checked(second))
builder.add_node("third", checked(third))

builder.add_edge(START, "first")
builder.add_edge("first", "second")
builder.add_edge("second", "third")
builder.add_edge("third", END)

graph = builder.compile()

if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    print(graph.invoke({"text": "start", "log": []}))