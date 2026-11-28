"""Export the exercise material: the Mermaid diagram drawn by LangGraph, and the state and settings read from the graph.

Run: uv run --env-file .env python solutions/05-systeme-multi-agent/refactoring/export.py
Writes ../schema-a-refaire/ (starting graph) and ./corrige/ (corrected graph).
The PNG files are rendered from the .mmd files (see README).
"""

import re
import typing
from pathlib import Path

import bad_graph
import good_graph

HERE = Path(__file__).parent


def short(hint) -> str:
    """Readable name of a type hint: list[str], list[message], dict…"""
    if typing.get_origin(hint) is typing.Annotated:
        return short(typing.get_args(hint)[0])
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is None:
        return getattr(hint, "__name__", str(hint))
    if origin is typing.Union:
        return "message"
    return f"{origin.__name__}[{', '.join(short(a) for a in args)}]"


def retry_text(policy) -> str:
    if not policy:
        return "aucune relance"
    first = policy[0] if isinstance(policy, list) else policy
    return f"relance, {first.max_attempts} essais"


def describe(module, title: str) -> str:
    graph = module.graph
    hints = typing.get_type_hints(graph.builder.state_schema, include_extras=True)
    lines = [f"# {title}", "", "## Champs de l'état", ""]
    for name, hint in hints.items():
        reducer = ", avec reducer" if typing.get_origin(hint) is typing.Annotated else ""
        lines.append(f"- `{name}` : `{short(hint)}`{reducer}")
    lines += ["", "## Réglages", ""]
    for name, spec in graph.builder.nodes.items():
        lines.append(f"- nœud `{name}` : {retry_text(spec.retry_policy)}")
    lines.append(f"- checkpointer : {module.CHECKPOINTER}")
    for constant in ("MAX_ROUNDS", "MAX_REWRITES"):
        if hasattr(module, constant):
            lines.append(f"- `{constant}` = {getattr(module, constant)}")
    if not hasattr(module, "MAX_ROUNDS"):
        lines.append(
            "- aucune limite de tours dans le code (limite de récursion par défaut de LangGraph 1.2.24 : 10 007 étapes)"
        )
    return "\n".join(lines) + "\n"


def export(module, folder: Path, name: str, title: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    mermaid = module.graph.get_graph(xray=True).draw_mermaid()
    # LangGraph 1.2.24 laisse des crochets dans le nom des middlewares, ce que Mermaid refuse : on met le libellé entre guillemets.
    mermaid = re.sub(r'\(([^()"\n]*\[[^()\n]*\][^()"\n]*)\)', r'("\1")', mermaid)
    (folder / f"{name}.mmd").write_text(mermaid)
    (folder / f"{name}-etat.md").write_text(describe(module, title))
    print("wrote", folder / name)


if __name__ == "__main__":
    export(bad_graph, HERE.parent / "schema-a-refaire", "depart", "Graphe de départ")
    export(good_graph, HERE / "corrige", "corrige", "Graphe corrigé")
