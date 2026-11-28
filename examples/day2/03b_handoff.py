"""Handoff pattern: two agents pass control to each other through the shared state.

Adapted from the LangChain docs (Multi-agent, page Handoffs): each agent is a node,
a handoff tool returns Command(goto=..., graph=Command.PARENT), and active_agent
remembers who talks to the user on the next turn.
Run: uv run --env-file .env python examples/day2/03b_handoff.py
"""

import os
from typing import Literal, NotRequired

from langchain.agents import AgentState, create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

# Le modèle vient de la variable LLM_MODEL si elle existe, sinon gpt-oss-20b sur Groq.
# max_retries relance les erreurs passagères (réseau, limite par minute), pas un quota journalier épuisé.
model = init_chat_model(
    os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8
)


# On reprend l'état d'un agent (la clé messages) et on ajoute un seul champ : qui a la main.
# NotRequired : au premier message, personne n'a encore passé la main, la clé n'existe pas.
class MultiAgentState(AgentState):
    active_agent: NotRequired[str]


def handoff(runtime: ToolRuntime, target: str) -> Command:
    # runtime est injecté par LangChain : le modèle ne le voit pas, il ne remplit aucun argument.
    # Il donne accès à l'état de l'agent et à l'identifiant de l'appel d'outil en cours.

    # On retrouve le message du modèle qui contient cet appel d'outil (le dernier AIMessage).
    last_ai_message = next(
        m for m in reversed(runtime.state["messages"]) if isinstance(m, AIMessage)
    )
    # Le modèle attend une réponse à chaque appel d'outil : sans ce ToolMessage, l'agent suivant
    # hériterait d'un appel resté sans réponse, et le fournisseur refuserait la requête.
    done = ToolMessage(content=f"Transferred to {target}", tool_call_id=runtime.tool_call_id)
    print(f"    [handoff] -> {target}")
    # L'outil ne renvoie pas du texte mais un ordre au graphe (Command) :
    # - goto : le nœud qui travaille ensuite, ici l'autre agent ;
    # - update : on écrit le nouvel agent actif, et seulement deux messages, pas tout l'historique ;
    # - graph=Command.PARENT : chaque agent est un sous-graphe ; sans cette option, le saut
    #   resterait à l'intérieur de l'agent, qui ne connaît pas l'autre agent.
    return Command(
        goto=target,
        update={"active_agent": target, "messages": [last_ai_message, done]},
        graph=Command.PARENT,
    )


# Les deux outils de transfert. La docstring est ce que lit le modèle pour décider quand l'appeler.
@tool
def transfer_to_sales(runtime: ToolRuntime) -> Command:
    """Transfer the user to the sales agent for prices, plans and purchases."""
    return handoff(runtime, "sales_agent")


@tool
def transfer_to_support(runtime: ToolRuntime) -> Command:
    """Transfer the user to the support agent for technical problems."""
    return handoff(runtime, "support_agent")


# Chaque agent n'a qu'un outil : celui qui mène à l'autre.
# Les tarifs sont dans le prompt : sans eux, l'agent ventes invente un prix.
sales_agent = create_agent(
    model,
    tools=[transfer_to_support],
    name="sales_agent",
    system_prompt=(
        "You are the sales agent. Answer questions about prices and plans in two sentences. "
        "Plans: Solo 9 euros per month, Team 12 euros per user per month. Never invent other prices. "
        "If the user has a technical problem, call transfer_to_support and say nothing else."
    ),
)
support_agent = create_agent(
    model,
    tools=[transfer_to_sales],
    name="support_agent",
    system_prompt=(
        "You are the support agent. Help with technical problems in two sentences. "
        "If the user asks about prices or plans, call transfer_to_sales and say nothing else."
    ),
)


# Qui reçoit le message de l'utilisateur ? L'agent actif s'il y en a un, sinon les ventes par défaut.
# Le Literal sert au dessin du graphe : il liste les destinations possibles.
def route_initial(state: MultiAgentState) -> Literal["sales_agent", "support_agent"]:
    return state.get("active_agent") or "sales_agent"


# Après un agent : s'il a répondu sans appeler d'outil, le tour est fini.
# Sinon, il vient de passer la main : on va vers l'agent actif, que l'outil vient d'écrire.
def route_after_agent(
    state: MultiAgentState,
) -> Literal["sales_agent", "support_agent", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and not last.tool_calls:
        return END
    return state.get("active_agent") or "sales_agent"


builder = StateGraph(MultiAgentState)
# Un agent créé avec create_agent est un graphe compilé : on l'ajoute comme un nœud ordinaire.
builder.add_node("sales_agent", sales_agent)
builder.add_node("support_agent", support_agent)
# Le troisième argument liste les destinations possibles, pour que le dessin du graphe soit juste.
builder.add_conditional_edges(START, route_initial, ["sales_agent", "support_agent"])
builder.add_conditional_edges("sales_agent", route_after_agent, ["sales_agent", "support_agent", END])
builder.add_conditional_edges("support_agent", route_after_agent, ["sales_agent", "support_agent", END])
graph = builder.compile()  # Studio fournit sa propre persistance

if __name__ == "__main__":
    # Le checkpointer garde l'état entre deux invoke du même thread, dont active_agent.
    # C'est ce qui permet au deuxième message d'aller directement au support.
    app = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "handoff-demo"}}
    turns = [
        "Hi, I can't log in to my account since this morning.",
        "I cleared my cache and it still fails. What should I try next?",
        "Thanks. By the way, how much does the team plan cost?",
    ]
    for text in turns:
        print(f"\n=== user: {text}")
        # On n'envoie que le nouveau message : le reducer de messages l'ajoute à l'historique sauvegardé.
        result = app.invoke({"messages": [{"role": "user", "content": text}]}, config)
        print(f"--- active agent: {result.get('active_agent', 'sales_agent')}")
        print(f"--- answer: {result['messages'][-1].text[:400]}")
