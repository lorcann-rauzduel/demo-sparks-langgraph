# LangGraph : exemples et système de deep research

Du code LangGraph en Python, du premier graphe à un système multi-agent complet :
- **`examples/`** : des exemples courts, un concept par fichier (état, reducers, checkpoints, rejeu, sous-graphes, sous-agents, handoff, superviseur) ;
- **`solutions/`** : des exercices résolus sur les mêmes concepts ;
- **`deep-research/`** : un système de recherche web multi-agent, inspiré d'[Open Deep Research](https://github.com/langchain-ai/open_deep_research). Un superviseur lance des chercheurs en parallèle, un seul rédacteur écrit le rapport, et une vérification en code contrôle ses sources. Le système a des limites écrites dans le code, des relances, une reprise après un arrêt et des tests.

Ce code a été écrit pour une formation LangGraph de deux jours. Chaque fichier se lance seul, et peut servir de point de départ pour un autre projet.

**Stack** : Python 3.12, LangGraph 1.2, LangChain 1.5, uv, Groq (ou tout fournisseur compatible avec `init_chat_model`), LangSmith, pytest.

## Démarrer

Il faut Python 3.12 ou plus récent, et [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
cp .env.example .env
```

Dans `.env`, renseignez `GROQ_API_KEY`, avec une clé gratuite créée sur [console.groq.com](https://console.groq.com/keys). Les autres variables sont facultatives.

Toutes les commandes se lancent depuis la racine du dépôt, sauf celles de la partie 1, qui se lancent depuis `examples/day1/`.

## Les exemples

### Partie 1 : le graphe, l'état, la persistance

Depuis `examples/day1/`. Le premier lancement télécharge un petit modèle d'embedding, pour la recherche dans les documents de `corpus/`.

| Fichier | Ce qu'il montre | Commande |
|---|---|---|
| `01_agent_only.py` | Un agent seul : il décide lui-même s'il cherche et ce qu'il cite | `uv run --env-file ../../.env python 01_agent_only.py` |
| `02_toy_graph.py` | Un premier graphe sans modèle : des nœuds, des arêtes, un champ écrasé et un champ qui s'accumule avec un reducer | `uv run python 02_toy_graph.py` |
| `03_section_graph.py` | Trois sortes d'étapes : une recherche de données, un appel au modèle, une vérification fixe en code | `uv run --env-file ../../.env python 03_section_graph.py` |
| `04_correction_loop.py` | Une boucle de correction bornée, et un checkpointer | `uv run --env-file ../../.env python 04_correction_loop.py` |
| `05_replay.py` | Lire l'historique d'une exécution, puis la rejouer depuis un checkpoint | `uv run --env-file ../../.env python 05_replay.py` |
| `06_sqlite.py` | Un checkpointer SQLite : l'historique survit à un redémarrage | `uv run --env-file ../../.env python 06_sqlite.py` |
| `07_agent_graph.py` | Un agent construit à la main : un nœud modèle, un nœud outils, la boucle entre les deux | `uv run --env-file ../../.env python 07_agent_graph.py "Multiply 3 by 4, then add 5."` |
| `08_replay_agent.py` | Revenir dans le passé sur cet agent : rejouer un checkpoint, puis créer une branche avec un état modifié | `uv run --env-file ../../.env python 08_replay_agent.py` |

### Partie 2 : composer des graphes et des agents

Depuis la racine du dépôt.

| Fichier | Ce qu'il montre | Commande |
|---|---|---|
| `01_graph_and_chain.py` | Une chaîne LCEL appelée dans un nœud. Un graphe compilé a `invoke`, `stream` et `batch`, comme une chaîne | `uv run --env-file .env python examples/day2/01_graph_and_chain.py` |
| `02_subgraphs.py` | Un agent ajouté comme nœud d'un graphe parent, et `stream(subgraphs=True)` pour voir ses étapes | `uv run --env-file .env python examples/day2/02_subgraphs.py` |
| `03_research_subagent.py` | Un sous-agent appelé comme un outil : il travaille dans son propre contexte et ne rend qu'un résumé | `uv run --env-file .env python examples/day2/03_research_subagent.py` |
| `03b_handoff.py` | Un handoff : deux agents se passent la main, et celui qui a la main répond à l'utilisateur | `uv run --env-file .env python examples/day2/03b_handoff.py` |
| `04_deep_research.py` | Un superviseur et des chercheurs en parallèle sur un état partagé | `uv run --env-file .env python examples/day2/04_deep_research.py` |

## Les exercices résolus

Depuis la racine du dépôt. Chaque solution est une façon de faire parmi d'autres.

| Exercice | Ce qu'il demande | Solution | Commande |
|---|---|---|---|
| Premier graphe | Un état avec un champ écrasé et un champ qui s'accumule, trois nœuds, des arêtes fixes | `solutions/00-premier-graphe/graph.py` | `uv run python solutions/00-premier-graphe/graph.py` |
| Agent en graphe | Construire un agent à la main, avec ses outils | `solutions/01-agent-graphe/graph.py` | `uv run --env-file .env python solutions/01-agent-graphe/graph.py` |
| Rejouer une exécution | Lire l'historique, rejouer un checkpoint, créer une branche | `solutions/02-rejouer-execution/replay.py` | `uv run --env-file .env python solutions/02-rejouer-execution/replay.py` |
| Chaîne dans un nœud | Une chaîne LCEL dans un nœud, lancée avec `batch` sur plusieurs entrées | `solutions/03a-chaine-noeud/graph.py` | `uv run --env-file .env python solutions/03a-chaine-noeud/graph.py` |
| Sous-graphes | Un agent comme nœud d'un graphe, suivi d'une étape fixe | `solutions/03-sous-graphes/graph.py` | `uv run --env-file .env python solutions/03-sous-graphes/graph.py` |
| Sous-agent | Un agent principal qui délègue à des sous-agents | `solutions/04-sous-agent/graph.py` | `uv run --env-file .env python solutions/04-sous-agent/graph.py` |
| Fine-tuning | Fine-tuner un petit modèle et mesurer ce qu'il gagne | `solutions/05-fine-tuning/` | voir son [README](solutions/05-fine-tuning/README.md) |
| Système multi-agent | Construire un système de deep research | `solutions/05-systeme-multi-agent/graph.py`, et sa version rangée dans [`deep-research/`](deep-research/) | `uv run --env-file .env python solutions/05-systeme-multi-agent/graph.py` |
| Refonte d'un graphe | Refaire le schéma d'un graphe de recherche mal conçu | Départ : `solutions/05-systeme-multi-agent/schema-a-refaire/`. Corrigé : `refactoring/corrige/` | `uv run --env-file .env python solutions/05-systeme-multi-agent/refactoring/good_graph.py` |

Pour la refonte, `refactoring/bad_graph.py` est le graphe de départ, et `refactoring/good_graph.py` le graphe corrigé. `refactoring/export.py` redessine les deux schémas à partir du code.

## Le système de deep research

Le dossier [`deep-research/`](deep-research/) reprend la solution du système multi-agent sous la forme d'une application : des modules séparés, une commande `deep-research`, des tests, et un graphe pour LangGraph Studio.

```bash
uv run --env-file .env deep-research "Which companies say they use DSPy in production, and for what?"
```

Son [README](deep-research/README.md) explique le graphe pas à pas.

## LangGraph Studio

```bash
uv run langgraph dev
```

Studio s'ouvre dans le navigateur. `langgraph.json` déclare le deep research et les graphes des exemples.

Pour le graphe `deep-research`, la question s'écrit dans la vue Chat. En mode JSON, l'entrée est :

```json
{"messages": [{"role": "user", "content": "Which companies say they use DSPy in production, and for what?"}]}
```

Ouvrez un nouveau thread à chaque essai.

## Changer de modèle

Le modèle se règle dans `.env`, au format `fournisseur:nom` :

| Valeur de `LLM_MODEL` | Ce qu'il faut |
|---|---|
| `groq:openai/gpt-oss-20b` | Une clé Groq gratuite (par défaut) |
| `groq:openai/gpt-oss-120b` ou `groq:qwen/qwen3.8-27b` | La même clé. Utile quand le quota du jour d'un modèle est épuisé |
| `mistralai:mistral-small-latest` | `MISTRAL_API_KEY` |
| `ollama:qwen3.5:4b` | [Ollama](https://ollama.com) installé, et le modèle téléchargé avec `ollama pull qwen3.5:4b` |

Le compte gratuit de Groq limite le nombre de tokens par minute et par jour. Une erreur 429 signifie qu'une limite est atteinte : attendez une minute, ou changez de modèle.

## Les traces LangSmith

Dans `.env`, mettez `LANGSMITH_TRACING=true` et une clé créée sur [smith.langchain.com](https://smith.langchain.com). Chaque exécution apparaît dans le projet `LANGSMITH_PROJECT`, avec chaque appel au modèle et à un outil. Pour un compte créé dans la région Europe, décommentez aussi `LANGSMITH_ENDPOINT`.

## Références

- [Documentation LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangChain Academy, Introduction to LangGraph](https://academy.langchain.com/courses/intro-to-langgraph)
- [Multi-agent, dans la documentation LangChain](https://docs.langchain.com/oss/python/langchain/multi-agent)
- [Open Deep Research](https://github.com/langchain-ai/open_deep_research), le système de recherche publié par LangChain
- [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system), l'article d'Anthropic
