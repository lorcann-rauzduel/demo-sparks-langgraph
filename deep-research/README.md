# Deep research avec LangGraph

L'utilisateur pose une question de recherche. Le système la réécrit en brief, lance des chercheurs en parallèle sur le web, puis rend un rapport court, où chaque fait est suivi de sa source.

Il suit [Open Deep Research](https://github.com/langchain-ai/open_deep_research), le système publié par LangChain, avec deux différences :
- il n'a pas d'étape de clarification ;
- il ajoute une vérification du rapport écrite en code, qu'Open Deep Research n'a pas.

![Schéma du système](docs/schema.png)

Légende : rouge, un appel au modèle ; bleu, un agent (modèle et outil de recherche web) ; vert, du code Python sans modèle ; gris, l'utilisateur. La source modifiable du schéma est `docs/schema.excalidraw`, à ouvrir sur [excalidraw.com](https://excalidraw.com). L'étape « clarifier » du schéma vient d'Open Deep Research : ce code ne l'a pas.

## Lancer

Depuis la racine du dépôt, après `uv sync` et la création de `.env` :

```bash
uv run --env-file .env deep-research "Which companies say they use DSPy in production, and for what?"
```

Chaque nœud affiche une ligne, puis le rapport s'affiche :

```
--- write_brief
--- supervisor (round 1): ['...', '...', '...']
--- research: '...', note of 60 words
--- research: '...', note of 43 words
--- research: '...', note of 19 words
--- supervisor (round 2): ['...', '...', '...']
...
--- supervisor (round max): done
--- write_report
--- check: ok
```

Chaque recherche a son thread, nommé `default` si on ne précise rien. Les checkpoints vont dans `research.db`. Si une exécution s'arrête au milieu (Ctrl+C, erreur 429, coupure réseau), elle reprend là où elle s'est arrêtée :

```bash
uv run --env-file .env deep-research "question" --thread dspy
```

```bash
uv run --env-file .env deep-research --resume --thread dspy
```

Dans LangGraph Studio (`uv run langgraph dev`), le graphe s'appelle `deep-research`.

## Le graphe pas à pas

1. **`write_brief`** : un appel au modèle réécrit la question de l'utilisateur en brief de deux phrases, qui disent ce qu'il faut trouver et ce que la réponse doit contenir.
2. **`supervisor`** : un appel au modèle avec une sortie structurée, `Decision`. Il lit le brief et les notes déjà obtenues, puis répond soit « terminé », soit une liste de nouveaux sujets. Le code compte les tours : à `MAX_ROUNDS`, il s'arrête sans même appeler le modèle.
3. **`research`** : un `Send` par sujet, donc un chercheur par sujet, lancés en parallèle. Chaque chercheur est un agent `create_agent` qui fait au plus `MAX_SEARCHES` recherches. Un appel au modèle résume ensuite ses résultats en une note de 100 mots au plus, qui garde ses sources.
4. Les résultats bruts restent dans le nœud `research`. Seule la note va dans l'état. Comme plusieurs chercheurs écrivent dans la même étape, la clé `notes` a un reducer, `operator.add`, qui ajoute leurs notes au lieu de les écraser.
5. Les chercheurs lancés ensemble finissent dans la même étape. Le superviseur ne repart qu'une fois, quand toutes leurs notes sont dans l'état.
6. **`write_report`** : un seul appel au modèle rédige le rapport, à partir du brief et de toutes les notes. Un seul rédacteur, parce que des parties écrites séparément ne se tiennent pas entre elles.
7. **`check`** : du code Python, sans modèle, dans `report_check.py`. Il vérifie que le rapport cite au moins une source, que chaque adresse citée vient bien des notes, et qu'il fait `MAX_WORDS` mots au plus. S'il trouve un problème, il l'écrit dans l'état et renvoie au rédacteur, `MAX_REWRITES` fois au plus. Sinon, le rapport part à l'utilisateur comme un message.

Comme l'état hérite de `MessagesState`, la question entre par la clé `messages`, et le rapport en ressort. C'est ce qui fait marcher la vue Chat de Studio.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `src/deep_research/state.py` | L'état partagé `Board`, l'entrée d'un chercheur `ResearchTask`, la sortie structurée du superviseur `Decision` |
| `src/deep_research/graph.py` | Les nœuds, les deux fonctions de routage et `build_graph`, qui assemble le graphe sans le compiler |
| `src/deep_research/report_check.py` | La vérification du rapport, en Python pur |
| `src/deep_research/web_search.py` | L'outil des chercheurs : Tavily si `TAVILY_API_KEY` existe, sinon la bibliothèque gratuite `ddgs` |
| `src/deep_research/settings.py` | Tous les réglages, lus une fois dans l'environnement |
| `src/deep_research/__main__.py` | La commande `deep-research`, avec le checkpointer SQLite et la reprise |
| `src/deep_research/studio.py` | Le graphe chargé par LangGraph Studio, qui apporte sa propre persistance |
| `tests/` | Les tests de la vérification et du routage |

`build_graph` reçoit le modèle, les réglages et l'outil de recherche en paramètres. La commande et Studio passent un vrai modèle, et les tests passent un modèle factice.

## Les réglages

Dans `.env` :

| Variable | Par défaut | Rôle |
|---|---|---|
| `LLM_MODEL` | `groq:openai/gpt-oss-20b` | Le modèle de toutes les étapes |
| `MAX_ROUNDS` | 2 | Tours du superviseur |
| `MAX_TOPICS` | 3 | Chercheurs lancés à chaque tour |
| `MAX_SEARCHES` | 2 | Recherches web par chercheur |
| `MAX_REWRITES` | 1 | Réécritures demandées par la vérification |
| `MAX_WORDS` | 250 | Longueur maximale du rapport |
| `CHECKPOINT_DB` | `research.db` | Le fichier SQLite des checkpoints |
| `TAVILY_API_KEY` | vide | Une clé [Tavily](https://tavily.com) gratuite rend la recherche plus fiable que `ddgs` |

Une exécution complète, avec les réglages par défaut, fait environ 30 appels au modèle. Sur le compte gratuit de Groq, plusieurs chercheurs en parallèle atteignent vite la limite de tokens par minute. Le client attend et relance tout seul. Si l'erreur 429 persiste, baissez `MAX_TOPICS` ou changez de modèle.

## Les relances

Il y a trois niveaux de relance :
- **le client du modèle** (`max_retries=8`) relance une requête refusée pour une limite par minute ou une coupure réseau ;
- **`ModelRetryMiddleware`** relance un appel au modèle de l'agent chercheur qui échoue, par exemple un appel d'outil mal formé ;
- **`RetryPolicy`** rejoue un nœud entier jusqu'à trois fois.

Un quota journalier épuisé ne se règle pas en relançant : il faut changer de modèle, puis reprendre le thread avec `--resume`.

## Les tests

```bash
uv run pytest
```

Les tests n'appellent aucun modèle. Ils vérifient la vérification du rapport, le routage après le superviseur et après la vérification, et que le superviseur s'arrête à sa limite de tours sans appeler le modèle.

## Pour aller plus loin

- Ajouter l'étape de clarification d'Open Deep Research, avec un `interrupt` qui pose une question à l'utilisateur quand sa demande est floue.
- Remplacer le superviseur par deux agents qui se passent la main avec un handoff, puis comparer les deux traces dans LangSmith.
- Évaluer le système sur plusieurs questions avec `langsmith.Client.evaluate`, pour comparer deux modèles.
