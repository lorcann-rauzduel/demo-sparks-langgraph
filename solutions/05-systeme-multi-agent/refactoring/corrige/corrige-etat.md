# Graphe corrigé

## Champs de l'état

- `question` : `str`
- `brief` : `str`
- `criteria` : `list[str]`
- `topics` : `list[str]`
- `notes` : `list[dict]`, avec reducer
- `rounds` : `int`
- `report` : `str`
- `missing` : `list[str]`
- `rewrites` : `int`

## Réglages

- nœud `write_brief` : relance, 3 essais
- nœud `supervisor` : relance, 3 essais
- nœud `research` : relance, 3 essais
- nœud `write_report` : relance, 3 essais
- nœud `check` : aucune relance
- checkpointer : SqliteSaver (fichier research.db), un thread par recherche
- `MAX_ROUNDS` = 2
- `MAX_REWRITES` = 1
