# Graphe de départ

## Champs de l'état

- `messages` : `list[message]`, avec reducer
- `criteria` : `list[str]`
- `sections` : `list[str]`, avec reducer
- `report` : `str`

## Réglages

- nœud `plan` : aucune relance
- nœud `assistant` : aucune relance
- nœud `write_section` : aucune relance
- nœud `assemble` : aucune relance
- nœud `verify` : aucune relance
- checkpointer : aucun : un plantage fait tout recommencer
- aucune limite de tours dans le code (limite de récursion par défaut de LangGraph 1.2.24 : 10 007 étapes)
