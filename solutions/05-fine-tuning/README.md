# Fine-tuning de FunctionGemma 270M pour une maison connectée

Un petit modèle d'appel de fonctions apprend à transformer une commande en français en appel d'outil exact.
Méthode : tutoriel officiel Google « Fine-tune FunctionGemma » (TRL `SFTTrainer`), format prompt / completion
du notebook Google « Mobile Actions ».

## Fichiers

| Fichier | Rôle |
|---|---|
| `tools.py` | Les 4 outils (lumière, thermostat, volets, capteurs) et leurs schémas JSON. Seule définition des outils. |
| `data/raw/commands.jsonl` | Les commandes écrites à la main : `{"command", "tool", "arguments"}`. |
| `prepare_dataset.py` | Valide chaque ligne contre les schémas (outil connu, arguments requis, valeurs autorisées, types), rejette les doublons, découpe par outil en 60 / 20 / 20 avec une graine fixe. |
| `data/processed/{train,validation,test}.jsonl` | Sortie : une conversation avec ses outils par ligne. Fichiers générés, ne pas éditer. |
| `home_automation_functiongemma.ipynb` | Mesure du modèle de base, entraînement, mesure du modèle entraîné, tableau avant / après. |
| `build_notebook.py` | Source du notebook. Modifier ce fichier, puis `uv run python solutions/05-fine-tuning/build_notebook.py` depuis la racine du dépôt. |

## Préparer les données

Depuis la racine du dépôt :

```bash
uv run python solutions/05-fine-tuning/prepare_dataset.py
```

Sortie attendue :

```
100 valid commands from data/raw/commands.jsonl
split        total     read_sensor       set_light    set_shutters  set_thermostat
train           60              15              15              15              15
validation      20               5               5               5               5
test            20               5               5               5               5
```

Une erreur dans `commands.jsonl` arrête le script sans rien écrire, par exemple :
`line 101: room='garage' not in ['living_room', 'kitchen', 'bedroom', 'bathroom', 'office']`.

## Lancer l'entraînement (Colab)

1. Accepter la licence Gemma sur `huggingface.co/google/functiongemma-270m-it` et créer un token de lecture.
2. Colab : Fichier → Importer un notebook → `home_automation_functiongemma.ipynb`.
3. Exécution → Modifier le type d'exécution → GPU T4.
4. Exécution → Tout exécuter. Coller le token, puis importer les trois fichiers de `data/processed/` quand la
   cellule 3 le demande.

Validation : pendant l'entraînement (loss de validation). Test : seulement avant et après, pour la comparaison.

## Taille du dataset

Pour une tâche étroite (4 outils, 5 pièces), 50 à 100 exemples d'entraînement suffisent à un gain net ;
la variété des formulations compte plus que le nombre. On augmente quand on ajoute des outils, des pièces ou
des formulations ambiguës, et on vérifie sur le jeu de test plutôt qu'à l'intuition.
