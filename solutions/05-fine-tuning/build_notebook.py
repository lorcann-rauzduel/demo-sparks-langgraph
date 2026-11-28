"""Build home_automation_functiongemma.ipynb from the cells below.

Run from the repository root: uv run python solutions/05-fine-tuning/build_notebook.py
Edit this file, never the generated notebook.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent

cells: list[tuple[str, str]] = []


def md(text: str) -> None:
    cells.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    cells.append(("code", text.strip("\n")))


md("""
# Fine-tuning de FunctionGemma 270M pour une maison connectée

Objectif : transformer une commande en français en appel d'outil domotique exact (outil et arguments).

| Étape | Où |
|---|---|
| Outils | `tools.py` |
| Commandes écrites à la main | `data/raw/commands.jsonl` |
| Validation, déduplication, découpage stratifié 60 / 20 / 20 | `prepare_dataset.py` → `data/processed/` |
| Mesure du modèle de base, entraînement, mesure du modèle entraîné | ce notebook |

Le jeu de **validation** sert pendant l'entraînement (loss de validation). Le jeu de **test** n'est utilisé qu'avant
et après l'entraînement, pour la comparaison.

Méthode : tutoriel officiel Google « Fine-tune FunctionGemma » (TRL `SFTTrainer`), format prompt / completion du
notebook Google « Mobile Actions ». GPU : T4 (Colab ou Kaggle). Compte Hugging Face ayant accepté la licence Gemma.
""")

md("## 1. Installation")
code("""
# Versions pinned by Google's FunctionGemma "Mobile Actions" notebook
%pip install -q -U transformers==4.57.1 trl==0.25.1 datasets==4.4.1 accelerate pandas matplotlib
""")

md("## 2. Connexion à Hugging Face (token de lecture du compte qui a accepté la licence)")
code("""
from huggingface_hub import login

login()
""")

md("""
## 3. Données

En local, le notebook lit `data/processed/`. Sur Colab, importez `train.jsonl`, `validation.jsonl` et `test.jsonl`
quand la cellule le demande.
""")
code("""
import json
from pathlib import Path

SPLITS = ("train", "validation", "test")
data_dir = Path("data/processed")
if not (data_dir / "train.jsonl").exists():
    data_dir = Path(".")
    missing = [s for s in SPLITS if not (data_dir / f"{s}.jsonl").exists()]
    if missing:
        from google.colab import files
        print("Upload:", ", ".join(f"{s}.jsonl" for s in missing))
        files.upload()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


data = {s: read_jsonl(data_dir / f"{s}.jsonl") for s in SPLITS}
TOOLS = data["train"][0]["tools"]
assert all(row["tools"] == TOOLS for rows in data.values() for row in rows), "all rows must share the same tools"

print({s: len(rows) for s, rows in data.items()})
print([t["function"]["name"] for t in TOOLS])
print(json.dumps(data["train"][0]["messages"], ensure_ascii=False, indent=2))
""")

md("## 4. Configuration et modèle")
code("""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = "google/functiongemma-270m-it"
output_dir = "functiongemma-home-automation"

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
# Native bf16 needs compute capability >= 8 (Ampere). A T4 is 7.5: torch emulates bf16, so use float32.
use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
dtype = torch.bfloat16 if use_bf16 else torch.float32

tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype).to(device)
print(f"device={device} dtype={dtype} params={sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
if device == "cuda":
    print(torch.cuda.get_device_name(0))
""")

md("""
## 5. Ce que le modèle voit

Le *chat template* transforme les outils et la conversation en un seul texte balisé.
On découpe ce texte en **prompt** (outils, système, commande) et **completion** (l'appel attendu) :
la loss n'est calculée que sur la completion.
""")
code("""
from datasets import Dataset

CALL_END = "<end_function_call>"


def render(messages, with_answer):
    return tokenizer.apply_chat_template(
        messages if with_answer else messages[:2],
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=not with_answer,
    )


def to_prompt_completion(row):
    prompt = render(row["messages"], with_answer=False)
    return {"prompt": prompt, "completion": render(row["messages"], with_answer=True)[len(prompt):]}


train_dataset = Dataset.from_list([to_prompt_completion(r) for r in data["train"]])
validation_dataset = Dataset.from_list([to_prompt_completion(r) for r in data["validation"]])

example = to_prompt_completion(data["train"][0])
print(example["prompt"][-300:])
print("completion:", repr(example["completion"]))
""")

md("""
## 6. Mesure du modèle de base sur le jeu de test

Un appel est juste si le texte généré jusqu'à `<end_function_call>` est identique à l'appel attendu :
même outil, mêmes arguments, mêmes valeurs. Génération déterministe (`do_sample=False`).
""")
code("""
def expected_call(row):
    return to_prompt_completion(row)["completion"].split(CALL_END)[0].strip()


@torch.no_grad()
def generate_call(model, command):
    messages = [{"role": "developer", "content": data["train"][0]["messages"][0]["content"]},
                {"role": "user", "content": command}]
    inputs = tokenizer.apply_chat_template(
        messages, tools=TOOLS, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(**inputs, pad_token_id=tokenizer.eos_token_id, max_new_tokens=96, do_sample=False)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    return text.split(CALL_END)[0].strip()


def run_test(model):
    model.eval()
    return [generate_call(model, row["messages"][1]["content"]) for row in data["test"]]


expected = [expected_call(row) for row in data["test"]]
base_outputs = run_test(model)
base_score = sum(g == e for g, e in zip(base_outputs, expected))
print(f"Base model: {base_score} / {len(expected)}")
""")

md("""
## 7. Entraînement

Fine-tuning complet (tous les poids) : le modèle est petit. Hyperparamètres du tutoriel Google
(8 epochs, learning rate 5e-5 constant, batch de 4), le batch étant obtenu par 4 pas d'accumulation de 1 exemple :
le vocabulaire de Gemma (262 000 tokens) rend les logits lourds en mémoire.
""")
code("""
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir=output_dir,
    max_length=1024,
    packing=False,
    num_train_epochs=8,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=False,
    optim="adamw_torch",
    learning_rate=5e-5,
    lr_scheduler_type="constant",
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="no",
    bf16=use_bf16,
    push_to_hub=False,
    report_to="none",
    seed=42,
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
""")

md("""
## 8. Courbes de loss

Si la loss de validation remonte pendant que celle d'entraînement continue de baisser, le modèle apprend par cœur.
""")
code("""
import matplotlib.pyplot as plt

history = trainer.state.log_history
plt.plot([h["epoch"] for h in history if "loss" in h], [h["loss"] for h in history if "loss" in h], label="train")
plt.plot([h["epoch"] for h in history if "eval_loss" in h], [h["eval_loss"] for h in history if "eval_loss" in h],
         marker="o", label="validation")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.grid(True); plt.show()
""")

md("## 9. Avant / après sur le jeu de test")
code("""
import pandas as pd

tuned_outputs = run_test(trainer.model)
tuned_score = sum(g == e for g, e in zip(tuned_outputs, expected))


def short(call):
    return call.replace("<start_function_call>call:", "").replace("<escape>", "")


table = pd.DataFrame({
    "command": [row["messages"][1]["content"] for row in data["test"]],
    "expected": [short(e) for e in expected],
    "base": [("✅ " if b == e else "❌ ") + short(b)[:70] for b, e in zip(base_outputs, expected)],
    "fine-tuned": [("✅ " if t == e else "❌ ") + short(t)[:70] for t, e in zip(tuned_outputs, expected)],
})
print(f"Base: {base_score}/{len(expected)}   Fine-tuned: {tuned_score}/{len(expected)}")
pd.set_option("display.max_colwidth", None)
table
""")

md("## 10. Essayer une commande")
code("""
base_reference = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype).to(device)
""")
code("""
command = "Ferme les volets de la chambre, vite"
print("base      :", short(generate_call(base_reference, command)))
print("fine-tuned:", short(generate_call(trainer.model, command)))
""")


def to_notebook(cells: list[tuple[str, str]]) -> dict:
    def lines(text: str) -> list[str]:
        parts = text.split("\n")
        return [p + "\n" for p in parts[:-1]] + [parts[-1]]

    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": lines(src)}
            if kind == "markdown"
            else {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(src)}
            for kind, src in cells
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


out = HERE / "home_automation_functiongemma.ipynb"
out.write_text(json.dumps(to_notebook(cells), ensure_ascii=False, indent=1) + "\n")
print(f"wrote {out}")
