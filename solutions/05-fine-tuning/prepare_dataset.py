"""Validate hand-written commands and write the train / validation / test splits.

Input : data/raw/commands.jsonl   one {"command", "tool", "arguments"} per line
Output: data/processed/{train,validation,test}.jsonl
        one {"messages", "tools"} per line (conversational format with tools,
        the same layout as Google's google/mobile-actions dataset)

Run from the repository root: uv run python solutions/05-fine-tuning/prepare_dataset.py
"""

import json
import os
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # only get_json_schema is used, no model
from tools import TOOLS  # noqa: E402

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw" / "commands.jsonl"
OUT = HERE / "data" / "processed"
SPLITS = {"train": 0.6, "validation": 0.2, "test": 0.2}
SEED = 42
SYSTEM_MSG = "You are a model that can do function calling with the following functions"
JSON_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if c.isalnum())


def validate(row: dict, line: int, schemas: dict) -> list[str]:
    where = f"line {line}"
    schema = schemas.get(row.get("tool"))
    if schema is None:
        return [f"{where}: unknown tool {row.get('tool')!r}"]
    params = schema["parameters"]
    props, required = params["properties"], set(params.get("required", []))
    args = row.get("arguments", {})
    errors = [f"{where}: missing argument {name!r}" for name in sorted(required - args.keys())]
    errors += [f"{where}: unexpected argument {name!r}" for name in sorted(args.keys() - props.keys())]
    for name, value in args.items():
        spec = props.get(name)
        if spec is None:
            continue
        kind = spec["type"]
        # bool is a subclass of int in Python: reject True/False for numeric arguments
        if not isinstance(value, JSON_TYPES[kind]) or (kind != "boolean" and isinstance(value, bool)):
            errors.append(f"{where}: {name}={value!r} is not of type {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{where}: {name}={value!r} not in {spec['enum']}")
    return errors


def to_conversation(row: dict) -> dict:
    return {
        "messages": [
            {"role": "developer", "content": SYSTEM_MSG},
            {"role": "user", "content": row["command"]},
            {"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": row["tool"], "arguments": row["arguments"]}}
            ]},
        ],
        "tools": TOOLS,
    }


def stratified_split(rows: list[dict]) -> dict[str, list[dict]]:
    """Split each tool separately so every split covers every tool in the same proportion."""
    by_tool = defaultdict(list)
    for row in rows:
        by_tool[row["tool"]].append(row)
    rng = random.Random(SEED)
    splits = {name: [] for name in SPLITS}
    for tool_rows in by_tool.values():
        rng.shuffle(tool_rows)
        n_val = round(len(tool_rows) * SPLITS["validation"])
        n_test = round(len(tool_rows) * SPLITS["test"])
        splits["test"] += tool_rows[:n_test]
        splits["validation"] += tool_rows[n_test:n_test + n_val]
        splits["train"] += tool_rows[n_test + n_val:]
    for split_rows in splits.values():
        rng.shuffle(split_rows)
    return splits


def main() -> int:
    schemas = {t["function"]["name"]: t["function"] for t in TOOLS}
    rows, errors, seen = [], [], {}
    for line, text in enumerate(RAW.read_text().splitlines(), start=1):
        if not text.strip():
            continue
        row = json.loads(text)
        errors += validate(row, line, schemas)
        key = normalize(row["command"])
        if key in seen:
            errors.append(f"line {line}: duplicate of line {seen[key]}: {row['command']!r}")
        seen[key] = line
        rows.append(row)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"\n{len(errors)} error(s), nothing written.", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    splits = stratified_split(rows)
    for name, split_rows in splits.items():
        with (OUT / f"{name}.jsonl").open("w") as f:
            for row in split_rows:
                f.write(json.dumps(to_conversation(row), ensure_ascii=False) + "\n")

    print(f"{len(rows)} valid commands from {RAW.relative_to(HERE)}")
    tools = sorted(schemas)
    print(f"{'split':<12}{'total':>6}" + "".join(f"{t:>16}" for t in tools))
    for name, split_rows in splits.items():
        counts = [sum(r["tool"] == t for r in split_rows) for t in tools]
        print(f"{name:<12}{len(split_rows):>6}" + "".join(f"{c:>16}" for c in counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
