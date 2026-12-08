from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path

SYSTEM = "You are an ALFWorld agent. Reply with exactly one short environment action. Do not explain or think aloud."


def read_records(path: Path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, list):
            raise ValueError("JSON input must be a list of records")
        yield from obj
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq
        yield from pq.read_table(path).to_pylist()
    else:
        raise ValueError("input must be .json, .jsonl, or .parquet")


def render(record: dict, tokenizer, max_tokens: int) -> dict:
    required = {"episode_id", "turn_id", "instruction", "observation", "history"}
    missing = required - record.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if not isinstance(record["history"], list):
        raise ValueError("history must be a list")
    history = record["history"]
    for h in history:
        if set(h) != {"action", "observation"}:
            raise ValueError("each history item requires only action and observation")
    def make(items):
        lines = [f"Task: {record['instruction']}"]
        for i, h in enumerate(items):
            lines.append(f"Past turn {i}: action: {h['action']}\nobservation: {h['observation']}")
        lines.append(f"Current observation: {record['observation']}\nNext action:")
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
    trimmed = 0
    while True:
        prompt = make(history[trimmed:])
        ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        if len(ids) <= max_tokens:
            break
        if trimmed == len(history):
            raise ValueError(f"episode {record['episode_id']} turn {record['turn_id']} exceeds token limit without history")
        trimmed += 1
    return {"episode_id": str(record["episode_id"]), "turn_id": int(record["turn_id"]), "prompt": prompt,
            "prompt_tokens": len(ids), "history_trimmed": trimmed}


def split_episodes(rows: list[dict], seed: int, heldout_fraction: float = 0.125):
    ids = sorted({r["episode_id"] for r in rows})
    if len(ids) < 2:
        raise ValueError("at least two episodes are required for heldout split")
    random.Random(seed).shuffle(ids)
    heldout = set(ids[:max(1, round(len(ids) * heldout_fraction))])
    for r in rows:
        r["split"] = "heldout" if r["episode_id"] in heldout else "train"
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

