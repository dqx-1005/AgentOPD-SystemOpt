#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_adapter import read_records, render, sha256, split_episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", default="data/turns.jsonl", type=Path)
    p.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    p.add_argument("--tokenizer-revision", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-prompt-tokens", type=int, default=1024)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("input and output must differ")
    from transformers import AutoTokenizer
    tokenizer_path = Path(args.tokenizer).expanduser()
    tokenizer_local = tokenizer_path.is_dir()
    if args.tokenizer.startswith(("/", "\\", ".", "~")) and not tokenizer_local:
        raise FileNotFoundError(f"local tokenizer directory does not exist: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path.resolve()) if tokenizer_local else args.tokenizer,
        revision=None if tokenizer_local else args.tokenizer_revision,
        trust_remote_code=False,
    )
    raw = list(read_records(args.input))
    if not raw:
        raise ValueError("empty input")
    rows = split_episodes([render(x, tokenizer, args.max_prompt_tokens) for x in raw], args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    lengths = [r["prompt_tokens"] for r in rows]
    manifest = {"input": str(args.input.resolve()), "input_sha256": sha256(args.input), "output_sha256": sha256(args.output),
                "tokenizer": args.tokenizer, "tokenizer_revision": args.tokenizer_revision, "seed": args.seed, "max_prompt_tokens": args.max_prompt_tokens,
                "counts": dict(Counter(r["split"] for r in rows)), "episodes": len({r["episode_id"] for r in rows}),
                "prompt_tokens": {"min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths)},
                "history_trimmed": sum(r["history_trimmed"] > 0 for r in rows), "schema": "episode_id,turn_id,instruction,observation,history"}
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
