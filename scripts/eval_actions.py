#!/usr/bin/env python3
"""Score greedy next-action predictions on fixed, labeled ALFWorld contexts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def normalize(action):
    return " ".join(action.casefold().split())


def compatible_tokenizers(student, teacher):
    if student.get_vocab() != teacher.get_vocab():
        raise ValueError("Teacher and student token vocabularies differ")
    for key in ("pad_token_id", "eos_token_id", "bos_token_id"):
        if getattr(student, key) != getattr(teacher, key):
            raise ValueError(f"Teacher and student differ on {key}")


@torch.inference_mode()
def evaluate(tokenizer, model_path, adapter, examples, batch_size, max_new_tokens):
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    outcomes = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        inputs = tokenizer.apply_chat_template(
            [row["prompt"] for row in batch],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        if lengths != [row["prompt_tokens"] for row in batch]:
            raise ValueError("Evaluation tokenization differs from prepared prompts")
        width = inputs["input_ids"].shape[1]
        output_ids = model.generate(
            **inputs.to("cuda:0"),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
        predictions = tokenizer.batch_decode(output_ids[:, width:], skip_special_tokens=True)
        for row, prediction in zip(batch, predictions, strict=True):
            action = normalize(prediction)
            allowed = {normalize(command) for command in row["admissible_commands"]}
            outcomes.append({
                "episode_id": row["episode_id"],
                "turn_id": row["turn_id"],
                "prediction": prediction,
                "expert_action": row["expert_action"],
                "expert_match": action == normalize(row["expert_action"]),
                "admissible_action": action in allowed,
            })
    return outcomes


def score(label, outcomes):
    matches = sum(row["expert_match"] for row in outcomes)
    admissible = sum(row["admissible_action"] for row in outcomes)
    total = len(outcomes)
    return {
        "model": label,
        "contexts": total,
        "expert_matches": matches,
        "expert_match_pct": 100 * matches / total,
        "admissible_actions": admissible,
        "admissible_action_pct": 100 * admissible / total,
    }


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--v0-adapter", type=Path)
    parser.add_argument("--v3-adapter", type=Path)
    parser.add_argument("--adapter", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch size and maximum new tokens must be positive")
    with args.eval_data.open() as handle:
        examples = [json.loads(line) for line in handle if line.strip()]
    if not examples or any(row["split"] != "heldout" for row in examples):
        raise ValueError("Evaluation requires nonempty heldout contexts")
    if len({(row["episode_id"], row["turn_id"]) for row in examples}) != len(examples):
        raise ValueError("Duplicate heldout decision contexts")
    args.output.mkdir(parents=True, exist_ok=False)
    student_tokenizer = AutoTokenizer.from_pretrained(args.student, padding_side="left", local_files_only=True)
    teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher, padding_side="left", local_files_only=True)
    compatible_tokenizers(student_tokenizer, teacher_tokenizer)
    models = [
        ("student_base", args.student, None),
        ("teacher", args.teacher, None),
    ]
    for label, path in (("student_v0", args.v0_adapter), ("student_v3", args.v3_adapter)):
        if path is not None:
            models.append((label, args.student, path))
    labels = {label for label, _, _ in models}
    for spec in args.adapter:
        label, separator, path = spec.partition("=")
        if not separator or not path or not label.replace("_", "").isalnum() or label in labels:
            parser.error("--adapter requires a unique alphanumeric NAME=PATH, with underscores allowed")
        labels.add(label)
        models.append((label, args.student, Path(path)))
    metrics = []
    episode_metrics = []
    for label, model, adapter in models:
        outcomes = evaluate(student_tokenizer, model, adapter, examples, args.batch_size, args.max_new_tokens)
        torch.cuda.empty_cache()
        with (args.output / f"{label}.predictions.jsonl").open("x", encoding="utf-8") as handle:
            for row in outcomes:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics.append(score(label, outcomes))
        episodes = defaultdict(list)
        for row in outcomes:
            episodes[row["episode_id"]].append(row)
        episode_metrics.extend(
            {"episode_id": episode, **score(label, rows)} for episode, rows in sorted(episodes.items())
        )
        print(metrics[-1], flush=True)

    write_csv(args.output / "accuracy.csv", metrics)
    write_csv(args.output / "per_episode.csv", episode_metrics)
    lines = [
        "ALFWorld heldout next-action evaluation",
        f"{len(examples)} contexts from {len(episodes)} episodes, greedy BF16 SDPA decoding.",
        f"Maximum generated tokens: {args.max_new_tokens}. Student adapters were evaluated on the same base model.",
        "Actions are compared after whitespace and case normalization.",
        "Admissibility is checked against the replayed state's available commands, including the verified expert action.",
        "Each context uses a fixed expert prefix. The metrics describe one-step prediction.",
        "",
    ]
    for row in metrics:
        total = row["contexts"]
        lines.append(
            f"{row['model']}: expert match {row['expert_matches']}/{total} ({row['expert_match_pct']:.2f}%), "
            f"admissible action {row['admissible_actions']}/{total} ({row['admissible_action_pct']:.2f}%)."
        )
    (args.output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
