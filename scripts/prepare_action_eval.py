#!/usr/bin/env python3
"""Replay the heldout expert trajectories and recover their next-action labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def replay(game, raw_rows, prepared_rows):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredExpert

    env = textworld.start(
        str(game),
        textworld.EnvInfos(won=True, admissible_commands=True, extras=["expert_plan"]),
        wrappers=[AlfredDemangler(), AlfredExpert()],
    )
    try:
        state = env.reset()
        initial_observation, separator, instruction = state.feedback.rpartition("\n\nYour task is to:")
        if not separator or instruction.strip() != raw_rows[0]["instruction"]:
            raise ValueError(f"Initial instruction differs for {game}")
        observation = initial_observation.strip()
        for i, raw in enumerate(raw_rows):
            if raw["turn_id"] != i or raw["observation"].strip() != observation.strip():
                raise ValueError(f"Replayed observation differs at turn {i} for {game}")
            last_turn = i == len(raw_rows) - 1
            # Each saved raw record contains only earlier actions. The next record
            # identifies the action actually taken, and replay recovers the final one.
            reference = (
                state["extra.expert_plan"][0] if last_turn else raw_rows[i + 1]["history"][-1]["action"]
            )
            if len(raw["history"]) != i:
                raise ValueError(f"Saved history length differs at turn {i} for {game}")
            if not last_turn:
                expected_history = raw_rows[i + 1]["history"]
                if expected_history[:-1] != raw["history"]:
                    raise ValueError(f"Saved prefixes differ at turn {i} for {game}")
            allowed = sorted(set(state["admissible_commands"]) | {reference})
            state, _, done = env.step(reference)
            observation = state.feedback
            if last_turn:
                if not done or not state["won"]:
                    raise ValueError(f"Replayed final action did not solve {game}")
            elif done or observation.strip() != expected_history[-1]["observation"].strip():
                raise ValueError(f"Expert transition differs at turn {i} for {game}")
            row = prepared_rows[raw["turn_id"]]
            yield {**row, "expert_action": reference, "admissible_commands": allowed}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--games", type=Path, required=True, help="Directory containing the train split")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.prepared.with_suffix(".manifest.json").read_text())
    if hashlib.sha256(args.raw.read_bytes()).hexdigest() != manifest["input_sha256"]:
        raise ValueError("Raw dataset does not match the prepared-data manifest")
    if hashlib.sha256(args.prepared.read_bytes()).hexdigest() != manifest["output_sha256"]:
        raise ValueError("Prepared dataset does not match the manifest")
    heldout = defaultdict(dict)
    with args.prepared.open() as handle:
        for row in map(json.loads, handle):
            if row["split"] == "heldout":
                heldout[row["episode_id"]][row["turn_id"]] = row
    raw_episodes = defaultdict(list)
    with args.raw.open() as handle:
        for row in map(json.loads, handle):
            if row["episode_id"] in heldout:
                raw_episodes[row["episode_id"]].append(row)

    records = []
    for episode, turns in sorted(heldout.items()):
        raw = sorted(raw_episodes[episode], key=lambda row: row["turn_id"])
        if [row["turn_id"] for row in raw] != sorted(turns):
            raise ValueError(f"Raw and prepared turns differ for {episode}")
        game = args.games / episode / "game.tw-pddl"
        records.extend(replay(game, raw, turns))
    if len(records) != manifest["counts"]["heldout"]:
        raise ValueError("Replayed record count differs from the heldout count")
    with args.output.open("x", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Replayed {len(records)} heldout decisions across {len(heldout)} solved episodes.")


if __name__ == "__main__":
    main()
