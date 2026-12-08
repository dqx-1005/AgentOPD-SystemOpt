#!/usr/bin/env python3
"""Attribute V0 step time without changing the formal benchmark entry point."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
import trl
from transformers import TrainerCallback
from trl import DistillationTrainer
from trl.trainer import distillation_trainer

from train import main as train_main

PHASES = {
    "generation": "Student generation",
    "student_forward": "Student backbone forward",
    "teacher_forward": "Teacher backbone forward",
    "distillation_loss": "Logit projection and distillation loss",
    "backward": "Backward and checkpoint recomputation",
    "optimizer": "AdamW optimizer step",
    "other": "Other step work",
}


class PhaseTimer(TrainerCallback):
    def __init__(self):
        self.times = {}
        self.current = None
        self.optimizer_start = None

    def on_step_begin(self, args, state, control, **kwargs):
        self.current = {}
        self.times[state.global_step + 1] = self.current

    def start(self):
        torch.cuda.synchronize()
        return time.perf_counter()

    def finish(self, phase, started):
        torch.cuda.synchronize()
        if self.current is None or phase in self.current:
            raise RuntimeError(f"Unexpected timing boundary for {phase}")
        self.current[phase] = time.perf_counter() - started

    def wrap(self, phase, function):
        @wraps(function)
        def measured(*args, **kwargs):
            started = self.start()
            result = function(*args, **kwargs)
            self.finish(phase, started)
            return result

        return measured

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.optimizer_start = self.start()

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.finish("optimizer", self.optimizer_start)


@contextmanager
def profile_trainer(timer):
    class ProfiledTrainer(DistillationTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.args.use_vllm or self.args.gradient_accumulation_steps != 1:
                raise ValueError("This profile requires V0 with one microbatch per step")
            self.add_callback(timer)
            self.accelerator.backward = timer.wrap("backward", self.accelerator.backward)

        def _generate_single_turn(self, *args, **kwargs):
            started = timer.start()
            result = super()._generate_single_turn(*args, **kwargs)
            timer.finish("generation", started)
            return result

        def _get_last_hidden_state(self, unwrapped_model, *args, **kwargs):
            is_teacher = any(
                unwrapped_model is self.accelerator.unwrap_model(teacher)
                for teacher in self.teacher_models.values()
            )
            phase = "teacher_forward" if is_teacher else "student_forward"
            started = timer.start()
            result = super()._get_last_hidden_state(unwrapped_model, *args, **kwargs)
            timer.finish(phase, started)
            return result

    loss = timer.wrap("distillation_loss", distillation_trainer._chunked_divergence_loss)
    with patch.object(trl, "DistillationTrainer", ProfiledTrainer):
        with patch.object(distillation_trainer, "_chunked_divergence_loss", loss):
            yield


def write_report(output, times, steps, warmup):
    step_log = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines()]
    wall_times = {row["step"]: row["wall_step_s"] for row in step_log if "wall_step_s" in row}
    assert set(wall_times) == set(times) == set(range(1, steps + warmup + 1))
    expected = set(PHASES) - {"other"}
    rows = []
    for step, phases in sorted(times.items()):
        assert set(phases) == expected, (step, phases)
        wall_time = wall_times[step]
        other = wall_time - sum(phases.values())
        assert other >= 0 and wall_time > 0, (step, other)
        rows.append({"step": step, "warmup": step <= warmup, "wall_s": wall_time, **phases, "other": other})

    with (output / "phase_steps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "warmup", "wall_s", *PHASES])
        writer.writeheader()
        writer.writerows(rows)

    measured = [row for row in rows if not row["warmup"]]
    wall_sum = sum(row["wall_s"] for row in measured)
    aggregates = [
        (label, statistics.mean(row[key] for row in measured) * 1000,
         sum(row[key] for row in measured) / wall_sum * 100)
        for key, label in PHASES.items()
    ]
    aggregates.sort(key=lambda row: row[2], reverse=True)
    with (output / "phase_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["phase", "mean_ms", "share_percent"])
        writer.writerows(aggregates)

    print_summary(output, aggregates, measured, warmup)


def print_summary(output, aggregates, measured, warmup):
    step_ms = statistics.mean(row["wall_s"] for row in measured) * 1000
    lines = [
        "V0 phase timing on ALFWorld decision contexts",
        f"{warmup} warmup steps and {len(measured)} measured steps. Mean profiled step: {step_ms:.1f} ms.",
        "",
        f"{'Phase':<41} {'Mean ms':>8} {'Share':>8}",
    ]
    lines.extend(f"{label:<41} {ms:>8.1f} {share:>7.1f}%" for label, ms, share in aggregates)
    lines.extend([
        "",
        "Phase timings use synchronized host wall time. The GPU synchronization can",
        "change overlap and add overhead. Use the separate formal runs for speedups.",
        "The forward rows time the backbones. Both output heads are counted with",
        "distillation loss. Backward includes activation checkpoint recomputation.",
        "Other work includes untimed data preparation, gradient clipping and callbacks.",
    ])
    text = "\n".join(lines) + "\n"
    (output / "phase_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.steps <= 0 or args.warmup < 0:
        parser.error("steps must be positive and warmup must be nonnegative")

    timer = PhaseTimer()
    train_args = [
        "train.py", "--variant", "v0", "--data", str(args.data), "--output", str(args.output),
        "--steps", str(args.steps), "--warmup", str(args.warmup),
    ]
    with profile_trainer(timer), patch.object(sys, "argv", train_args):
        train_main()
    write_report(args.output, timer.times, args.steps, args.warmup)


if __name__ == "__main__":
    main()
