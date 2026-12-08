#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def summarize_run(path: Path):
    metadata = json.loads((path / "run_meta.json").read_text())
    rows = [json.loads(x) for x in (path / "steps.jsonl").read_text().splitlines()]
    by_step = {}
    for row in rows:
        by_step.setdefault(row["step"], {}).update(row)
    measured = [r for r in by_step.values() if not r.get("warmup", True) and r.get("wall_step_s") is not None]
    if not measured:
        raise ValueError(f"no measured steps: {path}")
    times = [r["wall_step_s"] for r in measured]
    gen = [r.get("trl", {}).get("completions/mean_length") for r in measured]
    gpu = list(csv.DictReader((path / "gpu_metrics.csv").open(newline="")))
    gpu_mem = [float(r["gpu_memory_mib"]) for r in gpu if r["gpu_memory_mib"] not in ("", "None")]
    return {"run": path.name, "variant": metadata["variant"], "steps": len(measured),
            "measured_wall_s": sum(times), "mean_step_s": statistics.mean(times),
            "p50_step_s": statistics.median(times), "p95_step_s": sorted(times)[max(0, min(len(times)-1, int(.95*len(times)+.999)-1))],
            "steps_per_s": len(times)/sum(times), "gpu_sampled_peak_mib": max(gpu_mem) if gpu_mem else None,
            "mean_completion_tokens": statistics.mean(x for x in gen if x is not None) if any(x is not None for x in gen) else None,
            "data_sha256": metadata["data_sha256"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    paths = sorted(x for x in args.results.iterdir() if x.is_dir() and (x/"summary.json").is_file())
    if not paths:
        raise SystemExit("no completed runs")
    rows = [summarize_run(x) for x in paths]
    out = args.results / "comparison.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
