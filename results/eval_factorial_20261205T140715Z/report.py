import csv
import json
import math
import sys
from pathlib import Path

import yaml

root = Path(sys.argv[1])
pairs = {
    "qwen4b_1p7b": Path("results/scale_4b1p7b_20261205T134015Z"),
    "qwen1p7b_0p6b": Path("results/eval_20261205T132132Z"),
}
variants = ("v0", "v1", "v2", "v3")
comparisons = (
    ("vLLM with eager", "v0", "v1"),
    ("vLLM with SDPA", "v2", "v3"),
    ("SDPA with native generation", "v0", "v2"),
    ("SDPA with vLLM", "v1", "v3"),
)
all_scores = []
paired_changes = []
lines = [
    "ALFWorld heldout accuracy for all four OPD configurations",
    "BF16 LoRA, 53 optimizer updates per run, seed 42, one run per configuration.",
    "55 fixed contexts from four different heldout episodes for both model pairs.",
    "Same greedy decoding, tokenization, and maximum 32 generated tokens.",
    "Exact match normalizes whitespace and case. Admissibility uses replayed game commands.",
]

for key, existing in pairs.items():
    pair = root / key
    runs = {
        variant: (existing if variant in {"v0", "v3"} else pair) / f"fit_{variant}"
        for variant in variants
    }
    metadata = []
    configs = []
    for variant, run in runs.items():
        info = json.loads((run / "run_meta.json").read_text())
        assert info.pop("variant") == variant
        metadata.append(info)
        config = yaml.safe_load((run / "config_resolved.yaml").read_text())
        trl = config["trl"]
        assert trl.pop("use_vllm") == (variant in {"v1", "v3"})
        expected = "sdpa" if variant in {"v2", "v3"} else "eager"
        for field in ("model_init_kwargs", "teacher_model_init_kwargs"):
            assert trl[field].pop("attn_implementation") == expected
        config["data"]["path"] = str(Path(config["data"]["path"]).resolve())
        configs.append(config)
        summary = json.loads((run / "summary.json").read_text())
        assert summary["steps"] == 53 and summary["warmup"] == 3
        assert summary["adapter_changed"] and math.isfinite(summary["train_loss"])
        if variant in {"v1", "v3"}:
            assert summary["last_vllm_synced_step"] == 52
    assert all(info == metadata[0] for info in metadata) and all(cfg == configs[0] for cfg in configs)

    lines.extend(["", key, (pair / "scores/summary.txt").read_text().strip(), "", "Paired changes:"])
    with (pair / "scores/accuracy.csv").open() as handle:
        scores = {row["model"]: row for row in csv.DictReader(handle)}
    assert set(scores) == {"student_base", "teacher", *(f"student_{v}" for v in variants)}
    all_scores.extend({"pair": key, **scores[label]}
                      for label in ("student_base", "teacher", *(f"student_{v}" for v in variants)))

    predictions = {}
    for variant in variants:
        path = pair / "scores" / f"student_{variant}.predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        predictions[variant] = {(row["episode_id"], row["turn_id"]): row for row in rows}
        assert len(predictions[variant]) == len(rows) == 55
    assert all(predictions[v].keys() == predictions["v0"].keys() for v in variants)
    for change, before, after in comparisons:
        left, right = predictions[before], predictions[after]
        for metric in ("expert_match", "admissible_action"):
            gained = sum(not left[k][metric] and right[k][metric] for k in left)
            lost = sum(left[k][metric] and not right[k][metric] for k in left)
            paired_changes.append({
                "pair": key, "change": change, "before": before, "after": after,
                "metric": metric, "gained": gained, "lost": lost, "net": gained - lost,
            })
            lines.append(f"{before.upper()} → {after.upper()} ({change}), {metric}: "
                         f"{gained} gained, {lost} lost, net {gained - lost:+d}.")

for filename, records in (("comparison.csv", all_scores), ("paired_changes.csv", paired_changes)):
    with (root / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
lines.extend(["", "One seed and four heldout episodes support a descriptive comparison."])
report = "\n".join(lines) + "\n"
(root / "summary.txt").write_text(report, encoding="utf-8")
print(report)
