#!/usr/bin/env bash
set -euo pipefail
opd_project="$1"
opd_out="$2"
opd_status="$opd_out/compare_v0_v3.status"
opd_phase=training_v0
set_phase() {
    opd_phase="$1"
    printf 'phase=%s\n' "$opd_phase" > "$opd_status"
}
finish() {
    opd_code=$?
    printf 'phase=%s\nexit=%s\n' "$opd_phase" "$opd_code" > "$opd_status"
}
trap finish EXIT
set_phase training_v0
cd "$opd_project"
source .venv/bin/activate
export OPD_STUDENT_MODEL="$PWD/model/Qwen3-1.7B"
export OPD_TEACHER_MODEL="$PWD/model/Qwen3-4B"
export OPD_STUDENT_REVISION=master OPD_TEACHER_REVISION=master
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MAX_JOBS=4
python scripts/train.py --variant v0 --steps 50 --warmup 3 \
    --data "$PWD/results/formal_20261205T123755Z/input/turns.jsonl" \
    --output "$opd_out/fit_v0" --save-adapter 2>&1 | tee "$opd_out/fit_v0.log"

set_phase evaluating
python scripts/eval_actions.py \
    --eval-data results/eval_20261205T132132Z/heldout_labeled.jsonl \
    --student "$OPD_STUDENT_MODEL" --teacher "$OPD_TEACHER_MODEL" \
    --v0-adapter "$opd_out/fit_v0/adapter" --v3-adapter "$opd_out/fit_v3/adapter" \
    --output "$opd_out/scores_v0_v3"
python - "$opd_out" <<'PY'
from collections import defaultdict
import json
import math
import sys
from pathlib import Path

import yaml

root = Path(sys.argv[1])
scores = root / "scores_v0_v3"
runs = [root / f"fit_{variant}" for variant in ("v0", "v3")]
meta = [json.loads((run / "run_meta.json").read_text()) for run in runs]
for key in ("data_sha256", "student", "teacher", "student_revision", "teacher_revision", "seed", "warmup"):
    assert meta[0][key] == meta[1][key]
configs = [yaml.safe_load((run / "config_resolved.yaml").read_text()) for run in runs]
for config in configs:
    settings = config["trl"]
    del settings["use_vllm"]
    for key in ("model_init_kwargs", "teacher_model_init_kwargs"):
        del settings[key]["attn_implementation"]
assert configs[0] == configs[1]
for run in runs:
    summary = json.loads((run / "summary.json").read_text())
    assert summary["steps"] == 53 and summary["warmup"] == 3 and summary["adapter_changed"]
    assert math.isfinite(summary["train_loss"])

def load(name):
    rows = [json.loads(line) for line in (scores / f"{name}.predictions.jsonl").read_text().splitlines()]
    return {(row["episode_id"], row["turn_id"]): row for row in rows}

base, optimized = (load(name) for name in ("student_v0", "student_v3"))
assert base.keys() == optimized.keys() and len(base) == 55
episodes = defaultdict(list)
for key, row in base.items():
    assert row["expert_action"] == optimized[key]["expert_action"]
    episodes[key[0]].append((row, optimized[key]))
lines = [
    "Qwen3-4B → Qwen3-1.7B, V0 versus V3 accuracy comparison",
    "Matched BF16 LoRA training, same seed and data, one run per variant with 53 updates.",
    "",
    (scores / "summary.txt").read_text().strip(),
    "",
    "Paired V3 vs V0 differences on the same 55 decisions:",
]
for metric in ("expert_match", "admissible_action"):
    gained = sum(not base[key][metric] and optimized[key][metric] for key in base)
    lost = sum(base[key][metric] and not optimized[key][metric] for key in base)
    lines.append(f"{metric}: {gained} gained, {lost} lost (net {gained - lost:+d})")
changed = sum(
    " ".join(base[key]["prediction"].casefold().split())
    != " ".join(optimized[key]["prediction"].casefold().split())
    for key in base
)
lines.append(f"Normalized predictions changed on {changed}/55 contexts.")
lines.append("")
lines.append("Per-episode V0 → V3 counts:")
for name, pairs in sorted(episodes.items()):
    exact = [sum(pair[i]["expert_match"] for pair in pairs) for i in range(2)]
    admissible = [sum(pair[i]["admissible_action"] for pair in pairs) for i in range(2)]
    lines.append(
        f"{name}: {len(pairs)} decisions, expert matches {exact[0]} → {exact[1]}, "
        f"admissible actions {admissible[0]} → {admissible[1]}."
    )
lines.extend(["", "These four episodes and one seed support a descriptive comparison."])
text = "\n".join(lines) + "\n"
(scores / "paired_summary.txt").write_text(text, encoding="utf-8")
print(text)
PY
set_phase complete
