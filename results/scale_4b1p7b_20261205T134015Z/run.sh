#!/usr/bin/env bash
set -euo pipefail
opd_project="$1"
opd_out="$2"
cd "$opd_project"
opd_phase=waiting_for_teacher
opd_status="$opd_out/scale.status"
set_phase() {
    opd_phase="$1"
    printf 'phase=%s\n' "$opd_phase" > "$opd_status"
}
finish() {
    opd_code=$?
    printf 'phase=%s\nexit=%s\n' "$opd_phase" "$opd_code" > "$opd_status"
}
trap finish EXIT
set_phase waiting_for_teacher
printf '[%s] Waiting for Qwen3-4B teacher weights.\n' "$(date '+%F %T %Z')"
while :; do
    opd_screens="$(screen -ls || true)"
    if ! rg -q '\.qwen4-download[[:space:]]' <<< "$opd_screens"; then
        break
    fi
    sleep 15
done
rg -q 'Snapshot ready' model/Qwen3-4B.download.log

source .venv/bin/activate
export OPD_STUDENT_MODEL="$PWD/model/Qwen3-1.7B"
export OPD_TEACHER_MODEL="$PWD/model/Qwen3-4B"
export OPD_STUDENT_REVISION=master OPD_TEACHER_REVISION=master
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MAX_JOBS=4
set_phase validating_models
python - <<'PY'
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open

assert torch.__version__ == '2.12.1+cu130' and torch.version.cuda == '13.0'
for key in ('OPD_STUDENT_MODEL', 'OPD_TEACHER_MODEL'):
    root = Path(os.environ[key])
    config = json.loads((root / 'config.json').read_text())
    assert 'quantization_config' not in config
    index = json.loads((root / 'model.safetensors.index.json').read_text())
    files = sorted(set(index['weight_map'].values()))
    assert sum((root / name).stat().st_size for name in files) >= index['metadata']['total_size']
    for name in files:
        with safe_open(root / name, framework='pt') as handle:
            assert handle.keys()
    print(key, root.name, len(files), 'validated weight files')
PY

set_phase training
opd_data="$PWD/results/formal_20261205T123755Z/input/turns.jsonl"
opd_variant=v3
opd_fit="$opd_out/fit_$opd_variant"
run_training() {
    python scripts/train.py --variant "$opd_variant" --steps 50 --warmup 3 \
        --data "$opd_data" --output "$opd_fit" --save-adapter 2>&1 | tee "$opd_fit.log"
}
if ! run_training; then
    if ! rg -qi 'CUDA out of memory|torch.OutOfMemoryError|available memory.*less than|No available memory for the cache blocks' "$opd_fit.log"; then
        exit 1
    fi
    printf 'V3 exceeded its memory budget. Retrying with V2 native generation.\n'
    opd_variant=v2
    opd_fit="$opd_out/fit_$opd_variant"
    run_training
fi
set_phase evaluating
python scripts/eval_actions.py \
    --eval-data results/eval_20261205T132132Z/heldout_labeled.jsonl \
    --student "$OPD_STUDENT_MODEL" --teacher "$OPD_TEACHER_MODEL" \
    --adapter "student_$opd_variant=$opd_fit/adapter" --output "$opd_out/scores"
python - "$opd_fit" "$opd_out" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

fit, output = map(Path, sys.argv[1:])
summary = json.loads((fit / 'summary.json').read_text())
assert summary['steps'] == 53 and summary['warmup'] == 3 and summary['adapter_changed']
if summary['variant'] == 'v3':
    assert summary['last_vllm_synced_step'] == 52
steps = [json.loads(line) for line in (fit / 'steps.jsonl').read_text().splitlines()]
measured = [row['wall_step_s'] for row in steps if 'wall_step_s' in row and not row['warmup']]
assert len(measured) == 50
with (fit / 'gpu_metrics.csv').open() as handle:
    gpu = [float(row['gpu_memory_mib']) for row in csv.DictReader(handle) if row['gpu_memory_mib']]
report = (
    "Qwen3-4B teacher → Qwen3-1.7B student, BF16 LoRA\n"
    f"{summary['variant'].upper()}, batch size 2, 3 warmup and 50 measured steps.\n"
    f"Median step: {statistics.median(measured):.3f} s. Training wall time: {summary['train_wall_s']:.1f} s.\n"
    f"Sampled GPU peak: {max(gpu) / 1024:.2f} GiB.\n\n"
    + (output / 'scores/summary.txt').read_text()
)
(output / 'summary.txt').write_text(report, encoding='utf-8')
print(report)
PY
python -m pip list --format=freeze > "$opd_out/requirements.lock"
set_phase complete
