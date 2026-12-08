#!/usr/bin/env bash
set -euo pipefail
opd_project="$1"
opd_out="$2"
opd_status="$opd_out/train.status"
trap 'opd_exit=$?; printf "exit=%s\n" "$opd_exit" > "$opd_status"' EXIT
printf 'running\n' > "$opd_status"
cd "$opd_project"
source .venv/bin/activate
export OPD_STUDENT_MODEL="$PWD/model/Qwen3-0.6B"
export OPD_TEACHER_MODEL="$PWD/model/Qwen3-1.7B"
export OPD_STUDENT_REVISION=master OPD_TEACHER_REVISION=master
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MAX_JOBS=4
for opd_variant in v0 v3; do
    python scripts/train.py --variant "$opd_variant" --steps 50 --warmup 3 \
        --data results/formal_20261205T123755Z/input/turns.jsonl \
        --output "$opd_out/fit_$opd_variant" --save-adapter \
        2>&1 | tee "$opd_out/fit_$opd_variant.log"
done
