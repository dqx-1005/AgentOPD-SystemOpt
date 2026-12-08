#!/usr/bin/env bash
set -euo pipefail
opd_project="$1"
opd_out="$2"
cd "$opd_project"
opd_phase=starting
opd_status="$opd_out/status.txt"
set_phase() {
    opd_phase="$1"
    printf 'phase=%s\n' "$opd_phase" > "$opd_status"
}
finish() {
    opd_code=$?
    printf 'phase=%s\nexit=%s\n' "$opd_phase" "$opd_code" > "$opd_status"
}
trap finish EXIT
set_phase starting
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MAX_JOBS=4
export OPD_STUDENT_REVISION=master OPD_TEACHER_REVISION=master
opd_data="$PWD/results/formal_20261205T123755Z/input/turns.jsonl"
opd_labels="$PWD/results/eval_20261205T132132Z/heldout_labeled.jsonl"

run_pair() {
    local key="$1" student="$2" teacher="$3" existing="$4"
    local pair="$opd_out/$key" variant
    mkdir -p "$pair"
    export OPD_STUDENT_MODEL="$PWD/model/$student" OPD_TEACHER_MODEL="$PWD/model/$teacher"
    for variant in v1 v2; do
        set_phase "${key}_training_${variant}"
        python scripts/train.py --variant "$variant" --steps 50 --warmup 3 \
            --data "$opd_data" --output "$pair/fit_$variant" --save-adapter \
            2>&1 | tee "$pair/fit_$variant.log"
    done
    set_phase "${key}_evaluating"
    python scripts/eval_actions.py \
        --eval-data "$opd_labels" --student "$OPD_STUDENT_MODEL" --teacher "$OPD_TEACHER_MODEL" \
        --v0-adapter "$existing/fit_v0/adapter" --v3-adapter "$existing/fit_v3/adapter" \
        --adapter "student_v1=$pair/fit_v1/adapter" --adapter "student_v2=$pair/fit_v2/adapter" \
        --output "$pair/scores"
}

run_pair qwen4b_1p7b Qwen3-1.7B Qwen3-4B "$PWD/results/scale_4b1p7b_20261205T134015Z"
run_pair qwen1p7b_0p6b Qwen3-0.6B Qwen3-1.7B "$PWD/results/eval_20261205T132132Z"
set_phase summarizing
python "$opd_out/report.py" "$opd_out"
python -m pip list --format=freeze > "$opd_out/requirements.lock"
set_phase complete
