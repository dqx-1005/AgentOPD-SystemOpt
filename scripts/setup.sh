#!/usr/bin/env bash
set -euo pipefail
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# TRL stable release supplies the trainer and pulls its compatible vLLM/PEFT integration dependencies.
python -m pip install 'trl[vllm,peft]==1.19.0' 'PyYAML>=6,<7' 'psutil>=6,<8' 'pytest>=8,<10'
python -m pip check
python -m pip list --format=freeze > requirements.lock
bash scripts/check_env.sh
