#!/usr/bin/env bash
set -euo pipefail
python --version
python -m pip --version
python -m pip check
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'PY'
import importlib.metadata as m
import torch
import vllm
import peft
import datasets
from trl import DistillationConfig, DistillationTrainer
from src.config import load_config, validate_trl_keys
for package in ('torch','trl','transformers','peft','vllm','datasets','accelerate'):
    print(package, m.version(package))
print('CUDA', torch.version.cuda, torch.cuda.is_available(), 'BF16', torch.cuda.is_bf16_supported())
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit('CUDA with BF16 is required for GPU smoke')
for variant in ('v0','v1','v2','v3'):
    validate_trl_keys(load_config(variant), DistillationConfig)
print('TRL API', DistillationTrainer.__name__, 'OK')
PY
