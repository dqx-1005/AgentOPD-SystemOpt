#!/usr/bin/env bash
set -euo pipefail
python --version
python -m pip list --format=freeze
nvidia-smi
uname -srm
