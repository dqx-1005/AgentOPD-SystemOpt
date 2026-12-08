#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
for variant in v0 v1 v2; do
  out="results/smoke_${variant}_$(date -u +%Y%m%dT%H%M%SZ)"
  bash scripts/collect_env.sh > "${out}.env.txt"
  python scripts/train.py --variant "$variant" --smoke --output "$out" 2>&1 | tee "${out}.stdout.log"
  mv "${out}.env.txt" "$out/env.txt"
  mv "${out}.stdout.log" "$out/stdout.log"
done
