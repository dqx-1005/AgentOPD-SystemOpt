#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
variants="v0,v1,v2,v3"
steps=50
repeats=3
warmup=3
while (($#)); do
  case "$1" in
    --variants) variants="$2"; shift 2;;
    --steps) steps="$2"; shift 2;;
    --repeats) repeats="$2"; shift 2;;
    --warmup) warmup="$2"; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
IFS=',' read -ra names <<< "$variants"
for variant in "${names[@]}"; do
  case "$variant" in v0|v1|v2|v3) ;; *) echo "invalid variant: $variant" >&2; exit 2;; esac
  for ((repeat=1; repeat<=repeats; repeat++)); do
    out="results/${variant}_r${repeat}_$(date -u +%Y%m%dT%H%M%SZ)"
    bash scripts/collect_env.sh > "${out}.env.txt"
    python scripts/train.py --variant "$variant" --steps "$steps" --warmup "$warmup" --output "$out" 2>&1 | tee "${out}.stdout.log"
    mv "${out}.env.txt" "$out/env.txt"
    mv "${out}.stdout.log" "$out/stdout.log"
  done
done
