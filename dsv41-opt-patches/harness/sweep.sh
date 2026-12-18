#!/usr/bin/env bash
# Serial tuning sweep: one server at a time, one changed variable per entry.
# usage: sweep.sh PROMPT_CHARS 'label ENV=val ENV=val' ['label2 ...' ...]
set -uo pipefail
ROOT=/fast/scratch/dsv41-local-deploy
PROMPT_CHARS="${1:?usage: sweep.sh PROMPT_CHARS 'label ENV=val ...' ...}"
shift
for entry in "$@"; do
  read -r -a parts <<< "$entry"
  # '^' stands for a space inside a value, e.g. EXTRA_ARGS=-Cr^0-7^--cpu-strict^1
  parts=("${parts[@]//^/ }")
  label="${parts[0]}"
  printf 'SWEEP_START label=%s env=%s\n' "$label" "${parts[*]:1}"
  env "${parts[@]:1}" WARM=1 MAX_TOKENS="${MAX_TOKENS:-96}" "$ROOT/tune-one.sh" "$label" "$PROMPT_CHARS"
  printf 'SWEEP_END label=%s rc=%s\n' "$label" "$?"
  grep -hE 'MoE cache|error|failed to|out of memory|CUDA error' "$ROOT/logs/latest.log" | cut -c1-200 | head -8
  sleep 3
done
printf 'SWEEP_ALL_DONE\n'
