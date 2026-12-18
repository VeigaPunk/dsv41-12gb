#!/usr/bin/env bash
set -euo pipefail

ROOT=/fast/scratch/dsv41-local-deploy
LABEL="${1:?usage: tune-one.sh LABEL [PROMPT_CHARS]}"
PROMPT_CHARS="${2:-4000}"
RESULT_DIR="$ROOT/bench/tuning"
mkdir -p "$RESULT_DIR"
export LABEL PROMPT_CHARS

"$ROOT/metrics-snapshot.sh" "${LABEL}-before" > "$RESULT_DIR/${LABEL}-before.log"

export PORT="${PORT:-8080}"
"$ROOT/run-atomicchat.sh" > "$RESULT_DIR/${LABEL}-server-stdout.log" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$RESULT_DIR/${LABEL}.pid"
printf 'SERVER_PID=%s LABEL=%s\n' "$SERVER_PID" "$LABEL"

SAMPLER_PIDS=()
cleanup() {
  for p in "${SAMPLER_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

ready=0
for attempt in $(seq 1 240); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    printf 'SERVER_EXITED_BEFORE_READY label=%s\n' "$LABEL" >&2
    tail -80 "$ROOT/logs/latest.log" >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" > "$RESULT_DIR/${LABEL}-models.json" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 5
done
if [[ "$ready" != 1 ]]; then
  printf 'SERVER_NOT_READY_AFTER_20_MINUTES label=%s\n' "$LABEL" >&2
  tail -80 "$ROOT/logs/latest.log" >&2 || true
  exit 1
fi

"$ROOT/metrics-snapshot.sh" "${LABEL}-ready" > "$RESULT_DIR/${LABEL}-ready.log"

# Read-only samplers for the request phase: per-device I/O and memory/io pressure.
if command -v iostat >/dev/null 2>&1; then
  iostat -dxmt 2 nvme0n1 nvme1n1 > "$RESULT_DIR/${LABEL}-iostat.log" 2>&1 &
  SAMPLER_PIDS+=("$!")
fi
( while :; do printf '%s mem[%s] io[%s] gpu_used_mib=%s\n' "$(date +%T)" \
    "$(tr '\n' ' ' < /proc/pressure/memory)" "$(tr '\n' ' ' < /proc/pressure/io)" \
    "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 2; done \
  > "$RESULT_DIR/${LABEL}-psi.log" 2>&1 ) &
SAMPLER_PIDS+=("$!")

if [[ "${SMOKE:-0}" == 1 ]]; then
  # A failed smoke case is recorded, not fatal: the benchmark still runs.
  "$ROOT/bench_atomic.py" smoke --label "${LABEL}-smoke" \
    | tee "$RESULT_DIR/${LABEL}-smoke.log" || printf 'SMOKE_HAD_FAILURES label=%s\n' "$LABEL"
fi

if [[ "${SKIP_BENCH:-0}" != 1 ]]; then
  if [[ "${WARM:-0}" == 1 ]]; then warm_flag=(--warm); else warm_flag=(); fi
  "$ROOT/bench_atomic.py" bench --prompt-chars "$PROMPT_CHARS" \
    --max-tokens "${MAX_TOKENS:-64}" "${warm_flag[@]}" --label "$LABEL" \
    | tee "$RESULT_DIR/${LABEL}-bench.log"
fi

# Optional extra probe against the live server (e.g. det_check.py, a vision test).
if [[ -n "${POST_CMD:-}" ]]; then
  (cd "$ROOT" && bash -c "$POST_CMD") | tee "$RESULT_DIR/${LABEL}-post.log" \
    || printf 'POST_CMD_FAILED label=%s\n' "$LABEL"
fi

"$ROOT/metrics-snapshot.sh" "${LABEL}-after" > "$RESULT_DIR/${LABEL}-after.log"
printf 'TUNE_RUN_COMPLETE label=%s\n' "$LABEL"
