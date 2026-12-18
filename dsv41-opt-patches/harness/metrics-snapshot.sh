#!/usr/bin/env bash
set -euo pipefail
LABEL="${1:-snapshot}"
OUT=/fast/scratch/dsv41-local-deploy/bench/metrics
mkdir -p "$OUT"
STAMP=$(date +%Y%m%d-%H%M%S)
FILE="$OUT/${LABEL}-${STAMP}.txt"
{
  echo "timestamp=$(date -Is)"
  echo '=== free -b ==='
  free -b
  echo '=== nvidia-smi ==='
  nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu,power.draw --format=csv
  echo '=== vmstat 1 3 ==='
  vmstat 1 3
  echo '=== disk ==='
  df -BG /fast /home
  echo '=== server processes ==='
  pgrep -af 'llama-server' || true
  for pid in $(pgrep -f 'llama-b13299/llama-b13299/llama-server' || true); do
    echo "--- /proc/$pid/status ---"
    grep -E 'Name|State|VmPeak|VmSize|VmRSS|RssAnon|RssFile|Threads' "/proc/$pid/status" || true
    echo "--- /proc/$pid/io ---"
    cat "/proc/$pid/io" || true
    echo "--- /proc/$pid/stat (majflt) ---"
    awk '{print "majflt=" $12, "cmajflt=" $13}' "/proc/$pid/stat" || true
  done
} > "$FILE"
cat "$FILE"
ln -sfn "$FILE" "$OUT/${LABEL}-latest.txt"
printf 'METRICS_FILE=%s\n' "$FILE"
