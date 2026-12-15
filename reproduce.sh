#!/usr/bin/env bash
# Reproduce the before/after measurement, the capability checks and the equivalence check.
#
# usage: reproduce.sh build | environment | measure | equivalence | report | all
#
#   build        clone llama.cpp b13299, build it unpatched and with patches/ applied
#   environment  record hardware, source commit, patch and library hashes (measure does this too)
#   measure      before (unpatched build, first-launch settings) and after (patched build, run.sh
#                defaults): launch-to-ready, first token, decode rate, document reuse; then code,
#                tool-call and image checks on the patched build
#   equivalence  greedy decoding with top-5 logprobs: unpatched build vs patched build with every
#                patch variable unset
#   report       print the table and write evidence/<RUN>/REPORT.md
#
# Environment: RUN (default today's date), PORT (default 8089), FIRST_THREADS (default: physical
# cores), plus everything run.sh and build.sh read. Model paths come from config.env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ ! -f "$ROOT/config.env" ]] || { set -a; . "$ROOT/config.env"; set +a; }
RUN="${RUN:-$(date +%Y-%m-%d)}"
EV="$ROOT/evidence/$RUN"
export PORT="${PORT:-8089}"
export LOG_DIR="$ROOT/.logs/$RUN"
URL="http://127.0.0.1:$PORT"
UNPATCHED="$ROOT/engine/out/unpatched/bin"
PATCHED="$ROOT/engine/out/patched/bin"
FIRST_THREADS="${FIRST_THREADS:-$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)}"
# The settings the model was first launched with on the test host, before any tuning.
FIRST_LAUNCH=(ENGINE_DIR="$UNPATCHED" TUNED_ENV=0 THREADS="$FIRST_THREADS" CPU_RANGE= MOE_CACHE_MIB=1024 UBATCH=512 CTX_CHECKPOINTS=0)
mkdir -p "$EV" "$LOG_DIR"

die() { printf 'reproduce.sh: %s\n' "$*" >&2; exit 1; }

# with_server LABEL [VAR=value...] -- COMMAND...   start run.sh, wait until it answers, run, stop.
with_server() {
  local label="$1"; shift
  local -a envs=()
  while [[ "$1" != -- ]]; do envs+=("$1"); shift; done
  shift
  local used
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
  (( used < 1500 )) || die "GPU already holds ${used} MiB; stop other GPU users first"
  local t0 pid
  t0="$(date +%s.%N)"
  env "${envs[@]}" "$ROOT/run.sh" &
  pid=$!
  until curl -fsS --max-time 2 "$URL/v1/models" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || die "server for '$label' exited before it was ready (see $LOG_DIR)"
    sleep 0.25
  done
  python3 -c "import json,sys,time; json.dump({'seconds': round(time.time()-float(sys.argv[1]), 2)}, open(sys.argv[2], 'w'))" \
    "$t0" "$EV/$label-ready.json"
  printf '%s: ready in %s\n' "$label" "$(cat "$EV/$label-ready.json")"
  local rc=0
  "$@" || rc=$?
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  sleep 3
  return "$rc"
}

probes() {  # probes LABEL KIND...
  local label="$1" kind; shift
  for kind in "$@"; do
    "$ROOT/bench/demo.py" "$kind" --url "$URL" --out "$EV/$label-$kind.json"
  done
}

environment() {
  python3 - "$ROOT" "$EV/environment.json" <<'PY'
import hashlib, json, pathlib, subprocess, sys
root, out = pathlib.Path(sys.argv[1]), sys.argv[2]
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ''
json.dump({
    'cpu': sh("lscpu | sed -n 's/^Model name: *//p'"),
    'ram_kib': int(sh("awk '/MemTotal/{print $2}' /proc/meminfo") or 0),
    'gpu': sh('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'),
    'kernel': sh('uname -r'),
    'llama_cpp': {'tag': 'b13299', 'commit': sh(f'git -C {root}/engine/src rev-parse HEAD')},
    'patches': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / 'patches').glob('*.patch'))},
    # llama-server itself is a thin launcher; the patched code lives in the libraries.
    'library_sha256': {n: {lib: sh(f'sha256sum {root}/engine/out/{n}/bin/{lib}').split(' ')[0]
                           for lib in ('libllama.so', 'libggml-base.so', 'libggml-cuda.so', 'libllama-server-impl.so')}
                       for n in ('unpatched', 'patched')},
}, open(out, 'w'), indent=1)
PY
}

stage_build() {
  "$ROOT/build.sh" unpatched
  "$ROOT/build.sh" patched "$ROOT"/patches/*.patch
}

stage_measure() {
  environment
  with_server before "${FIRST_LAUNCH[@]}" -- probes before timeline count reuse
  with_server after ENGINE_DIR="$PATCHED" -- probes after timeline count reuse code tool
  with_server after-vision ENGINE_DIR="$PATCHED" PROFILE=vision -- probes after vision
}

stage_equivalence() {
  with_server eq-unpatched ENGINE_DIR="$UNPATCHED" TUNED_ENV=0 -- "$ROOT/bench/det_check.py" run "$URL" "$EV/eq-unpatched.json"
  with_server eq-patched-off ENGINE_DIR="$PATCHED" TUNED_ENV=0 -- "$ROOT/bench/det_check.py" run "$URL" "$EV/eq-patched-off.json"
  "$ROOT/bench/det_check.py" cmp "$EV/eq-unpatched.json" "$EV/eq-patched-off.json" | tee "$EV/equivalence.txt"
}

case "${1:-}" in
  build) stage_build ;;
  environment) environment ;;
  measure) stage_measure ;;
  equivalence) stage_equivalence ;;
  report) "$ROOT/bench/demo.py" report "$EV" ;;
  all) stage_build; stage_measure; stage_equivalence; "$ROOT/bench/demo.py" report "$EV" ;;
  *) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
