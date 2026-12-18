#!/usr/bin/env bash
set -euo pipefail

# ATOMICCHAT_ROOT relocates the deployment (prebuilt engine, default build and log dirs).
ROOT="${ATOMICCHAT_ROOT:-/fast/scratch/dsv41-local-deploy}"
# MODEL_DIR may be a directory of symlinks that spreads shards over several drives.
MODEL_DIR="${MODEL_DIR:-/fast/models/dsv41/AtomicChat-IQ2_XXS-Q3K/IQ2_XXS-Engram-Q3_K}"
MODEL="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf"
ENGRAM_SHARD="${ENGRAM_SHARD:-/home/vgpnk/models/dsv41/atomicchat-engram-q3k/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00003-of-00007.gguf}"
LORA="${LORA:-/fast/models/dsv41/AtomicChat-IQ2_XXS-Q3K/lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf}"
USE_LORA="${USE_LORA:-1}"
LORA_SCALE="${LORA_SCALE:-2.0}"
# ENGINE_DIR selects the engine build: the official prebuilt by default, or a
# source build such as $ROOT/build/out/<name>/bin (linked against the system CUDA).
PREBUILT_DIR="$ROOT/llama-b13299/llama-b13299"
TUNED_DIR="$ROOT/build/out/p5/bin"
if [[ -z "${ENGINE_DIR:-}" ]]; then
  if [[ -x "$TUNED_DIR/llama-server" ]]; then ENGINE_DIR="$TUNED_DIR"; else ENGINE_DIR="$PREBUILT_DIR"; fi
fi
if [[ "$ENGINE_DIR" == "$PREBUILT_DIR" ]]; then
  ENGINE_LIBS="$PREBUILT_DIR:$ROOT/llama-b13299/cudart-llama-b13299-bin-ubuntu-cuda-12.8-x64"
else
  ENGINE_LIBS="$ENGINE_DIR:/opt/cuda/lib64"
fi
export LD_LIBRARY_PATH="$ENGINE_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# PROFILE picks the measured operating point (every value can still be overridden):
#   chat   short turns, fastest decode          GPU cache 4096 MiB, -ub 256
#   long   multi-thousand-token prompts          GPU cache 2816 MiB, -ub 2048
#   vision image input (projector on the GPU)    GPU cache 2560 MiB, -ub 256
PROFILE="${PROFILE:-chat}"
case "$PROFILE" in
  chat)   P_MOE=4096; P_UB=256 ;;
  long)   P_MOE=2816; P_UB=2048 ;;
  vision) P_MOE=2560; P_UB=256 ;;
  *) printf 'unknown PROFILE: %s (chat|long|vision)\n' "$PROFILE" >&2; exit 2 ;;
esac
CTX="${CTX:-8192}"
NP="${NP:-1}"
UBATCH="${UBATCH:-$P_UB}"
BATCH="${BATCH:-2048}"
# 8 threads on one CCD (CPUs 0-7): 12 or 16 threads, or unpinned placement across
# both CCDs, measured up to 2x slower at prompt processing on this 9950X.
THREADS="${THREADS:-8}"
CPU_RANGE="${CPU_RANGE-0-7}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-$P_MOE}"
MMPROJ="${MMPROJ:-/fast/models/dsv41/AtomicChat-IQ2_XXS-Q3K/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf}"
# Knobs of the patched engine build (ignored by the official prebuilt binary).
if [[ "$ENGINE_DIR" != "$PREBUILT_DIR" ]]; then
  export LLAMA_MOE_CACHE_RAM_MIB="${LLAMA_MOE_CACHE_RAM_MIB-12288}"        # pinned host-RAM expert tier
  export LLAMA_LORA_EXPERTS_DEVICE="${LLAMA_LORA_EXPERTS_DEVICE-gpu}"      # adapter expert tensors on the GPU (+435 MiB VRAM)
  export LLAMA_MOE_PREFILL_IO_THREADS="${LLAMA_MOE_PREFILL_IO_THREADS-8}"  # populate selected experts before CPU prompt batches
  export LLAMA_MMAP_NO_POPULATE="${LLAMA_MMAP_NO_POPULATE-1}"              # skip the 139 GB prefault at start
  export LLAMA_MOE_CACHE_DIRECT_IO="${LLAMA_MOE_CACHE_DIRECT_IO-1}"
  export LLAMA_MOE_SMALL_PROMPT_TOKENS="${LLAMA_MOE_SMALL_PROMPT_TOKENS-64}"  # prompts this short go through
  export LLAMA_MOE_SMALL_UBATCH="${LLAMA_MOE_SMALL_UBATCH-8}"                 # the GPU cache path in 8-token steps
  [[ -n "$LLAMA_MOE_CACHE_RAM_MIB" ]] || unset LLAMA_MOE_CACHE_RAM_MIB
  [[ -n "$LLAMA_LORA_EXPERTS_DEVICE" ]] || unset LLAMA_LORA_EXPERTS_DEVICE
fi
REASONING_EFFORT="${REASONING_EFFORT:-50}"
PORT="${PORT:-8080}"
CTK="${CTK:-f16}"
CTV="${CTV:-f16}"
FA="${FA:-auto}"
CACHE_RAM="${CACHE_RAM:-512}"
OP_OFFLOAD="${OP_OFFLOAD:-off}"
MOE_CACHE_CPU_SHARE="${MOE_CACHE_CPU_SHARE:-0}"
FIT="${FIT:-off}"
NGL="${NGL:-99}"
# deepseek41 uses a hybrid KV cache that cannot rewind without a context checkpoint:
# with 0 checkpoints every repeated/extended prompt is re-evaluated from token 0.
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-8}"
CKPT_MIN_STEP="${CKPT_MIN_STEP:-256}"
# 3 = default; 4 also shows library INFO (offload, MoE cache slots, direct I/O, LoRA).
LOG_VERBOSITY="${LOG_VERBOSITY:-3}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-$(date +%Y%m%d-%H%M%S).log"
ln -sfn "$LOG_FILE" "$LOG_DIR/latest.log"

if [[ ! -e "$MODEL" ]]; then
  printf 'MODEL NOT READY: %s\n' "$MODEL" >&2
  exit 2
fi
if [[ "$USE_LORA" == 1 && ! -e "$LORA" ]]; then
  printf 'UNCENSORED LORA NOT READY: %s (set USE_LORA=0 only for backbone A/B)\n' "$LORA" >&2
  exit 2
fi
if [[ ! -e "$ENGRAM_SHARD" ]]; then
  printf 'ENGRAM SHARD NOT READY: %s\n' "$ENGRAM_SHARD" >&2
  exit 2
fi

args=(
  -m "$MODEL"
  --shard "$ENGRAM_SHARD"
  --alias atomicchat-dsv41-iq2xxs-q3k
  --jinja --reasoning-format deepseek
  --chat-template-kwargs "{\"reasoning_effort\":${REASONING_EFFORT}}"
  -c "$CTX" -np "$NP" -ub "$UBATCH" -b "$BATCH" -t "$THREADS" -tb "$THREADS"
  -fa "$FA" -ngl "$NGL" -cmoe --moe-cache-mib "$MOE_CACHE_MIB"
  -lm mmap -lzm on -ot 'per_layer_token_embd.weight=CPU'
  -nr --fit "$FIT"
  --cache-ram "$CACHE_RAM" --ctx-checkpoints "$CTX_CHECKPOINTS" --checkpoint-min-step "$CKPT_MIN_STEP"
  --metrics --no-ui -lv "$LOG_VERBOSITY"
  -ctk "$CTK" -ctv "$CTV"
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
  --host 127.0.0.1 --port "$PORT"
)
if [[ "$USE_LORA" == 1 ]]; then args+=(--lora-scaled "${LORA}:${LORA_SCALE}"); fi
if [[ -n "$CPU_RANGE" ]]; then args+=(-Cr "$CPU_RANGE" --cpu-strict 1 -Crb "$CPU_RANGE" --cpu-strict-batch 1); fi
if [[ "$PROFILE" == vision ]]; then args+=(--mmproj "$MMPROJ" --image-max-tokens 256); fi
if [[ "$OP_OFFLOAD" == off ]]; then args+=(--no-op-offload); fi
if [[ -n "$MOE_CACHE_CPU_SHARE" ]]; then args+=(--moe-cache-cpu-share "$MOE_CACHE_CPU_SHARE"); fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # EXTRA_ARGS is intentionally shell-split for benchmark-only flags.
  read -r -a extra <<< "$EXTRA_ARGS"
  args+=("${extra[@]}")
fi

printf 'LAUNCH' | tee -a "$LOG_FILE"
printf ' %q' "${args[@]}" | tee -a "$LOG_FILE"
printf '\nLOG_FILE=%s\n' "$LOG_FILE" | tee -a "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1
exec "$ENGINE_DIR/llama-server" "${args[@]}"
