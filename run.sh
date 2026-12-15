#!/usr/bin/env bash
# Launch llama-server for DeepSeek-V4.1-Flash-1214 (AtomicChat IQ2_XXS + Engram Q3_K, runtime LoRA)
# on a 12 GB GPU. Every value below can be overridden from the environment or config.env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ ! -f "$ROOT/config.env" ]] || { set -a; . "$ROOT/config.env"; set +a; }

MODELS="${MODELS:-$ROOT/models}"
PREFIX=DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K
MODEL_DIR="${MODEL_DIR:-$MODELS/IQ2_XXS-Engram-Q3_K}"
MODEL="$MODEL_DIR/$PREFIX-00001-of-00007.gguf"
# The Engram shard may live on another drive.
ENGRAM_SHARD="${ENGRAM_SHARD:-$MODEL_DIR/$PREFIX-00003-of-00007.gguf}"
LORA="${LORA:-$MODELS/lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf}"
MMPROJ="${MMPROJ:-$MODELS/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf}"
USE_LORA="${USE_LORA:-1}"
LORA_SCALE="${LORA_SCALE:-2.0}"

ENGINE_DIR="${ENGINE_DIR:-$ROOT/engine/out/patched/bin}"
export LD_LIBRARY_PATH="$ENGINE_DIR:${CUDA_ROOT:-/opt/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# PROFILE picks the measured operating point:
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
THREADS="${THREADS:-8}"
# CPU list to pin to, e.g. 0-7 for one CCD of a two-CCD Ryzen. Empty = no pinning.
CPU_RANGE="${CPU_RANGE-}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-$P_MOE}"

# Variables read by the patches. TUNED_ENV=0 leaves all of them unset, which makes the
# patched build behave like the unpatched one.
if [[ "${TUNED_ENV:-1}" == 1 ]]; then
  export LLAMA_MOE_CACHE_RAM_MIB="${LLAMA_MOE_CACHE_RAM_MIB-12288}"        # pinned host-RAM expert tier
  export LLAMA_LORA_EXPERTS_DEVICE="${LLAMA_LORA_EXPERTS_DEVICE-gpu}"      # adapter expert tensors on the GPU (+435 MiB VRAM)
  export LLAMA_MOE_PREFILL_IO_THREADS="${LLAMA_MOE_PREFILL_IO_THREADS-8}"  # populate selected experts before CPU prompt batches
  export LLAMA_MMAP_NO_POPULATE="${LLAMA_MMAP_NO_POPULATE-1}"              # skip the prefault of the whole mapping at start
  export LLAMA_MOE_CACHE_DIRECT_IO="${LLAMA_MOE_CACHE_DIRECT_IO-1}"
  export LLAMA_MOE_SMALL_PROMPT_TOKENS="${LLAMA_MOE_SMALL_PROMPT_TOKENS-64}"  # prompts this short go through
  export LLAMA_MOE_SMALL_UBATCH="${LLAMA_MOE_SMALL_UBATCH-8}"                 # the GPU cache path in 8-token steps
  [[ -n "$LLAMA_MOE_CACHE_RAM_MIB" ]] || unset LLAMA_MOE_CACHE_RAM_MIB
  [[ -n "$LLAMA_LORA_EXPERTS_DEVICE" ]] || unset LLAMA_LORA_EXPERTS_DEVICE
fi

PORT="${PORT:-8080}"
# The hybrid KV cache of this architecture cannot rewind without a context checkpoint:
# with 0 checkpoints every repeated or extended prompt is evaluated again from token 0.
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-8}"
CKPT_MIN_STEP="${CKPT_MIN_STEP:-256}"
LOG_DIR="${LOG_DIR:-$ROOT/.logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-$(date +%Y%m%d-%H%M%S).log"

for f in "$MODEL" "$ENGRAM_SHARD" "$ENGINE_DIR/llama-server"; do
  [[ -e "$f" ]] || { printf 'not found: %s\n' "$f" >&2; exit 2; }
done
[[ "$USE_LORA" != 1 || -e "$LORA" ]] || { printf 'not found: %s\n' "$LORA" >&2; exit 2; }

args=(
  -m "$MODEL" --shard "$ENGRAM_SHARD" --alias atomicchat-dsv41-iq2xxs-q3k
  --jinja --reasoning-format deepseek --chat-template-kwargs '{"reasoning_effort":50}'
  -c "$CTX" -np "$NP" -ub "$UBATCH" -b "$BATCH" -t "$THREADS" -tb "$THREADS"
  -fa auto -ngl 99 -cmoe --moe-cache-mib "$MOE_CACHE_MIB" --moe-cache-cpu-share 0
  -lm mmap -lzm on -ot 'per_layer_token_embd.weight=CPU'
  -nr --fit off --no-op-offload
  --cache-ram 512 --ctx-checkpoints "$CTX_CHECKPOINTS" --checkpoint-min-step "$CKPT_MIN_STEP"
  --metrics --no-ui -ctk f16 -ctv f16
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
  --host 127.0.0.1 --port "$PORT"
)
[[ "$USE_LORA" != 1 ]] || args+=(--lora-scaled "${LORA}:${LORA_SCALE}")
[[ -z "$CPU_RANGE" ]] || args+=(-Cr "$CPU_RANGE" --cpu-strict 1 -Crb "$CPU_RANGE" --cpu-strict-batch 1)
[[ "$PROFILE" != vision ]] || args+=(--mmproj "$MMPROJ" --image-max-tokens 256)

exec "$ENGINE_DIR/llama-server" "${args[@]}" >> "$LOG_FILE" 2>&1
