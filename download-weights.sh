#!/usr/bin/env bash
# Download and verify the weights (about 223 GB): AtomicChat IQ2_XXS backbone + Engram Q3_K shard
# and the runtime LoRA, at pinned Hugging Face revisions. Needs aria2c.
#
# usage: download-weights.sh            (reads MODELS and optional ENGRAM_DIR from config.env)
#        VERIFY_ONLY=1 download-weights.sh   check sizes and sha256 of files already present
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ ! -f "$ROOT/config.env" ]] || { set -a; . "$ROOT/config.env"; set +a; }
repo='https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/9fbb67c11e44cbc58506c69854b294bb7b890d38'
lora_repo='https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/resolve/12deff25d87b4bacdade8625616ff2d5660a6cfa'
base="${MODELS:-$ROOT/models}"
backbone="$base/IQ2_XXS-Engram-Q3_K"
# ENGRAM_DIR may point at a second drive; the shard is linked into the backbone directory.
engram="${ENGRAM_DIR:-$backbone}"
lora_dir="$base/lora"
lora="$lora_dir/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf"
prefix='DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K'
mkdir -p "$backbone" "$engram" "$lora_dir"
mmproj="$base/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"

if [[ "${VERIFY_ONLY:-0}" != 1 ]]; then
  pids=()
  fetch() {
    local name="$1" dest="$2"
    aria2c --continue=true --max-connection-per-server=8 --split=8 \
      --min-split-size=16M --file-allocation=none --summary-interval=30 \
      --console-log-level=warn --dir="$dest" --out="$name" \
      "$repo/IQ2_XXS-Engram-Q3_K/$name" &
    pids+=("$!")
  }

  for n in 1 2 4 5 6 7; do
    fetch "$prefix-0000${n}-of-00007.gguf" "$backbone"
  done
  fetch "$prefix-00003-of-00007.gguf" "$engram"

  for pid in "${pids[@]}"; do wait "$pid"; done

  if [[ ! -f "$lora" || "$(stat -L -c %s "$lora")" != 459721984 ]]; then
    aria2c --continue=true --max-connection-per-server=4 --split=4 \
      --min-split-size=16M --file-allocation=none --summary-interval=30 \
      --console-log-level=warn --dir="$lora_dir" \
      --out='DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf' \
      "$lora_repo/lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf"
  fi

  if [[ ! -f "$mmproj" || "$(stat -L -c %s "$mmproj")" != 972208064 ]]; then
    aria2c --continue=true --max-connection-per-server=4 --split=4 \
      --min-split-size=16M --file-allocation=none --summary-interval=30 \
      --console-log-level=warn --dir="$base" --out="$(basename "$mmproj")" \
      "$repo/$(basename "$mmproj")"
  fi
fi

check_size() {
  local path="$1" expected="$2" actual
  actual=$(stat -L -c %s "$path")
  [[ "$actual" == "$expected" ]] || {
    printf 'SIZE MISMATCH %s expected=%s actual=%s\n' "$path" "$expected" "$actual" >&2
    return 1
  }
  printf 'OK %s %s bytes\n' "$path" "$actual"
}

check_size "$backbone/$prefix-00001-of-00007.gguf" 5779232
check_size "$backbone/$prefix-00002-of-00007.gguf" 455086304
check_size "$engram/$prefix-00003-of-00007.gguf" 84482513692
check_size "$backbone/$prefix-00004-of-00007.gguf" 37857465952
check_size "$backbone/$prefix-00005-of-00007.gguf" 37282531776
check_size "$backbone/$prefix-00006-of-00007.gguf" 36755743168
check_size "$backbone/$prefix-00007-of-00007.gguf" 26039645760
check_size "$lora" 459721984
check_size "$mmproj" 972208064

(
  cd "$backbone"
  sha256sum -c - <<'HASHES'
6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf
88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00002-of-00007.gguf
fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00004-of-00007.gguf
fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00005-of-00007.gguf
94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00006-of-00007.gguf
5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00007-of-00007.gguf
HASHES
)
(
  cd "$engram"
  sha256sum -c - <<'HASH'
c54e1f6e0b73d74535f59659674de9b6b142611fa8e1d28189b5c1d925c96f6b  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00003-of-00007.gguf
HASH
)
(
  cd "$lora_dir"
  sha256sum -c - <<'HASH'
ad8274808cbe2cc43b0ca07db3c0e88c6a7ea2b7c1c6f731763d22e32ca46269  DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf
HASH
)

(
  cd "$base"
  sha256sum -c - <<'HASH'
f64f55130b490ef480df81e86a6cfcdc03e644e0213168428633bc1cca7d1437  mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf
HASH
)

[[ "$engram" == "$backbone" ]] || ln -sfn "$engram/$prefix-00003-of-00007.gguf" \
  "$backbone/$prefix-00003-of-00007.gguf"
printf 'weights complete in %s\n' "$base"
