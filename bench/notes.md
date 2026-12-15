# DeepSeek-V4.1-Flash-1214 (AtomicChat GSQ-RCO, IQ2_XXS + Engram Q3_K, uncensored LoRA @ 2.0) on this workstation

Everything below was measured on this host (Ryzen 9 9950X, 30.25 GiB RAM, RTX 5070 12 GB,
expert weights on `/fast`). Single runs unless stated; expect about ±5% between runs.

## Run it

```bash
./run.sh                 # chat profile (default)
PROFILE=long   ./run.sh  # multi-thousand-token prompts
PROFILE=vision ./run.sh  # image input
```

OpenAI-compatible endpoint on `http://127.0.0.1:8080/v1`, model `atomicchat-dsv41-iq2xxs-q3k`,
one slot, 8192-token context, ready about 3 s after launch. Loopback only, no API key.
Thinking is on by default; send `"chat_template_kwargs": {"enable_thinking": false}` to skip it.
Send `"cache_prompt": true` and keep the history byte-stable to reuse the prefix between turns.

## Before and after

| | first working launch | tuned (`chat`) |
|---|---|---|
| decode, counting task | 4.3 tok/s | 16.3 tok/s |
| decode, free prose | 5.6 tok/s (first measured at 3 GiB cache) | 9.6-9.8 tok/s |
| time to first token, 40-token prompt | 21-25 s | 4.7 s |
| time to first token, 150-token prompt | 17.9 s | 9-13 s |
| 1.5K-token prompt, cold | 55 s | 41 s (`chat`), 18.7 s (`long`) |
| 5.6K-token prompt, cold | not measured | 80 s (`chat`), 48 s (`long`) |
| same prompt repeated | 49 s (no reuse) | 0.1-0.5 s (1508 of 1512 tokens reused) |
| server start to ready | 29 s | 3 s |

## Profiles (measured)

| profile | GPU expert cache | `-ub` | decode count / prose | 1.5K prefill | VRAM free | RAM available |
|---|---|---|---|---|---|---|
| `chat` | 4096 MiB | 256 | 16.4 / 9.8 tok/s | 41 s | 644 MiB | 12.4 GiB |
| `long` | 2816 MiB | 2048 | 14.6 / 9.3 tok/s | 18.7 s | 712 MiB | about 12 GiB |
| `vision` | 2560 MiB | 256 | 7.0 tok/s on the test reply | n.a. | 1068 MiB | about 12 GiB |

- Concurrency: 2 slots x 8192 tokens gave 5.39 tok/s per stream (10.8 aggregate) against 9.6-9.8
  for one stream. Slots buy isolation, about 10% aggregate, and halve per-stream speed.
- Context: 32768 tokens in one slot works (KV 120 MiB, 546 MiB VRAM free, 9.7 tok/s prose).
  KV is not the constraint; prompt processing time is.
- `LLAMA_MOE_CACHE_RAM_MIB=16384` gave 17.9 / 10.8 tok/s but memory pressure reached 29% (PSI
  full, 10 s average) during a long prompt and available RAM fell to 8.6 GiB. Default stays 12288.

## What moved the numbers

| change | where | effect measured |
|---|---|---|
| `--ctx-checkpoints 8 --checkpoint-min-step 256` (was 0) | flag | prefix reuse works: repeat prompt 49 s -> 0.5 s |
| 8 threads pinned to CPUs 0-7 (was 16) | flag | 1.5K prefill 55 s -> 37-41 s; unpinned runs sometimes took 73 s |
| GPU expert cache 1024 -> 4608 MiB | flag | decode 4.3 -> 7.8 tok/s (counting), 6.2 prose |
| `-ub 2048` for long prompts | flag | 1.5K prefill 37 s -> 19.6 s |
| populate selected experts before CPU prompt batches | patch 01 (prefill) | 1.5K prefill 20.3 -> 15.4 s; 40-token TTFT 13.1 -> 6.1 s |
| skip the 139 GB prefault at start | patch 03 | ready in 2.8 s instead of 29 s |
| prompts of at most 64 tokens in 8-token steps through the GPU cache | patch 06 | 40-token TTFT 5.8 -> 4.4 s |
| pinned host-RAM expert tier, 12 GiB | patch 05 | decode 8.0 -> 12.2 tok/s (counting), 6.5 -> 8.1 prose; disk reads -47% |
| adapter expert tensors on the GPU | patch 07 | decode 9.0 -> 16.7 tok/s (counting), 8.3 -> 9.7 prose; costs 435 MiB VRAM |

Tried and rejected on measurement: 12 or 16 threads (slower), `LLAMA_MOE_CACHE_DIRECT_IO=0`
(decode halved to 3.0 tok/s), op offload (CUDA out of memory at load), GPU cache 4864 MiB (428 MiB
free, slower), splitting expert shards over both NVMe drives (no change; copies removed),
verbosity 4 is fine for diagnosis and does not slow prefill once threads are pinned.

Decode cost model that fits the measurements: `ms/token = 54.7 + MiB read from disk / 10.55`
before patches 05 and 07; the drive's ceiling for this read pattern is 10.3 GiB/s (fio).

## Engine

- Official llama.cpp tag b13299 (commit db5c8a04f) built from source with the release CUDA
  options, plus seven patches, all off unless their environment variable is set:
  `patch-wave/reader/patches/01-reader-env.patch`, `patch-wave/prefill/patches/01-prefill-populate.v2.patch`,
  `02-cache-batch-ceiling.patch`, `03-mmap-no-populate.patch`, `patch-wave/policy/patches/04-cache-policy-env.patch`,
  `patch-wave/ramtier/patches/05-ram-tier.v2.patch`, `patch-wave/ubatch/patches/06-adaptive-ubatch.patch`,
  `patch-wave/lora/patches/07-lora-expert-device.patch`. Binaries: `build/out/p5/bin`.
  Rebuild: `build/build.sh p5 <patches in that order>` (about 130 s with 32 jobs).
- Greedy-decoding check (3 prompts, top-5 logprobs, `det_check.py`):
  unpatched source build vs patched build with every variable unset: bit-identical;
  RAM tier, prefill populate and no-populate each on their own: bit-identical;
  adaptive micro-batch and adapter-on-GPU: numerically different (largest logprob difference 0.2
  and 0.12 on low-confidence tokens, one of three texts diverges), the same size as