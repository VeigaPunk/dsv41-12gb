# dsv41-12gb

Eight patches for llama.cpp b13299 and one launcher that run DeepSeek-V4.1-Flash-1214
(AtomicChat GSQ-RCO GGUF, IQ2_XXS backbone + Engram Q3_K, 223 GB on disk, with its runtime LoRA)
on a 12 GB GPU, plus the script that measures the difference.

```sh
git clone https://github.com/VeigaPunk/dsv41-12gb.git && cd dsv41-12gb
cp config.example.env config.env      # optional: model directory, CPU pinning, CUDA path
./download-weights.sh                 # 223 GB at pinned revisions, sizes and sha256 checked
./reproduce.sh all                    # build both engines, measure, check, print the table
```

Needs Linux, an NVIDIA GPU with 12 GB, the CUDA toolkit, `git`, `cmake`, `ninja`, `aria2c`,
`curl` and Python 3 (standard library only). `./run.sh` starts the server on its own
(`PROFILE=chat|long|vision`, OpenAI-compatible API on `127.0.0.1:8080`).

## Measured

One run, 2026-12-15, written by `./reproduce.sh all` into
[`evidence/2026-12-15/`](evidence/2026-12-15/) from a fresh clone of llama.cpp.

- Hardware: Ryzen 9 9950X, 30 GiB RAM, RTX 5070 12 GB (driver in `environment.json`), one NVMe.
- Before: b13299 built from source without patches, the settings the model was first launched
  with on this host (16 threads, 1024 MiB GPU expert cache, `-ub 512`, no context checkpoints).
- After: the same source with `patches/` applied and the `run.sh` defaults (8 threads pinned to
  CPUs 0-7, 4096 MiB GPU expert cache, 12 GiB pinned-RAM expert tier, `-ub 256`).

| measurement | before | after |
| --- | --- | --- |
| launch to ready | 25.2 s | 3.6 s |
| first token, 39-token prompt, first request | 11.0 s | 6.5 s |
| 170 tokens finished | 65.6 s | 23.7 s |
| decode rate, prose | 3.1 tok/s | 9.8 tok/s |
| decode rate, counting | 3.0 tok/s | 16.5 tok/s |
| first question on a 1.8K-token document, to first token | 52.7 s | 78.0 s |
| second question on the same document, to first token | 7.6 s | 2.1 s |

| check on the patched build | result |
| --- | --- |
| counts 1..100 in order | pass |
| second question reuses the document (1811 of 1826 prompt tokens) | pass |
| writes a function that returns the right answer when run on sample input | pass |
| emits the tool call `search_files({"pattern":"TODO","path":"/srv/app/src"})` | pass |
| reads an image: "The left half of the image is red, and the right half is blue." | pass |
| patched build with every patch variable unset vs unpatched build: text, tokens and top-5 logprobs | bit-identical |

The official b13299 release binary with the first-launch settings, measured separately the same
day on the same prompt: first token 25.2 s, 170 tokens in 63.4 s, 4.4 tok/s
([`official-binary-timeline.json`](evidence/2026-12-15/official-binary-timeline.json)).

## Limits

- One run per number on one machine. Earlier repeats of the same benchmark differed by about 5%.
- The chat profile is slower than the unpatched first-launch settings on a long cold prompt
  (78.0 s against 52.7 s above). `PROFILE=long` exists for that case; this run does not measure it.
- Answer quality at this quantisation is not measured. The checks above are single prompts.
- Two patches change numerics when switched on: the adaptive micro-batch and the adapter on the
  GPU (largest top-5 logprob difference 0.2 and 0.12 in the earlier per-patch runs). The other six
  are bit-identical on or off in those runs. Only "all variables unset" is re-checked by
  `reproduce.sh`.
- The 12 GiB RAM tier is pinned memory. On a 30 GiB host it leaves little for anything else.
- CPU pinning (`CPU_RANGE=0-7`) is specific to a two-CCD Ryzen. It is unset by default.
- Linux and CUDA only. Nothing here is tested on another GPU, driver or model.

## Patches

Each patch does nothing unless its variable is set. `run.sh` sets the ones marked "on".

| patch | variable | what it does | run.sh |
| --- | --- | --- | --- |
| 01-reader-env | `LLAMA_MOE_CACHE_READER_THREADS`, `_SLOTS`, `_SLOT_MIB` | sizes the expert reader pool | off |
| 02-prefill-populate | `LLAMA_MOE_PREFILL_IO_THREADS` | reads the experts a prompt batch selects before the CPU pass | on (8) |
| 03-cache-batch-ceiling | `LLAMA_MOE_CACHE_MAX_BATCH` | largest batch that goes through the GPU expert cache | off |
| 04-mmap-no-populate | `LLAMA_MMAP_NO_POPULATE` | skips the prefault of the whole mapping at start | on |
| 05-cache-policy-env | `LLAMA_MOE_CACHE_CRF_HALF_LIFE`, `_POLICY_CLASSES`, `_SCALE_COUNT` | eviction policy parameters | off |
| 06-ram-tier | `LLAMA_MOE_CACHE_RAM_MIB` | pinned host-RAM tier between the GPU cache and the disk | on (12288) |
| 07-adaptive-ubatch | `LLAMA_MOE_SMALL_PROMPT_TOKENS`, `LLAMA_MOE_SMALL_UBATCH` | short prompts go through the GPU cache in small steps | on (64, 8) |
| 08-lora-expert-device | `LLAMA_LORA_EXPERTS_DEVICE` | keeps the adapter's expert tensors on the GPU instead of uploading them per token | on (gpu) |

## Files

- `build.sh NAME [PATCH...]` clones llama.cpp at b13299 (commit `db5c8a04`) and builds it with the
  release workflow's CUDA options.
- `run.sh` launches the server. `config.env` and the environment override every value.
- `reproduce.sh build|environment|measure|equivalence|report|all` produces `evidence/<date>/`.
- `bench/demo.py` holds the probes and their pass/fail checks. `bench/det_check.py` is the
  greedy-decoding comparison.
- `download-weights.sh` fetches the weights. `VERIFY_ONLY=1` checks files already present.

The patches modify llama.cpp and carry its MIT license. See [LICENSE](LICENSE).
