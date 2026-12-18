#pragma once

// populate the expert weights selected by a large ubatch before the CPU threads read them
//
// for ubatches larger than the MoE cache batch ceiling, the routed experts are computed on the CPU
// from the memory mapping of the model files. the compute threads then take one major fault per
// 4 KiB page of every selected expert, and the faults from several threads serialize on the page
// cache lock of the file (see the comment on moe_cache_reader in llama-moe-cache.cpp). this moves
// the population of exactly the selected expert ranges to a small pool of I/O threads, so that the
// compute threads read resident pages only.
//
// enabled by LLAMA_MOE_PREFILL_IO_THREADS (default 0 = disabled, the current behaviour):

#include "ggml.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// true if the op reads large host experts from a mapping and the I/O pool is enabled
int ggml_cpu_moe_prefill_wanted(const struct ggml_tensor * src0, int64_t n_tokens);

// start populating the ranges of the experts that ids selects, called by the first thread of the op
void ggml_cpu_moe_prefill_begin(const struct ggml_tensor * src0, const struct ggml_tensor * ids);

// wait until expert e of the ranges of the last begin can be read without a major fault
void ggml_cpu_moe_prefill_wait(int64_t expert);

// all threads are done with the ranges of the last begin, the job can be reused
void ggml_cpu_moe_prefill_end(void);

#ifdef __cplusplus
}
#endif
