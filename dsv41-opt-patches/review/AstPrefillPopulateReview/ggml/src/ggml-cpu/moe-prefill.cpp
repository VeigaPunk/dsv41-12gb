#include "moe-prefill.h"

#include "ggml-impl.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

// MADV_POPULATE_READ was added in Linux 5.14; the value is the same on all architectures
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace {

constexpr int64_t max_experts = 8192;
constexpr int64_t min_tokens  = 33;   // ubatches above the MoE cache batch ceiling (llama-moe-cache.cpp: max_batch)
constexpr int     max_threads = 32;
constexpr size_t  chunk_size  = 2ull*1024*1024; // one readahead window, the drives here have read_ahead_kb = 2048

// a job is started by the first thread of a large mul_mat_id op and lived in until the next one
struct job {
    const uint8_t *   base     = nullptr;
    size_t            stride   = 0; // bytes of one expert
    int64_t           n_expert = 0;
    std::atomic<bool> active{false};
    std::vector<uint8_t> used; // [n_expert], written before active is set
    std::vector<uint8_t> done; // [n_expert], under mutex
    std::mutex              mutex;
    std::condition_variable cv;
};

struct piece {
    job *   j      = nullptr;
    int64_t expert = 0;
};

struct pool {
    std::mutex              mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_idle;
    std::vector<piece>      queue;
    size_t                  head = 0; // pieces before head are taken
    size_t                  busy = 0; // pieces being populated
    bool                    stop = false;
    std::vector<std::thread> threads;

    ~pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
};

job  g_job;
pool g_pool;
std::atomic<bool> g_starting{false};

int env_threads() {
    static const int n = []() {
        const char * env = getenv("LLAMA_MOE_PREFILL_IO_THREADS");
        if (env == nullptr || *env == '\0') {
            return 0;
        }
        const long v = strtol(env, nullptr, 10);
        if (v <= 0) {
            return 0;
        }
        return (int) std::min<long>(v, max_threads);
    }();
    return n;
}

// the page aligned interior of [addr, addr + size)
void populate_range(const uint8_t * addr, size_t size) {
#if defined(__linux__)
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    if (page == 0 || (page & (page - 1)) != 0) {
        return;
    }
    const uintptr_t beg = (uintptr_t) addr & ~(uintptr_t) (page - 1);
    // the end is rounded down: the last page may cross the end of the mapping, which madvise rejects
    const uintptr_t end = ((uintptr_t) addr + size) & ~(uintptr_t) (page - 1);
    if (end <= beg) {
        return;
    }

    // queue the reads of the whole range first, then wait for the pages, so that the reads of a
    // range pipeline like the reads of the direct I/O reader
    for (uintptr_t p = beg; p < end; ) {
        const size_t n = (size_t) std::min<uintptr_t>(chunk_size, end - p);
        (void) madvise((void *) p, n, MADV_WILLNEED);
        p += n;
    }
    for (uintptr_t p = beg; p < end; ) {
        const size_t n = (size_t) std::min<uintptr_t>(chunk_size, end - p);
        (void) madvise((void *) p, n, MADV_POPULATE_READ);
        p += n;
    }
#else
    (void) addr;
    (void) size;
#endif
}

void worker() {
    for (;;) {
        piece item;
        {
            std::unique_lock<std::mutex> lock(g_pool.mutex);
            g_pool.cv_work.wait(lock, [] { return g_pool.stop || g_pool.head < g_pool.queue.size(); });
            if (g_pool.head == g_pool.queue.size()) {
                if (g_pool.stop) {
                    return;
                }
                continue;
            }
            item = g_pool.queue[g_pool.head++];
            if (g_pool.head == g_pool.queue.size()) {
                g_pool.queue.clear();
                g_pool.head = 0;
            }
            g_pool.busy++;
        }

        populate_range(item.j->base + item.expert*item.j->stride, item.j->stride);

        {
            std::lock_guard<std::mutex> lock(item.j->mutex);
            item.j->done[item.expert] = 1;
        }
        item.j->cv.notify_all();

        {
            std::lock_guard<std::mutex> lock(g_pool.mutex);
            g_pool.busy--;
            if (g_pool.busy == 0 && g_pool.head == g_pool.queue.size()) {
                g_pool.cv_idle.notify_all();
            }
        }
    }
}

void pool_start() {
    if (!g_pool.threads.empty()) {
        return;
    }
    const int n = env_threads();
    for (int i = 0; i < n; ++i) {
        g_pool.threads.emplace_back(worker);
    }
    GGML_LOG_INFO("%s: MoE prefill populate with %d I/O threads\n", __func__, n);
}

} // namespace

int ggml_cpu_moe_prefill_wanted(const struct ggml_tensor * src0, int64_t n_tokens) {
#if !defined(__linux__)
    return 0; // madvise(MADV_POPULATE_READ) is Linux only
#endif
    if (env_threads() == 0) {
        return 0;
    }
    if (src0 == nullptr || src0->buffer == nullptr || n_tokens < min_tokens) {
        return 0;
    }
    if (src0->ne[2] <= 1 || src0->ne[2] > max_experts) {
        return 0;
    }
    // only the experts that the loader mapped from the model files: the others are already in RAM
    const char * name = ggml_backend_buffer_name(src0->buffer);
    if (name == nullptr || strcmp(name, "CPU_Mapped") != 0) {
        return 0;
    }
    return 1;
}

void ggml_cpu_moe_prefill_begin(const struct ggml_tensor * src0, const struct ggml_tensor * ids) {
    if (ggml_cpu_moe_prefill_wanted(src0, ids->ne[1]) == 0) {
        return;
    }
    // a previous job that was not ended: do not touch it
    if (g_job.active.load(std::memory_order_acquire)) {
        return;
    }
    if (g_starting.exchange(true)) {
        return;
    }
    // the ranges are populated into the mappings even if the rest of the job fails, so the pool is
    // drained before the job is reused. the guard also keeps a C++ exception from leaving this C call
    struct guard_t {
        ~guard_t() { g_starting.store(false); }
    } guard;

    try {
        pool_start();

        const int64_t n_expert = src0->ne[2];
        const int64_t n_ids    = ids->ne[0];
        const int64_t n_tokens = ids->ne[1];

        if (src0->data == nullptr) {
            return;
        }

        g_job.base     = (const uint8_t *) src0->data;
        g_job.stride   = src0->nb[2];
        g_job.n_expert = n_expert;
        g_job.used.assign(n_expert, 0);
        g_job.done.assign(n_expert, 0);

        std::vector<int64_t> selected;
        selected.reserve(n_expert);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < n_ids; ++k) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + k*ids->nb[0]);
                if (e < 0 || e >= n_expert || g_job.used[e] != 0) {
                    continue;
                }
                g_job.used[e] = 1;
                selected.push_back(e);
            }
        }
        if (selected.empty() || g_job.stride == 0) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(g_pool.mutex);
            for (int64_t e : selected) {
                g_pool.queue.push_back({ &g_job, e });
            }
        }
        // publishes the expert set and the ranges
        g_job.active.store(true, std::memory_order_release);
        g_pool.cv_work.notify_all();
    } catch (...) {
        // no exception may leave this extern "C" function; wait for the ranges that were queued
        std::unique_lock<std::mutex> lock(g_pool.mutex);
        g_pool.cv_idle.wait(lock, [] { return g_pool.busy == 0 && g_pool.head == g_pool.queue.size(); });
    }
}

void ggml_cpu_moe_prefill_wait(int64_t expert) {
    if (!g_job.active.load(std::memory_order_acquire)) {
        return;
    }
    if (expert < 0 || expert >= g_job.n_expert || g_job.used[expert] == 0) {
        return;
    }
    std::unique_lock<std::mutex> lock(g_job.mutex);
    g_job.cv.wait(lock, [expert] {
        return g_job.done[expert] != 0 || !g_job.active.load(std::memory_order_acquire);
    });
}

void ggml_cpu_moe_prefill_end(void) {
    if (!g_job.active.load()) {
        return;
    }
    // every selected expert was waited on by the threads of the op, so this returns at once
    {
        std::unique_lock<std::mutex> lock(g_pool.mutex);
        g_pool.cv_idle.wait(lock, [] { return g_pool.busy == 0 && g_pool.head == g_pool.queue.size(); });
    }
    g_job.active.store(false, std::memory_order_release);
    g_job.cv.notify_all();
}
