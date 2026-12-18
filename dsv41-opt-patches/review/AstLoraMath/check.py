#!/usr/bin/env python3
# Minimal self-check for patch 07 (rank-1 expert LoRA delta): the original mul_mat_id formula vs the
# get_rows/mul/sum_rows/mul rewrite, on the real adapter shapes (read from the GGUF header).
#
# Layout note: ggml ne[0] is the fastest axis, so a ggml tensor with ne = {n_used, n_tokens} (ids) and
# {n_ff, n_used, n_tokens} (cur) linearises token-major / slot-minor. The numpy arrays here therefore use
# shape (n_tokens, n_used[, ...]) so that .reshape(-1) is the ggml flat order (t*n_used + u).
import struct
import numpy as np

GGUF = "/fast/models/dsv41/AtomicChat-IQ2_XXS-Q3K/lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf"


def header_shapes(path):
    f = open(path, "rb", buffering=1 << 20)

    def u(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def s():
        return f.read(u("Q")[0]).decode()

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et = u("I")[0]
            return [val(et) for _ in range(u("Q")[0])]
        return u("BbHhIif?xxQqd"[t])[0]

    assert f.read(4) == b"GGUF"
    f.read(4)
    n, k = u("Q")[0], u("Q")[0]
    kv, out = {}, {}
    for _ in range(k):
        key = s()
        kv[key] = val(u("I")[0])
    for _ in range(n):
        name = s()
        ne = [u("Q")[0] for _ in range(u("I")[0])]
        t = u("I")[0]
        u("Q")
        if "blk.0.ffn_down_exps" in name:
            out[name] = (ne, t)
    return kv, out


kv, shp = header_shapes(GGUF)
(A_ne, a_type) = shp["blk.0.ffn_down_exps.weight.lora_a"]
(B_ne, b_type) = shp["blk.0.ffn_down_exps.weight.lora_b"]
alpha, adapter_scale = float(kv["adapter.lora_alpha"]), 2.0     # -lm ...:2.0
n_ff, n_expert, n_embd = A_ne[0], A_ne[2], B_ne[1]
rank = B_ne[0]                                                  # llama-graph.cpp:2019 rank = b->ne[0]
scale = adapter_scale * alpha / rank if alpha else adapter_scale
print(f"A ne={A_ne} type={a_type}  B ne={B_ne} type={b_type}  alpha={alpha} rank={rank} scale={scale}")
assert a_type == 0 and b_type == 0 and rank == 1 and A_ne[1] == 1 and B_ne[0] == 1 and A_ne[2] == B_ne[2]

rng = np.random.default_rng(7)
A = rng.standard_normal((n_expert, n_ff), dtype=np.float32)      # ggml [n_ff,1,E]
B = rng.standard_normal((n_expert, n_embd), dtype=np.float32)    # ggml [1,n_embd,E]


def run(n_tokens, n_used, ids):
    assert ids.shape == (n_tokens, n_used) and ids.dtype == np.int32
    # cur: ggml [n_ff, n_used, n_tokens] -- the output of the up/gate mul_mat_id through the activation
    cur = rng.standard_normal((n_tokens, n_used, n_ff), dtype=np.float32)
    ref = np.empty((n_tokens, n_used, n_embd), np.float32)
    ref64 = np.empty((n_tokens, n_used, n_embd), np.float64)
    for t, u in np.ndindex(n_tokens, n_used):
        e = ids[t, u]
        ref[t, u] = scale * (B[e] * np.dot(A[e], cur[t, u]))                  # mul_mat_id, F32
        ref64[t, u] = scale * (B[e].astype(np.float64) * np.dot(A[e].astype(np.float64),
                                                                 cur[t, u].astype(np.float64)))
    if (ids < 0).any():                                          # mul_mat_id zeroes expert id -1
        sel = ids >= 0
        ref[~sel] = 0.0
        ref[sel] = scale * (B[ids[sel]] * (A[ids[sel]] * cur[sel]).sum(1))
    i = ids.reshape(-1)                                          # ids_flat = reshape_1d(ids)
    a_sel = A[i].reshape(n_tokens, n_used, n_ff)                 # get_rows(reshape_2d(A,n_ff,E), ids_flat)
    w_sel = (a_sel * cur).sum(axis=2, keepdims=True)             # mul + sum_rows over ne[0]=n_ff
    b_sel = B[i].reshape(n_tokens, n_used, n_embd)               # get_rows(reshape_2d(B,n_embd,E), ids_flat)
    got = scale * (b_sel * w_sel)                                # mul, then ggml_scale
    err = np.abs(got - ref)
    rms = np.sqrt((ref64 ** 2).mean())
    print(f"T={n_tokens:5d} U={n_used}  |rewrite-original|max={err.max():.3e} ({err.max()/rms:.2e} of rms)  "
          f"orig-vs-f64={np.abs(ref-ref64).max()/rms:.2e}  rewrite-vs-f64={np.abs(got-ref64).max()/rms:.2e}", end="")
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-3)   # F32 reduction order only
    print("  EQUAL (F32 rounding)")


for T in (1, 513, 2048):     # decode token, a ubatch, a large prompt chunk
    ids = np.empty((T, 6), np.int32)
    for t in range(T):
        ids[t] = np.random.default_rng(t).choice(n_expert, 6, replace=False)  # distinct top-6 per token
    run(T, 6, ids)

# padded / skipped expert id -1: mul_mat_id writes zero rows (ggml-cpu.c:1840-1842; ggml-cuda/mm.cu:795),
# get_rows has no such rule and reads src0 + (-1)*nb01, i.e. out of bounds (ggml-cuda/getrows.cu:93-96).
ids = np.zeros((1, 6), np.int32)
ids[0, 2] = -1
cur = rng.standard_normal((1, 6, n_ff), dtype=np.float32)
i = ids.reshape(-1)
a_sel = A[i].reshape(1, 6, n_ff)
naive = (a_sel * cur).sum(2)[0, 2]
print(f"id -1: mul_mat_id -> delta row 0; get_rows -> A[-1] read (numpy wraps: {naive:.3f} != 0)")

for T in (64, 512):
    rows = 6 * T
    print(f"T={T}: a_sel {rows*n_ff*4/2**20:.1f} MiB + b_sel {rows*n_embd*4/2**20:.1f} MiB/layer, "
          f"write+read x 40 layers = {2*rows*(n_ff+n_embd)*4*40/2**30:.2f} GiB per ubatch")
