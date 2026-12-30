// metal/src/poly/muse_tree16_a10.hpp - Pure Metal 3 52-layer Muse-Glimmer KV compaction
// for B<=16 lossless speculative tree verification (SWA Q8_0/FP16 ring + Global Q8_0/NVFP4/FP16).
// Allocates 0 bytes and compiles 0 pipelines until muse_kv_compact_all_layers() is called.
#pragma once

#include "poly_tree.hpp"

#include <cstdint>

namespace strata::poly {

struct alignas(16) MuseKvCompactLayer {
    void* k_buf = nullptr;
    void* k_scale = nullptr;
    void* v_buf = nullptr;
    void* v_scale = nullptr;
    int64_t pfx_len = 0;
    int32_t ring = 0;    ///< >0 for SWA ring buffer, 0 for linear Global KV
    int32_t kv_mode = 1; ///< 0=FP16, 1=Q8_0, 2=NVFP4
};
static_assert(sizeof(MuseKvCompactLayer) == 48, "MuseKvCompactLayer size mismatch");

/// Compact accepted DFS tree rows `path.idx[0..n_keep-1]` into contiguous logical positions
/// `[pos0, pos0 + n_keep)` across all `n_layers` in a single pure Metal 3 compute dispatch
/// (1 threadgroup of 256 threads per layer; race-free for both linear Global and ring-wrapped SWA KV).
void muse_kv_compact_all_layers(const MuseKvCompactLayer* layers, int n_layers,
                                int n_kv, int head_dim, int64_t pos0, int n_keep,
                                const PolyCommitPath& path, void* stream);

}  // namespace strata::poly
