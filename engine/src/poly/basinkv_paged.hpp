// src/poly/basinkv_paged.hpp - model-side glue for the opt-in paged shared BasinKV cold pool
// (--basinkv-pool-mib / --basinkv-paged), shared by Qwen35 and Qwen4.
#pragma once

#include "basinkv.hpp"
#include "engine.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {

/// The model's shared cold-block store, or nullptr when the paged pool is off (the default).
inline std::shared_ptr<BasinKvBlockStore> basinkv_make_store(const BasinKvConfig& cfg, int n_seqs, int64_t pool_mib,
                                                             const char* model) {
    if (pool_mib == 0) return nullptr;
    std::shared_ptr<BasinKvBlockStore> store = BasinKvBlockStore::create(cfg, n_seqs, pool_mib);
    const int32_t one_seq_floor = cfg.n_layers * std::min(cfg.max_blocks(), cfg.resident_blocks() + 4);
    std::fprintf(stderr,
                 "strata-poly: %s BasinKV paged cold pool: %d blocks of %zu B (%.1f MiB) shared by %d sequence(s)\n",
                 model, store->capacity_blocks(), cfg.phys_block_bytes(),
                 (double) store->host_bytes() / (1024.0 * 1024.0), n_seqs);
    if ((int64_t) store->capacity_blocks() < (int64_t) n_seqs * one_seq_floor)
        std::fprintf(stderr,
                     "strata-poly: warning: the BasinKV paged pool (%d blocks) is below %d sequences x %d blocks; "
                     "long answers on several sequences at once may end early (raise --basinkv-pool-mib)\n",
                     store->capacity_blocks(), n_seqs, one_seq_floor);
    return store;
}

/// Engine::reserve_cold() for a model whose per-sequence pools share `store`.
template <class PoolOf>
void basinkv_reserve_cold(BasinKvBlockStore* store, PoolOf&& pool_of, const int* seqs, const int* tokens, int n,
                          void* stream) {
    if (!store || n <= 0) return;
    int64_t need = 0;
    for (int i = 0; i < n; ++i)
        if (const BasinKvPool* p = pool_of(seqs[i])) need += p->blocks_needed(tokens[i]);
    if (need <= 0) return;
    try {
        store->reserve((int32_t) std::min<int64_t>(need, INT32_MAX), stream);
    } catch (const BasinKvPoolExhausted& e) {
        throw KvFull(std::string(e.what()) + "; existing rows are preserved");
    }
}

}  // namespace strata::poly
