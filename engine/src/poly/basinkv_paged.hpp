// src/poly/basinkv_paged.hpp - model-side glue for the opt-in paged shared BasinKV cold pool
// (--basinkv-pool-mib / --basinkv-paged), shared by Qwen35 and Qwen4.
#pragma once

#include "basinkv.hpp"
#include "engine.hpp"

#include <algorithm>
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

/// store->reserve() for work on the sequences `mine`. Blocks lost by other sequences, found before anything changed,
/// are not this work's failure: they are put aside for the server (BasinKvBlockStore::take_lost()) and the reserve
/// is tried again once.
inline void basinkv_reserve_for(BasinKvBlockStore* store, const std::vector<int32_t>& mine, int32_t blocks,
                                void* stream) {
    for (int attempt = 0;; ++attempt) {
        try {
            store->reserve(blocks, stream);
            return;
        } catch (const BasinKvBlockLost& e) {
            bool ours = false;
            for (int32_t q : e.seqs) ours = ours || std::find(mine.begin(), mine.end(), q) != mine.end();
            if (ours || !e.before_change || attempt > 0) throw;
            store->defer_lost(e.seqs);
        }
    }
}

/// Engine::reserve_cold() for a model whose per-sequence pools share `store`. pos_of(s) is the sequence's
/// position: the promise covers every layer's writes up to pos + tokens, a lagging layer (MTP) included.
template <class PoolOf, class PosOf>
void basinkv_reserve_cold(BasinKvBlockStore* store, PoolOf&& pool_of, PosOf&& pos_of, const int* seqs,
                          const int* tokens, int n, void* stream) {
    if (!store || n <= 0) return;
    int64_t need = 0;
    for (int i = 0; i < n; ++i)
        if (const BasinKvPool* p = pool_of(seqs[i])) {
            const int64_t end = std::min<int64_t>((int64_t) pos_of(seqs[i]) + std::max(0, tokens[i]), INT32_MAX);
            need += p->blocks_needed_to((int32_t) end);
        }
    std::vector<int32_t> mine(seqs, seqs + n);
    try {
        // Called even when nothing is needed: it starts a new operation and reports a dropped block.
        basinkv_reserve_for(store, mine, (int32_t) std::min<int64_t>(need, INT32_MAX), stream);
    } catch (const BasinKvPoolExhausted& e) {
        throw KvFull(std::string(e.what()) + "; existing rows are preserved");
    }
}

/// Promise the blocks for saving rows [0, end) of `pool`'s sequence; false when the pool cannot give them.
inline bool basinkv_prepare_save(BasinKvBlockStore* store, const BasinKvPool* pool, int64_t end, void* stream) {
    if (!store || !pool || end <= 0) return true;
    try {
        basinkv_reserve_for(store, {pool->seq_tag()}, pool->blocks_needed_to((int32_t) std::min<int64_t>(end, INT32_MAX)),
                            stream);
        return true;
    } catch (const BasinKvPoolExhausted&) {
        return false;
    }
}

}  // namespace strata::poly
