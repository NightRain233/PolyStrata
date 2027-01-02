// src/poly/spec/lend_lite.hpp - LEND-lite: Zero-Training Borrowed-KV Ultra-Long-Context
// Lossless Speculative Drafter (inspired by LEND, arXiv:2612.45079 "Learn Near, Borrow Far").
//
// Core idea:
//   Local sliding-window drafters (DFlash2 / DMTP / MTP) lose KV visibility beyond their local
//   window (typically 1K-4K tokens), causing acceptance rate collapse when generating citations,
//   code edits, entities, or passages drawn from far context (8K-128K). Meanwhile full-history
//   suffix automata require long exact matches (>=6-8 tokens) to avoid false positives across
//   128K tokens.
//
//   LEND-lite borrows the target model's live sparse-attention selected far-block IDs (e.g.
//   Qwen4 QSA `qsa_sel_ids_`, zero extra attention compute, zero extra KV memory, zero training)
//   and restricts compact 2/3-gram far-context lookup exclusively to those attended far blocks.
//   Shrinking the search space by 32x-128x makes short 3-token (and unique 2-token) anchors
//   high-precision. Every proposed continuation is verified by the target model's exact window /
//   burst_window verifier, guaranteeing 100% lossless output (T=0 bit-exact / Leviathan exact).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

/// Tri-state env gate (STRATA_POLY_LEND_LITE; default ON, 0 = off).
bool lend_lite_enabled() noexcept;

/// Test-only runtime override (-1 = env default, 0 = off, 1 = on).
void lend_lite_set_override(int v) noexcept;

/// Compact bounded-memory far-context reader that proposes lossless continuations solely from
/// target-attended far blocks (zero allocations on probe, lazy activation at pos >= min_context).
class LendFarReader {
public:
    static constexpr int kTriBuckets = 16384;   // 2^14
    static constexpr int kBiBuckets = 8192;     // 2^13
    static constexpr int kSlotsPerBucket = 8;
    static constexpr int kLocalGuard = 256;     // keep most-recent tokens out of far index buckets

    LendFarReader() = default;

    void reset();

    /// Incrementally synchronize internal token history and far n-gram index to `tokens[0..n)`.
    /// Lazily allocates index storage only once `n >= lazy_threshold` so short prompts pay 0 B.
    void sync_to(const int32_t* tokens, int n, int block_size = 64, int lazy_threshold = 2048);

    /// Append a single generated token (O(1)).
    /// When `block_size <= 0`, preserves the current `last_block_size_` (default 64).
    void push(int32_t tok, int block_size = 0);

    int size() const noexcept { return static_cast<int>(tokens_.size()); }
    bool indexed() const noexcept { return !tri_pos_.empty(); }
    int last_block_size() const noexcept { return last_block_size_; }
    int adaptive_min_match() const noexcept { return adaptive_min_match_; }

    /// Propose up to `max_draft` continuation tokens from target-attended far blocks.
    ///   far_blocks[0..n_far_blocks-1]: block IDs selected by target sparse attention (e.g. QSA).
    ///   block_size: tokens per sparse-attention block (e.g. 64).
    ///   local_window: tokens already visible to the local drafter (far region is [0, pos - local_window)).
    ///   out_match: exact matched suffix length (>= 2) when return value > 0, else 0.
    /// Returns number of proposed tokens written into `out_draft[0..ret)`.
    int propose_borrowed(const int32_t* far_blocks, int n_far_blocks,
                         int block_size, int local_window,
                         int max_draft, int32_t* out_draft, int& out_match,
                         int min_context = 2048) const;

    /// Update online acceptance guard after target verifies a LEND-lite proposal.
    void observe_outcome(int offered, int accepted) noexcept;

    /// High-level decode helper: syncs history, probes into scratch (never clobbering `out_buf` on reject),
    /// enforces adaptive thresholds, and writes into `out_buf` only on acceptance. Returns accepted draft count.
    int try_propose_decode(const int32_t* history, int hist_n,
                           const int32_t* far_blocks, int n_far_blocks, int block_size,
                           bool has_neural_drafter, int max_draft,
                           int32_t* out_buf, int& out_match);

    /// Append-only decode fast path: caller guarantees `history[0..size())` is immutable once indexed
    /// (e.g., per-request decode loop paired with `push()`). Lazily runs `sync_to()` once (or on
    /// shrink / `block_size` change) and skips the per-token O(N) prefix `memcmp`.
    int try_propose_decode_append_only(const int32_t* history, int hist_n,
                                       const int32_t* far_blocks, int n_far_blocks, int block_size,
                                       bool has_neural_drafter, int max_draft,
                                       int32_t* out_buf, int& out_match);

    uint64_t proposals() const noexcept { return stat_proposals_; }
    uint64_t total_offered() const noexcept { return stat_offered_; }
    uint64_t total_accepted() const noexcept { return stat_accepted_; }

private:
    void ensure_tables();
    void index_position(int p, int block_size);
    void index_range(int from, int to, int block_size);
    int finish_decode_proposal(const int32_t* far_blocks, int n_far_blocks, int block_size,
                               bool has_neural_drafter, int max_draft,
                               int32_t* out_buf, int& out_match) const;
    static uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept;
    static uint32_t hash2(int32_t a, int32_t b) noexcept;

    std::vector<int32_t> tokens_;
    std::vector<int32_t> tri_pos_;   // kTriBuckets * kSlotsPerBucket (-1 = empty)
    std::vector<int32_t> bi_pos_;    // kBiBuckets * kSlotsPerBucket  (-1 = empty)
    int indexed_up_to_ = 0;          // next position to index once beyond kLocalGuard
    int last_block_size_ = 64;

    // Online acceptance hysteresis: tightens on misses (0% prose slowdown), relaxes on far hits.
    int adaptive_min_match_ = 3;
    int consec_misses_ = 0;
    float ema_acc_ = 0.5f;
    uint64_t stat_proposals_ = 0;
    uint64_t stat_offered_ = 0;
    uint64_t stat_accepted_ = 0;
};

}  // namespace strata::poly
