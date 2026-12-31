// src/poly/spec/lend_lite.cpp - LEND-lite borrowed-KV far-context speculative drafter.
#include "spec/lend_lite.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <string>

namespace strata::poly {
namespace {

std::atomic<int> g_override{-1};

inline uint32_t mix32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Insert position `p` into a fixed-size slot array while preferring distinct sparse-attention blocks
// so repeated hits in one block never evict occurrences from other far blocks.
inline void insert_slot_distinct_block(int32_t* slots, int n_slots, int p, int block_size) noexcept {
    const int blk = (block_size > 0) ? (p / block_size) : 0;
    int empty_idx = -1;
    int same_blk_idx = -1;
    int oldest_idx = 0;
    int32_t oldest_pos = slots[0];
    for (int i = 0; i < n_slots; ++i) {
        const int32_t cur = slots[i];
        if (cur < 0) {
            empty_idx = i;
            break;
        }
        if (block_size > 0 && (cur / block_size) == blk) {
            same_blk_idx = i;
        }
        if (cur < oldest_pos) {
            oldest_pos = cur;
            oldest_idx = i;
        }
    }
    if (empty_idx >= 0) {
        slots[empty_idx] = p;
    } else if (same_blk_idx >= 0) {
        slots[same_blk_idx] = p;
    } else {
        slots[oldest_idx] = p;
    }
}

}  // namespace

bool lend_lite_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return env::env_tri("STRATA_LOOKUP_MAX_T") != 0;
}

void lend_lite_set_override(int v) noexcept {
    g_override.store(v, std::memory_order_relaxed);
}

uint32_t LendFarReader::hash3(int32_t a, int32_t b, int32_t c) noexcept {
    const uint32_t h = mix32(static_cast<uint32_t>(a) * 0x9e3779b1u ^
                             mix32(static_cast<uint32_t>(b) + 0x85ebca77u) ^
                             (static_cast<uint32_t>(c) * 0xc2b2ae3du));
    return h & static_cast<uint32_t>(kTriBuckets - 1);
}

uint32_t LendFarReader::hash2(int32_t a, int32_t b) noexcept {
    const uint32_t h = mix32(static_cast<uint32_t>(a) * 0x9e3779b1u ^
                             (static_cast<uint32_t>(b) * 0x85ebca77u));
    return h & static_cast<uint32_t>(kBiBuckets - 1);
}

void LendFarReader::reset() {
    tokens_.clear();
    if (!tri_pos_.empty()) std::fill(tri_pos_.begin(), tri_pos_.end(), -1);
    if (!bi_pos_.empty()) std::fill(bi_pos_.begin(), bi_pos_.end(), -1);
    indexed_up_to_ = 0;
    adaptive_min_match_ = 3;
    consec_misses_ = 0;
    ema_acc_ = 0.5f;
}

void LendFarReader::ensure_tables() {
    if (tri_pos_.empty()) {
        tri_pos_.assign(static_cast<size_t>(kTriBuckets) * static_cast<size_t>(kSlotsPerBucket), -1);
        bi_pos_.assign(static_cast<size_t>(kBiBuckets) * static_cast<size_t>(kSlotsPerBucket), -1);
    }
}

void LendFarReader::index_position(int p, int block_size) {
    if (p < 1 || p >= static_cast<int>(tokens_.size())) return;
    const int32_t t0 = tokens_[static_cast<size_t>(p)];
    const int32_t t1 = tokens_[static_cast<size_t>(p - 1)];
    const uint32_t b2 = hash2(t1, t0);
    insert_slot_distinct_block(bi_pos_.data() + static_cast<size_t>(b2) * kSlotsPerBucket,
                               kSlotsPerBucket, p, block_size);
    if (p >= 2) {
        const int32_t t2 = tokens_[static_cast<size_t>(p - 2)];
        const uint32_t b3 = hash3(t2, t1, t0);
        insert_slot_distinct_block(tri_pos_.data() + static_cast<size_t>(b3) * kSlotsPerBucket,
                                   kSlotsPerBucket, p, block_size);
    }
}

void LendFarReader::sync_to(const int32_t* tokens, int n, int block_size, int lazy_threshold) {
    if (!tokens || n <= 0) {
        reset();
        return;
    }
    if (block_size <= 0) block_size = 64;
    if (n < lazy_threshold) {
        // Stay completely dormant below threshold (zero index memory and zero hashing work).
        if (!tokens_.empty() || indexed_up_to_ > 0) reset();
        return;
    }

    const int prev_n = static_cast<int>(tokens_.size());
    const bool prefix_ok =
        (block_size == last_block_size_) &&
        (prev_n > 0) && (n >= prev_n) &&
        (std::memcmp(tokens_.data(), tokens, static_cast<size_t>(prev_n) * sizeof(int32_t)) == 0);

    if (!prefix_ok) {
        tokens_.assign(tokens, tokens + n);
        ensure_tables();
        std::fill(tri_pos_.begin(), tri_pos_.end(), -1);
        std::fill(bi_pos_.begin(), bi_pos_.end(), -1);
        indexed_up_to_ = 1;
        last_block_size_ = block_size;
    } else if (n > prev_n) {
        tokens_.insert(tokens_.end(), tokens + prev_n, tokens + n);
        ensure_tables();
    } else {
        ensure_tables();
    }

    const int target_idx = std::max(1, n - kLocalGuard);
    while (indexed_up_to_ < target_idx) {
        index_position(indexed_up_to_, last_block_size_);
        ++indexed_up_to_;
    }
}

void LendFarReader::push(int32_t tok, int block_size) {
    if (tokens_.empty()) return;   // stays dormant until sync_to activates at >= lazy_threshold
    if (block_size > 0) last_block_size_ = block_size;
    tokens_.push_back(tok);
    const int target_idx = std::max(1, static_cast<int>(tokens_.size()) - kLocalGuard);
    while (indexed_up_to_ < target_idx) {
        index_position(indexed_up_to_, last_block_size_);
        ++indexed_up_to_;
    }
}

int LendFarReader::propose_borrowed(const int32_t* far_blocks, int n_far_blocks,
                                    int block_size, int local_window,
                                    int max_draft, int32_t* out_draft, int& out_match,
                                    int min_context) const {
    out_match = 0;
    if (!lend_lite_enabled() || !far_blocks || n_far_blocks <= 0 || !out_draft || max_draft <= 0) {
        return 0;
    }
    const int n = static_cast<int>(tokens_.size());
    if (n < std::max(min_context, 4) || block_size <= 0 || tri_pos_.empty()) return 0;

    const int far_limit = n - std::max(local_window, kLocalGuard);
    if (far_limit <= 4) return 0;
    const int max_far_blk = (far_limit - 1) / block_size;

    // Build fast O(1) stack bitset + consensus rank weights for attended far blocks (up to 4096 blocks = 256K ctx).
    constexpr int kFastMaxBlocks = 4096;
    uint64_t mask[kFastMaxBlocks / 64];
    uint8_t weight[kFastMaxBlocks];
    std::memset(mask, 0, sizeof(mask));
    std::memset(weight, 0, sizeof(weight));

    int n_far_valid = 0;
    int32_t overflow_blks[64];
    int n_overflow = 0;

    const auto mark_block = [&](int32_t blk, uint8_t bonus) {
        if (blk < 0 || blk > max_far_blk) return;
        if (blk < kFastMaxBlocks) {
            mask[blk >> 6] |= (uint64_t(1) << (blk & 63));
            const uint32_t sum = uint32_t(weight[blk]) + uint32_t(bonus);
            weight[blk] = static_cast<uint8_t>(std::min<uint32_t>(sum, 255u));
            ++n_far_valid;
        } else if (n_overflow < 64) {
            overflow_blks[n_overflow++] = blk;
            ++n_far_valid;
        }
    };

    for (int i = 0; i < n_far_blocks; ++i) {
        const int32_t blk = far_blocks[i];
        if (blk < 0 || blk > max_far_blk) continue;
        // Direct QSA-selected blocks receive uniform consensus weight 2 (q4_qsa_topk emits ascending positions,
        // not score-sorted ranks); immediate successor block gets spillover weight 1 for cross-boundary matches.
        mark_block(blk, 2u);
        if (blk + 1 <= max_far_blk) mark_block(blk + 1, 1u);
    }
    if (n_far_valid == 0) return 0;

    const auto block_weight_of = [&](int p) -> int {
        const int blk = p / block_size;
        if (blk < 0 || blk > max_far_blk) return 0;
        if (blk < kFastMaxBlocks) {
            return ((mask[blk >> 6] >> (blk & 63)) & 1ull) ? int(weight[blk]) : 0;
        }
        for (int i = 0; i < n_overflow; ++i) {
            if (overflow_blks[i] == blk) return 2;
        }
        return 0;
    };

    const int32_t s0 = tokens_[static_cast<size_t>(n - 1)];
    const int32_t s1 = tokens_[static_cast<size_t>(n - 2)];
    const int32_t s2 = tokens_[static_cast<size_t>(n - 3)];

    int best_pos = -1;
    int best_match = 0;
    int best_weight = 0;

    // Stage 1: Probe 3-gram anchor inside target-attended far blocks.
    {
        const uint32_t b3 = hash3(s2, s1, s0);
        const int32_t* slots = tri_pos_.data() + static_cast<size_t>(b3) * kSlotsPerBucket;
        for (int i = 0; i < kSlotsPerBucket; ++i) {
            const int p = slots[i];
            if (p < 2 || p >= far_limit) continue;
            const int bw = block_weight_of(p);
            if (bw <= 0) continue;
            if (tokens_[static_cast<size_t>(p)] != s0 ||
                tokens_[static_cast<size_t>(p - 1)] != s1 ||
                tokens_[static_cast<size_t>(p - 2)] != s2) {
                continue;
            }
            int m = 3;
            const int max_back = std::min({32, p + 1, n - 1});
            while (m < max_back &&
                   tokens_[static_cast<size_t>(p - m)] == tokens_[static_cast<size_t>(n - 1 - m)]) {
                ++m;
            }
            if (m > best_match ||
                (m == best_match && (bw > best_weight || (bw == best_weight && p > best_pos)))) {
                best_match = m;
                best_weight = bw;
                best_pos = p;
            }
        }
    }

    // Stage 2: High-precision 2-gram fallback ONLY when uniquely disambiguated inside attended far blocks
    // and online acceptance EMA confirms far-context copying is active.
    if (best_pos < 0 && adaptive_min_match_ <= 3 && ema_acc_ >= 0.65f) {
        const uint32_t b2 = hash2(s1, s0);
        const int32_t* slots = bi_pos_.data() + static_cast<size_t>(b2) * kSlotsPerBucket;
        int cand_pos = -1;
        int32_t cand_next = -1;
        int distinct_next = 0;
        int cand_w = 0;
        for (int i = 0; i < kSlotsPerBucket; ++i) {
            const int p = slots[i];
            if (p < 1 || p >= far_limit) continue;
            const int bw = block_weight_of(p);
            if (bw < 2) continue;   // require direct QSA-selected block (not +1 boundary spillover)
            if (tokens_[static_cast<size_t>(p)] != s0 ||
                tokens_[static_cast<size_t>(p - 1)] != s1) {
                continue;
            }
            const int32_t nxt = tokens_[static_cast<size_t>(p + 1)];
            if (distinct_next == 0) {
                cand_next = nxt;
                distinct_next = 1;
                cand_pos = p;
                cand_w = bw;
            } else if (nxt == cand_next) {
                if (bw > cand_w || (bw == cand_w && p > cand_pos)) {
                    cand_pos = p;
                    cand_w = bw;
                }
            } else {
                distinct_next = 2;
                break;
            }
        }
        if (distinct_next == 1 && cand_pos >= 1) {
            best_pos = cand_pos;
            best_match = 2;
            best_weight = cand_w;
        }
    }

    const int req_match = (best_match == 2 && ema_acc_ >= 0.65f) ? 2 : adaptive_min_match_;
    if (best_pos < 0 || best_match < req_match) return 0;

    const int avail = std::min(max_draft, (n - 1) - best_pos);
    if (avail <= 0) return 0;

    std::memcpy(out_draft, tokens_.data() + static_cast<size_t>(best_pos + 1),
                static_cast<size_t>(avail) * sizeof(int32_t));
    out_match = best_match;
    return avail;
}

void LendFarReader::observe_outcome(int offered, int accepted) noexcept {
    if (offered <= 0) return;
    ++stat_proposals_;
    stat_offered_ += static_cast<uint64_t>(offered);
    stat_accepted_ += static_cast<uint64_t>(std::max(0, accepted));
    const float rate = static_cast<float>(std::clamp(accepted, 0, offered)) / static_cast<float>(offered);
    ema_acc_ = 0.75f * ema_acc_ + 0.25f * rate;
    if (accepted >= 2) {
        consec_misses_ = 0;
        adaptive_min_match_ = 3;
    } else if (accepted == 0) {
        ++consec_misses_;
        if (consec_misses_ >= 4) {
            adaptive_min_match_ = 5;
        } else if (consec_misses_ >= 2) {
            adaptive_min_match_ = 4;
        }
    }
}

int LendFarReader::try_propose_decode(const int32_t* history, int hist_n,
                                      const int32_t* far_blocks, int n_far_blocks, int block_size,
                                      bool has_neural_drafter, int max_draft,
                                      int32_t* out_buf, int& out_match) {
    out_match = 0;
    if (!lend_lite_enabled() || !history || hist_n < 2048 || !far_blocks || n_far_blocks <= 0 ||
        block_size <= 0 || !out_buf || max_draft <= 0) {
        return 0;
    }
    sync_to(history, hist_n, block_size, 2048);
    int32_t scratch[64];
    const int capped = std::min(max_draft, 64);
    int m = 0;
    const int k = propose_borrowed(far_blocks, n_far_blocks, block_size, 2048, capped, scratch, m, 2048);
    const int min_m = std::max(adaptive_min_match_, has_neural_drafter ? 5 : 4);
    const int min_k = has_neural_drafter ? 8 : 4;
    if (k < min_k || m < min_m) return 0;
    std::memcpy(out_buf, scratch, static_cast<size_t>(k) * sizeof(int32_t));
    out_match = m;
    return k;
}

}  // namespace strata::poly
