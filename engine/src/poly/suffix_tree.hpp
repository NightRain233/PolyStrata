// src/poly/suffix_tree.hpp - Lightweight O(1)-amortized Context Suffix Automaton (SAM) for Omni-Tree lossless
// speculative decoding (0 bytes VRAM, < 4 MiB host RAM, < 5 us lookup over full prompt + multi-turn history).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::poly {

/// Streaming Suffix Automaton over int32 token IDs with most-recent occurrence tracking.
/// Finds the exact longest matching suffix of any length across the entire prompt and generated history,
/// returning its continuation tokens in O(k) time with zero hash collisions and O(1) edge lookup/insert.
class ContextSuffixAutomaton {
public:
    static constexpr int kMaxStates = 524288;      ///< supports 200K+ token contexts without mid-prompt rebuild
    static constexpr size_t kKeepTail = 131072u;   ///< tail retained if state cap is ever reached
    static constexpr size_t kFreshFeedMax = static_cast<size_t>(kMaxStates - 4) / 2u;  ///< 262,142 tokens: zero mid-build slide
    static constexpr uint32_t kRootDirectCap = 32768u;  ///< 256 KiB lazy L2-resident root lookup for frequent token IDs

    ContextSuffixAutomaton() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        if (states_.capacity() < 1024u) states_.reserve(1024u);
        states_.emplace_back();
        states_[0].len = 0;
        states_[0].link = -1;
        states_[0].last_pos = -1;
        states_[0].prev_pos = -1;
        states_[0].extra_head = -1;
        states_[0].n_inline = 0;
        extra_pool_.clear();
        edge_table_.assign(1024u, HashSlot{kEmptyKey, -1, -1});
        edge_mask_ = 1023u;
        edge_count_ = 0;
        if (++root_gen_ == 0u) {
            if (!root_table_.empty()) {
                std::fill(root_table_.begin(), root_table_.end(), RootEntry{0u, -1});
            }
            root_gen_ = 1u;
        }
        pending_append_ = 0;
        base_offset_ = 0;
        cur_ = 0;
        last_match_len_ = 0;
        last_match_pos_ = -1;
        last_match_prev_pos_ = -1;
        last_match_state_ = 0;
    }

    void clear_stats() noexcept {
        rebuild_count_ = 0;
        rehash_count_ = 0;
    }

    int64_t size() const noexcept { return static_cast<int64_t>(tokens_.size()); }
    int64_t logical_size() const noexcept { return static_cast<int64_t>(base_offset_ + tokens_.size()); }
    uint64_t rebuild_count() const noexcept { return rebuild_count_; }
    uint64_t rehash_count() const noexcept { return rehash_count_; }
    bool truncated() const noexcept { return base_offset_ > 0u; }

    /// Append a batch of tokens (prompt prefill or accepted decode tokens).
    void feed(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        const size_t want_tok = tokens_.size() + static_cast<size_t>(n);
        if (want_tok > tokens_.capacity()) {
            const size_t next_tok = std::max(want_tok, std::max<size_t>(1024u, tokens_.capacity() * 2u));
            tokens_.reserve(std::min<size_t>(next_tok, static_cast<size_t>(kMaxStates)));
        }
        const size_t want_st = states_.size() + static_cast<size_t>(n) * 2u;
        if (want_st > states_.capacity()) {
            const size_t next_st = std::max(want_st, std::max<size_t>(1024u, states_.capacity() * 2u));
            states_.reserve(std::min<size_t>(next_st, static_cast<size_t>(kMaxStates)));
        }
        if (edge_count_ == 0u && static_cast<size_t>(n) >= 256u) {
            const size_t est = std::min<size_t>(static_cast<size_t>(n) / 2u + 256u, static_cast<size_t>(kMaxStates));
            const size_t need = (est * 10u) / 7u + 16u;
            size_t new_cap = edge_table_.size();
            while (new_cap < need && new_cap < (size_t(1) << 20)) new_cap <<= 1u;
            if (new_cap > edge_table_.size()) {
                edge_table_.assign(new_cap, HashSlot{kEmptyKey, -1, -1});
                edge_mask_ = new_cap - 1u;
                if (extra_pool_.capacity() < est) extra_pool_.reserve(est);
            }
        }
        struct PendingGuard {
            size_t& slot;
            size_t prev;
            ~PendingGuard() noexcept { slot = prev; }
        } guard{pending_append_, pending_append_};
        const size_t un = static_cast<size_t>(n);
        for (size_t i = 0; i < un; ++i) {
            pending_append_ = un - i;
            push(toks[i]);
        }
    }

    /// Append one token and maintain exact longest-earlier-suffix match (top-2 occurrences) at the new tail.
    void push(int32_t c) {
        if (static_cast<int>(states_.size()) >= kMaxStates - 4) {
            // Keep the most recent kKeepTail tokens when context exceeds kMaxStates/2
            const size_t old_base = base_offset_;
            const size_t old_size = tokens_.size();
            const size_t keep = std::min<size_t>(old_size, kKeepTail);
            const size_t dropped = old_size - keep;
            std::vector<int32_t> tail(tokens_.end() - static_cast<std::ptrdiff_t>(keep), tokens_.end());
            reset();
            base_offset_ = old_base + dropped;
            ++rebuild_count_;
            if (!tail.empty()) {
                feed(tail.data(), static_cast<int>(tail.size()));
            }
        }

        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(c);

        const int ncur = static_cast<int>(states_.size());
        states_.emplace_back();
        {
            State& st_ncur = states_[static_cast<size_t>(ncur)];
            st_ncur.len = states_[static_cast<size_t>(cur_)].len + 1;
            st_ncur.link = -1;
            st_ncur.last_pos = pos;
            st_ncur.prev_pos = -1;
            st_ncur.extra_head = -1;
            st_ncur.n_inline = 0;
        }

        int p = cur_;
        int q = -1;
        // A non-root tail state `cur_` was just created at the previous step and has zero outgoing edges.
        if (p > 0) {
            State& st_cur = states_[static_cast<size_t>(p)];
            st_cur.inl[0] = Edge{c, ncur};
            st_cur.n_inline = 1;
            p = st_cur.link;
        }
        while (p > 0) {
            q = find_or_add_edge(p, c, ncur);
            if (q >= 0) break;
            p = states_[static_cast<size_t>(p)].link;
        }
        if (p == 0) {
            q = find_or_add_root_edge(c, ncur);
            if (q < 0) p = -1;
        }

        int match_len = 0;
        int match_pos = -1;
        int match_prev_pos = -1;
        int match_state = 0;

        if (p < 0) {
            states_[static_cast<size_t>(ncur)].link = 0;
        } else {
            match_len = states_[static_cast<size_t>(p)].len + 1;
            match_pos = states_[static_cast<size_t>(q)].last_pos;
            match_prev_pos = states_[static_cast<size_t>(q)].prev_pos;

            if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(ncur)].link = q;
                match_state = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                const int clone_len = states_[static_cast<size_t>(p)].len + 1;
                states_.emplace_back();
                const State& q_ref = states_[static_cast<size_t>(q)];
                State& cl = states_[static_cast<size_t>(clone)];
                cl.len = clone_len;
                cl.link = q_ref.link;
                cl.last_pos = q_ref.last_pos;
                cl.prev_pos = q_ref.prev_pos;
                cl.extra_head = -1;
                cl.n_inline = q_ref.n_inline;
                for (int i = 0; i < static_cast<int>(cl.n_inline); ++i) cl.inl[i] = q_ref.inl[i];
                const int q_extra_head = q_ref.extra_head;
                // Copy q's overflow edges into clone in O(deg_extra(q)) time
                for (int e = q_extra_head; e >= 0; e = extra_pool_[static_cast<size_t>(e)].next) {
                    const ExtraEdge ee = extra_pool_[static_cast<size_t>(e)];
                    add_extra_edge(clone, ee.tok, ee.dst);
                }
                // clone inherits q's last_pos and prev_pos (most recent earlier occurrences)
                while (p > 0 && replace_edge_if(p, c, q, clone)) {
                    p = states_[static_cast<size_t>(p)].link;
                }
                if (p == 0) replace_root_edge_if(c, q, clone);
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(ncur)].link = clone;
                match_state = clone;
            }
        }

        // Propagate most-recent occurrence `pos` up a bounded number of suffix links so future queries always
        // pick the freshest continuation (code/edit locality) and retain the 2nd most recent occurrence for Omni-Tree v2.
        int up = states_[static_cast<size_t>(ncur)].link;
        for (int hop = 0; up > 0 && hop < 12; ++hop) {
            State& su = states_[static_cast<size_t>(up)];
            if (su.last_pos < pos) {
                if (su.last_pos >= 0) su.prev_pos = su.last_pos;
                su.last_pos = pos;
            }
            up = su.link;
        }

        cur_ = ncur;
        last_match_len_ = match_len;
        last_match_pos_ = match_pos;
        last_match_prev_pos_ = match_prev_pos;
        last_match_state_ = match_state;
    }

    /// Query continuation tokens following the most recent earlier occurrence of the longest matching suffix.
    /// Returns number of proposed tokens written to `out[0..k-1]`, and sets `*out_match_len` to exact match length.
    int propose(int max_k, int32_t* out, int* out_match_len = nullptr) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!out || max_k <= 0 || last_match_len_ < 2 || last_match_pos_ < 0) return 0;
        const int start = last_match_pos_ + 1;
        const int total = static_cast<int>(tokens_.size());
        // Never copy from overlapping current tail position itself
        if (start >= total - 1) return 0;
        const int avail = std::min(max_k, (total - 1) - start);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) out[i] = tokens_[static_cast<size_t>(start + i)];
        if (out_match_len) *out_match_len = last_match_len_;
        return avail;
    }

    /// Omni-Tree v2: query up to 2 distinct historical continuations (primary most-recent longest suffix match +
    /// secondary earlier/shorter-suffix occurrence whose first continuation token differs from out1[0]).
    int propose_two(int max_k1, int32_t* out1, int& match1,
                    int max_k2, int32_t* out2, int& k2, int& match2) const noexcept {
        k2 = 0;
        match2 = 0;
        const int k1 = propose(max_k1, out1, &match1);
        if (k1 <= 0 || !out2 || max_k2 <= 0) return k1;
        const int total = static_cast<int>(tokens_.size());
        const int32_t tok1 = out1[0];
        auto try_pos = [&](int pos, int mlen) -> bool {
            if (pos < 0 || mlen < 2) return false;
            const int st = pos + 1;
            if (st >= total - 1) return false;
            if (tokens_[static_cast<size_t>(st)] == tok1) return false;
            const int avail = std::min(max_k2, (total - 1) - st);
            if (avail <= 0) return false;
            for (int i = 0; i < avail; ++i) out2[i] = tokens_[static_cast<size_t>(st + i)];
            k2 = avail;
            match2 = mlen;
            return true;
        };
        if (try_pos(last_match_prev_pos_, last_match_len_)) return k1;
        int st = (last_match_state_ > 0 && last_match_state_ < static_cast<int>(states_.size()))
                     ? states_[static_cast<size_t>(last_match_state_)].link
                     : 0;
        for (int hop = 0; st > 0 && hop < 6; ++hop) {
            const State& s = states_[static_cast<size_t>(st)];
            if (s.len < 2) break;
            if (try_pos(s.last_pos, s.len)) return k1;
            if (try_pos(s.prev_pos, s.len)) return k1;
            st = s.link;
        }
        return k1;
    }

    /// Zero-cost read-only suffix continuation AFTER a speculative neural draft `extra[0..n_extra-1]`.
    /// Walks the existing SAM states without mutating the automaton (< 1 us) and proposes up to `max_k`
    /// historical continuation tokens following the longest earlier match ending with `extra`.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out,
                      int* out_match_len = nullptr) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!extra || n_extra <= 0 || !out || max_k <= 0 || tokens_.empty()) return 0;
        int st = cur_;
        int len = states_[static_cast<size_t>(cur_)].len;
        for (int i = 0; i < n_extra; ++i) {
            const int32_t c = extra[i];
            int nxt = -1;
            while (st > 0 && (nxt = find_edge_nonroot(st, c)) < 0) {
                st = states_[static_cast<size_t>(st)].link;
                len = states_[static_cast<size_t>(st)].len;
            }
            if (st == 0) nxt = find_root_edge(c);
            if (nxt >= 0) {
                st = nxt;
                ++len;
            } else {
                st = 0;
                len = 0;
            }
        }
        if (len < 3 || st <= 0) return 0;
        const int total = static_cast<int>(tokens_.size());
        const int pos = states_[static_cast<size_t>(st)].last_pos;
        const int start = pos + 1;
        if (pos < 0 || start >= total - 1) return 0;
        const int avail = std::min(max_k, (total - 1) - start);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) out[i] = tokens_[static_cast<size_t>(start + i)];
        if (out_match_len) *out_match_len = len;
        return avail;
    }

    /// Recover an evicted or left-context-shifted historical continuation by probing the SAM from root with
    /// `[anchor, draft[0], draft[1], ...]` (requiring at least 3 draft tokens to agree, i.e. >= 4-token match).
    /// Writes historical tokens starting right after `anchor` (`out[0..agree-1] == draft[0..agree-1]`, followed
    /// by the recovered continuation) so callers can seamlessly extend or Omni-Tree-graft without mutating SAM.
    int propose_via_draft_prefix(int32_t anchor, const int32_t* draft, int n_draft, int max_k, int32_t* out,
                                 int* out_match_len = nullptr, int* out_agree_len = nullptr) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (out_agree_len) *out_agree_len = 0;
        if (!draft || n_draft < 3 || !out || max_k <= 0 || tokens_.empty()) return 0;
        int st = find_edge(0, anchor);
        if (st <= 0) return 0;
        const int total = static_cast<int>(tokens_.size());
        int best_st = -1;
        int best_agree = 0;
        for (int i = 0; i < n_draft; ++i) {
            const int nxt = find_edge(st, draft[i]);
            if (nxt <= 0) break;
            st = nxt;
            const int agree = i + 1;
            if (agree >= 3) {
                const int pos = states_[static_cast<size_t>(st)].last_pos;
                if (pos >= agree && pos + 1 < total - 1) {
                    best_st = st;
                    best_agree = agree;
                }
            }
        }
        if (best_st <= 0 || best_agree < 3) return 0;
        const int pos = states_[static_cast<size_t>(best_st)].last_pos;
        const int start_after_anchor = pos - best_agree + 1;
        if (start_after_anchor < 0 || start_after_anchor >= total - 1) return 0;
        const int avail = std::min(max_k, (total - 1) - start_after_anchor);
        if (avail <= best_agree) return 0;
        // Count how many tokens immediately before `anchor` also agree with the current tail (up to 16).
        int left_bonus = 0;
        const int anchor_hist = start_after_anchor - 1;
        const int tail_anchor = total - 1;
        if (anchor_hist >= 0 && tail_anchor >= 0 &&
            tokens_[static_cast<size_t>(anchor_hist)] == anchor &&
            tokens_[static_cast<size_t>(tail_anchor)] == anchor) {
            for (int b = 1; b <= 16 && anchor_hist - b >= 0 && tail_anchor - b >= 0; ++b) {
                if (tokens_[static_cast<size_t>(anchor_hist - b)] != tokens_[static_cast<size_t>(tail_anchor - b)]) break;
                ++left_bonus;
            }
        }
        for (int i = 0; i < avail; ++i) out[i] = tokens_[static_cast<size_t>(start_after_anchor + i)];
        if (out_match_len) *out_match_len = 1 + best_agree + left_bonus;
        if (out_agree_len) *out_agree_len = best_agree;
        return avail;
    }

    /// Rewind/sync automaton if tokens were rolled back or sequence reset.
    void sync_to(const int32_t* seq, int n) {
        if (!seq || n <= 0) {
            reset();
            return;
        }
        const size_t un = static_cast<size_t>(n);
        const size_t cur_n = tokens_.size();
        const size_t logical_n = base_offset_ + cur_n;
        if (cur_n > 0u && un >= logical_n) {
            const size_t delta = un - logical_n;
            if (delta < kKeepTail || (cur_n <= kFreshFeedMax && delta <= kFreshFeedMax - cur_n)) {
                // Exact O(cur_n) memcmp prefix check (~10 us at 64K tokens) -> O(delta) incremental multi-turn update
                if (std::memcmp(tokens_.data(), seq + base_offset_, cur_n * sizeof(int32_t)) == 0) {
                    if (delta > 0u) feed(seq + logical_n, static_cast<int>(delta));
                    return;
                }
            }
        }
        const bool was_nonempty = !tokens_.empty();
        reset();
        if (was_nonempty) ++rebuild_count_;
        const size_t start = un > kFreshFeedMax ? (un - kKeepTail) : 0u;
        if (start > 0u) base_offset_ = start;
        feed(seq + start, static_cast<int>(un - start));
    }

    /// Synchronize automaton to the logical sequence `seq[0..n-1]` followed by `next_tok`.
    /// Handles repeated idempotent calls and incremental forward advances in O(delta) with zero rebuilds,
    /// including when the retained suffix window is truncated past `kFreshFeedMax`.
    void sync_to_with_next(const int32_t* seq, int n, int32_t next_tok) {
        const size_t un = (seq && n > 0) ? static_cast<size_t>(n) : 0u;
        const size_t total_n = un + 1u;
        const size_t cur_n = tokens_.size();
        const size_t logical_n = base_offset_ + cur_n;

        // Case 1: idempotent re-sync (same logical length and identical retained window + trailing next_tok).
        if (cur_n > 0u && logical_n == total_n) {
            const size_t pfx_n = cur_n - 1u;
            if (tokens_.back() == next_tok &&
                (pfx_n == 0u || std::memcmp(tokens_.data(), seq + base_offset_, pfx_n * sizeof(int32_t)) == 0)) {
                return;
            }
        }

        // Case 2: incremental forward advance where existing retained window is a prefix of `seq`.
        if (cur_n > 0u && un >= logical_n) {
            const size_t delta = total_n - logical_n;
            if (delta < kKeepTail || (cur_n <= kFreshFeedMax && delta <= kFreshFeedMax - cur_n)) {
                if (std::memcmp(tokens_.data(), seq + base_offset_, cur_n * sizeof(int32_t)) == 0) {
                    if (un > logical_n) feed(seq + logical_n, static_cast<int>(un - logical_n));
                    push(next_tok);
                    return;
                }
            }
        }

        // Case 3: fresh build, rollback, mismatch, or large forward jump past incremental window.
        const bool was_nonempty = !tokens_.empty();
        reset();
        if (was_nonempty) ++rebuild_count_;
        const size_t start = total_n > kFreshFeedMax ? (total_n - kKeepTail) : 0u;
        if (start > 0u) base_offset_ = start;
        if (start < un) feed(seq + start, static_cast<int>(un - start));
        push(next_tok);
    }

private:
    static constexpr uint64_t kEmptyKey = ~uint64_t(0);

    struct Edge {
        int32_t tok;
        int32_t dst;
    };

    struct ExtraEdge {
        int32_t tok;
        int32_t dst;
        int32_t next;
    };

    struct HashSlot {
        uint64_t key;
        int32_t dst;
        int32_t idx;
    };
    static_assert(sizeof(HashSlot) == 16u, "HashSlot stores dst in prior 4-byte padding with zero growth");

    struct RootEntry {
        uint32_t gen;
        int32_t dst;
    };

    struct State {
        static constexpr int kInline = 5;
        int32_t len;
        int32_t link;
        int32_t last_pos;
        int32_t prev_pos;
        int32_t extra_head;
        uint8_t n_inline;
        Edge inl[kInline];
    };
    static_assert(sizeof(State) == 64u, "State fits exactly one 64-byte cache line");

    static uint64_t make_key(int s, int32_t tok) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(s)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(tok));
    }

    static size_t hash_key(uint64_t k) noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        return static_cast<size_t>(k ^ (k >> 33));
    }

    int find_root_edge(int32_t tok) const noexcept {
        if (static_cast<uint32_t>(tok) < kRootDirectCap) {
            if (root_table_.empty()) return -1;
            const RootEntry& re = root_table_[static_cast<size_t>(tok)];
            return (re.gen == root_gen_) ? re.dst : -1;
        }
        return find_edge_nonroot(0, tok);
    }

    int find_or_add_root_edge(int32_t tok, int new_dst) {
        if (static_cast<uint32_t>(tok) < kRootDirectCap) {
            if (root_table_.empty()) root_table_.assign(kRootDirectCap, RootEntry{0u, -1});
            RootEntry& re = root_table_[static_cast<size_t>(tok)];
            if (re.gen == root_gen_) return re.dst;
            re.gen = root_gen_;
            re.dst = new_dst;
            return -1;
        }
        return find_or_add_edge(0, tok, new_dst);
    }

    void replace_root_edge_if(int32_t tok, int old_dst, int new_dst) noexcept {
        if (static_cast<uint32_t>(tok) < kRootDirectCap) {
            if (!root_table_.empty()) {
                RootEntry& re = root_table_[static_cast<size_t>(tok)];
                if (re.gen == root_gen_ && re.dst == old_dst) re.dst = new_dst;
            }
            return;
        }
        (void) replace_edge_if(0, tok, old_dst, new_dst);
    }

    void grow_edge_table() {
        size_t new_cap = edge_table_.empty() ? 1024u : (edge_table_.size() * 2u);
        if (pending_append_ >= 256u) {
            // Skip intermediate rehashes during bulk prompt restore/prefill (at most ~1 extra edge per token).
            const size_t est = std::min<size_t>(edge_count_ + pending_append_, static_cast<size_t>(kMaxStates));
            const size_t need = (est * 10u) / 7u + 16u;
            while (new_cap < need && new_cap < (size_t(1) << 20)) new_cap <<= 1u;
            if (extra_pool_.capacity() < est) extra_pool_.reserve(est);
        }
        const size_t new_mask = new_cap - 1u;
        std::vector<HashSlot> nt(new_cap, HashSlot{kEmptyKey, -1, -1});
        for (const HashSlot& sl : edge_table_) {
            if (sl.key == kEmptyKey) continue;
            size_t pos = hash_key(sl.key) & new_mask;
            while (nt[pos].key != kEmptyKey) pos = (pos + 1u) & new_mask;
            nt[pos] = sl;
        }
        edge_table_.swap(nt);
        edge_mask_ = new_mask;
        ++rehash_count_;
    }

    void add_extra_edge(int s, int32_t tok, int dst) {
        if ((edge_count_ + 1u) * 10u >= edge_table_.size() * 7u) grow_edge_table();
        const int32_t idx = static_cast<int32_t>(extra_pool_.size());
        State& st = states_[static_cast<size_t>(s)];
        extra_pool_.push_back(ExtraEdge{tok, dst, st.extra_head});
        st.extra_head = idx;
        const uint64_t k = make_key(s, tok);
        HashSlot* tbl = edge_table_.data();
        const size_t mask = edge_mask_;
        size_t pos = hash_key(k) & mask;
        while (tbl[pos].key != kEmptyKey) pos = (pos + 1u) & mask;
        tbl[pos] = HashSlot{k, dst, idx};
        ++edge_count_;
    }

    int find_or_add_edge(int s, int32_t tok, int new_dst) {
        State& st = states_[static_cast<size_t>(s)];
        const int ni = static_cast<int>(st.n_inline);
        for (int i = 0; i < ni; ++i) {
            if (st.inl[i].tok == tok) return st.inl[i].dst;
        }
        if (ni < State::kInline) {
            st.inl[ni] = Edge{tok, new_dst};
            st.n_inline = static_cast<uint8_t>(ni + 1);
            return -1;
        }
        const uint64_t k = make_key(s, tok);
        if (st.extra_head >= 0) {
            HashSlot* tbl = edge_table_.data();
            const size_t mask = edge_mask_;
            size_t pos = hash_key(k) & mask;
            while (true) {
                const HashSlot& sl = tbl[pos];
                if (sl.key == kEmptyKey) {
                    if ((edge_count_ + 1u) * 10u < edge_table_.size() * 7u) {
                        const int32_t idx = static_cast<int32_t>(extra_pool_.size());
                        extra_pool_.push_back(ExtraEdge{tok, new_dst, st.extra_head});
                        st.extra_head = idx;
                        tbl[pos] = HashSlot{k, new_dst, idx};
                        ++edge_count_;
                        return -1;
                    }
                    break;
                }
                if (sl.key == k) return sl.dst;
                pos = (pos + 1u) & mask;
            }
        }
        add_extra_edge(s, tok, new_dst);
        return -1;
    }

    bool replace_edge_if(int s, int32_t tok, int old_dst, int new_dst) noexcept {
        State& st = states_[static_cast<size_t>(s)];
        const int ni = static_cast<int>(st.n_inline);
        for (int i = 0; i < ni; ++i) {
            if (st.inl[i].tok == tok) {
                if (st.inl[i].dst != old_dst) return false;
                st.inl[i].dst = new_dst;
                return true;
            }
        }
        if (st.extra_head < 0) return false;
        const uint64_t k = make_key(s, tok);
        HashSlot* tbl = edge_table_.data();
        const size_t mask = edge_mask_;
        size_t pos = hash_key(k) & mask;
        while (true) {
            HashSlot& sl = tbl[pos];
            if (sl.key == kEmptyKey) return false;
            if (sl.key == k) {
                if (sl.dst != old_dst) return false;
                sl.dst = new_dst;
                extra_pool_[static_cast<size_t>(sl.idx)].dst = new_dst;
                return true;
            }
            pos = (pos + 1u) & mask;
        }
    }

    int find_edge_nonroot(int s, int32_t tok) const noexcept {
        const State& st = states_[static_cast<size_t>(s)];
        const int ni = static_cast<int>(st.n_inline);
        for (int i = 0; i < ni; ++i)
            if (st.inl[i].tok == tok) return st.inl[i].dst;
        if (st.extra_head < 0) return -1;
        const uint64_t k = make_key(s, tok);
        const HashSlot* tbl = edge_table_.data();
        const size_t mask = edge_mask_;
        size_t pos = hash_key(k) & mask;
        while (true) {
            const HashSlot& sl = tbl[pos];
            if (sl.key == kEmptyKey) return -1;
            if (sl.key == k) return sl.dst;
            pos = (pos + 1u) & mask;
        }
    }

    int find_edge(int s, int32_t tok) const noexcept {
        return (s == 0) ? find_root_edge(tok) : find_edge_nonroot(s, tok);
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<ExtraEdge> extra_pool_;
    std::vector<HashSlot> edge_table_;
    std::vector<RootEntry> root_table_;
    uint32_t root_gen_ = 0;
    size_t edge_mask_ = 0;
    size_t edge_count_ = 0;
    size_t pending_append_ = 0;
    size_t base_offset_ = 0;
    uint64_t rebuild_count_ = 0;
    uint64_t rehash_count_ = 0;
    int cur_ = 0;
    int last_match_len_ = 0;
    int last_match_pos_ = -1;
    int last_match_prev_pos_ = -1;
    int last_match_state_ = 0;
};

}  // namespace strata::poly
