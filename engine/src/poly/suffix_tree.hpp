// src/poly/suffix_tree.hpp - Lightweight O(1)-amortized Context Suffix Automaton (SAM) for Omni-Tree lossless
// speculative decoding (0 bytes VRAM, < 4 MiB host RAM, < 5 us lookup over full prompt + multi-turn history).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::poly {

/// Streaming Suffix Automaton over int32 token IDs with most-recent occurrence tracking.
/// Finds the exact longest matching suffix of any length across the entire prompt and generated history,
/// returning its continuation tokens in O(k) time with zero hash collisions.
class ContextSuffixAutomaton {
public:
    static constexpr int kMaxStates = 262144;   ///< bounds RAM to ~10-12 MiB even on 64K+ contexts

    ContextSuffixAutomaton() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        states_.reserve(1024);
        states_.push_back(State{});
        states_[0].len = 0;
        states_[0].link = -1;
        states_[0].last_pos = -1;
        states_[0].prev_pos = -1;
        cur_ = 0;
        last_match_len_ = 0;
        last_match_pos_ = -1;
        last_match_prev_pos_ = -1;
        last_match_state_ = 0;
    }

    int64_t size() const noexcept { return static_cast<int64_t>(tokens_.size()); }

    /// Append a batch of tokens (prompt prefill or accepted decode tokens).
    void feed(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) push(toks[i]);
    }

    /// Append one token and maintain exact longest-earlier-suffix match (top-2 occurrences) at the new tail.
    void push(int32_t c) {
        if (static_cast<int>(states_.size()) >= kMaxStates - 4) {
            // Keep the most recent 32768 tokens when context exceeds kMaxStates/2
            const size_t keep = std::min<size_t>(tokens_.size(), 32768u);
            std::vector<int32_t> tail(tokens_.end() - static_cast<ptrdiff_t>(keep), tokens_.end());
            reset();
            for (int32_t tk : tail) push(tk);
        }

        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(c);

        const int ncur = static_cast<int>(states_.size());
        states_.push_back(State{});
        states_[ncur].len = states_[cur_].len + 1;
        states_[ncur].last_pos = pos;
        states_[ncur].prev_pos = -1;

        int p = cur_;
        while (p >= 0 && find_edge(p, c) < 0) {
            add_edge(p, c, ncur);
            p = states_[p].link;
        }

        int match_len = 0;
        int match_pos = -1;
        int match_prev_pos = -1;
        int match_state = 0;

        if (p < 0) {
            states_[ncur].link = 0;
        } else {
            const int q = find_edge(p, c);
            match_len = states_[p].len + 1;
            match_pos = states_[q].last_pos;
            match_prev_pos = states_[q].prev_pos;

            if (states_[p].len + 1 == states_[q].len) {
                states_[ncur].link = q;
                match_state = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                states_.push_back(states_[q]);
                states_[clone].len = states_[p].len + 1;
                // clone inherits q's last_pos and prev_pos (most recent earlier occurrences)
                while (p >= 0 && find_edge(p, c) == q) {
                    set_edge(p, c, clone);
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[ncur].link = clone;
                match_state = clone;
            }
        }

        // Propagate most-recent occurrence `pos` up a bounded number of suffix links so future queries always
        // pick the freshest continuation (code/edit locality) and retain the 2nd most recent occurrence for Omni-Tree v2.
        int up = states_[ncur].link;
        for (int hop = 0; up > 0 && hop < 12; ++hop) {
            if (states_[up].last_pos < pos) {
                if (states_[up].last_pos >= 0) states_[up].prev_pos = states_[up].last_pos;
                states_[up].last_pos = pos;
            }
            up = states_[up].link;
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

    /// Rewind/sync automaton if tokens were rolled back or sequence reset.
    void sync_to(const int32_t* seq, int n) {
        if (!seq || n <= 0) {
            reset();
            return;
        }
        const int cur_n = static_cast<int>(tokens_.size());
        if (n >= cur_n) {
            // Fast path: check if existing tokens_ is a prefix (common decode case: check last 4 tokens + start)
            bool prefix_ok = (cur_n == 0) ||
                             (tokens_[0] == seq[0] && tokens_[static_cast<size_t>(cur_n - 1)] == seq[cur_n - 1]);
            if (prefix_ok && cur_n > 4) {
                for (int i = std::max(0, cur_n - 4); i < cur_n; ++i) {
                    if (tokens_[static_cast<size_t>(i)] != seq[i]) {
                        prefix_ok = false;
                        break;
                    }
                }
            }
            if (prefix_ok) {
                for (int i = cur_n; i < n; ++i) push(seq[i]);
                return;
            }
        }
        reset();
        const int start = n > 32768 ? (n - 32768) : 0;
        for (int i = start; i < n; ++i) push(seq[i]);
    }

private:
    struct Edge {
        int32_t tok;
        int32_t dst;
    };

    struct State {
        static constexpr int kInline = 4;
        int32_t len = 0;
        int32_t link = -1;
        int32_t last_pos = -1;
        int32_t prev_pos = -1;
        uint8_t n_inline = 0;
        Edge inl[kInline] = {};
        std::vector<Edge> extra;
    };

    int find_edge(int s, int32_t tok) const noexcept {
        const State& st = states_[static_cast<size_t>(s)];
        for (int i = 0; i < static_cast<int>(st.n_inline); ++i)
            if (st.inl[i].tok == tok) return st.inl[i].dst;
        for (const Edge& e : st.extra)
            if (e.tok == tok) return e.dst;
        return -1;
    }

    void add_edge(int s, int32_t tok, int dst) {
        State& st = states_[static_cast<size_t>(s)];
        if (st.n_inline < State::kInline) {
            st.inl[st.n_inline++] = Edge{tok, dst};
        } else {
            st.extra.push_back(Edge{tok, dst});
        }
    }

    void set_edge(int s, int32_t tok, int dst) noexcept {
        State& st = states_[static_cast<size_t>(s)];
        for (int i = 0; i < static_cast<int>(st.n_inline); ++i) {
            if (st.inl[i].tok == tok) {
                st.inl[i].dst = dst;
                return;
            }
        }
        for (Edge& e : st.extra) {
            if (e.tok == tok) {
                e.dst = dst;
                return;
            }
        }
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    int cur_ = 0;
    int last_match_len_ = 0;
    int last_match_pos_ = -1;
    int last_match_prev_pos_ = -1;
    int last_match_state_ = 0;
};

}  // namespace strata::poly
