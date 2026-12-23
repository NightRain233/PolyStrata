// src/poly/qwen3next.hpp - Qwen3-Next 80B-A3B (llama.cpp architecture "qwen3next"): Qwen3.5's and Qwen3.6's layers -
// three gated delta nets in four, the fourth a plain attention with a rotary embedding and an output gate, every
// FFN routed experts with a gated shared one - in a file that writes two of the delta net's weights as one, pairs
// the delta net's value heads to their key heads by groups rather than by tiling, and says nothing about the
// rotary embedding's axes.
//
// The three differences are all in how the file is read or in one index of the step kernel, so the layers, the
// kernels and the caches are Qwen35's.
#pragma once

#include "qwen35.hpp"

namespace strata::poly {

/// The column of a fused beta/alpha projection that holds value head h of one of its halves.  llama.cpp's graph
/// reads the projection back as [k_heads, 2 * per_head] and takes the first per_head of the last axis for beta and
/// the rest for alpha (third_party/strata-llama/src/models/qwen3next.cpp, and poly_qwen3next_ba_test checks it),
/// so a half is the columns g * 2 * per_head + h % per_head of key head g = h / per_head.  It is inline here, and
/// a free function, for that test: a wrong column is a wrong answer rather than an error, and the test needs no
/// engine to check it.
inline int64_t ba_column(int64_t h, int64_t per_head, bool alpha_half) {
    return (h / per_head) * (2 * per_head) + (alpha_half ? per_head : 0) + h % per_head;
}

class Qwen3Next : public Qwen35 {
protected:
    /// Its graph repeats each key head beside its own value heads (gdn_head_map.hpp), where the other
    /// architectures tile: value head h reads key head h / (v_heads / k_heads), not h % k_heads.
    GdnHeadMap gdn_head_map() const override { return GdnHeadMap::interleave; }
    /// The delta net's beta and alpha, from the file's one fused projection (see qwen3next.cpp).
    void load_gdn_ba(int il, Dev& alpha, Dev& beta) override;
    /// Its file has no rope.dimension_sections: the model reads no pictures, so every rotary pair turns by the
    /// position, which is what sections_ = 1 means (the same as a Clover file's, and what qwen4.cpp does when the
    /// key is absent).
    bool rope_sections_required() const override { return false; }

private:
    /// One of the two halves of a fused [n_embd, 2 * v_heads] projection, as the [n_embd, v_heads] matrix the file
    /// would have held.  The columns are copied whole, so the values stay the file's own.
    Dev ba_half(int il, const char* name, int64_t n_out, bool alpha_half);
};

}  // namespace strata::poly
