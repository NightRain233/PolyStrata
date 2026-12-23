// src/poly/qwen3next.cpp - Qwen3-Next 80B-A3B: Qwen35's layers, read from a file that writes the delta net's beta
// and alpha as one projection and names no rotary sections (qwen3next.hpp).
//
// The reference for the split is llama.cpp's qwen3next graph (third_party/strata-llama/src/models/qwen3next.cpp):
// it multiplies the hidden state by the layer's ssm_beta_alpha and reads the result back as
// [n_tokens, k_heads, 2 * v_heads / k_heads], the first v_heads / k_heads of the last axis the betas of that key
// head's value heads and the rest their alphas.  So for key head g, with the file's columns numbered from its
// first value head: beta takes 2g and 2g + 1, alpha 2g + 2 and 2g + 3.  Nothing says so in the file, and a wrong
// column is a wrong answer rather than an error, so poly_qwen3next_ba_test checks these indices against the graph.
#include "qwen3next.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "dense_tc.hpp"
#endif
#include "gguf_types.hpp"
#include "runtime.hpp"

namespace strata::poly {

void Qwen3Next::load_gdn_ba(int il, Dev& alpha, Dev& beta) {
    alpha = ba_half(il, "ssm_ba.weight", v_heads_, true);
    beta = ba_half(il, "ssm_ba.weight", v_heads_, false);
}

// One half of the fused projection, in the dense arena as upload() puts a matrix there and counted on the load's
// first pass.  A column of the file's matrix is whole blocks of its type - n_embd is a multiple of a block - so
// the half is a copy of whole columns: the card reads the file's own codes, with no pass through floats that
// would leave Qwen35's path for a wider one.
Dev Qwen3Next::ba_half(int il, const char* name, int64_t n_out, bool alpha_half) {
    const TensorInfo* t = tensor(il, name);
    if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, name));
    const int64_t n_in = n_embd_, cols = 2 * n_out;
    if (t->shape.size() != 2 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != cols)
        throw std::runtime_error(blk(il, name) + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) +
                                 ", " + std::to_string(cols) + "]");
    const int bv = type_block_values(t->type), bb = (int) type_block_bytes(t->type);
    if (!bv || !bb || n_in % bv)
        throw std::runtime_error(blk(il, name) + " is " + t->type_name() + ", whose columns this split cannot copy");
    if (v_heads_ % k_heads_)
        throw std::runtime_error("unsupported model: the value heads do not divide into the key heads");
    const int64_t per_head = n_out / k_heads_;   // the value heads one key head covers: Qwen3-Next's, 2
    const size_t col = (size_t) (n_in / bv) * (size_t) bb, bytes = col * (size_t) n_out;
    Dev d{Engine::dense_ ? Engine::dense_ + dense_at_ : nullptr, t->type, (int) n_in, (int) n_out};
    d.scale = global_scale(*t);
    dense_at_ += pad(bytes) + kTail;
    if (!Engine::dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + blk(il, name));
    const uint8_t* src = home(*t).data(*t);
    std::vector<uint8_t> q(bytes);
    for (int64_t h = 0; h < n_out; ++h) {
        const int64_t from = ba_column(h, per_head, alpha_half);
        std::memcpy(q.data() + (size_t) h * col, src + (size_t) from * col, col);
    }
    h2d(d.p, q.data(), bytes);
    if (d.type != kTypeF32 && d.type != kTypeBF16) mats_.push_back(d);   // lin()'s, as upload()'s (alloc() frees them)
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (dense_tc_) dense_tc_->note((int) d.type, (int) d.n_in, (int) d.n_out);
#endif
    return d;
}

}  // namespace strata::poly
