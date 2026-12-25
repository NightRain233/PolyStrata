// metal/poly_tests/df2_a10_q4_parity.cpp - Unit, repack, parity, and synthetic E2E tests for:
//   1. STRATA_METAL_DF2_Q4_MPP (Apple10 Metal 4 pipelined planar Q4_0 body GEMM, default OFF)
//   2. STRATA_METAL_DF2_HEAD_Q4_N16 (Apple10 Metal 4 contiguous TileQ4_0_N16 private draft LM head, default OFF)
//   3. Zero-compile / zero-VRAM default-OFF and non-Apple10 policy gates.
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "../src/poly/df2_a10_q4.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

struct ResetQ4Overrides {
    ~ResetQ4Overrides() {
        p::metal_df2_q4_mpp_set_override(-1);
        p::metal_df2_head_q4_n16_set_override(-1);
    }
};

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16u);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct ErrStat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    int non_finite = 0;
    bool ok = true;
};

ErrStat check_err(const std::vector<float>& got, const std::vector<float>& ref, float rel_tol) {
    ErrStat st;
    if (got.size() != ref.size()) {
        st.ok = false;
        st.non_finite = 1;
        return st;
    }
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.non_finite;
            st.max_abs = std::numeric_limits<float>::infinity();
            st.rel_err = std::numeric_limits<float>::infinity();
            st.ok = false;
            continue;
        }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
    }
    if (st.non_finite == 0) {
        st.rel_err = st.max_abs / (1e-5f + max_ref);
        st.ok = std::isfinite(st.max_abs) && st.rel_err < rel_tol;
    }
    return st;
}

// Planar Q4_0 matrix matching df2_bf16_to_q4_row / df2_gemm_q4 layout:
//   w_q: uchar[n_out, n_in / 2] (low nibble = elems [0..15], high nibble = elems [16..31], bias +8)
//   w_d: half[n_out, n_in / 32]
struct PlanarQ4Mat {
    int n_out = 0;
    int n_in = 0;
    std::vector<uint8_t> w_q;
    std::vector<uint16_t> w_d;
};

PlanarQ4Mat make_planar_q4(int n_in, int n_out, std::mt19937& rng) {
    PlanarQ4Mat m;
    m.n_out = n_out;
    m.n_in = n_in;
    const int nb = n_in >> 5;
    m.w_q.resize(size_t(n_out) * size_t(n_in >> 1));
    m.w_d.resize(size_t(n_out) * size_t(nb));
    std::uniform_real_distribution<float> dist(-0.65f, 0.65f);
    float v[32];
    for (int o = 0; o < n_out; ++o) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f, mx = 0.0f;
            for (int i = 0; i < 32; ++i) {
                v[i] = dist(rng);
                const float av = std::fabs(v[i]);
                if (av > amax) {
                    amax = av;
                    mx = v[i];
                }
            }
            const float d = mx / -8.0f;
            const uint16_t dh = ggml_fp32_to_fp16(d);
            m.w_d[size_t(o) * size_t(nb) + size_t(b)] = dh;
            const float d_eff = ggml_fp16_to_fp32(dh);
            const float inv = d_eff != 0.0f ? (1.0f / d_eff) : 0.0f;
            uint8_t* dst = m.w_q.data() + size_t(o) * size_t(n_in >> 1) + size_t(b) * 16u;
            for (int i = 0; i < 16; ++i) {
                const int q0 = std::clamp(int(v[i] * inv + 8.5f), 0, 15);
                const int q1 = std::clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
                dst[i] = uint8_t(q0 | (q1 << 4));
            }
        }
    }
    return m;
}

std::vector<float> ref_planar_q4_gemm_f16(const PlanarQ4Mat& m, const std::vector<uint16_t>& x_h, int ncols) {
    const int n_in = m.n_in;
    const int n_out = m.n_out;
    const int nb = n_in >> 5;
    std::vector<float> xf(size_t(ncols) * size_t(n_in));
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = ggml_fp16_to_fp32(x_h[i]);
    std::vector<float> y(size_t(ncols) * size_t(n_out), 0.0f);
    for (int o = 0; o < n_out; ++o) {
        const uint8_t* wqo = m.w_q.data() + size_t(o) * size_t(n_in >> 1);
        const uint16_t* wdo = m.w_d.data() + size_t(o) * size_t(nb);
        std::vector<float> wf(static_cast<size_t>(n_in));
        for (int b = 0; b < nb; ++b) {
            const float d = ggml_fp16_to_fp32(wdo[b]);
            const uint8_t* qb = wqo + size_t(b) * 16u;
            for (int i = 0; i < 16; ++i) {
                wf[size_t(b) * 32u + size_t(i)] = (float(qb[i] & 0x0Fu) - 8.0f) * d;
                wf[size_t(b) * 32u + size_t(i + 16)] = (float(qb[i] >> 4u) - 8.0f) * d;
            }
        }
        for (int c = 0; c < ncols; ++c) {
            const float* xc = xf.data() + size_t(c) * size_t(n_in);
            double sum = 0.0;
            for (int k = 0; k < n_in; ++k) sum += double(xc[k]) * double(wf[size_t(k)]);
            y[size_t(c) * size_t(n_out) + size_t(o)] = float(sum);
        }
    }
    return y;
}

// Dequantize one row `r` from a TileQ4_0_N16 buffer [pad_rows/16, n_in/128, 1152].
void dequant_tile_q4_n16_row(const uint8_t* tile_buf, int n_in, int64_t r, std::vector<float>& out) {
    out.assign(size_t(n_in), 0.0f);
    const int n_sb = n_in >> 7;
    const int64_t tile_r = r >> 4;
    const int tr = int(r & 15);
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* sb_ptr = tile_buf + (size_t(tile_r) * size_t(n_sb) + size_t(sb)) * 1152u;
        const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(sb_ptr + 1024u + size_t(tr) * 8u);
        for (int blk = 0; blk < 4; ++blk) {
            const float d = ggml_fp16_to_fp32(d_ptr[blk]);
            const int k_base = sb * 128 + blk * 32;
            for (int q = 0; q < 4; ++q) {
                uint32_t word = 0;
                std::memcpy(&word, sb_ptr + size_t(tr) * 64u + size_t(q) * 16u + size_t(blk) * 4u, 4);
                for (int b = 0; b < 4; ++b) {
                    const uint8_t byte = uint8_t((word >> (b * 8)) & 0xFFu);
                    const int i = q * 4 + b;
                    out[size_t(k_base + i)] = (float(byte & 0x0Fu) - 8.0f) * d;
                    out[size_t(k_base + i + 16)] = (float(byte >> 4u) - 8.0f) * d;
                }
            }
        }
    }
}

// CPU symmetric Q4_0 repack reference matching poly_df2_head_repack_to_q4_n16:
//   d = min(amax / 7.0f, 65504.0f), d_h = half(d), q = clamp(round(v / float(d_h)) + 8, 0, 15).
std::vector<uint8_t> cpu_repack_f32_to_tile_q4_n16(const std::vector<float>& src_f32, int n_in,
                                                   int64_t active_rows, const std::vector<int32_t>* row_idx) {
    int64_t pad_rows = 0;
    size_t dst_bytes = 0;
    if (!p::metal_df2_head_q4_n16_layout(n_in, active_rows, pad_rows, dst_bytes)) return {};
    std::vector<uint8_t> out(dst_bytes, 0);
    const int n_sb = n_in >> 7;
    const int64_t n_tiles = pad_rows >> 4;
    for (int64_t tile_r = 0; tile_r < n_tiles; ++tile_r) {
        for (int sb = 0; sb < n_sb; ++sb) {
            uint8_t* sb_ptr = out.data() + (size_t(tile_r) * size_t(n_sb) + size_t(sb)) * 1152u;
            for (int tr = 0; tr < 16; ++tr) {
                const int64_t r = tile_r * 16 + tr;
                uint16_t d_row[4] = {0, 0, 0, 0};
                uint32_t q_words[4][4];
                for (int q = 0; q < 4; ++q) {
                    for (int blk = 0; blk < 4; ++blk) q_words[q][blk] = 0x88888888u;
                }
                if (r < active_rows) {
                    const int64_t src_r = row_idx ? int64_t((*row_idx)[size_t(r)]) : r;
                    const float* row_p = src_f32.data() + size_t(src_r) * size_t(n_in);
                    for (int blk = 0; blk < 4; ++blk) {
                        const float* vp = row_p + size_t(sb * 128 + blk * 32);
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vp[i]));
                        const float d_f = std::min(amax / 7.0f, 65504.0f);
                        const uint16_t dh = ggml_fp32_to_fp16(d_f);
                        d_row[blk] = dh;
                        const float d_eff = ggml_fp16_to_fp32(dh);
                        if (d_eff != 0.0f) {
                            const float inv = 1.0f / d_eff;
                            for (int q = 0; q < 4; ++q) {
                                uint32_t word = 0u;
                                for (int b = 0; b < 4; ++b) {
                                    const int i = q * 4 + b;
                                    const uint32_t q0 = uint32_t(std::clamp(int(std::round(vp[i] * inv)) + 8, 0, 15));
                                    const uint32_t q1 = uint32_t(std::clamp(int(std::round(vp[i + 16] * inv)) + 8, 0, 15));
                                    word |= (q0 | (q1 << 4u)) << uint32_t(b * 8);
                                }
                                q_words[q][blk] = word;
                            }
                        }
                    }
                }
                for (int q = 0; q < 4; ++q) {
                    std::memcpy(sb_ptr + size_t(tr) * 64u + size_t(q) * 16u, q_words[q], 16u);
                }
                std::memcpy(sb_ptr + 1024u + size_t(tr) * 8u, d_row, 8u);
            }
        }
    }
    return out;
}

std::vector<float> ref_tile_q4_n16_gemm_f16(const std::vector<uint8_t>& tile_buf,
                                            const std::vector<uint16_t>& x_h,
                                            int n_in, int64_t pad_rows, int ncols) {
    std::vector<float> xf(size_t(ncols) * size_t(n_in));
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = ggml_fp16_to_fp32(x_h[i]);
    std::vector<float> y(size_t(ncols) * size_t(pad_rows), 0.0f);
    std::vector<float> row_w;
    for (int64_t r = 0; r < pad_rows; ++r) {
        dequant_tile_q4_n16_row(tile_buf.data(), n_in, r, row_w);
        for (int c = 0; c < ncols; ++c) {
            const float* xc = xf.data() + size_t(c) * size_t(n_in);
            double sum = 0.0;
            for (int k = 0; k < n_in; ++k) sum += double(xc[k]) * double(row_w[size_t(k)]);
            y[size_t(c) * size_t(pad_rows) + size_t(r)] = float(sum);
        }
    }
    return y;
}

struct EncodedHead {
    std::vector<uint8_t> raw_bytes;
    std::vector<float> dequant_f32;
};

EncodedHead encode_head_source(uint32_t head_type, const std::vector<float>& src_f32, int n_in, int64_t n_rows) {
    EncodedHead out;
    out.dequant_f32.resize(size_t(n_rows) * size_t(n_in));
    if (head_type == 0u) {
        out.raw_bytes.resize(src_f32.size() * sizeof(float));
        std::memcpy(out.raw_bytes.data(), src_f32.data(), out.raw_bytes.size());
        out.dequant_f32 = src_f32;
    } else if (head_type == 30u) {
        out.raw_bytes.resize(src_f32.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(out.raw_bytes.data());
        for (size_t i = 0; i < src_f32.size(); ++i) {
            dst[i] = f32_to_bf16(src_f32[i]);
            out.dequant_f32[i] = bf16_to_f32(dst[i]);
        }
    } else if (head_type == 8u || head_type == 14u) {
        const enum ggml_type gt = (head_type == 8u) ? GGML_TYPE_Q8_0 : GGML_TYPE_Q6_K;
        const size_t rb = ggml_row_size(gt, n_in);
        out.raw_bytes.resize(size_t(n_rows) * rb);
        for (int64_t r = 0; r < n_rows; ++r) {
            const float* rp = src_f32.data() + size_t(r) * size_t(n_in);
            uint8_t* dp = out.raw_bytes.data() + size_t(r) * rb;
            ggml_quantize_chunk(gt, rp, dp, 0, 1, n_in, nullptr);
            ggml_get_type_traits(gt)->to_float(dp, out.dequant_f32.data() + size_t(r) * size_t(n_in), n_in);
        }
    }
    return out;
}

struct TinyDf2Q4Dir {
    std::filesystem::path dir;
    int N = 512, L = 2, NH = 8, NKV = 2, HD = 128, I = 512, V = 4200, B = 8;
    int TAP_N = 1024;

    explicit TinyDf2Q4Dir(int vocab_n = 4200) : V(vocab_n) {
        dir = std::filesystem::temp_directory_path() /
              ("poly_df2_a10_q4_synth_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(dir);
        struct St {
            std::string name;
            std::vector<int64_t> shape;
            std::vector<uint16_t> bf16;
        };
        std::mt19937 rng(0x51A7A04u);
        std::uniform_real_distribution<float> dist(-0.06f, 0.06f);
        std::vector<St> list;
        auto add = [&](const std::string& name, std::vector<int64_t> shape, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            St t{name, shape, std::vector<uint16_t>(size_t(n))};
            for (int64_t i = 0; i < n; ++i) t.bf16[size_t(i)] = f32_to_bf16(bias + dist(rng));
            list.push_back(std::move(t));
        };
        const int HQ = NH * HD, KV = NKV * HD, DYN_R = 2 * 2 * (N / 16), R = 256;
        add("fc.weight", {N, TAP_N});
        add("hidden_norm.weight", {N}, 1.0f);
        add("norm.weight", {N}, 1.0f);
        add("candidate_selector.hidden_projection.weight", {R, N});
        add("candidate_selector.predecessor_codebook", {V, R});
        add("candidate_selector.successor_codebook", {V, R});
        for (int l = 0; l < L; ++l) {
            const std::string px = "layers." + std::to_string(l) + ".";
            add(px + "input_layernorm.weight", {N}, 1.0f);
            add(px + "post_attention_layernorm.weight", {N}, 1.0f);
            add(px + "self_attn.q_norm.weight", {HD}, 1.0f);
            add(px + "self_attn.k_norm.weight", {HD}, 1.0f);
            add(px + "attention_conv.base_kernel", {2, 2, N}, 0.5f);
            add(px + "mlp_conv.base_kernel", {2, 2, N}, 0.5f);
            add(px + "attention_conv.kernel_projection.weight", {DYN_R, N});
            add(px + "mlp_conv.kernel_projection.weight", {DYN_R, N});
            add(px + "self_attn.q_proj.weight", {HQ, N});
            add(px + "self_attn.k_proj.weight", {KV, N});
            add(px + "self_attn.v_proj.weight", {KV, N});
            add(px + "self_attn.o_proj.weight", {N, HQ});
            add(px + "mlp.gate_proj.weight", {I, N});
            add(px + "mlp.up_proj.weight", {I, N});
            add(px + "mlp.down_proj.weight", {N, I});
        }
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            const uint64_t bytes = uint64_t(list[i].bf16.size()) * 2u;
            if (i) hdr << ",";
            hdr << "\"" << list[i].name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < list[i].shape.size(); ++d) hdr << (d ? "," : "") << list[i].shape[d];
            hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
            off += bytes;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
        const uint64_t hlen = uint64_t(hs.size());
        {
            std::ofstream f(dir / "model.safetensors", std::ios::binary);
            f.write(reinterpret_cast<const char*>(&hlen), 8);
            f.write(hs.data(), std::streamsize(hs.size()));
            for (const auto& t : list) {
                f.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
            }
        }
        {
            std::ofstream cf(dir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"draft_vocab_size\": " << V << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"is_causal\": true,\n"
               << "  \"sliding_window\": 2048,\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"target_layer_ids\": [1, 3],\n"
               << "    \"mask_token_id\": " << (V - 1) << ",\n"
               << "    \"conv_kernel_size\": 2,\n"
               << "    \"conv_group_size\": 16,\n"
               << "    \"selector_rank\": 256,\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }
    }

    ~TinyDf2Q4Dir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// 1. Default-OFF & non-Apple10 policy checks (runs BEFORE any compile-check to prove 0 compiles & 0 VRAM!)
int test_default_off_and_policy(bool is_a10, g::Stream s) {
    ResetQ4Overrides guard;
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("[FAIL] policy: %s\n", msg);
            ++bad;
        }
    };

    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    // Pure selector checks
    expect(p::metal_df2_q4_mpp_pick_ksg(2048) == 8, "body pick_ksg(2048) == 8");
    expect(p::metal_df2_q4_mpp_pick_ksg(256) == 8, "body pick_ksg(256) == 8");
    expect(p::metal_df2_q4_mpp_pick_ksg(224) == 4, "body pick_ksg(224) == 4");
    expect(p::metal_df2_q4_mpp_pick_ksg(128) == 4, "body pick_ksg(128) == 4");
    expect(p::metal_df2_q4_mpp_pick_ksg(96) == 2, "body pick_ksg(96) == 2");
    expect(p::metal_df2_q4_mpp_pick_ksg(64) == 2, "body pick_ksg(64) == 2");
    expect(p::metal_df2_q4_mpp_pick_ksg(32) == 0, "body pick_ksg(32) == 0");
    expect(p::metal_df2_q4_mpp_pick_ksg(80) == 0, "body pick_ksg(80) == 0");

    expect(p::metal_df2_head_q4_n16_pick_ksg(2048, 40528) == 4, "head pick_ksg(2048, 40528) == 4");
    expect(p::metal_df2_head_q4_n16_pick_ksg(2048, 65536) == 4, "head pick_ksg(2048, 65536) == 4");
    expect(p::metal_df2_head_q4_n16_pick_ksg(2048, 65552) == 2, "head pick_ksg(2048, 65552) == 2");
    expect(p::metal_df2_head_q4_n16_pick_ksg(2048, 106304) == 2, "head pick_ksg(2048, 106304) == 2");
    expect(p::metal_df2_head_q4_n16_pick_ksg(256, 4096) == 2, "head pick_ksg(256, 4096) == 2 (n_sb=2 < 4)");
    expect(p::metal_df2_head_q4_n16_pick_ksg(128, 4096) == 2, "head pick_ksg(128, 4096) == 2");
    expect(p::metal_df2_head_q4_n16_pick_ksg(96, 4096) == 0, "head pick_ksg(96, 4096) == 0");
    expect(p::metal_df2_head_q4_n16_pick_ksg(2048, 4099) == 0, "head pick_ksg(2048, unaligned) == 0");

    int64_t pad = 0;
    size_t bytes = 0;
    expect(p::metal_df2_head_q4_n16_layout(2048, 4099, pad, bytes) && pad == 4112 &&
               bytes == size_t(4112 / 16) * 16u * 1152u,
           "layout(2048, 4099) -> pad=4112");
    expect(p::metal_df2_head_q4_n16_layout(2048, 40525, pad, bytes) && pad == 40528 &&
               bytes == size_t(40528 / 16) * 16u * 1152u,
           "layout(2048, 40525) -> pad=40528");
    expect(p::metal_df2_head_q4_n16_layout(2048, 106304, pad, bytes) && pad == 106304 &&
               bytes == size_t(106304 / 16) * 16u * 1152u,
           "layout(2048, 106304) -> pad=106304");
    expect(!p::metal_df2_head_q4_n16_layout(2048, 0, pad, bytes), "layout rejects active_rows=0");
    expect(!p::metal_df2_head_q4_n16_layout(96, 64, pad, bytes), "layout rejects n_in=96");
    expect(!p::metal_df2_head_q4_n16_layout(2048, std::numeric_limits<int64_t>::max(), pad, bytes),
           "layout rejects int64 overflow");

    // Default OFF check (when env vars unset)
    if (!std::getenv("STRATA_METAL_DF2_Q4_MPP")) {
        expect(!p::metal_df2_q4_mpp_enabled(), "STRATA_METAL_DF2_Q4_MPP must default OFF");
    }
    if (!std::getenv("STRATA_METAL_DF2_HEAD_Q4_N16")) {
        expect(!p::metal_df2_head_q4_n16_enabled(), "STRATA_METAL_DF2_HEAD_Q4_N16 must default OFF");
    }
    if (!std::getenv("STRATA_METAL_DF2_Q4_MPP") && !std::getenv("STRATA_METAL_DF2_HEAD_Q4_N16")) {
        expect(!p::metal_df2_a10_q4_ever_compiled(),
               "default OFF must perform 0 poly_dflash2_a10_q4 pipeline compiles");
    }

    // Force OFF explicitly and verify 0 compiles on both Apple9 and Apple10
    p::metal_df2_q4_mpp_set_override(0);
    p::metal_df2_head_q4_n16_set_override(0);
    expect(!p::metal_df2_q4_mpp_enabled(), "override(0) must disable df2_q4_mpp");
    expect(!p::metal_df2_head_q4_n16_enabled(), "override(0) must disable df2_head_q4_n16");

    if (!is_a10) {
        const size_t alloc_before = g::metal::current_allocated_bytes();
        p::metal_df2_q4_mpp_set_override(1);
        p::metal_df2_head_q4_n16_set_override(1);
        expect(!p::metal_df2_q4_mpp_enabled(), "non-Apple10 must keep df2_q4_mpp disabled even with override(1)");
        expect(!p::metal_df2_head_q4_n16_enabled(),
               "non-Apple10 must keep df2_head_q4_n16 disabled even with override(1)");
        const void* dummy_p[1] = {reinterpret_cast<const void*>(0x1000)};
        float* dummy_y[1] = {reinterpret_cast<float*>(0x2000)};
        const int no[1] = {64};
        expect(!p::metal_df2_a10_q4_gemm(dummy_p, dummy_p, dummy_p[0], dummy_y, no, 1, 256, 8, s),
               "non-Apple10 metal_df2_a10_q4_gemm must return false");
        expect(!p::metal_df2_head_repack_to_q4_n16(0u, dummy_p[0], nullptr, dummy_y[0], 256, 64, 64, s),
               "non-Apple10 metal_df2_head_repack_to_q4_n16 must return false");
        expect(!p::metal_df2_a10_q4_n16_head(dummy_p[0], dummy_p[0], dummy_y[0], 256, 64, 7, s),
               "non-Apple10 metal_df2_a10_q4_n16_head must return false");
        expect(!p::metal_df2_a10_q4_ever_compiled(),
               "non-Apple10 must perform 0 poly_dflash2_a10_q4 pipeline compiles even with overrides=1");
        const size_t alloc_after = g::metal::current_allocated_bytes();
        expect(alloc_after == alloc_before, "non-Apple10 must allocate 0 extra device bytes");
    }

    // Synthetic DFlash2Drafter zero-VRAM / zero-compile check for default-OFF (and non-Apple10 override=1)
    {
        TinyDf2Q4Dir synth(256);
        std::string err;
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = p::DFlash2Drafter::WeightQuant::kQ4_0;
        opt.target_n_layer = 4;
        opt.target_n_embd = synth.N;
        opt.target_n_vocab = synth.V;

        auto emb_h = values(size_t(synth.V) * size_t(synth.N), 0.25f);
        auto head_h = values(size_t(synth.V) * size_t(synth.N), 0.25f);
        auto taps_h = values(size_t(20) * size_t(synth.TAP_N), 0.30f);
        Buffer d_emb(emb_h), d_head(head_h), d_taps(taps_h);

        auto run_once = [&](int ov, uint64_t& vram_out, std::vector<float>& fn_out,
                            int32_t tok_out[7], int32_t batch_tok_out[21]) -> bool {
            p::metal_df2_q4_mpp_set_override(ov);
            p::metal_df2_head_q4_n16_set_override(ov);
            p::DFlash2Drafter df;
            if (!df.load(synth.dir.string(), 0, err, opt) ||
                !df.bind_device_embed(d_emb.ptr, 0u, synth.V, err) ||
                !df.bind_head(d_head.ptr, 0u, synth.V, {}, err)) {
                std::printf("[FAIL] policy E2E load(ov=%d): %s\n", ov, err.c_str());
                return false;
            }
            vram_out = df.vram_bytes();
            float prob[7] = {};
            if (!df.context(d_taps.as(), 12, 0, err) ||
                !df.draft(d_taps.as(), 4, 12, 5, tok_out, prob, err) ||
                !df.debug_final_hidden(fn_out, err)) {
                std::printf("[FAIL] policy E2E draft(ov=%d): %s\n", ov, err.c_str());
                return false;
            }
            // Exercise draft_batch (3 reqs -> M=24, D=21)
            p::DFlash2Drafter::BatchSlotReq reqs[3];
            for (int i = 0; i < 3; ++i) {
                reqs[i].slot = i;
                reqs[i].row_off = i * 2;
                reqs[i].n_new = 2;
                reqs[i].pos0 = 16;
                reqs[i].anchor = 7 + i;
            }
            float bprob[21] = {};
            if (!df.draft_batch(d_taps.as(), reqs, 3, batch_tok_out, bprob, 7, err)) {
                std::printf("[FAIL] policy E2E draft_batch(ov=%d): %s\n", ov, err.c_str());
                return false;
            }
            return true;
        };

        uint64_t vram0 = 0;
        std::vector<float> fn0;
        int32_t tok0[7] = {}, btok0[21] = {};
        if (!run_once(0, vram0, fn0, tok0, btok0)) {
            ++bad;
        } else if (!is_a10) {
            expect(!p::metal_df2_a10_q4_ever_compiled(),
                   "default-OFF DFlash2Drafter must compile 0 poly_dflash2_a10_q4 pipelines");
            uint64_t vram1 = 0;
            std::vector<float> fn1;
            int32_t tok1[7] = {}, btok1[21] = {};
            if (!run_once(1, vram1, fn1, tok1, btok1)) {
                ++bad;
            } else {
                expect(!p::metal_df2_a10_q4_ever_compiled(),
                       "non-Apple10 DFlash2Drafter(override=1) must compile 0 poly_dflash2_a10_q4 pipelines");
                expect(vram1 == vram0, "non-Apple10 DFlash2Drafter must use 0 extra VRAM");
                expect(fn1 == fn0 && std::memcmp(tok1, tok0, sizeof(tok0)) == 0 &&
                           std::memcmp(btok1, btok0, sizeof(btok0)) == 0,
                       "non-Apple10 DFlash2Drafter(override=1) must be bit-identical to OFF");
            }
        } else {
            expect(!p::metal_df2_a10_q4_ever_compiled(),
                   "Apple10 default-OFF DFlash2Drafter must compile 0 poly_dflash2_a10_q4 pipelines");
        }
    }

    g::metal::set_optimize(prev_opt);
    if (bad == 0) {
        std::printf("[PASS] default-OFF / non-Apple10 policy, zero-compile & zero-VRAM checks\n");
    }
    return bad;
}

// 2. Compile-check all 9 pipelines in poly_dflash2_a10_q4 (fast_math=true)
int test_compile_all_pipelines() {
    struct PipeSpec {
        const char* name;
        uint32_t threads;
    };
    constexpr PipeSpec kPipes[] = {
        {"poly_df2_a10_q4_pipe_16_k2", 64u},
        {"poly_df2_a10_q4_pipe_16_k4", 128u},
        {"poly_df2_a10_q4_pipe_16_k8", 256u},
        {"poly_df2_a10_q4_n16_head_k2", 64u},
        {"poly_df2_a10_q4_n16_head_k4", 128u},
        {"poly_df2_head_repack_to_q4_n16_q6k", 64u},
        {"poly_df2_head_repack_to_q4_n16_q8_0", 64u},
        {"poly_df2_head_repack_to_q4_n16_bf16", 64u},
        {"poly_df2_head_repack_to_q4_n16_f32", 64u},
    };
    const auto& src = p::metal_df2_a10_q4_source();
    int bad = 0;
    for (const auto& sp : kPipes) {
        std::string err;
        auto* pipe = g::metal::pipeline(p::metal_df2_a10_q4_lib_name(), src.c_str(), sp.name, err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("[FAIL] compile %s: %s\n", sp.name, err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pipe);
        if (mt < sp.threads) {
            std::printf("[FAIL] max_threads %s: got %u need %u\n", sp.name, mt, sp.threads);
            ++bad;
        }
    }
    if (!p::metal_df2_a10_q4_compile_all_pipelines()) {
        std::printf("[FAIL] metal_df2_a10_q4_compile_all_pipelines() returned false\n");
        ++bad;
    }
    if (bad == 0) {
        std::printf("[PASS] compile-check: %zu/%zu poly_dflash2_a10_q4 pipelines compiled (fast_math=true)\n",
                    std::size(kPipes), std::size(kPipes));
    }
    return bad;
}

// 3. GPU TileQ4_0_N16 repack parity across Q6_K(14), Q8_0(8), BF16(30), F32(0), non-mult-16 vocab (4099)
int test_head_repack_parity(bool is_a10, g::Stream s) {
    int bad = 0;
    constexpr int N = 512;
    constexpr int64_t kFullRows = 4200;
    constexpr int64_t kActiveRows = 4099;  // non-multiple of 16 -> pad_rows = 4112
    int64_t pad_rows = 0;
    size_t dst_bytes = 0;
    if (!p::metal_df2_head_q4_n16_layout(N, kActiveRows, pad_rows, dst_bytes) || pad_rows != 4112) {
        std::printf("[FAIL] head_repack layout unexpected pad_rows=%lld\n", (long long) pad_rows);
        return 1;
    }

    std::mt19937 rng(0xD4F20409u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> src_f32(size_t(kFullRows) * size_t(N));
    for (float& v : src_f32) v = dist(rng);
    // Include an all-zero row to exercise d == 0 -> q = 8
    std::fill(src_f32.begin() + size_t(17) * size_t(N), src_f32.begin() + size_t(18) * size_t(N), 0.0f);

    // Curated non-contiguous row_idx of length 4099 (includes high rows near 4199 and zero row 17)
    std::vector<int32_t> row_idx(static_cast<size_t>(kActiveRows));
    for (int64_t i = 0; i < kActiveRows; ++i) {
        row_idx[size_t(i)] = int32_t((i * 73 + 17) % kFullRows);
    }
    row_idx[0] = 17;  // force all-zero row at index 0
    row_idx[size_t(kActiveRows - 1)] = int32_t(kFullRows - 1);

    Buffer d_idx(row_idx.size() * sizeof(int32_t));
    d_idx.put(row_idx.data(), row_idx.size() * sizeof(int32_t));

    const uint32_t types[] = {14u, 8u, 30u, 0u};
    const char* names[] = {"Q6_K(14)", "Q8_0(8)", "BF16(30)", "F32(0)"};

    for (size_t ti = 0; ti < 4; ++ti) {
        const uint32_t htype = types[ti];
        const EncodedHead enc = encode_head_source(htype, src_f32, N, kFullRows);
        Buffer d_src(enc.raw_bytes.size());
        d_src.put(enc.raw_bytes.data(), enc.raw_bytes.size());
        Buffer d_dst(dst_bytes);

        for (bool use_idx : {true, false}) {
            ck(g::memset_async(d_dst.ptr, 0xA5, dst_bytes, s));
            const int32_t* idx_ptr = use_idx ? d_idx.as<int32_t>() : nullptr;
            const bool ok = is_a10
                ? p::metal_df2_head_repack_to_q4_n16(htype, d_src.ptr, idx_ptr, d_dst.ptr, N, kActiveRows, pad_rows, s)
                : p::metal_df2_head_repack_to_q4_n16_test_raw(
                      htype, d_src.ptr, idx_ptr, d_dst.ptr, N, kActiveRows, pad_rows, s);
            if (!ok) {
                std::printf("[FAIL] head_repack %s idx=%d: dispatch returned false\n", names[ti], int(use_idx));
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            // 1. Verify orig_head_w is 100% byte-identical
            std::vector<uint8_t> src_after(enc.raw_bytes.size());
            ck(g::memcpy_sync(src_after.data(), d_src.ptr, src_after.size(), g::kDeviceToHost));
            if (src_after != enc.raw_bytes) {
                std::printf("[FAIL] head_repack %s idx=%d: orig_head_w was mutated!\n", names[ti], int(use_idx));
                ++bad;
                continue;
            }

            // 2. Compare GPU TileQ4_0_N16 buffer against CPU reference
            std::vector<uint8_t> gpu_tile(dst_bytes);
            ck(g::memcpy_sync(gpu_tile.data(), d_dst.ptr, dst_bytes, g::kDeviceToHost));
            auto cpu_tile = cpu_repack_f32_to_tile_q4_n16(
                enc.dequant_f32, N, kActiveRows, use_idx ? &row_idx : nullptr);

            // Check padded tail rows [4099..4111] are exact d=0.0h and nibbles=0x88888888
            bool pad_ok = true;
            const int n_sb = N >> 7;
            for (int64_t r = kActiveRows; r < pad_rows && pad_ok; ++r) {
                const int64_t tile_r = r >> 4;
                const int tr = int(r & 15);
                for (int sb = 0; sb < n_sb && pad_ok; ++sb) {
                    const uint8_t* sb_ptr = gpu_tile.data() + (size_t(tile_r) * size_t(n_sb) + size_t(sb)) * 1152u;
                    for (int b = 0; b < 64; ++b) {
                        if (sb_ptr[size_t(tr) * 64u + size_t(b)] != 0x88u) pad_ok = false;
                    }
                    for (int b = 0; b < 8; ++b) {
                        if (sb_ptr[1024u + size_t(tr) * 8u + size_t(b)] != 0x00u) pad_ok = false;
                    }
                }
            }
            if (!pad_ok) {
                std::printf("[FAIL] head_repack %s idx=%d: padded rows [4099..4111] not clean zeros!\n",
                            names[ti], int(use_idx));
                ++bad;
                continue;
            }

            // Check dequantized active rows against CPU Q4_0 reference:
            // under fast_math=true, amax/7.0f can differ by 1 FP16 ULP (~4e-4 at max val) or flip an exact .5 tie.
            float max_w_diff = 0.0f;
            int nibble_diffs = 0;
            double mse = 0.0;
            size_t total_checked = 0;
            std::vector<float> gw, cw;
            for (int64_t r : std::vector<int64_t>{0, 1, 15, 16, 17, 1023, 2048, 4096, 4097, 4098}) {
                dequant_tile_q4_n16_row(gpu_tile.data(), N, r, gw);
                dequant_tile_q4_n16_row(cpu_tile.data(), N, r, cw);
                for (int k = 0; k < N; ++k) {
                    const float df = std::fabs(gw[size_t(k)] - cw[size_t(k)]);
                    max_w_diff = std::max(max_w_diff, df);
                    mse += double(df) * double(df);
                    ++total_checked;
                    if (df > 2e-3f) ++nibble_diffs;
                }
            }
            const double rmse = std::sqrt(mse / double(total_checked));
            // Also verify scale bytes match within 1 FP16 ULP across all 4112 rows
            int bad_scales = 0;
            for (int64_t tile_r = 0; tile_r < (pad_rows >> 4); ++tile_r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    const size_t off = (size_t(tile_r) * size_t(n_sb) + size_t(sb)) * 1152u + 1024u;
                    const uint16_t* gd = reinterpret_cast<const uint16_t*>(gpu_tile.data() + off);
                    const uint16_t* cd = reinterpret_cast<const uint16_t*>(cpu_tile.data() + off);
                    for (int i = 0; i < 64; ++i) {
                        if (std::abs(int(gd[i]) - int(cd[i])) > 1) ++bad_scales;
                    }
                }
            }
            if (bad_scales > 0 || max_w_diff > 0.2f || nibble_diffs > 8 || rmse > 5e-3) {
                std::printf("[FAIL] head_repack %s idx=%d: bad_scales=%d max_w_diff=%g nibble_diffs=%d rmse=%.2e\n",
                            names[ti], int(use_idx), bad_scales, max_w_diff, nibble_diffs, rmse);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] GPU TileQ4_0_N16 repack parity (Q6_K/Q8_0/BF16/F32, 4099->4112 rows, idx+identity, orig untouched)\n");
    }
    return bad;
}

// 4. Apple10-only live body GEMM parity: STRATA_METAL_DF2_Q4_MPP vs CPU Q4_0 ref & legacy df2_gemm_q4
int test_apple10_body_q4_mpp_parity(g::Stream s) {
    struct BodyCase {
        const char* name;
        int n_in;
        std::vector<int> n_outs;
    };
    const BodyCase cases[] = {
        {"fc",       2048, {512}},
        {"qkv",       512, {1024, 256, 256}},
        {"o",        1024, {512}},
        {"conv",      512, {256}},
        {"gu",        512, {1024, 1024}},
        {"down",     1024, {512}},
        {"odd_tail3", 256, {33, 65, 17}},
        {"ksg4_ni128", 128, {64, 48}},
        {"ksg2_ni64",   64, {48, 32, 16}},
    };
    const int ncols_list[] = {1, 4, 7, 8, 12, 16, 24};

    std::mt19937 rng(0xA10DF204u);
    int bad = 0;

    for (const auto& c : cases) {
        const int n_mats = int(c.n_outs.size());
        const int max_m = 24;
        std::vector<PlanarQ4Mat> mats(static_cast<size_t>(n_mats));
        std::vector<std::unique_ptr<Buffer>> dq(static_cast<size_t>(n_mats)), dd(static_cast<size_t>(n_mats)),
            dy_mpp(static_cast<size_t>(n_mats)), dy_leg(static_cast<size_t>(n_mats));
        const void* w_q[3]{};
        const void* w_d[3]{};
        float* ys_mpp[3]{};
        float* ys_leg[3]{};
        for (int j = 0; j < n_mats; ++j) {
            mats[size_t(j)] = make_planar_q4(c.n_in, c.n_outs[size_t(j)], rng);
            dq[size_t(j)] = std::make_unique<Buffer>(mats[size_t(j)].w_q.size());
            dq[size_t(j)]->put(mats[size_t(j)].w_q.data(), mats[size_t(j)].w_q.size());
            dd[size_t(j)] = std::make_unique<Buffer>(mats[size_t(j)].w_d.size() * sizeof(uint16_t));
            dd[size_t(j)]->put(mats[size_t(j)].w_d.data(), mats[size_t(j)].w_d.size() * sizeof(uint16_t));
            dy_mpp[size_t(j)] = std::make_unique<Buffer>(size_t(max_m) * size_t(c.n_outs[size_t(j)]) * sizeof(float));
            dy_leg[size_t(j)] = std::make_unique<Buffer>(size_t(max_m) * size_t(c.n_outs[size_t(j)]) * sizeof(float));
            w_q[j] = dq[size_t(j)]->ptr;
            w_d[j] = dd[size_t(j)]->ptr;
            ys_mpp[j] = dy_mpp[size_t(j)]->as();
            ys_leg[j] = dy_leg[size_t(j)]->as();
        }

        auto x_f32 = values(size_t(max_m) * size_t(c.n_in), 0.7f);
        std::vector<uint16_t> x_h(x_f32.size());
        for (size_t i = 0; i < x_f32.size(); ++i) x_h[i] = ggml_fp32_to_fp16(x_f32[i]);
        Buffer d_xf(x_f32), d_xh(x_h.size() * sizeof(uint16_t));
        d_xh.put(x_h.data(), x_h.size() * sizeof(uint16_t));
        Buffer d_xq(size_t(max_m) * size_t(c.n_in));
        Buffer d_xd(size_t(max_m) * size_t(c.n_in >> 5) * sizeof(float));
        md::df2_baseline_quant_rows(d_xf.as(), c.n_in, d_xq.ptr, d_xd.as(), max_m, s);
        ck(g::stream_synchronize(s));

        for (int ncols : ncols_list) {
            for (int j = 0; j < n_mats; ++j) {
                const size_t yb = size_t(ncols) * size_t(c.n_outs[size_t(j)]) * sizeof(float);
                ck(g::memset_async(dy_mpp[size_t(j)]->ptr, 0xFF, yb, s));
                ck(g::memset_async(dy_leg[size_t(j)]->ptr, 0xFF, yb, s));
            }
            // Tile ncols > 16 into chunks <= 16 just like launch_gemm
            for (int c0 = 0; c0 < ncols; c0 += 16) {
                const int nc = std::min(16, ncols - c0);
                float* sub_y[3]{};
                for (int j = 0; j < n_mats; ++j) sub_y[j] = ys_mpp[j] + size_t(c0) * size_t(c.n_outs[size_t(j)]);
                const uint16_t* sub_xh = reinterpret_cast<const uint16_t*>(d_xh.ptr) + size_t(c0) * size_t(c.n_in);
                if (!p::metal_df2_a10_q4_gemm(w_q, w_d, sub_xh, sub_y, c.n_outs.data(), n_mats, c.n_in, nc, s)) {
                    std::printf("[FAIL] body_q4_mpp %s ncols=%d: dispatch returned false\n", c.name, ncols);
                    ++bad;
                }
            }
            // Legacy df2_gemm_q4 (tile chunks <= 8)
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                float* sub_y[3]{};
                for (int j = 0; j < n_mats; ++j) sub_y[j] = ys_leg[j] + size_t(c0) * size_t(c.n_outs[size_t(j)]);
                const uint8_t* sub_xq = static_cast<const uint8_t*>(d_xq.ptr) + size_t(c0) * size_t(c.n_in);
                const float* sub_xd = d_xd.as() + size_t(c0) * size_t(c.n_in >> 5);
                md::df2_baseline_gemm_q4(w_q, w_d, sub_xq, sub_xd, sub_y, c.n_outs.data(), n_mats, c.n_in, nc,
                                         "df2_gemm_q4", s);
            }
            ck(g::stream_synchronize(s));

            for (int j = 0; j < n_mats; ++j) {
                const size_t el = size_t(ncols) * size_t(c.n_outs[size_t(j)]);
                auto got_mpp = dy_mpp[size_t(j)]->read(el);
                auto got_leg = dy_leg[size_t(j)]->read(el);
                auto ref_cpu = ref_planar_q4_gemm_f16(mats[size_t(j)], x_h, ncols);
                auto st_cpu = check_err(got_mpp, ref_cpu, 1e-3f);
                // Legacy df2_gemm_q4 quantizes x to Q8_0 (0.5-1% activation quant diff vs FP16 x_h)
                auto st_leg = check_err(got_mpp, got_leg, 2.5e-2f);
                if (!st_cpu.ok || !st_leg.ok) {
                    std::printf("[FAIL] body_q4_mpp %s[%d](no=%d, ncols=%d): cpu_rel=%.2e leg_rel=%.2e nf=%d\n",
                                c.name, j, c.n_outs[size_t(j)], ncols, st_cpu.rel_err, st_leg.rel_err,
                                st_cpu.non_finite + st_leg.non_finite);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] Apple10 STRATA_METAL_DF2_Q4_MPP body GEMM parity (n_mats=1..3, ncols=1..24, K_SG=2/4/8)\n");
    }
    return bad;
}

// 5. Apple10-only live TileQ4_0_N16 Draft LM Head GEMM parity (Q6_K/Q8_0/BF16/F32, 4099 rows, K_SG=2/4)
int test_apple10_head_q4_n16_parity(g::Stream s) {
    int bad = 0;
    constexpr int N = 512;
    constexpr int64_t kFullRows = 4200;
    constexpr int64_t kActiveRows = 4099;
    int64_t pad_rows = 0;
    size_t tile_bytes = 0;
    if (!p::metal_df2_head_q4_n16_layout(N, kActiveRows, pad_rows, tile_bytes) || pad_rows != 4112) return 1;

    std::mt19937 rng(0xA10EAD04u);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> src_f32(size_t(kFullRows) * size_t(N));
    for (float& v : src_f32) v = dist(rng);

    std::vector<int32_t> row_idx(static_cast<size_t>(kActiveRows));
    for (int64_t i = 0; i < kActiveRows; ++i) row_idx[size_t(i)] = int32_t((i * 37 + 11) % kFullRows);
    Buffer d_idx(row_idx.size() * sizeof(int32_t));
    d_idx.put(row_idx.data(), row_idx.size() * sizeof(int32_t));

    auto x_f32 = values(size_t(16) * size_t(N), 0.5f);
    std::vector<uint16_t> x_h(x_f32.size());
    for (size_t i = 0; i < x_f32.size(); ++i) x_h[i] = ggml_fp32_to_fp16(x_f32[i]);
    Buffer d_xh(x_h.size() * sizeof(uint16_t));
    d_xh.put(x_h.data(), x_h.size() * sizeof(uint16_t));

    const uint32_t types[] = {14u, 8u, 30u, 0u};
    const char* names[] = {"Q6_K(14)", "Q8_0(8)", "BF16(30)", "F32(0)"};
    Buffer d_tile(tile_bytes);
    Buffer d_y(size_t(16) * size_t(pad_rows) * sizeof(float));

    for (size_t ti = 0; ti < 4; ++ti) {
        const EncodedHead enc = encode_head_source(types[ti], src_f32, N, kFullRows);
        Buffer d_src(enc.raw_bytes.size());
        d_src.put(enc.raw_bytes.data(), enc.raw_bytes.size());

        if (!p::metal_df2_head_repack_to_q4_n16(types[ti], d_src.ptr, d_idx.as<int32_t>(), d_tile.ptr,
                                                N, kActiveRows, pad_rows, s)) {
            std::printf("[FAIL] apple10_head %s: repack returned false\n", names[ti]);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        std::vector<uint8_t> gpu_tile(tile_bytes);
        ck(g::memcpy_sync(gpu_tile.data(), d_tile.ptr, tile_bytes, g::kDeviceToHost));

        for (int ncols : {1, 7, 16}) {
            auto ref_y = ref_tile_q4_n16_gemm_f16(gpu_tile, x_h, N, pad_rows, ncols);
            for (int ksg : {0, 2, 4}) {
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(ncols) * size_t(pad_rows) * sizeof(float), s));
                if (!p::metal_df2_a10_q4_n16_head(d_tile.ptr, d_xh.ptr, d_y.as(), N, pad_rows, ncols, s, ksg)) {
                    std::printf("[FAIL] apple10_head %s ncols=%d ksg=%d: dispatch false\n", names[ti], ncols, ksg);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got_y = d_y.read(size_t(ncols) * size_t(pad_rows));
                auto st = check_err(got_y, ref_y, 1e-3f);
                bool pad_zero = true;
                for (int c = 0; c < ncols && pad_zero; ++c) {
                    for (int64_t r = kActiveRows; r < pad_rows; ++r) {
                        if (got_y[size_t(c) * size_t(pad_rows) + size_t(r)] != 0.0f) pad_zero = false;
                    }
                }
                if (!st.ok || !pad_zero) {
                    std::printf("[FAIL] apple10_head %s ncols=%d ksg=%d: rel=%.2e nf=%d pad_zero=%d\n",
                                names[ti], ncols, ksg, st.rel_err, st.non_finite, int(pad_zero));
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] Apple10 TileQ4_0_N16 Draft Head GEMM parity (Q6_K/Q8_0/BF16/F32, 4099->4112 rows, K_SG=2/4)\n");
    }
    return bad;
}

// 6. Apple10-only full DFlash2Drafter E2E: context + draft + draft_slot + draft_fused_after_window + draft_batch + 3x ICB replay
int test_apple10_drafter_e2e(g::Stream s) {
    ResetQ4Overrides guard;
    int bad = 0;

    TinyDf2Q4Dir synth(4200);
    constexpr int64_t kActiveVocab = 4099;  // non-multiple of 16 -> pad_rows = 4112
    std::string err;

    std::mt19937 rng(0xDF2E2E04u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> emb_h(size_t(synth.V) * size_t(synth.N));
    std::vector<float> head_f32(size_t(synth.V) * size_t(synth.N));
    for (float& v : emb_h) v = dist(rng);
    for (float& v : head_f32) v = dist(rng);

    // Encode target head as Q6_K (type 14) to match real Qwen4 deployment
    const EncodedHead head_q6k = encode_head_source(14u, head_f32, synth.N, synth.V);
    Buffer d_emb(emb_h);
    Buffer d_head(head_q6k.raw_bytes.size());
    d_head.put(head_q6k.raw_bytes.data(), head_q6k.raw_bytes.size());

    // Curated draft_vocab of 4099 distinct IDs in [0, 4200)
    std::vector<int32_t> dvocab(static_cast<size_t>(kActiveVocab));
    std::unordered_set<int32_t> dvocab_set;
    for (int64_t i = 0; i < kActiveVocab; ++i) {
        dvocab[size_t(i)] = int32_t(i + 50);  // [50..4148], leaves [0..49] and [4149..4199] outside
        dvocab_set.insert(dvocab[size_t(i)]);
    }

    constexpr int kPrefillCtx = 293;  // > 16 -> exercises df2_gemm_q4_ctx_mma prefill path
    auto ctx_taps = values(size_t(kPrefillCtx) * size_t(synth.TAP_N), 0.25f);
    auto step_taps = values(size_t(24) * size_t(synth.TAP_N), 0.25f);
    Buffer d_ctx_taps(ctx_taps), d_step_taps(step_taps);

    p::DFlash2Drafter::LoadOptions opt;
    opt.quant = p::DFlash2Drafter::WeightQuant::kQ4_0;
    opt.target_n_layer = 4;
    opt.target_n_embd = synth.N;
    opt.target_n_vocab = synth.V;

    // Reference run: both flags OFF (Q4_0 body + legacy head)
    std::vector<float> fn_off;
    int32_t tok_off[7] = {}, slot1_off[7] = {}, batch_off[21] = {};
    {
        p::metal_df2_q4_mpp_set_override(0);
        p::metal_df2_head_q4_n16_set_override(0);
        p::DFlash2Drafter df0;
        if (!df0.load(synth.dir.string(), 0, err, opt) ||
            !df0.bind_device_embed(d_emb.ptr, 0u, synth.V, err) ||
            !df0.bind_head(d_head.ptr, 14u, synth.V, dvocab, err, /*head_scale=*/0.85f)) {
            std::printf("[FAIL] apple10_e2e load(0): %s\n", err.c_str());
            return 1;
        }
        float prob[7] = {}, bprob[21] = {};
        if (!df0.context(d_ctx_taps.as(), kPrefillCtx, 0, err) ||
            !df0.draft(d_step_taps.as(), 4, kPrefillCtx, 55, tok_off, prob, err) ||
            !df0.debug_final_hidden(fn_off, err) ||
            !df0.draft_slot(1, d_step_taps.as(), 3, 0, 60, slot1_off, prob, err)) {
            std::printf("[FAIL] apple10_e2e run(0): %s\n", err.c_str());
            return 1;
        }
        p::DFlash2Drafter::BatchSlotReq reqs[3];
        for (int i = 0; i < 3; ++i) {
            reqs[i].slot = i;
            reqs[i].row_off = i * 2;
            reqs[i].n_new = 2;
            reqs[i].pos0 = (i == 0) ? (kPrefillCtx + 4) : ((i == 1) ? 3 : 0);
            reqs[i].anchor = 70 + i;
        }
        if (!df0.draft_batch(d_step_taps.as(), reqs, 3, batch_off, bprob, 7, err)) {
            std::printf("[FAIL] apple10_e2e batch(0): %s\n", err.c_str());
            return 1;
        }
    }

    // Enabled run: STRATA_METAL_DF2_Q4_MPP=1 + STRATA_METAL_DF2_HEAD_Q4_N16=1
    {
        p::metal_df2_q4_mpp_set_override(1);
        p::metal_df2_head_q4_n16_set_override(1);
        if (!p::metal_df2_q4_mpp_enabled() || !p::metal_df2_head_q4_n16_enabled()) {
            std::printf("[FAIL] apple10_e2e: expected both Q4 MPP flags enabled on Apple10\n");
            return 1;
        }
        p::DFlash2Drafter df1;
        if (!df1.load(synth.dir.string(), 0, err, opt) ||
            !df1.bind_device_embed(d_emb.ptr, 0u, synth.V, err) ||
            !df1.bind_head(d_head.ptr, 14u, synth.V, dvocab, err, /*head_scale=*/0.85f)) {
            std::printf("[FAIL] apple10_e2e load(1): %s\n", err.c_str());
            return 1;
        }
        // Verify orig target head untouched after bind_head
        std::vector<uint8_t> head_after(head_q6k.raw_bytes.size());
        ck(g::memcpy_sync(head_after.data(), d_head.ptr, head_after.size(), g::kDeviceToHost));
        if (head_after != head_q6k.raw_bytes) {
            std::printf("[FAIL] apple10_e2e: bind_head mutated orig_head_w!\n");
            ++bad;
        }

        // Verify prepare() + context(293) + context(8) + draft() + 3x ICB replay
        if (!df1.prepare(df1.landing(), err)) {
            std::printf("[FAIL] apple10_e2e prepare: %s\n", err.c_str());
            ++bad;
        }
        std::vector<float> fn_on, fn_rep;
        int32_t tok_on[7] = {}, tok_rep[7] = {}, slot1_on[7] = {}, batch_on[21] = {}, batch_rep[21] = {};
        float prob[7] = {}, bprob[21] = {};
        ck(g::memcpy_sync(df1.landing(), step_taps.data(), size_t(8) * size_t(synth.TAP_N) * sizeof(float),
                          g::kHostToDevice));

        if (!df1.context(d_ctx_taps.as(), kPrefillCtx, 0, err) ||
            !df1.draft(df1.landing(), 4, kPrefillCtx, 55, tok_on, prob, err) ||
            !df1.debug_final_hidden(fn_on, err)) {
            std::printf("[FAIL] apple10_e2e draft(1): %s\n", err.c_str());
            ++bad;
        } else {
            // Check body hidden state cosine similarity vs OFF reference
            double dot = 0.0, na = 0.0, nb = 0.0;
            int nf = 0;
            for (size_t i = 0; i < fn_on.size(); ++i) {
                if (!std::isfinite(fn_on[i])) ++nf;
                dot += double(fn_on[i]) * double(fn_off[i]);
                na += double(fn_on[i]) * double(fn_on[i]);
                nb += double(fn_off[i]) * double(fn_off[i]);
            }
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            if (nf != 0 || cos_sim < 0.995) {
                std::printf("[FAIL] apple10_e2e hidden parity: cos=%.6f nf=%d\n", cos_sim, nf);
                ++bad;
            }
            // Verify all drafted tokens are valid curated vocab IDs (never padded tail!)
            for (int i = 0; i < 7; ++i) {
                if (dvocab_set.find(tok_on[i]) == dvocab_set.end()) {
                    std::printf("[FAIL] apple10_e2e draft selected non-vocab/padded token %d\n", tok_on[i]);
                    ++bad;
                }
            }
        }

        // 3x Metal ICB replay bitwise parity on draft()
        for (int rep = 0; rep < 3; ++rep) {
            df1.reset();
            if (!df1.context(d_ctx_taps.as(), kPrefillCtx, 0, err) ||
                !df1.draft(df1.landing(), 4, kPrefillCtx, 55, tok_rep, prob, err) ||
                !df1.debug_final_hidden(fn_rep, err)) {
                std::printf("[FAIL] apple10_e2e replay %d: %s\n", rep, err.c_str());
                ++bad;
                break;
            }
            if (fn_rep != fn_on || std::memcmp(tok_rep, tok_on, sizeof(tok_on)) != 0) {
                std::printf("[FAIL] apple10_e2e draft ICB replay %d mismatch!\n", rep);
                ++bad;
            }
        }

        // draft_slot(1)
        if (!df1.draft_slot(1, d_step_taps.as(), 3, 0, 60, slot1_on, prob, err)) {
            std::printf("[FAIL] apple10_e2e draft_slot(1): %s\n", err.c_str());
            ++bad;
        } else {
            for (int i = 0; i < 7; ++i) {
                if (dvocab_set.find(slot1_on[i]) == dvocab_set.end()) {
                    std::printf("[FAIL] apple10_e2e draft_slot selected invalid token %d\n", slot1_on[i]);
                    ++bad;
                }
            }
        }

        // draft_fused_after_window() + 3x ICB replay
        {
            const int t = 2;
            const std::vector<int32_t> wtok = {55, 66};
            const std::vector<p::Likeliest> picks = {{66, 0.9f}, {77, 0.8f}};
            Buffer d_wtok(wtok.size() * sizeof(int32_t));
            d_wtok.put(wtok.data(), wtok.size() * sizeof(int32_t));
            Buffer d_picks(picks.size() * sizeof(p::Likeliest));
            d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));

            int32_t fused_ref[7] = {}, fused_got[7] = {};
            for (int rep = 0; rep < 4; ++rep) {
                if (!df1.draft_fused_after_window(df1.landing(), t, d_picks.ptr, d_wtok.as<int32_t>(),
                                                  kPrefillCtx + 4, s, err)) {
                    std::printf("[FAIL] apple10_e2e draft_fused_after_window rep=%d: %s\n", rep, err.c_str());
                    ++bad;
                    break;
                }
                ck(g::stream_synchronize(s));
                int right = -1;
                int32_t anc = -1;
                df1.read_fused_draft(fused_got, prob, &right, &anc);
                if (right != 1 || anc != 77) {
                    std::printf("[FAIL] apple10_e2e fused accept mismatch right=%d anc=%d\n", right, anc);
                    ++bad;
                }
                for (int i = 0; i < 7; ++i) {
                    if (dvocab_set.find(fused_got[i]) == dvocab_set.end()) {
                        std::printf("[FAIL] apple10_e2e fused selected invalid token %d\n", fused_got[i]);
                        ++bad;
                    }
                }
                if (rep == 0) std::memcpy(fused_ref, fused_got, sizeof(fused_ref));
                else if (std::memcmp(fused_ref, fused_got, sizeof(fused_ref)) != 0) {
                    std::printf("[FAIL] apple10_e2e fused ICB replay %d mismatch!\n", rep);
                    ++bad;
                }
            }
        }

        // draft_batch() with n_reqs=3 (M=24, D=21 -> exercises >16 tiling) + 3x ICB replay
        {
            p::DFlash2Drafter::BatchSlotReq reqs[3];
            for (int i = 0; i < 3; ++i) {
                reqs[i].slot = i;
                reqs[i].row_off = i * 2;
                reqs[i].n_new = 2;
                reqs[i].pos0 = 10;
                reqs[i].anchor = 70 + i;
            }
            for (int rep = 0; rep < 4; ++rep) {
                for (int i = 0; i < 3; ++i) df1.reset_slot(i);
                int32_t* dst = (rep == 0) ? batch_on : batch_rep;
                if (!df1.draft_batch(d_step_taps.as(), reqs, 3, dst, bprob, 7, err)) {
                    std::printf("[FAIL] apple10_e2e draft_batch rep=%d: %s\n", rep, err.c_str());
                    ++bad;
                    break;
                }
                for (int i = 0; i < 21; ++i) {
                    if (dvocab_set.find(dst[i]) == dvocab_set.end()) {
                        std::printf("[FAIL] apple10_e2e batch selected invalid token %d\n", dst[i]);
                        ++bad;
                    }
                }
                if (rep > 0 && std::memcmp(batch_on, batch_rep, sizeof(batch_on)) != 0) {
                    std::printf("[FAIL] apple10_e2e draft_batch ICB replay %d mismatch!\n", rep);
                    ++bad;
                }
            }
        }

        // Also verify identity-vocab (draft_vocab.empty()) bind_head with non-mult-16 head_rows=4099
        // and all-negative active logits so padded tail rows (0.0f) would win if topk read past active_rows!
        {
            std::vector<float> neg_head(size_t(kActiveVocab) * size_t(synth.N), -0.5f);
            Buffer d_neg_head(neg_head);
            if (!df1.bind_head(d_neg_head.ptr, 0u, kActiveVocab, {}, err, 1.0f)) {
                std::printf("[FAIL] apple10_e2e bind_head(empty dvocab, 4099): %s\n", err.c_str());
                ++bad;
            } else {
                int32_t neg_tok[7] = {};
                if (!df1.draft(df1.landing(), 2, kPrefillCtx, 55, neg_tok, prob, err)) {
                    std::printf("[FAIL] apple10_e2e neg-head draft: %s\n", err.c_str());
                    ++bad;
                } else {
                    for (int i = 0; i < 7; ++i) {
                        if (neg_tok[i] < 0 || neg_tok[i] >= kActiveVocab) {
                            std::printf("[FAIL] apple10_e2e neg-head selected padded row %d >= %lld!\n",
                                        neg_tok[i], (long long) kActiveVocab);
                            ++bad;
                        }
                    }
                }
            }
        }

        // Verify RuntimeModeKey graph invalidation across 1 -> 0 -> 1 toggle
        {
            p::metal_df2_q4_mpp_set_override(0);
            int32_t tog0[7] = {}, tog1[7] = {};
            if (!df1.draft(df1.landing(), 2, kPrefillCtx, 55, tog0, prob, err)) {
                std::printf("[FAIL] apple10_e2e toggle 1->0 draft: %s\n", err.c_str());
                ++bad;
            }
            p::metal_df2_q4_mpp_set_override(1);
            if (!df1.draft(df1.landing(), 2, kPrefillCtx, 55, tog1, prob, err)) {
                std::printf("[FAIL] apple10_e2e toggle 0->1 draft: %s\n", err.c_str());
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] Apple10 DFlash2Drafter E2E (context+draft+draft_slot+fused+draft_batch, 3x ICB replay, 4099 padded guard)\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s{};
    ck(g::stream_create(&s));
    const bool is_a10 = md::hw_topo().is_apple10;
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    std::printf("df2_a10_q4_parity: is_apple10=%d, optimize=%d, mm_backend=%s, q4_mpp=%d, head_q4_n16=%d\n",
                int(is_a10), int(g::metal::optimize()), md::mm_backend_name(),
                int(p::metal_df2_q4_mpp_enabled()), int(p::metal_df2_head_q4_n16_enabled()));

    int bad = 0;
    bad += test_default_off_and_policy(is_a10, s);

    if (!has_m4) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s) -- Apple10 kernel checks skipped cleanly\n",
                    md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }

    bad += test_compile_all_pipelines();

    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    bad += test_head_repack_parity(is_a10, s);

    if (is_a10) {
        bad += test_apple10_body_q4_mpp_parity(s);
        bad += test_apple10_head_q4_n16_parity(s);
        bad += test_apple10_drafter_e2e(s);
    } else {
        std::printf("[SKIP] Apple10-only live MPP body/head GEMM & E2E checks skipped cleanly on non-Apple10 GPU\n");
    }

    g::metal::set_optimize(prev_opt);
    ck(g::stream_destroy(s));
    std::printf("\n%s (%d failures)\n", bad == 0 ? "ALL DF2_A10_Q4 TESTS PASSED" : "DF2_A10_Q4 TESTS FAILED", bad);
    return bad == 0 ? 0 : 1;
}
