// src/poly/muse_glimmer_test_common.cpp - Shared implementations for split Muse-Glimmer test suites.
#include "muse_glimmer_test_common.hpp"

#include "poly_env.hpp"
#include "strata/quant/fp16.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#include "cuda_hw_topo.hpp"
#include "draft_head_screen.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_d128.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#include "prefill_slice.hpp"
#include "wide_mmvq.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <utility>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
void SaveExtraOnlyTestAccess::eval_attn_rows_contig(MuseGlimmer& m, int seq, const int32_t* tokens, int count,
                                                    std::vector<float>& last_logits) {
        m.bind(seq);
        const int64_t pos0 = m.pos_;
        if (count <= 0 || (size_t) count > m.h_at_stride_ / 2 || count > m.rows_) {
            throw std::logic_error("eval_attn_rows_contig: count out of range");
        }
        m.cover(pos0 + count);
        m.on_seq_write(seq, pos0 + count);
        for (int i = 0; i < count; ++i) {
            m.input(tokens[i], pos0 + i, m.h_r_ + (size_t) i * (size_t) m.n_embd_);
            m.h_at_[2 * i] = pos0 + i;
            m.h_at_[2 * i + 1] = m.turn(pos0 + i);
        }
        if (cudaMemcpyAsync(m.at_, m.h_at_, (size_t) count * 2u * sizeof(long long), cudaMemcpyHostToDevice,
                            static_cast<cudaStream_t>(m.st_)) != cudaSuccess ||
            cudaMemcpyAsync(m.r_, m.h_r_, (size_t) count * (size_t) m.n_embd_ * sizeof(float), cudaMemcpyHostToDevice,
                            static_cast<cudaStream_t>(m.st_)) != cudaSuccess) {
            throw std::runtime_error("eval_attn_rows_contig: H2D upload failed");
        }
        std::vector<Engine::Row> rows;
        rows.reserve((size_t) count);
        for (int i = 0; i < count; ++i) rows.push_back({seq, pos0 + i, nullptr});
        struct RowsGuard {
            const Engine::Row*& p;
            int& n;
            ~RowsGuard() {
                p = nullptr;
                n = 0;
            }
        } rg{m.rows_of_, m.n_rows_of_};
        m.rows_of_ = rows.data();
        m.n_rows_of_ = count;
        for (int il = m.lo_; il < m.hi_; ++il) {
            m.layer_head(m.layers_[(size_t) il], il, count);
        }
        m.rows_of_ = nullptr;
        m.n_rows_of_ = 0;
        m.output_rows(count - 1, 1, m.xn_);
        m.lin(m.output_, m.xn_, m.logits_, 1);
        m.finish_logits(m.logits_, 1);
        last_logits.resize((size_t) m.n_vocab_);
        if (cudaMemcpyAsync(last_logits.data(), m.logits_, (size_t) m.n_vocab_ * sizeof(float),
                            cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(m.st_)) != cudaSuccess) {
            throw std::runtime_error("eval_attn_rows_contig: D2H logits failed");
        }
        m.sync_st("eval_attn_rows_contig");
        m.pos_ = pos0 + count;
    }
#endif

namespace muse_test {
namespace fs = std::filesystem;

namespace {
uint64_t align32(uint64_t v) { return (v + 31u) & ~uint64_t(31u); }
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
void put_f32(std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(b, u);
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, (uint64_t) s.size());
    b.insert(b.end(), s.begin(), s.end());
}
}  // namespace

std::string join_path(const std::string& dir, const std::string& name) {
    return (fs::path(dir) / name).string();
}

void ensure_dir(const std::string& dir) {
    fs::create_directories(fs::path(dir));
}

TempDir::TempDir(const char* name) {
    const fs::path p = fs::temp_directory_path() / (std::string("strata_poly_") + name);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    path_ = p.string();
}

TempDir::~TempDir() {
    if (!path_.empty()) {
        std::error_code ec;
        fs::remove_all(fs::path(path_), ec);
    }
}

void ScopedEnvVar::put(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

ScopedEnvVar::ScopedEnvVar(const char* k, const char* v) : key(k) {
    if (const char* p = strata::poly::env::env_str(k)) {
        had = true;
        old_val = p;
    }
    put(k, v);
}

ScopedEnvVar::~ScopedEnvVar() { put(key.c_str(), had ? old_val.c_str() : nullptr); }

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
namespace {
struct ScopedAutotuneEntry {
    const void* owner = nullptr;
    int mode = -1;
};

struct ScopedTopoEntry {
    const void* owner = nullptr;
    std::optional<cuda_detail::CudaHwTopo> topo;
};

std::mutex g_scoped_autotune_mu;
std::vector<ScopedAutotuneEntry> g_scoped_autotune_stack;

std::mutex g_scoped_topo_mu;
std::vector<ScopedTopoEntry> g_scoped_topo_stack;
}  // namespace

ScopedCudaAutotuneOverride::ScopedCudaAutotuneOverride(int mode) {
    std::lock_guard<std::mutex> lk(g_scoped_autotune_mu);
    g_scoped_autotune_stack.push_back(ScopedAutotuneEntry{this, mode});
    cuda_detail::set_cuda_autotune_override_for_test(mode);
}
ScopedCudaAutotuneOverride::~ScopedCudaAutotuneOverride() {
    try {
        std::lock_guard<std::mutex> lk(g_scoped_autotune_mu);
        for (size_t i = g_scoped_autotune_stack.size(); i > 0; --i) {
            if (g_scoped_autotune_stack[i - 1].owner == this) {
                g_scoped_autotune_stack.erase(
                    g_scoped_autotune_stack.begin() + static_cast<std::ptrdiff_t>(i - 1));
                break;
            }
        }
        const int prev = g_scoped_autotune_stack.empty() ? -1 : g_scoped_autotune_stack.back().mode;
        cuda_detail::set_cuda_autotune_override_for_test(prev);
    } catch (...) {
    }
}

ScopedCudaTopoOverride::ScopedCudaTopoOverride(const cuda_detail::CudaHwTopo* topo) {
    std::optional<cuda_detail::CudaHwTopo> copy;
    if (topo) copy.emplace(*topo);
    std::lock_guard<std::mutex> lk(g_scoped_topo_mu);
    g_scoped_topo_stack.push_back(ScopedTopoEntry{this, std::move(copy)});
    try {
        cuda_detail::set_cuda_hw_topo_override_for_test(
            g_scoped_topo_stack.back().topo.has_value() ? &*g_scoped_topo_stack.back().topo : nullptr);
    } catch (...) {
        g_scoped_topo_stack.pop_back();
        throw;
    }
}
ScopedCudaTopoOverride::~ScopedCudaTopoOverride() {
    try {
        std::lock_guard<std::mutex> lk(g_scoped_topo_mu);
        for (size_t i = g_scoped_topo_stack.size(); i > 0; --i) {
            if (g_scoped_topo_stack[i - 1].owner == this) {
                g_scoped_topo_stack.erase(
                    g_scoped_topo_stack.begin() + static_cast<std::ptrdiff_t>(i - 1));
                break;
            }
        }
        const cuda_detail::CudaHwTopo* prev =
            (!g_scoped_topo_stack.empty() && g_scoped_topo_stack.back().topo.has_value())
                ? &*g_scoped_topo_stack.back().topo
                : nullptr;
        cuda_detail::set_cuda_hw_topo_override_for_test(prev);
    } catch (...) {
    }
}

MuseP15OverrideGuard::~MuseP15OverrideGuard() {
    MuseGlimmer::set_kv_cow_for_test(-1);
    MuseGlimmer::set_pack_prefill_for_test(-1);
    set_muse_cascade_attn_for_test(-1);
    set_muse_cascade_wave_align_for_test(-1);
    muse_nvfp4_d128::set_enabled_for_test(-1);
    attn_flash128_v2::set_mode_for_test(-1);
    attn_flash128_v2::set_force_splitk_for_test(0);
    attn_flash128_v2::release_scratch();
    nvfp4_prefill::set_nvfp4_override(-1);
    nvfp4_prefill::set_keep_scratch_override(-1);
    nvfp4_prefill::set_nvfp4_no_streamk_override(-1);
    nvfp4_prefill::set_nvfp4_gu_tile_n_override(-1);
    nvfp4_prefill::set_nvfp4_min_rows_override(-1);
    nvfp4_prefill::set_fuse_norm_override(-1);
    wide_mmvq::set_fast_wide_override(-1);
    wide_mmvq::wide_fast_n64_override(-1);
    wide_mmvq::wide_fast_n64_gt32_override(-1);
    set_fast_head_norm_rope_for_test(-1);
    set_df2_b16_fast_for_test(-1);
    set_df2_ctx_batch_tc_for_test(-1);
    set_df2_ctx_cublas_for_test(-1);
    set_muse_q8_decode_v2_for_test(-1);
    set_dense_solo_full_piece_for_test(-1);
    MuseGlimmer::set_df2_gpu_ring_for_test(-1);
    MuseGlimmer::set_df2_gpu_embed_for_test(-1);
    set_draft_head_screen_for_test(-1);
    prefill_q8::q8_prefill_grp_override(-1);
}

bool p15_cuda_sm80_ok() {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
        return false;
    }
    return muse_sm80_supported(dev);
}
#endif

void MiniGguf::add_u32(const std::string& k, uint32_t v) {
    std::vector<uint8_t> b;
    put_u32(b, v);
    kv_.push_back({k, 4u, std::move(b)});
}
void MiniGguf::add_f32(const std::string& k, float v) {
    std::vector<uint8_t> b;
    put_f32(b, v);
    kv_.push_back({k, 6u, std::move(b)});
}
void MiniGguf::add_str(const std::string& k, const std::string& v) {
    std::vector<uint8_t> b;
    put_str(b, v);
    kv_.push_back({k, 8u, std::move(b)});
}
void MiniGguf::add_bool_arr(const std::string& k, const std::vector<uint8_t>& v) {
    std::vector<uint8_t> b;
    put_u32(b, 7u);
    put_u64(b, (uint64_t) v.size());
    for (uint8_t x : v) b.push_back(x ? 1u : 0u);
    kv_.push_back({k, 9u, std::move(b)});
}
void MiniGguf::add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
    std::vector<uint8_t> raw(vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
    tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
}
void MiniGguf::add_bf16_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
    std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t b = bf16_of(vals[i]);
        std::memcpy(raw.data() + i * 2, &b, 2);
    }
    tensors_.push_back({name, std::move(dims), kTypeBF16, std::move(raw)});
}
void MiniGguf::add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
    CHECK(vals.size() % 32 == 0, "Q8_0 tensor size must be a multiple of 32");
    const size_t nblk = vals.size() / 32;
    std::vector<uint8_t> raw(nblk * 34, 0);
    for (size_t b = 0; b < nblk; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[b * 32 + j]));
        const float d = amax / 127.f;
        const uint16_t d16 = strata::quant::fp32_to_fp16(d);
        const float rd = strata::quant::fp16_to_fp32(d16);
        const float inv = rd > 0.f ? 1.f / rd : 0.f;
        uint8_t* dst = raw.data() + b * 34;
        std::memcpy(dst, &d16, 2);
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp((int) std::lrintf(vals[b * 32 + j] * inv), -127, 127);
            dst[2 + j] = (uint8_t) (int8_t) q;
        }
    }
    tensors_.push_back({name, std::move(dims), kTypeQ8_0, std::move(raw)});
}
void MiniGguf::add_q4_k_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
    CHECK(vals.size() % 256 == 0, "Q4_K tensor size must be a multiple of 256");
    const size_t nsb = vals.size() / 256;
    std::vector<uint8_t> raw(nsb * 144, 0);
    for (size_t sb = 0; sb < nsb; ++sb) {
        const float* src = vals.data() + sb * 256;
        float raw_s[8], raw_m[8];
        float max_s = 0.f, max_m = 0.f;
        for (int j = 0; j < 8; ++j) {
            float vmin = 0.f, vmax = 0.f;
            for (int l = 0; l < 32; ++l) {
                const float v = src[j * 32 + l];
                vmin = std::min(vmin, v);
                vmax = std::max(vmax, v);
            }
            raw_s[j] = (vmax - vmin) / 15.f;
            raw_m[j] = -vmin;
            max_s = std::max(max_s, raw_s[j]);
            max_m = std::max(max_m, raw_m[j]);
        }
        const uint16_t d16 = strata::quant::fp32_to_fp16(max_s / 63.f);
        const uint16_t dm16 = strata::quant::fp32_to_fp16(max_m / 63.f);
        const float rd = strata::quant::fp16_to_fp32(d16);
        const float rdm = strata::quant::fp16_to_fp32(dm16);
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) {
            sc[j] = (uint8_t) std::clamp(rd > 0.f ? (int) std::lrintf(raw_s[j] / rd) : 0, 0, 63);
            mn[j] = (uint8_t) std::clamp(rdm > 0.f ? (int) std::lrintf(raw_m[j] / rdm) : 0, 0, 63);
        }
        uint8_t* bl = raw.data() + sb * 144;
        std::memcpy(bl, &d16, 2);
        std::memcpy(bl + 2, &dm16, 2);
        for (int j = 0; j < 4; ++j) {
            bl[4 + j] = (uint8_t) ((sc[j] & 63u) | ((sc[j + 4] & 0x30u) << 2));
            bl[8 + j] = (uint8_t) ((mn[j] & 63u) | ((mn[j + 4] & 0x30u) << 2));
            bl[12 + j] = (uint8_t) ((sc[j + 4] & 0xFu) | ((mn[j + 4] & 0xFu) << 4));
        }
        for (int g = 0; g < 4; ++g) {
            const float d0 = rd * float(sc[2 * g]), m0 = rdm * float(mn[2 * g]);
            const float d1 = rd * float(sc[2 * g + 1]), m1 = rdm * float(mn[2 * g + 1]);
            const float inv0 = d0 > 0.f ? 1.f / d0 : 0.f;
            const float inv1 = d1 > 0.f ? 1.f / d1 : 0.f;
            for (int l = 0; l < 32; ++l) {
                const int q0 = std::clamp((int) std::lrintf((src[g * 64 + l] + m0) * inv0), 0, 15);
                const int q1 = std::clamp((int) std::lrintf((src[g * 64 + 32 + l] + m1) * inv1), 0, 15);
                bl[16 + g * 32 + l] = (uint8_t) ((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }
    tensors_.push_back({name, std::move(dims), kTypeQ4_K, std::move(raw)});
}
void MiniGguf::add_raw_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t type, std::vector<uint8_t> raw) {
    tensors_.push_back({name, std::move(dims), type, std::move(raw)});
}

void MiniGguf::write(const std::string& path) const {
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    put_u32(hdr, 3u);
    put_u64(hdr, (uint64_t) tensors_.size());
    put_u64(hdr, (uint64_t) kv_.size());
    for (const auto& kv : kv_) {
        put_str(hdr, kv.key);
        put_u32(hdr, kv.type);
        hdr.insert(hdr.end(), kv.data.begin(), kv.data.end());
    }
    uint64_t off = 0;
    for (const auto& t : tensors_) {
        put_str(hdr, t.name);
        put_u32(hdr, (uint32_t) t.dims.size());
        for (uint64_t d : t.dims) put_u64(hdr, d);
        put_u32(hdr, t.type);
        put_u64(hdr, off);
        off += align32((uint64_t) t.data.size());
    }
    const size_t data_start = (size_t) align32((uint64_t) hdr.size());
    hdr.resize(data_start, 0);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    CHECK((bool) out, "cannot open GGUF output path");
    out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
    const std::vector<uint8_t> pad(32, 0);
    for (const auto& t : tensors_) {
        if (!t.data.empty())
            out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
        const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
        if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
    }
    out.flush();
    CHECK((bool) out, "failed writing synthetic GGUF");
}

std::vector<float> make_weights(size_t n, uint32_t seed, float scale, float bias) {
    std::vector<float> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) ((s >> 8) & 0xffffffu) / float(0x800000u) - 1.f;
        out[i] = bias + scale * u;
    }
    return out;
}

MuseWeights generate_muse_weights(const MuseSpec& sp, uint32_t seed) {
    MuseWeights w;
    w.sp = sp;
    const size_t q_dim = (size_t) sp.n_head * (size_t) sp.head_dim;
    const size_t kv_dim = (size_t) sp.n_kv * (size_t) sp.head_dim;
    w.tok_embd = make_weights((size_t) sp.n_vocab * sp.n_embd, seed + 1, 0.35f);
    w.out_norm = make_weights((size_t) sp.n_embd, seed + 2, 0.15f, 1.0f);
    w.output = make_weights((size_t) sp.n_vocab * sp.n_embd, seed + 3, 0.25f);

    w.layers.resize((size_t) sp.n_layer);
    for (int il = 0; il < sp.n_layer; ++il) {
        auto& L = w.layers[(size_t) il];
        const uint32_t b = seed + 100u * (uint32_t) (il + 1);
        L.attn_norm = make_weights((size_t) sp.n_embd, b + 1, 0.12f, 1.0f);
        L.post_attn = make_weights((size_t) sp.n_embd, b + 2, 0.12f, 1.0f);
        L.ffn_norm = make_weights((size_t) sp.n_embd, b + 3, 0.12f, 1.0f);
        L.post_ffn = make_weights((size_t) sp.n_embd, b + 4, 0.12f, 1.0f);
        L.q_norm = make_weights((size_t) sp.head_dim, b + 5, 0.15f, 1.25f);  // absorbs qk_scale_factor
        L.k_norm = make_weights((size_t) sp.head_dim, b + 6, 0.05f, 1.0f);
        const float ms = 0.06f;
        L.wq = make_weights(q_dim * sp.n_embd, b + 10, ms);
        L.wk = make_weights(kv_dim * sp.n_embd, b + 11, ms);
        L.wv = make_weights(kv_dim * sp.n_embd, b + 12, ms);
        L.wgate = make_weights(q_dim * sp.n_embd, b + 13, ms);
        L.wo = make_weights((size_t) sp.n_embd * q_dim, b + 14, ms);
        L.ffn_gate = make_weights((size_t) sp.n_ff * sp.n_embd, b + 15, ms);
        L.ffn_up = make_weights((size_t) sp.n_ff * sp.n_embd, b + 16, ms);
        L.ffn_down = make_weights((size_t) sp.n_embd * sp.n_ff, b + 17, ms);
    }
    return w;
}

void write_muse_gguf(const std::string& path, const MuseWeights& w) {
    const MuseSpec& sp = w.sp;
    const std::string pre = sp.arch + ".";
    MiniGguf g;
    g.add_str("general.architecture", sp.arch);
    g.add_u32(pre + "block_count", (uint32_t) sp.n_layer);
    g.add_u32(pre + "context_length", 1024u);
    g.add_u32(pre + "embedding_length", (uint32_t) sp.n_embd);
    g.add_u32(pre + "feed_forward_length", (uint32_t) sp.n_ff);
    g.add_u32(pre + "vocab_size", (uint32_t) sp.n_vocab);
    g.add_u32(pre + "attention.head_count", (uint32_t) sp.n_head);
    g.add_u32(pre + "attention.head_count_kv", (uint32_t) sp.n_kv);
    g.add_u32(pre + "attention.key_length", (uint32_t) sp.head_dim);
    g.add_u32(pre + "attention.value_length", (uint32_t) sp.head_dim);
    g.add_f32(pre + "attention.layer_norm_rms_epsilon", sp.rms_eps);
    g.add_u32(pre + "attention.sliding_window", (uint32_t) sp.window);
    if (!sp.omit_swa_pattern) g.add_bool_arr(pre + "attention.sliding_window_pattern", sp.swa_pattern);
    g.add_u32(pre + "rope.dimension_count", (uint32_t) sp.n_rot);
    g.add_f32(pre + "rope.freq_base", sp.freq_base);
    g.add_f32(pre + "logit_scale", sp.logit_scale);
    if (sp.softcap > 0.f) g.add_f32(pre + "final_logit_softcapping", sp.softcap);

    auto add_mat = [&](const std::string& name, uint64_t n_in, uint64_t n_out, const std::vector<float>& vals) {
        if (sp.q4_k_weights) g.add_q4_k_tensor(name, {n_in, n_out}, vals);
        else if (sp.q8_weights) g.add_q8_0_tensor(name, {n_in, n_out}, vals);
        else g.add_f32_tensor(name, {n_in, n_out}, vals);
    };

    if (sp.q4_k_weights) g.add_f32_tensor("token_embd.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_vocab}, w.tok_embd);
    else add_mat("token_embd.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_vocab, w.tok_embd);
    g.add_f32_tensor("output_norm.weight", {(uint64_t) sp.n_embd}, w.out_norm);
    add_mat("output.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_vocab, w.output);

    const uint64_t q_dim = (uint64_t) sp.n_head * (uint64_t) sp.head_dim;
    const uint64_t kv_dim = (uint64_t) sp.n_kv * (uint64_t) sp.head_dim;
    for (int il = 0; il < sp.n_layer; ++il) {
        const auto& L = w.layers[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        g.add_f32_tensor(p + "attn_norm.weight", {(uint64_t) sp.n_embd}, L.attn_norm);
        g.add_f32_tensor(p + "post_attention_norm.weight", {(uint64_t) sp.n_embd}, L.post_attn);
        g.add_f32_tensor(p + "ffn_norm.weight", {(uint64_t) sp.n_embd}, L.ffn_norm);
        g.add_f32_tensor(p + "post_ffw_norm.weight", {(uint64_t) sp.n_embd}, L.post_ffn);
        g.add_f32_tensor(p + "attn_q_norm.weight", {(uint64_t) sp.head_dim}, L.q_norm);
        g.add_f32_tensor(p + "attn_k_norm.weight", {(uint64_t) sp.head_dim}, L.k_norm);
        if (sp.fused_qkv) {
            std::vector<float> qkv;
            qkv.reserve(L.wq.size() + L.wk.size() + L.wv.size());
            qkv.insert(qkv.end(), L.wq.begin(), L.wq.end());
            qkv.insert(qkv.end(), L.wk.begin(), L.wk.end());
            qkv.insert(qkv.end(), L.wv.begin(), L.wv.end());
            add_mat(p + "attn_qkv.weight", (uint64_t) sp.n_embd, q_dim + 2 * kv_dim, qkv);
        } else {
            add_mat(p + "attn_q.weight", (uint64_t) sp.n_embd, q_dim, L.wq);
            add_mat(p + "attn_k.weight", (uint64_t) sp.n_embd, kv_dim, L.wk);
            add_mat(p + "attn_v.weight", (uint64_t) sp.n_embd, kv_dim, L.wv);
        }
        add_mat(p + "attn_gate.weight", (uint64_t) sp.n_embd, q_dim, L.wgate);
        add_mat(p + "attn_output.weight", q_dim, (uint64_t) sp.n_embd, L.wo);
        add_mat(p + "ffn_gate.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_ff, L.ffn_gate);
        add_mat(p + "ffn_up.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_ff, L.ffn_up);
        add_mat(p + "ffn_down.weight", (uint64_t) sp.n_ff, (uint64_t) sp.n_embd, L.ffn_down);
    }
    g.write(path);
}


MuseSpec make_p15_muse_spec() {
    MuseSpec sp;
    sp.arch = "muse-glimmer";
    sp.n_layer = 4;
    sp.swa_pattern = {1, 0, 1, 0};  // 2 SWA + 2 Global
    sp.n_embd = 256;
    sp.n_ff = 512;
    sp.n_head = 32;
    sp.n_kv = 2;
    sp.head_dim = 128;              // exact Muse G=16, D=128 geometry
    sp.n_rot = 128;
    sp.n_vocab = 64;
    sp.window = 32;
    return sp;
}

std::vector<double> CpuRef::rms_norm(const std::vector<double>& x, const std::vector<float>* w, double eps) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / (double) x.size() + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * (w ? (double) (*w)[i] : 1.0);
    return y;
}

std::vector<double> CpuRef::matvec(const std::vector<float>& W, int n_in, int n_out, const std::vector<double>& x) {
    std::vector<double> y((size_t) n_out, 0.0);
    for (int o = 0; o < n_out; ++o) {
        double s = 0.0;
        const float* row = W.data() + (size_t) o * (size_t) n_in;
        for (int i = 0; i < n_in; ++i) s += (double) row[i] * x[(size_t) i];
        y[(size_t) o] = s;
    }
    return y;
}

void CpuRef::head_norm_and_rope(std::vector<double>& v, int n_heads, int dim, const std::vector<float>& wn,
                               bool apply_rope, int n_rot, double freq_base, int pos, double eps) {
    const double theta_scale = std::pow(freq_base, -2.0 / (double) n_rot);
    for (int h = 0; h < n_heads; ++h) {
        double* p = v.data() + (size_t) h * (size_t) dim;
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += p[i] * p[i];
        const double inv = 1.0 / std::sqrt(ss / (double) dim + eps);
        for (int i = 0; i < dim; ++i) p[i] = p[i] * inv * (double) wn[(size_t) i];
        if (apply_rope) {
            // Adjacent-pair NORM RoPE: (2j, 2j+1)
            for (int j = 0; j < n_rot / 2; ++j) {
                const double theta = (double) pos * std::pow(theta_scale, (double) j);
                const double c = std::cos(theta), s = std::sin(theta);
                const double x0 = p[2 * j], x1 = p[2 * j + 1];
                p[2 * j] = x0 * c - x1 * s;
                p[2 * j + 1] = x0 * s + x1 * c;
            }
        }
    }
}

std::vector<std::vector<double>> CpuRef::run(const MuseWeights& w, const std::vector<int32_t>& tokens,
                                             const Image* img) {
    const MuseSpec& sp = w.sp;
    const int T = (int) tokens.size();
    const int q_dim = sp.n_head * sp.head_dim;
    const int kv_dim = sp.n_kv * sp.head_dim;
    const int gqa = sp.n_head / sp.n_kv;
    const double attn_scale = 1.0 / std::sqrt((double) sp.head_dim);

    std::vector<std::vector<double>> hidden((size_t) T, std::vector<double>((size_t) sp.n_embd));
    for (int t = 0; t < T; ++t) {
        const bool is_img = (img != nullptr && img->rows != nullptr && t >= img->at && t < img->at + img->n);
        const float* emb = is_img
                               ? (img->rows + (size_t) (t - img->at) * (size_t) sp.n_embd)
                               : (w.tok_embd.data() + (size_t) tokens[(size_t) t] * (size_t) sp.n_embd);
        std::vector<double> r((size_t) sp.n_embd);
        for (int i = 0; i < sp.n_embd; ++i) r[(size_t) i] = (double) emb[i];
        hidden[(size_t) t] = rms_norm(r, nullptr, sp.rms_eps);
    }

    for (int il = 0; il < sp.n_layer; ++il) {
        const auto& L = w.layers[(size_t) il];
        const bool is_swa = sp.swa_pattern[(size_t) il] != 0;
        std::vector<std::vector<double>> K((size_t) T), V((size_t) T), Q((size_t) T), G((size_t) T);
        for (int t = 0; t < T; ++t) {
            auto xn = rms_norm(hidden[(size_t) t], &L.attn_norm, sp.rms_eps);
            Q[(size_t) t] = matvec(L.wq, sp.n_embd, q_dim, xn);
            K[(size_t) t] = matvec(L.wk, sp.n_embd, kv_dim, xn);
            V[(size_t) t] = matvec(L.wv, sp.n_embd, kv_dim, xn);
            G[(size_t) t] = matvec(L.wgate, sp.n_embd, q_dim, xn);
            head_norm_and_rope(Q[(size_t) t], sp.n_head, sp.head_dim, L.q_norm, is_swa, sp.n_rot, sp.freq_base, t,
                               sp.rms_eps);
            head_norm_and_rope(K[(size_t) t], sp.n_kv, sp.head_dim, L.k_norm, is_swa, sp.n_rot, sp.freq_base, t,
                               sp.rms_eps);
        }

        for (int t = 0; t < T; ++t) {
            const int lo = is_swa ? std::max(0, t - sp.window + 1) : 0;
            std::vector<double> att((size_t) q_dim, 0.0);
            for (int h = 0; h < sp.n_head; ++h) {
                const int kh = h / gqa;
                std::vector<double> sc((size_t) (t - lo + 1));
                double mx = -std::numeric_limits<double>::infinity();
                for (int p = lo; p <= t; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < sp.head_dim; ++d) {
                        dot += Q[(size_t) t][(size_t) h * sp.head_dim + d] *
                               K[(size_t) p][(size_t) kh * sp.head_dim + d];
                    }
                    dot *= attn_scale;
                    sc[(size_t) (p - lo)] = dot;
                    mx = std::max(mx, dot);
                }
                double sum = 0.0;
                for (double& v : sc) {
                    v = std::exp(v - mx);
                    sum += v;
                }
                for (int d = 0; d < sp.head_dim; ++d) {
                    double acc = 0.0;
                    for (int p = lo; p <= t; ++p) {
                        acc += (sc[(size_t) (p - lo)] / sum) * V[(size_t) p][(size_t) kh * sp.head_dim + d];
                    }
                    att[(size_t) h * sp.head_dim + d] = acc;
                }
            }
            for (int i = 0; i < q_dim; ++i) {
                att[(size_t) i] *= 1.0 / (1.0 + std::exp(-G[(size_t) t][(size_t) i]));
            }
            auto ao = matvec(L.wo, q_dim, sp.n_embd, att);
            auto pa = rms_norm(ao, &L.post_attn, sp.post_norm_eps);
            for (int i = 0; i < sp.n_embd; ++i) hidden[(size_t) t][(size_t) i] += pa[(size_t) i];

            auto fn = rms_norm(hidden[(size_t) t], &L.ffn_norm, sp.rms_eps);
            auto fg = matvec(L.ffn_gate, sp.n_embd, sp.n_ff, fn);
            auto fu = matvec(L.ffn_up, sp.n_embd, sp.n_ff, fn);
            std::vector<double> sw((size_t) sp.n_ff);
            for (int i = 0; i < sp.n_ff; ++i) {
                const double gv = fg[(size_t) i];
                sw[(size_t) i] = (gv / (1.0 + std::exp(-gv))) * fu[(size_t) i];
            }
            auto fo = matvec(L.ffn_down, sp.n_ff, sp.n_embd, sw);
            auto pf = rms_norm(fo, &L.post_ffn, sp.post_norm_eps);
            for (int i = 0; i < sp.n_embd; ++i) hidden[(size_t) t][(size_t) i] += pf[(size_t) i];
        }
    }

    std::vector<std::vector<double>> logits((size_t) T);
    for (int t = 0; t < T; ++t) {
        auto hn = rms_norm(hidden[(size_t) t], &w.out_norm, sp.rms_eps);
        auto lg = matvec(w.output, sp.n_embd, sp.n_vocab, hn);
        for (double& v : lg) {
            v *= (double) sp.logit_scale;
            if (sp.softcap > 0.f) v = (double) sp.softcap * std::tanh(v / (double) sp.softcap);
        }
        logits[(size_t) t] = std::move(lg);
    }
    return logits;
}

float max_abs_diff(const std::vector<float>& got, const std::vector<double>& ref) {
    CHECK(got.size() == ref.size(), "logit size mismatch");
    float m = 0.f;
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]), "non-finite logit");
        m = std::max(m, (float) std::fabs((double) got[i] - ref[i]));
    }
    return m;
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size(), "f32 logit size mismatch");
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

int32_t argmax_of(const std::vector<float>& v) {
    int32_t best = 0;
    for (int32_t i = 1; i < (int32_t) v.size(); ++i) {
        if (v[(size_t) i] > v[(size_t) best]) best = i;
    }
    return best;
}

std::vector<float> read_logits(Engine& e) {
    const float* p = e.logits();
    CHECK(p != nullptr, "engine logits() returned null");
    return std::vector<float>(p, p + e.n_vocab());
}

std::vector<float> read_logits_of(Engine& e, int i) {
    const float* p = e.logits_of(i);
    CHECK(p != nullptr, "engine logits_of() returned null");
    return std::vector<float>(p, p + e.n_vocab());
}

void read_chunked(Engine& e, const int32_t* toks, int n) {
    int off = 0;
    while (off < n) {
        const int take = std::min(n - off, std::max(1, e.max_read()));
        e.read(toks + off, take);
        off += take;
    }
    e.end_read();
}

// Minimal safetensors writer for synthetic DFlash2 drafter test.
void write_safetensors_bf16(const std::string& path,
                            const std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<uint16_t>>>& ts) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const auto& [name, shape, data] = ts[i];
        const uint64_t bytes = (uint64_t) data.size() * sizeof(uint16_t);
        if (i) hdr << ",";
        hdr << "\"" << name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < shape.size(); ++j) hdr << (j ? "," : "") << shape[j];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    std::string h = hdr.str();
    while (h.size() % 8 != 0) h.push_back(' ');
    const uint64_t hlen = (uint64_t) h.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    CHECK((bool) out, "cannot open safetensors output");
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(h.data(), (std::streamsize) h.size());
    for (const auto& [name, shape, data] : ts) {
        (void) name;
        (void) shape;
        out.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) (data.size() * sizeof(uint16_t)));
    }
    out.flush();
    CHECK((bool) out, "failed writing safetensors");
}

void build_synthetic_df2_dir(const std::string& dir, int n_embd, int n_vocab, int block_size,
                             const std::vector<int>& taps, uint32_t seed,
                             std::unordered_map<std::string, std::vector<double>>* ref_weights,
                             int num_heads, int num_kv_heads, int inter, int grp,
                             int sliding_window) {
    fs::create_directories(fs::path(dir));
    const int L = 1;
    const int NH = num_heads;
    const int NKV = num_kv_heads;
    const int HD = 128;
    const int I = inter;
    const int ks = 2;
    const int rank = 256;
    const int topk = 16;
    const int HQ = NH * HD;
    const int KV = NKV * HD;
    const int TAP_N = (int) taps.size() * n_embd;
    const int DYN_R = 2 * ks * (n_embd / grp);

    std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<uint16_t>>> tensors;
    uint32_t s = seed;
    auto make_w = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.f) {
        int64_t nel = 1;
        for (int64_t d : shape) nel *= d;
        auto vals = make_weights((size_t) nel, s++, scale, bias);
        std::vector<uint16_t> bf((size_t) nel);
        for (int64_t i = 0; i < nel; ++i) bf[(size_t) i] = bf16_of(vals[(size_t) i]);
        if (ref_weights) {
            std::vector<double> dv((size_t) nel);
            for (int64_t i = 0; i < nel; ++i) {
                uint32_t u = uint32_t(bf[(size_t) i]) << 16;
                float f = 0.f;
                std::memcpy(&f, &u, sizeof(f));
                dv[(size_t) i] = (double) f;
            }
            (*ref_weights)[name] = std::move(dv);
        }
        tensors.emplace_back(name, std::move(shape), std::move(bf));
    };

    make_w("fc.weight", {n_embd, TAP_N}, 0.04f);
    make_w("hidden_norm.weight", {n_embd}, 0.1f, 1.0f);
    make_w("norm.weight", {n_embd}, 0.1f, 1.0f);
    make_w("candidate_selector.hidden_projection.weight", {rank, n_embd}, 0.04f);
    make_w("candidate_selector.predecessor_codebook", {n_vocab, rank}, 0.1f);
    make_w("candidate_selector.successor_codebook", {n_vocab, rank}, 0.1f);

    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        make_w(p + "input_layernorm.weight", {n_embd}, 0.1f, 1.0f);
        make_w(p + "post_attention_layernorm.weight", {n_embd}, 0.1f, 1.0f);
        make_w(p + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
        make_w(p + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
        make_w(p + "attention_conv.base_kernel", {4, n_embd}, 0.15f);
        make_w(p + "mlp_conv.base_kernel", {4, n_embd}, 0.15f);
        make_w(p + "attention_conv.kernel_projection.weight", {DYN_R, n_embd}, 0.03f);
        make_w(p + "mlp_conv.kernel_projection.weight", {DYN_R, n_embd}, 0.03f);
        make_w(p + "self_attn.q_proj.weight", {HQ, n_embd}, 0.04f);
        make_w(p + "self_attn.k_proj.weight", {KV, n_embd}, 0.04f);
        make_w(p + "self_attn.v_proj.weight", {KV, n_embd}, 0.04f);
        make_w(p + "self_attn.o_proj.weight", {n_embd, HQ}, 0.04f);
        make_w(p + "mlp.gate_proj.weight", {I, n_embd}, 0.04f);
        make_w(p + "mlp.up_proj.weight", {I, n_embd}, 0.04f);
        make_w(p + "mlp.down_proj.weight", {n_embd, I}, 0.04f);
    }
    write_safetensors_bf16(join_path(dir, "model.safetensors"), tensors);

    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
        << "  \"model_type\": \"qwen3\",\n"
        << "  \"hidden_size\": " << n_embd << ",\n"
        << "  \"num_hidden_layers\": " << L << ",\n"
        << "  \"num_attention_heads\": " << NH << ",\n"
        << "  \"num_key_value_heads\": " << NKV << ",\n"
        << "  \"head_dim\": " << HD << ",\n"
        << "  \"intermediate_size\": " << I << ",\n"
        << "  \"vocab_size\": " << n_vocab << ",\n"
        << "  \"block_size\": " << block_size << ",\n"
        << "  \"use_sliding_window\": true,\n"
        << "  \"sliding_window\": " << sliding_window << ",\n"
        << "  \"is_causal\": false,\n"
        << "  \"rope_theta\": 500000,\n"
        << "  \"rms_norm_eps\": 1e-5,\n"
        << "  \"dflash_config\": {\n"
        << "    \"block_size\": " << block_size << ",\n"
        << "    \"mask_token_id\": 0,\n"
        << "    \"conv_kernel_size\": " << ks << ",\n"
        << "    \"conv_group_size\": " << grp << ",\n"
        << "    \"selector_rank\": " << rank << ",\n"
        << "    \"selector_top_k\": " << topk << ",\n"
        << "    \"target_layer_ids\": [";
    for (size_t i = 0; i < taps.size(); ++i) cfg << (i ? ", " : "") << taps[i];
    cfg << "]\n"
        << "  }\n"
        << "}\n";
    std::ofstream cf(fs::path(dir) / "config.json", std::ios::binary | std::ios::trunc);
    cf << cfg.str();
    cf.flush();
    CHECK((bool) cf, "failed writing config.json");
}

// Pure FP64 CPU reference for 1-layer DFlash2 drafter (block_size=16, H=3584 > 3072, NeoX RoPE, sliding window).
std::vector<double> df2_wide_cpu_ref_final_hidden(
    const std::unordered_map<std::string, std::vector<double>>& w,
    int H, int I, int NH, int NKV, int B, int grp, int win, double theta, double eps,
    const std::vector<float>& ctx_taps, int n_ctx, int pos0,
    const std::vector<float>& emb_anchor, const std::vector<float>& emb_mask) {
    constexpr int HD = 128;
    const int HQ = NH * HD;
    const int KV = NKV * HD;
    const int TAP_N = (int) (ctx_taps.size() / (size_t) n_ctx);
    const int groups = H / grp;
    const int dyn_stride = 4 * groups;
    const int dyn_half = 2 * groups;

    auto rms = [&](const double* x, const double* g, double* y, int rows, int d) {
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int c = 0; c < d; ++c) ss += x[(size_t) r * d + c] * x[(size_t) r * d + c];
            const double sc = 1.0 / std::sqrt(ss / (double) d + eps);
            for (int c = 0; c < d; ++c) y[(size_t) r * d + c] = x[(size_t) r * d + c] * sc * g[c];
        }
    };
    auto mm = [&](const double* x, const std::vector<double>& W, double* y, int rows, int n_in, int n_out) {
        for (int r = 0; r < rows; ++r) {
            const double* xr = x + (size_t) r * n_in;
            double* yr = y + (size_t) r * n_out;
            for (int o = 0; o < n_out; ++o) {
                const double* wr = W.data() + (size_t) o * n_in;
                double acc = 0.0;
                for (int k = 0; k < n_in; ++k) acc += xr[k] * wr[k];
                yr[o] = acc;
            }
        }
    };
    auto norm_rope_neox = [&](const double* in, const double* g, double* out, int rows, int heads, int p0) {
        for (int r = 0; r < rows; ++r) {
            const int pos = p0 + r;
            for (int h = 0; h < heads; ++h) {
                const double* x = in + ((size_t) r * heads + h) * HD;
                double* y = out + ((size_t) r * heads + h) * HD;
                double ss = 0.0;
                for (int d = 0; d < HD; ++d) ss += x[d] * x[d];
                const double sc = 1.0 / std::sqrt(ss / (double) HD + eps);
                double tmp[HD];
                for (int d = 0; d < HD; ++d) tmp[d] = x[d] * sc * g[d];
                for (int i = 0; i < 64; ++i) {
                    const double ang = (double) pos * std::pow(theta, -(double) (2 * i) / (double) HD);
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    y[i] = tmp[i] * cs - tmp[i + 64] * sn;
                    y[i + 64] = tmp[i + 64] * cs + tmp[i] * sn;
                }
            }
        }
    };

    // Context KV
    std::vector<double> taps_d(ctx_taps.begin(), ctx_taps.end());
    std::vector<double> fcy((size_t) n_ctx * H), hctx((size_t) n_ctx * H);
    std::vector<double> kc((size_t) n_ctx * KV), kn((size_t) n_ctx * KV), vc((size_t) n_ctx * KV);
    mm(taps_d.data(), w.at("fc.weight"), fcy.data(), n_ctx, TAP_N, H);
    rms(fcy.data(), w.at("hidden_norm.weight").data(), hctx.data(), n_ctx, H);
    mm(hctx.data(), w.at("layers.0.self_attn.k_proj.weight"), kc.data(), n_ctx, H, KV);
    mm(hctx.data(), w.at("layers.0.self_attn.v_proj.weight"), vc.data(), n_ctx, H, KV);
    norm_rope_neox(kc.data(), w.at("layers.0.self_attn.k_norm.weight").data(), kn.data(), n_ctx, NKV, pos0);

    // Block forward
    const int s = pos0 + n_ctx;
    std::vector<double> h((size_t) B * H), xn((size_t) B * H), xc((size_t) B * H), dyn((size_t) B * dyn_stride);
    for (int c = 0; c < H; ++c) h[(size_t) c] = (double) emb_anchor[(size_t) c];
    for (int b = 1; b < B; ++b) {
        for (int c = 0; c < H; ++c) h[(size_t) b * H + c] = (double) emb_mask[(size_t) c];
    }
    rms(h.data(), w.at("layers.0.input_layernorm.weight").data(), xn.data(), B, H);

    // Attention conv prepare
    mm(xn.data(), w.at("layers.0.attention_conv.kernel_projection.weight"), dyn.data(), B, H, dyn_stride);
    const auto& acb = w.at("layers.0.attention_conv.base_kernel");
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const double k = acb[(size_t) o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / grp];
                acc += k * xn[(size_t) (b - o) * H + c];
            }
            xc[(size_t) b * H + c] = acc;
        }
    }

    // Q/K/V + RoPE
    std::vector<double> q((size_t) B * HQ), k((size_t) B * KV), v((size_t) B * KV);
    std::vector<double> qn((size_t) B * HQ), kblk((size_t) B * KV);
    mm(xc.data(), w.at("layers.0.self_attn.q_proj.weight"), q.data(), B, H, HQ);
    mm(xc.data(), w.at("layers.0.self_attn.k_proj.weight"), k.data(), B, H, KV);
    mm(xc.data(), w.at("layers.0.self_attn.v_proj.weight"), v.data(), B, H, KV);
    norm_rope_neox(q.data(), w.at("layers.0.self_attn.q_norm.weight").data(), qn.data(), B, NH, s);
    norm_rope_neox(k.data(), w.at("layers.0.self_attn.k_norm.weight").data(), kblk.data(), B, NKV, s);

    // Non-causal GQA attention over ctx [pos0..s-1] + kblk [0..B-1]
    std::vector<double> ao((size_t) B * HQ, 0.0);
    const int gqa = NH / NKV;
    const double scale = 1.0 / std::sqrt((double) HD);
    for (int b = 0; b < B; ++b) {
        for (int qh = 0; qh < NH; ++qh) {
            const int kvh = qh / gqa;
            const double* qv = qn.data() + ((size_t) b * NH + qh) * HD;
            std::vector<double> scores;
            std::vector<const double*> vptrs;
            for (int ci = 0; ci < n_ctx; ++ci) {
                const int p = pos0 + ci;
                if (win > 0 && p <= s + b - win) continue;
                const double* kv = kn.data() + ((size_t) ci * NKV + kvh) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += qv[d] * kv[d];
                scores.push_back(dot * scale);
                vptrs.push_back(vc.data() + ((size_t) ci * NKV + kvh) * HD);
            }
            for (int bi = 0; bi < B; ++bi) {
                const double* kv = kblk.data() + ((size_t) bi * NKV + kvh) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += qv[d] * kv[d];
                scores.push_back(dot * scale);
                vptrs.push_back(v.data() + ((size_t) bi * NKV + kvh) * HD);
            }
            double mx = -std::numeric_limits<double>::infinity();
            for (double sc : scores) mx = std::max(mx, sc);
            double denom = 0.0;
            std::vector<double> probs(scores.size());
            for (size_t i = 0; i < scores.size(); ++i) {
                probs[i] = std::exp(scores[i] - mx);
                denom += probs[i];
            }
            double* out_h = ao.data() + ((size_t) b * NH + qh) * HD;
            for (size_t i = 0; i < scores.size(); ++i) {
                const double p = probs[i] / denom;
                for (int d = 0; d < HD; ++d) out_h[d] += p * vptrs[i][d];
            }
        }
    }

    // o_proj + attn_conv finish + residual + post_attn_norm
    std::vector<double> o_out((size_t) B * H);
    mm(ao.data(), w.at("layers.0.self_attn.o_proj.weight"), o_out.data(), B, HQ, H);
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const double k = acb[(size_t) (2 + o) * H + c] +
                                 dyn[(size_t) b * dyn_stride + dyn_half + o * groups + c / grp];
                acc += k * o_out[(size_t) (b - o) * H + c];
            }
            h[(size_t) b * H + c] += acc;
        }
    }
    rms(h.data(), w.at("layers.0.post_attention_layernorm.weight").data(), xn.data(), B, H);

    // MLP conv prepare + SwiGLU + MLP conv finish + residual + final norm
    mm(xn.data(), w.at("layers.0.mlp_conv.kernel_projection.weight"), dyn.data(), B, H, dyn_stride);
    const auto& mcb = w.at("layers.0.mlp_conv.base_kernel");
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const double k = mcb[(size_t) o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / grp];
                acc += k * xn[(size_t) (b - o) * H + c];
            }
            xc[(size_t) b * H + c] = acc;
        }
    }
    std::vector<double> gate((size_t) B * I), up((size_t) B * I), swi((size_t) B * I), mlp((size_t) B * H);
    mm(xc.data(), w.at("layers.0.mlp.gate_proj.weight"), gate.data(), B, H, I);
    mm(xc.data(), w.at("layers.0.mlp.up_proj.weight"), up.data(), B, H, I);
    for (size_t i = 0; i < swi.size(); ++i) swi[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
    mm(swi.data(), w.at("layers.0.mlp.down_proj.weight"), mlp.data(), B, I, H);
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const double k = mcb[(size_t) (2 + o) * H + c] +
                                 dyn[(size_t) b * dyn_stride + dyn_half + o * groups + c / grp];
                acc += k * mlp[(size_t) (b - o) * H + c];
            }
            h[(size_t) b * H + c] += acc;
        }
    }
    std::vector<double> fn((size_t) B * H);
    rms(h.data(), w.at("norm.weight").data(), fn.data(), B, H);
    return fn;
}

std::vector<uint8_t> make_kquant_bytes(int type, int n_rows, int n_in, uint32_t seed) {
    uint32_t s = seed;
    auto nxt = [&]() -> uint8_t {
        s = s * 1664525u + 1013904223u;
        return (uint8_t) (s >> 24);
    };
    if (type == 8) {
        const size_t nb = (size_t) (n_in / 32);
        std::vector<uint8_t> buf((size_t) n_rows * nb * 34u, 0u);
        const uint16_t d_bits = 0x1800u;  // 2^-9
        for (int r = 0; r < n_rows; ++r) {
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * nb + b) * 34u;
                std::memcpy(p, &d_bits, 2);
                for (int i = 2; i < 34; ++i) p[i] = nxt();
            }
        }
        return buf;
    }
    const size_t nsb = (size_t) (n_in / 256);
    const size_t blk_sz = (type == 12) ? 144u : (type == 13 ? 176u : 210u);
    std::vector<uint8_t> buf((size_t) n_rows * nsb * blk_sz, 0u);
    const uint16_t d_bits = (type == 13) ? 0x0C00u : 0x1000u;  // 2^-12 (Q5_K) or 2^-11 (Q4_K/Q6_K)
    const uint16_t dmin_bits = 0x1C00u;                        // 2^-8 = 8*d (Q4_K) = 16*d (Q5_K) -> zero-centered
    for (int r = 0; r < n_rows; ++r) {
        for (size_t sb = 0; sb < nsb; ++sb) {
            uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * blk_sz;
            if (type == 12 || type == 13) {
                std::memcpy(p, &d_bits, 2);
                std::memcpy(p + 2, &dmin_bits, 2);
                for (size_t i = 4; i < blk_sz; ++i) p[i] = nxt();
            } else {
                for (int i = 0; i < 192; ++i) p[i] = nxt();
                for (int i = 192; i < 208; ++i) p[i] = (uint8_t) ((int8_t) ((int) (nxt() & 31) - 16));
                std::memcpy(p + 208, &d_bits, 2);
            }
        }
    }
    return buf;
}

float f16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    if (exp == 0) {
        if (frac == 0) return 0.f;
        return std::ldexp((float) frac, -24) * (sign ? -1.f : 1.f);
    }
    if (exp == 31) return 0.f;
    const uint32_t bits = sign | ((exp + 112u) << 23) | (frac << 13);
    float out = 0.f;
    std::memcpy(&out, &bits, 4);
    return out;
}

void dequant_row_cpu(int type, const uint8_t* base, int row, int n_in, std::vector<float>& out) {
    out.resize((size_t) n_in);
    if (type == 0) {
        std::memcpy(out.data(), base + (size_t) row * (size_t) n_in * 4u, (size_t) n_in * 4u);
        return;
    }
    const int nsb = n_in / 256;
    if (type == 12) {
        const uint8_t* rp = base + (size_t) row * (size_t) nsb * 144u;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rp + (size_t) sb * 144u;
            uint16_t db = 0, dmb = 0;
            std::memcpy(&db, blk, 2);
            std::memcpy(&dmb, blk + 2, 2);
            const float d = f16_to_f32_cpu(db), dmin = f16_to_f32_cpu(dmb);
            const uint8_t* sc = blk + 4;
            for (int sub = 0; sub < 8; ++sub) {
                uint8_t s0, m0;
                if (sub < 4) {
                    s0 = sc[sub] & 63u;
                    m0 = sc[sub + 4] & 63u;
                } else {
                    s0 = (sc[sub + 4] & 0x0Fu) | ((sc[sub - 4] >> 6) << 4);
                    m0 = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
                }
                const uint8_t* qs = blk + 16 + 32 * (sub >> 1);
                const int sh = (sub & 1) ? 4 : 0;
                for (int l = 0; l < 32; ++l) {
                    out[(size_t) sb * 256 + (size_t) sub * 32 + (size_t) l] =
                        d * (float) s0 * (float) ((qs[l] >> sh) & 15) - dmin * (float) m0;
                }
            }
        }
    } else if (type == 13) {
        const uint8_t* rp = base + (size_t) row * (size_t) nsb * 176u;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rp + (size_t) sb * 176u;
            uint16_t db = 0, dmb = 0;
            std::memcpy(&db, blk, 2);
            std::memcpy(&dmb, blk + 2, 2);
            const float d = f16_to_f32_cpu(db), dmin = f16_to_f32_cpu(dmb);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            for (int sub = 0; sub < 8; ++sub) {
                uint8_t s0, m0;
                if (sub < 4) {
                    s0 = sc[sub] & 63u;
                    m0 = sc[sub + 4] & 63u;
                } else {
                    s0 = (sc[sub + 4] & 0x0Fu) | ((sc[sub - 4] >> 6) << 4);
                    m0 = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
                }
                const uint8_t* ql = blk + 48 + 32 * (sub >> 1);
                const int sh = (sub & 1) ? 4 : 0;
                const uint8_t u = (uint8_t) (1u << sub);
                for (int l = 0; l < 32; ++l) {
                    const int q = ((ql[l] >> sh) & 15) + ((qh[l] & u) ? 16 : 0);
                    out[(size_t) sb * 256 + (size_t) sub * 32 + (size_t) l] =
                        d * (float) s0 * (float) q - dmin * (float) m0;
                }
            }
        }
    } else if (type == 8) {
        const int nb = n_in / 32;
        const uint8_t* rp = base + (size_t) row * (size_t) nb * 34u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = rp + (size_t) b * 34u;
            uint16_t db = 0;
            std::memcpy(&db, blk, 2);
            const float d = f16_to_f32_cpu(db);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int l = 0; l < 32; ++l) {
                out[(size_t) b * 32 + (size_t) l] = d * (float) qs[l];
            }
        }
    } else if (type == 14) {
        const uint8_t* rp = base + (size_t) row * (size_t) nsb * 210u;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rp + (size_t) sb * 210u;
            uint16_t db = 0;
            std::memcpy(&db, blk + 208, 2);
            const float d = f16_to_f32_cpu(db);
            for (int sub = 0; sub < 8; ++sub) {
                const int half = sub >> 2, quad = sub & 3;
                const uint8_t* ql = blk + half * 64 + ((quad & 1) ? 32 : 0);
                const uint8_t* qh = blk + 128 + half * 32;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
                const int lsh = (quad & 2) ? 4 : 0;
                const int hsh = 2 * quad;
                const float d0 = d * (float) sc[2 * quad + 0];
                const float d1 = d * (float) sc[2 * quad + 1];
                for (int l = 0; l < 32; ++l) {
                    const int q = (((ql[l] >> lsh) & 0xF) | (((qh[l] >> hsh) & 3) << 4)) - 32;
                    out[(size_t) sb * 256 + (size_t) sub * 32 + (size_t) l] = (l < 16 ? d0 : d1) * (float) q;
                }
            }
        }
    }
}

WideB16Fixture::WideB16Fixture(const std::string& tmp, bool build_gguf) {
    df2_dir = join_path(tmp, "muse_df2_b16_h3584");
    build_synthetic_df2_dir(df2_dir, H, V, B, taps, 9001u, &ref_w, NH, NKV, I, GRP);

    const int tap_n = (int) taps.size() * H;
    ctx_taps = make_weights((size_t) n_ctx * tap_n, 9101u, 0.25f);
    emb_table = make_weights((size_t) V * H, 9102u, 0.2f);
    head_f32 = make_weights((size_t) V * H, 9103u, 0.05f);

    CHECK(cudaMalloc((void**) &d_head, head_f32.size() * sizeof(float)) == cudaSuccess, "alloc d_head");
    CHECK(cudaMalloc((void**) &d_taps, ctx_taps.size() * sizeof(float)) == cudaSuccess, "alloc d_taps");
    CHECK(h2d_sync(d_head, head_f32.data(), head_f32.size() * sizeof(float)), "copy d_head");
    CHECK(h2d_sync(d_taps, ctx_taps.data(), ctx_taps.size() * sizeof(float)), "copy d_taps");

    prompt = {2, 9, 17, 25, 33, 41, 49, 57, 4, 12, 20, 28};  // 12 > window(8)
    if (build_gguf) {
        MuseSpec sp;
        sp.n_layer = 2;
        sp.n_embd = H;
        sp.n_ff = I;
        sp.n_head = 16;
        sp.n_kv = 2;
        sp.head_dim = 128;
        sp.n_rot = 128;
        sp.n_vocab = V;
        sp.window = 8;
        sp.swa_pattern = {1, 0};  // 1 SWA + 1 Global
        sp.q8_weights = true;
        w = generate_muse_weights(sp, 9201u);
        gguf = join_path(tmp, "muse_wide_h3584.gguf");
        write_muse_gguf(gguf, w);
    }
}

WideB16Fixture::~WideB16Fixture() {
    if (d_head) cudaFree(d_head);
    if (d_taps) cudaFree(d_taps);
}

int run_muse_test_main(const char* suite_name, void (*fn)(const std::string& tmp)) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::fprintf(stderr, "%s: no GPU device available (SKIP 77)\n", suite_name);
        return 77;
    }

    TempDir tmp(suite_name);
    try {
        fn(tmp.path());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "%s FAILED: %s\n", suite_name, ex.what());
        return 1;
    }

    std::printf("%s: ALL PASS\n", suite_name);
    return 0;
}

}  // namespace muse_test
}  // namespace strata::poly

