// metal/src/poly/solo_tree16_presubmit.cpp - Host dispatchers and hardware-tier policy
// for solo Tree16 pure public Metal 4 cross-queue pre-submit kernels.
#include "solo_tree16_presubmit.hpp"

#include "gdn_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "mtl4_backend.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_solo_tree16_presubmit";
constexpr const char* kLibNameV2 = "poly_solo_tree16_presubmit_v2";
constexpr const char* kLibNameV2Bf16 = "poly_solo_tree16_presubmit_v2_bf16";

struct SoloVerifyStageArgs {
    const SoloTree16VerifyReq* req = nullptr;
    const Likeliest* picks = nullptr;
    const TopKRow* topk = nullptr;
    SoloTree16GpuVerOut* out = nullptr;
    int32_t* meta = nullptr;
};
static_assert(sizeof(SoloVerifyStageArgs) == 40);
static_assert(sizeof(TopKRow) == 528, "TopKRow must match SoloTopKRow layout");

struct SoloCompactRowsArgs {
    float* buf = nullptr;
    const SoloTree16CommitPlan* plan = nullptr;
    uint64_t row_floats = 0;
};
static_assert(sizeof(SoloCompactRowsArgs) == 24);

struct SoloGdnCommitArgs {
    const void* layers = nullptr;
    const SoloTree16CommitPlan* plan = nullptr;
    int32_t s_dim = 0;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t state_blocks = 0;
};
static_assert(sizeof(SoloGdnCommitArgs) == 32);

struct SoloPleCommitArgs {
    const float* ro_in = nullptr;
    float* hist = nullptr;
    const SoloTree16CommitPlan* plan = nullptr;
    int32_t channels = 0;
    int32_t hlen = 0;
};
static_assert(sizeof(SoloPleCommitArgs) == 32);

struct SoloKvCompactArgs {
    const void* layers = nullptr;
    const SoloTree16CommitPlan* plan = nullptr;
    int64_t pos = 0;
    uint64_t q8_rs = 0;
    int32_t kv_mode = 0;
    int32_t n_kv = 0;
    int32_t head_dim = 0;
    int32_t pfx_len = 0;
};
static_assert(sizeof(SoloKvCompactArgs) == 48);

struct SoloIdxCommitArgs {
    const float* kraw_src = nullptr;
    const float* w_k_norm = nullptr;
    float* idx_raw_ring = nullptr;
    void* idx_pool = nullptr;
    const SoloTree16CommitPlan* plan = nullptr;
    int64_t pos = 0;
    int64_t turn0 = 0;
    int32_t idx_dim = 0;
    int32_t idx_block = 0;
    int32_t n_rot = 0;
    int32_t pfx_blocks = 0;
    float theta_scale = 0.0f;
    float eps = 0.0f;
};
static_assert(sizeof(SoloIdxCommitArgs) == 80);

struct SoloStageGreedyArgs {
    const SoloTree16StageReq* req = nullptr;
    const void* df2_tree16 = nullptr;
    const int32_t* df2_out_tok = nullptr;
    const float* df2_out_prob = nullptr;
    PolyTreeSpec16* q4_tree16 = nullptr;
    int32_t* q4_tok_ids = nullptr;
    int64_t* q4_at = nullptr;
    int32_t* q4_ple_ctx = nullptr;
    SoloTree16VerifyReq* next_req = nullptr;
    SoloTree16StageOut* stage_out = nullptr;
};
static_assert(sizeof(SoloStageGreedyArgs) == 80);

struct SoloStageResidualArgs {
    const SoloTree16StageReq* req = nullptr;
    const float* hsel = nullptr;
    const float* topval = nullptr;
    const int32_t* toptok = nullptr;
    const void* pred_cb = nullptr;
    const void* succ_cb = nullptr;
    PolyTreeSpec16* q4_tree16 = nullptr;
    int32_t* q4_tok_ids = nullptr;
    int64_t* q4_at = nullptr;
    int32_t* q4_ple_ctx = nullptr;
    SoloTree16VerifyReq* next_req = nullptr;
    SoloTree16StageOut* stage_out = nullptr;
};
static_assert(sizeof(SoloStageResidualArgs) == 96);

inline uint32_t grid_div(size_t n, uint32_t per) noexcept {
    return n > 0 ? static_cast<uint32_t>((n + per - 1u) / per) : 0u;
}

inline void* map_metal_dev_ptr(const void* ptr) {
    if (!ptr) return nullptr;
    void* mapped = nullptr;
    const auto rc = gpu::host_device_pointer_raw(&mapped, const_cast<void*>(ptr));
    if (rc == gpu::kSuccess && mapped != nullptr) return mapped;
    return const_cast<void*>(ptr);
}

const std::string& presubmit_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_SOLO_TREE16_PRESUBMIT_SOURCE);
    return src;
}

const std::string& presubmit_v2_source() {
    static const std::string src = std::string("#define STRATA_SOLO_T16_GDN_COMMIT_V2 1\n") + presubmit_source();
    return src;
}

const std::string& presubmit_v2_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_SOLO_T16_GDN_COMMIT_V2 1\n#define STRATA_GDN_BF16 1\n") + presubmit_source();
    return src;
}

bool solo_tree16_gdn_commit_v2_ready(bool state_bf16) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameV2Bf16 : kLibNameV2;
            const auto& src = bf16 ? presubmit_v2_bf16_source() : presubmit_v2_source();
            const char* kname = bf16 ? "poly_a10_solo_t16_gdn_commit_all_layers_v2_bf16"
                                     : "poly_a10_solo_t16_gdn_commit_all_layers_v2_f32";
            auto* p = metal_detail::pipeline(lib, src.c_str(), kname, err, /*fast_math=*/true);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok_f32 = compile(false);
    return ok_f32;
}

template <class Entry>
struct PresubmitLayerTableCache {
    std::mutex mu;
    void* dev_tbl = nullptr;
    size_t cap = 0;
    const Entry* src = nullptr;
    int n = 0;
    std::vector<Entry> host_copy;
    void* sole_stream = nullptr;
    bool multi_stream = false;
    bool pinned_by_capture = false;
    bool has_host_mapped = false;
    std::vector<void*> retired;
    std::vector<const void*> refs;
    std::vector<gpu::metal::Access> modes;

    ~PresubmitLayerTableCache() {
        if (dev_tbl || !retired.empty()) {
            (void) gpu::device_synchronize();
            if (dev_tbl) (void) gpu::free_device(dev_tbl);
            for (void* p : retired) (void) gpu::free_device(p);
        }
    }

    void invalidate() noexcept {
        host_copy.clear();
        src = nullptr;
        n = 0;
        has_host_mapped = false;
    }

    Entry* prepare_write(int n_layers, void* stream, bool capturing, const char* fn_name) {
        invalidate();
        const size_t need = size_t(n_layers) * sizeof(Entry);
        const size_t alloc_b = std::max<size_t>(need, 64ULL * sizeof(Entry));
        if (!capturing) {
            if (dev_tbl != nullptr || !retired.empty()) {
                if (multi_stream || (dev_tbl != nullptr && sole_stream != stream)) {
                    (void) gpu::device_synchronize();
                } else {
                    (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
                }
            }
            for (void* p : retired) (void) gpu::free_device(p);
            retired.clear();
            if (dev_tbl && (cap < need || pinned_by_capture)) {
                (void) gpu::free_device(dev_tbl);
                dev_tbl = nullptr;
                cap = 0;
                pinned_by_capture = false;
            }
            if (!dev_tbl) {
                void* p = nullptr;
                if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) {
                    throw std::runtime_error(std::string(fn_name) + ": Metal table alloc failed");
                }
                dev_tbl = p;
                cap = alloc_b;
                pinned_by_capture = false;
            }
        } else {
            if (dev_tbl != nullptr) {
                retired.push_back(dev_tbl);
                dev_tbl = nullptr;
                cap = 0;
                pinned_by_capture = false;
            }
            void* p = nullptr;
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) {
                throw std::runtime_error(std::string(fn_name) + ": Metal table alloc failed");
            }
            dev_tbl = p;
            cap = alloc_b;
        }
        sole_stream = stream;
        multi_stream = false;
        auto* dst = static_cast<Entry*>(gpu::host_view(dev_tbl));
        if (!dst) {
            throw std::runtime_error(std::string(fn_name) + ": Metal table has no host_view");
        }
        return dst;
    }

    void note_use(void* stream, bool capturing) noexcept {
        if (capturing) pinned_by_capture = true;
        if (sole_stream != stream) multi_stream = true;
    }
};

bool same_gdn_layers(const std::vector<Q4GdnRoLayer>& a, const Q4GdnRoLayer* b, int n) noexcept {
    if (int(a.size()) != n) return false;
    return std::memcmp(a.data(), b, size_t(n) * sizeof(Q4GdnRoLayer)) == 0;
}

bool same_kv_layers(const std::vector<Q4KvCompactLayer>& a, const Q4KvCompactLayer* b, int n) noexcept {
    if (int(a.size()) != n) return false;
    return std::memcmp(a.data(), b, size_t(n) * sizeof(Q4KvCompactLayer)) == 0;
}

std::atomic<int> g_override_solo_tree16_presubmit{-1};

}  // namespace

void metal_solo_tree16_presubmit_set_override_for_test(int v) noexcept {
    g_override_solo_tree16_presubmit.store(v, std::memory_order_relaxed);
}

bool metal_solo_tree16_presubmit_enabled() noexcept {
    const int ov = g_override_solo_tree16_presubmit.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo()) &&
           metal_detail::metal_autotune_enabled() &&
           !metal_detail::metal_force_m3_enabled() &&
           gpu::metal::mtl4_active();
}

bool solo_tree16_presubmit_ready(bool state_bf16) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const auto& src = presubmit_source();
            const char* gdn_k = bf16 ? "poly_a10_solo_t16_gdn_commit_all_layers_bf16"
                                     : "poly_a10_solo_t16_gdn_commit_all_layers_f32";
            auto* p_ver = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_tree16_verify_and_stage",
                                                 err, /*fast_math=*/false);
            auto* p_cmp = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_compact_rows_f32",
                                                 err, /*fast_math=*/false);
            auto* p_gdn = metal_detail::pipeline(kLibName, src.c_str(), gdn_k, err, /*fast_math=*/false);
            auto* p_ple = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_ple_hist_commit",
                                                 err, /*fast_math=*/false);
            auto* p_kv  = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_kv_compact_all_layers",
                                                 err, /*fast_math=*/false);
            auto* p_if32 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_idx_commit_f32",
                                                  err, /*fast_math=*/false);
            auto* p_if16 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_idx_commit_f16",
                                                  err, /*fast_math=*/false);
            auto* p_sg   = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_stage_next_greedy",
                                                  err, /*fast_math=*/false);
            auto* p_sr_bf = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_stage_next_residual_bf16",
                                                   err, /*fast_math=*/false);
            auto* p_sr_q4 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_solo_t16_stage_next_residual_q4",
                                                   err, /*fast_math=*/false);
            return p_ver != nullptr && gpu::metal::max_threads(p_ver) >= 64u &&
                   p_cmp != nullptr && gpu::metal::max_threads(p_cmp) >= 256u &&
                   p_gdn != nullptr && gpu::metal::max_threads(p_gdn) >= 128u &&
                   p_ple != nullptr && gpu::metal::max_threads(p_ple) >= 256u &&
                   p_kv  != nullptr && gpu::metal::max_threads(p_kv)  >= 256u &&
                   p_if32 != nullptr && gpu::metal::max_threads(p_if32) >= 256u &&
                   p_if16 != nullptr && gpu::metal::max_threads(p_if16) >= 256u &&
                   p_sg   != nullptr && gpu::metal::max_threads(p_sg)   >= 32u &&
                   p_sr_bf != nullptr && gpu::metal::max_threads(p_sr_bf) >= 256u &&
                   p_sr_q4 != nullptr && gpu::metal::max_threads(p_sr_q4) >= 256u;
        } catch (...) {
            return false;
        }
    };
    bool ok = false;
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        ok = ok_bf16;
    } else {
        static const bool ok_f32 = compile(false);
        ok = ok_f32;
    }
    if (ok && metal_gdn_commit_v2_enabled()) {
        (void) solo_tree16_gdn_commit_v2_ready(state_bf16);
    }
    return ok;
}

void poly_a10_solo_tree16_verify_and_stage(const SoloTree16VerifyReq* d_req, const Likeliest* d_picks,
                                           const TopKRow* d_topk, SoloTree16GpuVerOut* d_out, int32_t* d_meta,
                                           int meta_total_ints, int t, void* stream) {
    if (!d_req || !d_out) throw std::invalid_argument("poly_a10_solo_tree16_verify_and_stage: null req/out");
    if (t < 1 || t > 16) throw std::invalid_argument("poly_a10_solo_tree16_verify_and_stage: invalid t");

    SoloVerifyStageArgs a{};
    a.req   = static_cast<const SoloTree16VerifyReq*>(map_metal_dev_ptr(d_req));
    a.picks = static_cast<const Likeliest*>(map_metal_dev_ptr(d_picks));
    a.topk  = static_cast<const TopKRow*>(map_metal_dev_ptr(d_topk));
    a.out   = static_cast<SoloTree16GpuVerOut*>(map_metal_dev_ptr(d_out));
    a.meta  = static_cast<int32_t*>(map_metal_dev_ptr(d_meta));

    const void* refs[5];
    gpu::metal::Access modes[5];
    size_t sizes[5];
    size_t nr = 0;

    refs[nr] = d_req;  modes[nr] = gpu::metal::Access::R; sizes[nr] = sizeof(SoloTree16VerifyReq); ++nr;
    if (d_picks) {
        refs[nr] = d_picks; modes[nr] = gpu::metal::Access::R; sizes[nr] = size_t(t) * sizeof(Likeliest); ++nr;
    }
    if (d_topk) {
        refs[nr] = d_topk;  modes[nr] = gpu::metal::Access::R; sizes[nr] = size_t(t) * sizeof(TopKRow); ++nr;
    }
    refs[nr] = d_out;  modes[nr] = gpu::metal::Access::W; sizes[nr] = sizeof(SoloTree16GpuVerOut); ++nr;
    if (d_meta) {
        refs[nr] = d_meta; modes[nr] = gpu::metal::Access::W;
        sizes[nr] = meta_total_ints > 0 ? size_t(meta_total_ints) * sizeof(int32_t) : 0ULL;
        ++nr;
    }

    metal_detail::dispatch(kLibName, presubmit_source(), "poly_a10_solo_tree16_verify_and_stage",
                           a, stream, {1u, 1u, 1u}, 64u,
                           {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_compact_rows_f32(float* buf, size_t row_floats, const SoloTree16CommitPlan* d_plan,
                                        void* stream) {
    if (!buf || row_floats == 0 || !d_plan) return;
    SoloCompactRowsArgs a{};
    a.buf = static_cast<float*>(map_metal_dev_ptr(buf));
    a.plan = static_cast<const SoloTree16CommitPlan*>(map_metal_dev_ptr(d_plan));
    a.row_floats = uint64_t(row_floats);

    const void* refs[2] = {buf, d_plan};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[2] = {0ULL, sizeof(SoloTree16CommitPlan)};
    metal_detail::dispatch(kLibName, presubmit_source(), "poly_a10_solo_t16_compact_rows_f32",
                           a, stream, {grid_div(row_floats, 256u), 1u, 1u}, 256u,
                           {refs, 2u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers, int s_dim, int v_heads,
                                             int k_heads, const SoloTree16CommitPlan* d_plan, void* stream,
                                             bool state_bf16) {
    if (n_layers <= 0 || !d_layers || !d_plan) return;
    if (s_dim != 128) throw std::invalid_argument("poly_a10_solo_t16_gdn_commit_all_layers: requires s_dim == 128");
    const auto* h_layers = static_cast<const Q4GdnRoLayer*>(gpu::host_view(d_layers));
    if (!h_layers) throw std::runtime_error("poly_a10_solo_t16_gdn_commit_all_layers: d_layers has no Metal host_view");

    static PresubmitLayerTableCache<Q4GdnRoLayer> cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool hit = (!cache.has_host_mapped && cache.src == d_layers && cache.n == n_layers &&
                      cache.dev_tbl != nullptr && same_gdn_layers(cache.host_copy, h_layers, n_layers));
    if (!hit) {
        auto* dst = cache.prepare_write(n_layers, stream, capturing, "poly_a10_solo_t16_gdn_commit_all_layers");
        auto map_f = [&](float* ptr) -> float* {
            void* m = nullptr;
            const auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            if (m != ptr) cache.has_host_mapped = true;
            return static_cast<float*>(m);
        };
        cache.refs.clear();
        cache.modes.clear();
        cache.refs.reserve(2u + size_t(n_layers) * 6u);
        cache.modes.reserve(2u + size_t(n_layers) * 6u);
        cache.refs.push_back(cache.dev_tbl);
        cache.modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].past    = map_f(h_layers[i].past);
            dst[i].state   = map_f(h_layers[i].state);
            dst[i].raw_qkv = map_f(h_layers[i].raw_qkv);
            dst[i].qkv     = map_f(h_layers[i].qkv);
            dst[i].alpha   = map_f(h_layers[i].alpha);
            dst[i].beta    = map_f(h_layers[i].beta);
            cache.refs.push_back(h_layers[i].past);    cache.modes.push_back(gpu::metal::Access::RW);
            cache.refs.push_back(h_layers[i].state);   cache.modes.push_back(gpu::metal::Access::RW);
            cache.refs.push_back(h_layers[i].raw_qkv); cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].qkv);     cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].alpha);   cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].beta);    cache.modes.push_back(gpu::metal::Access::R);
        }
        cache.refs.push_back(d_plan);
        cache.modes.push_back(gpu::metal::Access::R);
        cache.src = d_layers;
        cache.n = n_layers;
        cache.host_copy.assign(h_layers, h_layers + n_layers);
    } else {
        cache.refs.back() = d_plan;
    }
    cache.note_use(stream, capturing);

    bool aligned_v2 = metal_gdn_commit_v2_enabled() && (s_dim == 128) && (k_heads > 0) && (v_heads > 0) &&
                      ((k_heads & 3) == 0) && ((v_heads & 3) == 0) && ((v_heads % k_heads) == 0);
    if (aligned_v2) {
        const auto* dev_tbl_view = static_cast<const Q4GdnRoLayer*>(gpu::host_view(cache.dev_tbl));
        if (!dev_tbl_view) {
            aligned_v2 = false;
        } else {
            for (int i = 0; i < n_layers; ++i) {
                const uintptr_t p16 = uintptr_t(dev_tbl_view[i].past) |
                                      uintptr_t(dev_tbl_view[i].raw_qkv) | uintptr_t(dev_tbl_view[i].qkv);
                const uintptr_t smask = state_bf16 ? 7u : 15u;
                if ((p16 & 15u) != 0u || (uintptr_t(dev_tbl_view[i].state) & smask) != 0u) {
                    aligned_v2 = false;
                    break;
                }
            }
        }
    }
    if (aligned_v2 && solo_tree16_gdn_commit_v2_ready(state_bf16)) {
        const int state_blocks_v2 = v_heads * 8;
        const int conv_heads = 2 * k_heads + v_heads;
        const int conv_blocks_v2 = (conv_heads + 3) / 4;
        SoloGdnCommitArgs a{};
        a.layers = cache.dev_tbl;
        a.plan = static_cast<const SoloTree16CommitPlan*>(map_metal_dev_ptr(d_plan));
        a.s_dim = s_dim;
        a.v_heads = v_heads;
        a.k_heads = k_heads;
        a.state_blocks = state_blocks_v2;
        const char* lib = state_bf16 ? kLibNameV2Bf16 : kLibNameV2;
        const auto& src = state_bf16 ? presubmit_v2_bf16_source() : presubmit_v2_source();
        const char* kname = state_bf16 ? "poly_a10_solo_t16_gdn_commit_all_layers_v2_bf16"
                                       : "poly_a10_solo_t16_gdn_commit_all_layers_v2_f32";
        metal_detail::dispatch(lib, src, kname, a, stream,
                               {uint32_t(state_blocks_v2 + conv_blocks_v2), uint32_t(n_layers), 1u}, 128u,
                               {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr},
                               0u, /*fast_math=*/true);
        return;
    }

    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    SoloGdnCommitArgs a{};
    a.layers = cache.dev_tbl;
    a.plan = static_cast<const SoloTree16CommitPlan*>(map_metal_dev_ptr(d_plan));
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.state_blocks = state_blocks;

    const char* kname = state_bf16 ? "poly_a10_solo_t16_gdn_commit_all_layers_bf16"
                                   : "poly_a10_solo_t16_gdn_commit_all_layers_f32";
    metal_detail::dispatch(kLibName, presubmit_source(), kname, a, stream,
                           {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), 1u}, 128u,
                           {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr},
                           0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                                       const SoloTree16CommitPlan* d_plan, void* stream) {
    if (!ro_in || !hist || !d_plan || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("poly_a10_solo_t16_ple_hist_commit: hist_len must be 1..16");

    SoloPleCommitArgs a{};
    a.ro_in = static_cast<const float*>(map_metal_dev_ptr(ro_in));
    a.hist = static_cast<float*>(map_metal_dev_ptr(hist));
    a.plan = static_cast<const SoloTree16CommitPlan*>(map_metal_dev_ptr(d_plan));
    a.channels = channels;
    a.hlen = hlen;

    const void* refs[3] = {ro_in, hist, d_plan};
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[3] = {0ULL, 4ULL * size_t(channels) * size_t(hlen), sizeof(SoloTree16CommitPlan)};
    metal_detail::dispatch(kLibName, presubmit_source(), "poly_a10_solo_t16_ple_hist_commit",
                           a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
                           {refs, 3u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                                             int n_kv, int head_dim, size_t q8_rs, int64_t pos0,
                                             const SoloTree16CommitPlan* d_plan, void* stream,
                                             int64_t pfx_len) {
    if (n_layers <= 0 || !d_layers || !d_plan) return;
    if (pfx_len < 0) throw std::invalid_argument("poly_a10_solo_t16_kv_compact_all_layers: negative pfx_len");
    if (pfx_len > 0 && pos0 < pfx_len) return;
    const auto* hl = static_cast<const Q4KvCompactLayer*>(gpu::host_view(d_layers));
    if (!hl) throw std::runtime_error("poly_a10_solo_t16_kv_compact_all_layers: d_layers has no Metal host_view");

    static PresubmitLayerTableCache<Q4KvCompactLayer> cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool hit = (!cache.has_host_mapped && cache.src == d_layers && cache.n == n_layers &&
                      cache.dev_tbl != nullptr && same_kv_layers(cache.host_copy, hl, n_layers));
    if (!hit) {
        auto* dst = cache.prepare_write(n_layers, stream, capturing, "poly_a10_solo_t16_kv_compact_all_layers");
        auto map_p = [&](void* ptr) -> void* {
            if (!ptr) return nullptr;
            void* m = nullptr;
            const auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            if (m != ptr) cache.has_host_mapped = true;
            return m;
        };
        cache.refs.clear();
        cache.modes.clear();
        cache.refs.reserve(2u + size_t(n_layers) * 6u);
        cache.modes.reserve(2u + size_t(n_layers) * 6u);
        cache.refs.push_back(cache.dev_tbl);
        cache.modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].k_primary = map_p(hl[i].k_primary);
            dst[i].v_primary = map_p(hl[i].v_primary);
            dst[i].k_aux     = map_p(hl[i].k_aux);
            dst[i].v_aux     = map_p(hl[i].v_aux);
            dst[i].k_q4      = map_p(hl[i].k_q4);
            dst[i].v_q4      = map_p(hl[i].v_q4);
            for (void* raw : {hl[i].k_primary, hl[i].v_primary, hl[i].k_aux, hl[i].v_aux, hl[i].k_q4, hl[i].v_q4}) {
                if (raw) {
                    cache.refs.push_back(raw);
                    cache.modes.push_back(gpu::metal::Access::RW);
                }
            }
        }
        cache.refs.push_back(d_plan);
        cache.modes.push_back(gpu::metal::Access::R);
        cache.src = d_layers;
        cache.n = n_layers;
        cache.host_copy.assign(hl, hl + n_layers);
    } else {
        cache.refs.back() = d_plan;
    }
    cache.note_use(stream, capturing);

    const size_t elems = size_t(n_kv) * size_t(head_dim);
    SoloKvCompactArgs a{};
    a.layers = cache.dev_tbl;
    a.plan = static_cast<const SoloTree16CommitPlan*>(map_metal_dev_ptr(d_plan));
    a.pos = pos0;
    a.q8_rs = uint64_t(q8_rs);
    a.kv_mode = kv_mode;
    a.n_kv = n_kv;
    a.head_dim = head_dim;
    a.pfx_len = int32_t(pfx_len);

    metal_detail::dispatch(kLibName, presubmit_source(), "poly_a10_solo_t16_kv_compact_all_layers",
                           a, stream, {grid_div(elems, 256u), uint32_t(n_layers), 1u}, 256u,
                           {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr},
                           0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_idx_commit(const float* ro_kraw_src, const float* w_k_norm, float* idx_raw_ring,
                                  void* idx_pool, bool pool_f16, int idx_dim, int idx_block, int n_rot,
                                  float theta_scale, float eps, int64_t pos0, int64_t turn0,
                                  const SoloTree16CommitPlan* d_plan, void* stream, int32_t pfx_blocks) {
    if (!ro_kraw_src || !w_k_norm || !idx_raw_ring || !idx_pool || !d_plan)
        throw std::invalid_argument("poly_a10_solo_t16_idx_commit: null buffer");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim & 31) != 0)
        throw std::invalid_argument("poly_a10_solo_t16_idx_commit: idx_dim must be a multiple of 32 up to 256");
    if (idx_block <= 0 || pos0 < 0 || pfx_blocks < 0)
        throw std::invalid_argument("poly_a10_solo_t16_idx_commit: invalid idx_block/pos0/pfx_blocks");

    SoloIdxCommitArgs a{};
    a.kraw_src = static_cast<const float*>(map_metal_dev_ptr(ro_kraw_src));
    a.w_k_norm = static_cast<const float*>(map_metal_dev_ptr(w_k_norm));
    a.idx_raw_ring = static_cast<float*>(map_metal_dev_ptr(idx_raw_ring));
    a.idx_pool = map_metal_dev_ptr(idx_pool);
    a.plan = static_cast<const SoloTree16CommitPlan*>(map_metal_dev_ptr(d_plan));
    a.pos = pos0;
    a.turn0 = turn0;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.n_rot = n_rot;
    a.pfx_blocks = pfx_blocks;
    a.theta_scale = theta_scale;
    a.eps = eps;

    const void* refs[5] = {ro_kraw_src, w_k_norm, idx_raw_ring, idx_pool, d_plan};
    const gpu::metal::Access modes[5] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[5] = {0ULL, 4ULL * size_t(idx_dim), 0ULL, 0ULL, sizeof(SoloTree16CommitPlan)};
    const char* kname = pool_f16 ? "poly_a10_solo_t16_idx_commit_f16" : "poly_a10_solo_t16_idx_commit_f32";
    metal_detail::dispatch(kLibName, presubmit_source(), kname, a, stream,
                           {1u, 1u, 1u}, uint32_t(idx_dim),
                           {refs, 5u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_stage_next_greedy(const SoloTree16StageReq* d_stage_req, const void* df2_tree16,
                                         const int32_t* df2_out_tok, const float* df2_out_prob,
                                         PolyTreeSpec16* q4_tree16, int32_t* q4_tok_ids, long long* q4_at,
                                         int32_t* q4_ple_ctx, SoloTree16VerifyReq* next_req,
                                         SoloTree16StageOut* stage_out, int t_expected, int ple_ngram,
                                         void* stream) {
    if (!d_stage_req || !q4_tree16 || !q4_tok_ids || !q4_at || !next_req || !stage_out) {
        throw std::invalid_argument("poly_a10_solo_t16_stage_next_greedy: null target buffer");
    }
    if (t_expected < 1 || t_expected > 16) {
        throw std::invalid_argument("poly_a10_solo_t16_stage_next_greedy: invalid t_expected");
    }

    SoloStageGreedyArgs a{};
    a.req          = static_cast<const SoloTree16StageReq*>(map_metal_dev_ptr(d_stage_req));
    a.df2_tree16   = map_metal_dev_ptr(df2_tree16);
    a.df2_out_tok  = static_cast<const int32_t*>(map_metal_dev_ptr(df2_out_tok));
    a.df2_out_prob = static_cast<const float*>(map_metal_dev_ptr(df2_out_prob));
    a.q4_tree16    = static_cast<PolyTreeSpec16*>(map_metal_dev_ptr(q4_tree16));
    a.q4_tok_ids   = static_cast<int32_t*>(map_metal_dev_ptr(q4_tok_ids));
    a.q4_at        = static_cast<int64_t*>(map_metal_dev_ptr(q4_at));
    a.q4_ple_ctx   = static_cast<int32_t*>(map_metal_dev_ptr(q4_ple_ctx));
    a.next_req     = static_cast<SoloTree16VerifyReq*>(map_metal_dev_ptr(next_req));
    a.stage_out    = static_cast<SoloTree16StageOut*>(map_metal_dev_ptr(stage_out));

    const void* refs[10];
    gpu::metal::Access modes[10];
    size_t sizes[10];
    size_t nr = 0;
    auto add_ref = [&](const void* p, gpu::metal::Access m, size_t sz) {
        if (!p) return;
        refs[nr] = p;
        modes[nr] = m;
        sizes[nr] = sz;
        ++nr;
    };
    add_ref(d_stage_req,  gpu::metal::Access::R,  sizeof(SoloTree16StageReq));
    add_ref(df2_tree16,   gpu::metal::Access::R,  sizeof(PolyTreeSpec16));
    add_ref(df2_out_tok,  gpu::metal::Access::R,  64u);
    add_ref(df2_out_prob, gpu::metal::Access::R,  64u);
    add_ref(q4_tree16,    gpu::metal::Access::W,  sizeof(PolyTreeSpec16));
    add_ref(q4_tok_ids,   gpu::metal::Access::W,  size_t(t_expected) * sizeof(int32_t));
    add_ref(q4_at,        gpu::metal::Access::W,  size_t(t_expected) * 2u * sizeof(int64_t));
    if (q4_ple_ctx && ple_ngram > 0) {
        add_ref(q4_ple_ctx, gpu::metal::Access::W, size_t(t_expected) * size_t(ple_ngram) * sizeof(int32_t));
    }
    add_ref(next_req,     gpu::metal::Access::RW, sizeof(SoloTree16VerifyReq));
    add_ref(stage_out,    gpu::metal::Access::W,  sizeof(SoloTree16StageOut));

    metal_detail::dispatch(kLibName, presubmit_source(), "poly_a10_solo_t16_stage_next_greedy",
                           a, stream, {1u, 1u, 1u}, 32u,
                           {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

void poly_a10_solo_t16_stage_next_residual(const SoloTree16StageReq* d_stage_req, const float* hsel,
                                           const float* topval, const int32_t* toptok, const void* pred_cb,
                                           const void* succ_cb, bool cb_q4, int64_t vocab_size, int rank,
                                           int ndraft, PolyTreeSpec16* q4_tree16, int32_t* q4_tok_ids,
                                           long long* q4_at, int32_t* q4_ple_ctx, SoloTree16VerifyReq* next_req,
                                           SoloTree16StageOut* stage_out, int t_expected, int ple_ngram,
                                           void* stream) {
    if (!d_stage_req || !q4_tree16 || !q4_tok_ids || !q4_at || !next_req || !stage_out) {
        throw std::invalid_argument("poly_a10_solo_t16_stage_next_residual: null target buffer");
    }
    if (t_expected < 1 || t_expected > 16) {
        throw std::invalid_argument("poly_a10_solo_t16_stage_next_residual: invalid t_expected");
    }

    SoloStageResidualArgs a{};
    a.req        = static_cast<const SoloTree16StageReq*>(map_metal_dev_ptr(d_stage_req));
    a.hsel       = static_cast<const float*>(map_metal_dev_ptr(hsel));
    a.topval     = static_cast<const float*>(map_metal_dev_ptr(topval));
    a.toptok     = static_cast<const int32_t*>(map_metal_dev_ptr(toptok));
    a.pred_cb    = map_metal_dev_ptr(pred_cb);
    a.succ_cb    = map_metal_dev_ptr(succ_cb);
    a.q4_tree16  = static_cast<PolyTreeSpec16*>(map_metal_dev_ptr(q4_tree16));
    a.q4_tok_ids = static_cast<int32_t*>(map_metal_dev_ptr(q4_tok_ids));
    a.q4_at      = static_cast<int64_t*>(map_metal_dev_ptr(q4_at));
    a.q4_ple_ctx = static_cast<int32_t*>(map_metal_dev_ptr(q4_ple_ctx));
    a.next_req   = static_cast<SoloTree16VerifyReq*>(map_metal_dev_ptr(next_req));
    a.stage_out  = static_cast<SoloTree16StageOut*>(map_metal_dev_ptr(stage_out));

    const size_t cb_b = (vocab_size > 0 && rank > 0 && (rank & 31) == 0)
                            ? (cb_q4 ? size_t(vocab_size) * size_t(rank >> 5) * 18u
                                     : size_t(vocab_size) * size_t(rank) * 2u)
                            : 0ULL;
    const size_t hsel_b = (ndraft > 0 && rank > 0) ? size_t(ndraft) * size_t(rank) * sizeof(float) : 0ULL;
    const size_t top_b = (ndraft > 0) ? size_t(ndraft) * 16u * 4u : 0ULL;

    const void* refs[12];
    gpu::metal::Access modes[12];
    size_t sizes[12];
    size_t nr = 0;
    auto add_ref = [&](const void* p, gpu::metal::Access m, size_t sz) {
        if (!p) return;
        refs[nr] = p;
        modes[nr] = m;
        sizes[nr] = sz;
        ++nr;
    };
    add_ref(d_stage_req, gpu::metal::Access::R,  sizeof(SoloTree16StageReq));
    add_ref(hsel,        gpu::metal::Access::R,  hsel_b);
    add_ref(topval,      gpu::metal::Access::R,  top_b);
    add_ref(toptok,      gpu::metal::Access::R,  top_b);
    add_ref(pred_cb,     gpu::metal::Access::R,  cb_b);
    add_ref(succ_cb,     gpu::metal::Access::R,  cb_b);
    add_ref(q4_tree16,   gpu::metal::Access::W,  sizeof(PolyTreeSpec16));
    add_ref(q4_tok_ids,  gpu::metal::Access::W,  size_t(t_expected) * sizeof(int32_t));
    add_ref(q4_at,       gpu::metal::Access::W,  size_t(t_expected) * 2u * sizeof(int64_t));
    if (q4_ple_ctx && ple_ngram > 0) {
        add_ref(q4_ple_ctx, gpu::metal::Access::W, size_t(t_expected) * size_t(ple_ngram) * sizeof(int32_t));
    }
    add_ref(next_req,    gpu::metal::Access::RW, sizeof(SoloTree16VerifyReq));
    add_ref(stage_out,   gpu::metal::Access::W,  sizeof(SoloTree16StageOut));

    const char* kname = cb_q4 ? "poly_a10_solo_t16_stage_next_residual_q4"
                              : "poly_a10_solo_t16_stage_next_residual_bf16";
    metal_detail::dispatch(kLibName, presubmit_source(), kname, a, stream,
                           {1u, 1u, 1u}, 256u,
                           {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

}  // namespace strata::poly
