// metal/src/poly/gdn_mpp_v2.cpp - Host dispatcher and policy gate for Apple10 Metal 4
// fused zero-split_2d GDN prefill (STRATA_METAL_PREFILL_A10_GDN, STRATA_METAL_GDN_WY_V3).
#include "gdn_mpp_v2.hpp"
#include "direct_i8_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gdn_mpp_v2";
constexpr const char* kLibNameBf16 = "poly_gdn_mpp_v2_bf16";

constexpr const char* kPipelines[] = {
    "poly_a10_gdn_wy_conv_norm_pack",
    "poly_a10_gdn_update_past",
    "poly_a10_gdn_wy_prepare_v2",
    "poly_a10_gdn_wy_state_scan_v2",
    "poly_a10_gdn_wy_out_norm_gate_v2",
};

constexpr const char* kPipelineH16 = "poly_a10_gdn_wy_out_norm_gate_v2_h16";
constexpr const char* kPipelineI8 = "poly_a10_gdn_wy_out_norm_gate_v2_i8";
constexpr const char* kPipelineScanBf16 = "poly_a10_gdn_wy_state_scan_v2_bf16";
constexpr const char* kPipelineScanV3 = "poly_a10_gdn_wy_state_scan_v3";
constexpr const char* kPipelineScanV3Bf16 = "poly_a10_gdn_wy_state_scan_v3_bf16";

constexpr struct {
    const char* name;
    uint32_t min_threads;
} kBatchPipelines[] = {
    {"poly_a10_gdn_wy_batch_conv_norm_pack", 32u},
    {"poly_a10_gdn_wy_batch_update_past", 128u},
    {"poly_a10_gdn_wy_batch_prepare_v2", 256u},
    {"poly_a10_gdn_wy_batch_state_scan_v2", 128u},
    {"poly_a10_gdn_wy_batch_out_norm_gate_v2", 128u},
};

constexpr const char* kPipelineBatchScanBf16 = "poly_a10_gdn_wy_batch_state_scan_v2_bf16";
constexpr const char* kPipelineBatchScanV3 = "poly_a10_gdn_wy_batch_state_scan_v3";
constexpr const char* kPipelineBatchScanV3Bf16 = "poly_a10_gdn_wy_batch_state_scan_v3_bf16";

std::atomic<int> g_override_prefill_a10_gdn{-1};
std::atomic<int> g_override_fp16_out{-1};
std::atomic<int> g_override_wy_v3{-1};
std::atomic<int> g_override_wy_batch{-1};

bool prefill_a10_gdn_env() noexcept {
    static const bool enabled = []() noexcept {
        const int v = metal_detail::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_GDN");
        // Default ON (1) when STRATA_METAL_PREFILL_A10=1 on Apple10; explicit 0 disables.
        return (v < 0) ? true : (v != 0);
    }();
    return enabled;
}

int gdn_v2_fp16_out_env() noexcept {
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_V2_FP16_OUT");
    return env;
}

bool fp16_out_selected() noexcept {
    const int ov = g_override_fp16_out.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    const int env = gdn_v2_fp16_out_env();
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_v2_fp16_out;
}

int gdn_wy_v3_env() noexcept {
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_WY_V3");
    return env;
}

bool gdn_wy_v3_selected() noexcept {
    const int ov = g_override_wy_v3.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    const int env = gdn_wy_v3_env();
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_wy_v3;
}

int gdn_wy_batch_env() noexcept {
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_WY_BATCH");
    return env;
}

bool gdn_wy_batch_selected() noexcept {
    const int ov = g_override_wy_batch.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    const int env = gdn_wy_batch_env();
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_wy_batch;
}

bool gdn_mpp_v2_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            for (const char* fn : kPipelines) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fn, err) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_mpp_v2_h16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kPipelineH16, err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_mpp_v2_i8_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kPipelineI8, err, false);
            return p != nullptr && gpu::metal::max_threads(p) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

struct GdnMppV2I8Args {
    const void* p[5]{}; // 0:oraw_all, 1:o_norm, 2:z_src, 3:dst_i8, 4:dst_s
    int32_t heads = 0;
    int32_t rows = 0;
    int32_t z_stride = 0;
    int32_t row_start = 0;
    int32_t slice_rows = 0;
    float eps = 0.0f;
    int32_t sigmoid_gate = 0;
    int32_t pad0 = 0;
};
static_assert(sizeof(GdnMppV2I8Args) == 72);

struct GdnStage3I8Ctx {
    const void* oraw_all = nullptr;
    const float* o_norm = nullptr;
    const float* z_src = nullptr;
    int v_heads = 0;
    int rows = 0;
    int z_stride = 0;
    int row_start = 0;
    int slice_rows = 0;
    float eps = 0.0f;
    bool sigmoid_gate = false;
};

bool gdn_stage3_i8_cb(void* ctx_v, void* x_i8, void* xs,
                      size_t /*x_i8_bytes*/, size_t /*xs_bytes*/, void* stream) {
    const auto* c = static_cast<const GdnStage3I8Ctx*>(ctx_v);
    return metal_detail::gdn_mpp_v2_out_norm_gate_i8_raw(
        c->oraw_all, c->o_norm, c->z_src, x_i8, xs,
        c->v_heads, c->rows, c->z_stride, c->row_start, c->slice_rows,
        c->eps, c->sigmoid_gate, stream);
}

const std::string& gdn_mpp_v2_bf16_source() {
    static const std::string src = []() -> std::string {
        const std::string& base = metal_detail::gdn_mpp_v2_source();
        if (base.empty()) return {};
        return std::string("#define STRATA_GDN_BF16 1\n") + base;
    }();
    return src;
}

bool gdn_mpp_v2_bf16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = gdn_mpp_v2_bf16_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), kPipelineScanBf16, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_mpp_v3_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kPipelineScanV3, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_mpp_v3_bf16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = gdn_mpp_v2_bf16_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), kPipelineScanV3Bf16, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_wy_batch_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            for (const auto& spec : kBatchPipelines) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), spec.name, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < spec.min_threads) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_wy_batch_bf16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = gdn_mpp_v2_bf16_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), kPipelineBatchScanBf16, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_wy_batch_v3_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kPipelineBatchScanV3, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_wy_batch_v3_bf16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = gdn_mpp_v2_bf16_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), kPipelineBatchScanV3Bf16, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

struct GdnWyBatchStore {
    struct Entry {
        void* stream = nullptr;
        void* buf = nullptr;
        size_t bytes = 0;
    };
    std::mutex mu;
    std::vector<Entry> entries;
    std::atomic<size_t> alloc_bytes{0};
    std::vector<void*> retired;
    ~GdnWyBatchStore() {
        bool any = !retired.empty();
        for (const auto& e : entries) any = any || (e.buf != nullptr);
        if (any) {
            gpu::device_synchronize();
            for (const auto& e : entries) {
                if (e.buf) gpu::free_device(e.buf);
            }
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void* ensure(void* stream, size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.stream == stream) {
                if (need > e.bytes) {
                    void* next = nullptr;
                    if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
                    if (e.buf) retired.push_back(e.buf);
                    e.buf = next;
                    e.bytes = need;
                    alloc_bytes.fetch_add(need, std::memory_order_release);
                }
                return e.buf;
            }
        }
        void* next = nullptr;
        if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
        entries.push_back({stream, next, need});
        alloc_bytes.fetch_add(need, std::memory_order_release);
        return next;
    }
};

GdnWyBatchStore& gdn_wy_batch_store() {
    static GdnWyBatchStore s;
    return s;
}

struct GdnWyBatchArgs {
    const void* qkv_src[kGdnWyBatchMaxItems];
    const void* z_src[kGdnWyBatchMaxItems];
    const void* a_src[kGdnWyBatchMaxItems];
    const void* b_src[kGdnWyBatchMaxItems];
    void* past[kGdnWyBatchMaxItems];
    void* state[kGdnWyBatchMaxItems];
    void* out[kGdnWyBatchMaxItems];
    const void* conv_w;
    const void* dt;
    const void* a_vec;
    const void* o_norm;
    void* ws_base;
    uint64_t ws_slot_bytes;
    int32_t qkv_stride[kGdnWyBatchMaxItems];
    int32_t z_stride[kGdnWyBatchMaxItems];
    int32_t ab_stride[kGdnWyBatchMaxItems];
    int32_t rows[kGdnWyBatchMaxItems];
    int32_t heads;
    int32_t keys;
    int32_t n_items;
    float eps;
    int32_t sigmoid_gate;
    int32_t pad0;
};
static_assert(sizeof(GdnWyBatchArgs) == 1224);
static_assert(sizeof(GdnWyBatchArgs) <= 4096);
static_assert(offsetof(GdnWyBatchArgs, ws_slot_bytes) == 936);
static_assert(offsetof(GdnWyBatchArgs, qkv_stride) == 944);
static_assert(offsetof(GdnWyBatchArgs, heads) == 1200);
static_assert(offsetof(GdnWyBatchArgs, pad0) == 1220);

inline bool ptr_ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) noexcept {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa <= pb) ? ((pb - pa) < a_bytes) : ((pa - pb) < b_bytes);
}

bool validate_gdn_wy_batch_args(const GdnWyBatchItem* items, int n_items,
                                const float* conv_w, const float* dt, const float* a_vec,
                                const float* o_norm, int s_dim, int v_heads, int k_heads,
                                bool state_bf16) noexcept {
    if (!items || n_items <= 1 || n_items > kGdnWyBatchMaxItems) return false;
    if (s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0) return false;
    if (!conv_w || !dt || !a_vec || !o_norm) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    const size_t past_b = size_t(conv_dim) * 3ULL * sizeof(float);
    const size_t state_b = size_t(v_heads) * 128ULL * 128ULL * (state_bf16 ? sizeof(uint16_t) : sizeof(float));
    size_t qkv_span_b[kGdnWyBatchMaxItems]{};
    size_t z_span_b[kGdnWyBatchMaxItems]{};
    size_t out_b[kGdnWyBatchMaxItems]{};
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        if (it.rows < 16 || it.rows > 64) return false;
        if (it.qkv_stride < conv_dim || it.z_stride < d_inner || it.ab_stride < v_heads) return false;
        if (!it.qkv_src || !it.z_src || !it.a_src || !it.b_src || !it.past || !it.state || !it.out) return false;
        if ((reinterpret_cast<uintptr_t>(it.out) & 15u) != 0u) return false;
        qkv_span_b[i] = (size_t(it.rows - 1) * size_t(it.qkv_stride) + size_t(conv_dim)) * sizeof(float);
        z_span_b[i] = (size_t(it.rows - 1) * size_t(it.z_stride) + size_t(d_inner)) * sizeof(float);
        out_b[i] = size_t(it.rows) * size_t(d_inner) * sizeof(float);
        if (ptr_ranges_overlap(it.past, past_b, it.qkv_src, qkv_span_b[i])) return false;
        if (ptr_ranges_overlap(it.out, out_b[i], it.z_src, z_span_b[i])) return false;
        for (int j = 0; j < i; ++j) {
            if (ptr_ranges_overlap(it.past, past_b, items[j].past, past_b)) return false;
            if (ptr_ranges_overlap(it.state, state_b, items[j].state, state_b)) return false;
            if (ptr_ranges_overlap(it.out, out_b[i], items[j].out, out_b[j])) return false;
            if (ptr_ranges_overlap(it.past, past_b, items[j].qkv_src, qkv_span_b[j])) return false;
            if (ptr_ranges_overlap(items[j].past, past_b, it.qkv_src, qkv_span_b[i])) return false;
            if (ptr_ranges_overlap(it.out, out_b[i], items[j].z_src, z_span_b[j])) return false;
            if (ptr_ranges_overlap(items[j].out, out_b[j], it.z_src, z_span_b[i])) return false;
        }
    }
    return true;
}

inline size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

struct GdnMppV2Args {
    // 0:qkv_src, 1:conv_w, 2:past, 3:a_src, 4:b_src, 5:dt, 6:a_vec,
    // 7:state, 8:o_norm, 9:z_src, 10:out,
    // 11:qh, 12:kh, 13:vh_oraw, 14:wh, 15:uh, 16:m_qk, 17:meta
    const void* p[18];
    int32_t heads;
    int32_t keys;
    int32_t rows;
    int32_t num_chunks;
    int32_t qkv_stride;
    int32_t z_stride;
    int32_t ab_stride;
    float eps;
    int32_t sigmoid_gate;
    int32_t pad0;
};
static_assert(sizeof(GdnMppV2Args) == 184);

bool gdn_mpp_v2_dispatch(const float* qkv_src, int qkv_stride,
                         const float* z_src, int z_stride,
                         const float* a_src, const float* b_src, int ab_stride,
                         const float* conv_w, float* past,
                         const float* dt, const float* a_vec, float* state,
                         const float* o_norm, void* out_ptr, bool out_h16,
                         void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream, bool state_bf16,
                         const void* wo_w = nullptr, int wo_type = 0, int wo_n_out = 0,
                         float* wo_out = nullptr, bool* wo_done = nullptr) {
    if (wo_done) *wo_done = false;
    if (s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0 || rows <= 0) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (qkv_stride < conv_dim || z_stride < d_inner || ab_stride < v_heads) return false;
    if (!qkv_src || !z_src || !a_src || !b_src || !conv_w || !past || !dt || !a_vec || !state || !o_norm || !out_ptr ||
        !work) {
        return false;
    }
    if (out_h16 && (reinterpret_cast<uintptr_t>(out_ptr) & 7u) != 0u) return false;
    const size_t total_ws = metal_detail::gdn_mpp_v2_work_bytes(rows, v_heads, k_heads);
    if (total_ws == 0 || work_bytes < total_ws) return false;
    if (!gdn_mpp_v2_ready()) return false;
    if (out_h16 && !gdn_mpp_v2_h16_ready()) return false;
    const bool use_v3 = gdn_wy_v3_selected() && (state_bf16 ? gdn_mpp_v3_bf16_ready() : gdn_mpp_v3_ready());
    if (state_bf16 && !use_v3 && !gdn_mpp_v2_bf16_ready()) return false;

    const int num_chunks = (rows + 63) / 64;
    const size_t nc = size_t(num_chunks);
    const size_t qk_b = align256(nc * size_t(k_heads) * 8192ULL * 2ULL);
    const size_t vuw_b = align256(nc * size_t(v_heads) * 8192ULL * 2ULL);
    const size_t mqk_b = align256(nc * size_t(v_heads) * 4096ULL * 2ULL);

    auto* base = static_cast<uint8_t*>(work);
    void* qh = base;
    void* kh = base + qk_b;
    void* vh_oraw = base + 2ULL * qk_b;
    void* wh = base + 2ULL * qk_b + vuw_b;
    void* uh = base + 2ULL * qk_b + 2ULL * vuw_b;
    void* m_qk = base + 2ULL * qk_b + 3ULL * vuw_b;
    void* meta = base + 2ULL * qk_b + 3ULL * vuw_b + mqk_b;

    const GdnMppV2Args ma{
        {qkv_src, conv_w, past, a_src, b_src, dt, a_vec, state, o_norm, z_src, out_ptr,
         qh, kh, vh_oraw, wh, uh, m_qk, meta},
        v_heads, k_heads, rows, num_chunks, qkv_stride, z_stride, ab_stride, eps,
        sigmoid_gate ? 1 : 0, 0
    };

    const size_t qkv_span_b = (size_t(rows - 1) * size_t(qkv_stride) + size_t(conv_dim)) * sizeof(float);
    const size_t z_span_b = (size_t(rows - 1) * size_t(z_stride) + size_t(d_inner)) * sizeof(float);
    const size_t a_span_b = (size_t(rows - 1) * size_t(ab_stride) + size_t(v_heads)) * sizeof(float);
    const size_t b_span_b = a_span_b;
    const size_t conv_w_b = size_t(conv_dim) * 4ULL * sizeof(float);
    const size_t past_b = size_t(conv_dim) * 3ULL * sizeof(float);
    const size_t head_b = size_t(v_heads) * sizeof(float);
    const size_t state_b = size_t(v_heads) * 128ULL * 128ULL * (state_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t norm_b = 128ULL * sizeof(float);
    const size_t out_elem_b = out_h16 ? sizeof(uint16_t) : sizeof(float);
    const size_t out_b = size_t(rows) * size_t(d_inner) * out_elem_b;

    const bool prof = __builtin_expect(strata::poly::metal_prof_any_active(), 0);
    const std::string& src = metal_detail::gdn_mpp_v2_source();

    // Stage 0: Fused strided conv4 + SiLU + Q/K L2-norm + FP16 pack.
    if (prof) {
        const uint64_t b = uint64_t(rows) * uint64_t(conv_dim) * 4ULL + uint64_t(conv_w_b) +
                           2ULL * uint64_t(qk_b) + uint64_t(vuw_b);
        const uint64_t fl = uint64_t(rows) * (10ULL * uint64_t(conv_dim) + 4ULL * uint64_t(2 * k_heads) * 128ULL);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnOther, b, fl);
    }
    {
        const void* r0[4] = {qkv_src, conv_w, past, base};
        const gpu::metal::Access m0[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s0[4] = {qkv_span_b, conv_w_b, past_b, total_ws};
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_conv_norm_pack", ma, stream,
                 {uint32_t(num_chunks), uint32_t(2 * k_heads + v_heads), 1u}, 32u,
                 {r0, 4, true, nullptr, m0, s0});
    }

    // Stage 1: GQA-shared high-occupancy WY prepare (15.0 KiB TGSM -> 2 TGs/core).
    if (prof) {
        const uint64_t gram_fl = 4ULL * uint64_t(num_chunks) * uint64_t(k_heads) * 64ULL * 64ULL * 128ULL;
        const uint64_t wu_fl = 4ULL * uint64_t(num_chunks) * uint64_t(v_heads) * 64ULL * 64ULL * 128ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, total_ws, gram_fl + wu_fl);
    }
    {
        const void* rp[5] = {a_src, b_src, dt, a_vec, base};
        const gpu::metal::Access mp[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW};
        const size_t sp[5] = {a_span_b, b_span_b, head_b, head_b, total_ws};
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_prepare_v2", ma, stream,
                 {uint32_t(num_chunks), uint32_t(k_heads), 1u}, 256u,
                 {rp, 5, true, nullptr, mp, sp});
    }

    // Stage 1b: Race-free past update (disjoint resources from Stage 1 -> overlaps in Stage 1's wave, 0 extra barriers).
    if (prof) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::ConvMix, 2ULL * uint64_t(past_b), 0ULL);
    }
    {
        const void* ru[2] = {qkv_src, past};
        const gpu::metal::Access mu[2] = {gpu::metal::Access::R,
                                          rows >= 3 ? gpu::metal::Access::W : gpu::metal::Access::RW};
        const size_t su[2] = {qkv_span_b, past_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_update_past", ma, stream,
                 {uint32_t((conv_dim + 127) / 128), 1u, 1u}, 128u,
                 {ru, 2, true, nullptr, mu, su});
    }

    // Stage 2: State recurrence (V2: v_tile=32, heads*4 TGs; V3 opt-in: v_tile=16, heads*8 TGs, 4 barriers/chunk).
    if (prof) {
        const uint64_t fl = 7ULL * uint64_t(rows) * uint64_t(v_heads) * 128ULL * 128ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, total_ws + 2ULL * state_b, fl);
    }
    {
        const void* rs[2] = {base, state};
        const gpu::metal::Access ms[2] = {gpu::metal::Access::RW, gpu::metal::Access::RW};
        const size_t ss[2] = {total_ws, state_b};
        const char* scan_lib = state_bf16 ? kLibNameBf16 : kLibName;
        const std::string& scan_src = state_bf16 ? gdn_mpp_v2_bf16_source() : src;
        const char* scan_fn = use_v3
            ? (state_bf16 ? kPipelineScanV3Bf16 : kPipelineScanV3)
            : (state_bf16 ? kPipelineScanBf16 : "poly_a10_gdn_wy_state_scan_v2");
        const uint32_t scan_tgs = use_v3 ? uint32_t(v_heads * 8) : uint32_t(v_heads * 4);
        metal_detail::dispatch(scan_lib, scan_src, scan_fn, ma, stream,
                 {scan_tgs, 1u, 1u}, 128u,
                 {rs, 2, true, nullptr, ms, ss});
    }

    // Stage 3: Strided-z fused RMSNorm + sigmoid/silu gate epilogue.
    // Sub-3d-1: When direct-INT8 prefill is active and B.wo is provided, fuse Stage 3 directly into
    // per-row INT8 inside leased DqStore and execute B.wo GEMM (skipping FP16 out_h + poly_half_to_i8_row).
    if (out_h16 && wo_w != nullptr && wo_out != nullptr && wo_done != nullptr &&
        wo_n_out > 0 && rows >= 128 && metal_a10_direct_i8_prefill_enabled() && gdn_mpp_v2_i8_ready()) {
        const size_t per_row = size_t(d_inner) + sizeof(float);
        const size_t raw_max = (size_t(33) << 20) / std::max<size_t>(per_row, 1ULL);
        int max_m = int(std::min<size_t>(raw_max, size_t(rows)));
        if (max_m >= 256) max_m &= ~127;
        if (max_m < 128) max_m = 128;
        max_m = std::min(max_m, rows);
        const int n_slices = (rows + max_m - 1) / max_m;
        const int base_m = rows / n_slices;
        const int rem_m = rows % n_slices;
        if (base_m >= 128) {
            bool all_ok = true;
            int r0 = 0;
            for (int si = 0; si < n_slices; ++si) {
                const int cur_m = base_m + (si < rem_m ? 1 : 0);
                GdnStage3I8Ctx ctx{vh_oraw, o_norm, z_src, v_heads, rows, z_stride, r0, cur_m, eps, sigmoid_gate};
                if (!metal_detail::metal_dense_i8_mul_direct_x(
                        wo_w, wo_type, int64_t(wo_n_out), int64_t(d_inner), int64_t(cur_m),
                        wo_out + size_t(r0) * size_t(wo_n_out), stream, gdn_stage3_i8_cb, &ctx)) {
                    all_ok = false;
                    break;
                }
                r0 += cur_m;
            }
            if (all_ok) {
                *wo_done = true;
                return true;
            }
        }
    }
    if (prof) {
        const uint64_t b = uint64_t(rows) * uint64_t(d_inner) * (2ULL + 4ULL + uint64_t(out_elem_b));
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnOther, b, 6ULL * uint64_t(rows) * uint64_t(d_inner));
    }
    {
        const void* ro[4] = {base, z_src, o_norm, out_ptr};
        const gpu::metal::Access mo[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t so[4] = {total_ws, z_span_b, norm_b, out_b};
        const char* out_fn = out_h16 ? kPipelineH16 : "poly_a10_gdn_wy_out_norm_gate_v2";
        metal_detail::dispatch(kLibName, src, out_fn, ma, stream,
                 {uint32_t(num_chunks), uint32_t(v_heads), 1u}, 128u,
                 {ro, 4, true, nullptr, mo, so});
    }

    return true;
}

bool gdn_wy_batch_dispatch(const GdnWyBatchItem* items, int n_items,
                           const float* conv_w, const float* dt, const float* a_vec,
                           const float* o_norm, void* work, size_t work_bytes,
                           int s_dim, int v_heads, int k_heads, float eps,
                           bool sigmoid_gate, void* stream, bool state_bf16) {
    if (!work || (reinterpret_cast<uintptr_t>(work) & 15u) != 0u) return false;
    if (!validate_gdn_wy_batch_args(items, n_items, conv_w, dt, a_vec, o_norm,
                                    s_dim, v_heads, k_heads, state_bf16)) {
        return false;
    }
    const size_t slot_ws = align256(metal_detail::gdn_mpp_v2_work_bytes(64, v_heads, k_heads));
    const size_t total_ws = metal_detail::gdn_wy_batch_work_bytes(n_items, v_heads, k_heads);
    if (slot_ws == 0 || total_ws == 0 || work_bytes < total_ws) return false;
    if (!gdn_wy_batch_ready()) return false;
    const bool use_v3 = gdn_wy_v3_selected() && (state_bf16 ? gdn_wy_batch_v3_bf16_ready() : gdn_wy_batch_v3_ready());
    if (state_bf16 && !use_v3 && !gdn_wy_batch_bf16_ready()) return false;

    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    const size_t conv_w_b = size_t(conv_dim) * 4ULL * sizeof(float);
    const size_t past_b = size_t(conv_dim) * 3ULL * sizeof(float);
    const size_t head_b = size_t(v_heads) * sizeof(float);
    const size_t state_b = size_t(v_heads) * 128ULL * 128ULL * (state_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t norm_b = 128ULL * sizeof(float);
    const size_t qk_b = align256(size_t(k_heads) * 8192ULL * 2ULL);
    const size_t vuw_b = align256(size_t(v_heads) * 8192ULL * 2ULL);

    GdnWyBatchArgs ma{};
    ma.conv_w = conv_w;
    ma.dt = dt;
    ma.a_vec = a_vec;
    ma.o_norm = o_norm;
    ma.ws_base = work;
    ma.ws_slot_bytes = uint64_t(slot_ws);
    ma.heads = v_heads;
    ma.keys = k_heads;
    ma.n_items = n_items;
    ma.eps = eps;
    ma.sigmoid_gate = sigmoid_gate ? 1 : 0;
    ma.pad0 = 0;

    size_t qkv_span_b[kGdnWyBatchMaxItems]{};
    size_t z_span_b[kGdnWyBatchMaxItems]{};
    size_t ab_span_b[kGdnWyBatchMaxItems]{};
    size_t out_b[kGdnWyBatchMaxItems]{};
    uint64_t total_rows = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        ma.qkv_src[i] = it.qkv_src;
        ma.z_src[i] = it.z_src;
        ma.a_src[i] = it.a_src;
        ma.b_src[i] = it.b_src;
        ma.past[i] = it.past;
        ma.state[i] = it.state;
        ma.out[i] = it.out;
        ma.qkv_stride[i] = it.qkv_stride;
        ma.z_stride[i] = it.z_stride;
        ma.ab_stride[i] = it.ab_stride;
        ma.rows[i] = it.rows;
        qkv_span_b[i] = (size_t(it.rows - 1) * size_t(it.qkv_stride) + size_t(conv_dim)) * sizeof(float);
        z_span_b[i] = (size_t(it.rows - 1) * size_t(it.z_stride) + size_t(d_inner)) * sizeof(float);
        ab_span_b[i] = (size_t(it.rows - 1) * size_t(it.ab_stride) + size_t(v_heads)) * sizeof(float);
        out_b[i] = size_t(it.rows) * size_t(d_inner) * sizeof(float);
        total_rows += uint64_t(it.rows);
    }

    if (ptr_ranges_overlap(work, total_ws, conv_w, conv_w_b) ||
        ptr_ranges_overlap(work, total_ws, dt, head_b) ||
        ptr_ranges_overlap(work, total_ws, a_vec, head_b) ||
        ptr_ranges_overlap(work, total_ws, o_norm, norm_b)) {
        return false;
    }
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        if (ptr_ranges_overlap(work, total_ws, it.qkv_src, qkv_span_b[i]) ||
            ptr_ranges_overlap(work, total_ws, it.z_src, z_span_b[i]) ||
            ptr_ranges_overlap(work, total_ws, it.a_src, ab_span_b[i]) ||
            ptr_ranges_overlap(work, total_ws, it.b_src, ab_span_b[i]) ||
            ptr_ranges_overlap(work, total_ws, it.past, past_b) ||
            ptr_ranges_overlap(work, total_ws, it.state, state_b) ||
            ptr_ranges_overlap(work, total_ws, it.out, out_b[i])) {
            return false;
        }
    }

    const bool prof = __builtin_expect(strata::poly::metal_prof_any_active(), 0);
    const std::string& src = metal_detail::gdn_mpp_v2_source();

    // Stage 0: Batched fused strided conv4 + SiLU + Q/K L2-norm + FP16 pack.
    if (prof) {
        const uint64_t b = total_rows * uint64_t(conv_dim) * 4ULL + uint64_t(conv_w_b) +
                           uint64_t(n_items) * (2ULL * uint64_t(qk_b) + uint64_t(vuw_b));
        const uint64_t fl = total_rows * (10ULL * uint64_t(conv_dim) + 4ULL * uint64_t(2 * k_heads) * 128ULL);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnOther, b, fl);
    }
    {
        const void* r0[2 * kGdnWyBatchMaxItems + 2];
        gpu::metal::Access m0[2 * kGdnWyBatchMaxItems + 2];
        size_t s0[2 * kGdnWyBatchMaxItems + 2];
        size_t c0 = 0;
        for (int i = 0; i < n_items; ++i) {
            r0[c0] = items[i].qkv_src;
            m0[c0] = gpu::metal::Access::R;
            s0[c0] = qkv_span_b[i];
            ++c0;
            r0[c0] = items[i].past;
            m0[c0] = gpu::metal::Access::R;
            s0[c0] = past_b;
            ++c0;
        }
        r0[c0] = conv_w; m0[c0] = gpu::metal::Access::R; s0[c0] = conv_w_b; ++c0;
        r0[c0] = work;   m0[c0] = gpu::metal::Access::W; s0[c0] = total_ws; ++c0;
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_batch_conv_norm_pack", ma, stream,
                 {1u, uint32_t(2 * k_heads + v_heads), uint32_t(n_items)}, 32u,
                 {r0, c0, true, nullptr, m0, s0});
    }

    // Stage 1: Batched GQA-shared WY prepare (grid.z = n_items).
    if (prof) {
        const uint64_t gram_fl = 4ULL * uint64_t(n_items) * uint64_t(k_heads) * 64ULL * 64ULL * 128ULL;
        const uint64_t wu_fl = 4ULL * uint64_t(n_items) * uint64_t(v_heads) * 64ULL * 64ULL * 128ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, total_ws, gram_fl + wu_fl);
    }
    {
        const void* rp[2 * kGdnWyBatchMaxItems + 3];
        gpu::metal::Access mp[2 * kGdnWyBatchMaxItems + 3];
        size_t sp[2 * kGdnWyBatchMaxItems + 3];
        size_t cp = 0;
        for (int i = 0; i < n_items; ++i) {
            rp[cp] = items[i].a_src; mp[cp] = gpu::metal::Access::R; sp[cp] = ab_span_b[i]; ++cp;
            rp[cp] = items[i].b_src; mp[cp] = gpu::metal::Access::R; sp[cp] = ab_span_b[i]; ++cp;
        }
        rp[cp] = dt;    mp[cp] = gpu::metal::Access::R;  sp[cp] = head_b;   ++cp;
        rp[cp] = a_vec; mp[cp] = gpu::metal::Access::R;  sp[cp] = head_b;   ++cp;
        rp[cp] = work;  mp[cp] = gpu::metal::Access::RW; sp[cp] = total_ws; ++cp;
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_batch_prepare_v2", ma, stream,
                 {1u, uint32_t(k_heads), uint32_t(n_items)}, 256u,
                 {rp, cp, true, nullptr, mp, sp});
    }

    // Stage 1b: Batched race-free past update (rows >= 16 >= 3, disjoint from Stage 1 resources).
    if (prof) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::ConvMix, 2ULL * uint64_t(n_items) * uint64_t(past_b), 0ULL);
    }
    {
        const void* ru[2 * kGdnWyBatchMaxItems];
        gpu::metal::Access mu[2 * kGdnWyBatchMaxItems];
        size_t su[2 * kGdnWyBatchMaxItems];
        size_t cu = 0;
        for (int i = 0; i < n_items; ++i) {
            ru[cu] = items[i].qkv_src; mu[cu] = gpu::metal::Access::R; su[cu] = qkv_span_b[i]; ++cu;
            ru[cu] = items[i].past;    mu[cu] = gpu::metal::Access::W; su[cu] = past_b;        ++cu;
        }
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_batch_update_past", ma, stream,
                 {uint32_t((conv_dim + 127) / 128), 1u, uint32_t(n_items)}, 128u,
                 {ru, cu, true, nullptr, mu, su});
    }

    // Stage 2: Batched state recurrence (V3 or V2, FP32 or BF16 state).
    if (prof) {
        const uint64_t fl = 7ULL * total_rows * uint64_t(v_heads) * 128ULL * 128ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan,
                                    total_ws + 2ULL * uint64_t(n_items) * uint64_t(state_b), fl);
    }
    {
        const void* rs[kGdnWyBatchMaxItems + 1];
        gpu::metal::Access ms[kGdnWyBatchMaxItems + 1];
        size_t ss[kGdnWyBatchMaxItems + 1];
        size_t cs = 0;
        rs[cs] = work; ms[cs] = gpu::metal::Access::RW; ss[cs] = total_ws; ++cs;
        for (int i = 0; i < n_items; ++i) {
            rs[cs] = items[i].state; ms[cs] = gpu::metal::Access::RW; ss[cs] = state_b; ++cs;
        }
        const char* scan_lib = state_bf16 ? kLibNameBf16 : kLibName;
        const std::string& scan_src = state_bf16 ? gdn_mpp_v2_bf16_source() : src;
        const char* scan_fn = use_v3
            ? (state_bf16 ? kPipelineBatchScanV3Bf16 : kPipelineBatchScanV3)
            : (state_bf16 ? kPipelineBatchScanBf16 : "poly_a10_gdn_wy_batch_state_scan_v2");
        const uint32_t scan_tgs = use_v3 ? uint32_t(v_heads * 8) : uint32_t(v_heads * 4);
        metal_detail::dispatch(scan_lib, scan_src, scan_fn, ma, stream,
                 {scan_tgs, 1u, uint32_t(n_items)}, 128u,
                 {rs, cs, true, nullptr, ms, ss});
    }

    // Stage 3: Batched strided-z fused RMSNorm + sigmoid/silu gate epilogue.
    if (prof) {
        const uint64_t b = total_rows * uint64_t(d_inner) * (2ULL + 4ULL + 4ULL);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnOther, b, 6ULL * total_rows * uint64_t(d_inner));
    }
    {
        const void* ro[2 * kGdnWyBatchMaxItems + 2];
        gpu::metal::Access mo[2 * kGdnWyBatchMaxItems + 2];
        size_t so[2 * kGdnWyBatchMaxItems + 2];
        size_t co = 0;
        ro[co] = work;   mo[co] = gpu::metal::Access::R; so[co] = total_ws; ++co;
        ro[co] = o_norm; mo[co] = gpu::metal::Access::R; so[co] = norm_b;   ++co;
        for (int i = 0; i < n_items; ++i) {
            ro[co] = items[i].z_src; mo[co] = gpu::metal::Access::R; so[co] = z_span_b[i]; ++co;
            ro[co] = items[i].out;   mo[co] = gpu::metal::Access::W; so[co] = out_b[i];    ++co;
        }
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_batch_out_norm_gate_v2", ma, stream,
                 {1u, uint32_t(v_heads), uint32_t(n_items)}, 128u,
                 {ro, co, true, nullptr, mo, so});
    }

    return true;
}

}  // namespace

void metal_prefill_a10_gdn_set_override(int mode) noexcept {
    g_override_prefill_a10_gdn.store(mode, std::memory_order_release);
}

bool metal_prefill_a10_gdn_enabled() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    if (!metal_detail::metal_prefill_a10_enabled()) return false;
    const int ov = g_override_prefill_a10_gdn.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : prefill_a10_gdn_env();
}

bool metal_gdn_mpp_v2_ready() noexcept {
    return metal_prefill_a10_gdn_enabled() && gdn_mpp_v2_ready();
}

void metal_gdn_mpp_v2_fp16_out_set_override(int mode) noexcept {
    g_override_fp16_out.store(mode, std::memory_order_release);
}

bool metal_gdn_mpp_v2_fp16_out_enabled() noexcept {
    return metal_prefill_a10_gdn_enabled() && fp16_out_selected();
}

void metal_gdn_wy_v3_set_override(int mode) noexcept {
    g_override_wy_v3.store(mode, std::memory_order_release);
}

bool metal_gdn_wy_v3_enabled() noexcept {
    return metal_prefill_a10_gdn_enabled() && gdn_wy_v3_selected();
}

void metal_gdn_wy_batch_set_override(int mode) noexcept {
    g_override_wy_batch.store(mode, std::memory_order_release);
}

bool metal_gdn_wy_batch_enabled() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    if (!metal_prefill_a10_gdn_enabled()) return false;
    return gdn_wy_batch_selected();
}

void warm_gdn_mpp_v2_pipelines() {
    if (!metal_prefill_a10_gdn_enabled()) return;
    if (!gdn_mpp_v2_ready()) return;
    if (fp16_out_selected()) (void) gdn_mpp_v2_h16_ready();
    if (metal_a10_direct_i8_prefill_enabled()) {
        (void) gdn_mpp_v2_i8_ready();
        warm_direct_i8_a10_pipelines();
    }
    if (gdn_wy_v3_selected()) (void) gdn_mpp_v3_ready();
    if (metal_gdn_wy_batch_enabled()) {
        (void) gdn_wy_batch_ready();
        if (gdn_wy_v3_selected()) (void) gdn_wy_batch_v3_ready();
    }
}

namespace metal_detail {

const std::string& gdn_mpp_v2_source() {
    static const std::string src = []() -> std::string {
        try {
            return read_source(STRATA_POLY_GDN_MPP_V2_SOURCE);
        } catch (...) {
            return {};
        }
    }();
    return src;
}

size_t gdn_mpp_v2_work_bytes(int rows, int v_heads, int k_heads) noexcept {
    if (rows <= 0 || v_heads <= 0 || k_heads <= 0) return 0;
    const size_t nc = size_t((rows + 63) / 64);
    const size_t qk_b = align256(nc * size_t(k_heads) * 8192ULL * 2ULL);
    const size_t vuw_b = align256(nc * size_t(v_heads) * 8192ULL * 2ULL);
    const size_t mqk_b = align256(nc * size_t(v_heads) * 4096ULL * 2ULL);
    const size_t meta_b = align256(nc * size_t(v_heads) * 132ULL * 4ULL);
    // vh is reused in place for O_raw in Stage 2/3, eliminating s_chunks completely.
    return 2ULL * qk_b + 3ULL * vuw_b + mqk_b + meta_b;
}

bool gdn_mpp_v2_prefill_raw(const float* qkv_src, int qkv_stride,
                            const float* z_src, int z_stride,
                            const float* a_src, const float* b_src, int ab_stride,
                            const float* conv_w, float* past,
                            const float* dt, const float* a_vec, float* state,
                            const float* o_norm, float* out,
                            void* work, size_t work_bytes,
                            int s_dim, int v_heads, int k_heads, int rows, float eps,
                            bool sigmoid_gate, void* stream, bool state_bf16) {
    return gdn_mpp_v2_dispatch(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                               conv_w, past, dt, a_vec, state, o_norm, out, /*out_h16=*/false,
                               work, work_bytes, s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream, state_bf16);
}

bool gdn_mpp_v2_prefill_h16_raw(const float* qkv_src, int qkv_stride,
                                const float* z_src, int z_stride,
                                const float* a_src, const float* b_src, int ab_stride,
                                const float* conv_w, float* past,
                                const float* dt, const float* a_vec, float* state,
                                const float* o_norm, void* out_h,
                                void* work, size_t work_bytes,
                                int s_dim, int v_heads, int k_heads, int rows, float eps,
                                bool sigmoid_gate, void* stream, bool state_bf16) {
    metal_detail::dense_i8_clear_prequant_for_x(out_h);
    return gdn_mpp_v2_dispatch(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                               conv_w, past, dt, a_vec, state, o_norm, out_h, /*out_h16=*/true,
                               work, work_bytes, s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream, state_bf16);
}

bool gdn_mpp_v2_out_norm_gate_i8_raw(const void* oraw_all, const float* o_norm, const float* z_src,
                                     void* dst_i8, void* dst_s,
                                     int v_heads, int rows, int z_stride,
                                     int row_start, int slice_rows, float eps,
                                     bool sigmoid_gate, void* stream) {
    if (!oraw_all || !o_norm || !z_src || !dst_i8 || !dst_s) return false;
    if (v_heads <= 0 || rows <= 0 || row_start < 0 || slice_rows <= 0 || row_start + slice_rows > rows) {
        return false;
    }
    const int d_inner = v_heads * 128;
    if (z_stride < d_inner) return false;
    if (!gdn_mpp_v2_i8_ready()) return false;

    const int num_chunks = (rows + 63) / 64;
    const size_t oraw_b = align256(size_t(num_chunks) * size_t(v_heads) * 8192ULL * sizeof(uint16_t));
    const size_t norm_b = 128ULL * sizeof(float);
    const size_t z_span_b = (size_t(rows - 1) * size_t(z_stride) + size_t(d_inner)) * sizeof(float);
    const size_t dst_b = size_t(slice_rows) * size_t(d_inner);
    const size_t ds_b = size_t(slice_rows) * sizeof(float);

    GdnMppV2I8Args a{};
    a.p[0] = oraw_all;
    a.p[1] = o_norm;
    a.p[2] = z_src;
    a.p[3] = dst_i8;
    a.p[4] = dst_s;
    a.heads = v_heads;
    a.rows = rows;
    a.z_stride = z_stride;
    a.row_start = row_start;
    a.slice_rows = slice_rows;
    a.eps = eps;
    a.sigmoid_gate = sigmoid_gate ? 1 : 0;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t b = uint64_t(slice_rows) * uint64_t(d_inner) * (2ULL + 4ULL + 1ULL) + uint64_t(ds_b);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnOther, b, 6ULL * uint64_t(slice_rows) * uint64_t(d_inner));
    }
    const gpu::metal::Access modes[5] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {oraw_b, norm_b, z_span_b, dst_b, ds_b};
    dispatch(kLibName, gdn_mpp_v2_source(), kPipelineI8, a, stream,
             {uint32_t(slice_rows), 1u, 1u}, 256u, {a.p, 5u, true, nullptr, modes, sizes}, 0, false);
    return true;
}

size_t gdn_wy_batch_store_allocated_bytes() noexcept {
    return gdn_wy_batch_store().alloc_bytes.load(std::memory_order_acquire);
}

size_t gdn_wy_batch_work_bytes(int n_items, int v_heads, int k_heads) noexcept {
    if (n_items <= 0 || n_items > kGdnWyBatchMaxItems || v_heads <= 0 || k_heads <= 0) return 0;
    const size_t slot_ws = align256(gdn_mpp_v2_work_bytes(64, v_heads, k_heads));
    return size_t(n_items) * slot_ws;
}

bool gdn_wy_batch_prefill_raw(const GdnWyBatchItem* items, int n_items,
                              const float* conv_w, const float* dt, const float* a_vec,
                              const float* o_norm, void* work, size_t work_bytes,
                              int s_dim, int v_heads, int k_heads, float eps,
                              bool sigmoid_gate, void* stream, bool state_bf16) {
    return gdn_wy_batch_dispatch(items, n_items, conv_w, dt, a_vec, o_norm, work, work_bytes,
                                 s_dim, v_heads, k_heads, eps, sigmoid_gate, stream, state_bf16);
}

}  // namespace metal_detail

bool metal_gdn_mpp_v2_prefill(const float* qkv_src, int qkv_stride,
                              const float* z_src, int z_stride,
                              const float* a_src, const float* b_src, int ab_stride,
                              const float* conv_w, float* past,
                              const float* dt, const float* a_vec, float* state,
                              const float* o_norm, float* out,
                              int s_dim, int v_heads, int k_heads, int rows, float eps,
                              bool sigmoid_gate, void* stream, bool state_bf16) {
    if (rows < 16 || s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0) return false;
    if (!metal_prefill_a10_gdn_enabled()) return false;
    if (!gdn_mpp_v2_ready()) return false;
    if (state_bf16 && !(gdn_wy_v3_selected() && gdn_mpp_v3_bf16_ready()) && !gdn_mpp_v2_bf16_ready()) return false;
    const size_t total_ws = metal_detail::gdn_mpp_v2_work_bytes(rows, v_heads, k_heads);
    if (total_ws == 0) return false;
    void* work = metal_detail::gdn_mpp_store_ensure(total_ws);
    if (!work) return false;
    return metal_detail::gdn_mpp_v2_prefill_raw(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                                                conv_w, past, dt, a_vec, state, o_norm, out,
                                                work, total_ws,
                                                s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream, state_bf16);
}

bool metal_gdn_mpp_v2_prefill_h16(const float* qkv_src, int qkv_stride,
                                  const float* z_src, int z_stride,
                                  const float* a_src, const float* b_src, int ab_stride,
                                  const float* conv_w, float* past,
                                  const float* dt, const float* a_vec, float* state,
                                  const float* o_norm, void* out_h,
                                  int s_dim, int v_heads, int k_heads, int rows, float eps,
                                  bool sigmoid_gate, void* stream, bool state_bf16,
                                  const void* wo_w, int wo_type, int wo_n_out,
                                  float* wo_out, bool* wo_done) {
    if (wo_done) *wo_done = false;
    if (rows < 16 || s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0) return false;
    if (!metal_gdn_mpp_v2_fp16_out_enabled()) return false;
    if (!out_h || (reinterpret_cast<uintptr_t>(out_h) & 7u) != 0u) return false;
    if (!gdn_mpp_v2_ready() || !gdn_mpp_v2_h16_ready()) return false;
    if (state_bf16 && !(gdn_wy_v3_selected() && gdn_mpp_v3_bf16_ready()) && !gdn_mpp_v2_bf16_ready()) return false;
    const size_t total_ws = metal_detail::gdn_mpp_v2_work_bytes(rows, v_heads, k_heads);
    if (total_ws == 0) return false;
    void* work = metal_detail::gdn_mpp_store_ensure(total_ws);
    if (!work) return false;
    metal_detail::dense_i8_clear_prequant_for_x(out_h);
    return gdn_mpp_v2_dispatch(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                               conv_w, past, dt, a_vec, state, o_norm, out_h, /*out_h16=*/true,
                               work, total_ws, s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream,
                               state_bf16, wo_w, wo_type, wo_n_out, wo_out, wo_done);
}

bool metal_gdn_wy_batch_prefill(const GdnWyBatchItem* items, int n_items,
                                const float* conv_w, const float* dt, const float* a_vec,
                                const float* o_norm, int s_dim, int v_heads, int k_heads,
                                float eps, bool sigmoid_gate, void* stream, bool state_bf16) {
    if (!metal_gdn_wy_batch_enabled()) return false;
    if (!validate_gdn_wy_batch_args(items, n_items, conv_w, dt, a_vec, o_norm,
                                    s_dim, v_heads, k_heads, state_bf16)) {
        return false;
    }
    if (!gdn_wy_batch_ready()) return false;
    const bool use_v3 = gdn_wy_v3_selected() && (state_bf16 ? gdn_wy_batch_v3_bf16_ready() : gdn_wy_batch_v3_ready());
    if (state_bf16 && !use_v3 && !gdn_wy_batch_bf16_ready()) return false;
    const size_t store_ws = metal_detail::gdn_wy_batch_work_bytes(kGdnWyBatchMaxItems, v_heads, k_heads);
    if (store_ws == 0) return false;
    void* work = gdn_wy_batch_store().ensure(stream, store_ws);
    if (!work) return false;
    return metal_detail::gdn_wy_batch_prefill_raw(items, n_items, conv_w, dt, a_vec, o_norm,
                                                  work, store_ws, s_dim, v_heads, k_heads, eps,
                                                  sigmoid_gate, stream, state_bf16);
}

}  // namespace strata::poly
