// metal/src/poly/moe_a10.cpp - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K; opt-in Q3_K,
// IQ3_XXS, IQ3_S, IQ4_XS via STRATA_METAL_MOE_A10_Q3=1) using descending-m GPU group sort,
// direct FP16 input read, unified Dual-SG COOP_K4 gate+up+SwiGLU->FP16 with 0-TGSM native
// half4 m==1 path, and K_SG=2 COOP_K4 down->FP32 (16 cols/TG) with m==1 path.
#include "moe_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "midbatch_a10.hpp"
#include "moe_prof_bytes.hpp"
#include "mtl4_backend.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_moe_a10";
constexpr const char* kN16LibName = "poly_moe_a10_n16";
constexpr const char* kN16OptLibName = "poly_moe_a10_n16_opt";
constexpr const char* kN16V2LibName = "poly_moe_a10_n16_v2";
constexpr const char* kN16ChainedLibName = "poly_moe_a10_n16_chained";
constexpr size_t kMidBytes = 128ULL * 2048ULL * 2ULL;  // 512 KiB (e.g. rr<=256, n_ff_exp<=1024 or rr<=128, n_ff_exp<=2048)
constexpr size_t kSepIndBytes = 64ULL;                 // 2x 16B separate GU/DN indirect dispatch grids + pad

// Contiguous process-lifetime chained sync scratch (lazily allocated ONLY when chained runs; 0 B when OFF):
//   [0 .. 32767]       sync[256 * 32]   (32 KiB, 128B cache-line padded per group: packed all_done<<16 | gu_done)
//   [32768 .. 163839]  fb_mask[256*128] (128 KiB, timeout mask indexed by g * dn_tiles + dn_tile)
//   [163840 .. 163967] fb_ind[32]       (128 B, indirect fallback args {gx, gy, gz, arrive_cnt} + cache-line pad)
//   [163968 .. 164095] grid_ind[32]     (128 B, indirect chained grid {n_groups, gu_tiles+dn_tiles, 1} + pad)
constexpr size_t kChainedSyncWords      = 256ULL * 32ULL;
constexpr size_t kChainedFbMaskWords    = 256ULL * 128ULL;
constexpr size_t kChainedFbIndWords     = 32ULL;
constexpr size_t kChainedGridIndWords   = 32ULL;
constexpr size_t kChainedSyncBytes      = kChainedSyncWords * sizeof(uint32_t);
constexpr size_t kChainedFbMaskBytes    = kChainedFbMaskWords * sizeof(uint32_t);
constexpr size_t kChainedFbIndBytes     = kChainedFbIndWords * sizeof(uint32_t);
constexpr size_t kChainedGridIndBytes   = kChainedGridIndWords * sizeof(uint32_t);
constexpr size_t kChainedFbMaskOff      = kChainedSyncBytes;
constexpr size_t kChainedFbIndOff       = kChainedSyncBytes + kChainedFbMaskBytes;
constexpr size_t kChainedGridIndOff     = kChainedFbIndOff + kChainedFbIndBytes;
constexpr size_t kChainedSyncTotalBytes = kChainedGridIndOff + kChainedGridIndBytes;
constexpr uint32_t kChainedDefaultMaxPoll = 50000u;
constexpr int kChainedMaxDecodeRows = 16;  // Hardware-measured net-win decode-row ceiling (n_tok <= 16)

std::atomic<int> g_override_moe_a10_q3{-1};
std::atomic<int> g_override_moe_n16_adaptive{-1};
std::atomic<int> g_override_moe_n16_v2{-1};
std::atomic<size_t> g_warmed_n16_pipelines{0};
std::atomic<size_t> g_warmed_n16_opt_pipelines{0};
std::atomic<size_t> g_warmed_n16_v2_pipelines{0};

int moe_n16_adaptive_env_tri() noexcept {
    static const int env = strata::poly::env::env_tri("STRATA_METAL_MOE_N16_ADAPTIVE");
    return env;
}

bool moe_n16_adaptive_explicitly_off() noexcept {
    const int ov = g_override_moe_n16_adaptive.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 0;
    return moe_n16_adaptive_env_tri() == 0;
}

bool moe_a10_is_lowbit_type(int type) noexcept {
    return type == 10 || type == 11 || type == 16 || type == 17 ||
           type == 18 || type == 21 || type == 22 || type == 23;
}

const char* moe_a10_type_tag(int type) noexcept {
    switch (type) {
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 10: return metal_moe_a10_q3_enabled() ? "q2_K" : nullptr;
    case 11: return metal_moe_a10_q3_enabled() ? "q3_K" : nullptr;
    case 16: return metal_moe_a10_q3_enabled() ? "iq2_xxs" : nullptr;
    case 17: return metal_moe_a10_q3_enabled() ? "iq2_xs" : nullptr;
    case 18: return metal_moe_a10_q3_enabled() ? "iq3_xxs" : nullptr;
    case 21: return metal_moe_a10_q3_enabled() ? "iq3_s" : nullptr;
    case 22: return metal_moe_a10_q3_enabled() ? "iq2_s" : nullptr;
    case 23: return metal_moe_a10_q3_enabled() ? "iq4_xs" : nullptr;
    default: return nullptr;
    }
}

bool moe_a10_offset_aligned(int type, uint64_t off) noexcept {
    return metal_detail::moe_a10_offset_aligned(type, off);
}

struct MoeA10GroupArgs {
    const void* p[3]{};
    int32_t count = 0;
    uint32_t chained_slots = 0u;
    uint32_t ind_gu_tiles = 0u;
    uint32_t ind_dn_tiles = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(MoeA10GroupArgs) == 48);

struct MoeA10Args {
    const void* p[4]{};
    uint64_t row_bytes = 0;
    uint64_t w_off = 0;
    uint64_t up_off = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t n_groups_cap = 0;  // In moe_a10_n16_opt kernels, carries persistent grid_y stride (>= 1).
    int32_t n_used = 8;
};
static_assert(sizeof(MoeA10Args) == 72);

struct MoeA10ChainedArgs {
    const void* table = nullptr;
    const void* grp = nullptr;
    const void* x_in = nullptr;
    void* mid_h_coh = nullptr;
    float* d_out = nullptr;
    uint32_t* sync = nullptr;
    uint32_t* fb_mask = nullptr;
    uint32_t* fb_ind = nullptr;
    uint64_t gate_off = 0;
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    int32_t n_used = 8;
    uint32_t gu_tiles = 0;
    uint32_t dn_tiles = 0;
    uint32_t max_poll = kChainedDefaultMaxPoll;
};
static_assert(sizeof(MoeA10ChainedArgs) == 112);

const char* moe_a10_chained_kernel_name(int gu_type, int d_type, bool use_midbatch) noexcept {
    if (gu_type == 12 && d_type == 13) {
        return use_midbatch ? "poly_a10_moe_chained_n16_q4_K_q5_K_mb"
                            : "poly_a10_moe_chained_n16_q4_K_q5_K_r8";
    }
    if (gu_type == 12 && d_type == 14) {
        return use_midbatch ? "poly_a10_moe_chained_n16_q4_K_q6_K_mb"
                            : "poly_a10_moe_chained_n16_q4_K_q6_K_r8";
    }
    if (gu_type == 13 && d_type == 13) {
        return use_midbatch ? "poly_a10_moe_chained_n16_q5_K_q5_K_mb"
                            : "poly_a10_moe_chained_n16_q5_K_q5_K_r8";
    }
    if (gu_type == 13 && d_type == 14) {
        return use_midbatch ? "poly_a10_moe_chained_n16_q5_K_q6_K_mb"
                            : "poly_a10_moe_chained_n16_q5_K_q6_K_r8";
    }
    return nullptr;
}

const char* moe_a10_dn_fallback_kernel_name(int d_type, bool use_midbatch) noexcept {
    if (d_type == 13) {
        return use_midbatch ? "poly_a10_moe_dn_fallback_n16_q5_K_mb"
                            : "poly_a10_moe_dn_fallback_n16_q5_K_r8";
    }
    if (d_type == 14) {
        return use_midbatch ? "poly_a10_moe_dn_fallback_n16_q6_K_mb"
                            : "poly_a10_moe_dn_fallback_n16_q6_K_r8";
    }
    return nullptr;
}

// Fixed, non-aliasing, process-lifetime device scratch (512 KiB mid_h; lazy ~160 KiB chained_sync
// ONLY when chained runs; 0 bytes on non-Apple10 or disabled).
// Never calls free_device() during execution or Metal ICB/MTL4 graph capture.
struct MoeA10Scratch {
    std::mutex mu;
    void* mid_h = nullptr;
    void* chained_sync = nullptr;
    void* sep_ind = nullptr;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<size_t> chained_alloc_bytes{0};
    std::atomic<size_t> sep_ind_alloc_bytes{0};
    std::atomic<bool> mid_ready{false};
    std::atomic<bool> chained_ready{false};
    std::atomic<bool> sep_ind_ready{false};
    bool mid_failed = false;
    bool chained_failed = false;
    bool sep_ind_failed = false;

    ~MoeA10Scratch() {
        if (mid_h || chained_sync || sep_ind) {
            gpu::device_synchronize();
            if (mid_h) gpu::free_device(mid_h);
            if (chained_sync) gpu::free_device(chained_sync);
            if (sep_ind) gpu::free_device(sep_ind);
        }
    }

    bool ensure(void* stream = nullptr) {
        if (mid_ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (mid_ready.load(std::memory_order_relaxed)) return true;
        if (mid_failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_mid = nullptr;
        if (gpu::malloc_device_raw(&p_mid, kMidBytes) != gpu::kSuccess) {
            mid_failed = true;
            return false;
        }
        mid_h = p_mid;
        alloc_bytes.fetch_add(kMidBytes, std::memory_order_relaxed);
        mid_ready.store(true, std::memory_order_release);
        return true;
    }

    bool ensure_chained(void* stream = nullptr) {
        if (chained_ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (chained_ready.load(std::memory_order_relaxed)) return true;
        if (chained_failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_sync = nullptr;
        if (gpu::malloc_device_raw(&p_sync, kChainedSyncTotalBytes) != gpu::kSuccess) {
            chained_failed = true;
            return false;
        }
        bool init_ok = false;
        if (void* hv = gpu::host_view(p_sync)) {
            std::memset(hv, 0, kChainedSyncTotalBytes);
            init_ok = true;
        } else if (stream != nullptr) {
            init_ok = (gpu::memset_async(p_sync, 0, kChainedSyncTotalBytes,
                                         static_cast<gpu::Stream>(stream)) == gpu::kSuccess);
        } else {
            init_ok = (gpu::memset_device(p_sync, 0, kChainedSyncTotalBytes) == gpu::kSuccess);
        }
        chained_sync = p_sync;
        alloc_bytes.fetch_add(kChainedSyncTotalBytes, std::memory_order_relaxed);
        chained_alloc_bytes.fetch_add(kChainedSyncTotalBytes, std::memory_order_relaxed);
        if (!init_ok) {
            chained_failed = true;
            return false;
        }
        chained_ready.store(true, std::memory_order_release);
        return true;
    }

    bool ensure_sep_ind(void* stream = nullptr) {
        if (sep_ind_ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (sep_ind_ready.load(std::memory_order_relaxed)) return true;
        if (sep_ind_failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_ind = nullptr;
        if (gpu::malloc_device_raw(&p_ind, kSepIndBytes) != gpu::kSuccess) {
            sep_ind_failed = true;
            return false;
        }
        bool init_ok = false;
        if (void* hv = gpu::host_view(p_ind)) {
            std::memset(hv, 0, kSepIndBytes);
            init_ok = true;
        } else if (stream != nullptr) {
            init_ok = (gpu::memset_async(p_ind, 0, kSepIndBytes,
                                         static_cast<gpu::Stream>(stream)) == gpu::kSuccess);
        } else {
            init_ok = (gpu::memset_device(p_ind, 0, kSepIndBytes) == gpu::kSuccess);
        }
        sep_ind = p_ind;
        alloc_bytes.fetch_add(kSepIndBytes, std::memory_order_relaxed);
        sep_ind_alloc_bytes.fetch_add(kSepIndBytes, std::memory_order_relaxed);
        if (!init_ok) {
            sep_ind_failed = true;
            return false;
        }
        sep_ind_ready.store(true, std::memory_order_release);
        return true;
    }
};

MoeA10Scratch& moe_a10_scratch() {
    static MoeA10Scratch s;
    return s;
}

bool moe_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_direct_q4_K", err) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dn_q4_K", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_n16_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_a10_n16_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_gu_direct_n16_q4_K", 128u) &&
                   ok_p("poly_a10_moe_gu_direct_n16_q5_K", 128u) &&
                   ok_p("poly_a10_moe_dn_n16_q5_K", 64u) &&
                   ok_p("poly_a10_moe_dn_n16_q6_K", 64u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_n16_opt_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_a10_n16_opt_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kN16OptLibName, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_gu_direct_n16_opt_q4_K", 128u) &&
                   ok_p("poly_a10_moe_gu_direct_n16_opt_q5_K", 128u) &&
                   ok_p("poly_a10_moe_dn_n16_opt_q5_K", 64u) &&
                   ok_p("poly_a10_moe_dn_n16_opt_q6_K", 64u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_n16_v2_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_a10_n16_v2_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(
                    kN16V2LibName, src.c_str(), name, err, /*fast_math=*/false);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_gu_n16_v2_q4_K", 128u) &&
                   ok_p("poly_a10_moe_gu_n16_v2_q5_K", 128u) &&
                   ok_p("poly_a10_moe_dn_n16_v2_q5_K", 64u) &&
                   ok_p("poly_a10_moe_dn_n16_v2_q6_K", 64u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_n16_chained_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_a10_n16_chained_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(
                    kN16ChainedLibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            // r8 matches stock moe_a10_n16.metal (fast_math=false for bit-exact T=0 parity);
            // mb matches midbatch_a10_moe (fast_math=true).
            return ok_p("poly_a10_moe_chained_n16_q4_K_q5_K_r8", 128u, false) &&
                   ok_p("poly_a10_moe_chained_n16_q4_K_q6_K_r8", 128u, false) &&
                   ok_p("poly_a10_moe_chained_n16_q5_K_q5_K_r8", 128u, false) &&
                   ok_p("poly_a10_moe_chained_n16_q5_K_q6_K_r8", 128u, false) &&
                   ok_p("poly_a10_moe_chained_n16_q4_K_q5_K_mb", 128u, true) &&
                   ok_p("poly_a10_moe_chained_n16_q4_K_q6_K_mb", 128u, true) &&
                   ok_p("poly_a10_moe_chained_n16_q5_K_q5_K_mb", 128u, true) &&
                   ok_p("poly_a10_moe_chained_n16_q5_K_q6_K_mb", 128u, true) &&
                   ok_p("poly_a10_moe_dn_fallback_n16_q5_K_r8", 64u, false) &&
                   ok_p("poly_a10_moe_dn_fallback_n16_q6_K_r8", 64u, false) &&
                   ok_p("poly_a10_moe_dn_fallback_n16_q5_K_mb", 64u, true) &&
                   ok_p("poly_a10_moe_dn_fallback_n16_q6_K_mb", 64u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

void dispatch_chained_dn_fallback_impl(const char* fb_kname, const MoeA10ChainedArgs& a,
                                       const void* const* table, const void* group_buf,
                                       const void* mid_h, float* d_out, void* chained_sync,
                                       int count, uint32_t dn_tiles, size_t mid_b, size_t out_b,
                                       void* stream, bool fast_math) {
    const void* fb_ptrs[5] = {table, group_buf, mid_h, d_out, chained_sync};
    const gpu::metal::Access fb_modes[5] = {
        gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::RW};
    const size_t fb_sizes[5] = {
        0ULL, kernels::kMmvqIdsGroupBytes, mid_b, out_b, kChainedGridIndOff};
    const gpu::metal::Resources fb_res{fb_ptrs, 5u, true, table, fb_modes, fb_sizes, true};
    const bool prof_on = (__builtin_expect(metal_prof_any_active(), 0) != 0);
    if (prof_on) {
        // Conditional indirect fallback launches 0 threadgroups in normal non-timeout runs.
        metal_prof_hint(gpu::metal::ProfCat::NormElem, 16ULL, 0ULL);
    }
    const gpu::Error ind_rc = metal_detail::try_dispatch_indirect(
        kN16ChainedLibName, metal_detail::moe_a10_n16_chained_source(), fb_kname, a, stream,
        chained_sync, kChainedFbIndOff, 64u, fb_res,
        /*threadgroup_bytes=*/0u, fast_math);
    if (ind_rc != gpu::kSuccess) {
        if (ind_rc != gpu::kErrorUnsupported && gpu::peek_last_error() == ind_rc) {
            (void) gpu::get_last_error();
        }
        if (prof_on) {
            metal_prof_hint(gpu::metal::ProfCat::NormElem, 16ULL, 0ULL);
        }
        metal_detail::dispatch(kN16ChainedLibName, metal_detail::moe_a10_n16_chained_source(), fb_kname, a, stream,
                               {dn_tiles, uint32_t(count), 1u}, 64u, fb_res,
                               /*threadgroup_bytes=*/0u, fast_math);
    }
}

struct IqPipeSet {
    MTL::ComputePipelineState* gu_r1 = nullptr;
    MTL::ComputePipelineState* gu_r8 = nullptr;
    MTL::ComputePipelineState* gu_mb = nullptr;
    MTL::ComputePipelineState* dn_r1 = nullptr;
    MTL::ComputePipelineState* dn_r8 = nullptr;
    MTL::ComputePipelineState* dn_mb = nullptr;
};

struct MoeA10IqPipeCache {
    std::mutex mu;
    std::unordered_map<int, IqPipeSet> by_fmt;
};

MoeA10IqPipeCache& moe_a10_iq_pipe_cache() {
    static MoeA10IqPipeCache c;
    return c;
}

const std::string& moe_a10_iq_common_prefix() {
    static const std::string pfx =
        "#include <metal_stdlib>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\n"
        "using namespace mpp::tensor_ops;\n"
        "#define GGML_COMMON_DECL_METAL\n"
        "#define GGML_COMMON_IMPL_METAL\n" +
        metal_detail::read_source(STRATA_POLY_QUANT_COMMON);
    return pfx;
}

const std::string& moe_a10_iq_body_raw() {
    static const std::string body = metal_detail::read_source(STRATA_POLY_MOE_A10_IQ_SOURCE);
    return body;
}

void warm_iq_types_batch_impl(const std::vector<int>& req_types) {
    if (req_types.empty() || !moe_a10_ready()) return;
    auto& cache = moe_a10_iq_pipe_cache();
    std::vector<int> miss;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (int t : req_types) {
            if (!moe_a10_is_lowbit_type(t)) continue;
            if (cache.by_fmt.find(t) == cache.by_fmt.end()) miss.push_back(t);
        }
    }
    if (miss.empty()) return;
    std::sort(miss.begin(), miss.end());
    miss.erase(std::unique(miss.begin(), miss.end()), miss.end());

    std::string src = moe_a10_iq_common_prefix();
    src += "#define POLY_IQ_MULTI_INST 1\n";
    src += moe_a10_iq_body_raw();
    src += "\n";
    uint32_t mask = 0u;
    char line[256];
    for (int t : miss) {
        mask |= (1u << uint32_t(t & 31));
        for (const char* kind : {"gu_r1", "gu_r8", "gu_mb", "dn_r1", "dn_r8", "dn_mb"}) {
            std::snprintf(line, sizeof line,
                          "template [[host_name(\"poly_a10_moe_iq_%s_%d\")]] "
                          "kernel decltype(poly_a10_moe_iq_%s<%d>) poly_a10_moe_iq_%s<%d>;\n",
                          kind, t, kind, t, kind, t);
            src += line;
        }
    }
    char lib[64];
    std::snprintf(lib, sizeof lib, "poly_moe_a10_iq_m_%08x", mask);

    std::vector<std::pair<int, IqPipeSet>> built;
    built.reserve(miss.size());
    try {
        std::string err;
        for (int t : miss) {
            IqPipeSet set{};
            char kname[64];
            auto load_one = [&](const char* kind, uint32_t min_th) -> MTL::ComputePipelineState* {
                std::snprintf(kname, sizeof kname, "poly_a10_moe_iq_%s_%d", kind, t);
                auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), kname, err, false);
                return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
            };
            set.gu_r1 = load_one("gu_r1", 256u);
            set.gu_r8 = load_one("gu_r8", 256u);
            set.gu_mb = load_one("gu_mb", 256u);
            set.dn_r1 = load_one("dn_r1", 128u);
            set.dn_r8 = load_one("dn_r8", 128u);
            set.dn_mb = load_one("dn_mb", 128u);
            built.emplace_back(t, set);
        }
    } catch (...) {
        built.clear();
    }
    std::lock_guard<std::mutex> lk(cache.mu);
    for (const auto& kv : built) cache.by_fmt.emplace(kv.first, kv.second);
}

MTL::ComputePipelineState* moe_a10_iq_gu_pipe(int gu_type, int n_tok, uint32_t& out_th) noexcept {
    if (!moe_a10_is_lowbit_type(gu_type)) return nullptr;
    auto pick = [&](const IqPipeSet& s) -> MTL::ComputePipelineState* {
        if (n_tok <= 1) { out_th = 256u; return s.gu_r1; }
        if (n_tok <= 8) { out_th = 256u; return s.gu_r8; }
        out_th = 256u;
        return s.gu_mb;
    };
    auto& cache = moe_a10_iq_pipe_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.by_fmt.find(gu_type);
        if (it != cache.by_fmt.end()) return pick(it->second);
    }
    warm_iq_types_batch_impl({gu_type});
    std::lock_guard<std::mutex> lk(cache.mu);
    auto it = cache.by_fmt.find(gu_type);
    return (it != cache.by_fmt.end()) ? pick(it->second) : nullptr;
}

MTL::ComputePipelineState* moe_a10_iq_dn_pipe(int d_type, int n_tok_eff) noexcept {
    if (!moe_a10_is_lowbit_type(d_type)) return nullptr;
    auto pick = [&](const IqPipeSet& s) -> MTL::ComputePipelineState* {
        if (n_tok_eff <= 1) return s.dn_r1;
        if (n_tok_eff <= 8) return s.dn_r8;
        return s.dn_mb;
    };
    auto& cache = moe_a10_iq_pipe_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.by_fmt.find(d_type);
        if (it != cache.by_fmt.end()) return pick(it->second);
    }
    warm_iq_types_batch_impl({d_type});
    std::lock_guard<std::mutex> lk(cache.mu);
    auto it = cache.by_fmt.find(d_type);
    return (it != cache.by_fmt.end()) ? pick(it->second) : nullptr;
}

}  // namespace

namespace metal_detail {

const std::string& moe_a10_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_SOURCE);
    return src;
}

const std::string& moe_a10_n16_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_N16_SOURCE);
    return src;
}

const std::string& moe_a10_n16_opt_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_N16_OPT_SOURCE);
    return src;
}

const std::string& moe_a10_n16_v2_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_N16_V2_SOURCE);
    return src;
}

const std::string& moe_a10_n16_chained_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_N16_CHAINED_SOURCE);
    return src;
}

std::string moe_a10_iq_source(int fmt) {
    char defs[64];
    std::snprintf(defs, sizeof defs, "#define POLY_IQ_FMT %d\n", fmt);
    return moe_a10_iq_common_prefix() + defs + moe_a10_iq_body_raw();
}

size_t moe_a10_warmed_n16_pipelines_for_test() noexcept {
    return g_warmed_n16_pipelines.load(std::memory_order_relaxed);
}

size_t moe_a10_warmed_n16_opt_pipelines_for_test() noexcept {
    return g_warmed_n16_opt_pipelines.load(std::memory_order_relaxed);
}

size_t moe_a10_warmed_n16_v2_pipelines_for_test() noexcept {
    return g_warmed_n16_v2_pipelines.load(std::memory_order_relaxed);
}

size_t moe_a10_scratch_allocated_bytes() noexcept {
    return moe_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

size_t moe_a10_chained_sync_scratch_bytes() noexcept {
    return moe_a10_scratch().chained_alloc_bytes.load(std::memory_order_relaxed);
}

size_t moe_a10_v2_ind_scratch_bytes() noexcept {
    return moe_a10_scratch().sep_ind_alloc_bytes.load(std::memory_order_relaxed);
}

const uint32_t* moe_a10_v2_ind_host_view_for_test() noexcept {
    auto& sc = moe_a10_scratch();
    if (!sc.sep_ind_ready.load(std::memory_order_acquire) || !sc.sep_ind) return nullptr;
    return static_cast<const uint32_t*>(gpu::host_view(sc.sep_ind));
}

const uint32_t* moe_a10_chained_sync_host_view_for_test(size_t* out_u32_count) noexcept {
    auto& sc = moe_a10_scratch();
    if (!sc.chained_ready.load(std::memory_order_acquire) || !sc.chained_sync) {
        if (out_u32_count) *out_u32_count = 0u;
        return nullptr;
    }
    void* hv = gpu::host_view(sc.chained_sync);
    if (!hv) {
        if (out_u32_count) *out_u32_count = 0u;
        return nullptr;
    }
    // Exposes the self-resetting sync + fb_mask + fb_ind words [0 .. kChainedGridIndOff).
    if (out_u32_count) *out_u32_count = kChainedGridIndOff / sizeof(uint32_t);
    return static_cast<const uint32_t*>(hv);
}

const uint32_t* moe_a10_chained_grid_ind_host_view_for_test() noexcept {
    auto& sc = moe_a10_scratch();
    if (!sc.chained_ready.load(std::memory_order_acquire) || !sc.chained_sync) return nullptr;
    void* hv = gpu::host_view(sc.chained_sync);
    if (!hv) return nullptr;
    return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(hv) + kChainedGridIndOff);
}

void moe_a10_group_sort_desc_raw(const int32_t* ids, int count, void* group_buf, void* stream,
                                 uint32_t* chained_ind, uint32_t chained_slots,
                                 uint32_t ind_gu_tiles, uint32_t ind_dn_tiles) {
    if (!ids || !group_buf || count <= 0 || count > 256) return;
    const bool write_sep = (chained_ind != nullptr && ind_gu_tiles > 0u && ind_dn_tiles > 0u);
    const bool write_chained = (!write_sep && chained_ind != nullptr && chained_slots > 0u);
    const bool write_ind = write_sep || write_chained;
    const size_t ind_b = write_sep ? 32ULL : 16ULL;

    MoeA10GroupArgs a{};
    a.p[0] = ids;
    a.p[1] = group_buf;
    a.p[2] = write_ind ? chained_ind : nullptr;
    a.count = count;
    a.chained_slots = write_chained ? chained_slots : 0u;
    a.ind_gu_tiles = write_sep ? ind_gu_tiles : 0u;
    a.ind_dn_tiles = write_sep ? ind_dn_tiles : 0u;

    const size_t ids_b = 4ULL * size_t(count);
    const size_t grp_b = kernels::kMmvqIdsGroupBytes;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem,
                        uint64_t(ids_b + grp_b + (write_ind ? ind_b : 0ULL)), 0ULL);
    }
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {ids_b, grp_b, ind_b};
    dispatch(kLibName, moe_a10_source(), "poly_a10_moe_group_sort_desc", a, stream,
             {1u, 1u, 1u}, 256u, {a.p, write_ind ? 3u : 2u, true, nullptr, modes, sizes});
}

bool moe_a10_gu_direct_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                           const void* group_buf, const void* x_h, void* mid_h,
                           int n_embd, int n_ff_exp, int n_tok, int count, int n_used, void* stream,
                           bool planar_moe_n16, bool use_ind_v2) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = moe_a10_type_tag(gu_type);
    if (!tag || !table || !group_buf || !x_h || !mid_h) return false;
    if (n_tok <= 0 || count <= 0 || count > 256 || n_used < 1 || int64_t(count) > int64_t(n_tok) * int64_t(n_used)) {
        return false;
    }
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 1) return false;
    const bool use_opt = planar_moe_n16 && metal_moe_n16_adaptive_enabled();
    const bool use_v2 = planar_moe_n16 && !use_opt && metal_moe_n16_v2_enabled() && moe_a10_n16_v2_ready();
    if (planar_moe_n16) {
        if ((gu_type != 12 && gu_type != 13) || (n_ff_exp & 15) != 0) return false;
        if ((gate_off & 15ULL) != 0ULL || (up_off & 15ULL) != 0ULL) return false;
        if (!use_opt && !use_v2 && !moe_a10_n16_ready()) return false;
    } else {
        metal_planar_moe_n16_guard_table("moe_a10_gu_direct_raw", gu_type, table, gate_off, 1, nullptr);
        metal_planar_moe_n16_guard_table("moe_a10_gu_direct_raw", gu_type, table, up_off, 1, nullptr);
        if (!moe_a10_offset_aligned(gu_type, gate_off) || !moe_a10_offset_aligned(gu_type, up_off)) return false;
    }

    const uint64_t row_bytes = quant::row_bytes(gu_type, n_embd);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = x_h;
    a.p[3] = mid_h;
    a.row_bytes = row_bytes;
    a.w_off = gate_off;
    a.up_off = up_off;
    a.ni = n_embd;
    a.no = n_ff_exp;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t x_b   = size_t(n_tok) * size_t(n_embd) * 2ULL;
    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const bool prof_on = (__builtin_expect(metal_prof_any_active(), 0) != 0);
    uint64_t prof_bytes = 0ULL;
    const uint64_t prof_flops = 4ULL * uint64_t(count) * uint64_t(n_embd) * uint64_t(n_ff_exp);
    if (prof_on) {
        const uint64_t w_b = moe_weight_bytes_euniq(
            2ULL * row_bytes * uint64_t(n_ff_exp), prof_n_expert_hint(), n_used, n_tok, count);
        prof_bytes = w_b + uint64_t(x_b) + uint64_t(mid_b);
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode, prof_bytes, prof_flops);
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, x_b, mid_b};

    if (planar_moe_n16) {
        if (use_opt) {
            const int grid_y = midbatch_a10_icb_grid_y(n_tok, count, metal_midbatch_a10_enabled());
            a.n_groups_cap = grid_y;
            const char* kname = (gu_type == 12) ? "poly_a10_moe_gu_direct_n16_opt_q4_K"
                                                : "poly_a10_moe_gu_direct_n16_opt_q5_K";
            dispatch(kN16OptLibName, moe_a10_n16_opt_source(), kname, a, stream,
                     {uint32_t(n_ff_exp / 16), uint32_t(grid_y), 1u}, 128u,
                     {a.p, 4u, true, table, modes, sizes, true});
        } else if (use_v2) {
            const char* kname_v2 = (gu_type == 12) ? "poly_a10_moe_gu_n16_v2_q4_K"
                                                   : "poly_a10_moe_gu_n16_v2_q5_K";
            const gpu::metal::Resources res{a.p, 4u, true, table, modes, sizes, true};
            auto& sc = moe_a10_scratch();
            void* const sep_ind = sc.sep_ind_ready.load(std::memory_order_acquire) ? sc.sep_ind : nullptr;
            bool dispatched = false;
            if (use_ind_v2 && sep_ind != nullptr) {
                const gpu::Error ind_rc = try_dispatch_indirect(
                    kN16V2LibName, moe_a10_n16_v2_source(), kname_v2, a, stream,
                    sep_ind, /*indirect_offset=*/0u, 128u, res,
                    /*threadgroup_bytes=*/0u, /*fast_math=*/false);
                if (ind_rc == gpu::kSuccess) {
                    dispatched = true;
                } else {
                    if (ind_rc != gpu::kErrorUnsupported && gpu::peek_last_error() == ind_rc) {
                        (void) gpu::get_last_error();
                    }
                    if (prof_on) {
                        metal_prof_hint(gpu::metal::ProfCat::GemvDecode, prof_bytes, prof_flops);
                    }
                }
            }
            if (!dispatched) {
                dispatch(kN16V2LibName, moe_a10_n16_v2_source(), kname_v2, a, stream,
                         {uint32_t(n_ff_exp / 16), uint32_t(count), 1u}, 128u, res,
                         /*threadgroup_bytes=*/0u, /*fast_math=*/false);
            }
        } else {
            const char* kname = (gu_type == 12) ? "poly_a10_moe_gu_direct_n16_q4_K" : "poly_a10_moe_gu_direct_n16_q5_K";
            dispatch(kN16LibName, moe_a10_n16_source(), kname, a, stream,
                     {uint32_t(n_ff_exp / 16), uint32_t(count), 1u}, 128u,
                     {a.p, 4u, true, table, modes, sizes, true});
        }
    } else if (moe_a10_is_lowbit_type(gu_type)) {
        uint32_t th = 256u;
        MTL::ComputePipelineState* pipe = moe_a10_iq_gu_pipe(gu_type, n_tok, th);
        if (!pipe) return false;
        dispatch_with_pipeline(pipe, a, stream,
                               {uint32_t((n_ff_exp + 15) / 16), uint32_t(count), 1u}, th,
                               {a.p, 4u, true, table, modes, sizes, true}, /*threadgroup_bytes=*/0u);
    } else {
        char kname[48];
        std::snprintf(kname, sizeof kname, "poly_a10_moe_gu_direct_%s", tag);
        dispatch(kLibName, moe_a10_source(), kname, a, stream,
                 {uint32_t((n_ff_exp + 15) / 16), uint32_t(count), 1u}, 256u,
                 {a.p, 4u, true, table, modes, sizes, true});
    }
    return true;
}

bool moe_a10_down_raw(int d_type, const void* const* table, uint64_t down_off,
                      const void* group_buf, const void* mid_h, float* d_out,
                      int n_ff_exp, int n_embd, int count, int n_used, void* stream,
                      bool planar_q6_n8, bool planar_moe_n16, bool use_ind_v2) {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_q6_n8 && planar_moe_n16) return false;
    const char* tag = moe_a10_type_tag(d_type);
    if (!tag || !table || !group_buf || !mid_h || !d_out) return false;
    if (count <= 0 || count > 256 || n_used < 1) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 1) return false;
    const bool use_opt = planar_moe_n16 && metal_moe_n16_adaptive_enabled();
    const bool use_midbatch_dn = planar_moe_n16 && !moe_n16_adaptive_explicitly_off() && metal_midbatch_a10_enabled();
    const int n_tok_eff = std::max(1, (count + n_used - 1) / n_used);
    bool dispatch_midbatch_dn = false;
    bool use_v2 = false;
    if (planar_moe_n16) {
        if ((d_type != 13 && d_type != 14) || (n_embd & 15) != 0 || (down_off & 15ULL) != 0ULL) return false;
        dispatch_midbatch_dn = use_midbatch_dn && n_tok_eff >= 12 && metal_detail::midbatch_a10_moe_ready();
        use_v2 = !dispatch_midbatch_dn && !use_opt && metal_moe_n16_v2_enabled() && moe_a10_n16_v2_ready();
        if (!dispatch_midbatch_dn && !use_opt && !use_v2 && !moe_a10_n16_ready()) return false;
    } else {
        metal_planar_moe_n16_guard_table("moe_a10_down_raw", d_type, table, down_off, 1, nullptr);
        if (planar_q6_n8) {
            if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
        } else if (!moe_a10_offset_aligned(d_type, down_off)) {
            return false;
        }
    }

    const uint64_t row_bytes = quant::row_bytes(d_type, n_ff_exp);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = mid_h;
    a.p[3] = d_out;
    a.row_bytes = row_bytes;
    a.w_off = down_off;
    a.up_off = 0ULL;
    a.ni = n_ff_exp;
    a.no = n_embd;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const size_t out_b = size_t(count) * size_t(n_embd) * 4ULL;
    const bool prof_on = (__builtin_expect(metal_prof_any_active(), 0) != 0);
    uint64_t prof_bytes = 0ULL;
    const uint64_t prof_flops = 2ULL * uint64_t(count) * uint64_t(n_ff_exp) * uint64_t(n_embd);
    if (prof_on) {
        const auto mh = prof_moe_hint();
        const int n_tok = (mh.n_tok > 0) ? mh.n_tok : std::max(1, (count + n_used - 1) / n_used);
        const uint64_t w_b = moe_weight_bytes_euniq(
            row_bytes * uint64_t(n_embd), mh.n_expert, n_used, n_tok, count);
        prof_bytes = w_b + uint64_t(mid_b) + uint64_t(out_b);
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode, prof_bytes, prof_flops);
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, mid_b, out_b};

    if (planar_moe_n16) {
        if (dispatch_midbatch_dn) {
            const int grid_y = use_opt ? midbatch_a10_icb_grid_y(n_tok_eff, count, true) : count;
            a.n_groups_cap = grid_y;
            const char* kname = (d_type == 13) ? "poly_a10_moe_dn_n16_midbatch_tm16_q5_K"
                                               : "poly_a10_moe_dn_n16_midbatch_tm16_q6_K";
            dispatch(metal_detail::kMidbatchMoeLibName, metal_detail::midbatch_a10_moe_source(),
                     kname, a, stream,
                     {uint32_t(n_embd / 16), uint32_t(grid_y), 1u}, 64u,
                     {a.p, 4u, true, table, modes, sizes, true},
                     /*threadgroup_bytes=*/0u, /*fast_math=*/true);
        } else if (use_opt) {
            const int grid_y = midbatch_a10_icb_grid_y(n_tok_eff, count, metal_midbatch_a10_enabled());
            a.n_groups_cap = grid_y;
            const char* kname = (d_type == 13) ? "poly_a10_moe_dn_n16_opt_q5_K"
                                               : "poly_a10_moe_dn_n16_opt_q6_K";
            dispatch(kN16OptLibName, moe_a10_n16_opt_source(), kname, a, stream,
                     {uint32_t(n_embd / 16), uint32_t(grid_y), 1u}, 64u,
                     {a.p, 4u, true, table, modes, sizes, true});
        } else if (use_v2) {
            const char* kname_v2 = (d_type == 13) ? "poly_a10_moe_dn_n16_v2_q5_K"
                                                  : "poly_a10_moe_dn_n16_v2_q6_K";
            const gpu::metal::Resources res{a.p, 4u, true, table, modes, sizes, true};
            auto& sc = moe_a10_scratch();
            void* const sep_ind = sc.sep_ind_ready.load(std::memory_order_acquire) ? sc.sep_ind : nullptr;
            bool dispatched = false;
            if (use_ind_v2 && sep_ind != nullptr) {
                const gpu::Error ind_rc = try_dispatch_indirect(
                    kN16V2LibName, moe_a10_n16_v2_source(), kname_v2, a, stream,
                    sep_ind, /*indirect_offset=*/16u, 64u, res,
                    /*threadgroup_bytes=*/0u, /*fast_math=*/false);
                if (ind_rc == gpu::kSuccess) {
                    dispatched = true;
                } else {
                    if (ind_rc != gpu::kErrorUnsupported && gpu::peek_last_error() == ind_rc) {
                        (void) gpu::get_last_error();
                    }
                    if (prof_on) {
                        metal_prof_hint(gpu::metal::ProfCat::GemvDecode, prof_bytes, prof_flops);
                    }
                }
            }
            if (!dispatched) {
                dispatch(kN16V2LibName, moe_a10_n16_v2_source(), kname_v2, a, stream,
                         {uint32_t(n_embd / 16), uint32_t(count), 1u}, 64u, res,
                         /*threadgroup_bytes=*/0u, /*fast_math=*/false);
            }
        } else {
            const char* kname = (d_type == 13) ? "poly_a10_moe_dn_n16_q5_K" : "poly_a10_moe_dn_n16_q6_K";
            dispatch(kN16LibName, moe_a10_n16_source(), kname, a, stream,
                     {uint32_t(n_embd / 16), uint32_t(count), 1u}, 64u,
                     {a.p, 4u, true, table, modes, sizes, true});
        }
    } else if (!planar_q6_n8 && moe_a10_is_lowbit_type(d_type)) {
        MTL::ComputePipelineState* pipe = moe_a10_iq_dn_pipe(d_type, n_tok_eff);
        if (!pipe) return false;
        dispatch_with_pipeline(pipe, a, stream,
                               {uint32_t((n_embd + 31) / 32), uint32_t(count), 1u}, 128u,
                               {a.p, 4u, true, table, modes, sizes, true}, /*threadgroup_bytes=*/0u);
    } else {
        char kname[64];
        if (planar_q6_n8) {
            std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_n8_q6_K");
        } else {
            std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_%s", tag);
        }
        dispatch(kLibName, moe_a10_source(), kname, a, stream,
                 {uint32_t((n_embd + 15) / 16), uint32_t(count), 1u}, 64u,
                 {a.p, 4u, true, table, modes, sizes, true});
    }
    return true;
}

bool moe_a10_gu_dn_chained_raw(int gu_type, int d_type, const void* const* table,
                               uint64_t gate_off, uint64_t up_off, uint64_t down_off,
                               const void* group_buf, const void* x_h, void* mid_h, float* d_out,
                               int n_embd, int n_ff_exp, int n_tok, int count, int n_used,
                               void* stream, bool use_midbatch, bool run_fallback, uint32_t max_poll,
                               bool use_indirect_grid) {
    if (!metal_moe_a10_enabled()) return false;
    const char* kname = moe_a10_chained_kernel_name(gu_type, d_type, use_midbatch);
    const char* fb_kname = moe_a10_dn_fallback_kernel_name(d_type, use_midbatch);
    if (!kname || !fb_kname || !table || !group_buf || !x_h || !mid_h || !d_out) return false;
    if (n_tok <= 0 || count <= 0 || count > 256 || n_used < 1 ||
        int64_t(count) > int64_t(n_tok) * int64_t(n_used)) {
        return false;
    }
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if ((gate_off & 15ULL) != 0ULL || (up_off & 15ULL) != 0ULL || (down_off & 15ULL) != 0ULL) return false;
    const uint32_t gu_tiles = uint32_t(n_ff_exp / 16);
    const uint32_t dn_tiles = uint32_t(n_embd / 16);
    if (gu_tiles == 0u || dn_tiles == 0u || (gu_tiles + dn_tiles) >= 65536u) return false;
    if (uint64_t(count) * uint64_t(dn_tiles) > kChainedFbMaskWords) return false;
    if (!moe_a10_n16_chained_ready()) return false;

    auto& sc = moe_a10_scratch();
    if (!sc.ensure_chained(stream) || !sc.chained_sync) return false;

    auto* sync_base = static_cast<uint8_t*>(sc.chained_sync);
    MoeA10ChainedArgs a{};
    a.table       = table;
    a.grp         = group_buf;
    a.x_in        = x_h;
    a.mid_h_coh   = mid_h;
    a.d_out       = d_out;
    a.sync        = reinterpret_cast<uint32_t*>(sync_base);
    a.fb_mask     = reinterpret_cast<uint32_t*>(sync_base + kChainedFbMaskOff);
    a.fb_ind      = reinterpret_cast<uint32_t*>(sync_base + kChainedFbIndOff);
    a.gate_off    = gate_off;
    a.up_off      = up_off;
    a.down_off    = down_off;
    a.n_embd      = n_embd;
    a.n_ff        = n_ff_exp;
    a.n_used      = n_used;
    a.gu_tiles    = gu_tiles;
    a.dn_tiles    = dn_tiles;
    a.max_poll    = max_poll;

    const bool fast_math = use_midbatch;
    const size_t x_b   = size_t(n_tok) * size_t(n_embd) * 2ULL;
    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const size_t out_b = size_t(count) * size_t(n_embd) * 4ULL;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        const uint64_t gu_rb = quant::row_bytes(gu_type, n_embd);
        const uint64_t dn_rb = quant::row_bytes(d_type, n_ff_exp);
        const uint64_t w_b = moe_weight_bytes_euniq(
            2ULL * gu_rb * uint64_t(n_ff_exp) + dn_rb * uint64_t(n_embd),
            prof_n_expert_hint(), n_used, n_tok, count);
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                        w_b + uint64_t(x_b) + 2ULL * uint64_t(mid_b) + uint64_t(out_b),
                        6ULL * uint64_t(count) * uint64_t(n_embd) * uint64_t(n_ff_exp));
    }

    const void* ptrs[6] = {table, group_buf, x_h, mid_h, d_out, sc.chained_sync};
    const gpu::metal::Access modes[6] = {
        gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::RW};
    const size_t sizes[6] = {
        0ULL, kernels::kMmvqIdsGroupBytes, x_b, mid_b, out_b, kChainedGridIndOff};
    const gpu::metal::Resources chained_res{ptrs, 6u, true, table, modes, sizes, true};

    if (use_indirect_grid) {
        // dispatch_indirect automatically tracks [kChainedGridIndOff, kChainedGridIndOff+12) as Access::R,
        // guaranteeing a device-visibility barrier after route_group_desc / group_sort_desc wrote grid_ind.
        // Fail closed back to separate GU/DN rather than launching slow direct {count, gu+dn, 1}.
        const gpu::Error ind_rc = try_dispatch_indirect(
            kN16ChainedLibName, moe_a10_n16_chained_source(), kname, a, stream,
            sc.chained_sync, kChainedGridIndOff, 128u, chained_res,
            /*threadgroup_bytes=*/0u, fast_math);
        if (ind_rc != gpu::kSuccess) {
            if (ind_rc != gpu::kErrorUnsupported && gpu::peek_last_error() == ind_rc) {
                (void) gpu::get_last_error();
            }
            return false;
        }
    } else {
        dispatch(kN16ChainedLibName, moe_a10_n16_chained_source(), kname, a, stream,
                 {uint32_t(count), gu_tiles + dn_tiles, 1u}, 128u, chained_res,
                 /*threadgroup_bytes=*/0u, fast_math);
    }

    if (run_fallback) {
        dispatch_chained_dn_fallback_impl(fb_kname, a, table, group_buf, mid_h, d_out,
                                          sc.chained_sync, count, dn_tiles, mid_b, out_b,
                                          stream, fast_math);
    }
    return true;
}

bool moe_a10_gu_dn_chained_fallback_raw(int d_type, const void* const* table, uint64_t down_off,
                                        const void* group_buf, const void* mid_h, float* d_out,
                                        int n_embd, int n_ff_exp, int count, int n_used,
                                        void* stream, bool use_midbatch) {
    if (!metal_moe_a10_enabled()) return false;
    const char* fb_kname = moe_a10_dn_fallback_kernel_name(d_type, use_midbatch);
    if (!fb_kname || !table || !group_buf || !mid_h || !d_out) return false;
    if (count <= 0 || count > 256 || n_used < 1) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if ((down_off & 15ULL) != 0ULL) return false;
    const uint32_t gu_tiles = uint32_t(n_ff_exp / 16);
    const uint32_t dn_tiles = uint32_t(n_embd / 16);
    if (gu_tiles == 0u || dn_tiles == 0u || (gu_tiles + dn_tiles) >= 65536u) return false;
    if (uint64_t(count) * uint64_t(dn_tiles) > kChainedFbMaskWords) return false;
    if (!moe_a10_n16_chained_ready()) return false;

    auto& sc = moe_a10_scratch();
    if (!sc.chained_ready.load(std::memory_order_acquire) || !sc.chained_sync) return false;

    auto* sync_base = static_cast<uint8_t*>(sc.chained_sync);
    MoeA10ChainedArgs a{};
    a.table       = table;
    a.grp         = group_buf;
    a.mid_h_coh   = const_cast<void*>(mid_h);
    a.d_out       = d_out;
    a.sync        = reinterpret_cast<uint32_t*>(sync_base);
    a.fb_mask     = reinterpret_cast<uint32_t*>(sync_base + kChainedFbMaskOff);
    a.fb_ind      = reinterpret_cast<uint32_t*>(sync_base + kChainedFbIndOff);
    a.down_off    = down_off;
    a.n_embd      = n_embd;
    a.n_ff        = n_ff_exp;
    a.n_used      = n_used;
    a.gu_tiles    = gu_tiles;
    a.dn_tiles    = dn_tiles;

    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const size_t out_b = size_t(count) * size_t(n_embd) * 4ULL;
    dispatch_chained_dn_fallback_impl(fb_kname, a, table, group_buf, mid_h, d_out,
                                      sc.chained_sync, count, dn_tiles, mid_b, out_b,
                                      stream, /*fast_math=*/use_midbatch);
    return true;
}

bool moe_a10_offset_aligned(int type, uint64_t off) noexcept {
    switch (type) {
    case 12:
    case 13:
    case 23:
        return (off & 7ULL) == 0ULL;
    case 10:
    case 11:
    case 14:
    case 16:
    case 17:
    case 18:
    case 21:
    case 22:
        return (off & 1ULL) == 0ULL;
    default:
        return false;
    }
}

}  // namespace metal_detail

bool metal_moe_a10_enabled() noexcept {
    if (!metal_dense_a10_enabled()) return false;
    return moe_a10_ready();
}

bool metal_moe_a10_q3_enabled() noexcept {
    if (!metal_moe_a10_enabled()) return false;
    const int ov = g_override_moe_a10_q3.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_MOE_A10_Q3");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().moe_a10_q3;
}

void metal_moe_a10_set_q3_override(int v) noexcept {
    g_override_moe_a10_q3.store(v, std::memory_order_relaxed);
}

void warm_moe_a10_iq_types(const std::vector<int>& types) {
    if (!metal_moe_a10_q3_enabled() || types.empty()) return;
    std::vector<int> valid;
    valid.reserve(types.size());
    for (int t : types) {
        if (moe_a10_is_lowbit_type(t)) valid.push_back(t);
    }
    if (valid.empty()) return;
    (void) moe_a10_scratch().ensure(nullptr);
    warm_iq_types_batch_impl(valid);
}

bool metal_moe_n16_adaptive_flag_on() noexcept {
    const int ov = g_override_moe_n16_adaptive.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return moe_n16_adaptive_env_tri() == 1;
}

void metal_moe_n16_adaptive_set_override(int v) noexcept {
    g_override_moe_n16_adaptive.store(v, std::memory_order_relaxed);
}

bool metal_moe_n16_adaptive_enabled() noexcept {
    if (!metal_moe_n16_adaptive_flag_on()) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (!metal_moe_a10_enabled()) return false;
    try {
        if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    } catch (...) {
        return false;
    }
    return moe_a10_n16_opt_ready();
}

bool metal_moe_n16_v2_flag_on() noexcept {
    const int ov = g_override_moe_n16_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return !metal_detail::metal_force_m3_enabled() &&
           !metal_moe_n16_adaptive_flag_on() &&
           metal_detail::metal_tier_defaults_now().moe_n16_v2_ind;
}

void metal_moe_n16_v2_set_override(int v) noexcept {
    g_override_moe_n16_v2.store(v, std::memory_order_relaxed);
}

bool metal_moe_n16_v2_enabled() noexcept {
    if (!metal_moe_a10_enabled()) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    const int ov = g_override_moe_n16_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return !metal_moe_n16_adaptive_enabled() &&
           metal_detail::metal_tier_defaults_now().moe_n16_v2_ind;
}

bool metal_moe_a10_n16_v2_fits(int gu_type, int d_type, int n_embd, int n_ff_exp,
                               int n_tok, int n_used, bool planar_moe_n16) noexcept {
    if (!planar_moe_n16) return false;
    if (!metal_moe_n16_v2_enabled()) return false;
    if (metal_moe_n16_adaptive_enabled()) return false;
    if (!gpu::metal::mtl4_active()) return false;
    if ((gu_type != 12 && gu_type != 13) || (d_type != 13 && d_type != 14)) return false;
    if (n_tok < metal_a10_small_n_moe_min_rows() || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    return moe_a10_n16_v2_ready();
}

uint32_t* metal_moe_a10_v2_ind_ptr(void* stream) noexcept {
    auto& sc = moe_a10_scratch();
    if (!sc.ensure_sep_ind(stream) || !sc.sep_ind) return nullptr;
    return static_cast<uint32_t*>(sc.sep_ind);
}

void warm_moe_a10_pipelines() {
    if (!metal_moe_a10_enabled()) return;
    static const bool warmed_pipes = [] {
        const auto& src = metal_detail::moe_a10_source();
        std::string err;
        static constexpr const char* kKernels[] = {
            "poly_a10_moe_group_sort_desc",
            "poly_a10_moe_gu_direct_q4_K",
            "poly_a10_moe_gu_direct_q5_K",
            "poly_a10_moe_gu_direct_q6_K",
            "poly_a10_moe_dn_q4_K",
            "poly_a10_moe_dn_q5_K",
            "poly_a10_moe_dn_q6_K",
        };
        for (const char* k : kKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        return true;
    }();
    (void) warmed_pipes;
    if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
        static const bool warmed_n8 = [] {
            const auto& src = metal_detail::moe_a10_source();
            std::string err;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dn_n8_q6_K", err);
            return true;
        }();
        (void) warmed_n8;
    }
    if (metal_planar_moe_n16_enabled()) {
        if (metal_moe_n16_adaptive_flag_on() && !metal_detail::metal_force_m3_enabled()) {
            static const bool warmed_n16_opt = [] {
                const auto& src = metal_detail::moe_a10_n16_opt_source();
                std::string err;
                size_t ok_n = 0;
                for (const char* k : {"poly_a10_moe_gu_direct_n16_opt_q4_K", "poly_a10_moe_gu_direct_n16_opt_q5_K",
                                      "poly_a10_moe_dn_n16_opt_q5_K", "poly_a10_moe_dn_n16_opt_q6_K"}) {
                    if (strata::poly::metal_detail::pipeline(kN16OptLibName, src.c_str(), k, err) != nullptr) ++ok_n;
                }
                g_warmed_n16_opt_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
                return true;
            }();
            (void) warmed_n16_opt;
        } else {
            static const bool warmed_n16 = [] {
                const auto& src = metal_detail::moe_a10_n16_source();
                std::string err;
                size_t ok_n = 0;
                for (const char* k : {"poly_a10_moe_gu_direct_n16_q4_K", "poly_a10_moe_gu_direct_n16_q5_K",
                                      "poly_a10_moe_dn_n16_q5_K", "poly_a10_moe_dn_n16_q6_K"}) {
                    if (strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), k, err) != nullptr) ++ok_n;
                }
                g_warmed_n16_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
                return true;
            }();
            (void) warmed_n16;
        }
        if (metal_midbatch_a10_enabled() && !moe_n16_adaptive_explicitly_off()) {
            std::string err;
            metal_detail::warm_midbatch_a10_moe_pipelines(err);
        }
        if (metal_moe_n16_v2_enabled()) {
            static const bool warmed_n16_v2 = [] {
                const auto& src = metal_detail::moe_a10_n16_v2_source();
                std::string err;
                size_t ok_n = 0;
                for (const char* k : {"poly_a10_moe_gu_n16_v2_q4_K", "poly_a10_moe_gu_n16_v2_q5_K",
                                      "poly_a10_moe_dn_n16_v2_q5_K", "poly_a10_moe_dn_n16_v2_q6_K"}) {
                    if (strata::poly::metal_detail::pipeline(
                            kN16V2LibName, src.c_str(), k, err, /*fast_math=*/false) != nullptr) {
                        ++ok_n;
                    }
                }
                g_warmed_n16_v2_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
                return true;
            }();
            (void) warmed_n16_v2;
            if (moe_a10_n16_v2_ready() && gpu::metal::mtl4_active()) {
                (void) moe_a10_scratch().ensure_sep_ind(nullptr);
            }
        }
        // Pre-warm chained pipelines and allocate chained_sync before graph capture strictly
        // when the full runtime gate (including mtl4_active()) allows chained dispatch;
        // Metal 3 / STRATA_METAL_MTL4=0 / STRATA_METAL_AUTOTUNE=0 / STRATA_METAL_FORCE_M3=1 /
        // non-Ultra tiers stay strictly 0 B / 0 chained compiles.
        if (metal_detail::moe_a10_chained_tier_allowed(
                metal_detail::hw_topo(),
                metal_detail::metal_autotune_enabled(),
                metal_detail::metal_force_m3_enabled(),
                gpu::metal::mtl4_active(),
                metal_moe_n16_adaptive_flag_on())) {
            (void) moe_a10_n16_chained_ready();
            (void) moe_a10_scratch().ensure_chained(nullptr);
        }
    }
    (void) moe_a10_scratch().ensure();
}

bool metal_moe_a10_fits(int gu_type, int d_type, int n_embd, int n_ff_exp, int n_tok, int n_used,
                        bool planar_moe_n16) noexcept {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_moe_n16) {
        if ((gu_type != 12 && gu_type != 13) || (d_type != 13 && d_type != 14)) return false;
        if (!metal_moe_n16_adaptive_enabled() &&
            !(metal_moe_n16_v2_enabled() && moe_a10_n16_v2_ready()) &&
            !moe_a10_n16_ready()) {
            return false;
        }
    } else {
        if (!moe_a10_type_tag(gu_type) || !moe_a10_type_tag(d_type)) return false;
    }
    if (n_tok < metal_a10_small_n_moe_min_rows() || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    return true;
}

void metal_moe_a10_group_sort_desc(const int32_t* ids, int count, void* group_buf, void* stream,
                                   uint32_t* chained_ind, uint32_t chained_slots,
                                   uint32_t ind_gu_tiles, uint32_t ind_dn_tiles) {
    if (!metal_moe_a10_enabled()) return;
    metal_detail::moe_a10_group_sort_desc_raw(ids, count, group_buf, stream, chained_ind, chained_slots,
                                              ind_gu_tiles, ind_dn_tiles);
}

bool metal_moe_a10_gu(int gu_type, const void* const* table, uint64_t up_off, const void* group_buf,
                      const void* x_h, int n_embd, int n_ff_exp, int n_tok, int n_used, void* stream,
                      bool planar_moe_n16, bool use_ind_v2) {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_moe_n16) {
        if (gu_type != 12 && gu_type != 13) return false;
    } else if (!moe_a10_type_tag(gu_type)) {
        return false;
    }
    if (!table || !group_buf || !x_h || n_tok < 1 || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (planar_moe_n16 ? ((up_off & 15ULL) != 0ULL) : !moe_a10_offset_aligned(gu_type, up_off)) return false;

    auto& sc = moe_a10_scratch();
    if (!sc.ensure(stream) || !sc.mid_h) return false;
    return metal_detail::moe_a10_gu_direct_raw(gu_type, table, 0ULL, up_off, group_buf, x_h, sc.mid_h,
                                               n_embd, n_ff_exp, n_tok, int(rr), n_used, stream,
                                               planar_moe_n16, use_ind_v2);
}

bool metal_moe_a10_down(int d_type, const void* const* table, uint64_t down_off, const void* group_buf,
                        float* d_out, int n_ff_exp, int n_embd, int n_tok, int n_used, void* stream,
                        bool planar_q6_n8, bool planar_moe_n16, bool use_ind_v2) {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_q6_n8 && planar_moe_n16) return false;
    if (planar_moe_n16) {
        if (d_type != 13 && d_type != 14) return false;
    } else if (!moe_a10_type_tag(d_type)) {
        return false;
    }
    if (!table || !group_buf || !d_out || n_tok < 1 || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 256 || (n_embd % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (planar_moe_n16) {
        if ((down_off & 15ULL) != 0ULL) return false;
    } else if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
    } else if (!moe_a10_offset_aligned(d_type, down_off)) {
        return false;
    }

    auto& sc = moe_a10_scratch();
    if (!sc.ensure(stream) || !sc.mid_h) return false;
    return metal_detail::moe_a10_down_raw(d_type, table, down_off, group_buf, sc.mid_h, d_out,
                                          n_ff_exp, n_embd, int(rr), n_used, stream,
                                          planar_q6_n8, planar_moe_n16, use_ind_v2);
}

bool metal_moe_a10_gu_dn_chained_enabled() noexcept {
    if (!metal_moe_a10_enabled()) return false;
    if (!metal_detail::moe_a10_chained_tier_allowed(
            metal_detail::hw_topo(),
            metal_detail::metal_autotune_enabled(),
            metal_detail::metal_force_m3_enabled(),
            gpu::metal::mtl4_active(),
            metal_moe_n16_adaptive_enabled())) {
        return false;
    }
    return moe_a10_n16_chained_ready();
}

bool metal_moe_a10_gu_dn_chained_fits(int gu_type, int d_type, int n_embd, int n_ff_exp,
                                      int n_tok, int n_used, bool planar_moe_n16) noexcept {
    if (!planar_moe_n16) return false;
    if (!metal_moe_a10_gu_dn_chained_enabled()) return false;
    if ((gu_type != 12 && gu_type != 13) || (d_type != 13 && d_type != 14)) return false;
    const int max_rows = std::min(metal_a10_max_decode_rows(), kChainedMaxDecodeRows);
    if (n_tok < metal_a10_small_n_moe_min_rows() || n_tok > max_rows || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    const uint32_t gu_tiles = uint32_t(n_ff_exp / 16);
    const uint32_t dn_tiles = uint32_t(n_embd / 16);
    if (gu_tiles == 0u || dn_tiles == 0u || (gu_tiles + dn_tiles) >= 65536u) return false;
    if (uint64_t(rr) * uint64_t(dn_tiles) > kChainedFbMaskWords) return false;
    return true;
}

uint32_t* metal_moe_a10_chained_grid_ind_ptr(void* stream) noexcept {
    auto& sc = moe_a10_scratch();
    if (!sc.ensure_chained(stream) || !sc.chained_sync) return nullptr;
    return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sc.chained_sync) + kChainedGridIndOff);
}

bool metal_moe_a10_gu_dn_chained(int gu_type, int d_type, const void* const* table,
                                 uint64_t up_off, uint64_t down_off, const void* group_buf,
                                 const void* x_h, float* d_out, int n_embd, int n_ff_exp,
                                 int n_tok, int n_used, void* stream, bool planar_moe_n16,
                                 bool run_fallback) {
    if (!metal_moe_a10_gu_dn_chained_fits(gu_type, d_type, n_embd, n_ff_exp, n_tok, n_used, planar_moe_n16)) {
        return false;
    }
    if (!table || !group_buf || !x_h || !d_out) return false;
    if ((up_off & 15ULL) != 0ULL || (down_off & 15ULL) != 0ULL) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    auto& sc = moe_a10_scratch();
    if (!sc.ensure(stream) || !sc.mid_h) return false;
    if (!sc.ensure_chained(stream) || !sc.chained_sync) return false;
    const bool use_midbatch = !moe_n16_adaptive_explicitly_off() && metal_midbatch_a10_enabled() && n_tok >= 12;
    return metal_detail::moe_a10_gu_dn_chained_raw(
        gu_type, d_type, table, 0ULL, up_off, down_off, group_buf, x_h, sc.mid_h, d_out,
        n_embd, n_ff_exp, n_tok, int(rr), n_used, stream, use_midbatch, run_fallback,
        kChainedDefaultMaxPoll, /*use_indirect_grid=*/true);
}

void metal_moe_a10_gu_dn_chained_fallback(int d_type, const void* const* table,
                                          uint64_t down_off, const void* group_buf,
                                          float* d_out, int n_embd, int n_ff_exp,
                                          int n_tok, int n_used, void* stream,
                                          bool planar_moe_n16) {
    if (!planar_moe_n16 || !metal_moe_a10_gu_dn_chained_enabled()) return;
    if ((d_type != 13 && d_type != 14) || !table || !group_buf || !d_out) return;
    const int max_rows = std::min(metal_a10_max_decode_rows(), kChainedMaxDecodeRows);
    if (n_tok < metal_a10_small_n_moe_min_rows() || n_tok > max_rows || n_used < 1) return;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return;
    if ((down_off & 15ULL) != 0ULL) return;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return;
    if (uint64_t(rr) * uint64_t(n_embd / 16) > kChainedFbMaskWords) return;

    auto& sc = moe_a10_scratch();
    if (!sc.mid_ready.load(std::memory_order_acquire) || !sc.mid_h) return;
    if (!sc.chained_ready.load(std::memory_order_acquire) || !sc.chained_sync) return;

    const bool use_midbatch = !moe_n16_adaptive_explicitly_off() && metal_midbatch_a10_enabled() && n_tok >= 12;
    (void) metal_detail::moe_a10_gu_dn_chained_fallback_raw(
        d_type, table, down_off, group_buf, sc.mid_h, d_out,
        n_embd, n_ff_exp, int(rr), n_used, stream, use_midbatch);
}

}  // namespace strata::poly
