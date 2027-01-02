// metal/src/poly/gr_a10_b32.cpp - Opt-in Apple10 Metal 4 atomic-free Split-K=8 TM=32 Gated Residual
// host launcher & lazy process-lifetime scratch (~1.76 MiB on Apple10 when enabled; 0 bytes otherwise).
#include "gr_a10_b32.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "qwen4_kernels.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gr_a10_b32";
constexpr int kMinRows = 17;
constexpr int kMaxRows64 = 64;
constexpr int kMaxRows127 = 127;
constexpr int kScratchRows127 = 128;  // 128-row aligned scratch capacity for R <= 127 (4 m-tiles)
constexpr int kHc = 4;
constexpr int kHcLr = 256;
constexpr int kMinEmbd = 512;
constexpr int kMaxEmbd = 2048;

constexpr size_t kDevloTileDoneStride = 32ULL;  // 128 B cache-line stride

std::atomic<int> g_override_gr_a10_b32{-1};
std::atomic<int> g_override_gr_a10_b32_r127{-1};
std::atomic<int> g_override_gr_a10_b32_devlo{-1};
std::atomic<int> g_override_a10_serial_fuse{-1};
std::atomic<int> g_devlo_ready_state{-1};  // -1 = uncompiled, 0 = failed, 1 = ready
std::atomic<int> g_mc_ready_state{-1};     // -1 = uncompiled, 0 = failed, 1 = ready
std::atomic<int> g_up_q6k_ready_state{-1};
std::atomic<int> g_up_q6k_devlo_ready_state{-1};
std::atomic<uint64_t> g_devlo_dispatch_count{0};
std::atomic<uint64_t> g_mc_dispatch_count{0};
std::mutex g_devlo_ready_mu;
std::mutex g_mc_ready_mu;
std::mutex g_up_q6k_ready_mu;

int parse_a10_serial_fuse_token(const char* beg, size_t len) noexcept {
    auto eq = [&](const char* lit) noexcept {
        size_t i = 0;
        for (; i < len && lit[i] != '\0'; ++i) {
            unsigned char a = static_cast<unsigned char>(beg[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
        }
        return i == len && lit[i] == '\0';
    };
    if (eq("qsa")) return 1;
    if (eq("gdn")) return 2;
    if (eq("gr")) return 4;
    if (eq("all")) return 7;
    return -1;
}

int parse_a10_serial_fuse_str_impl(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    const size_t n = std::strlen(raw);
    auto eq = [&](const char* lit) noexcept {
        size_t i = 0;
        for (; i < n && lit[i] != '\0'; ++i) {
            unsigned char a = static_cast<unsigned char>(raw[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
        }
        return i == n && lit[i] == '\0';
    };
    if (eq("0") || eq("off") || eq("false") || eq("no")) return 0;
    if (eq("1") || eq("on") || eq("true") || eq("yes") || eq("all")) return 7;
    if (eq("qsa")) return 1;
    if (eq("gdn")) return 2;
    if (eq("gr")) return 4;

    int mask = 0;
    size_t pos = 0;
    while (pos < n) {
        size_t end = pos;
        while (end < n && raw[end] != ',' && raw[end] != '+') ++end;
        if (end == pos) return 0;
        const int bit = parse_a10_serial_fuse_token(raw + pos, end - pos);
        if (bit < 0) return 0;
        mask |= bit;
        if (end == n) break;
        pos = end + 1;
        if (pos == n) return 0;  // trailing separator
    }
    return mask;
}

int parse_a10_serial_fuse_env_opt() noexcept {
    const char* raw = strata::poly::env::env_nonempty_str("STRATA_METAL_A10_SERIAL_FUSE");
    if (!raw) return -1;
    return parse_a10_serial_fuse_str_impl(raw);
}

int a10_serial_fuse_env_state() noexcept {
    static const int env = parse_a10_serial_fuse_env_opt();
    return env;
}

int a10_serial_fuse_flag_mask_impl() noexcept {
    const int ov = g_override_a10_serial_fuse.load(std::memory_order_relaxed);
    if (ov >= 0) return ov & 7;
    const int env = a10_serial_fuse_env_state();
    if (env >= 0) return env & 7;
    return metal_detail::metal_tier_defaults_now().a10_serial_fuse_auto_mask & 7;
}

int a10_serial_fuse_flag_min_rows_impl() noexcept {
    const int ov = g_override_a10_serial_fuse.load(std::memory_order_relaxed);
    if (ov >= 0) return ((ov & 7) != 0) ? 1 : 0;
    const int env = a10_serial_fuse_env_state();
    if (env >= 0) return ((env & 7) != 0) ? 1 : 0;
    const auto d = metal_detail::metal_tier_defaults_now();
    if ((d.a10_serial_fuse_auto_mask & 7) == 0) return 0;
    return d.a10_serial_fuse_auto_min_rows > 0 ? d.a10_serial_fuse_auto_min_rows : 1;
}

int a10_serial_fuse_flag_qsa_min_rows_impl() noexcept {
    const int ov = g_override_a10_serial_fuse.load(std::memory_order_relaxed);
    if (ov >= 0) return ((ov & 1) != 0) ? 1 : 0;
    const int env = a10_serial_fuse_env_state();
    if (env >= 0) return ((env & 1) != 0) ? 1 : 0;
    const auto d = metal_detail::metal_tier_defaults_now();
    if ((d.a10_serial_fuse_auto_mask & 1) == 0) return 0;
    if (d.a10_serial_fuse_qsa_auto_min_rows > 0 && metal_detail::metal_mtl4_enabled()) {
        return d.a10_serial_fuse_qsa_auto_min_rows;
    }
    return d.a10_serial_fuse_auto_min_rows > 0 ? d.a10_serial_fuse_auto_min_rows : 1;
}

bool gr_b32_flag_on_impl() noexcept {
    const int ov = g_override_gr_a10_b32.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_B32");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gr_a10_b32;
}

bool gr_b32_r127_flag_on_impl() noexcept {
    const int ov = g_override_gr_a10_b32_r127.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_B32_R127");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gr_a10_b32_r127;
}

bool gr_b32_devlo_flag_on_impl() noexcept {
    const int ov = g_override_gr_a10_b32_devlo.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_B32_DEVLO");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gr_a10_b32_devlo;
}

struct GrB32NormArgs {
    float* r_io = nullptr;
    const float* block_out = nullptr;
    const float* prev_inj = nullptr;
    const float* w_norm = nullptr;
    void* xn_h = nullptr;
    int32_t n_embd = 0;
    int32_t rows = 0;
    float eps = 0.0f;
    int32_t pad = 0;
};
static_assert(sizeof(GrB32NormArgs) == 56);

struct GrB32NormMcArgs {
    float* r_io = nullptr;
    const float* sh_fo = nullptr;
    const float* sg = nullptr;
    const float* moe_d = nullptr;
    const float* moe_w = nullptr;
    const float* prev_inj = nullptr;
    const float* w_norm = nullptr;
    void* xn_h = nullptr;
    int32_t n_embd = 0;
    int32_t n_used = 0;
    int32_t rows = 0;
    float eps = 0.0f;
};
static_assert(sizeof(GrB32NormMcArgs) == 80);

struct GrB32DownSk8Args {
    const void* w_down = nullptr;
    const void* w_inj = nullptr;
    void* xn_h = nullptr;
    float* down_part = nullptr;
    uint64_t row_bytes = 0;
    int32_t hc_dim = 0;
    int32_t hc_lr = 0;
    int32_t hc = 0;
    int32_t rows = 0;
    int32_t has_inj = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GrB32DownSk8Args) == 64);

struct GrB32UpReduceSk8Args {
    const void* w_up = nullptr;
    const float* down_part = nullptr;
    const void* xn_h = nullptr;
    float* out_mixed = nullptr;
    void* out_xh = nullptr;
    float* out_inj = nullptr;
    uint64_t row_bytes = 0;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t hc = 0;
    int32_t rows = 0;
};
static_assert(sizeof(GrB32UpReduceSk8Args) == 72);

struct GrB32DownSk8DevloArgs {
    const void* w_down = nullptr;
    const void* w_inj = nullptr;
    void* xn_h = nullptr;
    float* down_part = nullptr;
    void* lo_h = nullptr;
    uint32_t* tile_done = nullptr;
    float* out_inj = nullptr;
    uint64_t row_bytes = 0;
    int32_t hc_dim = 0;
    int32_t hc_lr = 0;
    int32_t hc = 0;
    int32_t rows = 0;
    int32_t has_inj = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GrB32DownSk8DevloArgs) == 88);

struct GrB32UpDevloArgs {
    const void* w_up = nullptr;
    const void* lo_h = nullptr;
    const void* xn_h = nullptr;
    float* out_mixed = nullptr;
    void* out_xh = nullptr;
    uint64_t row_bytes = 0;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t hc = 0;
    int32_t rows = 0;
};
static_assert(sizeof(GrB32UpDevloArgs) == 64);

// Fixed, non-aliasing, process-lifetime device scratch (~1.76 MiB for MaxRows=64, ~3.52 MiB for
// MaxRows=128 on Apple10 when enabled; strictly 0 bytes on non-Apple10 or when disabled).
// Separate singletons for 64-row and 128-row prevent mid-execution realloc/free across runtime flag
// toggles and keep default-OFF (64-row) allocations byte-identical to legacy behavior.
// Never allocates or frees inside Metal ICB graph capture.
template <int MaxRows>
struct GrB32Scratch {
    static constexpr size_t kXnHBytes      = size_t(MaxRows) * size_t(kHc) * size_t(kMaxEmbd) * 2ULL;
    static constexpr size_t kDownPartBytes = 8ULL * size_t(MaxRows) * size_t(kHcLr + kHc) * 4ULL;
    static constexpr size_t kOutXhBytes    = size_t(MaxRows) * size_t(kMaxEmbd) * 2ULL;

    std::mutex mu;
    void* xn_h = nullptr;
    float* down_part = nullptr;
    void* out_xh = nullptr;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~GrB32Scratch() {
        if (xn_h || down_part || out_xh) {
            gpu::device_synchronize();
            if (xn_h) gpu::free_device(xn_h);
            if (down_part) gpu::free_device(down_part);
            if (out_xh) gpu::free_device(out_xh);
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p_xn = nullptr;
        void* p_part = nullptr;
        void* p_xh = nullptr;
        const bool ok =
            (gpu::malloc_device_raw(&p_xn, kXnHBytes) == gpu::kSuccess && p_xn != nullptr) &&
            (gpu::malloc_device_raw(&p_part, kDownPartBytes) == gpu::kSuccess && p_part != nullptr) &&
            (gpu::malloc_device_raw(&p_xh, kOutXhBytes) == gpu::kSuccess && p_xh != nullptr);
        if (!ok) {
            if (p_xn) gpu::free_device(p_xn);
            if (p_part) gpu::free_device(p_part);
            if (p_xh) gpu::free_device(p_xh);
            failed = true;
            return false;
        }
        xn_h = p_xn;
        down_part = static_cast<float*>(p_part);
        out_xh = p_xh;
        alloc_bytes.store(kXnHBytes + kDownPartBytes + kOutXhBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

GrB32Scratch<kMaxRows64>& gr_b32_scratch() {
    static GrB32Scratch<kMaxRows64> sc;
    return sc;
}

GrB32Scratch<kScratchRows127>& gr_b32_r127_scratch() {
    static GrB32Scratch<kScratchRows127> sc;
    return sc;
}

// Separate process-lifetime scratch for opt-in STRATA_METAL_GR_A10_B32_DEVLO=1 (reuses down_part
// from the matching GrB32Scratch). Strictly 0 bytes when disabled or on non-Apple10; never allocates
// or syncs inside Metal ICB graph capture.
// Contract: like GrB32Scratch, this singleton is single-stream serial only; cross-stream callers must
// complete event/stream synchronization before invoking metal_gr_a10_b32_read on another stream, or
// interleaved tile_done / scratch accesses will corrupt subsequent dispatches.
template <int MaxRows>
struct GrB32DevloScratch {
    static constexpr size_t kLoHBytes       = size_t(MaxRows) * size_t(kHcLr) * sizeof(uint16_t);
    static constexpr size_t kTileDoneCount  = size_t((MaxRows + 31) / 32) * 17ULL;
    static constexpr size_t kTileDoneBytes  =
        kTileDoneCount * kDevloTileDoneStride * sizeof(uint32_t);

    std::mutex mu;
    void* lo_h = nullptr;
    uint32_t* tile_done = nullptr;
    std::vector<void*> orphaned;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~GrB32DevloScratch() {
        if (lo_h || tile_done || !orphaned.empty()) {
            gpu::device_synchronize();
            if (lo_h) gpu::free_device(lo_h);
            if (tile_done) gpu::free_device(tile_done);
            for (void* op : orphaned) {
                if (op) gpu::free_device(op);
            }
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p_lo = nullptr;
        void* p_td = nullptr;
        const bool alloc_ok =
            (gpu::malloc_device_raw(&p_lo, kLoHBytes) == gpu::kSuccess && p_lo != nullptr) &&
            (gpu::malloc_device_raw(&p_td, kTileDoneBytes) == gpu::kSuccess && p_td != nullptr);
        if (!alloc_ok) {
            if (p_lo) gpu::free_device(p_lo);
            if (p_td) gpu::free_device(p_td);
            failed = true;
            return false;
        }
        bool zero_ok = false;
        if (void* hv = gpu::host_view(p_td)) {
            std::memset(hv, 0, kTileDoneBytes);
            zero_ok = true;
        } else {
            zero_ok = (gpu::memset_device(p_td, 0, kTileDoneBytes) == gpu::kSuccess);
        }
        if (!zero_ok) {
            // Keep allocations until process exit rather than freeing after a failed device memset.
            orphaned.push_back(p_lo);
            orphaned.push_back(p_td);
            failed = true;
            return false;
        }
        lo_h = p_lo;
        tile_done = static_cast<uint32_t*>(p_td);
        alloc_bytes.store(kLoHBytes + kTileDoneBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

static_assert(GrB32DevloScratch<kMaxRows64>::kTileDoneBytes == 4352ULL);
static_assert(GrB32DevloScratch<kScratchRows127>::kTileDoneBytes == 8704ULL);

GrB32DevloScratch<kMaxRows64>& gr_b32_devlo_scratch() {
    static GrB32DevloScratch<kMaxRows64> sc;
    return sc;
}

GrB32DevloScratch<kScratchRows127>& gr_b32_r127_devlo_scratch() {
    static GrB32DevloScratch<kScratchRows127> sc;
    return sc;
}

bool gr_b32_devlo_ready(void* stream = nullptr) noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    const int st = g_devlo_ready_state.load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lk(g_devlo_ready_mu);
        const int st2 = g_devlo_ready_state.load(std::memory_order_relaxed);
        if (st2 >= 0) return st2 != 0;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        std::string err;
        const auto& src = metal_detail::gr_a10_b32_source();
        auto* p0 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_down_sk8_devlo_k8", err, true);
        auto* p1 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_up_devlo_16_k2_k8", err, true);
        const bool ok = p0 != nullptr && p1 != nullptr &&
                        gpu::metal::max_threads(p0) >= 128u &&
                        gpu::metal::max_threads(p1) >= 256u;
        g_devlo_ready_state.store(ok ? 1 : 0, std::memory_order_release);
        return ok;
    } catch (...) {
        g_devlo_ready_state.store(0, std::memory_order_release);
        return false;
    }
}

bool gr_b32_mc_ready(void* stream = nullptr) noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::metal_force_m3_enabled() ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    const int st = g_mc_ready_state.load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lk(g_mc_ready_mu);
        const int st2 = g_mc_ready_state.load(std::memory_order_relaxed);
        if (st2 >= 0) return st2 != 0;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        std::string err;
        const auto& src = metal_detail::gr_a10_b32_source();
        auto* p0 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_norm_write_h_mc_c4", err, false);
        auto* p1 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_norm_write_h_mc_c1", err, false);
        const bool ok = p0 != nullptr && p1 != nullptr &&
                        gpu::metal::max_threads(p0) >= 256u &&
                        gpu::metal::max_threads(p1) >= 256u;
        g_mc_ready_state.store(ok ? 1 : 0, std::memory_order_release);
        return ok;
    } catch (...) {
        g_mc_ready_state.store(0, std::memory_order_release);
        return false;
    }
}

bool gr_b32_up_q6k_ready(bool devlo, void* stream = nullptr) noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    auto& state = devlo ? g_up_q6k_devlo_ready_state : g_up_q6k_ready_state;
    const int st = state.load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lk(g_up_q6k_ready_mu);
        const int st2 = state.load(std::memory_order_relaxed);
        if (st2 >= 0) return st2 != 0;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        std::string err;
        const auto& src = metal_detail::gr_a10_b32_source();
        const char* kname = devlo ? "poly_a10_gr_b32_up_devlo_16_k2_q6_K"
                                  : "poly_a10_gr_b32_up_reduce_sk8_q6_K";
        auto* p = metal_detail::pipeline(kLibName, src.c_str(), kname, err, true);
        const bool ok = p != nullptr && gpu::metal::max_threads(p) >= 256u;
        state.store(ok ? 1 : 0, std::memory_order_release);
        return ok;
    } catch (...) {
        state.store(0, std::memory_order_release);
        return false;
    }
}

bool gr_b32_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_a10_b32_source();
            auto* p0 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_norm_write_h_a0", err, false);
            auto* p1 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_norm_write_h_a1", err, false);
            auto* p2 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_down_sk8_k8", err, true);
            auto* p3 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_b32_up_reduce_sk8_k8", err, true);
            return p0 != nullptr && p1 != nullptr && p2 != nullptr && p3 != nullptr &&
                   gpu::metal::max_threads(p0) >= 256u &&
                   gpu::metal::max_threads(p1) >= 256u &&
                   gpu::metal::max_threads(p2) >= 128u &&
                   gpu::metal::max_threads(p3) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& gr_a10_b32_source() {
    static const std::string src = read_source(STRATA_POLY_GR_A10_B32_SOURCE);
    return src;
}

size_t gr_a10_b32_scratch_allocated_bytes() noexcept {
    return gr_b32_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

size_t gr_a10_b32_r127_scratch_allocated_bytes() noexcept {
    return gr_b32_r127_scratch().alloc_bytes.load(std::memory_order_relaxed) +
           gr_b32_r127_devlo_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool gr_a10_b32_flag_on() noexcept {
    return gr_b32_flag_on_impl();
}

bool gr_a10_b32_r127_flag_on() noexcept {
    return gr_b32_r127_flag_on_impl();
}

bool gr_a10_b32_devlo_flag_on() noexcept {
    return gr_b32_devlo_flag_on_impl();
}

uint64_t gr_a10_b32_devlo_dispatch_count() noexcept {
    return g_devlo_dispatch_count.load(std::memory_order_relaxed);
}

uint64_t gr_a10_b32_mc_dispatch_count() noexcept {
    return g_mc_dispatch_count.load(std::memory_order_relaxed);
}

int parse_a10_serial_fuse_str(const char* raw) noexcept {
    return parse_a10_serial_fuse_str_impl(raw);
}

int a10_serial_fuse_flag_mask() noexcept {
    return a10_serial_fuse_flag_mask_impl();
}

int a10_serial_fuse_flag_min_rows() noexcept {
    return a10_serial_fuse_flag_min_rows_impl();
}

int a10_serial_fuse_flag_qsa_min_rows() noexcept {
    return a10_serial_fuse_flag_qsa_min_rows_impl();
}

}  // namespace metal_detail

int metal_a10_serial_fuse_mask() noexcept {
    const int mask = a10_serial_fuse_flag_mask_impl();
    if (mask == 0) return 0;
    if (!gpu::metal::optimize()) return 0;
    if (!metal_detail::hw_topo().is_apple10) return 0;
    if (metal_detail::metal_force_m3_enabled()) return 0;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return 0;
    return mask;
}

int metal_a10_serial_fuse_min_rows() noexcept {
    if (metal_a10_serial_fuse_mask() == 0) return 0;
    return a10_serial_fuse_flag_min_rows_impl();
}

bool metal_a10_serial_fuse_enabled() noexcept {
    return metal_a10_serial_fuse_mask() != 0;
}

bool metal_a10_serial_fuse_qsa_enabled() noexcept {
    return (metal_a10_serial_fuse_mask() & 1) != 0;
}

bool metal_a10_serial_fuse_gdn_enabled() noexcept {
    return (metal_a10_serial_fuse_mask() & 2) != 0;
}

bool metal_a10_serial_fuse_gr_enabled() noexcept {
    return (metal_a10_serial_fuse_mask() & 4) != 0;
}

bool metal_a10_serial_fuse_qsa_for_rows(int rows) noexcept {
    if (!metal_a10_serial_fuse_qsa_enabled()) return false;
    const int min_r = a10_serial_fuse_flag_qsa_min_rows_impl();
    return min_r > 0 && rows >= min_r;
}

bool metal_a10_serial_fuse_gdn_for_rows(int rows) noexcept {
    if (!metal_a10_serial_fuse_gdn_enabled()) return false;
    const int min_r = a10_serial_fuse_flag_min_rows_impl();
    return min_r > 0 && rows >= min_r;
}

void metal_a10_serial_fuse_set_override(int mask) noexcept {
    g_override_a10_serial_fuse.store(mask, std::memory_order_relaxed);
}

bool metal_gr_a10_b32_enabled() noexcept {
    if (!gr_b32_flag_on_impl()) return false;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    return gr_b32_ready();
}

void metal_gr_a10_b32_set_override(int v) noexcept {
    g_override_gr_a10_b32.store(v, std::memory_order_relaxed);
}

bool metal_gr_a10_b32_r127_enabled() noexcept {
    return gr_b32_r127_flag_on_impl() && metal_gr_a10_b32_enabled();
}

void metal_gr_a10_b32_r127_set_override(int v) noexcept {
    g_override_gr_a10_b32_r127.store(v, std::memory_order_relaxed);
}

int metal_gr_a10_b32_max_rows() noexcept {
    if (metal_gr_a10_b32_r127_enabled()) return kMaxRows127;
    return kMaxRows64;
}

void metal_gr_a10_b32_devlo_set_override(int v) noexcept {
    g_override_gr_a10_b32_devlo.store(v, std::memory_order_relaxed);
}

size_t metal_gr_a10_b32_devlo_scratch_allocated_bytes() noexcept {
    return gr_b32_devlo_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

void warm_gr_a10_b32_pipelines() {
    if (!metal_gr_a10_b32_enabled()) return;
    if (metal_a10_serial_fuse_gr_enabled()) {
        (void) gr_b32_mc_ready(nullptr);
    }
    if (metal_gr_a10_b32_r127_enabled()) {
        (void) gr_b32_r127_scratch().ensure(nullptr);
        if (gr_b32_devlo_flag_on_impl() && gr_b32_devlo_ready(nullptr)) {
            (void) gr_b32_r127_devlo_scratch().ensure(nullptr);
        }
        if (metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
            (void) gr_b32_up_q6k_ready(false, nullptr);
            if (gr_b32_devlo_flag_on_impl()) {
                (void) gr_b32_up_q6k_ready(true, nullptr);
            }
        }
        return;
    }
    (void) gr_b32_scratch().ensure(nullptr);
    if (gr_b32_devlo_flag_on_impl() && gr_b32_devlo_ready(nullptr)) {
        (void) gr_b32_devlo_scratch().ensure(nullptr);
    }
    if (metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
        (void) gr_b32_up_q6k_ready(false, nullptr);
        if (gr_b32_devlo_flag_on_impl()) {
            (void) gr_b32_up_q6k_ready(true, nullptr);
        }
    }
}

bool metal_gr_a10_b32_read(int w_down_type, const void* w_down,
                           int w_inj_type, const void* w_inj,
                           bool has_inj,
                           int w_up_type, const void* w_up,
                           float* r_io,
                           const float* block_out,
                           const float* prev_inj,
                           const float* w_norm,
                           float* out_mixed,
                           float* out_inj,
                           void** out_xh,
                           int n_embd, int hc, int hc_lr, int rows, float eps,
                           void* stream,
                           const Q4GrMoeCombine* moe_combine) {
    if (out_xh) *out_xh = nullptr;
    if (!metal_gr_a10_b32_enabled()) return false;
    const bool r127_on = metal_gr_a10_b32_r127_enabled();
    const int eff_max_rows = r127_on ? kMaxRows127 : kMaxRows64;
    if (rows < kMinRows || rows > eff_max_rows) return false;
    if (hc != kHc || hc_lr != kHcLr) return false;
    if (n_embd < kMinEmbd || n_embd > kMaxEmbd || (n_embd % 512) != 0) return false;
    const bool up_q6k = (w_up_type == 14);
    if (w_down_type != 8 || (w_up_type != 8 && !up_q6k) || !w_down || !w_up || !r_io || !w_norm || !out_mixed) {
        return false;
    }
    if (up_q6k && !metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
        return false;
    }
    if (w_inj != nullptr && w_inj_type != 8) return false;

    const bool do_mc = (moe_combine != nullptr);
    if (do_mc) {
        if (block_out != nullptr || prev_inj == nullptr) return false;
        if (!moe_combine->sh_fo || !moe_combine->sg || !moe_combine->moe_d || !moe_combine->moe_w ||
            moe_combine->n_used <= 0) {
            return false;
        }
        if (!gr_b32_mc_ready(stream)) return false;
    } else {
        if ((block_out != nullptr) != (prev_inj != nullptr)) return false;
    }

    const bool apply = (block_out != nullptr);
    const bool do_inj = has_inj && (out_inj != nullptr);
    const void* eff_w_inj = do_inj ? w_inj : nullptr;
    float* eff_out_inj = do_inj ? out_inj : nullptr;

    if ((apply || do_mc) && do_inj && eff_out_inj == prev_inj) return false;
    if (out_mixed == r_io || (apply && (out_mixed == block_out || r_io == block_out))) return false;
    if (do_mc && (r_io == moe_combine->sh_fo || r_io == moe_combine->moe_d ||
                  r_io == moe_combine->sg || r_io == moe_combine->moe_w ||
                  r_io == prev_inj || r_io == w_norm ||
                  out_mixed == moe_combine->sh_fo || out_mixed == moe_combine->moe_d)) {
        return false;
    }

    // Require 16B-aligned TileQ8_0_K8 weights for down/inj (and up when Q8_0);
    // raw Q6_K up requires 2B alignment and must not be planar-packed.
    if ((reinterpret_cast<uintptr_t>(w_down) & 15ULL) != 0ULL) {
        return false;
    }
    if (up_q6k) {
        if ((reinterpret_cast<uintptr_t>(w_up) & 1ULL) != 0ULL) return false;
    } else if ((reinterpret_cast<uintptr_t>(w_up) & 15ULL) != 0ULL) {
        return false;
    }
    if (w_inj != nullptr && (reinterpret_cast<uintptr_t>(w_inj) & 15ULL) != 0ULL) {
        return false;
    }
    const int hc_dim = hc * n_embd;
    int64_t wd_in = 0, wd_out = 0;
    if (metal_planar_pack_query_entry(w_down, &wd_in, &wd_out) != PlanarPackFormat::Q8_0_K8) {
        return false;
    }
    const int64_t need_wd_out = int64_t(hc_lr) + ((do_inj && eff_w_inj == nullptr) ? int64_t(hc) : 0);
    if (wd_in != int64_t(hc_dim) || wd_out < need_wd_out) {
        return false;
    }
    if (up_q6k) {
        if (metal_planar_pack_query(w_up) != PlanarPackFormat::None) {
            return false;
        }
    } else {
        int64_t wu_in = 0, wu_out = 0;
        if (metal_planar_pack_query_entry(w_up, &wu_in, &wu_out) != PlanarPackFormat::Q8_0_K8 ||
            wu_in != int64_t(hc_lr) || wu_out < int64_t(hc_dim)) {
            return false;
        }
    }
    if (w_inj != nullptr) {
        int64_t wi_in = 0, wi_out = 0;
        if (metal_planar_pack_query_entry(w_inj, &wi_in, &wi_out) != PlanarPackFormat::Q8_0_K8 ||
            wi_in != int64_t(hc_dim) || wi_out < int64_t(hc)) {
            return false;
        }
    }

    const uint64_t down_rb = quant::row_bytes(8, hc_dim);
    if (do_inj && eff_w_inj == nullptr) {
        const void* merged_inj =
            static_cast<const uint8_t*>(w_down) + size_t(hc_lr) * size_t(down_rb);
        if (metal_planar_pack_query(merged_inj) != PlanarPackFormat::Q8_0_K8) {
            return false;
        }
    }

    void* xn_h = nullptr;
    float* down_part = nullptr;
    void* xh_buf = nullptr;
    if (r127_on) {
        auto& sc = gr_b32_r127_scratch();
        if (!sc.ensure(stream)) return false;
        xn_h = sc.xn_h;
        down_part = sc.down_part;
        xh_buf = (out_xh != nullptr) ? sc.out_xh : nullptr;
    } else {
        auto& sc = gr_b32_scratch();
        if (!sc.ensure(stream)) return false;
        xn_h = sc.xn_h;
        down_part = sc.down_part;
        xh_buf = (out_xh != nullptr) ? sc.out_xh : nullptr;
    }
    if (!xn_h || !down_part || (out_xh != nullptr && !xh_buf)) return false;

    const bool devlo_want =
        gr_b32_devlo_flag_on_impl() &&
        metal_detail::hw_topo().is_apple10 &&
        rows >= 1 && rows <= eff_max_rows &&
        hc == kHc && hc_lr == kHcLr && n_embd > 0 &&
        gr_b32_devlo_ready(stream) &&
        (!up_q6k || gr_b32_up_q6k_ready(true, stream));
    void* lo_h = nullptr;
    uint32_t* tile_done = nullptr;
    size_t tile_done_bytes = 0;
    if (devlo_want) {
        if (r127_on) {
            auto& dsc = gr_b32_r127_devlo_scratch();
            if (dsc.ensure(stream)) {
                lo_h = dsc.lo_h;
                tile_done = dsc.tile_done;
                tile_done_bytes = GrB32DevloScratch<kScratchRows127>::kTileDoneBytes;
            }
        } else {
            auto& dsc = gr_b32_devlo_scratch();
            if (dsc.ensure(stream)) {
                lo_h = dsc.lo_h;
                tile_done = dsc.tile_done;
                tile_done_bytes = GrB32DevloScratch<kMaxRows64>::kTileDoneBytes;
            }
        }
    }
    const bool use_devlo = (lo_h != nullptr && tile_done != nullptr);
    // Fail closed before Kernel 1 mutates r_io when the Q6_K up kernel is not ready.
    if (up_q6k && !use_devlo && !gr_b32_up_q6k_ready(false, stream)) {
        return false;
    }

    const auto& src = metal_detail::gr_a10_b32_source();
    const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);

    // 1. RMSNorm (+ optional in-place residual write or fused MoE combine + write) -> FP16 xn_h
    if (do_mc) {
        GrB32NormMcArgs a{};
        a.r_io = r_io;
        a.sh_fo = moe_combine->sh_fo;
        a.sg = moe_combine->sg;
        a.moe_d = moe_combine->moe_d;
        a.moe_w = moe_combine->moe_w;
        a.prev_inj = prev_inj;
        a.w_norm = w_norm;
        a.xn_h = xn_h;
        a.n_embd = n_embd;
        a.n_used = moe_combine->n_used;
        a.rows = rows;
        a.eps = eps;

        const size_t r_b = 4ULL * size_t(rows) * size_t(hc_dim);
        const size_t sh_b = 4ULL * size_t(rows) * size_t(n_embd);
        const size_t sg_b = 4ULL * size_t(rows);
        const size_t md_b = 4ULL * size_t(rows) * size_t(moe_combine->n_used) * size_t(n_embd);
        const size_t mw_b = 4ULL * size_t(rows) * size_t(moe_combine->n_used);
        const size_t pi_b = 4ULL * size_t(rows) * size_t(hc);
        const size_t wn_b = 4ULL * size_t(hc_dim);

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            const uint64_t bytes = 2ULL * r_b + sh_b + sg_b + md_b + mw_b + pi_b + wn_b + xn_b;
            const uint64_t flops = uint64_t(rows) * uint64_t(n_embd) *
                                   (2ULL * uint64_t(moe_combine->n_used) + 6ULL * uint64_t(hc));
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem, bytes, flops);
        }

        const void* ptrs[8] = {
            r_io, moe_combine->sh_fo, moe_combine->sg, moe_combine->moe_d,
            moe_combine->moe_w, prev_inj, w_norm, xn_h,
        };
        const gpu::metal::Access modes[8] = {
            gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R,  gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
        };
        const size_t sizes[8] = {r_b, sh_b, sg_b, md_b, mw_b, pi_b, wn_b, xn_b};
        const bool use_c1 = (rows >= 64 && n_embd <= 2048);
        const char* kname = use_c1 ? "poly_a10_gr_b32_norm_write_h_mc_c1"
                                   : "poly_a10_gr_b32_norm_write_h_mc_c4";
        metal_detail::dispatch(kLibName, src, kname, a, stream,
                               {uint32_t(rows), use_c1 ? 1u : 4u, 1u}, 256u,
                               {ptrs, 8u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
        g_mc_dispatch_count.fetch_add(1u, std::memory_order_relaxed);
    } else {
        GrB32NormArgs a{};
        a.r_io = r_io;
        a.block_out = block_out;
        a.prev_inj = prev_inj;
        a.w_norm = w_norm;
        a.xn_h = xn_h;
        a.n_embd = n_embd;
        a.rows = rows;
        a.eps = eps;

        const size_t r_b = 4ULL * size_t(rows) * size_t(hc_dim);
        const size_t bo_b = apply ? (4ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
        const size_t pi_b = apply ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;
        const size_t wn_b = 4ULL * size_t(hc_dim);

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            const uint64_t bytes = (apply ? (2ULL * r_b + bo_b + pi_b) : r_b) + wn_b + xn_b;
            const uint64_t flops = (apply ? 6ULL : 4ULL) * uint64_t(rows) * uint64_t(hc_dim);
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem, bytes, flops);
        }

        const void* ptrs[5]{};
        gpu::metal::Access modes[5]{};
        size_t sizes[5]{};
        size_t nres = 0;
        ptrs[nres] = r_io; modes[nres] = apply ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[nres++] = r_b;
        if (apply) {
            ptrs[nres] = block_out; modes[nres] = gpu::metal::Access::R; sizes[nres++] = bo_b;
            ptrs[nres] = prev_inj;  modes[nres] = gpu::metal::Access::R; sizes[nres++] = pi_b;
        }
        ptrs[nres] = w_norm; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wn_b;
        ptrs[nres] = xn_h;   modes[nres] = gpu::metal::Access::W; sizes[nres++] = xn_b;
        metal_detail::dispatch(kLibName, src,
                               apply ? "poly_a10_gr_b32_norm_write_h_a1" : "poly_a10_gr_b32_norm_write_h_a0",
                               a, stream, {uint32_t(rows), 4u, 1u}, 256u,
                               {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    }

    const int n_out_down = hc_lr + (do_inj ? hc : 0);
    const size_t part_b = 8ULL * size_t(rows) * size_t(n_out_down) * 4ULL;
    const uint32_t m_tiles = uint32_t((rows + 31) / 32);

    if (use_devlo) {
        const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
        const size_t wd_b = size_t(hc_lr + (do_inj && !eff_w_inj ? hc : 0)) * size_t(down_rb);
        const size_t wi_b = eff_w_inj ? (size_t(hc) * size_t(down_rb)) : 0ULL;
        const size_t inj_b = eff_out_inj ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;
        const uint32_t n_tg_x = uint32_t(hc_lr / 16 + (do_inj ? 1 : 0));

        // 2b. SK=8 TM=32 GR Down + self-resetting last-TG lo_h / out_inj epilogue
        {
            GrB32DownSk8DevloArgs a{};
            a.w_down = w_down;
            a.w_inj = eff_w_inj;
            a.xn_h = xn_h;
            a.down_part = down_part;
            a.lo_h = lo_h;
            a.tile_done = tile_done;
            a.out_inj = eff_out_inj;
            a.row_bytes = down_rb;
            a.hc_dim = hc_dim;
            a.hc_lr = hc_lr;
            a.hc = hc;
            a.rows = rows;
            a.has_inj = do_inj ? 1 : 0;

            if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
                const uint64_t bytes =
                    uint64_t(wd_b + wi_b + xn_b + 2ULL * part_b + lo_b + inj_b) +
                    uint64_t(n_tg_x) * uint64_t(m_tiles) * 4ULL;
                strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                            bytes,
                                            2ULL * uint64_t(rows) * uint64_t(n_out_down) * uint64_t(hc_dim));
            }

            const void* ptrs[7]{};
            gpu::metal::Access modes[7]{};
            size_t sizes[7]{};
            size_t nres = 0;
            ptrs[nres] = w_down; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wd_b;
            if (eff_w_inj) {
                ptrs[nres] = eff_w_inj; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wi_b;
            }
            ptrs[nres] = xn_h;      modes[nres] = gpu::metal::Access::R;  sizes[nres++] = xn_b;
            ptrs[nres] = down_part; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = part_b;
            ptrs[nres] = lo_h;      modes[nres] = gpu::metal::Access::W;  sizes[nres++] = lo_b;
            ptrs[nres] = tile_done; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = tile_done_bytes;
            if (eff_out_inj) {
                ptrs[nres] = eff_out_inj; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inj_b;
            }
            metal_detail::dispatch(kLibName, src, "poly_a10_gr_b32_down_sk8_devlo_k8",
                                   a, stream, {n_tg_x, 8u, m_tiles}, 128u,
                                   {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
            g_devlo_dispatch_count.fetch_add(1u, std::memory_order_relaxed);
        }

        // 3b. Device-lo_h TM=32 GR Up + Gate Mean (0 down_part read, 0 out_inj write)
        {
            const uint64_t up_rb = up_q6k ? quant::row_bytes(14, hc_lr) : quant::row_bytes(8, hc_lr);
            GrB32UpDevloArgs a{};
            a.w_up = w_up;
            a.lo_h = lo_h;
            a.xn_h = xn_h;
            a.out_mixed = out_mixed;
            a.out_xh = xh_buf;
            a.row_bytes = up_rb;
            a.n_embd = n_embd;
            a.hc_lr = hc_lr;
            a.hc = hc;
            a.rows = rows;

            const size_t wu_b = size_t(hc_dim) * size_t(up_rb);
            const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
            const size_t xh_b = xh_buf ? (2ULL * size_t(rows) * size_t(n_embd)) : 0ULL;

            if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
                strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                            uint64_t(wu_b + lo_b + xn_b + out_b + xh_b),
                                            2ULL * uint64_t(rows) * uint64_t(hc_dim) * uint64_t(hc_lr));
            }

            const void* ptrs[5]{};
            gpu::metal::Access modes[5]{};
            size_t sizes[5]{};
            size_t nres = 0;
            ptrs[nres] = w_up;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = wu_b;
            ptrs[nres] = lo_h;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = lo_b;
            ptrs[nres] = xn_h;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
            ptrs[nres] = out_mixed; modes[nres] = gpu::metal::Access::W; sizes[nres++] = out_b;
            if (xh_buf) {
                ptrs[nres] = xh_buf; modes[nres] = gpu::metal::Access::W; sizes[nres++] = xh_b;
            }
            const char* kname = up_q6k ? "poly_a10_gr_b32_up_devlo_16_k2_q6_K"
                                       : "poly_a10_gr_b32_up_devlo_16_k2_k8";
            metal_detail::dispatch(kLibName, src, kname,
                                   a, stream, {uint32_t((n_embd + 15) / 16), m_tiles, 1u}, 256u,
                                   {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
        }

        if (out_xh) *out_xh = xh_buf;
        return true;
    }

    // 2. Atomic-free Split-K=8 TM=32 TileQ8_0_K8 GR Down (+ Inject) -> down_part
    {
        GrB32DownSk8Args a{};
        a.w_down = w_down;
        a.w_inj = eff_w_inj;
        a.xn_h = xn_h;
        a.down_part = down_part;
        a.row_bytes = down_rb;
        a.hc_dim = hc_dim;
        a.hc_lr = hc_lr;
        a.hc = hc;
        a.rows = rows;
        a.has_inj = do_inj ? 1 : 0;

        const size_t wd_b = size_t(hc_lr + (do_inj && !eff_w_inj ? hc : 0)) * size_t(down_rb);
        const size_t wi_b = eff_w_inj ? (size_t(hc) * size_t(down_rb)) : 0ULL;

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                        uint64_t(wd_b + wi_b + xn_b + part_b),
                                        2ULL * uint64_t(rows) * uint64_t(n_out_down) * uint64_t(hc_dim));
        }

        const void* ptrs[4]{};
        gpu::metal::Access modes[4]{};
        size_t sizes[4]{};
        size_t nres = 0;
        ptrs[nres] = w_down; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wd_b;
        if (eff_w_inj) {
            ptrs[nres] = eff_w_inj; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wi_b;
        }
        ptrs[nres] = xn_h;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
        ptrs[nres] = down_part; modes[nres] = gpu::metal::Access::W; sizes[nres++] = part_b;
        metal_detail::dispatch(kLibName, src, "poly_a10_gr_b32_down_sk8_k8",
                               a, stream, {uint32_t(hc_lr / 16 + (do_inj ? 1 : 0)), 8u, m_tiles}, 128u,
                               {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
    }

    // 3. Prologue-fused SK=8 reduction + TM=32 GR Up + Gate Mean (+ inline tg.x==0 out_inj)
    {
        const uint64_t up_rb = up_q6k ? quant::row_bytes(14, hc_lr) : quant::row_bytes(8, hc_lr);
        GrB32UpReduceSk8Args a{};
        a.w_up = w_up;
        a.down_part = down_part;
        a.xn_h = xn_h;
        a.out_mixed = out_mixed;
        a.out_xh = xh_buf;
        a.out_inj = eff_out_inj;
        a.row_bytes = up_rb;
        a.n_embd = n_embd;
        a.hc_lr = hc_lr;
        a.hc = hc;
        a.rows = rows;

        const size_t wu_b = size_t(hc_dim) * size_t(up_rb);
        const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
        const size_t xh_b = xh_buf ? (2ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
        const size_t inj_b = eff_out_inj ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                        uint64_t(wu_b + part_b + xn_b + out_b + xh_b + inj_b),
                                        2ULL * uint64_t(rows) * uint64_t(hc_dim) * uint64_t(hc_lr));
        }

        const void* ptrs[6]{};
        gpu::metal::Access modes[6]{};
        size_t sizes[6]{};
        size_t nres = 0;
        ptrs[nres] = w_up;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = wu_b;
        ptrs[nres] = down_part; modes[nres] = gpu::metal::Access::R; sizes[nres++] = part_b;
        ptrs[nres] = xn_h;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
        ptrs[nres] = out_mixed; modes[nres] = gpu::metal::Access::W; sizes[nres++] = out_b;
        if (xh_buf) {
            ptrs[nres] = xh_buf; modes[nres] = gpu::metal::Access::W; sizes[nres++] = xh_b;
        }
        if (eff_out_inj) {
            ptrs[nres] = eff_out_inj; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inj_b;
        }
        const char* kname = up_q6k ? "poly_a10_gr_b32_up_reduce_sk8_q6_K"
                                   : "poly_a10_gr_b32_up_reduce_sk8_k8";
        metal_detail::dispatch(kLibName, src, kname,
                               a, stream, {uint32_t((n_embd + 15) / 16), m_tiles, 1u}, 256u,
                               {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
    }

    if (out_xh) *out_xh = xh_buf;
    return true;
}

}  // namespace strata::poly
