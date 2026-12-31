// metal/src/poly/q8k8_gu_swiglu_a10.cpp - Standalone Apple10 Metal 4 fused TileQ8_0_K8
// Gate+Up+SwiGLU -> FP16 dispatcher and scratch manager.
#include "q8k8_gu_swiglu_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "repack.hpp"
#include "strata/gpu/metal.hpp"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_q8k8_gu_swiglu_a10";
constexpr size_t kMaxScratchBytes = 32ULL * 4096ULL * 2ULL;  // 256 KiB cap (rows<=32, n_ff<=4096)

struct A10Q8K8GuSwigluArgs {
    const void* w_gate;
    const void* w_up;
    const void* x_h;
    void* dst_h;
    uint64_t row_bytes;
    int32_t m;
    int32_t n;
    int32_t k;
    float clamp_limit;
    int32_t has_clamp;
    int32_t pad1;
};
static_assert(sizeof(A10Q8K8GuSwigluArgs) == 64, "A10Q8K8GuSwigluArgs ABI");

std::atomic<int> g_override{-1};

struct Q8K8GuSwigluScratch {
    std::mutex mu;
    std::atomic<void*> buf{nullptr};
    std::atomic<size_t> cap{0};
    std::atomic<size_t> alloc_bytes{0};
    std::vector<void*> retired;

    ~Q8K8GuSwigluScratch() {
        void* const cur = buf.load(std::memory_order_relaxed);
        if (cur || !retired.empty()) {
            gpu::device_synchronize();
            if (cur) (void) gpu::free_device(cur);
            for (void* p : retired) (void) gpu::free_device(p);
        }
    }

    void* ensure(size_t need, void* stream) {
        if (need == 0 || need > kMaxScratchBytes) return nullptr;
        if (cap.load(std::memory_order_acquire) >= need) {
            return buf.load(std::memory_order_acquire);
        }
        if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (cap.load(std::memory_order_relaxed) >= need) {
            return buf.load(std::memory_order_relaxed);
        }
        // Allocate full 256 KiB ceiling once so ICB graph capture never triggers mid-run growth.
        const size_t target = kMaxScratchBytes;
        void* p = nullptr;
        if (gpu::malloc_device(&p, target) != gpu::kSuccess || !p) return nullptr;
        if (void* old = buf.load(std::memory_order_relaxed)) retired.push_back(old);
        buf.store(p, std::memory_order_release);
        cap.store(target, std::memory_order_release);
        alloc_bytes.fetch_add(target, std::memory_order_relaxed);
        return p;
    }
};

Q8K8GuSwigluScratch& scratch_state() {
    static Q8K8GuSwigluScratch s;
    return s;
}

bool pipelines_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = metal_detail::q8k8_gu_swiglu_a10_source();
            std::string err;
            static constexpr const char* kAll[] = {
                "poly_a10_q8k8_gu_swiglu_f16_16x16_k8",
                "poly_a10_q8k8_gu_swiglu_simt_f16_r1",
                "poly_a10_q8k8_gu_swiglu_simt_f16_r2",
                "poly_a10_q8k8_gu_swiglu_simt_f16_r3",
            };
            for (const char* k : kAll) {
                auto* pipe = metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (!pipe) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& q8k8_gu_swiglu_a10_source() {
    static const std::string src = read_source(STRATA_POLY_Q8K8_GU_SWIGLU_A10_SOURCE);
    return src;
}

bool q8k8_gu_swiglu_a10_flag_on() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return strata::poly::env::env_tri("STRATA_METAL_DENSE_A10") != 0;
}

size_t q8k8_gu_swiglu_a10_scratch_allocated_bytes() noexcept {
    return scratch_state().alloc_bytes.load(std::memory_order_relaxed);
}

bool q8k8_gu_swiglu_a10_raw(const void* w_gate, const void* w_up, const void* x_h, void* dst_h,
                            int ni, int n_ff, int rows, float clamp_limit, void* stream) {
    if (!w_gate || !w_up || !x_h || !dst_h) return false;
    if (rows < 1 || rows > 32 || n_ff < 1 || n_ff > 4096) return false;
    if (ni < 512 || (ni % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w_gate) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_up) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_h) & 7u) != 0u) {
        return false;
    }

    const uint64_t row_bytes = uint64_t(ni / 256) * 272ULL;
    A10Q8K8GuSwigluArgs a{};
    a.w_gate = w_gate;
    a.w_up = w_up;
    a.x_h = x_h;
    a.dst_h = dst_h;
    a.row_bytes = row_bytes;
    a.m = rows;
    a.n = n_ff;
    a.k = ni;
    a.has_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit)) ? 1 : 0;
    a.clamp_limit = a.has_clamp ? clamp_limit : 0.0f;

    const size_t w_b = size_t(n_ff) * size_t(row_bytes);
    const size_t x_b = size_t(rows) * size_t(ni) * 2ULL;
    const size_t y_b = size_t(rows) * size_t(n_ff) * 2ULL;
    const void* ptrs[4] = {w_gate, w_up, x_h, dst_h};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {w_b, w_b, x_b, y_b};

    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                        uint64_t(2ULL * w_b + x_b + y_b),
                        4ULL * uint64_t(rows) * uint64_t(n_ff) * uint64_t(ni));
    }

    // rows in [1, 3]: 1-output/TG K_SG=4 SIMT (512 TGs) saturates 64 cores in 1 superblock iter.
    // rows in [17, 32]: 16x16 K_SG=8 matmul2d launches 64 TGs (2 M-tiles x 32 N-tiles) at peak tensor BW.
    const bool use_simt = (rows <= 3) && (ni >= 1024);
    const char* kname = "poly_a10_q8k8_gu_swiglu_f16_16x16_k8";
    uint32_t gx = uint32_t((n_ff + 15) / 16);
    uint32_t gy = uint32_t((rows + 15) / 16);
    uint32_t threads = 256u;
    if (use_simt) {
        kname = (rows == 1) ? "poly_a10_q8k8_gu_swiglu_simt_f16_r1"
              : (rows == 2) ? "poly_a10_q8k8_gu_swiglu_simt_f16_r2"
                            : "poly_a10_q8k8_gu_swiglu_simt_f16_r3";
        gx = uint32_t(n_ff);
        gy = 1u;
        threads = 128u;
    }

    std::string err;
    auto* pipe = metal_detail::pipeline(kLibName, q8k8_gu_swiglu_a10_source().c_str(), kname, err,
                                        /*fast_math=*/false);
    if (!pipe || gpu::metal::max_threads(pipe) < threads) return false;
    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {gx, gy, 1u}, {threads, 1u, 1u}, /*threadgroup_bytes=*/0u,
                                         {ptrs, 4u, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

}  // namespace metal_detail

bool metal_q8k8_gu_swiglu_a10_enabled() noexcept {
    if (!metal_detail::q8k8_gu_swiglu_a10_flag_on()) return false;
    if (!metal_dense_a10_enabled()) return false;
    return pipelines_ready();
}

void metal_q8k8_gu_swiglu_a10_set_override(int v) noexcept {
    g_override.store(v, std::memory_order_relaxed);
}

void warm_q8k8_gu_swiglu_a10_pipelines() {
    if (!metal_q8k8_gu_swiglu_a10_enabled()) return;
    (void) scratch_state().ensure(kMaxScratchBytes, nullptr);
}

bool metal_q8k8_gu_swiglu_a10_fits(int gate_type, const void* w_gate,
                                   int up_type, const void* w_up,
                                   int ni, int n_ff, int rows) noexcept {
    if (!metal_q8k8_gu_swiglu_a10_enabled()) return false;
    if (gate_type != 8 || up_type != 8 || !w_gate || !w_up) return false;
    if (rows < 1 || rows > std::min(32, metal_a10_max_decode_rows())) return false;
    // Skip rows in [4, 16]: 16x16 launches only 32 TGs (half of 64-core Apple10 idle), whereas
    // lin_pair fills 64 TGs at ~515 GB/s and swiglu_to_half hides behind route_group_desc in Wave 2.
    // Keep rows in [1, 3] (512-TG SIMT) and [17, 32] (64-TG 2x32 Metal 4 tensor tile, +4-6% on C=4).
    if (rows >= 4 && rows <= 16) return false;
    if (ni < 512 || (ni % 256) != 0 || n_ff < 1 || n_ff > 4096) return false;
    if ((reinterpret_cast<uintptr_t>(w_gate) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_up) & 15u) != 0u) {
        return false;
    }
    if (!metal_planar_pack_registry_active()) return false;
    int64_t g_in = 0, g_out = 0, u_in = 0, u_out = 0;
    if (metal_planar_pack_query_entry(w_gate, &g_in, &g_out) != PlanarPackFormat::Q8_0_K8) return false;
    if (metal_planar_pack_query_entry(w_up, &u_in, &u_out) != PlanarPackFormat::Q8_0_K8) return false;
    return g_in == ni && g_out == n_ff && u_in == ni && u_out == n_ff;
}

void* metal_q8k8_gu_swiglu_a10_f16(const void* w_gate, const void* w_up, const void* x_h,
                                   int ni, int n_ff, int rows, float clamp_limit, void* stream) {
    if (!metal_q8k8_gu_swiglu_a10_enabled() || !x_h) return nullptr;
    const size_t need = size_t(rows) * size_t(n_ff) * 2ULL;
    void* dst_h = scratch_state().ensure(need, stream);
    if (!dst_h) return nullptr;
    if (!metal_detail::q8k8_gu_swiglu_a10_raw(w_gate, w_up, x_h, dst_h, ni, n_ff, rows, clamp_limit, stream)) {
        return nullptr;
    }
    return dst_h;
}

}  // namespace strata::poly
