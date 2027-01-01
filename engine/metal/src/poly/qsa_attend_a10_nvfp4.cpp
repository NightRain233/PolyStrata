// metal/src/poly/qsa_attend_a10_nvfp4.cpp - Apple10 Ultra (>=96 GiB), Pro (>=64 GiB), and M5 16 GiB Metal 4 MPP V4
// Warp-Specialized Zero-sS Reg-Softmax NVFP4-G16 QSA Prefill Attention host launcher.
#include "qsa_attend_a10_nvfp4.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/runtime.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly::metal_detail {
namespace {

constexpr const char* kLibName = "poly_qsa_attend_a10_nvfp4";
constexpr const char* kKernelNonCow = "q4_qsa_attend_a10_nvfp4_v4";
constexpr const char* kKernelCow = "q4_qsa_attend_a10_nvfp4_v4_cow";
constexpr const char* kKernelLayoutProbe = "q4_qsa_attend_a10_nvfp4_layout_probe";

std::atomic<int> g_qsa_attend_a10_nvfp4_override{-1};

struct Q4Args {
    const void* p[15]{};
    const void* pfx_p[4]{};
    int64_t pos = 0;
    int64_t turn0 = 0;
    uint64_t stride = 0;
    uint64_t kv_rs = 0;
    uint64_t v_rs = 0;
    int n[12]{};
    uint32_t snaps = 0;
    float f[4]{};
    int32_t pfx_len = 0;
    int32_t pfx_blocks = 0;
    int32_t pad = 0;
};
static_assert(sizeof(Q4Args) == 272);

inline uint32_t grid_div(size_t n, size_t d) noexcept {
    return uint32_t((n + d - 1) / d);
}

inline void append_unique_ref(const void** refs, gpu::metal::Access* modes, size_t* sizes, size_t& nr,
                              const void* ptr, gpu::metal::Access mode, size_t bytes) noexcept {
    if (!ptr) return;
    for (size_t i = 0; i < nr; ++i) {
        if (refs[i] == ptr) {
            if (modes[i] != mode) modes[i] = gpu::metal::Access::RW;
            if (sizes[i] == 0ULL || bytes == 0ULL) sizes[i] = 0ULL;
            else if (bytes > sizes[i]) sizes[i] = bytes;
            return;
        }
    }
    refs[nr] = ptr;
    modes[nr] = mode;
    sizes[nr] = bytes;
    ++nr;
}

bool run_layout_probe_once() noexcept {
    if (metal_force_m3_enabled() || !mm_backend_is_m4() || !hw_topo().is_apple10) return false;
    static std::atomic<int> layout_ok{-1};
    const int cached = layout_ok.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) return cached != 0;

    static std::mutex probe_mu;
    std::lock_guard<std::mutex> lk(probe_mu);
    const int again = layout_ok.load(std::memory_order_acquire);
    if (again >= 0) return again != 0;

    bool ok = false;
    try {
        const std::string& src = qsa_attend_a10_nvfp4_source();
        if (!src.empty()) {
            std::string err;
            auto* probe_pso = strata::poly::metal_detail::pipeline(
                kLibName, src.c_str(), kKernelLayoutProbe, err, /*fast_math=*/false);
            if (probe_pso != nullptr && gpu::metal::max_threads(probe_pso) >= 256u) {
                MTL::Device* dev = gpu::metal::device();
                if (dev != nullptr) {
                    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
                    MTL::Buffer* buf = dev->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
                    MTL::CommandQueue* queue = dev->newCommandQueue();
                    if (buf != nullptr && queue != nullptr) {
                        *static_cast<uint32_t*>(buf->contents()) = 0u;
                        MTL::CommandBuffer* cb = queue->commandBuffer();
                        if (cb != nullptr) {
                            MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
                            if (enc != nullptr) {
                                enc->setComputePipelineState(probe_pso);
                                enc->setBuffer(buf, 0, 0);
                                enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                                enc->endEncoding();
                                cb->commit();
                                cb->waitUntilCompleted();
                                const uint32_t flag = *static_cast<const uint32_t*>(buf->contents());
                                ok = (cb->status() == MTL::CommandBufferStatusCompleted && flag == 1u);
                            }
                        }
                    }
                    if (queue) queue->release();
                    if (buf) buf->release();
                    if (pool) pool->release();
                }
            }
        }
    } catch (...) {
        ok = false;
    }
    layout_ok.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

}  // namespace

const std::string& qsa_attend_a10_nvfp4_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_ATTEND_A10_NVFP4_SOURCE);
    return src;
}

bool qsa_attend_a10_nvfp4_layout_probe_ok() noexcept {
    return run_layout_probe_once();
}

bool qsa_attend_a10_nvfp4_ready(bool has_cow) noexcept {
    if (metal_force_m3_enabled() || !mm_backend_is_m4() || !hw_topo().is_apple10) return false;
    if (!run_layout_probe_once()) return false;
    struct ReadySlot {
        std::atomic<int> v{-1};
    };
    static ReadySlot cache[2];
    const int idx = has_cow ? 1 : 0;
    const int cached = cache[idx].v.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) return cached != 0;
    bool ok = false;
    try {
        const std::string& src = qsa_attend_a10_nvfp4_source();
        if (!src.empty()) {
            std::string err;
            const char* kname = has_cow ? kKernelCow : kKernelNonCow;
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kname, err, /*fast_math=*/false);
            ok = (p != nullptr && gpu::metal::max_threads(p) >= 256u);
        }
    } catch (...) {
        ok = false;
    }
    cache[idx].v.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

void set_qsa_attend_a10_nvfp4_for_test(int mode) noexcept {
    g_qsa_attend_a10_nvfp4_override.store(mode, std::memory_order_release);
}

bool qsa_attend_a10_nvfp4_enabled() noexcept {
    const int ov = g_qsa_attend_a10_nvfp4_override.load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (!gpu::metal::optimize()) return false;
    if (metal_force_m3_enabled()) return false;
    if (!mm_backend_is_m4()) return false;
    const auto& topo = hw_topo();
    if (ov > 0) {
        return topo.is_apple10 && qsa_attend_a10_nvfp4_ready(/*has_cow=*/false);
    }
    return (is_apple10_verified_tier(topo) || is_apple10_m5_16g_tier(topo)) &&
           metal_autotune_enabled();
}

bool qsa_attend_a10_nvfp4_can_use(const void* qh, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                  const float* out, int dim, int n_head, int n_kv, int ring,
                                  const QsaKv2Seg* pfx) noexcept {
    if (!qsa_attend_a10_nvfp4_enabled()) return false;
    if (ring != 0 || dim != 256 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 8) return false;
    if (!qh || !k_nvfp4 || !v_nvfp4 || !out) return false;
    if (((uintptr_t(qh) | uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4) | uintptr_t(out)) & 15u) != 0u) {
        return false;
    }
    if (pfx != nullptr && pfx->pfx_len < 0) return false;
    const bool has_cow = (pfx != nullptr && pfx->pfx_len > 0);
    if (has_cow) {
        if (!pfx->k_nvfp4 || !pfx->v_nvfp4) return false;
        if (((uintptr_t(pfx->k_nvfp4) | uintptr_t(pfx->v_nvfp4)) & 15u) != 0u) return false;
    }
    return qsa_attend_a10_nvfp4_ready(has_cow);
}

void qsa_attend_a10_nvfp4_dispatch(const void* qh, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* out, int dim, int n_head, int n_kv, int rows,
                                   float scale, void* stream,
                                   const QsaKv2Seg* pfx, const int32_t* merge_keys) {
    if (rows <= 0) return;
    if (pfx != nullptr && pfx->pfx_len < 0) {
        throw std::invalid_argument("qsa_attend_a10_nvfp4_dispatch: negative pfx_len");
    }
    const bool has_cow = (pfx != nullptr && pfx->pfx_len > 0);
    if (!qh || !k_nvfp4 || !v_nvfp4 || !out || !sel_count || sel_cap < 0 || (sel_cap > 0 && !sel_ids) ||
        dim != 256 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0 || (n_head / n_kv) > 8 ||
        (((uintptr_t(qh) | uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4) | uintptr_t(out)) & 15u) != 0u) ||
        ((uintptr_t(sel_count) & 3u) != 0u) ||
        (sel_cap > 0 && ((uintptr_t(sel_ids) & 3u) != 0u)) ||
        (has_cow && (!pfx->k_nvfp4 || !pfx->v_nvfp4 ||
                     (((uintptr_t(pfx->k_nvfp4) | uintptr_t(pfx->v_nvfp4)) & 15u) != 0u)))) {
        throw std::invalid_argument("qsa_attend_a10_nvfp4_dispatch: invalid args");
    }
    const int32_t* eff_merge_keys =
        (!has_cow && merge_keys != nullptr && sel_cap > 0 && ((uintptr_t(merge_keys) & 3u) == 0u))
            ? merge_keys
            : nullptr;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t rows_pad = size_t((rows + 7) & ~7);
    const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t pfx_nv4_b = has_cow
        ? size_t(pfx->pfx_len) * kv_nvfp4_bytes_per_row(n_kv, dim)
        : 0ULL;

    Q4Args a;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.p[9] = out;
    a.p[13] = qh;
    a.p[14] = eff_merge_keys;
    if (has_cow) {
        a.pfx_p[0] = pfx->k_nvfp4;
        a.pfx_p[2] = pfx->v_nvfp4;
        a.pfx_len = pfx->pfx_len;
    }
    a.n[0] = sel_cap;
    a.n[1] = 1;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = 0;
    a.n[6] = rows;
    a.f[0] = scale;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_b_per_row = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) *
                                      uint64_t(kv_nvfp4_bytes_per_head(dim));
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                      qh_b + q_b + kv_b_per_row * uint64_t(rows),
                                      4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim));
    }

    const void* refs[10]{};
    gpu::metal::Access modes[10]{};
    size_t sizes[10]{};
    size_t nr = 0;
    append_unique_ref(refs, modes, sizes, nr, k_nvfp4, gpu::metal::Access::R, 0ULL);
    append_unique_ref(refs, modes, sizes, nr, v_nvfp4, gpu::metal::Access::R, 0ULL);
    if (has_cow) {
        append_unique_ref(refs, modes, sizes, nr, pfx->k_nvfp4, gpu::metal::Access::R, pfx_nv4_b);
        append_unique_ref(refs, modes, sizes, nr, pfx->v_nvfp4, gpu::metal::Access::R, pfx_nv4_b);
    }
    if (sel_cap > 0 && sel_ids != nullptr) {
        append_unique_ref(refs, modes, sizes, nr, sel_ids, gpu::metal::Access::R, ids_b);
    }
    if (eff_merge_keys != nullptr) {
        append_unique_ref(refs, modes, sizes, nr, eff_merge_keys, gpu::metal::Access::R, ids_b);
    }
    append_unique_ref(refs, modes, sizes, nr, sel_count, gpu::metal::Access::R, cnt_b);
    append_unique_ref(refs, modes, sizes, nr, out, gpu::metal::Access::W, q_b);
    append_unique_ref(refs, modes, sizes, nr, qh, gpu::metal::Access::R, qh_b);

    dispatch(kLibName, qsa_attend_a10_nvfp4_source(), has_cow ? kKernelCow : kKernelNonCow, a, stream,
             {uint32_t(n_kv), grid_div(size_t(rows), 2u), 1u}, 256u,
             {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
}

void warmup_qsa_attend_a10_nvfp4_pipelines(bool has_cow) noexcept {
    if (!qsa_attend_a10_nvfp4_enabled()) return;
    (void) qsa_attend_a10_nvfp4_ready(has_cow);
}

}  // namespace strata::poly::metal_detail
