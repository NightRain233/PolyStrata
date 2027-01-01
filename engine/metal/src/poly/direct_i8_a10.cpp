// metal/src/poly/direct_i8_a10.cpp - Verified Apple10 >= 64 GiB (non-Muse) zero-copy direct-INT8
// prefill policy gate and fused QSA / ShExp direct-INT8 producer launchers.
#include "direct_i8_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_direct_i8_a10";
constexpr int kMinDirectRows = 128;

std::atomic<int> g_override_direct_i8_prefill{-1};

struct DirectI8MulSigArgs {
    const void* p[4]{}; // 0:att, 1:qg_gate, 2:dst_i8, 3:dst_s
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t head_dim = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(DirectI8MulSigArgs) == 48);

struct DirectI8SwigluArgs {
    const void* p[4]{}; // 0:g, 1:u, 2:dst_i8, 3:dst_s
    uint32_t rows = 0;
    uint32_t cols = 0;
    float limit = 0.0f;
    uint32_t pad0 = 0;
};
static_assert(sizeof(DirectI8SwigluArgs) == 48);

bool direct_i8_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::direct_i8_a10_source();
            if (src.empty()) return false;
            std::string err;
            auto* p0 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_mul_sigmoid_to_i8_row", err, false);
            auto* p1 = metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_swiglu_clamp_to_i8_row", err, false);
            return p0 != nullptr && gpu::metal::max_threads(p0) >= 256u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

int compute_max_slice_rows(int cols, int total_rows) noexcept {
    // Keep x_part <= ~33 MiB so even Case B (no PersistentWCache) fits inside 64 MiB DqStore
    // alongside w_part (e.g. 2048x4096 = 8 MiB) while allowing n <= 8192 in 1 shot and 16384 in 2 shots.
    const size_t per_row = size_t(cols) + sizeof(float);
    const size_t raw_max = (size_t(33) << 20) / std::max<size_t>(per_row, 1ULL);
    int max_m = int(std::min<size_t>(raw_max, size_t(total_rows)));
    if (max_m >= 256) max_m &= ~127;
    if (max_m < kMinDirectRows) max_m = kMinDirectRows;
    return std::min(max_m, total_rows);
}

struct MulSigSliceCtx {
    const float* att = nullptr;
    const float* qg_gate = nullptr;
    int head_dim = 0;
    int n_head = 0;
    int rows = 0;
};

bool mul_sig_producer_cb(void* ctx_v, void* x_i8, void* xs,
                         size_t /*x_i8_bytes*/, size_t /*xs_bytes*/, void* stream) {
    const auto* ctx = static_cast<const MulSigSliceCtx*>(ctx_v);
    return metal_detail::direct_i8_mul_sigmoid_to_i8_raw(
        ctx->att, ctx->qg_gate, x_i8, xs, ctx->head_dim, ctx->n_head, ctx->rows, stream);
}

struct SwigluSliceCtx {
    const float* g = nullptr;
    const float* u = nullptr;
    int cols = 0;
    int rows = 0;
    float limit = 0.0f;
};

bool swiglu_producer_cb(void* ctx_v, void* x_i8, void* xs,
                        size_t /*x_i8_bytes*/, size_t /*xs_bytes*/, void* stream) {
    const auto* ctx = static_cast<const SwigluSliceCtx*>(ctx_v);
    return metal_detail::direct_i8_swiglu_clamp_to_i8_raw(
        ctx->g, ctx->u, x_i8, xs, ctx->cols, ctx->rows, ctx->limit, stream);
}

}  // namespace

bool metal_a10_direct_i8_prefill_enabled() noexcept {
    const int ov = g_override_direct_i8_prefill.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::metal_a10_direct_i8_prefill_enabled_for(
            metal_detail::hw_topo(), metal_detail::metal_autotune_enabled(),
            metal_detail::metal_force_m3_enabled(),
            metal_detail::metal_muse_glimmer_active())) {
        return false;
    }
    return metal_detail::mm_backend_is_m4();
}

void set_metal_a10_direct_i8_prefill_for_test(int mode) noexcept {
    g_override_direct_i8_prefill.store(mode, std::memory_order_release);
}

void warm_direct_i8_a10_pipelines() {
    if (!metal_a10_direct_i8_prefill_enabled()) return;
    (void) direct_i8_a10_ready();
}

namespace metal_detail {

const std::string& direct_i8_a10_source() {
    static const std::string src = []() -> std::string {
        try {
            return read_source(STRATA_POLY_DIRECT_I8_A10_SOURCE);
        } catch (...) {
            return {};
        }
    }();
    return src;
}

bool direct_i8_mul_sigmoid_to_i8_raw(const float* att, const float* qg_gate,
                                     void* dst_i8, void* dst_s,
                                     int head_dim, int n_head, int rows, void* stream) {
    if (!att || !qg_gate || !dst_i8 || !dst_s) return false;
    if (head_dim <= 0 || (head_dim & 15) != 0 || n_head <= 0 || rows <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg_gate) |
          reinterpret_cast<uintptr_t>(dst_i8)) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(dst_s) & 3ULL) != 0ULL) {
        return false;
    }
    if (!direct_i8_a10_ready()) return false;
    const int cols = head_dim * n_head;
    const size_t att_b = size_t(rows) * size_t(cols) * sizeof(float);
    const size_t qg_b = (size_t(rows) * size_t(cols) * 2ULL - size_t(head_dim)) * sizeof(float);
    const size_t dst_b = size_t(rows) * size_t(cols);
    const size_t ds_b = size_t(rows) * sizeof(float);

    DirectI8MulSigArgs a{};
    a.p[0] = att;
    a.p[1] = qg_gate;
    a.p[2] = dst_i8;
    a.p[3] = dst_s;
    a.rows = uint32_t(rows);
    a.cols = uint32_t(cols);
    a.head_dim = uint32_t(head_dim);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = uint64_t(att_b) + uint64_t(att_b) + uint64_t(dst_b) + uint64_t(ds_b);
        const uint64_t flops = 4ULL * uint64_t(rows) * uint64_t(cols);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Quantize, bytes, flops);
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {att_b, qg_b, dst_b, ds_b};
    const uint32_t tg = (cols <= 512) ? 32u : ((cols <= 1024) ? 64u : ((cols <= 2048) ? 128u : 256u));
    dispatch(kLibName, direct_i8_a10_source(), "poly_a10_mul_sigmoid_to_i8_row", a, stream,
             {uint32_t(rows), 1u, 1u}, tg, {a.p, 4u, true, nullptr, modes, sizes}, 0, false);
    return true;
}

bool direct_i8_swiglu_clamp_to_i8_raw(const float* g, const float* u,
                                      void* dst_i8, void* dst_s,
                                      int cols, int rows, float limit, void* stream) {
    if (!g || !u || !dst_i8 || !dst_s) return false;
    if (cols <= 0 || (cols & 15) != 0 || rows <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u) |
          reinterpret_cast<uintptr_t>(dst_i8)) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(dst_s) & 3ULL) != 0ULL) {
        return false;
    }
    if (!direct_i8_a10_ready()) return false;
    const size_t in_b = size_t(rows) * size_t(cols) * sizeof(float);
    const size_t dst_b = size_t(rows) * size_t(cols);
    const size_t ds_b = size_t(rows) * sizeof(float);

    DirectI8SwigluArgs a{};
    a.p[0] = g;
    a.p[1] = u;
    a.p[2] = dst_i8;
    a.p[3] = dst_s;
    a.rows = uint32_t(rows);
    a.cols = uint32_t(cols);
    a.limit = limit;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = 2ULL * uint64_t(in_b) + uint64_t(dst_b) + uint64_t(ds_b);
        const uint64_t flops = 5ULL * uint64_t(rows) * uint64_t(cols);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Quantize, bytes, flops);
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {in_b, in_b, dst_b, ds_b};
    const uint32_t gx = (cols <= 512) ? ((uint32_t(rows) + 7u) / 8u) : uint32_t(rows);
    const uint32_t tg = (cols <= 512) ? 256u : ((cols <= 2048) ? 128u : 256u);
    dispatch(kLibName, direct_i8_a10_source(), "poly_a10_swiglu_clamp_to_i8_row", a, stream,
             {gx, 1u, 1u}, tg, {a.p, 4u, true, nullptr, modes, sizes}, 0, false);
    return true;
}

}  // namespace metal_detail

bool metal_direct_i8_mul_sigmoid_wo(const float* att, const float* qg_gate,
                                    int head_dim, int n_head, int rows,
                                    const void* w, int w_type, int w_n_out, int w_n_in, float w_scale,
                                    float* out, void* stream) noexcept {
    if (!metal_a10_direct_i8_prefill_enabled()) return false;
    if (w_scale != 1.0f || rows < kMinDirectRows || head_dim <= 0 || (head_dim & 15) != 0 || n_head <= 0) {
        return false;
    }
    const int cols = head_dim * n_head;
    if (!w || !att || !qg_gate || !out || w_n_in != cols || w_n_out <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg_gate)) & 15ULL) != 0ULL) return false;
    if (!direct_i8_a10_ready()) return false;

    const int max_m = compute_max_slice_rows(cols, rows);
    const int n_slices = (rows + max_m - 1) / max_m;
    const int base_m = rows / n_slices;
    const int rem_m = rows % n_slices;
    if (base_m < kMinDirectRows) return false;

    int r0 = 0;
    for (int si = 0; si < n_slices; ++si) {
        const int cur_m = base_m + (si < rem_m ? 1 : 0);
        MulSigSliceCtx ctx{
            att + size_t(r0) * size_t(cols),
            qg_gate + size_t(r0) * size_t(2 * cols),
            head_dim,
            n_head,
            cur_m,
        };
        if (!metal_detail::metal_dense_i8_mul_direct_x(
                w, w_type, int64_t(w_n_out), int64_t(cols), int64_t(cur_m),
                out + size_t(r0) * size_t(w_n_out), stream, mul_sig_producer_cb, &ctx)) {
            return false;
        }
        r0 += cur_m;
    }
    return true;
}

bool metal_direct_i8_swiglu_down(const float* g, const float* u, int n_ff, int rows, float limit,
                                 const void* w, int w_type, int w_n_out, int w_n_in, float w_scale,
                                 float* out, void* stream) noexcept {
    if (!metal_a10_direct_i8_prefill_enabled()) return false;
    if (w_scale != 1.0f || rows < kMinDirectRows || n_ff <= 0 || (n_ff & 15) != 0) return false;
    if (!w || !g || !u || !out || w_n_in != n_ff || w_n_out <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u)) & 15ULL) != 0ULL) return false;
    if (!direct_i8_a10_ready()) return false;

    const int max_m = compute_max_slice_rows(n_ff, rows);
    const int n_slices = (rows + max_m - 1) / max_m;
    const int base_m = rows / n_slices;
    const int rem_m = rows % n_slices;
    if (base_m < kMinDirectRows) return false;

    int r0 = 0;
    for (int si = 0; si < n_slices; ++si) {
        const int cur_m = base_m + (si < rem_m ? 1 : 0);
        SwigluSliceCtx ctx{
            g + size_t(r0) * size_t(n_ff),
            u + size_t(r0) * size_t(n_ff),
            n_ff,
            cur_m,
            limit,
        };
        if (!metal_detail::metal_dense_i8_mul_direct_x(
                w, w_type, int64_t(w_n_out), int64_t(n_ff), int64_t(cur_m),
                out + size_t(r0) * size_t(w_n_out), stream, swiglu_producer_cb, &ctx,
                /*preserve_f32_xcache=*/true)) {
            return false;
        }
        r0 += cur_m;
    }
    return true;
}

bool metal_direct_i8_shexp_gu_f32(const void* w_gate, int type_gate,
                                  const void* w_up, int type_up,
                                  int n_out_gate, int n_out_up, int n_in,
                                  const float* xn_f32, int rows,
                                  float* g, float* u, void* stream) noexcept {
    if (!metal_a10_direct_i8_prefill_enabled()) return false;
    if (!w_gate || !w_up || !xn_f32 || !g || !u || rows <= 512 || n_in <= 0 ||
        n_out_gate <= 0 || n_out_up <= 0 || n_out_gate != n_out_up) {
        return false;
    }
    // Avoid partial w_gate execution when w_up is an unsupported float weight type (F32=0, BF16=30).
    if (type_gate == 0 || type_gate == 30 || type_up == 0 || type_up == 30) return false;
    if ((reinterpret_cast<uintptr_t>(xn_f32) & 15ULL) != 0ULL) return false;
    if (((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u)) & 15ULL) != 0ULL) return false;

    static std::atomic<uint64_t> next_ep{1};
    const uint64_t ep = 0x8000000000000000ULL | next_ep.fetch_add(1, std::memory_order_relaxed);
    DenseI8EpochScope ep_scope(ep);
    if (!metal_detail::metal_dense_i8_mul_f32_direct(w_gate, type_gate, int64_t(n_out_gate), int64_t(n_in),
                                                     xn_f32, int64_t(rows), g, stream,
                                                     /*tag_f32_borrow=*/true)) {
        return false;
    }
    if (!metal_detail::metal_dense_i8_mul_f32_direct(w_up, type_up, int64_t(n_out_up), int64_t(n_in),
                                                     xn_f32, int64_t(rows), u, stream,
                                                     /*tag_f32_borrow=*/true)) {
        invalidate_dense_i8_x_cache();
        return false;
    }
    return true;
}

}  // namespace strata::poly
