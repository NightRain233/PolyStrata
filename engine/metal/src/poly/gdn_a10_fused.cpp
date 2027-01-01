// metal/src/poly/gdn_a10_fused.cpp - Apple10 single-dispatch fused GDN Stage-1
// (conv1d + SiLU + L2 + alpha/beta gates) prologue + Stage-2 Adjoint Query Back-Propagation
// decode (zero cross-TG sync, +0 B extra VRAM, +0 new engine switches).
#include "gdn_a10_fused.hpp"
#include "gdn_a10.hpp"
#include "gdn_a10_fused_msl.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "poly_tree.hpp"
#include "quantized.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibNameFused = "poly_gdn_a10_fused";
constexpr const char* kLibNameFusedBf16 = "poly_gdn_a10_fused_bf16";
constexpr int kMaxVHeads = 64;
constexpr int kMaxFusedRows = 8;

std::atomic<int> g_override_gdn_a10_fused{-1};
std::atomic<bool> g_fused_ready_probed{false};
std::atomic<bool> g_fused_bf16_ready_probed{false};
std::atomic<uint64_t> g_fused_solo_dispatch_count{0};
std::atomic<uint64_t> g_fused_seqs_dispatch_count{0};

struct GdnA10FusedSoloArgs {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    const float* past = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* state = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const PolyTreeSpec16* d_tree = nullptr;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t rows = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    uint32_t head_done_stride = 1u;
};
static_assert(sizeof(GdnA10FusedSoloArgs) == 152, "GdnA10FusedSoloArgs size mismatch");

struct GdnA10FusedSeqsArgs {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const void* past[Q4GdnRoSeqs::kMaxSeqs]{};
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    const void* d_trees = nullptr;
    int32_t tree_idx[Q4GdnRoSeqs::kMaxSeqs]{};
    uint32_t head_done_stride = 1u;
    int32_t tree_is_spec16 = 0;
    const MetalStepTree16SegMeta* d_segs = nullptr;
};
static_assert(sizeof(GdnA10FusedSeqsArgs) == 1944, "GdnA10FusedSeqsArgs size mismatch");
static_assert(sizeof(GdnA10FusedSeqsArgs) < 4096, "GdnA10FusedSeqsArgs exceeds Metal setBytes limit");
static_assert(offsetof(GdnA10FusedSeqsArgs, d_trees) == 1664);
static_assert(offsetof(GdnA10FusedSeqsArgs, tree_idx) == 1672);
static_assert(offsetof(GdnA10FusedSeqsArgs, head_done_stride) == 1928);
static_assert(offsetof(GdnA10FusedSeqsArgs, tree_is_spec16) == 1932);
static_assert(offsetof(GdnA10FusedSeqsArgs, d_segs) == 1936);

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool is_aligned8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

inline void* map_metal_dev_ptr(const void* ptr) noexcept {
    if (!ptr) return nullptr;
    if (void* mp = gpu::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
    return const_cast<void*>(ptr);
}

bool gdn_a10_fused_ready(bool state_bf16) noexcept {
    auto compile = [](bool bf16) -> bool {
        if (bf16) g_fused_bf16_ready_probed.store(true, std::memory_order_release);
        else g_fused_ready_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameFusedBf16 : kLibNameFused;
            const auto& src = bf16 ? metal_detail::gdn_a10_fused_bf16_source()
                                   : metal_detail::gdn_a10_fused_source();
            static constexpr const char* kKernelsFp32[4] = {
                "poly_a10_gdn_fused_conv_adjoint_solo_p4",
                "poly_a10_gdn_fused_conv_adjoint_solo_p8",
                "poly_a10_gdn_fused_conv_adjoint_seqs_p4",
                "poly_a10_gdn_fused_conv_adjoint_seqs_p1",
            };
            static constexpr const char* kKernelsBf16[4] = {
                "poly_a10_gdn_fused_conv_adjoint_solo_p4_bf16",
                "poly_a10_gdn_fused_conv_adjoint_solo_p8_bf16",
                "poly_a10_gdn_fused_conv_adjoint_seqs_p4_bf16",
                "poly_a10_gdn_fused_conv_adjoint_seqs_p1_bf16",
            };
            const char* const* ks = bf16 ? kKernelsBf16 : kKernelsFp32;
            for (int i = 0; i < 4; ++i) {
                auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), ks[i], err, /*fast_math=*/true);
                if (p == nullptr || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& gdn_a10_fused_source() {
    static const std::string src(kGdnA10FusedMslSource);
    return src;
}

const std::string& gdn_a10_fused_bf16_source() {
    static const std::string src = std::string("#define STRATA_GDN_BF16 1\n") + gdn_a10_fused_source();
    return src;
}

bool gdn_a10_fused_policy_enabled() noexcept {
    const int ov = g_override_gdn_a10_fused.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return true;
    if (!gpu::metal::optimize()) return false;
    if (!metal_autotune_enabled()) return false;
    if (metal_force_m3_enabled()) return false;
    return metal_tier_defaults_now().gdn_conv_adjoint_fused;
}

int gdn_a10_fused_solo_select_p(const MetalHwTopo& topo) noexcept {
    return is_apple10_ultra_96g_tier(topo) ? 8 : 4;
}

int gdn_a10_fused_seqs_select_p(int n_seqs, const MetalHwTopo& topo) noexcept {
    if (n_seqs <= 1) return 4;
    return (is_apple10_ultra_96g_tier(topo) && n_seqs <= 8) ? 4 : 1;
}

bool gdn_a10_fused_ready_probed_for_test(bool state_bf16) noexcept {
    return (state_bf16 ? g_fused_bf16_ready_probed : g_fused_ready_probed).load(std::memory_order_acquire);
}

bool gdn_a10_fused_solo_raw(int p_tiles,
                            const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* state, const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                            int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                            uint32_t head_done_stride, bool state_bf16) {
    if (p_tiles != 4 && p_tiles != 8) return false;
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (s_dim != 128 || k_heads <= 0 || v_heads <= 0 || v_heads > kMaxVHeads ||
        (v_heads % k_heads) != 0 || rows < 1 || rows > kMaxFusedRows) {
        return false;
    }
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    const bool st_ok = state_bf16 ? is_aligned8(state) : is_aligned16(state);
    if (!is_aligned16(qkv_gate) || !is_aligned16(conv_w) || !is_aligned16(past) ||
        !is_aligned16(ro_raw_qkv) || !is_aligned16(ro_qkv) || !st_ok ||
        !is_aligned16(o_norm) || !is_aligned16(gated_io) || !is_aligned16(out_xh)) {
        return false;
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10FusedSoloArgs a{};
    a.qkv_gate = static_cast<const float*>(map_metal_dev_ptr(qkv_gate));
    a.beta_alpha = static_cast<const float*>(map_metal_dev_ptr(beta_alpha));
    a.conv_w = static_cast<const float*>(map_metal_dev_ptr(conv_w));
    a.past = static_cast<const float*>(map_metal_dev_ptr(past));
    a.ro_raw_qkv = static_cast<float*>(map_metal_dev_ptr(ro_raw_qkv));
    a.ro_qkv = static_cast<float*>(map_metal_dev_ptr(ro_qkv));
    a.ro_alpha = static_cast<float*>(map_metal_dev_ptr(ro_alpha));
    a.ro_beta = static_cast<float*>(map_metal_dev_ptr(ro_beta));
    a.dt = static_cast<const float*>(map_metal_dev_ptr(dt));
    a.a_vec = static_cast<const float*>(map_metal_dev_ptr(a_vec));
    a.state = static_cast<const float*>(map_metal_dev_ptr(state));
    a.o_norm = static_cast<const float*>(map_metal_dev_ptr(o_norm));
    a.gated_io = static_cast<float*>(map_metal_dev_ptr(gated_io));
    a.out_xh = map_metal_dev_ptr(out_xh);
    a.head_done = static_cast<uint32_t*>(map_metal_dev_ptr(head_done));
    a.d_tree = d_tree ? static_cast<const PolyTreeSpec16*>(map_metal_dev_ptr(d_tree)) : nullptr;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const bool st_dev_ok = state_bf16 ? is_aligned8(a.state) : is_aligned16(a.state);
    if (!is_aligned16(a.qkv_gate) || !is_aligned16(a.conv_w) || !is_aligned16(a.past) ||
        !is_aligned16(a.ro_raw_qkv) || !is_aligned16(a.ro_qkv) || !st_dev_ok ||
        !is_aligned16(a.o_norm) || !is_aligned16(a.gated_io) || !is_aligned16(a.out_xh)) {
        return false;
    }

    if (!gdn_a10_fused_ready(state_bf16)) return false;
    g_fused_solo_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
    dense_i8_clear_prequant_for_x(out_xh);

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);
    const size_t tree_b = sizeof(PolyTreeSpec16);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b +
                               st_b + on_b + 2ULL * gated_b + xh_b + (d_tree ? tree_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(rows) * uint64_t(conv_dim) +
                               4ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    const void* ptrs[16] = {
        qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
        dt, a_vec, state, o_norm, gated_io, out_xh, head_done, d_tree,
    };
    const gpu::metal::Access modes[16] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::RW, gpu::metal::Access::R,
    };
    const size_t sizes[16] = {
        qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b,
        vh_b, vh_b, st_b, on_b, gated_b, xh_b, hd_b, tree_b,
    };

    const char* lib = state_bf16 ? kLibNameFusedBf16 : kLibNameFused;
    const auto& src = state_bf16 ? gdn_a10_fused_bf16_source() : gdn_a10_fused_source();
    const char* kname = state_bf16
                            ? ((p_tiles == 8) ? "poly_a10_gdn_fused_conv_adjoint_solo_p8_bf16"
                                              : "poly_a10_gdn_fused_conv_adjoint_solo_p4_bf16")
                            : ((p_tiles == 8) ? "poly_a10_gdn_fused_conv_adjoint_solo_p8"
                                              : "poly_a10_gdn_fused_conv_adjoint_solo_p4");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), 1u, 1u}, 128u,
             {ptrs, d_tree ? 16u : 15u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
    return true;
}

bool gdn_a10_fused_seqs_raw(int p_tiles, bool state_bf16,
                            const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, uint32_t head_done_stride,
                            const void* d_trees, bool tree_is_spec16, const int* tree_idx,
                            int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                            const MetalStepTree16SegMeta* d_segs) {
    if (p_tiles != 1 && p_tiles != 4) return false;
    if (s_dim != 128 || k_heads <= 0 || v_heads <= 0 || v_heads > kMaxVHeads ||
        (v_heads % k_heads) != 0 || total_rows < 1 || total_rows > 512) {
        return false;
    }
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !out_xh) {
        return false;
    }
    if (p_tiles != 1) {
        if (head_done_stride < 1u || head_done_stride > 64u || !gated_io || !head_done) return false;
        if (!is_aligned16(gated_io)) return false;
    }
    if (!is_aligned16(qkv_gate) || !is_aligned16(conv_w) || !is_aligned16(ro_raw_qkv) ||
        !is_aligned16(ro_qkv) || !is_aligned16(o_norm) || !is_aligned16(out_xh)) {
        return false;
    }

    void* dp_trees = nullptr;
    if (d_trees != nullptr) {
        if (gpu::host_device_pointer_raw(&dp_trees, const_cast<void*>(d_trees)) != gpu::kSuccess || !dp_trees) {
            return false;
        }
    }
    void* dp_segs = nullptr;
    if (d_segs != nullptr) {
        if (!is_aligned16(d_segs)) return false;
        if (gpu::host_device_pointer_raw(&dp_segs, const_cast<MetalStepTree16SegMeta*>(d_segs)) != gpu::kSuccess ||
            !dp_segs || !is_aligned16(dp_segs)) {
            return false;
        }
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10FusedSeqsArgs a{};
    a.qkv_gate = static_cast<const float*>(map_metal_dev_ptr(qkv_gate));
    a.beta_alpha = static_cast<const float*>(map_metal_dev_ptr(beta_alpha));
    a.conv_w = static_cast<const float*>(map_metal_dev_ptr(conv_w));
    a.ro_raw_qkv = static_cast<float*>(map_metal_dev_ptr(ro_raw_qkv));
    a.ro_qkv = static_cast<float*>(map_metal_dev_ptr(ro_qkv));
    a.ro_alpha = static_cast<float*>(map_metal_dev_ptr(ro_alpha));
    a.ro_beta = static_cast<float*>(map_metal_dev_ptr(ro_beta));
    a.dt = static_cast<const float*>(map_metal_dev_ptr(dt));
    a.a_vec = static_cast<const float*>(map_metal_dev_ptr(a_vec));
    a.o_norm = static_cast<const float*>(map_metal_dev_ptr(o_norm));
    a.gated_io = (p_tiles == 1) ? nullptr : static_cast<float*>(map_metal_dev_ptr(gated_io));
    a.out_xh = map_metal_dev_ptr(out_xh);
    a.head_done = (p_tiles == 1) ? nullptr : static_cast<uint32_t*>(map_metal_dev_ptr(head_done));
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.d_trees = dp_trees;
    a.head_done_stride = (p_tiles == 1) ? 1u : head_done_stride;
    a.tree_is_spec16 = tree_is_spec16 ? 1 : 0;
    a.d_segs = static_cast<const MetalStepTree16SegMeta*>(dp_segs);

    if (!is_aligned16(a.qkv_gate) || !is_aligned16(a.conv_w) || !is_aligned16(a.ro_raw_qkv) ||
        !is_aligned16(a.ro_qkv) || !is_aligned16(a.o_norm) || !is_aligned16(a.out_xh)) {
        return false;
    }
    if (p_tiles != 1 && !is_aligned16(a.gated_io)) return false;

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || srows > kMaxFusedRows ||
            int64_t(first) + int64_t(srows) > int64_t(total_rows) ||
            !segs.past[si] || !segs.state[si]) {
            return false;
        }
        const int tidx = d_trees ? (tree_idx ? tree_idx[si] : si) : 0;
        if (tidx < 0) return false;
        if (tidx > max_tree_idx) max_tree_idx = tidx;

        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        if (!is_aligned16(segs.past[si]) || !is_aligned16(dp)) return false;
        if (state_bf16 ? (!is_aligned8(segs.state[si]) || !is_aligned8(ds))
                       : (!is_aligned16(segs.state[si]) || !is_aligned16(ds))) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
        a.tree_idx[si] = tidx;
    }

    if (!gdn_a10_fused_ready(state_bf16)) return false;
    g_fused_seqs_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
    dense_i8_clear_prequant_for_x(out_xh);

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = (p_tiles == 1) ? 0ULL : (4ULL * size_t(segs.n) * size_t(v_heads) * size_t(head_done_stride));
    const size_t tree_elem_b = tree_is_spec16 ? sizeof(PolyTreeSpec16) : sizeof(PolyTreeSpec);
    const size_t trees_b = (static_cast<size_t>(max_tree_idx) + 1u) * tree_elem_b;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + (past_b + st_b) * uint64_t(segs.n) +
                               2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b + on_b +
                               (p_tiles == 1 ? 0ULL : 2ULL * gated_b) + xh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim) +
                               4ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    constexpr size_t kMaxRes = 15 + 2 * Q4GdnRoSeqs::kMaxSeqs;
    const void* ptrs[kMaxRes]{};
    gpu::metal::Access modes[kMaxRes]{};
    size_t sizes[kMaxRes]{};
    size_t nr = 0;
    ptrs[nr] = qkv_gate;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = qg_b;
    ptrs[nr] = beta_alpha; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = ba_b;
    ptrs[nr] = conv_w;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = cw_b;
    ptrs[nr] = ro_raw_qkv; modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_qkv;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_alpha;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = ro_beta;    modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = dt;         modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = a_vec;      modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = o_norm;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = on_b;
    ptrs[nr] = out_xh;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = xh_b;
    if (p_tiles != 1) {
        ptrs[nr] = gated_io;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = gated_b;
        ptrs[nr] = head_done; modes[nr] = gpu::metal::Access::RW; sizes[nr++] = hd_b;
    }
    if (d_trees) {
        ptrs[nr] = d_trees; modes[nr] = gpu::metal::Access::R; sizes[nr++] = trees_b;
    }
    if (d_segs) {
        ptrs[nr] = d_segs; modes[nr] = gpu::metal::Access::R; sizes[nr++] = sizeof(MetalStepTree16SegMeta);
    }
    for (int si = 0; si < segs.n; ++si) {
        ptrs[nr] = segs.past[si];  modes[nr] = gpu::metal::Access::R; sizes[nr++] = past_b;
        ptrs[nr] = segs.state[si]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = st_b;
    }

    const char* lib = state_bf16 ? kLibNameFusedBf16 : kLibNameFused;
    const auto& src = state_bf16 ? gdn_a10_fused_bf16_source() : gdn_a10_fused_source();
    const char* kname = state_bf16
                            ? ((p_tiles == 1) ? "poly_a10_gdn_fused_conv_adjoint_seqs_p1_bf16"
                                              : "poly_a10_gdn_fused_conv_adjoint_seqs_p4_bf16")
                            : ((p_tiles == 1) ? "poly_a10_gdn_fused_conv_adjoint_seqs_p1"
                                              : "poly_a10_gdn_fused_conv_adjoint_seqs_p4");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {ptrs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
    return true;
}

uint64_t gdn_a10_fused_solo_dispatch_count_for_test() noexcept {
    return g_fused_solo_dispatch_count.load(std::memory_order_relaxed);
}

uint64_t gdn_a10_fused_seqs_dispatch_count_for_test() noexcept {
    return g_fused_seqs_dispatch_count.load(std::memory_order_relaxed);
}

}  // namespace metal_detail

void metal_gdn_a10_fused_set_override(int v) noexcept {
    g_override_gdn_a10_fused.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_fused_enabled(bool state_bf16) noexcept {
    const int ov = g_override_gdn_a10_fused.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return gdn_a10_fused_ready(state_bf16);
    if (!metal_detail::gdn_a10_fused_policy_enabled()) return false;
    if (!metal_gdn_a10_tree_adjoint_enabled() && !metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) {
        return false;
    }
    return gdn_a10_fused_ready(state_bf16);
}

void warm_gdn_a10_fused_pipelines(bool state_bf16) {
    (void) metal_gdn_a10_fused_enabled(state_bf16);
}

bool gdn_a10_fused_solo_try(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* state, const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                            int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                            uint32_t head_done_stride, bool state_bf16) {
    const int ov = g_override_gdn_a10_fused.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0) {
        if (!metal_detail::gdn_a10_fused_policy_enabled()) return false;
        if (!metal_gdn_a10_tree_adjoint_enabled()) return false;
    }
    if (!state_bf16 && rows >= 4 && rows <= 16 && metal_gdn_a10_nax_f32_enabled()) {
        return false;
    }
    const int p_tiles = metal_detail::gdn_a10_fused_solo_select_p(metal_detail::hw_topo());
    return metal_detail::gdn_a10_fused_solo_raw(
        p_tiles, qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
        dt, a_vec, state, o_norm, gated_io, out_xh, head_done, d_tree,
        s_dim, v_heads, k_heads, rows, eps, stream, head_done_stride, state_bf16);
}

bool gdn_a10_fused_seqs_try(bool state_bf16,
                            const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, uint32_t head_done_stride,
                            const void* d_trees, bool tree_is_spec16, const int* tree_idx,
                            int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                            const MetalStepTree16SegMeta* d_segs) {
    const int ov = g_override_gdn_a10_fused.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0) {
        if (!metal_detail::gdn_a10_fused_policy_enabled()) return false;
        if (!metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) return false;
    }
    const int p_tiles = metal_detail::gdn_a10_fused_seqs_select_p(segs.n, metal_detail::hw_topo());
    return metal_detail::gdn_a10_fused_seqs_raw(
        p_tiles, state_bf16, qkv_gate, beta_alpha, conv_w, segs,
        ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec, o_norm,
        gated_io, out_xh, head_done, head_done_stride,
        d_trees, tree_is_spec16, tree_idx,
        s_dim, v_heads, k_heads, total_rows, eps, stream, d_segs);
}

}  // namespace strata::poly
