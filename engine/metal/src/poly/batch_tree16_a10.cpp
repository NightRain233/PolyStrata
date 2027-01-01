// metal/src/poly/batch_tree16_a10.cpp - Host dispatchers and lazy scratch for multi-sequence
// PolyTreeSpec16 Metal verification kernels (GDN 1-dispatch & fallback, PLE, and 4 QSA kernels).
#include "batch_tree16_a10.hpp"
#include "gdn_a10.hpp"
#include "gdn_a10_fused.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "mtl4_backend.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "poly_tree.hpp"
#include "quantized.hpp"
#include "tree_leviathan.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_batch_tree16_a10";
constexpr const char* kLibNameBf16 = "poly_batch_tree16_a10_bf16";
constexpr int kMaxVHeads = 64;
constexpr int kMaxTotalRows = 64;
constexpr int kIdxRawRing = 128;
constexpr size_t kHeadDoneStride = 32u; // 128B cacheline stride per (seq, head) to avoid L2 false sharing
constexpr size_t kHeadDoneCount = 64ULL * 64ULL * kHeadDoneStride; // 512 KiB (0 B when unused)
constexpr size_t kHeadDoneBytes = kHeadDoneCount * sizeof(uint32_t);

static_assert(sizeof(PolyTreeSpec16) == 448);
static_assert(offsetof(PolyTreeSpec16, n) == 0);
static_assert(offsetof(PolyTreeSpec16, is_linear) == 1);
static_assert(offsetof(PolyTreeSpec16, max_branch_slot) == 2);
static_assert(offsetof(PolyTreeSpec16, _pad) == 3);
static_assert(offsetof(PolyTreeSpec16, parent) == 8);
static_assert(offsetof(PolyTreeSpec16, depth) == 24);
static_assert(offsetof(PolyTreeSpec16, branch_slot) == 40);
static_assert(offsetof(PolyTreeSpec16, mask) == 56);
static_assert(offsetof(PolyTreeSpec16, anc) == 88);
static_assert(offsetof(PolyTreeSpec16, gdn_anc) == 344);
static_assert(offsetof(PolyTreeSpec16, ple_anc) == 392);
static_assert(offsetof(PolyTreeSpec16, _tail_pad) == 440);
static_assert(Q4GdnRoSeqs::kMaxSeqs == 64);
static_assert(Q4PleRoSeqs::kMaxSeqs == 64);
static_assert(Q4Tree16SeqsDesc::kMaxSeqs == 64);

struct BatchTree16GdnFusedArgs {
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
    const void* past[64]{};
    const void* state[64]{};
    int32_t first[64]{};
    int32_t rows[64]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    const PolyTreeSpec16* d_trees = nullptr;
    int32_t tree_idx[64]{};
    const MetalStepTree16SegMeta* d_segs = nullptr;
};
static_assert(sizeof(BatchTree16GdnFusedArgs) == 1936);
static_assert(sizeof(BatchTree16GdnFusedArgs) < 4096);
static_assert(offsetof(BatchTree16GdnFusedArgs, gated_io) == 80);
static_assert(offsetof(BatchTree16GdnFusedArgs, head_done) == 96);
static_assert(offsetof(BatchTree16GdnFusedArgs, past) == 104);
static_assert(offsetof(BatchTree16GdnFusedArgs, d_trees) == 1664);
static_assert(offsetof(BatchTree16GdnFusedArgs, tree_idx) == 1672);
static_assert(offsetof(BatchTree16GdnFusedArgs, d_segs) == 1928);

struct BatchTree16GdnFallbackArgs {
    const void* p[10]{};
    const void* state[64]{};
    const PolyTreeSpec16* d_trees = nullptr;
    int32_t first[64]{};
    int32_t rows[64]{};
    int32_t tree_idx[64]{};
    int32_t s_dim = 0;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    int32_t _pad = 0;
};
static_assert(sizeof(BatchTree16GdnFallbackArgs) == 1400);
static_assert(sizeof(BatchTree16GdnFallbackArgs) < 4096);
static_assert(offsetof(BatchTree16GdnFallbackArgs, state) == 80);
static_assert(offsetof(BatchTree16GdnFallbackArgs, d_trees) == 592);
static_assert(offsetof(BatchTree16GdnFallbackArgs, first) == 600);
static_assert(offsetof(BatchTree16GdnFallbackArgs, s_dim) == 1368);

struct BatchTree16GdnOutArgs {
    const float* qkv_gate = nullptr;
    const float* o_norm = nullptr;
    float* out = nullptr;
    void* out_xq = nullptr;
    int32_t s_dim = 0;
    int32_t v_heads = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
};
static_assert(sizeof(BatchTree16GdnOutArgs) == 48);

struct BatchTree16PleArgs {
    const void* p[5]{};
    const void* hist[64]{};
    const PolyTreeSpec16* d_trees = nullptr;
    int32_t first[64]{};
    int32_t rows[64]{};
    int32_t tree_idx[64]{};
    int32_t channels = 0;
    int32_t conv_k = 0;
    int32_t dil = 0;
    int32_t n_seqs = 0;
    int32_t total_rows = 0;
    int32_t _pad = 0;
    const MetalStepTree16SegMeta* d_segs = nullptr;
};
static_assert(sizeof(BatchTree16PleArgs) == 1360);
static_assert(sizeof(BatchTree16PleArgs) < 4096);
static_assert(offsetof(BatchTree16PleArgs, hist) == 40);
static_assert(offsetof(BatchTree16PleArgs, d_trees) == 552);
static_assert(offsetof(BatchTree16PleArgs, channels) == 1328);
static_assert(offsetof(BatchTree16PleArgs, d_segs) == 1352);

struct BatchTree16QsaArgs {
    const void* p[4]{};
    const void* rings[64]{};
    const long long* at = nullptr;
    const PolyTreeSpec16* d_trees = nullptr;
    int32_t first[64]{};
    int32_t rows[64]{};
    int32_t tree_idx[64]{};
    int32_t n[8]{};
    float f[4]{};
    int32_t n_seqs = 0;
    int32_t total_rows = 0;
    const MetalStepTree16SegMeta* d_segs = nullptr;
};
static_assert(sizeof(BatchTree16QsaArgs) == 1392);
static_assert(sizeof(BatchTree16QsaArgs) < 4096);
static_assert(offsetof(BatchTree16QsaArgs, rings) == 32);
static_assert(offsetof(BatchTree16QsaArgs, at) == 544);
static_assert(offsetof(BatchTree16QsaArgs, d_trees) == 552);
static_assert(offsetof(BatchTree16QsaArgs, n) == 1328);
static_assert(offsetof(BatchTree16QsaArgs, n_seqs) == 1376);
static_assert(offsetof(BatchTree16QsaArgs, d_segs) == 1384);

inline uint32_t grid_div(size_t n, uint32_t per) noexcept {
    return n > 0 ? static_cast<uint32_t>((n + per - 1u) / per) : 0u;
}

inline size_t q8_bytes(int cols, int rows) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols >> 5) * 36ULL;
}

inline void* map_metal_dev_ptr(const void* ptr) {
    if (!ptr) return nullptr;
    if (void* mp = gpu::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
    return const_cast<void*>(ptr);
}

const std::string& batch_tree16_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_BATCH_TREE16_A10_SOURCE);
    return src;
}

const std::string& batch_tree16_bf16_source() {
    static const std::string src = std::string("#define STRATA_GDN_BF16 1\n") + batch_tree16_source();
    return src;
}

bool batch_tree16_adjoint_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? batch_tree16_bf16_source() : batch_tree16_source();
            const char* k1 = bf16 ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p1_bf16"
                                  : "poly_a10_gdn_adjoint_seqs_tree16_s2_p1";
            const char* k8 = bf16 ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p8_bf16"
                                  : "poly_a10_gdn_adjoint_seqs_tree16_s2_p8";
            const char* k16 = bf16 ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p16_bf16"
                                   : "poly_a10_gdn_adjoint_seqs_tree16_s2_p16";
            auto* ps1 = strata::poly::metal_detail::pipeline(
                lib, src.c_str(), "poly_a10_gdn_conv_l2_gates_ro_seqs_tree16_tgsm", err, /*fast_math=*/true);
            auto* p1 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k1, err, /*fast_math=*/true);
            auto* p8 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k8, err, /*fast_math=*/true);
            auto* p16 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k16, err, /*fast_math=*/true);
            return ps1 != nullptr && gpu::metal::max_threads(ps1) >= 128u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 128u &&
                   p8 != nullptr && gpu::metal::max_threads(p8) >= 128u &&
                   p16 != nullptr && gpu::metal::max_threads(p16) >= 128u;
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

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool is_aligned8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

// Lazy process-lifetime scratch for 1-dispatch fused GDN Tree16 (0 B allocated when unused;
// never allocates inside Metal graph capture).
struct BatchTree16Scratch {
    std::mutex mu;
    std::atomic<void*> head_done{nullptr};
    std::atomic<void*> out_xh{nullptr};
    std::atomic<size_t> out_xh_bytes{0};
    std::vector<void*> orphaned;
    bool hd_failed = false;
    bool xh_failed = false;

    ~BatchTree16Scratch() {
        void* hd = head_done.load(std::memory_order_relaxed);
        void* xh = out_xh.load(std::memory_order_relaxed);
        if (hd || xh || !orphaned.empty()) {
            gpu::device_synchronize();
            if (hd) gpu::free_device(hd);
            if (xh) gpu::free_device(xh);
            for (void* p : orphaned) {
                if (p) gpu::free_device(p);
            }
        }
    }

    uint32_t* ensure_head_done(void* stream) {
        if (void* p = head_done.load(std::memory_order_acquire)) return static_cast<uint32_t*>(p);
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (void* p = head_done.load(std::memory_order_relaxed)) return static_cast<uint32_t*>(p);
        if (hd_failed || gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kHeadDoneBytes) != gpu::kSuccess || !p) {
            hd_failed = true;
            return nullptr;
        }
        if (gpu::memset_device(p, 0, kHeadDoneBytes) != gpu::kSuccess) {
            gpu::free_device(p);
            hd_failed = true;
            return nullptr;
        }
        head_done.store(p, std::memory_order_release);
        return static_cast<uint32_t*>(p);
    }

    void* ensure_out_xh(size_t need_bytes, void* stream) {
        const size_t cur_cap = out_xh_bytes.load(std::memory_order_acquire);
        void* cur = out_xh.load(std::memory_order_relaxed);
        if (cur && cur_cap >= need_bytes) return cur;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        cur = out_xh.load(std::memory_order_relaxed);
        if (cur && out_xh_bytes.load(std::memory_order_relaxed) >= need_bytes) return cur;
        if (xh_failed || gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        const size_t alloc_bytes = std::max<size_t>(need_bytes, 512ULL * 1024ULL);
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, alloc_bytes) != gpu::kSuccess || !p) {
            xh_failed = true;
            return nullptr;
        }
        if ((reinterpret_cast<uintptr_t>(p) & 15ULL) != 0ULL) {
            gpu::free_device(p);
            xh_failed = true;
            return nullptr;
        }
        if (cur) orphaned.push_back(cur);
        out_xh.store(p, std::memory_order_relaxed);
        out_xh_bytes.store(alloc_bytes, std::memory_order_release);
        return p;
    }
};

BatchTree16Scratch& bt16_scratch() {
    static BatchTree16Scratch s;
    return s;
}

int fill_qsa_tree16_args(BatchTree16QsaArgs& a, const Q4Tree16SeqsDesc& desc, int total_rows, const char* fn) {
    if (total_rows <= 0 || total_rows > kMaxTotalRows)
        throw std::invalid_argument(std::string(fn) + ": total_rows must be 1..64");
    if (desc.n_seqs <= 0 || desc.n_seqs > Q4Tree16SeqsDesc::kMaxSeqs)
        throw std::invalid_argument(std::string(fn) + ": n_seqs must be 1..64");
    if (!desc.d_trees || !desc.at)
        throw std::invalid_argument(std::string(fn) + ": d_trees and at must be non-null");

    a.at = static_cast<const long long*>(map_metal_dev_ptr(desc.at));
    a.d_trees = static_cast<const PolyTreeSpec16*>(map_metal_dev_ptr(desc.d_trees));
    a.d_segs = desc.d_segs ? static_cast<const MetalStepTree16SegMeta*>(map_metal_dev_ptr(desc.d_segs)) : nullptr;
    a.n_seqs = desc.n_seqs;
    a.total_rows = total_rows;
    int max_tree_idx = 0;
    for (int si = 0; si < desc.n_seqs; ++si) {
        if (desc.first[si] < 0 || desc.rows[si] < 1 || desc.rows[si] > 16 ||
            desc.first[si] + desc.rows[si] > total_rows) {
            throw std::invalid_argument(std::string(fn) + ": invalid segment range");
        }
        if (desc.tree_idx[si] < 0)
            throw std::invalid_argument(std::string(fn) + ": tree_idx must be >= 0");
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = desc.first[si] + desc.rows[si];
            const int end_j = desc.first[sj] + desc.rows[sj];
            if (!(end_i <= desc.first[sj] || end_j <= desc.first[si]))
                throw std::invalid_argument(std::string(fn) + ": overlapping segments");
        }
        a.first[si] = desc.first[si];
        a.rows[si] = desc.rows[si];
        a.tree_idx[si] = desc.tree_idx[si];
        if (desc.tree_idx[si] > max_tree_idx) max_tree_idx = desc.tree_idx[si];
    }
    return max_tree_idx;
}

std::atomic<int> g_override_batch_mini_tree{-1};
std::atomic<int> g_override_batch_tree16_m{-1};
std::atomic<int> g_override_max_win_graphs{-1};
std::atomic<int> g_override_tree16_indirect_step{-1};

int batch_mini_tree_env_mode() noexcept {
    static const int env_mode =
        parse_batch_mini_tree_env(strata::poly::env::env_str("STRATA_POLY_BATCH_MINI_TREE"));
    return env_mode;
}

int batch_tree16_m_env_val() noexcept {
    static const int env_val =
        parse_batch_tree16_m_env(strata::poly::env::env_nonempty_str("STRATA_POLY_BATCH_MINI_TREE_M"));
    return env_val;
}

size_t max_win_graphs_env_val() noexcept {
    static const size_t env_val = []() noexcept -> size_t {
        if (const char* v = strata::poly::env::env_nonempty_str("STRATA_METAL_MAX_WIN_GRAPHS")) {
            const long n_lim = std::strtol(v, nullptr, 10);
            if (n_lim > 0) return static_cast<size_t>(n_lim);
        }
        return 0u;
    }();
    return env_val;
}

}  // namespace

void metal_batch_mini_tree_set_override(int mode) noexcept {
    g_override_batch_mini_tree.store(mode, std::memory_order_relaxed);
}

int metal_batch_mini_tree_mode() noexcept {
    const int ov = g_override_batch_mini_tree.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    const auto td = metal_detail::metal_tier_defaults_now();
    return resolve_batch_mini_tree_mode(
        batch_mini_tree_env_mode(), td.batch_mini_tree, !metal_detail::metal_force_m3_enabled() && td.batch_tree16_residual);
}

bool metal_batch_mini_tree_greedy_enabled() noexcept {
    const int ov = g_override_batch_mini_tree.load(std::memory_order_relaxed);
    const int eff_env = (ov >= 0) ? ov : batch_mini_tree_env_mode();
    const auto td = metal_detail::metal_tier_defaults_now();
    const int mode = (ov >= 0)
                         ? ov
                         : resolve_batch_mini_tree_mode(
                               eff_env, td.batch_mini_tree,
                               !metal_detail::metal_force_m3_enabled() && td.batch_tree16_residual);
    return resolve_batch_mini_tree_greedy_enabled(eff_env, mode, td.batch_mini_tree);
}

void metal_max_win_graphs_set_override_for_test(int n) noexcept {
    g_override_max_win_graphs.store(n, std::memory_order_relaxed);
}

size_t metal_max_win_graphs(bool allow_tier_promo) noexcept {
    const int ov = g_override_max_win_graphs.load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<size_t>(ov);
    if (ov == -1) {
        const size_t ev = max_win_graphs_env_val();
        if (ev > 0) return ev;
    }
    if (!metal_detail::metal_force_m3_enabled() && allow_tier_promo && metal_batch_mini_tree_mode() == 2) {
        return metal_detail::metal_tier_defaults_now().max_win_graphs;
    }
    return 16u;
}

void metal_batch_tree16_m_set_override(int m) noexcept {
    g_override_batch_tree16_m.store(m, std::memory_order_relaxed);
}

int metal_batch_tree16_m() noexcept {
    const int ov = g_override_batch_tree16_m.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    return resolve_batch_tree16_m(
        batch_tree16_m_env_val(), metal_detail::metal_force_m3_enabled(),
        metal_detail::metal_tier_defaults_now().batch_tree16_m);
}

int metal_batch_tree16_max_n_act() noexcept {
    const int ov = g_override_batch_mini_tree.load(std::memory_order_relaxed);
    const int eff_env = (ov >= 0) ? ov : batch_mini_tree_env_mode();
    return resolve_batch_tree16_max_n_act(
        eff_env, metal_detail::metal_force_m3_enabled(),
        metal_detail::metal_tier_defaults_now().batch_tree16_max_n_act);
}

int metal_batch_tree16_xlane_max_m() noexcept {
    const int ov = g_override_batch_tree16_m.load(std::memory_order_relaxed);
    const int eff_env = (ov >= 0) ? ov : batch_tree16_m_env_val();
    return resolve_batch_tree16_xlane_max_m(
        eff_env, metal_detail::metal_force_m3_enabled(),
        metal_detail::metal_tier_defaults_now().batch_tree16_xlane_max_m);
}

void metal_tree16_indirect_step_set_override_for_test(int v) noexcept {
    g_override_tree16_indirect_step.store(v, std::memory_order_relaxed);
}

bool metal_tree16_indirect_step_enabled() noexcept {
    const int ov = g_override_tree16_indirect_step.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return true;
    return metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo()) &&
           metal_detail::metal_autotune_enabled() &&
           !metal_detail::metal_force_m3_enabled() &&
           gpu::metal::mtl4_active();
}

void warm_batch_tree16_scratch(size_t max_xh_bytes, void* stream) noexcept {
    try {
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return;
        auto& sc = bt16_scratch();
        (void) sc.ensure_head_done(stream);
        if (max_xh_bytes > 0) (void) sc.ensure_out_xh(max_xh_bytes, stream);
    } catch (...) {
    }
}

void warm_batch_tree16_adjoint_pipelines(bool state_bf16) noexcept {
    try {
        if (!metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) return;
        (void) bt16_scratch().ensure_head_done(nullptr);
        (void) batch_tree16_adjoint_ready(state_bf16);
        warm_gdn_a10_fused_pipelines(state_bf16);
    } catch (...) {
    }
}

bool batch_tree16_indirect_ready(size_t max_xh_bytes, bool state_bf16, void* stream) noexcept {
    try {
        if (max_xh_bytes == 0 || !metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) return false;
        auto& sc = bt16_scratch();
        if (!gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            if (!sc.ensure_head_done(stream)) return false;
            if (!sc.ensure_out_xh(max_xh_bytes, stream)) return false;
            if (!batch_tree16_adjoint_ready(state_bf16)) return false;
            warm_gdn_a10_fused_pipelines(state_bf16);
        }
        void* const hd = sc.head_done.load(std::memory_order_acquire);
        void* const xh = sc.out_xh.load(std::memory_order_acquire);
        const size_t xh_cap = sc.out_xh_bytes.load(std::memory_order_acquire);
        return hd != nullptr && xh != nullptr && xh_cap >= max_xh_bytes &&
               batch_tree16_adjoint_ready(state_bf16) &&
               metal_gdn_a10_fused_enabled(state_bf16);
    } catch (...) {
        return false;
    }
}

namespace metal_detail {

bool batch_tree16_gdn_fused_ro_seqs_raw(int p_tiles, bool state_bf16,
                                        const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                        const PolyTreeSpec16* d_trees, const int* tree_idx,
                                        int s_dim, int v_heads, int k_heads, int total_rows,
                                        float eps, void* stream) {
    if (p_tiles != 8 && p_tiles != 16) return false;
    if (s_dim != 128 || k_heads <= 0 || v_heads <= 0 || v_heads > kMaxVHeads || (v_heads % k_heads) != 0)
        return false;
    if (total_rows < 1 || total_rows > kMaxTotalRows || segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs)
        return false;
    if (size_t(segs.n) * size_t(v_heads) * kHeadDoneStride > kHeadDoneCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !out_xh || !head_done || !d_trees) {
        return false;
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    BatchTree16GdnFusedArgs a{};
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
    a.gated_io = static_cast<float*>(map_metal_dev_ptr(gated_io));
    a.out_xh = map_metal_dev_ptr(out_xh);
    a.head_done = static_cast<uint32_t*>(map_metal_dev_ptr(head_done));
    a.d_trees = static_cast<const PolyTreeSpec16*>(map_metal_dev_ptr(d_trees));
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        if (segs.first[si] < 0 || segs.rows[si] < 1 || segs.rows[si] > 16 ||
            segs.first[si] + segs.rows[si] > total_rows || !segs.past[si] || !segs.state[si]) {
            return false;
        }
        const int tidx = tree_idx ? tree_idx[si] : si;
        if (tidx < 0) return false;
        if (tidx > max_tree_idx) max_tree_idx = tidx;
        a.past[si] = map_metal_dev_ptr(segs.past[si]);
        a.state[si] = map_metal_dev_ptr(segs.state[si]);
        a.first[si] = segs.first[si];
        a.rows[si] = segs.rows[si];
        a.tree_idx[si] = tidx;
    }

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
    const size_t hd_b = size_t(segs.n) * size_t(v_heads) * kHeadDoneStride * sizeof(uint32_t);
    const size_t trees_b = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16);

    constexpr size_t kMaxRes = 14 + 2 * Q4GdnRoSeqs::kMaxSeqs;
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
    ptrs[nr] = gated_io;   modes[nr] = gpu::metal::Access::RW; sizes[nr++] = gated_b;
    ptrs[nr] = out_xh;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = xh_b;
    ptrs[nr] = head_done;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = hd_b;
    ptrs[nr] = d_trees;    modes[nr] = gpu::metal::Access::R;  sizes[nr++] = trees_b;
    for (int si = 0; si < segs.n; ++si) {
        ptrs[nr] = segs.past[si];  modes[nr] = gpu::metal::Access::R; sizes[nr++] = past_b;
        ptrs[nr] = segs.state[si]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = st_b;
    }

    const char* kname = state_bf16
        ? ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_seqs_tree16_p8_bf16"
                          : "poly_a10_gdn_fused_ro_seqs_tree16_p16_bf16")
        : ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_seqs_tree16_p8"
                          : "poly_a10_gdn_fused_ro_seqs_tree16_p16");
    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const std::string& src = state_bf16 ? batch_tree16_bf16_source() : batch_tree16_source();

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + (past_b + st_b) * uint64_t(segs.n) +
                               2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b + on_b + 2ULL * gated_b + xh_b + trees_b;
        const uint64_t flops = 4ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               16ULL * uint64_t(total_rows) * uint64_t(conv_dim + d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    metal_detail::dense_i8_clear_prequant_for_x(out_xh);
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {ptrs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
    return true;
}

bool batch_tree16_gdn_adjoint_ro_seqs_raw(int p_tiles, bool state_bf16,
                                          const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                          const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                          float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                          const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                          const PolyTreeSpec16* d_trees, const int* tree_idx,
                                          int s_dim, int v_heads, int k_heads, int total_rows,
                                          float eps, void* stream,
                                          const MetalStepTree16SegMeta* d_segs) {
    if (p_tiles != 1 && p_tiles != 8 && p_tiles != 16) return false;
    if (s_dim != 128 || k_heads <= 0 || v_heads <= 0 || v_heads > kMaxVHeads || (v_heads % k_heads) != 0)
        return false;
    if (total_rows < 1 || total_rows > kMaxTotalRows || segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs)
        return false;
    if (p_tiles != 1 && size_t(segs.n) * size_t(v_heads) * kHeadDoneStride > kHeadDoneCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !out_xh) {
        return false;
    }
    if (p_tiles != 1 && (!gated_io || !head_done)) return false;
    if (!is_aligned16(qkv_gate) || !is_aligned16(ro_qkv) || !is_aligned16(o_norm) || !is_aligned16(out_xh)) {
        return false;
    }
    if (p_tiles != 1 && !is_aligned16(gated_io)) return false;
    if (d_segs && !is_aligned16(d_segs)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    BatchTree16GdnFusedArgs a{};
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
    a.gated_io = gated_io ? static_cast<float*>(map_metal_dev_ptr(gated_io)) : nullptr;
    a.out_xh = map_metal_dev_ptr(out_xh);
    a.head_done = head_done ? static_cast<uint32_t*>(map_metal_dev_ptr(head_done)) : nullptr;
    a.d_trees = d_trees ? static_cast<const PolyTreeSpec16*>(map_metal_dev_ptr(d_trees)) : nullptr;
    a.d_segs = d_segs ? static_cast<const MetalStepTree16SegMeta*>(map_metal_dev_ptr(d_segs)) : nullptr;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    if (!is_aligned16(a.qkv_gate) || !is_aligned16(a.ro_qkv) || !is_aligned16(a.o_norm) || !is_aligned16(a.out_xh)) {
        return false;
    }
    if (p_tiles != 1 && !is_aligned16(a.gated_io)) return false;
    if (a.d_segs && !is_aligned16(a.d_segs)) return false;

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || srows > 16 || int64_t(first) + int64_t(srows) > int64_t(total_rows) ||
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

        const void* dp = map_metal_dev_ptr(segs.past[si]);
        const void* ds = map_metal_dev_ptr(segs.state[si]);
        if (!dp || !ds) return false;
        if (state_bf16 ? (!is_aligned8(segs.state[si]) || !is_aligned8(ds))
                       : (!is_aligned16(segs.state[si]) || !is_aligned16(ds))) {
            return false;
        }
        a.past[si] = dp;
        a.state[si] = ds;
        a.first[si] = first;
        a.rows[si] = srows;
        a.tree_idx[si] = tidx;
    }

    if (!batch_tree16_adjoint_ready(state_bf16)) return false;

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
    const size_t hd_b = size_t(segs.n) * size_t(v_heads) * kHeadDoneStride * sizeof(uint32_t);
    const size_t trees_b = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16);

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const std::string& src = state_bf16 ? batch_tree16_bf16_source() : batch_tree16_source();
    const char* s2_name = state_bf16
        ? ((p_tiles == 1) ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p1_bf16"
                          : ((p_tiles == 8) ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p8_bf16"
                                            : "poly_a10_gdn_adjoint_seqs_tree16_s2_p16_bf16"))
        : ((p_tiles == 1) ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p1"
                          : ((p_tiles == 8) ? "poly_a10_gdn_adjoint_seqs_tree16_s2_p8"
                                            : "poly_a10_gdn_adjoint_seqs_tree16_s2_p16"));

    metal_detail::dense_i8_clear_prequant_for_x(out_xh);

    // Stage 1: TGSM conv4 + SiLU + L2 + gates across all sequences.
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }
    constexpr size_t kMaxS1Res = 11 + Q4GdnRoSeqs::kMaxSeqs;
    const void* s1_ptrs[kMaxS1Res]{};
    gpu::metal::Access s1_modes[kMaxS1Res]{};
    size_t s1_sizes[kMaxS1Res]{};
    size_t s1_nr = 0;
    s1_ptrs[s1_nr] = qkv_gate;   s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = qg_b;
    s1_ptrs[s1_nr] = beta_alpha; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = ba_b;
    s1_ptrs[s1_nr] = conv_w;     s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = cw_b;
    s1_ptrs[s1_nr] = ro_raw_qkv; s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = qkv_b;
    s1_ptrs[s1_nr] = ro_qkv;     s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = qkv_b;
    s1_ptrs[s1_nr] = ro_alpha;   s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = ab_b;
    s1_ptrs[s1_nr] = ro_beta;    s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = ab_b;
    s1_ptrs[s1_nr] = dt;         s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = vh_b;
    s1_ptrs[s1_nr] = a_vec;      s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = vh_b;
    if (d_trees) {
        s1_ptrs[s1_nr] = d_trees; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = trees_b;
    }
    if (d_segs) {
        s1_ptrs[s1_nr] = d_segs; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = sizeof(MetalStepTree16SegMeta);
    }
    for (int si = 0; si < segs.n; ++si) {
        s1_ptrs[s1_nr] = segs.past[si]; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = past_b;
    }
    dispatch(lib, src, "poly_a10_gdn_conv_l2_gates_ro_seqs_tree16_tgsm", a, stream,
             {uint32_t(conv_heads), uint32_t(segs.n), 1u}, 128u,
             {s1_ptrs, s1_nr, true, nullptr, s1_modes, s1_sizes}, 0u, /*fast_math=*/true);

    // Stage 2: multi-sequence Tree16 adjoint query back-propagation + register (P=1) or vec4 (P=8/16) epilogue.
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = st_b * uint64_t(segs.n) + qkv_b + 2ULL * ab_b + qg_b + on_b +
                               (p_tiles == 1 ? 0ULL : 2ULL * gated_b) + xh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 4ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }
    constexpr size_t kMaxS2Res = 10 + Q4GdnRoSeqs::kMaxSeqs;
    const void* s2_ptrs[kMaxS2Res]{};
    gpu::metal::Access s2_modes[kMaxS2Res]{};
    size_t s2_sizes[kMaxS2Res]{};
    size_t s2_nr = 0;
    s2_ptrs[s2_nr] = qkv_gate;  s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = qg_b;
    s2_ptrs[s2_nr] = ro_qkv;    s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = qkv_b;
    s2_ptrs[s2_nr] = ro_alpha;  s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = ab_b;
    s2_ptrs[s2_nr] = ro_beta;   s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = ab_b;
    s2_ptrs[s2_nr] = o_norm;    s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = on_b;
    s2_ptrs[s2_nr] = out_xh;    s2_modes[s2_nr] = gpu::metal::Access::W;  s2_sizes[s2_nr++] = xh_b;
    if (p_tiles != 1) {
        s2_ptrs[s2_nr] = gated_io;  s2_modes[s2_nr] = gpu::metal::Access::RW; s2_sizes[s2_nr++] = gated_b;
        s2_ptrs[s2_nr] = head_done; s2_modes[s2_nr] = gpu::metal::Access::RW; s2_sizes[s2_nr++] = hd_b;
    }
    if (d_trees) {
        s2_ptrs[s2_nr] = d_trees; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = trees_b;
    }
    if (d_segs) {
        s2_ptrs[s2_nr] = d_segs; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = sizeof(MetalStepTree16SegMeta);
    }
    for (int si = 0; si < segs.n; ++si) {
        s2_ptrs[s2_nr] = segs.state[si]; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = st_b;
    }
    dispatch(lib, src, s2_name, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {s2_ptrs, s2_nr, true, nullptr, s2_modes, s2_sizes}, 0u, /*fast_math=*/true);
    return true;
}

}  // namespace metal_detail

void* metal_batch_tree16_gdn_adjoint_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                             const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                             float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                             const float* o_norm, float* gated_io,
                                             const PolyTreeSpec16* d_trees, const int* tree_idx,
                                             int s_dim, int v_heads, int k_heads, int total_rows,
                                             float eps, void* stream, bool state_bf16, int p_tiles,
                                             const MetalStepTree16SegMeta* d_segs) {
    if (!metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) return nullptr;
    if (s_dim != 128 || v_heads <= 0 || v_heads > kMaxVHeads || k_heads <= 0 || (v_heads % k_heads) != 0)
        return nullptr;
    if (total_rows < 1 || total_rows > kMaxTotalRows || segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs)
        return nullptr;

    const bool auto_p1 = (segs.n * v_heads >= 256) &&
                         metal_detail::metal_autotune_enabled() &&
                         metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo());
    const int eff_p = (p_tiles == 1 || p_tiles == 8 || p_tiles == 16)
        ? p_tiles
        : (auto_p1 ? 1 : ((metal_gdn_a10_mode() == 1) ? 8 : 16));
    const size_t d_inner = size_t(v_heads) * size_t(s_dim);
    const size_t xh_bytes = 2ULL * size_t(total_rows) * d_inner;

    void* out_xh = bt16_scratch().ensure_out_xh(xh_bytes, stream);
    if (!out_xh) return nullptr;

    if (p_tiles == 0 && metal_detail::gdn_a10_fused_policy_enabled()) {
        bool all_le8 = true;
        for (int si = 0; si < segs.n; ++si) {
            if (segs.rows[si] < 1 || segs.rows[si] > 8) { all_le8 = false; break; }
        }
        if (all_le8) {
            const int fused_p = metal_detail::gdn_a10_fused_seqs_select_p(segs.n, metal_detail::hw_topo());
            uint32_t* fused_hd = (fused_p == 1) ? nullptr : bt16_scratch().ensure_head_done(stream);
            if ((fused_p == 1 || fused_hd != nullptr) &&
                gdn_a10_fused_seqs_try(state_bf16, qkv_gate, beta_alpha, conv_w, segs,
                                       ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec, o_norm,
                                       gated_io, out_xh, fused_hd, uint32_t(kHeadDoneStride),
                                       d_trees, /*tree_is_spec16=*/true, tree_idx,
                                       s_dim, v_heads, k_heads, total_rows, eps, stream, d_segs)) {
                return out_xh;
            }
        }
    }

    uint32_t* head_done = (eff_p == 1) ? nullptr : bt16_scratch().ensure_head_done(stream);
    if (eff_p != 1 && !head_done) return nullptr;

    if (!metal_detail::batch_tree16_gdn_adjoint_ro_seqs_raw(
            eff_p, state_bf16, qkv_gate, beta_alpha, conv_w, segs, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, o_norm, gated_io, out_xh, head_done, d_trees, tree_idx,
            s_dim, v_heads, k_heads, total_rows, eps, stream, d_segs)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_batch_tree16_gdn_fused_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const float* o_norm, float* gated_io,
                                           const PolyTreeSpec16* d_trees, const int* tree_idx,
                                           int s_dim, int v_heads, int k_heads, int total_rows,
                                           float eps, void* stream, bool state_bf16, int p_tiles) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    if (s_dim != 128 || v_heads <= 0 || v_heads > kMaxVHeads || k_heads <= 0 || (v_heads % k_heads) != 0)
        return nullptr;
    if (total_rows < 1 || total_rows > kMaxTotalRows || segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs)
        return nullptr;

    const int eff_p = (p_tiles == 8 || p_tiles == 16) ? p_tiles : ((metal_gdn_a10_mode() == 1) ? 8 : 16);
    const size_t d_inner = size_t(v_heads) * size_t(s_dim);
    const size_t xh_bytes = 2ULL * size_t(total_rows) * d_inner;

    uint32_t* head_done = bt16_scratch().ensure_head_done(stream);
    if (!head_done) return nullptr;
    void* out_xh = bt16_scratch().ensure_out_xh(xh_bytes, stream);
    if (!out_xh) return nullptr;

    if (!metal_detail::batch_tree16_gdn_fused_ro_seqs_raw(
            eff_p, state_bf16, qkv_gate, beta_alpha, conv_w, segs, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, o_norm, gated_io, out_xh, head_done, d_trees, tree_idx,
            s_dim, v_heads, k_heads, total_rows, eps, stream)) {
        return nullptr;
    }
    return out_xh;
}

void q4_gdn_decode_fused_ro_seqs_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqsTree16& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* out, void* out_xq,
                                        int s_dim, int v_heads, int k_heads, int total_rows,
                                        float eps, void* stream, bool state_bf16) {
    if (total_rows <= 0 || segs.base.n <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: requires s_dim == 128");
    if (total_rows > kMaxTotalRows)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: total_rows exceeds 64");
    if (segs.base.n > Q4GdnRoSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: segs.base.n exceeds kMaxSeqs");
    if (!segs.d_trees)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: d_trees must be non-null");

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: out_xq requires d_inner % 32 == 0");

    int max_tree_idx = 0;
    for (int si = 0; si < segs.base.n; ++si) {
        if (segs.base.first[si] < 0 || segs.base.rows[si] < 1 || segs.base.rows[si] > 16 ||
            segs.base.first[si] + segs.base.rows[si] > total_rows ||
            !segs.base.past[si] || !segs.base.state[si]) {
            throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: invalid segment range or null state");
        }
        if (segs.tree_idx[si] < 0)
            throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree16: tree_idx must be >= 0");
        if (segs.tree_idx[si] > max_tree_idx) max_tree_idx = segs.tree_idx[si];
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;
    const size_t tree_b = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16);

    BatchTree16GdnFallbackArgs a{};
    a.p[0] = map_metal_dev_ptr(qkv_gate);
    a.p[1] = map_metal_dev_ptr(beta_alpha);
    a.p[2] = map_metal_dev_ptr(conv_w);
    a.p[3] = map_metal_dev_ptr(ro_qkv);
    a.p[4] = map_metal_dev_ptr(ro_alpha);
    a.p[5] = map_metal_dev_ptr(ro_beta);
    a.p[6] = map_metal_dev_ptr(dt);
    a.p[7] = map_metal_dev_ptr(a_vec);
    a.p[8] = map_metal_dev_ptr(out);
    a.p[9] = map_metal_dev_ptr(ro_raw_qkv);
    a.d_trees = static_cast<const PolyTreeSpec16*>(map_metal_dev_ptr(segs.d_trees));
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.base.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    for (int si = 0; si < segs.base.n; ++si) {
        a.state[si] = map_metal_dev_ptr(segs.base.past[si]);
        a.first[si] = segs.base.first[si];
        a.rows[si] = segs.base.rows[si];
        a.tree_idx[si] = segs.tree_idx[si];
    }

    // Pass 1: conv4 + SiLU + L2 + alpha/beta gates
    {
        const void* r1[10 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m1[10 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s1[10 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r1[nr] = qkv_gate;     m1[nr] = gpu::metal::Access::R; s1[nr++] = qg_b;
        r1[nr] = beta_alpha;   m1[nr] = gpu::metal::Access::R; s1[nr++] = ba_b;
        r1[nr] = conv_w;       m1[nr] = gpu::metal::Access::R; s1[nr++] = cw_b;
        r1[nr] = ro_qkv;       m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_raw_qkv;   m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_alpha;     m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = ro_beta;      m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = dt;           m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        r1[nr] = a_vec;        m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        r1[nr] = segs.d_trees; m1[nr] = gpu::metal::Access::R; s1[nr++] = tree_b;
        for (int si = 0; si < segs.base.n; ++si) {
            r1[nr] = segs.base.past[si]; m1[nr] = gpu::metal::Access::R; s1[nr++] = past_b;
        }
        metal_detail::dispatch(kLibName, batch_tree16_source(), "q4_gdn_conv_l2_gates_ro_seqs_tree16_kernel",
                               a, stream, {uint32_t(conv_heads + 1), uint32_t(segs.base.n), 1u}, uint32_t(s_dim),
                               {r1, nr, true, nullptr, m1, s1});
    }

    // Pass 2: RO state recurrence (supports up to 7 branch points)
    for (int si = 0; si < segs.base.n; ++si) a.state[si] = map_metal_dev_ptr(segs.base.state[si]);
    {
        const void* r2[5 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m2[5 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s2[5 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r2[nr] = ro_qkv;       m2[nr] = gpu::metal::Access::R; s2[nr++] = qkv_b;
        r2[nr] = ro_alpha;     m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = ro_beta;      m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = out;          m2[nr] = gpu::metal::Access::W; s2[nr++] = out_b;
        r2[nr] = segs.d_trees; m2[nr] = gpu::metal::Access::R; s2[nr++] = tree_b;
        for (int si = 0; si < segs.base.n; ++si) {
            r2[nr] = segs.base.state[si]; m2[nr] = gpu::metal::Access::R; s2[nr++] = st_b;
        }
        const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
        const std::string& src = state_bf16 ? batch_tree16_bf16_source() : batch_tree16_source();
        const char* kname = state_bf16 ? "q4_gdn_state_reg_ro_seqs_tree16_128_kernel_bf16"
                                       : "q4_gdn_state_reg_ro_seqs_tree16_128_kernel";
        metal_detail::dispatch(lib, src, kname, a, stream,
                               {uint32_t(v_heads * (s_dim / 4)), uint32_t(segs.base.n), 1u}, 128u,
                               {r2, nr, true, nullptr, m2, s2});
    }

    // Pass 3: RMSNorm + o_norm + sigmoid(z) (+ optional Q8_1 quantization)
    {
        BatchTree16GdnOutArgs a3{};
        a3.qkv_gate = static_cast<const float*>(map_metal_dev_ptr(qkv_gate));
        a3.o_norm = static_cast<const float*>(map_metal_dev_ptr(o_norm));
        a3.out = static_cast<float*>(map_metal_dev_ptr(out));
        a3.out_xq = map_metal_dev_ptr(out_xq);
        a3.s_dim = s_dim;
        a3.v_heads = v_heads;
        a3.conv_dim = conv_dim;
        a3.eps = eps;

        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, on_b, out_b, xq_b};
        metal_detail::dispatch(kLibName, batch_tree16_source(),
                               out_xq ? "q4_tree16_gdn_out_sigmoid_quant_1" : "q4_tree16_gdn_out_sigmoid_quant_0",
                               a3, stream, {uint32_t(total_rows * v_heads), 1u, 1u}, uint32_t(s_dim),
                               {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_ple_ro_seqs_tree16(const float* conv_in, const float* gated, const float* w_conv,
                           const Q4PleRoSeqsTree16& segs, float* ro_in, float* hidden,
                           int channels, int conv_k, int dil, int total_rows, void* stream,
                           const MetalStepTree16SegMeta* d_segs) {
    if (total_rows <= 0 || segs.base.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_ro_seqs_tree16: hist_len must be 1..16");
    if (total_rows > kMaxTotalRows)
        throw std::invalid_argument("q4_ple_ro_seqs_tree16: total_rows exceeds 64");
    if (segs.base.n > Q4PleRoSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_ple_ro_seqs_tree16: segs.base.n exceeds kMaxSeqs");
    if (!segs.d_trees || !conv_in || !gated || !w_conv || !ro_in || !hidden)
        throw std::invalid_argument("q4_ple_ro_seqs_tree16: null buffer");

    BatchTree16PleArgs a{};
    a.p[0] = map_metal_dev_ptr(conv_in);
    a.p[1] = map_metal_dev_ptr(gated);
    a.p[2] = map_metal_dev_ptr(w_conv);
    a.p[3] = map_metal_dev_ptr(ro_in);
    a.p[4] = map_metal_dev_ptr(hidden);
    a.d_trees = static_cast<const PolyTreeSpec16*>(map_metal_dev_ptr(segs.d_trees));
    a.d_segs = d_segs ? static_cast<const MetalStepTree16SegMeta*>(map_metal_dev_ptr(d_segs)) : nullptr;
    a.channels = channels;
    a.conv_k = conv_k;
    a.dil = dil;
    a.n_seqs = segs.base.n;
    a.total_rows = total_rows;

    const void* refs[7 + Q4PleRoSeqs::kMaxSeqs]{};
    gpu::metal::Access modes[7 + Q4PleRoSeqs::kMaxSeqs]{};
    size_t sizes[7 + Q4PleRoSeqs::kMaxSeqs]{};
    size_t nr = 0;
    const size_t row_b = 4ULL * size_t(total_rows) * size_t(channels);
    const size_t hist_b = 4ULL * size_t(channels) * size_t(hlen);
    refs[nr] = conv_in; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = row_b;
    refs[nr] = gated;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = row_b;
    refs[nr] = w_conv;  modes[nr] = gpu::metal::Access::R;  sizes[nr++] = 4ULL * size_t(channels) * size_t(conv_k);
    refs[nr] = ro_in;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = row_b;
    refs[nr] = hidden;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = row_b;

    int max_tree_idx = 0;
    for (int si = 0; si < segs.base.n; ++si) {
        if (segs.base.first[si] < 0 || segs.base.rows[si] < 1 || segs.base.rows[si] > 16 ||
            segs.base.first[si] + segs.base.rows[si] > total_rows || !segs.base.hist[si]) {
            throw std::invalid_argument("q4_ple_ro_seqs_tree16: invalid segment range or null hist");
        }
        if (segs.tree_idx[si] < 0)
            throw std::invalid_argument("q4_ple_ro_seqs_tree16: tree_idx must be >= 0");
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = segs.base.first[si] + segs.base.rows[si];
            const int end_j = segs.base.first[sj] + segs.base.rows[sj];
            if (!(end_i <= segs.base.first[sj] || end_j <= segs.base.first[si]))
                throw std::invalid_argument("q4_ple_ro_seqs_tree16: overlapping segments");
        }
        a.first[si] = segs.base.first[si];
        a.rows[si] = segs.base.rows[si];
        a.tree_idx[si] = segs.tree_idx[si];
        a.hist[si] = map_metal_dev_ptr(segs.base.hist[si]);
        if (segs.tree_idx[si] > max_tree_idx) max_tree_idx = segs.tree_idx[si];
        refs[nr] = segs.base.hist[si];
        modes[nr] = gpu::metal::Access::R;
        sizes[nr++] = hist_b;
    }
    refs[nr] = segs.d_trees;
    modes[nr] = gpu::metal::Access::R;
    sizes[nr++] = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16);
    if (d_segs) {
        refs[nr] = d_segs;
        modes[nr] = gpu::metal::Access::R;
        sizes[nr++] = sizeof(MetalStepTree16SegMeta);
    }

    metal_detail::dispatch(kLibName, batch_tree16_source(), "q4_ple_ro_seqs_tree16_kernel", a, stream,
                           {grid_div(size_t(channels), 256u), uint32_t(segs.base.n), 1u}, 256u,
                           {refs, nr, true, nullptr, modes, sizes});
}

void q4_tree16_build_dense_sel_seqs(const Q4Tree16SeqsDesc& desc, int32_t* sel_ids, int sel_cap,
                                    int32_t* sel_count, int total_rows, void* stream) {
    if (total_rows <= 0 || sel_cap <= 0 || desc.n_seqs <= 0) return;
    if (!sel_ids || !sel_count)
        throw std::invalid_argument("q4_tree16_build_dense_sel_seqs: sel_ids and sel_count must be non-null");

    BatchTree16QsaArgs a{};
    const int max_tree_idx = fill_qsa_tree16_args(a, desc, total_rows, "q4_tree16_build_dense_sel_seqs");
    a.p[0] = map_metal_dev_ptr(sel_ids);
    a.p[1] = map_metal_dev_ptr(sel_count);
    a.n[0] = sel_cap;

    const void* refs[5] = {sel_ids, sel_count, desc.d_trees, desc.at, desc.d_segs};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R};
    const size_t sizes[5] = {4ULL * size_t(total_rows) * size_t(sel_cap),
                             4ULL * size_t(total_rows),
                             size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16),
                             16ULL * size_t(total_rows),
                             sizeof(MetalStepTree16SegMeta)};
    metal_detail::dispatch(kLibName, batch_tree16_source(), "q4_tree16_build_dense_sel_seqs_kernel", a, stream,
                           {uint32_t(total_rows), 1u, 1u}, 256u,
                           {refs, desc.d_segs ? 5u : 4u, true, nullptr, modes, sizes});
}

void q4_tree16_idx_stash_pool_seqs(const float* idx_kraw, const float* w_k_norm, const float* const* idx_raw_rings,
                                   float* ro_kraw_dst, float* spec_pool_dst, const Q4Tree16SeqsDesc& desc,
                                   int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                                   int total_rows, float eps, void* stream) {
    if (total_rows <= 0 || desc.n_seqs <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % 32) != 0)
        throw std::invalid_argument("q4_tree16_idx_stash_pool_seqs: idx_dim must be a multiple of 32 up to 256");
    if (idx_block < 1)
        throw std::invalid_argument("q4_tree16_idx_stash_pool_seqs: idx_block must be >= 1");
    if (!idx_kraw || !ro_kraw_dst)
        throw std::invalid_argument("q4_tree16_idx_stash_pool_seqs: idx_kraw and ro_kraw_dst must be non-null");
    if (spec_pool_dst && (!w_k_norm || !idx_raw_rings))
        throw std::invalid_argument("q4_tree16_idx_stash_pool_seqs: missing pooling buffers");
    if (spec_pool_dst && idx_block > kIdxRawRing)
        throw std::invalid_argument("q4_tree16_idx_stash_pool_seqs: idx_block exceeds ring size");

    BatchTree16QsaArgs a{};
    const int max_tree_idx = fill_qsa_tree16_args(a, desc, total_rows, "q4_tree16_idx_stash_pool_seqs");
    a.p[0] = map_metal_dev_ptr(idx_kraw);
    a.p[1] = map_metal_dev_ptr(w_k_norm);
    a.p[2] = map_metal_dev_ptr(ro_kraw_dst);
    a.p[3] = map_metal_dev_ptr(spec_pool_dst);
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = sections;
    a.f[0] = theta_scale;
    a.f[1] = eps;

    const size_t kraw_b = 4ULL * size_t(total_rows) * size_t(idx_dim);
    const size_t norm_b = 4ULL * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);

    const void* refs[7 + Q4Tree16SeqsDesc::kMaxSeqs]{};
    gpu::metal::Access modes[7 + Q4Tree16SeqsDesc::kMaxSeqs]{};
    size_t sizes[7 + Q4Tree16SeqsDesc::kMaxSeqs]{};
    size_t nr = 0;
    refs[nr] = idx_kraw;     modes[nr] = gpu::metal::Access::R; sizes[nr++] = kraw_b;
    refs[nr] = ro_kraw_dst;  modes[nr] = gpu::metal::Access::W; sizes[nr++] = kraw_b;
    refs[nr] = desc.d_trees; modes[nr] = gpu::metal::Access::R; sizes[nr++] = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16);
    refs[nr] = desc.at;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(total_rows);
    if (desc.d_segs) {
        refs[nr] = desc.d_segs; modes[nr] = gpu::metal::Access::R; sizes[nr++] = sizeof(MetalStepTree16SegMeta);
    }
    if (spec_pool_dst) {
        refs[nr] = w_k_norm;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = norm_b;
        refs[nr] = spec_pool_dst; modes[nr] = gpu::metal::Access::W; sizes[nr++] = kraw_b;
        const size_t rings_start = nr;
        for (int si = 0; si < desc.n_seqs; ++si) {
            if (!idx_raw_rings[si])
                throw std::invalid_argument("q4_tree16_idx_stash_pool_seqs: null idx_raw_rings entry");
            a.rings[si] = map_metal_dev_ptr(idx_raw_rings[si]);
            bool dup = false;
            for (size_t k = rings_start; k < nr; ++k) {
                if (refs[k] == idx_raw_rings[si]) { dup = true; break; }
            }
            if (!dup) {
                refs[nr] = idx_raw_rings[si];
                modes[nr] = gpu::metal::Access::R;
                sizes[nr++] = ring_b;
            }
        }
    }

    metal_detail::dispatch(kLibName, batch_tree16_source(), "q4_tree16_idx_stash_pool_seqs_kernel", a, stream,
                           {uint32_t(total_rows), 1u, 1u}, uint32_t(idx_dim),
                           {refs, nr, true, nullptr, modes, sizes});
}

void q4_tree16_qsa_score_spec_seqs(const float* idx_q, const float* spec_pool, float* score,
                                   const Q4Tree16SeqsDesc& desc, int score_stride, int max_blocks,
                                   int idx_heads, int idx_dim, int idx_block, int total_rows, void* stream) {
    if (total_rows <= 0 || max_blocks <= 0 || desc.n_seqs <= 0 || !spec_pool) return;
    if (!idx_q || !score)
        throw std::invalid_argument("q4_tree16_qsa_score_spec_seqs: idx_q and score must be non-null");
    if (idx_block < 1 || idx_dim < 1 || idx_heads < 1 || score_stride < 1)
        throw std::invalid_argument("q4_tree16_qsa_score_spec_seqs: invalid shape");

    BatchTree16QsaArgs a{};
    const int max_tree_idx = fill_qsa_tree16_args(a, desc, total_rows, "q4_tree16_qsa_score_spec_seqs");
    a.p[0] = map_metal_dev_ptr(idx_q);
    a.p[1] = map_metal_dev_ptr(spec_pool);
    a.p[2] = map_metal_dev_ptr(score);
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;
    a.n[5] = ((idx_dim == 128) && (((uintptr_t(a.p[0]) | uintptr_t(a.p[1])) & 15u) == 0u)) ? 1 : 0;

    const void* refs[6] = {idx_q, spec_pool, score, desc.d_trees, desc.at, desc.d_segs};
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::RW, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[6] = {4ULL * size_t(total_rows) * size_t(idx_heads) * size_t(idx_dim),
                             4ULL * size_t(total_rows) * size_t(idx_dim),
                             4ULL * size_t(total_rows) * size_t(score_stride),
                             size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16),
                             16ULL * size_t(total_rows),
                             sizeof(MetalStepTree16SegMeta)};
    metal_detail::dispatch(kLibName, batch_tree16_source(), "q4_tree16_qsa_score_spec_seqs_kernel", a, stream,
                           {uint32_t(total_rows), 1u, 1u}, 128u,
                           {refs, desc.d_segs ? 6u : 5u, true, nullptr, modes, sizes});
}

void q4_tree16_remap_sel_ids_seqs(int32_t* sel_ids, int32_t* sel_count, const Q4Tree16SeqsDesc& desc,
                                  int sel_cap, int total_rows, void* stream) {
    if (total_rows <= 0 || sel_cap <= 0 || desc.n_seqs <= 0) return;
    if (!sel_ids || !sel_count)
        throw std::invalid_argument("q4_tree16_remap_sel_ids_seqs: sel_ids and sel_count must be non-null");

    BatchTree16QsaArgs a{};
    const int max_tree_idx = fill_qsa_tree16_args(a, desc, total_rows, "q4_tree16_remap_sel_ids_seqs");
    a.p[0] = map_metal_dev_ptr(sel_ids);
    a.p[1] = map_metal_dev_ptr(sel_count);
    a.n[0] = sel_cap;

    const void* refs[5] = {sel_ids, sel_count, desc.d_trees, desc.at, desc.d_segs};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::RW, gpu::metal::Access::RW,
                                         gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R};
    const size_t sizes[5] = {4ULL * size_t(total_rows) * size_t(sel_cap),
                             4ULL * size_t(total_rows),
                             size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec16),
                             16ULL * size_t(total_rows),
                             sizeof(MetalStepTree16SegMeta)};
    metal_detail::dispatch(kLibName, batch_tree16_source(), "q4_tree16_remap_sel_ids_seqs_kernel", a, stream,
                           {uint32_t(total_rows), 1u, 1u}, 256u,
                           {refs, desc.d_segs ? 5u : 4u, true, nullptr, modes, sizes});
}

}  // namespace strata::poly
