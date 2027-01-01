// metal/src/poly/qsa_a10_dense_nvfp4.cpp - Apple10 high-occupancy 0-TGSM 0-barrier Split-K
// dense causal NVFP4-G16 attention host launcher (rows <= 16, dim == 256, G <= 8; e.g. QSA dense regime ctx <= 2048).
#include "qsa_a10_dense_nvfp4.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "qsa_a10.hpp"
#include "quantized.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_qsa_a10_dense_nvfp4";

constexpr const char* kMergeKernel = "q4_a10_dense_nvfp4_merge";
constexpr const char* kMergeGateHalfKernel = "q4_a10_dense_nvfp4_merge_gate_half";

constexpr const char* kBaseSplitKernels[] = {
    "q4_a10_dense_nvfp4_split",
    "q4_a10_dense_nvfp4_split_ring",
    "q4_a10_dense_nvfp4_split_cow",
};

constexpr const char* kFexpSplitKernels[] = {
    "q4_a10_dense_nvfp4_split_fexp",
    "q4_a10_dense_nvfp4_split_ring_fexp",
    "q4_a10_dense_nvfp4_split_cow_fexp",
};

constexpr const char* kTree16BaseSplitKernels[] = {
    "q4_a10_dense_nvfp4_split_tree16",
    "q4_a10_dense_nvfp4_split_tree16_cow",
};

constexpr const char* kTree16FexpSplitKernels[] = {
    "q4_a10_dense_nvfp4_split_tree16_fexp",
    "q4_a10_dense_nvfp4_split_tree16_cow_fexp",
};

constexpr const char* kTree16SlutBaseSplitKernels[] = {
    "q4_a10_dense_nvfp4_split_tree16_slut",
    "q4_a10_dense_nvfp4_split_tree16_cow_slut",
};

constexpr const char* kTree16SlutFexpSplitKernels[] = {
    "q4_a10_dense_nvfp4_split_tree16_slut_fexp",
    "q4_a10_dense_nvfp4_split_tree16_cow_slut_fexp",
};

std::atomic<int> g_override_dense_nvfp4{-1};
std::atomic<int> g_override_dense_nvfp4_mgh{-1};

struct QsaA10DenseNvfp4SplitArgs {
    const void* q = nullptr;
    const void* k_nvfp4 = nullptr;
    const void* v_nvfp4 = nullptr;
    const void* pfx_k_nvfp4 = nullptr;
    const void* pfx_v_nvfp4 = nullptr;
    const void* at = nullptr;
    const void* tree_masks = nullptr;
    void*       part_acc = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    int64_t     pos = 0;
    int32_t     rows = 0;
    int32_t     n_splits = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     ring = 0;
    int32_t     pfx_len = 0;
    float       scale = 0.0f;
    int32_t     pad = 0;
};
static_assert(sizeof(QsaA10DenseNvfp4SplitArgs) == 120);

struct QsaA10DenseNvfp4MergeArgs {
    const void* part_acc = nullptr;
    const void* part_m = nullptr;
    const void* part_l = nullptr;
    void*       out = nullptr;
    int32_t     n_splits = 0;
    int32_t     n_head = 0;
    int32_t     rows = 0;
    int32_t     pad = 0;
};
static_assert(sizeof(QsaA10DenseNvfp4MergeArgs) == 48);

struct QsaA10DenseNvfp4MergeGateHalfArgs {
    const void* part_acc = nullptr;
    const void* part_m = nullptr;
    const void* part_l = nullptr;
    const void* gate = nullptr;
    void*       out_xh = nullptr;
    int32_t     n_splits = 0;
    int32_t     n_head = 0;
    int32_t     rows = 0;
    int32_t     gate_stride_elems = 0;
    int32_t     gate_col_off = 0;
    int32_t     pad = 0;
};
static_assert(sizeof(QsaA10DenseNvfp4MergeGateHalfArgs) == 64);

inline const void* map_metal_dev_ptr(const void* ptr) {
    if (!ptr) return nullptr;
    if (void* mp = gpu::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
    return ptr;
}

inline bool ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) noexcept {
    if (!a || !b || ab == 0u || bb == 0u) return false;
    const uintptr_t al = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bl = reinterpret_cast<uintptr_t>(b);
    if (al > std::numeric_limits<uintptr_t>::max() - ab ||
        bl > std::numeric_limits<uintptr_t>::max() - bb) {
        return true;
    }
    return al < (bl + bb) && bl < (al + ab);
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

}  // namespace

namespace metal_detail {

const std::string& qsa_a10_dense_nvfp4_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_A10_DENSE_NVFP4_SOURCE);
    return src;
}

bool qsa_a10_dense_nvfp4_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kMergeKernel, err, /*fast_math=*/false);
            if (mp == nullptr || gpu::metal::max_threads(mp) < 32u) {
                return false;
            }
            for (const char* k : kBaseSplitKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

bool qsa_a10_dense_nvfp4_fexp_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kMergeKernel, err, /*fast_math=*/false);
            if (mp == nullptr || gpu::metal::max_threads(mp) < 32u) {
                return false;
            }
            for (const char* k : kFexpSplitKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

bool qsa_a10_dense_nvfp4_tree16_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kMergeKernel, err, /*fast_math=*/false);
            if (mp == nullptr || gpu::metal::max_threads(mp) < 32u) {
                return false;
            }
            for (const char* k : kTree16BaseSplitKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

bool qsa_a10_dense_nvfp4_tree16_fexp_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kMergeKernel, err, /*fast_math=*/false);
            if (mp == nullptr || gpu::metal::max_threads(mp) < 32u) {
                return false;
            }
            for (const char* k : kTree16FexpSplitKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

bool qsa_a10_dense_nvfp4_tree16_slut_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kMergeKernel, err, /*fast_math=*/false);
            if (mp == nullptr || gpu::metal::max_threads(mp) < 32u) {
                return false;
            }
            for (const char* k : kTree16SlutBaseSplitKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

bool qsa_a10_dense_nvfp4_tree16_slut_fexp_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kMergeKernel, err, /*fast_math=*/false);
            if (mp == nullptr || gpu::metal::max_threads(mp) < 32u) {
                return false;
            }
            for (const char* k : kTree16SlutFexpSplitKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

bool qsa_a10_dense_nvfp4_merge_gate_half_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_dense_nvfp4_source();
            std::string err;
            auto* mp = strata::poly::metal_detail::pipeline(
                kLibName, src.c_str(), kMergeGateHalfKernel, err, /*fast_math=*/false);
            return mp != nullptr && gpu::metal::max_threads(mp) >= 32u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

int qsa_a10_dense_nvfp4_pick_splits(int rows, int n_head, int n_kv, int dim,
                                    int64_t max_keys, size_t part_floats, int gpu_cores) noexcept {
    if (rows <= 0 || n_head <= 0 || n_kv <= 0 || (n_head % n_kv) != 0 || dim != 256 || max_keys <= 0) {
        return 0;
    }
    const int G = n_head / n_kv;
    if (G < 1 || G > 8) return 0;
    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return 0;
    const int max_by_keys = int(std::clamp<int64_t>((max_keys + 15) / 16, 1, 64));
    const int cores = std::max(1, gpu_cores);
    // Target ~2 TGs/core across {rows, n_kv, n_splits} so every core stays saturated without over-splitting.
    const int target_tgs = std::max(16, cores * 2);
    const int base_tgs = std::max(1, rows * n_kv);
    const int want_splits = (target_tgs + base_tgs - 1) / base_tgs;
    return std::clamp(want_splits, 1, std::min({32, max_by_keys, max_by_buf}));
}

bool qsa_a10_dense_nvfp4_raw(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                             int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, float scale, void* stream,
                             bool whole, const long long* at, int room, int ring, float* ml_out,
                             const QsaKv2Seg* pfx, bool fexp, int force_splits,
                             const uint16_t* tree_masks, bool use_slut,
                             const float* gate, int64_t gate_col_off,
                             int64_t gate_stride_elems, void* out_xh,
                             bool* out_xh_ready) {
    if (out_xh_ready) *out_xh_ready = false;
    if (whole || ml_out != nullptr) return false;
    if (dim != 256 || rows < 1 || rows > 16 || n_kv < 1 || n_head < n_kv || (n_head % n_kv) != 0) {
        return false;
    }
    const int G = n_head / n_kv;
    if (G < 1 || G > 8) return false;
    if (!q || !out || !part_buf) return false;
    if (((uintptr_t(q) | uintptr_t(out) | uintptr_t(part_buf)) & 15u) != 0u) return false;
    if (at != nullptr) {
        if (room < 1) return false;
        if ((uintptr_t(at) & 7u) != 0u) return false;
    }
    const bool has_tree = (tree_masks != nullptr);
    if (has_tree) {
        if (ring != 0) return false;
        if ((uintptr_t(tree_masks) & 1u) != 0u) return false;
        if (at == nullptr && pos < 0) return false;
    }

    const bool has_cow = (pfx != nullptr && pfx->pfx_len > 0);
    if (has_cow) {
        if (!pfx->k_nvfp4 || !pfx->v_nvfp4) return false;
        if (((uintptr_t(pfx->k_nvfp4) | uintptr_t(pfx->v_nvfp4)) & 3u) != 0u) return false;
        if ((k_nvfp4 == nullptr) != (v_nvfp4 == nullptr)) return false;
        if (k_nvfp4 && (((uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4)) & 3u) != 0u)) return false;
    } else {
        if (!k_nvfp4 || !v_nvfp4) return false;
        if (((uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4)) & 3u) != 0u) return false;
    }

    const int64_t max_keys = at ? int64_t(room) : (pos + int64_t(rows));
    if (max_keys <= 0) return false;

    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return false;

    const int n_splits = (force_splits > 0)
        ? std::min({64, force_splits, max_by_buf})
        : qsa_a10_dense_nvfp4_pick_splits(rows, n_head, n_kv, dim, max_keys, part_floats, hw_topo().gpu_cores);
    if (n_splits < 1) return false;

    const bool kv_aligned16 =
        (!k_nvfp4 || (uintptr_t(k_nvfp4) & 15u) == 0u) &&
        (!v_nvfp4 || (uintptr_t(v_nvfp4) & 15u) == 0u) &&
        (!has_cow || (((uintptr_t(pfx->k_nvfp4) | uintptr_t(pfx->v_nvfp4)) & 15u) == 0u));

    bool active_slut = false;
    bool use_fexp = false;
    if (use_slut && has_tree && kv_aligned16) {
        if (fexp && qsa_a10_dense_nvfp4_tree16_slut_fexp_ready()) {
            active_slut = true;
            use_fexp = true;
        } else if (!fexp && qsa_a10_dense_nvfp4_tree16_slut_ready()) {
            active_slut = true;
            use_fexp = false;
        }
    }
    if (!active_slut) {
        use_fexp = fexp && (has_tree ? qsa_a10_dense_nvfp4_tree16_fexp_ready()
                                     : qsa_a10_dense_nvfp4_fexp_ready());
        if (!use_fexp && !(has_tree ? qsa_a10_dense_nvfp4_tree16_ready()
                                    : qsa_a10_dense_nvfp4_ready())) {
            return false;
        }
    }

    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;

    const int eff_ring = (ring > 0) ? ring : 0;
    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b = 4ULL * ml_floats;
    const size_t pfx_b = has_cow ? size_t(pfx->pfx_len) * kv_nvfp4_bytes_per_row(n_kv, 256) : 0ULL;

    QsaA10DenseNvfp4SplitArgs sa{};
    sa.q = q;
    sa.k_nvfp4 = k_nvfp4;
    sa.v_nvfp4 = v_nvfp4;
    sa.pfx_k_nvfp4 = has_cow ? pfx->k_nvfp4 : nullptr;
    sa.pfx_v_nvfp4 = has_cow ? pfx->v_nvfp4 : nullptr;
    sa.at = at;
    sa.tree_masks = has_tree ? map_metal_dev_ptr(tree_masks) : nullptr;
    sa.part_acc = part_acc;
    sa.part_m = part_m;
    sa.part_l = part_l;
    sa.pos = pos;
    sa.rows = rows;
    sa.n_splits = n_splits;
    sa.n_head = n_head;
    sa.n_kv = n_kv;
    sa.ring = eff_ring;
    sa.pfx_len = has_cow ? pfx->pfx_len : 0;
    sa.scale = scale;

    const void* r1[10]{};
    gpu::metal::Access m1[10]{};
    size_t s1[10]{};
    size_t nr1 = 0;
    append_unique_ref(r1, m1, s1, nr1, q, gpu::metal::Access::R, q_b);
    append_unique_ref(r1, m1, s1, nr1, k_nvfp4, gpu::metal::Access::R, 0ULL);
    append_unique_ref(r1, m1, s1, nr1, v_nvfp4, gpu::metal::Access::R, 0ULL);
    if (has_cow) {
        append_unique_ref(r1, m1, s1, nr1, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
        append_unique_ref(r1, m1, s1, nr1, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
    }
    if (at != nullptr) {
        append_unique_ref(r1, m1, s1, nr1, at, gpu::metal::Access::R, 8ULL);
    }
    if (has_tree) {
        append_unique_ref(r1, m1, s1, nr1, tree_masks, gpu::metal::Access::R, 16ULL * sizeof(uint16_t));
    }
    append_unique_ref(r1, m1, s1, nr1, part_acc, gpu::metal::Access::W, acc_b);
    append_unique_ref(r1, m1, s1, nr1, part_m, gpu::metal::Access::W, ml_b);
    append_unique_ref(r1, m1, s1, nr1, part_l, gpu::metal::Access::W, ml_b);

    const char* ksplit = nullptr;
    if (has_tree) {
        if (active_slut) {
            if (has_cow) {
                ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_tree16_cow_slut_fexp"
                                  : "q4_a10_dense_nvfp4_split_tree16_cow_slut";
            } else {
                ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_tree16_slut_fexp"
                                  : "q4_a10_dense_nvfp4_split_tree16_slut";
            }
        } else if (has_cow) {
            ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_tree16_cow_fexp"
                              : "q4_a10_dense_nvfp4_split_tree16_cow";
        } else {
            ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_tree16_fexp"
                              : "q4_a10_dense_nvfp4_split_tree16";
        }
    } else if (has_cow) {
        ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_cow_fexp" : "q4_a10_dense_nvfp4_split_cow";
    } else if (eff_ring > 0) {
        ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_ring_fexp" : "q4_a10_dense_nvfp4_split_ring";
    } else {
        ksplit = use_fexp ? "q4_a10_dense_nvfp4_split_fexp" : "q4_a10_dense_nvfp4_split";
    }

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_rows = uint64_t(std::max<int64_t>(max_keys, 0));
        const uint64_t kv_b = 2ULL * kv_rows * uint64_t(n_kv) * 144ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                      uint64_t(q_b) + kv_b + uint64_t(acc_b) + 2ULL * uint64_t(ml_b),
                                      4ULL * uint64_t(rows) * uint64_t(n_head) * kv_rows * 256ULL);
    }

    const uint32_t split_threads = active_slut ? 256u : uint32_t(32 * G);
    dispatch(kLibName, qsa_a10_dense_nvfp4_source(), ksplit, sa, stream,
             {uint32_t(rows), uint32_t(n_kv), uint32_t(n_splits)}, split_threads,
             {r1, nr1, true, nullptr, m1, s1}, 0u, /*fast_math=*/false);

    const bool mgh_bounds_ok =
        (gate != nullptr && out_xh != nullptr && out_xh_ready != nullptr) &&
        (gate_col_off >= 0 && gate_col_off <= std::numeric_limits<int32_t>::max()) &&
        (gate_stride_elems >= 256 && gate_stride_elems <= std::numeric_limits<int32_t>::max()) &&
        (gate_col_off + 256LL <= gate_stride_elems) &&
        ((uintptr_t(gate) & 15u) == 0u) &&
        ((gate_col_off & 3) == 0) &&
        ((gate_stride_elems & 3) == 0) &&
        ((uintptr_t(out_xh) & 7u) == 0u);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t gate_b = mgh_bounds_ok
        ? 4ULL * (size_t(rows * n_head - 1) * size_t(gate_stride_elems) +
                  size_t(gate_col_off) + 256ULL)
        : 0ULL;
    const bool can_fuse_mgh =
        mgh_bounds_ok &&
        !ranges_overlap(out_xh, xh_b, gate, gate_b) &&
        !ranges_overlap(out_xh, xh_b, part_acc, acc_b) &&
        !ranges_overlap(out_xh, xh_b, part_m, ml_b) &&
        !ranges_overlap(out_xh, xh_b, part_l, ml_b) &&
        qsa_a10_dense_nvfp4_merge_gate_half_ready();

    if (can_fuse_mgh) {
        dense_i8_clear_prequant_for_x(out_xh);

        QsaA10DenseNvfp4MergeGateHalfArgs ma{};
        ma.part_acc = part_acc;
        ma.part_m = part_m;
        ma.part_l = part_l;
        ma.gate = gate;
        ma.out_xh = out_xh;
        ma.n_splits = n_splits;
        ma.n_head = n_head;
        ma.rows = rows;
        ma.gate_stride_elems = int32_t(gate_stride_elems);
        ma.gate_col_off = int32_t(gate_col_off);

        const void* r2[5]{};
        gpu::metal::Access m2[5]{};
        size_t s2[5]{};
        size_t nr2 = 0;
        append_unique_ref(r2, m2, s2, nr2, part_acc, gpu::metal::Access::R, acc_b);
        append_unique_ref(r2, m2, s2, nr2, part_m, gpu::metal::Access::R, ml_b);
        append_unique_ref(r2, m2, s2, nr2, part_l, gpu::metal::Access::R, ml_b);
        append_unique_ref(r2, m2, s2, nr2, gate, gpu::metal::Access::R, gate_b);
        append_unique_ref(r2, m2, s2, nr2, out_xh, gpu::metal::Access::W, xh_b);

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                          uint64_t(acc_b) + 2ULL * uint64_t(ml_b) +
                                              uint64_t(gate_b) + uint64_t(xh_b),
                                          3ULL * uint64_t(rows) * uint64_t(n_head) * 256ULL);
        }

        dispatch(kLibName, qsa_a10_dense_nvfp4_source(), kMergeGateHalfKernel, ma, stream,
                 {uint32_t(n_head), uint32_t(rows), 1u}, 32u,
                 {r2, nr2, true, nullptr, m2, s2}, 0u, /*fast_math=*/false);
        *out_xh_ready = true;
        return true;
    }

    QsaA10DenseNvfp4MergeArgs ma{};
    ma.part_acc = part_acc;
    ma.part_m = part_m;
    ma.part_l = part_l;
    ma.out = out;
    ma.n_splits = n_splits;
    ma.n_head = n_head;
    ma.rows = rows;

    const void* r2[4] = {part_acc, part_m, part_l, out};
    const gpu::metal::Access m2[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t s2[4] = {acc_b, ml_b, ml_b, q_b};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                      uint64_t(acc_b) + 2ULL * uint64_t(ml_b) + uint64_t(q_b),
                                      uint64_t(rows) * uint64_t(n_head) * 256ULL);
    }

    dispatch(kLibName, qsa_a10_dense_nvfp4_source(), kMergeKernel, ma, stream,
             {uint32_t(n_head), uint32_t(rows), 1u}, 32u,
             {r2, 4u, true, nullptr, m2, s2}, 0u, /*fast_math=*/false);
    return true;
}

}  // namespace metal_detail

void metal_qsa_a10_dense_nvfp4_set_override(int v) noexcept {
    g_override_dense_nvfp4.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_dense_nvfp4_enabled() noexcept {
    const int ov = g_override_dense_nvfp4.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return metal_detail::qsa_a10_dense_nvfp4_ready();
    if (!gpu::metal::optimize()) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (!metal_detail::metal_tier_defaults_now().qsa_a10_dense_nvfp4) return false;
    if (!metal_qsa_a10_fast_enabled()) return false;
    return metal_detail::qsa_a10_dense_nvfp4_ready();
}

void metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(int v) noexcept {
    g_override_dense_nvfp4_mgh.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled() noexcept {
    const int ov = g_override_dense_nvfp4_mgh.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return metal_detail::qsa_a10_dense_nvfp4_merge_gate_half_ready();
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) return false;
    if (!metal_detail::metal_autotune_enabled()) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (!metal_detail::metal_qsa_decode_v4_enabled()) return false;
    if (!metal_qsa_a10_dense_nvfp4_enabled()) return false;
    return metal_detail::qsa_a10_dense_nvfp4_merge_gate_half_ready();
}

void q4_qsa_a10_dense_nvfp4_warm_pipelines() {
    if (!metal_qsa_a10_dense_nvfp4_enabled()) return;
    (void) metal_detail::qsa_a10_dense_nvfp4_ready();
    (void) metal_detail::qsa_a10_dense_nvfp4_tree16_ready();
    const bool fexp = metal_qsa_a10_fexp_enabled();
    if (fexp) {
        (void) metal_detail::qsa_a10_dense_nvfp4_fexp_ready();
        (void) metal_detail::qsa_a10_dense_nvfp4_tree16_fexp_ready();
    }
    if (metal_detail::metal_qsa_decode_v4_enabled()) {
        (void) metal_detail::qsa_a10_dense_nvfp4_tree16_slut_ready();
        if (fexp) {
            (void) metal_detail::qsa_a10_dense_nvfp4_tree16_slut_fexp_ready();
        }
    }
    if (metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled()) {
        (void) metal_detail::qsa_a10_dense_nvfp4_merge_gate_half_ready();
    }
}

bool q4_qsa_a10_dense_nvfp4_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                                int dim, int n_head, int n_kv, float scale, void* stream,
                                bool whole, const long long* at, int room, int ring, float* ml_out,
                                const QsaKv2Seg* pfx,
                                const float* gate, int64_t gate_col_off,
                                int64_t gate_stride_elems, void* out_xh,
                                bool* out_xh_ready) {
    if (out_xh_ready) *out_xh_ready = false;
    if (!metal_qsa_a10_dense_nvfp4_enabled()) return false;
    const bool want_mgh = (gate != nullptr && out_xh != nullptr && out_xh_ready != nullptr &&
                           metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled());
    return metal_detail::qsa_a10_dense_nvfp4_raw(
        q, k_nvfp4, v_nvfp4, pos, rows, out, part_buf, part_floats,
        dim, n_head, n_kv, scale, stream, whole, at, room, ring, ml_out, pfx,
        metal_qsa_a10_fexp_enabled(), /*force_splits=*/0, /*tree_masks=*/nullptr, /*use_slut=*/false,
        want_mgh ? gate : nullptr, want_mgh ? gate_col_off : 0,
        want_mgh ? gate_stride_elems : 0, want_mgh ? out_xh : nullptr,
        want_mgh ? out_xh_ready : nullptr);
}

bool q4_qsa_a10_dense_nvfp4_tree16_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                       int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                                       int dim, int n_head, int n_kv, float scale, void* stream,
                                       const long long* at, int room, int ring,
                                       const QsaKv2Seg* pfx, const uint16_t* tree_masks,
                                       const float* gate, int64_t gate_col_off,
                                       int64_t gate_stride_elems, void* out_xh,
                                       bool* out_xh_ready) {
    if (out_xh_ready) *out_xh_ready = false;
    if (!metal_qsa_a10_dense_nvfp4_enabled()) return false;
    if (!tree_masks || (uintptr_t(tree_masks) & 1u) != 0u || ring != 0 || rows < 1 || rows > 16) {
        return false;
    }
    const bool want_slut = metal_detail::metal_qsa_decode_v4_enabled();
    const bool want_mgh = (gate != nullptr && out_xh != nullptr && out_xh_ready != nullptr &&
                           metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled());
    return metal_detail::qsa_a10_dense_nvfp4_raw(
        q, k_nvfp4, v_nvfp4, pos, rows, out, part_buf, part_floats,
        dim, n_head, n_kv, scale, stream, /*whole=*/false, at, room, ring, /*ml_out=*/nullptr,
        pfx, metal_qsa_a10_fexp_enabled(), /*force_splits=*/0, tree_masks, want_slut,
        want_mgh ? gate : nullptr, want_mgh ? gate_col_off : 0,
        want_mgh ? gate_stride_elems : 0, want_mgh ? out_xh : nullptr,
        want_mgh ? out_xh_ready : nullptr);
}

}  // namespace strata::poly
