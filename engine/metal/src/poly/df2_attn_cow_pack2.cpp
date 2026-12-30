// metal/src/poly/df2_attn_cow_pack2.cpp - Opt-in Metal causal block trim
// (STRATA_METAL_DF2_CAUSAL_TRIM_BLK, default OFF on all tiers) and Apple10 Metal 4 in-TGSM P=2
// shared-prefix packed CoW batched DFlash2 MPP attention (0 B extra GPU memory, fast_math = false).
#include "df2_attn_cow_pack2.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kDf2CowPack2LibName = "poly_dflash2_attn_cow_pack2";
constexpr uint32_t kMaxAttnChunks = 33u;
constexpr const char* kDf2CowPack2Pipelines[] = {
    "df2_attn_cow_pack2_direct",
    "df2_attn_cow_pack2_chunk",
    "df2_attn_cow_pack2_merge_f16",
};

struct Df2AttnCowPack2Args {
    Df2BatchAttnAdaptArgs base;
    uint8_t pair_r0[64];
    uint8_t pair_r1[64];  // 0xFF (255) = singleton group (no second member)
    int32_t n_groups;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};
static_assert(sizeof(Df2AttnCowPack2Args) == 3872, "Df2AttnCowPack2Args size mismatch");
static_assert(sizeof(Df2AttnCowPack2Args) <= 4096, "Df2AttnCowPack2Args must fit 4 KiB setBytes limit");

struct Df2AttnCowPack2MergeArgs {
    const void* part = nullptr;
    void* ao_out = nullptr;
    void* xq_out = nullptr;
    void* xd_out = nullptr;
    void* xh_out = nullptr;
    int32_t n_heads = 0;
    int32_t n_kv = 0;
    int32_t q_tiles = 0;
    int32_t n_blk = 0;
    int32_t n_reqs = 0;
    int32_t n_chunks = 0;
    int32_t pad0 = 0;
    int32_t pad1 = 0;
};
static_assert(sizeof(Df2AttnCowPack2MergeArgs) == 72, "Df2AttnCowPack2MergeArgs size mismatch");
static_assert(sizeof(Df2AttnCowPack2MergeArgs) <= 4096, "Df2AttnCowPack2MergeArgs must fit 4 KiB setBytes limit");

std::atomic<int> g_override_df2_causal_trim_blk{-1};
std::atomic<int> g_override_df2_cow_pack2_chunks{0};

bool cow_pack2_hw_capable() noexcept {
    const auto& topo = metal_detail::hw_topo();
    return gpu::metal::optimize() &&
           topo.is_apple10 &&
           (topo.gpu_gen == 0 || topo.gpu_gen >= 17) &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
}

const std::string& df2_attn_cow_pack2_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_DF2_ATTN_COW_PACK2_SOURCE);
    return src;
}

}  // namespace

void metal_df2_causal_trim_blk_set_override(int mode) noexcept {
    g_override_df2_causal_trim_blk.store(mode, std::memory_order_relaxed);
}

bool metal_df2_causal_trim_blk_enabled() noexcept {
    const int ov = g_override_df2_causal_trim_blk.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_CAUSAL_TRIM_BLK");
    if (env >= 0) return env != 0;
    return !metal_detail::metal_force_m3_enabled() && metal_detail::metal_tier_defaults_now().df2_causal_trim_blk;
}

void metal_df2_attn_cow_pack2_chunks_override(int chunks) noexcept {
    g_override_df2_cow_pack2_chunks.store(chunks, std::memory_order_relaxed);
}

int metal_df2_attn_cow_pack2_chunks_override_value() noexcept {
    return g_override_df2_cow_pack2_chunks.load(std::memory_order_relaxed);
}

int metal_df2_attn_cow_pack2_select_chunks_groups(int n_groups, int n_tiles, int max_chunks) noexcept {
    if (n_groups < 1 || n_tiles < 1) return 0;
    if (max_chunks < 0 || max_chunks > int(kMaxAttnChunks)) return 0;
    const int ov = g_override_df2_cow_pack2_chunks.load(std::memory_order_relaxed);
    if (ov > 0) {
        if (ov > int(kMaxAttnChunks)) return 0;
        if (max_chunks > 0 && ov > max_chunks) return 0;
        return ov;
    }
    const int base_tgs = n_groups * n_tiles;
    int c = 1;
    if (base_tgs < 128) {
        c = 32;
        for (int cand : {2, 4, 8, 16, 32}) {
            if (base_tgs * cand >= 128) {
                c = cand;
                break;
            }
        }
    }
    if (max_chunks > 0) {
        c = std::min(c, max_chunks);
    }
    return std::clamp(c, 1, int(kMaxAttnChunks));
}

int metal_df2_attn_cow_pack2_select_chunks(int n_reqs, int n_tiles, int max_chunks) noexcept {
    if (n_reqs < 2 || (n_reqs & 1) != 0) return 0;
    return metal_df2_attn_cow_pack2_select_chunks_groups(n_reqs / 2, n_tiles, max_chunks);
}

bool metal_df2_attn_cow_pack2_ready() noexcept {
    const auto& topo = metal_detail::hw_topo();
    if (!topo.is_apple10 ||
        (topo.gpu_gen != 0 && topo.gpu_gen < 17) ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    static const bool ok = []() noexcept {
        try {
            std::string err;
            const auto& src = df2_attn_cow_pack2_source();
            for (const char* k : kDf2CowPack2Pipelines) {
                auto* p = metal_detail::pipeline(kDf2CowPack2LibName, src.c_str(), k, err,
                                                 /*fast_math=*/false);
                if (!p || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_df2_attn_cow_pack2_try(const Df2BatchAttnAdaptArgs& args, size_t meta_bytes, void* stream) {
    if (!metal_df2_causal_trim_blk_enabled()) return false;
    if (!metal_df2_ring_cow_enabled()) return false;
    if (!cow_pack2_hw_capable() || !metal_df2_attn_cow_pack2_ready()) return false;

    if (args.n_blk < 2 || args.n_blk > 4) return false;
    if (args.n_spec != 0) return false;
    if (args.n_chunks < 0 || args.n_chunks > int(kMaxAttnChunks)) return false;
    if (args.n_reqs < 2 || args.n_reqs > 64) return false;
    if (args.n_kv < 1 || args.n_heads < args.n_kv || (args.n_heads % args.n_kv) != 0) return false;
    const int gqa = args.n_heads / args.n_kv;
    if (gqa < 4 || (gqa % 4) != 0) return false;
    if (args.q_tiles != gqa / 4) return false;
    if (args.ring_slots <= 0) return false;
    if (args.meta_stride < 0 || args.s_off < 0 || args.ep_off < 0) return false;
    if (!args.q || !args.kblk || !args.vblk || !args.meta) return false;
    if (args.xq_out != nullptr && args.xd_out == nullptr) return false;
    if (!args.ao_out && !args.xh_out && !args.xq_out) return false;

    for (int r = 0; r < args.n_reqs; ++r) {
        const bool has_priv_k = (args.kring[r] != nullptr);
        const bool has_priv_v = (args.vring[r] != nullptr);
        const bool has_pfx_k = (args.pfx_kring[r] != nullptr);
        const bool has_pfx_v = (args.pfx_vring[r] != nullptr);
        if (has_priv_k != has_priv_v) return false;
        if (has_pfx_k != has_pfx_v) return false;
        if (!has_priv_k && !has_pfx_k) return false;
    }

    Df2AttnCowPack2Args pa{};
    pa.base = args;
    for (int i = 0; i < 64; ++i) {
        pa.pair_r0[i] = 0u;
        pa.pair_r1[i] = 0xFFu;
    }

    bool used[64]{};
    int n_paired = 0;
    int n_groups = 0;
    // Pass 1: Deterministic greedy homogeneous CoW pairs.
    for (int i = 0; i < args.n_reqs; ++i) {
        if (used[i] || args.pfx_kring[i] == nullptr) continue;
        for (int j = i + 1; j < args.n_reqs; ++j) {
            if (used[j]) continue;
            if (args.pfx_kring[j] == args.pfx_kring[i] &&
                args.pfx_vring[j] == args.pfx_vring[i] &&
                args.pfx_tag[j] == args.pfx_tag[i] &&
                args.pfx_epoch[j] == args.pfx_epoch[i]) {
                pa.pair_r0[n_groups] = uint8_t(i);
                pa.pair_r1[n_groups] = uint8_t(j);
                used[i] = true;
                used[j] = true;
                ++n_paired;
                ++n_groups;
                break;
            }
        }
    }
    if (n_paired == 0) return false;

    // Pass 2: Singletons (odd CoW leftovers + unshared pfx_kring == nullptr requests).
    for (int i = 0; i < args.n_reqs; ++i) {
        if (!used[i]) {
            pa.pair_r0[n_groups] = uint8_t(i);
            pa.pair_r1[n_groups] = 0xFFu;
            used[i] = true;
            ++n_groups;
        }
    }
    pa.n_groups = n_groups;

    const int n_tiles = args.n_kv * args.q_tiles;
    const int eff_chunks = metal_df2_attn_cow_pack2_select_chunks_groups(n_groups, n_tiles, args.n_chunks);
    if (eff_chunks < 1 || eff_chunks > int(kMaxAttnChunks)) return false;
    if (eff_chunks > 1 && !args.part) return false;

    const int hq = args.n_heads * 128;
    const size_t q_bytes = size_t(args.n_reqs) * size_t(args.n_blk) * size_t(hq) * 4u;
    const size_t kvblk_bytes = size_t(args.n_reqs) * size_t(args.n_blk) * size_t(args.n_kv) * 128u * 4u;
    const size_t kv_ring_bytes = size_t(args.ring_slots) * size_t(args.n_kv) * 128u * 2u;
    const size_t tag_bytes = size_t(args.ring_slots) * 8u;
    const int max_meta_off = std::max(std::max(args.s_off, args.ep_off), args.pfx_s_off);
    const size_t min_meta_elems = size_t(std::max(
        args.n_reqs * std::max(args.meta_stride, 1),
        (args.n_reqs - 1) * std::max(args.meta_stride, 0) + max_meta_off + 1));
    const size_t eff_meta_bytes = (meta_bytes > 0u) ? meta_bytes : (std::max<size_t>(1u, min_meta_elems) * 4u);
    const size_t part_bytes =
        (eff_chunks > 1)
            ? (size_t(args.n_reqs) * size_t(eff_chunks) * size_t(n_tiles) * 32u * 130u * 4u)
            : 0u;
    const size_t ao_bytes = args.ao_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq) * 4u) : 0u;
    const size_t xh_bytes = args.xh_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq) * 2u) : 0u;
    const size_t xq_bytes = args.xq_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq)) : 0u;
    const size_t xd_bytes = args.xq_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq >> 5) * 4u) : 0u;

    pa.base.n_chunks = eff_chunks;
    if (eff_chunks == 1) pa.base.part = nullptr;

    const void* ptrs[416]{};
    gpu::metal::Access modes[416]{};
    size_t sizes[416]{};
    size_t nres = 0;
    auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
        if (!p || sz == 0u) return;
        ptrs[nres] = p;
        modes[nres] = m;
        sizes[nres] = sz;
        ++nres;
    };
    add_res(pa.base.q, gpu::metal::Access::R, q_bytes);
    add_res(pa.base.kblk, gpu::metal::Access::R, kvblk_bytes);
    add_res(pa.base.vblk, gpu::metal::Access::R, kvblk_bytes);
    add_res(pa.base.meta, gpu::metal::Access::R, eff_meta_bytes);
    if (eff_chunks > 1) {
        add_res(pa.base.part, gpu::metal::Access::W, part_bytes);
    } else {
        add_res(pa.base.ao_out, gpu::metal::Access::W, ao_bytes);
        add_res(pa.base.xh_out, gpu::metal::Access::W, xh_bytes);
        add_res(pa.base.xq_out, gpu::metal::Access::W, xq_bytes);
        add_res(pa.base.xd_out, gpu::metal::Access::W, xd_bytes);
    }
    for (int r = 0; r < pa.base.n_reqs; ++r) {
        add_res(pa.base.kring[r], gpu::metal::Access::R, kv_ring_bytes);
        add_res(pa.base.vring[r], gpu::metal::Access::R, kv_ring_bytes);
        add_res(pa.base.tag[r], gpu::metal::Access::R, tag_bytes);
    }
    const size_t pfx_start = nres;
    auto add_pfx_dedup = [&](const void* p, size_t sz) {
        if (!p || sz == 0u) return;
        for (size_t i = pfx_start; i < nres; ++i) {
            if (ptrs[i] == p) return;
        }
        add_res(p, gpu::metal::Access::R, sz);
    };
    for (int g = 0; g < n_groups; ++g) {
        const int r0 = int(pa.pair_r0[g]);
        if (pa.base.pfx_kring[r0] != nullptr) {
            add_pfx_dedup(pa.base.pfx_kring[r0], kv_ring_bytes);
            add_pfx_dedup(pa.base.pfx_vring[r0], kv_ring_bytes);
            add_pfx_dedup(pa.base.pfx_tag[r0], tag_bytes);
        }
    }

    const uint64_t kv_keys =
        uint64_t(pa.base.window > 0 ? std::min(pa.base.ring_slots, pa.base.window) : pa.base.ring_slots) +
        uint64_t(pa.base.n_blk);
    const uint64_t out_bytes_tot = uint64_t(ao_bytes) + uint64_t(xh_bytes) + uint64_t(xq_bytes) + uint64_t(xd_bytes);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = uint64_t(n_groups) * 2ULL * kv_keys * uint64_t(pa.base.n_kv) * 128ULL * 2ULL;
        const uint64_t flops =
            4ULL * uint64_t(pa.base.n_reqs) * uint64_t(pa.base.n_blk) * uint64_t(pa.base.n_heads) * kv_keys * 128ULL;
        const uint64_t w_b = (eff_chunks == 1) ? out_bytes_tot : uint64_t(part_bytes);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(q_bytes) + kv_b + w_b, flops});
    }

    if (eff_chunks == 1) {
        metal_detail::dispatch(kDf2CowPack2LibName, df2_attn_cow_pack2_source(), "df2_attn_cow_pack2_direct",
                               pa, stream, {uint32_t(n_groups * n_tiles), 1u, 1u}, 128u,
                               {ptrs, nres, true, nullptr, modes, sizes},
                               /*threadgroup_bytes=*/0, /*fast_math=*/false);
        return true;
    }

    metal_detail::dispatch(kDf2CowPack2LibName, df2_attn_cow_pack2_source(), "df2_attn_cow_pack2_chunk",
                           pa, stream, {uint32_t(n_groups * n_tiles), uint32_t(eff_chunks), 1u}, 128u,
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);

    Df2AttnCowPack2MergeArgs ma{};
    ma.part = pa.base.part;
    ma.ao_out = pa.base.ao_out;
    ma.xq_out = pa.base.xq_out;
    ma.xd_out = pa.base.xd_out;
    ma.xh_out = pa.base.xh_out;
    ma.n_heads = pa.base.n_heads;
    ma.n_kv = pa.base.n_kv;
    ma.q_tiles = pa.base.q_tiles;
    ma.n_blk = pa.base.n_blk;
    ma.n_reqs = pa.base.n_reqs;
    ma.n_chunks = eff_chunks;

    const void* mptrs[5]{};
    gpu::metal::Access mmodes[5]{};
    size_t msizes[5]{};
    size_t mnres = 0;
    auto add_mres = [&](const void* p, gpu::metal::Access m, size_t sz) {
        if (!p || sz == 0u) return;
        mptrs[mnres] = p;
        mmodes[mnres] = m;
        msizes[mnres] = sz;
        ++mnres;
    };
    add_mres(ma.part, gpu::metal::Access::R, part_bytes);
    add_mres(ma.ao_out, gpu::metal::Access::W, ao_bytes);
    add_mres(ma.xh_out, gpu::metal::Access::W, xh_bytes);
    add_mres(ma.xq_out, gpu::metal::Access::W, xq_bytes);
    add_mres(ma.xd_out, gpu::metal::Access::W, xd_bytes);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(part_bytes) + out_bytes_tot, 0ULL});
    }
    metal_detail::dispatch(kDf2CowPack2LibName, df2_attn_cow_pack2_source(), "df2_attn_cow_pack2_merge_f16",
                           ma, stream, {uint32_t(n_tiles * pa.base.n_blk * 4), uint32_t(pa.base.n_reqs), 1u}, 128u,
                           {mptrs, mnres, true, nullptr, mmodes, msizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

}  // namespace strata::poly
