// metal/src/poly/moe_a10_b64.cpp - Opt-in Apple10 Metal 4 Unified Single-PSO Batched-64 Routed MoE
// (n in [32, 64], Q4_K / Q5_K / Q6_K / TileQ6K_N8): GPU group512 + f32_to_f16 (ParallelScope) ->
// unified single-PSO GU (inline m==1 native half4 dot + m>=2 dual-acc TM=32 COOP_K4 matmul2d) ->
// unified single-PSO NW=1 DN (16 cols/TG, 64 th/TG, 2 KiB TGSM) -> deterministic combine_f32.
#include "moe_a10_b64.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_a10.hpp"
#include "moe_prof_bytes.hpp"
#include "poly_prof.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_moe_a10_b64";

constexpr size_t kMidBytes = 512ULL * 512ULL * 2ULL;   // 512 KiB (rr<=512, n_ff<=512)
constexpr size_t kGrpBytes = 6400ULL;                  // 256B-aligned >= 6152 B Group512
constexpr size_t kXHBytes  = 64ULL * 4096ULL * 2ULL;   // 512 KiB (n<=64, n_embd<=4096)
constexpr size_t kOutBytes = 512ULL * 2048ULL * 4ULL;  // 4 MiB (rr<=512, n_embd<=2048)

std::atomic<int> g_override_b64{-1};
std::atomic<int> g_override_b64_ind{-1};

const char* b64_type_tag(int type) noexcept {
    switch (type) {
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    default: return nullptr;
    }
}

bool b64_offset_aligned(int type, uint64_t off) noexcept {
    return (type == 14) ? ((off & 1ULL) == 0ULL) : ((off & 7ULL) == 0ULL);
}

struct MoeA10B64Args {
    const void* p[4]{};
    uint64_t row_bytes = 0;
    uint64_t w_off = 0;
    uint64_t up_off = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t n_used = 8;
    float clamp_limit = 0.0f;
};
static_assert(sizeof(MoeA10B64Args) == 72);

struct MoeA10B64Group512Args {
    const void* p[2]{};
    int32_t count = 0;
    int32_t n_expert = 0;
};
static_assert(sizeof(MoeA10B64Group512Args) == 24);

struct MoeA10B64Group512IndArgs {
    const void* p[2]{};
    int32_t count = 0;
    int32_t n_expert = 0;
    uint32_t gu_gx = 0;
    uint32_t dn_gx = 0;
};
static_assert(sizeof(MoeA10B64Group512IndArgs) == 32);
static_assert(metal_detail::kMoeA10B64Group512IndBytes <= kGrpBytes);

struct MoeA10B64CvtArgs {
    const void* p[2]{};
    uint32_t total4 = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10B64CvtArgs) == 24);

struct MoeA10B64CombineArgs {
    const void* p[4]{};
    int32_t n_tok = 0;
    int32_t no = 0;
    int32_t n_used = 8;
    int32_t n_expert = 0;
    int32_t add_to_out = 1;
    int32_t pad = 0;
};
static_assert(sizeof(MoeA10B64CombineArgs) == 56);

// Fixed, non-aliasing, process-lifetime device scratch.
// Strictly 0 bytes allocated when STRATA_METAL_MOE_A10_B64=0 or on non-Apple10.
// Never allocates while a Metal ICB graph stream is capturing; never frees mid-execution.
struct MoeA10B64Scratch {
    std::mutex mu;
    void* mid_h = nullptr;
    void* grp512 = nullptr;
    void* x_h = nullptr;
    void* d_out = nullptr;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~MoeA10B64Scratch() {
        if (mid_h || grp512 || x_h || d_out) {
            gpu::device_synchronize();
            if (mid_h)  gpu::free_device(mid_h);
            if (grp512) gpu::free_device(grp512);
            if (x_h)    gpu::free_device(x_h);
            if (d_out)  gpu::free_device(d_out);
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_mid = nullptr;
        void* p_grp = nullptr;
        void* p_xh  = nullptr;
        void* p_out = nullptr;
        if (gpu::malloc_device_raw(&p_mid, kMidBytes) != gpu::kSuccess ||
            gpu::malloc_device_raw(&p_grp, kGrpBytes) != gpu::kSuccess ||
            gpu::malloc_device_raw(&p_xh,  kXHBytes)  != gpu::kSuccess ||
            gpu::malloc_device_raw(&p_out, kOutBytes) != gpu::kSuccess) {
            if (p_mid) gpu::free_device(p_mid);
            if (p_grp) gpu::free_device(p_grp);
            if (p_xh)  gpu::free_device(p_xh);
            if (p_out) gpu::free_device(p_out);
            failed = true;
            return false;
        }
        mid_h  = p_mid;
        grp512 = p_grp;
        x_h    = p_xh;
        d_out  = p_out;
        alloc_bytes.store(kMidBytes + kGrpBytes + kXHBytes + kOutBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

MoeA10B64Scratch& b64_scratch() {
    static MoeA10B64Scratch s;
    return s;
}

bool moe_a10_b64_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_a10_b64_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_b64_gu_q4_K", 256u) &&
                   ok_p("poly_a10_moe_b64_gu_q5_K", 256u) &&
                   ok_p("poly_a10_moe_b64_gu_q6_K", 256u) &&
                   ok_p("poly_a10_moe_b64_dn_q4_K", 64u) &&
                   ok_p("poly_a10_moe_b64_dn_q5_K", 64u) &&
                   ok_p("poly_a10_moe_b64_dn_q6_K", 64u) &&
                   ok_p("poly_a10_moe_b64_group512", 512u) &&
                   ok_p("poly_a10_moe_b64_f32_to_f16", 256u) &&
                   ok_p("poly_a10_moe_b64_combine_f32", 256u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_b64_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_a10_b64_source();
            auto* p = strata::poly::metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_moe_b64_dn_n8_q6_K", err);
            return p != nullptr && gpu::metal::max_threads(p) >= 64u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_b64_ind_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_a10_b64_source();
            auto* p = strata::poly::metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_moe_b64_group512_ind", err);
            return p != nullptr && gpu::metal::max_threads(p) >= 512u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& moe_a10_b64_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_B64_SOURCE);
    return src;
}

bool moe_a10_b64_flag_enabled() noexcept {
    const int ov = g_override_b64.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_MOE_A10_B64");
    if (env >= 0) return env != 0;
    return metal_tier_defaults_now().moe_a10_b64;
}

bool moe_a10_b64_indirect_flag_enabled() noexcept {
    const int ov = g_override_b64_ind.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_MOE_A10_B64_INDIRECT");
    if (env >= 0) return env != 0;
    return metal_tier_defaults_now().moe_a10_b64_indirect;
}

bool moe_a10_b64_indirect_enabled() noexcept {
    if (!moe_a10_b64_indirect_flag_enabled()) return false;
    if (!metal_moe_a10_b64_enabled()) return false;
    return moe_a10_b64_ind_ready();
}

size_t moe_a10_b64_scratch_allocated_bytes() noexcept {
    return b64_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

void moe_a10_b64_group512_raw(const int32_t* ids, int count, int n_expert, void* grp512_buf, void* stream) {
    if (!ids || !grp512_buf || count < 0 || count > 512 || n_expert < 1 || n_expert > 512) return;
    MoeA10B64Group512Args a{};
    a.p[0] = ids;
    a.p[1] = grp512_buf;
    a.count = count;
    a.n_expert = n_expert;

    const size_t ids_b = 4ULL * size_t(std::max(count, 1));
    const size_t grp_b = kMoeA10B64Group512Bytes;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem, uint64_t(ids_b + grp_b), 0ULL);
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {ids_b, grp_b};
    dispatch(kLibName, moe_a10_b64_source(), "poly_a10_moe_b64_group512", a, stream,
             {1u, 1u, 1u}, 512u, {a.p, 2u, true, nullptr, modes, sizes});
}

void moe_a10_b64_group512_ind_raw(const int32_t* ids, int count, int n_expert,
                                  uint32_t gu_gx, uint32_t dn_gx, void* grp512_buf, void* stream) {
    if (!ids || !grp512_buf || count < 0 || count > 512 || n_expert < 1 || n_expert > 512 ||
        gu_gx == 0u || dn_gx == 0u) {
        return;
    }
    MoeA10B64Group512IndArgs a{};
    a.p[0] = ids;
    a.p[1] = grp512_buf;
    a.count = count;
    a.n_expert = n_expert;
    a.gu_gx = gu_gx;
    a.dn_gx = dn_gx;

    const size_t ids_b = 4ULL * size_t(std::max(count, 1));
    const size_t grp_b = kMoeA10B64Group512IndBytes;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem, uint64_t(ids_b + grp_b), 0ULL);
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {ids_b, grp_b};
    dispatch(kLibName, moe_a10_b64_source(), "poly_a10_moe_b64_group512_ind", a, stream,
             {1u, 1u, 1u}, 512u, {a.p, 2u, true, nullptr, modes, sizes});
}

void moe_a10_b64_f32_to_f16_raw(const float* src, void* dst_h, int total, void* stream) {
    if (!src || !dst_h || total <= 0 || (total & 3) != 0) return;
    const uint32_t total4 = uint32_t(total >> 2);
    MoeA10B64CvtArgs a{};
    a.p[0] = src;
    a.p[1] = dst_h;
    a.total4 = total4;

    const size_t src_b = size_t(total) * 4ULL;
    const size_t dst_b = size_t(total) * 2ULL;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::Quantize, uint64_t(src_b + dst_b), 0ULL);
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_b, dst_b};
    dispatch(kLibName, moe_a10_b64_source(), "poly_a10_moe_b64_f32_to_f16", a, stream,
             {(total4 + 255u) / 256u, 1u, 1u}, 256u, {a.p, 2u, true, nullptr, modes, sizes});
}

void moe_a10_b64_combine_f32_raw(const float* d_out, const int32_t* ids, const float* d_wts,
                                 float* fo, int n_tok, int no, int n_used, int n_expert,
                                 bool add_to_out, void* stream) {
    if (!d_out || !ids || !d_wts || !fo || n_tok <= 0 || no <= 0 || n_used <= 0 || n_expert <= 0) return;
    MoeA10B64CombineArgs a{};
    a.p[0] = d_out;
    a.p[1] = ids;
    a.p[2] = d_wts;
    a.p[3] = fo;
    a.n_tok = n_tok;
    a.no = no;
    a.n_used = n_used;
    a.n_expert = n_expert;
    a.add_to_out = add_to_out ? 1 : 0;

    const size_t count  = size_t(n_tok) * size_t(n_used);
    const size_t dout_b = count * size_t(no) * 4ULL;
    const size_t ids_b  = count * 4ULL;
    const size_t wts_b  = count * 4ULL;
    const size_t fo_b   = size_t(n_tok) * size_t(no) * 4ULL;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem,
                        uint64_t(dout_b + ids_b + wts_b + (add_to_out ? 2ULL * fo_b : fo_b)),
                        uint64_t(2ULL * count * size_t(no)));
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        add_to_out ? gpu::metal::Access::RW : gpu::metal::Access::W};
    const size_t sizes[4] = {dout_b, ids_b, wts_b, fo_b};
    dispatch(kLibName, moe_a10_b64_source(), "poly_a10_moe_b64_combine_f32", a, stream,
             {uint32_t((no + 255) / 256), uint32_t(n_tok), 1u}, 256u,
             {a.p, 4u, true, nullptr, modes, sizes});
}

namespace {
template <class Args>
void b64_dispatch_maybe_indirect(const char* kname, const Args& a, void* stream,
                                 uint32_t gx, uint32_t gy, uint32_t threads,
                                 const gpu::metal::Resources& res,
                                 bool prof_on, const gpu::metal::ProfHint& ph,
                                 const void* ind_buf, size_t ind_off, uint32_t ind_expected_gx) {
    if (ind_buf != nullptr && ind_expected_gx == gx && (ind_off & 3ULL) == 0ULL &&
        !gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        if (prof_on) metal_prof_hint(ph.cat, ph.bytes, ph.flops);
        const gpu::Error ind_rc = try_dispatch_indirect(
            kLibName, moe_a10_b64_source(), kname, a, stream, ind_buf, ind_off, threads, res);
        if (ind_rc == gpu::kSuccess) return;
        if (ind_rc != gpu::kErrorUnsupported && gpu::peek_last_error() == ind_rc) {
            (void) gpu::get_last_error();
        }
    }
    if (prof_on) metal_prof_hint(ph.cat, ph.bytes, ph.flops);
    dispatch(kLibName, moe_a10_b64_source(), kname, a, stream, {gx, gy, 1u}, threads, res);
}
}  // namespace

bool moe_a10_b64_gu_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                        const void* grp512_buf, const void* x_h, void* mid_h,
                        int n_embd, int n_ff_exp, int n_tok, int count, int n_used,
                        float clamp_limit, int n_expert_cap, void* stream,
                        const void* ind_buf, size_t ind_off, uint32_t ind_expected_gx) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = b64_type_tag(gu_type);
    if (!tag || !table || !grp512_buf || !x_h || !mid_h) return false;
    if (n_tok <= 0 || count <= 0 || count > 512 || n_used < 1 ||
        int64_t(count) > int64_t(n_tok) * int64_t(n_used)) {
        return false;
    }
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 1) return false;
    if (!b64_offset_aligned(gu_type, gate_off) || !b64_offset_aligned(gu_type, up_off)) return false;

    const float clean_clamp = (std::isfinite(clamp_limit) && clamp_limit > 0.0f) ? clamp_limit : 0.0f;
    const uint64_t row_bytes = quant::row_bytes(gu_type, n_embd);

    MoeA10B64Args a{};
    a.p[0] = table;
    a.p[1] = grp512_buf;
    a.p[2] = x_h;
    a.p[3] = mid_h;
    a.row_bytes = row_bytes;
    a.w_off = gate_off;
    a.up_off = up_off;
    a.ni = n_embd;
    a.no = n_ff_exp;
    a.n_used = n_used;
    a.clamp_limit = clean_clamp;

    const size_t x_b   = size_t(n_tok) * size_t(n_embd) * 2ULL;
    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kMoeA10B64Group512Bytes, x_b, mid_b};
    const gpu::metal::Resources res{a.p, 4u, true, table, modes, sizes, true};

    int gy_i = count;
    if (n_expert_cap > 0 && gy_i > n_expert_cap) gy_i = n_expert_cap;
    const uint32_t gx = uint32_t((n_ff_exp + 15) / 16);
    const uint32_t gy = uint32_t(gy_i);

    const bool prof_on = __builtin_expect(metal_prof_any_active(), 0);
    gpu::metal::ProfHint ph{};
    if (prof_on) {
        const int n_exp = (n_expert_cap > 0) ? n_expert_cap : prof_n_expert_hint();
        const uint64_t est_w_b = moe_weight_bytes_euniq(
            2ULL * row_bytes * uint64_t(n_ff_exp), n_exp, n_used, n_tok, count);
        const uint64_t est_flops = 4ULL * uint64_t(count) * uint64_t(n_embd) * uint64_t(n_ff_exp);
        ph = {gpu::metal::ProfCat::GemvDecode,
              est_w_b + uint64_t(x_b) + uint64_t(mid_b), est_flops};
    }
    char kname[64];
    std::snprintf(kname, sizeof kname, "poly_a10_moe_b64_gu_%s", tag);
    b64_dispatch_maybe_indirect(kname, a, stream, gx, gy, 256u, res, prof_on, ph,
                                ind_buf, ind_off, ind_expected_gx);
    return true;
}

bool moe_a10_b64_down_raw(int d_type, const void* const* table, uint64_t down_off,
                          const void* grp512_buf, const void* mid_h, float* d_out,
                          int n_ff_exp, int n_embd, int count, int n_used,
                          int n_expert_cap, void* stream, bool planar_q6_n8,
                          const void* ind_buf, size_t ind_off, uint32_t ind_expected_gx) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = b64_type_tag(d_type);
    if (!tag || !table || !grp512_buf || !mid_h || !d_out) return false;
    if (count <= 0 || count > 512 || n_used < 1) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 1) return false;
    if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL || !moe_a10_b64_n8_ready()) return false;
    } else if (!b64_offset_aligned(d_type, down_off)) {
        return false;
    }

    const uint64_t row_bytes = quant::row_bytes(d_type, n_ff_exp);

    MoeA10B64Args a{};
    a.p[0] = table;
    a.p[1] = grp512_buf;
    a.p[2] = mid_h;
    a.p[3] = d_out;
    a.row_bytes = row_bytes;
    a.w_off = down_off;
    a.up_off = 0ULL;
    a.ni = n_ff_exp;
    a.no = n_embd;
    a.n_used = n_used;
    a.clamp_limit = 0.0f;

    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const size_t out_b = size_t(count) * size_t(n_embd) * 4ULL;
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kMoeA10B64Group512Bytes, mid_b, out_b};
    const gpu::metal::Resources res{a.p, 4u, true, table, modes, sizes, true};

    int gy_i = count;
    if (n_expert_cap > 0 && gy_i > n_expert_cap) gy_i = n_expert_cap;
    const uint32_t gx = uint32_t((n_embd + 15) / 16);
    const uint32_t gy = uint32_t(gy_i);

    const bool prof_on = __builtin_expect(metal_prof_any_active(), 0);
    gpu::metal::ProfHint ph{};
    if (prof_on) {
        const int n_exp = (n_expert_cap > 0) ? n_expert_cap : prof_n_expert_hint();
        const int n_tok = std::max(1, (count + n_used - 1) / n_used);
        const uint64_t est_w_b = moe_weight_bytes_euniq(
            row_bytes * uint64_t(n_embd), n_exp, n_used, n_tok, count);
        const uint64_t est_flops = 2ULL * uint64_t(count) * uint64_t(n_ff_exp) * uint64_t(n_embd);
        ph = {gpu::metal::ProfCat::GemvDecode,
              est_w_b + uint64_t(mid_b) + uint64_t(out_b), est_flops};
    }
    char kname[64];
    if (planar_q6_n8) std::snprintf(kname, sizeof kname, "poly_a10_moe_b64_dn_n8_q6_K");
    else              std::snprintf(kname, sizeof kname, "poly_a10_moe_b64_dn_%s", tag);
    b64_dispatch_maybe_indirect(kname, a, stream, gx, gy, 64u, res, prof_on, ph,
                                ind_buf, ind_off, ind_expected_gx);
    return true;
}

}  // namespace metal_detail

bool metal_moe_a10_b64_enabled() noexcept {
    if (!metal_detail::moe_a10_b64_flag_enabled()) return false;
    if (!metal_moe_a10_enabled()) return false;
    return moe_a10_b64_ready();
}

void metal_moe_a10_b64_set_override(int mode) noexcept {
    g_override_b64.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void metal_moe_a10_b64_indirect_set_override(int mode) noexcept {
    g_override_b64_ind.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void warm_moe_a10_b64_pipelines() {
    if (!metal_moe_a10_b64_enabled()) return;
    static const bool warmed_core = [] {
        const auto& src = metal_detail::moe_a10_b64_source();
        std::string err;
        for (const char* k : {"poly_a10_moe_b64_gu_q4_K",
                              "poly_a10_moe_b64_gu_q5_K",
                              "poly_a10_moe_b64_gu_q6_K",
                              "poly_a10_moe_b64_dn_q4_K",
                              "poly_a10_moe_b64_dn_q5_K",
                              "poly_a10_moe_b64_dn_q6_K",
                              "poly_a10_moe_b64_group512",
                              "poly_a10_moe_b64_f32_to_f16",
                              "poly_a10_moe_b64_combine_f32"}) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        return true;
    }();
    (void) warmed_core;

    if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
        static const bool warmed_n8 = [] {
            const auto& src = metal_detail::moe_a10_b64_source();
            std::string err;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_b64_dn_n8_q6_K", err);
            return true;
        }();
        (void) warmed_n8;
    }

    if (metal_detail::moe_a10_b64_indirect_flag_enabled()) {
        static const bool warmed_ind = [] {
            const auto& src = metal_detail::moe_a10_b64_source();
            std::string err;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_b64_group512_ind", err);
            return true;
        }();
        (void) warmed_ind;
    }

    (void) b64_scratch().ensure(nullptr);
}

bool metal_moe_a10_b64_fits(int gu_type, int d_type, int n_expert, int n_used,
                            int n_embd, int n_ff_exp, int n_tok,
                            bool planar_q6_n8) noexcept {
    if (!metal_moe_a10_b64_enabled()) return false;
    if (!b64_type_tag(gu_type) || !b64_type_tag(d_type)) return false;
    if (planar_q6_n8 && (d_type != 14 || !moe_a10_b64_n8_ready())) return false;
    if (n_expert < 1 || n_expert > 512 || n_used < 1) return false;
    if (n_tok < 32 || n_tok > 64) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 512) return false;
    if (n_embd < 256 || (n_embd % 256) != 0) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (uint64_t(n_tok) * uint64_t(n_embd) * 2ULL > kXHBytes) return false;
    if (uint64_t(rr) * uint64_t(n_embd) * 4ULL > kOutBytes) return false;
    return true;
}

bool metal_moe_a10_b64_run(const void* const* table, int gu_type, int d_type,
                           uint64_t up_off, uint64_t down_off,
                           int n_expert, int n_used, int n_embd, int n_ff_exp,
                           int n_tok, float clamp_limit,
                           const float* xn, const int32_t* ids, const float* d_wts,
                           float* fo, void* stream,
                           bool add_to_out, bool planar_q6_n8,
                           const void* xn_h_pre) {
    if (!metal_moe_a10_b64_enabled()) return false;
    const bool use_pre_xh =
        (xn_h_pre != nullptr) && ((reinterpret_cast<uintptr_t>(xn_h_pre) & 7ULL) == 0ULL);
    if (!table || (!use_pre_xh && !xn) || !ids || !d_wts || !fo) return false;
    metal_planar_moe_n16_guard_table("metal_moe_a10_b64_run", gu_type, table, 0ULL, n_expert, nullptr);
    metal_planar_moe_n16_guard_table("metal_moe_a10_b64_run", gu_type, table, up_off, n_expert, nullptr);
    metal_planar_moe_n16_guard_table("metal_moe_a10_b64_run", d_type, table, down_off, n_expert, nullptr);
    if (!b64_type_tag(gu_type) || !b64_type_tag(d_type)) return false;
    if (n_expert < 1 || n_expert > 512 || n_used < 1 || n_tok < 1 || n_tok > 64) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 512) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (uint64_t(n_tok) * uint64_t(n_embd) * 2ULL > kXHBytes) return false;
    if (uint64_t(rr) * uint64_t(n_embd) * 4ULL > kOutBytes) return false;
    if (!b64_offset_aligned(gu_type, up_off)) return false;
    if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL || !moe_a10_b64_n8_ready()) return false;
    } else if (!b64_offset_aligned(d_type, down_off)) {
        return false;
    }

    auto& sc = b64_scratch();
    if (!sc.ensure(stream) || !sc.mid_h || !sc.grp512 || !sc.x_h || !sc.d_out) return false;

    const float clean_clamp = (std::isfinite(clamp_limit) && clamp_limit > 0.0f) ? clamp_limit : 0.0f;

    const uint32_t gu_gx = uint32_t((n_ff_exp + 15) / 16);
    const uint32_t dn_gx = uint32_t((n_embd + 15) / 16);
    const bool use_ind =
        metal_detail::moe_a10_b64_indirect_enabled() &&
        !gpu::stream_capturing(static_cast<gpu::Stream>(stream));

    // 1. Build Group512 descriptor (and convert FP32 xn -> FP16 x_h concurrently when xn_h_pre
    // is not supplied; group512 first triggers any pending entry barrier on ids).
    if (use_pre_xh) {
        if (use_ind) {
            metal_detail::moe_a10_b64_group512_ind_raw(ids, int(rr), n_expert, gu_gx, dn_gx, sc.grp512, stream);
        } else {
            metal_detail::moe_a10_b64_group512_raw(ids, int(rr), n_expert, sc.grp512, stream);
        }
    } else {
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(stream), true);
        if (use_ind) {
            metal_detail::moe_a10_b64_group512_ind_raw(ids, int(rr), n_expert, gu_gx, dn_gx, sc.grp512, stream);
        } else {
            metal_detail::moe_a10_b64_group512_raw(ids, int(rr), n_expert, sc.grp512, stream);
        }
        metal_detail::moe_a10_b64_f32_to_f16_raw(xn, sc.x_h, n_tok * n_embd, stream);
    }

    // 2. Unified single-PSO Gate+Up+SwiGLU -> mid_h.
    const void* const gu_xh = use_pre_xh ? xn_h_pre : sc.x_h;
    if (!metal_detail::moe_a10_b64_gu_raw(
            gu_type, table, 0ULL, up_off, sc.grp512, gu_xh, sc.mid_h,
            n_embd, n_ff_exp, n_tok, int(rr), n_used, clean_clamp, n_expert, stream,
            use_ind ? sc.grp512 : nullptr, metal_detail::kMoeA10B64IndArgsOffset, use_ind ? gu_gx : 0u)) {
        return false;
    }

    // 3. Unified single-PSO NW=1 Down -> d_out.
    if (!metal_detail::moe_a10_b64_down_raw(
            d_type, table, down_off, sc.grp512, sc.mid_h, static_cast<float*>(sc.d_out),
            n_ff_exp, n_embd, int(rr), n_used, n_expert, stream, planar_q6_n8,
            use_ind ? sc.grp512 : nullptr, metal_detail::kMoeA10B64IndDnOffset, use_ind ? dn_gx : 0u)) {
        return false;
    }

    // 4. Deterministic weighted combine into fo.
    metal_detail::moe_a10_b64_combine_f32_raw(
        static_cast<const float*>(sc.d_out), ids, d_wts, fo,
        n_tok, n_embd, n_used, n_expert, add_to_out, stream);
    return true;
}

}  // namespace strata::poly
