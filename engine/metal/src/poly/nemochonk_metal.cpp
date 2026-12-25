// metal/src/poly/nemochonk_metal.cpp - Native Metal 4 kernel launchers for Mistral 5 Nano (NemoChonk).
#include "nemochonk_metal.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk_metal {
namespace {

constexpr const char* kLibBase = "poly_nemochonk";
constexpr const char* kLibMpp  = "poly_nemochonk_mpp";

const std::string& base_source() {
    static const std::string s = metal_detail::read_source(STRATA_POLY_NEMOCHONK_SOURCE);
    return s;
}

const std::string& mpp_source() {
    static const std::string s = std::string("#define POLY_NEMO_MPP 1\n") + base_source();
    return s;
}

struct Hc3Args {
    const void* p[15]{};
    int n_embd = 0;
    int rows = 0;
    float eps = 0.0f;
    float extra_f = 0.0f;
};
static_assert(sizeof(Hc3Args) == 136);

struct GdpPrefillArgs {
    const float* q_in = nullptr;
    const float* k_in = nullptr;
    const float* v_in = nullptr;
    const float* gate_in = nullptr;
    const float* alpha_in = nullptr;
    const float* beta_in = nullptr;
    const float* conv_w = nullptr;
    const float* ssm_dt = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_norm = nullptr;
    float* conv_state = nullptr;
    float* gdp_state = nullptr;
    float* gdp_o = nullptr;
    float* pre_buf = nullptr;
    float* out_f32 = nullptr;
    void* out_h = nullptr;
    void* out_q8 = nullptr;
    int rows = 0;
    int heads = 0;
    float eps = 0.0f;
    float pad = 0.0f;
};
static_assert(sizeof(GdpPrefillArgs) == 152);

struct GdpArgs {
    const float* q_in = nullptr;
    const float* k_in = nullptr;
    const float* v_in = nullptr;
    const float* gate_in = nullptr;
    const float* alpha_in = nullptr;
    const float* beta_in = nullptr;
    const float* conv_w = nullptr;
    const float* ssm_dt = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_norm = nullptr;
    float* conv_state = nullptr;
    float* gdp_state = nullptr;
    float* gdp_o = nullptr;
    float* out_f32 = nullptr;
    void* out_h = nullptr;
    void* out_q8 = nullptr;
    float* snap_conv = nullptr;
    float* snap_state = nullptr;
    uint32_t* head_done = nullptr;
    float* ro_buf = nullptr;
    uint64_t snap_stride = 0;
    uint64_t ro_row_stride = 0;
    int rows = 0;
    int heads = 0;
    int dim = 0;
    int v_dim = 0;
    int r = 0;
    float eps = 0.0f;
    uint32_t snaps = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GdpArgs) == 208);

struct GdpCommitArgs {
    const NemoGdpCommitLayer* layers = nullptr;
    uint64_t ro_row_stride = 0;
    int n_layers = 0;
    int n_keep = 0;
    int heads = 0;
    int dim = 0;
    int v_dim = 0;
    int r = 0;
};
static_assert(sizeof(GdpCommitArgs) == 40);

struct AttnPrepArgs {
    const float* k_in = nullptr;
    const float* v_in = nullptr;
    const float* idx_k_raw = nullptr;
    const float* idx_k_nw = nullptr;
    const float* idx_k_nb = nullptr;
    void* k_cache = nullptr;
    void* k_scales = nullptr;
    void* v_cache = nullptr;
    void* v_scales = nullptr;
    void* idx_keys = nullptr;
    const float* xn = nullptr;
    const float* idx_q_nw = nullptr;
    const float* idx_q_nb = nullptr;
    float* idx_q_ln = nullptr;
    void* idx_q_ln_h = nullptr;
    void* idx_q_ln_q8 = nullptr;
    const long long* at = nullptr;
    int64_t pos = 0;
    int kv_dim = 0;
    int idx_dim = 0;
    int n_embd = 0;
    int rows = 0;
    int kv_q8 = 0;
    int do_q_ln = 0;
    float idx_eps = 0.0f;
    float pad = 0.0f;
};
static_assert(sizeof(AttnPrepArgs) == 176);

struct IdxArgs {
    const float* q = nullptr;
    const float* w = nullptr;
    const void* keys = nullptr;
    float* score = nullptr;
    int32_t* sel = nullptr;
    const long long* at = nullptr;
    int64_t pos = 0;
    int score_stride = 0;
    int sel_stride = 0;
    int rows = 0;
    int row_off = 0;
    int top_k = 0;
    int idx_heads = 0;
    float wscale = 0.0f;
};
static_assert(sizeof(IdxArgs) == 88);

struct AttnArgs {
    const float* q = nullptr;
    const void* k_cache = nullptr;
    const void* k_scales = nullptr;
    const void* v_cache = nullptr;
    const void* v_scales = nullptr;
    const int32_t* sel = nullptr;
    float* out = nullptr;
    void* out_h = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;
    float* part_acc = nullptr;
    const long long* at = nullptr;
    int64_t pos = 0;
    int rows = 0;
    int n_head = 0;
    int head_dim = 0;
    int sel_stride = 0;
    int top_k = 0;
    int dense_rows = 0;
    int n_splits = 0;
    int kv_q8 = 0;
    float scale = 0.0f;
    float pad = 0.0f;
};
static_assert(sizeof(AttnArgs) == 144);

struct RouteArgs {
    const float* logits = nullptr;
    const float* bias = nullptr;
    int32_t* ids = nullptr;
    float* weights = nullptr;
    NemoMoeGroup* grp = nullptr;
    int rows = 0;
    int n_expert = 0;
    int n_used = 0;
    int w_norm = 0;
    float min_sum = 0.0f;
    float w_scale = 0.0f;
};
static_assert(sizeof(RouteArgs) == 64);

struct RepackArgs {
    const void* src = nullptr;
    void* dst = nullptr;
    int no = 0;
    int ni = 0;
};
static_assert(sizeof(RepackArgs) == 24);

struct RepackBatchArgs {
    const void* const* table = nullptr;
    void* bounce = nullptr;
    uint64_t w_off = 0;
    uint64_t exp_bytes = 0;
    int start_e = 0;
    int count = 0;
    int no = 0;
    int ni = 0;
};
static_assert(sizeof(RepackBatchArgs) == 48);

struct MoeArgs {
    const void* const* table = nullptr;
    const NemoMoeGroup* grp = nullptr;
    const float* x_in = nullptr;
    float* y_out = nullptr;
    const uint32_t* nz_mask = nullptr;
    uint64_t w_off = 0;
    int ni = 0;
    int no = 0;
    int n_groups_cap = 0;
    float clamp_limit = 0.0f;
};
static_assert(sizeof(MoeArgs) == 64);

struct CombineArgs {
    const float* exp_out = nullptr;
    const float* weights = nullptr;
    const float* cpu_lat = nullptr;
    const float* norm_w = nullptr;
    float* out_f32 = nullptr;
    void* out_h = nullptr;
    void* out_q8 = nullptr;
    int latent = 0;
    int n_used = 0;
    int rows = 0;
    float eps = 0.0f;
};
static_assert(sizeof(CombineArgs) == 72);

struct HeadScreenArgs {
    const void* head = nullptr;
    void* screen = nullptr;
    const float* x = nullptr;
    void* cand = nullptr;
    void* part = nullptr;
    int32_t* tok_next_out = nullptr;
    void* block_out = nullptr;
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;
    int is_k8 = 0;
    float head_scale = 1.0f;
    int rows = 1;
};
static_assert(sizeof(HeadScreenArgs) == 80);

// Helper: pack non-null pointers + access modes cleanly for Metal residency/hazard tracking.
template <size_t N>
struct ResPack {
    const void* ptrs[N]{};
    gpu::metal::Access modes[N]{};
    size_t count = 0;

    void add(const void* p, gpu::metal::Access m) {
        if (p && count < N) {
            ptrs[count] = p;
            modes[count] = m;
            ++count;
        }
    }
    gpu::metal::Resources res(const void* indirect_table = nullptr, bool indirect_ro = true) const {
        return {ptrs, count, true, indirect_table, modes, nullptr, indirect_ro};
    }
};

template <class Args>
void run_base(const char* fn, const Args& a, void* stream, gpu::metal::Grid g, uint32_t threads,
              gpu::metal::Resources r, bool fast_math = false) {
    if (g.x == 0 || g.y == 0 || g.z == 0) return;
    metal_detail::dispatch(kLibBase, base_source(), fn, a, stream, g, threads, r, 0, fast_math);
}

template <class Args>
void run_mpp(const char* fn, const Args& a, void* stream, gpu::metal::Grid g, uint32_t threads,
             gpu::metal::Resources r, bool fast_math = false) {
    if (g.x == 0 || g.y == 0 || g.z == 0) return;
    metal_detail::dispatch(kLibMpp, mpp_source(), fn, a, stream, g, threads, r, 0, fast_math);
}

}  // namespace

bool mpp_ready() noexcept {
    if (metal_detail::metal_force_m3_enabled()) return false;
    static const bool ok = [] {
        if (!metal_detail::hw_topo().is_apple10) return false;
        try {
            std::string err;
            auto* p1 = metal_detail::pipeline(kLibMpp, mpp_source().c_str(), "nemo_idx_score4_mpp", err, false);
            if (!p1) return false;
            auto* p2 = metal_detail::pipeline(kLibMpp, mpp_source().c_str(), "nemo_attend_mqa_mpp", err, false);
            if (!p2) return false;
            auto* p3 = metal_detail::pipeline(kLibMpp, mpp_source().c_str(), "nemo_moe_up_sqrelu_mxfp4_mpp", err, false);
            if (!p3) return false;
            auto* p4 = metal_detail::pipeline(kLibMpp, mpp_source().c_str(), "nemo_moe_down_mxfp4_mpp", err, false);
            if (!p4) return false;
            auto* p5 = metal_detail::pipeline(kLibMpp, mpp_source().c_str(), "nemo_moe_up_sqrelu_mxfp4_mpp_t16", err, true);
            if (!p5) return false;
            auto* p6 = metal_detail::pipeline(kLibMpp, mpp_source().c_str(), "nemo_moe_down_mxfp4_mpp_t256", err, true);
            return p6 != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

void warm_pipelines() {
    static const char* const kBaseFns[] = {
        "nemo_hc3_pre_norm",
        "nemo_hc3_write_ffn_norm",
        "nemo_hc3_write",
        "nemo_hc3_head_norm",
        "nemo_add2_rms_norm",
        "nemo_mtp_eh_concat",
        "nemo_dual_rms_norm",
        "nemo_sqrelu_clamp",
        "nemo_gdp_fused_p1_d32",
        "nemo_gdp_fused_p1_d64",
        "nemo_gdp_fused_p1_d128",
        "nemo_gdp_fused_p1_d256",
        "nemo_gdp_fused_p4_d128",
        "nemo_gdp_fused_p8_d128",
        "nemo_gdp_fused_p16_d128",
        "nemo_gdp_fused_p2_d128",
        "nemo_gdp_fused_p4_s8_d128",
        "nemo_gdp_commit_p1_d32",
        "nemo_gdp_commit_p1_d64",
        "nemo_gdp_commit_p1_d128",
        "nemo_gdp_commit_p1_d256",
        "nemo_gdp_commit_p4_d128",
        "nemo_gdp_commit_p8_d128",
        "nemo_gdp_commit_p16_d128",
        "nemo_gdp_commit_p4_s8_d128",
        "nemo_gdp_preproc_d128",
        "nemo_gdp_recur_p4_d128",
        "nemo_gdp_post_norm_v64",
        "nemo_attn_prep_at",
        "nemo_idx_score4_at",
        "nemo_idx_score_generic_at",
        "nemo_idx_select_at",
        "nemo_attend_mqa_split_at",
        "nemo_attend_split_combine",
        "nemo_route_group",
        "nemo_route_tokens",
        "nemo_group_build",
        "nemo_repack_mxfp4_up_tile16",
        "nemo_repack_mxfp4_up_batch",
        "nemo_repack_mxfp4_down_tile32",
        "nemo_repack_mxfp4_down_batch",
        "nemo_repack_mxfp4_down_tile256",
        "nemo_repack_mxfp4_down_tile256_batch",
        "nemo_copy_bounce_to_slots",
        "nemo_moe_up_sqrelu_mxfp4",
        "nemo_moe_up_sqrelu_mxfp4_t16",
        "nemo_moe_down_mxfp4_sparse",
        "nemo_moe_down_mxfp4_sparse_t256",
        "nemo_moe_combine_norm",
        "nemo_pack_head_2bit_q8",
        "nemo_head_screen_2bit",
        "nemo_head_screen_2bit_r2",
        "nemo_head_screen_2bit_r3",
        "nemo_head_screen_2bit_r4",
        "nemo_head_screen_rescore",
    };
    const auto& src = base_source();
    std::string err;
    for (const char* fn : kBaseFns) {
        if (!metal_detail::pipeline(kLibBase, src.c_str(), fn, err, false)) {
            throw std::runtime_error(std::string("nemochonk metal pipeline ") + fn + ": " + err);
        }
    }
    static const char* const kFastBaseFns[] = {
        "nemo_moe_up_sqrelu_mxfp4_t16",
        "nemo_moe_down_mxfp4_sparse_t256",
    };
    for (const char* fn : kFastBaseFns) {
        if (!metal_detail::pipeline(kLibBase, src.c_str(), fn, err, true)) {
            throw std::runtime_error(std::string("nemochonk metal fast pipeline ") + fn + ": " + err);
        }
    }
    if (!metal_detail::metal_force_m3_enabled()) {
        (void) mpp_ready();
    }
}

void hc3_pre_norm(float* r, const float* wa, const float* na,
                  const float* wm, const float* nm,
                  float* xn, void* xn_h, void* xq,
                  float* shortcut, void* short_h, void* xq_short,
                  int n_embd, int rows, float eps, void* stream,
                  const float* prev_mix, const float* prev_ww,
                  const float* prev_upd, const float* prev_extra) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = r; a.p[1] = wa; a.p[2] = na; a.p[3] = wm; a.p[4] = nm;
    a.p[5] = xn; a.p[6] = xn_h; a.p[7] = xq;
    a.p[8] = shortcut; a.p[9] = short_h; a.p[10] = xq_short;
    a.p[11] = prev_mix; a.p[12] = prev_ww; a.p[13] = prev_upd; a.p[14] = prev_extra;
    a.n_embd = n_embd; a.rows = rows; a.eps = eps;
    ResPack<15> rp;
    rp.add(r, prev_mix ? gpu::metal::Access::RW : gpu::metal::Access::R);
    rp.add(wa, gpu::metal::Access::R);
    rp.add(na, gpu::metal::Access::R);
    rp.add(wm, gpu::metal::Access::R);
    rp.add(nm, gpu::metal::Access::R);
    rp.add(xn, gpu::metal::Access::W);
    rp.add(xn_h, gpu::metal::Access::W);
    rp.add(xq, gpu::metal::Access::W);
    rp.add(shortcut, gpu::metal::Access::W);
    rp.add(short_h, gpu::metal::Access::W);
    rp.add(xq_short, gpu::metal::Access::W);
    rp.add(prev_mix, gpu::metal::Access::R);
    rp.add(prev_ww, gpu::metal::Access::R);
    rp.add(prev_upd, gpu::metal::Access::R);
    rp.add(prev_extra, gpu::metal::Access::R);
    run_base("nemo_hc3_pre_norm", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void hc3_write_ffn_norm(float* r, const float* mix, const float* w_write, const float* update,
                        const float* wf, const float* nf,
                        float* xn, void* xn_h, void* xq,
                        int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = r; a.p[1] = mix; a.p[2] = w_write; a.p[3] = update;
    a.p[4] = wf; a.p[5] = nf; a.p[6] = xn; a.p[7] = xn_h; a.p[8] = xq;
    a.n_embd = n_embd; a.rows = rows; a.eps = eps;
    ResPack<9> rp;
    rp.add(r, gpu::metal::Access::RW);
    rp.add(mix, gpu::metal::Access::R);
    rp.add(w_write, gpu::metal::Access::R);
    rp.add(update, gpu::metal::Access::R);
    rp.add(wf, gpu::metal::Access::R);
    rp.add(nf, gpu::metal::Access::R);
    rp.add(xn, gpu::metal::Access::W);
    rp.add(xn_h, gpu::metal::Access::W);
    rp.add(xq, gpu::metal::Access::W);
    run_base("nemo_hc3_write_ffn_norm", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void hc3_write(float* r, const float* mix, const float* w_write, const float* update, const float* extra,
               int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = r; a.p[1] = mix; a.p[2] = w_write; a.p[3] = update; a.p[4] = extra;
    a.n_embd = n_embd; a.rows = rows;
    ResPack<5> rp;
    rp.add(r, gpu::metal::Access::RW);
    rp.add(mix, gpu::metal::Access::R);
    rp.add(w_write, gpu::metal::Access::R);
    rp.add(update, gpu::metal::Access::R);
    rp.add(extra, gpu::metal::Access::R);
    const uint32_t gx = ((n_embd & 3) == 0)
        ? uint32_t(((n_embd >> 2) + 255) / 256)
        : uint32_t((n_embd + 255) / 256);
    run_base("nemo_hc3_write", a, stream, {gx, uint32_t(rows), 1}, 256, rp.res());
}

void hc3_head_norm(const float* r, const float* hc_head_read, const float* out_norm,
                   float* h, void* h_h, void* h_q8,
                   int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = r; a.p[1] = hc_head_read; a.p[2] = out_norm;
    a.p[3] = h; a.p[4] = h_h; a.p[5] = h_q8;
    a.n_embd = n_embd; a.rows = rows; a.eps = eps;
    ResPack<6> rp;
    rp.add(r, gpu::metal::Access::R);
    rp.add(hc_head_read, gpu::metal::Access::R);
    rp.add(out_norm, gpu::metal::Access::R);
    rp.add(h, gpu::metal::Access::W);
    rp.add(h_h, gpu::metal::Access::W);
    rp.add(h_q8, gpu::metal::Access::W);
    run_base("nemo_hc3_head_norm", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void add2_rms_norm(float* x, const float* add_a, const float* add_b, const float* norm_w,
                   float* out_f32, void* out_h, void* out_q8,
                   int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = x; a.p[1] = add_a; a.p[2] = add_b; a.p[3] = norm_w;
    a.p[4] = out_f32; a.p[5] = out_h; a.p[6] = out_q8;
    a.n_embd = n_embd; a.rows = rows; a.eps = eps;
    ResPack<7> rp;
    rp.add(x, (add_a || add_b) ? gpu::metal::Access::RW : gpu::metal::Access::R);
    rp.add(add_a, gpu::metal::Access::R);
    rp.add(add_b, gpu::metal::Access::R);
    rp.add(norm_w, gpu::metal::Access::R);
    rp.add(out_f32, gpu::metal::Access::W);
    rp.add(out_h, gpu::metal::Access::W);
    rp.add(out_q8, gpu::metal::Access::W);
    run_base("nemo_add2_rms_norm", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void mtp_eh_concat(const float* emb, const float* hid, const float* d_enorm, const float* d_hnorm,
                   float* out_f32, void* out_h, void* out_q8,
                   int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = emb; a.p[1] = hid; a.p[2] = d_enorm; a.p[3] = d_hnorm;
    a.p[4] = out_f32; a.p[5] = out_h; a.p[6] = out_q8;
    a.n_embd = n_embd; a.rows = rows; a.eps = eps;
    ResPack<7> rp;
    rp.add(emb, gpu::metal::Access::R);
    rp.add(hid, gpu::metal::Access::R);
    rp.add(d_enorm, gpu::metal::Access::R);
    rp.add(d_hnorm, gpu::metal::Access::R);
    rp.add(out_f32, gpu::metal::Access::W);
    rp.add(out_h, gpu::metal::Access::W);
    rp.add(out_q8, gpu::metal::Access::W);
    run_base("nemo_mtp_eh_concat", a, stream, {uint32_t(rows), 2, 1}, 256, rp.res());
}

void dual_rms_norm(const float* x, const float* nw_a, const float* nw_b,
                   float* out_a, void* out_ah, void* out_aq,
                   float* out_b, void* out_bh, void* out_bq,
                   int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Hc3Args a;
    a.p[0] = x; a.p[1] = nw_a; a.p[2] = nw_b;
    a.p[3] = out_a; a.p[4] = out_ah; a.p[5] = out_aq;
    a.p[6] = out_b; a.p[7] = out_bh; a.p[8] = out_bq;
    a.n_embd = n_embd; a.rows = rows; a.eps = eps;
    ResPack<9> rp;
    rp.add(x, gpu::metal::Access::R);
    rp.add(nw_a, gpu::metal::Access::R);
    rp.add(nw_b, gpu::metal::Access::R);
    rp.add(out_a, gpu::metal::Access::W);
    rp.add(out_ah, gpu::metal::Access::W);
    rp.add(out_aq, gpu::metal::Access::W);
    rp.add(out_b, gpu::metal::Access::W);
    rp.add(out_bh, gpu::metal::Access::W);
    rp.add(out_bq, gpu::metal::Access::W);
    run_base("nemo_dual_rms_norm", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void sqrelu_clamp(const float* x, float* y, void* y_h, void* y_q8,
                  int n_total, float limit, void* stream) {
    if (n_total <= 0) return;
    Hc3Args a;
    a.p[0] = x; a.p[1] = y; a.p[2] = y_h; a.p[3] = y_q8;
    a.n_embd = n_total; a.extra_f = limit;
    ResPack<4> rp;
    const bool alias = (y == x);
    if (alias) {
        rp.add(y, gpu::metal::Access::RW);
    } else {
        rp.add(x, gpu::metal::Access::R);
        rp.add(y, gpu::metal::Access::W);
    }
    rp.add(y_h, gpu::metal::Access::W);
    rp.add(y_q8, gpu::metal::Access::W);
    run_base("nemo_sqrelu_clamp", a, stream, {uint32_t((n_total + 255) / 256), 1, 1}, 256, rp.res());
}

void gdp_fused(const float* q_in, const float* k_in, const float* v_in, const float* gate_in,
               const float* alpha_in, const float* beta_in,
               const float* conv_w, const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
               float* conv_state, float* gdp_state, float* gdp_o,
               float* out_f32, void* out_h, void* out_q8,
               float* snap_conv, float* snap_state, uint32_t* head_done, size_t snap_stride,
               float* ro_buf, size_t ro_row_stride,
               int rows, int heads, int dim, int v_dim, int r, float eps, uint32_t snaps, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    GdpArgs a;
    a.q_in = q_in; a.k_in = k_in; a.v_in = v_in; a.gate_in = gate_in;
    a.alpha_in = alpha_in; a.beta_in = beta_in;
    a.conv_w = conv_w; a.ssm_dt = ssm_dt; a.ssm_a = ssm_a; a.ssm_norm = ssm_norm;
    a.conv_state = conv_state; a.gdp_state = gdp_state; a.gdp_o = gdp_o;
    a.out_f32 = out_f32; a.out_h = out_h; a.out_q8 = out_q8;
    a.snap_conv = snap_conv; a.snap_state = snap_state; a.head_done = head_done;
    a.ro_buf = ro_buf;
    a.snap_stride = uint64_t(snap_stride);
    a.ro_row_stride = uint64_t(ro_row_stride);
    a.rows = rows; a.heads = heads; a.dim = dim; a.v_dim = v_dim; a.r = r;
    a.eps = eps; a.snaps = snaps;

    int p_split = 1;
    uint32_t threads = 128;
    const char* fn = nullptr;
    if (dim == 128 && v_dim == 64) {
        p_split = 16;
        threads = 128;
        fn = "nemo_gdp_fused_p16_d128";
    } else if (dim == 128 && v_dim >= 128) {
        p_split = 8;
        fn = "nemo_gdp_fused_p8_d128";
    } else if (dim == 32 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_fused_p1_d32";
    } else if (dim == 64 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_fused_p1_d64";
    } else if (dim == 128 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_fused_p1_d128";
    } else if (dim == 256 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_fused_p1_d256";
    } else {
        throw std::invalid_argument("nemochonk metal gdp_fused: unsupported (dim, v_dim)");
    }

    ResPack<20> rp;
    rp.add(q_in, gpu::metal::Access::R);
    rp.add(k_in, gpu::metal::Access::R);
    rp.add(v_in, gpu::metal::Access::R);
    rp.add(gate_in, gpu::metal::Access::R);
    rp.add(alpha_in, gpu::metal::Access::R);
    rp.add(beta_in, gpu::metal::Access::R);
    rp.add(conv_w, gpu::metal::Access::R);
    rp.add(ssm_dt, gpu::metal::Access::R);
    rp.add(ssm_a, gpu::metal::Access::R);
    rp.add(ssm_norm, gpu::metal::Access::R);
    rp.add(conv_state, ro_buf ? gpu::metal::Access::R : gpu::metal::Access::RW);
    rp.add(gdp_state, ro_buf ? gpu::metal::Access::R : gpu::metal::Access::RW);
    rp.add(gdp_o, gpu::metal::Access::RW);
    rp.add(out_f32, gpu::metal::Access::W);
    rp.add(out_h, gpu::metal::Access::W);
    rp.add(out_q8, gpu::metal::Access::W);
    rp.add(snap_conv, gpu::metal::Access::W);
    rp.add(snap_state, gpu::metal::Access::W);
    rp.add(head_done, gpu::metal::Access::RW);
    rp.add(ro_buf, gpu::metal::Access::W);
    run_base(fn, a, stream, {uint32_t(heads * p_split), 1, 1}, threads, rp.res());
}

void gdp_prefill_d128_v64(const float* q_in, const float* k_in, const float* v_in, const float* gate_in,
                          const float* alpha_in, const float* beta_in,
                          const float* conv_w, const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
                          float* conv_state, float* gdp_state, float* gdp_o, float* pre_buf,
                          float* out_f32, void* out_h, void* out_q8,
                          int rows, int heads, float eps, void* stream) {
    if (rows < 3 || heads <= 0) return;
    GdpPrefillArgs a;
    a.q_in = q_in; a.k_in = k_in; a.v_in = v_in; a.gate_in = gate_in;
    a.alpha_in = alpha_in; a.beta_in = beta_in;
    a.conv_w = conv_w; a.ssm_dt = ssm_dt; a.ssm_a = ssm_a; a.ssm_norm = ssm_norm;
    a.conv_state = conv_state; a.gdp_state = gdp_state; a.gdp_o = gdp_o; a.pre_buf = pre_buf;
    a.out_f32 = out_f32; a.out_h = out_h; a.out_q8 = out_q8;
    a.rows = rows; a.heads = heads; a.eps = eps;

    const uint32_t gx_tok = uint32_t((rows + 3) / 4);
    {
        ResPack<10> rp1;
        rp1.add(q_in, gpu::metal::Access::R);
        rp1.add(k_in, gpu::metal::Access::R);
        rp1.add(v_in, gpu::metal::Access::R);
        rp1.add(alpha_in, gpu::metal::Access::R);
        rp1.add(beta_in, gpu::metal::Access::R);
        rp1.add(conv_w, gpu::metal::Access::R);
        rp1.add(ssm_dt, gpu::metal::Access::R);
        rp1.add(ssm_a, gpu::metal::Access::R);
        rp1.add(conv_state, gpu::metal::Access::R);
        rp1.add(pre_buf, gpu::metal::Access::W);
        run_base("nemo_gdp_preproc_d128", a, stream, {gx_tok, uint32_t(heads), 1}, 128, rp1.res());
    }
    {
        ResPack<3> rp2;
        rp2.add(pre_buf, gpu::metal::Access::R);
        rp2.add(gdp_state, gpu::metal::Access::RW);
        rp2.add(gdp_o, gpu::metal::Access::W);
        run_base("nemo_gdp_recur_p4_d128", a, stream, {uint32_t(heads * 4), 1, 1}, 128, rp2.res());
    }
    {
        ResPack<9> rp3;
        rp3.add(gdp_o, gpu::metal::Access::R);
        rp3.add(gate_in, gpu::metal::Access::R);
        rp3.add(ssm_norm, gpu::metal::Access::R);
        rp3.add(q_in, gpu::metal::Access::R);
        rp3.add(k_in, gpu::metal::Access::R);
        rp3.add(v_in, gpu::metal::Access::R);
        rp3.add(conv_state, gpu::metal::Access::W);
        rp3.add(out_f32, gpu::metal::Access::W);
        rp3.add(out_h, gpu::metal::Access::W);
        run_base("nemo_gdp_post_norm_v64", a, stream, {gx_tok, uint32_t(heads), 1}, 128, rp3.res());
    }
}

void gdp_commit_all(const NemoGdpCommitLayer* layers_dev, void* state_base, const void* ro_base,
                    size_t ro_row_stride, int n_layers, int n_keep, int heads, int dim, int v_dim, int r,
                    void* stream) {
    if (n_layers <= 0 || n_keep <= 0 || heads <= 0) return;
    GdpCommitArgs a;
    a.layers = layers_dev;
    a.ro_row_stride = uint64_t(ro_row_stride);
    a.n_layers = n_layers; a.n_keep = n_keep;
    a.heads = heads; a.dim = dim; a.v_dim = v_dim; a.r = r;

    int p_split = 1;
    uint32_t threads = 128;
    const char* fn = nullptr;
    if (dim == 128 && v_dim == 64) {
        p_split = 16; threads = 128; fn = "nemo_gdp_commit_p16_d128";
    } else if (dim == 128 && v_dim >= 128) {
        p_split = 8; fn = "nemo_gdp_commit_p8_d128";
    } else if (dim == 32 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_commit_p1_d32";
    } else if (dim == 64 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_commit_p1_d64";
    } else if (dim == 128 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_commit_p1_d128";
    } else if (dim == 256 && v_dim == 32) {
        p_split = 1; fn = "nemo_gdp_commit_p1_d256";
    } else {
        throw std::invalid_argument("nemochonk metal gdp_commit_all: unsupported (dim, v_dim)");
    }

    ResPack<3> rp;
    rp.add(layers_dev, gpu::metal::Access::R);
    rp.add(state_base, gpu::metal::Access::RW);
    rp.add(ro_base, gpu::metal::Access::R);
    run_base(fn, a, stream, {uint32_t(heads * p_split), uint32_t(n_layers), 1}, threads, rp.res());
}

void attn_prep_at(const float* k_in, const float* v_in,
                  const float* idx_k_raw, const float* idx_k_nw, const float* idx_k_nb,
                  void* k_cache, void* k_scales, void* v_cache, void* v_scales, void* idx_keys,
                  const float* xn, const float* idx_q_nw, const float* idx_q_nb,
                  float* idx_q_ln, void* idx_q_ln_h, void* idx_q_ln_q8,
                  const long long* at, int64_t pos, int kv_dim, int idx_dim, int n_embd,
                  int rows, bool kv_q8, bool do_q_ln, float idx_eps, void* stream) {
    if (rows <= 0) return;
    AttnPrepArgs a;
    a.k_in = k_in; a.v_in = v_in;
    a.idx_k_raw = idx_k_raw; a.idx_k_nw = idx_k_nw; a.idx_k_nb = idx_k_nb;
    a.k_cache = k_cache; a.k_scales = k_scales; a.v_cache = v_cache; a.v_scales = v_scales;
    a.idx_keys = idx_keys;
    a.xn = xn; a.idx_q_nw = idx_q_nw; a.idx_q_nb = idx_q_nb;
    a.idx_q_ln = idx_q_ln; a.idx_q_ln_h = idx_q_ln_h; a.idx_q_ln_q8 = idx_q_ln_q8;
    a.at = at; a.pos = pos;
    a.kv_dim = kv_dim; a.idx_dim = idx_dim; a.n_embd = n_embd;
    a.rows = rows; a.kv_q8 = kv_q8 ? 1 : 0; a.do_q_ln = do_q_ln ? 1 : 0; a.idx_eps = idx_eps;

    ResPack<17> rp;
    rp.add(k_in, gpu::metal::Access::R);
    rp.add(v_in, gpu::metal::Access::R);
    rp.add(idx_k_raw, gpu::metal::Access::R);
    rp.add(idx_k_nw, gpu::metal::Access::R);
    rp.add(idx_k_nb, gpu::metal::Access::R);
    rp.add(k_cache, gpu::metal::Access::W);
    rp.add(k_scales, gpu::metal::Access::W);
    rp.add(v_cache, gpu::metal::Access::W);
    rp.add(v_scales, gpu::metal::Access::W);
    rp.add(idx_keys, gpu::metal::Access::W);
    rp.add(xn, gpu::metal::Access::R);
    rp.add(idx_q_nw, gpu::metal::Access::R);
    rp.add(idx_q_nb, gpu::metal::Access::R);
    rp.add(idx_q_ln, gpu::metal::Access::W);
    rp.add(idx_q_ln_h, gpu::metal::Access::W);
    rp.add(idx_q_ln_q8, gpu::metal::Access::W);
    rp.add(at, gpu::metal::Access::R);
    run_base("nemo_attn_prep_at", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void idx_score_at(const float* q, const float* w, const void* keys, float* score,
                  const long long* at, int64_t pos, int score_stride, int rows, int row_off,
                  int room_keys, int idx_heads, float wscale, void* stream) {
    if (rows <= 0 || room_keys <= 0) return;
    IdxArgs a;
    a.q = q; a.w = w; a.keys = keys; a.score = score; a.at = at;
    a.pos = pos; a.score_stride = score_stride; a.rows = rows; a.row_off = row_off;
    a.idx_heads = idx_heads; a.wscale = wscale;

    ResPack<5> rp;
    rp.add(q, gpu::metal::Access::R);
    rp.add(w, gpu::metal::Access::R);
    rp.add(keys, gpu::metal::Access::R);
    rp.add(score, gpu::metal::Access::W);
    rp.add(at, gpu::metal::Access::R);

    if (idx_heads == 4 && at == nullptr && rows >= 16 && mpp_ready()) {
        const uint32_t gx = uint32_t((room_keys + 31) / 32);
        const uint32_t gy = uint32_t((rows + 15) / 16);
        run_mpp("nemo_idx_score4_mpp", a, stream, {gx, gy, 1}, 128, rp.res());
        return;
    }
    const uint32_t gx = uint32_t((room_keys + 31) / 32);
    const char* fn = (idx_heads == 4) ? "nemo_idx_score4_at" : "nemo_idx_score_generic_at";
    run_base(fn, a, stream, {gx, uint32_t(rows), 1}, 256, rp.res());
}

void idx_select_at(const float* score, int32_t* sel, const long long* at, int64_t pos,
                   int score_stride, int sel_stride, int rows, int row_off, int top_k, void* stream) {
    if (rows <= 0 || top_k <= 0) return;
    IdxArgs a;
    a.score = const_cast<float*>(score);
    a.sel = sel; a.at = at; a.pos = pos;
    a.score_stride = score_stride; a.sel_stride = sel_stride;
    a.rows = rows; a.row_off = row_off; a.top_k = top_k;
    ResPack<3> rp;
    rp.add(score, gpu::metal::Access::R);
    rp.add(sel, gpu::metal::Access::W);
    rp.add(at, gpu::metal::Access::R);
    run_base("nemo_idx_select_at", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void attend_mqa_at(const float* q, const void* k_cache, const void* k_scales,
                   const void* v_cache, const void* v_scales,
                   const int32_t* sel, float* out, void* out_h, float* part_buf,
                   const long long* at, int64_t pos, int rows, int n_head, int head_dim,
                   int sel_stride, int top_k, int dense_rows, bool kv_q8, float scale, void* stream) {
    if (rows <= 0) return;
    AttnArgs a;
    a.q = q; a.k_cache = k_cache; a.k_scales = k_scales;
    a.v_cache = v_cache; a.v_scales = v_scales;
    a.sel = sel; a.out = out; a.out_h = out_h; a.at = at; a.pos = pos;
    a.rows = rows; a.n_head = n_head; a.head_dim = head_dim;
    a.sel_stride = sel_stride; a.top_k = top_k; a.dense_rows = dense_rows;
    a.kv_q8 = kv_q8 ? 1 : 0; a.scale = scale;

    // Prefill / wide batch Apple10 NAX MQA FlashAttention when n_head == 16 && head_dim == 256
    if (n_head == 16 && head_dim == 256 && rows >= 16 && mpp_ready()) {
        a.n_splits = 1;
        ResPack<9> rp;
        rp.add(q, gpu::metal::Access::R);
        rp.add(k_cache, gpu::metal::Access::R);
        rp.add(k_scales, gpu::metal::Access::R);
        rp.add(v_cache, gpu::metal::Access::R);
        rp.add(v_scales, gpu::metal::Access::R);
        rp.add(sel, gpu::metal::Access::R);
        rp.add(out, gpu::metal::Access::W);
        rp.add(out_h, gpu::metal::Access::W);
        rp.add(at, gpu::metal::Access::R);
        run_mpp("nemo_attend_mqa_mpp", a, stream, {uint32_t(rows), 1, 1}, 128, rp.res());
        return;
    }

    // Shared-KV Split-K MQA for decode / verify:
    // Adaptive n_splits aligned with head_key buckets (<=32: 1 split; >32: 16/32 splits for full 64-core utilization!).
    int n_splits = 1;
    if (part_buf && rows <= 16 && (pos + rows > 32)) {
        if (rows == 1 && (pos + rows > 512)) {
            n_splits = 32;
        } else if (rows <= 4) {
            n_splits = 16;
        } else {
            n_splits = 8;
        }
    }
    a.n_splits = n_splits;
    if (n_splits > 1) {
        const size_t nhs = size_t(rows) * size_t(n_head) * size_t(n_splits);
        a.part_m = part_buf;
        a.part_l = part_buf + nhs;
        a.part_acc = part_buf + 2 * nhs;
    }

    ResPack<12> rp1;
    rp1.add(q, gpu::metal::Access::R);
    rp1.add(k_cache, gpu::metal::Access::R);
    rp1.add(k_scales, gpu::metal::Access::R);
    rp1.add(v_cache, gpu::metal::Access::R);
    rp1.add(v_scales, gpu::metal::Access::R);
    rp1.add(sel, gpu::metal::Access::R);
    rp1.add(at, gpu::metal::Access::R);
    if (n_splits == 1) {
        rp1.add(out, gpu::metal::Access::W);
        rp1.add(out_h, gpu::metal::Access::W);
    } else {
        rp1.add(part_buf, gpu::metal::Access::W);
    }
    run_base("nemo_attend_mqa_split_at", a, stream, {uint32_t(n_splits), uint32_t(rows), 1}, 256, rp1.res());

    if (n_splits > 1) {
        ResPack<3> rp2;
        rp2.add(part_buf, gpu::metal::Access::R);
        rp2.add(out, gpu::metal::Access::W);
        rp2.add(out_h, gpu::metal::Access::W);
        run_base("nemo_attend_split_combine", a, stream, {uint32_t(n_head), uint32_t(rows), 1},
                 uint32_t(std::min(256, std::max(32, head_dim))), rp2.res());
    }
}

void route_group(const float* logits, const float* bias, int32_t* ids, float* weights,
                 NemoMoeGroup* grp, int rows, int n_expert, int n_used,
                 bool w_norm, float min_sum, float w_scale, void* stream) {
    if (rows <= 0) return;
    RouteArgs a;
    a.logits = logits; a.bias = bias; a.ids = ids; a.weights = weights; a.grp = grp;
    a.rows = rows; a.n_expert = n_expert; a.n_used = n_used;
    a.w_norm = w_norm ? 1 : 0; a.min_sum = min_sum; a.w_scale = w_scale;
    if (rows > 16) {
        {
            ResPack<4> rp1;
            rp1.add(logits, gpu::metal::Access::R);
            rp1.add(bias, gpu::metal::Access::R);
            rp1.add(ids, gpu::metal::Access::W);
            rp1.add(weights, gpu::metal::Access::W);
            run_base("nemo_route_tokens", a, stream, {uint32_t((rows + 7) / 8), 1, 1}, 256, rp1.res());
        }
        if (grp) {
            ResPack<2> rp2;
            rp2.add(ids, gpu::metal::Access::R);
            rp2.add(grp, gpu::metal::Access::W);
            run_base("nemo_group_build", a, stream, {1, 1, 1}, 256, rp2.res());
        }
        return;
    }
    ResPack<5> rp;
    rp.add(logits, gpu::metal::Access::R);
    rp.add(bias, gpu::metal::Access::R);
    rp.add(ids, gpu::metal::Access::RW);
    rp.add(weights, gpu::metal::Access::W);
    rp.add(grp, gpu::metal::Access::W);
    run_base("nemo_route_group", a, stream, {1, 1, 1}, 256, rp.res());
}

void repack_mxfp4_up_tile16(const void* src, void* dst, int no, int ni, void* stream) {
    if (no <= 0 || ni <= 0 || (no % 32) != 0 || (ni % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_up_tile16: no and ni must be positive multiples of 32");
    }
    RepackArgs a;
    a.src = src; a.dst = dst; a.no = no; a.ni = ni;
    ResPack<2> rp;
    rp.add(src, gpu::metal::Access::R);
    rp.add(dst, gpu::metal::Access::W);
    run_base("nemo_repack_mxfp4_up_tile16", a, stream, {uint32_t(ni / 32), uint32_t(no / 32), 1}, 32, rp.res());
}

void repack_mxfp4_up_tile16_batch(const void* const* table, void* bounce, uint64_t w_off, uint64_t exp_bytes,
                                  int start_e, int count, int no, int ni, void* stream) {
    if (count <= 0) return;
    if (no <= 0 || ni <= 0 || (no % 32) != 0 || (ni % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_up_tile16_batch: bad dims");
    }
    RepackBatchArgs a;
    a.table = table; a.bounce = bounce; a.w_off = w_off; a.exp_bytes = exp_bytes;
    a.start_e = start_e; a.count = count; a.no = no; a.ni = ni;
    {
        ResPack<2> rp;
        rp.add(table, gpu::metal::Access::R);
        rp.add(bounce, gpu::metal::Access::W);
        run_base("nemo_repack_mxfp4_up_batch", a, stream,
                 {uint32_t(ni / 32), uint32_t(no / 32), uint32_t(count)}, 32, rp.res(table, true));
    }
    {
        ResPack<2> rp;
        rp.add(table, gpu::metal::Access::R);
        rp.add(bounce, gpu::metal::Access::R);
        const uint64_t n16 = (exp_bytes + 15ULL) / 16ULL;
        const uint32_t gx = uint32_t((n16 + 255ULL) / 256ULL);
        run_base("nemo_copy_bounce_to_slots", a, stream,
                 {gx, uint32_t(count), 1}, 256, rp.res(table, false));
    }
}

void repack_mxfp4_down_tile32(const void* src, void* dst, int no, int ni, void* stream) {
    if (no <= 0 || ni <= 0 || (no % 32) != 0 || (ni % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_down_tile32: no and ni must be positive multiples of 32");
    }
    RepackArgs a;
    a.src = src; a.dst = dst; a.no = no; a.ni = ni;
    ResPack<2> rp;
    rp.add(src, gpu::metal::Access::R);
    rp.add(dst, gpu::metal::Access::W);
    run_base("nemo_repack_mxfp4_down_tile32", a, stream, {uint32_t(ni / 32), uint32_t(no / 32), 1}, 32, rp.res());
}

void repack_mxfp4_down_tile32_batch(const void* const* table, void* bounce, uint64_t w_off, uint64_t exp_bytes,
                                    int start_e, int count, int no, int ni, void* stream) {
    if (count <= 0) return;
    if (no <= 0 || ni <= 0 || (no % 32) != 0 || (ni % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_down_tile32_batch: bad dims");
    }
    RepackBatchArgs a;
    a.table = table; a.bounce = bounce; a.w_off = w_off; a.exp_bytes = exp_bytes;
    a.start_e = start_e; a.count = count; a.no = no; a.ni = ni;
    {
        ResPack<2> rp;
        rp.add(table, gpu::metal::Access::R);
        rp.add(bounce, gpu::metal::Access::W);
        run_base("nemo_repack_mxfp4_down_batch", a, stream,
                 {uint32_t(ni / 32), uint32_t(no / 32), uint32_t(count)}, 32, rp.res(table, true));
    }
    {
        ResPack<2> rp;
        rp.add(table, gpu::metal::Access::R);
        rp.add(bounce, gpu::metal::Access::R);
        const uint64_t n16 = (exp_bytes + 15ULL) / 16ULL;
        const uint32_t gx = uint32_t((n16 + 255ULL) / 256ULL);
        run_base("nemo_copy_bounce_to_slots", a, stream,
                 {gx, uint32_t(count), 1}, 256, rp.res(table, false));
    }
}

void repack_mxfp4_down_tile256(const void* src, void* dst, int no, int ni, void* stream) {
    if (no <= 0 || ni <= 0 || (no % 256) != 0 || (ni % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_down_tile256: no must be multiple of 256 and ni multiple of 32");
    }
    RepackArgs a;
    a.src = src; a.dst = dst; a.no = no; a.ni = ni;
    ResPack<2> rp;
    rp.add(src, gpu::metal::Access::R);
    rp.add(dst, gpu::metal::Access::W);
    run_base("nemo_repack_mxfp4_down_tile256", a, stream, {uint32_t(ni / 32), uint32_t(no / 256), 1}, 256, rp.res());
}

void repack_mxfp4_down_tile256_batch(const void* const* table, void* bounce, uint64_t w_off, uint64_t exp_bytes,
                                     int start_e, int count, int no, int ni, void* stream) {
    if (count <= 0) return;
    if (no <= 0 || ni <= 0 || (no % 256) != 0 || (ni % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_down_tile256_batch: bad dims");
    }
    RepackBatchArgs a;
    a.table = table; a.bounce = bounce; a.w_off = w_off; a.exp_bytes = exp_bytes;
    a.start_e = start_e; a.count = count; a.no = no; a.ni = ni;
    {
        ResPack<2> rp;
        rp.add(table, gpu::metal::Access::R);
        rp.add(bounce, gpu::metal::Access::W);
        run_base("nemo_repack_mxfp4_down_tile256_batch", a, stream,
                 {uint32_t(ni / 32), uint32_t(no / 256), uint32_t(count)}, 256, rp.res(table, true));
    }
    {
        ResPack<2> rp;
        rp.add(table, gpu::metal::Access::R);
        rp.add(bounce, gpu::metal::Access::R);
        const uint64_t n16 = (exp_bytes + 15ULL) / 16ULL;
        const uint32_t gx = uint32_t((n16 + 255ULL) / 256ULL);
        run_base("nemo_copy_bounce_to_slots", a, stream,
                 {gx, uint32_t(count), 1}, 256, rp.res(table, false));
    }
}

void moe_up_sqrelu_mxfp4(const void* const* table, const NemoMoeGroup* grp,
                         const float* x_in, float* mid_f32, uint32_t* nz_mask,
                         uint64_t w_off, int ni, int no, int n_groups_cap,
                         float clamp_limit, bool use_mpp, void* stream, bool up_tile16) {
    if (n_groups_cap <= 0 || ni <= 0 || no <= 0) return;
    MoeArgs a;
    a.table = table; a.grp = grp; a.x_in = x_in; a.y_out = mid_f32; a.nz_mask = nz_mask;
    a.w_off = w_off; a.ni = ni; a.no = no; a.n_groups_cap = n_groups_cap; a.clamp_limit = clamp_limit;
    ResPack<5> rp;
    rp.add(table, gpu::metal::Access::R);
    rp.add(grp, gpu::metal::Access::R);
    rp.add(x_in, gpu::metal::Access::R);
    rp.add(mid_f32, gpu::metal::Access::W);
    rp.add(nz_mask, gpu::metal::Access::W);
    const gpu::metal::Resources res = rp.res(table, true);
    if (up_tile16) {
        if (use_mpp && mpp_ready() && (ni % 32) == 0 && (no % 64) == 0) {
            run_mpp("nemo_moe_up_sqrelu_mxfp4_mpp_t16", a, stream, {uint32_t(no / 64), uint32_t(n_groups_cap), 1}, 128, res, true);
            return;
        }
        run_base("nemo_moe_up_sqrelu_mxfp4_t16", a, stream, {uint32_t((no + 31) / 32), uint32_t(n_groups_cap), 1}, 256, res, true);
        return;
    }
    const uint32_t gx = uint32_t((no + 31) / 32);
    if (use_mpp && mpp_ready() && (ni % 32) == 0 && (no % 32) == 0) {
        run_mpp("nemo_moe_up_sqrelu_mxfp4_mpp", a, stream, {gx, uint32_t(n_groups_cap), 1}, 128, res);
        return;
    }
    run_base("nemo_moe_up_sqrelu_mxfp4", a, stream, {gx, uint32_t(n_groups_cap), 1}, 256, res);
}

void moe_down_mxfp4_sparse(const void* const* table, const NemoMoeGroup* grp,
                           const float* mid_f32, const uint32_t* nz_mask, float* y_out,
                           uint64_t w_off, int ni, int no, int n_groups_cap, bool use_mpp, void* stream,
                           bool down_tile256) {
    if (n_groups_cap <= 0 || ni <= 0 || no <= 0) return;
    MoeArgs a;
    a.table = table; a.grp = grp; a.x_in = mid_f32; a.y_out = y_out; a.nz_mask = nz_mask;
    a.w_off = w_off; a.ni = ni; a.no = no; a.n_groups_cap = n_groups_cap;
    ResPack<5> rp;
    rp.add(table, gpu::metal::Access::R);
    rp.add(grp, gpu::metal::Access::R);
    rp.add(mid_f32, gpu::metal::Access::R);
    rp.add(nz_mask, gpu::metal::Access::R);
    rp.add(y_out, gpu::metal::Access::W);
    const gpu::metal::Resources res = rp.res(table, true);
    if (down_tile256 && (no % 256) == 0) {
        if (use_mpp && mpp_ready() && (ni % 32) == 0) {
            run_mpp("nemo_moe_down_mxfp4_mpp_t256", a, stream, {uint32_t(no / 64), uint32_t(n_groups_cap), 1}, 128, res, true);
            return;
        }
        run_base("nemo_moe_down_mxfp4_sparse_t256", a, stream, {uint32_t(no / 32), uint32_t(n_groups_cap), 1}, 256, res, true);
        return;
    }
    const uint32_t gx = uint32_t((no + 31) / 32);
    if (use_mpp && mpp_ready() && (ni % 32) == 0 && (no % 32) == 0) {
        run_mpp("nemo_moe_down_mxfp4_mpp", a, stream, {gx, uint32_t(n_groups_cap), 1}, 128, res);
        return;
    }
    run_base("nemo_moe_down_mxfp4_sparse", a, stream, {gx, uint32_t(n_groups_cap), 1}, 256, res);
}

void moe_combine_norm(const float* exp_out, const float* weights, const float* cpu_lat,
                      const float* norm_w, float* out_f32, void* out_h, void* out_q8,
                      int latent, int n_used, int rows, float eps, void* stream) {
    if (rows <= 0 || latent <= 0) return;
    CombineArgs a;
    a.exp_out = exp_out; a.weights = weights; a.cpu_lat = cpu_lat;
    a.norm_w = norm_w; a.out_f32 = out_f32; a.out_h = out_h; a.out_q8 = out_q8;
    a.latent = latent; a.n_used = n_used; a.rows = rows; a.eps = eps;
    ResPack<7> rp;
    rp.add(exp_out, gpu::metal::Access::R);
    rp.add(weights, gpu::metal::Access::R);
    rp.add(cpu_lat, gpu::metal::Access::R);
    rp.add(norm_w, gpu::metal::Access::R);
    rp.add(out_f32, gpu::metal::Access::W);
    rp.add(out_h, gpu::metal::Access::W);
    rp.add(out_q8, gpu::metal::Access::W);
    run_base("nemo_moe_combine_norm", a, stream, {uint32_t(rows), 1, 1}, 256, rp.res());
}

void pack_head_2bit_q8(const void* head_src, void* screen_dst, int n_in, int n_out, bool is_k8, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if ((n_in % 256) != 0 || n_in > 4096) {
        throw std::invalid_argument("pack_head_2bit_q8: n_in must be a positive multiple of 256 (<= 4096)");
    }
    HeadScreenArgs a;
    a.head = head_src;
    a.screen = screen_dst;
    a.n_in = n_in;
    a.n_out = n_out;
    a.n_tiles = (n_out + 63) / 64;
    a.is_k8 = is_k8 ? 1 : 0;
    const uint64_t total = uint64_t(n_out) * uint64_t(n_in / 64);
    const uint32_t gx = uint32_t((total + 255ULL) / 256ULL);
    ResPack<2> rp;
    rp.add(head_src, gpu::metal::Access::R);
    rp.add(screen_dst, gpu::metal::Access::W);
    run_base("nemo_pack_head_2bit_q8", a, stream, {gx, 1, 1}, 256, rp.res());
}

void head_screen_top1(const void* head_src, const void* screen, const float* x_f32,
                      void* cand_buf, void* part_buf, int32_t* tok_next_out, void* block_out,
                      int n_in, int n_out, bool is_k8, float head_scale, void* stream, int rows) {
    if (n_in <= 0 || n_out <= 0 || rows <= 0) return;
    const int n_tiles = (n_out + 63) / 64;
    const int max_b = kNemoHeadScreenMaxBatch;
    for (int r0 = 0; r0 < rows; ) {
        const int c = std::min(max_b, rows - r0);
        HeadScreenArgs a;
        a.head = head_src;
        a.screen = const_cast<void*>(screen);
        a.x = x_f32 + size_t(r0) * size_t(n_in);
        a.cand = cand_buf;
        a.part = part_buf;
        a.tok_next_out = tok_next_out ? (tok_next_out + r0) : nullptr;
        a.block_out = block_out ? (static_cast<uint8_t*>(block_out) + size_t(r0) * 8u) : nullptr;
        a.n_in = n_in;
        a.n_out = n_out;
        a.n_tiles = n_tiles;
        a.is_k8 = is_k8 ? 1 : 0;
        a.head_scale = head_scale;
        a.rows = c;
        const char* s1_fn = (c == 1) ? "nemo_head_screen_2bit"
                          : (c == 2) ? "nemo_head_screen_2bit_r2"
                          : (c == 3) ? "nemo_head_screen_2bit_r3"
                                     : "nemo_head_screen_2bit_r4";
        {
            ResPack<4> rp1;
            rp1.add(screen, gpu::metal::Access::R);
            rp1.add(a.x, gpu::metal::Access::R);
            rp1.add(cand_buf, gpu::metal::Access::W);
            rp1.add(part_buf, gpu::metal::Access::W);
            run_base(s1_fn, a, stream, {uint32_t(n_tiles), 1, 1}, 256, rp1.res());
        }
        {
            ResPack<6> rp2;
            rp2.add(head_src, gpu::metal::Access::R);
            rp2.add(a.x, gpu::metal::Access::R);
            rp2.add(cand_buf, gpu::metal::Access::R);
            rp2.add(part_buf, gpu::metal::Access::R);
            rp2.add(a.tok_next_out, gpu::metal::Access::W);
            rp2.add(a.block_out, gpu::metal::Access::W);
            run_base("nemo_head_screen_rescore", a, stream, {uint32_t(c), 1, 1}, 256, rp2.res());
        }
        r0 += c;
    }
}

}  // namespace strata::poly::nemochonk_metal
