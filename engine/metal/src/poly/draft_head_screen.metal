// metal/src/poly/draft_head_screen.metal - Apple10 Metal 4 register-direct `rw` 2-bit
// DFlash-2 draft head coarse screen + exact Q6_K rescore (raw Q6_K, TileQ6K_N8, TileQ6K_N16).
//
// Compiled lazily into its own library ("poly_draft_head_screen") ONLY when
// STRATA_POLY_DRAFT_SCREEN=1 is active (0 compile cost when OFF).
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

#define SCREEN_FMT_RAW 0
#define SCREEN_FMT_N8  1
#define SCREEN_FMT_N16 2

// Planar N=16, K=64 tile for g=32 (320 B / 1024 w = 2.50 bits/w -> 151.5625 MiB for 248320x2048).
// Matches Metal 4 matmul2d<8/16, 16, 64> `rw` lane layout (slot = q*8 + np, 100% coalesced reads).
struct TileQ2G32 {
    uint2 q[32];  // 256 B: slot = q*8 + np -> q.x = row(np), q.y = row(np+8)
    half4 s[8];   //  64 B: np -> (s_r0_g0, s_r0_g1, s_r1_g0, s_r1_g1)
};
static_assert(sizeof(TileQ2G32) == 320, "TileQ2G32 size mismatch");

struct CandPair {
    float val;
    int row;
};
static_assert(sizeof(CandPair) == 8, "CandPair size mismatch");

struct ScreenPackArgs {
    const device void* p[3];  // p[0]=head_src, p[1]=out_tiles, p[2]=vocab_dev (nullable)
    int ni;
    int src_rows;             // full row count of head_src (for bounds & TileQ6K_N8 tail layout)
    int out_rows;             // number of rows to pack
    int pad;
};
static_assert(sizeof(ScreenPackArgs) == 40, "ScreenPackArgs size mismatch");

struct ScreenConvArgs {
    const device void* p[2];  // p[0]=x_f32, p[1]=x_h
    ulong total;
};
static_assert(sizeof(ScreenConvArgs) == 24, "ScreenConvArgs size mismatch");

struct ScreenScoreArgs {
    const device void* p[4];  // p[0]=tiles, p[1]=x_h, p[2]=out_cand, p[3]=out_part (nullable)
    int ni;
    int n_rows;
    int ncols;
    int n_cands;
    float head_scale;
    int head_tgs;             // 0 = full/unsliced; >0 = 2-segment TG remapping cutoff
    int tail_tg0;             // first 64-row TG of tail segment when head_tgs > 0
    int pad0;
};
static_assert(sizeof(ScreenScoreArgs) == 64, "ScreenScoreArgs size mismatch");

struct ScreenSelectArgs {
    const device void* p[3];  // p[0]=cands, p[1]=out_idx, p[2]=out_approx (nullable)
    int n_cands;
    int k_cand;
    int ncols;
    int write_approx;
};
static_assert(sizeof(ScreenSelectArgs) == 40, "ScreenSelectArgs size mismatch");

struct ScreenRescoreArgs {
    const device void* p[5];  // p[0]=head_src, p[1]=x_f32, p[2]=cand_idx, p[3]=out_logits, p[4]=vocab_dev (nullable)
    int ni;
    int n_rows;
    int head_no_full;
    int k_cand;
    float head_scale;
    int pad;
};
static_assert(sizeof(ScreenRescoreArgs) == 64, "ScreenRescoreArgs size mismatch");

struct ScreenFinalizeTopkArgs {
    const device void* p[5];  // p[0]=cand_idx, p[1]=res_logits, p[2]=out_val, p[3]=out_tok, p[4]=vocab_dev (nullable)
    int k_cand;
    int out_k;
    int n_rows;
    int pad;
};
static_assert(sizeof(ScreenFinalizeTopkArgs) == 56, "ScreenFinalizeTopkArgs size mismatch");

struct ScreenFinalizeTop1Args {
    const device void* p[8];  // p[0]=cand_idx, p[1]=res_logits, p[2]=cand_approx, p[3]=part,
                              // p[4]=out_id (nullable), p[5]=out_logit (nullable),
                              // p[6]=out_prob (nullable), p[7]=vocab_dev (nullable)
    int k_cand;
    int n_tg64;
    int n_rows;
    int pad;
};
static_assert(sizeof(ScreenFinalizeTop1Args) == 80, "ScreenFinalizeTop1Args size mismatch");

// =========================================================================
// Exact Q6_K 32-weight group dequantizers (raw Q6_K, TileQ6K_N8, TileQ6K_N16)
// =========================================================================

static inline float screen_load_f16_u(device const uchar* p) {
    const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

static inline void screen_q6_n8_row_ptrs(device const uchar* base, int row, int no_full, int n_sb, int sb,
                                         thread device const uchar*& body_ptr,
                                         thread device const uchar*& d_ptr) {
    const int full_rows = no_full & ~7;
    if (row < full_rows) {
        const int g8 = row >> 3;
        const int tr = row & 7;
        device const uchar* tile = base + (ulong(g8) * ulong(n_sb) + ulong(sb)) * 1680ul;
        body_ptr = tile + ulong(tr) * 208ul;
        d_ptr = tile + 1664ul + ulong(tr) * 2ul;
    } else {
        const int tail = no_full - full_rows;
        const int tr = row - full_rows;
        device const uchar* tail_base = base + ulong(full_rows) * ulong(n_sb) * 210ul;
        const ulong idx = ulong(sb) * ulong(tail) + ulong(tr);
        body_ptr = tail_base + idx * 208ul;
        d_ptr = tail_base + ulong(tail) * ulong(n_sb) * 208ul + idx * 2ul;
    }
}

template <int FMT>
static inline void screen_dequant_q6k_g32(device const uchar* head, int src_row, int no_full, int n_sb, int g,
                                          thread float (&w)[32]) {
    const int sb = g >> 3;
    const int sub = g & 7;
    if constexpr (FMT == SCREEN_FMT_RAW) {
        const int hlf = sub >> 2;
        const int quad = sub & 3;
        device const uchar* blk = head + (ulong(src_row) * ulong(n_sb) + ulong(sb)) * 210ul;
        const float d = screen_load_f16_u(blk + 208u);
        device const uchar* ql = blk + hlf * 64 + ((quad & 1) ? 32 : 0);
        device const uchar* qh = blk + 128 + hlf * 32;
        device const char* sc = reinterpret_cast<device const char*>(blk + 192 + hlf * 8);
        const int lshift = (quad & 2) ? 4 : 0;
        const int hshift = 2 * quad;
        const float d0 = d * float(sc[2 * quad + 0]);
        const float d1 = d * float(sc[2 * quad + 1]);
        for (int l = 0; l < 32; ++l) {
            const int q = (int((ql[l] >> lshift) & 0xFu) | (int((qh[l] >> hshift) & 3u) << 4)) - 32;
            w[l] = (l < 16 ? d0 : d1) * float(q);
        }
    } else if constexpr (FMT == SCREEN_FMT_N8) {
        const uint hlf = uint(sub) >> 2u;
        const uint quad = uint(sub) & 3u;
        device const uchar* body_ptr = nullptr;
        device const uchar* d_ptr = nullptr;
        screen_q6_n8_row_ptrs(head, src_row, no_full, n_sb, sb, body_ptr, d_ptr);
        device const uint4* body16 = reinterpret_cast<device const uint4*>(body_ptr);
        const float d_f = float(*reinterpret_cast<device const half*>(d_ptr));
        const uint4 sc_u = body16[12];
        const uint sc_w = (sub < 2) ? sc_u.x : (sub < 4) ? sc_u.y : (sub < 6) ? sc_u.z : sc_u.w;
        const char4 sc4 = as_type<char4>(sc_w);
        const float d0 = d_f * float((sub & 1) ? sc4.z : sc4.x);
        const float d1 = d_f * float((sub & 1) ? sc4.w : sc4.y);
        const uint lshift = (quad & 2u) ? 4u : 0u;
        const uint hshift = 2u * quad;
#pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            const uint4 ql_u = body16[hlf * 4u + q];
            const uint4 qh_u = body16[8u + q];
            const uint qla = (quad & 1u) ? ql_u.z : ql_u.x;
            const uint qlb = (quad & 1u) ? ql_u.w : ql_u.y;
            const uint qha = (hlf == 0u) ? qh_u.x : qh_u.z;
            const uint qhb = (hlf == 0u) ? qh_u.y : qh_u.w;
            const uint qa = ((qla >> lshift) & 0x0F0F0F0Fu) | (((qha >> hshift) & 0x03030303u) << 4u);
            const uint qb = ((qlb >> lshift) & 0x0F0F0F0Fu) | (((qhb >> hshift) & 0x03030303u) << 4u);
            const float4 wa = (float4(as_type<uchar4>(qa)) - 32.0f) * d0;
            const float4 wb = (float4(as_type<uchar4>(qb)) - 32.0f) * d1;
            const uint off = 4u * q;
            w[off + 0u] = wa.x; w[off + 1u] = wa.y; w[off + 2u] = wa.z; w[off + 3u] = wa.w;
            w[16u + off + 0u] = wb.x; w[16u + off + 1u] = wb.y; w[16u + off + 2u] = wb.z; w[16u + off + 3u] = wb.w;
        }
    } else {
        // SCREEN_FMT_N16: 16-row superblock tiles (210 uint4 / tile).
        const uint tile_g = uint(src_row) >> 4u;
        const uint r16 = uint(src_row) & 15u;
        const uint np = r16 & 7u;
        const uint side = r16 >> 3u;
        const uint ch = uint(sub) >> 1u;
        const uint hi32 = uint(sub) & 1u;
        const uint h6 = ch >> 1u;
        device const uint4* tile = reinterpret_cast<device const uint4*>(head)
                                 + (ulong(tile_g) * ulong(n_sb) + ulong(sb)) * 210ul;
        const uint4 sc_u = tile[r16];
        const uint sc_w = (ch == 0u) ? sc_u.x : (ch == 1u) ? sc_u.y : (ch == 2u) ? sc_u.z : sc_u.w;
        const char4 sc4 = as_type<char4>(sc_w);
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
        const float d_f = float((side == 0u) ? dp.x : dp.y);
        const float d0 = d_f * float(hi32 ? sc4.z : sc4.x);
        const float d1 = d_f * float(hi32 ? sc4.w : sc4.y);
        const uint lshift = hi32 ? 4u : 0u;
        const uint hshift = 2u * ((ch & 1u) * 2u + hi32);
#pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            const uint slot = q * 8u + np;
            const uint4 qlu = tile[82u + 32u * ch + slot];
            const uint4 qhu = tile[18u + 32u * h6 + slot];
            const uint qla = (side == 0u) ? qlu.x : qlu.z;
            const uint qlb = (side == 0u) ? qlu.y : qlu.w;
            const uint qha = (side == 0u) ? qhu.x : qhu.z;
            const uint qhb = (side == 0u) ? qhu.y : qhu.w;
            const uint qa = ((qla >> lshift) & 0x0F0F0F0Fu) | (((qha >> hshift) & 0x03030303u) << 4u);
            const uint qb = ((qlb >> lshift) & 0x0F0F0F0Fu) | (((qhb >> hshift) & 0x03030303u) << 4u);
            const float4 wa = (float4(as_type<uchar4>(qa)) - 32.0f) * d0;
            const float4 wb = (float4(as_type<uchar4>(qb)) - 32.0f) * d1;
            const uint off = 4u * q;
            w[off + 0u] = wa.x; w[off + 1u] = wa.y; w[off + 2u] = wa.z; w[off + 3u] = wa.w;
            w[16u + off + 0u] = wb.x; w[16u + off + 1u] = wb.y; w[16u + off + 2u] = wb.z; w[16u + off + 3u] = wb.w;
        }
    }
}

// =========================================================================
// Stage 0: 2-Bit Table Packing (one-time startup kernel; raw / N8 / N16)
// =========================================================================

static inline int screen_px_level(float w, float sh) {
    if (!(sh > 0.0f)) return 0;
    return clamp(int(floor(w / sh + 2.0f)), 0, 3);
}

static inline half screen_fit_scale_q2_32(thread const float (&w)[32]) {
    float amax = 0.0f;
    for (int l = 0; l < 32; ++l) amax = max(amax, fabs(w[l]));
    half hs = half(0.0h);
    if (amax > 1e-7f && isfinite(amax)) {
        float best_s = amax / 1.5f;
        float best_e = INFINITY;
        for (int it = 0; it < 6; ++it) {
            const float s = (amax / 1.5f) * (1.0f - 0.1f * float(it));
            const float sh_t = float(half(s));
            if (!(sh_t > 0.0f)) continue;
            float e = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float r = (float(screen_px_level(w[l], sh_t)) - 1.5f) * sh_t - w[l];
                e += r * r;
            }
            if (e < best_e) {
                best_e = e;
                best_s = s;
            }
        }
        hs = half(best_s);
        const float sh = float(hs);
        if (sh > 0.0f) {
            float ww = 0.0f, wr = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float r = (float(screen_px_level(w[l], sh)) - 1.5f) * sh;
                ww += w[l] * w[l];
                wr += w[l] * r;
            }
            if (wr > 0.0f) {
                const float ratio = ww / wr;
                if (isfinite(ratio) && ratio > 0.0f) {
                    hs = half(min(sh * sqrt(ratio), 65504.0f));
                }
            }
        }
    }
    return hs;
}

template <int FMT>
kernel void poly_screen_pack_q2_g32_t(constant ScreenPackArgs& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint tile_g = tg.x;
    const uint k64 = tg.y;
    const uint n_k64 = uint(a.ni >> 6);
    const int n_sb = a.ni >> 8;
    device const uchar* head = static_cast<device const uchar*>(a.p[0]);
    device TileQ2G32* out_tiles = static_cast<device TileQ2G32*>(const_cast<device void*>(a.p[1]));
    device const int* vocab_dev = static_cast<device const int*>(a.p[2]);

    threadgroup uchar lv[16][64];
    threadgroup half sc0[16];
    threadgroup half sc1[16];

    if (tid < 16u) {
        const uint row = tile_g * 16u + tid;
        bool valid_row = (int(row) < a.out_rows);
        int src_row = 0;
        if (valid_row) {
            src_row = (vocab_dev != nullptr) ? vocab_dev[row] : int(row);
            if (src_row < 0 || src_row >= a.src_rows) valid_row = false;
        }
        if (valid_row) {
            float w0[32], w1[32];
            screen_dequant_q6k_g32<FMT>(head, src_row, a.src_rows, n_sb, int(k64 * 2u), w0);
            screen_dequant_q6k_g32<FMT>(head, src_row, a.src_rows, n_sb, int(k64 * 2u + 1u), w1);
            const half s0 = screen_fit_scale_q2_32(w0);
            const half s1 = screen_fit_scale_q2_32(w1);
            sc0[tid] = s0;
            sc1[tid] = s1;
            const float fs0 = float(s0);
            const float fs1 = float(s1);
            for (int l = 0; l < 32; ++l) {
                lv[tid][l]      = uchar(screen_px_level(w0[l], fs0));
                lv[tid][32 + l] = uchar(screen_px_level(w1[l], fs1));
            }
        } else {
            sc0[tid] = half(0.0h);
            sc1[tid] = half(0.0h);
            for (int l = 0; l < 64; ++l) lv[tid][l] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // tid = slot = q*8 + np (q in 0..3, np in 0..7)
    const uint q = tid >> 3u;
    const uint np = tid & 7u;
    uint word0 = 0u, word1 = 0u;
    for (uint b = 0u; b < 4u; ++b) {
        const uint kbase = q * 4u + b;
        const uint b0 = uint(lv[np][kbase])
                      | (uint(lv[np][kbase + 16u]) << 2u)
                      | (uint(lv[np][kbase + 32u]) << 4u)
                      | (uint(lv[np][kbase + 48u]) << 6u);
        const uint b1 = uint(lv[np + 8u][kbase])
                      | (uint(lv[np + 8u][kbase + 16u]) << 2u)
                      | (uint(lv[np + 8u][kbase + 32u]) << 4u)
                      | (uint(lv[np + 8u][kbase + 48u]) << 6u);
        word0 |= (b0 << (b * 8u));
        word1 |= (b1 << (b * 8u));
    }
    device TileQ2G32& dst = out_tiles[ulong(tile_g) * ulong(n_k64) + ulong(k64)];
    dst.q[tid] = uint2(word0, word1);
    if (q == 0u) {
        dst.s[np] = half4(sc0[np], sc1[np], sc0[np + 8u], sc1[np + 8u]);
    }
}

template [[host_name("poly_screen_pack_q2_g32_raw")]] kernel decltype(poly_screen_pack_q2_g32_t<SCREEN_FMT_RAW>) poly_screen_pack_q2_g32_t<SCREEN_FMT_RAW>;
template [[host_name("poly_screen_pack_q2_g32_n8")]]  kernel decltype(poly_screen_pack_q2_g32_t<SCREEN_FMT_N8>)  poly_screen_pack_q2_g32_t<SCREEN_FMT_N8>;
template [[host_name("poly_screen_pack_q2_g32_n16")]] kernel decltype(poly_screen_pack_q2_g32_t<SCREEN_FMT_N16>) poly_screen_pack_q2_g32_t<SCREEN_FMT_N16>;

// =========================================================================
// Helper: FP32 -> FP16 activation conversion into pre-allocated scratch
// =========================================================================

kernel void poly_screen_f32_to_half(constant ScreenConvArgs& a [[buffer(0)]],
                                    uint gid [[thread_position_in_grid]]) {
    const ulong total = a.total;
    if ((total & 3ul) == 0ul) {
        const ulong n4 = total >> 2;
        if (ulong(gid) >= n4) return;
        const float4 v = static_cast<device const float4*>(a.p[0])[gid];
        static_cast<device half4*>(const_cast<device void*>(a.p[1]))[gid] = half4(clamp(v, -65504.0f, 65504.0f));
    } else {
        if (ulong(gid) >= total) return;
        const float v = static_cast<device const float*>(a.p[0])[gid];
        static_cast<device half*>(const_cast<device void*>(a.p[1]))[gid] = half(clamp(v, -65504.0f, 65504.0f));
    }
}

// =========================================================================
// Stage 1: Register-Direct `rw` Metal 4 NAX 2-Bit Screening (TM=8 / TM=16)
//   - 0 LUT, 0 weight TGSM, 0 inner-loop barrier, 1-tile software prefetch
//   - 4 SGs/TG = 64 rows/TG -> deterministic Top-4 per 64 rows
//   - Runtime PLANAR_CHECK_LANE_PAIR_N8 check with exact scalar fallback
// =========================================================================

#if __METAL_VERSION__ >= 400

#define SCREEN_PLANAR_RW_STORE(W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    rw[ 0] = (W0A).x; rw[ 1] = (W0A).y; rw[ 2] = (W0A).z; rw[ 3] = (W0A).w; \
    rw[ 4] = (W1A).x; rw[ 5] = (W1A).y; rw[ 6] = (W1A).z; rw[ 7] = (W1A).w; \
    rw[ 8] = (W0B).x; rw[ 9] = (W0B).y; rw[10] = (W0B).z; rw[11] = (W0B).w; \
    rw[12] = (W1B).x; rw[13] = (W1B).y; rw[14] = (W1B).z; rw[15] = (W1B).w; \
    rw[16] = (W0C).x; rw[17] = (W0C).y; rw[18] = (W0C).z; rw[19] = (W0C).w; \
    rw[20] = (W1C).x; rw[21] = (W1C).y; rw[22] = (W1C).z; rw[23] = (W1C).w; \
    rw[24] = (W0D).x; rw[25] = (W0D).y; rw[26] = (W0D).z; rw[27] = (W0D).w; \
    rw[28] = (W1D).x; rw[29] = (W1D).y; rw[30] = (W1D).z; rw[31] = (W1D).w;

#define PLANAR_CHECK_LANE_PAIR_N8(LANE_OK_VAR) \
    bool LANE_OK_VAR = (rw.get_capacity() == 32); \
    if (LANE_OK_VAR) { \
        for (uint16_t _g = 0; _g < 8 && LANE_OK_VAR; ++_g) { \
            const auto _b = rw.get_multidimensional_index(uint16_t(_g * 4)); \
            LANE_OK_VAR = ((_b[0] & 3) == 0); \
            for (uint16_t _s = 1; _s < 4 && LANE_OK_VAR; ++_s) { \
                const auto _e = rw.get_multidimensional_index(uint16_t(_g * 4 + _s)); \
                LANE_OK_VAR = (_e[0] == _b[0] + int(_s)) && (_e[1] == _b[1]); \
            } \
        } \
    } \
    if (LANE_OK_VAR) { \
        const auto _i0 = rw.get_multidimensional_index(uint16_t(0)); \
        const auto _i1 = rw.get_multidimensional_index(uint16_t(4)); \
        const auto _i2 = rw.get_multidimensional_index(uint16_t(8)); \
        const auto _i3 = rw.get_multidimensional_index(uint16_t(12)); \
        const auto _i4 = rw.get_multidimensional_index(uint16_t(16)); \
        const auto _i5 = rw.get_multidimensional_index(uint16_t(20)); \
        const auto _i6 = rw.get_multidimensional_index(uint16_t(24)); \
        const auto _i7 = rw.get_multidimensional_index(uint16_t(28)); \
        LANE_OK_VAR = (_i0[0] < 16) && (_i1[0] == _i0[0]) && (_i0[1] < 8) && (_i1[1] == _i0[1] + 8) && \
                      (_i2[0] == _i0[0] + 16 && _i2[1] == _i0[1]) && \
                      (_i4[0] == _i0[0] + 32 && _i4[1] == _i0[1]) && \
                      (_i6[0] == _i0[0] + 48 && _i6[1] == _i0[1]) && \
                      (_i3[0] == _i1[0] + 16 && _i3[1] == _i1[1]) && \
                      (_i5[0] == _i1[0] + 32 && _i5[1] == _i1[1]) && \
                      (_i7[0] == _i1[0] + 48 && _i7[1] == _i1[1]); \
    }

static inline half screen_decode_q2_scalar(device const TileQ2G32& tile, uint kk, uint nn) {
    const uint np = nn & 7u;
    const uint side = nn >> 3u;
    const uint k16 = kk & 15u;
    const uint q = k16 >> 2u;
    const uint b = k16 & 3u;
    const uint seg = kk >> 4u;
    const uint2 qv = tile.q[q * 8u + np];
    const uint word = (side == 0u) ? qv.x : qv.y;
    const uint byte_v = (word >> (b * 8u)) & 0xFFu;
    const uint lv = (byte_v >> (seg * 2u)) & 3u;
    const half4 hs = tile.s[np];
    const half sc = (side == 0u) ? ((kk < 32u) ? hs.x : hs.y) : ((kk < 32u) ? hs.z : hs.w);
    return fma(half(lv), sc, half(-1.5h) * sc);
}

template <int TM, bool WRITE_PART>
kernel void poly_screen_rw_nax_g32_t(constant ScreenScoreArgs& a [[buffer(0)]],
                                     uint tg_x [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint mapped_tg = (a.head_tgs > 0 && int(tg_x) >= a.head_tgs)
                           ? (uint(a.tail_tg0) + (tg_x - uint(a.head_tgs)))
                           : tg_x;
    const uint tile_g = mapped_tg * 4u + uint(sg);
    const uint n_t16 = uint((a.n_rows + 15) / 16);
    const uint n_k64 = uint(a.ni >> 6);

    device const TileQ2G32* tiles = static_cast<device const TileQ2G32*>(a.p[0]);
    device half* x_h = static_cast<device half*>(const_cast<device void*>(a.p[1]));
    device CandPair* out_cand = static_cast<device CandPair*>(const_cast<device void*>(a.p[2]));
    device float2* out_part = static_cast<device float2*>(const_cast<device void*>(a.p[3]));

    // Only 2 KiB TGSM for TM=8 (4 KiB for TM=16); zero weight TGSM.
    threadgroup float s_out[4][TM * 16];

    if (tile_g < n_t16) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(x_h, dextents<int32_t, 2>(a.ni, a.ncols));
        constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto mA0 = tX.slice(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<
            __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
            __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        device const TileQ2G32* tp = tiles + ulong(tile_g) * ulong(n_k64);
        PLANAR_CHECK_LANE_PAIR_N8(_lane_ok)
        if (simd_all(_lane_ok)) {
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const uint q = uint(ix0[0]) >> 2u;
            const uint np = uint(ix0[1]);
            const uint slot = q * 8u + np;
            uint2 q_cur = tp[0].q[slot];
            half4 s_cur = tp[0].s[np];
            const uint k_last = n_k64 - 1u;
            for (uint k = 0u; k < n_k64; ++k) {
                const uint k_nxt = min(k + 1u, k_last);
                const uint2 q_nxt = tp[k_nxt].q[slot];
                const half4 s_nxt = tp[k_nxt].s[np];
                const half4 s0a = half4(s_cur.x), b0a = half4(-1.5h * s_cur.x);
                const half4 s0b = half4(s_cur.y), b0b = half4(-1.5h * s_cur.y);
                const half4 s1a = half4(s_cur.z), b1a = half4(-1.5h * s_cur.z);
                const half4 s1b = half4(s_cur.w), b1b = half4(-1.5h * s_cur.w);
                const half4 w0a = fma(half4(as_type<uchar4>( q_cur.x        & 0x03030303u)), s0a, b0a);
                const half4 w0b = fma(half4(as_type<uchar4>((q_cur.x >> 2u) & 0x03030303u)), s0a, b0a);
                const half4 w0c = fma(half4(as_type<uchar4>((q_cur.x >> 4u) & 0x03030303u)), s0b, b0b);
                const half4 w0d = fma(half4(as_type<uchar4>((q_cur.x >> 6u) & 0x03030303u)), s0b, b0b);
                const half4 w1a = fma(half4(as_type<uchar4>( q_cur.y        & 0x03030303u)), s1a, b1a);
                const half4 w1b = fma(half4(as_type<uchar4>((q_cur.y >> 2u) & 0x03030303u)), s1a, b1a);
                const half4 w1c = fma(half4(as_type<uchar4>((q_cur.y >> 4u) & 0x03030303u)), s1b, b1b);
                const half4 w1d = fma(half4(as_type<uchar4>((q_cur.y >> 6u) & 0x03030303u)), s1b, b1b);
                SCREEN_PLANAR_RW_STORE(w0a, w0b, w0c, w0d, w1a, w1b, w1c, w1d)
                auto mA = tX.slice(int(k * 64u), 0);
                op.run(mA, rw, acc);
                q_cur = q_nxt;
                s_cur = s_nxt;
            }
        } else {
            // Safe scalar fallback if a future GPU changes cooperative tensor `rw` lane layout.
            for (uint k = 0u; k < n_k64; ++k) {
                for (uint16_t e = 0u; e < rw.get_capacity(); ++e) {
                    if (rw.is_valid_element(e)) {
                        const auto ix = rw.get_multidimensional_index(e);
                        rw[e] = screen_decode_q2_scalar(tp[k], uint(ix[0]), uint(ix[1]));
                    }
                }
                auto mA = tX.slice(int(k * 64u), 0);
                op.run(mA, rw, acc);
            }
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(s_out[sg], dextents<int32_t, 2>(16, TM));
        acc.store(tO);
    } else {
        const float init_v = WRITE_PART ? -INFINITY : -3.402823466e+38f;
        for (uint i = uint(lane); i < uint(TM * 16); i += 32u) s_out[sg][i] = init_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_tg = uint((a.n_rows + 63) / 64);
    if (mapped_tg >= n_tg || int(tg_x * 4u) >= a.n_cands) return;
    const uint base_row = mapped_tg * 64u;
    constexpr float kNegFloor = -3.402823466e+38f;

    for (uint c = uint(sg); c < uint(a.ncols); c += 4u) {
        const uint rA = uint(lane);
        const uint rB = uint(lane) + 32u;
        bool actA = (int(base_row + rA) < a.n_rows);
        bool actB = (int(base_row + rB) < a.n_rows);
        float vA = actA ? (s_out[rA >> 4][c * 16u + (rA & 15u)] * a.head_scale) : (WRITE_PART ? -INFINITY : kNegFloor);
        float vB = actB ? (s_out[rB >> 4][c * 16u + (rB & 15u)] * a.head_scale) : (WRITE_PART ? -INFINITY : kNegFloor);

        if constexpr (WRITE_PART) {
            if (!isfinite(vA)) { actA = false; vA = -INFINITY; }
            if (!isfinite(vB)) { actB = false; vB = -INFINITY; }
            if (c == 0u && out_part != nullptr) {
                const float m_tg = simd_max(max(vA, vB));
                if (m_tg > -INFINITY) {
                    const float eA = actA ? exp(vA - m_tg) : 0.0f;
                    const float eB = actB ? exp(vB - m_tg) : 0.0f;
                    const float esum = simd_sum(eA + eB);
                    if (lane == 0u) out_part[tg_x] = float2(m_tg, esum);
                } else {
                    if (lane == 0u) out_part[tg_x] = float2(-INFINITY, 0.0f);
                }
            }
        }

        // Deterministic 4-pass Top-4 over 64 rows (smaller row index wins ties; -1 sentinel when exhausted).
        for (int k = 0; k < 4; ++k) {
            const uint any_act = uint(simd_vote::vote_t(simd_ballot(actA || actB)));
            if (any_act == 0u) {
                if (lane == 0u) {
                    out_cand[ulong(c) * ulong(a.n_cands) + ulong(tg_x * 4u + uint(k))] = { kNegFloor, -1 };
                }
                continue;
            }
            const float curA = actA ? vA : kNegFloor;
            const float curB = actB ? vB : kNegFloor;
            const float mv = simd_max(max(curA, curB));
            const uint maskA = uint(simd_vote::vote_t(simd_ballot(actA && vA == mv)));
            const bool pickA = (maskA != 0u);
            const uint mask = pickA ? maskA : uint(simd_vote::vote_t(simd_ballot(actB && vB == mv)));
            if (mask == 0u) {
                if (lane == 0u) {
                    out_cand[ulong(c) * ulong(a.n_cands) + ulong(tg_x * 4u + uint(k))] = { kNegFloor, -1 };
                }
                continue;
            }
            const uint wlane = ctz(mask);
            if (lane == wlane) {
                if (pickA) { actA = false; vA = kNegFloor; }
                else       { actB = false; vB = kNegFloor; }
                const int win_row = int(base_row + (pickA ? rA : rB));
                out_cand[ulong(c) * ulong(a.n_cands) + ulong(tg_x * 4u + uint(k))] = { mv, win_row };
            }
        }
    }
}

template [[host_name("poly_screen_rw_nax_g32_m8")]]   kernel decltype(poly_screen_rw_nax_g32_t<8,  false>) poly_screen_rw_nax_g32_t<8,  false>;
template [[host_name("poly_screen_rw_nax_g32_m16")]]  kernel decltype(poly_screen_rw_nax_g32_t<16, false>) poly_screen_rw_nax_g32_t<16, false>;
template [[host_name("poly_screen_rw_nax_g32_top1")]] kernel decltype(poly_screen_rw_nax_g32_t<8,  true>)  poly_screen_rw_nax_g32_t<8,  true>;

#endif  // __METAL_VERSION__ >= 400

// =========================================================================
// Stage 1.5: 1-TG 256-Thread 4-Pass Radix Histogram Top-K (deterministic)
// =========================================================================

static inline uint screen_float_to_ord(float f) {
    f = (f == 0.0f) ? 0.0f : f;
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void poly_screen_select_topk_cand(constant ScreenSelectArgs& a [[buffer(0)]],
                                         uint col [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    device const CandPair* src = static_cast<device const CandPair*>(a.p[0]) + ulong(col) * ulong(a.n_cands);
    device int* dst = static_cast<device int*>(const_cast<device void*>(a.p[1])) + ulong(col) * ulong(a.k_cand);
    device float* dst_approx = (a.write_approx != 0 && a.p[2] != nullptr)
                                   ? (static_cast<device float*>(const_cast<device void*>(a.p[2])) + ulong(col) * ulong(a.k_cand))
                                   : nullptr;

    const int N = a.n_cands;
    const int K = a.k_cand;

    for (int i = int(tid); i < K; i += 256) {
        dst[i] = -1;
        if (dst_approx != nullptr) dst_approx[i] = -INFINITY;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint s_sg[8];
    threadgroup uint s_valid_cnt, s_pref, s_gt_cnt;

    uint local_valid = 0u;
    for (int i = int(tid); i < N; i += 256) {
        const CandPair c = src[i];
        if (c.row >= 0 && c.val > -INFINITY && isfinite(c.val)) ++local_valid;
    }
    local_valid = simd_sum(local_valid);
    if (lane == 0u) s_sg[sg] = local_valid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tot = 0u;
        for (uint s = 0u; s < 8u; ++s) tot += s_sg[s];
        s_valid_cnt = tot;
        s_pref = 0u;
        s_gt_cnt = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint valid_cnt = s_valid_cnt;
    if (valid_cnt == 0u) return;

    // Fast path: all valid candidates fit in K -> emit deterministically in ascending index order.
    if (valid_cnt <= uint(K)) {
        uint written = 0u;
        for (int b = 0; b < N; b += 256) {
            const int idx = b + int(tid);
            CandPair c = { -INFINITY, -1 };
            bool hit = false;
            if (idx < N) {
                c = src[idx];
                hit = (c.row >= 0 && c.val > -INFINITY && isfinite(c.val));
            }
            const uint u = hit ? 1u : 0u;
            const uint sg_ex = simd_prefix_exclusive_sum(u);
            const uint sg_tot = simd_sum(u);
            if (lane == 0u) s_sg[sg] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_base = 0u;
            for (uint s = 0u; s < uint(sg); ++s) sg_base += s_sg[s];
            uint blk_tot = sg_base;
            for (uint s = uint(sg); s < 8u; ++s) blk_tot += s_sg[s];
            if (hit) {
                const uint pos = written + sg_base + sg_ex;
                if (int(pos) < K) {
                    dst[pos] = c.row;
                    if (dst_approx != nullptr) dst_approx[pos] = c.val;
                }
            }
            written += blk_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // 4-pass MSB-first radix histogram over valid finite candidates.
    for (int pass = 0; pass < 4; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shift = uint(24 - pass * 8);
        const uint mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        const uint pref = s_pref;
        for (int i = int(tid); i < N; i += 256) {
            const CandPair c = src[i];
            if (c.row >= 0 && c.val > -INFINITY && isfinite(c.val)) {
                const uint ord = screen_float_to_ord(c.val);
                if ((ord & mask) == pref) {
                    const uint b = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = s_gt_cnt;
            uint chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + cnt >= uint(K)) {
                    chosen = uint(b);
                    break;
                }
                acc += cnt;
            }
            s_gt_cnt = acc;
            s_pref = pref | (chosen << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = s_pref;
    uint written = 0u;

    // Pass A: strictly greater than threshold (< K items) in deterministic ascending index order.
    for (int b = 0; b < N; b += 256) {
        const int idx = b + int(tid);
        CandPair c = { -INFINITY, -1 };
        bool hit = false;
        if (idx < N) {
            c = src[idx];
            if (c.row >= 0 && c.val > -INFINITY && isfinite(c.val)) {
                hit = (screen_float_to_ord(c.val) > thresh);
            }
        }
        const uint u = hit ? 1u : 0u;
        const uint sg_ex = simd_prefix_exclusive_sum(u);
        const uint sg_tot = simd_sum(u);
        if (lane == 0u) s_sg[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < uint(sg); ++s) sg_base += s_sg[s];
        uint blk_tot = sg_base;
        for (uint s = uint(sg); s < 8u; ++s) blk_tot += s_sg[s];
        if (hit) {
            const uint pos = written + sg_base + sg_ex;
            if (int(pos) < K) {
                dst[pos] = c.row;
                if (dst_approx != nullptr) dst_approx[pos] = c.val;
            }
        }
        written += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass B: ties equal to threshold in deterministic ascending index order (stops as soon as K reached).
    for (int b = 0; b < N && written < uint(K); b += 256) {
        const int idx = b + int(tid);
        CandPair c = { -INFINITY, -1 };
        bool hit = false;
        if (idx < N) {
            c = src[idx];
            if (c.row >= 0 && c.val > -INFINITY && isfinite(c.val)) {
                hit = (screen_float_to_ord(c.val) == thresh);
            }
        }
        const uint u = hit ? 1u : 0u;
        const uint sg_ex = simd_prefix_exclusive_sum(u);
        const uint sg_tot = simd_sum(u);
        if (lane == 0u) s_sg[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < uint(sg); ++s) sg_base += s_sg[s];
        uint blk_tot = sg_base;
        for (uint s = uint(sg); s < 8u; ++s) blk_tot += s_sg[s];
        if (hit) {
            const uint pos = written + sg_base + sg_ex;
            if (int(pos) < K) {
                dst[pos] = c.row;
                if (dst_approx != nullptr) dst_approx[pos] = c.val;
            }
        }
        written += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// Stage 2: Exact FP32 Q6_K Rescore on K_cand rows (raw / N8 / N16)
//   Grid: {k_cand, ncols, 1}, Threads: 64 (2 SGs)
// =========================================================================

template <int FMT>
kernel void poly_screen_rescore_q6k_t(constant ScreenRescoreArgs& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint c_idx = tg.x;
    const uint col = tg.y;
    device const uchar* head = static_cast<device const uchar*>(a.p[0]);
    device const float* x_f32 = static_cast<device const float*>(a.p[1]);
    device const int* cand_idx = static_cast<device const int*>(a.p[2]);
    device float* out_logits = static_cast<device float*>(const_cast<device void*>(a.p[3]));
    device const int* vocab_dev = static_cast<device const int*>(a.p[4]);

    const ulong out_pos = ulong(col) * ulong(a.k_cand) + ulong(c_idx);
    const int row = cand_idx[out_pos];
    if (row < 0 || row >= a.n_rows) {
        if (tid == 0u) out_logits[out_pos] = -INFINITY;
        return;
    }
    const int src_row = (vocab_dev != nullptr) ? vocab_dev[row] : row;
    if (src_row < 0 || ((FMT != SCREEN_FMT_RAW || vocab_dev == nullptr) && src_row >= a.head_no_full)) {
        if (tid == 0u) out_logits[out_pos] = -INFINITY;
        return;
    }

    device const float* xr = x_f32 + ulong(col) * ulong(a.ni);
    const uint n_g32 = uint(a.ni >> 5);
    const int n_sb = a.ni >> 8;

    float acc = 0.0f;
    for (uint g = tid; g < n_g32; g += 64u) {
        float w[32];
        screen_dequant_q6k_g32<FMT>(head, src_row, a.head_no_full, n_sb, int(g), w);
        device const float* xg = xr + ulong(g) * 32ul;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint l = 0u; l < 16u; ++l) {
            s0 = fma(w[l], xg[l], s0);
            s1 = fma(w[l + 16u], xg[l + 16u], s1);
        }
        acc += (s0 + s1);
    }

    acc = simd_sum(acc);
    threadgroup float sm[2];
    if ((tid & 31u) == 0u) sm[tid >> 5u] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float val = (sm[0] + sm[1]) * a.head_scale;
        out_logits[out_pos] = isfinite(val) ? val : -INFINITY;
    }
}

template [[host_name("poly_screen_rescore_q6k_raw")]] kernel decltype(poly_screen_rescore_q6k_t<SCREEN_FMT_RAW>) poly_screen_rescore_q6k_t<SCREEN_FMT_RAW>;
template [[host_name("poly_screen_rescore_q6k_n8")]]  kernel decltype(poly_screen_rescore_q6k_t<SCREEN_FMT_N8>)  poly_screen_rescore_q6k_t<SCREEN_FMT_N8>;
template [[host_name("poly_screen_rescore_q6k_n16")]] kernel decltype(poly_screen_rescore_q6k_t<SCREEN_FMT_N16>) poly_screen_rescore_q6k_t<SCREEN_FMT_N16>;

// =========================================================================
// Stage 3a: Exact Top-K Finalize (descending; smaller row index tie-break)
//   Grid: {ncols, 1, 1}, Threads: 128 (= kScreenTopCand)
// =========================================================================

kernel void poly_screen_finalize_topk(constant ScreenFinalizeTopkArgs& a [[buffer(0)]],
                                      uint col [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    device const int* cand_idx = static_cast<device const int*>(a.p[0]) + ulong(col) * ulong(a.k_cand);
    device const float* res_logits = static_cast<device const float*>(a.p[1]) + ulong(col) * ulong(a.k_cand);
    device float* out_val = static_cast<device float*>(const_cast<device void*>(a.p[2])) + ulong(col) * ulong(a.out_k);
    device int* out_tok = static_cast<device int*>(const_cast<device void*>(a.p[3])) + ulong(col) * ulong(a.out_k);
    device const int* vocab_dev = static_cast<device const int*>(a.p[4]);

    threadgroup float s_val[128];
    threadgroup int s_row[128];
    threadgroup uint s_sg[4];

    const int K_CAND = a.k_cand;
    bool valid = false;
    float my_v = -INFINITY;
    int my_r = -1;
    if (int(tid) < K_CAND) {
        my_r = cand_idx[tid];
        my_v = res_logits[tid];
        if (my_r >= 0 && my_r < a.n_rows && my_v > -INFINITY && isfinite(my_v)) {
            valid = true;
        } else {
            my_r = -1;
            my_v = -INFINITY;
        }
    }
    s_val[tid] = my_v;
    s_row[tid] = my_r;
    const uint sg_vcnt = simd_sum(valid ? 1u : 0u);
    if (lane == 0u) s_sg[sg] = sg_vcnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int valid_cnt = int(s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]);

    if (valid) {
        int rank = 0;
        for (int j = 0; j < K_CAND; ++j) {
            const int rj = s_row[j];
            if (rj >= 0) {
                const float vj = s_val[j];
                if (vj > my_v || (vj == my_v && rj < my_r)) ++rank;
            }
        }
        if (rank < a.out_k) {
            out_val[rank] = my_v;
            out_tok[rank] = (vocab_dev != nullptr) ? vocab_dev[my_r] : my_r;
        }
    }

    if (valid_cnt == 0 && a.out_k == 1) {
        if (tid == 0u) {
            out_val[0] = -INFINITY;
            out_tok[0] = (vocab_dev != nullptr) ? vocab_dev[0] : 0;
        }
    } else {
        for (int j = valid_cnt + int(tid); j < a.out_k; j += 128) {
            out_val[j] = -INFINITY;
            out_tok[j] = -1;
        }
    }
}

// =========================================================================
// Stage 3b: Exact Single-Column Top-1 + Full-Vocab Softmax Probability
//   Grid: {1, 1, 1}, Threads: 256
// =========================================================================

kernel void poly_screen_finalize_top1(constant ScreenFinalizeTop1Args& a [[buffer(0)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    device const int* cand_idx = static_cast<device const int*>(a.p[0]);
    device const float* res_logits = static_cast<device const float*>(a.p[1]);
    device const float* cand_approx = static_cast<device const float*>(a.p[2]);
    device const float2* part = static_cast<device const float2*>(a.p[3]);
    device int* out_id = static_cast<device int*>(const_cast<device void*>(a.p[4]));
    device float* out_logit = static_cast<device float*>(const_cast<device void*>(a.p[5]));
    device float* out_prob = static_cast<device float*>(const_cast<device void*>(a.p[6]));
    device const int* vocab_dev = static_cast<device const int*>(a.p[7]);

    threadgroup float s_bv[8];
    threadgroup int s_bi[8];
    threadgroup float s_sum[8];
    threadgroup float s_mref;

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (int(tid) < a.k_cand) {
        const int r = cand_idx[tid];
        const float v = res_logits[tid];
        if (r >= 0 && r < a.n_rows && v > -INFINITY && isfinite(v)) {
            bv = v;
            bi = r;
        }
    }

    for (ushort o = 16u; o > 0u; o >>= 1u) {
        const float ov = simd_shuffle_xor(bv, o);
        const int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_bv[sg] = bv;
        s_bi[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        for (uint s = 0u; s < 8u; ++s) {
            if (s_bv[s] > best_v || (s_bv[s] == best_v && s_bi[s] < best_i)) {
                best_v = s_bv[s];
                best_i = s_bi[s];
            }
        }
        s_bv[0] = best_v;
        s_bi[0] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float best_v = s_bv[0];
    const int best_i = s_bi[0];

    if (!(best_v > -INFINITY) || best_i == 0x7fffffff) {
        if (tid == 0u) {
            if (out_id != nullptr) *out_id = (vocab_dev != nullptr) ? vocab_dev[0] : 0;
            if (out_logit != nullptr) *out_logit = -INFINITY;
            if (out_prob != nullptr) *out_prob = 1.0f;
        }
        return;
    }

    if (out_prob == nullptr) {
        if (tid == 0u) {
            if (out_id != nullptr) *out_id = (vocab_dev != nullptr) ? vocab_dev[best_i] : best_i;
            if (out_logit != nullptr) *out_logit = best_v;
        }
        return;
    }

    float local_mref = best_v;
    for (int t = int(tid); t < a.n_tg64; t += 256) {
        const float2 p = part[t];
        if (p.y > 0.0f && p.x > -INFINITY && isfinite(p.x)) {
            local_mref = max(local_mref, p.x);
        }
    }
    for (int c = int(tid); c < a.k_cand; c += 256) {
        const int r = cand_idx[c];
        if (r >= 0 && r < a.n_rows) {
            const float lp = cand_approx[c];
            if (lp > -INFINITY && isfinite(lp)) {
                local_mref = max(local_mref, lp);
            }
        }
    }
    local_mref = simd_max(local_mref);
    if (lane == 0u) s_sum[sg] = local_mref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mr = best_v;
        for (uint s = 0u; s < 8u; ++s) mr = max(mr, s_sum[s]);
        s_mref = mr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_ref = s_mref;

    float sum = 0.0f;
    for (int t = int(tid); t < a.n_tg64; t += 256) {
        const float2 p = part[t];
        if (p.y > 0.0f && p.x > -INFINITY && isfinite(p.x)) {
            sum += p.y * exp(p.x - m_ref);
        }
    }
    for (int c = int(tid); c < a.k_cand; c += 256) {
        const int r = cand_idx[c];
        if (r >= 0 && r < a.n_rows) {
            const float ex = res_logits[c];
            const float lp = cand_approx[c];
            const float e_ex = (ex > -INFINITY && isfinite(ex)) ? exp(ex - m_ref) : 0.0f;
            const float e_lp = (lp > -INFINITY && isfinite(lp)) ? exp(lp - m_ref) : 0.0f;
            sum += (e_ex - e_lp);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0u) s_sum[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot += s_sum[s];
        const float num = exp(best_v - m_ref);
        tot = max(tot, num);
        if (out_id != nullptr) *out_id = (vocab_dev != nullptr) ? vocab_dev[best_i] : best_i;
        if (out_logit != nullptr) *out_logit = best_v;
        if (isfinite(tot) && tot > 0.0f && isfinite(num)) {
            const float pr = num / tot;
            *out_prob = (pr > 0.0f) ? min(pr, 1.0f) : 1.17549435e-38f;
        } else {
            *out_prob = 1.0f;
        }
    }
}
