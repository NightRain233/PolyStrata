// src/poly/inkling2_attend.cu - Inkling 2 attention, flash/WMMA/Turing batch attention, and KV-quantized score/value kernels.
#include "inkling2_internal.cuh"

namespace strata::poly {
using namespace ink_detail;
namespace {

constexpr int kAttnThreads = 1024;   // a block of the softmax kernel
constexpr int kMaxPer = 4;           // the most query heads on one key head
constexpr int kScoreWarps = 8;       // a block of the score kernel
constexpr int kScoreKeys = 4;        // the keys a warp of it takes, one after the other
constexpr int kValueKeys = 8;        // the same for the value kernel: a lane has a weight of the warp's each
constexpr size_t kValueShared = size_t(48) << 10;   // the shared memory a block has without asking for more
static_assert(kMaxPer * kValueKeys <= 32, "a warp's weights are a lane each");


// The scores of a token's heads on one key head (blockIdx.x) against a block of keys (blockIdx.y).  A warp has
// kScoreKeys keys, one at a time: its lanes read the key side by side, once for all of the group's heads, and
// their products with the queries are summed across the warp.  The bias's products are the first n_rel lanes'.
// t0 is the launch's first token among the call's, nk_max the scores a head has room for.  ink_attend_rows()'s path
// (ink_score_rows_kernel); ink_attend() takes ink_score_kernel below, the same bits a key in fewer instructions.
template <int KV>
__device__ __forceinline__ void score_block(const InkAttn& a, const void* keys, int t0, int nk_max) {
    __shared__ float qs[kMaxPer * 128];
    __shared__ float rs[kMaxPer * 32];
    __shared__ float sinks[kMaxPer];
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    if ((int) (blockIdx.y * kScoreWarps * kScoreKeys) >= nk) return;   // (the whole block)
    const size_t head0 = size_t(t) * a.n_head + size_t(g) * per;       // the group's heads lie together
    for (int i = tid; i < per * a.dim; i += blockDim.x) qs[i] = a.q[head0 * a.dim + i] * a.scale;
    for (int i = tid; i < per * a.n_rel; i += blockDim.x) rs[i] = a.r[head0 * a.n_rel + i];
    if (tid < per) sinks[tid] = a.sink[head0 + tid];
    __syncthreads();
    const int j0 = (blockIdx.y * kScoreWarps + warp) * kScoreKeys, j1 = j0 + kScoreKeys < nk ? j0 + kScoreKeys : nk;
    if (j0 >= nk) return;   // (a whole warp)
    float q[kMaxPer][kLaneHalves], r[kMaxPer];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) q[hp][c] = hp < per && c < lh ? qs[hp * a.dim + lane * lh + c] : 0.0f;
        r[hp] = hp < per && lane < a.n_rel ? rs[hp * a.n_rel + lane] : 0.0f;
    }
    float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
    // the warp's keys and their bias values first, so that their reads are on their way together (the scores'
    // stores between them could be to the same memory, as far as the compiler knows)
    float k[kScoreKeys][kLaneHalves], rb[kScoreKeys];
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
#pragma unroll
    for (int u = 0; u < kScoreKeys; ++u) {
        if (j0 + u < j1) {
            if (KV == kKvFp8) lane_fp8(keys, row, a.n_kv, a.dim, g, lane, lh, k[u]);
            else if (KV == kKvQ8) lane_q8(keys, row, a.n_kv, a.dim, g, lane, lh, k[u]);
            else if (KV == kKvQ4) lane_q4(keys, row, a.n_kv, a.dim, g, lane, lh, k[u]);
            else lane_halves((const __half*) keys + (size_t(row) * a.n_kv + g) * a.dim, lane, lh, k[u]);
            const long long dist = p - (lo + j0 + u);
            rb[u] = lane < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + lane] : 0.0f;
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kScoreKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    float d = rb[u] * r[hp];
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) d += q[hp][c] * k[u][c];
                    d = warp_sum(d);
                    if (lane == 0) s[size_t(hp) * nk_max + j0 + u] = d - sinks[hp];
                }
            }
        }
    }
}

// The scores of a token's heads on one key head (blockIdx.x) against a block of keys (blockIdx.y).  A key's score
// is the sum of 32 shares, share j the bias's product for relative value j (0 from n_rel on) plus the dot of the
// query's values LH * j .. LH * j + LH - 1 with the key's, and it is added up as a butterfly over 32 lanes adds:
// j with j + 16, then 8 apart, 4, 2, 1.  A lane takes the four shares of one key that sum first (j, j + 8, j + 16,
// j + 24, for j its lane in the key's 8), so a warp makes four keys' scores at once with three shuffles a head, and
// takes `steps` such steps (the block's warps in turn).  Every product and sum is the one a lane of a 32-lane
// warp a key made before, in its order (pinned with __fmul_rn / __fmaf_rn as NVVM contracted that code), so the
// scores are the same bits.  A step whose keys are all past the bias's extent (most of a long context) reads no
// bias weights: theirs are 0, so is their product.  t0 is the launch's first token among the call's, nk_max the
// scores a head has room for.
constexpr int kScoreLanes = 32 / kScoreKeys;     // a key's lanes
constexpr int kScoreShares = 32 / kScoreLanes;   // a lane's shares of a score
constexpr int kScoreSteps = 8;                   // the most steps of kScoreKeys keys a warp takes
static_assert(kScoreShares == 4, "a lane adds the butterfly's first two rounds itself");

// ink_score_kernel()'s steps for a full layer's token of kInt8From keys or more with InkAttn::int8_dot
// (STRATA_KV_INT8), Q8_0 keys: each lane's LH values of a query head (already times the scale), at the shares it
// takes, become Q8_0 codes, a 32-value block's delta its largest |value| / 127 and a code the value times 1 / delta
// rounded to the nearest (about as llama.cpp's flash-attention kernels quantize their queries for a quantized K).  A
// share is then the bias's product plus one __dp4a of its codes with the key's times the two deltas; the shares and
// lanes are added as in the default steps.  Other arithmetic, so other bits.
template <int LH>
__device__ __forceinline__ void score_int8(const InkAttn& a, const float* qs, const float (&rr)[kMaxPer][kScoreShares],
                                           float* s, const float* sinks, int per, int g, long long p, long long lo,
                                           int nk, int nk_max, int j, long long row, int sub, int mine, int steps) {
    // a 32-value block is 32 / LH shares: in this lane's 8 for LH 4; for LH 2 also the lane's other share of it
    int qc[kMaxPer][kScoreShares];
    float qd[kMaxPer][kScoreShares];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
        float x[kScoreShares][LH], amax[kScoreShares];
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            amax[k] = 0.0f;
#pragma unroll
            for (int c = 0; c < LH; ++c) {
                x[k][c] = hp < per ? qs[hp * a.dim + vl * LH + c] : 0.0f;
                // a NaN or infinite value makes its block's delta infinite and the block's codes 0, so the scores it
                // is in are NaN (0 x Inf): not finite, as the default steps' would not be either (fmaxf skips a NaN,
                // and a NaN's code is 0, which would hide it)
                const float ax = fabsf(x[k][c]);
                amax[k] = fmaxf(amax[k], isfinite(ax) ? ax : INFINITY);
            }
        }
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            float m = LH == 2 ? fmaxf(amax[k], amax[k ^ 1]) : amax[k];
#pragma unroll
            for (int o = 1; o < kScoreLanes; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o, WARP));
            const float d = m / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
            int w = 0;
#pragma unroll
            for (int c = 0; c < LH; ++c) w |= (int(roundf(x[k][c] * id)) & 0xff) << (8 * c);
            qc[hp][k] = w;
            qd[hp][k] = d;
        }
    }
    for (int st = 0; st < steps; ++st) {   // the launch's steps (score_steps())
        const int jw = j - mine;   // the step's first key
        if (jw >= nk) break;       // (a whole warp)
        const bool here = j < nk;
        const long long dist = p - (lo + j);
        const bool far = p - (lo + jw + kScoreKeys - 1) >= a.extent;   // (the whole warp)
        int kc[kScoreShares];
        float kd[kScoreShares], rb[kScoreShares];
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            kc[k] = 0, kd[k] = 0.0f;
            if (here) kc[k] = lane_q8_codes(a.keys, row, a.n_kv, a.dim, g, vl, LH, &kd[k]);
            rb[k] = !far && here && vl < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + vl] : 0.0f;
        }
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp) {
            if (hp < per) {
                float sh[kScoreShares];
#pragma unroll
                for (int k = 0; k < kScoreShares; ++k)
                    sh[k] = rb[k] * rr[hp][k] + (float) __dp4a(qc[hp][k], kc[k], 0) * (qd[hp][k] * kd[k]);
                float v = (sh[0] + sh[2]) + (sh[1] + sh[3]);
#pragma unroll
                for (int o = kScoreLanes / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, WARP);
                if (sub == 0 && here) s[size_t(hp) * nk_max + j] = v - sinks[hp];
            }
        }
        j += kScoreWarps * kScoreKeys;
        row += kScoreWarps * kScoreKeys;
        if (a.ring > 0)
            while (row >= a.ring) row -= a.ring;
    }
}

template <int KV, int LH>
__global__ void __launch_bounds__(kScoreWarps * 32) ink_score_kernel(InkAttn a, int t0, int nk_max, int steps) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ __align__(16) float qs[kMaxPer * 128];
    __shared__ float rs[kMaxPer * 32];
    __shared__ float sinks[kMaxPer];
    const int per = a.n_head / a.n_kv;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane % kScoreLanes, mine = lane / kScoreLanes;   // this lane's key of a step, and its 8th of it
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.hot_cap > 0 ? 0 : (a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0);
    const int nk = a.hot_cap > 0 ? (int) ((a.hot_eff_pos ? *a.hot_eff_pos : a.pos) + 1) : (int) (p - lo + 1);
    const int jb = blockIdx.y * kScoreWarps * kScoreKeys * steps;
    if (jb >= nk) return;   // (the whole block)
    const size_t head0 = size_t(t) * a.n_head + size_t(g) * per;   // the group's heads lie together
    for (int i = tid; i < per * a.dim; i += blockDim.x) qs[i] = a.q[head0 * a.dim + i] * a.scale;
    for (int i = tid; i < per * a.n_rel; i += blockDim.x) rs[i] = a.r[head0 * a.n_rel + i];
    if (tid < per) sinks[tid] = a.sink[head0 + tid];
    __syncthreads();
    // share j's relative-position weight of each head: 0 from n_rel on, as a lane past n_rel had
    float rr[kMaxPer][kScoreShares];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            rr[hp][k] = hp < per && vl < a.n_rel ? rs[hp * a.n_rel + vl] : 0.0f;
        }
    float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
    // the warp's first key and its cache row; a ring's row is advanced, not divided for, from step to step
    int j = jb + warp * kScoreKeys + mine;
    long long row = a.ring > 0 ? (lo + j) % a.ring : lo + j;
    if (KV == kKvQ8Dot && a.window == 0 && nk >= kInt8From) {   // full layers only (the whole block)
        score_int8<LH>(a, qs, rr, s, sinks, per, g, p, lo, nk, nk_max, j, row, sub, mine, steps);
        return;
    }
    for (int st = 0; st < steps; ++st) {
        const int jw = j - mine;   // the step's first key
        if (jw >= nk) break;       // (a whole warp)
        const bool here = j < nk;
        long long dist;
        bool far;
        if (a.hot_slot_blk) {
            const int hot_W = a.hot_cap >> 4;
            const int blk = here ? a.hot_slot_blk[g * hot_W + (j >> 4)] : -1;
            dist = blk >= 0 ? (p - ((long long) blk * 16 + (j & 15))) : (long long) a.extent;
            far = false;
        } else {
            dist = p - (lo + j);
            far = p - (lo + jw + kScoreKeys - 1) >= a.extent;   // (the whole warp)
        }
        // this lane's four shares of key j: its values and bias weights first, so that their reads are on their way
        float kx[kScoreShares][kLaneHalves], rb[kScoreShares];
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            if (here) {
                if (KV == kKvFp8) lane_fp8(a.keys, row, a.n_kv, a.dim, g, vl, LH, kx[k]);
                else if (KV == kKvQ8 || KV == kKvQ8Dot) lane_q8(a.keys, row, a.n_kv, a.dim, g, vl, LH, kx[k]);
                else if (KV == kKvQ4) lane_q4(a.keys, row, a.n_kv, a.dim, g, vl, LH, kx[k]);
                else lane_halves((const __half*) a.keys + (size_t(row) * a.n_kv + g) * a.dim, vl, LH, kx[k]);
            } else {
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c) kx[k][c] = 0.0f;
            }
            rb[k] = !far && here && vl < a.n_rel && dist >= 0 && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + vl] : 0.0f;
        }
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp) {
            if (hp < per) {
                float sh[kScoreShares];
#pragma unroll
                for (int k = 0; k < kScoreShares; ++k) {
                    const int vl = sub + kScoreLanes * k;
                    float q[kLaneHalves];
                    if (LH == 4) {
                        const float4 v = *reinterpret_cast<const float4*>(&qs[hp * a.dim + vl * 4]);
                        q[0] = v.x, q[1] = v.y, q[2] = v.z, q[3] = v.w;
                    } else {
#pragma unroll
                        for (int c = 0; c < kLaneHalves; ++c) q[c] = c < LH ? qs[hp * a.dim + vl * LH + c] : 0.0f;
                    }
                    // the old lane's share as NVVM contracted it: q0 k0, the bias's product added by an fma, then
                    // the other values' products in their order
                    float d = __fmaf_rn(rb[k], rr[hp][k], __fmul_rn(q[0], kx[k][0]));
#pragma unroll
                    for (int c = 1; c < kLaneHalves; ++c) d = __fmaf_rn(q[c], kx[k][c], d);
                    sh[k] = d;
                }
                // shares j and j + 16, j + 8 and j + 24, then those two; then the key's other lanes
                float v = __fadd_rn(__fadd_rn(sh[0], sh[2]), __fadd_rn(sh[1], sh[3]));
#pragma unroll
                for (int o = kScoreLanes / 2; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, o, WARP));
                if (sub == 0 && here) s[size_t(hp) * nk_max + j] = v - sinks[hp];
            }
        }
        j += kScoreWarps * kScoreKeys;
        row += kScoreWarps * kScoreKeys;
        if (a.ring > 0)
            while (row >= a.ring) row -= a.ring;
    }
}

// ink_attend_rows(): the score kernel's blocks of token t0 + blockIdx.x / n_kv over that token's own keys
template <int KV>
__global__ void ink_score_rows_kernel(InkAttn a, int t0, int nk_max, InkAttnRows c) {
    pdl_trigger();
    pdl_wait();
    score_block<KV>(a, c.keys[t0 + blockIdx.x / a.n_kv], t0, nk_max);
}

// A token's head a block: the scores' softmax with its extra term of score 0.  The scores become the weights'
// numerators (exp against the largest), and norm gets what they are divided by, a token's head each.
__global__ void ink_softmax_kernel(InkAttn a, int t0, int nk_max, float* norm) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float part[kAttnThreads / WARP];
    const int tt = blockIdx.x / a.n_head, h = blockIdx.x % a.n_head, t = t0 + tt, tid = threadIdx.x;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.hot_cap > 0 ? 0 : (a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0);
    const int nk = a.hot_cap > 0 ? (int) ((a.hot_eff_pos ? *a.hot_eff_pos : a.pos) + 1) : (int) (p - lo + 1);
    float* s = a.score + (size_t(tt) * a.n_head + h) * nk_max;
    float m = -INFINITY;
    for (int j = tid; j < nk; j += blockDim.x) m = fmaxf(m, s[j]);
    m = fmaxf(block_max(m, part), 0.0f);
    float sum = 0.0f;
    for (int j = tid; j < nk; j += blockDim.x) {
        s[j] = expf(s[j] - m);
        sum += s[j];
    }
    sum = block_sum(sum, part);
    if (tid == 0) norm[blockIdx.x] = sum + expf(-m);
}

// The values' sums under the weights for a token's heads on one key head (blockIdx.x), a block of keys
// (blockIdx.y), into parts: `dim` values a head and a block.  A warp has kValueKeys values, one at a time, read
// as the score kernel reads a key; a lane holds one of the warp's weights, a head and a key each.  The warps'
// sums are added in their order.  value_warps() launches up to 32 warps, so the registers must fit 1,024 threads on
// every card: sm_86 and sm_89 gave this kernel 66 a thread without the bound, and the launch failed there.
template <int KV>
__device__ __forceinline__ void value_block(const InkAttn& a, const void* vals, int t0, int nk_max, float* parts,
                                            int n_parts) {
    extern __shared__ float sums[];   // a warp's, a head of the group: dim
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x / 32;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.hot_cap > 0 ? 0 : (a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0);
    const int nk = a.hot_cap > 0 ? (int) ((a.hot_eff_pos ? *a.hot_eff_pos : a.pos) + 1) : (int) (p - lo + 1);
    const int j0 = (blockIdx.y * warps + warp) * kValueKeys, j1 = j0 + kValueKeys < nk ? j0 + kValueKeys : nk;
    const size_t head0 = size_t(tt) * a.n_head + size_t(g) * per;
    const float* s = a.score + head0 * nk_max;
    const int mine = j0 + lane % kValueKeys;   // the key of this lane's weight, for head lane / kValueKeys
    const float weight = lane < per * kValueKeys && mine < nk ? s[size_t(lane / kValueKeys) * nk_max + mine] : 0.0f;
    float acc[kMaxPer][kLaneHalves];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] = 0.0f;
    }
    // the warp's values first, so that their reads are on their way together; then each in its turn
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
    float v[kValueKeys][kLaneHalves];
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
            if (KV == kKvFp8) lane_fp8(vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            else if (KV == kKvQ8) lane_q8(vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            else if (KV == kKvQ4) lane_q4(vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            else lane_halves((const __half*) vals + (size_t(row) * a.n_kv + g) * a.dim, lane, lh, v[u]);
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    const float w = __shfl_sync(0xffffffff, weight, hp * kValueKeys + u, WARP);
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] += w * v[u][c];
                }
            }
        }
    }
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) {
            if (hp < per && c < lh) sums[(size_t(warp) * per + hp) * a.dim + lane * lh + c] = acc[hp][c];
        }
    }
    __syncthreads();
    for (int e = tid; e < per * a.dim; e += blockDim.x) {   // value e % dim of head e / dim
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += sums[size_t(w) * per * a.dim + e];
        parts[((head0 + e / a.dim) * n_parts + blockIdx.y) * a.dim + e % a.dim] = total;
    }
}

template <int KV>
__global__ void __launch_bounds__(1024) ink_value_kernel(InkAttn a, int t0, int nk_max, float* parts, int n_parts) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    value_block<KV>(a, a.vals, t0, nk_max, parts, n_parts);
}

// ink_attend_rows(): the value kernel's blocks of token t0 + blockIdx.x / n_kv over that token's own values
template <int KV>
__global__ void __launch_bounds__(1024) ink_value_rows_kernel(InkAttn a, int t0, int nk_max, float* parts, int n_parts,
                                                              InkAttnRows c) {
    pdl_trigger();
    pdl_wait();
    value_block<KV>(a, c.vals[t0 + blockIdx.x / a.n_kv], t0, nk_max, parts, n_parts);
}

#if !defined(__HIPCC__)
// Multi-row (2..8) full-attention score kernel: reads each key cache row ONCE from VRAM across all m verify tokens
// in the window (lo == 0, ring == 0), preserving ink_score_kernel's exact FMA and butterfly reduction order (0 ULP).
template <int KV, int LH>
__global__ void __launch_bounds__(kScoreWarps * 32) ink_score_win_kernel(InkAttn a, int t0, int m, int nk_max,
                                                                         int steps) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ __align__(16) float sm[];
    const int per = a.n_head / a.n_kv;
    const int g = int(blockIdx.x);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int sub = lane % kScoreLanes, mine = lane / kScoreLanes;
    int nk_hi = 0;
    for (int tt = 0; tt < m; ++tt) {
        const long long pt = a.at ? a.at[2 * (t0 + tt)] : a.pos + t0 + tt;
        const int nkt = (int) (pt + 1);
        if (nkt > nk_hi) nk_hi = nkt;
    }
    const int jb = int(blockIdx.y) * kScoreWarps * kScoreKeys * steps;
    if (jb >= nk_hi) return;
    float* qs = sm;
    float* rs = qs + m * per * a.dim;
    float* sinks = rs + m * per * 32;
    for (int tt = 0; tt < m; ++tt) {
        const size_t head0 = size_t(t0 + tt) * a.n_head + size_t(g) * per;
        float* q_dst = qs + tt * per * a.dim;
        float* r_dst = rs + tt * per * 32;
        float* s_dst = sinks + tt * per;
        for (int i = tid; i < per * a.dim; i += int(blockDim.x)) q_dst[i] = a.q[head0 * a.dim + i] * a.scale;
        for (int i = tid; i < per * a.n_rel; i += int(blockDim.x))
            r_dst[(i / a.n_rel) * 32 + (i % a.n_rel)] = a.r[head0 * a.n_rel + i];
        if (tid < per) s_dst[tid] = a.sink[head0 + tid];
    }
    __syncthreads();
    int j = jb + warp * kScoreKeys + mine;
    for (int st = 0; st < steps; ++st) {
        const int jw = j - mine;
        if (jw >= nk_hi) break;
        const bool any_here = j < nk_hi;
        float kx[kScoreShares][kLaneHalves];
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            if (any_here) {
                if (KV == kKvFp8) lane_fp8(a.keys, j, a.n_kv, a.dim, g, vl, LH, kx[k]);
                else if (KV == kKvQ8 || KV == kKvQ8Dot) lane_q8(a.keys, j, a.n_kv, a.dim, g, vl, LH, kx[k]);
                else if (KV == kKvQ4) lane_q4(a.keys, j, a.n_kv, a.dim, g, vl, LH, kx[k]);
                else lane_halves((const __half*) a.keys + (size_t(j) * a.n_kv + g) * a.dim, vl, LH, kx[k]);
            } else {
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c) kx[k][c] = 0.0f;
            }
        }
        for (int tt = 0; tt < m; ++tt) {
            const long long p = a.at ? a.at[2 * (t0 + tt)] : a.pos + t0 + tt;
            const int nk = (int) (p + 1);
            if (jw >= nk) continue;
            const bool here = j < nk;
            const long long dist = p - j;
            const bool far = p - (jw + kScoreKeys - 1) >= a.extent;
            float rb[kScoreShares];
#pragma unroll
            for (int k = 0; k < kScoreShares; ++k) {
                const int vl = sub + kScoreLanes * k;
                rb[k] = !far && here && vl < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + vl] : 0.0f;
            }
            const float* qt = qs + tt * per * a.dim;
            const float* rt = rs + tt * per * 32;
            const float* skt = sinks + tt * per;
            float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    float sh[kScoreShares];
#pragma unroll
                    for (int k = 0; k < kScoreShares; ++k) {
                        const int vl = sub + kScoreLanes * k;
                        float q[kLaneHalves];
                        if (LH == 4) {
                            const float4 v = *reinterpret_cast<const float4*>(&qt[hp * a.dim + vl * 4]);
                            q[0] = v.x, q[1] = v.y, q[2] = v.z, q[3] = v.w;
                        } else {
#pragma unroll
                            for (int c = 0; c < kLaneHalves; ++c) q[c] = c < LH ? qt[hp * a.dim + vl * LH + c] : 0.0f;
                        }
                        const float rrv = vl < a.n_rel ? rt[hp * 32 + vl] : 0.0f;
                        float d = __fmaf_rn(rb[k], rrv, __fmul_rn(q[0], kx[k][0]));
#pragma unroll
                        for (int c = 1; c < kLaneHalves; ++c) d = __fmaf_rn(q[c], kx[k][c], d);
                        sh[k] = d;
                    }
                    float v = __fadd_rn(__fadd_rn(sh[0], sh[2]), __fadd_rn(sh[1], sh[3]));
#pragma unroll
                    for (int o = kScoreLanes / 2; o > 0; o >>= 1)
                        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, o, WARP));
                    if (sub == 0 && here) s[size_t(hp) * nk_max + j] = v - skt[hp];
                }
            }
        }
        j += kScoreWarps * kScoreKeys;
    }
}

// Multi-row (2..8) full-attention value kernel: reads each value cache row ONCE from VRAM into registers across all
// m verify tokens (lo == 0, ring == 0), using identical warps/n_parts/reduction order as ink_value_kernel (0 ULP).
// Uses zero static shared memory so dynamic sums[] fits the exact 48 KiB kValueShared budget.
template <int KV>
__global__ void __launch_bounds__(1024) ink_value_win_kernel(InkAttn a, int t0, int m, int nk_max, float* parts,
                                                             int n_parts) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float sums[];
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int g = int(blockIdx.x);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, warps = int(blockDim.x) / 32;
    int nk_hi = 0;
    for (int tt = 0; tt < m; ++tt) {
        const long long pt = a.at ? a.at[2 * (t0 + tt)] : a.pos + t0 + tt;
        const int nkt = (int) (pt + 1);
        if (nkt > nk_hi) nk_hi = nkt;
    }
    const int j0 = (int(blockIdx.y) * warps + warp) * kValueKeys;
    const int j1_hi = j0 + kValueKeys < nk_hi ? j0 + kValueKeys : nk_hi;
    float v[kValueKeys][kLaneHalves];
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1_hi) {
            const long long row = j0 + u;
            if (KV == kKvFp8) lane_fp8(a.vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            else if (KV == kKvQ8) lane_q8(a.vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            else if (KV == kKvQ4) lane_q4(a.vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            else lane_halves((const __half*) a.vals + (size_t(row) * a.n_kv + g) * a.dim, lane, lh, v[u]);
        }
    }
    const int mine = j0 + lane % kValueKeys;
    for (int tt = 0; tt < m; ++tt) {
        const long long pt = a.at ? a.at[2 * (t0 + tt)] : a.pos + t0 + tt;
        const int nk = (int) (pt + 1);
        const int j1 = j0 + kValueKeys < nk ? j0 + kValueKeys : nk;
        const size_t head0 = size_t(tt) * a.n_head + size_t(g) * per;
        const float* s = a.score + head0 * nk_max;
        const float weight = lane < per * kValueKeys && mine < nk ? s[size_t(lane / kValueKeys) * nk_max + mine] : 0.0f;
        float acc[kMaxPer][kLaneHalves];
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
            for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] = 0.0f;
#pragma unroll
        for (int u = 0; u < kValueKeys; ++u) {
            if (j0 + u < j1) {
#pragma unroll
                for (int hp = 0; hp < kMaxPer; ++hp) {
                    if (hp < per) {
                        const float w = __shfl_sync(0xffffffff, weight, hp * kValueKeys + u, WARP);
#pragma unroll
                        for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] += w * v[u][c];
                    }
                }
            }
        }
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
            for (int c = 0; c < kLaneHalves; ++c)
                if (hp < per && c < lh) sums[(size_t(warp) * per + hp) * a.dim + lane * lh + c] = acc[hp][c];
        __syncthreads();
        for (int e = tid; e < per * a.dim; e += int(blockDim.x)) {
            float total = 0.0f;
            for (int w = 0; w < warps; ++w) total += sums[size_t(w) * per * a.dim + e];
            parts[((head0 + e / a.dim) * n_parts + blockIdx.y) * a.dim + e % a.dim] = total;
        }
        __syncthreads();
    }
}
#endif

// A token's head a block: its first `mine` parts added in their order (of n_parts a head in parts), over its
// softmax's norm.
__device__ __forceinline__ void join_block(const InkAttn& a, int t0, const float* parts, int n_parts, int mine,
                                           const float* norm) {
    const int tt = blockIdx.x / a.n_head, h = blockIdx.x % a.n_head, t = t0 + tt;
    const float inv = 1.0f / norm[blockIdx.x];
    const float* pt = parts + size_t(blockIdx.x) * n_parts * a.dim;
    for (int i = threadIdx.x; i < a.dim; i += blockDim.x) {
        float total = 0.0f;
        for (int k = 0; k < mine; ++k) total += pt[size_t(k) * a.dim + i];
        const size_t at = (size_t(t) * a.n_head + h) * a.dim + i;
        float v = total * inv;
        if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at]));   // ink_mul_sigmoid_kernel's
        a.out[at] = v;
        if (a.q8) q8_put((QB*) a.q8, (int) at, v);   // one token's row, for the output product
    }
}

__global__ void ink_join_kernel(InkAttn a, int t0, const float* parts, int n_parts, const float* norm) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    join_block(a, t0, parts, n_parts, n_parts, norm);
}

// ink_attend_rows(): a token's head adds the parts it has alone (InkAttnRows::parts)
__global__ void ink_join_rows_kernel(InkAttn a, int t0, const float* parts, int n_parts, const float* norm,
                                     InkAttnRows c) {
    pdl_trigger();
    pdl_wait();
    join_block(a, t0, parts, n_parts, c.parts[t0 + blockIdx.x / a.n_head], norm);
}

// The tensor cores' m16n8k16 step, ldmatrix and the copies into shared memory, as kernels.cu has them for its
// attn_flash kernels: the step and ldmatrix from Turing on (INK_MMA; Turing runs the step as two of k = 8 on the
// same registers), the copies from Ampere on (INK_FLASH).  ink_attend_batch() asks the kernels' PTX version.
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
#define INK_FLASH 0
#else
#define INK_FLASH 1
#endif
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750)
#define INK_MMA 0
#else
#define INK_MMA 1
#endif
#if INK_MMA
__device__ __forceinline__ void ink_mma(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ink_ldsm4(uint32_t* r, const __half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t ink_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

#if INK_FLASH
// 16 bytes from global to shared memory, or zeros where `whole` is false, a thread's copies a group until
// ink_cp_wait() (cp.async)
__device__ __forceinline__ void ink_cp16(__half* dst, const __half* src, bool whole) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
}

__device__ __forceinline__ void ink_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int ahead> __device__ __forceinline__ void ink_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
}
#endif

// ink_attend() of a prompt batch on the tensor cores (ink_attend_batch()), FlashAttention-2's way, as kernels.cu's
// attn_flash128_kernel goes: a launch block takes TOKENS tokens of a key head (32 when LEAN), a warp 16 tokens of one of the
// head's G query heads, and the keys go kFlashKeys at a time, two buffers of keys and values in turn, each row's
// softmax kept as it goes, so no score leaves the registers.  A score is what attend_batch() with an AttnBias makes
// of it: the query rounded to halves, its product with the key summed in floats and times the scale, plus the bias
// by distance (r . rel_bias's column, in floats, in the same order), less the sink.  A weight is rounded to a half
// for the values' product and summed as that half, and the softmax has one more term of score 0.  Fragment layouts
// are PTX's for mma.m16n8k16: a thread holds rows gid and gid + 8 and columns 2 tig and 2 tig + 1 of each block of 8.
// Heads of 128 values, 16 relative values; the block's r is in shared memory beside the keys and values.
// LEAN (A100-class cards, sm_80 only; ink_attend_batch() picks it): a block takes 32 tokens (6 warps on Inkling 2's
// 3 query heads a key head; with 64 its 12 warps of 384 threads get at most 168 registers each and spill); with up to
// 3 query heads on a key head the bias table's columns of the distances a tile spans are in shared memory too,
// copied in with its keys and values; the blocks of the last tokens, which read the most keys, start first; a warp
// skips the tiles none of its rows sees, tests each score only on the tiles a row's diagonal, window edge or end
// crosses, and leaves its output as it is when no row's top moved.  None of that changes a bit: a tile no row sees
// would add weights of 0 and scale by 1, every tile still starts at a multiple of kFlashKeys, and a row's tiles and
// the order of its sums are the same.  On the other cards (sm_86, sm_89, sm_120) it was slower per layer, so they
// keep the kernel without LEAN.
// TOKENS without LEAN (64, 48 or 32; ink_flash_tokens() picks it by how the blocks fill the card's last wave): a
// block's rows.  A row's scores, weights and sums are the same whatever block it is in: its tiles of keys still start
// at multiples of kFlashKeys and go in the same order, and a tile none of whose keys the row sees (the block's wider
// span) adds weights of 0 and scales by 1, or keeps the zeros before the row's first key, so TOKENS changes no bit.
constexpr int kFlashKeys = 64, kFlashRow = 128 + 8, kFlashRel = 16;
constexpr int flash_tokens(bool lean) { return lean ? 32 : 64; }   // the kernel's default TOKENS
constexpr size_t kFlashKv = size_t(4) * kFlashKeys * kFlashRow * sizeof(__half);
// the shared memory of ink_flash_kernel<G, LEAN, TOKENS>: keys and values, the table's columns (LEAN, G < 4), r
constexpr size_t flash_smem(int g, bool lean, int tokens) {
    return kFlashKv + (lean && g < 4 ? size_t(2) * (tokens + kFlashKeys) * kFlashRel * sizeof(float) : 0) +
           size_t(tokens) * g * kFlashRel * sizeof(float);
}

template <int G, bool LEAN, int TOKENS = flash_tokens(LEAN)>
__global__ void __launch_bounds__(TOKENS / 16 * G * 32, 1) ink_flash_kernel(InkAttn a) {
    static_assert(!LEAN || TOKENS == 32, "LEAN takes 32 tokens a block");
    static_assert(TOKENS % 16 == 0, "a warp takes 16 tokens");
#if INK_FLASH
    constexpr int DIM = 128, KEYS = kFlashKeys, ROW = kFlashRow, NR = kFlashRel, THREADS = TOKENS / 16 * G * 32;
    constexpr int SPAN = TOKENS + KEYS;   // a tile's distances (one more than it spans, for 16 bytes)
    extern __shared__ __align__(16) __half ink_flash_sm[];
    __half(*ks)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm);
    __half(*vs)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm + 2 * KEYS * ROW);
    float(*tb)[SPAN][NR] = reinterpret_cast<float(*)[SPAN][NR]>(ink_flash_sm + 4 * KEYS * ROW);
    constexpr bool TB = LEAN && G < 4;   // the table's columns in shared memory
    float* rs = &tb[TB ? 2 : 0][0][0];   // [token of the block][head of G][NR]
    const int g = blockIdx.y, t0 = (LEAN ? gridDim.x - 1 - blockIdx.x : blockIdx.x) * TOKENS,
              lane = threadIdx.x % 32, w = threadIdx.x / 32;
    const int gid = lane / 4, tig = lane % 4, hg = w % G, sub = w / G, head = g * G + hg;
    const int tok[2] = {t0 + 16 * sub + gid, t0 + 16 * sub + gid + 8};
    for (int i = threadIdx.x; i < TOKENS * G * NR; i += THREADS) {
        const int t = t0 + i / (G * NR);
        rs[i] = t < a.rows ? a.r[(size_t(t) * a.n_head + g * G + i / NR % G) * NR + i % NR] : 0.0f;
    }
    uint32_t qa[8][4];   // a block of 16 values a step
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < a.rows)
                    x = *reinterpret_cast<const float2*>(a.q + (size_t(tok[i]) * a.n_head + head) * DIM + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = ink_h2(x.x, x.y);
            }
    float sink[2];
    for (int i = 0; i < 2; ++i) sink[i] = tok[i] < a.rows ? a.sink[size_t(tok[i]) * a.n_head + head] : 0.0f;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = a.pos + min(t0 + TOKENS, a.rows);
    const long long lo = a.window > 0 ? max(0LL, (long long) (a.pos + t0 - a.window + 1)) : 0;
    const __half* kc = reinterpret_cast<const __half*>(a.keys);
    const __half* vc = reinterpret_cast<const __half*>(a.vals);
    const auto fetch = [&](int buf, long long k0) {
        // the table's columns of distances d0 + e (as many as the tile spans), zeros past the extent and before 0
        const long long d0 = a.pos + t0 - (k0 + KEYS - 1);
        if (TB && d0 < a.extent)
            for (int i = threadIdx.x; i < SPAN * NR / 4; i += THREADS) {
                const long long d = d0 + i / (NR / 4);
                const bool in = d >= 0 && d < a.extent;
                ink_cp16(reinterpret_cast<__half*>(&tb[buf][i / (NR / 4)][4 * (i % (NR / 4))]),
                         reinterpret_cast<const __half*>(a.rel_bias + (in ? d : 0) * NR + 4 * (i % (NR / 4))), in);
            }
        for (int i = threadIdx.x; i < KEYS * DIM / 8; i += THREADS) {
            const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
            const long long key = k0 + r;
            const bool whole = key >= lo && key < hi;   // the others are zeros, which no weight reads
            if (a.kv8) {   // eight codes of the key and of the value, as halves times their head's scale
                uint4 kh = make_uint4(0, 0, 0, 0), vh = make_uint4(0, 0, 0, 0);
                if (whole) {
                    const size_t rb = (size_t) (a.ring > 0 ? key % a.ring : key) * kv8_row(a.n_kv, DIM);
                    for (int side = 0; side < 2; ++side) {
                        const uint8_t* row = (const uint8_t*) (side ? a.vals : a.keys) + rb;
                        const float sc = reinterpret_cast<const float*>(row + (size_t) a.n_kv * DIM)[g];
                        const uint2 q = *reinterpret_cast<const uint2*>(row + (size_t) g * DIM + c);
                        const uint8_t* b = reinterpret_cast<const uint8_t*>(&q);
                        uint32_t h[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) h[e] = ink_h2(e4m3_val(b[2 * e]) * sc, e4m3_val(b[2 * e + 1]) * sc);
                        (side ? vh : kh) = make_uint4(h[0], h[1], h[2], h[3]);
                    }
                }
                *reinterpret_cast<uint4*>(&ks[buf][r][c]) = kh;
                *reinterpret_cast<uint4*>(&vs[buf][r][c]) = vh;
                continue;
            }
            if (a.kvq8) {   // eight codes of the key and of the value, as halves times their block's scale
                uint4 kh = make_uint4(0, 0, 0, 0), vh = make_uint4(0, 0, 0, 0);
                if (whole) {
                    const size_t rb = (size_t) (a.ring > 0 ? key % a.ring : key) * kvq8_row(a.n_kv, DIM);
                    for (int side = 0; side < 2; ++side) {
                        const uint8_t* row = (const uint8_t*) (side ? a.vals : a.keys) + rb;
                        const size_t at = (size_t) g * DIM + c;
                        const float d = __half2float(__ushort_as_half(kvq8_scales(row, a.n_kv, DIM)[at >> 5]));
                        const uint2 q = *reinterpret_cast<const uint2*>(row + at);
                        const int8_t* b = reinterpret_cast<const int8_t*>(&q);
                        uint32_t h[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) h[e] = ink_h2((float) b[2 * e] * d, (float) b[2 * e + 1] * d);
                        (side ? vh : kh) = make_uint4(h[0], h[1], h[2], h[3]);
                    }
                }
                *reinterpret_cast<uint4*>(&ks[buf][r][c]) = kh;
                *reinterpret_cast<uint4*>(&vs[buf][r][c]) = vh;
                continue;
            }
            if (a.kvq4) {   // the eight 4-bit codes of the key and of the value, less 8 times their block's scale
                uint4 kh = make_uint4(0, 0, 0, 0), vh = make_uint4(0, 0, 0, 0);
                if (whole) {
                    const size_t rb = (size_t) (a.ring > 0 ? key % a.ring : key) * kvq4_row(a.n_kv, DIM);
                    for (int side = 0; side < 2; ++side) {
                        const uint8_t* row = (const uint8_t*) (side ? a.vals : a.keys) + rb;
                        const size_t at = (size_t) g * DIM + c;
                        const float d = __half2float(__ushort_as_half(kvq4_scales(row, a.n_kv, DIM)[at >> 5]));
                        const uint8_t* b = row + (at >> 5 << 4);
                        uint32_t h[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            h[e] = ink_h2((float) kvq4_code(b, (int) (at & 31) + 2 * e) * d,
                                          (float) kvq4_code(b, (int) (at & 31) + 2 * e + 1) * d);
                        (side ? vh : kh) = make_uint4(h[0], h[1], h[2], h[3]);
                    }
                }
                *reinterpret_cast<uint4*>(&ks[buf][r][c]) = kh;
                *reinterpret_cast<uint4*>(&vs[buf][r][c]) = vh;
                continue;
            }
            const size_t at = whole ? (size_t(a.ring > 0 ? key % a.ring : key) * a.n_kv + g) * DIM + c : 0;
            ink_cp16(&ks[buf][r][c], kc + at, whole);
            ink_cp16(&vs[buf][r][c], vc + at, whole);
        }
        ink_cp_commit();
    };
    const long long first = lo / KEYS * KEYS;
    fetch(0, first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += KEYS, buf ^= 1) {
        __syncthreads();   // the buffer the last block was worked on in is free (and rs is written)
        if (k0 + KEYS < hi) {
            fetch(buf ^ 1, k0 + KEYS);
            ink_cp_wait<1>();
        } else {
            ink_cp_wait<0>();
        }
        __syncthreads();
        // the warp's rows' positions own0..own1: whether one sees a key of the tile, and whether some row does not
        // see some key (a score test each)
        const int w0 = t0 + 16 * sub, w1 = min(w0 + 15, a.rows - 1);
        const long long own0 = a.pos + w0, own1 = a.pos + w1, d0 = a.pos + t0 - (k0 + KEYS - 1);
        if (LEAN && (w0 >= a.rows || k0 > own1 || (a.window > 0 && k0 + KEYS - 1 <= own0 - a.window))) continue;
        const bool edge = !LEAN || w0 + 15 >= a.rows || k0 + KEYS - 1 > own0 || (a.window > 0 && k0 <= own1 - a.window);
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ink_ldsm4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                ink_mma(s[n], qa[k], b);
                ink_mma(s[n], qa[k + 1], b + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = a.pos + tok[i];   // the row's token attends positions (own - window, own]
            float rr[NR];
            const float* rp = rs + ((16 * sub + gid + 8 * i) * G + hg) * NR;
#pragma unroll
            for (int q = 0; q < NR; ++q) rr[q] = rp[q];
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    float v = -INFINITY;
                    if (!edge || (tok[i] < a.rows && key <= own && (a.window <= 0 || key > own - a.window))) {
                        const long long d = own - key;
                        float add = 0.0f;
                        if (d < a.extent) {
                            const float4* col = TB ? reinterpret_cast<const float4*>(&tb[buf][d - d0][0])
                                                   : reinterpret_cast<const float4*>(a.rel_bias + size_t(d) * NR);
#pragma unroll
                            for (int q = 0; q < NR / 4; ++q) {
                                const float4 c = TB ? col[q] : __ldg(col + q);
                                add += c.x * rr[4 * q];
                                add += c.y * rr[4 * q + 1];
                                add += c.z * rr[4 * q + 2];
                                add += c.w * rr[4 * q + 3];
                            }
                        }
                        v = s[n][j] * a.scale;
                        v += add - sink[i];
                    }
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = expf(m[i] - base);
            m[i] = now;
            l[i] *= f;
            if (!LEAN || __any_sync(0xffffffffu, f != 1.0f))   // times 1 changes no bit
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    o[n][2 * i] *= f;
                    o[n][2 * i + 1] *= f;
                }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = __half2float(__float2half(expf(s[n][j] - base)));   // the weight the values get
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ink_ldsm4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                ink_mma(o[n], pa, b);
                ink_mma(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= a.rows) continue;
        const float inv = 1.0f / (l[i] + expf(0.0f - m[i]));   // the term of score 0, against the row's top
        const size_t at = (size_t(tok[i]) * a.n_head + head) * DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));   // ink_mul_sigmoid_kernel's
                a.out[at + 8 * n + e] = v;
            }
    }
#else
    (void) a;   // ink_attend_batch() launches it only where the PTX has the steps
#endif
}

// ink_flash_kernel's attention on Turing, which has the tensor cores' steps but neither cp.async nor the shared
// memory for its two 64-key buffers beside 64 tokens: a launch block takes TOKENS tokens of a key head, a warp 16
// tokens of one of its G query heads (as there), the keys go KEYS at a time through one buffer that all the threads
// fill with plain copies, and the blocks of the last tokens, which read the most keys, start first.  Each score,
// weight and sum is what ink_flash_kernel makes of it, in the same order; the bias table's rows of the distances a
// tile spans are copied to shared memory once for the block's warps.  Only the tiles' bounds differ, so a row's
// running top (and the weights rounded against it) can be another one's, as between two of ink_flash_kernel's
// launches of other lengths.
constexpr int kFlash75Tokens = 32, kFlash75Keys = 32;

template <int G>
constexpr size_t flash75_smem() {
    return size_t(2) * kFlash75Keys * kFlashRow * sizeof(__half) +
           (size_t(kFlash75Tokens) * G + kFlash75Tokens + kFlash75Keys - 1) * kFlashRel * sizeof(float);
}

template <int G>
__global__ void __launch_bounds__(kFlash75Tokens / 16 * G * 32) ink_flash75_kernel(InkAttn a) {
#if INK_MMA && !INK_FLASH
    constexpr int DIM = 128, KEYS = kFlash75Keys, TOKENS = kFlash75Tokens, ROW = kFlashRow, NR = kFlashRel;
    constexpr int THREADS = TOKENS / 16 * G * 32, SPAN = TOKENS + KEYS - 1;
    extern __shared__ __align__(16) __half ink_flash75_sm[];
    __half(*ks)[ROW] = reinterpret_cast<__half(*)[ROW]>(ink_flash75_sm);
    __half(*vs)[ROW] = reinterpret_cast<__half(*)[ROW]>(ink_flash75_sm + KEYS * ROW);
    float* rs = reinterpret_cast<float*>(ink_flash75_sm + 2 * KEYS * ROW);   // [token of the block][head of G][NR]
    float* tb = rs + TOKENS * G * NR;   // [distance of the tile's span][NR]: rel_bias's columns
    const int g = blockIdx.y, t0 = (gridDim.x - 1 - blockIdx.x) * TOKENS, lane = threadIdx.x % 32,
              w = threadIdx.x / 32;
    const int gid = lane / 4, tig = lane % 4, hg = w % G, sub = w / G, head = g * G + hg;
    const int tok[2] = {t0 + 16 * sub + gid, t0 + 16 * sub + gid + 8};
    for (int i = threadIdx.x; i < TOKENS * G * NR; i += THREADS) {
        const int t = t0 + i / (G * NR);
        rs[i] = t < a.rows ? a.r[(size_t(t) * a.n_head + g * G + i / NR % G) * NR + i % NR] : 0.0f;
    }
    uint32_t qa[8][4];   // a block of 16 values a step
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < a.rows)
                    x = *reinterpret_cast<const float2*>(a.q + (size_t(tok[i]) * a.n_head + head) * DIM + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = ink_h2(x.x, x.y);
            }
    float sink[2];
    for (int i = 0; i < 2; ++i) sink[i] = tok[i] < a.rows ? a.sink[size_t(tok[i]) * a.n_head + head] : 0.0f;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = a.pos + min(t0 + TOKENS, a.rows);
    const long long lo = a.window > 0 ? max(0LL, (long long) (a.pos + t0 - a.window + 1)) : 0;
    const __half* kc = reinterpret_cast<const __half*>(a.keys);
    const __half* vc = reinterpret_cast<const __half*>(a.vals);
    for (long long k0 = lo / KEYS * KEYS; k0 < hi; k0 += KEYS) {
        __syncthreads();   // the last tile's keys, values and table rows are read (and rs is written)
        for (int i = threadIdx.x; i < KEYS * DIM / 8; i += THREADS) {
            const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
            const long long key = k0 + r;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = kx;   // zeros outside [lo, hi), which no weight reads
            if (key >= lo && key < hi) {
                const size_t at = (size_t(a.ring > 0 ? key % a.ring : key) * a.n_kv + g) * DIM + c;
                kx = *reinterpret_cast<const uint4*>(kc + at);
                vx = *reinterpret_cast<const uint4*>(vc + at);
            }
            *reinterpret_cast<uint4*>(&ks[r][c]) = kx;
            *reinterpret_cast<uint4*>(&vs[r][c]) = vx;
        }
        // the distances own - key of the tile's scores are d0 .. d0 + SPAN - 1
        const long long d0 = a.pos + t0 - (k0 + KEYS - 1);
        const bool near = d0 < a.extent;
        if (near)
            for (int i = threadIdx.x; i < SPAN * NR / 4; i += THREADS) {
                const long long d = d0 + i / (NR / 4);
                float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (d >= 0 && d < a.extent) x = __ldg(reinterpret_cast<const float4*>(a.rel_bias + size_t(d) * NR) + i % (NR / 4));
                reinterpret_cast<float4*>(tb)[i] = x;
            }
        __syncthreads();
        float s[KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ink_ldsm4(b, &ks[8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                ink_mma(s[n], qa[k], b);
                ink_mma(s[n], qa[k + 1], b + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = a.pos + tok[i];   // the row's token attends positions (own - window, own]
            float rr[NR];
            const float* rp = rs + ((16 * sub + gid + 8 * i) * G + hg) * NR;
#pragma unroll
            for (int q = 0; q < NR; ++q) rr[q] = rp[q];
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    float v = -INFINITY;
                    if (tok[i] < a.rows && key <= own && (a.window <= 0 || key > own - a.window)) {
                        const long long d = own - key;
                        float add = 0.0f;
                        if (d < a.extent) {
                            const float4* col = reinterpret_cast<const float4*>(tb + size_t(d - d0) * NR);
#pragma unroll
                            for (int q = 0; q < NR / 4; ++q) {
                                const float4 c = col[q];
                                add += c.x * rr[4 * q];
                                add += c.y * rr[4 * q + 1];
                                add += c.z * rr[4 * q + 2];
                                add += c.w * rr[4 * q + 3];
                            }
                        }
                        v = s[n][j] * a.scale;
                        v += add - sink[i];
                    }
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = expf(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = __half2float(__float2half(expf(s[n][j] - base)));   // the weight the values get
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < KEYS / 16; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ink_ldsm4(b, &vs[16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                ink_mma(o[n], pa, b);
                ink_mma(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= a.rows) continue;
        const float inv = 1.0f / (l[i] + expf(0.0f - m[i]));   // the term of score 0, against the row's top
        const size_t at = (size_t(tok[i]) * a.n_head + head) * DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));   // ink_mul_sigmoid_kernel's
                a.out[at + 8 * n + e] = v;
            }
    }
#else
    (void) a;   // ink_attend_batch() launches it only where the PTX has the steps
#endif
}
// ink_attend() of a prompt batch on RDNA4's matrix cores (ink_attend_batch() on gfx12): v_wmma_f32_16x16x16_f16
// (wave32) steps, done transposed, S^T = K Q^T and O^T = V^T P^T.  A launch block takes kWmTokens tokens of a key
// head's 3 query heads, 4 warps of 16 rows (row = token * 3 + head of the group; 21 tokens, the last row unused), and
// the keys go kWmKeys at a time counted from position 0, so a token's tiles are the same whichever call it is in.
// gfx12's fragments: a lane l holds A[l % 16][(l / 16) * 8 + i] and B[(l / 16) * 8 + i][l % 16], and its C/D is
// D[(l / 16) * 8 + i][l % 16].  So lane l's scores are its row l % 16's at 8 keys, which is what the same lane's B
// fragment of P^T holds: a row's online softmax lives in the two lanes l and l ^ 16, and the weights never leave the
// registers.  The queries (times the scale, in log2 units), R, the bias table's rows and the weights go into the
// products as a half and the half of what it leaves (hi + lo, two or three steps a product), so a sum is float-exact
// to about 2^-22 of each term; the cache's halves are exact.  The bias is R times the table's rows of the distances a
// warp's rows reach in the tile, through the warp's shared memory, read back at each score's distance; only tiles
// with a distance below the extent compute it.  The softmax has the sink's term, and the gate goes on at the end.
#if defined(__HIPCC__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define INK_WMMA 1
#else
#define INK_WMMA 0
#endif
constexpr int kWmPer = 3, kWmDim = 128, kWmRel = 16;   // Inkling 2 Mini's heads
constexpr int kWmWarps = 4, kWmKeys = 32, kWmTokens = 16 * kWmWarps / kWmPer;
constexpr int kWmSlice = 64;        // the block's distances a tile (rows of the table)
constexpr int kWmDist = 48;         // a warp's distances a tile: 3 steps of 16
static_assert(16 * (kWmWarps - 1) / kWmPer + kWmDist <= kWmSlice, "ink_wmma_kernel: the slice covers every warp");
static_assert(16 / kWmPer + 1 + kWmKeys <= kWmDist, "ink_wmma_kernel: a warp's distances fit its steps");
static_assert(kWmKeys * kWmDim % (16 * kWmWarps * WARP) == 0, "ink_wmma_kernel: the tiles' copies fill the block");

#if INK_WMMA
constexpr int kWmKr = kWmDim + 8;   // a key row of shared memory, halves
constexpr int kWmVs = kWmKeys + 8;  // a dim's row of the values, halves
constexpr int kWmBe = kWmDist + 4;  // a row's bias of a tile, floats
// The weights go into the products times 2^12 and the output comes out divided by it (both exact): a weight as small
// as 1e-6 is then a normal half, and its lo half is not lost below 6e-8.
constexpr float kWmPScale = 4096.0f;

typedef _Float16 ink_wh8 __attribute__((ext_vector_type(8)));
typedef float ink_wf8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ink_wf8 ink_wmma16(ink_wh8 a, ink_wh8 b, ink_wf8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ ink_wf8 ink_wf8_zero() { return ink_wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; }

// x as a half and the half of what that leaves
__device__ __forceinline__ void ink_hilo(const float* x, ink_wh8& hi, ink_wh8& lo) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        hi[i] = (_Float16) x[i];
        lo[i] = (_Float16) (x[i] - (float) hi[i]);
    }
}

__device__ __forceinline__ void ink_load8(const float* p, float* x) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    x[0] = a.x, x[1] = a.y, x[2] = a.z, x[3] = a.w, x[4] = b.x, x[5] = b.y, x[6] = b.z, x[7] = b.w;
}

// The warp's shared-memory writes before its lanes read each other's
__device__ __forceinline__ void ink_wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#endif

__global__ void __launch_bounds__(kWmWarps * WARP) ink_wmma_kernel(InkAttn a) {
#if INK_WMMA
    constexpr int DIM = kWmDim, PER = kWmPer, KEYS = kWmKeys;
    __shared__ __align__(16) _Float16 ks[KEYS * kWmKr];   // [KEYS][KR]
    __shared__ __align__(16) _Float16 vt[DIM * kWmVs];    // [DIM][VS]: a dim's keys, an A fragment's row
    __shared__ __align__(16) float slice[kWmSlice * kWmRel];   // the table's rows of the block's distances
    __shared__ __align__(16) float bias[kWmWarps][16 * kWmBe];
    constexpr float LOG2E = 1.44269504f;
    const int tid = threadIdx.x, lane = tid % WARP, w = tid / WARP, col = lane % 16, kh = lane / 16;
    const int g = blockIdx.y, t0 = (gridDim.x - 1 - blockIdx.x) * kWmTokens;   // the longest blocks first
    const int nt = min(kWmTokens, a.rows - t0), wt0 = 16 * w / PER;
    const int r = 16 * w + col, tok = r / PER, head = g * PER + r % PER;   // the lane's row
    const bool row_ok = tok < nt;
    const long long p0 = a.pos + t0, own = p0 + tok, ext = a.extent;
    const long long kb = a.window > 0 && p0 >= a.window ? p0 - a.window + 1 : 0, ke = p0 + nt;
    const size_t th = (size_t(t0) + (row_ok ? tok : 0)) * a.n_head + head;
    const __half* kc = (const __half*) a.keys;
    const __half* vc = (const __half*) a.vals;

    // the row's query (B fragments of Q^T, 16 dims a step) and R, in log2 units
    ink_wh8 qh[DIM / 16], ql[DIM / 16], rh, rl;
    {
        const float c = a.scale * LOG2E;
#pragma unroll
        for (int kk = 0; kk < DIM / 16; ++kk) {
            float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (row_ok) ink_load8(a.q + th * DIM + kk * 16 + kh * 8, x);
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= c;
            ink_hilo(x, qh[kk], ql[kk]);
        }
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (row_ok) ink_load8(a.r + th * kWmRel + kh * 8, x);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= LOG2E;
        ink_hilo(x, rh, rl);
    }
    ink_wf8 acc[DIM / 16];   // O^T: dims dt * 16 + kh * 8 + i of the row
#pragma unroll
    for (int dt = 0; dt < DIM / 16; ++dt) acc[dt] = ink_wf8_zero();
    float m = -INFINITY, l = 0.0f;

    for (long long kt = kb < ke ? kb / KEYS * KEYS : ke; kt < ke; kt += KEYS) {
        __syncthreads();   // the last tile's keys, values and table rows are read
        // the keys, a 16-byte copy a thread; a key outside [kb, ke) is zeros (its cache row may be anything)
#pragma unroll
        for (int it = 0; it < KEYS * (DIM / 8) / (kWmWarps * WARP); ++it) {
            const int i = tid + it * kWmWarps * WARP, j = i / (DIM / 8), c = i % (DIM / 8);
            const long long kp = kt + j;
            const bool live = kp >= kb && kp < ke;
            const size_t at = (size_t(a.ring > 0 ? kp % a.ring : kp) * a.n_kv + g) * DIM + c * 8;
            *reinterpret_cast<uint4*>(ks + j * kWmKr + c * 8) =
                live ? *reinterpret_cast<const uint4*>(kc + at) : make_uint4(0, 0, 0, 0);
        }
        // the values by dim, two keys a thread: lanes of a half-warp take 16 key pairs, so a write is 16 words
#pragma unroll
        for (int it = 0; it < KEYS / 2 * (DIM / 8) / (kWmWarps * WARP); ++it) {
            const int i = tid + it * kWmWarps * WARP, j = 2 * (i % (KEYS / 2)), c = i / (KEYS / 2);
            uint4 x[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const long long kp = kt + j + u;
                const bool live = kp >= kb && kp < ke;
                const size_t at = (size_t(a.ring > 0 ? kp % a.ring : kp) * a.n_kv + g) * DIM + c * 8;
                x[u] = live ? *reinterpret_cast<const uint4*>(vc + at) : make_uint4(0, 0, 0, 0);
            }
            const uint32_t w0[4] = {x[0].x, x[0].y, x[0].z, x[0].w}, w1[4] = {x[1].x, x[1].y, x[1].z, x[1].w};
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const uint32_t sh = 16 * (d % 2);
                const uint32_t v = (w0[d / 2] >> sh & 0xffffu) | (w1[d / 2] >> sh & 0xffffu) << 16;
                *reinterpret_cast<uint32_t*>(vt + (c * 8 + d) * kWmVs + j) = v;
            }
        }
        // the table's rows of distances p0 - (kt + KEYS - 1) + e, zeros outside [0, extent)
        const long long d0 = p0 - (kt + KEYS - 1);
        if (d0 < ext)
            for (int i = tid; i < kWmSlice * 4; i += kWmWarps * WARP) {
                const long long d = d0 + i / 4;
                float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
                if (d >= 0 && d < ext) x = *reinterpret_cast<const float4*>(a.rel_bias + d * kWmRel + (i % 4) * 4);
                *reinterpret_cast<float4*>(slice + i * 4) = x;
            }
        __syncthreads();

        // S^T = K Q^T: s[t16][i] is the row's score at key kt + 16 t16 + 8 kh + i
        ink_wf8 s[KEYS / 16];
#pragma unroll
        for (int t16 = 0; t16 < KEYS / 16; ++t16) {
            const _Float16* kr = ks + (t16 * 16 + col) * kWmKr + kh * 8;
            ink_wf8 c = ink_wf8_zero();
#pragma unroll
            for (int kk = 0; kk < DIM / 16; ++kk) {
                const ink_wh8 kf = *reinterpret_cast<const ink_wh8*>(kr + kk * 16);
                c = ink_wmma16(kf, qh[kk], c);
                c = ink_wmma16(kf, ql[kk], c);
            }
            s[t16] = c;
        }

        // the bias: the warp's distances dw + e, e = 16 T + 8 kh + i, times the rows' R, put by row and read back
        const long long dw = d0 + wt0;
        const bool near = dw < ext;
        float* bw = bias[w];
        if (near) {
#pragma unroll
            for (int T = 0; T < kWmDist / 16; ++T) {
                float x[8];
                ink_load8(slice + (wt0 + T * 16 + col) * kWmRel + kh * 8, x);
                ink_wh8 th_, tl_;
                ink_hilo(x, th_, tl_);
                ink_wf8 c = ink_wmma16(th_, rh, ink_wf8_zero());
                c = ink_wmma16(tl_, rh, c);
                c = ink_wmma16(th_, rl, c);
#pragma unroll
                for (int i = 0; i < 8; ++i) bw[col * kWmBe + T * 16 + kh * 8 + i] = c[i];
            }
            ink_wave_sync();
        }

        // the mask and the online softmax, in log2 units
        const int e0 = tok - wt0 + KEYS - 1;   // the row's distance to key kt, less dw
        float mx = -INFINITY;
#pragma unroll
        for (int t16 = 0; t16 < KEYS / 16; ++t16)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = t16 * 16 + kh * 8 + i;
                const long long kp = kt + k, dist = own - kp;
                const bool seen = row_ok && kp >= kb && kp < ke && dist >= 0 && (a.window <= 0 || dist < a.window);
                float v = -INFINITY;
                if (seen) v = near ? s[t16][i] + bw[col * kWmBe + e0 - k] : s[t16][i];
                s[t16][i] = v;
                mx = fmaxf(mx, v);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float now = fmaxf(m, mx), base = now == -INFINITY ? 0.0f : now;
        const float f = exp2f(m - base);
        m = now;
        if (f != 1.0f) {
            l *= f;
#pragma unroll
            for (int dt = 0; dt < DIM / 16; ++dt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[dt][i] *= f;
        }
#pragma unroll
        for (int t16 = 0; t16 < KEYS / 16; ++t16)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = exp2f(s[t16][i] - base);
                s[t16][i] = p;
                l += p;
            }

        // O^T += V^T P^T: keys 16 kg.. of the dims 16 dt..
#pragma unroll
        for (int kg = 0; kg < KEYS / 16; ++kg) {
            const _Float16* vr = vt + col * kWmVs + kg * 16 + kh * 8;
            float p[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) p[i] = s[kg][i] * kWmPScale;
            ink_wh8 ph, pl;
            ink_hilo(p, ph, pl);
#pragma unroll
            for (int dt = 0; dt < DIM / 16; ++dt) {
                const ink_wh8 vf = *reinterpret_cast<const ink_wh8*>(vr + dt * 16 * kWmVs);
                acc[dt] = ink_wmma16(vf, ph, acc[dt]);
                acc[dt] = ink_wmma16(vf, pl, acc[dt]);
            }
        }
    }

    l += __shfl_xor_sync(0xffffffffu, l, 16);
    if (!row_ok) return;
    // the sink, in log2 units like the scores: the softmax's term of score 0 once the sink is taken off the scores
    const float sink = a.sink[th] * LOG2E, now = fmaxf(m, sink), f = exp2f(m - now);
    l = l * f + exp2f(sink - now);
    const size_t at = th * DIM + kh * 8;
#pragma unroll
    for (int dt = 0; dt < DIM / 16; ++dt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t e = at + dt * 16 + i;
            float v = acc[dt][i] * f / (l * kWmPScale);
            if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[e]));   // ink_mul_sigmoid_kernel's
            a.out[e] = v;
        }
#else
    (void) a;
    __builtin_trap();   // ink_attend_batch() launches it on gfx12 only (ink_wmma_card())
#endif
}
#endif

// STRATA_FAST_ATTN=1 (opt-in; other bits): a full layer's prompt batch on ink_fast_kernel instead.  A block takes
// the 64 rows of kFastTokens(G) tokens of a key head (row r: token r / G, query head r % G, the last rows unused
// when G does not divide 64), a warp 16 of them with their queries in registers, keys kFlashKeys at a time: the
// values of a tile come in by cp.async while the warps take its scores, the next keys while they take its weights
// (one buffer each, two barriers a tile, two blocks an SM).  The scores are in log2 units (the queries times the
// scale and log2(e), and r times log2(e), rounded to halves) and 2^x is the special-function unit's ex2.approx; the
// bias goes into the scores on the tensor cores, for each token u of a warp r with the other tokens' rows zeroed
// times the table's columns of u's distances (halves), only on tiles with a distance below the extent; the sink is
// the softmax's one more term.  A row's output is rescaled only when its top moves.  HACC (cards whose tensor
// cores sum fp16 products into floats at half rate: all but sm_80, sm_90 and sm_100) sums a tile's weighted values
// in halves and adds them to the float output.  Tiles start at multiples of kFlashKeys, so a token's result does
// not depend on the tokens beside it in the call.
constexpr int kFastWarps = 4, kFastThreads = kFastWarps * 32, kFastTrow = kFlashRel + 8;
__host__ __device__ constexpr int fast_tokens(int g) { return 16 * kFastWarps / g; }
// a tile's distances: from a warp's last row's token (the last row may be an unused one) back over the tile's keys
__host__ __device__ constexpr int fast_span(int g) { return (16 * kFastWarps - 1) / g + kFlashKeys; }

#if INK_FLASH
// 2^x by the special-function unit (ex2.approx: about 2 ulp, subnormals flushed; 2^-inf = 0)
__device__ __forceinline__ float ink_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// the m16n8k16 step summing into halves
__device__ __forceinline__ void ink_mma_h(uint32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

template <int G, bool HACC, bool CHUNK = false>
__global__ void __launch_bounds__(kFastThreads, 2) ink_fast_kernel(InkAttn a) {
#if INK_FLASH
    constexpr int DIM = 128, KEYS = kFlashKeys, ROW = kFlashRow, NR = kFlashRel, TOKENS = fast_tokens(G);
    constexpr int SPAN = fast_span(G), THREADS = kFastThreads;
    constexpr float LOG2E = 1.44269504f;
    __shared__ __align__(16) __half ks[KEYS][ROW], vs[KEYS][ROW], slice[SPAN][kFastTrow];
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32, gid = lane / 4, tig = lane % 4, g = blockIdx.y;
    const int t0 = (gridDim.x - 1 - blockIdx.x) * TOKENS;   // the longest blocks first
    const int nt = min(TOKENS, a.rows - t0), wt0 = 16 * w / G, wt1 = (16 * w + 15) / G;
    const long long p0 = a.pos + t0;
    int tok[2];   // the thread's rows gid and gid + 8, as tokens of the block
    bool row_ok[2];
    uint32_t qa[8][4], ra[4];   // a block of 16 values a step, in log2 units; r the same
    for (int i = 0; i < 2; ++i) {
        const int r = 16 * w + gid + 8 * i;
        tok[i] = r / G;
        row_ok[i] = tok[i] < nt;
        const size_t th = (size_t(t0) + tok[i]) * a.n_head + g * G + r % G;
        for (int u = 0; u < 2; ++u) {
            for (int k = 0; k < 8; ++k) {
                float2 x = make_float2(0.0f, 0.0f);
                if (row_ok[i]) x = *reinterpret_cast<const float2*>(a.q + th * DIM + 16 * k + 8 * u + 2 * tig);
                qa[k][i + 2 * u] = ink_h2(x.x * a.scale * LOG2E, x.y * a.scale * LOG2E);
            }
            const float* rr = a.r + th * NR + 8 * u + 2 * tig;
            ra[i + 2 * u] = row_ok[i] ? ink_h2(rr[0] * LOG2E, rr[1] * LOG2E) : 0u;
        }
    }
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    // the block's tokens attend positions [lo, hi); the others are zeros (their cache rows may be anything)
    const long long lo = CHUNK ? (long long) a.chunk_start : (a.window > 0 ? max(0LL, p0 - a.window + 1) : 0);
    const long long hi = CHUNK ? min((long long) a.chunk_end, p0 + nt) : (p0 + nt);
    const long long first = CHUNK ? lo : (lo / KEYS * KEYS);
    const int tiles = hi > first ? (int) ((hi - first + KEYS - 1) / KEYS) : 0;
    const auto load = [&](__half(*dst)[ROW], const uint16_t* src, long long k0) {
        for (int i = threadIdx.x; i < KEYS * DIM / 8; i += THREADS) {
            const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
            const long long key = k0 + r;
            const bool in = key >= lo && key < hi;
            const size_t cell = in ? (size_t) (CHUNK ? (key - a.chunk_start) : (a.ring > 0 ? key % a.ring : key)) : 0;
            if (a.kv8) {   // eight codes as halves times their head's scale, as ink_flash_kernel's
                uint4 h4 = make_uint4(0, 0, 0, 0);
                if (in) {
                    const uint8_t* row = (const uint8_t*) src + cell * kv8_row(a.n_kv, DIM);
                    const float sc = reinterpret_cast<const float*>(row + (size_t) a.n_kv * DIM)[g];
                    const uint2 q = *reinterpret_cast<const uint2*>(row + (size_t) g * DIM + c);
                    const uint8_t* b = reinterpret_cast<const uint8_t*>(&q);
                    uint32_t h[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) h[e] = ink_h2(e4m3_val(b[2 * e]) * sc, e4m3_val(b[2 * e + 1]) * sc);
                    h4 = make_uint4(h[0], h[1], h[2], h[3]);
                }
                *reinterpret_cast<uint4*>(&dst[r][c]) = h4;
            } else {
                ink_cp16(&dst[r][c], reinterpret_cast<const __half*>(src) + (cell * a.n_kv + g) * DIM + c, in);
            }
        }
        ink_cp_commit();
    };
    if (tiles > 0) load(ks, a.keys, first);
    for (int it = 0; it < tiles; ++it) {
        const long long k0 = first + (long long) it * KEYS;
        ink_cp_wait<0>();
        __syncthreads();   // the tile's keys are in; the last tile's values and slice are read
        load(vs, a.vals, k0);
        const long long own0 = p0 + wt0, own1 = p0 + wt1;
        // whether a row of the warp sees a key of the tile, whether some do not see some (a score test each),
        // whether a distance is below the extent (the warp's, the block's)
        const bool act = wt0 < nt && k0 <= own1 && (!CHUNK || k0 < a.chunk_end) &&
                         (a.window <= 0 || k0 + KEYS - 1 > own0 - a.window);
        const bool edge = k0 + KEYS - 1 > own0 || (CHUNK && k0 + KEYS > a.chunk_end) ||
                          (a.window > 0 && k0 <= own1 - a.window);
        const bool near = own0 - (k0 + KEYS - 1) < a.extent, any_near = p0 - (k0 + KEYS - 1) < a.extent;
        float s[KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        if (act)
#pragma unroll
            for (int k = 0; k < 8; k += 2)
#pragma unroll
                for (int n = 0; n < KEYS / 8; ++n) {
                    uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                    ink_ldsm4(b, &ks[8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                    ink_mma(s[n], qa[k], b);
                    ink_mma(s[n], qa[k + 1], b + 2);
                }
        if (any_near) {   // the table's columns of distances p0 - (k0 + KEYS - 1) + e, zeros past the extent and before 0
            const long long d0 = p0 - (k0 + KEYS - 1);
            for (int i = threadIdx.x; i < SPAN * NR / 2; i += THREADS) {
                const int e = i / (NR / 2), j = 2 * (i % (NR / 2));
                const long long d = d0 + e;
                float2 x = make_float2(0.0f, 0.0f);
                if (d >= 0 && d < a.extent) x = *reinterpret_cast<const float2*>(a.rel_bias + d * NR + j);
                *reinterpret_cast<uint32_t*>(&slice[e][j]) = ink_h2(x.x, x.y);
            }
        }
        ink_cp_wait<0>();
        __syncthreads();   // the tile's values and slice are in; its keys are read
        if (it + 1 < tiles) load(ks, a.keys, k0 + KEYS);
        if (!act) continue;
        if (near)   // token u's rows of r times the table's columns of its distances u + KEYS - 1 - c to key c
            for (int u = wt0; u <= wt1; ++u) {
                const uint32_t au[4] = {tok[0] == u ? ra[0] : 0u, tok[1] == u ? ra[1] : 0u,
                                        tok[0] == u ? ra[2] : 0u, tok[1] == u ? ra[3] : 0u};
#pragma unroll
                for (int n = 0; n < KEYS / 8; ++n) {
                    const __half* tr = &slice[u + KEYS - 1 - (8 * n + gid)][2 * tig];
                    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(tr),
                                           *reinterpret_cast<const uint32_t*>(tr + 8)};
                    ink_mma(s[n], au, b);
                }
            }
        float f[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int own = (int) (p0 + tok[i] - k0);   // the row's position, from the tile's first key
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const int c = 8 * n + 2 * tig + j % 2;
                    if (edge && (c > own || (CHUNK && k0 + c >= a.chunk_end) || (a.window > 0 && c <= own - a.window)))
                        s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            f[i] = ink_ex2(m[i] - base);
            m[i] = now;
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) sum += s[n][j] = ink_ex2(s[n][j] - base);
            l[i] = l[i] * f[i] + sum;
        }
        if constexpr (HACC) {
            uint32_t t[16][2] = {};   // the tile's weighted values in halves, rows gid and gid + 8
#pragma unroll
            for (int k = 0; k < KEYS / 16; ++k) {   // keys 16 k..: the weights as an A fragment
                const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                        ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                    ink_ldsm4(b, &vs[16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                    ink_mma_h(t[n], pa, b);
                    ink_mma_h(t[n + 1], pa, b + 2);
                }
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&t[n][0]));
                const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&t[n][1]));
                o[n][0] = fmaf(o[n][0], f[0], x.x);
                o[n][1] = fmaf(o[n][1], f[0], x.y);
                o[n][2] = fmaf(o[n][2], f[1], y.x);
                o[n][3] = fmaf(o[n][3], f[1], y.y);
            }
        } else {
            if (!__all_sync(0xffffffffu, f[0] == 1.0f && f[1] == 1.0f))
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    o[n][0] *= f[0];
                    o[n][1] *= f[0];
                    o[n][2] *= f[1];
                    o[n][3] *= f[1];
                }
#pragma unroll
            for (int k = 0; k < KEYS / 16; ++k) {
                const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                        ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    ink_ldsm4(b, &vs[16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                    ink_mma(o[n], pa, b);
                    ink_mma(o[n + 1], pa, b + 2);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if constexpr (CHUNK) {
            const int r = 16 * w + gid + 8 * i;
            const size_t th = (size_t(t0) + tok[i]) * a.n_head + g * G + r % G;
            float m_prev = -INFINITY, l_prev = 0.0f;
            if (row_ok[i] && !a.chunk_first) {
                m_prev = a.chunk_ml[2 * th];
                l_prev = a.chunk_ml[2 * th + 1];
            }
            __syncwarp();
            if (row_ok[i]) {
                const float m_new = fmaxf(m_prev, m[i]);
                const float f_prev = (m_prev == -INFINITY) ? 0.0f : ink_ex2(m_prev - m_new);
                const float f_cur = (m[i] == -INFINITY) ? 0.0f : ink_ex2(m[i] - m_new);
                const float l_new = l_prev * f_prev + l[i] * f_cur;
                const size_t at = th * DIM + 2 * tig;
                if (!a.chunk_last) {
                    if (tig == 0) {
                        a.chunk_ml[2 * th] = m_new;
                        a.chunk_ml[2 * th + 1] = l_new;
                    }
#pragma unroll
                    for (int n = 0; n < 16; ++n)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float prev_o = a.chunk_first ? 0.0f : a.out[at + 8 * n + e];
                            a.out[at + 8 * n + e] = fmaf(o[n][2 * i + e], f_cur, prev_o * f_prev);
                        }
                } else {
                    const float sink = a.sink[th] * LOG2E, now = fmaxf(m_new, sink);
                    const float f = (m_new == -INFINITY) ? 0.0f : ink_ex2(m_new - now);
                    const float scale = f / (l_new * f + ink_ex2(sink - now));
#pragma unroll
                    for (int n = 0; n < 16; ++n)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float prev_o = a.chunk_first ? 0.0f : a.out[at + 8 * n + e];
                            const float o_new = fmaf(o[n][2 * i + e], f_cur, prev_o * f_prev);
                            float v = o_new * scale;
                            if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));
                            a.out[at + 8 * n + e] = v;
                        }
                }
            }
            continue;
        }
        if (!row_ok[i]) continue;
        const int r = 16 * w + gid + 8 * i;
        const size_t th = (size_t(t0) + tok[i]) * a.n_head + g * G + r % G;
        // the sink, in log2 units like the scores: the term of score 0 of ink_flash_kernel's scores less the sink
        const float sink = a.sink[th] * LOG2E, now = fmaxf(m[i], sink), f = ink_ex2(m[i] - now);
        const float scale = f / (l[i] * f + ink_ex2(sink - now));
        const size_t at = th * DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * scale;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));   // ink_mul_sigmoid_kernel's
                a.out[at + 8 * n + e] = v;
            }
    }
#else
    (void) a;   // ink_attend_batch() launches it only where the PTX has the steps
#endif
}

// Universal warp-per-(token, head) chunked online-softmax attention over materialized FP16 KV rows [chunk_start, chunk_end).
// Used for BasinKV prefill whenever ink_fast_kernel<G, false, true> does not apply (small n < kStageRows, Turing, HIP,
// or non-128 head_dim).  Exact FP32 accumulation; carries running (m, l) in a.chunk_ml and unnormalized o in a.out.
__global__ void ink_chunk_attend_kernel(InkAttn a) {
    const int h = (int) blockIdx.x, t = (int) blockIdx.y, lane = (int) threadIdx.x;
    const int per = a.n_head / a.n_kv, g = h / per, lh = a.dim / WARP;
    const size_t th = (size_t) t * (size_t) a.n_head + (size_t) h;
    const long long own = a.pos + t;
    float qv[kLaneHalves], ov[kLaneHalves];
#pragma unroll
    for (int c = 0; c < kLaneHalves; ++c) {
        qv[c] = c < lh ? a.q[th * (size_t) a.dim + (size_t) (lane + WARP * c)] * a.scale : 0.0f;
        ov[c] = (!a.chunk_first && c < lh) ? a.out[th * (size_t) a.dim + (size_t) (lane + WARP * c)] : 0.0f;
    }
    const float rv = lane < a.n_rel ? a.r[th * (size_t) a.n_rel + (size_t) lane] : 0.0f;
    const float sk = a.sink[th];
    float m = a.chunk_first ? -INFINITY : a.chunk_ml[2 * th];
    float l = a.chunk_first ? 0.0f : a.chunk_ml[2 * th + 1];
    __syncthreads();   // all lanes have read chunk_ml before lane 0 updates it on 0-iteration chunks
    const long long k_end = a.chunk_end < own + 1 ? a.chunk_end : own + 1;
    const __half* kc = reinterpret_cast<const __half*>(a.keys);
    const __half* vc = reinterpret_cast<const __half*>(a.vals);
    for (long long key = a.chunk_start; key < k_end; ++key) {
        const size_t cell = (size_t) (key - a.chunk_start);
        const __half* kp = kc + (cell * (size_t) a.n_kv + (size_t) g) * (size_t) a.dim;
        const __half* vp = vc + (cell * (size_t) a.n_kv + (size_t) g) * (size_t) a.dim;
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c)
            if (c < lh) dot = fmaf(qv[c], __half2float(kp[lane + WARP * c]), dot);
        const long long dist = own - key;
        if (lane < a.n_rel && dist >= 0 && dist < a.extent)
            dot = fmaf(rv, a.rel_bias[(size_t) dist * (size_t) a.n_rel + (size_t) lane], dot);
        const float s = warp_sum(dot) - sk;
        const float m_new = fmaxf(m, s);
        const float f = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float w = expf(s - m_new);
        m = m_new;
        l = l * f + w;
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c)
            if (c < lh) ov[c] = fmaf(w, __half2float(vp[lane + WARP * c]), ov[c] * f);
    }
    if (!a.chunk_last) {
        if (lane == 0) {
            a.chunk_ml[2 * th] = m;
            a.chunk_ml[2 * th + 1] = l;
        }
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c)
            if (c < lh) a.out[th * (size_t) a.dim + (size_t) (lane + WARP * c)] = ov[c];
    } else {
        const float m_fin = fmaxf(m, 0.0f);
        const float f = (m == -INFINITY) ? 0.0f : expf(m - m_fin);
        const float inv = f / (l * f + expf(-m_fin));
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) {
            if (c < lh) {
                const size_t idx = th * (size_t) a.dim + (size_t) (lane + WARP * c);
                float v = ov[c] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[idx]));
                a.out[idx] = v;
            }
        }
    }
}

// The same attention on Turing in the shape of attn_mma_kernel from our earlier Inkling engine (#200's 7f3f4574f,
// 16f3585bd): a launch block is 4 warps of 16 query rows, row r of the block token r / G and query head r % G of the
// key head (16 * 4 / G tokens, a row unused for G = 3), keys go 32 at a time through one buffer.  It differs from
// ink_flash75_kernel in what costs it time: the relative-position bias is a product on the tensor cores too, the
// warp's R (in log2 units) times the table's rows of the distances the tile spans, each split into a half and the
// half of what that leaves (hi*hi + lo*hi + hi*lo, summed in floats: about a float product's rounding), a warp's 16
// rows by mma75_bias(G) distances in shared memory as floats, each score reading its one float; the softmax runs in
// log2 units (exp2f); and a tile that every row of a warp attends whole skips the masks.  A score is the query rounded
// to halves times the key summed in floats, times the scale, plus the bias, less the sink; a weight is rounded to a
// half for the values' product and summed as that half; the softmax has one more term of score 0, then the gate.  The
// tiles are counted from position 0 and a row's sums read nothing of the block's other rows, so a token's result does
// not depend on the call it is in (ink_flash_test's split calls).
constexpr int kMma75Warps = 4, kMma75Keys = 32;

__host__ __device__ constexpr int mma75_tokens(int g) { return 16 * kMma75Warps / g; }
// a warp's distances a tile: its rows' tokens (at most 15 / G + 2) and the keys, in blocks of 8
__host__ __device__ constexpr int mma75_bias(int g) { return (15 / g + 2 + kMma75Keys - 1 + 7) / 8 * 8; }

template <int G>
__global__ void __launch_bounds__(kMma75Warps * 32) ink_mma75_kernel(InkAttn a) {
#if INK_MMA && !INK_FLASH
    constexpr int DIM = 128, KEYS = kMma75Keys, ROW = kFlashRow, NR = kFlashRel, W = kMma75Warps, THREADS = W * 32;
    constexpr int TOKENS = mma75_tokens(G), BIAS = mma75_bias(G);
    constexpr float LOG2E = 1.44269504f;
    static_assert(NR == 16, "the bias product is one k = 16 step");
    __shared__ __align__(16) __half ks[KEYS][ROW], vs[KEYS][ROW];
    __shared__ __align__(16) float bias[W][16][BIAS];
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32, gid = lane / 4, tig = lane % 4;
    const int g = blockIdx.y, t0 = (gridDim.x - 1 - blockIdx.x) * TOKENS;   // the longest blocks first
    const int nt = min(TOKENS, a.rows - t0), wt0 = 16 * w / G, wt1 = min((16 * w + 15) / G, TOKENS - 1);
    const long long p0 = a.pos + t0;
    int tok[2];
    bool ok[2];
    size_t th[2];   // the thread's rows gid and gid + 8 of the warp's: token, and its head's place in q, r, out
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = 16 * w + gid + 8 * i;
        tok[i] = r / G;
        ok[i] = tok[i] < nt;
        th[i] = ok[i] ? size_t(t0 + tok[i]) * a.n_head + g * G + r % G : 0;
    }
    uint32_t qa[8][4], ra[4], rl[4];   // a block of 16 values a step; R in log2 units, and what its halves leave
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 x = make_float2(0.0f, 0.0f);
                if (ok[i]) x = *reinterpret_cast<const float2*>(a.q + th[i] * DIM + 16 * k + 8 * u + 2 * tig);
                qa[k][i + 2 * u] = ink_h2(x.x, x.y);
            }
            float2 x = make_float2(0.0f, 0.0f);
            if (ok[i]) x = *reinterpret_cast<const float2*>(a.r + th[i] * NR + 8 * u + 2 * tig);
            const float2 y = make_float2(x.x * LOG2E, x.y * LOG2E);
            const __half2 h = __floats2half2_rn(y.x, y.y);
            ra[i + 2 * u] = *reinterpret_cast<const uint32_t*>(&h);
            rl[i + 2 * u] = ink_h2(y.x - __low2float(h), y.y - __high2float(h));
        }
    float sink[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) sink[i] = ok[i] ? a.sink[th[i]] * LOG2E : 0.0f;
    const float sl = a.scale * LOG2E;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = p0 + nt, lo = a.window > 0 ? max(0LL, p0 - a.window + 1) : 0;
    const bool wfull = wt1 < nt;   // every row of the warp is a token of the call
    const __half* kc = reinterpret_cast<const __half*>(a.keys);
    const __half* vc = reinterpret_cast<const __half*>(a.vals);
    for (long long k0 = lo / KEYS * KEYS; k0 < hi; k0 += KEYS) {
        __syncthreads();   // the last tile's keys, values and table rows are read
        for (int i = threadIdx.x; i < KEYS * DIM / 8; i += THREADS) {
            const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
            const long long key = k0 + r;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = kx;   // zeros outside [lo, hi), which no weight reads
            if (key >= lo && key < hi) {
                const size_t at = (size_t(a.ring > 0 ? key % a.ring : key) * a.n_kv + g) * DIM + c;
                kx = *reinterpret_cast<const uint4*>(kc + at);
                vx = *reinterpret_cast<const uint4*>(vc + at);
            }
            *reinterpret_cast<uint4*>(&ks[r][c]) = kx;
            *reinterpret_cast<uint4*>(&vs[r][c]) = vx;
        }
        // the block's distances own - key are d0 .. ; a tile with one below the extent has a bias
        const long long d0 = p0 - (k0 + KEYS - 1);
        const bool near = d0 < a.extent;
        __syncthreads();
        float s[KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ink_ldsm4(b, &ks[8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                ink_mma(s[n], qa[k], b);
                ink_mma(s[n], qa[k + 1], b + 2);
            }
        }
        if (near) {   // the warp's rows times its distances: column e is distance d0 + wt0 + e
#pragma unroll
            for (int n = 0; n < BIAS / 8; ++n) {
                // the B fragment: the table's row of distance d0 + wt0 + 8 n + gid, values 2 tig.. and 8 + 2 tig..,
                // zeros before 0 and from the extent on; as halves, and the halves of what they leave
                const long long d = d0 + wt0 + 8 * n + gid;
                float2 x0 = make_float2(0.0f, 0.0f), x1 = x0;
                if (d >= 0 && d < a.extent) {
                    x0 = __ldg(reinterpret_cast<const float2*>(a.rel_bias + size_t(d) * NR + 2 * tig));
                    x1 = __ldg(reinterpret_cast<const float2*>(a.rel_bias + size_t(d) * NR + 8 + 2 * tig));
                }
                const __half2 h0 = __floats2half2_rn(x0.x, x0.y), h1 = __floats2half2_rn(x1.x, x1.y);
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t bl[2] = {ink_h2(x0.x - __low2float(h0), x0.y - __high2float(h0)),
                                        ink_h2(x1.x - __low2float(h1), x1.y - __high2float(h1))};
                ink_mma(c, ra, b);    // hi * hi
                ink_mma(c, rl, b);    // + lo * hi
                ink_mma(c, ra, bl);   // + hi * lo: about what the products in floats give
                *reinterpret_cast<float2*>(&bias[w][gid][8 * n + 2 * tig]) = make_float2(c[0], c[1]);
                *reinterpret_cast<float2*>(&bias[w][gid + 8][8 * n + 2 * tig]) = make_float2(c[2], c[3]);
            }
            __syncwarp();
        }
        // whether every row of the warp attends every key of the tile: then no score needs its mask
        const bool whole = wfull && k0 + KEYS - 1 <= p0 + wt0 && (a.window <= 0 || k0 > p0 + wt1 - a.window);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // the row's token attends positions (own - window, own]: columns c of the tile with lo_c < c <= hi_c
            const long long own = p0 + tok[i];
            const int hi_c = ok[i] ? (int) min(own - k0, (long long) KEYS) : -1;
            const int lo_c = a.window > 0 ? (int) max(own - a.window - k0, -1LL) : -1;
            const int e0 = tok[i] - wt0 + KEYS - 1;
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const int c = 8 * n + 2 * tig + j % 2;
                    const float b = near ? bias[w][gid + 8 * i][e0 - c] : 0.0f;
                    float v = fmaf(s[n][j], sl, b) - sink[i];
                    if (!whole && (c > hi_c || c <= lo_c)) v = -INFINITY;
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = __half2float(__float2half(exp2f(s[n][j] - base)));   // the weight the values get
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < KEYS / 16; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ink_ldsm4(b, &vs[16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                ink_mma(o[n], pa, b);
                ink_mma(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (!ok[i]) continue;
        const float inv = 1.0f / (l[i] + exp2f(0.0f - m[i]));   // the term of score 0, against the row's top
        const size_t at = th[i] * DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));   // ink_mul_sigmoid_kernel's
                a.out[at + 8 * n + e] = v;
            }
    }
#else
    (void) a;   // ink_attend_batch() launches it only where the PTX has the steps
#endif
}

}  // namespace

// The warps of a block of the value kernel: as many as have their sums in a block's shared memory.
static int value_warps(int n_head, int n_kv, int dim) {
    return (int) std::min<size_t>(32, kValueShared / ((size_t) (n_head / n_kv) * dim * sizeof(float)));
}

// ink_score_kernel() for a call's caches and heads
template <int LH> static auto score_kernel_lh(const InkAttn& a) {
    if (a.kvq8 && a.int8_dot) return ink_score_kernel<kKvQ8Dot, LH>;
    return a.kvq8 ? ink_score_kernel<kKvQ8, LH> : a.kvq4 ? ink_score_kernel<kKvQ4, LH> : a.kv8 ? ink_score_kernel<kKvFp8, LH> : ink_score_kernel<kKvF16, LH>;
}
static auto score_kernel(const InkAttn& a) { return a.dim == 128 ? score_kernel_lh<4>(a) : score_kernel_lh<2>(a); }

// ink_score_kernel()'s steps for `rows` blocks of up to nk_max keys: kScoreSteps (a block 256 keys) when that still
// gives each multiprocessor kScoreFill blocks, else the most that do, down to 1 (a block 32 keys, the launch of a
// warp a step).  A short context gets the blocks to keep the card's multiprocessors busy (302 keys made 16 blocks
// of 256 for 68 multiprocessors), a long one a block's queries loaded for more keys.  A key's score is the same bits
// in every shape.  STRATA_INK_SCORE_STEPS=1, 2, 4 or 8 sets it (for poly_inkling2_attend_test).
constexpr int kScoreFill = 2;
static int score_steps(int rows, int nk_max) {
    static const int forced = [] {
        const int n = env::env_int_atoi_clamped("STRATA_INK_SCORE_STEPS", 0, INT_MIN, INT_MAX);
        return n == 1 || n == 2 || n == 4 || n == 8 ? n : 0;
    }();
    if (forced) return forced;
    int dev = 0, sms = 1;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return kScoreSteps;
    int steps = kScoreSteps;
    for (; steps > 1; steps /= 2) {
        const long long keys = (long long) kScoreWarps * kScoreKeys * steps;
        if ((long long) rows * ((nk_max + keys - 1) / keys) >= (long long) kScoreFill * sms) break;
    }
    return steps;
}

size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys) {
    // a head's scores, its softmax's norm, and its values' sums a block of the value kernel
    const int64_t block = (int64_t) value_warps(n_head, n_kv, dim) * kValueKeys;
    return (size_t) n_head * ((size_t) keys + 1 + (size_t) ((keys + block - 1) / block) * dim);
}

int ink_attend_parts(int n_head, int n_kv, int dim, int window, int64_t last) {
    const int nk_max = (int) (window > 0 ? std::min<int64_t>(window, last) : last);
    const int warps = value_warps(n_head, n_kv, dim);
    return (nk_max + warps * kValueKeys - 1) / (warps * kValueKeys);
}

// ink_attend(), or with rows ink_attend_rows()'s tokens over their own caches
static void attend(const InkAttn& a, const InkAttnRows* rows, void* stream) {
    if (a.rows <= 0) return;
    if (a.n_kv < 1 || a.n_head % a.n_kv != 0 || a.n_head / a.n_kv > kMaxPer || (a.dim != 64 && a.dim != 128) ||
        a.n_rel < 1 || a.n_rel > 32)
        throw std::invalid_argument("ink_attend: heads of 64 or 128 values, up to 4 on a key head, up to 32 relative "
                                    "values");
    // the most keys a query of the call reads: with the positions on the card, what the launches are sized for
    const int64_t last = a.hot_cap > 0 ? (int64_t) a.hot_cap : (a.at ? a.room : a.pos + a.rows);
    if (a.hot_cap == 0 && a.at && a.room < 1) throw std::invalid_argument("ink_attend: positions on the card need the rows to size for");
    const int nk_max = (int) (a.hot_cap > 0 ? a.hot_cap : (a.window > 0 ? std::min<int64_t>(a.window, last) : last));
    const int group = a.n_head / a.n_kv, warps = value_warps(a.n_head, a.n_kv, a.dim);
    const int n_parts = ink_attend_parts(a.n_head, a.n_kv, a.dim, a.window, last);
    const int score_blocks = (nk_max + kScoreWarps * kScoreKeys - 1) / (kScoreWarps * kScoreKeys);
    const size_t per = ink_attend_floats(a.n_head, a.n_kv, a.dim, nk_max);
    if (a.score_n < per) throw std::logic_error("ink_attend: the scores of one token do not fit the scratch");
    const int chunk = (int) std::min<size_t>(a.score_n / per, (size_t) a.rows);
    float* norm = a.score + (size_t) chunk * a.n_head * nk_max;
    float* parts = norm + (size_t) chunk * a.n_head;
    const size_t value_shared = (size_t) warps * group * a.dim * sizeof(float);
    for (int t0 = 0; t0 < a.rows; t0 += chunk) {
        const int m = std::min(chunk, a.rows - t0);
#if !defined(__HIPCC__)
        static const bool attn_win_on = env::env_flag_default("STRATA_INK_ATTN_WIN", true);
        const bool win_full = !rows && a.hot_cap == 0 && m >= 2 && m <= 8 && a.window == 0 && a.ring == 0 && attn_win_on;
        const bool score_win = win_full && !(a.kvq8 && a.int8_dot && nk_max >= kInt8From);
#else
        const bool win_full = false, score_win = false;
#endif
        if (rows)
            launch_pdl(a.kvq8   ? ink_score_rows_kernel<kKvQ8>
                       : a.kvq4 ? ink_score_rows_kernel<kKvQ4>
                       : a.kv8  ? ink_score_rows_kernel<kKvFp8>
                                : ink_score_rows_kernel<kKvF16>,
                       dim3(m * a.n_kv, score_blocks), dim3(kScoreWarps * 32), 0, cs(stream), a, t0, nk_max, *rows);
#if !defined(__HIPCC__)
        else if (score_win) {
            const int steps = score_steps(a.n_kv, nk_max), keys = kScoreWarps * kScoreKeys * steps;
            const size_t sm = (size_t) m * group * (size_t) (a.dim + 33) * sizeof(float);
            auto* k = a.dim == 128
                          ? (a.kvq8 ? ink_score_win_kernel<kKvQ8, 4>
                             : a.kvq4 ? ink_score_win_kernel<kKvQ4, 4>
                             : a.kv8 ? ink_score_win_kernel<kKvFp8, 4>
                                     : ink_score_win_kernel<kKvF16, 4>)
                          : (a.kvq8 ? ink_score_win_kernel<kKvQ8, 2>
                             : a.kvq4 ? ink_score_win_kernel<kKvQ4, 2>
                             : a.kv8 ? ink_score_win_kernel<kKvFp8, 2>
                                     : ink_score_win_kernel<kKvF16, 2>);
            launch_pdl(k, dim3(a.n_kv, (nk_max + keys - 1) / keys), dim3(kScoreWarps * 32), sm, cs(stream), a, t0, m,
                       nk_max, steps);
        }
#endif
        else {
            const int steps = score_steps(m * a.n_kv, nk_max), keys = kScoreWarps * kScoreKeys * steps;
            launch_pdl(score_kernel(a), dim3(m * a.n_kv, (nk_max + keys - 1) / keys), dim3(kScoreWarps * 32), 0,
                       cs(stream), a, t0, nk_max, steps);
        }
        launched("ink_score");
        launch_pdl(ink_softmax_kernel, dim3(m * a.n_head), dim3(kAttnThreads), 0, cs(stream), a, t0, nk_max, norm);
        launched("ink_softmax");
        if (rows)
            launch_pdl(a.kvq8   ? ink_value_rows_kernel<kKvQ8>
                       : a.kvq4 ? ink_value_rows_kernel<kKvQ4>
                       : a.kv8  ? ink_value_rows_kernel<kKvFp8>
                                : ink_value_rows_kernel<kKvF16>,
                       dim3(m * a.n_kv, n_parts), dim3(warps * 32), value_shared, cs(stream), a, t0, nk_max, parts,
                       n_parts, *rows);
#if !defined(__HIPCC__)
        else if (win_full)
            launch_pdl(a.kvq8  ? ink_value_win_kernel<kKvQ8>
                       : a.kvq4 ? ink_value_win_kernel<kKvQ4>
                       : a.kv8 ? ink_value_win_kernel<kKvFp8>
                               : ink_value_win_kernel<kKvF16>,
                       dim3(a.n_kv, n_parts), dim3(warps * 32), value_shared, cs(stream), a, t0, m, nk_max, parts,
                       n_parts);
#endif
        else
            launch_pdl(a.kvq8  ? ink_value_kernel<kKvQ8>
                       : a.kvq4 ? ink_value_kernel<kKvQ4>
                       : a.kv8 ? ink_value_kernel<kKvFp8>
                               : ink_value_kernel<kKvF16>, dim3(m * a.n_kv, n_parts),
                       dim3(warps * 32), value_shared, cs(stream), a, t0, nk_max, parts, n_parts);
        launched("ink_value");
        if (rows)
            launch_pdl(ink_join_rows_kernel, dim3(m * a.n_head), dim3(128), 0, cs(stream), a, t0, parts, n_parts, norm,
                       *rows);
        else
            launch_pdl(ink_join_kernel, dim3(m * a.n_head), dim3(128), 0, cs(stream), a, t0, parts, n_parts, norm);
        launched("ink_join");
    }
}

#if !defined(__HIPCC__)
// ink_attend_batch() on Turing, fp16 caches: ink_mma75_kernel, or ink_flash75_kernel with STRATA_INK_MMA75=0.  On
// upstream's accuracy check (3 prompts of 302 to 8,192 tokens, 64 tokens, 3 files) ink_mma75_kernel's most likely
// token is ink_flash75_kernel's greedy answer at 98.3% of the steps and attend_batch()'s at 98.4%.
static bool flash75(const InkAttn& a, int per, void* stream) {
    static const bool mma = env::env_flag_default("STRATA_INK_MMA75", true);
    if (mma) {
        const auto launch = [&](auto kernel, int g) {
            kernel<<<dim3(grid((size_t) a.rows, mma75_tokens(g)), a.n_kv), kMma75Warps * 32, 0, cs(stream)>>>(a);
        };
        switch (per) {
            case 1: launch(ink_mma75_kernel<1>, 1); break;
            case 2: launch(ink_mma75_kernel<2>, 2); break;
            case 3: launch(ink_mma75_kernel<3>, 3); break;
            default: launch(ink_mma75_kernel<4>, 4); break;
        }
        launched("ink_mma75");
        return true;
    }
    const auto launch = [&](auto kernel, size_t smem, int g) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess) throw std::runtime_error(std::string("ink_attend_batch: shared memory: ") + cudaGetErrorString(e));
        kernel<<<dim3(grid((size_t) a.rows, kFlash75Tokens), a.n_kv), kFlash75Tokens / 16 * g * 32, smem, cs(stream)>>>(a);
    };
    switch (per) {
        case 1: launch(ink_flash75_kernel<1>, flash75_smem<1>(), 1); break;
        case 2: launch(ink_flash75_kernel<2>, flash75_smem<2>(), 2); break;
        case 3: launch(ink_flash75_kernel<3>, flash75_smem<3>(), 3); break;
        default: launch(ink_flash75_kernel<4>, flash75_smem<4>(), 4); break;
    }
    launched("ink_flash75");
    return true;
}
#endif

void ink_attend(const InkAttn& a, void* stream) { attend(a, nullptr, stream); }

void ink_attend_rows(const InkAttn& a, const InkAttnRows& c, void* stream) {
    if (a.rows > kInkRows || !a.at || a.q8) throw std::invalid_argument("ink_attend_rows: 1 to kInkRows tokens, positions on the card, no q8");
    for (int t = 0; t < a.rows; ++t)
        if (c.parts[t] < 1 || c.parts[t] > ink_attend_parts(a.n_head, a.n_kv, a.dim, a.window, a.room))
            throw std::invalid_argument("ink_attend_rows: a token's parts are more than the launch's");
    attend(a, &c, stream);
}

#if defined(__HIPCC__)
// Whether the current card is gfx12, whose instructions ink_wmma_kernel has.  The arch macros are the device pass's
// alone, so the host asks the card, once a device.
static bool ink_wmma_card() {
    static std::atomic<int> cards[16] = {};   // a device's: 1 gfx12, 2 not, 0 not yet asked
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        return false;
    }
    int card = cards[dev].load(std::memory_order_relaxed);
    if (!card) {
        cudaDeviceProp p{};
        const bool gfx12 = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                           strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        (void) cudaGetLastError();
        card = gfx12 ? 1 : 2;
        cards[dev].store(card, std::memory_order_relaxed);
    }
    return card == 1;
}
#endif

bool ink_attend_batch(const InkAttn& a, void* stream) {
#if defined(__HIPCC__)
    // RDNA4's matrix cores (ink_wmma_kernel): fp16 caches, Inkling 2 Mini's heads (128 values, 3 on a key head, 16
    // relative values), positions on the host, no q8 output and no Q8_0 cache (PR 214's rows go to attend_batch()).  Elsewhere, or with STRATA_INK_FLASH=0, attend_batch()'s path.
    if (a.rows <= 0) return true;
    static const bool off = !env::env_flag_default("STRATA_INK_FLASH", true);
    if (off || a.kv8 || a.kvq8 || a.kvq4 || a.dim != kWmDim || a.n_rel != kWmRel || a.n_kv < 1 || a.n_head != kWmPer * a.n_kv || a.at || a.q8 ||
        !ink_wmma_card())
        return false;
    ink_wmma_kernel<<<dim3(grid((size_t) a.rows, kWmTokens), a.n_kv), kWmWarps * WARP, 0, cs(stream)>>>(a);
    launched("ink_wmma");
    return true;
#else
    return ink_attend_batch_rows(a, stream, 0);
#endif
}

#if !defined(__HIPCC__)
namespace {

int flash_ptx() {
    static const int ptx = [] {
        cudaFuncAttributes f{};
        return cudaFuncGetAttributes(&f, ink_flash_kernel<1, false>) == cudaSuccess ? f.ptxVersion : 0;
    }();
    return ptx;
}

bool flash_lean() {   // ink_flash_kernel's LEAN on sm_80 (A100 class) only: the card it was faster on
    static std::atomic<int> cache[64] = {};   // 0: unqueried, 1: false, 2: true
    int dev = -1;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess || dev < 0) {
        if (derr != cudaSuccess) (void) cudaGetLastError();
        return false;
    }
    if (dev < 64) {
        int c = cache[dev].load(std::memory_order_relaxed);
        if (c == 0) {
            int major = 0, minor = 0;
            const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
            if (!ok) (void) cudaGetLastError();
            c = (ok && major == 8 && minor == 0) ? 2 : 1;
            cache[dev].store(c, std::memory_order_relaxed);
        }
        return c == 2;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major == 8 && minor == 0;
}

bool flash_fast() {   // STRATA_FAST_ATTN=1: ink_fast_kernel for full layers (opt-in, other bits)
    static const bool fast = [] {
        const bool on = env::env_flag_default("STRATA_FAST_ATTN", false, env::BoolParse::OneFirst);
        if (on) std::fprintf(stderr, "strata: STRATA_FAST_ATTN=1: Inkling 2's full layers read prompts on ink_fast_kernel (other bits)\n");
        return on;
    }();
    return fast;
}

// the query heads on a key head when ink_attend_batch() takes the call at all, else 0
int flash_per(const InkAttn& a) {
    static const bool off = !env::env_flag_default("STRATA_INK_FLASH", true);
    const int per = a.n_kv > 0 && a.n_head % a.n_kv == 0 ? a.n_head / a.n_kv : 0;
    if (off || a.dim != 128 || a.n_rel != kFlashRel || per < 1 || per > kMaxPer || a.at || a.q8) return 0;
    return per;
}

constexpr int kFlashSizes[] = {64, 48, 32};   // ink_flash_kernel's TOKENS without LEAN, main's first

int flash_size_index(int tokens) { return tokens == 64 ? 0 : tokens == 48 ? 1 : 2; }

template <int G, int T> void* flash_fn() { return reinterpret_cast<void*>(ink_flash_kernel<G, false, T>); }

void* flash_kernel(int g, int tokens) {   // ink_flash_kernel<g, false, tokens>
    static void* const fns[4][3] = {{flash_fn<1, 64>(), flash_fn<1, 48>(), flash_fn<1, 32>()},
                                    {flash_fn<2, 64>(), flash_fn<2, 48>(), flash_fn<2, 32>()},
                                    {flash_fn<3, 64>(), flash_fn<3, 48>(), flash_fn<3, 32>()},
                                    {flash_fn<4, 64>(), flash_fn<4, 48>(), flash_fn<4, 32>()}};
    return fns[g - 1][flash_size_index(tokens)];
}

// The kernel's shared memory set (once a kernel and device), and its blocks a multiprocessor
int flash_resident(int g, int tokens) {
    constexpr int kDevs = 16;
    static std::atomic<int> cache[kDevs][4][3] = {};   // 0: not asked yet; else 1 + blocks
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::atomic<int>* c = dev >= 0 && dev < kDevs ? &cache[dev][g - 1][flash_size_index(tokens)] : nullptr;
    if (c && c->load(std::memory_order_relaxed) > 0) return c->load(std::memory_order_relaxed) - 1;
    void* fn = flash_kernel(g, tokens);
    const size_t smem = flash_smem(g, false, tokens);
    const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (e != cudaSuccess) throw std::runtime_error(std::string("ink_attend_batch: shared memory: ") + cudaGetErrorString(e));
    int n = 0;
#if defined(__HIP__)
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, fn, tokens / 16 * g * 32, smem) != cudaSuccess) n = 0;
#else
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fn, tokens / 16 * g * 32, smem) != cudaSuccess) n = 0;
#endif
    if (c) c->store(1 + n, std::memory_order_relaxed);
    return n;
}

int flash_sms() {
    int dev = 0, n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    return cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess ? n : 0;
}

// The rows a block for a call ink_flash_kernel without LEAN takes: STRATA_INK_FLASH_TOKENS=64/48/32 fixes them (64:
// main's shape); else the size whose launch ends soonest by its waves: blocks over the multiprocessors' resident
// slots, rounded up, times a block's time against one of 64 rows (kFlashCost, measured on an RTX 5080 Laptop at 2K to
// 32K keys: a block of 48 takes 0.9 of one of 64, as nvcc gives both 168 registers, and one of 32 0.65).  Another size
// than 64 is taken only when that is at least kFlashGain less, so a card whose last wave is full or nearly so keeps
// 64.  Inkling 2 Mini's 1,024-row calls (128 blocks of 64, one a multiprocessor) move to 48 on 59 to 63
// multiprocessors (a third wave of 64 nearly empty), 88 to 127 and 176 to 199, and keep 64 elsewhere.
int flash_pick(const InkAttn& a, int per) {
    static const int fixed = [] {
        const int t = env::env_int_atoi_clamped("STRATA_INK_FLASH_TOKENS", 0, INT_MIN, INT_MAX);
        return t == 64 || t == 48 || t == 32 ? t : 0;
    }();
    if (fixed) return fixed;
    constexpr double kFlashCost[] = {1.0, 0.9, 0.65}, kFlashGain = 0.05;   // kFlashSizes' blocks
    const int sms = flash_sms();
    if (sms < 1 || a.rows <= 0) return 64;
    double best = 0.0, main_cost = 0.0;
    int pick = 64;
    for (int i = 0; i < 3; ++i) {
        const int t = kFlashSizes[i], res = flash_resident(per, t);
        if (res < 1) continue;
        const long long blocks = (long long) grid((size_t) a.rows, t) * a.n_kv, slots = (long long) sms * res;
        const double cost = (double) ((blocks + slots - 1) / slots) * res * kFlashCost[i];
        if (t == 64) {
            main_cost = best = cost;
        } else if (main_cost > 0.0 && cost < best && cost <= main_cost * (1.0 - kFlashGain)) {
            best = cost;
            pick = t;
        }
    }
    return pick;
}

// whether the call goes to ink_flash_kernel without LEAN (not Turing's kernel, LEAN's or ink_fast_kernel)
bool flash_sized(const InkAttn& a, int per) {
    return per > 0 && flash_ptx() >= 80 && !flash_lean() && !(flash_fast() && a.window <= 0 && !a.kvq8 && !a.kvq4);
}

}  // namespace

int ink_flash_tokens(const InkAttn& a) {
    if (a.rows <= 0) return 0;
    const int per = flash_per(a);
    return flash_sized(a, per) ? flash_pick(a, per) : 0;
}
#else
int ink_flash_tokens(const InkAttn&) { return 0; }
#endif

bool ink_attend_batch_rows(const InkAttn& a, void* stream, int tokens) {
#if defined(__HIPCC__)
    if (tokens == 64 || tokens == 48 || tokens == 32) return false;   // no ink_flash_kernel on HIP
    return ink_attend_batch(a, stream);
#else
    if (a.rows <= 0) return true;
    const int per = flash_per(a);
    if (per == 0) return false;
    const int ptx = flash_ptx();
    // Turing: ink_flash75_kernel reads fp16 caches only (FP8 and Q8_0 rows go to attend_batch())
    if (ptx < 80) return ptx >= 75 && !a.kv8 && !a.kvq8 && !a.kvq4 && flash75(a, per, stream);
    const bool lean = flash_lean();
    const auto launch = [&](auto kernel, int g, bool ln) {
        const int t = flash_tokens(ln);
        const size_t smem = flash_smem(g, ln, t);
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess) throw std::runtime_error(std::string("ink_attend_batch: shared memory: ") + cudaGetErrorString(e));
        kernel<<<dim3(grid((size_t) a.rows, t), a.n_kv), t / 16 * g * 32, smem, cs(stream)>>>(a);
    };
    if (flash_fast() && a.window <= 0 && !a.kvq8 && !a.kvq4) {   // ink_fast_kernel reads fp16 and FP8 caches
        // HACC where the tensor cores sum fp16 products into floats at half rate: all but sm_80, sm_90 and sm_100,
        // whose whitepapers give the same dense FP16 TFLOPS with FP32 accumulation as with FP16
        static std::atomic<int> hacc_cache[64] = {};   // 0: unqueried, 1: false, 2: true
        bool hacc = true;
        int hdev = -1;
        const cudaError_t hderr = cudaGetDevice(&hdev);
        if (hderr != cudaSuccess || hdev < 0) {
            if (hderr != cudaSuccess) (void) cudaGetLastError();
        } else if (hdev < 64) {
            int hc = hacc_cache[hdev].load(std::memory_order_relaxed);
            if (hc == 0) {
                int major = 0, minor = 0;
                const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, hdev) == cudaSuccess &&
                                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, hdev) == cudaSuccess;
                if (!ok) (void) cudaGetLastError();
                const bool use_hacc = !ok || !((major == 8 && minor == 0) || major == 9 || major == 10);
                hc = use_hacc ? 2 : 1;
                hacc_cache[hdev].store(hc, std::memory_order_relaxed);
            }
            hacc = (hc == 2);
        } else {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, hdev) == cudaSuccess &&
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, hdev) == cudaSuccess) {
                hacc = !((major == 8 && minor == 0) || major == 9 || major == 10);
            } else {
                (void) cudaGetLastError();
            }
        }
        const auto run = [&](auto kernel, int g) {
            kernel<<<dim3(grid((size_t) a.rows, fast_tokens(g)), a.n_kv), kFastThreads, 0, cs(stream)>>>(a);
        };
        switch (per * 2 + hacc) {
            case 2: run(ink_fast_kernel<1, false>, 1); break;
            case 3: run(ink_fast_kernel<1, true>, 1); break;
            case 4: run(ink_fast_kernel<2, false>, 2); break;
            case 5: run(ink_fast_kernel<2, true>, 2); break;
            case 6: run(ink_fast_kernel<3, false>, 3); break;
            case 7: run(ink_fast_kernel<3, true>, 3); break;
            case 8: run(ink_fast_kernel<4, false>, 4); break;
            default: run(ink_fast_kernel<4, true>, 4); break;
        }
        launched("ink_fast");
        return true;
    }
    if (lean) {
        switch (per) {
            case 1: launch(ink_flash_kernel<1, true>, 1, true); break;
            case 2: launch(ink_flash_kernel<2, true>, 2, true); break;
            case 3: launch(ink_flash_kernel<3, true>, 3, true); break;
            default: launch(ink_flash_kernel<4, true>, 4, true); break;
        }
        launched("ink_flash");
        return true;
    }
    // without LEAN: the rows a block by the card's last wave (flash_pick()), or `tokens`; the same bits each way
    if (tokens != 64 && tokens != 48 && tokens != 32) tokens = flash_pick(a, per);
    flash_resident(per, tokens);   // sets the kernel's shared memory
    InkAttn arg = a;
    void* args[] = {&arg};
    (void) cudaLaunchKernel(flash_kernel(per, tokens), dim3(grid((size_t) a.rows, tokens), a.n_kv),
                            dim3(tokens / 16 * per * 32), args, flash_smem(per, false, tokens),
                            cs(stream));   // as a <<<>>> launch: an error shows at the next check
    launched("ink_flash");
    return true;
#endif
}

void ink_attend_chunk(const InkAttn& a, void* stream) {
    if (a.rows <= 0) return;
    if (!a.chunk_ml || a.chunk_end <= a.chunk_start || a.n_kv < 1 || a.n_head % a.n_kv != 0 || a.dim <= 0 ||
        a.dim % WARP != 0 || a.dim / WARP > kLaneHalves)
        throw std::invalid_argument("ink_attend_chunk: invalid chunk or head geometry");
#if !defined(__HIPCC__)
    const int per = flash_per(a);
    if (per > 0 && flash_ptx() >= 80 && a.rows >= 16 && a.window <= 0 && !a.kv8 && !a.kvq8 && !a.kvq4 &&
        (a.chunk_start % kFlashKeys) == 0) {
        const auto run = [&](auto kernel, int g) {
            kernel<<<dim3(grid((size_t) a.rows, fast_tokens(g)), a.n_kv), kFastThreads, 0, cs(stream)>>>(a);
        };
        switch (per) {
            case 1: run(ink_fast_kernel<1, false, true>, 1); break;
            case 2: run(ink_fast_kernel<2, false, true>, 2); break;
            case 3: run(ink_fast_kernel<3, false, true>, 3); break;
            default: run(ink_fast_kernel<4, false, true>, 4); break;
        }
        launched("ink_attend_chunk(fast)");
        return;
    }
#endif
    ink_chunk_attend_kernel<<<dim3((unsigned) a.n_head, (unsigned) a.rows), WARP, 0, cs(stream)>>>(a);
    launched("ink_attend_chunk");
}

bool ink_kv8_ok() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool ok = [] {
        cudaFuncAttributes f{};
        return env::env_flag_default("STRATA_INK_FLASH", true) &&
               cudaFuncGetAttributes(&f, ink_flash_kernel<1, false>) == cudaSuccess && f.ptxVersion >= 80;
    }();
    return ok;
#endif
}

}  // namespace strata::poly
