// src/poly/inkling2_draft.cu - Inkling 2 DSpark, Markov head screening, and DFlash2 drafter kernels.
#include "inkling2_internal.cuh"

namespace strata::poly {
using namespace ink_detail;

// ---- the DSpark drafter's kernels (Inkling2::guess_block(), ds_commit()) ----
//
// The drafter's forward (the features' mixes, the context keys and values, the block of the anchor and mask rows, the
// Markov head's recurrence and its fold into the output matrix) follows Basalt's src/models/inkling2/dspark.cpp and
// kernels/dspark.cu (github.com/jesdga95/basalt), which follow vLLM's Inkling 2 DSpark draft (Apache-2.0); the kernels
// here are this engine's own.  Basalt is under the MIT license:
// MIT License
// Copyright (c) 2026 Jesús Gulfo
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

namespace {

constexpr int kDsHead = 128;   // a drafter head's values

__device__ __forceinline__ float ds_bf16(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }

__device__ __forceinline__ long long ds_pos(const DsPos& p, int t) { return p.at ? p.at[2 * t] : p.pos0 + t; }

// row t (blockIdx.x), mix j (blockIdx.y): v = sum_k alpha[j][k] f_k, then rms(v) * norm[j]; mixes 0..2 to out, mix 3 to
// the ring row of the row's position
__global__ void ds_mix_kernel(DsMix m, int n, int rows, float eps) {
    __shared__ float part[32];
    extern __shared__ float v[];
    const int t = blockIdx.x, j = blockIdx.y;
    const float* a = m.alpha + j * 4;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) x += a[k] * m.tap[(size_t) k * m.tap_stride + (size_t) t * n + i];
        v[i] = x;
        ss += x * x;
    }
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n + eps);
    float* out = j < 3 ? m.out + ((size_t) j * rows + t) * n
                       : m.ring + (size_t) (ds_pos(m.pos, t) % m.ring_rows) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = v[i] * scale * m.norm[j][i];
}

// row t (blockIdx.x), head h (blockIdx.y), a thread a value: x's head RMS-normed with w, then rotated at the row's
// position (NeoX halves, base theta); into the fp16 cache's cell of the position, or back into x.  With v, v's head
// goes to its cache too.
__global__ void ds_rope_kernel(float* x, int heads, const float* __restrict__ w, float eps, float theta, DsPos p,
                               __half* cache, long long cap, const float* v, __half* vcache, long long* tags) {
    __shared__ float part[kDsHead / 32];
    __shared__ float y[kDsHead];
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float* row = x + ((size_t) t * heads + h) * kDsHead;
    const float xi = row[i];
    const float scale = 1.0f / sqrtf(block_sum(xi * xi, part) / (float) kDsHead + eps);
    y[i] = xi * scale * w[i];
    __syncthreads();
    const long long pos = ds_pos(p, t);
    const int half = kDsHead / 2, k = i % half;
    const float freq = powf(theta, -2.0f * (float) k / (float) kDsHead), ang = (float) pos * freq;
    const float c = cosf(ang), s = sinf(ang);
    const float out = i < half ? y[i] * c - y[i + half] * s : y[i - half] * s + y[i] * c;
    if (!cache) {
        row[i] = out;
        return;
    }
    const size_t cell = (size_t) (pos % cap) * heads * kDsHead + (size_t) h * kDsHead + i;
    cache[cell] = __float2half(out);
    if (v) vcache[cell] = __float2half(v[((size_t) t * heads + h) * kDsHead + i]);
    if (tags && h == 0 && i == 0) tags[pos % cap] = pos;
}

// row t (blockIdx.x), head h (blockIdx.y < heads: Q; else K/V): fused ds_rope(q) + ds_rope(k, v)
__global__ void ds_rope_qkv_kernel(float* q, float* k, const float* v, int heads, int kv_heads,
                                   const float* __restrict__ qw, const float* __restrict__ kw, float eps, float theta,
                                   DsPos p, __half* kcache, __half* vcache, long long cap, long long* tags) {
    __shared__ float part[kDsHead / 32];
    __shared__ float y[kDsHead];
    const int t = blockIdx.x, b = blockIdx.y, i = threadIdx.x;
    const bool is_q = b < heads;
    const int h = is_q ? b : b - heads;
    const int nh = is_q ? heads : kv_heads;
    float* row = (is_q ? q : k) + ((size_t) t * nh + h) * kDsHead;
    const float* w = is_q ? qw : kw;
    const float xi = row[i];
    const float scale = 1.0f / sqrtf(block_sum(xi * xi, part) / (float) kDsHead + eps);
    y[i] = xi * scale * w[i];
    __syncthreads();
    const long long pos = ds_pos(p, t);
    const int half = kDsHead / 2, idx = i % half;
    const float freq = powf(theta, -2.0f * (float) idx / (float) kDsHead), ang = (float) pos * freq;
    const float c = cosf(ang), s = sinf(ang);
    const float out = i < half ? y[i] * c - y[i + half] * s : y[i - half] * s + y[i] * c;
    if (is_q) {
        row[i] = out;
        return;
    }
    const size_t cell = (size_t) (pos % cap) * kv_heads * kDsHead + (size_t) h * kDsHead + i;
    kcache[cell] = __float2half(out);
    if (v) vcache[cell] = __float2half(v[((size_t) t * kv_heads + h) * kDsHead + i]);
    if (tags && h == 0 && i == 0) tags[pos % cap] = pos;
}

// The block's attention, the keys split among blocks so that a long context is read at once: block (g, s) takes kv
// head g's query rows (block row t's head g * grp + k as row t * grp + k, one warp per query row) over split s of
// [lo, hi) with online softmax, zero shared memory and zero per-tile barriers; ds_join_kernel joins the splits.
constexpr int kDsRows = 32;    // a kv head's query rows at most: 8 block rows of 4 heads (32 heads, 8 kv heads)
constexpr int kDsTile = 32;    // split alignment in keys
constexpr int kDsSplits = 64;  // splits at most
constexpr int kDsPart = kDsHead + 2;   // a row's part: its values' weighted sum, its max, its sum

__device__ __forceinline__ void ds_span(const DsPos& p, int nb, int window, long long& lo, long long& nk, int& per) {
    const long long p0 = ds_pos(p, 0);
    lo = window > 0 ? max(0LL, p0 - window) : 0LL;
    nk = p0 + nb - lo;
    per = (int) (((nk + kDsSplits - 1) / kDsSplits + kDsTile - 1) / kDsTile * kDsTile);
}

constexpr int kDsSmTile = 16;

template <bool HAS_TAGS>
__global__ void __launch_bounds__(1024) ds_part_kernel(const float* q, const __half* keys, const __half* vals,
                                                      const long long* tags, long long cap, DsPos p, int nb,
                                                      int window, int heads, int kv_heads, float scale, float* part) {
    const int g = int(blockIdx.x), s = int(blockIdx.y), lane = int(threadIdx.x), r = int(threadIdx.y);
    const int grp = heads / kv_heads, R = nb * grp;
    long long lo, nk;
    int per;
    ds_span(p, nb, window, lo, nk, per);
    const long long k0 = (long long) s * per;
    if (k0 >= nk) return;
    const long long k1 = min(nk, k0 + per);
    const float* qr = q + ((size_t) (r / grp) * heads + g * grp + r % grp) * kDsHead + lane * 4;
    const float q0 = r < R ? qr[0] * scale : 0.0f;
    const float q1 = r < R ? qr[1] * scale : 0.0f;
    const float q2 = r < R ? qr[2] * scale : 0.0f;
    const float q3 = r < R ? qr[3] * scale : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const size_t cell_stride = (size_t) kv_heads * kDsHead, g_off = (size_t) g * kDsHead;
    const int tid = r * 32 + lane, nthreads = int(blockDim.y) * 32;
    __shared__ __align__(16) __half sk[kDsSmTile][kDsHead];
    __shared__ __align__(16) __half sv[kDsSmTile][kDsHead];
    __shared__ long long s_cell[HAS_TAGS ? kDsSmTile : 1];
    __shared__ uint8_t s_valid[HAS_TAGS ? kDsSmTile : 1];
    const bool direct = !HAS_TAGS && (lo + k1 <= cap);
    for (long long kt = k0; kt < k1; kt += kDsSmTile) {
        const int n_t = (int) min((long long) kDsSmTile, k1 - kt);
        if constexpr (HAS_TAGS) {
            if (tid < kDsSmTile) {
                if (tid < n_t) {
                    const long long au = lo + kt + tid;
                    const long long cu = au % cap;
                    s_cell[tid] = cu;
                    s_valid[tid] = (tags[cu] == au) ? 1 : 0;
                } else {
                    s_valid[tid] = 0;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < n_t * (kDsHead / 8); idx += nthreads) {
                const int u = idx >> 4, v8 = (idx & 15) * 8;
                if (s_valid[u]) {
                    const size_t o = (size_t) s_cell[u] * cell_stride + g_off + v8;
                    *reinterpret_cast<uint4*>(&sk[u][v8]) = *reinterpret_cast<const uint4*>(keys + o);
                    *reinterpret_cast<uint4*>(&sv[u][v8]) = *reinterpret_cast<const uint4*>(vals + o);
                }
            }
        } else {
            for (int idx = tid; idx < n_t * (kDsHead / 8); idx += nthreads) {
                const int u = idx >> 4, v8 = (idx & 15) * 8;
                const long long au = lo + kt + u;
                const long long cu = direct ? au : (au % cap);
                const size_t o = (size_t) cu * cell_stride + g_off + v8;
                *reinterpret_cast<uint4*>(&sk[u][v8]) = *reinterpret_cast<const uint4*>(keys + o);
                *reinterpret_cast<uint4*>(&sv[u][v8]) = *reinterpret_cast<const uint4*>(vals + o);
            }
        }
        __syncthreads();
        if (r < R) {
            float ds[kDsSmTile];
            float tm = m;
#pragma unroll
            for (int u = 0; u < kDsSmTile; ++u) {
                const bool ok = HAS_TAGS ? (s_valid[u] != 0) : (u < n_t);
                if (ok) {
                    const __half2* kp = reinterpret_cast<const __half2*>(&sk[u][lane * 4]);
                    const float2 kf0 = __half22float2(kp[0]), kf1 = __half22float2(kp[1]);
                    const float d = warp_sum(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);
                    ds[u] = d;
                    tm = fmaxf(tm, d);
                } else {
                    ds[u] = -INFINITY;
                }
            }
            if (tm > -INFINITY) {
                const float keep = m == -INFINITY ? 0.0f : expf(m - tm);
                l *= keep;
                a0 *= keep, a1 *= keep, a2 *= keep, a3 *= keep;
                m = tm;
#pragma unroll
                for (int u = 0; u < kDsSmTile; ++u) {
                    const bool ok = HAS_TAGS ? (s_valid[u] != 0) : (u < n_t);
                    if (ok) {
                        const float w = expf(ds[u] - m);
                        l += w;
                        const __half2* vp = reinterpret_cast<const __half2*>(&sv[u][lane * 4]);
                        const float2 vf0 = __half22float2(vp[0]), vf1 = __half22float2(vp[1]);
                        a0 += w * vf0.x;
                        a1 += w * vf0.y;
                        a2 += w * vf1.x;
                        a3 += w * vf1.y;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (r >= R) return;
    float* out = part + ((size_t) g * kDsSplits + s) * kDsRows * kDsPart + r * kDsPart;
    out[lane * 4 + 0] = a0;
    out[lane * 4 + 1] = a1;
    out[lane * 4 + 2] = a2;
    out[lane * 4 + 3] = a3;
    if (lane == 0) out[kDsHead] = m, out[kDsHead + 1] = l;
}

// query row t (blockIdx.x), head h (blockIdx.y), a thread a value: the splits' parts joined (+ optional q8_1)
__global__ void ds_join_kernel(const float* part, DsPos p, int nb, int window, int heads, int kv_heads, float* out,
                               QB* q8) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, grp = heads / kv_heads;
    long long lo, nk;
    int per;
    ds_span(p, nb, window, lo, nk, per);
    const int ns = (int) ((nk + per - 1) / per);
    const size_t step = (size_t) kDsRows * kDsPart;
    const float* in = part + (size_t) (h / grp) * kDsSplits * step + (size_t) (t * grp + h % grp) * kDsPart;
    float m = -INFINITY;
    for (int s = 0; s < ns; ++s) m = fmaxf(m, in[s * step + kDsHead]);
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float ms = in[s * step + kDsHead];
        const float w = ms == -INFINITY ? 0.0f : expf(ms - m);   // a split of cells that hold other positions
        l += w * in[s * step + kDsHead + 1];
        a += w * in[s * step + d];
    }
    const float y = l > 0.0f ? a / l : 0.0f;
    const int idx = ((t * heads + h) * kDsHead + d);
    out[idx] = y;
    if (q8) q8_put(q8, idx, y);
}

__global__ void ds_swiglu_kernel(float* g, const float* __restrict__ u, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

// The block's inputs beside its first row: rows 1 .. nb - 1 of x the mask; the Markov head's start (its state zeros,
// the anchor *token as the token before the first guess) and its context, the ring row of the position before the
// block's
__global__ void ds_block_in_kernel(float* x, const float* __restrict__ mask, int n, int nb, DsPos p,
                                   const long long* token, float* state, int rank, int32_t* prev,
                                   const float* ring, int ring_rows, float* ctx, bool multi_mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int r = 1; r < nb; ++r) x[(size_t) r * n + i] = mask[(multi_mask ? (size_t) (r - 1) * n : 0) + i];
    ctx[i] = ring[(size_t) ((ds_pos(p, 0) - 1) % ring_rows) * n + i];
    if (i < rank) state[i] = 0.0f;
    if (i == 0) *prev = (int32_t) *token;
}

// [state ; w1's row of the token before] (rank + rank values), the token *prev
__global__ void ds_markov_in_kernel(const float* __restrict__ state, const uint16_t* __restrict__ w1,
                                    const int32_t* __restrict__ prev, float* in, int rank) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    in[r] = state[r];
    in[rank + r] = ds_bf16(w1[(size_t) *prev * rank + r]);
}

// raw = a + b + c + d; gate = sigmoid(raw[0:r]), state = gate * state + (1 - gate) * tanh(raw[r:2r]),
// latent = tanh(raw[2r:3r])
__global__ void ds_markov_step_kernel(const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                                      const float* __restrict__ bias, const float* __restrict__ sp, float* state,
                                      float* latent, int rank) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    const auto raw = [&](int k) { return ctx_h[k] + ctx_f[k] + bias[k] + sp[k]; };
    const float gate = 1.0f / (1.0f + expf(-raw(r)));
    state[r] = gate * state[r] + (1.0f - gate) * tanhf(raw(rank + r));
    latent[r] = tanhf(raw(2 * rank + r));
}

constexpr int kDsMarkovMaxRank = 512;
__global__ void __launch_bounds__(256) ds_markov_fused_kernel(
    const float* __restrict__ state_in, const uint16_t* __restrict__ w1, const int32_t* __restrict__ prev,
    const uint16_t* __restrict__ wsp, const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
    const float* __restrict__ bias, float* __restrict__ state_out, float* __restrict__ latent, QB* lat_q8, int rank) {
    __shared__ float s_in[2 * kDsMarkovMaxRank];
    __shared__ float s_sp[3][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = int(blockIdx.x) * 32;
    const int ptok = *prev;
    const uint16_t* w1_row = w1 + (size_t) ptok * rank;
    for (int k = tid; k < rank; k += 256) {
        s_in[k] = state_in[k];
        s_in[rank + k] = ds_bf16(w1_row[k]);
    }
    __syncthreads();
    const int n_in = 2 * rank;
    for (int idx = warp; idx < 96; idx += 8) {
        const int grp = idx >> 5, j = idx & 31;
        const int out_row = grp * rank + r0 + j;
        const uint16_t* wr = wsp + (size_t) out_row * n_in;
        float acc = 0.0f;
        for (int k = lane; k < n_in; k += 32) acc += ds_bf16(wr[k]) * s_in[k];
        acc = warp_sum(acc);
        if (lane == 0) s_sp[grp][j] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        const int r = r0 + lane;
        const float raw0 = ctx_h[r] + ctx_f[r] + bias[r] + s_sp[0][lane];
        const float raw1 = ctx_h[rank + r] + ctx_f[rank + r] + bias[rank + r] + s_sp[1][lane];
        const float raw2 = ctx_h[2 * rank + r] + ctx_f[2 * rank + r] + bias[2 * rank + r] + s_sp[2][lane];
        const float gate = 1.0f / (1.0f + expf(-raw0));
        state_out[r] = gate * s_in[r] + (1.0f - gate) * tanhf(raw1);
        const float lat = tanhf(raw2);
        latent[r] = lat;
        if (lat_q8) q8_put(lat_q8, r, lat);
    }
}

// A draft's pick in two launches: each block of the first takes a slice of the vocabulary, its scores
// cap tanh((base + fy + fb) / cap), and leaves its largest (the lowest id of equals) and its softmax sum against it;
// the second's one block joins the slices: the pick, its probability, and the pick as the next step's token.
constexpr int kDsPickBlocks = 128;

struct DsPart {
    float m, s;
    int id;
};

__global__ void ds_pick_part_kernel(const float* __restrict__ base, const float* __restrict__ fy,
                                    const float* __restrict__ fb, int n_keep, float cap, DsPart* part) {
    __shared__ float bm[256 / 32], bs[256 / 32];
    __shared__ int bi[256 / 32];
    const int per = (n_keep + gridDim.x - 1) / gridDim.x, v0 = blockIdx.x * per, v1 = min(n_keep, v0 + per);
    float m = -INFINITY, s = 0.0f;
    int id = 0x7fffffff;
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
        const float z = cap * tanhf((base[v] + fy[v] + fb[v]) / cap);
        if (z > m) {
            s = s * expf(m - z) + 1.0f;
            m = z;
            id = v;
        } else {
            s += expf(z - m);
        }
    }
    const auto join = [](float& m, float& s, int& id, float m2, float s2, int id2) {
        if (m2 > m || (m2 == m && id2 < id)) {
            s = (m == -INFINITY ? 0.0f : s * expf(m - m2)) + s2;
            m = m2;
            id = id2;
        } else if (m2 != -INFINITY) {
            s += s2 * expf(m2 - m);
        }
    };
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffff, m, o), s2 = __shfl_xor_sync(0xffffffff, s, o);
        const int id2 = __shfl_xor_sync(0xffffffff, id, o);
        join(m, s, id, m2, s2, id2);
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) bm[w] = m, bs[w] = s, bi[w] = id;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int) blockDim.x / 32; ++k) join(m, s, id, bm[k], bs[k], bi[k]);
        part[blockIdx.x] = {m, s, id};
    }
}

__global__ void ds_pick_join_kernel(const DsPart* __restrict__ part, int parts, Likeliest* out, int32_t* prev) {
    if (threadIdx.x != 0) return;
    float m = -INFINITY, s = 0.0f;
    int id = 0x7fffffff;
    for (int k = 0; k < parts; ++k) {
        const DsPart p = part[k];
        if (p.m > m || (p.m == m && p.id < id)) {
            s = (m == -INFINITY ? 0.0f : s * expf(m - p.m)) + p.s;
            m = p.m;
            id = p.id;
        } else if (p.m != -INFINITY) {
            s += p.s * expf(p.m - m);
        }
    }
    out->token = id;
    out->prob = 1.0f / s;
    *prev = id;
}

// fold rows' Q8_0 block b (values 32b .. 32b + 31 of each row) from 32 rows of the transposed fold, ft[k][v]
__global__ void ds_fold_q8_kernel(const float* __restrict__ ft, int n_rows, int blocks, int b, uint8_t* fold) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_rows) return;
    float x[32], amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        x[k] = ft[(size_t) k * n_rows + v];
        amax = fmaxf(amax, fabsf(x[k]));
    }
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* blk = fold + ((size_t) v * blocks + b) * 34;
    *(__half*) blk = __float2half(d);
#pragma unroll
    for (int k = 0; k < 32; ++k) blk[2 + k] = (uint8_t) (int8_t) roundf(x[k] * id);
}

// ---- the Markov head's pick, screened (ds_head_base(), ds_head_pick()) ----
//
// Basalt's include/basalt/kernels/head_proxy.cuh and src/models/inkling2/kernels/dspark.cu (MIT, the notice above):
// draft i's scores l[v] = cap tanh((head_v . h_i + fold_v . lat_i + fold_b[v]) / cap) are first scored from 2-bit
// copies of the head's and the fold's rows (the head term once for all the block's rows, the fold term a guess), each
// tile of 32 copy rows keeps its best kScrPer and its softmax partial; the rows within kScrDelta of the best are then
// scored exactly from their Q8_0 rows and the exact best is the guess.  The copy holds the tokens transposed over its
// tiles (copy row r is token (r % 32) T + r / 32, T the tiles), so that a tokenizer's frequent tokens, which sit
// together, fall in different tiles.

constexpr int kScrPer = 4;          // candidates a tile keeps
constexpr int kScrMaxCand = 64;     // rows scored exactly at most
constexpr float kScrDelta = 5.0f;   // a row is scored exactly when its copy's score is within this of the best
constexpr int kDsDraftsMax = 7;

__host__ __device__ inline int64_t scr_tiles(int64_t n) { return (n + 31) / 32; }
__host__ __device__ constexpr int scr_nw4(int n_in) { return n_in / 64; }   // uint4 words of a copy row
inline size_t scr_bytes(int64_t n, int n_in) { return (size_t) scr_tiles(n) * scr_nw4(n_in) * 32 * (16 + 4); }
inline uint16_t* scr_scales(const void* copy, int64_t n, int n_in) {
    return (uint16_t*) ((char*) copy + (size_t) scr_tiles(n) * scr_nw4(n_in) * 32 * 16);
}
__host__ __device__ __forceinline__ int64_t scr_token(int64_t r, int64_t tiles) { return (r & 31) * tiles + (r >> 5); }

__device__ __forceinline__ int scr_level(float w, float sh) { return min(3, max(0, (int) floorf(w / sh + 2.0f))); }

// A 32-weight group's scale for four levels: of a few candidates, the one of least squared error, then stretched by
// sqrt(|w|^2 / <w, w_hat>) (the least-squares copy scores the rows near the best low)
__device__ __forceinline__ __half scr_fit(const float* w, float& sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) scr_level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = s;
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) scr_level(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));
    return hs;
}

__device__ __forceinline__ void scr_k4_sc(int sb, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (sb < 4) {
        sc = q[sb] & 63u;
        m = q[sb + 4] & 63u;
    } else {
        sc = (q[sb + 4] & 0x0Fu) | ((q[sb - 4] & 0xC0u) >> 2);
        m = (q[sb + 4] >> 4) | ((q[sb] & 0xC0u) >> 2);
    }
}

// a thread a 32-weight group g of copy row `row`: its token's Q8_0 / Q4_K / Q5_K group into the copy
template <int N_IN>
__global__ void scr_pack_kernel(const uint8_t* __restrict__ w_raw, int64_t n_rows, uint4* __restrict__ wq,
                                uint16_t* __restrict__ sc, uint32_t type, const int32_t* __restrict__ shortlist) {
    constexpr int NB = N_IN / 32, kNw4 = scr_nw4(N_IN);
    const int64_t tiles = scr_tiles(n_rows);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 32 * NB) return;
    const int64_t row = i / NB, slot = scr_token(row, tiles);
    const int g = (int) (i % NB);
    if (slot >= n_rows) return;   // past the vocabulary (or shortlist): zeros, masked when scored
    const int64_t tok = shortlist ? (int64_t) shortlist[slot] : slot;
    float w[32];
    if (type == 13u) {   // Q5_K (256 values = 8 groups of 32, 176 bytes)
        const int blk_idx = g >> 3, sb = g & 7;
        const uint8_t* blk = w_raw + (tok * (N_IN / 256) + blk_idx) * 176;
        const float d = __half2float(*(const __half*) blk);
        const float dmin = __half2float(*(const __half*) (blk + 2));
        uint8_t s0, m0;
        scr_k4_sc(sb, blk + 4, s0, m0);
        const float dl = d * (float) s0, ml = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
        const uint8_t ul = (uint8_t) (1u << sb);
        const int shift = (sb & 1) ? 4 : 0;
        for (int l = 0; l < 32; ++l) {
            const int qv = ((qs[l] >> shift) & 0x0F) + ((qh[l] & ul) ? 16 : 0);
            w[l] = dl * (float) qv - ml;
        }
    } else if (type == 12u) {   // Q4_K (256 values = 8 groups of 32, 144 bytes)
        const int blk_idx = g >> 3, sb = g & 7;
        const uint8_t* blk = w_raw + (tok * (N_IN / 256) + blk_idx) * 144;
        const float d = __half2float(*(const __half*) blk);
        const float dmin = __half2float(*(const __half*) (blk + 2));
        uint8_t s0, m0;
        scr_k4_sc(sb, blk + 4, s0, m0);
        const float dl = d * (float) s0, ml = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
        const int shift = (sb & 1) ? 4 : 0;
        for (int l = 0; l < 32; ++l) w[l] = dl * (float) ((qs[l] >> shift) & 0x0F) - ml;
    } else {   // Q8_0
        const uint8_t* b = w_raw + (tok * NB + g) * 34;
        const float d = __half2float(*(const __half*) b);
        for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) b[2 + l];
    }
    float sh;
    const __half hs = scr_fit(w, sh);
    const int tile = (int) (row >> 5), lane = (int) (row & 31), w4 = g / 2, h = g & 1;
    uint32_t words[2] = {0u, 0u};
    for (int c = 0; c < 2; ++c)
        for (int ii = 0; ii < 4; ++ii)
            for (int bb = 0; bb < 4; ++bb)
                words[c] |= (uint32_t) scr_level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
    uint32_t* wd = (uint32_t*) wq + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = __half_as_ushort(hs);
}

// by_row[r] = by_token[the token of copy row r], 0 past the vocabulary
__global__ void scr_order_kernel(const float* __restrict__ by_token, int64_t n, int64_t tiles, float* by_row) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= tiles * 32) return;
    const int64_t tok = scr_token(r, tiles);
    by_row[r] = tok < n ? by_token[tok] : 0.0f;
}

// a copy row's score (a lane a row) over this thread's uint4 words j0 .. j0 + NW - 1
template <int NW>
__device__ __forceinline__ float scr_acc(const uint4 (&w)[NW], const uint32_t (&s)[NW], int j0, const int* xi,
                                         const float* xs, const float* xdd) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = j0 + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int g = 2 * w4 + hh;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * hh + c];
                const int4 x0 = *(const int4*) &xi[g * 8 + c * 4];
                P = __dp4a((int) (v & 0x03030303u), x0.x, P);
                P = __dp4a((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = __dp4a((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = __dp4a((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    return acc;
}

// q8_1 blocks into the scoring layout: the codes as ints, each block's scale and scaled code sum
__device__ __forceinline__ void scr_x(const QB* x, int nb, int* xi, float* xs, float* xdd, int tid, int nthreads) {
    for (int i = tid; i < nb * 8; i += nthreads) xi[i] = ((const int*) x[i / 8].qs)[i % 8];
    for (int b = tid; b < nb; b += nthreads) {
        const int* q = (const int*) x[b].qs;
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = __dp4a(0x01010101, q[i], sum);
        const float d8 = __low2float(x[b].ds);
        xdd[b] = d8;
        xs[b] = d8 * (float) sum;
    }
}

// tiles kScrBaseTiles blockIdx.x on: approx[r][copy row] = the head copy's score of q8_1 row r of x (r < rows), four
// warps splitting the row, lane = copy row; the copy is read once for all the rows, the rows once for the tiles
constexpr int kScrBaseTiles = 4;
template <int N_IN>
__global__ void __launch_bounds__(128) scr_base_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                       const QB* x, int rows, int64_t n_tiles, int64_t n_pad,
                                                       float* approx) {
    constexpr int NB = N_IN / 32, kNw4 = scr_nw4(N_IN), NW = kNw4 / 4;
    __shared__ __align__(16) int xi[kDsDraftsMax][N_IN / 4];
    __shared__ float xs[kDsDraftsMax][NB], xdd[kDsDraftsMax][NB];
    __shared__ float red[kDsDraftsMax][4][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int r = 0; r < rows; ++r) scr_x(x + (size_t) r * NB, NB, xi[r], xs[r], xdd[r], tid, 128);
    for (int64_t tile = (int64_t) blockIdx.x * kScrBaseTiles;
         tile < min(n_tiles, (int64_t) (blockIdx.x + 1) * kScrBaseTiles); ++tile) {
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
        uint4 w[NW];
        uint32_t s[NW];
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
        __syncthreads();   // the rows are in, and red is free again
#pragma unroll
        for (int r = 0; r < kDsDraftsMax; ++r)
            if (r < rows) red[r][warp][lane] = scr_acc<NW>(w, s, warp * NW, xi[r], xs[r], xdd[r]);
        __syncthreads();
        const int64_t row = tile * 32 + lane;
        for (int r = warp; r < rows; r += 4)
            approx[r * n_pad + row] = red[r][0][lane] + red[r][1][lane] + red[r][2][lane] + red[r][3][lane];
    }
}

// a warp a tile of 32 copy rows (lane = row): the fold copy's score of the latent plus the head term and the bias,
// capped; the tile's softmax partial and its best kScrPer rows
constexpr int kScrTilesPerBlock = 4;
template <int RANK>
__global__ void __launch_bounds__(32 * kScrTilesPerBlock)
    scr_step_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const QB* lat, const float* approx,
                    const float* __restrict__ fold_bp, float cap, int64_t n_rows, int n_tiles, float2* cand,
                    float2* part) {
    constexpr int kNw4 = scr_nw4(RANK), NB = RANK / 32;
    __shared__ __align__(16) int xi[RANK / 4];
    __shared__ float xs[NB], xdd[NB];
    const int tid = threadIdx.x, lane = tid & 31;
    const int tile = (int) blockIdx.x * kScrTilesPerBlock + (tid >> 5);
    const int64_t row = (int64_t) tile * 32 + lane;
    const bool live = tile < n_tiles, real = live && scr_token(row, n_tiles) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    const float fb = live ? __ldg(fold_bp + row) : 0.0f;
    scr_x(lat, NB, xi, xs, xdd, tid, 32 * kScrTilesPerBlock);
    __syncthreads();
    if (!live) return;
    const float ninf = -INFINITY;
    float v = ninf;
    if (real) v = cap * tanhf((approx[row] + scr_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb) / cap);
    const float m = warp_max(v);
    const float e = warp_sum(v > ninf ? __expf(v - m) : 0.0f);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < kScrPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) cand[tile * kScrPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

struct ScrFinal {
    float wmax[16];
    int list[kScrMaxCand];
    float lp[kScrMaxCand], ex[kScrMaxCand];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

// a candidate's key: its approximate score, then the lower row on a tie
__device__ __forceinline__ unsigned long long scr_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

// the kScrMaxCand-th largest key of the nc candidates within kScrDelta of m: a radix select over the key's bytes
__device__ unsigned long long scr_kth(ScrFinal& f, int nc, const float2* cand, float m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) f.want = 0ull, f.need = kScrMaxCand;
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        __syncthreads();
        const unsigned long long want = f.want;
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (!(c.x > -INFINITY && c.x >= m - kScrDelta)) continue;
            const unsigned long long k = scr_key(c);
            if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
        }
        __syncthreads();
        if (warp == 0) {   // lane l holds bins 255 - 8l .. 248 - 8l
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = f.hist[255 - 8 * lane - j], s += b[j];
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - acc;
            }
        }
        mask |= 255ull << shift;
        __syncthreads();
    }
    return f.want;
}

// the tiles' candidates within kScrDelta of the best into f.list (ascending copy row), the kScrMaxCand best of them
// where there are more; the count
__device__ int scr_collect(ScrFinal& f, int n_tiles, const float2* cand, const float2* part) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float m = -INFINITY;
    for (int t = tid; t < n_tiles; t += 512) m = fmaxf(m, __ldcg(&part[t].x));
    m = warp_max(m);
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int w = 1; w < 16; ++w) m = fmaxf(m, f.wmax[w]);
    if (m == -INFINITY) return 0;
    for (int t = tid; t < n_tiles; t += 512) {
        const float tm = __ldcg(&part[t].x);
        if (!(tm > -INFINITY && tm >= m - kScrDelta)) continue;
        for (int k = 0; k < kScrPer; ++k) {
            const float2 c = __ldcg(&cand[t * kScrPer + k]);
            if (c.x > -INFINITY && c.x >= m - kScrDelta) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kScrMaxCand) f.list[p] = __float_as_int(c.y), f.lp[p] = c.x;
            }
        }
    }
    __syncthreads();
    const int total = f.cnt;
    if (total > kScrMaxCand) {
        const int nc = n_tiles * kScrPer;
        const unsigned long long kth = scr_kth(f, nc, cand, m);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > -INFINITY && c.x >= m - kScrDelta && scr_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kScrMaxCand) f.list[p] = __float_as_int(c.y), f.lp[p] = c.x;
            }
        }
        __syncthreads();
    }
    const int n = min(total, kScrMaxCand);
    int row = 0, rank = 0;
    float lp = 0.0f;
    if (tid < n) {
        row = f.list[tid];
        lp = f.lp[tid];
        for (int j = 0; j < n; ++j) rank += f.list[j] < row;
    }
    __syncthreads();
    if (tid < n) f.list[rank] = row, f.lp[rank] = lp;
    __syncthreads();
    return n;
}

// a Q8_0 row of nb blocks by a q8_1 row, on a warp: lane L takes words 2 (L % 4), +1 of blocks L / 4 + 8 j
__device__ __forceinline__ float scr_dot(const uint8_t* w, const QB* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * 34;
        const uint16_t* q16 = (const uint16_t*) (blk + 2);
        const int* xq = (const int*) x[b].qs;
        const int w0 = (int) q16[2 * k] | ((int) q16[2 * k + 1] << 16);
        const int w1 = (int) q16[2 * k + 2] | ((int) q16[2 * k + 3] << 16);
        const int sumi = __dp4a(w1, xq[k + 1], __dp4a(w0, xq[k], 0));
        s += __half2float(*(const __half*) blk) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

__device__ __forceinline__ float scr_dot_q5k(const uint8_t* w, const QB* x, int nb, int lane) {
    float s = 0.0f;
    for (int g = lane; g < nb; g += 32) {
        const int blk_idx = g >> 3, sb = g & 7;
        const uint8_t* blk = w + (size_t) blk_idx * 176u;
        const float d = __half2float(*(const __half*) blk);
        const float dmin = __half2float(*(const __half*) (blk + 2));
        uint8_t s0, m0;
        scr_k4_sc(sb, blk + 4, s0, m0);
        const float dl = d * (float) s0, ml = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
        const uint8_t ul = (uint8_t) (1u << sb);
        const int shift = (sb & 1) ? 4 : 0;
        const int* xq = (const int*) x[g].qs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int l0 = 4 * j;
            int qv = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = ((qs[l0 + b] >> shift) & 0x0F) + ((qh[l0 + b] & ul) ? 16 : 0);
                qv |= v << (8 * b);
            }
            sumi = __dp4a(qv, xq[j], sumi);
        }
        const float2 ds = __half22float2(x[g].ds);
        s += dl * ds.x * (float) sumi - ml * ds.y;
    }
    return warp_sum(s);
}

__device__ __forceinline__ float scr_dot_q4k(const uint8_t* w, const QB* x, int nb, int lane) {
    float s = 0.0f;
    for (int g = lane; g < nb; g += 32) {
        const int blk_idx = g >> 3, sb = g & 7;
        const uint8_t* blk = w + (size_t) blk_idx * 144u;
        const float d = __half2float(*(const __half*) blk);
        const float dmin = __half2float(*(const __half*) (blk + 2));
        uint8_t s0, m0;
        scr_k4_sc(sb, blk + 4, s0, m0);
        const float dl = d * (float) s0, ml = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
        const int shift = (sb & 1) ? 4 : 0;
        const int* xq = (const int*) x[g].qs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int l0 = 4 * j;
            int qv = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) qv |= ((qs[l0 + b] >> shift) & 0x0F) << (8 * b);
            sumi = __dp4a(qv, xq[j], sumi);
        }
        const float2 ds = __half22float2(x[g].ds);
        s += dl * ds.x * (float) sumi - ml * ds.y;
    }
    return warp_sum(s);
}

// One block: the candidates scored exactly (a warp a row), the exact best is guess i: out[i] and *prev, with its
// probability from the tiles' softmax sums with the rescored rows made exact
template <int NE, int NR>
__global__ void __launch_bounds__(512) scr_final_kernel(DsScreen h, const QB* xh_g, const QB* xl_g, int n_tiles,
                                                         const float2* cand, const float2* part, int32_t* prev,
                                                         Likeliest* out) {
    __shared__ QB xh[NE], xl[NR];
    __shared__ ScrFinal f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) f.cnt = 0;
    for (int k = tid; k < (NE + NR) * 9; k += 512) {   // nine words a block
        const int b = k / 9, j = k % 9;
        ((int*) (b < NE ? xh + b : xl + (b - NE)))[j] = ((const int*) (b < NE ? xh_g + b : xl_g + (b - NE)))[j];
    }
    __syncthreads();
    const int n = scr_collect(f, n_tiles, cand, part);
    if (n == 0) {   // never: the vocabulary has rows
        if (tid == 0) out->token = *prev, out->prob = 0.0f;
        return;
    }
    for (int c = warp; c < n; c += 16) {   // by token from here: a tie goes to the lower token
        const int64_t tok = scr_token(f.list[c], n_tiles);
        const float a = h.head_type == 13u ? scr_dot_q5k((const uint8_t*) h.head + tok * (NE / 8) * 176, xh, NE, lane)
                      : h.head_type == 12u ? scr_dot_q4k((const uint8_t*) h.head + tok * (NE / 8) * 144, xh, NE, lane)
                                           : scr_dot((const uint8_t*) h.head + tok * NE * 34, xh, NE, lane);
        const float b = scr_dot((const uint8_t*) h.fold + tok * NR * 34, xl, NR, lane);
        if (lane == 0) f.ex[c] = h.cap * tanhf((a + b + h.fold_b[tok]) / h.cap), f.list[c] = (int) tok;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32)
            if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) bv = f.ex[c], bi = f.list[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) f.wmax[0] = bv, f.cnt = bi;
    }
    __syncthreads();
    const float bv = f.wmax[0];
    const int bi = f.cnt;
    float sum = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = tid; c < n; c += 512) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
    sum = warp_sum(sum);
    __syncthreads();   // f.wmax is free again
    if (lane == 0) f.wmax[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        sum = 0.0f;
        for (int w = 0; w < 16; ++w) sum += f.wmax[w];
        out->token = bi;
        out->prob = 1.0f / fmaxf(sum, 1.0f);
        *prev = bi;
    }
}

// ---- the DFlash2 drafter's kernels (Inkling2::ds_block2(), ds_commit2()) ----
//
// DFlash2 (incoai/Inkling-2-Mini-DFlash2) is a block drafter like DSpark's, with two-tap dynamic grouped convolutions
// around its attention and its MLP, one fusion layer over the four features, and a candidate selector in place of the
// Markov head.  Its forward follows the model's GGUF graph (strata-llama src/models/dflash.cpp) and the selector the
// trained one (SGLang's DFlash2 patch: selector_softcap_mode after_correction).  The kernels are this engine's own.

constexpr int kD2TopK = 16;      // candidates a position
constexpr int kD2MaxRank = 512;  // the selector's rank at most

// fused[t][k * n + i] = tap k's row t: the four features of a row side by side, as the fusion layer reads them
__global__ void ds2_cat_kernel(const float* __restrict__ tap, size_t stride, int n, float* __restrict__ out) {
    const int t = blockIdx.x, k = blockIdx.y;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[((size_t) t * 4 + k) * n + i] = tap[(size_t) k * stride + (size_t) t * n + i];
}

// rows 1 .. rows - 1 of x = mask (the block's mask token, normed as the target norms an embedding)
__global__ void ds2_block_in_kernel(float* __restrict__ x, const float* __restrict__ mask, int n, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = 1; t < rows; ++t) x[(size_t) t * n + i] = mask[i];
}

// One side of the dynamic grouped convolution: out[t][c] = acc[t][c] + sum over taps j <= t of (base[side][j][c] +
// dyn[t][side][j][c / group]) * hidden[t - j][c].  A tap never reads before the block's first row.  dyn's row is
// [side][tap][group]; acc and out may be the same.
__global__ void ds2_conv_kernel(const float* __restrict__ hidden, const float* __restrict__ dyn, int dyn_row,
                                const float* __restrict__ base, int side, int taps, int group, int n,
                                const float* acc, float* out) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int g = c / group, groups = n / group;
    float sum = acc ? acc[(size_t) t * n + c] : 0.0f;
    for (int j = 0; j < taps && j <= t; ++j) {
        const float w = base[((size_t) side * taps + j) * n + c] +
                        dyn[(size_t) t * dyn_row + (side * taps + j) * groups + g];
        sum = fmaf(w, hidden[(size_t) (t - j) * n + c], sum);
    }
    out[(size_t) t * n + c] = sum;
}

// The 16 largest of logits[lo, hi) (the ids are positions), in descending order (a tie: the lower id first), by one
// block of 256 threads: each keeps the 16 largest of its strided share, then 16 rounds take the block's best head.
__device__ __forceinline__ void d2_top16_range(const float* row, int lo, int hi, int32_t* out_i, float* out_v) {
    __shared__ float sv[256][kD2TopK + 1];
    __shared__ int si[256][kD2TopK + 1];
    __shared__ float wv[8];
    __shared__ int wi[8], wt[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float lv[kD2TopK];
    int li[kD2TopK];
#pragma unroll
    for (int j = 0; j < kD2TopK; ++j) lv[j] = -INFINITY, li[j] = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        float v = row[i];
        int id = i;
        if (!(v > lv[kD2TopK - 1])) continue;   // ids rise along the stride, so an equal value is never earlier
#pragma unroll
        for (int j = 0; j < kD2TopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v, li[j] = id;
                v = tv, id = ti;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kD2TopK; ++j) sv[tid][j] = lv[j], si[tid][j] = li[j];
    int head = 0;   // this thread's next unconsumed entry
    for (int r = 0; r < kD2TopK; ++r) {
        float v = head < kD2TopK ? sv[tid][head] : -INFINITY;
        int id = head < kD2TopK ? si[tid][head] : 0x7fffffff;
        int who = tid;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, v, o, 32);
            const int oi = __shfl_xor_sync(0xffffffff, id, o, 32);
            const int ow = __shfl_xor_sync(0xffffffff, who, o, 32);
            if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
        }
        if (lane == 0) wv[warp] = v, wi[warp] = id, wt[warp] = who;
        __syncthreads();
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w)
            if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) bv = wv[w], bi = wi[w], bw = wt[w];
        if (tid == 0) out_i[r] = bi, out_v[r] = bv;
        if (tid == bw) ++head;
        __syncthreads();   // wv, wi, wt are free again
    }
}

// Split s of row r (blockIdx.x, blockIdx.y): the 16 largest of its share of the first n_valid logits, into its slot of
// the partials (kDs2TopKSplits slots a row).  The shares are contiguous ranges, so a tie still has the lower id first.
__global__ void __launch_bounds__(256) ds2_topk_part_kernel(const float* __restrict__ logits, size_t stride,
                                                             int n_valid, int32_t* __restrict__ pidx,
                                                             float* __restrict__ pval) {
    const int r = blockIdx.x, s = blockIdx.y;
    const int chunk = (n_valid + kDs2TopKSplits - 1) / kDs2TopKSplits;
    const int lo = min(s * chunk, n_valid), hi = min(lo + chunk, n_valid);
    const size_t slot = ((size_t) r * kDs2TopKSplits + s) * kD2TopK;
    d2_top16_range(logits + (size_t) r * stride, lo, hi, pidx + slot, pval + slot);
}

// Row r (blockIdx.x): the 16 largest of its kDs2TopKSplits * 16 partial candidates, in descending order (a tie: the
// lower id first).  Each round, every thread offers its best unused candidate (two per thread), the block takes the best.
__global__ void __launch_bounds__(256) ds2_topk_merge_kernel(const int32_t* __restrict__ pidx,
                                                             const float* __restrict__ pval,
                                                             int32_t* __restrict__ idx, float* __restrict__ val) {
    constexpr int N = kDs2TopKSplits * kD2TopK;
    __shared__ float cv[N];
    __shared__ int ci[N];
    __shared__ bool used[N];
    __shared__ float wv[8];
    __shared__ int wi[8], wk[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < N; k += 256) cv[k] = pval[(size_t) r * N + k], ci[k] = pidx[(size_t) r * N + k], used[k] = false;
    __syncthreads();
    for (int round = 0; round < kD2TopK; ++round) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bk = -1;
        for (int k = tid; k < N; k += 256) {
            if (used[k]) continue;
            if (bk < 0 || cv[k] > bv || (cv[k] == bv && ci[k] < bi)) bv = cv[k], bi = ci[k], bk = k;
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o, 32);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o, 32);
            const int ok = __shfl_xor_sync(0xffffffff, bk, o, 32);
            if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi, bk = ok;
        }
        if (lane == 0) wv[warp] = bv, wi[warp] = bi, wk[warp] = bk;
        __syncthreads();
        if (tid == 0) {
            float xv = wv[0];
            int xi = wi[0], xk = wk[0];
            for (int w = 1; w < 8; ++w)
                if (wk[w] >= 0 && (xk < 0 || wv[w] > xv || (wv[w] == xv && wi[w] < xi))) xv = wv[w], xi = wi[w], xk = wk[w];
            idx[(size_t) r * kD2TopK + round] = xi;
            val[(size_t) r * kD2TopK + round] = xv;
            used[xk] = true;
        }
        __syncthreads();
    }
}

// The screened head's top 16 (DFlash2): from the head copy's approximate scores, whose per-split 16 best are in the
// partials (copy rows and scores), the kD2Cand best approximate rows are scored exactly (Q8_0/Q4_K/Q5_K row . q8_1
// row, as the head's product does) and the exact 16 largest are the row's candidates, in descending order (a tie: the
// lower id first), as ds2_topk_merge_kernel writes them.  A row past the vocabulary (or shortlist) is never a
// candidate.  Block r (blockIdx.x), 256 threads.
constexpr int kD2Cand = 96;   // rows scored exactly
constexpr int kD2HeadBlocks = 72;   // Q8_0 blocks of a 2,304-value row
__global__ void __launch_bounds__(256) ds2_screen_final_kernel(const int32_t* __restrict__ pidx,
                                                               const float* __restrict__ pval,
                                                               const QB* __restrict__ hq,
                                                               const uint8_t* __restrict__ head, int64_t tiles,
                                                               int n_tok, uint32_t head_type,
                                                               const int32_t* __restrict__ shortlist,
                                                               int32_t* __restrict__ idx,
                                                               float* __restrict__ val) {
    constexpr int N = kDs2TopKSplits * kD2TopK;
    __shared__ float cv[N];
    __shared__ int ct[N];       // the candidate's token, -1 for none
    __shared__ bool used[N];
    __shared__ __align__(16) QB xq[kD2HeadBlocks];
    __shared__ int cand[kD2Cand];
    __shared__ float ev[kD2Cand];
    __shared__ bool taken[kD2Cand];
    __shared__ float wv[8];
    __shared__ int wk[8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < N; k += 256) {
        const int row = pidx[(size_t) r * N + k];
        const float v = pval[(size_t) r * N + k];
        const int64_t slot = row == 0x7fffffff ? -1 : scr_token(row, tiles);
        const bool ok = slot >= 0 && slot < n_tok;
        cv[k] = ok ? v : -INFINITY;
        ct[k] = ok ? (shortlist ? shortlist[slot] : (int) slot) : -1;
        used[k] = false;
    }
    for (int i = tid; i < kD2HeadBlocks * (int) sizeof(QB) / 4; i += 256)
        reinterpret_cast<int*>(xq)[i] = reinterpret_cast<const int*>(hq + (size_t) r * kD2HeadBlocks)[i];
    __syncthreads();
    // the kD2Cand best approximate rows
    for (int round = 0; round < kD2Cand; ++round) {
        float bv = -INFINITY;
        int bk = -1;
        for (int k = tid; k < N; k += 256)
            if (!used[k] && ct[k] >= 0 && (bk < 0 || cv[k] > bv)) bv = cv[k], bk = k;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o, 32);
            const int ok = __shfl_xor_sync(0xffffffff, bk, o, 32);
            if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && ok < bk))) bv = ov, bk = ok;
        }
        if (lane == 0) wv[warp] = bv, wk[warp] = bk;
        __syncthreads();
        if (tid == 0) {
            float xv = wv[0];
            int xk = wk[0];
            for (int w = 1; w < 8; ++w)
                if (wk[w] >= 0 && (xk < 0 || wv[w] > xv || (wv[w] == xv && wk[w] < xk))) xv = wv[w], xk = wk[w];
            cand[round] = xk >= 0 ? ct[xk] : -1;
            if (xk >= 0) used[xk] = true;
            taken[round] = false;
        }
        __syncthreads();
    }
    // exact scores: a warp a candidate, Q8_0 / Q4_K / Q5_K head row . q8_1 row
    for (int c = warp; c < kD2Cand; c += 8) {
        const int tok = cand[c];
        float acc = -INFINITY;
        if (tok >= 0) {
            acc = head_type == 13u ? scr_dot_q5k(head + (size_t) tok * (kD2HeadBlocks / 8) * 176, xq, kD2HeadBlocks, lane)
                : head_type == 12u ? scr_dot_q4k(head + (size_t) tok * (kD2HeadBlocks / 8) * 144, xq, kD2HeadBlocks, lane)
                                   : scr_dot(head + (size_t) tok * kD2HeadBlocks * 34, xq, kD2HeadBlocks, lane);
        }
        if (lane == 0) ev[c] = acc;
    }
    __syncthreads();
    // the 16 largest exact scores, a tie to the lower token id
    if (warp == 0) {
        for (int round = 0; round < kD2TopK; ++round) {
            float bv = -INFINITY;
            int bt = 0x7fffffff, bc = -1;
            for (int c = lane; c < kD2Cand; c += 32) {
                if (taken[c] || cand[c] < 0) continue;
                if (bc < 0 || ev[c] > bv || (ev[c] == bv && cand[c] < bt)) bv = ev[c], bt = cand[c], bc = c;
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, bv, o, 32);
                const int ot = __shfl_xor_sync(0xffffffff, bt, o, 32);
                const int oc = __shfl_xor_sync(0xffffffff, bc, o, 32);
                if (oc >= 0 && (bc < 0 || ov > bv || (ov == bv && ot < bt))) bv = ov, bt = ot, bc = oc;
            }
            if (lane == 0) {
                idx[(size_t) r * kD2TopK + round] = bc >= 0 ? bt : 0x7fffffff;
                val[(size_t) r * kD2TopK + round] = bv;
                if (bc >= 0) taken[bc] = true;
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ float d2_bf16(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }

// The selector's walk, one block of 512 threads (a warp a candidate): draft s, from the 16 candidates of mask row s + 1
// (idx, val: their ids and logits) and the row's gate (gate[s], rank values), scores candidate k as
//   cap * tanh((val + sum_r prev_cb[prev][r] gate[r] succ_cb[cand][r]) / cap)
// where prev is the token picked before it (the anchor for the first); the pick is the largest (the lower id of a tie)
// and its probability the softmax of the 16 scores.  The scores are over the candidates only.
__global__ void __launch_bounds__(512) ds2_select_kernel(const int32_t* __restrict__ idx, const float* __restrict__ val,
                                                         const float* __restrict__ gate, int rank,
                                                         const uint16_t* __restrict__ prev_cb,
                                                         const uint16_t* __restrict__ succ_cb, int steps,
                                                         const long long* __restrict__ anchor, float cap, int n_tok,
                                                         Likeliest* __restrict__ out) {
    __shared__ float pred[kD2MaxRank];
    __shared__ float score[kD2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) prev = (int) *anchor;
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        for (int r = tid; r < rank; r += 512)
            pred[r] = d2_bf16(prev_cb[(size_t) prev * rank + r]) * gate[(size_t) s * rank + r];
        __syncthreads();
        const int cand = idx[s * kD2TopK + warp];
        const bool real = cand >= 0 && cand < n_tok;   // (never a candidate's id otherwise, but a NaN row has none)
        float dot = 0.0f;
        if (real)
            for (int r = lane; r < rank; r += 32) dot = fmaf(pred[r], d2_bf16(succ_cb[(size_t) cand * rank + r]), dot);
        dot = warp_sum(dot);
        if (lane == 0) {
            const float x = val[s * kD2TopK + warp] + dot;
            score[warp] = !real ? -INFINITY : cap > 0.0f ? cap * tanhf(x / cap) : x;
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int k = 1; k < kD2TopK; ++k)
                if (score[k] > score[best] ||
                    (score[k] == score[best] && idx[s * kD2TopK + k] < idx[s * kD2TopK + best]))
                    best = k;
            if (!(score[best] > -INFINITY)) {   // no candidate: a token that cannot be taken, with no confidence
                out[s].token = prev;
                out[s].prob = 0.0f;
            } else {
                float z = 0.0f;
                for (int k = 0; k < kD2TopK; ++k) z += __expf(score[k] - score[best]);
                out[s].token = idx[s * kD2TopK + best];
                out[s].prob = 1.0f / z;
                prev = out[s].token;
            }
        }
        __syncthreads();
    }
}

}  // namespace

void ds2_cat(const float* tap, size_t stride, int n, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    ds2_cat_kernel<<<dim3(rows, 4), 256, 0, cs(stream)>>>(tap, stride, n, out);
    launched("ds2_cat");
}

void ds2_block_in(float* x, const float* mask, int n, int rows, void* stream) {
    ds2_block_in_kernel<<<grid((size_t) n, 256), 256, 0, cs(stream)>>>(x, mask, n, rows);
    launched("ds2_block_in");
}

void ds2_conv(const float* hidden, const float* dyn, int dyn_row, const float* base, int side, int taps, int group,
              int n, int rows, const float* acc, float* out, void* stream) {
    ds2_conv_kernel<<<dim3(grid((size_t) n, 256), rows), 256, 0, cs(stream)>>>(hidden, dyn, dyn_row, base, side, taps,
                                                                              group, n, acc, out);
    launched("ds2_conv");
}

void ds2_topk(const float* logits, size_t stride, int n_valid, int rows, int32_t* idx, float* val, int32_t* pidx,
              float* pval, void* stream) {
    ds2_topk_part_kernel<<<dim3(rows, kDs2TopKSplits), 256, 0, cs(stream)>>>(logits, stride, n_valid, pidx, pval);
    launched("ds2_topk");
    ds2_topk_merge_kernel<<<rows, 256, 0, cs(stream)>>>(pidx, pval, idx, val);
    launched("ds2_topk_merge");
}

void ds2_screen_topk(const float* approx, int64_t n_pad, int64_t n_tok, int rows, const void* hq, const void* head,
                     int32_t* idx, float* val, int32_t* pidx, float* pval, void* stream, uint32_t head_type,
                     const int32_t* shortlist) {
    if (rows < 1 || rows > kDsDraftsMax) throw std::logic_error("ds2_screen_topk: 1 to 7 rows");
    if (head_type != 8u && head_type != 12u && head_type != 13u)
        throw std::logic_error("ds2_screen_topk: Q8_0, Q4_K or Q5_K");
    ds2_topk_part_kernel<<<dim3(rows, kDs2TopKSplits), 256, 0, cs(stream)>>>(approx, (size_t) n_pad, (int) n_pad, pidx,
                                                                              pval);
    launched("ds2_screen_part");
    ds2_screen_final_kernel<<<rows, 256, 0, cs(stream)>>>(pidx, pval, (const QB*) hq, (const uint8_t*) head,
                                                          scr_tiles(n_tok), (int) n_tok, head_type, shortlist, idx, val);
    launched("ds2_screen_final");
}

void ds2_select(const int32_t* idx, const float* val, const float* gate, int rank, const uint16_t* prev_cb,
                const uint16_t* succ_cb, int steps, const long long* anchor, float cap, int n_tok, Likeliest* out,
                void* stream) {
    if (rank > kD2MaxRank) throw std::logic_error("ds2_select: the selector's rank is more than it holds");
    ds2_select_kernel<<<1, 512, 0, cs(stream)>>>(idx, val, gate, rank, prev_cb, succ_cb, steps, anchor, cap, n_tok, out);
    launched("ds2_select");
}

namespace {
__global__ void __launch_bounds__(256) ds_accept_embed_kernel(const Likeliest* __restrict__ picks,
                                                              const int32_t* __restrict__ win_tok, int t,
                                                              long long pos0, int max_rows, long long* __restrict__ ds_at,
                                                              const uint8_t* __restrict__ tok_embd, uint32_t tok_type,
                                                              int n_embd, int n_vocab, float* __restrict__ out_y) {
    __shared__ int s_anchor;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int right = 0;
        while (right < t - 1 && picks[right].token == win_tok[right + 1]) ++right;
        int anchor = picks[right].token;
        if (anchor < 0 || anchor >= n_vocab) anchor = 0;
        const long long next_pos = pos0 + (long long) right + 1LL;
        for (int j = 0; j < max_rows; ++j) ds_at[2 * j] = next_pos + j;
        ds_at[2 * max_rows] = (long long) anchor;
        s_anchor = anchor;
    }
    __syncthreads();
    const int64_t anchor = (int64_t) s_anchor;
    if (tok_type == 0u) {   // F32
        const float* row = reinterpret_cast<const float*>(tok_embd) + anchor * n_embd;
        for (int i = tid; i < n_embd; i += 256) out_y[i] = row[i];
    } else if (tok_type == 1u) {   // F16
        const __half* row = reinterpret_cast<const __half*>(tok_embd) + anchor * n_embd;
        for (int i = tid; i < n_embd; i += 256) out_y[i] = __half2float(row[i]);
    } else if (tok_type == 30u) {   // BF16
        const uint16_t* row = reinterpret_cast<const uint16_t*>(tok_embd) + anchor * n_embd;
        for (int i = tid; i < n_embd; i += 256) out_y[i] = d2_bf16(row[i]);
    } else if (tok_type == 8u) {   // Q8_0
        const uint8_t* row = tok_embd + anchor * (size_t) (n_embd / 32) * 34u;
        for (int i = tid; i < n_embd; i += 256) {
            const uint8_t* blk = row + (size_t) (i >> 5) * 34u;
            out_y[i] = __half2float(*reinterpret_cast<const __half*>(blk)) * (float) (int8_t) blk[2 + (i & 31)];
        }
    } else if (tok_type == 12u) {   // Q4_K
        const uint8_t* row = tok_embd + anchor * (size_t) (n_embd / 256) * 144u;
        for (int i = tid; i < n_embd; i += 256) {
            const int blk_idx = i >> 8, rem = i & 255, sb = rem >> 5, l = rem & 31;
            const uint8_t* blk = row + (size_t) blk_idx * 144u;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
            uint8_t s0, m0;
            scr_k4_sc(sb, blk + 4, s0, m0);
            const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
            const int qv = (sb & 1) ? (qs[l] >> 4) : (qs[l] & 0x0F);
            out_y[i] = d * (float) s0 * (float) qv - dmin * (float) m0;
        }
    } else if (tok_type == 13u) {   // Q5_K
        const uint8_t* row = tok_embd + anchor * (size_t) (n_embd / 256) * 176u;
        for (int i = tid; i < n_embd; i += 256) {
            const int blk_idx = i >> 8, rem = i & 255, sb = rem >> 5, l = rem & 31;
            const uint8_t* blk = row + (size_t) blk_idx * 176u;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
            uint8_t s0, m0;
            scr_k4_sc(sb, blk + 4, s0, m0);
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
            const int qv = ((sb & 1) ? (qs[l] >> 4) : (qs[l] & 0x0F)) + ((qh[l] & (1u << sb)) ? 16 : 0);
            out_y[i] = d * (float) s0 * (float) qv - dmin * (float) m0;
        }
    }
}
}  // namespace

void ds_accept_embed(const Likeliest* picks, const int32_t* win_tok, int t, int64_t pos0, int max_rows,
                     long long* ds_at, const void* tok_embd, uint32_t tok_type, int n_embd, int n_vocab,
                     float* out_y, void* stream) {
    ds_accept_embed_kernel<<<1, 256, 0, cs(stream)>>>(picks, win_tok, t, (long long) pos0, max_rows, ds_at,
                                                      (const uint8_t*) tok_embd, tok_type, n_embd, n_vocab, out_y);
    launched("ds_accept_embed");
}

void ds_mix(const DsMix& m, int n, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ds_mix_kernel<<<dim3(rows, 4), 256, (size_t) n * sizeof(float), cs(stream)>>>(m, n, rows, eps);
    launched("ds_mix");
}

void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache,
             int64_t cap, const float* v, uint16_t* vcache, void* stream, long long* tags) {
    if (rows <= 0) return;
    ds_rope_kernel<<<dim3(rows, heads), kDsHead, 0, cs(stream)>>>(x, heads, w, eps, theta, p, (__half*) cache,
                                                                  (long long) cap, v, (__half*) vcache, tags);
    launched("ds_rope");
}

void ds_rope_qkv(float* q, float* k, const float* v, int heads, int kv_heads, int rows, const float* qw,
                 const float* kw, float eps, float theta, const DsPos& p, uint16_t* kcache, uint16_t* vcache,
                 int64_t cap, long long* tags, void* stream) {
    if (rows <= 0) return;
    ds_rope_qkv_kernel<<<dim3(rows, heads + kv_heads), kDsHead, 0, cs(stream)>>>(
        q, k, v, heads, kv_heads, qw, kw, eps, theta, p, (__half*) kcache, (__half*) vcache, (long long) cap, tags);
    launched("ds_rope_qkv");
}

size_t ds_attend_floats(int kv_heads) { return (size_t) kv_heads * kDsSplits * kDsRows * kDsPart; }

void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
               const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
               void* stream, void* q8) {
    const int grp = heads / kv_heads, R = rows * grp;
    if (heads % kv_heads || R < 1 || R > kDsRows)
        throw std::logic_error("ds_attend: more query rows a kv head than it holds");
    if (tags) {
        ds_part_kernel<true><<<dim3(kv_heads, kDsSplits), dim3(32, R), 0, cs(stream)>>>(
            q, (const __half*) keys, (const __half*) vals, tags, (long long) cap, p, rows, window, heads, kv_heads,
            scale, part);
    } else {
        ds_part_kernel<false><<<dim3(kv_heads, kDsSplits), dim3(32, R), 0, cs(stream)>>>(
            q, (const __half*) keys, (const __half*) vals, tags, (long long) cap, p, rows, window, heads, kv_heads,
            scale, part);
    }
    launched("ds_part");
    ds_join_kernel<<<dim3(rows, heads), kDsHead, 0, cs(stream)>>>(part, p, rows, window, heads, kv_heads, out,
                                                                  (QB*) q8);
    launched("ds_join");
}

void ds_swiglu(float* g, const float* u, size_t n, void* stream) {
    ds_swiglu_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(g, u, n);
    launched("ds_swiglu");
}

void ds_block_in(float* x, const float* mask, int n, int rows, const DsPos& p, const long long* token, float* state,
                 int rank, int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream, bool multi_mask) {
    ds_block_in_kernel<<<grid((size_t) n, 256), 256, 0, cs(stream)>>>(x, mask, n, rows, p, token, state, rank, prev,
                                                                       ring, ring_rows, ctx, multi_mask);
    launched("ds_block_in");
}

void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream) {
    ds_markov_in_kernel<<<grid((size_t) rank, 256), 256, 0, cs(stream)>>>(state, w1, prev, in, rank);
    launched("ds_markov_in");
}

void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state,
                    float* latent, int rank, void* stream) {
    ds_markov_step_kernel<<<grid((size_t) rank, 256), 256, 0, cs(stream)>>>(ctx_h, ctx_f, bias, sp, state, latent,
                                                                           rank);
    launched("ds_markov_step");
}

void ds_markov_fused(const float* state_in, const uint16_t* w1, const int32_t* prev, const uint16_t* wsp,
                     const float* ctx_h, const float* ctx_f, const float* bias, float* state_out, float* latent,
                     void* lat_q8, int rank, void* stream) {
    if (rank <= 0 || rank % 32 != 0 || rank > kDsMarkovMaxRank || state_in == state_out)
        throw std::invalid_argument("ds_markov_fused: rank must be 32..512 (32k) and state_in != state_out");
    ds_markov_fused_kernel<<<dim3(rank / 32), dim3(256), 0, cs(stream)>>>(
        state_in, w1, prev, wsp, ctx_h, ctx_f, bias, state_out, latent, (QB*) lat_q8, rank);
    launched("ds_markov_fused");
}

size_t ds_pick_floats() { return kDsPickBlocks * sizeof(DsPart) / sizeof(float); }

void ds_pick(const float* base, const float* fy, const float* fb, int n_keep, float cap, float* scratch, Likeliest* out,
             int32_t* prev, void* stream) {
    ds_pick_part_kernel<<<kDsPickBlocks, 256, 0, cs(stream)>>>(base, fy, fb, n_keep, cap, (DsPart*) scratch);
    launched("ds_pick_part");
    ds_pick_join_kernel<<<1, 32, 0, cs(stream)>>>((const DsPart*) scratch, kDsPickBlocks, out, prev);
    launched("ds_pick_join");
}

void ds_fold_q8(const float* ft, int n_rows, int blocks, int b, void* fold, void* stream) {
    ds_fold_q8_kernel<<<grid((size_t) n_rows, 256), 256, 0, cs(stream)>>>(ft, n_rows, blocks, b, (uint8_t*) fold);
    launched("ds_fold_q8");
}

bool ds_screens(int n_embd, int rank) { return n_embd == 2304 && rank == 256; }

size_t ds_screen_bytes(int n_in, int64_t n_rows) { return scr_bytes(n_rows, n_in); }

int64_t ds_screen_rows(int64_t n_rows) { return scr_tiles(n_rows) * 32; }

size_t ds_screen_scratch_bytes(int64_t n_rows) { return (size_t) scr_tiles(n_rows) * (kScrPer + 1) * sizeof(float2); }

void ds_screen_pack(const void* w, int n_in, int64_t n_rows, void* copy, void* stream, uint32_t type,
                    const int32_t* shortlist) {
    if (n_in != 2304 && n_in != 256) throw std::logic_error("ds_screen_pack: rows of 2,304 or 256");
    if (type != 8u && type != 12u && type != 13u) throw std::logic_error("ds_screen_pack: Q8_0, Q4_K or Q5_K");
    // the last tile's rows past n_rows score as zeros
    if (cudaMemsetAsync(copy, 0, scr_bytes(n_rows, n_in), cs(stream)) != cudaSuccess) launched("ds_screen_pack");
    const int64_t total = scr_tiles(n_rows) * 32 * (n_in / 32);
    const unsigned blocks = (unsigned) ((total + 127) / 128);
    uint16_t* sc = scr_scales(copy, n_rows, n_in);
    const uint8_t* q = (const uint8_t*) w;
    if (n_in == 2304)
        scr_pack_kernel<2304><<<blocks, 128, 0, cs(stream)>>>(q, n_rows, (uint4*) copy, sc, type, shortlist);
    else
        scr_pack_kernel<256><<<blocks, 128, 0, cs(stream)>>>(q, n_rows, (uint4*) copy, sc, type, shortlist);
    launched("ds_screen_pack");
}

void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void* stream) {
    const int64_t n = ds_screen_rows(n_rows);
    scr_order_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs(stream)>>>(by_token, n_rows, scr_tiles(n_rows), by_row);
    launched("ds_screen_order");
}

void ds_head_base(const DsScreen& h, const void* hq, int rows, float* approx, void* stream) {
    if (rows < 1 || rows > kDsDraftsMax) throw std::logic_error("ds_head_base: 1 to 7 rows");
    const int64_t tiles = scr_tiles(h.n_rows);
    scr_base_kernel<2304><<<(unsigned) ((tiles + kScrBaseTiles - 1) / kScrBaseTiles), 128, 0, cs(stream)>>>(
        (const uint4*) h.head_sc, (const uint32_t*) scr_scales(h.head_sc, h.n_rows, 2304), (const QB*) hq, rows, tiles,
        ds_screen_rows(h.n_rows), approx);
    launched("ds_head_base");
}

void ds_head_pick(const DsScreen& h, const void* hq, const void* latq, const float* approx, int i, void* scratch,
                  int32_t* prev, Likeliest* out, void* stream) {
    const int tiles = (int) scr_tiles(h.n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * kScrPer;
    scr_step_kernel<256><<<(unsigned) ((tiles + kScrTilesPerBlock - 1) / kScrTilesPerBlock), 32 * kScrTilesPerBlock, 0,
                           cs(stream)>>>((const uint4*) h.fold_sc,
                                         (const uint32_t*) scr_scales(h.fold_sc, h.n_rows, 256), (const QB*) latq,
                                         approx + (size_t) i * ds_screen_rows(h.n_rows), h.fold_bp, h.cap, h.n_rows,
                                         tiles, cand, part);
    launched("ds_head_step");
    scr_final_kernel<2304 / 32, 256 / 32><<<1, 512, 0, cs(stream)>>>(h, (const QB*) hq + (size_t) i * (2304 / 32),
                                                                     (const QB*) latq, tiles, cand, part, prev, out);
    launched("ds_head_final");
}


}  // namespace strata::poly
