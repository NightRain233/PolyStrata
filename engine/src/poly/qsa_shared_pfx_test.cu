// src/poly/qsa_shared_pfx_test.cu - Parity, multi-group, indirect CUDA Graph, fallback, and --bench tests
// for opt-in grouped shared-prefix QSA indexer scoring (qwen4_qsa_shared_pfx.cu).
#include "qsa_tree_shared_pfx.hpp"
#include "qwen4_kernels.hpp"
#include "strata/quant/fp16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int kWarp = 32;
constexpr float kCanary = 777.0f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "GPU error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

uint16_t f32_to_f16_host(float x) {
    if (std::isnan(x)) return 0x7E00u;
    const float clamped = x < -65504.0f ? -65504.0f : (x > 65504.0f ? 65504.0f : x);
    return strata::quant::fp32_to_fp16(clamped);
}

// Type-independent slot pointer helpers so this test compiles both on origin/main (float*) and with void* slots.
auto slot_mut_ptr(void* p) {
    return static_cast<decltype(QsaSegSlot{}.idx_pool)>(p);
}

auto slot_const_ptr(const void* p) {
    return static_cast<decltype(QsaSegSlot{}.pfx_idx_pool)>(p);
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void alloc(size_t n) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        count = n;
        if (n > 0) ck(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
    }
    void upload(const std::vector<T>& v) {
        check(v.size() == count, "DevBuf upload size mismatch");
        if (count > 0) ck(cudaMemcpy(ptr, v.data(), count * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void fill_bytes(int byte_val) {
        if (count > 0) ck(cudaMemset(ptr, byte_val, count * sizeof(T)), "cudaMemset");
    }
    std::vector<T> download() const {
        std::vector<T> v(count);
        if (count > 0) ck(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return v;
    }
};

std::vector<float> rand_uniform(size_t n, std::mt19937& rng, float scale = 0.7f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<uint16_t> to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16_host(src[i]);
    return dst;
}

std::vector<float> rand_rms_norm_rows(int rows, int dim, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v((size_t) rows * (size_t) dim);
    for (int r = 0; r < rows; ++r) {
        float* row = v.data() + (size_t) r * (size_t) dim;
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) {
            row[d] = nd(rng);
            ss += (double) row[d] * (double) row[d];
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) dim) + 1e-6f);
        for (int d = 0; d < dim; ++d) row[d] *= inv;
    }
    return v;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
__device__ __forceinline__ int ref_xor_lane_i(int v, int offset) {
    if (offset == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, v, offset, kWarp);
}

__device__ __forceinline__ float ref_xor_lane_f(float v, int offset) {
    return __int_as_float(ref_xor_lane_i(__float_as_int(v), offset));
}
#endif

__device__ __forceinline__ float ref_warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v += ref_xor_lane_f(v, 1);
    v += ref_xor_lane_f(v, 2);
    v += ref_xor_lane_f(v, 4);
    v += ref_xor_lane_f(v, 8);
    v += ref_xor_lane_f(v, 16);
    return v;
#else
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, kWarp);
    return v;
#endif
}

__device__ __forceinline__ float4 ref_load_f16_4(const uint16_t* p) {
    uint2 raw;
    memcpy(&raw, p, sizeof(raw));
    __half2 h0, h1;
    memcpy(&h0, &raw.x, sizeof(h0));
    memcpy(&h1, &raw.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Mirrors q4_qsa_score_seg_kernel exactly for FP16 pools (0-ULP reference for pool_f16=true).
__global__ void __launch_bounds__(256)
ref_qsa_score_seg_f16_kernel(const float* __restrict__ idx_q, const QsaSegSlot* __restrict__ d_slots,
                             QsaSegRowMap row_map, const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                             const long long* __restrict__ at,
                             float* __restrict__ score, int score_stride, int max_blocks,
                             int top_blocks, int idx_heads, int idx_dim, int idx_block) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int b = (int) blockIdx.x * 8 + warp;
    const int t = (int) blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = at[2 * t];
    const long long nv = (p + 1) / idx_block;
    if (nv <= top_blocks) return;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = -INFINITY;
        return;
    }

    const uint8_t sid = d_row_map ? d_row_map->slot[row_off + t] : row_map.slot[t];
    const QsaSegSlot* const sl = &d_slots[sid];
    const int pfx_blocks = sl->pfx_blocks > 0 ? sl->pfx_blocks : 0;
    const bool in_pfx = (b < pfx_blocks);
    const uint16_t* idx_pool = static_cast<const uint16_t*>(
        in_pfx ? static_cast<const void*>(sl->pfx_idx_pool) : static_cast<const void*>(sl->idx_pool));
    const int lb = in_pfx ? b : (b - pfx_blocks);
    const uint16_t* kb = idx_pool + (size_t) lb * (size_t) idx_dim;
    const float* qt = idx_q + (size_t) t * (size_t) idx_heads * (size_t) idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = ref_load_f16_4(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = ref_warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * (size_t) idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += kWarp) {
                d = fmaf(__half2float(__ushort_as_half(kb[i])), qh[i], d);
            }
            d = ref_warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = total * inv_sqrt_d;
}

void launch_ref_f16(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                    const long long* at, float* score, int score_stride, int max_blocks,
                    int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows,
                    cudaStream_t st, const QsaSegRowMap* d_row_map = nullptr, int row_off = 0) {
    const dim3 blocks((max_blocks + 7) / 8, rows);
    ref_qsa_score_seg_f16_kernel<<<blocks, 256, 0, st>>>(
        idx_q, d_slots, row_map, d_row_map, row_off, at, score, score_stride, max_blocks,
        top_blocks, idx_heads, idx_dim, idx_block);
    ck(cudaGetLastError(), "ref_qsa_score_seg_f16_kernel");
}

void verify_bit_exact(const char* label, const std::vector<float>& got, const std::vector<float>& ref,
                      const std::vector<long long>& at, int rows, int score_stride, int max_blocks,
                      int top_blocks, int idx_block) {
    check(got.size() == ref.size(), label);
    const uint32_t canary_bits = f32_bits(kCanary);
    const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
    for (int t = 0; t < rows; ++t) {
        const long long nv = (at[2 * t] + 1) / idx_block;
        for (int b = 0; b < score_stride; ++b) {
            const size_t idx = (size_t) t * (size_t) score_stride + (size_t) b;
            const uint32_t gb = f32_bits(got[idx]);
            const uint32_t rb = f32_bits(ref[idx]);
            if (b >= max_blocks) {
                if (gb != canary_bits || rb != canary_bits) {
                    std::fprintf(stderr, "FAIL [%s]: padding modified at t=%d b=%d got=0x%08x ref=0x%08x\n",
                                 label, t, b, gb, rb);
                    std::exit(1);
                }
                continue;
            }
            if (nv <= top_blocks) {
                if (gb != canary_bits || rb != canary_bits) {
                    std::fprintf(stderr, "FAIL [%s]: inactive row modified at t=%d b=%d got=0x%08x ref=0x%08x\n",
                                 label, t, b, gb, rb);
                    std::exit(1);
                }
                continue;
            }
            if (b >= nv && gb != neg_inf_bits) {
                std::fprintf(stderr, "FAIL [%s]: expected -INF at t=%d b=%d got=%g (0x%08x)\n",
                             label, t, b, (double) got[idx], gb);
                std::exit(1);
            }
            if (gb != rb) {
                std::fprintf(stderr, "FAIL [%s]: bit mismatch at t=%d b=%d got=%g (0x%08x) ref=%g (0x%08x)\n",
                             label, t, b, (double) got[idx], gb, (double) ref[idx], rb);
                std::exit(1);
            }
        }
    }
}

void verify_vs_cpu_scalar(const char* label, const std::vector<float>& got, const std::vector<float>& iq,
                          const std::vector<const float*>& row_pool_f32,
                          const std::vector<const uint16_t*>& row_pool_f16,
                          const std::vector<int>& row_pfx_blk,
                          const std::vector<const float*>& row_sfx_f32,
                          const std::vector<const uint16_t*>& row_sfx_f16,
                          const std::vector<long long>& at, int rows, int score_stride, int max_blocks,
                          int top_blocks, int idx_heads, int idx_dim, int idx_block, bool pool_f16) {
    const uint32_t canary_bits = f32_bits(kCanary);
    const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
    const double inv_sqrt_d = 1.0 / std::sqrt((double) idx_dim);
    double max_rel = 0.0;
    for (int t = 0; t < rows; ++t) {
        const long long nv = (at[2 * t] + 1) / idx_block;
        for (int b = 0; b < score_stride; ++b) {
            const size_t idx = (size_t) t * (size_t) score_stride + (size_t) b;
            const uint32_t gb = f32_bits(got[idx]);
            if (b >= max_blocks || nv <= top_blocks) {
                if (gb != canary_bits) {
                    std::fprintf(stderr, "FAIL [%s]: canary modified at t=%d b=%d\n", label, t, b);
                    std::exit(1);
                }
                continue;
            }
            if (b >= nv) {
                if (gb != neg_inf_bits) {
                    std::fprintf(stderr, "FAIL [%s]: expected -INF at t=%d b=%d\n", label, t, b);
                    std::exit(1);
                }
                continue;
            }
            const int pb = row_pfx_blk[t] > 0 ? row_pfx_blk[t] : 0;
            const bool in_pfx = (b < pb);
            const int lb = in_pfx ? b : (b - pb);
            double total = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = iq.data() + ((size_t) t * (size_t) idx_heads + (size_t) h) * (size_t) idx_dim;
                double d = 0.0;
                for (int i = 0; i < idx_dim; ++i) {
                    const size_t off = (size_t) lb * (size_t) idx_dim + (size_t) i;
                    const double kv = pool_f16
                        ? (double) strata::quant::fp16_to_fp32((in_pfx ? row_pool_f16[t] : row_sfx_f16[t])[off])
                        : (double) (in_pfx ? row_pool_f32[t] : row_sfx_f32[t])[off];
                    d += kv * (double) qh[i];
                }
                if (d > 0.0) total += d;
            }
            const double ref = total * inv_sqrt_d;
            const double denom = std::max(std::fabs(ref), 1.0);
            const double rel = std::fabs((double) got[idx] - ref) / denom;
            max_rel = std::max(max_rel, rel);
            if (!std::isfinite(got[idx]) || rel > 1e-5) {
                std::fprintf(stderr, "FAIL [%s]: t=%d b=%d got=%g ref=%g rel=%.2e\n",
                             label, t, b, (double) got[idx], ref, rel);
                std::exit(1);
            }
        }
    }
    std::printf("[scalar] %-36s max_rel=%.2e\n", label, max_rel);
}

void poison_tail_f32(std::vector<float>& buf, int start_blk, int end_blk, int idx_dim) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int b = start_blk; b < end_blk; ++b) {
        for (int d = 0; d < idx_dim; ++d) buf[(size_t) b * (size_t) idx_dim + (size_t) d] = qnan;
    }
}

void poison_tail_f16(std::vector<uint16_t>& buf, int start_blk, int end_blk, int idx_dim) {
    for (int b = start_blk; b < end_blk; ++b) {
        for (int d = 0; d < idx_dim; ++d) buf[(size_t) b * (size_t) idx_dim + (size_t) d] = 0x7E00u;
    }
}

// 0) Toggle policy test (default OFF, override works, Metal toggle stays untouched).
void test_env_toggle() {
    check(!qsa_shared_pfx_enabled(), "STRATA_POLY_QSA_SHARED_PFX must default OFF");
    set_qsa_shared_pfx_for_test(1);
    check(qsa_shared_pfx_enabled(), "set_qsa_shared_pfx_for_test(1) must enable");
    check(!qsa_tree_shared_pfx_enabled(), "set_qsa_shared_pfx_for_test must not mutate Metal toggle");
    set_qsa_shared_pfx_for_test(0);
    check(!qsa_shared_pfx_enabled(), "set_qsa_shared_pfx_for_test(0) must disable");
    set_qsa_shared_pfx_for_test(-1);
    check(!qsa_shared_pfx_enabled(), "set_qsa_shared_pfx_for_test(-1) must restore default OFF");
    std::printf("[0] toggle policy (default OFF, isolated from Metal)   : PASS\n");
}

// 1) Uniform shared-prefix group, partial tail CTA, all-inactive early exit, and uniform non-CoW suffix.
void test_uniform_groups(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 16;

    // 1a) Single shared-prefix group across rows = 32, 16, 8, 2 (plus partial tail max_blocks = 517, stride = 528).
    {
        constexpr int pfx_blocks = 512, max_blocks = 544, sfx_cap = max_blocks - pfx_blocks;
        auto pfx_f32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
        auto pfx_f16 = to_f16_vec(pfx_f32);
        DevBuf<float> d_pfx_f32(pfx_f32.size());
        DevBuf<uint16_t> d_pfx_f16(pfx_f16.size());
        d_pfx_f32.upload(pfx_f32);
        d_pfx_f16.upload(pfx_f16);

        // Give each row its own suffix pool so both uniform-prefix CTAs and suffix CTAs are exercised.
        constexpr int max_rows = 32;
        std::vector<std::vector<float>> sfx_f32_h(max_rows);
        std::vector<std::vector<uint16_t>> sfx_f16_h(max_rows);
        std::vector<DevBuf<float>> d_sfx_f32(max_rows);
        std::vector<DevBuf<uint16_t>> d_sfx_f16(max_rows);
        for (int r = 0; r < max_rows; ++r) {
            sfx_f32_h[r] = rand_uniform((size_t) sfx_cap * idx_dim, rng);
            sfx_f16_h[r] = to_f16_vec(sfx_f32_h[r]);
            d_sfx_f32[r].alloc(sfx_f32_h[r].size());
            d_sfx_f16[r].alloc(sfx_f16_h[r].size());
            d_sfx_f32[r].upload(sfx_f32_h[r]);
            d_sfx_f16[r].upload(sfx_f16_h[r]);
        }

        for (int rows : {32, 16, 8, 2}) {
            const int cur_max_blocks = (rows == 16) ? 517 : max_blocks;  // partial tail CTA inside pfx_blocks
            const int score_stride = cur_max_blocks + 16;
            auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
            std::vector<long long> at((size_t) rows * 2);
            QsaSegRowMap rm{};
            std::vector<QsaSegSlot> slots_f32(rows), slots_f16(rows);
            for (int r = 0; r < rows; ++r) {
                const int nv = (rows == 16) ? (508 + (r % 6)) : (520 + (r % 25));
                at[2 * r] = (long long) nv * idx_block - 1;
                at[2 * r + 1] = at[2 * r];
                rm.slot[r] = static_cast<uint8_t>(r);
                slots_f32[r].pfx_idx_pool = slot_const_ptr(d_pfx_f32.ptr);
                slots_f32[r].idx_pool = slot_mut_ptr(d_sfx_f32[r].ptr);
                slots_f32[r].pfx_blocks = pfx_blocks;
                slots_f16[r].pfx_idx_pool = slot_const_ptr(d_pfx_f16.ptr);
                slots_f16[r].idx_pool = slot_mut_ptr(d_sfx_f16[r].ptr);
                slots_f16[r].pfx_blocks = pfx_blocks;
            }
            const std::vector<float> canary((size_t) rows * score_stride, kCanary);
            DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
            DevBuf<long long> d_at(at.size());
            DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
            d_iq.upload(iq);
            d_at.upload(at);
            d_sl32.upload(slots_f32);
            d_sl16.upload(slots_f16);

            // FP32 0-ULP parity
            d_got.upload(canary);
            d_ref.upload(canary);
            q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, cur_max_blocks,
                             top_blocks, idx_heads, idx_dim, idx_block, rows, st);
            const bool ok32 = q4_qsa_score_seg_shared_pfx(
                d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, cur_max_blocks,
                top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false);
            check(ok32, "uniform fp32 launch failed");
            ck(cudaStreamSynchronize(st), "sync uniform fp32");
            verify_bit_exact("uniform_pfx_fp32", d_got.download(), d_ref.download(),
                             at, rows, score_stride, cur_max_blocks, top_blocks, idx_block);

            // FP16 0-ULP parity
            d_got.upload(canary);
            d_ref.upload(canary);
            launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, cur_max_blocks,
                           top_blocks, idx_heads, idx_dim, idx_block, rows, st);
            const bool ok16 = q4_qsa_score_seg_shared_pfx(
                d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, cur_max_blocks,
                top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true);
            check(ok16, "uniform fp16 launch failed");
            ck(cudaStreamSynchronize(st), "sync uniform fp16");
            verify_bit_exact("uniform_pfx_fp16", d_got.download(), d_ref.download(),
                             at, rows, score_stride, cur_max_blocks, top_blocks, idx_block);
        }
    }

    // 1b) Uniform non-CoW suffix group (pfx_blocks == 0, shared idx_pool) e.g. BMTP 2-row and 8-row.
    for (int rows : {2, 8}) {
        constexpr int max_blocks = 96, score_stride = 112;
        auto sfx_f32 = rand_uniform((size_t) max_blocks * idx_dim, rng);
        poison_tail_f32(sfx_f32, 70, max_blocks, idx_dim);
        auto sfx_f16 = to_f16_vec(sfx_f32);
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        std::vector<long long> at((size_t) rows * 2);
        QsaSegRowMap rm{};
        std::vector<QsaSegSlot> sl32(1), sl16(1);
        DevBuf<float> d_sfx32(sfx_f32.size()), d_iq(iq.size());
        DevBuf<uint16_t> d_sfx16(sfx_f16.size());
        d_sfx32.upload(sfx_f32);
        d_sfx16.upload(sfx_f16);
        d_iq.upload(iq);
        sl32[0].idx_pool = slot_mut_ptr(d_sfx32.ptr);
        sl16[0].idx_pool = slot_mut_ptr(d_sfx16.ptr);
        for (int r = 0; r < rows; ++r) {
            at[2 * r] = (long long) (64 + (r % 7)) * idx_block - 1;
            at[2 * r + 1] = at[2 * r];
            rm.slot[r] = 0;
        }
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl32(1), d_sl16(1);
        d_at.upload(at);
        d_sl32.upload(sl32);
        d_sl16.upload(sl16);

        d_got.upload(canary);
        d_ref.upload(canary);
        q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false),
              "uniform sfx fp32 launch failed");
        ck(cudaStreamSynchronize(st), "sync uniform sfx fp32");
        verify_bit_exact("uniform_sfx_fp32", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);

        d_got.upload(canary);
        d_ref.upload(canary);
        launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                       top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true),
              "uniform sfx fp16 launch failed");
        ck(cudaStreamSynchronize(st), "sync uniform sfx fp16");
        verify_bit_exact("uniform_sfx_fp16", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);
    }

    // 1c) All rows inactive (nv <= top_blocks): must leave canary scores completely untouched.
    {
        constexpr int rows = 4, max_blocks = 32, score_stride = 40;
        std::vector<long long> at((size_t) rows * 2, (long long) top_blocks * idx_block - 1);
        std::vector<QsaSegSlot> sl(1);  // null pools: must never be dereferenced for inactive rows
        QsaSegRowMap rm{};
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl(1);
        d_iq.upload(iq);
        d_at.upload(at);
        d_sl.upload(sl);
        d_got.upload(canary);
        d_ref.upload(canary);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st),
              "all-inactive launch failed");
        ck(cudaStreamSynchronize(st), "sync all-inactive");
        verify_bit_exact("all_inactive", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);
    }
    std::printf("[1] uniform pfx (R=32/16/8/2, tail), uniform sfx, inactive : PASS (0-ULP)\n");
}

// 2) Multi-room mixed batch: 3 distinct (pfx_idx_pool, pfx_blocks) groups + 1 non-CoW BMTP pair +
//    1 solo non-CoW row + 1 short inactive row (canary untouched) + NaN poison on uncommitted blocks.
void test_mixed_multi_room(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 12;
    constexpr int max_blocks = 152, score_stride = 168;
    constexpr int rows = 13;  // 4 (grpA) + 3 (grpB) + 2 (grpC) + 2 (BMTP non-CoW) + 1 (solo) + 1 (inactive)

    struct PoolPair {
        DevBuf<float> f32;
        DevBuf<uint16_t> f16;
        void init(int blks, int valid_blks, std::mt19937& rng) {
            auto h32 = rand_uniform((size_t) blks * idx_dim, rng);
            poison_tail_f32(h32, valid_blks, blks, idx_dim);
            auto h16 = to_f16_vec(h32);
            f32.alloc(h32.size());
            f16.alloc(h16.size());
            f32.upload(h32);
            f16.upload(h16);
        }
    };

    PoolPair pfxA, pfxB, pfxC, sfxShared, sfxSolo;
    pfxA.init(128, 128, rng);
    pfxB.init(96, 96, rng);
    pfxC.init(64, 64, rng);
    sfxShared.init(max_blocks, 80, rng);
    sfxSolo.init(max_blocks, 55, rng);

    std::vector<PoolPair> cow_sfx(9);
    const int cow_cap[9] = {24, 24, 24, 24, 56, 56, 56, 88, 88};
    const int cow_nv[9] = {135, 140, 148, 120, 110, 145, 96, 70, 90};
    const int cow_pb[9] = {128, 128, 128, 128, 96, 96, 96, 64, 64};
    for (int i = 0; i < 9; ++i) cow_sfx[i].init(cow_cap[i], std::max(0, cow_nv[i] - cow_pb[i]), rng);

    std::vector<QsaSegSlot> sl32(rows), sl16(rows);
    std::vector<long long> at((size_t) rows * 2);
    QsaSegRowMap rm{};
    for (int r = 0; r < rows; ++r) rm.slot[r] = static_cast<uint8_t>(r);

    // Shuffle row order slightly to ensure grouping handles non-contiguous rows sharing a pool.
    const int order[rows] = {0, 9, 4, 12, 1, 7, 10, 5, 11, 2, 8, 6, 3};
    const PoolPair* pfx_of[9] = {&pfxA, &pfxA, &pfxA, &pfxA, &pfxB, &pfxB, &pfxB, &pfxC, &pfxC};
    for (int r = 0; r < rows; ++r) {
        const int logical = order[r];
        if (logical < 9) {
            sl32[r].pfx_idx_pool = slot_const_ptr(pfx_of[logical]->f32.ptr);
            sl32[r].idx_pool = slot_mut_ptr(cow_sfx[logical].f32.ptr);
            sl32[r].pfx_blocks = cow_pb[logical];
            sl16[r].pfx_idx_pool = slot_const_ptr(pfx_of[logical]->f16.ptr);
            sl16[r].idx_pool = slot_mut_ptr(cow_sfx[logical].f16.ptr);
            sl16[r].pfx_blocks = cow_pb[logical];
            at[2 * r] = (long long) cow_nv[logical] * idx_block - 1;
        } else if (logical == 9 || logical == 10) {
            sl32[r].idx_pool = slot_mut_ptr(sfxShared.f32.ptr);
            sl16[r].idx_pool = slot_mut_ptr(sfxShared.f16.ptr);
            at[2 * r] = (long long) (logical == 9 ? 75 : 80) * idx_block - 1;
        } else if (logical == 11) {
            sl32[r].idx_pool = slot_mut_ptr(sfxSolo.f32.ptr);
            sl16[r].idx_pool = slot_mut_ptr(sfxSolo.f16.ptr);
            at[2 * r] = (long long) 55 * idx_block - 1;
        } else {
            // Inactive short row (nv == top_blocks): leave pool pointers null to prove they are untouched.
            at[2 * r] = (long long) top_blocks * idx_block - 1;
        }
        at[2 * r + 1] = at[2 * r];
    }

    auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
    const std::vector<float> canary((size_t) rows * score_stride, kCanary);
    DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
    DevBuf<long long> d_at(at.size());
    DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
    d_iq.upload(iq);
    d_at.upload(at);
    d_sl32.upload(sl32);
    d_sl16.upload(sl16);

    d_got.upload(canary);
    d_ref.upload(canary);
    q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                     top_blocks, idx_heads, idx_dim, idx_block, rows, st);
    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                      top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false),
          "mixed fp32 launch failed");
    ck(cudaStreamSynchronize(st), "sync mixed fp32");
    verify_bit_exact("mixed_multi_room_fp32", d_got.download(), d_ref.download(),
                     at, rows, score_stride, max_blocks, top_blocks, idx_block);

    d_got.upload(canary);
    d_ref.upload(canary);
    launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                   top_blocks, idx_heads, idx_dim, idx_block, rows, st);
    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                      top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true),
          "mixed fp16 launch failed");
    ck(cudaStreamSynchronize(st), "sync mixed fp16");
    verify_bit_exact("mixed_multi_room_fp16", d_got.download(), d_ref.download(),
                     at, rows, score_stride, max_blocks, top_blocks, idx_block);

    std::printf("[2] mixed multi-room (3 pfx + BMTP + solo + inactive)  : PASS (0-ULP)\n");
}

// 3) Boundary CTA straddling non-multiple-of-8 pfx_blocks=13 + cross-kind (pfx vs non-CoW) pointer reuse.
void test_boundary_cta_straddle(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 4;
    constexpr int pfx_blocks = 13, max_blocks = 30, score_stride = 40;
    constexpr int rows = 5;

    auto pfx32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
    auto pfx16 = to_f16_vec(pfx32);
    auto sfxA32 = rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng);
    poison_tail_f32(sfxA32, 6, max_blocks - pfx_blocks, idx_dim);
    auto sfxA16 = to_f16_vec(sfxA32);
    auto sfxB32 = rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng);
    poison_tail_f32(sfxB32, 12, max_blocks - pfx_blocks, idx_dim);
    auto sfxB16 = to_f16_vec(sfxB32);

    DevBuf<float> d_pfx32(pfx32.size()), d_sfxA32(sfxA32.size()), d_sfxB32(sfxB32.size());
    DevBuf<uint16_t> d_pfx16(pfx16.size()), d_sfxA16(sfxA16.size()), d_sfxB16(sfxB16.size());
    d_pfx32.upload(pfx32);
    d_sfxA32.upload(sfxA32);
    d_sfxB32.upload(sfxB32);
    d_pfx16.upload(pfx16);
    d_sfxA16.upload(sfxA16);
    d_sfxB16.upload(sfxB16);

    std::vector<QsaSegSlot> sl32(rows), sl16(rows);
    const int nvs[rows] = {10, 13, 19, 25, 11};
    // Row 4 is non-CoW pointing directly at pfx32/pfx16 with pfx_blocks=0 (same block addr reuse for b < 11).
    for (int r = 0; r < rows; ++r) {
        if (r == 4) {
            sl32[r].idx_pool = slot_mut_ptr(d_pfx32.ptr);
            sl16[r].idx_pool = slot_mut_ptr(d_pfx16.ptr);
            sl32[r].pfx_blocks = 0;
            sl16[r].pfx_blocks = 0;
        } else {
            sl32[r].pfx_idx_pool = slot_const_ptr(d_pfx32.ptr);
            sl16[r].pfx_idx_pool = slot_const_ptr(d_pfx16.ptr);
            sl32[r].idx_pool = slot_mut_ptr(r == 3 ? d_sfxB32.ptr : d_sfxA32.ptr);
            sl16[r].idx_pool = slot_mut_ptr(r == 3 ? d_sfxB16.ptr : d_sfxA16.ptr);
            sl32[r].pfx_blocks = pfx_blocks;
            sl16[r].pfx_blocks = pfx_blocks;
        }
    }

    std::vector<long long> at((size_t) rows * 2);
    QsaSegRowMap rm{};
    for (int r = 0; r < rows; ++r) {
        at[2 * r] = (long long) nvs[r] * idx_block - 1;
        at[2 * r + 1] = at[2 * r];
        rm.slot[r] = static_cast<uint8_t>(r);
    }

    auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
    const std::vector<float> canary((size_t) rows * score_stride, kCanary);
    DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
    DevBuf<long long> d_at(at.size());
    DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
    d_iq.upload(iq);
    d_at.upload(at);
    d_sl32.upload(sl32);
    d_sl16.upload(sl16);

    d_got.upload(canary);
    d_ref.upload(canary);
    q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                     top_blocks, idx_heads, idx_dim, idx_block, rows, st);
    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                      top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false),
          "boundary fp32 launch failed");
    ck(cudaStreamSynchronize(st), "sync boundary fp32");
    verify_bit_exact("boundary_straddle_fp32", d_got.download(), d_ref.download(),
                     at, rows, score_stride, max_blocks, top_blocks, idx_block);

    d_got.upload(canary);
    d_ref.upload(canary);
    launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                   top_blocks, idx_heads, idx_dim, idx_block, rows, st);
    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                      top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true),
          "boundary fp16 launch failed");
    ck(cudaStreamSynchronize(st), "sync boundary fp16");
    verify_bit_exact("boundary_straddle_fp16", d_got.download(), d_ref.download(),
                     at, rows, score_stride, max_blocks, top_blocks, idx_block);

    std::printf("[3] boundary CTA straddle (pfx_blocks=13, pad, reuse)   : PASS (0-ULP)\n");
}

// 4) Indirect d_row_map with row_off=0 and row_off=5 + CUDA Graph capture/replay with swapped d_row_map.
void test_indirect_row_map_and_graph(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 8;
    constexpr int n_slots = 4, pfx_blocks = 40, max_blocks = 72, score_stride = 80;
    constexpr int rows = 6;

    auto pfxA32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
    auto pfxB32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
    auto sfx032 = rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng);
    auto sfx132 = rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng);
    auto sfx232 = rand_uniform((size_t) max_blocks * idx_dim, rng);
    auto sfx332 = rand_uniform((size_t) max_blocks * idx_dim, rng);

    DevBuf<float> d_pfxA32(pfxA32.size()), d_pfxB32(pfxB32.size());
    DevBuf<float> d_sfx032(sfx032.size()), d_sfx132(sfx132.size()), d_sfx232(sfx232.size()), d_sfx332(sfx332.size());
    d_pfxA32.upload(pfxA32);
    d_pfxB32.upload(pfxB32);
    d_sfx032.upload(sfx032);
    d_sfx132.upload(sfx132);
    d_sfx232.upload(sfx232);
    d_sfx332.upload(sfx332);

    std::vector<QsaSegSlot> slots(n_slots);
    slots[0].pfx_idx_pool = slot_const_ptr(d_pfxA32.ptr);
    slots[0].idx_pool = slot_mut_ptr(d_sfx032.ptr);
    slots[0].pfx_blocks = pfx_blocks;
    slots[1].pfx_idx_pool = slot_const_ptr(d_pfxA32.ptr);
    slots[1].idx_pool = slot_mut_ptr(d_sfx132.ptr);
    slots[1].pfx_blocks = pfx_blocks;
    slots[2].pfx_idx_pool = slot_const_ptr(d_pfxB32.ptr);
    slots[2].idx_pool = slot_mut_ptr(d_sfx232.ptr);
    slots[2].pfx_blocks = 24;
    slots[3].idx_pool = slot_mut_ptr(d_sfx332.ptr);
    slots[3].pfx_blocks = 0;

    auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
    std::vector<long long> at_a = {50 * 4 - 1, 0, 56 * 4 - 1, 0, 8 * 4 - 1, 0, 62 * 4 - 1, 0, 44 * 4 - 1, 0, 38 * 4 - 1, 0};
    std::vector<long long> at_b = {60 * 4 - 1, 0, 30 * 4 - 1, 0, 48 * 4 - 1, 0, 64 * 4 - 1, 0, 6 * 4 - 1, 0, 52 * 4 - 1, 0};
    const std::vector<float> canary((size_t) rows * score_stride, kCanary);

    DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
    DevBuf<long long> d_at(rows * 2);
    DevBuf<QsaSegSlot> d_sl(n_slots);
    DevBuf<QsaSegRowMap> d_rm(1);
    d_iq.upload(iq);
    d_sl.upload(slots);

    QsaSegRowMap rm_a{}, rm_b{}, empty_rm{};
    const uint8_t map_a[rows] = {0, 1, 2, 2, 3, 1};
    const uint8_t map_b[rows] = {2, 3, 1, 0, 0, 2};
    for (int row_off : {0, 5}) {
        for (int r = 0; r < rows; ++r) {
            rm_a.slot[row_off + r] = map_a[r];
            rm_b.slot[row_off + r] = map_b[r];
        }
        d_rm.upload(std::vector<QsaSegRowMap>{rm_a});
        d_at.upload(at_a);
        d_got.upload(canary);
        d_ref.upload(canary);
        q4_qsa_score_seg(d_iq.ptr, d_sl.ptr, empty_rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, empty_rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off, false),
              "indirect d_row_map launch failed");
        ck(cudaStreamSynchronize(st), "sync indirect d_row_map");
        verify_bit_exact(row_off == 0 ? "indirect_row_off_0" : "indirect_row_off_5",
                         d_got.download(), d_ref.download(), at_a, rows, score_stride, max_blocks, top_blocks, idx_block);
    }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // CUDA Graph capture with row_off=5 and replay with swapped d_row_map & d_at.
    constexpr int row_off = 5;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "graph begin");
    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, empty_rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                      top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off, false),
          "graph capture launch failed");
    ck(cudaStreamEndCapture(st, &graph), "graph end");
    ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "graph inst");

    // Replay A
    d_rm.upload(std::vector<QsaSegRowMap>{rm_a});
    d_at.upload(at_a);
    d_got.upload(canary);
    d_ref.upload(canary);
    ck(cudaGraphLaunch(exec, st), "graph launch A");
    q4_qsa_score_seg(d_iq.ptr, d_sl.ptr, empty_rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                     top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off);
    ck(cudaStreamSynchronize(st), "sync graph A");
    verify_bit_exact("cuda_graph_replay_A", d_got.download(), d_ref.download(),
                     at_a, rows, score_stride, max_blocks, top_blocks, idx_block);

    // Replay B with swapped d_row_map and d_at (same captured graph).
    d_rm.upload(std::vector<QsaSegRowMap>{rm_b});
    d_at.upload(at_b);
    d_got.upload(canary);
    d_ref.upload(canary);
    ck(cudaGraphLaunch(exec, st), "graph launch B");
    q4_qsa_score_seg(d_iq.ptr, d_sl.ptr, empty_rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                     top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off);
    ck(cudaStreamSynchronize(st), "sync graph B");
    verify_bit_exact("cuda_graph_replay_B", d_got.download(), d_ref.download(),
                     at_b, rows, score_stride, max_blocks, top_blocks, idx_block);

    ck(cudaGraphExecDestroy(exec), "graphExecDestroy");
    ck(cudaGraphDestroy(graph), "graphDestroy");
    std::printf("[4] indirect d_row_map (row_off=0/5) + CUDA Graph replay : PASS (0-ULP)\n");
#else
    std::printf("[4] indirect d_row_map (row_off=0/5) (graph skipped HIP): PASS (0-ULP)\n");
#endif
}

// 5) idx_dim=64, misaligned pfx_idx_pool/idx_pool/idx_q fallback (FP32 & FP16), and invalid geometry returning false.
void test_dims_misaligned_and_guards(std::mt19937& rng, cudaStream_t st) {
    // 5a) idx_dim = 64 (both uniform and mixed multi-group, FP32 & FP16).
    {
        constexpr int idx_heads = 4, idx_dim = 64, idx_block = 4, top_blocks = 8;
        constexpr int pfx_blocks = 20, max_blocks = 36, score_stride = 48, rows = 6;
        auto pfx32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
        auto pfx16 = to_f16_vec(pfx32);
        auto sfxA32 = rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng);
        auto sfxA16 = to_f16_vec(sfxA32);
        auto sfxB32 = rand_uniform((size_t) max_blocks * idx_dim, rng);
        auto sfxB16 = to_f16_vec(sfxB32);
        DevBuf<float> d_pfx32(pfx32.size()), d_sfxA32(sfxA32.size()), d_sfxB32(sfxB32.size());
        DevBuf<uint16_t> d_pfx16(pfx16.size()), d_sfxA16(sfxA16.size()), d_sfxB16(sfxB16.size());
        d_pfx32.upload(pfx32);
        d_sfxA32.upload(sfxA32);
        d_sfxB32.upload(sfxB32);
        d_pfx16.upload(pfx16);
        d_sfxA16.upload(sfxA16);
        d_sfxB16.upload(sfxB16);

        std::vector<QsaSegSlot> sl32(rows), sl16(rows);
        std::vector<long long> at((size_t) rows * 2);
        QsaSegRowMap rm{};
        for (int r = 0; r < rows; ++r) {
            rm.slot[r] = static_cast<uint8_t>(r);
            at[2 * r] = (long long) (18 + r * 3) * idx_block - 1;
            at[2 * r + 1] = at[2 * r];
            if (r < 4) {
                sl32[r].pfx_idx_pool = slot_const_ptr(d_pfx32.ptr);
                sl32[r].idx_pool = slot_mut_ptr(d_sfxA32.ptr);
                sl32[r].pfx_blocks = pfx_blocks;
                sl16[r].pfx_idx_pool = slot_const_ptr(d_pfx16.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfxA16.ptr);
                sl16[r].pfx_blocks = pfx_blocks;
            } else {
                sl32[r].idx_pool = slot_mut_ptr(d_sfxB32.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfxB16.ptr);
            }
        }
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
        d_iq.upload(iq);
        d_at.upload(at);
        d_sl32.upload(sl32);
        d_sl16.upload(sl16);

        d_got.upload(canary);
        d_ref.upload(canary);
        q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false),
              "idx_dim=64 fp32 launch failed");
        ck(cudaStreamSynchronize(st), "sync d64 fp32");
        verify_bit_exact("idx_dim_64_fp32", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);

        d_got.upload(canary);
        d_ref.upload(canary);
        launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                       top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true),
              "idx_dim=64 fp16 launch failed");
        ck(cudaStreamSynchronize(st), "sync d64 fp16");
        verify_bit_exact("idx_dim_64_fp16", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);
    }

    // 5b) Misaligned pfx_idx_pool / idx_pool / idx_q for idx_dim=128 (verified against CPU FP64 scalar ref).
    {
        constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 4;
        constexpr int pfx_blocks = 12, max_blocks = 24, score_stride = 32, rows = 4;
        auto pfx32 = rand_uniform((size_t) pfx_blocks * idx_dim + 1, rng);
        auto sfx32 = rand_uniform((size_t) max_blocks * idx_dim + 1, rng);
        auto iq32 = rand_uniform((size_t) rows * idx_heads * idx_dim + 1, rng);
        auto pfx16 = to_f16_vec(pfx32);
        auto sfx16 = to_f16_vec(sfx32);
        DevBuf<float> d_pfx32(pfx32.size()), d_sfx32(sfx32.size()), d_iq32(iq32.size());
        DevBuf<uint16_t> d_pfx16(pfx16.size()), d_sfx16(sfx16.size());
        d_pfx32.upload(pfx32);
        d_sfx32.upload(sfx32);
        d_iq32.upload(iq32);
        d_pfx16.upload(pfx16);
        d_sfx16.upload(sfx16);

        // Shift base pointers by +1 element to break 16B (float4/idx_q) and 8B (uint2 FP16) alignment.
        const float* pfx32_m = d_pfx32.ptr + 1;
        float* sfx32_m = d_sfx32.ptr + 1;
        const uint16_t* pfx16_m = d_pfx16.ptr + 1;
        uint16_t* sfx16_m = d_sfx16.ptr + 1;
        const float* iq_m = d_iq32.ptr + 1;

        std::vector<QsaSegSlot> sl32(rows), sl16(rows);
        std::vector<long long> at((size_t) rows * 2);
        QsaSegRowMap rm{};
        std::vector<const float*> h_pfx32(rows, nullptr), h_sfx32(rows, nullptr);
        std::vector<const uint16_t*> h_pfx16(rows, nullptr), h_sfx16(rows, nullptr);
        std::vector<int> h_pb(rows, 0);
        for (int r = 0; r < rows; ++r) {
            rm.slot[r] = static_cast<uint8_t>(r);
            at[2 * r] = (long long) (10 + r * 4) * idx_block - 1;
            at[2 * r + 1] = at[2 * r];
            if (r < 3) {
                sl32[r].pfx_idx_pool = slot_const_ptr(pfx32_m);
                sl32[r].idx_pool = slot_mut_ptr(sfx32_m);
                sl32[r].pfx_blocks = pfx_blocks;
                sl16[r].pfx_idx_pool = slot_const_ptr(pfx16_m);
                sl16[r].idx_pool = slot_mut_ptr(sfx16_m);
                sl16[r].pfx_blocks = pfx_blocks;
                h_pfx32[r] = pfx32.data() + 1;
                h_sfx32[r] = sfx32.data() + 1;
                h_pfx16[r] = pfx16.data() + 1;
                h_sfx16[r] = sfx16.data() + 1;
                h_pb[r] = pfx_blocks;
            } else {
                sl32[r].idx_pool = slot_mut_ptr(sfx32_m);
                sl16[r].idx_pool = slot_mut_ptr(sfx16_m);
                h_sfx32[r] = sfx32.data() + 1;
                h_sfx16[r] = sfx16.data() + 1;
            }
        }
        std::vector<float> iq_shifted(iq32.begin() + 1, iq32.end());
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_got(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
        d_at.upload(at);
        d_sl32.upload(sl32);
        d_sl16.upload(sl16);

        d_got.upload(canary);
        check(q4_qsa_score_seg_shared_pfx(iq_m, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false),
              "misaligned fp32 launch failed");
        ck(cudaStreamSynchronize(st), "sync misaligned fp32");
        verify_vs_cpu_scalar("misaligned_idx_dim128_fp32", d_got.download(), iq_shifted,
                             h_pfx32, h_pfx16, h_pb, h_sfx32, h_sfx16,
                             at, rows, score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, false);

        d_got.upload(canary);
        check(q4_qsa_score_seg_shared_pfx(iq_m, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true),
              "misaligned fp16 launch failed");
        ck(cudaStreamSynchronize(st), "sync misaligned fp16");
        verify_vs_cpu_scalar("misaligned_idx_dim128_fp16", d_got.download(), iq_shifted,
                             h_pfx32, h_pfx16, h_pb, h_sfx32, h_sfx16,
                             at, rows, score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, true);
    }

    // 5c) Unsupported geometry must return false without launching or touching score buffer.
    {
        DevBuf<float> d_iq(16 * 4 * 128), d_sc(64);
        DevBuf<long long> d_at(64 * 2);
        DevBuf<QsaSegSlot> d_sl(1);
        DevBuf<QsaSegRowMap> d_rm(1);
        QsaSegRowMap rm{};
        const std::vector<float> canary(64, kCanary);
        d_sc.upload(canary);

        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 1, st),
              "rows=1 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 0, st),
              "rows=0 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 65, st),
              "rows=65 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 0, 4, 4, 128, 4, 2, st),
              "max_blocks=0 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 7, 8, 4, 4, 128, 4, 2, st),
              "score_stride<max_blocks must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 0, 128, 4, 2, st),
              "idx_heads=0 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 100, 4, 2, st),
              "idx_dim not multiple of 32 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 288, 4, 2, st),
              "idx_dim>256 must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 0, 2, st),
              "idx_block=0 must return false");
        check(!q4_qsa_score_seg_shared_pfx(nullptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 2, st),
              "null idx_q must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 2, st,
                                           d_rm.ptr, -1),
              "negative row_off must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 2, st,
                                           d_rm.ptr, kQsaSegMaxRows - 1),
              "row_off+rows overflow must return false");
        check(!q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_sc.ptr, 8, 8, 4, 4, 128, 4, 2, st,
                                           d_rm.ptr, INT_MAX),
              "INT_MAX row_off must return false");

        const auto after = d_sc.download();
        for (float v : after) check(f32_bits(v) == f32_bits(kCanary), "rejected call mutated score");
    }

    std::printf("[5] idx_dim=64, misaligned fallback, geometry guards       : PASS\n");
}

// 6) Edge cases: rows=64 (done bit 63), idx_dim=256 (k_reg[8]), FP16 CUDA Graph replay,
//    n_act=1 uniform prefix + exact b_end==pb boundary, negative pfx_blocks, and top_blocks==-1 with nv==0.
void test_extra_edge_cases(std::mt19937& rng, cudaStream_t st) {
    // 6a) rows == 64 (bit 63 of 64-bit done mask in multi-group Step 4b), FP32 & FP16.
    {
        constexpr int rows = 64, idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 8;
        constexpr int pfx_blocks = 16, max_blocks = 32, score_stride = 40;
        static_assert(rows == kQsaSegMaxRows, "bit 63 test expects rows == kQsaSegMaxRows");
        auto pfxA32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
        auto pfxB32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
        auto sfx32 = rand_uniform((size_t) max_blocks * idx_dim, rng);
        auto pfxA16 = to_f16_vec(pfxA32), pfxB16 = to_f16_vec(pfxB32), sfx16 = to_f16_vec(sfx32);
        DevBuf<float> d_pfxA32(pfxA32.size()), d_pfxB32(pfxB32.size()), d_sfx32(sfx32.size());
        DevBuf<uint16_t> d_pfxA16(pfxA16.size()), d_pfxB16(pfxB16.size()), d_sfx16(sfx16.size());
        d_pfxA32.upload(pfxA32);
        d_pfxB32.upload(pfxB32);
        d_sfx32.upload(sfx32);
        d_pfxA16.upload(pfxA16);
        d_pfxB16.upload(pfxB16);
        d_sfx16.upload(sfx16);

        std::vector<QsaSegSlot> sl32(rows), sl16(rows);
        std::vector<long long> at((size_t) rows * 2);
        QsaSegRowMap rm{};
        for (int r = 0; r < rows; ++r) {
            rm.slot[r] = static_cast<uint8_t>(r);
            const int nv = (r == rows - 1) ? max_blocks : (20 + (r % 13));
            at[2 * r] = (long long) nv * idx_block - 1;
            at[2 * r + 1] = at[2 * r];
            if (r == rows - 1) {
                sl32[r].idx_pool = slot_mut_ptr(d_sfx32.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfx16.ptr);
            } else if ((r & 1) == 0) {
                sl32[r].pfx_idx_pool = slot_const_ptr(d_pfxA32.ptr);
                sl32[r].idx_pool = slot_mut_ptr(d_sfx32.ptr);
                sl32[r].pfx_blocks = pfx_blocks;
                sl16[r].pfx_idx_pool = slot_const_ptr(d_pfxA16.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfx16.ptr);
                sl16[r].pfx_blocks = pfx_blocks;
            } else {
                sl32[r].pfx_idx_pool = slot_const_ptr(d_pfxB32.ptr);
                sl32[r].idx_pool = slot_mut_ptr(d_sfx32.ptr);
                sl32[r].pfx_blocks = 12;
                sl16[r].pfx_idx_pool = slot_const_ptr(d_pfxB16.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfx16.ptr);
                sl16[r].pfx_blocks = 12;
            }
        }
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
        d_iq.upload(iq);
        d_at.upload(at);
        d_sl32.upload(sl32);
        d_sl16.upload(sl16);

        d_got.upload(canary);
        d_ref.upload(canary);
        q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, false),
              "rows=64 fp32 launch failed");
        ck(cudaStreamSynchronize(st), "sync rows=64 fp32");
        verify_bit_exact("rows_64_done_bit63_fp32", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);

        d_got.upload(canary);
        d_ref.upload(canary);
        launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                       top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, true),
              "rows=64 fp16 launch failed");
        ck(cudaStreamSynchronize(st), "sync rows=64 fp16");
        verify_bit_exact("rows_64_done_bit63_fp16", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);
    }

    // 6b) idx_dim == 256 (full k_reg[8]), uniform prefix + mixed multi-group, FP32 & FP16.
    {
        constexpr int rows = 5, idx_heads = 4, idx_dim = 256, idx_block = 4, top_blocks = 8;
        constexpr int pfx_blocks = 16, max_blocks = 28, score_stride = 32;
        auto pfx32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
        auto sfxA32 = rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng);
        auto sfxB32 = rand_uniform((size_t) max_blocks * idx_dim, rng);
        auto pfx16 = to_f16_vec(pfx32), sfxA16 = to_f16_vec(sfxA32), sfxB16 = to_f16_vec(sfxB32);
        DevBuf<float> d_pfx32(pfx32.size()), d_sfxA32(sfxA32.size()), d_sfxB32(sfxB32.size());
        DevBuf<uint16_t> d_pfx16(pfx16.size()), d_sfxA16(sfxA16.size()), d_sfxB16(sfxB16.size());
        d_pfx32.upload(pfx32);
        d_sfxA32.upload(sfxA32);
        d_sfxB32.upload(sfxB32);
        d_pfx16.upload(pfx16);
        d_sfxA16.upload(sfxA16);
        d_sfxB16.upload(sfxB16);

        std::vector<QsaSegSlot> sl32(rows), sl16(rows);
        std::vector<long long> at((size_t) rows * 2);
        QsaSegRowMap rm{};
        for (int r = 0; r < rows; ++r) {
            rm.slot[r] = static_cast<uint8_t>(r);
            at[2 * r] = (long long) (18 + r * 2) * idx_block - 1;
            at[2 * r + 1] = at[2 * r];
            if (r < 3) {
                sl32[r].pfx_idx_pool = slot_const_ptr(d_pfx32.ptr);
                sl32[r].idx_pool = slot_mut_ptr(d_sfxA32.ptr);
                sl32[r].pfx_blocks = pfx_blocks;
                sl16[r].pfx_idx_pool = slot_const_ptr(d_pfx16.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfxA16.ptr);
                sl16[r].pfx_blocks = pfx_blocks;
            } else {
                sl32[r].idx_pool = slot_mut_ptr(d_sfxB32.ptr);
                sl16[r].idx_pool = slot_mut_ptr(d_sfxB16.ptr);
            }
        }
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl32(rows), d_sl16(rows);
        d_iq.upload(iq);
        d_at.upload(at);
        d_sl32.upload(sl32);
        d_sl16.upload(sl16);

        for (int n_run : {3, rows}) {  // 3 = uniform prefix (uni_mode=1), 5 = mixed (uni_mode=0)
            d_got.upload(canary);
            d_ref.upload(canary);
            q4_qsa_score_seg(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                             top_blocks, idx_heads, idx_dim, idx_block, n_run, st);
            check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl32.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                              top_blocks, idx_heads, idx_dim, idx_block, n_run, st, nullptr, 0, false),
                  "idx_dim=256 fp32 launch failed");
            ck(cudaStreamSynchronize(st), "sync d256 fp32");
            verify_bit_exact(n_run == 3 ? "idx_dim_256_uni_fp32" : "idx_dim_256_mix_fp32",
                             d_got.download(), d_ref.download(), at, n_run, score_stride, max_blocks, top_blocks, idx_block);

            d_got.upload(canary);
            d_ref.upload(canary);
            launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                           top_blocks, idx_heads, idx_dim, idx_block, n_run, st);
            check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                              top_blocks, idx_heads, idx_dim, idx_block, n_run, st, nullptr, 0, true),
                  "idx_dim=256 fp16 launch failed");
            ck(cudaStreamSynchronize(st), "sync d256 fp16");
            verify_bit_exact(n_run == 3 ? "idx_dim_256_uni_fp16" : "idx_dim_256_mix_fp16",
                             d_got.download(), d_ref.download(), at, n_run, score_stride, max_blocks, top_blocks, idx_block);
        }
    }

    // 6c) n_act==1 uniform prefix + exact b_end==pb (pfx_blocks=16, max_blocks=24) + negative pfx_blocks clamped to 0.
    {
        constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 4;
        constexpr int pfx_blocks = 16, max_blocks = 24, score_stride = 32;
        auto pfx32 = rand_uniform((size_t) pfx_blocks * idx_dim, rng);
        auto sfx32 = rand_uniform((size_t) max_blocks * idx_dim, rng);
        DevBuf<float> d_pfx32(pfx32.size()), d_sfx32(sfx32.size());
        d_pfx32.upload(pfx32);
        d_sfx32.upload(sfx32);

        // Subcase: n_act==1 (row 0 inactive with null pools, row 1 active with pfx_blocks=16 == exact b_end of CTA 1).
        std::vector<QsaSegSlot> sl(2);
        sl[1].pfx_idx_pool = slot_const_ptr(d_pfx32.ptr);
        sl[1].idx_pool = slot_mut_ptr(d_sfx32.ptr);
        sl[1].pfx_blocks = pfx_blocks;
        std::vector<long long> at = {(long long) top_blocks * idx_block - 1, 0, 22LL * idx_block - 1, 0};
        QsaSegRowMap rm{};
        rm.slot[0] = 0;
        rm.slot[1] = 1;
        auto iq = rand_uniform((size_t) 2 * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) 2 * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl(2);
        d_iq.upload(iq);
        d_at.upload(at);
        d_sl.upload(sl);
        d_got.upload(canary);
        d_ref.upload(canary);
        q4_qsa_score_seg(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, 2, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, 2, st),
              "n_act=1 b_end==pb launch failed");
        ck(cudaStreamSynchronize(st), "sync n_act=1 b_end==pb");
        verify_bit_exact("n_act1_uni_pfx_bend_eq_pb", d_got.download(), d_ref.download(),
                         at, 2, score_stride, max_blocks, top_blocks, idx_block);

        // Subcase: negative pfx_blocks must clamp to 0 and never dereference bogus pfx_idx_pool.
        sl[0].pfx_idx_pool = slot_const_ptr(reinterpret_cast<const void*>(uintptr_t(0xDEAD0000ULL)));
        sl[0].idx_pool = slot_mut_ptr(d_sfx32.ptr);
        sl[0].pfx_blocks = -5;
        sl[1].pfx_idx_pool = slot_const_ptr(reinterpret_cast<const void*>(uintptr_t(0xBEEF0000ULL)));
        sl[1].idx_pool = slot_mut_ptr(d_sfx32.ptr);
        sl[1].pfx_blocks = -1;
        at = {18LL * idx_block - 1, 0, 21LL * idx_block - 1, 0};
        d_sl.upload(sl);
        d_at.upload(at);
        d_got.upload(canary);
        d_ref.upload(canary);
        q4_qsa_score_seg(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, 2, st);
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, 2, st),
              "negative pfx_blocks launch failed");
        ck(cudaStreamSynchronize(st), "sync negative pfx_blocks");
        verify_bit_exact("negative_pfx_blocks", d_got.download(), d_ref.download(),
                         at, 2, score_stride, max_blocks, top_blocks, idx_block);
    }

    // 6d) top_blocks == -1 with empty row (at[2*r] == -1, nv == 0) holding null pool pointers.
    {
        constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = -1;
        constexpr int max_blocks = 16, score_stride = 24, rows = 2;
        auto sfx32 = rand_uniform((size_t) max_blocks * idx_dim, rng);
        DevBuf<float> d_sfx32(sfx32.size());
        d_sfx32.upload(sfx32);
        std::vector<QsaSegSlot> sl(rows);
        sl[1].idx_pool = slot_mut_ptr(d_sfx32.ptr);  // sl[0] stays all-null
        QsaSegRowMap rm{};
        rm.slot[0] = 0;
        rm.slot[1] = 1;
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(rows * 2);
        DevBuf<QsaSegSlot> d_sl(rows);
        d_iq.upload(iq);
        d_sl.upload(sl);

        for (int all_empty : {0, 1}) {
            std::vector<long long> at = {-1, 0, all_empty ? -1LL : (10LL * idx_block - 1), 0};
            d_at.upload(at);
            d_got.upload(canary);
            d_ref.upload(canary);
            q4_qsa_score_seg(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                             top_blocks, idx_heads, idx_dim, idx_block, rows, st);
            check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                              top_blocks, idx_heads, idx_dim, idx_block, rows, st),
                  "top_blocks=-1 nv=0 launch failed");
            ck(cudaStreamSynchronize(st), "sync top_blocks=-1 nv=0");
            verify_bit_exact(all_empty ? "top_m1_all_empty" : "top_m1_mixed_empty",
                             d_got.download(), d_ref.download(), at, rows, score_stride, max_blocks, top_blocks, idx_block);
        }
    }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // 6e) CUDA Graph capture/replay with pool_f16 == true and swapped d_row_map / d_at.
    {
        constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 8;
        constexpr int n_slots = 3, pfx_blocks = 24, max_blocks = 40, score_stride = 48, rows = 4, row_off = 3;
        auto pfx16 = to_f16_vec(rand_uniform((size_t) pfx_blocks * idx_dim, rng));
        auto sfx016 = to_f16_vec(rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng));
        auto sfx116 = to_f16_vec(rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng));
        auto sfx216 = to_f16_vec(rand_uniform((size_t) max_blocks * idx_dim, rng));
        DevBuf<uint16_t> d_pfx16(pfx16.size()), d_sfx016(sfx016.size()), d_sfx116(sfx116.size()), d_sfx216(sfx216.size());
        d_pfx16.upload(pfx16);
        d_sfx016.upload(sfx016);
        d_sfx116.upload(sfx116);
        d_sfx216.upload(sfx216);

        std::vector<QsaSegSlot> sl16(n_slots);
        sl16[0].pfx_idx_pool = slot_const_ptr(d_pfx16.ptr);
        sl16[0].idx_pool = slot_mut_ptr(d_sfx016.ptr);
        sl16[0].pfx_blocks = pfx_blocks;
        sl16[1].pfx_idx_pool = slot_const_ptr(d_pfx16.ptr);
        sl16[1].idx_pool = slot_mut_ptr(d_sfx116.ptr);
        sl16[1].pfx_blocks = pfx_blocks;
        sl16[2].idx_pool = slot_mut_ptr(d_sfx216.ptr);

        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(rows * 2);
        DevBuf<QsaSegSlot> d_sl16(n_slots);
        DevBuf<QsaSegRowMap> d_rm(1);
        d_iq.upload(iq);
        d_sl16.upload(sl16);

        QsaSegRowMap rm_a{}, rm_b{}, empty_rm{};
        const uint8_t map_a[rows] = {0, 1, 2, 0};
        const uint8_t map_b[rows] = {2, 0, 1, 2};
        for (int r = 0; r < rows; ++r) {
            rm_a.slot[row_off + r] = map_a[r];
            rm_b.slot[row_off + r] = map_b[r];
        }
        std::vector<long long> at_a = {30 * 4 - 1, 0, 36 * 4 - 1, 0, 8 * 4 - 1, 0, 28 * 4 - 1, 0};
        std::vector<long long> at_b = {32 * 4 - 1, 0, 20 * 4 - 1, 0, 38 * 4 - 1, 0, 34 * 4 - 1, 0};

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "f16 graph begin");
        check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, d_sl16.ptr, empty_rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                                          top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off, true),
              "f16 graph capture launch failed");
        ck(cudaStreamEndCapture(st, &graph), "f16 graph end");
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "f16 graph inst");

        for (int pass = 0; pass < 2; ++pass) {
            const auto& rm_cur = pass == 0 ? rm_a : rm_b;
            const auto& at_cur = pass == 0 ? at_a : at_b;
            d_rm.upload(std::vector<QsaSegRowMap>{rm_cur});
            d_at.upload(at_cur);
            d_got.upload(canary);
            d_ref.upload(canary);
            ck(cudaGraphLaunch(exec, st), "f16 graph launch");
            launch_ref_f16(d_iq.ptr, d_sl16.ptr, empty_rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                           top_blocks, idx_heads, idx_dim, idx_block, rows, st, d_rm.ptr, row_off);
            ck(cudaStreamSynchronize(st), "sync f16 graph");
            verify_bit_exact(pass == 0 ? "cuda_graph_f16_A" : "cuda_graph_f16_B",
                             d_got.download(), d_ref.download(), at_cur, rows, score_stride, max_blocks, top_blocks, idx_block);
        }
        ck(cudaGraphExecDestroy(exec), "f16 graphExecDestroy");
        ck(cudaGraphDestroy(graph), "f16 graphDestroy");
    }
#endif

    // 6f) Fallback dispatch parity for pool_f16 == true: when q4_qsa_score_seg_shared_pfx declines
    //     (e.g. rows == 1), forwarding pool_f16=true to q4_qsa_score_seg matches FP16 2-segment CoW reference 0-ULP.
    {
        constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 8;
        constexpr int pfx_blocks = 16, max_blocks = 28, score_stride = 32, rows = 1;
        auto pfx16 = to_f16_vec(rand_uniform((size_t) pfx_blocks * idx_dim, rng));
        auto sfx16 = to_f16_vec(rand_uniform((size_t) (max_blocks - pfx_blocks) * idx_dim, rng));
        DevBuf<uint16_t> d_pfx16(pfx16.size()), d_sfx16(sfx16.size());
        d_pfx16.upload(pfx16);
        d_sfx16.upload(sfx16);

        std::vector<QsaSegSlot> sl16(1);
        sl16[0].pfx_idx_pool = slot_const_ptr(d_pfx16.ptr);
        sl16[0].idx_pool = slot_mut_ptr(d_sfx16.ptr);
        sl16[0].pfx_blocks = pfx_blocks;
        QsaSegRowMap rm{};
        rm.slot[0] = 0;
        std::vector<long long> at = {24LL * idx_block - 1, 0};
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng);
        const std::vector<float> canary((size_t) rows * score_stride, kCanary);
        DevBuf<float> d_iq(iq.size()), d_got(canary.size()), d_ref(canary.size());
        DevBuf<long long> d_at(at.size());
        DevBuf<QsaSegSlot> d_sl16(1);
        d_iq.upload(iq);
        d_at.upload(at);
        d_sl16.upload(sl16);
        d_got.upload(canary);
        d_ref.upload(canary);

        const bool used_shared = q4_qsa_score_seg_shared_pfx(
            d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
            top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, /*pool_f16=*/true);
        check(!used_shared, "rows=1 with pool_f16=true must decline shared-prefix path");
        q4_qsa_score_seg(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_got.ptr, score_stride, max_blocks,
                         top_blocks, idx_heads, idx_dim, idx_block, rows, st, nullptr, 0, /*pool_f16=*/true);
        launch_ref_f16(d_iq.ptr, d_sl16.ptr, rm, d_at.ptr, d_ref.ptr, score_stride, max_blocks,
                       top_blocks, idx_heads, idx_dim, idx_block, rows, st);
        ck(cudaStreamSynchronize(st), "sync fallback pool_f16=true");
        verify_bit_exact("fallback_rows1_cow_pool_f16", d_got.download(), d_ref.download(),
                         at, rows, score_stride, max_blocks, top_blocks, idx_block);
    }

    std::printf("[6] R=64 bit63, d=256, n_act=1/b_end==pb, neg pb, nv=0, f16 graph+fallback: PASS (0-ULP)\n");
}

// 6) --bench mode: 10 layers, cold-L2 (256 MiB flush) + warm-L2 across 16x32K, 8x64K, and 4x128K shapes.
void run_bench(std::mt19937& rng, cudaStream_t st) {
    struct BenchShape {
        const char* name;
        int rows;
        int pfx_blocks;
        int max_blocks;
    };
    const BenchShape shapes[] = {
        {"16x32K", 32,  8192,  8256},
        {"8x64K",  16, 16384, 16448},
        {"4x128K",  8, 32768, 32832},
    };
    constexpr int kLayers = 10;
    constexpr int kIters = 20;
    constexpr int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;
    constexpr size_t kFlushBytes = 256ull * 1024ull * 1024ull;

    DevBuf<uint32_t> d_flush(kFlushBytes / sizeof(uint32_t));
    d_flush.fill_bytes(0x5A);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "eventCreate0");
    ck(cudaEventCreate(&ev1), "eventCreate1");

    std::printf("shape   cache  base_f32_us  pfx_f32_us  pfx_f16_us  spd_f32  spd_f16\n");
    for (const BenchShape& s : shapes) {
        const int sfx_cap = s.max_blocks - s.pfx_blocks;
        auto iq = rand_rms_norm_rows(s.rows * idx_heads, idx_dim, rng);
        std::vector<long long> at((size_t) s.rows * 2);
        QsaSegRowMap rm{};
        for (int r = 0; r < s.rows; ++r) {
            at[2 * r] = (long long) (s.pfx_blocks + (r % sfx_cap) + 1) * idx_block - 1;
            at[2 * r + 1] = at[2 * r];
            rm.slot[r] = static_cast<uint8_t>(r);
        }

        DevBuf<float> d_iq(iq.size()), d_sc((size_t) s.rows * s.max_blocks);
        DevBuf<long long> d_at(at.size());
        d_iq.upload(iq);
        d_at.upload(at);

        // Allocate 10 distinct layer prefix + suffix pools to match real 10-layer QSA sweep footprint.
        std::vector<DevBuf<float>> l_pfx32(kLayers), l_sfx32(kLayers);
        std::vector<DevBuf<uint16_t>> l_pfx16(kLayers), l_sfx16(kLayers);
        std::vector<DevBuf<QsaSegSlot>> l_sl32(kLayers), l_sl16(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto p32 = rand_rms_norm_rows(s.pfx_blocks, idx_dim, rng);
            auto sf32 = rand_rms_norm_rows(sfx_cap, idx_dim, rng);
            auto p16 = to_f16_vec(p32);
            auto sf16 = to_f16_vec(sf32);
            l_pfx32[l].alloc(p32.size());
            l_sfx32[l].alloc(sf32.size());
            l_pfx16[l].alloc(p16.size());
            l_sfx16[l].alloc(sf16.size());
            l_pfx32[l].upload(p32);
            l_sfx32[l].upload(sf32);
            l_pfx16[l].upload(p16);
            l_sfx16[l].upload(sf16);
            std::vector<QsaSegSlot> sl32(s.rows), sl16(s.rows);
            for (int r = 0; r < s.rows; ++r) {
                sl32[r].pfx_idx_pool = slot_const_ptr(l_pfx32[l].ptr);
                sl32[r].idx_pool = slot_mut_ptr(l_sfx32[l].ptr);
                sl32[r].pfx_blocks = s.pfx_blocks;
                sl16[r].pfx_idx_pool = slot_const_ptr(l_pfx16[l].ptr);
                sl16[r].idx_pool = slot_mut_ptr(l_sfx16[l].ptr);
                sl16[r].pfx_blocks = s.pfx_blocks;
            }
            l_sl32[l].alloc(s.rows);
            l_sl16[l].alloc(s.rows);
            l_sl32[l].upload(sl32);
            l_sl16[l].upload(sl16);
        }

        auto measure = [&](int mode, bool cold_l2) -> float {
            auto launch_one = [&](int l) {
                if (mode == 0) {
                    q4_qsa_score_seg(d_iq.ptr, l_sl32[l].ptr, rm, d_at.ptr, d_sc.ptr, s.max_blocks, s.max_blocks,
                                     top_blocks, idx_heads, idx_dim, idx_block, s.rows, st);
                } else if (mode == 1) {
                    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, l_sl32[l].ptr, rm, d_at.ptr, d_sc.ptr, s.max_blocks,
                                                      s.max_blocks, top_blocks, idx_heads, idx_dim, idx_block, s.rows,
                                                      st, nullptr, 0, false),
                          "bench shared_pfx fp32 failed");
                } else {
                    check(q4_qsa_score_seg_shared_pfx(d_iq.ptr, l_sl16[l].ptr, rm, d_at.ptr, d_sc.ptr, s.max_blocks,
                                                      s.max_blocks, top_blocks, idx_heads, idx_dim, idx_block, s.rows,
                                                      st, nullptr, 0, true),
                          "bench shared_pfx fp16 failed");
                }
            };
            // Warmup
            for (int l = 0; l < kLayers; ++l) launch_one(l);
            ck(cudaStreamSynchronize(st), "bench warmup");

            float sum_ms = 0.0f;
            for (int it = 0; it < kIters; ++it) {
                if (cold_l2) ck(cudaMemsetAsync(d_flush.ptr, it & 0xFF, kFlushBytes, st), "L2 flush");
                ck(cudaEventRecord(ev0, st), "ev0");
                for (int l = 0; l < kLayers; ++l) launch_one(l);
                ck(cudaEventRecord(ev1, st), "ev1");
                ck(cudaEventSynchronize(ev1), "ev1 sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                sum_ms += ms;
            }
            return (sum_ms * 1000.0f) / (float) (kIters * kLayers);  // us / layer launch
        };

        for (bool cold : {true, false}) {
            const float b32 = measure(0, cold);
            const float p32 = measure(1, cold);
            const float p16 = measure(2, cold);
            std::printf("%-7s %-6s %11.2f %11.2f %11.2f %7.2fx %7.2fx\n",
                        s.name, cold ? "cold" : "warm", b32, p32, p16,
                        b32 / std::max(p32, 1e-6f), b32 / std::max(p16, 1e-6f));
        }
    }

    ck(cudaEventDestroy(ev0), "destroy0");
    ck(cudaEventDestroy(ev1), "destroy1");
}

}  // namespace

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("poly_qsa_shared_pfx_test: no GPU available, skipping\n");
        return 77;
    }
    ck(cudaSetDevice(0), "setDevice");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "streamCreate");

    std::mt19937 rng(0x5A12B1E2u);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        run_bench(rng, st);
        ck(cudaStreamDestroy(st), "streamDestroy");
        return 0;
    }

    test_env_toggle();
    test_uniform_groups(rng, st);
    test_mixed_multi_room(rng, st);
    test_boundary_cta_straddle(rng, st);
    test_indirect_row_map_and_graph(rng, st);
    test_dims_misaligned_and_guards(rng, st);
    test_extra_edge_cases(rng, st);

    ck(cudaStreamDestroy(st), "streamDestroy");
    std::printf("ALL poly_qsa_shared_pfx_test checks PASSED\n");
    return 0;
}
