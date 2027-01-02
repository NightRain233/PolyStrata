// tools/vision/own/test_metal_kernels.mm - Metal 3.1 compile gate, numerical parity tests,
// synthetic E2E VitGpu vs VitRef check, and synthetic Qwen-ViT timing benchmark (--bench).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf_lite.h"
#include "image_prep.h"
#include "vit_geometry.h"
#include "vit_gpu.h"
#include "vit_metal_compat.h"
#include "vit_metal_src.h"
#include "vit_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

using namespace strata_vit;

namespace {

struct GemmArgs { uint32_t rows, in, out, ldx, ldw, ldy; uint64_t sx, sw, sy; };
struct ViTFlashArgs { int32_t N, D, H, HD; };
struct DequantQ8Args { uint64_t n_blocks; };

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

uint16_t f32_to_f16(float f) {
    const __fp16 h = (__fp16) f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float f16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}

struct Rng {
    uint32_t s = 12345u;
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float) ((s >> 8) & 0xffffu) / 32768.0f - 1.0f;
    }
};

id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    if (!lib) return nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!f) return nil;
    NSError* err = nil;
    return [dev newComputePipelineStateWithFunction:f error:&err];
}

void test_gemm_case(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe,
                    const char* label, bool wn, bool out_half,
                    int M, int K, int N, int LDX, int LDW, int LDY, int B, uint32_t seed, int tn = 64) {
    CHECK(pipe != nil);
    if (!pipe) return;
    const size_t sx = (size_t) M * LDX;
    const size_t sw = (size_t) (wn ? K : N) * LDW;
    const size_t sy = (size_t) M * LDY;
    const size_t out_elems = sy * B + (size_t) LDY;  // extra sentinel row to catch OOB writes
    id<MTLBuffer> bx = [dev newBufferWithLength:std::max<size_t>(sx * B * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:std::max<size_t>(sw * B * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:std::max<size_t>(out_elems * (out_half ? 2 : 4), 16) options:MTLResourceStorageModeShared];
    Rng rng{seed};
    uint16_t* px = (uint16_t*) [bx contents];
    uint16_t* pw = (uint16_t*) [bw contents];
    for (size_t i = 0; i < sx * B; ++i) px[i] = f32_to_f16(rng.next() * 0.5f);
    for (size_t i = 0; i < sw * B; ++i) pw[i] = f32_to_f16(rng.next() * 0.5f);
    constexpr uint16_t kSentH = 0x5678u;
    constexpr uint32_t kSentF = 0x12345678u;
    if (out_half) {
        uint16_t* py = (uint16_t*) [by contents];
        for (size_t i = 0; i < out_elems; ++i) py[i] = kSentH;
    } else {
        uint32_t* py = (uint32_t*) [by contents];
        for (size_t i = 0; i < out_elems; ++i) py[i] = kSentF;
    }

    const GemmArgs a{(uint32_t) M, (uint32_t) K, (uint32_t) N, (uint32_t) LDX, (uint32_t) LDW, (uint32_t) LDY, sx, sw, sy};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:by offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof a atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((N + tn - 1) / tn, (M + 63) / 64, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    double worst = 0.0;
    int bad = 0;
    int oob = 0;
    for (int z = 0; z < B; ++z) {
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xv = f16_to_f32(px[(size_t) z * sx + (size_t) r * LDX + k]);
                    const double wv = wn ? f16_to_f32(pw[(size_t) z * sw + (size_t) k * LDW + c])
                                         : f16_to_f32(pw[(size_t) z * sw + (size_t) c * LDW + k]);
                    ref += xv * wv;
                }
                const size_t idx = (size_t) z * sy + (size_t) r * LDY + c;
                double got = 0.0;
                if (out_half) {
                    ref = f16_to_f32(f32_to_f16((float) ref));
                    got = f16_to_f32(((const uint16_t*) [by contents])[idx]);
                } else {
                    got = ((const float*) [by contents])[idx];
                }
                const double diff = std::fabs(got - ref);
                worst = std::max(worst, diff);
                const double tol = out_half ? (1e-2 + 2e-3 * std::fabs(ref)) : (1e-3 + 1e-4 * std::fabs(ref));
                if (!std::isfinite(got) || diff > tol) ++bad;
            }
            for (int c = N; c < LDY; ++c) {
                const size_t idx = (size_t) z * sy + (size_t) r * LDY + c;
                if (out_half ? (((const uint16_t*) [by contents])[idx] != kSentH)
                             : (((const uint32_t*) [by contents])[idx] != kSentF)) ++oob;
            }
        }
    }
    for (size_t idx = sy * B; idx < out_elems; ++idx) {
        if (out_half ? (((const uint16_t*) [by contents])[idx] != kSentH)
                     : (((const uint32_t*) [by contents])[idx] != kSentF)) ++oob;
    }
    std::printf("%s (M=%d K=%d N=%d B=%d ldx=%d ldw=%d ldy=%d): %d mismatches, %d oob, max err %.6g\n",
                label, M, K, N, B, LDX, LDW, LDY, bad, oob, worst);
    if (bad || oob) ++g_fail;
}

void test_flash_case(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe,
                     int N, int H, int HD, bool scaled, uint32_t seed,
                     const char* label = "vk_flash_attn_mma", int qb = 32, bool out_half = false) {
    CHECK(pipe != nil);
    if (!pipe) return;
    const int D = H * HD;
    const size_t n16 = (size_t) N * D;
    id<MTLBuffer> bq = [dev newBufferWithLength:std::max<size_t>(n16 * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:std::max<size_t>(n16 * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:std::max<size_t>(n16 * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:std::max<size_t>(n16 * (out_half ? 2 : 4), 16) options:MTLResourceStorageModeShared];
    Rng rng{seed};
    const float sc = scaled ? (1.0f / std::sqrt((float) HD)) : 0.6f;
    uint16_t* pq = (uint16_t*) [bq contents];
    uint16_t* pk = (uint16_t*) [bk contents];
    uint16_t* pv = (uint16_t*) [bv contents];
    for (size_t i = 0; i < n16; ++i) {
        pq[i] = f32_to_f16(rng.next() * sc);
        pk[i] = f32_to_f16(rng.next());
        pv[i] = f32_to_f16(rng.next());
    }
    std::memset([bo contents], 0, n16 * (out_half ? 2 : 4));

    const ViTFlashArgs fa{N, D, H, HD};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bk offset:0 atIndex:1];
    [enc setBuffer:bv offset:0 atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBytes:&fa length:sizeof fa atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((N + qb - 1) / qb, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    const float* got_f = (const float*) [bo contents];
    const uint16_t* got_h = (const uint16_t*) [bo contents];
    const double atol = out_half ? 3e-3 : 2e-3;
    const double rtol = out_half ? 3e-3 : 2e-3;
    double worst = 0.0, dot_rg = 0.0, norm_r = 0.0, norm_g = 0.0;
    int bad = 0;
    // Check all rows for N <= 257; for N = 1024 sample 64 spread rows (including boundaries 0, 31, 32, N-1) so CPU ref stays fast.
    std::vector<int> check_rows;
    if (N <= 260) {
        check_rows.resize(N);
        for (int i = 0; i < N; ++i) check_rows[i] = i;
    } else {
        for (int i = 0; i < 36; ++i) check_rows.push_back(i);
        for (int i = N - 20; i < N; ++i) check_rows.push_back(i);
        for (int i = 64; i < N - 20; i += 63) check_rows.push_back(i);
    }
    std::vector<double> scores(N);
    for (int h = 0; h < H; ++h) {
        for (int i : check_rows) {
            double mx = -1e30;
            for (int j = 0; j < N; ++j) {
                double s = 0.0;
                for (int d = 0; d < HD; ++d) {
                    s += (double) f16_to_f32(pq[(size_t) i * D + h * HD + d]) *
                         (double) f16_to_f32(pk[(size_t) j * D + h * HD + d]);
                }
                scores[j] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int j = 0; j < N; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int j = 0; j < N; ++j) acc += scores[j] * (double) f16_to_f32(pv[(size_t) j * D + h * HD + d]);
                const double ref = acc / sum;
                const size_t idx = (size_t) i * D + h * HD + d;
                const double got = out_half ? (double) f16_to_f32(got_h[idx]) : (double) got_f[idx];
                const double diff = std::fabs(got - ref);
                worst = std::max(worst, diff);
                dot_rg += ref * got;
                norm_r += ref * ref;
                norm_g += got * got;
                if (!std::isfinite(got) || diff > atol + rtol * std::fabs(ref)) ++bad;
            }
        }
    }
    const double cos = (norm_r > 0.0 && norm_g > 0.0) ? dot_rg / std::sqrt(norm_r * norm_g) : 0.0;
    std::printf("%s (N=%d H=%d HD=%d%s): %d mismatches, cos=%.8f, max err %.6g\n",
                label, N, H, HD, scaled ? "" : " unscaled", bad, cos, worst);
    if (bad) ++g_fail;
}

void test_flash_v2_vs_q64(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          id<MTLComputePipelineState> p_ref,
                          id<MTLComputePipelineState> p_v2,
                          const char* label, bool out_half, int N, int H, uint32_t seed) {
    CHECK(p_ref != nil && p_v2 != nil);
    if (!p_ref || !p_v2) return;
    const int HD = 72, D = H * HD;
    const size_t n = (size_t) N * D;
    id<MTLBuffer> bq = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_ref = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_v2 = [dev newBufferWithLength:n * (out_half ? 2 : 4) options:MTLResourceStorageModeShared];
    Rng rng{seed};
    const float sc = 1.0f / std::sqrt((float) HD);
    uint16_t* pq = (uint16_t*) [bq contents];
    uint16_t* pk = (uint16_t*) [bk contents];
    uint16_t* pv = (uint16_t*) [bv contents];
    for (size_t i = 0; i < n; ++i) {
        pq[i] = f32_to_f16(rng.next() * sc);
        pk[i] = f32_to_f16(rng.next());
        pv[i] = f32_to_f16(rng.next());
    }
    const ViTFlashArgs fa{N, D, H, HD};
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo_ref offset:0 atIndex:3];
        [enc setBytes:&fa length:sizeof fa atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK([cb status] == MTLCommandBufferStatusCompleted);
    }
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_v2];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo_v2 offset:0 atIndex:3];
        [enc setBytes:&fa length:sizeof fa atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK([cb status] == MTLCommandBufferStatusCompleted);
    }
    const float* ref = (const float*) [bo_ref contents];
    const float* gf = (const float*) [bo_v2 contents];
    const uint16_t* gh = (const uint16_t*) [bo_v2 contents];
    double dot = 0.0, nr = 0.0, ng = 0.0, worst = 0.0;
    bool all_finite = true;
    for (size_t i = 0; i < n; ++i) {
        const double r = (double) ref[i];
        const double g = out_half ? (double) f16_to_f32(gh[i]) : (double) gf[i];
        if (!std::isfinite(g)) all_finite = false;
        dot += r * g;
        nr += r * r;
        ng += g * g;
        worst = std::max(worst, std::fabs(g - r));
    }
    const double cos = (nr > 0.0 && ng > 0.0) ? dot / std::sqrt(nr * ng) : 0.0;
    const double max_tol = out_half ? 2e-3 : 1e-3;
    std::printf("%s vs q64 (N=%d H=%d HD=72): cos=%.8f max_abs=%.6g finite=%d\n",
                label, N, H, cos, worst, all_finite ? 1 : 0);
    if (!all_finite || cos < 0.999999 || worst > max_tol) ++g_fail;
}

void test_flash_v2_extreme_v(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p_v2h) {
    CHECK(p_v2h != nil);
    if (!p_v2h) return;
    const int N = 100, H = 2, HD = 72, D = H * HD;
    const size_t n = (size_t) N * D;
    id<MTLBuffer> bq = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    Rng rng{1234u};
    const float sc = 1.0f / std::sqrt((float) HD);
    uint16_t* pq = (uint16_t*) [bq contents];
    uint16_t* pk = (uint16_t*) [bk contents];
    uint16_t* pv = (uint16_t*) [bv contents];
    for (size_t i = 0; i < n; ++i) {
        pq[i] = f32_to_f16(rng.next() * sc);
        pk[i] = f32_to_f16(rng.next());
        const int h = (int) (i % (size_t) D) / HD;
        pv[i] = f32_to_f16(h == 0 ? 65504.0f : -65504.0f);
    }
    const ViTFlashArgs fa{N, D, H, HD};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_v2h];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bk offset:0 atIndex:1];
    [enc setBuffer:bv offset:0 atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBytes:&fa length:sizeof fa atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    const uint16_t* out_h = (const uint16_t*) [bo contents];
    int bad = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = f16_to_f32(out_h[i]);
        if (!std::isfinite(v) || std::fabs(v) > 65504.0f) ++bad;
        max_abs = std::max(max_abs, (double) std::fabs(v));
    }
    std::printf("vm_flash_attn_72_v2_f16out extreme V=±65504 (N=%d H=%d HD=72): %d bad, max_abs=%.1f\n",
                N, H, bad, max_abs);
    if (bad) ++g_fail;
}

void test_gemm_64x128_overflow(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p_g64) {
    CHECK(p_g64 != nil);
    if (!p_g64) return;
    const int M = 64, K = 128, N = 128;
    id<MTLBuffer> bx = [dev newBufferWithLength:(size_t) M * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:(size_t) N * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:(size_t) M * N * 4 options:MTLResourceStorageModeShared];
    const uint16_t h32 = f32_to_f16(32.0f);
    uint16_t* px = (uint16_t*) [bx contents];
    uint16_t* pw = (uint16_t*) [bw contents];
    for (int i = 0; i < M * K; ++i) px[i] = h32;
    for (int i = 0; i < N * K; ++i) pw[i] = h32;
    std::memset([by contents], 0, (size_t) M * N * 4);

    const GemmArgs a{(uint32_t) M, (uint32_t) K, (uint32_t) N, (uint32_t) K, (uint32_t) K, (uint32_t) N, 0, 0, 0};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_g64];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:by offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof a atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((N + 127) / 128, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    const float* py = (const float*) [by contents];
    int bad = 0;
    double worst = 0.0;
    for (int i = 0; i < M * N; ++i) {
        const double diff = std::fabs((double) py[i] - 131072.0);
        worst = std::max(worst, diff);
        if (!std::isfinite(py[i]) || diff > 1e-3) ++bad;
    }
    std::printf("vm_gemm_f16_64x128 overflow check (expect 131072.0 > 65520): %d bad, max err %.6g\n", bad, worst);
    if (bad) ++g_fail;
}

void test_dequant_q8_t4_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLComputePipelineState> p_ref,
                             id<MTLComputePipelineState> p_t4,
                             const char* label, uint64_t n_blocks, size_t src_off) {
    CHECK(p_ref != nil && p_t4 != nil);
    if (!p_ref || !p_t4) return;
    const size_t src_bytes = src_off + (size_t) n_blocks * 34u;
    const size_t dst_elems = (size_t) n_blocks * 32u;
    const size_t sent_elems = 32u;
    id<MTLBuffer> bsrc = [dev newBufferWithLength:std::max<size_t>(src_bytes, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bref = [dev newBufferWithLength:(dst_elems + sent_elems) * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt4  = [dev newBufferWithLength:(dst_elems + sent_elems) * 2 options:MTLResourceStorageModeShared];

    uint8_t* ps = (uint8_t*) [bsrc contents];
    std::memset(ps, 0xA5, src_bytes);
    uint8_t* pb = ps + src_off;
    Rng rng{80808u + (uint32_t) n_blocks + (uint32_t) src_off};
    const uint16_t special_d[6] = {
        0x0001u,             // smallest positive FP16 subnormal
        0x0000u,             // +0.0h
        0x8000u,             // -0.0h
        f32_to_f16(-1.5f),   // negative scale
        f32_to_f16(1024.0f), // overflows to +-Inf for |q| >= 64
        f32_to_f16(65504.0f) // max finite FP16 scale
    };
    const int8_t special_q[8] = {-128, -64, -1, 0, 1, 64, 126, 127};
    for (uint64_t b = 0; b < n_blocks; ++b) {
        uint8_t* blk = pb + (size_t) b * 34u;
        const uint16_t dbits = (b < 6u) ? special_d[b] : f32_to_f16(rng.next() * 2.0f);
        blk[0] = (uint8_t) (dbits & 0xffu);
        blk[1] = (uint8_t) ((dbits >> 8) & 0xffu);
        for (int j = 0; j < 32; ++j) {
            const int8_t qv = (b < 6u) ? special_q[j & 7]
                                       : (int8_t) std::max(-128, std::min(127, (int) std::lround(rng.next() * 128.0f)));
            blk[2 + j] = (uint8_t) qv;
        }
    }
    constexpr uint16_t kSent = 0x5A5Au;
    uint16_t* pref = (uint16_t*) [bref contents];
    uint16_t* pt4 = (uint16_t*) [bt4 contents];
    for (size_t i = 0; i < dst_elems + sent_elems; ++i) {
        pref[i] = kSent;
        pt4[i] = kSent;
    }

    const DequantQ8Args da{n_blocks};
    {
        const NSUInteger groups = (NSUInteger) std::min<uint64_t>((n_blocks + 7ULL) / 8ULL, 65535ULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:bsrc offset:src_off atIndex:0];
        [enc setBuffer:bref offset:0 atIndex:1];
        [enc setBytes:&da length:sizeof da atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK([cb status] == MTLCommandBufferStatusCompleted);
    }
    {
        const NSUInteger groups = (NSUInteger) ((n_blocks * 4ULL + 255ULL) / 256ULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_t4];
        [enc setBuffer:bsrc offset:src_off atIndex:0];
        [enc setBuffer:bt4 offset:0 atIndex:1];
        [enc setBytes:&da length:sizeof da atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK([cb status] == MTLCommandBufferStatusCompleted);
    }

    int bad = 0, oob = 0;
    for (size_t i = 0; i < dst_elems; ++i) if (pref[i] != pt4[i]) ++bad;
    for (size_t i = dst_elems; i < dst_elems + sent_elems; ++i) if (pt4[i] != kSent) ++oob;
    std::printf("%s (n_blocks=%llu src_off=%zu): %d bit mismatches, %d oob\n",
                label, (unsigned long long) n_blocks, src_off, bad, oob);
    if (bad || oob) ++g_fail;
}

// Tiny GGUF writer to exercise VitGpu::load + VitGpu::encode end-to-end against VitRef.
struct GgufWriter {
    std::vector<unsigned char> b;
    template <class T> void put(T v) { const unsigned char* p = (const unsigned char*) &v; b.insert(b.end(), p, p + sizeof v); }
    void str(const std::string& s) { put<uint64_t>(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void raw(const void* p, size_t n) { b.insert(b.end(), (const unsigned char*) p, (const unsigned char*) p + n); }
    void pad32() { while (b.size() % 32) b.push_back(0); }
};

void test_vit_gpu_q8_expand_parity() {
    // Compare default Q8_0 (compact zero-copy on Apple10) vs STRATA_VIT_Q8_EXPAND=1 on identical synthetic Q8_0 GGUF.
    const int L = 2, D = 288, H = 4, HD = 72, F = 256, P = 16, G = 4, OUT = 128, M_IN = 4 * D, M_HID = 256;
    const int K0 = 3 * P * P;
    struct TSpec { std::string name; std::vector<int64_t> ne; uint32_t type; std::vector<float> vals; };
    Rng rng{77777u};
    auto vec_f = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.next() * sc;
        return v;
    };
    auto ones_f = [&](size_t n) {
        std::vector<float> v(n, 1.0f);
        for (size_t i = 0; i < n; ++i) v[i] += rng.next() * 0.05f;
        return v;
    };
    std::vector<TSpec> ts;
    auto add_f32 = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, GT_F32, std::move(v)}); };
    auto add_q8  = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, GT_Q8_0, std::move(v)}); };
    add_f32("v.patch_embd.weight", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.05f));
    add_f32("v.patch_embd.weight.1", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.05f));
    add_f32("v.patch_embd.bias", {D}, vec_f(D, 0.05f));
    add_f32("v.position_embd.weight", {D, G * G}, vec_f((size_t) G * G * D, 0.05f));
    add_f32("v.post_ln.weight", {D}, ones_f(D));
    add_f32("v.post_ln.bias", {D}, vec_f(D, 0.02f));
    add_q8("mm.0.weight", {M_IN, M_HID}, vec_f((size_t) M_IN * M_HID, 0.04f));
    add_f32("mm.0.bias", {M_HID}, vec_f(M_HID, 0.02f));
    add_q8("mm.2.weight", {M_HID, OUT}, vec_f((size_t) M_HID * OUT, 0.04f));
    add_f32("mm.2.bias", {OUT}, vec_f(OUT, 0.02f));
    for (int il = 0; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add_f32(p + "ln1.weight", {D}, ones_f(D));
        add_f32(p + "ln1.bias", {D}, vec_f(D, 0.02f));
        add_f32(p + "ln2.weight", {D}, ones_f(D));
        add_f32(p + "ln2.bias", {D}, vec_f(D, 0.02f));
        add_q8(p + "attn_qkv.weight", {D, 3 * D}, vec_f((size_t) 3 * D * D, 0.05f));
        add_f32(p + "attn_qkv.bias", {3 * D}, vec_f(3 * D, 0.02f));
        add_q8(p + "attn_out.weight", {D, D}, vec_f((size_t) D * D, 0.05f));
        add_f32(p + "attn_out.bias", {D}, vec_f(D, 0.02f));
        add_q8(p + "ffn_up.weight", {D, F}, vec_f((size_t) F * D, 0.05f));
        add_f32(p + "ffn_up.bias", {F}, vec_f(F, 0.02f));
        add_q8(p + "ffn_down.weight", {F, D}, vec_f((size_t) D * F, 0.05f));
        add_f32(p + "ffn_down.bias", {D}, vec_f(D, 0.02f));
    }
    GgufWriter w;
    w.raw("GGUF", 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(14);
    auto kv_str = [&](const char* k, const char* v) { w.str(k); w.put<uint32_t>(8); w.str(v); };
    auto kv_u32 = [&](const char* k, uint32_t v) { w.str(k); w.put<uint32_t>(4); w.put<uint32_t>(v); };
    auto kv_f32 = [&](const char* k, float v) { w.str(k); w.put<uint32_t>(6); w.put<float>(v); };
    auto kv_bool = [&](const char* k, bool v) { w.str(k); w.put<uint32_t>(7); w.put<uint8_t>(v ? 1 : 0); };
    kv_str("general.architecture", "clip");
    kv_bool("clip.has_vision_encoder", true);
    kv_bool("clip.use_gelu", true);
    kv_str("clip.projector_type", "qwen3vl_merger");
    kv_u32("clip.vision.block_count", L);
    kv_u32("clip.vision.embedding_length", D);
    kv_u32("clip.vision.attention.head_count", H);
    kv_u32("clip.vision.feed_forward_length", F);
    kv_u32("clip.vision.patch_size", P);
    kv_u32("clip.vision.spatial_merge_size", 2);
    kv_u32("clip.vision.image_size", P * G);
    kv_u32("clip.vision.projection_dim", OUT);
    kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_f32("clip.vision.rope_freq_base", 10000.0f);
    uint64_t off = 0;
    for (const auto& t : ts) {
        w.str(t.name);
        w.put<uint32_t>((uint32_t) t.ne.size());
        for (int64_t d : t.ne) w.put<uint64_t>((uint64_t) d);
        w.put<uint32_t>(t.type);
        w.put<uint64_t>(off);
        const uint64_t nb = (t.type == GT_F32) ? (t.vals.size() * 4ULL) : ((t.vals.size() / 32ULL) * 34ULL);
        off += (nb + 31ULL) / 32ULL * 32ULL;
    }
    w.pad32();
    for (const auto& t : ts) {
        if (t.type == GT_F32) w.raw(t.vals.data(), t.vals.size() * 4);
        else {
            for (size_t i = 0; i < t.vals.size(); i += 32) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(t.vals[i + j]));
                const uint16_t d16 = f32_to_f16(amax / 127.0f);
                const float d = f16_to_f32(d16);
                w.put<uint16_t>(d16);
                for (int j = 0; j < 32; ++j) {
                    const int q = d > 0.0f ? std::max(-127, std::min(127, (int) std::lround(t.vals[i + j] / d))) : 0;
                    w.put<int8_t>((int8_t) q);
                }
            }
        }
        w.pad32();
    }
    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                             "/strata_vit_q8_cmp_" + std::to_string((long) getpid()) + ".gguf";
    FILE* fp = std::fopen(path.c_str(), "wb");
    CHECK(fp != nullptr);
    if (fp) { std::fwrite(w.b.data(), 1, w.b.size(), fp); std::fclose(fp); }
    Gguf gg;
    VitGeometry geo;
    std::string err;
    CHECK(gg.open(path, err) && vit_geometry_from_gguf(gg, geo, err));
    PreparedImage img;
    img.w = 128; img.h = 128;
    img.chw.resize((size_t) 3 * img.w * img.h);
    for (size_t i = 0; i < img.chw.size(); ++i) img.chw[i] = rng.next() * 0.5f;

    const char* prev_env = std::getenv("STRATA_VIT_Q8_EXPAND");
    const std::string saved_env = prev_env ? prev_env : "";
    auto restore_env = [&]() {
        if (prev_env) ::setenv("STRATA_VIT_Q8_EXPAND", saved_env.c_str(), 1);
        else ::unsetenv("STRATA_VIT_Q8_EXPAND");
    };
    std::vector<float> rows_compact, rows_expand;
    int nx0 = 0, ny0 = 0, nx1 = 0, ny1 = 0;
    {
        ::unsetenv("STRATA_VIT_Q8_EXPAND");
        VitGpu g0;
        CHECK(g0.load(gg, geo, 0, 64, err));
        if (!vit_env_falsy("STRATA_METAL_AUTOTUNE")) CHECK(g0.fast_warmup_psos(geo, err));
        CHECK(g0.encode(img, rows_compact, nx0, ny0, err));
    }
    {
        ::setenv("STRATA_VIT_Q8_EXPAND", "1", 1);
        VitGpu g1;
        CHECK(g1.load(gg, geo, 0, 64, err));
        if (!vit_env_falsy("STRATA_METAL_AUTOTUNE")) CHECK(g1.fast_warmup_psos(geo, err));
        CHECK(g1.encode(img, rows_expand, nx1, ny1, err));
    }
    restore_env();
    std::remove(path.c_str());

    CHECK(nx0 == nx1 && ny0 == ny1 && rows_compact.size() == rows_expand.size() && !rows_compact.empty());
    if (rows_compact.size() == rows_expand.size() && !rows_compact.empty()) {
        const double cos = cosine(rows_compact.data(), rows_expand.data(), rows_compact.size());
        double max_d = 0.0;
        bool finite = true;
        for (size_t i = 0; i < rows_compact.size(); ++i) {
            if (!std::isfinite(rows_compact[i]) || !std::isfinite(rows_expand[i])) finite = false;
            max_d = std::max(max_d, (double) std::fabs(rows_compact[i] - rows_expand[i]));
        }
        std::printf("VitGpu q8_0 compact vs Q8_EXPAND=1: cosine=%.8f max_diff=%.6g finite=%d\n",
                    cos, max_d, finite ? 1 : 0);
        if (!finite || cos < 0.999999 || max_d > 1e-4) ++g_fail;
    }
}

void test_vit_gpu_e2e_dtype(uint32_t wtype, const char* wlabel, bool inject_bf16_overflow = false, int ffn_dim = 256) {
    // Tiny Qwen3VL tower: 2 layers, D=288 (H=4, HD=72; multiple of 32 for Q8_0), F=ffn_dim, patch=16, merge=2, pos_grid=4, out=128
    const int L = 2, D = 288, H = 4, HD = 72, F = ffn_dim, P = 16, G = 4, OUT = 128, M_IN = 4 * D, M_HID = 256;
    const int K0 = 3 * P * P;
    struct TSpec { std::string name; std::vector<int64_t> ne; uint32_t type; std::vector<float> vals; };
    Rng rng{77777u};
    auto vec_f = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.next() * sc;
        return v;
    };
    auto ones_f = [&](size_t n) {
        std::vector<float> v(n, 1.0f);
        for (size_t i = 0; i < n; ++i) v[i] += rng.next() * 0.05f;
        return v;
    };
    std::vector<TSpec> ts;
    auto add_f32 = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, GT_F32, std::move(v)}); };
    auto add_mat = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, wtype, std::move(v)}); };
    add_f32("v.patch_embd.weight", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.05f));
    add_f32("v.patch_embd.weight.1", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.05f));
    add_f32("v.patch_embd.bias", {D}, vec_f(D, 0.05f));
    add_f32("v.position_embd.weight", {D, G * G}, vec_f((size_t) G * G * D, 0.05f));
    add_f32("v.post_ln.weight", {D}, ones_f(D));
    add_f32("v.post_ln.bias", {D}, vec_f(D, 0.02f));
    add_mat("mm.0.weight", {M_IN, M_HID}, vec_f((size_t) M_IN * M_HID, 0.04f));
    add_f32("mm.0.bias", {M_HID}, vec_f(M_HID, 0.02f));
    {
        auto mm2_w = vec_f((size_t) M_HID * OUT, 0.04f);
        if (inject_bf16_overflow && wtype == GT_BF16 && !mm2_w.empty()) mm2_w[0] = 65536.0f;
        add_mat("mm.2.weight", {M_HID, OUT}, std::move(mm2_w));
    }
    add_f32("mm.2.bias", {OUT}, vec_f(OUT, 0.02f));
    for (int il = 0; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add_f32(p + "ln1.weight", {D}, ones_f(D));
        add_f32(p + "ln1.bias", {D}, vec_f(D, 0.02f));
        add_f32(p + "ln2.weight", {D}, ones_f(D));
        add_f32(p + "ln2.bias", {D}, vec_f(D, 0.02f));
        add_mat(p + "attn_qkv.weight", {D, 3 * D}, vec_f((size_t) 3 * D * D, 0.05f));
        add_f32(p + "attn_qkv.bias", {3 * D}, vec_f(3 * D, 0.02f));
        add_mat(p + "attn_out.weight", {D, D}, vec_f((size_t) D * D, 0.05f));
        add_f32(p + "attn_out.bias", {D}, vec_f(D, 0.02f));
        add_mat(p + "ffn_up.weight", {D, F}, vec_f((size_t) F * D, 0.05f));
        add_f32(p + "ffn_up.bias", {F}, vec_f(F, 0.02f));
        add_mat(p + "ffn_down.weight", {F, D}, vec_f((size_t) D * F, 0.05f));
        add_f32(p + "ffn_down.bias", {D}, vec_f(D, 0.02f));
    }

    GgufWriter w;
    w.raw("GGUF", 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(14);
    auto kv_str = [&](const char* k, const char* v) { w.str(k); w.put<uint32_t>(8); w.str(v); };
    auto kv_u32 = [&](const char* k, uint32_t v) { w.str(k); w.put<uint32_t>(4); w.put<uint32_t>(v); };
    auto kv_f32 = [&](const char* k, float v) { w.str(k); w.put<uint32_t>(6); w.put<float>(v); };
    auto kv_bool = [&](const char* k, bool v) { w.str(k); w.put<uint32_t>(7); w.put<uint8_t>(v ? 1 : 0); };
    kv_str("general.architecture", "clip");
    kv_bool("clip.has_vision_encoder", true);
    kv_bool("clip.use_gelu", true);
    kv_str("clip.projector_type", "qwen3vl_merger");
    kv_u32("clip.vision.block_count", L);
    kv_u32("clip.vision.embedding_length", D);
    kv_u32("clip.vision.attention.head_count", H);
    kv_u32("clip.vision.feed_forward_length", F);
    kv_u32("clip.vision.patch_size", P);
    kv_u32("clip.vision.spatial_merge_size", 2);
    kv_u32("clip.vision.image_size", P * G);
    kv_u32("clip.vision.projection_dim", OUT);
    kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_f32("clip.vision.rope_freq_base", 10000.0f);

    uint64_t off = 0;
    for (const auto& t : ts) {
        w.str(t.name);
        w.put<uint32_t>((uint32_t) t.ne.size());
        for (int64_t d : t.ne) w.put<uint64_t>((uint64_t) d);
        w.put<uint32_t>(t.type);
        w.put<uint64_t>(off);
        uint64_t nb = 0;
        if (t.type == GT_F32) nb = t.vals.size() * 4ULL;
        else if (t.type == GT_Q8_0) nb = (t.vals.size() / 32ULL) * 34ULL;
        else nb = t.vals.size() * 2ULL;
        off += (nb + 31ULL) / 32ULL * 32ULL;
    }
    w.pad32();
    for (const auto& t : ts) {
        if (t.type == GT_F32) {
            w.raw(t.vals.data(), t.vals.size() * 4);
        } else if (t.type == GT_BF16) {
            for (float v : t.vals) w.put<uint16_t>(f32_to_bf16(v));
        } else if (t.type == GT_Q8_0) {
            for (size_t i = 0; i < t.vals.size(); i += 32) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(t.vals[i + j]));
                const uint16_t d16 = f32_to_f16(amax / 127.0f);
                const float d = f16_to_f32(d16);
                w.put<uint16_t>(d16);
                for (int j = 0; j < 32; ++j) {
                    const int q = d > 0.0f ? std::max(-127, std::min(127, (int) std::lround(t.vals[i + j] / d))) : 0;
                    w.put<int8_t>((int8_t) q);
                }
            }
        } else {
            for (float v : t.vals) w.put<uint16_t>(f32_to_f16(v));
        }
        w.pad32();
    }

    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                             "/strata_vit_metal_e2e_" + wlabel + "_" + std::to_string((long) getpid()) + ".gguf";
    FILE* fp = std::fopen(path.c_str(), "wb");
    CHECK(fp != nullptr);
    if (fp) { std::fwrite(w.b.data(), 1, w.b.size(), fp); std::fclose(fp); }

    Gguf gg;
    VitGeometry geo;
    std::string err;
    CHECK(gg.open(path, err));
    CHECK(vit_geometry_from_gguf(gg, geo, err));
    if (g_fail) { std::remove(path.c_str()); return; }

    PreparedImage img;
    img.w = 128;  // 8x8 patches = 64 patches (non-trivial multi-tile attention)
    img.h = 128;
    img.chw.resize((size_t) 3 * img.w * img.h);
    for (size_t i = 0; i < img.chw.size(); ++i) img.chw[i] = rng.next() * 0.5f;

    VitRef ref;
    VitGpu gpu;
    const bool ref_ok = ref.load(gg, geo, err);
    CHECK(ref_ok);
    const bool gpu_ok = gpu.load(gg, geo, 0, 64, err);
    CHECK(gpu_ok);
    if (!ref_ok || !gpu_ok) { std::remove(path.c_str()); return; }
    if (!vit_env_falsy("STRATA_METAL_AUTOTUNE")) {
        CHECK(gpu.fast_warmup_psos(geo, err));
    }
    std::vector<float> ref_rows, gpu_rows;
    int rnx = 0, rny = 0, gnx = 0, gny = 0;
    CHECK(ref.encode(img, 2, ref_rows, rnx, rny, err));
    CHECK(gpu.encode(img, gpu_rows, gnx, gny, err));
    CHECK(rnx == gnx && rny == gny && ref_rows.size() == gpu_rows.size());
    if (ref_rows.size() == gpu_rows.size() && !ref_rows.empty()) {
        const double cos = cosine(ref_rows.data(), gpu_rows.data(), ref_rows.size());
        double max_d = 0.0;
        bool all_finite = true;
        for (size_t i = 0; i < ref_rows.size(); ++i) {
            if (!std::isfinite(gpu_rows[i])) all_finite = false;
            max_d = std::max(max_d, (double) std::fabs(ref_rows[i] - gpu_rows[i]));
        }
        const char* mpp_note = std::getenv("STRATA_VIT_NO_MPP") ? "STRATA_VIT_NO_MPP"
                             : (vit_env_truthy("STRATA_METAL_FORCE_M3") ? "STRATA_METAL_FORCE_M3" : "unset");
        std::printf("VitGpu synthetic E2E (%s, 64 patches, HD=72, NO_MPP=%s): cosine=%.8f max_diff=%.6g finite=%d\n",
                    wlabel, mpp_note, cos, max_d, all_finite ? 1 : 0);
        CHECK(all_finite);
        if (inject_bf16_overflow) {
            CHECK(cos > 0.999);
        } else {
            CHECK(cos > 0.9999 && max_d < 1e-2);
        }
    }
    std::remove(path.c_str());
}

void test_vit_gpu_e2e() {
    test_vit_gpu_e2e_dtype(GT_F16, "f16");
    test_vit_gpu_e2e_dtype(GT_BF16, "bf16");
    test_vit_gpu_e2e_dtype(GT_BF16, "bf16_ov", true);
    test_vit_gpu_e2e_dtype(GT_Q8_0, "q8_0");
    // F=512 >= D=288 exercises direct vm_flash_attn_72_v2_f16out -> d_f16 -> o-proj on Apple10 (both K_F16 and K_HF)
    test_vit_gpu_e2e_dtype(GT_F16, "f16_f512", false, 512);
    test_vit_gpu_e2e_dtype(GT_BF16, "bf16_f512", false, 512);
}

void run_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib31) {
    // Qwen3.6/3.8 1024-token vision equivalent: N=4096, D=1152, H=16, HD=72, F=4304, 27 layers.
    const int N = 4096, D = 1152, H = 16, HD = 72, F = 4304, LAYERS = 27;
    const size_t n_nd = (size_t) N * D;
    const size_t n_nf = (size_t) N * F;

    id<MTLBuffer> bq = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:n_nd * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ba = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bf = [dev newBufferWithLength:n_nf * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:std::max((size_t) N * 3 * D, n_nf) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_qkv = [dev newBufferWithLength:(size_t) 3 * D * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_o   = [dev newBufferWithLength:(size_t) D * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_up  = [dev newBufferWithLength:(size_t) F * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_dn  = [dev newBufferWithLength:(size_t) D * F * 2 options:MTLResourceStorageModeShared];

    auto fill_h = [](id<MTLBuffer> b, float sc, uint32_t seed) {
        Rng rng{seed};
        uint16_t* p = (uint16_t*) [b contents];
        const size_t n = [b length] / 2;
        for (size_t i = 0; i < n; ++i) p[i] = f32_to_f16(rng.next() * sc);
    };
    fill_h(bq, 1.0f / std::sqrt((float) HD), 11u);
    fill_h(bk, 0.5f, 22u);
    fill_h(bv, 0.5f, 33u);
    fill_h(ba, 0.5f, 44u);
    fill_h(bf, 0.5f, 55u);
    fill_h(w_qkv, 0.1f, 66u);
    fill_h(w_o, 0.1f, 77u);
    fill_h(w_up, 0.1f, 88u);
    fill_h(w_dn, 0.1f, 99u);

    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const ViTFlashArgs fa{N, D, H, HD};

    auto time_fa = [&](id<MTLComputePipelineState> pipe, MTLSize grid, NSUInteger th, int layers) -> double {
        if (!pipe) return -1.0;
        // 1-layer warmup
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bo offset:0 atIndex:3];
            [enc setBytes:&fa length:sizeof fa atIndex:15];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&fa length:sizeof fa atIndex:15];
        for (int il = 0; il < layers; ++il) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    };

    auto time_gemms = [&](id<MTLComputePipelineState> pipe, int tm, int layers, int tn = 64) -> double {
        if (!pipe) return -1.0;
        auto encode_layer = [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pipe];
            auto disp = [&](id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t K, uint32_t O) {
                const GemmArgs a{M, K, O, K, K, O, 0, 0, 0};
                [enc setBuffer:X offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:Y offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof a atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake((O + tn - 1) / tn, (M + tm - 1) / tm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            disp(ba, w_qkv, by, N, D, 3 * D);
            disp(ba, w_o, by, N, D, D);
            disp(ba, w_up, by, N, D, F);
            disp(bf, w_dn, by, N, F, D);
        };
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_layer(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int il = 0; il < layers; ++il) encode_layer(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    };

    id<MTLComputePipelineState> p_fa_scalar = make_pipe(dev, lib31, "vk_flash_attn");
    id<MTLComputePipelineState> p_fa_mma72 = make_pipe(dev, lib31, "vk_flash_attn_mma_72_kc64");
    id<MTLComputePipelineState> p_fa_mma80 = make_pipe(dev, lib31, "vk_flash_attn_mma_80");
    id<MTLComputePipelineState> p_fa_mma = make_pipe(dev, lib31, "vk_flash_attn_mma");
    id<MTLComputePipelineState> p_gemm_f16 = make_pipe(dev, lib31, "vk_gemm_f16");

    std::printf("=== Synthetic ViT Benchmark on %s (N=%d D=%d H=%d HD=%d F=%d, %d layers) ===\n",
                [[dev name] UTF8String], N, D, H, HD, F, LAYERS);

    const double ms_fa_scalar_3 = time_fa(p_fa_scalar, MTLSizeMake((N + 7) / 8, H, 1), 256, 3);
    const double ms_fa_scalar_27 = (ms_fa_scalar_3 > 0) ? (ms_fa_scalar_3 * 9.0) : -1.0;
    const double ms_fa_mma72_27 = time_fa(p_fa_mma72, MTLSizeMake((N + 31) / 32, H, 1), 128, LAYERS);
    const double ms_fa_mma80_27 = time_fa(p_fa_mma80, MTLSizeMake((N + 31) / 32, H, 1), 128, LAYERS);
    const double ms_fa_mma_27 = time_fa(p_fa_mma, MTLSizeMake((N + 31) / 32, H, 1), 128, LAYERS);
    const double ms_gemm_27 = time_gemms(p_gemm_f16, 64, LAYERS);

    std::printf("vk_flash_attn (scalar):        3 layers = %.1f ms -> 27 layers est = %.1f ms\n", ms_fa_scalar_3, ms_fa_scalar_27);
    if (ms_fa_mma72_27 >= 0.0) {
        std::printf("vk_flash_attn_mma_72_kc64:     27 layers = %.1f ms (%.2fx vs scalar FA)\n",
                    ms_fa_mma72_27, ms_fa_scalar_27 / std::max(ms_fa_mma72_27, 1e-6));
    }
    if (ms_fa_mma80_27 >= 0.0) {
        std::printf("vk_flash_attn_mma_80 (M3 MMA): 27 layers = %.1f ms (%.2fx vs scalar FA)\n",
                    ms_fa_mma80_27, ms_fa_scalar_27 / std::max(ms_fa_mma80_27, 1e-6));
    }
    if (ms_fa_mma_27 >= 0.0) {
        std::printf("vk_flash_attn_mma (M3 MMA):    27 layers = %.1f ms (%.2fx vs scalar FA)\n",
                    ms_fa_mma_27, ms_fa_scalar_27 / std::max(ms_fa_mma_27, 1e-6));
    }
    std::printf("vk_gemm_f16 (4 matmuls):       27 layers = %.1f ms\n", ms_gemm_27);
    const double best_fa = (ms_fa_mma72_27 >= 0.0) ? ms_fa_mma72_27 : ((ms_fa_mma80_27 >= 0.0) ? ms_fa_mma80_27 : ms_fa_mma_27);
    if (best_fa >= 0.0) {
        std::printf("Metal 3 MMA total (FA+GEMM, 27 layers): %.1f ms (vs scalar FA + GEMM = %.1f ms)\n",
                    best_fa + ms_gemm_27, ms_fa_scalar_27 + ms_gemm_27);
    }

    // Optional Metal 4 MPP reference if supported and not suppressed
    if (std::getenv("STRATA_VIT_NO_MPP") == nullptr && !vit_env_truthy("STRATA_METAL_FORCE_M3")) {
        const bool metal4 = vit_dev_supports_metal4(dev);
        if (metal4) {
            MTLCompileOptions* o = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) o.mathMode = MTLMathModeSafe;
            NSError* err = nil;
            std::string mpp_src = std::string(kVitMetalMppSrc) + "\n" + kVitMetalA10FastSrc;
            id<MTLLibrary> lib_mpp = [dev newLibraryWithSource:[NSString stringWithUTF8String:mpp_src.c_str()] options:o error:&err];
            if (lib_mpp) {
                id<MTLComputePipelineState> p_vm_fa = make_pipe(dev, lib_mpp, "vm_flash_attn_128");
                id<MTLComputePipelineState> p_vm_fa72 = make_pipe(dev, lib_mpp, "vm_flash_attn_72_q64");
                id<MTLComputePipelineState> p_vm_fa72_v2 = make_pipe(dev, lib_mpp, "vm_flash_attn_72_v2");
                id<MTLComputePipelineState> p_vm_fa72_v2h = make_pipe(dev, lib_mpp, "vm_flash_attn_72_v2_f16out");
                id<MTLComputePipelineState> p_vm_gemm = make_pipe(dev, lib_mpp, "vm_gemm_f16_128");
                id<MTLComputePipelineState> p_vm_gemm_f = make_pipe(dev, lib_mpp, "vm_gemm_f16_64x128");
                const double ms_mpp_fa = time_fa(p_vm_fa, MTLSizeMake((N + 15) / 16, H, 1), 64, LAYERS);
                const double ms_mpp_fa72 = time_fa(p_vm_fa72, MTLSizeMake((N + 63) / 64, H, 1), 128, LAYERS);
                const double ms_mpp_fa72_v2 = time_fa(p_vm_fa72_v2, MTLSizeMake((N + 63) / 64, H, 1), 128, LAYERS);
                const double ms_mpp_fa72_v2h = time_fa(p_vm_fa72_v2h, MTLSizeMake((N + 63) / 64, H, 1), 128, LAYERS);
                const double ms_mpp_gemm = time_gemms(p_vm_gemm, 128, LAYERS, 64);
                const double ms_mpp_gemm_f = time_gemms(p_vm_gemm_f, 64, LAYERS, 128);
                std::printf("Metal 4 MPP reference:      FA128 27L = %.1f ms, FA72_q64 27L = %.1f ms, GEMM 27L = %.1f ms\n",
                            ms_mpp_fa, ms_mpp_fa72, ms_mpp_gemm);
                std::printf("Metal 4 A10 fast:           FA72_v2 27L = %.1f ms, FA72_v2_f16out 27L = %.1f ms, GEMM_64x128_f 27L = %.1f ms (%.2fx vs 128x64_f)\n",
                            ms_mpp_fa72_v2, ms_mpp_fa72_v2h, ms_mpp_gemm_f, ms_mpp_gemm / std::max(ms_mpp_gemm_f, 1e-6));
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool bench = false;
        bool bench_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) bench = true;
            if (std::strcmp(argv[i], "--bench-only") == 0) { bench = true; bench_only = true; }
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        if (!dev) return 1;
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // 1. Explicit Metal 3.1 compile gate on vit_metal.metal
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) o.mathMode = MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib31 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kVitMetalSrc] options:o error:&err];
        if (!lib31) {
            std::fprintf(stderr, "FAIL vit_metal.metal MSL 3.1 compile: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }
        std::printf("vit_metal.metal MSL 3.1 compile gate: OK (%s)\n", [[dev name] UTF8String]);

        if (!bench_only) {
            id<MTLComputePipelineState> p_f16 = make_pipe(dev, lib31, "vk_gemm_f16");
            id<MTLComputePipelineState> p_s   = make_pipe(dev, lib31, "vk_gemm_s");
            id<MTLComputePipelineState> p_pv  = make_pipe(dev, lib31, "vk_gemm_pv");
            id<MTLComputePipelineState> p_fa   = make_pipe(dev, lib31, "vk_flash_attn_mma");
            id<MTLComputePipelineState> p_fa80 = make_pipe(dev, lib31, "vk_flash_attn_mma_80");
            id<MTLComputePipelineState> p_fa72 = make_pipe(dev, lib31, "vk_flash_attn_mma_72_kc64");

            // 2. vk_gemm_f16, vk_gemm_s, vk_gemm_pv parity (aligned, odd, batched, unaligned strides)
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 aligned",   false, false, 128, 128, 128, 128, 128, 128, 1, 101u);
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 odd",       false, false,  70, 100,  90, 104, 104,  96, 2, 102u);
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 unaligned", false, false,  37,  53,  67,  55,  57,  71, 2, 103u);
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 tiny",      false, false,   1,  17,   3,  17,  17,   3, 1, 104u);

            test_gemm_case(dev, q, p_s,   "vk_gemm_s odd",         false, true,   70,  72,  90, 144, 144,  96, 2, 201u);
            test_gemm_case(dev, q, p_s,   "vk_gemm_s unaligned",   false, true,   33,  68,  77,  70,  70,  79, 2, 202u);

            test_gemm_case(dev, q, p_pv,  "vk_gemm_pv aligned",    true,  false, 128, 128, 128, 128, 128, 128, 1, 301u);
            test_gemm_case(dev, q, p_pv,  "vk_gemm_pv odd",        true,  false,  70, 100,  72, 104, 144, 144, 2, 302u);
            test_gemm_case(dev, q, p_pv,  "vk_gemm_pv unaligned",  true,  false,  33,  77,  68,  79,  70,  70, 2, 303u);

            // 3. vk_flash_attn_mma parity (aligned & odd N, HD = 64, 68, 72, 80, 96, 128, scaled & unscaled)
            test_flash_case(dev, q, p_fa,    1, 2,  64, true,  401u);
            test_flash_case(dev, q, p_fa,    7, 2,  72, true,  402u);
            test_flash_case(dev, q, p_fa,   32, 2,  64, true,  403u);
            test_flash_case(dev, q, p_fa,   70, 2,  64, true,  404u);
            test_flash_case(dev, q, p_fa,   70, 2,  68, true,  405u);
            test_flash_case(dev, q, p_fa,   70, 2,  72, true,  406u);
            test_flash_case(dev, q, p_fa,   70, 2,  80, true,  407u);
            test_flash_case(dev, q, p_fa,   70, 2, 128, true,  408u);
            test_flash_case(dev, q, p_fa,  257, 4,  72, true,  409u);
            test_flash_case(dev, q, p_fa,  257, 2,  80, true,  410u);
            test_flash_case(dev, q, p_fa,  257, 2, 128, true,  411u);
            test_flash_case(dev, q, p_fa, 1024, 2,  72, true,  412u);
            test_flash_case(dev, q, p_fa, 1024, 2, 128, true,  413u);
            test_flash_case(dev, q, p_fa,  100, 2,  72, false, 414u);
            test_flash_case(dev, q, p_fa80,  7, 2,  72, true,  415u);
            test_flash_case(dev, q, p_fa80, 70, 2,  64, true,  416u);
            test_flash_case(dev, q, p_fa80, 70, 2,  68, true,  417u);
            test_flash_case(dev, q, p_fa80, 70, 2,  72, true,  418u);
            test_flash_case(dev, q, p_fa80, 70, 2,  80, true,  419u);
            test_flash_case(dev, q, p_fa80, 257, 4, 72, true,  420u);
            test_flash_case(dev, q, p_fa80, 1024, 2, 72, true, 421u, "vk_flash_attn_mma_80", 32);

            // 3b. Dedicated HD=72 Apple9 MMA FlashAttention (vk_flash_attn_mma_72_kc64)
            test_flash_case(dev, q, p_fa72,    1, 2, 72, true,  431u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72,    7, 2, 72, true,  432u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72,   32, 2, 72, true,  433u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72,   64, 2, 72, true,  434u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72,   70, 2, 72, true,  435u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72,  100, 2, 72, false, 436u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72,  257, 4, 72, true,  437u, "vk_flash_attn_mma_72_kc64", 32);
            test_flash_case(dev, q, p_fa72, 1024, 2, 72, true,  438u, "vk_flash_attn_mma_72_kc64", 32);

            // 3c. Dedicated HD=72 Metal 4 MPP FlashAttention (vm_flash_attn_72_q64) + A10 fast suite when Metal 4 is supported
            if (std::getenv("STRATA_VIT_NO_MPP") == nullptr && !vit_env_truthy("STRATA_METAL_FORCE_M3") && vit_dev_supports_metal4(dev)) {
                MTLCompileOptions* om = [MTLCompileOptions new];
                if (@available(macOS 15.0, *)) om.mathMode = MTLMathModeSafe;
                NSError* merr = nil;
                std::string mpp_concat = std::string(kVitMetalMppSrc) + "\n" + kVitMetalA10FastSrc;
                id<MTLLibrary> lib_mpp = [dev newLibraryWithSource:[NSString stringWithUTF8String:mpp_concat.c_str()] options:om error:&merr];
                CHECK(lib_mpp != nil);
                NSError* aerr = nil;
                id<MTLLibrary> lib_a10 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kVitMetalA10FastSrc] options:om error:&aerr];
                CHECK(lib_a10 != nil);
                if (!lib_a10) std::fprintf(stderr, "FAIL vit_metal_a10_fast.metal standalone compile: %s\n", aerr ? [[aerr localizedDescription] UTF8String] : "unknown");
                if (!lib_mpp) std::fprintf(stderr, "FAIL vit_metal_mpp+a10_fast concat compile: %s\n", merr ? [[merr localizedDescription] UTF8String] : "unknown");
                if (lib_mpp) {
                    id<MTLComputePipelineState> p_vm72 = make_pipe(dev, lib_mpp, "vm_flash_attn_72_q64");
                    test_flash_case(dev, q, p_vm72,   1, 2, 72, true,  441u, "vm_flash_attn_72_q64", 64);
                    test_flash_case(dev, q, p_vm72,   7, 2, 72, true,  442u, "vm_flash_attn_72_q64", 64);
                    test_flash_case(dev, q, p_vm72,  32, 2, 72, true,  443u, "vm_flash_attn_72_q64", 64);
                    test_flash_case(dev, q, p_vm72,  64, 2, 72, true,  444u, "vm_flash_attn_72_q64", 64);
                    test_flash_case(dev, q, p_vm72,  70, 2, 72, true,  445u, "vm_flash_attn_72_q64", 64);
                    test_flash_case(dev, q, p_vm72, 100, 2, 72, false, 446u, "vm_flash_attn_72_q64", 64);
                    test_flash_case(dev, q, p_vm72, 257, 4, 72, true,  447u, "vm_flash_attn_72_q64", 64);

                    // 3d. A10 FA-72 v2 (FP32 & FP16 out)
                    id<MTLComputePipelineState> p_v2 = make_pipe(dev, lib_mpp, "vm_flash_attn_72_v2");
                    id<MTLComputePipelineState> p_v2h = make_pipe(dev, lib_mpp, "vm_flash_attn_72_v2_f16out");
                    for (auto tc : std::vector<std::tuple<int, int, bool, uint32_t>>{
                             {1, 2, true, 451u}, {7, 2, true, 452u}, {32, 2, true, 453u},
                             {64, 2, true, 454u}, {70, 2, true, 455u}, {100, 2, false, 456u},
                             {257, 4, true, 457u}, {1024, 2, true, 458u}}) {
                        test_flash_case(dev, q, p_v2,  std::get<0>(tc), std::get<1>(tc), 72, std::get<2>(tc), std::get<3>(tc), "vm_flash_attn_72_v2", 64, false);
                        test_flash_case(dev, q, p_v2h, std::get<0>(tc), std::get<1>(tc), 72, std::get<2>(tc), std::get<3>(tc), "vm_flash_attn_72_v2_f16out", 64, true);
                    }
                    test_flash_v2_vs_q64(dev, q, p_vm72, p_v2,  "vm_flash_attn_72_v2",        false, 4096, 16, 460u);
                    test_flash_v2_vs_q64(dev, q, p_vm72, p_v2h, "vm_flash_attn_72_v2_f16out", true,  4096, 16, 461u);
                    test_flash_v2_extreme_v(dev, q, p_v2h);

                    // 3e. A10 GEMM <64,128,4,half,false,float> (tail M, N=4304, K=4304, strided batch, |Y|>65520 overflow)
                    id<MTLComputePipelineState> p_g64 = make_pipe(dev, lib_mpp, "vm_gemm_f16_64x128");
                    test_gemm_case(dev, q, p_g64, "vm_gemm_f16_64x128 M1_UP",    false, false,   1, 1152, 4304, 1152, 1152, 4304, 1, 501u, 128);
                    test_gemm_case(dev, q, p_g64, "vm_gemm_f16_64x128 M63_UP",   false, false,  63, 1152, 4304, 1152, 1152, 4304, 1, 502u, 128);
                    test_gemm_case(dev, q, p_g64, "vm_gemm_f16_64x128 M64_UP",   false, false,  64, 1152, 4304, 1152, 1152, 4304, 1, 503u, 128);
                    test_gemm_case(dev, q, p_g64, "vm_gemm_f16_64x128 M65_DOWN", false, false,  65, 4304, 1152, 4304, 4304, 1152, 1, 504u, 128);
                    test_gemm_case(dev, q, p_g64, "vm_gemm_f16_64x128 M64_QKV",  false, false,  64, 1152, 3456, 1152, 1152, 3456, 1, 505u, 128);
                    test_gemm_case(dev, q, p_g64, "vm_gemm_f16_64x128 M130_ODD", false, false, 130,  100,  140,  104,  104,  144, 2, 506u, 128);
                    test_gemm_64x128_overflow(dev, q, p_g64);

                    // 3f. A10 vectorized Q8_0 -> F16 dequant bit-for-bit parity vs vk_dequant_q8_0_f16
                    id<MTLComputePipelineState> p_dq_ref = make_pipe(dev, lib31, "vk_dequant_q8_0_f16");
                    id<MTLComputePipelineState> p_dq_t4 = make_pipe(dev, lib_mpp, "vm_dequant_q8_0_f16_t4");
                    test_dequant_q8_t4_case(dev, q, p_dq_ref, p_dq_t4, "vm_dequant_q8_0_f16_t4 N1_ALIGN",   1ULL, 0u);
                    test_dequant_q8_t4_case(dev, q, p_dq_ref, p_dq_t4, "vm_dequant_q8_0_f16_t4 N1_ODD",     1ULL, 1u);
                    test_dequant_q8_t4_case(dev, q, p_dq_ref, p_dq_t4, "vm_dequant_q8_0_f16_t4 N7_ODD",     7ULL, 1u);
                    test_dequant_q8_t4_case(dev, q, p_dq_ref, p_dq_t4, "vm_dequant_q8_0_f16_t4 MM0_ODD", 663552ULL, 1u);
                }
            }

            // 4. Synthetic end-to-end VitGpu vs VitRef check
            test_vit_gpu_e2e();
            test_vit_gpu_q8_expand_parity();
        }

        if (bench) {
            run_bench(dev, q, lib31);
        }

        std::printf(g_fail ? "strata-vision-own-metal-test: %d FAILED\n" : "strata-vision-own-metal-test: ok\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
