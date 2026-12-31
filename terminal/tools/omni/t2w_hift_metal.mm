// terminal/tools/omni/t2w_hift_metal.mm - Single-CommandBuffer Metal GPU decoder for Causal HiFT.
//
// Compiles as Objective-C++ on Apple platforms (Metal + MPSMatrixMultiplication, FP16 weights
// for the 3 upsampling/MRF scales, FP32 weights for conv_pre & conv_post, FP32 activations)
// and as plain C++17 stub on non-Apple platforms. Zero ggml dependency.
#include "t2w_hift_metal.hpp"

#include "vit_f16.h"

#if defined(__APPLE__) && defined(__OBJC__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata_omni {

#if defined(__APPLE__) && defined(__OBJC__)

namespace {

constexpr int kMelChannels = 80;
constexpr int kSpecChannels = 18;
constexpr int kScales = HiftDecoderWeightsView::kScales;
constexpr int kBranches = HiftDecoderScaleView::kBranches;
constexpr int kPairs = HiftResBlockView::kPairs;

inline int residual_dilation(int p) {
    return 2 * p + 1;
}

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

inline uint16_t f32_to_f16_ieee(float f) {
    f = strata_vit::f16_clamp(f);
#if defined(__aarch64__) && defined(__clang__)
    const __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof u);
    return u;
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x7f800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u | ((abs_x & 0x007fffffu) ? 0x0200u : 0u));
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = (abs_x >> 23) & 0xffu;
        const uint32_t man = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 113u - exp;
        const uint32_t round_bit = 1u << (shift + 12u);
        const uint32_t sticky = (man & (round_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t mant = man >> (shift + 13u);
        if ((man & round_bit) && (sticky || (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    const uint32_t exp = ((abs_x >> 23) - 127u + 15u);
    const uint32_t man = abs_x & 0x007fffffu;
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = (man & 0x00000fffu) != 0u ? 1u : 0u;
    uint32_t mant = man >> 13;
    if ((man & round_bit) && (sticky || (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) {
            return static_cast<uint16_t>(sign | ((exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
#endif
}

static const char* kHiftMslSource = R"HIFTMSL(
#include <metal_stdlib>
using namespace metal;

struct HiftIm2ColArgs {
    uint c_in;
    uint k;
    uint T_in;
    uint x_stride;
    uint x_off;
    uint T_out;
    uint col_stride;
    uint stride;
    uint dilation;
    int  pad_left;
};

struct HiftBiasResArgs {
    uint C;
    uint T;
    uint y_stride;
    uint res_stride;
    uint res_off;
    uint has_bias;
    uint has_res;
};

struct HiftSnakeArgs {
    uint C;
    uint T;
    uint x_stride;
    uint x_off;
};

struct HiftLreluUpArgs {
    uint C;
    uint T_in;
    uint x_stride;
    uint rate;
    float slope;
};

struct HiftLreluArgs {
    uint C;
    uint T;
    uint x_stride;
    float slope;
};

struct HiftReflectArgs {
    uint C;
    uint T_in;
    uint x_stride;
};

struct HiftAvg3Args {
    uint C;
    uint T;
    uint in_stride;
};

kernel void hift_im2col_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant HiftIm2ColArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.x;
    const uint row = gid.y;
    if (t >= a.col_stride || row >= a.c_in * a.k) return;
    float val = 0.0f;
    if (t < a.T_out) {
        const uint ic = row / a.k;
        const uint kk = row - ic * a.k;
        const int ti = int(t * a.stride + kk * a.dilation) - a.pad_left;
        if (ti >= 0 && ti < int(a.T_in)) {
            val = x[(ulong)ic * a.x_stride + a.x_off + uint(ti)];
        }
    }
    col[(ulong)row * a.col_stride + t] = val;
}

kernel void hift_im2col_f32_to_f16(
    device const float* x [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant HiftIm2ColArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.x;
    const uint row = gid.y;
    if (t >= a.col_stride || row >= a.c_in * a.k) return;
    float val = 0.0f;
    if (t < a.T_out) {
        const uint ic = row / a.k;
        const uint kk = row - ic * a.k;
        const int ti = int(t * a.stride + kk * a.dilation) - a.pad_left;
        if (ti >= 0 && ti < int(a.T_in)) {
            val = x[(ulong)ic * a.x_stride + a.x_off + uint(ti)];
        }
    }
    col[(ulong)row * a.col_stride + t] = half(clamp(val, -65504.0f, 65504.0f));
}

kernel void hift_bias_res_f32(
    device float* y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* res [[buffer(2)]],
    constant HiftBiasResArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.T || gid.y >= a.C) return;
    const ulong y_idx = (ulong)gid.y * a.y_stride + gid.x;
    float v = y[y_idx];
    if (a.has_bias != 0u) {
        v += bias[gid.y];
    }
    if (a.has_res != 0u) {
        v += res[(ulong)gid.y * a.res_stride + a.res_off + gid.x];
    }
    y[y_idx] = v;
}

kernel void hift_snake1d_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant HiftSnakeArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.T || gid.y >= a.C) return;
    const float xv = x[(ulong)gid.y * a.x_stride + a.x_off + gid.x];
    const float al = alpha[gid.y];
    const float s = metal::precise::sin(xv * al);
    y[(ulong)gid.y * a.T + gid.x] = xv + (s * s) / (al + 1e-9f);
}

kernel void hift_lrelu_upsample_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant HiftLreluUpArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint T_out = a.T_in * a.rate;
    if (gid.x >= T_out || gid.y >= a.C) return;
    const uint t_in = gid.x / a.rate;
    const float v = x[(ulong)gid.y * a.x_stride + t_in];
    out[(ulong)gid.y * T_out + gid.x] = (v < 0.0f) ? (v * a.slope) : v;
}

kernel void hift_lrelu_f32(
    device float* x [[buffer(0)]],
    constant HiftLreluArgs& a [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.T || gid.y >= a.C) return;
    const ulong idx = (ulong)gid.y * a.x_stride + gid.x;
    const float v = x[idx];
    if (v < 0.0f) {
        x[idx] = v * a.slope;
    }
}

kernel void hift_reflect_left1_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant HiftReflectArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint T_out = a.T_in + 1u;
    if (gid.x >= T_out || gid.y >= a.C) return;
    const uint src_t = (gid.x == 0u) ? 1u : (gid.x - 1u);
    out[(ulong)gid.y * T_out + gid.x] = x[(ulong)gid.y * a.x_stride + src_t];
}

kernel void hift_branch_avg3_f32(
    device const float* b0 [[buffer(0)]],
    device const float* b1 [[buffer(1)]],
    device const float* b2 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant HiftAvg3Args& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.T || gid.y >= a.C) return;
    const ulong in_idx = (ulong)gid.y * a.in_stride + gid.x;
    out[(ulong)gid.y * a.T + gid.x] = (b0[in_idx] + b1[in_idx] + b2[in_idx]) * (1.0f / 3.0f);
}
)HIFTMSL";

struct HiftIm2ColArgs {
    uint32_t c_in;
    uint32_t k;
    uint32_t T_in;
    uint32_t x_stride;
    uint32_t x_off;
    uint32_t T_out;
    uint32_t col_stride;
    uint32_t stride;
    uint32_t dilation;
    int32_t pad_left;
};

struct HiftBiasResArgs {
    uint32_t C;
    uint32_t T;
    uint32_t y_stride;
    uint32_t res_stride;
    uint32_t res_off;
    uint32_t has_bias;
    uint32_t has_res;
};

struct HiftSnakeArgs {
    uint32_t C;
    uint32_t T;
    uint32_t x_stride;
    uint32_t x_off;
};

struct HiftLreluUpArgs {
    uint32_t C;
    uint32_t T_in;
    uint32_t x_stride;
    uint32_t rate;
    float slope;
};

struct HiftLreluArgs {
    uint32_t C;
    uint32_t T;
    uint32_t x_stride;
    float slope;
};

struct HiftReflectArgs {
    uint32_t C;
    uint32_t T_in;
    uint32_t x_stride;
};

struct HiftAvg3Args {
    uint32_t C;
    uint32_t T;
    uint32_t in_stride;
};

struct MetalConv {
    int64_t k = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    size_t weight_off = 0;
    size_t weight_row_bytes = 0;
    size_t bias_off = 0;
    bool is_f16 = false;
    MPSMatrix* mps = nil;
};

struct MetalResBlock {
    std::array<size_t, kPairs> alpha1_off{};
    std::array<MetalConv, kPairs> conv1;
    std::array<size_t, kPairs> alpha2_off{};
    std::array<MetalConv, kPairs> conv2;
};

struct MetalScale {
    int rate = 0;
    int stride = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    MetalConv up;
    MetalConv source_down;
    MetalResBlock source_resblock;
    std::array<MetalResBlock, kBranches> resblocks;
    HiftResidualHistory source_hist{};
    std::array<HiftResidualHistory, kBranches> branch_hist{};
    int64_t max_sr_k = 1;
    int64_t max_rb_k = 1;
};

struct GpuTensor {
    id<MTLBuffer> buf = nil;
    int64_t C = 0;
    int64_t T = 0;
    int64_t stride = 0;
    int64_t offset = 0;
};

struct ScratchBuf {
    id<MTLBuffer> buf = nil;
    size_t cap = 0;
};

}  // namespace

struct T2wHiftMetalDecoder::Impl {
    float lrelu_slope = 0.1f;
    float post_lrelu_slope = 0.01f;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_im2col_f32 = nil;
    id<MTLComputePipelineState> pso_im2col_f16 = nil;
    id<MTLComputePipelineState> pso_bias_res = nil;
    id<MTLComputePipelineState> pso_snake = nil;
    id<MTLComputePipelineState> pso_lrelu_up = nil;
    id<MTLComputePipelineState> pso_lrelu = nil;
    id<MTLComputePipelineState> pso_reflect = nil;
    id<MTLComputePipelineState> pso_avg3 = nil;

    id<MTLBuffer> w_f32_buf = nil;
    id<MTLBuffer> w_f16_buf = nil;
    id<MTLBuffer> w_vec_buf = nil;

    MetalConv conv_pre;
    std::array<MetalScale, kScales> scales;
    MetalConv conv_post;

    // Grow-on-demand reusable scratch buffers (zero per-block allocation churn in steady state).
    ScratchBuf s_mel;
    ScratchBuf s_spec;
    ScratchBuf s_col_f32;
    ScratchBuf s_col_f16;
    ScratchBuf s_x;
    ScratchBuf s_up;
    ScratchBuf s_src_down;
    ScratchBuf s_src_res;
    ScratchBuf s_res_act;
    ScratchBuf s_res_cur;
    ScratchBuf s_res_h;
    std::array<ScratchBuf, kBranches> s_b;
    ScratchBuf s_post;

    // Cached MPSMatrixMultiplication kernels keyed by (M=Cout, N=Tout, K=Cin*K, is_f16).
    std::map<std::tuple<int, int, int, int>, MPSMatrixMultiplication*> mps_cache;

    bool init_pipelines(std::string& err) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "T2wHiftMetal: no Metal device available";
            return false;
        }
        queue = [dev newCommandQueue];
        if (!queue) {
            err = "T2wHiftMetal: failed to create Metal command queue";
            return false;
        }
        NSString* src = [NSString stringWithUTF8String:kHiftMslSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSError* ns_err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
        if (!lib) {
            err = std::string("T2wHiftMetal: shader compile failed: ") +
                  (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto make_pso = [&](const char* name, id<MTLComputePipelineState> __strong & out) -> bool {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                err = std::string("T2wHiftMetal: missing kernel ") + name;
                return false;
            }
            NSError* pe = nil;
            out = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!out) {
                err = std::string("T2wHiftMetal: pipeline failed for ") + name + ": " +
                      (pe ? [[pe localizedDescription] UTF8String] : "unknown");
                return false;
            }
            return true;
        };
        return make_pso("hift_im2col_f32", pso_im2col_f32) &&
               make_pso("hift_im2col_f32_to_f16", pso_im2col_f16) &&
               make_pso("hift_bias_res_f32", pso_bias_res) &&
               make_pso("hift_snake1d_f32", pso_snake) &&
               make_pso("hift_lrelu_upsample_f32", pso_lrelu_up) &&
               make_pso("hift_lrelu_f32", pso_lrelu) &&
               make_pso("hift_reflect_left1_f32", pso_reflect) &&
               make_pso("hift_branch_avg3_f32", pso_avg3);
    }

    bool ensure_buf(ScratchBuf& sb, size_t need_bytes, std::string& err) {
        const size_t aligned = std::max<size_t>(align256(need_bytes), 256u);
        if (sb.buf && sb.cap >= aligned) {
            return true;
        }
        id<MTLBuffer> next = [dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!next) {
            err = "T2wHiftMetal: failed allocating scratch buffer (" + std::to_string(aligned) + " bytes)";
            return false;
        }
        sb.buf = next;
        sb.cap = aligned;
        return true;
    }

    MPSMatrixMultiplication* get_mps_mm(int64_t M, int64_t N, int64_t K, bool is_f16) {
        const auto key = std::make_tuple(static_cast<int>(M), static_cast<int>(N),
                                         static_cast<int>(K), is_f16 ? 1 : 0);
        auto it = mps_cache.find(key);
        if (it != mps_cache.end()) {
            return it->second;
        }
        if (mps_cache.size() >= 256) {
            mps_cache.clear();
        }
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev
             transposeLeft:NO
            transposeRight:NO
                resultRows:static_cast<NSUInteger>(M)
             resultColumns:static_cast<NSUInteger>(N)
           interiorColumns:static_cast<NSUInteger>(K)
                     alpha:1.0
                      beta:0.0];
        mps_cache[key] = mm;
        return mm;
    }

    static size_t mps_row_bytes(int64_t cols, bool is_f16) {
        return static_cast<size_t>([MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(cols)
                      dataType:(is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32)]);
    }

    bool init(const HiftDecoderWeightsView& wv, std::string& err) {
        @autoreleasepool {
            if (!init_pipelines(err)) {
                return false;
            }
            lrelu_slope = wv.lrelu_slope;
            post_lrelu_slope = wv.post_lrelu_slope;

            std::vector<uint8_t> f32_arena;
            std::vector<uint8_t> f16_arena;
            std::vector<uint8_t> vec_arena;

            auto push_vec = [&](const float* ptr, int64_t len, size_t& off_out) -> bool {
                if (!ptr || len <= 0) {
                    err = "T2wHiftMetal: null or empty vector weight";
                    return false;
                }
                const size_t off = align256(vec_arena.size());
                const size_t bytes = static_cast<size_t>(len) * sizeof(float);
                vec_arena.resize(off + bytes, 0);
                std::memcpy(vec_arena.data() + off, ptr, bytes);
                off_out = off;
                return true;
            };

            auto push_conv = [&](const HiftConv1dView& src, bool is_f16, MetalConv& dst) -> bool {
                if (!src.weight || !src.bias || src.k <= 0 || src.c_in <= 0 || src.c_out <= 0) {
                    err = "T2wHiftMetal: invalid conv1d weight view";
                    return false;
                }
                const int64_t cols = src.c_in * src.k;
                const size_t elem_sz = is_f16 ? sizeof(uint16_t) : sizeof(float);
                const size_t row_bytes = mps_row_bytes(cols, is_f16);
                if (row_bytes < static_cast<size_t>(cols) * elem_sz || (row_bytes % elem_sz) != 0) {
                    err = "T2wHiftMetal: invalid MPS weight rowBytes";
                    return false;
                }
                std::vector<uint8_t>& arena = is_f16 ? f16_arena : f32_arena;
                const size_t off = align256(arena.size());
                const size_t total_bytes = static_cast<size_t>(src.c_out) * row_bytes;
                arena.resize(off + total_bytes, 0);
                for (int64_t oc = 0; oc < src.c_out; ++oc) {
                    const float* srow = src.weight + static_cast<size_t>(oc) * static_cast<size_t>(cols);
                    uint8_t* drow = arena.data() + off + static_cast<size_t>(oc) * row_bytes;
                    if (is_f16) {
                        uint16_t* d16 = reinterpret_cast<uint16_t*>(drow);
                        for (int64_t j = 0; j < cols; ++j) {
                            d16[j] = f32_to_f16_ieee(srow[j]);
                        }
                    } else {
                        std::memcpy(drow, srow, static_cast<size_t>(cols) * sizeof(float));
                    }
                }
                size_t b_off = 0;
                if (!push_vec(src.bias, src.c_out, b_off)) {
                    return false;
                }
                dst.k = src.k;
                dst.c_in = src.c_in;
                dst.c_out = src.c_out;
                dst.weight_off = off;
                dst.weight_row_bytes = row_bytes;
                dst.bias_off = b_off;
                dst.is_f16 = is_f16;
                return true;
            };

            auto push_resblock = [&](const HiftResBlockView& src, const HiftResidualHistory& hist,
                                     int64_t channels, MetalResBlock& dst, int64_t& max_k) -> bool {
                int64_t exp_total = 0;
                for (int p = 0; p < kPairs; ++p) {
                    const size_t pi = static_cast<size_t>(p);
                    if (src.conv1[pi].c_in != channels || src.conv1[pi].c_out != channels ||
                        src.conv2[pi].c_in != channels || src.conv2[pi].c_out != channels) {
                        err = "T2wHiftMetal: resblock conv channel mismatch";
                        return false;
                    }
                    if (!push_vec(src.alpha1[pi], channels, dst.alpha1_off[pi]) ||
                        !push_conv(src.conv1[pi], /*is_f16=*/true, dst.conv1[pi]) ||
                        !push_vec(src.alpha2[pi], channels, dst.alpha2_off[pi]) ||
                        !push_conv(src.conv2[pi], /*is_f16=*/true, dst.conv2[pi])) {
                        return false;
                    }
                    const int64_t exp_first =
                        (src.conv1[pi].k - 1) * static_cast<int64_t>(residual_dilation(p));
                    const int64_t exp_second = src.conv2[pi].k - 1;
                    if (hist.first[pi] != exp_first || hist.second[pi] != exp_second) {
                        err = "T2wHiftMetal: residual history mismatch at pair " + std::to_string(p);
                        return false;
                    }
                    exp_total += exp_first + exp_second;
                    max_k = std::max(max_k, std::max(src.conv1[pi].k, src.conv2[pi].k));
                }
                if (hist.total != exp_total) {
                    err = "T2wHiftMetal: residual history total mismatch";
                    return false;
                }
                return true;
            };

            // Validate boundary channel contracts before uploading weights.
            if (wv.conv_pre.c_in != kMelChannels || wv.conv_pre.c_out != wv.scales[0].c_in) {
                err = "T2wHiftMetal: conv_pre channel mismatch (expected c_in=80 and c_out==scale[0].c_in)";
                return false;
            }
            if (wv.conv_post.c_in != wv.scales[kScales - 1].c_out ||
                wv.conv_post.c_out != kSpecChannels) {
                err = "T2wHiftMetal: conv_post channel mismatch (expected c_in==last scale c_out and c_out=18)";
                return false;
            }

            // Keep conv_pre and conv_post in FP32 for boundary precision; all 3 scales in FP16.
            if (!push_conv(wv.conv_pre, /*is_f16=*/false, conv_pre)) {
                return false;
            }
            for (int i = 0; i < kScales; ++i) {
                const size_t si = static_cast<size_t>(i);
                const auto& sv = wv.scales[si];
                auto& dst = scales[si];
                if (sv.rate <= 0 || sv.stride <= 0 || sv.c_in <= 0 || sv.c_out <= 0) {
                    err = "T2wHiftMetal: invalid decoder scale config";
                    return false;
                }
                if (i > 0 && sv.c_in != wv.scales[si - 1].c_out) {
                    err = "T2wHiftMetal: decoder scale channel chain mismatch at stage " + std::to_string(i);
                    return false;
                }
                if (sv.up.c_in != sv.c_in || sv.up.c_out != sv.c_out) {
                    err = "T2wHiftMetal: upsampler conv channel mismatch at stage " + std::to_string(i);
                    return false;
                }
                if (sv.source_down.c_in != kSpecChannels || sv.source_down.c_out != sv.c_out) {
                    err = "T2wHiftMetal: source_down conv channel mismatch at stage " + std::to_string(i);
                    return false;
                }
                dst.rate = sv.rate;
                dst.stride = sv.stride;
                dst.c_in = sv.c_in;
                dst.c_out = sv.c_out;
                dst.source_hist = sv.source_hist;
                dst.branch_hist = sv.branch_hist;
                dst.max_sr_k = 1;
                dst.max_rb_k = 1;
                if (!push_conv(sv.up, /*is_f16=*/true, dst.up) ||
                    !push_conv(sv.source_down, /*is_f16=*/true, dst.source_down) ||
                    !push_resblock(sv.source_resblock, sv.source_hist, sv.c_out,
                                   dst.source_resblock, dst.max_sr_k)) {
                    return false;
                }
                for (int j = 0; j < kBranches; ++j) {
                    const size_t bi = static_cast<size_t>(j);
                    if (!push_resblock(sv.resblocks[bi], sv.branch_hist[bi], sv.c_out,
                                       dst.resblocks[bi], dst.max_rb_k)) {
                        return false;
                    }
                }
            }
            if (!push_conv(wv.conv_post, /*is_f16=*/false, conv_post)) {
                return false;
            }

            w_f32_buf = [dev newBufferWithLength:std::max<size_t>(align256(f32_arena.size()), 256u)
                                         options:MTLResourceStorageModeShared];
            w_f16_buf = [dev newBufferWithLength:std::max<size_t>(align256(f16_arena.size()), 256u)
                                         options:MTLResourceStorageModeShared];
            w_vec_buf = [dev newBufferWithLength:std::max<size_t>(align256(vec_arena.size()), 256u)
                                         options:MTLResourceStorageModeShared];
            if (!w_f32_buf || !w_f16_buf || !w_vec_buf) {
                err = "T2wHiftMetal: weight buffer allocation failed";
                return false;
            }
            if (!f32_arena.empty()) std::memcpy([w_f32_buf contents], f32_arena.data(), f32_arena.size());
            if (!f16_arena.empty()) std::memcpy([w_f16_buf contents], f16_arena.data(), f16_arena.size());
            if (!vec_arena.empty()) std::memcpy([w_vec_buf contents], vec_arena.data(), vec_arena.size());

            auto bind_conv = [&](MetalConv& c) {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(c.c_out)
                                     columns:static_cast<NSUInteger>(c.c_in * c.k)
                                    rowBytes:static_cast<NSUInteger>(c.weight_row_bytes)
                                    dataType:(c.is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32)];
                c.mps = [[MPSMatrix alloc] initWithBuffer:(c.is_f16 ? w_f16_buf : w_f32_buf)
                                                   offset:static_cast<NSUInteger>(c.weight_off)
                                               descriptor:d];
            };
            auto bind_rb = [&](MetalResBlock& rb) {
                for (int p = 0; p < kPairs; ++p) {
                    bind_conv(rb.conv1[static_cast<size_t>(p)]);
                    bind_conv(rb.conv2[static_cast<size_t>(p)]);
                }
            };
            bind_conv(conv_pre);
            for (auto& sc : scales) {
                bind_conv(sc.up);
                bind_conv(sc.source_down);
                bind_rb(sc.source_resblock);
                for (auto& rb : sc.resblocks) {
                    bind_rb(rb);
                }
            }
            bind_conv(conv_post);
            return true;
        }
    }

    static void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                            uint32_t width, uint32_t height) {
        if (width == 0u || height == 0u) return;
        const NSUInteger tx = 32u;
        const NSUInteger max_t = pso.maxTotalThreadsPerThreadgroup;
        const NSUInteger ty = std::min<NSUInteger>(8u, std::max<NSUInteger>(1u, max_t / tx));
        const NSUInteger gx = (static_cast<NSUInteger>(width) + tx - 1u) / tx;
        const NSUInteger gy = (static_cast<NSUInteger>(height) + ty - 1u) / ty;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
    }

    bool presize_scratch(int64_t mel_frames, int64_t prev_start_in, bool final, int64_t T_spec,
                         const std::array<HiftStageStart, kScales>& starts,
                         int64_t& expected_TT, std::string& err) {
        const int64_t t_pre = mel_frames + (final ? 4 : 0) - conv_pre.k + 1;
        if (t_pre <= 0) {
            err = "T2wHiftMetal: conv_pre output length <= 0";
            return false;
        }

        size_t need_mel = static_cast<size_t>(kMelChannels) * static_cast<size_t>(mel_frames) * sizeof(float);
        size_t need_spec = static_cast<size_t>(kSpecChannels) * static_cast<size_t>(T_spec) * sizeof(float);
        size_t need_col_f32 = static_cast<size_t>(conv_pre.c_in * conv_pre.k) * mps_row_bytes(t_pre, false);
        size_t need_col_f16 = 256u;
        size_t need_x = static_cast<size_t>(conv_pre.c_out) * mps_row_bytes(t_pre, false);
        size_t need_up = 256u;
        size_t need_src_down = 256u;
        size_t need_src_res = 256u;
        size_t need_res = 256u;
        size_t need_b = 256u;

        int64_t sim_x_t = t_pre;
        int64_t sim_prev = prev_start_in;
        for (int i = 0; i < kScales; ++i) {
            const auto& sc = scales[static_cast<size_t>(i)];
            const auto& st = starts[static_cast<size_t>(i)];

            const int64_t up_t = sim_x_t * static_cast<int64_t>(sc.rate);
            if (up_t <= 0) {
                err = "T2wHiftMetal: invalid upsample length";
                return false;
            }
            const int64_t x_after = up_t + (i + 1 == kScales ? 1 : 0);
            if (i + 1 == kScales && up_t < 2) {
                err = "T2wHiftMetal: reflect pad left-1 requires T >= 2";
                return false;
            }

            const int64_t spec_off = st.source * static_cast<int64_t>(sc.stride);
            if (spec_off < 0 || spec_off >= T_spec) {
                err = "T2wHiftMetal: decoder source spectrum offset out of range";
                return false;
            }
            const int64_t sd_pad = (T_spec - spec_off) + (sc.stride - 1);
            if (sd_pad < sc.source_down.k) {
                err = "T2wHiftMetal: source_down input shorter than kernel";
                return false;
            }
            const int64_t sd_t = (sd_pad - sc.source_down.k) / static_cast<int64_t>(sc.stride) + 1;
            const int64_t sr_skip = st.input - st.source;
            if (sr_skip < 0 || sr_skip >= sd_t) {
                err = "T2wHiftMetal: source_resblock skip out of range";
                return false;
            }
            const int64_t sr_t = sd_t - sr_skip;

            const int64_t x_shift = st.input - sim_prev * static_cast<int64_t>(sc.rate);
            if (x_shift < 0 || x_after - x_shift != sr_t) {
                err = "T2wHiftMetal: decoder stage main/source length mismatch";
                return false;
            }

            const int64_t b_skip = st.output - st.input;
            if (b_skip < 0 || b_skip >= sr_t) {
                err = "T2wHiftMetal: resblock branch skip out of range";
                return false;
            }
            const int64_t stage_out_t = sr_t - b_skip;

            need_up = std::max(need_up, static_cast<size_t>(sc.c_in) * static_cast<size_t>(up_t) * sizeof(float));
            need_up = std::max(need_up, static_cast<size_t>(sc.c_out) * static_cast<size_t>(x_after) * sizeof(float));
            need_x = std::max(need_x, static_cast<size_t>(sc.c_out) * mps_row_bytes(up_t, false));
            need_x = std::max(need_x, static_cast<size_t>(sc.c_out) * static_cast<size_t>(stage_out_t) * sizeof(float));
            need_src_down = std::max(need_src_down, static_cast<size_t>(sc.c_out) * mps_row_bytes(sd_t, false));
            need_src_res = std::max(need_src_res, static_cast<size_t>(sc.c_out) * mps_row_bytes(sr_t, false));
            const int64_t max_rt = std::max(sd_t, sr_t);
            need_res = std::max(need_res, static_cast<size_t>(sc.c_out) * mps_row_bytes(max_rt, false));
            need_b = std::max(need_b, static_cast<size_t>(sc.c_out) * mps_row_bytes(stage_out_t, false));

            need_col_f16 = std::max(need_col_f16,
                                    static_cast<size_t>(sc.c_in * sc.up.k) * mps_row_bytes(up_t, true));
            need_col_f16 = std::max(need_col_f16,
                                    static_cast<size_t>(kSpecChannels * sc.source_down.k) * mps_row_bytes(sd_t, true));
            need_col_f16 = std::max(need_col_f16,
                                    static_cast<size_t>(sc.c_out * sc.max_sr_k) * mps_row_bytes(sd_t, true));
            need_col_f16 = std::max(need_col_f16,
                                    static_cast<size_t>(sc.c_out * sc.max_rb_k) * mps_row_bytes(sr_t, true));

            sim_x_t = stage_out_t;
            sim_prev = st.output;
        }

        if (sim_x_t <= 1) {
            err = "T2wHiftMetal: conv_post output too short for ISTFT";
            return false;
        }
        expected_TT = sim_x_t;
        need_col_f32 = std::max(need_col_f32,
                                static_cast<size_t>(conv_post.c_in * conv_post.k) * mps_row_bytes(sim_x_t, false));
        const size_t need_post = static_cast<size_t>(conv_post.c_out) * mps_row_bytes(sim_x_t, false);

        return ensure_buf(s_mel, need_mel, err) &&
               ensure_buf(s_spec, need_spec, err) &&
               ensure_buf(s_col_f32, need_col_f32, err) &&
               ensure_buf(s_col_f16, need_col_f16, err) &&
               ensure_buf(s_x, need_x, err) &&
               ensure_buf(s_up, need_up, err) &&
               ensure_buf(s_src_down, need_src_down, err) &&
               ensure_buf(s_src_res, need_src_res, err) &&
               ensure_buf(s_res_act, need_res, err) &&
               ensure_buf(s_res_cur, need_res, err) &&
               ensure_buf(s_res_h, need_res, err) &&
               ensure_buf(s_b[0], need_b, err) &&
               ensure_buf(s_b[1], need_b, err) &&
               ensure_buf(s_b[2], need_b, err) &&
               ensure_buf(s_post, need_post, err);
    }

    bool run_decoder_block(const float* mel_ct,
                           int64_t mel_frames,
                           int64_t mel_stride,
                           int64_t prev_start_in,
                           bool final,
                           const float* spectrum_ct,
                           int64_t T_spec,
                           const std::array<HiftStageStart, kScales>& starts,
                           std::vector<float>& post_out,
                           int64_t& TT_out,
                           std::string& err) {
        @autoreleasepool {
            if (!mel_ct || !spectrum_ct || mel_frames <= 0 || mel_stride < mel_frames || T_spec <= 0) {
                err = "T2wHiftMetal: invalid decoder block inputs";
                return false;
            }
            int64_t expected_TT = 0;
            if (!presize_scratch(mel_frames, prev_start_in, final, T_spec, starts, expected_TT, err)) {
                return false;
            }

            // Copy mel [80, mel_frames] (packed) and spectrum [18, T_spec] into shared MTLBuffers.
            float* mel_dst = static_cast<float*>([s_mel.buf contents]);
            for (int c = 0; c < kMelChannels; ++c) {
                std::memcpy(mel_dst + static_cast<size_t>(c) * static_cast<size_t>(mel_frames),
                            mel_ct + static_cast<size_t>(c) * static_cast<size_t>(mel_stride),
                            static_cast<size_t>(mel_frames) * sizeof(float));
            }
            std::memcpy([s_spec.buf contents], spectrum_ct,
                        static_cast<size_t>(kSpecChannels) * static_cast<size_t>(T_spec) * sizeof(float));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                err = "T2wHiftMetal: failed to create command buffer";
                return false;
            }

            id<MTLComputeCommandEncoder> enc = nil;
            auto ensure_enc = [&]() -> id<MTLComputeCommandEncoder> {
                if (!enc) {
                    enc = [cb computeCommandEncoder];
                }
                return enc;
            };
            auto flush_enc = [&]() {
                if (enc) {
                    [enc endEncoding];
                    enc = nil;
                }
            };

            auto encode_conv = [&](const GpuTensor& in, const MetalConv& conv,
                                   int stride, int dilation, int64_t pad_left, int64_t pad_right,
                                   id<MTLBuffer> dst_buf, const GpuTensor* res_opt,
                                   GpuTensor& out) -> bool {
                const int64_t eff_k = (conv.k - 1) * static_cast<int64_t>(dilation) + 1;
                const int64_t T_pad = in.T + pad_left + pad_right;
                if (T_pad < eff_k) {
                    err = "T2wHiftMetal: conv1d input shorter than effective kernel";
                    return false;
                }
                const int64_t T_out = (T_pad - eff_k) / static_cast<int64_t>(stride) + 1;
                if (T_out <= 0) {
                    err = "T2wHiftMetal: conv1d produced empty output";
                    return false;
                }

                const size_t col_rb = mps_row_bytes(T_out, conv.is_f16);
                const size_t elem_sz = conv.is_f16 ? sizeof(uint16_t) : sizeof(float);
                const int64_t col_stride = static_cast<int64_t>(col_rb / elem_sz);
                const size_t y_rb = mps_row_bytes(T_out, false);
                const int64_t y_stride = static_cast<int64_t>(y_rb / sizeof(float));

                id<MTLBuffer> col_buf = conv.is_f16 ? s_col_f16.buf : s_col_f32.buf;
                id<MTLComputePipelineState> im2col_pso = conv.is_f16 ? pso_im2col_f16 : pso_im2col_f32;
                {
                    id<MTLComputeCommandEncoder> e = ensure_enc();
                    HiftIm2ColArgs ia{
                        static_cast<uint32_t>(conv.c_in),
                        static_cast<uint32_t>(conv.k),
                        static_cast<uint32_t>(in.T),
                        static_cast<uint32_t>(in.stride),
                        static_cast<uint32_t>(in.offset),
                        static_cast<uint32_t>(T_out),
                        static_cast<uint32_t>(col_stride),
                        static_cast<uint32_t>(stride),
                        static_cast<uint32_t>(dilation),
                        static_cast<int32_t>(pad_left),
                    };
                    [e setComputePipelineState:im2col_pso];
                    [e setBuffer:in.buf offset:0 atIndex:0];
                    [e setBuffer:col_buf offset:0 atIndex:1];
                    [e setBytes:&ia length:sizeof(ia) atIndex:2];
                    dispatch_2d(e, im2col_pso, static_cast<uint32_t>(col_stride),
                                static_cast<uint32_t>(conv.c_in * conv.k));
                }

                flush_enc();

                MPSMatrixDescriptor* col_d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(conv.c_in * conv.k)
                                     columns:static_cast<NSUInteger>(T_out)
                                    rowBytes:static_cast<NSUInteger>(col_rb)
                                    dataType:(conv.is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32)];
                MPSMatrix* m_col = [[MPSMatrix alloc] initWithBuffer:col_buf offset:0 descriptor:col_d];

                MPSMatrixDescriptor* y_d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(conv.c_out)
                                     columns:static_cast<NSUInteger>(T_out)
                                    rowBytes:static_cast<NSUInteger>(y_rb)
                                    dataType:MPSDataTypeFloat32];
                MPSMatrix* m_y = [[MPSMatrix alloc] initWithBuffer:dst_buf offset:0 descriptor:y_d];

                MPSMatrixMultiplication* mm = get_mps_mm(conv.c_out, T_out, conv.c_in * conv.k, conv.is_f16);
                [mm encodeToCommandBuffer:cb leftMatrix:conv.mps rightMatrix:m_col resultMatrix:m_y];

                {
                    id<MTLComputeCommandEncoder> e = ensure_enc();
                    HiftBiasResArgs ba{
                        static_cast<uint32_t>(conv.c_out),
                        static_cast<uint32_t>(T_out),
                        static_cast<uint32_t>(y_stride),
                        static_cast<uint32_t>(res_opt ? res_opt->stride : 0),
                        static_cast<uint32_t>(res_opt ? res_opt->offset : 0),
                        1u,
                        res_opt ? 1u : 0u,
                    };
                    [e setComputePipelineState:pso_bias_res];
                    [e setBuffer:dst_buf offset:0 atIndex:0];
                    [e setBuffer:w_vec_buf offset:static_cast<NSUInteger>(conv.bias_off) atIndex:1];
                    [e setBuffer:(res_opt ? res_opt->buf : dst_buf) offset:0 atIndex:2];
                    [e setBytes:&ba length:sizeof(ba) atIndex:3];
                    dispatch_2d(e, pso_bias_res, static_cast<uint32_t>(T_out),
                                static_cast<uint32_t>(conv.c_out));
                }

                out = {dst_buf, conv.c_out, T_out, y_stride, 0};
                return true;
            };

            auto encode_residual = [&](const GpuTensor& x_in, const MetalResBlock& rb,
                                       const HiftResidualHistory& hist, int64_t skip,
                                       id<MTLBuffer> dst_buf, GpuTensor& y_out) -> bool {
                std::array<int64_t, kPairs + 1> start{};
                std::array<int64_t, kPairs> middle{};
                start.back() = skip;
                for (int p = kPairs - 1; p >= 0; --p) {
                    const size_t pi = static_cast<size_t>(p);
                    middle[pi] = std::max<int64_t>(0, start[pi + 1] - hist.second[pi]);
                    start[pi] = std::max<int64_t>(0, middle[pi] - hist.first[pi]);
                }

                GpuTensor cur{x_in.buf, x_in.C, x_in.T - start.front(), x_in.stride,
                              x_in.offset + start.front()};

                for (int p = 0; p < kPairs; ++p) {
                    const size_t pi = static_cast<size_t>(p);
                    // Pair 0: cur=x_in,      conv1->s_res_h,   conv2->s_res_cur
                    // Pair 1: cur=s_res_cur, conv1->s_res_h,   conv2->s_res_h
                    // Pair 2: cur=s_res_h,   conv1->s_res_cur, conv2->dst_buf
                    id<MTLBuffer> c1_buf = (p == 2) ? s_res_cur.buf : s_res_h.buf;
                    id<MTLBuffer> c2_buf = (p == 2) ? dst_buf : ((p == 0) ? s_res_cur.buf : s_res_h.buf);

                    {
                        id<MTLComputeCommandEncoder> e = ensure_enc();
                        HiftSnakeArgs sa{
                            static_cast<uint32_t>(cur.C),
                            static_cast<uint32_t>(cur.T),
                            static_cast<uint32_t>(cur.stride),
                            static_cast<uint32_t>(cur.offset),
                        };
                        [e setComputePipelineState:pso_snake];
                        [e setBuffer:cur.buf offset:0 atIndex:0];
                        [e setBuffer:w_vec_buf offset:static_cast<NSUInteger>(rb.alpha1_off[pi]) atIndex:1];
                        [e setBuffer:s_res_act.buf offset:0 atIndex:2];
                        [e setBytes:&sa length:sizeof(sa) atIndex:3];
                        dispatch_2d(e, pso_snake, static_cast<uint32_t>(cur.T),
                                    static_cast<uint32_t>(cur.C));
                    }
                    GpuTensor act1{s_res_act.buf, cur.C, cur.T, cur.T, 0};

                    const int64_t left1 = hist.first[pi] - (middle[pi] - start[pi]);
                    GpuTensor h1;
                    if (!encode_conv(act1, rb.conv1[pi], 1, residual_dilation(p), left1, 0,
                                     c1_buf, nullptr, h1)) {
                        return false;
                    }

                    {
                        id<MTLComputeCommandEncoder> e = ensure_enc();
                        HiftSnakeArgs sa{
                            static_cast<uint32_t>(h1.C),
                            static_cast<uint32_t>(h1.T),
                            static_cast<uint32_t>(h1.stride),
                            0u,
                        };
                        [e setComputePipelineState:pso_snake];
                        [e setBuffer:h1.buf offset:0 atIndex:0];
                        [e setBuffer:w_vec_buf offset:static_cast<NSUInteger>(rb.alpha2_off[pi]) atIndex:1];
                        [e setBuffer:s_res_act.buf offset:0 atIndex:2];
                        [e setBytes:&sa length:sizeof(sa) atIndex:3];
                        dispatch_2d(e, pso_snake, static_cast<uint32_t>(h1.T),
                                    static_cast<uint32_t>(h1.C));
                    }
                    GpuTensor act2{s_res_act.buf, h1.C, h1.T, h1.T, 0};

                    const int64_t left2 = hist.second[pi] - (start[pi + 1] - middle[pi]);
                    const int64_t res_shift = start[pi + 1] - start[pi];
                    GpuTensor res_ref{cur.buf, cur.C, cur.T - res_shift, cur.stride, cur.offset + res_shift};
                    GpuTensor next_t;
                    if (!encode_conv(act2, rb.conv2[pi], 1, 1, left2, 0, c2_buf, &res_ref, next_t)) {
                        return false;
                    }
                    if (next_t.T != res_ref.T) {
                        err = "T2wHiftMetal: residual addition length mismatch";
                        return false;
                    }
                    cur = next_t;
                }
                y_out = cur;
                return true;
            };

            // 1. conv_pre (FP32)
            GpuTensor mel_t{s_mel.buf, kMelChannels, mel_frames, mel_frames, 0};
            GpuTensor x_t;
            if (!encode_conv(mel_t, conv_pre, 1, 1, 0, final ? 4 : 0, s_x.buf, nullptr, x_t)) {
                flush_enc();
                return false;
            }

            // 2. Three upsampling + source-fusion + 3-branch MRF stages (FP16 weights, FP32 activations)
            int64_t prev_start = prev_start_in;
            for (int i = 0; i < kScales; ++i) {
                const auto& sc = scales[static_cast<size_t>(i)];
                const auto& st = starts[static_cast<size_t>(i)];

                const int64_t up_in_t = x_t.T * static_cast<int64_t>(sc.rate);
                {
                    id<MTLComputeCommandEncoder> e = ensure_enc();
                    HiftLreluUpArgs ua{
                        static_cast<uint32_t>(sc.c_in),
                        static_cast<uint32_t>(x_t.T),
                        static_cast<uint32_t>(x_t.stride),
                        static_cast<uint32_t>(sc.rate),
                        lrelu_slope,
                    };
                    [e setComputePipelineState:pso_lrelu_up];
                    [e setBuffer:x_t.buf offset:0 atIndex:0];
                    [e setBuffer:s_up.buf offset:0 atIndex:1];
                    [e setBytes:&ua length:sizeof(ua) atIndex:2];
                    dispatch_2d(e, pso_lrelu_up, static_cast<uint32_t>(up_in_t),
                                static_cast<uint32_t>(sc.c_in));
                }
                GpuTensor up_in{s_up.buf, sc.c_in, up_in_t, up_in_t, 0};

                GpuTensor x_main;
                if (!encode_conv(up_in, sc.up, 1, 1, sc.up.k - 1, 0, s_x.buf, nullptr, x_main)) {
                    flush_enc();
                    return false;
                }
                if (i + 1 == kScales) {
                    id<MTLComputeCommandEncoder> e = ensure_enc();
                    HiftReflectArgs ra{
                        static_cast<uint32_t>(sc.c_out),
                        static_cast<uint32_t>(x_main.T),
                        static_cast<uint32_t>(x_main.stride),
                    };
                    [e setComputePipelineState:pso_reflect];
                    [e setBuffer:x_main.buf offset:0 atIndex:0];
                    [e setBuffer:s_up.buf offset:0 atIndex:1];
                    [e setBytes:&ra length:sizeof(ra) atIndex:2];
                    dispatch_2d(e, pso_reflect, static_cast<uint32_t>(x_main.T + 1),
                                static_cast<uint32_t>(sc.c_out));
                    x_main = {s_up.buf, sc.c_out, x_main.T + 1, x_main.T + 1, 0};
                }

                const int64_t spec_off = st.source * static_cast<int64_t>(sc.stride);
                GpuTensor spec_slice{s_spec.buf, kSpecChannels, T_spec - spec_off, T_spec, spec_off};
                GpuTensor sd_t;
                if (!encode_conv(spec_slice, sc.source_down, sc.stride, 1, sc.stride - 1, 0,
                                 s_src_down.buf, nullptr, sd_t)) {
                    flush_enc();
                    return false;
                }

                GpuTensor sr_t;
                if (!encode_residual(sd_t, sc.source_resblock, sc.source_hist,
                                     st.input - st.source, s_src_res.buf, sr_t)) {
                    flush_enc();
                    return false;
                }

                const int64_t x_shift = st.input - prev_start * static_cast<int64_t>(sc.rate);
                if (x_shift < 0 || x_main.T - x_shift != sr_t.T) {
                    flush_enc();
                    err = "T2wHiftMetal: decoder stage main/source length mismatch";
                    return false;
                }
                {
                    id<MTLComputeCommandEncoder> e = ensure_enc();
                    HiftBiasResArgs ma{
                        static_cast<uint32_t>(sc.c_out),
                        static_cast<uint32_t>(sr_t.T),
                        static_cast<uint32_t>(sr_t.stride),
                        static_cast<uint32_t>(x_main.stride),
                        static_cast<uint32_t>(x_shift),
                        0u,
                        1u,
                    };
                    [e setComputePipelineState:pso_bias_res];
                    [e setBuffer:sr_t.buf offset:0 atIndex:0];
                    [e setBuffer:w_vec_buf offset:0 atIndex:1];
                    [e setBuffer:x_main.buf offset:0 atIndex:2];
                    [e setBytes:&ma length:sizeof(ma) atIndex:3];
                    dispatch_2d(e, pso_bias_res, static_cast<uint32_t>(sr_t.T),
                                static_cast<uint32_t>(sc.c_out));
                }

                const int64_t branch_skip = st.output - st.input;
                std::array<GpuTensor, kBranches> b_out;
                for (int j = 0; j < kBranches; ++j) {
                    const size_t bi = static_cast<size_t>(j);
                    if (!encode_residual(sr_t, sc.resblocks[bi], sc.branch_hist[bi],
                                         branch_skip, s_b[bi].buf, b_out[bi])) {
                        flush_enc();
                        return false;
                    }
                    if (j > 0 && (b_out[bi].T != b_out[0].T || b_out[bi].stride != b_out[0].stride)) {
                        flush_enc();
                        err = "T2wHiftMetal: decoder resblock branch shape mismatch";
                        return false;
                    }
                }

                {
                    id<MTLComputeCommandEncoder> e = ensure_enc();
                    HiftAvg3Args aa{
                        static_cast<uint32_t>(sc.c_out),
                        static_cast<uint32_t>(b_out[0].T),
                        static_cast<uint32_t>(b_out[0].stride),
                    };
                    [e setComputePipelineState:pso_avg3];
                    [e setBuffer:b_out[0].buf offset:0 atIndex:0];
                    [e setBuffer:b_out[1].buf offset:0 atIndex:1];
                    [e setBuffer:b_out[2].buf offset:0 atIndex:2];
                    [e setBuffer:s_x.buf offset:0 atIndex:3];
                    [e setBytes:&aa length:sizeof(aa) atIndex:4];
                    dispatch_2d(e, pso_avg3, static_cast<uint32_t>(b_out[0].T),
                                static_cast<uint32_t>(sc.c_out));
                }
                x_t = {s_x.buf, sc.c_out, b_out[0].T, b_out[0].T, 0};
                prev_start = st.output;
            }

            // 3. LeakyReLU(0.01) + conv_post (FP32)
            {
                id<MTLComputeCommandEncoder> e = ensure_enc();
                HiftLreluArgs la{
                    static_cast<uint32_t>(x_t.C),
                    static_cast<uint32_t>(x_t.T),
                    static_cast<uint32_t>(x_t.stride),
                    post_lrelu_slope,
                };
                [e setComputePipelineState:pso_lrelu];
                [e setBuffer:x_t.buf offset:0 atIndex:0];
                [e setBytes:&la length:sizeof(la) atIndex:1];
                dispatch_2d(e, pso_lrelu, static_cast<uint32_t>(x_t.T),
                            static_cast<uint32_t>(x_t.C));
            }
            GpuTensor post_t;
            if (!encode_conv(x_t, conv_post, 1, 1, conv_post.k - 1, 0, s_post.buf, nullptr, post_t)) {
                flush_enc();
                return false;
            }
            flush_enc();

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = std::string("T2wHiftMetal: command buffer error: ") +
                      (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return false;
            }
            if (post_t.T != expected_TT || post_t.T <= 1) {
                err = "T2wHiftMetal: unexpected conv_post output length";
                return false;
            }

            TT_out = post_t.T;
            post_out.resize(static_cast<size_t>(kSpecChannels) * static_cast<size_t>(TT_out));
            const float* src_post = static_cast<const float*>([s_post.buf contents]);
            for (int c = 0; c < kSpecChannels; ++c) {
                std::memcpy(post_out.data() + static_cast<size_t>(c) * static_cast<size_t>(TT_out),
                            src_post + static_cast<size_t>(c) * static_cast<size_t>(post_t.stride),
                            static_cast<size_t>(TT_out) * sizeof(float));
            }
            return true;
        }
    }
};

bool T2wHiftMetalDecoder::metal_available() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil;
    }
}

#else

struct T2wHiftMetalDecoder::Impl {
    bool init(const HiftDecoderWeightsView&, std::string& err) {
        err = "T2wHiftMetal: Metal backend is only available on Apple platforms";
        return false;
    }
    bool run_decoder_block(const float*, int64_t, int64_t, int64_t, bool,
                           const float*, int64_t,
                           const std::array<HiftStageStart, HiftDecoderWeightsView::kScales>&,
                           std::vector<float>&, int64_t&, std::string& err) {
        err = "T2wHiftMetal: Metal backend is only available on Apple platforms";
        return false;
    }
};

bool T2wHiftMetalDecoder::metal_available() {
    return false;
}

#endif  // __APPLE__ && __OBJC__

T2wHiftMetalDecoder::T2wHiftMetalDecoder() = default;
T2wHiftMetalDecoder::~T2wHiftMetalDecoder() = default;

bool T2wHiftMetalDecoder::init(const HiftDecoderWeightsView& weights, std::string& err) {
    err.clear();
    auto next = std::make_unique<Impl>();
    if (!next->init(weights, err)) {
        return false;
    }
    impl_ = std::move(next);
    return true;
}

bool T2wHiftMetalDecoder::run_decoder_block(
    const float* mel_ct,
    int64_t mel_frames,
    int64_t mel_stride,
    int64_t prev_start,
    bool final,
    const float* spectrum_ct,
    int64_t T_spec,
    const std::array<HiftStageStart, HiftDecoderWeightsView::kScales>& starts,
    std::vector<float>& post_out,
    int64_t& TT_out,
    std::string& err) {
    if (!impl_) {
        err = "T2wHiftMetal: decoder not initialized";
        return false;
    }
    return impl_->run_decoder_block(mel_ct, mel_frames, mel_stride, prev_start, final,
                                    spectrum_ct, T_spec, starts, post_out, TT_out, err);
}

}  // namespace strata_omni
