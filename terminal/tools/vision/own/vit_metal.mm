// tools/vision/own/vit_metal.mm - see vit_gpu.h: the vision towers on a Mac's GPU (Metal), the Qwen family's, Gemma 4's and MiniCPM-V 4.7's: the
// counterpart of vit_gpu.cu (CUDA / HIP) and vit_sycl.cpp (Intel, Qwen only).  The same host flow and the same numbers: weights stay as the file
// stores them (BF16 or F16; F32 matrices become BF16, Q8_0 becomes F16), float32 activations, each matrix product with a 16-bit input of the
// weight's type and float32 accumulation, q / k / v in F16 (Gemma 4: q and k float32 where the float32 tensor-op product passes its check), the
// scores in F16 (Gemma 4 and MiniCPM-V: float32, the probabilities F16), the same chunk rules.  Its own small Metal host (one device, one queue, shared buffers, one command buffer per layer); the kernels
// (vit_metal.metal, and the tensor-op products in vit_metal_mpp.metal) are embedded in the program and compiled when the reader starts.
//
// The products: the Metal 4 tensor ops (MetalPerformancePrimitives matmul2d) where they compile and a self-test against the plain simdgroup kernel
// passes, decided per product at load and logged once; else the plain kernel.  STRATA_VIT_NO_MPP=1 (a diagnostic) asks for the plain kernel everywhere.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include "vit_f16.h"
#include "vit_gpu.h"
#include "vit_metal_compat.h"
#include "vit_metal_src.h"     // generated at build time: kVitMetalSrc, kVitMetalMppSrc, kVitMetalA10FastSrc

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include <fcntl.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace strata_vit {

namespace {

// K_HF: a BF16 matrix held as F16 with its inputs written as F16 (clamped to +-65,504), the default for BF16 matrices as on CUDA / HIP (vit_gpu.cu, 11-14):
// BF16's 7-bit mantissa on the inputs left the Qwen3.8 reader at cosine 0.998058 against the float32 reference on code4217.png (M5 Max, 11-16), F16's 10 bits
// do not.  A matrix with a weight beyond F16's range stays K_BF16.
enum Kind { K_F32 = 0, K_F16 = 1, K_BF16 = 2, K_HF = 3 };

struct DevW {            // a weight matrix [rows = out][cols = in] on the device
    id<MTLBuffer> b = nil;
    size_t off = 0;      // where it starts in b (the mapped mmproj file's buffer: its offset in the file)
    Kind kind = K_BF16;
    int rows = 0, cols = 0;
    bool is_q8 = false;
    int q8_segs = 0;
    size_t q8_off[3] = {0, 0, 0};
    size_t q8_blocks[3] = {0, 0, 0};
};

struct DevLayer {
    id<MTLBuffer> ln1_w = nil, ln1_b = nil, ln2_w = nil, ln2_b = nil, qkv_b = nil, o_b = nil, up_b = nil, down_b = nil;
    DevW qkv, o, up, down;
};

struct GemmaLayer {      // gemma4v: RMS norm weights, the per-head q / k norms, no biases; q, k, v and gate, up as their own matrices
    id<MTLBuffer> ln1 = nil, ln2 = nil, attn_post = nil, ffn_post = nil, q_norm = nil, k_norm = nil;
    DevW q, k, v, o, gate, up, down;
};

// a buffer and a byte offset into it
struct BO {
    id<MTLBuffer> b;
    size_t off;
    BO(id<MTLBuffer> buf, size_t o = 0) : b(buf), off(o) {}
};

// the argument structs of vit_metal.metal (same layout)
struct PatchPostArgs { int32_t G, pw, ph, nbx, D; };
struct NormArgs { int32_t D, kind; float eps; };
struct RopeArgs { int32_t row0, nbx, heads, hd; float theta_scale, qscale; };
struct SoftmaxArgs { int32_t n, ld; };
struct EltArgs { uint64_t n; int32_t kind; int32_t D; };
struct GemmArgs { uint32_t rows, in, out, ldx, ldw, ldy; uint64_t sx, sw, sy; };
struct RmsArgs { int32_t D, kind, has_w; float eps; };
struct GemmaPosArgs { int32_t T, pw, D; };
struct GemmaQkvArgs { int32_t row0, pw, heads, hd; float theta_scale, eps; };
struct GemmaPoolArgs { int32_t pw, pool, ox, t0, D, has_std, kind; float sq, eps; };
struct SoftmaxF32Args { int32_t n, ld_in, ld_out; };
struct MiniPosArgs { int32_t T, pw, ph, D; };
struct MiniQkvArgs { int32_t row0, D; float qscale; };
struct WindowArgs { int32_t pw, heads, hd; };
struct Gather4Args { int32_t gw, D; };
struct InkPosArgs { int32_t G, pw, ph, D; };
struct InkQkvArgs { int32_t row0, pw, heads, hd; float theta_scale, qscale; };
struct MusePosArgs { int32_t G, pw, ph, swap_pos_wh, D; };
struct MuseGatherArgs { int32_t D; };
struct MuseQkvArgs { int32_t row0, heads, hd; float theta_scale, qscale; };
struct MuseShuffleArgs { int32_t pw, K, D, r0, kind; };
struct DequantQ8Args { uint64_t n_blocks; };
struct PatchArgs { int32_t w, h, P, pw, merge2x2, nbx; float mul, add; };
struct ViTFlashArgs { int32_t N, D, H, HD; };

uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
uint16_t host_f32_to_f16(float f) {
    const __fp16 h = (__fp16) f;      // round to nearest even (clang on arm64)
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
// STRATA_VIT_MEM=1 (a diagnostic, stderr only): the process's physical footprint (what the gate reads with `footprint`) at a point of the load
void footprint_note(const char* where) {
    static const bool on = std::getenv("STRATA_VIT_MEM") != nullptr;
    if (!on) return;
    task_vm_info_data_t vi;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vi, &n) == KERN_SUCCESS)
        std::fprintf(stderr, "vit-mem: %-34s footprint %.1f MiB\n", where, (double) vi.phys_footprint / 1048576.0);
}

float host_f16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}

// 1-pass BF16 -> F16 (round-to-nearest-even, 0 ULP vs host_f32_to_f16) with exact bf16_beyond_f16 overflow check.
// Returns false if any element has ((b & 0x7FFF) >= 0x4780), i.e., |v| >= 65536, inf, or NaN.
bool convert_bf16_to_f16_checked(const uint16_t* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint16x8_t v_abs_mask = vdupq_n_u16(0x7FFFu);
    const uint16x8_t v_ov_thresh = vdupq_n_u16(0x4780u);
    uint16x8_t v_any_ov = vdupq_n_u16(0);
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t b = vld1q_u16(src + i);
        v_any_ov = vorrq_u16(v_any_ov, vcgeq_u16(vandq_u16(b, v_abs_mask), v_ov_thresh));
        const uint32x4_t lo_u = vshlq_n_u32(vmovl_u16(vget_low_u16(b)), 16);
        const uint32x4_t hi_u = vshlq_n_u32(vmovl_u16(vget_high_u16(b)), 16);
        const float16x4_t lo_h = vcvt_f16_f32(vreinterpretq_f32_u32(lo_u));
        const float16x4_t hi_h = vcvt_f16_f32(vreinterpretq_f32_u32(hi_u));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo_h, hi_h)));
    }
    if (vmaxvq_u16(v_any_ov) != 0) return false;
#endif
    for (; i < n; ++i) {
        const uint16_t b = src[i];
        if (bf16_beyond_f16(b)) return false;
        const uint32_t u = (uint32_t) b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        dst[i] = host_f32_to_f16(f);
    }
    return true;
}

// 1-pass Q8_0 (34 B/block = 2 B F16 scale + 32 int8 quants) -> F16 directly into destination buffer.
void convert_q8_0_to_f16(const uint8_t* src, uint16_t* dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = src + b * 34;
        uint16_t d16;
        std::memcpy(&d16, bp, 2);
        const float d = host_f16_to_f32(d16);
        uint16_t* out = dst + b * 32;
#if defined(__aarch64__)
        const float32x4_t vd = vdupq_n_f32(d);
        const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 2));
        const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 18));
        const int16x8_t q0_lo = vmovl_s8(vget_low_s8(q0));
        const int16x8_t q0_hi = vmovl_s8(vget_high_s8(q0));
        const int16x8_t q1_lo = vmovl_s8(vget_low_s8(q1));
        const int16x8_t q1_hi = vmovl_s8(vget_high_s8(q1));
        const float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo))), vd));
        const float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo))), vd));
        const float16x4_t h2 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi))), vd));
        const float16x4_t h3 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi))), vd));
        const float16x4_t h4 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo))), vd));
        const float16x4_t h5 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo))), vd));
        const float16x4_t h6 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi))), vd));
        const float16x4_t h7 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi))), vd));
        vst1q_u16(out + 0,  vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(out + 8,  vreinterpretq_u16_f16(vcombine_f16(h2, h3)));
        vst1q_u16(out + 16, vreinterpretq_u16_f16(vcombine_f16(h4, h5)));
        vst1q_u16(out + 24, vreinterpretq_u16_f16(vcombine_f16(h6, h7)));
#else
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        for (int j = 0; j < 32; ++j) out[j] = host_f32_to_f16(d * (float) qs[j]);
#endif
    }
}

uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t fnv1a_64_str(uint64_t h, const char* s) {
    if (s) h = fnv1a_64_update(h, s, std::strlen(s));
    const uint8_t sep = 0xffu;
    return fnv1a_64_update(h, &sep, 1);
}

void vit_mkdir_p(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    size_t i = 0;
    if (path[0] == '/') { cur = "/"; i = 1; }
    while (i < path.size()) {
        const size_t slash = path.find('/', i);
        const size_t end = (slash == std::string::npos) ? path.size() : slash;
        if (end > i) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(path, i, end - i);
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return;
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
}

std::string vit_cache_dir() {
    if (const char* d = std::getenv("STRATA_CACHE_DIR"); d && *d) return std::string(d) + "/vit_metal";
    if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/Library/Caches/polystrata/vit_metal";
    if (const char* t = std::getenv("TMPDIR"); t && *t) return std::string(t) + "/polystrata_vit_metal";
    return "/tmp/polystrata_vit_metal";
}

bool cf_to_int(CFTypeRef ref, int& out) noexcept {
    if (!ref) return false;
    const CFTypeID tid = CFGetTypeID(ref);
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v) && v > 0 && v <= INT_MAX) {
            out = static_cast<int>(v);
            return true;
        }
        return false;
    }
    if (tid == CFDataGetTypeID()) {
        auto data = static_cast<CFDataRef>(ref);
        const CFIndex len = CFDataGetLength(data);
        const UInt8* bytes = CFDataGetBytePtr(data);
        if (!bytes) return false;
        if (len == 4) {
            uint32_t v = 0;
            std::memcpy(&v, bytes, sizeof(v));
            if (v > 0 && v <= static_cast<uint32_t>(INT_MAX)) {
                out = static_cast<int>(v);
                return true;
            }
        } else if (len == 8) {
            uint64_t v = 0;
            std::memcpy(&v, bytes, sizeof(v));
            if (v > 0 && v <= static_cast<uint64_t>(INT_MAX)) {
                out = static_cast<int>(v);
                return true;
            }
        }
    }
    return false;
}

// Query GPU core count from IOKit AGXAccelerator (matches engine/metal/src/poly/hw_topo.cpp);
// fail-closed returning 0 if unavailable or invalid.
int metal_gpu_core_count() noexcept {
    CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
    if (!match) return 0;
    io_iterator_t iter = 0;
#if defined(kIOMainPortDefault)
    const mach_port_t port = kIOMainPortDefault;
#else
    const mach_port_t port = 0;
#endif
    // IOServiceGetMatchingServices always consumes one reference to `match`.
    if (IOServiceGetMatchingServices(port, match, &iter) != KERN_SUCCESS) return 0;
    int cores = 0;
    for (io_object_t svc = IOIteratorNext(iter); svc != 0; svc = IOIteratorNext(iter)) {
        if (CFTypeRef cc = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) {
            int v = 0;
            if (cf_to_int(cc, v) && v > 0) cores = v;
            CFRelease(cc);
        }
        IOObjectRelease(svc);
        if (cores > 0) break;
    }
    IOObjectRelease(iter);
    return cores;
}

std::string vit_os_build_version() {
    char buf[128] = {};
    size_t len = sizeof(buf) - 1;
    if (::sysctlbyname("kern.osversion", buf, &len, nullptr, 0) == 0 && len > 0) {
        buf[std::min(len, sizeof(buf) - 1)] = '\0';
        return std::string(buf);
    }
    return "unknown";
}

std::string vit_compute_cache_key(id<MTLDevice> dev, bool metal4, bool is_apple10) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_64_str(h, "vit_metal_cache_v1");
    const char* dname = (dev && [dev name]) ? [[dev name] UTF8String] : "unknown";
    h = fnv1a_64_str(h, dname ? dname : "unknown");
    const std::string osver = vit_os_build_version();
    h = fnv1a_64_str(h, osver.c_str());
    if (@available(macOS 15.0, *)) h = fnv1a_64_str(h, "math_safe_15");
    else h = fnv1a_64_str(h, "math_nofast_14");
    h = fnv1a_64_str(h, metal4 ? "m4" : "m3");
    h = fnv1a_64_str(h, is_apple10 ? "a10" : "a9");
    h = fnv1a_64_str(h, kVitMetalSrc);
    h = fnv1a_64_str(h, kVitMetalMppSrc);
    if (is_apple10) {
        h = fnv1a_64_str(h, "vit_a10_fast_v3");
        h = fnv1a_64_str(h, kVitMetalA10FastSrc);
    }
    char hex[24];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) h);
    return std::string(hex);
}

struct SelftestCache {
    bool valid = false;
    bool bf16 = false;
    bool f16 = false;
    bool s_tested = false, s = false;
    bool pv_tested = false, pv = false;
    bool f32_tested = false, f32 = false;
    bool fa_tested = false, fa = false;
    bool fa72_tested = false, fa72 = false;
    bool fa72_v2_tested = false, fa72_v2 = false;
    bool g64x128_tested = false, g64x128 = false;
};

SelftestCache load_selftest_cache(const std::string& path) {
    SelftestCache c;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return c;
    char buf[384];
    const size_t nr = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[nr] = '\0';
    int bf16 = 0, f16 = 0, st = 0, s = 0, pvt = 0, pv = 0, f32t = 0, f32 = 0, fat = 0, fa = 0, fa72t = 0, fa72 = 0;
    int fa72v2t = 0, fa72v2 = 0, g64t = 0, g64 = 0;
    if (std::sscanf(buf,
                    "v2 bf16=%d f16=%d s_t=%d s=%d pv_t=%d pv=%d f32_t=%d f32=%d fa_t=%d fa=%d fa72_t=%d fa72=%d fa72v2_t=%d fa72v2=%d g64x128_t=%d g64x128=%d",
                    &bf16, &f16, &st, &s, &pvt, &pv, &f32t, &f32, &fat, &fa, &fa72t, &fa72,
                    &fa72v2t, &fa72v2, &g64t, &g64) == 16) {
        c.valid = true;
        c.bf16 = bf16 != 0;
        c.f16 = f16 != 0;
        c.s_tested = st != 0;
        c.s = s != 0;
        c.pv_tested = pvt != 0;
        c.pv = pv != 0;
        c.f32_tested = f32t != 0;
        c.f32 = f32 != 0;
        c.fa_tested = fat != 0;
        c.fa = fa != 0;
        c.fa72_tested = fa72t != 0;
        c.fa72 = fa72 != 0;
        c.fa72_v2_tested = fa72v2t != 0;
        c.fa72_v2 = fa72v2 != 0;
        c.g64x128_tested = g64t != 0;
        c.g64x128 = g64 != 0;
    } else if (std::sscanf(buf,
                    "v1 bf16=%d f16=%d s_t=%d s=%d pv_t=%d pv=%d f32_t=%d f32=%d fa_t=%d fa=%d fa72_t=%d fa72=%d",
                    &bf16, &f16, &st, &s, &pvt, &pv, &f32t, &f32, &fat, &fa, &fa72t, &fa72) == 12) {
        c.valid = true;
        c.bf16 = bf16 != 0;
        c.f16 = f16 != 0;
        c.s_tested = st != 0;
        c.s = s != 0;
        c.pv_tested = pvt != 0;
        c.pv = pv != 0;
        c.f32_tested = f32t != 0;
        c.f32 = f32 != 0;
        c.fa_tested = fat != 0;
        c.fa = fa != 0;
        c.fa72_tested = fa72t != 0;
        c.fa72 = fa72 != 0;
    }
    return c;
}

void save_selftest_cache(const std::string& path, const SelftestCache& c) {
    const size_t slash = path.rfind('/');
    if (slash != std::string::npos) vit_mkdir_p(path.substr(0, slash));
    const std::string tmp = path + ".tmp." + std::to_string((long) ::getpid());
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) return;
    int nw = 0;
    if (c.fa72_v2_tested || c.g64x128_tested) {
        nw = std::fprintf(
            f,
            "v2 bf16=%d f16=%d s_t=%d s=%d pv_t=%d pv=%d f32_t=%d f32=%d fa_t=%d fa=%d fa72_t=%d fa72=%d fa72v2_t=%d fa72v2=%d g64x128_t=%d g64x128=%d\n",
            c.bf16 ? 1 : 0, c.f16 ? 1 : 0,
            c.s_tested ? 1 : 0, c.s ? 1 : 0,
            c.pv_tested ? 1 : 0, c.pv ? 1 : 0,
            c.f32_tested ? 1 : 0, c.f32 ? 1 : 0,
            c.fa_tested ? 1 : 0, c.fa ? 1 : 0,
            c.fa72_tested ? 1 : 0, c.fa72 ? 1 : 0,
            c.fa72_v2_tested ? 1 : 0, c.fa72_v2 ? 1 : 0,
            c.g64x128_tested ? 1 : 0, c.g64x128 ? 1 : 0);
    } else {
        nw = std::fprintf(
            f,
            "v1 bf16=%d f16=%d s_t=%d s=%d pv_t=%d pv=%d f32_t=%d f32=%d fa_t=%d fa=%d fa72_t=%d fa72=%d\n",
            c.bf16 ? 1 : 0, c.f16 ? 1 : 0,
            c.s_tested ? 1 : 0, c.s ? 1 : 0,
            c.pv_tested ? 1 : 0, c.pv ? 1 : 0,
            c.f32_tested ? 1 : 0, c.f32 ? 1 : 0,
            c.fa_tested ? 1 : 0, c.fa ? 1 : 0,
            c.fa72_tested ? 1 : 0, c.fa72 ? 1 : 0);
    }
    const int closed = std::fclose(f);
    if (nw <= 0 || closed != 0 || ::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
    }
}

id<MTLLibrary> compile_metal_lib(id<MTLDevice> dev, const char* src, bool use_m4_opts, std::string& err_out) {
    MTLCompileOptions* o = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        o.mathMode = MTLMathModeSafe;
    } else if (!use_m4_opts) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = NO;     // macOS before 15: the only switch there (fast maths is the default)
#pragma clang diagnostic pop
    }
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:o error:&e];
    if (!lib) {
        err_out = e ? std::string([[e localizedDescription] UTF8String]) : "unknown";
    }
    return lib;
}

struct ThreadJoiner {
    std::thread& t;
    ~ThreadJoiner() { if (t.joinable()) t.join(); }
};

struct BytesRollback {
    size_t& bytes;
    size_t& work;
    size_t saved_bytes;
    size_t saved_work;
    BytesRollback(size_t& b, size_t& w) : bytes(b), work(w), saved_bytes(b), saved_work(w) {}
    ~BytesRollback() { bytes = saved_bytes; work = saved_work; }
};

}  // namespace

struct VitGpuImpl {
    VitGeometry g;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, lib_mpp = nil;
    id<MTLBinaryArchive> bin_arc = nil;
    std::string bin_arc_path;
    bool bin_arc_loaded = false;
    bool bin_arc_dirty = false;
    bool metal_autotune_off = false;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::string fail;          // the first dispatch problem (a missing pipeline, a group too large for a pipeline): encode reports it
    size_t bytes = 0, work_bytes = 0;

    id<MTLBuffer> patch_w = nil, patch_b = nil, pos = nil, post_w = nil, post_b = nil, mm0_b = nil, mm2_b = nil;
    DevW mm0, mm1, mm2;
    std::vector<DevLayer> layers;
    std::vector<GemmaLayer> glayers;                   // gemma4v
    id<MTLBuffer> std_bias = nil, std_scale = nil;     // gemma4v, when the file has them
    DevW proj;                                         // gemma4v: mm.input_projection
    bool gemma() const { return g.projector == "gemma4v"; }
    bool is_qwen() const { return !gemma() && !g.minicpmv() && !g.inkling() && !g.muse_glimmer(); }
    // minicpmv4_7: the layers are `layers` (q, k, v joined into qkv, their biases into qkv_b); wm the window merger's attention (ln1, qkv, o)
    DevLayer wm;
    id<MTLBuffer> ds_ln_w = nil, ds_ln_b = nil, ds_up_b = nil, ds_down_b = nil, mmn_w = nil, mmn_b = nil, mm_up_b = nil, mm_down_b = nil;
    DevW ds_up, ds_down, mm_up, mm_down;
    // inkling2v: layers in `layers`, layer scales in ls1/ls2, CLS token row and pre-norm
    id<MTLBuffer> cls = nil, pre_w = nil, pre_b = nil;
    std::vector<id<MTLBuffer>> ls1, ls2;
    // the attention's scores in float32 and its probabilities in F16 (d_P): Gemma 4 (unscaled, large scores) and MiniCPM-V (as vit_gpu.cu); the Qwen
    // tower keeps F16 scores
    bool f32_scores() const { return gemma() || g.minicpmv(); }

    // the product kernels chosen at load (the self-test): tensor op or plain, per product
    bool mpp_bf16 = false, mpp_f16 = false, mpp_s = false, mpp_pv = false, mpp_f32 = false, mpp_fa = false, mpp_fa72 = false, mpp_fa72_v2 = false, mpp_gemm_64x128 = false, mpp_dq_q8_t4 = false, compact_q8_active = false, mma_fa = false, use_fa = false;

    int cap_patches = 0;
    // work buffers (as vit_gpu.cu): d_x residual [N][D]; d_ctx context [N][D] (also the patch matrix, and the projector's output at the end); d_y one
    // chunk's product; d_a a chunk's 16-bit GEMM input; d_f16 the activated FFN / merger hidden of a chunk; q, k, v [N][D] F16; d_S the scores of a chunk
    id<MTLBuffer> d_x = nil, d_ctx = nil, d_y = nil, d_a = nil, d_f16 = nil, d_q16 = nil, d_k16 = nil, d_v16 = nil, d_S = nil, d_P = nil;
    id<MTLBuffer> d_qf = nil, d_kf = nil;     // gemma_qk32: q and k float32 [N][D]
    id<MTLBuffer> d_perm = nil, d_inv_perm = nil, d_pos_w = nil, d_pos_h = nil;   // muse-glimmer window perm & RoPE coords
    bool gemma_qk32 = false;                  // Gemma 4 with the float32 tensor-op product: q and k float32 for its unscaled scores
    size_t sp_elems = 0, y_elems = 0, f16_elems = 0;     // the scores of a chunk, the floats d_y holds, the 16-bit values d_f16 holds
    int kRows = 4096;
    // scores per attention chunk, 32M (64 MB of F16).  With 8M a 2,256-token picture (9,024 patches) ran 58 queries a chunk and its P V products 32 groups
    // on the GPU: Qwen3.6 on the M5 Ultra 972 ms at 8M, 808 at 32M, 778 at 64M, 856 at 256M (1,900 tokens: 711, 585, 590, 594; 1,024 tokens 154, 140)
    size_t kScoreElems = (size_t) 32 << 20;
    size_t kScoreElemsLarge = (size_t) 256 << 20;    // above 16,384 patches (512 MB of F16; the SYCL tower's choice; vit_gpu.cu takes 512M on CUDA / HIP)
    // Gemma 4's float32 scores: 64M (256 MB of scores, 128 MB of F16 probabilities).  A chunk of P V products is the queries of the chunk by a head's
    // width (72), so a small chunk leaves the GPU idle; each 16M more is 96 MB more of the reader's peak.  Exact.png (8,928 patches) on the M5 Ultra, the
    // whole picture / peak footprint: 32M 1,004 ms / 0.79 GiB, 48M 944 / 0.90, 64M 920 / 0.98, 128M 880 / 1.37; poly.10's reader 965 ms / 1.80 GiB.
    // 64M keeps a few per cent of speed over poly.10's reader (48M is the smallest chunk still faster) at about half its memory.
    // MiniCPM-V reads a tile of about a slice (1,024 patches, 17M scores) at a time: the 32M chunk of the F16 scores holds it.
    size_t kScoreElemsF32 = (size_t) 64 << 20;
    bool scores_env = false;
    int n_pad = 0, q_align = 0;
    int pad_for(size_t n) const { return n_pad ? n_pad : n > 16384 ? 64 : 8; }
    int align_for(size_t n) const { return q_align ? q_align : n > 16384 ? 64 : 1; }
    size_t padded(size_t n) const { const size_t p = (size_t) pad_for(n); return (n + p - 1) / p * p; }
    bool round_out = false;
    // BF16 matrices: BF16_TO_F16 (K_HF) by default; STRATA_VIT_BF16_AS_F16=0 (a diagnostic) keeps them BF16 as stored.  The BF16-rounded kind (1) of the
    // CUDA / HIP tower has no Metal kernel: 1 reads as 0 here.
    int bf16_mode = BF16_TO_F16;
    bool q8_expand = false;           // STRATA_VIT_Q8_EXPAND=1: opt out of compact Q8_0 weight storage
    id<MTLBuffer> d_q8_f16 = nil;     // shared F16 dequant scratch for compact Q8_0 weight matrices
    size_t q8_scratch_elems = 0;

    // the mmproj file mapped read-only and wrapped as one no-copy buffer: an F16 or compact Q8_0 matrix is read where it lies in the file.
    // Its pages are the file's, which macOS can drop and read again, not memory of the process; the Metal buffer's deallocator unmaps the
    // mapping strictly after the very last ARC strong reference (including any DevW::b holding d_file) is released.
    id<MTLBuffer> d_file = nil;
    uint64_t file_data = 0;      // the file offset of its tensor data
    void map_file(const Gguf& gg) {
        const int fd = ::open(gg.path().c_str(), O_RDONLY);
        if (fd < 0) return;
        const size_t page = (size_t) getpagesize();
        const size_t len = ((size_t) gg.file_size() + page - 1) / page * page;
        void* p = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return;
        d_file = [dev newBufferWithBytesNoCopy:p
                                        length:len
                                       options:MTLResourceStorageModeShared
                                   deallocator:^(void* ptr, NSUInteger length) {
                                       munmap(ptr, length);
                                   }];
        if (!d_file) { munmap(p, len); return; }   // copies then, as before
        file_data = gg.data_start();
    }
    void open_binary_archive(const std::string& dir, const std::string& key) {
        if (@available(macOS 11.0, *)) {
            bin_arc_path = dir + "/" + key + ".mtlarc";
            bin_arc = nil;
            bin_arc_loaded = false;
            bin_arc_dirty = false;
            if (::access(bin_arc_path.c_str(), R_OK) == 0) {
                MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
                ad.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bin_arc_path.c_str()]];
                NSError* ae = nil;
                bin_arc = [dev newBinaryArchiveWithDescriptor:ad error:&ae];
                if (bin_arc) bin_arc_loaded = true;
            }
            if (!bin_arc) {
                MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
                ad.url = nil;
                NSError* ae = nil;
                bin_arc = [dev newBinaryArchiveWithDescriptor:ad error:&ae];
                bin_arc_loaded = false;
            }
        }
    }
    void save_binary_archive() {
        if (!bin_arc || !bin_arc_dirty || bin_arc_path.empty()) return;
        if (@available(macOS 11.0, *)) {
            const size_t slash = bin_arc_path.rfind('/');
            if (slash != std::string::npos) vit_mkdir_p(bin_arc_path.substr(0, slash));
            const std::string tmp = bin_arc_path + ".tmp." + std::to_string((long) ::getpid());
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp.c_str()]];
            NSError* e = nil;
            if ([bin_arc serializeToURL:url error:&e]) {
                if (::rename(tmp.c_str(), bin_arc_path.c_str()) != 0) {
                    ::unlink(tmp.c_str());
                } else {
                    bin_arc_dirty = false;
                    bin_arc_loaded = true;
                }
            } else {
                ::unlink(tmp.c_str());
            }
        }
    }
    ~VitGpuImpl() {
        finish();
        save_binary_archive();
        bin_arc = nil;
        d_file = nil;
    }

    id<MTLBuffer> buf(size_t n_bytes, bool weight, std::string& err) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n_bytes, 16) options:MTLResourceStorageModeShared];
        if (!b) { err = "GPU memory: no buffer of " + std::to_string(n_bytes) + " bytes"; return nil; }
        bytes += n_bytes;
        if (!weight) work_bytes += n_bytes;
        return b;
    }
    id<MTLBuffer> buf_from(const void* src, size_t n_bytes, std::string& err) {
        id<MTLBuffer> b = buf(n_bytes, true, err);
        if (b) std::memcpy([b contents], src, n_bytes);
        return b;
    }
    // vectors one after the other in one buffer (MiniCPM-V's q, k, v biases: one bias of the joined product)
    bool upload_f32(__strong id<MTLBuffer>& dst, const Gguf& gg, const std::vector<std::string>& names, std::string& err) {
        std::vector<const GgufTensorInfo*> ts;
        size_t n = 0;
        for (const std::string& name : names) {
            const GgufTensorInfo* t = gg.tensor(name);
            if (!t) { err = "the mmproj file lacks the tensor " + name; return false; }
            ts.push_back(t);
            n += (size_t) t->nelem();
        }
        dst = buf(n * 4, true, err);     // read in the buffer itself (as upload_matrix)
        if (!dst) return false;
        float* h = (float*) [dst contents];
        for (const GgufTensorInfo* t : ts) {
            if (!gg.read_f32(*t, h, err)) return false;
            h += t->nelem();
        }
        return true;
    }
    bool upload_f32(__strong id<MTLBuffer>& dst, const Gguf& gg, const std::string& name, std::string& err) {
        return upload_f32(dst, gg, std::vector<std::string>{name}, err);
    }
    bool upload_matrix(DevW& w, const Gguf& gg, const std::string& name, std::string& err) {
        return upload_matrix(w, gg, std::vector<std::string>{name}, err);
    }
    // matrices of one width, their rows one after the other in one matrix (MiniCPM-V's q, k, v: one product).  Their types may
    // differ (#154: a Q4_0 mmproj made by hand had v in another type than q): a mix goes through float32 like a quantized matrix.
    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector<std::string>& names, std::string& err) {
        std::vector<const GgufTensorInfo*> ts;
        bool same = true, wide = false;   // wide: a matrix in F32 or BF16, whose range F16 may not hold
        bool all_q8_0 = true;
        for (const std::string& name : names) {
            const GgufTensorInfo* t = gg.tensor(name);
            if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + name; return false; }
            if (!ts.empty() && t->ne[0] != ts[0]->ne[0]) { err = "the matrices " + names[0] + " and " + name + " differ in width"; return false; }
            same = same && (ts.empty() || t->type == ts[0]->type);
            wide = wide || t->type == GT_F32 || t->type == GT_BF16;
            all_q8_0 = all_q8_0 && t->type == GT_Q8_0 && (t->nelem() % 32 == 0) &&
                       t->nbytes == (uint64_t) (t->nelem() / 32) * 34ULL;
            ts.push_back(t);
        }
        const GgufTensorInfo* t = ts[0];
        w.cols = (int) t->ne[0];
        w.rows = 0;
        w.off = 0;
        w.is_q8 = false;
        w.q8_segs = 0;
        size_t n = 0;
        for (const GgufTensorInfo* ti : ts) { w.rows += (int) ti->ne[1]; n += (size_t) ti->nelem(); }
        if (all_q8_0 && !q8_expand && (w.cols % 32 == 0)) {
            w.kind = K_F16;
            w.is_q8 = true;
            if (n > q8_scratch_elems) q8_scratch_elems = n;
            if (d_file && ts.size() <= 3) {
                w.b = d_file;
                w.off = 0;
                w.q8_segs = (int) ts.size();
                for (size_t i = 0; i < ts.size(); ++i) {
                    w.q8_off[i] = (size_t) (file_data + ts[i]->offset);
                    w.q8_blocks[i] = (size_t) (ts[i]->nelem() / 32);
                }
                return true;
            }
            size_t total_q8_bytes = 0;
            for (const GgufTensorInfo* ti : ts) total_q8_bytes += (size_t) ti->nbytes;
            w.b = buf(total_q8_bytes, true, err);
            if (!w.b) return false;
            uint8_t* dst_u8 = (uint8_t*) [w.b contents];
            size_t at = 0;
            for (const GgufTensorInfo* ti : ts) {
                if (!gg.read_raw(*ti, dst_u8 + at, err)) return false;
                at += (size_t) ti->nbytes;
            }
            w.off = 0;
            w.q8_segs = 1;
            w.q8_off[0] = 0;
            w.q8_blocks[0] = n / 32;
            return true;
        }
        if (d_file && ts.size() == 1 && t->type == GT_F16) {     // read in place, in the mapped file
            w.kind = K_F16;
            w.b = d_file;
            w.off = (size_t) (file_data + t->offset);
            return true;
        }
        // written in the buffer itself: a staging copy kept a large matrix's size twice in the footprint (MiniCPM-V's 151 MB merger matrix)
        w.b = buf(n * 2, true, err);
        if (!w.b) return false;
        uint16_t* raw = (uint16_t*) [w.b contents];
        if (same && (t->type == GT_F16 || t->type == GT_BF16)) {   // as stored; a BF16 matrix as F16 (K_HF) unless a weight is beyond F16's range
            size_t at = 0;
            for (const GgufTensorInfo* ti : ts) {
                if (!gg.read_raw(*ti, raw + at, err)) return false;
                at += (size_t) ti->nelem();
            }
            w.kind = t->type == GT_F16 ? K_F16 : K_BF16;
            if (w.kind == K_BF16 && bf16_mode == BF16_TO_F16 && bf16_matrix_fits_f16(bf16_count_beyond_f16(raw, (long long) n))) {
                w.kind = K_HF;
                for (size_t i = 0; i < n; ++i) {           // BF16 -> float32 (exact) -> F16, round to nearest even
                    const uint32_t u = (uint32_t) raw[i] << 16;
                    float f;
                    std::memcpy(&f, &u, 4);
                    raw[i] = host_f32_to_f16(f);
                }
            }
        } else {                                                // F32 -> BF16, quantized -> F16; a mix with F32 or BF16 -> BF16
            std::vector<float> f(n);
            size_t at = 0;
            for (const GgufTensorInfo* ti : ts) {
                if (!gg.read_f32(*ti, f.data() + at, err)) return false;
                at += (size_t) ti->nelem();
            }
            w.kind = wide ? K_BF16 : K_F16;
            for (size_t i = 0; i < n; ++i) raw[i] = wide ? host_f32_to_bf16(f[i]) : host_f32_to_f16(f[i]);
        }
        return true;
    }

    // ---- dispatching ----
    id<MTLComputePipelineState> pipe(const std::string& fn) {
        auto it = pipes.find(fn);
        if (it != pipes.end()) return it->second;
        id<MTLLibrary> L = fn.rfind("vm_", 0) == 0 ? lib_mpp : lib;
        id<MTLFunction> f = L ? [L newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()]] : nil;
        if (!f) { pipes[fn] = nil; return nil; }
        NSError* e = nil;
        id<MTLComputePipelineState> p = nil;
        if (bin_arc) {
            if (@available(macOS 11.0, *)) {
                MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
                pd.computeFunction = f;
                pd.binaryArchives = @[bin_arc];
                if (bin_arc_loaded) {
                    p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e];
                }
                if (!p) {
                    e = nil;
                    p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&e];
                    if (p) {
                        NSError* ae = nil;
                        if ([bin_arc addComputePipelineFunctionsWithDescriptor:pd error:&ae]) {
                            bin_arc_dirty = true;
                        }
                    }
                }
            }
        }
        if (!p) {
            e = nil;
            p = [dev newComputePipelineStateWithFunction:f error:&e];
        }
        pipes[fn] = p;
        return p;
    }
    id<MTLComputeCommandEncoder> encoder() {
        if (!cb) cb = [queue commandBuffer];
        if (!enc) enc = [cb computeCommandEncoder];      // serial dispatch: each dispatch sees the previous one's writes
        return enc;
    }
    void go(const std::string& fn, std::initializer_list<BO> bufs, const void* args, size_t args_bytes, MTLSize grid, NSUInteger threads) {
        if (!fail.empty()) return;
        if (grid.width == 0 || grid.height == 0 || grid.depth == 0) return;
        id<MTLComputePipelineState> p = pipe(fn);
        if (!p) { fail = "no pipeline " + fn; return; }
        // a group larger than the pipeline allows is NOT run by Metal, and no error is raised (the engine's #2323): so check every dispatch
        if ([p maxTotalThreadsPerThreadgroup] < threads) {
            fail = fn + " needs " + std::to_string(threads) + " threads a group, this GPU allows " + std::to_string((size_t) [p maxTotalThreadsPerThreadgroup]);
            return;
        }
        id<MTLComputeCommandEncoder> e = encoder();
        [e setComputePipelineState:p];
        NSUInteger i = 0;
        for (const BO& b : bufs) [e setBuffer:b.b offset:b.off atIndex:i++];
        [e setBytes:args length:args_bytes atIndex:15];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        // STRATA_VIT_MEM=1: the footprint after the first run of each kernel (the GPU waited for), to see which one takes memory on first use
        static const bool mem = std::getenv("STRATA_VIT_MEM") != nullptr;
        if (mem && seen.insert(fn).second) {
            (void) finish();
            footprint_note(("first run of " + fn).c_str());
        }
    }
    std::set<std::string> seen;
    // commit what is encoded as its own command buffer, without waiting (one per layer: no long-running buffer)
    void split() {
        if (enc) { [enc endEncoding]; enc = nil; }
        if (cb) { [cb commit]; last = cb; cb = nil; }
    }
    id<MTLCommandBuffer> last = nil;
    // commit and wait for everything encoded so far; false (with the reason) on a GPU error
    bool finish(std::string* err = nullptr) {
        split();
        if (last) {
            [last waitUntilCompleted];
            const bool ok = [last status] == MTLCommandBufferStatusCompleted;
            if (!ok && err) {
                NSError* e = [last error];
                *err = std::string("the GPU work failed: ") + (e ? [[e localizedDescription] UTF8String] : "unknown");
            }
            last = nil;
            return ok;
        }
        return true;
    }

    // Y[z][rows][out] = X[z][rows][in] * W[z](out, in), float32 accumulation; `wn`: W is [in][out]; the product's kernel by name (plain) or tensor op
    void gemm(const char* plain, const char* mpp, BO X, BO W, BO Y, int rows, int in, int out, int ldx, int ldw, int ldy, size_t sx, size_t sw, size_t sy,
              int batch, int tm = 64, int tn = 64) {
        const GemmArgs a{(uint32_t) rows, (uint32_t) in, (uint32_t) out, (uint32_t) ldx, (uint32_t) ldw, (uint32_t) ldy, sx, sw, sy};
        const bool use = mpp != nullptr;
        const int TM = use ? tm : 64;
        const int TN = use ? tn : 64;
        go(use ? mpp : plain, {X, W, Y}, &a, sizeof a, MTLSizeMake((out + TN - 1) / TN, (rows + TM - 1) / TM, batch), 128);
    }
    // y[M][w.rows] (float32) = A[M][K] (w's kind) * w^T
    void wgemm(const DevW& w, BO A, int M, BO y) {
        BO wb(w.b, w.off);
        if (w.is_q8) {
            size_t dst_blk = 0;
            for (int s = 0; s < w.q8_segs; ++s) {
                const uint64_t nb = (uint64_t) w.q8_blocks[s];
                if (nb == 0) continue;
                const DequantQ8Args da{nb};
                // Guard nb < 0x3FFFFFC0ULL so ceil(nb * 4 / 256) * 256 never overflows uint32 gid.
                if (mpp_dq_q8_t4 && nb < 0x3FFFFFC0ULL) {
                    const NSUInteger groups = (NSUInteger) ((nb * 4ULL + 255ULL) / 256ULL);
                    go("vm_dequant_q8_0_f16_t4",
                       {BO(w.b, w.q8_off[s]), BO(d_q8_f16, dst_blk * 32ULL * 2ULL)},
                       &da, sizeof da, MTLSizeMake(groups, 1, 1), 256);
                } else {
                    const NSUInteger groups = (NSUInteger) std::min<uint64_t>((nb + 7ULL) / 8ULL, 65535ULL);
                    go("vk_dequant_q8_0_f16",
                       {BO(w.b, w.q8_off[s]), BO(d_q8_f16, dst_blk * 32ULL * 2ULL)},
                       &da, sizeof da, MTLSizeMake(groups, 1, 1), 256);
                }
                dst_blk += (size_t) nb;
            }
            wb = BO(d_q8_f16, 0);
        }
        const bool f16 = w.kind == K_F16 || w.kind == K_HF;     // K_HF: F16 weights and F16 inputs, the F16 products
        const char* plain = f16 ? "vk_gemm_f16" : "vk_gemm_bf16";
        const char* mpp = nullptr;
        int tm = M >= 128 ? 128 : 64;
        int tn = 64;
        if (f16 && mpp_f16) {
            if (mpp_gemm_64x128 && !metal_autotune_off && is_qwen() && M >= 64) {
                mpp = "vm_gemm_f16_64x128";
                tm = 64;
                tn = 128;
            } else {
                mpp = M >= 128 ? "vm_gemm_f16_128" : "vm_gemm_f16_64";
            }
        }
        if (w.kind == K_BF16 && mpp_bf16) mpp = M >= 128 ? "vm_gemm_bf16_128" : "vm_gemm_bf16_64";
        gemm(plain, mpp, A, wb, y, M, w.cols, w.rows, w.cols, w.cols, w.rows, 0, 0, 0, 1, tm, tn);
        if (round_out) {
            const EltArgs e{(uint64_t) M * w.rows, (int32_t) w.kind, 0};     // (K_HF rounds to BF16 here, as vit_gpu.cu's k_round does)
            go("vk_round", {y}, &e, sizeof e, MTLSizeMake(blocks_for(e.n), 1, 1), 256);
        }
    }
    static NSUInteger blocks_for(size_t n, int per = 256) { return (NSUInteger) std::min<size_t>((n + per - 1) / per, 65535); }
    static int split_every_for(int N) {
        if (const char* e = std::getenv("STRATA_VIT_SPLIT_LAYERS")) {
            const int v = std::atoi(e);
            return v >= 0 ? v : 0;
        }
        return N > 8192 ? 8 : 0;
    }
    void patch_gemm(int N, int K0, int D, BO dst) {
        if (mpp_f32) {
            gemm("vk_gemm_f32_tiled", "vm_gemm_f32_64", BO(d_ctx), BO(patch_w), dst, N, K0, D, K0, K0, D, 0, 0, 0, 1, 64);
        } else {
            const GemmArgs a{(uint32_t) N, (uint32_t) K0, (uint32_t) D, (uint32_t) K0, (uint32_t) K0, (uint32_t) D, 0, 0, 0};
            go("vk_gemm_f32_tiled", {BO(d_ctx), BO(patch_w), dst}, &a, sizeof a, MTLSizeMake((D + 31) / 32, (N + 31) / 32, 1), 256);
        }
    }

    bool size_buffers(int patches, std::string& err) {
        if (patches <= cap_patches) return true;
        if (!finish(&err)) return false;
        bytes -= work_bytes;
        work_bytes = 0;
        d_x = d_ctx = d_y = d_a = d_f16 = d_q16 = d_k16 = d_v16 = d_S = d_P = d_qf = d_kf = nil;
        d_perm = d_inv_perm = d_pos_w = d_pos_h = nil;
        const size_t N = (size_t) patches, D = (size_t) g.width, F = (size_t) std::max({g.ffn, g.merger_hidden, g.mm1_hidden});
        const size_t K0 = (size_t) 3 * g.patch * g.patch;
        const size_t K2 = (size_t) std::max(1, g.merge * g.merge);
        const size_t M_max = (N + K2 - 1) / K2;
        const size_t Np = padded(N);
        const size_t budget = scores_env ? kScoreElems : gemma() ? kScoreElemsF32 : N > 16384 ? kScoreElemsLarge : kScoreElems;
        sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(budget, (size_t) g.heads * Np * 64));
        const size_t R = std::min<size_t>(N, (size_t) kRows);
        const size_t x_elems = std::max(N * D, M_max * (size_t) g.out_dim);
        const size_t ctx_elems = std::max({N * D, N * K0, M_max * (size_t) g.out_dim});
        const size_t a_elems = std::max(R * D, (size_t) g.merger_in);
        y_elems = std::max(R * std::max<size_t>(3 * D, gemma() ? 2 * F : F), N * K0);   // d_y holds img.chw for GPU vk_patches
        f16_elems = R * F;
        d_x = buf(x_elems * 4, false, err);
        d_ctx = d_x ? buf(ctx_elems * 4, false, err) : nil;
        d_y = d_ctx ? buf(y_elems * 4, false, err) : nil;
        d_a = d_y ? buf(a_elems * 2, false, err) : nil;
        d_f16 = d_a ? buf(f16_elems * 2, false, err) : nil;
        d_q16 = d_f16 ? buf(N * D * 2, false, err) : nil;
        d_k16 = d_q16 ? buf(N * D * 2, false, err) : nil;
        d_v16 = d_k16 ? buf(N * D * 2, false, err) : nil;
        if (!d_v16) { cap_patches = 0; return false; }
        if (g.muse_glimmer()) {
            d_perm = buf(N * 4, false, err);
            d_inv_perm = d_perm ? buf(N * 4, false, err) : nil;
            d_pos_w = d_inv_perm ? buf(N * 4, false, err) : nil;
            d_pos_h = d_pos_w ? buf(N * 4, false, err) : nil;
            if (!d_pos_h) { cap_patches = 0; return false; }
        }
        // Skip score/probability allocation when FlashAttention handles attention for this tower.
        if (!use_fa || gemma_qk32 || g.head_dim > 128) {
            const size_t sb = f32_scores() ? 4 : 2;
            d_S = buf(sp_elems * sb, false, err);
            if (!d_S && budget != kScoreElems) {      // no room for the large chunk: the default chunk instead, slower, never an error
                err.clear();
                sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
                d_S = buf(sp_elems * sb, false, err);
            }
            if (!d_S) { cap_patches = 0; return false; }
            if (f32_scores()) {
                d_P = buf(sp_elems * 2, false, err);
                if (!d_P) { cap_patches = 0; return false; }
            }
        }
        if (gemma_qk32) {
            d_qf = buf(N * D * 4, false, err);
            d_kf = d_qf ? buf(N * D * 4, false, err) : nil;
            if (!d_kf) { cap_patches = 0; return false; }
        }
        cap_patches = patches;
        return true;
    }

    void attend_fa_range(int offset, int len) {
        const int D = g.width, H = g.heads, HD = g.head_dim;
        const ViTFlashArgs fa{len, D, H, HD};
        const size_t qkv_off = (size_t) offset * (size_t) D * 2;
        const size_t ctx_off = (size_t) offset * (size_t) D * 4;
        if (mpp_fa && HD <= 128) {
            // !gemma(): fa72_v2 pre-scales Q*kLog2E in half, so keep unscaled Gemma Q on FP32-scaled path.
            if (mpp_fa72_v2 && !metal_autotune_off && !gemma() && HD == 72 && (D & 3) == 0 && pipe("vm_flash_attn_72_v2") != nil) {
                go("vm_flash_attn_72_v2", {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
                   MTLSizeMake((len + 63) / 64, H, 1), 128);
                return;
            }
            if (mpp_fa72 && !metal_autotune_off && HD == 72 && (D & 3) == 0 && pipe("vm_flash_attn_72_q64") != nil) {
                go("vm_flash_attn_72_q64", {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
                   MTLSizeMake((len + 63) / 64, H, 1), 128);
                return;
            }
            const char* fn = HD <= 64 ? "vm_flash_attn_64" : "vm_flash_attn_128";
            const NSUInteger th = HD <= 64 ? 128 : 64;
            const int qb = HD <= 64 ? 64 : 16;
            go(fn, {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
               MTLSizeMake((len + qb - 1) / qb, H, 1), th);
        } else if (mma_fa && !metal_autotune_off && HD == 72 && (D & 3) == 0 && pipe("vk_flash_attn_mma_72_kc64") != nil) {
            go("vk_flash_attn_mma_72_kc64", {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
               MTLSizeMake((len + 31) / 32, H, 1), 128);
        } else if (HD <= 80 && pipe("vk_flash_attn_mma_80") != nil) {
            go("vk_flash_attn_mma_80", {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
               MTLSizeMake((len + 31) / 32, H, 1), 128);
        } else if (HD <= 128 && pipe("vk_flash_attn_mma") != nil) {
            go("vk_flash_attn_mma", {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
               MTLSizeMake((len + 31) / 32, H, 1), 128);
        } else {
            go("vk_flash_attn", {BO(d_q16, qkv_off), BO(d_k16, qkv_off), BO(d_v16, qkv_off), BO(d_ctx, ctx_off)}, &fa, sizeof fa,
               MTLSizeMake((len + 7) / 8, H, 1), 256);
        }
    }
    void attend_fa(int n) { attend_fa_range(0, n); }

    void attend_f16_range(int offset, int len) {
        const int D = g.width, H = g.heads, HD = g.head_dim;
        const int Np = (int) padded((size_t) len);
        int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) len, sp_elems / ((size_t) H * Np)));
        const int qa_align = align_for((size_t) len);
        if (qa_align > 1 && QC < len && QC >= qa_align) QC -= QC % qa_align;
        for (int q0 = 0; q0 < len; q0 += QC) {
            const int qc = std::min(QC, len - q0);
            gemm("vk_gemm_s", mpp_s ? "vm_gemm_s" : nullptr,
                 BO(d_q16, (size_t) (offset + q0) * D * 2), BO(d_k16, (size_t) offset * D * 2), BO(d_S),
                 qc, HD, len, D, D, Np, (size_t) HD, (size_t) HD, (size_t) qc * Np, H);
            const SoftmaxArgs sa{len, Np};
            const char* sm = nullptr;
            NSUInteger st = 256;
            if (len <= 128) { sm = "vk_softmax_rows_2"; st = 64; }
            else if (len <= 512) { sm = "vk_softmax_rows_8"; st = 64; }
            else if (len <= 1024) { sm = "vk_softmax_rows_8"; st = 128; }
            else if (len <= 4096) { sm = "vk_softmax_rows_16"; st = 256; }
            else if (len <= 16384) { sm = "vk_softmax_rows_64"; st = 256; }
            if (sm && [pipe(sm) maxTotalThreadsPerThreadgroup] < st) sm = nullptr;
            if (sm) go(sm, {BO(d_S)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), st);
            else go("vk_softmax_rows_long", {BO(d_S)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), 256);
            gemm("vk_gemm_pv", mpp_pv ? "vm_gemm_pv" : nullptr,
                 BO(d_S), BO(d_v16, (size_t) offset * D * 2), BO(d_ctx, (size_t) (offset + q0) * D * 4),
                 qc, len, HD, Np, D, D, (size_t) qc * Np, (size_t) HD, (size_t) HD, H);
        }
    }

    // softmax(q k^T) v of every head over n tokens into d_ctx (float32), q, k, v F16 [n][D] in d_q16, d_k16, d_v16 (any scale already in q): the scores
    // float32 (16-bit inputs, float32 sums), the softmax float32, the probabilities F16 (d_P) for the product with v, float32 sums.  Gemma 4 (no scale:
    // its scores are large and an F16 score loses the softmax's precision) and MiniCPM-V, as vit_gpu.cu's attend() keeps them.
    void attend_f32(int n) {
        const int D = g.width, H = g.heads, HD = g.head_dim, Np = (int) padded((size_t) n);
        int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) n, sp_elems / ((size_t) H * Np)));
        const int qa = align_for((size_t) n);
        if (qa > 1 && QC < n && QC >= qa) QC -= QC % qa;
        for (int q0 = 0; q0 < n; q0 += QC) {
            const int qc = std::min(QC, n - q0);
            if (gemma_qk32)     // q and k float32: the float32 tensor-op product
                gemm("vk_gemm_f32", "vm_gemm_f32_64", BO(d_qf, (size_t) q0 * D * 4), BO(d_kf), BO(d_S), qc, HD, n, D, D, Np, (size_t) HD, (size_t) HD,
                     (size_t) qc * Np, H);
            else
                gemm("vk_gemm_f16", mpp_f16 ? "vm_gemm_f16_64" : nullptr, BO(d_q16, (size_t) q0 * D * 2), BO(d_k16), BO(d_S), qc, HD, n, D, D, Np,
                     (size_t) HD, (size_t) HD, (size_t) qc * Np, H);
            const SoftmaxF32Args sa{n, Np, Np};
            go("vk_softmax_f32_to16", {BO(d_S), BO(d_P)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), 256);
            gemm("vk_gemm_pv", mpp_pv ? "vm_gemm_pv" : nullptr, BO(d_P), BO(d_v16), BO(d_ctx, (size_t) q0 * D * 4), qc, n, HD, Np, D, D, (size_t) qc * Np,
                 (size_t) HD, (size_t) HD, H);
        }
    }

    // Gemma 4's weights (as load() reads the Qwen ones): the patch embedding float32 (no bias), the position tables, the projection, the layers
    bool load_gemma(const Gguf& gg, std::string& err) {
        if (!upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(pos, gg, "v.position_embd.weight", err) ||
            !upload_matrix(proj, gg, "mm.input_projection.weight", err))
            return false;
        if (g.std_norm && (!upload_f32(std_bias, gg, "v.std_bias", err) || !upload_f32(std_scale, gg, "v.std_scale", err))) return false;
        glayers.assign((size_t) g.layers, GemmaLayer{});
        for (int il = 0; il < g.layers; ++il) {
            GemmaLayer& L = glayers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!upload_f32(L.ln1, gg, p + "ln1.weight", err) || !upload_f32(L.ln2, gg, p + "ln2.weight", err) ||
                !upload_f32(L.attn_post, gg, p + "attn_post_norm.weight", err) || !upload_f32(L.ffn_post, gg, p + "ffn_post_norm.weight", err) ||
                !upload_f32(L.q_norm, gg, p + "attn_q_norm.weight", err) || !upload_f32(L.k_norm, gg, p + "attn_k_norm.weight", err) ||
                !upload_matrix(L.q, gg, p + "attn_q.weight", err) || !upload_matrix(L.k, gg, p + "attn_k.weight", err) ||
                !upload_matrix(L.v, gg, p + "attn_v.weight", err) || !upload_matrix(L.o, gg, p + "attn_out.weight", err) ||
                !upload_matrix(L.gate, gg, p + "ffn_gate.weight", err) || !upload_matrix(L.up, gg, p + "ffn_up.weight", err) ||
                !upload_matrix(L.down, gg, p + "ffn_down.weight", err))
                return false;
            // the q, k, v products share one input (the normed row in the kind of the first): the three must be of one kind, and gate and up too
            if (L.q.kind != L.k.kind || L.q.kind != L.v.kind || L.gate.kind != L.up.kind) { err = "a gemma4v layer with matrices of mixed types, which this reader does not read"; return false; }
        }
        return true;
    }

    // Gemma 4's tower, the Metal counterpart of VitCpu::encode_gemma4 (and vit_gpu.cu's encode_gemma4): the pixels as 2 v - 1 in reading order, the x and y
    // position tables, per layer: RMS norm, the q / k / v products, the per-head norms and the rotary (F16), the attention without a scale (attend_f32:
    // float32 scores), the output, its post norm, the residual, the same around a quick-GELU gated FFN; then the average of each pool x pool
    // square times sqrt(width), the standardisation, an RMS norm and the projection.  The grid is reported as one line (nx = rows, ny = 1).
    bool encode_gemma(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
        if (glayers.empty()) { err = "the tower is not loaded"; return false; }
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, K = g.pool, T = g.pos_grid;
        if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) { err = "the picture size is not a multiple of patch * pool"; return false; }
        if (H > 32 || HD > 128 || HD % 4 != 0 || D > 4096) { err = "this tower's heads or width are not handled by the GPU kernels"; return false; }
        const int pw = img.w / P, ph = img.h / P, N = pw * ph;
        if (pw > T || ph > T) { err = "the picture has more patches a side than the position tables"; return false; }
        if (!size_buffers(N, err)) return false;
        fail.clear();
        // STRATA_VIT_PROF=1 (a diagnostic, stderr only, off by default): the time of each stage, the GPU waited for after every stage
        static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        double pt[5] = {0, 0, 0, 0, 0};
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double pmark = prof ? pclock() : 0.0;
        auto stage = [&](int i) {
            if (!prof) return;
            (void) finish();
            const double now = pclock();
            pt[i] += now - pmark;
            pmark = now;
        };
        const int K0 = 3 * P * P;
        {
            std::memcpy([d_y contents], img.chw.data(), img.chw.size() * 4);
            const PatchArgs pa{img.w, img.h, P, pw, 0, 0, 2.0f, -1.0f};
            go("vk_patches", {BO(d_y), BO(d_ctx)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        patch_gemm(N, K0, D, BO(d_x));
        {
            const GemmaPosArgs pa{T, pw, D};
            go("vk_gemma_pos", {BO(d_x), BO(pos)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        stage(0);
        const float eps = g.eps;
        const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
        const int R = kRows;
        const int split_n = split_every_for(N);
        const bool fuse_single = !prof && N <= R;
        for (size_t il = 0; il < glayers.size(); ++il) {
            const GemmaLayer& L = glayers[il];
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rn = std::min(R, N - r0);
                const RmsArgs na{D, (int32_t) L.q.kind, 1, eps};
                if (!(fuse_single && il > 0))
                    go("vk_rms_cast", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln1), BO(d_a)}, &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.q, BO(d_a), rn, BO(d_y));
                wgemm(L.k, BO(d_a), rn, BO(d_y, (size_t) rn * D * 4));
                wgemm(L.v, BO(d_a), rn, BO(d_y, (size_t) 2 * rn * D * 4));
                const GemmaQkvArgs qa{r0, pw, H, HD, theta_scale, eps};
                go(gemma_qk32 ? "vk_gemma_qkv32" : "vk_gemma_qkv", {BO(d_y), BO(d_y, (size_t) rn * D * 4), BO(d_y, (size_t) 2 * rn * D * 4), BO(L.q_norm),
                   BO(L.k_norm), BO(gemma_qk32 ? d_qf : d_q16), BO(gemma_qk32 ? d_kf : d_k16), BO(d_v16)}, &qa, sizeof qa, MTLSizeMake(rn, 1, 1), 256);
            }
            stage(1);
            if (use_fa && !gemma_qk32 && HD <= 128) attend_fa(N);
            else attend_f32(N);      // no scale: q is as the norm and the rotary leave it
            stage(2);
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rn = std::min(R, N - r0);
                const EltArgs ca{(uint64_t) rn * D, (int32_t) L.o.kind, D};
                go("vk_cast", {BO(d_ctx, (size_t) r0 * D * 4), BO(d_a)}, &ca, sizeof ca, MTLSizeMake(VitGpuImpl::blocks_for(ca.n), 1, 1), 256);
                wgemm(L.o, BO(d_a), rn, BO(d_y));
                if (fuse_single) {
                    const RmsArgs fa{D, (int32_t) L.gate.kind, 1, eps};
                    go("vk_rms_add_norm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.attn_post), BO(L.ln2), BO(d_a)}, &fa, sizeof fa, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    const RmsArgs pa{D, 0, 1, eps};
                    go("vk_rms_add", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.attn_post)}, &pa, sizeof pa, MTLSizeMake(rn, 1, 1), 256);
                    const RmsArgs fa{D, (int32_t) L.gate.kind, 1, eps};
                    go("vk_rms_cast", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln2), BO(d_a)}, &fa, sizeof fa, MTLSizeMake(rn, 1, 1), 256);
                }
                wgemm(L.gate, BO(d_a), rn, BO(d_y));
                wgemm(L.up, BO(d_a), rn, BO(d_y, (size_t) rn * F * 4));
                const EltArgs ga{(uint64_t) rn * F, (int32_t) L.down.kind, F};
                go("vk_geglu_quick_cast", {BO(d_y), BO(d_y, (size_t) rn * F * 4), BO(d_f16)}, &ga, sizeof ga, MTLSizeMake(VitGpuImpl::blocks_for(ga.n), 1, 1), 256);
                wgemm(L.down, BO(d_f16), rn, BO(d_y));
                if (fuse_single && il + 1 < glayers.size()) {
                    const GemmaLayer& Ln = glayers[il + 1];
                    const RmsArgs na{D, (int32_t) Ln.q.kind, 1, eps};
                    go("vk_rms_add_norm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.ffn_post), BO(Ln.ln1), BO(d_a)}, &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    const RmsArgs pa{D, 0, 1, eps};
                    go("vk_rms_add", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.ffn_post)}, &pa, sizeof pa, MTLSizeMake(rn, 1, 1), 256);
                }
            }
            stage(3);
            if (split_n > 0 && ((int) il + 1) % split_n == 0) split();
        }
        const int ox = pw / K, oy = ph / K, M = ox * oy;
        const float sq = std::sqrt((float) D);
        for (int r0 = 0; r0 < M; r0 += R) {
            const int rn = std::min(R, M - r0);
            const GemmaPoolArgs pa{pw, K, ox, r0, D, std_bias ? 1 : 0, (int32_t) proj.kind, sq, eps};
            go("vk_gemma_pool", {BO(d_x), BO(std_bias ? std_bias : d_x), BO(std_scale ? std_scale : d_x), BO(d_a)}, &pa, sizeof pa, MTLSizeMake(rn, 1, 1), 256);
            wgemm(proj, BO(d_a), rn, BO(d_ctx, (size_t) r0 * g.out_dim * 4));
        }
        std::string ferr;
        const bool ok = finish(&ferr);
        if (!fail.empty()) { err = fail; fail.clear(); return false; }
        if (!ok) { err = ferr; return false; }
        stage(4);
        if (prof)
            std::fprintf(stderr, "vit-prof gemma4 N=%d: patches %.2f, norm+qkv %.2f, attention %.2f, o-proj+ffn %.2f, pool+projection %.2f ms\n", N, pt[0], pt[1],
                         pt[2], pt[3], pt[4]);
        rows.resize((size_t) M * g.out_dim);
        std::memcpy(rows.data(), [d_ctx contents], rows.size() * 4);
        malloc_zone_pressure_relief(nullptr, 0);
        nx = M;
        ny = 1;
        return true;
    }

    // MiniCPM-V 4.7's weights (vit_gpu.cu's load_minicpmv): q, k, v joined into one matrix and their biases into one vector, as the CUDA tower has them
    bool load_minicpm(const Gguf& gg, std::string& err) {
        auto attn = [&](const std::string& p, DevLayer& L) {
            return upload_f32(L.ln1_w, gg, p + "ln1.weight", err) && upload_f32(L.ln1_b, gg, p + "ln1.bias", err) &&
                   upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) &&
                   upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) &&
                   upload_matrix(L.o, gg, p + "attn_out.weight", err) && upload_f32(L.o_b, gg, p + "attn_out.bias", err);
        };
        if (!upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(patch_b, gg, "v.patch_embd.bias", err) ||
            !upload_f32(pos, gg, "v.position_embd.weight", err) || !upload_f32(post_w, gg, "v.post_ln.weight", err) ||
            !upload_f32(post_b, gg, "v.post_ln.bias", err) || !attn("v.vit_merger.", wm) || !upload_f32(ds_ln_w, gg, "v.vit_merger.ds_ln.weight", err) ||
            !upload_f32(ds_ln_b, gg, "v.vit_merger.ds_ln.bias", err) || !upload_matrix(ds_up, gg, "v.vit_merger.ds_ffn_up.weight", err) ||
            !upload_f32(ds_up_b, gg, "v.vit_merger.ds_ffn_up.bias", err) || !upload_matrix(ds_down, gg, "v.vit_merger.ds_ffn_down.weight", err) ||
            !upload_f32(ds_down_b, gg, "v.vit_merger.ds_ffn_down.bias", err) || !upload_f32(mmn_w, gg, "mm.input_norm.weight", err) ||
            !upload_f32(mmn_b, gg, "mm.input_norm.bias", err) || !upload_matrix(mm_up, gg, "mm.up.weight", err) || !upload_f32(mm_up_b, gg, "mm.up.bias", err) ||
            !upload_matrix(mm_down, gg, "mm.down.weight", err) || !upload_f32(mm_down_b, gg, "mm.down.bias", err))
            return false;
        const char* fc1 = g.swapped_ffn_names ? "ffn_down" : "ffn_up";
        const char* fc2 = g.swapped_ffn_names ? "ffn_up" : "ffn_down";
        layers.assign((size_t) g.layers, DevLayer{});
        for (int il = 0; il < g.layers; ++il) {
            DevLayer& L = layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!attn(p, L) || !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                !upload_matrix(L.up, gg, p + fc1 + ".weight", err) || !upload_f32(L.up_b, gg, p + fc1 + ".bias", err) ||
                !upload_matrix(L.down, gg, p + fc2 + ".weight", err) || !upload_f32(L.down_b, gg, p + fc2 + ".bias", err))
                return false;
        }
        return true;
    }

    // MiniCPM-V 4.7's tower on one tile, the Metal counterpart of VitCpu::encode_minicpmv (and vit_gpu.cu's encode_minicpmv): the products with 16-bit
    // inputs of the weight's kind and float32 sums, the attention with float32 scores and F16 probabilities, the window merger's 4-patch attention by
    // vk_window_attn.  d_ctx holds in turn the patch matrix, the attention context, the downsample's and the final merger's gathered rows (4 D floats a
    // row: N / 4 and N / 16 rows), and the output rows (over the gathered rows the last chunk no longer reads); d_y the post norm's float32 rows before
    // the final gather.
    bool encode_minicpm(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
        if (layers.empty()) { err = "the tower is not loaded"; return false; }
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, T = g.pos_grid, D4 = 4 * D;
        if (img.w <= 0 || img.h <= 0 || img.w % (P * 4) != 0 || img.h % (P * 4) != 0) { err = "the tile size is not a multiple of patch * 4"; return false; }
        if (H > 32 || HD % 4 != 0) { err = "this tower's heads are not handled by the GPU kernels"; return false; }
        const int pw = img.w / P, ph = img.h / P, N = pw * ph, hw = pw / 2, hh = ph / 2, N2 = hw * hh, M = (hw / 2) * (hh / 2);
        if (!size_buffers(N, err)) return false;
        fail.clear();
        const int R = std::min(N, kRows);
        // the wide products (the downsample's up to ds_ffn, the merger's up) and their 4 D-wide norms run in chunks that fit d_y, d_f16 and d_a
        const int RC = (int) std::max<size_t>(1, std::min({(size_t) R / 4, y_elems / (size_t) std::max(g.ds_ffn, g.merger_hidden), f16_elems / (size_t) g.ds_ffn}));
        if ((size_t) N2 * D > y_elems) { err = "the tile is larger than the work buffers"; return false; }
        const int K0 = 3 * P * P;
        {
            std::memcpy([d_y contents], img.chw.data(), img.chw.size() * 4);
            const PatchArgs pa{img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f};
            go("vk_patches", {BO(d_y), BO(d_ctx)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        patch_gemm(N, K0, D, BO(d_x));
        {
            const MiniPosArgs pa{T, pw, ph, D};
            go("vk_mini_pos", {BO(d_x), BO(patch_b), BO(pos)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        const float qscale = 1.0f / std::sqrt((float) HD);
        const int split_n = split_every_for(N);
        auto project = [&](const DevLayer& L, int n) {      // LN1, the joined q / k / v product, its bias, q scaled, into F16
            for (int r0 = 0; r0 < n; r0 += R) {
                const int rn = std::min(R, n - r0);
                const NormArgs na{D, (int32_t) L.qkv.kind, g.eps};
                go("vk_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln1_w), BO(L.ln1_b), BO(d_a)}, &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.qkv, BO(d_a), rn, BO(d_y));
                const MiniQkvArgs qa{r0, D, qscale};
                go("vk_mini_qkv", {BO(d_y), BO(L.qkv_b), BO(d_q16), BO(d_k16), BO(d_v16)}, &qa, sizeof qa, MTLSizeMake(rn, 1, 1), 256);
            }
        };
        auto out_proj = [&](const DevLayer& L, int n, bool fuse_ln2) {     // x += o(ctx) (and optionally LN2 -> d_a)
            for (int r0 = 0; r0 < n; r0 += R) {
                const int rn = std::min(R, n - r0);
                const EltArgs ca{(uint64_t) rn * D, (int32_t) L.o.kind, D};
                go("vk_cast", {BO(d_ctx, (size_t) r0 * D * 4), BO(d_a)}, &ca, sizeof ca, MTLSizeMake(blocks_for(ca.n), 1, 1), 256);
                wgemm(L.o, BO(d_a), rn, BO(d_y));
                if (fuse_ln2) {
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    go("vk_res_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.o_b), BO(L.ln2_w), BO(L.ln2_b), BO(d_a)}, &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    const EltArgs ra{0, 0, D};
                    go("vk_add_bias_res", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.o_b)}, &ra, sizeof ra, MTLSizeMake(rn, 1, 1), 256);
                }
            }
        };
        auto layer = [&](const DevLayer& L, int n, int il) {
            project(L, n);
            if (use_fa && HD <= 128) attend_fa(n);
            else attend_f32(n);
            const bool fuse_ln2 = n <= R;
            out_proj(L, n, fuse_ln2);
            for (int r0 = 0; r0 < n; r0 += R) {      // x += down(gelu(up(LN2 x)))
                const int rn = std::min(R, n - r0);
                if (!fuse_ln2) {
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    go("vk_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln2_w), BO(L.ln2_b), BO(d_a)}, &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                }
                wgemm(L.up, BO(d_a), rn, BO(d_y));
                const EltArgs ga{0, (int32_t) L.down.kind, F};
                go("vk_bias_gelu_cast", {BO(d_y), BO(L.up_b), BO(d_f16)}, &ga, sizeof ga, MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.down, BO(d_f16), rn, BO(d_y));
                const EltArgs ra{0, 0, D};
                go("vk_add_bias_res", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.down_b)}, &ra, sizeof ra, MTLSizeMake(rn, 1, 1), 256);
            }
            if (split_n > 0 && (il + 1) % split_n == 0) split();
        };
        // the four rows of each 2x2 window side by side into d_ctx, through LN (4 D wide), up, the activation and down: the downsample (tanh GELU, then
        // the four rows' mean added) or the final merger (erf GELU, into the output rows)
        auto merge4 = [&](BO src, int gw, int m, id<MTLBuffer> lw, id<MTLBuffer> lb, const DevW& wu, id<MTLBuffer> bu, const DevW& wd, id<MTLBuffer> bd, bool last) {
            const Gather4Args ga{gw, D};
            go("vk_gather4", {src, BO(d_ctx)}, &ga, sizeof ga, MTLSizeMake(m, 1, 1), 256);
            for (int r0 = 0; r0 < m; r0 += RC) {
                const int rn = std::min(RC, m - r0);
                const NormArgs na{D4, (int32_t) wu.kind, g.eps};
                go("vk_layernorm", {BO(d_ctx, (size_t) r0 * D4 * 4), BO(lw), BO(lb), BO(d_a)}, &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                wgemm(wu, BO(d_a), rn, BO(d_y));
                const EltArgs ea{0, (int32_t) wd.kind, wu.rows};
                go(last ? "vk_bias_gelu_erf_cast" : "vk_bias_gelu_cast", {BO(d_y), BO(bu), BO(d_f16)}, &ea, sizeof ea, MTLSizeMake(rn, 1, 1), 256);
                if (last) {
                    wgemm(wd, BO(d_f16), rn, BO(d_ctx, (size_t) r0 * g.out_dim * 4));
                    const EltArgs ba{0, 0, g.out_dim};
                    go("vk_add_bias", {BO(d_ctx, (size_t) r0 * g.out_dim * 4), BO(bd)}, &ba, sizeof ba, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    wgemm(wd, BO(d_f16), rn, BO(d_y));
                    const EltArgs oa{0, 0, D};
                    go("vk_ds_out", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(bd), BO(d_ctx, (size_t) r0 * D4 * 4)}, &oa, sizeof oa, MTLSizeMake(rn, 1, 1), 256);
                }
            }
        };

        for (int il = 0; il <= g.insert_layer; ++il) layer(layers[(size_t) il], N, il);
        // the window merger: attention inside each 2x2 window, its residual; then the downsample into the first N2 rows of x
        project(wm, N);
        {
            const WindowArgs wa{pw, H, HD};
            go("vk_window_attn", {BO(d_q16), BO(d_k16), BO(d_v16), BO(d_ctx)}, &wa, sizeof wa, MTLSizeMake(N2, 1, 1), 32 * H);
        }
        out_proj(wm, N, false);
        merge4(BO(d_x), pw, N2, ds_ln_w, ds_ln_b, ds_up, ds_up_b, ds_down, ds_down_b, false);
        if (split_n > 0) split();
        for (int il = g.insert_layer + 1; il < g.layers; ++il) layer(layers[(size_t) il], N2, il);
        // the post norm (float32, into d_y), then the final 2x2 merger into the output rows
        {
            const NormArgs na{D, (int32_t) K_F32, g.eps};
            go("vk_layernorm", {BO(d_x), BO(post_w), BO(post_b), BO(d_y)}, &na, sizeof na, MTLSizeMake(N2, 1, 1), 256);
        }
        merge4(BO(d_y), hw, M, mmn_w, mmn_b, mm_up, mm_up_b, mm_down, mm_down_b, true);
        std::string ferr;
        const bool ok = finish(&ferr);
        if (!fail.empty()) { err = fail; fail.clear(); return false; }
        if (!ok) { err = ferr; return false; }
        rows.resize((size_t) M * g.out_dim);
        std::memcpy(rows.data(), [d_ctx contents], rows.size() * 4);
        malloc_zone_pressure_relief(nullptr, 0);
        nx = hw / 2;
        ny = hh / 2;
        return true;
    }

    bool load_inkling(const Gguf& gg, std::string& err) {
        auto host = [&](const char* name, std::vector<float>& h) {
            const GgufTensorInfo* t = gg.tensor(name);
            if (!t) { err = std::string("the mmproj file lacks the tensor ") + name; return false; }
            h.resize((size_t) t->nelem());
            return gg.read_f32(*t, h.data(), err);
        };
        std::vector<float> c, cp;
        if (!host("v.class_embd", c) || !host("v.class_position_embd.weight", cp)) return false;
        for (size_t i = 0; i < c.size(); ++i) c[i] += cp[i];
        cls = buf_from(c.data(), c.size() * 4, err);
        if (!cls || !upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(pos, gg, "v.position_embd.weight", err) ||
            !upload_f32(pre_w, gg, "v.pre_ln.weight", err) || !upload_f32(pre_b, gg, "v.pre_ln.bias", err) ||
            !upload_matrix(mm0, gg, "mm.1.weight", err) || !upload_matrix(mm2, gg, "mm.2.weight", err))
            return false;
        if (g.post_ln && (!upload_f32(post_w, gg, "v.post_ln.weight", err) || !upload_f32(post_b, gg, "v.post_ln.bias", err))) return false;
        if (g.mm_bias) {
            if (!upload_f32(mm0_b, gg, "mm.1.bias", err) || !upload_f32(mm2_b, gg, "mm.2.bias", err)) return false;
        } else {
            std::vector<float> z0((size_t) g.merger_hidden, 0.0f), z2((size_t) g.out_dim, 0.0f);
            mm0_b = buf_from(z0.data(), z0.size() * 4, err);
            mm2_b = mm0_b ? buf_from(z2.data(), z2.size() * 4, err) : nil;
            if (!mm2_b) return false;
        }
        layers.assign((size_t) g.layers, DevLayer{});
        ls1.assign((size_t) g.layers, nil);
        ls2.assign((size_t) g.layers, nil);
        for (int il = 0; il < g.layers; ++il) {
            DevLayer& L = layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
                !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
                !upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) ||
                !upload_matrix(L.o, gg, p + "attn_out.weight", err) || !upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
                !upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
                !upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !upload_f32(L.down_b, gg, p + "ffn_down.bias", err) ||
                !upload_f32(ls1[(size_t) il], gg, p + "ls1.weight", err) || !upload_f32(ls2[(size_t) il], gg, p + "ls2.weight", err))
                return false;
        }
        return true;
    }

    bool encode_inkling(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
        if (layers.empty()) { err = "the tower is not loaded"; return false; }
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, G = g.pos_grid, K = g.merge;
        if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) {
            err = "the picture size is not a multiple of patch * merge";
            return false;
        }
        if (H > 32 || HD % 4 != 0 || HD > 128 || K != 2) {
            err = "this tower's heads or merge are not handled by the GPU kernels";
            return false;
        }
        const int pw = img.w / P, ph = img.h / P, N = pw * ph, N1 = N + 1;
        if (!size_buffers(N1, err)) return false;
        fail.clear();
        static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        double pt[6] = {0, 0, 0, 0, 0, 0};
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double pmark = prof ? pclock() : 0.0;
        auto stage = [&](int i) {
            if (!prof) return;
            (void) finish();
            const double now = pclock();
            pt[i] += now - pmark;
            pmark = now;
        };
        const int K0 = 3 * P * P;
        {
            std::memcpy([d_y contents], img.chw.data(), img.chw.size() * 4);
            const PatchArgs pa{img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f};
            go("vk_patches", {BO(d_y), BO(d_ctx)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        patch_gemm(N, K0, D, BO(d_x, (size_t) D * 4));
        {
            const InkPosArgs pa{G, pw, ph, D};
            go("vk_ink_pos", {BO(d_x), BO(cls), BO(pos)}, &pa, sizeof pa, MTLSizeMake(N1, 1, 1), 256);
        }
        {
            const NormArgs na{D, (int32_t) K_F32, g.eps};
            go("vk_layernorm", {BO(d_x), BO(pre_w), BO(pre_b), BO(d_x)}, &na, sizeof na, MTLSizeMake(N1, 1, 1), 256);
        }
        stage(0);

        const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
        const float qscale = 1.0f / std::sqrt((float) HD);
        const int R = kRows;
        const int split_n = split_every_for(N1);
        const bool fuse_single = !prof && N1 <= R;
        for (int il = 0; il < g.layers; ++il) {
            const DevLayer& L = layers[(size_t) il];
            for (int r0 = 0; r0 < N1; r0 += R) {
                const int rn = std::min(R, N1 - r0);
                const NormArgs na{D, (int32_t) L.qkv.kind, g.eps};
                if (!(fuse_single && il > 0))
                    go("vk_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln1_w), BO(L.ln1_b), BO(d_a)}, &na, sizeof na,
                       MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.qkv, BO(d_a), rn, BO(d_y));
                const InkQkvArgs qa{r0, pw, H, HD, theta_scale, qscale};
                go("vk_ink_qkv", {BO(d_y), BO(L.qkv_b), BO(d_q16), BO(d_k16), BO(d_v16)}, &qa, sizeof qa,
                   MTLSizeMake(rn, 1, 1), 256);
            }
            stage(1);
            if (use_fa && HD <= 128) {
                attend_fa(N1);
            } else {
                const int Np = (int) padded((size_t) N1);
                int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N1, sp_elems / ((size_t) H * Np)));
                const int qa_align = align_for((size_t) N1);
                if (qa_align > 1 && QC < N1 && QC >= qa_align) QC -= QC % qa_align;
                for (int q0 = 0; q0 < N1; q0 += QC) {
                    const int qc = std::min(QC, N1 - q0);
                    gemm("vk_gemm_s", mpp_s ? "vm_gemm_s" : nullptr, BO(d_q16, (size_t) q0 * D * 2), BO(d_k16), BO(d_S),
                         qc, HD, N1, D, D, Np, (size_t) HD, (size_t) HD, (size_t) qc * Np, H);
                    const SoftmaxArgs sa{N1, Np};
                    const char* sm = nullptr;
                    NSUInteger st = 256;
                    if (N1 <= 128) { sm = "vk_softmax_rows_2"; st = 64; }
                    else if (N1 <= 512) { sm = "vk_softmax_rows_8"; st = 64; }
                    else if (N1 <= 1024) { sm = "vk_softmax_rows_8"; st = 128; }
                    else if (N1 <= 4096) { sm = "vk_softmax_rows_16"; st = 256; }
                    else if (N1 <= 16384) { sm = "vk_softmax_rows_64"; st = 256; }
                    if (sm && [pipe(sm) maxTotalThreadsPerThreadgroup] < st) sm = nullptr;
                    if (sm) go(sm, {BO(d_S)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), st);
                    else go("vk_softmax_rows_long", {BO(d_S)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), 256);
                    gemm("vk_gemm_pv", mpp_pv ? "vm_gemm_pv" : nullptr, BO(d_S), BO(d_v16), BO(d_ctx, (size_t) q0 * D * 4),
                         qc, N1, HD, Np, D, D, (size_t) qc * Np, (size_t) HD, (size_t) HD, H);
                }
            }
            stage(2);
            for (int r0 = 0; r0 < N1; r0 += R) {
                const int rn = std::min(R, N1 - r0);
                const EltArgs ca{(uint64_t) rn * D, (int32_t) L.o.kind, D};
                go("vk_cast", {BO(d_ctx, (size_t) r0 * D * 4), BO(d_a)}, &ca, sizeof ca,
                   MTLSizeMake(VitGpuImpl::blocks_for(ca.n), 1, 1), 256);
                wgemm(L.o, BO(d_a), rn, BO(d_y));
                const EltArgs lsa{0, 0, D};
                if (fuse_single) {
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    go("vk_ls_res_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.o_b), BO(ls1[(size_t) il]), BO(L.ln2_w), BO(L.ln2_b), BO(d_a)},
                       &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    go("vk_ls_res", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.o_b), BO(ls1[(size_t) il])},
                       &lsa, sizeof lsa, MTLSizeMake(rn, 1, 1), 256);
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    go("vk_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln2_w), BO(L.ln2_b), BO(d_a)}, &na, sizeof na,
                       MTLSizeMake(rn, 1, 1), 256);
                }
                wgemm(L.up, BO(d_a), rn, BO(d_y));
                const EltArgs ga{0, (int32_t) L.down.kind, F};
                go("vk_bias_gelu_erf_cast", {BO(d_y), BO(L.up_b), BO(d_f16)}, &ga, sizeof ga,
                   MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.down, BO(d_f16), rn, BO(d_y));
                if (fuse_single && il + 1 < g.layers) {
                    const DevLayer& Ln = layers[(size_t) il + 1];
                    const NormArgs na{D, (int32_t) Ln.qkv.kind, g.eps};
                    go("vk_ls_res_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.down_b), BO(ls2[(size_t) il]), BO(Ln.ln1_w), BO(Ln.ln1_b), BO(d_a)},
                       &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    go("vk_ls_res", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.down_b), BO(ls2[(size_t) il])},
                       &lsa, sizeof lsa, MTLSizeMake(rn, 1, 1), 256);
                }
            }
            stage(3);
            if (split_n > 0 && (il + 1) % split_n == 0) split();
        }
        if (g.post_ln) {
            const NormArgs na{D, (int32_t) K_F32, g.eps};
            go("vk_layernorm", {BO(d_x), BO(post_w), BO(post_b), BO(d_x)}, &na, sizeof na, MTLSizeMake(N1, 1, 1), 256);
        }
        // 2x2 merge of patches (skipping CLS row 0) into d_ctx [M][4*D], then mm.1 -> erf GELU -> mm.2 into d_x [M][out_dim]
        const int ox = pw / 2, oy = ph / 2, M = ox * oy, D4 = 4 * D, RC = std::max(1, R / 4);
        {
            const Gather4Args g4{pw, D};
            go("vk_gather4", {BO(d_x, (size_t) D * 4), BO(d_ctx)}, &g4, sizeof g4, MTLSizeMake(M, 1, 1), 256);
        }
        for (int r0 = 0; r0 < M; r0 += RC) {
            const int rn = std::min(RC, M - r0);
            const EltArgs ca{(uint64_t) rn * D4, (int32_t) mm0.kind, D4};
            go("vk_cast", {BO(d_ctx, (size_t) r0 * D4 * 4), BO(d_a)}, &ca, sizeof ca,
               MTLSizeMake(blocks_for(ca.n), 1, 1), 256);
            wgemm(mm0, BO(d_a), rn, BO(d_y));
            const EltArgs ga{0, (int32_t) mm2.kind, g.merger_hidden};
            go("vk_bias_gelu_erf_cast", {BO(d_y), BO(mm0_b), BO(d_f16)}, &ga, sizeof ga, MTLSizeMake(rn, 1, 1), 256);
            wgemm(mm2, BO(d_f16), rn, BO(d_x, (size_t) r0 * g.out_dim * 4));
            const EltArgs ba{0, 0, g.out_dim};
            go("vk_add_bias", {BO(d_x, (size_t) r0 * g.out_dim * 4), BO(mm2_b)}, &ba, sizeof ba,
               MTLSizeMake(rn, 1, 1), 256);
        }
        std::string ferr;
        const bool ok = finish(&ferr);
        if (!fail.empty()) { err = fail; fail.clear(); return false; }
        if (!ok) { err = ferr; return false; }
        stage(4);
        rows.resize((size_t) M * g.out_dim);
        std::memcpy(rows.data(), [d_x contents], rows.size() * 4);
        malloc_zone_pressure_relief(nullptr, 0);
        stage(5);
        if (prof)
            std::fprintf(stderr, "vit-prof inkling N=%d: patches %.2f, ln+qkv %.2f, attention %.2f, o-proj+ffn %.2f, merge %.2f, copy-out %.2f ms\n",
                         N, pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
        nx = ox;
        ny = oy;
        return true;
    }

    bool load_muse_glimmer(const Gguf& gg, std::string& err) {
        {   // patch embedding: 1 or 2 temporal taps summed for still images, float32, no bias
            const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
            if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
            std::vector<float> w0((size_t) t0->nelem()), w1;
            if (!gg.read_f32(*t0, w0.data(), err)) return false;
            if (g.patch_taps == 2) {
                const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
                w1.resize(w0.size());
                if (!t1 || !gg.read_f32(*t1, w1.data(), err)) {
                    if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1";
                    return false;
                }
                for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
            }
            patch_w = buf_from(w0.data(), w0.size() * 4, err);
            if (!patch_w) return false;
        }
        if (!upload_f32(pos, gg, "v.position_embd.weight", err) ||
            !upload_f32(pre_w, gg, "v.pre_ln.weight", err) || !upload_f32(pre_b, gg, "v.pre_ln.bias", err) ||
            !upload_f32(post_w, gg, "v.post_ln.weight", err) || !upload_f32(post_b, gg, "v.post_ln.bias", err) ||
            !upload_matrix(mm0, gg, "mm.0.weight", err) || !upload_matrix(mm1, gg, "mm.1.weight", err) ||
            !upload_matrix(mm2, gg, "mm.2.weight", err))
            return false;
        layers.assign((size_t) g.layers, DevLayer{});
        for (int il = 0; il < g.layers; ++il) {
            DevLayer& L = layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
                !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
                !upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) ||
                !upload_matrix(L.o, gg, p + "attn_out.weight", err) || !upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
                !upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
                !upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
                return false;
        }
        return true;
    }

    bool encode_muse_glimmer(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
        if (layers.empty()) { err = "the tower is not loaded"; return false; }
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, G = g.pos_grid, K = g.merge;
        if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) {
            err = "the picture size is not a multiple of patch * merge";
            return false;
        }
        if (HD % 4 != 0 || HD > 128) {
            err = "this tower's heads are not handled by the GPU kernels";
            return false;
        }
        const int pw = img.w / P, ph = img.h / P, N = pw * ph;
        if (!size_buffers(N, err)) return false;
        fail.clear();
        static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        double pt[6] = {0, 0, 0, 0, 0, 0};
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double pmark = prof ? pclock() : 0.0;
        auto stage = [&](int i) {
            if (!prof) return;
            (void) finish();
            const double now = pclock();
            pt[i] += now - pmark;
            pmark = now;
        };

        const MuseWindowPlan plan = muse_glimmer_window_plan(pw, ph, G);
        std::memcpy([d_pos_w contents], plan.pos_w.data(), (size_t) N * sizeof(int32_t));
        std::memcpy([d_pos_h contents], plan.pos_h.data(), (size_t) N * sizeof(int32_t));
        if (!plan.identity) {
            std::memcpy([d_perm contents], plan.sp_perm.data(), (size_t) N * sizeof(int32_t));
            std::memcpy([d_inv_perm contents], plan.inv_perm.data(), (size_t) N * sizeof(int32_t));
        }

        const int K0 = 3 * P * P;
        {
            std::memcpy([d_y contents], img.chw.data(), img.chw.size() * 4);
            const PatchArgs pa{img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f};
            go("vk_patches", {BO(d_y), BO(d_ctx)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        patch_gemm(N, K0, D, BO(d_x));
        {
            const MusePosArgs pa{G, pw, ph, g.muse_swap_pos_wh ? 1 : 0, D};
            go("vk_muse_pos", {BO(d_x), BO(pos)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        {
            const NormArgs na{D, (int32_t) K_F32, g.eps};
            if (plan.identity) {
                go("vk_layernorm", {BO(d_x), BO(pre_w), BO(pre_b), BO(d_x)}, &na, sizeof na, MTLSizeMake(N, 1, 1), 256);
            } else {
                go("vk_layernorm", {BO(d_x), BO(pre_w), BO(pre_b), BO(d_ctx)}, &na, sizeof na, MTLSizeMake(N, 1, 1), 256);
                const MuseGatherArgs ga{D};
                go("vk_muse_gather_rows", {BO(d_ctx), BO(d_perm), BO(d_x)}, &ga, sizeof ga, MTLSizeMake(N, 1, 1), 256);
            }
        }
        stage(0);

        const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
        const float qscale = 1.0f / std::sqrt((float) HD);
        const int R = std::min(N, kRows);
        const int split_n = split_every_for(N);
        const bool fuse_single = !prof && N <= R;
        for (int il = 0; il < g.layers; ++il) {
            const DevLayer& L = layers[(size_t) il];
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rn = std::min(R, N - r0);
                const NormArgs na{D, (int32_t) L.qkv.kind, g.eps};
                if (!(fuse_single && il > 0))
                    go("vk_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln1_w), BO(L.ln1_b), BO(d_a)}, &na, sizeof na,
                       MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.qkv, BO(d_a), rn, BO(d_y));
                const MuseQkvArgs qa{r0, H, HD, theta_scale, qscale};
                go("vk_muse_qkv", {BO(d_y), BO(L.qkv_b), BO(d_pos_w), BO(d_pos_h), BO(d_q16), BO(d_k16), BO(d_v16)},
                   &qa, sizeof qa, MTLSizeMake(rn, 1, 1), 256);
            }
            stage(1);
            const bool is_global = muse_glimmer_is_global_layer(il, g.layers, g.sparse_factor) || plan.identity;
            auto run_attn = [&](int off, int len) {
                if (use_fa && HD <= 128) attend_fa_range(off, len);
                else attend_f16_range(off, len);
            };
            if (is_global) {
                run_attn(0, N);
            } else {
                int off = 0;
                for (int s : plan.sp_slens) {
                    run_attn(off, s);
                    off += s;
                }
            }
            stage(2);
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rn = std::min(R, N - r0);
                const EltArgs ca{(uint64_t) rn * D, (int32_t) L.o.kind, D};
                go("vk_cast", {BO(d_ctx, (size_t) r0 * D * 4), BO(d_a)}, &ca, sizeof ca,
                   MTLSizeMake(VitGpuImpl::blocks_for(ca.n), 1, 1), 256);
                wgemm(L.o, BO(d_a), rn, BO(d_y));
                if (fuse_single) {
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    go("vk_res_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.o_b), BO(L.ln2_w), BO(L.ln2_b), BO(d_a)},
                       &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    const EltArgs ra{0, 0, D};
                    go("vk_add_bias_res", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.o_b)}, &ra, sizeof ra,
                       MTLSizeMake(rn, 1, 1), 256);
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    go("vk_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(L.ln2_w), BO(L.ln2_b), BO(d_a)}, &na, sizeof na,
                       MTLSizeMake(rn, 1, 1), 256);
                }
                wgemm(L.up, BO(d_a), rn, BO(d_y));
                const EltArgs ga{0, (int32_t) L.down.kind, F};
                go("vk_bias_gelu_erf_cast", {BO(d_y), BO(L.up_b), BO(d_f16)}, &ga, sizeof ga,
                   MTLSizeMake(rn, 1, 1), 256);
                wgemm(L.down, BO(d_f16), rn, BO(d_y));
                if (fuse_single && il + 1 < g.layers) {
                    const DevLayer& Ln = layers[(size_t) il + 1];
                    const NormArgs na{D, (int32_t) Ln.qkv.kind, g.eps};
                    go("vk_res_layernorm", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.down_b), BO(Ln.ln1_w), BO(Ln.ln1_b), BO(d_a)},
                       &na, sizeof na, MTLSizeMake(rn, 1, 1), 256);
                } else {
                    const EltArgs ra{0, 0, D};
                    go("vk_add_bias_res", {BO(d_x, (size_t) r0 * D * 4), BO(d_y), BO(L.down_b)}, &ra, sizeof ra,
                       MTLSizeMake(rn, 1, 1), 256);
                }
            }
            stage(3);
            if (split_n > 0 && (il + 1) % split_n == 0) split();
        }
        {
            const NormArgs na{D, (int32_t) K_F32, g.eps};
            if (plan.identity) {
                go("vk_layernorm", {BO(d_x), BO(post_w), BO(post_b), BO(d_x)}, &na, sizeof na, MTLSizeMake(N, 1, 1), 256);
            } else {
                go("vk_layernorm", {BO(d_x), BO(post_w), BO(post_b), BO(d_ctx)}, &na, sizeof na, MTLSizeMake(N, 1, 1), 256);
                const MuseGatherArgs ga{D};
                go("vk_muse_gather_rows", {BO(d_ctx), BO(d_inv_perm), BO(d_x)}, &ga, sizeof ga, MTLSizeMake(N, 1, 1), 256);
            }
        }
        // Channel-outer pixel shuffle + 3-layer bias-less erf-GELU MLP (mm.0 -> mm.1 -> mm.2), writing into d_ctx [M][out_dim]
        const int ox = pw / K, oy = ph / K, M = ox * oy, RM = std::max(1, R / (K * K));
        for (int r0 = 0; r0 < M; r0 += RM) {
            const int rn = std::min(RM, M - r0);
            const MuseShuffleArgs sa{pw, K, D, r0, (int32_t) mm0.kind};
            go("vk_muse_pixel_shuffle", {BO(d_x), BO(d_a)}, &sa, sizeof sa, MTLSizeMake(rn, 1, 1), 256);
            wgemm(mm0, BO(d_a), rn, BO(d_y));
            const EltArgs g0{0, (int32_t) mm1.kind, g.merger_hidden};
            go("vk_gelu_erf_cast", {BO(d_y), BO(d_f16)}, &g0, sizeof g0, MTLSizeMake(rn, 1, 1), 256);
            wgemm(mm1, BO(d_f16), rn, BO(d_y));
            const EltArgs g1{0, (int32_t) mm2.kind, g.mm1_hidden};
            go("vk_gelu_erf_cast", {BO(d_y), BO(d_f16)}, &g1, sizeof g1, MTLSizeMake(rn, 1, 1), 256);
            wgemm(mm2, BO(d_f16), rn, BO(d_ctx, (size_t) r0 * g.out_dim * 4));
        }
        std::string ferr;
        const bool ok = finish(&ferr);
        if (!fail.empty()) { err = fail; fail.clear(); return false; }
        if (!ok) { err = ferr; return false; }
        stage(4);
        rows.resize((size_t) M * g.out_dim);
        std::memcpy(rows.data(), [d_ctx contents], rows.size() * 4);
        malloc_zone_pressure_relief(nullptr, 0);
        stage(5);
        if (prof)
            std::fprintf(stderr, "vit-prof muse-glimmer N=%d: patches %.2f, ln+qkv %.2f, attention %.2f, o-proj+ffn %.2f, merge %.2f, copy-out %.2f ms\n",
                         N, pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
        nx = ox;
        ny = oy;
        return true;
    }

    // The tensor-op products against the plain kernel on small odd sizes (a batch of 2, strides wider than the rows): true when every value agrees within
    // float32 rounding of a different summation order.  One check per product kind.  ti 0: float32 inputs, held to float32 products (a tensor op that
    // rounds its inputs, to TF32 or F16, fails it).
    bool mpp_check(const char* plain, const char* mpp, int ti /* 0 float32, 1 F16, 2 BF16 */, bool wn, bool out_half, std::string& why,
                   int tn = 64, int M = 70, int N = 90, int K = 100) {
        BytesRollback rb(bytes, work_bytes);
        const int LDX = (K + 7) & ~7, LDW = wn ? 136 : ((K + 7) & ~7), LDY = (N + 7) & ~7, B = 2;
        const size_t sx = (size_t) M * LDX, sw = (size_t) (wn ? K : N) * LDW, sy = (size_t) M * LDY, es = ti == 0 ? 4 : 2;
        std::string e;
        id<MTLBuffer> bx = buf(sx * B * es, false, e), bw = buf(sw * B * es, false, e), y0 = buf(sy * B * 4, false, e), y1 = buf(sy * B * 4, false, e);
        if (!bx || !bw || !y0 || !y1) { why = "no memory for the self-test"; return false; }
        uint32_t seed = 12345u;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float) ((seed >> 8) & 0xffffu) / 32768.0f - 1.0f; };
        auto put = [&](id<MTLBuffer> b, size_t i) {
            const float f = ti == 0 ? rnd() * 1.000123f : rnd();       // float32 inputs: values a 16-bit type cannot hold
            if (ti == 0) ((float*) [b contents])[i] = f;
            else ((uint16_t*) [b contents])[i] = ti == 1 ? host_f32_to_f16(f) : host_f32_to_bf16(f);
        };
        for (size_t i = 0; i < sx * B; ++i) put(bx, i);
        for (size_t i = 0; i < sw * B; ++i) put(bw, i);
        std::memset([y0 contents], 0, sy * B * 4);
        std::memset([y1 contents], 0, sy * B * 4);
        // the expected result on the host (double sums of the inputs), written in the output's type into y0.  Not the plain GPU kernel: its first
        // run costs the process ~136 MB of GPU-owned memory (D5), which a Mac with the tensor ops would otherwise never pay
        (void) plain;
        {
            auto in = [&](id<MTLBuffer> b, size_t i) {
                if (ti == 0) return (double) ((const float*) [b contents])[i];
                const uint16_t u = ((const uint16_t*) [b contents])[i];
                if (ti == 1) return (double) host_f16_to_f32(u);
                const uint32_t v = (uint32_t) u << 16;
                float f;
                std::memcpy(&f, &v, 4);
                return (double) f;
            };
            for (int z = 0; z < B; ++z)
                for (int r = 0; r < M; ++r)
                    for (int c = 0; c < N; ++c) {
                        double s = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const double x = in(bx, (size_t) z * sx + (size_t) r * LDX + k);
                            const double w = wn ? in(bw, (size_t) z * sw + (size_t) k * LDW + c) : in(bw, (size_t) z * sw + (size_t) c * LDW + k);
                            s += x * w;
                        }
                        const size_t i = (size_t) z * sy + (size_t) r * LDY + c;
                        if (out_half) ((uint16_t*) [y0 contents])[i] = host_f32_to_f16((float) s);
                        else ((float*) [y0 contents])[i] = (float) s;
                    }
        }
        gemm(plain, mpp, BO(bx), BO(bw), BO(y1), M, K, N, LDX, LDW, LDY, sx, sw, sy, B, 64, tn);
        std::string ferr;
        const bool ran = fail.empty() && finish(&ferr);
        if (!ran) { why = fail.empty() ? ferr : fail; fail.clear(); return false; }
        double worst = 0.0;
        for (int z = 0; z < B; ++z)
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < N; ++c) {
                    const size_t i = (size_t) z * sy + (size_t) r * LDY + c;
                    float a, b;
                    if (out_half) { a = host_f16_to_f32(((uint16_t*) [y0 contents])[i]); b = host_f16_to_f32(((uint16_t*) [y1 contents])[i]); }
                    else { a = ((float*) [y0 contents])[i]; b = ((float*) [y1 contents])[i]; }
                    const double d = std::fabs((double) a - (double) b);
                    worst = std::max(worst, d);
                    const double tol = out_half ? 1e-2 + 2e-3 * std::fabs((double) a) : ti == 0 ? 1e-4 + 1e-5 * std::fabs((double) a) : 1e-3 + 1e-4 * std::fabs((double) a);
                    if (!(d <= tol)) {
                        char m[160];
                        std::snprintf(m, sizeof m, "differs from the exact product (%g against %g at %d,%d,%d)", (double) b, (double) a, z, r, c);
                        why = m;
                        return false;
                    }
                }
        return true;
    }

    bool mpp_flash_check_one(int HD, const char* fn, NSUInteger th, int qb, std::string& why, bool out_half = false) {
        BytesRollback rb(bytes, work_bytes);
        const int N = 100, H = 2, D = H * HD;
        const size_t n16 = (size_t) N * D;
        std::string e;
        id<MTLBuffer> bq = buf(n16 * 2, false, e), bk = buf(n16 * 2, false, e), bv = buf(n16 * 2, false, e),
                      bo = buf(n16 * (out_half ? 2 : 4), false, e);
        if (!bq || !bk || !bv || !bo) { why = "no memory for flash check"; return false; }
        uint32_t seed = 54321u;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float) ((seed >> 8) & 0xffffu) / 32768.0f - 1.0f; };
        const float sc = 1.0f / std::sqrt((float) HD);
        uint16_t* pq = (uint16_t*) [bq contents];
        uint16_t* pk = (uint16_t*) [bk contents];
        uint16_t* pv = (uint16_t*) [bv contents];
        for (size_t i = 0; i < n16; ++i) {
            pq[i] = host_f32_to_f16(rnd() * sc);
            pk[i] = host_f32_to_f16(rnd());
            pv[i] = host_f32_to_f16(rnd());
        }
        std::memset([bo contents], 0, n16 * (out_half ? 2 : 4));
        const ViTFlashArgs fa{N, D, H, HD};
        go(fn, {BO(bq), BO(bk), BO(bv), BO(bo)}, &fa, sizeof fa, MTLSizeMake((N + qb - 1) / qb, H, 1), th);
        std::string ferr;
        const bool ran = fail.empty() && finish(&ferr);
        if (!ran) { why = fail.empty() ? ferr : fail; fail.clear(); return false; }
        const float* out_f = (const float*) [bo contents];
        const uint16_t* out_h = (const uint16_t*) [bo contents];
        const double atol = out_half ? 3e-3 : 2e-3;
        const double rtol = out_half ? 3e-3 : 2e-3;
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < N; ++i) {
                std::vector<double> scores(N);
                double mx = -1e30;
                for (int j = 0; j < N; ++j) {
                    double s = 0.0;
                    for (int d = 0; d < HD; ++d)
                        s += (double) host_f16_to_f32(pq[(size_t) i * D + h * HD + d]) * (double) host_f16_to_f32(pk[(size_t) j * D + h * HD + d]);
                    scores[j] = s;
                    mx = std::max(mx, s);
                }
                double sum = 0.0;
                for (int j = 0; j < N; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < N; ++j) acc += scores[j] * (double) host_f16_to_f32(pv[(size_t) j * D + h * HD + d]);
                    const double ref = acc / sum;
                    const size_t idx = (size_t) i * D + h * HD + d;
                    const double got = out_half ? (double) host_f16_to_f32(out_h[idx]) : (double) out_f[idx];
                    const double diff = std::fabs(got - ref);
                    if (!(diff <= atol + rtol * std::fabs(ref))) {
                        char msg[160];
                        std::snprintf(msg, sizeof msg, "HD=%d flash mismatch (%g vs %g at h=%d,i=%d,d=%d)", HD, got, ref, h, i, d);
                        why = msg;
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool mpp_flash_check(std::string& why) {
        return mpp_flash_check_one(64, "vm_flash_attn_64", 128, 64, why) &&
               mpp_flash_check_one(72, "vm_flash_attn_128", 64, 16, why);
    }

    bool mpp_flash_check_72(std::string& why) {
        return mpp_flash_check_one(72, "vm_flash_attn_72_q64", 128, 64, why);
    }

    bool mpp_flash_check_72_v2(std::string& why) {
        return mpp_flash_check_one(72, "vm_flash_attn_72_v2", 128, 64, why, false) &&
               mpp_flash_check_one(72, "vm_flash_attn_72_v2_f16out", 128, 64, why, true);
    }

    // Parallel 4-6 thread pread + 1-pass ARM64 NEON (BF16->F16 / Q8_0->F16) loader for Qwen towers.
    // On Apple10 with compact_q8_on, eligible Q8_0 matrices stay zero-copy inside the mmapped d_file and
    // dequantize into the shared d_q8_f16 scratch on GPU.
    // Allocates all MTLBuffers on the main thread (preserving exact bytes accounting) and streams disjoint
    // tensor byte ranges via pread directly into [MTLBuffer contents] without temporary full-tensor float buffers.
    bool load_qwen_parallel(const Gguf& gg, const VitGeometry& geo, bool compact_q8_on, std::string& err) {
        auto is_f16_tensor = [&](const std::string& name) {
            const GgufTensorInfo* t = gg.tensor(name);
            return t && t->type == GT_F16;
        };
        auto is_q8_tensor = [&](const std::string& name) {
            const GgufTensorInfo* t = gg.tensor(name);
            return t && t->type == GT_Q8_0;
        };
        bool any_f16 = is_f16_tensor("mm.0.weight") || is_f16_tensor("mm.2.weight");
        bool any_q8 = is_q8_tensor("mm.0.weight") || is_q8_tensor("mm.2.weight");
        for (int il = 0; (!any_f16 || (compact_q8_on && !any_q8)) && il < geo.layers; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!any_f16) {
                any_f16 = is_f16_tensor(p + "attn_qkv.weight") || is_f16_tensor(p + "attn_out.weight") ||
                          is_f16_tensor(p + "ffn_up.weight") || is_f16_tensor(p + "ffn_down.weight");
            }
            if (compact_q8_on && !any_q8) {
                any_q8 = is_q8_tensor(p + "attn_qkv.weight") || is_q8_tensor(p + "attn_out.weight") ||
                         is_q8_tensor(p + "ffn_up.weight") || is_q8_tensor(p + "ffn_down.weight");
            }
        }
        if (any_f16 || (compact_q8_on && any_q8)) map_file(gg);

        struct MatrixJob {
            DevW* w;
            const GgufTensorInfo* t;
            uint16_t* dst;
        };
        struct FallbackJob {
            DevW* w;
            std::string name;
        };
        std::vector<MatrixJob> jobs;
        std::vector<FallbackJob> fallback_jobs;
        jobs.reserve((size_t) geo.layers * 4 + 2);

        auto prepare_matrix = [&](DevW& w, const std::string& name) -> bool {
            const GgufTensorInfo* t = gg.tensor(name);
            if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + name; return false; }
            const size_t n = (size_t) t->nelem();
            if (d_file && t->type == GT_F16) {
                w.cols = (int) t->ne[0];
                w.rows = (int) t->ne[1];
                w.kind = K_F16;
                w.b = d_file;
                w.off = (size_t) (file_data + t->offset);
                return true;
            }
            const bool can_fast_bf16 = (t->type == GT_BF16 && t->nbytes == (uint64_t) n * 2ULL);
            const bool can_fast_q8 = (t->type == GT_Q8_0 && (n % 32 == 0) && t->nbytes == (uint64_t) (n / 32) * 34ULL);
            const bool can_fast_f16 = (t->type == GT_F16 && t->nbytes == (uint64_t) n * 2ULL);
            const int w_cols = (int) t->ne[0];
            if (compact_q8_on && d_file && can_fast_q8 && (w_cols % 32 == 0)) {
                const uint64_t fsz = gg.file_size();
                if (t->offset <= fsz && file_data <= fsz - t->offset && t->nbytes <= fsz - file_data - t->offset) {
                    w.cols = w_cols;
                    w.rows = (int) t->ne[1];
                    w.kind = K_F16;
                    w.is_q8 = true;
                    w.b = d_file;
                    w.off = 0;
                    w.q8_segs = 1;
                    w.q8_off[0] = (size_t) (file_data + t->offset);
                    w.q8_blocks[0] = (size_t) (n / 32);
                    if (n > q8_scratch_elems) q8_scratch_elems = n;
                    compact_q8_active = true;
                    return true;
                }
            }
            if (can_fast_bf16 || can_fast_q8 || can_fast_f16) {
                w.cols = (int) t->ne[0];
                w.rows = (int) t->ne[1];
                w.off = 0;
                w.b = buf(n * 2, true, err);
                if (!w.b) return false;
                jobs.push_back(MatrixJob{&w, t, (uint16_t*) [w.b contents]});
                return true;
            }
            fallback_jobs.push_back(FallbackJob{&w, name});
            return true;
        };

        layers.assign((size_t) geo.layers, DevLayer{});
        if (!prepare_matrix(mm0, "mm.0.weight") || !prepare_matrix(mm2, "mm.2.weight")) return false;
        for (int il = 0; il < geo.layers; ++il) {
            DevLayer& L = layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!prepare_matrix(L.qkv, p + "attn_qkv.weight") ||
                !prepare_matrix(L.o, p + "attn_out.weight") ||
                !prepare_matrix(L.up, p + "ffn_up.weight") ||
                !prepare_matrix(L.down, p + "ffn_down.weight"))
                return false;
        }

        std::atomic<size_t> next_job{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string first_err;
        auto record_err = [&](const std::string& e) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (first_err.empty()) first_err = e;
            failed.store(true, std::memory_order_release);
        };

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(jobs.size(), std::min<size_t>(6u, std::max<size_t>(2u, (size_t) (hw / 2))));
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        struct VecJoiner {
            std::vector<std::thread>& ts;
            ~VecJoiner() { for (auto& t : ts) if (t.joinable()) t.join(); }
        } join_workers{workers};

        const int local_bf16_mode = bf16_mode;
        for (size_t ti = 0; ti < n_threads; ++ti) {
            workers.emplace_back([&]() {
                constexpr size_t kBf16ChunkElems = 131072;   // 256 KiB per thread
                constexpr size_t kQ8ChunkBlocks = 61440;     // ~2.0 MiB per thread (61440 * 34 B)
                std::vector<uint16_t> bf16_buf;
                std::vector<uint8_t> q8_buf;
                std::string lerr;
                while (!failed.load(std::memory_order_acquire)) {
                    const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= jobs.size()) break;
                    const MatrixJob& job = jobs[idx];
                    DevW* w = job.w;
                    const GgufTensorInfo* t = job.t;
                    const size_t n = (size_t) t->nelem();
                    uint16_t* raw = job.dst;
                    if (t->type == GT_BF16) {
                        if (local_bf16_mode == BF16_TO_F16) {
                            if (bf16_buf.empty()) bf16_buf.resize(kBf16ChunkElems);
                            bool overflow = false;
                            for (size_t e0 = 0; e0 < n; e0 += kBf16ChunkElems) {
                                if (failed.load(std::memory_order_relaxed)) break;
                                const size_t ne = std::min(kBf16ChunkElems, n - e0);
                                if (!gg.pread_raw_slice(*t, (uint64_t) e0 * 2ULL, bf16_buf.data(), (uint64_t) ne * 2ULL, lerr)) {
                                    record_err(lerr);
                                    return;
                                }
                                if (!convert_bf16_to_f16_checked(bf16_buf.data(), raw + e0, ne)) {
                                    overflow = true;
                                    break;
                                }
                            }
                            if (failed.load(std::memory_order_relaxed)) return;
                            if (!overflow) {
                                w->kind = K_HF;
                            } else {
                                if (!gg.pread_raw_slice(*t, 0, raw, (uint64_t) n * 2ULL, lerr)) {
                                    record_err(lerr);
                                    return;
                                }
                                w->kind = K_BF16;
                            }
                        } else {
                            if (!gg.pread_raw_slice(*t, 0, raw, (uint64_t) n * 2ULL, lerr)) {
                                record_err(lerr);
                                return;
                            }
                            w->kind = K_BF16;
                        }
                    } else if (t->type == GT_Q8_0) {
                        if (q8_buf.empty()) q8_buf.resize(kQ8ChunkBlocks * 34);
                        const size_t n_blocks = n / 32;
                        for (size_t blk0 = 0; blk0 < n_blocks; blk0 += kQ8ChunkBlocks) {
                            if (failed.load(std::memory_order_relaxed)) return;
                            const size_t nb = std::min(kQ8ChunkBlocks, n_blocks - blk0);
                            if (!gg.pread_raw_slice(*t, (uint64_t) blk0 * 34ULL, q8_buf.data(), (uint64_t) nb * 34ULL, lerr)) {
                                record_err(lerr);
                                return;
                            }
                            convert_q8_0_to_f16(q8_buf.data(), raw + blk0 * 32, nb);
                        }
                        w->kind = K_F16;
                    } else {
                        if (!gg.pread_raw_slice(*t, 0, raw, (uint64_t) n * 2ULL, lerr)) {
                            record_err(lerr);
                            return;
                        }
                        w->kind = K_F16;
                    }
                }
            });
        }

        bool main_ok = true;
        {
            const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
            if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; main_ok = false; }
            if (main_ok) {
                std::vector<float> w0((size_t) t0->nelem()), w1;
                if (!gg.read_f32(*t0, w0.data(), err)) main_ok = false;
                if (main_ok && geo.patch_taps == 2) {
                    const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
                    w1.resize(w0.size());
                    if (!t1 || !gg.read_f32(*t1, w1.data(), err)) {
                        if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1";
                        main_ok = false;
                    } else {
                        for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
                    }
                }
                if (main_ok) {
                    patch_w = buf_from(w0.data(), w0.size() * 4, err);
                    if (!patch_w) main_ok = false;
                }
            }
        }
        if (main_ok) {
            main_ok = upload_f32(patch_b, gg, "v.patch_embd.bias", err) &&
                      upload_f32(pos, gg, "v.position_embd.weight", err) &&
                      upload_f32(post_w, gg, "v.post_ln.weight", err) &&
                      upload_f32(post_b, gg, "v.post_ln.bias", err) &&
                      upload_f32(mm0_b, gg, "mm.0.bias", err) &&
                      upload_f32(mm2_b, gg, "mm.2.bias", err);
        }
        for (int il = 0; main_ok && il < geo.layers; ++il) {
            DevLayer& L = layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            main_ok = upload_f32(L.ln1_w, gg, p + "ln1.weight", err) &&
                      upload_f32(L.ln1_b, gg, p + "ln1.bias", err) &&
                      upload_f32(L.ln2_w, gg, p + "ln2.weight", err) &&
                      upload_f32(L.ln2_b, gg, p + "ln2.bias", err) &&
                      upload_f32(L.qkv_b, gg, p + "attn_qkv.bias", err) &&
                      upload_f32(L.o_b, gg, p + "attn_out.bias", err) &&
                      upload_f32(L.up_b, gg, p + "ffn_up.bias", err) &&
                      upload_f32(L.down_b, gg, p + "ffn_down.bias", err);
        }
        for (const FallbackJob& fj : fallback_jobs) {
            if (!main_ok) break;
            main_ok = upload_matrix(*fj.w, gg, fj.name, err);
        }
        if (!main_ok) failed.store(true, std::memory_order_release);

        for (auto& t : workers) if (t.joinable()) t.join();
        if (!main_ok) return false;
        if (failed.load(std::memory_order_acquire)) {
            err = first_err.empty() ? "parallel weight load failed" : first_err;
            return false;
        }
        return true;
    }
};

VitGpu::VitGpu() : impl_(new VitGpuImpl()) {}
VitGpu::~VitGpu() = default;
size_t VitGpu::device_bytes() const { return impl_->bytes; }

bool VitGpu::available(std::string& why) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) { why = "no Metal GPU"; return false; }
        return true;
    }
}

std::string VitGpu::arch_name() { return ""; }      // (only the HIP reader checks its build's architectures)

bool VitGpu::load(const Gguf& gg, const VitGeometry& g, int device, int max_patches, std::string& err) {
    @autoreleasepool {
        using clock = std::chrono::steady_clock;
        auto ms_since = [](clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        };
        const auto load_t0 = clock::now();
        load_prof_ = VitLoadProf{};

        VitGpuImpl& m = *impl_;
        (void) device;      // one GPU on a Mac
        std::string why;
        // the Qwen family, Gemma 4, MiniCPM-V 4.7, Inkling 2 Mini, and Muse Glimmer (vit_geometry_qwen refuses the others)
        if (!vit_geometry_supported(g, why) ||
            (g.projector != "gemma4v" && !g.minicpmv() && !g.inkling() && !g.muse_glimmer() && !vit_geometry_qwen(g, why))) {
            err = "this tower is not supported: " + why;
            return false;
        }
        m.g = g;
        footprint_note("start of the load");
        m.dev = MTLCreateSystemDefaultDevice();
        if (!m.dev) { err = "no Metal GPU"; return false; }
        m.queue = [m.dev newCommandQueue];
        footprint_note("device and queue");

        const bool is_qwen = !m.gemma() && !g.minicpmv() && !g.inkling() && !g.muse_glimmer();
        const bool is_apple10 = vit_dev_supports_apple10(m.dev);
        const bool metal_autotune_off = vit_env_falsy("STRATA_METAL_AUTOTUNE");
        m.metal_autotune_off = metal_autotune_off;
        const bool no_mpp = std::getenv("STRATA_VIT_NO_MPP") != nullptr;
        const bool force_m3 = !no_mpp && vit_env_truthy("STRATA_METAL_FORCE_M3");
        const bool metal4 = (!no_mpp && !force_m3) && vit_dev_supports_metal4(m.dev);
        const char* no_mpp_fa_env = std::getenv("STRATA_VIT_NO_MPP_FA");
        const bool force_mpp_fa_on = (no_mpp_fa_env != nullptr && vit_str_ieq(no_mpp_fa_env, "0"));
        const bool force_mpp_fa_off = (no_mpp_fa_env != nullptr && !force_mpp_fa_on);
        const bool skip_mpp_fa_apple9 = (!is_apple10 && !metal_autotune_off && !force_mpp_fa_on);
        const bool no_mpp_w = std::getenv("STRATA_VIT_NO_MPP_W") != nullptr;
        const bool no_mpp_s = std::getenv("STRATA_VIT_NO_MPP_S") != nullptr;
        const bool no_mpp_pv = std::getenv("STRATA_VIT_NO_MPP_PV") != nullptr;
        const bool vit_mem = std::getenv("STRATA_VIT_MEM") != nullptr;

        // Parse weight/buffer tunables up front so overlapped weight loading sees final bf16_mode and q8_expand.
        // Apple9 keeps load_qwen_parallel's NEON-expanded F16 path for baseline M4 Qwen4 latency; Apple10 uses
        // compact zero-copy Q8_0 unless STRATA_VIT_Q8_EXPAND=1 or STRATA_METAL_AUTOTUNE=0.
        m.bf16_mode = vit_gpu_bf16_mode(std::getenv("STRATA_VIT_BF16_AS_F16"), BF16_TO_F16) == BF16_TO_F16 ? BF16_TO_F16 : BF16_STORED;
        if (const char* e = std::getenv("STRATA_VIT_Q8_EXPAND")) m.q8_expand = std::atoi(e) != 0;
        if (const char* e = std::getenv("STRATA_VIT_REF_ROUND")) m.round_out = std::atoi(e) != 0;
        if (const char* e = std::getenv("STRATA_VIT_ROWS")) { const int v = std::atoi(e); if (v >= 16) m.kRows = v; }
        if (const char* e = std::getenv("STRATA_VIT_SCORES")) { const int v = std::atoi(e); if (v >= 1) { m.kScoreElems = (size_t) v << 20; m.scores_env = true; } }
        if (const char* e = std::getenv("STRATA_VIT_SCORES_LARGE")) { const long v = std::atol(e); if (v >= 1) m.kScoreElemsLarge = (size_t) v << 20; }
        if (const char* e = std::getenv("STRATA_VIT_NPAD")) { const int v = std::atoi(e); if (v >= 8 && v % 8 == 0) m.n_pad = v; }
        if (const char* e = std::getenv("STRATA_VIT_QALIGN")) { const int v = std::atoi(e); if (v >= 1) m.q_align = v; }
        std::string mpp_why;
        if (no_mpp) mpp_why = "STRATA_VIT_NO_MPP";
        else if (force_m3) mpp_why = "STRATA_METAL_FORCE_M3";
        else if (!metal4) mpp_why = "no Metal 4 on this GPU or macOS";

        std::string cache_dir, cache_key, selftest_path;
        const bool use_disk_cache = !metal_autotune_off && !vit_mem;
        if (use_disk_cache) {
            cache_dir = vit_cache_dir();
            cache_key = vit_compute_cache_key(m.dev, metal4, is_apple10);
            selftest_path = cache_dir + "/" + cache_key + ".selftest";
            m.open_binary_archive(cache_dir, cache_key);
        }

        const bool use_a10_fast = is_apple10 && metal4 && !metal_autotune_off;
        // Hardware-tier gate: 64x128 FP32-out GEMM measured faster on M5 8c (FFN -10.5%, E2E -31 ms)
        // but 0.97x on M5 Ultra (37.8 vs 36.8 ms); fail-closed when gpu-core-count is unknown (0).
        const int gpu_cores = use_a10_fast ? metal_gpu_core_count() : 0;
        const bool allow_gemm_64x128 = use_a10_fast && is_qwen && (gpu_cores > 0 && gpu_cores <= 10);
        std::string mpp_src;
        if (use_a10_fast) {
            mpp_src.reserve(std::strlen(kVitMetalMppSrc) + 1 + std::strlen(kVitMetalA10FastSrc));
            mpp_src.append(kVitMetalMppSrc);
            mpp_src.push_back('\n');
            mpp_src.append(kVitMetalA10FastSrc);
        }
        const char* mpp_src_c = use_a10_fast ? mpp_src.c_str() : kVitMetalMppSrc;

        bool weights_loaded = false;
        if ((is_qwen || g.muse_glimmer()) && !metal_autotune_off && !vit_mem) {
            // Overlap Metal library compilation (2 background threads) with weight loading.
            id<MTLDevice> dev_cap = m.dev;
            __strong id<MTLLibrary> lib_out = nil;
            __strong id<MTLLibrary> mpp_out = nil;
            std::string lib_err, mpp_err;
            std::thread t_lib([dev_cap, &lib_out, &lib_err]() {
                @autoreleasepool {
                    lib_out = compile_metal_lib(dev_cap, kVitMetalSrc, false, lib_err);
                }
            });
            ThreadJoiner join_lib{t_lib};
            std::thread t_lib_mpp;
            if (metal4) {
                t_lib_mpp = std::thread([dev_cap, mpp_src_c, &mpp_out, &mpp_err]() {
                    @autoreleasepool {
                        mpp_out = compile_metal_lib(dev_cap, mpp_src_c, true, mpp_err);
                    }
                });
            }
            ThreadJoiner join_mpp{t_lib_mpp};

            const auto w_t0 = clock::now();
            bool w_ok = false;
            if (is_qwen) {
                w_ok = m.load_qwen_parallel(gg, g, use_a10_fast && !m.q8_expand, err);
            } else {
                m.map_file(gg);
                w_ok = m.load_muse_glimmer(gg, err);
            }
            if (w_ok && m.q8_scratch_elems > 0 && !m.d_q8_f16) {
                m.d_q8_f16 = m.buf(m.q8_scratch_elems * 2, true, err);
                if (!m.d_q8_f16) w_ok = false;
            }
            load_prof_.weights_upload_ms = ms_since(w_t0);

            if (t_lib.joinable()) t_lib.join();
            if (t_lib_mpp.joinable()) t_lib_mpp.join();
            if (!w_ok) return false;
            m.lib = lib_out;
            m.lib_mpp = mpp_out;
            if (!m.lib) {
                err = "the Metal kernels do not compile: " + (lib_err.empty() ? "unknown" : lib_err);
                return false;
            }
            if (metal4 && !m.lib_mpp) {
                mpp_why = "the tensor-op kernels do not compile (" + mpp_err.substr(0, 160) + ")";
            }
            weights_loaded = true;
            load_prof_.cuda_init_ms = std::max(0.0, ms_since(load_t0) - load_prof_.weights_upload_ms);
            footprint_note("kernels compiled and weights uploaded (overlapped)");
        } else {
            std::string lib_err;
            m.lib = compile_metal_lib(m.dev, kVitMetalSrc, false, lib_err);
            if (!m.lib) {
                err = "the Metal kernels do not compile: " + (lib_err.empty() ? "unknown" : lib_err);
                return false;
            }
            footprint_note("plain kernels compiled");
            if (vit_mem) {     // diagnostic: does any first dispatch cost the ~250 MB, or only the product kernels' (D5)?
                BytesRollback rb(m.bytes, m.work_bytes);
                std::string e;
                id<MTLBuffer> t = m.buf(4096, false, e), tb = m.buf(4096, false, e);
                const EltArgs a{0, 0, 16};
                m.go("vk_add_bias", {BO(t), BO(tb)}, &a, sizeof a, MTLSizeMake(4, 1, 1), 32);
                (void) m.finish();
                footprint_note("after one tiny vk_add_bias");
            }
            if (metal4) {
                std::string mpp_err;
                m.lib_mpp = compile_metal_lib(m.dev, mpp_src_c, true, mpp_err);
                if (!m.lib_mpp) {
                    mpp_why = "the tensor-op kernels do not compile (" + mpp_err.substr(0, 160) + ")";
                }
            }
            load_prof_.cuda_init_ms = ms_since(load_t0);
        }

        const auto st_t0 = clock::now();
        std::string w_bf, w_f16, w_s, w_pv, w_f32, w_fa, w_g64, w_fa72_v2;
        const bool minimal_qwen_selftest = is_qwen && !metal_autotune_off;
        const bool use_selftest_cache = use_disk_cache && !no_mpp && !force_m3 &&
                                        no_mpp_fa_env == nullptr && !no_mpp_w && !no_mpp_s && !no_mpp_pv;
        SelftestCache st = (m.lib_mpp && use_selftest_cache) ? load_selftest_cache(selftest_path) : SelftestCache{};
        bool st_dirty = false;

        if (m.lib_mpp) {
            m.mpp_dq_q8_t4 = use_a10_fast && (m.pipe("vm_dequant_q8_0_f16_t4") != nil);
            if (st.valid) {
                m.mpp_bf16 = st.bf16;
                m.mpp_f16 = st.f16;
            } else {
                m.mpp_bf16 = m.mpp_check("vk_gemm_bf16", "vm_gemm_bf16_64", 2, false, false, w_bf);
                m.mpp_f16 = m.mpp_check("vk_gemm_f16", "vm_gemm_f16_64", 1, false, false, w_f16);
                st.bf16 = m.mpp_bf16;
                st.f16 = m.mpp_f16;
                st.valid = true;
                st_dirty = true;
            }
            if (allow_gemm_64x128 && m.mpp_f16 && !no_mpp_w) {
                if (st.valid && st.g64x128_tested) {
                    m.mpp_gemm_64x128 = st.g64x128;
                    if (!m.mpp_gemm_64x128) w_g64 = "cached fail";
                } else {
                    m.mpp_gemm_64x128 = m.mpp_check("vk_gemm_f16", "vm_gemm_f16_64x128", 1, false, false, w_g64, 128, 70, 140, 100);
                    st.g64x128_tested = true;
                    st.g64x128 = m.mpp_gemm_64x128;
                    st_dirty = true;
                }
            }
            if (!minimal_qwen_selftest) {
                if (st.valid && st.f32_tested) {
                    m.mpp_f32 = st.f32;
                } else {
                    m.mpp_f32 = m.mpp_check("vk_gemm_f32", "vm_gemm_f32_64", 0, false, false, w_f32);
                    st.f32_tested = true;
                    st.f32 = m.mpp_f32;
                    st_dirty = true;
                }
            } else {
                m.mpp_f32 = false;
                w_f32 = "skipped (Qwen4)";
            }
            if (m.gemma()) m.gemma_qk32 = m.mpp_f32;
            if (force_mpp_fa_off) {
                m.mpp_fa = false;
                m.mpp_fa72 = false;
                m.mpp_fa72_v2 = false;
                w_fa = "STRATA_VIT_NO_MPP_FA";
            } else if (skip_mpp_fa_apple9) {
                m.mpp_fa = false;
                m.mpp_fa72 = false;
                m.mpp_fa72_v2 = false;
                w_fa = "Apple9 MMA default";
            } else {
                if (st.valid && st.fa_tested) {
                    m.mpp_fa = st.fa;
                } else {
                    m.mpp_fa = m.mpp_flash_check(w_fa);
                    st.fa_tested = true;
                    st.fa = m.mpp_fa;
                    st_dirty = true;
                }
                if (m.mpp_fa && !metal_autotune_off) {
                    if (use_a10_fast && !m.gemma()) {
                        if (st.valid && st.fa72_v2_tested) {
                            m.mpp_fa72_v2 = st.fa72_v2;
                            if (!m.mpp_fa72_v2) w_fa72_v2 = "cached fail";
                        } else {
                            m.mpp_fa72_v2 = m.mpp_flash_check_72_v2(w_fa72_v2);
                            st.fa72_v2_tested = true;
                            st.fa72_v2 = m.mpp_fa72_v2;
                            st_dirty = true;
                        }
                    }
                    if (!m.mpp_fa72_v2) {
                        if (st.valid && st.fa72_tested) {
                            m.mpp_fa72 = st.fa72;
                        } else {
                            std::string w_fa72;
                            m.mpp_fa72 = m.mpp_flash_check_72(w_fa72);
                            st.fa72_tested = true;
                            st.fa72 = m.mpp_fa72;
                            st_dirty = true;
                        }
                    }
                }
            }
        }
        if (m.gemma() && std::getenv("STRATA_VIT_QK16")) { m.gemma_qk32 = false; w_f32 = "STRATA_VIT_QK16"; }     // a diagnostic: Gemma 4's q and k in F16
        if (m.gemma())
            std::fprintf(stderr, "strata-vision: Gemma 4's q and k %s\n", m.gemma_qk32 ? "float32 (float32 tensor-op scores)" : ("F16 (" + (w_f32.empty() ? mpp_why : w_f32) + ")").c_str());
        // diagnostics: the plain kernel for one product only (STRATA_VIT_NO_MPP_W: the weight products, _S: the scores, _PV: the context)
        if (no_mpp_w) { m.mpp_bf16 = m.mpp_f16 = m.mpp_f32 = m.mpp_gemm_64x128 = false; w_bf = w_f16 = w_f32 = "STRATA_VIT_NO_MPP_W"; w_g64.clear(); }
        if (force_mpp_fa_off) { m.mpp_fa = false; m.mpp_fa72 = false; m.mpp_fa72_v2 = false; w_fa = "STRATA_VIT_NO_MPP_FA"; }
        const bool fa_allowed = (std::getenv("STRATA_VIT_NO_FA") == nullptr) && !m.gemma_qk32;
        if (fa_allowed && !m.mpp_fa) {
            if (!metal_autotune_off && g.head_dim == 72 && (g.width & 3) == 0 && m.pipe("vk_flash_attn_mma_72_kc64") != nil) {
                m.mma_fa = true;
            } else {
                m.mma_fa = (m.pipe("vk_flash_attn_mma") != nil);
            }
        }
        // Never pick scalar vk_flash_attn automatically: if neither MPP nor MMA FlashAttention is available, fall back to tiled GEMM attention.
        m.use_fa = fa_allowed && (m.mpp_fa || m.mma_fa);
        if (m.lib_mpp) {
            const bool need_tiled_attn = !minimal_qwen_selftest || !m.use_fa || m.gemma_qk32;
            if (need_tiled_attn && !no_mpp_s) {
                if (st.valid && st.s_tested) {
                    m.mpp_s = st.s;
                } else {
                    m.mpp_s = m.mpp_check("vk_gemm_s", "vm_gemm_s", 1, false, true, w_s);
                    st.s_tested = true;
                    st.s = m.mpp_s;
                    st_dirty = true;
                }
            } else if (!no_mpp_s) {
                m.mpp_s = false;
                w_s = "skipped (FA active)";
            }
            if (need_tiled_attn && !no_mpp_pv) {
                if (st.valid && st.pv_tested) {
                    m.mpp_pv = st.pv;
                } else {
                    m.mpp_pv = m.mpp_check("vk_gemm_pv", "vm_gemm_pv", 1, true, false, w_pv);
                    st.pv_tested = true;
                    st.pv = m.mpp_pv;
                    st_dirty = true;
                }
            } else if (!no_mpp_pv) {
                m.mpp_pv = false;
                w_pv = "skipped (FA active)";
            }
            if (use_selftest_cache && st_dirty) {
                save_selftest_cache(selftest_path, st);
            }
        }
        if (no_mpp_s) { m.mpp_s = false; w_s = "STRATA_VIT_NO_MPP_S"; }
        if (no_mpp_pv) { m.mpp_pv = false; w_pv = "STRATA_VIT_NO_MPP_PV"; }
        load_prof_.cublas_create_ms = ms_since(st_t0);

        auto say = [&](bool on, const std::string& w) { return on ? std::string("tensor op") : "plain" + (w.empty() ? (mpp_why.empty() ? std::string() : " (" + mpp_why + ")") : " (" + w + ")"); };
        const char* fa_mode = !m.use_fa ? "off"
                            : (m.mpp_fa ? ((m.mpp_fa72_v2 && !metal_autotune_off && !m.gemma() && g.head_dim == 72 && (g.width & 3) == 0) ? "MPP-72-v2"
                                           : (m.mpp_fa72 && !metal_autotune_off && g.head_dim == 72 && (g.width & 3) == 0) ? "MPP-72" : "MPP")
                                        : (m.mma_fa ? ((!metal_autotune_off && g.head_dim == 72 && (g.width & 3) == 0 && m.pipe("vk_flash_attn_mma_72_kc64") != nil) ? "MMA-72" : "MMA")
                                                    : "plain"));
        std::string fa_say = fa_mode;
        if (m.use_fa && m.mpp_fa && use_a10_fast && !m.gemma() && !m.mpp_fa72_v2 && !w_fa72_v2.empty()) {
            fa_say += " (v2 fallback: " + w_fa72_v2 + ")";
        }
        std::string f16_say = say(m.mpp_f16, w_f16);
        if (allow_gemm_64x128 && m.mpp_f16) {
            if (m.mpp_gemm_64x128) f16_say = "tensor op (64x128)";
            else if (!w_g64.empty()) f16_say = "tensor op (64x128 fallback: " + w_g64 + ")";
        }
        const char* q8_say = !m.compact_q8_active ? ""
                           : (m.mpp_dq_q8_t4 ? ", Q8_0 compact (t4)" : ", Q8_0 compact");
        std::fprintf(stderr, "strata-vision: Metal tower on %s; products: BF16 weights %s, F16 weights %s, F32 patch %s, FA %s, attention S %s, P*V %s%s\n",
                     [[m.dev name] UTF8String], say(m.mpp_bf16, w_bf).c_str(), f16_say.c_str(), say(m.mpp_f32, w_f32).c_str(),
                     fa_say.c_str(), say(m.mpp_s, w_s).c_str(), say(m.mpp_pv, w_pv).c_str(), q8_say);
        footprint_note("kernels compiled, self-test done");

        if (!weights_loaded) {
            const auto w_t0 = clock::now();
            m.map_file(gg);
            if (m.gemma() || g.minicpmv() || g.inkling() || g.muse_glimmer()) {
                const bool loaded = m.gemma() ? m.load_gemma(gg, err)
                                  : g.minicpmv() ? m.load_minicpm(gg, err)
                                  : g.inkling() ? m.load_inkling(gg, err)
                                                : m.load_muse_glimmer(gg, err);
                load_prof_.weights_upload_ms = ms_since(w_t0);
                if (!loaded) return false;
                if (m.q8_scratch_elems > 0 && !m.d_q8_f16) {
                    m.d_q8_f16 = m.buf(m.q8_scratch_elems * 2, true, err);
                    if (!m.d_q8_f16) return false;
                }
                footprint_note("weights uploaded");
                const auto sb_t0 = clock::now();
                const bool okg = m.size_buffers(std::max(max_patches, 16), err);
                load_prof_.size_buffers_ms = ms_since(sb_t0);
                malloc_zone_pressure_relief(nullptr, 0);
                return okg;
            }
            {
                const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
                if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
                std::vector<float> w0((size_t) t0->nelem()), w1;
                if (!gg.read_f32(*t0, w0.data(), err)) return false;
                if (g.patch_taps == 2) {
                    const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
                    w1.resize(w0.size());
                    if (!t1 || !gg.read_f32(*t1, w1.data(), err)) { if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1"; return false; }
                    for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
                }
                m.patch_w = m.buf_from(w0.data(), w0.size() * 4, err);
                if (!m.patch_w) return false;
            }
            if (!m.upload_f32(m.patch_b, gg, "v.patch_embd.bias", err) || !m.upload_f32(m.pos, gg, "v.position_embd.weight", err) ||
                !m.upload_f32(m.post_w, gg, "v.post_ln.weight", err) || !m.upload_f32(m.post_b, gg, "v.post_ln.bias", err) ||
                !m.upload_matrix(m.mm0, gg, "mm.0.weight", err) || !m.upload_f32(m.mm0_b, gg, "mm.0.bias", err) ||
                !m.upload_matrix(m.mm2, gg, "mm.2.weight", err) || !m.upload_f32(m.mm2_b, gg, "mm.2.bias", err))
                return false;
            m.layers.assign((size_t) g.layers, DevLayer{});
            for (int il = 0; il < g.layers; ++il) {
                DevLayer& L = m.layers[(size_t) il];
                const std::string p = "v.blk." + std::to_string(il) + ".";
                if (!m.upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !m.upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
                    !m.upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !m.upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                    !m.upload_matrix(L.qkv, gg, p + "attn_qkv.weight", err) || !m.upload_f32(L.qkv_b, gg, p + "attn_qkv.bias", err) ||
                    !m.upload_matrix(L.o, gg, p + "attn_out.weight", err) || !m.upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
                    !m.upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !m.upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
                    !m.upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !m.upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
                    return false;
            }
            if (m.q8_scratch_elems > 0 && !m.d_q8_f16) {
                m.d_q8_f16 = m.buf(m.q8_scratch_elems * 2, true, err);
                if (!m.d_q8_f16) return false;
            }
            load_prof_.weights_upload_ms = ms_since(w_t0);
            footprint_note("weights uploaded");
        }
        const auto sb_t0 = clock::now();
        const bool ok = m.size_buffers(std::max(max_patches, 16), err);
        load_prof_.size_buffers_ms = ms_since(sb_t0);
        footprint_note("work buffers");
        // the host copies of the weights (one matrix at a time, up to ~10 MB each) are freed by now, but macOS's allocator keeps freed large blocks in its
        // cache, where they count in the reader's footprint (87 MB at READY, RESULTS-OWN-3V.md D5): hand them back
        malloc_zone_pressure_relief(nullptr, 0);
        return ok;
    }
}

bool VitGpu::fast_warmup_psos(const VitGeometry& g, std::string& err) {
    @autoreleasepool {
        (void) err;
        VitGpuImpl& m = *impl_;
        if (m.metal_autotune_off || !m.lib || m.gemma() || g.minicpmv() || g.inkling() || m.layers.empty()) {
            return false;
        }
        auto need = [&](const char* fn) -> bool { return m.pipe(fn) != nil; };
        if (g.muse_glimmer()) {
            if (!need("vk_patches") || !need(m.mpp_f32 ? "vm_gemm_f32_64" : "vk_gemm_f32_tiled") ||
                !need("vk_muse_pos") || !need("vk_muse_gather_rows") || !need("vk_layernorm") ||
                !need("vk_muse_qkv") || !need("vk_cast") || !need("vk_res_layernorm") ||
                !need("vk_add_bias_res") || !need("vk_bias_gelu_erf_cast") ||
                !need("vk_muse_pixel_shuffle") || !need("vk_gelu_erf_cast")) {
                return false;
            }
        } else {
            if (!need("vk_patches") || !need(m.mpp_f32 ? "vm_gemm_f32_64" : "vk_gemm_f32_tiled") ||
                !need("vk_patch_post") || !need("vk_layernorm") || !need("vk_qkv_rope") ||
                !need("vk_cast") || !need("vk_res_layernorm") || !need("vk_add_bias_res") ||
                !need("vk_bias_gelu_cast") || !need("vk_add_bias")) {
                return false;
            }
        }
        if (m.round_out && !need("vk_round")) return false;

        bool has_f16 = false;
        bool has_bf16 = false;
        bool has_q8 = false;
        auto scan_w = [&](const DevW& w) {
            if (!w.b) return;
            if (w.is_q8) has_q8 = true;
            if (w.kind == K_F16 || w.kind == K_HF) has_f16 = true;
            else if (w.kind == K_BF16) has_bf16 = true;
        };
        scan_w(m.mm0);
        if (g.muse_glimmer()) scan_w(m.mm1);
        scan_w(m.mm2);
        for (const DevLayer& L : m.layers) {
            scan_w(L.qkv);
            scan_w(L.o);
            scan_w(L.up);
            scan_w(L.down);
        }
        if (has_q8) {
            if (m.mpp_dq_q8_t4) {
                if (!need("vm_dequant_q8_0_f16_t4")) {
                    m.mpp_dq_q8_t4 = false;
                    if (!need("vk_dequant_q8_0_f16")) return false;
                }
            } else if (!need("vk_dequant_q8_0_f16")) {
                return false;
            }
        }
        if (has_f16) {
            if (m.mpp_f16) {
                if (m.mpp_gemm_64x128 && !m.metal_autotune_off && m.is_qwen()) {
                    if (!need("vm_gemm_f16_64x128") || !need("vm_gemm_f16_64")) return false;
                } else {
                    if (!need("vm_gemm_f16_128") || !need("vm_gemm_f16_64")) return false;
                }
            } else if (!need("vk_gemm_f16")) {
                return false;
            }
        }
        if (has_bf16) {
            if (m.mpp_bf16) {
                if (!need("vm_gemm_bf16_128") || !need("vm_gemm_bf16_64")) return false;
            } else if (!need("vk_gemm_bf16")) {
                return false;
            }
        }
        if (m.use_fa && g.head_dim <= 128) {
            const int HD = g.head_dim, D = g.width;
            bool fa_ok = false;
            if (m.mpp_fa) {
                if (m.mpp_fa72_v2 && !m.gemma() && HD == 72 && (D & 3) == 0 &&
                    need("vm_flash_attn_72_v2") && need("vm_flash_attn_72_v2_f16out")) {
                    fa_ok = true;
                } else if (m.mpp_fa72 && HD == 72 && (D & 3) == 0 && need("vm_flash_attn_72_q64")) {
                    fa_ok = true;
                } else {
                    fa_ok = need(HD <= 64 ? "vm_flash_attn_64" : "vm_flash_attn_128");
                }
            } else if (m.mma_fa && HD == 72 && (D & 3) == 0 && need("vk_flash_attn_mma_72_kc64")) {
                fa_ok = true;
            } else if (HD <= 80 && need("vk_flash_attn_mma_80")) {
                fa_ok = true;
            } else if (need("vk_flash_attn_mma")) {
                fa_ok = true;
            } else {
                fa_ok = need("vk_flash_attn");
            }
            if (!fa_ok) return false;
        } else {
            if (!need(m.mpp_s ? "vm_gemm_s" : "vk_gemm_s") ||
                !need(m.mpp_pv ? "vm_gemm_pv" : "vk_gemm_pv") ||
                !need("vk_softmax_rows_16") || !need("vk_softmax_rows_long")) {
                return false;
            }
        }
        if (m.bin_arc_dirty) m.save_binary_archive();
        return true;
    }
}

bool VitGpu::encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    @autoreleasepool {
        VitGpuImpl& m = *impl_;
        const VitGeometry& g = m.g;
        if (m.gemma()) { const bool ok = m.encode_gemma(img, rows, nx, ny, err); if (ok && m.bin_arc_dirty) m.save_binary_archive(); return ok; }
        if (g.minicpmv()) { const bool ok = m.encode_minicpm(img, rows, nx, ny, err); if (ok && m.bin_arc_dirty) m.save_binary_archive(); return ok; }
        if (g.inkling()) { const bool ok = m.encode_inkling(img, rows, nx, ny, err); if (ok && m.bin_arc_dirty) m.save_binary_archive(); return ok; }
        if (g.muse_glimmer()) { const bool ok = m.encode_muse_glimmer(img, rows, nx, ny, err); if (ok && m.bin_arc_dirty) m.save_binary_archive(); return ok; }
        if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
        if (img.w <= 0 || img.h <= 0 || img.w % g.align() != 0 || img.h % g.align() != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
        if (g.head_dim > 96 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
        const int pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2;
        nx = pw / 2;
        ny = ph / 2;
        if (!m.size_buffers(N, err)) return false;
        m.fail.clear();
        // STRATA_VIT_PROF=1 (a diagnostic, stderr only, off by default): the time of each stage, the GPU waited for after every stage
        static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        double pt[10] = {0};
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double pmark = prof ? pclock() : 0.0;
        auto stage = [&](int i) {
            if (!prof) return;
            (void) m.finish();
            const double now = pclock();
            pt[i] += now - pmark;
            pmark = now;
        };
        const int K0 = 3 * P * P;
        {
            std::memcpy([m.d_y contents], img.chw.data(), img.chw.size() * 4);
            const PatchArgs pa{img.w, img.h, P, pw, 1, nbx, 1.0f, 0.0f};
            m.go("vk_patches", {BO(m.d_y), BO(m.d_ctx)}, &pa, sizeof pa, MTLSizeMake(N, 1, 1), 256);
        }
        stage(0);
        m.patch_gemm(N, K0, D, BO(m.d_x));
        {
            const PatchPostArgs a{g.pos_grid, pw, ph, nbx, D};
            m.go("vk_patch_post", {BO(m.d_x), BO(m.patch_b), BO(m.pos)}, &a, sizeof a, MTLSizeMake(N, 1, 1), 256);
        }
        stage(1);
        const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
        const float kq_scale = 1.0f / std::sqrt((float) HD);
        const int R = m.kRows;
        const int split_n = VitGpuImpl::split_every_for(N);
        const bool fuse_single = !prof && N <= R;
        const bool fa72_v2_on = m.use_fa && m.mpp_fa && m.mpp_fa72_v2 && !m.metal_autotune_off && !m.gemma() &&
                                HD == 72 && (D & 3) == 0 && m.pipe("vm_flash_attn_72_v2_f16out") != nil;
        for (size_t il = 0; il < m.layers.size(); ++il) {
            const DevLayer& L = m.layers[il];
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rows_c = std::min(R, N - r0);
                const NormArgs na{D, (int32_t) L.qkv.kind, g.eps};
                if (!(fuse_single && il > 0))
                    m.go("vk_layernorm", {BO(m.d_x, (size_t) r0 * D * 4), BO(L.ln1_w), BO(L.ln1_b), BO(m.d_a)}, &na, sizeof na, MTLSizeMake(rows_c, 1, 1), 256);
                m.wgemm(L.qkv, BO(m.d_a), rows_c, BO(m.d_y));
                const RopeArgs ra{r0, nbx, H, HD, theta_scale, kq_scale};
                m.go("vk_qkv_rope", {BO(m.d_y), BO(L.qkv_b), BO(m.d_q16), BO(m.d_k16), BO(m.d_v16)}, &ra, sizeof ra, MTLSizeMake(rows_c, 1, 1), 256);
            }
            stage(2);
            const bool o_fa_f16 = fa72_v2_on && N <= R && m.f16_elems >= (size_t) N * (size_t) D &&
                                  (L.o.kind == K_F16 || L.o.kind == K_HF);
            if (o_fa_f16) {
                const ViTFlashArgs fa{N, D, H, HD};
                m.go("vm_flash_attn_72_v2_f16out", {BO(m.d_q16), BO(m.d_k16), BO(m.d_v16), BO(m.d_f16)}, &fa, sizeof fa,
                     MTLSizeMake((N + 63) / 64, H, 1), 128);
            } else if (m.use_fa && HD <= 128) {
                m.attend_fa(N);
            } else {
                const int Np = (int) m.padded((size_t) N);
                int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, m.sp_elems / ((size_t) H * Np)));
                const int qa = m.align_for((size_t) N);
                if (qa > 1 && QC < N && QC >= qa) QC -= QC % qa;
                for (int q0 = 0; q0 < N; q0 += QC) {
                    const int qc = std::min(QC, N - q0);
                    // S [head][query][key] = q k^T (q carries the scale), F16
                    m.gemm("vk_gemm_s", m.mpp_s ? "vm_gemm_s" : nullptr, BO(m.d_q16, (size_t) q0 * D * 2), BO(m.d_k16), BO(m.d_S), qc, HD, N, D, D, Np,
                           (size_t) HD, (size_t) HD, (size_t) qc * Np, H);
                    stage(8);
                    const SoftmaxArgs sa{N, Np};
                    const char* sm = nullptr;
                    NSUInteger st = 256;
                    if (N <= 128) { sm = "vk_softmax_rows_2"; st = 64; }
                    else if (N <= 512) { sm = "vk_softmax_rows_8"; st = 64; }
                    else if (N <= 1024) { sm = "vk_softmax_rows_8"; st = 128; }
                    else if (N <= 4096) { sm = "vk_softmax_rows_16"; st = 256; }
                    else if (N <= 16384) { sm = "vk_softmax_rows_64"; st = 256; }
                    if (sm && [m.pipe(sm) maxTotalThreadsPerThreadgroup] < st) sm = nullptr;     // registers too few for that group here: the long-row kernel
                    if (sm) m.go(sm, {BO(m.d_S)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), st);
                    else m.go("vk_softmax_rows_long", {BO(m.d_S)}, &sa, sizeof sa, MTLSizeMake((size_t) H * qc, 1, 1), 256);
                    stage(9);
                    // context [query][head * HD + d] = P V, float32
                    m.gemm("vk_gemm_pv", m.mpp_pv ? "vm_gemm_pv" : nullptr, BO(m.d_S), BO(m.d_v16), BO(m.d_ctx, (size_t) q0 * D * 4), qc, N, HD, Np, D, D,
                           (size_t) qc * Np, (size_t) HD, (size_t) HD, H);
                }
            }
            stage(3);
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rows_c = std::min(R, N - r0);
                BO o_in(m.d_a);
                if (o_fa_f16) {
                    o_in = BO(m.d_f16);
                } else {
                    const EltArgs ca{(uint64_t) rows_c * D, (int32_t) L.o.kind, D};
                    m.go("vk_cast", {BO(m.d_ctx, (size_t) r0 * D * 4), BO(m.d_a)}, &ca, sizeof ca, MTLSizeMake(VitGpuImpl::blocks_for(ca.n), 1, 1), 256);
                }
                m.wgemm(L.o, o_in, rows_c, BO(m.d_y));
                if (fuse_single) {
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    m.go("vk_res_layernorm", {BO(m.d_x, (size_t) r0 * D * 4), BO(m.d_y), BO(L.o_b), BO(L.ln2_w), BO(L.ln2_b), BO(m.d_a)}, &na, sizeof na, MTLSizeMake(rows_c, 1, 1), 256);
                } else {
                    const EltArgs ra{0, 0, D};
                    m.go("vk_add_bias_res", {BO(m.d_x, (size_t) r0 * D * 4), BO(m.d_y), BO(L.o_b)}, &ra, sizeof ra, MTLSizeMake(rows_c, 1, 1), 256);
                }
            }
            stage(4);
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rows_c = std::min(R, N - r0);
                if (!fuse_single) {
                    const NormArgs na{D, (int32_t) L.up.kind, g.eps};
                    m.go("vk_layernorm", {BO(m.d_x, (size_t) r0 * D * 4), BO(L.ln2_w), BO(L.ln2_b), BO(m.d_a)}, &na, sizeof na, MTLSizeMake(rows_c, 1, 1), 256);
                }
                m.wgemm(L.up, BO(m.d_a), rows_c, BO(m.d_y));
                const EltArgs ga{0, (int32_t) L.down.kind, F};
                m.go("vk_bias_gelu_cast", {BO(m.d_y), BO(L.up_b), BO(m.d_f16)}, &ga, sizeof ga, MTLSizeMake(rows_c, 1, 1), 256);
                m.wgemm(L.down, BO(m.d_f16), rows_c, BO(m.d_y));
                if (fuse_single && il + 1 < m.layers.size()) {
                    const DevLayer& Ln = m.layers[il + 1];
                    const NormArgs na{D, (int32_t) Ln.qkv.kind, g.eps};
                    m.go("vk_res_layernorm", {BO(m.d_x, (size_t) r0 * D * 4), BO(m.d_y), BO(L.down_b), BO(Ln.ln1_w), BO(Ln.ln1_b), BO(m.d_a)}, &na, sizeof na, MTLSizeMake(rows_c, 1, 1), 256);
                } else {
                    const EltArgs ra{0, 0, D};
                    m.go("vk_add_bias_res", {BO(m.d_x, (size_t) r0 * D * 4), BO(m.d_y), BO(L.down_b)}, &ra, sizeof ra, MTLSizeMake(rows_c, 1, 1), 256);
                }
            }
            stage(5);
            if (split_n > 0 && ((int) il + 1) % split_n == 0) m.split();
        }
        // post norm (into the merger's input kind), then the merger on 4-patch rows, in chunks; the output rows go to the context buffer
        const int M = N / 4, RM = std::max(1, R / 4);
        for (int r0 = 0; r0 < M; r0 += RM) {
            const int rows_c = std::min(RM, M - r0);
            const NormArgs na{D, (int32_t) m.mm0.kind, g.eps};
            m.go("vk_layernorm", {BO(m.d_x, (size_t) r0 * 4 * D * 4), BO(m.post_w), BO(m.post_b), BO(m.d_a)}, &na, sizeof na, MTLSizeMake((size_t) rows_c * 4, 1, 1), 256);
            m.wgemm(m.mm0, BO(m.d_a), rows_c, BO(m.d_y));
            const EltArgs ga{0, (int32_t) m.mm2.kind, g.merger_hidden};
            m.go("vk_bias_gelu_cast", {BO(m.d_y), BO(m.mm0_b), BO(m.d_f16)}, &ga, sizeof ga, MTLSizeMake(rows_c, 1, 1), 256);
            m.wgemm(m.mm2, BO(m.d_f16), rows_c, BO(m.d_ctx, (size_t) r0 * g.out_dim * 4));
            const EltArgs ba{0, 0, g.out_dim};
            m.go("vk_add_bias", {BO(m.d_ctx, (size_t) r0 * g.out_dim * 4), BO(m.mm2_b)}, &ba, sizeof ba, MTLSizeMake(rows_c, 1, 1), 256);
        }
        std::string ferr;
        const bool ok = m.finish(&ferr);
        if (!m.fail.empty()) { err = m.fail; return false; }
        if (!ok) { err = ferr; return false; }
        if (m.bin_arc_dirty) m.save_binary_archive();
        stage(6);
        rows.resize((size_t) M * g.out_dim);
        std::memcpy(rows.data(), [m.d_ctx contents], rows.size() * 4);
        footprint_note("after a picture");
        malloc_zone_pressure_relief(nullptr, 0);     // the picture's decode and preparation buffers, freed by the caller before this one: see load()
        stage(7);
        if (prof)
            std::fprintf(stderr, "vit-prof N=%d: patch-matrix %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (S product %.2f, softmax %.2f), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                         N, pt[0], pt[1], pt[2], pt[3] + pt[8] + pt[9], pt[8], pt[9], pt[4], pt[5], pt[6], pt[7]);
        return true;
    }
}

}  // namespace strata_vit
