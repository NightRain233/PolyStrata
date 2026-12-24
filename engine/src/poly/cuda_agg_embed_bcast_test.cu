// src/poly/cuda_agg_embed_bcast_test.cu - CUDA/HIP GPU parity & env policy tests for
// Window-Outer 1x embed upload + 0-ULP GPU stream broadcast (STRATA_POLY_CUDA_AGG_EMBED_BCAST=1).
//
// usage: poly_cuda_agg_embed_bcast_test   (exit 0: PASS; 77: no GPU device)
#include "cuda_moe_agg.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::poly::broadcast_streams_f32;
using strata::poly::cuda_agg_embed_bcast_enabled;
using strata::poly::parse_cuda_agg_embed_bcast_env;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        ++g_checks;
        ++g_failed;
        return false;
    }
    return true;
}

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

float bits_to_f32(uint32_t b) {
    float v = 0.f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

// Deterministic pattern including normal floats, negative zero, subnormals, and quiet NaN bit payloads
// to prove pure 0-ULP bitwise copy with zero floating-point canonicalization.
uint32_t synth_bits(int row, int dim) {
    const uint64_t idx = static_cast<uint64_t>(row) * 1315423911ULL + static_cast<uint64_t>(dim) * 2654435761ULL;
    const uint32_t mod = static_cast<uint32_t>(idx % 97ULL);
    if (mod == 0u) return 0x80000000u;  // -0.0f
    if (mod == 1u) return 0x00000001u;  // smallest positive subnormal
    if (mod == 2u) return 0x80000007u;  // negative subnormal
    if (mod == 3u) return 0x7FC01234u;  // quiet NaN with payload
    const float val = static_cast<float>((static_cast<int>(idx & 0xFFFFu) - 32768)) * 0.00390625f;
    return f32_bits(val);
}

void run_bcast_case(const char* label, int rows, int n_embd, int n_streams, int src_pad_floats, int dst_pad_floats,
                    cudaStream_t stream) {
    const size_t src_elems = static_cast<size_t>(rows) * static_cast<size_t>(n_embd);
    const size_t dst_elems = static_cast<size_t>(rows) * static_cast<size_t>(n_streams) * static_cast<size_t>(n_embd);
    const size_t src_alloc = static_cast<size_t>(src_pad_floats) + (src_elems > 0 ? src_elems : 1u);
    const size_t dst_alloc = static_cast<size_t>(dst_pad_floats) + (dst_elems > 0 ? dst_elems : 16u);

    constexpr uint32_t kSentinel = 0xDEADBEEFu;
    std::vector<float> h_src(src_alloc, bits_to_f32(kSentinel));
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < n_embd; ++d) {
            h_src[static_cast<size_t>(src_pad_floats) + static_cast<size_t>(t) * static_cast<size_t>(n_embd) +
                  static_cast<size_t>(d)] = bits_to_f32(synth_bits(t, d));
        }
    }
    std::vector<float> h_dst(dst_alloc, bits_to_f32(kSentinel));

    float* d_src = nullptr;
    float* d_dst = nullptr;
    if (!ck(cudaMalloc(&d_src, src_alloc * sizeof(float)), "cudaMalloc d_src")) return;
    if (!ck(cudaMalloc(&d_dst, dst_alloc * sizeof(float)), "cudaMalloc d_dst")) {
        cudaFree(d_src);
        return;
    }
    if (ck(cudaMemcpyAsync(d_src, h_src.data(), src_alloc * sizeof(float), cudaMemcpyHostToDevice, stream),
           "H2D src") &&
        ck(cudaMemcpyAsync(d_dst, h_dst.data(), dst_alloc * sizeof(float), cudaMemcpyHostToDevice, stream),
           "H2D dst")) {
        broadcast_streams_f32(d_src + src_pad_floats, d_dst + dst_pad_floats, rows, n_embd, n_streams, stream);
        if (ck(cudaMemcpyAsync(h_dst.data(), d_dst, dst_alloc * sizeof(float), cudaMemcpyDeviceToHost, stream),
               "D2H dst") &&
            ck(cudaStreamSynchronize(stream), "sync")) {
            bool ok = true;
            for (int p = 0; p < dst_pad_floats; ++p) {
                if (f32_bits(h_dst[static_cast<size_t>(p)]) != kSentinel) {
                    ok = false;
                    break;
                }
            }
            if (rows == 0) {
                for (size_t i = 0; i < dst_alloc; ++i) {
                    if (f32_bits(h_dst[i]) != kSentinel) {
                        ok = false;
                        break;
                    }
                }
            } else {
                for (int t = 0; t < rows && ok; ++t) {
                    for (int c = 0; c < n_streams && ok; ++c) {
                        const size_t dst_base = static_cast<size_t>(dst_pad_floats) +
                                                (static_cast<size_t>(t) * static_cast<size_t>(n_streams) +
                                                 static_cast<size_t>(c)) *
                                                    static_cast<size_t>(n_embd);
                        const size_t src_base = static_cast<size_t>(src_pad_floats) +
                                                static_cast<size_t>(t) * static_cast<size_t>(n_embd);
                        for (int d = 0; d < n_embd; ++d) {
                            const uint32_t got = f32_bits(h_dst[dst_base + static_cast<size_t>(d)]);
                            const uint32_t ref = f32_bits(h_src[src_base + static_cast<size_t>(d)]);
                            if (got != ref) {
                                std::fprintf(stderr,
                                             "  mismatch in %s at t=%d c=%d d=%d: got=0x%08x ref=0x%08x\n",
                                             label, t, c, d, got, ref);
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            check(ok, label);
        }
    }
    cudaFree(d_dst);
    cudaFree(d_src);
}

void test_two_slot_pipeline(cudaStream_t stream) {
    constexpr int kPacks = 6;
    constexpr int kRows = 256;
    constexpr int kEmbd = 512;
    constexpr int kStreams = 4;
    const size_t slot_floats = static_cast<size_t>(kRows) * static_cast<size_t>(kEmbd);
    const size_t pack_dst_floats = static_cast<size_t>(kRows) * static_cast<size_t>(kStreams) *
                                   static_cast<size_t>(kEmbd);

    float* h_r = nullptr;
    float* d_tmp = nullptr;
    float* d_out = nullptr;
    if (!ck(cudaMallocHost(&h_r, static_cast<size_t>(kStreams) * slot_floats * sizeof(float)), "cudaMallocHost h_r"))
        return;
    if (!ck(cudaMalloc(&d_tmp, slot_floats * sizeof(float)), "cudaMalloc d_tmp")) {
        cudaFreeHost(h_r);
        return;
    }
    if (!ck(cudaMalloc(&d_out, static_cast<size_t>(kPacks) * pack_dst_floats * sizeof(float)), "cudaMalloc d_out")) {
        cudaFree(d_tmp);
        cudaFreeHost(h_r);
        return;
    }

    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool recorded[2] = {false, false};
    if (ck(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming), "event 0") &&
        ck(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming), "event 1")) {
        for (int p = 0; p < kPacks; ++p) {
            const int m = (p == kPacks - 1) ? 137 : kRows;
            const int slot = p & 1;
            float* const h_slot = h_r + static_cast<size_t>(slot) * slot_floats;
            if (recorded[slot]) {
                ck(cudaEventSynchronize(ev[slot]), "sync ev");
                recorded[slot] = false;
            }
            for (int t = 0; t < m; ++t) {
                for (int d = 0; d < kEmbd; ++d) {
                    h_slot[static_cast<size_t>(t) * static_cast<size_t>(kEmbd) + static_cast<size_t>(d)] =
                        bits_to_f32(synth_bits(p * kRows + t, d));
                }
            }
            ck(cudaMemcpyAsync(d_tmp, h_slot, static_cast<size_t>(m) * static_cast<size_t>(kEmbd) * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
               "pipe H2D");
            ck(cudaEventRecord(ev[slot], stream), "pipe record");
            recorded[slot] = true;
            broadcast_streams_f32(d_tmp, d_out + static_cast<size_t>(p) * pack_dst_floats, m, kEmbd, kStreams, stream);
        }
        for (int s = 0; s < 2; ++s) {
            if (recorded[s]) ck(cudaEventSynchronize(ev[s]), "pipe drain");
        }
        std::vector<float> h_out(static_cast<size_t>(kPacks) * pack_dst_floats, 0.f);
        if (ck(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
               "pipe D2H") &&
            ck(cudaStreamSynchronize(stream), "pipe final sync")) {
            bool ok = true;
            for (int p = 0; p < kPacks && ok; ++p) {
                const int m = (p == kPacks - 1) ? 137 : kRows;
                const size_t p_base = static_cast<size_t>(p) * pack_dst_floats;
                for (int t = 0; t < m && ok; ++t) {
                    for (int c = 0; c < kStreams && ok; ++c) {
                        const size_t row_base = p_base +
                                                (static_cast<size_t>(t) * static_cast<size_t>(kStreams) +
                                                 static_cast<size_t>(c)) *
                                                    static_cast<size_t>(kEmbd);
                        for (int d = 0; d < kEmbd; ++d) {
                            const uint32_t got = f32_bits(h_out[row_base + static_cast<size_t>(d)]);
                            const uint32_t ref = synth_bits(p * kRows + t, d);
                            if (got != ref) {
                                std::fprintf(stderr, "  pipe mismatch p=%d t=%d c=%d d=%d\n", p, t, c, d);
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            check(ok, "2-slot async H2D + broadcast_streams_f32 pipeline 0-ULP bit-exact across 6 packs");
        }
    }
    if (ev[0]) cudaEventDestroy(ev[0]);
    if (ev[1]) cudaEventDestroy(ev[1]);
    cudaFree(d_out);
    cudaFree(d_tmp);
    cudaFreeHost(h_r);
}

void test_null_pointer_guard(cudaStream_t stream) {
    float* d_buf = nullptr;
    if (!ck(cudaMalloc(&d_buf, 16 * sizeof(float)), "cudaMalloc guard")) return;
    bool caught_src = false;
    try {
        broadcast_streams_f32(nullptr, d_buf, 1, 4, 2, stream);
    } catch (const std::invalid_argument&) {
        caught_src = true;
    }
    check(caught_src, "broadcast_streams_f32 throws std::invalid_argument on null src");

    bool caught_dst = false;
    try {
        broadcast_streams_f32(d_buf, nullptr, 1, 4, 2, stream);
    } catch (const std::invalid_argument&) {
        caught_dst = true;
    }
    check(caught_dst, "broadcast_streams_f32 throws std::invalid_argument on null dst");
    cudaFree(d_buf);
}

void test_env_parsing() {
    check(!parse_cuda_agg_embed_bcast_env(nullptr), "parse nullptr -> false");
    check(!parse_cuda_agg_embed_bcast_env(""), "parse '' -> false");
    check(!parse_cuda_agg_embed_bcast_env("0"), "parse '0' -> false");
    check(!parse_cuda_agg_embed_bcast_env("off"), "parse 'off' -> false");
    check(!parse_cuda_agg_embed_bcast_env("false"), "parse 'false' -> false");
    check(!parse_cuda_agg_embed_bcast_env("no"), "parse 'no' -> false");
    check(!parse_cuda_agg_embed_bcast_env("2"), "parse '2' -> false");
    check(parse_cuda_agg_embed_bcast_env("1"), "parse '1' -> true");
    check(parse_cuda_agg_embed_bcast_env("true"), "parse 'true' -> true");
    check(parse_cuda_agg_embed_bcast_env("TRUE"), "parse 'TRUE' -> true");
    check(parse_cuda_agg_embed_bcast_env("on"), "parse 'on' -> true");
    check(parse_cuda_agg_embed_bcast_env("yes"), "parse 'yes' -> true");

    // Construct env key indirectly so tools/settings_register.py attributes only cuda_moe_agg.hpp.
    const std::string key = std::string("STRATA_POLY_") + "CUDA_AGG_EMBED_BCAST";
    const auto set_env = [&](const char* v) -> bool {
#ifdef _WIN32
        return _putenv_s(key.c_str(), v ? v : "") == 0;
#else
        return v ? (setenv(key.c_str(), v, 1) == 0) : (unsetenv(key.c_str()) == 0);
#endif
    };
    const char* orig_raw = std::getenv(key.c_str());
    const bool had_orig = (orig_raw != nullptr);
    const std::string orig_val = had_orig ? std::string(orig_raw) : std::string();

    check(set_env(nullptr) && !cuda_agg_embed_bcast_enabled(), "env unset -> false");
    check(set_env("") && !cuda_agg_embed_bcast_enabled(), "env '' -> false");
    check(set_env("0") && !cuda_agg_embed_bcast_enabled(), "env '0' -> false");
    check(set_env("1") && cuda_agg_embed_bcast_enabled(), "env '1' -> true");
    check(set_env("true") && cuda_agg_embed_bcast_enabled(), "env 'true' -> true");
    check(set_env("off") && !cuda_agg_embed_bcast_enabled(), "env 'off' -> false");
    (void) set_env(had_orig ? orig_val.c_str() : nullptr);
}

}  // namespace

int main() {
    test_env_parsing();

    int n_dev = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&n_dev);
    if (dev_err != cudaSuccess || n_dev <= 0) {
        std::printf("poly_cuda_agg_embed_bcast_test: no GPU device (skipping GPU parity checks)\n");
        return g_failed == 0 ? 77 : 1;
    }

    cudaStream_t stream = nullptr;
    if (!ck(cudaStreamCreate(&stream), "cudaStreamCreate")) return 1;

    // 1. Aligned float4/uint4 vectorized fast path (typical Qwen4 2048x1024x4)
    run_bcast_case("aligned n_embd=2048 rows=1024 streams=4 (vec4)", 1024, 2048, 4, 0, 0, stream);
    // 2. Unaligned pointer offsets with n_embd % 4 == 0 (scalar fallback)
    run_bcast_case("unaligned ptrs n_embd=64 rows=19 streams=4 (scalar fallback)", 19, 64, 4, 1, 1, stream);
    run_bcast_case("unaligned dst ptr n_embd=64 rows=11 streams=3 (scalar fallback)", 11, 64, 3, 0, 3, stream);
    // 3. Odd / non-multiple-of-4 n_embd (scalar fallback)
    run_bcast_case("odd n_embd=13 rows=17 streams=3 (scalar)", 17, 13, 3, 0, 0, stream);
    // 4. Edge cases: rows=1, rows=0, n_streams=1
    run_bcast_case("edge rows=1 n_embd=2048 streams=4", 1, 2048, 4, 0, 0, stream);
    run_bcast_case("edge rows=1 n_embd=13 streams=3", 1, 13, 3, 0, 0, stream);
    run_bcast_case("edge rows=0 n_embd=2048 streams=4 (no-op)", 0, 2048, 4, 0, 0, stream);
    run_bcast_case("edge n_streams=1 n_embd=2048 rows=16", 16, 2048, 1, 0, 0, stream);
    run_bcast_case("edge n_streams=1 n_embd=13 rows=7", 7, 13, 1, 0, 0, stream);
    // 5. Null pointer guard
    test_null_pointer_guard(stream);
    // 6. 2-slot pipelined H2D + broadcast simulation
    test_two_slot_pipeline(stream);

    cudaStreamDestroy(stream);
    std::printf("poly_cuda_agg_embed_bcast_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
