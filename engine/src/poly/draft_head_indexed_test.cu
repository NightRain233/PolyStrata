// Indexed draft logits against native MMVQ / floating GEMV on an independently gathered matrix.
// --bench HEAD.q6_k draft_vocab.bin uses the raw 248320 x 2048 GGUF tensor payload.
#include "bf16_wide_gemv.hpp"
#include "draft_head_q4.hpp"
#include "wide_mmvq.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace strata::poly;
namespace kernels = strata::kernels;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <typename T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

#if defined(STRATA_USE_HIP)
void check_bf16_hip_rel_parity(const std::vector<float>& gathered, const std::vector<float>& indexed,
                               const char* tag, int width, int m) {
    // On HIP, gemv_bf16() dispatches k-rotated gemv_hip_vec_kernel whereas indexed_bf16_vec8_head uses
    // unrotated reverse-FMA reduction; verify <= 1e-5 relative agreement here and 0-ULP graph vs eager separately.
    for (size_t i = 0; i < gathered.size(); ++i) {
        const float ae = std::fabs(indexed[i] - gathered[i]);
        const float re = ae / std::max(1.0f, std::fabs(gathered[i]));
        if (!std::isfinite(indexed[i]) || re > 1e-5f) {
            std::fprintf(stderr, "bf16 hip %s mismatch width=%d m=%d index=%zu gathered=%a indexed=%a rel=%.3e\n",
                         tag, width, m, i, gathered[i], indexed[i], re);
            throw std::runtime_error("indexed/gathered parity");
        }
    }
}
#endif

struct WideGemvOverrideGuard {
    explicit WideGemvOverrideGuard(int mode) { cuda_bf16_wide_gemv_override(mode); }
    ~WideGemvOverrideGuard() { cuda_bf16_wide_gemv_override(-1); }
};

struct WideFastN64Guard {
    explicit WideFastN64Guard(int mode) { strata::poly::wide_mmvq::wide_fast_n64_override(mode); }
    ~WideFastN64Guard() { strata::poly::wide_mmvq::wide_fast_n64_override(-1); }
};

struct WideQ6kR128Guard {
    explicit WideQ6kR128Guard(int mode) { strata::poly::wide_mmvq::wide_q6k_r128_override(mode); }
    ~WideQ6kR128Guard() { strata::poly::wide_mmvq::wide_q6k_r128_override(-1); }
};

void run(int type, int width, const char* head_file, const char* vocab_file, cudaStream_t st) {
    const int max_cols = head_file ? 8 : 32;
    const int full = head_file ? 248320 : 271;
    const bool floating = type == 0 || type == 1 || type == 30;
    const size_t rb = floating ? width * (type == 0 ? 4 : 2) : kernels::native_mmvq_weight_bytes(type, width, 1);
    std::vector<uint8_t> weights(size_t(full) * rb);
    std::mt19937 rng(109);
    std::vector<int32_t> ids;
    if (head_file) {
        std::ifstream f(head_file, std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(weights.data()), weights.size()) || f.peek() != EOF)
            throw std::runtime_error("invalid raw Q6_K head file");
        std::string err;
        if (!load_draft_vocab_file(vocab_file, full, ids, err)) throw std::runtime_error(err);
    } else {
        ids.resize(full);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(133);
        for (auto& b : weights) b = static_cast<uint8_t>(rng());
        if (floating) {
            for (int i = 0; i < full * width; ++i) {
                const float v = std::uniform_real_distribution<float>(-1, 1)(rng);
                if (type == 0) std::memcpy(weights.data() + 4 * i, &v, 4);
                else {
                    uint32_t bits;
                    std::memcpy(&bits, &v, 4);
                    const uint16_t h = type == 1 ? __half_as_ushort(__float2half(v)) : uint16_t(bits >> 16);
                    std::memcpy(weights.data() + 2 * i, &h, 2);
                }
            }
        } else {
            const int block = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
            for (size_t i = 0; i < weights.size(); i += block) {
                // Keep the block multipliers finite and vary both scale and offset.
                for (int j = 0; j < (type == 12 || type == 13 ? 2 : 1); ++j) {
                    const auto h = __float2half(std::uniform_real_distribution<float>(0.0002f, 0.015f)(rng));
                    std::memcpy(weights.data() + i + (type == 14 ? 208 : 2 * j), &h, 2);
                }
            }
        }
    }
    const int count = (int)ids.size();
    Buffer<uint8_t> w(weights.size()), gathered(count * rb), xq(max_cols * kernels::native_q8_1_bytes(width));
    Buffer<int32_t> map(count);
    Buffer<float> x(max_cols * width), ref(size_t(max_cols) * full), indexed(size_t(max_cols) * count);
    check(cudaMemcpyAsync(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(map.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    q4_draft_head_gather_rows(w.p, rb, map.p, count, gathered.p, st);
    std::vector<float> acts(max_cols * width);
    for (float& f : acts) f = std::normal_distribution<float>()(rng);
    check(cudaMemcpyAsync(x.p, acts.data(), acts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    kernels::native_quantize_q8_1(x.p, xq.p, width, max_cols, st);
    Buffer<float> half_ref(type == 1 ? size_t(count) * width : 1);
    if (type == 1) {
        std::vector<float> decoded(size_t(count) * width);
        for (int i = 0; i < count; ++i)
            for (int j = 0; j < width; ++j) {
                __half h;
                std::memcpy(&h, weights.data() + ids[i] * rb + 2 * j, 2);
                decoded[size_t(i) * width + j] = __half2float(h);
            }
        check(cudaMemcpyAsync(half_ref.p, decoded.data(), decoded.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaStreamSynchronize(st));
    }
    const size_t q8_row = kernels::native_q8_1_bytes(width);
    const std::vector<int> col_counts = head_file
                                            ? std::vector<int>{1, 2, 4, 8}
                                            : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 24, 32};
    for (int m : col_counts) {
        const auto launch = [&](int mode) {
            if (mode == 2) {
                q4_draft_head_indexed_gemv(w.p, type, map.p, x.p, xq.p, indexed.p, width, count, m, st);
                return;
            }
            if (mode == 4) {
                q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, indexed.p, width, count, m, st);
                return;
            }
            const void* matrix = mode == 1 ? gathered.p : w.p;
            const int rows = mode == 3 ? 131072 : mode == 0 ? full : count;
            if (!floating) {
                for (int c0 = 0; c0 < m; c0 += 8) {
                    const int chunk = std::min(8, m - c0);
                    kernels::native_mmvq(type, matrix, xq.p + size_t(c0) * q8_row,
                                         ref.p + size_t(c0) * size_t(rows), width, rows, chunk, st);
                }
            } else if (type == 30) {
                for (int c0 = 0; c0 < m; c0 += 8) {
                    const int chunk = std::min(8, m - c0);
                    gemv_bf16(static_cast<const uint16_t*>(matrix), x.p + size_t(c0) * size_t(width),
                              ref.p + size_t(c0) * size_t(rows), width, rows, rows, chunk, st);
                }
            } else {
                gemv_f32(type == 1 ? half_ref.p : static_cast<const float*>(matrix), x.p, ref.p, width, rows, rows, m, st);
            }
        };
        launch(1);
        check(cudaMemsetAsync(indexed.p, 0, size_t(count) * size_t(m) * sizeof(float), st));
        check(cudaStreamSynchronize(st));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        launch(2);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphLaunch(exec, st));
        check(cudaStreamSynchronize(st));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        std::vector<float> a(size_t(count) * m), b(a.size());
        check(cudaMemcpy(a.data(), ref.p, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), indexed.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
#if defined(STRATA_USE_HIP)
        if (type == 30) {
            check_bf16_hip_rel_parity(a, b, "run", width, m);
            check(cudaMemsetAsync(indexed.p, 0, size_t(count) * size_t(m) * sizeof(float), st));
            launch(2);
            check(cudaStreamSynchronize(st));
            std::vector<float> eager(a.size());
            check(cudaMemcpy(eager.data(), indexed.p, eager.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(b.data(), eager.data(), b.size() * sizeof(float)) != 0) {
                const auto first = std::mismatch(b.begin(), b.end(), eager.begin(), [](float left, float right) {
                    return std::memcmp(&left, &right, sizeof(float)) == 0;
                });
                std::fprintf(stderr, "bf16 hip graph/eager mismatch width=%d m=%d index=%zu graph=%a eager=%a\n",
                             width, m, size_t(first.first - b.begin()), *first.first, *first.second);
                throw std::runtime_error("indexed graph/eager parity");
            }
        } else
#endif
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
            const auto first = std::mismatch(a.begin(), a.end(), b.begin(), [](float left, float right) {
                return std::memcmp(&left, &right, sizeof(float)) == 0;
            });
            std::fprintf(stderr, "bit mismatch type=%d width=%d m=%d index=%zu gathered=%a indexed=%a\n",
                         type, width, m, size_t(first.first - a.begin()), *first.first, *first.second);
            throw std::runtime_error("indexed/gathered parity");
        }
        if (head_file) {
            launch(4);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(b.data(), indexed.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_abs = 0.0f, max_rel = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                const float ae = std::fabs(b[i] - a[i]);
                const float re = ae / std::max(1.0f, std::fabs(a[i]));
                max_abs = std::max(max_abs, ae);
                max_rel = std::max(max_rel, re);
                if (!std::isfinite(b[i]) || re > 2e-4f) {
                    std::fprintf(stderr, "fast_tc mismatch m=%d i=%zu ref=%.6g got=%.6g rel=%.3e\n",
                                 m, i, a[i], b[i], re);
                    throw std::runtime_error("fast_tc parity");
                }
            }
            cudaEvent_t begin, end;
            check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
            std::array<std::vector<float>, 5> times;
            for (int r = 0; r < 16; ++r) {
                for (int j = 0; j < 5; ++j) {
                    const int mode = (r + j) % 5;
                    check(cudaEventRecord(begin, st));
                    for (int i = 0; i < 8; ++i) launch(mode);
                    check(cudaEventRecord(end, st)); check(cudaEventSynchronize(end));
                    float ms;
                    check(cudaEventElapsedTime(&ms, begin, end));
                    if (r) times[mode].push_back(ms / 8);
                }
            }
            check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
            for (auto& t : times) std::sort(t.begin(), t.end());
            std::printf("Q6_K m=%d median_ms full=%.6f gathered=%.6f indexed=%.6f fast_tc=%.6f prefix=%.6f "
                        "(speedup=%.2fx max_abs=%.2e max_rel=%.2e)\n",
                        m, times[0][7], times[1][7], times[2][7], times[4][7], times[3][7],
                        times[2][7] / std::max(1e-9f, times[4][7]), max_abs, max_rel);
        }
    }
    std::vector<uint8_t> after(weights.size());
    check(cudaMemcpy(after.data(), w.p, after.size(), cudaMemcpyDeviceToHost));
    if (after != weights) throw std::runtime_error("target weight bytes changed");
    std::printf("PASS type=%d width=%d indexed logits, graph replay and source bytes\n", type, width);
}

void run_fast_tc(int type, int width, int count, bool bench, cudaStream_t st) {
    constexpr int max_cols = 32;
    const int full = std::max(count + 138, count * 2);
    const size_t rb = kernels::native_mmvq_weight_bytes(type, width, 1);
    std::vector<uint8_t> weights(size_t(full) * rb);
    std::mt19937 rng(409 + type * 31 + width + count);
    std::vector<int32_t> ids(full);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(count);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    const int block = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    for (size_t i = 0; i < weights.size(); i += block) {
        for (int j = 0; j < (type == 12 || type == 13 ? 2 : 1); ++j) {
            const auto h = __float2half(std::uniform_real_distribution<float>(0.0002f, 0.015f)(rng));
            std::memcpy(weights.data() + i + (type == 14 ? 208 : 2 * j), &h, 2);
        }
    }
    Buffer<uint8_t> w(weights.size()), w_shift(weights.size() + 16), gathered(size_t(count) * rb),
        xq(max_cols * kernels::native_q8_1_bytes(width));
    Buffer<int32_t> map(count);
    Buffer<float> x(size_t(max_cols) * width), ref(size_t(max_cols) * count), fast_out(size_t(max_cols) * count),
        graph_out(size_t(max_cols) * count);
    check(cudaMemcpyAsync(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w_shift.p + 2, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(map.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    q4_draft_head_gather_rows(w.p, rb, map.p, count, gathered.p, st);
    std::vector<float> acts(size_t(max_cols) * width);
    for (float& f : acts) f = std::normal_distribution<float>()(rng);
    check(cudaMemcpyAsync(x.p, acts.data(), acts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    kernels::native_quantize_q8_1(x.p, xq.p, width, max_cols, st);

    const size_t q8_row = kernels::native_q8_1_bytes(width);
    const std::vector<int> ms = bench
                                    ? std::vector<int>{1, 2, 4, 8, 16, 32}
                                    : std::vector<int>{1, 2, 3, 4, 7, 8, 9, 16, 24, 32};
    float worst_abs = 0.0f, worst_rel = 0.0f;
    for (int m : ms) {
        const size_t n_out = size_t(count) * size_t(m);
        for (int c0 = 0; c0 < m; c0 += 8) {
            const int chunk = std::min(8, m - c0);
            kernels::native_mmvq(type, gathered.p, xq.p + size_t(c0) * q8_row,
                                 ref.p + size_t(c0) * size_t(count), width, count, chunk, st);
        }
        check(cudaMemsetAsync(fast_out.p, 0, n_out * sizeof(float), st));
        q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, fast_out.p, width, count, m, st);
        check(cudaStreamSynchronize(st));

        std::vector<float> a(n_out), b(n_out), c(n_out);
        check(cudaMemcpy(a.data(), ref.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), fast_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        if (m == 1 && std::memcmp(a.data(), b.data(), n_out * sizeof(float)) != 0)
            throw std::runtime_error("fast_tc m=1 fallback must be bit-exact");
        if (m == 9 && std::memcmp(a.data() + size_t(8) * size_t(count),
                                  b.data() + size_t(8) * size_t(count),
                                  size_t(count) * sizeof(float)) != 0)
            throw std::runtime_error("fast_tc m=9 tail chunk==1 fallback must be bit-exact");
        double sum_sq = 0.0, diff_sq = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const double ai = static_cast<double>(a[i]);
            const double di = static_cast<double>(b[i]) - ai;
            sum_sq += ai * ai;
            diff_sq += di * di;
        }
        const float rms_a = n_out > 0 ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n_out))) : 0.0f;
        const double rel_l2 = (sum_sq > 0.0) ? std::sqrt(diff_sq / sum_sq) : std::sqrt(diff_sq);
        const float scale_floor = std::max(1.0f, rms_a);
        for (size_t i = 0; i < n_out; ++i) {
            const float ae = std::fabs(b[i] - a[i]);
            const float re = ae / std::max(scale_floor, std::fabs(a[i]));
            worst_abs = std::max(worst_abs, ae);
            worst_rel = std::max(worst_rel, re);
            if (!std::isfinite(b[i]) || re > 2e-5f) {
                std::fprintf(stderr, "fast_tc mismatch type=%d width=%d count=%d m=%d idx=%zu ref=%.6g got=%.6g rms=%.6g rel=%.3e rel_l2=%.3e\n",
                             type, width, count, m, i, a[i], b[i], rms_a, re, rel_l2);
                throw std::runtime_error("fast_tc parity");
            }
        }
        if (rel_l2 >= 1e-5) {
            std::fprintf(stderr, "fast_tc rel_l2 mismatch type=%d width=%d count=%d m=%d rel_l2=%.3e rms=%.6g\n",
                         type, width, count, m, rel_l2, rms_a);
            throw std::runtime_error("fast_tc rel_l2 parity");
        }

        // Exercise 2-byte-aligned (!aligned16) weight pointer on both fast_tc and direct scalar/Turing fallback
        if (m == 1 || m == 4 || m == 8 || m == 16 || m == 32) {
            check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
            q4_draft_head_indexed_gemv_fast(w_shift.p + 2, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(b.data(), c.data(), n_out * sizeof(float)) != 0) {
                std::fprintf(stderr, "fast_tc +2B unaligned mismatch type=%d width=%d count=%d m=%d\n",
                             type, width, count, m);
                throw std::runtime_error("fast_tc unaligned +2B parity");
            }
            check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
            q4_draft_head_indexed_gemv(w_shift.p + 2, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), c.data(), n_out * sizeof(float)) != 0) {
                std::fprintf(stderr, "indexed_gemv +2B unaligned mismatch type=%d width=%d count=%d m=%d\n",
                             type, width, count, m);
                throw std::runtime_error("indexed_gemv unaligned +2B parity");
            }
        }

        // CUDA Graph capture + 3x replay bit-exactness against eager fast_tc output
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int rep = 0; rep < 3; ++rep) {
            check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
            check(cudaGraphLaunch(exec, st));
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(b.data(), c.data(), n_out * sizeof(float)) != 0) {
                std::fprintf(stderr, "fast_tc graph replay mismatch type=%d width=%d count=%d m=%d rep=%d\n",
                             type, width, count, m, rep);
                throw std::runtime_error("fast_tc graph replay parity");
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));

        if (bench) {
            cudaEvent_t begin, end;
            check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
            std::vector<float> t_scalar, t_fast;
            for (int r = 0; r < 16; ++r) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool use_fast = ((r + pass) & 1) != 0;
                    check(cudaEventRecord(begin, st));
                    for (int i = 0; i < 8; ++i) {
                        if (use_fast)
                            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, fast_out.p, width, count, m, st);
                        else
                            q4_draft_head_indexed_gemv(w.p, type, map.p, x.p, xq.p, fast_out.p, width, count, m, st);
                    }
                    check(cudaEventRecord(end, st));
                    check(cudaEventSynchronize(end));
                    float ms_el = 0.0f;
                    check(cudaEventElapsedTime(&ms_el, begin, end));
                    if (r) (use_fast ? t_fast : t_scalar).push_back(ms_el / 8.0f);
                }
            }
            check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
            std::sort(t_scalar.begin(), t_scalar.end());
            std::sort(t_fast.begin(), t_fast.end());
            const float med_s = t_scalar[t_scalar.size() / 2];
            const float med_f = t_fast[t_fast.size() / 2];
            std::printf("BENCH type=%d count=%d width=%d m=%d scalar_ms=%.6f fast_tc_ms=%.6f speedup=%.2fx\n",
                        type, count, width, m, med_s, med_f, med_s / std::max(1e-9f, med_f));
        }
    }
    std::vector<uint8_t> after(weights.size());
    check(cudaMemcpy(after.data(), w.p, after.size(), cudaMemcpyDeviceToHost));
    if (after != weights) throw std::runtime_error("fast_tc modified target weights");
    std::printf("PASS fast_tc type=%d width=%d count=%d (max_abs=%.2e max_rel=%.2e, 3x graph replay exact)\n",
                type, width, count, worst_abs, worst_rel);
}

void run_fast_tc_n64(int type, int width, int count, cudaStream_t st) {
    constexpr int max_cols = 32;
    const int full = std::max(count + 138, count * 2);
    const size_t rb = kernels::native_mmvq_weight_bytes(type, width, 1);
    std::vector<uint8_t> weights(size_t(full) * rb);
    std::mt19937 rng(917 + type * 41 + width + count);
    std::vector<int32_t> ids(full);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(count);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    const int block = type == 12 ? 144 : type == 13 ? 176 : 210;
    for (size_t i = 0; i < weights.size(); i += block) {
        for (int j = 0; j < (type == 12 || type == 13 ? 2 : 1); ++j) {
            const auto h = __float2half(std::uniform_real_distribution<float>(0.0002f, 0.015f)(rng));
            std::memcpy(weights.data() + i + (type == 14 ? 208 : 2 * j), &h, 2);
        }
    }
    Buffer<uint8_t> w(weights.size()), w_shift(weights.size() + 16),
        xq(max_cols * kernels::native_q8_1_bytes(width));
    Buffer<int32_t> map(count);
    Buffer<float> x(size_t(max_cols) * width), off_out(size_t(max_cols) * count),
        on_out(size_t(max_cols) * count), graph_out(size_t(max_cols) * count);
    check(cudaMemcpyAsync(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w_shift.p + 2, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(map.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    std::vector<float> acts(size_t(max_cols) * width);
    for (float& f : acts) f = std::normal_distribution<float>()(rng);
    check(cudaMemcpyAsync(x.p, acts.data(), acts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    kernels::native_quantize_q8_1(x.p, xq.p, width, max_cols, st);

    float worst_abs = 0.0f;
    double worst_rel_l2 = 0.0;
    for (int m : {1, 8, 9, 13, 15, 16, 17, 24, 32}) {
        const size_t n_out = size_t(count) * size_t(m);
        check(cudaMemsetAsync(off_out.p, 0, n_out * sizeof(float), st));
        check(cudaMemsetAsync(on_out.p, 0, n_out * sizeof(float), st));
        {
            WideFastN64Guard g_off(0);
            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, off_out.p, width, count, m, st);
        }
        {
            WideFastN64Guard g_on(1);
            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, on_out.p, width, count, m, st);
        }
        check(cudaStreamSynchronize(st));

        std::vector<float> a(n_out), b(n_out), c(n_out);
        check(cudaMemcpy(a.data(), off_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), on_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));

        if (m <= 8 && std::memcmp(a.data(), b.data(), n_out * sizeof(float)) != 0)
            throw std::runtime_error("fast_tc_n64 cols<=8 must stay bit-exact vs n64=0");
        if (m == 17 && std::memcmp(a.data() + size_t(16) * size_t(count),
                                   b.data() + size_t(16) * size_t(count),
                                   size_t(count) * sizeof(float)) != 0)
            throw std::runtime_error("fast_tc_n64 m=17 tail chunk==1 must be bit-exact vs n64=0");

        double sum_sq = 0.0, diff_sq = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const float ae = std::fabs(b[i] - a[i]);
            worst_abs = std::max(worst_abs, ae);
            if (!std::isfinite(b[i]) || ae >= 1e-3f) {
                std::fprintf(stderr, "fast_tc_n64 mismatch type=%d width=%d count=%d m=%d idx=%zu off=%.6g on=%.6g abs=%.3e\n",
                             type, width, count, m, i, a[i], b[i], ae);
                throw std::runtime_error("fast_tc_n64 max_abs parity");
            }
            const double ai = static_cast<double>(a[i]);
            const double di = static_cast<double>(b[i]) - ai;
            sum_sq += ai * ai;
            diff_sq += di * di;
        }
        const double rel_l2 = (sum_sq > 0.0) ? std::sqrt(diff_sq / sum_sq) : std::sqrt(diff_sq);
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
        if (rel_l2 >= 1e-4) {
            std::fprintf(stderr, "fast_tc_n64 rel_l2 mismatch type=%d width=%d count=%d m=%d rel_l2=%.3e\n",
                         type, width, count, m, rel_l2);
            throw std::runtime_error("fast_tc_n64 rel_l2 parity");
        }

        if (m == 9 || m == 15 || m == 16) {
            WideFastN64Guard g_on(1);
            check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
            q4_draft_head_indexed_gemv_fast(w_shift.p + 2, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(b.data(), c.data(), n_out * sizeof(float)) != 0)
                throw std::runtime_error("fast_tc_n64 +2B unaligned parity");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
            check(cudaStreamEndCapture(st, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));
            for (int rep = 0; rep < 3; ++rep) {
                check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
                check(cudaGraphLaunch(exec, st));
                check(cudaStreamSynchronize(st));
                check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(b.data(), c.data(), n_out * sizeof(float)) != 0)
                    throw std::runtime_error("fast_tc_n64 graph replay parity");
            }
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
    }
    std::printf("PASS fast_tc_n64 type=%d width=%d count=%d (max_abs=%.2e rel_l2=%.2e, +2B & 3x graph exact)\n",
                type, width, count, worst_abs, worst_rel_l2);
}

void run_fast_tc_r128(int type, int width, int count, cudaStream_t st) {
    constexpr int max_cols = 65;
    const int full = std::max(count + 138, count * 2);
    const size_t rb = kernels::native_mmvq_weight_bytes(type, width, 1);
    std::vector<uint8_t> weights(size_t(full) * rb);
    std::mt19937 rng(1213 + type * 53 + width + count);
    std::vector<int32_t> ids(full);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(count);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    const int block = type == 12 ? 144 : type == 13 ? 176 : 210;
    for (size_t i = 0; i < weights.size(); i += block) {
        for (int j = 0; j < (type == 12 || type == 13 ? 2 : 1); ++j) {
            const auto h = __float2half(std::uniform_real_distribution<float>(0.0002f, 0.015f)(rng));
            std::memcpy(weights.data() + i + (type == 14 ? 208 : 2 * j), &h, 2);
        }
    }
    Buffer<uint8_t> w(weights.size()), w_shift(weights.size() + 16),
        xq(max_cols * kernels::native_q8_1_bytes(width));
    Buffer<int32_t> map(count);
    Buffer<float> x(size_t(max_cols) * width), off_out(size_t(max_cols) * count),
        on_out(size_t(max_cols) * count), graph_out(size_t(max_cols) * count);
    check(cudaMemcpyAsync(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w_shift.p + 2, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(map.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    std::vector<float> acts(size_t(max_cols) * width);
    for (float& f : acts) f = std::normal_distribution<float>()(rng);
    check(cudaMemcpyAsync(x.p, acts.data(), acts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    kernels::native_quantize_q8_1(x.p, xq.p, width * max_cols, 1, st);

    float worst_abs = 0.0f;
    double worst_rel_l2 = 0.0;
    for (int m : {1, 8, 16, 17, 24, 32, 33, 48, 52, 64, 65}) {
        const size_t n_out = size_t(count) * size_t(m);
        check(cudaMemsetAsync(off_out.p, 0, n_out * sizeof(float), st));
        check(cudaMemsetAsync(on_out.p, 0, n_out * sizeof(float), st));
        {
            WideFastN64Guard n64_on(1);
            WideQ6kR128Guard r128_off(0);
            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, off_out.p, width, count, m, st);
        }
        {
            WideFastN64Guard n64_off(0);
            WideQ6kR128Guard r128_on(1);
            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, on_out.p, width, count, m, st);
        }
        check(cudaStreamSynchronize(st));

        std::vector<float> a(n_out), b(n_out), c(n_out);
        check(cudaMemcpy(a.data(), off_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), on_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));

        // NTILES=4 and NTILES=8 share identical math with NTILES=2 -> exact bit-for-bit parity for m > 16!
        if (m == 65 && std::memcmp(a.data() + size_t(64) * size_t(count),
                                   b.data() + size_t(64) * size_t(count),
                                   size_t(count) * sizeof(float)) != 0)
            throw std::runtime_error("fast_tc_r128 m=65 tail chunk==1 must be bit-exact");

        double sum_sq = 0.0, diff_sq = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const float ae = std::fabs(b[i] - a[i]);
            worst_abs = std::max(worst_abs, ae);
            if (!std::isfinite(b[i]) || ae >= 1e-3f) {
                std::fprintf(stderr, "fast_tc_r128 mismatch type=%d width=%d count=%d m=%d idx=%zu off=%.6g on=%.6g abs=%.3e\n",
                             type, width, count, m, i, a[i], b[i], ae);
                throw std::runtime_error("fast_tc_r128 max_abs parity");
            }
            const double ai = static_cast<double>(a[i]);
            const double di = static_cast<double>(b[i]) - ai;
            sum_sq += ai * ai;
            diff_sq += di * di;
        }
        const double rel_l2 = (sum_sq > 0.0) ? std::sqrt(diff_sq / sum_sq) : std::sqrt(diff_sq);
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
        if (rel_l2 >= 1e-4) {
            std::fprintf(stderr, "fast_tc_r128 rel_l2 mismatch type=%d width=%d count=%d m=%d rel_l2=%.3e\n",
                         type, width, count, m, rel_l2);
            throw std::runtime_error("fast_tc_r128 rel_l2 parity");
        }

        if (m == 24 || m == 52 || m == 64) {
            WideQ6kR128Guard r128_on(1);
            check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
            q4_draft_head_indexed_gemv_fast(w_shift.p + 2, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(b.data(), c.data(), n_out * sizeof(float)) != 0)
                throw std::runtime_error("fast_tc_r128 +2B unaligned parity");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            q4_draft_head_indexed_gemv_fast(w.p, type, map.p, x.p, xq.p, graph_out.p, width, count, m, st);
            check(cudaStreamEndCapture(st, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));
            for (int rep = 0; rep < 3; ++rep) {
                check(cudaMemsetAsync(graph_out.p, 0, n_out * sizeof(float), st));
                check(cudaGraphLaunch(exec, st));
                check(cudaStreamSynchronize(st));
                check(cudaMemcpy(c.data(), graph_out.p, n_out * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(b.data(), c.data(), n_out * sizeof(float)) != 0)
                    throw std::runtime_error("fast_tc_r128 graph replay parity");
            }
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
    }
    std::printf("PASS fast_tc_r128 type=%d width=%d count=%d (max_abs=%.2e rel_l2=%.2e, +2B & 3x graph exact)\n",
                type, width, count, worst_abs, worst_rel_l2);
}

void run_likeliest_remap_batch_test(cudaStream_t st) {
    std::mt19937 rng(7331);
    for (int n : {133, 32768}) {
        std::vector<int32_t> vocab(n);
        for (int i = 0; i < n; ++i) vocab[i] = 248319 - i;
        Buffer<int32_t> d_vocab(n);
        check(cudaMemcpyAsync(d_vocab.p, vocab.data(), vocab.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        for (int rows : {1, 4, 8, 16, 32}) {
            for (int use_vocab : {1, 0}) {
                const int32_t* vp = use_vocab ? d_vocab.p : nullptr;
                std::vector<float> h_logits(size_t(rows) * size_t(n));
                std::normal_distribution<float> dist(0.0f, 3.0f);
                for (float& v : h_logits) v = dist(rng);

                // Inject tie cases (lowest index must win) and all -Inf case
                {
                    float* r0 = h_logits.data();
                    const float tie_val = 42.5f;
                    r0[std::min(7, n - 1)] = tie_val;
                    r0[std::min(91, n - 1)] = tie_val;
                    r0[n - 1] = tie_val;
                }
                if (rows >= 4) {
                    // Row 1: all -INFINITY (tests all -Inf handling AND non-16B-aligned row start when n=133)
                    float* r1 = h_logits.data() + size_t(1) * size_t(n);
                    std::fill(r1, r1 + n, -INFINITY);
                    // Row 2: tie across non-4-aligned indices
                    float* r2 = h_logits.data() + size_t(2) * size_t(n);
                    r2[3] = 55.25f;
                    r2[n - 2] = 55.25f;
                }

                Buffer<float> d_logits(h_logits.size());
                Buffer<Likeliest> d_ref(rows), d_out(rows), d_graph(rows);
                check(cudaMemcpyAsync(d_logits.p, h_logits.data(), h_logits.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, st));

                for (int r = 0; r < rows; ++r) {
                    q4_likeliest_remap(d_logits.p + size_t(r) * size_t(n), n, vp, d_ref.p + r, st);
                }
                check(cudaMemsetAsync(d_out.p, 0, size_t(rows) * sizeof(Likeliest), st));
                q4_likeliest_remap_batch(d_logits.p, n, rows, vp, d_out.p, st);
                check(cudaStreamSynchronize(st));

                std::vector<Likeliest> h_ref(rows), h_out(rows), h_g(rows);
                check(cudaMemcpy(h_ref.data(), d_ref.p, size_t(rows) * sizeof(Likeliest), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(h_out.data(), d_out.p, size_t(rows) * sizeof(Likeliest), cudaMemcpyDeviceToHost));

                auto assert_exact = [&](const std::vector<Likeliest>& got, const char* tag) {
                    for (int r = 0; r < rows; ++r) {
                        if (got[r].token != h_ref[r].token ||
                            std::memcmp(&got[r].prob, &h_ref[r].prob, sizeof(float)) != 0) {
                            std::fprintf(stderr,
                                         "remap_batch %s mismatch n=%d rows=%d vocab=%d row=%d "
                                         "ref=(%d,%a) got=(%d,%a)\n",
                                         tag, n, rows, use_vocab, r,
                                         h_ref[r].token, h_ref[r].prob, got[r].token, got[r].prob);
                            throw std::runtime_error("likeliest_remap_batch parity");
                        }
                    }
                };
                assert_exact(h_out, "eager");

                // Also verify tie-break winner on row 0 and -Inf winner on row 1
                const int exp0 = use_vocab ? vocab[std::min(7, n - 1)] : std::min(7, n - 1);
                if (h_out[0].token != exp0) throw std::runtime_error("remap_batch row 0 tie-break failed");
                if (rows >= 4) {
                    const int exp1 = use_vocab ? vocab[0] : 0;
                    if (h_out[1].token != exp1 || h_out[1].prob != 0.0f)
                        throw std::runtime_error("remap_batch -Inf row failed");
                }

                // CUDA Graph capture + 3x replay bit-exactness
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                q4_likeliest_remap_batch(d_logits.p, n, rows, vp, d_graph.p, st);
                check(cudaStreamEndCapture(st, &graph));
                check(cudaGraphInstantiate(&exec, graph, 0));
                for (int rep = 0; rep < 3; ++rep) {
                    check(cudaMemsetAsync(d_graph.p, 0, size_t(rows) * sizeof(Likeliest), st));
                    check(cudaGraphLaunch(exec, st));
                    check(cudaStreamSynchronize(st));
                    check(cudaMemcpy(h_g.data(), d_graph.p, size_t(rows) * sizeof(Likeliest), cudaMemcpyDeviceToHost));
                    assert_exact(h_g, "graph");
                }
                check(cudaGraphExecDestroy(exec));
                check(cudaGraphDestroy(graph));
            }
        }
    }
    // Single-row all -Inf explicit check
    {
        constexpr int n = 133;
        std::vector<float> infs(n, -INFINITY);
        std::vector<int32_t> vocab(n);
        for (int i = 0; i < n; ++i) vocab[i] = 1000 + i;
        Buffer<float> d_infs(n);
        Buffer<int32_t> d_vocab(n);
        Buffer<Likeliest> d_ref(1), d_out(1);
        check(cudaMemcpyAsync(d_infs.p, infs.data(), n * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_vocab.p, vocab.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        q4_likeliest_remap(d_infs.p, n, d_vocab.p, d_ref.p, st);
        q4_likeliest_remap_batch(d_infs.p, n, 1, d_vocab.p, d_out.p, st);
        check(cudaStreamSynchronize(st));
        Likeliest hr{}, ho{};
        check(cudaMemcpy(&hr, d_ref.p, sizeof(Likeliest), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&ho, d_out.p, sizeof(Likeliest), cudaMemcpyDeviceToHost));
        if (ho.token != hr.token || ho.token != 1000 ||
            std::memcmp(&ho.prob, &hr.prob, sizeof(float)) != 0 || ho.prob != 0.0f)
            throw std::runtime_error("remap_batch 1-row -Inf mismatch");
    }
    std::printf("PASS q4_likeliest_remap_batch bit-exact parity (n=133,32768; rows=1,4,8,16,32; ties,-Inf,graph)\n");
}

void run_bf16_direct_parity(cudaStream_t st) {
    // Direct q4_draft_head_indexed_float vs untiled gemv_bf16 under CUDA Graph replay:
    // aligned vec8 bounds (width=256/2048, cols=1/16), scalar fallback bounds (cols=17, non-mult8, unaligned w/x),
    // and CUDA wide BF16 GEMV (wide_kernel at m=24 and 4out_kernel at count=1024, m=8).
    std::mt19937 rng(3030);

    const auto verify_case = [&](int width, int count, int w_off, int x_off, int m, const char* tag) {
        const int full = count + 56;
        std::vector<int32_t> ids(full);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(count);
        std::vector<uint16_t> w_host(size_t(full) * size_t(width));
        for (uint16_t& h : w_host) {
            const float v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            h = uint16_t(bits >> 16);
        }
        std::vector<float> x_host(size_t(m) * size_t(width));
        for (float& f : x_host) f = std::normal_distribution<float>()(rng);

        Buffer<int32_t> map(count);
        Buffer<uint16_t> w_buf(w_host.size() + size_t(w_off)), g_buf(size_t(count) * size_t(width) + size_t(w_off));
        Buffer<float> x_buf(x_host.size() + size_t(x_off)), ref(size_t(m) * count), idx(size_t(m) * count);
        uint16_t* wp = w_buf.p + w_off;
        uint16_t* gp = g_buf.p + w_off;
        float* xp = x_buf.p + x_off;
        check(cudaMemcpyAsync(map.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(wp, w_host.data(), w_host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(xp, x_host.data(), x_host.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        q4_draft_head_gather_rows(wp, int64_t(size_t(width) * sizeof(uint16_t)), map.p, count, gp, st);
        gemv_bf16(gp, xp, ref.p, width, count, count, m, st);
        check(cudaMemsetAsync(idx.p, 0, size_t(count) * size_t(m) * sizeof(float), st));
        check(cudaStreamSynchronize(st));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        q4_draft_head_indexed_float(wp, 30, map.p, xp, idx.p, width, count, m, st);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphLaunch(exec, st));
        check(cudaStreamSynchronize(st));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));

        std::vector<float> a(size_t(count) * m), b(a.size());
        check(cudaMemcpy(a.data(), ref.p, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), idx.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
#if defined(STRATA_USE_HIP)
        check_bf16_hip_rel_parity(a, b, tag, width, m);
        check(cudaMemsetAsync(idx.p, 0, size_t(count) * size_t(m) * sizeof(float), st));
        q4_draft_head_indexed_float(wp, 30, map.p, xp, idx.p, width, count, m, st);
        check(cudaStreamSynchronize(st));
        std::vector<float> eager(a.size());
        check(cudaMemcpy(eager.data(), idx.p, eager.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(b.data(), eager.data(), b.size() * sizeof(float)) != 0) {
            const auto first = std::mismatch(b.begin(), b.end(), eager.begin(), [](float left, float right) {
                return std::memcmp(&left, &right, sizeof(float)) == 0;
            });
            std::fprintf(stderr, "bf16 direct hip %s graph/eager mismatch width=%d m=%d index=%zu graph=%a eager=%a\n",
                         tag, width, m, size_t(first.first - b.begin()), *first.first, *first.second);
            throw std::runtime_error("bf16 direct graph/eager parity");
        }
#else
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
            const auto first = std::mismatch(a.begin(), a.end(), b.begin(), [](float left, float right) {
                return std::memcmp(&left, &right, sizeof(float)) == 0;
            });
            std::fprintf(stderr, "bf16 direct %s mismatch width=%d m=%d index=%zu gathered=%a indexed=%a\n",
                         tag, width, m, size_t(first.first - a.begin()), *first.first, *first.second);
            throw std::runtime_error("bf16 direct indexed/gathered parity");
        }
#endif
    };

    {
        WideGemvOverrideGuard off(0);
        verify_case(256, 41, 0, 0, 16, "aligned_vec8_w256_m16");
        verify_case(2048, 41, 0, 0, 1, "aligned_vec8_m1");
        verify_case(2048, 41, 0, 0, 16, "aligned_vec8_m16");
        verify_case(2048, 41, 0, 0, 17, "default_off_m17_fallback");
        verify_case(260, 41, 0, 0, 4, "non_mult8_fallback");
        verify_case(2048, 41, 1, 0, 4, "unaligned_w_fallback");
        verify_case(2048, 41, 0, 1, 4, "unaligned_x_fallback");
    }
#if !defined(STRATA_USE_HIP)
    {
        WideGemvOverrideGuard on(1);
        verify_case(2048, 41, 0, 0, 24, "wide_on_vec8_m24");
        verify_case(2048, 1024, 0, 0, 8, "wide_on_4out_m8");
    }
#endif
    std::printf("PASS type=30 direct q4_draft_head_indexed_float (vec8 bounds, wide_gemv, and scalar fallbacks)\n");
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    try {
        cudaStream_t st;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        kernels::native_mmvq_set_b6_rows(2);  // Qwen4 CUDA default
        if (argc == 1) {
            for (int type : {14, 8, 12, 13, 30, 1, 0}) {
                run(type, 2048, nullptr, nullptr, st);
                run(type, 768, nullptr, nullptr, st);
            }
            // Exercise BF16 vec8 partial-warp tail (n8 % 32 != 0) and scalar fallback (width < 256, width > 2048).
            run(30, 288, nullptr, nullptr, st);
            run(30, 192, nullptr, nullptr, st);
            run(30, 2080, nullptr, nullptr, st);
            run_bf16_direct_parity(st);
            {
                WideFastN64Guard g_off(0);
                for (int type : {8, 12, 13, 14}) {
                    run_fast_tc(type, 2048, 133, false, st);
                    run_fast_tc(type, 512, 133, false, st);
                    run_fast_tc(type, 2048, 4096, false, st);
                }
            }
            {
                const char* kN64Env = "STRATA_POLY_WIDE_FAST_N64";
                const char* n64_env = std::getenv(kN64Env);
                const bool expect_n64_env = (n64_env != nullptr && n64_env[0] != '\0' && n64_env[0] != '0');
                if (strata::poly::wide_mmvq::wide_fast_n64_enabled() != expect_n64_env)
                    throw std::runtime_error("wide_fast_n64_enabled() default mismatch");
                {
                    WideFastN64Guard g_on(1);
                    if (!strata::poly::wide_mmvq::wide_fast_n64_enabled())
                        throw std::runtime_error("wide_fast_n64_override(1) failed");
                }
                if (strata::poly::wide_mmvq::wide_fast_n64_enabled() != expect_n64_env)
                    throw std::runtime_error("WideFastN64Guard(1) restore failed");
                {
                    WideFastN64Guard g_off(0);
                    if (strata::poly::wide_mmvq::wide_fast_n64_enabled())
                        throw std::runtime_error("wide_fast_n64_override(0) failed");
                }
                if (strata::poly::wide_mmvq::wide_fast_n64_enabled() != expect_n64_env)
                    throw std::runtime_error("WideFastN64Guard(0) restore failed");
                for (int type : {14, 13, 12}) {
                    run_fast_tc_n64(type, 2048, 133, st);
                    run_fast_tc_n64(type, 768, 133, st);
                    run_fast_tc_n64(type, 2048, 4096, st);
                }
            }
            {
                constexpr const char* kR128Env = "STRATA_POLY_CUDA_WIDE_Q6K_R128";
                const char* r128_env = std::getenv(kR128Env);
                const bool expect_r128 = (r128_env != nullptr && r128_env[0] == '1' && r128_env[1] == '\0');
                if (strata::poly::wide_mmvq::wide_q6k_r128_enabled() != expect_r128)
                    throw std::runtime_error("wide_q6k_r128_enabled() default mismatch");
                {
                    WideQ6kR128Guard g_on(1);
                    if (!strata::poly::wide_mmvq::wide_q6k_r128_enabled())
                        throw std::runtime_error("wide_q6k_r128_override(1) failed");
                }
                for (int type : {14, 13, 12}) {
                    run_fast_tc_r128(type, 2048, 133, st);
                    run_fast_tc_r128(type, 768, 133, st);
                    run_fast_tc_r128(type, 2048, 4096, st);
                }
            }
            run_likeliest_remap_batch_test(st);
        } else if (argc == 2 && std::string(argv[1]) == "--bench") {
            run_fast_tc(14, 2048, 32768, true, st);
        } else if (argc == 4 && std::string(argv[1]) == "--bench") {
            run(14, 2048, argv[2], argv[3], st);
        } else {
            throw std::runtime_error("usage: poly_draft_head_indexed_test [--bench [HEAD.q6_k draft_vocab.bin]]");
        }
        check(cudaStreamDestroy(st));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
