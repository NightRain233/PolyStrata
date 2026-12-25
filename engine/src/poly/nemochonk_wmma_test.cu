// poly_nemochonk_wmma_test - NemoChonk's RDNA4 WMMA prompt attention against the scalar path it stands in for.
// Covers dense, sparse and mixed rows, fp16 and Q8_0 caches, and a sparse list with masked (-1 / past-causal)
// entries and a top_k that is not a multiple of the 32-cell chunk.  Needs a gfx12 card (exit 77 otherwise).
#include "nemochonk_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kHeads = 16, kDim = 256, kScale = 1000;
int checks = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void set_env(const char* s) {
#ifdef _WIN32
    if (s) _putenv_s("STRATA_NEMO_ATTN_WMMA", s);
    else _putenv_s("STRATA_NEMO_ATTN_WMMA", "");
#else
    if (s) setenv("STRATA_NEMO_ATTN_WMMA", s, 1);
    else unsetenv("STRATA_NEMO_ATTN_WMMA");
#endif
}

template <class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "malloc");
    if (!v.empty()) ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

std::vector<float> download(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return v;
}

struct Case {
    const char* name;
    bool q8;
    int rows;
    long long pos;
    int dense_rows;
    int top_k;
};

void run_case(const Case& c, std::mt19937& rng) {
    const int ctx = (int) (c.pos + c.rows);
    // K/V caches
    std::vector<uint16_t> kc16, vc16;
    std::vector<int8_t> kc8, vc8;
    std::vector<uint16_t> ks8, vs8;
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);
    if (!c.q8) {
        kc16.resize((size_t) ctx * kDim);
        vc16.resize((size_t) ctx * kDim);
        for (auto& x : kc16) x = __half_as_ushort(__float2half(u(rng)));
        for (auto& x : vc16) x = __half_as_ushort(__float2half(u(rng)));
    } else {
        kc8.resize((size_t) ctx * kDim);
        vc8.resize((size_t) ctx * kDim);
        ks8.resize((size_t) ctx * (kDim / 32));
        vs8.resize((size_t) ctx * (kDim / 32));
        std::uniform_int_distribution<int> qi(-127, 127);
        std::uniform_real_distribution<float> us(0.004f, 0.02f);
        for (auto& x : kc8) x = (int8_t) qi(rng);
        for (auto& x : vc8) x = (int8_t) qi(rng);
        for (auto& x : ks8) x = __half_as_ushort(__float2half(us(rng)));
        for (auto& x : vs8) x = __half_as_ushort(__float2half(us(rng)));
    }
    std::vector<float> q((size_t) c.rows * kHeads * kDim);
    for (float& x : q) x = u(rng);
    // Sparse lists: valid keys, a few -1 and a few past the token's causal end.
    std::vector<int32_t> sel;
    if (c.dense_rows < c.rows && c.top_k > 0) {
        sel.resize((size_t) c.rows * c.top_k, 0);
        for (int t = 0; t < c.rows; ++t) {
            if (t < c.dense_rows) continue;
            const int end = (int) (c.pos + t);
            for (int j = 0; j < c.top_k; ++j) {
                int key = (int) ((j * 13 + t * 7) % (end + 1));
                if ((j % 17) == 5) key = -1;
                if ((j % 19) == 3) key = end + 3;
                sel[(size_t) t * c.top_k + j] = key;
            }
        }
    }

    uint16_t *dkc = nullptr, *dvc = nullptr;
    int8_t *dkc8 = nullptr, *dvc8 = nullptr;
    uint16_t *dks = nullptr, *dvs = nullptr;
    if (!c.q8) {
        dkc = upload(kc16);
        dvc = upload(vc16);
    } else {
        dkc8 = upload(kc8);
        dvc8 = upload(vc8);
        dks = upload(ks8);
        dvs = upload(vs8);
    }
    float* dq = upload(q);
    int32_t* dsel = sel.empty() ? nullptr : upload(sel);
    float* dout = nullptr;
    ck(cudaMalloc(&dout, q.size() * sizeof(float)), "malloc out");
    const float scale = 1.0f / std::sqrt((float) kDim);

    set_env("0");
    ck(cudaMemset(dout, 0, q.size() * sizeof(float)), "memset");
    strata::poly::nemochonk::attend(dq, dkc, dvc, dsel, c.top_k, c.top_k, c.dense_rows, c.pos, c.rows, kHeads, kDim,
                                    scale, dout, nullptr, nullptr, dkc8, dks, dvc8, dvs);
    ck(cudaDeviceSynchronize(), "sync scalar");
    const auto ref = download(dout, q.size());

    set_env("1");
    ck(cudaMemset(dout, 0, q.size() * sizeof(float)), "memset");
    strata::poly::nemochonk::attend(dq, dkc, dvc, dsel, c.top_k, c.top_k, c.dense_rows, c.pos, c.rows, kHeads, kDim,
                                    scale, dout, nullptr, nullptr, dkc8, dks, dvc8, dvs);
    ck(cudaDeviceSynchronize(), "sync wmma");
    const auto got = download(dout, q.size());

    float worst = 0.0f, biggest = 0.0f;
    size_t worst_at = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float e = std::fabs(got[i] - ref[i]);
        if (e > worst) {
            worst = e;
            worst_at = i;
        }
        biggest = std::max(biggest, std::fabs(ref[i]));
    }
    const bool ok = std::isfinite(worst) && worst <= 2e-3f * std::max(1.0f, biggest);
    std::printf("%s %-22s q8=%d rows=%d pos=%lld dense=%d top_k=%d max_err=%.3e (largest %.3f at %zu)\n",
                ok ? "ok  " : "FAIL", c.name, (int) c.q8, c.rows, c.pos, c.dense_rows, c.top_k, worst, biggest,
                worst_at);
    ++checks;
    if (!ok) throw std::runtime_error(std::string("parity failed: ") + c.name);

    cudaFree(dkc);
    cudaFree(dvc);
    cudaFree(dkc8);
    cudaFree(dvc8);
    cudaFree(dks);
    cudaFree(dvs);
    cudaFree(dq);
    cudaFree(dsel);
    cudaFree(dout);
    set_env(nullptr);
}

// Micro-benchmark: rows=1024 sparse 2048-key attention on the two paths, for both cache types.
void bench(bool q8, std::mt19937& rng) {
    const int rows = 1024, top_k = 2048;
    const long long pos = 4096;
    const int ctx = (int) (pos + rows);
    std::vector<uint16_t> kc16, vc16, ks8, vs8;
    std::vector<int8_t> kc8, vc8;
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> us(0.004f, 0.02f);
    if (!q8) {
        kc16.resize((size_t) ctx * kDim);
        vc16.resize((size_t) ctx * kDim);
        for (auto& x : kc16) x = __half_as_ushort(__float2half(u(rng)));
        for (auto& x : vc16) x = __half_as_ushort(__float2half(u(rng)));
    } else {
        kc8.resize((size_t) ctx * kDim);
        vc8.resize((size_t) ctx * kDim);
        ks8.resize((size_t) ctx * (kDim / 32));
        vs8.resize((size_t) ctx * (kDim / 32));
        for (auto& x : kc8) x = (int8_t) qi(rng);
        for (auto& x : vc8) x = (int8_t) qi(rng);
        for (auto& x : ks8) x = __half_as_ushort(__float2half(us(rng)));
        for (auto& x : vs8) x = __half_as_ushort(__float2half(us(rng)));
    }
    std::vector<float> q((size_t) rows * kHeads * kDim);
    for (float& x : q) x = u(rng);
    std::vector<int32_t> sel((size_t) rows * top_k);
    for (int t = 0; t < rows; ++t) {
        const int end = (int) pos + t;
        for (int j = 0; j < top_k; ++j) sel[(size_t) t * top_k + j] = (int) ((j * 13 + t * 7) % (end + 1));
    }
    uint16_t *dkc = nullptr, *dvc = nullptr, *dks = nullptr, *dvs = nullptr;
    int8_t *dkc8 = nullptr, *dvc8 = nullptr;
    if (!q8) {
        dkc = upload(kc16);
        dvc = upload(vc16);
    } else {
        dkc8 = upload(kc8);
        dvc8 = upload(vc8);
        dks = upload(ks8);
        dvs = upload(vs8);
    }
    float* dq = upload(q);
    int32_t* dsel = upload(sel);
    float* dout = nullptr;
    ck(cudaMalloc(&dout, q.size() * sizeof(float)), "malloc out");
    const float scale = 1.0f / std::sqrt((float) kDim);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto run = [&](const char* env) {
        set_env(env);
        strata::poly::nemochonk::attend(dq, dkc, dvc, dsel, top_k, top_k, 0, pos, rows, kHeads, kDim, scale, dout,
                                        nullptr, nullptr, dkc8, dks, dvc8, dvs);
        ck(cudaEventRecord(e0), "record");
        for (int i = 0; i < 5; ++i)
            strata::poly::nemochonk::attend(dq, dkc, dvc, dsel, top_k, top_k, 0, pos, rows, kHeads, kDim, scale,
                                            dout, nullptr, nullptr, dkc8, dks, dvc8, dvs);
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / 5.0f;
    };
    const float t_old = run("0");
    const float t_new = run("1");
    std::printf("bench q8=%d rows=%d pos=%lld top_k=%d: scalar %.2f ms, wmma %.2f ms, x%.2f\n", (int) q8, rows, pos,
                top_k, t_old, t_new, t_old / t_new);
    set_env(nullptr);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(dkc);
    cudaFree(dvc);
    cudaFree(dkc8);
    cudaFree(dvc8);
    cudaFree(dks);
    cudaFree(dvs);
    cudaFree(dq);
    cudaFree(dsel);
    cudaFree(dout);
}


// NemoChonk's RDNA4 indexer scorer against the scalar 4-head path: same scores up to the WMMA hi+lo split.
void run_idx_case(const char* name, int rows, long long pos, float qscale, std::mt19937& rng) {
    const int ctx = (int) (pos + rows);
    std::uniform_real_distribution<float> uq(-qscale, qscale), uw(0.0f, 1.5f), uk(-1.5f, 1.5f);
    std::vector<float> q((size_t) rows * 4 * 128), w((size_t) rows * 4);
    for (float& x : q) x = uq(rng);
    for (float& x : w) x = uw(rng);
    std::vector<uint16_t> keys((size_t) ctx * 128);
    for (auto& x : keys) x = __half_as_ushort(__float2half(uk(rng)));
    const int stride = ctx + 37;
    const size_t out_n = (size_t) rows * (size_t) stride;
    std::vector<float> a(out_n), b(out_n);
    float *dq = upload(q), *dw = upload(w), *da = upload(a), *db = upload(b);
    uint16_t* dk = upload(keys);
    const float wscale = 1.0f / std::sqrt(128.0f * 4.0f);
    strata::poly::nemochonk::idx_score4(dq, dw, dk, da, stride, rows, pos, wscale, nullptr);
    strata::poly::nemochonk::idx_score4_wmma12(dq, dw, dk, db, stride, rows, pos, wscale, nullptr);
    ck(cudaDeviceSynchronize(), "sync indexer");
    a = download(da, out_n);
    b = download(db, out_n);
    float worst = 0.0f, biggest = 0.0f;
    size_t bad = 0;
    for (int t = 0; t < rows; ++t) {
        const int end = (int) (pos + t + 1);
        for (int j = 0; j < end; ++j) {
            const size_t k = (size_t) t * (size_t) stride + (size_t) j;
            const float e = std::fabs(a[k] - b[k]);
            if (e > worst) worst = e;
            biggest = std::max(biggest, std::fabs(a[k]));
            if (!std::isfinite(b[k]) || e > 2e-3f * std::max(1.0f, std::fabs(a[k]))) ++bad;
        }
    }
    const bool ok = bad == 0 && std::isfinite(worst);
    std::printf("%s idx %-12s rows=%d pos=%lld qscale=%.0f max_err=%.3e largest=%.2f\n", ok ? "ok  " : "FAIL", name,
                rows, pos, qscale, worst, biggest);
    ++checks;
    if (!ok) throw std::runtime_error(std::string("indexer parity failed: ") + name);
    cudaFree(dq); cudaFree(dw); cudaFree(da); cudaFree(db); cudaFree(dk);
}

void bench_idx(long long pos, std::mt19937& rng) {
    const int rows = 2048;
    const int ctx = (int) (pos + rows);
    std::uniform_real_distribution<float> uq(-2.0f, 2.0f), uw(0.0f, 1.5f), uk(-1.5f, 1.5f);
    std::vector<float> q((size_t) rows * 4 * 128), w((size_t) rows * 4);
    for (float& x : q) x = uq(rng);
    for (float& x : w) x = uw(rng);
    std::vector<uint16_t> keys((size_t) ctx * 128);
    for (auto& x : keys) x = __half_as_ushort(__float2half(uk(rng)));
    float *dq = upload(q), *dw = upload(w), *out = nullptr;
    uint16_t* dk = upload(keys);
    ck(cudaMalloc(&out, (size_t) rows * (size_t) ctx * sizeof(float)), "malloc out");
    const float wscale = 1.0f / std::sqrt(128.0f * 4.0f);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto time_it = [&](bool wmma) {
        if (!wmma) strata::poly::nemochonk::idx_score4(dq, dw, dk, out, ctx, rows, pos, wscale, nullptr);
        else strata::poly::nemochonk::idx_score4_wmma12(dq, dw, dk, out, ctx, rows, pos, wscale, nullptr);
        ck(cudaEventRecord(e0), "record");
        for (int i = 0; i < 3; ++i) {
            if (!wmma) strata::poly::nemochonk::idx_score4(dq, dw, dk, out, ctx, rows, pos, wscale, nullptr);
            else strata::poly::nemochonk::idx_score4_wmma12(dq, dw, dk, out, ctx, rows, pos, wscale, nullptr);
        }
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / 3.0f;
    };
    const float t_old = time_it(false);
    const float t_new = time_it(true);
    std::printf("bench idx rows=%d pos=%lld: scalar %.2f ms, wmma %.2f ms, x%.2f\n", rows, pos, t_old, t_new,
                t_old / t_new);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dq); cudaFree(dw); cudaFree(out); cudaFree(dk);
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(__HIPCC__)
    (void) argc;
    (void) argv;
    std::puts("poly_nemochonk_wmma_test: SKIP (HIP only)");
    return 77;
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName)) {
        std::puts("poly_nemochonk_wmma_test: SKIP (needs gfx12 WMMA)");
        return 77;
    }
    try {
        std::mt19937 rng(20261222);
        const bool bench_mode = argc > 1 && std::strcmp(argv[1], "bench") == 0;
        if (bench_mode) {
            bench(false, rng);
            bench(true, rng);
            bench_idx(2048, rng);
            bench_idx(18000, rng);
            bench_idx(65536, rng);
            ck(cudaDeviceSynchronize(), "final sync");
            return 0;
        }
        const Case cases[] = {
            {"dense-small", false, 64, 60, 64, 0},
            {"sparse-small", false, 64, 900, 0, 130},
            {"mixed-small", false, 64, 700, 16, 70},
            {"dense-q8", true, 64, 60, 64, 0},
            {"sparse-q8", true, 64, 900, 0, 130},
            {"mixed-q8", true, 72, 700, 8, 130},
        };
        for (const Case& c : cases) run_case(c, rng);
        run_idx_case("small", 64, 700, 1.0f, rng);
        run_idx_case("partial", 71, 200, 1.0f, rng);
        run_idx_case("large", 128, 5000, 10.0f, rng);
        run_idx_case("tiny", 33, 0, 0.01f, rng);
        ck(cudaDeviceSynchronize(), "final sync");
        std::printf("poly_nemochonk_wmma_test: PASS checks=%d\n", checks);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
#endif
}
