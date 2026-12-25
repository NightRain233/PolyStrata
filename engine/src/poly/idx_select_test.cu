// poly_idx_select_test - top-k indexer selection against a host reference, with kpool=1 and kpool>1, ties, a tail
// and the cut, and a small timing bench.  Needs a GPU (exit 77 when there is none).
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int checks = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void run_case(int rows, long long pos0, int n_top, int kpool, bool ties) {
    const long long at_max = pos0 + rows;
    const int stride = (int) at_max + 7;
    const int sel_stride = n_top * kpool + kpool;
    std::vector<float> score((size_t) rows * (size_t) stride, -1000.f);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> u(-5.f, 5.f);
    for (int r = 0; r < rows; ++r) {
        const int np = (int) ((pos0 + r + 1) / kpool);
        for (int p = 0; p < np; ++p)
            score[(size_t) r * stride + p] = ties ? (float) (rng() % 17) : u(rng);
    }
    float* ds = nullptr;
    int32_t* dsel = nullptr;
    ck(cudaMalloc(&ds, score.size() * sizeof(float)), "malloc score");
    ck(cudaMalloc(&dsel, (size_t) rows * sel_stride * sizeof(int32_t)), "malloc sel");
    ck(cudaMemcpy(ds, score.data(), score.size() * sizeof(float), cudaMemcpyHostToDevice), "upload score");
    ck(cudaMemset(dsel, 0xcc, (size_t) rows * sel_stride * sizeof(int32_t)), "memset sel");
    strata::poly::idx_select(ds, stride, dsel, sel_stride, n_top, kpool, pos0, rows, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<int32_t> sel((size_t) rows * sel_stride);
    ck(cudaMemcpy(sel.data(), dsel, sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "download sel");
    bool ok = true;
    for (int r = 0; r < rows && ok; ++r) {
        const long long at = pos0 + r;
        const int np = (int) ((at + 1) / kpool);
        std::vector<int> idx(np);
        for (int p = 0; p < np; ++p) idx[p] = p;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            const float sa = score[(size_t) r * stride + a], sb = score[(size_t) r * stride + b];
            return sa != sb ? sa > sb : a < b;
        });
        const int want = std::min(n_top, np);
        for (int c = 0; c < want && ok; ++c) {
            const int p = idx[c];
            for (int j = 0; j < kpool; ++j) {
                const int32_t got = sel[(size_t) r * sel_stride + (size_t) c * kpool + j];
                const int32_t exp = p * kpool + j;
                if (got != exp) {
                    std::printf("FAIL rows=%d pos=%lld n_top=%d kpool=%d r=%d c=%d j=%d got=%d exp=%d (tie=%d)\n",
                                rows, pos0, n_top, kpool, r, c, j, got, exp, (int) ties);
                    ok = false;
                    break;
                }
            }
        }
        // tail rows: one key each, ascending from np*kpool to at
        const int tail = (int) (at + 1 - (long long) np * kpool);
        for (int t = 0; t < tail && ok; ++t) {
            const int32_t got = sel[(size_t) r * sel_stride + (size_t) n_top * kpool + t];
            const int32_t exp = np * kpool + t;
            if (got != exp) {
                std::printf("FAIL tail rows=%d pos=%lld kpool=%d r=%d t=%d got=%d exp=%d\n", rows, pos0, kpool, r,
                            t, got, exp);
                ok = false;
            }
        }
    }
    std::printf("%s idx_select rows=%d pos=%lld n_top=%d kpool=%d ties=%d\n", ok ? "ok  " : "FAIL", rows, pos0,
                n_top, kpool, (int) ties);
    ++checks;
    if (!ok) throw std::runtime_error("idx_select parity failed");
    cudaFree(ds);
    cudaFree(dsel);
}

void bench(int rows, long long pos, int kpool) {
    const int n_top = 2048;
    const int stride = (int) (pos + rows) + 3;
    const int sel_stride = n_top * kpool + kpool;
    std::vector<float> score((size_t) rows * (size_t) stride, 0.f);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-5.f, 5.f);
    for (int r = 0; r < rows; ++r) {
        const int np = (int) ((pos + r + 1) / kpool);
        for (int p = 0; p < np; ++p) score[(size_t) r * stride + p] = u(rng);
    }
    float* ds = nullptr;
    int32_t* dsel = nullptr;
    ck(cudaMalloc(&ds, score.size() * sizeof(float)), "malloc score");
    ck(cudaMalloc(&dsel, (size_t) rows * sel_stride * sizeof(int32_t)), "malloc sel");
    ck(cudaMemcpy(ds, score.data(), score.size() * sizeof(float), cudaMemcpyHostToDevice), "upload score");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    strata::poly::idx_select(ds, stride, dsel, sel_stride, n_top, kpool, pos, rows, nullptr);
    ck(cudaEventRecord(e0), "record");
    for (int i = 0; i < 5; ++i)
        strata::poly::idx_select(ds, stride, dsel, sel_stride, n_top, kpool, pos, rows, nullptr);
    ck(cudaEventRecord(e1), "record");
    ck(cudaEventSynchronize(e1), "sync");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    std::printf("bench idx_select rows=%d pos=%lld kpool=%d: %.3f ms\n", rows, pos, kpool, ms / 5.f);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(ds);
    cudaFree(dsel);
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("poly_idx_select_test: SKIP (no GPU)");
        return 77;
    }
    try {
        run_case(1, 0, 2048, 1, false);
        run_case(1, 9999, 2048, 1, true);
        run_case(1, 9999, 2048, 4, true);
        run_case(5, 100, 32, 4, true);
        run_case(9, 14336, 2048, 1, true);
        run_case(7, 40000, 2048, 1, true);
        bench(1, 45000, 1);
        bench(1, 100000, 1);
        bench(64, 18000, 1);
        std::printf("poly_idx_select_test: PASS checks=%d\n", checks);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
