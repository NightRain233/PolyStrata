// src/poly/defer_test.cu - unit tests for Expert Deferral: doorbell ping-pong deferral (bell_ring_defer(),
// bell_add_defer(), bell_add_ink_defer()), disabled-mode parity against legacy bell_ring()/bell_add(), 48-layer
// split CUDA Graph execution with last-layer non-deferral, multi-token window min_rank partitioning + linear
// causal convolution & snapshot equivalence (ink_defer_add()), and multi-sequence state isolation
// (ink_defer_add_rows()).
//
// usage: poly_defer_test   (exit 0: every check passed; 77: no card)
#include "strata/poly/kernels.hpp"
#include "inkling2_kernels.hpp"
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "bell_fast_policy.hpp"
namespace strata::poly {
decltype(bell_ring_defer) bell_ring_defer_rows;
}
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace strata::poly;
using Clock = std::chrono::steady_clock;

constexpr int kExperts = 64, kUsed = 8, kEmbd = 2304, kLayers = 48, kTaps = 4;
int failed = 0, checks = 0;

void expect(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::printf("FAIL %s\n", what);
    }
}

void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    ++failed;
    std::printf("FAIL CUDA: %s\n", cudaGetErrorString(e));
}

void* host_live(size_t bytes) {
    void* p = nullptr;
#if defined(STRATA_USE_HIP)
    if (hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
#else
    if (cudaMallocHost(&p, bytes) != cudaSuccess) return nullptr;
#endif
    std::memset(p, 0, bytes);
    return p;
}

std::vector<float> down(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

struct Big {
    float* out;
    int pad[60];
};
__global__ void filler_kernel(Big b) {
    if (threadIdx.x == 0 && blockIdx.x == 0) b.out[0] = (float) b.pad[0];
}

float answer_val(int il, int round, int tag, int i) {
    return (float) ((il * 11 + round * 17 + tag * 31 + i) % 97) * 0.125f - 2.f;
}

struct DeferRig {
    ExpertBell* bell = nullptr;
    float *hx_legacy = nullptr, *hy_imm = nullptr;
    float *hx_def[2] = {}, *hy_def[2] = {};
    uint32_t* seq = nullptr;
    void** slots = nullptr;
    int32_t* ids = nullptr;
    float *w = nullptr, *x = nullptr, *imm_acc = nullptr, *def_acc = nullptr;
    std::vector<int32_t> h_ids;
    std::vector<float> h_w;
    std::vector<uint8_t> missing;
    cudaStream_t st = nullptr;
    cudaEvent_t done = nullptr;
    uint32_t seen = 0;
};

void make_layers(DeferRig& g, std::mt19937& rng, int rows, float miss_prob) {
    g.h_ids.assign((size_t) kLayers * rows * kUsed, 0);
    g.h_w.assign(g.h_ids.size(), 0.f);
    g.missing.assign((size_t) kLayers * kExperts, 0);
    std::vector<void*> slots((size_t) kLayers * kExperts);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int il = 0; il < kLayers; ++il) {
        // Force a mix: every 7th layer has 0 misses so all-hit preservation of seq[2] is exercised.
        const bool force_hit = (il % 7 == 3);
        for (int e = 0; e < kExperts; ++e) {
            const bool miss = !force_hit && u(rng) < miss_prob;
            g.missing[(size_t) il * kExperts + e] = miss;
            slots[(size_t) il * kExperts + e] = miss ? nullptr : (void*) (uintptr_t) (0x2000 + e);
        }
        std::vector<int> pool(kExperts);
        for (int e = 0; e < kExperts; ++e) pool[e] = e;
        for (int t = 0; t < rows; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int k = 0; k < kUsed; ++k) {
                const size_t idx = ((size_t) il * rows + t) * kUsed + k;
                g.h_ids[idx] = pool[k];
                g.h_w[idx] = u(rng) + 0.05f;
            }
        }
    }
    ck(cudaMemcpy(g.slots, slots.data(), slots.size() * sizeof(void*), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(g.ids, g.h_ids.data(), g.h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(g.w, g.h_w.data(), g.h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
}

struct SplitJobs {
    std::vector<int> imm_e, imm_r;
    std::vector<float> imm_w;
    std::vector<int> def_e, def_r;
    std::vector<float> def_w;
};

SplitJobs expected_split(const DeferRig& g, int il, int rows, int defer_from) {
    struct Entry {
        int e, r, rk;
        float w;
    };
    std::vector<Entry> all;
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < kUsed; ++k) {
            const size_t idx = ((size_t) il * rows + t) * kUsed + k;
            const int e = g.h_ids[idx];
            if (g.missing[(size_t) il * kExperts + e]) all.push_back({e, t, k, g.h_w[idx]});
        }
    }
    SplitJobs s;
    for (size_t i = 0; i < all.size(); ++i) {
        bool d = defer_from < kUsed;
        for (size_t j = 0; j < all.size() && d; ++j)
            if (all[j].e == all[i].e && all[j].rk < defer_from) d = false;
        if (d) {
            s.def_e.push_back(all[i].e);
            s.def_r.push_back(all[i].r);
            s.def_w.push_back(all[i].w);
        } else {
            s.imm_e.push_back(all[i].e);
            s.imm_r.push_back(all[i].r);
            s.imm_w.push_back(all[i].w);
        }
    }
    return s;
}

bool serve_defer(DeferRig& g, const std::vector<float>& h_x, int rows, int round, const std::vector<int>& defer_at,
                 int delay_us, int* answered, int* deferred_rings, bool* jobs_ok) {
    ck(cudaEventRecord(g.done, g.st));
    (void) cudaStreamQuery(g.st);
    const Clock::time_point t0 = Clock::now();
    *answered = 0;
    *deferred_rings = 0;
    for (;;) {
        const uint32_t r = g.bell->ring;
        if (r != g.seen) {
            std::atomic_thread_fence(std::memory_order_acquire);
            uint32_t next_r = g.seen + 1;
            if (next_r == 0) next_r = 1;
            g.seen = next_r;
            const BellDeferSlot& ds = g.bell->dslot[next_r & 1u];
            const int il = ds.layer;
            const SplitJobs want = expected_split(g, il, rows, defer_at[(size_t) il]);
            bool ok = ds.rows == rows && ds.n_imm == (int) want.imm_e.size() && ds.n_def == (int) want.def_e.size();
            for (int j = 0; ok && j < ds.n_imm; ++j)
                ok = ds.e[j] == want.imm_e[j] && ds.row[j] == want.imm_r[j] && ds.w[j] == want.imm_w[j];
            for (int j = 0; ok && j < ds.n_def; ++j) {
                const int p = ds.n_imm + j;
                ok = ds.e[p] == want.def_e[j] && ds.row[p] == want.def_r[j] && ds.w[p] == want.def_w[j];
            }
            const float* hx = g.hx_def[next_r & 1u];
            for (int i = 0; ok && i < rows * kEmbd; ++i) ok = hx[i] == h_x[(size_t) il * rows * kEmbd + i];
            *jobs_ok = *jobs_ok && ok;
            if (ds.n_imm > 0) {
                for (int i = 0; i < rows * kEmbd; ++i) g.hy_imm[i] = answer_val(il, round, 1, i);
            }
            std::atomic_thread_fence(std::memory_order_release);
            g.bell->ack = next_r;
            if (ds.n_def > 0) {
                if (delay_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                float* hd = g.hy_def[next_r & 1u];
                for (int i = 0; i < rows * kEmbd; ++i) hd[i] = answer_val(il, round, 2, i);
                ++*deferred_rings;
            }
            std::atomic_thread_fence(std::memory_order_release);
            g.bell->ack_def = next_r;
            ++*answered;
            continue;
        }
        const cudaError_t q = cudaEventQuery(g.done);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) {
            std::printf("CUDA: %s\n", cudaGetErrorString(q));
            return false;
        }
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
            g.bell->abort = 1;
            ck(cudaStreamSynchronize(g.st));
            g.bell->abort = 0;
            g.seen = g.bell->ring;
            g.bell->ack = g.seen;
            g.bell->ack_def = g.seen;
            return false;
        }
    }
}

bool serve_legacy(DeferRig& g, int round, int* answered) {
    ck(cudaEventRecord(g.done, g.st));
    (void) cudaStreamQuery(g.st);
    const Clock::time_point t0 = Clock::now();
    *answered = 0;
    for (;;) {
        const uint32_t r = g.bell->ring;
        if (r != g.seen) {
            std::atomic_thread_fence(std::memory_order_acquire);
            g.seen = r;
            const int il = g.bell->layer;
            for (int i = 0; i < kEmbd; ++i) g.hy_imm[i] = answer_val(il, round, 1, i);
            std::atomic_thread_fence(std::memory_order_release);
            g.bell->ack = r;
            ++*answered;
            continue;
        }
        const cudaError_t q = cudaEventQuery(g.done);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) return false;
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
            g.bell->abort = 1;
            ck(cudaStreamSynchronize(g.st));
            g.bell->abort = 0;
            g.seen = g.bell->ring;
            return false;
        }
    }
}

}  // namespace

int main() {
    int devices = 0;
    const cudaError_t de = cudaGetDeviceCount(&devices);
#if defined(STRATA_USE_HIP)
    const bool none = de == hipErrorNoDevice;
#else
    const bool none = de == cudaErrorNoDevice;
#endif
    if (none || (de == cudaSuccess && devices == 0)) {
        std::printf("no card\n");
        return 77;
    }
    if (de != cudaSuccess) {
        std::printf("FAIL the runtime: %s\n", cudaGetErrorString(de));
        return 1;
    }

    DeferRig g;
    g.bell = (ExpertBell*) host_live(sizeof(ExpertBell));
    g.hx_legacy = (float*) host_live(8 * kEmbd * sizeof(float));
    g.hy_imm = (float*) host_live(8 * kEmbd * sizeof(float));
    for (int s = 0; s < 2; ++s) {
        g.hx_def[s] = (float*) host_live(8 * kEmbd * sizeof(float));
        g.hy_def[s] = (float*) host_live(8 * kEmbd * sizeof(float));
    }
    if (!g.bell || !g.hx_legacy || !g.hy_imm || !g.hx_def[0] || !g.hx_def[1] || !g.hy_def[0] || !g.hy_def[1]) {
        std::printf("FAIL pinned memory\n");
        return 1;
    }
    ck(cudaMalloc(&g.seq, 4 * sizeof(uint32_t)));
    ck(cudaMemset(g.seq, 0, 4 * sizeof(uint32_t)));
    ck(cudaMalloc(&g.slots, (size_t) kLayers * kExperts * sizeof(void*)));
    ck(cudaMalloc(&g.ids, (size_t) kLayers * 8 * kUsed * sizeof(int32_t)));
    ck(cudaMalloc(&g.w, (size_t) kLayers * 8 * kUsed * sizeof(float)));
    ck(cudaMalloc(&g.x, (size_t) kLayers * 8 * kEmbd * sizeof(float)));
    ck(cudaMalloc(&g.imm_acc, 8 * kEmbd * sizeof(float)));
    ck(cudaMalloc(&g.def_acc, 8 * kEmbd * sizeof(float)));
    ck(cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&g.done, cudaEventDisableTiming));

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);

    // 1. Disabled deferral (defer_from == kUsed) matches legacy bell_ring/bell_add bit-for-bit.
    {
        make_layers(g, rng, 1, 0.4f);
        std::vector<float> h_x((size_t) kLayers * kEmbd), acc0(kEmbd);
        for (float& v : h_x) v = nd(rng);
        for (float& v : acc0) v = nd(rng);
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        for (int il = 0; il < kLayers; ++il) {
            bell_ring(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * kUsed, g.w + (size_t) il * kUsed,
                      kExperts, kUsed, kUsed, il, g.x + (size_t) il * kEmbd, g.hx_legacy, kEmbd, g.bell, g.seq, g.st);
            bell_add(g.bell, g.seq, g.hy_imm, g.imm_acc, kEmbd, g.st);
        }
        int ans_leg = 0;
        expect(serve_legacy(g, 1, &ans_leg), "disabled parity: legacy finishes");
        const std::vector<float> ref = down(g.imm_acc, kEmbd);

        ck(cudaMemcpy(g.imm_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int> defer_at(kLayers, kUsed);
        for (int il = 0; il < kLayers; ++il) {
            bell_ring_defer(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * kUsed, g.w + (size_t) il * kUsed,
                            kExperts, kUsed, kUsed, kUsed, il, g.x + (size_t) il * kEmbd, g.hx_def[0], g.hx_def[1],
                            kEmbd, g.bell, g.seq, g.st);
            bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1],
                           il > 0 ? g.def_acc : nullptr, kEmbd, g.st);
        }
        int ans_def = 0, def_rings = 0;
        bool jobs_ok = true;
        expect(serve_defer(g, h_x, 1, 1, defer_at, 0, &ans_def, &def_rings, &jobs_ok),
               "disabled parity: defer finishes");
        expect(jobs_ok && ans_def == ans_leg && def_rings == 0, "disabled parity: ring counts match and 0 deferred");
        expect(down(g.imm_acc, kEmbd) == ref, "disabled parity: imm_acc bit-identical to legacy");
        expect(down(g.def_acc, kEmbd) == acc0, "disabled parity: def_acc untouched");
    }

    // 2. 48-layer split CUDA Graphs (4 + 44) with deferral on R=0 and R=4, last layer non-defer, 20 rounds.
    for (int defer_rank : {0, 4}) {
        make_layers(g, rng, 1, 0.5f);
        std::vector<int> defer_at(kLayers, defer_rank);
        defer_at[kLayers - 1] = kUsed;   // last layer must never defer
        // Simulate Inkling 2 loop-end boundaries (visits 17 and 29) as non-defer too.
        defer_at[17] = kUsed;
        defer_at[29] = kUsed;

        float* sink = nullptr;
        ck(cudaMalloc(&sink, sizeof(float)));
        Big b{};
        b.out = sink;
        cudaGraph_t graph[2] = {};
        cudaGraphExec_t exec[2] = {};
        bool rec = true;
        for (int part = 0; part < 2 && rec; ++part) {
            rec = cudaStreamBeginCapture(g.st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            for (int il = part ? 4 : 0; il < (part ? kLayers : 4) && rec; ++il) {
                bell_ring_defer(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * kUsed,
                                g.w + (size_t) il * kUsed, kExperts, kUsed, kUsed, defer_at[(size_t) il], il,
                                g.x + (size_t) il * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd, g.bell, g.seq, g.st);
                for (int k = 0; k < 15; ++k) filler_kernel<<<1, 64, 0, g.st>>>(b);
                bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1],
                               il > 0 ? g.def_acc : nullptr, kEmbd, g.st);
                for (int k = 0; k < 15; ++k) filler_kernel<<<1, 64, 0, g.st>>>(b);
            }
            rec = rec && cudaStreamEndCapture(g.st, &graph[part]) == cudaSuccess &&
                  cudaGraphInstantiateWithFlags(&exec[part], graph[part], 0) == cudaSuccess;
        }
        expect(rec, defer_rank == 0 ? "graph R=0: 4+44 captured" : "graph R=4: 4+44 captured");

        int want_rings = 0, want_def_rings = 0;
        for (int il = 0; il < kLayers; ++il) {
            const SplitJobs s = expected_split(g, il, 1, defer_at[(size_t) il]);
            if (!s.imm_e.empty() || !s.def_e.empty()) ++want_rings;
            if (!s.def_e.empty()) ++want_def_rings;
        }
        bool all_ok = rec, jobs_ok = true;
        std::vector<float> h_x((size_t) kLayers * kEmbd), imm0(kEmbd), def0(kEmbd);
        for (int round = 0; round < 20 && rec; ++round) {
            for (float& v : h_x) v = nd(rng);
            for (float& v : imm0) v = nd(rng);
            for (float& v : def0) v = nd(rng);
            ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(g.imm_acc, imm0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(g.def_acc, def0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaGraphLaunch(exec[0], g.st));
            ck(cudaGraphLaunch(exec[1], g.st));
            int ans = 0, dr = 0;
            const int delay = round % 3 == 0 ? 250 : 0;
            const bool fin = serve_defer(g, h_x, 1, round, defer_at, delay, &ans, &dr, &jobs_ok);
            std::vector<float> want_imm = imm0, want_def = def0;
            for (int il = 0; il < kLayers; ++il) {
                const SplitJobs s = expected_split(g, il, 1, defer_at[(size_t) il]);
                if (!s.imm_e.empty())
                    for (int i = 0; i < kEmbd; ++i) want_imm[i] += answer_val(il, round, 1, i);
                if (!s.def_e.empty())
                    for (int i = 0; i < kEmbd; ++i) want_def[i] += answer_val(il, round, 2, i);
            }
            uint32_t seq_h[4] = {};
            ck(cudaMemcpy(seq_h, g.seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            const auto got_imm = down(g.imm_acc, kEmbd), got_def = down(g.def_acc, kEmbd);
            if (!fin || ans != want_rings || dr != want_def_rings || seq_h[2] != 0 || seq_h[3] != 0 ||
                max_abs_diff(got_imm, want_imm) > 1e-4f || max_abs_diff(got_def, want_def) > 1e-4f) {
                if (all_ok)
                    std::printf("  R=%d round %d: fin=%d ans=%d/%d dr=%d/%d seq2=%u seq3=%u diff_i=%g diff_d=%g\n",
                                defer_rank, round, (int) fin, ans, want_rings, dr, want_def_rings, seq_h[2], seq_h[3],
                                max_abs_diff(got_imm, want_imm), max_abs_diff(got_def, want_def));
                all_ok = false;
            }
        }
        expect(jobs_ok && all_ok,
               defer_rank == 0 ? "graph R=0: 20 rounds exact, zero dropped output, seq[2]==0"
                               : "graph R=4: 20 rounds exact, zero dropped output, seq[2]==0");
        for (int part = 0; part < 2; ++part) {
            if (exec[part]) cudaGraphExecDestroy(exec[part]);
            if (graph[part]) cudaGraphDestroy(graph[part]);
        }
        cudaFree(sink);
    }

    // 3. Multi-token window (rows = 4) min_rank partitioning in bell_ring_defer.
    {
        constexpr int R = 4;
        make_layers(g, rng, R, 0.5f);
        // Force a shared missed expert across token 0 (rank 1) and token 2 (rank 6) on layer 0.
        int shared_miss = -1;
        for (int e = 0; e < kExperts && shared_miss < 0; ++e)
            if (g.missing[e]) shared_miss = e;
        if (shared_miss >= 0) {
            g.h_ids[0 * kUsed + 1] = shared_miss;
            g.h_ids[2 * kUsed + 6] = shared_miss;
            ck(cudaMemcpy(g.ids, g.h_ids.data(), g.h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        std::vector<float> h_x((size_t) kLayers * R * kEmbd), acc0((size_t) R * kEmbd);
        for (float& v : h_x) v = nd(rng);
        for (float& v : acc0) v = nd(rng);
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, acc0.data(), acc0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, acc0.data(), acc0.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int> defer_at(kLayers, 4);
        defer_at[3] = kUsed;
        for (int il = 0; il < 4; ++il) {
            bell_ring_defer(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * R * kUsed,
                            g.w + (size_t) il * R * kUsed, kExperts, kUsed, kUsed, defer_at[(size_t) il], il,
                            g.x + (size_t) il * R * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd, g.bell, g.seq, g.st, R);
            bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1],
                           il > 0 ? g.def_acc : nullptr, R * kEmbd, g.st);
        }
        int ans = 0, dr = 0;
        bool jobs_ok = true;
        expect(serve_defer(g, h_x, R, 3, defer_at, 0, &ans, &dr, &jobs_ok) && jobs_ok,
               "window rows=4: min_rank split matches host spec across shared experts");
    }

    // 4. ink_defer_add(): causal linear f_conv + state + snapshot rollback equivalence (rows = 4 and 8).
    for (int rows : {4, 8}) {
        constexpr int C = kEmbd, keep = kTaps - 1;
        const unsigned snap_bits = rows == 4 ? 0b0101u : 0b10101010u;
        const int n_snaps = rows == 4 ? 2 : 4;
        const size_t snap_stride = (size_t) keep * C + 32;   // include guard padding between snapshots
        std::vector<float> h_imm((size_t) rows * C), h_def((size_t) rows * C), h_tot((size_t) rows * C);
        std::vector<float> h_st0((size_t) keep * C), h_w((size_t) C * kTaps), h_r0((size_t) rows * C);
        for (size_t i = 0; i < h_imm.size(); ++i) {
            h_imm[i] = nd(rng);
            h_def[i] = nd(rng);
            h_tot[i] = h_imm[i] + h_def[i];
        }
        for (float& v : h_st0) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_r0) v = nd(rng);

        float *d_imm = nullptr, *d_def = nullptr, *d_tot = nullptr, *d_w = nullptr, *d_fc = nullptr;
        float *d_r_ref = nullptr, *d_r_def = nullptr, *d_st_ref = nullptr, *d_st_def = nullptr;
        float *d_sn_ref = nullptr, *d_sn_def = nullptr;
        ck(cudaMalloc(&d_imm, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_def, h_def.size() * sizeof(float)));
        ck(cudaMalloc(&d_tot, h_tot.size() * sizeof(float)));
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        ck(cudaMalloc(&d_fc, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_ref, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_def, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_ref, h_st0.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_def, h_st0.size() * sizeof(float)));
        ck(cudaMalloc(&d_sn_ref, (size_t) n_snaps * snap_stride * sizeof(float)));
        ck(cudaMalloc(&d_sn_def, (size_t) n_snaps * snap_stride * sizeof(float)));

        ck(cudaMemcpy(d_imm, h_imm.data(), h_imm.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_def, h_def.data(), h_def.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_tot, h_tot.data(), h_tot.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_ref, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_def, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_ref, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_def, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemset(d_sn_ref, 0, (size_t) n_snaps * snap_stride * sizeof(float)));
        ck(cudaMemset(d_sn_def, 0, (size_t) n_snaps * snap_stride * sizeof(float)));

        // Reference: single-pass ink_conv_few on fo_imm + fo_def.
        InkConv cref{};
        cref.x = d_tot, cref.state = d_st_ref, cref.w = d_w, cref.out = d_fc, cref.acc = d_r_ref, cref.snap = d_sn_ref;
        ink_conv_few(cref, InkConv{}, C, 1, kTaps, rows, g.st, snap_stride, snap_bits);

        // Deferred: ink_conv_few on fo_imm, then ink_defer_add on fo_def.
        InkConv cdef{};
        cdef.x = d_imm, cdef.state = d_st_def, cdef.w = d_w, cdef.out = d_fc, cdef.acc = d_r_def, cdef.snap = d_sn_def;
        ink_conv_few(cdef, InkConv{}, C, 1, kTaps, rows, g.st, snap_stride, snap_bits);
        ink_defer_add(d_def, d_r_def, d_w, d_st_def, d_sn_def, snap_stride, snap_bits, C, kTaps, rows, g.st);
        ck(cudaStreamSynchronize(g.st));

        const float dr = max_abs_diff(down(d_r_def, h_r0.size()), down(d_r_ref, h_r0.size()));
        const float ds = max_abs_diff(down(d_st_def, h_st0.size()), down(d_st_ref, h_st0.size()));
        const float dn = max_abs_diff(down(d_sn_def, (size_t) n_snaps * snap_stride),
                                      down(d_sn_ref, (size_t) n_snaps * snap_stride));
        expect(dr < 1e-4f && ds < 1e-5f && dn < 1e-5f,
               rows == 4 ? "ink_defer_add rows=4: exact linear f_conv + state + snaps"
                         : "ink_defer_add rows=8: exact linear f_conv + state + snaps");

        cudaFree(d_imm);
        cudaFree(d_def);
        cudaFree(d_tot);
        cudaFree(d_w);
        cudaFree(d_fc);
        cudaFree(d_r_ref);
        cudaFree(d_r_def);
        cudaFree(d_st_ref);
        cudaFree(d_st_def);
        cudaFree(d_sn_ref);
        cudaFree(d_sn_def);
    }

    // 5. ink_defer_add_rows(): multi-sequence step() isolation and zero OOB across 4 sequences.
    {
        constexpr int R = 4, C = kEmbd, keep = kTaps - 1, guard = 64;
        const size_t st_block = (size_t) keep * C + 2 * guard;
        std::vector<float> h_imm((size_t) R * C), h_def((size_t) R * C), h_tot((size_t) R * C);
        std::vector<float> h_r0((size_t) R * C), h_w((size_t) C * kTaps), h_st((size_t) R * st_block, 1234.5f);
        for (size_t i = 0; i < h_imm.size(); ++i) {
            h_imm[i] = nd(rng);
            h_def[i] = nd(rng);
            h_tot[i] = h_imm[i] + h_def[i];
            h_r0[i] = nd(rng);
        }
        for (float& v : h_w) v = nd(rng);
        for (int s = 0; s < R; ++s)
            for (int k = 0; k < keep * C; ++k) h_st[(size_t) s * st_block + guard + k] = nd(rng);

        float *d_imm = nullptr, *d_def = nullptr, *d_tot = nullptr, *d_w = nullptr, *d_fc = nullptr;
        float *d_r_ref = nullptr, *d_r_def = nullptr, *d_st_ref = nullptr, *d_st_def = nullptr;
        ck(cudaMalloc(&d_imm, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_def, h_def.size() * sizeof(float)));
        ck(cudaMalloc(&d_tot, h_tot.size() * sizeof(float)));
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        ck(cudaMalloc(&d_fc, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_ref, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_def, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_ref, h_st.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_def, h_st.size() * sizeof(float)));

        ck(cudaMemcpy(d_imm, h_imm.data(), h_imm.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_def, h_def.data(), h_def.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_tot, h_tot.data(), h_tot.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_ref, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_def, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_def, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));

        InkStateRows st_ref{}, st_def{};
        for (int s = 0; s < R; ++s) {
            st_ref.p[s] = d_st_ref + (size_t) s * st_block + guard;
            st_def.p[s] = d_st_def + (size_t) s * st_block + guard;
        }
        ink_conv_add_rows(d_tot, st_ref, d_w, d_fc, d_r_ref, nullptr, 1.f, 0, C, kTaps, R, g.st);
        ink_conv_add_rows(d_imm, st_def, d_w, d_fc, d_r_def, nullptr, 1.f, 0, C, kTaps, R, g.st);
        ink_defer_add_rows(d_def, d_r_def, d_w, st_def, C, kTaps, R, g.st);
        ck(cudaStreamSynchronize(g.st));

        const float dr = max_abs_diff(down(d_r_def, h_r0.size()), down(d_r_ref, h_r0.size()));
        const auto got_st = down(d_st_def, h_st.size()), ref_st = down(d_st_ref, h_st.size());
        const float ds = max_abs_diff(got_st, ref_st);
        bool guards_ok = true;
        for (int s = 0; s < R; ++s)
            for (int k = 0; k < guard; ++k)
                if (got_st[(size_t) s * st_block + k] != 1234.5f ||
                    got_st[(size_t) s * st_block + guard + keep * C + k] != 1234.5f)
                    guards_ok = false;
        expect(dr < 1e-4f && ds < 1e-5f && guards_ok, "ink_defer_add_rows: 4-seq isolation and zero OOB");

        cudaFree(d_imm);
        cudaFree(d_def);
        cudaFree(d_tot);
        cudaFree(d_w);
        cudaFree(d_fc);
        cudaFree(d_r_ref);
        cudaFree(d_r_def);
        cudaFree(d_st_ref);
        cudaFree(d_st_def);
    }

    // 6. bell_add_ink_defer(): verifies exact f_conv injection + prev_state patch under doorbell sync.
    {
        constexpr int C = kEmbd, keep = kTaps - 1;
        make_layers(g, rng, 1, 1.0f);   // force misses on layer 0 and layer 1
        std::vector<float> h_x((size_t) kLayers * C), h_fo0(C), h_r0(C), h_st0((size_t) keep * C), h_w((size_t) C * kTaps);
        for (float& v : h_x) v = nd(rng);
        for (float& v : h_fo0) v = nd(rng);
        for (float& v : h_r0) v = nd(rng);
        for (float& v : h_st0) v = nd(rng);
        for (float& v : h_w) v = nd(rng);

        float *d_w = nullptr, *d_st = nullptr;
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        ck(cudaMalloc(&d_st, h_st0.size() * sizeof(float)));
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, h_fo0.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, h_r0.data(), C * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> defer_at(kLayers, kUsed);
        defer_at[0] = 0;   // layer 0 defers all misses; layer 1 merges into def_acc with prev_w + prev_state
        bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, kUsed, 0, 0, g.x, g.hx_def[0], g.hx_def[1], C, g.bell,
                        g.seq, g.st);
        bell_add_ink_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], nullptr, nullptr, nullptr, C,
                           kTaps, 1, g.st);
        bell_ring_defer(g.slots + kExperts, g.ids + kUsed, g.w + kUsed, kExperts, kUsed, kUsed, kUsed, 1, g.x + C,
                        g.hx_def[0], g.hx_def[1], C, g.bell, g.seq, g.st);
        bell_add_ink_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], g.def_acc, d_w, d_st, C, kTaps,
                           1, g.st);

        int ans = 0, dr = 0;
        bool jobs_ok = true;
        const bool fin = serve_defer(g, h_x, 1, 9, defer_at, 100, &ans, &dr, &jobs_ok);
        const float norm = 1.f / std::sqrt((float) (kTaps + 1));
        std::vector<float> want_fo = h_fo0, want_r = h_r0, want_st = h_st0;
        for (int c = 0; c < C; ++c) {
            want_fo[c] += answer_val(1, 9, 1, c);
            const float d = answer_val(0, 9, 2, c);
            want_r[c] += d * (1.f + h_w[(size_t) c * kTaps + (kTaps - 1)]) * norm;
            want_st[(size_t) (kTaps - 2) * C + c] += d;
        }
        expect(fin && jobs_ok && ans == 2 && dr == 1 &&
                   max_abs_diff(down(g.imm_acc, C), want_fo) < 1e-5f &&
                   max_abs_diff(down(g.def_acc, C), want_r) < 1e-4f &&
                   max_abs_diff(down(d_st, h_st0.size()), want_st) < 1e-5f,
               "bell_add_ink_defer: exact f_conv + prev_state patch under doorbell");
        cudaFree(d_w);
        cudaFree(d_st);
    }

    // 7. #418 / #483: bell_ring_defer ignores sentinel expert ids (kExperts and -1) without reading slots[kExperts]
    //    or enqueuing invalid jobs into either immediate or deferred shares.
    {
        make_layers(g, rng, 1, 0.0f);   // all real experts resident
        const int last = kLayers - 1;
        for (int k = 0; k < kUsed; ++k) {
            g.h_ids[(size_t) last * kUsed + k] = (k < 4) ? kExperts : -1;
            g.h_w[(size_t) last * kUsed + k] = 0.25f;
        }
        ck(cudaMemcpy(g.ids, g.h_ids.data(), g.h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.w, g.h_w.data(), g.h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> h_x((size_t) kLayers * kEmbd, 1.f), acc0(kEmbd, 0.5f);
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int> defer_at(kLayers, 4);
        bell_ring_defer(g.slots + (size_t) last * kExperts, g.ids + (size_t) last * kUsed, g.w + (size_t) last * kUsed,
                        kExperts, kUsed, kUsed, 4, last, g.x + (size_t) last * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd,
                        g.bell, g.seq, g.st);
        bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], g.def_acc, kEmbd, g.st);
        int ans = 0, dr = 0;
        bool jobs_ok = true;
        const bool fin = serve_defer(g, h_x, 1, 11, defer_at, 0, &ans, &dr, &jobs_ok);
        expect(fin && ans == 0 && dr == 0 && down(g.imm_acc, kEmbd) == acc0 && down(g.def_acc, kEmbd) == acc0,
               "bell_ring_defer: sentinel expert ids (n_expert / -1) ignored with 0 rings");
    }

    // 8. --tail-renorm parity on bell_ring_defer(): scales GPU hits, immediate CPU jobs, and deferred CPU jobs equally.
    {
        std::vector<void*> slots(kExperts, nullptr);
        slots[0] = (void*) (uintptr_t) 0x2000;
        std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
        // k=0 hit(0.40); k=1,2 imm misses(0.20,0.15); k=3,4 def misses(0.10,0.05); k=5,6,7 skipped misses(0.04,0.03,0.03)
        std::vector<float> w0 = {0.40f, 0.20f, 0.15f, 0.10f, 0.05f, 0.04f, 0.03f, 0.03f};
        ck(cudaMemcpy(g.slots, slots.data(), slots.size() * sizeof(void*), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.w, w0.data(), w0.size() * sizeof(float), cudaMemcpyHostToDevice));
        bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, /*skip_from=*/5, /*defer_from=*/3, 0, g.x, g.hx_def[0],
                        g.hx_def[1], kEmbd, g.bell, g.seq, g.st, 1, /*tail_renorm=*/false, nullptr);
        ck(cudaStreamSynchronize(g.st));
        const auto w_off = down(g.w, kUsed);
        const BellDeferSlot& ds_off = g.bell->dslot[g.bell->ring & 1u];
        expect(std::memcmp(w_off.data(), w0.data(), w0.size() * sizeof(float)) == 0 && ds_off.n_imm == 2 &&
                   ds_off.n_def == 2 && ds_off.w[0] == w0[1] && ds_off.w[3] == w0[4],
               "bell_ring_defer tail_renorm=false: w[] and dslot.w bit-identical");

        bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, /*skip_from=*/5, /*defer_from=*/3, 0, g.x, g.hx_def[0],
                        g.hx_def[1], kEmbd, g.bell, g.seq, g.st, 1, /*tail_renorm=*/true, nullptr);
        ck(cudaStreamSynchronize(g.st));
        const uint32_t r = g.bell->ring;
        const BellDeferSlot& ds = g.bell->dslot[r & 1u];
        const auto w_on = down(g.w, kUsed);
        const float sc = 1.0f / 0.90f;
        const bool ok = ds.n_imm == 2 && ds.n_def == 2 && std::fabs(w_on[0] - 0.40f * sc) < 1e-5f &&
                        std::fabs(ds.w[0] - 0.20f * sc) < 1e-5f && std::fabs(ds.w[1] - 0.15f * sc) < 1e-5f &&
                        std::fabs(ds.w[2] - 0.10f * sc) < 1e-5f && std::fabs(ds.w[3] - 0.05f * sc) < 1e-5f;
        expect(ok, "bell_ring_defer tail_renorm: GPU hit, immediate, and deferred CPU weights scaled identically");
    }

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // 9. CUDA fast doorbell defer path (bell_ring_defer_fast, bell_ring_defer_rows_fast, bell_add_defer_fast,
    //    bell_add_q4_defer_fast): bit-exact parity vs baseline across rows=1/3/5, aligned n=2048, unaligned
    //    pointers (hx+1, hy+1, acc+1, fo+1, r+1), odd tails (n=1,3,5,2051), jobs==0, bell->abort==1,
    //    tail_renorm==true, seq wraparound (0xFFFFFFFE->0xFFFFFFFF->1), and CUDA Graph capture + >=32 replays.
    {
        struct ScopedBellFastOverride {
            explicit ScopedBellFastOverride(int m) { cuda_bell_fast_override(m); }
            ~ScopedBellFastOverride() { cuda_bell_fast_override(-1); }
        };

        constexpr int kDMaxRows = 5;
        constexpr int kDMaxN = 2051;
        constexpr int kDPad = 8;
        constexpr int kDLayers = 6;
        constexpr int kMaxHc = 10;
        constexpr size_t kDBufFloats = (size_t) kDMaxRows * kDMaxN + 2 * kDPad;
        constexpr size_t kRBufFloats = (size_t) kDMaxRows * kMaxHc * kDMaxN + 2 * kDPad;

        ExpertBell* dbell = (ExpertBell*) host_live(sizeof(ExpertBell));
        float* hx_d[2] = {(float*) host_live(kDBufFloats * sizeof(float)),
                          (float*) host_live(kDBufFloats * sizeof(float))};
        float* hy_i = (float*) host_live(kDBufFloats * sizeof(float));
        float* hy_d[2] = {(float*) host_live(kDBufFloats * sizeof(float)),
                          (float*) host_live(kDBufFloats * sizeof(float))};
        uint32_t* dseq = nullptr;
        void** dslots = nullptr;
        int32_t* dids = nullptr;
        float *dw = nullptr, *dx = nullptr, *dimm = nullptr, *ddef = nullptr, *desc = nullptr;
        float *dfo = nullptr, *dr = nullptr, *dpinj = nullptr;
        ck(cudaMalloc(&dseq, 4 * sizeof(uint32_t)));
        ck(cudaMalloc(&dslots, (size_t) kDLayers * kExperts * sizeof(void*)));
        ck(cudaMalloc(&dids, (size_t) kDLayers * kDMaxRows * kUsed * sizeof(int32_t)));
        ck(cudaMalloc(&dw, (size_t) kDLayers * kDMaxRows * kUsed * sizeof(float)));
        ck(cudaMalloc(&dx, (size_t) kDLayers * kDBufFloats * sizeof(float)));
        ck(cudaMalloc(&dimm, kDBufFloats * sizeof(float)));
        ck(cudaMalloc(&ddef, kDBufFloats * sizeof(float)));
        ck(cudaMalloc(&desc, kExperts * sizeof(float)));
        ck(cudaMalloc(&dfo, kDBufFloats * sizeof(float)));
        ck(cudaMalloc(&dr, kRBufFloats * sizeof(float)));
        ck(cudaMalloc(&dpinj, (size_t) kDLayers * kDMaxRows * kMaxHc * sizeof(float)));

        struct RingRecord {
            uint32_t seq;
            int32_t layer, n_imm, n_def, rows;
            std::vector<int32_t> e, row;
            std::vector<float> w, hx;
        };

        auto serve_defer_rec = [&](ExpertBell* b, uint32_t& seen, float* hx0, float* hx1, float* hy_imm_p,
                                   float* hy_def0_p, float* hy_def1_p, int total, int round_tag,
                                   std::vector<RingRecord>* recs) -> bool {
            ck(cudaEventRecord(g.done, g.st));
            (void) cudaStreamQuery(g.st);
            const Clock::time_point t0 = Clock::now();
            for (;;) {
                const uint32_t r = b->ring;
                if (r != seen) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    uint32_t next_r = seen + 1u;
                    if (next_r == 0u) next_r = 1u;
                    seen = next_r;
                    const BellDeferSlot& ds = b->dslot[next_r & 1u];
                    const int il = ds.layer;
                    const int n_imm = ds.n_imm;
                    const int n_def = ds.n_def;
                    const int ds_rows = ds.rows;
                    const float* hx_p = (next_r & 1u) ? hx1 : hx0;
                    std::vector<float> hx_snap(hx_p, hx_p + total);
                    if (recs) {
                        RingRecord rec{};
                        rec.seq = next_r;
                        rec.layer = il;
                        rec.n_imm = n_imm;
                        rec.n_def = n_def;
                        rec.rows = ds_rows;
                        const int tot_j = n_imm + n_def;
                        rec.e.assign(ds.e, ds.e + tot_j);
                        rec.row.assign(ds.row, ds.row + tot_j);
                        rec.w.assign(ds.w, ds.w + tot_j);
                        rec.hx = hx_snap;
                        recs->push_back(std::move(rec));
                    }
                    if (n_imm > 0) {
                        for (int i = 0; i < total; ++i)
                            hy_imm_p[i] = hx_snap[i] * 0.125f + answer_val(il, round_tag, 1, i);
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    b->ack = next_r;
                    if (n_def > 0) {
                        float* hd_p = (next_r & 1u) ? hy_def1_p : hy_def0_p;
                        for (int i = 0; i < total; ++i)
                            hd_p[i] = hx_snap[i] * -0.0625f + answer_val(il, round_tag, 2, i);
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    b->ack_def = next_r;
                    continue;
                }
                const cudaError_t q = cudaEventQuery(g.done);
                if (q == cudaSuccess) return true;
                if (q != cudaErrorNotReady || Clock::now() - t0 > std::chrono::seconds(10)) {
                    b->abort = 1;
                    ck(cudaStreamSynchronize(g.st));
                    b->abort = 0;
                    seen = b->ring;
                    b->ack = seen;
                    b->ack_def = seen;
                    return false;
                }
            }
        };

        auto recs_equal = [](const std::vector<RingRecord>& a, const std::vector<RingRecord>& b) -> bool {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].seq != b[i].seq || a[i].layer != b[i].layer || a[i].n_imm != b[i].n_imm ||
                    a[i].n_def != b[i].n_def || a[i].rows != b[i].rows || a[i].e != b[i].e || a[i].row != b[i].row ||
                    std::memcmp(a[i].w.data(), b[i].w.data(), a[i].w.size() * sizeof(float)) != 0 ||
                    std::memcmp(a[i].hx.data(), b[i].hx.data(), a[i].hx.size() * sizeof(float)) != 0)
                    return false;
            }
            return true;
        };

        // 9a. Bit-exact bell_ring_defer, bell_ring_defer_rows, and bell_add_defer parity across shapes/alignments/odd tails
        {
            struct DeferCase {
                int rows, n, x_off, hx_off, hy_off, acc_off;
                bool independent;
                const char* name;
            };
            const DeferCase cases[] = {
                {1, 2048, 0, 0, 0, 0, false, "defer rows=1 n=2048 aligned"},
                {3, 2048, 0, 0, 0, 0, false, "defer rows=3 n=2048 aligned"},
                {5, 2048, 0, 0, 0, 0, false, "defer rows=5 n=2048 aligned"},
                {3, 2048, 0, 0, 0, 0, true, "defer_rows rows=3 n=2048 aligned"},
                {5, 2048, 0, 0, 0, 0, true, "defer_rows rows=5 n=2048 aligned"},
                {3, 2048, 1, 1, 1, 1, false, "defer rows=3 n=2048 x+1 hx+1 hy+1 acc+1"},
                {3, 2048, 0, 0, 1, 1, true, "defer_rows rows=3 n=2048 hy+1 acc+1"},
                {1, 1, 0, 0, 0, 0, false, "defer rows=1 n=1 odd"},
                {1, 3, 0, 0, 0, 0, false, "defer rows=1 n=3 odd"},
                {1, 5, 0, 0, 0, 0, false, "defer rows=1 n=5 odd"},
                {3, 5, 0, 0, 0, 0, true, "defer_rows rows=3 n=5 odd"},
                {5, 2051, 0, 0, 0, 0, false, "defer rows=5 n=2051 odd"},
            };

            std::vector<void*> hs((size_t) kDLayers * kExperts);
            std::vector<int32_t> hi((size_t) kDLayers * kDMaxRows * kUsed);
            std::vector<float> hw(hi.size());
            std::uniform_real_distribution<float> u(0.05f, 1.f);
            for (int il = 0; il < kDLayers; ++il) {
                for (int e = 0; e < kExperts; ++e)
                    hs[(size_t) il * kExperts + e] = (il != 2 && (e + il) % 2 == 0) ? nullptr : (void*) (uintptr_t) (0x7000 + e);
                for (int t = 0; t < kDMaxRows; ++t) {
                    for (int k = 0; k < kUsed; ++k) {
                        // Intentionally share a missed expert across rows at rank 1 and rank 6 to test independent=false vs true
                        int e = (il * 5 + t * 7 + k * 2) % kExperts;
                        if (t == 0 && k == 1) e = (il % 2 == 0) ? 0 : 1;
                        if (t == 2 && k == 6) e = (il % 2 == 0) ? 0 : 1;
                        hi[((size_t) il * kDMaxRows + t) * kUsed + k] = e;
                        hw[((size_t) il * kDMaxRows + t) * kUsed + k] = u(rng);
                    }
                }
            }
            ck(cudaMemcpy(dslots, hs.data(), hs.size() * sizeof(void*), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dids, hi.data(), hi.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            bool all_ok = true;
            for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                const DeferCase& tc = cases[ci];
                const int total = tc.rows * tc.n;
                std::vector<float> x_init((size_t) kDLayers * kDBufFloats, 555.25f);
                std::vector<float> imm_init(kDBufFloats, -222.5f), def_init(kDBufFloats, 333.75f);
                for (int il = 0; il < kDLayers; ++il)
                    for (int i = 0; i < total; ++i) x_init[(size_t) il * kDBufFloats + tc.x_off + i] = nd(rng);
                for (int i = 0; i < total; ++i) {
                    imm_init[(size_t) tc.acc_off + i] = nd(rng);
                    def_init[(size_t) tc.acc_off + i] = nd(rng);
                }

                std::vector<RingRecord> recs[2];
                std::vector<float> imm_out[2], def_out[2];
                uint32_t seq_out[2][4] = {};
                bool fin[2] = {false, false};
                for (int mode = 0; mode < 2; ++mode) {
                    ScopedBellFastOverride ov(mode);
                    std::memset(dbell, 0, sizeof(ExpertBell));
                    ck(cudaMemset(dseq, 0, 4 * sizeof(uint32_t)));
                    ck(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(dx, x_init.data(), x_init.size() * sizeof(float), cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(dimm, imm_init.data(), kDBufFloats * sizeof(float), cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(ddef, def_init.data(), kDBufFloats * sizeof(float), cudaMemcpyHostToDevice));
                    uint32_t seen = 0;
                    for (int il = 0; il < 4; ++il) {
                        const int def_from = (il == 3) ? kUsed : 4;
                        if (tc.independent) {
                            bell_ring_defer_rows(dslots + (size_t) il * kExperts,
                                                 dids + (size_t) il * kDMaxRows * kUsed,
                                                 dw + (size_t) il * kDMaxRows * kUsed, kExperts, kUsed, kUsed, def_from,
                                                 il, dx + (size_t) il * kDBufFloats + tc.x_off, hx_d[0] + tc.hx_off,
                                                 hx_d[1] + tc.hx_off, tc.n, dbell, dseq, g.st, tc.rows, false, nullptr);
                        } else {
                            bell_ring_defer(dslots + (size_t) il * kExperts, dids + (size_t) il * kDMaxRows * kUsed,
                                            dw + (size_t) il * kDMaxRows * kUsed, kExperts, kUsed, kUsed, def_from, il,
                                            dx + (size_t) il * kDBufFloats + tc.x_off, hx_d[0] + tc.hx_off,
                                            hx_d[1] + tc.hx_off, tc.n, dbell, dseq, g.st, tc.rows);
                        }
                        bell_add_defer(dbell, dseq, hy_i + tc.hy_off, dimm + tc.acc_off, hy_d[0] + tc.hy_off,
                                       hy_d[1] + tc.hy_off, il > 0 ? (ddef + tc.acc_off) : nullptr, total, g.st);
                    }
                    fin[mode] = serve_defer_rec(dbell, seen, hx_d[0] + tc.hx_off, hx_d[1] + tc.hx_off, hy_i + tc.hy_off,
                                                hy_d[0] + tc.hy_off, hy_d[1] + tc.hy_off, total, (int) ci + 1,
                                                &recs[mode]);
                    imm_out[mode] = down(dimm, kDBufFloats);
                    def_out[mode] = down(ddef, kDBufFloats);
                    ck(cudaMemcpy(seq_out[mode], dseq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                }
                const bool ok = fin[0] && fin[1] && !recs[0].empty() && recs_equal(recs[0], recs[1]) &&
                                std::memcmp(imm_out[0].data(), imm_out[1].data(), kDBufFloats * sizeof(float)) == 0 &&
                                std::memcmp(def_out[0].data(), def_out[1].data(), kDBufFloats * sizeof(float)) == 0 &&
                                std::memcmp(seq_out[0], seq_out[1], sizeof(seq_out[0])) == 0 &&
                                seq_out[1][2] == 0 && seq_out[1][3] == 0;
                if (!ok) {
                    std::printf("  bell_defer_fast parity mismatch on case: %s\n", tc.name);
                    all_ok = false;
                }
            }
            expect(all_ok,
                   "cuda bell_defer_fast: bit-exact parity across defer/defer_rows, rows=1/3/5, unaligned, odd tails");
        }

        // 9b. Defer edge cases: jobs==0 preserving seq[2], bell->abort==1, tail_renorm+escale, seq wraparound
        {
            // bell->abort == 1
            {
                ScopedBellFastOverride ov(1);
                std::vector<void*> all_miss(kExperts, nullptr);
                std::vector<float> imm0(2048, 1.5f), def0(2048, -2.5f);
                std::memset(dbell, 0, sizeof(ExpertBell));
                dbell->abort = 1;
                std::atomic_thread_fence(std::memory_order_release);
                ck(cudaMemset(dseq, 0, 4 * sizeof(uint32_t)));
                ck(cudaMemcpy(dslots, all_miss.data(), all_miss.size() * sizeof(void*), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dimm, imm0.data(), imm0.size() * sizeof(float), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(ddef, def0.data(), def0.size() * sizeof(float), cudaMemcpyHostToDevice));
                bell_ring_defer(dslots, dids, dw, kExperts, kUsed, kUsed, 4, 0, dx, hx_d[0], hx_d[1], 2048, dbell, dseq,
                                g.st, 1);
                bell_add_defer(dbell, dseq, hy_i, dimm, hy_d[0], hy_d[1], ddef, 2048, g.st);
                ck(cudaStreamSynchronize(g.st));
                uint32_t sh[4] = {9, 9, 9, 9};
                ck(cudaMemcpy(sh, dseq, sizeof(sh), cudaMemcpyDeviceToHost));
                const auto gi = down(dimm, 2048), gd = down(ddef, 2048);
                expect(dbell->ring == 0 && sh[0] == 0 && sh[1] == 0 && sh[2] == 0 && sh[3] == 0 &&
                           std::memcmp(gi.data(), imm0.data(), 2048 * sizeof(float)) == 0 &&
                           std::memcmp(gd.data(), def0.data(), 2048 * sizeof(float)) == 0,
                       "cuda bell_defer_fast: bell->abort==1 exits immediately with 0 rings");
            }

            // tail_renorm == true + escale bit-exact vs baseline
            {
                std::vector<void*> h_slots(kExperts, nullptr);
                h_slots[0] = (void*) (uintptr_t) 0x8000;
                h_slots[1] = (void*) (uintptr_t) 0x8001;
                std::vector<int32_t> h_ids(3 * kUsed);
                std::vector<float> h_esc(kExperts, 1.f), h_w0(3 * kUsed);
                for (int e = 0; e < kExperts; ++e) h_esc[e] = (e % 2 ? -0.75f : 1.25f) * (1.f + 0.04f * (e % 5));
                for (int t = 0; t < 3; ++t)
                    for (int k = 0; k < kUsed; ++k) {
                        const int e = (k + t * 3) % kExperts;
                        h_ids[(size_t) t * kUsed + k] = e;
                        h_w0[(size_t) t * kUsed + k] = (0.35f - 0.04f * k) * h_esc[e];
                    }
                ck(cudaMemcpy(dslots, h_slots.data(), h_slots.size() * sizeof(void*), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(desc, h_esc.data(), h_esc.size() * sizeof(float), cudaMemcpyHostToDevice));

                std::vector<float> w_out[2], dw_out[2];
                int n_imm[2] = {-1, -1}, n_def[2] = {-1, -1};
                for (int mode = 0; mode < 2; ++mode) {
                    ScopedBellFastOverride ov(mode);
                    std::memset(dbell, 0, sizeof(ExpertBell));
                    ck(cudaMemset(dseq, 0, 4 * sizeof(uint32_t)));
                    ck(cudaMemcpy(dw, h_w0.data(), h_w0.size() * sizeof(float), cudaMemcpyHostToDevice));
                    bell_ring_defer(dslots, dids, dw, kExperts, kUsed, /*skip_from=*/5, /*defer_from=*/3, 0, dx,
                                    hx_d[0], hx_d[1], 2048, dbell, dseq, g.st, 3, /*tail_renorm=*/true, desc);
                    ck(cudaStreamSynchronize(g.st));
                    const BellDeferSlot& ds = dbell->dslot[dbell->ring & 1u];
                    w_out[mode] = down(dw, h_w0.size());
                    n_imm[mode] = ds.n_imm;
                    n_def[mode] = ds.n_def;
                    dw_out[mode].assign(ds.w, ds.w + ds.n_imm + ds.n_def);
                }
                expect(n_imm[0] == n_imm[1] && n_def[0] == n_def[1] && n_imm[0] > 0 && n_def[0] > 0 &&
                           std::memcmp(w_out[0].data(), w_out[1].data(), w_out[0].size() * sizeof(float)) == 0 &&
                           std::memcmp(dw_out[0].data(), dw_out[1].data(), dw_out[0].size() * sizeof(float)) == 0,
                       "cuda bell_defer_fast: tail_renorm=true + escale bit-exact vs baseline");
            }

            // seq wraparound: 0xFFFFFFFDu -> 0xFFFFFFFEu (slot 0, defer) -> 0xFFFFFFFFu (slot 1, non-defer, merges slot 0)
            // -> 1u (slot 1, defer, skips 0 without slot collision) -> 2u (slot 0, non-defer, merges slot 1)
            {
                std::vector<void*> all_miss((size_t) 4 * kExperts, nullptr);
                std::vector<int32_t> h_ids((size_t) 4 * kUsed);
                std::vector<float> h_w(h_ids.size(), 0.125f), x_init((size_t) 4 * 2048), imm0(2048), def0(2048);
                for (int il = 0; il < 4; ++il)
                    for (int k = 0; k < kUsed; ++k) h_ids[(size_t) il * kUsed + k] = (il * 4 + k) % kExperts;
                for (float& v : x_init) v = nd(rng);
                for (float& v : imm0) v = nd(rng);
                for (float& v : def0) v = nd(rng);
                ck(cudaMemcpy(dslots, all_miss.data(), all_miss.size() * sizeof(void*), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dw, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dx, x_init.data(), x_init.size() * sizeof(float), cudaMemcpyHostToDevice));

                std::vector<RingRecord> recs[2];
                std::vector<float> imm_out[2], def_out[2];
                uint32_t seq_end[2][4] = {};
                bool fin[2] = {false, false};
                for (int mode = 0; mode < 2; ++mode) {
                    ScopedBellFastOverride ov(mode);
                    std::memset(dbell, 0, sizeof(ExpertBell));
                    dbell->ring = 0xFFFFFFFDu;
                    dbell->ack = 0xFFFFFFFDu;
                    dbell->ack_def = 0xFFFFFFFDu;
                    uint32_t init_seq[4] = {0xFFFFFFFDu, 0u, 0u, 0u};
                    ck(cudaMemcpy(dseq, init_seq, sizeof(init_seq), cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(dimm, imm0.data(), imm0.size() * sizeof(float), cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(ddef, def0.data(), def0.size() * sizeof(float), cudaMemcpyHostToDevice));
                    uint32_t seen = 0xFFFFFFFDu;
                    for (int il = 0; il < 4; ++il) {
                        const int def_from = (il == 1 || il == 3) ? kUsed : 4;
                        bell_ring_defer(dslots + (size_t) il * kExperts, dids + (size_t) il * kUsed,
                                        dw + (size_t) il * kUsed, kExperts, kUsed, kUsed, def_from, il,
                                        dx + (size_t) il * 2048, hx_d[0], hx_d[1], 2048, dbell, dseq, g.st, 1);
                        bell_add_defer(dbell, dseq, hy_i, dimm, hy_d[0], hy_d[1], il > 0 ? ddef : nullptr, 2048, g.st);
                    }
                    fin[mode] = serve_defer_rec(dbell, seen, hx_d[0], hx_d[1], hy_i, hy_d[0], hy_d[1], 2048, 77,
                                                &recs[mode]);
                    imm_out[mode] = down(dimm, 2048);
                    def_out[mode] = down(ddef, 2048);
                    ck(cudaMemcpy(seq_end[mode], dseq, sizeof(seq_end[mode]), cudaMemcpyDeviceToHost));
                }
                const bool seq_vals_ok = recs[1].size() == 4 && recs[1][0].seq == 0xFFFFFFFEu &&
                                         recs[1][1].seq == 0xFFFFFFFFu && recs[1][2].seq == 1u &&
                                         recs[1][3].seq == 2u && seq_end[1][0] == 2u && seq_end[1][1] == 0u &&
                                         seq_end[1][2] == 0u && seq_end[1][3] == 0u;
                expect(fin[0] && fin[1] && seq_vals_ok && recs_equal(recs[0], recs[1]) &&
                           std::memcmp(imm_out[0].data(), imm_out[1].data(), 2048 * sizeof(float)) == 0 &&
                           std::memcmp(def_out[0].data(), def_out[1].data(), 2048 * sizeof(float)) == 0,
                       "cuda bell_defer_fast: seq wraparound (0xFFFFFFFE->0xFFFFFFFF->1->2) bit-exact vs baseline");
            }
        }

        // 9c. bell_add_q4_defer_fast parity: rows=1/3/5, hc=4 & hc=10, aligned/unaligned, odd tails, and vector==scalar 0-ULP
        {
            struct Q4Case {
                int rows, n_embd, hc, off;
                const char* name;
            };
            const Q4Case q4_cases[] = {
                {1, 2048, 4, 0, "q4 rows=1 n=2048 hc=4 aligned"},
                {3, 2048, 4, 0, "q4 rows=3 n=2048 hc=4 aligned"},
                {5, 2048, 4, 0, "q4 rows=5 n=2048 hc=4 aligned"},
                {3, 2048, 10, 0, "q4 rows=3 n=2048 hc=10 aligned"},
                {3, 2048, 4, 1, "q4 rows=3 n=2048 hc=4 unaligned(+1)"},
                {3, 2048, 10, 1, "q4 rows=3 n=2048 hc=10 unaligned(+1)"},
                {1, 1, 4, 0, "q4 rows=1 n=1 hc=4 odd"},
                {1, 3, 4, 0, "q4 rows=1 n=3 hc=4 odd"},
                {1, 5, 4, 0, "q4 rows=1 n=5 hc=4 odd"},
                {5, 2051, 4, 0, "q4 rows=5 n=2051 hc=4 odd"},
            };

            std::vector<void*> all_miss((size_t) 3 * kExperts, nullptr);
            std::vector<int32_t> h_ids((size_t) 3 * kDMaxRows * kUsed);
            std::vector<float> h_w(h_ids.size(), 0.125f);
            for (int il = 0; il < 3; ++il)
                for (int t = 0; t < kDMaxRows; ++t)
                    for (int k = 0; k < kUsed; ++k)
                        h_ids[((size_t) il * kDMaxRows + t) * kUsed + k] = (il * 7 + t * 5 + k) % kExperts;
            ck(cudaMemcpy(dslots, all_miss.data(), all_miss.size() * sizeof(void*), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dw, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

            auto run_q4_case = [&](int rows, int n_embd, int hc, int off, const std::vector<float>& x_in,
                                   const std::vector<float>& fo0, const std::vector<float>& r0,
                                   const std::vector<float>& pinj, std::vector<float>& fo_out,
                                   std::vector<float>& r_out) -> bool {
                const int total = rows * n_embd;
                const size_t r_tot = (size_t) rows * hc * n_embd;
                std::memset(dbell, 0, sizeof(ExpertBell));
                ck(cudaMemset(dseq, 0, 4 * sizeof(uint32_t)));
                std::vector<float> x_pad((size_t) 3 * kDBufFloats, 0.f);
                std::vector<float> fo_pad(kDBufFloats, 99.f), r_pad(kRBufFloats, -77.f);
                for (int il = 0; il < 3; ++il)
                    std::copy_n(x_in.data() + (size_t) il * total, total, x_pad.data() + (size_t) il * kDBufFloats + off);
                std::copy_n(fo0.data(), total, fo_pad.data() + off);
                std::copy_n(r0.data(), r_tot, r_pad.data() + off);
                ck(cudaMemcpy(dx, x_pad.data(), x_pad.size() * sizeof(float), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dfo, fo_pad.data(), fo_pad.size() * sizeof(float), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dr, r_pad.data(), r_pad.size() * sizeof(float), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dpinj, pinj.data(), pinj.size() * sizeof(float), cudaMemcpyHostToDevice));

                uint32_t seen = 0;
                for (int il = 0; il < 3; ++il) {
                    const int def_from = (il == 2) ? kUsed : 4;
                    bell_ring_defer_fast(dslots + (size_t) il * kExperts, dids + (size_t) il * kDMaxRows * kUsed,
                                         dw + (size_t) il * kDMaxRows * kUsed, kExperts, kUsed, kUsed, def_from, il,
                                         dx + (size_t) il * kDBufFloats + off, hx_d[0] + off, hx_d[1] + off, n_embd,
                                         dbell, dseq, g.st, rows);
                    bell_add_q4_defer_fast(dbell, dseq, hy_i + off, dfo + off, hy_d[0] + off, hy_d[1] + off,
                                           il > 0 ? (dr + off) : nullptr,
                                           il > 0 ? (dpinj + (size_t) (il - 1) * rows * hc) : nullptr, n_embd, hc, rows,
                                           g.st);
                }
                const bool ok = serve_defer_rec(dbell, seen, hx_d[0] + off, hx_d[1] + off, hy_i + off, hy_d[0] + off,
                                                hy_d[1] + off, total, 19, nullptr);
                const auto fo_got = down(dfo, kDBufFloats);
                const auto r_got = down(dr, kRBufFloats);
                fo_out.assign(fo_got.begin() + off, fo_got.begin() + off + total);
                r_out.assign(r_got.begin() + off, r_got.begin() + off + r_tot);
                return ok;
            };

            bool q4_ok = true;
            for (const Q4Case& tc : q4_cases) {
                const int total = tc.rows * tc.n_embd;
                const size_t r_tot = (size_t) tc.rows * tc.hc * tc.n_embd;
                std::vector<float> x_in((size_t) 3 * total), fo0(total), r0(r_tot), pinj((size_t) 3 * tc.rows * tc.hc);
                for (float& v : x_in) v = nd(rng);
                for (float& v : fo0) v = nd(rng);
                for (float& v : r0) v = nd(rng);
                for (float& v : pinj) v = nd(rng);

                std::vector<float> fo_got, r_got;
                const bool fin = run_q4_case(tc.rows, tc.n_embd, tc.hc, tc.off, x_in, fo0, r0, pinj, fo_got, r_got);

                // Host reference
                std::vector<float> fo_ref = fo0, r_ref = r0;
                for (int il = 0; il < 3; ++il) {
                    const float* x_il = x_in.data() + (size_t) il * total;
                    for (int i = 0; i < total; ++i) fo_ref[i] += x_il[i] * 0.125f + answer_val(il, 19, 1, i);
                    if (il > 0) {
                        const float* x_prev = x_in.data() + (size_t) (il - 1) * total;
                        const float* inj_prev = pinj.data() + (size_t) (il - 1) * tc.rows * tc.hc;
                        for (int t = 0; t < tc.rows; ++t) {
                            for (int c = 0; c < tc.hc; ++c) {
                                const float gw = 2.0f / (1.0f + std::exp(-(inj_prev[(size_t) t * tc.hc + c] / float(tc.hc))));
                                for (int i = 0; i < tc.n_embd; ++i) {
                                    const float d = x_prev[(size_t) t * tc.n_embd + i] * -0.0625f +
                                                    answer_val(il - 1, 19, 2, t * tc.n_embd + i);
                                    const size_t ri = ((size_t) t * tc.hc + c) * tc.n_embd + i;
                                    r_ref[ri] = std::fmaf(d, gw, r_ref[ri]);
                                }
                            }
                        }
                    }
                }
                const bool ref_ok = fin && std::memcmp(fo_got.data(), fo_ref.data(), total * sizeof(float)) == 0 &&
                                    max_abs_diff(r_got, r_ref) < 1e-5f;
                if (!ref_ok) {
                    std::printf("  bell_add_q4_defer_fast mismatch on case: %s (r_diff=%g)\n", tc.name,
                                max_abs_diff(r_got, r_ref));
                    q4_ok = false;
                }
                // For aligned n_embd==2048 cases, also prove 0-ULP GPU bit-exactness between float4 (off=0) and scalar (off=1).
                if (tc.off == 0 && tc.n_embd == 2048) {
                    std::vector<float> fo_s, r_s;
                    const bool fin_s = run_q4_case(tc.rows, tc.n_embd, tc.hc, 1, x_in, fo0, r0, pinj, fo_s, r_s);
                    if (!fin_s || std::memcmp(fo_got.data(), fo_s.data(), total * sizeof(float)) != 0 ||
                        std::memcmp(r_got.data(), r_s.data(), r_tot * sizeof(float)) != 0) {
                        std::printf("  bell_add_q4_defer_fast vec4 vs scalar 0-ULP mismatch on case: %s\n", tc.name);
                        q4_ok = false;
                    }
                }
            }
            expect(q4_ok, "cuda bell_add_q4_defer_fast: exact parity (rows=1/3/5, hc=4/10, aligned/unaligned, odd, 0-ULP vec4==scalar)");
        }

        // 9d. Real CUDA Graph capture + replay (>= 32 launches: 36 launches x 6 layers, rows=3, n=2048)
        {
            constexpr int kGLayers = 6, kGRows = 3, kGN = 2048, kGLaunches = 36;
            const int total = kGRows * kGN;
            std::vector<void*> hs((size_t) kGLayers * kExperts);
            std::vector<int32_t> hi((size_t) kGLayers * kGRows * kUsed);
            std::vector<float> hw(hi.size()), hx_all((size_t) kGLayers * total), imm0(total), def0(total);
            std::uniform_real_distribution<float> u(0.05f, 1.f);
            for (int il = 0; il < kGLayers; ++il) {
                for (int e = 0; e < kExperts; ++e)
                    hs[(size_t) il * kExperts + e] = (il != 2 && (e + il) % 2 == 0) ? nullptr : (void*) (uintptr_t) (0x9000 + e);
                for (int t = 0; t < kGRows; ++t)
                    for (int k = 0; k < kUsed; ++k) {
                        hi[((size_t) il * kGRows + t) * kUsed + k] = (il * 3 + t * 5 + k) % kExperts;
                        hw[((size_t) il * kGRows + t) * kUsed + k] = u(rng);
                    }
            }
            for (float& v : hx_all) v = nd(rng);
            for (float& v : imm0) v = nd(rng);
            for (float& v : def0) v = nd(rng);
            ck(cudaMemcpy(dslots, hs.data(), hs.size() * sizeof(void*), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dids, hi.data(), hi.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dx, hx_all.data(), hx_all.size() * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<float> imm_graph[2], def_graph[2];
            uint32_t seq_graph[2][4] = {};
            bool g_ok[2] = {true, true};
            for (int mode = 0; mode < 2; ++mode) {
                ScopedBellFastOverride ov(mode);
                std::memset(dbell, 0, sizeof(ExpertBell));
                ck(cudaMemset(dseq, 0, 4 * sizeof(uint32_t)));
                ck(cudaMemcpy(dimm, imm0.data(), imm0.size() * sizeof(float), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(ddef, def0.data(), def0.size() * sizeof(float), cudaMemcpyHostToDevice));
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                bool rec = cudaStreamBeginCapture(g.st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                for (int il = 0; il < kGLayers && rec; ++il) {
                    const int def_from = (il == kGLayers - 1) ? kUsed : 4;
                    bell_ring_defer(dslots + (size_t) il * kExperts, dids + (size_t) il * kGRows * kUsed,
                                    dw + (size_t) il * kGRows * kUsed, kExperts, kUsed, kUsed, def_from, il,
                                    dx + (size_t) il * total, hx_d[0], hx_d[1], kGN, dbell, dseq, g.st, kGRows);
                    bell_add_defer(dbell, dseq, hy_i, dimm, hy_d[0], hy_d[1], il > 0 ? ddef : nullptr, total, g.st);
                }
                rec = rec && cudaStreamEndCapture(g.st, &gr) == cudaSuccess &&
                      cudaGraphInstantiateWithFlags(&ex, gr, 0) == cudaSuccess;
                g_ok[mode] = rec;
                uint32_t seen = 0;
                for (int launch = 0; launch < kGLaunches && g_ok[mode]; ++launch) {
                    ck(cudaGraphLaunch(ex, g.st));
                    if (!serve_defer_rec(dbell, seen, hx_d[0], hx_d[1], hy_i, hy_d[0], hy_d[1], total, 200 + launch,
                                         nullptr)) {
                        g_ok[mode] = false;
                        break;
                    }
                }
                imm_graph[mode] = down(dimm, total);
                def_graph[mode] = down(ddef, total);
                ck(cudaMemcpy(seq_graph[mode], dseq, sizeof(seq_graph[mode]), cudaMemcpyDeviceToHost));
                if (ex) cudaGraphExecDestroy(ex);
                if (gr) cudaGraphDestroy(gr);
            }
            expect(g_ok[0] && g_ok[1] && seq_graph[1][2] == 0 && seq_graph[1][3] == 0 &&
                       std::memcmp(imm_graph[0].data(), imm_graph[1].data(), total * sizeof(float)) == 0 &&
                       std::memcmp(def_graph[0].data(), def_graph[1].data(), total * sizeof(float)) == 0 &&
                       std::memcmp(seq_graph[0], seq_graph[1], sizeof(seq_graph[0])) == 0,
                   "cuda bell_defer_fast: CUDA Graph capture + 36 replays bit-exact vs baseline");
        }

        cudaFree(dseq);
        cudaFree(dslots);
        cudaFree(dids);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dimm);
        cudaFree(ddef);
        cudaFree(desc);
        cudaFree(dfo);
        cudaFree(dr);
        cudaFree(dpinj);
        cudaFreeHost(dbell);
        cudaFreeHost(hx_d[0]);
        cudaFreeHost(hx_d[1]);
        cudaFreeHost(hy_i);
        cudaFreeHost(hy_d[0]);
        cudaFreeHost(hy_d[1]);
    }
#endif

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess && e != cudaErrorNotReady) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        ++failed;
    }
    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
