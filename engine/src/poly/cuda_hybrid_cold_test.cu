// src/poly/cuda_hybrid_cold_test.cu - Exhaustive host policy and live GPU kernel parity tests
// for CUDA hybrid CPU + GPU-PCIe parallel cold-expert split.
//
// Usage: poly_hybrid_cold_test (exit 0: all checks pass; 77: no CUDA device for GPU portion)
#include "cuda_hybrid_cold_policy.hpp"
#include "cuda_hybrid_cold_split.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace strata::poly;

int g_failed = 0;
int g_checks = 0;

void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("FAIL: %s\n", what);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    ++g_failed;
    std::printf("FAIL CUDA (%s): %s\n", what, cudaGetErrorString(e));
}

void test_host_policy() {
    // 1. Typical 4090 D PCIe 4.0 x8 (12.9 GB/s) + IQ2_XS (0.96 MiB) + CPU micro-probe
    const HybridColdCostModel m =
        build_hybrid_cold_cost_model(12.9, 983040u, 260.0, 380.0, 920.0);
    expect(m.gpu_pcie_us >= 75u && m.gpu_pcie_us <= 95u, "cost model 4090D IQ2_XS gpu_pcie_us");
    expect(m.cpu_exp_us >= 200u && m.cpu_exp_us <= 240u, "cost model cpu_exp_us");
    expect(m.cpu_fixed_us >= 35u && m.cpu_fixed_us <= 85u, "cost model cpu_fixed_us");
    expect(m.cpu_tok_us >= 30u && m.cpu_tok_us <= 50u, "cost model cpu_tok_us");

    // 1b. OS scheduling spike on 1x1 must NEVER collapse cpu_exp_us below 0.75 * (4x1 / 4)
    {
        const HybridColdCostModel spiked =
            build_hybrid_cold_cost_model(25.0, 2097152u, 450.0, 500.0, 600.0, 90.0);
        expect(spiked.gpu_pcie_us == 90u, "direct measured_gpu_pcie_us takes precedence");
        expect(spiked.cpu_exp_us >= 112u, "spiked 1x1 cannot collapse cpu_exp_us below 0.75 * avg4");
        expect(spiked.cpu_fixed_us >= 35u, "cpu_fixed_us includes doorbell floor");
        expect(spiked.cpu_tok_us >= 13u, "cpu_tok_us protected against subtraction collapse");
    }

    // 1c. Balanced 50/50 split when Q4_K_XL PCIe (~90 us) and fast CPU (~90 us) have equal speed
    {
        const HybridColdCostModel eq =
            build_hybrid_cold_cost_model(25.0, 2097152u, 110.0, 170.0, 380.0, 90.0);
        const int32_t ue[4] = {1, 2, 3, 4};
        const uint8_t uc[4] = {1, 1, 1, 1};
        const uint8_t el[4] = {1, 1, 1, 1};
        uint8_t tg[4] = {};
        const int ng = hybrid_cold_assign(ue, uc, el, 4, 1, 16, eq, tg);
        expect(ng == 2, "equal-speed 4 misses splits 2 GPU / 2 CPU for parallel speedup");
    }

    // 2. 4 distinct misses at n=1: optimal split puts 3 on GPU and 1 on CPU
    {
        const int32_t ue[4] = {10, 20, 30, 40};
        const uint8_t uc[4] = {1, 1, 1, 1};
        const uint8_t el[4] = {1, 1, 1, 1};
        uint8_t tg[4] = {};
        const int ng = hybrid_cold_assign(ue, uc, el, 4, 1, 16, m, tg);
        expect(ng == 3, "4 misses n=1 assigns 3 to GPU, 1 to CPU");
        expect(tg[0] == 1 && tg[1] == 1 && tg[2] == 1 && tg[3] == 0, "deterministic lowest-id tie break");
    }

    // 3. 2 distinct misses at n=1: both go to GPU (eliminating CPU wakeup!)
    {
        const int32_t ue[2] = {5, 9};
        const uint8_t uc[2] = {1, 1};
        const uint8_t el[2] = {1, 1};
        uint8_t tg[2] = {};
        const int ng = hybrid_cold_assign(ue, uc, el, 2, 1, 16, m, tg);
        expect(ng == 2, "2 misses n=1 assigns both to GPU");
    }

    // 4. Slow PCIe auto-disables GPU pull (zero regression)
    {
        const HybridColdCostModel slow = build_hybrid_cold_cost_model(0.4, 1048576u, 200.0, 260.0, 700.0);
        const int32_t ue[4] = {1, 2, 3, 4};
        const uint8_t uc[4] = {1, 1, 1, 1};
        const uint8_t el[4] = {1, 1, 1, 1};
        uint8_t tg[4] = {};
        const int ng = hybrid_cold_assign(ue, uc, el, 4, 1, 16, slow, tg);
        expect(ng == 0, "ultra-slow PCIe assigns 0 to GPU");
    }

    // 5. Batch multiplicity priority: high-cnt experts move to GPU first
    {
        const int32_t ue[5] = {50, 40, 30, 20, 10};
        const uint8_t uc[5] = {1, 4, 1, 3, 2};
        const uint8_t el[5] = {1, 1, 1, 1, 1};
        uint8_t tg[5] = {};
        const int ng = hybrid_cold_assign(ue, uc, el, 5, 4, 2, m, tg);
        expect(ng == 2, "stage cap 2 respected");
        expect(tg[1] == 1 && tg[3] == 1 && tg[0] == 0 && tg[2] == 0 && tg[4] == 0,
               "highest multiplicity experts prioritized for GPU");
    }

    // 6. Ineligible experts stay on CPU even when multiplicity is highest
    {
        const int32_t ue[3] = {1, 2, 3};
        const uint8_t uc[3] = {8, 1, 1};
        const uint8_t el[3] = {0, 1, 1};
        uint8_t tg[3] = {};
        const int ng = hybrid_cold_assign(ue, uc, el, 3, 8, 16, m, tg);
        expect(tg[0] == 0, "ineligible expert stays on CPU");
        expect(ng >= 1 && (tg[1] == 1 || tg[2] == 1), "eligible experts still split to GPU");
    }

    // 7. Invalid PCIe disables GPU pull cleanly
    {
        const HybridColdCostModel bad = build_hybrid_cold_cost_model(0.0, 1048576u, 200.0, 260.0, 700.0);
        expect(bad.gpu_pcie_us == 0u, "zero PCIe disables cost model");
    }
}

void test_gpu_kernels() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP GPU tests (no CUDA device)\n");
        std::exit(77);
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");

    constexpr int kExperts = 64;
    constexpr int kUsed = 8;
    constexpr int kRows = 4;
    constexpr int kEmbd = 256;
    constexpr int kRR = kRows * kUsed;
    // Deliberately test unaligned/odd-sized expert layouts (IQ2_XS 74B, Q6_K 210B, and non-16B tail!)
    const size_t kGu2Sizes[3] = {74u * 16u, 210u * 16u, 1031u};
    const size_t kDownSizes[3] = {74u * 8u, 210u * 8u, 519u};

    for (int sz_case = 0; sz_case < 3; ++sz_case) {
        const size_t gu2_b = kGu2Sizes[sz_case];
        const size_t d_b = kDownSizes[sz_case];
        const size_t stride = ((gu2_b + d_b + 4095u) / 4096u) * 4096u;
        const size_t stage_bytes = static_cast<size_t>(kHybridColdMaxStage) * stride;

        // Allocate pinned mapped host slabs for separate gu and d planes (matching bulk_pin_mirror!)
        uint8_t* h_gu_slab = nullptr;
        uint8_t* h_d_slab = nullptr;
        void* d_gu_slab_ptr = nullptr;
        void* d_d_slab_ptr = nullptr;
        const size_t gu_slab_bytes = static_cast<size_t>(kExperts) * gu2_b;
        const size_t d_slab_bytes = static_cast<size_t>(kExperts) * d_b;
        ck(cudaHostAlloc(&h_gu_slab, gu_slab_bytes, cudaHostAllocPortable | cudaHostAllocMapped), "alloc gu slab");
        ck(cudaHostAlloc(&h_d_slab, d_slab_bytes, cudaHostAllocPortable | cudaHostAllocMapped), "alloc d slab");
        ck(cudaHostGetDevicePointer(&d_gu_slab_ptr, h_gu_slab, 0), "devptr gu");
        ck(cudaHostGetDevicePointer(&d_d_slab_ptr, h_d_slab, 0), "devptr d");

        for (size_t i = 0; i < gu_slab_bytes; ++i) h_gu_slab[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        for (size_t i = 0; i < d_slab_bytes; ++i) h_d_slab[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);

        // Device buffers
        uint8_t* d_stage = nullptr;
        uint8_t* d_zero = nullptr;
        void** d_slots = nullptr;
        void** d_far_gu = nullptr;
        void** d_far_d = nullptr;
        void** d_tab = nullptr;
        HybridColdFetch* d_fetch = nullptr;
        int* d_nfetch = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        float* d_x = nullptr;
        uint32_t* d_seq = nullptr;
        ExpertBell* h_bell = nullptr;
        float* h_x = nullptr;

        ck(cudaMalloc(&d_stage, stage_bytes), "d_stage");
        ck(cudaMalloc(&d_zero, stride), "d_zero");
        ck(cudaMemset(d_zero, 0, stride), "zero_slot");
        ck(cudaMalloc(&d_slots, kExperts * sizeof(void*)), "d_slots");
        ck(cudaMalloc(&d_far_gu, kExperts * sizeof(void*)), "d_far_gu");
        ck(cudaMalloc(&d_far_d, kExperts * sizeof(void*)), "d_far_d");
        ck(cudaMalloc(&d_tab, kExperts * sizeof(void*)), "d_tab");
        ck(cudaMalloc(&d_fetch, kHybridColdMaxStage * sizeof(HybridColdFetch)), "d_fetch");
        ck(cudaMalloc(&d_nfetch, sizeof(int)), "d_nfetch");
        ck(cudaMalloc(&d_ids, kRR * sizeof(int32_t)), "d_ids");
        ck(cudaMalloc(&d_wts, kRR * sizeof(float)), "d_wts");
        ck(cudaMalloc(&d_x, kRows * kEmbd * sizeof(float)), "d_x");
        ck(cudaMalloc(&d_seq, 4 * sizeof(uint32_t)), "d_seq");
        ck(cudaMemset(d_seq, 0, 4 * sizeof(uint32_t)), "zero seq");
        ck(cudaMallocHost(&h_bell, sizeof(ExpertBell)), "h_bell");
        ck(cudaMallocHost(&h_x, kRows * kEmbd * sizeof(float)), "h_x");
        std::memset(h_bell, 0, sizeof(ExpertBell));

        std::vector<void*> h_slots(kExperts, nullptr);
        std::vector<void*> h_far_gu(kExperts, nullptr);
        std::vector<void*> h_far_d(kExperts, nullptr);
        for (int e = 0; e < kExperts; ++e) {
            if (e % 3 == 0) {
                h_slots[e] = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000u + e * 64u));
            } else if (e % 11 != 0) {  // leave some cold experts unmapped to test mixed mapped/unmapped!
                h_far_gu[e] = static_cast<uint8_t*>(d_gu_slab_ptr) + static_cast<size_t>(e) * gu2_b;
                h_far_d[e] = static_cast<uint8_t*>(d_d_slab_ptr) + static_cast<size_t>(e) * d_b;
            }
        }
        ck(cudaMemcpy(d_slots, h_slots.data(), kExperts * sizeof(void*), cudaMemcpyHostToDevice), "cpy slots");
        ck(cudaMemcpy(d_far_gu, h_far_gu.data(), kExperts * sizeof(void*), cudaMemcpyHostToDevice), "cpy far_gu");
        ck(cudaMemcpy(d_far_d, h_far_d.data(), kExperts * sizeof(void*), cudaMemcpyHostToDevice), "cpy far_d");

        std::vector<int32_t> h_ids(kRR);
        std::vector<float> h_wts(kRR);
        std::vector<float> h_xin(kRows * kEmbd);
        std::mt19937 rng(1234u + static_cast<unsigned>(sz_case));
        for (int t = 0; t < kRows; ++t) {
            std::vector<int> perm(kExperts);
            for (int e = 0; e < kExperts; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int u = 0; u < kUsed; ++u) {
                h_ids[t * kUsed + u] = perm[u];
                h_wts[t * kUsed + u] = 0.05f + 0.1f * static_cast<float>(u);
            }
        }
        for (int i = 0; i < kRows * kEmbd; ++i) h_xin[i] = static_cast<float>((i % 37) - 18) * 0.125f;

        ck(cudaMemcpy(d_ids, h_ids.data(), kRR * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ids");
        ck(cudaMemcpy(d_wts, h_wts.data(), kRR * sizeof(float), cudaMemcpyHostToDevice), "cpy wts");
        ck(cudaMemcpy(d_x, h_xin.data(), kRows * kEmbd * sizeof(float), cudaMemcpyHostToDevice), "cpy x");

        // Test 3 modes: k_gpu=0 (force all CPU), hybrid split, and all-mapped-to-GPU + CUDA Graph replay!
        const HybridColdCostModel modes[3] = {
            HybridColdCostModel{0u, 2u, 45u, 6u, 60u, 8u, 40u, 220u, 40u},     // mode 0: 100% CPU
            HybridColdCostModel{85u, 2u, 45u, 6u, 60u, 8u, 40u, 220u, 40u},    // mode 1: hybrid split
            HybridColdCostModel{1u, 0u, 0u, 0u, 0u, 0u, 500u, 5000u, 500u},    // mode 2: all eligible to GPU
        };

        for (int m_idx = 0; m_idx < 3; ++m_idx) {
            ck(cudaMemsetAsync(d_stage, 0xA5, stage_bytes, st), "poison stage");
            ck(cudaMemcpyAsync(d_wts, h_wts.data(), kRR * sizeof(float), cudaMemcpyHostToDevice, st), "reset wts");
            const uint32_t prev_ring = h_bell->ring;

            // On sz_case == 1 && m_idx == 1, also test fork-join side-stream CUDA Graph capture + replay!
            if (sz_case == 1 && m_idx == 1) {
                cudaStream_t hc_st = nullptr;
                cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
                ck(cudaStreamCreateWithFlags(&hc_st, cudaStreamNonBlocking), "hc_st create");
                ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev_fork create");
                ck(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "ev_join create");
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture");
                hybrid_bell_plan_and_ring(d_slots, d_far_gu, d_far_d, d_zero, d_ids, d_wts, kExperts, kUsed,
                                          kUsed, 7, d_x, h_x, kEmbd, kRows, d_stage, stride, kHybridColdMaxStage,
                                          d_tab, d_fetch, d_nfetch, h_bell, d_seq, modes[m_idx], st, false, nullptr);
                ck(cudaEventRecord(ev_fork, st), "rec fork");
                ck(cudaStreamWaitEvent(hc_st, ev_fork, 0), "wait fork");
                hybrid_far_pull(d_fetch, d_nfetch, kHybridColdMaxStage, gu2_b, d_b, hc_st);
                ck(cudaEventRecord(ev_join, hc_st), "rec join");
                ck(cudaStreamWaitEvent(st, ev_join, 0), "wait join");
                ck(cudaStreamEndCapture(st, &graph), "end capture");
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                ck(cudaGraphLaunch(exec, st), "graph launch 1");
                ck(cudaStreamSynchronize(st), "sync graph 1");
                // Replay a second time to verify fork-join graph stability!
                ck(cudaMemsetAsync(d_stage, 0x5A, stage_bytes, st), "poison stage replay");
                ck(cudaGraphLaunch(exec, st), "graph launch 2");
                ck(cudaStreamSynchronize(st), "sync graph 2");
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
                cudaEventDestroy(ev_fork);
                cudaEventDestroy(ev_join);
                cudaStreamDestroy(hc_st);
            } else {
                hybrid_bell_plan_and_ring(d_slots, d_far_gu, d_far_d, d_zero, d_ids, d_wts, kExperts, kUsed,
                                          kUsed, 7, d_x, h_x, kEmbd, kRows, d_stage, stride, kHybridColdMaxStage,
                                          d_tab, d_fetch, d_nfetch, h_bell, d_seq, modes[m_idx], st, false, nullptr);
                hybrid_far_pull(d_fetch, d_nfetch, kHybridColdMaxStage, gu2_b, d_b, st);
                ck(cudaStreamSynchronize(st), "sync direct");
            }

            // Read back d_tab, d_nfetch, d_fetch, d_seq, d_stage and verify EXACT partition & byte-exact copies!
            std::vector<void*> got_tab(kExperts, nullptr);
            int got_nfetch = -1;
            uint32_t got_seq[4] = {};
            ck(cudaMemcpy(got_tab.data(), d_tab, kExperts * sizeof(void*), cudaMemcpyDeviceToHost), "rd tab");
            ck(cudaMemcpy(&got_nfetch, d_nfetch, sizeof(int), cudaMemcpyDeviceToHost), "rd nfetch");
            ck(cudaMemcpy(got_seq, d_seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "rd seq");

            expect(got_nfetch >= 0 && got_nfetch <= kHybridColdMaxStage, "nfetch in bounds");
            if (m_idx == 0) expect(got_nfetch == 0, "mode 0 pulls 0 experts to GPU");
            if (m_idx == 1) expect(got_nfetch > 0, "mode 1 pulls >= 1 experts to GPU");

            // Check every routed pick (t, u) is computed EXACTLY ONCE (VRAM OR GPU-stage OR CPU bell)
            int total_gpu_staged_picks = 0;
            int total_cpu_picks = 0;
            std::vector<int> cpu_pick_seen(kRR, 0);
            if (got_seq[1] != 0u) {
                expect(h_bell->ring != prev_ring, "bell ring advanced when seq[1] != 0");
                expect(h_bell->layer == 7 && h_bell->rows == kRows, "bell header matches");
                for (int j = 0; j < h_bell->n; ++j) {
                    const int e = h_bell->e[j];
                    const int t = h_bell->row[j];
                    const float w = h_bell->w[j];
                    bool matched = false;
                    for (int u = 0; u < kUsed; ++u) {
                        const int k = t * kUsed + u;
                        if (h_ids[k] == e && cpu_pick_seen[k] == 0) {
                            expect(std::fabs(w - h_wts[k]) == 0.0f, "cpu bell weight bit-exact");
                            cpu_pick_seen[k] = 1;
                            matched = true;
                            break;
                        }
                    }
                    expect(matched, "every cpu bell job corresponds to a real routed pick");
                    expect(got_tab[e] == d_zero, "cpu-assigned expert has zero_slot in d_tab (no double count)");
                    ++total_cpu_picks;
                }
                // Verify h_x matches h_xin bit-for-bit
                bool x_ok = (std::memcmp(h_x, h_xin.data(), kRows * kEmbd * sizeof(float)) == 0);
                expect(x_ok, "h_x copied bit-exact");
            } else {
                expect(h_bell->ring == prev_ring, "bell ring untouched when seq[1] == 0");
            }

            for (int k = 0; k < kRR; ++k) {
                const int e = h_ids[k];
                const bool is_cached = (h_slots[e] != nullptr);
                const bool is_staged = (!is_cached && got_tab[e] != d_zero);
                const bool is_cpu = (cpu_pick_seen[k] != 0);
                if (is_cached) {
                    expect(got_tab[e] == h_slots[e], "cached expert keeps VRAM slot");
                    expect(!is_cpu, "cached expert never sent to CPU");
                } else {
                    expect(is_staged != is_cpu, "cold pick assigned to EITHER GPU-stage OR CPU (XOR)");
                    if (is_staged) ++total_gpu_staged_picks;
                }
            }
            if (m_idx == 1) {
                expect(total_gpu_staged_picks > 0, "hybrid split actually moved picks to GPU");
            }

            // Verify every staged byte in d_stage matches host [gu | d] bit-for-bit!
            if (got_nfetch > 0) {
                std::vector<HybridColdFetch> got_fetch(static_cast<size_t>(got_nfetch));
                ck(cudaMemcpy(got_fetch.data(), d_fetch, static_cast<size_t>(got_nfetch) * sizeof(HybridColdFetch),
                              cudaMemcpyDeviceToHost),
                   "rd fetch");
                std::vector<uint8_t> buf(gu2_b + d_b);
                for (int g = 0; g < got_nfetch; ++g) {
                    // Find which expert e maps to got_fetch[g].dst
                    int found_e = -1;
                    for (int e = 0; e < kExperts; ++e) {
                        if (got_tab[e] == got_fetch[g].dst) {
                            found_e = e;
                            break;
                        }
                    }
                    expect(found_e >= 0, "fetch dst matches d_tab[e]");
                    if (found_e >= 0) {
                        ck(cudaMemcpy(buf.data(), got_fetch[g].dst, gu2_b + d_b, cudaMemcpyDeviceToHost), "rd stage");
                        const bool gu_ok =
                            (std::memcmp(buf.data(), h_gu_slab + static_cast<size_t>(found_e) * gu2_b, gu2_b) == 0);
                        const bool d_ok =
                            (std::memcmp(buf.data() + gu2_b, h_d_slab + static_cast<size_t>(found_e) * d_b, d_b) == 0);
                        expect(gu_ok, "staged gate+up bytes bit-exact");
                        expect(d_ok, "staged down bytes bit-exact");
                    }
                }
            }
        }

        // Also test tail_skip + tail_renorm parity when an expert is pruned on row 1 and kept on row 0!
        {
            std::vector<int32_t> pr_ids = h_ids;
            std::vector<float> pr_wts = h_wts;
            // Force cold mapped expert e=1 to appear at rank 0 (kept) on row 0 AND rank 7 (pruned when skip_from=6) on row 1
            pr_ids[0 * kUsed + 0] = 1;
            pr_ids[1 * kUsed + 7] = 1;
            // Ensure e=1 does not appear earlier on row 1
            for (int u = 0; u < 7; ++u) {
                if (pr_ids[1 * kUsed + u] == 1) pr_ids[1 * kUsed + u] = 0;
            }
            ck(cudaMemcpy(d_ids, pr_ids.data(), kRR * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy pr_ids");
            ck(cudaMemcpy(d_wts, pr_wts.data(), kRR * sizeof(float), cudaMemcpyHostToDevice), "cpy pr_wts");
            hybrid_bell_plan_and_ring(d_slots, d_far_gu, d_far_d, d_zero, d_ids, d_wts, kExperts, kUsed,
                                      6, 9, d_x, h_x, kEmbd, kRows, d_stage, stride, kHybridColdMaxStage,
                                      d_tab, d_fetch, d_nfetch, h_bell, d_seq, modes[2], st, true, nullptr);
            ck(cudaStreamSynchronize(st), "sync tail_skip");
            std::vector<void*> got_tab(kExperts, nullptr);
            ck(cudaMemcpy(got_tab.data(), d_tab, kExperts * sizeof(void*), cudaMemcpyDeviceToHost), "rd pr tab");
            expect(got_tab[1] == d_zero, "expert pruned on another row stays on CPU (zero_slot in d_tab)");
        }

        // Boundary 1: bell->abort == 1 must suppress GPU pulls and CPU bell rings cleanly.
        if (sz_case == 0) {
            const uint32_t prev_ring = h_bell->ring;
            h_bell->abort = 1u;
            hybrid_bell_plan_and_ring(d_slots, d_far_gu, d_far_d, d_zero, d_ids, d_wts, kExperts, kUsed,
                                      kUsed, 10, d_x, h_x, kEmbd, kRows, d_stage, stride, kHybridColdMaxStage,
                                      d_tab, d_fetch, d_nfetch, h_bell, d_seq, modes[1], st, false, nullptr);
            ck(cudaStreamSynchronize(st), "sync abort");
            int nf = -1;
            uint32_t sq[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0, 0};
            ck(cudaMemcpy(&nf, d_nfetch, sizeof(int), cudaMemcpyDeviceToHost), "rd abort nf");
            ck(cudaMemcpy(sq, d_seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "rd abort seq");
            expect(nf == 0, "abort=1 emits d_nfetch == 0");
            expect(sq[1] == 0u, "abort=1 emits seq[1] == 0");
            expect(h_bell->ring == prev_ring, "abort=1 leaves bell->ring unchanged");
            h_bell->abort = 0u;
        }

        // Boundary 2: 0 cold misses (all routed experts cached in VRAM) -> seq[1] == 0 && d_nfetch == 0.
        if (sz_case == 0) {
            std::vector<int32_t> hit_ids(kRR);
            for (int t = 0; t < kRows; ++t) {
                for (int u = 0; u < kUsed; ++u) hit_ids[t * kUsed + u] = (u * 3) % kExperts;  // e % 3 == 0 are cached
            }
            ck(cudaMemcpy(d_ids, hit_ids.data(), kRR * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy hit_ids");
            const uint32_t prev_ring = h_bell->ring;
            hybrid_bell_plan_and_ring(d_slots, d_far_gu, d_far_d, d_zero, d_ids, d_wts, kExperts, kUsed,
                                      kUsed, 11, d_x, h_x, kEmbd, kRows, d_stage, stride, kHybridColdMaxStage,
                                      d_tab, d_fetch, d_nfetch, h_bell, d_seq, modes[1], st, false, nullptr);
            ck(cudaStreamSynchronize(st), "sync zero miss");
            int nf = -1;
            uint32_t sq[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0, 0};
            ck(cudaMemcpy(&nf, d_nfetch, sizeof(int), cudaMemcpyDeviceToHost), "rd zero miss nf");
            ck(cudaMemcpy(sq, d_seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "rd zero miss seq");
            expect(nf == 0, "0 cold misses emits d_nfetch == 0");
            expect(sq[1] == 0u, "0 cold misses emits seq[1] == 0");
            expect(h_bell->ring == prev_ring, "0 cold misses leaves bell->ring unchanged");
        }

        // Boundary 3: full kBellJobs saturation (rows * n_used == kBellJobs, all cold misses).
        if (sz_case == 0) {
            const int sat_rows = kBellJobs / kUsed;
            const int sat_rr = sat_rows * kUsed;
            int32_t* d_sat_ids = nullptr;
            float* d_sat_wts = nullptr;
            float* d_sat_x = nullptr;
            float* h_sat_x = nullptr;
            ck(cudaMalloc(&d_sat_ids, static_cast<size_t>(sat_rr) * sizeof(int32_t)), "d_sat_ids");
            ck(cudaMalloc(&d_sat_wts, static_cast<size_t>(sat_rr) * sizeof(float)), "d_sat_wts");
            ck(cudaMalloc(&d_sat_x, static_cast<size_t>(sat_rows * kEmbd) * sizeof(float)), "d_sat_x");
            ck(cudaMallocHost(&h_sat_x, static_cast<size_t>(sat_rows * kEmbd) * sizeof(float)), "h_sat_x");
            std::vector<int32_t> sat_ids(static_cast<size_t>(sat_rr));
            std::vector<float> sat_wts(static_cast<size_t>(sat_rr), 0.125f);
            for (int t = 0; t < sat_rows; ++t) {
                for (int u = 0; u < kUsed; ++u) {
                    // Pick strictly cold experts (e % 3 != 0)
                    int e = ((t * 5 + u * 2) % 40);
                    if (e % 3 == 0) ++e;
                    sat_ids[static_cast<size_t>(t * kUsed + u)] = e;
                }
            }
            ck(cudaMemcpy(d_sat_ids, sat_ids.data(), static_cast<size_t>(sat_rr) * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy sat_ids");
            ck(cudaMemcpy(d_sat_wts, sat_wts.data(), static_cast<size_t>(sat_rr) * sizeof(float), cudaMemcpyHostToDevice), "cpy sat_wts");
            ck(cudaMemset(d_sat_x, 0, static_cast<size_t>(sat_rows * kEmbd) * sizeof(float)), "zero sat_x");
            hybrid_bell_plan_and_ring(d_slots, d_far_gu, d_far_d, d_zero, d_sat_ids, d_sat_wts, kExperts, kUsed,
                                      kUsed, 12, d_sat_x, h_sat_x, kEmbd, sat_rows, d_stage, stride, kHybridColdMaxStage,
                                      d_tab, d_fetch, d_nfetch, h_bell, d_seq, modes[1], st, false, nullptr);
            hybrid_far_pull(d_fetch, d_nfetch, kHybridColdMaxStage, gu2_b, d_b, st);
            ck(cudaStreamSynchronize(st), "sync sat");
            int nf = -1;
            uint32_t sq[4] = {};
            std::vector<void*> sat_tab(kExperts, nullptr);
            ck(cudaMemcpy(&nf, d_nfetch, sizeof(int), cudaMemcpyDeviceToHost), "rd sat nf");
            ck(cudaMemcpy(sq, d_seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "rd sat seq");
            ck(cudaMemcpy(sat_tab.data(), d_tab, kExperts * sizeof(void*), cudaMemcpyDeviceToHost), "rd sat tab");
            expect(nf >= 1 && nf <= kHybridColdMaxStage, "kBellJobs saturation respects kHybridColdMaxStage");
            int gpu_picks = 0;
            for (int k = 0; k < sat_rr; ++k) {
                if (sat_tab[sat_ids[static_cast<size_t>(k)]] != d_zero) ++gpu_picks;
            }
            const int cpu_picks = (sq[1] != 0u) ? h_bell->n : 0;
            expect(gpu_picks + cpu_picks == sat_rr, "kBellJobs saturation accounts every pick exactly once");
            cudaFree(d_sat_ids);
            cudaFree(d_sat_wts);
            cudaFree(d_sat_x);
            cudaFreeHost(h_sat_x);
        }

        // Boundary 4: Dual-bell wide decode (rows > kBellJobs / n_used, up to 2 * kBellJobs = 256)
        // Tests: (a) unified single-bell fast path when remaining CPU picks <= kBellJobs + >16 PCIe staged experts
        //        (b) row-split dual-bell fallback when remaining CPU picks > kBellJobs (all 248 cold picks on CPU)
        //        (c) live host bell responder + fork-join side-stream CUDA Graph capture & 2x replay + hybrid_bell_add_dual
        //        (d) bell2->abort == 1 cleanly suppresses fetches and both bell rings.
        if (sz_case == 0) {
            constexpr int kDualRows = 31;
            constexpr int kSplitRow = kBellJobs / kUsed;  // 16
            constexpr int kDualRR = kDualRows * kUsed;    // 248 <= 256
            constexpr int kDualExperts = 128;
            const size_t dual_gu_bytes = static_cast<size_t>(kDualExperts) * gu2_b;
            const size_t dual_d_bytes = static_cast<size_t>(kDualExperts) * d_b;

            uint8_t* h_dgu = nullptr;
            uint8_t* h_dd = nullptr;
            void* d_dgu_ptr = nullptr;
            void* d_dd_ptr = nullptr;
            ck(cudaHostAlloc(&h_dgu, dual_gu_bytes, cudaHostAllocPortable | cudaHostAllocMapped), "dual gu slab");
            ck(cudaHostAlloc(&h_dd, dual_d_bytes, cudaHostAllocPortable | cudaHostAllocMapped), "dual d slab");
            ck(cudaHostGetDevicePointer(&d_dgu_ptr, h_dgu, 0), "dual devptr gu");
            ck(cudaHostGetDevicePointer(&d_dd_ptr, h_dd, 0), "dual devptr d");
            for (size_t i = 0; i < dual_gu_bytes; ++i) h_dgu[i] = static_cast<uint8_t>((i * 59u + 3u) & 0xFFu);
            for (size_t i = 0; i < dual_d_bytes; ++i) h_dd[i] = static_cast<uint8_t>((i * 97u + 11u) & 0xFFu);

            void** d_dslots = nullptr;
            void** d_dfgu = nullptr;
            void** d_dfd = nullptr;
            void** d_dtab = nullptr;
            int32_t* d_dids = nullptr;
            float* d_dwts = nullptr;
            float* d_dx = nullptr;
            float* d_fo = nullptr;
            float* h_dx = nullptr;
            float* h_dcpu = nullptr;
            ExpertBell* h_bell2 = nullptr;
            uint32_t* d_seq2 = nullptr;
            ck(cudaMalloc(&d_dslots, kDualExperts * sizeof(void*)), "d_dslots");
            ck(cudaMalloc(&d_dfgu, kDualExperts * sizeof(void*)), "d_dfgu");
            ck(cudaMalloc(&d_dfd, kDualExperts * sizeof(void*)), "d_dfd");
            ck(cudaMalloc(&d_dtab, kDualExperts * sizeof(void*)), "d_dtab");
            ck(cudaMalloc(&d_dids, kDualRR * sizeof(int32_t)), "d_dids");
            ck(cudaMalloc(&d_dwts, kDualRR * sizeof(float)), "d_dwts");
            ck(cudaMalloc(&d_dx, kDualRows * kEmbd * sizeof(float)), "d_dx");
            ck(cudaMalloc(&d_fo, kDualRows * kEmbd * sizeof(float)), "d_fo");
            ck(cudaMallocHost(&h_dx, kDualRows * kEmbd * sizeof(float)), "h_dx");
            ck(cudaMallocHost(&h_dcpu, kDualRows * kEmbd * sizeof(float)), "h_dcpu");
            ck(cudaMallocHost(&h_bell2, sizeof(ExpertBell)), "h_bell2");
            ck(cudaMalloc(&d_seq2, 4 * sizeof(uint32_t)), "d_seq2");
            std::memset(h_bell2, 0, sizeof(ExpertBell));
            ck(cudaMemset(d_seq2, 0, 4 * sizeof(uint32_t)), "zero seq2");

            std::vector<void*> v_slots(kDualExperts, nullptr);
            std::vector<void*> v_fgu(kDualExperts, nullptr);
            std::vector<void*> v_fd(kDualExperts, nullptr);
            for (int e = 0; e < kDualExperts; ++e) {
                if (e % 4 == 0) {
                    v_slots[e] = reinterpret_cast<void*>(static_cast<uintptr_t>(0x200000u + e * 64u));
                } else {
                    v_fgu[e] = static_cast<uint8_t*>(d_dgu_ptr) + static_cast<size_t>(e) * gu2_b;
                    v_fd[e] = static_cast<uint8_t*>(d_dd_ptr) + static_cast<size_t>(e) * d_b;
                }
            }
            ck(cudaMemcpy(d_dslots, v_slots.data(), kDualExperts * sizeof(void*), cudaMemcpyHostToDevice), "dslots");
            ck(cudaMemcpy(d_dfgu, v_fgu.data(), kDualExperts * sizeof(void*), cudaMemcpyHostToDevice), "dfgu");
            ck(cudaMemcpy(d_dfd, v_fd.data(), kDualExperts * sizeof(void*), cudaMemcpyHostToDevice), "dfd");

            // Build 31 rows x 8 experts spanning 40 distinct cold experts (forces >16 PCIe staged experts in hybrid mode).
            std::vector<int32_t> dual_ids(kDualRR);
            std::vector<float> dual_wts(kDualRR, 0.125f);
            std::vector<float> dual_x(kDualRows * kEmbd);
            for (int t = 0; t < kDualRows; ++t) {
                for (int u = 0; u < kUsed; ++u) {
                    int e = ((t * 3 + u * 7) % 52) + 1;
                    if (e % 4 == 0) ++e;
                    dual_ids[t * kUsed + u] = e;
                }
                for (int c = 0; c < kEmbd; ++c) dual_x[t * kEmbd + c] = static_cast<float>(t + 1) * 0.25f + c * 1e-3f;
            }
            ck(cudaMemcpy(d_dids, dual_ids.data(), kDualRR * sizeof(int32_t), cudaMemcpyHostToDevice), "dids");
            ck(cudaMemcpy(d_dwts, dual_wts.data(), kDualRR * sizeof(float), cudaMemcpyHostToDevice), "dwts");
            ck(cudaMemcpy(d_dx, dual_x.data(), kDualRows * kEmbd * sizeof(float), cudaMemcpyHostToDevice), "dx");

            // (a) Hybrid dual-bell with aggressive GPU budget: pulls >16 experts via grid-stride hybrid_far_pull,
            // remaining CPU picks <= kBellJobs -> unified single-bell (seq1[2]==1, seq2[1]==0), live CUDA Graph replay!
            {
                const HybridColdCostModel dual_hyb{40u, 2u, 35u, 6u, 50u, 8u, 45u, 220u, 35u};
                ck(cudaMemsetAsync(d_stage, 0xCC, stage_bytes, st), "poison dual stage");
                cudaStream_t hc_st = nullptr;
                cudaEvent_t ev_f = nullptr, ev_j = nullptr;
                ck(cudaStreamCreateWithFlags(&hc_st, cudaStreamNonBlocking), "dual hc_st");
                ck(cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming), "dual ev_f");
                ck(cudaEventCreateWithFlags(&ev_j, cudaEventDisableTiming), "dual ev_j");

                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "dual cap begin");
                hybrid_bell_plan_and_ring_dual(d_dslots, d_dfgu, d_dfd, d_zero, d_dids, d_dwts, kDualExperts, kUsed,
                                               kUsed, 13, d_dx, h_dx, kEmbd, kDualRows, kSplitRow, d_stage, stride,
                                               kHybridColdMaxStage, d_dtab, d_fetch, d_nfetch, h_bell, d_seq, h_bell2,
                                               d_seq2, dual_hyb, st, false, nullptr);
                ck(cudaEventRecord(ev_f, st), "dual rec f");
                ck(cudaStreamWaitEvent(hc_st, ev_f, 0), "dual wait f");
                hybrid_far_pull(d_fetch, d_nfetch, kHybridColdMaxStage, gu2_b, d_b, hc_st);
                ck(cudaEventRecord(ev_j, hc_st), "dual rec j");
                ck(cudaStreamWaitEvent(st, ev_j, 0), "dual wait j");
                hybrid_bell_add_dual(h_bell, d_seq, h_bell2, d_seq2, h_dcpu, d_fo,
                                     kSplitRow * kEmbd, kDualRows * kEmbd, st);
                ck(cudaStreamEndCapture(st, &gr), "dual cap end");
                ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "dual inst");

                std::atomic<bool> stop{false};
                std::atomic<int> rings1{0}, rings2{0};
                std::atomic<int> last_b1_n{0}, last_b1_rows{0};
                uint32_t seen1 = h_bell->ring, seen2 = h_bell2->ring;
                std::thread host_thr([&] {
                    while (!stop.load(std::memory_order_acquire)) {
                        const uint32_t r1 = h_bell->ring;
                        if (r1 != seen1) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            seen1 = r1;
                            const int nr = h_bell->rows;
                            last_b1_n.store(h_bell->n, std::memory_order_relaxed);
                            last_b1_rows.store(nr, std::memory_order_relaxed);
                            for (int r = 0; r < nr; ++r) {
                                for (int c = 0; c < kEmbd; ++c) h_dcpu[r * kEmbd + c] = static_cast<float>(r + 1);
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            h_bell->ack = r1;
                            rings1.fetch_add(1, std::memory_order_relaxed);
                        }
                        const uint32_t r2 = h_bell2->ring;
                        if (r2 != seen2) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            seen2 = r2;
                            const int nr = h_bell2->rows;
                            for (int r = 0; r < nr; ++r) {
                                for (int c = 0; c < kEmbd; ++c) {
                                    h_dcpu[(kSplitRow + r) * kEmbd + c] = static_cast<float>(kSplitRow + r + 1);
                                }
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            h_bell2->ack = r2;
                            rings2.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                });

                for (int rep = 0; rep < 2; ++rep) {
                    ck(cudaMemsetAsync(d_fo, 0, kDualRows * kEmbd * sizeof(float), st), "zero fo");
                    ck(cudaGraphLaunch(ex, st), "dual graph launch");
                    ck(cudaStreamSynchronize(st), "dual graph sync");
                }
                stop.store(true, std::memory_order_release);
                host_thr.join();

                int nf = -1;
                std::vector<void*> got_tab(kDualExperts, nullptr);
                std::vector<float> got_fo(kDualRows * kEmbd, 0.0f);
                ck(cudaMemcpy(&nf, d_nfetch, sizeof(int), cudaMemcpyDeviceToHost), "dual nf");
                ck(cudaMemcpy(got_tab.data(), d_dtab, kDualExperts * sizeof(void*), cudaMemcpyDeviceToHost), "dual tab");
                ck(cudaMemcpy(got_fo.data(), d_fo, kDualRows * kEmbd * sizeof(float), cudaMemcpyDeviceToHost), "dual fo");

                expect(nf > 16 && nf <= kHybridColdMaxStage, "dual hybrid pulls >16 experts via grid-stride");
                expect(rings1.load() == 2 && rings2.load() == 0, "dual hybrid uses unified single-bell path");
                expect(last_b1_rows.load() == kDualRows, "unified bell1 covers all 31 rows");
                int gpu_picks = 0;
                for (int k = 0; k < kDualRR; ++k) {
                    if (got_tab[dual_ids[k]] != d_zero) ++gpu_picks;
                }
                expect(gpu_picks + last_b1_n.load() == kDualRR, "dual unified accounts every pick exactly once");
                bool fo_ok = true;
                for (int r = 0; r < kDualRows && fo_ok; ++r) {
                    for (int c = 0; c < kEmbd; ++c) {
                        if (got_fo[r * kEmbd + c] != static_cast<float>(r + 1)) { fo_ok = false; break; }
                    }
                }
                expect(fo_ok, "dual unified hybrid_bell_add_dual adds all 31 rows bit-exact");

                // Verify every >16 staged expert copied bit-exact via grid-stride hybrid_far_pull!
                std::vector<HybridColdFetch> gf(static_cast<size_t>(nf));
                ck(cudaMemcpy(gf.data(), d_fetch, static_cast<size_t>(nf) * sizeof(HybridColdFetch),
                              cudaMemcpyDeviceToHost), "dual gf");
                std::vector<uint8_t> buf(gu2_b + d_b);
                bool all_staged_ok = true;
                for (int g = 0; g < nf && all_staged_ok; ++g) {
                    int found_e = -1;
                    for (int e = 0; e < kDualExperts; ++e) {
                        if (got_tab[e] == gf[g].dst) { found_e = e; break; }
                    }
                    if (found_e < 0) { all_staged_ok = false; break; }
                    ck(cudaMemcpy(buf.data(), gf[g].dst, gu2_b + d_b, cudaMemcpyDeviceToHost), "dual rd stage");
                    if (std::memcmp(buf.data(), h_dgu + static_cast<size_t>(found_e) * gu2_b, gu2_b) != 0 ||
                        std::memcmp(buf.data() + gu2_b, h_dd + static_cast<size_t>(found_e) * d_b, d_b) != 0) {
                        all_staged_ok = false;
                    }
                }
                expect(all_staged_ok, "grid-stride hybrid_far_pull >16 experts bit-exact");

                cudaGraphExecDestroy(ex);
                cudaGraphDestroy(gr);
                cudaEventDestroy(ev_f);
                cudaEventDestroy(ev_j);
                cudaStreamDestroy(hc_st);
            }

            // (b) Forced overflow (> kBellJobs = 128 CPU picks): gpu_pcie_us=0 forces all 248 picks onto CPU,
            // splitting cleanly across bell1 (16*8=128) and bell2 (15*8=120) with exact hybrid_bell_add_dual!
            {
                const HybridColdCostModel all_cpu{0u, 2u, 35u, 6u, 50u, 8u, 45u, 220u, 35u};
                std::atomic<bool> stop{false};
                std::atomic<int> b1_n{0}, b2_n{0}, b1_rows{0}, b2_rows{0};
                uint32_t seen1 = h_bell->ring, seen2 = h_bell2->ring;
                std::thread host_thr([&] {
                    while (!stop.load(std::memory_order_acquire)) {
                        const uint32_t r1 = h_bell->ring;
                        if (r1 != seen1) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            seen1 = r1;
                            b1_n.store(h_bell->n, std::memory_order_relaxed);
                            b1_rows.store(h_bell->rows, std::memory_order_relaxed);
                            for (int r = 0; r < h_bell->rows; ++r) {
                                for (int c = 0; c < kEmbd; ++c) h_dcpu[r * kEmbd + c] = static_cast<float>(100 + r);
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            h_bell->ack = r1;
                        }
                        const uint32_t r2 = h_bell2->ring;
                        if (r2 != seen2) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            seen2 = r2;
                            b2_n.store(h_bell2->n, std::memory_order_relaxed);
                            b2_rows.store(h_bell2->rows, std::memory_order_relaxed);
                            for (int r = 0; r < h_bell2->rows; ++r) {
                                for (int c = 0; c < kEmbd; ++c) {
                                    h_dcpu[(kSplitRow + r) * kEmbd + c] = static_cast<float>(200 + r);
                                }
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            h_bell2->ack = r2;
                        }
                    }
                });
                ck(cudaMemsetAsync(d_fo, 0, kDualRows * kEmbd * sizeof(float), st), "zero fo split");
                hybrid_bell_plan_and_ring_dual(d_dslots, d_dfgu, d_dfd, d_zero, d_dids, d_dwts, kDualExperts, kUsed,
                                               kUsed, 14, d_dx, h_dx, kEmbd, kDualRows, kSplitRow, d_stage, stride,
                                               kHybridColdMaxStage, d_dtab, d_fetch, d_nfetch, h_bell, d_seq, h_bell2,
                                               d_seq2, all_cpu, st, false, nullptr);
                hybrid_bell_add_dual(h_bell, d_seq, h_bell2, d_seq2, h_dcpu, d_fo,
                                     kSplitRow * kEmbd, kDualRows * kEmbd, st);
                ck(cudaStreamSynchronize(st), "sync split");
                stop.store(true, std::memory_order_release);
                host_thr.join();

                expect(b1_n.load() == kSplitRow * kUsed && b1_rows.load() == kSplitRow, "dual split bell1 = 128 jobs, 16 rows");
                expect(b2_n.load() == (kDualRows - kSplitRow) * kUsed && b2_rows.load() == kDualRows - kSplitRow,
                       "dual split bell2 = 120 jobs, 15 rows");
                std::vector<float> got_fo(kDualRows * kEmbd, 0.0f);
                ck(cudaMemcpy(got_fo.data(), d_fo, kDualRows * kEmbd * sizeof(float), cudaMemcpyDeviceToHost), "split fo");
                bool fo_ok = true;
                for (int r = 0; r < kDualRows && fo_ok; ++r) {
                    const float want = (r < kSplitRow) ? static_cast<float>(100 + r)
                                                       : static_cast<float>(200 + (r - kSplitRow));
                    for (int c = 0; c < kEmbd; ++c) {
                        if (got_fo[r * kEmbd + c] != want) { fo_ok = false; break; }
                    }
                }
                expect(fo_ok, "dual split hybrid_bell_add_dual adds both halves accurately");
                uint32_t s1[4] = {1, 1, 1, 1}, s2[4] = {1, 1, 1, 1};
                ck(cudaMemcpy(s1, d_seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "rd s1 after");
                ck(cudaMemcpy(s2, d_seq2, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "rd s2 after");
                expect(s1[1] == 0u && s1[2] == 0u && s2[1] == 0u, "hybrid_bell_add_dual clears seq1[1..2] and seq2[1]");
            }

            // (c) bell2->abort == 1 suppresses fetches and both bell rings.
            {
                const uint32_t prev1 = h_bell->ring, prev2 = h_bell2->ring;
                h_bell2->abort = 1u;
                hybrid_bell_plan_and_ring_dual(d_dslots, d_dfgu, d_dfd, d_zero, d_dids, d_dwts, kDualExperts, kUsed,
                                               kUsed, 15, d_dx, h_dx, kEmbd, kDualRows, kSplitRow, d_stage, stride,
                                               kHybridColdMaxStage, d_dtab, d_fetch, d_nfetch, h_bell, d_seq, h_bell2,
                                               d_seq2, modes[1], st, false, nullptr);
                ck(cudaStreamSynchronize(st), "sync dual abort");
                int nf = -1;
                ck(cudaMemcpy(&nf, d_nfetch, sizeof(int), cudaMemcpyDeviceToHost), "dual abort nf");
                expect(nf == 0 && h_bell->ring == prev1 && h_bell2->ring == prev2,
                       "dual abort=1 suppresses fetches and both bells");
                h_bell2->abort = 0u;
            }

            cudaFree(d_dslots);
            cudaFree(d_dfgu);
            cudaFree(d_dfd);
            cudaFree(d_dtab);
            cudaFree(d_dids);
            cudaFree(d_dwts);
            cudaFree(d_dx);
            cudaFree(d_fo);
            cudaFreeHost(h_dx);
            cudaFreeHost(h_dcpu);
            cudaFreeHost(h_bell2);
            cudaFree(d_seq2);
            cudaFreeHost(h_dgu);
            cudaFreeHost(h_dd);
        }

        cudaFree(d_stage);
        cudaFree(d_zero);
        cudaFree(d_slots);
        cudaFree(d_far_gu);
        cudaFree(d_far_d);
        cudaFree(d_tab);
        cudaFree(d_fetch);
        cudaFree(d_nfetch);
        cudaFree(d_ids);
        cudaFree(d_wts);
        cudaFree(d_x);
        cudaFree(d_seq);
        cudaFreeHost(h_bell);
        cudaFreeHost(h_x);
        cudaFreeHost(h_gu_slab);
        cudaFreeHost(h_d_slab);
    }

    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    test_host_policy();
    test_gpu_kernels();
    if (g_failed == 0) {
        std::printf("PASS poly_hybrid_cold_test (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("FAIL poly_hybrid_cold_test (%d/%d failed)\n", g_failed, g_checks);
    return 1;
}
