// src/poly/cuda_hybrid_cold_policy.hpp - Pure C++17 deterministic load-balancing policy and
// dispatch gate for CUDA hybrid CPU + GPU-PCIe parallel cold-expert split.
//
// Zero CUDA runtime, OS, or heavy STL headers (<chrono>, <regex>, <filesystem>, <iostream>);
// zero getenv() calls. Usable identically from host unit tests and __device__ CUDA kernels.
#pragma once

#include "cuda_tier_query.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define STRATA_HC_HD __host__ __device__
#else
#define STRATA_HC_HD
#endif

namespace strata::poly {

/// Hard upper bound on cold experts pulled over PCIe into `stage_` in one MoE layer.
/// Fits within the 128 MiB partial-VRAM decode stage and is dynamically clamped
/// to `min(kHybridColdMaxStage, stage_bytes / stride)` at every call site.
inline constexpr int kHybridColdMaxStage = 48;

/// Device descriptor for one cold expert staged from pinned/mapped host RAM into VRAM `stage_`.
struct HybridColdFetch {
    const void* gu_src = nullptr;  ///< device-accessible pointer to [gate | up] (L.gu2() bytes)
    const void* d_src = nullptr;   ///< device-accessible pointer to [down] (L.d_bytes bytes)
    void* dst = nullptr;           ///< destination VRAM slot in stage_ (gu2 at +0, down at +gu2)
};

/// Calibrated microsecond cost model for splitting distinct cold misses between GPU-PCIe and CPU.
struct HybridColdCostModel {
    uint32_t gpu_pcie_us = 0;       ///< PCIe pull + L2 staging time per distinct cold expert (us); 0 disables GPU pull
    uint32_t gpu_tok_us = 2;        ///< marginal GPU compute time per token hitting a staged cold expert (us)
    uint32_t gpu_sh_us = 35;        ///< moe_shared GPU time overlapping hybrid_far_pull on side stream (n=1, us)
    uint32_t gpu_sh_row_us = 6;     ///< extra overlapping moe_shared GPU time per additional token row (n > 1, us)
    uint32_t gpu_fixed_us = 50;     ///< post-pull cached routed MoE GPU time overlapping CPU (n=1, us)
    uint32_t gpu_row_fixed_us = 8;  ///< extra post-pull GPU time per additional token row (n > 1, us)
    uint32_t cpu_fixed_us = 45;     ///< fixed CPU doorbell wakeup + worker dispatch overhead when cpu_n > 0 (us)
    uint32_t cpu_exp_us = 200;      ///< CPU time per distinct cold expert at 1 token (us)
    uint32_t cpu_tok_us = 25;       ///< marginal CPU time per additional token sharing the same cold expert (us)
};

/// Build a self-calibrated cost model from load-time measured PCIe H2D bandwidth (and optional
/// direct GPU event timing of `hybrid_far_pull` per expert) plus interleaved cold-DRAM CPU
/// micro-probe timings (`cpu_1x1_us`: 1 expert x 1 tok, `cpu_1x4_us`: 1 expert x 4 tok,
/// `cpu_4x1_us`: 4 experts x 1 tok). Returns `gpu_pcie_us == 0` when PCIe or expert_bytes is invalid.
inline HybridColdCostModel build_hybrid_cold_cost_model(double pcie_gbps, size_t expert_bytes,
                                                        double cpu_1x1_us, double cpu_1x4_us,
                                                        double cpu_4x1_us,
                                                        double measured_gpu_pcie_us = 0.0) noexcept {
    HybridColdCostModel m{};
    if (!(pcie_gbps > 0.1) || !std::isfinite(pcie_gbps) || expert_bytes == 0) {
        m.gpu_pcie_us = 0;
        return m;
    }
    // Conservative 0.90 efficiency factor for streaming kernel pulls relative to bulk DMA probe,
    // superseded by direct GPU event timing of hybrid_far_pull when available and valid.
    double pcie_us = static_cast<double>(expert_bytes) / (pcie_gbps * 0.90 * 1e3);
    if (std::isfinite(measured_gpu_pcie_us) && measured_gpu_pcie_us > 1.0 && measured_gpu_pcie_us < 1.0e6) {
        pcie_us = measured_gpu_pcie_us;
    }
    if (!std::isfinite(pcie_us) || pcie_us <= 0.0 || pcie_us > 1.0e6) {
        m.gpu_pcie_us = 0;
        return m;
    }
    m.gpu_pcie_us = static_cast<uint32_t>(std::max<long>(1L, std::lround(pcie_us)));
    m.gpu_tok_us = 2u;
    m.gpu_sh_us = 35u;
    m.gpu_sh_row_us = 6u;
    m.gpu_fixed_us = 50u;
    m.gpu_row_fixed_us = 8u;

    const bool valid_1x1 = std::isfinite(cpu_1x1_us) && cpu_1x1_us > 1.0 && cpu_1x1_us < 1.0e6;
    const bool valid_4x1 = std::isfinite(cpu_4x1_us) && cpu_4x1_us > 1.0 && cpu_4x1_us < 1.0e6;
    const bool valid_1x4 = std::isfinite(cpu_1x4_us) && cpu_1x4_us > 1.0 && cpu_1x4_us < 1.0e6;

    // Guard against both OS scheduling spikes on 1x1 and sublinear worker-pool scaling:
    // enforce monotonicity (1 expert <= 0.75 of 4 experts) and bound per-expert cost from below
    // by 0.75 * (cpu_4x1_us / 4) so subtraction noise can never collapse cpu_exp_us artificially low.
    double eff_1x1 = valid_1x1 ? cpu_1x1_us : (valid_4x1 ? (cpu_4x1_us * 0.30) : 200.0);
    if (valid_4x1 && eff_1x1 > cpu_4x1_us * 0.75) {
        eff_1x1 = cpu_4x1_us * 0.75;
    }

    double exp_us = 180.0;
    if (valid_4x1) {
        const double avg4 = cpu_4x1_us / 4.0;
        const double slope = (cpu_4x1_us > eff_1x1 + 5.0) ? ((cpu_4x1_us - eff_1x1) / 3.0) : avg4;
        exp_us = std::max(slope, avg4 * 0.75);
    } else if (valid_1x1) {
        exp_us = eff_1x1 * 0.80;
    }
    exp_us = std::clamp(exp_us, 15.0, 200000.0);

    // Add 25 us floor for real GPU<->CPU doorbell wakeup + bell_add round-trip not present in
    // direct host-side cpu_experts() micro-probes.
    double fixed_us = valid_1x1 ? (eff_1x1 - exp_us + 25.0) : 45.0;
    fixed_us = std::clamp(fixed_us, 35.0, 250.0);

    const double raw_tok = (valid_1x4 && valid_1x1 && cpu_1x4_us > eff_1x1)
                               ? ((cpu_1x4_us - eff_1x1) / 3.0)
                               : (exp_us * 0.15);
    double tok_us = std::clamp(std::max(raw_tok, exp_us * 0.12), 5.0, 50000.0);

    m.cpu_fixed_us = static_cast<uint32_t>(std::lround(fixed_us));
    m.cpu_exp_us = static_cast<uint32_t>(std::lround(exp_us));
    m.cpu_tok_us = static_cast<uint32_t>(std::lround(tok_us));
    return m;
}

/// Deterministic greedy makespan minimizer partitioning `m` distinct cold experts between GPU-PCIe
/// and CPU doorbell. Prioritizes highest token multiplicity `uniq_cnt[i]` (tie-break: lowest
/// `uniq_e[i]`) because a single PCIe transfer serves all tokens routed to that expert on GPU.
/// Moves an eligible expert to GPU strictly when `new_makespan < cur_makespan`.
///
/// Writes `uniq_to_gpu[i] = 1` for GPU-assigned experts and `0` for CPU-assigned experts.
/// Returns the number of GPU-assigned experts `n_gpu` in `[0, min(m, max_gpu_stage)]`.
STRATA_HC_HD inline int hybrid_cold_assign(const int32_t* uniq_e, const uint8_t* uniq_cnt,
                                           const uint8_t* uniq_elig, int m, int rows, int max_gpu_stage,
                                           HybridColdCostModel cost, uint8_t* uniq_to_gpu) noexcept {
    for (int i = 0; i < m; ++i) uniq_to_gpu[i] = 0u;
    if (m <= 0 || max_gpu_stage <= 0 || cost.gpu_pcie_us == 0u) return 0;

    uint32_t cpu_work_us = 0u;
    for (int i = 0; i < m; ++i) {
        const uint32_t c = uniq_cnt[i] > 0u ? static_cast<uint32_t>(uniq_cnt[i]) : 1u;
        cpu_work_us += cost.cpu_exp_us + (c - 1u) * cost.cpu_tok_us;
    }
    int cpu_n = m;
    const uint32_t extra_rows = rows > 1 ? static_cast<uint32_t>(rows - 1) : 0u;
    const uint32_t sh_us = cost.gpu_sh_us + extra_rows * cost.gpu_sh_row_us;
    const uint32_t gpu_after_us = cost.gpu_fixed_us + extra_rows * cost.gpu_row_fixed_us;
    uint32_t gpu_pcie_total = 0u;
    uint32_t gpu_tok_total = 0u;
    auto calc_gpu_us = [&](uint32_t pcie_t, uint32_t tok_t) noexcept -> uint32_t {
        const uint32_t front = sh_us > pcie_t ? sh_us : pcie_t;
        return front + gpu_after_us + tok_t;
    };
    uint32_t gpu_work_us = calc_gpu_us(0u, 0u);
    uint32_t cpu_total_us = cost.cpu_fixed_us + cpu_work_us;
    uint32_t cur_ms = gpu_work_us > cpu_total_us ? gpu_work_us : cpu_total_us;

    int n_gpu = 0;
    while (n_gpu < max_gpu_stage && cpu_n > 0) {
        int best = -1;
        uint8_t best_cnt = 0u;
        int32_t best_e = 0x7FFFFFFF;
        for (int i = 0; i < m; ++i) {
            if (uniq_to_gpu[i] != 0u || uniq_elig[i] == 0u) continue;
            const uint8_t cnt = uniq_cnt[i];
            const int32_t eid = uniq_e[i];
            if (best < 0 || cnt > best_cnt || (cnt == best_cnt && eid < best_e)) {
                best = i;
                best_cnt = cnt;
                best_e = eid;
            }
        }
        if (best < 0) break;

        const uint32_t c = best_cnt > 0u ? static_cast<uint32_t>(best_cnt) : 1u;
        const uint32_t new_pcie = gpu_pcie_total + cost.gpu_pcie_us;
        const uint32_t new_tok = gpu_tok_total + c * cost.gpu_tok_us;
        const uint32_t new_gpu = calc_gpu_us(new_pcie, new_tok);
        const uint32_t sub_cpu = cost.cpu_exp_us + (c - 1u) * cost.cpu_tok_us;
        const int new_cpu_n = cpu_n - 1;
        const uint32_t new_cpu_work = cpu_work_us > sub_cpu ? (cpu_work_us - sub_cpu) : 0u;
        const uint32_t new_cpu_total = new_cpu_n > 0 ? (cost.cpu_fixed_us + new_cpu_work) : 0u;
        const uint32_t new_ms = new_gpu > new_cpu_total ? new_gpu : new_cpu_total;

        if (new_ms < cur_ms) {
            uniq_to_gpu[best] = 1u;
            gpu_pcie_total = new_pcie;
            gpu_tok_total = new_tok;
            gpu_work_us = new_gpu;
            cpu_work_us = new_cpu_work;
            cpu_n = new_cpu_n;
            cur_ms = new_ms;
            ++n_gpu;
        } else {
            break;
        }
    }
    return n_gpu;
}

namespace detail {

inline std::atomic<int>& cuda_hybrid_cold_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = tier policy default, 0 = force off, 1 = force on
    return ov;
}

}  // namespace detail

/// Test/parity override for CUDA hybrid cold-expert split: -1 = default (tier policy), 0 = off, 1 = on.
inline void cuda_hybrid_cold_override(int mode) noexcept {
    detail::cuda_hybrid_cold_override_ref().store(mode, std::memory_order_release);
}

/// True iff CUDA hybrid CPU + GPU-PCIe parallel cold-expert split should activate.
/// Unconditionally false on Metal, SYCL, and HIP; on CUDA obeys test override, then
/// STRATA_CUDA_AUTOTUNE (atomic rollback), then active_cuda_tier_defaults().cuda_hybrid_cold.
inline bool cuda_hybrid_cold_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return false;
#else
    const int ov = detail::cuda_hybrid_cold_override_ref().load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return STRATA_CUDA_TIER_BOOL("cuda_hybrid_cold");
#endif
}

}  // namespace strata::poly

#undef STRATA_HC_HD
