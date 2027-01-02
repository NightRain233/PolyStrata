#pragma once
// src/poly/wddm_runtime_floor.hpp - Windows WDDM runtime VRAM floor policy and periodic GPU queue kick helper.
//
// Pure C++ header with no platform or CUDA headers so CUDA/HIP/Metal/SYCL builds and standalone host unit tests
// (poly_vram_budget_test) share the exact same policy logic.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::poly {

struct WddmRuntimeMarginInput {
    bool wddm_small_gpu = false;     ///< <= 10 GiB Windows WDDM adapter
    uint64_t wddm_cliff_cap = 0;     ///< >0 when piecewise VMM mapping learned a multi-process cliff ceiling
    bool vram_physical = false;      ///< --vram-physical bypasses DXGI budget
    bool pool_claimed = false;       ///< --vram-pool claimed handles (pool owns its own reserve margin)
    bool ram_tight = false;          ///< host RAM tight relative to model size
    bool explicit_reserve = false;   ///< user passed --vram-reserve-mib >= 0
    bool batch_on = false;           ///< --batch > 0 concurrent multi-slot decode
    int reserve_mib = 0;             ///< load-time reserve_mib_
    int rec_room_mib = 0;            ///< temporary room during graph recording
};

struct WddmRuntimeMargins {
    int base_keep_mib = 0;
    int keep_mib = 0;
    int shrink_mib = 0;
};

// Computes runtime grow (`keep_mib`) and shrink (`shrink_mib`) margins in MiB for Engine::vram_budget_config().
//
// On <= 10 GiB Windows WDDM GPUs without a detected multi-process cliff (raw DXGI CurrentBudget active), secondary
// requests must not halve load-time reserve_mib_ down to 128-192 MiB (shrink floor 64-96 MiB): when local VidMm
// headroom drops that low during streamed-MoE KV growth, WDDM VidMm begins paging out CUDA module code and LUTs.
// Preserving reserve_mib_ as base_keep_mib and clamping the shrink floor to at least min(256/384 MiB, reserve_mib_ - 128)
// keeps a 128 MiB deadband against false post-graph shrinks while protecting secondary requests from VidMm paging.
// When wddm_cliff_cap > 0, snap.dxgi_budget_bytes is already clamped well below raw DXGI budget, so we keep a compact
// margin below the learned cliff without double-counting the startup reserve.
inline WddmRuntimeMargins compute_wddm_runtime_margins(const WddmRuntimeMarginInput& in) noexcept {
    const bool wddm_small_unclamped = in.wddm_small_gpu && !in.vram_physical && !in.pool_claimed &&
                                      in.wddm_cliff_cap == 0 && !in.explicit_reserve;
    const bool full_keep =
        in.explicit_reserve || in.ram_tight || wddm_small_unclamped || (in.wddm_small_gpu && in.batch_on);
    int base_keep_mib = full_keep ? std::max(in.reserve_mib, 0) : std::max(in.reserve_mib / 2, 128);
    if (in.wddm_cliff_cap > 0 && !in.explicit_reserve) {
        base_keep_mib = std::min(base_keep_mib, in.batch_on ? 192 : 128);
    }
    const int keep_mib = std::max(base_keep_mib + in.rec_room_mib, 0);
    int min_shrink_mib = 64;
    if (wddm_small_unclamped) {
        const int target_floor = in.batch_on ? 384 : 256;
        const int deadband_cap = in.reserve_mib > 0 ? std::max(in.reserve_mib - 128, 64) : target_floor;
        min_shrink_mib = std::min(target_floor, deadband_cap);
    } else if (in.wddm_small_gpu && !in.vram_physical && in.wddm_cliff_cap > 0 && !in.explicit_reserve) {
        min_shrink_mib = in.batch_on ? 128 : 96;
    }
    const int shrink_mib = std::max(keep_mib / 2, min_shrink_mib);
    return {base_keep_mib, keep_mib, shrink_mib};
}

/// Caps runtime ShrinkAndFree floor when the user requested an explicit --vram-reserve-mib:
/// - Large explicit reserves (>= 2048 MiB, sized for companion GPU sidecars such as Vision/Omni or
///   external apps) cap runtime shrink_mib at 512 MiB (while GrowCache keeps the full explicit reserve)
///   so companion allocations inside the requested reserve do not trigger false panic expert eviction,
///   while still protecting against real OOM / DXGI budget overrun below 512 MiB.
/// - Smaller explicit reserves (< 2048 MiB) preserve the legacy --vram-pool cap (1024 MiB Win32 / 512 MiB other).
inline constexpr int cap_explicit_reserve_runtime_shrink_mib(
    int shrink_mib, int reserve_mib, bool explicit_reserve, bool pool_claimed, bool is_win32) noexcept {
    if (!explicit_reserve) return shrink_mib;
    if (reserve_mib >= 2048) return shrink_mib > 512 ? 512 : shrink_mib;
    if (pool_claimed) {
        const int cap = is_win32 ? 1024 : 512;
        return shrink_mib > cap ? cap : shrink_mib;
    }
    return shrink_mib;
}

struct WddmCliffStepInput {
    bool dxgi_ok = false;
    uint64_t peak_dxgi_budget = 0;
    uint64_t dxgi_budget = 0;
    uint64_t dxgi_usage = 0;
    uint64_t cuda_free = 0;
    uint64_t margin_bytes = 0;
    uint64_t cliff_drop_bytes = uint64_t(256) << 20;
};

struct WddmCliffStepDecision {
    bool budget_collapsed = false;
    bool over_margin = false;
    uint64_t next_peak_dxgi_budget = 0;
};

// Evaluates one mapped piece under Windows WDDM. A DXGI budget drop of at least cliff_drop_bytes only triggers
// cliff rollback when margin is also breached (either cuda_free < margin_bytes or DXGI usage+margin > budget).
// A non-fatal external budget dip with healthy margin remaining re-baselines peak_dxgi_budget to the new budget.
inline WddmCliffStepDecision evaluate_wddm_cliff_step(const WddmCliffStepInput& in) noexcept {
    WddmCliffStepDecision out{};
    const bool over_cuda = in.cuda_free < in.margin_bytes;
    const bool over_dxgi =
        in.dxgi_ok && (in.dxgi_usage > in.dxgi_budget || (in.dxgi_budget - in.dxgi_usage) < in.margin_bytes);
    out.over_margin = over_cuda || over_dxgi;
    const bool budget_dropped =
        in.dxgi_ok && in.peak_dxgi_budget >= in.cliff_drop_bytes &&
        in.dxgi_budget <= (in.peak_dxgi_budget - in.cliff_drop_bytes);
    if (budget_dropped && out.over_margin) {
        out.budget_collapsed = true;
        out.next_peak_dxgi_budget = in.peak_dxgi_budget;
    } else if (budget_dropped && !out.over_margin) {
        out.next_peak_dxgi_budget = in.dxgi_budget;
    } else if (in.dxgi_ok && in.dxgi_budget > in.peak_dxgi_budget) {
        out.next_peak_dxgi_budget = in.dxgi_budget;
    } else {
        out.next_peak_dxgi_budget = in.peak_dxgi_budget;
    }
    return out;
}

struct WddmCliffRollbackInput {
    bool dxgi_ok = false;
    bool budget_collapsed = false;
    bool cliff_recovered = false;
    uint64_t peak_dxgi_budget = 0;
    uint64_t dxgi_budget = 0;
    uint64_t dxgi_usage = 0;
    uint64_t cuda_free = 0;
    uint64_t margin_bytes = 0;
    uint64_t target_cap_margin = 0;
    uint64_t current_cliff_cap = 0;
    uint64_t cliff_drop_bytes = uint64_t(256) << 20;
};

struct WddmCliffRollbackDecision {
    bool cliff_recovered = false;
    bool learned_cliff_cap = false;
    uint64_t next_cliff_cap = 0;
    bool should_stop = false;
};

// Evaluates one unmap step while backing off from a WDDM VRAM cliff or margin breach.
// Uses overflow-safe subtraction (limit >= usage && (limit - usage) >= margin).
inline WddmCliffRollbackDecision evaluate_wddm_cliff_rollback(const WddmCliffRollbackInput& in) noexcept {
    const auto fits = [](uint64_t limit, uint64_t usage, uint64_t margin) noexcept {
        return limit >= usage && (limit - usage) >= margin;
    };
    WddmCliffRollbackDecision out{};
    out.cliff_recovered = in.cliff_recovered;
    out.next_cliff_cap = in.current_cliff_cap;
    const bool budget_rebounded =
        in.budget_collapsed &&
        ((in.peak_dxgi_budget <= in.cliff_drop_bytes) || (in.dxgi_budget > in.peak_dxgi_budget - in.cliff_drop_bytes));
    if (in.budget_collapsed && !out.cliff_recovered && in.dxgi_ok && budget_rebounded &&
        in.cuda_free >= in.target_cap_margin && fits(in.dxgi_budget, in.dxgi_usage, in.target_cap_margin)) {
        out.cliff_recovered = true;
        out.learned_cliff_cap = true;
        out.next_cliff_cap =
            (in.current_cliff_cap == 0) ? in.dxgi_usage : std::min<uint64_t>(in.current_cliff_cap, in.dxgi_usage);
    }
    const bool ok_raw = !in.dxgi_ok || fits(in.dxgi_budget, in.dxgi_usage, in.margin_bytes);
    const bool ok_cap = !in.dxgi_ok || out.next_cliff_cap == 0 ||
                        fits(out.next_cliff_cap, in.dxgi_usage, in.target_cap_margin);
    if (in.budget_collapsed && out.cliff_recovered) {
        out.should_stop = in.cuda_free >= in.target_cap_margin && ok_raw && ok_cap;
    } else {
        out.should_stop = in.cuda_free >= in.margin_bytes && ok_raw && ok_cap;
    }
    return out;
}

// Updates the active WDDM cliff cap and pairs cliff_peak_budget with it: only records peak_budget when
// establishing the first cap or tightening to a lower cap (prev_cap == 0 || new_cap < prev_cap) so a
// tighter cap learned during a transient external-app dip clears once raw DXGI budget rebounds.
inline void record_wddm_cliff_cap(uint64_t& cliff_cap, uint64_t& cliff_peak_budget, uint64_t candidate_cap,
                                  uint64_t peak_budget) noexcept {
    const uint64_t prev_cap = cliff_cap;
    const uint64_t new_cap = (prev_cap == 0) ? candidate_cap : std::min<uint64_t>(prev_cap, candidate_cap);
    cliff_cap = new_cap;
    if (prev_cap == 0 || new_cap < prev_cap) {
        cliff_peak_budget = peak_budget;
    }
}

// Clears a learned wddm_cliff_cap once raw DXGI budget expands at least recover_jump_bytes above the
// pre-collapse peak budget (e.g. after a transient external app such as UE5 exits).
inline bool should_clear_wddm_cliff_cap(bool dxgi_ok, uint64_t raw_dxgi_budget, uint64_t cliff_cap,
                                        uint64_t cliff_peak_budget,
                                        uint64_t recover_jump_bytes = uint64_t(256) << 20) noexcept {
    return dxgi_ok && cliff_cap > 0 && cliff_peak_budget > 0 && raw_dxgi_budget > cliff_peak_budget &&
           (raw_dxgi_budget - cliff_peak_budget) >= recover_jump_bytes;
}

struct WddmStepwiseRecoveryDecision {
    bool recovered = false;
    uint64_t next_raw_b0 = 0;
    uint64_t cliff_cap_candidate = 0;
    uint64_t cliff_peak_budget = 0;
};

// Evaluates whether a single WDDM stepwise release/shrink step caused raw DXGI budget to rebound by at least
// recover_jump_bytes from its pre-step collapsed level (raw_b0). When recovered, returns the current DXGI usage
// (raw_u) as the true cliff-usage ceiling and max(raw_b, claim_budget_b) as the paired peak budget.
inline WddmStepwiseRecoveryDecision evaluate_wddm_stepwise_recovery(
    bool raw_ok0, uint64_t raw_b0, bool raw_ok_now, uint64_t raw_b, uint64_t raw_u, uint64_t claim_budget_b,
    uint64_t recover_jump_bytes = uint64_t(256) << 20) noexcept {
    WddmStepwiseRecoveryDecision out{};
    out.next_raw_b0 = raw_b0;
    if (raw_ok0 && raw_ok_now && raw_b > 0 && raw_b >= raw_b0 && (raw_b - raw_b0) >= recover_jump_bytes) {
        out.recovered = true;
        out.next_raw_b0 = raw_b;
        out.cliff_cap_candidate = raw_u;
        out.cliff_peak_budget = std::max(raw_b, claim_budget_b);
    }
    return out;
}

// Returns true when Engine::mind_card_vram_shrink_arena_vram() should step down arena_ in chunks of step_bytes
// (applies to both direct VMM and --vram-pool on Windows CUDA when DXGI budget is active).
inline constexpr bool should_run_wddm_stepwise_shrink(bool is_win32_cuda, bool slab_experts, bool vram_physical,
                                                      bool luid_valid, size_t need_bytes,
                                                      size_t step_bytes) noexcept {
    return is_win32_cuda && !slab_experts && !vram_physical && luid_valid && step_bytes > 0 &&
           need_bytes > step_bytes;
}

// Suppresses post-shrink collapsed-budget cliff cap fallback whenever stepwise shrink already recovered DXGI
// budget and learned the true cliff-usage ceiling, preserving the fallback for non-recovering WDDM budget drops.
inline constexpr bool should_record_collapsed_vpool_cliff_cap(bool check_pool_cliff, bool stepwise_recovered,
                                                              size_t released, bool vpool_snap_predicate) noexcept {
    return check_pool_cliff && !stepwise_recovered && released > 0 && vpool_snap_predicate;
}

enum class KickTick {
    Continue,
    Done,
};

struct WddmPrefillKickPolicyInput {
    bool wddm_small_gpu = false;
    bool all_cached = false;
    int env_override_ms = -1;
};

constexpr int kDefaultWddmPrefillKickMs = 4;
constexpr int kMaxWddmPrefillKickMs = 1000;

// Parses STRATA_POLY_WDDM_PREFILL_KICK_MS:
//   - nullptr / empty / whitespace-only / "auto" -> -1 (auto policy)
//   - "0" / "off" / "false" / "no"               -> 0 (disabled)
//   - "on" / "true" / "yes"                      -> kDefaultWddmPrefillKickMs (4 ms)
//   - strict non-negative ASCII integer          -> clamped to [0, kMaxWddmPrefillKickMs]
//   - invalid value                              -> -1 (auto policy)
inline int parse_wddm_prefill_kick_env(const char* raw) noexcept {
    if (!raw) return -1;
    auto is_ascii_space = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    auto ascii_lower = [](unsigned char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    };
    const char* b = raw;
    while (*b != '\0' && is_ascii_space(static_cast<unsigned char>(*b))) ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && is_ascii_space(static_cast<unsigned char>(e[-1]))) --e;
    const size_t len = static_cast<size_t>(e - b);
    if (len == 0) return -1;
    auto ieq = [&](const char* lit) noexcept {
        size_t i = 0;
        for (; lit[i] != '\0'; ++i) {
            if (i >= len || ascii_lower(static_cast<unsigned char>(b[i])) != lit[i]) return false;
        }
        return i == len;
    };
    if (ieq("auto")) return -1;
    if (ieq("off") || ieq("false") || ieq("no")) return 0;
    if (ieq("on") || ieq("true") || ieq("yes")) return kDefaultWddmPrefillKickMs;
    uint64_t val = 0;
    for (const char* p = b; p < e; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c < '0' || c > '9') return -1;
        if (val <= static_cast<uint64_t>(kMaxWddmPrefillKickMs)) {
            val = val * 10 + static_cast<uint64_t>(c - '0');
        }
    }
    if (val == 0) return 0;
    if (val > static_cast<uint64_t>(kMaxWddmPrefillKickMs)) return kMaxWddmPrefillKickMs;
    return static_cast<int>(val);
}

// Resolves the periodic WDDM prefill kick interval in milliseconds (0 disables cudaEventRecord/cudaEventQuery).
inline int resolve_wddm_prefill_kick_ms(const WddmPrefillKickPolicyInput& in) noexcept {
    if (in.env_override_ms == 0) return 0;
    if (in.env_override_ms > 0) return std::clamp(in.env_override_ms, 1, kMaxWddmPrefillKickMs);
    if (in.all_cached || !in.wddm_small_gpu) return 0;
    return kDefaultWddmPrefillKickMs;
}

// Waits until `done` becomes true. Zero overhead on the fast path where `done` is already true.
// While waiting on the slow path with `poll_interval > 0`, wakes periodically, drops `mtx`, and invokes `on_tick()`
// so Windows WDDM callers can call `cudaEventQuery` outside the lock to kick deferred WDDM command-buffer submission
// and surface async GPU faults immediately instead of hanging until watchdog timeout.
template <class TickFn>
inline void wait_with_periodic_kick(std::mutex& mtx, std::condition_variable& cv, const std::atomic<bool>& done,
                                    std::chrono::milliseconds poll_interval, TickFn&& on_tick) {
    if (done.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(mtx);
    bool polling = poll_interval.count() > 0;
    while (!done.load(std::memory_order_acquire)) {
        if (!polling) {
            cv.wait(lk, [&] { return done.load(std::memory_order_acquire); });
            break;
        }
        if (cv.wait_for(lk, poll_interval, [&] { return done.load(std::memory_order_acquire); })) {
            break;
        }
        lk.unlock();
        const KickTick res = on_tick();
        if (res == KickTick::Done) polling = false;
        lk.lock();
    }
}

}  // namespace strata::poly
