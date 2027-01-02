// src/poly/engine_stage_plan.cpp - Engine cold staging/read-cap/agg-window planning
// and Metal staging helpers.
#include "engine_internal.hpp"
#include "poly_env.hpp"
#include "runtime.hpp"
#include "strata/poly/cpu_topology.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#endif

namespace strata::poly {
using namespace engine_detail;

bool Engine::metal_widem_verify_on() const noexcept {
#if defined(STRATA_GPU_METAL)
    return opt_.metal_optimize && poly::metal_widem_verify_enabled();
#else
    return false;
#endif
}

bool Engine::metal_step_r64_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    return poly::metal_step_r64_enabled();
#else
    return false;
#endif
}

bool Engine::metal_step_r256_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    return poly::metal_step_r256_enabled();
#else
    return false;
#endif
}

size_t Engine::metal_stage_fit_bytes(size_t step_max, size_t down_max, int target_cold, bool ring,
                                     size_t min_bytes, size_t cap_bytes) noexcept {
    if (target_cold <= 0 || step_max + down_max == 0) return min_bytes;
    const auto stride = [&](size_t h) noexcept -> size_t {
        return pad(pad(h * step_max) + h * down_max + kTail);
    };
    size_t need = 0;
    if (ring) {
        const size_t h_want = (size_t) std::max(1, (target_cold + 1) / 2);
        need = 2 * stride(h_want);
    } else {
        need = stride((size_t) target_cold);
    }
    return std::clamp(need, min_bytes, std::max(min_bytes, cap_bytes));
}

int Engine::metal_stage_fit_target(int cold, int n_expert, bool small_ram, bool ring) noexcept {
    if (cold <= 0 || n_expert <= 0) return 0;
    if (small_ram && ring) return n_expert;
    const int headroom = small_ram ? 24 : 0;
    return std::min(n_expert, cold + headroom);
}

size_t Engine::metal_ring_half_bytes(size_t stage_bytes) noexcept {
    return ((stage_bytes + 256 + kTail) / 2) & ~(size_t) 255;
}

int Engine::metal_ring_half_for_layer(size_t half_bytes, size_t step, size_t down) noexcept {
    if (step + down == 0 || half_bytes <= kTail) return 0;
    int h = (int) std::min<size_t>((half_bytes - kTail) / (step + down), (size_t) INT_MAX);
    while (h > 0 && pad((size_t) h * step) + (size_t) h * down + kTail > half_bytes) --h;
    return h;
}

static_assert(Engine::kDefaultReadBytes == kReadBytes, "kDefaultReadBytes must match kReadBytes");

size_t Engine::compute_metal_read_bytes_cap(const char* env_raw, uint64_t total_ram_bytes, size_t default_read_bytes,
                                            bool allow_wide_read) {
    const auto auto_cap = [&]() -> size_t {
        if (total_ram_bytes == 0) return default_read_bytes;
        const size_t lo = std::min<size_t>(size_t(64) << 20, default_read_bytes);
        const uint64_t divisor = allow_wide_read ? 32u : 64u;
        const uint64_t scaled = total_ram_bytes / divisor;
        if (scaled >= default_read_bytes) return default_read_bytes;
        return std::clamp<size_t>(size_t(scaled), lo, default_read_bytes);
    };
    if (!env_raw || !*env_raw) return auto_cap();
    std::string s(env_raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "auto") return auto_cap();
    if (std::strcmp(env_raw, "0") == 0) return default_read_bytes;
    if (!std::isdigit((unsigned char) env_raw[0]))
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_MAX_READ_MIB (expected auto, 0, or integer MiB in 64..2048): ") +
            env_raw);
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(env_raw, &end, 10);
    if (errno != 0 || end == env_raw || *end != '\0' || v < 64 || v > 2048)
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_MAX_READ_MIB (expected auto, 0, or integer MiB in 64..2048): ") +
            env_raw);
    return size_t(v) << 20;
}

int Engine::compute_read_rows(int rows, int max_context, size_t r_bytes, size_t read_bytes_cap) noexcept {
    if (rows <= 0 || max_context <= 0 || r_bytes == 0) return std::max(1, rows);
    if (rows < kStageRows) return rows;
    const size_t most = std::min<size_t>(read_bytes_cap / r_bytes, (size_t) max_context);
    return std::max(rows, (int) ((most / (size_t) rows) * (size_t) rows));
}

int Engine::parse_stage_uncached_env(const char* raw) {
    if (!raw || !*raw) return -1;
    std::string s(raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "auto") return -1;
    if (s == "0" || s == "false" || s == "off") return 0;
    if (s == "1" || s == "true" || s == "on") return 1;
    throw std::runtime_error(
        std::string("invalid STRATA_POLY_STAGE_UNCACHED (expected auto/0/1/on/off): ") + raw);
}

bool Engine::compute_stage_uncached(int env_mode, bool has_nocache, bool is_unified_metal, bool all_cached,
                                    bool lock_experts, bool has_ram_pool, size_t outside_bytes,
                                    size_t ram_avail, size_t ram_headroom) noexcept {
    if (!has_nocache) return false;
    if (env_mode == 0) return false;
    if (env_mode == 1) return !all_cached && outside_bytes > 0;
    const size_t need = (outside_bytes > SIZE_MAX - ram_headroom) ? SIZE_MAX : (outside_bytes + ram_headroom);
    return is_unified_metal && !all_cached && !lock_experts && outside_bytes > 0 &&
           (has_ram_pool || (ram_avail > 0 && need > ram_avail));
}

int Engine::compute_metal_agg_rr_cap(int base_rr_cap, int win_rows, int n_used,
                                     uint64_t total_ram_bytes, size_t avail_bytes,
                                     bool all_cached, size_t bytes_per_row) noexcept {
    base_rr_cap = std::max(1, base_rr_cap);
    if (!all_cached || total_ram_bytes < (uint64_t(32) << 30) || bytes_per_row == 0 || win_rows <= 0 || n_used <= 0)
        return base_rr_cap;
    const int64_t rr_all = int64_t(win_rows) * int64_t(n_used);
    const int target = (total_ram_bytes >= (uint64_t(64) << 30)) ? 32768 : 16384;
    int cap = (int) std::min<int64_t>(target, rr_all);
    if (cap <= base_rr_cap) return base_rr_cap;
    constexpr size_t kReserve = size_t(4) << 30;
    while (cap > base_rr_cap) {
        if (avail_bytes >= kReserve && (size_t) cap <= (avail_bytes - kReserve) / bytes_per_row) break;
        cap = std::max(base_rr_cap, cap / 2);
    }
    return cap;
}

int Engine::compute_metal_moe_i8_rr_cap(int wide_rr_cap, int base_rr_cap, size_t dq_max,
                                        int64_t n_embd, int64_t n_ff_exp, int64_t gu_rows) noexcept {
    base_rr_cap = std::max(1, base_rr_cap);
    wide_rr_cap = std::max(base_rr_cap, wide_rr_cap);
    if (dq_max == 0 || n_embd <= 0 || n_ff_exp <= 0 || gu_rows <= 0) return base_rr_cap;
    const size_t u_embd = (size_t) n_embd;
    const size_t u_ff = (size_t) n_ff_exp;
    const size_t u_gu = (size_t) gu_rows;
    if (u_gu > dq_max / u_embd || u_embd > dq_max / u_ff) return base_rr_cap;
    const size_t w_gu_sc_per = std::max<size_t>(16u, std::max<size_t>(1u, u_embd / 256u) * sizeof(float));
    const size_t w_d_sc_per = std::max<size_t>(16u, std::max<size_t>(1u, u_ff / 256u) * sizeof(float));
    if (u_gu > dq_max / w_gu_sc_per || u_embd > dq_max / w_d_sc_per) return base_rr_cap;
    const size_t w_gu_raw = u_gu * u_embd;
    const size_t w_gu_sc = u_gu * w_gu_sc_per;
    const size_t w_d_raw = u_embd * u_ff;
    const size_t w_d_sc = u_embd * w_d_sc_per;
    if (w_gu_sc > dq_max - w_gu_raw || 4096u > dq_max - w_gu_raw - w_gu_sc) return base_rr_cap;
    if (w_d_sc > dq_max - w_d_raw || 4096u > dq_max - w_d_raw - w_d_sc) return base_rr_cap;
    const size_t w_gu_one = w_gu_raw + w_gu_sc + 4096u;
    const size_t w_d_one = w_d_raw + w_d_sc + 4096u;
    const size_t w_reserve = std::max({dq_max / 2u, w_gu_one, w_d_one});
    if (w_reserve >= dq_max) return base_rr_cap;
    const size_t x_budget = dq_max - w_reserve;
    const size_t x_max_k = std::max(u_embd, u_ff);
    const size_t x_sc_bytes = std::max<size_t>(16u, std::max<size_t>(1u, x_max_k / 256u) * sizeof(float));
    const size_t x_row_bytes = x_max_k + x_sc_bytes;
    const size_t i8_cap = x_budget / x_row_bytes;
    if (i8_cap <= (size_t) base_rr_cap) return base_rr_cap;
    return (int) std::min<size_t>(i8_cap, (size_t) wide_rr_cap);
}

bool Engine::prefer_metal_agg_over_mpp(int all_tokens, uint64_t total_ram_bytes,
                                       bool is_apple10, bool moe_mpp_explicit, bool autotune_on) noexcept {
    return autotune_on && !moe_mpp_explicit && is_apple10 && total_ram_bytes >= (uint64_t(32) << 30) &&
           all_tokens >= 8192;
}

bool Engine::prefer_metal_agg_over_mpp_layers(bool want_agg_long, bool any_a10_moe,
                                              bool any_planar_moe_n16) noexcept {
    return want_agg_long && !any_planar_moe_n16 && !any_a10_moe;
}

int Engine::effective_metal_agg_window(int configured_window, bool explicit_env, bool all_cached,
                                       uint64_t total_ram_bytes, bool is_apple10, bool autotune_on,
                                       int tier_agg_window) noexcept {
    if (explicit_env) return configured_window;
    if (autotune_on && all_cached && is_apple10 && total_ram_bytes >= (uint64_t(64) << 30)) return 32768;
    if (autotune_on && all_cached && is_apple10 && total_ram_bytes >= (uint64_t(32) << 30)) return 16384;
    if (autotune_on && tier_agg_window >= 4096 && tier_agg_window <= 32768 && (tier_agg_window % 1024) == 0)
        return tier_agg_window;
    return configured_window;
}

int Engine::default_metal_moe_dq_min_rows(int configured_min_rows, bool explicit_env, bool all_cached,
                                          uint64_t total_ram_bytes, bool is_apple10, bool autotune_on,
                                          int win_tokens) noexcept {
    if (explicit_env) return configured_min_rows;
    if (autotune_on && all_cached && is_apple10 && total_ram_bytes >= (uint64_t(32) << 30) && win_tokens >= 8192)
        return 128;
    return configured_min_rows;
}

void Engine::recompute_outside_bytes() noexcept {
    size_t total = 0;
    for (const Layer& L : layers_) {
        if (!L.moe_cache || L.slot.empty()) continue;
        const size_t per_exp = L.gu2() + L.d_bytes;
        const int lim = std::min(n_expert_, (int) L.slot.size());
        for (int e = 0; e < lim; ++e)
            if (!L.slot[(size_t) e]) total += per_exp;
    }
    outside_bytes_ = total;
}

void Engine::refresh_stage_uncached(size_t ram_avail, size_t ram_headroom) {
    const bool prev = stage_uncached_;
#if defined(O_DIRECT) || defined(F_NOCACHE)
    constexpr bool kHasNoCache = true;
#else
    constexpr bool kHasNoCache = false;
#endif
#if defined(STRATA_GPU_METAL)
    constexpr bool kIsUnifiedMetal = true;
#else
    constexpr bool kIsUnifiedMetal = false;
#endif
    const size_t headroom =
        ram_headroom > 0
            ? ram_headroom
            : std::max(size_t(4) << 30, (size_t) host_min_free_bytes_);
    size_t avail = ram_avail;
    if (avail == 0 && stage_uncached_env_ == -1 && kIsUnifiedMetal && !all_cached() && !opt_.lock_experts &&
        outside_bytes_ > 0 && !pool_) {
        avail = ram_available();
    }
    stage_uncached_ = compute_stage_uncached(stage_uncached_env_, kHasNoCache, kIsUnifiedMetal, all_cached(),
                                             opt_.lock_experts, pool_ != nullptr, outside_bytes_, avail, headroom);
    if (stage_uncached_ && !prev && !pool_uncached_) {
#if defined(__APPLE__)
        constexpr const char* kMethod = "F_NOCACHE";
#else
        constexpr const char* kMethod = "O_DIRECT";
#endif
        std::fprintf(stderr,
                     "strata-poly: uncached cold-expert staging (%s) enabled for %.1f GiB outside VRAM "
                     "(STRATA_POLY_STAGE_UNCACHED=0 disables)\n",
                     kMethod, (double) outside_bytes_ / double(1ull << 30));
    }
}

bool Engine::parse_metal_basinkv_qsa_prefill_env(const char* raw) {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "0" || s == "off" || s == "false" || s == "no" || s == "auto") return false;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    throw std::runtime_error(
        std::string("invalid STRATA_METAL_BASINKV_QSA_PREFILL (expected 0/1/on/off/auto): ") + raw);
}

#if defined(STRATA_GPU_METAL)
bool Engine::parse_metal_bool_env(const char* raw, const char* name) {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "0" || s == "false" || s == "off") return false;
    if (s == "1" || s == "true" || s == "on") return true;
    throw std::runtime_error(std::string("invalid ") + (name ? name : "env") + " (expected 0/1/on/off): " + raw);
}

int Engine::parse_metal_end_read_stage_free_env(const char* raw) {
    if (!raw || !*raw) return -1;
    return parse_metal_bool_env(raw, "STRATA_METAL_END_READ_STAGE_FREE") ? 1 : 0;
}

int Engine::parse_metal_end_read_unclamp_env(const char* raw) {
    if (!raw || !*raw) return -1;
    return parse_metal_bool_env(raw, "STRATA_METAL_END_READ_UNCLAMP") ? 1 : 0;
}

int Engine::parse_metal_pool_reseed_inplace_env(const char* raw) {
    if (!raw || !*raw) return -1;
    return parse_metal_bool_env(raw, "STRATA_METAL_POOL_RESEED_INPLACE") ? 1 : 0;
}

int Engine::parse_metal_short_read_no_stage_max_env(const char* raw) {
    if (!raw || !*raw) return -1;
    if (!std::isdigit((unsigned char) raw[0])) {
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_SHORT_READ_NO_STAGE_MAX (expected integer in 0..256): ") + raw);
    }
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v < 0 || v > kMetalShortReadNoStageMaxLimit) {
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_SHORT_READ_NO_STAGE_MAX (expected integer in 0..256): ") + raw);
    }
    return (int) v;
}

int Engine::parse_metal_scratch_sized_regrow_env(const char* raw) {
    if (!raw || !*raw) return -1;
    return parse_metal_bool_env(raw, "STRATA_METAL_SCRATCH_SIZED_REGROW") ? 1 : 0;
}

int Engine::parse_metal_mmq_sized_alloc_env(const char* raw) {
    if (!raw || !*raw) return -1;
    return parse_metal_bool_env(raw, "STRATA_METAL_MMQ_SIZED_ALLOC") ? 1 : 0;
}

void Engine::fit_metal_stage() {
    if (!opt_.metal_balanced || !opt_.stage_fit || opt_.stage_mib > 0 || !moe_tiles_ || stage_ ||
        metal_stage_temp_released_ || all_cached())
        return;
    const int lim = std::min((int) layers_.size(), n_layer_);
    const bool small_ram = metal_is_small_ram_tier(metal_host_total_bytes());
    const bool ring = stage_ring_enabled();
    size_t cap = metal_stage_fit_cap_;
    if (cap == 0) {
        cap = stage_bytes_;
        for (int il = 0; il < lim; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe_cache) continue;
            cap = std::max(cap, metal_stage_fit_bytes(L.gu_step, L.d_bytes, n_expert_, ring, stage_bytes_, SIZE_MAX));
        }
    }
    int trunk_max_cold = 0;
    int win_target = 0;
    size_t fit_bytes = stage_bytes_;
    bool any_cold = false;
    for (int il = 0; il < lim; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe_cache || L.gu_step + L.d_bytes == 0) continue;
        int cold = 0;
        for (int e = 0; e < n_expert_; ++e)
            if ((size_t) e >= L.slot.size() || !L.slot[(size_t) e]) ++cold;
        if (cold <= 0) continue;
        any_cold = true;
        trunk_max_cold = std::max(trunk_max_cold, cold);
        // On <= 24 GiB balanced Metal with ring staging, size for all n_expert_ (bounded by cap) so KV growth
        // shrinking cached experts up to 256K never pushes n_round from 2 to 3 and thrashes mstage_half_[0..1].
        const int target_il = metal_stage_fit_target(cold, n_expert_, small_ram, ring);
        const size_t need_il = metal_stage_fit_bytes(L.gu_step, L.d_bytes, target_il, ring, stage_bytes_, cap);
        if (need_il > fit_bytes || (need_il == fit_bytes && target_il > win_target)) {
            fit_bytes = need_il;
            win_target = target_il;
        }
    }
    if (!any_cold) return;
    if (fit_bytes > stage_bytes_) {
        stage_bytes_ = stage_narrow_ = stage_wide_ = fit_bytes;
        ring_for_ = 0;
    }
    std::fprintf(stderr, "strata-poly: --stage-fit: Metal stage buffer %.1f MiB (trunk_max_cold=%d, target=%d, ring=%s)\n",
                 (double) stage_bytes_ / 1048576.0, trunk_max_cold, win_target, ring ? "on" : "off");
}

int Engine::parse_metal_moe_dq_min_rows_env(const char* raw) {
    if (!raw || !*raw) return 0;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v < 0 || v > INT_MAX)
        throw std::runtime_error(std::string("invalid STRATA_METAL_MOE_DQ_MIN_ROWS (expected integer >= 0): ") + raw);
    return (int) v;
}
int Engine::parse_metal_moe_agg_window_env(const char* raw, uint64_t total_ram_bytes) {
    if (!raw || !*raw) return kMaxAggWindow;
    std::string s(raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "auto") {
        return total_ram_bytes >= (uint64_t(64) << 30) ? 16384 : kMaxAggWindow;
    }
    if (!std::isdigit((unsigned char) raw[0]))
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_MOE_AGG_WINDOW (expected auto or multiple of 1024 in 4096..32768): ") +
            raw);
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v < 4096 || v > 32768 || (v % 1024) != 0)
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_MOE_AGG_WINDOW (expected auto or multiple of 1024 in 4096..32768): ") +
            raw);
    return (int) v;
}
int Engine::parse_metal_moe_agg_window_env(const char* raw) {
    return parse_metal_moe_agg_window_env(raw, metal_system_ram_bytes());
}
int Engine::agg_max_window() const {
    const uint64_t ram = metal_host_total_bytes();
    const bool autotune = metal_detail::metal_autotune_enabled();
    auto topo = metal_detail::hw_topo();
    topo.host_ram_bytes = ram;
    const int tier_win = (ram > 0) ? metal_detail::metal_tier_defaults(topo, autotune).moe_agg_window : 0;
    return effective_metal_agg_window(metal_moe_agg_window_, metal_moe_agg_window_explicit_, all_cached(),
                                      ram,
                                      metal_detail::is_apple10_gen17(topo),
                                      autotune,
                                      tier_win);
}
bool Engine::metal_agg_defer_gr_enabled() noexcept {
    const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_AGG_DEFER_GR");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled();
}
std::vector<Engine::AggWindow> Engine::partition_agg_windows(const int* pack_m, int n_packs, int max_window) {
    std::vector<AggWindow> wins;
    if (!pack_m || n_packs <= 0) return wins;
    const int cap = std::max(1, max_window);
    for (int w_p0 = 0; w_p0 < n_packs;) {
        int w_p1 = w_p0;
        int win_tokens = 0;
        while (w_p1 < n_packs && (w_p1 == w_p0 || win_tokens + pack_m[w_p1] <= cap)) {
            win_tokens += pack_m[w_p1];
            ++w_p1;
        }
        wins.push_back({w_p0, w_p1, win_tokens});
        w_p0 = w_p1;
    }
    return wins;
}
bool Engine::should_agg_win_outer(bool agg_base_ok, bool has_next, bool has_pass, bool all_cached_now,
                                  size_t n_windows, bool has_agg_win, bool has_defer_layer,
                                  bool defer_gr_enabled) noexcept {
    return agg_base_ok && !has_next && !has_pass && (all_cached_now || n_windows == 1) && n_windows > 0 &&
           has_agg_win && has_defer_layer && defer_gr_enabled;
}
void Engine::metal_stage_loop() {
    lower_background_thread_priority();
    for (;;) {
        MetalStageJob job;
        {
            std::unique_lock<std::mutex> lk(mstage_mu_);
            mstage_cv_.wait(lk, [&] { return mstage_quit_ || !mstage_q_.empty(); });
            if (mstage_q_.empty()) {
                if (mstage_quit_) return;
                continue;
            }
            job = std::move(mstage_q_.front());
            mstage_q_.pop_front();
        }
        std::exception_ptr err;
        try {
            if (job.wait_ev) ck(cudaEventSynchronize((cudaEvent_t) job.wait_ev), "expert staging");
            const Layer& L = *job.L;
            const int il = job.il;
            const int m = (int) job.experts.size();
            uint8_t* const dst = static_cast<uint8_t*>(gpu::host_view(stage_ + (size_t) job.slot * ring_stride_));
            metal_stage_copy(L, il, job.experts.data(), m, dst, *stagers_, mstage_order_);
        } catch (...) {
            err = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(mstage_mu_);
            if (err && !mstage_err_) mstage_err_ = err;
            --mstage_slot_pending_[job.slot];
        }
        mstage_cv_.notify_all();
    }
}

void Engine::metal_stage_launch(const Layer& L, int il, const int32_t* ex, int m, unsigned slot) {
    if (!stage_) ensure_stage();
    if (!stage_) throw std::logic_error("metal_stage_launch: null staging buffer");
    for (Ahead& g : ahead_) {
        if (g.il < 0) continue;
        if (g.up) ck(cudaEventSynchronize((cudaEvent_t) g.up), "expert staging");
        if (g.read) ck(cudaEventSynchronize((cudaEvent_t) g.read), "expert staging");
        g.il = -1;
    }
    if (mstage_need_ev_free_) {
        if (ev_free_) ck(cudaEventSynchronize((cudaEvent_t) ev_free_), "expert staging");
        mstage_need_ev_free_ = false;
        mstage_ev_recorded_[0] = mstage_ev_recorded_[1] = false;
    }
    if (!stagers_) stagers_ = std::make_unique<Workers>(metal_stagers_);
    if (!host_dropped_.empty()) {
        for (int j = 0; j < m; ++j) clear_host_dropped(il, (size_t) ex[j]);
    }
    staged_il_ = -1;
    ring_il_ = -1;
    MetalStageJob job;
    job.L = &L;
    job.il = il;
    job.slot = slot;
    job.experts.assign(ex, ex + m);
    job.wait_ev = mstage_ev_recorded_[slot] ? ev_slot_free_[slot] : nullptr;
    mstage_ev_recorded_[slot] = false;
    mstage_half_[slot].il = il;
    mstage_half_[slot].experts = job.experts;
    {
        std::lock_guard<std::mutex> lk(mstage_mu_);
        if (!mstage_started_) {
            mstage_started_ = true;
            mstage_thread_ = std::thread([this] { metal_stage_loop(); });
        }
        ++mstage_slot_pending_[slot];
        mstage_q_.push_back(std::move(job));
    }
    mstage_cv_.notify_one();
}

void Engine::metal_stage_wait(unsigned slot) {
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(mstage_mu_);
        mstage_cv_.wait(lk, [&] { return mstage_slot_pending_[slot] == 0; });
        err = std::exchange(mstage_err_, nullptr);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (err) std::rethrow_exception(err);
}

void Engine::metal_stage_drain() {
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(mstage_mu_);
        if (mstage_started_) {
            mstage_cv_.wait(lk, [&] { return mstage_slot_pending_[0] == 0 && mstage_slot_pending_[1] == 0; });
        }
        err = std::exchange(mstage_err_, nullptr);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (err && std::uncaught_exceptions() == 0) std::rethrow_exception(err);
}

void Engine::metal_stage_clear_halves() {
    mstage_half_[0].clear();
    mstage_half_[1].clear();
    mstage_ev_recorded_[0] = mstage_ev_recorded_[1] = false;
    mstage_need_ev_free_ = false;
}

void Engine::metal_stage_stop() {
    std::thread t;
    {
        std::lock_guard<std::mutex> lk(mstage_mu_);
        mstage_quit_ = true;
        if (mstage_thread_.joinable()) t = std::move(mstage_thread_);
        mstage_started_ = false;
    }
    mstage_cv_.notify_all();
    if (t.joinable()) t.join();
    mstage_half_[0].clear();
    mstage_half_[1].clear();
}
#endif

// Per-layer ring planning on Metal: both halves share fixed 256-byte-aligned `ring_stride_ = metal_ring_half_bytes(stage_bytes_)`,
// while each layer computes its own expert capacity from (L.gu_step, L.d_bytes) so a large draft layer (e.g. Q4_K blk.40)
// never shrinks smaller trunk IQ* layers' ring halves.  Non-Metal delegates to ring_plan().
bool Engine::ring_plan_for(const Layer& L, int* half) {
#if defined(STRATA_GPU_METAL)
    const size_t hb = metal_ring_half_bytes(stage_bytes_);
    if (ring_for_ != stage_bytes_ || ring_stride_ != hb) {
        ring_for_ = stage_bytes_;
        ring_stride_ = hb;
        int worst_h = INT_MAX;
        bool any = false;
        for (const Layer& layer : layers_) {
            if (!layer.moe_cache) continue;
            any = true;
            worst_h = std::min(worst_h, metal_ring_half_for_layer(hb, layer.gu_step, layer.d_bytes));
        }
        ring_half_ = any ? worst_h : 0;
    }
    const int h = metal_ring_half_for_layer(hb, L.gu_step, L.d_bytes);
    *half = h;
    return h >= 1 && (up_ || metal_stage_ring_ || opt_.stage_ring) && ev_slot_free_[0] && ev_slot_free_[1];
#else
    (void) L;
    return ring_plan(half);
#endif
}

}  // namespace strata::poly
