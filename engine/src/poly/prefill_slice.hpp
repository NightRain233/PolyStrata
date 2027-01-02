#pragma once
// Adaptive low-jitter prefill-decode interleaving controller for strata-poly --batch.
//
// Opt-in via STRATA_POLY_MIXED_BATCH=1 (default 0 -> byte-identical 512-token piece cap and
// 0.5 * piece_ms decode share). When !all_cached (e.g. 16 GB M4 partial expert cache), this
// controller NEVER shrinks chunks below 512 because every chunk re-reads cold routed experts.
//
// NOTE ON NUMERICAL NON-DETERMINISM:
// Changing prefill chunk boundaries (e.g. 512 vs 64/128/256) changes floating-point reduction
// order across WY-GDN chunk boundaries and MoE/dense GEMM tile shapes, so Room B's logits can
// vary within normal FP rounding tolerance depending on concurrent decode scheduling.
// See engine/metal/poly_tests/prefill_chunk_parity.cpp for verified state/KV/logits bounds.

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"
#include "prefill_drain_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

#if defined(STRATA_GPU_METAL)
namespace metal_detail {
bool metal_prefill_a10_enabled() noexcept;
int metal_batch_prefill_chunk_burst() noexcept;
bool metal_ul_prefill_drain_decode_enabled() noexcept;
int metal_ul_prefill_wave_slots() noexcept;
}  // namespace metal_detail
#endif

// Align periodic prompt-cache checkpoints up to engine.max_rows() when opt-in
// STRATA_POLY_ALIGN_CACHE_EVERY=1 is set and --prompt-cache-every was not given explicitly.
// Prevents cutting large prefill chunks (e.g. 4096 rows) in half at the 2048-token default mark.
inline int64_t align_cache_every_for_max_rows(int64_t every, int64_t max_rows, bool explicit_every,
                                              bool align_enabled) noexcept {
    if (align_enabled && !explicit_every && every > 0 && max_rows > every) {
        return max_rows;
    }
    return every;
}

constexpr int64_t kBatchDenseSoloPieceMax = 512;

namespace detail {
inline std::atomic<int>& dense_solo_full_piece_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// Test override for dense solo full-piece prefill: -1 = read tier default, 0 = force OFF, 1 = force ON.
inline void set_dense_solo_full_piece_for_test(int mode) noexcept {
    detail::dense_solo_full_piece_override_ref().store(mode, std::memory_order_relaxed);
}

/// Opt-in unlock allowing solo pure-dense `--batch` prefill requests (with 0 active writers and 0
/// queued waiters) to run full `engine.max_rows()` pieces instead of the legacy 512-token cap.
/// Test override wins when >= 0; otherwise reads `cuda_detail::active_cuda_tier_defaults().dense_solo_full_piece`
/// on CUDA (verified `sm120-96g-linux`, `sm121-gb10-128g-uma`, and `sm89-24g-linux-resident` Muse-Glimmer),
/// and `false` on Metal/HIP/SYCL/other CUDA tiers/AUTOTUNE=0.
inline bool dense_solo_full_piece_enabled() noexcept {
    const int ov = detail::dense_solo_full_piece_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().dense_solo_full_piece;
#else
    return false;
#endif
}

// Compute solo-prefill piece_max_tokens for pure dense models (total_experts == 0) under --batch
// when no active writing-slice cap was set (`pmax == 0`).
// - When `allow_solo_full_piece == false` (default on all non-verified tiers and STRATA_CUDA_AUTOTUNE=0):
//   preserves the exact pre-Wave-A cap `min(max_rows, 512)` whenever `sequences > 1`.
// - When `allow_solo_full_piece == true` (verified `sm120-96g-linux`, `sm121-gb10-128g-uma`, or
//   `sm89-24g-linux-resident` Muse-Glimmer, or test override): only clamps to 512 when another
//   sequence is actually writing or waiting (`active_writers > 0 || queued_waiters > 0`); a solo request
//   runs at full `max_rows` (returns 0 -> `engine.max_rows()`).
inline int64_t batch_dense_solo_piece_max(int64_t pmax, bool preempt_writing, bool piece_was_no_preempt,
                                          bool is_dense, int sequences, int64_t max_rows,
                                          int active_writers, int queued_waiters,
                                          bool allow_solo_full_piece = false) noexcept {
    if (pmax != 0 || preempt_writing || piece_was_no_preempt || !is_dense || sequences <= 1) {
        return pmax;
    }
    if (!allow_solo_full_piece || active_writers > 0 || queued_waiters > 0) {
        return std::min<int64_t>(max_rows, kBatchDenseSoloPieceMax);
    }
    return 0;
}

struct PrefillSliceConfig {
    static constexpr int64_t kUlCtxThreshold = 65536;  // 64K context threshold for ul_min_chunk floor

    bool enabled = false;                   // STRATA_POLY_MIXED_BATCH=1 (default 0: opt-in)
    double target_slice_ms = 20.0;          // STRATA_POLY_PREFILL_SLICE_MS (target max prefill slice while decoding)
    int64_t min_chunk = 64;                 // minimum prefill slice chunk (multiple of 64, [64, 512])
    int64_t max_chunk = 512;                // maximum prefill slice chunk (multiple of 64, [min_chunk, 512])
    double decode_share = 0.5;              // STRATA_POLY_DECODE_SHARE (clamped [0.1, 2.0])
    int64_t batch_prefill_chunk = -1;       // STRATA_POLY_BATCH_PREFILL_CHUNK (-1=auto, 0=legacy 512, >0=mult of 64)
    double batch_decode_cap_ms = 40.0;      // STRATA_POLY_BATCH_DECODE_CAP_MS (cap inside between() when chunk > 512)
    bool batch_decode_cap_explicit = false; // true when STRATA_POLY_BATCH_DECODE_CAP_MS was explicitly parsed from env
    double decode_gap_ms = 0.0;             // STRATA_POLY_PREFILL_DECODE_GAP_MS (0=off; >0 clamped [20, 10000])
    int64_t partial_writing_chunk = 0;      // STRATA_POLY_PARTIAL_WRITING_CHUNK (0=off; >0 clamped [1024, 8192] mult of 64)
    bool interleave_fair = false;           // STRATA_POLY_BATCH_INTERLEAVE_FAIR=1 (default 0: opt-in)
    double fair_no_preempt_max_ms = 150.0;  // STRATA_POLY_FAIR_NO_PREEMPT_MS (default 150.0; [0.0, 150.0]; 0=disable bypass under interleave_fair)
    bool auto_large_writing_chunk = false;  // Apple10 STRATA_METAL_PREFILL_A10=1 auto writing chunk (up to 2048)
    int64_t auto_burst_writing_chunk = 0;   // Metal tier default writing chunk under C>=3 / co_wait prefill bursts (0 = off)
    int64_t bg_prefill_chunk = 0;           // STRATA_POLY_BG_PREFILL_CHUNK (0=off; >0 clamped [128, 4096] mult of 64)
    int64_t ul_min_chunk = 0;               // STRATA_POLY_PREFILL_UL_MIN_CHUNK (0=off; >0 clamped [128, 2048] mult of 64 for ctx_pos >= 64K)
    UlPrefillDrainConfig ul_drain{};        // Bounded drain-decode-first interleave (apple10-64g+ (non-Muse) and apple10-ultra-96g+ default)

    static int64_t round_down_64(int64_t v) { return (v / 64) * 64; }

    static int64_t clamp_chunk_64(int64_t v, int64_t lo, int64_t hi) {
        if (hi < 64) return std::max<int64_t>(1, hi);
        const int64_t rlo = std::max<int64_t>(64, round_down_64(lo));
        const int64_t rhi = std::max<int64_t>(rlo, round_down_64(hi));
        const int64_t rv = round_down_64(v);
        return std::clamp<int64_t>(rv, rlo, rhi);
    }

    static bool env_truthy(const char* name, bool def_val = false) {
        const char* v = env::env_nonempty_str(name);
        if (!v) return def_val;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
            std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
            std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0) {
            return false;
        }
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
               std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0;
    }

    static PrefillSliceConfig from_env() {
        PrefillSliceConfig c;
        c.enabled = env_truthy("STRATA_POLY_MIXED_BATCH", false);
        if (const char* v = env::env_nonempty_str("STRATA_POLY_PREFILL_SLICE_MS")) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end != v && std::isfinite(x)) c.target_slice_ms = std::clamp(x, 5.0, 200.0);
        }
        c.min_chunk = clamp_chunk_64(c.min_chunk, 64, 512);
        c.max_chunk = clamp_chunk_64(c.max_chunk, c.min_chunk, 512);
        if (const char* v = env::env_nonempty_str("STRATA_POLY_DECODE_SHARE")) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end != v && std::isfinite(x)) c.decode_share = std::clamp(x, 0.1, 2.0);
        }
        if (const char* v = env::env_nonempty_str("STRATA_POLY_BATCH_PREFILL_CHUNK")) {
            char* end = nullptr;
            const long long x = std::strtoll(v, &end, 10);
            if (end != v) {
                c.batch_prefill_chunk = (x < 0) ? -1 : ((x == 0) ? 0 : std::max<int64_t>(64, round_down_64(x)));
            }
        }
        if (const char* v = env::env_nonempty_str("STRATA_POLY_BATCH_DECODE_CAP_MS")) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end != v && std::isfinite(x)) {
                c.batch_decode_cap_ms = std::clamp(x, 0.0, 10000.0);
                c.batch_decode_cap_explicit = true;
            }
        }
        if (const char* v = env::env_nonempty_str("STRATA_POLY_PREFILL_DECODE_GAP_MS")) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end != v && std::isfinite(x) && x > 0.0) c.decode_gap_ms = std::clamp(x, 20.0, 10000.0);
        }
        if (const char* v = env::env_nonempty_str("STRATA_POLY_PARTIAL_WRITING_CHUNK")) {
            char* end = nullptr;
            const long long x = std::strtoll(v, &end, 10);
            if (end != v && x > 0) c.partial_writing_chunk = clamp_chunk_64(x, 1024, 8192);
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        else {
            const int def_chunk = cuda_detail::active_cuda_tier_defaults().partial_writing_chunk;
            if (def_chunk > 0) c.partial_writing_chunk = clamp_chunk_64(def_chunk, 1024, 8192);
        }
#endif
        c.interleave_fair = env_truthy("STRATA_POLY_BATCH_INTERLEAVE_FAIR", false);
        if (const char* v = env::env_nonempty_str("STRATA_POLY_FAIR_NO_PREEMPT_MS")) {
            char* end = nullptr;
            const int saved_errno = errno; errno = 0;
            const double x = std::strtod(v, &end);
            const int parse_errno = errno; errno = saved_errno;
            while (end && (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n')) ++end;
            if (parse_errno != ERANGE && end != v && end && *end == '\0' && std::isfinite(x) &&
                x >= 0.0 && !std::signbit(x)) {
                c.fair_no_preempt_max_ms = std::clamp(x, 0.0, 150.0);
            }
        }
        if (const char* v = env::env_nonempty_str("STRATA_POLY_BG_PREFILL_CHUNK")) {
            char* end = nullptr;
            errno = 0;
            const long long x = std::strtoll(v, &end, 10);
            if (errno != ERANGE && end != v && *end == '\0' && x > 0) c.bg_prefill_chunk = clamp_chunk_64(x, 128, 4096);
        }
        if (const char* v = env::env_nonempty_str("STRATA_POLY_PREFILL_UL_MIN_CHUNK")) {
            char* end = nullptr;
            const int saved_errno = errno; errno = 0;
            const long long x = std::strtoll(v, &end, 10);
            const int parse_errno = errno; errno = saved_errno;
            while (end && (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n')) ++end;
            if (parse_errno != ERANGE && end != v && end && *end == '\0' && x > 0) {
                c.ul_min_chunk = clamp_chunk_64(x, 128, 2048);
            }
        }
#if defined(STRATA_GPU_METAL)
        c.auto_large_writing_chunk = metal_detail::metal_prefill_a10_enabled();
        c.auto_burst_writing_chunk =
            c.auto_large_writing_chunk ? metal_detail::metal_batch_prefill_chunk_burst() : 0;
        c.ul_drain.enabled = resolve_ul_prefill_drain_enabled(
            metal_detail::metal_ul_prefill_drain_decode_enabled(),
            c.enabled, c.decode_gap_ms, c.batch_decode_cap_explicit);
        c.ul_drain.wave_max_slots = c.ul_drain.enabled ? metal_detail::metal_ul_prefill_wave_slots() : 1;
#elif !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        const auto td = cuda_detail::active_cuda_tier_defaults();
        c.ul_drain.enabled = resolve_ul_prefill_drain_enabled(
            td.cuda_ul_prefill_drain_decode,
            c.enabled, c.decode_gap_ms, c.batch_decode_cap_explicit);
        c.ul_drain.wave_max_slots = c.ul_drain.enabled ? td.cuda_ul_prefill_wave_slots : 1;
#endif
        return c;
    }
};

class PrefillSliceController {
public:
    static constexpr int64_t kLegacyWritingChunk = 512;
    static constexpr int64_t kAutoA10WritingChunk = 2048;
    static constexpr int64_t kMinPartialWritingChunk = 1024;
    static constexpr int64_t kMaxPartialWritingChunk = 8192;
    static constexpr double kFairWorkThresholdMs = 15.0;
    static constexpr double kFairNoPreemptMaxMs = 150.0;
    static constexpr int64_t kFairNoPreemptMaxToks = 4096;
    static constexpr int64_t kUlCtxThreshold = PrefillSliceConfig::kUlCtxThreshold;

    explicit PrefillSliceController(PrefillSliceConfig cfg = {}) : cfg_(cfg) {
        cfg_.min_chunk = PrefillSliceConfig::clamp_chunk_64(cfg_.min_chunk, 64, 512);
        cfg_.max_chunk = PrefillSliceConfig::clamp_chunk_64(cfg_.max_chunk, cfg_.min_chunk, 512);
        cfg_.target_slice_ms = std::clamp(cfg_.target_slice_ms, 5.0, 200.0);
        cfg_.decode_share = std::clamp(cfg_.decode_share, 0.1, 2.0);
        if (cfg_.batch_prefill_chunk > 0) {
            cfg_.batch_prefill_chunk = std::max<int64_t>(64, PrefillSliceConfig::round_down_64(cfg_.batch_prefill_chunk));
        }
        cfg_.auto_burst_writing_chunk =
            (cfg_.auto_burst_writing_chunk > 0)
                ? std::max<int64_t>(64, PrefillSliceConfig::round_down_64(cfg_.auto_burst_writing_chunk))
                : 0;
        cfg_.batch_decode_cap_ms = std::clamp(cfg_.batch_decode_cap_ms, 0.0, 10000.0);
        cfg_.decode_gap_ms = (cfg_.decode_gap_ms > 0.0 && std::isfinite(cfg_.decode_gap_ms))
                                 ? std::clamp(cfg_.decode_gap_ms, 20.0, 10000.0)
                                 : 0.0;
        cfg_.partial_writing_chunk =
            (cfg_.partial_writing_chunk > 0)
                ? PrefillSliceConfig::clamp_chunk_64(cfg_.partial_writing_chunk, kMinPartialWritingChunk,
                                                     kMaxPartialWritingChunk)
                : 0;
        cfg_.bg_prefill_chunk =
            (cfg_.bg_prefill_chunk > 0)
                ? PrefillSliceConfig::clamp_chunk_64(cfg_.bg_prefill_chunk, 128, 4096)
                : 0;
        cfg_.fair_no_preempt_max_ms =
            (std::isfinite(cfg_.fair_no_preempt_max_ms) && cfg_.fair_no_preempt_max_ms >= 0.0 &&
             !std::signbit(cfg_.fair_no_preempt_max_ms))
                ? std::clamp(cfg_.fair_no_preempt_max_ms, 0.0, kFairNoPreemptMaxMs)
                : kFairNoPreemptMaxMs;
        cfg_.ul_min_chunk =
            (cfg_.ul_min_chunk > 0)
                ? PrefillSliceConfig::clamp_chunk_64(cfg_.ul_min_chunk, 128, 2048)
                : 0;
        cfg_.ul_drain = sanitize_ul_prefill_drain_config(
            cfg_.ul_drain, cfg_.enabled, cfg_.decode_gap_ms, cfg_.batch_decode_cap_explicit);
        cur_chunk_ = PrefillSliceConfig::clamp_chunk_64(128, cfg_.min_chunk, cfg_.max_chunk);
    }

    bool enabled() const { return cfg_.enabled; }
    bool active(bool all_cached) const { return cfg_.enabled && all_cached; }
    bool gap_active(bool all_cached) const { return !cfg_.enabled && cfg_.decode_gap_ms > 0.0 && all_cached; }
    bool partial_writing_active(bool all_cached, bool is_dense) const {
        return !all_cached && !is_dense && cfg_.partial_writing_chunk > 0;
    }
    const PrefillSliceConfig& config() const { return cfg_; }
    double ewma_chunk_ms() const { return ewma_chunk_ms_; }
    int64_t current_chunk() const { return cur_chunk_; }

    // Number of engine.read() calls per piece while decoding on a partial-cache MoE model
    // (opt-in STRATA_POLY_PARTIAL_WRITING_CHUNK). Values > prompt_batch (e.g. 2048/4096 for
    // --prompt-batch 1024) yield >= 2 calls so Engine::read() enters layer-major mode instead of
    // re-streaming cold routed experts per 512-token slice; values <= prompt_batch yield 1 call
    // and enlarge the single eval() slice up to prompt_batch.
    int64_t partial_piece_calls(int64_t max_rows, int default_piece_calls, int64_t max_read = 0) const {
        if (cfg_.partial_writing_chunk <= 0 || max_rows <= 0) return 1;
        int64_t cap = std::max<int64_t>(1, default_piece_calls);
        if (max_read > 0) {
            cap = std::min<int64_t>(cap, std::max<int64_t>(1, max_read / max_rows));
        }
        const int64_t need = (cfg_.partial_writing_chunk + max_rows - 1) / max_rows;
        return std::min<int64_t>(cap, std::max<int64_t>(1, need));
    }

    // Effective piece_max_tokens when partial_writing_active() is true, bounded by engine.max_read()
    // and partial_piece_calls(...) * max_rows.
    int64_t partial_writing_tokens(int64_t max_rows, int64_t max_read, int default_piece_calls) const {
        if (cfg_.partial_writing_chunk <= 0 || max_rows <= 0) {
            return std::min<int64_t>(max_rows, kLegacyWritingChunk);
        }
        const int64_t calls = partial_piece_calls(max_rows, default_piece_calls, max_read);
        int64_t lim = calls * max_rows;
        if (max_read > 0) lim = std::min<int64_t>(lim, max_read);
        if (lim < 64) return std::max<int64_t>(1, lim);
        return std::min<int64_t>(cfg_.partial_writing_chunk, PrefillSliceConfig::round_down_64(lim));
    }

    // Effective non-adaptive writing chunk when STRATA_POLY_MIXED_BATCH=0.
    // Returns exact legacy min(max_rows, 512) whenever !all_cached, non-Apple10 default, or explicitly 0/512.
    int64_t writing_chunk(int64_t max_rows, bool all_cached, bool prefill_burst = false) const {
        const int64_t legacy = std::min<int64_t>(max_rows, kLegacyWritingChunk);
        if (!all_cached || max_rows < 64) return legacy;
        if (cfg_.batch_prefill_chunk == 0) return legacy;
        if (cfg_.batch_prefill_chunk > 0) {
            return PrefillSliceConfig::clamp_chunk_64(cfg_.batch_prefill_chunk, 64, max_rows);
        }
        if (prefill_burst && cfg_.auto_burst_writing_chunk > 0) {
            return PrefillSliceConfig::clamp_chunk_64(
                std::min<int64_t>(max_rows, cfg_.auto_burst_writing_chunk), 64, max_rows);
        }
        if (cfg_.auto_large_writing_chunk) {
            return std::min<int64_t>(max_rows, kAutoA10WritingChunk);
        }
        return legacy;
    }

    // Next piece_max_tokens for Session::generate().
    // Precedence:
    //   1) !writing: 0 (full kPiece * max_rows solo prefill).
    //   2) MIXED_BATCH=1 && all_cached: adaptive [min_chunk, min(max_rows, max_chunk)] (<= 512),
    //      with optional ultra-long floor ul_min_chunk when ctx_pos >= kUlCtxThreshold (64K).
    //   3) decode_gap_ms > 0 && all_cached: conservative 512 before first sample, then [64, max_rows],
    //      with optional ultra-long floor ul_min_chunk when ctx_pos >= kUlCtxThreshold (64K).
    //   4) Otherwise: writing_chunk(max_rows, all_cached, prefill_burst) (exact min(max_rows, 512) on legacy/!all_cached).
    int64_t next_chunk(int64_t max_rows, bool writing, bool all_cached, bool prefill_burst = false,
                       int64_t ctx_pos = 0) const {
        if (!writing) return 0;
        const bool ul_floor = cfg_.ul_min_chunk > 0 && ctx_pos >= PrefillSliceConfig::kUlCtxThreshold;
        if (gap_active(all_cached) && max_rows >= 64) {
            const int64_t eff_min = ul_floor
                ? PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.ul_min_chunk), 64, max_rows)
                : 64;
            if (samples_ == 0) {
                return PrefillSliceConfig::clamp_chunk_64(
                    std::max(eff_min, std::min<int64_t>(max_rows, kLegacyWritingChunk)), eff_min, max_rows);
            }
            return PrefillSliceConfig::clamp_chunk_64(cur_gap_chunk_, eff_min, max_rows);
        }
        if (!active(all_cached) || max_rows < 64) return writing_chunk(max_rows, all_cached, prefill_burst);
        int64_t eff_max = PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.max_chunk), 64, 512);
        int64_t eff_min = std::min(eff_max, cfg_.min_chunk);
        if (ul_floor) {
            const int64_t ul_min =
                PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.ul_min_chunk), 64, max_rows);
            eff_min = std::max(eff_min, ul_min);
            eff_max = std::max(eff_max, eff_min);
        }
        return PrefillSliceConfig::clamp_chunk_64(cur_chunk_, eff_min, eff_max);
    }

    // Record one completed prefill chunk measurement while decode slots are active.
    // When ul_min_chunk > 0 and ctx_pos >= kUlCtxThreshold, skip updating adaptive short-context state so
    // ultra-long fixed-floor slices do not poison cur_chunk_ / ewma_chunk_ms_ for < 64K tool injections.
    void observe_chunk(int64_t chunk_tokens, double piece_ms, int64_t max_rows, bool all_cached,
                       int64_t ctx_pos = 0) {
        if (cfg_.ul_min_chunk > 0 && ctx_pos >= PrefillSliceConfig::kUlCtxThreshold) return;
        if (gap_active(all_cached) && max_rows >= 64) {
            if (chunk_tokens < 64 || piece_ms <= 0.0 || !std::isfinite(piece_ms)) return;
            // Reject anomalous OS scheduling/swap pauses (>10x target gap).
            if (piece_ms > 10.0 * cfg_.decode_gap_ms) return;

            const double ms_per_tok = piece_ms / static_cast<double>(chunk_tokens);
            if (samples_ == 0) {
                ewma_chunk_ms_ = piece_ms;
                ewma_ms_per_tok_ = ms_per_tok;
            } else {
                const double alpha = piece_ms > cfg_.decode_gap_ms ? 0.5 : 0.25;
                ewma_chunk_ms_ = alpha * piece_ms + (1.0 - alpha) * ewma_chunk_ms_;
                ewma_ms_per_tok_ = alpha * ms_per_tok + (1.0 - alpha) * ewma_ms_per_tok_;
            }
            ++samples_;

            int64_t next = PrefillSliceConfig::clamp_chunk_64(cur_gap_chunk_, 64, max_rows);
            const bool hit_weight_floor =
                has_prev_ && prev_ms_ > cfg_.decode_gap_ms && prev_tokens_ > chunk_tokens &&
                ((prev_ms_ - piece_ms) / prev_ms_) < 0.15;
            if ((!hit_weight_floor || piece_ms <= cfg_.decode_gap_ms) && ewma_ms_per_tok_ > 0.0) {
                const double raw_est = std::floor(cfg_.decode_gap_ms / ewma_ms_per_tok_);
                const int64_t est = std::isfinite(raw_est)
                    ? PrefillSliceConfig::round_down_64(
                          static_cast<int64_t>(std::min<double>(raw_est, static_cast<double>(max_rows))))
                    : max_rows;
                next = PrefillSliceConfig::clamp_chunk_64(est, 64, max_rows);
            }

            prev_tokens_ = chunk_tokens;
            prev_ms_ = piece_ms;
            has_prev_ = true;
            cur_gap_chunk_ = next;
            return;
        }
        if (!active(all_cached) || max_rows < 64) return;
        const int64_t eff_max = PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.max_chunk), 64, 512);
        const int64_t eff_min = std::min(eff_max, cfg_.min_chunk);
        if (chunk_tokens < eff_min || piece_ms <= 0.0 || !std::isfinite(piece_ms)) return;
        // Reject anomalous OS scheduling/swap pauses (>10x target) so one hiccup does not pin chunk to minimum.
        if (piece_ms > 10.0 * cfg_.target_slice_ms) return;

        const double ms_per_tok = piece_ms / static_cast<double>(chunk_tokens);
        if (samples_ == 0) {
            ewma_chunk_ms_ = piece_ms;
            ewma_ms_per_tok_ = ms_per_tok;
        } else {
            // Fast response on latency spikes (alpha=0.5), smoother on normal/fast samples (alpha=0.25).
            const double alpha = piece_ms > cfg_.target_slice_ms ? 0.5 : 0.25;
            ewma_chunk_ms_ = alpha * piece_ms + (1.0 - alpha) * ewma_chunk_ms_;
            ewma_ms_per_tok_ = alpha * ms_per_tok + (1.0 - alpha) * ewma_ms_per_tok_;
        }
        ++samples_;

        int64_t next = PrefillSliceConfig::clamp_chunk_64(cur_chunk_, eff_min, eff_max);
        if (piece_ms > cfg_.target_slice_ms) {
            // Weight-bandwidth floor guard: if shrinking by >=64 already gave <15% latency improvement,
            // further shrinking destroys prefill throughput without meaningfully reducing decode jitter.
            const bool hit_weight_floor =
                has_prev_ && prev_ms_ > cfg_.target_slice_ms && prev_tokens_ > chunk_tokens &&
                ((prev_ms_ - piece_ms) / prev_ms_) < 0.15;
            if (!hit_weight_floor && next > eff_min) {
                const int64_t est = ewma_ms_per_tok_ > 0.0
                    ? PrefillSliceConfig::round_down_64(
                          static_cast<int64_t>(std::floor(cfg_.target_slice_ms / ewma_ms_per_tok_)))
                    : eff_min;
                const int64_t step_down = std::min<int64_t>(next - 64, std::max<int64_t>(eff_min, est));
                next = PrefillSliceConfig::clamp_chunk_64(step_down, eff_min, eff_max);
            }
        } else if (ewma_chunk_ms_ < 0.75 * cfg_.target_slice_ms && piece_ms < 0.80 * cfg_.target_slice_ms) {
            if (next < eff_max) {
                next = PrefillSliceConfig::clamp_chunk_64(next + 64, eff_min, eff_max);
            }
        }

        prev_tokens_ = chunk_tokens;
        prev_ms_ = piece_ms;
        has_prev_ = true;
        cur_chunk_ = next;
    }

    // Decode burst budget inside between().
    // When !active(all_cached) and writing_chunk > 512 (with all_cached), caps decode burst at
    // batch_decode_cap_ms (default 40 ms) so large concurrent prefill chunks are not stretched by 0.5 * piece_ms.
    double decode_budget_ms(double piece_ms, bool all_cached, int64_t writing_chunk = 0) const {
        if (gap_active(all_cached)) {
            return cfg_.batch_decode_cap_ms > 0.0
                       ? std::min(cfg_.decode_share * piece_ms, cfg_.batch_decode_cap_ms)
                       : (cfg_.decode_share * piece_ms);
        }
        if (!active(all_cached)) {
            if (all_cached && writing_chunk > kLegacyWritingChunk) {
                return std::min(0.5 * piece_ms, cfg_.batch_decode_cap_ms);
            }
            return 0.5 * piece_ms;
        }
        return std::min(cfg_.decode_share * piece_ms, cfg_.target_slice_ms);
    }

    // Whether between() should run another decode step() before returning to prefill.
    // When active, gap_active, OR writing_chunk > 512 (with all_cached), guarantees >=1 decode step per
    // prefill chunk boundary so active decode slots never starve, and predicts whether another step
    // would overshoot the budget using 0.5 * last_step_ms.
    bool decode_burst_continue(int steps_done, double elapsed_ms, double piece_ms, bool all_cached,
                               int64_t writing_chunk = 0, double last_step_ms = 0.0) const {
        const double pad = (last_step_ms > 0.0 && std::isfinite(last_step_ms)) ? 0.5 * last_step_ms : 0.0;
        if (gap_active(all_cached)) {
            if (steps_done == 0) return true;
            return elapsed_ms + pad < decode_budget_ms(piece_ms, all_cached, writing_chunk);
        }
        if (!active(all_cached)) {
            if (all_cached && writing_chunk > kLegacyWritingChunk) {
                if (steps_done == 0) return true;
                return elapsed_ms + pad < decode_budget_ms(piece_ms, all_cached, writing_chunk);
            }
            return elapsed_ms < 0.5 * piece_ms;
        }
        if (steps_done == 0) return true;
        return elapsed_ms + pad < decode_budget_ms(piece_ms, all_cached);
    }

    bool ul_drain_enabled() const noexcept { return cfg_.ul_drain.enabled; }
    const UlPrefillDrainConfig& ul_drain_config() const noexcept { return cfg_.ul_drain; }

    bool should_drain_before_ul_prefill(bool writing, bool all_cached, int64_t incoming_prompt_tokens,
                                        int64_t incoming_unread_tokens, bool has_short_waiter,
                                        bool is_bg) const noexcept {
        return strata::poly::should_drain_before_ul_prefill(
            cfg_.ul_drain, writing, all_cached, incoming_prompt_tokens, incoming_unread_tokens,
            has_short_waiter, is_bg);
    }

    bool ul_drain_active_between(bool all_cached, int64_t total_prompt_tokens, int64_t remaining_unread_tokens,
                                 double piece_ms, bool has_short_waiter, bool is_bg,
                                 double req_drain_ms_used = 0.0, int req_drain_steps_used = 0) const noexcept {
        return ul_prefill_drain_between_active(
            cfg_.ul_drain, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
            has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used);
    }

    bool ul_drain_extends_between(double piece_ms, bool all_cached, int64_t writing_chunk,
                                  int64_t total_prompt_tokens, int64_t remaining_unread_tokens,
                                  bool has_short_waiter, bool is_bg,
                                  double req_drain_ms_used = 0.0, int req_drain_steps_used = 0) const noexcept {
        const double base = decode_budget_ms(piece_ms, all_cached, writing_chunk);
        return ul_prefill_drain_between_extends(
            cfg_.ul_drain, base, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
            has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used);
    }

    double decode_budget_ms_between(double piece_ms, bool all_cached, int64_t writing_chunk,
                                    int64_t total_prompt_tokens, int64_t remaining_unread_tokens,
                                    bool has_short_waiter, bool is_bg,
                                    double req_drain_ms_used = 0.0, int req_drain_steps_used = 0) const noexcept {
        const double base = decode_budget_ms(piece_ms, all_cached, writing_chunk);
        return effective_between_decode_budget_ms(
            cfg_.ul_drain, base, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
            has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used);
    }

    bool decode_burst_continue_between(int steps_done, double elapsed_ms, double piece_ms, bool all_cached,
                                       int64_t writing_chunk, double last_step_ms,
                                       int64_t total_prompt_tokens, int64_t remaining_unread_tokens,
                                       bool has_short_waiter, bool is_bg,
                                       double req_drain_ms_used = 0.0, int req_drain_steps_used = 0) const noexcept {
        const double base = decode_budget_ms(piece_ms, all_cached, writing_chunk);
        if (ul_prefill_drain_between_extends(
                cfg_.ul_drain, base, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
                has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used)) {
            const double budget = effective_between_decode_budget_ms(
                cfg_.ul_drain, base, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
                has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used);
            return drain_continue(cfg_.ul_drain, steps_done, elapsed_ms, budget, last_step_ms, req_drain_steps_used);
        }
        return decode_burst_continue(steps_done, elapsed_ms, piece_ms, all_cached, writing_chunk, last_step_ms);
    }

    bool interleave_fair_enabled() const noexcept { return cfg_.interleave_fair; }
    bool bg_slice_active(bool is_bg) const noexcept { return is_bg && cfg_.bg_prefill_chunk > 0; }
    int64_t bg_chunk_tokens(int64_t max_rows) const noexcept {
        if (cfg_.bg_prefill_chunk <= 0 || max_rows <= 0) return 0;
        return PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.bg_prefill_chunk), 64, max_rows);
    }

    // Whether a no_preempt prefill request may keep skipping between-piece decode preemption.
    // Default (interleave_fair=false): legacy 4096-token cap only.
    // Opt-in (interleave_fair=true): also enforces fair_no_preempt_max_ms wall-clock prefill cap
    // (default 150 ms; 0 disables the no_preempt bypass while decoding slots wait; fail-closed on non-finite).
    bool allow_no_preempt_piece(bool req_no_preempt, int64_t done_unread,
                                double elapsed_no_preempt_ms) const noexcept {
        if (!cfg_.interleave_fair) {
            return req_no_preempt && done_unread < kFairNoPreemptMaxToks;
        }
        return req_no_preempt && cfg_.fair_no_preempt_max_ms > 0.0 && done_unread < kFairNoPreemptMaxToks &&
               std::isfinite(elapsed_no_preempt_ms) && elapsed_no_preempt_ms < cfg_.fair_no_preempt_max_ms;
    }

    // Whether between() should run decode steps for active slots on this chunk boundary.
    bool should_run_between_decode(bool req_no_preempt, int64_t done_total,
                                   double elapsed_no_preempt_ms) const noexcept {
        return !allow_no_preempt_piece(req_no_preempt, done_total, elapsed_no_preempt_ms);
    }

    // Max tokens per prefill piece while a no_preempt request is active alongside decoding slots.
    // Default (interleave_fair=false): legacy 4096 - done_unread in one span.
    // Opt-in (interleave_fair=true): slice at <= min(max_rows, 512) so between() checks the
    // wall-clock budget mid-prompt rather than after up to 4096 tokens finish. When a tighter
    // positive fair_no_preempt_max_ms (< 150 ms) is combined with MIXED_BATCH=1 (all_cached),
    // further cap by cur_chunk_ so the first piece does not immediately exceed the tighter budget.
    int64_t no_preempt_piece_tokens(int64_t done_unread, int64_t max_rows,
                                    bool all_cached = false) const noexcept {
        const int64_t rem = std::max<int64_t>(0, kFairNoPreemptMaxToks - done_unread);
        if (!cfg_.interleave_fair) return rem;
        if (cfg_.fair_no_preempt_max_ms <= 0.0) return 0;
        int64_t cap = std::min<int64_t>(std::max<int64_t>(1, max_rows), kLegacyWritingChunk);
        if (active(all_cached) && cfg_.fair_no_preempt_max_ms < kFairNoPreemptMaxMs && max_rows >= 64) {
            const int64_t eff_max = PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.max_chunk), 64, 512);
            const int64_t eff_min = std::min(eff_max, cfg_.min_chunk);
            cap = std::min<int64_t>(cap, PrefillSliceConfig::clamp_chunk_64(cur_chunk_, eff_min, eff_max));
        }
        return std::min<int64_t>(rem, cap);
    }

    // Effective BCO follower row budget during active mixed prefill+decode.
    // Default (fair_no_preempt_max_ms >= kFairNoPreemptMaxMs or !interleave_fair) or when no
    // slot is actively decoding (!is_writing): returns base_budget unchanged (byte-identical).
    // When STRATA_POLY_FAIR_NO_PREEMPT_MS is tightened below 150 ms and decoders are active
    // outside a no_preempt grace window, cap BCO coalescing to first_most so queued short
    // prompts cannot bundle up to engine.max_read() tokens into one un-preemptible read().
    int64_t bco_row_budget(int64_t base_budget, int64_t first_most,
                           bool is_writing, bool piece_is_no_preempt) const noexcept {
        if (!cfg_.interleave_fair || cfg_.fair_no_preempt_max_ms >= kFairNoPreemptMaxMs) {
            return base_budget;
        }
        if (!is_writing || piece_is_no_preempt || first_most <= 0) {
            return base_budget;
        }
        return std::min<int64_t>(base_budget, first_most);
    }

    // Whether between() should execute one guaranteed decode step before honoring BYIELD so active
    // decode slots do not stall across repeated prefill yields.
    bool need_step_before_byield(bool is_writing, double piece_ms) const noexcept {
        if (!cfg_.interleave_fair) return false;
        return is_writing && std::isfinite(piece_ms) && piece_ms >= kFairWorkThresholdMs;
    }

    // Whether the main loop should execute one guaranteed decode step before popping the next queued
    // command or waiting co_due after heavy non-ahead BGEN work.
    bool need_step_before_next_cmd(bool is_writing, bool prev_bgen_had_heavy_work) const noexcept {
        if (!cfg_.interleave_fair) return false;
        return is_writing && prev_bgen_had_heavy_work;
    }

    // Classifies whether a completed BGEN performed heavy work while active decode slots waited.
    // BCOK pre-read follower handoffs (ahead=true) are always exempt so wave coalescing stays zero-delay.
    bool is_heavy_bgen_work(bool ahead, double bgen_gpu_ms) const noexcept {
        return cfg_.interleave_fair && !ahead && std::isfinite(bgen_gpu_ms) &&
               bgen_gpu_ms >= kFairWorkThresholdMs;
    }

    int64_t byield_min_remaining(int64_t piece_lim, bool all_cached) const {
        return (active(all_cached) || gap_active(all_cached)) ? std::max<int64_t>(piece_lim, 128) : piece_lim;
    }

private:
    PrefillSliceConfig cfg_;
    int64_t cur_chunk_ = 128;
    int64_t cur_gap_chunk_ = 512;
    double ewma_chunk_ms_ = 0.0;
    double ewma_ms_per_tok_ = 0.0;
    int64_t prev_tokens_ = 0;
    double prev_ms_ = 0.0;
    bool has_prev_ = false;
    uint64_t samples_ = 0;
};

// Effective remaining-token threshold for honoring BYIELD inside between().
// When dense solo full-piece prefill is active (`is_dense && has_batch_slots && piece_max_tokens == 0`),
// piece_lim would otherwise equal `max_rows` (e.g. 4096) and silently drop BYIELD for remaining tokens
// in [512, max_rows - 1]. Clamp the BYIELD base threshold to `min(piece_lim, 512)` (matching server.py's
// YIELD_MIN_REMAINING_TOKENS = 512) so BYIELD yields cleanly whenever >= 512 tokens remain.
inline int64_t batch_byield_min_remaining(const PrefillSliceController& ctrl, int64_t piece_max_tokens,
                                          int64_t max_rows, bool is_dense, bool has_batch_slots,
                                          bool all_cached) noexcept {
    const int64_t piece_lim = piece_max_tokens > 0 ? piece_max_tokens : max_rows;
    const int64_t base_lim = (is_dense && has_batch_slots && piece_max_tokens == 0)
                                 ? std::min<int64_t>(piece_lim, kBatchDenseSoloPieceMax)
                                 : piece_lim;
    return ctrl.byield_min_remaining(base_lim, all_cached);
}

inline void format_prefill_chunk_trace_head(char* buf, size_t buf_sz, const PrefillSliceController& ctrl,
                                            int64_t at, int64_t total, int64_t dtok, int64_t resume,
                                            int64_t piece_max_tokens) noexcept {
    if (ctrl.enabled()) {
        std::snprintf(buf, buf_sz,
                      "\"tokens_done\":%lld,\"tokens_total\":%lld,\"chunk_tokens\":%lld,\"reused\":%lld,"
                      "\"slice_chunk\":%lld,\"slice_target_ms\":%.1f,\"slice_ewma_ms\":%.2f",
                      (long long) at, (long long) total, (long long) dtok, (long long) resume,
                      (long long) piece_max_tokens, ctrl.config().target_slice_ms, ctrl.ewma_chunk_ms());
    } else if (ctrl.config().decode_gap_ms > 0.0) {
        std::snprintf(buf, buf_sz,
                      "\"tokens_done\":%lld,\"tokens_total\":%lld,\"chunk_tokens\":%lld,\"reused\":%lld,"
                      "\"slice_chunk\":%lld,\"decode_gap_ms\":%.1f,\"slice_ewma_ms\":%.2f",
                      (long long) at, (long long) total, (long long) dtok, (long long) resume,
                      (long long) piece_max_tokens, ctrl.config().decode_gap_ms, ctrl.ewma_chunk_ms());
    } else {
        std::snprintf(buf, buf_sz,
                      "\"tokens_done\":%lld,\"tokens_total\":%lld,\"chunk_tokens\":%lld,\"reused\":%lld",
                      (long long) at, (long long) total, (long long) dtok, (long long) resume);
    }
}

struct PrefillPieceDecision {
    int piece_calls = 1;
    int64_t piece_max_tokens = 0;
    bool piece_was_no_preempt = false;
};

/// Max total prompt rows read whole during a multi-short-prompt arrival burst before replies start (Basalt #5436).
constexpr int64_t kPromptBurstMax = 65536;

/// Minimal per-slot view for prompt_burst_whole().
struct PromptBurstSlotView {
    bool active = false;
    int64_t produced = 0;
    int64_t windows = 0;
};

/// True when `unread_rows` short prompt rows should read whole instead of slicing alongside fresh slots that
/// have only just been admitted (`produced <= 1 && windows == 0`). A slot that has started replying
/// (`windows > 0` or `produced > 1`) is never held back, and cumulative burst rows stay <= kPromptBurstMax.
inline bool prompt_burst_whole(const PromptBurstSlotView* slots, size_t n_slots, int64_t unread_rows,
                               int64_t held_rows, int64_t burst_rows) noexcept {
    if (!slots || n_slots == 0) return false;
    if (burst_rows <= 0 || unread_rows <= 0 || unread_rows >= burst_rows) return false;
    if (held_rows < 0 || held_rows > kPromptBurstMax || unread_rows > kPromptBurstMax - held_rows) return false;
    bool fresh = false;
    for (size_t i = 0; i < n_slots; ++i) {
        if (!slots[i].active) continue;
        if (slots[i].produced > 1 || slots[i].windows > 0) return false;
        fresh = true;
    }
    return fresh;
}

/// Idempotent per-request burst tracker for main.cpp (keeps burst accounting out of main.cpp).
struct PromptBurstTracker {
    int64_t held_rows = 0;
    int64_t req_debited = 0;
    bool piece_whole = false;

    void on_decode_step() noexcept { held_rows = 0; req_debited = 0; }
    void begin_request() noexcept { req_debited = 0; }

    template <class SlotRange>
    bool evaluate(const SlotRange& slots, bool is_writing, bool cached, bool is_bg, bool is_dense,
                  int64_t done_unread, int64_t ids_n, int64_t ctx_pos, int64_t max_rows) noexcept {
        if (!is_writing) {
            held_rows = 0;
            req_debited = 0;
            piece_whole = false;
            return false;
        }
        if (!cached || is_bg || is_dense || slots.empty() || done_unread != 0 || ids_n <= ctx_pos) {
            if (done_unread == 0 && req_debited > 0) {
                held_rows = std::max<int64_t>(0, held_rows - req_debited);
                req_debited = 0;
            }
            piece_whole = false;
            return false;
        }
        const int64_t base_held = std::max<int64_t>(0, held_rows - req_debited);
        const int64_t unread = std::max<int64_t>(0, ids_n - ctx_pos);
        const int64_t burst_rows = std::min<int64_t>(int64_t(8192), 2 * std::max<int64_t>(1, max_rows));
        if (burst_rows <= 0 || unread <= 0 || unread >= burst_rows ||
            base_held > kPromptBurstMax || unread > kPromptBurstMax - base_held) {
            req_debited = 0;
            held_rows = base_held;
            piece_whole = false;
            return false;
        }
        bool fresh = false;
        for (const auto& sl : slots) {
            if (!sl.active) continue;
            if (sl.produced > 1 || sl.windows > 0) {
                req_debited = 0;
                held_rows = base_held;
                piece_whole = false;
                return false;
            }
            fresh = true;
        }
        req_debited = fresh ? unread : 0;
        held_rows = base_held + req_debited;
        piece_whole = fresh;
        return fresh;
    }
};

struct PrefillPieceInput {
    bool is_writing = false;
    bool req_is_bg = false;
    bool req_no_preempt = false;
    int64_t done_unread = 0;
    double req_no_preempt_ms = 0.0;
    bool cached = false;
    bool is_dense = false;
    int64_t max_rows = 0;
    int64_t max_read = 0;
    int default_piece_calls = 8;
    bool prefill_burst = false;
    int64_t ctx_pos = 0;
    bool has_batch_slots = false;
    int sequences = 1;
    int active_writers = 0;
    int queued_waiters = 0;
    bool metal_fp16_slice_gemm = false;
    bool allow_dense_solo_full_piece = false;
    bool prompt_burst_whole = false;
};

inline PrefillPieceDecision compute_prefill_piece(const PrefillSliceController& ctrl,
                                                  const PrefillPieceInput& in) noexcept {
    PrefillPieceDecision out{};
    const bool bg_slice = ctrl.bg_slice_active(in.req_is_bg);
    const bool burst_whole = !bg_slice && in.is_writing && in.prompt_burst_whole;
    const bool allow_no_preempt =
        !bg_slice && !burst_whole && ctrl.allow_no_preempt_piece(in.req_no_preempt, in.done_unread, in.req_no_preempt_ms);
    out.piece_was_no_preempt = in.is_writing && allow_no_preempt;
    const bool preempt_writing = in.is_writing && !allow_no_preempt && !burst_whole;
    const bool partial_writing = preempt_writing && ctrl.partial_writing_active(in.cached, in.is_dense);
    out.piece_calls = bg_slice
                          ? 1
                          : (partial_writing
                                 ? static_cast<int>(ctrl.partial_piece_calls(in.max_rows, in.default_piece_calls,
                                                                             in.max_read))
                                 : ((preempt_writing || in.is_dense ||
                                     (out.piece_was_no_preempt && ctrl.interleave_fair_enabled()))
                                        ? 1
                                        : in.default_piece_calls));
    int64_t pmax = out.piece_was_no_preempt
                       ? ctrl.no_preempt_piece_tokens(in.done_unread, in.max_rows, in.cached)
                       : (partial_writing
                              ? ctrl.partial_writing_tokens(in.max_rows, in.max_read, in.default_piece_calls)
                              : ctrl.next_chunk(in.max_rows, preempt_writing, in.cached, in.prefill_burst, in.ctx_pos));
    if (bg_slice) {
        const int64_t bg_cap = ctrl.bg_chunk_tokens(in.max_rows);
        if (bg_cap > 0) pmax = (pmax > 0) ? std::min(pmax, bg_cap) : bg_cap;
    } else if (!preempt_writing && !out.piece_was_no_preempt && in.is_dense && in.has_batch_slots && pmax == 0 &&
               in.metal_fp16_slice_gemm) {
        pmax = std::min<int64_t>(in.max_rows, int64_t(4096));
    } else {
        pmax = batch_dense_solo_piece_max(
            pmax, preempt_writing, out.piece_was_no_preempt, in.is_dense,
            in.has_batch_slots ? in.sequences : 1, in.max_rows,
            in.active_writers, in.queued_waiters, in.allow_dense_solo_full_piece);
    }
    out.piece_max_tokens = pmax;
    return out;
}

}  // namespace strata::poly
