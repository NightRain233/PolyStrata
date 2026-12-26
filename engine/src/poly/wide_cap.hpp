// src/poly/wide_cap.hpp - --partial-window: a wider window on a Mac whose experts do not all fit in its memory, and the
// cap that keeps the draft block's guesses at one a round until they have earned more.
//
// On Metal, when some experts stay outside the cache, Engine::metal_auto_window() makes the window two tokens
// (one guess).  A window holds snapshots of the recurrent state for its guesses (kSnapPlaces), about 63 MiB each
// for Qwen4 35B-A3B in f32, and a guess whose experts are outside the cache costs CPU time.  With --partial-window
// N (3 to 8) that start takes a window of N instead.  A model whose layers leave the state after any of a window's
// tokens (Engine::snaps_spread()) holds kSnapPlaces snapshots for any window of four or more, so 8 costs what 4
// does; any other model is held to kSnapPlaces + 1 tokens.  A lookup (a repeat of the conversation) may then fill
// the whole window; the draft block's guesses go through WideCap below.
//
// WideCap.  The policy (DraftPolicy, Guesses) already picks each round's window from measured times and hits, so
// cold experts are in its costs.  WideCap is only a guard over the draft block's guesses: every answer starts at
// two tokens, as with the auto window, and the cap rises one token after kRaise rounds in a row in which the
// block sent all the cap allows and every guess was right.  It falls back to two when the wide rounds' hits drop
// (their mean share right below kAccFloor) or when two wide rounds in a row ran far more experts on the CPU per row
// than the two-token rounds do (kSpike times their mean, plus kSpikeAdd).  A fall waits kHold0 rounds before the next
// rise, twice as long after each fall up to kHoldMax, and kHold0 again after kCalm rounds past the hold without
// a fall.  Lookup
// windows and rounds of one token teach it nothing.  Nothing here knows the model or the engine.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

constexpr int kPartialWindowMax = 8;                        ///< --partial-window: 0 (off) or 2 to this
inline constexpr int kApple9PartialAutoWindowSafeMax = 4;   ///< safe partial-cache auto-window upper bound on Apple9

/// Parse STRATA_METAL_PARTIAL_AUTO_WINDOW:
/// - nullptr, empty, non-digit characters (including spaces or signs), or value < 2 -> 0 (Default-OFF, legacy cap 2)
/// - integer >= 2 -> clamped to [2, kPartialWindowMax]
inline int parse_metal_partial_auto_window_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    int val = 0;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        const int d = static_cast<int>(*p - '0');
        if (val > kPartialWindowMax) continue;
        val = val * 10 + d;
        if (val > kPartialWindowMax) val = kPartialWindowMax + 1;
    }
    if (val < 2) return 0;
    return val > kPartialWindowMax ? kPartialWindowMax : val;
}

/// Resolve the effective STRATA_METAL_PARTIAL_AUTO_WINDOW cap from the parsed env value,
/// wide-partial allowance (Apple10 High-RAM base tier under autotune), and partial-cache state.
/// - env_cap < 2 -> 2 (legacy default)
/// - clamped to [2, kPartialWindowMax]
/// - when !allow_wide_partial in partial-cache streaming, further capped to kApple9PartialAutoWindowSafeMax (4)
///   while leaving Apple10 High-RAM and all-cached regimes unclamped up to kPartialWindowMax.
inline int resolve_metal_partial_auto_window_cap(int env_cap, bool allow_wide_partial, bool partial_cache) noexcept {
    if (env_cap < 2) return 2;
    int cap = std::clamp(env_cap, 2, kPartialWindowMax);
    if (!allow_wide_partial && partial_cache && cap > kApple9PartialAutoWindowSafeMax) {
        cap = kApple9PartialAutoWindowSafeMax;
    }
    return cap;
}

/// Partial-cache Metal auto-window cap applied when --window is omitted and STRATA_AUTO_WINDOW is enabled.
/// Default partial_cap = 2 matches legacy behavior; opt-in STRATA_METAL_PARTIAL_AUTO_WINDOW widens the cap up to
/// kPartialWindowMax without ever exceeding default_window.
inline int metal_auto_window_cap(int default_window, bool has_recurrent, bool partial_cache, bool auto_enabled,
                                 int partial_cap = 2) noexcept {
    const int cap = std::clamp(partial_cap, 2, kPartialWindowMax);
    return (auto_enabled && has_recurrent && partial_cache && default_window > cap) ? cap : default_window;
}

/// The window a start takes with --partial-window `asked` (0: off) where Engine::metal_auto_window() took `auto_w`
/// in place of the model's own `default_w`.  `spread`: Engine::snaps_spread(); a model without it is held to
/// `snap_places + 1` tokens, so that its snapshots are never more than `snap_places`.  Returns `auto_w` unchanged
/// when the flag is off or the auto rule did not narrow the window.
inline int partial_window(int default_w, int auto_w, bool spread, int asked, int snap_places) {
    if (asked <= 2 || auto_w >= default_w) return auto_w;
    int w = std::min(default_w, asked);
    if (!spread) w = std::min(w, snap_places + 1);
    return std::max(w, auto_w);
}

/// Maximum AIMD / Omni-Tree burst verification window for a single-card Engine.
/// Non-RO burst_window() / burst_keep() copies `rec_n` FP32 recurrent-state floats into `snap_`, so it requires
/// `snap_available && snap_alloc_bytes >= rec_n * sizeof(float)`.  Under `--snap-dtype fp16` / `bf16` with one
/// snapshot slot, `snap_alloc_bytes` is only ~`rec_n * 2`, so non-RO burst must stay disabled; when read-only
/// verify is active without a draft block (`!has_draft && ro_max_rows >= 2`), RO burst may still run up to
/// `min(base_cap, ro_max_rows, stage_rows - 1)` (strictly `< stage_rows`, matching `use_ro_burst`).
inline int burst_window_cap(int opt_window, int rows, bool all_cached, size_t rec_n, bool snap_available,
                            size_t snap_alloc_bytes, bool has_draft, int ro_max_rows, int stage_rows = 32) {
    // Keep partial-VRAM cards at <= 15 so burst verify never triggers staged MoE or cache eviction.
    const int base_cap = std::min(all_cached ? 64 : 15, rows);
    const bool snap_fits_f32 =
        rec_n == 0 || (snap_available && rec_n <= SIZE_MAX / sizeof(float) && snap_alloc_bytes >= rec_n * sizeof(float));
    if (snap_fits_f32) return std::max(opt_window, base_cap);
    if (!has_draft && ro_max_rows >= 2 && stage_rows > 1) {
        const int ro_lim = std::min({base_cap, ro_max_rows, stage_rows - 1});
        return std::max(opt_window, ro_lim);
    }
    return opt_window;
}

/// Captured RO-burst verify graph row cap (16 when opt-in Apple10 wide-M verify is enabled, 15 default).
inline int ro_burst_graph_cap(bool widem_verify) noexcept {
    return widem_verify ? 16 : 15;
}

/// Minimum `wlogits_rows_` floor for opt-in Apple10 wide-M verify (0 when disabled -> 0 extra VRAM).
inline int widem_verify_logit_rows(bool widem_verify, int rows) noexcept {
    if (!widem_verify || rows <= 0) return 0;
    return std::min(rows, 16);
}

/// LM head slice cap inside Engine::burst_window():
///   default OFF: max(1, min({wlogits_rows, opt_window, 8}))
///   opt-in ON (with wlogits_rows >= 16): max(1, min(wlogits_rows, 16)) so M=9..16 runs in one LM head pass.
inline int burst_window_slice_cap(int wlogits_rows, int opt_window, bool widem_verify,
                                  bool use_picks = false, int d_picks_rows = 0) noexcept {
    if (widem_verify && wlogits_rows >= 16) {
        int cap = std::min(wlogits_rows, 16);
        if (use_picks && d_picks_rows > 0) cap = std::min(cap, d_picks_rows);
        return std::max(1, cap);
    }
    return std::max(1, std::min({wlogits_rows, opt_window, 8}));
}

/// Clamp a candidate burst verification window against the engine's LIVE max_burst_window() and context/token room.
/// Returns 0 when live burst capacity no longer exceeds the ordinary decode window `most`, so callers fall back
/// to normal window/tree decode instead of throwing "burst_window: t out of range" (#719).
inline int clamp_burst_want(int most, int aimd_win, int live_max_burst, int64_t ctx_room, int64_t tok_room,
                            int64_t proposed_cap = std::numeric_limits<int64_t>::max()) noexcept {
    if (most < 1 || aimd_win <= most || live_max_burst <= most) return 0;
    const int64_t cap =
        std::min<int64_t>({(int64_t) aimd_win, (int64_t) live_max_burst, proposed_cap, ctx_room, tok_room});
    return cap > (int64_t) most ? (int) cap : 0;
}
class WideCap {
public:
    static constexpr int kLo = 2;              ///< the cap an answer starts at: the auto window's two tokens
    static constexpr int kRaise = 8;           ///< full rounds in a row at the cap that raise it by one
    static constexpr int kHold0 = 16;          ///< rounds after a fall before the next rise
    static constexpr int kHoldMax = 256;       ///< ... doubled after each fall up to this
    static constexpr int kCalm = 256;          ///< rounds past a hold without a fall that bring it back to kHold0
    static constexpr double kAccFloor = 0.5;   ///< the wide rounds' mean share of right guesses below which it falls
    static constexpr double kAccKeep = 0.875;  ///< that mean's weight of the rounds before
    static constexpr double kSpike = 2.0;      ///< CPU experts per row against the two-token rounds' mean ...
#if defined(STRATA_GPU_METAL)
    static constexpr double kSpikeAdd = 4.0;   ///< ... times kSpike plus this: a cold spike (Metal)
#else
    static constexpr double kSpikeAdd = 1.0;   ///< ... times kSpike plus this: a cold spike
#endif
    static constexpr double kBaseKeep = 0.9;   ///< the two-token rounds' mean's weight of the rounds before

    /// `hi`: the widest the block's guesses may go (window tokens); a cap is kept only above kLo.
    explicit WideCap(int hi = 0) : hi_(hi) {}

    bool active() const { return hi_ > kLo; }
    int hi() const { return hi_; }
    /// The window tokens the block's guesses may fill this round (kLo..hi()).
    int cap() const { return cap_; }
    long long backoffs() const { return backoffs_; }
    int hold() const { return hold_; }
    int streak() const { return streak_; }
    double acceptance() const { return acc_; }
    double base_cold() const { return base_; }

    /// An answer begins: the cap is kLo again; cross-request hold decays and caps to kHold0 so one noisy
    /// turn cannot permanently stall subsequent requests.
    void start() {
        cap_ = kLo;
        streak_ = 0;
        spikes_ = 0;
        hold_ = std::min(hold_ / 2, kHold0);
        next_hold_ = kHold0;
    }

    /// A round is over.  `lookup`: its guesses came from a repeat.  `t`: its window's tokens.  `sent`: the block's
    /// guesses in it (t - 1 unless lookup).  `right`: of them, the ones that were right.  `cold`: experts the CPU ran
    /// in the round (the block's calls and the window), over `rows`: the block's calls plus t.
    void saw(bool lookup, int t, int sent, int right, double cold, int rows) {
        if (!active()) return;
        if (hold_ > 0) --hold_;
        else if (since_ < kCalm && ++since_ >= kCalm) next_hold_ = kHold0;
        if (lookup || t <= 1 || sent <= 0) return;
        right = std::clamp(right, 0, sent);
        const double per_row = rows > 0 ? std::max(0.0, cold) / (double) rows : 0.0;
        if (t <= kLo) base_ = base_ < 0.0 ? per_row : kBaseKeep * base_ + (1.0 - kBaseKeep) * per_row;
        if (right < sent) streak_ = 0;                     // a guess was wrong
        else if (t == cap_ && sent == cap_ - 1) ++streak_; // all the cap allows, all right
        // else: fewer guesses than the cap allows, all right - neither
        if (t > kLo) {
            acc_ = kAccKeep * acc_ + (1.0 - kAccKeep) * ((double) right / (double) sent);
            spikes_ = base_ >= 0.0 && per_row > kSpike * base_ + kSpikeAdd ? spikes_ + 1 : 0;
            if (acc_ < kAccFloor || spikes_ >= 2) {
                fall();
                return;
            }
        }
        if (streak_ >= kRaise && hold_ == 0 && cap_ < hi_) {
            ++cap_;
            streak_ = 0;
        }
    }

private:
    void fall() {
        cap_ = kLo;
        streak_ = 0;
        spikes_ = 0;
        acc_ = 1.0;
        hold_ = next_hold_;
        next_hold_ = std::min(2 * next_hold_, kHoldMax);
        since_ = 0;
        ++backoffs_;
    }

    int hi_ = 0;
    int cap_ = kLo;
    int streak_ = 0;
    int spikes_ = 0;
    int hold_ = 0;
    int next_hold_ = kHold0;
    int since_ = kCalm;          // rounds since the last hold ended, up to kCalm
    double acc_ = 1.0;
    double base_ = -1.0;         // < 0: no two-token round yet
    long long backoffs_ = 0;
};

}  // namespace strata::poly
