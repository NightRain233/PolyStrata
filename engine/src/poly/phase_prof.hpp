#pragma once

#include "poly_env.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_PHASE_PROF_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define STRATA_PHASE_PROF_UNLIKELY(x) (!!(x))
#endif

#if defined(STRATA_GPU_METAL)
namespace strata::gpu::metal {
int prof_level();
}  // namespace strata::gpu::metal
#endif

namespace strata::poly {

enum class ProfPhase : uint8_t {
    Prefill = 0,
    DecodeVerify,
    DecodeKeep,
    Draft,
    KvTransfer,
    AuxOverlap,
    Count
};

enum class ProfQueue : uint8_t {
    Main = 0,
    Aux,
    Transfer,
    Count
};

inline const char* prof_phase_name(ProfPhase p) noexcept {
    switch (p) {
        case ProfPhase::Prefill: return "prefill";
        case ProfPhase::DecodeVerify: return "decode_verify";
        case ProfPhase::DecodeKeep: return "decode_keep";
        case ProfPhase::Draft: return "draft";
        case ProfPhase::KvTransfer: return "kv_transfer";
        case ProfPhase::AuxOverlap: return "aux_overlap";
        case ProfPhase::Count: break;
    }
    return "unknown";
}

inline const char* prof_queue_name(ProfQueue q) noexcept {
    switch (q) {
        case ProfQueue::Main: return "main";
        case ProfQueue::Aux: return "aux";
        case ProfQueue::Transfer: return "transfer";
        case ProfQueue::Count: break;
    }
    return "unknown";
}

struct PhaseCounterSnap {
    uint64_t dispatches = 0;
    uint64_t command_buffers = 0;
    uint64_t blits = 0;
    uint64_t host_syncs = 0;
    uint64_t barriers = 0;
    uint64_t parallel_skipped_barriers = 0;
};

struct PhaseSpan {
    int64_t start_ns = 0;
    int64_t end_ns = 0;
    ProfPhase phase = ProfPhase::Prefill;
    ProfQueue queue = ProfQueue::Main;
    int64_t tokens = 0;
    uint64_t dispatches = 0;
    uint64_t command_buffers = 0;
    uint64_t blits = 0;
    uint64_t host_syncs = 0;
    uint64_t bytes = 0;
    uint64_t flops = 0;
    uint64_t seq_id = 0;
    int32_t async_end_slot = -1;
    int32_t gpu_ev_handle = -1;
    bool gpu_timed = false;
};

struct PhaseBucketStats {
    uint64_t spans = 0;
    int64_t tokens = 0;
    double raw_ms = 0.0;
    double exposed_ms = 0.0;
    double hidden_ms = 0.0;
    double overlap_pct = 0.0;
    uint64_t dispatches = 0;
    uint64_t command_buffers = 0;
    uint64_t blits = 0;
    uint64_t host_syncs = 0;
    uint64_t bytes = 0;
    uint64_t flops = 0;
    double gbps = 0.0;
    double tflops = 0.0;
    double tok_per_s = 0.0;
};

struct PhaseProfTotals {
    uint64_t spans = 0;
    uint64_t overflow_spans = 0;
    uint64_t gpu_timed_spans = 0;
    uint64_t host_wall_spans = 0;
    int64_t tokens = 0;
    double wall_union_ms = 0.0;
    double raw_sum_ms = 0.0;
    double exposed_sum_ms = 0.0;
    double hidden_sum_ms = 0.0;
    uint64_t dispatches = 0;
    uint64_t command_buffers = 0;
    uint64_t blits = 0;
    uint64_t host_syncs = 0;
    uint64_t bytes = 0;
    uint64_t flops = 0;
};

struct PhaseProfReport {
    PhaseProfTotals totals{};
    std::array<PhaseBucketStats, static_cast<size_t>(ProfQueue::Count)> queues{};
    std::array<PhaseBucketStats, static_cast<size_t>(ProfPhase::Count)> phases{};
    uint64_t gpu_timed_spans = 0;
    uint64_t host_wall_spans = 0;
};

struct PhaseGpuEventHooks {
    int32_t (*begin_fn)(void* stream) noexcept = nullptr;
    void (*end_fn)(void* stream, int32_t handle) noexcept = nullptr;
    bool (*resolve_fn)(int32_t handle, int64_t& start_ns, int64_t& end_ns, bool sync) noexcept = nullptr;
    void (*reset_fn)() noexcept = nullptr;
    const char* timing_mode = "host_wall";
};

inline std::mutex& phase_prof_gpu_hooks_mu() noexcept {
    static std::mutex mu;
    return mu;
}

inline PhaseGpuEventHooks& phase_prof_gpu_hooks_storage() noexcept {
    static PhaseGpuEventHooks h{};
    return h;
}

inline std::atomic<bool>& phase_prof_has_gpu_hooks_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void phase_prof_register_gpu_event_hooks(const PhaseGpuEventHooks& hooks) noexcept {
    std::lock_guard<std::mutex> lk(phase_prof_gpu_hooks_mu());
    phase_prof_gpu_hooks_storage() = hooks;
    const bool valid = (hooks.begin_fn != nullptr && hooks.end_fn != nullptr && hooks.resolve_fn != nullptr);
    phase_prof_has_gpu_hooks_flag().store(valid, std::memory_order_release);
}

inline PhaseGpuEventHooks phase_prof_get_gpu_event_hooks() noexcept {
    if (!phase_prof_has_gpu_hooks_flag().load(std::memory_order_acquire)) return {};
    std::lock_guard<std::mutex> lk(phase_prof_gpu_hooks_mu());
    return phase_prof_gpu_hooks_storage();
}

inline const char* phase_prof_gpu_timing_mode() noexcept {
    const PhaseGpuEventHooks h = phase_prof_get_gpu_event_hooks();
    return (h.timing_mode && *h.timing_mode) ? h.timing_mode : "host_wall";
}

namespace phase_prof_detail {

struct TimeInterval {
    int64_t start = 0;
    int64_t end = 0;
};

inline std::vector<TimeInterval> merge_intervals(std::vector<TimeInterval> ivs) {
    std::vector<TimeInterval> merged;
    if (ivs.empty()) return merged;
    std::sort(ivs.begin(), ivs.end(), [](const TimeInterval& a, const TimeInterval& b) {
        return a.start < b.start || (a.start == b.start && a.end < b.end);
    });
    merged.reserve(ivs.size());
    for (const auto& iv : ivs) {
        if (iv.end <= iv.start) continue;
        if (merged.empty() || iv.start > merged.back().end) {
            merged.push_back(iv);
        } else if (iv.end > merged.back().end) {
            merged.back().end = iv.end;
        }
    }
    return merged;
}

inline int64_t interval_total_ns(const std::vector<TimeInterval>& merged) noexcept {
    int64_t total = 0;
    for (const auto& iv : merged) {
        if (iv.end > iv.start) total += (iv.end - iv.start);
    }
    return total;
}

/// Exact overlap length (ns) of `[s, e]` with a sorted, disjoint interval list `merged`.
inline int64_t interval_overlap_with_merged(const std::vector<TimeInterval>& merged,
                                            int64_t s, int64_t e) noexcept {
    if (e <= s || merged.empty()) return 0;
    auto it = std::lower_bound(merged.begin(), merged.end(), s,
                               [](const TimeInterval& iv, int64_t target) { return iv.end <= target; });
    int64_t ov = 0;
    for (; it != merged.end() && it->start < e; ++it) {
        const int64_t lo = std::max(s, it->start);
        const int64_t hi = std::min(e, it->end);
        if (hi > lo) ov += (hi - lo);
    }
    return ov;
}

inline double safe_finite(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

inline void append_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

inline void append_fmt_double(std::string& out, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", safe_finite(v));
    out.append(buf);
}

inline void append_bucket_json(std::string& out, const PhaseBucketStats& b) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"spans\": %llu, \"tokens\": %lld, \"raw_ms\": %.3f, \"exposed_ms\": %.3f, "
                  "\"hidden_ms\": %.3f, \"overlap_pct\": %.3f, \"dispatches\": %llu, "
                  "\"command_buffers\": %llu, \"blits\": %llu, \"host_syncs\": %llu, "
                  "\"bytes\": %llu, \"flops\": %llu, \"gbps\": %.3f, \"tflops\": %.3f, "
                  "\"tok_per_s\": %.3f}",
                  static_cast<unsigned long long>(b.spans),
                  static_cast<long long>(b.tokens),
                  safe_finite(b.raw_ms),
                  safe_finite(b.exposed_ms),
                  safe_finite(b.hidden_ms),
                  safe_finite(b.overlap_pct),
                  static_cast<unsigned long long>(b.dispatches),
                  static_cast<unsigned long long>(b.command_buffers),
                  static_cast<unsigned long long>(b.blits),
                  static_cast<unsigned long long>(b.host_syncs),
                  static_cast<unsigned long long>(b.bytes),
                  static_cast<unsigned long long>(b.flops),
                  safe_finite(b.gbps),
                  safe_finite(b.tflops),
                  safe_finite(b.tok_per_s));
    out.append(buf);
}

inline bool parse_truthy_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    size_t len = std::strlen(raw);
    while (len > 0 && std::isspace(static_cast<unsigned char>(raw[len - 1]))) --len;
    if (len == 0) return false;
    if (len == 1 && raw[0] == '1') return true;
    if (len == 2 &&
        (raw[0] == 'o' || raw[0] == 'O') &&
        (raw[1] == 'n' || raw[1] == 'N')) {
        return true;
    }
    if (len == 4 &&
        (raw[0] == 't' || raw[0] == 'T') &&
        (raw[1] == 'r' || raw[1] == 'R') &&
        (raw[2] == 'u' || raw[2] == 'U') &&
        (raw[3] == 'e' || raw[3] == 'E')) {
        return true;
    }
    return false;
}

inline std::string parse_json_path_env(const char* raw) {
    if (!raw || !*raw) return {};
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    size_t len = std::strlen(raw);
    while (len > 0 && std::isspace(static_cast<unsigned char>(raw[len - 1]))) --len;
    if (len == 0) return {};
    if (len == 1 && raw[0] == '0') return {};
    return std::string(raw, len);
}

inline int64_t steady_clock_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct OverflowAccum {
    uint64_t spans = 0;
    int64_t tokens = 0;
    int64_t raw_ns = 0;
    uint64_t dispatches = 0;
    uint64_t command_buffers = 0;
    uint64_t blits = 0;
    uint64_t host_syncs = 0;
    uint64_t bytes = 0;
    uint64_t flops = 0;
};

struct GraphWorkEntry {
    uint64_t bytes = 0;
    uint64_t flops = 0;
};

}  // namespace phase_prof_detail

class PhaseProfRecorder {
public:
    static constexpr size_t kMaxRecordedSpans = 65536;

    struct AsyncEndSlot {
        std::atomic<int64_t> stamped_ns{0};
        std::atomic<uint64_t>* pending_counter = nullptr;
        AsyncEndSlot() noexcept = default;
        explicit AsyncEndSlot(std::atomic<uint64_t>* pc) noexcept
            : stamped_ns(0), pending_counter(pc) {}
    };

    static void stamp_async_end(void* arg) noexcept {
        auto* slot = static_cast<AsyncEndSlot*>(arg);
        if (!slot) return;
        slot->stamped_ns.store(phase_prof_detail::steady_clock_ns(), std::memory_order_release);
        if (slot->pending_counter) {
            slot->pending_counter->fetch_sub(1, std::memory_order_release);
        }
    }

    explicit PhaseProfRecorder(size_t max_spans = kMaxRecordedSpans) noexcept
        : max_spans_(max_spans) {}

    uint64_t next_seq_id() noexcept {
        return seq_gen_.fetch_add(1, std::memory_order_relaxed) + 1ULL;
    }

    int32_t allocate_async_end_slot(void** out_arg) {
        std::lock_guard<std::mutex> lk(mu_);
        const int32_t idx = static_cast<int32_t>(async_end_slots_.size());
        async_end_slots_.emplace_back(&pending_async_ends_);
        pending_async_ends_.fetch_add(1, std::memory_order_relaxed);
        if (out_arg) *out_arg = &async_end_slots_.back();
        return idx;
    }

    void cancel_async_end_slot(int32_t /*slot*/) noexcept {
        pending_async_ends_.fetch_sub(1, std::memory_order_release);
    }

    void record_span(const PhaseSpan& raw_span) {
        PhaseSpan s = raw_span;
        if (s.end_ns < s.start_ns) s.end_ns = s.start_ns;
        if (s.seq_id == 0) s.seq_id = next_seq_id();
        const size_t pi = static_cast<size_t>(s.phase);
        const size_t qi = static_cast<size_t>(s.queue);
        if (pi >= static_cast<size_t>(ProfPhase::Count) ||
            qi >= static_cast<size_t>(ProfQueue::Count)) {
            return;
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (spans_.size() < max_spans_) {
            spans_.push_back(s);
        } else {
            const int64_t dur = s.end_ns - s.start_ns;
            auto fold = [&](phase_prof_detail::OverflowAccum& a) {
                ++a.spans;
                a.tokens += s.tokens;
                a.raw_ns += dur;
                a.dispatches += s.dispatches;
                a.command_buffers += s.command_buffers;
                a.blits += s.blits;
                a.host_syncs += s.host_syncs;
                a.bytes += s.bytes;
                a.flops += s.flops;
            };
            ++overflow_spans_;
            overflow_wall_ns_ += dur;
            fold(overflow_queues_[qi]);
            fold(overflow_phases_[pi]);
        }
        total_spans_.fetch_add(1, std::memory_order_relaxed);
    }

    PhaseProfReport finalize() const {
        const PhaseGpuEventHooks gpu_hooks = phase_prof_get_gpu_event_hooks();
        std::lock_guard<std::mutex> lk(mu_);
        return finalize_locked(gpu_hooks);
    }

    /// Atomically finalize the current spans into `out` and reset span accumulators.
    /// Returns false if no spans were recorded since startup or the last flush.
    /// Preserves live graph_work_ entries so overlapping Engine instances do not clobber each other.
    bool finalize_and_reset(PhaseProfReport& out) {
        const PhaseGpuEventHooks gpu_hooks = phase_prof_get_gpu_event_hooks();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (spans_.empty() && overflow_spans_ == 0) return false;
            out = finalize_locked(gpu_hooks);
            spans_.clear();
            overflow_spans_ = 0;
            overflow_wall_ns_ = 0;
            overflow_queues_.fill({});
            overflow_phases_.fill({});
            if (pending_async_ends_.load(std::memory_order_acquire) == 0) {
                async_end_slots_.clear();
            }
            total_spans_.store(0, std::memory_order_relaxed);
        }
        if (gpu_hooks.reset_fn != nullptr) {
            gpu_hooks.reset_fn();
        }
        return true;
    }

    void reset() {
        const PhaseGpuEventHooks gpu_hooks = phase_prof_get_gpu_event_hooks();
        {
            std::lock_guard<std::mutex> lk(mu_);
            spans_.clear();
            overflow_spans_ = 0;
            overflow_wall_ns_ = 0;
            overflow_queues_.fill({});
            overflow_phases_.fill({});
            if (pending_async_ends_.load(std::memory_order_acquire) == 0) {
                async_end_slots_.clear();
            }
            graph_work_.clear();
            total_spans_.store(0, std::memory_order_relaxed);
        }
        if (gpu_hooks.reset_fn != nullptr) {
            gpu_hooks.reset_fn();
        }
    }

    bool has_spans() const noexcept {
        return total_spans_.load(std::memory_order_relaxed) > 0;
    }

    size_t recorded_span_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return spans_.size();
    }

    size_t recorded_span_capacity() const {
        std::lock_guard<std::mutex> lk(mu_);
        return spans_.capacity();
    }

    void register_graph_work(const void* handle, uint64_t bytes, uint64_t flops) {
        if (!handle) return;
        std::lock_guard<std::mutex> lk(mu_);
        graph_work_[handle] = {bytes, flops};
    }

    bool lookup_graph_work(const void* handle, uint64_t& bytes, uint64_t& flops) const {
        if (!handle) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = graph_work_.find(handle);
        if (it == graph_work_.end()) return false;
        bytes = it->second.bytes;
        flops = it->second.flops;
        return true;
    }

    void unregister_graph_work(const void* handle) {
        if (!handle) return;
        std::lock_guard<std::mutex> lk(mu_);
        graph_work_.erase(handle);
    }

    void clear_graph_work() {
        std::lock_guard<std::mutex> lk(mu_);
        graph_work_.clear();
    }

private:
    PhaseProfReport finalize_locked(const PhaseGpuEventHooks& gpu_hooks) const {
        PhaseProfReport rep{};
        constexpr size_t kNumQ = static_cast<size_t>(ProfQueue::Count);
        constexpr size_t kNumP = static_cast<size_t>(ProfPhase::Count);

        // Pass 1: resolve GPU-event spans or deferred async GPU-completion timestamps into a working copy.
        // Note: long runs exceeding the backend event pool cap fall back to host_wall (or can be flushed
        // in batches via finalize_and_reset() to keep spans within the pool).
        std::vector<PhaseSpan> resolved = spans_;
        std::vector<uint8_t> is_gpu_ev_domain(resolved.size(), 0);
        for (size_t i = 0; i < resolved.size(); ++i) {
            auto& s = resolved[i];
            if (s.gpu_ev_handle >= 0 && gpu_hooks.resolve_fn != nullptr) {
                int64_t g_start_ns = 0;
                int64_t g_end_ns = 0;
                if (gpu_hooks.resolve_fn(s.gpu_ev_handle, g_start_ns, g_end_ns, /*sync=*/true) &&
                    g_end_ns >= g_start_ns) {
                    s.start_ns = g_start_ns;
                    s.end_ns = g_end_ns;
                    s.gpu_timed = true;
                    is_gpu_ev_domain[i] = 1;
                    ++rep.gpu_timed_spans;
                } else {
                    s.gpu_timed = false;
                    ++rep.host_wall_spans;
                }
            } else if (s.async_end_slot >= 0 &&
                       static_cast<size_t>(s.async_end_slot) < async_end_slots_.size()) {
                const int64_t stamped = async_end_slots_[static_cast<size_t>(s.async_end_slot)]
                                            .stamped_ns.load(std::memory_order_acquire);
                if (stamped > s.start_ns) {
                    s.end_ns = stamped;
                    s.gpu_timed = true;
                } else {
                    s.gpu_timed = false;
                }
                ++rep.host_wall_spans;
            } else {
                ++rep.host_wall_spans;
            }
        }
        rep.host_wall_spans += overflow_spans_;

        // Pass 2: clamp subsequent Main-queue spans against the running Main GPU completion
        // frontier (ordered by seq_id) within the same clock domain (steady_clock vs GPU event clock)
        // so an async Prefill's GPU execution time is never stolen by a following Main-stream sync
        // and fallback host_wall spans never clobber anchor-relative GPU event spans.
        std::vector<size_t> main_order;
        main_order.reserve(resolved.size());
        for (size_t i = 0; i < resolved.size(); ++i) {
            if (resolved[i].queue == ProfQueue::Main) {
                main_order.push_back(i);
            }
        }
        std::stable_sort(main_order.begin(), main_order.end(), [&](size_t a, size_t b) {
            return resolved[a].seq_id < resolved[b].seq_id;
        });
        int64_t main_frontier_ns[2] = {0, 0};
        bool has_main_frontier[2] = {false, false};
        for (size_t idx : main_order) {
            PhaseSpan& s = resolved[idx];
            const size_t dom = is_gpu_ev_domain[idx] ? 1u : 0u;
            if (has_main_frontier[dom] && s.start_ns < main_frontier_ns[dom]) {
                s.start_ns = std::min(s.end_ns, main_frontier_ns[dom]);
            }
            if (s.end_ns < s.start_ns) s.end_ns = s.start_ns;
            if (!has_main_frontier[dom] || s.end_ns > main_frontier_ns[dom]) {
                main_frontier_ns[dom] = s.end_ns;
                has_main_frontier[dom] = true;
            }
        }

        std::vector<phase_prof_detail::TimeInterval> main_ivs[2];
        std::vector<phase_prof_detail::TimeInterval> all_ivs[2];
        main_ivs[0].reserve(resolved.size());
        all_ivs[0].reserve(resolved.size());

        for (size_t i = 0; i < resolved.size(); ++i) {
            const auto& s = resolved[i];
            if (s.end_ns > s.start_ns) {
                const size_t dom = is_gpu_ev_domain[i] ? 1u : 0u;
                all_ivs[dom].push_back({s.start_ns, s.end_ns});
                if (s.queue == ProfQueue::Main) {
                    main_ivs[dom].push_back({s.start_ns, s.end_ns});
                }
            }
        }

        const std::vector<phase_prof_detail::TimeInterval> merged_main[2] = {
            phase_prof_detail::merge_intervals(std::move(main_ivs[0])),
            phase_prof_detail::merge_intervals(std::move(main_ivs[1])),
        };
        const std::vector<phase_prof_detail::TimeInterval> merged_all[2] = {
            phase_prof_detail::merge_intervals(std::move(all_ivs[0])),
            phase_prof_detail::merge_intervals(std::move(all_ivs[1])),
        };
        const int64_t wall_union_ns = phase_prof_detail::interval_total_ns(merged_all[0]) +
                                      phase_prof_detail::interval_total_ns(merged_all[1]) +
                                      overflow_wall_ns_;

        struct BucketNs {
            uint64_t spans = 0;
            int64_t tokens = 0;
            int64_t raw_ns = 0;
            int64_t exposed_ns = 0;
            int64_t hidden_ns = 0;
            uint64_t dispatches = 0;
            uint64_t command_buffers = 0;
            uint64_t blits = 0;
            uint64_t host_syncs = 0;
            uint64_t bytes = 0;
            uint64_t flops = 0;
            bool has_gpu_timing = false;
            bool has_gpu_ev = false;
            bool has_host_dom = false;
        };

        std::array<BucketNs, kNumQ> q_acc{};
        std::array<BucketNs, kNumP> p_acc{};

        auto add_to = [](BucketNs& dst, const PhaseSpan& s, int64_t dur, int64_t exposed, int64_t hidden,
                         bool gpu_ev_dom) {
            ++dst.spans;
            dst.tokens += s.tokens;
            dst.raw_ns += dur;
            dst.exposed_ns += exposed;
            dst.hidden_ns += hidden;
            dst.dispatches += s.dispatches;
            dst.command_buffers += s.command_buffers;
            dst.blits += s.blits;
            dst.host_syncs += s.host_syncs;
            dst.bytes += s.bytes;
            dst.flops += s.flops;
            if (s.gpu_timed || s.host_syncs > 0) {
                dst.has_gpu_timing = true;
            }
            if (gpu_ev_dom) {
                dst.has_gpu_ev = true;
            } else {
                dst.has_host_dom = true;
            }
        };

        int64_t raw_sum_ns = 0;
        int64_t exposed_sum_ns = 0;
        int64_t hidden_sum_ns = 0;

        for (size_t i = 0; i < resolved.size(); ++i) {
            const auto& s = resolved[i];
            const bool gpu_ev_dom = (is_gpu_ev_domain[i] != 0);
            const int64_t dur = std::max<int64_t>(0, s.end_ns - s.start_ns);
            int64_t hidden = 0;
            if (s.queue != ProfQueue::Main && dur > 0) {
                const size_t dom = gpu_ev_dom ? 1u : 0u;
                hidden = phase_prof_detail::interval_overlap_with_merged(merged_main[dom], s.start_ns, s.end_ns);
                if (hidden > dur) hidden = dur;
            }
            const int64_t exposed = dur - hidden;
            add_to(q_acc[static_cast<size_t>(s.queue)], s, dur, exposed, hidden, gpu_ev_dom);
            add_to(p_acc[static_cast<size_t>(s.phase)], s, dur, exposed, hidden, gpu_ev_dom);
            raw_sum_ns += dur;
            exposed_sum_ns += exposed;
            hidden_sum_ns += hidden;
        }

        // Fold bounded-storage overflow spans conservatively (exposed = raw, hidden = 0).
        auto fold_ov = [](BucketNs& dst, const phase_prof_detail::OverflowAccum& ov) {
            if (ov.spans == 0) return;
            dst.spans += ov.spans;
            dst.tokens += ov.tokens;
            dst.raw_ns += ov.raw_ns;
            dst.exposed_ns += ov.raw_ns;
            dst.dispatches += ov.dispatches;
            dst.command_buffers += ov.command_buffers;
            dst.blits += ov.blits;
            dst.host_syncs += ov.host_syncs;
            dst.bytes += ov.bytes;
            dst.flops += ov.flops;
            dst.has_host_dom = true;
            if (ov.host_syncs > 0) {
                dst.has_gpu_timing = true;
            }
        };
        for (size_t i = 0; i < kNumQ; ++i) {
            fold_ov(q_acc[i], overflow_queues_[i]);
            raw_sum_ns += overflow_queues_[i].raw_ns;
            exposed_sum_ns += overflow_queues_[i].raw_ns;
        }
        for (size_t i = 0; i < kNumP; ++i) {
            fold_ov(p_acc[i], overflow_phases_[i]);
        }

        auto fill_bucket = [](const BucketNs& src) -> PhaseBucketStats {
            PhaseBucketStats b{};
            b.spans = src.spans;
            b.tokens = src.tokens;
            b.raw_ms = static_cast<double>(src.raw_ns) / 1e6;
            b.exposed_ms = static_cast<double>(src.exposed_ns) / 1e6;
            b.hidden_ms = static_cast<double>(src.hidden_ns) / 1e6;
            b.overlap_pct = (src.raw_ns > 0) ? (100.0 * static_cast<double>(src.hidden_ns) /
                                                static_cast<double>(src.raw_ns))
                                             : 0.0;
            b.dispatches = src.dispatches;
            b.command_buffers = src.command_buffers;
            b.blits = src.blits;
            b.host_syncs = src.host_syncs;
            b.bytes = src.bytes;
            b.flops = src.flops;
            const double sec = static_cast<double>(src.raw_ns) / 1e9;
            // Suppress misleading throughput rates for async CPU-enqueue-only GPU buckets
            // (dispatches > 0 with neither GPU completion timestamp nor host sync) or for buckets
            // mixing anchor-relative GPU event spans with steady_clock host_wall spans.
            const bool mixed_domain = src.has_gpu_ev && src.has_host_dom;
            const bool allow_rates = !mixed_domain && ((src.dispatches == 0) || src.has_gpu_timing);
            if (sec > 0.0 && allow_rates) {
                b.gbps = (static_cast<double>(src.bytes) / 1e9) / sec;
                b.tflops = (static_cast<double>(src.flops) / 1e12) / sec;
                b.tok_per_s = static_cast<double>(src.tokens) / sec;
            }
            return b;
        };

        for (size_t i = 0; i < kNumQ; ++i) {
            rep.queues[i] = fill_bucket(q_acc[i]);
            rep.totals.spans += q_acc[i].spans;
            rep.totals.dispatches += q_acc[i].dispatches;
            rep.totals.command_buffers += q_acc[i].command_buffers;
            rep.totals.blits += q_acc[i].blits;
            rep.totals.host_syncs += q_acc[i].host_syncs;
            rep.totals.bytes += q_acc[i].bytes;
            rep.totals.flops += q_acc[i].flops;
        }
        for (size_t i = 0; i < kNumP; ++i) {
            rep.phases[i] = fill_bucket(p_acc[i]);
        }

        // Semantic consumed/committed tokens: prompt prefill tokens plus accepted decode tokens
        // (DecodeKeep when speculative keep phases exist, else DecodeVerify). Avoids double-counting
        // verify rows + keep tokens + draft calls + aux spans in totals.tokens.
        const auto& ph_pre = rep.phases[static_cast<size_t>(ProfPhase::Prefill)];
        const auto& ph_keep = rep.phases[static_cast<size_t>(ProfPhase::DecodeKeep)];
        const auto& ph_ver = rep.phases[static_cast<size_t>(ProfPhase::DecodeVerify)];
        rep.totals.tokens = ph_pre.tokens + (ph_keep.spans > 0 ? ph_keep.tokens : ph_ver.tokens);

        rep.totals.overflow_spans = overflow_spans_;
        rep.totals.gpu_timed_spans = rep.gpu_timed_spans;
        rep.totals.host_wall_spans = rep.host_wall_spans;
        rep.totals.wall_union_ms = static_cast<double>(std::min(wall_union_ns, raw_sum_ns)) / 1e6;
        rep.totals.raw_sum_ms = static_cast<double>(raw_sum_ns) / 1e6;
        rep.totals.exposed_sum_ms = static_cast<double>(exposed_sum_ns) / 1e6;
        rep.totals.hidden_sum_ms = static_cast<double>(hidden_sum_ns) / 1e6;
        return rep;
    }

    size_t max_spans_ = kMaxRecordedSpans;
    mutable std::mutex mu_;
    std::vector<PhaseSpan> spans_;
    uint64_t overflow_spans_ = 0;
    int64_t overflow_wall_ns_ = 0;
    std::array<phase_prof_detail::OverflowAccum, static_cast<size_t>(ProfQueue::Count)> overflow_queues_{};
    std::array<phase_prof_detail::OverflowAccum, static_cast<size_t>(ProfPhase::Count)> overflow_phases_{};
    std::unordered_map<const void*, phase_prof_detail::GraphWorkEntry> graph_work_;
    std::deque<AsyncEndSlot> async_end_slots_;
    std::atomic<uint64_t> seq_gen_{0};
    std::atomic<uint64_t> pending_async_ends_{0};
    std::atomic<uint64_t> total_spans_{0};
};

inline std::string format_phase_prof_json(const PhaseProfReport& r,
                                          const std::string& backend,
                                          const std::string& device,
                                          const std::string& timing_mode,
                                          int metal_prof_level,
                                          bool cb_split,
                                          bool icb_disabled,
                                          bool doorbell_disabled,
                                          bool graphs_disabled) {
    std::string out;
    out.reserve(4096);
    out.append("{\n");
    out.append("  \"schema\": \"polystrata.phase_prof/v1\",\n");
    out.append("  \"backend\": ");
    phase_prof_detail::append_json_escaped(out, backend);
    out.append(",\n  \"device\": ");
    phase_prof_detail::append_json_escaped(out, device);
    out.append(",\n  \"timing_mode\": ");
    phase_prof_detail::append_json_escaped(out, timing_mode);
    out.append(",\n  \"observer_flags\": {\n");
    {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "    \"metal_prof_level\": %d,\n"
                      "    \"cb_split\": %s,\n"
                      "    \"icb_disabled\": %s,\n"
                      "    \"doorbell_disabled\": %s,\n"
                      "    \"graphs_disabled\": %s\n",
                      metal_prof_level,
                      cb_split ? "true" : "false",
                      icb_disabled ? "true" : "false",
                      doorbell_disabled ? "true" : "false",
                      graphs_disabled ? "true" : "false");
        out.append(buf);
    }
    out.append("  },\n  \"totals\": {\n");
    {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "    \"spans\": %llu,\n"
                      "    \"overflow_spans\": %llu,\n"
                      "    \"gpu_timed_spans\": %llu,\n"
                      "    \"host_wall_spans\": %llu,\n"
                      "    \"tokens\": %lld,\n"
                      "    \"wall_union_ms\": %.3f,\n"
                      "    \"raw_sum_ms\": %.3f,\n"
                      "    \"exposed_sum_ms\": %.3f,\n"
                      "    \"hidden_sum_ms\": %.3f,\n"
                      "    \"dispatches\": %llu,\n"
                      "    \"command_buffers\": %llu,\n"
                      "    \"blits\": %llu,\n"
                      "    \"host_syncs\": %llu,\n"
                      "    \"bytes\": %llu,\n"
                      "    \"flops\": %llu\n",
                      static_cast<unsigned long long>(r.totals.spans),
                      static_cast<unsigned long long>(r.totals.overflow_spans),
                      static_cast<unsigned long long>(r.totals.gpu_timed_spans),
                      static_cast<unsigned long long>(r.totals.host_wall_spans),
                      static_cast<long long>(r.totals.tokens),
                      phase_prof_detail::safe_finite(r.totals.wall_union_ms),
                      phase_prof_detail::safe_finite(r.totals.raw_sum_ms),
                      phase_prof_detail::safe_finite(r.totals.exposed_sum_ms),
                      phase_prof_detail::safe_finite(r.totals.hidden_sum_ms),
                      static_cast<unsigned long long>(r.totals.dispatches),
                      static_cast<unsigned long long>(r.totals.command_buffers),
                      static_cast<unsigned long long>(r.totals.blits),
                      static_cast<unsigned long long>(r.totals.host_syncs),
                      static_cast<unsigned long long>(r.totals.bytes),
                      static_cast<unsigned long long>(r.totals.flops));
        out.append(buf);
    }
    out.append("  },\n  \"queues\": {\n");
    for (size_t i = 0; i < static_cast<size_t>(ProfQueue::Count); ++i) {
        out.append("    ");
        phase_prof_detail::append_json_escaped(out, prof_queue_name(static_cast<ProfQueue>(i)));
        out.append(": ");
        phase_prof_detail::append_bucket_json(out, r.queues[i]);
        if (i + 1 < static_cast<size_t>(ProfQueue::Count)) out.push_back(',');
        out.push_back('\n');
    }
    out.append("  },\n  \"phases\": {\n");
    for (size_t i = 0; i < static_cast<size_t>(ProfPhase::Count); ++i) {
        out.append("    ");
        phase_prof_detail::append_json_escaped(out, prof_phase_name(static_cast<ProfPhase>(i)));
        out.append(": ");
        phase_prof_detail::append_bucket_json(out, r.phases[i]);
        if (i + 1 < static_cast<size_t>(ProfPhase::Count)) out.push_back(',');
        out.push_back('\n');
    }
    out.append("  }\n}\n");
    return out;
}

inline std::string format_phase_prof_summary(const PhaseProfReport& r,
                                             const std::string& backend,
                                             const std::string& device,
                                             const std::string& timing_mode,
                                             int metal_prof_level,
                                             bool cb_split,
                                             bool icb_disabled,
                                             bool doorbell_disabled,
                                             bool graphs_disabled) {
    std::string out;
    out.reserve(2048);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "\n[STRATA_POLY_PHASE_PROF] schema=polystrata.phase_prof/v1 backend=%s device=%s timing=%s "
                  "metal_prof=%d cb_split=%d icb_off=%d bell_off=%d graphs_off=%d\n",
                  backend.c_str(), device.c_str(), timing_mode.c_str(),
                  metal_prof_level, cb_split ? 1 : 0, icb_disabled ? 1 : 0,
                  doorbell_disabled ? 1 : 0, graphs_disabled ? 1 : 0);
    out.append(buf);
    std::snprintf(buf, sizeof(buf),
                  "[STRATA_POLY_PHASE_PROF] spans=%llu (overflow=%llu gpu_ev=%llu host_wall=%llu) tokens=%lld wall_union_ms=%.3f "
                  "raw_sum_ms=%.3f exposed_ms=%.3f hidden_ms=%.3f dispatches=%llu cbs=%llu blits=%llu syncs=%llu\n",
                  static_cast<unsigned long long>(r.totals.spans),
                  static_cast<unsigned long long>(r.totals.overflow_spans),
                  static_cast<unsigned long long>(r.totals.gpu_timed_spans),
                  static_cast<unsigned long long>(r.totals.host_wall_spans),
                  static_cast<long long>(r.totals.tokens),
                  phase_prof_detail::safe_finite(r.totals.wall_union_ms),
                  phase_prof_detail::safe_finite(r.totals.raw_sum_ms),
                  phase_prof_detail::safe_finite(r.totals.exposed_sum_ms),
                  phase_prof_detail::safe_finite(r.totals.hidden_sum_ms),
                  static_cast<unsigned long long>(r.totals.dispatches),
                  static_cast<unsigned long long>(r.totals.command_buffers),
                  static_cast<unsigned long long>(r.totals.blits),
                  static_cast<unsigned long long>(r.totals.host_syncs));
    out.append(buf);
    std::snprintf(buf, sizeof(buf),
                  "  %-14s %7s %8s %10s %10s %10s %7s %9s %9s %9s\n",
                  "Phase/Queue", "Spans", "Tokens", "Raw_ms", "Exposed_ms", "Hidden_ms", "Ov_%", "GB/s", "TFLOP/s",
                  "tok/s");
    out.append(buf);
    for (size_t i = 0; i < static_cast<size_t>(ProfQueue::Count); ++i) {
        const auto& q = r.queues[i];
        if (q.spans == 0) continue;
        std::string label = std::string("q:") + prof_queue_name(static_cast<ProfQueue>(i));
        std::snprintf(buf, sizeof(buf),
                      "  %-14s %7llu %8lld %10.3f %10.3f %10.3f %6.1f%% %9.2f %9.3f %9.2f\n",
                      label.c_str(),
                      static_cast<unsigned long long>(q.spans),
                      static_cast<long long>(q.tokens),
                      phase_prof_detail::safe_finite(q.raw_ms),
                      phase_prof_detail::safe_finite(q.exposed_ms),
                      phase_prof_detail::safe_finite(q.hidden_ms),
                      phase_prof_detail::safe_finite(q.overlap_pct),
                      phase_prof_detail::safe_finite(q.gbps),
                      phase_prof_detail::safe_finite(q.tflops),
                      phase_prof_detail::safe_finite(q.tok_per_s));
        out.append(buf);
    }
    for (size_t i = 0; i < static_cast<size_t>(ProfPhase::Count); ++i) {
        const auto& p = r.phases[i];
        if (p.spans == 0) continue;
        std::snprintf(buf, sizeof(buf),
                      "  %-14s %7llu %8lld %10.3f %10.3f %10.3f %6.1f%% %9.2f %9.3f %9.2f\n",
                      prof_phase_name(static_cast<ProfPhase>(i)),
                      static_cast<unsigned long long>(p.spans),
                      static_cast<long long>(p.tokens),
                      phase_prof_detail::safe_finite(p.raw_ms),
                      phase_prof_detail::safe_finite(p.exposed_ms),
                      phase_prof_detail::safe_finite(p.hidden_ms),
                      phase_prof_detail::safe_finite(p.overlap_pct),
                      phase_prof_detail::safe_finite(p.gbps),
                      phase_prof_detail::safe_finite(p.tflops),
                      phase_prof_detail::safe_finite(p.tok_per_s));
        out.append(buf);
    }
    return out;
}

inline bool write_phase_prof_json_atomic(const std::string& path, const std::string& json_body) noexcept {
    if (path.empty()) return false;
    try {
        static std::atomic<uint64_t> seq{0};
        const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed) + 1ULL;
        const size_t tid_h = std::hash<std::thread::id>{}(std::this_thread::get_id());
        const std::string tmp_path = path + ".tmp." + std::to_string(id) + "." + std::to_string(tid_h);

        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        if (!f) return false;
        const size_t n = json_body.size();
        const bool write_ok = (n == 0) || (std::fwrite(json_body.data(), 1, n, f) == n);
        const bool flush_ok = (std::fflush(f) == 0);
        const bool close_ok = (std::fclose(f) == 0);
        if (!write_ok || !flush_ok || !close_ok) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

struct PhaseProfConfig {
    bool enabled = false;
    bool stderr_summary = false;
    std::string json_path;
};

inline const PhaseProfConfig& phase_prof_config() noexcept {
    static const PhaseProfConfig cfg = [] {
        PhaseProfConfig c{};
        c.stderr_summary = phase_prof_detail::parse_truthy_env(strata::poly::env::env_str("STRATA_POLY_PHASE_PROF"));
        c.json_path = phase_prof_detail::parse_json_path_env(strata::poly::env::env_str("STRATA_POLY_PHASE_PROF_JSON"));
        c.enabled = c.stderr_summary || !c.json_path.empty();
        return c;
    }();
    return cfg;
}

inline std::atomic<bool>& phase_prof_enabled_flag() noexcept {
    static std::atomic<bool> flag{phase_prof_config().enabled};
    return flag;
}

/// Fast-path gate: single relaxed atomic bool check (zero getenv, zero allocs, zero locks).
inline bool phase_prof_enabled() noexcept {
    return phase_prof_enabled_flag().load(std::memory_order_relaxed);
}

inline PhaseProfRecorder& phase_prof_recorder() noexcept {
    static PhaseProfRecorder rec{};
    return rec;
}

using PhaseCounterSnapshotFn = PhaseCounterSnap (*)() noexcept;

inline std::atomic<PhaseCounterSnapshotFn>& phase_prof_counter_fn() noexcept {
    static std::atomic<PhaseCounterSnapshotFn> fn{nullptr};
    return fn;
}

inline void phase_prof_register_counter_snapshot(PhaseCounterSnapshotFn fn) noexcept {
    phase_prof_counter_fn().store(fn, std::memory_order_release);
}

inline PhaseCounterSnap phase_prof_snapshot_counters() noexcept {
    const auto fn = phase_prof_counter_fn().load(std::memory_order_acquire);
    return fn ? fn() : PhaseCounterSnap{};
}

using PhaseAsyncEndFn = bool (*)(void* stream, void (*cb)(void*), void* arg) noexcept;

inline std::atomic<PhaseAsyncEndFn>& phase_prof_async_end_fn() noexcept {
    static std::atomic<PhaseAsyncEndFn> fn{nullptr};
    return fn;
}

inline void phase_prof_register_async_end_hook(PhaseAsyncEndFn fn) noexcept {
    phase_prof_async_end_fn().store(fn, std::memory_order_release);
}

struct PhaseWorkAccum {
    uint64_t bytes = 0;
    uint64_t flops = 0;
};

inline PhaseWorkAccum& phase_prof_tls_work() noexcept {
    static thread_local PhaseWorkAccum w{};
    return w;
}

inline int& phase_prof_tls_scope_depth() noexcept {
    static thread_local int d = 0;
    return d;
}

inline void phase_prof_add_work(uint64_t bytes, uint64_t flops) noexcept {
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled())) {
        auto& w = phase_prof_tls_work();
        w.bytes += bytes;
        w.flops += flops;
    }
}

/// Isolates captured kernel work during graph capture so capture-time dispatches are attributed
/// only when the graph is actually launched, and registers the graph's work for replay accounting.
class PhaseProfGraphCaptureScope {
public:
    PhaseProfGraphCaptureScope() noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled())) {
            auto& w = phase_prof_tls_work();
            saved_ = w;
            w = {};
            active_ = true;
        }
    }

    void finish(const void* graph_handle) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) {
            auto& w = phase_prof_tls_work();
            const PhaseWorkAccum captured = w;
            w = saved_;
            active_ = false;
            if (graph_handle) {
                try {
                    if (captured.bytes > 0 || captured.flops > 0) {
                        phase_prof_recorder().register_graph_work(graph_handle, captured.bytes, captured.flops);
                    } else {
                        phase_prof_recorder().unregister_graph_work(graph_handle);
                    }
                } catch (...) {
                }
            }
        }
    }

    ~PhaseProfGraphCaptureScope() noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) {
            phase_prof_tls_work() = saved_;
            active_ = false;
        }
    }

    PhaseProfGraphCaptureScope(const PhaseProfGraphCaptureScope&) = delete;
    PhaseProfGraphCaptureScope& operator=(const PhaseProfGraphCaptureScope&) = delete;

private:
    PhaseWorkAccum saved_{};
    bool active_ = false;
};

inline void phase_prof_replay_graph_work(const void* graph_handle) noexcept {
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled() && graph_handle != nullptr)) {
        uint64_t b = 0, f = 0;
        if (phase_prof_recorder().lookup_graph_work(graph_handle, b, f)) {
            auto& w = phase_prof_tls_work();
            w.bytes += b;
            w.flops += f;
        }
    }
}

inline void phase_prof_unregister_graph_work(const void* graph_handle) noexcept {
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled() && graph_handle != nullptr)) {
        phase_prof_recorder().unregister_graph_work(graph_handle);
    }
}

inline void phase_prof_clear_graph_work() noexcept {
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled())) {
        phase_prof_recorder().clear_graph_work();
    }
}

/// Thread-local MoE shape hint for zero-sync E_uniq weight-byte accounting in Metal kernels
/// without altering upstream engine/include/ structs.
struct ProfMoeHint {
    int n_expert = 0;
    int n_used = 0;
    int n_tok = 0;
};

inline bool prof_moe_hint_active() noexcept {
#if defined(STRATA_GPU_METAL)
    return phase_prof_enabled() || gpu::metal::prof_level() > 0;
#else
    return phase_prof_enabled();
#endif
}

inline ProfMoeHint& prof_moe_hint_tls() noexcept {
    static thread_local ProfMoeHint h{};
    return h;
}

inline int prof_n_expert_hint() noexcept {
    return prof_moe_hint_tls().n_expert;
}

inline ProfMoeHint prof_moe_hint() noexcept {
    return prof_moe_hint_tls();
}

inline void prof_set_n_expert_hint(int n_expert, int n_used = 0, int n_tok = 0) noexcept {
    auto& h = prof_moe_hint_tls();
    h.n_expert = n_expert;
    h.n_used = n_used;
    h.n_tok = n_tok;
}

class ProfNExpertScope {
public:
    explicit ProfNExpertScope(int n_expert, int n_used = 0, int n_tok = 0) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(prof_moe_hint_active())) {
            auto& cur = prof_moe_hint_tls();
            prev_ = cur;
            cur.n_expert = n_expert;
            cur.n_used = n_used;
            cur.n_tok = n_tok;
            active_ = true;
        }
    }

    ~ProfNExpertScope() noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) {
            prof_moe_hint_tls() = prev_;
        }
    }

    ProfNExpertScope(const ProfNExpertScope&) = delete;
    ProfNExpertScope& operator=(const ProfNExpertScope&) = delete;

private:
    ProfMoeHint prev_{};
    bool active_ = false;
};

/// Observer-free RAII phase timing scope.
/// When STRATA_POLY_PHASE_PROF and STRATA_POLY_PHASE_PROF_JSON are off (default),
/// executes only a single predicted-not-taken relaxed atomic bool check on entry and exit.
class PhaseProfScope {
public:
    PhaseProfScope(ProfPhase phase, ProfQueue queue, int64_t tokens,
                   bool allow = true, uint64_t explicit_bytes = 0, uint64_t explicit_flops = 0,
                   void* stream = nullptr) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(allow && phase_prof_enabled())) {
            begin(phase, queue, tokens, explicit_bytes, explicit_flops, stream);
        }
    }

    ~PhaseProfScope() noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) {
            end();
        }
    }

    void set_tokens(int64_t tokens) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) tokens_ = tokens;
    }

    void add_bytes(uint64_t bytes) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) explicit_bytes_ += bytes;
    }

    /// Attach a CUDA/HIP stream to record GPU-event start/end timestamps around this scope.
    /// No-op when profiler is off, no GPU-event hooks are registered, stream is null, or already attached.
    void attach_stream(void* stream) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_ && stream != nullptr && gpu_ev_handle_ < 0 && async_end_slot_ < 0)) {
            const PhaseGpuEventHooks gpu_hooks = phase_prof_get_gpu_event_hooks();
            if (gpu_hooks.begin_fn != nullptr && gpu_hooks.end_fn != nullptr && gpu_hooks.resolve_fn != nullptr) {
                const int32_t handle = gpu_hooks.begin_fn(stream);
                if (handle >= 0) {
                    gpu_ev_handle_ = handle;
                    gpu_stream_ = stream;
                }
            }
        }
    }

    void cancel() noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_)) {
            if (gpu_ev_handle_ >= 0) {
                const PhaseGpuEventHooks gpu_hooks = phase_prof_get_gpu_event_hooks();
                if (gpu_hooks.end_fn != nullptr) {
                    gpu_hooks.end_fn(nullptr, gpu_ev_handle_);
                }
                gpu_ev_handle_ = -1;
                gpu_stream_ = nullptr;
            }
            --phase_prof_tls_scope_depth();
            active_ = false;
        }
    }

    /// Defer this span's end timestamp to an asynchronous stream completion callback (one-shot,
    /// intended for async Prefill boundaries only, never Decode). Falls back cleanly to host_wall
    /// if no hook is registered or enqueue fails.
    void defer_end_on_stream(void* stream) noexcept {
        if (STRATA_PHASE_PROF_UNLIKELY(active_ && stream != nullptr && async_end_slot_ < 0)) {
            const auto fn = phase_prof_async_end_fn().load(std::memory_order_acquire);
            if (!fn) return;
            try {
                void* arg = nullptr;
                const int32_t slot = phase_prof_recorder().allocate_async_end_slot(&arg);
                if (fn(stream, &PhaseProfRecorder::stamp_async_end, arg)) {
                    async_end_slot_ = slot;
                    gpu_timed_ = true;
                } else {
                    phase_prof_recorder().cancel_async_end_slot(slot);
                }
            } catch (...) {
            }
        }
    }

    PhaseProfScope(const PhaseProfScope&) = delete;
    PhaseProfScope& operator=(const PhaseProfScope&) = delete;

private:
    void begin(ProfPhase phase, ProfQueue queue, int64_t tokens,
               uint64_t explicit_bytes, uint64_t explicit_flops, void* stream) noexcept {
        // Unified per-thread re-entrancy guard across ALL queues: a single host thread cannot
        // execute two concurrent host-wall spans simultaneously. Only independent worker threads
        // (or Stage 3 GPU event spans) record concurrent Aux/Transfer intervals against Main.
        int& depth = phase_prof_tls_scope_depth();
        if (depth > 0) return;
        ++depth;
        seq_id_ = phase_prof_recorder().next_seq_id();
        if (queue == ProfQueue::Main) {
            snap0_ = phase_prof_snapshot_counters();
            work0_ = phase_prof_tls_work();
        }
        phase_ = phase;
        queue_ = queue;
        tokens_ = tokens;
        explicit_bytes_ = explicit_bytes;
        explicit_flops_ = explicit_flops;
        start_ns_ = phase_prof_detail::steady_clock_ns();
        active_ = true;
        if (stream != nullptr) {
            attach_stream(stream);
        }
    }

    void end() noexcept {
        const int64_t end_ns = phase_prof_detail::steady_clock_ns();
        PhaseSpan span{};
        span.start_ns = start_ns_;
        span.end_ns = end_ns;
        span.phase = phase_;
        span.queue = queue_;
        span.tokens = tokens_;
        span.seq_id = seq_id_;
        span.async_end_slot = async_end_slot_;
        span.gpu_timed = gpu_timed_;
        if (gpu_ev_handle_ >= 0) {
            const PhaseGpuEventHooks gpu_hooks = phase_prof_get_gpu_event_hooks();
            if (async_end_slot_ < 0 && gpu_hooks.end_fn != nullptr) {
                gpu_hooks.end_fn(gpu_stream_, gpu_ev_handle_);
                span.gpu_ev_handle = gpu_ev_handle_;
                // gpu_timed remains false until resolve_fn succeeds in finalize_locked().
            } else if (gpu_hooks.end_fn != nullptr) {
                gpu_hooks.end_fn(nullptr, gpu_ev_handle_);
            }
            gpu_ev_handle_ = -1;
            gpu_stream_ = nullptr;
        }
        if (queue_ == ProfQueue::Main) {
            const PhaseCounterSnap snap1 = phase_prof_snapshot_counters();
            const PhaseWorkAccum work1 = phase_prof_tls_work();
            auto delta = [](uint64_t a, uint64_t b) noexcept -> uint64_t { return a >= b ? (a - b) : 0ULL; };
            span.dispatches = delta(snap1.dispatches, snap0_.dispatches);
            span.command_buffers = delta(snap1.command_buffers, snap0_.command_buffers);
            span.blits = delta(snap1.blits, snap0_.blits);
            span.host_syncs = delta(snap1.host_syncs, snap0_.host_syncs);
            span.bytes = delta(work1.bytes, work0_.bytes) + explicit_bytes_;
            span.flops = delta(work1.flops, work0_.flops) + explicit_flops_;
        } else {
            span.bytes = explicit_bytes_;
            span.flops = explicit_flops_;
        }
        --phase_prof_tls_scope_depth();
        try {
            phase_prof_recorder().record_span(span);
        } catch (...) {
        }
        active_ = false;
    }

    int64_t start_ns_ = 0;
    int64_t tokens_ = 0;
    uint64_t seq_id_ = 0;
    uint64_t explicit_bytes_ = 0;
    uint64_t explicit_flops_ = 0;
    PhaseCounterSnap snap0_{};
    PhaseWorkAccum work0_{};
    void* gpu_stream_ = nullptr;
    int32_t async_end_slot_ = -1;
    int32_t gpu_ev_handle_ = -1;
    ProfPhase phase_ = ProfPhase::Prefill;
    ProfQueue queue_ = ProfQueue::Main;
    bool gpu_timed_ = false;
    bool active_ = false;
};

}  // namespace strata::poly
