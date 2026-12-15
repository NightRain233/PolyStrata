// src/poly/conversations.hpp - the conversations a server has read, kept so that a prompt which starts like one of
// them is not read again from its first token.
//
// The engine holds one sequence at a time.  Coming back to an earlier point of a sequence takes two things: the
// recurrent state at that point, which is a checkpoint, and the rows its tokens left in the attention caches.  The
// rows of the sequence in the engine are there already.  A conversation that makes room for another is parked:
// its rows are copied to host memory, up to its last checkpoint.  What is saved is written once and never changed,
// so conversations that start alike share it, and a parked conversation comes back bit for bit.  Between requests
// it leaves the process for the file cache (release(), spill.hpp).
//
// Nothing here knows the model.  E is the engine:
//     void reset();
//     size_t state_bytes() const;  void save_state(uint8_t*);  void load_state(const uint8_t*, int64_t pos);
//     size_t row_bytes() const;    void save_rows(int64_t first, int64_t n, uint8_t*);
//     void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "conv_disk_writer.hpp"
#include "spill.hpp"

#ifndef STRATA_POLY_HAVE_DISK_STORE
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
#define STRATA_POLY_HAVE_DISK_STORE 0
#else
#define STRATA_POLY_HAVE_DISK_STORE 1
#endif
#endif

#if STRATA_POLY_HAVE_DISK_STORE
#include "conversation_disk_store.hpp"
#endif

namespace strata::poly {

enum class DiskConvSpillStatus { skipped, queued, ready };

struct DiskConvSpillOutcome {
    DiskConvSpillStatus status = DiskConvSpillStatus::skipped;
    uint64_t key = 0;
    std::string path_utf8;
    std::vector<std::string> pruned_fnames;
};

struct DiskConvCompleted {
    uint64_t key = 0;
    std::string path_utf8;
    bool ok = false;
    std::vector<std::string> pruned_fnames;
};

using DiskConvCommitFn =
    std::function<DiskConvLoad(const ConvSavedHeader& head, const std::vector<ConvMarkView>& marks,
                               const std::vector<ConvRowSegView>& segs)>;

namespace detail {
template<class T, class = void>
struct HasRawStateApi : std::false_type {};

template<class T>
struct HasRawStateApi<T, std::void_t<
    decltype(std::declval<const T&>().raw_state_bytes()),
    decltype(std::declval<T&>().pack_state_stage(static_cast<const uint8_t*>(nullptr))),
    decltype(std::declval<const T&>().pack_state_take(static_cast<uint8_t*>(nullptr)))
>> : std::true_type {};

/// Engines that must promise resources before save_rows() (the paged BasinKV pool on Metal).
template<class T, class = void>
struct HasPrepareSaveRows : std::false_type {};

template<class T>
struct HasPrepareSaveRows<T, std::void_t<decltype(std::declval<T&>().prepare_save_rows(int64_t{}))>>
    : std::true_type {};

/// Engines with BasinKV copy-on-write prefix snapshots (--basinkv-pool-mib / --basinkv-paged on Metal).
template<class T, class = void>
struct HasCowPrefixApi : std::false_type {};

template<class T>
struct HasCowPrefixApi<T, std::void_t<
    decltype(std::declval<const T&>().supports_cow_prefix()),
    decltype(std::declval<T&>().capture_cow_prefix(int64_t{})),
    decltype(std::declval<T&>().mount_cow_prefix(uint64_t{}, int64_t{})),
    decltype(std::declval<const T&>().has_cow_prefix(uint64_t{})),
    decltype(std::declval<const T&>().cow_prefix_bytes(uint64_t{})),
    decltype(std::declval<T&>().release_cow_prefix(uint64_t{}))
>> : std::true_type {};
}  // namespace detail

enum class Restored {
    ok,
    other,    ///< not what save() writes for this engine and `bytes`, or longer than `most` tokens; nothing changed
    memory,   ///< no memory for it; nothing changed
    cut,      ///< get() ended inside the rows: the engine holds no conversation now
};

enum class DiskPrefixLoad {
    ok,       ///< payload staged via load() and trailing integrity hash verified; commit into auto_prefixes_
    corrupt,  ///< file missing, invalid, binds mismatch, or checksum failed; drop lazy entry and fall back
    memory,   ///< temporary memory/budget/admit refusal; keep lazy entry untouched on disk and fall back
};

using PrefixStreamLoader =
    std::function<Restored(uint64_t bytes, int64_t most, size_t piece, const std::function<bool(void*, size_t)>& get)>;

struct CacheOptions {
    int checkpoints = 6;       ///< kept per conversation; 0: a prompt is reread unless it goes on from the last token
    int64_t every = 2048;      ///< a checkpoint every so many prompt tokens, besides the one at a prompt's end and
                               ///< the one where its last turn begins (turn_at()); 0: none
    int64_t park_mib = 0;      ///< host memory for parked conversations; 0: none is parked
    int park_slots = 4;        ///< parked conversations at most
    int64_t park_min = 1024;   ///< a conversation with fewer tokens before its last checkpoint is not parked
    int park_checkpoints = 0;  ///< non-shared checkpoints kept when parking (0 = keep all; valid 0 or 2..64)
    int64_t pin_mib = 0;       ///< host memory limit for pinned prefixes; 0: unlimited
    int64_t auto_prefix_mib = 0;   ///< host memory / spill budget for automatically captured shared prefixes; 0: off
    int auto_prefix_slots = 4;     ///< automatically captured shared prefixes at most
    int64_t auto_prefix_min = 256; ///< minimum prefix length in tokens to auto-pin
    bool radix_prefix = false;     ///< opt-in dynamic Radix fork-point checkpointing, hot-node promotion, and extra_marks
    int64_t radix_fork_min = 128;  ///< minimum additional matched tokens (best_lcp - resumed_at) to arm a fork-point checkpoint
    std::function<bool(size_t)> admit;                 ///< whether the host can spare this many bytes; unset: it can
    std::function<bool(size_t)> auto_prefix_admit;     ///< host RAM admission gate for auto-prefix capture; unset: admit
    std::function<std::optional<uint64_t>()> available;///< live free host RAM sampler; unset: disabled
    /// Optional lazy disk-backed auto-prefix loader: given `path`, verifies header/binds, streams body into `load()`,
    /// verifies trailing checksum, and returns DiskPrefixLoad::ok only when intact.
    std::function<DiskPrefixLoad(const std::string& path, const PrefixStreamLoader& load)> load_disk_prefix;
    /// Optional disk spill/dehydration callbacks for parked conversations (all unset by default = off).
    std::function<DiskConvSpillOutcome(ConvDiskPayload&& payload, size_t pinned_bytes, bool sync_heap,
                                       bool nonblocking_io, const std::vector<std::string>& protected_paths)>
        spill_disk_conv;
    std::function<DiskConvSpillOutcome(
        const ConvSavedHeader& head, uint64_t body_bytes, const std::vector<int32_t>& tokens,
        const std::function<bool(const std::function<bool(const void*, size_t)>&)>& stream_body,
        const std::vector<std::string>& protected_paths)>
        spill_disk_conv_direct;
    std::function<std::vector<DiskConvCompleted>()> take_completed_disk_convs;
    std::function<void(uint64_t key)> wait_disk_conv;
    std::function<size_t()> pending_disk_conv_bytes;
    std::function<size_t()> pending_disk_conv_heap_bytes;
    std::function<DiskConvLoad(const std::string& path, const std::vector<int32_t>& expected_seq, int64_t need,
                               const DiskConvCommitFn& commit)>
        load_disk_conv;
    FILE* log = nullptr;       ///< where parking is reported; the server reads these lines
    // Opt-in async disk-tier parking (.bcs-style 4096-cell content-addressed blocks). Empty disk_dir = disabled.
    std::string disk_dir;                              ///< directory for async disk-tier parking; empty: off
    int64_t disk_mib = 0;                              ///< on-disk budget in MiB (0: 16384 when disk_dir is set)
    int64_t disk_queue_mib = 4096;                     ///< max RAM in MiB held by in-flight async disk writes
    int64_t disk_min_tokens = 1024;                    ///< minimum tokens before parking to disk
    int64_t prefault_mib = 0;                          ///< opt-in prefaulted host buffer pool in MiB (#1933; 0: off)
    uint64_t disk_identity = 0;                        ///< optional explicit model/KV fingerprint (0: auto-derived)
    uint64_t disk_space_floor_bytes = 4ull << 30;      ///< free space floor kept on disk volume (default 4 GiB)
    bool read_disk_env = true;                         ///< read STRATA_POLY_CONV_DISK_* env vars when disk_dir empty
};

template<class E>
class Conversations {
public:
    using Restored = strata::poly::Restored;
    using DiskPrefixLoad = strata::poly::DiskPrefixLoad;

    Conversations(E& engine, CacheOptions o)
        : e_(engine), o_(std::move(o)), slots_((size_t) std::max(o_.park_slots, 0) + 1) {
        init_disk_tier();
    }
    /// CoW prefix snapshots hold blocks of the engine's BasinKV pool: they go back before the engine does.
    ~Conversations() {
        shutdown_disk_tier();
        for (const PinnedEntry& p : auto_prefixes_) cow_release(p.cow_id);
    }

    /// The tokens the engine has read.
    std::vector<int32_t> seq() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slots_[cur_].seq;
    }

    /// Pure read-only query: the furthest position resume(ids) would reach across slots_, pinned_, and auto_prefixes_.
    int64_t max_reach(const std::vector<int32_t>& ids) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const int64_t n = (int64_t) ids.size();
        int64_t best = 0;
        for (size_t i = 0; i < slots_.size(); ++i)
            best = std::max(best, reach(i, common(slots_[i].seq, ids), n));
        for (const PinnedEntry& p : pinned_)
            best = std::max(best, marked(p.slot, common(p.slot.seq, ids), n));
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.cow_id != 0 && !cow_has(p.cow_id)) {
                // the pool dropped the snapshot: resume() hydrates a disk-backed entry, and drops one without
                if (p.disk_path.empty()) continue;
                const int64_t l = len(p.slot);
                if (l > 0 && l < n && common(p.slot.seq, ids) == l) best = std::max(best, l);
                continue;
            }
            best = std::max(best, marked(p.slot, common(p.slot.seq, ids), n));
        }
        for (const DiskConvEntry& d : disk_convs_)
            best = std::max(best, marked_positions(d.mark_positions, common(d.seq, ids), n));
        return best;
    }

    /// Alias of max_reach() for callers checking whether resume() already reaches past a batch slot.
    int64_t best_reach(const std::vector<int32_t>& ids) const { return max_reach(ids); }

    /// Leaves the engine at the furthest point of `ids` that can be come back to, and returns that position.
    int64_t resume(const std::vector<int32_t>& ids) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const int64_t n = (int64_t) ids.size();
        turn_ = -1;
        prefix_ = -1;
        fork_ = -1;
        reused_branch_ = -1;
        extra_marks_.clear();
        ++clock_;
        drain_disk_convs_locked();
        prune_dead_cow_locked();
        const int64_t best_lcp = o_.radix_prefix ? best_lcp_locked(ids) : 0;
        std::vector<uint64_t> skip_disk_keys;
        std::vector<bool> skip_auto(auto_prefixes_.size(), false);
        for (;;) {
            size_t best = cur_;
            int64_t at = 0, same = 0;
            for (size_t i = 0; i < slots_.size(); ++i) {
                const int64_t c = common(slots_[i].seq, ids), r = reach(i, c, n);
                if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
            }
            // Pinned prefixes get the prompt further than any kept one (longest matching prefix wins).
            size_t best_pin = pinned_.size();
            int64_t best_far = at, best_same = 0;
            for (size_t i = 0; i < pinned_.size(); ++i) {
                const int64_t c = common(pinned_[i].slot.seq, ids);
                const int64_t f = marked(pinned_[i].slot, c, n);
                if (f > best_far ||
                    (f == best_far && best_pin < pinned_.size() &&
                     (c > best_same || (c == best_same && pinned_[i].stamp > pinned_[best_pin].stamp)))) {
                    best_pin = i;
                    best_far = f;
                    best_same = c;
                } else if (f == at && at > 0 && best_pin == pinned_.size() && (f > 0)) {
                    best_pin = i;
                    best_same = c;
                }
            }
            // Auto-captured shared prefixes: longest match wins across slots_, pinned_, and auto_prefixes_;
            // ties prefer slots_ / explicit pinned_ over auto_prefixes_, and more recent stamp within auto_prefixes_.
            size_t best_auto = auto_prefixes_.size();
            int64_t best_auto_far = best_far, best_auto_same = 0;
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (i < skip_auto.size() && skip_auto[i]) continue;
                const int64_t c = common(auto_prefixes_[i].slot.seq, ids);
                const int64_t f = marked(auto_prefixes_[i].slot, c, n);
                if (f > best_auto_far ||
                    (f == best_auto_far && best_auto < auto_prefixes_.size() &&
                     (c > best_auto_same ||
                      (c == best_auto_same && auto_prefixes_[i].stamp > auto_prefixes_[best_auto].stamp)))) {
                    best_auto = i;
                    best_auto_far = f;
                    best_auto_same = c;
                } else if (f == best_far && best_far > 0 && best_auto == auto_prefixes_.size()) {
                    best_auto = i;
                    best_auto_same = c;
                }
            }
            // Dehydrated disk-backed conversations: longest match wins across all tiers; ties strictly prefer RAM.
            size_t best_disk = disk_convs_.size();
            const int64_t best_ram_or_auto = std::max(best_far, best_auto_far);
            int64_t best_disk_far = best_ram_or_auto, best_disk_same = 0;
            for (size_t i = 0; i < disk_convs_.size(); ++i) {
                const DiskConvEntry& d = disk_convs_[i];
                if (std::find(skip_disk_keys.begin(), skip_disk_keys.end(), d.key) != skip_disk_keys.end()) continue;
                const int64_t c = common(d.seq, ids);
                const int64_t f = marked_positions(d.mark_positions, c, n);
                if (f > best_disk_far ||
                    (f == best_disk_far && best_disk < disk_convs_.size() &&
                     (c > best_disk_same || (c == best_disk_same && d.stamp > disk_convs_[best_disk].stamp)))) {
                    best_disk = i;
                    best_disk_far = f;
                    best_disk_same = c;
                }
            }
            if (best_disk < disk_convs_.size() && best_disk_far > best_ram_or_auto) {
                if (disk_convs_[best_disk].pending) {
                    const uint64_t wait_key = disk_convs_[best_disk].key;
                    if (o_.wait_disk_conv) o_.wait_disk_conv(wait_key);
                    drain_disk_convs_locked();
                    for (size_t i = 0; i < disk_convs_.size(); ++i) {
                        if (disk_convs_[i].key == wait_key && disk_convs_[i].pending) {
                            disk_convs_.erase(disk_convs_.begin() + (std::ptrdiff_t) i);
                            break;
                        }
                    }
                    continue;
                }
                const uint64_t disk_key = disk_convs_[best_disk].key;
                const DiskConvLoad dr = restore_disk_conv(best_disk, best_disk_far);
                if (dr == DiskConvLoad::ok) {
                    arm_radix_fork(best_lcp, best_disk_far, n);
                    return best_disk_far;
                }
                if (dr == DiskConvLoad::cut) {
                    erase_disk_conv_by_key(disk_key);
                    slots_[cur_] = Slot{};
                    e_.reset();
                    return 0;
                }
                if (dr == DiskConvLoad::corrupt) {
                    erase_disk_conv_by_key(disk_key);
                    continue;
                }
                skip_disk_keys.push_back(disk_key);
                continue;
            }
            if (best_auto < auto_prefixes_.size() && best_auto_far > best_far) {
                if (auto_prefixes_[best_auto].disk_lazy) {
                    size_t idx = best_auto;
                    const DiskPrefixLoad hr = hydrate_disk_auto_prefix(idx);
                    if (hr == DiskPrefixLoad::corrupt) {
                        auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) best_auto);
                        if (best_auto < skip_auto.size())
                            skip_auto.erase(skip_auto.begin() + (std::ptrdiff_t) best_auto);
                        continue;
                    }
                    if (hr == DiskPrefixLoad::memory) {
                        if (best_auto < skip_auto.size()) skip_auto[best_auto] = true;
                        continue;
                    }
                    best_auto = idx;
                }
                auto_prefixes_[best_auto].stamp = clock_;
                const uint64_t cid = auto_prefixes_[best_auto].cow_id;
                const int64_t got = from_pinned(auto_prefixes_[best_auto].slot, best_auto_far, " (shared prefix)", cid);
                if (got > 0 || cid == 0) {
                    arm_radix_fork(best_lcp, got, n);
                    return got;
                }
                // The CoW mount failed: a disk-backed entry is read from its file in this same request, another
                // one is dropped.
                if (!auto_prefixes_[best_auto].disk_path.empty()) {
                    dehydrate_auto_entry(auto_prefixes_[best_auto]);
                } else {
                    cow_release(cid);
                    auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) best_auto);
                    if (best_auto < skip_auto.size()) skip_auto.erase(skip_auto.begin() + (std::ptrdiff_t) best_auto);
                }
                continue;
            }
            if (best_pin < pinned_.size() && best_far > at) {
#if STRATA_POLY_HAVE_DISK_STORE
                if (disk_ && disk_->enabled()) {
                    const DiskMatch dm = disk_->best(ids.data(), ids.size());
                    if (dm.tokens > best_far) {
                        const int64_t got = restore_from_disk(dm);
                        if (got > 0) {
                            arm_radix_fork(best_lcp, got, n);
                            return got;
                        }
                    }
                }
#endif
                pinned_[best_pin].stamp = clock_;
                if (best_auto < auto_prefixes_.size() && best_auto_far == best_far && best_far > 0)
                    auto_prefixes_[best_auto].stamp = clock_;
                const int64_t got = from_pinned(pinned_[best_pin].slot, best_far);
                arm_radix_fork(best_lcp, got, n);
                return got;
            }
            if (best_pin < pinned_.size() && best_far == at && at > 0) pinned_[best_pin].stamp = clock_;
            if (best_auto < auto_prefixes_.size() && best_auto_far == at && at > 0) auto_prefixes_[best_auto].stamp = clock_;
#if STRATA_POLY_HAVE_DISK_STORE
            if (disk_ && disk_->enabled()) {
                const DiskMatch dm = disk_->best(ids.data(), ids.size());
                if (dm.tokens > at) {
                    const int64_t got = restore_from_disk(dm);
                    if (got > 0) {
                        arm_radix_fork(best_lcp, got, n);
                        return got;
                    }
                    // The failed restore already cleared slots_[cur_] and reset
                    // the engine, so falling through would return a stale `at`
                    // on an empty engine. Read from the start instead; the
                    // pinned branch above is safe to fall through because
                    // from_pinned() rebuilds cur() from the pinned slot.
                    return 0;
                }
            }
#endif
            if (at == 0) {
                // nothing kept starts like this
                if (!cur().seq.empty() && park(slots_.size(), nullptr, true)) cur_ = take(cur_);
                slots_[cur_] = Slot{};
                e_.reset();
            } else if (best != cur_ || at < len(cur())) {
                constexpr int64_t kLinearTurnTailMax = 128;
                const Slot& target = slots_[best];
                const bool same_turn_tail = target.last_turn > 0 && at == target.last_turn &&
                                            same >= target.last_turn && target.prompt >= target.last_turn &&
                                            target.prompt - target.last_turn <= kLinearTurnTailMax;
                const bool linear_continue = same >= target.prompt || same_turn_tail;
                if (o_.radix_prefix && !linear_continue) reused_branch_ = at;
                if (best != cur_) enter(best, at);
                // The conversation is left at `at`.  If the prompt the client sent for it went on from there, the
                // client may send that again, so the conversation is parked and this one goes on in a copy.
                if (linear_continue || !branch(at)) cut(cur(), at);
                e_.load_state(state_at(cur(), at), at);
            }
            cur().stamp = clock_;
            arm_radix_fork(best_lcp, at, n);
            return at;
        }
    }

    /// One more checkpoint of the prompt resume() took up: where its chat's last turn begins, which the server
    /// knows from the template.  The chat's next request renders the conversation up to there as this one does,
    /// but this turn's header and reply not always in the same tokens (a template drops the reply's thinking), so
    /// the checkpoint before the prompt's last token is seldom where it goes on from.  A place the read does not
    /// pass adds none.
    void turn_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        turn_ = at;
        if (at > 0 && has_mark(cur(), at)) cur().last_turn = at;
    }

    /// One more checkpoint of the prompt resume() took up: where its static system/tools prefix ends.
    /// Strict no-op when auto_prefix_mib == 0 so the default path stays byte-identical.
    void prefix_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.auto_prefix_mib < 1) return;
        prefix_ = at;
        if (at > 0 && has_mark(cur(), at)) cur().last_prefix = at;
    }

    /// Explicit client cache breakpoints (up to 4) for the prompt resume() took up.
    /// Strict no-op when radix_prefix is false or checkpoints < 1 so the default path stays byte-identical.
    void extra_marks(const std::vector<int64_t>& marks) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        extra_marks_.clear();
        if (!o_.radix_prefix || o_.checkpoints < 1) return;
        for (int64_t p : marks)
            if (p > 0) extra_marks_.push_back(p);
        std::sort(extra_marks_.begin(), extra_marks_.end());
        extra_marks_.erase(std::unique(extra_marks_.begin(), extra_marks_.end()), extra_marks_.end());
        if (extra_marks_.size() > 4) extra_marks_.erase(extra_marks_.begin(), extra_marks_.end() - 4);
    }

    /// The dynamically armed Radix fork-point position once its checkpoint is captured on cur(), else -1.
    int64_t active_fork_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return (o_.radix_prefix && fork_ > 0 && has_mark(cur(), fork_)) ? fork_ : -1;
    }

    /// The checkpoint position reused/branched from `slots_` during resume() once confirmed on cur(), else -1.
    int64_t reused_branch_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return (o_.radix_prefix && reused_branch_ > 0 && has_mark(cur(), reused_branch_)) ? reused_branch_ : -1;
    }

    /// Diagnostic/test helper: the currently armed Radix fork-point position (-1 when none).
    int64_t armed_fork_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return fork_;
    }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    int64_t until_checkpoint(int64_t at, int64_t want) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1) return want;
        if (o_.every > 0) want = std::min(want, (at / o_.every + 1) * o_.every - at);
        if (turn_ > at) want = std::min(want, turn_ - at);
        if (prefix_ > at) want = std::min(want, prefix_ - at);
        if (fork_ > at) want = std::min(want, fork_ - at);
        for (int64_t p : extra_marks_)
            if (p > at) want = std::min(want, p - at);
        return want;
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.  Takes a checkpoint if one is
    /// due.  One sits before the last token of every prompt, so coming back to it leaves a token to read and the
    /// logits that come with it.
    void before(int64_t at, bool last) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1 || at < 1) return;
        const bool is_extra =
            !extra_marks_.empty() && std::binary_search(extra_marks_.begin(), extra_marks_.end(), at);
        if (!last && at != turn_ && at != prefix_ && at != fork_ && !is_extra &&
            (o_.every < 1 || at % o_.every != 0))
            return;
        if (const BlobPtr b = mark(at)) e_.save_state(b->data());
        if (at == turn_ && has_mark(cur(), at)) cur().last_turn = at;
        if (at == prefix_ && has_mark(cur(), at)) cur().last_prefix = at;
        if (at == fork_ && has_mark(cur(), at)) cur().last_fork = at;
    }

    /// For an engine that reads past checkpoints in one go, of n tokens from `at`: the checkpoints due after the
    /// read's first token.  `out` gets, for each, how many of the read's tokens come before it and where its
    /// state_bytes() go; null where no state is wanted, and the engine still breaks its work there as if one
    /// were.  The engine writes a state when it has it.  The checkpoints are the conversation's once read() has
    /// the read's tokens, and not at all when the read is given up (rewind()).
    ///
    /// A state is wanted for the checkpoints the conversation would still have, had each been taken in turn as
    /// before() takes one.  A long prompt has more due than are kept, and a state can be hundreds of MiB.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        out.clear();
        due_.clear();
        after_.clear();
        if (o_.checkpoints < 1) return;
        std::vector<int64_t> due;
        if (o_.every > 0)
            for (int64_t p = (at / o_.every + 1) * o_.every; p < at + n; p += o_.every) due.push_back(p);
        auto add_due = [&](int64_t pos) {
            if (pos > at && pos < at + n && !std::binary_search(due.begin(), due.end(), pos))
                due.insert(std::upper_bound(due.begin(), due.end(), pos), pos);
        };
        add_due(turn_);
        add_due(prefix_);
        add_due(fork_);
        for (int64_t p : extra_marks_) add_due(p);
        if (due.empty()) return;
        for (const Checkpoint& m : cur().marks) after_.push_back(m.pos);
        for (const int64_t p : due) {
            after_.push_back(p);
            while (after_.size() > (size_t) o_.checkpoints)
                after_.erase(after_.begin() + (std::ptrdiff_t) drop_for_current(after_));
        }
        const size_t due_bytes = raw_state_bytes_of();
        for (const int64_t p : due) {
            const bool stays = std::find(after_.begin(), after_.end(), p) != after_.end();
            due_.push_back({p, stays ? blob(due_bytes) : nullptr});
            out.emplace_back(p - at, due_.back().state ? due_.back().state->data() : nullptr);
        }
    }

    /// The engine has read these tokens.  A read that inside() was asked about is done with them, and its
    /// checkpoints take their places.
    void read(const int32_t* t, int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s.seq.insert(s.seq.end(), t, t + n);
        if (due_.empty()) return;
        const auto stays = [&](const Checkpoint& m) {
            return m.state && std::find(after_.begin(), after_.end(), m.pos) != after_.end();
        };
        if (!needs_state_compaction()) {
            std::vector<Checkpoint> marks;
            for (const Checkpoint& m : s.marks)
                if (stays(m)) marks.push_back(m);
            for (const Checkpoint& m : due_)
                if (stays(m)) marks.push_back(m);
            s.marks = std::move(marks);
        } else {
            // Drop non-staying old marks first, then compact each staying raw due mark through idle h_state_
            // scratch and free its raw blob BEFORE allocating the compact BF16 blob (peak <= F32 peak).
            std::vector<Checkpoint> kept_old;
            for (Checkpoint& m : s.marks)
                if (stays(m)) kept_old.push_back(std::move(m));
            s.marks = std::move(kept_old);
            for (Checkpoint& m : due_) {
                if (!stays(m)) {
                    m.state.reset();
                    continue;
                }
                if constexpr (detail::HasRawStateApi<E>::value) {
                    e_.pack_state_stage(m.state->data());
                    m.state.reset();
                    BlobPtr compact = blob(e_.state_bytes());
                    if (compact) {
                        e_.pack_state_take(compact->data());
                        s.marks.push_back({m.pos, std::move(compact)});
                    }
                }
            }
        }
        if (turn_ > 0 && has_mark(s, turn_)) s.last_turn = turn_;
        if (prefix_ > 0 && has_mark(s, prefix_)) s.last_prefix = prefix_;
        if (fork_ > 0 && has_mark(s, fork_)) s.last_fork = fork_;
        due_.clear();
    }

    /// A read was given up part way: what it left in the engine is not the conversation's, and the checkpoints
    /// inside it are not taken.  The conversation goes back to its last checkpoint, which the engine is left
    /// at, or is forgotten when it has none.  Returns where the conversation is then.
    int64_t rewind() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        due_.clear();
        fork_ = -1;
        reused_branch_ = -1;
        extra_marks_.clear();
        Slot& s = cur();
        if (s.marks.empty()) {
            slots_[cur_] = Slot{};
            e_.reset();
            return 0;
        }
        const int64_t at = s.marks.back().pos;
        cut(s, at);
        e_.load_state(s.marks.back().state->data(), at);
        return at;
    }
    /// The first n tokens of the conversation are the prompt the client sent.
    void prompt_was(int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        cur().prompt = std::min(n, len(cur()));
    }
    /// After an engine error: the conversation being read is lost.  The caller resets the engine.
    void drop() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        slots_[cur_] = Slot{};
        due_.clear();
        fork_ = -1;
        reused_branch_ = -1;
        extra_marks_.clear();
    }

    /// A change that makes every held sequence stale (a control-vector switch): forget all of them, not just the
    /// current one, so resume() cannot restore a state computed with the other setting.  The caller resets the engine.
    void drop_all() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (auto& s : slots_) s = Slot{};
        pinned_.clear();
        due_.clear();
        after_.clear();
        fork_ = -1;
        reused_branch_ = -1;
        extra_marks_.clear();
    }


    /// The engine's sequence is about to hold another conversation, read elsewhere (a batch slot's copy): the one
    /// it holds is parked, as resume() parks it, or forgotten.  adopt() then says what it holds.
    void leave() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!cur().seq.empty() && park(slots_.size(), nullptr, true)) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        due_.clear();
        fork_ = -1;
        reused_branch_ = -1;
        extra_marks_.clear();
    }
    /// The engine holds `seq` now, with the state at its end: a prompt that goes on from there reads none of it.
    void adopt(std::vector<int32_t> seq) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s = Slot{};
        s.seq = std::move(seq);
        s.prompt = len(s);
        s.stamp = ++clock_;
    }

    // A session file's part of the conversation in the engine, to come back to in another run of the engine
    // (SAVE and RESTORE in main.cpp, which bind the file to the model and hash it).  The bytes, in order: a Saved,
    // the tokens, each checkpoint's position and state with the state at the conversation's end as the last,
    // then the rows in pieces of Saved::piece_rows rows, each as the engine's save_rows() writes it.
    //
    // Of the conversation's checkpoints a file has the last two: where its last turn began and the end of its
    // prompt, which is where its next turn goes on from when not from its end.  A state is 63 MiB of Qwen3.6's,
    // and with all of them the file of a 24K conversation was half states.  An edit before those two is read
    // from the start after a restore.
    struct Saved {
        uint64_t row_bytes, state_bytes, tokens, prompt, marks, piece_rows;
    };
    /// What save() writes for the conversation as it stands; 0: the engine holds none.
    uint64_t save_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slot_save_bytes(cur());
    }
    /// put(data, bytes) gets save_bytes() bytes, the rows in pieces of `piece` bytes at most, and returns false
    /// to stop.  The engine must be at the conversation's end.  The conversation stays as it is.  False: put
    /// stopped, or there was no memory for a piece.
    template<class Put>
    bool save(size_t piece, Put&& put) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        const int64_t n = len(s);
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) n, (uint64_t) s.prompt, marks_saved(s), (uint64_t) per};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max((size_t) per * row, state)]);
        if (n < 1 || !buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) n * 4)) return false;
        for (size_t k = first_saved(s); k < s.marks.size(); ++k) {
            const Checkpoint& m = s.marks[k];
            if (!m.state->data() || !put(&m.pos, 8) || !put(m.state->data(), state)) return false;
        }
        if (!at_end(s)) {
            e_.save_state(buf.get());
            if (!put(&n, 8) || !put(buf.get(), state)) return false;
        }
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    /// What save_prefix(at, ...) writes for the first `at` tokens of cur(); 0 when cur() cannot save [0..at).
    uint64_t prefix_save_bytes(int64_t at, size_t /*piece*/ = 0) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (at < 1 || len(s) < at) return 0;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return 0;
        const std::vector<const Checkpoint*> marks = prefix_marks(s, at);
        if (marks.empty()) return 0;
        const uint64_t n = (uint64_t) at;
        return sizeof(Saved) + n * 4 + (uint64_t) marks.size() * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    /// Sibling of save() writing ONLY [0..at) of cur() (endpoint mark at `at` only).
    template<class Put>
    bool save_prefix(int64_t at, size_t piece, Put&& put) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (at < 1 || len(s) < at) return false;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const std::vector<const Checkpoint*> marks = prefix_marks(s, at);
        if (marks.empty()) return false;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) at, (uint64_t) at, (uint64_t) marks.size(), (uint64_t) per};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max<size_t>((size_t) per * row, 1)]);
        if (!buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) at * 4)) return false;
        for (const Checkpoint* m : marks) {
            const uint8_t* data = m->state->data();
            if (!data || !put(&m->pos, 8) || !put(data, state)) return false;
        }
        for (int64_t first = 0; first < at; first += per) {
            const int64_t m = std::min(per, at - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    /// Immutable self-contained snapshot of [0..at) for off-thread disk persistence (zero-copy via deferred
    /// Spill::ReadPin on the writer thread when cur()'s rows are already captured in s.rows, falling back to an
    /// on-thread row copy when absent).
    struct PrefixDiskSnapshot {
        Saved head{};
        uint64_t body_bytes = 0;
        std::vector<int32_t> tokens;
        struct MarkSlice {
            int64_t pos = 0;
            std::shared_ptr<const Spill> blob;
        };
        struct RowSlice {
            std::shared_ptr<const Spill> blob;
            size_t byte_offset = 0;
            size_t byte_len = 0;
        };
        std::vector<MarkSlice> marks;
        std::vector<RowSlice> row_slices;
        std::vector<uint8_t> copied_rows;

        bool valid() const noexcept {
            if (body_bytes == 0 || head.tokens == 0 || marks.empty() || marks.size() != head.marks) return false;
            const size_t state_b = static_cast<size_t>(head.state_bytes);
            for (const auto& m : marks) {
                if (!m.blob || m.blob->bytes() < state_b) return false;
            }
            for (const auto& rs : row_slices) {
                if (rs.byte_len > 0 &&
                    (!rs.blob || rs.byte_offset > rs.blob->bytes() || rs.byte_len > rs.blob->bytes() - rs.byte_offset))
                    return false;
            }
            return true;
        }
        void release_payload() noexcept {
            marks.clear();
            row_slices.clear();
            std::vector<uint8_t>().swap(copied_rows);
        }
    };

    /// Capture an immutable snapshot of [0..at) on the request thread so a background writer can serialize, hash,
    /// write, and fsync without touching Engine or Conversations state.
    bool capture_prefix_snapshot(int64_t at, size_t piece, PrefixDiskSnapshot& out) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        out = PrefixDiskSnapshot{};
        const Slot& s = cur();
        if (at < 1 || len(s) < at) return false;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const std::vector<const Checkpoint*> marks = prefix_marks(s, at);
        if (marks.empty()) return false;

        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        out.head = Saved{row, state, (uint64_t) at, (uint64_t) at, (uint64_t) marks.size(), (uint64_t) per};
        out.body_bytes =
            sizeof(Saved) + (uint64_t) at * 4 + (uint64_t) marks.size() * (8 + state) + (uint64_t) at * row;
        out.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);

        out.marks.reserve(marks.size());
        for (const Checkpoint* m : marks) {
            if (!m || !m->state || m->state->bytes() < state) return false;
            out.marks.push_back({m->pos, m->state});
        }

        // Fast zero-copy path: retain existing immutable s.rows blobs if they contiguously cover [0..at).
        // Spill::ReadPin is deferred to the background writer thread so cold blobs never fault on the main thread.
        int64_t covered = 0;
        out.row_slices.reserve(s.rows.size());
        for (const Rows& r : s.rows) {
            if (covered >= at) break;
            if (!r.blob || r.keep <= 0 || r.first != covered) {
                covered = -1;
                break;
            }
            const int64_t take = std::min(r.keep, at - covered);
            const size_t bytes = (size_t) take * row;
            if (r.blob->bytes() < bytes) {
                covered = -1;
                break;
            }
            out.row_slices.push_back({r.blob, 0, bytes});
            covered += take;
        }
        if (covered == at) return true;

        // Fallback (when s.rows does not contiguously cover [0..at)): copy rows on request thread so worker never touches Engine.
        out.row_slices.clear();
        const size_t total_row_bytes = (size_t) at * row;
        try {
            out.copied_rows.resize(total_row_bytes);
        } catch (const std::bad_alloc&) {
            out = PrefixDiskSnapshot{};
            return false;
        }
        for (int64_t first = 0; first < at; first += per) {
            const int64_t m = std::min(per, at - first);
            e_.save_rows(first, m, out.copied_rows.data() + (size_t) first * row);
        }
        return true;
    }
    /// What save() wrote, `bytes` of it from get(data, bytes), becomes the conversation in the engine, with its
    /// checkpoints.  The one that was there is parked if it can be.  The caller that then finds the bytes were
    /// not the saved ones (a hash) calls drop() and resets the engine.
    template<class Get>
    Restored restore(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
        if (!buf) return Restored::memory;
        // from here the engine holds the file's conversation, or none
        leave();
        e_.reset();
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            if (!get(buf.get(), (size_t) m * row)) {
                e_.reset();
                return Restored::cut;
            }
            e_.load_rows(buf.get(), first, m, first, m);
        }
        e_.load_state(in.marks.back().state->data(), n);
        while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 0)) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
            in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        in.prompt = (int64_t) head.prompt;
        in.stamp = ++clock_;
        slots_[cur_] = std::move(in);
        return Restored::ok;
    }

    struct PinInfo {
        std::string name;
        int64_t tokens = 0;
        size_t bytes = 0;
        bool resident = true;
    };
    struct PinDiskInfo {
        std::string path;
        uint64_t size = 0;
        int64_t mtime_ns = 0;
        bool verified = false;
    };

    /// What save() wrote becomes the anonymous pinned conversation (`""`), in place of one pinned before: a system
    /// prompt that every chat starts with, read once.
    template<class Get>
    Restored pin(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pin_named("", true, bytes, most, piece, std::forward<Get>(get));
    }
    /// Pin what save() wrote under `name` beside the conversation cache (resident in RAM when `resident` is true).
    template<class Get>
    Restored pin_named(const std::string& name, bool resident, uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named(name);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            const BlobPtr b = blob((size_t) m * row);
            if (!b) return Restored::memory;
            if (!get(b->data(), (size_t) m * row)) return Restored::cut;
            in.rows.push_back({b, first, m, m});
        }
        in.prompt = n;
        if (!fit_pins(name, slot_bytes(in))) return Restored::memory;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Capture the current conversation in the engine into a named pinned slot (`name` must be non-empty).
    /// Idempotent when `name` already holds the exact same tokens with a valid end checkpoint and saved rows
    /// (upgrades spill -> resident and downgrades resident -> spill in place with zero save_state/save_rows calls).
    Restored pin_current(const std::string& name, bool resident = true, bool* reused = nullptr,
                         PinDiskInfo* existing_disk = nullptr) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (reused) *reused = false;
        if (existing_disk) *existing_disk = PinDiskInfo{};
        if (name.empty()) return Restored::other;
        Slot& s = cur();
        const int64_t n = len(s);
        if (n < 1) return Restored::other;
        for (PinnedEntry& p : pinned_) {
            if (p.name != name) continue;
            if (len(p.slot) == n &&
                std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin()) &&
                has_mark(p.slot, n) && saved(p.slot) == n) {
                if (p.resident == resident) {
                    p.stamp = ++clock_;
                    if (reused) *reused = true;
                    if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                    return Restored::ok;
                }
                if (!p.resident && resident) {
                    struct PinRollback {
                        std::vector<const Blob*> blobs;
                        bool committed = false;
                        ~PinRollback() {
                            if (!committed)
                                for (const Blob* b : blobs) b->unpin_ram();
                        }
                    } guard;
                    guard.blobs.reserve(p.slot.marks.size() + p.slot.rows.size());
                    for (const Checkpoint& m : p.slot.marks) {
                        if (!m.state) continue;
                        const bool was_pinned = is_resident_pinned(m.state.get());
                        if (!m.state->pin_ram()) return Restored::memory;
                        if (!was_pinned) guard.blobs.push_back(m.state.get());
                    }
                    for (const Rows& r : p.slot.rows) {
                        if (!r.blob) continue;
                        const bool was_pinned = is_resident_pinned(r.blob.get());
                        if (!r.blob->pin_ram()) return Restored::memory;
                        if (!was_pinned) guard.blobs.push_back(r.blob.get());
                    }
                    guard.committed = true;
                    p.resident = true;
                    p.stamp = ++clock_;
                    if (reused) *reused = true;
                    if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                    return Restored::ok;
                }
                // p.resident && !resident: downgrade in place without re-saving state/rows.
                p.resident = false;
                release_unpinned_blobs(p.slot);
                p.stamp = ++clock_;
                if (reused) *reused = true;
                if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                return Restored::ok;
            }
            break;
        }
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        const bool need_end = !at_end(s);
        size_t need = 0;
        for (const Checkpoint& m : s.marks)
            if (!is_pinned_excluding(m.state.get(), name)) need += m.state->bytes();
        if (need_end) need += state;
        for (const Rows& r : s.rows)
            if (!is_pinned_excluding(r.blob.get(), name)) need += r.blob->bytes();
        if (from < n) need += (size_t) (n - from) * row;
        if (!fit_pins(name, need)) return Restored::memory;

        const BlobPtr end_mark = need_end ? blob(state) : nullptr;
        if (need_end && !end_mark) return Restored::memory;
        const BlobPtr tail = from < n ? blob((size_t) (n - from) * row) : nullptr;
        if (from < n && !tail) return Restored::memory;

        if (end_mark) e_.save_state(end_mark->data());
        if (tail) {
            e_.save_rows(from, n - from, tail->data());
            s.rows.push_back({tail, from, n - from, n - from});
        }
        Slot in;
        in.seq = s.seq;
        in.prompt = n;
        in.marks = s.marks;
        if (end_mark) in.marks.push_back({n, end_mark});
        in.rows = s.rows;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        unpin_named(name);
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Record the persisted `.bin` path and fingerprint on an existing pinned entry so repeated PIN_CUR can skip
    /// redundant disk writes; clears any other pinned entry that previously referenced the same path.
    void set_pinned_disk_path(const std::string& name, const std::string& path, uint64_t size = 0,
                              int64_t mtime_ns = 0, bool verified = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (PinnedEntry& p : pinned_) {
            if (p.name == name) {
                p.disk_path = path;
                p.disk_size = verified ? size : 0;
                p.disk_mtime_ns = verified ? mtime_ns : 0;
                p.disk_verified = verified && !path.empty() && size > 0;
            } else if (!path.empty() && p.disk_path == path) {
                p.disk_path.clear();
                p.disk_size = 0;
                p.disk_mtime_ns = 0;
                p.disk_verified = false;
            }
        }
    }
    /// Invalidate persisted disk metadata on any pinned entry referencing `path` (e.g. after SAVE / unlink).
    void invalidate_pinned_disk_path(const std::string& path) {
        if (path.empty()) return;
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (PinnedEntry& p : pinned_) {
            if (p.disk_path == path) {
                p.disk_path.clear();
                p.disk_size = 0;
                p.disk_mtime_ns = 0;
                p.disk_verified = false;
            }
        }
    }
    /// Count blobs in pinned slot `name` currently locked in RAM (for tests and diagnostics).
    size_t pinned_ram_blobs(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_) {
            if (p.name != name) continue;
            size_t n = 0;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state && m.state->is_pinned_ram()) ++n;
            for (const Rows& r : p.slot.rows)
                if (r.blob && r.blob->is_pinned_ram()) ++n;
            return n;
        }
        return 0;
    }
    /// Automatically capture the first `at` tokens of the current conversation as a Spill-backed shared prefix.
    /// Explicit `pinned_` entries are never evicted; only `auto_prefixes_` is LRU-managed within `auto_prefix_mib`,
    /// `auto_prefix_slots`, and `auto_prefix_admit`.
    /// When `captured_new` is non-null, it is set to true ONLY when a brand-new auto-prefix entry (or an unpersisted
    /// lazy entry) is captured.  When `existing_disk_path` is non-null, it receives any already-attached disk path.
    Restored pin_auto_prefix(int64_t at, bool* captured_new = nullptr, std::string* existing_disk_path = nullptr,
                             bool* matched_explicit_pin = nullptr) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (captured_new) *captured_new = false;
        if (existing_disk_path) existing_disk_path->clear();
        if (matched_explicit_pin) *matched_explicit_pin = false;
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1 || at < o_.auto_prefix_min) return Restored::other;
        Slot& s = cur();
        if (len(s) < at) return Restored::other;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return Restored::other;
        prune_dead_cow_locked();
        for (PinnedEntry& p : pinned_) {
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin()) &&
                has_mark(p.slot, at)) {
                p.stamp = ++clock_;
                if (matched_explicit_pin) *matched_explicit_pin = true;
                return Restored::ok;
            }
        }
        size_t lazy_idx = auto_prefixes_.size();
        for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
            PinnedEntry& p = auto_prefixes_[i];
            if (len(p.slot) != at || !std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin())) continue;
            if (!p.disk_lazy && has_mark(p.slot, at)) {
                p.stamp = ++clock_;
                if (existing_disk_path) *existing_disk_path = p.disk_path;
                return Restored::ok;
            }
            if (p.disk_lazy) {
                lazy_idx = i;
                break;
            }
        }
        if (!has_mark(s, at)) return Restored::other;

        // BasinKV paged pool: a copy-on-write snapshot of the engine's rows instead of a host copy of them. The
        // entry keeps its checkpoints and no rows; a shared-prefix file is still written from the engine's rows.
        if (cow_supported()) {
            const Restored r = pin_auto_prefix_cow(s, at, lazy_idx, captured_new, existing_disk_path);
            if (r != Restored::other) return r;
        }
        const size_t row = e_.row_bytes();
        const int64_t saved_from = saved(s);
        const size_t tail_bytes = saved_from < at ? (size_t) (at - saved_from) * row : 0;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        if (tail_bytes > budget) return Restored::memory;
        const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
        if (auto_admit && !auto_admit(tail_bytes)) return Restored::memory;

        std::vector<const Blob*> cur_blobs;
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) cur_blobs.push_back(m.state.get());
        for (const Rows& r : s.rows)
            if (r.first < at && r.blob) cur_blobs.push_back(r.blob.get());
        std::sort(cur_blobs.begin(), cur_blobs.end());
        cur_blobs.erase(std::unique(cur_blobs.begin(), cur_blobs.end()), cur_blobs.end());

        size_t* keep_ptr = lazy_idx < auto_prefixes_.size() ? &lazy_idx : nullptr;
        if (!fit_auto_pins(cur_blobs, tail_bytes, keep_ptr)) return Restored::memory;

        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            // the engine cannot save the rows now (its paged cold pool is short): no capture this time
            if (saved_from < at && !e_.prepare_save_rows(at)) return Restored::memory;
        }
        const BlobPtr tail = saved_from < at ? blob(tail_bytes) : nullptr;
        if (saved_from < at && !tail) return Restored::memory;

        if (tail) {
            e_.save_rows(saved_from, at - saved_from, tail->data());
            s.rows.push_back({tail, saved_from, at - saved_from, at - saved_from});
        }
        Slot in;
        in.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
        in.prompt = at;
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) in.marks.push_back(m);
        for (const Rows& r : s.rows)
            if (r.first < at && r.blob) in.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        const size_t entry_bytes = slot_bytes(in);
        if (keep_ptr) {
            PinnedEntry& entry = auto_prefixes_[lazy_idx];
            cow_release(entry.cow_id);
            entry.cow_id = 0;
            entry.slot = std::move(in);
            entry.disk_lazy = false;
            entry.stamp = ++clock_;
            if (existing_disk_path) *existing_disk_path = entry.disk_path;
            if (captured_new) *captured_new = entry.disk_path.empty();
        } else {
            PinnedEntry entry;
            entry.resident = false;
            entry.stamp = ++clock_;
            entry.slot = std::move(in);
            entry.disk_lazy = false;
            auto_prefixes_.push_back(std::move(entry));
            if (captured_new) *captured_new = true;
        }
        if (o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: shared prefix cache: captured %lld tokens (%zu MiB); slots=%zu bytes=%zu MiB\n",
                         (long long) at, entry_bytes >> 20, auto_prefixes_.size(), auto_prefix_bytes_locked() >> 20);
        }
        return Restored::ok;
    }
    /// Register an on-disk persisted shared prefix for lazy on-demand hydration (0 RAM/Spill bytes while lazy).
    bool register_disk_auto_prefix(std::vector<int32_t> tokens, std::string disk_path, size_t approx_bytes) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1 || disk_path.empty()) return false;
        const int64_t at = (int64_t) tokens.size();
        if (at < o_.auto_prefix_min) return false;
        for (int32_t t : tokens)
            if (t < 0) return false;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        if (approx_bytes > budget) return false;
        for (const PinnedEntry& p : pinned_)
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), tokens.begin()) &&
                has_mark(p.slot, at))
                return false;
        for (PinnedEntry& p : auto_prefixes_) {
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), tokens.begin())) {
                if (p.disk_path.empty()) p.disk_path = std::move(disk_path);
                return true;
            }
        }
        if (auto_prefixes_.size() >= (size_t) o_.auto_prefix_slots) return false;
        const uint64_t st = ++clock_;
        Slot lazy_slot;
        lazy_slot.seq = std::move(tokens);
        lazy_slot.prompt = at;
        lazy_slot.marks.push_back({at, nullptr});
        lazy_slot.stamp = st;
        PinnedEntry entry;
        entry.resident = false;
        entry.stamp = st;
        entry.slot = std::move(lazy_slot);
        entry.disk_path = std::move(disk_path);
        entry.disk_lazy = true;
        auto_prefixes_.push_back(std::move(entry));
        return true;
    }
    /// Record the persisted `.bin` path on an existing auto-prefix entry so clear_auto_prefixes() dehydrates it cleanly.
    bool attach_auto_prefix_disk_path(int64_t at, const std::vector<int32_t>& prefix_tokens, std::string disk_path) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (at < 1 || (int64_t) prefix_tokens.size() < at || disk_path.empty()) return false;
        for (PinnedEntry& p : auto_prefixes_) {
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), prefix_tokens.begin())) {
                p.disk_path = std::move(disk_path);
                return true;
            }
        }
        return false;
    }
    size_t auto_prefix_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return auto_prefixes_.size();
    }
    size_t auto_prefix_disk_lazy_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        size_t n = 0;
        for (const PinnedEntry& p : auto_prefixes_)
            if (p.disk_lazy) ++n;
        return n;
    }
    std::vector<std::string> auto_prefix_disk_paths() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<std::string> out;
        out.reserve(auto_prefixes_.size());
        for (const PinnedEntry& p : auto_prefixes_)
            if (!p.disk_path.empty()) out.push_back(p.disk_path);
        return out;
    }
    int64_t auto_prefix_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : auto_prefixes_) total += len(p.slot);
        return total;
    }
    size_t auto_prefix_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return auto_prefix_bytes_locked();
    }
    void clear_auto_prefixes() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (auto_prefixes_.empty()) return;
        const size_t bytes = auto_prefix_bytes_locked();
        size_t erased = 0, dehydrated = 0;
        for (auto it = auto_prefixes_.begin(); it != auto_prefixes_.end();) {
            if (!it->disk_path.empty()) {
                if (!it->disk_lazy) {
                    dehydrate_auto_entry(*it);
                    ++dehydrated;
                }
                ++it;
            } else {
                cow_release(it->cow_id);
                it = auto_prefixes_.erase(it);
                ++erased;
            }
        }
        if (o_.log && (erased > 0 || dehydrated > 0)) {
            if (dehydrated == 0) {
                std::fprintf(o_.log, "strata-poly: shared prefix cache: cleared %zu entries (%zu MiB)\n",
                             erased, bytes >> 20);
            } else {
                std::fprintf(o_.log,
                             "strata-poly: shared prefix cache: cleared %zu entries, dehydrated %zu disk-backed entries (%zu MiB)\n",
                             erased, dehydrated, bytes >> 20);
            }
        }
    }
    void unpin() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named("");
    }
    bool unpin_named(const std::string& name) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < pinned_.size(); ++i) {
            if (pinned_[i].name != name) continue;
            PinnedEntry old = std::move(pinned_[i]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) i);
            release_unpinned_blobs(old);
            return true;
        }
        return false;
    }
    void unpin_all() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        auto old = std::move(pinned_);
        pinned_.clear();
        for (const PinnedEntry& p : old) release_unpinned_blobs(p);
    }
    size_t pinned_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_.size();
    }
    /// Total tokens across all pinned slots (0: none), or one slot's tokens when named.
    int64_t pinned_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : pinned_) total += len(p.slot);
        return total;
    }
    int64_t pinned_tokens(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return len(p.slot);
        return 0;
    }
    size_t pinned_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_bytes_excluding(nullptr);
    }
    size_t pinned_bytes(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return slot_bytes(p.slot);
        return 0;
    }
    std::vector<PinInfo> pinned_info() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<PinInfo> out;
        out.reserve(pinned_.size());
        for (const PinnedEntry& p : pinned_)
            out.push_back({p.name, len(p.slot), slot_bytes(p.slot), p.resident});
        return out;
    }

    /// Between requests: what the parked conversations hold leaves the process.  On the laptop four parked
    /// conversations of Qwen3.6 held 1.1 to 1.7 GB, one of 29K tokens 1.05 GB.  The one in the engine keeps its
    /// states in memory: every request saves one (63 MB of Qwen3.6's), and the next request most likely goes on
    /// from it, so written to the disk it would mostly be read back at once.  Resident pinned prefixes stay hot in
    /// Host RAM.
    void release() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_) continue;
            for (const Checkpoint& m : slots_[i].marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : slots_[i].rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : pinned_) {
            if (p.resident) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state && !is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (r.blob && !is_resident_pinned(r.blob.get())) r.blob->release();
        }
    }

    /// Register a persisted on-disk conversation discovered at startup for fast lazy restore (0 blob RAM).
    bool register_disk_conv(uint64_t key, std::vector<int32_t> tokens, int64_t prompt,
                            std::vector<int64_t> mark_positions, std::string disk_path) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (tokens.empty() || (int64_t) tokens.size() < o_.park_min || mark_positions.empty() || disk_path.empty())
            return false;
        if (mark_positions.back() != (int64_t) tokens.size()) return false;
        for (int32_t t : tokens)
            if (t < 0) return false;
        const int64_t last_mark = mark_positions.back();
        upsert_disk_conv_locked(key, std::move(tokens), std::min<int64_t>(prompt, last_mark),
                                std::move(mark_positions), std::move(disk_path), /*pending=*/false);
        return true;
    }

    void drain_completed_disk_convs() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_disk_convs_locked();
    }

    size_t disk_conv_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_convs_.size();
    }
    size_t disk_spills() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_spills_;
    }
    size_t disk_restores() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_restores_;
    }
    std::vector<std::string> disk_conv_paths() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_conv_paths_locked();
    }

    /// Evicts LRU parked conversations (never cur_ and never pinned_) until o_.available() + pending_spill >= min_free_bytes
    /// or no parked conversations remain.  No-op when o_.available is unset or returns nullopt.
    size_t evict_to_ram_budget(uint64_t min_free_bytes) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!o_.available) return 0;
        drain_disk_convs_locked();
        const size_t held_before = held(slots_.size()).bytes;
        size_t evicted = 0;
        uint64_t last_avail = 0;
        size_t sync_spills = 0;   // cap at 1 sync spill per call to bound decode token stall
        for (;;) {
            const std::optional<uint64_t> avail = o_.available();
            if (!avail) break;
            bool any_heap_parked = false;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i != cur_ && !slots_[i].seq.empty() && slot_has_heap(slots_[i])) {
                    any_heap_parked = true;
                    break;
                }
            }
            const uint64_t pending =
                any_heap_parked
                    ? (o_.pending_disk_conv_heap_bytes
                           ? (uint64_t) o_.pending_disk_conv_heap_bytes()
                           : (o_.pending_disk_conv_bytes ? (uint64_t) o_.pending_disk_conv_bytes() : 0))
                    : (o_.pending_disk_conv_bytes ? (uint64_t) o_.pending_disk_conv_bytes() : 0);
            const uint64_t eff_avail = (*avail > UINT64_MAX - pending) ? UINT64_MAX : (*avail + pending);
            if (eff_avail >= min_free_bytes) break;
            last_avail = *avail;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == cur_ || slots_[i].seq.empty()) continue;
                if (any_heap_parked && !slot_has_heap(slots_[i])) continue;
                if (out == slots_.size() || slots_[i].stamp < slots_[out].stamp) out = i;
            }
            if (out == slots_.size()) break;
#if STRATA_POLY_HAVE_DISK_STORE
            if (prefault_) prefault_->drain();
            if (disk_ && disk_->enabled()) {
                spill_slot_to_disk_async(slots_[out], out);
            } else
#endif
            if (o_.spill_disk_conv) {
                if (slot_has_heap(slots_[out])) {
                    // Never async-ReadPin heap-resident blobs under RAM pressure: at most 1 non-blocking sync spill,
                    // then immediately clear slot so heap RAM frees right away; drop further heap victims.
                    if (sync_spills < 1 && spill_slot_to_disk(out, /*sync_heap=*/true, /*nonblocking_io=*/true))
                        ++sync_spills;
                } else {
                    (void) spill_slot_to_disk(out, /*sync_heap=*/false, /*nonblocking_io=*/false);
                }
            }
            slots_[out] = Slot{};
            ++evictions_;
            ++evicted;
        }
        if (evicted > 0 && o_.log) {
            const Held h = held(slots_.size());
            const size_t freed_bytes = held_before > h.bytes ? held_before - h.bytes : 0;
            std::fprintf(o_.log,
                         "strata-poly: conversation cache: evicted %zu parked (%zu MiB) for host RAM "
                         "(avail=%llu MiB < floor=%llu MiB); parked=%zu bytes=%zu evictions=%zu\n",
                         evicted, freed_bytes >> 20, (unsigned long long) (last_avail >> 20),
                         (unsigned long long) (min_free_bytes >> 20), h.count, h.bytes, evictions_);
        }
        return evicted;
    }

    /// The parked conversations, the bytes they hold, and how many were pushed out so far.
    size_t parked() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).count;
    }
    size_t parked_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).bytes;
    }
    size_t evictions() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return evictions_;
    }

    struct FlushResult {
        size_t flushed = 0;
        size_t skipped = 0;
        bool timed_out = false;
    };

    /// Whether `cur_` is non-empty and a token prefix of `seq` (used by `--batch` `FLUSH_CACHE` to avoid
    /// flushing a redundant pure-prompt prefix on `seq 0` right after flushing a full idle batch slot).
    bool current_is_prefix_of(const std::vector<int32_t>& seq) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (s.seq.empty() || s.seq.size() > seq.size()) return false;
        return std::equal(s.seq.begin(), s.seq.end(), seq.begin());
    }

    /// Persist completed conversations currently resident in VRAM (`cur_`) and RAM (`parked`) to the
    /// active conversation disk tier (`--conversation-cache-disk-dir` `.bcs` block store and/or
    /// legacy `--conversation-cache-dir` `POLYCNV1` store) without evicting or mutating live state.
    /// Most recently used conversations are saved first so bounded shutdown flushes keep the hottest sessions.
    FlushResult flush_to_disk(int64_t timeout_ms = 0, bool skip_current = false, bool drain_disk_tier = true) {
        FlushResult out;
        const bool has_deadline = timeout_ms > 0;
        const Clock::time_point deadline =
            has_deadline ? (Clock::now() + std::chrono::milliseconds(timeout_ms)) : Clock::time_point{};
        const auto expired = [&]() { return has_deadline && Clock::now() >= deadline; };
#if STRATA_POLY_HAVE_DISK_STORE
        const auto remaining_ms = [&]() -> int64_t {
            if (!has_deadline) return 0;
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            return left > 0 ? left : 0;
        };
        DiskConversationStore* drain_disk = nullptr;
#else
        (void) drain_disk_tier;
#endif
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            drain_disk_convs_locked();
            const bool has_legacy = bool(o_.spill_disk_conv || o_.spill_disk_conv_direct);
            bool has_disk_store = false;
#if STRATA_POLY_HAVE_DISK_STORE
            has_disk_store = (disk_ && disk_->enabled());
            if (has_disk_store) drain_disk = disk_.get();
#endif
            if (!has_legacy && !has_disk_store) return out;

            const int64_t legacy_min = std::max<int64_t>(o_.park_min, 1);
            const int64_t disk_min = std::max<int64_t>(o_.disk_min_tokens, 1);
            const auto eligible = [&](int64_t n) {
                return (has_legacy && n >= legacy_min) || (has_disk_store && n >= disk_min);
            };

            // 1. Current VRAM conversation (`cur_`, bound on sequence 0), unless already covered by a flushed batch slot.
            if (!skip_current) {
                const Slot& s = cur();
                const int64_t n = len(s);
                if (eligible(n)) {
                    if (expired()) {
                        out.timed_out = true;
                        ++out.skipped;
                    } else {
                        bool ok = false;
                        if (has_legacy && n >= legacy_min) {
                            ok = spill_current_for_flush_sync(s) || ok;
                        }
#if STRATA_POLY_HAVE_DISK_STORE
                        if (has_disk_store && n >= disk_min) {
                            ok = flush_bound_to_disk_store_locked(s.seq, s.prompt, &s) || ok;
                        }
#endif
                        if (ok) ++out.flushed;
                        else ++out.skipped;
                    }
                }
            }

            // 2. Parked RAM conversations, ordered most-recently-used first.
            std::vector<size_t> parked_idxs;
            parked_idxs.reserve(slots_.size());
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i != cur_ && eligible(len(slots_[i]))) parked_idxs.push_back(i);
            }
            std::sort(parked_idxs.begin(), parked_idxs.end(),
                      [&](size_t a, size_t b) { return slots_[a].stamp > slots_[b].stamp; });
            for (size_t idx : parked_idxs) {
                if (expired()) {
                    out.timed_out = true;
                    ++out.skipped;
                    continue;
                }
                const int64_t n = len(slots_[idx]);
                bool ok = false;
                if (has_legacy && n >= legacy_min) {
                    ok = spill_slot_to_disk(idx, /*sync_heap=*/true, /*nonblocking_io=*/false) || ok;
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (has_disk_store && n >= disk_min) {
                    ok = flush_parked_to_disk_store_locked(idx) || ok;
                }
#endif
                if (ok) ++out.flushed;
                else ++out.skipped;
            }
        }

#if STRATA_POLY_HAVE_DISK_STORE
        if (drain_disk_tier && drain_disk && drain_disk->enabled()) {
            if (has_deadline) {
                if (!drain_disk->flush_for(std::chrono::milliseconds(remaining_ms()))) out.timed_out = true;
            } else {
                drain_disk->flush();
            }
        }
#endif
        return out;
    }

    /// Persist a completed, idle `--batch` sequence currently bound on `e_` (e.g. sequence `b + 1`)
    /// directly to the active disk tier(s) without mutating `cur_` or VRAM state.
    bool flush_bound_sequence_to_disk(const std::vector<int32_t>& tokens) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_disk_convs_locked();
        const bool has_legacy = bool(o_.spill_disk_conv_direct);
        bool has_disk_store = false;
#if STRATA_POLY_HAVE_DISK_STORE
        has_disk_store = (disk_ && disk_->enabled());
#endif
        if (!has_legacy && !has_disk_store) return false;
        const int64_t end = (int64_t) tokens.size();
        if (end <= 0) return false;
        if constexpr (requires(const E& e) { e.pos(); }) {
            if (e_.pos() != end) return false;
        }
        for (int32_t t : tokens)
            if (t < 0) return false;

        bool any_ok = false;
        const int64_t legacy_min = std::max<int64_t>(o_.park_min, 1);
        if (has_legacy && end >= legacy_min) {
            const size_t row = e_.row_bytes(), state = e_.state_bytes();
            bool prep_ok = true;
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (row > 0 && !e_.prepare_save_rows(end)) prep_ok = false;
            }
            if (prep_ok) {
                std::vector<ConvRowSegDesc> segs;
                uint64_t total_row_count = 0;
                if (row > 0) {
                    const int64_t per =
                        std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                    for (int64_t f = 0; f < end; f += per) {
                        const int64_t m = std::min(per, end - f);
                        segs.push_back({f, m, m});
                        total_row_count += (uint64_t) m;
                    }
                }
                if (segs.size() <= kConvMaxRowSegs) {
                    std::vector<uint8_t> end_state(state);
                    if (state > 0) e_.save_state(end_state.data());
                    std::vector<int64_t> mark_pos{end};

                    const ConvSavedHeader head{row, state, (uint64_t) end, (uint64_t) end, 1, (uint64_t) segs.size()};
                    const uint64_t body_bytes = sizeof(ConvSavedHeader) + (uint64_t) end * 4 + (8 + state) +
                                                (uint64_t) segs.size() * sizeof(ConvRowSegDesc) + total_row_count * row;
                    const auto stream_body = [&](const std::function<bool(const void*, size_t)>& put) -> bool {
                        if (!put(&head, sizeof(head))) return false;
                        if (!put(tokens.data(), tokens.size() * sizeof(int32_t))) return false;
                        if (!put(&end, sizeof(end))) return false;
                        if (state > 0 && !put(end_state.data(), state)) return false;
                        for (const ConvRowSegDesc& d : segs)
                            if (!put(&d, sizeof(d))) return false;
                        if (row > 0) {
                            const int64_t per =
                                std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                            const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
                            if (!buf) return false;
                            for (int64_t f = 0; f < end; f += per) {
                                const int64_t m = std::min(per, end - f);
                                e_.save_rows(f, m, buf.get());
                                if (!put(buf.get(), (size_t) m * row)) return false;
                            }
                        }
                        return true;
                    };
                    const std::vector<std::string> prot;
                    const DiskConvSpillOutcome res =
                        o_.spill_disk_conv_direct(head, body_bytes, tokens, stream_body, prot);
                    erase_pruned_disk_convs_locked(res.pruned_fnames);
                    if (res.status != DiskConvSpillStatus::skipped) {
                        upsert_disk_conv_locked(res.key, tokens, end, std::move(mark_pos), res.path_utf8,
                                                res.status == DiskConvSpillStatus::queued);
                        ++disk_spills_;
                        any_ok = true;
                    }
                }
            }
        }
#if STRATA_POLY_HAVE_DISK_STORE
        if (has_disk_store && end >= std::max<int64_t>(o_.disk_min_tokens, 1)) {
            any_ok = flush_bound_to_disk_store_locked(tokens, end, /*opt_slot=*/nullptr) || any_ok;
        }
#endif
        return any_ok;
    }

#if STRATA_POLY_HAVE_DISK_STORE
    bool disk_enabled() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_ && disk_->enabled();
    }
    DiskStoreStats disk_stats() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_ && disk_->enabled() ? disk_->stats() : DiskStoreStats{};
    }
    void flush_disk() {
        DiskConversationStore* d = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            d = disk_.get();
        }
        if (d && d->enabled()) d->flush();
    }
    bool flush_disk_for(std::chrono::milliseconds timeout) {
        DiskConversationStore* d = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            d = disk_.get();
        }
        return (!d || !d->enabled()) ? true : d->flush_for(timeout);
    }
    DiskConversationStore* disk_store() { return disk_.get(); }
    PrefaultPool* prefault_pool() { return prefault_.get(); }
#endif

private:
    using Clock = std::chrono::steady_clock;

    using Blob = Spill;
    using BlobPtr = std::shared_ptr<const Blob>;
    struct Checkpoint {
        int64_t pos;
        BlobPtr state;
    };
    // The blob holds `count` rows from row `first`; the first `keep` of them are this conversation's.
    struct Rows {
        BlobPtr blob;
        int64_t first, count, keep;
    };
    struct Slot {
        std::vector<int32_t> seq;
        int64_t prompt = 0;             // seq's first tokens that the client sent
        int64_t last_turn = -1;         // latest recorded turn_at() checkpoint position; -1: none
        int64_t last_prefix = -1;       // latest recorded prefix_at() checkpoint position; -1: none
        int64_t last_fork = -1;         // latest recorded dynamic Radix fork checkpoint position; -1: none
        std::vector<Checkpoint> marks;  // by position
        std::vector<Rows> rows;         // back to back from row 0; a parked conversation has all of its rows
        std::vector<std::pair<uint64_t, uint64_t>> disk_blocks;  // (prefix_key, content_key) of whole 4096-cell blocks on disk
        uint64_t stamp = 0;
    };
    struct DiskConvEntry {
        uint64_t key = 0;
        std::vector<int32_t> seq;
        int64_t prompt = 0;
        std::vector<int64_t> mark_positions;
        std::string disk_path;
        uint64_t stamp = 0;
        bool pending = false;
    };
    size_t raw_state_bytes_of() const {
        if constexpr (detail::HasRawStateApi<E>::value) return e_.raw_state_bytes();
        return e_.state_bytes();
    }
    bool needs_state_compaction() const {
        if constexpr (detail::HasRawStateApi<E>::value) return e_.raw_state_bytes() != e_.state_bytes();
        return false;
    }
    struct PinnedEntry {
        std::string name;
        bool resident = true;
        uint64_t stamp = 0;
        Slot slot;
        std::string disk_path;
        uint64_t disk_size = 0;
        int64_t disk_mtime_ns = 0;
        bool disk_verified = false;
        bool disk_lazy = false;
        uint64_t cow_id = 0;   ///< BasinKV CoW snapshot of the rows (auto prefixes only); 0: none
    };
    struct Held {
        size_t count = 0, bytes = 0;
    };

    bool cow_supported() const {
        if constexpr (detail::HasCowPrefixApi<E>::value) return e_.supports_cow_prefix();
        return false;
    }
    uint64_t cow_capture(int64_t at) {
        if constexpr (detail::HasCowPrefixApi<E>::value) return e_.capture_cow_prefix(at);
        (void) at;
        return 0;
    }
    bool cow_mount(uint64_t id, int64_t at) {
        if constexpr (detail::HasCowPrefixApi<E>::value) return e_.mount_cow_prefix(id, at);
        (void) id;
        (void) at;
        return false;
    }
    bool cow_has(uint64_t id) const {
        if constexpr (detail::HasCowPrefixApi<E>::value) return id != 0 && e_.has_cow_prefix(id);
        (void) id;
        return false;
    }
    size_t cow_bytes(uint64_t id) const {
        if constexpr (detail::HasCowPrefixApi<E>::value) return id != 0 ? e_.cow_prefix_bytes(id) : 0;
        (void) id;
        return 0;
    }
    void cow_release(uint64_t id) {
        if constexpr (detail::HasCowPrefixApi<E>::value) {
            if (id != 0) e_.release_cow_prefix(id);
        }
        (void) id;
    }
    /// CoW entries whose snapshot the pool evicted under pressure: a disk-backed one is read from its file next
    /// time (disk_lazy), another one is dropped.
    void prune_dead_cow_locked() {
        for (auto it = auto_prefixes_.begin(); it != auto_prefixes_.end();) {
            if (it->cow_id == 0 || cow_has(it->cow_id)) {
                ++it;
            } else if (!it->disk_path.empty()) {
                dehydrate_auto_entry(*it);
                ++it;
            } else {
                cow_release(it->cow_id);   // the engine's own records of the snapshot (Qwen4's --basinkv-qsa keys)
                it->cow_id = 0;
                it = auto_prefixes_.erase(it);
            }
        }
    }
    /// pin_auto_prefix() with a CoW snapshot. Restored::other: no snapshot was taken (the host copy goes on).
    Restored pin_auto_prefix_cow(const Slot& s, int64_t at, size_t lazy_idx, bool* captured_new,
                                 std::string* existing_disk_path) {
        std::vector<const Blob*> cur_blobs;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= at && m.state) cur_blobs.push_back(m.state.get());
        std::sort(cur_blobs.begin(), cur_blobs.end());
        cur_blobs.erase(std::unique(cur_blobs.begin(), cur_blobs.end()), cur_blobs.end());
        size_t* keep_ptr = lazy_idx < auto_prefixes_.size() ? &lazy_idx : nullptr;
        if (!fit_auto_pins(cur_blobs, 0, keep_ptr)) return Restored::memory;
        const uint64_t cid = cow_capture(at);
        if (cid == 0) return Restored::other;
        const size_t cow = cow_bytes(cid);
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
        if (cow > budget || (auto_admit && !auto_admit(cow)) || !fit_auto_pins(cur_blobs, cow, keep_ptr)) {
            // No room for the snapshot: the host copy is tried instead (it is measured against the same limits).
            cow_release(cid);
            return Restored::other;
        }
        Slot in;
        in.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
        in.prompt = at;
        // Retain intermediate marks <= at on live CoW snapshots so partial CoW mounts (target_len < at) remain supported.
        for (const Checkpoint& m : s.marks)
            if (m.pos <= at && m.state) in.marks.push_back(m);
        const size_t entry_bytes = slot_bytes(in) + cow;
        if (keep_ptr) {
            PinnedEntry& entry = auto_prefixes_[lazy_idx];
            cow_release(entry.cow_id);
            entry.slot = std::move(in);
            entry.cow_id = cid;
            entry.disk_lazy = false;
            entry.stamp = ++clock_;
            if (existing_disk_path) *existing_disk_path = entry.disk_path;
            if (captured_new) *captured_new = entry.disk_path.empty();
        } else {
            PinnedEntry entry;
            entry.resident = false;
            entry.stamp = ++clock_;
            entry.slot = std::move(in);
            entry.cow_id = cid;
            auto_prefixes_.push_back(std::move(entry));
            if (captured_new) *captured_new = true;
        }
        if (o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: shared prefix cache: captured %lld tokens (CoW, %zu MiB); slots=%zu bytes=%zu MiB\n",
                         (long long) at, entry_bytes >> 20, auto_prefixes_.size(), auto_prefix_bytes_locked() >> 20);
        }
        return Restored::ok;
    }

    void dehydrate_auto_entry(PinnedEntry& entry) {
        cow_release(entry.cow_id);
        entry.cow_id = 0;
        const int64_t n = len(entry.slot);
        entry.slot.prompt = n;
        entry.slot.marks.clear();
        entry.slot.marks.push_back({n, nullptr});
        entry.slot.rows.clear();
        entry.disk_lazy = true;
    }

    static std::vector<const Checkpoint*> prefix_marks(const Slot& s, int64_t at) {
        const Checkpoint* end = nullptr;
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) end = &m;
        if (!end) return {};
        return {end};
    }

    uint64_t slot_save_bytes(const Slot& s) const {
        const uint64_t n = (uint64_t) len(s);
        return n == 0 ? 0 : sizeof(Saved) + n * 4 + marks_saved(s) * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    static size_t slot_bytes(const Slot& s) {
        size_t bytes = 0;
        for (const Checkpoint& m : s.marks)
            if (m.state) bytes += m.state->bytes();
        for (const Rows& r : s.rows)
            if (r.blob) bytes += r.blob->bytes();
        return bytes;
    }
    bool is_pinned_blob(const Blob* b) const {
        if (!b) return false;
        for (const PinnedEntry& p : pinned_) {
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_auto_prefix_blob(const Blob* b) const {
        if (!b) return false;
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    size_t auto_prefix_bytes_locked() const {
        std::vector<const Blob*> seen;
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows)
                if (r.blob) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        size_t total = 0;
        for (const Blob* b : seen)
            if (!is_pinned_blob(b)) total += b->bytes();
        for (const PinnedEntry& p : auto_prefixes_)
            if (!p.disk_lazy) total += cow_bytes(p.cow_id);
        return total;
    }
    bool fit_auto_pins(const std::vector<const Blob*>& cur_blobs, size_t tail_bytes, size_t* keep_idx = nullptr) {
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1) return false;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        size_t alone = tail_bytes;
        for (const Blob* b : cur_blobs)
            if (b && !is_pinned_blob(b)) alone += b->bytes();
        if (alone > budget) return false;

        const size_t slot_limit = (size_t) o_.auto_prefix_slots;
        const auto need_slot_evict = [&]() {
            return keep_idx ? (auto_prefixes_.size() > slot_limit) : (auto_prefixes_.size() >= slot_limit);
        };
        while (need_slot_evict()) {
            size_t victim = auto_prefixes_.size();
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (keep_idx && i == *keep_idx) continue;
                if (victim == auto_prefixes_.size() || auto_prefixes_[i].stamp < auto_prefixes_[victim].stamp)
                    victim = i;
            }
            if (victim == auto_prefixes_.size()) return false;
            cow_release(auto_prefixes_[victim].cow_id);
            auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) victim);
            if (keep_idx && victim < *keep_idx) --(*keep_idx);
        }

        auto projected = [&]() {
            std::vector<const Blob*> seen;
            for (const Blob* b : cur_blobs)
                if (b) seen.push_back(b);
            size_t cow_total = 0;
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (keep_idx && i == *keep_idx) continue;
                const PinnedEntry& p = auto_prefixes_[i];
                if (p.disk_lazy) continue;
                cow_total += cow_bytes(p.cow_id);
                for (const Checkpoint& m : p.slot.marks)
                    if (m.state) seen.push_back(m.state.get());
                for (const Rows& r : p.slot.rows)
                    if (r.blob) seen.push_back(r.blob.get());
            }
            std::sort(seen.begin(), seen.end());
            seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
            size_t total = tail_bytes + cow_total;
            for (const Blob* b : seen)
                if (!is_pinned_blob(b)) total += b->bytes();
            return total;
        };
        while (projected() > budget) {
            size_t victim = auto_prefixes_.size();
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (keep_idx && i == *keep_idx) continue;
                if (auto_prefixes_[i].disk_lazy) continue;
                if (victim == auto_prefixes_.size() || auto_prefixes_[i].stamp < auto_prefixes_[victim].stamp)
                    victim = i;
            }
            if (victim == auto_prefixes_.size()) return false;
            if (!auto_prefixes_[victim].disk_path.empty()) {
                dehydrate_auto_entry(auto_prefixes_[victim]);
            } else {
                cow_release(auto_prefixes_[victim].cow_id);
                auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) victim);
                if (keep_idx && victim < *keep_idx) --(*keep_idx);
            }
        }
        return true;
    }
    DiskPrefixLoad hydrate_disk_auto_prefix(size_t& idx) {
        if (idx >= auto_prefixes_.size() || !o_.load_disk_prefix) return DiskPrefixLoad::corrupt;
        const Clock::time_point t0 = Clock::now();
        const std::string path = auto_prefixes_[idx].disk_path;
        const std::vector<int32_t> expected_seq = auto_prefixes_[idx].slot.seq;
        const int64_t expected_at = (int64_t) expected_seq.size();
        if (path.empty() || expected_at < 1) return DiskPrefixLoad::corrupt;

        Slot staged;
        bool staged_ok = false;
        const PrefixStreamLoader loader = [&](uint64_t bytes, int64_t most, size_t piece,
                                              const std::function<bool(void*, size_t)>& get) -> Restored {
            staged = Slot{};
            staged_ok = false;
            const size_t row = e_.row_bytes(), state = e_.state_bytes();
            const size_t budget = (size_t) std::max<int64_t>(o_.auto_prefix_mib, 0) << 20;
            Saved head{};
            if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
                head.tokens == 0 || head.tokens != (uint64_t) expected_at || head.tokens > (uint64_t) most ||
                head.prompt > head.tokens || head.marks == 0 || head.marks > 64 || head.piece_rows == 0 ||
                head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
                bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
                return Restored::other;
            const size_t need_bytes = (size_t) head.marks * state + (size_t) head.tokens * row;
            if (need_bytes > budget) return Restored::memory;
            const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
            if (auto_admit && !auto_admit(need_bytes)) return Restored::memory;
            const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
            try {
                staged.seq.resize((size_t) n);
            } catch (const std::bad_alloc&) {
                return Restored::memory;
            }
            if (!get(staged.seq.data(), (size_t) n * 4)) return Restored::cut;
            if (staged.seq != expected_seq) return Restored::other;
            for (uint64_t k = 0; k < head.marks; ++k) {
                int64_t pos = 0;
                const int64_t after = staged.marks.empty() ? 0 : staged.marks.back().pos;
                if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks))
                    return Restored::other;
                const BlobPtr b = blob(state);
                if (!b) return Restored::memory;
                if (!get(b->data(), state)) return Restored::cut;
                staged.marks.push_back({pos, b});
            }
            for (int64_t first = 0; first < n; first += per) {
                const int64_t m = std::min(per, n - first);
                const BlobPtr b = blob((size_t) m * row);
                if (!b) return Restored::memory;
                if (!get(b->data(), (size_t) m * row)) return Restored::cut;
                staged.rows.push_back({b, first, m, m});
            }
            staged.prompt = n;
            staged.stamp = clock_;
            staged_ok = has_mark(staged, expected_at);
            return staged_ok ? Restored::ok : Restored::other;
        };

        DiskPrefixLoad res = DiskPrefixLoad::corrupt;
        try {
            res = o_.load_disk_prefix(path, loader);
        } catch (...) {
            return DiskPrefixLoad::corrupt;
        }
        if (res != DiskPrefixLoad::ok) return res;
        if (!staged_ok) return DiskPrefixLoad::corrupt;

        std::vector<const Blob*> staged_blobs;
        for (const Checkpoint& m : staged.marks)
            if (m.state) staged_blobs.push_back(m.state.get());
        for (const Rows& r : staged.rows)
            if (r.blob) staged_blobs.push_back(r.blob.get());
        std::sort(staged_blobs.begin(), staged_blobs.end());
        staged_blobs.erase(std::unique(staged_blobs.begin(), staged_blobs.end()), staged_blobs.end());
        if (!fit_auto_pins(staged_blobs, 0, &idx)) return DiskPrefixLoad::memory;

        cow_release(auto_prefixes_[idx].cow_id);
        auto_prefixes_[idx].cow_id = 0;   // a hydrated entry is a host copy
        auto_prefixes_[idx].slot = std::move(staged);
        auto_prefixes_[idx].disk_lazy = false;
        auto_prefixes_[idx].stamp = clock_;
        if (o_.log) {
            std::fprintf(o_.log, "strata-poly: shared prefix cache: loaded %lld tokens from disk (%s, %.0f ms)\n",
                         (long long) expected_at, path.c_str(),
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return DiskPrefixLoad::ok;
    }
    bool is_pinned_excluding(const Blob* b, const std::string& exclude) const {
        for (const PinnedEntry& p : pinned_) {
            if (p.name == exclude) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_resident_pinned(const Blob* b) const {
        for (const PinnedEntry& p : pinned_) {
            if (!p.resident) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    void release_unpinned_blobs(const Slot& slot) const {
        for (const Checkpoint& m : slot.marks)
            if (m.state && !is_resident_pinned(m.state.get())) m.state->unpin_ram();
        for (const Rows& r : slot.rows)
            if (r.blob && !is_resident_pinned(r.blob.get())) r.blob->unpin_ram();
    }
    void release_unpinned_blobs(const PinnedEntry& dropped) const {
        if (!dropped.resident) return;
        release_unpinned_blobs(dropped.slot);
    }
    size_t pinned_bytes_excluding(const std::string* exclude) const {
        std::vector<const Blob*> seen;
        for (const PinnedEntry& p : pinned_) {
            if (exclude && p.name == *exclude) continue;
            for (const Checkpoint& m : p.slot.marks) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        size_t total = 0;
        for (const Blob* b : seen) total += b->bytes();
        return total;
    }
    bool fit_pins(const std::string& keep_name, size_t need) {
        if (o_.pin_mib < 1) return true;
        const size_t budget = (size_t) o_.pin_mib << 20;
        while (pinned_bytes_excluding(&keep_name) + need > budget) {
            size_t victim = pinned_.size();
            for (size_t i = 0; i < pinned_.size(); ++i)
                if (pinned_[i].name != keep_name && (victim == pinned_.size() || pinned_[i].stamp < pinned_[victim].stamp))
                    victim = i;
            if (victim == pinned_.size()) return false;
            PinnedEntry gone = std::move(pinned_[victim]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) victim);
            release_unpinned_blobs(gone);
            if (o_.log)
                std::fprintf(o_.log, "strata-poly: pinned prefix '%s' evicted (%lld tokens) to stay within %lld MiB\n",
                             gone.name.c_str(), (long long) len(gone.slot), (long long) o_.pin_mib);
        }
        return true;
    }

    Slot& cur() { return slots_[cur_]; }
    const Slot& cur() const { return slots_[cur_]; }
    static int64_t len(const Slot& s) { return (int64_t) s.seq.size(); }
    static int64_t saved(const Slot& s) { return s.rows.empty() ? 0 : s.rows.back().first + s.rows.back().keep; }
    // The checkpoints save() writes: the last two before the conversation's end, and one at its end, which is
    // the conversation's own when it has one there.
    static bool at_end(const Slot& s) { return !s.marks.empty() && s.marks.back().pos == len(s); }
    static size_t first_saved(const Slot& s) {
        const size_t keep = at_end(s) ? 3 : 2;
        return s.marks.size() > keep ? s.marks.size() - keep : 0;
    }
    static uint64_t marks_saved(const Slot& s) { return s.marks.size() - first_saved(s) + (at_end(s) ? 0 : 1); }

    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    }

    int64_t best_lcp_locked(const std::vector<int32_t>& ids) const {
        const int64_t n = (int64_t) ids.size();
        if (n <= 1) return 0;
        int64_t best = 0;
        for (const Slot& s : slots_)
            if (!s.seq.empty()) best = std::max(best, common(s.seq, ids));
        for (const PinnedEntry& p : pinned_)
            if (!p.slot.seq.empty()) best = std::max(best, common(p.slot.seq, ids));
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.cow_id != 0 && !cow_has(p.cow_id) && p.disk_path.empty()) continue;
            if (!p.slot.seq.empty()) best = std::max(best, common(p.slot.seq, ids));
        }
        for (const DiskConvEntry& d : disk_convs_)
            if (!d.seq.empty()) best = std::max(best, common(d.seq, ids));
        return std::min<int64_t>(best, n - 1);
    }

    void arm_radix_fork(int64_t best_lcp, int64_t resumed_at, int64_t n) {
        const int64_t min_delta = std::max<int64_t>(o_.radix_fork_min, 1);
        if (o_.radix_prefix && o_.checkpoints > 0 && best_lcp > resumed_at &&
            best_lcp - resumed_at >= min_delta && best_lcp < n - 1) {
            fork_ = best_lcp;
        }
    }

    // How far into a prompt of n tokens slot i gets it, given that they start with `same` tokens alike.
    int64_t reach(size_t i, int64_t same, int64_t n) const {
        const Slot& s = slots_[i];
        if (i == cur_ && same > 0 && same == len(s) && n > same) return same;   // the engine is right there
        return marked(s, same, n);
    }
    // The last checkpoint of s a prompt of n tokens can be taken up from, when they start with `same` tokens alike.
    static int64_t marked(const Slot& s, int64_t same, int64_t n) {
        int64_t at = 0;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= std::min(same, n - 1)) at = m.pos;
        return at;
    }
    static int64_t marked_positions(const std::vector<int64_t>& pos, int64_t same, int64_t n) {
        int64_t at = 0;
        const int64_t lim = std::min(same, n - 1);
        for (int64_t p : pos)
            if (p <= lim) at = p;
        return at;
    }

    // The start of what save() wrote, for restore() and pin(): the sizes checked against this engine and `bytes`,
    // the tokens and the checkpoints with their states.  The checkpoints are taken as a request's are (mark()),
    // without asking CacheOptions::admit: that is for what parking adds, and on a PC whose RAM the model fills
    // the question refused every restore.
    template<class Get>
    Restored read_start(uint64_t bytes, int64_t most, size_t piece, Get&& get, Saved& head, Slot& in) {
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
            head.tokens == 0 || head.tokens > (uint64_t) most || head.prompt > head.tokens || head.marks == 0 ||
            head.marks > 64 || head.piece_rows == 0 ||
            head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
            bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
            return Restored::other;
        const int64_t n = (int64_t) head.tokens;
        try {
            in.seq.resize((size_t) n);
        } catch (const std::bad_alloc&) {
            return Restored::memory;
        }
        if (!get(in.seq.data(), (size_t) n * 4)) return Restored::other;
        for (uint64_t k = 0; k < head.marks; ++k) {
            int64_t pos = 0;
            const int64_t after = in.marks.empty() ? 0 : in.marks.back().pos;
            if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks)) return Restored::other;
            const BlobPtr b = blob(state);
            if (!b) return Restored::memory;
            if (!get(b->data(), state)) return Restored::other;
            in.marks.push_back({pos, b});
        }
        return Restored::ok;
    }

    // The engine takes a copy of the pinned conversation's first `at` tokens, a checkpoint of it, and the pinned one
    // stays as it is.  The conversation that leaves is parked if it can be.  The rows it has from the pinned one's
    // blobs are in the caches already: a chat that began as such a copy gives way to the next one without a copy.
    // With `cow_id`, the engine mounts that BasinKV CoW snapshot for the rows instead; 0 when it cannot, and the
    // engine then holds no conversation.
    int64_t from_pinned(const Slot& p, int64_t at, const char* note = " (pinned)", uint64_t cow_id = 0) {
        const Clock::time_point t0 = Clock::now();
        if (cow_id != 0) {
            if (!cur().seq.empty() && park(slots_.size(), nullptr, true)) cur_ = take(cur_);
            if (!cow_mount(cow_id, at)) {
                slots_[cur_] = Slot{};
                e_.reset();
                return 0;
            }
            e_.load_state(state_at(p, at), at);
            Slot c;
            c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
            c.prompt = at;
            for (const Checkpoint& m : p.marks)
                if (m.pos <= at) c.marks.push_back(m);
            while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
            c.stamp = clock_;
            slots_[cur_] = std::move(c);
            say("restored", at, t0, slots_.size(), " (shared prefix) [CoW]");
            return at;
        }
        int64_t have = 0;
        for (size_t k = 0; k < p.rows.size() && k < cur().rows.size() && p.rows[k].blob == cur().rows[k].blob; ++k) {
            have = p.rows[k].first + std::min(p.rows[k].keep, cur().rows[k].keep);
            if (p.rows[k].keep != cur().rows[k].keep) break;
        }
        if (!cur().seq.empty() && park(slots_.size(), nullptr, true)) cur_ = take(cur_);
        Slot c;
        c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
        c.prompt = at;
        for (const Checkpoint& m : p.marks)
            if (m.pos <= at) c.marks.push_back(m);
        for (const Rows& r : p.rows) {
            if (r.first >= at) break;
            c.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, at);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        e_.load_state(state_at(p, at), at);
        while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
        c.stamp = clock_;
        slots_[cur_] = std::move(c);
        say("restored", at, t0, slots_.size(), note);
        return at;
    }

    static bool has_mark(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) return true;
        return false;
    }

    static const uint8_t* state_at(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) return m.state->data();
        return nullptr;   // resume() only goes to positions reach() found
    }

    static BlobPtr blob(size_t bytes) {
        auto b = std::make_shared<Blob>(bytes);
        return b->data() ? b : nullptr;
    }

    // A checkpoint of the current conversation at `at`, its state still to be written.  Null: there is one there,
    // or no memory for it.
    BlobPtr mark(int64_t at) {
        Slot& s = cur();
        if (!s.marks.empty() && s.marks.back().pos == at) return nullptr;
        const BlobPtr b = blob(e_.state_bytes());
        if (!b) return nullptr;
        s.marks.push_back({at, b});
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_for_current(pos));
        }
        return b;
    }

    // Of more checkpoints than are kept, the one that goes: the one whose neighbours are closest together.  The
    // last two stay, the end of this prompt and of the one before being where a client most often comes back to.
    // An active `protect` position (prefix_at) is spared whenever another droppable intermediate checkpoint exists.
    static size_t drop_of(const std::vector<int64_t>& pos, int64_t protect = -1, int64_t protect2 = -1) {
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            if ((protect > 0 && pos[k] == protect) || (protect2 > 0 && pos[k] == protect2)) continue;
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        return drop;
    }

    static size_t drop_of(const std::vector<int64_t>& pos, const std::vector<int64_t>& tier1,
                          const std::vector<int64_t>& tier2) {
        const auto in_vec = [](const std::vector<int64_t>& v, int64_t p) {
            for (int64_t q : v)
                if (q > 0 && p == q) return true;
            return false;
        };
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        // Pass 1: drop unprotected intermediate checkpoint (neither Tier 1 nor Tier 2)
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            if (in_vec(tier1, pos[k]) || in_vec(tier2, pos[k])) continue;
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        // Pass 2: if all intermediates are protected, drop a Tier-2 (extra_marks_) checkpoint before Tier 1
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                if (in_vec(tier1, pos[k])) continue;
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        // Pass 3: final fallback across all intermediates so marks.size() <= o_.checkpoints is always preserved
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        return drop;
    }

    size_t drop_for_current(const std::vector<int64_t>& pos) const {
        if (!o_.radix_prefix) return drop_of(pos, prefix_, o_.park_checkpoints > 0 ? turn_ : -1);
        std::vector<int64_t> tier1;
        tier1.reserve(4);
        if (prefix_ > 0) tier1.push_back(prefix_);
        if (o_.park_checkpoints > 0 && turn_ > 0) tier1.push_back(turn_);
        if (fork_ > 0) tier1.push_back(fork_);
        if (reused_branch_ > 0) tier1.push_back(reused_branch_);
        return drop_of(pos, tier1, extra_marks_);
    }

    static void cut(Slot& s, int64_t at) {
        if (at >= len(s)) return;
        s.seq.resize((size_t) at);
        s.prompt = std::min(s.prompt, at);
        if (s.last_turn > at) s.last_turn = -1;
        if (s.last_prefix > at) s.last_prefix = -1;
        if (s.last_fork > at) s.last_fork = -1;
        while (!s.marks.empty() && s.marks.back().pos > at) s.marks.pop_back();
        while (!s.rows.empty() && s.rows.back().first >= at) s.rows.pop_back();
        if (!s.rows.empty()) s.rows.back().keep = std::min(s.rows.back().keep, at - s.rows.back().first);
        const size_t full_blocks = at > 0 ? (size_t) (at / 4096) : 0;
        if (s.disk_blocks.size() > full_blocks) s.disk_blocks.resize(full_blocks);
    }

    bool is_shared_prefix_blob(const Blob* b) const {
        return is_pinned_blob(b) || is_auto_prefix_blob(b);
    }

    // Trim non-shared intermediate marks of s before parking while always preserving tip, last_turn,
    // last_prefix, last_fork (when radix_prefix is enabled), and any pinned/auto-prefix shared blobs, dropping
    // remaining intermediates with drop_of()'s smallest-gap rule.
    void trim_marks_for_park(Slot& s) const {
        if (o_.park_checkpoints < 2 || s.marks.size() <= 1) return;
        const auto non_shared_count = [&]() {
            size_t cnt = 0;
            for (const Checkpoint& m : s.marks)
                if (m.state && !is_shared_prefix_blob(m.state.get())) ++cnt;
            return cnt;
        };
        auto trim_pass = [&](bool protect_fork, bool protect_prefix) {
            const auto is_protected = [&](size_t k) {
                if (k + 1 >= s.marks.size()) return true;   // tip always stays
                const Checkpoint& m = s.marks[k];
                if (s.last_turn > 0 && m.pos == s.last_turn) return true;
                if (protect_prefix && s.last_prefix > 0 && m.pos == s.last_prefix) return true;
                if (protect_fork && o_.radix_prefix && s.last_fork > 0 && m.pos == s.last_fork) return true;
                if (m.state && is_shared_prefix_blob(m.state.get())) return true;
                return false;
            };
            while (non_shared_count() > (size_t) o_.park_checkpoints) {
                size_t drop = s.marks.size();
                int64_t gap = INT64_MAX;
                for (size_t k = 0; k + 1 < s.marks.size(); ++k) {
                    if (is_protected(k)) continue;
                    const int64_t g = s.marks[k + 1].pos - (k ? s.marks[k - 1].pos : 0);
                    if (g < gap) gap = g, drop = k;
                }
                if (drop == s.marks.size()) break;
                s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop);
            }
        };
        // Pass 1: preserve tip, last_turn, last_prefix, last_fork (when radix_prefix), and all shared blobs.
        trim_pass(/*protect_fork=*/true, /*protect_prefix=*/true);
        // Pass 2: if non_shared_count() still exceeds park_checkpoints (e.g. auto_prefix_mib == 0), allow unshared
        // last_fork, then unshared last_prefix, to be dropped by smallest-gap (always keeping tip, last_turn, shared).
        if (o_.radix_prefix && non_shared_count() > (size_t) o_.park_checkpoints) {
            trim_pass(/*protect_fork=*/false, /*protect_prefix=*/true);
            if (non_shared_count() > (size_t) o_.park_checkpoints)
                trim_pass(/*protect_fork=*/false, /*protect_prefix=*/false);
        }
    }

    static bool slot_has_heap(const Slot& s) {
        for (const Checkpoint& m : s.marks)
            if (m.state && m.state->has_heap()) return true;
        for (const Rows& r : s.rows)
            if (r.blob && r.blob->has_heap()) return true;
        return false;
    }

    size_t slot_exclusive_bytes(size_t idx, bool heap_only = false) const {
        const Slot& s = slots_[idx];
        std::vector<const Blob*> mine;
        for (const Checkpoint& m : s.marks)
            if (m.state) mine.push_back(m.state.get());
        for (const Rows& r : s.rows)
            if (r.blob) mine.push_back(r.blob.get());
        std::sort(mine.begin(), mine.end());
        mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
        size_t bytes = 0;
        for (const Blob* b : mine) {
            if (heap_only && !b->has_heap()) continue;
            if (is_shared_prefix_blob(b)) continue;
            bool other = false;
            for (size_t j = 0; j < slots_.size() && !other; ++j) {
                if (j == idx || slots_[j].seq.empty()) continue;
                for (const Checkpoint& m : slots_[j].marks)
                    if (m.state.get() == b) { other = true; break; }
                for (const Rows& r : slots_[j].rows)
                    if (!other && r.blob.get() == b) { other = true; break; }
            }
            if (!other) bytes += b->bytes();
        }
        return bytes;
    }

    size_t max_disk_conv_entries() const {
        return std::max<size_t>((size_t) std::max(o_.park_slots, 1) * 8, 32);
    }

    std::vector<std::string> disk_conv_paths_locked() const {
        std::vector<std::string> out;
        out.reserve(disk_convs_.size());
        for (const DiskConvEntry& d : disk_convs_)
            if (!d.disk_path.empty()) out.push_back(d.disk_path);
        return out;
    }

    void erase_disk_conv_by_key(uint64_t key) {
        for (auto it = disk_convs_.begin(); it != disk_convs_.end(); ++it) {
            if (it->key == key) {
                disk_convs_.erase(it);
                return;
            }
        }
    }

    void erase_pruned_disk_convs_locked(const std::vector<std::string>& pruned_fnames) {
        for (const std::string& pf : pruned_fnames) {
            if (pf.empty()) continue;
            for (auto it = disk_convs_.begin(); it != disk_convs_.end();) {
                if (!it->pending && it->disk_path.size() >= pf.size() &&
                    it->disk_path.compare(it->disk_path.size() - pf.size(), pf.size(), pf) == 0) {
                    it = disk_convs_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    void upsert_disk_conv_locked(uint64_t key, std::vector<int32_t> tokens, int64_t prompt,
                                 std::vector<int64_t> mark_positions, std::string disk_path, bool pending) {
        const uint64_t st = ++clock_;
        for (DiskConvEntry& d : disk_convs_) {
            if (d.key == key || (!disk_path.empty() && d.disk_path == disk_path)) {
                d.key = key;
                d.seq = std::move(tokens);
                d.prompt = prompt;
                d.mark_positions = std::move(mark_positions);
                if (!disk_path.empty()) d.disk_path = std::move(disk_path);
                d.stamp = st;
                d.pending = pending;
                return;
            }
        }
        const size_t cap = max_disk_conv_entries();
        while (disk_convs_.size() >= cap) {
            size_t victim = disk_convs_.size();
            for (size_t i = 0; i < disk_convs_.size(); ++i) {
                if (disk_convs_[i].pending) continue;
                if (victim == disk_convs_.size() || disk_convs_[i].stamp < disk_convs_[victim].stamp) victim = i;
            }
            if (victim == disk_convs_.size()) break;
            disk_convs_.erase(disk_convs_.begin() + (std::ptrdiff_t) victim);
        }
        disk_convs_.push_back({key, std::move(tokens), prompt, std::move(mark_positions), std::move(disk_path), st, pending});
    }

    void drain_disk_convs_locked() {
        if (!o_.take_completed_disk_convs) return;
        const auto events = o_.take_completed_disk_convs();
        for (const DiskConvCompleted& ev : events) {
            erase_pruned_disk_convs_locked(ev.pruned_fnames);
            if (!ev.ok) {
                erase_disk_conv_by_key(ev.key);
                continue;
            }
            for (DiskConvEntry& d : disk_convs_) {
                if (d.key == ev.key) {
                    d.pending = false;
                    if (!ev.path_utf8.empty()) d.disk_path = ev.path_utf8;
                    break;
                }
            }
        }
    }

    static std::vector<const Checkpoint*> conv_marks_to_save(const Slot& s) {
        std::vector<const Checkpoint*> out;
        if (s.marks.empty()) return out;
        const size_t n = s.marks.size();
        // Keep tip, last_turn (if distinct), and up to 3 marks total (matching first_saved() semantics).
        if (n <= 3) {
            for (const Checkpoint& m : s.marks)
                if (m.state) out.push_back(&m);
            return out;
        }
        std::vector<size_t> idxs;
        idxs.push_back(n - 1);
        if (s.last_turn > 0) {
            for (size_t k = 0; k + 1 < n; ++k)
                if (s.marks[k].pos == s.last_turn) { idxs.push_back(k); break; }
        }
        if (s.last_fork > 0 && idxs.size() < 3) {
            for (size_t k = 0; k + 1 < n; ++k) {
                if (s.marks[k].pos == s.last_fork) {
                    if (std::find(idxs.begin(), idxs.end(), k) == idxs.end()) idxs.push_back(k);
                    break;
                }
            }
        }
        for (size_t k = n - 1; k > 0 && idxs.size() < 3; --k) {
            const size_t idx = k - 1;
            if (std::find(idxs.begin(), idxs.end(), idx) == idxs.end()) idxs.push_back(idx);
        }
        std::sort(idxs.begin(), idxs.end());
        for (size_t idx : idxs)
            if (s.marks[idx].state) out.push_back(&s.marks[idx]);
        return out;
    }

    bool spill_slot_to_disk(size_t idx, bool sync_heap, bool nonblocking_io) {
        if (!o_.spill_disk_conv) return false;
        const Slot& s = slots_[idx];
        const int64_t n = len(s);
        if (n < o_.park_min || n < 1 || !at_end(s) || saved(s) != n) return false;
        for (int32_t t : s.seq)
            if (t < 0) return false;
        const auto marks = conv_marks_to_save(s);
        if (marks.empty() || marks.back()->pos != n) return false;

        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        if (row > 0 && s.rows.empty()) return false;
        if (s.rows.size() > kConvMaxRowSegs) return false;
        int64_t covered = 0;
        uint64_t total_row_count = 0;
        for (const Rows& r : s.rows) {
            if (!r.blob || r.first != covered || r.keep <= 0 || r.count < r.keep) return false;
            if (r.blob->bytes() < (size_t) r.count * row) return false;
            covered += r.keep;
            total_row_count += (uint64_t) r.count;
        }
        if (row > 0 && covered != n) return false;

        ConvDiskPayload payload;
        payload.head = {row, state, (uint64_t) n, (uint64_t) std::min(s.prompt, n),
                        (uint64_t) marks.size(), (uint64_t) (row > 0 ? s.rows.size() : 0)};
        payload.body_bytes = sizeof(ConvSavedHeader) + (uint64_t) n * 4 +
                             (uint64_t) marks.size() * (8 + state) +
                             payload.head.row_segs * sizeof(ConvRowSegDesc) + total_row_count * row;
        payload.tokens = s.seq;

        std::vector<int64_t> mark_pos;
        mark_pos.reserve(marks.size());
        payload.marks.reserve(marks.size());
        for (const Checkpoint* m : marks) {
            if (!m || !m->state || m->state->bytes() < state) return false;
            mark_pos.push_back(m->pos);
            payload.marks.push_back({m->pos, m->state});
        }
        if (row > 0) {
            payload.row_segs.reserve(s.rows.size());
            for (const Rows& r : s.rows) {
                const size_t seg_bytes = (size_t) r.count * row;
                if (!r.blob || r.blob->bytes() < seg_bytes) return false;
                payload.row_segs.push_back({{r.first, r.count, r.keep}, r.blob, seg_bytes});
            }
        }
        const size_t pinned_b = slot_exclusive_bytes(idx, /*heap_only=*/false);
        payload.heap_bytes = slot_exclusive_bytes(idx, /*heap_only=*/true);
        const std::vector<std::string> prot;
        const DiskConvSpillOutcome res =
            o_.spill_disk_conv(std::move(payload), pinned_b, sync_heap, nonblocking_io, prot);
        erase_pruned_disk_convs_locked(res.pruned_fnames);
        if (res.status == DiskConvSpillStatus::skipped) return false;
        upsert_disk_conv_locked(res.key, s.seq, std::min(s.prompt, n), std::move(mark_pos), res.path_utf8,
                                res.status == DiskConvSpillStatus::queued);
        ++disk_spills_;
        return true;
    }

    // Direct streaming fallback when park() refuses RAM admission on a discarding switch: writes existing
    // s.rows + remaining [from, end) from Engine using only a 16 MiB staging buffer.
    bool spill_current_to_disk_sync(const Slot& s, int64_t end) {
        if (!o_.spill_disk_conv_direct || end < o_.park_min || end < 1 || len(s) < end) return false;
        for (int64_t i = 0; i < end; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const auto marks = conv_marks_to_save(s);
        if (marks.empty() || marks.back()->pos != end) return false;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        if (from > end) return false;

        std::vector<ConvRowSegDesc> segs;
        uint64_t total_row_count = 0;
        if (row > 0) {
            int64_t covered = 0;
            for (const Rows& r : s.rows) {
                if (!r.blob || r.first != covered || r.keep <= 0 || r.count < r.keep) return false;
                segs.push_back({r.first, r.count, r.keep});
                covered += r.keep;
                total_row_count += (uint64_t) r.count;
            }
            if (covered != from) return false;
            const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
            for (int64_t f = from; f < end; f += per) {
                const int64_t m = std::min(per, end - f);
                segs.push_back({f, m, m});
                total_row_count += (uint64_t) m;
            }
        }
        if (segs.size() > kConvMaxRowSegs) return false;

        std::vector<int32_t> tokens(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        std::vector<int64_t> mark_pos;
        mark_pos.reserve(marks.size());
        for (const Checkpoint* m : marks) mark_pos.push_back(m->pos);

        const ConvSavedHeader head{row, state, (uint64_t) end, (uint64_t) std::min(s.prompt, end),
                                   (uint64_t) marks.size(), (uint64_t) segs.size()};
        const uint64_t body_bytes = sizeof(ConvSavedHeader) + (uint64_t) end * 4 +
                                    (uint64_t) marks.size() * (8 + state) +
                                    (uint64_t) segs.size() * sizeof(ConvRowSegDesc) + total_row_count * row;

        const auto stream_body = [&](const std::function<bool(const void*, size_t)>& put) -> bool {
            if (!put(&head, sizeof(head))) return false;
            if (!put(tokens.data(), tokens.size() * sizeof(int32_t))) return false;
            for (const Checkpoint* m : marks) {
                const uint8_t* ptr = m->state->data();
                if (!ptr || !put(&m->pos, sizeof(m->pos)) || !put(ptr, state)) return false;
            }
            for (const ConvRowSegDesc& d : segs)
                if (!put(&d, sizeof(d))) return false;
            if (row > 0) {
                for (const Rows& r : s.rows) {
                    const uint8_t* ptr = r.blob->data();
                    if (!ptr || !put(ptr, (size_t) r.count * row)) return false;
                }
                if (from < end) {
                    const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                    const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
                    if (!buf) return false;
                    for (int64_t f = from; f < end; f += per) {
                        const int64_t m = std::min(per, end - f);
                        e_.save_rows(f, m, buf.get());
                        if (!put(buf.get(), (size_t) m * row)) return false;
                    }
                }
            }
            return true;
        };
        const std::vector<std::string> prot;
        const DiskConvSpillOutcome res = o_.spill_disk_conv_direct(head, body_bytes, tokens, stream_body, prot);
        erase_pruned_disk_convs_locked(res.pruned_fnames);
        if (res.status == DiskConvSpillStatus::skipped) return false;
        upsert_disk_conv_locked(res.key, std::move(tokens), std::min(s.prompt, end), std::move(mark_pos), res.path_utf8,
                                res.status == DiskConvSpillStatus::queued);
        ++disk_spills_;
        return true;
    }

    // Read-only flush of VRAM `cur_`: preserves existing checkpoints and captures an end-of-sequence
    // checkpoint on the fly when `e_.pos() == len(s)` (falling back to the last checkpoint otherwise).
    bool spill_current_for_flush_sync(const Slot& s) {
        if (!o_.spill_disk_conv_direct) return false;
        const int64_t n = len(s);
        const int64_t min_tok = std::max<int64_t>(o_.park_min, 1);
        if (n < min_tok) return false;
        if (at_end(s)) {
            const int64_t from = saved(s);
            if constexpr (requires(const E& e) { e.pos(); }) {
                if (from < n && e_.pos() < n) return false;
            }
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (from < n && e_.row_bytes() > 0 && !e_.prepare_save_rows(n)) return false;
            }
            return spill_current_to_disk_sync(s, n);
        }
        bool eng_at_n = true;
        if constexpr (requires(const E& e) { e.pos(); }) {
            eng_at_n = (e_.pos() == n);
        }
        if (!eng_at_n) {
            if (s.marks.empty()) return false;
            const int64_t end = s.marks.back().pos;
            if (end < min_tok) return false;
            const int64_t from = saved(s);
            if constexpr (requires(const E& e) { e.pos(); }) {
                if (from < end && e_.pos() < end) return false;
            }
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (from < end && e_.row_bytes() > 0 && !e_.prepare_save_rows(end)) return false;
            }
            return spill_current_to_disk_sync(s, end);
        }
        for (int64_t i = 0; i < n; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        if (from > n) return false;
        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            if (from < n && row > 0 && !e_.prepare_save_rows(n)) return false;
        }
        auto marks = conv_marks_to_save(s);
        if (marks.size() >= kConvMaxMarks) {
            marks.erase(marks.begin(), marks.begin() + (std::ptrdiff_t) (marks.size() - (kConvMaxMarks - 1)));
        }
        std::vector<uint8_t> end_state(state);
        if (state > 0) e_.save_state(end_state.data());

        std::vector<ConvRowSegDesc> segs;
        uint64_t total_row_count = 0;
        if (row > 0) {
            int64_t covered = 0;
            for (const Rows& r : s.rows) {
                if (!r.blob || r.first != covered || r.keep <= 0 || r.count < r.keep) return false;
                segs.push_back({r.first, r.count, r.keep});
                covered += r.keep;
                total_row_count += (uint64_t) r.count;
            }
            if (covered != from) return false;
            const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
            for (int64_t f = from; f < n; f += per) {
                const int64_t m = std::min(per, n - f);
                segs.push_back({f, m, m});
                total_row_count += (uint64_t) m;
            }
        }
        if (segs.size() > kConvMaxRowSegs) return false;

        std::vector<int32_t> tokens(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) n);
        std::vector<int64_t> mark_pos;
        mark_pos.reserve(marks.size() + 1);
        for (const Checkpoint* m : marks) mark_pos.push_back(m->pos);
        mark_pos.push_back(n);

        const uint64_t n_marks = (uint64_t) mark_pos.size();
        const ConvSavedHeader head{row, state, (uint64_t) n, (uint64_t) std::min(s.prompt, n), n_marks,
                                   (uint64_t) segs.size()};
        const uint64_t body_bytes = sizeof(ConvSavedHeader) + (uint64_t) n * 4 + n_marks * (8 + state) +
                                    (uint64_t) segs.size() * sizeof(ConvRowSegDesc) + total_row_count * row;
        const auto stream_body = [&](const std::function<bool(const void*, size_t)>& put) -> bool {
            if (!put(&head, sizeof(head))) return false;
            if (!put(tokens.data(), tokens.size() * sizeof(int32_t))) return false;
            for (const Checkpoint* m : marks) {
                const uint8_t* ptr = m->state->data();
                if (!ptr || !put(&m->pos, sizeof(m->pos)) || !put(ptr, state)) return false;
            }
            if (!put(&n, sizeof(n))) return false;
            if (state > 0 && !put(end_state.data(), state)) return false;
            for (const ConvRowSegDesc& d : segs)
                if (!put(&d, sizeof(d))) return false;
            if (row > 0) {
                for (const Rows& r : s.rows) {
                    const uint8_t* ptr = r.blob->data();
                    if (!ptr || !put(ptr, (size_t) r.count * row)) return false;
                }
                if (from < n) {
                    const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                    const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
                    if (!buf) return false;
                    for (int64_t f = from; f < n; f += per) {
                        const int64_t m = std::min(per, n - f);
                        e_.save_rows(f, m, buf.get());
                        if (!put(buf.get(), (size_t) m * row)) return false;
                    }
                }
            }
            return true;
        };
        const std::vector<std::string> prot;
        const DiskConvSpillOutcome res = o_.spill_disk_conv_direct(head, body_bytes, tokens, stream_body, prot);
        erase_pruned_disk_convs_locked(res.pruned_fnames);
        if (res.status == DiskConvSpillStatus::skipped) return false;
        upsert_disk_conv_locked(res.key, std::move(tokens), std::min(s.prompt, n), std::move(mark_pos), res.path_utf8,
                                res.status == DiskConvSpillStatus::queued);
        ++disk_spills_;
        return true;
    }

    DiskConvLoad restore_disk_conv(size_t idx, int64_t need) {
        if (idx >= disk_convs_.size() || !o_.load_disk_conv) return DiskConvLoad::corrupt;
        const Clock::time_point t0 = Clock::now();
        // Bump stamp and copy metadata into locals BEFORE callback so Pass-2 park() cannot invalidate references
        // or LRU-evict this entry.
        disk_convs_[idx].stamp = clock_;
        const uint64_t entry_key = disk_convs_[idx].key;
        const std::string path = disk_convs_[idx].disk_path;
        const std::vector<int32_t> expected_seq = disk_convs_[idx].seq;
        const int64_t expected_prompt = disk_convs_[idx].prompt;
        if (path.empty() || expected_seq.empty() || need < 1 || need > (int64_t) expected_seq.size())
            return DiskConvLoad::corrupt;

        const DiskConvCommitFn commit = [&](const ConvSavedHeader& head, const std::vector<ConvMarkView>& marks,
                                            const std::vector<ConvRowSegView>& segs) -> DiskConvLoad {
            // Allocate marks BEFORE touching Engine or cur_ so OOM leaves cur_ untouched.
            Slot in;
            try {
                in.seq.assign(expected_seq.begin(), expected_seq.begin() + (std::ptrdiff_t) need);
            } catch (const std::bad_alloc&) {
                return DiskConvLoad::memory;
            }
            for (const ConvMarkView& mv : marks) {
                if (mv.pos > need) break;
                const BlobPtr b = blob(mv.bytes);
                if (!b) return DiskConvLoad::memory;
                if (mv.bytes > 0) std::memcpy(b->data(), mv.data, mv.bytes);
                in.marks.push_back({mv.pos, b});
            }
            if (!has_mark(in, need)) return DiskConvLoad::corrupt;

            // Pass 2: park/clear previous cur_, reset Engine, load rows + state directly from verified mapping.
            if (!cur().seq.empty() && park(slots_.size(), nullptr, true)) cur_ = take(cur_);
            slots_[cur_] = Slot{};
            e_.reset();
            try {
                for (const ConvRowSegView& rs : segs) {
                    if (rs.first >= need) break;
                    const int64_t take_n = std::min(rs.keep, need - rs.first);
                    if (take_n > 0) e_.load_rows(rs.data, rs.first, rs.count, rs.first, take_n);
                }
                e_.load_state(state_at(in, need), need);
            } catch (...) {
                slots_[cur_] = Slot{};
                e_.reset();
                return DiskConvLoad::cut;
            }
            while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 1)) {
                std::vector<int64_t> pos;
                for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
                in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
            }
            in.prompt = std::min<int64_t>((int64_t) head.prompt, need);
            if (in.prompt <= 0) in.prompt = std::min(expected_prompt, need);
            in.stamp = clock_;
            slots_[cur_] = std::move(in);
            return DiskConvLoad::ok;
        };

        DiskConvLoad res = DiskConvLoad::corrupt;
        try {
            res = o_.load_disk_conv(path, expected_seq, need, commit);
        } catch (...) {
            res = DiskConvLoad::corrupt;
        }
        if (res != DiskConvLoad::ok) return res;
        for (DiskConvEntry& d : disk_convs_) {
            if (d.key == entry_key) {
                d.stamp = clock_;
                break;
            }
        }
        ++disk_restores_;
        say("restored", need, t0, slots_.size(), " (from disk)");
        return DiskConvLoad::ok;
    }

    // The parked conversations and what they hold; a blob several of them share counts once.  The current one
    // counts when `with` is its slot.
    Held held(size_t with) const {
        Held h;
        std::vector<const Blob*> seen;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.seq.empty() || (i == cur_ && i != with)) continue;
            ++h.count;
            for (const Checkpoint& m : s.marks) seen.push_back(m.state.get());
            for (const Rows& r : s.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        // what a conversation shares with any pinned or auto-captured prefix is outside the parked budget
        for (const Blob* b : seen)
            if (!is_pinned_blob(b) && !is_auto_prefix_blob(b)) h.bytes += b->bytes();
        return h;
    }

    // Makes the parked conversations, the current one among them and `extra` bytes more, fit the budget and the
    // slots.  The least recently used goes first, whatever its length: a long conversation can lose its place to
    // several short ones.  Slot `keep` stays; it is the one about to take the engine, if any, so it frees a slot.
    // False: it does not fit, or the host cannot spare the bytes.
    bool fit(size_t extra, size_t keep) {
        const size_t budget = (size_t) o_.park_mib << 20;
        for (;;) {
            const Held h = held(cur_);
            const size_t leaving = keep < slots_.size() && keep != cur_ && !slots_[keep].seq.empty() ? 1 : 0;
            if (h.bytes + extra <= budget && h.count - leaving <= (size_t) o_.park_slots) break;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && i != keep && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) return false;
#if STRATA_POLY_HAVE_DISK_STORE
            if (disk_ && disk_->enabled()) {
                spill_slot_to_disk_async(slots_[out], out);
            } else
#endif
            if (o_.spill_disk_conv)
                (void) spill_slot_to_disk(out, /*sync_heap=*/false, /*nonblocking_io=*/false);
            slots_[out] = Slot{};
            ++evictions_;
        }
        return extra == 0 || !o_.admit || o_.admit(extra);
    }

    // Copies the rows the current conversation still has only in the engine, up to its last checkpoint; what it
    // read after that cannot be come back to and is dropped.  False: it cannot be kept in RAM (it may still have
    // overflowed asynchronously to the disk tier when enabled).
    bool park(size_t keep, std::vector<Checkpoint>* pre_trim_marks = nullptr, bool allow_disk_fallback = false) {
        Slot& s = cur();
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) return park_with_disk(keep);
#endif
        if (o_.park_mib < 1 || o_.park_slots < 1 || s.marks.empty() || s.marks.back().pos < o_.park_min) return false;
        const Clock::time_point t0 = Clock::now();
        const int64_t end = s.marks.back().pos, from = saved(s);
        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            // The engine cannot save the rows (its paged cold pool is short): not kept, as if evicted.
            if (from < end && !e_.prepare_save_rows(end)) {
                say("skipped", end, t0, slots_.size());
                return false;
            }
        }
        cut(s, end);
        std::vector<Checkpoint> saved_marks;
        bool trimmed = false;
        if (o_.park_checkpoints >= 2 && s.marks.size() > 1) {
            saved_marks = s.marks;
            trim_marks_for_park(s);
            trimmed = (s.marks.size() != saved_marks.size());
        }
        const size_t orig_rows = s.rows.size();
        const size_t bytes = (size_t) (end - from) * e_.row_bytes();
        const BlobPtr b = from < end && fit(bytes, keep) ? blob(bytes) : nullptr;
        if (from < end && !b) {
            if (allow_disk_fallback && o_.spill_disk_conv_direct) (void) spill_current_to_disk_sync(s, end);
            if (trimmed) s.marks = std::move(saved_marks);
            say("skipped", end, t0, slots_.size());
            return false;
        }
        if (b) {
            e_.save_rows(from, end - from, b->data());
            s.rows.push_back({b, from, end - from, end - from});
        }
        if (!fit(0, keep)) {
            if (allow_disk_fallback && o_.spill_disk_conv_direct) (void) spill_current_to_disk_sync(s, end);
            if (o_.park_checkpoints > 0) {
                if (s.rows.size() > orig_rows) s.rows.resize(orig_rows);
                if (trimmed) s.marks = std::move(saved_marks);
            }
            return false;
        }
        if (pre_trim_marks && trimmed) *pre_trim_marks = std::move(saved_marks);
        say("parked", end, t0, cur_);
        return true;
    }

    // An empty slot other than `keep`.
    size_t take(size_t keep) {
        size_t out = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == keep) continue;
            if (slots_[i].seq.empty()) return i;
            if (out == slots_.size() || slots_[i].stamp < slots_[out].stamp) out = i;
        }
        slots_[out] = Slot{};   // park() left one empty, so this is not reached
        ++evictions_;
        return out;
    }

    // Slot i takes the engine, with its rows before `need` back in the caches.  The conversation that leaves is
    // parked if it can be.  Rows that both have from the same blob are in the caches already.
    void enter(size_t i, int64_t need) {
        const Clock::time_point t0 = Clock::now();
        const Slot& in = slots_[i];
        int64_t have = 0;
        for (size_t k = 0; k < in.rows.size() && k < cur().rows.size() && in.rows[k].blob == cur().rows[k].blob; ++k) {
            have = in.rows[k].first + std::min(in.rows[k].keep, cur().rows[k].keep);
            if (in.rows[k].keep != cur().rows[k].keep) break;
        }
        if (cur().seq.empty() || !park(i, nullptr, true)) slots_[cur_] = Slot{};
        for (const Rows& r : in.rows) {
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        cur_ = i;
        say("restored", need, t0, slots_.size());
    }

    // Parks the current conversation whole and goes on at `at` in a copy of its start, which shares what is
    // saved.  False: it cannot be parked.
    bool branch(int64_t at) {
        const size_t from = cur_;
        std::vector<Checkpoint> pre_trim_marks;
        if (!park(slots_.size(), &pre_trim_marks, /*allow_disk_fallback=*/false)) return false;
        const size_t to = take(from);
        const Slot& a = slots_[from];
        const std::vector<Checkpoint>& src_marks = pre_trim_marks.empty() ? a.marks : pre_trim_marks;
        Slot b;
        b.seq.assign(a.seq.begin(), a.seq.begin() + (std::ptrdiff_t) at);
        b.prompt = std::min(a.prompt, at);
        b.last_turn = (a.last_turn <= at) ? a.last_turn : -1;
        b.last_prefix = (a.last_prefix <= at) ? a.last_prefix : -1;
        b.last_fork = (a.last_fork <= at) ? a.last_fork : -1;
        for (const Checkpoint& m : src_marks)
            if (m.pos <= at) b.marks.push_back(m);
        for (const Rows& r : a.rows)
            if (r.first < at) b.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        const size_t full_blocks = at > 0 ? (size_t) (at / 4096) : 0;
        const size_t copy_blocks = std::min(full_blocks, a.disk_blocks.size());
        b.disk_blocks.assign(a.disk_blocks.begin(), a.disk_blocks.begin() + (std::ptrdiff_t) copy_blocks);
        slots_[to] = std::move(b);
        cur_ = to;
        return true;
    }

    // `with` is the current slot when its conversation is the one just parked.
    void say(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note = "") const {
        if (!o_.log) return;
        const Held h = held(with);
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes, evictions_);
    }

    void init_disk_tier() {
#if STRATA_POLY_HAVE_DISK_STORE
        if (o_.read_disk_env) {
            auto env_i64 = [](const char* name, int64_t& dst) {
                if (const char* v = std::getenv(name); v && v[0]) {
                    char* end = nullptr;
                    const long long parsed = std::strtoll(v, &end, 10);
                    if (end != v && *end == '\0' && parsed >= 0) dst = (int64_t) parsed;
                }
            };
            if (o_.disk_dir.empty()) {
                if (const char* d = std::getenv("STRATA_POLY_CONV_DISK_DIR"); d && d[0]) o_.disk_dir = d;
            }
            if (!o_.disk_dir.empty()) {
                if (o_.disk_mib == 0) env_i64("STRATA_POLY_CONV_DISK_MIB", o_.disk_mib);
                if (o_.disk_queue_mib == 4096) env_i64("STRATA_POLY_CONV_DISK_QUEUE_MIB", o_.disk_queue_mib);
                if (o_.disk_min_tokens == 1024) env_i64("STRATA_POLY_CONV_DISK_MIN_TOKENS", o_.disk_min_tokens);
            }
            if (o_.prefault_mib == 0) env_i64("STRATA_POLY_CONV_PREFAULT_MIB", o_.prefault_mib);
        }
        if (o_.disk_dir.empty()) return;

        DiskStoreOptions dopts;
        dopts.dir = o_.disk_dir;
        dopts.identity = o_.disk_identity != 0 ? o_.disk_identity : derive_disk_identity();
        const int64_t eff_mib = o_.disk_mib > 0 ? o_.disk_mib : 16384;
        dopts.budget_bytes = (uint64_t) eff_mib << 20;
        dopts.space_floor_bytes = o_.disk_space_floor_bytes;
        dopts.log = o_.log;

        auto st = std::make_unique<DiskConversationStore>();
        std::string err;
        if (!st->open(dopts, err)) {
            if (o_.log) std::fprintf(o_.log, "strata-poly: %s; disk tier disabled\n", err.c_str());
            return;
        }
        disk_ = std::move(st);
        if (o_.prefault_mib > 0 && e_.row_bytes() > 0) {
            prefault_ = std::make_unique<PrefaultPool>((uint64_t) o_.prefault_mib << 20,
                                                       (size_t) kDiskBlockCells * e_.row_bytes(), o_.admit);
        }
        if (o_.log) {
            const DiskStoreStats ds = disk_->stats();
            std::fprintf(o_.log,
                         "strata-poly: conversation disk cache: dir=%s budget=%lld MiB queue=%lld MiB "
                         "min_tokens=%lld prefault=%lld MiB indexed_files=%zu indexed_bytes=%llu\n",
                         o_.disk_dir.c_str(), (long long) eff_mib, (long long) o_.disk_queue_mib,
                         (long long) o_.disk_min_tokens, (long long) o_.prefault_mib, ds.files,
                         (unsigned long long) ds.bytes);
        }
#endif
    }

    void shutdown_disk_tier() {
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) {
            // Persist any parked RAM slots before shutting down so conversations survive clean restart.
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == cur_ || slots_[i].seq.empty()) continue;
                spill_slot_to_disk_async(slots_[i], i);
            }
            disk_->flush();
            disk_->close();
        }
        prefault_.reset();
        disk_.reset();
#endif
    }

#if STRATA_POLY_HAVE_DISK_STORE
    uint64_t derive_disk_identity() const {
        uint64_t h = 0x504F4C594449534Bull;
        const uint64_t rb = (uint64_t) e_.row_bytes();
        const uint64_t sb = (uint64_t) e_.state_bytes();
        h = disk_store_hash(&rb, sizeof rb, h);
        h = disk_store_hash(&sb, sizeof sb, h);
        if constexpr (requires(const E& x) { x.kv_format(); }) {
            const int64_t kvf = (int64_t) e_.kv_format();
            h = disk_store_hash(&kvf, sizeof kvf, h);
        }
        if constexpr (requires(const E& x) { x.row_format_tag(); }) {
            const std::string tag = e_.row_format_tag();
            const uint64_t tlen = (uint64_t) tag.size();
            h = disk_store_hash(&tlen, sizeof tlen, h);
            if (!tag.empty()) h = disk_store_hash(tag.data(), tag.size(), h);
        }
        if constexpr (requires(const E& x) { x.checkpoint_dtype(); }) {
            const uint8_t dt = static_cast<uint8_t>(e_.checkpoint_dtype());
            h = disk_store_hash(&dt, sizeof dt, h);
        }
        if constexpr (requires(const E& x) { x.model_views(); }) {
            for (const auto& [data, size] : e_.model_views()) {
                const uint64_t sz = (uint64_t) size;
                h = disk_store_hash(&sz, sizeof sz, h);
                if (data && size > 0) {
                    const size_t edge = std::min<size_t>(size, 1u << 20);
                    h = disk_store_hash(data, edge, h);
                    h = disk_store_hash(data + (size - edge), edge, h);
                }
            }
        }
        return h;
    }

    uint64_t disk_queue_cap() const {
        return o_.disk_queue_mib > 0 ? ((uint64_t) o_.disk_queue_mib << 20) : 0;
    }

    std::shared_ptr<DiskHostBuffer> acquire_disk_buf(size_t bytes) {
        if (prefault_) return prefault_->acquire(bytes);
        auto b = std::make_shared<DiskHostBuffer>(bytes, false);
        return b->ptr || bytes == 0 ? b : nullptr;
    }

    // Copy a Spill blob into a detached immutable DiskHostBuffer so the background writer never races Spill::release().
    DiskByteSource detach_blob(const BlobPtr& b) {
        if (!b || !b->data()) return {};
        auto buf = acquire_disk_buf(b->bytes());
        if (!buf) return {};
        if (b->bytes() > 0) std::memcpy(buf->data(), b->data(), b->bytes());
        return DiskByteSource::from_buffer(std::move(buf));
    }

    void say_disk(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note) const {
        if (!o_.log) return;
        const Held h = held(with);
        const DiskStoreStats ds = disk_ ? disk_->stats() : DiskStoreStats{};
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu "
                     "disk_files=%zu disk_bytes=%llu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes,
                     evictions_, ds.files, (unsigned long long) ds.bytes);
    }

    // Move an already-parked RAM slot to the async disk writer when evicted from RAM or on clean shutdown.
    bool spill_slot_to_disk_async(const Slot& s, size_t /*slot_idx*/) {
        if (!disk_ || !disk_->enabled() || s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        if (end < o_.disk_min_tokens || saved(s) < end) return false;
        std::vector<int32_t> cut_seq(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_seq)) return true;

        DiskConversationSnapshot snap;
        snap.tokens = std::move(cut_seq);
        snap.prompt_tokens = std::min(s.prompt, end);
        snap.row_bytes = e_.row_bytes();
        snap.state_bytes = e_.state_bytes();

        for (size_t i = 0; i < s.marks.size(); ++i) {
            if (s.marks[i].pos > end) break;
            DiskCheckpointSnapshot cp;
            cp.pos = s.marks[i].pos;
            cp.is_root = (i == 0);
            cp.state = detach_blob(s.marks[i].state);
            if (!cp.state.read) return false;
            snap.checkpoints.push_back(std::move(cp));
        }
        // Extract contiguous 4096-cell blocks from row 0 if aligned; any trailing/non-aligned spans go to tail_spans.
        int64_t next_block_row = 0;
        for (const Rows& r : s.rows) {
            if (r.first >= end) break;
            const int64_t keep = std::min(r.keep, end - r.first);
            if (keep <= 0) continue;
            if (r.first == next_block_row && r.count == kDiskBlockCells && keep == kDiskBlockCells) {
                const int64_t b = next_block_row / kDiskBlockCells;
                const uint64_t pfx =
                    disk_prefix_key(snap.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                if ((size_t) b < s.disk_blocks.size() && s.disk_blocks[(size_t) b].first == pfx &&
                    disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                    snap.blocks.push_back({b, s.disk_blocks[(size_t) b].second, {}});
                } else {
                    DiskByteSource bs = detach_blob(r.blob);
                    if (!bs.read) return false;
                    snap.blocks.push_back({b, 0, std::move(bs)});
                }
                next_block_row += kDiskBlockCells;
            } else {
                DiskByteSource bs = detach_blob(r.blob);
                if (!bs.read) return false;
                snap.tail_spans.push_back({r.first, r.count, keep, std::move(bs)});
                next_block_row = -1;  // stop matching full blocks once a non-block span starts
            }
        }
        const uint64_t qcap = disk_queue_cap();
        if (!disk_->fits(snap.estimated_bytes(), qcap)) return false;
        const Clock::time_point t0 = Clock::now();
        if (disk_->put(std::move(snap), qcap)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, spill)");
            return true;
        }
        return false;
    }

    // Park cur() when disk tier is enabled:
    //  1) If RAM park is allowed and fits, capture in aligned 4096-cell blocks + tail in RAM (zero-cost spill later).
    //  2) Otherwise (RAM park disabled, budget full, or admit() refused — Basalt ff4268e3), overflow straight to disk
    //     asynchronously via detached 4096-cell blocks (with streamed direct write fallback if queue cap is too tight).
    bool park_with_disk(size_t keep) {
        Slot& s = cur();
        if (s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        const bool ram_eligible = (o_.park_mib >= 1 && o_.park_slots >= 1 && end >= o_.park_min);
        const bool disk_eligible = (end >= o_.disk_min_tokens);
        if (!ram_eligible && !disk_eligible) return false;

        const Clock::time_point t0 = Clock::now();
        cut(s, end);

        if (ram_eligible) {
            // Trim trailing partial block in s.rows if end now reaches a full 4096-cell block boundary past it.
            std::vector<Rows> aligned_rows = s.rows;
            if (!aligned_rows.empty()) {
                const Rows& last = aligned_rows.back();
                if (last.first % kDiskBlockCells == 0 && last.count < kDiskBlockCells &&
                    end >= last.first + kDiskBlockCells) {
                    aligned_rows.pop_back();
                }
            }
            const int64_t from = aligned_rows.empty() ? 0 : aligned_rows.back().first + aligned_rows.back().keep;
            const size_t need = from < end ? (size_t) (end - from) * e_.row_bytes() : 0;
            if (fit(need, keep)) {
                bool alloc_ok = true;
                std::vector<Rows> added;
                int64_t pos = from;
                while (pos < end) {
                    const int64_t chunk =
                        (pos % kDiskBlockCells == 0 && end - pos >= kDiskBlockCells) ? kDiskBlockCells : (end - pos);
                    const BlobPtr b = blob((size_t) chunk * e_.row_bytes());
                    if (!b) {
                        alloc_ok = false;
                        break;
                    }
                    e_.save_rows(pos, chunk, b->data());
                    added.push_back({b, pos, chunk, chunk});
                    pos += chunk;
                }
                if (alloc_ok) {
                    s.rows = std::move(aligned_rows);
                    for (Rows& r : added) s.rows.push_back(std::move(r));
                    if (fit(0, keep)) {
                        say("parked", end, t0, cur_);
                        return true;
                    }
                }
            }
        }

        // RAM refused (or park_mib == 0 / admit() returned false): overflow straight to disk (Basalt ff4268e3)!
        if (!disk_eligible) {
            say("skipped", end, t0, slots_.size());
            return false;
        }
        park_current_to_disk(s, end, t0);
        return false;  // not held in RAM slots_
    }

    void park_current_to_disk(const Slot& s, int64_t end, Clock::time_point t0) {
        const size_t rb = e_.row_bytes();
        const size_t sb = e_.state_bytes();
        const int64_t nb = end / kDiskBlockCells;
        const int64_t tail_from = nb * kDiskBlockCells;
        const int64_t tail_n = end - tail_from;
        const uint64_t qcap = disk_queue_cap();

        // Pre-flight size estimate BEFORE any GPU save_rows() DMA (fits-before-evict / zero wasted copies!).
        const auto align4k = [](uint64_t v) -> uint64_t { return (v + kDiskAlign - 1) / kDiskAlign * kDiskAlign; };
        const size_t kept_cp_count = std::min<size_t>(s.marks.size(), (size_t) (1 + kDiskTurnStates));
        const uint64_t est_disk =
            kDiskAlign * 4 + (uint64_t) end * sizeof(int32_t) +
            (uint64_t) kept_cp_count * (align4k(sb) + kDiskAlign * 3) +
            (uint64_t) nb * (align4k((uint64_t) kDiskBlockCells * rb) + kDiskAlign * 3) +
            (tail_n > 0 ? align4k((uint64_t) tail_n * rb) : 0);

        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk budget/space)");
            return;
        }

        // Find any aligned 4096-cell block already in s.rows (avoid GPU DMA).
        auto find_ram_block = [&](int64_t block_idx) -> const Rows* {
            const int64_t row0 = block_idx * kDiskBlockCells;
            for (const Rows& r : s.rows) {
                if (r.first == row0 && r.count == kDiskBlockCells && r.keep == kDiskBlockCells) return &r;
            }
            return nullptr;
        };

        auto build_async_snapshot = [&](bool allow_existing, DiskConversationSnapshot& snap, bool& oom) -> bool {
            oom = false;
            snap = DiskConversationSnapshot{};
            snap.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
            snap.prompt_tokens = std::min(s.prompt, end);
            snap.row_bytes = rb;
            snap.state_bytes = sb;

            // Keep root + last kDiskTurnStates checkpoints.
            std::vector<size_t> keep_idx;
            if (!s.marks.empty()) {
                keep_idx.push_back(0);
                const size_t start_tail = s.marks.size() > (size_t) kDiskTurnStates ? s.marks.size() - kDiskTurnStates : 1;
                for (size_t i = start_tail; i < s.marks.size(); ++i) {
                    if (i != 0) keep_idx.push_back(i);
                }
            }
            for (size_t idx : keep_idx) {
                DiskCheckpointSnapshot cp;
                cp.pos = s.marks[idx].pos;
                cp.is_root = (idx == 0);
                cp.state = detach_blob(s.marks[idx].state);
                if (!cp.state.read) {
                    oom = true;
                    return false;
                }
                snap.checkpoints.push_back(std::move(cp));
            }

            // Compute resident RAM cost first so we never DMA if the async queue cap cannot take it.
            uint64_t ram_need = (uint64_t) end * sizeof(int32_t) + (uint64_t) snap.checkpoints.size() * sb +
                                (uint64_t) tail_n * rb;
            std::vector<uint64_t> reuse_keys((size_t) nb, 0);
            for (int64_t b = 0; b < nb; ++b) {
                if (allow_existing && (size_t) b < s.disk_blocks.size()) {
                    const uint64_t pfx =
                        disk_prefix_key(snap.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                    if (s.disk_blocks[(size_t) b].first == pfx && disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                        reuse_keys[(size_t) b] = s.disk_blocks[(size_t) b].second;
                        continue;
                    }
                }
                ram_need += (uint64_t) kDiskBlockCells * rb;
            }
            if (!disk_->takes(ram_need, qcap)) return false;

            snap.blocks.reserve((size_t) nb);
            for (int64_t b = 0; b < nb; ++b) {
                if (reuse_keys[(size_t) b] != 0) {
                    snap.blocks.push_back({b, reuse_keys[(size_t) b], {}});
                    continue;
                }
                if (const Rows* rr = find_ram_block(b)) {
                    DiskByteSource bs = detach_blob(rr->blob);
                    if (!bs.read) {
                        oom = true;
                        return false;
                    }
                    snap.blocks.push_back({b, 0, std::move(bs)});
                } else {
                    auto buf = acquire_disk_buf((size_t) kDiskBlockCells * rb);
                    if (!buf) {
                        oom = true;
                        return false;
                    }
                    e_.save_rows(b * kDiskBlockCells, kDiskBlockCells, buf->data());
                    snap.blocks.push_back({b, 0, DiskByteSource::from_buffer(std::move(buf))});
                }
            }
            if (tail_n > 0) {
                auto tbuf = acquire_disk_buf((size_t) tail_n * rb);
                if (!tbuf) {
                    oom = true;
                    return false;
                }
                e_.save_rows(tail_from, tail_n, tbuf->data());
                snap.tail_spans.push_back({tail_from, tail_n, tail_n, DiskByteSource::from_buffer(std::move(tbuf))});
            }
            return true;
        };

        // Try fast non-blocking async queue first (retry once without existing_key if a block was concurrently evicted).
        for (int pass = 0; pass < 2; ++pass) {
            DiskConversationSnapshot snap;
            bool oom = false;
            if (!build_async_snapshot(pass == 0, snap, oom)) break;
            if (disk_->put(std::move(snap), qcap)) {
                say_disk("parked", end, t0, slots_.size(), " (disk, async)");
                return;
            }
            if (pass == 0 && s.disk_blocks.empty()) break;
        }

        // Fallback: streamed direct write (c1ecc085) using a single reusable 4096-cell staging buffer (no full RAM copy!).
        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk queue/budget)");
            return;
        }
        DiskConversationSnapshot direct;
        direct.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        direct.prompt_tokens = std::min(s.prompt, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        if (!s.marks.empty()) {
            std::vector<size_t> keep_idx{0};
            const size_t start_tail = s.marks.size() > (size_t) kDiskTurnStates ? s.marks.size() - kDiskTurnStates : 1;
            for (size_t i = start_tail; i < s.marks.size(); ++i) {
                if (i != 0) keep_idx.push_back(i);
            }
            for (size_t idx : keep_idx) {
                const uint8_t* p = s.marks[idx].state->data();
                if (!p) return;
                direct.checkpoints.push_back({s.marks[idx].pos, idx == 0, DiskByteSource::from_raw(p, sb)});
            }
        }
        auto single_stage = std::make_shared<DiskHostBuffer>(
            (size_t) std::max<int64_t>(nb > 0 ? kDiskBlockCells : 0, tail_n) * rb, false);
        if (!single_stage->ptr && (nb > 0 || tail_n > 0)) {
            say("skipped", end, t0, slots_.size(), " (disk oom)");
            return;
        }
        auto staged_from = std::make_shared<int64_t>(-1);
        auto make_engine_source = [&](int64_t row_first, int64_t row_count) -> DiskByteSource {
            DiskByteSource bs;
            bs.size = (uint64_t) row_count * rb;
            bs.read = [this, single_stage, staged_from, row_first, row_count, rb](uint64_t off, uint8_t* dst,
                                                                                  uint64_t n) -> bool {
                if (*staged_from != row_first) {
                    e_.save_rows(row_first, row_count, single_stage->data());
                    *staged_from = row_first;
                }
                const uint64_t total = (uint64_t) row_count * rb;
                if (off > total || n > total - off) return false;
                if (n > 0) std::memcpy(dst, single_stage->data() + off, (size_t) n);
                return true;
            };
            return bs;
        };
        for (int64_t b = 0; b < nb; ++b) {
            direct.blocks.push_back({b, 0, make_engine_source(b * kDiskBlockCells, kDiskBlockCells)});
        }
        if (tail_n > 0) {
            direct.tail_spans.push_back({tail_from, tail_n, tail_n, make_engine_source(tail_from, tail_n)});
        }
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, streamed)");
        } else {
            say("skipped", end, t0, slots_.size(), " (disk write failed)");
        }
    }

    // Read-only flush of a slot whose rows [0..end) and checkpoint at `end` are already fully
    // saved in RAM (`s.rows` + `s.marks`) into `.bcs` DiskConversationStore without touching VRAM.
    // Tries async enqueue when host RAM admission allows, otherwise streams zero-copy via disk_->write().
    bool flush_ram_slot_to_disk_store_locked(const Slot& s, size_t slot_idx) {
        if (!disk_ || !disk_->enabled() || s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        if (end < std::max<int64_t>(o_.disk_min_tokens, 1) || saved(s) < end) return false;
        std::vector<int32_t> cut_seq(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_seq)) return true;

        const size_t rb = e_.row_bytes(), sb = e_.state_bytes();
        if (rb == 0 || sb == 0) return false;

        // Check host RAM admission BEFORE copying parked RAM blobs into async queue buffers.
        const uint64_t async_ram_need = (uint64_t) end * rb + (uint64_t) std::min<size_t>(s.marks.size(), (size_t) (1 + kDiskTurnStates)) * sb;
        bool async_ram_ok = true;
        if (o_.admit && !o_.admit((size_t) std::min<uint64_t>(async_ram_need, SIZE_MAX))) async_ram_ok = false;
        if (async_ram_ok && o_.available) {
            if (const auto avail = o_.available(); avail && async_ram_need >= *avail) async_ram_ok = false;
        }
        if (async_ram_ok && spill_slot_to_disk_async(s, slot_idx)) return true;

        DiskConversationSnapshot direct;
        direct.tokens = std::move(cut_seq);
        direct.prompt_tokens = std::min(s.prompt, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        std::vector<size_t> keep_idx;
        for (size_t i = 0; i < s.marks.size(); ++i) {
            if (s.marks[i].pos <= end) keep_idx.push_back(i);
        }
        const size_t max_cps = (size_t) (1 + kDiskTurnStates);
        if (keep_idx.size() > max_cps) {
            std::vector<size_t> pruned;
            pruned.push_back(keep_idx.front());
            const size_t start = keep_idx.size() - (size_t) kDiskTurnStates;
            for (size_t k = std::max<size_t>(start, 1); k < keep_idx.size(); ++k) pruned.push_back(keep_idx[k]);
            keep_idx = std::move(pruned);
        }
        for (size_t i = 0; i < keep_idx.size(); ++i) {
            const Checkpoint& m = s.marks[keep_idx[i]];
            const uint8_t* p = m.state ? m.state->data() : nullptr;
            if (!p) return false;
            direct.checkpoints.push_back({m.pos, i == 0, DiskByteSource::from_raw(p, sb)});
        }
        int64_t next_block_row = 0;
        for (const Rows& r : s.rows) {
            if (r.first >= end) break;
            const int64_t keep = std::min(r.keep, end - r.first);
            if (keep <= 0) continue;
            const uint8_t* p = r.blob ? r.blob->data() : nullptr;
            if (!p) return false;
            if (r.first == next_block_row && r.count == kDiskBlockCells && keep == kDiskBlockCells) {
                const int64_t b = next_block_row / kDiskBlockCells;
                const uint64_t pfx =
                    disk_prefix_key(direct.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                if ((size_t) b < s.disk_blocks.size() && s.disk_blocks[(size_t) b].first == pfx &&
                    disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                    direct.blocks.push_back({b, s.disk_blocks[(size_t) b].second, {}});
                } else {
                    direct.blocks.push_back({b, 0, DiskByteSource::from_raw(p, (uint64_t) kDiskBlockCells * rb)});
                }
                next_block_row += kDiskBlockCells;
            } else {
                direct.tail_spans.push_back(
                    {r.first, r.count, keep, DiskByteSource::from_raw(p, (uint64_t) r.count * rb)});
                next_block_row = -1;
            }
        }
        if (!disk_->may_take(direct.estimated_bytes())) return false;
        const Clock::time_point t0 = Clock::now();
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, flush)");
            return true;
        }
        return false;
    }

    bool flush_parked_to_disk_store_locked(size_t idx) {
        if (idx >= slots_.size()) return false;
        return flush_ram_slot_to_disk_store_locked(slots_[idx], idx);
    }

    // Read-only flush of a completed VRAM sequence currently bound on `e_` (either `cur_` with
    // `opt_slot = &cur()`, or an idle `--batch` slot `1..batch` with `opt_slot = nullptr`) into
    // the `.bcs` DiskConversationStore without mutating live VRAM or `cur_`.
    bool flush_bound_to_disk_store_locked(const std::vector<int32_t>& tokens, int64_t prompt_tokens,
                                          const Slot* opt_slot) {
        if (!disk_ || !disk_->enabled()) return false;
        const size_t rb = e_.row_bytes(), sb = e_.state_bytes();
        if (rb == 0 || sb == 0) return false;
        const int64_t n = (int64_t) tokens.size();
        const int64_t min_tok = std::max<int64_t>(o_.disk_min_tokens, 1);
        if (n < min_tok) return false;

        bool eng_at_n = true;
        if constexpr (requires(const E& e) { e.pos(); }) {
            eng_at_n = (e_.pos() == n);
        }
        int64_t end = n;
        bool need_live_end_state = true;
        if (opt_slot != nullptr) {
            if (at_end(*opt_slot)) {
                end = n;
                need_live_end_state = false;
            } else if (!eng_at_n) {
                if (opt_slot->marks.empty()) return false;
                end = opt_slot->marks.back().pos;
                if (end < min_tok) return false;
                need_live_end_state = false;
            }
        } else if (!eng_at_n) {
            return false;
        }
        for (int64_t i = 0; i < end; ++i)
            if (tokens[(size_t) i] < 0) return false;

        // If every row [0..end) and checkpoint at `end` are already in RAM, flush purely from RAM
        // without touching `e_` (safe even when `e_.pos() < end`).
        if (opt_slot != nullptr && !need_live_end_state && saved(*opt_slot) >= end) {
            return flush_ram_slot_to_disk_store_locked(*opt_slot, cur_);
        }

        // Any path below may call `e_.save_rows()` up to `end`; strictly reject stale/truncated VRAM!
        if constexpr (requires(const E& e) { e.pos(); }) {
            if (e_.pos() < end) return false;
        }

        std::vector<int32_t> cut_tokens(tokens.begin(), tokens.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_tokens)) return true;

        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            if (!e_.prepare_save_rows(end)) return false;
        }

        const int64_t nb = end / kDiskBlockCells;
        const int64_t tail_from = nb * kDiskBlockCells;
        const int64_t tail_n = end - tail_from;
        const uint64_t qcap = disk_queue_cap();

        const auto align4k = [](uint64_t v) -> uint64_t { return (v + kDiskAlign - 1) / kDiskAlign * kDiskAlign; };
        const size_t raw_cp_count = (opt_slot ? opt_slot->marks.size() : 0) + (need_live_end_state ? 1 : 0);
        const size_t kept_cp_count = std::min<size_t>(std::max<size_t>(raw_cp_count, 1), (size_t) (1 + kDiskTurnStates));
        const uint64_t est_disk =
            kDiskAlign * 4 + (uint64_t) end * sizeof(int32_t) +
            (uint64_t) kept_cp_count * (align4k(sb) + kDiskAlign * 3) +
            (uint64_t) nb * (align4k((uint64_t) kDiskBlockCells * rb) + kDiskAlign * 3) +
            (tail_n > 0 ? align4k((uint64_t) tail_n * rb) : 0);
        const Clock::time_point t0 = Clock::now();
        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk flush budget/space)");
            return false;
        }

        std::shared_ptr<std::vector<uint8_t>> end_state_vec;
        if (need_live_end_state) {
            end_state_vec = std::make_shared<std::vector<uint8_t>>(sb);
            e_.save_state(end_state_vec->data());
        }

        auto append_checkpoints = [&](DiskConversationSnapshot& snap, bool detach_blobs) -> bool {
            if (opt_slot != nullptr) {
                std::vector<size_t> keep_idx;
                for (size_t i = 0; i < opt_slot->marks.size(); ++i) {
                    if (opt_slot->marks[i].pos <= end) keep_idx.push_back(i);
                }
                const size_t max_cps = (size_t) (1 + kDiskTurnStates);
                const size_t extra =
                    (need_live_end_state && (keep_idx.empty() || opt_slot->marks[keep_idx.back()].pos < end)) ? 1 : 0;
                if (keep_idx.size() + extra > max_cps) {
                    std::vector<size_t> pruned;
                    pruned.push_back(keep_idx.front());
                    const size_t keep_tail = max_cps > 1 + extra ? (max_cps - 1 - extra) : 0;
                    const size_t start = keep_idx.size() > keep_tail ? keep_idx.size() - keep_tail : 1;
                    for (size_t k = std::max<size_t>(start, 1); k < keep_idx.size(); ++k) {
                        pruned.push_back(keep_idx[k]);
                    }
                    keep_idx = std::move(pruned);
                }
                for (size_t i = 0; i < keep_idx.size(); ++i) {
                    const Checkpoint& m = opt_slot->marks[keep_idx[i]];
                    DiskByteSource bs;
                    if (detach_blobs) {
                        bs = detach_blob(m.state);
                    } else if (m.state && m.state->data()) {
                        bs = DiskByteSource::from_raw(m.state->data(), sb);
                    }
                    if (!bs.read) return false;
                    snap.checkpoints.push_back({m.pos, i == 0, std::move(bs)});
                }
            }
            if (need_live_end_state && (snap.checkpoints.empty() || snap.checkpoints.back().pos < end)) {
                snap.checkpoints.push_back(
                    {end, snap.checkpoints.empty(), DiskByteSource::from_vector(end_state_vec)});
            }
            return !snap.checkpoints.empty() && snap.checkpoints.back().pos == end;
        };

        auto find_ram_block = [&](int64_t block_idx) -> const Rows* {
            if (!opt_slot) return nullptr;
            const int64_t row0 = block_idx * kDiskBlockCells;
            for (const Rows& r : opt_slot->rows) {
                if (r.first == row0 && r.count == kDiskBlockCells && r.keep == kDiskBlockCells) return &r;
            }
            return nullptr;
        };

        // 1. Try fast non-blocking async queue first when host RAM admission allows (avoid multi-GiB RAM spikes
        //    on tight hosts by falling straight through to the single-4096-cell streamed direct write below).
        for (int pass = 0; pass < 2; ++pass) {
            uint64_t ram_need = (uint64_t) end * sizeof(int32_t) + (uint64_t) kept_cp_count * sb +
                                (uint64_t) tail_n * rb;
            std::vector<uint64_t> reuse_keys((size_t) nb, 0);
            for (int64_t b = 0; b < nb; ++b) {
                if (pass == 0 && opt_slot && (size_t) b < opt_slot->disk_blocks.size()) {
                    const uint64_t pfx =
                        disk_prefix_key(cut_tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                    if (opt_slot->disk_blocks[(size_t) b].first == pfx &&
                        disk_->has_block(opt_slot->disk_blocks[(size_t) b].second)) {
                        reuse_keys[(size_t) b] = opt_slot->disk_blocks[(size_t) b].second;
                        continue;
                    }
                }
                ram_need += (uint64_t) kDiskBlockCells * rb;
            }
            bool async_ram_ok = disk_->takes(ram_need, qcap);
            if (async_ram_ok && o_.admit && !o_.admit((size_t) std::min<uint64_t>(ram_need, SIZE_MAX))) {
                async_ram_ok = false;
            }
            if (async_ram_ok && o_.available) {
                if (const auto avail = o_.available(); avail && ram_need >= *avail) async_ram_ok = false;
            }
            if (!async_ram_ok) break;

            DiskConversationSnapshot snap;
            snap.tokens = cut_tokens;
            snap.prompt_tokens = std::min(prompt_tokens, end);
            snap.row_bytes = rb;
            snap.state_bytes = sb;
            if (!append_checkpoints(snap, /*detach_blobs=*/true)) break;

            bool ok_blocks = true;
            snap.blocks.reserve((size_t) nb);
            for (int64_t b = 0; b < nb; ++b) {
                if (reuse_keys[(size_t) b] != 0) {
                    snap.blocks.push_back({b, reuse_keys[(size_t) b], {}});
                    continue;
                }
                if (const Rows* rr = find_ram_block(b)) {
                    DiskByteSource bs = detach_blob(rr->blob);
                    if (!bs.read) {
                        ok_blocks = false;
                        break;
                    }
                    snap.blocks.push_back({b, 0, std::move(bs)});
                } else {
                    auto buf = acquire_disk_buf((size_t) kDiskBlockCells * rb);
                    if (!buf) {
                        ok_blocks = false;
                        break;
                    }
                    e_.save_rows(b * kDiskBlockCells, kDiskBlockCells, buf->data());
                    snap.blocks.push_back({b, 0, DiskByteSource::from_buffer(std::move(buf))});
                }
            }
            if (!ok_blocks) break;
            if (tail_n > 0) {
                auto tbuf = acquire_disk_buf((size_t) tail_n * rb);
                if (!tbuf) break;
                e_.save_rows(tail_from, tail_n, tbuf->data());
                snap.tail_spans.push_back({tail_from, tail_n, tail_n, DiskByteSource::from_buffer(std::move(tbuf))});
            }
            if (disk_->put(std::move(snap), qcap)) {
                say_disk("parked", end, t0, slots_.size(), " (disk, flush async)");
                return true;
            }
            if (pass == 0 && (!opt_slot || opt_slot->disk_blocks.empty())) break;
        }

        // 2. Fallback: streamed direct write using a single reusable 4096-cell staging buffer.
        if (!disk_->may_take(est_disk)) return false;
        DiskConversationSnapshot direct;
        direct.tokens = std::move(cut_tokens);
        direct.prompt_tokens = std::min(prompt_tokens, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        if (!append_checkpoints(direct, /*detach_blobs=*/false)) return false;

        auto single_stage = std::make_shared<DiskHostBuffer>(
            (size_t) std::max<int64_t>(nb > 0 ? kDiskBlockCells : 0, tail_n) * rb, false);
        if (!single_stage->ptr && (nb > 0 || tail_n > 0)) return false;
        auto staged_from = std::make_shared<int64_t>(-1);
        auto make_engine_source = [&](int64_t row_first, int64_t row_count) -> DiskByteSource {
            DiskByteSource bs;
            bs.size = (uint64_t) row_count * rb;
            bs.read = [this, single_stage, staged_from, row_first, row_count, rb](uint64_t off, uint8_t* dst,
                                                                                  uint64_t len_b) -> bool {
                if (*staged_from != row_first) {
                    e_.save_rows(row_first, row_count, single_stage->data());
                    *staged_from = row_first;
                }
                const uint64_t total = (uint64_t) row_count * rb;
                if (off > total || len_b > total - off) return false;
                if (len_b > 0) std::memcpy(dst, single_stage->data() + off, (size_t) len_b);
                return true;
            };
            return bs;
        };
        for (int64_t b = 0; b < nb; ++b) {
            direct.blocks.push_back({b, 0, make_engine_source(b * kDiskBlockCells, kDiskBlockCells)});
        }
        if (tail_n > 0) {
            direct.tail_spans.push_back({tail_from, tail_n, tail_n, make_engine_source(tail_from, tail_n)});
        }
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, flush streamed)");
            return true;
        }
        return false;
    }

    int64_t restore_from_disk(const DiskMatch& dm) {
        const Clock::time_point t0 = Clock::now();
        disk_->touch(dm);
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        e_.reset();

        DiskRestoreResult res;
        std::string err;
        const bool ok = disk_->load_streamed(
            dm, res,
            [&](int64_t from, int64_t count, int64_t first, int64_t n, const uint8_t* data) -> bool {
                e_.load_rows(data, from, count, first, n);
                return true;
            },
            err);
        if (!ok || res.match_state.size() != e_.state_bytes()) {
            e_.reset();
            if (o_.log && !err.empty()) std::fprintf(o_.log, "strata-poly: %s\n", err.c_str());
            return 0;
        }
        e_.load_state(res.match_state.data(), dm.tokens);

        Slot in;
        in.seq = std::move(res.tokens);
        in.prompt = res.prompt_tokens;
        in.stamp = clock_;
        if (o_.checkpoints >= 1) {
            for (const auto& cp : res.checkpoints) {
                if (cp.state.size() != e_.state_bytes()) continue;
                const BlobPtr b = blob(e_.state_bytes());
                if (!b) continue;
                std::memcpy(b->data(), cp.state.data(), e_.state_bytes());
                in.marks.push_back({cp.pos, b});
            }
            if (in.marks.empty() || in.marks.back().pos != dm.tokens) {
                const BlobPtr b = blob(e_.state_bytes());
                if (b) {
                    std::memcpy(b->data(), res.match_state.data(), e_.state_bytes());
                    in.marks.push_back({dm.tokens, b});
                }
            }
            while (in.marks.size() > (size_t) o_.checkpoints) {
                std::vector<int64_t> pos;
                for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
                in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
            }
        }
        for (const auto& blk : res.blocks) {
            if ((size_t) blk.block_index == in.disk_blocks.size()) {
                in.disk_blocks.emplace_back(blk.prefix_key, blk.content_key);
            }
        }
        slots_[cur_] = std::move(in);
        say_disk("restored", dm.tokens, t0, slots_.size(), " (disk)");
        return dm.tokens;
    }
#endif

    E& e_;
    CacheOptions o_;
    mutable std::recursive_mutex m_;
    std::vector<Slot> slots_;           // the current conversation and the parked ones
    std::vector<PinnedEntry> pinned_;   // named & anonymous pinned prefixes beside them, never pushed out by chats
    std::vector<PinnedEntry> auto_prefixes_;   // Spill-backed auto-captured shared prefixes, LRU-managed independently
    std::vector<DiskConvEntry> disk_convs_;    // Dehydrated disk-backed parked conversations (metadata only in RAM)
    size_t cur_ = 0;
    uint64_t clock_ = 0;
    size_t evictions_ = 0;
    size_t disk_spills_ = 0;
    size_t disk_restores_ = 0;
    std::vector<Checkpoint> due_;   // inside()'s checkpoints, until read() makes them the conversation's
    std::vector<int64_t> after_;    // where the conversation's checkpoints are once that read is done
    int64_t turn_ = -1;             // turn_at()'s place in the prompt being read; -1: none
#if STRATA_POLY_HAVE_DISK_STORE
    std::unique_ptr<DiskConversationStore> disk_;
    std::unique_ptr<PrefaultPool> prefault_;
#endif
    int64_t prefix_ = -1;           // prefix_at()'s place in the prompt being read; -1: none
    int64_t fork_ = -1;             // dynamic Radix fork-point checkpoint armed by resume(); -1: none
    int64_t reused_branch_ = -1;    // slots_ checkpoint branched/reused by resume() for hot-node promotion; -1: none
    std::vector<int64_t> extra_marks_;  // explicit client breakpoints from extra_marks(); empty when none
};

}  // namespace strata::poly
