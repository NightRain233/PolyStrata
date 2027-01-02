// src/poly/duplex_session.hpp - model-agnostic streaming multimodal duplex session controller (--serve S* verbs).
#pragma once

#include "omni_wire.hpp"
#include "pos3d_map.hpp"
#include "vision_pictures.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

/// Mirrors `Engine::Image` without pulling `engine.hpp` into host-only unit tests.
struct DuplexImageSpan {
    int64_t at = 0;
    int n = 0;
    int nx = 0;
    const float* rows = nullptr;
};

struct DuplexSampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 20;
};

/// Parsed wire requests for the streaming duplex protocol (`SOPEN`/`SFEED`/`SSNAP`/`SRESTORE`/`SGEN`/`SSLIDE`/`SCLOSE`).
struct SopenReq {
    bool hidden = false;
    int snap_slots = 2;
    std::string hidden_shm;
};

struct SfeedReq {
    std::string pos3d;
    std::string emb;
    int32_t pad = -1;
    bool want_logits = false;
    std::string snap;
    std::vector<int32_t> ids;
};

struct SsnapReq {
    std::string tag;
};

struct SrestoreReq {
    std::string tag;
};

struct SgenReq {
    int64_t max_new = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 20;
    uint64_t seed = 0;
    bool has_seed = false;
    std::vector<int32_t> stop;
    std::vector<int32_t> ban;
    bool hidden = false;
    bool has_hidden = false;
};

struct SslideReq {
    int64_t keep = 0;
    int64_t drop_end = 0;
};

bool is_valid_duplex_tag(const std::string& tag) noexcept;
bool parse_sopen(const std::string& line, SopenReq& out, std::string& err);
bool parse_sfeed(const std::string& line, int n_vocab, SfeedReq& out, std::string& err);
bool parse_ssnap(const std::string& line, SsnapReq& out, std::string& err);
bool parse_srestore(const std::string& line, SrestoreReq& out, std::string& err);
bool parse_sgen(const std::string& line, int n_vocab, SgenReq& out, std::string& err);
bool parse_sslide(const std::string& line, SslideReq& out, std::string& err);

/// Transient SVE1 embedding buffers + absolute-row `DuplexImageSpan` descriptors for one `SFEED` call.
struct DuplexEmbeddings {
    std::vector<float> rows;
    std::vector<strata::vision_shm::ShmView> views;
    std::vector<DuplexImageSpan> spans;

    void release() noexcept {
        spans.clear();
        views.clear();
        rows.clear();
    }
};

/// Loads SVE1 records from `spec` (`file:<path>`, `shm:<name>[:<nbytes>]`, `mix:...`, or bare `<path>`),
/// validates width `n_embd`, and matches each record to consecutive `pad` runs in `ids` with absolute row offsets
/// `base_pos + local_offset`. Does not mutate `ids`. Returns empty string on success or an error message.
std::string load_duplex_sve1(const std::string& spec, int32_t pad, int n_embd, int64_t base_pos,
                             const std::vector<int32_t>& ids, DuplexEmbeddings& out);

/// Cross-platform file-backed `mmap` fixed-size ring buffer for streaming `last_hidden` vectors (`kRingSlots = 64`).
/// Never unlinks the caller-supplied file path on close/destruction.
class HiddenRingShm {
public:
    static constexpr uint32_t kRingSlots = 64u;

    HiddenRingShm() = default;
    ~HiddenRingShm() { close(); }
    HiddenRingShm(const HiddenRingShm&) = delete;
    HiddenRingShm& operator=(const HiddenRingShm&) = delete;

    bool open(const std::string& path, int n_embd, std::string& err);
    void close() noexcept;

    bool mapped() const noexcept { return ptr_ != nullptr; }
    uint32_t slots() const noexcept { return ptr_ ? kRingSlots : 0u; }
    int n_embd() const noexcept { return n_embd_; }
    size_t total_bytes() const noexcept { return bytes_; }

    /// Writes `n_embd_` floats into `slot_idx = cursor % kRingSlots` with a release fence and returns `slot_idx`.
    uint32_t write_slot(uint64_t cursor, const float* src) noexcept;
    const float* slot_ptr(uint32_t slot_idx) const noexcept;

private:
    float* ptr_ = nullptr;
    size_t bytes_ = 0;
    int n_embd_ = 0;
#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

/// Minimal abstract backend interface decoupling `DuplexSession` from GPU `Engine` for host-only C++ unit testing.
class DuplexBackend {
public:
    virtual ~DuplexBackend() = default;

    virtual int n_vocab() const = 0;
    virtual int n_embd() const = 0;
    virtual int max_context() const = 0;
    virtual int max_rows() const = 0;
    virtual int64_t whole(int64_t at, int64_t m) const {
        (void) at;
        return m;
    }
    virtual int64_t pos() const = 0;
    virtual size_t state_bytes() const = 0;
    virtual bool sees() const = 0;

    virtual void reset() = 0;
    virtual void clear_pos3d() = 0;
    virtual void append_pos3d(Pos3dSpan span) = 0;
    virtual void truncate_pos3d(int64_t new_pos) = 0;
    virtual const Pos3dMap& pos3d_map() const = 0;
    virtual void set_images(const DuplexImageSpan* spans, int n) = 0;

    virtual void set_capture_last_hidden(bool on) noexcept = 0;
    virtual bool capture_last_hidden() const noexcept = 0;
    virtual bool last_hidden_valid() const noexcept = 0;
    virtual const float* last_hidden() const noexcept = 0;
    virtual void invalidate_last_hidden() noexcept = 0;

    virtual void eval(const int32_t* tokens, int n, bool want_logits) = 0;
    virtual const float* logits() const = 0;
    virtual void save_state(uint8_t* dst) = 0;
    virtual void load_state(const uint8_t* src, int64_t pos) = 0;
    /// Optional non-blocking pinned snapshot slot fast path (single-card CUDA raw-FP32).
    /// Returning false causes `DuplexSession` to fall back transparently to `save_state()` / `load_state()`.
    virtual bool save_state_slot_fast(int slot_idx, size_t bytes) {
        (void) slot_idx;
        (void) bytes;
        return false;
    }
    virtual bool load_state_slot_fast(int slot_idx, int64_t pos) {
        (void) slot_idx;
        (void) pos;
        return false;
    }
    virtual void release_fast_snap_slots() noexcept {}
    virtual bool compact_kv(int64_t keep_prefix, int64_t drop_end, std::string& err) {
        (void) keep_prefix;
        (void) drop_end;
        err = "compact_kv unsupported";
        return false;
    }

    virtual int32_t sample_token(const float* logits, int n_vocab, const DuplexSampleParams& params,
                                 std::mt19937_64& rng) = 0;
    /// Called on `SOPEN` before resetting the engine to detach `Conversations` / reject busy batch slots.
    /// Returns empty string on success or an error reason.
    virtual std::string detach_conversations() = 0;
    virtual bool is_stopped() const noexcept = 0;
    virtual bool is_fatal_error(const std::exception& e) const noexcept {
        (void) e;
        return false;
    }
};

/// Thin adapter binding a concrete `Engine` + `Sampler` (from `main.cpp`) to `DuplexBackend`.
template <class EngineT, class ImageT, class SamplerT, class SamplingT>
class EngineDuplexBackend final : public DuplexBackend {
public:
    using DetachFn = std::function<std::string()>;
    using StoppedFn = std::function<bool()>;
    using FatalFn = std::function<bool(const std::exception&)>;

    EngineDuplexBackend(EngineT& engine, SamplerT& sampler, DetachFn detach_fn, StoppedFn stopped_fn,
                        FatalFn fatal_fn = {})
        : engine_(engine),
          sampler_(sampler),
          detach_fn_(std::move(detach_fn)),
          stopped_fn_(std::move(stopped_fn)),
          fatal_fn_(std::move(fatal_fn)) {}
    ~EngineDuplexBackend() override { release_fast_snap_slots(); }

    int n_vocab() const override { return engine_.n_vocab(); }
    int n_embd() const override { return engine_.n_embd(); }
    int max_context() const override { return engine_.max_context(); }
    int max_rows() const override { return engine_.max_rows(); }
    int64_t whole(int64_t at, int64_t m) const override { return engine_.whole(at, m); }
    int64_t pos() const override { return engine_.pos(); }
    size_t state_bytes() const override { return engine_.state_bytes(); }
    bool sees() const override { return engine_.sees(); }

    void reset() override { engine_.reset(); }
    void clear_pos3d() override { engine_.clear_pos3d(); }
    void append_pos3d(Pos3dSpan span) override { engine_.append_pos3d(std::move(span)); }
    void truncate_pos3d(int64_t new_pos) override { engine_.truncate_pos3d(new_pos); }
    const Pos3dMap& pos3d_map() const override { return engine_.pos3d_map(); }
    void set_images(const DuplexImageSpan* spans, int n) override {
        if (!spans || n <= 0) {
            engine_.images(nullptr, 0);
            return;
        }
        img_scratch_.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            img_scratch_[static_cast<size_t>(i)] = ImageT{spans[i].at, spans[i].n, spans[i].nx, spans[i].rows};
        }
        engine_.images(img_scratch_.data(), n);
    }

    void set_capture_last_hidden(bool on) noexcept override { engine_.set_capture_last_hidden(on); }
    bool capture_last_hidden() const noexcept override { return engine_.capture_last_hidden(); }
    bool last_hidden_valid() const noexcept override { return engine_.last_hidden_valid(); }
    const float* last_hidden() const noexcept override { return engine_.last_hidden(); }
    void invalidate_last_hidden() noexcept override { engine_.invalidate_last_hidden(); }

    void eval(const int32_t* tokens, int n, bool want_logits) override { engine_.eval(tokens, n, want_logits); }
    const float* logits() const override { return engine_.logits(); }
    void save_state(uint8_t* dst) override { engine_.save_state(dst); }
    void load_state(const uint8_t* src, int64_t pos) override { engine_.load_state(src, pos); }
    bool save_state_slot_fast(int slot_idx, size_t bytes) override {
        return engine_.duplex_snap_save_fast(slot_idx, bytes);
    }
    bool load_state_slot_fast(int slot_idx, int64_t pos) override {
        return engine_.duplex_snap_load_fast(slot_idx, pos);
    }
    void release_fast_snap_slots() noexcept override { engine_.duplex_snap_release_all(); }
    bool compact_kv(int64_t keep_prefix, int64_t drop_end, std::string& err) override {
        return engine_.compact_kv(keep_prefix, drop_end, &err);
    }

    int32_t sample_token(const float* logits, int n_vocab, const DuplexSampleParams& params,
                         std::mt19937_64& rng) override {
        SamplingT s;
        s.temperature = params.temperature;
        s.top_p = params.top_p;
        s.top_k = params.top_k;
        static const std::vector<int32_t> kEmptyHistory;
        return static_cast<int32_t>(sampler_.pick(logits, n_vocab, s, kEmptyHistory, rng));
    }

    std::string detach_conversations() override { return detach_fn_ ? detach_fn_() : std::string{}; }
    bool is_stopped() const noexcept override { return stopped_fn_ ? stopped_fn_() : false; }
    bool is_fatal_error(const std::exception& e) const noexcept override { return fatal_fn_ ? fatal_fn_(e) : false; }

private:
    EngineT& engine_;
    SamplerT& sampler_;
    DetachFn detach_fn_;
    StoppedFn stopped_fn_;
    FatalFn fatal_fn_;
    std::vector<ImageT> img_scratch_;
};

/// Model-agnostic streaming multimodal duplex session controller (`SOPEN`/`SFEED`/`SSNAP`/`SRESTORE`/`SGEN`/`SSLIDE`/`SCLOSE`).
class DuplexSession {
public:
    static constexpr int kMaxSnapSlots = 4;

    DuplexSession(DuplexBackend& backend, std::mt19937_64& rng, std::FILE* out = stdout);
    ~DuplexSession();
    DuplexSession(const DuplexSession&) = delete;
    DuplexSession& operator=(const DuplexSession&) = delete;

    static bool is_duplex_command(const std::string& line) noexcept;

    /// Handles `line` if it is one of the 7 duplex protocol verbs (`SOPEN`/`SFEED`/`SSNAP`/`SRESTORE`/`SGEN`/`SSLIDE`/`SCLOSE`).
    /// Returns `true` if handled, `false` otherwise. Non-fatal errors emit `SERR <msg>\n`; fatal GPU errors propagate.
    bool handle_command(const std::string& line);

    bool active() const noexcept { return active_; }
    bool has_logits() const noexcept { return has_logits_; }
    uint64_t ring_cursor() const noexcept { return ring_cursor_; }
    const HiddenRingShm& ring_shm() const noexcept { return ring_shm_; }

    /// Releases SHM mapping, snapshots, and engine capture state without emitting a wire reply (used on `QUIT` / dtor).
    void close_quiet() noexcept;

private:
    struct SnapSlot {
        std::vector<uint8_t> gdn;
        int64_t pos = -1;
        std::string tag;
        bool fast = false;
    };

    void handle_sopen(const std::string& line);
    void handle_sfeed(const std::string& line);
    void handle_ssnap(const std::string& line);
    void handle_srestore(const std::string& line);
    void handle_sgen(const std::string& line);
    void handle_sslide(const std::string& line);
    void handle_sclose(const std::string& line);

    int find_or_alloc_snap_slot(const std::string& tag) const noexcept;
    int find_snap_slot(const std::string& tag) const noexcept;
    bool save_snapshot_to_slot(int idx, const std::string& tag, int64_t& saved_pos_out, std::string& err);
    void emit_serr(const std::string& msg);

    DuplexBackend& backend_;
    std::mt19937_64& rng_;
    std::FILE* out_ = stdout;

    bool active_ = false;
    bool capture_hidden_ = false;
    bool has_logits_ = false;
    uint64_t ring_cursor_ = 0;
    HiddenRingShm ring_shm_;
    std::vector<SnapSlot> slots_;
    std::vector<float> logits_buf_;
};

}   // namespace strata::poly
