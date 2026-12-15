// metal/src/poly/qsa_decode.cpp - Host launchers, bounded per-stream scratch, and fail-fast opt-in
// gates for Wave 4 Track 1 long-context QSA Decode accelerators.
#include "qsa_decode.hpp"
#include "launch.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kTopkMaxRows = 8;
constexpr int kTopkMaxTopBlocks = 2048;
constexpr int kTopkMinStride = 4096;
constexpr int kTopkParts = 64;
constexpr int kTopkMaxStreams = 2;

constexpr size_t kTopkHistBins = 4096;
constexpr size_t kTopkStateWords = 16;
constexpr size_t kTopkMaxCand = 8192;

constexpr size_t kTopkHistBytes = size_t(kTopkMaxRows) * kTopkHistBins * sizeof(uint32_t);       // 131,072 B (128 KiB)
constexpr size_t kTopkStateBytes = size_t(kTopkMaxRows) * kTopkStateWords * sizeof(uint32_t);    //     512 B
constexpr size_t kTopkCandKeyBytes = size_t(kTopkMaxRows) * kTopkMaxCand * sizeof(uint32_t);     // 262,144 B (256 KiB)
constexpr size_t kTopkCandIdxBytes = size_t(kTopkMaxRows) * kTopkMaxCand * sizeof(int32_t);      // 262,144 B (256 KiB)
constexpr size_t kTopkTmpSelBytes = size_t(kTopkMaxRows) * size_t(kTopkMaxTopBlocks) * sizeof(int32_t); // 65,536 B (64 KiB)

constexpr size_t kTopkHistOff = 0;
constexpr size_t kTopkStateOff = kTopkHistOff + kTopkHistBytes;
constexpr size_t kTopkCandKeyOff = kTopkStateOff + kTopkStateBytes;
constexpr size_t kTopkCandIdxOff = kTopkCandKeyOff + kTopkCandKeyBytes;
constexpr size_t kTopkTmpSelOff = kTopkCandIdxOff + kTopkCandIdxBytes;
constexpr size_t kTopkScratchBytes = kTopkTmpSelOff + kTopkTmpSelBytes;
static_assert((kTopkStateOff & 255u) == 0u);
static_assert((kTopkCandKeyOff & 255u) == 0u);
static_assert((kTopkCandIdxOff & 255u) == 0u);
static_assert((kTopkTmpSelOff & 255u) == 0u);
static_assert(kTopkScratchBytes <= (1u << 20));  // Strictly < 1 MiB per stream

constexpr int kQsaChunkFast = 32;

struct QsaTopkArgs {
    const void* p[10]{};
    int64_t pos = 0;
    int n[8]{};
};
static_assert(sizeof(QsaTopkArgs) == 120);

struct QsaScoreArgs {
    const void* p[4]{};
    int64_t pos = 0;
    int n[6]{};
};
static_assert(sizeof(QsaScoreArgs) == 64);

struct QsaAttendArgs {
    const void* p[10]{};
    uint64_t kv_rs = 0;
    uint64_t v_rs = 0;
    int n[6]{};
    float scale = 0.0f;
    int pad = 0;
};
static_assert(sizeof(QsaAttendArgs) == 128);

inline uint32_t grid_div(size_t n, uint32_t per) noexcept {
    return uint32_t((n + size_t(per) - 1) / size_t(per));
}

std::string to_lower_copy(const char* raw) {
    std::string s(raw);
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool parse_bool_env_opt(const char* name, bool& out_val) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return false;
    const std::string s = to_lower_copy(raw);
    if (s == "0" || s == "off" || s == "false" || s == "no") {
        out_val = false;
        return true;
    }
    if (s == "1" || s == "on" || s == "true" || s == "yes") {
        out_val = true;
        return true;
    }
    throw std::runtime_error(
        std::string("invalid ") + name + " (expected 0/off/false/no or 1/on/true/yes): " + raw);
}

struct QsaDecodeEnv {
    bool topk = false;
    bool score = false;
    bool attend = false;
};

QsaDecodeEnv parse_qsa_decode_env() {
    bool master = false;
    (void)parse_bool_env_opt("STRATA_METAL_QSA_DECODE_FAST", master);
    QsaDecodeEnv cfg{master, master, master};
    bool v = false;
    if (parse_bool_env_opt("STRATA_METAL_QSA_TOPK_FAST", v)) cfg.topk = v;
    if (parse_bool_env_opt("STRATA_METAL_QSA_SCORE_FAST", v)) cfg.score = v;
    if (parse_bool_env_opt("STRATA_METAL_QSA_ATTEND_FAST", v)) cfg.attend = v;
    return cfg;
}

const QsaDecodeEnv& qsa_decode_env() {
    static const QsaDecodeEnv cfg = parse_qsa_decode_env();
    return cfg;
}

std::atomic<int> g_ov_topk{-1};
std::atomic<int> g_ov_score{-1};
std::atomic<int> g_ov_attend{-1};

// Lazily compile qsa_decode.metal ONLY when at least one opt-in fast path is enabled.
struct QsaDecodeLibrary {
    std::once_flag once;
    std::string source;
    bool ready = false;

    bool ensure() {
        std::call_once(once, [this] {
            try {
                source = metal_detail::read_source(STRATA_POLY_QSA_DECODE_SOURCE);
                struct PipeReq {
                    const char* name;
                    uint32_t min_threads;
                };
                static constexpr PipeReq kReqs[] = {
                    {"q4_qsa_topk_p1_hist12",         256u},
                    {"q4_qsa_topk_p2_thr12",          256u},
                    {"q4_qsa_topk_p3_collect",        256u},
                    {"q4_qsa_topk_p4_finish",         256u},
                    {"q4_qsa_score_decode_4b_h4",     256u},
                    {"q4_qsa_score_decode_4b_gen",    256u},
                    {"q4_qsa_attend_split_fast_q8_8", 256u},
                };
                for (const auto& req : kReqs) {
                    std::string err;
                    auto* p = gpu::metal::pipeline("poly_qsa_decode", source.c_str(), req.name, err, false);
                    if (!p) {
                        std::fprintf(stderr,
                                     "strata-poly: qsa_decode fast path unavailable (pipeline %s failed%s%s); "
                                     "falling back to stock QSA decode kernels\n",
                                     req.name, err.empty() ? "" : ": ", err.c_str());
                        ready = false;
                        return;
                    }
                    const uint32_t mt = gpu::metal::max_threads(p);
                    if (mt < req.min_threads) {
                        std::fprintf(stderr,
                                     "strata-poly: qsa_decode fast path unavailable (pipeline %s max_threads=%u < %u); "
                                     "falling back to stock QSA decode kernels\n",
                                     req.name, mt, req.min_threads);
                        ready = false;
                        return;
                    }
                }
                ready = true;
            } catch (const std::exception& e) {
                std::fprintf(stderr,
                             "strata-poly: qsa_decode fast path unavailable (%s); "
                             "falling back to stock QSA decode kernels\n",
                             e.what());
                ready = false;
            } catch (...) {
                std::fprintf(stderr,
                             "strata-poly: qsa_decode fast path unavailable (unknown error); "
                             "falling back to stock QSA decode kernels\n");
                ready = false;
            }
        });
        return ready;
    }
};

QsaDecodeLibrary& qsa_decode_lib() {
    static QsaDecodeLibrary lib;
    return lib;
}

template <class Args>
void run_qsa(const char* name, const Args& a, void* stream, gpu::metal::Grid groups,
             uint32_t threads, gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_qsa_decode", qsa_decode_lib().source, name, a, stream, groups, threads, res, 0, false);
}

// Fixed bounded per-stream scratch for Top-K (704.5 KiB per stream, max 2 streams).
// Allocated with StorageModeShared host+device mapping so zero-init runs synchronously on CPU
// without touching any Metal command buffer (safe even if first invoked during graph capture),
// and never reallocated so Metal Graph / ICB captured gpuAddress pointers stay valid forever.
struct TopkScratchSlot {
    bool used = false;
    void* stream = nullptr;
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
};

struct TopkScratchPool {
    std::mutex mu;
    TopkScratchSlot slots[kTopkMaxStreams]{};

    void* acquire(void* stream) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& sl : slots) {
            if (sl.used && sl.stream == stream) return sl.dev_ptr;
        }
        for (auto& sl : slots) {
            if (!sl.used) {
                void* hptr = nullptr;
                if (gpu::host_alloc_raw(&hptr, kTopkScratchBytes, 0) != gpu::kSuccess || !hptr) {
                    (void)gpu::get_last_error();
                    return nullptr;
                }
                std::memset(hptr, 0, kTopkScratchBytes);
                void* dptr = nullptr;
                if (gpu::host_device_pointer_raw(&dptr, hptr) != gpu::kSuccess || !dptr) {
                    (void)gpu::get_last_error();
                    (void)gpu::free_host(hptr);
                    return nullptr;
                }
                sl.used = true;
                sl.stream = stream;
                sl.host_ptr = hptr;
                sl.dev_ptr = dptr;
                return dptr;
            }
        }
        return nullptr;  // > 2 concurrent streams: fall back cleanly to single-TG kernel
    }
};

TopkScratchPool& topk_scratch_pool() {
    static TopkScratchPool pool;
    return pool;
}

}  // namespace

void qsa_decode_validate_env() {
    (void)parse_qsa_decode_env();
}

void set_qsa_decode_override_for_test(int topk, int score, int attend) noexcept {
    g_ov_topk.store(topk, std::memory_order_release);
    g_ov_score.store(score, std::memory_order_release);
    g_ov_attend.store(attend, std::memory_order_release);
}

bool qsa_topk_fast_enabled() {
    const int ov = g_ov_topk.load(std::memory_order_acquire);
    if (ov >= 0) return ov > 0;
    return qsa_decode_env().topk;
}

bool qsa_score_fast_enabled() {
    const int ov = g_ov_score.load(std::memory_order_acquire);
    if (ov >= 0) return ov > 0;
    return qsa_decode_env().score;
}

bool qsa_attend_fast_enabled() {
    const int ov = g_ov_attend.load(std::memory_order_acquire);
    if (ov >= 0) return ov > 0;
    return qsa_decode_env().attend;
}

bool qsa_decode_pipelines_ready() {
    return qsa_decode_lib().ensure();
}

bool q4_qsa_topk_fast_try(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                          int32_t* sel_count, int top_blocks, int idx_block, int64_t pos,
                          int rows, void* stream, const long long* at) {
    if (!qsa_topk_fast_enabled()) return false;
    if (!score || !sel_ids || !sel_count) return false;
    if (rows < 1 || rows > kTopkMaxRows || score_stride < kTopkMinStride ||
        top_blocks <= 0 || top_blocks > kTopkMaxTopBlocks || idx_block <= 0) {
        return false;
    }
    if (sel_cap <= 0) return false;
    if (at != nullptr) {
        const int64_t max_need = int64_t(top_blocks) * int64_t(idx_block) + int64_t(idx_block - 1);
        if (int64_t(sel_cap) < max_need) return false;
    } else {
        for (int qi = 0; qi < rows; ++qi) {
            const int64_t n_kv = pos + int64_t(qi) + 1;
            if (n_kv < 0) return false;
            const int64_t nv = n_kv / int64_t(idx_block);
            const int64_t n_tail = n_kv - nv * int64_t(idx_block);
            const int64_t need = (nv <= int64_t(top_blocks))
                                     ? n_kv
                                     : (int64_t(top_blocks) * int64_t(idx_block) + n_tail);
            if (int64_t(sel_cap) < need) return false;
        }
    }

    if (!qsa_decode_lib().ensure()) return false;
    void* scratch_raw = topk_scratch_pool().acquire(stream);
    if (!scratch_raw) return false;

    auto* base = static_cast<uint8_t*>(scratch_raw);
    void* g_hist = base + kTopkHistOff;
    void* state = base + kTopkStateOff;
    void* cand_key = base + kTopkCandKeyOff;
    void* cand_idx = base + kTopkCandIdxOff;
    void* tmp_sel = base + kTopkTmpSelOff;

    QsaTopkArgs a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.p[4] = g_hist;
    a.p[5] = state;
    a.p[6] = cand_key;
    a.p[7] = cand_idx;
    a.p[8] = tmp_sel;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[4] = rows;
    a.n[5] = kTopkParts;

    const size_t score_b = 4ULL * size_t(rows) * size_t(score_stride);
    const size_t sel_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t at_b = at ? 8ULL : 0ULL;
    const bool prof_on = (__builtin_expect(gpu::metal::prof_level() > 0, 0) != 0);

    // K1: 64-TG 12-bit histogram (or direct trivial emit when nv <= top_blocks).
    {
        const void* refs[5] = {score, sel_ids, sel_count, at, g_hist};
        const gpu::metal::Access modes[5] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::RW
        };
        const size_t sizes[5] = {score_b, sel_b, cnt_b, at_b, kTopkHistBytes};
        if (prof_on) gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b, 0ULL});
        run_qsa("q4_qsa_topk_p1_hist12", a, stream, {uint32_t(kTopkParts), uint32_t(rows), 1u}, 256u,
                {refs, 5, true, nullptr, modes, sizes});
    }

    // K2: 1-TG descending threshold scan + g_hist zero-reset.
    {
        const void* refs[3] = {at, g_hist, state};
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W
        };
        const size_t sizes[3] = {at_b, kTopkHistBytes, kTopkStateBytes};
        if (prof_on) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        size_t(rows) * kTopkHistBins * 8ULL, 0ULL});
        }
        run_qsa("q4_qsa_topk_p2_thr12", a, stream, {uint32_t(rows), 1u, 1u}, 256u,
                {refs, 3, true, nullptr, modes, sizes});
    }

    // K3: 64-TG parallel gather of >thr12 and ==thr12 candidates (mode == 1 only).
    {
        const void* refs[5] = {score, state, cand_key, cand_idx, tmp_sel};
        const gpu::metal::Access modes[5] = {
            gpu::metal::Access::R, gpu::metal::Access::RW,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t sizes[5] = {score_b, kTopkStateBytes, kTopkCandKeyBytes, kTopkCandIdxBytes, kTopkTmpSelBytes};
        if (prof_on) gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b, 0ULL});
        run_qsa("q4_qsa_topk_p3_collect", a, stream, {uint32_t(kTopkParts), uint32_t(rows), 1u}, 256u,
                {refs, 5, true, nullptr, modes, sizes});
    }

    // K4: 1-TG remaining 20-bit radix resolution, exact tie-break, bitonic sort, expansion & tail.
    {
        const void* refs[7] = {score, sel_ids, sel_count, state, cand_key, cand_idx, tmp_sel};
        const gpu::metal::Access modes[7] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
        };
        const size_t sizes[7] = {
            score_b, sel_b, cnt_b, kTopkStateBytes, kTopkCandKeyBytes, kTopkCandIdxBytes, kTopkTmpSelBytes
        };
        if (prof_on) gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sel_b, 0ULL});
        run_qsa("q4_qsa_topk_p4_finish", a, stream, {uint32_t(rows), 1u, 1u}, 256u,
                {refs, 7, true, nullptr, modes, sizes});
    }

    return true;
}

bool q4_qsa_score_fast_try(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                           int max_blocks, int idx_heads, int idx_dim, int idx_block,
                           int64_t pos, int rows, void* stream, const long long* at) {
    if (!qsa_score_fast_enabled()) return false;
    if (!idx_q || !idx_pool || !score) return false;
    const bool aligned16 = ((uintptr_t(idx_q) | uintptr_t(idx_pool)) & 15u) == 0u;
    const int max_rows = (at != nullptr) ? 16 : 4;
    if (rows < 1 || rows > max_rows || idx_dim != 128 || idx_heads < 1 || idx_heads > 8 ||
        idx_block <= 0 || !aligned16 || max_blocks < 256) {
        return false;
    }
    if (!qsa_decode_lib().ensure()) return false;

    QsaScoreArgs a;
    a.p[0] = idx_q;
    a.p[1] = idx_pool;
    a.p[2] = score;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;
    a.n[5] = rows;

    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t sizes[4] = {
        4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim),
        0ULL,
        4ULL * size_t(rows) * size_t(score_stride),
        at ? 8ULL : 0ULL
    };
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = sizes[0] + 4ULL * uint64_t(max_blocks) * uint64_t(idx_dim) + sizes[2];
        const uint64_t fl = 2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * uint64_t(idx_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, b, fl});
    }

    const char* kname = (idx_heads == 4) ? "q4_qsa_score_decode_4b_h4" : "q4_qsa_score_decode_4b_gen";
    run_qsa(kname, a, stream, {grid_div(size_t(max_blocks), 32u), uint32_t(rows), 1u}, 256u,
            {a.p, 4, true, nullptr, modes, sizes});
    return true;
}

bool q4_qsa_attend_split_fast_try(const float* q, Kvq8 kq8, Kvq8 vq8,
                                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                  float* part_buf, size_t part_floats,
                                  int dim, int n_head, int n_kv, int rows, float scale, int ring,
                                  void* stream, int* out_n_chunks) {
    if (!qsa_attend_fast_enabled()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales ||
        !sel_ids || !sel_count || !part_buf || !out_n_chunks) {
        return false;
    }
    if (rows < 1 || rows > 16 || dim != 256 || sel_cap <= 0 || n_kv <= 0 || (n_head % n_kv) != 0) {
        return false;
    }
    const int G = n_head / n_kv;
    if (G < 1 || G > 8) return false;

    const int n_chunks = (sel_cap + kQsaChunkFast - 1) / kQsaChunkFast;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;
    if (part_floats < need_floats) return false;

    if (!qsa_decode_lib().ensure()) return false;

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;

    QsaAttendArgs a;
    a.p[0] = q;
    a.p[1] = kq8.codes;
    a.p[2] = kq8.scales;
    a.p[3] = vq8.codes;
    a.p[4] = vq8.scales;
    a.p[5] = sel_ids;
    a.p[6] = sel_count;
    a.p[7] = part_acc;
    a.p[8] = part_m;
    a.p[9] = part_l;
    a.kv_rs = kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim);
    a.v_rs = vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim);
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.scale = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    const gpu::metal::Access modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::W
    };
    const size_t sizes[10] = {
        q_b, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
        4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats
    };
    run_qsa("q4_qsa_attend_split_fast_q8_8", a, stream,
            {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256u,
            {a.p, 10, true, nullptr, modes, sizes});
    *out_n_chunks = n_chunks;
    return true;
}

}  // namespace strata::poly
