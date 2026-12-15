// metal/src/poly/qsa_mpp_v2.cpp - Host launcher, per-stream geometric scratch, and opt-in gate
// for Metal 4 direct device FP16 matmul2d QSA indexer (Part 3A).
#include "qsa_mpp_v2.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int kScoreStripRows = 2048;       // multiple of 64
constexpr int kMaxValidBlocksPad = 131072;  // 32 MiB cap for FP16 kh (~524K context at idx_block=4)

struct QsaMppArgs {
    const void* p[4]{};
    int64_t pos = 0;
    int n[9]{};
    int pad = 0;
};
static_assert(sizeof(QsaMppArgs) == 80);

inline uint32_t grid_div(size_t n, uint32_t per) noexcept {
    return uint32_t((n + size_t(per) - 1) / size_t(per));
}

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

inline int align_up_int(int n, int a) noexcept {
    return ((n + a - 1) / a) * a;
}

bool eq_ci(const char* s, const char* lit) noexcept {
    if (!s || !lit) return false;
    while (*s && *lit) {
        if (std::tolower(static_cast<unsigned char>(*s)) !=
            std::tolower(static_cast<unsigned char>(*lit))) {
            return false;
        }
        ++s;
        ++lit;
    }
    return *s == '\0' && *lit == '\0';
}

bool parse_bool_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return eq_ci(v, "1") || eq_ci(v, "on") || eq_ci(v, "true");
}

bool env_force() noexcept {
    static const bool f = parse_bool_env("STRATA_METAL_QSA_MPP_FORCE");
    return f;
}

std::atomic<int>  g_score_override{-1};
std::atomic<bool> g_score_force{false};

// Lazily read & compile qsa_mpp_v2.metal ONLY when enabled on Apple10 (or forced).
// Verifies all 4 Part 3A pipelines compile AND satisfy maxTotalThreadsPerThreadgroup >= required threads.
struct QsaMppLibrary {
    std::once_flag once;
    std::string source;
    bool ready = false;

    bool ensure() {
        std::call_once(once, [this] {
            try {
                source = metal_detail::read_source(STRATA_POLY_QSA_MPP_V2_SOURCE);
                struct PipeReq {
                    const char* name;
                    uint32_t min_threads;
                };
                static constexpr PipeReq kReqs[] = {
                    {"q4_qsa_pack_f32_h128",  256u},
                    {"q4_qsa_pack_idx_q_gen", 256u},
                    {"q4_qsa_score_mpp_h4",   128u},
                    {"q4_qsa_score_mpp_gen",  128u},
                };
                for (const auto& req : kReqs) {
                    std::string err;
                    auto* p = gpu::metal::pipeline("poly_qsa_mpp_v2", source.c_str(), req.name, err);
                    if (!p || gpu::metal::max_threads(p) < req.min_threads) {
                        ready = false;
                        return;
                    }
                }
                ready = true;
            } catch (...) {
                ready = false;
            }
        });
        return ready;
    }
};

QsaMppLibrary& qsa_mpp_lib() {
    static QsaMppLibrary lib;
    return lib;
}

void run_mpp(const char* name, const QsaMppArgs& a, void* stream, gpu::metal::Grid groups,
             uint32_t threads, gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_qsa_mpp_v2", qsa_mpp_lib().source, name, a, stream, groups, threads, res);
}

// Per-stream monotonic geometric scratch (never freed during runtime so in-flight streams
// and recorded Metal graphs keep valid addresses).
struct QsaMppScratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t cap = 0;
    std::vector<void*> retired;

    void* ensure(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        if (buf && cap >= need) return buf;

        const size_t exact_b = align_up(need, size_t(256));
        const size_t grown_b = align_up(std::max<size_t>(need, std::max<size_t>(cap * size_t(2), size_t(1) << 20)), size_t(256));

        void* next = nullptr;
        size_t alloc_b = grown_b;
        if (gpu::malloc_device_raw(&next, grown_b) != gpu::kSuccess) {
            (void)gpu::get_last_error();
            next = nullptr;
            if (grown_b > exact_b) {
                alloc_b = exact_b;
                if (gpu::malloc_device_raw(&next, exact_b) != gpu::kSuccess) {
                    (void)gpu::get_last_error();
                    return nullptr;
                }
            } else {
                return nullptr;
            }
        }
        if (buf) retired.push_back(buf);
        buf = next;
        cap = alloc_b;
        return buf;
    }
};

struct QsaMppScratchPool {
    std::mutex mu;
    std::unordered_map<void*, std::unique_ptr<QsaMppScratch>> by_stream;

    QsaMppScratch& for_stream(void* stream) {
        std::lock_guard<std::mutex> lk(mu);
        auto& ptr = by_stream[stream];
        if (!ptr) ptr = std::make_unique<QsaMppScratch>();
        return *ptr;
    }
};

QsaMppScratchPool& scratch_pool() {
    static QsaMppScratchPool pool;
    return pool;
}

}  // namespace

void set_qsa_score_mpp_mode(int mode, bool force) noexcept {
    g_score_force.store(force, std::memory_order_release);
    g_score_override.store(mode, std::memory_order_release);
}

int qsa_score_mpp_active_mode() noexcept {
    const int ov = g_score_override.load(std::memory_order_acquire);
    int mode = 0;
    if (ov >= 0) {
        mode = (ov > 0) ? 1 : 0;
    } else {
        static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_MPP");
        if (env >= 0) {
            mode = env;
        } else {
            mode = (metal_detail::metal_autotune_enabled() && metal_detail::hw_topo().is_apple10 &&
                    metal_detail::coop_k4())
                       ? 1
                       : 0;
        }
    }
    if (mode == 0) return 0;
    const bool forced = env_force() || g_score_force.load(std::memory_order_acquire);
    if (!forced && !metal_detail::hw_topo().is_apple10) return 0;
    return 1;
}

bool q4_qsa_score_mpp_try(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                          int max_blocks, int idx_heads, int idx_dim, int idx_block,
                          int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return false;
    if (qsa_score_mpp_active_mode() == 0) return false;
    const bool aligned16 = ((uintptr_t(idx_q) | uintptr_t(idx_pool)) & 15u) == 0u;
    if (at != nullptr || rows < 16 || idx_dim != 128 || idx_heads < 1 || idx_heads > 16 ||
        idx_block <= 0 || !aligned16) {
        return false;
    }

    const int64_t nv_end = (pos + int64_t(rows)) / int64_t(idx_block);
    const int valid_blocks = int(std::clamp<int64_t>(nv_end, 0LL, int64_t(max_blocks)));
    if (valid_blocks > kMaxValidBlocksPad) return false;
    const int valid_blocks_pad = std::max(64, align_up_int(valid_blocks, 64));
    if (valid_blocks_pad > kMaxValidBlocksPad) return false;

    if (!qsa_mpp_lib().ensure()) return false;

    const int max_strip = std::min(rows, kScoreStripRows);
    const int rows_pad_max = (idx_heads == 4) ? align_up_int(max_strip, 16) : align_up_int(max_strip, 64);

    const size_t kh_bytes = align_up(size_t(valid_blocks_pad) * 128ULL * sizeof(uint16_t), size_t(256));
    const size_t qh_bytes = align_up(size_t(rows_pad_max) * size_t(idx_heads) * 128ULL * sizeof(uint16_t), size_t(256));
    const size_t total_bytes = kh_bytes + qh_bytes;

    void* scratch_raw = scratch_pool().for_stream(stream).ensure(total_bytes);
    if (!scratch_raw) return false;

    auto* base = static_cast<uint8_t*>(scratch_raw);
    void* kh_buf = base;
    void* qh_buf = base + kh_bytes;
    const bool prof_on = (__builtin_expect(gpu::metal::prof_level() > 0, 0) != 0);

    // 1) Pack valid idx_pool[0..valid_blocks-1] -> kh[0..valid_blocks_pad-1] ONCE (never reads b >= valid_blocks).
    if (valid_blocks > 0) {
        QsaMppArgs ap;
        ap.p[0] = idx_pool;
        ap.p[1] = kh_buf;
        ap.n[0] = valid_blocks;
        ap.n[1] = valid_blocks_pad;

        const void* refs[2] = {idx_pool, kh_buf};
        const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[2] = {0ULL, kh_bytes};
        if (prof_on) {
            const uint64_t b = 4ULL * uint64_t(valid_blocks) * 128ULL + 2ULL * uint64_t(valid_blocks_pad) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, b, 0ULL});
        }
        run_mpp("q4_qsa_pack_f32_h128", ap, stream, {grid_div(size_t(valid_blocks_pad), 8), 1, 1}, 256,
                {refs, 2, true, nullptr, modes, sizes});
    }

    // 2) Strip loop over rows (<= 2048 rows/strip): pack Q slice + direct device FP16 matmul2d.
    for (int row0 = 0; row0 < rows; row0 += kScoreStripRows) {
        const int strip_rows = std::min(kScoreStripRows, rows - row0);
        const int64_t pos_strip = pos + int64_t(row0);
        const int strip_rows_pad = (idx_heads == 4) ? align_up_int(strip_rows, 16) : align_up_int(strip_rows, 64);

        const float* iq_strip = idx_q + size_t(row0) * size_t(idx_heads) * 128ULL;
        float* score_strip = score + size_t(row0) * size_t(score_stride);

        const size_t iq_b = 4ULL * size_t(strip_rows) * size_t(idx_heads) * 128ULL;
        const size_t strip_qh_b = size_t(strip_rows_pad) * size_t(idx_heads) * 128ULL * sizeof(uint16_t);
        const size_t sc_b = 4ULL * size_t(strip_rows) * size_t(score_stride);

        if (valid_blocks > 0) {
            QsaMppArgs aq;
            aq.p[0] = iq_strip;
            aq.p[1] = qh_buf;
            const void* refs[2] = {iq_strip, qh_buf};
            const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sizes[2] = {iq_b, strip_qh_b};

            if (prof_on) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, iq_b + strip_qh_b, 0ULL});
            }
            if (idx_heads == 4) {
                aq.n[0] = strip_rows * 4;
                aq.n[1] = strip_rows_pad * 4;
                run_mpp("q4_qsa_pack_f32_h128", aq, stream,
                        {grid_div(size_t(strip_rows_pad) * 4ULL, 8), 1, 1}, 256,
                        {refs, 2, true, nullptr, modes, sizes});
            } else {
                aq.n[0] = strip_rows;
                aq.n[1] = strip_rows_pad;
                aq.n[2] = idx_heads;
                run_mpp("q4_qsa_pack_idx_q_gen", aq, stream,
                        {grid_div(size_t(strip_rows_pad), 8), uint32_t(idx_heads), 1}, 256,
                        {refs, 2, true, nullptr, modes, sizes});
            }
        }

        QsaMppArgs as;
        as.p[0] = qh_buf;
        as.p[1] = kh_buf;
        as.p[2] = score_strip;
        as.pos = pos_strip;
        as.n[0] = score_stride;
        as.n[1] = max_blocks;
        as.n[2] = idx_heads;
        as.n[3] = idx_dim;
        as.n[4] = idx_block;
        as.n[5] = strip_rows;
        as.n[6] = strip_rows_pad;
        as.n[7] = valid_blocks_pad;
        as.n[8] = (((score_stride & 3) == 0) && ((uintptr_t(score_strip) & 15u) == 0u)) ? 1 : 0;

        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
        };
        const size_t sizes[3] = {strip_qh_b, kh_bytes, sc_b};
        if (prof_on) {
            const uint64_t b = strip_qh_b + kh_bytes + sc_b;
            const uint64_t fl = 2ULL * uint64_t(strip_rows) * uint64_t(valid_blocks) * uint64_t(idx_heads) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, b, fl});
        }

        if (idx_heads == 4) {
            run_mpp("q4_qsa_score_mpp_h4", as, stream,
                    {grid_div(size_t(max_blocks), 64), grid_div(size_t(strip_rows), 16), 1}, 128,
                    {as.p, 3, true, nullptr, modes, sizes});
        } else {
            run_mpp("q4_qsa_score_mpp_gen", as, stream,
                    {grid_div(size_t(max_blocks), 64), grid_div(size_t(strip_rows), 64), 1}, 128,
                    {as.p, 3, true, nullptr, modes, sizes});
        }
    }

    return true;
}

}  // namespace strata::poly
