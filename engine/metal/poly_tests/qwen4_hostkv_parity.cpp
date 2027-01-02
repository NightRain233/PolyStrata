// metal/poly_tests/qwen4_hostkv_parity.cpp - Bit-exact parity & lifecycle tests for Metal file-backed QSA host-KV block cache.
#include "../src/poly/hw_topo.hpp"
#include "test_utils.hpp"
#include "engine.hpp"
#include "qwen4_hk_prefill.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_metal_keep_truncate.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace p = strata::poly;

namespace {

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

int compare_bitexact(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    int bad = 0;
    int nonfinite = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++nonfinite;
            ++bad;
            continue;
        }
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            if (bad == 0) first_bad = i;
            ++bad;
        }
    }
    if (bad > 0) {
        std::printf("  %-58s FAIL %d/%zu differ (nonfinite=%d, first@%zu: got=%.8g ref=%.8g)\n",
                    label, bad, ref.size(), nonfinite, first_bad, got[first_bad], ref[first_bad]);
    } else {
        std::printf("  %-58s PASS 0-ULP bit-exact (%zu floats)\n", label, ref.size());
    }
    return bad;
}

int compare_bytes_exact(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    int bad = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            if (bad == 0) first_bad = i;
            ++bad;
        }
    }
    if (bad > 0) {
        std::printf("  %-58s FAIL %d/%zu bytes differ (first@%zu: got=0x%02x ref=0x%02x)\n",
                    label, bad, ref.size(), first_bad, got[first_bad], ref[first_bad]);
    } else {
        std::printf("  %-58s PASS 0-byte diff (%zu bytes)\n", label, ref.size());
    }
    return bad;
}

int compare_abs_tol(const std::vector<float>& got, const std::vector<float>& ref, const char* label, float tol) {
    int bad = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++bad;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        if (d > tol) ++bad;
    }
    std::printf("  %-58s %s max_abs=%.3e bad=%d (tol=%.1e)\n",
                label, bad == 0 ? "PASS" : "FAIL", max_abs, bad, tol);
    return bad;
}

struct ColdFile {
    int fd = -1;
    int n_planes = 0;
    int64_t max_rows = 0;
    std::array<size_t, 4> row_bytes{};
    std::array<int64_t, 4> plane_off{};
    int64_t total_bytes = 0;
    std::string unlinked_path;

    ColdFile() = default;
    ~ColdFile() { close_fd(); }
    ColdFile(const ColdFile&) = delete;
    ColdFile& operator=(const ColdFile&) = delete;

    void close_fd() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    void open(int64_t max_ctx, int planes, const std::array<size_t, 4>& rb) {
        close_fd();
        max_rows = max_ctx;
        n_planes = planes;
        row_bytes = rb;
        int64_t off = 0;
        for (int i = 0; i < planes; ++i) {
            plane_off[(size_t) i] = off;
            const int64_t raw = max_ctx * (int64_t) rb[(size_t) i];
            off += (raw + 4095) & ~int64_t(4095);
        }
        total_bytes = off;

        const char* tmpdir = std::getenv("TMPDIR");
        if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
        std::string tmpl(tmpdir);
        if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
        tmpl += "polystrata-kv-test-XXXXXX";
        std::vector<char> path(tmpl.begin(), tmpl.end());
        path.push_back('\0');
        fd = ::mkstemp(path.data());
        if (fd < 0) throw std::runtime_error(std::string("mkstemp failed: ") + std::strerror(errno));
        unlinked_path = path.data();
        if (::unlink(path.data()) != 0) {
            const int e = errno;
            close_fd();
            throw std::runtime_error(std::string("unlink failed: ") + std::strerror(e));
        }
        if (::fcntl(fd, F_NOCACHE, 1) != 0) {
            const int e = errno;
            close_fd();
            throw std::runtime_error(std::string("fcntl(F_NOCACHE) failed: ") + std::strerror(e));
        }
        if (::ftruncate(fd, (off_t) total_bytes) != 0) {
            const int e = errno;
            close_fd();
            throw std::runtime_error(std::string("ftruncate failed: ") + std::strerror(e));
        }
    }

    int64_t offset(int plane, int64_t row) const noexcept {
        return plane_off[(size_t) plane] + row * (int64_t) row_bytes[(size_t) plane];
    }

    void pread_exact(void* dst, size_t len, int64_t off) const {
        auto* q = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd, q + done, len - done, (off_t) (off + (int64_t) done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
            }
            if (r == 0) throw std::runtime_error("pread: unexpected EOF");
            done += (size_t) r;
        }
    }

    void pwrite_exact(const void* src, size_t len, int64_t off) const {
        const auto* q = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(fd, q + done, len - done, (off_t) (off + (int64_t) done));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pwrite failed: ") + std::strerror(errno));
            }
            if (w == 0) throw std::runtime_error("pwrite: short write");
            done += (size_t) w;
        }
    }
};

struct HkScratchBufs {
    Buffer mark;
    Buffer miss_blk;
    Buffer miss_slot;
    Buffer counters;
    p::Q4HkScratch S{};

    HkScratchBufs(int max_cells, int miss_cap)
        : mark((size_t(max_cells + 3) / 4 + 8) * sizeof(int32_t)),
          miss_blk(size_t(miss_cap) * sizeof(int32_t)),
          miss_slot(size_t(miss_cap) * sizeof(int32_t)),
          counters(16 * sizeof(int32_t)) {
        ck(g::memset_device(mark.ptr, 0, (size_t(max_cells + 3) / 4 + 8) * sizeof(int32_t)));
        ck(g::memset_device(counters.ptr, 0, 16 * sizeof(int32_t)));
        S.mark = mark.as<int32_t>();
        S.miss_blk = miss_blk.as<int32_t>();
        S.miss_slot = miss_slot.as<int32_t>();
        S.counters = counters.as<int32_t>();
        S.miss_cap = miss_cap;
        p::q4_hk_reset_counters(S, nullptr);
        ck(g::device_synchronize());
    }
};

void fill_misses_from_file(const ColdFile& cf, const p::Q4HkScratch& S, int n_miss, int ring,
                           int64_t max_rows, const std::vector<uint8_t*>& cache_planes) {
    if (n_miss <= 0) return;
    const auto* miss_blk = static_cast<const int32_t*>(g::host_view(S.miss_blk));
    const auto* miss_slot = static_cast<const int32_t*>(g::host_view(S.miss_slot));
    std::vector<uint8_t*> dst_views((size_t) cf.n_planes);
    for (int pl = 0; pl < cf.n_planes; ++pl) {
        dst_views[(size_t) pl] = static_cast<uint8_t*>(g::host_view(cache_planes[(size_t) pl]));
    }
    for (int i = 0; i < n_miss; ++i) {
        const int64_t row0 = (int64_t) miss_blk[i] * 4;
        const int64_t rows = std::min<int64_t>(4, max_rows - row0);
        if (rows <= 0) continue;
        const size_t dst_row = (size_t) ring + (size_t) miss_slot[i] * 4;
        for (int pl = 0; pl < cf.n_planes; ++pl) {
            const size_t rb = cf.row_bytes[(size_t) pl];
            cf.pread_exact(dst_views[(size_t) pl] + dst_row * rb, (size_t) rows * rb, cf.offset(pl, row0));
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
}

// 1. Test 100% ring hits (n_cells <= ring)
int test_ring_only_hits(std::mt19937& rng) {
    std::printf("\n[Test 1A] 100%% ring hits (n_cells <= ring)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2051, rows = 4;
    const int n_cells = 3000, ring = 4096, slots = 1024, bypass = 256;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr, ring);

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

    std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt(rows, 2051);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < 2051; ++j) sel[(size_t) r * sel_cap + j] = (int32_t) ((j * 7 + r * 13) % n_cells);
    }
    auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
    Buffer d_q(q), d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);
    d_sel.put(sel.data(), sel.size() * 4);
    d_cnt.put(cnt.data(), cnt.size() * 4);
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4), d_out(q.size() * 4), d_ref(q.size() * 4);

    const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                            /*ring_lo=*/0, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                            scratch.S, nullptr);
    int bad = 0;
    if (n_miss != 0) {
        std::printf("  FAIL expected n_miss == 0, got %d\n", n_miss);
        ++bad;
    }
    p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                            ring, scratch.S, nullptr, n_miss);
    const float scale = 1.0f / std::sqrt(float(dim));
    p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                           d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
    p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                           d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
    ck(g::device_synchronize());

    unsigned long long tm = 0, tb = 0, tc = 0;
    p::q4_hk_totals(scratch.S, &tm, &tb, &tc);
    if (tm != 0 || tb != 0 || tc != 1) {
        std::printf("  FAIL unexpected totals: miss=%llu bypass=%llu calls=%llu\n", tm, tb, tc);
        ++bad;
    }
    bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), "ring-only NVFP4 (rows=4)");
    return bad;
}

// 2. Test mixed ring hits + cold cache hits + cold cache misses + slack=64 + partial final block + host vs device `at`
int test_mixed_drifting_nvfp4(std::mt19937& rng) {
    std::printf("\n[Test 1B] Mixed ring + cold cache + slack=64 + partial final block (n_cells=20001)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2056, rows = 4, steps = 16;
    const int n_cells = 20001, ring = 4096, slack = 64, slots = 2048, bypass = 512;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    int bad = 0;
    if (::access(cf.unlinked_path.c_str(), F_OK) == 0 || errno != ENOENT) {
        std::printf("  FAIL temp file still exists on disk: %s\n", cf.unlinked_path.c_str());
        ++bad;
    } else {
        std::printf("  %-58s PASS (ENOENT)\n", "unlinked sparse temp file verified absent on disk");
    }
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    // Populate ring with newest `ring` cells at c % ring (with slack region intentionally tested from cold file too).
    {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(cache_k.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cache_v.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        // Deliberately poison the oldest `slack` rows of the ring to PROVE slack rows are read from cold file, NOT ring!
        for (int c = n_cells - ring; c < n_cells - ring + slack; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memset(ck_h + r * rb, 0xFF, rb);
            std::memset(cv_h + r * rb, 0xFF, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

    Buffer d_at(sizeof(long long));
    const long long edge_pos = n_cells - 1;
    d_at.put(&edge_pos, sizeof(edge_pos));

    const size_t part_floats = 8u << 20;
    Buffer d_part(part_floats * 4);
    Buffer d_q((size_t) rows * n_head * dim * 4);
    Buffer d_out((size_t) rows * n_head * dim * 4), d_ref((size_t) rows * n_head * dim * 4);
    Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);

    const int64_t ring_lo = n_cells - ring + slack;
    const int n_cold_blk = (int) (ring_lo / 4);
    // Realistic 4-token window: 380 shared cold blocks + 130 per-row cold blocks (~850-900 distinct cold blocks/call,
    // drifting 40% per step across 3992 cold blocks -> exercises hits, misses, and heavy LRU eviction in 2048 slots).
    std::vector<int> shared_blk(380);
    for (auto& b : shared_blk) b = (int) (rng() % n_cold_blk);
    std::vector<std::vector<int>> uniq_blk((size_t) rows, std::vector<int>(130));
    for (auto& row : uniq_blk)
        for (auto& b : row) b = (int) (rng() % n_cold_blk);

    const float scale = 1.0f / std::sqrt(float(dim));
    int step0_misses = 0, later_misses = 0, total_checked = 0, total_diff = 0;
    for (int step = 0; step < steps; ++step) {
        if (step > 0) {
            for (auto& b : shared_blk)
                if (rng() % 10 < 4) b = (int) (rng() % n_cold_blk);
            for (auto& row : uniq_blk)
                for (auto& b : row)
                    if (rng() % 10 < 4) b = (int) (rng() % n_cold_blk);
        }
        std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
        for (int r = 0; r < rows; ++r) {
            int k = 0;
            for (int b : shared_blk)
                for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
            for (int b : uniq_blk[(size_t) r])
                for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
            // Newest cells in the ring including the partial final block (n_cells - 1 = 20000 -> 20000 % 4 == 0).
            for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - 1 - j;
            // Cells straddling `ring_lo` (both sides, including poisoned slack rows < ring_lo!).
            for (int j = -4; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
            // Poisoned slack edge cells (n_cells - ring .. n_cells - ring + 3).
            for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - ring + j;
            cnt[(size_t) r] = k;
        }
        auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
        d_q.put(q.data(), q.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);

        const int n_miss = (step % 2 == 0)
            ? p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                   ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr)
            : p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                   0, d_at.as<long long>(), 1, slack, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        if (step == 0) step0_misses = n_miss;
        else later_misses += n_miss;
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);

        p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        auto got = d_out.read<float>(q.size());
        auto ref = d_ref.read<float>(q.size());
        for (size_t i = 0; i < ref.size(); ++i, ++total_checked) {
            if (!std::isfinite(got[i]) || std::memcmp(&got[i], &ref[i], 4) != 0) ++total_diff;
        }
    }
    unsigned long long tm = 0, tb = 0, tc = 0;
    p::q4_hk_totals(scratch.S, &tm, &tb, &tc);
    std::printf("  %-58s %s (%d floats, step0_miss=%d, avg_later=%.1f, total_miss=%llu, bypass=%llu, calls=%llu)\n",
                "16 drifting steps (host ring_lo + dev at + poisoned slack)",
                (total_diff == 0 && tc == (unsigned long long) steps && (int) tm == step0_misses + later_misses) ? "PASS" : "FAIL",
                total_checked, step0_misses, double(later_misses) / double(steps - 1), tm, tb, tc);
    if (total_diff != 0 || tc != (unsigned long long) steps || (int) tm != step0_misses + later_misses) ++bad;
    if (step0_misses == 0 || double(later_misses) / double(steps - 1) >= double(step0_misses)) {
        std::printf("  FAIL expected cache reuse (step0=%d, avg_later=%.1f)\n",
                    step0_misses, double(later_misses) / double(steps - 1));
        ++bad;
    }
    return bad;
}

// 3. Set-associative stress (> 32 distinct blocks hashing to SAME set -> LRU eviction + bypass + overflow error handling)
int test_set_associative_lru_and_bypass(std::mt19937& rng) {
    std::printf("\n[Test 1C] Set-associative stress (>32 blocks to set 0 -> LRU eviction + bypass + error paths)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 512, rows = 1;
    const int slots = 128, sets = slots / 32;   // 4 sets x 32 ways
    const int bypass = 32, ring = 256;
    const int n_cells = 4096;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);
    Buffer d_q((size_t) rows * n_head * dim * 4), d_out((size_t) rows * n_head * dim * 4), d_ref((size_t) rows * n_head * dim * 4);
    Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring;

    int bad = 0;
    auto run_set0_call = [&](const std::vector<int>& blks, int expect_miss, int expect_bypass, const char* label) {
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int b : blks)
            for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
        std::vector<int32_t> cnt{k};
        auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
        d_q.put(q.data(), q.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);

        unsigned long long m0 = 0, b0 = 0, c0 = 0;
        p::q4_hk_totals(scratch.S, &m0, &b0, &c0);
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                                ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        unsigned long long m1 = 0, b1 = 0, c1 = 0;
        p::q4_hk_totals(scratch.S, &m1, &b1, &c1);
        const int dm = (int) (m1 - m0), db = (int) (b1 - b0);
        if (n_miss != expect_miss || dm != expect_miss || db != expect_bypass) {
            std::printf("  %-58s FAIL counters (got miss=%d/%d bypass=%d, expect miss=%d bypass=%d)\n",
                        label, n_miss, dm, db, expect_miss, expect_bypass);
            ++bad;
        }
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), label);
    };

    // Call 1: 48 distinct blocks ALL hashing to set 0 -> 32 fill ways + 16 bypass!
    std::vector<int> b1;
    for (int i = 0; i < 48; ++i) b1.push_back(i * sets);
    run_set0_call(b1, 48, 16, "48 blocks to set 0 (32 ways + 16 bypass)");

    // Call 2: 32 brand-new blocks ALL hashing to set 0 -> evicts all 32 ways from Call 1, 0 bypass!
    std::vector<int> b2;
    for (int i = 48; i < 80; ++i) b2.push_back(i * sets);
    run_set0_call(b2, 32, 0, "32 new blocks to set 0 (full 32-way LRU eviction)");

    // Call 3: 16 blocks from Call 2 (hits!) + 24 brand-new blocks -> 16 evict unused ways, 8 spill to bypass!
    std::vector<int> b3;
    for (int i = 48; i < 64; ++i) b3.push_back(i * sets);
    for (int i = 80; i < 104; ++i) b3.push_back(i * sets);
    run_set0_call(b3, 24, 8, "16 hits + 24 new to set 0 (16 evict + 8 bypass)");

    // Negative test: > 32 + bypass (= 65) distinct blocks to set 0 -> MUST throw std::runtime_error & leave mark clean!
    {
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int i = 104; i < 104 + 65; ++i) {
            const int b = i * sets;
            for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
        }
        std::vector<int32_t> cnt{k};
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        bool threw = false;
        try {
            (void) p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                        ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  %-58s FAIL did not throw on bypass overflow\n", "bypass overflow detection & mark/ent cleanup");
            ++bad;
        } else {
            std::printf("  %-58s PASS threw cleanly\n", "bypass overflow detection & mark/ent cleanup");
        }
        // Verify BOTH mark[] AND ent[] were left consistent automatically (no manual q4_hk_clear!):
        // baseline wipes ent[] (32 misses), while transactional claim_tx preserves the 16 cached b2 blocks (16 misses).
        const int expect_post_ovf_miss = p::q4_metal_hk_claim_tx_enabled() ? 16 : 32;
        run_set0_call(b2, expect_post_ovf_miss, 0, "post-overflow recovery (auto mark[]+ent[] clean)");

        // Non-throwing adaptive overflow_out check: returns -1, sets ovf=true, cleans mark[]+ent[] for immediate retry.
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        bool ovf = false;
        const int r_ovf = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                               d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                               ent.as<uint64_t>(), scratch.S, nullptr, &ovf);
        if (r_ovf != -1 || !ovf) {
            std::printf("  %-58s FAIL expected r=-1 ovf=1, got r=%d ovf=%d\n",
                        "non-throwing overflow_out adaptive retry", r_ovf, int(ovf));
            ++bad;
        } else {
            std::printf("  %-58s PASS returned -1 + ovf=true\n", "non-throwing overflow_out adaptive retry");
        }
        run_set0_call(b1, 48, 16, "post-overflow_out retry (0-ULP bit-exact)");
    }

    // Negative test: miss_cap overflow
    {
        p::Q4HkScratch small_s = scratch.S;
        small_s.miss_cap = 10;
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int i = 0; i < 16; ++i) sel[(size_t) k++] = i * 4;
        std::vector<int32_t> cnt{k};
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        bool threw = false;
        try {
            // Note: sel_cap / 4 + 2 > small_s.miss_cap throws invalid_argument before launch; test kernel-side
            // miss_cap overflow using sel_cap = 32 (max_miss = 10) with 12 distinct single cells from 12 blocks!
            (void) p::q4_hk_probe_claim(d_sel.as<int32_t>(), 32, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                        ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), small_s, nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  %-58s FAIL did not throw on miss_cap overflow\n", "kernel miss_cap overflow detection");
            ++bad;
        } else {
            std::printf("  %-58s PASS threw cleanly\n", "kernel miss_cap overflow detection");
        }
    }

    // Negative test (Finding 4): miss_cap overflow (counters[2] == 1) must NOT be overwritten by claim bypass error (2)
    // when miss_cap > 32 + bypass blocks all map to set 0!
    {
        p::Q4HkScratch small_s = scratch.S;
        small_s.miss_cap = 40;
        const int small_bypass = 4;   // 32 + 4 = 36 < miss_cap = 40
        const int cap_for_40 = 152;   // 152 / 4 + 2 == 40 == small_s.miss_cap
        std::vector<int32_t> sel((size_t) cap_for_40, -1);
        int k = 0;
        for (int i = 0; i < 45; ++i) sel[(size_t) k++] = (i * sets) * 4;
        std::vector<int32_t> cnt{k};
        Buffer d_sel_s(sel.size() * 4), d_cnt_s(4), d_tr_s(sel.size() * 4);
        d_sel_s.put(sel.data(), sel.size() * 4);
        d_cnt_s.put(cnt.data(), cnt.size() * 4);
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        std::string msg;
        try {
            (void) p::q4_hk_probe_claim(d_sel_s.as<int32_t>(), cap_for_40, d_cnt_s.as<int32_t>(), 1,
                                        d_tr_s.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, small_bypass,
                                        ent.as<uint64_t>(), small_s, nullptr);
        } catch (const std::runtime_error& e) {
            msg = e.what();
        }
        if (msg.find("exceeded miss_cap") == std::string::npos) {
            std::printf("  %-58s FAIL expected exceeded miss_cap, got: %s\n",
                        "miss_cap error preserved over claim bypass overflow", msg.c_str());
            ++bad;
        } else {
            std::printf("  %-58s PASS preserved err=1 (%s)\n",
                        "miss_cap error preserved over claim bypass overflow", "exceeded miss_cap");
        }
    }

    // Negative test: S.miss_cap > max_miss (e.g., rows=1 < kHkRows with shared large scratch, sel_cap=32 -> max_miss=10)
    // and sparse sel_ids hitting 16 distinct 4-row blocks (> max_miss, <= S.miss_cap) MUST fail closed with err=1
    // (exceeded miss_cap) rather than leaving miss_slot[max_miss..raw_miss-1] unclaimed, and leave mark[]/ent[] clean!
    {
        HkScratchBufs large_s(n_cells, /*miss_cap=*/320);
        const int small_sel_cap = 32;   // max_miss = 1 * (32 / 4 + 2) = 10 < large_s.S.miss_cap (320)
        std::vector<int32_t> sel((size_t) small_sel_cap, -1);
        for (int i = 0; i < 16; ++i) sel[(size_t) i] = i * 4;
        const int32_t cnt_val = 16;
        Buffer d_sel_sp(sel.size() * 4), d_cnt_sp(4), d_tr_sp(sel.size() * 4);
        d_sel_sp.put(sel.data(), sel.size() * 4);
        d_cnt_sp.put(&cnt_val, 4);
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        std::string msg;
        try {
            (void) p::q4_hk_probe_claim(d_sel_sp.as<int32_t>(), small_sel_cap, d_cnt_sp.as<int32_t>(), 1,
                                        d_tr_sp.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                        ent.as<uint64_t>(), large_s.S, nullptr);
        } catch (const std::runtime_error& e) {
            msg = e.what();
        }
        if (msg.find("exceeded miss_cap (10)") == std::string::npos) {
            std::printf("  %-58s FAIL expected exceeded miss_cap (10), got: %s\n",
                        "effective_miss_cap fail-closed when max_miss < S.miss_cap", msg.c_str());
            ++bad;
        } else {
            std::printf("  %-58s PASS failed closed (err=1, cap=10)\n",
                        "effective_miss_cap fail-closed when max_miss < S.miss_cap");
        }
        // Verify mark[] and ent[] remain completely clean by running a valid sparse call on large_s.S without manual clear!
        std::vector<int32_t> ok_sel((size_t) small_sel_cap, -1);
        for (int i = 0; i < 8; ++i) ok_sel[(size_t) i] = i * 4;
        const int32_t ok_cnt = 8;
        d_sel_sp.put(ok_sel.data(), ok_sel.size() * 4);
        d_cnt_sp.put(&ok_cnt, 4);
        const int m_ok = p::q4_hk_probe_claim(d_sel_sp.as<int32_t>(), small_sel_cap, d_cnt_sp.as<int32_t>(), 1,
                                              d_tr_sp.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                              ent.as<uint64_t>(), large_s.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel_sp.as<int32_t>(), small_sel_cap, d_cnt_sp.as<int32_t>(), 1,
                                d_tr_sp.as<int32_t>(), ring, large_s.S, nullptr, m_ok);
        ck(g::device_synchronize());
        if (m_ok != 8) {
            std::printf("  %-58s FAIL expected 8 clean misses after err=1 rollback, got %d\n",
                        "post-effective_miss_cap rollback mark[]/ent[] integrity", m_ok);
            ++bad;
        } else {
            std::printf("  %-58s PASS 8/8 clean misses after rollback\n",
                        "post-effective_miss_cap rollback mark[]/ent[] integrity");
        }
    }
    return bad;
}

// 4. Multi-row (rows = 1, 3, 8, 64) including q4_qsa_attend_nvfp4_gated_try and Prefill slicing!
int test_multirow_and_gated(std::mt19937& rng) {
    std::printf("\n[Test 1D] Multi-row (1, 3, 8, 64) + q4_qsa_attend_nvfp4_gated_try + prefill slicing\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2051;
    const int n_cells = 12000, ring = 4096, slack = 64, slots = 4096, bypass = 512;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring + slack;

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(cache_k.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cache_v.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    const int hk_step = std::max(1, std::min(32, (slots / 2 + bypass) / (sel_cap / 4 + 2)));   // 4 rows/call
    HkScratchBufs scratch(n_cells, 32 * (sel_cap / 4 + 2));

    const size_t part_floats = 16u << 20;
    Buffer d_part(part_floats * 4);
    int bad = 0;

    for (const int rows : {1, 3, 8, 64}) {
        auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
        auto qg = rand_vec((size_t) rows * 2 * n_head * dim, rng, 0.5f);
        std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
        for (int r = 0; r < rows; ++r) {
            int k = 0;
            // 500 cold blocks + 12 ring/straddle cells
            for (int i = 0; i < 500; ++i) {
                const int b = (int) ((r * 7 + i * 3) % (int) (ring_lo / 4));
                for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
            }
            for (int j = -4; j < 8; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
            cnt[(size_t) r] = k;
        }
        Buffer d_q(q), d_qg(qg), d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        Buffer d_tr((size_t) hk_step * sel_cap * 4);
        Buffer d_out(q.size() * 4), d_ref_sliced(q.size() * 4), d_ref_whole(q.size() * 4);

        const size_t hq = (size_t) n_head * dim;
        for (int off = 0; off < rows; off += hk_step) {
            const int sm = std::min(hk_step, rows - off);
            const int32_t* ids_s = d_sel.as<int32_t>() + (size_t) off * sel_cap;
            const int32_t* cnt_s = d_cnt.as<int32_t>() + off;
            const int n_miss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(),
                                                    ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                    scratch.S, nullptr);
            fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
            p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(), ring, scratch.S, nullptr, n_miss);
            p::q4_qsa_attend_nvfp4(d_q.as() + (size_t) off * hq, cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                   d_tr.as<int32_t>(), sel_cap, cnt_s, d_out.as() + (size_t) off * hq,
                                   d_part.as(), part_floats, dim, n_head, n_kv, sm, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(d_q.as() + (size_t) off * hq, ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                   ids_s, sel_cap, cnt_s, d_ref_sliced.as() + (size_t) off * hq,
                                   d_part.as(), part_floats, dim, n_head, n_kv, sm, scale, 0, nullptr);
        }
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref_whole.as(), d_part.as(), part_floats, dim, n_head, n_kv,
                               rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        char label[96];
        std::snprintf(label, sizeof(label), "rows=%d NVFP4 hostkv vs sliced full GPU", rows);
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref_sliced.read<float>(q.size()), label);
        if (rows == 64) {
            bad += compare_abs_tol(d_out.read<float>(q.size()), d_ref_whole.read<float>(q.size()),
                                   "rows=64 sliced hostkv vs whole 64-row MMA batch", 5e-5f);
        }

        // Test fused gated path (q4_qsa_attend_nvfp4_gated_try) for rows <= 8!
        if (rows <= 8) {
            const size_t q8_b = (size_t) rows * (hq >> 5) * 36u;
            Buffer d_q8_got(q8_b), d_q8_ref(q8_b);
            Buffer d_gout_got(q.size() * 4), d_gout_ref(q.size() * 4);
            const bool prev_opt = g::metal::optimize();
            g::metal::set_optimize(true);
            p::set_qsa_merge_gate_q8_for_test(1);
            bool all_ok = true;
            for (int off = 0; off < rows; off += hk_step) {
                const int sm = std::min(hk_step, rows - off);
                const int32_t* ids_s = d_sel.as<int32_t>() + (size_t) off * sel_cap;
                const int32_t* cnt_s = d_cnt.as<int32_t>() + off;
                const int n_miss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(),
                                                        ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                        scratch.S, nullptr);
                fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
                p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(), ring, scratch.S, nullptr, n_miss);
                const float* qg_p = d_qg.as() + (size_t) off * (2 * hq);
                float* go_g = d_gout_got.as() + (size_t) off * hq;
                float* go_r = d_gout_ref.as() + (size_t) off * hq;
                uint8_t* q8_g = d_q8_got.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                uint8_t* q8_r = d_q8_ref.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                const bool ok1 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                  cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                                                  d_tr.as<int32_t>(), sel_cap, cnt_s,
                                                                  go_g, qg_p, q8_g, d_part.as(), part_floats,
                                                                  dim, n_head, n_kv, sm, scale, 0, nullptr);
                const bool ok2 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                  ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                                                  ids_s, sel_cap, cnt_s,
                                                                  go_r, qg_p, q8_r, d_part.as(), part_floats,
                                                                  dim, n_head, n_kv, sm, scale, 0, nullptr);
                all_ok = all_ok && ok1 && ok2;
            }
            ck(g::device_synchronize());
            std::snprintf(label, sizeof(label), "rows=%d gated_try FP32 out (hostkv vs full GPU)", rows);
            if (!all_ok) {
                std::printf("  %-58s FAIL gated_try returned false\n", label);
                ++bad;
            } else if (rows == 1) {
                bad += compare_bitexact(d_gout_got.read<float>(q.size()), d_gout_ref.read<float>(q.size()), label);
                std::snprintf(label, sizeof(label), "rows=%d gated_try Q8_1 bytes (0-byte exact)", rows);
                bad += compare_bytes_exact(d_q8_got.read<uint8_t>(q8_b), d_q8_ref.read<uint8_t>(q8_b), label);
            } else {
                // On Metal 4 MPP, sorted ref sel_ids uses 4-row union tiling while translated hk_ids_ uses per-row
                // tiling: check tight FP32 parity against union-MPP, AND 0-byte exact match when both use per-row MPP!
                bad += compare_abs_tol(d_gout_got.read<float>(q.size()), d_gout_ref.read<float>(q.size()), label, 5e-5f);
                auto sel_uns = sel;
                for (int r = 0; r < rows; ++r) {
                    const int k = cnt[(size_t) r];
                    if (k >= 2) std::swap(sel_uns[(size_t) r * sel_cap + 0], sel_uns[(size_t) r * sel_cap + 1]);
                }
                Buffer d_sel_uns(sel_uns.size() * 4);
                d_sel_uns.put(sel_uns.data(), sel_uns.size() * 4);
                bool all_ok_u = true;
                for (int off = 0; off < rows; off += hk_step) {
                    const int sm = std::min(hk_step, rows - off);
                    const int32_t* ids_s = d_sel_uns.as<int32_t>() + (size_t) off * sel_cap;
                    const int32_t* cnt_s = d_cnt.as<int32_t>() + off;
                    const int n_miss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(),
                                                            ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                            scratch.S, nullptr);
                    fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
                    p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(), ring, scratch.S, nullptr, n_miss);
                    const float* qg_p = d_qg.as() + (size_t) off * (2 * hq);
                    uint8_t* q8_g = d_q8_got.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                    uint8_t* q8_r = d_q8_ref.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                    const bool ok1 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                      cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                                                      d_tr.as<int32_t>(), sel_cap, cnt_s,
                                                                      nullptr, qg_p, q8_g, d_part.as(), part_floats,
                                                                      dim, n_head, n_kv, sm, scale, 0, nullptr);
                    const bool ok2 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                      ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                                                      ids_s, sel_cap, cnt_s,
                                                                      nullptr, qg_p, q8_r, d_part.as(), part_floats,
                                                                      dim, n_head, n_kv, sm, scale, 0, nullptr);
                    all_ok_u = all_ok_u && ok1 && ok2;
                }
                ck(g::device_synchronize());
                std::snprintf(label, sizeof(label), "rows=%d gated_try Q8_1 (per-row MPP 0-byte exact)", rows);
                if (!all_ok_u) {
                    std::printf("  %-58s FAIL gated_try returned false\n", label);
                    ++bad;
                } else {
                    bad += compare_bytes_exact(d_q8_got.read<uint8_t>(q8_b), d_q8_ref.read<uint8_t>(q8_b), label);
                }
            }
            p::set_qsa_merge_gate_q8_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    }
    return bad;
}

// 5. Q8_0 (4 planes) and FP16 (2 planes) parity check
int test_q8_and_fp16_formats(std::mt19937& rng) {
    std::printf("\n[Test 1E] Q8_0 (4-plane) and FP16 (2-plane) bit-exact parity\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2051, rows = 3;
    const int n_cells = 6003, ring = 1024, slack = 64, slots = 1024, bypass = 256;
    const int kv_stride = n_kv * dim;
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring + slack;

    auto hk_f32 = rand_vec((size_t) n_cells * kv_stride, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * kv_stride, rng, 0.7f);
    auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
    Buffer d_kf(hk_f32), d_vf(hv_f32), d_q(q);

    std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
    for (int r = 0; r < rows; ++r) {
        int k = 0;
        for (int i = 0; i < 400; ++i) {
            const int b = (int) ((r * 11 + i * 3) % (int) (ring_lo / 4));
            for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
        }
        for (int j = -4; j < 8; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
        sel[(size_t) r * sel_cap + k++] = n_cells - 1;
        cnt[(size_t) r] = k;
    }
    Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);
    d_sel.put(sel.data(), sel.size() * 4);
    d_cnt.put(cnt.data(), cnt.size() * 4);
    const size_t part_floats = 8u << 20;
    Buffer d_part(part_floats * 4), d_out(q.size() * 4), d_ref(q.size() * 4);
    int bad = 0;

    // Q8_0 (4 planes: k_codes, v_codes, k_scales, v_scales)
    {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        Buffer rk_c((size_t) n_cells * crow), rk_s((size_t) n_cells * srow);
        Buffer rv_c((size_t) n_cells * crow), rv_s((size_t) n_cells * srow);
        p::store_q8(d_kf.as(), rk_c.as<int8_t>(), rk_s.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        p::store_q8(d_vf.as(), rv_c.as<int8_t>(), rv_s.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 4, {crow, crow, srow, srow});
        cf.pwrite_exact(g::host_view(rk_c.ptr), (size_t) n_cells * crow, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(rv_c.ptr), (size_t) n_cells * crow, cf.offset(1, 0));
        cf.pwrite_exact(g::host_view(rk_s.ptr), (size_t) n_cells * srow, cf.offset(2, 0));
        cf.pwrite_exact(g::host_view(rv_s.ptr), (size_t) n_cells * srow, cf.offset(3, 0));

        Buffer ck_c(vrows * crow), cv_c(vrows * crow), ck_s(vrows * srow), cv_s(vrows * srow);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_c.ptr)) + r * crow, static_cast<const uint8_t*>(g::host_view(rk_c.ptr)) + (size_t) c * crow, crow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_c.ptr)) + r * crow, static_cast<const uint8_t*>(g::host_view(rv_c.ptr)) + (size_t) c * crow, crow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_s.ptr)) + r * srow, static_cast<const uint8_t*>(g::host_view(rk_s.ptr)) + (size_t) c * srow, srow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_s.ptr)) + r * srow, static_cast<const uint8_t*>(g::host_view(rv_s.ptr)) + (size_t) c * srow, srow);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                                ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells,
                              {ck_c.as<uint8_t>(), cv_c.as<uint8_t>(), ck_s.as<uint8_t>(), cv_s.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend(d_q.as(), nullptr, nullptr, p::Kvq8{ck_c.as<int8_t>(), ck_s.as<uint16_t>()},
                         p::Kvq8{cv_c.as<int8_t>(), cv_s.as<uint16_t>()}, d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend(d_q.as(), nullptr, nullptr, p::Kvq8{rk_c.as<int8_t>(), rk_s.as<uint16_t>()},
                         p::Kvq8{rv_c.as<int8_t>(), rv_s.as<uint16_t>()}, d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), "Q8_0 4-plane hostkv vs full GPU");
    }

    // FP16 (2 planes: keys, vals)
    {
        const size_t f16_row = (size_t) kv_stride * sizeof(uint16_t);
        Buffer rk((size_t) n_cells * f16_row), rv((size_t) n_cells * f16_row);
        p::store_f16(d_kf.as(), rk.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        p::store_f16(d_vf.as(), rv.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 2, {f16_row, f16_row, 0, 0});
        cf.pwrite_exact(g::host_view(rk.ptr), (size_t) n_cells * f16_row, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(rv.ptr), (size_t) n_cells * f16_row, cf.offset(1, 0));

        Buffer ck_b(vrows * f16_row), cv_b(vrows * f16_row);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_b.ptr)) + r * f16_row, static_cast<const uint8_t*>(g::host_view(rk.ptr)) + (size_t) c * f16_row, f16_row);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_b.ptr)) + r * f16_row, static_cast<const uint8_t*>(g::host_view(rv.ptr)) + (size_t) c * f16_row, f16_row);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                                ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {ck_b.as<uint8_t>(), cv_b.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend(d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                         d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                         dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend(d_q.as(), rk.as<uint16_t>(), rv.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                         d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats,
                         dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), "FP16 2-plane hostkv vs full GPU");
    }
    return bad;
}

// 6. Sparse unlinked file round-trip: dirty-range batching + wrap-around + save/load_card_rows + sync_hot_ring + on_keep_truncate
int test_sparse_file_lifecycle(std::mt19937& rng) {
    std::printf("\n[Test 2] Sparse unlinked file lifecycle (dirty batching + wrap + save/load + sync_hot_ring + truncate)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 512;
    const int ring = 512, slack = 64, slots = 512, bypass = 128;
    const int max_ctx = 4096;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const int kv_stride = n_kv * dim;
    const float scale = 1.0f / std::sqrt(float(dim));

    // Ground-truth logical sequence of length `final_len` = 1800:
    //   1) Prefill 0..512, 512..1024, 1024..1536 (3x512 crossing wrap)
    //   2) Decode 150 single tokens (1536..1686, crossing 128-row flush threshold!)
    //   3) Speculative window of 8 tokens at 1686..1694, then on_keep_truncate(1689, kept=3, win=8)!
    //   4) Decode 111 more single tokens (1689..1800)
    const int final_len = 1800;
    auto gt_k_f32 = rand_vec((size_t) final_len * kv_stride, rng, 0.7f);
    auto gt_v_f32 = rand_vec((size_t) final_len * kv_stride, rng, 0.7f);
    auto rej_k_f32 = rand_vec(5u * kv_stride, rng, 3.0f);   // rejected speculative tokens (distinct magnitude)
    auto rej_v_f32 = rand_vec(5u * kv_stride, rng, 3.0f);

    Buffer d_gt_kf(gt_k_f32), d_gt_vf(gt_v_f32);
    Buffer d_rej_kf(rej_k_f32), d_rej_vf(rej_v_f32);
    Buffer ref_k((size_t) final_len * rb), ref_v((size_t) final_len * rb);
    p::q4_kv_store_nvfp4(d_gt_kf.as(), d_gt_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, final_len, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(max_ctx, 2, {rb, rb, 0, 0});
    int bad = 0;
    if (::access(cf.unlinked_path.c_str(), F_OK) == 0 || errno != ENOENT) {
        std::printf("  FAIL lifecycle temp file leaked on disk\n");
        ++bad;
    }

    Buffer ring_k(vrows * rb), ring_v(vrows * rb);
    int64_t dirty_lo = 0, dirty_hi = 0;
    int flush_count = 0;

    auto flush_dirty = [&](bool already_synced) {
        if (dirty_lo >= dirty_hi) return;
        if (!already_synced) ck(g::device_synchronize());
        const auto* kh = static_cast<const uint8_t*>(g::host_view(ring_k.ptr));
        const auto* vh = static_cast<const uint8_t*>(g::host_view(ring_v.ptr));
        for (int64_t r = dirty_lo; r < dirty_hi; ) {
            const int p0 = (int) (r % ring);
            const int m = (int) std::min<int64_t>(dirty_hi - r, ring - p0);
            cf.pwrite_exact(kh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(0, r));
            cf.pwrite_exact(vh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(1, r));
            r += m;
        }
        dirty_lo = dirty_hi = 0;
        ++flush_count;
    };

    auto store_ring_sim = [&](int64_t pos, int n, const float* kf_dev, const float* vf_dev) {
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            if (dirty_lo < dirty_hi) {
                if (r0 < dirty_hi && r0 >= dirty_lo) dirty_hi = r0;
                else if (r0 != dirty_hi) flush_dirty(false);
                if (dirty_lo < dirty_hi && (r0 + step) - dirty_lo > ring - slack) flush_dirty(false);
            }
            const float* kf = kf_dev + (size_t) s0 * kv_stride;
            const float* vf = vf_dev + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                p::q4_kv_store_nvfp4(kf, vf, ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), n_kv, dim, p0, step, nullptr);
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                p::q4_kv_store_nvfp4(kf, vf, ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), n_kv, dim, p0, n1, nullptr);
                p::q4_kv_store_nvfp4(kf + (size_t) n1 * kv_stride, vf + (size_t) n1 * kv_stride,
                                     ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), n_kv, dim, 0, n2, nullptr);
            }
            if (dirty_lo >= dirty_hi) { dirty_lo = r0; dirty_hi = r0 + step; }
            else { dirty_hi = r0 + step; }
            const int64_t flush_thresh = std::min<int64_t>(128, std::max<int64_t>(1, ring - slack - 4));
            if (step >= 32 || (dirty_hi - dirty_lo) >= flush_thresh) flush_dirty(false);
        }
    };

    // 1) Prefill 3x512 (exact wrap)
    for (int p0 = 0; p0 < 1536; p0 += 512) {
        store_ring_sim(p0, 512, d_gt_kf.as() + (size_t) p0 * kv_stride, d_gt_vf.as() + (size_t) p0 * kv_stride);
    }
    const int prefill_flushes = flush_count;

    // 2) Decode 150 single tokens (should flush ONLY once at 128, leaving 22 dirty!)
    for (int t = 1536; t < 1686; ++t) {
        store_ring_sim(t, 1, d_gt_kf.as() + (size_t) t * kv_stride, d_gt_vf.as() + (size_t) t * kv_stride);
    }
    const int decode_flushes_150 = flush_count - prefill_flushes;
    if (decode_flushes_150 != 1 || dirty_lo != 1664 || dirty_hi != 1686) {
        std::printf("  FAIL expected 1 batched flush for 150 decode steps (got %d, dirty=[%lld,%lld))\n",
                    decode_flushes_150, (long long) dirty_lo, (long long) dirty_hi);
        ++bad;
    } else {
        std::printf("  %-58s PASS (1 flush for 150 decode tokens, dirty=[1664,1686))\n", "dirty-range batching (128-row APFS alignment)");
    }

    // 3) Speculative window of 8 tokens at 1686..1694 (first 3 match ground truth, last 5 are rejected),
    //    then on_keep_truncate(1689, kept=3, win=8)!
    store_ring_sim(1686, 3, d_gt_kf.as() + 1686u * kv_stride, d_gt_vf.as() + 1686u * kv_stride);
    store_ring_sim(1689, 5, d_rej_kf.as(), d_rej_vf.as());
    // on_keep_truncate(1689):
    if (dirty_lo >= 1689) dirty_lo = dirty_hi = 0;
    else if (dirty_hi > 1689) dirty_hi = 1689;

    // 4) Continue decode 1689..1800 (overwrites rejected 1689..1693 in ring and finishes sequence!)
    for (int t = 1689; t < final_len; ++t) {
        store_ring_sim(t, 1, d_gt_kf.as() + (size_t) t * kv_stride, d_gt_vf.as() + (size_t) t * kv_stride);
    }

    // 5) save_card_rows(0, final_len): flushes remaining dirty range, pread all rows, verify 0-byte diff vs ref!
    flush_dirty(false);
    std::vector<uint8_t> saved_k((size_t) final_len * rb), saved_v((size_t) final_len * rb);
    cf.pread_exact(saved_k.data(), saved_k.size(), cf.offset(0, 0));
    cf.pread_exact(saved_v.data(), saved_v.size(), cf.offset(1, 0));
    bad += compare_bytes_exact(saved_k, ref_k.read<uint8_t>(saved_k.size()), "save_card_rows K after wrap + truncate");
    bad += compare_bytes_exact(saved_v, ref_v.read<uint8_t>(saved_v.size()), "save_card_rows V after wrap + truncate");

    // 6) load_card_rows into a brand-new ColdFile + sync_hot_ring(final_len) + attend check!
    ColdFile cf2;
    cf2.open(max_ctx, 2, {rb, rb, 0, 0});
    cf2.pwrite_exact(saved_k.data(), saved_k.size(), cf2.offset(0, 0));
    cf2.pwrite_exact(saved_v.data(), saved_v.size(), cf2.offset(1, 0));

    Buffer ring2_k(vrows * rb), ring2_v(vrows * rb);
    auto sync_hot_ring_sim = [&](int64_t pos) {
        const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
        auto* kh = static_cast<uint8_t*>(g::host_view(ring2_k.ptr));
        auto* vh = static_cast<uint8_t*>(g::host_view(ring2_v.ptr));
        for (int64_t r = hot_lo; r < pos; ) {
            const int p0 = (int) (r % ring);
            const int m = (int) std::min<int64_t>(pos - r, ring - p0);
            cf2.pread_exact(kh + (size_t) p0 * rb, (size_t) m * rb, cf2.offset(0, r));
            cf2.pread_exact(vh + (size_t) p0 * rb, (size_t) m * rb, cf2.offset(1, r));
            r += m;
        }
        std::atomic_thread_fence(std::memory_order_release);
    };
    sync_hot_ring_sim(final_len);

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(max_ctx, 4 * (sel_cap / 4 + 2));
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);

    auto check_attend_at = [&](int64_t pos, const char* label) {
        const int64_t rlo = std::max<int64_t>(0, pos - ring + slack);
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int i = 0; i < 100 && i * 4 < rlo; ++i) {
            const int b = (i * 3) % std::max(1, (int) (rlo / 4));
            for (int j = 0; j < 4 && b * 4 + j < pos; ++j) sel[(size_t) k++] = b * 4 + j;
        }
        for (int j = -4; j < 8; ++j) {
            const int64_t c = rlo + j;
            if (c >= 0 && c < pos) sel[(size_t) k++] = (int32_t) c;
        }
        for (int j = 0; j < 4; ++j) sel[(size_t) k++] = (int32_t) (pos - 1 - j);
        std::vector<int32_t> cnt{k};
        auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
        Buffer d_q(q), d_sel((size_t) sel_cap * 4), d_cnt(4), d_tr((size_t) sel_cap * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        Buffer d_out(q.size() * 4), d_ref(q.size() * 4);

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                                rlo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf2, scratch.S, n_miss, ring, pos, {ring2_k.as<uint8_t>(), ring2_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend_nvfp4(d_q.as(), ring2_k.as<uint8_t>(), ring2_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), label);
    };

    check_attend_at(final_len, "load_card_rows + sync_hot_ring(1800) attend");

    // 7) Rewind to earlier position (1123): clear cache + sync_hot_ring(1123) + attend!
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    p::q4_hk_reset_counters(scratch.S, nullptr);
    sync_hot_ring_sim(1123);
    check_attend_at(1123, "rewind + hk_clear + sync_hot_ring(1123) attend");

    return bad;
}

// 7. Finding 1 (ring-modulo zero_draft_gap + flush-before-zero), Finding 2 (O(rewound) partial ring restore +
//    burst_keep hk_ent invalidation), and Finding 5 (APFS sparse reclaim on on_reset)
int test_draft_gap_truncate_and_sparse_reclaim(std::mt19937& rng) {
    std::printf("\n[Test 2B/2C/2D] Draft-gap ring-modulo, partial ring restore, burst_keep hk_ent & APFS reclaim\n");
    int bad = 0;

    // ---- 2B: Ring-modulo zero_draft_gap (to > kv_resident AND ring <= from < to <= kv_resident) ----
    {
        const int n_kv = 2, dim = 256, idx_block = 4, idx_dim = 32;
        const int ring = 512, slots = 128, bypass = 32;
        const int kv_resident = ring + 4 * (slots + bypass);   // 1152
        const int max_ctx = 2048;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        const size_t idx_blk_b = (size_t) idx_dim * sizeof(uint16_t);
        const size_t n_idx_blocks = (size_t) ((max_ctx + idx_block - 1) / idx_block);

        std::vector<uint8_t> gt_k((size_t) max_ctx * rb), gt_v((size_t) max_ctx * rb);
        for (size_t i = 0; i < gt_k.size(); ++i) {
            gt_k[i] = uint8_t((i * 131u + 17u) & 0xFFu);
            gt_v[i] = uint8_t((i * 197u + 53u) & 0xFFu);
            if (gt_k[i] == 0) gt_k[i] = 1;
            if (gt_v[i] == 0) gt_v[i] = 2;
        }
        ColdFile cf;
        cf.open(max_ctx, 2, {rb, rb, 0, 0});
        // Materialize [0..1360) in cold file; leave [1360..1400) dirty in ring only!
        int64_t written_hi = 1360;
        cf.pwrite_exact(gt_k.data(), (size_t) written_hi * rb, cf.offset(0, 0));
        cf.pwrite_exact(gt_v.data(), (size_t) written_hi * rb, cf.offset(1, 0));

        // GPU buffer holds ring [0..ring) + block cache [ring..kv_resident) filled with 0xA5 sentinel.
        std::vector<uint8_t> gpu_k((size_t) kv_resident * rb, 0xA5), gpu_v((size_t) kv_resident * rb, 0xA5);
        for (int r = 1400 - ring; r < 1400; ++r) {
            const size_t slot = (size_t) (r % ring);
            std::memcpy(gpu_k.data() + slot * rb, gt_k.data() + (size_t) r * rb, rb);
            std::memcpy(gpu_v.data() + slot * rb, gt_v.data() + (size_t) r * rb, rb);
        }
        std::vector<uint8_t> idx_pool(n_idx_blocks * idx_blk_b, 0x5A);
        int64_t dirty_lo = 1360, dirty_hi = 1400;

        auto run_zero_draft_gap_custom = [&](int64_t from, int64_t to) {
            // Step A: flush dirty BEFORE zeroing
            if (dirty_lo < dirty_hi) {
                if (dirty_lo >= from && dirty_hi <= to) {
                    dirty_lo = dirty_hi = 0;
                } else {
                    for (int64_t r = dirty_lo; r < dirty_hi; ) {
                        const int p0 = (int) (r % ring);
                        const int m = (int) std::min<int64_t>(dirty_hi - r, ring - p0);
                        cf.pwrite_exact(gpu_k.data() + (size_t) p0 * rb, (size_t) m * rb, cf.offset(0, r));
                        cf.pwrite_exact(gpu_v.data() + (size_t) p0 * rb, (size_t) m * rb, cf.offset(1, r));
                        r += m;
                    }
                    written_hi = std::max(written_hi, dirty_hi);
                    dirty_lo = dirty_hi = 0;
                }
            }
            // Step B: sparse-aware cold zeroing [from, min(to, written_hi))
            const int64_t z_to = std::min(to, written_hi);
            if (z_to > from) {
                std::vector<uint8_t> z((size_t) (z_to - from) * rb, 0);
                cf.pwrite_exact(z.data(), z.size(), cf.offset(0, from));
                cf.pwrite_exact(z.data(), z.size(), cf.offset(1, from));
            }
            // Step C: zero ONLY live modulo ring slots in [max(from, to - ring), to)
            const int64_t live_lo = std::max<int64_t>(from, to - ring);
            const int64_t live_n = to - live_lo;
            auto zero_plane = [&](std::vector<uint8_t>& buf) {
                if (live_n >= ring) {
                    std::memset(buf.data(), 0, (size_t) ring * rb);
                    return;
                }
                const int p0 = (int) (live_lo % ring);
                const int n1 = (int) std::min<int64_t>(live_n, ring - p0);
                std::memset(buf.data() + (size_t) p0 * rb, 0, (size_t) n1 * rb);
                const int n2 = (int) live_n - n1;
                if (n2 > 0) std::memset(buf.data(), 0, (size_t) n2 * rb);
            };
            zero_plane(gpu_k);
            zero_plane(gpu_v);
            // Step D: zero affected idx_pool block slice only
            const size_t b0 = (size_t) (from / idx_block);
            const size_t b1 = std::min(n_idx_blocks, (size_t) ((to + idx_block - 1) / idx_block));
            if (b1 > b0) std::memset(idx_pool.data() + b0 * idx_blk_b, 0, (b1 - b0) * idx_blk_b);
        };

        // Case 1: to > kv_resident (1380..1520, wraps ring [356..512) + [0..8), splits dirty [1360..1400))
        run_zero_draft_gap_custom(1380, 1520);
        // Verify [1360..1380) was flushed intact BEFORE zeroing, [1380..1520) reads zeros in cold file!
        std::vector<uint8_t> ck_cold((size_t) 1520 * rb), cv_cold((size_t) 1520 * rb);
        cf.pread_exact(ck_cold.data(), ck_cold.size(), cf.offset(0, 0));
        cf.pread_exact(cv_cold.data(), cv_cold.size(), cf.offset(1, 0));
        int cold_err = 0;
        for (int r = 0; r < 1380; ++r) {
            if (std::memcmp(ck_cold.data() + (size_t) r * rb, gt_k.data() + (size_t) r * rb, rb) != 0 ||
                std::memcmp(cv_cold.data() + (size_t) r * rb, gt_v.data() + (size_t) r * rb, rb) != 0) ++cold_err;
        }
        for (int r = 1380; r < 1520; ++r) {
            for (size_t j = 0; j < rb; ++j) {
                if (ck_cold[(size_t) r * rb + j] != 0 || cv_cold[(size_t) r * rb + j] != 0) { ++cold_err; break; }
            }
        }
        // Verify live ring rows [to - ring = 1008 .. 1380) intact, gap ring slots zeroed, cache [512..1152) untouched!
        int ring_err = 0, cache_err = 0, idx_err = 0;
        for (int r = 1008; r < 1380; ++r) {
            const size_t s = (size_t) (r % ring);
            if (std::memcmp(gpu_k.data() + s * rb, gt_k.data() + (size_t) r * rb, rb) != 0 ||
                std::memcmp(gpu_v.data() + s * rb, gt_v.data() + (size_t) r * rb, rb) != 0) ++ring_err;
        }
        for (int r = 1380; r < 1520; ++r) {
            const size_t s = (size_t) (r % ring);
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[s * rb + j] != 0 || gpu_v[s * rb + j] != 0) { ++ring_err; break; }
            }
        }
        for (int s = ring; s < kv_resident; ++s) {
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[(size_t) s * rb + j] != 0xA5 || gpu_v[(size_t) s * rb + j] != 0xA5) { ++cache_err; break; }
            }
        }
        for (size_t b = 0; b < n_idx_blocks; ++b) {
            const uint8_t want = (b >= 1380u / idx_block && b < 1520u / idx_block) ? 0x00 : 0x5A;
            for (size_t j = 0; j < idx_blk_b; ++j) {
                if (idx_pool[b * idx_blk_b + j] != want) { ++idx_err; break; }
            }
        }
        if (cold_err || ring_err || cache_err || idx_err || written_hi != 1400) {
            std::printf("  %-58s FAIL cold=%d ring=%d cache=%d idx=%d whi=%lld\n",
                        "zero_draft_gap (to>kv_resident, flush+wrap+cache intact)",
                        cold_err, ring_err, cache_err, idx_err, (long long) written_hi);
            ++bad;
        } else {
            std::printf("  %-58s PASS (live ring, cold, cache & idx_pool exact)\n",
                        "zero_draft_gap (to>kv_resident, flush+wrap+cache intact)");
        }

        // Case 2: ring <= from < to <= kv_resident (600..700 -> modulo ring [88..188), NEVER cache [600..700)!)
        run_zero_draft_gap_custom(600, 700);
        int c2_ring_err = 0, c2_cache_err = 0;
        for (int s = 88; s < 188; ++s) {
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[(size_t) s * rb + j] != 0 || gpu_v[(size_t) s * rb + j] != 0) { ++c2_ring_err; break; }
            }
        }
        for (int s = ring; s < kv_resident; ++s) {
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[(size_t) s * rb + j] != 0xA5 || gpu_v[(size_t) s * rb + j] != 0xA5) { ++c2_cache_err; break; }
            }
        }
        if (c2_ring_err || c2_cache_err) {
            std::printf("  %-58s FAIL ring=%d cache=%d\n",
                        "zero_draft_gap (ring<=from<to<=kv_resident, cache intact)", c2_ring_err, c2_cache_err);
            ++bad;
        } else {
            std::printf("  %-58s PASS (modulo ring zeroed, block cache untouched)\n",
                        "zero_draft_gap (ring<=from<to<=kv_resident, cache intact)");
        }
    }

    // ---- 2C: on_keep_truncate partial ring restore (dense zero-slack) & burst_keep hk_ent invalidation ----
    {
        const int n_head = 16, n_kv = 2, dim = 256, ring = 128, slack = 64;
        const int slots = 64, bypass = 32, sel_cap = 256, max_ctx = 512;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        const size_t kv_stride = (size_t) n_kv * dim;
        const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
        const float scale = 1.0f / std::sqrt(float(dim));
        const size_t part_floats = 4u << 20;
        Buffer d_part(part_floats * 4);

        auto gt_kf = rand_vec((size_t) max_ctx * kv_stride, rng, 0.7f);
        auto gt_vf = rand_vec((size_t) max_ctx * kv_stride, rng, 0.7f);
        auto bad_kf = rand_vec(64u * kv_stride, rng, 2.5f);
        auto bad_vf = rand_vec(64u * kv_stride, rng, 2.5f);
        Buffer d_gt_kf(gt_kf), d_gt_vf(gt_vf), d_bad_kf(bad_kf), d_bad_vf(bad_vf);
        Buffer ref_k((size_t) max_ctx * rb), ref_v((size_t) max_ctx * rb);
        p::q4_kv_store_nvfp4(d_gt_kf.as(), d_gt_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, max_ctx, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(max_ctx, 2, {rb, rb, 0, 0});
        cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) max_ctx * rb, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) max_ctx * rb, cf.offset(1, 0));

        // Subtest 1 & 2: dense attention after partial reject (past ring AND straddling ring)
        auto test_dense_partial_restore = [&](int new_pos, int kept, int win, const char* label) {
            const int rewound = win - kept;
            const int written_hi = new_pos + rewound;
            Buffer ring_k(vrows * rb), ring_v(vrows * rb);
            // Fill ring with valid newest rows up to new_pos
            const int hot_lo = std::max(0, new_pos - ring);
            {
                auto* kh = static_cast<uint8_t*>(g::host_view(ring_k.ptr));
                auto* vh = static_cast<uint8_t*>(g::host_view(ring_v.ptr));
                const auto* rk = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
                const auto* rv = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
                for (int r = hot_lo; r < new_pos; ++r) {
                    const size_t s = (size_t) (r % ring);
                    std::memcpy(kh + s * rb, rk + (size_t) r * rb, rb);
                    std::memcpy(vh + s * rb, rv + (size_t) r * rb, rb);
                }
                std::atomic_thread_fence(std::memory_order_release);
            }
            // Speculative rejected tokens [new_pos .. written_hi) clobber modulo ring slots!
            p::q4_kv_store_nvfp4(d_bad_kf.as(), d_bad_vf.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(),
                                 n_kv, dim, new_pos, rewound, nullptr, ring);
            ck(g::device_synchronize());
            // Apply Finding 2 O(rewound) partial ring restore for [c_lo .. c_hi) ONLY:
            const int c_lo = std::max(0, new_pos - ring);
            const int c_hi = std::min(new_pos, written_hi - ring);
            {
                auto* kh = static_cast<uint8_t*>(g::host_view(ring_k.ptr));
                auto* vh = static_cast<uint8_t*>(g::host_view(ring_v.ptr));
                for (int r = c_lo; r < c_hi; ) {
                    const int p0 = r % ring;
                    const int m = std::min(c_hi - r, ring - p0);
                    cf.pread_exact(kh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(0, r));
                    cf.pread_exact(vh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(1, r));
                    r += m;
                }
                std::atomic_thread_fence(std::memory_order_release);
            }
            // Verify EVERY row in [hot_lo .. new_pos) in ring matches ref_k / ref_v bit-for-bit, AND dense attend matches!
            auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer d_q(q), d_out(q.size() * 4), d_ref(q.size() * 4);
            // Attend over ring portion [hot_lo..new_pos) (linearized via ring modulo) vs reference [hot_lo..new_pos)
            const int n_ring_rows = new_pos - hot_lo;
            std::vector<int32_t> sel_ring((size_t) n_ring_rows), sel_ref((size_t) n_ring_rows);
            for (int i = 0; i < n_ring_rows; ++i) {
                sel_ref[(size_t) i] = hot_lo + i;
                sel_ring[(size_t) i] = (hot_lo + i) % ring;
            }
            Buffer d_sr(sel_ring.size() * 4), d_sf(sel_ref.size() * 4), d_cnt(4);
            d_sr.put(sel_ring.data(), sel_ring.size() * 4);
            d_sf.put(sel_ref.data(), sel_ref.size() * 4);
            d_cnt.put(&n_ring_rows, 4);
            p::q4_qsa_attend_nvfp4(d_q.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), d_sr.as<int32_t>(),
                                   n_ring_rows, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                                   dim, n_head, n_kv, 1, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sf.as<int32_t>(),
                                   n_ring_rows, d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats,
                                   dim, n_head, n_kv, 1, scale, 0, nullptr);
            ck(g::device_synchronize());
            bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), label);
        };
        test_dense_partial_restore(200, 1, 4, "on_keep_truncate partial restore past ring (200, rew=3)");
        test_dense_partial_restore(126, 1, 8, "on_keep_truncate partial restore straddling ring (126, rew=7)");

        // Subtest 3: burst_keep stale hk_ent invalidation (ring=128, slack=64, win=64, kept=1)
        {
            const int pos0 = 200, kept = 1, win = 64;
            const int written_hi = pos0 + win;   // 264 -> ring_lo = 264 - 128 + 64 = 200!
            // During burst_window, speculative rejected rows [201..264) were flushed to cf & block 50 ([200..203]) cached!
            Buffer ring_k(vrows * rb), ring_v(vrows * rb);
            Buffer bad_nv_k(64u * rb), bad_nv_v(64u * rb);
            p::q4_kv_store_nvfp4(d_bad_kf.as(), d_bad_vf.as(), bad_nv_k.as<uint8_t>(), bad_nv_v.as<uint8_t>(),
                                 n_kv, dim, 0, 64, nullptr);
            ck(g::device_synchronize());
            // Temporarily write speculative rows [201..264) into cf
            cf.pwrite_exact(g::host_view(bad_nv_k.ptr), 63u * rb, cf.offset(0, 201));
            cf.pwrite_exact(g::host_view(bad_nv_v.ptr), 63u * rb, cf.offset(1, 201));

            Buffer ent((size_t) slots * sizeof(uint64_t));
            p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
            HkScratchBufs scratch(max_ctx, sel_cap / 4 + 2);
            // At written_hi=264, ring_lo=200: block 50 ([200..203]) is NOT in ring if cell < ring_lo — test blk 49 & 50
            // using written_hi=265 (ring_lo=201 -> cell 200 < ring_lo -> block 50 [200..203] gets cached in ent!!).
            const int64_t spec_ring_lo = (written_hi + 1) - ring + slack;   // 201 -> cell 200 triggers caching blk 50!
            std::vector<int32_t> sel((size_t) sel_cap, -1);
            sel[0] = 200;   // blk 50 = [200, 201, 202, 203] (contains rejected speculative rows 201..203!)
            int cnt_one = 1;
            Buffer d_sel(sel.size() * 4), d_cnt(4), d_tr(sel.size() * 4);
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(&cnt_one, 4);
            const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                                spec_ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                scratch.S, nullptr);
            fill_misses_from_file(cf, scratch.S, m1, ring, max_ctx, {ring_k.as<uint8_t>(), ring_v.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                    ring, scratch.S, nullptr, m1);

            // Check Finding 2 condition: old (kept+8 >= ring) is FALSE, fixed (win-kept >= ring-slack-2) is TRUE!
            const bool old_cond = (kept + 8 >= ring);
            const bool new_cond = (kept + 8 >= ring) || (win - kept >= ring - slack - 2);
            if (old_cond || !new_cond) {
                std::printf("  %-58s FAIL old=%d new=%d\n", "burst_keep hk_ent invalidation predicate", int(old_cond), int(new_cond));
                ++bad;
            }
            if (new_cond) {
                p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
                p::q4_hk_reset_counters(scratch.S, nullptr);
            }
            // Now real tokens overwrite [201..264) in cf with ground truth!
            cf.pwrite_exact(static_cast<const uint8_t*>(g::host_view(ref_k.ptr)) + 201u * rb, 63u * rb, cf.offset(0, 201));
            cf.pwrite_exact(static_cast<const uint8_t*>(g::host_view(ref_v.ptr)) + 201u * rb, 63u * rb, cf.offset(1, 201));

            // Later attend at ring_lo=260 reading cells [200..203] MUST get the fresh ground truth (NOT cached bad rows)!
            for (int j = 0; j < 4; ++j) sel[(size_t) j] = 200 + j;
            const int cnt4 = 4;
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(&cnt4, 4);
            auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer d_q(q), d_out(q.size() * 4), d_ref(q.size() * 4);
            const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                                260, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                scratch.S, nullptr);
            fill_misses_from_file(cf, scratch.S, m2, ring, max_ctx, {ring_k.as<uint8_t>(), ring_v.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                    ring, scratch.S, nullptr, m2);
            p::q4_qsa_attend_nvfp4(d_q.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
            ck(g::device_synchronize());
            bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()),
                                    "burst_keep (ring=128,win=64,kept=1) purged stale hk_ent");
        }
    }

    // ---- 2D: APFS sparse block reclaim on on_reset() ----
    {
        const size_t rb = p::kv_nvfp4_bytes_per_row(2, 256);
        ColdFile cf;
        cf.open(4096, 2, {rb, rb, 0, 0});
        std::vector<uint8_t> payload(1024u * rb, 0x3C);
        cf.pwrite_exact(payload.data(), payload.size(), cf.offset(0, 0));
        cf.pwrite_exact(payload.data(), payload.size(), cf.offset(1, 0));
        struct stat st_before{}, st_after{};
        if (::fstat(cf.fd, &st_before) != 0) throw std::runtime_error("fstat before failed");
        if (::ftruncate(cf.fd, 0) != 0 || ::ftruncate(cf.fd, (off_t) cf.total_bytes) != 0)
            throw std::runtime_error("ftruncate sparse reclaim failed");
        if (::fstat(cf.fd, &st_after) != 0) throw std::runtime_error("fstat after failed");
        std::vector<uint8_t> readback(4096, 0xFF);
        cf.pread_exact(readback.data(), readback.size(), cf.offset(0, 0));
        bool all_zero = true;
        for (uint8_t b : readback) if (b != 0) { all_zero = false; break; }
        if (st_before.st_blocks == 0 || st_after.st_blocks != 0 || !all_zero) {
            std::printf("  %-58s FAIL blocks %lld -> %lld all_zero=%d\n",
                        "APFS sparse block reclaim on on_reset()",
                        (long long) st_before.st_blocks, (long long) st_after.st_blocks, int(all_zero));
            ++bad;
        } else {
            std::printf("  %-58s PASS (blocks %lld -> 0, readback all-zero)\n",
                        "APFS sparse block reclaim on on_reset()", (long long) st_before.st_blocks);
        }
    }
    return bad;
}

// 8. Finding 3: Engine::open() Metal --kv-block-cache config validation
int test_metal_kv_option_validation() {
    std::printf("\n[Test 3] Metal --kv-block-cache option validation (Engine::open helper)\n");
    int bad = 0;
    auto expect_throw = [&](int max_ctx, int res, int cache, int bypass, p::KvFmt fmt, const char* label) {
        bool threw = false;
        try {
            p::validate_metal_kv_block_cache_options(max_ctx, res, cache, bypass, fmt);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  %-58s FAIL did not throw\n", label);
            ++bad;
        } else {
            std::printf("  %-58s PASS rejected cleanly\n", label);
        }
    };
    auto expect_ok = [&](int max_ctx, int res, int cache, int bypass, p::KvFmt fmt, const char* label) {
        try {
            p::validate_metal_kv_block_cache_options(max_ctx, res, cache, bypass, fmt);
            std::printf("  %-58s PASS accepted\n", label);
        } catch (const std::exception& e) {
            std::printf("  %-58s FAIL threw: %s\n", label, e.what());
            ++bad;
        }
    };

    expect_throw(32768, 10240, 0, 512, p::KvFmt::kNvfp4, "reject kv_block_cache=0");
    expect_throw(32768, 10240, 16, 512, p::KvFmt::kNvfp4, "reject kv_block_cache=16 (<32)");
    expect_throw(32768, 10240, 33, 512, p::KvFmt::kNvfp4, "reject kv_block_cache=33 (non-mult 32)");
    expect_throw(32768, 10240, 1024, -1, p::KvFmt::kNvfp4, "reject kv_block_bypass=-1");
    expect_throw(32768, 0, 1024, 512, p::KvFmt::kNvfp4, "reject kv_resident=0");
    expect_throw(32768, 10240, 1024, 512, p::KvFmt::kQ4_0, "reject KvFmt::kQ4_0 on Metal");
    expect_throw(32768, 10240, 1024, 512, p::KvFmt::kK8V4, "reject KvFmt::kK8V4 on Metal");
    expect_throw(32768, 10240, 1024, 512, p::KvFmt::kAuto, "reject KvFmt::kAuto on Metal");
    // min_resident = 4 * (1024 + 512) + 128 = 6272
    expect_throw(32768, 6144, 1024, 512, p::KvFmt::kNvfp4, "reject kv_resident=4*(c+b) (ring==0)");
    expect_throw(32768, 6271, 1024, 512, p::KvFmt::kNvfp4, "reject kv_resident=4*(c+b)+127 (ring<128)");
    expect_ok(32768, 6272, 1024, 512, p::KvFmt::kNvfp4, "accept kv_resident=4*(c+b)+128 (min valid ring)");
    expect_ok(262144, 10240, 1024, 512, p::KvFmt::kNvfp4, "accept 256K NVFP4 (--kv-block-cache 1024)");
    expect_ok(262144, 10240, 1024, 512, p::KvFmt::kQ8_0, "accept 256K Q8_0 (--kv-block-cache 1024)");
    expect_ok(262144, 10240, 1024, 512, p::KvFmt::kFp16, "accept 256K FP16 (--kv-block-cache 1024)");
    // Auto-fallback to whole GPU cache in Engine::load() when kv_resident >= max_context
    expect_ok(4096, 4096, 1024, 512, p::KvFmt::kNvfp4, "accept kv_resident>=max_context (whole-cache fallback)");
    return bad;
}

// 9. Metal q4_store_q4_to_q8 & q4_store_q4_to_q8_at bit-exact parity vs store_q4 + dequant_q4_to_q8
int test_k8v4_store_parity(std::mt19937& rng) {
    std::printf("\n[Test 4] Metal k8v4 direct Q4_0 -> Q8_0 store parity\n");
    int bad = 0;
    const int n = 512, nb = n / 32, rows = 11, cap = 32, ring = 16;
    const size_t q4row = (size_t) nb * sizeof(p::block_q4_0);
    auto x = rand_vec((size_t) rows * n, rng, 1.5f);
    for (int j = 0; j < 32; ++j) x[(size_t) j] = 0.0f;
    for (int j = 0; j < 32; ++j) x[32u + (size_t) j] = (j == 3) ? -2.0f : (j == 19 ? 2.0f : float(j - 16) * 0.05f);
    for (int j = 0; j < 32; ++j) x[64u + (size_t) j] = (j == 7) ? -7.5f : float(j) * 0.1f;

    Buffer d_x(x);
    Buffer d_q4_ref((size_t) cap * q4row);
    Buffer d_c_ref((size_t) cap * n), d_c_got((size_t) cap * n);
    Buffer d_s_ref((size_t) cap * nb * 2), d_s_got((size_t) cap * nb * 2);

    // 1) Positional store (pos = 5)
    const int64_t pos = 5;
    std::memset(g::host_view(d_c_ref.ptr), 0x5a, (size_t) cap * n);
    std::memset(g::host_view(d_c_got.ptr), 0x5a, (size_t) cap * n);
    std::memset(g::host_view(d_s_ref.ptr), 0x5a, (size_t) cap * nb * 2);
    std::memset(g::host_view(d_s_got.ptr), 0x5a, (size_t) cap * nb * 2);
    std::atomic_thread_fence(std::memory_order_release);
    p::store_q4(d_x.as(), d_q4_ref.as<p::block_q4_0>(), n, pos, rows, nullptr);
    p::dequant_q4_to_q8(d_q4_ref.as<p::block_q4_0>() + (size_t) pos * nb,
                        d_c_ref.as<int8_t>() + (size_t) pos * n,
                        d_s_ref.as<uint16_t>() + (size_t) pos * nb, n, rows, nullptr);
    p::q4_store_q4_to_q8(d_x.as(), d_c_got.as<int8_t>(), d_s_got.as<uint16_t>(), n, pos, rows, nullptr);
    ck(g::device_synchronize());
    bad += compare_bytes_exact(d_c_got.read<uint8_t>((size_t) cap * n), d_c_ref.read<uint8_t>((size_t) cap * n),
                               "q4_store_q4_to_q8 codes vs store_q4+dequant");
    bad += compare_bytes_exact(d_s_got.read<uint8_t>((size_t) cap * nb * 2), d_s_ref.read<uint8_t>((size_t) cap * nb * 2),
                               "q4_store_q4_to_q8 scales vs store_q4+dequant");

    // 2) Device-indirect store with ring wrap (at = 11, ring = 16)
    const long long at_val = 11;
    Buffer d_at(sizeof(long long));
    d_at.put(&at_val, sizeof(long long));
    std::memset(g::host_view(d_c_ref.ptr), 0x3c, (size_t) ring * n);
    std::memset(g::host_view(d_c_got.ptr), 0x3c, (size_t) ring * n);
    std::memset(g::host_view(d_s_ref.ptr), 0x3c, (size_t) ring * nb * 2);
    std::memset(g::host_view(d_s_got.ptr), 0x3c, (size_t) ring * nb * 2);
    std::atomic_thread_fence(std::memory_order_release);
    p::store_q4_at(d_x.as(), d_q4_ref.as<p::block_q4_0>(), n, d_at.as<long long>(), rows, ring, nullptr);
    for (int r = 0; r < rows; ++r) {
        const size_t slot = (size_t) ((at_val + r) % ring);
        p::dequant_q4_to_q8(d_q4_ref.as<p::block_q4_0>() + slot * nb,
                            d_c_ref.as<int8_t>() + slot * n,
                            d_s_ref.as<uint16_t>() + slot * nb, n, 1, nullptr);
    }
    p::q4_store_q4_to_q8_at(d_x.as(), d_c_got.as<int8_t>(), d_s_got.as<uint16_t>(), n, d_at.as<long long>(), rows,
                            ring, nullptr);
    ck(g::device_synchronize());
    bad += compare_bytes_exact(d_c_got.read<uint8_t>((size_t) ring * n), d_c_ref.read<uint8_t>((size_t) ring * n),
                               "q4_store_q4_to_q8_at(ring) codes vs store_q4_at+dequant");
    bad += compare_bytes_exact(d_s_got.read<uint8_t>((size_t) ring * nb * 2),
                               d_s_ref.read<uint8_t>((size_t) ring * nb * 2),
                               "q4_store_q4_to_q8_at(ring) scales vs store_q4_at+dequant");

    // 3) Device-indirect store without ring wrap (at = 9, ring = 0 -> writes slots 9..19)
    {
        const long long at_lin = 9;
        d_at.put(&at_lin, sizeof(long long));
        std::memset(g::host_view(d_c_ref.ptr), 0x6d, (size_t) cap * n);
        std::memset(g::host_view(d_c_got.ptr), 0x6d, (size_t) cap * n);
        std::memset(g::host_view(d_s_ref.ptr), 0x6d, (size_t) cap * nb * 2);
        std::memset(g::host_view(d_s_got.ptr), 0x6d, (size_t) cap * nb * 2);
        std::atomic_thread_fence(std::memory_order_release);
        p::store_q4_at(d_x.as(), d_q4_ref.as<p::block_q4_0>(), n, d_at.as<long long>(), rows, 0, nullptr);
        p::dequant_q4_to_q8(d_q4_ref.as<p::block_q4_0>() + (size_t) at_lin * nb,
                            d_c_ref.as<int8_t>() + (size_t) at_lin * n,
                            d_s_ref.as<uint16_t>() + (size_t) at_lin * nb, n, rows, nullptr);
        p::q4_store_q4_to_q8_at(d_x.as(), d_c_got.as<int8_t>(), d_s_got.as<uint16_t>(), n, d_at.as<long long>(), rows,
                                0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bytes_exact(d_c_got.read<uint8_t>((size_t) cap * n), d_c_ref.read<uint8_t>((size_t) cap * n),
                                   "q4_store_q4_to_q8_at(ring=0) codes vs store_q4_at+dequant");
        bad += compare_bytes_exact(d_s_got.read<uint8_t>((size_t) cap * nb * 2),
                                   d_s_ref.read<uint8_t>((size_t) cap * nb * 2),
                                   "q4_store_q4_to_q8_at(ring=0) scales vs store_q4_at+dequant");
    }
    return bad;
}

struct HkToggleGuard {
    bool restore_opt = false;
    bool prev_opt = false;
    bool restore_v3 = false;
    bool restore_a10_fast = false;
    ~HkToggleGuard() {
        p::set_metal_hk_claim_v2_override_for_test(-1);
        p::set_metal_hk_claim_tx_override_for_test(-1);
        p::set_metal_hk_force_gpu_commit_for_test(false);
        p::set_metal_hk_merge_keys_override_for_test(-1);
        if (restore_v3) {
            p::metal_detail::set_qsa_prefill_v3_for_test(-1);
            p::metal_detail::set_qsa_v3_cow_for_test(-1);
        }
        if (restore_a10_fast) p::metal_qsa_a10_fast_set_override(-1);
        if (restore_opt) g::metal::set_optimize(prev_opt);
    }
};

// 10. Opt-in 1-TG-per-set q4_hk_claim_only_v2_kernel parity, tie-breaking, non-pow2 sets, bypass & no-op edge cases
int test_claim_v2_parity_and_edges(std::mt19937& rng) {
    std::printf("\n[Test 5] q4_hk_claim_only_v2_kernel (STRATA_METAL_HK_CLAIM_V2) parity & edge cases\n");
    HkToggleGuard guard;
    p::set_metal_hk_claim_tx_override_for_test(0);
    p::set_metal_hk_force_gpu_commit_for_test(false);
    int bad = 0;

    // 5.0 Default-OFF policy & test override checks
    {
        p::set_metal_hk_claim_v2_override_for_test(-1);
        p::set_metal_hk_merge_keys_override_for_test(-1);
        const char* env_c2 = std::getenv("STRATA_METAL_HK_CLAIM_V2");
        const char* env_mk = std::getenv("STRATA_METAL_HK_MERGE_KEYS");
        if ((!env_c2 || !*env_c2) && p::q4_metal_hk_claim_v2_enabled()) {
            std::printf("  %-58s FAIL expected default OFF when env unset\n", "STRATA_METAL_HK_CLAIM_V2 default OFF");
            ++bad;
        } else {
            std::printf("  %-58s PASS (enabled=%d)\n", "STRATA_METAL_HK_CLAIM_V2 default OFF",
                        int(p::q4_metal_hk_claim_v2_enabled()));
        }
        if ((!env_mk || !*env_mk) && p::q4_metal_hk_merge_keys_enabled()) {
            std::printf("  %-58s FAIL expected default OFF when env unset\n", "STRATA_METAL_HK_MERGE_KEYS default OFF");
            ++bad;
        } else {
            std::printf("  %-58s PASS (enabled=%d)\n", "STRATA_METAL_HK_MERGE_KEYS default OFF",
                        int(p::q4_metal_hk_merge_keys_enabled()));
        }
        bool ov_ok = true;
        p::set_metal_hk_claim_v2_override_for_test(1);
        ov_ok = ov_ok && p::q4_metal_hk_claim_v2_enabled();
        p::set_metal_hk_claim_v2_override_for_test(0);
        ov_ok = ov_ok && !p::q4_metal_hk_claim_v2_enabled();
        p::set_metal_hk_claim_v2_override_for_test(-1);
        if (!env_c2 || !*env_c2) ov_ok = ov_ok && !p::q4_metal_hk_claim_v2_enabled();

        p::set_metal_hk_merge_keys_override_for_test(1);
        ov_ok = ov_ok && p::q4_metal_hk_merge_keys_enabled();
        p::set_metal_hk_merge_keys_override_for_test(0);
        ov_ok = ov_ok && !p::q4_metal_hk_merge_keys_enabled();
        p::set_metal_hk_merge_keys_override_for_test(-1);
        if (!env_mk || !*env_mk) ov_ok = ov_ok && !p::q4_metal_hk_merge_keys_enabled();

        if (!ov_ok) {
            std::printf("  %-58s FAIL override 1/0/-1 check failed\n", "claim_v2 & merge_keys test overrides (1/0/-1)");
            ++bad;
        } else {
            std::printf("  %-58s PASS\n", "claim_v2 & merge_keys test overrides (1/0/-1)");
        }
    }

    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 512, ring = 256, n_cells = 4096;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring;
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    auto init_ring = [&](Buffer& ck_buf, Buffer& cv_buf) {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(ck_buf.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cv_buf.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    };

    // Helper for (a) pow2 sets=4 (slots=128) and (b) non-pow2 sets=3 (slots=96):
    // tests exact single-miss-per-set lowest-lane tie-breaking (0-byte ent[] + miss_slot[] + out_ids[] parity)
    // AND multi-step drifting workloads with heavy eviction & NVFP4 attend 0-ULP parity.
    auto run_sets_suite = [&](int sets, const char* tag) {
        const int slots = sets * 32;
        const int bypass = 32;
        const int rows = 2;
        const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
        Buffer ck1(vrows * rb), cv1(vrows * rb), ck2(vrows * rb), cv2(vrows * rb);
        init_ring(ck1, cv1);
        init_ring(ck2, cv2);
        Buffer ent1((size_t) slots * sizeof(uint64_t)), ent2((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent1.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
        HkScratchBufs s1(n_cells, rows * (sel_cap / 4 + 2));
        HkScratchBufs s2(n_cells, rows * (sel_cap / 4 + 2));

        Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4);
        Buffer d_tr1((size_t) rows * sel_cap * 4), d_tr2((size_t) rows * sel_cap * 4);
        Buffer d_q((size_t) rows * n_head * dim * 4);
        Buffer d_out1((size_t) rows * n_head * dim * 4), d_out2((size_t) rows * n_head * dim * 4),
               d_ref((size_t) rows * n_head * dim * 4);

        // Step 1: Deterministic lowest-lane LRU tie-breaking parity (v1 vs v2 exact ent[] / miss_slot[] / out_ids[])
        // Advance both clocks to clk=5 with 4 ring-only no-op calls so we can seed non-trivial tied ages in [2..4].
        {
            std::vector<int32_t> noop_sel((size_t) sel_cap, -1);
            noop_sel[0] = n_cells - 1;
            const int32_t one = 1;
            d_sel.put(noop_sel.data(), (size_t) sel_cap * 4);
            d_cnt.put(&one, 4);
            for (int tick = 0; tick < 4; ++tick) {
                p::set_metal_hk_claim_v2_override_for_test(0);
                const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr1.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent1.as<uint64_t>(), s1.S, nullptr);
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr1.as<int32_t>(),
                                        ring, s1.S, nullptr, m1);
                p::set_metal_hk_claim_v2_override_for_test(1);
                const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent2.as<uint64_t>(), s2.S, nullptr);
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr2.as<int32_t>(),
                                        ring, s2.S, nullptr, m2);
            }
            ck(g::device_synchronize());
            // Seed identical entries in every set: tied min_age=2 at lanes {7, 15, 29}, higher ages {3, 4} elsewhere.
            std::vector<uint64_t> seed((size_t) slots, 0);
            for (int s = 0; s < sets; ++s) {
                for (int w = 0; w < 32; ++w) {
                    const uint32_t blk = uint32_t((10 + w) * sets + s);
                    const uint32_t age = (w == 7 || w == 15 || w == 29) ? 2u : ((w & 1) ? 3u : 4u);
                    seed[(size_t) (s * 32 + w)] = (uint64_t(age) << 32) | uint64_t(blk + 1u);
                }
            }
            ent1.put(seed.data(), seed.size() * sizeof(uint64_t));
            ent2.put(seed.data(), seed.size() * sizeof(uint64_t));

            // Two consecutive 1-miss-per-set calls: must evict lane 7 first, then lane 15 second (exact lowest lane!).
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<int32_t> tie_sel((size_t) sel_cap, -1);
                int k = 0;
                for (int s = 0; s < sets; ++s) {
                    const int blk = (60 + pass) * sets + s;
                    for (int j = 0; j < 4; ++j) tie_sel[(size_t) k++] = blk * 4 + j;
                }
                d_sel.put(tie_sel.data(), (size_t) sel_cap * 4);
                d_cnt.put(&k, 4);

                p::set_metal_hk_claim_v2_override_for_test(0);
                const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr1.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent1.as<uint64_t>(), s1.S, nullptr);
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr1.as<int32_t>(),
                                        ring, s1.S, nullptr, m1);

                p::set_metal_hk_claim_v2_override_for_test(1);
                const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent2.as<uint64_t>(), s2.S, nullptr);
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr2.as<int32_t>(),
                                        ring, s2.S, nullptr, m2);
                ck(g::device_synchronize());

                const int expect_lane = (pass == 0) ? 7 : 15;
                auto e1_b = ent1.read<uint8_t>((size_t) slots * sizeof(uint64_t));
                auto e2_b = ent2.read<uint8_t>((size_t) slots * sizeof(uint64_t));
                auto t1_b = d_tr1.read<uint8_t>((size_t) k * 4);
                auto t2_b = d_tr2.read<uint8_t>((size_t) k * 4);
                auto e2_u64 = ent2.read<uint64_t>((size_t) slots);
                bool lane_ok = (m1 == sets && m2 == sets);
                for (int s = 0; s < sets; ++s) {
                    const uint32_t want_tag = uint32_t((60 + pass) * sets + s) + 1u;
                    const uint64_t got_ent = e2_u64[(size_t) (s * 32 + expect_lane)];
                    if (uint32_t(got_ent & 0xFFFFFFFFu) != want_tag) lane_ok = false;
                }
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "%s tie-break pass %d (win_lane=%d) ent[] v1==v2", tag, pass, expect_lane);
                if (!lane_ok) {
                    std::printf("  %-58s FAIL wrong victim lane or m1=%d m2=%d\n", lbl, m1, m2);
                    ++bad;
                } else {
                    bad += compare_bytes_exact(e2_b, e1_b, lbl);
                    std::snprintf(lbl, sizeof(lbl), "%s tie-break pass %d out_ids[] v1==v2", tag, pass);
                    bad += compare_bytes_exact(t2_b, t1_b, lbl);
                }
            }
        }

        // Step 2: 40-step rolling 1-miss-per-set LRU fill + eviction (strictly distinct ages -> 0-byte ent[] & out_ids[] v1==v2)
        p::q4_hk_clear(ent1.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
        p::q4_hk_reset_counters(s1.S, nullptr);
        p::q4_hk_reset_counters(s2.S, nullptr);
        ck(g::device_synchronize());
        {
            int lru_miss_err = 0, lru_ent_err = 0, lru_out_err = 0;
            for (int step = 0; step < 40; ++step) {
                std::vector<int32_t> ssel((size_t) sel_cap, -1);
                int k = 0;
                // Re-touch one previously cached block per set (when step >= 2) + 1 brand-new miss per set
                if (step >= 2) {
                    const int hit_step = step - 2;
                    for (int s = 0; s < sets; ++s) {
                        const int hb = hit_step * sets + s;
                        for (int j = 0; j < 4; ++j) ssel[(size_t) k++] = hb * 4 + j;
                    }
                }
                for (int s = 0; s < sets; ++s) {
                    const int nb = step * sets + s;
                    for (int j = 0; j < 4; ++j) ssel[(size_t) k++] = nb * 4 + j;
                }
                d_sel.put(ssel.data(), (size_t) sel_cap * 4);
                d_cnt.put(&k, 4);

                p::set_metal_hk_claim_v2_override_for_test(0);
                const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr1.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent1.as<uint64_t>(), s1.S, nullptr);
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr1.as<int32_t>(),
                                        ring, s1.S, nullptr, m1);

                p::set_metal_hk_claim_v2_override_for_test(1);
                const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent2.as<uint64_t>(), s2.S, nullptr);
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr2.as<int32_t>(),
                                        ring, s2.S, nullptr, m2);
                ck(g::device_synchronize());
                if (m1 != sets || m2 != sets) ++lru_miss_err;
                auto e1 = ent1.read<uint8_t>((size_t) slots * sizeof(uint64_t));
                auto e2 = ent2.read<uint8_t>((size_t) slots * sizeof(uint64_t));
                if (e1 != e2) ++lru_ent_err;
                auto t1 = d_tr1.read<uint8_t>((size_t) k * 4);
                auto t2 = d_tr2.read<uint8_t>((size_t) k * 4);
                if (t1 != t2) ++lru_out_err;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s 40-step LRU fill+evict ent[]&out_ids[] v1==v2", tag);
            if (lru_miss_err || lru_ent_err || lru_out_err) {
                std::printf("  %-58s FAIL miss=%d ent=%d out=%d\n", lbl, lru_miss_err, lru_ent_err, lru_out_err);
                ++bad;
            } else {
                std::printf("  %-58s PASS 0-byte exact (40 steps)\n", lbl);
            }
        }

        // Step 3: Multi-step drifting workload (8 steps, heavy concurrent evictions + hits + bypass + NVFP4 attend 0-ULP parity)
        p::q4_hk_clear(ent1.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
        p::q4_hk_reset_counters(s1.S, nullptr);
        p::q4_hk_reset_counters(s2.S, nullptr);
        ck(g::device_synchronize());

        const int n_cold_blk = (int) (ring_lo / 4);
        std::vector<int> shared_blk(48);
        for (auto& b : shared_blk) b = (int) (rng() % n_cold_blk);
        std::vector<std::vector<int>> uniq_blk((size_t) rows, std::vector<int>(40));
        for (auto& row : uniq_blk)
            for (auto& b : row) b = (int) (rng() % n_cold_blk);

        int steps_diff_v1 = 0, steps_diff_ref = 0, step0_mismatch = 0, checked_floats = 0;
        unsigned long long sum_m1 = 0, sum_m2 = 0;
        unsigned long long tm1_0 = 0, tb1_0 = 0, tc1_0 = 0, tm2_0 = 0, tb2_0 = 0, tc2_0 = 0;
        p::q4_hk_totals(s1.S, &tm1_0, &tb1_0, &tc1_0);
        p::q4_hk_totals(s2.S, &tm2_0, &tb2_0, &tc2_0);
        for (int step = 0; step < 8; ++step) {
            if (step > 0) {
                for (auto& b : shared_blk)
                    if (rng() % 10 < 5) b = (int) (rng() % n_cold_blk);
                for (auto& row : uniq_blk)
                    for (auto& b : row)
                        if (rng() % 10 < 5) b = (int) (rng() % n_cold_blk);
            }
            std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
            for (int r = 0; r < rows; ++r) {
                int k = 0;
                for (int b : shared_blk)
                    for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
                for (int b : uniq_blk[(size_t) r])
                    for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
                for (int j = -4; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
                cnt[(size_t) r] = k;
            }
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            d_q.put(q.data(), q.size() * 4);
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(cnt.data(), cnt.size() * 4);

            p::set_metal_hk_claim_v2_override_for_test(0);
            const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr1.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent1.as<uint64_t>(), s1.S, nullptr);
            fill_misses_from_file(cf, s1.S, m1, ring, n_cells, {ck1.as<uint8_t>(), cv1.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr1.as<int32_t>(),
                                    ring, s1.S, nullptr, m1);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck1.as<uint8_t>(), cv1.as<uint8_t>(), d_tr1.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out1.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);

            p::set_metal_hk_claim_v2_override_for_test(1);
            const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent2.as<uint64_t>(), s2.S, nullptr);
            fill_misses_from_file(cf, s2.S, m2, ring, n_cells, {ck2.as<uint8_t>(), cv2.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr2.as<int32_t>(),
                                    ring, s2.S, nullptr, m2);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck2.as<uint8_t>(), cv2.as<uint8_t>(), d_tr2.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out2.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);

            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);
            ck(g::device_synchronize());
            sum_m1 += (unsigned long long) m1;
            sum_m2 += (unsigned long long) m2;
            if (step == 0 && m1 != m2) ++step0_mismatch;
            auto o1 = d_out1.read<float>(q.size());
            auto o2 = d_out2.read<float>(q.size());
            auto oref = d_ref.read<float>(q.size());
            for (size_t i = 0; i < oref.size(); ++i, ++checked_floats) {
                if (!std::isfinite(o2[i]) || std::memcmp(&o2[i], &o1[i], 4) != 0) ++steps_diff_v1;
                if (!std::isfinite(o2[i]) || std::memcmp(&o2[i], &oref[i], 4) != 0) ++steps_diff_ref;
            }
        }
        unsigned long long tm1 = 0, tb1 = 0, tc1 = 0, tm2 = 0, tb2 = 0, tc2 = 0;
        p::q4_hk_totals(s1.S, &tm1, &tb1, &tc1);
        p::q4_hk_totals(s2.S, &tm2, &tb2, &tc2);
        const bool totals_ok = (step0_mismatch == 0 && (tm1 - tm1_0) == sum_m1 && (tm2 - tm2_0) == sum_m2 &&
                                (tc1 - tc1_0) == 8 && (tc2 - tc2_0) == 8);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "%s 8-step drifting NVFP4 (v2 vs v1 & ref)", tag);
        if (!totals_ok || steps_diff_v1 != 0 || steps_diff_ref != 0) {
            std::printf("  %-58s FAIL diff_v1=%d diff_ref=%d s0_mis=%d d1=(%llu,%llu) d2=(%llu,%llu)\n",
                        lbl, steps_diff_v1, steps_diff_ref, step0_mismatch, tm1 - tm1_0, tc1 - tc1_0,
                        tm2 - tm2_0, tc2 - tc2_0);
            ++bad;
        } else {
            std::printf("  %-58s PASS 0-ULP (%d floats, v1_miss=%llu, v2_miss=%llu, calls=8)\n",
                        lbl, checked_floats, tm1 - tm1_0, tm2 - tm2_0);
        }
    };

    // (a) Power-of-2 sets=4 (slots=128) and (b) Non-power-of-2 sets=3 (slots=96)
    run_sets_suite(4, "pow2 sets=4 (slots=128)");
    run_sets_suite(3, "non-pow2 sets=3 (slots=96)");

    // (c) Heavy single-set saturation (>32 distinct misses in 1 set -> bypass + bypass overflow counters[2]=2 + err=1 preservation)
    {
        for (const int sets : {4, 3}) {
            const int slots = sets * 32;
            const int bypass = 16;
            const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
            Buffer ck1(vrows * rb), cv1(vrows * rb), ck2(vrows * rb), cv2(vrows * rb);
            init_ring(ck1, cv1);
            init_ring(ck2, cv2);
            Buffer ent1((size_t) slots * sizeof(uint64_t)), ent2((size_t) slots * sizeof(uint64_t));
            p::q4_hk_clear(ent1.as<uint64_t>(), slots, nullptr);
            p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
            HkScratchBufs s1(n_cells, sel_cap / 4 + 2), s2(n_cells, sel_cap / 4 + 2);
            Buffer d_sel((size_t) sel_cap * 4), d_cnt(4), d_tr1((size_t) sel_cap * 4), d_tr2((size_t) sel_cap * 4);
            auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer d_q(q), d_out1(q.size() * 4), d_out2(q.size() * 4), d_ref(q.size() * 4);

            // 44 distinct misses all hashing to target_set -> 32 ways + 12 bypass!
            const int target_set = (sets == 3) ? 1 : 0;
            std::vector<int32_t> sel((size_t) sel_cap, -1);
            int k = 0;
            for (int i = 0; i < 44; ++i) {
                const int b = i * sets + target_set;
                for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
            }
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(&k, 4);

            p::set_metal_hk_claim_v2_override_for_test(0);
            const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                d_tr1.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent1.as<uint64_t>(), s1.S, nullptr);
            fill_misses_from_file(cf, s1.S, m1, ring, n_cells, {ck1.as<uint8_t>(), cv1.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr1.as<int32_t>(),
                                    ring, s1.S, nullptr, m1);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck1.as<uint8_t>(), cv1.as<uint8_t>(), d_tr1.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out1.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);

            p::set_metal_hk_claim_v2_override_for_test(1);
            const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent2.as<uint64_t>(), s2.S, nullptr);
            fill_misses_from_file(cf, s2.S, m2, ring, n_cells, {ck2.as<uint8_t>(), cv2.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr2.as<int32_t>(),
                                    ring, s2.S, nullptr, m2);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck2.as<uint8_t>(), cv2.as<uint8_t>(), d_tr2.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out2.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);

            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);
            ck(g::device_synchronize());
            unsigned long long tm1 = 0, tb1 = 0, tc1 = 0, tm2 = 0, tb2 = 0, tc2 = 0;
            p::q4_hk_totals(s1.S, &tm1, &tb1, &tc1);
            p::q4_hk_totals(s2.S, &tm2, &tb2, &tc2);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "sets=%d single-set sat (44 misses = 32 ways + 12 bypass)", sets);
            if (m1 != 44 || m2 != 44 || tb1 != 12 || tb2 != 12) {
                std::printf("  %-58s FAIL m1=%d m2=%d tb1=%llu tb2=%llu\n", lbl, m1, m2, tb1, tb2);
                ++bad;
            } else {
                bad += compare_bitexact(d_out2.read<float>(q.size()), d_out1.read<float>(q.size()), lbl);
                std::snprintf(lbl, sizeof(lbl), "sets=%d single-set sat v2 vs full GPU ref", sets);
                bad += compare_bitexact(d_out2.read<float>(q.size()), d_ref.read<float>(q.size()), lbl);
            }

            // 50 distinct misses (> 32 + 16 = 48) in 1 set -> MUST trigger bypass overflow counters[2] = 2!
            if (sets == 4) {
                std::vector<int32_t> ovf_sel((size_t) sel_cap, -1);
                int ok = 0;
                for (int i = 0; i < 50; ++i) {
                    const int b = (50 + i) * sets;
                    for (int j = 0; j < 4; ++j) ovf_sel[(size_t) ok++] = b * 4 + j;
                }
                d_sel.put(ovf_sel.data(), ovf_sel.size() * 4);
                d_cnt.put(&ok, 4);
                p::set_metal_hk_claim_v2_override_for_test(1);
                std::string msg;
                try {
                    (void) p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent2.as<uint64_t>(), s2.S, nullptr);
                } catch (const std::runtime_error& e) {
                    msg = e.what();
                }
                if (msg.find("bypass slots exhausted") == std::string::npos) {
                    std::printf("  %-58s FAIL expected bypass overflow, got: %s\n",
                                "claim_v2 bypass overflow (counters[2]=2) throw", msg.c_str());
                    ++bad;
                } else {
                    std::printf("  %-58s PASS threw cleanly (err=2)\n",
                                "claim_v2 bypass overflow (counters[2]=2) throw");
                }

                // Non-throwing overflow_out check + clean recovery
                bool ovf = false;
                const int r_ovf = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                       d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots,
                                                       bypass, ent2.as<uint64_t>(), s2.S, nullptr, &ovf);
                if (r_ovf != -1 || !ovf) {
                    std::printf("  %-58s FAIL expected r=-1 ovf=1, got r=%d ovf=%d\n",
                                "claim_v2 bypass overflow_out adaptive retry", r_ovf, int(ovf));
                    ++bad;
                } else {
                    std::printf("  %-58s PASS returned -1 + ovf=true\n",
                                "claim_v2 bypass overflow_out adaptive retry");
                }
                // Valid follow-up after overflow rollback (no manual clear) must succeed & match ref 0-ULP!
                d_sel.put(sel.data(), sel.size() * 4);
                d_cnt.put(&k, 4);
                const int m_rec = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                       d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots,
                                                       bypass, ent2.as<uint64_t>(), s2.S, nullptr);
                fill_misses_from_file(cf, s2.S, m_rec, ring, n_cells, {ck2.as<uint8_t>(), cv2.as<uint8_t>()});
                p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr2.as<int32_t>(),
                                        ring, s2.S, nullptr, m_rec);
                p::q4_qsa_attend_nvfp4(d_q.as(), ck2.as<uint8_t>(), cv2.as<uint8_t>(), d_tr2.as<int32_t>(), sel_cap,
                                       d_cnt.as<int32_t>(), d_out2.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                       scale, 0, nullptr);
                ck(g::device_synchronize());
                bad += compare_bitexact(d_out2.read<float>(q.size()), d_ref.read<float>(q.size()),
                                        "claim_v2 post-overflow recovery NVFP4 (0-ULP)");

                // Verify err0 != 0 early exit preserves miss_cap overflow (counters[2] == 1) over bypass overflow (2)!
                p::Q4HkScratch small_s = s2.S;
                small_s.miss_cap = 40;
                const int cap_for_40 = 152;
                std::vector<int32_t> mc_sel((size_t) cap_for_40, -1);
                for (int i = 0; i < 45; ++i) mc_sel[(size_t) i] = (i * sets) * 4;
                const int32_t mc_cnt = 45;
                Buffer d_mc_sel(mc_sel.size() * 4), d_mc_cnt(4), d_mc_tr(mc_sel.size() * 4);
                d_mc_sel.put(mc_sel.data(), mc_sel.size() * 4);
                d_mc_cnt.put(&mc_cnt, 4);
                p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
                std::string mc_msg;
                try {
                    (void) p::q4_hk_probe_claim(d_mc_sel.as<int32_t>(), cap_for_40, d_mc_cnt.as<int32_t>(), 1,
                                                d_mc_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, 4,
                                                ent2.as<uint64_t>(), small_s, nullptr);
                } catch (const std::runtime_error& e) {
                    mc_msg = e.what();
                }
                if (mc_msg.find("exceeded miss_cap") == std::string::npos) {
                    std::printf("  %-58s FAIL expected exceeded miss_cap, got: %s\n",
                                "claim_v2 err0!=0 preserves miss_cap (err=1) over err=2", mc_msg.c_str());
                    ++bad;
                } else {
                    std::printf("  %-58s PASS preserved err=1\n",
                                "claim_v2 err0!=0 preserves miss_cap (err=1) over err=2");
                }
            }
        }
    }

    // (d) n_miss == 0 no-op (all hits) leaving ent[] untouched
    {
        const int sets = 4, slots = 128, bypass = 16;
        Buffer ent((size_t) slots * sizeof(uint64_t));
        std::vector<uint64_t> pattern((size_t) slots);
        for (int i = 0; i < slots; ++i) {
            pattern[(size_t) i] = (uint64_t((i % 7) + 1) << 32) | uint64_t(1000 + i);
        }
        ent.put(pattern.data(), pattern.size() * sizeof(uint64_t));
        auto ent_before = ent.read<uint8_t>((size_t) slots * sizeof(uint64_t));

        HkScratchBufs scratch(n_cells, sel_cap / 4 + 2);
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        for (int j = 0; j < 64; ++j) sel[(size_t) j] = (n_cells - ring) + j;
        const int32_t cnt = 64;
        Buffer d_sel(sel.size() * 4), d_cnt(4), d_tr(sel.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(&cnt, 4);

        p::set_metal_hk_claim_v2_override_for_test(1);
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                d_tr.as<int32_t>(), /*ring_lo=*/0, nullptr, 0, 0, ring, slots, bypass,
                                                ent.as<uint64_t>(), scratch.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        ck(g::device_synchronize());
        if (n_miss != 0) {
            std::printf("  %-58s FAIL expected n_miss == 0, got %d\n", "claim_v2 n_miss==0 (ring hits) ent untouched", n_miss);
            ++bad;
        } else {
            bad += compare_bytes_exact(ent.read<uint8_t>((size_t) slots * sizeof(uint64_t)), ent_before,
                                       "claim_v2 n_miss==0 (ring hits) ent untouched");
        }

        // All cold-cache hits (n_miss == 0): probe bumps hit ages to clk, claim_v2 exits cleanly with 0-byte diff vs v1
        Buffer ent_v1((size_t) slots * sizeof(uint64_t)), ent_v2((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent_v1.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(ent_v2.as<uint64_t>(), slots, nullptr);
        HkScratchBufs s_v1(n_cells, sel_cap / 4 + 2), s_v2(n_cells, sel_cap / 4 + 2);
        std::vector<int32_t> cold_sel((size_t) sel_cap, -1);
        int ck_n = 0;
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < 4; ++j) cold_sel[(size_t) ck_n++] = b * 4 + j;
        d_sel.put(cold_sel.data(), cold_sel.size() * 4);
        d_cnt.put(&ck_n, 4);
        // Prime 1 block per set (deterministic way 0 in both v1 and v2)
        p::set_metal_hk_claim_v2_override_for_test(0);
        int p1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                      ring_lo, nullptr, 0, 0, ring, slots, bypass, ent_v1.as<uint64_t>(), s_v1.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, s_v1.S, nullptr, p1);
        p::set_metal_hk_claim_v2_override_for_test(1);
        int p2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                      ring_lo, nullptr, 0, 0, ring, slots, bypass, ent_v2.as<uint64_t>(), s_v2.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, s_v2.S, nullptr, p2);
        // Re-query exact same cold blocks -> n_miss == 0 in both v1 and v2!
        p::set_metal_hk_claim_v2_override_for_test(0);
        int h1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                      ring_lo, nullptr, 0, 0, ring, slots, bypass, ent_v1.as<uint64_t>(), s_v1.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, s_v1.S, nullptr, h1);
        p::set_metal_hk_claim_v2_override_for_test(1);
        int h2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                      ring_lo, nullptr, 0, 0, ring, slots, bypass, ent_v2.as<uint64_t>(), s_v2.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, s_v2.S, nullptr, h2);
        ck(g::device_synchronize());
        if (h1 != 0 || h2 != 0) {
            std::printf("  %-58s FAIL expected 0 cold misses on re-query, got h1=%d h2=%d\n",
                        "claim_v2 n_miss==0 (cold cache hits) ent v1==v2", h1, h2);
            ++bad;
        } else {
            bad += compare_bytes_exact(ent_v2.read<uint8_t>((size_t) slots * sizeof(uint64_t)),
                                       ent_v1.read<uint8_t>((size_t) slots * sizeof(uint64_t)),
                                       "claim_v2 n_miss==0 (cold cache hits) ent v1==v2");
        }
    }
    return bad;
}

// 11. Opt-in sorted merge_keys for QSA prefill V3 MPP (STRATA_METAL_HK_MERGE_KEYS) across NVFP4, Q8_0 & FP16
int test_hk_merge_keys_prefill_v3_parity(std::mt19937& rng) {
    std::printf("\n[Test 6] STRATA_METAL_HK_MERGE_KEYS QSA prefill V3 MPP parity (NVFP4, Q8_0, FP16 + invalid fallback)\n");
    HkToggleGuard guard;
    p::set_metal_hk_claim_tx_override_for_test(0);
    p::set_metal_hk_force_gpu_commit_for_test(false);
    guard.prev_opt = g::metal::optimize();
    guard.restore_opt = true;
    guard.restore_v3 = true;
    guard.restore_a10_fast = true;
    g::metal::set_optimize(true);
    p::metal_detail::set_qsa_prefill_v3_for_test(1);
    p::set_metal_hk_merge_keys_override_for_test(1);
    const bool is_apple10 = p::metal_detail::hw_topo().is_apple10;

    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 1024, rows = 32;
    const int n_cells = 8192, ring = 2048, slack = 64, slots = 2048, bypass = 512;
    const int kv_stride = n_kv * dim;
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring + slack;   // 6208
    const size_t part_floats = 16u << 20;
    Buffer d_part(part_floats * 4);

    auto hk_f32 = rand_vec((size_t) n_cells * kv_stride, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * kv_stride, rng, 0.7f);
    auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
    Buffer d_kf(hk_f32), d_vf(hv_f32), d_q(q);

    // Build strictly ascending logical ids_in (`sel`) with heavy block overlap across adjacent queries (2k, 2k+1)
    // AND straddling `ring_lo` so host-KV translated physical `hk_ids_` is genuinely unsorted!
    const int n_cold_blk = (int) (ring_lo / 4);
    std::vector<int> global_blks(120);
    for (int i = 0; i < (int) global_blks.size(); ++i) global_blks[(size_t) i] = (i * 11 + 3) % n_cold_blk;

    std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> cells;
        cells.reserve(sel_cap);
        for (int b : global_blks)
            for (int j = 0; j < 4; ++j) cells.push_back(b * 4 + j);
        // Pair-shared cold blocks (overlap between query 2k and 2k+1 to heavily stress dup_a/dup_b merging)
        const int pair = r / 2;
        for (int i = 0; i < 40; ++i) {
            const int b = (pair * 53 + i * 7 + 19) % n_cold_blk;
            for (int j = 0; j < 4; ++j) cells.push_back(b * 4 + j);
        }
        // Row-unique cold blocks
        for (int i = 0; i < 24; ++i) {
            const int b = (r * 97 + i * 13 + 5) % n_cold_blk;
            for (int j = 0; j < 4; ++j) cells.push_back(b * 4 + j);
        }
        // Hot ring cells (>= ring_lo) that wrap to low physical indices (< ring), guaranteeing unsorted physical hk_ids_!
        for (int j = 0; j < 16; ++j) cells.push_back((int32_t) (ring_lo + j));
        for (int j = 0; j < 8; ++j) cells.push_back(n_cells - 1 - j);
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        if ((int) cells.size() > sel_cap) cells.resize((size_t) sel_cap);
        for (size_t j = 0; j < cells.size(); ++j) sel[(size_t) r * sel_cap + j] = cells[j];
        cnt[(size_t) r] = (int32_t) cells.size();
    }

    // Build invalid merge_keys variants to verify fail-closed fallback (use_merge = false)
    std::vector<int32_t> bad_unsorted = sel;
    std::vector<int32_t> bad_dup = sel;
    std::vector<int32_t> bad_neg_max = sel;
    for (int r = 0; r < rows; ++r) {
        const size_t base = (size_t) r * sel_cap;
        const int ni = cnt[(size_t) r];
        if (ni >= 4) {
            std::swap(bad_unsorted[base + 2], bad_unsorted[base + 3]);
            bad_dup[base + 1] = bad_dup[base + 0];
            bad_neg_max[base + 0] = -7;
            bad_neg_max[base + (size_t) (ni - 1)] = INT_MAX;
        }
    }

    Buffer d_sel(sel.size() * 4), d_cnt(cnt.size() * 4), d_tr(sel.size() * 4);
    Buffer d_bad_uns(bad_unsorted.size() * 4), d_bad_dup(bad_dup.size() * 4), d_bad_nm(bad_neg_max.size() * 4);
    d_sel.put(sel.data(), sel.size() * 4);
    d_cnt.put(cnt.data(), cnt.size() * 4);
    d_bad_uns.put(bad_unsorted.data(), bad_unsorted.size() * 4);
    d_bad_dup.put(bad_dup.data(), bad_dup.size() * 4);
    d_bad_nm.put(bad_neg_max.data(), bad_neg_max.size() * 4);

    // Valid strictly ascending merge_keys paired with invalid sel_ids sentinels (-1 and INT_MAX):
    // verifies qsa_mpp.metal fails closed cleanly to use_merge=false with zero OOB/NaN and exact ref parity.
    std::vector<int32_t> sel_valid_ext = sel;
    std::vector<int32_t> cnt_ext = cnt;
    for (int r = 0; r < rows; ++r) {
        const size_t base = (size_t) r * sel_cap;
        const int ni = cnt[(size_t) r];
        if (ni + 2 <= sel_cap) {
            sel_valid_ext[base + (size_t) ni] = n_cells + 10;
            sel_valid_ext[base + (size_t) (ni + 1)] = n_cells + 11;
            cnt_ext[(size_t) r] = ni + 2;
        }
    }
    Buffer d_sel_ext(sel_valid_ext.size() * 4), d_cnt_ext(cnt_ext.size() * 4), d_tr_inv(sel.size() * 4);
    d_sel_ext.put(sel_valid_ext.data(), sel_valid_ext.size() * 4);
    d_cnt_ext.put(cnt_ext.data(), cnt_ext.size() * 4);

    auto build_tr_with_invalid_sentinels = [&]() {
        auto tr = d_tr.read<int32_t>(sel.size());
        for (int r = 0; r < rows; ++r) {
            const size_t base = (size_t) r * sel_cap;
            const int ni = cnt[(size_t) r];
            if (ni + 2 <= sel_cap) {
                tr[base + (size_t) ni] = -1;
                tr[base + (size_t) (ni + 1)] = INT_MAX;
            }
        }
        d_tr_inv.put(tr.data(), tr.size() * 4);
    };

    // ring > 0 + merge_keys data: strictly sorted logical keys with heavy pair overlap mapped to unsorted
    // physical indices >= ring_test (256), where equal keys always map to identical physical indices.
    const int ring_test = 256;
    std::vector<int32_t> ring_keys((size_t) rows * sel_cap, -1);
    std::vector<int32_t> ring_phys((size_t) rows * sel_cap, -1);
    std::vector<int32_t> ring_mod((size_t) rows * sel_cap, -1);
    std::vector<int32_t> ring_cnt((size_t) rows, 0);
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> ks;
        ks.reserve(256);
        for (int i = 0; i < 128; ++i) ks.push_back(i * 17 + 3);
        const int pair = r / 2;
        for (int i = 0; i < 40; ++i) ks.push_back((pair * 59 + i * 23 + 11) % 4096);
        for (int i = 0; i < 24; ++i) ks.push_back((r * 83 + i * 29 + 7) % 4096);
        std::sort(ks.begin(), ks.end());
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
        if ((int) ks.size() > sel_cap) ks.resize((size_t) sel_cap);
        for (size_t j = 0; j < ks.size(); ++j) {
            const int32_t k = ks[j];
            const int32_t wrap = ring_test * (1 + ((k * 3) & 7)) + ((k * 73 + 19) % ring_test);
            ring_keys[(size_t) r * sel_cap + j] = k;
            ring_phys[(size_t) r * sel_cap + j] = wrap;
            ring_mod[(size_t) r * sel_cap + j] = wrap % ring_test;
        }
        ring_cnt[(size_t) r] = (int32_t) ks.size();
    }
    Buffer d_rkeys(ring_keys.size() * 4), d_rphys(ring_phys.size() * 4),
           d_rmod(ring_mod.size() * 4), d_rcnt(ring_cnt.size() * 4);
    d_rkeys.put(ring_keys.data(), ring_keys.size() * 4);
    d_rphys.put(ring_phys.data(), ring_phys.size() * 4);
    d_rmod.put(ring_mod.data(), ring_mod.size() * 4);
    d_rcnt.put(ring_cnt.data(), ring_cnt.size() * 4);

    Buffer d_out(q.size() * 4), d_out_raw(q.size() * 4), d_ref(q.size() * 4);
    int bad = 0;

    auto verify_tr_unsorted = [&](const char* fmt_name) {
        auto tr = d_tr.read<int32_t>(sel.size());
        bool any_decrease = false;
        for (int r = 0; r < rows && !any_decrease; ++r) {
            const int ni = cnt[(size_t) r];
            for (int j = 1; j < ni; ++j) {
                if (tr[(size_t) r * sel_cap + j] < tr[(size_t) r * sel_cap + j - 1]) {
                    any_decrease = true;
                    break;
                }
            }
        }
        if (!any_decrease) {
            std::printf("  %-58s FAIL expected translated hk_ids_ to be unsorted\n", fmt_name);
            ++bad;
        }
    };

    const struct {
        const char* name;
        const int32_t* ptr;
    } invalid_cases[3] = {
        {"invalid merge_keys (unsorted)", d_bad_uns.as<int32_t>()},
        {"invalid merge_keys (duplicate)", d_bad_dup.as<int32_t>()},
        {"invalid merge_keys (neg/INT_MAX)", d_bad_nm.as<int32_t>()},
    };

    bool any_v3_executed = false;

    // ---- Format 1: NVFP4 (rows = 32) ----
    {
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
        p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 2, {rb, rb, 0, 0});
        cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

        Buffer ck_b(vrows * rb), cv_b(vrows * rb);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_b.ptr)) + r * rb,
                        static_cast<const uint8_t*>(g::host_view(ref_k.ptr)) + (size_t) c * rb, rb);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_b.ptr)) + r * rb,
                        static_cast<const uint8_t*>(g::host_view(ref_v.ptr)) + (size_t) c * rb, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {ck_b.as<uint8_t>(), cv_b.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        ck(g::device_synchronize());
        verify_tr_unsorted("NVFP4 translated hk_ids_ unsorted");

        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                               scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                               scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
        const bool v3_ran = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
            d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr,
            d_sel.as<int32_t>());
        ck(g::device_synchronize());
        any_v3_executed = any_v3_executed || v3_ran;
        std::printf("  [NVFP4 rows=%d] V3 MPP path: %s\n", rows,
                    v3_ran ? "Metal4 MPP V3 EXECUTED (merge_keys active)"
                           : "SKIPPED (Metal4 MPP unavailable on this host)");
        auto ref_vec = d_ref.read<float>(q.size());
        bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec, "NVFP4 rows=32 public attend (merge_keys ON) vs ref", 5e-5f);
        if (v3_ran) {
            bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec, "NVFP4 rows=32 v3_raw (merge_keys ON) vs ref", 5e-5f);
            // Direct V3-vs-V3 comparison: proves merge_keys ON takes identical use_merge=true tile order as sorted ref (0-ULP)!
            Buffer d_v3_ref(q.size() * 4);
            const bool v3_ref_ok = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
                d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_v3_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr, nullptr);
            ck(g::device_synchronize());
            if (!v3_ref_ok) {
                std::printf("  %-58s FAIL v3_raw ref returned false\n", "NVFP4 rows=32 v3_raw (merge_keys ON) vs v3_raw ref");
                ++bad;
            } else {
                auto v3_ref_vec = d_v3_ref.read<float>(q.size());
                bad += compare_bitexact(d_out_raw.read<float>(q.size()), v3_ref_vec,
                                        "NVFP4 rows=32 v3_raw (merge_keys ON) vs v3_raw ref");
                // P1 reachability under STRATA_METAL_QSA_A10_FAST=1: public attend(rows=32, merge_keys!=nullptr)
                // must reach V3 MPP first (0-ULP vs v3_ref on Apple10) and fall back cleanly when V3 is off!
                p::metal_qsa_a10_fast_set_override(1);
                p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                       d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv,
                                       rows, scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
                ck(g::device_synchronize());
                if (is_apple10) {
                    bad += compare_bitexact(d_out.read<float>(q.size()), v3_ref_vec,
                                            "NVFP4 a10_fast=1 public(merge_keys) hits V3 (0-ULP)");
                } else {
                    bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec,
                                           "NVFP4 a10_fast=1 public(merge_keys) vs ref", 5e-5f);
                }
                p::metal_detail::set_qsa_prefill_v3_for_test(0);
                p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                       d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv,
                                       rows, scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
                ck(g::device_synchronize());
                p::metal_detail::set_qsa_prefill_v3_for_test(1);
                p::metal_qsa_a10_fast_set_override(-1);
                bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec,
                                       "NVFP4 a10_fast=1 V3-off fallback(merge_keys) vs ref", 5e-5f);
            }
        }
        // Odd rows=31 (qt_here == 1 tail tile; verifies keys1==nullptr / ids1==nullptr is never dereferenced)
        {
            const int odd_rows = 31;
            const size_t odd_n = (size_t) odd_rows * n_head * dim;
            p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv,
                                   odd_rows, scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
            ck(g::device_synchronize());
            std::vector<float> ref_odd(ref_vec.begin(), ref_vec.begin() + (ptrdiff_t) odd_n);
            bad += compare_abs_tol(d_out.read<float>(odd_n), ref_odd, "NVFP4 rows=31 odd tail (qt_here==1, merge_keys ON)", 5e-5f);
            if (v3_ran) {
                const bool odd_ok = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
                    d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, odd_rows, scale, 0, nullptr, nullptr,
                    d_sel.as<int32_t>());
                ck(g::device_synchronize());
                if (!odd_ok) {
                    std::printf("  %-58s FAIL v3_raw odd tail returned false\n", "NVFP4 rows=31 v3_raw odd tail (qt_here==1)");
                    ++bad;
                } else {
                    bad += compare_abs_tol(d_out_raw.read<float>(odd_n), ref_odd,
                                           "NVFP4 rows=31 v3_raw odd tail (qt_here==1)", 5e-5f);
                }
            }
        }
        // Fail-closed mutual exclusion: CoW (pfx != nullptr) + non-null merge_keys ignores merge_keys safely
        if (v3_ran) {
            p::metal_detail::set_qsa_v3_cow_for_test(1);
            const int pfx_len = 4096;
            const int sfx_len = n_cells - pfx_len;
            Buffer sfx_k((size_t) sfx_len * rb), sfx_v((size_t) sfx_len * rb);
            std::memcpy(g::host_view(sfx_k.ptr),
                        static_cast<const uint8_t*>(g::host_view(ref_k.ptr)) + (size_t) pfx_len * rb,
                        (size_t) sfx_len * rb);
            std::memcpy(g::host_view(sfx_v.ptr),
                        static_cast<const uint8_t*>(g::host_view(ref_v.ptr)) + (size_t) pfx_len * rb,
                        (size_t) sfx_len * rb);
            std::atomic_thread_fence(std::memory_order_release);
            p::QsaKv2Seg pfx{};
            pfx.k_nvfp4 = ref_k.as<uint8_t>();
            pfx.v_nvfp4 = ref_v.as<uint8_t>();
            pfx.pfx_len = pfx_len;
            const bool cow_ok = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
                d_q.as(), sfx_k.as<uint8_t>(), sfx_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, &pfx,
                d_bad_nm.as<int32_t>());
            ck(g::device_synchronize());
            p::metal_detail::set_qsa_v3_cow_for_test(-1);
            if (!cow_ok) {
                std::printf("  %-58s PASS (CoW V3 pipeline unavailable; skipped)\n",
                            "NVFP4 CoW + merge_keys mutual exclusion");
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec,
                                       "NVFP4 CoW + merge_keys mutual exclusion vs ref", 5e-5f);
            }
        }
        // Invalid merge_keys fail-closed fallback checks
        for (const auto& ic : invalid_cases) {
            p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr, nullptr, ic.ptr);
            ck(g::device_synchronize());
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "NVFP4 %s fallback vs ref", ic.name);
            bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec, lbl, 5e-5f);
            if (v3_ran) {
                const bool ok = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
                    d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                    d_cnt.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0,
                    nullptr, nullptr, ic.ptr);
                ck(g::device_synchronize());
                std::snprintf(lbl, sizeof(lbl), "NVFP4 v3_raw %s fallback vs ref", ic.name);
                if (!ok) {
                    std::printf("  %-58s FAIL v3_raw returned false\n", lbl);
                    ++bad;
                } else {
                    bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec, lbl, 5e-5f);
                }
            }
        }
        // Valid merge_keys + invalid sel_ids (-1 & INT_MAX) fail-closed check & ring > 0 + merge_keys parity check
        if (v3_ran) {
            build_tr_with_invalid_sentinels();
            const bool inv_ok = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
                d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr_inv.as<int32_t>(), sel_cap,
                d_cnt_ext.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0,
                nullptr, nullptr, d_sel_ext.as<int32_t>());
            ck(g::device_synchronize());
            if (!inv_ok) {
                std::printf("  %-58s FAIL v3_raw returned false\n",
                            "NVFP4 valid merge_keys + invalid sel_ids(-1,INT_MAX)");
                ++bad;
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec,
                                       "NVFP4 valid merge_keys + invalid sel_ids(-1,INT_MAX)", 5e-5f);
            }

            // ring > 0 + merge_keys: physical sel_ids >= 256 wrapped modulo ring_test (256)
            Buffer ring_k((size_t) ring_test * rb), ring_v((size_t) ring_test * rb);
            std::memcpy(g::host_view(ring_k.ptr), g::host_view(ref_k.ptr), (size_t) ring_test * rb);
            std::memcpy(g::host_view(ring_v.ptr), g::host_view(ref_v.ptr), (size_t) ring_test * rb);
            std::atomic_thread_fence(std::memory_order_release);
            Buffer d_rref(q.size() * 4);
            p::q4_qsa_attend_nvfp4(d_q.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), d_rmod.as<int32_t>(), sel_cap,
                                   d_rcnt.as<int32_t>(), d_rref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);
            const bool ring_ok = p::metal_detail::q4_qsa_attend_v3_nvfp4_raw(
                d_q.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), d_rphys.as<int32_t>(), sel_cap,
                d_rcnt.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale,
                ring_test, nullptr, nullptr, d_rkeys.as<int32_t>());
            ck(g::device_synchronize());
            if (!ring_ok) {
                std::printf("  %-58s FAIL v3_raw ring>0 returned false\n", "NVFP4 v3_raw ring=256 + merge_keys vs ref");
                ++bad;
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), d_rref.read<float>(q.size()),
                                       "NVFP4 v3_raw ring=256 + merge_keys vs ref", 5e-5f);
            }
        }
    }

    // ---- Format 2: Q8_0 (rows = 32) ----
    {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        Buffer rk_c((size_t) n_cells * crow), rk_s((size_t) n_cells * srow);
        Buffer rv_c((size_t) n_cells * crow), rv_s((size_t) n_cells * srow);
        p::store_q8(d_kf.as(), rk_c.as<int8_t>(), rk_s.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        p::store_q8(d_vf.as(), rv_c.as<int8_t>(), rv_s.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 4, {crow, crow, srow, srow});
        cf.pwrite_exact(g::host_view(rk_c.ptr), (size_t) n_cells * crow, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(rv_c.ptr), (size_t) n_cells * crow, cf.offset(1, 0));
        cf.pwrite_exact(g::host_view(rk_s.ptr), (size_t) n_cells * srow, cf.offset(2, 0));
        cf.pwrite_exact(g::host_view(rv_s.ptr), (size_t) n_cells * srow, cf.offset(3, 0));

        Buffer ck_c(vrows * crow), cv_c(vrows * crow), ck_s(vrows * srow), cv_s(vrows * srow);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_c.ptr)) + r * crow, static_cast<const uint8_t*>(g::host_view(rk_c.ptr)) + (size_t) c * crow, crow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_c.ptr)) + r * crow, static_cast<const uint8_t*>(g::host_view(rv_c.ptr)) + (size_t) c * crow, crow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_s.ptr)) + r * srow, static_cast<const uint8_t*>(g::host_view(rk_s.ptr)) + (size_t) c * srow, srow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_s.ptr)) + r * srow, static_cast<const uint8_t*>(g::host_view(rv_s.ptr)) + (size_t) c * srow, srow);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells,
                              {ck_c.as<uint8_t>(), cv_c.as<uint8_t>(), ck_s.as<uint8_t>(), cv_s.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        ck(g::device_synchronize());
        verify_tr_unsorted("Q8_0 translated hk_ids_ unsorted");

        const p::Kvq8 kq_ref{rk_c.as<int8_t>(), rk_s.as<uint16_t>()};
        const p::Kvq8 vq_ref{rv_c.as<int8_t>(), rv_s.as<uint16_t>()};
        const p::Kvq8 kq_hk{ck_c.as<int8_t>(), ck_s.as<uint16_t>()};
        const p::Kvq8 vq_hk{cv_c.as<int8_t>(), cv_s.as<uint16_t>()};
        p::q4_qsa_attend(d_q.as(), nullptr, nullptr, kq_ref, vq_ref, d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend(d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr,
                         d_sel.as<int32_t>());
        const bool v3_ran = p::metal_detail::q4_qsa_attend_v3_raw(
            d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr,
            d_sel.as<int32_t>());
        ck(g::device_synchronize());
        any_v3_executed = any_v3_executed || v3_ran;
        std::printf("  [Q8_0  rows=%d] V3 MPP path: %s\n", rows,
                    v3_ran ? "Metal4 MPP V3 EXECUTED (merge_keys active)"
                           : "SKIPPED (Metal4 MPP unavailable on this host)");
        auto ref_vec = d_ref.read<float>(q.size());
        bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec, "Q8_0  rows=32 public attend (merge_keys ON) vs ref", 5e-5f);
        if (v3_ran) {
            bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec, "Q8_0  rows=32 v3_raw (merge_keys ON) vs ref", 5e-5f);
            Buffer d_v3_ref(q.size() * 4);
            const bool v3_ref_ok = p::metal_detail::q4_qsa_attend_v3_raw(
                d_q.as(), nullptr, nullptr, kq_ref, vq_ref, d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_v3_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr, nullptr);
            ck(g::device_synchronize());
            if (!v3_ref_ok) {
                std::printf("  %-58s FAIL v3_raw ref returned false\n", "Q8_0  rows=32 v3_raw (merge_keys ON) vs v3_raw ref");
                ++bad;
            } else {
                auto v3_ref_vec = d_v3_ref.read<float>(q.size());
                bad += compare_bitexact(d_out_raw.read<float>(q.size()), v3_ref_vec,
                                        "Q8_0  rows=32 v3_raw (merge_keys ON) vs v3_raw ref");
                p::metal_qsa_a10_fast_set_override(1);
                p::q4_qsa_attend(d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr.as<int32_t>(), sel_cap,
                                 d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                 scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
                ck(g::device_synchronize());
                if (is_apple10) {
                    bad += compare_bitexact(d_out.read<float>(q.size()), v3_ref_vec,
                                            "Q8_0  a10_fast=1 public(merge_keys) hits V3 (0-ULP)");
                } else {
                    bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec,
                                           "Q8_0  a10_fast=1 public(merge_keys) vs ref", 5e-5f);
                }
                p::metal_detail::set_qsa_prefill_v3_for_test(0);
                p::q4_qsa_attend(d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr.as<int32_t>(), sel_cap,
                                 d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                 scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
                ck(g::device_synchronize());
                p::metal_detail::set_qsa_prefill_v3_for_test(1);
                p::metal_qsa_a10_fast_set_override(-1);
                bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec,
                                       "Q8_0  a10_fast=1 V3-off fallback(merge_keys) vs ref", 5e-5f);
            }
        }
        for (const auto& ic : invalid_cases) {
            p::q4_qsa_attend(d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                             d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr,
                             ic.ptr);
            ck(g::device_synchronize());
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "Q8_0  %s fallback vs ref", ic.name);
            bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec, lbl, 5e-5f);
            if (v3_ran) {
                const bool ok = p::metal_detail::q4_qsa_attend_v3_raw(
                    d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr,
                    ic.ptr);
                ck(g::device_synchronize());
                std::snprintf(lbl, sizeof(lbl), "Q8_0  v3_raw %s fallback vs ref", ic.name);
                if (!ok) {
                    std::printf("  %-58s FAIL v3_raw returned false\n", lbl);
                    ++bad;
                } else {
                    bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec, lbl, 5e-5f);
                }
            }
        }
        if (v3_ran) {
            build_tr_with_invalid_sentinels();
            const bool inv_ok = p::metal_detail::q4_qsa_attend_v3_raw(
                d_q.as(), nullptr, nullptr, kq_hk, vq_hk, d_tr_inv.as<int32_t>(), sel_cap, d_cnt_ext.as<int32_t>(),
                d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr,
                d_sel_ext.as<int32_t>());
            ck(g::device_synchronize());
            if (!inv_ok) {
                std::printf("  %-58s FAIL v3_raw returned false\n",
                            "Q8_0  valid merge_keys + invalid sel_ids(-1,INT_MAX)");
                ++bad;
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec,
                                       "Q8_0  valid merge_keys + invalid sel_ids(-1,INT_MAX)", 5e-5f);
            }

            Buffer rk_ring_c((size_t) ring_test * crow), rk_ring_s((size_t) ring_test * srow);
            Buffer rv_ring_c((size_t) ring_test * crow), rv_ring_s((size_t) ring_test * srow);
            std::memcpy(g::host_view(rk_ring_c.ptr), g::host_view(rk_c.ptr), (size_t) ring_test * crow);
            std::memcpy(g::host_view(rk_ring_s.ptr), g::host_view(rk_s.ptr), (size_t) ring_test * srow);
            std::memcpy(g::host_view(rv_ring_c.ptr), g::host_view(rv_c.ptr), (size_t) ring_test * crow);
            std::memcpy(g::host_view(rv_ring_s.ptr), g::host_view(rv_s.ptr), (size_t) ring_test * srow);
            std::atomic_thread_fence(std::memory_order_release);
            const p::Kvq8 kq_ring{rk_ring_c.as<int8_t>(), rk_ring_s.as<uint16_t>()};
            const p::Kvq8 vq_ring{rv_ring_c.as<int8_t>(), rv_ring_s.as<uint16_t>()};
            Buffer d_rref(q.size() * 4);
            p::q4_qsa_attend(d_q.as(), nullptr, nullptr, kq_ring, vq_ring, d_rmod.as<int32_t>(), sel_cap,
                             d_rcnt.as<int32_t>(), d_rref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                             scale, 0, nullptr);
            const bool ring_ok = p::metal_detail::q4_qsa_attend_v3_raw(
                d_q.as(), nullptr, nullptr, kq_ring, vq_ring, d_rphys.as<int32_t>(), sel_cap, d_rcnt.as<int32_t>(),
                d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, ring_test, nullptr, nullptr,
                d_rkeys.as<int32_t>());
            ck(g::device_synchronize());
            if (!ring_ok) {
                std::printf("  %-58s FAIL v3_raw ring>0 returned false\n", "Q8_0  v3_raw ring=256 + merge_keys vs ref");
                ++bad;
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), d_rref.read<float>(q.size()),
                                       "Q8_0  v3_raw ring=256 + merge_keys vs ref", 5e-5f);
            }
        }
    }

    // ---- Format 3: FP16 (rows = 32) ----
    {
        const size_t f16_row = (size_t) kv_stride * sizeof(uint16_t);
        Buffer rk((size_t) n_cells * f16_row), rv((size_t) n_cells * f16_row);
        p::store_f16(d_kf.as(), rk.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        p::store_f16(d_vf.as(), rv.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 2, {f16_row, f16_row, 0, 0});
        cf.pwrite_exact(g::host_view(rk.ptr), (size_t) n_cells * f16_row, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(rv.ptr), (size_t) n_cells * f16_row, cf.offset(1, 0));

        Buffer ck_b(vrows * f16_row), cv_b(vrows * f16_row);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_b.ptr)) + r * f16_row, static_cast<const uint8_t*>(g::host_view(rk.ptr)) + (size_t) c * f16_row, f16_row);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_b.ptr)) + r * f16_row, static_cast<const uint8_t*>(g::host_view(rv.ptr)) + (size_t) c * f16_row, f16_row);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {ck_b.as<uint8_t>(), cv_b.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        ck(g::device_synchronize());
        verify_tr_unsorted("FP16 translated hk_ids_ unsorted");

        p::q4_qsa_attend(d_q.as(), rk.as<uint16_t>(), rv.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_sel.as<int32_t>(),
                         sel_cap, d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                         scale, 0, nullptr);
        p::q4_qsa_attend(d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_tr.as<int32_t>(),
                         sel_cap, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                         scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
        const bool v3_ran = p::metal_detail::q4_qsa_attend_v3_raw(
            d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_tr.as<int32_t>(), sel_cap,
            d_cnt.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr,
            nullptr, d_sel.as<int32_t>());
        ck(g::device_synchronize());
        any_v3_executed = any_v3_executed || v3_ran;
        std::printf("  [FP16  rows=%d] V3 MPP path: %s\n", rows,
                    v3_ran ? "Metal4 MPP V3 EXECUTED (merge_keys active)"
                           : "SKIPPED (Metal4 MPP unavailable on this host)");
        auto ref_vec = d_ref.read<float>(q.size());
        bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec, "FP16  rows=32 public attend (merge_keys ON) vs ref", 5e-5f);
        if (v3_ran) {
            bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec, "FP16  rows=32 v3_raw (merge_keys ON) vs ref", 5e-5f);
            Buffer d_v3_ref(q.size() * 4);
            const bool v3_ref_ok = p::metal_detail::q4_qsa_attend_v3_raw(
                d_q.as(), rk.as<uint16_t>(), rv.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_sel.as<int32_t>(), sel_cap,
                d_cnt.as<int32_t>(), d_v3_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0,
                nullptr, nullptr, nullptr);
            ck(g::device_synchronize());
            if (!v3_ref_ok) {
                std::printf("  %-58s FAIL v3_raw ref returned false\n", "FP16  rows=32 v3_raw (merge_keys ON) vs v3_raw ref");
                ++bad;
            } else {
                auto v3_ref_vec = d_v3_ref.read<float>(q.size());
                bad += compare_bitexact(d_out_raw.read<float>(q.size()), v3_ref_vec,
                                        "FP16  rows=32 v3_raw (merge_keys ON) vs v3_raw ref");
                p::metal_qsa_a10_fast_set_override(1);
                p::q4_qsa_attend(d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                                 d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                                 dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
                ck(g::device_synchronize());
                if (is_apple10) {
                    bad += compare_bitexact(d_out.read<float>(q.size()), v3_ref_vec,
                                            "FP16  a10_fast=1 public(merge_keys) hits V3 (0-ULP)");
                } else {
                    bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec,
                                           "FP16  a10_fast=1 public(merge_keys) vs ref", 5e-5f);
                }
                p::metal_detail::set_qsa_prefill_v3_for_test(0);
                p::q4_qsa_attend(d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                                 d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                                 dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr, d_sel.as<int32_t>());
                ck(g::device_synchronize());
                p::metal_detail::set_qsa_prefill_v3_for_test(1);
                p::metal_qsa_a10_fast_set_override(-1);
                bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec,
                                       "FP16  a10_fast=1 V3-off fallback(merge_keys) vs ref", 5e-5f);
            }
        }
        for (const auto& ic : invalid_cases) {
            p::q4_qsa_attend(d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                             d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                             dim, n_head, n_kv, rows, scale, 0, nullptr, nullptr, ic.ptr);
            ck(g::device_synchronize());
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "FP16  %s fallback vs ref", ic.name);
            bad += compare_abs_tol(d_out.read<float>(q.size()), ref_vec, lbl, 5e-5f);
            if (v3_ran) {
                const bool ok = p::metal_detail::q4_qsa_attend_v3_raw(
                    d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_tr.as<int32_t>(),
                    sel_cap, d_cnt.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                    scale, 0, nullptr, nullptr, ic.ptr);
                ck(g::device_synchronize());
                std::snprintf(lbl, sizeof(lbl), "FP16  v3_raw %s fallback vs ref", ic.name);
                if (!ok) {
                    std::printf("  %-58s FAIL v3_raw returned false\n", lbl);
                    ++bad;
                } else {
                    bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec, lbl, 5e-5f);
                }
            }
        }
        if (v3_ran) {
            build_tr_with_invalid_sentinels();
            const bool inv_ok = p::metal_detail::q4_qsa_attend_v3_raw(
                d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_tr_inv.as<int32_t>(),
                sel_cap, d_cnt_ext.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                scale, 0, nullptr, nullptr, d_sel_ext.as<int32_t>());
            ck(g::device_synchronize());
            if (!inv_ok) {
                std::printf("  %-58s FAIL v3_raw returned false\n",
                            "FP16  valid merge_keys + invalid sel_ids(-1,INT_MAX)");
                ++bad;
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), ref_vec,
                                       "FP16  valid merge_keys + invalid sel_ids(-1,INT_MAX)", 5e-5f);
            }

            Buffer rk_ring((size_t) ring_test * f16_row), rv_ring((size_t) ring_test * f16_row);
            std::memcpy(g::host_view(rk_ring.ptr), g::host_view(rk.ptr), (size_t) ring_test * f16_row);
            std::memcpy(g::host_view(rv_ring.ptr), g::host_view(rv.ptr), (size_t) ring_test * f16_row);
            std::atomic_thread_fence(std::memory_order_release);
            Buffer d_rref(q.size() * 4);
            p::q4_qsa_attend(d_q.as(), rk_ring.as<uint16_t>(), rv_ring.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                             d_rmod.as<int32_t>(), sel_cap, d_rcnt.as<int32_t>(), d_rref.as(), d_part.as(), part_floats,
                             dim, n_head, n_kv, rows, scale, 0, nullptr);
            const bool ring_ok = p::metal_detail::q4_qsa_attend_v3_raw(
                d_q.as(), rk_ring.as<uint16_t>(), rv_ring.as<uint16_t>(), p::Kvq8{}, p::Kvq8{}, d_rphys.as<int32_t>(),
                sel_cap, d_rcnt.as<int32_t>(), d_out_raw.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                scale, ring_test, nullptr, nullptr, d_rkeys.as<int32_t>());
            ck(g::device_synchronize());
            if (!ring_ok) {
                std::printf("  %-58s FAIL v3_raw ring>0 returned false\n", "FP16  v3_raw ring=256 + merge_keys vs ref");
                ++bad;
            } else {
                bad += compare_abs_tol(d_out_raw.read<float>(q.size()), d_rref.read<float>(q.size()),
                                       "FP16  v3_raw ring=256 + merge_keys vs ref", 5e-5f);
            }
        }
    }

    std::printf("  [Test 6 summary] Metal4 MPP V3 + merge_keys: %s (is_apple10=%d)\n",
                any_v3_executed ? "EXECUTED" : "SKIPPED (Metal4 MPP unavailable on this host)",
                int(is_apple10));
    return bad;
}

// 12. Opt-in transactional lossless claim_tx (STRATA_METAL_HK_CLAIM_TX) + UMA/GPU commit parity + zero-wipe rollback + AIMD
int test_claim_tx_zero_wipe_and_parity(std::mt19937& rng) {
    std::printf("\n[Test 7] Transactional lossless claim_tx (STRATA_METAL_HK_CLAIM_TX) parity, zero-wipe & AIMD\n");
    HkToggleGuard guard;
    int bad = 0;

    // 7.0 Default-OFF policy & test override checks
    {
        p::set_metal_hk_claim_tx_override_for_test(-1);
        p::set_metal_hk_force_gpu_commit_for_test(false);
        const char* env_tx = std::getenv("STRATA_METAL_HK_CLAIM_TX");
        if ((!env_tx || !*env_tx) && p::q4_metal_hk_claim_tx_enabled()) {
            std::printf("  %-58s FAIL expected default OFF when env unset\n", "STRATA_METAL_HK_CLAIM_TX default OFF");
            ++bad;
        } else {
            std::printf("  %-58s PASS (enabled=%d)\n", "STRATA_METAL_HK_CLAIM_TX default OFF",
                        int(p::q4_metal_hk_claim_tx_enabled()));
        }
        bool ov_ok = true;
        p::set_metal_hk_claim_tx_override_for_test(1);
        ov_ok = ov_ok && p::q4_metal_hk_claim_tx_enabled();
        p::set_metal_hk_claim_tx_override_for_test(0);
        ov_ok = ov_ok && !p::q4_metal_hk_claim_tx_enabled();
        p::set_metal_hk_claim_tx_override_for_test(-1);
        if (!env_tx || !*env_tx) ov_ok = ov_ok && !p::q4_metal_hk_claim_tx_enabled();
        if (!ov_ok) {
            std::printf("  %-58s FAIL override 1/0/-1 check failed\n", "claim_tx test override (1/0/-1)");
            ++bad;
        } else {
            std::printf("  %-58s PASS\n", "claim_tx test override (1/0/-1)");
        }
    }

    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 512, ring = 256, n_cells = 4096;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring;
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    auto init_ring = [&](Buffer& ck_buf, Buffer& cv_buf) {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(ck_buf.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cv_buf.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    };

    // Strict per-call transactional ent[] commit verifier (permutation-invariant across parallel probe TGs):
    // Verifies that after q4_hk_probe_claim + q4_hk_resolve_unmark + device_synchronize():
    //   (a) Every miss i in [0, n_miss) gets either a strictly distinct cache slot s in [0, slots) with
    //       s / 32 == miss_blk[i] % sets, OR a strictly distinct bypass slot s in [slots, slots + bypass)
    //       with total bypass count == used_bypass.
    //   (b) For every claimed cache slot s, ent_after[s] has exact tag == uint32_t(miss_blk[i]) + 1u and age == clk.
    //   (c) For every non-claimed slot s, tag_after == tag_before and age_after == age_before || age_after == clk.
    auto verify_ent_commit = [](const std::vector<uint64_t>& ent_before, const Buffer& ent_buf,
                                const HkScratchBufs& scr, int n_miss, int used_bypass,
                                int sets, int slots, int bypass) -> int {
        int errs = 0;
        if (n_miss < 0 || used_bypass < 0 || used_bypass > bypass) return 1;
        auto ent_after = ent_buf.read<uint64_t>((size_t) slots);
        auto ctrs = scr.counters.read<int32_t>(16);
        const uint32_t clk = uint32_t(ctrs[13]);
        std::vector<int32_t> m_blk;
        std::vector<int32_t> m_slot;
        if (n_miss > 0) {
            m_blk = scr.miss_blk.read<int32_t>((size_t) n_miss);
            m_slot = scr.miss_slot.read<int32_t>((size_t) n_miss);
        }
        std::vector<int32_t> claimed_blk((size_t) slots, -1);
        std::vector<uint8_t> bp_seen((size_t) bypass, 0);
        int bp_cnt = 0;
        for (int i = 0; i < n_miss; ++i) {
            const int blk = m_blk[(size_t) i];
            const int s = m_slot[(size_t) i];
            if (blk < 0) {
                ++errs;
                continue;
            }
            if (s >= 0 && s < slots) {
                if ((s / 32) != (blk % sets) || claimed_blk[(size_t) s] != -1) {
                    ++errs;
                } else {
                    claimed_blk[(size_t) s] = blk;
                }
            } else if (s >= slots && s < slots + bypass) {
                const int bp_idx = s - slots;
                if (bp_seen[(size_t) bp_idx] != 0) {
                    ++errs;
                } else {
                    bp_seen[(size_t) bp_idx] = 1;
                    ++bp_cnt;
                }
            } else {
                ++errs;
            }
        }
        if (bp_cnt != used_bypass) ++errs;
        for (int s = 0; s < slots; ++s) {
            const uint32_t tag_after = uint32_t(ent_after[(size_t) s] & 0xFFFFFFFFu);
            const uint32_t age_after = uint32_t(ent_after[(size_t) s] >> 32);
            if (claimed_blk[(size_t) s] >= 0) {
                const uint32_t want_tag = uint32_t(claimed_blk[(size_t) s]) + 1u;
                if (tag_after != want_tag || age_after != clk) ++errs;
            } else {
                const uint32_t tag_before = uint32_t(ent_before[(size_t) s] & 0xFFFFFFFFu);
                const uint32_t age_before = uint32_t(ent_before[(size_t) s] >> 32);
                if (tag_after != tag_before) ++errs;
                if (age_after != age_before && age_after != clk) ++errs;
            }
        }
        return errs;
    };

    // 7.1 Multi-step drifting NVFP4 parity (pow2 sets=4 and non-pow2 sets=3):
    // claim_tx (UMA host commit) AND claim_tx (forced GPU commit fallback) vs claim_v1, claim_v2 & full-GPU ref,
    // plus strict per-call ent[] commit verification, deterministic 1-miss-per-set 0-byte ent[] parity, and
    // single-set saturation used_bypass_out verification.
    for (const int sets : {4, 3}) {
        const int slots = sets * 32;
        const int bypass = 32;
        const int rows = 2;
        const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
        Buffer ck1(vrows * rb), cv1(vrows * rb);
        Buffer ck2(vrows * rb), cv2(vrows * rb);
        Buffer cku(vrows * rb), cvu(vrows * rb);
        Buffer ckg(vrows * rb), cvg(vrows * rb);
        init_ring(ck1, cv1);
        init_ring(ck2, cv2);
        init_ring(cku, cvu);
        init_ring(ckg, cvg);

        Buffer ent1((size_t) slots * sizeof(uint64_t));
        Buffer ent2((size_t) slots * sizeof(uint64_t));
        Buffer entu((size_t) slots * sizeof(uint64_t));
        Buffer entg((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent1.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(entu.as<uint64_t>(), slots, nullptr);
        p::q4_hk_clear(entg.as<uint64_t>(), slots, nullptr);
        ck(g::device_synchronize());

        HkScratchBufs s1(n_cells, rows * (sel_cap / 4 + 2));
        HkScratchBufs s2(n_cells, rows * (sel_cap / 4 + 2));
        HkScratchBufs su(n_cells, rows * (sel_cap / 4 + 2));
        HkScratchBufs sg(n_cells, rows * (sel_cap / 4 + 2));

        Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4);
        Buffer d_tr1((size_t) rows * sel_cap * 4), d_tr2((size_t) rows * sel_cap * 4);
        Buffer d_tru((size_t) rows * sel_cap * 4), d_trg((size_t) rows * sel_cap * 4);
        Buffer d_q((size_t) rows * n_head * dim * 4);
        Buffer d_out1((size_t) rows * n_head * dim * 4), d_out2((size_t) rows * n_head * dim * 4);
        Buffer d_outu((size_t) rows * n_head * dim * 4), d_outg((size_t) rows * n_head * dim * 4);
        Buffer d_ref((size_t) rows * n_head * dim * 4);

        // Deterministic 1-miss-per-set exact 0-byte ent[] parity (order of misses across sets cannot alter per-set way)
        {
            std::vector<int32_t> det_sel((size_t) sel_cap, -1);
            int det_k = 0;
            for (int s = 0; s < sets; ++s) {
                for (int j = 0; j < 4; ++j) det_sel[(size_t) det_k++] = s * 4 + j;
            }
            d_sel.put(det_sel.data(), (size_t) sel_cap * 4);
            d_cnt.put(&det_k, 4);

            auto eu_before = entu.read<uint64_t>((size_t) slots);
            auto eg_before = entg.read<uint64_t>((size_t) slots);

            p::set_metal_hk_claim_tx_override_for_test(0);
            p::set_metal_hk_claim_v2_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            int det_bp2 = -1;
            const int det_m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent2.as<uint64_t>(), s2.S, nullptr, nullptr, &det_bp2);
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr2.as<int32_t>(),
                                    ring, s2.S, nullptr, det_m2);

            p::set_metal_hk_claim_v2_override_for_test(0);
            p::set_metal_hk_claim_tx_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            int det_bpu = -1;
            const int det_mu = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tru.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    entu.as<uint64_t>(), su.S, nullptr, nullptr, &det_bpu);
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tru.as<int32_t>(),
                                    ring, su.S, nullptr, det_mu);

            p::set_metal_hk_force_gpu_commit_for_test(true);
            int det_bpg = -1;
            const int det_mg = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_trg.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    entg.as<uint64_t>(), sg.S, nullptr, nullptr, &det_bpg);
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_trg.as<int32_t>(),
                                    ring, sg.S, nullptr, det_mg);
            ck(g::device_synchronize());
            p::set_metal_hk_force_gpu_commit_for_test(false);

            const int vu = verify_ent_commit(eu_before, entu, su, det_mu, det_bpu, sets, slots, bypass);
            const int vg = verify_ent_commit(eg_before, entg, sg, det_mg, det_bpg, sets, slots, bypass);
            auto b_e2 = ent2.read<uint8_t>((size_t) slots * sizeof(uint64_t));
            auto b_eu = entu.read<uint8_t>((size_t) slots * sizeof(uint64_t));
            auto b_eg = entg.read<uint8_t>((size_t) slots * sizeof(uint64_t));
            char dlbl[96];
            std::snprintf(dlbl, sizeof(dlbl), "sets=%d 1-miss/set ent[] tx_uma == tx_gpu == v2", sets);
            if (det_m2 != sets || det_mu != sets || det_mg != sets || det_bp2 != 0 || det_bpu != 0 || det_bpg != 0 ||
                vu != 0 || vg != 0 || b_eu != b_e2 || b_eg != b_e2) {
                std::printf("  %-58s FAIL m=(%d,%d,%d) bp=(%d,%d,%d) v=(%d,%d) eq=(%d,%d)\n",
                            dlbl, det_m2, det_mu, det_mg, det_bp2, det_bpu, det_bpg, vu, vg,
                            int(b_eu == b_e2), int(b_eg == b_e2));
                ++bad;
            } else {
                std::printf("  %-58s PASS 0-byte exact (%d sets)\n", dlbl, sets);
            }

            // Reset cleanly before 8-step drifting suite
            p::q4_hk_clear(ent1.as<uint64_t>(), slots, nullptr);
            p::q4_hk_clear(ent2.as<uint64_t>(), slots, nullptr);
            p::q4_hk_clear(entu.as<uint64_t>(), slots, nullptr);
            p::q4_hk_clear(entg.as<uint64_t>(), slots, nullptr);
            p::q4_hk_reset_counters(s1.S, nullptr);
            p::q4_hk_reset_counters(s2.S, nullptr);
            p::q4_hk_reset_counters(su.S, nullptr);
            p::q4_hk_reset_counters(sg.S, nullptr);
            ck(g::device_synchronize());
        }

        const int n_cold_blk = (int) (ring_lo / 4);
        std::vector<int> shared_blk(48);
        for (auto& b : shared_blk) b = (int) (rng() % n_cold_blk);
        std::vector<std::vector<int>> uniq_blk((size_t) rows, std::vector<int>(40));
        for (auto& row : uniq_blk)
            for (auto& b : row) b = (int) (rng() % n_cold_blk);

        int diff_uma_v1 = 0, diff_uma_v2 = 0, diff_uma_ref = 0;
        int diff_gpu_v1 = 0, diff_gpu_v2 = 0, diff_gpu_ref = 0;
        int ent_uma_err = 0, ent_gpu_err = 0, step0_err = 0, checked_floats = 0;

        for (int step = 0; step < 8; ++step) {
            if (step > 0) {
                for (auto& b : shared_blk)
                    if (rng() % 10 < 5) b = (int) (rng() % n_cold_blk);
                for (auto& row : uniq_blk)
                    for (auto& b : row)
                        if (rng() % 10 < 5) b = (int) (rng() % n_cold_blk);
            }
            std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
            for (int r = 0; r < rows; ++r) {
                int k = 0;
                for (int b : shared_blk)
                    for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
                for (int b : uniq_blk[(size_t) r])
                    for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
                for (int j = -4; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
                cnt[(size_t) r] = k;
            }
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            d_q.put(q.data(), q.size() * 4);
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(cnt.data(), cnt.size() * 4);

            auto eu_before = entu.read<uint64_t>((size_t) slots);
            auto eg_before = entg.read<uint64_t>((size_t) slots);

            // v1
            p::set_metal_hk_claim_tx_override_for_test(0);
            p::set_metal_hk_claim_v2_override_for_test(0);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr1.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent1.as<uint64_t>(), s1.S, nullptr);
            fill_misses_from_file(cf, s1.S, m1, ring, n_cells, {ck1.as<uint8_t>(), cv1.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr1.as<int32_t>(),
                                    ring, s1.S, nullptr, m1);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck1.as<uint8_t>(), cv1.as<uint8_t>(), d_tr1.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out1.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);

            // v2
            p::set_metal_hk_claim_tx_override_for_test(0);
            p::set_metal_hk_claim_v2_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            int bp2 = -1;
            const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent2.as<uint64_t>(), s2.S, nullptr, nullptr, &bp2);
            fill_misses_from_file(cf, s2.S, m2, ring, n_cells, {ck2.as<uint8_t>(), cv2.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr2.as<int32_t>(),
                                    ring, s2.S, nullptr, m2);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck2.as<uint8_t>(), cv2.as<uint8_t>(), d_tr2.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out2.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);

            // claim_tx (UMA host commit)
            p::set_metal_hk_claim_v2_override_for_test(0);
            p::set_metal_hk_claim_tx_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            int bpu = -1;
            const int mu = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_tru.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                entu.as<uint64_t>(), su.S, nullptr, nullptr, &bpu);
            fill_misses_from_file(cf, su.S, mu, ring, n_cells, {cku.as<uint8_t>(), cvu.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tru.as<int32_t>(),
                                    ring, su.S, nullptr, mu);
            p::q4_qsa_attend_nvfp4(d_q.as(), cku.as<uint8_t>(), cvu.as<uint8_t>(), d_tru.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_outu.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);

            // claim_tx (forced GPU commit fallback)
            p::set_metal_hk_claim_v2_override_for_test(0);
            p::set_metal_hk_claim_tx_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(true);
            int bpg = -1;
            const int mg = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                                d_trg.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                entg.as<uint64_t>(), sg.S, nullptr, nullptr, &bpg);
            fill_misses_from_file(cf, sg.S, mg, ring, n_cells, {ckg.as<uint8_t>(), cvg.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_trg.as<int32_t>(),
                                    ring, sg.S, nullptr, mg);
            p::q4_qsa_attend_nvfp4(d_q.as(), ckg.as<uint8_t>(), cvg.as<uint8_t>(), d_trg.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_outg.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);

            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows,
                                   scale, 0, nullptr);
            ck(g::device_synchronize());
            p::set_metal_hk_force_gpu_commit_for_test(false);

            // Step 0 starts from empty cache, so total distinct misses & bypass count are permutation-invariant.
            if (step == 0 && (mu != m2 || mg != m2 || bpu != bp2 || bpg != bp2)) ++step0_err;
            ent_uma_err += verify_ent_commit(eu_before, entu, su, mu, bpu, sets, slots, bypass);
            ent_gpu_err += verify_ent_commit(eg_before, entg, sg, mg, bpg, sets, slots, bypass);

            auto o1 = d_out1.read<float>(q.size());
            auto o2 = d_out2.read<float>(q.size());
            auto ou = d_outu.read<float>(q.size());
            auto og = d_outg.read<float>(q.size());
            auto oref = d_ref.read<float>(q.size());
            for (size_t i = 0; i < oref.size(); ++i, ++checked_floats) {
                if (!std::isfinite(ou[i]) || std::memcmp(&ou[i], &o1[i], 4) != 0) ++diff_uma_v1;
                if (!std::isfinite(ou[i]) || std::memcmp(&ou[i], &o2[i], 4) != 0) ++diff_uma_v2;
                if (!std::isfinite(ou[i]) || std::memcmp(&ou[i], &oref[i], 4) != 0) ++diff_uma_ref;
                if (!std::isfinite(og[i]) || std::memcmp(&og[i], &o1[i], 4) != 0) ++diff_gpu_v1;
                if (!std::isfinite(og[i]) || std::memcmp(&og[i], &o2[i], 4) != 0) ++diff_gpu_v2;
                if (!std::isfinite(og[i]) || std::memcmp(&og[i], &oref[i], 4) != 0) ++diff_gpu_ref;
            }
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "sets=%d claim_tx UMA/GPU commit vs v1/v2/ref & ent[]", sets);
        if (diff_uma_v1 || diff_uma_v2 || diff_uma_ref || diff_gpu_v1 || diff_gpu_v2 || diff_gpu_ref ||
            ent_uma_err || ent_gpu_err || step0_err) {
            std::printf("  %-58s FAIL uma=(%d,%d,%d) gpu=(%d,%d,%d) ent=(%d,%d) s0=%d\n",
                        lbl, diff_uma_v1, diff_uma_v2, diff_uma_ref, diff_gpu_v1, diff_gpu_v2, diff_gpu_ref,
                        ent_uma_err, ent_gpu_err, step0_err);
            ++bad;
        } else {
            std::printf("  %-58s PASS 0-ULP & exact ent[] (%d floats, 8 steps)\n", lbl, checked_floats);
        }

        // Single-set 44-miss saturation with bypass=16: verify used_bypass_out == 12 and per-call ent[] commit exactness!
        {
            const int sat_bypass = 16;
            const size_t svrows = (size_t) ring + 4u * (size_t) (slots + sat_bypass);
            Buffer sc2(svrows * rb), sv2(svrows * rb);
            Buffer scu(svrows * rb), svu(svrows * rb);
            Buffer scg(svrows * rb), svg(svrows * rb);
            init_ring(sc2, sv2);
            init_ring(scu, svu);
            init_ring(scg, svg);
            Buffer se2((size_t) slots * sizeof(uint64_t));
            Buffer seu((size_t) slots * sizeof(uint64_t));
            Buffer seg((size_t) slots * sizeof(uint64_t));
            p::q4_hk_clear(se2.as<uint64_t>(), slots, nullptr);
            p::q4_hk_clear(seu.as<uint64_t>(), slots, nullptr);
            p::q4_hk_clear(seg.as<uint64_t>(), slots, nullptr);
            ck(g::device_synchronize());
            auto seu_before = seu.read<uint64_t>((size_t) slots);
            auto seg_before = seg.read<uint64_t>((size_t) slots);

            HkScratchBufs ss2(n_cells, sel_cap / 4 + 2), ssu(n_cells, sel_cap / 4 + 2), ssg(n_cells, sel_cap / 4 + 2);
            Buffer s_sel((size_t) sel_cap * 4), s_cnt(4);
            Buffer s_tr2((size_t) sel_cap * 4), s_tru((size_t) sel_cap * 4), s_trg((size_t) sel_cap * 4);
            auto sq = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer sd_q(sq), sd_ou(sq.size() * 4), sd_og(sq.size() * 4), sd_ref(sq.size() * 4);

            const int target_set = (sets == 3) ? 1 : 0;
            std::vector<int32_t> sel((size_t) sel_cap, -1);
            int k = 0;
            for (int i = 0; i < 44; ++i) {
                const int b = i * sets + target_set;
                for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
            }
            s_sel.put(sel.data(), sel.size() * 4);
            s_cnt.put(&k, 4);

            p::set_metal_hk_claim_tx_override_for_test(0);
            p::set_metal_hk_claim_v2_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            int bp_v2 = -1;
            const int m_v2 = p::q4_hk_probe_claim(s_sel.as<int32_t>(), sel_cap, s_cnt.as<int32_t>(), 1,
                                                  s_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, sat_bypass,
                                                  se2.as<uint64_t>(), ss2.S, nullptr, nullptr, &bp_v2);
            fill_misses_from_file(cf, ss2.S, m_v2, ring, n_cells, {sc2.as<uint8_t>(), sv2.as<uint8_t>()});
            p::q4_hk_resolve_unmark(s_sel.as<int32_t>(), sel_cap, s_cnt.as<int32_t>(), 1, s_tr2.as<int32_t>(),
                                    ring, ss2.S, nullptr, m_v2);

            p::set_metal_hk_claim_v2_override_for_test(0);
            p::set_metal_hk_claim_tx_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);
            int bp_u = -1;
            const int m_u = p::q4_hk_probe_claim(s_sel.as<int32_t>(), sel_cap, s_cnt.as<int32_t>(), 1,
                                                 s_tru.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, sat_bypass,
                                                 seu.as<uint64_t>(), ssu.S, nullptr, nullptr, &bp_u);
            fill_misses_from_file(cf, ssu.S, m_u, ring, n_cells, {scu.as<uint8_t>(), svu.as<uint8_t>()});
            p::q4_hk_resolve_unmark(s_sel.as<int32_t>(), sel_cap, s_cnt.as<int32_t>(), 1, s_tru.as<int32_t>(),
                                    ring, ssu.S, nullptr, m_u);
            p::q4_qsa_attend_nvfp4(sd_q.as(), scu.as<uint8_t>(), svu.as<uint8_t>(), s_tru.as<int32_t>(), sel_cap,
                                   s_cnt.as<int32_t>(), sd_ou.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);

            p::set_metal_hk_force_gpu_commit_for_test(true);
            int bp_g = -1;
            const int m_g = p::q4_hk_probe_claim(s_sel.as<int32_t>(), sel_cap, s_cnt.as<int32_t>(), 1,
                                                 s_trg.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, sat_bypass,
                                                 seg.as<uint64_t>(), ssg.S, nullptr, nullptr, &bp_g);
            fill_misses_from_file(cf, ssg.S, m_g, ring, n_cells, {scg.as<uint8_t>(), svg.as<uint8_t>()});
            p::q4_hk_resolve_unmark(s_sel.as<int32_t>(), sel_cap, s_cnt.as<int32_t>(), 1, s_trg.as<int32_t>(),
                                    ring, ssg.S, nullptr, m_g);
            p::q4_qsa_attend_nvfp4(sd_q.as(), scg.as<uint8_t>(), svg.as<uint8_t>(), s_trg.as<int32_t>(), sel_cap,
                                   s_cnt.as<int32_t>(), sd_og.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);

            p::q4_qsa_attend_nvfp4(sd_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), s_sel.as<int32_t>(), sel_cap,
                                   s_cnt.as<int32_t>(), sd_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);
            ck(g::device_synchronize());
            p::set_metal_hk_force_gpu_commit_for_test(false);

            const int sat_eu_err = verify_ent_commit(seu_before, seu, ssu, m_u, bp_u, sets, slots, sat_bypass);
            const int sat_eg_err = verify_ent_commit(seg_before, seg, ssg, m_g, bp_g, sets, slots, sat_bypass);
            std::snprintf(lbl, sizeof(lbl), "sets=%d sat 44-miss bp==12 & ent[] exact (uma/gpu)", sets);
            if (m_v2 != 44 || m_u != 44 || m_g != 44 || bp_v2 != 12 || bp_u != 12 || bp_g != 12 ||
                sat_eu_err != 0 || sat_eg_err != 0) {
                std::printf("  %-58s FAIL m=(%d,%d,%d) bp=(%d,%d,%d) ent=(%d,%d)\n",
                            lbl, m_v2, m_u, m_g, bp_v2, bp_u, bp_g, sat_eu_err, sat_eg_err);
                ++bad;
            } else {
                std::printf("  %-58s PASS (m=44, bp=12, exact ent[])\n", lbl);
            }
            auto sref = sd_ref.read<float>(sq.size());
            std::snprintf(lbl, sizeof(lbl), "sets=%d sat attend tx_uma vs ref", sets);
            bad += compare_bitexact(sd_ou.read<float>(sq.size()), sref, lbl);
            std::snprintf(lbl, sizeof(lbl), "sets=%d sat attend tx_gpu vs ref", sets);
            bad += compare_bitexact(sd_og.read<float>(sq.size()), sref, lbl);
        }
    }

    // 7.1b Multi-TG GPU commit (> 256 misses: 300 distinct misses -> grid_div(300, 256) == 2 TGs in q4_hk_commit_kernel)
    {
        const int m_sets = 16, m_slots = m_sets * 32, m_bypass = 32, m_sel_cap = 1280;
        const size_t mvrows = (size_t) ring + 4u * (size_t) (m_slots + m_bypass);
        Buffer mc2(mvrows * rb), mv2(mvrows * rb);
        Buffer mcu(mvrows * rb), mvu(mvrows * rb);
        Buffer mcg(mvrows * rb), mvg(mvrows * rb);
        init_ring(mc2, mv2);
        init_ring(mcu, mvu);
        init_ring(mcg, mvg);
        Buffer me2((size_t) m_slots * sizeof(uint64_t));
        Buffer meu((size_t) m_slots * sizeof(uint64_t));
        Buffer meg((size_t) m_slots * sizeof(uint64_t));
        p::q4_hk_clear(me2.as<uint64_t>(), m_slots, nullptr);
        p::q4_hk_clear(meu.as<uint64_t>(), m_slots, nullptr);
        p::q4_hk_clear(meg.as<uint64_t>(), m_slots, nullptr);
        ck(g::device_synchronize());
        auto meu_before = meu.read<uint64_t>((size_t) m_slots);
        auto meg_before = meg.read<uint64_t>((size_t) m_slots);

        HkScratchBufs ms2(n_cells, m_sel_cap / 4 + 2);
        HkScratchBufs msu(n_cells, m_sel_cap / 4 + 2);
        HkScratchBufs msg(n_cells, m_sel_cap / 4 + 2);
        Buffer m_sel((size_t) m_sel_cap * 4), m_cnt(4);
        Buffer m_tr2((size_t) m_sel_cap * 4), m_tru((size_t) m_sel_cap * 4), m_trg((size_t) m_sel_cap * 4);
        auto mq = rand_vec((size_t) n_head * dim, rng, 0.5f);
        Buffer md_q(mq), md_ou(mq.size() * 4), md_og(mq.size() * 4);
        Buffer md_ohit_u(mq.size() * 4), md_ohit_g(mq.size() * 4), md_ref(mq.size() * 4);

        std::vector<int32_t> sel((size_t) m_sel_cap, -1);
        int k = 0;
        for (int b = 0; b < 300; ++b) {
            for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
        }
        m_sel.put(sel.data(), sel.size() * 4);
        m_cnt.put(&k, 4);

        p::set_metal_hk_claim_tx_override_for_test(0);
        p::set_metal_hk_claim_v2_override_for_test(1);
        p::set_metal_hk_force_gpu_commit_for_test(false);
        int bp_v2 = -1;
        const int m_v2 = p::q4_hk_probe_claim(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1,
                                              m_tr2.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, m_slots, m_bypass,
                                              me2.as<uint64_t>(), ms2.S, nullptr, nullptr, &bp_v2);
        fill_misses_from_file(cf, ms2.S, m_v2, ring, n_cells, {mc2.as<uint8_t>(), mv2.as<uint8_t>()});
        p::q4_hk_resolve_unmark(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1, m_tr2.as<int32_t>(),
                                ring, ms2.S, nullptr, m_v2);

        p::set_metal_hk_claim_v2_override_for_test(0);
        p::set_metal_hk_claim_tx_override_for_test(1);
        p::set_metal_hk_force_gpu_commit_for_test(false);
        int bp_u = -1;
        const int m_u = p::q4_hk_probe_claim(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1,
                                             m_tru.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, m_slots, m_bypass,
                                             meu.as<uint64_t>(), msu.S, nullptr, nullptr, &bp_u);
        fill_misses_from_file(cf, msu.S, m_u, ring, n_cells, {mcu.as<uint8_t>(), mvu.as<uint8_t>()});
        p::q4_hk_resolve_unmark(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1, m_tru.as<int32_t>(),
                                ring, msu.S, nullptr, m_u);
        p::q4_qsa_attend_nvfp4(md_q.as(), mcu.as<uint8_t>(), mvu.as<uint8_t>(), m_tru.as<int32_t>(), m_sel_cap,
                               m_cnt.as<int32_t>(), md_ou.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);

        p::set_metal_hk_force_gpu_commit_for_test(true);
        int bp_g = -1;
        const int m_g = p::q4_hk_probe_claim(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1,
                                             m_trg.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, m_slots, m_bypass,
                                             meg.as<uint64_t>(), msg.S, nullptr, nullptr, &bp_g);
        fill_misses_from_file(cf, msg.S, m_g, ring, n_cells, {mcg.as<uint8_t>(), mvg.as<uint8_t>()});
        p::q4_hk_resolve_unmark(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1, m_trg.as<int32_t>(),
                                ring, msg.S, nullptr, m_g);
        p::q4_qsa_attend_nvfp4(md_q.as(), mcg.as<uint8_t>(), mvg.as<uint8_t>(), m_trg.as<int32_t>(), m_sel_cap,
                               m_cnt.as<int32_t>(), md_og.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);

        p::q4_qsa_attend_nvfp4(md_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), m_sel.as<int32_t>(), m_sel_cap,
                               m_cnt.as<int32_t>(), md_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);
        ck(g::device_synchronize());

        const int m_eu_err = verify_ent_commit(meu_before, meu, msu, m_u, bp_u, m_sets, m_slots, m_bypass);
        const int m_eg_err = verify_ent_commit(meg_before, meg, msg, m_g, bp_g, m_sets, m_slots, m_bypass);
        auto sorted_nonzero_tags = [&](const Buffer& eb) {
            auto vals = eb.read<uint64_t>((size_t) m_slots);
            std::vector<uint32_t> tags;
            tags.reserve(300);
            for (uint64_t e : vals) {
                const uint32_t t = uint32_t(e & 0xFFFFFFFFu);
                if (t != 0u) tags.push_back(t);
            }
            std::sort(tags.begin(), tags.end());
            return tags;
        };
        std::vector<uint32_t> want_tags(300);
        for (uint32_t b = 0; b < 300; ++b) want_tags[b] = b + 1u;
        const auto tags_v2 = sorted_nonzero_tags(me2);
        const auto tags_u = sorted_nonzero_tags(meu);
        const auto tags_g = sorted_nonzero_tags(meg);
        if (m_v2 != 300 || m_u != 300 || m_g != 300 || bp_v2 != 0 || bp_u != 0 || bp_g != 0 ||
            m_eu_err != 0 || m_eg_err != 0 || tags_v2 != want_tags || tags_u != want_tags || tags_g != want_tags) {
            std::printf("  %-58s FAIL m=(%d,%d,%d) bp=(%d,%d,%d) ent=(%d,%d) tags=(%zu,%zu,%zu)\n",
                        "300-miss multi-TG commit exact ent[] & tag sets",
                        m_v2, m_u, m_g, bp_v2, bp_u, bp_g, m_eu_err, m_eg_err,
                        tags_v2.size(), tags_u.size(), tags_g.size());
            ++bad;
        } else {
            std::printf("  %-58s PASS (300 misses, 2 TGs, exact ent[] & tag sets)\n",
                        "300-miss multi-TG commit exact ent[] & tag sets");
        }
        auto mref = md_ref.read<float>(mq.size());
        bad += compare_bitexact(md_ou.read<float>(mq.size()), mref, "300-miss multi-TG attend tx_uma vs ref");
        bad += compare_bitexact(md_og.read<float>(mq.size()), mref, "300-miss multi-TG attend tx_gpu vs ref");

        // Re-query all 300 blocks on BOTH tx_uma & tx_gpu WITHOUT ColdFile reads (proves TG 0 & TG 1 committed validly)
        auto meu_pre_hit = meu.read<uint64_t>((size_t) m_slots);
        auto meg_pre_hit = meg.read<uint64_t>((size_t) m_slots);

        p::set_metal_hk_force_gpu_commit_for_test(false);
        int bp_hit_u = -1;
        const int m_hit_u = p::q4_hk_probe_claim(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1,
                                                 m_tru.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, m_slots, m_bypass,
                                                 meu.as<uint64_t>(), msu.S, nullptr, nullptr, &bp_hit_u);
        p::q4_hk_resolve_unmark(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1, m_tru.as<int32_t>(),
                                ring, msu.S, nullptr, m_hit_u);
        p::q4_qsa_attend_nvfp4(md_q.as(), mcu.as<uint8_t>(), mvu.as<uint8_t>(), m_tru.as<int32_t>(), m_sel_cap,
                               m_cnt.as<int32_t>(), md_ohit_u.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);

        p::set_metal_hk_force_gpu_commit_for_test(true);
        int bp_hit_g = -1;
        const int m_hit_g = p::q4_hk_probe_claim(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1,
                                                 m_trg.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, m_slots, m_bypass,
                                                 meg.as<uint64_t>(), msg.S, nullptr, nullptr, &bp_hit_g);
        p::q4_hk_resolve_unmark(m_sel.as<int32_t>(), m_sel_cap, m_cnt.as<int32_t>(), 1, m_trg.as<int32_t>(),
                                ring, msg.S, nullptr, m_hit_g);
        p::q4_qsa_attend_nvfp4(md_q.as(), mcg.as<uint8_t>(), mvg.as<uint8_t>(), m_trg.as<int32_t>(), m_sel_cap,
                               m_cnt.as<int32_t>(), md_ohit_g.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);
        ck(g::device_synchronize());
        p::set_metal_hk_force_gpu_commit_for_test(false);

        const int hit_eu_err = verify_ent_commit(meu_pre_hit, meu, msu, m_hit_u, bp_hit_u, m_sets, m_slots, m_bypass);
        const int hit_eg_err = verify_ent_commit(meg_pre_hit, meg, msg, m_hit_g, bp_hit_g, m_sets, m_slots, m_bypass);
        if (m_hit_u != 0 || bp_hit_u != 0 || hit_eu_err != 0) {
            std::printf("  %-58s FAIL expected 0 misses on 300-block tx_uma re-query, got m=%d bp=%d err=%d\n",
                        "300-miss multi-TG tx_uma re-query 0-miss & 0-ULP", m_hit_u, bp_hit_u, hit_eu_err);
            ++bad;
        } else {
            bad += compare_bitexact(md_ohit_u.read<float>(mq.size()), mref,
                                    "300-miss multi-TG tx_uma re-query 0-miss & 0-ULP");
        }
        if (m_hit_g != 0 || bp_hit_g != 0 || hit_eg_err != 0) {
            std::printf("  %-58s FAIL expected 0 misses on 300-block tx_gpu re-query, got m=%d bp=%d err=%d\n",
                        "300-miss multi-TG tx_gpu re-query 0-miss & 0-ULP", m_hit_g, bp_hit_g, hit_eg_err);
            ++bad;
        } else {
            bad += compare_bitexact(md_ohit_g.read<float>(mq.size()), mref,
                                    "300-miss multi-TG tx_gpu re-query 0-miss & 0-ULP");
        }
    }

    // 7.2 Forced bypass overflow (err == 2) zero-wipe test + AIMD retry loop
    {
        const int sets = 4, slots = 128, bypass = 16;
        const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
        const size_t mark_words = (size_t(n_cells + 3) / 4 + 8);
        Buffer ck_b(vrows * rb), cv_b(vrows * rb);
        init_ring(ck_b, cv_b);
        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, 8 * (sel_cap / 4 + 2));

        p::set_metal_hk_claim_v2_override_for_test(0);
        p::set_metal_hk_claim_tx_override_for_test(1);
        p::set_metal_hk_force_gpu_commit_for_test(false);

        // Prime 32 valid cached blocks across sets 0, 1, 2, 3 (8 blocks per set)
        std::vector<int32_t> prime_sel((size_t) sel_cap, -1);
        int prime_k = 0;
        for (int i = 0; i < 8; ++i) {
            for (int s = 0; s < sets; ++s) {
                const int b = i * sets + s;
                for (int j = 0; j < 4; ++j) prime_sel[(size_t) prime_k++] = b * 4 + j;
            }
        }
        auto q_prime = rand_vec((size_t) n_head * dim, rng, 0.5f);
        Buffer d_q(q_prime), d_out(q_prime.size() * 4), d_ref(q_prime.size() * 4);
        Buffer d_sel((size_t) sel_cap * 4), d_cnt(4), d_tr((size_t) sel_cap * 4);
        d_sel.put(prime_sel.data(), prime_sel.size() * 4);
        d_cnt.put(&prime_k, 4);

        int prime_bp = -1;
        const int prime_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                    d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                    ent.as<uint64_t>(), scratch.S, nullptr, nullptr, &prime_bp);
        fill_misses_from_file(cf, scratch.S, prime_miss, ring, n_cells, {ck_b.as<uint8_t>(), cv_b.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, prime_miss);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);
        ck(g::device_synchronize());
        auto prime_ref = d_ref.read<float>(q_prime.size());

        auto ent_prime = ent.read<uint64_t>((size_t) slots);
        std::vector<uint32_t> tags_before((size_t) slots);
        int nonzero_tags = 0;
        for (int s = 0; s < slots; ++s) {
            tags_before[(size_t) s] = uint32_t(ent_prime[(size_t) s] & 0xFFFFFFFFu);
            if (tags_before[(size_t) s] != 0u) ++nonzero_tags;
        }
        if (prime_miss != 32 || prime_bp != 0 || nonzero_tags != 32) {
            std::printf("  %-58s FAIL prime_miss=%d bp=%d tags=%d\n",
                        "claim_tx prime 32 blocks across sets 0..3", prime_miss, prime_bp, nonzero_tags);
            ++bad;
        } else {
            std::printf("  %-58s PASS (32 tags primed)\n", "claim_tx prime 32 blocks across sets 0..3");
        }

        // Build forced bypass overflow: 50 new misses hashing to set 0 (> 32 + 16 = 48) PLUS hits in sets 1..3
        std::vector<int32_t> ovf_sel((size_t) sel_cap, -1);
        int ovf_k = 0;
        for (int i = 0; i < 8; ++i) {
            for (int s = 1; s < sets; ++s) {
                const int b = i * sets + s;
                for (int j = 0; j < 4; ++j) ovf_sel[(size_t) ovf_k++] = b * 4 + j;
            }
        }
        for (int i = 0; i < 50; ++i) {
            const int b = (20 + i) * sets;   // all hash to set 0
            for (int j = 0; j < 4; ++j) ovf_sel[(size_t) ovf_k++] = b * 4 + j;
        }

        auto check_zero_wipe_and_requery = [&](const char* label) {
            auto ent_after = ent.read<uint64_t>((size_t) slots);
            int tag_diffs = 0;
            for (int s = 0; s < slots; ++s) {
                const uint32_t t = uint32_t(ent_after[(size_t) s] & 0xFFFFFFFFu);
                if (t != tags_before[(size_t) s]) ++tag_diffs;
            }
            auto marks = scratch.mark.read<int32_t>(mark_words);
            int mark_dirty = 0;
            for (int32_t mv : marks)
                if (mv != 0) ++mark_dirty;
            if (tag_diffs != 0 || mark_dirty != 0) {
                std::printf("  %-58s FAIL tag_diffs=%d mark_dirty=%d\n", label, tag_diffs, mark_dirty);
                ++bad;
            } else {
                std::printf("  %-58s PASS (0 tags wiped, mark[] 100%% zero)\n", label);
            }

            // Immediately re-query all 32 primed blocks WITHOUT re-reading from ColdFile!
            d_sel.put(prime_sel.data(), prime_sel.size() * 4);
            d_cnt.put(&prime_k, 4);
            int hit_bp = -1;
            const int hit_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                      d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                      ent.as<uint64_t>(), scratch.S, nullptr, nullptr, &hit_bp);
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                    ring, scratch.S, nullptr, hit_miss);
            p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                                   scale, 0, nullptr);
            ck(g::device_synchronize());
            char rlbl[96];
            std::snprintf(rlbl, sizeof(rlbl), "%s -> re-query 0-miss & 0-ULP", label);
            if (hit_miss != 0 || hit_bp != 0) {
                std::printf("  %-58s FAIL expected n_miss=0 bp=0, got n_miss=%d bp=%d\n", rlbl, hit_miss, hit_bp);
                ++bad;
            } else {
                bad += compare_bitexact(d_out.read<float>(q_prime.size()), prime_ref, rlbl);
            }
        };

        // 7.2a Non-throwing overflow_out path
        d_sel.put(ovf_sel.data(), ovf_sel.size() * 4);
        d_cnt.put(&ovf_k, 4);
        bool ovf = false;
        int ovf_bp = 99;
        const int r_ovf = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                               d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                               ent.as<uint64_t>(), scratch.S, nullptr, &ovf, &ovf_bp);
        if (r_ovf != -1 || !ovf || ovf_bp != 0) {
            std::printf("  %-58s FAIL expected r=-1 ovf=1 bp=0, got r=%d ovf=%d bp=%d\n",
                        "claim_tx err=2 non-throwing overflow_out", r_ovf, int(ovf), ovf_bp);
            ++bad;
        } else {
            std::printf("  %-58s PASS returned -1 + ovf=true\n", "claim_tx err=2 non-throwing overflow_out");
        }
        check_zero_wipe_and_requery("err=2 (overflow_out)");

        // 7.2b Throwing path (overflow_out == nullptr)
        d_sel.put(ovf_sel.data(), ovf_sel.size() * 4);
        d_cnt.put(&ovf_k, 4);
        int thr_bp = 99;
        std::string err_msg;
        try {
            (void) p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                        d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                        ent.as<uint64_t>(), scratch.S, nullptr, nullptr, &thr_bp);
        } catch (const std::runtime_error& e) {
            err_msg = e.what();
        }
        if (err_msg.find("bypass slots exhausted") == std::string::npos || thr_bp != 0) {
            std::printf("  %-58s FAIL expected bypass throw & bp=0, got bp=%d msg=%s\n",
                        "claim_tx err=2 throwing path", thr_bp, err_msg.c_str());
            ++bad;
        } else {
            std::printf("  %-58s PASS threw bypass slots exhausted\n", "claim_tx err=2 throwing path");
        }
        check_zero_wipe_and_requery("err=2 (throw)");

        // 7.2c Real GPU AIMD retry loop (m=16, step_cap=8 -> overflow -> halve to 4 -> 2 low-bp steps -> recover to 8)
        {
            const int m = 16;
            const size_t hq = (size_t) n_head * dim;
            Buffer ack(vrows * rb), acv(vrows * rb);
            init_ring(ack, acv);
            Buffer aent((size_t) slots * sizeof(uint64_t));
            p::q4_hk_clear(aent.as<uint64_t>(), slots, nullptr);
            HkScratchBufs ascr(n_cells, 8 * (sel_cap / 4 + 2));

            // Prime 24 blocks in sets 1..3
            std::vector<int32_t> ap_sel((size_t) sel_cap, -1);
            int ap_k = 0;
            for (int i = 0; i < 8; ++i) {
                for (int s = 1; s < sets; ++s) {
                    const int b = i * sets + s;
                    for (int j = 0; j < 4; ++j) ap_sel[(size_t) ap_k++] = b * 4 + j;
                }
            }
            Buffer ad_psel(ap_sel.size() * 4), ad_pcnt(4), ad_ptr(ap_sel.size() * 4);
            ad_psel.put(ap_sel.data(), ap_sel.size() * 4);
            ad_pcnt.put(&ap_k, 4);
            const int ap_miss = p::q4_hk_probe_claim(ad_psel.as<int32_t>(), sel_cap, ad_pcnt.as<int32_t>(), 1,
                                                     ad_ptr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                     aent.as<uint64_t>(), ascr.S, nullptr);
            fill_misses_from_file(cf, ascr.S, ap_miss, ring, n_cells, {ack.as<uint8_t>(), acv.as<uint8_t>()});
            p::q4_hk_resolve_unmark(ad_psel.as<int32_t>(), sel_cap, ad_pcnt.as<int32_t>(), 1, ad_ptr.as<int32_t>(),
                                    ring, ascr.S, nullptr, ap_miss);
            ck(g::device_synchronize());
            auto aent_before = aent.read<uint64_t>((size_t) slots);

            // Build 16 rows: rows 0..7 each need 7 distinct set-0 blocks (56 > 48 -> overflow at sm=8; 28 <= 32 at sm=4)
            // plus 4 primed blocks from sets 1..3; rows 8..15 hit primed blocks in sets 1..3 + 1 set-0 block each.
            std::vector<int32_t> msel((size_t) m * sel_cap, -1), mcnt((size_t) m, 0);
            for (int r = 0; r < m; ++r) {
                int k = 0;
                if (r < 8) {
                    for (int t = 0; t < 7; ++t) {
                        const int b = (30 + r * 7 + t) * sets;   // set 0
                        for (int j = 0; j < 4; ++j) msel[(size_t) r * sel_cap + k++] = b * 4 + j;
                    }
                    for (int t = 0; t < 4; ++t) {
                        const int b = ((r + t) % 8) * sets + (1 + (t % 3));   // primed sets 1..3
                        for (int j = 0; j < 4; ++j) msel[(size_t) r * sel_cap + k++] = b * 4 + j;
                    }
                } else {
                    for (int t = 0; t < 8; ++t) {
                        const int b = t * sets + (1 + ((r + t) % 3));   // primed sets 1..3
                        for (int j = 0; j < 4; ++j) msel[(size_t) r * sel_cap + k++] = b * 4 + j;
                    }
                    const int b0 = (30 + (r - 8) * 7) * sets;
                    for (int j = 0; j < 4; ++j) msel[(size_t) r * sel_cap + k++] = b0 * 4 + j;
                }
                mcnt[(size_t) r] = k;
            }
            auto mq = rand_vec((size_t) m * hq, rng, 0.5f);
            Buffer d_mq(mq), d_msel(msel.size() * 4), d_mcnt(mcnt.size() * 4);
            Buffer d_mtr((size_t) 8 * sel_cap * 4);
            Buffer d_mout(mq.size() * 4), d_mref(mq.size() * 4);
            d_msel.put(msel.data(), msel.size() * 4);
            d_mcnt.put(mcnt.data(), mcnt.size() * 4);

            auto aimd = p::Qwen4HkAimdState::init(/*in_read=*/true, /*prefill_rows_cap=*/8, /*max_rows=*/m,
                                                  /*default_rows=*/4);
            int aimd_ovfs = 0, aimd_wiped = 0;
            bool halved_to_4 = false, recovered_to_8 = false, ran_recovered_8 = false;
            for (int sub = 0; sub < m;) {
                const int sm = std::max(1, std::min(aimd.cur_step, m - sub));
                const int32_t* ids_s = d_msel.as<int32_t>() + (size_t) sub * sel_cap;
                const int32_t* cnt_s = d_mcnt.as<int32_t>() + sub;
                bool aovf = false;
                int abp = 0;
                const int amiss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_mtr.as<int32_t>(), ring_lo,
                                                       nullptr, 0, 0, ring, slots, bypass, aent.as<uint64_t>(),
                                                       ascr.S, nullptr, sm > 1 ? &aovf : nullptr, &abp);
                if (amiss < 0 && aovf) {
                    ++aimd_ovfs;
                    // Verify ALL slots (0..slots-1) have zero pre-existing tags wiped and zero leaked tags!
                    auto aent_now = aent.read<uint64_t>((size_t) slots);
                    for (int s = 0; s < slots; ++s) {
                        if (uint32_t(aent_now[(size_t) s] & 0xFFFFFFFFu) !=
                            uint32_t(aent_before[(size_t) s] & 0xFFFFFFFFu)) {
                            ++aimd_wiped;
                        }
                    }
                    aimd.on_overflow(sm);
                    if (aimd.cur_step == 4) halved_to_4 = true;
                    continue;
                }
                if (sub >= 8 && sm == 8) ran_recovered_8 = true;
                fill_misses_from_file(cf, ascr.S, amiss, ring, n_cells, {ack.as<uint8_t>(), acv.as<uint8_t>()});
                p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_mtr.as<int32_t>(), ring, ascr.S, nullptr, amiss);
                p::q4_qsa_attend_nvfp4(d_mq.as() + (size_t) sub * hq, ack.as<uint8_t>(), acv.as<uint8_t>(),
                                       d_mtr.as<int32_t>(), sel_cap, cnt_s, d_mout.as() + (size_t) sub * hq,
                                       d_part.as(), part_floats, dim, n_head, n_kv, sm, scale, 0, nullptr);
                p::q4_qsa_attend_nvfp4(d_mq.as() + (size_t) sub * hq, ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                       ids_s, sel_cap, cnt_s, d_mref.as() + (size_t) sub * hq,
                                       d_part.as(), part_floats, dim, n_head, n_kv, sm, scale, 0, nullptr);
                aimd.on_success(sm, abp, bypass);
                if (halved_to_4 && aimd.cur_step == 8) recovered_to_8 = true;
                sub += sm;
            }
            ck(g::device_synchronize());
            if (aimd_ovfs != 1 || aimd_wiped != 0 || !halved_to_4 || !recovered_to_8 || !ran_recovered_8) {
                std::printf("  %-58s FAIL ovfs=%d wiped=%d half=%d rec=%d ran8=%d\n",
                            "claim_tx AIMD retry (8->ovf->4->4->8, 0-wipe)",
                            aimd_ovfs, aimd_wiped, int(halved_to_4), int(recovered_to_8), int(ran_recovered_8));
                ++bad;
            } else {
                std::printf("  %-58s PASS (8->ovf->4->4->8, 0 tags wiped)\n",
                            "claim_tx AIMD retry (8->ovf->4->4->8, 0-wipe)");
            }
            bad += compare_bitexact(d_mout.read<float>(mq.size()), d_mref.read<float>(mq.size()),
                                    "claim_tx AIMD 16-row NVFP4 attend (0-ULP)");
        }

        // 7.2d Exact clk wraparound self-heal on err == 2 under claim_tx:
        // Synthetic wrapped ages (age = 0xFFFFFFF0u > clk) make all 32 ways look non-evictable -> err == 2 triggers
        // self-heal q4_hk_clear so subsequent claims succeed without deadlock (while normal age <= clk preserves 100%
        // of tags as proven in 7.2a-7.2c).
        {
            Buffer wck(vrows * rb), wcv(vrows * rb);
            init_ring(wck, wcv);
            Buffer went((size_t) slots * sizeof(uint64_t));
            HkScratchBufs wscr(n_cells, sel_cap / 4 + 2);

            std::vector<uint64_t> wrapped((size_t) slots, 0);
            for (int s = 0; s < sets; ++s) {
                for (int w = 0; w < 32; ++w) {
                    const uint32_t blk = uint32_t(w * sets + s);
                    wrapped[(size_t) (s * 32 + w)] = (uint64_t(0xFFFFFFF0u) << 32) | uint64_t(blk + 1u);
                }
            }
            went.put(wrapped.data(), wrapped.size() * sizeof(uint64_t));

            // 17 brand-new misses hashing to set 0: with all 32 ways stuck at age > clk, all 17 spill to bypass (> 16)
            std::vector<int32_t> wsel((size_t) sel_cap, -1);
            int wk = 0;
            for (int i = 0; i < 17; ++i) {
                const int b = (40 + i) * sets;
                for (int j = 0; j < 4; ++j) wsel[(size_t) wk++] = b * 4 + j;
            }
            auto wq = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer wd_q(wq), wd_out(wq.size() * 4), wd_ref(wq.size() * 4);
            Buffer wd_sel(wsel.size() * 4), wd_cnt(4), wd_tr(wsel.size() * 4);
            wd_sel.put(wsel.data(), wsel.size() * 4);
            wd_cnt.put(&wk, 4);

            p::set_metal_hk_claim_v2_override_for_test(0);
            p::set_metal_hk_claim_tx_override_for_test(1);
            p::set_metal_hk_force_gpu_commit_for_test(false);

            bool wovf = false;
            int wbp = 99;
            const int wr1 = p::q4_hk_probe_claim(wd_sel.as<int32_t>(), sel_cap, wd_cnt.as<int32_t>(), 1,
                                                 wd_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                 went.as<uint64_t>(), wscr.S, nullptr, &wovf, &wbp);
            auto went_healed = went.read<uint64_t>((size_t) slots);
            int nonzero_after_heal = 0;
            for (uint64_t e : went_healed)
                if (e != 0u) ++nonzero_after_heal;
            if (wr1 != -1 || !wovf || wbp != 0 || nonzero_after_heal != 0) {
                std::printf("  %-58s FAIL wr1=%d ovf=%d bp=%d nonzero=%d\n",
                            "claim_tx clk wraparound (age > clk) self-heal clear",
                            wr1, int(wovf), wbp, nonzero_after_heal);
                ++bad;
            } else {
                std::printf("  %-58s PASS (err=2 triggered self-heal clear)\n",
                            "claim_tx clk wraparound (age > clk) self-heal clear");
            }

            // Immediate retry of exact same 17-miss query now succeeds cleanly without deadlock!
            bool wovf2 = true;
            int wbp2 = -1;
            const int wr2 = p::q4_hk_probe_claim(wd_sel.as<int32_t>(), sel_cap, wd_cnt.as<int32_t>(), 1,
                                                 wd_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                 went.as<uint64_t>(), wscr.S, nullptr, &wovf2, &wbp2);
            if (wr2 != 17 || wovf2 || wbp2 != 0) {
                std::printf("  %-58s FAIL expected wr2=17 ovf2=0 bp2=0, got wr2=%d ovf2=%d bp2=%d\n",
                            "claim_tx post-wraparound retry succeeds (0-ULP)", wr2, int(wovf2), wbp2);
                ++bad;
            } else {
                fill_misses_from_file(cf, wscr.S, wr2, ring, n_cells, {wck.as<uint8_t>(), wcv.as<uint8_t>()});
                p::q4_hk_resolve_unmark(wd_sel.as<int32_t>(), sel_cap, wd_cnt.as<int32_t>(), 1, wd_tr.as<int32_t>(),
                                        ring, wscr.S, nullptr, wr2);
                p::q4_qsa_attend_nvfp4(wd_q.as(), wck.as<uint8_t>(), wcv.as<uint8_t>(), wd_tr.as<int32_t>(), sel_cap,
                                       wd_cnt.as<int32_t>(), wd_out.as(), d_part.as(), part_floats, dim, n_head, n_kv,
                                       1, scale, 0, nullptr);
                p::q4_qsa_attend_nvfp4(wd_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), wd_sel.as<int32_t>(),
                                       sel_cap, wd_cnt.as<int32_t>(), wd_ref.as(), d_part.as(), part_floats, dim,
                                       n_head, n_kv, 1, scale, 0, nullptr);
                ck(g::device_synchronize());
                bad += compare_bitexact(wd_out.read<float>(wq.size()), wd_ref.read<float>(wq.size()),
                                        "claim_tx post-wraparound retry succeeds (0-ULP)");
            }
        }
    }

    // 7.3 Forced miss_cap overflow (err == 1) zero-wipe test
    {
        const int sets = 4, slots = 128, bypass = 16;
        const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
        const size_t mark_words = (size_t(n_cells + 3) / 4 + 8);
        Buffer ck_b(vrows * rb), cv_b(vrows * rb);
        init_ring(ck_b, cv_b);
        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, sel_cap / 4 + 2);

        p::set_metal_hk_claim_v2_override_for_test(0);
        p::set_metal_hk_claim_tx_override_for_test(1);
        p::set_metal_hk_force_gpu_commit_for_test(false);

        // Prime 16 valid cached blocks across sets 0..3
        std::vector<int32_t> prime_sel((size_t) sel_cap, -1);
        int prime_k = 0;
        for (int i = 0; i < 4; ++i) {
            for (int s = 0; s < sets; ++s) {
                const int b = i * sets + s;
                for (int j = 0; j < 4; ++j) prime_sel[(size_t) prime_k++] = b * 4 + j;
            }
        }
        auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
        Buffer d_q(q), d_out(q.size() * 4), d_ref(q.size() * 4);
        Buffer d_sel((size_t) sel_cap * 4), d_cnt(4), d_tr((size_t) sel_cap * 4);
        d_sel.put(prime_sel.data(), prime_sel.size() * 4);
        d_cnt.put(&prime_k, 4);
        const int pm = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                            d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                            ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, pm, ring, n_cells, {ck_b.as<uint8_t>(), cv_b.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, pm);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);
        ck(g::device_synchronize());
        auto prime_ref = d_ref.read<float>(q.size());

        auto ent_before = ent.read<uint64_t>((size_t) slots);
        std::vector<uint32_t> tags_before((size_t) slots);
        for (int s = 0; s < slots; ++s) tags_before[(size_t) s] = uint32_t(ent_before[(size_t) s] & 0xFFFFFFFFu);

        // Trigger err == 1: small_s.miss_cap = 10, small_sel_cap = 32 (max_miss = 10), 4 primed hits + 12 new misses!
        p::Q4HkScratch small_s = scratch.S;
        small_s.miss_cap = 10;
        const int small_sel_cap = 32;
        std::vector<int32_t> mc_sel((size_t) small_sel_cap, -1);
        int mc_k = 0;
        for (int s = 0; s < 4; ++s) mc_sel[(size_t) mc_k++] = s * 4;           // 4 primed hits
        for (int i = 0; i < 12; ++i) mc_sel[(size_t) mc_k++] = (100 + i) * 4;  // 12 distinct misses (> 10)
        Buffer d_mc_sel(mc_sel.size() * 4), d_mc_cnt(4), d_mc_tr(mc_sel.size() * 4);
        d_mc_sel.put(mc_sel.data(), mc_sel.size() * 4);
        d_mc_cnt.put(&mc_k, 4);

        std::string mc_msg;
        try {
            (void) p::q4_hk_probe_claim(d_mc_sel.as<int32_t>(), small_sel_cap, d_mc_cnt.as<int32_t>(), 1,
                                        d_mc_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                        ent.as<uint64_t>(), small_s, nullptr);
        } catch (const std::runtime_error& e) {
            mc_msg = e.what();
        }
        auto ent_after = ent.read<uint64_t>((size_t) slots);
        int tag_diffs = 0;
        for (int s = 0; s < slots; ++s) {
            if (uint32_t(ent_after[(size_t) s] & 0xFFFFFFFFu) != tags_before[(size_t) s]) ++tag_diffs;
        }
        auto marks = scratch.mark.read<int32_t>(mark_words);
        int mark_dirty = 0;
        for (int32_t mv : marks)
            if (mv != 0) ++mark_dirty;

        if (mc_msg.find("exceeded miss_cap") == std::string::npos || tag_diffs != 0 || mark_dirty != 0) {
            std::printf("  %-58s FAIL tag_diffs=%d mark_dirty=%d msg=%s\n",
                        "claim_tx err=1 (miss_cap) 0-wipe ent[] & clean mark[]", tag_diffs, mark_dirty, mc_msg.c_str());
            ++bad;
        } else {
            std::printf("  %-58s PASS (threw err=1, 0 tags wiped, mark[] zero)\n",
                        "claim_tx err=1 (miss_cap) 0-wipe ent[] & clean mark[]");
        }

        // Re-query primed blocks WITHOUT re-reading from ColdFile -> 0 misses & 0-ULP!
        d_sel.put(prime_sel.data(), prime_sel.size() * 4);
        d_cnt.put(&prime_k, 4);
        const int hm = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                            d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                            ent.as<uint64_t>(), scratch.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, hm);
        p::q4_qsa_attend_nvfp4(d_q.as(), ck_b.as<uint8_t>(), cv_b.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1,
                               scale, 0, nullptr);
        ck(g::device_synchronize());
        if (hm != 0) {
            std::printf("  %-58s FAIL expected 0 misses on post-err=1 re-query, got %d\n",
                        "claim_tx post-err=1 re-query 0-miss & 0-ULP", hm);
            ++bad;
        } else {
            bad += compare_bitexact(d_out.read<float>(q.size()), prime_ref,
                                    "claim_tx post-err=1 re-query 0-miss & 0-ULP");
        }
    }

    // 7.4 n_miss == 0 no-op test with claim_tx=1 leaving ent[] untouched
    {
        const int slots = 128, bypass = 16;
        Buffer ent((size_t) slots * sizeof(uint64_t));
        std::vector<uint64_t> pattern((size_t) slots);
        for (int i = 0; i < slots; ++i) {
            pattern[(size_t) i] = (uint64_t((i % 7) + 1) << 32) | uint64_t(1000 + i);
        }
        ent.put(pattern.data(), pattern.size() * sizeof(uint64_t));
        auto ent_before = ent.read<uint8_t>((size_t) slots * sizeof(uint64_t));

        HkScratchBufs scratch(n_cells, sel_cap / 4 + 2);
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        for (int j = 0; j < 64; ++j) sel[(size_t) j] = (n_cells - ring) + j;
        const int32_t cnt = 64;
        Buffer d_sel(sel.size() * 4), d_cnt(4), d_tr(sel.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(&cnt, 4);

        p::set_metal_hk_claim_v2_override_for_test(0);
        p::set_metal_hk_claim_tx_override_for_test(1);
        p::set_metal_hk_force_gpu_commit_for_test(false);
        int bp = -1;
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                d_tr.as<int32_t>(), /*ring_lo=*/0, nullptr, 0, 0, ring, slots, bypass,
                                                ent.as<uint64_t>(), scratch.S, nullptr, nullptr, &bp);
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        ck(g::device_synchronize());
        if (n_miss != 0 || bp != 0) {
            std::printf("  %-58s FAIL expected n_miss=0 bp=0, got n_miss=%d bp=%d\n",
                        "claim_tx n_miss==0 (ring hits) ent untouched", n_miss, bp);
            ++bad;
        } else {
            bad += compare_bytes_exact(ent.read<uint8_t>((size_t) slots * sizeof(uint64_t)), ent_before,
                                       "claim_tx n_miss==0 (ring hits) ent untouched");
        }
    }

    return bad;
}

// 13. Real Metal GPU parity: QSA partial reject skips ring restore (rewound < kHkSlack) while hk_attend
//     reads clobbered slack-zone rows [61440..61445) cleanly from ColdFile via hk_cache miss with 0-ULP parity.
int test_qsa_partial_reject_skip_restore(std::mt19937& rng) {
    std::printf("\n[Test 9] Metal hk_attend parity after QSA partial reject without ring restore (64K ring=4096)\n");
    p::set_metal_hk_claim_v2_override_for_test(-1);
    p::set_metal_hk_claim_tx_override_for_test(-1);
    p::set_metal_hk_force_gpu_commit_for_test(false);
    int bad = 0;

    const int n_head = 16, n_kv = 2, dim = 256;
    const int ring = 4096, slack = 64, slots = 512, bypass = 128;
    const int sel_cap = 256;
    const int new_pos = 65536, kept = 3, win = 8;
    const int rewound = win - kept;   // 5 < slack (64)
    const int max_pos = 65564;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t kv_stride = (size_t) n_kv * (size_t) dim;
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const float scale = 1.0f / std::sqrt(float(dim));

    // Verify planner decisions match Qwen4::on_keep_truncate() contract.
    {
        std::vector<p::MetalKeepTruncateSlot> qsa10;
        for (int i = 0; i < 10; ++i) qsa10.push_back({i, 4, true, 2051});
        p::MetalKeepTruncateContext ctx{new_pos, kept, win, ring, slack, true, true, true};
        const auto p_qsa = p::plan_metal_keep_truncate(ctx, qsa10.data(), (int) qsa10.size());
        if (p_qsa.action != p::MetalKeepTruncateAction::kNone || p_qsa.restore_slots != 0) {
            std::printf("  %-58s FAIL action=%d restore=%d\n", "QSA-only skip restore plan (64K, rew=5)",
                        (int) p_qsa.action, p_qsa.restore_slots);
            ++bad;
        }
        auto mixed = qsa10;
        mixed.push_back({10, 0, false, 0});   // dense blk.40
        const auto p_mix = p::plan_metal_keep_truncate(ctx, mixed.data(), (int) mixed.size());
        if (p_mix.action != p::MetalKeepTruncateAction::kRestoreSelected || p_mix.restore_slots != 1 ||
            p_mix.c_lo != 61440 || p_mix.c_hi != 61445) {
            std::printf("  %-58s FAIL action=%d restore=%d [%lld,%lld)\n", "10 QSA + 1 dense plan (64K, rew=5)",
                        (int) p_mix.action, p_mix.restore_slots, (long long) p_mix.c_lo, (long long) p_mix.c_hi);
            ++bad;
        }
        p::MetalKeepTruncateContext ctx_big = ctx;
        ctx_big.kept = 0;
        ctx_big.win = slack;
        if (p::plan_metal_keep_truncate(ctx_big, qsa10.data(), (int) qsa10.size()).action !=
            p::MetalKeepTruncateAction::kFullSyncHotRing) {
            std::printf("  %-58s FAIL expected kFullSyncHotRing\n", "large rewind (rewound==kHkSlack) full sync");
            ++bad;
        }
        p::MetalKeepTruncateContext ctx_straddle{ring - 2, 1, 8, ring, slack, true, true, true};
        const auto p_str = p::plan_metal_keep_truncate(ctx_straddle, qsa10.data(), (int) qsa10.size());
        if (p_str.action != p::MetalKeepTruncateAction::kRestoreSelected || p_str.c_lo != 0 || p_str.c_hi != 5) {
            std::printf("  %-58s FAIL action=%d [%lld,%lld)\n", "straddling ring (new_pos<=ring) must restore",
                        (int) p_str.action, (long long) p_str.c_lo, (long long) p_str.c_hi);
            ++bad;
        }
    }

    // Materialize ground-truth NVFP4 KV [0 .. max_pos) in 4096-row chunks (keeps peak scratch small).
    Buffer ref_k((size_t) max_pos * rb), ref_v((size_t) max_pos * rb);
    const int kChunk = 4096;
    Buffer chunk_kf((size_t) kChunk * kv_stride * 4), chunk_vf((size_t) kChunk * kv_stride * 4);
    for (int r0 = 0; r0 < max_pos; r0 += kChunk) {
        const int m = std::min(kChunk, max_pos - r0);
        auto kf = rand_vec((size_t) m * kv_stride, rng, 0.7f);
        auto vf = rand_vec((size_t) m * kv_stride, rng, 0.7f);
        chunk_kf.put(kf.data(), kf.size() * 4);
        chunk_vf.put(vf.data(), vf.size() * 4);
        p::q4_kv_store_nvfp4(chunk_kf.as(), chunk_vf.as(),
                             ref_k.as<uint8_t>() + (size_t) r0 * rb,
                             ref_v.as<uint8_t>() + (size_t) r0 * rb,
                             n_kv, dim, 0, m, nullptr);
        ck(g::device_synchronize());
    }

    ColdFile cf;
    cf.open(max_pos, 2, {rb, rb, 0, 0});
    // Persist [0 .. new_pos) into cold file (matches store_ring's cold_before_write before verify wrap).
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) new_pos * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) new_pos * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(cache_k.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cache_v.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = new_pos - ring; c < new_pos; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    // Speculative verify partial reject: write 5 rejected garbage rows at [65536..65541), clobbering physical ring
    // slots [0..5) (which held logical rows [61440..61445)). Deliberately DO NOT restore the QSA ring!
    auto bad_kf = rand_vec(16u * kv_stride, rng, 3.0f);
    auto bad_vf = rand_vec(16u * kv_stride, rng, 3.0f);
    Buffer d_bad_kf(bad_kf), d_bad_vf(bad_vf);
    p::q4_kv_store_nvfp4(d_bad_kf.as(), d_bad_vf.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                         n_kv, dim, new_pos, rewound, nullptr, ring);
    ck(g::device_synchronize());

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(max_pos, sel_cap / 4 + 2);
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);
    Buffer d_q((size_t) n_head * dim * 4), d_out((size_t) n_head * dim * 4), d_ref((size_t) n_head * dim * 4);
    Buffer d_sel((size_t) sel_cap * 4), d_cnt(4), d_tr((size_t) sel_cap * 4);

    int total_diff = 0, total_checked = 0, step0_miss = 0, total_miss = 0;
    for (int pos = new_pos; pos <= 65560; ++pos) {
        // Also simulate a second un-restored partial reject mid-stream at pos == 65544 (kept=2, win=8, rewound=6):
        // clobbers ring slots [10..16) (logical [61450..61456)) without restoring QSA ring!
        if (pos == 65544) {
            p::q4_kv_store_nvfp4(d_bad_kf.as(), d_bad_vf.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                 n_kv, dim, pos + 2, 6, nullptr, ring);
            ck(g::device_synchronize());
        }
        // Write the true accepted row at `pos` into the hot ring (and persist to cold file).
        {
            auto* ck_h = static_cast<uint8_t*>(g::host_view(cache_k.ptr));
            auto* cv_h = static_cast<uint8_t*>(g::host_view(cache_v.ptr));
            const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
            const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
            const size_t r = (size_t) (pos % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) pos * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) pos * rb, rb);
            std::atomic_thread_fence(std::memory_order_release);
            cf.pwrite_exact(rk_h + (size_t) pos * rb, rb, cf.offset(0, pos));
            cf.pwrite_exact(rv_h + (size_t) pos * rb, rb, cf.offset(1, pos));
        }

        const int64_t ring_lo = (int64_t) (pos + 1) - ring + slack;
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        // 1. Explicitly select clobbered logical rows [61440..61445) AND [61448..61456) -> MUST hit ColdFile/hk_cache!
        for (int c = 61440; c < 61456; ++c) sel[(size_t) k++] = c;
        // 2. Straddle ring_lo (both cold < ring_lo and hot >= ring_lo).
        for (int j = -4; j < 4; ++j) sel[(size_t) k++] = (int32_t) (ring_lo + j);
        // 3. Newest hot-ring rows including the just-written row `pos`.
        for (int j = 7; j >= 0; --j) sel[(size_t) k++] = pos - j;
        // 4. Distinct cold blocks across [0 .. 60000) (gcd(113, 15000) == 1 guarantees uniqueness).
        for (int bi = 0; bi < 32; ++bi) {
            const int blk = ((pos - new_pos) * 31 + bi * 113) % 15000;
            for (int j = 0; j < 4; ++j) sel[(size_t) k++] = blk * 4 + j;
        }
        auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
        d_q.put(q.data(), q.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(&k, 4);

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1,
                                                d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                                ent.as<uint64_t>(), scratch.S, nullptr);
        if (pos == new_pos) step0_miss = n_miss;
        total_miss += n_miss;
        fill_misses_from_file(cf, scratch.S, n_miss, ring, max_pos, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);

        p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
        ck(g::device_synchronize());

        auto got = d_out.read<float>(q.size());
        auto ref = d_ref.read<float>(q.size());
        for (size_t i = 0; i < ref.size(); ++i, ++total_checked) {
            if (!std::isfinite(got[i]) || std::memcmp(&got[i], &ref[i], 4) != 0) ++total_diff;
        }
    }
    const bool ok = (total_diff == 0 && step0_miss > 0 && total_miss > 0);
    std::printf("  %-58s %s (%d floats, diff=%d, step0_miss=%d, total_miss=%d)\n",
                "hk_attend 65536..65560 un-restored QSA partial reject",
                ok ? "PASS" : "FAIL", total_checked, total_diff, step0_miss, total_miss);
    if (!ok) ++bad;
    return bad;
}

}  // namespace

int main() {
    std::printf("=== PolyStrata Metal Lossless File-Backed Host-KV Parity & Lifecycle Tests ===\n");
    if (!p::q4_hk_supported()) {
        std::fprintf(stderr, "FAIL: q4_hk_supported() returned false on Metal\n");
        return 1;
    }
    std::mt19937 rng(0x51A7A2Au);
    int bad = 0;
    bad += test_ring_only_hits(rng);
    bad += test_mixed_drifting_nvfp4(rng);
    bad += test_set_associative_lru_and_bypass(rng);
    bad += test_multirow_and_gated(rng);
    bad += test_q8_and_fp16_formats(rng);
    bad += test_sparse_file_lifecycle(rng);
    bad += test_draft_gap_truncate_and_sparse_reclaim(rng);
    bad += test_metal_kv_option_validation();
    bad += test_k8v4_store_parity(rng);
    bad += test_claim_v2_parity_and_edges(rng);
    bad += test_hk_merge_keys_prefill_v3_parity(rng);
    bad += test_claim_tx_zero_wipe_and_parity(rng);
    bad += test_qsa_partial_reject_skip_restore(rng);

    std::printf("\n=== Summary: %s (bad=%d) ===\n", bad == 0 ? "ALL PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
