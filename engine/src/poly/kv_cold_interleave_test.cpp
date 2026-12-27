// src/poly/kv_cold_interleave_test.cpp - Unit tests for KvColdLayout (planar vs compact
// row-interleaved), VM-page gap-coalescing miss-run planner, real-file equivalence across
// flush/restore/zero/checkpoint/hk_attend, and verified Apple9 tier + tri-state env policy.
#include "kv_cold_layout.hpp"
#include "../../metal/src/poly/hw_topo.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace strata::poly;
using namespace strata::poly::metal_detail;

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL kv_cold_interleave_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

// Deterministic byte value for (layer, plane, row, byte_index) so any cross-layer,
// cross-plane, or cross-row corruption is caught immediately.
uint8_t pattern_byte(int layer, int plane, int64_t row, size_t col) noexcept {
    uint64_t h = (uint64_t) (layer + 1) * 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t) (plane + 3) * 0xBF58476D1CE4E5B9ULL;
    h ^= (uint64_t) (row + 17) * 0x94D049BB133111EBULL;
    h ^= (uint64_t) (col + 5) * 0x517CC1B727220A95ULL;
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33);
    uint8_t b = (uint8_t) (h & 0xFFu);
    return b == 0xA5u ? 0x5Au : b;   // avoid colliding with sentinel 0xA5
}

void fill_plane_row(uint8_t* dst, int layer, int plane, int64_t row, size_t rb) noexcept {
    for (size_t c = 0; c < rb; ++c) dst[c] = pattern_byte(layer, plane, row, c);
}

// Cross-platform cold-KV file wrapper: uses an unlinked real mkstemp fd + pread/pwrite on POSIX
// (matching Qwen4::kv_cold_open) and a byte-identical backing vector on Windows.
class TestColdFile {
public:
    explicit TestColdFile(int64_t bytes) : size_(bytes) {
#if !defined(_WIN32)
        const char* tmpdir = std::getenv("TMPDIR");
        if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
        std::string tmpl(tmpdir);
        if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
        tmpl += "polystrata-kv-test-XXXXXX";
        std::vector<char> path(tmpl.begin(), tmpl.end());
        path.push_back('\0');
        fd_ = ::mkstemp(path.data());
        if (fd_ < 0) throw std::runtime_error("mkstemp failed");
        if (::unlink(path.data()) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("unlink failed");
        }
        if (::ftruncate(fd_, (off_t) bytes) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("ftruncate failed");
        }
#else
        buf_.assign((size_t) bytes, 0);
#endif
    }

    ~TestColdFile() {
#if !defined(_WIN32)
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    TestColdFile(const TestColdFile&) = delete;
    TestColdFile& operator=(const TestColdFile&) = delete;

    void pread_all(void* dst, size_t len, int64_t off) {
        if (len == 0) return;
        if (off < 0 || off + (int64_t) len > size_) throw std::runtime_error("pread out of range");
        ++pread_calls_;
#if !defined(_WIN32)
        auto* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd_, p + done, len - done, (off_t) (off + (int64_t) done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed");
            }
            if (r == 0) throw std::runtime_error("pread unexpected EOF");
            done += (size_t) r;
        }
#else
        std::memcpy(dst, buf_.data() + off, len);
#endif
    }

    void pwrite_all(const void* src, size_t len, int64_t off) {
        if (len == 0) return;
        if (off < 0 || off + (int64_t) len > size_) throw std::runtime_error("pwrite out of range");
        ++pwrite_calls_;
#if !defined(_WIN32)
        const auto* p = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(fd_, p + done, len - done, (off_t) (off + (int64_t) done));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pwrite failed");
            }
            if (w == 0) throw std::runtime_error("pwrite short write");
            done += (size_t) w;
        }
#else
        std::memcpy(buf_.data() + off, src, len);
#endif
    }

    int pread_calls() const noexcept { return pread_calls_; }
    void reset_counts() noexcept { pread_calls_ = 0; pwrite_calls_ = 0; }

private:
    int64_t size_ = 0;
    int pread_calls_ = 0;
    int pwrite_calls_ = 0;
#if !defined(_WIN32)
    int fd_ = -1;
#else
    std::vector<uint8_t> buf_;
#endif
};

// Mirrors Qwen4's cold KV operations (both planar and interleaved) over TestColdFile.
struct ColdKvHarness {
    KvColdLayout layout;
    TestColdFile file;
    int ring = 0;
    int64_t max_ctx = 0;
    std::vector<int64_t> written_hi;

    ColdKvHarness(int n_layers, int64_t ctx, int ring_rows, int n_planes, const size_t* rb, bool interleaved)
        : layout([&] {
              KvColdLayout l;
              l.init(n_layers, ctx, n_planes, rb, interleaved);
              return l;
          }()),
          file(layout.file_bytes),
          ring(ring_rows),
          max_ctx(ctx),
          written_hi((size_t) n_layers, 0) {}

    void write_interleaved(int layer, int64_t row0, int64_t n_rows, const uint8_t* const* plane_src) {
        std::vector<uint8_t> bounce(std::min<size_t>((size_t) n_rows, KvColdLayout::kChunkRows) * layout.row_stride);
        for (int64_t done = 0; done < n_rows; ) {
            const size_t m = std::min<size_t>((size_t) (n_rows - done), KvColdLayout::kChunkRows);
            const uint8_t* src_p[4] = {};
            for (int p = 0; p < layout.n_planes; ++p) {
                src_p[p] = plane_src[p] + (size_t) done * layout.row_bytes[(size_t) p];
            }
            layout.pack_rows(src_p, m, bounce.data());
            file.pwrite_all(bounce.data(), m * layout.row_stride, layout.row_offset(layer, row0 + done));
            done += (int64_t) m;
        }
    }

    void read_interleaved(int layer, int64_t row0, int64_t n_rows, uint8_t* const* plane_dst) {
        std::vector<uint8_t> bounce(std::min<size_t>((size_t) n_rows, KvColdLayout::kChunkRows) * layout.row_stride);
        for (int64_t done = 0; done < n_rows; ) {
            const size_t m = std::min<size_t>((size_t) (n_rows - done), KvColdLayout::kChunkRows);
            file.pread_all(bounce.data(), m * layout.row_stride, layout.row_offset(layer, row0 + done));
            uint8_t* dst_p[4] = {};
            for (int p = 0; p < layout.n_planes; ++p) {
                dst_p[p] = plane_dst[p]
                    ? (plane_dst[p] + (size_t) done * layout.row_bytes[(size_t) p])
                    : nullptr;
            }
            layout.unpack_rows(bounce.data(), m, dst_p);
            done += (int64_t) m;
        }
    }

    void flush_ring_range(int layer, int64_t lo, int64_t hi, const uint8_t* const* ring_base) {
        if (lo >= hi) return;
        if (layout.interleaved) {
            for (int64_t r = lo; r < hi; ) {
                const int p0 = (int) (r % ring);
                const int64_t m = std::min<int64_t>(hi - r, (int64_t) (ring - p0));
                const uint8_t* src_p[4] = {};
                for (int p = 0; p < layout.n_planes; ++p) {
                    src_p[p] = ring_base[p] + (size_t) p0 * layout.row_bytes[(size_t) p];
                }
                write_interleaved(layer, r, m, src_p);
                r += m;
            }
        } else {
            for (int p = 0; p < layout.n_planes; ++p) {
                const size_t rb = layout.row_bytes[(size_t) p];
                for (int64_t r = lo; r < hi; ) {
                    const int p0 = (int) (r % ring);
                    const int64_t m = std::min<int64_t>(hi - r, (int64_t) (ring - p0));
                    file.pwrite_all(ring_base[p] + (size_t) p0 * rb, (size_t) m * rb,
                                    layout.plane_offset(layer, p, r));
                    r += m;
                }
            }
        }
        written_hi[(size_t) layer] = std::max(written_hi[(size_t) layer], hi);
    }

    void restore_ring_range(int layer, int64_t r_lo, int64_t r_hi, uint8_t* const* ring_base) {
        if (r_hi <= r_lo) return;
        if (layout.interleaved) {
            for (int64_t r = r_lo; r < r_hi; ) {
                const int p0 = (int) (r % ring);
                const int64_t m = std::min<int64_t>(r_hi - r, (int64_t) (ring - p0));
                uint8_t* dst_p[4] = {};
                for (int p = 0; p < layout.n_planes; ++p) {
                    dst_p[p] = ring_base[p] + (size_t) p0 * layout.row_bytes[(size_t) p];
                }
                read_interleaved(layer, r, m, dst_p);
                r += m;
            }
        } else {
            for (int p = 0; p < layout.n_planes; ++p) {
                const size_t rb = layout.row_bytes[(size_t) p];
                for (int64_t r = r_lo; r < r_hi; ) {
                    const int p0 = (int) (r % ring);
                    const int64_t m = std::min<int64_t>(r_hi - r, (int64_t) (ring - p0));
                    file.pread_all(ring_base[p] + (size_t) p0 * rb, (size_t) m * rb,
                                   layout.plane_offset(layer, p, r));
                    r += m;
                }
            }
        }
    }

    void zero_rows(int layer, int64_t from, int64_t to) {
        const int64_t z_to = std::min(to, written_hi[(size_t) layer]);
        if (z_to <= from) return;
        static const std::array<uint8_t, 65536> zeros{};
        if (layout.interleaved) {
            size_t rem = (size_t) (z_to - from) * layout.row_stride;
            int64_t off = layout.row_offset(layer, from);
            while (rem > 0) {
                const size_t chunk = std::min(rem, zeros.size());
                file.pwrite_all(zeros.data(), chunk, off);
                off += (int64_t) chunk;
                rem -= chunk;
            }
            return;
        }
        for (int p = 0; p < layout.n_planes; ++p) {
            const size_t rb = layout.row_bytes[(size_t) p];
            size_t rem = (size_t) (z_to - from) * rb;
            int64_t off = layout.plane_offset(layer, p, from);
            while (rem > 0) {
                const size_t chunk = std::min(rem, zeros.size());
                file.pwrite_all(zeros.data(), chunk, off);
                off += (int64_t) chunk;
                rem -= chunk;
            }
        }
    }

    void stage_read(int layer, int64_t row0, int64_t m, uint8_t* const* stage_dst) {
        if (m <= 0) return;
        if (layout.interleaved) {
            read_interleaved(layer, row0, m, stage_dst);
            return;
        }
        for (int p = 0; p < layout.n_planes; ++p) {
            const size_t rb = layout.row_bytes[(size_t) p];
            file.pread_all(stage_dst[p], (size_t) m * rb, layout.plane_offset(layer, p, row0));
        }
    }

    // External checkpoint save order:
    //   2-plane (NVFP4/FP16): [p0 (K), p1 (V)]
    //   4-plane (Q8_0):       [p0 (k_codes), p2 (k_scales), p1 (v_codes), p3 (v_scales)]
    void checkpoint_save(int layer, int64_t first, int64_t n, uint8_t* dst) {
        if (layout.n_planes == 2) {
            const size_t bytes = (size_t) n * layout.row_bytes[0];
            if (layout.interleaved) {
                uint8_t* plane_dst[2] = {dst, dst + bytes};
                read_interleaved(layer, first, n, plane_dst);
            } else {
                file.pread_all(dst, bytes, layout.plane_offset(layer, 0, first));
                file.pread_all(dst + bytes, bytes, layout.plane_offset(layer, 1, first));
            }
        } else {
            const size_t cbytes = (size_t) n * layout.row_bytes[0];
            const size_t sbytes = (size_t) n * layout.row_bytes[2];
            if (layout.interleaved) {
                uint8_t* plane_dst[4] = {
                    dst,
                    dst + cbytes + sbytes,
                    dst + cbytes,
                    dst + 2 * cbytes + sbytes,
                };
                read_interleaved(layer, first, n, plane_dst);
            } else {
                file.pread_all(dst, cbytes, layout.plane_offset(layer, 0, first));
                file.pread_all(dst + cbytes, sbytes, layout.plane_offset(layer, 2, first));
                file.pread_all(dst + cbytes + sbytes, cbytes, layout.plane_offset(layer, 1, first));
                file.pread_all(dst + 2 * cbytes + sbytes, sbytes, layout.plane_offset(layer, 3, first));
            }
        }
    }

    void checkpoint_load(int layer, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        if (layout.n_planes == 2) {
            const size_t rb = layout.row_bytes[0];
            const size_t sk = (size_t) (first - from) * rb;
            const size_t all = (size_t) count * rb;
            const size_t bytes = (size_t) n * rb;
            if (layout.interleaved) {
                const uint8_t* plane_src[2] = {src + sk, src + all + sk};
                write_interleaved(layer, first, n, plane_src);
            } else {
                file.pwrite_all(src + sk, bytes, layout.plane_offset(layer, 0, first));
                file.pwrite_all(src + all + sk, bytes, layout.plane_offset(layer, 1, first));
            }
        } else {
            const size_t crow = layout.row_bytes[0];
            const size_t srow = layout.row_bytes[2];
            const uint8_t* kc = src + (size_t) (first - from) * crow; src += (size_t) count * crow;
            const uint8_t* ks = src + (size_t) (first - from) * srow; src += (size_t) count * srow;
            const uint8_t* vc = src + (size_t) (first - from) * crow; src += (size_t) count * crow;
            const uint8_t* vs = src + (size_t) (first - from) * srow;
            if (layout.interleaved) {
                const uint8_t* plane_src[4] = {kc, vc, ks, vs};
                write_interleaved(layer, first, n, plane_src);
            } else {
                file.pwrite_all(kc, (size_t) n * crow, layout.plane_offset(layer, 0, first));
                file.pwrite_all(ks, (size_t) n * srow, layout.plane_offset(layer, 2, first));
                file.pwrite_all(vc, (size_t) n * crow, layout.plane_offset(layer, 1, first));
                file.pwrite_all(vs, (size_t) n * srow, layout.plane_offset(layer, 3, first));
            }
        }
        written_hi[(size_t) layer] = std::max(written_hi[(size_t) layer], first + n);
    }

    // Mirrors Qwen4::hk_attend() miss-run coalescing and slot scatter.
    void hk_fill_misses(int layer, std::vector<KvColdMissItem> items, uint8_t* const* cache_base) {
        const int n_miss = (int) items.size();
        if (n_miss <= 0) return;
        if (n_miss >= 2) {
            std::sort(items.begin(), items.end(), [](const KvColdMissItem& a, const KvColdMissItem& b) {
                return a.blk < b.blk;
            });
        }
        std::vector<KvColdMissRun> runs;
        build_kv_cold_miss_runs(items.data(), n_miss, (size_t) 4 * layout.row_stride, layout.interleaved, runs);
        std::vector<uint8_t> bounce;
        for (const KvColdMissRun& run : runs) {
            const int32_t first_blk = items[(size_t) run.start].blk;
            const int32_t last_blk = items[(size_t) (run.start + run.len - 1)].blk;
            const int64_t run_row0 = (int64_t) first_blk * 4;
            const int64_t span_rows = std::min<int64_t>(
                (int64_t) (last_blk - first_blk + 1) * 4, max_ctx - run_row0);
            if (span_rows <= 0) continue;
            if (layout.interleaved) {
                const size_t need = (size_t) span_rows * layout.row_stride;
                if (bounce.size() < need) bounce.resize(need);
                file.pread_all(bounce.data(), need, layout.row_offset(layer, run_row0));
                for (int k = 0; k < run.len; ++k) {
                    const KvColdMissItem it = items[(size_t) (run.start + k)];
                    const int64_t b_row0 = (int64_t) it.blk * 4;
                    const int64_t b_rows = std::min<int64_t>(4, max_ctx - b_row0);
                    if (b_rows <= 0) continue;
                    const size_t rel_row = (size_t) (b_row0 - run_row0);
                    const size_t dst_row = (size_t) ring + (size_t) it.slot * 4;
                    uint8_t* slot_dst[4] = {};
                    for (int p = 0; p < layout.n_planes; ++p) {
                        slot_dst[p] = cache_base[p] + dst_row * layout.row_bytes[(size_t) p];
                    }
                    layout.unpack_rows(bounce.data() + rel_row * layout.row_stride, (size_t) b_rows, slot_dst);
                }
            } else if (run.len == 1) {
                const KvColdMissItem it = items[(size_t) run.start];
                const int64_t row0 = (int64_t) it.blk * 4;
                const int64_t rows = std::min<int64_t>(4, max_ctx - row0);
                if (rows <= 0) continue;
                const size_t dst_row = (size_t) ring + (size_t) it.slot * 4;
                for (int p = 0; p < layout.n_planes; ++p) {
                    const size_t rb = layout.row_bytes[(size_t) p];
                    file.pread_all(cache_base[p] + dst_row * rb, (size_t) rows * rb,
                                   layout.plane_offset(layer, p, row0));
                }
            } else {
                for (int p = 0; p < layout.n_planes; ++p) {
                    const size_t rb = layout.row_bytes[(size_t) p];
                    const size_t need = (size_t) span_rows * rb;
                    if (bounce.size() < need) bounce.resize(need);
                    file.pread_all(bounce.data(), need, layout.plane_offset(layer, p, run_row0));
                    for (int k = 0; k < run.len; ++k) {
                        const KvColdMissItem it = items[(size_t) (run.start + k)];
                        const int64_t b_row0 = (int64_t) it.blk * 4;
                        const int64_t b_rows = std::min<int64_t>(4, max_ctx - b_row0);
                        if (b_rows <= 0) continue;
                        const size_t src_off = (size_t) (b_row0 - run_row0) * rb;
                        const size_t dst_row = (size_t) ring + (size_t) it.slot * 4;
                        std::memcpy(cache_base[p] + dst_row * rb, bounce.data() + src_off, (size_t) b_rows * rb);
                    }
                }
            }
        }
    }
};

void test_layout_init_and_zero_growth() {
    struct FmtCase {
        const char* name;
        int n_planes;
        std::array<size_t, 4> rb;
        size_t expected_row_stride;
    };
    const FmtCase cases[] = {
        {"NVFP4", 2, {288, 288, 0, 0}, 576},
        {"FP16",  2, {1024, 1024, 0, 0}, 2048},
        {"Q8_0",  4, {512, 512, 32, 32}, 1088},
    };
    const int64_t ctx_list[] = {100, 103, 4097, 65536, 262144};
    for (const FmtCase& fc : cases) {
        for (int64_t ctx : ctx_list) {
            KvColdLayout planar, inter;
            planar.init(10, ctx, fc.n_planes, fc.rb.data(), false);
            inter.init(10, ctx, fc.n_planes, fc.rb.data(), true);

            CHECK(!planar.interleaved);
            CHECK(inter.interleaved);
            CHECK(inter.n_planes == fc.n_planes);
            CHECK(inter.row_stride == fc.expected_row_stride);
            CHECK(planar.row_stride == fc.expected_row_stride);
            CHECK((inter.layer_stride & 4095) == 0);
            CHECK((planar.layer_stride & 4095) == 0);
            CHECK(inter.file_bytes == 10 * inter.layer_stride);
            CHECK(planar.file_bytes == 10 * planar.layer_stride);
            // Zero file growth invariant: compact interleaved is always <= planar.
            CHECK(inter.file_bytes <= planar.file_bytes);

            // Check in-row plane offsets sum cleanly to row_stride.
            size_t acc = 0;
            for (int p = 0; p < fc.n_planes; ++p) {
                CHECK(inter.plane_in_row[(size_t) p] == acc);
                CHECK(inter.row_bytes[(size_t) p] == fc.rb[(size_t) p]);
                acc += fc.rb[(size_t) p];
            }
            CHECK(acc == inter.row_stride);
            CHECK(inter.row_offset(3, 17) == 3 * inter.layer_stride + 17 * (int64_t) inter.row_stride);
        }
    }

    // Qwen4-35B-A3B 256K NVFP4 exact size match: 0 B growth.
    const size_t nv4_rb[2] = {288, 288};
    KvColdLayout p256, i256;
    p256.init(11, 262144, 2, nv4_rb, false);
    i256.init(11, 262144, 2, nv4_rb, true);
    CHECK(i256.row_stride == 576);
    CHECK(4 * i256.row_stride == 2304);
    CHECK(i256.file_bytes == p256.file_bytes);
}

void test_miss_run_planner() {
    std::vector<KvColdMissRun> runs;

    // Empty / null
    build_kv_cold_miss_runs(nullptr, 0, 2304, true, runs);
    CHECK(runs.empty());

    // Single item
    {
        const KvColdMissItem items[] = {{7, 0}};
        build_kv_cold_miss_runs(items, 1, 2304, true, runs);
        CHECK(runs.size() == 1 && runs[0].start == 0 && runs[0].len == 1);
    }

    // Pure contiguous: 32 blocks merged, 33rd splits (both interleaved and legacy).
    {
        std::vector<KvColdMissItem> items(33);
        for (int i = 0; i < 33; ++i) items[(size_t) i] = {100 + i, i};
        for (bool gap_on : {false, true}) {
            build_kv_cold_miss_runs(items.data(), 33, 2304, gap_on, runs);
            CHECK(runs.size() == 2);
            CHECK(runs[0].start == 0 && runs[0].len == 32);
            CHECK(runs[1].start == 32 && runs[1].len == 1);
        }
    }

    // Gap <= 5 within <= 16 KiB: blk = {10, 12, 16} -> span = 7 blks * 2304 = 16128 <= 16384 -> 1 run.
    {
        const KvColdMissItem items[] = {{10, 0}, {12, 1}, {16, 2}};
        build_kv_cold_miss_runs(items, 3, 2304, true, runs);
        CHECK(runs.size() == 1);
        CHECK(runs[0].start == 0 && runs[0].len == 3);

        // Legacy mode (allow_gap_coalesce=false) must NEVER merge any gap >= 2.
        build_kv_cold_miss_runs(items, 3, 2304, false, runs);
        CHECK(runs.size() == 3);
        CHECK(runs[0].start == 0 && runs[0].len == 1);
        CHECK(runs[1].start == 1 && runs[1].len == 1);
        CHECK(runs[2].start == 2 && runs[2].len == 1);
    }

    // Span > 16 KiB splits cleanly: blk = {10, 12, 17} -> 8 * 2304 = 18432 > 16384 -> 2 runs.
    {
        const KvColdMissItem items[] = {{10, 0}, {12, 1}, {17, 2}};
        build_kv_cold_miss_runs(items, 3, 2304, true, runs);
        CHECK(runs.size() == 2);
        CHECK(runs[0].start == 0 && runs[0].len == 2);
        CHECK(runs[1].start == 2 && runs[1].len == 1);
    }

    // Gap > 5 splits cleanly: blk = {10, 16} -> step = 6 -> 2 runs.
    {
        const KvColdMissItem items[] = {{10, 0}, {16, 1}};
        build_kv_cold_miss_runs(items, 2, 2304, true, runs);
        CHECK(runs.size() == 2);
        CHECK(runs[0].start == 0 && runs[0].len == 1);
        CHECK(runs[1].start == 1 && runs[1].len == 1);
    }

    // Exact gap boundary step == 5 within 16 KiB: blk = {10, 15} -> span 6 * 2304 = 13824 -> 1 run.
    {
        const KvColdMissItem items[] = {{10, 0}, {15, 1}};
        build_kv_cold_miss_runs(items, 2, 2304, true, runs);
        CHECK(runs.size() == 1);
        CHECK(runs[0].start == 0 && runs[0].len == 2);
    }

    // Once a run contains a gap, trailing contiguous blocks still obey the 16 KiB cap.
    {
        const KvColdMissItem items[] = {{10, 0}, {12, 1}, {13, 2}, {14, 3}, {15, 4}, {16, 5}, {17, 6}};
        build_kv_cold_miss_runs(items, 7, 2304, true, runs);
        CHECK(runs.size() == 2);
        CHECK(runs[0].start == 0 && runs[0].len == 6);   // blks 10..16, span 7 = 16128 B
        CHECK(runs[1].start == 6 && runs[1].len == 1);   // blk 17 would make span 8 = 18432 B
    }

    // Long contiguous run (> 7 blks) followed by a gap must NOT absorb the gap past 16 KiB.
    {
        const KvColdMissItem items[] = {
            {10, 0}, {11, 1}, {12, 2}, {13, 3}, {14, 4}, {15, 5}, {16, 6}, {17, 7}, {19, 8},
        };
        build_kv_cold_miss_runs(items, 9, 2304, true, runs);
        CHECK(runs.size() == 2);
        CHECK(runs[0].start == 0 && runs[0].len == 8);
        CHECK(runs[1].start == 8 && runs[1].len == 1);
    }

    // Duplicate blk (step == 0) stays inside run without advancing span.
    {
        const KvColdMissItem items[] = {{10, 0}, {12, 1}, {12, 2}, {16, 3}};
        build_kv_cold_miss_runs(items, 4, 2304, true, runs);
        CHECK(runs.size() == 1);
        CHECK(runs[0].start == 0 && runs[0].len == 4);
    }

    // FP16 (block_bytes = 8192): max span is 2 blks (16384 B); gap >= 2 creates span >= 3 > 2, so never gap-merges.
    {
        const KvColdMissItem items[] = {{10, 0}, {12, 1}, {13, 2}};
        build_kv_cold_miss_runs(items, 3, 8192, true, runs);
        CHECK(runs.size() == 2);
        CHECK(runs[0].start == 0 && runs[0].len == 1);
        CHECK(runs[1].start == 1 && runs[1].len == 2);
    }

    // Q8_0 (block_bytes = 4352): max span is 3 blks (13056 <= 16384); step=2 merges, span=4 splits.
    {
        const KvColdMissItem items[] = {{20, 0}, {22, 1}, {23, 2}};
        build_kv_cold_miss_runs(items, 3, 4352, true, runs);
        CHECK(runs.size() == 2);
        CHECK(runs[0].start == 0 && runs[0].len == 2);   // blks 20..22, span 3 = 13056 B
        CHECK(runs[1].start == 2 && runs[1].len == 1);   // blk 23 would make span 4 = 17408 B
    }

    // Degenerate block_bytes == 0 disables gap merge safely.
    {
        const KvColdMissItem items[] = {{10, 0}, {12, 1}};
        build_kv_cold_miss_runs(items, 2, 0, true, runs);
        CHECK(runs.size() == 2);
    }
}

void run_real_file_equivalence_for_format(const char* label, int n_planes, const size_t* rb) {
    (void) label;
    constexpr int kLayers = 3;
    constexpr int kRing = 256;
    // Deliberately non-multiple of 4 (1303 % 4 == 3) and > 512 so chunking + partial last block are both tested.
    constexpr int64_t kMaxCtx = 1303;
    constexpr int kCacheSlots = 64;

    ColdKvHarness planar(kLayers, kMaxCtx, kRing, n_planes, rb, false);
    ColdKvHarness inter(kLayers, kMaxCtx, kRing, n_planes, rb, true);

    // 1. Ring flush with wraparound, unaligned ranges, and multi-chunk (> 512 row) ranges across multiple layers.
    std::array<std::vector<uint8_t>, 4> ring_buf;
    const uint8_t* ring_cptr[4] = {};
    uint8_t* ring_ptr[4] = {};
    for (int p = 0; p < n_planes; ++p) {
        ring_buf[(size_t) p].resize((size_t) kRing * rb[p]);
        ring_ptr[p] = ring_buf[(size_t) p].data();
        ring_cptr[p] = ring_ptr[p];
    }

    // Write rows [0..kMaxCtx) in awkward unaligned batches crossing ring wraparound boundaries.
    const std::pair<int64_t, int64_t> flush_ranges[] = {
        {0, 173},
        {173, 419},     // crosses ring=256 wraparound
        {419, 670},     // crosses ring=512 wraparound
        {670, 926},     // exactly 256 rows (full ring wrap)
        {926, 1180},    // crosses 1024 wraparound
        {1180, kMaxCtx},// ends on non-4-aligned max_ctx=1303
    };
    for (int layer = 0; layer < kLayers; ++layer) {
        for (auto [lo, hi] : flush_ranges) {
            for (int64_t r = lo; r < hi; ++r) {
                const int slot = (int) (r % kRing);
                for (int p = 0; p < n_planes; ++p) {
                    fill_plane_row(ring_ptr[p] + (size_t) slot * rb[p], layer, p, r, rb[p]);
                }
            }
            planar.flush_ring_range(layer, lo, hi, ring_cptr);
            inter.flush_ring_range(layer, lo, hi, ring_cptr);
        }
    }

    // Also test a single > 512-row contiguous flush (ring=700) to exercise the 512-row bounce chunk loop.
    {
        ColdKvHarness p_big(1, 1200, 700, n_planes, rb, false);
        ColdKvHarness i_big(1, 1200, 700, n_planes, rb, true);
        std::array<std::vector<uint8_t>, 4> big_ring;
        const uint8_t* big_cptr[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            big_ring[(size_t) p].resize(700 * rb[p]);
            big_cptr[p] = big_ring[(size_t) p].data();
        }
        // Populate logical rows [100..790): wraps at 700 -> first segment 600 rows (> 512!), second 90 rows.
        for (int64_t r = 100; r < 790; ++r) {
            const int slot = (int) (r % 700);
            for (int p = 0; p < n_planes; ++p) {
                fill_plane_row(big_ring[(size_t) p].data() + (size_t) slot * rb[p], 0, p, r, rb[p]);
            }
        }
        p_big.flush_ring_range(0, 100, 790, big_cptr);
        i_big.flush_ring_range(0, 100, 790, big_cptr);

        // Stage read 650 rows (> 512) and verify bit-exact match.
        std::array<std::vector<uint8_t>, 4> st_p, st_i;
        uint8_t* st_pp[4] = {};
        uint8_t* st_ip[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            st_p[(size_t) p].assign(650 * rb[p], 0xA5);
            st_i[(size_t) p].assign(650 * rb[p], 0xA5);
            st_pp[p] = st_p[(size_t) p].data();
            st_ip[p] = st_i[(size_t) p].data();
        }
        p_big.stage_read(0, 115, 650, st_pp);
        i_big.stage_read(0, 115, 650, st_ip);
        for (int p = 0; p < n_planes; ++p) {
            CHECK(st_p[(size_t) p] == st_i[(size_t) p]);
            for (int64_t k = 0; k < 650; ++k) {
                for (size_t c = 0; c < rb[p]; ++c) {
                    if (st_i[(size_t) p][(size_t) k * rb[p] + c] != pattern_byte(0, p, 115 + k, c)) {
                        CHECK(false);
                        return;
                    }
                }
            }
        }
    }

    // 2. Ring restore with wraparound & unaligned range [480..720) on layer 1.
    {
        std::array<std::vector<uint8_t>, 4> dst_p, dst_i;
        uint8_t* dp[4] = {};
        uint8_t* di[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            dst_p[(size_t) p].assign((size_t) kRing * rb[p], 0xA5);
            dst_i[(size_t) p].assign((size_t) kRing * rb[p], 0xA5);
            dp[p] = dst_p[(size_t) p].data();
            di[p] = dst_i[(size_t) p].data();
        }
        planar.restore_ring_range(1, 480, 720, dp);
        inter.restore_ring_range(1, 480, 720, di);
        for (int p = 0; p < n_planes; ++p) {
            CHECK(dst_p[(size_t) p] == dst_i[(size_t) p]);
            // Verify restored slots contain exact pattern bytes and untouched slots remain 0xA5.
            for (int64_t r = 480; r < 720; ++r) {
                const int slot = (int) (r % kRing);
                for (size_t c = 0; c < rb[p]; ++c) {
                    if (dst_i[(size_t) p][(size_t) slot * rb[p] + c] != pattern_byte(1, p, r, c)) {
                        CHECK(false);
                        return;
                    }
                }
            }
            for (int slot = 208; slot < 224; ++slot) {   // slots [720%256=208 .. 480%256=224) untouched
                for (size_t c = 0; c < rb[p]; ++c) {
                    if (dst_i[(size_t) p][(size_t) slot * rb[p] + c] != 0xA5u) {
                        CHECK(false);
                        return;
                    }
                }
            }
        }
    }

    // 3. zero_rows partial range [300..317) on layer 2; verify neighbors & other layers untouched.
    {
        planar.zero_rows(2, 300, 317);
        inter.zero_rows(2, 300, 317);

        std::array<std::vector<uint8_t>, 4> st_p, st_i;
        uint8_t* spp[4] = {};
        uint8_t* sip[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            st_p[(size_t) p].assign(40 * rb[p], 0xA5);
            st_i[(size_t) p].assign(40 * rb[p], 0xA5);
            spp[p] = st_p[(size_t) p].data();
            sip[p] = st_i[(size_t) p].data();
        }
        planar.stage_read(2, 290, 40, spp);
        inter.stage_read(2, 290, 40, sip);
        for (int p = 0; p < n_planes; ++p) {
            CHECK(st_p[(size_t) p] == st_i[(size_t) p]);
            for (int64_t r = 290; r < 330; ++r) {
                const uint8_t* row_ptr = st_i[(size_t) p].data() + (size_t) (r - 290) * rb[p];
                for (size_t c = 0; c < rb[p]; ++c) {
                    const uint8_t expect = (r >= 300 && r < 317) ? 0u : pattern_byte(2, p, r, c);
                    if (row_ptr[c] != expect) {
                        CHECK(false);
                        return;
                    }
                }
            }
        }
    }

    // 4. Checkpoint save (planar vs interleaved identical external bytes) & sub-slice load round-trip.
    {
        const int64_t ck_first = 113;
        const int64_t ck_n = 600;   // > 512 to exercise multi-chunk checkpoint save/load
        size_t ck_bytes = 0;
        for (int p = 0; p < n_planes; ++p) ck_bytes += (size_t) ck_n * rb[p];
        std::vector<uint8_t> ck_planar(ck_bytes, 0xA5);
        std::vector<uint8_t> ck_inter(ck_bytes, 0xA5);

        planar.checkpoint_save(0, ck_first, ck_n, ck_planar.data());
        inter.checkpoint_save(0, ck_first, ck_n, ck_inter.data());
        CHECK(ck_planar == ck_inter);

        // Load a sub-slice [from=113, count=600, first=170, n=520] into a fresh interleaved file
        // and save it back out, verifying 100% bit-exact external format preservation.
        ColdKvHarness inter_loaded(1, kMaxCtx, kRing, n_planes, rb, true);
        inter_loaded.checkpoint_load(0, ck_planar.data(), ck_first, ck_n, 170, 520);
        size_t sub_bytes = 0;
        for (int p = 0; p < n_planes; ++p) sub_bytes += (size_t) 520 * rb[p];
        std::vector<uint8_t> sub_from_planar(sub_bytes, 0xA5);
        std::vector<uint8_t> sub_from_inter(sub_bytes, 0xA5);
        planar.checkpoint_save(0, 170, 520, sub_from_planar.data());
        inter_loaded.checkpoint_save(0, 170, 520, sub_from_inter.data());
        CHECK(sub_from_planar == sub_from_inter);
    }

    // 5. hk_attend coalesced read + scatter onto simulated cache slots, including:
    //    - unsorted miss list,
    //    - gap-coalesced run (blks 10, 12, 16),
    //    - contiguous run (blks 40, 41, 42, 43),
    //    - split-gap blocks (blks 80, 86),
    //    - partial final block (blk 325 -> rows 1300..1302 = 3 rows, row 1303 does NOT exist!).
    {
        const size_t total_rows = (size_t) kRing + (size_t) kCacheSlots * 4;
        std::array<std::vector<uint8_t>, 4> cache_p, cache_i;
        uint8_t* cp[4] = {};
        uint8_t* ci[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            cache_p[(size_t) p].assign(total_rows * rb[p], 0xA5);
            cache_i[(size_t) p].assign(total_rows * rb[p], 0xA5);
            cp[p] = cache_p[(size_t) p].data();
            ci[p] = cache_i[(size_t) p].data();
        }
        const std::vector<KvColdMissItem> misses = {
            {325, 19},   // partial final block (only 3 rows valid!)
            {16,  5},
            {42,  11},
            {10,  2},
            {86,  30},
            {40,  9},
            {12,  3},
            {43,  12},
            {80,  25},
            {41,  10},
        };
        planar.file.reset_counts();
        inter.file.reset_counts();
        planar.hk_fill_misses(0, misses, cp);
        inter.hk_fill_misses(0, misses, ci);

        // Interleaved must issue strictly fewer pread syscalls than planar!
        CHECK(inter.file.pread_calls() < planar.file.pread_calls());

        // Entire cache (ring + all 64 slots) must be bit-exact identical between planar and interleaved.
        for (int p = 0; p < n_planes; ++p) {
            CHECK(cache_p[(size_t) p] == cache_i[(size_t) p]);
        }

        // Verify sentinel integrity: ring rows, unrequested cache slots, and the 4th row of partial
        // block 325 (slot 19, row index 3) must remain untouched 0xA5!
        std::array<bool, kCacheSlots> slot_used{};
        for (const auto& m : misses) slot_used[(size_t) m.slot] = true;
        for (int p = 0; p < n_planes; ++p) {
            // Ring [0..kRing) untouched
            for (size_t i = 0; i < (size_t) kRing * rb[p]; ++i) {
                if (cache_i[(size_t) p][i] != 0xA5u) {
                    CHECK(false);
                    return;
                }
            }
            // Unused slots untouched
            for (int s = 0; s < kCacheSlots; ++s) {
                if (slot_used[(size_t) s]) continue;
                const size_t base = ((size_t) kRing + (size_t) s * 4) * rb[p];
                for (size_t i = 0; i < 4 * rb[p]; ++i) {
                    if (cache_i[(size_t) p][base + i] != 0xA5u) {
                        CHECK(false);
                        return;
                    }
                }
            }
            // Partial block 325 at slot 19: rows 0..2 match pattern, row 3 stays 0xA5!
            const size_t s19 = ((size_t) kRing + 19u * 4u) * rb[p];
            for (int r = 0; r < 3; ++r) {
                for (size_t c = 0; c < rb[p]; ++c) {
                    if (cache_i[(size_t) p][s19 + (size_t) r * rb[p] + c] != pattern_byte(0, p, 1300 + r, c)) {
                        CHECK(false);
                        return;
                    }
                }
            }
            for (size_t c = 0; c < rb[p]; ++c) {
                if (cache_i[(size_t) p][s19 + 3u * rb[p] + c] != 0xA5u) {
                    CHECK(false);
                    return;
                }
            }
        }
    }

    // 6. Small unsorted miss count (n_miss = 2, adjacent blocks in reverse order):
    //    verifies sorting for n_miss >= 2 coalesces them into 1 pread.
    {
        const size_t total_rows = (size_t) kRing + (size_t) kCacheSlots * 4;
        std::array<std::vector<uint8_t>, 4> cache_p, cache_i;
        uint8_t* cp[4] = {};
        uint8_t* ci[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            cache_p[(size_t) p].assign(total_rows * rb[p], 0xA5);
            cache_i[(size_t) p].assign(total_rows * rb[p], 0xA5);
            cp[p] = cache_p[(size_t) p].data();
            ci[p] = cache_i[(size_t) p].data();
        }
        const std::vector<KvColdMissItem> two_adj = {{51, 4}, {50, 7}};
        planar.file.reset_counts();
        inter.file.reset_counts();
        planar.hk_fill_misses(0, two_adj, cp);
        inter.hk_fill_misses(0, two_adj, ci);
        CHECK(inter.file.pread_calls() == 1);
        CHECK(planar.file.pread_calls() == n_planes);
        for (int p = 0; p < n_planes; ++p) {
            CHECK(cache_p[(size_t) p] == cache_i[(size_t) p]);
        }
    }

    // 7. Combined gap-coalesced + partial-last-block run:
    //    blk = 323 (rows 1292..1295) + gap blk 324 (unrequested) + partial blk 325 (rows 1300..1302, max_ctx=1303).
    //    Verifies span_rows clamping (11 rows, not 12), rel_row scatter, and sentinel integrity on tail row & unused slots.
    {
        const size_t total_rows = (size_t) kRing + (size_t) kCacheSlots * 4;
        std::array<std::vector<uint8_t>, 4> cache_p, cache_i;
        uint8_t* cp[4] = {};
        uint8_t* ci[4] = {};
        for (int p = 0; p < n_planes; ++p) {
            cache_p[(size_t) p].assign(total_rows * rb[p], 0xA5);
            cache_i[(size_t) p].assign(total_rows * rb[p], 0xA5);
            cp[p] = cache_p[(size_t) p].data();
            ci[p] = cache_i[(size_t) p].data();
        }
        const std::vector<KvColdMissItem> tail_gap = {{325, 22}, {323, 18}};
        planar.file.reset_counts();
        inter.file.reset_counts();
        planar.hk_fill_misses(0, tail_gap, cp);
        inter.hk_fill_misses(0, tail_gap, ci);

        const bool fits_16k = (size_t) 3 * 4 * inter.layout.row_stride <= 16384u;
        CHECK(inter.file.pread_calls() == (fits_16k ? 1 : 2));
        CHECK(planar.file.pread_calls() == 2 * n_planes);
        for (int p = 0; p < n_planes; ++p) {
            CHECK(cache_p[(size_t) p] == cache_i[(size_t) p]);
            // Ring untouched
            for (size_t i = 0; i < (size_t) kRing * rb[p]; ++i) {
                if (cache_i[(size_t) p][i] != 0xA5u) {
                    CHECK(false);
                    return;
                }
            }
            // Unused slots untouched (all slots except 18 and 22)
            for (int s = 0; s < kCacheSlots; ++s) {
                if (s == 18 || s == 22) continue;
                const size_t base = ((size_t) kRing + (size_t) s * 4) * rb[p];
                for (size_t i = 0; i < 4 * rb[p]; ++i) {
                    if (cache_i[(size_t) p][base + i] != 0xA5u) {
                        CHECK(false);
                        return;
                    }
                }
            }
            // Slot 18 (blk 323): all 4 rows 1292..1295 match pattern
            const size_t s18 = ((size_t) kRing + 18u * 4u) * rb[p];
            for (int r = 0; r < 4; ++r) {
                for (size_t c = 0; c < rb[p]; ++c) {
                    if (cache_i[(size_t) p][s18 + (size_t) r * rb[p] + c] != pattern_byte(0, p, 1292 + r, c)) {
                        CHECK(false);
                        return;
                    }
                }
            }
            // Slot 22 (partial blk 325): rows 0..2 match 1300..1302, row 3 stays 0xA5
            const size_t s22 = ((size_t) kRing + 22u * 4u) * rb[p];
            for (int r = 0; r < 3; ++r) {
                for (size_t c = 0; c < rb[p]; ++c) {
                    if (cache_i[(size_t) p][s22 + (size_t) r * rb[p] + c] != pattern_byte(0, p, 1300 + r, c)) {
                        CHECK(false);
                        return;
                    }
                }
            }
            for (size_t c = 0; c < rb[p]; ++c) {
                if (cache_i[(size_t) p][s22 + 3u * rb[p] + c] != 0xA5u) {
                    CHECK(false);
                    return;
                }
            }
        }
    }
}

void test_real_file_equivalence() {
    const size_t nvfp4_rb[2] = {288, 288};
    const size_t fp16_rb[2] = {1024, 1024};
    const size_t q8_rb[4] = {512, 512, 32, 32};
    run_real_file_equivalence_for_format("NVFP4", 2, nvfp4_rb);
    run_real_file_equivalence_for_format("FP16", 2, fp16_rb);
    run_real_file_equivalence_for_format("Q8_0", 4, q8_rb);
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

void test_tier_and_env_policy() {
    auto make_topo = [](bool is_a10, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    // Exact Layer 2 Apple9 M4 tier: gpu_gen == 16, 8..16 GPU cores, 0 < RAM <= 18 GiB, !is_apple10, !is_apple11.
    const MetalHwTopo m4_8c_16g  = make_topo(false, 16,  8, uint64_t(16) << 30);
    const MetalHwTopo m4_10c_16g = make_topo(false, 16, 10, uint64_t(16) << 30);
    const MetalHwTopo m4_16c_18g = make_topo(false, 16, 16, uint64_t(18) << 30);
    const MetalHwTopo m4_16c_24g = make_topo(false, 16, 16, uint64_t(24) << 30);
    CHECK(is_apple9_m4_tier(m4_8c_16g));
    CHECK(is_apple9_m4_tier(m4_10c_16g));
    CHECK(is_apple9_m4_tier(m4_16c_18g));
    CHECK(!is_apple9_m4_tier(m4_16c_24g));
    CHECK(is_apple9_stream_base_tier(m4_16c_24g));

    // Exact Layer 2 Apple9 M3 24 GiB tier: gpu_gen == 15, 8..10 GPU cores, 18 GiB < RAM <= 24 GiB, !is_apple10.
    const MetalHwTopo m3_8c_24g  = make_topo(false, 15,  8, uint64_t(24) << 30);
    const MetalHwTopo m3_10c_24g = make_topo(false, 15, 10, uint64_t(24) << 30);
    for (const MetalHwTopo& t : {m3_8c_24g, m3_10c_24g}) {
        CHECK(!is_apple9_m4_tier(t));
        CHECK(is_apple9_m3_24g_tier(t));
        CHECK(is_apple9_verified_tier(t));
    }

    // Apple10 streaming tiers (<= 16c, <= 36 GiB) enable auto cold KV interleave via Layer 1 apple10-stream-base.
    const MetalHwTopo m5_8c_16g      = make_topo(true,  17,  8, uint64_t(16) << 30);
    const MetalHwTopo m5_10c_16g     = make_topo(true,  17, 10, uint64_t(16) << 30);
    const MetalHwTopo m5_16c_36g     = make_topo(true,  17, 16, uint64_t(36) << 30);
    CHECK(is_apple10_m5_16g_tier(m5_8c_16g));
    CHECK(!is_apple9_verified_tier(m5_8c_16g));
    for (const MetalHwTopo& t : {m5_8c_16g, m5_10c_16g, m5_16c_36g}) {
        CHECK(is_apple10_stream_base_tier(t));
        CHECK(metal_kv_cold_interleave_policy(-1, true,  t));
        CHECK(!metal_kv_cold_interleave_policy(-1, false, t));
        CHECK(!metal_kv_cold_interleave_policy(0,  true,  t));
        CHECK(metal_kv_cold_interleave_policy(1,  false, t));
    }

    // Layer 2 Apple9 non-matches & Layer 1 vs non-streaming boundary SKUs.
    const MetalHwTopo m5_20c_48g     = make_topo(true,  17, 20, uint64_t(48) << 30);
    const MetalHwTopo m5_max_64g     = make_topo(true,  17, 40, uint64_t(64) << 30);
    const MetalHwTopo m6_12c_24g     = make_topo(true,  18, 12, uint64_t(24) << 30);
    const MetalHwTopo m3_10c_16g     = make_topo(false, 15, 10, uint64_t(16) << 30);
    const MetalHwTopo m3_10c_18g     = make_topo(false, 15, 10, uint64_t(18) << 30);
    const MetalHwTopo m3_pro_14c_18g = make_topo(false, 15, 14, uint64_t(18) << 30);
    const MetalHwTopo m3_14c_24g     = make_topo(false, 15, 14, uint64_t(24) << 30);
    const MetalHwTopo m3_16c_24g     = make_topo(false, 15, 16, uint64_t(24) << 30);
    const MetalHwTopo m3_18c_24g     = make_topo(false, 15, 18, uint64_t(24) << 30);
    const MetalHwTopo m3_7c_24g      = make_topo(false, 15,  7, uint64_t(24) << 30);
    const MetalHwTopo m3_10c_32g     = make_topo(false, 15, 10, uint64_t(32) << 30);
    const MetalHwTopo m2_10c_24g     = make_topo(false, 14, 10, uint64_t(24) << 30);
    const MetalHwTopo m4_pro_20c_24g = make_topo(false, 16, 20, uint64_t(24) << 30);
    const MetalHwTopo m4_10c_32g     = make_topo(false, 16, 10, uint64_t(32) << 30);
    const MetalHwTopo m4_over_24g    = make_topo(false, 16, 10, (uint64_t(24) << 30) + 1);
    const MetalHwTopo m4_7c_16g      = make_topo(false, 16,  7, uint64_t(16) << 30);
    const MetalHwTopo m4_zero_ram    = make_topo(false, 16, 10, 0);
    for (const MetalHwTopo& t : {m5_10c_16g, m5_20c_48g, m5_max_64g, m6_12c_24g, m3_10c_16g, m3_10c_18g,
                                 m3_pro_14c_18g, m3_14c_24g, m3_16c_24g, m3_18c_24g, m3_7c_24g, m3_10c_32g,
                                 m2_10c_24g, m4_pro_20c_24g, m4_10c_32g, m4_over_24g, m4_7c_16g, m4_zero_ram}) {
        CHECK(!is_apple9_m4_tier(t));
        CHECK(!is_apple9_m3_24g_tier(t));
        CHECK(!is_apple9_verified_tier(t));
    }

    // Tri-state parser semantics
    CHECK(parse_optional_bool_str(nullptr) == -1);
    CHECK(parse_optional_bool_str("") == -1);
    for (const char* t : {"1", "on", "ON", "true", "True", "yes", "YES"}) {
        CHECK(parse_optional_bool_str(t) == 1);
    }
    for (const char* f : {"0", "off", "OFF", "false", "no", "auto"}) {
        CHECK(parse_optional_bool_str(f) == 0);
    }

    // Policy matrix: Layer 1 streaming tiers default ON, non-streaming / baseline tiers default OFF,
    // and STRATA_METAL_AUTOTUNE=0 rolls all streaming tiers back to OFF.
    for (const MetalHwTopo& on_t : {m4_10c_16g, m4_16c_24g, m3_8c_24g, m3_10c_24g,
                                    m3_10c_16g, m3_10c_18g, m3_pro_14c_18g, m3_14c_24g, m3_16c_24g,
                                    m5_8c_16g, m5_10c_16g, m5_16c_36g}) {
        CHECK(metal_kv_cold_interleave_policy(-1, true,  on_t));
        CHECK(!metal_kv_cold_interleave_policy(-1, false, on_t));
    }
    for (const MetalHwTopo& off_t : {m3_18c_24g, m3_7c_24g, m3_10c_32g, m2_10c_24g,
                                     m4_pro_20c_24g, m4_10c_32g, m4_over_24g, m4_7c_16g, m4_zero_ram,
                                     m5_20c_48g, m5_max_64g, m6_12c_24g}) {
        CHECK(!metal_kv_cold_interleave_policy(-1, true, off_t));
    }

    // Explicit =0 rollback overrides streaming tiers
    CHECK(!metal_kv_cold_interleave_policy(0, true, m4_10c_16g));
    CHECK(!metal_kv_cold_interleave_policy(0, true, m3_10c_24g));
    CHECK(!metal_kv_cold_interleave_policy(0, true, m5_10c_16g));

    // Explicit =1 overrides non-streaming tiers and autotune=0
    CHECK(metal_kv_cold_interleave_policy(1, false, m4_10c_16g));
    CHECK(metal_kv_cold_interleave_policy(1, false, m3_10c_24g));
    CHECK(metal_kv_cold_interleave_policy(1, true,  m5_max_64g));
    CHECK(metal_kv_cold_interleave_policy(1, false, m3_10c_32g));
    CHECK(metal_kv_cold_interleave_policy(1, true,  m4_10c_32g));

    // Broad Metal 3 opt-in (4th arg m3_broad_opt): unlocks Apple7/8 streaming (<= 24 GiB, 7..16c) only;
    // Apple7/8 >= 32 GiB, Apple11, low-core/wide-core, and autotune=0 remain OFF.
    {
        const MetalHwTopo m1_air_7c_8g   = make_topo(false, 13,  7, uint64_t(8) << 30);
        const MetalHwTopo m1_8c_16g      = make_topo(false, 13,  8, uint64_t(16) << 30);
        const MetalHwTopo m2_16c_24g     = make_topo(false, 14, 16, uint64_t(24) << 30);
        const MetalHwTopo m1_pro_14c_32g = make_topo(false, 13, 14, uint64_t(32) << 30);
        const MetalHwTopo m1_max_32c_64g = make_topo(false, 13, 32, uint64_t(64) << 30);
        const MetalHwTopo m2_10c_32g     = make_topo(false, 14, 10, uint64_t(32) << 30);
        const MetalHwTopo m1_6c_16g      = make_topo(false, 13,  6, uint64_t(16) << 30);
        const MetalHwTopo m2_18c_24g     = make_topo(false, 14, 18, uint64_t(24) << 30);
        MetalHwTopo a11_flag_8c_16g      = make_topo(true,  17,  8, uint64_t(16) << 30);
        a11_flag_8c_16g.is_apple11 = true;

        for (const MetalHwTopo& t : {m1_air_7c_8g, m1_8c_16g, m2_10c_24g, m2_16c_24g}) {
            CHECK(!metal_kv_cold_interleave_policy(-1, true,  t, false));
            CHECK(metal_kv_cold_interleave_policy(-1,  true,  t, true));
            CHECK(!metal_kv_cold_interleave_policy(-1, false, t, true));
            CHECK(!metal_kv_cold_interleave_policy(0,  true,  t, true));
            CHECK(metal_kv_cold_interleave_policy(1,   false, t, false));
        }
        for (const MetalHwTopo& t : {m1_pro_14c_32g, m1_max_32c_64g, m2_10c_32g,
                                     m1_6c_16g, m2_18c_24g, m6_12c_24g, a11_flag_8c_16g}) {
            CHECK(!metal_kv_cold_interleave_policy(-1, true, t, false));
            CHECK(!metal_kv_cold_interleave_policy(-1, true, t, true));
            CHECK(!metal_kv_cold_interleave_policy(-1, false, t, true));
        }
    }

    // Live env round-trip (save/restore caller env cleanly).
    const char* env_key = "STRATA_METAL_KV_COLD_INTERLEAVE";
    const char* prev = std::getenv(env_key);
    const bool had_prev = (prev != nullptr);
    const std::string saved = had_prev ? prev : "";

    set_env_var(env_key, nullptr);
    CHECK(metal_kv_cold_interleave_policy(parse_optional_bool_str(std::getenv(env_key)), true, m4_10c_16g));
    CHECK(!metal_kv_cold_interleave_policy(parse_optional_bool_str(std::getenv(env_key)), true, m5_max_64g));

    set_env_var(env_key, "0");
    CHECK(!metal_kv_cold_interleave_policy(parse_optional_bool_str(std::getenv(env_key)), true, m4_10c_16g));

    set_env_var(env_key, "1");
    CHECK(metal_kv_cold_interleave_policy(parse_optional_bool_str(std::getenv(env_key)), false, m5_max_64g));

    if (had_prev) set_env_var(env_key, saved.c_str());
    else set_env_var(env_key, nullptr);
}

void test_miss_run_split_block_mod() {
    // Contiguous and gap-coalesced misses straddling 1024-QSA-block (4096-row) direct-mount boundaries.
    const std::vector<KvColdMissItem> items = {
        {1020, 0}, {1022, 1}, {1023, 2},
        {1024, 3}, {1025, 4}, {1027, 5},
        {2046, 6}, {2047, 7}, {2048, 8},
    };
    std::vector<KvColdMissRun> runs;

    // Default split_block_mod=0 coalesces across 1023->1024 and 2047->2048 (8 * 2048 = 16 KiB VM page).
    build_kv_cold_miss_runs(items.data(), (int) items.size(), /*block_bytes=*/2048, /*allow_gap_coalesce=*/true, runs, 0);
    CHECK(runs.size() == 2);
    CHECK(runs[0].start == 0 && runs[0].len == 6);  // 1020..1027 coalesced across 1024
    CHECK(runs[1].start == 6 && runs[1].len == 3);  // 2046..2048 coalesced across 2048

    // split_block_mod=1024 splits strictly at every 1024-block boundary while still coalescing inside each bucket.
    build_kv_cold_miss_runs(items.data(), (int) items.size(), /*block_bytes=*/2048, /*allow_gap_coalesce=*/true, runs, 1024);
    CHECK(runs.size() == 4);
    CHECK(runs[0].start == 0 && runs[0].len == 3);  // [1020, 1022, 1023] in bucket 0
    CHECK(runs[1].start == 3 && runs[1].len == 3);  // [1024, 1025, 1027] in bucket 1
    CHECK(runs[2].start == 6 && runs[2].len == 2);  // [2046, 2047] in bucket 1
    CHECK(runs[3].start == 8 && runs[3].len == 1);  // [2048] in bucket 2

    // Verify invariant over every emitted run: first and last block always share the same 1024-block bucket.
    for (const KvColdMissRun& r : runs) {
        const int32_t b_first = items[(size_t) r.start].blk;
        const int32_t b_last = items[(size_t) (r.start + r.len - 1)].blk;
        CHECK(b_first / 1024 == b_last / 1024);
    }

    // Gap-only straddle across boundary (1022 -> 1025, gap=2 blocks within VM page) MUST also split!
    const std::vector<KvColdMissItem> gap_straddle = {{1022, 0}, {1025, 1}};
    build_kv_cold_miss_runs(gap_straddle.data(), 2, /*block_bytes=*/2048, /*allow_gap_coalesce=*/true, runs, 0);
    CHECK(runs.size() == 1 && runs[0].len == 2);
    build_kv_cold_miss_runs(gap_straddle.data(), 2, /*block_bytes=*/2048, /*allow_gap_coalesce=*/true, runs, 1024);
    CHECK(runs.size() == 2 && runs[0].start == 0 && runs[0].len == 1 && runs[1].start == 1 && runs[1].len == 1);
}

}  // namespace

int main() {
    test_layout_init_and_zero_growth();
    test_miss_run_planner();
    test_miss_run_split_block_mod();
    test_real_file_equivalence();
    test_tier_and_env_policy();
    if (g_fail != 0) {
        std::fprintf(stderr, "kv_cold_interleave_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("kv_cold_interleave_test: OK\n");
    return 0;
}
