// src/poly/win_direct_io_test.cpp - Cross-platform unit tests for DirectIoReader (no GPU required).
//
// Verifies:
//   1. Fully 4 KiB-aligned direct RAM-slot landing (direct_bytes == requested, bounce_bytes == 0).
//   2. Same-phase unaligned head + aligned direct interior + unaligned tail landing.
//   3. Different-phase unaligned reads through aligned bounce pool.
//   4. Depth-32 multi-span batched reads (> 32 pieces in flight) bitwise equal to standard fread.
//   5. EOF-aligned, mid-page EOF, past-EOF error + clean recovery on next batch, empty batch.
//   6. mapped_elsewhere=true vs false modes on Windows & O_DIRECT / fallback behavior on Linux.
#include "win_direct_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, what);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<uint8_t> fread_all(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> out((size_t) std::max<long>(sz, 0));
    if (!out.empty() && std::fread(out.data(), 1, out.size(), f) != out.size()) out.clear();
    std::fclose(f);
    return out;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path();
    const std::string unaligned_path = (tmp / "strata_win_direct_io_test_unaligned.bin").string();
    const std::string aligned_path = (tmp / "strata_win_direct_io_test_aligned.bin").string();

    // 1. Create a 9 MiB + 12345 B non-page-multiple file + a 40 MiB page-multiple file (exercises depth > 32).
    constexpr size_t kUnalignedBytes = (9u << 20) + 12345u;
    constexpr size_t kAlignedBytes = 40u << 20;

    std::mt19937 rng(0x571D072u);
    std::vector<uint8_t> udata(kUnalignedBytes);
    for (size_t i = 0; i < udata.size(); i += 4) {
        const uint32_t v = rng();
        const size_t rem = std::min<size_t>(4, udata.size() - i);
        std::memcpy(udata.data() + i, &v, rem);
    }
    {
        std::FILE* f = std::fopen(unaligned_path.c_str(), "wb");
        CHECK(f != nullptr);
        if (f) {
            CHECK(std::fwrite(udata.data(), 1, udata.size(), f) == udata.size());
            std::fclose(f);
        }
    }
    const std::vector<uint8_t> uref = fread_all(unaligned_path);
    CHECK(uref.size() == udata.size() && std::memcmp(uref.data(), udata.data(), udata.size()) == 0);

    std::vector<uint8_t> adata(kAlignedBytes);
    for (size_t i = 0; i < adata.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(adata.data() + i, &v, 4);
    }
    {
        std::FILE* f = std::fopen(aligned_path.c_str(), "wb");
        CHECK(f != nullptr);
        if (f) {
            CHECK(std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
            std::fclose(f);
        }
    }

    // 2. Test unaligned / mixed / same-phase interior / EOF / error recovery on kUnalignedBytes.
    for (bool mapped_elsewhere : {false, true}) {
        DirectIoReader reader;
        std::string err;
        CHECK(reader.open(unaligned_path, err, 0, mapped_elsewhere, DirectAccessHint::kRandom));
        CHECK(reader.is_open());
        CHECK(reader.file_size() == kUnalignedBytes);
        const uint32_t A = reader.alignment();
        CHECK(A >= 4096 && (A & (A - 1)) == 0);
#if defined(_WIN32)
        if (mapped_elsewhere) CHECK(!reader.bypasses_cache());
#endif

        // 2a. Various unaligned offsets & lengths including mid-page EOF.
        const uint64_t offs[] = {0, A, 1, A - 1, 123457, (3u << 20) - 7, kUnalignedBytes - 2500000,
                                 kUnalignedBytes - 777, kUnalignedBytes - 1};
        const uint64_t lens[] = {A, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777, 1};
        constexpr size_t kN = sizeof(offs) / sizeof(offs[0]);

        for (int round = 0; round < 2; ++round) {
            std::vector<std::vector<uint8_t>> bufs(kN);
            std::vector<DirectReadSpan> spans(kN);
            for (size_t i = 0; i < kN; ++i) {
                bufs[i].assign((size_t) lens[i], 0xA5);
                spans[i] = {offs[i], lens[i], bufs[i].data()};
            }
            DirectReadStats st{};
            CHECK(reader.read_batch(spans.data(), spans.size(), err, &st));
            for (size_t i = 0; i < kN; ++i) {
                CHECK(std::memcmp(bufs[i].data(), uref.data() + offs[i], (size_t) lens[i]) == 0);
            }
        }

        // 2b. Same-phase unaligned head + aligned direct interior + unaligned tail!
        {
            const uint64_t off = A + 333;
            const uint64_t head_len = A - 333;
            const uint64_t direct_len = 2u << 20;
            const uint64_t tail_len = 2110;
            const uint64_t len = head_len + direct_len + tail_len;
            uint8_t* raw = (uint8_t*) DirectIoReader::alloc_aligned((size_t) len + A, A);
            CHECK(raw != nullptr);
            uint8_t* dst = raw + 333;   // exact same phase mod A as `off`!
            std::memset(dst, 0xCC, (size_t) len);
            DirectReadStats st{};
            CHECK(reader.read_at(off, dst, (size_t) len, err, &st));
            CHECK(std::memcmp(dst, uref.data() + off, (size_t) len) == 0);
            CHECK(st.direct_bytes == direct_len);        // entire 2 MiB interior landed directly!
            CHECK(st.bounce_bytes == head_len + tail_len);   // only head & tail used aligned bounce
            CHECK(st.direct_bytes + st.bounce_bytes + st.fallback_bytes == len);
            DirectIoReader::free_aligned(raw);
        }

        // 2c. Empty batch succeeds cleanly.
        {
            DirectReadStats st{};
            CHECK(reader.read_batch(nullptr, 0, err, &st));
            CHECK(st.total_bytes == 0);
        }

        // 2d. Past-EOF fails cleanly AND subsequent read recovers bitwise identically!
        {
            std::vector<uint8_t> past(128, 0);
            CHECK(!reader.read_at(kUnalignedBytes - 64, past.data(), past.size(), err));
            std::vector<uint8_t> recover(8192, 0);
            CHECK(reader.read_at(17, recover.data(), recover.size(), err));
            CHECK(std::memcmp(recover.data(), uref.data() + 17, recover.size()) == 0);
        }

        reader.close();
        CHECK(!reader.is_open());
    }

    // 3. Depth-32 4 KiB direct-landing test on 40 MiB aligned file (> 32 pieces of 1 MiB in a single batch).
    {
        DirectIoReader reader;
        std::string err;
        CHECK(reader.open(aligned_path, err, 0, /*mapped_elsewhere=*/false, DirectAccessHint::kSequential));
        CHECK(reader.is_open());
        const uint32_t A = reader.alignment();
        std::printf("win_direct_io_test: aligned 40 MiB reader open (unbuffered=%d, align=%u)\n",
                    reader.bypasses_cache() ? 1 : 0, A);

        // Allocate one 40 MiB aligned buffer and read 40 separate 1 MiB spans (40 pieces > depth 32),
        // including the final span ending exactly at EOF.
        uint8_t* dst = (uint8_t*) DirectIoReader::alloc_aligned(kAlignedBytes, A);
        CHECK(dst != nullptr);
        std::memset(dst, 0x5A, kAlignedBytes);

        std::vector<DirectReadSpan> spans;
        constexpr uint64_t kChunk = 1u << 20;
        for (uint64_t off = 0; off < kAlignedBytes; off += kChunk) {
            spans.push_back({off, kChunk, dst + off});
        }
        DirectReadStats st{};
        CHECK(reader.read_batch(spans.data(), spans.size(), err, &st));
        CHECK(st.total_bytes == kAlignedBytes);
        CHECK(st.direct_bytes == kAlignedBytes);
        CHECK(st.bounce_bytes == 0);
        CHECK(st.fallback_bytes == 0);
        CHECK(st.direct_pieces == 40);
        CHECK(std::memcmp(dst, adata.data(), kAlignedBytes) == 0);

        // Also verify past-EOF direct span fails cleanly and recovery succeeds.
        CHECK(!reader.read_at(kAlignedBytes - A, dst, (size_t) (2 * A), err));
        std::memset(dst, 0, A);
        CHECK(reader.read_at(0, dst, A, err, &st));
        CHECK(st.direct_bytes == A && st.bounce_bytes == 0);
        CHECK(std::memcmp(dst, adata.data(), A) == 0);

        DirectIoReader::free_aligned(dst);
        reader.close();
    }

    // Test 7: Issue #672 — STRATA_POLY_AUTO_PLE_DIRECT must stay opt-in (off by default) and subtract VRAM.
    {
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        // Default (unset) stays false on both 64 GiB RAM / 16 GiB VRAM (UD-Q6_K_XL) and 16 GiB RAM / 8 GiB VRAM.
        CHECK(!should_auto_ple_direct(true, 0, -1, nullptr, 42 * kGiB, 16 * kGiB, 44 * kGiB));
        CHECK(!should_auto_ple_direct(true, 0, -1, "", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(true, 0, 1, "0", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        // Opt-in (=1) subtracts VRAM: 42 GiB GGUF - 16 GiB VRAM + 4 GiB headroom = 30 GiB <= 44 GiB RAM -> false.
        CHECK(!should_auto_ple_direct(true, 0, -1, "1", 42 * kGiB, 16 * kGiB, 44 * kGiB));
        // Opt-in (=1) enables on tight host RAM: 23 GiB GGUF - 8 GiB VRAM + 4 GiB headroom = 19 GiB > 10 GiB -> true.
        CHECK(should_auto_ple_direct(true, 0, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        // Disabled by STRATA_POLY_WIN_DIRECT=0, non-qwen4, or explicit --ple-direct / auto.
        CHECK(!should_auto_ple_direct(true, 0, 0, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(false, 0, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(true, 1, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(true, -1, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
    }

    // Test 8: Pure planner tests for plan_coalesced_direct_reads().
    {
        std::vector<DirectReadSpan> sorted;
        std::vector<CoalescedReadChunk> chunks;
        constexpr uint32_t kA = 4096;
        constexpr size_t kGap = 65536;
        constexpr size_t kMaxChunk = size_t(4) << 20;

        // 8a. Empty / null / zero-length spans.
        plan_coalesced_direct_reads(nullptr, 0, kA, kGap, kMaxChunk, sorted, chunks);
        CHECK(sorted.empty() && chunks.empty());
        DirectReadSpan zeros[2] = {{123, 0, nullptr}, {456, 0, nullptr}};
        plan_coalesced_direct_reads(zeros, 2, kA, kGap, kMaxChunk, sorted, chunks);
        CHECK(sorted.empty() && chunks.empty());

        // 8b. Unsorted spans: gaps <= 64 KiB merge into 1 chunk; gap == 64 KiB + 1 splits into 2 chunks.
        std::vector<DirectReadSpan> in = {
            {200000 + kGap + 1, 5000, nullptr},  // chunk 2
            {100000, 100000, nullptr},           // chunk 1 (ends at 200000)
            {1000, 3000, nullptr},               // chunk 1 (gap to 69536 is 65536 <= kGap)
            {4000 + kGap, 10000, nullptr},       // chunk 1 (at 69536..79536, gap to 100000 is 20464 <= kGap)
            {50000, 0, nullptr},                 // skipped zero-length
            {110000, 1000, nullptr},             // overlapping/contained inside [100000, 200000)
        };
        plan_coalesced_direct_reads(in.data(), in.size(), kA, kGap, kMaxChunk, sorted, chunks);
        CHECK(sorted.size() == 5);
        CHECK(chunks.size() == 2);
        CHECK(chunks[0].file_off == 0);
        CHECK(chunks[0].io_len == ((200000u + kA - 1u) / kA) * kA);
        CHECK(chunks[0].first_span == 0 && chunks[0].span_count == 4);
        CHECK(chunks[1].file_off == ((200000u + kGap + 1u) / kA) * kA);
        CHECK(chunks[1].first_span == 4 && chunks[1].span_count == 1);
        CHECK(chunks[1].io_len % kA == 0 && chunks[1].io_len >= 5000);

        // 8c. Oversized span (> max_chunk_bytes) and unaligned boundary-crossing span sliced cleanly.
        constexpr size_t kSmallMax = size_t(64) << 10;  // 64 KiB
        uint8_t dummy[256] = {};
        std::vector<DirectReadSpan> big = {
            {4095, kSmallMax, dummy},          // unaligned start at 4095: aligned footprint is 68 KiB > 64 KiB
            {1000000, kSmallMax * 2 + 123, dummy},
        };
        plan_coalesced_direct_reads(big.data(), big.size(), kA, 0, kSmallMax, sorted, chunks);
        CHECK(chunks.size() >= 5);
        uint64_t total_len = 0;
        for (const DirectReadSpan& s : sorted) total_len += s.length;
        CHECK(total_len == kSmallMax + (kSmallMax * 2 + 123));
        for (const CoalescedReadChunk& ch : chunks) {
            CHECK((ch.file_off % kA) == 0);
            CHECK((ch.io_len % kA) == 0 && ch.io_len > 0 && ch.io_len <= kSmallMax);
            for (size_t si = ch.first_span; si < ch.first_span + ch.span_count; ++si) {
                CHECK(sorted[si].offset >= ch.file_off);
                CHECK(sorted[si].offset + sorted[si].length <= ch.file_off + ch.io_len);
            }
        }

        // 8d. UINT64_MAX-adjacent synthetic spans must never break io_len % align == 0 postcondition.
        {
            constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            constexpr uint64_t kMaxAlignedEnd = (kMaxU64 / kA) * kA;
            std::vector<DirectReadSpan> edge = {
                {kMaxU64 - 10, 10, nullptr},                  // past max_aligned_end -> skipped
                {kMaxAlignedEnd - 100, 200, nullptr},         // straddles max_aligned_end -> skipped
                {kMaxAlignedEnd - kA, kA, nullptr},           // exact upper representable page -> kept
                {0, 123, nullptr},                            // normal low span -> kept
            };
            plan_coalesced_direct_reads(edge.data(), edge.size(), kA, kGap, kMaxChunk, sorted, chunks);
            CHECK(sorted.size() == 2);
            CHECK(chunks.size() == 2);
            for (const CoalescedReadChunk& ch : chunks) {
                CHECK((ch.file_off % kA) == 0);
                CHECK(ch.io_len > 0 && (ch.io_len % kA) == 0);
                CHECK(ch.io_len <= kMaxAlignedEnd - ch.file_off);
            }
            CHECK(chunks[0].file_off == 0 && chunks[0].io_len == kA);
            CHECK(chunks[1].file_off == kMaxAlignedEnd - kA && chunks[1].io_len == kA);
        }
    }

    // Test 9: DirectIoReader::read_batch_coalesced() end-to-end byte-exactness on unaligned & 40 MiB files.
    {
        DirectIoReader reader;
        std::string err;
        CHECK(reader.open(unaligned_path, err, 0, /*mapped_elsewhere=*/false, DirectAccessHint::kSequential));
        const uint32_t A = reader.alignment();

        // Unsorted spans with unaligned edges, small coalescable gaps, large non-coalescable gap, and EOF tail.
        struct Spec {
            uint64_t off;
            uint64_t len;
        };
        const Spec specs[] = {
            {kUnalignedBytes - 777, 777},
            {0, 12345},
            {kUnalignedBytes - 1, 1},
            {20000, 40000},                        // gap from 12345 is 7655 <= 64 KiB -> coalesces
            {120000, 150000},                      // gap from 60000 is 60000 <= 64 KiB -> coalesces
            {2u << 20, (5u << 20) + 333},          // > 4 MiB oversized span -> sliced cleanly across chunks
            {(8u << 20) + 17, 131072},
            {(8u << 20) + 17 + 131072 + 1000, 4096},
            {A - 3, 2 * A + 11},
        };
        constexpr size_t kM = sizeof(specs) / sizeof(specs[0]);
        std::vector<std::vector<uint8_t>> bufs(kM);
        std::vector<DirectReadSpan> spans;
        spans.reserve(kM + 1);
        uint64_t expected_bytes = 0;
        for (size_t i = 0; i < kM; ++i) {
            bufs[i].assign(static_cast<size_t>(specs[i].len), 0x5E);
            spans.push_back({specs[i].off, specs[i].len, bufs[i].data()});
            expected_bytes += specs[i].len;
        }
        spans.push_back({100, 0, nullptr});  // zero-length span ignored cleanly
        DirectReadStats st{};
        CHECK(reader.read_batch_coalesced(spans.data(), spans.size(), err, &st, 65536, size_t(4) << 20));
        CHECK(st.total_bytes == expected_bytes);
        CHECK(st.bounce_bytes + st.fallback_bytes == expected_bytes);
        CHECK(st.direct_pieces >= 3);
        for (size_t i = 0; i < kM; ++i) {
            CHECK(std::memcmp(bufs[i].data(), uref.data() + specs[i].off, static_cast<size_t>(specs[i].len)) == 0);
        }

        // Past-EOF fails cleanly and subsequent coalesced read recovers.
        std::vector<uint8_t> past(64, 0);
        DirectReadSpan bad{kUnalignedBytes - 32, 64, past.data()};
        CHECK(!reader.read_batch_coalesced(&bad, 1, err, &st));
        std::vector<uint8_t> rec(4099, 0);
        DirectReadSpan good{37, rec.size(), rec.data()};
        CHECK(reader.read_batch_coalesced(&good, 1, err, &st));
        CHECK(std::memcmp(rec.data(), uref.data() + 37, rec.size()) == 0);
        reader.close();
    }

    {
        // Multi-chunk parallel 8T coalesced scatter on 40 MiB file (~320 scattered spans across 10+ 4 MiB chunks).
        DirectIoReader reader;
        std::string err;
        CHECK(reader.open(aligned_path, err, 0, /*mapped_elsewhere=*/false, DirectAccessHint::kSequential));
        std::vector<uint8_t> dst(kAlignedBytes, 0x3C);
        std::vector<DirectReadSpan> spans;
        uint64_t expected_bytes = 0;
        for (uint64_t off = 0; off + 100000 <= kAlignedBytes; off += 131072) {
            const uint64_t len = (off % (256 * 1024) == 0) ? 98765 : 100000;
            spans.push_back({off + 13, len, dst.data() + off + 13});
            expected_bytes += len;
        }
        // Shuffle order deterministically to test sorting + parallel scatter.
        std::mt19937 shuf(0xC0A1E5CEu);
        for (size_t i = spans.size(); i > 1; --i) {
            std::swap(spans[i - 1], spans[shuf() % i]);
        }
        DirectReadStats st{};
        CHECK(reader.read_batch_coalesced(spans.data(), spans.size(), err, &st, 65536, size_t(4) << 20));
        CHECK(st.total_bytes == expected_bytes);
        CHECK(st.bounce_bytes + st.fallback_bytes == expected_bytes);
        CHECK(st.direct_pieces >= 8 && st.direct_pieces <= 20);
        for (const DirectReadSpan& sp : spans) {
            CHECK(std::memcmp(sp.dst, adata.data() + sp.offset, static_cast<size_t>(sp.length)) == 0);
        }
        reader.close();
    }

    std::error_code ec;
    fs::remove(unaligned_path, ec);
    fs::remove(aligned_path, ec);

    if (g_failed > 0) {
        std::fprintf(stderr, "win_direct_io_test: FAILED (%d/%d checks failed)\n", g_failed, g_checks);
        return 1;
    }
    std::printf("win_direct_io_test: PASS (%d/%d checks passed)\n", g_checks, g_checks);
    return 0;
}
