#include "metal_fast_load.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++g_failed;                                                                 \
        }                                                                               \
    } while (0)

const void* ptr_at(uintptr_t addr) noexcept {
    return reinterpret_cast<const void*>(addr);
}

void test_parse_off_and_invalid() {
    const unsigned hws[] = {0u, 1u, 8u, 10u, 14u, 32u};
    const char* off_vals[] = {
        nullptr, "", " ", "\t\r\n", "0", "00", "off", "OFF", "Off", "false", "FALSE", " false ",
        "garbage", "-1", "-4", "+4", "4x", "1.5", "msync2",
        "0123456789012345678901234567890123456789",
    };
    for (unsigned hw : hws) {
        for (const char* v : off_vals) {
            const MetalFastLoadConfig cfg = parse_metal_fast_load_env(v, hw);
            CHECK(cfg.threads == 0);
            CHECK(!cfg.force_msync);
        }
    }
}

void test_parse_auto_and_msync() {
    struct AutoCase {
        unsigned hw;
        int expected;
    };
    const AutoCase cases[] = {
        {0u, 1},
        {1u, 1},
        {2u, 2},
        {3u, 2},
        {4u, 2},
        {8u, 4},
        {10u, 5},
        {14u, 7},
        {16u, 8},
        {32u, 8},
    };
    const char* auto_vals[] = {"1", "01", "on", "ON", "auto", " Auto ", "true", "TRUE"};
    const char* msync_vals[] = {"msync", "MSYNC", "strict", " STRICT "};

    for (const AutoCase& tc : cases) {
        for (const char* v : auto_vals) {
            const MetalFastLoadConfig cfg = parse_metal_fast_load_env(v, tc.hw);
            CHECK(cfg.threads == tc.expected);
            CHECK(!cfg.force_msync);
        }
        for (const char* v : msync_vals) {
            const MetalFastLoadConfig cfg = parse_metal_fast_load_env(v, tc.hw);
            CHECK(cfg.threads == tc.expected);
            CHECK(cfg.force_msync);
        }
    }
}

void test_parse_explicit_threads() {
    const unsigned hws[] = {1u, 8u, 10u, 14u, 32u};
    for (unsigned hw : hws) {
        CHECK((parse_metal_fast_load_env("2", hw) == MetalFastLoadConfig{2, false}));
        CHECK((parse_metal_fast_load_env("4", hw) == MetalFastLoadConfig{4, false}));
        CHECK((parse_metal_fast_load_env(" 8 ", hw) == MetalFastLoadConfig{8, false}));
        CHECK((parse_metal_fast_load_env("16", hw) == MetalFastLoadConfig{16, false}));
        CHECK((parse_metal_fast_load_env("17", hw) == MetalFastLoadConfig{16, false}));
        CHECK((parse_metal_fast_load_env("99", hw) == MetalFastLoadConfig{16, false}));
        CHECK((parse_metal_fast_load_env("9999999999", hw) == MetalFastLoadConfig{16, false}));
    }
}

void test_resolve_grow_fast_load_config() {
    struct AutoCase {
        unsigned hw;
        int expected;
    };
    const AutoCase cases[] = {
        {0u, 1},
        {1u, 1},
        {2u, 2},
        {4u, 2},
        {8u, 4},
        {10u, 5},
        {14u, 7},
        {16u, 8},
        {32u, 8},
    };
    const char* unset_vals[] = {nullptr, "", " ", "\t\r\n", "  \t \n "};
    const char* explicit_off_vals[] = {"0", "00", "off", "OFF", "Off", "false", "FALSE", " false "};
    const char* invalid_vals[] = {
        "garbage", "-1", "-4", "+4", "4x", "1.5", "msync2",
        "0123456789012345678901234567890123456789",
    };

    for (const AutoCase& tc : cases) {
        // Unset / whitespace-only follows tier_default.
        for (const char* v : unset_vals) {
            CHECK((resolve_metal_grow_fast_load_config(v, tc.hw, /*tier_default=*/false) ==
                   MetalFastLoadConfig{0, false}));
            CHECK((resolve_metal_grow_fast_load_config(v, tc.hw, /*tier_default=*/true) ==
                   MetalFastLoadConfig{tc.expected, false}));
        }
        // Explicit off forces off even when tier_default=true.
        for (const char* v : explicit_off_vals) {
            CHECK((resolve_metal_grow_fast_load_config(v, tc.hw, /*tier_default=*/false) ==
                   MetalFastLoadConfig{0, false}));
            CHECK((resolve_metal_grow_fast_load_config(v, tc.hw, /*tier_default=*/true) ==
                   MetalFastLoadConfig{0, false}));
        }
        // Invalid values fail safe to off even when tier_default=true.
        for (const char* v : invalid_vals) {
            CHECK((resolve_metal_grow_fast_load_config(v, tc.hw, /*tier_default=*/false) ==
                   MetalFastLoadConfig{0, false}));
            CHECK((resolve_metal_grow_fast_load_config(v, tc.hw, /*tier_default=*/true) ==
                   MetalFastLoadConfig{0, false}));
        }
        // Explicit on / msync / thread count override both tier_default=false and tier_default=true.
        for (bool td : {false, true}) {
            CHECK((resolve_metal_grow_fast_load_config("1", tc.hw, td) == MetalFastLoadConfig{tc.expected, false}));
            CHECK((resolve_metal_grow_fast_load_config("auto", tc.hw, td) == MetalFastLoadConfig{tc.expected, false}));
            CHECK((resolve_metal_grow_fast_load_config("msync", tc.hw, td) == MetalFastLoadConfig{tc.expected, true}));
            CHECK((resolve_metal_grow_fast_load_config(" STRICT ", tc.hw, td) ==
                   MetalFastLoadConfig{tc.expected, true}));
            CHECK((resolve_metal_grow_fast_load_config("4", tc.hw, td) == MetalFastLoadConfig{4, false}));
            CHECK((resolve_metal_grow_fast_load_config(" 8 ", tc.hw, td) == MetalFastLoadConfig{8, false}));
            CHECK((resolve_metal_grow_fast_load_config("99", tc.hw, td) == MetalFastLoadConfig{16, false}));
        }
    }

    // Verified 16 GiB M4 tier default resolves to auto threads + PerSlabMsync drop mode.
    const MetalFastLoadConfig m4_cfg = resolve_metal_grow_fast_load_config(nullptr, 10u, /*tier_default=*/true);
    CHECK((m4_cfg == MetalFastLoadConfig{5, false}));
    CHECK(resolve_metal_fast_load_drop_mode(m4_cfg, /*is_small_ram=*/true, /*madvise_safe=*/false) ==
          MetalFastLoadDropMode::PerSlabMsync);
}

void test_madvise_safe() {
    constexpr size_t GiB = size_t(1) << 30;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();

    // Below 96 GiB total unified RAM: always false (16/24/32/64 GiB Macs must use msync).
    CHECK(!metal_fast_load_madvise_safe(16 * GiB, 12 * GiB, 4 * GiB));
    CHECK(!metal_fast_load_madvise_safe(24 * GiB, 18 * GiB, 6 * GiB));
    CHECK(!metal_fast_load_madvise_safe(24 * GiB, 20 * GiB, 4 * GiB));
    CHECK(!metal_fast_load_madvise_safe(32 * GiB, 24 * GiB, 6 * GiB));
    CHECK(!metal_fast_load_madvise_safe(64 * GiB, 56 * GiB, 20 * GiB));
    CHECK(!metal_fast_load_madvise_safe(64 * GiB, 60 * GiB, 10 * GiB));
    CHECK(!metal_fast_load_madvise_safe(95 * GiB, 80 * GiB, 20 * GiB));

    // 96 GiB / 128 GiB / 256 GiB with 20 GiB model (needs 2*20 + 16 = 56 GiB metal_cap).
    CHECK(metal_fast_load_madvise_safe(96 * GiB, 56 * GiB, 20 * GiB));
    CHECK(!metal_fast_load_madvise_safe(96 * GiB, 56 * GiB - 1, 20 * GiB));
    CHECK(metal_fast_load_madvise_safe(128 * GiB, 96 * GiB, 20 * GiB));
    CHECK(metal_fast_load_madvise_safe(256 * GiB, 192 * GiB, 20 * GiB));

    // 128 GiB with huge 90 GiB model (needs 196 GiB > cap) -> false (prevents swap thrash).
    CHECK(!metal_fast_load_madvise_safe(128 * GiB, 112 * GiB, 90 * GiB));

    // Zero expert cache or overflow-prone expert_cache_bytes -> false.
    CHECK(!metal_fast_load_madvise_safe(256 * GiB, 192 * GiB, 0));
    CHECK(!metal_fast_load_madvise_safe(256 * GiB, kMax, kMax));
    CHECK(!metal_fast_load_madvise_safe(256 * GiB, kMax, kMax / 2));
    constexpr size_t kMaxSafeExpert = (kMax - kMetalFastLoadMadviseHeadroomBytes) / 2;
    CHECK(metal_fast_load_madvise_safe(256 * GiB, kMax, kMaxSafeExpert));
    CHECK(!metal_fast_load_madvise_safe(256 * GiB, kMax, kMaxSafeExpert + 1));
}

void test_resolve_drop_mode() {
    const MetalFastLoadConfig off{0, false};
    const MetalFastLoadConfig off_forced{0, true};
    const MetalFastLoadConfig on_auto{5, false};
    const MetalFastLoadConfig on_msync{5, true};

    for (bool small_ram : {false, true}) {
        for (bool madvise_safe : {false, true}) {
            CHECK(resolve_metal_fast_load_drop_mode(off, small_ram, madvise_safe) == MetalFastLoadDropMode::Off);
            CHECK(resolve_metal_fast_load_drop_mode(off_forced, small_ram, madvise_safe) == MetalFastLoadDropMode::Off);
            CHECK(resolve_metal_fast_load_drop_mode(on_msync, small_ram, madvise_safe) ==
                  MetalFastLoadDropMode::PerSlabMsync);
        }
    }

    CHECK(resolve_metal_fast_load_drop_mode(on_auto, /*is_small_ram=*/true, /*madvise_safe=*/false) ==
          MetalFastLoadDropMode::PerSlabMsync);
    CHECK(resolve_metal_fast_load_drop_mode(on_auto, /*is_small_ram=*/true, /*madvise_safe=*/true) ==
          MetalFastLoadDropMode::PerSlabMsync);
    CHECK(resolve_metal_fast_load_drop_mode(on_auto, /*is_small_ram=*/false, /*madvise_safe=*/false) ==
          MetalFastLoadDropMode::PerSlabMsync);
    CHECK(resolve_metal_fast_load_drop_mode(on_auto, /*is_small_ram=*/false, /*madvise_safe=*/true) ==
          MetalFastLoadDropMode::PerSlabMadvise);

    // 24 GiB small-RAM Mac with "auto" must enforce PerSlabMsync (never PerSlabMadvise).
    {
        constexpr size_t GiB = size_t(1) << 30;
        const MetalFastLoadConfig cfg_24g_auto = parse_metal_fast_load_env("auto", 10u);
        const bool madvise_24g = metal_fast_load_madvise_safe(24 * GiB, 18 * GiB, 6 * GiB);
        CHECK(cfg_24g_auto.threads == 5);
        CHECK(!cfg_24g_auto.force_msync);
        CHECK(!madvise_24g);
        CHECK(resolve_metal_fast_load_drop_mode(cfg_24g_auto, /*is_small_ram=*/true, madvise_24g) ==
              MetalFastLoadDropMode::PerSlabMsync);
        CHECK(resolve_metal_fast_load_drop_mode(cfg_24g_auto, /*is_small_ram=*/true, /*madvise_safe=*/true) ==
              MetalFastLoadDropMode::PerSlabMsync);
    }

    CHECK(std::strcmp(metal_fast_load_drop_mode_name(MetalFastLoadDropMode::Off), "off") == 0);
    CHECK(std::strcmp(metal_fast_load_drop_mode_name(MetalFastLoadDropMode::PerSlabMsync), "msync") == 0);
    CHECK(std::strcmp(metal_fast_load_drop_mode_name(MetalFastLoadDropMode::PerSlabMadvise), "madvise") == 0);
}

void test_coalesce_basic_and_subpage() {
    constexpr size_t kPg = 16384;

    // Empty input and zero page size.
    CHECK(coalesce_page_ranges({}).empty());
    CHECK(coalesce_page_ranges({{ptr_at(0x10000), kPg * 2}}, 0).empty());

    // Null pointers and zero-length entries ignored.
    CHECK(coalesce_page_ranges({{nullptr, kPg * 4}, {ptr_at(0x10000), 0}}).empty());

    // Sub-page single range (aligned start, len < page_size) -> empty after safe inward alignment.
    CHECK(coalesce_page_ranges({{ptr_at(0x10000), kPg - 1}}).empty());

    // Unaligned range straddling one page boundary without covering a full page -> empty.
    CHECK(coalesce_page_ranges({{ptr_at(0x4001), kPg * 2 - 2}}).empty());

    // Unaligned range covering exactly one full interior page [0x8000, 0xc000).
    {
        const auto res = coalesce_page_ranges({{ptr_at(0x4001), kPg * 2 - 1}});
        CHECK(res.size() == 1);
        if (res.size() == 1) CHECK((res[0] == PageRange{0x8000, 0xc000}));
    }

    // Exact page-aligned range.
    {
        const auto res = coalesce_page_ranges({{ptr_at(0x10000), kPg * 3}});
        CHECK(res.size() == 1);
        if (res.size() == 1) CHECK((res[0] == PageRange{0x10000, 0x10000 + kPg * 3}));
    }
}

void test_coalesce_contiguous_shared_boundary() {
    constexpr size_t kPg = 16384;
    constexpr uintptr_t kBase = 0x100000;

    // Three consecutive 20,000-byte experts: individually each would lose shared boundary pages,
    // but merging exact byte spans BEFORE page alignment covers all 3 full pages [0, 49152) cleanly.
    const std::vector<std::pair<const void*, size_t>> raw = {
        {ptr_at(kBase + 0), 20000},
        {ptr_at(kBase + 20000), 20000},
        {ptr_at(kBase + 40000), 20000},
    };
    const auto res = coalesce_page_ranges(raw, kPg);
    CHECK(res.size() == 1);
    if (res.size() == 1) {
        CHECK(res[0].start == kBase);
        CHECK(res[0].end == kBase + 3 * kPg);  // 49152 <= 60000 < 65536
    }

    // Fused gate+up interleaved experts in unsorted order -> merges into one exact range.
    const std::vector<std::pair<const void*, size_t>> fused_shuffled = {
        {ptr_at(kBase + 10000), 10000},  // expert 0 up
        {ptr_at(kBase + 30000), 10000},  // expert 1 up
        {ptr_at(kBase + 0), 10000},      // expert 0 gate
        {ptr_at(kBase + 20000), 10000},  // expert 1 gate
    };
    const auto fused_res = coalesce_page_ranges(fused_shuffled, kPg);
    CHECK(fused_res.size() == 1);
    if (fused_res.size() == 1) {
        CHECK(fused_res[0].start == kBase);
        CHECK(fused_res[0].end == kBase + 2 * kPg);  // 32768 <= 40000 < 49152
    }
}

void test_coalesce_disjoint_gaps_never_bridged() {
    constexpr size_t kPg = 16384;
    constexpr uintptr_t kBase = 0x200000;

    // Even a 1-byte gap at kBase + 2*kPg must stay separate so the page containing that unowned byte is never dropped.
    {
        const std::vector<std::pair<const void*, size_t>> raw = {
            {ptr_at(kBase), 2 * kPg},
            {ptr_at(kBase + 2 * kPg + 1), 3 * kPg - 1},
        };
        const auto res = coalesce_page_ranges(raw, kPg);
        CHECK(res.size() == 2);
        if (res.size() == 2) {
            CHECK((res[0] == PageRange{kBase, kBase + 2 * kPg}));
            CHECK((res[1] == PageRange{kBase + 3 * kPg, kBase + 5 * kPg}));
        }
    }

    // Larger gap (64 KiB) between two tensors stays strictly separate.
    {
        const std::vector<std::pair<const void*, size_t>> raw = {
            {ptr_at(kBase), 2 * kPg},
            {ptr_at(kBase + 2 * kPg + 65536), 3 * kPg},
        };
        const auto res = coalesce_page_ranges(raw, kPg);
        CHECK(res.size() == 2);
        if (res.size() == 2) {
            CHECK((res[0] == PageRange{kBase, kBase + 2 * kPg}));
            CHECK((res[1] == PageRange{kBase + 2 * kPg + 65536, kBase + 5 * kPg + 65536}));
        }
    }
}

void test_coalesce_unsorted_overlapping_and_overflow() {
    constexpr size_t kPg = 16384;
    constexpr uintptr_t kBase = 0x300000;

    // Unsorted, nested, duplicate, and overlapping spans -> merged and sorted.
    const std::vector<std::pair<const void*, size_t>> raw = {
        {ptr_at(kBase + 8 * kPg), 2 * kPg},   // disjoint upper island [8, 10)
        {ptr_at(kBase + 2 * kPg), 3 * kPg},   // [2, 5)
        {ptr_at(kBase + 1 * kPg), 1 * kPg},   // [1, 2) touches [2, 5)
        {ptr_at(kBase + 3 * kPg), 1 * kPg},   // [3, 4) nested inside [2, 5)
        {ptr_at(kBase + 4 * kPg), 2 * kPg},   // [4, 6) overlaps [2, 5)
        {ptr_at(kBase + 2 * kPg), 3 * kPg},   // duplicate [2, 5)
    };
    const auto res = coalesce_page_ranges(raw, kPg);
    CHECK(res.size() == 2);
    if (res.size() == 2) {
        CHECK((res[0] == PageRange{kBase + 1 * kPg, kBase + 6 * kPg}));
        CHECK((res[1] == PageRange{kBase + 8 * kPg, kBase + 10 * kPg}));
    }

    // Custom 4 KiB page size.
    {
        const auto r4k = coalesce_page_ranges({{ptr_at(0x1000 + 500), 10000}}, 4096);
        CHECK(r4k.size() == 1);
        if (r4k.size() == 1) CHECK((r4k[0] == PageRange{0x2000, 0x3000}));
    }

    // Near-UINTPTR_MAX overflow guards must fail safe without wrapping.
    {
        constexpr uintptr_t kMax = std::numeric_limits<uintptr_t>::max();
        const std::vector<std::pair<const void*, size_t>> edge = {
            {ptr_at(kMax - 100), 1000},            // lo + len would overflow -> skipped
            {ptr_at(kMax - 100), 50},              // align_up(start) would overflow -> skipped
            {ptr_at(kBase), 2 * kPg},              // valid entry still preserved
        };
        const auto res_edge = coalesce_page_ranges(edge, kPg);
        CHECK(res_edge.size() == 1);
        if (res_edge.size() == 1) CHECK((res_edge[0] == PageRange{kBase, kBase + 2 * kPg}));
    }
}

void test_chunk_size() {
    static_assert(metal_fast_load_chunk_size(0, 4) == 1);
    static_assert(metal_fast_load_chunk_size(15, 4) == 1);
    static_assert(metal_fast_load_chunk_size(16, 4) == 4);
    static_assert(metal_fast_load_chunk_size(100, 0) == 1);
    static_assert(metal_fast_load_chunk_size(100, -4) == 1);

    // Zero / single items always chunk by 1 across all thread counts.
    for (int t : {-8, -1, 0, 1, 2, 4, 8, 16}) {
        CHECK(metal_fast_load_chunk_size(0, t) == 1);
        CHECK(metal_fast_load_chunk_size(1, t) == 1);
    }

    // Non-positive threads always return 1 regardless of item count.
    for (size_t n : {size_t(0), size_t(1), size_t(4), size_t(16), size_t(1024)}) {
        CHECK(metal_fast_load_chunk_size(n, 0) == 1);
        CHECK(metal_fast_load_chunk_size(n, -1) == 1);
        CHECK(metal_fast_load_chunk_size(n, -16) == 1);
    }

    // Boundary < 4 * threads vs >= 4 * threads.
    for (int t : {1, 2, 4, 5, 8, 16}) {
        const size_t threshold = static_cast<size_t>(t) * 4;
        CHECK(metal_fast_load_chunk_size(threshold - 1, t) == 1);
        CHECK(metal_fast_load_chunk_size(threshold, t) == 4);
        CHECK(metal_fast_load_chunk_size(threshold + 1, t) == 4);
        CHECK(metal_fast_load_chunk_size(threshold * 3, t) == 4);
    }
}

void test_copy_metal_fast_item() {
    constexpr uint8_t kGuard = 0xEE;
    constexpr uint8_t kFill = 0xAA;

    // 1. Separate gate / up / down with unaligned sizes + tail zeroing + guard bytes untouched.
    {
        std::vector<uint8_t> g(13), u(7), d(11);
        for (size_t i = 0; i < g.size(); ++i) g[i] = static_cast<uint8_t>(0x10 + i);
        for (size_t i = 0; i < u.size(); ++i) u[i] = static_cast<uint8_t>(0x40 + i);
        for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<uint8_t>(0x80 + i);

        constexpr size_t kPad = 8;
        constexpr size_t kSlotBytes = 40;  // used = 13 + 7 + 11 = 31, tail = 9
        std::vector<uint8_t> buf(kPad + kSlotBytes + kPad, kGuard);
        std::memset(buf.data() + kPad, kFill, kSlotBytes);

        const MetalFastCopyItem it{
            buf.data() + kPad, g.data(), u.data(), d.data(),
            g.size(), u.size(), g.size() + u.size(), d.size(), kSlotBytes,
        };
        copy_metal_fast_item(it);

        for (size_t i = 0; i < kPad; ++i) {
            CHECK(buf[i] == kGuard);
            CHECK(buf[kPad + kSlotBytes + i] == kGuard);
        }
        const uint8_t* dst = buf.data() + kPad;
        CHECK(std::memcmp(dst, g.data(), g.size()) == 0);
        CHECK(std::memcmp(dst + 13, u.data(), u.size()) == 0);
        CHECK(std::memcmp(dst + 20, d.data(), d.size()) == 0);
        for (size_t i = 31; i < kSlotBytes; ++i) CHECK(dst[i] == 0);
    }

    // 2. Fused gate+up (u_bytes == 0, u_src == nullptr) + tail zeroing.
    {
        std::vector<uint8_t> gu(19), d(9);
        for (size_t i = 0; i < gu.size(); ++i) gu[i] = static_cast<uint8_t>(0x21 + i);
        for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<uint8_t>(0x91 + i);

        constexpr size_t kSlotBytes = 32;  // used = 28, tail = 4
        std::vector<uint8_t> dst(kSlotBytes, kFill);
        const MetalFastCopyItem it{
            dst.data(), gu.data(), nullptr, d.data(),
            gu.size(), 0, gu.size(), d.size(), kSlotBytes,
        };
        copy_metal_fast_item(it);

        CHECK(std::memcmp(dst.data(), gu.data(), gu.size()) == 0);
        CHECK(std::memcmp(dst.data() + gu.size(), d.data(), d.size()) == 0);
        for (size_t i = 28; i < kSlotBytes; ++i) CHECK(dst[i] == 0);
    }

    // 3. Explicit gu2 offset (> gu_bytes + u_bytes) places down at dst + gu2 and zeros tail after gu2 + d_bytes.
    {
        std::vector<uint8_t> g(5, 0x33), u(3, 0x44), d(5, 0x55);
        std::vector<uint8_t> dst(20, kFill);
        const MetalFastCopyItem it{
            dst.data(), g.data(), u.data(), d.data(),
            g.size(), u.size(), 12, d.size(), dst.size(),
        };
        copy_metal_fast_item(it);

        CHECK(std::memcmp(dst.data(), g.data(), 5) == 0);
        CHECK(std::memcmp(dst.data() + 5, u.data(), 3) == 0);
        for (size_t i = 8; i < 12; ++i) CHECK(dst[i] == kFill);
        CHECK(std::memcmp(dst.data() + 12, d.data(), 5) == 0);
        for (size_t i = 17; i < 20; ++i) CHECK(dst[i] == 0);
    }

    // 4. Exact fit (no tail) and zero-length slices (null src pointers safely skipped).
    {
        std::vector<uint8_t> g(7, 0x61), d(5, 0x62);
        std::vector<uint8_t> dst(12, kFill);
        copy_metal_fast_item({dst.data(), g.data(), nullptr, d.data(), 7, 0, 7, 5, 12});
        CHECK(std::memcmp(dst.data(), g.data(), 7) == 0);
        CHECK(std::memcmp(dst.data() + 7, d.data(), 5) == 0);

        std::vector<uint8_t> zero_dst(16, kFill);
        copy_metal_fast_item({zero_dst.data(), nullptr, nullptr, nullptr, 0, 0, 0, 0, 16});
        for (uint8_t b : zero_dst) CHECK(b == 0);

        std::vector<uint8_t> untouched(8, kFill);
        copy_metal_fast_item({untouched.data(), nullptr, nullptr, nullptr, 0, 0, 0, 0, 0});
        for (uint8_t b : untouched) CHECK(b == kFill);

        // Null dst is a safe no-op.
        copy_metal_fast_item({nullptr, g.data(), nullptr, d.data(), 7, 0, 7, 5, 12});
    }
}

}  // namespace

int main() {
    test_parse_off_and_invalid();
    test_parse_auto_and_msync();
    test_parse_explicit_threads();
    test_resolve_grow_fast_load_config();
    test_madvise_safe();
    test_resolve_drop_mode();
    test_coalesce_basic_and_subpage();
    test_coalesce_contiguous_shared_boundary();
    test_coalesce_disjoint_gaps_never_bridged();
    test_coalesce_unsorted_overlapping_and_overflow();
    test_chunk_size();
    test_copy_metal_fast_item();

    std::printf("poly_metal_fast_load_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
