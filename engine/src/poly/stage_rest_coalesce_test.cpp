// src/poly/stage_rest_coalesce_test.cpp - Host unit tests for opt-in planar + contiguous-run coalesced
// H2D staging helpers (stage_rest_coalesce.hpp).
#include "stage_rest_coalesce.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL stage_rest_coalesce_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

using namespace strata::poly;

bool runs_equal(const std::vector<StageRestRun>& a, const std::vector<StageRestRun>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].k0 != b[i].k0 || a[i].j0 != b[i].j0 || a[i].count != b[i].count) return false;
    }
    return true;
}

void test_env_parser() {
    CHECK(!parse_stage_rest_coalesce_env(nullptr));
    CHECK(!parse_stage_rest_coalesce_env(""));
    CHECK(!parse_stage_rest_coalesce_env("0"));
    CHECK(!parse_stage_rest_coalesce_env("2"));
    CHECK(!parse_stage_rest_coalesce_env("-1"));
    CHECK(!parse_stage_rest_coalesce_env("false"));
    CHECK(!parse_stage_rest_coalesce_env("FALSE"));
    CHECK(!parse_stage_rest_coalesce_env("no"));
    CHECK(!parse_stage_rest_coalesce_env("NO"));
    CHECK(!parse_stage_rest_coalesce_env("off"));
    CHECK(!parse_stage_rest_coalesce_env("OFF"));
    CHECK(!parse_stage_rest_coalesce_env("1x"));
    CHECK(!parse_stage_rest_coalesce_env(" 1"));
    CHECK(!parse_stage_rest_coalesce_env("1 "));
    CHECK(!parse_stage_rest_coalesce_env("true1"));
    CHECK(!parse_stage_rest_coalesce_env("true "));
    CHECK(!parse_stage_rest_coalesce_env("on1"));
    CHECK(!parse_stage_rest_coalesce_env("yes!"));
    CHECK(!parse_stage_rest_coalesce_env("y"));
    CHECK(!parse_stage_rest_coalesce_env("t"));

    CHECK(parse_stage_rest_coalesce_env("1"));
    CHECK(parse_stage_rest_coalesce_env("true"));
    CHECK(parse_stage_rest_coalesce_env("TRUE"));
    CHECK(parse_stage_rest_coalesce_env("True"));
    CHECK(parse_stage_rest_coalesce_env("tRuE"));
    CHECK(parse_stage_rest_coalesce_env("on"));
    CHECK(parse_stage_rest_coalesce_env("ON"));
    CHECK(parse_stage_rest_coalesce_env("On"));
    CHECK(parse_stage_rest_coalesce_env("yes"));
    CHECK(parse_stage_rest_coalesce_env("YES"));
    CHECK(parse_stage_rest_coalesce_env("Yes"));

    constexpr const char* kEnvName = "STRATA_POLY_STAGE_REST_COALESCE";
    const char* raw_env = std::getenv(kEnvName);
    const bool expected_env = parse_stage_rest_coalesce_env(raw_env);
    CHECK(stage_rest_coalesce_enabled() == expected_env);
    CHECK(stage_rest_coalesce_enabled(true) == ((raw_env && *raw_env != '\0') ? expected_env : true));

    // Precedence of resolve_stage_rest_coalesce(env_val, tier_default, default_on):
    // 1) Explicit env rollback ("0" / "off" / "false" / "no") ALWAYS wins over default_on and tier_default.
    for (const char* off_val : {"0", "off", "OFF", "false", "FALSE", "no"}) {
        CHECK(!resolve_stage_rest_coalesce(off_val, false, false));
        CHECK(!resolve_stage_rest_coalesce(off_val, true, false));
        CHECK(!resolve_stage_rest_coalesce(off_val, false, true));
        CHECK(!resolve_stage_rest_coalesce(off_val, true, true));
    }
    // 2) Explicit env enable ("1" / "true" / "on" / "yes") ALWAYS wins.
    for (const char* on_val : {"1", "true", "on", "yes"}) {
        CHECK(resolve_stage_rest_coalesce(on_val, false, false));
        CHECK(resolve_stage_rest_coalesce(on_val, false, true));
        CHECK(resolve_stage_rest_coalesce(on_val, true, false));
    }
    // 3) Unset or empty env: default_on == true enables coalescing even when tier_default == false;
    //    default_on == false falls back cleanly to tier_default (byte-identical to baseline).
    for (const char* unset_val : {static_cast<const char*>(nullptr), ""}) {
        CHECK(!resolve_stage_rest_coalesce(unset_val, false, false));
        CHECK(resolve_stage_rest_coalesce(unset_val, true, false));
        CHECK(resolve_stage_rest_coalesce(unset_val, false, true));
        CHECK(resolve_stage_rest_coalesce(unset_val, true, true));
    }
}

void test_build_runs() {
    std::vector<StageRestRun> runs;

    // Empty and null inputs clear existing contents.
    runs.push_back(StageRestRun{1, 2, 3});
    build_stage_rest_runs(nullptr, 0, runs);
    CHECK(runs.empty());

    runs.push_back(StageRestRun{1, 2, 3});
    build_stage_rest_runs(nullptr, 5, runs);
    CHECK(runs.empty());

    const int dummy = 0;
    runs.push_back(StageRestRun{1, 2, 3});
    build_stage_rest_runs(&dummy, 0, runs);
    CHECK(runs.empty());

    // Single element.
    const int single[] = {42};
    build_stage_rest_runs(single, 1, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, 42, 1}}));

    // Full contiguous slice [100..150).
    std::vector<int> contig;
    for (int j = 100; j < 150; ++j) contig.push_back(j);
    build_stage_rest_runs(contig.data(), contig.size(), runs);
    CHECK(runs_equal(runs, {StageRestRun{0, 100, 50}}));

    // Mixed contiguous and isolated indices.
    const int mixed[] = {0, 1, 2, 5, 8, 9};
    build_stage_rest_runs(mixed, 6, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, 0, 3}, StageRestRun{3, 5, 1}, StageRestRun{4, 8, 2}}));

    // Non-monotonic / reverse order.
    const int reverse[] = {5, 4, 3};
    build_stage_rest_runs(reverse, 3, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, 5, 1}, StageRestRun{1, 4, 1}, StageRestRun{2, 3, 1}}));

    // Duplicates break runs.
    const int dups[] = {2, 2, 3};
    build_stage_rest_runs(dups, 3, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, 2, 1}, StageRestRun{1, 2, 2}}));

    const int all_dup[] = {7, 7, 7};
    build_stage_rest_runs(all_dup, 3, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, 7, 1}, StageRestRun{1, 7, 1}, StageRestRun{2, 7, 1}}));

    // INT_MAX overflow boundary: INT_MAX followed by INT_MIN must NOT wrap into one run.
    const int boundary[] = {INT_MAX, INT_MIN};
    build_stage_rest_runs(boundary, 2, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, INT_MAX, 1}, StageRestRun{1, INT_MIN, 1}}));

    const int boundary_runs[] = {INT_MAX - 1, INT_MAX, INT_MIN, INT_MIN + 1};
    build_stage_rest_runs(boundary_runs, 4, runs);
    CHECK(runs_equal(runs, {StageRestRun{0, INT_MAX - 1, 2}, StageRestRun{2, INT_MIN, 2}}));

    // Reuse preserves existing capacity without reallocating for smaller slices.
    const size_t cap_before = runs.capacity();
    build_stage_rest_runs(single, 1, runs);
    CHECK(runs.capacity() == cap_before);
    CHECK(runs_equal(runs, {StageRestRun{0, 42, 1}}));
}

void test_size_helpers() {
    CHECK(stage_rest_gu_run_bytes(0, 128, 96) == 0);
    CHECK(stage_rest_gu_run_bytes(1, 128, 96) == 96);
    CHECK(stage_rest_gu_run_bytes(4, 128, 96) == 3 * 128 + 96);
    CHECK(stage_rest_gu_run_bytes(4, 96, 96) == 4 * 96);

    CHECK(stage_rest_planar_chunk_cap(4096, 0, 64) == 0);
    CHECK(stage_rest_planar_chunk_cap(4096, 0, 0) == 0);
    CHECK(stage_rest_planar_chunk_cap(0, 128, 64) == 0);
    CHECK(stage_rest_planar_chunk_cap(191, 128, 64) == 0);
    CHECK(stage_rest_planar_chunk_cap(192, 128, 64) == 1);
    CHECK(stage_rest_planar_chunk_cap(1000, 128, 64) == 5);
    CHECK(stage_rest_planar_chunk_cap(256, 64, 0) == 4);
    CHECK(stage_rest_planar_chunk_cap(4096, std::numeric_limits<size_t>::max(), 1) == 0);
}

struct FakeLayer {
    size_t gu_bytes = 0;
    size_t u_bytes = 0;
    size_t gu_stride = 0;
    size_t u_stride = 0;
    size_t d_bytes = 0;
    size_t gu_step = 0;
    std::vector<uint8_t> exp_gate;
    std::vector<uint8_t> exp_up;
    std::vector<uint8_t> exp_down;

    size_t gu2() const noexcept { return gu_bytes + u_bytes; }
};

uint8_t make_byte(int tag, int expert, size_t off) noexcept {
    uint64_t x = static_cast<uint64_t>(tag + 1) * 0x9E3779B97F4A7C15ULL;
    x ^= static_cast<uint64_t>(expert + 13) * 0xBF58476D1CE4E5B9ULL;
    x ^= static_cast<uint64_t>(off + 7) * 0x94D049BB133111EBULL;
    x ^= (x >> 33);
    x *= 0xFF51AFD7ED558CCDULL;
    uint8_t b = static_cast<uint8_t>((x >> 24) & 0xFFu);
    return (b == 0xA5u || b == 0x00u) ? 0x5Au : b;
}

FakeLayer make_layer(int n_expert, size_t gu_bytes, size_t u_bytes, size_t gu_stride, size_t u_stride, size_t d_bytes,
                     size_t gu_step) {
    FakeLayer L;
    L.gu_bytes = gu_bytes;
    L.u_bytes = u_bytes;
    L.gu_stride = gu_stride;
    L.u_stride = u_stride;
    L.d_bytes = d_bytes;
    L.gu_step = gu_step;
    L.exp_gate.assign(static_cast<size_t>(n_expert) * gu_stride, 0xCCu);
    L.exp_up.assign(static_cast<size_t>(n_expert) * u_stride, 0xDDu);
    L.exp_down.assign(static_cast<size_t>(n_expert) * d_bytes, 0xEEu);
    for (int e = 0; e < n_expert; ++e) {
        for (size_t i = 0; i < gu_bytes; ++i)
            L.exp_gate[static_cast<size_t>(e) * gu_stride + i] = make_byte(1, e, i);
        for (size_t i = 0; i < u_bytes; ++i)
            L.exp_up[static_cast<size_t>(e) * u_stride + i] = make_byte(2, e, i);
        for (size_t i = 0; i < d_bytes; ++i)
            L.exp_down[static_cast<size_t>(e) * d_bytes + i] = make_byte(3, e, i);
    }
    return L;
}

struct CopyStats {
    size_t htod_count = 0;
    size_t htod_bytes = 0;
    size_t total_runs = 0;
    bool used_coalesced = false;
};

constexpr uint8_t kSentinel = 0xA5u;

size_t pad256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

CopyStats simulate_legacy(const FakeLayer& L, const std::vector<int32_t>& experts, const std::vector<int>& which,
                          int m, size_t chunk_bytes, std::vector<uint8_t>& sb) {
    const size_t step = L.gu_step;
    const size_t down_at = pad256(static_cast<size_t>(m) * step);
    const size_t one = L.gu2() + L.d_bytes;
    const size_t per = std::max<size_t>(chunk_bytes / one, 1);
    std::vector<uint8_t> h(std::max(chunk_bytes, one), 0x77u);
    CopyStats st;
    for (size_t i0 = 0; i0 < which.size(); i0 += per) {
        const size_t c = std::min(per, which.size() - i0);
        for (size_t i = 0; i < c; ++i) {
            const size_t e = static_cast<size_t>(experts[static_cast<size_t>(which[i0 + i])]);
            uint8_t* d = h.data() + i * one;
            std::memcpy(d, L.exp_gate.data() + e * L.gu_stride, L.gu_bytes);
            std::memcpy(d + L.gu_bytes, L.exp_up.data() + e * L.u_stride, L.u_bytes);
            std::memcpy(d + L.gu2(), L.exp_down.data() + e * L.d_bytes, L.d_bytes);
        }
        for (size_t i = 0; i < c; ++i) {
            const size_t j = static_cast<size_t>(which[i0 + i]);
            std::memcpy(sb.data() + j * step, h.data() + i * one, L.gu2());
            std::memcpy(sb.data() + down_at + j * L.d_bytes, h.data() + i * one + L.gu2(), L.d_bytes);
        }
        st.htod_bytes += c * one;
        st.htod_count += 2 * c;
    }
    return st;
}

CopyStats simulate_coalesced(const FakeLayer& L, const std::vector<int32_t>& experts, const std::vector<int>& which,
                             int m, size_t chunk_bytes, std::vector<uint8_t>& sb) {
    const size_t step = L.gu_step;
    const size_t gu2 = L.gu2();
    const size_t down_at = pad256(static_cast<size_t>(m) * step);
    const size_t per_planar = stage_rest_planar_chunk_cap(chunk_bytes, step, L.d_bytes);
    if (per_planar == 0 || step < gu2) {
        return simulate_legacy(L, experts, which, m, chunk_bytes, sb);
    }
    std::vector<uint8_t> h(chunk_bytes, 0x77u);
    std::vector<StageRestRun> runs;
    const size_t gu_pad = step - gu2;
    CopyStats st;
    st.used_coalesced = true;
    for (size_t i0 = 0; i0 < which.size(); i0 += per_planar) {
        const size_t c = std::min(per_planar, which.size() - i0);
        CHECK(c * (step + L.d_bytes) <= h.size());
        build_stage_rest_runs(which.data() + i0, c, runs);
        for (size_t i = 0; i < c; ++i) {
            const size_t e = static_cast<size_t>(experts[static_cast<size_t>(which[i0 + i])]);
            uint8_t* gu_dst = h.data() + i * step;
            std::memcpy(gu_dst, L.exp_gate.data() + e * L.gu_stride, L.gu_bytes);
            std::memcpy(gu_dst + L.gu_bytes, L.exp_up.data() + e * L.u_stride, L.u_bytes);
            if (gu_pad > 0) std::memset(gu_dst + gu2, 0, gu_pad);
            std::memcpy(h.data() + c * step + i * L.d_bytes, L.exp_down.data() + e * L.d_bytes, L.d_bytes);
        }
        for (const StageRestRun& r : runs) {
            CHECK(r.j0 >= 0 && static_cast<size_t>(r.j0) + r.count <= static_cast<size_t>(m));
            const size_t gu_bytes = stage_rest_gu_run_bytes(r.count, step, gu2);
            const size_t d_bytes = r.count * L.d_bytes;
            CHECK(r.k0 * step + gu_bytes <= c * step);
            CHECK(c * step + r.k0 * L.d_bytes + d_bytes <= h.size());
            std::memcpy(sb.data() + static_cast<size_t>(r.j0) * step, h.data() + r.k0 * step, gu_bytes);
            std::memcpy(sb.data() + down_at + static_cast<size_t>(r.j0) * L.d_bytes,
                        h.data() + c * step + r.k0 * L.d_bytes, d_bytes);
            st.htod_bytes += gu_bytes + d_bytes;
            st.htod_count += 2;
        }
        st.total_runs += runs.size();
    }
    return st;
}

void verify_simulation_case(const FakeLayer& L, const std::vector<int32_t>& experts, const std::vector<int>& which,
                            size_t chunk_bytes, bool expect_coalesced) {
    const int m = static_cast<int>(experts.size());
    const size_t step = L.gu_step;
    const size_t gu2 = L.gu2();
    const size_t down_at = pad256(static_cast<size_t>(m) * step);
    const size_t tail = 64;
    const size_t sb_size = down_at + static_cast<size_t>(m) * L.d_bytes + tail;

    std::vector<uint8_t> sb_legacy(sb_size, kSentinel);
    std::vector<uint8_t> sb_coal(sb_size, kSentinel);

    const CopyStats leg = simulate_legacy(L, experts, which, m, chunk_bytes, sb_legacy);
    const CopyStats coal = simulate_coalesced(L, experts, which, m, chunk_bytes, sb_coal);
    CHECK(coal.used_coalesced == expect_coalesced);

    std::vector<uint8_t> ref(static_cast<size_t>(m), 0);
    for (int j : which) ref[static_cast<size_t>(j)] = 1;

    // 1. Every referenced slot matches legacy byte-for-byte in gate+up and down planes.
    for (int j : which) {
        const size_t uj = static_cast<size_t>(j);
        CHECK(std::memcmp(sb_coal.data() + uj * step, sb_legacy.data() + uj * step, gu2) == 0);
        CHECK(std::memcmp(sb_coal.data() + down_at + uj * L.d_bytes,
                          sb_legacy.data() + down_at + uj * L.d_bytes, L.d_bytes) == 0);
    }

    // 2. Every unreferenced slot remains completely untouched in both planes.
    for (int j = 0; j < m; ++j) {
        if (ref[static_cast<size_t>(j)]) continue;
        const size_t uj = static_cast<size_t>(j);
        for (size_t b = 0; b < step; ++b) CHECK(sb_coal[uj * step + b] == kSentinel);
        for (size_t b = 0; b < L.d_bytes; ++b) CHECK(sb_coal[down_at + uj * L.d_bytes + b] == kSentinel);
    }

    // 3. Padding between gu plane and down_at, and trailing tail past down plane, remain untouched.
    for (size_t b = static_cast<size_t>(m) * step; b < down_at; ++b) CHECK(sb_coal[b] == kSentinel);
    for (size_t b = down_at + static_cast<size_t>(m) * L.d_bytes; b < sb_size; ++b) CHECK(sb_coal[b] == kSentinel);

    // 4. When coalesced with step > gu2, check per-run padding invariants:
    //    - Inter-slot padding inside a multi-slot run is zeroed.
    //    - Trailing padding after the final slot of every run remains untouched sentinel.
    if (expect_coalesced && step > gu2) {
        const size_t per_planar = stage_rest_planar_chunk_cap(chunk_bytes, step, L.d_bytes);
        std::vector<StageRestRun> runs;
        std::vector<uint8_t> interior_pad(static_cast<size_t>(m), 0);
        for (size_t i0 = 0; i0 < which.size(); i0 += per_planar) {
            const size_t c = std::min(per_planar, which.size() - i0);
            build_stage_rest_runs(which.data() + i0, c, runs);
            for (const StageRestRun& r : runs) {
                for (size_t t = 0; t + 1 < r.count; ++t) {
                    interior_pad[static_cast<size_t>(r.j0) + t] = 1;
                }
            }
        }
        for (int j = 0; j < m; ++j) {
            const size_t uj = static_cast<size_t>(j);
            const uint8_t expected_pad = interior_pad[uj] ? 0x00u : kSentinel;
            for (size_t b = gu2; b < step; ++b) CHECK(sb_coal[uj * step + b] == expected_pad);
        }
    }

    if (expect_coalesced) {
        CHECK(coal.htod_count == 2 * coal.total_runs);
        CHECK(coal.htod_count <= leg.htod_count);
    } else {
        CHECK(sb_coal == sb_legacy);
        CHECK(coal.htod_count == leg.htod_count);
        CHECK(coal.htod_bytes == leg.htod_bytes);
    }
}

void test_end_to_end_simulation() {
    // Distinct strides (gu_stride > gu_bytes, u_stride > u_bytes) and padded step > gu2.
    const int n_expert = 32;
    const std::vector<int32_t> experts = {31, 4, 19, 0, 27, 8, 12, 5, 22, 1, 15, 29, 3, 18, 9, 25, 11, 6, 20, 14};

    // Case A: step > gu2, mixed contiguous & isolated indices across multiple chunks (per_planar = 4).
    {
        const FakeLayer L = make_layer(n_expert, /*gu_bytes=*/37, /*u_bytes=*/43, /*gu_stride=*/48, /*u_stride=*/64,
                                       /*d_bytes=*/53, /*gu_step=*/128);
        const size_t chunk_bytes = 4 * (L.gu_step + L.d_bytes) + 17;  // per_planar = 4
        const std::vector<int> which = {0, 1, 2, 3, 4, 7, 9, 10, 11, 14, 17, 18, 19};
        verify_simulation_case(L, experts, which, chunk_bytes, /*expect_coalesced=*/true);

        // Verify call reduction directly on this mixed case.
        const size_t m = experts.size();
        std::vector<uint8_t> sb_leg(pad256(m * L.gu_step) + m * L.d_bytes + 64, kSentinel);
        std::vector<uint8_t> sb_coal(sb_leg.size(), kSentinel);
        const CopyStats leg = simulate_legacy(L, experts, which, static_cast<int>(m), chunk_bytes, sb_leg);
        const CopyStats coal = simulate_coalesced(L, experts, which, static_cast<int>(m), chunk_bytes, sb_coal);
        // Chunks of 4: [0,1,2,3] (1 run), [4,7,9,10] (3 runs), [11,14,17,18] (3 runs), [19] (1 run) -> 8 runs = 16 calls vs 26 legacy calls.
        CHECK(coal.total_runs == 8);
        CHECK(coal.htod_count == 16);
        CHECK(leg.htod_count == 26);
    }

    // Case B: step == gu2 (standard unpadded layer), full contiguous slice across multiple chunks.
    {
        const FakeLayer L = make_layer(n_expert, /*gu_bytes=*/48, /*u_bytes=*/48, /*gu_stride=*/48, /*u_stride=*/48,
                                       /*d_bytes=*/64, /*gu_step=*/96);
        const size_t chunk_bytes = 5 * (L.gu_step + L.d_bytes);  // per_planar = 5
        std::vector<int> which;
        for (int j = 2; j < 18; ++j) which.push_back(j);  // 16 contiguous slots -> 4 chunks, 4 runs
        verify_simulation_case(L, experts, which, chunk_bytes, /*expect_coalesced=*/true);

        const size_t m = experts.size();
        std::vector<uint8_t> sb_leg(pad256(m * L.gu_step) + m * L.d_bytes + 64, kSentinel);
        std::vector<uint8_t> sb_coal(sb_leg.size(), kSentinel);
        const CopyStats leg = simulate_legacy(L, experts, which, static_cast<int>(m), chunk_bytes, sb_leg);
        const CopyStats coal = simulate_coalesced(L, experts, which, static_cast<int>(m), chunk_bytes, sb_coal);
        CHECK(sb_coal == sb_leg);
        CHECK(coal.total_runs == 4);
        CHECK(coal.htod_count == 8);
        CHECK(leg.htod_count == 32);
    }

    // Case C: fallback when chunk_bytes < step + d_bytes (per_planar == 0).
    {
        const FakeLayer L = make_layer(n_expert, /*gu_bytes=*/37, /*u_bytes=*/43, /*gu_stride=*/48, /*u_stride=*/64,
                                       /*d_bytes=*/53, /*gu_step=*/128);
        const size_t tiny_chunk = L.gu_step + L.d_bytes - 1;
        const std::vector<int> which = {1, 2, 3, 6};
        verify_simulation_case(L, experts, which, tiny_chunk, /*expect_coalesced=*/false);
    }

    // Case D: non-monotonic `which` indices still copy byte-exactly without disturbing unreferenced slots.
    {
        const FakeLayer L = make_layer(n_expert, /*gu_bytes=*/37, /*u_bytes=*/43, /*gu_stride=*/48, /*u_stride=*/64,
                                       /*d_bytes=*/53, /*gu_step=*/128);
        const size_t chunk_bytes = 6 * (L.gu_step + L.d_bytes);
        const std::vector<int> which = {8, 9, 2, 3, 4, 15, 0, 1};
        verify_simulation_case(L, experts, which, chunk_bytes, /*expect_coalesced=*/true);
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_build_runs();
    test_size_helpers();
    test_end_to_end_simulation();
    if (g_fail != 0) {
        std::fprintf(stderr, "stage_rest_coalesce_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("stage_rest_coalesce_test: PASS\n");
    return 0;
}
