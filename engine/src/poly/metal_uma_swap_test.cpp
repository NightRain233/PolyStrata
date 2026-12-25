#include "metal_uma_swap.hpp"

#include <cstdio>
#include <initializer_list>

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

void test_parse_off_and_invalid() {
    const char* off_vals[] = {
        nullptr,
        "",
        " ",
        "\t\r\n",
        "0",
        "00",
        "01",
        "off",
        "OFF",
        "Off",
        " off ",
        "false",
        "FALSE",
        " False\t",
        "2",
        "-1",
        "yes",
        "auto",
        "1x",
        "on1",
        "true!",
        "garbage",
        "11111111111111111111111111111111",
    };
    for (const char* v : off_vals) {
        CHECK(!parse_metal_uma_swap_env(v));
    }
}

void test_parse_on() {
    const char* on_vals[] = {
        "1",
        " 1 ",
        "\t1\r\n",
        "on",
        "ON",
        "On",
        " on ",
        "true",
        "TRUE",
        "True",
        "\tTRUE\n",
    };
    for (const char* v : on_vals) {
        CHECK(parse_metal_uma_swap_env(v));
    }
}

void test_should_use_metal_uma_swap() {
    for (bool enabled : {false, true}) {
        for (bool has_host_view : {false, true}) {
            for (bool has_spare : {false, true}) {
                const bool expected = enabled && has_host_view && !has_spare;
                CHECK(should_use_metal_uma_swap(enabled, has_host_view, has_spare) == expected);
            }
        }
    }
    static_assert(should_use_metal_uma_swap(true, true, false));
    static_assert(!should_use_metal_uma_swap(false, true, false));
    static_assert(!should_use_metal_uma_swap(true, false, false));
    static_assert(!should_use_metal_uma_swap(true, true, true));
}

void test_should_record_metal_uma_freed_fence() {
    for (bool uma : {false, true}) {
        for (bool has_ev : {false, true}) {
            for (bool already : {false, true}) {
                const bool expected = has_ev && (!uma || !already);
                CHECK(should_record_metal_uma_freed_fence(uma, has_ev, already) == expected);
            }
        }
    }
    static_assert(!should_record_metal_uma_freed_fence(true, false, false));
    static_assert(!should_record_metal_uma_freed_fence(false, false, false));
    static_assert(should_record_metal_uma_freed_fence(true, true, false));
    static_assert(!should_record_metal_uma_freed_fence(true, true, true));
    static_assert(should_record_metal_uma_freed_fence(false, true, false));
    static_assert(should_record_metal_uma_freed_fence(false, true, true));

    // Simulate a pure UMA batch of 4 swaps: only pair 0 records the freed fence.
    {
        bool recorded = false;
        int count = 0;
        for (int i = 0; i < 4; ++i) {
            const bool rec = should_record_metal_uma_freed_fence(/*uma=*/true, /*has_ev=*/true, recorded);
            CHECK(rec == (i == 0));
            if (rec) {
                ++count;
                recorded = true;
            }
        }
        CHECK(count == 1);
    }

    // Simulate a legacy (OFF) batch of 4 swaps: every swap records its own freed fence.
    {
        bool recorded = false;
        int count = 0;
        for (int i = 0; i < 4; ++i) {
            const bool rec = should_record_metal_uma_freed_fence(/*uma=*/false, /*has_ev=*/true, recorded);
            CHECK(rec);
            if (rec) ++count;
        }
        CHECK(count == 4);
    }

    // Simulate a mixed batch [legacy_spare, uma_1, uma_2, legacy_spare, uma_3]:
    // pair 0 (legacy) does NOT mark batch recorded, so pair 1 (first UMA) still records a CPU-synced fence;
    // pairs 2 and 4 (later UMA) reuse pair 1's fence; pair 3 (legacy) still records its own.
    {
        const bool is_uma[] = {false, true, true, false, true};
        const bool want_rec[] = {true, true, false, true, false};
        bool batch_recorded = false;
        for (int i = 0; i < 5; ++i) {
            const bool rec = should_record_metal_uma_freed_fence(is_uma[i], true, batch_recorded);
            CHECK(rec == want_rec[i]);
            if (rec && is_uma[i]) batch_recorded = true;
        }
    }

    // Simulate a UMA batch where pair 1 queues a card_far_ D2H copy on st_ after pair 0's fence:
    // passing (batch_recorded && !queued_st_d2h) forces pair 1 to record its own post-D2H fence,
    // while pair 2 (no new st_ D2H) safely reuses pair 1's fence.
    {
        const bool queued_st_d2h[] = {false, true, false};
        const bool want_rec[] = {true, true, false};
        bool batch_recorded = false;
        for (int i = 0; i < 3; ++i) {
            const bool rec =
                should_record_metal_uma_freed_fence(/*uma=*/true, /*has_ev=*/true, batch_recorded && !queued_st_d2h[i]);
            CHECK(rec == want_rec[i]);
            if (rec) batch_recorded = true;
        }
    }
}

void test_use_uncached_read() {
    CHECK(!metal_uma_swap_use_uncached_read(false, false));
    CHECK(metal_uma_swap_use_uncached_read(true, false));
    CHECK(metal_uma_swap_use_uncached_read(false, true));
    CHECK(metal_uma_swap_use_uncached_read(true, true));
    static_assert(!metal_uma_swap_use_uncached_read(false, false));
    static_assert(metal_uma_swap_use_uncached_read(true, false));
    static_assert(metal_uma_swap_use_uncached_read(false, true));
    static_assert(metal_uma_swap_use_uncached_read(true, true));
}

}  // namespace

int main() {
    test_parse_off_and_invalid();
    test_parse_on();
    test_should_use_metal_uma_swap();
    test_should_record_metal_uma_freed_fence();
    test_use_uncached_read();

    std::printf("poly_metal_uma_swap_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
