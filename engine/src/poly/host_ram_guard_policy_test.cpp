// No GPU or model required: verifies STRATA_POLY_HOST_RAM_GUARD_OPT env parsing and legacy/opt-in policies.
#include "host_ram_guard_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::poly;

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // 1. parse_host_ram_guard_opt_env & host_ram_guard_opt_enabled
    const char* enabled_vals[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "yes", "YES", "Yes"};
    for (const char* v : enabled_vals) {
        check(parse_host_ram_guard_opt_env(v), "truthy env value enables opt-in");
    }
    const char* disabled_vals[] = {nullptr, "", "0", "false", "FALSE", "off", "no", "2", "1x", " 1", "1 ", "true1"};
    for (const char* v : disabled_vals) {
        check(!parse_host_ram_guard_opt_env(v), "falsy or malformed env value stays disabled");
    }
    const char* current_env = std::getenv("STRATA_POLY_HOST_RAM_GUARD_OPT");
    check(host_ram_guard_opt_enabled() == parse_host_ram_guard_opt_env(current_env),
          "host_ram_guard_opt_enabled() matches current environment");
    if (current_env == nullptr) {
        check(!host_ram_guard_opt_enabled(), "host_ram_guard_opt_enabled() is false when env is unset");
    }

    // 2. should_shrink_drop_marks
    const size_t mild = size_t(512) << 20;
    const size_t mib_64 = size_t(64) << 20;
    const size_t mib_128 = size_t(128) << 20;
    const size_t mib_128_plus_1 = mib_128 + 1;
    const size_t mib_330 = size_t(330) << 20;
    check(should_shrink_drop_marks(false, false, mild, mib_64), "legacy drops marks on mild shrink (discrete)");
    check(should_shrink_drop_marks(false, true, mild, mib_64), "legacy drops marks on mild shrink (UMA)");
    check(should_shrink_drop_marks(false, false, SIZE_MAX, mib_64), "legacy drops marks on SIZE_MAX shrink");
    check(!should_shrink_drop_marks(true, false, mild, 0), "opt-in discrete keeps empty/small marks on mild shrink");
    check(!should_shrink_drop_marks(true, false, mild, mib_64), "opt-in discrete keeps 64 MiB marks on mild shrink");
    check(!should_shrink_drop_marks(true, false, 1, mib_128), "opt-in discrete keeps exact 128 MiB marks on mild shrink");
    check(should_shrink_drop_marks(true, false, mild, mib_128_plus_1),
          "opt-in discrete drops marks above 128 MiB on mild shrink");
    check(should_shrink_drop_marks(true, false, mild, mib_330),
          "opt-in discrete drops 330 MiB marks on mild shrink");
    check(should_shrink_drop_marks(true, false, mild, SIZE_MAX),
          "opt-in discrete drops saturated held_marks_bytes on mild shrink");
    check(should_shrink_drop_marks(true, true, mild, mib_64), "opt-in UMA always drops marks on mild shrink");
    check(should_shrink_drop_marks(true, true, mild, 0), "opt-in UMA always drops marks even when 0 bytes");
    check(should_shrink_drop_marks(true, false, SIZE_MAX, mib_64),
          "opt-in discrete drops marks on emergency SIZE_MAX shrink");

    // 3. mark_buffer_min_free_floor
    const size_t floor_3g = size_t(3072) << 20;
    check(mark_buffer_min_free_floor(false, floor_3g, mib_64) == floor_3g, "legacy uses full floor for <=128 MiB");
    check(mark_buffer_min_free_floor(false, floor_3g, mib_330) == floor_3g, "legacy uses full floor for >128 MiB");
    check(mark_buffer_min_free_floor(false, 0, mib_64) == 0, "legacy zero floor stays zero");
    check(mark_buffer_min_free_floor(true, floor_3g, mib_64) == floor_3g / 2, "opt-in halves floor for 64 MiB");
    check(mark_buffer_min_free_floor(true, floor_3g, mib_128) == floor_3g / 2, "opt-in halves floor at exact 128 MiB");
    check(mark_buffer_min_free_floor(true, floor_3g, mib_128_plus_1) == floor_3g,
          "opt-in uses full floor above 128 MiB");
    check(mark_buffer_min_free_floor(true, floor_3g, mib_330) == floor_3g, "opt-in uses full floor for 330 MiB");
    check(mark_buffer_min_free_floor(true, 0, mib_64) == 0, "opt-in zero floor stays zero");

    // 4. should_shrink_drop_readonly_mmap
    check(should_shrink_drop_readonly_mmap(false, true, floor_3g, floor_3g + 1),
          "legacy always allows Windows ro-mmap drop");
    check(should_shrink_drop_readonly_mmap(false, false, floor_3g, floor_3g + 1),
          "legacy always allows non-Windows ro-mmap drop");
    check(!should_shrink_drop_readonly_mmap(true, true, floor_3g, floor_3g),
          "opt-in Windows skips ro-mmap drop when phys == floor");
    check(!should_shrink_drop_readonly_mmap(true, true, floor_3g, floor_3g + (size_t(1) << 30)),
          "opt-in Windows skips ro-mmap drop when phys > floor");
    check(should_shrink_drop_readonly_mmap(true, true, floor_3g, floor_3g - 1),
          "opt-in Windows allows ro-mmap drop when phys < floor");
    check(should_shrink_drop_readonly_mmap(true, true, 0, floor_3g),
          "opt-in Windows allows ro-mmap drop when floor == 0");
    check(should_shrink_drop_readonly_mmap(true, false, floor_3g, floor_3g + (size_t(1) << 30)),
          "opt-in non-Windows always allows ro-mmap drop");

    // 5. should_run_engine_shrink
    // Exhaustive equivalence check for guard_opt == false vs legacy formula across all bool combinations and timings.
    const double timings[] = {0.0, 250.0, 1999.9, 2000.0, 4999.9, 5000.0, 10000.0};
    for (int f = 0; f < 2; ++f) {
        for (int sev = 0; sev < 2; ++sev) {
            for (int mec = 0; mec < 2; ++mec) {
                for (int hm = 0; hm < 2; ++hm) {
                    for (int sec = 0; sec < 2; ++sec) {
                        for (int hs = 0; hs < 2; ++hs) {
                            for (double ms : timings) {
                                const bool legacy = !mec && (sev || f || !hm || ms >= 5000.0);
                                check(should_run_engine_shrink(false, f != 0, sev != 0, mec != 0, hm != 0, ms,
                                                               sec != 0, hs != 0, ms) == legacy,
                                      "legacy shrink gate matches exact historical expression");
                            }
                        }
                    }
                }
            }
        }
    }
    // Opt-in (guard_opt == true): mild -> severe escalation MUST run immediately!
    check(should_run_engine_shrink(true, false, true, /*mild_empty_cooldown=*/true, /*has_mild_shrink=*/false, 0.0,
                                   /*severe_empty_cooldown=*/false, /*has_severe_shrink=*/false, 0.0),
          "opt-in mild-empty -> severe escalates immediately");
    check(should_run_engine_shrink(true, false, true, /*mild_empty_cooldown=*/false, /*has_mild_shrink=*/true, 250.0,
                                   /*severe_empty_cooldown=*/false, /*has_severe_shrink=*/false, 0.0),
          "opt-in mild-freed -> severe escalates immediately");
    check(should_run_engine_shrink(true, false, true, /*mild_empty_cooldown=*/true, /*has_mild_shrink=*/true, 250.0,
                                   /*severe_empty_cooldown=*/false, /*has_severe_shrink=*/false, 0.0),
          "opt-in mild-empty+mild-freed -> severe escalates immediately");
    // Opt-in: consecutive severe cooldown (2000 ms) and severe empty cooldown
    check(!should_run_engine_shrink(true, false, true, false, false, 0.0, false, true, 0.0),
          "opt-in rate-limits consecutive severe at 0 ms");
    check(!should_run_engine_shrink(true, false, true, false, false, 0.0, false, true, 1999.9),
          "opt-in rate-limits consecutive severe < 2000 ms");
    check(should_run_engine_shrink(true, false, true, false, false, 0.0, false, true, 2000.0),
          "opt-in allows consecutive severe at 2000 ms");
    check(should_run_engine_shrink(true, false, true, false, false, 0.0, false, true, 3500.0),
          "opt-in allows consecutive severe > 2000 ms");
    check(!should_run_engine_shrink(true, false, true, false, false, 0.0, true, false, 0.0),
          "opt-in respects severe_empty_cooldown");
    check(!should_run_engine_shrink(true, false, true, false, false, 0.0, true, true, 3500.0),
          "opt-in respects severe_empty_cooldown even after 2000 ms");
    check(should_run_engine_shrink(true, true, true, true, true, 0.0, false, true, 0.0),
          "opt-in allows forced severe shrink");
    // Opt-in: mild path keeps 5000 ms cooldown & mild_empty_cooldown, unaffected by severe cooldowns
    check(!should_run_engine_shrink(true, false, false, true, false, 0.0, false, false, 0.0),
          "opt-in mild respects mild_empty_cooldown");
    check(should_run_engine_shrink(true, true, false, false, true, 0.0, true, true, 0.0),
          "opt-in allows forced mild shrink");
    check(should_run_engine_shrink(true, false, false, false, false, 0.0, true, true, 100.0),
          "opt-in allows first mild shrink regardless of severe cooldowns");
    check(!should_run_engine_shrink(true, false, false, false, true, 2000.0, false, false, 0.0),
          "opt-in keeps mild at 5000 ms");
    check(!should_run_engine_shrink(true, false, false, false, true, 4999.9, false, false, 0.0),
          "opt-in rate-limits mild < 5000 ms");
    check(should_run_engine_shrink(true, false, false, false, true, 5000.0, false, false, 0.0),
          "opt-in allows mild at 5000 ms");

    // 6. effective_read_ahead_outside_bytes
    const uint64_t gib_16 = uint64_t(16) << 30;
    const uint64_t gib_12 = uint64_t(12) << 30;
    const uint64_t gib_20 = uint64_t(20) << 30;
    check(effective_read_ahead_outside_bytes(false, gib_16, gib_12) == gib_16,
          "legacy passes through outside_bytes unchanged");
    check(effective_read_ahead_outside_bytes(false, gib_16, gib_20) == gib_16,
          "legacy ignores pinned_mirror_bytes even when larger");
    check(effective_read_ahead_outside_bytes(true, gib_16, gib_12) == (uint64_t(4) << 30),
          "opt-in subtracts pinned mirror bytes");
    check(effective_read_ahead_outside_bytes(true, gib_16, gib_16) == 0,
          "opt-in returns 0 when all outside experts are pinned");
    check(effective_read_ahead_outside_bytes(true, gib_16, gib_20) == 0,
          "opt-in saturates at 0 when pinned exceeds outside");
    check(effective_read_ahead_outside_bytes(true, 0, gib_12) == 0, "opt-in handles zero outside_bytes");
    check(effective_read_ahead_outside_bytes(true, gib_16, 0) == gib_16, "opt-in handles zero pinned_mirror_bytes");

    std::printf("poly_host_ram_guard_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
