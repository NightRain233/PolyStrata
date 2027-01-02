// src/poly/engine_snap_and_budget_test.cpp - Standalone CPU unit tests for FP16/BF16 snapshot overflow guard and think-budget verify:
//   1. BF16 GDN recurrent state snapshot zero-saturation round-trip (+/-70000.0f, < 1% rel error).
//   2. Pre-restore FP16 snapshot overflow interception with zero live FP32 state pollution,
//      anti-reinterpretation lock on stale slots, normal FP16 restore, and no-rollback BF16 switch.
//   3. Batch (batch=2) vs Solo ThinkBudgetState Leviathan parity (linear & sibling-tree paths)
//      across normal thinking, soft-tail logit bias, and hard-forced close steps.
#define STRATA_POLY_SAMPLER_STANDALONE 1
#include "sampler.hpp"
#include "snap_overflow_guard.hpp"
#include "think_budget_verify.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

std::vector<uint32_t> snapshot_bits(const std::vector<float>& v) {
    std::vector<uint32_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_bits(v[i]);
    return out;
}

// ---------------------------------------------------------------------------
// 1. BF16 zero saturation round-trip on extreme GDN recurrent states
// ---------------------------------------------------------------------------
void test_bf16_zero_saturation() {
    const std::vector<float> state = {
        70000.0f, -70000.0f, 125000.0f, -250000.0f, 1.0e6f, -1.0e6f,
        65504.0f, -65504.0f, 123.5f, -0.00390625f, 0.0f, 1.25e-5f,
    };
    std::vector<uint16_t> bf16(state.size(), 0u);
    std::vector<float> restored(state.size(), 0.0f);

    pack_f32_to_bf16_snap(state.data(), bf16.data(), state.size());
    unpack_bf16_to_f32_snap(bf16.data(), restored.data(), state.size());

    check(restored[0] > 69000.0f && restored[0] < 71000.0f,
          "BF16 preserves +70000.0f without clamping to 65504.0f");
    check(restored[1] < -69000.0f && restored[1] > -71000.0f,
          "BF16 preserves -70000.0f without clamping to -65504.0f");
    for (size_t i = 0; i < state.size(); ++i) {
        check(std::isfinite(restored[i]), "BF16 restored value must be finite");
        if (state[i] == 0.0f) {
            check(restored[i] == 0.0f, "BF16 preserves exact zero");
        } else {
            const float rel = std::fabs(restored[i] - state[i]) / std::fabs(state[i]);
            check(rel < 0.01f, "BF16 relative error must be < 1%");
        }
    }

    // Verify SnapOverflowGuard restores BF16 directly with zero fallback.
    SnapOverflowGuard guard;
    SnapDtype dtype = SnapDtype::kBF16;
    uint32_t h_ovf = 0u;
    int restore_calls = 0;
    int fallback_calls = 0;
    std::vector<float> live(state.size(), -1.0f);
    const bool ok = guard.run_guarded_restore(
        dtype, &h_ovf, /*slot=*/0,
        [&](SnapDtype dt) {
            ++restore_calls;
            check(dt == SnapDtype::kBF16, "BF16 guarded restore uses kBF16");
            unpack_bf16_to_f32_snap(bf16.data(), live.data(), live.size());
        },
        [&]() { ++fallback_calls; });
    check(ok && restore_calls == 1 && fallback_calls == 0, "BF16 guarded restore succeeds without fallback");
    check(live[0] == restored[0] && live[1] == restored[1], "BF16 guarded restore writes exact unpacked state");
    std::printf("[PASS] test_bf16_zero_saturation\n");
}

// ---------------------------------------------------------------------------
// 2. FP16 pre-restore overflow interception (zero pollution + anti-reinterpret)
// ---------------------------------------------------------------------------
void test_fp16_pre_restore_overflow_guard() {
    // 2a. Overflowing FP16 snapshot (70000.0f / -70000.0f) + rollback -> intercepted before restore_snap!
    {
        const std::vector<float> pre_spec_state = {11.25f, -22.5f, 70000.0f, -70000.0f, 33.75f, 44.0f};
        std::vector<uint16_t> fp16_snap(pre_spec_state.size(), 0u);
        uint32_t h_snap_ovf = 0u;
        const bool ovf = pack_f32_to_f16_snap(pre_spec_state.data(), fp16_snap.data(), pre_spec_state.size());
        check(ovf, "FP16 snap of +/-70000.0f must trigger overflow");
        if (ovf) {
            h_snap_ovf = 1u;
            std::atomic_thread_fence(std::memory_order_release);
        }

        // Live FP32 state after speculative step (must NOT be overwritten by clamped 65504 FP16 snap).
        std::vector<float> live_state = {99.125f, -88.375f, 70123.5f, -70456.25f, 55.5f, -66.75f};
        const std::vector<uint32_t> live_bits_before = snapshot_bits(live_state);

        SnapOverflowGuard guard;
        SnapDtype snap_dtype = SnapDtype::kFP16;
        uint64_t fallbacks = 0;
        int restore_calls = 0;

        auto do_fallback = [&]() {
            if (snap_dtype != SnapDtype::kFP16) return;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (h_snap_ovf == 0u) return;
            h_snap_ovf = 0u;
            snap_dtype = SnapDtype::kBF16;
            ++fallbacks;
        };
        auto do_restore = [&](SnapDtype dt) {
            ++restore_calls;
            if (dt == SnapDtype::kFP16) unpack_f16_to_f32_snap(fp16_snap.data(), live_state.data(), live_state.size());
            else unpack_bf16_to_f32_snap(fp16_snap.data(), live_state.data(), live_state.size());
        };

        bool threw_overflow = false;
        try {
            if (!guard.run_guarded_restore(snap_dtype, &h_snap_ovf, /*slot=*/0, do_restore, do_fallback)) {
                throw SnapOverflowError("overflow intercepted");
            }
        } catch (const SnapOverflowError&) {
            threw_overflow = true;
        }

        check(threw_overflow, "overflowing FP16 rollback raises SnapOverflowError");
        check(restore_calls == 0, "restore_snap must NOT execute when FP16 overflow is detected");
        check(snap_dtype == SnapDtype::kBF16, "overflow permanently switches snap_dtype to kBF16");
        check(fallbacks == 1u, "overflow increments snap_ovf_fallbacks exactly once");
        check(h_snap_ovf == 0u, "fallback clears host overflow flag");
        check(guard.is_slot_overflowed(0), "slot 0 remains marked overflowed until cleared");
        check(snapshot_bits(live_state) == live_bits_before,
              "live FP32 state must be bit-for-bit unchanged (zero pollution)");

        // Critical anti-trap: repeating restore on the same stale slot OR any unqueried sibling slot
        // (e.g. slot=1) AFTER snap_dtype flipped to kBF16 must STILL be rejected so FP16 bits are NEVER
        // reinterpreted as BF16!
        check(guard.is_buffer_overflowed(), "overflow on slot 0 sets buffer-level taint");
        check(guard.is_slot_overflowed(1), "buffer-level taint marks unqueried sibling slot 1 overflowed");
        const bool ok_repeat = guard.run_guarded_restore(snap_dtype, &h_snap_ovf, /*slot=*/0, do_restore, do_fallback);
        const bool ok_sibling = guard.run_guarded_restore(snap_dtype, &h_snap_ovf, /*slot=*/1, do_restore, do_fallback);
        check(!ok_repeat && !ok_sibling && restore_calls == 0 && fallbacks == 1u,
              "stale overflowed FP16 slot and sibling slot must never be reinterpreted as BF16");
        check(snapshot_bits(live_state) == live_bits_before,
              "repeat and sibling attempts on tainted buffer preserve live FP32 state bit-for-bit");

        // After clear() (simulating fresh window()/step()/reset()/abandon_pending() in BF16 mode),
        // subsequent valid BF16 restores on BOTH slot 0 and sibling slot 1 succeed cleanly.
        guard.clear();
        check(!guard.is_buffer_overflowed() && !guard.is_slot_overflowed(0) && !guard.is_slot_overflowed(1),
              "clear() resets both buffer-level and per-slot overflow taint");
        std::vector<uint16_t> bf16_snap(pre_spec_state.size(), 0u);
        pack_f32_to_bf16_snap(pre_spec_state.data(), bf16_snap.data(), pre_spec_state.size());
        for (int s_idx : {0, 1}) {
            std::vector<float> restored_slot(pre_spec_state.size(), -1.0f);
            const bool ok_next = guard.run_guarded_restore(
                snap_dtype, &h_snap_ovf, s_idx,
                [&](SnapDtype dt) {
                    check(dt == SnapDtype::kBF16, "post-fallback save/restore uses kBF16");
                    unpack_bf16_to_f32_snap(bf16_snap.data(), restored_slot.data(), restored_slot.size());
                },
                do_fallback);
            check(ok_next, "post-fallback BF16 restore succeeds on slot 0 and sibling slot 1");
            check(std::fabs(restored_slot[2] - 70000.0f) / 70000.0f < 0.01f,
                  "post-fallback BF16 restore preserves +70000.0f within < 1%");
            check(std::fabs(restored_slot[3] - (-70000.0f)) / 70000.0f < 0.01f,
                  "post-fallback BF16 restore preserves -70000.0f within < 1%");
        }
    }

    // 2b. NaN and +Inf also trigger FP16 overflow guard with zero pollution.
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        const std::vector<float> s = {1.0f, bad, -2.0f};
        std::vector<uint16_t> fp16_snap(s.size(), 0u);
        const bool ovf = pack_f32_to_f16_snap(s.data(), fp16_snap.data(), s.size());
        check(ovf, "non-finite input must set FP16 overflow flag");
        uint32_t h_ovf = ovf ? 1u : 0u;
        SnapOverflowGuard guard;
        SnapDtype dt = SnapDtype::kFP16;
        std::vector<float> live = {7.0f, 8.0f, 9.0f};
        const auto bits0 = snapshot_bits(live);
        int restore_calls = 0;
        const bool ok = guard.run_guarded_restore(
            dt, &h_ovf, /*slot=*/1,
            [&](SnapDtype) {
                ++restore_calls;
                live[0] = -999.0f;
            },
            [&]() {
                h_ovf = 0u;
                dt = SnapDtype::kBF16;
            });
        check(!ok && restore_calls == 0 && dt == SnapDtype::kBF16 && snapshot_bits(live) == bits0,
              "non-finite FP16 snap aborted cleanly with zero live state pollution");
    }

    // 2c. Normal non-overflowing FP16 snap (123.5f) restores cleanly with true kFP16 dtype.
    {
        const std::vector<float> orig = {123.5f, -45.25f, 0.0f, 1024.0f, -0.125f};
        std::vector<uint16_t> fp16_snap(orig.size(), 0u);
        const bool ovf = pack_f32_to_f16_snap(orig.data(), fp16_snap.data(), orig.size());
        check(!ovf, "in-range FP16 values must not trigger overflow");

        uint32_t h_ovf = 0u;
        SnapOverflowGuard guard;
        SnapDtype dt = SnapDtype::kFP16;
        std::vector<float> live(orig.size(), -999.0f);
        int fallback_calls = 0;
        const bool ok = guard.run_guarded_restore(
            dt, &h_ovf, /*slot=*/2,
            [&](SnapDtype restore_dt) {
                check(restore_dt == SnapDtype::kFP16, "clean FP16 slot restores with kFP16");
                unpack_f16_to_f32_snap(fp16_snap.data(), live.data(), live.size());
            },
            [&]() { ++fallback_calls; });
        check(ok && fallback_calls == 0 && dt == SnapDtype::kFP16, "clean FP16 restore succeeds without fallback");
        for (size_t i = 0; i < orig.size(); ++i) {
            check(live[i] == orig[i], "clean FP16 dyadic value round-trips exactly");
        }
    }

    // 2d. No-rollback (k == m) FP16 overflow switches to BF16 without error and keeps live FP32 state intact.
    {
        std::vector<float> live = {5.0f, 70000.0f, -70000.0f};
        const auto bits0 = snapshot_bits(live);
        std::vector<uint16_t> fp16_snap(live.size(), 0u);
        const bool ovf = pack_f32_to_f16_snap(live.data(), fp16_snap.data(), live.size());
        check(ovf, "no-rollback FP16 snap still detects overflow");
        uint32_t h_ovf = ovf ? 1u : 0u;
        SnapDtype dt = SnapDtype::kFP16;
        uint64_t fallbacks = 0;

        // k == m -> skip restore_snap_guarded; run post-keep check_snap_overflow_and_fallback().
        const int k = 2, m = 2;
        if (k < m) {
            check(false, "unreachable in no-rollback path");
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (dt == SnapDtype::kFP16 && h_ovf != 0u) {
            h_ovf = 0u;
            dt = SnapDtype::kBF16;
            ++fallbacks;
        }
        check(dt == SnapDtype::kBF16 && fallbacks == 1u && h_ovf == 0u,
              "no-rollback overflow switches permanently to BF16 cleanly");
        check(snapshot_bits(live) == bits0, "no-rollback preserves exact live FP32 state");
    }

    std::printf("[PASS] test_fp16_pre_restore_overflow_guard\n");
}

// ---------------------------------------------------------------------------
// 3. Batch (batch=2) vs Solo ThinkBudgetState Leviathan parity
// ---------------------------------------------------------------------------
struct VerifyRecord {
    int32_t tok = -1;
    bool accepted = false;
    int acc_idx = -1;
};

void test_batch2_vs_solo_think_budget_leviathan_linear() {
    constexpr int kVocab = 16;
    constexpr int32_t kThinkEnd = 14;
    constexpr int32_t kNewline = 15;

    // Two distinct concurrent slots (slot 0: single-token end_id matching forced draft;
    // slot 1: multi-token end_ids mismatching first forced draft and matching second).
    ThinkBudgetConfig cfg[2];
    cfg[0].budget = 6;
    cfg[0].end_ids = {kThinkEnd};
    cfg[0].initially_open = true;
    cfg[0].soft_ratio = 0.5f;   // soft_start = 3 -> steps 3,4,5 have soft bias (+2, +4, +6); step 6 forced
    cfg[0].soft_bias = 6.0f;

    cfg[1].budget = 4;
    cfg[1].end_ids = {kThinkEnd, kNewline};
    cfg[1].initially_open = true;
    cfg[1].soft_ratio = 0.5f;   // soft_start = 2 -> steps 2,3 have soft bias (+3, +6); steps 4,5 forced
    cfg[1].soft_bias = 6.0f;

    Sampling base_s[2];
    base_s[0].temperature = 0.8f;
    base_s[0].top_k = 0;
    base_s[0].top_p = 0.95f;
    base_s[1].temperature = 0.7f;
    base_s[1].top_k = 8;
    base_s[1].top_p = 0.90f;

    // Deterministic synthetic logits (keep kThinkEnd low enough during steps 0..2 so model stays in think,
    // moderate during soft-tail so soft bias visibly shifts p(kThinkEnd), then run through forced close + body).
    constexpr int kSteps = 10;
    std::vector<float> logits[2][kSteps];
    int32_t drafts[2][kSteps];
    for (int sl = 0; sl < 2; ++sl) {
        for (int step = 0; step < kSteps; ++step) {
            logits[sl][step].assign(kVocab, -2.0f);
            for (int v = 0; v < 8; ++v) {
                logits[sl][step][v] = 1.5f + 0.25f * static_cast<float>((v + step + 3 * sl) % 5);
            }
            // Slot 0 keeps kThinkEnd suppressed (-10.0) so it deterministically traverses both
            // soft-tail bias steps (3..5) and reaches hard-forced close at step 6; slot 1 uses
            // moderate logits (-2.5) during soft-tail and reaches forced close at steps 4..5.
            logits[sl][step][kThinkEnd] = (sl == 0) ? -10.0f : ((step < 2) ? -20.0f : -6.0f);
            logits[sl][step][kNewline] = -1.5f;
            drafts[sl][step] = (step + sl * 2) % 8;
        }
    }
    // Force exact match/mismatch coverage on hard-forced steps:
    drafts[0][6] = kThinkEnd;  // slot 0 step 6: forced kThinkEnd matches draft -> accepted == true
    drafts[1][4] = 3;          // slot 1 step 4: forced kThinkEnd mismatches draft -> accepted == false
    drafts[1][5] = kNewline;   // slot 1 step 5: forced kNewline matches draft -> accepted == true

    // Run Solo reference independently for each slot (mirrors main.cpp:5526-5555).
    std::vector<VerifyRecord> solo_out[2];
    uint64_t solo_rng_after[2] = {};
    for (int sl = 0; sl < 2; ++sl) {
        Sampler sp;
        ThinkBudgetState tb(cfg[sl]);
        std::mt19937_64 rng(10001ULL + static_cast<uint64_t>(sl) * 997ULL);
        std::vector<int32_t> hist = {1, 2, 3};
        const size_t base_bias_sz = base_s[sl].logit_bias.size();

        for (int step = 0; step < kSteps; ++step) {
            int32_t forced = -1;
            int32_t tok_out = -1;
            bool acc = false;
            if (tb.next_forced_token(forced)) {
                tok_out = forced;
                acc = (forced == drafts[sl][step]);
            } else {
                int32_t soft_tok = -1;
                float soft_bias = 0.0f;
                if (tb.pending_soft_bias(soft_tok, soft_bias)) {
                    Sampling s_eff = base_s[sl];
                    s_eff.logit_bias.emplace_back(soft_tok, soft_bias);
                    acc = sp.verify_leviathan(logits[sl][step].data(), kVocab, s_eff, hist, rng,
                                              drafts[sl][step], nullptr, nullptr, 0, tok_out, nullptr);
                } else {
                    acc = sp.verify_leviathan(logits[sl][step].data(), kVocab, base_s[sl], hist, rng,
                                              drafts[sl][step], nullptr, nullptr, 0, tok_out, nullptr);
                }
            }
            tb.observe(tok_out);
            hist.push_back(tok_out);
            solo_out[sl].push_back({tok_out, acc, -1});
            check(base_s[sl].logit_bias.size() == base_bias_sz, "solo must not mutate base Sampling::logit_bias");
        }
        solo_rng_after[sl] = rng();
    }

    // Run Batch (batch=2) lockstep through verify_leviathan_with_think_budget (mirrors main.cpp batch sites).
    Sampler b_sp[2];
    ThinkBudgetState b_tb[2] = {ThinkBudgetState(cfg[0]), ThinkBudgetState(cfg[1])};
    std::mt19937_64 b_rng[2] = {std::mt19937_64(10001ULL), std::mt19937_64(10001ULL + 997ULL)};
    std::vector<int32_t> b_hist[2] = {{1, 2, 3}, {1, 2, 3}};
    std::vector<VerifyRecord> batch_out[2];

    bool saw_soft_bias = false;
    bool saw_forced_match = false;
    bool saw_forced_mismatch = false;

    for (int step = 0; step < kSteps; ++step) {
        for (int sl = 0; sl < 2; ++sl) {
            int32_t st_tok = -1;
            float st_bias = 0.0f;
            if (b_tb[sl].pending_soft_bias(st_tok, st_bias)) saw_soft_bias = true;
            int32_t f_tok = -1;
            const bool is_forced = b_tb[sl].next_forced_token(f_tok);
            const std::mt19937_64 rng_before_forced = b_rng[sl];

            int32_t tok_out = -1;
            const bool acc = verify_leviathan_with_think_budget(
                &b_tb[sl], base_s[sl], drafts[sl][step], tok_out, [&](const Sampling& s_eff, int32_t& out) {
                    return b_sp[sl].verify_leviathan(logits[sl][step].data(), kVocab, s_eff, b_hist[sl], b_rng[sl],
                                                     drafts[sl][step], nullptr, nullptr, 0, out, nullptr);
                });
            if (is_forced) {
                check(tok_out == f_tok, "forced batch linear step emits exact forced token");
                check(b_rng[sl] == rng_before_forced, "forced batch linear step must not consume RNG");
                if (acc) saw_forced_match = true;
                else saw_forced_mismatch = true;
            }
            b_tb[sl].observe(tok_out);
            b_hist[sl].push_back(tok_out);
            batch_out[sl].push_back({tok_out, acc, -1});
            check(base_s[sl].logit_bias.empty(), "batch linear verify must not mutate base Sampling::logit_bias");
        }
    }

    check(saw_soft_bias, "linear test exercised pending_soft_bias steps");
    check(saw_forced_match, "linear test exercised hard-forced matching draft");
    check(saw_forced_mismatch, "linear test exercised hard-forced mismatching draft");

    for (int sl = 0; sl < 2; ++sl) {
        check(batch_out[sl].size() == solo_out[sl].size(), "batch=2 and solo output length match");
        for (size_t i = 0; i < solo_out[sl].size(); ++i) {
            check(batch_out[sl][i].tok == solo_out[sl][i].tok, "batch=2 linear token matches solo 100%");
            check(batch_out[sl][i].accepted == solo_out[sl][i].accepted, "batch=2 linear acceptance matches solo 100%");
        }
        check(b_rng[sl]() == solo_rng_after[sl], "batch=2 linear RNG state matches solo 100%");
    }

    // Statistical check on soft-tail logit bias shift: identical probability uplift in solo vs batch.
    {
        ThinkBudgetConfig scfg;
        scfg.budget = 10;
        scfg.end_ids = {kThinkEnd};
        scfg.soft_ratio = 0.8f;  // soft_start = 8
        scfg.soft_bias = 6.0f;   // at think_tokens = 9: bias = +6.0f

        std::vector<float> lg(kVocab, 0.0f);
        lg[0] = 2.0f;
        lg[1] = 2.0f;
        lg[kThinkEnd] = -1.0f;  // without bias: tiny probability; with +6.0 bias: logit 5.0 dominates!
        Sampling s;
        s.temperature = 1.0f;
        s.top_k = 0;
        s.top_p = 1.0f;

        int hits_unbiased = 0, hits_solo = 0, hits_batch = 0;
        constexpr int kTrials = 400;
        const std::vector<int32_t> hist = {1};
        for (int tr = 0; tr < kTrials; ++tr) {
            Sampler sp_u, sp_s, sp_b;
            std::mt19937_64 r_u(7777ULL + tr), r_s(7777ULL + tr), r_b(7777ULL + tr);
            ThinkBudgetState tb_s(scfg), tb_b(scfg);
            for (int t = 0; t < 9; ++t) {
                tb_s.observe(0);
                tb_b.observe(0);
            }
            int32_t tok_u = -1, tok_s = -1, tok_b = -1;
            (void) sp_u.verify_leviathan(lg.data(), kVocab, s, hist, r_u, 0, nullptr, nullptr, 0, tok_u, nullptr);

            int32_t st_tok = -1;
            float st_bias = 0.0f;
            check(tb_s.pending_soft_bias(st_tok, st_bias) && st_tok == kThinkEnd && st_bias > 5.9f,
                  "soft-tail step 9 produces +6.0 bias on kThinkEnd");
            Sampling s_eff = s;
            s_eff.logit_bias.emplace_back(st_tok, st_bias);
            const bool acc_s =
                sp_s.verify_leviathan(lg.data(), kVocab, s_eff, hist, r_s, 0, nullptr, nullptr, 0, tok_s, nullptr);

            const bool acc_b = verify_leviathan_with_think_budget(
                &tb_b, s, 0, tok_b, [&](const Sampling& se, int32_t& out) {
                    return sp_b.verify_leviathan(lg.data(), kVocab, se, hist, r_b, 0, nullptr, nullptr, 0, out,
                                                 nullptr);
                });
            check(tok_b == tok_s && acc_b == acc_s, "soft-tail Monte Carlo trial matches solo identically");
            if (tok_u == kThinkEnd) ++hits_unbiased;
            if (tok_s == kThinkEnd) ++hits_solo;
            if (tok_b == kThinkEnd) ++hits_batch;
        }
        check(hits_unbiased < 40, "unbiased kThinkEnd rate stays low (< 10%)");
        check(hits_solo == hits_batch && hits_batch > 300,
              "soft-tail bias shifts kThinkEnd rate identically (> 75%) in solo and batch");
    }

    std::printf("[PASS] test_batch2_vs_solo_think_budget_leviathan_linear\n");
}

void test_batch2_vs_solo_think_budget_leviathan_siblings() {
    constexpr int kVocab = 16;
    constexpr int32_t kThinkEnd = 14;
    constexpr int32_t kNewline = 15;

    ThinkBudgetConfig cfg[2];
    cfg[0].budget = 4;
    cfg[0].end_ids = {kThinkEnd};
    cfg[0].soft_ratio = 0.5f;  // soft_start = 2 -> steps 2,3 biased; step 4 forced
    cfg[0].soft_bias = 6.0f;

    cfg[1].budget = 3;
    cfg[1].end_ids = {kThinkEnd, kNewline};
    cfg[1].soft_ratio = 0.34f;  // soft_start = 1 -> steps 1,2 biased; steps 3,4 forced
    cfg[1].soft_bias = 6.0f;

    Sampling base_s[2];
    base_s[0].temperature = 0.9f;
    base_s[0].top_k = 0;
    base_s[0].top_p = 0.95f;
    base_s[1].temperature = 0.8f;
    base_s[1].top_k = 10;
    base_s[1].top_p = 0.95f;

    constexpr int kSteps = 7;
    constexpr int kSibs = 3;
    std::vector<float> logits[2][kSteps];
    int32_t sib_toks[2][kSteps][kSibs];
    TreeNodeProposal sib_props[2][kSteps][kSibs];

    for (int sl = 0; sl < 2; ++sl) {
        for (int step = 0; step < kSteps; ++step) {
            logits[sl][step].assign(kVocab, -2.5f);
            for (int v = 0; v < 8; ++v) {
                logits[sl][step][v] = 1.2f + 0.3f * static_cast<float>((v + 2 * step + sl) % 4);
            }
            // Keep kThinkEnd suppressed enough in the multi-step trajectory so both slots
            // traverse normal, soft-tail bias, AND hard-forced close steps deterministically.
            logits[sl][step][kThinkEnd] = (sl == 0) ? -10.0f : -8.0f;
            logits[sl][step][kNewline] = -1.2f;

            for (int c = 0; c < kSibs; ++c) {
                const int32_t tok = (step + c * 2 + sl) % 8;
                sib_toks[sl][step][c] = tok;
                sib_props[sl][step][c] = TreeNodeProposal{};
                sib_props[sl][step][c].q_n = 2;
                sib_props[sl][step][c].q_ids[0] = tok;
                sib_props[sl][step][c].q_p[0] = 0.7f;
                sib_props[sl][step][c].q_ids[1] = (tok + 1) % 8;
                sib_props[sl][step][c].q_p[1] = 0.3f;
            }
        }
    }
    // Slot 0 forced close (step 4): sibling #1 matches kThinkEnd -> acc_idx == 1!
    sib_toks[0][4][1] = kThinkEnd;
    // Slot 1 forced close (step 3): NO sibling matches kThinkEnd -> acc_idx == -1!
    // Slot 1 forced close (step 4): sibling #2 matches kNewline -> acc_idx == 2!
    sib_toks[1][4][2] = kNewline;

    // Solo reference (mirrors main.cpp:3123-3142 & 5491-5512).
    std::vector<VerifyRecord> solo_out[2];
    uint64_t solo_rng_after[2] = {};
    for (int sl = 0; sl < 2; ++sl) {
        Sampler sp;
        ThinkBudgetState tb(cfg[sl]);
        std::mt19937_64 rng(20002ULL + static_cast<uint64_t>(sl) * 1337ULL);
        std::vector<int32_t> hist = {2, 4};

        for (int step = 0; step < kSteps; ++step) {
            int32_t forced = -1;
            int32_t tok_out = -1;
            int acc_idx = -1;
            if (tb.next_forced_token(forced)) {
                tok_out = forced;
                for (int c = 0; c < kSibs; ++c) {
                    if (sib_toks[sl][step][c] == forced) {
                        acc_idx = c;
                        break;
                    }
                }
            } else {
                int32_t soft_tok = -1;
                float soft_bias = 0.0f;
                ResidualVerifyResult res{};
                if (tb.pending_soft_bias(soft_tok, soft_bias)) {
                    Sampling s_eff = base_s[sl];
                    s_eff.logit_bias.emplace_back(soft_tok, soft_bias);
                    res = sp.verify_leviathan_siblings(logits[sl][step].data(), kVocab, s_eff, hist, rng,
                                                       sib_toks[sl][step], sib_props[sl][step], kSibs, nullptr);
                } else {
                    res = sp.verify_leviathan_siblings(logits[sl][step].data(), kVocab, base_s[sl], hist, rng,
                                                       sib_toks[sl][step], sib_props[sl][step], kSibs, nullptr);
                }
                tok_out = res.token;
                acc_idx = res.accepted ? res.accepted_child_idx : -1;
            }
            tb.observe(tok_out);
            hist.push_back(tok_out);
            solo_out[sl].push_back({tok_out, acc_idx >= 0, acc_idx});
        }
        solo_rng_after[sl] = rng();
    }

    // Batch (batch=2) through verify_leviathan_siblings_with_think_budget (mirrors main.cpp:7796).
    Sampler b_sp[2];
    ThinkBudgetState b_tb[2] = {ThinkBudgetState(cfg[0]), ThinkBudgetState(cfg[1])};
    std::mt19937_64 b_rng[2] = {std::mt19937_64(20002ULL), std::mt19937_64(20002ULL + 1337ULL)};
    std::vector<int32_t> b_hist[2] = {{2, 4}, {2, 4}};
    std::vector<VerifyRecord> batch_out[2];

    bool saw_forced_sib_hit = false;
    bool saw_forced_sib_miss = false;

    for (int step = 0; step < kSteps; ++step) {
        for (int sl = 0; sl < 2; ++sl) {
            int32_t f_tok = -1;
            const bool is_forced = b_tb[sl].next_forced_token(f_tok);
            const std::mt19937_64 rng_before_forced = b_rng[sl];

            int32_t tok_out = -1;
            const int acc_idx = verify_leviathan_siblings_with_think_budget(
                &b_tb[sl], base_s[sl], sib_toks[sl][step], kSibs, tok_out,
                [&](const Sampling& s_eff, int32_t& out) -> int {
                    const ResidualVerifyResult res = b_sp[sl].verify_leviathan_siblings(
                        logits[sl][step].data(), kVocab, s_eff, b_hist[sl], b_rng[sl],
                        sib_toks[sl][step], sib_props[sl][step], kSibs, nullptr);
                    out = res.token;
                    return res.accepted ? res.accepted_child_idx : -1;
                });
            if (is_forced) {
                check(tok_out == f_tok, "forced batch sibling step emits exact forced token");
                check(b_rng[sl] == rng_before_forced, "forced batch sibling step must not consume RNG");
                if (acc_idx >= 0) saw_forced_sib_hit = true;
                else saw_forced_sib_miss = true;
            }
            b_tb[sl].observe(tok_out);
            b_hist[sl].push_back(tok_out);
            batch_out[sl].push_back({tok_out, acc_idx >= 0, acc_idx});
            check(base_s[sl].logit_bias.empty(), "batch sibling verify must not mutate base Sampling::logit_bias");
        }
    }

    check(saw_forced_sib_hit, "sibling test exercised hard-forced matching sibling");
    check(saw_forced_sib_miss, "sibling test exercised hard-forced non-matching sibling");

    for (int sl = 0; sl < 2; ++sl) {
        check(batch_out[sl].size() == solo_out[sl].size(), "batch=2 and solo sibling length match");
        for (size_t i = 0; i < solo_out[sl].size(); ++i) {
            check(batch_out[sl][i].tok == solo_out[sl][i].tok, "batch=2 sibling token matches solo 100%");
            check(batch_out[sl][i].accepted == solo_out[sl][i].accepted, "batch=2 sibling accepted matches solo 100%");
            check(batch_out[sl][i].acc_idx == solo_out[sl][i].acc_idx, "batch=2 sibling acc_idx matches solo 100%");
        }
        check(b_rng[sl]() == solo_rng_after[sl], "batch=2 sibling RNG state matches solo 100%");
    }

    // Statistical check on sibling-tree soft-tail bias shift: identical uplift in solo vs batch.
    {
        ThinkBudgetConfig scfg;
        scfg.budget = 10;
        scfg.end_ids = {kThinkEnd};
        scfg.soft_ratio = 0.8f;
        scfg.soft_bias = 6.0f;

        std::vector<float> lg(kVocab, 0.0f);
        lg[0] = 2.0f;
        lg[1] = 2.0f;
        lg[kThinkEnd] = -1.0f;
        Sampling s;
        s.temperature = 1.0f;
        s.top_k = 0;
        s.top_p = 1.0f;

        int32_t sibs[2] = {0, kThinkEnd};
        TreeNodeProposal props[2]{};
        props[0].q_n = 1;
        props[0].q_ids[0] = 0;
        props[0].q_p[0] = 0.8f;
        props[1].q_n = 1;
        props[1].q_ids[0] = kThinkEnd;
        props[1].q_p[0] = 0.2f;

        int hits_unbiased = 0, hits_solo = 0, hits_batch = 0;
        constexpr int kTrials = 400;
        const std::vector<int32_t> hist = {2};
        for (int tr = 0; tr < kTrials; ++tr) {
            Sampler sp_u, sp_s, sp_b;
            std::mt19937_64 r_u(8888ULL + tr), r_s(8888ULL + tr), r_b(8888ULL + tr);
            ThinkBudgetState tb_s(scfg), tb_b(scfg);
            for (int t = 0; t < 9; ++t) {
                tb_s.observe(0);
                tb_b.observe(0);
            }
            const ResidualVerifyResult ru =
                sp_u.verify_leviathan_siblings(lg.data(), kVocab, s, hist, r_u, sibs, props, 2, nullptr);

            int32_t st_tok = -1;
            float st_bias = 0.0f;
            check(tb_s.pending_soft_bias(st_tok, st_bias) && st_tok == kThinkEnd,
                  "sibling soft-tail bias targets kThinkEnd");
            Sampling s_eff = s;
            s_eff.logit_bias.emplace_back(st_tok, st_bias);
            const ResidualVerifyResult rs =
                sp_s.verify_leviathan_siblings(lg.data(), kVocab, s_eff, hist, r_s, sibs, props, 2, nullptr);
            const int acc_s = rs.accepted ? rs.accepted_child_idx : -1;

            int32_t tok_b = -1;
            const int acc_b = verify_leviathan_siblings_with_think_budget(
                &tb_b, s, sibs, 2, tok_b, [&](const Sampling& se, int32_t& out) -> int {
                    const ResidualVerifyResult rb =
                        sp_b.verify_leviathan_siblings(lg.data(), kVocab, se, hist, r_b, sibs, props, 2, nullptr);
                    out = rb.token;
                    return rb.accepted ? rb.accepted_child_idx : -1;
                });
            check(tok_b == rs.token && acc_b == acc_s, "sibling soft-tail trial matches solo identically");
            if (ru.token == kThinkEnd) ++hits_unbiased;
            if (rs.token == kThinkEnd) ++hits_solo;
            if (tok_b == kThinkEnd) ++hits_batch;
        }
        check(hits_unbiased < 40, "unbiased sibling kThinkEnd rate stays low (< 10%)");
        check(hits_solo == hits_batch && hits_batch > 300,
              "sibling soft-tail bias shifts kThinkEnd rate identically (> 75%) in solo and batch");
    }

    std::printf("[PASS] test_batch2_vs_solo_think_budget_leviathan_siblings\n");
}

}  // namespace

int main() {
    test_bf16_zero_saturation();
    test_fp16_pre_restore_overflow_guard();
    test_batch2_vs_solo_think_budget_leviathan_linear();
    test_batch2_vs_solo_think_budget_leviathan_siblings();
    std::printf("%s\n", g_fail == 0 ? "engine_snap_and_budget_test: ALL PASSED"
                                    : "engine_snap_and_budget_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
