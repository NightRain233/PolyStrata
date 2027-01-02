// src/poly/muse_glimmer_core_test.cpp - Core synthetic end-to-end verification for Meta Muse Glimmer 1.5:
//   - FP64 CPU reference parity (weightless embd_norm, split/fused QKV + gate, QK-norm, SWA RoPE / Global NoPE,
//     16:1 GQA, FP16 / Q8_0 KV, post-norms, logit_scale, softcap)
//   - --batch 2/4 multi-sequence step() parity vs solo decode
//   - save_card_rows/load_card_rows, save_state/load_state, save_extra_only/restore_extra_only, live_trim_floor
//   - DFlash2 block_size=4 & block_size=16 (H=3584 > 3072) synthetic parity, burst_window, negative error paths
//   - Engine::images() injection embd_norm + DFlash2 parity
//   - CUDA Flash128 V2 (STRATA_POLY_FLASH128_V2=0|1|2) attend_batch parity & Split-K lifecycle
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#if defined(STRATA_GPU_METAL)
#include "poly_env.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "wide_mmvq.hpp"
#if !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::poly;
using namespace strata::poly::muse_test;

void test_prefill_and_decode_parity(const std::string& tmp) {
    std::printf("[1/6] Prefill + incremental decode parity (16:1 GQA, SWA NORM RoPE + Global NoPE, FP16 & Q8_0)...\n");

    // 1A: n_embd=192, n_head=16, n_kv=1 (16:1 GQA), head_dim=64 (q_dim=1024 != 192), window=8
    MuseSpec sp;
    const auto w = generate_muse_weights(sp, 1001u);
    const std::string gguf_split = join_path(tmp, "muse_16gqa_d64.gguf");
    write_muse_gguf(gguf_split, w);

    const std::vector<int32_t> tokens = {
        3, 17, 5, 42, 11, 29, 8, 53, 1, 24, 37, 61, 14, 2, 48, 19, 33, 7, 55, 12, 26, 40
    };  // 22 tokens: > window(8) and >= kStageRows(16) and past ring wrap when prompt_batch=8 (ring=16)!
    const auto ref = CpuRef::run(w, tokens);

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        const float tol = (fmt == KvFmt::kQ8_0) ? 2.5e-2f : 2e-3f;

        // One-shot batched prefill (n = 20 >= kStageRows, exercising attend_batch + SWA ring wrap + Global NoPE)
        Options o;
        o.model = gguf_split;
        o.max_context = 64;
        o.prompt_batch = 32;
        o.kv_format = fmt;
        o.graphs = true;
        auto e = Engine::open(o);
        e->eval(tokens.data(), 20, true);
        const auto pre20 = read_logits(*e);
        const float prefill_err = max_abs_diff(pre20, ref[19]);
        std::printf("  [d64 %s] one-shot prefill(20) max_abs=%.6f (tol=%.4f)\n", kv_fmt_name(fmt), prefill_err, tol);
        CHECK(prefill_err < tol, "one-shot prefill(20) parity exceeded tolerance");
        CHECK(argmax_of(pre20) == argmax_of(std::vector<float>(ref[19].begin(), ref[19].end())),
              "one-shot prefill(20) top1 diverged from CPU reference");

        // Continue incremental decode past prefill
        std::vector<std::vector<float>> post_logits;
        float worst_post = 0.f;
        for (int t = 20; t < (int) tokens.size(); ++t) {
            e->eval(&tokens[(size_t) t], 1, true);
            const auto lg = read_logits(*e);
            const float dec_err = max_abs_diff(lg, ref[(size_t) t]);
            worst_post = std::max(worst_post, dec_err);
            post_logits.push_back(lg);
        }
        std::printf("  [d64 %s] post-prefill decode(20..21) max_abs=%.6f (tol=%.4f)\n", kv_fmt_name(fmt), worst_post, tol);
        CHECK(worst_post < tol, "post-prefill incremental decode parity exceeded tolerance");

        // read() + end_read() + eval() path (serving prefill flow)
        e->reset();
        e->read(tokens.data(), 19);
        e->end_read();
        e->eval(&tokens[19], 1, true);
        const float read_err = max_abs_diff(read_logits(*e), ref[19]);
        std::printf("  [d64 %s] read(19)+end_read+eval(1) max_abs=%.6f (tol=%.4f)\n", kv_fmt_name(fmt), read_err, tol);
        CHECK(read_err < tol, "read(19) + end_read() + eval(1) parity exceeded tolerance");

        // Pure token-by-token decode from pos=0 past SWA window (8) AND ring wrap (ring = 8 + 8 = 16 -> pos=21 wraps!)
        Options o_step = o;
        o_step.prompt_batch = 8;  // ring_ = min(64, 8 + 8) = 16 < 22 -> guarantees SWA ring wrap!
        auto e_step = Engine::open(o_step);
        auto* mg = dynamic_cast<MuseGlimmer*>(e_step.get());
        CHECK(mg != nullptr, "expected MuseGlimmer engine");
        CHECK(SaveExtraOnlyTestAccess::ring(*mg) == 16, "expected SWA ring == 16");
        float worst_step = 0.f;
        float prefill_vs_step = 0.f;
        for (int t = 0; t < (int) tokens.size(); ++t) {
            e_step->eval(&tokens[(size_t) t], 1, true);
            const auto lg = read_logits(*e_step);
            worst_step = std::max(worst_step, max_abs_diff(lg, ref[(size_t) t]));
            if (t == 19) prefill_vs_step = std::max(prefill_vs_step, max_abs_diff_f32(lg, pre20));
            if (t >= 20) prefill_vs_step = std::max(prefill_vs_step, max_abs_diff_f32(lg, post_logits[(size_t) (t - 20)]));
        }
        std::printf("  [d64 %s] step-by-step(0..21, ring=16 wrap) worst max_abs=%.6f, prefill-vs-step=%.6f\n",
                    kv_fmt_name(fmt), worst_step, prefill_vs_step);
        CHECK(worst_step < tol, "step-by-step ring-wrap parity exceeded tolerance");
        CHECK(prefill_vs_step < 1e-3f, "batched prefill vs step-by-step decode diverged");
    }

    // 1B: Fused attn_qkv.weight + underscore arch "muse_glimmer" + omitted sliding_window_pattern (default 3:1)
    MuseSpec sp_fused = sp;
    sp_fused.arch = "muse_glimmer";
    sp_fused.fused_qkv = true;
    sp_fused.omit_swa_pattern = true;
    MuseWeights w_fused = w;
    w_fused.sp = sp_fused;
    const std::string gguf_fused = join_path(tmp, "muse_fused_underscore.gguf");
    write_muse_gguf(gguf_fused, w_fused);
    {
        Options o;
        o.model = gguf_fused;
        o.max_context = 64;
        o.prompt_batch = 32;
        o.kv_format = KvFmt::kFp16;
        auto e = Engine::open(o);
        e->eval(tokens.data(), 18, true);
        const float err_pre = max_abs_diff(read_logits(*e), ref[17]);
        e->eval(&tokens[18], 1, true);
        const float err_dec = max_abs_diff(read_logits(*e), ref[18]);
        std::printf("  [fused muse_glimmer default-3:1] prefill=%.6f decode=%.6f\n", err_pre, err_dec);
        CHECK(err_pre < 2e-3f && err_dec < 2e-3f, "fused attn_qkv / muse_glimmer parity failed");
    }

    // 1C: Exact real Muse Glimmer 16:1 GQA head shape (32 Q heads, 2 KV heads, head_dim = 128, q_dim = 4096 != n_embd = 256)
    MuseSpec sp128;
    sp128.n_layer = 4;
    sp128.n_embd = 256;
    sp128.n_ff = 512;
    sp128.n_head = 32;
    sp128.n_kv = 2;       // exact 16:1 GQA!
    sp128.head_dim = 128; // q_dim = 4096 != 256!
    sp128.n_rot = 128;
    sp128.window = 8;
    sp128.logit_scale = 0.1961161345243454f;
    sp128.softcap = 20.0f;
    const auto w128 = generate_muse_weights(sp128, 2026u);
    const std::string gguf_128 = join_path(tmp, "muse_32q_2kv_d128.gguf");
    write_muse_gguf(gguf_128, w128);
    const auto ref128 = CpuRef::run(w128, tokens);

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        const float tol = (fmt == KvFmt::kQ8_0) ? 2.5e-2f : 2e-3f;
        Options o;
        o.model = gguf_128;
        o.max_context = 64;
        o.prompt_batch = 32;
        o.kv_format = fmt;
        auto e = Engine::open(o);
        e->eval(tokens.data(), 18, true);
        const auto pre18 = read_logits(*e);
        const float err_pre = max_abs_diff(pre18, ref128[17]);
        float worst_dec = 0.f;
        std::vector<std::vector<float>> dec128;
        for (int t = 18; t < (int) tokens.size(); ++t) {
            e->eval(&tokens[(size_t) t], 1, true);
            const auto lg = read_logits(*e);
            worst_dec = std::max(worst_dec, max_abs_diff(lg, ref128[(size_t) t]));
            dec128.push_back(lg);
        }
        // Also verify prefill vs pure step-by-step parity on 32Q/2KV D=128
        e->reset();
        float pre_vs_step = 0.f;
        for (int t = 0; t < (int) tokens.size(); ++t) {
            e->eval(&tokens[(size_t) t], 1, t >= 17);
            if (t == 17) pre_vs_step = std::max(pre_vs_step, max_abs_diff_f32(read_logits(*e), pre18));
            if (t >= 18) pre_vs_step = std::max(pre_vs_step, max_abs_diff_f32(read_logits(*e), dec128[(size_t) (t - 18)]));
        }
        std::printf("  [32Q/2KV D=128 %s] prefill(18)=%.6f decode(18..21)=%.6f prefill-vs-step=%.6f\n",
                    kv_fmt_name(fmt), err_pre, worst_dec, pre_vs_step);
        CHECK(err_pre < tol && worst_dec < tol, "32Q/2KV D=128 parity exceeded tolerance");
        const float step_tol = (fmt == KvFmt::kFp16) ? 2e-3f : 1e-2f;
        CHECK(pre_vs_step < step_tol, "32Q/2KV D=128 prefill vs step-by-step diverged");
    }

    // 1D: Fused axpy -> norm_proj_in parity vs FP64 CPU reference across n=64 (>= kStageRows=32 prefill), n=8 (window), n=1
    {
        std::vector<int32_t> long_toks(74);
        for (size_t i = 0; i < long_toks.size(); ++i) long_toks[i] = (int32_t) ((i * 7u + 3u) % (size_t) sp128.n_vocab);
        const auto ref_long = CpuRef::run(w128, long_toks);

        Options o;
        o.model = gguf_128;
        o.max_context = 128;
        o.prompt_batch = 64;
        o.window = 8;
        o.kv_format = KvFmt::kFp16;
        o.graphs = true;
        auto e = Engine::open(o);

        // n = 64 prefill (>= kStageRows=32 -> hits add_rms_norm_half + attend_batch + deferred post_ffn!)
        e->eval(long_toks.data(), 64, true);
        const float err_p64 = max_abs_diff(read_logits(*e), ref_long[63]);

        // n = 8 decode window() (hits native_add_rms_norm_q8_1 + deferred post_ffn!)
        e->window(long_toks.data() + 64, 8);
        float err_w8 = 0.f;
        for (int i = 0; i < 8; ++i) {
            err_w8 = std::max(err_w8, max_abs_diff(read_logits_of(*e, i), ref_long[(size_t) (64 + i)]));
        }
        e->keep(8);

        // n = 1 incremental decode
        float err_d1 = 0.f;
        for (int t = 72; t < 74; ++t) {
            e->eval(&long_toks[(size_t) t], 1, true);
            err_d1 = std::max(err_d1, max_abs_diff(read_logits(*e), ref_long[(size_t) t]));
        }
        std::printf("  [fused axpy->norm_proj_in vs FP64] n=64:%.6f n=8:%.6f n=1:%.6f\n", err_p64, err_w8, err_d1);
        CHECK(err_p64 < 2e-3f && err_w8 < 2e-3f && err_d1 < 2e-3f,
              "fused axpy->norm_proj_in parity exceeded 2e-3f across n=64/8/1");
    }

    // 1E: 32Q/2KV D=128 (16:1 GQA) long prefill (n=128) + multi-split decode (n=16, 8, 4, 1) across SWA ring wrap
    // Exercises CUDA Flash128<16, Q8> prefill + Split-K FlashDecoding G=16 (with same-process =1 vs =0 A/B on CUDA).
    {
        MuseSpec sp_l;
        sp_l.n_layer = 4;
        sp_l.n_embd = 128;
        sp_l.n_ff = 256;
        sp_l.n_head = 32;
        sp_l.n_kv = 2;       // exact 16:1 GQA
        sp_l.head_dim = 128; // exact D=128
        sp_l.n_rot = 128;
        sp_l.n_vocab = 64;
        sp_l.window = 32;
        sp_l.logit_scale = 0.1961161345243454f;
        sp_l.softcap = 20.0f;
        const auto w_l = generate_muse_weights(sp_l, 2029u);
        const std::string gguf_l = join_path(tmp, "muse_32q_2kv_d128_long.gguf");
        write_muse_gguf(gguf_l, w_l);

        const int w_big = std::min(16, DFlash2Drafter::kMaxBlockRows);
        const int n_total = 128 + w_big + 8 + 4 + 12;  // 168 (> ring=160 -> wraps SWA ring!)
        std::vector<int32_t> ltoks((size_t) n_total);
        for (int i = 0; i < n_total; ++i) ltoks[(size_t) i] = (i * 11 + 5) % sp_l.n_vocab;
        const auto ref_l = CpuRef::run(w_l, ltoks);

        auto run_seq = [&](KvFmt fmt) {
            Options o;
            o.model = gguf_l;
            o.max_context = 256;
            o.prompt_batch = 128;  // ring_ = min(256, 32 + 128) = 160
            o.window = w_big;
            o.kv_format = fmt;
            o.graphs = true;
            auto e = Engine::open(o);
            std::vector<std::vector<float>> out;
            // Prefill n=128
            e->eval(ltoks.data(), 128, true);
            out.push_back(read_logits(*e));
            int p = 128;
            // Decode windows: w_big (16), 8, 4
            for (int ws : {w_big, 8, 4}) {
                e->window(ltoks.data() + p, ws);
                for (int i = 0; i < ws; ++i) out.push_back(read_logits_of(*e, i));
                e->keep(ws);
                p += ws;
            }
            // Incremental decode n=1 crossing ring=160 wrap
            for (; p < n_total; ++p) {
                e->eval(&ltoks[(size_t) p], 1, true);
                out.push_back(read_logits(*e));
            }
            return out;
        };

        for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
            const float tol = (fmt == KvFmt::kQ8_0) ? 2.5e-2f : 2e-3f;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            struct FlashDecGuard {
                ~FlashDecGuard() { set_flash_dec_g16_for_test(-1); }
            } fguard;
            set_flash_dec_g16_for_test(1);
            const auto out_on = run_seq(fmt);
            set_flash_dec_g16_for_test(0);
            const auto out_off = run_seq(fmt);
            set_flash_dec_g16_for_test(-1);
#else
            const auto out_on = run_seq(fmt);
#endif
            float err_pre = max_abs_diff(out_on[0], ref_l[127]);
            float err_w16 = 0.f, err_w8 = 0.f, err_w4 = 0.f, err_d1 = 0.f;
            int idx = 1;
            for (int i = 0; i < w_big; ++i, ++idx)
                err_w16 = std::max(err_w16, max_abs_diff(out_on[(size_t) idx], ref_l[(size_t) (128 + i)]));
            for (int i = 0; i < 8; ++i, ++idx)
                err_w8 = std::max(err_w8, max_abs_diff(out_on[(size_t) idx], ref_l[(size_t) (128 + w_big + i)]));
            for (int i = 0; i < 4; ++i, ++idx)
                err_w4 = std::max(err_w4, max_abs_diff(out_on[(size_t) idx], ref_l[(size_t) (128 + w_big + 8 + i)]));
            for (int i = 0; i < 12; ++i, ++idx)
                err_d1 = std::max(err_d1, max_abs_diff(out_on[(size_t) idx], ref_l[(size_t) (128 + w_big + 12 + i)]));
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            float ab_diff = 0.f;
            for (size_t i = 0; i < out_on.size(); ++i) ab_diff = std::max(ab_diff, max_abs_diff_f32(out_on[i], out_off[i]));
            std::printf("  [G16 D128 long %s] pre128=%.6f w%d=%.6f w8=%.6f w4=%.6f d1(wrap)=%.6f flash_ab=%.6f\n",
                        kv_fmt_name(fmt), err_pre, w_big, err_w16, err_w8, err_w4, err_d1, ab_diff);
            CHECK(ab_diff < tol, "CUDA FlashDecG16=1 vs =0 A/B diverged");
#else
            std::printf("  [G16 D128 long %s] pre128=%.6f w%d=%.6f w8=%.6f w4=%.6f d1(wrap)=%.6f\n",
                        kv_fmt_name(fmt), err_pre, w_big, err_w16, err_w8, err_w4, err_d1);
#endif
            CHECK(err_pre < tol && err_w16 < tol && err_w8 < tol && err_w4 < tol && err_d1 < tol,
                  "G16 D128 long prefill/decode parity exceeded tolerance");
        }
    }

#if defined(STRATA_GPU_METAL)
    // Verify Metal KvFmt::kAuto resolves to kQ8_0 on Muse Glimmer.
    {
        Options o;
        o.model = gguf_128;
        o.max_context = 64;
        o.prompt_batch = 32;
        o.kv_format = KvFmt::kAuto;
        auto e = Engine::open(o);
        CHECK(e->kv_format() == (int) KvFmt::kQ8_0, "Metal KvFmt::kAuto must resolve to Q8_0 for muse-glimmer");
    }
#endif
}

void test_batch_step_parity(const std::string& tmp) {
    std::printf("[2/6] Multi-sequence --batch 2 step() parity against solo decode (FP16 & Q8_0)...\n");
    MuseSpec sp;
    const auto w = generate_muse_weights(sp, 3003u);
    const std::string gguf = join_path(tmp, "muse_batch.gguf");
    write_muse_gguf(gguf, w);

    const std::vector<int32_t> s0_toks = {1, 9, 14, 22, 31, 4, 18, 50, 7, 13, 29, 60, 2, 41};
    const std::vector<int32_t> s1_toks = {5, 19, 3, 27, 44, 11, 8, 35, 16, 49, 21, 6, 38, 12};

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        Options o_solo;
        o_solo.model = gguf;
        o_solo.max_context = 64;
        o_solo.prompt_batch = 8;
        o_solo.kv_format = fmt;
        auto solo0 = Engine::open(o_solo);
        auto solo1 = Engine::open(o_solo);
        solo0->read(s0_toks.data(), 6);
        solo0->end_read();
        solo1->read(s1_toks.data(), 4);
        solo1->end_read();

        Options o_bat = o_solo;
        o_bat.batch = 2;
        auto bat = Engine::open(o_bat);
        bat->bind(1);
        bat->read(s0_toks.data(), 6);
        bat->end_read();
        bat->bind(2);
        bat->read(s1_toks.data(), 4);
        bat->end_read();

        float worst0 = 0.f, worst1 = 0.f;
        for (int step_i = 0; step_i < 8; ++step_i) {
            const int32_t t0 = s0_toks[(size_t) (6 + step_i)];
            const int32_t t1 = s1_toks[(size_t) (4 + step_i)];
            solo0->eval(&t0, 1, true);
            solo1->eval(&t1, 1, true);
            const auto ref0 = read_logits(*solo0);
            const auto ref1 = read_logits(*solo1);

            const int seqs[2] = {1, 2};
            const int32_t toks[2] = {t0, t1};
            bat->step(seqs, toks, 2);
            const auto l0 = read_logits_of(*bat, 0);
            const auto l1 = read_logits_of(*bat, 1);
            worst0 = std::max(worst0, max_abs_diff_f32(l0, ref0));
            worst1 = std::max(worst1, max_abs_diff_f32(l1, ref1));
        }
        std::printf("  [batch=2 %s] seq0 max_abs=%.6f, seq1 max_abs=%.6f\n", kv_fmt_name(fmt), worst0, worst1);
        CHECK(worst0 < 1e-3f && worst1 < 1e-3f, "batch step() diverged from solo decode");
    }

    // 2B: 32Q/2KV D=128 (16:1 GQA) --batch 4 step() parity across SWA ring wrap & multi-split Global NoPE
    // Exercises CUDA batched store_{q8,f16}_rows_ring + attend_seqs_g16 (FP16 & Q8_0, SWA & Global).
    {
        MuseSpec sp4;
        sp4.n_layer = 4;
        sp4.n_embd = 128;
        sp4.n_ff = 256;
        sp4.n_head = 32;
        sp4.n_kv = 2;       // exact 16:1 GQA
        sp4.head_dim = 128; // exact D=128
        sp4.n_rot = 128;
        sp4.n_vocab = 64;
        sp4.window = 16;
        const auto w4 = generate_muse_weights(sp4, 3104u);
        const std::string gguf4 = join_path(tmp, "muse_batch4_g16_d128.gguf");
        write_muse_gguf(gguf4, w4);

        const int pre_lens[4] = {10, 22, 35, 68};  // crosses SWA window=16, ring=32 wrap, and multi-split (>64)!
        constexpr int kSteps = 12;
        std::vector<std::vector<int32_t>> seq_toks(4);
        for (int s = 0; s < 4; ++s) {
            seq_toks[(size_t) s].resize((size_t) (pre_lens[s] + kSteps));
            for (int t = 0; t < pre_lens[s] + kSteps; ++t) {
                seq_toks[(size_t) s][(size_t) t] = (t * (5 + 2 * s) + 3 * s + 1) % sp4.n_vocab;
            }
        }

        auto run_batch4 = [&](KvFmt fmt, int g16_mode) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            struct FGuard {
                ~FGuard() { set_flash_dec_g16_for_test(-1); }
            } fg;
            set_flash_dec_g16_for_test(g16_mode);
#else
            (void) g16_mode;
#endif
            Options o_solo;
            o_solo.model = gguf4;
            o_solo.max_context = 192;
            o_solo.prompt_batch = 16;  // ring_ = min(192, 16 + 16) = 32
            o_solo.kv_format = fmt;
            o_solo.graphs = true;
            std::vector<std::unique_ptr<Engine>> solos;
            for (int s = 0; s < 4; ++s) {
                solos.push_back(Engine::open(o_solo));
                read_chunked(*solos.back(), seq_toks[(size_t) s].data(), pre_lens[s]);
                solos.back()->end_read();
            }

            Options o_bat = o_solo;
            o_bat.batch = 4;
            auto bat = Engine::open(o_bat);
            for (int s = 0; s < 4; ++s) {
                bat->bind(s + 1);
                read_chunked(*bat, seq_toks[(size_t) s].data(), pre_lens[s]);
                bat->end_read();
            }

            float worst = 0.f;
            for (int step_i = 0; step_i < kSteps; ++step_i) {
                const int seqs[4] = {1, 2, 3, 4};
                int32_t toks[4] = {};
                std::vector<std::vector<float>> refs(4);
                for (int s = 0; s < 4; ++s) {
                    toks[s] = seq_toks[(size_t) s][(size_t) (pre_lens[s] + step_i)];
                    solos[(size_t) s]->eval(&toks[s], 1, true);
                    refs[(size_t) s] = read_logits(*solos[(size_t) s]);
                }
                bat->step(seqs, toks, 4);
                for (int s = 0; s < 4; ++s) {
                    worst = std::max(worst, max_abs_diff_f32(read_logits_of(*bat, s), refs[(size_t) s]));
                }
            }
            return worst;
        };

        for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
            const float tol = (fmt == KvFmt::kQ8_0) ? 2e-3f : 1e-3f;
            const float w_on = run_batch4(fmt, 1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            const float w_off = run_batch4(fmt, 0);
            std::printf("  [batch=4 G16 D128 %s] flash_g16=1 max_abs=%.6f, flash_g16=0 max_abs=%.6f\n",
                        kv_fmt_name(fmt), w_on, w_off);
            CHECK(w_on < tol && w_off < tol, "batch=4 G16 D128 step() diverged from solo decode");
#else
            std::printf("  [batch=4 G16 D128 %s] max_abs=%.6f\n", kv_fmt_name(fmt), w_on);
            CHECK(w_on < tol, "batch=4 G16 D128 step() diverged from solo decode");
#endif
        }
    }
}

void test_save_restore_and_live_trim_floor(const std::string& tmp) {
    std::printf("[3/6] save_card_rows + save_extra_only/restore_extra_only + live_trim_floor() (FP16 & Q8_0)...\n");
    MuseSpec sp;
    const auto w = generate_muse_weights(sp, 4004u);
    const std::string gguf = join_path(tmp, "muse_snap.gguf");
    write_muse_gguf(gguf, w);

    const std::vector<int32_t> prefix = {2, 11, 25, 39, 7, 18, 44, 53, 9, 30, 15, 48};  // 12 > window(8)
    const std::vector<int32_t> branch_a = {6, 21, 34, 49, 13, 28};                      // crosses ring wrap (12+6=18 > 16)
    const std::vector<int32_t> branch_b = {61, 55, 40, 29, 17, 3, 24, 51};              // pollutes ring & global KV

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        Options o;
        o.model = gguf;
        o.max_context = 64;
        o.prompt_batch = 8;  // ring_ = 16, keep_ = 8
        o.kv_format = fmt;
        auto e = Engine::open(o);
        auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
        CHECK(mg != nullptr, "expected MuseGlimmer");
        CHECK(SaveExtraOnlyTestAccess::n_swa(*mg) == 3 && SaveExtraOnlyTestAccess::n_full(*mg) == 1,
              "expected 3 SWA + 1 Global layers");
        CHECK(e->live_trim_floor() == 0, "initial live_trim_floor must be 0");

        // Run prefix (pos=12 < ring=16 -> ring hasn't wrapped yet, floor stays 0)
        read_chunked(*e, prefix.data(), (int) prefix.size());
        CHECK(e->live_trim_floor() == 0, "live_trim_floor before ring wrap must be 0");

        // Snapshot global rows + SWA state at pos=12
        const int64_t snap_pos = e->pos();
        const size_t row_b = e->row_bytes();
        const size_t state_b = e->state_bytes();
        const size_t extra_b = SaveExtraOnlyTestAccess::extra_bytes(*mg);
        CHECK(row_b > 0 && state_b == extra_b && extra_b > 0, "unexpected row_bytes / extra_bytes");

        std::vector<uint8_t> saved_rows((size_t) snap_pos * row_b);
        std::vector<uint8_t> saved_state(state_b);
        std::vector<uint8_t> saved_extra(extra_b);
        e->save_rows(0, snap_pos, saved_rows.data());
        e->save_state(saved_state.data());
        SaveExtraOnlyTestAccess::save_extra_only(*mg, saved_extra.data());
        CHECK(saved_state == saved_extra, "save_state and save_extra_only payloads must match identically");

        // Evaluate branch_a to get reference logits (crossing ring=16 wrap at pos=18!)
        std::vector<std::vector<float>> ref_a;
        for (int32_t tok : branch_a) {
            e->eval(&tok, 1, true);
            ref_a.push_back(read_logits(*e));
        }
        // At pos=18 with ring=16, keep=8: earliest intact row lo = 18 - 16 = 2 -> live_trim_floor = 2 + 8 = 10!
        const int64_t floor_wrapped = e->live_trim_floor();
        std::printf("  [%s] pos=%lld ring=16 keep=8 -> live_trim_floor=%lld\n",
                    kv_fmt_name(fmt), (long long) e->pos(), (long long) floor_wrapped);
        CHECK(floor_wrapped == 10, "expected live_trim_floor == 10 after pos=18 on ring=16, keep=8");

        // Live-rewind below live_trim_floor MUST throw; live-rewind at >= floor MUST succeed!
        bool threw_below = false;
        try {
            e->load_state(nullptr, floor_wrapped - 1);
        } catch (const std::logic_error&) {
            threw_below = true;
        }
        CHECK(threw_below, "live rewind below live_trim_floor must throw");
        e->load_state(nullptr, snap_pos);  // snap_pos = 12 >= 10 -> valid live rewind!
        CHECK(e->pos() == snap_pos, "live rewind did not update pos");
        {
            e->eval(&branch_a[0], 1, true);
            const float err_live = max_abs_diff_f32(read_logits(*e), ref_a[0]);
            CHECK(err_live == 0.f, "live rewind above live_trim_floor must reproduce exact logits");
        }

        // Pollute far past ring wrap (pos=20), then test full restore (reset + load_rows + load_state)
        read_chunked(*e, branch_b.data(), (int) branch_b.size());
        e->reset();
        e->load_rows(saved_rows.data(), 0, snap_pos, 0, snap_pos);
        e->load_state(saved_state.data(), snap_pos);
        CHECK(e->pos() == snap_pos, "full restore did not set pos");
        // After snapshot load at pos=12 with keep=8, watermark lo = 12 - 8 = 4 -> floor = 12.
        CHECK(e->live_trim_floor() == snap_pos, "watermark floor after snapshot load must equal snap_pos");
        for (size_t i = 0; i < branch_a.size(); ++i) {
            e->eval(&branch_a[i], 1, true);
            const float err = max_abs_diff_f32(read_logits(*e), ref_a[i]);
            CHECK(err == 0.f, "full snapshot restore must reproduce bit-exact logits");
        }

        // Direct save_extra_only / restore_extra_only check (after ring pollution)
        e->load_rows(saved_rows.data(), 0, snap_pos, 0, snap_pos);
        e->load_state(saved_state.data(), snap_pos);
        // Overwrite SWA rings with branch_b, then restore via restore_extra_only + load_rows + pos reset
        read_chunked(*e, branch_b.data(), (int) branch_b.size());
        e->reset();
        e->load_rows(saved_rows.data(), 0, snap_pos, 0, snap_pos);
        SaveExtraOnlyTestAccess::restore_extra_only(*mg, saved_extra.data(), snap_pos);
        // Set pos via load_state(saved_state) would also copy; verify restore_extra_only directly by re-saving!
        std::vector<uint8_t> check_extra(extra_b);
        e->load_state(saved_state.data(), snap_pos);
        SaveExtraOnlyTestAccess::save_extra_only(*mg, check_extra.data());
        CHECK(check_extra == saved_extra, "restore_extra_only round-trip mismatch");

        // Burst slack check: ring=16, keep=8 -> slack=8, so burst of t=4 needs NO extra save, while t=10 needs extra save.
        CHECK(!SaveExtraOnlyTestAccess::burst_needs_extra(*mg, 4), "burst t=4 <= slack(8) should not need extra");
        CHECK(SaveExtraOnlyTestAccess::burst_needs_extra(*mg, 10), "burst t=10 > slack(8) past pos=12 must need extra");
    }
}

void test_dflash2_synthetic_parity(const std::string& tmp) {
    std::printf("[4/6] Synthetic DFlash2 (block_size=4, taps=[0, 2]) tap capture & lossless decode parity...\n");
    MuseSpec sp;
    sp.n_layer = 4;
    sp.n_embd = 512;
    sp.n_ff = 512;
    sp.n_head = 16;
    sp.n_kv = 1;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = 64;
    sp.window = 8;
    sp.q8_weights = true;
    const auto w = generate_muse_weights(sp, 5005u);
    const std::string gguf = join_path(tmp, "muse_df2_target.gguf");
    write_muse_gguf(gguf, w);

    const std::string df2_dir = join_path(tmp, "muse_df2_draft");
    build_synthetic_df2_dir(df2_dir, sp.n_embd, sp.n_vocab, /*block_size=*/4, /*taps=*/{0, 2}, 6006u);

    const std::vector<int32_t> prompt = {1, 5, 13, 21, 34, 55, 8, 17, 29, 43};  // 10 > window(8)

    Options o_base;
    o_base.model = gguf;
    o_base.max_context = 64;
    o_base.prompt_batch = 16;
    o_base.kv_format = KvFmt::kFp16;
    o_base.draft = false;
    o_base.window = 1;

    Options o_df2 = o_base;
    o_df2.draft = true;
    o_df2.window = 4;
    o_df2.draft_model = df2_dir;

    constexpr int kGen = 12;

    auto run_base_once = [&](std::vector<int32_t>& out_toks, std::vector<std::vector<float>>& out_logits) {
        out_toks.clear();
        out_logits.clear();
        auto base = Engine::open(o_base);
        read_chunked(*base, prompt.data(), (int) prompt.size() - 1);
        base->end_read();
        base->eval(&prompt.back(), 1, true);
        {
            const auto lg = read_logits(*base);
            out_logits.push_back(lg);
            out_toks.push_back(argmax_of(lg));
        }
        int32_t next_tok = out_toks.back();
        for (int i = 1; i < kGen; ++i) {
            base->eval(&next_tok, 1, true);
            const auto lg = read_logits(*base);
            out_logits.push_back(lg);
            next_tok = argmax_of(lg);
            out_toks.push_back(next_tok);
        }
    };

    auto run_spec_once = [&](std::vector<int32_t>& out_toks, std::vector<std::vector<float>>& out_logits,
                             int& out_rounds) {
        out_toks.clear();
        out_logits.clear();
        out_rounds = 0;
        auto spec = Engine::open(o_df2);
        auto* mg = dynamic_cast<MuseGlimmer*>(spec.get());
        CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr, "MuseGlimmer DFlash2 drafter failed to load");
        CHECK(mg->draft_block_cap() == 4, "expected draft_block_cap() == 4");
        CHECK(spec->drafts() && spec->has_own_blocks(), "MuseGlimmer DFlash2 must report drafts() && has_own_blocks()");

        spec->read(prompt.data(), (int) prompt.size() - 1);
        spec->end_read();
        spec->eval(&prompt.back(), 1, true);
        CHECK(!mg->df2_needs_seed(), "df2_needs_seed() should be false after read()+eval()");

        {
            const auto lg = read_logits(*spec);
            out_logits.push_back(lg);
            out_toks.push_back(argmax_of(lg));
        }
        int32_t cur = out_toks.back();
        while ((int) out_toks.size() < kGen) {
            float p0 = 0.f;
            const int32_t d0 = spec->draft(cur, 0, &p0);
            const int nd = std::min(spec->block_drafts(), 3);
            CHECK(nd >= 1 && nd <= 3, "block_drafts returned invalid count");
            int32_t draft_toks[4] = {};
            draft_toks[0] = d0;
            for (int i = 1; i < nd; ++i) draft_toks[i] = spec->block_token(i);
            int32_t win[4] = {};
            win[0] = cur;
            for (int i = 0; i < nd; ++i) {
                CHECK(draft_toks[i] >= 0 && draft_toks[i] < sp.n_vocab, "draft token out of vocab");
                win[1 + i] = draft_toks[i];
            }
            const int m = 1 + nd;
            spec->window(win, m);
            int kept = 0;
            int32_t bonus = -1;
            for (int i = 0; i < m; ++i) {
                const auto lg = read_logits_of(*spec, i);
                const int32_t pred = argmax_of(lg);
                ++kept;
                if (i < nd && pred == draft_toks[i]) {
                    out_logits.push_back(lg);
                    out_toks.push_back(pred);
                    if ((int) out_toks.size() >= kGen) break;
                } else {
                    bonus = pred;
                    out_logits.push_back(lg);
                    out_toks.push_back(bonus);
                    break;
                }
            }
            spec->keep(kept);
            cur = out_toks.back();
            ++out_rounds;
        }
        CHECK((int) out_toks.size() >= kGen, "speculative decode stopped short");
        out_toks.resize((size_t) kGen);
        out_logits.resize((size_t) kGen);
    };

    auto assert_strict_toks = [&](const std::vector<int32_t>& base_toks,
                                  const std::vector<std::vector<float>>& base_logits,
                                  const std::vector<int32_t>& spec_toks,
                                  const std::vector<std::vector<float>>& spec_logits) {
        for (size_t i = 0; i < base_toks.size(); ++i) {
            if (spec_toks[i] != base_toks[i]) {
                float max_d = 0.0f;
                const auto& bl = base_logits[i];
                const auto& sl = spec_logits[i];
                for (size_t v = 0; v < bl.size() && v < sl.size(); ++v) {
                    max_d = std::max(max_d, std::fabs(sl[v] - bl[v]));
                }
                const int32_t bt = base_toks[i];
                const int32_t st = spec_toks[i];
                std::fprintf(stderr,
                             "FAIL: DFlash2 mismatch at token %zu: spec=%d base=%d max_abs_diff=%.6g "
                             "base_logits[base]=%.6g base_logits[spec]=%.6g "
                             "spec_logits[base]=%.6g spec_logits[spec]=%.6g\n",
                             i, st, bt, max_d,
                             (bt >= 0 && (size_t) bt < bl.size()) ? bl[(size_t) bt] : NAN,
                             (st >= 0 && (size_t) st < bl.size()) ? bl[(size_t) st] : NAN,
                             (bt >= 0 && (size_t) bt < sl.size()) ? sl[(size_t) bt] : NAN,
                             (st >= 0 && (size_t) st < sl.size()) ? sl[(size_t) st] : NAN);
                throw std::runtime_error("DFlash2 speculative decode diverged from baseline");
            }
        }
    };

#if defined(STRATA_GPU_METAL)
    // Two-phase Metal verification:
    //  (a) dense_a10=0 (consistent Q8_1 activation path for both eval(1) and window(4)): strict 12/12 token match.
    //  (b) default dense_a10=1 (eval(1) Q8_1 vs window(4) FP16 activation): all logits finite, max_abs_diff < 0.08f
    //      on every aligned step (and any first tie-break flip has base logit gap <= 0.05f).
    struct DenseA10Guard {
        ~DenseA10Guard() { strata::poly::metal_dense_a10_set_override(-1); }
    } dense_a10_guard;

    int rounds_q8 = 0;
    {
        strata::poly::metal_dense_a10_set_override(0);
        std::vector<int32_t> base_toks, spec_toks;
        std::vector<std::vector<float>> base_logits, spec_logits;
        run_base_once(base_toks, base_logits);
        run_spec_once(spec_toks, spec_logits, rounds_q8);
        assert_strict_toks(base_toks, base_logits, spec_toks, spec_logits);
    }

    strata::poly::metal_dense_a10_set_override(-1);
    if (strata::poly::metal_dense_a10_enabled()) {
        std::vector<int32_t> base_toks, spec_toks;
        std::vector<std::vector<float>> base_logits, spec_logits;
        int rounds_a10 = 0;
        run_base_once(base_toks, base_logits);
        run_spec_once(spec_toks, spec_logits, rounds_a10);
        float worst_diff = 0.0f;
        int first_flip = -1;
        float flip_gap = 0.0f;
        for (size_t i = 0; i < base_toks.size(); ++i) {
            const auto& bl = base_logits[i];
            const auto& sl = spec_logits[i];
            for (float v : sl) {
                CHECK(std::isfinite(v), "DFlash2 dense_a10=1 produced non-finite logit");
            }
            if (first_flip >= 0) continue;
            float max_d = 0.0f;
            for (size_t v = 0; v < bl.size() && v < sl.size(); ++v) {
                max_d = std::max(max_d, std::fabs(sl[v] - bl[v]));
            }
            worst_diff = std::max(worst_diff, max_d);
            if (!(max_d < 0.08f)) {
                std::fprintf(stderr, "FAIL: DFlash2 dense_a10=1 step %zu max_abs_diff=%.6g >= 0.08\n", i, max_d);
                throw std::runtime_error("DFlash2 dense_a10=1 logits diverged beyond 0.08");
            }
            if (spec_toks[i] != base_toks[i]) {
                const int32_t bt = base_toks[i];
                const int32_t st = spec_toks[i];
                flip_gap = bl[(size_t) bt] - bl[(size_t) st];
                if (!(flip_gap <= 0.05f)) {
                    std::fprintf(stderr,
                                 "FAIL: DFlash2 dense_a10=1 non-tie flip at token %zu: spec=%d base=%d "
                                 "max_abs_diff=%.6g base_gap=%.6g\n",
                                 i, st, bt, max_d, flip_gap);
                    throw std::runtime_error("DFlash2 dense_a10=1 flipped non-tie argmax");
                }
                first_flip = (int) i;
            }
        }
        std::printf("  DFlash2 lossless greedy parity PASS (dense_a10=0: %d/%d in %d rounds; "
                    "dense_a10=1: max_abs=%.4f, first_tie_flip=%d gap=%.4f, taps=[0,2])\n",
                    kGen, kGen, rounds_q8, worst_diff, first_flip, flip_gap);
    } else {
        std::printf("  DFlash2 lossless greedy parity PASS (%d tokens in %d rounds, taps=[0,2])\n", kGen, rounds_q8);
    }
#else
    std::vector<int32_t> base_toks, spec_toks;
    std::vector<std::vector<float>> base_logits, spec_logits;
    int rounds = 0;
    run_base_once(base_toks, base_logits);
    run_spec_once(spec_toks, spec_logits, rounds);
    assert_strict_toks(base_toks, base_logits, spec_toks, spec_logits);
    std::printf("  DFlash2 lossless greedy parity PASS (%d tokens in %d rounds, taps=[0,2])\n", kGen, rounds);
#endif
}

void test_burst_window_parity(const std::string& tmp) {
    std::printf("[5/6] Burst window rollback parity across SWA wrap...\n");
    MuseSpec sp;
    const auto w = generate_muse_weights(sp, 7007u);
    const std::string gguf = join_path(tmp, "muse_burst.gguf");
    write_muse_gguf(gguf, w);

    const std::vector<int32_t> prompt = {4, 10, 20, 30, 40, 50, 12, 22, 32, 42};  // 10 > window(8)
    Options o;
    o.model = gguf;
    o.max_context = 64;
    o.prompt_batch = 16;
    o.kv_format = KvFmt::kQ8_0;
    o.draft = false;

    auto base = Engine::open(o);
    base->read(prompt.data(), (int) prompt.size());
    base->end_read();
    const int32_t tok_good[2] = {7, 19};
    base->eval(&tok_good[0], 1, true);
    const auto ref0 = read_logits(*base);
    base->eval(&tok_good[1], 1, true);
    const auto ref1 = read_logits(*base);

    auto burst = Engine::open(o);
    burst->read(prompt.data(), (int) prompt.size());
    burst->end_read();
    if (burst->can_burst_window()) {
        const int32_t guess[4] = {7, 63, 62, 61};  // first right, rest wrong -> keep 1, then eval tok_good[1]
        std::vector<float> lg0;
        burst->burst_window(guess, 4, /*picks=*/false, [&](int off, int count) {
            if (off == 0 && count > 0) lg0 = read_logits_of(*burst, 0);
            return false;  // stop after first slice
        });
        CHECK(!lg0.empty() && max_abs_diff_f32(lg0, ref0) < 1e-4f, "burst_window row 0 diverged");
        burst->burst_keep(1);
        burst->eval(&tok_good[1], 1, true);
        const float err1 = max_abs_diff_f32(read_logits(*burst), ref1);
        std::printf("  burst_window/burst_keep(1/4) rollback next-token max_abs=%.6f\n", err1);
        CHECK(err1 < 1e-4f, "post-burst_keep next token diverged");
    } else {
        std::printf("  can_burst_window()==false on this backend; skipped\n");
    }
}

void test_negative_error_paths(const std::string& tmp) {
    std::printf("[6/6] Negative/error path validation...\n");
    auto expect_throw = [](const std::string& label, const std::string& p) {
        bool threw = false;
        try {
            Options o;
            o.model = p;
            o.max_context = 32;
            o.prompt_batch = 8;
            o.kv_format = KvFmt::kFp16;
            auto e = Engine::open(o);
            (void) e;
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, ("expected open() to throw for: " + label).c_str());
    };

    // 6a. Unknown architecture
    {
        MiniGguf g;
        g.add_str("general.architecture", "not-muse-glimmer");
        g.add_u32("not-muse-glimmer.block_count", 1u);
        const std::string p = join_path(tmp, "bad_arch.gguf");
        g.write(p);
        expect_throw("unknown arch", p);
    }

    // 6b. Routed experts rejected on dense muse-glimmer
    {
        MuseSpec sp;
        sp.n_layer = 1;
        sp.swa_pattern = {1};
        const auto w = generate_muse_weights(sp, 8001u);
        const std::string p = join_path(tmp, "bad_experts.gguf");
        MiniGguf g;
        g.add_str("general.architecture", "muse-glimmer");
        g.add_u32("muse-glimmer.block_count", 1u);
        g.add_u32("muse-glimmer.embedding_length", (uint32_t) sp.n_embd);
        g.add_u32("muse-glimmer.feed_forward_length", (uint32_t) sp.n_ff);
        g.add_u32("muse-glimmer.vocab_size", (uint32_t) sp.n_vocab);
        g.add_u32("muse-glimmer.expert_count", 8u);
        g.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        g.add_f32_tensor("token_embd.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_vocab}, w.tok_embd);
        g.write(p);
        expect_throw("expert_count > 0", p);
    }

    // 6c. Missing required attention.sliding_window
    {
        MuseSpec sp;
        sp.n_layer = 1;
        sp.swa_pattern = {1};
        const auto w = generate_muse_weights(sp, 8002u);
        const std::string p = join_path(tmp, "bad_missing_sw.gguf");
        MiniGguf g;
        g.add_str("general.architecture", "muse-glimmer");
        g.add_u32("muse-glimmer.block_count", 1u);
        g.add_u32("muse-glimmer.embedding_length", (uint32_t) sp.n_embd);
        g.add_u32("muse-glimmer.feed_forward_length", (uint32_t) sp.n_ff);
        g.add_u32("muse-glimmer.vocab_size", (uint32_t) sp.n_vocab);
        g.add_u32("muse-glimmer.attention.head_count", (uint32_t) sp.n_head);
        g.add_u32("muse-glimmer.attention.head_count_kv", (uint32_t) sp.n_kv);
        g.add_u32("muse-glimmer.attention.key_length", (uint32_t) sp.head_dim);
        g.add_u32("muse-glimmer.attention.value_length", (uint32_t) sp.head_dim);
        g.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        g.add_f32_tensor("token_embd.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_vocab}, w.tok_embd);
        g.add_f32_tensor("blk.0.ffn_gate.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_ff}, w.layers[0].ffn_gate);
        g.write(p);
        expect_throw("missing attention.sliding_window", p);
    }

    // 6d. Bad head_dim (not a multiple of 32)
    {
        MuseSpec sp;
        sp.n_layer = 1;
        sp.head_dim = 48;
        sp.n_rot = 48;
        sp.swa_pattern = {1};
        const auto w = generate_muse_weights(sp, 8003u);
        const std::string p = join_path(tmp, "bad_head_dim.gguf");
        write_muse_gguf(p, w);
        expect_throw("head_dim=48 not multiple of 32", p);
    }

    // 6e. Mismatched value_length != key_length
    {
        MuseSpec sp;
        sp.n_layer = 1;
        sp.swa_pattern = {1};
        const auto w = generate_muse_weights(sp, 8004u);
        const std::string p = join_path(tmp, "bad_val_len.gguf");
        MiniGguf g;
        g.add_str("general.architecture", "muse-glimmer");
        g.add_u32("muse-glimmer.block_count", 1u);
        g.add_u32("muse-glimmer.embedding_length", (uint32_t) sp.n_embd);
        g.add_u32("muse-glimmer.feed_forward_length", (uint32_t) sp.n_ff);
        g.add_u32("muse-glimmer.vocab_size", (uint32_t) sp.n_vocab);
        g.add_u32("muse-glimmer.attention.head_count", (uint32_t) sp.n_head);
        g.add_u32("muse-glimmer.attention.head_count_kv", (uint32_t) sp.n_kv);
        g.add_u32("muse-glimmer.attention.key_length", 64u);
        g.add_u32("muse-glimmer.attention.value_length", 128u);
        g.add_u32("muse-glimmer.attention.sliding_window", 8u);
        g.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        g.add_f32_tensor("token_embd.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_vocab}, w.tok_embd);
        g.add_f32_tensor("blk.0.ffn_gate.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_ff}, w.layers[0].ffn_gate);
        g.write(p);
        expect_throw("value_length != key_length", p);
    }

    std::printf("  All negative/error paths rejected cleanly.\n");
}

#if !defined(STRATA_GPU_SYCL)
void test_dflash2_block16_wide_e2e(const std::string& tmp) {
    std::printf("[7/7] Stage 1b: DFlash2 block_size=16, hidden_size=3584 (>3072) + MuseGlimmer window=16...\n");
    WideB16Fixture fx(tmp, /*build_gguf=*/true);
    constexpr int H = WideB16Fixture::H;
    constexpr int I = WideB16Fixture::I;
    constexpr int NH = WideB16Fixture::NH;
    constexpr int NKV = WideB16Fixture::NKV;
    constexpr int B = WideB16Fixture::B;
    constexpr int V = WideB16Fixture::V;
    constexpr int GRP = WideB16Fixture::GRP;
    const auto& taps = fx.taps;
    const auto& ref_w = fx.ref_w;
    const std::string& df2_dir = fx.df2_dir;
    const int n_ctx = WideB16Fixture::n_ctx;
    const auto& ctx_taps = fx.ctx_taps;
    const auto& emb_table = fx.emb_table;
    const auto& head_f32 = fx.head_f32;
    const int32_t anchor_tok = WideB16Fixture::anchor_tok;
    float* d_head = fx.d_head;
    float* d_taps = fx.d_taps;
    const std::string& gguf = fx.gguf;
    const auto& prompt = fx.prompt;
    std::vector<float> emb_anc(emb_table.begin() + (size_t) anchor_tok * H,
                               emb_table.begin() + (size_t) (anchor_tok + 1) * H);
    std::vector<float> emb_mask(emb_table.begin(), emb_table.begin() + H);
    const auto ref_fn = df2_wide_cpu_ref_final_hidden(
        ref_w, H, I, NH, NKV, B, GRP, /*win=*/128, /*theta=*/500000.0, /*eps=*/1e-5,
        ctx_taps, n_ctx, /*pos0=*/0, emb_anc, emb_mask);

    // Sanity: verify channels 3072..3583 in ref_fn are genuinely active (non-zero).
    double tail_rms = 0.0;
    for (int b = 0; b < B; ++b) {
        for (int c = 3072; c < H; ++c) tail_rms += ref_fn[(size_t) b * H + c] * ref_fn[(size_t) b * H + c];
    }
    tail_rms = std::sqrt(tail_rms / (double) (B * (H - 3072)));
    CHECK(tail_rms > 0.2, "reference hidden channels 3072..3583 unexpectedly near zero");
    struct QuantSpec {
        DFlash2Drafter::WeightQuant wq;
        const char* name;
        double rmse_lim;
        double cos_lim;
        double max_abs_lim;
    };
    const std::vector<QuantSpec> q_cases = {
        {DFlash2Drafter::WeightQuant::kBF16, "BF16", 1e-2, 0.9999, 3e-3},
        {DFlash2Drafter::WeightQuant::kQ8_0, "Q8_0", 5e-2, 0.995, 0.0},
        {DFlash2Drafter::WeightQuant::kQ4_0, "Q4_0", 3.5e-1, 0.940, 0.0},
    };

    struct SliceStats {
        double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        size_t n = 0;
        void add(double a, double b) {
            const double d = a - b;
            mse += d * d;
            dot += a * b;
            na += a * a;
            nb += b * b;
            max_abs = std::max(max_abs, std::fabs(d));
            ++n;
        }
        double rmse() const { return std::sqrt(mse / std::max<size_t>(n, 1)); }
        double cos() const { return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12); }
    };

    for (int kv_lowp = 0; kv_lowp <= 1; ++kv_lowp) {
#if defined(STRATA_GPU_METAL)
        ScopedEnvVar env_kv("STRATA_POLY_DF2_KV_FP16", kv_lowp ? "1" : "0");
#else
        ScopedEnvVar env_kv("STRATA_POLY_DF2_KV_BF16", kv_lowp ? "1" : "0");
        ScopedEnvVar env_tc("STRATA_POLY_DF2_ATTN_TC", kv_lowp ? "1" : "0");
#endif
        for (const auto& qs : q_cases) {
            DFlash2Drafter df;
            DFlash2Drafter::LoadOptions lopt;
            lopt.quant = qs.wq;
            lopt.target_n_layer = 2;
            lopt.target_n_embd = H;
            lopt.target_n_vocab = V;
            std::string err;
            CHECK(df.load(df2_dir, 0, err, lopt), ("df2 wide load failed: " + err).c_str());
            CHECK(df.block_size() == 16 && df.hidden_size() == H, "unexpected loaded block_size/hidden_size");
            CHECK(df.bind_host_embed(
                      [&](int32_t tok, float* out) {
                          const int32_t t = (tok >= 0 && tok < V) ? tok : 0;
                          std::memcpy(out, emb_table.data() + (size_t) t * H, (size_t) H * sizeof(float));
                      },
                      err),
                  ("bind_host_embed failed: " + err).c_str());
            CHECK(df.bind_head(d_head, 0u, V, {}, err, 1.0f), ("bind_head failed: " + err).c_str());

            // First run eager non-graph, then prepare() + replay graph to prove graph == non-graph bit-exactness!
            df.set_graphs_enabled(false);
            CHECK(h2d_sync(df.landing(), ctx_taps.data(), ctx_taps.size() * sizeof(float)), "copy landing ng");
            int32_t d15_ng[15] = {};
            float p15_ng[15] = {};
            CHECK(df.draft(df.landing(), n_ctx, 0, anchor_tok, d15_ng, p15_ng, err),
                  ("draft non-graph(n_new=12) failed: " + err).c_str());
            std::vector<float> ng_fn;
            CHECK(df.debug_final_hidden(ng_fn, err), ("debug_final_hidden ng failed: " + err).c_str());

            df.reset();
            df.set_graphs_enabled(true);
            CHECK(df.prepare(df.landing(), err), ("prepare(block_size=16) failed: " + err).c_str());

            // Ingest 12 context rows in one draft() call (tests n_new=12 > 8 + 64-int d_meta + rt_blk offset!)
            CHECK(h2d_sync(df.landing(), ctx_taps.data(), ctx_taps.size() * sizeof(float)), "copy landing");
            int32_t d15[15] = {};
            float p15[15] = {};
            CHECK(df.draft(df.landing(), n_ctx, 0, anchor_tok, d15, p15, err), ("draft(n_new=12) failed: " + err).c_str());

            std::vector<float> got_fn;
            CHECK(df.debug_final_hidden(got_fn, err), ("debug_final_hidden failed: " + err).c_str());
            CHECK(got_fn.size() == ref_fn.size(), "got_fn size mismatch");
            CHECK(std::memcmp(got_fn.data(), ng_fn.data(), got_fn.size() * sizeof(float)) == 0,
                  "block_size=16 graph vs non-graph hidden mismatch");
            for (int i = 0; i < 15; ++i) {
                CHECK(d15[i] == d15_ng[i] && p15[i] == p15_ng[i], "block_size=16 graph vs non-graph draft mismatch");
            }

            SliceStats s_lo, s_hi, s_row_hi;
            for (int b = 0; b < B; ++b) {
                for (int c = 0; c < H; ++c) {
                    const double got = (double) got_fn[(size_t) b * H + c];
                    const double ref = ref_fn[(size_t) b * H + c];
                    if (c < 3072) s_lo.add(got, ref);
                    else s_hi.add(got, ref);
                    if (b >= 8) s_row_hi.add(got, ref);
                }
            }
            std::printf("  [df2 H=3584 B=16 %-4s kv_lowp=%d] "
                        "c<3072(cos=%.5f rmse=%.4f max=%.4f) "
                        "c>=3072(cos=%.5f rmse=%.4f max=%.4f) "
                        "row>=8(cos=%.5f rmse=%.4f)\n",
                        qs.name, kv_lowp,
                        s_lo.cos(), s_lo.rmse(), s_lo.max_abs,
                        s_hi.cos(), s_hi.rmse(), s_hi.max_abs,
                        s_row_hi.cos(), s_row_hi.rmse());
            CHECK(s_lo.cos() >= qs.cos_lim && s_lo.rmse() <= qs.rmse_lim &&
                      s_hi.cos() >= qs.cos_lim && s_hi.rmse() <= qs.rmse_lim &&
                      s_row_hi.cos() >= qs.cos_lim && s_row_hi.rmse() <= qs.rmse_lim,
                  "DFlash2 H=3584 B=16 final hidden diverged from FP64 CPU reference");
            if (qs.max_abs_lim > 0.0) {
#if defined(STRATA_GPU_METAL)
                // Metal Apple10 FP16 MPP attention (half Q/P matmul2d) has ~0.5% max rounding vs FP32 attention
                const double mal = kv_lowp ? 1.5e-2 : qs.max_abs_lim;
#else
                // CUDA BF16 TC MMA (7-bit mantissa) has ~0.5% rounding vs FP32 attention
                const double mal = kv_lowp ? 3.5e-2 : qs.max_abs_lim;
#endif
                CHECK(s_lo.max_abs <= mal && s_hi.max_abs <= mal && s_row_hi.max_abs <= mal,
                      "DFlash2 H=3584 B=16 BF16 max_abs exceeded tolerance");
            }

            // Verify all 15 drafted tokens are valid and probs finite in [0, 1]
            for (int i = 0; i < 15; ++i) {
                CHECK(d15[i] >= 0 && d15[i] < V && std::isfinite(p15[i]) && p15[i] >= 0.f && p15[i] <= 1.0001f,
                      "invalid block_size=16 draft token/prob");
            }

            // Also verify draft() with n_new=0 after context() matches n_new=12 identically!
            df.reset();
            CHECK(df.context(d_taps, n_ctx, 0, err), ("context(12) failed: " + err).c_str());
            int32_t d15_ctx[15] = {};
            float p15_ctx[15] = {};
            CHECK(df.draft(nullptr, 0, n_ctx, anchor_tok, d15_ctx, p15_ctx, err),
                  ("draft(n_new=0) failed: " + err).c_str());
            for (int i = 0; i < 15; ++i) {
                CHECK(d15_ctx[i] == d15[i] && std::fabs(p15_ctx[i] - p15[i]) < 1e-5f,
                      "draft(n_new=12) vs context(12)+draft(n_new=0) mismatch");
            }

            // Verify window=8 (set_max_drafts(7)) matches prefix of window=16 drafts!
            df.set_max_drafts(7);
            int32_t d7[15] = {};
            float p7[15] = {};
            CHECK(df.draft(nullptr, 0, n_ctx, anchor_tok, d7, p7, err), ("draft(nd=7) failed: " + err).c_str());
            for (int i = 0; i < 7; ++i) {
                CHECK(d7[i] == d15[i] && std::fabs(p7[i] - p15[i]) < 1e-5f,
                      "set_max_drafts(7) diverged from first 7 of 15 drafts");
            }
            df.set_max_drafts(15);

            // Verify T > 0 Leviathan draw populates all 15 rows cleanly without h_out overrun
            if (qs.wq == DFlash2Drafter::WeightQuant::kQ8_0) {
                auto& dctx = dflash2_draw_context();
                dctx.clear();
                dctx.temperature = 0.8f;
                dctx.seed = 0x123456789abcdef0ull;
                dctx.counter = 42ull;
                int32_t dl[15] = {};
                float pl[15] = {};
                CHECK(df.draft(nullptr, 0, n_ctx, anchor_tok, dl, pl, err),
                      ("Leviathan T>0 draft(15) failed: " + err).c_str());
                CHECK(dctx.valid && dctx.n_drafts == 15 && dctx.top_k == 16,
                      "Leviathan draw context did not populate 15 draft rows");
                for (int r = 0; r < 15; ++r) {
                    CHECK(dl[r] >= 0 && dl[r] < V, "Leviathan draft token out of range");
                    float psum = 0.f;
                    for (int k = 0; k < 16; ++k) {
                        const int32_t qid = dctx.q_ids[r * 16 + k];
                        const float qp = dctx.q_p[r * 16 + k];
                        CHECK(qid >= 0 && qid < V && std::isfinite(qp) && qp >= 0.f, "bad Leviathan q entry");
                        psum += qp;
                    }
                    CHECK(std::fabs(psum - 1.0f) < 1e-4f, "Leviathan q_p row does not sum to 1");
                }
                dctx.clear();

                // Verify draft_chain works for block_size=16 (attends spec_k/spec_v[0..14] + ring)
                if (df.chain_supported()) {
                    int32_t d2[15] = {};
                    float p2[15] = {};
                    CHECK(df.draft_chain(n_ctx + 15, d15[14], d2, p2, err),
                          ("draft_chain(B=16) failed: " + err).c_str());
                    for (int i = 0; i < 15; ++i) {
                        CHECK(d2[i] >= 0 && d2[i] < V && std::isfinite(p2[i]), "bad draft_chain token");
                    }
                }

                // Verify block_size<=8-only specialized paths fail closed cleanly on block_size=16
                df.set_tree_mode(true);
                CHECK(!df.tree_mode(), "tree_mode must stay disabled for block_size > 8");
                std::string gerr;
#if defined(STRATA_GPU_METAL)
                // Wave 5B Track 4 (#1533): Metal greedy Tree16 now supports block_size == 16.
                df.set_tree16_mode(true, 16, 1.0f, 0.90f, 3);
                CHECK(df.tree16_mode(), "tree16_mode must be supported for block_size == 16 on Metal");
                df.set_tree16_mode(false);
                CHECK(!df.tree16_mode(), "tree16_mode must disable cleanly");
                CHECK(!df.init_slot_rings(2, gerr), "init_slot_rings must fail closed for block_size > 8");
                DFlash2Drafter::BatchSlotReq breq{};
                breq.slot = 0;
                breq.pos0 = n_ctx;
                breq.anchor = anchor_tok;
                int32_t d_bs[15] = {};
                float p_bs[15] = {};
                CHECK(!df.draft_batch_mini_tree(nullptr, &breq, 1, 4, 2, 0.0f, 1.0f, d_bs, p_bs, 15, nullptr, nullptr, gerr),
                      "draft_batch_mini_tree must fail closed for block_size > 8");
                CHECK(df.draft_batch(nullptr, &breq, 1, d_bs, p_bs, 15, gerr),
                      ("draft_batch(block_size=16) failed: " + gerr).c_str());
                for (int i = 0; i < 15; ++i) {
                    CHECK(d_bs[i] == d15[i] && std::fabs(p_bs[i] - p15[i]) < 1e-4f,
                          "draft_batch(block_size=16) diverged from solo draft");
                }
#else
                CHECK(df.device_meta() == nullptr, "device_meta must fail closed for block_size > 8");
                CHECK(!df.draft_launch_mega(nullptr, gerr),
                      "draft_launch_mega must fail closed for block_size > 8");
                DFlash2Drafter::BatchSlotItem bitem{};
                bitem.slot = 0;
                bitem.pos0 = n_ctx;
                bitem.anchor = anchor_tok;
                int32_t d_bs[15] = {};
                float p_bs[15] = {};
                bitem.out_drafts = d_bs;
                bitem.out_probs = p_bs;
                CHECK(df.can_draft_slots(&bitem, 1), "can_draft_slots must accept block_size == 16");
                CHECK(df.draft_slots(&bitem, 1, 5, gerr),
                      ("draft_slots(block_size=16) failed: " + gerr).c_str());
                for (int i = 0; i < 5; ++i) {
                    CHECK(d_bs[i] == d15[i] && std::fabs(p_bs[i] - p15[i]) < 1e-4f,
                          "draft_slots(block_size=16) diverged from solo draft");
                }
                DFlash2Drafter::BatchSlotItem bad_slot = bitem;
                bad_slot.slot = DFlash2Drafter::kMaxSlotRings;
                CHECK(!df.can_draft_slots(&bad_slot, 1), "can_draft_slots must reject slot >= kMaxSlotRings");
                CHECK(!df.can_draft_slots(&bitem, DFlash2Drafter::kMaxBatchSlots + 1),
                      "can_draft_slots must reject n_items > kMaxBatchSlots");
#endif
            }
        }
    }
    // Explicit window=1 disables DFlash2 cleanly
    {
        Options o_w1;
        o_w1.model = gguf;
        o_w1.max_context = 96;
        o_w1.prompt_batch = 32;
        o_w1.kv_format = KvFmt::kFp16;
        o_w1.draft = true;
        o_w1.window = 1;
        o_w1.draft_model = df2_dir;
        auto e_w1 = Engine::open(o_w1);
        CHECK(!e_w1->drafts() && e_w1->max_window() == 1, "--window 1 must disable DFlash2");
    }

    // Verify both FP16 KV (20 tokens) and Q8_0 KV (16 tokens) with auto window=0, explicit window=16, and explicit window=8
    {
#if defined(STRATA_GPU_METAL)
        // Keep eval(1) and window(16/8) on consistent Q8_1 activations so synthetic Gaussian Q8_0
        // near-tie argmax flips between Q8_1 and FP16 activations do not mask real regressions.
        struct DenseA10OffGuard {
            DenseA10OffGuard() { strata::poly::metal_dense_a10_set_override(0); }
            ~DenseA10OffGuard() { strata::poly::metal_dense_a10_set_override(-1); }
        } dense_a10_off_guard;
#endif
    for (const auto& [kv_fmt, kGen] : std::vector<std::pair<KvFmt, int>>{{KvFmt::kFp16, 20}, {KvFmt::kQ8_0, 16}}) {
        Options o_base;
        o_base.model = gguf;
        o_base.max_context = 96;
        o_base.prompt_batch = 32;
        o_base.kv_format = kv_fmt;
        o_base.draft = false;
        o_base.window = 1;
        auto base = Engine::open(o_base);
        read_chunked(*base, prompt.data(), (int) prompt.size() - 1);
        base->end_read();
        base->eval(&prompt.back(), 1, true);

        std::vector<int32_t> base_toks;
        std::vector<std::vector<float>> base_logits;
        auto l_first = read_logits(*base);
        int32_t next_tok = argmax_of(l_first);
        base_toks.push_back(next_tok);
        base_logits.push_back(std::move(l_first));
        for (int i = 1; i < kGen; ++i) {
            base->eval(&next_tok, 1, true);
            auto li = read_logits(*base);
            next_tok = argmax_of(li);
            base_toks.push_back(next_tok);
            base_logits.push_back(std::move(li));
        }

        for (int req_win : {0, 16, 8}) {
            int expect_win = (req_win == 0) ? 16 : req_win;
#if defined(STRATA_GPU_METAL)
            if (req_win == 0 && o_base.metal_optimize &&
                strata::poly::metal_detail::metal_autotune_enabled()) {
                bool auto_window_on = true;
                if (const char* v = strata::poly::env::env_nonempty_str("STRATA_AUTO_WINDOW")) {
                    auto_window_on = (strata::poly::metal_detail::parse_optional_bool_str(v) != 0);
                }
                if (auto_window_on) {
                    const int tier_cap = strata::poly::metal_detail::metal_tier_defaults(
                        strata::poly::metal_detail::hw_topo(), /*autotune=*/true,
                        strata::poly::metal_detail::metal_m3_broad_opt_enabled(),
                        /*is_muse_glimmer=*/true).muse_auto_window_cap;
                    if (tier_cap > 0) expect_win = std::min(expect_win, tier_cap);
                }
            }
#endif
            Options o_spec = o_base;
            o_spec.draft = true;
            o_spec.window = req_win;
            o_spec.draft_model = df2_dir;
            auto spec = Engine::open(o_spec);
            auto* mg = dynamic_cast<MuseGlimmer*>(spec.get());
            CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr, "MuseGlimmer wide DFlash2 failed to load");
            CHECK(spec->max_window() == expect_win, "unexpected resolved max_window()");
            CHECK(mg->draft_block_cap() == expect_win, "unexpected draft_block_cap()");

            read_chunked(*spec, prompt.data(), (int) prompt.size() - 1);
            spec->end_read();
            spec->eval(&prompt.back(), 1, true);

            std::vector<int32_t> got_toks;
            int32_t cur = argmax_of(read_logits(*spec));
            got_toks.push_back(cur);
            int rounds = 0;
            float worst_ldiff = 0.f;
            while ((int) got_toks.size() < kGen) {
                float p0 = 0.f;
                const int32_t d0 = spec->draft(cur, 0, &p0);
                const int nd = spec->block_drafts();
                CHECK(nd == expect_win - 1, "unexpected block_drafts() count");
                int32_t win[16] = {};
                win[0] = cur;
                win[1] = d0;
                for (int i = 1; i < nd; ++i) win[1 + i] = spec->block_token(i);
                const int m = 1 + nd;
                // Alternate full logits and eval_picks(true) to cover both window=16 output paths!
                const bool use_picks = (rounds % 2 == 1);
                if (use_picks) spec->eval_picks(/*keep_logits=*/true);
                spec->window(win, m);
                int kept = 0;
                for (int i = 0; i < m; ++i) {
                    const int32_t pred = use_picks ? spec->picked(i) : argmax_of(read_logits_of(*spec, i));
                    if (use_picks) {
                        const float* lp = spec->logits_of_picked(i);
                        CHECK(lp != nullptr && argmax_of(std::vector<float>(lp, lp + V)) == pred,
                              "eval_picks(true) picked(i) vs logits_of_picked(i) mismatch");
                    }
                    const size_t t_idx = got_toks.size();
                    if (i == 0 && t_idx < base_logits.size()) {
                        const auto gl = use_picks
                                            ? std::vector<float>(spec->logits_of_picked(i), spec->logits_of_picked(i) + V)
                                            : read_logits_of(*spec, i);
                        worst_ldiff = std::max(worst_ldiff, max_abs_diff_f32(gl, base_logits[t_idx]));
                    }
                    ++kept;
                    if (i < nd && pred == win[1 + i]) {
                        got_toks.push_back(pred);
                        if ((int) got_toks.size() >= kGen) break;
                    } else {
                        got_toks.push_back(pred);
                        break;
                    }
                }
                spec->keep(kept);
                cur = got_toks.back();
                ++rounds;
            }
            got_toks.resize(base_toks.size());
            CHECK(got_toks == base_toks, "MuseGlimmer H=3584 + DFlash2(B=16) lossless decode diverged from baseline");
            CHECK(worst_ldiff < 0.12f, "MuseGlimmer H=3584 + DFlash2(B=16) logit diff exceeded bound");
            std::printf("  [MuseGlimmer H=3584 + DF2 B=16 %s req_win=%d -> win=%d] %d/%d lossless parity PASS (%d rounds, max_ldiff=%.4f)\n",
                        kv_fmt_name(kv_fmt), req_win, expect_win, kGen, kGen, rounds, worst_ldiff);
        }
    }
    }

}


// 7H.5: Synthetic multimodal image-row injection (<|image_start|>, <|patch|>x4, <|image_end|>) parity:
//  (a) Verifies MuseGlimmer::layer_head(il==0) applies weightless embd_norm identically to injected Engine::images()
//      embeddings vs exact FP64 CPU reference on prefill + incremental decode.
//  (b) Verifies Engine::images() + DFlash2 draft/window/keep lossless greedy parity (and STRATA_POLY_CUDA_GPU_EMBED=1
//      clean fallback on CUDA/HIP).
void test_image_injection_embd_norm_and_dflash2_parity(const std::string& tmp) {
    std::printf("[7H.5] MuseGlimmer Engine::images() embd_norm FP64 parity + DFlash2 draft/verify...\n");
    MuseSpec sp;
    sp.n_layer = 4;
    sp.n_embd = 512;
    sp.n_ff = 512;
    sp.n_head = 16;
    sp.n_kv = 1;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = 64;
    sp.window = 8;
    sp.q8_weights = false;  // FP32 weights for exact FP64 CPU parity
    const auto w = generate_muse_weights(sp, 7505u);
    const std::string gguf = join_path(tmp, "muse_img_df2_target.gguf");
    write_muse_gguf(gguf, w);

    const std::string df2_dir = join_path(tmp, "muse_img_df2_draft");
    build_synthetic_df2_dir(df2_dir, sp.n_embd, sp.n_vocab, /*block_size=*/4, /*taps=*/{0, 2}, 7606u);

    // Simulate: [text, text, <|image_start|>, <|patch|>x4, <|image_end|>, text, text, text]
    const std::vector<int32_t> prompt = {1, 5, 60, 61, 61, 61, 61, 62, 17, 29, 43};
    std::vector<float> img_rows((size_t) 4 * (size_t) sp.n_embd);
    uint32_t s = 0xCAFEBABEu;
    for (float& v : img_rows) {
        s = s * 1664525u + 1013904223u;
        // Large non-unit magnitude (~[-4, +4]) so layer-0 weightless embd_norm is strongly exercised.
        v = ((float) (s >> 8) / 16777216.0f - 0.5f) * 8.0f;
    }
    Image im{};
    im.at = 3;
    im.n = 4;
    im.nx = 2;
    im.rows = img_rows.data();

    Options o_base;
    o_base.model = gguf;
    o_base.max_context = 64;
    o_base.prompt_batch = 16;
    o_base.kv_format = KvFmt::kFp16;
    o_base.draft = false;
    o_base.window = 1;

    auto eval_multimodal_prompt = [&](Engine& eng) {
        // Real Engine contract: image rows are fed via eval() (prefix -> image call -> suffix -> last token).
        eng.images(&im, 1);
        eng.eval(prompt.data(), 3, false);      // [0..2]: text + <|image_start|>
        eng.eval(prompt.data() + 3, 4, false);  // [3..6]: <|patch|>x4 injected image rows
        eng.eval(prompt.data() + 7, 3, false);  // [7..9]: <|image_end|> + text suffix
        eng.end_read();
        eng.eval(&prompt.back(), 1, true);      // [10]: final prompt token logits
    };

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    // 7H.5 uses FP32 weights (q8_weights=false) and compares draft=false (can_defer_post_ffn=true) vs
    // draft=true (taps={0,2}, can_defer_post_ffn=false) at < 1e-4f. Keep muse_wide_fast OFF here so
    // base and spec execute the identical unfused norm path (avoiding ~1.3e-4 IEEE sqrt vs fast-math rsqrt
    // asymmetry on sm_121a while still exercising live tier df2_b16_fast/draft_screen/gpu_embed/fast_head_norm_rope).
    struct ScopedFastWideOff {
        ScopedFastWideOff() { wide_mmvq::set_fast_wide_override(0); }
        ~ScopedFastWideOff() { wide_mmvq::set_fast_wide_override(-1); }
    } fast_wide_off_guard;
#endif
    auto base = Engine::open(o_base);
    CHECK(base->sees(), "MuseGlimmer::sees() must return true");
    eval_multimodal_prompt(*base);
    const auto pre_logits = read_logits(*base);

    const auto ref_pre_img = CpuRef::run(w, prompt, &im);
    const auto ref_pre_txt = CpuRef::run(w, prompt, nullptr);
    const float pre_err = max_abs_diff(pre_logits, ref_pre_img.back());
    const float txt_delta = max_abs_diff(pre_logits, ref_pre_txt.back());
    CHECK(pre_err < 0.0025f, "7H.5 Engine::images() prefill embd_norm parity vs FP64 ref failed");
    CHECK(txt_delta > 0.01f, "7H.5 injected image rows did not affect prefill logits");

    constexpr int kGen = 8;
    std::vector<int32_t> base_toks;
    std::vector<int32_t> full_seq = prompt;
    int32_t next_tok = argmax_of(pre_logits);
    base_toks.push_back(next_tok);
    full_seq.push_back(next_tok);
    base->eval(&next_tok, 1, true);
    const auto dec0_logits = read_logits(*base);
    const auto ref_dec0 = CpuRef::run(w, full_seq, &im);
    const float dec0_err = max_abs_diff(dec0_logits, ref_dec0.back());
    CHECK(dec0_err < 0.0025f, "7H.5 Engine::images() post-image decode parity vs FP64 ref failed");

    next_tok = argmax_of(dec0_logits);
    base_toks.push_back(next_tok);
    for (int i = 2; i < kGen; ++i) {
        base->eval(&next_tok, 1, true);
        next_tok = argmax_of(read_logits(*base));
        base_toks.push_back(next_tok);
    }

    // DFlash2 speculative draft/verify with identical Engine::images() (+ STRATA_POLY_CUDA_GPU_EMBED=1 active)
    ScopedEnvVar env_gpu_emb("STRATA_POLY_CUDA_GPU_EMBED", "1");
    Options o_df2 = o_base;
    o_df2.draft = true;
    o_df2.window = 4;
    o_df2.draft_model = df2_dir;
    auto spec = Engine::open(o_df2);
    auto* mg = dynamic_cast<MuseGlimmer*>(spec.get());
    CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr, "7H.5 DFlash2 open failed");

    eval_multimodal_prompt(*spec);
    const auto spec_pre = read_logits(*spec);
    const float d_7h5 = max_abs_diff_f32(spec_pre, pre_logits);
    const float spec_ref_err = max_abs_diff(spec_pre, ref_pre_img.back());
    // When muse_wide_fast=1, base (no DFlash2 taps) defers post_ffn into fused 1024-thread norm while spec
    // materializes post_ffn at tap layers {0, 2} via 256-thread rms_norm; 1-ULP FP32 norm rounding crossing an FP16
    // KV boundary yields ~1.4e-4 pairwise diff while both stay ~1e-3 from exact FP64 CPU reference.
    if (!(d_7h5 < 3e-4f && spec_ref_err < 0.0025f)) {
        std::fprintf(stderr, "DIAG 7H.5 diff=%.6e pre_err=%.6e spec_err=%.6e\n", d_7h5, pre_err, spec_ref_err);
    }
    CHECK(spec_ref_err < 0.0025f, "7H.5 DFlash2 prefill logits with images() diverged from FP64 ref");
    CHECK(d_7h5 < 3e-4f, "7H.5 DFlash2 prefill logits with images() diverged");

    std::vector<int32_t> spec_toks;
    int32_t cur = argmax_of(spec_pre);
    spec_toks.push_back(cur);
    int rounds = 0;
    while ((int) spec_toks.size() < kGen) {
        float p0 = 0.f;
        const int32_t d0 = spec->draft(cur, 0, &p0);
        const int nd = std::min(spec->block_drafts(), 3);
        CHECK(nd >= 1 && nd <= 3, "7H.5 invalid block_drafts");
        int32_t win[4] = {cur, d0, 0, 0};
        for (int i = 1; i < nd; ++i) win[1 + i] = spec->block_token(i);
        const int m = 1 + nd;
        spec->window(win, m);
        int kept = 0;
        for (int i = 0; i < m; ++i) {
            const int32_t pred = argmax_of(read_logits_of(*spec, i));
            ++kept;
            if (i < nd && pred == win[1 + i]) {
                spec_toks.push_back(pred);
                if ((int) spec_toks.size() >= kGen) break;
            } else {
                spec_toks.push_back(pred);
                break;
            }
        }
        spec->keep(kept);
        cur = spec_toks.back();
        ++rounds;
    }
    spec_toks.resize(base_toks.size());
    CHECK(spec_toks == base_toks, "7H.5 DFlash2 + Engine::images() greedy parity diverged");
    std::printf("  [7H.5 images() embd_norm + DFlash2] pre_err=%.6f dec0_err=%.6f txt_delta=%.4f %d/%d PASS (%d rounds)\n",
                pre_err, dec0_err, txt_delta, kGen, kGen, rounds);
}
#endif


#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
// 7I: Opt-in Blackwell/Ampere+ Flash128 V2 (STRATA_POLY_FLASH128_V2=0|1|2, default OFF):
//   Exercises modes 0 vs 1 vs 2 through real attend_batch() for Global & SWA (ring wraparound)
//   on odd rows=300 (non-multiple-of-8), FP16 & Q8_0 KV, +-1000 outlier dynamic K/V scaling,
//   Split-K Global (pos=16384, rows=512 + forced sk=2), and release_scratch() lifecycle.
void test_flash128_v2_cuda_parity() {
    std::printf("[7I] CUDA Flash128 V2 (STRATA_POLY_FLASH128_V2=0|1|2) attend_batch parity & Split-K lifecycle...\n");
    if (!attn_flash128_v2::device_supported_safe()) {
        std::printf("  [7I] SKIP (requires CUDA sm >= 80)\n");
        return;
    }

    struct V2ResetGuard {
        ~V2ResetGuard() {
            attn_flash128_v2::set_force_splitk_for_test(0);
            attn_flash128_v2::set_mode_for_test(-1);
            attn_flash128_v2::release_scratch();
        }
    } v2_guard;

    // Default-OFF check: env unset + override -1 => mode() == 0, try_launch returns false.
    {
        ScopedEnvVar env_off("STRATA_POLY_FLASH128_V2", nullptr);
        attn_flash128_v2::set_mode_for_test(-1);
        CHECK(attn_flash128_v2::mode() == 0, "7I STRATA_POLY_FLASH128_V2 default must be OFF (0)");
    }

    const bool has_fp8 = attn_flash128_v2::device_supported_fp8();

    auto f32_to_f16_bits = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
        const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
        const uint32_t mant = u & 0x7FFFFFu;
        if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
        if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
        if (exp < -24) return sign;
        if (exp < -14) {
            const uint32_t sig = 0x800000u | mant;
            const int sh = -14 - exp + 13;
            const uint32_t hb = 1u << (sh - 1);
            const uint32_t sub = (sig + hb - 1u + ((sig >> sh) & 1u)) >> sh;
            return static_cast<uint16_t>(sign | sub);
        }
        uint32_t hm = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
        int he = exp + 15;
        if (hm == 0x400u) {
            hm = 0;
            ++he;
        }
        if (he >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | hm);
    };

    auto f16_to_f32_val = [](uint16_t h) -> float {
        const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x03FFu;
        uint32_t f = 0;
        if (e == 0u) {
            if (m == 0u) {
                f = s;
            } else {
                const float v = std::ldexp(static_cast<float>(m), -24);
                return s ? -v : v;
            }
        } else if (e == 31u) {
            f = s | 0x7F800000u | (m << 13);
        } else {
            f = s | ((e + 112u) << 23) | (m << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &f, sizeof(out));
        return out;
    };

    auto cos_and_max = [](const std::vector<float>& got, const std::vector<float>& ref, double& out_max,
                          bool& has_nan) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        out_max = 0.0;
        has_nan = false;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double x = got[i], y = ref[i];
            if (!std::isfinite(x)) {
                has_nan = true;
                continue;
            }
            const double d = std::fabs(x - y);
            if (d > out_max) out_max = d;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    auto quantize_q8_host = [&](const std::vector<uint16_t>& src_f16, std::vector<int8_t>& codes,
                                std::vector<uint16_t>& scales) {
        const size_t n = src_f16.size();
        const size_t ng = n / 32u;
        codes.resize(n);
        scales.resize(ng);
        for (size_t g = 0; g < ng; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                vals[i] = f16_to_f32_val(src_f16[g * 32u + size_t(i)]);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint16_t dh = f32_to_f16_bits(amax * (1.0f / 127.0f));
            const float d = f16_to_f32_val(dh);
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            scales[g] = dh;
            for (int i = 0; i < 32; ++i) {
                int qi = static_cast<int>(std::lrintf(vals[i] * inv));
                qi = std::max(-127, std::min(127, qi));
                codes[g * 32u + size_t(i)] = static_cast<int8_t>(qi);
            }
        }
    };

    auto fill_gaussian = [](std::vector<float>& dst, uint64_t seed) {
        uint64_t s = seed;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (float& v : dst) {
            const float u1 = static_cast<float>((next_u64() >> 40) + 1ULL) * (1.0f / 16777217.0f);
            const float u2 = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
            v = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
        }
    };

    constexpr int kNHead = 32;
    constexpr int kKvHeads = 2;
    constexpr int kDim = 128;
    const float kScale = 1.0f / std::sqrt(static_cast<float>(kDim));

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "7I cudaStreamCreate");
    struct StreamGuard {
        cudaStream_t s;
        ~StreamGuard() {
            if (s) cudaStreamDestroy(s);
        }
    } st_guard{st};

    enum class CaseKind { Normal, Outlier1000, SinkThenNormal };

    // Helper to run attend_batch parity across modes 0, 1, 2 for a given (rows, pos, window, ring, kind).
    auto run_case = [&](const char* label, int rows, int64_t pos, int window, int ring, CaseKind kind, int force_sk) {
        const size_t q_elems = size_t(rows) * kNHead * kDim;
        const size_t kv_rows = (ring > 0) ? size_t(ring) : size_t(pos + rows);
        const size_t kv_elems = kv_rows * kKvHeads * kDim;

        std::vector<float> h_q(q_elems), h_kf(kv_elems), h_vf(kv_elems);
        fill_gaussian(h_q, 0x1001ULL ^ uint64_t(pos));
        fill_gaussian(h_kf, 0x2002ULL ^ uint64_t(window));
        fill_gaussian(h_vf, 0x3003ULL ^ uint64_t(ring));

        if (kind == CaseKind::Outlier1000) {
            // Inject +-1000 outliers into tile 0 (key 0..1, amax=600..800) and tile 2 (key 128..129, amax=1000)
            // with well-separated logits so dynamic k_scale, upward ov rescaling (tile 0 -> tile 2), and downward
            // p_mult scaling (tile 4+) are all exercised with unambiguous softmax attribution and output > 500.
            for (int r : {0, 1, 128, 129}) {
                if (size_t(r) >= kv_rows) continue;
                for (int g = 0; g < kKvHeads; ++g) {
                    const size_t base = (size_t(r) * kKvHeads + size_t(g)) * kDim;
                    if (r == 0) {
                        h_kf[base + 0] = 600.0f;
                        h_kf[base + 7] = -550.0f;
                        h_vf[base + 3] = -600.0f;
                        h_vf[base + 19] = 550.0f;
                    } else if (r == 1) {
                        h_kf[base + 0] = -800.0f;
                        h_kf[base + 7] = 700.0f;
                        h_vf[base + 3] = 520.0f;
                        h_vf[base + 19] = -500.0f;
                    } else if (r == 128) {
                        h_kf[base + 0] = 950.0f;
                        h_kf[base + 7] = -900.0f;
                        h_vf[base + 3] = 1000.0f;
                        h_vf[base + 19] = -980.0f;
                    } else {
                        h_kf[base + 0] = -900.0f;
                        h_kf[base + 7] = 850.0f;
                        h_vf[base + 3] = -950.0f;
                        h_vf[base + 19] = 920.0f;
                    }
                }
            }
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < kNHead; ++h) {
                    const size_t base = (size_t(r) * kNHead + size_t(h)) * kDim;
                    h_q[base + 0] = 0.25f;
                    h_q[base + 7] = -0.25f;
                }
            }
        } else if (kind == CaseKind::SinkThenNormal) {
            // Early sink tile (k < 64) has large |V| ~ 1000 (ov ~ 2.23), while later keys (k >= 64) have normal
            // |V| <= 0.5 (tile_v_scale ~ 1.1e-3) and QK logits higher by +12.7 nats (4*36/sqrt(128)) so
            // f_exp ~ 3e-6 > 0 triggers ov[i] drop via `tile_v_scale >= ov[i] * f_exp` without E4M3 underflow.
            for (size_t r = 0; r < kv_rows; ++r) {
                for (int g = 0; g < kKvHeads; ++g) {
                    const size_t base = (r * kKvHeads + size_t(g)) * kDim;
                    if (r < 64u) {
                        h_kf[base + 0] = 0.0f;
                        for (int d = 0; d < kDim; ++d) {
                            h_vf[base + size_t(d)] = std::max(-0.5f, std::min(0.5f, h_vf[base + size_t(d)] * 0.25f));
                        }
                        if (r < 8u) {
                            const float sgn = (r & 1u) ? -1.0f : 1.0f;
                            h_vf[base + 3] = sgn * 1000.0f;
                            h_vf[base + 19] = -sgn * 960.0f;
                        }
                    } else {
                        h_kf[base + 0] = 36.0f;  // exact in FP16 and E4M3; +12.73 logit boost vs k < 64
                        for (int d = 0; d < kDim; ++d) {
                            h_vf[base + size_t(d)] = std::max(-0.5f, std::min(0.5f, h_vf[base + size_t(d)] * 0.25f));
                        }
                    }
                }
            }
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < kNHead; ++h) {
                    const size_t base = (size_t(r) * kNHead + size_t(h)) * kDim;
                    h_q[base + 0] = 4.0f;
                }
            }
        }

        std::vector<uint16_t> h_k16(kv_elems), h_v16(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
            h_k16[i] = f32_to_f16_bits(h_kf[i]);
            h_v16[i] = f32_to_f16_bits(h_vf[i]);
        }
        std::vector<int8_t> h_kc, h_vc;
        std::vector<uint16_t> h_ks, h_vs;
        quantize_q8_host(h_k16, h_kc, h_ks);
        quantize_q8_host(h_v16, h_vc, h_vs);

        float *d_q = nullptr, *d_out = nullptr;
        uint16_t *d_k16 = nullptr, *d_v16 = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        CHECK(cudaMalloc(&d_q, q_elems * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_out, q_elems * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_k16, kv_elems * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_v16, kv_elems * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_kc, kv_elems * sizeof(int8_t)) == cudaSuccess &&
                  cudaMalloc(&d_vc, kv_elems * sizeof(int8_t)) == cudaSuccess &&
                  cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)) == cudaSuccess,
              "7I cudaMalloc");
        struct BufGuard {
            float *q, *out;
            uint16_t *k16, *v16, *ks, *vs;
            int8_t *kc, *vc;
            ~BufGuard() {
                cudaFree(q);
                cudaFree(out);
                cudaFree(k16);
                cudaFree(v16);
                cudaFree(ks);
                cudaFree(vs);
                cudaFree(kc);
                cudaFree(vc);
            }
        } bg{d_q, d_out, d_k16, d_v16, d_ks, d_vs, d_kc, d_vc};

        CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_k16, h_k16.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_v16, h_v16.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_kc, h_kc.data(), kv_elems * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_vc, h_vc.data(), kv_elems * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
              "7I h2d");

        Kvq8 kq8{d_kc, d_ks, size_t(kKvHeads) * kDim, size_t(kKvHeads) * (kDim / 32)};
        Kvq8 vq8{d_vc, d_vs, size_t(kKvHeads) * kDim, size_t(kKvHeads) * (kDim / 32)};

        auto exec = [&](bool is_q8, int m, int sk_force) -> std::vector<float> {
            attn_flash128_v2::set_mode_for_test(m);
            attn_flash128_v2::set_force_splitk_for_test(sk_force);
            CHECK(cudaMemsetAsync(d_out, 0, q_elems * sizeof(float), st) == cudaSuccess, "7I memset");
            attend_batch(/*blas=*/nullptr, d_q, is_q8 ? nullptr : d_k16, is_q8 ? nullptr : d_v16, pos, rows,
                         /*score=*/nullptr, 0, /*work=*/nullptr, d_out, kDim, kNHead, kKvHeads, kScale, st, window,
                         ring, /*whole=*/false, is_q8 ? kq8 : Kvq8{}, is_q8 ? vq8 : Kvq8{});
            std::vector<float> out(q_elems);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "7I readback");
            return out;
        };

        // FP16 KV parity: mode 0 vs mode 1 vs mode 2
        {
            const auto ref0 = exec(false, 0, 0);
            const auto m1 = exec(false, 1, force_sk);
            double ma1 = 0.0;
            bool nan1 = false;
            const double c1 = cos_and_max(m1, ref0, ma1, nan1);
            CHECK(!nan1 && c1 >= 0.99999 && ma1 <= (kind == CaseKind::Outlier1000 ? 5e-2 : 2e-3),
                  "7I FP16 mode 1 vs mode 0 parity failed");
            std::printf("  [7I %s FP16 mode=1] max_abs=%.3e cos=%.8f PASS\n", label, ma1, c1);

            if (has_fp8) {
                const auto m2 = exec(false, 2, force_sk);
                double ma2 = 0.0;
                bool nan2 = false;
                const double c2 = cos_and_max(m2, ref0, ma2, nan2);
                const double min_cos = (kind == CaseKind::SinkThenNormal)
                                           ? 0.998
                                           : (kind == CaseKind::Outlier1000 ? 0.995 : 0.997);
                CHECK(!nan2 && c2 >= min_cos, "7I FP16 mode 2 (FP8) vs mode 0 parity failed");
                if (kind == CaseKind::Outlier1000) {
                    // Prove dynamic v_scale preserved > 448.0 output magnitudes (no E4M3 clipping).
                    float max_mag = 0.0f;
                    for (float v : m2) max_mag = std::max(max_mag, std::fabs(v));
                    CHECK(max_mag > 500.0f, "7I FP16 mode 2 clipped +-1000 V outliers below 500!");
                }
                std::printf("  [7I %s FP16 mode=2] max_abs=%.3e cos=%.8f PASS\n", label, ma2, c2);
            }
        }

        // Q8_0 KV parity: mode 0 vs mode 1 vs mode 2
        {
            const auto ref0 = exec(true, 0, 0);
            const auto m1 = exec(true, 1, force_sk);
            double ma1 = 0.0;
            bool nan1 = false;
            const double c1 = cos_and_max(m1, ref0, ma1, nan1);
            CHECK(!nan1 && c1 >= 0.9990, "7I Q8_0 mode 1 (V7A) vs mode 0 parity failed");
            std::printf("  [7I %s Q8_0 mode=1] max_abs=%.3e cos=%.8f PASS\n", label, ma1, c1);

            if (has_fp8) {
                const auto m2 = exec(true, 2, force_sk);
                double ma2 = 0.0;
                bool nan2 = false;
                const double c2 = cos_and_max(m2, ref0, ma2, nan2);
                const double min_cos = (kind == CaseKind::SinkThenNormal)
                                           ? 0.998
                                           : (kind == CaseKind::Outlier1000 ? 0.995 : 0.997);
                CHECK(!nan2 && c2 >= min_cos, "7I Q8_0 mode 2 (V5_Q8_TO_FP8) vs mode 0 parity failed");
                if (kind == CaseKind::Outlier1000) {
                    float max_mag = 0.0f;
                    for (float v : m2) max_mag = std::max(max_mag, std::fabs(v));
                    CHECK(max_mag > 500.0f, "7I Q8_0 mode 2 clipped +-1000 V outliers below 500!");
                }
                std::printf("  [7I %s Q8_0 mode=2] max_abs=%.3e cos=%.8f PASS\n", label, ma2, c2);
            }
        }
    };

    // Odd rows=300/257 (non-multiple-of-8) Global + SWA (ring wraparound) + +-1000 outlier scaling + sink->normal ov drop
    run_case("GLOB_r300", 300, 512, 0, 0, CaseKind::Normal, 0);
    run_case("GLOB_r257_p513", 257, 513, 0, 0, CaseKind::Normal, 0);
    run_case("SWA_r300_ring512", 300, 512, 256, 512, CaseKind::Normal, 0);
    run_case("SWA_r257_ring320", 257, 513, 192, 320, CaseKind::Normal, 0);
    run_case("OUTLIER_1000_r300", 300, 512, 0, 0, CaseKind::Outlier1000, 0);
    run_case("SINK_THEN_NORMAL_r300", 300, 512, 0, 0, CaseKind::SinkThenNormal, 0);

    // Split-K forced sk=2 & sk=4 + natural Global Split-K (pos=16384, rows=512) + release_scratch() lifecycle
    attn_flash128_v2::release_scratch();
    CHECK(attn_flash128_v2::scratch_bytes() == 0, "7I scratch_bytes must be 0 before Split-K");
    run_case("SPLITK_FORCED2_r300", 300, 512, 0, 0, CaseKind::Normal, 2);
    run_case("SPLITK_FORCED4_r257", 257, 513, 0, 0, CaseKind::Normal, 4);
    CHECK(attn_flash128_v2::scratch_bytes() > 0, "7I Split-K must allocate reusable scratch");
    attn_flash128_v2::release_scratch();
    CHECK(attn_flash128_v2::scratch_bytes() == 0, "7I release_scratch must drop scratch to 0 B");

    // Natural Split-K Global trigger (pos=16384, rows=512 -> kv_end=16896 >= 16384)
    run_case("SPLITK_AUTO_16K_r512", 512, 16384, 0, 0, CaseKind::Normal, 0);
    attn_flash128_v2::release_scratch();
    CHECK(attn_flash128_v2::scratch_bytes() == 0, "7I release_scratch after 16K must drop scratch to 0 B");

    // Safety guard checks: rows < 256 (incl. rows=13), sinks != nullptr, softcap > 0 must decline cleanly.
    attn_flash128_v2::set_mode_for_test(2);
    const float dummy_sink = 0.0f;
    CHECK(!attn_flash128_v2::try_launch(nullptr, nullptr, nullptr, nullptr, 13, 32, 2, 0, kScale, 0, 0, nullptr, 0.0f,
                                        nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, st),
          "7I rows=13 must decline");
    CHECK(!attn_flash128_v2::try_launch(nullptr, nullptr, nullptr, nullptr, 128, 32, 2, 0, kScale, 0, 0, nullptr, 0.0f,
                                        nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0, st),
          "7I rows < 256 must decline");
    CHECK(!attn_flash128_v2::try_launch(reinterpret_cast<const float*>(0x100), reinterpret_cast<const uint16_t*>(0x100),
                                        reinterpret_cast<const uint16_t*>(0x100), reinterpret_cast<float*>(0x100), 256,
                                        32, 2, 0, kScale, 0, 0, &dummy_sink, 0.0f, nullptr, nullptr, 0, 0, nullptr,
                                        nullptr, 0, 0, st),
          "7I sinks != nullptr must decline");
    CHECK(!attn_flash128_v2::try_launch(reinterpret_cast<const float*>(0x100), reinterpret_cast<const uint16_t*>(0x100),
                                        reinterpret_cast<const uint16_t*>(0x100), reinterpret_cast<float*>(0x100), 256,
                                        32, 2, 0, kScale, 0, 0, nullptr, 30.0f, nullptr, nullptr, 0, 0, nullptr,
                                        nullptr, 0, 0, st),
          "7I softcap > 0 must decline");
    std::printf("  [7I] guard & Split-K scratch lifecycle PASS\n");
}
#endif

void run_all(const std::string& tmp) {
    test_prefill_and_decode_parity(tmp);
    test_batch_step_parity(tmp);
    test_save_restore_and_live_trim_floor(tmp);
    test_dflash2_synthetic_parity(tmp);
    test_burst_window_parity(tmp);
    test_negative_error_paths(tmp);
#if !defined(STRATA_GPU_SYCL)
    test_dflash2_block16_wide_e2e(tmp);
    test_image_injection_embd_norm_and_dflash2_parity(tmp);
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    test_flash128_v2_cuda_parity();
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_core_test", run_all);
}
