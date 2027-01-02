// src/poly/muse_glimmer_metal_w1_test.cpp - Metal Wave 1B / Wave 2 / Wave 3 Muse-Glimmer verification:
//   - df2_attn_part_f16_mpp (B=16, H=3584) vs scalar df2_attn_part_f16
//   - draft_fused_after_window (B=16, eager + captured graph) bit-exact vs unfused context+draft
//   - MuseGlimmer fused B=16 E2E + T>0 fail-closed
//   - Metal Wave 2 Hoisted Q4_K MPP + Flash-Decode Q8_0 MPP policy & E2E
//   - Metal Wave 3 norm_proj_in FP16, df2_a10_q4 + df2_a10_q4_ctx, muse_post_add_pre_rms_norm_half
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#include "solo_df2_leviathan.hpp"
#include "strata/quant/fp16.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "strata/poly/metal_repack.hpp"
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/dflash2_a10_test.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::poly;
using namespace strata::poly::muse_test;

void test_metal_w1_w2_w3([[maybe_unused]] const std::string& tmp) {
#if defined(STRATA_GPU_METAL)
    std::printf("[Metal W1/W2/W3] MuseGlimmer B=16 H=3584 DF2, Q4_K+AttnQ8Mpp, df2_a10_q4, fused norm...\n");
    // Pre-open zero-probe / zero-scratch guard: before any MuseGlimmer Engine::open(), default OFF
    // STRATA_METAL_MUSE_Q4K_MPP must not compile/probe pipelines or allocate wide scratch.
    {
        namespace md = strata::poly::metal_detail;
        if (!md::dense_a10_q4k_hoist_flag_on()) {
            CHECK(!md::dense_a10_q4k_hoist_ready_probed(),
                  "STRATA_METAL_MUSE_Q4K_MPP default OFF must not compile/probe pipelines");
            CHECK(md::dense_a10_q4k_wide_scratch_allocated_bytes() == 0,
                  "STRATA_METAL_MUSE_Q4K_MPP default OFF must allocate 0 wide scratch bytes");
            CHECK(!metal_dense_a10_q4k_hoist_enabled(),
                  "metal_dense_a10_q4k_hoist_enabled() must be false when default OFF");
        }
    }
    WideB16Fixture fx(tmp, /*build_gguf=*/true);
    constexpr int H = WideB16Fixture::H;
    constexpr int B = WideB16Fixture::B;
    constexpr int V = WideB16Fixture::V;
    const std::string& df2_dir = fx.df2_dir;
    const int n_ctx = WideB16Fixture::n_ctx;
    const auto& ctx_taps = fx.ctx_taps;
    const auto& emb_table = fx.emb_table;
    const int32_t anchor_tok = WideB16Fixture::anchor_tok;
    float* d_head = fx.d_head;
    const std::string& gguf = fx.gguf;
    const auto& w = fx.w;
    const auto& prompt = fx.prompt;
    const auto& ref_w = fx.ref_w;
    constexpr int I = WideB16Fixture::I;
    constexpr int NH = WideB16Fixture::NH;
    constexpr int NKV = WideB16Fixture::NKV;
    constexpr int GRP = WideB16Fixture::GRP;
    std::vector<float> emb_anc(emb_table.begin() + (size_t) anchor_tok * H,
                               emb_table.begin() + (size_t) (anchor_tok + 1) * H);
    std::vector<float> emb_mask(emb_table.begin(), emb_table.begin() + H);
    const auto ref_fn = df2_wide_cpu_ref_final_hidden(
        ref_w, H, I, NH, NKV, B, GRP, /*win=*/128, /*theta=*/500000.0, /*eps=*/1e-5,
        ctx_taps, n_ctx, /*pos0=*/0, emb_anc, emb_mask);

    // 7C. Wave 1B Metal verification:
    //  (a) df2_attn_part_f16_mpp (B=16, H=3584, grid.z=2) vs scalar df2_attn_part_f16 (graceful fallback on Apple9)
    //  (b) draft_fused_after_window (B=16, meta_half=16, eager + captured graph) bit-exact vs unfused context+draft
    {
        namespace md = strata::poly::metal_detail;
        struct MppGuard {
            ~MppGuard() { md::df2_attn_mpp_set_override(-1); }
        } mpp_guard;

        float* d_emb = nullptr;
        CHECK(cudaMalloc((void**) &d_emb, emb_table.size() * sizeof(float)) == cudaSuccess, "alloc d_emb");
        struct EmbFree {
            float* p;
            ~EmbFree() {
                if (p) cudaFree(p);
            }
        } emb_free{d_emb};
        CHECK(h2d_sync(d_emb, emb_table.data(), emb_table.size() * sizeof(float)), "copy d_emb");

        // (a) df2_attn_part_f16_mpp B=16 vs scalar df2_attn_part_f16
        ScopedEnvVar env_kv("STRATA_POLY_DF2_KV_FP16", "1");
        auto run_b16_with_mpp = [&](int mpp_ov, std::vector<float>& out_fn, int32_t out_tok[15]) {
            md::df2_attn_mpp_set_override(mpp_ov);
            DFlash2Drafter df;
            DFlash2Drafter::LoadOptions lopt;
            lopt.quant = DFlash2Drafter::WeightQuant::kQ8_0;
            lopt.target_n_layer = 2;
            lopt.target_n_embd = H;
            lopt.target_n_vocab = V;
            std::string err;
            CHECK(df.load(df2_dir, 0, err, lopt), ("df2 mpp load failed: " + err).c_str());
            CHECK(df.bind_device_embed(d_emb, 0u, V, err), ("df2 mpp bind_device_embed failed: " + err).c_str());
            CHECK(df.bind_head(d_head, 0u, V, {}, err, 1.0f), ("df2 mpp bind_head failed: " + err).c_str());
            CHECK(df.prepare(df.landing(), err), ("df2 mpp prepare failed: " + err).c_str());
            CHECK(h2d_sync(df.landing(), ctx_taps.data(), ctx_taps.size() * sizeof(float)), "copy landing mpp");
            float p15[15] = {};
            CHECK(df.draft(df.landing(), n_ctx, 0, anchor_tok, out_tok, p15, err), ("df2 mpp draft failed: " + err).c_str());
            CHECK(df.debug_final_hidden(out_fn, err), ("df2 mpp debug_final_hidden failed: " + err).c_str());
        };
        std::vector<float> fn_scalar, fn_mpp;
        int32_t tok_scalar[15] = {}, tok_mpp[15] = {};
        run_b16_with_mpp(0, fn_scalar, tok_scalar);
        run_b16_with_mpp(1, fn_mpp, tok_mpp);
        SliceStats mpp_cmp;
        for (size_t i = 0; i < fn_scalar.size(); ++i) mpp_cmp.add(fn_mpp[i], fn_scalar[i]);
        std::printf("  [df2_attn_part_f16_mpp B=16 H=3584] active=%d cos=%.6f max_abs=%.5f\n",
                    md::df2_attn_mpp_enabled() ? 1 : 0, mpp_cmp.cos(), mpp_cmp.max_abs);
        CHECK(mpp_cmp.cos() >= 0.9999 && mpp_cmp.max_abs < 0.05,
              "df2_attn_part_f16_mpp B=16 diverged from scalar df2_attn_part_f16");
        if (!md::hw_topo().is_apple10) {
            CHECK(mpp_cmp.max_abs == 0.0, "Apple9 fallback for df2_attn_part_f16_mpp must be bit-exact");
        }
        md::df2_attn_mpp_set_override(-1);

        // (b) draft_fused_after_window(B=16, meta_half=16) eager + graph vs unfused context+draft
        {
            const int t_win = 16;
            const int tap_n = 2 * H;
            const auto win_taps = make_weights((size_t) t_win * (size_t) tap_n, 0x55aa1616u, 0.25f);

            DFlash2Drafter df_ref, df_fused;
            DFlash2Drafter::LoadOptions lopt;
            lopt.quant = DFlash2Drafter::WeightQuant::kQ8_0;
            lopt.target_n_layer = 2;
            lopt.target_n_embd = H;
            lopt.target_n_vocab = V;
            std::string err;
            for (DFlash2Drafter* p : {&df_ref, &df_fused}) {
                CHECK(p->load(df2_dir, 0, err, lopt), ("df2 fused load failed: " + err).c_str());
                CHECK(p->bind_device_embed(d_emb, 0u, V, err), ("df2 fused bind_device_embed failed: " + err).c_str());
                CHECK(p->bind_head(d_head, 0u, V, {}, err, 1.0f), ("df2 fused bind_head failed: " + err).c_str());
            }

            Likeliest* d_picks = nullptr;
            int32_t* d_wtok = nullptr;
            cudaStream_t tst = nullptr;
            CHECK(cudaMalloc((void**) &d_picks, (size_t) t_win * sizeof(Likeliest)) == cudaSuccess, "alloc d_picks");
            CHECK(cudaMalloc((void**) &d_wtok, (size_t) t_win * sizeof(int32_t)) == cudaSuccess, "alloc d_wtok");
            CHECK(cudaStreamCreate(&tst) == cudaSuccess, "create tst stream");
            struct FusedCleanup {
                Likeliest* dp;
                int32_t* dw;
                cudaStream_t st;
                ~FusedCleanup() {
                    if (st) cudaStreamDestroy(st);
                    if (dw) cudaFree(dw);
                    if (dp) cudaFree(dp);
                }
            } fclean{d_picks, d_wtok, tst};

            // Test both partial accept (right=9 -> n_acc=10 > 8!) and full accept (right=15 -> n_acc=16)
            for (int expect_right : {9, 15}) {
                const int64_t pos0 = 20;
                const int n_acc = expect_right + 1;
                std::vector<int32_t> wtok((size_t) t_win);
                for (int i = 0; i < t_win; ++i) wtok[(size_t) i] = (i * 3 + 1) % V;
                std::vector<Likeliest> picks((size_t) t_win);
                const int32_t expect_anchor = (expect_right * 5 + 7) % V;
                for (int i = 0; i < t_win; ++i) {
                    if (i < expect_right) picks[(size_t) i] = {wtok[(size_t) (i + 1)], 0.9f};
                    else if (i == expect_right) picks[(size_t) i] = {expect_anchor, 0.8f};
                    else picks[(size_t) i] = {(i + 1 < t_win) ? wtok[(size_t) (i + 1)] : 1, 0.7f};
                }
                CHECK(h2d_sync(d_picks, picks.data(), picks.size() * sizeof(Likeliest)), "copy d_picks");
                CHECK(h2d_sync(d_wtok, wtok.data(), wtok.size() * sizeof(int32_t)), "copy d_wtok");

                // Unfused reference: commit exactly n_acc rows + draft(n_new=0, pos0 + n_acc, expect_anchor)
                df_ref.reset();
                CHECK(h2d_sync(df_ref.landing(), win_taps.data(), (size_t) n_acc * (size_t) tap_n * sizeof(float)),
                      "copy ref landing");
                CHECK(df_ref.context(df_ref.landing(), n_acc, pos0, err), ("ref context failed: " + err).c_str());
                int32_t ref_tok[15] = {};
                float ref_prob[15] = {};
                CHECK(df_ref.draft(nullptr, 0, pos0 + n_acc, expect_anchor, ref_tok, ref_prob, err),
                      ("ref draft failed: " + err).c_str());

                // Fused (eager then captured graph)
                for (int g_on = 0; g_on <= 1; ++g_on) {
                    df_fused.reset();
                    df_fused.set_graphs_enabled(g_on != 0);
                    CHECK(h2d_sync(df_fused.landing(), win_taps.data(), win_taps.size() * sizeof(float)),
                          "copy fused landing");
                    CHECK(df_fused.draft_fused_after_window(df_fused.landing(), t_win, d_picks, d_wtok, pos0, tst, err),
                          ("draft_fused_after_window(B=16) failed: " + err).c_str());
                    CHECK(cudaStreamSynchronize(tst) == cudaSuccess, "sync fused stream");
                    int32_t got_tok[15] = {};
                    float got_prob[15] = {};
                    int got_right = -1;
                    int32_t got_anchor = -1;
                    df_fused.read_fused_draft(got_tok, got_prob, &got_right, &got_anchor);
                    CHECK(got_right == expect_right && got_anchor == expect_anchor,
                          "draft_fused_after_window(B=16) wrong right/anchor");
                    for (int i = 0; i < 15; ++i) {
                        CHECK(got_tok[i] == ref_tok[i] && std::fabs(got_prob[i] - ref_prob[i]) < 1e-5f,
                              "draft_fused_after_window(B=16) diverged from unfused reference");
                    }
                }
            }
            std::printf("  [draft_fused_after_window B=16 H=3584] right=9 & right=15 eager+graph bit-exact PASS\n");
        }
        // (d) MuseGlimmer zero-copy device embed + can_fuse_draft() T>0 fail-closed (A10P-L16) + fused B=16 E2E loop
        {
            struct TopoGuard {
                ~TopoGuard() {
                    strata::poly::metal_dense_a10_set_override(-1);
                    md::set_hw_topo_override_for_test(nullptr);
                    dflash2_draw_context().clear();
                }
            } tguard;

            md::MetalHwTopo topo_a10 = md::hw_topo();
            topo_a10.is_apple10 = true;
            md::set_hw_topo_override_for_test(&topo_a10);

            constexpr int kGenFused = 24;
            Options o_base;
            o_base.model = gguf;
            o_base.max_context = 96;
            o_base.prompt_batch = 32;
            o_base.kv_format = KvFmt::kFp16;
            o_base.draft = false;
            o_base.window = 1;

            Options o_f = o_base;
            o_f.draft = true;
            o_f.window = 0;  // auto -> 16
            o_f.draft_model = df2_dir;

            float* d_w_emb = nullptr;
            struct WEmbFree {
                float* p;
                ~WEmbFree() {
                    if (p) cudaFree(p);
                }
            } w_emb_free{nullptr};

            auto run_b16_engine = [&](bool allow_fuse, bool check_a10p_l16, std::vector<int32_t>& out_toks,
                                      int& out_fused_rounds) {
                out_toks.clear();
                out_fused_rounds = 0;
                auto eng = Engine::open(o_f);
                auto* mg = dynamic_cast<MuseGlimmer*>(eng.get());
                CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr, "fused E2E MuseGlimmer open failed");
                if (md::hw_topo().host_ram_bytes >= (uint64_t(32) << 30)) {
                    CHECK(mg->dflash2_drafter()->has_device_embed(),
                          "MuseGlimmer::on_loaded() must bind zero-copy GPU token_embd on >=32 GiB Metal");
                } else if (!mg->dflash2_drafter()->has_device_embed()) {
                    // On < 32 GiB Macs, Engine::metal_register_nocopy intentionally skips zero-copy token_embd;
                    // verify can_fuse_draft() fails closed, then bind synthetic w.tok_embd on device to exercise
                    // the full MuseGlimmer fused B=16 path + A10P-L16 locally.
                    if (allow_fuse) {
                        CHECK(!eng->can_fuse_draft(), "can_fuse_draft() must be false without device embed");
                    }
                    if (!d_w_emb) {
                        CHECK(cudaMalloc((void**) &d_w_emb, w.tok_embd.size() * sizeof(float)) == cudaSuccess,
                              "alloc d_w_emb");
                        w_emb_free.p = d_w_emb;
                        CHECK(h2d_sync(d_w_emb, w.tok_embd.data(), w.tok_embd.size() * sizeof(float)), "copy d_w_emb");
                    }
                    std::string berr;
                    CHECK(mg->dflash2_drafter()->bind_device_embed(d_w_emb, 0u, V, berr),
                          ("test bind_device_embed failed: " + berr).c_str());
                    CHECK(mg->dflash2_drafter()->prepare(mg->dflash2_drafter()->landing(), berr),
                          ("test re-prepare failed: " + berr).c_str());
                }

                read_chunked(*eng, prompt.data(), (int) prompt.size() - 1);
                eng->end_read();
                eng->eval(&prompt.back(), 1, true);
                if (allow_fuse) {
                    // Before the first draft() flushes the 1 pending tap row, can_fuse_draft() stays false.
                    CHECK(!eng->can_fuse_draft(), "can_fuse_draft() must wait while df2_pending_n_ > 0");
                }

                int32_t cur = argmax_of(read_logits(*eng));
                out_toks.push_back(cur);
                bool checked_a10p_l16 = false;
                while ((int) out_toks.size() < kGenFused) {
                    int32_t win[16] = {};
                    win[0] = cur;
                    int nd = 0;
                    if (allow_fuse && eng->fused_draft_ready()) {
                        nd = eng->block_drafts();
                        for (int i = 0; i < nd; ++i) win[1 + i] = eng->block_token(i);
                    } else {
                        float p0 = 0.f;
                        win[1] = eng->draft(cur, 0, &p0);
                        nd = eng->block_drafts();
                        for (int i = 1; i < nd; ++i) win[1 + i] = eng->block_token(i);
                    }
                    CHECK(nd == 15, "expected 15 drafts in fused B=16 E2E loop");
                    if (check_a10p_l16 && !checked_a10p_l16) {
                        // A10P-L16: verify can_fuse_draft() returns true at T=0 and strictly false when T > 0!
                        dflash2_draw_context().clear();
                        const bool fuse_t0 = eng->can_fuse_draft();
                        dflash2_draw_context().temperature = 0.7f;
                        const bool fuse_tpos = eng->can_fuse_draft();
                        dflash2_draw_context().clear();
                        CHECK(fuse_t0, "MuseGlimmer::can_fuse_draft() should be true on Apple10 at T=0 after draft()");
                        CHECK(!fuse_tpos,
                              "A10P-L16 violation: MuseGlimmer::can_fuse_draft() must fail closed when T > 0");
                        checked_a10p_l16 = true;
                    }
                    const int m = 1 + nd;
                    eng->eval_picks(/*keep_logits=*/false);
                    if (allow_fuse && eng->can_fuse_draft() &&
                        eng->pos() + m + eng->draft_block_cap() <= eng->max_context()) {
                        eng->fuse_draft_next();
                    }
                    eng->window(win, m);
                    if (eng->fused_draft_ready()) ++out_fused_rounds;
                    int kept = 0;
                    for (int i = 0; i < m; ++i) {
                        const int32_t pred = eng->picked(i);
                        ++kept;
                        if (i < nd && pred == win[1 + i]) {
                            out_toks.push_back(pred);
                            if ((int) out_toks.size() >= kGenFused) break;
                        } else {
                            out_toks.push_back(pred);
                            break;
                        }
                    }
                    eng->keep(kept);
                    cur = out_toks.back();
                }
                out_toks.resize((size_t) kGenFused);
                if (check_a10p_l16) CHECK(checked_a10p_l16, "did not execute A10P-L16 check");
            };

            auto check_tok_parity = [](const char* label, const std::vector<int32_t>& ref_t,
                                       const std::vector<int32_t>& got_t, int fused_r) {
                if (got_t != ref_t) {
                    size_t k = 0;
                    while (k < ref_t.size() && k < got_t.size() && got_t[k] == ref_t[k]) ++k;
                    std::fprintf(stderr,
                                 "  [%s DIVERGE] first_diff=%zu ref=%d got=%d fused_rounds=%d\n",
                                 label, k, k < ref_t.size() ? ref_t[k] : -1, k < got_t.size() ? got_t[k] : -1,
                                 fused_r);
                    std::fprintf(stderr, "    ref_toks:");
                    for (int32_t t : ref_t) std::fprintf(stderr, " %d", t);
                    std::fprintf(stderr, "\n    got_toks:");
                    for (int32_t t : got_t) std::fprintf(stderr, " %d", t);
                    std::fprintf(stderr, "\n");
                }
                CHECK(got_t == ref_t, (std::string(label) + " diverged from reference").c_str());
            };

            // (d.1) Default 0-env (dense_a10=1): fused window(16) must match unfused window(16) 24/24 bit-exact
            strata::poly::metal_dense_a10_set_override(-1);
            std::vector<int32_t> unfused_toks, got_toks_a10;
            int unfused_rounds = 0, fused_rounds_a10 = 0;
            run_b16_engine(/*allow_fuse=*/false, /*check_a10p_l16=*/false, unfused_toks, unfused_rounds);
            run_b16_engine(/*allow_fuse=*/true, /*check_a10p_l16=*/true, got_toks_a10, fused_rounds_a10);
            CHECK(fused_rounds_a10 >= 1, "expected at least one fused draft round in default E2E loop");
            check_tok_parity("MuseGlimmer fused vs unfused B=16 (dense_a10=default)", unfused_toks, got_toks_a10,
                             fused_rounds_a10);

            // (d.2) dense_a10=0 (consistent Q8_1 activations): fused window(16) must match base->eval(1) 24/24
            strata::poly::metal_dense_a10_set_override(0);
            std::vector<int32_t> ref_toks, got_toks_q8;
            {
                auto base = Engine::open(o_base);
                read_chunked(*base, prompt.data(), (int) prompt.size() - 1);
                base->end_read();
                base->eval(&prompt.back(), 1, true);
                int32_t nt = argmax_of(read_logits(*base));
                ref_toks.push_back(nt);
                for (int i = 1; i < kGenFused; ++i) {
                    base->eval(&nt, 1, true);
                    nt = argmax_of(read_logits(*base));
                    ref_toks.push_back(nt);
                }
            }
            int fused_rounds_q8 = 0;
            run_b16_engine(/*allow_fuse=*/true, /*check_a10p_l16=*/false, got_toks_q8, fused_rounds_q8);
            CHECK(fused_rounds_q8 >= 1, "expected at least one fused draft round in dense_a10=0 E2E loop");
            check_tok_parity("MuseGlimmer fused B=16 vs eval(1) (dense_a10=0)", ref_toks, got_toks_q8, fused_rounds_q8);
            strata::poly::metal_dense_a10_set_override(-1);

            std::printf("  [MuseGlimmer fused B=16 E2E + A10P-L16] %d/%d vs unfused(a10) (%d fused) & "
                        "%d/%d vs eval(1)(q8) (%d fused) PASS (T>0 fail-closed)\n",
                        kGenFused, kGenFused, fused_rounds_a10, kGenFused, kGenFused, fused_rounds_q8);
        }

        // 7F. Metal Wave 2 (G0-D1 Hoisted Q4_K MPP + G0-D2 Flash-Decode Q8_0 MPP) policy + E2E check
        {
            struct Wave2Guard {
                ~Wave2Guard() {
                    metal_attn_q8_mpp_set_override(-1);
                    metal_dense_a10_q4k_hoist_set_override(-1);
                }
            } w2_guard;

            if (!md::dense_a10_q4k_hoist_flag_on()) {
                CHECK(!metal_dense_a10_q4k_hoist_enabled(),
                      "metal_dense_a10_q4k_hoist_enabled() must be false when default OFF");
            }
            metal_attn_q8_mpp_set_override(0);
            metal_dense_a10_q4k_hoist_set_override(0);
            CHECK(!metal_attn_q8_mpp_enabled(), "metal_attn_q8_mpp override=0 must disable");
            CHECK(!metal_dense_a10_q4k_hoist_enabled(), "metal_dense_a10_q4k_hoist override=0 must disable");

            MuseSpec sp2;
            sp2.n_layer = 2;
            sp2.n_embd = 256;
            sp2.n_ff = 512;
            sp2.n_head = 32;
            sp2.n_kv = 2;        // exact 16:1 GQA, D=128
            sp2.head_dim = 128;
            sp2.n_rot = 128;
            sp2.n_vocab = 64;
            sp2.window = 8;
            sp2.swa_pattern = {1, 0};  // 1 SWA (ring wrap) + 1 Global NoPE
            sp2.q4_k_weights = true;
            const auto w2 = generate_muse_weights(sp2, 9753u);
            const std::string gguf_w2 = join_path(tmp, "muse_wave2_q4k.gguf");
            write_muse_gguf(gguf_w2, w2);

            const std::vector<int32_t> p12 = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45};  // 12 > window(8)
            const int32_t win8[8] = {3, 7, 11, 15, 19, 23, 27, 31};
            const int32_t win16[16] = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62};
            const int32_t tok1 = 49;

            auto run_wave2 = [&](bool on, bool& attn_active, bool& q4k_active) -> std::vector<float> {
                metal_attn_q8_mpp_set_override(on ? 1 : 0);
                metal_dense_a10_q4k_hoist_set_override(on ? 1 : 0);
                Options o;
                o.model = gguf_w2;
                o.max_context = 96;
                o.prompt_batch = 32;
                o.window = 16;
                o.kv_format = KvFmt::kQ8_0;
                o.draft = false;
                auto e = Engine::open(o);
                attn_active = metal_attn_q8_mpp_enabled();
                q4k_active = metal_dense_a10_q4k_hoist_enabled();

                read_chunked(*e, p12.data(), (int) p12.size());
                e->end_read();

                std::vector<float> all;
                all.reserve((size_t) (8 + 16 + 1) * (size_t) sp2.n_vocab);
                e->window(win8, 8);
                for (int i = 0; i < 8; ++i) {
                    const auto li = read_logits_of(*e, i);
                    all.insert(all.end(), li.begin(), li.end());
                }
                e->keep(5);

                e->window(win16, 16);
                for (int i = 0; i < 16; ++i) {
                    const auto li = read_logits_of(*e, i);
                    all.insert(all.end(), li.begin(), li.end());
                }
                e->keep(9);

                e->eval(&tok1, 1, true);
                const auto l1 = read_logits(*e);
                all.insert(all.end(), l1.begin(), l1.end());
                return all;
            };

            bool off_attn = true, off_q4k = true;
            bool on_attn = false, on_q4k = false;
            const auto ref_w2 = run_wave2(false, off_attn, off_q4k);
            const auto got_w2 = run_wave2(true, on_attn, on_q4k);
            CHECK(!off_attn && !off_q4k, "Metal 7F OFF run must keep both Wave 2 gates disabled");
            CHECK(ref_w2.size() == got_w2.size() && !ref_w2.empty(), "Metal 7F logit count mismatch");
            for (float v : got_w2) CHECK(std::isfinite(v), "Metal 7F produced non-finite logit");
            const float diff_w2 = max_abs_diff_f32(got_w2, ref_w2);

            if (md::hw_topo().is_apple10) {
                CHECK(on_attn, "Metal 7F Apple10: metal_attn_q8_mpp_enabled() must be true when override=1");
                if (metal_dense_a10_enabled()) {
                    CHECK(on_q4k, "Metal 7F Apple10: metal_dense_a10_q4k_hoist_enabled() must be true when override=1");
                }
                CHECK(diff_w2 < 0.05f, "Metal 7F Apple10 Wave 2 E2E logits diverged > 0.05");
                std::printf("  [Metal 7F Wave2 Q4_K+AttnQ8Mpp Apple10 E2E] attn=%d q4k=%d win(8)+win(16)+eval(1) max_abs=%.5f PASS\n",
                            on_attn ? 1 : 0, on_q4k ? 1 : 0, diff_w2);
            } else {
                CHECK(!on_attn && !on_q4k, "Metal 7F non-Apple10: Wave 2 gates must fail closed");
                CHECK(!md::dense_a10_q4k_hoist_ready_probed(),
                      "Metal 7F non-Apple10: Q4_K hoist must not compile/probe pipelines");
                CHECK(md::dense_a10_q4k_wide_scratch_allocated_bytes() == 0,
                      "Metal 7F non-Apple10: Q4_K hoist must allocate 0 wide scratch bytes");
                CHECK(diff_w2 == 0.0f, "Metal 7F non-Apple10 fallback must be bit-exact vs OFF");
                std::printf("  [Metal 7F Wave2 Q4_K+AttnQ8Mpp non-Apple10] fail-closed 0-compile/0B max_abs=%.5f PASS\n",
                            diff_w2);
            }
        }

        // 7G. Metal Wave 3 (W3-A Zero-Q8_1 Fused FP16 Decode Norm + W3-B Apple10 MPP Q4_0 DFlash2 GEMM)
        {
            struct Wave3Guard {
                ~Wave3Guard() {
                    metal_attn_q8_mpp_set_override(-1);
                    metal_dense_a10_q4k_hoist_set_override(-1);
                    md::df2_a10_q4_set_override(-1);
                }
            } w3_guard;

            // (a) W3-A: metal_dense_a10_xh_buf(6656, 16) + wide(19968, 16) & MuseGlimmer Q4_K parity across n=2,4,8
            {
                metal_attn_q8_mpp_set_override(0);
                metal_dense_a10_q4k_hoist_set_override(1);
                void* p_6656 = metal_dense_a10_xh_buf(6656, 16, /*use_sh_slot=*/false, nullptr);
                void* p_19968 = metal_dense_a10_xh_buf(19968, 16, /*use_sh_slot=*/false, nullptr);
                if (md::hw_topo().is_apple10 && metal_dense_a10_enabled()) {
                    CHECK(p_6656 != nullptr, "W3-A Apple10: metal_dense_a10_xh_buf(6656, 16) must succeed");
                    CHECK(p_19968 != nullptr, "W3-A Apple10: metal_dense_a10_xh_buf(19968, 16) wide fallback must succeed");
                } else if (!md::hw_topo().is_apple10) {
                    CHECK(p_6656 == nullptr && p_19968 == nullptr,
                          "W3-A non-Apple10: metal_dense_a10_xh_buf must return nullptr");
                    CHECK(md::dense_a10_q4k_wide_scratch_allocated_bytes() == 0,
                          "W3-A non-Apple10: wide scratch must remain 0B");
                }

                MuseSpec sp3;
                sp3.n_layer = 2;
                sp3.n_embd = 256;
                sp3.n_ff = 512;
                sp3.n_head = 32;
                sp3.n_kv = 2;
                sp3.head_dim = 128;
                sp3.n_rot = 128;
                sp3.n_vocab = 64;
                sp3.window = 8;
                sp3.swa_pattern = {1, 0};
                sp3.q4_k_weights = true;
                const auto w3 = generate_muse_weights(sp3, 9876u);
                const std::string gguf_w3 = join_path(tmp, "muse_w3a_q4k.gguf");
                write_muse_gguf(gguf_w3, w3);

                const std::vector<int32_t> p10 = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38};
                const int32_t w2_toks[2] = {5, 11};
                const int32_t w4_toks[4] = {17, 23, 29, 35};
                const int32_t w8_toks[8] = {4, 12, 20, 28, 36, 44, 52, 60};

                auto run_w3a = [&](bool on) -> std::vector<float> {
                    metal_dense_a10_q4k_hoist_set_override(on ? 1 : 0);
                    Options o;
                    o.model = gguf_w3;
                    o.max_context = 64;
                    o.prompt_batch = 16;
                    o.window = 8;
                    o.kv_format = KvFmt::kQ8_0;
                    o.draft = false;
                    auto e = Engine::open(o);
                    read_chunked(*e, p10.data(), (int) p10.size());
                    e->end_read();

                    std::vector<float> out;
                    out.reserve((size_t) (2 + 4 + 8) * (size_t) sp3.n_vocab);
                    auto append_win = [&](const int32_t* toks, int m, int keep_n) {
                        e->window(toks, m);
                        for (int i = 0; i < m; ++i) {
                            const auto li = read_logits_of(*e, i);
                            out.insert(out.end(), li.begin(), li.end());
                        }
                        e->keep(keep_n);
                    };
                    append_win(w2_toks, 2, 1);
                    append_win(w4_toks, 4, 2);
                    append_win(w8_toks, 8, 4);
                    return out;
                };

                const auto ref_w3a = run_w3a(false);
                const auto got_w3a = run_w3a(true);
                CHECK(ref_w3a.size() == got_w3a.size() && !ref_w3a.empty(), "W3-A logit count mismatch");
                for (float v : got_w3a) CHECK(std::isfinite(v), "W3-A produced non-finite logit");
                const float diff_w3a = max_abs_diff_f32(got_w3a, ref_w3a);
                if (md::hw_topo().is_apple10) {
                    CHECK(diff_w3a < 0.05f, "W3-A Apple10 n=2,4,8 fused FP16 norm logits diverged > 0.05");
                } else {
                    CHECK(diff_w3a == 0.0f, "W3-A non-Apple10 fallback must be bit-exact vs OFF");
                }
                std::printf("  [Metal 7G W3-A norm_proj_in FP16 n=2,4,8] xh_6656=%d xh_19968=%d max_abs=%.5f PASS\n",
                            p_6656 != nullptr ? 1 : 0, p_19968 != nullptr ? 1 : 0, diff_w3a);
                metal_dense_a10_q4k_hoist_set_override(-1);
                metal_attn_q8_mpp_set_override(-1);
            }

            // (b) W3-B: STRATA_POLY_DF2_QUANT=q4_0 + STRATA_METAL_DF2_A10_Q4=1 policy, B=16 hidden parity, & B=4 E2E
            {
                md::df2_a10_q4_set_override(0);
                CHECK(!md::df2_a10_q4_enabled(), "W3-B: df2_a10_q4 override=0 must disable");
                md::df2_a10_q4_set_override(1);
                if (md::hw_topo().is_apple10 && md::df2_a10_enabled()) {
                    CHECK(md::df2_a10_q4_enabled(), "W3-B Apple10: df2_a10_q4 override=1 must enable");
                    CHECK(md::df2_a10_q4_compile_all_pipelines(), "W3-B Apple10: df2_a10_q4 pipelines must compile");
                } else if (!md::hw_topo().is_apple10) {
                    CHECK(!md::df2_a10_q4_enabled(), "W3-B non-Apple10: df2_a10_q4 must fail closed");
                    CHECK(!md::df2_a10_q4_compile_all_pipelines(),
                          "W3-B non-Apple10: df2_a10_q4_compile_all_pipelines must return false");
                }

                // Direct B=16 Q4_0 DFlash2 final hidden parity (df2_a10_q4=1 vs =0, covers M=16 & wide H=3584)
                auto run_q4_df2_b16 = [&](int q4_ov, std::vector<float>& out_fn, int32_t out_tok[15]) {
                    md::df2_a10_q4_set_override(q4_ov);
                    DFlash2Drafter df;
                    DFlash2Drafter::LoadOptions lopt;
                    lopt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
                    lopt.target_n_layer = 2;
                    lopt.target_n_embd = H;
                    lopt.target_n_vocab = V;
                    std::string err;
                    CHECK(df.load(df2_dir, 0, err, lopt), ("W3-B df2 q4 load failed: " + err).c_str());
                    CHECK(df.weight_quant() == DFlash2Drafter::WeightQuant::kQ4_0, "W3-B expected kQ4_0");
                    CHECK(df.bind_device_embed(d_emb, 0u, V, err), ("W3-B bind_device_embed failed: " + err).c_str());
                    CHECK(df.bind_head(d_head, 0u, V, {}, err, 1.0f), ("W3-B bind_head failed: " + err).c_str());
                    CHECK(df.prepare(df.landing(), err), ("W3-B prepare failed: " + err).c_str());
                    CHECK(h2d_sync(df.landing(), ctx_taps.data(), ctx_taps.size() * sizeof(float)), "W3-B copy landing");
                    float p15[15] = {};
                    CHECK(df.draft(df.landing(), n_ctx, 0, anchor_tok, out_tok, p15, err),
                          ("W3-B draft failed: " + err).c_str());
                    CHECK(df.debug_final_hidden(out_fn, err), ("W3-B debug_final_hidden failed: " + err).c_str());
                };
                std::vector<float> fn_q4_off, fn_q4_on;
                int32_t tok_q4_off[15] = {}, tok_q4_on[15] = {};
                run_q4_df2_b16(0, fn_q4_off, tok_q4_off);
                run_q4_df2_b16(1, fn_q4_on, tok_q4_on);
                SliceStats q4_cmp;
                for (size_t i = 0; i < fn_q4_off.size(); ++i) q4_cmp.add(fn_q4_on[i], fn_q4_off[i]);
                std::printf("  [Metal 7G W3-B diag] active=%d cos=%.6f rmse=%.5f max_abs=%.5f\n",
                            md::df2_a10_q4_enabled() ? 1 : 0, q4_cmp.cos(), q4_cmp.rmse(), q4_cmp.max_abs);
                std::fflush(stdout);
                CHECK(q4_cmp.cos() >= 0.999 && q4_cmp.rmse() < 0.05 && q4_cmp.max_abs < 0.5,
                      "W3-B df2_a10_q4 B=16 final hidden diverged from baseline Q4_0");
                if (!md::hw_topo().is_apple10) {
                    CHECK(q4_cmp.max_abs == 0.0, "W3-B non-Apple10 fallback must be bit-exact");
                }

                // Full synthetic MuseGlimmer + DFlash2(block_size=4, STRATA_POLY_DF2_QUANT=q4_0) E2E parity
                MuseSpec sp_b4;
                sp_b4.n_layer = 4;
                sp_b4.n_embd = 512;
                sp_b4.n_ff = 512;
                sp_b4.n_head = 16;
                sp_b4.n_kv = 1;
                sp_b4.head_dim = 128;
                sp_b4.n_rot = 128;
                sp_b4.n_vocab = 64;
                sp_b4.window = 8;
                sp_b4.q8_weights = true;
                const auto w_b4 = generate_muse_weights(sp_b4, 7331u);
                const std::string gguf_b4 = join_path(tmp, "muse_w3b_b4_target.gguf");
                write_muse_gguf(gguf_b4, w_b4);
                const std::string df2_b4 = join_path(tmp, "muse_w3b_b4_draft");
                build_synthetic_df2_dir(df2_b4, sp_b4.n_embd, sp_b4.n_vocab, /*block_size=*/4, /*taps=*/{0, 2}, 8442u);

                ScopedEnvVar env_df2_q4("STRATA_POLY_DF2_QUANT", "q4_0");
                const std::vector<int32_t> pr_b4 = {3, 7, 11, 19, 27, 35, 43, 51, 9, 17};
                constexpr int kGenW3b = 12;

                auto run_b4_e2e = [&](int q4_ov) -> std::vector<int32_t> {
                    md::df2_a10_q4_set_override(q4_ov);
                    Options o;
                    o.model = gguf_b4;
                    o.max_context = 64;
                    o.prompt_batch = 16;
                    o.kv_format = KvFmt::kFp16;
                    o.draft = true;
                    o.window = 4;
                    o.draft_model = df2_b4;
                    auto spec = Engine::open(o);
                    auto* mg = dynamic_cast<MuseGlimmer*>(spec.get());
                    CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr, "W3-B B=4 drafter load failed");
                    CHECK(mg->dflash2_drafter()->weight_quant() == DFlash2Drafter::WeightQuant::kQ4_0,
                          "W3-B B=4 STRATA_POLY_DF2_QUANT=q4_0 must select kQ4_0");
                    spec->read(pr_b4.data(), (int) pr_b4.size() - 1);
                    spec->end_read();
                    spec->eval(&pr_b4.back(), 1, true);
                    std::vector<int32_t> toks;
                    int32_t cur = argmax_of(read_logits(*spec));
                    toks.push_back(cur);
                    while ((int) toks.size() < kGenW3b) {
                        float p0 = 0.f;
                        const int32_t d0 = spec->draft(cur, 0, &p0);
                        const int nd = std::min(spec->block_drafts(), 3);
                        CHECK(nd >= 1 && nd <= 3, "W3-B B=4 invalid block_drafts");
                        int32_t win[4] = {};
                        win[0] = cur;
                        win[1] = d0;
                        for (int i = 1; i < nd; ++i) win[1 + i] = spec->block_token(i);
                        const int m = 1 + nd;
                        spec->window(win, m);
                        int kept = 0;
                        for (int i = 0; i < m; ++i) {
                            const int32_t pred = argmax_of(read_logits_of(*spec, i));
                            ++kept;
                            if (i < nd && pred == win[1 + i]) {
                                toks.push_back(pred);
                                if ((int) toks.size() >= kGenW3b) break;
                            } else {
                                toks.push_back(pred);
                                break;
                            }
                        }
                        spec->keep(kept);
                        cur = toks.back();
                    }
                    toks.resize(kGenW3b);
                    return toks;
                };

                const auto toks_off = run_b4_e2e(0);
                const auto toks_on = run_b4_e2e(1);
                CHECK(toks_on == toks_off, "W3-B B=4 Q4_0 speculative decode diverged between df2_a10_q4=1 and =0");

                // W3-D2 wide context(64 > meta_half) parity for df2_a10_q4_ctx_32_32_k4 vs df2_gemm_q4_ctx_mma
                {
                    constexpr int kCtxN = 64;
                    const int b4_tap_n = 2 * sp_b4.n_embd;
                    const auto h_ctx64 = make_weights((size_t) kCtxN * (size_t) b4_tap_n, 0x3d20c4u, 0.2f);
                    float* d_ctx64 = nullptr;
                    float* d_b4_emb = nullptr;
                    float* d_b4_head = nullptr;
                    CHECK(cudaMalloc((void**) &d_ctx64, h_ctx64.size() * sizeof(float)) == cudaSuccess, "alloc ctx64");
                    CHECK(cudaMalloc((void**) &d_b4_emb, w_b4.tok_embd.size() * sizeof(float)) == cudaSuccess, "alloc b4 emb");
                    CHECK(cudaMalloc((void**) &d_b4_head, w_b4.output.size() * sizeof(float)) == cudaSuccess, "alloc b4 head");
                    struct CtxFree {
                        float *a, *b, *c;
                        ~CtxFree() {
                            if (c) cudaFree(c);
                            if (b) cudaFree(b);
                            if (a) cudaFree(a);
                        }
                    } cfree{d_ctx64, d_b4_emb, d_b4_head};
                    CHECK(h2d_sync(d_ctx64, h_ctx64.data(), h_ctx64.size() * sizeof(float)), "cp ctx64");
                    CHECK(h2d_sync(d_b4_emb, w_b4.tok_embd.data(), w_b4.tok_embd.size() * sizeof(float)), "cp b4 emb");
                    CHECK(h2d_sync(d_b4_head, w_b4.output.data(), w_b4.output.size() * sizeof(float)), "cp b4 head");

                    auto run_ctx64 = [&](int q4_ov, std::vector<float>& out_fn) {
                        md::df2_a10_q4_set_override(q4_ov);
                        DFlash2Drafter df;
                        DFlash2Drafter::LoadOptions lopt;
                        lopt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
                        lopt.target_n_layer = 4;
                        lopt.target_n_embd = sp_b4.n_embd;
                        lopt.target_n_vocab = sp_b4.n_vocab;
                        std::string err;
                        CHECK(df.load(df2_b4, 0, err, lopt), ("W3-D2 ctx64 load failed: " + err).c_str());
                        CHECK(df.bind_device_embed(d_b4_emb, 0u, sp_b4.n_vocab, err),
                              ("W3-D2 bind_device_embed failed: " + err).c_str());
                        CHECK(df.bind_head(d_b4_head, 0u, sp_b4.n_vocab, {}, err, 1.0f),
                              ("W3-D2 bind_head failed: " + err).c_str());
                        CHECK(df.context(d_ctx64, kCtxN, 0, err), ("W3-D2 context(64) failed: " + err).c_str());
                        int32_t dtok[3] = {};
                        float dprob[3] = {};
                        CHECK(df.draft(nullptr, 0, kCtxN, 7, dtok, dprob, err),
                              ("W3-D2 post-ctx64 draft failed: " + err).c_str());
                        CHECK(df.debug_final_hidden(out_fn, err), ("W3-D2 debug_final_hidden failed: " + err).c_str());
                    };
                    std::vector<float> ctx_off, ctx_on;
                    run_ctx64(0, ctx_off);
                    run_ctx64(1, ctx_on);
                    SliceStats ctx_cmp;
                    for (size_t i = 0; i < ctx_off.size(); ++i) ctx_cmp.add(ctx_on[i], ctx_off[i]);
                    CHECK(ctx_cmp.cos() >= 0.999 && ctx_cmp.rmse() < 0.05 && ctx_cmp.max_abs < 0.5,
                          "W3-D2 df2_a10_q4_ctx_32_32_k4 context(64) diverged from baseline Q4_0");
                    if (!md::hw_topo().is_apple10) {
                        CHECK(ctx_cmp.max_abs == 0.0, "W3-D2 non-Apple10 context(64) fallback must be bit-exact");
                    }
                    std::printf("  [Metal 7G W3-D2 df2_a10_q4_ctx] active=%d ctx(64) cos=%.6f rmse=%.5f max_abs=%.5f PASS\n",
                                md::df2_a10_q4_enabled() ? 1 : 0, ctx_cmp.cos(), ctx_cmp.rmse(), ctx_cmp.max_abs);
                }

                std::printf("  [Metal 7G W3-B df2_a10_q4] active=%d B=16 cos=%.6f rmse=%.5f max_abs=%.5f, B=4 E2E %d/%d PASS\n",
                            md::df2_a10_q4_enabled() ? 1 : 0, q4_cmp.cos(), q4_cmp.rmse(), q4_cmp.max_abs,
                            kGenW3b, kGenW3b);
            }

            // (c) W3-D1: metal_detail::muse_post_add_pre_rms_norm_half parity on H=256 & H=6656, rows={2, 8, 16}
            {
                cudaStream_t nst = nullptr;
                CHECK(cudaStreamCreate(&nst) == cudaSuccess, "W3-D1 create stream");
                struct StGuard {
                    cudaStream_t s;
                    ~StGuard() { if (s) cudaStreamDestroy(s); }
                } st_guard{nst};

                float worst_r = 0.f, worst_xn = 0.f, worst_xh = 0.f;
                for (int H_n : {256, 6656}) {
                    const auto h_wp = make_weights((size_t) H_n, 0x9100u + (uint32_t) H_n, 0.25f, 1.0f);
                    const auto h_wr = make_weights((size_t) H_n, 0x9200u + (uint32_t) H_n, 0.25f, 1.0f);
                    float *d_wp = nullptr, *d_wr = nullptr;
                    CHECK(cudaMalloc((void**) &d_wp, (size_t) H_n * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &d_wr, (size_t) H_n * sizeof(float)) == cudaSuccess,
                          "W3-D1 alloc norm weights");
                    struct WFree {
                        float *a, *b;
                        ~WFree() { if (b) cudaFree(b); if (a) cudaFree(a); }
                    } wf{d_wp, d_wr};
                    CHECK(cudaMemcpy(d_wp, h_wp.data(), (size_t) H_n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(d_wr, h_wr.data(), (size_t) H_n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "W3-D1 copy norm weights");

                    for (int rows : {2, 8, 16}) {
                        const size_t tot = (size_t) rows * (size_t) H_n;
                        const auto h_y = make_weights(tot, 0x9300u + (uint32_t) H_n + (uint32_t) rows, 1.2f);
                        const auto h_r = make_weights(tot, 0x9400u + (uint32_t) H_n + (uint32_t) rows, 1.2f);
                        float *d_y = nullptr, *d_r = nullptr, *d_xn = nullptr;
                        uint16_t* d_xh = nullptr;
                        CHECK(cudaMalloc((void**) &d_y, tot * sizeof(float)) == cudaSuccess &&
                                  cudaMalloc((void**) &d_r, tot * sizeof(float)) == cudaSuccess &&
                                  cudaMalloc((void**) &d_xn, tot * sizeof(float)) == cudaSuccess &&
                                  cudaMalloc((void**) &d_xh, tot * sizeof(uint16_t)) == cudaSuccess,
                              "W3-D1 alloc row bufs");
                        struct RFree {
                            float *a, *b, *c;
                            uint16_t* d;
                            ~RFree() { if (d) cudaFree(d); if (c) cudaFree(c); if (b) cudaFree(b); if (a) cudaFree(a); }
                        } rf{d_y, d_r, d_xn, d_xh};
                        CHECK(cudaMemcpy(d_y, h_y.data(), tot * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_r, h_r.data(), tot * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                              "W3-D1 copy row bufs");

                        const float post_eps = 1e-8f;
                        const float pre_eps = 1e-5f;
                        constexpr int kNumTaps = 5;
                        constexpr int kTapSlot = 3;
                        const int64_t tap_stride = (int64_t) kNumTaps * (int64_t) H_n;
                        const size_t tap_total = (size_t) rows * (size_t) tap_stride;
                        float* d_tap_buf = nullptr;
                        CHECK(cudaMalloc((void**) &d_tap_buf, tap_total * sizeof(float)) == cudaSuccess,
                              "W3-D1 alloc tap buf");
                        struct TapFree {
                            float* p;
                            ~TapFree() { if (p) cudaFree(p); }
                        } tf{d_tap_buf};
                        const std::vector<float> tap_canary(tap_total, -777.25f);
                        CHECK(cudaMemcpy(d_tap_buf, tap_canary.data(), tap_total * sizeof(float),
                                         cudaMemcpyHostToDevice) == cudaSuccess,
                              "W3-D1 init tap canary");
                        float* const d_tap_slot = d_tap_buf + (size_t) kTapSlot * (size_t) H_n;
                        md::muse_post_add_pre_rms_norm_half(d_y, d_wp, post_eps, d_r, d_wr, pre_eps,
                                                            d_xn, d_xh, H_n, rows, nst, d_tap_slot, tap_stride);
                        CHECK(cudaStreamSynchronize(nst) == cudaSuccess, "W3-D1 sync");

                        std::vector<float> got_r(tot), got_xn(tot), got_tap(tap_total);
                        std::vector<uint16_t> got_xh(tot);
                        CHECK(cudaMemcpy(got_r.data(), d_r, tot * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(got_xn.data(), d_xn, tot * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(got_xh.data(), d_xh, tot * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                  cudaMemcpy(got_tap.data(), d_tap_buf, tap_total * sizeof(float),
                                             cudaMemcpyDeviceToHost) == cudaSuccess,
                              "W3-D1 read back");

                        for (int rr = 0; rr < rows; ++rr) {
                            const size_t base = (size_t) rr * (size_t) H_n;
                            for (int sl = 0; sl < kNumTaps; ++sl) {
                                const size_t tbase = (size_t) rr * (size_t) tap_stride + (size_t) sl * (size_t) H_n;
                                for (int i = 0; i < H_n; ++i) {
                                    if (sl == kTapSlot) {
                                        uint32_t b_tap = 0, b_r = 0;
                                        std::memcpy(&b_tap, &got_tap[tbase + (size_t) i], 4);
                                        std::memcpy(&b_r, &got_r[base + (size_t) i], 4);
                                        CHECK(b_tap == b_r, "W3-D1 fused tap_dst must be 0-ULP bit-exact with r[]");
                                    } else {
                                        CHECK(got_tap[tbase + (size_t) i] == -777.25f,
                                              "W3-D1 fused tap_dst clobbered adjacent tap slot canary");
                                    }
                                }
                            }
                            double ss_post = 0.0;
                            for (int i = 0; i < H_n; ++i) {
                                const double yv = (double) h_y[base + (size_t) i];
                                ss_post += yv * yv;
                            }
                            const double inv_post = 1.0 / std::sqrt(ss_post / (double) H_n + (double) post_eps);
                            std::vector<double> r_ref((size_t) H_n);
                            double ss_pre = 0.0;
                            for (int i = 0; i < H_n; ++i) {
                                const double rv = (double) h_r[base + (size_t) i] +
                                                  (double) h_y[base + (size_t) i] * inv_post * (double) h_wp[(size_t) i];
                                r_ref[(size_t) i] = rv;
                                ss_pre += rv * rv;
                            }
                            const double inv_pre = 1.0 / std::sqrt(ss_pre / (double) H_n + (double) pre_eps);
                            for (int i = 0; i < H_n; ++i) {
                                const float ref_r = (float) r_ref[(size_t) i];
                                const float ref_xn = (float) (r_ref[(size_t) i] * inv_pre * (double) h_wr[(size_t) i]);
                                const float got_h = strata::quant::fp16_to_fp32(got_xh[base + (size_t) i]);
                                worst_r = std::max(worst_r, std::fabs(got_r[base + (size_t) i] - ref_r));
                                worst_xn = std::max(worst_xn, std::fabs(got_xn[base + (size_t) i] - ref_xn));
                                worst_xh = std::max(worst_xh, std::fabs(got_h - ref_xn));
                            }
                        }
                    }
                }
                CHECK(worst_r <= 1e-5f, "W3-D1 muse_post_add_pre_rms_norm_half r_max exceeded 1e-5");
                CHECK(worst_xn <= 1e-5f, "W3-D1 muse_post_add_pre_rms_norm_half xn_max exceeded 1e-5");
                CHECK(worst_xh <= 2e-3f, "W3-D1 muse_post_add_pre_rms_norm_half xh_max exceeded 2e-3");
                std::printf("  [Metal 7G W3-D1 muse_post_add_pre_rms_norm_half H=256,6656 M=2,8,16] "
                            "r_max=%.2e xn_max=%.2e xh_max=%.2e PASS\n",
                            worst_r, worst_xn, worst_xh);
            }
        }

        // 7H. Track 1 topology-pinned default_dcut_min_slope() & default_solo_leviathan_dcut() matrix
        //     + Track 2a Q4_K_N16 prefill (n > 64) swiglu_clamp_half parity.
        {
            struct Track12Guard {
                ~Track12Guard() {
                    md::set_hw_topo_override_for_test(nullptr);
                    md::set_metal_autotune_override_for_test(-1);
                    md::set_metal_force_m3_override_for_test(-1);
                    set_muse_planar_q4k_n16_for_test(-1);
                }
            } t12_guard;

            auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
                md::MetalHwTopo t{};
                t.is_apple10 = a10;
                t.is_apple11 = (gen >= 18);
                t.gpu_gen = gen;
                t.gpu_cores = cores;
                t.host_ram_bytes = ram_gib << 30;
                return t;
            };
            const auto pro_64g    = make_topo(true,  17, 20,  64);
            const auto ultra_256g = make_topo(true,  17, 64, 256);
            const auto max_36c    = make_topo(true,  17, 36, 128);
            const auto m5_16g     = make_topo(true,  17,  8,  16);
            const auto m4_16g     = make_topo(false, 16, 10,  16);

            Options o_opt;
            o_opt.model = gguf;
            o_opt.max_context = 96;
            o_opt.prompt_batch = 32;
            o_opt.kv_format = KvFmt::kFp16;
            o_opt.draft = false;
            o_opt.window = 1;
            o_opt.metal_optimize = true;
            auto eng_opt = Engine::open(o_opt);

            Options o_noopt = o_opt;
            o_noopt.metal_optimize = false;
            auto eng_noopt = Engine::open(o_noopt);

            // Verified Apple10 tiers (apple10-64g+ and apple10-ultra-96g+) with autotune=1 && !force_m3:
            for (const auto& t_ver : {pro_64g, ultra_256g}) {
                md::set_hw_topo_override_for_test(&t_ver);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(0);
                CHECK(std::fabs(eng_opt->default_dcut_min_slope() - 0.002) < 1e-9,
                      "Track1 verified Apple10 Muse must return default_dcut_min_slope() == 0.002");
                CHECK(!eng_opt->default_solo_leviathan_dcut(),
                      "Track1 verified Apple10 Muse must keep default_solo_leviathan_dcut() == false");
                // Non-Muse base Engine virtual defaults stay untouched (0.16 / false).
                CHECK(std::fabs(eng_opt->Engine::default_dcut_min_slope() - 0.16) < 1e-9,
                      "Track1 base Engine::default_dcut_min_slope() must remain 0.16");
                CHECK(!eng_opt->Engine::default_solo_leviathan_dcut(),
                      "Track1 base Engine::default_solo_leviathan_dcut() must remain false");
                // metal_optimize=false rolls back to 0.16 / false.
                CHECK(std::fabs(eng_noopt->default_dcut_min_slope() - 0.16) < 1e-9,
                      "Track1 metal_optimize=false must fall back to 0.16");
                CHECK(!eng_noopt->default_solo_leviathan_dcut(),
                      "Track1 metal_optimize=false must fall back to false");
                // Unset stays false; explicit STRATA_POLY_LEVIATHAN_DCUT=1 still overrides; =0 keeps false.
                {
                    ScopedEnvVar env_unset("STRATA_POLY_LEVIATHAN_DCUT", nullptr);
                    CHECK(!leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                          "Track1 unset STRATA_POLY_LEVIATHAN_DCUT must evaluate false");
                }
                {
                    ScopedEnvVar env_on("STRATA_POLY_LEVIATHAN_DCUT", "1");
                    CHECK(leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                          "Track1 explicit STRATA_POLY_LEVIATHAN_DCUT=1 must still override");
                }
                {
                    ScopedEnvVar env_off("STRATA_POLY_LEVIATHAN_DCUT", "0");
                    CHECK(!leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                          "Track1 explicit STRATA_POLY_LEVIATHAN_DCUT=0 must stay false");
                }
                // STRATA_METAL_AUTOTUNE=0 rollback -> 0.16 / false.
                md::set_metal_autotune_override_for_test(0);
                CHECK(std::fabs(eng_opt->default_dcut_min_slope() - 0.16) < 1e-9,
                      "Track1 autotune=0 must roll back default_dcut_min_slope() to 0.16");
                CHECK(!eng_opt->default_solo_leviathan_dcut(),
                      "Track1 autotune=0 must roll back default_solo_leviathan_dcut() to false");
                {
                    ScopedEnvVar env_unset("STRATA_POLY_LEVIATHAN_DCUT", nullptr);
                    CHECK(!leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                          "Track1 autotune=0 must roll back leviathan_dcut_enabled to false");
                }
                // FORCE_M3=1 rollback -> 0.16 / false.
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(1);
                CHECK(std::fabs(eng_opt->default_dcut_min_slope() - 0.16) < 1e-9,
                      "Track1 FORCE_M3=1 must roll back default_dcut_min_slope() to 0.16");
                CHECK(!eng_opt->default_solo_leviathan_dcut(),
                      "Track1 FORCE_M3=1 must roll back default_solo_leviathan_dcut() to false");
            }
            // Non-verified / unmeasured tiers -> 0.16 / false even with autotune=1.
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            for (const auto& t_other : {max_36c, m5_16g, m4_16g}) {
                md::set_hw_topo_override_for_test(&t_other);
                CHECK(std::fabs(eng_opt->default_dcut_min_slope() - 0.16) < 1e-9,
                      "Track1 non-verified tier must stay at default_dcut_min_slope() == 0.16");
                CHECK(!eng_opt->default_solo_leviathan_dcut(),
                      "Track1 non-verified tier must stay at default_solo_leviathan_dcut() == false");
            }
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);

            // Track 2a: Q4_K_N16 prefill (n > 64 -> n=80) exercises down_n16 -> down_takes_half ->
            // swiglu_clamp_half(..., mqx_, ...) -> lin_half(down, h_, y, n, mqx_) vs baseline non-N16 Q4_K.
            MuseSpec sp2a;
            sp2a.n_layer = 2;
            sp2a.n_embd = 256;
            sp2a.n_ff = 512;
            sp2a.n_head = 32;
            sp2a.n_kv = 2;
            sp2a.head_dim = 128;
            sp2a.n_rot = 128;
            sp2a.n_vocab = 64;
            sp2a.window = 32;
            sp2a.swa_pattern = {1, 0};
            sp2a.q4_k_weights = true;
            const auto w2a = generate_muse_weights(sp2a, 2468u);
            const std::string gguf_2a = join_path(tmp, "muse_track2a_n16_prefill.gguf");
            write_muse_gguf(gguf_2a, w2a);

            std::vector<int32_t> p80(80);
            for (int i = 0; i < 80; ++i) p80[(size_t) i] = (i * 7 + 3) % sp2a.n_vocab;
            auto run_prefill80 = [&](int n16_ov) -> std::vector<float> {
                set_muse_planar_q4k_n16_for_test(n16_ov);
                Options o;
                o.model = gguf_2a;
                o.max_context = 128;
                o.prompt_batch = 96;
                o.window = 16;
                o.kv_format = KvFmt::kFp16;
                o.draft = false;
                auto e = Engine::open(o);
                e->read(p80.data(), 79);
                e->end_read();
                e->eval(&p80.back(), 1, true);
                return read_logits(*e);
            };
            const auto ref_p80 = run_prefill80(0);
            const auto got_p80 = run_prefill80(1);
            CHECK(ref_p80.size() == got_p80.size() && !ref_p80.empty(), "Track2a logit count mismatch");
            for (float v : got_p80) CHECK(std::isfinite(v), "Track2a produced non-finite logit");
            const float diff_2a = max_abs_diff_f32(got_p80, ref_p80);
            CHECK(diff_2a < 0.05f, "Track2a Q4_K_N16 prefill(n=80) swiglu_clamp_half logits diverged > 0.05");
            std::printf("  [Metal 7H Track1 dcut/leviathan tier matrix + Track2a Q4K_N16 prefill(80)] max_abs=%.5f PASS\n",
                        diff_2a);
        }

        // 7I. Apple9 M3 24 GiB Muse lossless defaults:
        //     auto-window cap 8 (explicit --window 16 / STRATA_AUTO_WINDOW=0 / rollback honored),
        //     default_solo_leviathan_dcut() strictly false (Check 5e; explicit STRATA_POLY_LEVIATHAN_DCUT=1 still works),
        //     default_dcut_min_slope() unchanged at 0.16,
        //     and 4 pure MSL-3 DF2 flags (df2_kv_fp16, df2_conv_vec, df2_topk_vec4, df2_select_fast)
        //     strictly scoped to apple9-m3-24g && is_muse_glimmer.
        {
            struct W2P1Guard {
                const bool prev_opt = strata::gpu::metal::optimize();
                ~W2P1Guard() {
                    strata::gpu::metal::set_optimize(prev_opt);
                    md::set_hw_topo_override_for_test(nullptr);
                    md::set_metal_autotune_override_for_test(-1);
                    md::set_metal_force_m3_override_for_test(-1);
                    md::set_metal_muse_glimmer_override_for_test(-1);
                    md::df2_kv_fp16_set_override(-1);
                    md::df2_conv_vec_set_override(-1);
                    md::df2_topk_vec4_set_override(-1);
                    md::df2_select_fast_set_override(-1);
                }
            } w2p1_guard;

            ScopedEnvVar env_auto_win_clr("STRATA_AUTO_WINDOW", nullptr);
            ScopedEnvVar env_dcut_clr("STRATA_POLY_LEVIATHAN_DCUT", nullptr);
            ScopedEnvVar env_kv16_clr("STRATA_POLY_DF2_KV_FP16", nullptr);
            ScopedEnvVar env_conv_clr("STRATA_METAL_DF2_CONV_VEC", nullptr);
            ScopedEnvVar env_sel_clr("STRATA_METAL_DF2_SELECT_FAST", nullptr);

            auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
                md::MetalHwTopo t{};
                t.is_apple10 = a10;
                t.is_apple11 = a11;
                t.gpu_gen = gen;
                t.gpu_cores = cores;
                t.host_ram_bytes = ram_gib << 30;
                return t;
            };
            const auto m3_10c_24g = make_topo(false, false, 15, 10,  24);
            const auto m3_8c_24g  = make_topo(false, false, 15,  8,  24);
            const auto m4_16g     = make_topo(false, false, 16, 10,  16);
            const auto m5_16g     = make_topo(true,  false, 17,  8,  16);
            const auto m4_24g     = make_topo(false, false, 16, 10,  24);
            const auto m4_pro_24g = make_topo(false, false, 16, 16,  24);
            const auto m5_24g     = make_topo(true,  false, 17, 10,  24);
            const auto pro_64g    = make_topo(true,  false, 17, 20,  64);
            const auto max_36c    = make_topo(true,  false, 17, 36, 128);
            const auto a11_256g   = make_topo(true,  true,  18, 64, 256);

            auto make_df2_opts = [&](int win, bool opt_on) {
                Options o;
                o.model = gguf;
                o.max_context = 96;
                o.prompt_batch = 32;
                o.kv_format = KvFmt::kFp16;
                o.draft = true;
                o.window = win;
                o.draft_model = df2_dir;
                o.metal_optimize = opt_on;
                return o;
            };

            auto expected_slot_ring_bytes = [](const DFlash2Drafter& d, bool fp16) -> size_t {
                const auto& c = d.config();
                return size_t(c.num_layers) * 2u * size_t(DFlash2Drafter::kRing) *
                       size_t(c.num_kv_heads) * size_t(c.head_dim) *
                       (fp16 ? sizeof(uint16_t) : sizeof(float)) +
                       size_t(DFlash2Drafter::kRing) * sizeof(int64_t);
            };

            // (a) Auto-window cap = 8 on apple9-m3-24g (8c & 10c), proving MetalMuseLoadGuard ordering
            //     before DFlash2Drafter::load() (FP16 KV ring active) and 1 draft round yields 7 drafts.
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(-1);
            for (const auto& t_m3 : {m3_8c_24g, m3_10c_24g}) {
                md::set_hw_topo_override_for_test(&t_m3);
                auto eng = Engine::open(make_df2_opts(/*win=*/0, /*opt_on=*/true));
                auto* mg = dynamic_cast<MuseGlimmer*>(eng.get());
                CHECK(mg != nullptr && mg->dflash2_drafter() != nullptr,
                      "M3-Muse apple9-m3-24g MuseGlimmer+DF2 open failed");
                CHECK(md::metal_muse_glimmer_active(),
                      "M3-Muse MetalMuseLoadGuard must keep metal_muse_glimmer_active() true");
                CHECK(eng->max_window() == 8,
                      "M3-Muse auto-window on apple9-m3-24g Muse must clamp to 8");
                CHECK(eng->draft_block_cap() == 8,
                      "M3-Muse draft_block_cap() on apple9-m3-24g Muse must be 8");
                CHECK(mg->dflash2_drafter()->max_drafts() == 7,
                      "M3-Muse DFlash2 max_drafts() on apple9-m3-24g auto-window must be 7");
                CHECK(mg->dflash2_drafter()->slot_ring_bytes() ==
                          expected_slot_ring_bytes(*mg->dflash2_drafter(), /*fp16=*/true),
                      "M3-Muse DFlash2::load() on apple9-m3-24g Muse must see df2_kv_fp16=true (FP16 KV ring)");

                // Verify live draft round produces 7 drafts (window=8).
                read_chunked(*eng, prompt.data(), (int) prompt.size() - 1);
                eng->end_read();
                eng->eval(&prompt.back(), 1, true);
                const int32_t cur = argmax_of(read_logits(*eng));
                float p0 = 0.0f;
                (void) eng->draft(cur, 0, &p0);
                CHECK(eng->block_drafts() == 7,
                      "M3-Muse live draft round on apple9-m3-24g auto-window must emit 7 drafts");
            }

            // (b) Explicit --window 16, STRATA_AUTO_WINDOW=0, STRATA_METAL_AUTOTUNE=0, and metal_optimize=false
            //     must NOT clamp to 8.
            md::set_hw_topo_override_for_test(&m3_10c_24g);
            {
                auto eng_w16 = Engine::open(make_df2_opts(/*win=*/16, /*opt_on=*/true));
                auto* mg_w16 = dynamic_cast<MuseGlimmer*>(eng_w16.get());
                CHECK(mg_w16 != nullptr && mg_w16->dflash2_drafter() != nullptr, "M3-Muse explicit --window 16 open");
                CHECK(eng_w16->max_window() == 16 && mg_w16->dflash2_drafter()->max_drafts() == 15,
                      "M3-Muse explicit --window 16 must NOT be clamped to 8");
            }
            {
                ScopedEnvVar env_aw_off("STRATA_AUTO_WINDOW", "0");
                auto eng_aw0 = Engine::open(make_df2_opts(/*win=*/0, /*opt_on=*/true));
                auto* mg_aw0 = dynamic_cast<MuseGlimmer*>(eng_aw0.get());
                CHECK(mg_aw0 != nullptr && mg_aw0->dflash2_drafter() != nullptr, "M3-Muse STRATA_AUTO_WINDOW=0 open");
                CHECK(eng_aw0->max_window() == 16 && mg_aw0->dflash2_drafter()->max_drafts() == 15,
                      "M3-Muse STRATA_AUTO_WINDOW=0 must bypass auto-window cap 8");
            }
            {
                md::set_metal_autotune_override_for_test(0);
                auto eng_at0 = Engine::open(make_df2_opts(/*win=*/0, /*opt_on=*/true));
                auto* mg_at0 = dynamic_cast<MuseGlimmer*>(eng_at0.get());
                CHECK(mg_at0 != nullptr && mg_at0->dflash2_drafter() != nullptr, "M3-Muse autotune=0 open");
                CHECK(eng_at0->max_window() == 16 && mg_at0->dflash2_drafter()->max_drafts() == 15,
                      "M3-Muse STRATA_METAL_AUTOTUNE=0 must roll back auto-window cap to 16");
                CHECK(mg_at0->dflash2_drafter()->slot_ring_bytes() ==
                          expected_slot_ring_bytes(*mg_at0->dflash2_drafter(), /*fp16=*/false),
                      "M3-Muse STRATA_METAL_AUTOTUNE=0 must roll back DFlash2 KV ring to FP32");
                md::set_metal_autotune_override_for_test(1);
            }
            {
                auto eng_noopt = Engine::open(make_df2_opts(/*win=*/0, /*opt_on=*/false));
                auto* mg_noopt = dynamic_cast<MuseGlimmer*>(eng_noopt.get());
                CHECK(mg_noopt != nullptr && mg_noopt->dflash2_drafter() != nullptr, "M3-Muse metal_optimize=false open");
                CHECK(eng_noopt->max_window() == 16 && mg_noopt->dflash2_drafter()->max_drafts() == 15,
                      "M3-Muse metal_optimize=false must bypass auto-window cap 8");
            }

            // (c) Leak seals on non-M3 tiers: auto-window stays 16 (and non-highram tiers keep FP32 DF2 KV ring).
            for (const auto& t_leak : {m4_16g, m5_16g, m4_24g, pro_64g}) {
                md::set_hw_topo_override_for_test(&t_leak);
                auto eng_l = Engine::open(make_df2_opts(/*win=*/0, /*opt_on=*/true));
                auto* mg_l = dynamic_cast<MuseGlimmer*>(eng_l.get());
                CHECK(mg_l != nullptr && mg_l->dflash2_drafter() != nullptr, "M3-Muse leak-seal open");
                CHECK(eng_l->max_window() == 16 && mg_l->dflash2_drafter()->max_drafts() == 15,
                      "M3-Muse non-M3 tier auto-window must remain uncapped at 16");
                const bool expect_fp16 = md::is_apple10_pro_64g_tier(t_leak);
                CHECK(mg_l->dflash2_drafter()->slot_ring_bytes() ==
                          expected_slot_ring_bytes(*mg_l->dflash2_drafter(), expect_fp16),
                      "M3-Muse non-M3 tier DF2 KV ring precision must remain byte-identical");
            }

            // (d) default_solo_leviathan_dcut() strictly false (Check 5e) + unchanged default_dcut_min_slope()
            //     + 4 pure MSL-3 DF2 flags on apple9-m3-24g.
            Options o_opt;
            o_opt.model = gguf;
            o_opt.max_context = 96;
            o_opt.prompt_batch = 32;
            o_opt.kv_format = KvFmt::kFp16;
            o_opt.draft = false;
            o_opt.window = 1;
            o_opt.metal_optimize = true;
            auto eng_opt = Engine::open(o_opt);

            Options o_noopt = o_opt;
            o_noopt.metal_optimize = false;
            auto eng_noopt = Engine::open(o_noopt);

            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(-1);
            for (const auto& t_m3 : {m3_8c_24g, m3_10c_24g}) {
                md::set_hw_topo_override_for_test(&t_m3);
                CHECK(!eng_opt->default_solo_leviathan_dcut(),
                      "M3-Muse apple9-m3-24g must keep default_solo_leviathan_dcut() == false");
                CHECK(std::fabs(eng_opt->default_dcut_min_slope() - 0.16) < 1e-9,
                      "M3-Muse apple9-m3-24g must keep default_dcut_min_slope() == 0.16");
                CHECK(!eng_opt->Engine::default_solo_leviathan_dcut(),
                      "M3-Muse base Engine::default_solo_leviathan_dcut() must stay false");
                CHECK(!eng_noopt->default_solo_leviathan_dcut(),
                      "M3-Muse metal_optimize=false must keep default_solo_leviathan_dcut() false");
                CHECK(!leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                      "M3-Muse unset STRATA_POLY_LEVIATHAN_DCUT must evaluate false on apple9-m3-24g");
                {
                    ScopedEnvVar env_dcut_on("STRATA_POLY_LEVIATHAN_DCUT", "1");
                    CHECK(leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                          "M3-Muse explicit STRATA_POLY_LEVIATHAN_DCUT=1 opt-in must still override");
                }
                {
                    ScopedEnvVar env_dcut_off("STRATA_POLY_LEVIATHAN_DCUT", "0");
                    CHECK(!leviathan_dcut_enabled(eng_opt->default_solo_leviathan_dcut()),
                          "M3-Muse explicit STRATA_POLY_LEVIATHAN_DCUT=0 must stay false");
                }

                // 4 pure MSL-3 DF2 flags ON for apple9-m3-24g && is_muse_glimmer.
                CHECK(md::df2_kv_fp16_enabled(), "M3-Muse df2_kv_fp16 must be ON on apple9-m3-24g Muse");
                CHECK(md::df2_conv_vec_enabled(), "M3-Muse df2_conv_vec must be ON on apple9-m3-24g Muse");
                CHECK(md::df2_topk_vec4_enabled(), "M3-Muse df2_topk_vec4 must be ON on apple9-m3-24g Muse");
                CHECK(md::df2_select_fast_enabled(), "M3-Muse df2_select_fast must be ON on apple9-m3-24g Muse");

                // STRATA_METAL_FORCE_M3=1 keeps all 5 pure MSL-3 defaults ON on apple9-m3-24g.
                md::set_metal_force_m3_override_for_test(1);
                {
                    const auto td_fm3 = md::metal_tier_defaults_now();
                    CHECK(td_fm3.muse_auto_window_cap == 8, "M3-Muse FORCE_M3=1 must keep muse_auto_window_cap=8");
                    CHECK(!eng_opt->default_solo_leviathan_dcut(),
                          "M3-Muse FORCE_M3=1 must keep default_solo_leviathan_dcut() false");
                    CHECK(md::df2_kv_fp16_enabled(), "M3-Muse FORCE_M3=1 must keep df2_kv_fp16 ON");
                    CHECK(md::df2_conv_vec_enabled(), "M3-Muse FORCE_M3=1 must keep df2_conv_vec ON");
                    CHECK(md::df2_topk_vec4_enabled(), "M3-Muse FORCE_M3=1 must keep df2_topk_vec4 ON");
                    CHECK(md::df2_select_fast_enabled(), "M3-Muse FORCE_M3=1 must keep df2_select_fast ON");
                }
                md::set_metal_force_m3_override_for_test(0);

                // !is_muse_glimmer (non-Muse models on apple9-m3-24g): all 4 DF2 flags & auto-window cap OFF.
                md::set_metal_muse_glimmer_override_for_test(0);
                CHECK(md::metal_tier_defaults_now().muse_auto_window_cap == 0,
                      "M3-Muse !is_muse_glimmer must keep muse_auto_window_cap == 0");
                CHECK(!md::df2_kv_fp16_enabled(), "M3-Muse !is_muse_glimmer must keep df2_kv_fp16 OFF");
                CHECK(!md::df2_conv_vec_enabled(), "M3-Muse !is_muse_glimmer must keep df2_conv_vec OFF");
                CHECK(!md::df2_topk_vec4_enabled(), "M3-Muse !is_muse_glimmer must keep df2_topk_vec4 OFF");
                CHECK(!md::df2_select_fast_enabled(), "M3-Muse !is_muse_glimmer must keep df2_select_fast OFF");
                md::set_metal_muse_glimmer_override_for_test(-1);

                // STRATA_METAL_AUTOTUNE=0 rollback -> all 4 DF2 flags & auto-window cap OFF.
                md::set_metal_autotune_override_for_test(0);
                CHECK(md::metal_tier_defaults_now().muse_auto_window_cap == 0,
                      "M3-Muse autotune=0 must roll back muse_auto_window_cap to 0");
                CHECK(!md::df2_kv_fp16_enabled(), "M3-Muse autotune=0 must roll back df2_kv_fp16");
                CHECK(!md::df2_conv_vec_enabled(), "M3-Muse autotune=0 must roll back df2_conv_vec");
                CHECK(!md::df2_topk_vec4_enabled(), "M3-Muse autotune=0 must roll back df2_topk_vec4");
                CHECK(!md::df2_select_fast_enabled(), "M3-Muse autotune=0 must roll back df2_select_fast");
                md::set_metal_autotune_override_for_test(1);

                // Explicit =0 overrides disable each of the 4 DF2 flags cleanly.
                {
                    ScopedEnvVar e1("STRATA_POLY_DF2_KV_FP16", "0");
                    ScopedEnvVar e2("STRATA_METAL_DF2_CONV_VEC", "0");
                    ScopedEnvVar e3("STRATA_METAL_DF2_SELECT_FAST", "0");
                    md::df2_topk_vec4_set_override(0);
                    CHECK(!md::df2_kv_fp16_enabled(), "M3-Muse explicit STRATA_POLY_DF2_KV_FP16=0 must disable");
                    CHECK(!md::df2_conv_vec_enabled(), "M3-Muse explicit STRATA_METAL_DF2_CONV_VEC=0 must disable");
                    CHECK(!md::df2_topk_vec4_enabled(), "M3-Muse explicit df2_topk_vec4=0 must disable");
                    CHECK(!md::df2_select_fast_enabled(), "M3-Muse explicit STRATA_METAL_DF2_SELECT_FAST=0 must disable");
                    md::df2_topk_vec4_set_override(-1);
                }
            }

            // Unmeasured / non-M3 streaming tiers keep dcut false, slope 0.16, and all 4 DF2 flags OFF.
            for (const auto& t_other : {m4_16g, m5_16g, m4_24g, m4_pro_24g, m5_24g, max_36c, a11_256g}) {
                md::set_hw_topo_override_for_test(&t_other);
                CHECK(!eng_opt->default_solo_leviathan_dcut(),
                      "M3-Muse non-M3/unmeasured tier must keep default_solo_leviathan_dcut() false");
                CHECK(std::fabs(eng_opt->default_dcut_min_slope() - 0.16) < 1e-9,
                      "M3-Muse non-M3/unmeasured tier must keep default_dcut_min_slope() == 0.16");
                if (!md::is_apple10_highram_base_tier(t_other)) {
                    CHECK(!md::df2_kv_fp16_enabled(), "M3-Muse non-M3 tier must keep df2_kv_fp16 OFF");
                    CHECK(!md::df2_conv_vec_enabled(), "M3-Muse non-M3 tier must keep df2_conv_vec OFF");
                    CHECK(!md::df2_topk_vec4_enabled(), "M3-Muse non-M3 tier must keep df2_topk_vec4 OFF");
                    CHECK(!md::df2_select_fast_enabled(), "M3-Muse non-M3 tier must keep df2_select_fast OFF");
                }
            }

            // (e) Telemetry accuracy + FORCE_M3=1 E2E open on apple9-m3-24g:
            //     verify active defaults log line emits muse_auto_window=8 only when clamped,
            //     emits all 4 pure MSL-3 DF2 flags when DF2 is loaded, and omits muse_auto_window=
            //     under explicit --window 16 or --no-draft.
            {
                const std::string log_path = join_path(tmp, "m3_muse_active_defaults_stderr.log");
                auto capture_open_stderr = [&](const Options& opts) -> std::string {
                    std::fflush(stderr);
                    const int saved_fd = ::dup(STDERR_FILENO);
                    CHECK(saved_fd >= 0, "dup(STDERR_FILENO) failed");
                    const int out_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
                    CHECK(out_fd >= 0, "open stderr capture log failed");
                    struct FdGuard {
                        int saved;
                        int out;
                        ~FdGuard() {
                            std::fflush(stderr);
                            if (saved >= 0) {
                                ::dup2(saved, STDERR_FILENO);
                                ::close(saved);
                            }
                            if (out >= 0) ::close(out);
                        }
                    } fd_guard{saved_fd, out_fd};
                    CHECK(::dup2(out_fd, STDERR_FILENO) >= 0, "dup2 stderr capture failed");
                    auto e = Engine::open(opts);
                    CHECK(e != nullptr, "stderr capture Engine::open failed");
                    std::fflush(stderr);
                    ::dup2(saved_fd, STDERR_FILENO);
                    ::close(saved_fd);
                    fd_guard.saved = -1;
                    ::close(out_fd);
                    fd_guard.out = -1;
                    std::ifstream ifs(log_path);
                    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                };
                auto extract_active_defaults = [](const std::string& log) -> std::string {
                    const std::string tag = "MuseGlimmer active defaults: [";
                    const size_t p = log.rfind(tag);
                    if (p == std::string::npos) return {};
                    const size_t q = log.find(']', p + tag.size());
                    if (q == std::string::npos) return {};
                    return log.substr(p + tag.size(), q - (p + tag.size()));
                };

                md::set_hw_topo_override_for_test(&m3_10c_24g);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_muse_glimmer_override_for_test(-1);

                // FORCE_M3=1 + auto window=0 + DF2: auto-window still clamps to 8 and logs all 5 defaults.
                md::set_metal_force_m3_override_for_test(1);
                {
                    const std::string ad = extract_active_defaults(capture_open_stderr(make_df2_opts(/*win=*/0, true)));
                    CHECK(ad.find("muse_auto_window=8") != std::string::npos,
                          "M3-Muse FORCE_M3=1 auto-window=0 must clamp and emit muse_auto_window=8");
                    CHECK(ad.find("df2_kv_fp16") != std::string::npos &&
                          ad.find("df2_conv_vec") != std::string::npos &&
                          ad.find("df2_topk_vec4") != std::string::npos &&
                          ad.find("df2_select_fast") != std::string::npos,
                          "M3-Muse FORCE_M3=1 DF2 open must emit all 4 pure MSL-3 DF2 flags");
                    CHECK(ad.find("muse_leviathan_dcut") == std::string::npos,
                          "M3-Muse active defaults must never emit muse_leviathan_dcut");
                }
                md::set_metal_force_m3_override_for_test(0);

                // Explicit --window 16: must NOT emit muse_auto_window= (not clamped).
                {
                    const std::string ad = extract_active_defaults(capture_open_stderr(make_df2_opts(/*win=*/16, true)));
                    CHECK(ad.find("muse_auto_window=") == std::string::npos,
                          "M3-Muse explicit --window 16 must NOT emit muse_auto_window=");
                }

                // --no-draft (df2_ == nullptr): must NOT emit muse_auto_window=.
                {
                    const std::string ad = extract_active_defaults(capture_open_stderr(o_opt));
                    CHECK(ad.find("muse_auto_window=") == std::string::npos,
                          "M3-Muse --no-draft must NOT emit muse_auto_window=");
                }
            }

            std::printf("  [Metal 7I apple9-m3-24g Muse auto-window=8, 4x DF2 flags, dcut=false & seals] PASS\n");
        }
    }
#else
    std::printf("[Metal W1/W2/W3] SKIP (non-Metal build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_metal_w1_test", test_metal_w1_w2_w3);
}
