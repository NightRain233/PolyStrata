// src/poly/muse_glimmer_wave2_t12_test.cpp - Wave 2 Track 1 (DF2 co-read & mid-read ring cache)
// and Wave 2 Track 2 (R=256 Cascade Attention & CUDA Batch DF2 step_windows m=16/W=15).
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#include "strata/quant/fp16.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "cuda_hw_topo.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_d128.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kv_nvfp4.hpp"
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

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
void test_wave2_track1_df2_coread_and_mid_read_cache(const std::string& tmp) {
    std::printf("[Wave2-Track1] CUDA mid-read on_state_saved ring cache + co-read DF2 taps (unpacked & layer_head_pack) + abort recovery...\n");

    struct Track1Guards {
        ~Track1Guards() {
            MuseGlimmer::set_cuda_batch_df2_for_test(-1);
            MuseGlimmer::set_pack_prefill_for_test(-1);
        }
    } guards;
    MuseGlimmer::set_cuda_batch_df2_for_test(1);

    constexpr int H = 512;
    constexpr int V = 512;
    constexpr int B = 16;
    const std::vector<int> taps = {0, 1};
    const std::string df_dir = join_path(tmp, "wave2_track1_df2_b16");
    build_synthetic_df2_dir(df_dir, H, V, B, taps, 9501u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                            /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = H;
    sp.n_ff = 1024;
    sp.n_head = 4;
    sp.n_kv = 2;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = V;
    sp.window = 16;
    sp.swa_pattern = {1, 0};  // 1 SWA + 1 Global
    sp.q8_weights = false;    // F32 weights keep m=16 vs packed pk.m=64 GEMMs numerically aligned (<= 1e-4)
    const MuseWeights w_f32 = generate_muse_weights(sp, 9511u);
    const std::string gguf_f32 = join_path(tmp, "muse_wave2_track1_f32.gguf");
    write_muse_gguf(gguf_f32, w_f32);

    Options o_batch;
    o_batch.model = gguf_f32;
    o_batch.max_context = 512;
    o_batch.prompt_batch = 64;
    o_batch.batch = 10;  // supports C<=8 co-read tapping AND C=10 (>max_c=8) 0-byte skip test
    o_batch.kv_format = KvFmt::kFp16;
    o_batch.draft = true;
    o_batch.window = 16;
    o_batch.draft_model = df_dir;
    o_batch.graphs = false;

    auto e_batch = Engine::open(o_batch);
    CHECK(e_batch->supports_batch_df2(), "Track1 supports_batch_df2() must be true");
    CHECK(e_batch->co_reads(), "Track1 co_reads() must be true (read_rows_ > rows_)");

    Options o_ref = o_batch;
    o_ref.batch = 0;
    auto e_ref = Engine::open(o_ref);

    // Deterministic 40-token shared prefix (>= 32 threshold for DF2 ring host cache) + 20-token prewarm tail.
    std::vector<int32_t> prewarm_prompt(60);
    for (size_t i = 0; i < prewarm_prompt.size(); ++i) {
        prewarm_prompt[i] = (int32_t) ((i * 17 + 7) % (V - 2) + 1);
    }
    const std::vector<int32_t> shared_pfx(prewarm_prompt.begin(), prewarm_prompt.begin() + 40);

    // Track1-1: Fast-path CUDA Engine::read() mid-read mark -> on_state_saved() -> load_state() DF2 ring cache hit.
    const size_t sb = e_batch->state_bytes();
    const size_t rb = e_batch->row_bytes();
    CHECK(sb > 0 && rb > 0, "Track1-1 state_bytes() and row_bytes() must be > 0");
    std::vector<uint8_t> mark_snap(sb, 0);
    std::vector<uint8_t> pfx_rows((size_t) 40 * rb, 0);
    {
        e_batch->bind(0);
        e_batch->reset();
        e_batch->set_prompt_end_hint(64);  // defer ring upload so on_state_saved() must flush dirty ring cleanly
        Engine::Mark mark{40, mark_snap.data()};
        CHECK(e_batch->read(prewarm_prompt.data(), (int) prewarm_prompt.size(), &mark, 1),
              "Track1-1 fast-path Engine::read() with mid-read mark failed");
        e_batch->end_read();
        e_batch->save_rows(0, 40, pfx_rows.data());

        // Restore seq 2 from the mid-read checkpoint at pos=40 (with Global KV rows + SWA state).
        e_batch->bind(2);
        e_batch->reset();
        CHECK(!e_batch->batch_df2_slot_ready(2), "Track1-1 reset slot 2 must not be ready");
        e_batch->load_rows(pfx_rows.data(), 0, 40, 0, 40);
        e_batch->load_state(mark_snap.data(), 40);
        CHECK(e_batch->batch_df2_slot_ready(2),
              "Track1-1 load_state() must hit mid-read on_state_saved() DF2 ring cache on CUDA");

        // Compare slot 2 drafts at pos=40 against a clean solo reference that ran ONLY shared_pfx[0..40).
        e_ref->bind(0);
        e_ref->reset();
        CHECK(e_ref->read(shared_pfx.data(), (int) shared_pfx.size()), "Track1-1 ref prefix read failed");
        e_ref->end_read();

        const int32_t anc_pfx = 73;
        float ref_p0 = 0.0f;
        const int32_t ref_d0 = e_ref->draft(anc_pfx, 0, &ref_p0);
        int32_t ref_tok[7] = {ref_d0};
        float ref_prob[7] = {ref_p0};
        for (int j = 1; j < 7; ++j) {
            ref_tok[j] = e_ref->block_token(j);
            ref_prob[j] = e_ref->block_prob(j);
        }

        const int s2[1] = {2};
        const int32_t a2[1] = {anc_pfx};
        int32_t d2[7] = {};
        float p2[7] = {};
        int c2[1] = {};
        CHECK(e_batch->draft_batch_blocks(s2, a2, 1, d2, p2, 7, c2), "Track1-1 draft_batch_blocks(2) failed");
        CHECK(c2[0] == 7, "Track1-1 expected 7 drafts");
        float worst_p = 0.0f;
        for (int j = 0; j < 7; ++j) {
            worst_p = std::max(worst_p, std::fabs(p2[j] - ref_prob[j]));
            CHECK(d2[j] == ref_tok[j] && std::fabs(p2[j] - ref_prob[j]) <= 1e-4f,
                  "Track1-1 mid-read cached DF2 ring diverged from clean prefix-only reference");
        }
        std::printf("  [Track1-1 mid-read on_state_saved -> on_state_loaded DF2 ring cache hit] max_prob_diff=%.3e PASS\n",
                    worst_p);
    }

    // Track1-2: Co-read DF2 tapping (BOTH unpacked pack_prefill=0 AND packed layer_head_pack pack_prefill=1)
    // preserves the 40-token prefix ring restored from Track1-1, appends unique suffixes (both single-pack 4x12=48
    // and multi-pack 4x24=96 -> two 2x24=48 packs, staying < kStageRows=64 so F32 lin() stays off TF32 cublasSgemm),
    // and matches sequential solo draft probs within <= 1e-4.
    auto make_suffix = [&](int seed_idx, int len) {
        std::vector<int32_t> s((size_t) len);
        for (int i = 0; i < len; ++i) s[(size_t) i] = (int32_t) ((i * (13 + seed_idx * 4) + seed_idx * 37 + 11) % (V - 2) + 1);
        return s;
    };

    for (int pack_mode : {0, 1}) {
        MuseGlimmer::set_pack_prefill_for_test(pack_mode);
        for (int sfx_len : {12, 24}) {
            std::vector<std::vector<int32_t>> sfx(4);
            for (int i = 0; i < 4; ++i) sfx[(size_t) i] = make_suffix(i + pack_mode * 5 + sfx_len, sfx_len);

            // Restore seq 0..3 from the Track1-1 mid-read prefix checkpoint at pos=40 (mix load_state + copy_seq_many).
            for (int s : {0, 1}) {
                e_batch->bind(s);
                e_batch->reset();
                e_batch->load_rows(pfx_rows.data(), 0, 40, 0, 40);
                e_batch->load_state(mark_snap.data(), 40);
                CHECK(e_batch->batch_df2_slot_ready(s), "Track1-2 restored prefix slot must be ready");
            }
            e_batch->copy_seq_many(1, {2, 3});
            for (int s : {2, 3}) {
                CHECK(e_batch->batch_df2_slot_ready(s), "Track1-2 cloned prefix slot must be ready");
            }

            const Engine::CoRead co3[3] = {
                {1, sfx[1].data(), sfx_len, 40},
                {2, sfx[2].data(), sfx_len, 40},
                {3, sfx[3].data(), sfx_len, 40},
            };
            e_batch->bind(0);
            CHECK(e_batch->read(sfx[0].data(), sfx_len, nullptr, 0, nullptr, co3, 3),
                  "Track1-2 co-read failed");

            // All 4 slots must immediately report ready (even while deferred upload is pending).
            for (int s = 0; s < 4; ++s) {
                CHECK(e_batch->batch_df2_slot_ready(s),
                      "Track1-2 co-read slot must report batch_df2_slot_ready immediately");
            }

            const int seqs4[4] = {0, 1, 2, 3};
            const int32_t anc4[4] = {101, 137, 179, 227};
            int32_t dr4[4 * 7] = {};
            float pr4[4 * 7] = {};
            int cnt4[4] = {};
            CHECK(e_batch->draft_batch_blocks(seqs4, anc4, 4, dr4, pr4, 7, cnt4),
                  "Track1-2 draft_batch_blocks after co-read failed");

            const float ptol = pack_mode ? 5e-3f : 1e-4f;
            float worst_prob = 0.0f;
            for (int i = 0; i < 4; ++i) {
                CHECK(cnt4[i] == 7, "Track1-2 expected 7 drafted tokens");
                e_ref->bind(0);
                e_ref->reset();
                CHECK(e_ref->read(shared_pfx.data(), (int) shared_pfx.size()), "Track1-2 ref pfx read failed");
                CHECK(e_ref->read(sfx[(size_t) i].data(), (int) sfx[(size_t) i].size()), "Track1-2 ref sfx read failed");
                e_ref->end_read();

                float rp0 = 0.0f;
                const int32_t rd0 = e_ref->draft(anc4[i], 0, &rp0);
                const float d0 = std::fabs(pr4[i * 7 + 0] - rp0);
                if (dr4[i * 7 + 0] != rd0 || d0 > ptol) {
                    std::fprintf(stderr,
                                 "Track1-2 mismatch pack=%d sfx_len=%d seq=%d j=0 got=(%d, %.6f) ref=(%d, %.6f) diff=%.3e\n",
                                 pack_mode, sfx_len, i, dr4[i * 7 + 0], pr4[i * 7 + 0], rd0, rp0, d0);
                }
                CHECK(dr4[i * 7 + 0] == rd0, "Track1-2 draft token 0 mismatch vs sequential solo reference");
                worst_prob = std::max(worst_prob, d0);
                CHECK(d0 <= ptol, "Track1-2 draft prob 0 diverged beyond tolerance from sequential solo reference");
                for (int j = 1; j < 7; ++j) {
                    const int32_t rdj = e_ref->block_token(j);
                    const float rpj = e_ref->block_prob(j);
                    const float dj = std::fabs(pr4[i * 7 + j] - rpj);
                    if (dr4[i * 7 + j] != rdj || dj > ptol) {
                        std::fprintf(stderr,
                                     "Track1-2 mismatch pack=%d sfx_len=%d seq=%d j=%d got=(%d, %.6f) ref=(%d, %.6f) diff=%.3e\n",
                                     pack_mode, sfx_len, i, j, dr4[i * 7 + j], pr4[i * 7 + j], rdj, rpj, dj);
                    }
                    worst_prob = std::max(worst_prob, dj);
                    CHECK(dr4[i * 7 + j] == rdj && dj <= ptol,
                          "Track1-2 draft token/prob diverged from sequential solo reference");
                }
            }
            std::printf("  [Track1-2 co-read DF2 parity pack=%d sfx_len=%d] max_prob_diff=%.3e PASS\n",
                        pack_mode, sfx_len, worst_prob);
        }
    }

    // Track1-2b: 2-piece chunked co-read + lead_n == 0 co-read parity vs sequential solo reference.
    {
        MuseGlimmer::set_pack_prefill_for_test(1);
        const auto s0a = make_suffix(21, 10);
        const auto s0b = make_suffix(22, 10);
        const auto s1a = make_suffix(23, 10);
        const auto s1b = make_suffix(24, 10);
        const auto s2a = make_suffix(25, 10);
        const auto s2b = make_suffix(26, 10);

        e_batch->bind(0);
        e_batch->reset();
        e_batch->load_rows(pfx_rows.data(), 0, 40, 0, 40);
        e_batch->load_state(mark_snap.data(), 40);
        e_batch->copy_seq_many(0, {1, 2});

        // Piece 1: lead + co={1, 2}
        const Engine::CoRead co_p1[2] = {{1, s1a.data(), 10, 40}, {2, s2a.data(), 10, 40}};
        e_batch->bind(0);
        CHECK(e_batch->read(s0a.data(), 10, nullptr, 0, nullptr, co_p1, 2), "Track1-2b piece 1 failed");
        // Piece 2: lead_n == 0, co={1, 2} (tests deferred flush in on_co_read_begin + lead_n==0 preservation)
        const Engine::CoRead co_p2[2] = {{1, s1b.data(), 10, 50}, {2, s2b.data(), 10, 50}};
        e_batch->bind(0);
        CHECK(e_batch->read(s0b.data(), 0, nullptr, 0, nullptr, co_p2, 2), "Track1-2b piece 2 (lead_n=0) failed");

        const int seqs3[3] = {0, 1, 2};
        const int32_t anc3[3] = {31, 47, 83};
        int32_t dr3[3 * 7] = {};
        float pr3[3 * 7] = {};
        int cnt3[3] = {};
        CHECK(e_batch->draft_batch_blocks(seqs3, anc3, 3, dr3, pr3, 7, cnt3), "Track1-2b draft failed");

        float worst_p = 0.0f;
        for (int i = 0; i < 3; ++i) {
            e_ref->bind(0);
            e_ref->reset();
            CHECK(e_ref->read(shared_pfx.data(), (int) shared_pfx.size()), "Track1-2b ref pfx read failed");
            if (i == 0) {
                CHECK(e_ref->read(s0a.data(), (int) s0a.size()), "Track1-2b ref s0a failed");
            } else if (i == 1) {
                CHECK(e_ref->read(s1a.data(), (int) s1a.size()), "Track1-2b ref s1a failed");
                CHECK(e_ref->read(s1b.data(), (int) s1b.size()), "Track1-2b ref s1b failed");
            } else {
                CHECK(e_ref->read(s2a.data(), (int) s2a.size()), "Track1-2b ref s2a failed");
                CHECK(e_ref->read(s2b.data(), (int) s2b.size()), "Track1-2b ref s2b failed");
            }
            e_ref->end_read();
            float rp0 = 0.0f;
            const int32_t rd0 = e_ref->draft(anc3[i], 0, &rp0);
            worst_p = std::max(worst_p, std::fabs(pr3[i * 7 + 0] - rp0));
            CHECK(dr3[i * 7 + 0] == rd0 && std::fabs(pr3[i * 7 + 0] - rp0) <= 5e-3f,
                  "Track1-2b chunked/lead_n=0 draft 0 diverged");
            for (int j = 1; j < 7; ++j) {
                worst_p = std::max(worst_p, std::fabs(pr3[i * 7 + j] - e_ref->block_prob(j)));
                CHECK(dr3[i * 7 + j] == e_ref->block_token(j) &&
                          std::fabs(pr3[i * 7 + j] - e_ref->block_prob(j)) <= 5e-3f,
                      "Track1-2b chunked/lead_n=0 draft diverged");
            }
        }
        std::printf("  [Track1-2b 2-piece chunked + lead_n=0 co-read DF2 parity] max_prob_diff=%.3e PASS\n", worst_p);
    }

    // Track1-2c: Production Q8_0 weights + --kv q8_0 packed layer_head_pack co-read parity (matches sm121 runtime).
    {
        MuseGlimmer::set_pack_prefill_for_test(1);
        MuseSpec sp_q8 = sp;
        sp_q8.q8_weights = true;
        const MuseWeights w_q8 = generate_muse_weights(sp_q8, 9521u);
        const std::string gguf_q8 = join_path(tmp, "muse_wave2_track1_q8.gguf");
        write_muse_gguf(gguf_q8, w_q8);

        Options o_q8 = o_batch;
        o_q8.model = gguf_q8;
        o_q8.kv_format = KvFmt::kQ8_0;
        auto e_q8 = Engine::open(o_q8);

        Options o_q8_ref = o_q8;
        o_q8_ref.batch = 0;
        auto e_q8_ref = Engine::open(o_q8_ref);

        const size_t sb_q8 = e_q8->state_bytes();
        const size_t rb_q8 = e_q8->row_bytes();
        std::vector<uint8_t> snap_q8(sb_q8, 0);
        std::vector<uint8_t> rows_q8((size_t) 40 * rb_q8, 0);
        e_q8->bind(0);
        e_q8->reset();
        Engine::Mark mk_q8{40, snap_q8.data()};
        CHECK(e_q8->read(prewarm_prompt.data(), (int) prewarm_prompt.size(), &mk_q8, 1),
              "Track1-2c Q8 mid-read failed");
        e_q8->end_read();
        e_q8->save_rows(0, 40, rows_q8.data());

        e_q8->bind(0);
        e_q8->reset();
        e_q8->load_rows(rows_q8.data(), 0, 40, 0, 40);
        e_q8->load_state(snap_q8.data(), 40);
        e_q8->copy_seq_many(0, {1, 2, 3});
        const auto q_s0 = make_suffix(50, 16);
        const auto q_s1 = make_suffix(51, 16);
        const auto q_s2 = make_suffix(52, 16);
        const auto q_s3 = make_suffix(53, 16);
        const Engine::CoRead co_q8[3] = {{1, q_s1.data(), 16, 40}, {2, q_s2.data(), 16, 40}, {3, q_s3.data(), 16, 40}};
        e_q8->bind(0);
        CHECK(e_q8->read(q_s0.data(), 16, nullptr, 0, nullptr, co_q8, 3), "Track1-2c Q8 co-read failed");

        const int seqs4[4] = {0, 1, 2, 3};
        const int32_t anc4[4] = {101, 137, 179, 227};
        int32_t dr4[4 * 7] = {};
        float pr4[4 * 7] = {};
        int cnt4[4] = {};
        CHECK(e_q8->draft_batch_blocks(seqs4, anc4, 4, dr4, pr4, 7, cnt4), "Track1-2c Q8 draft failed");

        const std::vector<int32_t>* qs[4] = {&q_s0, &q_s1, &q_s2, &q_s3};
        float worst_q8 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            e_q8_ref->bind(0);
            e_q8_ref->reset();
            CHECK(e_q8_ref->read(shared_pfx.data(), (int) shared_pfx.size()), "Track1-2c Q8 ref pfx failed");
            CHECK(e_q8_ref->read(qs[i]->data(), (int) qs[i]->size()), "Track1-2c Q8 ref sfx failed");
            e_q8_ref->end_read();
            float rp0 = 0.0f;
            const int32_t rd0 = e_q8_ref->draft(anc4[i], 0, &rp0);
            worst_q8 = std::max(worst_q8, std::fabs(pr4[i * 7 + 0] - rp0));
            CHECK(dr4[i * 7 + 0] == rd0 && std::fabs(pr4[i * 7 + 0] - rp0) <= 1e-2f,
                  "Track1-2c Q8 packed co-read draft 0 diverged");
            for (int j = 1; j < 7; ++j) {
                worst_q8 = std::max(worst_q8, std::fabs(pr4[i * 7 + j] - e_q8_ref->block_prob(j)));
                CHECK(dr4[i * 7 + j] == e_q8_ref->block_token(j) &&
                          std::fabs(pr4[i * 7 + j] - e_q8_ref->block_prob(j)) <= 1e-2f,
                      "Track1-2c Q8 packed co-read draft diverged");
            }
        }
        std::printf("  [Track1-2c Q8_0 + --kv q8_0 packed layer_head_pack co-read parity] max_prob_diff=%.3e PASS\n",
                    worst_q8);
    }

    // Track1-3: on_co_read_abort() clean recovery + >max_active_seqs (C=10 > 8) clean skip.
    {
        MuseGlimmer::set_pack_prefill_for_test(1);
        const auto s0 = make_suffix(31, 16);
        const auto s1 = make_suffix(32, 16);
        const auto s2 = make_suffix(33, 16);

        e_batch->bind(0);
        e_batch->reset();
        e_batch->load_rows(pfx_rows.data(), 0, 40, 0, 40);
        e_batch->load_state(mark_snap.data(), 40);
        e_batch->copy_seq_many(0, {1, 2});

        const Engine::CoRead co_ab[2] = {{1, s1.data(), 16, 40}, {2, s2.data(), 16, 40}};
        const std::function<bool(int, int)> abort_at_l1 = [](int k, int) { return k < 1; };
        e_batch->bind(0);
        const bool ok_ab = e_batch->read(s0.data(), 16, nullptr, 0, &abort_at_l1, co_ab, 2);
        CHECK(!ok_ab, "Track1-3 co-read with aborting turn callback must return false");
        CHECK(!e_batch->batch_df2_slot_ready(0) && !e_batch->batch_df2_slot_ready(1) && !e_batch->batch_df2_slot_ready(2),
              "Track1-3 aborted co-read slots must all be invalidated");

        // Clean recovery after abort: restore prefix, re-run co-read without abort, verify exact parity.
        e_batch->bind(0);
        e_batch->reset();
        e_batch->load_rows(pfx_rows.data(), 0, 40, 0, 40);
        e_batch->load_state(mark_snap.data(), 40);
        e_batch->copy_seq_many(0, {1, 2});
        e_batch->bind(0);
        CHECK(e_batch->read(s0.data(), 16, nullptr, 0, nullptr, co_ab, 2),
              "Track1-3 recovery co-read after abort failed");
        const int seqs3[3] = {0, 1, 2};
        const int32_t anc3[3] = {59, 67, 71};
        int32_t dr3[3 * 7] = {};
        float pr3[3 * 7] = {};
        int cnt3[3] = {};
        CHECK(e_batch->draft_batch_blocks(seqs3, anc3, 3, dr3, pr3, 7, cnt3),
              "Track1-3 draft_batch_blocks after recovery failed");
        for (int i = 0; i < 3; ++i) {
            const auto& si = (i == 0) ? s0 : (i == 1 ? s1 : s2);
            e_ref->bind(0);
            e_ref->reset();
            CHECK(e_ref->read(shared_pfx.data(), (int) shared_pfx.size()), "Track1-3 ref pfx read failed");
            CHECK(e_ref->read(si.data(), (int) si.size()), "Track1-3 ref sfx read failed");
            e_ref->end_read();
            float rp0 = 0.0f;
            const int32_t rd0 = e_ref->draft(anc3[i], 0, &rp0);
            CHECK(dr3[i * 7 + 0] == rd0 && std::fabs(pr3[i * 7 + 0] - rp0) <= 5e-3f,
                  "Track1-3 post-abort recovery diverged from solo reference");
        }

        // Clean >max_active_seqs (C=10 > 8) co-read skip (zero crash, skips co-read tapping).
        std::vector<std::vector<int32_t>> s_many(10);
        std::vector<Engine::CoRead> co_many;
        for (int s = 0; s < 10; ++s) {
            s_many[(size_t) s] = make_suffix(40 + s, 8);
            e_batch->bind(s);
            e_batch->reset();
            if (s > 0) co_many.push_back({s, s_many[(size_t) s].data(), 8, 0});
        }
        e_batch->bind(0);
        CHECK(e_batch->read(s_many[0].data(), 8, nullptr, 0, nullptr, co_many.data(), (int) co_many.size()),
              "Track1-3 C=10 (>max_active_seqs=8) co-read must succeed cleanly");
        for (int s = 0; s < 10; ++s) {
            CHECK(!e_batch->batch_df2_slot_ready(s),
                  "Track1-3 C=10 (>max_active_seqs=8) co-read must skip tapping (slots remain cold)");
        }
        std::printf("  [Track1-3 on_co_read_abort recovery + C=10 (>max_c=8) clean skip] PASS\n");
    }
}

void test_wave2_track2_r256_cascade_and_batch_df2(const std::string& tmp) {
    std::printf("[Wave2-Track2] 1-Pass R<=256 Cascade (Q8/FP16 & NVFP4) + C<=64/B_eff<=16/nd<=15 DF2 + step_windows(m=16,R=128)...\n");

    if (!muse_sm80_supported(0)) {
        std::printf("  [Wave2-Track2] SKIP (requires SM80+ CUDA GPU)\n");
        return;
    }

    // ---- Track2-1: 1-pass MuseCascadeGroup GPU parity at R=128 (16x8) and R=256 (16x16 & 64x4) for Q8_0 & FP16 ----
    {
        constexpr int kD = 128;
        constexpr int kNH = 32;
        constexpr int kNKV = 2;
        constexpr int64_t kPfx = 320;
        constexpr int64_t kSfxCap = 48;
        constexpr size_t kv_row = size_t(kNKV) * kD;
        constexpr size_t sc_row = kv_row / 32;
        const float kScale = 1.0f / std::sqrt(float(kD));

        struct Shape {
            int n_seqs;
            int tok_per_seq;
            const char* label;
        };
        const Shape shapes[] = {
            {16, 8, "R=128 (16x8)"},
            {16, 16, "R=256 (16x16)"},
            {64, 4, "R=256 (64x4)"},
        };

        for (bool is_q8 : {true, false}) {
            for (const Shape& sh : shapes) {
                const int n_seqs = sh.n_seqs;
                const int m = sh.tok_per_seq;
                const int n_rows = n_seqs * m;

                uint32_t rng = is_q8 ? (0x2201u + uint32_t(n_seqs * 31 + m)) : (0x2209u + uint32_t(n_seqs * 31 + m));
                auto rf = [&]() -> float {
                    rng = rng * 1664525u + 1013904223u;
                    return (float(rng >> 8) * (1.0f / 8388608.0f) - 1.0f) * 0.5f;
                };

                auto make_kv = [&](int64_t rows, std::vector<uint16_t>& k16, std::vector<uint16_t>& v16,
                                   std::vector<int8_t>& kc, std::vector<int8_t>& vc, std::vector<uint16_t>& ks,
                                   std::vector<uint16_t>& vs) {
                    k16.resize(size_t(rows) * kv_row);
                    v16.resize(size_t(rows) * kv_row);
                    kc.resize(size_t(rows) * kv_row);
                    vc.resize(size_t(rows) * kv_row);
                    ks.resize(size_t(rows) * sc_row);
                    vs.resize(size_t(rows) * sc_row);
                    for (int64_t r = 0; r < rows; ++r) {
                        for (int kh = 0; kh < kNKV; ++kh) {
                            for (int sb = 0; sb < 4; ++sb) {
                                float kf[32], vf[32];
                                float kmx = 0.0f, vmx = 0.0f;
                                for (int j = 0; j < 32; ++j) {
                                    kf[j] = rf();
                                    vf[j] = rf();
                                    kmx = std::max(kmx, std::fabs(kf[j]));
                                    vmx = std::max(vmx, std::fabs(vf[j]));
                                }
                                const uint16_t dk16 = strata::quant::fp32_to_fp16(kmx / 127.0f);
                                const uint16_t dv16 = strata::quant::fp32_to_fp16(vmx / 127.0f);
                                const float dk = strata::quant::fp16_to_fp32(dk16);
                                const float dv = strata::quant::fp16_to_fp32(dv16);
                                const float idk = dk > 0.0f ? (1.0f / dk) : 0.0f;
                                const float idv = dv > 0.0f ? (1.0f / dv) : 0.0f;
                                ks[size_t(r) * sc_row + size_t(kh) * 4 + size_t(sb)] = dk16;
                                vs[size_t(r) * sc_row + size_t(kh) * 4 + size_t(sb)] = dv16;
                                const size_t bi = size_t(r) * kv_row + size_t(kh) * kD + size_t(sb) * 32;
                                for (int j = 0; j < 32; ++j) {
                                    k16[bi + j] = strata::quant::fp32_to_fp16(kf[j]);
                                    v16[bi + j] = strata::quant::fp32_to_fp16(vf[j]);
                                    kc[bi + j] = (int8_t) std::clamp((int) std::lrintf(kf[j] * idk), -127, 127);
                                    vc[bi + j] = (int8_t) std::clamp((int) std::lrintf(vf[j] * idv), -127, 127);
                                }
                            }
                        }
                    }
                };

                std::vector<float> h_q(size_t(n_rows) * kNH * kD);
                for (float& x : h_q) x = rf();

                std::vector<uint16_t> pk16, pv16, pks, pvs;
                std::vector<int8_t> pkc, pvc;
                make_kv(kPfx, pk16, pv16, pkc, pvc, pks, pvs);

                cudaStream_t st = nullptr;
                CHECK(cudaStreamCreate(&st) == cudaSuccess, "Track2-1 stream");
                std::vector<void*> allocs;
                auto dalloc = [&](size_t bytes) -> void* {
                    void* p = nullptr;
                    CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "Track2-1 cudaMalloc");
                    allocs.push_back(p);
                    return p;
                };
                struct CleanupT21 {
                    cudaStream_t s;
                    std::vector<void*>& a;
                    ~CleanupT21() {
                        for (void* p : a) (void) cudaFree(p);
                        if (s) (void) cudaStreamDestroy(s);
                    }
                } cl{st, allocs};

                const size_t q_bytes = h_q.size() * sizeof(float);
                float* d_q = (float*) dalloc(q_bytes);
                float* d_out_c = (float*) dalloc(q_bytes);
                float* d_out_g = (float*) dalloc(q_bytes);
                float* d_out_r = (float*) dalloc(q_bytes);
                const size_t score_n = 8192u + size_t(n_rows) * kNH * 8u * 130u;
                float* d_score = (float*) dalloc(score_n * sizeof(float));
                CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "Track2-1 q h2d");

                void *d_pk = nullptr, *d_pv = nullptr;
                uint16_t *d_pks = nullptr, *d_pvs = nullptr;
                if (is_q8) {
                    d_pk = dalloc(pkc.size());
                    d_pv = dalloc(pvc.size());
                    d_pks = (uint16_t*) dalloc(pks.size() * sizeof(uint16_t));
                    d_pvs = (uint16_t*) dalloc(pvs.size() * sizeof(uint16_t));
                    CHECK(cudaMemcpy(d_pk, pkc.data(), pkc.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(d_pv, pvc.data(), pvc.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(d_pks, pks.data(), pks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(d_pvs, pvs.data(), pvs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess,
                          "Track2-1 pfx q8 h2d");
                } else {
                    d_pk = dalloc(pk16.size() * sizeof(uint16_t));
                    d_pv = dalloc(pv16.size() * sizeof(uint16_t));
                    CHECK(cudaMemcpy(d_pk, pk16.data(), pk16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(d_pv, pv16.data(), pv16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess,
                          "Track2-1 pfx f16 h2d");
                }

                std::vector<void*> d_sk((size_t) n_seqs, nullptr), d_sv((size_t) n_seqs, nullptr);
                std::vector<uint16_t*> d_sks((size_t) n_seqs, nullptr), d_svs((size_t) n_seqs, nullptr);
                std::vector<long long> h_at(size_t(n_rows) * 2u, 0);
                std::vector<int64_t> p0s((size_t) n_seqs, 0);
                for (int s = 0; s < n_seqs; ++s) {
                    const int64_t sfx_prev = (s * 7) % 25;
                    p0s[(size_t) s] = kPfx + sfx_prev;
                    for (int t = 0; t < m; ++t) {
                        h_at[size_t(2 * (s * m + t))] = p0s[(size_t) s] + t;
                        h_at[size_t(2 * (s * m + t) + 1)] = p0s[(size_t) s] + t;
                    }
                    std::vector<uint16_t> sk16, sv16, sks, svs;
                    std::vector<int8_t> skc, svc;
                    make_kv(kSfxCap, sk16, sv16, skc, svc, sks, svs);
                    if (is_q8) {
                        d_sk[(size_t) s] = dalloc(skc.size());
                        d_sv[(size_t) s] = dalloc(svc.size());
                        d_sks[(size_t) s] = (uint16_t*) dalloc(sks.size() * sizeof(uint16_t));
                        d_svs[(size_t) s] = (uint16_t*) dalloc(svs.size() * sizeof(uint16_t));
                        CHECK(cudaMemcpy(d_sk[(size_t) s], skc.data(), skc.size(), cudaMemcpyHostToDevice) ==
                                      cudaSuccess &&
                                  cudaMemcpy(d_sv[(size_t) s], svc.data(), svc.size(), cudaMemcpyHostToDevice) ==
                                      cudaSuccess &&
                                  cudaMemcpy(d_sks[(size_t) s], sks.data(), sks.size() * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_svs[(size_t) s], svs.data(), svs.size() * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice) == cudaSuccess,
                              "Track2-1 sfx q8 h2d");
                    } else {
                        d_sk[(size_t) s] = dalloc(sk16.size() * sizeof(uint16_t));
                        d_sv[(size_t) s] = dalloc(sv16.size() * sizeof(uint16_t));
                        CHECK(cudaMemcpy(d_sk[(size_t) s], sk16.data(), sk16.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice) == cudaSuccess &&
                                  cudaMemcpy(d_sv[(size_t) s], sv16.data(), sv16.size() * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice) == cudaSuccess,
                              "Track2-1 sfx f16 h2d");
                    }
                }
                long long* d_at = (long long*) dalloc(h_at.size() * sizeof(long long));
                CHECK(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "Track2-1 at h2d");

                auto grp = std::make_unique<MuseCascadeGroup>();
                grp->f16 = !is_q8;
                grp->pfx_kc = d_pk;
                grp->pfx_vc = d_pv;
                grp->pfx_ks = d_pks;
                grp->pfx_vs = d_pvs;
                grp->pfx_len = kPfx;
                grp->rs = kv_row;
                grp->n_seqs = n_seqs;
                grp->n_rows = n_rows;
                for (int s = 0; s < n_seqs; ++s) {
                    grp->sfx_kc[s] = d_sk[(size_t) s];
                    grp->sfx_vc[s] = d_sv[(size_t) s];
                    grp->sfx_ks[s] = d_sks[(size_t) s];
                    grp->sfx_vs[s] = d_svs[(size_t) s];
                    grp->at[s] = d_at + 2 * s * m;
                    grp->seq_row0[s] = s * m;
                    grp->seq_tokens[s] = m;
                    grp->seq_sfx_sized[s] = int(kSfxCap);
                }
                for (int r = 0; r < n_rows; ++r) {
                    grp->q[r] = d_q + size_t(r) * kNH * kD;
                    grp->out[r] = d_out_c + size_t(r) * kNH * kD;
                }
                CHECK(muse_cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV),
                      "Track2-1 muse_cascade_group_plan failed");
                CHECK(grp->d_desc != nullptr && (reinterpret_cast<uintptr_t>(grp->d_desc) & 255u) == 0u,
                      "Track2-1 d_desc must be 256-byte aligned");

                // 14 consecutive async launches to verify 32-slot pinned ring has zero host-GPU race.
                CHECK(cudaMemsetAsync(d_out_c, 0x7F, q_bytes, st) == cudaSuccess, "Track2-1 memset");
                for (int rep = 0; rep < 14; ++rep) {
                    muse_cascade_group_run(*grp, kD, kNH, kNKV, kScale, st);
                }

                // Also verify CUDA Graph capture & replay on the same shape (exercises chunked upload path).
                for (int r = 0; r < n_rows; ++r) grp->out[r] = d_out_g + size_t(r) * kNH * kD;
                CHECK(muse_cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV), "Track2-1 graph plan");
                CHECK(cudaMemsetAsync(d_out_g, 0x7F, q_bytes, st) == cudaSuccess, "Track2-1 graph memset");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track2-1 pre-capture sync");
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "Track2-1 cap begin");
                muse_cascade_group_run(*grp, kD, kNH, kNKV, kScale, st);
                CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph != nullptr, "Track2-1 cap end");
                CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "Track2-1 graph inst");
                (void) cudaGraphDestroy(graph);
                CHECK(cudaGraphLaunch(exec, st) == cudaSuccess, "Track2-1 graph launch 1");
                CHECK(cudaGraphLaunch(exec, st) == cudaSuccess, "Track2-1 graph launch 2");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track2-1 graph sync");
                (void) cudaGraphExecDestroy(exec);

                // Reference via attend_seqs_g16_2seg in chunks of <= 32 sequences.
                CHECK(cudaMemsetAsync(d_out_r, 0x7F, q_bytes, st) == cudaSuccess, "Track2-1 ref memset");
                for (int s0 = 0; s0 < n_seqs; s0 += MuseSeqs2Seg::kMax) {
                    const int sc = std::min(MuseSeqs2Seg::kMax, n_seqs - s0);
                    MuseSeqs2Seg seqs2{};
                    seqs2.f16 = !is_q8;
                    seqs2.rs = kv_row;
                    seqs2.n = sc;
                    for (int k = 0; k < sc; ++k) {
                        const int s = s0 + k;
                        seqs2.q[k] = d_q + size_t(s * m) * kNH * kD;
                        seqs2.out[k] = d_out_r + size_t(s * m) * kNH * kD;
                        seqs2.kc[k] = static_cast<const int8_t*>(d_sk[(size_t) s]);
                        seqs2.ks[k] = d_sks[(size_t) s];
                        seqs2.vc[k] = static_cast<const int8_t*>(d_sv[(size_t) s]);
                        seqs2.vs[k] = d_svs[(size_t) s];
                        seqs2.pfx_kc[k] = static_cast<const int8_t*>(d_pk);
                        seqs2.pfx_ks[k] = d_pks;
                        seqs2.pfx_vc[k] = static_cast<const int8_t*>(d_pv);
                        seqs2.pfx_vs[k] = d_pvs;
                        seqs2.pfx_len[k] = (long long) kPfx;
                        seqs2.at[k] = d_at + 2 * s * m;
                        seqs2.keys[k] = int(kPfx + kSfxCap);
                        seqs2.tokens[k] = m;
                    }
                    CHECK(attend_seqs_g16_2seg_plan(seqs2, d_score, score_n, kD, kNH, kNKV, 0, 0),
                          "Track2-1 ref attend_seqs_g16_2seg_plan failed");
                    attend_seqs_g16_2seg(seqs2, kD, kNH, kNKV, kScale, 0, 0, st);
                }

                std::vector<float> h_c(h_q.size()), h_g(h_q.size()), h_r(h_q.size());
                CHECK(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess &&
                          cudaMemcpy(h_c.data(), d_out_c, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(h_g.data(), d_out_g, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(h_r.data(), d_out_r, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track2-1 readback");
                const float diff_eager = max_abs_diff_f32(h_c, h_r);
                const float diff_graph = max_abs_diff_f32(h_g, h_r);
                if (!(diff_eager <= 2e-3f && diff_graph <= 2e-3f)) {
                    std::fprintf(stderr, "DIAG Track2-1 %s %s eager=%.6e graph=%.6e\n", is_q8 ? "Q8_0" : "FP16",
                                 sh.label, diff_eager, diff_graph);
                }
                CHECK(diff_eager <= 2e-3f, "Track2-1 1-pass MuseCascadeGroup eager parity exceeded 2e-3");
                CHECK(diff_graph <= 2e-3f, "Track2-1 1-pass MuseCascadeGroup graph parity exceeded 2e-3");
                std::printf("  [Track2-1 %s %s] eager_max=%.3e graph_max=%.3e PASS\n", is_q8 ? "Q8_0" : "FP16",
                            sh.label, diff_eager, diff_graph);

                // Negative check: n_rows = 257 must be rejected cleanly.
                if (n_rows == 256 && is_q8) {
                    grp->n_rows = 257;
                    CHECK(!muse_cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV),
                          "Track2-1 n_rows=257 must be rejected");
                    CHECK(cudaGetLastError() == cudaSuccess, "Track2-1 n_rows=257 guard triggered CUDA error");
                }
            }
        }
    }

    // ---- Track2-2: 1-pass muse_nvfp4_d128::CascadeGroup GPU parity at R=128 (16x8) and R=256 (16x16 & 64x4) ----
    {
        constexpr int kD = 128;
        constexpr int kNH = 32;
        constexpr int kNKV = 2;
        constexpr int64_t kPfx = 320;
        constexpr int64_t kSfxCap = 48;
        constexpr size_t kRowBytes = kv_nvfp4_bytes_per_row(kNKV, kD);
        const float kScale = 1.0f / std::sqrt(float(kD));

        struct Shape {
            int n_seqs;
            int tok_per_seq;
            const char* label;
        };
        const Shape shapes[] = {
            {16, 8, "R=128 (16x8)"},
            {16, 16, "R=256 (16x16)"},
            {64, 4, "R=256 (64x4)"},
        };

        for (const Shape& sh : shapes) {
            const int n_seqs = sh.n_seqs;
            const int m = sh.tok_per_seq;
            const int n_rows = n_seqs * m;

            uint32_t rng = 0x2244u + uint32_t(n_seqs * 37 + m);
            auto rf = [&]() -> float {
                rng = rng * 1664525u + 1013904223u;
                return (float(rng >> 8) * (1.0f / 8388608.0f) - 1.0f) * 0.55f;
            };
            auto quantize_nv4 = [&](int64_t rows, std::vector<uint8_t>& knv, std::vector<uint8_t>& vnv) {
                knv.resize(size_t(rows) * kRowBytes);
                vnv.resize(size_t(rows) * kRowBytes);
                std::vector<float> tmp_h(kD);
                for (int64_t r = 0; r < rows; ++r) {
                    for (int h = 0; h < kNKV; ++h) {
                        const size_t off = (size_t(r) * kNKV + size_t(h)) * kv_nvfp4_bytes_per_head(kD);
                        for (int d = 0; d < kD; ++d) tmp_h[(size_t) d] = rf();
                        kv_nvfp4_quantize_head_host(tmp_h.data(), kD, knv.data() + off);
                        for (int d = 0; d < kD; ++d) tmp_h[(size_t) d] = rf();
                        kv_nvfp4_quantize_head_host(tmp_h.data(), kD, vnv.data() + off);
                    }
                }
            };

            std::vector<float> h_q(size_t(n_rows) * kNH * kD);
            for (float& x : h_q) x = rf();
            std::vector<uint8_t> hp_k, hp_v;
            quantize_nv4(kPfx, hp_k, hp_v);

            cudaStream_t st = nullptr;
            CHECK(cudaStreamCreate(&st) == cudaSuccess, "Track2-2 stream");
            std::vector<void*> allocs;
            auto dalloc = [&](size_t bytes) -> void* {
                void* p = nullptr;
                CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "Track2-2 cudaMalloc");
                allocs.push_back(p);
                return p;
            };
            struct CleanupT22 {
                cudaStream_t s;
                std::vector<void*>& a;
                ~CleanupT22() {
                    for (void* p : a) (void) cudaFree(p);
                    if (s) (void) cudaStreamDestroy(s);
                }
            } cl{st, allocs};

            const size_t q_bytes = h_q.size() * sizeof(float);
            float* d_q = (float*) dalloc(q_bytes);
            float* d_out_c = (float*) dalloc(q_bytes);
            float* d_out_g = (float*) dalloc(q_bytes);
            float* d_out_r = (float*) dalloc(q_bytes);
            const size_t score_n = 8192u + size_t(n_rows) * kNH * 8u * 130u;
            float* d_score = (float*) dalloc(score_n * sizeof(float));
            CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "Track2-2 q h2d");

            uint8_t* d_pk = (uint8_t*) dalloc(hp_k.size());
            uint8_t* d_pv = (uint8_t*) dalloc(hp_v.size());
            CHECK(cudaMemcpy(d_pk, hp_k.data(), hp_k.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pv, hp_v.data(), hp_v.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track2-2 pfx nv4 h2d");

            std::vector<uint8_t*> d_sk((size_t) n_seqs, nullptr), d_sv((size_t) n_seqs, nullptr);
            std::vector<long long> h_at(size_t(n_rows) * 2u, 0);
            for (int s = 0; s < n_seqs; ++s) {
                const int64_t p0 = kPfx + ((s * 5) % 23);
                for (int t = 0; t < m; ++t) {
                    h_at[size_t(2 * (s * m + t))] = p0 + t;
                    h_at[size_t(2 * (s * m + t) + 1)] = p0 + t;
                }
                std::vector<uint8_t> hs_k, hs_v;
                quantize_nv4(kSfxCap, hs_k, hs_v);
                d_sk[(size_t) s] = (uint8_t*) dalloc(hs_k.size());
                d_sv[(size_t) s] = (uint8_t*) dalloc(hs_v.size());
                CHECK(cudaMemcpy(d_sk[(size_t) s], hs_k.data(), hs_k.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_sv[(size_t) s], hs_v.data(), hs_v.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "Track2-2 sfx nv4 h2d");
            }
            long long* d_at = (long long*) dalloc(h_at.size() * sizeof(long long));
            CHECK(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track2-2 at h2d");

            auto grp = std::make_unique<muse_nvfp4_d128::CascadeGroup>();
            grp->pfx_k = d_pk;
            grp->pfx_v = d_pv;
            grp->pfx_len = kPfx;
            grp->n_seqs = n_seqs;
            grp->n_rows = n_rows;
            for (int s = 0; s < n_seqs; ++s) {
                grp->sfx_k[s] = d_sk[(size_t) s];
                grp->sfx_v[s] = d_sv[(size_t) s];
                grp->at[s] = d_at + 2 * s * m;
                grp->seq_row0[s] = s * m;
                grp->seq_tokens[s] = m;
                grp->seq_sfx_sized[s] = int(kSfxCap);
            }
            for (int r = 0; r < n_rows; ++r) {
                grp->q[r] = d_q + size_t(r) * kNH * kD;
                grp->out[r] = d_out_c + size_t(r) * kNH * kD;
            }
            CHECK(muse_nvfp4_d128::cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV),
                  "Track2-2 nvfp4 cascade_group_plan failed");
            CHECK(grp->d_desc != nullptr && (reinterpret_cast<uintptr_t>(grp->d_desc) & 255u) == 0u,
                  "Track2-2 nvfp4 d_desc must be 256-byte aligned");

            CHECK(cudaMemsetAsync(d_out_c, 0x7F, q_bytes, st) == cudaSuccess, "Track2-2 memset");
            for (int rep = 0; rep < 14; ++rep) {
                muse_nvfp4_d128::cascade_group_run(*grp, kD, kNH, kNKV, kScale, st);
            }

            // CUDA Graph capture & replay parity.
            for (int r = 0; r < n_rows; ++r) grp->out[r] = d_out_g + size_t(r) * kNH * kD;
            CHECK(muse_nvfp4_d128::cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV), "Track2-2 graph plan");
            CHECK(cudaMemsetAsync(d_out_g, 0x7F, q_bytes, st) == cudaSuccess, "Track2-2 graph memset");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track2-2 pre-cap sync");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "Track2-2 cap begin");
            muse_nvfp4_d128::cascade_group_run(*grp, kD, kNH, kNKV, kScale, st);
            CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph != nullptr, "Track2-2 cap end");
            CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "Track2-2 graph inst");
            (void) cudaGraphDestroy(graph);
            CHECK(cudaGraphLaunch(exec, st) == cudaSuccess, "Track2-2 graph launch 1");
            CHECK(cudaGraphLaunch(exec, st) == cudaSuccess, "Track2-2 graph launch 2");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track2-2 graph sync");
            (void) cudaGraphExecDestroy(exec);

            // Reference via muse_nvfp4_d128::attend_seqs_2seg in chunks of <= 32 sequences.
            CHECK(cudaMemsetAsync(d_out_r, 0x7F, q_bytes, st) == cudaSuccess, "Track2-2 ref memset");
            for (int s0 = 0; s0 < n_seqs; s0 += muse_nvfp4_d128::Seqs2Seg::kMax) {
                const int sc = std::min(muse_nvfp4_d128::Seqs2Seg::kMax, n_seqs - s0);
                muse_nvfp4_d128::Seqs2Seg seqs2{};
                seqs2.n = sc;
                for (int k = 0; k < sc; ++k) {
                    const int s = s0 + k;
                    seqs2.q[k] = d_q + size_t(s * m) * kNH * kD;
                    seqs2.out[k] = d_out_r + size_t(s * m) * kNH * kD;
                    seqs2.sfx_k[k] = d_sk[(size_t) s];
                    seqs2.sfx_v[k] = d_sv[(size_t) s];
                    seqs2.pfx_k[k] = d_pk;
                    seqs2.pfx_v[k] = d_pv;
                    seqs2.pfx_len[k] = (long long) kPfx;
                    seqs2.at[k] = d_at + 2 * s * m;
                    seqs2.keys[k] = int(kPfx + kSfxCap);
                    seqs2.tokens[k] = m;
                }
                CHECK(muse_nvfp4_d128::attend_seqs_2seg_plan(seqs2, d_score, score_n, kD, kNH, kNKV),
                      "Track2-2 ref attend_seqs_2seg_plan failed");
                muse_nvfp4_d128::attend_seqs_2seg(seqs2, kD, kNH, kNKV, kScale, st);
            }

            std::vector<float> h_c(h_q.size()), h_g(h_q.size()), h_r(h_q.size());
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess &&
                      cudaMemcpy(h_c.data(), d_out_c, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(h_g.data(), d_out_g, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(h_r.data(), d_out_r, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track2-2 readback");
            const float diff_eager = max_abs_diff_f32(h_c, h_r);
            const float diff_graph = max_abs_diff_f32(h_g, h_r);
            if (!(diff_eager <= 5e-3f && diff_graph <= 5e-3f)) {
                std::fprintf(stderr, "DIAG Track2-2 NVFP4 %s eager=%.6e graph=%.6e\n", sh.label, diff_eager,
                             diff_graph);
            }
            CHECK(diff_eager <= 5e-3f, "Track2-2 NVFP4 Cascade eager parity exceeded 5e-3");
            CHECK(diff_graph <= 5e-3f, "Track2-2 NVFP4 Cascade graph parity exceeded 5e-3");
            std::printf("  [Track2-2 NVFP4 %s] eager_max=%.3e graph_max=%.3e PASS\n", sh.label, diff_eager,
                        diff_graph);

            if (n_rows == 256 && n_seqs == 64) {
                // Verify word-3 coverage mask catches missing row 255 and n_rows=257 rejection.
                grp->seq_tokens[63] = 3;  // misses row 255 in covered[3]
                CHECK(!muse_nvfp4_d128::cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV),
                      "Track2-2 word-3 missing row 255 must be rejected");
                grp->seq_tokens[63] = 4;
                grp->n_rows = 257;
                CHECK(!muse_nvfp4_d128::cascade_group_plan(*grp, d_score, score_n, kD, kNH, kNKV),
                      "Track2-2 n_rows=257 must be rejected");
                CHECK(cudaGetLastError() == cudaSuccess, "Track2-2 guard triggered CUDA error");
            }
        }
    }

    // ---- Track2-3: DFlash2Drafter::draft_batch / draft_slots at C=16/nd=15, C=32/nd=7, C=64/nd=3 + Graph replay ----
    {
        constexpr int H = 512;
        constexpr int V = 512;
        constexpr int B = 16;
        const std::vector<int> taps = {0, 1};
        const int tap_n = (int) taps.size() * H;
        const std::string df_dir = join_path(tmp, "wave2_track2_df2_b16");
        build_synthetic_df2_dir(df_dir, H, V, B, taps, 9601u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                                /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

        const auto h_emb = make_weights((size_t) V * H, 9611u, 0.25f);
        const auto h_head = make_weights((size_t) V * H, 9612u, 0.15f);
        float *d_emb = nullptr, *d_head = nullptr;
        CHECK(cudaMalloc((void**) &d_emb, h_emb.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &d_head, h_head.size() * sizeof(float)) == cudaSuccess,
              "Track2-3 alloc emb/head");
        CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_head, h_head.data(), h_head.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                      cudaSuccess,
              "Track2-3 cp emb/head");
        struct T23Guard {
            float *a = nullptr, *b = nullptr, *c = nullptr;
            ~T23Guard() {
                if (c) (void) cudaFree(c);
                if (b) (void) cudaFree(b);
                if (a) (void) cudaFree(a);
            }
        } dg{d_emb, d_head, nullptr};

        auto open_df2 = [&](DFlash2Drafter& d) {
            std::string err;
            DFlash2Drafter::LoadOptions lo;
            lo.quant = DFlash2Drafter::WeightQuant::kBF16;
            CHECK(d.load(df_dir, 0, err, lo), ("Track2-3 load failed: " + err).c_str());
            CHECK(d.bind_device_embed(d_emb, 0u, V, err), ("Track2-3 bind_embed failed: " + err).c_str());
            CHECK(d.bind_head(d_head, 0u, V, {}, err, 1.0f), ("Track2-3 bind_head failed: " + err).c_str());
            CHECK(d.prepare(d.landing(), err), ("Track2-3 prepare failed: " + err).c_str());
        };

        constexpr int kMaxC = 64;
        int pfx_lens[kMaxC], new1_lens[kMaxC], new2_lens[kMaxC];
        int pfx_off[kMaxC], new1_off[kMaxC], new2_off[kMaxC];
        int32_t anc1[kMaxC], anc2[kMaxC];
        int tot_pfx = 0, tot_new1 = 0, tot_new2 = 0;
        for (int s = 0; s < kMaxC; ++s) {
            pfx_lens[s] = 10 + (s % 11);
            new1_lens[s] = 1 + (s % 4);  // sum <= 160 <= 256 batch_landing_rows
            new2_lens[s] = 1 + ((s + 1) % 4);  // same total_ctx as round 1 for C in {16,32,64}, while every slot changes n_new/pos0/anchor/taps
            anc1[s] = (int32_t) ((s * 29 + 7) % (V - 2) + 1);
            anc2[s] = (int32_t) ((s * 37 + 13) % (V - 2) + 1);
            pfx_off[s] = tot_pfx;
            tot_pfx += pfx_lens[s];
            new1_off[s] = tot_new1;
            tot_new1 += new1_lens[s];
            new2_off[s] = tot_new2;
            tot_new2 += new2_lens[s];
        }
        CHECK(tot_new1 <= DFlash2Drafter::kBatchLandingRows && tot_new2 <= DFlash2Drafter::kBatchLandingRows,
              "Track2-3 new taps must fit kBatchLandingRows");

        const auto h_pfx = make_weights((size_t) tot_pfx * tap_n, 9621u, 0.35f);
        const auto h_n1 = make_weights((size_t) tot_new1 * tap_n, 9622u, 0.35f);
        const auto h_n2 = make_weights((size_t) tot_new2 * tap_n, 9623u, 0.35f);
        float* d_pfx = nullptr;
        CHECK(cudaMalloc((void**) &d_pfx, h_pfx.size() * sizeof(float)) == cudaSuccess, "Track2-3 alloc pfx");
        dg.c = d_pfx;
        CHECK(h2d_sync(d_pfx, h_pfx.data(), h_pfx.size() * sizeof(float)), "Track2-3 cp pfx");

        // Ground-truth solo reference for round 1 and round 2 across all 64 slots.
        DFlash2Drafter df_ref;
        open_df2(df_ref);
        df_ref.set_max_drafts(15);
        std::vector<int32_t> ref1_tok(kMaxC * 15, 0), ref2_tok(kMaxC * 15, 0);
        std::vector<float> ref1_prob(kMaxC * 15, 0.0f), ref2_prob(kMaxC * 15, 0.0f);
        {
            std::string err;
            for (int s = 0; s < kMaxC; ++s) {
                df_ref.reset();
                CHECK(df_ref.context(d_pfx + (size_t) pfx_off[s] * tap_n, pfx_lens[s], 0, err),
                      ("Track2-3 ref ctx: " + err).c_str());
                CHECK(h2d_sync(df_ref.landing(), h_n1.data() + (size_t) new1_off[s] * tap_n,
                               (size_t) new1_lens[s] * tap_n * sizeof(float)),
                      "Track2-3 ref n1");
                CHECK(df_ref.draft(df_ref.landing(), new1_lens[s], pfx_lens[s], anc1[s],
                                   ref1_tok.data() + s * 15, ref1_prob.data() + s * 15, err),
                      ("Track2-3 ref draft1: " + err).c_str());
                CHECK(h2d_sync(df_ref.landing(), h_n2.data() + (size_t) new2_off[s] * tap_n,
                               (size_t) new2_lens[s] * tap_n * sizeof(float)),
                      "Track2-3 ref n2");
                CHECK(df_ref.draft(df_ref.landing(), new2_lens[s], pfx_lens[s] + new1_lens[s], anc2[s],
                                   ref2_tok.data() + s * 15, ref2_prob.data() + s * 15, err),
                      ("Track2-3 ref draft2: " + err).c_str());
            }
        }

        // Test growing dynamic high-water capacity across C=16/nd=15, C=32/nd=7, C=64/nd=3, with 2 rounds (capture + replay).
        DFlash2Drafter df;
        open_df2(df);
        std::string err;
        float* d_bl = df.batch_landing(err);
        CHECK(d_bl != nullptr && df.batch_landing_rows() == 256,
              ("Track2-3 batch_landing must be 256 rows: " + err).c_str());

        struct BatchCase {
            int C;
            int nd;
            bool expects_grow;
            const char* label;
        };
        const BatchCase cases[] = {
            {16, 15, true, "C=16 B_eff=16 nd=15"},
            {32, 7, true, "C=32 B_eff=16 nd=7"},
            {64, 3, true, "C=64 B_eff=16 nd=3"},
            {16, 15, false, "C=16 B_eff=16 nd=15 (post-hwm reuse)"},
        };

        for (const BatchCase& bc : cases) {
            // Reset & populate prefix for slots [0..C-1].
            for (int s = 0; s < bc.C; ++s) {
                df.reset_slot(s);
                CHECK(df.context_slot(s, d_pfx + (size_t) pfx_off[s] * tap_n, pfx_lens[s], 0, err),
                      ("Track2-3 ctx_slot: " + err).c_str());
            }
            const size_t g_before = df.debug_batch_slot_graph_count();

            // Round 1 (graph capture).
            CHECK(h2d_sync(d_bl, h_n1.data(), h_n1.size() * sizeof(float)), "Track2-3 cp bl n1");
            std::vector<DFlash2Drafter::BatchSlotReq> reqs((size_t) bc.C);
            for (int s = 0; s < bc.C; ++s) {
                reqs[(size_t) s].slot = s;
                reqs[(size_t) s].row_off = new1_off[s];
                reqs[(size_t) s].n_new = new1_lens[s];
                reqs[(size_t) s].pos0 = pfx_lens[s];
                reqs[(size_t) s].anchor = anc1[s];
            }
            std::vector<int32_t> got_tok((size_t) bc.C * 15, -1);
            std::vector<float> got_prob((size_t) bc.C * 15, 0.0f);
            CHECK(df.draft_batch(d_bl, reqs.data(), bc.C, got_tok.data(), got_prob.data(), 15, err, bc.nd),
                  ("Track2-3 round1 draft_batch failed: " + err).c_str());
            const size_t g_after1 = df.debug_batch_slot_graph_count();
            const size_t want_g1 = bc.expects_grow ? size_t(1) : (g_before + 1);
            CHECK(g_after1 == want_g1, "Track2-3 round1 batch slot graph count mismatch");

            float worst1 = 0.0f;
            for (int s = 0; s < bc.C; ++s) {
                for (int j = 0; j < bc.nd; ++j) {
                    const int32_t gt = got_tok[(size_t) s * 15 + j];
                    const int32_t rt = ref1_tok[(size_t) s * 15 + j];
                    const float dp = std::fabs(got_prob[(size_t) s * 15 + j] - ref1_prob[(size_t) s * 15 + j]);
                    worst1 = std::max(worst1, dp);
                    CHECK(gt == rt && dp < 1e-3f, "Track2-3 round1 token/prob diverged from solo reference");
                }
            }

            // Round 2 (CUDA Graph replay on the same slot set with updated positions/taps/anchors).
            CHECK(h2d_sync(d_bl, h_n2.data(), h_n2.size() * sizeof(float)), "Track2-3 cp bl n2");
            for (int s = 0; s < bc.C; ++s) {
                reqs[(size_t) s].slot = s;
                reqs[(size_t) s].row_off = new2_off[s];
                reqs[(size_t) s].n_new = new2_lens[s];
                reqs[(size_t) s].pos0 = pfx_lens[s] + new1_lens[s];
                reqs[(size_t) s].anchor = anc2[s];
            }
            std::fill(got_tok.begin(), got_tok.end(), -1);
            std::fill(got_prob.begin(), got_prob.end(), 0.0f);
            CHECK(df.draft_batch(d_bl, reqs.data(), bc.C, got_tok.data(), got_prob.data(), 15, err, bc.nd),
                  ("Track2-3 round2 draft_batch failed: " + err).c_str());
            CHECK(df.debug_batch_slot_graph_count() == g_after1, "Track2-3 round2 must replay cached CUDA Graph");

            float worst2 = 0.0f;
            for (int s = 0; s < bc.C; ++s) {
                for (int j = 0; j < bc.nd; ++j) {
                    const int32_t gt = got_tok[(size_t) s * 15 + j];
                    const int32_t rt = ref2_tok[(size_t) s * 15 + j];
                    const float dp = std::fabs(got_prob[(size_t) s * 15 + j] - ref2_prob[(size_t) s * 15 + j]);
                    worst2 = std::max(worst2, dp);
                    CHECK(gt == rt && dp < 1e-3f, "Track2-3 round2 graph replay diverged from solo reference");
                }
            }
            std::printf("  [Track2-3 %s] r1_prob=%.3e r2_replay_prob=%.3e PASS\n", bc.label, worst1, worst2);
        }
    }

    // ---- Track2-4: Default Q4_K cap check + Engine::step_windows(m=16, R=128) + solo>32 chunking + tree m=9 throw ----
    {
        struct Track2CapsGuard {
            ~Track2CapsGuard() {
                MuseGlimmer::set_cuda_batch_df2_for_test(-1);
                MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
                MuseGlimmer::set_kv_cow_for_test(-1);
                set_muse_cascade_attn_for_test(-1);
            }
        } guard;

        // 4a. Default Q4_K caps when env vars are unset must remain strictly byte-identical.
        MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
        {
            CHECK(MuseGlimmer::cuda_batch_df2_max_c_for_test() == 8, "Track2-4 default MAX_C must stay 8");
            CHECK(MuseGlimmer::cuda_batch_df2_max_r_for_test() == 64, "Track2-4 default MAX_R must stay 64");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(2, 64) == 7,
                  "Track2-4 default auto_w(2, 64) must stay capped at 7");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(8, 64) == 7,
                  "Track2-4 default auto_w(8, 64) must stay 7");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(16, 256) == 15,
                  "Track2-4 auto_w(16, 256) must unlock W=15");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(32, 256) == 7,
                  "Track2-4 auto_w(32, 256) must be 7");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(64, 256) == 3,
                  "Track2-4 auto_w(64, 256) must be 3");
        }

        // 4b. Synthetic MuseGlimmer (G=16, D=128) step_windows linear verify with m=16 (W=15) & R=128 (8x16),
        //     shared-prefix Cascade + KV CoW + graphs=true, plus solo>32 chunking (40 seqs x 1 row) & tree m=9 throw.
        constexpr int H = 512;
        constexpr int V = 512;
        constexpr int B = 16;
        const std::vector<int> taps = {0, 1};
        const std::string df_dir = join_path(tmp, "wave2_track2_e2e_df2");
        build_synthetic_df2_dir(df_dir, H, V, B, taps, 9701u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                                /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

        MuseSpec sp;
        sp.n_layer = 2;
        sp.n_embd = H;
        sp.n_ff = 1024;
        sp.n_head = 32;
        sp.n_kv = 2;
        sp.head_dim = 128;  // exact Muse G=16, D=128 geometry
        sp.n_rot = 128;
        sp.n_vocab = V;
        sp.window = 32;
        sp.swa_pattern = {1, 0};
        sp.q8_weights = false;
        const MuseWeights w = generate_muse_weights(sp, 9711u);
        const std::string gguf = join_path(tmp, "muse_wave2_track2_e2e.gguf");
        write_muse_gguf(gguf, w);

        MuseGlimmer::set_cuda_batch_df2_for_test(1);
        MuseGlimmer::set_cuda_batch_df2_caps_for_test(40, 128, 0);
        MuseGlimmer::set_kv_cow_for_test(1);
        set_muse_cascade_attn_for_test(1);

        Options opt;
        opt.model = gguf;
        opt.max_context = 512;
        opt.prompt_batch = 128;
        opt.batch = 40;
        opt.kv_format = KvFmt::kFp16;
        opt.draft = true;
        opt.window = 16;
        opt.draft_model = df_dir;
        opt.graphs = true;

        auto eng = Engine::open(opt);
        CHECK(eng->supports_batch_df2(), "Track2-4 supports_batch_df2 must be true");
        CHECK(eng->steps_windows(), "Track2-4 steps_windows must be true");
        CHECK(eng->step_windows_max_rows() == 128, "Track2-4 step_windows_max_rows must be 128");
        CHECK(eng->batch_df2_max_active_seqs() == 40, "Track2-4 batch_df2_max_active_seqs must be 40");

        Options opt_ref = opt;
        opt_ref.batch = 0;
        opt_ref.graphs = false;
        auto ref = Engine::open(opt_ref);

        // Shared 260-token prefix (>= 256 Cascade threshold).
        std::vector<int32_t> pfx(260);
        for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) ((i * 19 + 3) % (V - 2) + 1);
        eng->bind(0);
        eng->reset();
        CHECK(eng->read(pfx.data(), (int) pfx.size()), "Track2-4 eng pfx read");
        eng->end_read();
        eng->copy_seq_many(0, {1, 2, 3, 4, 5, 6, 7});

        // Linear verify with 8 seqs x 16 rows = R=128 (W=15).
        constexpr int kC = 8;
        constexpr int kM = 16;
        int seqs8[kC];
        int counts8[kC];
        int kept8[kC];
        std::vector<int32_t> win_toks(kC * kM);
        for (int i = 0; i < kC; ++i) {
            seqs8[i] = i;
            counts8[i] = kM;
            kept8[i] = 1 + (i % 15);
            for (int j = 0; j < kM; ++j) {
                win_toks[(size_t) (i * kM + j)] = (int32_t) (((i + 1) * 31 + j * 13 + 5) % (V - 2) + 1);
            }
        }
        eng->step_windows(seqs8, win_toks.data(), counts8, kC, nullptr);

        float worst_r128 = 0.0f;
        for (int i = 0; i < kC; ++i) {
            ref->bind(0);
            ref->reset();
            CHECK(ref->read(pfx.data(), (int) pfx.size()), "Track2-4 ref pfx read");
            ref->end_read();
            ref->window(win_toks.data() + i * kM, kM);
            for (int j = 0; j < kM; ++j) {
                const float* got_l = eng->logits_of(i * kM + j);
                const float* ref_l = ref->logits_of(j);
                for (int v = 0; v < V; ++v) {
                    worst_r128 = std::max(worst_r128, std::fabs(got_l[v] - ref_l[v]));
                }
            }
            ref->keep(kept8[i]);
        }
        CHECK(worst_r128 <= 2e-3f, "Track2-4 step_windows(m=16, R=128) logits diverged from solo window()");
        eng->keep_step(kept8);

        // Verify draft_batch_blocks returns W=15 drafts when MAX_R=128, C=8.
        int32_t anc8[kC];
        for (int i = 0; i < kC; ++i) anc8[i] = (int32_t) (41 + i * 7);
        std::vector<int32_t> dr8(kC * 15, -1);
        std::vector<float> pr8(kC * 15, 0.0f);
        int cnt8[kC] = {};
        CHECK(eng->draft_batch_blocks(seqs8, anc8, kC, dr8.data(), pr8.data(), 15, cnt8),
              "Track2-4 draft_batch_blocks(W=15) failed");
        for (int i = 0; i < kC; ++i) {
            CHECK(cnt8[i] == 15, "Track2-4 draft_batch_blocks must produce 15 drafts for C=8, R=128");
        }

        // Verify trees != nullptr with m=9 still throws cleanly (mini-tree cap stays <= 8).
        PolyTreeSpec bad_tree{};
        bad_tree.n = 9;
        int seq1[1] = {0};
        int cnt1[1] = {9};
        int32_t tok9[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        bool threw_tree9 = false;
        try {
            eng->step_windows(seq1, tok9, cnt1, 1, &bad_tree);
        } catch (const std::logic_error&) {
            threw_tree9 = true;
        }
        CHECK(threw_tree9, "Track2-4 step_windows(trees != nullptr, m=9) must throw std::logic_error");

        // Verify solo > 32 chunking in MuseGlimmer::attn_rows() (40 seqs x 1 row with NO shared prefix & cascade_on=1).
        constexpr int kSoloC = 40;
        int solo_seqs[kSoloC];
        int solo_cnts[kSoloC];
        int solo_kept[kSoloC];
        int32_t solo_toks[kSoloC];
        for (int s = 0; s < kSoloC; ++s) {
            eng->bind(s);
            eng->reset();
            int32_t p[4] = {(int32_t) ((s * 3 + 1) % (V - 2) + 1), (int32_t) ((s * 5 + 2) % (V - 2) + 1),
                            (int32_t) ((s * 7 + 3) % (V - 2) + 1), (int32_t) ((s * 11 + 4) % (V - 2) + 1)};
            CHECK(eng->read(p, 4), "Track2-4 solo40 pfx read");
            eng->end_read();
            solo_seqs[s] = s;
            solo_cnts[s] = 1;
            solo_kept[s] = 1;
            solo_toks[s] = (int32_t) ((s * 13 + 9) % (V - 2) + 1);
        }
        eng->step_windows(solo_seqs, solo_toks, solo_cnts, kSoloC, nullptr);
        float worst_solo40 = 0.0f;
        for (int s : {0, 31, 32, 39}) {
            ref->bind(0);
            ref->reset();
            int32_t p[4] = {(int32_t) ((s * 3 + 1) % (V - 2) + 1), (int32_t) ((s * 5 + 2) % (V - 2) + 1),
                            (int32_t) ((s * 7 + 3) % (V - 2) + 1), (int32_t) ((s * 11 + 4) % (V - 2) + 1)};
            CHECK(ref->read(p, 4), "Track2-4 solo40 ref read");
            ref->end_read();
            ref->window(&solo_toks[s], 1);
            const float* got_l = eng->logits_of(s);
            const float* ref_l = ref->logits_of(0);
            for (int v = 0; v < V; ++v) worst_solo40 = std::max(worst_solo40, std::fabs(got_l[v] - ref_l[v]));
            ref->keep(1);
        }
        CHECK(worst_solo40 <= 2e-3f, "Track2-4 solo > 32 (40 seqs) chunking logits diverged");
        eng->keep_step(solo_kept);

        // 4c. Quantized (Q8_0) CUDA Graph capture + replay regression for Mmq::Ctx::kUnitBoundsCap=256:
        // disable prefill_q8 / nvfp4_prefill so both graphed (`eg`) and eager (`ee`) engines AND read(264)
        // take the exact same Mmq::mul(..., bounds=nullptr, total_rows=R) path. Capture R=96, overwrite
        // Mmq::Ctx::bounds_host + device c.bounds via R=64, R=160, and read(264) (> kUnitBoundsCap=256),
        // then replay the cached R=96 and R=160 graphs on fresh tokens and verify < 1e-4 parity vs eager.
        float worst_q8_r96_cap = 0.0f;
        float worst_q8_r96_rep = 0.0f;
        float worst_q8_r160_rep = 0.0f;
        {
            struct ScopedMmqOnly {
                ScopedMmqOnly() {
                    prefill_q8::q8_tc_override(0);
                    prefill_q8::q8_planes_override(0);
                    nvfp4_prefill::set_nvfp4_override(0);
                }
                ~ScopedMmqOnly() {
                    nvfp4_prefill::set_nvfp4_override(-1);
                    prefill_q8::q8_planes_override(-1);
                    prefill_q8::q8_tc_override(-1);
                }
            } mmq_only;

            MuseSpec sp_q8 = sp;
            sp_q8.q8_weights = true;
            const MuseWeights w_q8 = generate_muse_weights(sp_q8, 9733u);
            const std::string gguf_q8 = join_path(tmp, "muse_wave2_track2_q8_mmq_graph.gguf");
            write_muse_gguf(gguf_q8, w_q8);

            MuseGlimmer::set_cuda_batch_df2_caps_for_test(16, 160, 0);

            Options oq_g;
            oq_g.model = gguf_q8;
            oq_g.max_context = 512;
            oq_g.prompt_batch = 288;
            oq_g.batch = 12;
            oq_g.kv_format = KvFmt::kFp16;
            oq_g.draft = true;
            oq_g.window = 16;
            oq_g.draft_model = df_dir;
            oq_g.graphs = true;

            Options oq_e = oq_g;
            oq_e.graphs = false;

            auto eg = Engine::open(oq_g);
            auto ee = Engine::open(oq_e);
            CHECK(eg->step_windows_max_rows() == 160 && ee->step_windows_max_rows() == 160,
                  "Track2-4c Q8 step_windows_max_rows must be 160");

            // Pre-populate shared 260-token prefix on seqs 0..9 and pre-cover seq 10 (no CoW) for read(264).
            for (Engine* e : {eg.get(), ee.get()}) {
                e->bind(0);
                e->reset();
                CHECK(e->read(pfx.data(), (int) pfx.size()), "Track2-4c pfx read");
                e->end_read();
                e->copy_seq_many(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
            }
            std::vector<int32_t> p264(264);
            for (size_t i = 0; i < p264.size(); ++i) p264[i] = (int32_t) ((i * 23 + 11) % (V - 2) + 1);
            eg->bind(10);
            eg->reset();
            CHECK(eg->read(p264.data(), (int) p264.size()), "Track2-4c seq10 pre-cover read(264)");
            eg->end_read();
            eg->reset();

            auto fill_toks = [&](int n_seqs, int m, int salt) {
                std::vector<int32_t> t((size_t) n_seqs * (size_t) m);
                for (int i = 0; i < n_seqs; ++i) {
                    for (int j = 0; j < m; ++j) {
                        t[(size_t) (i * m + j)] = (int32_t) (((i + 1) * 37 + j * 17 + salt) % (V - 2) + 1);
                    }
                }
                return t;
            };
            auto diff_logits = [&](const Engine& a, const Engine& b, int total_r) {
                float worst = 0.0f;
                for (int r = 0; r < total_r; ++r) {
                    const float* la = a.logits_of(r);
                    const float* lb = b.logits_of(r);
                    for (int v = 0; v < V; ++v) worst = std::max(worst, std::fabs(la[v] - lb[v]));
                }
                return worst;
            };

            const int seqs6[6] = {0, 1, 2, 3, 4, 5};
            const int cnts6[6] = {16, 16, 16, 16, 16, 16};
            const int kept6[6] = {2, 2, 2, 2, 2, 2};
            const int seqs4[4] = {6, 7, 8, 9};
            const int cnts4[4] = {16, 16, 16, 16};
            const int kept4[4] = {1, 1, 1, 1};
            const int seqs10[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
            const int cnts10[10] = {16, 16, 16, 16, 16, 16, 16, 16, 16, 16};
            const int kept10[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

            // Step A: Capture R=96 (6x16) quantized CUDA Graph and compare against eager.
            const auto t96_a = fill_toks(6, 16, 101);
            eg->step_windows(seqs6, t96_a.data(), cnts6, 6, nullptr);
            CHECK(eg->last_step_recorded(), "Track2-4c R=96 first call must record CUDA Graph");
            ee->step_windows(seqs6, t96_a.data(), cnts6, 6, nullptr);
            worst_q8_r96_cap = diff_logits(*eg, *ee, 96);
            CHECK(worst_q8_r96_cap < 1e-4f, "Track2-4c Q8 R=96 capture parity exceeded 1e-4");
            eg->keep_step(kept6);
            ee->keep_step(kept6);

            // Step B: Overwrite Mmq::Ctx::bounds_host via R=64, R=160, and read(264) (> kUnitBoundsCap=256).
            const auto t64 = fill_toks(4, 16, 202);
            eg->step_windows(seqs4, t64.data(), cnts4, 4, nullptr);
            ee->step_windows(seqs4, t64.data(), cnts4, 4, nullptr);
            eg->keep_step(kept4);
            ee->keep_step(kept4);

            const auto t160_a = fill_toks(10, 16, 303);
            eg->step_windows(seqs10, t160_a.data(), cnts10, 10, nullptr);
            CHECK(eg->last_step_recorded(), "Track2-4c R=160 first call must record CUDA Graph");
            ee->step_windows(seqs10, t160_a.data(), cnts10, 10, nullptr);
            CHECK(diff_logits(*eg, *ee, 160) < 1e-4f, "Track2-4c Q8 R=160 capture parity exceeded 1e-4");
            eg->keep_step(kept10);
            ee->keep_step(kept10);

            // read(264) on pre-covered CoW-free seq 10 overwrites both c.bounds_host[1]=264 and device c.bounds!
            eg->bind(10);
            CHECK(eg->read(p264.data(), (int) p264.size()), "Track2-4c seq10 overwrite read(264)");
            eg->end_read();

            // Step C: Replay cached R=96 graph on fresh tokens and verify parity vs eager.
            const auto t96_b = fill_toks(6, 16, 404);
            eg->step_windows(seqs6, t96_b.data(), cnts6, 6, nullptr);
            CHECK(!eg->last_step_recorded(), "Track2-4c R=96 second call must replay cached CUDA Graph");
            ee->step_windows(seqs6, t96_b.data(), cnts6, 6, nullptr);
            worst_q8_r96_rep = diff_logits(*eg, *ee, 96);
            CHECK(worst_q8_r96_rep < 1e-4f, "Track2-4c Q8 R=96 graph replay corrupted after bounds_host overwrite");
            eg->keep_step(kept6);
            ee->keep_step(kept6);

            // Step D: Replay cached R=160 graph on fresh tokens too.
            const auto t160_b = fill_toks(10, 16, 505);
            eg->step_windows(seqs10, t160_b.data(), cnts10, 10, nullptr);
            CHECK(!eg->last_step_recorded(), "Track2-4c R=160 second call must replay cached CUDA Graph");
            ee->step_windows(seqs10, t160_b.data(), cnts10, 10, nullptr);
            worst_q8_r160_rep = diff_logits(*eg, *ee, 160);
            CHECK(worst_q8_r160_rep < 1e-4f, "Track2-4c Q8 R=160 graph replay corrupted after bounds_host overwrite");
            eg->keep_step(kept10);
            ee->keep_step(kept10);
        }

        std::printf("  [Track2-4 Q4_K defaults + step_windows(m=16,R=128)=%.3e + W=15 + tree9 throw + solo40=%.3e + Q8_mmq_graph(r96=%.3e/%.3e,r160=%.3e)] PASS\n",
                    worst_r128, worst_solo40, worst_q8_r96_cap, worst_q8_r96_rep, worst_q8_r160_rep);
    }
}

#endif

void run_all([[maybe_unused]] const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    test_wave2_track1_df2_coread_and_mid_read_cache(tmp);
    test_wave2_track2_r256_cascade_and_batch_df2(tmp);
#else
    std::printf("[Wave 2 T1/T2] SKIP (non-CUDA build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_wave2_t12_test", run_all);
}
