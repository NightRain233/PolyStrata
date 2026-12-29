// src/poly/muse_glimmer_wavea_df2_test.cpp - Wave A sm121 SOTA unit/GPU checks
// (no_streamk selector, batch_dense_solo_piece_max, attn_rows chunking, NVFP4 min_rows/gu_tile_n,
// wide_fast_n64_gt32) and Track 4 CUDA Batched block_size=16 DFlash-2 multi-slot parity.
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_slice.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "cuda_hw_topo.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_d128.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "wide_mmvq.hpp"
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
namespace kernels = strata::kernels;
#endif

void test_wave_a_sm121_sota([[maybe_unused]] const std::string& tmp) {
    std::printf("[WaveA] sm121-gb10-128g-uma SOTA checks (no_streamk, gu_tile_n, min_rows, solo_piece/byield, R>32 & m>16 chunk, n64_gt32)...\n");

    // 1. no_streamk deterministic candidate selection logic (non-timed 4-pass + timed up to 6 sk >= 0).
    {
        using nvfp4_prefill::Nvfp4AlgoCand;
        using nvfp4_prefill::select_nvfp4_fallback_algo_index;
        using nvfp4_prefill::collect_nvfp4_no_streamk_timed_indices;

        // Mirrors Gate 0-1B sm_121a heuristic list: cand[0..1] ws==0 sk==-2, cand[2..3] ws>0 sk==1, cand[4] ws==0 sk==1.
        const Nvfp4AlgoCand cands[6] = {
            {true, 0u, -2},
            {true, 0u, -2},
            {true, 4096u, 1},
            {true, 8192u, 1},
            {true, 0u, 1},
            {true, 0u, 0},
        };
        CHECK(select_nvfp4_fallback_algo_index(cands, 6, 32u << 20, /*no_streamk=*/false) == 0,
              "WaveA legacy fallback must preserve first ws==0 candidate");
        CHECK(select_nvfp4_fallback_algo_index(cands, 6, 32u << 20, /*no_streamk=*/true) == 4,
              "WaveA no_streamk Pass 0 must select ws==0 && sk==1 (cand[4]) over sk==-2");

        // Pass 1: ws==0 && sk>=0 (sk==0) beats ws==0 && sk==-2 when no ws==0 && sk==1 exists.
        const Nvfp4AlgoCand pass1[4] = {
            {true, 0u, -2},
            {true, 4096u, 1},
            {true, 0u, 0},
            {true, 0u, -1},
        };
        CHECK(select_nvfp4_fallback_algo_index(pass1, 4, 32u << 20, true) == 2,
              "WaveA no_streamk Pass 1 must select ws==0 && sk>=0");

        // Pass 2: ws==0 (even sk==-2) beats ws>0 when no non-negative ws==0 exists.
        const Nvfp4AlgoCand pass2[3] = {
            {true, 4096u, 1},
            {true, 0u, -2},
            {true, 8192u, 1},
        };
        CHECK(select_nvfp4_fallback_algo_index(pass2, 3, 32u << 20, true) == 1,
              "WaveA no_streamk Pass 2 must select ws==0");

        // Pass 3: any valid ws <= ws_bytes when no ws==0 exists.
        const Nvfp4AlgoCand pass3[3] = {
            {true, 64u << 20, 1},  // exceeds ws_bytes
            {false, 0u, 1},        // invalid
            {true, 4096u, 1},      // valid
        };
        CHECK(select_nvfp4_fallback_algo_index(pass3, 3, 32u << 20, true) == 2,
              "WaveA no_streamk Pass 3 must select valid ws <= ws_bytes");

        // Timed collector: skips cand[0..1] (sk < 0) and collects all 4 sk >= 0 candidates (up to 6).
        int order[6] = {};
        const int n_ord = collect_nvfp4_no_streamk_timed_indices(cands, 6, 32u << 20, order, 6);
        CHECK(n_ord == 4 && order[0] == 2 && order[1] == 3 && order[2] == 4 && order[3] == 5,
              "WaveA no_streamk timed collector must skip sk<0 and include cand[4] past index 2");

        // Timed collector fallback when ALL valid candidates have sk < 0: keeps them rather than returning 0.
        const Nvfp4AlgoCand all_neg[2] = {{true, 0u, -2}, {true, 4096u, -1}};
        const int n_neg = collect_nvfp4_no_streamk_timed_indices(all_neg, 2, 32u << 20, order, 6);
        CHECK(n_neg == 2 && order[0] == 0 && order[1] == 1,
              "WaveA no_streamk timed collector must fall back to sk<0 if no sk>=0 exists");
        std::printf("  [WaveA-1 no_streamk selection logic] PASS\n");
    }

    // 2. kBatchDenseSoloPieceMax solo-vs-busy policy + opt-in allow_solo_full_piece + BYIELD yield_min.
    {
        // Default / non-sm121 / AT=0 (allow_solo_full_piece=false): exact legacy 512 cap even when idle.
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 0, 0, false) == 512,
              "WaveA allow_solo_full_piece=false must preserve legacy 512 cap");
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 256, 0, 0, false) == 256,
              "WaveA allow_solo_full_piece=false must respect max_rows < 512");
        // Opt-in solo dense request under --batch 64 (0 active writers, 0 queued waiters): full prompt_batch (0 -> max_rows).
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 0, 0, true) == 0,
              "WaveA solo dense --batch 64 with allow_solo_full_piece=true and no writers/waiters must not clamp to 512");
        // Busy: another sequence actively writing -> clamp to 512.
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 1, 0, true) == 512,
              "WaveA busy dense --batch with active_writers>0 must clamp to 512");
        // Busy: another sequence queued -> clamp to 512.
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 0, 1, true) == 512,
              "WaveA busy dense --batch with queued_waiters>0 must clamp to 512");
        // Busy with max_rows < 512 -> clamp to max_rows.
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 256, 0, 1, true) == 256,
              "WaveA busy dense clamp must respect max_rows < 512");
        // Single-sequence (--batch 0 / sequences <= 1) -> never clamps.
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 1, 4096, 0, 2, true) == 0,
              "WaveA sequences <= 1 must never clamp solo piece");
        CHECK(batch_dense_solo_piece_max(0, false, false, true, 1, 4096, 0, 0, false) == 0,
              "WaveA sequences <= 1 must never clamp solo piece (legacy)");
        // MoE (is_dense == false) -> never clamps.
        CHECK(batch_dense_solo_piece_max(0, false, false, false, 65, 4096, 1, 2, true) == 0,
              "WaveA non-dense MoE must never clamp via dense solo cap");
        // Existing non-zero pmax / preempt_writing / piece_was_no_preempt -> preserved.
        CHECK(batch_dense_solo_piece_max(256, false, false, true, 65, 4096, 0, 0, true) == 256,
              "WaveA existing non-zero pmax must be preserved");
        CHECK(batch_dense_solo_piece_max(0, true, false, true, 65, 4096, 1, 1, true) == 0,
              "WaveA preempt_writing=true must bypass solo cap");
        CHECK(batch_dense_solo_piece_max(0, false, true, true, 65, 4096, 1, 1, true) == 0,
              "WaveA piece_was_no_preempt=true must bypass solo cap");

        // BYIELD yield_min calculation: prevents dropping BYIELD in [512, max_rows-1] when solo full-piece is active.
        PrefillSliceConfig cfg_off{};
        PrefillSliceController ctrl_off(cfg_off);
        CHECK(batch_byield_min_remaining(ctrl_off, 0, 4096, true, true, true) == 512,
              "WaveA dense solo full-piece BYIELD yield_min must clamp to 512");
        CHECK(batch_byield_min_remaining(ctrl_off, 0, 256, true, true, true) == 256,
              "WaveA dense solo full-piece BYIELD yield_min must respect max_rows < 512");
        CHECK(batch_byield_min_remaining(ctrl_off, 512, 4096, true, true, true) == 512,
              "WaveA explicit piece_max=512 BYIELD yield_min stays 512");
        CHECK(batch_byield_min_remaining(ctrl_off, 0, 4096, false, true, true) == 4096,
              "WaveA MoE BYIELD yield_min stays max_rows");
        CHECK(batch_byield_min_remaining(ctrl_off, 0, 4096, true, false, true) == 4096,
              "WaveA --batch 0 BYIELD yield_min stays max_rows");
        PrefillSliceConfig cfg_on{};
        cfg_on.enabled = true;
        PrefillSliceController ctrl_on(cfg_on);
        CHECK(batch_byield_min_remaining(ctrl_on, 0, 4096, true, true, true) == 512,
              "WaveA mixed_batch dense solo full-piece BYIELD yield_min must clamp to 512");
        CHECK(batch_byield_min_remaining(ctrl_on, 0, 64, true, true, true) == 128,
              "WaveA mixed_batch max_rows=64 BYIELD yield_min must respect 128 floor");
        std::printf("  [WaveA-2 batch_dense_solo_piece_max & BYIELD yield_min policy] PASS\n");
    }

    // 3. next_attn_rows_chunk_end() boundary invariants (never split contiguous run <= 32; slice > 32 runs).
    {
        struct SimRow {
            int seq;
            int64_t pos;
        };
        // 3a. n <= 32 -> single chunk.
        std::vector<SimRow> r16;
        for (int i = 0; i < 16; ++i) r16.push_back({i, 10});
        CHECK(next_attn_rows_chunk_end(r16.data(), 16, 0, 32) == 16, "WaveA n<=32 single chunk");

        // 3b. n = 64 distinct seqs -> [0,32) + [32,64).
        std::vector<SimRow> r64;
        for (int i = 0; i < 64; ++i) r64.push_back({i, 100});
        CHECK(next_attn_rows_chunk_end(r64.data(), 64, 0, 32) == 32, "WaveA n=64 chunk 0");
        CHECK(next_attn_rows_chunk_end(r64.data(), 64, 32, 32) == 64, "WaveA n=64 chunk 1");

        // 3c. 30 single-token seqs + 1 four-token run -> [0,30) + [30,34) (run intact!).
        std::vector<SimRow> r34;
        for (int i = 0; i < 30; ++i) r34.push_back({i, 50});
        for (int t = 0; t < 4; ++t) r34.push_back({30, 50 + t});
        CHECK(next_attn_rows_chunk_end(r34.data(), 34, 0, 32) == 30,
              "WaveA chunker must stop before 4-tok run crossing 32 boundary");
        CHECK(next_attn_rows_chunk_end(r34.data(), 34, 30, 32) == 34,
              "WaveA chunker must keep 4-tok run intact in next chunk");

        // 3d. Single 40-token run + 5 single-token seqs -> [0,32) + [32,45).
        std::vector<SimRow> r45;
        for (int t = 0; t < 40; ++t) r45.push_back({0, 10 + t});
        for (int i = 1; i <= 5; ++i) r45.push_back({i, 20});
        CHECK(next_attn_rows_chunk_end(r45.data(), 45, 0, 32) == 32,
              "WaveA oversized run (>32) must slice at max_chunk=32");
        CHECK(next_attn_rows_chunk_end(r45.data(), 45, 32, 32) == 45,
              "WaveA tail of oversized run + trailing seqs fit in next chunk");
        std::printf("  [WaveA-3a next_attn_rows_chunk_end invariants] PASS\n");
    }

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    // 3e. Live GPU R = 40 (> RowCaches::kMax == 32) attn_rows CoW + Cascade parity (Q8_0 & NVFP4).
    if (p15_cuda_sm80_ok()) {
        MuseP15OverrideGuard guard;
        const MuseSpec sp = make_p15_muse_spec();
        const MuseWeights w = generate_muse_weights(sp, 8121u);
        const std::string gguf = join_path(tmp, "muse_wavea_r40.gguf");
        write_muse_gguf(gguf, w);

        constexpr int kBatchN = 40;  // > RowCaches::kMax (32), forces chunking (32 + 8)
        std::vector<int32_t> pfx(256);
        for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) ((i * 7 + 3) % (sp.n_vocab - 2) + 1);
        std::vector<int32_t> step_toks(kBatchN);
        std::vector<int> seq_ids(kBatchN);
        for (int i = 0; i < kBatchN; ++i) {
            seq_ids[(size_t) i] = i + 1;
            step_toks[(size_t) i] = (int32_t) ((i * 11 + 5) % (sp.n_vocab - 2) + 1);
        }

        for (KvFmt kv_fmt : {KvFmt::kQ8_0, KvFmt::kNvfp4}) {
            MuseGlimmer::set_kv_cow_for_test(1);
            set_muse_cascade_attn_for_test(1);
            muse_nvfp4_d128::set_enabled_for_test(1);

            Options opt;
            opt.model = gguf;
            opt.max_context = 512;
            opt.prompt_batch = 256;
            opt.batch = kBatchN;
            opt.kv_format = kv_fmt;
            opt.kv_grow = true;
            opt.graphs = false;

            auto e_batch = Engine::open(opt);
            e_batch->bind(0);
            e_batch->eval(pfx.data(), (int) pfx.size(), false);
            const uint64_t slab_id = e_batch->capture_kv_cow_prefix(256, 256, nullptr);
            CHECK(slab_id > 0, "WaveA R=40 capture_kv_cow_prefix failed");
            e_batch->copy_seq_many(0, seq_ids);
            e_batch->step(seq_ids.data(), step_toks.data(), kBatchN);

            // Spot-check first (chunk 0), boundary (row 31 & 32), and last (chunk 1) sequences vs solo eval().
            Options opt_solo = opt;
            opt_solo.batch = 0;
            MuseGlimmer::set_kv_cow_for_test(0);
            set_muse_cascade_attn_for_test(0);
            auto e_solo = Engine::open(opt_solo);

            float worst_diff = 0.0f;
            for (int idx : {0, 15, 31, 32, 39}) {
                e_solo->reset();
                e_solo->eval(pfx.data(), (int) pfx.size(), false);
                e_solo->eval(&step_toks[(size_t) idx], 1, true);
                const float* ref_l = e_solo->logits();
                const float* got_l = e_batch->logits_of(idx);
                for (int v = 0; v < sp.n_vocab; ++v) {
                    worst_diff = std::max(worst_diff, std::fabs(got_l[v] - ref_l[v]));
                }
            }
            CHECK(worst_diff <= 2e-2f, "WaveA R=40 chunked attn_rows logits diverged from solo reference");
            std::printf("  [WaveA-3b live GPU R=%d attn_rows chunk parity kv=%s] max_abs=%.3e PASS\n",
                        kBatchN, kv_fmt == KvFmt::kNvfp4 ? "nvfp4" : "q8_0", worst_diff);
        }

        // 3f. Live GPU contiguous Q8_0 CoW 2-segment runs with m = 20 (> 16 attend_g16_2seg limit) and
        //     m = 36 (> RowCaches::kMax == 32), exercising the 16-row attend_g16_2seg sub-chunking loop.
        {
            MuseGlimmer::set_kv_cow_for_test(1);
            set_muse_cascade_attn_for_test(1);

            Options opt;
            opt.model = gguf;
            opt.max_context = 512;
            opt.prompt_batch = 256;
            opt.batch = kBatchN;  // ensures at_rows >= 41 for m=36
            opt.kv_format = KvFmt::kQ8_0;
            opt.kv_grow = true;
            opt.graphs = false;

            auto e_cow = Engine::open(opt);
            e_cow->bind(0);
            e_cow->eval(pfx.data(), (int) pfx.size(), false);
            const uint64_t slab_id = e_cow->capture_kv_cow_prefix(256, 256, nullptr);
            CHECK(slab_id > 0, "WaveA-3f capture_kv_cow_prefix failed");
            const std::vector<int> fork_seqs = {1, 2};
            e_cow->copy_seq_many(0, fork_seqs);

            Options opt_solo = opt;
            opt_solo.batch = 0;
            MuseGlimmer::set_kv_cow_for_test(0);
            set_muse_cascade_attn_for_test(0);
            auto e_solo = Engine::open(opt_solo);

            // Re-enable CoW/Cascade for e_cow's attn_rows dispatch.
            MuseGlimmer::set_kv_cow_for_test(1);
            set_muse_cascade_attn_for_test(1);
            auto* mg_cow = dynamic_cast<MuseGlimmer*>(e_cow.get());
            CHECK(mg_cow != nullptr, "WaveA-3f expected MuseGlimmer engine");

            const int test_ms[2] = {20, 36};
            for (int ti = 0; ti < 2; ++ti) {
                const int run_m = test_ms[ti];
                std::vector<int32_t> run_toks((size_t) run_m);
                for (int t = 0; t < run_m; ++t) {
                    run_toks[(size_t) t] = (int32_t) ((t * 13 + ti * 17 + 7) % (sp.n_vocab - 2) + 1);
                }
                std::vector<float> got_l;
                SaveExtraOnlyTestAccess::eval_attn_rows_contig(*mg_cow, fork_seqs[(size_t) ti], run_toks.data(), run_m,
                                                               got_l);

                e_solo->reset();
                e_solo->eval(pfx.data(), (int) pfx.size(), false);
                e_solo->eval(run_toks.data(), run_m, true);
                const float* ref_l = e_solo->logits();
                float max_d = 0.0f;
                for (int v = 0; v < sp.n_vocab; ++v) {
                    CHECK(std::isfinite(got_l[(size_t) v]), "WaveA-3f non-finite logit");
                    max_d = std::max(max_d, std::fabs(got_l[(size_t) v] - ref_l[v]));
                }
                CHECK(max_d <= 2e-2f, "WaveA-3f contiguous m>16 Q8_0 CoW 2-seg run diverged from solo reference");
                std::printf("  [WaveA-3f live GPU Q8_0 CoW 2-seg contig m=%d] max_abs=%.3e PASS\n", run_m, max_d);
            }
        }
    }

    // 4. Live GPU NVFP4 gu_tile_n=4096 vs full-N numerical parity & nvfp4_min_rows=128 (Blackwell sm_120+).
    if (nvfp4_prefill::device_supported()) {
        struct WaveANvfp4Guard {
            ~WaveANvfp4Guard() {
                nvfp4_prefill::set_nvfp4_no_streamk_override(-1);
                nvfp4_prefill::set_nvfp4_gu_tile_n_override(-1);
                nvfp4_prefill::set_nvfp4_min_rows_override(-1);
                nvfp4_prefill::set_nvfp4_override(-1);
                nvfp4_prefill::release_all();
            }
        } nv4_guard;

        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "WaveA create stream");

        // 4a. nvfp4_min_rows=128 takes() / min_rows_active() / preallocate(128, ...) gating + execution at rows=128,200.
        nvfp4_prefill::set_nvfp4_override(0);
        nvfp4_prefill::set_nvfp4_min_rows_override(128);
        CHECK(!nvfp4_prefill::takes(12, 512, 256, 128), "WaveA disabled nvfp4_prefill must reject rows=128 even when min_rows=128");
        CHECK(nvfp4_prefill::min_rows_active() == 256, "WaveA disabled nvfp4_prefill min_rows_active() must stay 256");
        nvfp4_prefill::set_nvfp4_override(1);
        CHECK(nvfp4_prefill::takes(12, 512, 256, 128), "WaveA NVFP4 min_rows=128 must accept rows=128");
        CHECK(nvfp4_prefill::min_rows_active() == 128, "WaveA NVFP4 min_rows_active() must be 128");
        CHECK(!nvfp4_prefill::takes(12, 512, 256, 127), "WaveA NVFP4 min_rows=128 must reject rows=127");
        CHECK(nvfp4_prefill::preallocate(128, 512, 256, st), "WaveA preallocate(128, ...) must succeed when min_rows=128");
        nvfp4_prefill::set_nvfp4_min_rows_override(0);
        CHECK(!nvfp4_prefill::takes(12, 512, 256, 128), "WaveA NVFP4 min_rows=0 must restore default 256");
        CHECK(nvfp4_prefill::min_rows_active() == 256, "WaveA NVFP4 min_rows=0 must restore min_rows_active() == 256");
        CHECK(!nvfp4_prefill::preallocate(128, 512, 256, st),
              "WaveA preallocate(128, ...) must decline when min_rows=0 (default 256)");

        // Execute NVFP4 run() at rows=128 and rows=200 vs FP32 CPU reference.
        nvfp4_prefill::set_nvfp4_min_rows_override(128);
        nvfp4_prefill::set_nvfp4_no_streamk_override(1);
        {
            constexpr int kK = 512, kN = 256, kMaxR = 200;
            const auto x_h = make_weights((size_t) kMaxR * kK, 8801u, 1.0f);
            const auto w_b = make_kquant_bytes(12, kN, kK, 8802u);
            std::vector<float> w_f32((size_t) kN * kK), rtmp;
            for (int r = 0; r < kN; ++r) {
                dequant_row_cpu(12, w_b.data(), r, kK, rtmp);
                std::memcpy(w_f32.data() + (size_t) r * kK, rtmp.data(), kK * sizeof(float));
            }
            float *d_x = nullptr, *d_y = nullptr;
            void* d_w = nullptr;
            CHECK(cudaMalloc(&d_x, x_h.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y, (size_t) kMaxR * kN * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_w, w_b.size()) == cudaSuccess,
                  "WaveA min_rows alloc");
            CHECK(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_w, w_b.data(), w_b.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "WaveA min_rows copy");
            double worst_cos = 1.0;
            for (int rows : {128, 200}) {
                CHECK(nvfp4_prefill::run(12, d_w, d_x, d_y, kK, kN, rows, st, 0, 1.0f),
                      "WaveA NVFP4 run() failed at rows=128/200");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "WaveA min_rows sync");
                std::vector<float> hy((size_t) rows * kN);
                CHECK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "WaveA min_rows d2h");
                double dot = 0.0, ng = 0.0, nr = 0.0;
                for (int t = 0; t < rows; ++t) {
                    for (int n = 0; n < kN; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < kK; ++k) {
                            acc += (double) x_h[(size_t) t * kK + k] * (double) w_f32[(size_t) n * kK + k];
                        }
                        const double g = (double) hy[(size_t) t * kN + n];
                        dot += g * acc;
                        ng += g * g;
                        nr += acc * acc;
                    }
                }
                const double cs = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
                worst_cos = std::min(worst_cos, cs);
                CHECK(cs >= 0.98, "WaveA NVFP4 rows=128/200 cos_sim below 0.98");
            }
            (void) cudaFree(d_w);
            (void) cudaFree(d_y);
            (void) cudaFree(d_x);
            std::printf("  [WaveA-4a NVFP4 min_rows=128 (rows=128,200) + no_streamk] min_cos=%.6f PASS\n", worst_cos);
        }

        // 4b. NVFP4 gate/up N-strip tiling (gu_tile_n=4096) vs full-N (gu_tile_n=0) numerical parity
        //     on BOTH divisible (n_ff=16384 = 4x4096) and remainder (n_ff=17408 = 4x4096 + 1024) shapes at M=2048.
        {
            constexpr int kRows = 2048;
            constexpr int kIn = 512;
            constexpr int kOut = 512;
            const auto x_h = make_weights((size_t) kRows * kIn, 8810u, 0.5f);
            float *d_x = nullptr, *d_y_full = nullptr, *d_y_strip = nullptr;
            CHECK(cudaMalloc(&d_x, x_h.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y_full, (size_t) kRows * kOut * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y_strip, (size_t) kRows * kOut * sizeof(float)) == cudaSuccess,
                  "WaveA gu_tile alloc xy");
            CHECK(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "WaveA gu_tile cp x");

            for (int n_ff : {16384, 17408}) {
                const auto wg = make_kquant_bytes(12, n_ff, kIn, 8820u + (uint32_t) n_ff);
                const auto wu = make_kquant_bytes(12, n_ff, kIn, 8830u + (uint32_t) n_ff);
                const auto wd = make_kquant_bytes(12, kOut, n_ff, 8840u + (uint32_t) n_ff);
                const size_t gu_bytes = (size_t) kRows * (size_t) n_ff * sizeof(uint16_t);
                void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_gs = nullptr, *d_us = nullptr;
                CHECK(cudaMalloc(&d_wg, wg.size()) == cudaSuccess && cudaMalloc(&d_wu, wu.size()) == cudaSuccess &&
                          cudaMalloc(&d_wd, wd.size()) == cudaSuccess && cudaMalloc(&d_gs, gu_bytes) == cudaSuccess &&
                          cudaMalloc(&d_us, gu_bytes) == cudaSuccess,
                      "WaveA gu_tile alloc ffn");
                CHECK(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "WaveA gu_tile cp ffn");

                nvfp4_prefill::set_nvfp4_gu_tile_n_override(0);
                CHECK(nvfp4_prefill::run_ffn_swiglu(12, d_wg, 1.0f, 12, d_wu, 1.0f, 12, d_wd, 1.0f, d_x, d_gs, gu_bytes,
                                                    d_us, gu_bytes, d_y_full, kIn, n_ff, kOut, kRows, st, 0),
                      "WaveA run_ffn_swiglu full-N failed");
                nvfp4_prefill::set_nvfp4_gu_tile_n_override(4096);
                CHECK(nvfp4_prefill::run_ffn_swiglu(12, d_wg, 1.0f, 12, d_wu, 1.0f, 12, d_wd, 1.0f, d_x, d_gs, gu_bytes,
                                                    d_us, gu_bytes, d_y_strip, kIn, n_ff, kOut, kRows, st, 0),
                      "WaveA run_ffn_swiglu gu_tile_n=4096 failed");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "WaveA gu_tile sync");

                std::vector<float> h_full((size_t) kRows * kOut), h_strip((size_t) kRows * kOut);
                CHECK(cudaMemcpy(h_full.data(), d_y_full, h_full.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess &&
                          cudaMemcpy(h_strip.data(), d_y_strip, h_strip.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost) == cudaSuccess,
                      "WaveA gu_tile d2h");

                double dot = 0.0, nf = 0.0, ns = 0.0;
                float max_abs = 0.0f;
                for (size_t i = 0; i < h_full.size(); ++i) {
                    const double a = h_full[i], b = h_strip[i];
                    CHECK(std::isfinite(a) && std::isfinite(b), "WaveA gu_tile non-finite output");
                    dot += a * b;
                    nf += a * a;
                    ns += b * b;
                    max_abs = std::max(max_abs, std::fabs(h_full[i] - h_strip[i]));
                }
                const double cos_s = (nf > 0.0 && ns > 0.0) ? (dot / (std::sqrt(nf) * std::sqrt(ns))) : 0.0;
                CHECK(cos_s >= 0.9999, "WaveA gu_tile_n=4096 vs full-N cos_sim below 0.9999");
                std::printf("  [WaveA-4b NVFP4 gu_tile_n=4096 vs full-N (M=%d, N=%d)] cos=%.6f max_abs=%.3e PASS\n",
                            kRows, n_ff, cos_s, max_abs);

                (void) cudaFree(d_us);
                (void) cudaFree(d_gs);
                (void) cudaFree(d_wd);
                (void) cudaFree(d_wu);
                (void) cudaFree(d_wg);
            }
            (void) cudaFree(d_y_strip);
            (void) cudaFree(d_y_full);
            (void) cudaFree(d_x);
        }

        // 4c. NVFP4 nvfp4_prefill::run() with gu_tile_n=4096 vs full-N on BOTH even (M=2048) and odd-row
        //     (M=2050, single_bf16_pass + N-strip) shapes for N=16384 and remainder N=17408.
        {
            constexpr int kMaxRows = 2050;
            constexpr int kIn = 512;
            const auto x_h = make_weights((size_t) kMaxRows * kIn, 8855u, 0.5f);
            float* d_x = nullptr;
            CHECK(cudaMalloc(&d_x, x_h.size() * sizeof(float)) == cudaSuccess &&
                      cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "WaveA-4c alloc/cp x");

            for (int n_out : {16384, 17408}) {
                const auto w_b = make_kquant_bytes(12, n_out, kIn, 8865u + (uint32_t) n_out);
                void* d_w = nullptr;
                float *d_y_full = nullptr, *d_y_strip = nullptr;
                const size_t y_elems = (size_t) kMaxRows * (size_t) n_out;
                CHECK(cudaMalloc(&d_w, w_b.size()) == cudaSuccess &&
                          cudaMalloc(&d_y_full, y_elems * sizeof(float)) == cudaSuccess &&
                          cudaMalloc(&d_y_strip, y_elems * sizeof(float)) == cudaSuccess &&
                          cudaMemcpy(d_w, w_b.data(), w_b.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                      "WaveA-4c alloc/cp wy");

                for (int rows : {2048, 2050}) {
                    nvfp4_prefill::set_nvfp4_gu_tile_n_override(0);
                    CHECK(nvfp4_prefill::run(12, d_w, d_x, d_y_full, kIn, n_out, rows, st, 0, 1.0f),
                          "WaveA-4c run() full-N failed");
                    nvfp4_prefill::set_nvfp4_gu_tile_n_override(4096);
                    CHECK(nvfp4_prefill::run(12, d_w, d_x, d_y_strip, kIn, n_out, rows, st, 0, 1.0f),
                          "WaveA-4c run() gu_tile_n=4096 failed");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "WaveA-4c sync");

                    const size_t cur_elems = (size_t) rows * (size_t) n_out;
                    std::vector<float> h_full(cur_elems), h_strip(cur_elems);
                    CHECK(cudaMemcpy(h_full.data(), d_y_full, cur_elems * sizeof(float), cudaMemcpyDeviceToHost) ==
                                  cudaSuccess &&
                              cudaMemcpy(h_strip.data(), d_y_strip, cur_elems * sizeof(float),
                                         cudaMemcpyDeviceToHost) == cudaSuccess,
                          "WaveA-4c d2h");

                    double dot = 0.0, nf = 0.0, ns = 0.0;
                    float max_abs = 0.0f;
                    for (size_t i = 0; i < cur_elems; ++i) {
                        const double a = h_full[i], b = h_strip[i];
                        CHECK(std::isfinite(a) && std::isfinite(b), "WaveA-4c non-finite output");
                        dot += a * b;
                        nf += a * a;
                        ns += b * b;
                        max_abs = std::max(max_abs, std::fabs(h_full[i] - h_strip[i]));
                    }
                    const double cos_s = (nf > 0.0 && ns > 0.0) ? (dot / (std::sqrt(nf) * std::sqrt(ns))) : 0.0;
                    CHECK(cos_s >= 0.9999, "WaveA-4c run() gu_tile_n=4096 vs full-N cos_sim below 0.9999");
                    std::printf("  [WaveA-4c NVFP4 run() gu_tile_n=4096 vs full-N (M=%d, N=%d)] cos=%.6f max_abs=%.3e PASS\n",
                                rows, n_out, cos_s, max_abs);
                }
                (void) cudaFree(d_y_strip);
                (void) cudaFree(d_y_full);
                (void) cudaFree(d_w);
            }
            (void) cudaFree(d_x);
        }
        (void) cudaStreamDestroy(st);
    } else {
        std::printf("  [WaveA-4 NVFP4 gu_tile_n / min_rows] SKIP (non-Blackwell GPU)\n");
    }

    // 5. wide_fast_n64_gt32 parity: ncols=32 stays bit-identical to N32, ncols=64 matches N32 via 1-pass NTILES=8.
    if (wide_mmvq::device_supported()) {
        struct Gt32Guard {
            ~Gt32Guard() {
                wide_mmvq::set_fast_wide_override(-1);
                wide_mmvq::wide_fast_n64_override(-1);
                wide_mmvq::wide_fast_n64_gt32_override(-1);
            }
        } gt32_guard;
        constexpr int kIn = 512, kOut = 2048;  // kOut/16 = 128 CTAs >= sm_count on GB10 (48)
        const auto w_b = make_kquant_bytes(12, kOut, kIn, 8860u);
        const int blocks_k = kIn / 32;
        const size_t x_q8_bytes = (size_t) 64 * (size_t) blocks_k * 36u;
        std::vector<uint8_t> h_xq(x_q8_bytes);
        uint32_t rng = 8861u;
        for (int c = 0; c < 64; ++c) {
            for (int b = 0; b < blocks_k; ++b) {
                uint8_t* p = h_xq.data() + ((size_t) c * blocks_k + b) * 36u;
                // half2 (d, s) at offset 0..3: set d=0.015625 (0x2200), s=0.0 (0x0000)
                const uint16_t d_h = 0x2200u;
                const uint16_t s_h = 0x0000u;
                std::memcpy(p + 0, &d_h, 2);
                std::memcpy(p + 2, &s_h, 2);
                for (int k = 0; k < 32; ++k) {
                    rng = rng * 1664525u + 1013904223u;
                    p[4 + k] = (uint8_t) ((int8_t) ((int) (rng >> 26) - 32));
                }
            }
        }
        void *d_w = nullptr, *d_xq = nullptr;
        float *d_y0 = nullptr, *d_y1 = nullptr;
        CHECK(cudaMalloc(&d_w, w_b.size()) == cudaSuccess && cudaMalloc(&d_xq, x_q8_bytes) == cudaSuccess &&
                  cudaMalloc(&d_y0, (size_t) 64 * kOut * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_y1, (size_t) 64 * kOut * sizeof(float)) == cudaSuccess,
              "WaveA gt32 alloc");
        CHECK(cudaMemcpy(d_w, w_b.data(), w_b.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_xq, h_xq.data(), x_q8_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
              "WaveA gt32 cp");
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "WaveA gt32 stream");

        wide_mmvq::set_fast_wide_override(1);
        wide_mmvq::wide_fast_n64_override(0);
        for (int ncols : {32, 64}) {
            wide_mmvq::wide_fast_n64_gt32_override(0);
            CHECK(wide_mmvq::run(12, d_w, d_xq, d_y0, kIn, kOut, ncols, st), "WaveA gt32=0 run");
            wide_mmvq::wide_fast_n64_gt32_override(1);
            CHECK(wide_mmvq::run(12, d_w, d_xq, d_y1, kIn, kOut, ncols, st), "WaveA gt32=1 run");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "WaveA gt32 sync");
            std::vector<float> hy0((size_t) ncols * kOut), hy1((size_t) ncols * kOut);
            CHECK(cudaMemcpy(hy0.data(), d_y0, hy0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(hy1.data(), d_y1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "WaveA gt32 d2h");
            const float diff = max_abs_diff_f32(hy1, hy0);
            if (ncols == 32) {
                CHECK(diff == 0.0f, "WaveA gt32 must stay 0-ULP identical to N32 at ncols=32");
            } else {
                CHECK(diff <= 1e-4f, "WaveA gt32 ncols=64 diverged from N32");
            }
            std::printf("  [WaveA-5 wide_fast_n64_gt32 Q4_K ncols=%d] max_abs=%.3e PASS\n", ncols, diff);
        }
        (void) cudaStreamDestroy(st);
        (void) cudaFree(d_y1);
        (void) cudaFree(d_y0);
        (void) cudaFree(d_xq);
        (void) cudaFree(d_w);
    }
#endif
}


#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
void test_track4_cuda_batch_df2(const std::string& tmp) {
    std::printf("[Track4] CUDA Batched DFlash-2 block_size=16 (lazy 65 slots, C=1/2/4/8 parity, copy_slot_many, host snap, LRU eviction)...\n");

    constexpr int H = 512;
    constexpr int V = 512;
    constexpr int B = 16;
    const std::vector<int> taps = {0, 1};
    const int tap_n = (int) taps.size() * H;
    const std::string df_dir = join_path(tmp, "track4_df2_b16");
    build_synthetic_df2_dir(df_dir, H, V, B, taps, 9401u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                            /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

    // Deterministic F32 device token_embd & head weights shared by reference and batched drafters.
    const auto h_emb = make_weights((size_t) V * H, 9411u, 0.25f);
    const auto h_head = make_weights((size_t) V * H, 9412u, 0.15f);
    float* d_emb = nullptr;
    float* d_head = nullptr;
    CHECK(cudaMalloc((void**) &d_emb, h_emb.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &d_head, h_head.size() * sizeof(float)) == cudaSuccess,
          "Track4 alloc emb/head");
    CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_head, h_head.data(), h_head.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "Track4 cp emb/head");

    struct DevGuard {
        float* a = nullptr;
        float* b = nullptr;
        float* c = nullptr;
        ~DevGuard() {
            if (c) (void) cudaFree(c);
            if (b) (void) cudaFree(b);
            if (a) (void) cudaFree(a);
        }
    } dev_guard{d_emb, d_head, nullptr};

    auto open_df2 = [&](DFlash2Drafter& d) {
        std::string err;
        DFlash2Drafter::LoadOptions lo;
        lo.quant = DFlash2Drafter::WeightQuant::kBF16;
        CHECK(d.load(df_dir, 0, err, lo), ("Track4 df2 load failed: " + err).c_str());
        CHECK(d.bind_device_embed(d_emb, 0u, V, err), ("Track4 bind_device_embed failed: " + err).c_str());
        CHECK(d.bind_head(d_head, 0u, V, {}, err, 1.0f), ("Track4 bind_head failed: " + err).c_str());
        CHECK(d.prepare(d.landing(), err), ("Track4 prepare failed: " + err).c_str());
    };

    // 8 independent sequences with distinct prefix lengths, new-row counts (including 0 and 12 > 8), and anchors.
    constexpr int kSeqs = 8;
    const int lazy_slots[kSeqs] = {0, 5, 17, 24, 33, 45, 58, 63};
    const int pfx_lens[kSeqs] = {10, 13, 16, 19, 12, 22, 15, 18};
    const int new_lens[kSeqs] = {3, 0, 5, 12, 2, 4, 1, 6};  // sum = 33 <= 64 batch_landing_rows
    const int32_t anchors[kSeqs] = {7, 29, 61, 103, 149, 211, 307, 419};

    int total_pfx_rows = 0;
    int pfx_off[kSeqs] = {};
    int total_new_rows = 0;
    int new_off[kSeqs] = {};
    for (int s = 0; s < kSeqs; ++s) {
        pfx_off[s] = total_pfx_rows;
        total_pfx_rows += pfx_lens[s];
        new_off[s] = total_new_rows;
        total_new_rows += new_lens[s];
    }
    CHECK(total_new_rows <= 64, "Track4 total_new_rows must fit batch_landing");

    const auto h_pfx_taps = make_weights((size_t) total_pfx_rows * (size_t) tap_n, 9421u, 0.35f);
    const auto h_new_taps = make_weights((size_t) total_new_rows * (size_t) tap_n, 9422u, 0.35f);
    float* d_pfx_taps = nullptr;
    CHECK(cudaMalloc((void**) &d_pfx_taps, h_pfx_taps.size() * sizeof(float)) == cudaSuccess, "Track4 alloc pfx taps");
    dev_guard.c = d_pfx_taps;
    CHECK(cudaMemcpy(d_pfx_taps, h_pfx_taps.data(), h_pfx_taps.size() * sizeof(float), cudaMemcpyHostToDevice) ==
              cudaSuccess,
          "Track4 cp pfx taps");

    // Ground-truth solo reference for each sequence (both after prefix+new, and after prefix+new with n_new=0).
    DFlash2Drafter df_ref;
    open_df2(df_ref);
    int32_t ref_tok[kSeqs][15] = {};
    float ref_prob[kSeqs][15] = {};
    {
        std::string err;
        for (int s = 0; s < kSeqs; ++s) {
            df_ref.reset();
            CHECK(df_ref.context(d_pfx_taps + (size_t) pfx_off[s] * (size_t) tap_n, pfx_lens[s], 0, err),
                  ("Track4 ref context failed: " + err).c_str());
            if (new_lens[s] > 0) {
                CHECK(cudaMemcpy(df_ref.landing(),
                                 h_new_taps.data() + (size_t) new_off[s] * (size_t) tap_n,
                                 (size_t) new_lens[s] * (size_t) tap_n * sizeof(float),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                      "Track4 ref cp landing");
            }
            CHECK(df_ref.draft(new_lens[s] > 0 ? df_ref.landing() : nullptr,
                               new_lens[s], pfx_lens[s], anchors[s], ref_tok[s], ref_prob[s], err),
                  ("Track4 ref draft failed: " + err).c_str());
        }
    }

    // Track4-1: draft_batch() & draft_slots() exact parity across C = 1, 2, 4, 8 and nd = 5, 3 on non-contiguous lazy slots.
    DFlash2Drafter df;
    open_df2(df);
    CHECK(df.slot_ring_limit() == 65, "Track4 slot_ring_limit must be 65");
    CHECK(df.batch_landing_rows() == DFlash2Drafter::kBatchLandingRows,
          "Track4 batch_landing_rows must match DFlash2Drafter::kBatchLandingRows");
    CHECK(df.has_slot_ring(0) && !df.has_slot_ring(17) && !df.has_slot_ring(63),
          "Track4 lazy slots 1..64 must start unallocated");

    std::string err;
    float* d_bl = df.batch_landing(err);
    CHECK(d_bl != nullptr, ("Track4 batch_landing failed: " + err).c_str());
    CHECK(cudaMemcpy(d_bl, h_new_taps.data(), h_new_taps.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "Track4 cp batch_landing");

    const std::vector<std::vector<int>> cohorts = {
        {2},                        // C=1: lazy slot {17}
        {0, 7},                     // C=2: slots {0, 63}
        {0, 2, 4, 7},               // C=4: non-contiguous lazy slots {0, 17, 33, 63}
        {0, 1, 2, 3, 4, 5, 6, 7},   // C=8: all 8 slots {0, 5, 17, 24, 33, 45, 58, 63}
    };
    float worst_prob_diff = 0.0f;
    for (int nd : {5, 3}) {
        for (const auto& cohort : cohorts) {
            const int C = (int) cohort.size();
            // Reset and populate each slot's prefix before testing draft_batch (with fused n_new).
            DFlash2Drafter::BatchSlotReq reqs[DFlash2Drafter::kMaxBatchSlots]{};
            for (int i = 0; i < C; ++i) {
                const int s = cohort[(size_t) i];
                const int slot = lazy_slots[s];
                df.reset_slot(slot);
                CHECK(df.context_slot(slot, d_pfx_taps + (size_t) pfx_off[s] * (size_t) tap_n, pfx_lens[s], 0, err),
                      ("Track4 context_slot failed: " + err).c_str());
                reqs[i].slot = slot;
                reqs[i].row_off = new_off[s];
                reqs[i].n_new = new_lens[s];
                reqs[i].pos0 = pfx_lens[s];
                reqs[i].anchor = anchors[s];
            }
            std::vector<int32_t> got_tok((size_t) C * (size_t) nd, -1);
            std::vector<float> got_prob((size_t) C * (size_t) nd, 0.0f);
            CHECK(df.draft_batch(d_bl, reqs, C, got_tok.data(), got_prob.data(), nd, err, nd),
                  ("Track4 draft_batch failed: " + err).c_str());
            for (int i = 0; i < C; ++i) {
                const int s = cohort[(size_t) i];
                for (int j = 0; j < nd; ++j) {
                    const int32_t gt = got_tok[(size_t) i * (size_t) nd + (size_t) j];
                    const float gp = got_prob[(size_t) i * (size_t) nd + (size_t) j];
                    CHECK(gt == ref_tok[s][j], "Track4-1 draft_batch token mismatch vs solo reference");
                    const float pd = std::fabs(gp - ref_prob[s][j]);
                    worst_prob_diff = std::max(worst_prob_diff, pd);
                    CHECK(pd < 1e-4f, "Track4-1 draft_batch prob diff >= 1e-4 vs solo reference");
                }
            }

            // Re-run via draft_slots() with n_new == 0 (already ingested into each lazy slot) and verify parity again.
            DFlash2Drafter::BatchSlotItem items[DFlash2Drafter::kMaxBatchSlots]{};
            int32_t ds_tok[DFlash2Drafter::kMaxBatchSlots][15] = {};
            float ds_prob[DFlash2Drafter::kMaxBatchSlots][15] = {};
            for (int i = 0; i < C; ++i) {
                const int s = cohort[(size_t) i];
                items[i].slot = lazy_slots[s];
                items[i].taps_dev = nullptr;
                items[i].n_new = 0;
                items[i].pos0 = pfx_lens[s] + new_lens[s];
                items[i].anchor = anchors[s];
                items[i].out_drafts = ds_tok[i];
                items[i].out_probs = ds_prob[i];
            }
            CHECK(df.draft_slots(items, C, nd, err), ("Track4 draft_slots(n_new=0) failed: " + err).c_str());
            for (int i = 0; i < C; ++i) {
                const int s = cohort[(size_t) i];
                for (int j = 0; j < nd; ++j) {
                    CHECK(ds_tok[i][j] == ref_tok[s][j], "Track4-1 draft_slots(n_new=0) token mismatch");
                    const float pd = std::fabs(ds_prob[i][j] - ref_prob[s][j]);
                    worst_prob_diff = std::max(worst_prob_diff, pd);
                    CHECK(pd < 1e-4f, "Track4-1 draft_slots(n_new=0) prob diff >= 1e-4");
                }
            }
        }
    }
    std::printf("  [Track4-1 C=1/2/4/8 nd=5/3 non-contiguous lazy slot parity] max_abs_prob=%.3e PASS\n",
                worst_prob_diff);

    // Track4-2a: reset_slot on unallocated slot 55 & copy_slot_many(src_empty=true) perform 0 allocations.
    CHECK(!df.has_slot_ring(55) && !df.has_slot_ring(56) && !df.has_slot_ring(57),
          "Track4-2a slots 55..57 must start unallocated");
    df.reset_slot(55);
    CHECK(!df.has_slot_ring(55), "Track4-2a reset_slot on unallocated slot must not allocate");
    CHECK(df.copy_slot_many(55, {56, 57}, /*src_empty=*/true, err),
          ("Track4-2a copy_slot_many(empty) failed: " + err).c_str());
    CHECK(!df.has_slot_ring(55) && !df.has_slot_ring(56) && !df.has_slot_ring(57),
          "Track4-2a copy_slot_many(empty) must not allocate slots");

    // Track4-2b: copy_slot_many(src_empty=false) clones slot 17 into lazy slots {29, 41, 61} with exact draft parity.
    CHECK(!df.has_slot_ring(29) && !df.has_slot_ring(41) && !df.has_slot_ring(61),
          "Track4-2b target slots must start unallocated");
    CHECK(df.copy_slot_many(17, {29, 41, 61}, /*src_empty=*/false, err),
          ("Track4-2b copy_slot_many failed: " + err).c_str());
    CHECK(df.has_slot_ring(29) && df.has_slot_ring(41) && df.has_slot_ring(61),
          "Track4-2b copy_slot_many must allocate destination lazy slots");
    {
        const int cloned[4] = {17, 29, 41, 61};
        DFlash2Drafter::BatchSlotReq creqs[4]{};
        for (int i = 0; i < 4; ++i) {
            creqs[i].slot = cloned[i];
            creqs[i].n_new = 0;
            creqs[i].pos0 = pfx_lens[2] + new_lens[2];
            creqs[i].anchor = anchors[2];
        }
        int32_t ctok[4 * 5] = {};
        float cprob[4 * 5] = {};
        CHECK(df.draft_batch(d_bl, creqs, 4, ctok, cprob, 5, err, 5),
              ("Track4-2b cloned draft_batch failed: " + err).c_str());
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 5; ++j) {
                CHECK(ctok[i * 5 + j] == ref_tok[2][j] && std::fabs(cprob[i * 5 + j] - ref_prob[2][j]) < 1e-4f,
                      "Track4-2b copy_slot_many cloned slot diverged from source");
            }
        }
    }

    // Track4-2c: save_slot_ring_host(17) -> load_slot_ring_host(42) into lazy unallocated slot 42 + draft_slot parity.
    CHECK(!df.has_slot_ring(42), "Track4-2c slot 42 must start unallocated");
    const size_t rbytes = df.slot_ring_bytes();
    CHECK(rbytes > 0, "Track4-2c slot_ring_bytes must be > 0");
    std::vector<uint8_t> ring_buf(rbytes, 0);
    int32_t saved_ep = 0;
    CHECK(df.save_slot_ring_host(17, ring_buf.data(), saved_ep, err),
          ("Track4-2c save_slot_ring_host failed: " + err).c_str());
    CHECK(df.load_slot_ring_host(42, ring_buf.data(), saved_ep, err),
          ("Track4-2c load_slot_ring_host into lazy slot 42 failed: " + err).c_str());
    CHECK(df.has_slot_ring(42), "Track4-2c slot 42 must be allocated after load_slot_ring_host");
    {
        int32_t s42_tok[15] = {};
        float s42_prob[15] = {};
        CHECK(df.draft_slot(42, nullptr, 0, pfx_lens[2] + new_lens[2], anchors[2], s42_tok, s42_prob, err),
              ("Track4-2c draft_slot(42) failed: " + err).c_str());
        for (int j = 0; j < 15; ++j) {
            CHECK(s42_tok[j] == ref_tok[2][j] && std::fabs(s42_prob[j] - ref_prob[2][j]) < 1e-4f,
                  "Track4-2c load_slot_ring_host(42) diverged from slot 17");
        }
        // Switch active slot back to 0 so slot 0 solo state stays clean.
        df.set_active_slot(0);
    }

    // Track4-2d: Rotate > 64 distinct slot tuples through draft_slots() and verify LRU cap <= 64 (no graph leak).
    {
        df.set_graphs_enabled(true);
        int32_t d0[15] = {}, d1[15] = {};
        float p0[15] = {}, p1[15] = {};
        int tuples_run = 0;
        for (int a = 0; a < 2 && tuples_run < 70; ++a) {
            for (int b = a + 1; b < DFlash2Drafter::kMaxSlotRings && tuples_run < 70; ++b) {
                DFlash2Drafter::BatchSlotItem items[2]{};
                items[0].slot = a;
                items[0].pos0 = 1;
                items[0].anchor = 7;
                items[0].out_drafts = d0;
                items[0].out_probs = p0;
                items[1].slot = b;
                items[1].pos0 = 1;
                items[1].anchor = 29;
                items[1].out_drafts = d1;
                items[1].out_probs = p1;
                CHECK(df.draft_slots(items, 2, 3, err), ("Track4-2d rotating draft_slots failed: " + err).c_str());
                ++tuples_run;
            }
        }
        const size_t gcnt = df.debug_batch_slot_graph_count();
        CHECK(tuples_run == 70, "Track4-2d expected 70 distinct slot tuples");
        CHECK(gcnt >= 1 && gcnt <= 64, "Track4-2d bw->graphs LRU cap must stay in [1, 64]");
        std::printf("  [Track4-2 lazy alloc / copy_slot_many / host snap / LRU graphs=%zu<=64 after %d tuples] PASS\n",
                    gcnt, tuples_run);
    }

    // Track4-3: End-to-end synthetic MuseGlimmer CUDA Batched DFlash-2 integration (--batch 8, graphs=true):
    //   (a) step_windows() at R=32 (C=4, counts=8) & R=40 (C=8, counts=5) with whole-step CUDA Graph capture +
    //       keep_step() + exact logits parity vs solo eval() (both Q8_0 weights -> Mmq output_work_rows and F32
    //       weights -> hip_prefer_vec off cold cublasSgemm).
    //   (b) solo <-> batch transition (on_keep_step -> guess_block flushes pending_from_batch -> solo window -> batch).
    //   (c) copy_seq & copy_seq_many over a destination slot with dirty deferred prefill ring (Finding #1).
    //   (d) save_state / load_state DFlash-2 KV ring host cache round-trip (on_state_saved / on_state_loaded).
    {
        struct Track4BatchDf2Guard {
            ~Track4BatchDf2Guard() { MuseGlimmer::set_cuda_batch_df2_for_test(-1); }
        } t4_guard;
        MuseGlimmer::set_cuda_batch_df2_for_test(1);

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
        sp.q8_weights = true;
        const MuseWeights w_q8 = generate_muse_weights(sp, 9451u);
        const std::string gguf_q8 = join_path(tmp, "muse_track4_q8.gguf");
        write_muse_gguf(gguf_q8, w_q8);

        Options o_batch;
        o_batch.model = gguf_q8;
        o_batch.max_context = 256;
        o_batch.prompt_batch = 64;
        o_batch.batch = 8;
        o_batch.kv_format = KvFmt::kQ8_0;
        o_batch.draft = true;
        o_batch.window = 16;
        o_batch.draft_model = df_dir;
        o_batch.graphs = true;

        auto e_batch = Engine::open(o_batch);
        CHECK(e_batch->supports_batch_df2(), "Track4-3 supports_batch_df2() must be true");
        CHECK(e_batch->steps_windows(), "Track4-3 steps_windows() must be true");
        CHECK(e_batch->step_windows_max_rows() == 64, "Track4-3 step_windows_max_rows() must be 64");
        CHECK(e_batch->batch_df2_max_active_seqs() == 8, "Track4-3 batch_df2_max_active_seqs() must be 8");

        Options o_solo = o_batch;
        o_solo.batch = 0;
        o_solo.draft = false;
        o_solo.window = 1;
        o_solo.draft_model.clear();
        o_solo.graphs = false;
        auto e_solo = Engine::open(o_solo);

        // 40-token shared prompt (>= 32 for save_state/load_state ring cache threshold).
        std::vector<int32_t> prompt(40);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 11 + 5) % (V - 2) + 1);
        e_batch->bind(0);
        read_chunked(*e_batch, prompt.data(), (int) prompt.size());
        const std::vector<int> all_slots = {1, 2, 3, 4, 5, 6, 7, 8};
        e_batch->copy_seq_many(0, all_slots);
        for (int s = 0; s <= 8; ++s) {
            CHECK(e_batch->batch_df2_slot_ready(s), "Track4-3 cloned slot must be batch_df2_slot_ready");
        }

        // Track4-3(a1): R=32 (C=4, counts={8,8,8,8}) whole-step CUDA Graph capture + exact logits parity vs solo.
        const int seqs4[4] = {1, 2, 3, 4};
        const int32_t anc4[4] = {13, 37, 71, 113};
        int32_t dr4[4 * 7] = {};
        float pr4[4 * 7] = {};
        int cnt4[4] = {};
        CHECK(e_batch->draft_batch_blocks(seqs4, anc4, 4, dr4, pr4, 7, cnt4),
              "Track4-3a draft_batch_blocks(C=4) failed");
        for (int i = 0; i < 4; ++i) CHECK(cnt4[i] == 7, "Track4-3a W=7 auto-depth expected at C=4");

        const int counts4[4] = {8, 8, 8, 8};
        std::vector<int32_t> win32;
        win32.reserve(32);
        std::vector<std::vector<int32_t>> seq_hist(9, prompt);
        for (int i = 0; i < 4; ++i) {
            win32.push_back(anc4[i]);
            for (int j = 0; j < 7; ++j) win32.push_back(dr4[i * 7 + j]);
        }
        e_batch->step_windows(seqs4, win32.data(), counts4, 4);
        CHECK(e_batch->last_step_recorded(), "Track4-3a step_windows(R=32) must record whole-step CUDA Graph");

        // Q8_0 Mmq (n=32) vs native_mmvq (n=1) rounding can flip sub-2e-2 random-weight ties (e.g. margin=8.3e-3).
        auto check_argmax_non_tie = [](const std::vector<float>& got_l, const std::vector<float>& ref_l,
                                       const char* msg) -> bool {
            constexpr float kNearTieMargin = 2.0e-2f;
            CHECK(ref_l.size() >= 2 && got_l.size() == ref_l.size(), msg);
            const int32_t got_top1 = argmax_of(got_l);
            const int32_t ref_top1 = argmax_of(ref_l);
            float ref_second_val = -std::numeric_limits<float>::infinity();
            for (int32_t k = 0; k < (int32_t) ref_l.size(); ++k) {
                if (k != ref_top1 && ref_l[(size_t) k] > ref_second_val) ref_second_val = ref_l[(size_t) k];
            }
            const float ref_margin = ref_l[(size_t) ref_top1] - ref_second_val;
            if (ref_margin > kNearTieMargin) CHECK(got_top1 == ref_top1, msg);
            if (got_top1 != ref_top1) {
                CHECK(ref_l[(size_t) ref_top1] - ref_l[(size_t) got_top1] <= kNearTieMargin, msg);
            }
            return got_top1 == ref_top1;
        };

        float worst_r32 = 0.0f;
        int r32_exact_argmax = 0, r32_rows = 0;
        for (int i = 0; i < 4; ++i) {
            e_solo->reset();
            e_solo->eval(prompt.data(), (int) prompt.size(), false);
            for (int j = 0; j < 8; ++j) {
                const int32_t tok = win32[(size_t) (i * 8 + j)];
                e_solo->eval(&tok, 1, true);
                const auto ref_l = read_logits(*e_solo);
                const auto got_l = read_logits_of(*e_batch, i * 8 + j);
                const float d = max_abs_diff_f32(got_l, ref_l);
                worst_r32 = std::max(worst_r32, d);
                CHECK(d <= 5e-2f, "Track4-3a step_windows(R=32) logits diverged from solo reference");
                if (check_argmax_non_tie(got_l, ref_l, "Track4-3a step_windows(R=32) argmax mismatch")) {
                    ++r32_exact_argmax;
                }
                ++r32_rows;
            }
        }
        CHECK(r32_exact_argmax * 10 > r32_rows * 9,
              "Track4-3a step_windows(R=32) exact argmax match rate must exceed 90%");
        const int kept4[4] = {3, 5, 2, 4};
        e_batch->keep_step(kept4);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < kept4[i]; ++j) {
                seq_hist[(size_t) seqs4[i]].push_back(win32[(size_t) (i * 8 + j)]);
            }
        }

        // Track4-3(a2): R=40 (C=8, counts={5*8}) mixing pending_from_batch slots {1..4} and clean slots {5..8}.
        const int seqs8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const int32_t anc8[8] = {19, 41, 79, 127, 163, 223, 311, 421};
        int32_t dr8[8 * 7] = {};
        float pr8[8 * 7] = {};
        int cnt8[8] = {};
        CHECK(e_batch->draft_batch_blocks(seqs8, anc8, 8, dr8, pr8, 7, cnt8),
              "Track4-3a draft_batch_blocks(C=8) failed");
        for (int i = 0; i < 8; ++i) CHECK(cnt8[i] == 7, "Track4-3a W=7 auto-depth expected at C=8");

        const int counts8[8] = {5, 5, 5, 5, 5, 5, 5, 5};
        std::vector<int32_t> win40;
        win40.reserve(40);
        for (int i = 0; i < 8; ++i) {
            win40.push_back(anc8[i]);
            for (int j = 0; j < 4; ++j) win40.push_back(dr8[i * 7 + j]);
        }
        e_batch->step_windows(seqs8, win40.data(), counts8, 8);
        CHECK(e_batch->last_step_recorded(), "Track4-3a step_windows(R=40) must record whole-step CUDA Graph");

        float worst_r40 = 0.0f;
        int r40_exact_argmax = 0, r40_rows = 0;
        for (int i : {0, 3, 4, 7}) {
            const int s = seqs8[i];
            e_solo->reset();
            e_solo->eval(seq_hist[(size_t) s].data(), (int) seq_hist[(size_t) s].size(), false);
            for (int j = 0; j < 5; ++j) {
                const int32_t tok = win40[(size_t) (i * 5 + j)];
                e_solo->eval(&tok, 1, true);
                const auto ref_l = read_logits(*e_solo);
                const auto got_l = read_logits_of(*e_batch, i * 5 + j);
                const float d = max_abs_diff_f32(got_l, ref_l);
                worst_r40 = std::max(worst_r40, d);
                CHECK(d <= 5e-2f, "Track4-3a step_windows(R=40) logits diverged from solo reference");
                if (check_argmax_non_tie(got_l, ref_l, "Track4-3a step_windows(R=40) argmax mismatch")) {
                    ++r40_exact_argmax;
                }
                ++r40_rows;
            }
        }
        CHECK(r40_exact_argmax * 10 > r40_rows * 9,
              "Track4-3a step_windows(R=40) exact argmax match rate must exceed 90%");
        const int kept8[8] = {2, 3, 2, 1, 4, 2, 3, 2};
        e_batch->keep_step(kept8);

        // Track4-3(b): Solo <-> Batch transition (seq 1 has pending_from_batch=true -> solo guess_block -> window/keep -> batch).
        {
            e_batch->bind(1);
            float p0 = 0.0f;
            const int32_t d0 = e_batch->draft(251, 0, &p0);
            const int nd_solo = e_batch->block_drafts();
            CHECK(nd_solo == 15, "Track4-3b solo guess_block after keep_step must draft 15 tokens");
            CHECK(d0 >= 0 && d0 < V && std::isfinite(p0) && p0 >= 0.f && p0 <= 1.0001f,
                  "Track4-3b bad solo drafted token 0");
            int32_t swin[16] = {};
            swin[0] = 251;
            swin[1] = d0;
            for (int j = 1; j < nd_solo; ++j) {
                const int32_t tj = e_batch->block_token(j);
                CHECK(tj >= 0 && tj < V, "Track4-3b bad solo drafted token");
                swin[1 + j] = tj;
            }
            e_batch->window(swin, 4);
            e_batch->keep(2);

            const int seqs2[2] = {1, 2};
            const int32_t anc2[2] = {257, 263};
            int32_t dr2[2 * 7] = {};
            float pr2[2 * 7] = {};
            int cnt2[2] = {};
            CHECK(e_batch->draft_batch_blocks(seqs2, anc2, 2, dr2, pr2, 7, cnt2),
                  "Track4-3b batch draft after solo round failed");
            CHECK(cnt2[0] == 7 && cnt2[1] == 7, "Track4-3b unexpected batch draft counts after solo transition");
        }

        // Track4-3(c): copy_seq & copy_seq_many over a destination slot carrying a dirty deferred prefill ring.
        {
            std::vector<int32_t> junk_prompt(20);
            for (size_t i = 0; i < junk_prompt.size(); ++i) junk_prompt[i] = (int32_t) ((i * 23 + 200) % (V - 2) + 1);
            auto dirty_deferred_read = [&](int dst_slot) {
                e_batch->bind(dst_slot);
                e_batch->reset();
                e_batch->set_prompt_end_hint(60);  // > 20 defers tap-ring upload, leaving df2_ring_dirty_=true
                int off = 0;
                while (off < (int) junk_prompt.size()) {
                    const int take = std::min((int) junk_prompt.size() - off, std::max(1, e_batch->max_read()));
                    CHECK(e_batch->read(junk_prompt.data() + off, take), "Track4-3c deferred read failed");
                    off += take;
                }
                e_batch->set_prompt_end_hint(-1);
            };

            // c1: copy_seq(5 -> 6) clears stale dirty ring on overwritten slot 6.
            dirty_deferred_read(6);
            e_batch->copy_seq(5, 6);
            {
                const int s56[2] = {5, 6};
                const int32_t a56[2] = {89, 89};
                int32_t d56[2 * 7] = {};
                float p56[2 * 7] = {};
                int c56[2] = {};
                CHECK(e_batch->draft_batch_blocks(s56, a56, 2, d56, p56, 7, c56),
                      "Track4-3c copy_seq draft_batch_blocks failed");
                for (int j = 0; j < 7; ++j) {
                    CHECK(d56[j] == d56[7 + j] && std::fabs(p56[j] - p56[7 + j]) < 1e-4f,
                          "Track4-3c stale dirty prefill ring corrupted copy_seq destination slot");
                }
            }

            // c2: copy_seq_many(5 -> {6, 7}) clears stale dirty ring on overwritten slot 7.
            dirty_deferred_read(7);
            e_batch->copy_seq_many(5, {6, 7});
            {
                const int s567[3] = {5, 6, 7};
                const int32_t a567[3] = {97, 97, 97};
                int32_t d567[3 * 7] = {};
                float p567[3 * 7] = {};
                int c567[3] = {};
                CHECK(e_batch->draft_batch_blocks(s567, a567, 3, d567, p567, 7, c567),
                      "Track4-3c copy_seq_many draft_batch_blocks failed");
                for (int j = 0; j < 7; ++j) {
                    CHECK(d567[j] == d567[7 + j] && d567[j] == d567[14 + j] &&
                              std::fabs(p567[j] - p567[7 + j]) < 1e-4f &&
                              std::fabs(p567[j] - p567[14 + j]) < 1e-4f,
                          "Track4-3c stale dirty prefill ring corrupted copy_seq_many destination slot");
                }
            }
        }

        // Track4-3(d): save_state / load_state DFlash-2 KV ring host cache round-trip (on_state_saved / on_state_loaded).
        {
            const size_t sb = e_batch->state_bytes();
            CHECK(sb > 0, "Track4-3d state_bytes() must be > 0");
            std::vector<uint8_t> snap(sb, 0);
            e_batch->bind(0);
            CHECK(e_batch->pos() == 40, "Track4-3d expected seq 0 at pos=40");
            e_batch->save_state(snap.data());

            e_batch->bind(8);
            e_batch->reset();
            CHECK(!e_batch->batch_df2_slot_ready(8), "Track4-3d reset slot 8 must not be ready");
            e_batch->load_state(snap.data(), 40);
            CHECK(e_batch->batch_df2_slot_ready(8),
                  "Track4-3d load_state must restore DFlash-2 KV ring cache into slot 8");

            const int s08[2] = {0, 8};
            const int32_t a08[2] = {131, 131};
            int32_t d08[2 * 7] = {};
            float p08[2 * 7] = {};
            int c08[2] = {};
            CHECK(e_batch->draft_batch_blocks(s08, a08, 2, d08, p08, 7, c08),
                  "Track4-3d draft_batch_blocks after load_state failed");
            for (int j = 0; j < 7; ++j) {
                CHECK(d08[j] == d08[7 + j] && std::fabs(p08[j] - p08[7 + j]) < 1e-4f,
                      "Track4-3d load_state cached DFlash-2 ring diverged from saved source slot");
            }
        }

        // Track4-3(e): F32 weights (output_ n_out=512 > 256) step_windows(R=32) with CUDA graphs ON
        //              (exercises Finding #2b hip_prefer_vec keeping F32 projections off cold cublasSgemm).
        {
            MuseSpec sp_f32 = sp;
            sp_f32.q8_weights = false;
            const MuseWeights w_f32 = generate_muse_weights(sp_f32, 9461u);
            const std::string gguf_f32 = join_path(tmp, "muse_track4_f32.gguf");
            write_muse_gguf(gguf_f32, w_f32);

            Options o_f32 = o_batch;
            o_f32.model = gguf_f32;
            o_f32.kv_format = KvFmt::kFp16;
            auto e_f32 = Engine::open(o_f32);
            CHECK(e_f32->supports_batch_df2() && e_f32->steps_windows() && e_f32->step_windows_max_rows() == 64,
                  "Track4-3e F32 MuseGlimmer batch DF2 setup failed");

            Options o_f32_solo = o_solo;
            o_f32_solo.model = gguf_f32;
            o_f32_solo.kv_format = KvFmt::kFp16;
            auto e_f32_solo = Engine::open(o_f32_solo);

            const std::vector<int32_t> p16(prompt.begin(), prompt.begin() + 16);
            e_f32->bind(0);
            read_chunked(*e_f32, p16.data(), (int) p16.size());
            e_f32->copy_seq_many(0, {1, 2, 3, 4});
            e_f32->step_windows(seqs4, win32.data(), counts4, 4);
            CHECK(e_f32->last_step_recorded(),
                  "Track4-3e F32 step_windows(R=32) must record whole-step CUDA Graph cleanly");

            e_f32_solo->reset();
            e_f32_solo->eval(p16.data(), (int) p16.size(), false);
            for (int j = 0; j < 8; ++j) {
                const int32_t tok = win32[(size_t) j];
                e_f32_solo->eval(&tok, 1, true);
                const auto ref_l = read_logits(*e_f32_solo);
                const auto got_l = read_logits_of(*e_f32, j);
                CHECK(max_abs_diff_f32(got_l, ref_l) <= 1e-2f,
                      "Track4-3e F32 step_windows(R=32) logits diverged from solo reference");
            }
            e_f32->keep_step(kept4);
        }

        std::printf("  [Track4-3 MuseGlimmer end-to-end R=32(%.3e)/R=40(%.3e) graphs + solo<->batch + dirty copy_seq + ring snap + F32] PASS\n",
                    worst_r32, worst_r40);
    }
}
#endif

void run_all(const std::string& tmp) {
    test_wave_a_sm121_sota(tmp);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    test_track4_cuda_batch_df2(tmp);
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_wavea_df2_test", run_all);
}
