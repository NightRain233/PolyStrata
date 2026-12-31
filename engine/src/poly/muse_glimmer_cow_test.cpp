// src/poly/muse_glimmer_cow_test.cpp - CUDA P1.5 2-segment KV CoW lifecycle,
// Default-OFF / topology-pinned tier invariants, and NVFP4 orthogonality tests.
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#include "ttrace.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#include "cuda_hw_topo.hpp"
#include "draft_head_screen.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_d128.hpp"
#include "muse_nvfp4_dense.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#include "prefill_slice.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "wide_mmvq.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
void test_p15_kv_cow_lifecycle_parity(const std::string& tmp) {
    std::printf("[P1.5-1] MuseGlimmer 2-segment VMM KV CoW lifecycle parity (FP16 & Q8_0)...\n");
    if (!p15_cuda_sm80_ok()) {
        std::printf("  [P1.5-1] SKIP (< sm_80)\n");
        return;
    }
    MuseP15OverrideGuard guard;
    const MuseSpec sp = make_p15_muse_spec();
    const MuseWeights w = generate_muse_weights(sp, 7101u);
    const std::string gguf = join_path(tmp, "muse_p15_cow.gguf");
    write_muse_gguf(gguf, w);

    std::vector<int32_t> pfx(256);
    for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) ((i * 7 + 3) % (sp.n_vocab - 2) + 1);
    std::vector<int32_t> sfx_a(20), sfx_b(20), sfx_trunc(12);
    for (size_t i = 0; i < sfx_a.size(); ++i) {
        sfx_a[i] = (int32_t) ((i * 11 + 5) % (sp.n_vocab - 2) + 1);
        sfx_b[i] = (int32_t) ((i * 13 + 9) % (sp.n_vocab - 2) + 1);
    }
    for (size_t i = 0; i < sfx_trunc.size(); ++i) sfx_trunc[i] = (int32_t) ((i * 17 + 1) % (sp.n_vocab - 2) + 1);

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        MuseGlimmer::set_kv_cow_for_test(0);
        MuseGlimmer::set_pack_prefill_for_test(0);
        set_muse_cascade_attn_for_test(0);
        attn_flash128_v2::set_mode_for_test(0);

        Options o_ref;
        o_ref.model = gguf;
        o_ref.max_context = 1024;
        o_ref.prompt_batch = 128;
        o_ref.batch = 6;
        o_ref.kv_format = fmt;
        o_ref.kv_grow = true;
        o_ref.graphs = true;
        auto ref = Engine::open(o_ref);
        CHECK(!ref->supports_kv_cow_prefix(), "P1.5-1 ref must have KV CoW OFF");

        MuseGlimmer::set_kv_cow_for_test(1);
        Options o_cow = o_ref;
        auto cow = Engine::open(o_cow);
        CHECK(cow->supports_kv_cow_prefix(), "P1.5-1 cow must support KV CoW prefix");
        CHECK(cow->kv_cow_idx_block() == 64, "P1.5-1 kv_cow_idx_block must be 64");
        CHECK(cow->kv_cow_min_len() == 0, "P1.5-1 kv_cow_min_len must be 0");

        const size_t sb = cow->state_bytes();
        const size_t rb = cow->row_bytes();
        CHECK(rb == ref->row_bytes() && rb > 0, "P1.5-1 row_bytes mismatch");
        std::vector<uint8_t> st_ref_128(sb), st_ref_256(sb), st_cow_128(sb), st_cow_256(sb);

        // 1. Prefill 256 tokens in 2 halves, saving SWA state at 128 and 256.
        ref->bind(0);
        ref->eval(pfx.data(), 128, false);
        ref->save_state(st_ref_128.data());
        ref->eval(pfx.data() + 128, 128, false);
        ref->save_state(st_ref_256.data());

        cow->bind(0);
        cow->eval(pfx.data(), 128, false);
        cow->save_state(st_cow_128.data());
        cow->eval(pfx.data() + 128, 128, false);
        cow->save_state(st_cow_256.data());

        // Capture CoW prefix at 256 (also tests capture with tail_end == 256).
        const uint64_t slab_id = cow->capture_kv_cow_prefix(256, 256, nullptr);
        CHECK(slab_id > 0 && cow->kv_cow_bound_len() == 256 && cow->kv_cow_bound_id() == slab_id,
              "P1.5-1 capture_kv_cow_prefix failed");

        // 2. Mount full prefix (256) on seq 1, truncated sub-prefix (128) on seq 2.
        cow->bind(1);
        CHECK(cow->mount_kv_cow_prefix(slab_id, 256), "P1.5-1 mount full prefix failed");
        cow->load_state(st_cow_256.data(), 256);
        CHECK(cow->kv_cow_bound_len() == 256, "P1.5-1 seq 1 pfx_len != 256");

        cow->bind(2);
        CHECK(cow->mount_kv_cow_prefix(slab_id, 128), "P1.5-1 mount truncated prefix failed");
        cow->load_state(st_cow_128.data(), 128);
        CHECK(cow->kv_cow_bound_len() == 128, "P1.5-1 seq 2 truncated pfx_len != 128");

        // Mirror on ref: seq 1 = full 256, seq 2 = first 128.
        ref->copy_seq(0, 1);
        ref->bind(2);
        ref->eval(pfx.data(), 128, false);

        // 3. copy_seq (1 -> 3) and copy_seq_many (1 -> {4, 5})
        cow->copy_seq(1, 3);
        cow->copy_seq_many(1, {4, 5});
        ref->copy_seq(1, 3);
        ref->copy_seq_many(1, {4, 5});
        for (int s : {3, 4, 5}) {
            cow->bind(s);
            CHECK(cow->kv_cow_bound_len() == 256 && cow->kv_cow_bound_id() == slab_id,
                  "P1.5-1 copied seq lost CoW prefix");
        }

        // 4. Eval suffixes (>16 rows exercising 2-seg fallback + 1-row eval with graph recording).
        // Note: for n=20 > 16, ref uses FP32 attend() while 2-seg uses FP16-TC attend_g16_2seg (~1.3e-4 logit delta).
        cow->bind(0);
        cow->eval(sfx_a.data(), (int) sfx_a.size(), true);
        ref->bind(0);
        ref->eval(sfx_a.data(), (int) sfx_a.size(), true);
        float d0 = max_abs_diff_f32(read_logits(*cow), read_logits(*ref));
        // Q8_0 Layer 1 FP16-TC vs FP32 attention (~1.3e-4) can cross a 1-code Q8_0 rounding boundary on Layer 3 KV
        // (~6.8e-4 logit delta under AUTOTUNE=0); matches step0_tol below.
        const float d0_tol = (fmt == KvFmt::kFp16) ? 5e-4f : 1e-3f;
        if (!(d0 < d0_tol)) std::fprintf(stderr, "DIAG P1.5-1 %s d0=%.6e\n", kv_fmt_name(fmt), d0);
        CHECK(d0 < d0_tol, "P1.5-1 seq 0 20-row 2-seg eval parity failed");

        cow->bind(2);
        cow->eval(sfx_trunc.data(), (int) sfx_trunc.size(), true);
        ref->bind(2);
        ref->eval(sfx_trunc.data(), (int) sfx_trunc.size(), true);
        float d2 = max_abs_diff_f32(read_logits(*cow), read_logits(*ref));
        if (!(d2 < 1e-4f)) std::fprintf(stderr, "DIAG P1.5-1 %s d2=%.6e\n", kv_fmt_name(fmt), d2);
        CHECK(d2 < 1e-4f, "P1.5-1 seq 2 truncated CoW eval parity failed");

        // Single-token recorded evals (3 consecutive tokens) on seq 1.
        for (int t = 0; t < 3; ++t) {
            const int32_t tok = sfx_b[(size_t) t];
            cow->bind(1);
            cow->eval(&tok, 1, true);
            ref->bind(1);
            ref->eval(&tok, 1, true);
            const float dt = max_abs_diff_f32(read_logits(*cow), read_logits(*ref));
            if (!(dt < 1e-4f)) std::fprintf(stderr, "DIAG P1.5-1 %s dt[%d]=%.6e\n", kv_fmt_name(fmt), t, dt);
            CHECK(dt < 1e-4f, "P1.5-1 seq 1 single-token graph eval parity failed");
        }

        // Multi-seq step() across seqs {0, 1, 2, 3, 4, 5}.
        // Seqs 1..5 used identical g16 paths (must be < 1e-4); seq 0 had a 20-row FP16-TC vs FP32 eval on Layer 1
        // whose 1-code Q8_0 rounding on Layer 3 KV yields ~5e-4 max_abs.
        const int step_seqs[6] = {0, 1, 2, 3, 4, 5};
        const int32_t step_toks[6] = {11, 12, 13, 14, 15, 16};
        cow->step(step_seqs, step_toks, 6);
        ref->step(step_seqs, step_toks, 6);
        const float d_step0 = max_abs_diff_f32(read_logits_of(*cow, 0), read_logits_of(*ref, 0));
        float d_step = 0.f;
        for (int i = 1; i < 6; ++i) d_step = std::max(d_step, max_abs_diff_f32(read_logits_of(*cow, i), read_logits_of(*ref, i)));
        const float step0_tol = (fmt == KvFmt::kFp16) ? 5e-4f : 1e-3f;
        if (!(d_step0 < step0_tol && d_step < 1e-4f))
            std::fprintf(stderr, "DIAG P1.5-1 %s d_step0=%.6e d_step1_5=%.6e\n", kv_fmt_name(fmt), d_step0, d_step);
        CHECK(d_step0 < step0_tol && d_step < 1e-4f, "P1.5-1 multi-seq step parity failed");

        // 5. save_rows on seq 0: inside pfx [64, 128) is bit-exact; inside sfx [260, 268) & straddling [240, 272)
        //    are bit-exact on Layer 1 (first Global layer, fed only by Layer 0 SWA) while Layer 3 reflects the
        //    tiny ~1e-4 FP16-TC vs FP32 attention rounding from Layer 1's 20-row eval.
        auto check_save_rows_seq = [&](int seq, int64_t first, int64_t n, bool full_bit_exact, const char* tag) {
            std::vector<uint8_t> b_cow((size_t) n * rb), b_ref((size_t) n * rb);
            cow->bind(seq);
            cow->save_rows(first, n, b_cow.data());
            ref->bind(seq);
            ref->save_rows(first, n, b_ref.data());
            if (full_bit_exact) {
                CHECK(b_cow == b_ref, tag);
            } else {
                const size_t half = b_cow.size() / 2;  // Layer 1 (first of 2 Global layers)
                CHECK(std::memcmp(b_cow.data(), b_ref.data(), half) == 0, tag);
            }
        };
        check_save_rows_seq(0, 64, 64, true, "P1.5-1 save_rows seq0 inside pfx mismatch");
        check_save_rows_seq(0, 260, 8, false, "P1.5-1 save_rows seq0 inside sfx layer1 mismatch");
        check_save_rows_seq(0, 240, 32, false, "P1.5-1 save_rows seq0 straddling pfx_len layer1 mismatch");

        // 6. load_rows:
        //    (a) write suffix [256, 268) and full suffix [256, pos0_now) on seq 4 -> stays CoW,
        //        round-trips ALL 3 save_rows cases 100% bit-exact across ALL layers, and matches ref!
        ref->bind(0);
        const int64_t pos0_now = ref->pos();
        std::vector<uint8_t> full_rows((size_t) pos0_now * rb);
        ref->save_rows(0, pos0_now, full_rows.data());
        std::vector<uint8_t> st0_now(sb);
        ref->save_state(st0_now.data());
        ref->bind(4);
        ref->load_rows(full_rows.data(), 0, pos0_now, 256, 12);
        cow->bind(4);
        cow->load_rows(full_rows.data(), 0, pos0_now, 256, 12);
        CHECK(cow->kv_cow_bound_len() == 256, "P1.5-1 suffix load_rows detached CoW");
        // Reload all [256, pos0_now) into seq 4 (both ref and cow) and verify bit-exact save_rows + next-token parity.
        ref->bind(4);
        ref->load_rows(full_rows.data(), 0, pos0_now, 256, pos0_now - 256);
        ref->load_state(st0_now.data(), pos0_now);
        cow->bind(4);
        cow->load_rows(full_rows.data(), 0, pos0_now, 256, pos0_now - 256);
        cow->load_state(st0_now.data(), pos0_now);
        CHECK(cow->kv_cow_bound_len() == 256, "P1.5-1 suffix reload detached CoW");
        check_save_rows_seq(4, 64, 64, true, "P1.5-1 save_rows seq4 inside pfx mismatch");
        check_save_rows_seq(4, 260, 8, true, "P1.5-1 save_rows seq4 inside sfx mismatch");
        check_save_rows_seq(4, 240, 32, true, "P1.5-1 save_rows seq4 straddling pfx_len mismatch");
        const int32_t probe = 23;
        cow->bind(4);
        cow->eval(&probe, 1, true);
        ref->bind(0);
        ref->eval(&probe, 1, true);
        float d_sfx_load = max_abs_diff_f32(read_logits(*cow), read_logits(*ref));
        if (!(d_sfx_load < 1e-4f)) std::fprintf(stderr, "DIAG P1.5-1 %s d_sfx_load=%.6e\n", kv_fmt_name(fmt), d_sfx_load);
        CHECK(d_sfx_load < 1e-4f, "P1.5-1 suffix load_rows parity failed");

        //    (b) write inside prefix [64, 128) on seq 5 -> must materialize CoW, NOT mutate shared slab on seq 3!
        std::vector<uint8_t> zero_rows(64 * rb, 0);
        cow->bind(5);
        CHECK(cow->kv_cow_bound_len() == 256, "P1.5-1 seq 5 should be CoW before prefix write");
        cow->load_rows(zero_rows.data(), 64, 64, 64, 64);
        CHECK(cow->kv_cow_bound_len() == 0, "P1.5-1 prefix load_rows must materialize CoW");
        // Sibling seq 3 must still be intact CoW and match ref seq 3!
        cow->bind(3);
        CHECK(cow->kv_cow_bound_len() == 256, "P1.5-1 sibling seq 3 lost CoW");
        const int32_t probe3 = 29;
        cow->eval(&probe3, 1, true);
        ref->bind(3);
        ref->eval(&probe3, 1, true);
        float d_sib = max_abs_diff_f32(read_logits(*cow), read_logits(*ref));
        CHECK(d_sib < 1e-4f, "P1.5-1 sibling seq 3 corrupted after seq 5 prefix materialize");

        // 7. Reset + release_kv_cow_prefix -> zero leaked prefix bytes.
        for (int s = 0; s < 6; ++s) {
            cow->bind(s);
            cow->reset();
            CHECK(cow->kv_cow_bound_len() == 0, "P1.5-1 reset did not detach CoW");
            ref->bind(s);
            ref->reset();
        }
        cow->release_kv_cow_prefix(slab_id);
        CHECK(cow->kv_cow_total_prefix_bytes() == 0, "P1.5-1 slab not freed after release");

        // 8. CUDA Hierarchical KV CoW Promotion (128 -> 384 with retained sibling, then 384 -> 512 immediate-free):
        CHECK(cow->supports_kv_cow_promote(), "P1.5-1 cow must support KV CoW promote");
        CHECK(!ref->supports_kv_cow_promote(), "P1.5-1 ref must have KV CoW promote OFF");

        std::vector<int32_t> prom_toks(512);
        for (size_t i = 0; i < prom_toks.size(); ++i)
            prom_toks[i] = (int32_t) ((i * 19 + 7) % (sp.n_vocab - 2) + 1);

        auto feed_chunks = [](Engine& eng, const int32_t* data, int total, int chunk) {
            for (int off = 0; off < total; off += chunk) {
                const int m = std::min(chunk, total - off);
                eng.eval(data + off, m, false);
            }
        };

        // 8a. Seq 0 reads 320 tokens -> capture_kv_cow_prefix_keep_live(128) -> copy_seq(0, 1) shares 128 slab.
        ref->bind(0);
        feed_chunks(*ref, prom_toks.data(), 320, 128);
        cow->bind(0);
        feed_chunks(*cow, prom_toks.data(), 320, 128);
        CHECK(cow->kv_cow_capture_bytes(128) > 0, "P1.5-1 promote kv_cow_capture_bytes(128) must be > 0");
        const uint64_t slab128 = cow->capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 > 0 && cow->kv_cow_bound_len() == 128 && cow->kv_cow_bound_id() == slab128 && cow->pos() == 320,
              "P1.5-1 promote initial keep_live(128) failed");
        cow->copy_seq(0, 1);
        ref->copy_seq(0, 1);
        cow->bind(1);
        CHECK(cow->kv_cow_bound_len() == 128 && cow->kv_cow_bound_id() == slab128 && cow->pos() == 320,
              "P1.5-1 promote sibling seq 1 did not inherit 128 slab");

        // 8b. Seq 0 reads up to 448 tokens (in 16-row chunks so ref & cow share FP16-TC attention) -> promote to 384.
        ref->bind(0);
        feed_chunks(*ref, prom_toks.data() + 320, 128, 16);
        cow->bind(0);
        feed_chunks(*cow, prom_toks.data() + 320, 128, 16);
        CHECK(cow->pos() == 448 && ref->pos() == 448, "P1.5-1 promote seq 0 pos != 448");
        const size_t est384 = cow->kv_cow_capture_bytes(384);
        CHECK(est384 > 0, "P1.5-1 promote kv_cow_capture_bytes(384) must be > 0");
        const uint64_t slab384 = cow->capture_kv_cow_prefix_keep_live(384);
        CHECK(slab384 > 0 && slab384 != slab128 && cow->kv_cow_bound_len() == 384 && cow->kv_cow_bound_id() == slab384 &&
                  cow->pos() == 448,
              "P1.5-1 promote keep_live(384) failed");
        const size_t live_after_prom = cow->kv_cow_total_prefix_bytes();
        CHECK(live_after_prom >= est384, "P1.5-1 promote total prefix bytes must include promoted slab");
        // Verify promoted slab [0, 384) + live suffix [384, 448) is bit-exact on Layer 1 (first Global layer).
        check_save_rows_seq(0, 0, 448, false, "P1.5-1 promote seq 0 save_rows [0, 448) layer1 mismatch");

        // 8c. copy_seq(0, 2) shares promoted 384 slab; sibling seq 1 still holds intact 128 slab.
        cow->copy_seq(0, 2);
        ref->copy_seq(0, 2);
        cow->bind(2);
        CHECK(cow->kv_cow_bound_len() == 384 && cow->kv_cow_bound_id() == slab384 && cow->pos() == 448,
              "P1.5-1 promote seq 2 did not inherit 384 slab");
        cow->bind(1);
        CHECK(cow->kv_cow_bound_len() == 128 && cow->kv_cow_bound_id() == slab128 && cow->pos() == 320,
              "P1.5-1 promote sibling seq 1 lost 128 slab");

        auto check_prom_eval = [&](int seq, int32_t tok, const char* tag) -> float {
            cow->bind(seq);
            cow->eval(&tok, 1, true);
            ref->bind(seq);
            ref->eval(&tok, 1, true);
            const float d = max_abs_diff_f32(read_logits(*cow), read_logits(*ref));
            if (!(d < 1e-4f)) std::fprintf(stderr, "DIAG P1.5-1 %s %s=%.6e\n", kv_fmt_name(fmt), tag, d);
            CHECK(d < 1e-4f, tag);
            return d;
        };
        const float d_prom0 = check_prom_eval(0, 31, "P1.5-1 promote seq 0 eval parity failed");
        const float d_prom1 = check_prom_eval(1, 33, "P1.5-1 promote sibling seq 1 (old 128 slab) parity failed");
        const float d_prom2 = check_prom_eval(2, 35, "P1.5-1 promote seq 2 (new 384 slab) parity failed");

        // 8d. Seqs {0, 2} run 2 consecutive 8-Warp Cascade step() calls sharing promoted slab384 vs non-Cascade ref.
        float d_prom_casc = 0.f;
        const int prom_seqs[2] = {0, 2};
        for (int st_i = 0; st_i < 2; ++st_i) {
            const int32_t toks[2] = {(int32_t) (37 + st_i * 2), (int32_t) (38 + st_i * 2)};
            set_muse_cascade_attn_for_test(1);
            cow->step(prom_seqs, toks, 2);
            set_muse_cascade_attn_for_test(0);
            ref->step(prom_seqs, toks, 2);
            for (int k = 0; k < 2; ++k) {
                d_prom_casc =
                    std::max(d_prom_casc, max_abs_diff_f32(read_logits_of(*cow, k), read_logits_of(*ref, k)));
            }
        }
        if (!(d_prom_casc < 3e-4f))
            std::fprintf(stderr, "DIAG P1.5-1 %s d_prom_casc=%.6e\n", kv_fmt_name(fmt), d_prom_casc);
        CHECK(d_prom_casc < 3e-4f, "P1.5-1 promote {0,2} Cascade step parity failed");

        // 8e. Release slab128 while seq 1 still holds it (must stay alive until seq 1 resets), then release slab384
        //     and reset seq 2 so seq 0 is sole ref (cache_refs == 0, seq_refs == 1) and promote 384 -> 512 at
        //     exact saved_pos == at (exercises immediate old_pfx free + 0-byte suffix path).
        cow->release_kv_cow_prefix(slab128);
        CHECK(cow->kv_cow_total_prefix_bytes() == live_after_prom,
              "P1.5-1 promote slab128 freed prematurely while seq 1 still holds it");
        cow->bind(1);
        cow->reset();
        ref->bind(1);
        ref->reset();
        const size_t live_after_s1_reset = cow->kv_cow_total_prefix_bytes();
        CHECK(live_after_s1_reset < live_after_prom && live_after_s1_reset > 0,
              "P1.5-1 promote slab128 not freed after seq 1 reset");

        cow->release_kv_cow_prefix(slab384);
        cow->bind(2);
        cow->reset();
        ref->bind(2);
        ref->reset();
        cow->bind(0);
        ref->bind(0);
        const int rem_to_512 = (int) (512 - cow->pos());
        CHECK(rem_to_512 > 0 && cow->pos() == ref->pos(), "P1.5-1 promote rem_to_512 invalid");
        feed_chunks(*ref, prom_toks.data() + (512 - rem_to_512), rem_to_512, 16);
        feed_chunks(*cow, prom_toks.data() + (512 - rem_to_512), rem_to_512, 16);
        CHECK(cow->pos() == 512, "P1.5-1 promote seq 0 pos != 512");
        const uint64_t slab512 = cow->capture_kv_cow_prefix_keep_live(512);
        CHECK(slab512 > 0 && slab512 != slab384 && cow->kv_cow_bound_len() == 512 && cow->kv_cow_bound_id() == slab512 &&
                  cow->pos() == 512,
              "P1.5-1 promote exact-len keep_live(512) failed");
        const float d_prom512 = check_prom_eval(0, 41, "P1.5-1 promote 512 exact-len next-tok parity failed");

        for (int s = 0; s < 3; ++s) {
            cow->bind(s);
            cow->reset();
            ref->bind(s);
            ref->reset();
        }
        cow->release_kv_cow_prefix(slab512);
        CHECK(cow->kv_cow_total_prefix_bytes() == 0, "P1.5-1 promote leaked prefix bytes after full cleanup");
        std::printf("  [P1.5-1 %s] eval20=%.2e trunc=%.2e step=%.2e sfx_load=%.2e sib=%.2e "
                    "prom(s0=%.2e s1=%.2e s2=%.2e casc=%.2e p512=%.2e) PASS\n",
                    kv_fmt_name(fmt), d0, d2, d_step, d_sfx_load, d_sib, d_prom0, d_prom1, d_prom2, d_prom_casc,
                    d_prom512);
    }
}


void test_p15_default_off_consistency(const std::string& tmp) {
    std::printf("[P1.5-5] Default-OFF consistency check...\n");
    MuseP15OverrideGuard guard;
    MuseGlimmer::set_kv_cow_for_test(0);
    MuseGlimmer::set_pack_prefill_for_test(0);
    set_muse_cascade_attn_for_test(0);
    muse_nvfp4_d128::set_enabled_for_test(0);
    attn_flash128_v2::set_mode_for_test(0);

    CHECK(!muse_cascade_attn_enabled(), "P1.5-5 cascade must be OFF when set to 0");
    CHECK(!muse_nvfp4_d128::enabled(), "P1.5-5 muse_nvfp4_d128 must be OFF when set to 0");

    const MuseSpec sp = make_p15_muse_spec();
    const MuseWeights w = generate_muse_weights(sp, 7505u);
    const std::string gguf = join_path(tmp, "muse_p15_default_off.gguf");
    write_muse_gguf(gguf, w);

    Options o;
    o.model = gguf;
    o.max_context = 512;
    o.prompt_batch = 128;
    o.batch = 2;
    o.kv_format = KvFmt::kFp16;
    o.kv_grow = true;
    o.graphs = true;
    {
        auto e = Engine::open(o);
        CHECK(!e->supports_kv_cow_prefix(), "P1.5-5 supports_kv_cow_prefix() must be false when OFF");
        CHECK(e->kv_cow_idx_block() == 0, "P1.5-5 kv_cow_idx_block() must be 0 when OFF");
    }

    // Verify default env unset returns false when CUDA autotune is OFF (baseline rollback).
    MuseGlimmer::set_kv_cow_for_test(-1);
    MuseGlimmer::set_pack_prefill_for_test(-1);
    set_muse_cascade_attn_for_test(-1);
    muse_nvfp4_d128::set_enabled_for_test(-1);
    attn_flash128_v2::set_mode_for_test(-1);
    nvfp4_prefill::set_nvfp4_override(-1);
    nvfp4_prefill::set_keep_scratch_override(-1);
    nvfp4_prefill::set_nvfp4_no_streamk_override(-1);
    nvfp4_prefill::set_nvfp4_gu_tile_n_override(-1);
    nvfp4_prefill::set_nvfp4_min_rows_override(-1);
    wide_mmvq::set_fast_wide_override(-1);
    wide_mmvq::wide_fast_n64_override(-1);
    wide_mmvq::wide_fast_n64_gt32_override(-1);
    set_fast_head_norm_rope_for_test(-1);
    set_df2_b16_fast_for_test(-1);
    set_df2_ctx_batch_tc_for_test(-1);
    set_df2_ctx_cublas_for_test(-1);
    set_muse_q8_decode_v2_for_test(-1);
    set_dense_solo_full_piece_for_test(-1);
    MuseGlimmer::set_df2_gpu_ring_for_test(-1);
    set_draft_head_screen_for_test(-1);
    prefill_q8::q8_prefill_grp_override(-1);

    auto env_is_unset = [](const char* name) {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0';
    };
    const bool wide_env_unset = env_is_unset("STRATA_POLY_WIDE_FAST_N32");
    constexpr bool hnr_env_unset = true;
    constexpr bool df2b16_env_unset = true;
    const bool nv4_d128_env_unset = env_is_unset("STRATA_CUDA_MUSE_NVFP4_D128");
    const bool q8_grp_env_unset = env_is_unset("STRATA_POLY_Q8_PREFILL_GRP");

    auto check_kv_cow_disabled_by_env = [&](Engine& eng, const char* ctx_msg) {
        const auto ds = eng.collect_dispatch_summary(o.batch);
        bool found = false;
        for (const auto& p : ds.paths) {
            if (p.name == "kv_cow") {
                found = true;
                CHECK(!p.active && !p.is_downgrade && p.reason == "disabled_by_env", ctx_msg);
            }
        }
        CHECK(found, "P1.5-5 dispatch_summary missing kv_cow entry");
    };

    {
        ScopedCudaAutotuneOverride autotune_off(0);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_cub("STRATA_POLY_DF2_CTX_CUBLAS", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);
        auto e_env = Engine::open(o);
        CHECK(!e_env->supports_kv_cow_prefix(),
              "P1.5-5 unset STRATA_POLY_MUSE_KV_COW must default OFF when autotune=0");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 unset STRATA_POLY_MUSE_CASCADE_ATTN must default OFF when autotune=0");
        CHECK(!SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 unset STRATA_POLY_MUSE_PACK_PREFILL must default OFF when autotune=0");
        CHECK(attn_flash128_v2::mode() == 0,
              "P1.5-5 unset STRATA_POLY_FLASH128_V2 must default OFF when autotune=0");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 unset STRATA_POLY_NVFP4_PREFILL must default OFF when autotune=0");
        CHECK(!nvfp4_prefill::keep_scratch_enabled(),
              "P1.5-5 unset STRATA_POLY_NVFP4_KEEP_SCRATCH must default OFF when autotune=0");
        CHECK(!MuseGlimmer::df2_gpu_ring_enabled(),
              "P1.5-5 unset STRATA_POLY_MUSE_DF2_GPU_RING must default OFF when autotune=0");
        CHECK(!df2_ctx_cublas_enabled(),
              "P1.5-5 unset STRATA_POLY_DF2_CTX_CUBLAS must default OFF when autotune=0");
        CHECK(!draft_head_screen_enabled(),
              "P1.5-5 unset STRATA_POLY_DRAFT_SCREEN must default OFF when autotune=0");
        if (nv4_d128_env_unset) {
            CHECK(!muse_nvfp4_d128::enabled(),
                  "P1.5-5 unset STRATA_CUDA_MUSE_NVFP4_D128 must default OFF when autotune=0");
        }
        if (wide_env_unset) {
            CHECK(!wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 fast_wide_explicit_enabled() must default OFF when autotune=0");
        }
        if (hnr_env_unset) {
            CHECK(!fast_head_norm_rope_enabled(),
                  "P1.5-5 fast_head_norm_rope_enabled() must default OFF when autotune=0");
        }
        if (df2b16_env_unset) {
            CHECK(!df2_b16_fast_enabled(),
                  "P1.5-5 df2_b16_fast_enabled() must default OFF when autotune=0");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 df2_ctx_batch_tc_enabled() must default OFF when autotune=0");
        if (q8_grp_env_unset) {
            CHECK(prefill_q8::q8_prefill_grp() == 32,
                  "P1.5-5 q8_prefill_grp() must default to 32 when autotune=0");
        }
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(!td.cuda_gpu_embed && !td.df2_gpu_embed,
              "P1.5-5 cuda_gpu_embed/df2_gpu_embed tier defaults must stay OFF when autotune=0");
    }

    // Topology-pinned CUDA autotune graduation checks (P0-3):
    auto make_linux96g = []() {
        cuda_detail::CudaHwTopo t{};
        t.sm_major = 12;
        t.sm_minor = 0;
        t.sm_count = 188;
        t.total_vram_bytes = uint64_t(96) << 30;
        t.host_ram_bytes = uint64_t(128) << 30;
        t.is_windows = false;
        t.is_wddm = false;
        t.device_name = "NVIDIA RTX PRO 6000 Blackwell";
        return t;
    };
    auto make_sm89_24g = []() {
        cuda_detail::CudaHwTopo t{};
        t.sm_major = 8;
        t.sm_minor = 9;
        t.sm_count = 128;
        t.total_vram_bytes = uint64_t(24) << 30;
        t.host_ram_bytes = uint64_t(64) << 30;
        t.is_windows = false;
        t.is_wddm = false;
        t.device_name = "NVIDIA GeForce RTX 4090";
        return t;
    };
    auto make_sm121_gb10 = []() {
        cuda_detail::CudaHwTopo t{};
        t.sm_major = 12;
        t.sm_minor = 1;
        t.sm_count = 48;
        t.total_vram_bytes = uint64_t(128) << 30;
        t.host_ram_bytes = uint64_t(128) << 30;
        t.is_windows = false;
        t.is_wddm = false;
        t.device_name = "NVIDIA GB10";
        return t;
    };
    const bool has_nvfp4_prefill_build = [&]() {
        if (!nvfp4_prefill::device_supported()) return false;
        nvfp4_prefill::set_nvfp4_override(1);
        const bool ok = (nvfp4_prefill::nvfp4_mode() == 1);
        nvfp4_prefill::set_nvfp4_override(-1);
        return ok;
    }();

    // 1. Synthetic sm120-96g-linux + autotune=1 + unset envs -> Muse 0-env defaults activate.
    {
        const auto topo96 = make_linux96g();
        ScopedCudaTopoOverride topo_guard(&topo96);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_cub("STRATA_POLY_DF2_CTX_CUBLAS", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);

        auto e96 = Engine::open(o);
        if (p15_cuda_sm80_ok()) {
            CHECK(e96->supports_kv_cow_prefix(),
                  "P1.5-5 sm120-96g-linux autotune=1 must activate supports_kv_cow_prefix()");
        }
        CHECK(SaveExtraOnlyTestAccess::kv_cow_on(),
              "P1.5-5 sm120-96g-linux autotune=1 must activate kv_cow_on()");
        CHECK(muse_cascade_attn_enabled(),
              "P1.5-5 sm120-96g-linux autotune=1 must activate muse_cascade_attn_enabled()");
        CHECK(SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 sm120-96g-linux autotune=1 must activate pack_prefill_enabled()");
        CHECK(attn_flash128_v2::mode() == 1,
              "P1.5-5 sm120-96g-linux autotune=1 must activate attn_flash128_v2::mode() == 1");
        if (has_nvfp4_prefill_build) {
            CHECK(nvfp4_prefill::nvfp4_mode() == 1,
                  "P1.5-5 sm120-96g-linux autotune=1 must activate nvfp4_prefill::nvfp4_mode() == 1");
            CHECK(nvfp4_prefill::nvfp4_min_rows() == 128,
                  "P1.5-5 sm120-96g-linux autotune=1 must activate nvfp4_min_rows() == 128");
            CHECK(!nvfp4_prefill::nvfp4_no_streamk_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=1 must keep nvfp4_no_streamk OFF");
            CHECK(nvfp4_prefill::nvfp4_gu_tile_n() == 0,
                  "P1.5-5 sm120-96g-linux autotune=1 must keep nvfp4_gu_tile_n == 0");
        }
        CHECK(dense_solo_full_piece_enabled(),
              "P1.5-5 sm120-96g-linux autotune=1 must activate dense_solo_full_piece_enabled()");
        CHECK(df2_ctx_cublas_enabled(),
              "P1.5-5 sm120-96g-linux autotune=1 must activate df2_ctx_cublas_enabled()");
        CHECK(draft_head_screen_enabled(),
              "P1.5-5 sm120-96g-linux autotune=1 must activate draft_head_screen_enabled()");
        if (wide_env_unset) {
            CHECK(wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=1 must activate wide_mmvq::fast_wide_explicit_enabled()");
        }
        if (hnr_env_unset) {
            CHECK(fast_head_norm_rope_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=1 must activate fast_head_norm_rope_enabled()");
        }
        if (df2b16_env_unset) {
            CHECK(df2_b16_fast_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=1 must activate df2_b16_fast_enabled()");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 sm120-96g-linux autotune=1 must keep df2_ctx_batch_tc_enabled() OFF (zero extrapolation)");
        if (q8_grp_env_unset) {
            CHECK(prefill_q8::q8_prefill_grp() == 32,
                  "P1.5-5 sm120-96g-linux autotune=1 must keep q8_prefill_grp() == 32");
        }
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(td.dense_solo_full_piece && td.nvfp4_min_rows == 128 &&
                  td.muse_nvfp4_dense && td.cuda_muse_batch_df2 && td.cuda_muse_batch_df2_nvfp4_only &&
                  td.cuda_muse_batch_df2_max_c == 8 && td.cuda_muse_batch_df2_max_r == 64 &&
                  !td.nvfp4_no_streamk && td.nvfp4_gu_tile_n == 0 && !td.wide_fast_n64_gt32 && !td.cuda_uma_drop,
              "P1.5-5 sm120-96g-linux autotune=1 must activate graduated gearbox defaults and keep rejected switches OFF");
        CHECK(!e96->supports_batch_df2(),
              "P1.5-5 sm120-96g-linux nvfp4_only guard must keep supports_batch_df2() OFF on non-NVFP4 Q8/Q4_K models");
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b > (size_t(512) << 20)) {
                CHECK(td.cuda_gpu_embed && td.df2_gpu_embed,
                      "P1.5-5 sm120-96g-linux autotune=1 must activate cuda_gpu_embed/df2_gpu_embed when >512 MiB free");
            }
            if (free_b > (size_t(4) << 30)) {
                CHECK(td.nvfp4_keep_scratch && td.muse_df2_gpu_ring,
                      "P1.5-5 sm120-96g-linux autotune=1 must activate nvfp4_keep_scratch/muse_df2_gpu_ring when >4 GiB free");
                CHECK(MuseGlimmer::df2_gpu_ring_enabled(),
                      "P1.5-5 sm120-96g-linux autotune=1 must activate df2_gpu_ring_enabled() when >4 GiB free");
                if (has_nvfp4_prefill_build) {
                    CHECK(nvfp4_prefill::keep_scratch_enabled(),
                          "P1.5-5 sm120-96g-linux autotune=1 must activate keep_scratch_enabled() when >4 GiB free");
                }
            }
            if (free_b > (size_t(8) << 30)) {
                CHECK(td.muse_prompt_batch == 4096,
                      "P1.5-5 sm120-96g-linux autotune=1 must activate muse_prompt_batch==4096 when >8 GiB free");
            }
        }
    }

    // 2. Explicit =0 overrides under sm120-96g-linux + autotune=1 win and roll back to OFF.
    //    Use *_for_test(0) alongside ScopedEnvVar so cached static const env parsers never mask rollbacks.
    {
        struct Sec2Reset {
            ~Sec2Reset() {
                MuseGlimmer::set_kv_cow_for_test(-1);
                MuseGlimmer::set_pack_prefill_for_test(-1);
                set_muse_cascade_attn_for_test(-1);
                attn_flash128_v2::set_mode_for_test(-1);
                nvfp4_prefill::set_nvfp4_override(-1);
                nvfp4_prefill::set_nvfp4_min_rows_override(-1);
                nvfp4_prefill::set_keep_scratch_override(-1);
                set_dense_solo_full_piece_for_test(-1);
                MuseGlimmer::set_df2_gpu_ring_for_test(-1);
                set_df2_ctx_cublas_for_test(-1);
                set_draft_head_screen_for_test(-1);
            }
        } sec2_reset;
        const auto topo96 = make_linux96g();
        ScopedCudaTopoOverride topo_guard(&topo96);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", "0");
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", "0");
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", "0");
        ScopedEnvVar g_cub("STRATA_POLY_DF2_CTX_CUBLAS", "0");
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", "0");
        MuseGlimmer::set_kv_cow_for_test(0);
        MuseGlimmer::set_pack_prefill_for_test(0);
        set_muse_cascade_attn_for_test(0);
        attn_flash128_v2::set_mode_for_test(0);
        nvfp4_prefill::set_nvfp4_override(0);
        nvfp4_prefill::set_nvfp4_min_rows_override(256);
        nvfp4_prefill::set_keep_scratch_override(0);
        set_dense_solo_full_piece_for_test(0);
        MuseGlimmer::set_df2_gpu_ring_for_test(0);
        set_df2_ctx_cublas_for_test(0);
        set_draft_head_screen_for_test(0);

        auto e96_off = Engine::open(o);
        CHECK(!e96_off->supports_kv_cow_prefix(),
              "P1.5-5 explicit STRATA_POLY_MUSE_KV_COW=0 must override sm120-96g-linux autotune");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 explicit STRATA_POLY_MUSE_CASCADE_ATTN=0 must override sm120-96g-linux autotune");
        CHECK(!SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 explicit STRATA_POLY_MUSE_PACK_PREFILL=0 must override sm120-96g-linux autotune");
        CHECK(attn_flash128_v2::mode() == 0,
              "P1.5-5 explicit STRATA_POLY_FLASH128_V2=0 must override sm120-96g-linux autotune");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 explicit STRATA_POLY_NVFP4_PREFILL=0 must override sm120-96g-linux autotune");
        CHECK(nvfp4_prefill::nvfp4_min_rows() == 256,
              "P1.5-5 explicit STRATA_POLY_NVFP4_MIN_ROWS=256 must override sm120-96g-linux autotune");
        CHECK(!dense_solo_full_piece_enabled(),
              "P1.5-5 explicit STRATA_POLY_DENSE_SOLO_FULL_PIECE=0 must override sm120-96g-linux autotune");
        CHECK(!nvfp4_prefill::keep_scratch_enabled(),
              "P1.5-5 explicit STRATA_POLY_NVFP4_KEEP_SCRATCH=0 must override sm120-96g-linux autotune");
        CHECK(!MuseGlimmer::df2_gpu_ring_enabled(),
              "P1.5-5 explicit STRATA_POLY_MUSE_DF2_GPU_RING=0 must override sm120-96g-linux autotune");
        CHECK(!df2_ctx_cublas_enabled(),
              "P1.5-5 explicit STRATA_POLY_DF2_CTX_CUBLAS=0 must override sm120-96g-linux autotune");
        CHECK(!draft_head_screen_enabled(),
              "P1.5-5 explicit STRATA_POLY_DRAFT_SCREEN=0 must override sm120-96g-linux autotune");
        check_kv_cow_disabled_by_env(*e96_off,
                                     "P1.5-5 explicit STRATA_POLY_MUSE_KV_COW=0 dispatch_summary must report disabled_by_env");
    }

    // 2b. Synthetic sm120-96g-linux + autotune=1 + --kv nvfp4 (graduated muse_nvfp4_d128 + SWA flash128_v2):
    //     - Under 0-env: muse_nvfp4_d128, muse_kv_cow, and muse_cascade_attn stay ON; flash128_v2 stays 1
    //       (Global NVFP4 layers dispatch to muse_nvfp4_d128 / q4_attend_nvfp4 before flash128_v2, so SWA
    //       Q8_0 layers always benefit from v7a_q8).
    //     - Under STRATA_CUDA_MUSE_NVFP4_D128=0 (set_enabled_for_test(0)): fail-closed to muse_kv_cow=false,
    //       muse_cascade_attn=false with no false kv_cow downgrade while SWA flash128_v2_mode stays 1.
    if (p15_cuda_sm80_ok()) {
        const auto topo96 = make_linux96g();
        ScopedCudaTopoOverride topo_guard(&topo96);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);

        Options o_nv4 = o;
        o_nv4.kv_format = KvFmt::kNvfp4;
        if (nv4_d128_env_unset) {
            auto e96_nv4 = Engine::open(o_nv4);
            CHECK(muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 0-env must activate muse_nvfp4_d128::enabled()");
            CHECK(e96_nv4->supports_kv_cow_prefix(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 0-env must activate supports_kv_cow_prefix()");
            CHECK(SaveExtraOnlyTestAccess::kv_cow_on(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 0-env must activate kv_cow_on()");
            CHECK(muse_cascade_attn_enabled(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 0-env must activate muse_cascade_attn_enabled()");
            CHECK(attn_flash128_v2::mode() == 1,
                  "P1.5-5 sm120-96g-linux --kv nvfp4 must keep attn_flash128_v2::mode() == 1 for SWA Q8_0 layers");
            CHECK(SaveExtraOnlyTestAccess::pack_prefill_enabled(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 must keep pack_prefill_enabled() ON");
            CHECK(draft_head_screen_enabled(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 must keep draft_head_screen_enabled() ON");
            if (wide_env_unset) {
                CHECK(wide_mmvq::fast_wide_explicit_enabled(),
                      "P1.5-5 sm120-96g-linux --kv nvfp4 must keep fast_wide_explicit_enabled() ON");
            }
            if (hnr_env_unset) {
                CHECK(fast_head_norm_rope_enabled(),
                      "P1.5-5 sm120-96g-linux --kv nvfp4 must keep fast_head_norm_rope_enabled() ON");
            }
            if (df2b16_env_unset) {
                CHECK(df2_b16_fast_enabled(),
                      "P1.5-5 sm120-96g-linux --kv nvfp4 must keep df2_b16_fast_enabled() ON");
            }
            CHECK(!df2_ctx_batch_tc_enabled(),
                  "P1.5-5 sm120-96g-linux --kv nvfp4 must keep df2_ctx_batch_tc_enabled() OFF");
        }

        // Fail-closed rollback via override=0 (mirrors STRATA_CUDA_MUSE_NVFP4_D128=0).
        muse_nvfp4_d128::set_enabled_for_test(0);
        auto e96_nv4_off = Engine::open(o_nv4);
        CHECK(!muse_nvfp4_d128::enabled(),
              "P1.5-5 sm120-96g-linux --kv nvfp4 override=0 must disable muse_nvfp4_d128::enabled()");
        CHECK(!e96_nv4_off->supports_kv_cow_prefix(),
              "P1.5-5 sm120-96g-linux --kv nvfp4 override=0 must keep supports_kv_cow_prefix() OFF");
        CHECK(!SaveExtraOnlyTestAccess::kv_cow_on(),
              "P1.5-5 sm120-96g-linux --kv nvfp4 override=0 must keep kv_cow_on() OFF");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 sm120-96g-linux --kv nvfp4 override=0 must keep muse_cascade_attn_enabled() OFF");
        CHECK(attn_flash128_v2::mode() == 1,
              "P1.5-5 sm120-96g-linux --kv nvfp4 override=0 still keeps attn_flash128_v2::mode() == 1 for SWA");
        check_kv_cow_disabled_by_env(*e96_nv4_off,
                                     "P1.5-5 sm120-96g-linux --kv nvfp4 override=0 dispatch_summary must report disabled_by_env");

        // Verify cuda_tier_defaults() and muse_nvfp4_d128::enabled() agree across override = 0, 1, -1.
        {
            cuda_detail::CudaTierContext ctx_nv4{};
            ctx_nv4.all_cached = true;
            ctx_nv4.free_vram_bytes = uint64_t(20) << 30;
            ctx_nv4.is_muse_glimmer = true;
            ctx_nv4.kv_nvfp4 = true;
            const int ev = muse_nvfp4_d128::env_value();
            for (int ov : {0, 1, -1}) {
                muse_nvfp4_d128::set_enabled_for_test(ov);
                const auto td_chk =
                    cuda_detail::cuda_tier_defaults(topo96, ctx_nv4, true, /*low_ram_opt_in=*/false, ov, ev);
                CHECK(td_chk.muse_kv_cow == muse_nvfp4_d128::enabled(),
                      "P1.5-5 cuda_tier_defaults().muse_kv_cow must match muse_nvfp4_d128::enabled()");
                CHECK(td_chk.muse_cascade_attn == muse_nvfp4_d128::enabled(),
                      "P1.5-5 cuda_tier_defaults().muse_cascade_attn must match muse_nvfp4_d128::enabled()");
                CHECK(td_chk.flash128_v2_mode == 1,
                      "P1.5-5 flash128_v2_mode must stay 1 for SWA Q8_0 under --kv nvfp4");
            }
        }

        // Live 256-token eval() logits parity under sm120-96g-linux --kv nvfp4:
        // compare flash128_v2=1 (SWA Q8_0 v7a_q8 default ON) vs flash128_v2=0 (legacy flash128_q8)
        // for BOTH muse_nvfp4_d128=1 and muse_nvfp4_d128=0.
        {
            struct F128ParityReset {
                ~F128ParityReset() {
                    attn_flash128_v2::set_mode_for_test(-1);
                    muse_nvfp4_d128::set_enabled_for_test(-1);
                }
            } f128_parity_reset;

            Options o_nv4_par = o_nv4;
            o_nv4_par.max_context = 512;
            o_nv4_par.prompt_batch = 256;
            o_nv4_par.prompt_batch_explicit = true;
            o_nv4_par.batch = 0;

            std::vector<int32_t> p256(256);
            for (int i = 0; i < 256; ++i) p256[(size_t) i] = (i * 19 + 3) % (sp.n_vocab - 2) + 1;

            auto eval_logits_pair = [&](int nv4_d128_mode) {
                muse_nvfp4_d128::set_enabled_for_test(nv4_d128_mode);

                std::vector<float> lg_ref;
                {
                    attn_flash128_v2::set_mode_for_test(0);
                    auto e_f0 = Engine::open(o_nv4_par);
                    CHECK(attn_flash128_v2::mode() == 0,
                          "P1.5-5 --kv nvfp4 parity ref must run with flash128_v2::mode() == 0");
                    e_f0->eval(p256.data(), 256, true);
                    lg_ref = read_logits(*e_f0);
                }

                std::vector<float> lg_v2;
                {
                    attn_flash128_v2::set_mode_for_test(-1);
                    auto e_f1 = Engine::open(o_nv4_par);
                    CHECK(attn_flash128_v2::mode() == 1,
                          "P1.5-5 --kv nvfp4 parity candidate must run with tier-default flash128_v2::mode() == 1");
                    e_f1->eval(p256.data(), 256, true);
                    lg_v2 = read_logits(*e_f1);
                }

                double dot = 0.0, na = 0.0, nb = 0.0;
                float max_abs = 0.0f;
                CHECK(lg_ref.size() == lg_v2.size() && !lg_ref.empty(), "P1.5-5 nvfp4 parity logit size mismatch");
                size_t arg_ref = 0, arg_v2 = 0;
                for (size_t i = 0; i < lg_ref.size(); ++i) {
                    CHECK(std::isfinite(lg_ref[i]) && std::isfinite(lg_v2[i]),
                          "P1.5-5 nvfp4 parity produced non-finite logit");
                    const double a = (double) lg_ref[i];
                    const double b = (double) lg_v2[i];
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                    max_abs = std::max(max_abs, std::fabs(lg_ref[i] - lg_v2[i]));
                    if (lg_ref[i] > lg_ref[arg_ref]) arg_ref = i;
                    if (lg_v2[i] > lg_v2[arg_v2]) arg_v2 = i;
                }
                const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
                if (!(cos_sim > 0.999 && max_abs < 5e-2f && arg_ref == arg_v2)) {
                    std::fprintf(stderr,
                                 "DIAG P1.5-5 sm120-96g --kv nvfp4 (nv4_d128=%d) flash128_v2=1 vs 0: "
                                 "cos=%.8f max_abs=%.6e arg=%zu/%zu\n",
                                 nv4_d128_mode, cos_sim, max_abs, arg_ref, arg_v2);
                }
                CHECK(cos_sim > 0.999,
                      "P1.5-5 sm120-96g --kv nvfp4 flash128_v2=1 vs 0 cosine fell below 0.999");
                CHECK(max_abs < 5e-2f,
                      "P1.5-5 sm120-96g --kv nvfp4 flash128_v2=1 vs 0 max_abs exceeded 5e-2");
                CHECK(arg_ref == arg_v2,
                      "P1.5-5 sm120-96g --kv nvfp4 flash128_v2=1 vs 0 argmax mismatch");
            };

            eval_logits_pair(1);
            eval_logits_pair(0);
        }
        muse_nvfp4_d128::set_enabled_for_test(-1);
    }

    // 2c. Synthetic sm120-96g-linux live Engine::load() max_rows() / muse_prompt_batch gating:
    //     (a) max_context=4096, prompt_batch=1024, explicit=false, autotune=1 -> 4096 (when post-load free VRAM > 8 GiB)
    //     (b) max_context=2048, prompt_batch=1024, explicit=false, autotune=1 -> 1024
    //     (c) max_context=4096, prompt_batch=1024, explicit=true,  autotune=1 -> 1024
    //     (d) max_context=4096, prompt_batch=1024, dump=true,      autotune=1 -> 1
    //     (e) max_context=4096, prompt_batch=1024, explicit=false, autotune=0 -> 1024
    {
        const auto topo96 = make_linux96g();
        ScopedCudaTopoOverride topo_guard(&topo96);

        Options o_pb = o;
        o_pb.batch = 0;
        o_pb.prompt_batch = 1024;
        o_pb.prompt_batch_explicit = false;
        o_pb.dump = false;

        // (a) max_context=4096, prompt_batch=1024, explicit=false, autotune=1 -> 4096 (when >8 GiB free)
        {
            ScopedCudaAutotuneOverride at_guard(1);
            Options o_a = o_pb;
            o_a.max_context = 4096;
            auto e_a = Engine::open(o_a);
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(8) << 30)) {
                CHECK(e_a->max_rows() == 4096,
                      "P1.5-5 sm120-96g-linux autotune=1 (max_context=4096, >8 GiB free) must promote max_rows() to 4096");
                CHECK(cuda_detail::active_cuda_tier_defaults().muse_prompt_batch == 4096,
                      "P1.5-5 sm120-96g-linux autotune=1 (>8 GiB free) settled muse_prompt_batch must be 4096");
            }
        }
        // (b) max_context=2048, prompt_batch=1024, explicit=false, autotune=1 -> 1024
        {
            ScopedCudaAutotuneOverride at_guard(1);
            Options o_b = o_pb;
            o_b.max_context = 2048;
            auto e_b = Engine::open(o_b);
            CHECK(e_b->max_rows() == 1024,
                  "P1.5-5 sm120-96g-linux autotune=1 (max_context=2048 < 4096) must keep max_rows() == 1024");
        }
        // (c) max_context=4096, prompt_batch=1024, explicit=true, autotune=1 -> 1024
        {
            ScopedCudaAutotuneOverride at_guard(1);
            Options o_c = o_pb;
            o_c.max_context = 4096;
            o_c.prompt_batch_explicit = true;
            auto e_c = Engine::open(o_c);
            CHECK(e_c->max_rows() == 1024,
                  "P1.5-5 sm120-96g-linux autotune=1 (prompt_batch_explicit=true) must keep max_rows() == 1024");
        }
        // (d) max_context=4096, prompt_batch=1024, dump=true, autotune=1 -> 1
        {
            ScopedCudaAutotuneOverride at_guard(1);
            Options o_d = o_pb;
            o_d.max_context = 4096;
            o_d.dump = true;
            auto e_d = Engine::open(o_d);
            CHECK(e_d->max_rows() == 1,
                  "P1.5-5 sm120-96g-linux autotune=1 (dump=true) must keep max_rows() == 1");
            CHECK(cuda_detail::active_cuda_tier_defaults().muse_prompt_batch == 0,
                  "P1.5-5 sm120-96g-linux autotune=1 (dump=true) must keep settled muse_prompt_batch == 0");
        }
        // (e) max_context=4096, prompt_batch=1024, explicit=false, autotune=0 -> 1024
        {
            ScopedCudaAutotuneOverride at_guard(0);
            Options o_e = o_pb;
            o_e.max_context = 4096;
            auto e_e = Engine::open(o_e);
            CHECK(e_e->max_rows() == 1024,
                  "P1.5-5 sm120-96g-linux autotune=0 must keep max_rows() == 1024");
            CHECK(cuda_detail::active_cuda_tier_defaults().muse_prompt_batch == 0,
                  "P1.5-5 sm120-96g-linux autotune=0 must keep settled muse_prompt_batch == 0");
        }
    }

    // 3. Synthetic sm89-24g-linux-resident + autotune=1 -> graduated Ada sm_89 Muse 0-env defaults activate
    //    (with nvfp4_prefill_mode == 0, cuda_gpu_embed == false, 24 GiB df2_gpu_embed batch<=1 guardrail,
    //    and graduated Harvest defaults: flash128_v2_mode==1 incl. --kv nvfp4, muse_q8_decode_v2,
    //    bco_cold_prefix_split, dense_solo_full_piece, cuda_muse_batch_df2, muse_prompt_batch==2048).
    {
        const auto topo89 = make_sm89_24g();
        ScopedCudaTopoOverride topo_guard(&topo89);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_cub("STRATA_POLY_DF2_CTX_CUBLAS", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);
        ScopedEnvVar g_n64("STRATA_POLY_WIDE_FAST_N64", nullptr);

        auto e89 = Engine::open(o);  // o.batch == 2
        if (p15_cuda_sm80_ok()) {
            CHECK(e89->supports_kv_cow_prefix(),
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must activate supports_kv_cow_prefix()");
        }
        CHECK(SaveExtraOnlyTestAccess::kv_cow_on(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate kv_cow_on()");
        CHECK(muse_cascade_attn_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate muse_cascade_attn_enabled()");
        CHECK(SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate pack_prefill_enabled()");
        CHECK(attn_flash128_v2::mode() == 1,
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate attn_flash128_v2::mode() == 1");
        CHECK(muse_q8_decode_v2_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate muse_q8_decode_v2_enabled()");
        CHECK(dense_solo_full_piece_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate dense_solo_full_piece_enabled()");
        CHECK(e89->default_dcut_min_slope() == 0.16,
              "P1.5-5 sm89-24g-linux-resident must keep muse_dcut_low_slope OFF (0.16)");
        CHECK(!wide_mmvq::wide_fast_n64_enabled(),
              "P1.5-5 sm89-24g-linux-resident must keep wide_fast_n64 OFF");
        CHECK(!wide_mmvq::wide_fast_n64_gt32_enabled(),
              "P1.5-5 sm89-24g-linux-resident must keep wide_fast_n64_gt32 OFF");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 sm89-24g-linux-resident autotune=1 must keep NVFP4 prefill OFF on Ada sm_89");
        CHECK(!nvfp4_prefill::keep_scratch_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must keep NVFP4 keep_scratch OFF (zero extrapolation)");
        CHECK(!MuseGlimmer::df2_gpu_ring_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must keep Muse DF2 GPU ring OFF (zero extrapolation)");
        CHECK(!df2_ctx_cublas_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must keep DF2 ctx cuBLAS OFF (zero extrapolation)");
        CHECK(draft_head_screen_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate draft_head_screen_enabled()");
        if (wide_env_unset) {
            CHECK(wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must activate fast_wide_explicit_enabled()");
        }
        if (hnr_env_unset) {
            CHECK(fast_head_norm_rope_enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must activate fast_head_norm_rope_enabled()");
        }
        if (df2b16_env_unset) {
            CHECK(df2_b16_fast_enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must activate df2_b16_fast_enabled()");
        }
        CHECK(df2_ctx_batch_tc_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate df2_ctx_batch_tc_enabled()");
        if (nv4_d128_env_unset) {
            CHECK(muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must activate muse_nvfp4_d128::enabled()");
        }
        if (q8_grp_env_unset) {
            CHECK(prefill_q8::q8_prefill_grp() == 256,
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must activate prefill_q8::q8_prefill_grp() == 256");
        }
        const auto td_b2 = cuda_detail::active_cuda_tier_defaults();
        CHECK(td_b2.q8_prefill_grp == 256,
              "P1.5-5 sm89-24g-linux-resident active_cuda_tier_defaults().q8_prefill_grp must be 256");
        CHECK(td_b2.bco_cold_prefix_split && td_b2.dense_solo_full_piece && td_b2.cuda_muse_batch_df2 &&
                  td_b2.muse_q8_decode_v2,
              "P1.5-5 sm89-24g-linux-resident autotune=1 must activate graduated Harvest defaults");
        CHECK(!td_b2.cuda_uma_drop && !td_b2.df2_ctx_cublas && !td_b2.muse_df2_gpu_ring &&
                  !td_b2.nvfp4_keep_scratch && !td_b2.nvfp4_no_streamk && td_b2.nvfp4_gu_tile_n == 0 &&
                  td_b2.nvfp4_min_rows == 0 && !td_b2.wide_fast_n64 && !td_b2.wide_fast_n64_gt32 &&
                  !td_b2.muse_dcut_low_slope && !td_b2.muse_nvfp4_dense,
              "P1.5-5 sm89-24g-linux-resident autotune=1 must keep killed/unverified flags OFF");
        CHECK(!td_b2.cuda_gpu_embed && !td_b2.df2_gpu_embed,
              "P1.5-5 sm89-24g-linux-resident batch=2 must keep cuda_gpu_embed=false and df2_gpu_embed=false");
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(2) << 30)) {
            CHECK(td_b2.muse_prompt_batch == 2048,
                  "P1.5-5 sm89-24g-linux-resident (>2 GiB free) must activate muse_prompt_batch == 2048");
        }

        Options o_solo = o;
        o_solo.batch = 1;
        auto e89_solo = Engine::open(o_solo);
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(3584) << 20)) {
            const auto td_b1 = cuda_detail::active_cuda_tier_defaults();
            CHECK(!td_b1.cuda_gpu_embed && td_b1.df2_gpu_embed,
                  "P1.5-5 sm89-24g-linux-resident solo (>3.5 GiB free) must activate df2_gpu_embed");
        }

        // --kv nvfp4 on sm89-24g-linux-resident: flash128_v2_mode stays 1 (for SWA Q8_0 layers) while Global
        // NVFP4 layers dispatch to muse_nvfp4_d128 before flash128_v2; override=0 still fail-closes KV CoW/Cascade.
        if (p15_cuda_sm80_ok()) {
            Options o_nv4 = o;
            o_nv4.kv_format = KvFmt::kNvfp4;
            if (nv4_d128_env_unset) {
                auto e89_nv4 = Engine::open(o_nv4);
                CHECK(muse_nvfp4_d128::enabled(),
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 0-env must activate muse_nvfp4_d128::enabled()");
                CHECK(e89_nv4->supports_kv_cow_prefix(),
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 0-env must activate supports_kv_cow_prefix()");
                CHECK(SaveExtraOnlyTestAccess::kv_cow_on(),
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 0-env must activate kv_cow_on()");
                CHECK(muse_cascade_attn_enabled(),
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 0-env must activate muse_cascade_attn_enabled()");
                CHECK(attn_flash128_v2::mode() == 1,
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 must activate attn_flash128_v2::mode() == 1 for SWA");
                CHECK(muse_q8_decode_v2_enabled(),
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 must activate muse_q8_decode_v2_enabled()");
                CHECK(dense_solo_full_piece_enabled(),
                      "P1.5-5 sm89-24g-linux-resident --kv nvfp4 must activate dense_solo_full_piece_enabled()");
            }
            muse_nvfp4_d128::set_enabled_for_test(0);
            auto e89_nv4_off = Engine::open(o_nv4);
            CHECK(!muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm89-24g-linux-resident --kv nvfp4 override=0 must disable muse_nvfp4_d128::enabled()");
            CHECK(!e89_nv4_off->supports_kv_cow_prefix(),
                  "P1.5-5 sm89-24g-linux-resident --kv nvfp4 override=0 must keep supports_kv_cow_prefix() OFF");
            CHECK(!SaveExtraOnlyTestAccess::kv_cow_on(),
                  "P1.5-5 sm89-24g-linux-resident --kv nvfp4 override=0 must keep kv_cow_on() OFF");
            CHECK(!muse_cascade_attn_enabled(),
                  "P1.5-5 sm89-24g-linux-resident --kv nvfp4 override=0 must keep muse_cascade_attn_enabled() OFF");
            CHECK(attn_flash128_v2::mode() == 1,
                  "P1.5-5 sm89-24g-linux-resident --kv nvfp4 override=0 still keeps attn_flash128_v2::mode() == 1 for SWA");
            check_kv_cow_disabled_by_env(
                *e89_nv4_off,
                "P1.5-5 sm89-24g-linux-resident --kv nvfp4 override=0 dispatch_summary must report disabled_by_env");
            muse_nvfp4_d128::set_enabled_for_test(-1);
        }
    }

    // 3b. Synthetic unmeasured sm89 L4 (58 SMs) + autotune=1 -> Muse defaults stay OFF (zero extrapolation).
    {
        auto topo_l4 = make_sm89_24g();
        topo_l4.sm_count = 58;
        topo_l4.device_name = "NVIDIA L4";
        ScopedCudaTopoOverride topo_guard(&topo_l4);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_cub("STRATA_POLY_DF2_CTX_CUBLAS", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);

        auto e_l4 = Engine::open(o);
        CHECK(!e_l4->supports_kv_cow_prefix(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep Muse KV CoW OFF (zero extrapolation)");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep Muse Cascade Attn OFF (zero extrapolation)");
        CHECK(!SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep Muse Pack Prefill OFF (zero extrapolation)");
        CHECK(attn_flash128_v2::mode() == 0,
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep Flash128 V2 OFF (zero extrapolation)");
        CHECK(!muse_q8_decode_v2_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep muse_q8_decode_v2 OFF (zero extrapolation)");
        CHECK(!dense_solo_full_piece_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep dense_solo_full_piece OFF (zero extrapolation)");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep NVFP4 prefill OFF (zero extrapolation)");
        CHECK(!nvfp4_prefill::keep_scratch_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep NVFP4 keep_scratch OFF (zero extrapolation)");
        CHECK(!MuseGlimmer::df2_gpu_ring_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep Muse DF2 GPU ring OFF (zero extrapolation)");
        CHECK(!df2_ctx_cublas_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep DF2 ctx cuBLAS OFF (zero extrapolation)");
        CHECK(!draft_head_screen_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep draft_head_screen_enabled() OFF (zero extrapolation)");
        if (wide_env_unset) {
            CHECK(!wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 unmeasured sm89 L4 autotune=1 must keep fast_wide_explicit_enabled() OFF");
        }
        if (hnr_env_unset) {
            CHECK(!fast_head_norm_rope_enabled(),
                  "P1.5-5 unmeasured sm89 L4 autotune=1 must keep fast_head_norm_rope_enabled() OFF");
        }
        if (df2b16_env_unset) {
            CHECK(!df2_b16_fast_enabled(),
                  "P1.5-5 unmeasured sm89 L4 autotune=1 must keep df2_b16_fast_enabled() OFF");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep df2_ctx_batch_tc_enabled() OFF");
        if (nv4_d128_env_unset) {
            CHECK(!muse_nvfp4_d128::enabled(),
                  "P1.5-5 unmeasured sm89 L4 autotune=1 must keep muse_nvfp4_d128::enabled() OFF");
        }
        if (q8_grp_env_unset) {
            CHECK(prefill_q8::q8_prefill_grp() == 32,
                  "P1.5-5 unmeasured sm89 L4 autotune=1 must keep prefill_q8::q8_prefill_grp() == 32");
        }
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(td.q8_prefill_grp == 0,
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep q8_prefill_grp == 0");
        CHECK(!td.bco_cold_prefix_split && !td.dense_solo_full_piece && !td.cuda_muse_batch_df2 &&
                  !td.muse_q8_decode_v2 && td.muse_prompt_batch == 0,
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep graduated sm89 Harvest defaults OFF");
        CHECK(!td.cuda_gpu_embed && !td.df2_gpu_embed,
              "P1.5-5 unmeasured sm89 L4 autotune=1 must keep cuda_gpu_embed/df2_gpu_embed OFF");
    }

    // 3c. Synthetic sm89-24g-linux-resident + autotune=0 -> Muse defaults (incl. Harvest & q8_prefill_grp) roll back cleanly.
    {
        const auto topo89 = make_sm89_24g();
        ScopedCudaTopoOverride topo_guard(&topo89);
        ScopedCudaAutotuneOverride at_guard(0);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);

        auto e89_rb = Engine::open(o);
        CHECK(!e89_rb->supports_kv_cow_prefix(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back Muse KV CoW to OFF");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back Muse Cascade Attn to OFF");
        CHECK(!SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back Muse Pack Prefill to OFF");
        CHECK(attn_flash128_v2::mode() == 0,
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back Flash128 V2 to OFF");
        CHECK(!muse_q8_decode_v2_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back muse_q8_decode_v2 to OFF");
        CHECK(!dense_solo_full_piece_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back dense_solo_full_piece to OFF");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 sm89-24g-linux-resident autotune=0 must keep NVFP4 prefill OFF");
        CHECK(!draft_head_screen_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back draft_head_screen_enabled() to OFF");
        if (wide_env_unset) {
            CHECK(!wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back fast_wide_explicit_enabled() to OFF");
        }
        if (hnr_env_unset) {
            CHECK(!fast_head_norm_rope_enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back fast_head_norm_rope_enabled() to OFF");
        }
        if (df2b16_env_unset) {
            CHECK(!df2_b16_fast_enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back df2_b16_fast_enabled() to OFF");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back df2_ctx_batch_tc_enabled() to OFF");
        if (nv4_d128_env_unset) {
            CHECK(!muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back muse_nvfp4_d128::enabled() to OFF");
        }
        if (q8_grp_env_unset) {
            CHECK(prefill_q8::q8_prefill_grp() == 32,
                  "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back prefill_q8::q8_prefill_grp() to 32");
        }
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(td.q8_prefill_grp == 0,
              "P1.5-5 sm89-24g-linux-resident autotune=0 must keep active q8_prefill_grp == 0");
        CHECK(!td.bco_cold_prefix_split && !td.dense_solo_full_piece && !td.cuda_muse_batch_df2 &&
                  !td.muse_q8_decode_v2 && td.muse_prompt_batch == 0,
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back graduated Harvest defaults");
        CHECK(!td.cuda_gpu_embed && !td.df2_gpu_embed,
              "P1.5-5 sm89-24g-linux-resident autotune=0 must roll back cuda_gpu_embed/df2_gpu_embed to OFF");
    }

    // 3d. Runtime prompt_batch promotion (1024 -> 2048) & 24 GiB batch guardrails on sm89-24g-linux-resident.
    {
        Options o_pb = o;
        o_pb.prompt_batch = 1024;
        o_pb.prompt_batch_explicit = false;
        o_pb.max_context = 2048;
        o_pb.batch = 0;

        const auto topo89 = make_sm89_24g();
        {
            ScopedCudaTopoOverride topo_guard(&topo89);
            ScopedCudaAutotuneOverride at_guard(1);
            auto e_pb_on = Engine::open(o_pb);
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(3) << 30)) {
                CHECK(e_pb_on->max_rows() == 2048,
                      "P1.5-5 sm89-24g-linux-resident autotune=1 batch=0 (>3 GiB free) must promote prompt_batch 1024 -> 2048");
            }
        }
        {
            Options o_pb_b4 = o_pb;
            o_pb_b4.batch = 4;
            ScopedCudaTopoOverride topo_guard(&topo89);
            ScopedCudaAutotuneOverride at_guard(1);
            auto e_pb_b4 = Engine::open(o_pb_b4);
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(3) << 30)) {
                CHECK(e_pb_b4->max_rows() == 2048,
                      "P1.5-5 sm89-24g-linux-resident autotune=1 batch=4 (>3 GiB free) must promote prompt_batch 1024 -> 2048");
            }
            const auto td_b4 = cuda_detail::active_cuda_tier_defaults();
            CHECK(td_b4.cuda_muse_batch_df2,
                  "P1.5-5 sm89-24g-linux-resident batch=4 must keep cuda_muse_batch_df2 ON");
        }
        {
            Options o_pb_b8 = o_pb;
            o_pb_b8.batch = 8;
            ScopedCudaTopoOverride topo_guard(&topo89);
            ScopedCudaAutotuneOverride at_guard(1);
            auto e_pb_b8 = Engine::open(o_pb_b8);
            CHECK(e_pb_b8->max_rows() == 1024,
                  "P1.5-5 sm89-24g-linux-resident batch=8 must keep prompt_batch at 1024 (24 GiB SWA ring guardrail)");
            const auto td_b8 = cuda_detail::active_cuda_tier_defaults();
            CHECK(td_b8.muse_prompt_batch == 0 && td_b8.cuda_muse_batch_df2 && td_b8.flash128_v2_mode == 1 &&
                      td_b8.muse_q8_decode_v2 && td_b8.bco_cold_prefix_split && td_b8.dense_solo_full_piece,
                  "P1.5-5 sm89-24g-linux-resident batch=8 must keep PB=0 and batch_df2 + 0-VRAM levers ON");
        }
        {
            Options o_pb_b16 = o_pb;
            o_pb_b16.batch = 16;
            ScopedCudaTopoOverride topo_guard(&topo89);
            ScopedCudaAutotuneOverride at_guard(1);
            auto e_pb_b16 = Engine::open(o_pb_b16);
            CHECK(e_pb_b16->max_rows() == 1024,
                  "P1.5-5 sm89-24g-linux-resident batch=16 must keep prompt_batch at 1024");
            const auto td_b16 = cuda_detail::active_cuda_tier_defaults();
            CHECK(td_b16.muse_prompt_batch == 0 && !td_b16.cuda_muse_batch_df2 && td_b16.flash128_v2_mode == 1 &&
                      td_b16.muse_q8_decode_v2 && td_b16.bco_cold_prefix_split && td_b16.dense_solo_full_piece,
                  "P1.5-5 sm89-24g-linux-resident batch=16 must disable PB/batch_df2 while keeping 0-VRAM levers ON");
        }
        {
            ScopedCudaTopoOverride topo_guard(&topo89);
            ScopedCudaAutotuneOverride at_guard(0);
            auto e_pb_off = Engine::open(o_pb);
            CHECK(e_pb_off->max_rows() == 1024,
                  "P1.5-5 sm89-24g-linux-resident autotune=0 must keep prompt_batch at 1024");
        }
        {
            auto topo_l4 = make_sm89_24g();
            topo_l4.sm_count = 58;
            topo_l4.device_name = "NVIDIA L4";
            ScopedCudaTopoOverride topo_guard(&topo_l4);
            ScopedCudaAutotuneOverride at_guard(1);
            auto e_pb_l4 = Engine::open(o_pb);
            CHECK(e_pb_l4->max_rows() == 1024,
                  "P1.5-5 unmeasured sm89 L4 autotune=1 must keep prompt_batch at 1024 (zero extrapolation)");
        }
        {
            Options o_pb_exp = o_pb;
            o_pb_exp.prompt_batch_explicit = true;
            ScopedCudaTopoOverride topo_guard(&topo89);
            ScopedCudaAutotuneOverride at_guard(1);
            auto e_pb_exp = Engine::open(o_pb_exp);
            CHECK(e_pb_exp->max_rows() == 1024,
                  "P1.5-5 sm89-24g-linux-resident autotune=1 must honor explicit prompt_batch=1024");
        }
    }

    // 4. Synthetic sm120-96g-linux + autotune=0 -> Muse defaults roll back to OFF.
    {
        const auto topo96 = make_linux96g();
        ScopedCudaTopoOverride topo_guard(&topo96);
        ScopedCudaAutotuneOverride at_guard(0);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_cub("STRATA_POLY_DF2_CTX_CUBLAS", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);

        auto e96_rb = Engine::open(o);
        CHECK(!e96_rb->supports_kv_cow_prefix(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back Muse KV CoW to OFF");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back Muse Cascade Attn to OFF");
        CHECK(!SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back Muse Pack Prefill to OFF");
        CHECK(attn_flash128_v2::mode() == 0,
              "P1.5-5 sm120-96g-linux autotune=0 must roll back Flash128 V2 to OFF");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 sm120-96g-linux autotune=0 must roll back NVFP4 prefill to OFF");
        CHECK(nvfp4_prefill::nvfp4_min_rows() == 256,
              "P1.5-5 sm120-96g-linux autotune=0 must roll back nvfp4_min_rows to 256");
        CHECK(!dense_solo_full_piece_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back dense_solo_full_piece to OFF");
        CHECK(!nvfp4_prefill::keep_scratch_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back NVFP4 keep_scratch to OFF");
        CHECK(!MuseGlimmer::df2_gpu_ring_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back Muse DF2 GPU ring to OFF");
        CHECK(!df2_ctx_cublas_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back DF2 ctx cuBLAS to OFF");
        CHECK(!draft_head_screen_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must roll back draft_head_screen_enabled() to OFF");
        if (wide_env_unset) {
            CHECK(!wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=0 must roll back fast_wide_explicit_enabled() to OFF");
        }
        if (hnr_env_unset) {
            CHECK(!fast_head_norm_rope_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=0 must roll back fast_head_norm_rope_enabled() to OFF");
        }
        if (df2b16_env_unset) {
            CHECK(!df2_b16_fast_enabled(),
                  "P1.5-5 sm120-96g-linux autotune=0 must roll back df2_b16_fast_enabled() to OFF");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 sm120-96g-linux autotune=0 must keep df2_ctx_batch_tc_enabled() OFF");
        if (nv4_d128_env_unset) {
            CHECK(!muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm120-96g-linux autotune=0 must roll back muse_nvfp4_d128::enabled() to OFF");
        }
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(!td.cuda_gpu_embed && !td.df2_gpu_embed && td.muse_prompt_batch == 0 && td.nvfp4_min_rows == 0 &&
                  !td.dense_solo_full_piece,
              "P1.5-5 sm120-96g-linux autotune=0 must roll back cuda_gpu_embed/df2_gpu_embed/prompt_batch/min_rows/solo_piece");
    }

    // 5a. Synthetic sm121-gb10-128g-uma + autotune=1 + --kv q8_0 -> Muse 0-env + Wave A defaults activate,
    //     while GB10 redlines (including wide_fast_n64 and muse_dcut_low_slope) stay strictly OFF.
    {
        const auto topo121 = make_sm121_gb10();
        ScopedCudaTopoOverride topo_guard(&topo121);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);
        ScopedEnvVar g_n64("STRATA_POLY_WIDE_FAST_N64", nullptr);
        ScopedEnvVar g_uma("STRATA_POLY_CUDA_UMA_DROP", nullptr);

        Options o_q8 = o;
        o_q8.kv_format = KvFmt::kQ8_0;
        auto e121 = Engine::open(o_q8);
        if (p15_cuda_sm80_ok()) {
            CHECK(e121->supports_kv_cow_prefix(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate supports_kv_cow_prefix()");
        }
        CHECK(SaveExtraOnlyTestAccess::kv_cow_on(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate kv_cow_on()");
        CHECK(muse_cascade_attn_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate muse_cascade_attn_enabled()");
        CHECK(SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate pack_prefill_enabled()");
        CHECK(attn_flash128_v2::mode() == 1,
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate attn_flash128_v2::mode() == 1");
        if (has_nvfp4_prefill_build) {
            CHECK(nvfp4_prefill::nvfp4_mode() == 1,
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate nvfp4_prefill::nvfp4_mode() == 1");
            CHECK(nvfp4_prefill::nvfp4_no_streamk_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate nvfp4_no_streamk_enabled()");
            CHECK(nvfp4_prefill::nvfp4_gu_tile_n() == 4096,
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate nvfp4_gu_tile_n() == 4096");
            CHECK(nvfp4_prefill::nvfp4_min_rows() == 128,
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate nvfp4_min_rows() == 128");
        }
        CHECK(draft_head_screen_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate draft_head_screen_enabled()");
        CHECK(muse_q8_decode_v2_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate muse_q8_decode_v2_enabled()");
        CHECK(e121->default_dcut_min_slope() == 0.16,
              "P1.5-5 sm121-gb10-128g-uma must keep muse_dcut_low_slope OFF (0.16)");
        if (wide_env_unset) {
            CHECK(wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate wide_mmvq::fast_wide_explicit_enabled()");
        }
        if (hnr_env_unset) {
            CHECK(fast_head_norm_rope_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate fast_head_norm_rope_enabled()");
        }
        if (df2b16_env_unset) {
            CHECK(df2_b16_fast_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate df2_b16_fast_enabled()");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must keep df2_ctx_batch_tc_enabled() OFF (zero extrapolation)");
        CHECK(!wide_mmvq::wide_fast_n64_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must keep wide_mmvq::wide_fast_n64_enabled() == false");
        CHECK(wide_mmvq::wide_fast_n64_gt32_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate wide_mmvq::wide_fast_n64_gt32_enabled()");
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(td.pinned_row_ring_mib == 0 && !td.cuda_copy_seq_batch && !td.coalesce_warm_unread &&
                  !td.cuda_bf16_tc_decode && !td.cuda_fuse_sh_gate_wide && !td.wide_fast_n64 &&
                  !td.muse_dcut_low_slope && !td.mtp_bf16_to_q8 && !td.cuda_kv_cow,
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must keep GB10 redlines OFF");
        CHECK(td.bco_cold_prefix_split && td.df2_ctx_cublas && td.cuda_uma_drop && td.dense_solo_full_piece &&
                  td.wide_fast_n64_gt32 && td.nvfp4_no_streamk && td.nvfp4_gu_tile_n == 4096 &&
                  td.nvfp4_min_rows == 128 && td.muse_nvfp4_dense,
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate Wave A / Track 3 tier defaults");
        CHECK(dense_solo_full_piece_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate dense_solo_full_piece_enabled()");
        CHECK(e121->collect_dispatch_summary(o_q8.batch).autotune_tier == "sm121-gb10-128g-uma",
              "P1.5-5 sm121-gb10-128g-uma dispatch_summary must report sm121-gb10-128g-uma");
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b > (size_t(512) << 20)) {
                CHECK(td.cuda_gpu_embed && td.df2_gpu_embed,
                      "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate cuda_gpu_embed/df2_gpu_embed when >512 MiB free");
            }
            if (free_b > (size_t(4) << 30)) {
                CHECK(td.nvfp4_keep_scratch && td.muse_df2_gpu_ring,
                      "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate keep_scratch/df2_gpu_ring when >4 GiB free");
            }
            if (free_b > (size_t(8) << 30)) {
                CHECK(td.muse_prompt_batch == 4096,
                      "P1.5-5 sm121-gb10-128g-uma autotune=1 must activate muse_prompt_batch==4096 when >8 GiB free");
            }
        }
    }

    // 5b. Synthetic sm121-gb10-128g-uma + autotune=1 + --kv nvfp4 -> muse_nvfp4_d128, supports_kv_cow_prefix,
    //     muse_cascade_attn ON, flash128_v2==1 (SWA Q8_0 layers still use v7a_q8), and fail-closed on override=0.
    if (p15_cuda_sm80_ok()) {
        const auto topo121 = make_sm121_gb10();
        ScopedCudaTopoOverride topo_guard(&topo121);
        ScopedCudaAutotuneOverride at_guard(1);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);
        ScopedEnvVar g_n64("STRATA_POLY_WIDE_FAST_N64", nullptr);

        Options o_nv4 = o;
        o_nv4.kv_format = KvFmt::kNvfp4;
        if (nv4_d128_env_unset) {
            auto e121_nv4 = Engine::open(o_nv4);
            CHECK(muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 0-env must activate muse_nvfp4_d128::enabled()");
            CHECK(e121_nv4->supports_kv_cow_prefix(),
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 0-env must activate supports_kv_cow_prefix()");
            CHECK(SaveExtraOnlyTestAccess::kv_cow_on(),
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 0-env must activate kv_cow_on()");
            CHECK(muse_cascade_attn_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 0-env must activate muse_cascade_attn_enabled()");
            CHECK(attn_flash128_v2::mode() == 1,
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 must keep attn_flash128_v2::mode() == 1 for SWA Q8_0 layers");
            CHECK(!wide_mmvq::wide_fast_n64_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 must keep wide_fast_n64_enabled() == false");
            CHECK(wide_mmvq::wide_fast_n64_gt32_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 must activate wide_fast_n64_gt32_enabled()");
        }

        muse_nvfp4_d128::set_enabled_for_test(0);
        auto e121_nv4_off = Engine::open(o_nv4);
        CHECK(!muse_nvfp4_d128::enabled(),
              "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 override=0 must disable muse_nvfp4_d128::enabled()");
        CHECK(!e121_nv4_off->supports_kv_cow_prefix(),
              "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 override=0 must keep supports_kv_cow_prefix() OFF");
        CHECK(!SaveExtraOnlyTestAccess::kv_cow_on(),
              "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 override=0 must keep kv_cow_on() OFF");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 override=0 must keep muse_cascade_attn_enabled() OFF");
        CHECK(attn_flash128_v2::mode() == 1,
              "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 override=0 still keeps attn_flash128_v2::mode() == 1 for SWA");
        check_kv_cow_disabled_by_env(
            *e121_nv4_off,
            "P1.5-5 sm121-gb10-128g-uma --kv nvfp4 override=0 dispatch_summary must report disabled_by_env");
        muse_nvfp4_d128::set_enabled_for_test(-1);
    }

    // 5c. Synthetic sm121-gb10-128g-uma + autotune=0 -> all Muse + Wave A defaults cleanly roll back to OFF/0.
    {
        const auto topo121 = make_sm121_gb10();
        ScopedCudaTopoOverride topo_guard(&topo121);
        ScopedCudaAutotuneOverride at_guard(0);
        ScopedEnvVar g_cow("STRATA_POLY_MUSE_KV_COW", nullptr);
        ScopedEnvVar g_f128("STRATA_POLY_FLASH128_V2", nullptr);
        ScopedEnvVar g_nv4("STRATA_POLY_NVFP4_PREFILL", nullptr);
        ScopedEnvVar g_scr("STRATA_POLY_DRAFT_SCREEN", nullptr);
        ScopedEnvVar g_n64("STRATA_POLY_WIDE_FAST_N64", nullptr);

        Options o_q8 = o;
        o_q8.kv_format = KvFmt::kQ8_0;
        auto e121_rb = Engine::open(o_q8);
        CHECK(!e121_rb->supports_kv_cow_prefix(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back Muse KV CoW to OFF");
        CHECK(!SaveExtraOnlyTestAccess::kv_cow_on(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back kv_cow_on() to OFF");
        CHECK(!muse_cascade_attn_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back Muse Cascade Attn to OFF");
        CHECK(!SaveExtraOnlyTestAccess::pack_prefill_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back Muse Pack Prefill to OFF");
        CHECK(attn_flash128_v2::mode() == 0,
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back Flash128 V2 to OFF");
        CHECK(nvfp4_prefill::nvfp4_mode() == 0,
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back NVFP4 prefill to OFF");
        CHECK(!nvfp4_prefill::nvfp4_no_streamk_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back nvfp4_no_streamk to OFF");
        CHECK(nvfp4_prefill::nvfp4_gu_tile_n() == 0,
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back nvfp4_gu_tile_n to 0");
        CHECK(nvfp4_prefill::nvfp4_min_rows() == 256,
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back nvfp4_min_rows to 256");
        CHECK(!muse_q8_decode_v2_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back muse_q8_decode_v2 to OFF");
        CHECK(!dense_solo_full_piece_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back dense_solo_full_piece to OFF");
        CHECK(!draft_head_screen_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back draft_head_screen_enabled() to OFF");
        if (wide_env_unset) {
            CHECK(!wide_mmvq::fast_wide_explicit_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back fast_wide_explicit_enabled() to OFF");
        }
        if (hnr_env_unset) {
            CHECK(!fast_head_norm_rope_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back fast_head_norm_rope_enabled() to OFF");
        }
        if (df2b16_env_unset) {
            CHECK(!df2_b16_fast_enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back df2_b16_fast_enabled() to OFF");
        }
        CHECK(!df2_ctx_batch_tc_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must keep df2_ctx_batch_tc_enabled() OFF");
        if (nv4_d128_env_unset) {
            CHECK(!muse_nvfp4_d128::enabled(),
                  "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back muse_nvfp4_d128::enabled() to OFF");
        }
        CHECK(!wide_mmvq::wide_fast_n64_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must keep wide_fast_n64_enabled() == false");
        CHECK(!wide_mmvq::wide_fast_n64_gt32_enabled(),
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back wide_fast_n64_gt32_enabled() to false");
        const auto td = cuda_detail::active_cuda_tier_defaults();
        CHECK(!td.cuda_gpu_embed && !td.df2_gpu_embed && !td.cuda_uma_drop && !td.bco_cold_prefix_split &&
                  !td.muse_nvfp4_dense && td.muse_prompt_batch == 0,
              "P1.5-5 sm121-gb10-128g-uma autotune=0 must roll back cuda_gpu_embed/df2_gpu_embed/uma_drop/nvfp4_dense/prompt_batch");
    }
    std::printf("  [P1.5-5] Default-OFF & sm120-96g-linux / sm121-gb10-128g-uma P0-3 topology-pinned invariants PASS\n");
}

void test_p15_nvfp4_orthogonality(const std::string& tmp) {
    std::printf("[P1.5-6] --kv nvfp4 orthogonality (KV CoW fail-closed, layer_head_pack, SWA Cascade Q8 2-stage)...\n");
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
        std::printf("  [P1.5-6] SKIP (< sm_80)\n");
        return;
    }
    MuseP15OverrideGuard guard;
    muse_nvfp4_d128::set_enabled_for_test(0);
    const MuseSpec sp = make_p15_muse_spec();
    const MuseWeights w = generate_muse_weights(sp, 7606u);
    const std::string gguf = join_path(tmp, "muse_p15_nvfp4.gguf");
    write_muse_gguf(gguf, w);

    std::vector<int32_t> pfx(96), sfx0(40), sfx1(32), sfx2(48);
    for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) ((i * 5 + 1) % (sp.n_vocab - 2) + 1);
    for (size_t i = 0; i < sfx0.size(); ++i) sfx0[i] = (int32_t) ((i * 7 + 3) % (sp.n_vocab - 2) + 1);
    for (size_t i = 0; i < sfx1.size(); ++i) sfx1[i] = (int32_t) ((i * 9 + 5) % (sp.n_vocab - 2) + 1);
    for (size_t i = 0; i < sfx2.size(); ++i) sfx2[i] = (int32_t) ((i * 11 + 7) % (sp.n_vocab - 2) + 1);

    Options opt;
    opt.model = gguf;
    opt.max_context = 512;
    opt.prompt_batch = 256;
    opt.batch = 3;
    opt.kv_format = KvFmt::kNvfp4;
    opt.kv_grow = true;
    opt.graphs = true;

    MuseGlimmer::set_kv_cow_for_test(0);
    MuseGlimmer::set_pack_prefill_for_test(0);
    set_muse_cascade_attn_for_test(0);
    attn_flash128_v2::set_mode_for_test(0);
    auto base = Engine::open(opt);
    CHECK(!base->supports_kv_cow_prefix(), "P1.5-6 base nvfp4 must not support KV CoW");

    MuseGlimmer::set_kv_cow_for_test(1);
    MuseGlimmer::set_pack_prefill_for_test(1);
    set_muse_cascade_attn_for_test(1);
    auto opt_e = Engine::open(opt);
    CHECK(!opt_e->supports_kv_cow_prefix(), "P1.5-6 --kv nvfp4 with KV_COW=1 must fail-closed");
    CHECK(opt_e->kv_cow_idx_block() == 0, "P1.5-6 --kv nvfp4 kv_cow_idx_block must be 0");

    // 1. layer_head_pack co-read parity under --kv nvfp4
    base->bind(0);
    base->eval(pfx.data(), (int) pfx.size(), false);
    base->copy_seq_many(0, {1, 2});
    opt_e->bind(0);
    opt_e->eval(pfx.data(), (int) pfx.size(), false);
    opt_e->copy_seq_many(0, {1, 2});

    const Engine::CoRead co_list[2] = {
        {1, sfx1.data(), (int) sfx1.size(), (int64_t) pfx.size()},
        {2, sfx2.data(), (int) sfx2.size(), (int64_t) pfx.size()},
    };
    base->bind(0);
    CHECK(base->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 2), "P1.5-6 base read failed");
    base->end_read();
    opt_e->bind(0);
    CHECK(opt_e->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 2), "P1.5-6 pack read failed");
    opt_e->end_read();

    float pack_diff = 0.f;
    for (int s = 0; s < 3; ++s) {
        const int32_t probe = (int32_t) (10 + s);
        base->bind(s);
        base->eval(&probe, 1, true);
        opt_e->bind(s);
        opt_e->eval(&probe, 1, true);
        pack_diff = std::max(pack_diff, max_abs_diff_f32(read_logits(*opt_e), read_logits(*base)));
    }
    if (!(pack_diff < 1e-3f)) std::fprintf(stderr, "DIAG P1.5-6 nvfp4 pack_diff=%.6e\n", pack_diff);
    CHECK(pack_diff < 1e-3f, "P1.5-6 --kv nvfp4 layer_head_pack parity failed");

    // 2. Multi-seq step() under --kv nvfp4 + CASCADE_ATTN=1 (SWA Q8 2-stage cp.async + Global NVFP4 fdec_nvfp4)
    const int seqs[3] = {0, 1, 2};
    float step_diff = 0.f;
    for (int stp = 0; stp < 3; ++stp) {
        const int32_t toks[3] = {(int32_t) (20 + stp), (int32_t) (25 + stp), (int32_t) (30 + stp)};
        base->step(seqs, toks, 3);
        opt_e->step(seqs, toks, 3);
        for (int i = 0; i < 3; ++i) {
            step_diff = std::max(step_diff, max_abs_diff_f32(read_logits_of(*opt_e, i), read_logits_of(*base, i)));
        }
    }
    if (!(step_diff < 1e-3f)) std::fprintf(stderr, "DIAG P1.5-6 nvfp4 step_diff=%.6e\n", step_diff);
    CHECK(step_diff < 1e-3f, "P1.5-6 --kv nvfp4 multi-seq step parity failed");
    std::printf("  [P1.5-6 nvfp4] cow=false pack_diff=%.2e step_diff=%.2e PASS\n", pack_diff, step_diff);
}

#endif

void run_all([[maybe_unused]] const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    test_p15_kv_cow_lifecycle_parity(tmp);
    test_p15_default_off_consistency(tmp);
    test_p15_nvfp4_orthogonality(tmp);
#else
    std::printf("[P1.5 CoW] SKIP (non-CUDA build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_cow_test", run_all);
}
