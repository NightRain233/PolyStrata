// src/poly/muse_glimmer_cascade_test.cpp - CUDA P1.5 8-warp Shared-Prefix Cascade Attention
// parity/graph test, layer_head_pack(), and Flash128 V2 2-segment CoW prefill parity.
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#include "strata/quant/fp16.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#include "muse_kernels.hpp"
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
void test_p15_cascade_attn_parity_and_graph(const std::string& tmp) {
    std::printf("[P1.5-2] 8-Warp Shared-Prefix Cascade Attention parity & CUDA Graph safety (FP16 & Q8_0)...\n");
    if (!p15_cuda_sm80_ok()) {
        std::printf("  [P1.5-2] SKIP (< sm_80)\n");
        return;
    }
    MuseP15OverrideGuard guard;
    const MuseSpec sp = make_p15_muse_spec();
    const MuseWeights w = generate_muse_weights(sp, 7202u);
    const std::string gguf = join_path(tmp, "muse_p15_cascade.gguf");
    write_muse_gguf(gguf, w);

    std::vector<int32_t> pfx_a(384), pfx_b(320), solo_toks(100);
    for (size_t i = 0; i < pfx_a.size(); ++i) pfx_a[i] = (int32_t) ((i * 5 + 1) % (sp.n_vocab - 2) + 1);
    for (size_t i = 0; i < pfx_b.size(); ++i) pfx_b[i] = (int32_t) ((i * 9 + 7) % (sp.n_vocab - 2) + 1);
    for (size_t i = 0; i < solo_toks.size(); ++i) solo_toks[i] = (int32_t) ((i * 13 + 3) % (sp.n_vocab - 2) + 1);

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        // Baseline (non-CoW, non-Cascade)
        MuseGlimmer::set_kv_cow_for_test(0);
        set_muse_cascade_attn_for_test(0);
        MuseGlimmer::set_pack_prefill_for_test(0);
        attn_flash128_v2::set_mode_for_test(0);

        Options o_base;
        o_base.model = gguf;
        o_base.max_context = 1024;
        o_base.prompt_batch = 512;
        o_base.batch = 16;
        o_base.kv_format = fmt;
        o_base.kv_grow = true;
        o_base.graphs = true;
        auto base = Engine::open(o_base);

        // Cascade + KV CoW
        MuseGlimmer::set_kv_cow_for_test(1);
        set_muse_cascade_attn_for_test(1);
        auto casc = Engine::open(o_base);
        CHECK(casc->supports_kv_cow_prefix(), "P1.5-2 casc must support KV CoW");
        CHECK(muse_cascade_attn_enabled(), "P1.5-2 cascade must be enabled");

        // ---- 2a: Full shared prefix C=16 (and C=4), pfx_len=384, 0-suffix start + 4 consecutive graph steps ----
        base->bind(0);
        base->eval(pfx_a.data(), 384, false);
        std::vector<int> dsts15;
        for (int s = 1; s < 16; ++s) dsts15.push_back(s);
        base->copy_seq_many(0, dsts15);

        casc->bind(0);
        casc->eval(pfx_a.data(), 384, false);
        const uint64_t slab_a = casc->capture_kv_cow_prefix(384, 384, nullptr);
        CHECK(slab_a > 0, "P1.5-2 capture slab_a failed");
        casc->copy_seq_many(0, dsts15);

        // First test C=4 subset at pos == 384 (0 prior suffix!)
        int seqs4[4] = {0, 1, 2, 3};
        int32_t t4[4] = {2, 3, 4, 5};
        base->step(seqs4, t4, 4);
        casc->step(seqs4, t4, 4);
        float max_c4 = 0.f;
        for (int i = 0; i < 4; ++i) max_c4 = std::max(max_c4, max_abs_diff_f32(read_logits_of(*casc, i), read_logits_of(*base, i)));
        if (!(max_c4 < 3e-4f)) std::fprintf(stderr, "DIAG P1.5-2 %s max_c4=%.6e\n", kv_fmt_name(fmt), max_c4);
        CHECK(max_c4 < 3e-4f, "P1.5-2 C=4 0-suffix Cascade parity failed");

        // Reset seq 0..3 back to 384 by remounting, then run full C=16 for 4 consecutive steps (graph capture + 3 replays!)
        std::vector<uint8_t> st_a(casc->state_bytes());
        casc->bind(4);
        casc->save_state(st_a.data());
        for (int s = 0; s < 4; ++s) {
            base->copy_seq(4, s);
            casc->bind(s);
            CHECK(casc->mount_kv_cow_prefix(slab_a, 384), "P1.5-2 remount slab_a failed");
            casc->load_state(st_a.data(), 384);
        }
        int seqs16[16];
        for (int i = 0; i < 16; ++i) seqs16[i] = i;
        float max_c16 = 0.f;
        float max_c16_stp[4] = {};
        for (int stp = 0; stp < 4; ++stp) {
            int32_t t16[16];
            for (int i = 0; i < 16; ++i) t16[i] = (int32_t) ((stp * 17 + i * 3 + 1) % (sp.n_vocab - 2) + 1);
            base->step(seqs16, t16, 16);
            casc->step(seqs16, t16, 16);
            for (int i = 0; i < 16; ++i) {
                const float d = max_abs_diff_f32(read_logits_of(*casc, i), read_logits_of(*base, i));
                max_c16_stp[stp] = std::max(max_c16_stp[stp], d);
                max_c16 = std::max(max_c16, d);
            }
        }
        std::printf("  [P1.5-2 %s C16 steps] s0=%.2e s1=%.2e s2=%.2e s3=%.2e\n", kv_fmt_name(fmt), max_c16_stp[0],
                    max_c16_stp[1], max_c16_stp[2], max_c16_stp[3]);
        if (!(max_c16 < 3e-4f)) std::fprintf(stderr, "DIAG P1.5-2 %s max_c16=%.6e\n", kv_fmt_name(fmt), max_c16);
        CHECK(max_c16 < 3e-4f, "P1.5-2 C=16 4-step dynamic-at graph Cascade parity failed");

        // ---- 2b: Multi-token (m=2 per seq on C=4) direct Cascade kernel test (0-suffix & non-zero suffix) ----
        float max_m2 = 0.f;
        {
            constexpr int kC = 4, kM = 2, kRows = kC * kM, kNH = 32, kNKV = 2, kD = 128;
            constexpr int64_t kPfx = 384, kSfxCap = 32;
            const int64_t p0s[kC] = {kPfx, kPfx, kPfx + 17, kPfx + 9};  // 2 at 0-suffix boundary, 2 with suffix
            const float kScale = 1.0f / std::sqrt(float(kD));
            const size_t kv_row = size_t(kNKV) * kD, sc_row = size_t(kNKV) * (kD / 32);
            const bool is_q8 = (fmt == KvFmt::kQ8_0);

            std::vector<float> h_q(size_t(kRows) * kNH * kD);
            uint32_t rng = 0x7202b000u ^ (is_q8 ? 1u : 0u);
            auto rf = [&]() -> float {
                rng = rng * 1664525u + 1013904223u;
                return (float(rng >> 8) * (1.0f / 8388608.0f) - 1.0f) * 0.5f;
            };
            for (float& x : h_q) x = rf();

            auto make_kv = [&](int64_t n_rows, std::vector<uint16_t>& k16, std::vector<uint16_t>& v16,
                               std::vector<int8_t>& kc, std::vector<int8_t>& vc,
                               std::vector<uint16_t>& ks, std::vector<uint16_t>& vs) {
                k16.resize(size_t(n_rows) * kv_row);
                v16.resize(size_t(n_rows) * kv_row);
                kc.resize(size_t(n_rows) * kv_row);
                vc.resize(size_t(n_rows) * kv_row);
                ks.resize(size_t(n_rows) * sc_row);
                vs.resize(size_t(n_rows) * sc_row);
                for (int64_t r = 0; r < n_rows; ++r) {
                    for (int kh = 0; kh < kNKV; ++kh) {
                        for (int sb = 0; sb < kD / 32; ++sb) {
                            float kf[32], vf[32], amk = 0.f, amv = 0.f;
                            for (int j = 0; j < 32; ++j) {
                                kf[j] = rf(); vf[j] = rf();
                                amk = std::max(amk, std::fabs(kf[j]));
                                amv = std::max(amv, std::fabs(vf[j]));
                            }
                            const uint16_t dk16 = strata::quant::fp32_to_fp16(amk / 127.f);
                            const uint16_t dv16 = strata::quant::fp32_to_fp16(amv / 127.f);
                            const float rdk = strata::quant::fp16_to_fp32(dk16);
                            const float rdv = strata::quant::fp16_to_fp32(dv16);
                            const float idk = rdk > 0.f ? 1.f / rdk : 0.f;
                            const float idv = rdv > 0.f ? 1.f / rdv : 0.f;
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

            std::vector<uint16_t> pk16, pv16, pks, pvs;
            std::vector<int8_t> pkc, pvc;
            make_kv(kPfx, pk16, pv16, pkc, pvc, pks, pvs);
            std::vector<uint16_t> sk16[kC], sv16[kC], sks[kC], svs[kC];
            std::vector<int8_t> skc[kC], svc[kC];
            for (int s = 0; s < kC; ++s) make_kv(kSfxCap, sk16[s], sv16[s], skc[s], svc[s], sks[s], svs[s]);

            cudaStream_t st = nullptr;
            CHECK(cudaStreamCreate(&st) == cudaSuccess, "P1.5-2b stream");
            std::vector<void*> allocs;
            auto dalloc = [&](size_t bytes) -> void* {
                void* p = nullptr;
                CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "P1.5-2b cudaMalloc");
                allocs.push_back(p);
                return p;
            };
            struct Cleanup2b {
                cudaStream_t s;
                std::vector<void*>& a;
                ~Cleanup2b() {
                    for (void* p : a) cudaFree(p);
                    if (s) cudaStreamDestroy(s);
                }
            } cl2b{st, allocs};

            const size_t q_bytes = h_q.size() * sizeof(float);
            float* d_q = (float*) dalloc(q_bytes);
            float* d_out_c = (float*) dalloc(q_bytes);
            float* d_out_r = (float*) dalloc(q_bytes);
            const size_t score_n = size_t(kRows) * kNH * 64u * 130u;
            float* d_score = (float*) dalloc(score_n * sizeof(float));
            CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "P1.5-2b q h2d");

            void *d_pk = nullptr, *d_pv = nullptr;
            uint16_t *d_pks = nullptr, *d_pvs = nullptr;
            void *d_sk[kC] = {}, *d_sv[kC] = {};
            uint16_t *d_sks[kC] = {}, *d_svs[kC] = {};
            long long* d_at[kC] = {};
            if (is_q8) {
                d_pk = dalloc(pkc.size()); d_pv = dalloc(pvc.size());
                d_pks = (uint16_t*) dalloc(pks.size() * sizeof(uint16_t));
                d_pvs = (uint16_t*) dalloc(pvs.size() * sizeof(uint16_t));
                CHECK(cudaMemcpy(d_pk, pkc.data(), pkc.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pv, pvc.data(), pvc.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pks, pks.data(), pks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pvs, pvs.data(), pvs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                      "P1.5-2b pfx q8 h2d");
            } else {
                d_pk = dalloc(pk16.size() * sizeof(uint16_t)); d_pv = dalloc(pv16.size() * sizeof(uint16_t));
                CHECK(cudaMemcpy(d_pk, pk16.data(), pk16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pv, pv16.data(), pv16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                      "P1.5-2b pfx f16 h2d");
            }
            for (int s = 0; s < kC; ++s) {
                d_at[s] = (long long*) dalloc(4 * sizeof(long long));
                const long long at_host[4] = {p0s[s], 0, p0s[s] + 1, 0};
                CHECK(cudaMemcpy(d_at[s], at_host, sizeof(at_host), cudaMemcpyHostToDevice) == cudaSuccess, "P1.5-2b at");
                if (is_q8) {
                    d_sk[s] = dalloc(skc[s].size()); d_sv[s] = dalloc(svc[s].size());
                    d_sks[s] = (uint16_t*) dalloc(sks[s].size() * sizeof(uint16_t));
                    d_svs[s] = (uint16_t*) dalloc(svs[s].size() * sizeof(uint16_t));
                    CHECK(cudaMemcpy(d_sk[s], skc[s].data(), skc[s].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_sv[s], svc[s].data(), svc[s].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_sks[s], sks[s].data(), sks[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_svs[s], svs[s].data(), svs[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                          "P1.5-2b sfx q8 h2d");
                } else {
                    d_sk[s] = dalloc(sk16[s].size() * sizeof(uint16_t));
                    d_sv[s] = dalloc(sv16[s].size() * sizeof(uint16_t));
                    CHECK(cudaMemcpy(d_sk[s], sk16[s].data(), sk16[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_sv[s], sv16[s].data(), sv16[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                          "P1.5-2b sfx f16 h2d");
                }
            }

            MuseCascadeGroup grp{};
            grp.f16 = !is_q8;
            grp.pfx_kc = d_pk; grp.pfx_vc = d_pv; grp.pfx_ks = d_pks; grp.pfx_vs = d_pvs;
            grp.pfx_len = kPfx; grp.rs = kv_row;
            grp.n_seqs = kC; grp.n_rows = kRows;
            for (int s = 0; s < kC; ++s) {
                grp.sfx_kc[s] = d_sk[s]; grp.sfx_vc[s] = d_sv[s];
                grp.sfx_ks[s] = d_sks[s]; grp.sfx_vs[s] = d_svs[s];
                grp.at[s] = d_at[s];
                grp.seq_row0[s] = s * kM;
                grp.seq_tokens[s] = kM;
                grp.seq_sfx_sized[s] = int(kSfxCap);
            }
            for (int r = 0; r < kRows; ++r) {
                grp.q[r] = d_q + size_t(r) * kNH * kD;
                grp.out[r] = d_out_c + size_t(r) * kNH * kD;
            }
            CHECK(muse_cascade_group_plan(grp, d_score, score_n, kD, kNH, kNKV), "P1.5-2b cascade plan failed");
            muse_cascade_group_run(grp, kD, kNH, kNKV, kScale, st);

            for (int s = 0; s < kC; ++s) {
                const float* qs = d_q + size_t(s * kM) * kNH * kD;
                float* os = d_out_r + size_t(s * kM) * kNH * kD;
                CHECK(attend_g16_2seg(qs, is_q8 ? nullptr : (const uint16_t*) d_pk,
                                      is_q8 ? nullptr : (const uint16_t*) d_pv,
                                      is_q8 ? nullptr : (const uint16_t*) d_sk[s],
                                      is_q8 ? nullptr : (const uint16_t*) d_sv[s],
                                      is_q8 ? (const int8_t*) d_pk : nullptr, d_pks,
                                      is_q8 ? (const int8_t*) d_pv : nullptr, d_pvs,
                                      is_q8 ? (const int8_t*) d_sk[s] : nullptr, d_sks[s],
                                      is_q8 ? (const int8_t*) d_sv[s] : nullptr, d_svs[s],
                                      is_q8, kPfx, p0s[s], kM, d_score, score_n, os, kD, kNH, kNKV, kScale, 0, 0,
                                      nullptr, 0, st),
                      "P1.5-2b ref attend_g16_2seg failed");
            }
            std::vector<float> h_c(h_q.size()), h_r(h_q.size());
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(h_c.data(), d_out_c, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(h_r.data(), d_out_r, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P1.5-2b readback");
            max_m2 = max_abs_diff_f32(h_c, h_r);
            if (!(max_m2 < 1e-4f)) std::fprintf(stderr, "DIAG P1.5-2b %s max_m2=%.6e\n", kv_fmt_name(fmt), max_m2);
            CHECK(max_m2 < 1e-4f, "P1.5-2b C=4 m=2 direct Cascade parity failed");
        }

        // ---- 2c: Mixed prefix batch (2 seqs sharing A + 2 seqs sharing B + 1 seq no CoW) ----
        // Use seqs 0,1 (slab_a), seqs 6,7 (slab_b), seq 8 (solo, no CoW)
        base->bind(6);
        base->reset();
        base->eval(pfx_b.data(), 320, false);
        base->copy_seq(6, 7);
        base->bind(8);
        base->reset();
        base->eval(solo_toks.data(), 100, false);

        casc->bind(6);
        casc->reset();
        casc->eval(pfx_b.data(), 320, false);
        const uint64_t slab_b = casc->capture_kv_cow_prefix(320, 320, nullptr);
        CHECK(slab_b > 0 && slab_b != slab_a, "P1.5-2 capture slab_b failed");
        casc->copy_seq(6, 7);
        casc->bind(8);
        casc->reset();
        casc->eval(solo_toks.data(), 100, false);
        CHECK(casc->kv_cow_bound_len() == 0, "P1.5-2 solo seq 8 must have no CoW");

        int mix_seqs[5] = {0, 1, 6, 7, 8};
        float max_mix = 0.f;
        for (int stp = 0; stp < 3; ++stp) {
            int32_t tm[5] = {(int32_t) (20 + stp), (int32_t) (25 + stp), (int32_t) (30 + stp),
                             (int32_t) (35 + stp), (int32_t) (40 + stp)};
            base->step(mix_seqs, tm, 5);
            casc->step(mix_seqs, tm, 5);
            for (int i = 0; i < 5; ++i) {
                max_mix = std::max(max_mix, max_abs_diff_f32(read_logits_of(*casc, i), read_logits_of(*base, i)));
            }
        }
        // FP16 stays < 3e-4; Q8_0 across 7 cumulative multi-seq steps (4 in C16 + 3 in mixed5) can cross a 1-code
        // Q8_0 rounding boundary between 1-seg and 2-seg Cascade (~4.5e-4, matching P1.5-1 Q8_0 1e-3 tolerance).
        const float mix_tol = (fmt == KvFmt::kFp16) ? 3e-4f : 1e-3f;
        if (!(max_mix < mix_tol)) std::fprintf(stderr, "DIAG P1.5-2 %s max_mix=%.6e\n", kv_fmt_name(fmt), max_mix);
        CHECK(max_mix < mix_tol, "P1.5-2 mixed-prefix 5-seq Cascade parity failed");

        for (int s = 0; s < 16; ++s) {
            casc->bind(s);
            casc->reset();
        }
        casc->release_kv_cow_prefix(slab_a);
        casc->release_kv_cow_prefix(slab_b);
        std::printf("  [P1.5-2 %s] C4_0sfx=%.2e C16_4stp=%.2e m2=%.2e mixed5=%.2e PASS\n",
                    kv_fmt_name(fmt), max_c4, max_c16, max_m2, max_mix);
    }
}


void test_p15_pack_prefill_and_flash128_v2_2seg(const std::string& tmp) {
    std::printf("[P1.5-3] MuseGlimmer::layer_head_pack & attn_flash128_v2 Small-Row Split-K / 2-Seg parity...\n");
    if (!p15_cuda_sm80_ok()) {
        std::printf("  [P1.5-3] SKIP (< sm_80)\n");
        return;
    }
    MuseP15OverrideGuard guard;

    // ---- 3a: End-to-end layer_head_pack via read(..., co, n_co) with shared CoW prefix ----
    const MuseSpec sp = make_p15_muse_spec();
    const MuseWeights w = generate_muse_weights(sp, 7303u);
    const std::string gguf = join_path(tmp, "muse_p15_pack.gguf");
    write_muse_gguf(gguf, w);

    std::vector<int32_t> pfx(256);
    for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = (int32_t) ((i * 7 + 2) % (sp.n_vocab - 2) + 1);
    std::vector<int32_t> sfx0(40), sfx1(32), sfx2(48), sfx3(85);
    auto fill_sfx = [&](std::vector<int32_t>& v, int salt) {
        for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) ((i * 11 + salt) % (sp.n_vocab - 2) + 1);
    };
    fill_sfx(sfx0, 3);
    fill_sfx(sfx1, 13);
    fill_sfx(sfx2, 23);
    fill_sfx(sfx3, 33);

    for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
        Options opt;
        opt.model = gguf;
        opt.max_context = 1024;
        opt.prompt_batch = 512;
        opt.batch = 4;
        opt.kv_format = fmt;
        opt.kv_grow = true;
        opt.graphs = false;

        MuseGlimmer::set_kv_cow_for_test(0);
        MuseGlimmer::set_pack_prefill_for_test(0);
        set_muse_cascade_attn_for_test(0);
        attn_flash128_v2::set_mode_for_test(0);
        attn_flash128_v2::set_force_splitk_for_test(0);
        auto ref = Engine::open(opt);
        ref->bind(0);
        ref->eval(pfx.data(), 256, false);
        ref->copy_seq_many(0, {1, 2, 3});
        const Engine::CoRead co_list[3] = {
            {1, sfx1.data(), (int) sfx1.size(), 256},
            {2, sfx2.data(), (int) sfx2.size(), 256},
            {3, sfx3.data(), (int) sfx3.size(), 256},
        };
        ref->bind(0);
        CHECK(ref->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 3), "P1.5-3 ref read failed");
        ref->end_read();

        // (i) layer_head_pack + KV_COW (FLASH128_V2=0) vs baseline (PACK=0, COW=0, V2=0)
        MuseGlimmer::set_kv_cow_for_test(1);
        MuseGlimmer::set_pack_prefill_for_test(1);
        attn_flash128_v2::set_mode_for_test(0);
        attn_flash128_v2::set_force_splitk_for_test(0);
        auto pk0 = Engine::open(opt);
        pk0->bind(0);
        pk0->eval(pfx.data(), 256, false);
        const uint64_t slab0 = pk0->capture_kv_cow_prefix(256, 256, nullptr);
        CHECK(slab0 > 0, "P1.5-3 capture slab0 failed");
        pk0->copy_seq_many(0, {1, 2, 3});
        pk0->bind(0);
        CHECK(pk0->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 3), "P1.5-3 pack0 read failed");
        pk0->end_read();

        // (ii) layer_head_pack + KV_COW + 2-seg Flash128 V2 (mode=1, sk=4)
        attn_flash128_v2::set_mode_for_test(1);
        attn_flash128_v2::set_force_splitk_for_test(4);
        auto pk = Engine::open(opt);
        pk->bind(0);
        pk->eval(pfx.data(), 256, false);
        const uint64_t slab = pk->capture_kv_cow_prefix(256, 256, nullptr);
        CHECK(slab > 0, "P1.5-3 capture slab failed");
        pk->copy_seq_many(0, {1, 2, 3});
        pk->bind(0);
        CHECK(pk->read(sfx0.data(), (int) sfx0.size(), nullptr, 0, nullptr, co_list, 3), "P1.5-3 pack read failed");
        pk->end_read();

        float worst0 = 0.f, worst = 0.f;
        const float tol0 = (fmt == KvFmt::kFp16) ? 1e-3f : 2e-3f;
        const float tol = (fmt == KvFmt::kFp16) ? 2e-3f : 1e-2f;  // Q8_0 mode=1 uses v7a INT8 QK (~5-7e-3 as in 7I)
        for (int s = 0; s < 4; ++s) {
            const int32_t probe = (int32_t) (5 + s);
            ref->bind(s);
            ref->eval(&probe, 1, true);
            const auto rlog = read_logits(*ref);
            pk0->bind(s);
            pk0->eval(&probe, 1, true);
            worst0 = std::max(worst0, max_abs_diff_f32(read_logits(*pk0), rlog));
            pk->bind(s);
            pk->eval(&probe, 1, true);
            worst = std::max(worst, max_abs_diff_f32(read_logits(*pk), rlog));
        }
        if (!(worst0 < tol0)) std::fprintf(stderr, "DIAG P1.5-3a %s pack_v0=%.6e tol=%.6e\n", kv_fmt_name(fmt), worst0, tol0);
        if (!(worst < tol)) std::fprintf(stderr, "DIAG P1.5-3a %s pack_v2=%.6e tol=%.6e\n", kv_fmt_name(fmt), worst, tol);
        CHECK(worst0 < tol0, "P1.5-3 layer_head_pack (v2=0) parity failed");
        CHECK(worst < tol, "P1.5-3 layer_head_pack + 2-seg Flash128 V2 parity failed");
        for (int s = 0; s < 4; ++s) {
            pk0->bind(s);
            pk0->reset();
            pk->bind(s);
            pk->reset();
        }
        pk0->release_kv_cow_prefix(slab0);
        pk->release_kv_cow_prefix(slab);
        std::printf("  [P1.5-3a %s] layer_head_pack(pk.n=4, m=205) v2=0:%.3e v2=1(2-seg sk=4):%.3e PASS\n",
                    kv_fmt_name(fmt), worst0, worst);
    }

    // ---- 3b: Direct attn_flash128_v2::try_launch_2seg unit test (FP16 & Q8_0, Mode 1 & 2, rows=85, sk=4/8) ----
    if (!attn_flash128_v2::device_supported_safe()) {
        std::printf("  [P1.5-3b] SKIP (< sm_80)\n");
        return;
    }
    const bool has_fp8 = attn_flash128_v2::device_supported_fp8();
    constexpr int kNHead = 32, kKvHeads = 2, kDim = 128;
    const float kScale = 1.0f / std::sqrt(float(kDim));
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "P1.5-3b stream");
    struct StreamGuard {
        cudaStream_t s;
        ~StreamGuard() {
            if (s) cudaStreamDestroy(s);
        }
    } sg{st};

    auto run_2seg_case = [&](const char* label, int rows, int64_t pfx_len, int64_t pos, int force_sk) {
        const int64_t kv_len = pos + rows;
        const int64_t sfx_len = std::max<int64_t>(1, kv_len - pfx_len);
        const size_t q_elems = size_t(rows) * kNHead * kDim;
        const size_t kv_row = size_t(kKvHeads) * kDim;
        const size_t sc_row = size_t(kKvHeads) * (kDim / 32);

        std::vector<float> h_q(q_elems);
        std::vector<uint16_t> h_k16(size_t(kv_len) * kv_row), h_v16(size_t(kv_len) * kv_row);
        std::vector<int8_t> h_kc(size_t(kv_len) * kv_row), h_vc(size_t(kv_len) * kv_row);
        std::vector<uint16_t> h_ks(size_t(kv_len) * sc_row), h_vs(size_t(kv_len) * sc_row);
        uint32_t rng = 0x51a7c0deu ^ uint32_t(pos) ^ uint32_t(pfx_len);
        auto randf = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(rng >> 8) * (1.0f / 8388608.0f) - 1.0f) * 0.5f;
        };
        for (float& x : h_q) x = randf();
        for (int64_t r = 0; r < kv_len; ++r) {
            for (int kh = 0; kh < kKvHeads; ++kh) {
                for (int sg_i = 0; sg_i < kDim / 32; ++sg_i) {
                    float kf[32], vf[32], amk = 0.f, amv = 0.f;
                    for (int j = 0; j < 32; ++j) {
                        kf[j] = randf();
                        vf[j] = randf();
                        amk = std::max(amk, std::fabs(kf[j]));
                        amv = std::max(amv, std::fabs(vf[j]));
                    }
                    const float dk = amk / 127.f, dv = amv / 127.f;
                    const uint16_t dk16 = strata::quant::fp32_to_fp16(dk);
                    const uint16_t dv16 = strata::quant::fp32_to_fp16(dv);
                    const float rdk = strata::quant::fp16_to_fp32(dk16);
                    const float rdv = strata::quant::fp16_to_fp32(dv16);
                    const float idk = rdk > 0.f ? 1.f / rdk : 0.f;
                    const float idv = rdv > 0.f ? 1.f / rdv : 0.f;
                    const size_t sidx = size_t(r) * sc_row + size_t(kh) * 4 + size_t(sg_i);
                    h_ks[sidx] = dk16;
                    h_vs[sidx] = dv16;
                    const size_t base_i = size_t(r) * kv_row + size_t(kh) * kDim + size_t(sg_i) * 32;
                    for (int j = 0; j < 32; ++j) {
                        h_k16[base_i + j] = strata::quant::fp32_to_fp16(kf[j]);
                        h_v16[base_i + j] = strata::quant::fp32_to_fp16(vf[j]);
                        h_kc[base_i + j] = (int8_t) std::clamp((int) std::lrintf(kf[j] * idk), -127, 127);
                        h_vc[base_i + j] = (int8_t) std::clamp((int) std::lrintf(vf[j] * idv), -127, 127);
                    }
                }
            }
        }

        float *d_q = nullptr, *d_out = nullptr, *d_ref = nullptr;
        uint16_t *d_k16 = nullptr, *d_v16 = nullptr, *d_pk16 = nullptr, *d_pv16 = nullptr, *d_sk16 = nullptr,
                 *d_sv16 = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr, *d_pkc = nullptr, *d_pvc = nullptr, *d_skc = nullptr, *d_svc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr, *d_pks = nullptr, *d_pvs = nullptr, *d_sks = nullptr,
                 *d_svs = nullptr;
        CHECK(cudaMalloc(&d_q, q_elems * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_out, q_elems * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_ref, q_elems * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_k16, size_t(kv_len) * kv_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_v16, size_t(kv_len) * kv_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_kc, size_t(kv_len) * kv_row) == cudaSuccess &&
                  cudaMalloc(&d_vc, size_t(kv_len) * kv_row) == cudaSuccess &&
                  cudaMalloc(&d_ks, size_t(kv_len) * sc_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_vs, size_t(kv_len) * sc_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_sk16, size_t(sfx_len) * kv_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_sv16, size_t(sfx_len) * kv_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_skc, size_t(sfx_len) * kv_row) == cudaSuccess &&
                  cudaMalloc(&d_svc, size_t(sfx_len) * kv_row) == cudaSuccess &&
                  cudaMalloc(&d_sks, size_t(sfx_len) * sc_row * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&d_svs, size_t(sfx_len) * sc_row * sizeof(uint16_t)) == cudaSuccess,
              "P1.5-3b alloc");
        if (pfx_len > 0) {
            CHECK(cudaMalloc(&d_pk16, size_t(pfx_len) * kv_row * sizeof(uint16_t)) == cudaSuccess &&
                      cudaMalloc(&d_pv16, size_t(pfx_len) * kv_row * sizeof(uint16_t)) == cudaSuccess &&
                      cudaMalloc(&d_pkc, size_t(pfx_len) * kv_row) == cudaSuccess &&
                      cudaMalloc(&d_pvc, size_t(pfx_len) * kv_row) == cudaSuccess &&
                      cudaMalloc(&d_pks, size_t(pfx_len) * sc_row * sizeof(uint16_t)) == cudaSuccess &&
                      cudaMalloc(&d_pvs, size_t(pfx_len) * sc_row * sizeof(uint16_t)) == cudaSuccess,
                  "P1.5-3b pfx alloc");
        }
        struct FreeAll {
            std::vector<void*> ptrs;
            ~FreeAll() {
                for (void* p : ptrs)
                    if (p) cudaFree(p);
            }
        } fa{{d_q, d_out, d_ref, d_k16, d_v16, d_kc, d_vc, d_ks, d_vs, d_pk16, d_pv16, d_pkc, d_pvc, d_pks, d_pvs,
              d_sk16, d_sv16, d_skc, d_svc, d_sks, d_svs}};

        CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_k16, h_k16.data(), size_t(kv_len) * kv_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                  cudaMemcpy(d_v16, h_v16.data(), size_t(kv_len) * kv_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                  cudaMemcpy(d_kc, h_kc.data(), size_t(kv_len) * kv_row, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_vc, h_vc.data(), size_t(kv_len) * kv_row, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_ks, h_ks.data(), size_t(kv_len) * sc_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                  cudaMemcpy(d_vs, h_vs.data(), size_t(kv_len) * sc_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess,
              "P1.5-3b h2d full");
        if (pfx_len > 0) {
            CHECK(cudaMemcpy(d_pk16, h_k16.data(), size_t(pfx_len) * kv_row * sizeof(uint16_t),
                             cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pv16, h_v16.data(), size_t(pfx_len) * kv_row * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pkc, h_kc.data(), size_t(pfx_len) * kv_row, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pvc, h_vc.data(), size_t(pfx_len) * kv_row, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pks, h_ks.data(), size_t(pfx_len) * sc_row * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_pvs, h_vs.data(), size_t(pfx_len) * sc_row * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_sk16, h_k16.data() + size_t(pfx_len) * kv_row,
                                 size_t(kv_len - pfx_len) * kv_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_sv16, h_v16.data() + size_t(pfx_len) * kv_row,
                                 size_t(kv_len - pfx_len) * kv_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_skc, h_kc.data() + size_t(pfx_len) * kv_row, size_t(kv_len - pfx_len) * kv_row,
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_svc, h_vc.data() + size_t(pfx_len) * kv_row, size_t(kv_len - pfx_len) * kv_row,
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_sks, h_ks.data() + size_t(pfx_len) * sc_row,
                                 size_t(kv_len - pfx_len) * sc_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_svs, h_vs.data() + size_t(pfx_len) * sc_row,
                                 size_t(kv_len - pfx_len) * sc_row * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                  "P1.5-3b h2d split");
        }

        // Single-segment reference via attend_g16_2seg (exact FP32-accumulated FlashDecoding reference).
        float* d_score = nullptr;
        const size_t score_n = 16u * kNHead * 64u * 130u;
        CHECK(cudaMalloc(&d_score, score_n * sizeof(float)) == cudaSuccess, "P1.5-3b score alloc");
        struct ScoreFree {
            float* p;
            ~ScoreFree() {
                if (p) cudaFree(p);
            }
        } sf{d_score};

        auto run_ref = [&](bool is_q8) -> std::vector<float> {
            CHECK(cudaMemsetAsync(d_ref, 0, q_elems * sizeof(float), st) == cudaSuccess, "P1.5-3b ref memset");
            CHECK(attend_g16_2seg(d_q, nullptr, nullptr, is_q8 ? nullptr : d_k16, is_q8 ? nullptr : d_v16, nullptr,
                                  nullptr, nullptr, nullptr, is_q8 ? d_kc : nullptr, is_q8 ? d_ks : nullptr,
                                  is_q8 ? d_vc : nullptr, is_q8 ? d_vs : nullptr, is_q8, 0, pos, rows, d_score, score_n,
                                  d_ref, kDim, kNHead, kKvHeads, kScale, 0, 0, nullptr, 0, st),
                  "P1.5-3b ref attend_g16_2seg failed");
            std::vector<float> out(q_elems);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(out.data(), d_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P1.5-3b ref readback");
            return out;
        };

        auto run_v2 = [&](bool is_q8, int mode_i) -> std::vector<float> {
            attn_flash128_v2::set_mode_for_test(mode_i);
            attn_flash128_v2::set_force_splitk_for_test(force_sk);
            CHECK(cudaMemsetAsync(d_out, 0, q_elems * sizeof(float), st) == cudaSuccess, "P1.5-3b v2 memset");
            const bool launched = attn_flash128_v2::try_launch_2seg(
                d_q, is_q8 ? nullptr : (pfx_len > 0 ? d_sk16 : d_k16), is_q8 ? nullptr : (pfx_len > 0 ? d_sv16 : d_v16),
                d_out, rows, kNHead, kKvHeads, pos, kScale, 0, 0, nullptr, 0.0f,
                is_q8 ? (pfx_len > 0 ? d_skc : d_kc) : nullptr, is_q8 ? (pfx_len > 0 ? d_sks : d_ks) : nullptr, kv_row,
                sc_row, is_q8 ? (pfx_len > 0 ? d_svc : d_vc) : nullptr, is_q8 ? (pfx_len > 0 ? d_svs : d_vs) : nullptr,
                kv_row, sc_row, is_q8 ? nullptr : d_pk16, is_q8 ? nullptr : d_pv16, is_q8 ? d_pkc : nullptr,
                is_q8 ? d_pks : nullptr, is_q8 ? d_pvc : nullptr, is_q8 ? d_pvs : nullptr, pfx_len, st);
            CHECK(launched, "P1.5-3b try_launch_2seg unexpectedly declined");
            std::vector<float> out(q_elems);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P1.5-3b v2 readback");
            return out;
        };

        auto run_v2_1seg = [&](bool is_q8, int mode_i) -> std::vector<float> {
            attn_flash128_v2::set_mode_for_test(mode_i);
            attn_flash128_v2::set_force_splitk_for_test(force_sk);
            CHECK(cudaMemsetAsync(d_out, 0, q_elems * sizeof(float), st) == cudaSuccess, "P1.5-3b v2_1s memset");
            const bool launched = attn_flash128_v2::try_launch(
                d_q, is_q8 ? nullptr : d_k16, is_q8 ? nullptr : d_v16, d_out, rows, kNHead, kKvHeads, pos, kScale, 0, 0,
                nullptr, 0.0f, is_q8 ? d_kc : nullptr, is_q8 ? d_ks : nullptr, kv_row, sc_row, is_q8 ? d_vc : nullptr,
                is_q8 ? d_vs : nullptr, kv_row, sc_row, st);
            CHECK(launched, "P1.5-3b try_launch 1seg unexpectedly declined");
            std::vector<float> out(q_elems);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P1.5-3b v2_1s readback");
            return out;
        };

        for (bool is_q8 : {false, true}) {
            const auto ref = run_ref(is_q8);
            const auto m1 = run_v2(is_q8, 1);
            const float d1 = max_abs_diff_f32(m1, ref);
            const float m1_tol = is_q8 ? 1e-2f : 2e-3f;
            if (!(d1 < m1_tol)) std::fprintf(stderr, "DIAG P1.5-3b %s %s m1=%.6e\n", label, is_q8 ? "Q8_0" : "FP16", d1);
            CHECK(d1 < m1_tol, "P1.5-3b try_launch_2seg mode=1 parity failed");
            float d1_vs_1seg = 0.f;
            if (pfx_len > 0 && pos >= 4096) {
                d1_vs_1seg = max_abs_diff_f32(m1, run_v2_1seg(is_q8, 1));
                if (!(d1_vs_1seg == 0.f))
                    std::fprintf(stderr, "DIAG P1.5-3b %s %s m1_vs_1seg=%.6e\n", label, is_q8 ? "Q8_0" : "FP16", d1_vs_1seg);
                CHECK(d1_vs_1seg == 0.f, "P1.5-3b 2-seg vs 1-seg mode=1 must be bit-exact");
            }
            std::printf("  [P1.5-3b %s %s mode=1] vs_ref=%.3e vs_1seg=%.1e PASS\n", label, is_q8 ? "Q8_0" : "FP16", d1,
                        d1_vs_1seg);
            if (has_fp8) {
                const auto m2 = run_v2(is_q8, 2);
                const float d2 = max_abs_diff_f32(m2, ref);
                if (!(d2 < 2e-2f)) std::fprintf(stderr, "DIAG P1.5-3b %s %s m2=%.6e\n", label, is_q8 ? "Q8_0" : "FP16", d2);
                CHECK(d2 < 2e-2f, "P1.5-3b try_launch_2seg mode=2 (FP8) parity failed");
                float d2_vs_1seg = 0.f;
                if (pfx_len > 0 && pos >= 4096) {
                    d2_vs_1seg = max_abs_diff_f32(m2, run_v2_1seg(is_q8, 2));
                    if (!(d2_vs_1seg == 0.f))
                        std::fprintf(stderr, "DIAG P1.5-3b %s %s m2_vs_1seg=%.6e\n", label, is_q8 ? "Q8_0" : "FP16", d2_vs_1seg);
                    CHECK(d2_vs_1seg == 0.f, "P1.5-3b 2-seg vs 1-seg mode=2 must be bit-exact");
                }
                std::printf("  [P1.5-3b %s %s mode=2] vs_ref=%.3e vs_1seg=%.1e PASS\n", label, is_q8 ? "Q8_0" : "FP16", d2,
                            d2_vs_1seg);
            }
        }
    };

    run_2seg_case("2SEG_pfx137_r65_sk1", 65, 137, 137, 0);
    run_2seg_case("2SEG_pfx137_r65_sk4", 65, 137, 200, 4);
    run_2seg_case("2SEG_pfx137_r257_sk4", 257, 137, 4120, 4);
    run_2seg_case("2SEG_pfx256_r85_sk4", 85, 256, 256, 4);
    run_2seg_case("2SEG_pfx4096_r85_sk8", 85, 4096, 4120, 8);
    run_2seg_case("1SEG_pos4096_r85_autoSK", 85, 0, 4096, 0);
    attn_flash128_v2::release_scratch();
}

#if STRATA_POLY_MUSE_CUDA_KERNELS
void test_p4_cascade_wave_align() {
    std::printf("[P4-wave] Exact-FP32 multi-wave sk_pfx alignment (tier policy, plans, Q8_0/FP16 parity, graph)...\n");
    if (!p15_cuda_sm80_ok()) {
        std::printf("  [P4-wave] SKIP (< sm_80)\n");
        return;
    }

    struct P4WaveGuard {
        ~P4WaveGuard() {
            set_muse_cascade_wave_align_for_test(-1);
            set_muse_cascade_attn_for_test(-1);
            set_flash_dec_g16_for_test(-1);
            cuda_detail::reset_active_cuda_tier_defaults();
        }
    } ov_guard;

    constexpr int kNH = 32;
    constexpr int kNKV = 2;
    constexpr int kD = 128;
    constexpr int kRows = 128;
    constexpr int kSeqs = 8;
    constexpr int64_t kPfx = 16403;
    constexpr int64_t kSfxCap = 32;
    const float kScale = 1.0f / std::sqrt(float(kD));
    const size_t kv_row = size_t(kNKV) * kD;
    const size_t sc_row = size_t(kNKV) * (kD / 32);

    int dev = 0, sm_count = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        sm_count = 0;
    }

    // Deterministic synthetic Q & KV (both Q8_0 and FP16) with sharp prefix peaks including tail keys
    // 16400 & 16402 (> 16384) and a suffix peak at skey=2.
    uint32_t rng = 0x5034fa11u;
    auto rf_unit = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return float(rng >> 8) * (1.0f / 8388608.0f) - 1.0f;
    };
    auto kv_pat = [](int kh, int d) -> float {
        return (kh == 0) ? (((d & 1) == 0) ? 1.0f : -1.0f) : ((((d >> 1) & 1) == 0) ? 1.0f : -1.0f);
    };

    const size_t q_elems = size_t(kRows) * kNH * kD;
    std::vector<float> h_q(q_elems, 0.0f);
    static constexpr float kHiGains[4] = {4.0f, 3.5f, 3.0f, 2.5f};
    static constexpr float kLoGains[4] = {0.20f, 0.45f, 0.80f, 1.20f};
    for (int r = 1; r < kRows; ++r) {
        const int w = r & 7;
        for (int h = 0; h < kNH; ++h) {
            const int kh = h / 16;
            const int h_loc = h & 15;
            const int gid = h_loc & 7;
            const int hi_half = h_loc >> 3;
            const float gain = ((((w ^ gid) & 1) == hi_half) ? kHiGains : kLoGains)[(w + gid) & 3];
            const size_t base = (size_t(r) * kNH + size_t(h)) * kD;
            for (int d = 0; d < kD; ++d) {
                h_q[base + size_t(d)] = (0.45f * kv_pat(kh, d) + 0.12f * rf_unit()) * gain;
            }
        }
    }

    auto make_kv = [&](int64_t n_keys, bool is_prefix, std::vector<uint16_t>& k16, std::vector<uint16_t>& v16,
                       std::vector<int8_t>& kc, std::vector<int8_t>& vc, std::vector<uint16_t>& ks,
                       std::vector<uint16_t>& vs) {
        k16.resize(size_t(n_keys) * kv_row);
        v16.resize(size_t(n_keys) * kv_row);
        kc.resize(size_t(n_keys) * kv_row);
        vc.resize(size_t(n_keys) * kv_row);
        ks.resize(size_t(n_keys) * sc_row);
        vs.resize(size_t(n_keys) * sc_row);
        for (int64_t r = 0; r < n_keys; ++r) {
            float peak_amp = 0.0f;
            float peak_v = 0.0f;
            bool signed_v = false;
            if (is_prefix) {
                if (r == 17) {
                    peak_amp = 0.58f;
                    peak_v = 0.45f;
                    signed_v = true;
                } else if (r == 8192) {
                    peak_amp = 0.62f;
                    peak_v = -0.35f;
                } else if (r == 16381) {
                    peak_amp = 0.66f;
                    peak_v = 0.55f;
                } else if (r == 16400) {
                    peak_amp = 0.71f;
                    peak_v = -0.60f;
                } else if (r == 16402) {
                    peak_amp = 0.69f;
                    peak_v = 0.50f;
                    signed_v = true;
                }
            } else if (r == 2) {
                peak_amp = 0.65f;
                peak_v = -0.45f;
                signed_v = true;
            }
            for (int kh = 0; kh < kNKV; ++kh) {
                for (int sb = 0; sb < kD / 32; ++sb) {
                    float kf[32], vf[32], amk = 0.f, amv = 0.f;
                    for (int j = 0; j < 32; ++j) {
                        const int d = sb * 32 + j;
                        const float p = kv_pat(kh, d);
                        if (peak_amp > 0.0f) {
                            kf[j] = peak_amp * p + 0.15f * rf_unit();
                            vf[j] = (signed_v ? (peak_v * p) : peak_v) + 0.10f * rf_unit();
                        } else {
                            kf[j] = 0.35f * rf_unit();
                            vf[j] = 0.35f * rf_unit();
                        }
                        amk = std::max(amk, std::fabs(kf[j]));
                        amv = std::max(amv, std::fabs(vf[j]));
                    }
                    const uint16_t dk16 = strata::quant::fp32_to_fp16(amk / 127.f);
                    const uint16_t dv16 = strata::quant::fp32_to_fp16(amv / 127.f);
                    const float rdk = strata::quant::fp16_to_fp32(dk16);
                    const float rdv = strata::quant::fp16_to_fp32(dv16);
                    const float idk = rdk > 0.f ? 1.f / rdk : 0.f;
                    const float idv = rdv > 0.f ? 1.f / rdv : 0.f;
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

    std::vector<uint16_t> pk16, pv16, pks, pvs;
    std::vector<int8_t> pkc, pvc;
    make_kv(kPfx, /*is_prefix=*/true, pk16, pv16, pkc, pvc, pks, pvs);
    std::vector<uint16_t> sk16[kSeqs], sv16[kSeqs], sks[kSeqs], svs[kSeqs];
    std::vector<int8_t> skc[kSeqs], svc[kSeqs];
    for (int s = 0; s < kSeqs; ++s) make_kv(kSfxCap, /*is_prefix=*/false, sk16[s], sv16[s], skc[s], svc[s], sks[s], svs[s]);

    // Shared stream & Q / out / score buffers (~12.2 MiB total; Scope A Q8_0 peaks at ~20.8 MiB, Scope B FP16 at ~28.5 MiB).
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "P4-wave stream create");
    const size_t q_bytes = q_elems * sizeof(float);
    // 4 splits * 128 rows * 32 heads * 130 floats + 8192 header floats (~8.16 MiB) -> max_total_splits=4 (max_sk_mem=3).
    const size_t score_n = size_t(4) * size_t(kRows) * size_t(kNH) * 130u + 8192u;
    float *d_q = nullptr, *d_out = nullptr, *d_score = nullptr;
    long long* d_at[kSeqs] = {};
    CHECK(cudaMalloc(&d_q, q_bytes) == cudaSuccess && cudaMalloc(&d_out, q_bytes) == cudaSuccess &&
              cudaMalloc(&d_score, score_n * sizeof(float)) == cudaSuccess,
          "P4-wave core malloc");
    for (int s = 0; s < kSeqs; ++s) {
        CHECK(cudaMalloc(&d_at[s], 4 * sizeof(long long)) == cudaSuccess, "P4-wave at malloc");
        const int64_t p0 = kPfx + 5 + int64_t(s % 4) * 3;
        const long long h_at[4] = {(long long) p0, 0, (long long) p0 + 1, 0};
        CHECK(cudaMemcpy(d_at[s], h_at, sizeof(h_at), cudaMemcpyHostToDevice) == cudaSuccess, "P4-wave at h2d");
    }
    struct CoreCleanup {
        cudaStream_t& s;
        float*& q;
        float*& o;
        float*& sc;
        long long* (&at)[kSeqs];
        ~CoreCleanup() {
            for (int i = 0; i < kSeqs; ++i)
                if (at[i]) cudaFree(at[i]);
            if (sc) cudaFree(sc);
            if (o) cudaFree(o);
            if (q) cudaFree(q);
            if (s) cudaStreamDestroy(s);
        }
    } core_cl{st, d_q, d_out, d_score, d_at};
    CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "P4-wave q h2d");

    // 1. Non-vacuous parent-gate & GB10 tier policy checks.
    {
        cuda_detail::CudaHwTopo gb10{};
        gb10.sm_major = 12;
        gb10.sm_minor = 1;
        gb10.sm_count = 48;
        gb10.total_vram_bytes = uint64_t(128) << 30;
        gb10.host_ram_bytes = uint64_t(128) << 30;
        ScopedCudaTopoOverride topo_guard(&gb10);

        cuda_detail::CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = false;
        ctx.dump = false;
        ctx.free_vram_bytes = uint64_t(64) << 30;

        const cuda_detail::CudaTierDefaults d_q8 = cuda_detail::cuda_tier_defaults(gb10, ctx, /*autotune=*/true);
        CHECK(d_q8.muse_cascade_attn && d_q8.muse_cascade_wave_align,
              "P4-wave GB10 Muse Q8_0 tier defaults must enable cascade_attn and cascade_wave_align");
        cuda_detail::set_active_cuda_tier_defaults(d_q8);
        set_flash_dec_g16_for_test(1);
        set_muse_cascade_wave_align_for_test(-1);

        set_muse_cascade_attn_for_test(-1);
        CHECK(muse_cascade_wave_align_enabled(), "P4-wave must be ON via GB10 tier default");
        set_muse_cascade_attn_for_test(1);
        CHECK(muse_cascade_wave_align_enabled(), "P4-wave must be ON with parent cascade_attn override 1");
        set_muse_cascade_attn_for_test(0);
        CHECK(!muse_cascade_wave_align_enabled(), "P4-wave must be OFF when parent cascade_attn is disabled");

        set_muse_cascade_attn_for_test(-1);
        const cuda_detail::CudaTierDefaults d_off = cuda_detail::cuda_tier_defaults(gb10, ctx, /*autotune=*/false);
        CHECK(!d_off.muse_cascade_wave_align, "P4-wave must be OFF when AUTOTUNE=0");
        cuda_detail::set_active_cuda_tier_defaults(d_off);
        CHECK(!muse_cascade_wave_align_enabled(), "P4-wave runtime must be OFF when AUTOTUNE=0");

        cuda_detail::CudaTierContext ctx_nv4 = ctx;
        ctx_nv4.kv_nvfp4 = true;
        const cuda_detail::CudaTierDefaults d_nv4 = cuda_detail::cuda_tier_defaults(gb10, ctx_nv4, /*autotune=*/true);
        CHECK(!d_nv4.muse_cascade_wave_align, "P4-wave must be OFF under --kv nvfp4");
        cuda_detail::set_active_cuda_tier_defaults(d_nv4);
        CHECK(!muse_cascade_wave_align_enabled(), "P4-wave runtime must be OFF under --kv nvfp4");

        set_flash_dec_g16_for_test(-1);
        cuda_detail::reset_active_cuda_tier_defaults();
        std::printf("  [P4-wave] GB10 tier, parent-gate, AUTOTUNE=0 & --kv nvfp4 checks PASS\n");
    }

    // ---- Scope A (~20.8 MiB GPU): plan checks, Q8_0 exact-FP32 parity & CUDA Graph 3-round replay ----
    {
        std::vector<void*> allocs;
        auto dalloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "P4-wave q8 malloc");
            allocs.push_back(p);
            return p;
        };
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        struct Q8Cleanup {
            cudaGraphExec_t& gx;
            cudaGraph_t& g;
            std::vector<void*>& a;
            ~Q8Cleanup() {
                if (gx) cudaGraphExecDestroy(gx);
                if (g) cudaGraphDestroy(g);
                for (void* p : a) cudaFree(p);
            }
        } q8_cl{exec, graph, allocs};

        int8_t* d_pk = static_cast<int8_t*>(dalloc(pkc.size()));
        int8_t* d_pv = static_cast<int8_t*>(dalloc(pvc.size()));
        uint16_t* d_pks = static_cast<uint16_t*>(dalloc(pks.size() * sizeof(uint16_t)));
        uint16_t* d_pvs = static_cast<uint16_t*>(dalloc(pvs.size() * sizeof(uint16_t)));
        CHECK(cudaMemcpy(d_pk, pkc.data(), pkc.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_pv, pvc.data(), pvc.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_pks, pks.data(), pks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_pvs, pvs.data(), pvs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
              "P4-wave q8 pfx h2d");
        int8_t *d_sk[kSeqs] = {}, *d_sv[kSeqs] = {};
        uint16_t *d_sks[kSeqs] = {}, *d_svs[kSeqs] = {};
        for (int s = 0; s < kSeqs; ++s) {
            d_sk[s] = static_cast<int8_t*>(dalloc(skc[s].size()));
            d_sv[s] = static_cast<int8_t*>(dalloc(svc[s].size()));
            d_sks[s] = static_cast<uint16_t*>(dalloc(sks[s].size() * sizeof(uint16_t)));
            d_svs[s] = static_cast<uint16_t*>(dalloc(svs[s].size() * sizeof(uint16_t)));
            CHECK(cudaMemcpy(d_sk[s], skc[s].data(), skc[s].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_sv[s], svc[s].data(), svc[s].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_sks[s], sks[s].data(), sks[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_svs[s], svs[s].data(), svs[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                  "P4-wave q8 sfx h2d");
        }

        auto make_plan_grp = [&](int n_rows, int64_t pfx_len, size_t rs) -> MuseCascadeGroup {
            MuseCascadeGroup grp{};
            grp.f16 = false;
            grp.pfx_kc = d_pk;
            grp.pfx_vc = d_pv;
            grp.pfx_ks = d_pks;
            grp.pfx_vs = d_pvs;
            grp.pfx_len = pfx_len;
            grp.rs = rs;
            grp.n_rows = n_rows;
            int rem = n_rows, r0 = 0, ns = 0;
            while (rem > 0) {
                const int tok = std::min(16, rem);
                grp.sfx_kc[ns] = d_sk[ns % kSeqs];
                grp.sfx_vc[ns] = d_sv[ns % kSeqs];
                grp.sfx_ks[ns] = d_sks[ns % kSeqs];
                grp.sfx_vs[ns] = d_svs[ns % kSeqs];
                grp.at[ns] = d_at[ns % kSeqs];
                grp.seq_row0[ns] = r0;
                grp.seq_tokens[ns] = tok;
                grp.seq_sfx_sized[ns] = int(kSfxCap);
                r0 += tok;
                rem -= tok;
                ++ns;
            }
            grp.n_seqs = ns;
            for (int r = 0; r < n_rows; ++r) {
                grp.q[r] = d_q + size_t(r % kRows) * kNH * kD;
                grp.out[r] = d_out + size_t(r % kRows) * kNH * kD;
            }
            return grp;
        };

        // 2. Plan-only checks: rs validation, pfx_len==16383 boundary, and multi-wave sk_pfx schedule.
        {
            const size_t plan_score_n = size_t(8) * 256u * size_t(kNH) * 130u + 8192u;
            set_muse_cascade_attn_for_test(1);
            set_muse_cascade_wave_align_for_test(1);

            MuseCascadeGroup g_rs272 = make_plan_grp(128, 16384, 272);
            CHECK(!muse_cascade_group_plan(g_rs272, d_score, plan_score_n, kD, kNH, kNKV),
                  "P4-wave must reject non-mod-128 rs=272");
            MuseCascadeGroup g_rs128 = make_plan_grp(128, 16384, 128);
            CHECK(!muse_cascade_group_plan(g_rs128, d_score, plan_score_n, kD, kNH, kNKV),
                  "P4-wave must reject undersized rs=128");
            MuseCascadeGroup g_rs0 = make_plan_grp(128, 16384, 0);
            CHECK(muse_cascade_group_plan(g_rs0, d_score, plan_score_n, kD, kNH, kNKV), "P4-wave rs=0 plan");
            MuseCascadeGroup g_rs384 = make_plan_grp(128, 16384, 384);
            CHECK(muse_cascade_group_plan(g_rs384, d_score, plan_score_n, kD, kNH, kNKV), "P4-wave rs=384 plan");

            // Symmetric FP16 rs guard: reject padded rs != kv_heads*128 while accepting rs=0 and rs=kv_heads*128.
            MuseCascadeGroup g_f16_pad = make_plan_grp(128, 16384, size_t(kNKV) * 128u + 128u);
            g_f16_pad.f16 = true;
            CHECK(!muse_cascade_group_plan(g_f16_pad, d_score, plan_score_n, kD, kNH, kNKV),
                  "P4-wave FP16 must reject padded rs=384");
            MuseCascadeGroup g_f16_rs0 = make_plan_grp(128, 16384, 0);
            g_f16_rs0.f16 = true;
            CHECK(muse_cascade_group_plan(g_f16_rs0, d_score, plan_score_n, kD, kNH, kNKV),
                  "P4-wave FP16 must accept rs=0");
            MuseCascadeGroup g_f16_contig = make_plan_grp(128, 16384, size_t(kNKV) * 128u);
            g_f16_contig.f16 = true;
            CHECK(muse_cascade_group_plan(g_f16_contig, d_score, plan_score_n, kD, kNH, kNKV),
                  "P4-wave FP16 must accept contiguous rs=kv_heads*128");

            // Exact pfx_len == 16383 boundary: wave_align must not change sk_pfx.
            set_muse_cascade_wave_align_for_test(0);
            MuseCascadeGroup g_16383_off = make_plan_grp(128, 16383, 0);
            CHECK(muse_cascade_group_plan(g_16383_off, d_score, plan_score_n, kD, kNH, kNKV), "P4-wave 16383 off");
            set_muse_cascade_wave_align_for_test(1);
            MuseCascadeGroup g_16383_on = make_plan_grp(128, 16383, 0);
            CHECK(muse_cascade_group_plan(g_16383_on, d_score, plan_score_n, kD, kNH, kNKV), "P4-wave 16383 on");
            CHECK(g_16383_on.sk_pfx == g_16383_off.sk_pfx, "P4-wave must keep pfx_len==16383 unchanged");

            // Multi-wave sk_pfx checks across n_rows in {64, 128, 200, 256} (kv_heads=2 -> base={16, 32, 50, 64}).
            for (int nr : {64, 128, 200, 256}) {
                set_muse_cascade_wave_align_for_test(0);
                MuseCascadeGroup g_off = make_plan_grp(nr, 16384, 0);
                CHECK(muse_cascade_group_plan(g_off, d_score, plan_score_n, kD, kNH, kNKV), "P4-wave plan off");
                set_muse_cascade_wave_align_for_test(1);
                MuseCascadeGroup g_on = make_plan_grp(nr, 16384, 0);
                CHECK(muse_cascade_group_plan(g_on, d_score, plan_score_n, kD, kNH, kNKV), "P4-wave plan on");
                CHECK(g_on.sk_pfx >= g_off.sk_pfx && g_on.sk_pfx >= 1, "P4-wave sk_pfx monotonicity");
                if (sm_count == 48) {
                    if (nr == 64) {
                        CHECK(g_off.sk_pfx == 3 && g_on.sk_pfx == 3,
                              "P4-wave 48-SM n_rows=64 (base=16) must stay sk_pfx=3");
                    } else {
                        CHECK(g_off.sk_pfx == 1 && g_on.sk_pfx == 3,
                              "P4-wave 48-SM n_rows=128/200/256 (base=32/50/64) must upgrade sk_pfx 1->3");
                    }
                }
            }
            std::printf("  [P4-wave] rs guards, pfx=16383 boundary & 64/128/200/256-row wave plans PASS\n");
        }

        // 3a. Live GPU exact-FP32 parity on Q8_0 (n_rows=128, pfx_len=16403): wave_align=1 vs wave_align=0.
        set_muse_cascade_attn_for_test(1);
        set_muse_cascade_wave_align_for_test(0);
        MuseCascadeGroup g_base = make_plan_grp(kRows, kPfx, 0);
        CHECK(muse_cascade_group_plan(g_base, d_score, score_n, kD, kNH, kNKV), "P4-wave Q8 base plan");
        CHECK(cudaMemsetAsync(d_out, 0x7F, q_bytes, st) == cudaSuccess &&
                  cudaMemsetAsync(d_score, 0x5A, score_n * sizeof(float), st) == cudaSuccess,
              "P4-wave Q8 base memset");
        muse_cascade_group_run(g_base, kD, kNH, kNKV, kScale, st);
        std::vector<float> h_base(q_elems);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(h_base.data(), d_out, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "P4-wave Q8 base readback");

        set_muse_cascade_wave_align_for_test(1);
        MuseCascadeGroup g_wa = make_plan_grp(kRows, kPfx, 0);
        CHECK(muse_cascade_group_plan(g_wa, d_score, score_n, kD, kNH, kNKV), "P4-wave Q8 wa plan");
        if (sm_count == 48) {
            CHECK(g_base.sk_pfx == 1 && g_wa.sk_pfx == 3, "P4-wave Q8 48-SM expected sk_pfx 1->3");
        }
        CHECK(cudaMemsetAsync(d_out, 0x7F, q_bytes, st) == cudaSuccess &&
                  cudaMemsetAsync(d_score, 0x5A, score_n * sizeof(float), st) == cudaSuccess,
              "P4-wave Q8 wa memset");
        muse_cascade_group_run(g_wa, kD, kNH, kNKV, kScale, st);
        std::vector<float> h_wa(q_elems);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(h_wa.data(), d_out, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "P4-wave Q8 wa readback");

        SliceStats st_q8;
        for (size_t i = 0; i < q_elems; ++i) {
            CHECK(std::isfinite(h_wa[i]) && std::isfinite(h_base[i]), "P4-wave Q8 non-finite output");
            st_q8.add(h_wa[i], h_base[i]);
        }
        if (!(st_q8.max_abs <= 5e-5) || !(st_q8.cos() >= 0.999999)) {
            std::fprintf(stderr, "DIAG P4-wave Q8 sk=%d->%d max_abs=%.6e cos=%.9f\n", g_base.sk_pfx, g_wa.sk_pfx,
                         st_q8.max_abs, st_q8.cos());
        }
        CHECK(st_q8.max_abs <= 5e-5, "P4-wave Q8 max_abs exceeded 5e-5");
        CHECK(st_q8.cos() >= 0.999999, "P4-wave Q8 cosine below 0.999999");
        std::printf("  [P4-wave Q8_0 pfx=%lld rows=%d sk=%d->%d] max_abs=%.2e cos=%.8f PASS\n", (long long) kPfx,
                    kRows, g_base.sk_pfx, g_wa.sk_pfx, st_q8.max_abs, st_q8.cos());

        // 4. CUDA Graph capture + 3-round replay bit-exact parity (wiping BOTH d_out AND d_score before every replay).
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "P4-wave graph begin");
        muse_cascade_group_run(g_wa, kD, kNH, kNKV, kScale, st);
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph != nullptr, "P4-wave graph end");
        CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr, "P4-wave graph inst");

        std::vector<float> h_prev;
        for (int round = 0; round < 3; ++round) {
            CHECK(cudaMemsetAsync(d_out, 0x7F, q_bytes, st) == cudaSuccess &&
                      cudaMemsetAsync(d_score, 0x5A, score_n * sizeof(float), st) == cudaSuccess,
                  "P4-wave graph replay wipe out+score");
            CHECK(cudaGraphLaunch(exec, st) == cudaSuccess, "P4-wave graph launch");
            std::vector<float> h_rep(q_elems);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(h_rep.data(), d_out, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P4-wave graph readback");
            CHECK(max_abs_diff_f32(h_rep, h_wa) == 0.0f, "P4-wave CUDA Graph replay must be bit-exact vs eager");
            if (round > 0) {
                CHECK(max_abs_diff_f32(h_rep, h_prev) == 0.0f,
                      "P4-wave CUDA Graph replays must be bit-exact across rounds");
            }
            h_prev = std::move(h_rep);
        }
        std::printf("  [P4-wave graph pfx=%lld rows=%d sk=%d] 3-round replay (out+score wiped) bit-exact PASS\n",
                    (long long) kPfx, kRows, g_wa.sk_pfx);
    }

    // ---- Scope B (~28.5 MiB GPU): live GPU exact-FP32 parity on FP16 KV (n_rows=128, pfx_len=16403) ----
    {
        std::vector<void*> allocs;
        auto dalloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "P4-wave f16 malloc");
            allocs.push_back(p);
            return p;
        };
        struct F16Cleanup {
            std::vector<void*>& a;
            ~F16Cleanup() {
                for (void* p : a) cudaFree(p);
            }
        } f16_cl{allocs};

        uint16_t* d_pk16 = static_cast<uint16_t*>(dalloc(pk16.size() * sizeof(uint16_t)));
        uint16_t* d_pv16 = static_cast<uint16_t*>(dalloc(pv16.size() * sizeof(uint16_t)));
        CHECK(cudaMemcpy(d_pk16, pk16.data(), pk16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_pv16, pv16.data(), pv16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess,
              "P4-wave f16 pfx h2d");
        uint16_t *d_sk16[kSeqs] = {}, *d_sv16[kSeqs] = {};
        for (int s = 0; s < kSeqs; ++s) {
            d_sk16[s] = static_cast<uint16_t*>(dalloc(sk16[s].size() * sizeof(uint16_t)));
            d_sv16[s] = static_cast<uint16_t*>(dalloc(sv16[s].size() * sizeof(uint16_t)));
            CHECK(cudaMemcpy(d_sk16[s], sk16[s].data(), sk16[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_sv16[s], sv16[s].data(), sv16[s].size() * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                  "P4-wave f16 sfx h2d");
        }

        auto make_f16_grp = [&]() -> MuseCascadeGroup {
            MuseCascadeGroup grp{};
            grp.f16 = true;
            grp.pfx_kc = d_pk16;
            grp.pfx_vc = d_pv16;
            grp.pfx_len = kPfx;
            grp.rs = 0;
            grp.n_rows = kRows;
            grp.n_seqs = kSeqs;
            for (int s = 0; s < kSeqs; ++s) {
                grp.sfx_kc[s] = d_sk16[s];
                grp.sfx_vc[s] = d_sv16[s];
                grp.at[s] = d_at[s];
                grp.seq_row0[s] = s * 16;
                grp.seq_tokens[s] = 16;
                grp.seq_sfx_sized[s] = int(kSfxCap);
            }
            for (int r = 0; r < kRows; ++r) {
                grp.q[r] = d_q + size_t(r) * kNH * kD;
                grp.out[r] = d_out + size_t(r) * kNH * kD;
            }
            return grp;
        };

        set_muse_cascade_attn_for_test(1);
        set_muse_cascade_wave_align_for_test(0);
        MuseCascadeGroup g_base = make_f16_grp();
        CHECK(muse_cascade_group_plan(g_base, d_score, score_n, kD, kNH, kNKV), "P4-wave F16 base plan");
        CHECK(cudaMemsetAsync(d_out, 0x7F, q_bytes, st) == cudaSuccess &&
                  cudaMemsetAsync(d_score, 0x5A, score_n * sizeof(float), st) == cudaSuccess,
              "P4-wave F16 base memset");
        muse_cascade_group_run(g_base, kD, kNH, kNKV, kScale, st);
        std::vector<float> h_base(q_elems);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(h_base.data(), d_out, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "P4-wave F16 base readback");

        set_muse_cascade_wave_align_for_test(1);
        MuseCascadeGroup g_wa = make_f16_grp();
        CHECK(muse_cascade_group_plan(g_wa, d_score, score_n, kD, kNH, kNKV), "P4-wave F16 wa plan");
        if (sm_count == 48) {
            CHECK(g_base.sk_pfx == 1 && g_wa.sk_pfx == 3, "P4-wave F16 48-SM expected sk_pfx 1->3");
        }
        CHECK(cudaMemsetAsync(d_out, 0x7F, q_bytes, st) == cudaSuccess &&
                  cudaMemsetAsync(d_score, 0x5A, score_n * sizeof(float), st) == cudaSuccess,
              "P4-wave F16 wa memset");
        muse_cascade_group_run(g_wa, kD, kNH, kNKV, kScale, st);
        std::vector<float> h_wa(q_elems);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(h_wa.data(), d_out, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "P4-wave F16 wa readback");

        SliceStats st_f16;
        for (size_t i = 0; i < q_elems; ++i) {
            CHECK(std::isfinite(h_wa[i]) && std::isfinite(h_base[i]), "P4-wave F16 non-finite output");
            st_f16.add(h_wa[i], h_base[i]);
        }
        if (!(st_f16.max_abs <= 5e-5) || !(st_f16.cos() >= 0.999999)) {
            std::fprintf(stderr, "DIAG P4-wave F16 sk=%d->%d max_abs=%.6e cos=%.9f\n", g_base.sk_pfx, g_wa.sk_pfx,
                         st_f16.max_abs, st_f16.cos());
        }
        CHECK(st_f16.max_abs <= 5e-5, "P4-wave F16 max_abs exceeded 5e-5");
        CHECK(st_f16.cos() >= 0.999999, "P4-wave F16 cosine below 0.999999");
        std::printf("  [P4-wave FP16 pfx=%lld rows=%d sk=%d->%d] max_abs=%.2e cos=%.8f PASS\n", (long long) kPfx,
                    kRows, g_base.sk_pfx, g_wa.sk_pfx, st_f16.max_abs, st_f16.cos());
    }
}
#endif  // STRATA_POLY_MUSE_CUDA_KERNELS

#endif

void run_all([[maybe_unused]] const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    test_p15_cascade_attn_parity_and_graph(tmp);
    test_p15_pack_prefill_and_flash128_v2_2seg(tmp);
#if STRATA_POLY_MUSE_CUDA_KERNELS
    test_p4_cascade_wave_align();
#endif
#else
    std::printf("[P1.5 Cascade] SKIP (non-CUDA build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_cascade_test", run_all);
}
