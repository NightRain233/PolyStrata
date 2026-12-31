// metal/poly_tests/qsa_cow_score_a10_test.cpp - Metal L1 parity, edge-case, policy, and microbench test
// for Apple10 Metal 4 MPP V4 U16 2-segment CoW QSA indexer score (`qsa_cow_score_a10`).
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_cow_score_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"

#include <Metal/Metal.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxBlock = 4;
constexpr int kTopBlocks = 512;
constexpr int kSelCap = kTopBlocks * kIdxBlock + kIdxBlock;

int expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::printf("[FAIL] %s\n", msg);
        return 1;
    }
    return 0;
}

int test_compile_and_policy() {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_score_v3_for_test(-1);
            p::set_qsa_score_m3_u16_for_test(-1);
            md::set_qsa_score_v4_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};

    g::metal::set_optimize(true);

    const bool live_a10 = md::hw_topo().is_apple10;
    const bool live_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const bool live_fm3 = md::metal_force_m3_enabled();

    if (live_a10 && live_m4 && !live_fm3) {
        const std::string& src = md::qsa_cow_score_a10_source();
        bad += expect_true(!src.empty(), "qsa_cow_score_a10_source() non-empty");
        struct KernelSpec {
            const char* name;
            size_t max_tgsm_bytes;
        };
        const KernelSpec kSpecs[] = {
            {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_aligned", 16384u},
            {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_nonboundary", 16384u},
            {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_boundary", 32768u},
        };
        for (const auto& ks : kSpecs) {
            std::string err;
            auto* pipe = g::metal::pipeline("poly_qsa_cow_score_a10", src.c_str(), ks.name, err);
            if (!pipe) {
                std::printf("[FAIL] compile %s: %s\n", ks.name, err.c_str());
                ++bad;
                continue;
            }
            if (g::metal::max_threads(pipe) < 128u) {
                std::printf("[FAIL] max_threads %s: got %u need >= 128\n", ks.name, g::metal::max_threads(pipe));
                ++bad;
            }
            const size_t tgsm = size_t(pipe->staticThreadgroupMemoryLength());
            if (tgsm > ks.max_tgsm_bytes) {
                std::printf("[FAIL] TGSM %s: got %zu B > limit %zu B\n", ks.name, tgsm, ks.max_tgsm_bytes);
                ++bad;
            } else {
                std::printf("[INFO] pipeline %-63s maxThreads=%u tgMem=%zu B (limit <= %zu B)\n",
                            ks.name, unsigned(g::metal::max_threads(pipe)), tgsm, ks.max_tgsm_bytes);
            }
        }
        bad += expect_true(p::q4_qsa_score_v3_u16_cow_ready(),
                           "q4_qsa_score_v3_u16_cow_ready() true on Apple10 Metal4Mpp");
    } else if (!live_a10) {
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow_ready(),
                           "q4_qsa_score_v3_u16_cow_ready() false on non-Apple10");
    }

    // Policy & planning checks using aligned dummy pointers (never dereferenced by q4_plan_metal_score_u16).
    alignas(16) float dummy_iq[16]{};
    alignas(16) uint16_t dummy_sfx[16]{};
    alignas(16) uint16_t dummy_pfx[16]{};
    alignas(16) float dummy_score[16]{};
    alignas(16) float dummy_awork[16]{};
    alignas(16) float dummy_qraw[16]{};
    int32_t dummy_ids[16]{};
    int32_t dummy_cnt[16]{};

    // Place dummy_qraw non-overlapping from dummy_iq using synthetic high addresses for planner overlap check.
    const auto* iq_p = reinterpret_cast<const float*>(uintptr_t(0x10000000ULL));
    const void* sfx_p = reinterpret_cast<const void*>(uintptr_t(0x20000000ULL));
    const void* pfx_buf_p = reinterpret_cast<const void*>(uintptr_t(0x30000000ULL));
    auto* score_p = reinterpret_cast<float*>(uintptr_t(0x40000000ULL));
    void* awork_p = reinterpret_cast<void*>(uintptr_t(0x50000000ULL));
    void* qraw_p = reinterpret_cast<void*>(uintptr_t(0x60000000ULL));
    (void) dummy_iq;
    (void) dummy_sfx;
    (void) dummy_pfx;
    (void) dummy_score;
    (void) dummy_awork;
    (void) dummy_qraw;

    constexpr size_t kScoreFloats = 16ULL * 1024ULL * 1024ULL;
    constexpr size_t kAworkFloats = 25180000ULL;  // ~50.36M u16
    constexpr int kMaxBlocks = 52000;
    constexpr int kNRows = 4096;
    constexpr int kBufRows = 4096;

    p::QsaKv2Seg pfx_valid{};
    pfx_valid.idx_pool = pfx_buf_p;
    pfx_valid.pfx_len = 45440 * kIdxBlock;
    pfx_valid.pfx_blocks = 45440;

    // Pure topology-pinning checks for Apple10 Ultra decoupled score+topk -> attend policy (runs on all hosts).
    {
        md::MetalHwTopo t_ultra{};
        t_ultra.is_apple10 = true;
        t_ultra.gpu_gen = 17;
        t_ultra.gpu_cores = 64;
        t_ultra.host_ram_bytes = uint64_t(256) << 30;

        md::MetalHwTopo t_pro64{};
        t_pro64.is_apple10 = true;
        t_pro64.gpu_gen = 17;
        t_pro64.gpu_cores = 20;
        t_pro64.host_ram_bytes = uint64_t(64) << 30;

        md::MetalHwTopo t_m5_16g{};
        t_m5_16g.is_apple10 = true;
        t_m5_16g.gpu_gen = 17;
        t_m5_16g.gpu_cores = 8;
        t_m5_16g.host_ram_bytes = uint64_t(16) << 30;

        md::MetalHwTopo t_m4_16g{};
        t_m4_16g.is_apple10 = false;
        t_m4_16g.gpu_gen = 16;
        t_m4_16g.gpu_cores = 10;
        t_m4_16g.host_ram_bytes = uint64_t(16) << 30;

        md::MetalHwTopo t_a11{};
        t_a11.is_apple10 = true;
        t_a11.is_apple11 = true;
        t_a11.gpu_gen = 18;
        t_a11.gpu_cores = 64;
        t_a11.host_ram_bytes = uint64_t(256) << 30;

        bad += expect_true(md::q4_metal_qsa_decoupled_attend_enabled_for(t_ultra, true, false),
                           "decoupled attend ON for apple10-ultra-96g+ with autotune=1 force_m3=0");
        bad += expect_true(!md::q4_metal_qsa_decoupled_attend_enabled_for(t_ultra, false, false),
                           "decoupled attend OFF for apple10-ultra-96g+ when autotune=0");
        bad += expect_true(!md::q4_metal_qsa_decoupled_attend_enabled_for(t_ultra, true, true),
                           "decoupled attend OFF for apple10-ultra-96g+ when force_m3=1");
        bad += expect_true(!md::q4_metal_qsa_decoupled_attend_enabled_for(t_pro64, true, false),
                           "decoupled attend OFF for apple10-pro-64g (zero extrapolation)");
        bad += expect_true(!md::q4_metal_qsa_decoupled_attend_enabled_for(t_m5_16g, true, false),
                           "decoupled attend OFF for apple10-m5-16g (zero extrapolation)");
        bad += expect_true(!md::q4_metal_qsa_decoupled_attend_enabled_for(t_m4_16g, true, false),
                           "decoupled attend OFF for apple9-m4-16g");
        bad += expect_true(!md::q4_metal_qsa_decoupled_attend_enabled_for(t_a11, true, false),
                           "decoupled attend OFF for apple11");

        // Sub-chunk index arithmetic checks across edge sizes (n_qsa = 1, 990, 991, 4096, 16384; qsa_start > 0).
        const int test_ns[] = {1, 16, 17, 990, 991, 4096, 16384};
        const int test_starts[] = {0, 1024};
        for (int qsa_start : test_starts) {
            for (int n_qsa : test_ns) {
                p::MetalScoreU16Plan sp{};
                sp.score_sub_chunk = (n_qsa > 990) ? 990 : 0;
                const int step = p::q4_metal_score_u16_sub_step(sp, n_qsa);
                int covered = 0;
                int chunks = 0;
                for (int done = 0; done < n_qsa; done += step) {
                    const int sm = std::min(step, n_qsa - done);
                    const int off_sub = qsa_start + done;
                    bad += expect_true(sm >= 1 && sm <= 990 && off_sub >= qsa_start && off_sub + sm <= qsa_start + n_qsa,
                                       "sub-chunk bounds valid");
                    covered += sm;
                    ++chunks;
                }
                bad += expect_true(covered == n_qsa, "sub-chunk loop covers exact n_qsa rows");
                if (n_qsa <= 990) {
                    bad += expect_true(chunks == 1 && step == n_qsa, "tail n_qsa <= sc_cap_rows uses single chunk");
                } else {
                    bad += expect_true(chunks == (n_qsa + 989) / 990 && step == 990,
                                       "decoupled n_qsa > sc_cap_rows splits into ceil(n_qsa/sc_cap_rows) chunks");
                }
            }
        }

        // Defensive entry guard: q4_run_metal_score_u16_chunks rejects invalid max_blocks <= 0 / top_blocks <= 0 / idx_block <= 0.
        p::MetalScoreU16Plan guard_plan{};
        guard_plan.sc_u16 = reinterpret_cast<uint16_t*>(awork_p);
        guard_plan.sc_stride = 64;
        guard_plan.use_v3 = true;
        bad += expect_true(
            p::q4_run_metal_score_u16_chunks(guard_plan, iq_p, sfx_p, true, /*max_blocks=*/0, kTopBlocks,
                                             kIdxHeads, kIdxDim, kIdxBlock, 0, 64, dummy_ids, kSelCap, dummy_cnt,
                                             nullptr, nullptr) == 0,
            "q4_run_metal_score_u16_chunks rejects max_blocks<=0");
        bad += expect_true(
            p::q4_run_metal_score_u16_chunks(guard_plan, iq_p, sfx_p, true, 64, /*top_blocks=*/0,
                                             kIdxHeads, kIdxDim, kIdxBlock, 0, 64, dummy_ids, kSelCap, dummy_cnt,
                                             nullptr, nullptr) == 0,
            "q4_run_metal_score_u16_chunks rejects top_blocks<=0");
        bad += expect_true(
            p::q4_run_metal_score_u16_chunks(guard_plan, iq_p, sfx_p, true, 64, kTopBlocks,
                                             kIdxHeads, kIdxDim, /*idx_block=*/0, 0, 64, dummy_ids, kSelCap, dummy_cnt,
                                             nullptr, nullptr) == 0,
            "q4_run_metal_score_u16_chunks rejects idx_block<=0");
    }

    // 1) CoW active plan on Apple10: aliases awork_, reuses idx_qraw_, and decouples q_chunk ONLY on apple10-ultra-96g+.
    if (live_a10 && live_m4 && !live_fm3) {
        p::set_qsa_score_v3_for_test(1);
        const int expected_sc_cap = int((kAworkFloats * 2u) / size_t((kMaxBlocks + 7) & ~7));
        const bool live_decouple = md::q4_metal_qsa_decoupled_attend_enabled_for(
            md::hw_topo(), md::metal_autotune_enabled(), md::metal_force_m3_enabled());
        int q_chunk = int(kScoreFloats / size_t(kMaxBlocks));
        const auto plan = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk, &pfx_valid);
        bad += expect_true(plan.active() && plan.use_cow && !plan.use_v3 && !plan.use_m3,
                           "CoW plan active with use_cow=true on Apple10");
        bad += expect_true(plan.sc_u16 == reinterpret_cast<uint16_t*>(awork_p),
                           "CoW plan aliases awork_");
        bad += expect_true(plan.sc_stride == ((kMaxBlocks + 7) & ~7), "CoW plan sc_stride aligned to 8");
        if (live_decouple) {
            bad += expect_true(q_chunk == kNRows && plan.score_sub_chunk == expected_sc_cap,
                               "Apple10 Ultra decouples q_chunk=n_rows with score_sub_chunk=sc_cap_rows");
        } else {
            bad += expect_true(q_chunk == expected_sc_cap && plan.score_sub_chunk == 0,
                               "Non-Ultra Apple10 keeps coupled q_chunk=sc_cap_rows and score_sub_chunk=0");
        }
        bad += expect_true(plan.idx_qh_scratch == qraw_p && plan.idx_qh_bytes > 0,
                           "CoW plan reuses non-overlapping idx_qraw_ scratch");

        // 1b) Synthetic tier pinning through q4_plan_metal_score_u16 (CoW + non-CoW, tail, qsa_start>0, huge n=16384).
        {
            md::MetalHwTopo sim_ultra{};
            sim_ultra.is_apple10 = true;
            sim_ultra.gpu_gen = 17;
            sim_ultra.gpu_cores = 64;
            sim_ultra.host_ram_bytes = uint64_t(256) << 30;
            md::set_hw_topo_override_for_test(&sim_ultra);
            md::set_metal_autotune_override_for_test(1);

            // CoW n=4096 -> decoupled q_chunk=4096, score_sub_chunk=expected_sc_cap.
            int qc_u = 300;
            const auto pl_u = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_u, &pfx_valid);
            bad += expect_true(pl_u.active() && pl_u.use_cow && qc_u == kNRows && pl_u.score_sub_chunk == expected_sc_cap,
                               "sim Ultra CoW n=4096 decouples q_chunk");

            // Non-CoW n=4096 -> decoupled q_chunk=4096, score_sub_chunk=expected_sc_cap.
            int qc_nc = 300;
            const auto pl_nc = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_nc, nullptr);
            bad += expect_true(pl_nc.active() && pl_nc.use_v3 && qc_nc == kNRows && pl_nc.score_sub_chunk == expected_sc_cap,
                               "sim Ultra non-CoW n=4096 decouples q_chunk");

            // Tail chunk n_qsa == expected_sc_cap -> score_sub_chunk == 0 (no sub-chunk loop needed).
            int qc_tail = 300;
            const auto pl_tail = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, expected_sc_cap, expected_sc_cap, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_tail, &pfx_valid);
            bad += expect_true(pl_tail.active() && qc_tail == expected_sc_cap && pl_tail.score_sub_chunk == 0,
                               "sim Ultra tail n==sc_cap_rows keeps score_sub_chunk=0");

            // Tail+1 (n_qsa == expected_sc_cap + 1) -> decoupled with 2 sub-chunks.
            int qc_t1 = 300;
            const auto pl_t1 = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, expected_sc_cap + 1, expected_sc_cap + 1, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_t1, &pfx_valid);
            bad += expect_true(pl_t1.active() && qc_t1 == expected_sc_cap + 1 && pl_t1.score_sub_chunk == expected_sc_cap,
                               "sim Ultra n==sc_cap_rows+1 activates score_sub_chunk");

            // qsa_start > 0 (n_qsa = 3072, offset iq_base = iq_p + 1024*iq) -> q_chunk = 3072, non-overlapping qh scratch.
            const auto* iq_off_p = iq_p + size_t(1024) * size_t(kIdxHeads) * size_t(kIdxDim);
            int qc_qs = 300;
            const auto pl_qs = p::q4_plan_metal_score_u16(
                iq_off_p, sfx_p, true, 3072, 3072, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_qs, &pfx_valid);
            bad += expect_true(pl_qs.active() && qc_qs == 3072 && pl_qs.score_sub_chunk == expected_sc_cap &&
                               pl_qs.idx_qh_scratch == qraw_p,
                               "sim Ultra qsa_start>0 decouples cleanly to n_qsa=3072");

            // Huge n = 16384 with buf_rows = 16384 -> q_chunk = 16384, score_sub_chunk = expected_sc_cap.
            int qc_16k = 300;
            const auto pl_16k = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, 16384, 16384, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, 16384, dummy_ids, dummy_cnt, kSelCap, qc_16k, &pfx_valid);
            bad += expect_true(pl_16k.active() && qc_16k == 16384 && pl_16k.score_sub_chunk == expected_sc_cap,
                               "sim Ultra huge n=16384 decouples cleanly");

            // Safety clamp: max_chunk_rows=16384 > buf_rows=4096 -> q_chunk clamped to buf_rows=4096 (sel_ids bound).
            int qc_cl = 300;
            const auto pl_cl = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, 16384, 16384, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_cl, &pfx_valid);
            bad += expect_true(pl_cl.active() && qc_cl == kBufRows && pl_cl.score_sub_chunk == expected_sc_cap,
                               "sim Ultra clamps decoupled q_chunk to buf_rows");

            // stream_mode == true (non-CoW) -> never decouples even on Ultra.
            int qc_str = 300;
            const auto pl_str = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, /*stream_mode=*/true, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_str, nullptr);
            bad += expect_true(pl_str.score_sub_chunk == 0 && qc_str <= expected_sc_cap,
                               "sim Ultra stream_mode=true keeps legacy coupled q_chunk");

            // AUTOTUNE=0 on Ultra (even with V3=1 forced) -> atomic rollback to coupled q_chunk.
            md::set_metal_autotune_override_for_test(0);
            int qc_at = 300;
            const auto pl_at = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_at, &pfx_valid);
            bad += expect_true(pl_at.active() && qc_at == expected_sc_cap && pl_at.score_sub_chunk == 0,
                               "sim Ultra AUTOTUNE=0 rolls back atomically to coupled q_chunk");
            md::set_metal_autotune_override_for_test(1);

            // Simulated Apple10 Pro 64 GiB -> coupled q_chunk (zero extrapolation).
            md::MetalHwTopo sim_pro{};
            sim_pro.is_apple10 = true;
            sim_pro.gpu_gen = 17;
            sim_pro.gpu_cores = 20;
            sim_pro.host_ram_bytes = uint64_t(64) << 30;
            md::set_hw_topo_override_for_test(&sim_pro);
            int qc_pro = 300;
            const auto pl_pro = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_pro, &pfx_valid);
            bad += expect_true(pl_pro.active() && qc_pro == expected_sc_cap && pl_pro.score_sub_chunk == 0,
                               "sim Apple10 Pro 64G keeps coupled q_chunk");

            // Simulated Apple10 M5 16 GiB -> coupled q_chunk (zero extrapolation).
            md::MetalHwTopo sim_m5{};
            sim_m5.is_apple10 = true;
            sim_m5.gpu_gen = 17;
            sim_m5.gpu_cores = 8;
            sim_m5.host_ram_bytes = uint64_t(16) << 30;
            md::set_hw_topo_override_for_test(&sim_m5);
            int qc_m5 = 300;
            const auto pl_m5 = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, qc_m5, &pfx_valid);
            bad += expect_true(pl_m5.active() && qc_m5 == expected_sc_cap && pl_m5.score_sub_chunk == 0,
                               "sim Apple10 M5 16G keeps coupled q_chunk");

            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }

        // 2) Edge case 1: pfx_blocks == 0 -> must NOT take CoW (existing non-CoW use_v3 path).
        p::QsaKv2Seg pfx_zero = pfx_valid;
        pfx_zero.pfx_blocks = 0;
        int q_chunk_z = 300;
        const auto plan_z = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_z, &pfx_zero);
        bad += expect_true(plan_z.active() && plan_z.use_v3 && !plan_z.use_cow,
                           "pfx_blocks==0 takes non-CoW use_v3, not use_cow");

        // 3) Negative pfx_blocks -> fail closed.
        p::QsaKv2Seg pfx_neg = pfx_valid;
        pfx_neg.pfx_blocks = -4;
        int q_chunk_neg = 300;
        const auto plan_neg = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_neg, &pfx_neg);
        bad += expect_true(!plan_neg.active() && q_chunk_neg == 300, "pfx_blocks<0 fails closed");

        // 4) Edge case 5: pool_f16 == false (FP32 idx_pool) -> fail closed.
        int q_chunk_f32 = 300;
        const auto plan_f32 = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/false, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_f32, &pfx_valid);
        bad += expect_true(!plan_f32.active() && q_chunk_f32 == 300, "CoW pool_f16==false fails closed");

        // 5) Edge case 5: pfx->idx_pool == nullptr -> fail closed.
        p::QsaKv2Seg pfx_null = pfx_valid;
        pfx_null.idx_pool = nullptr;
        int q_chunk_np = 300;
        const auto plan_np = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_np, &pfx_null);
        bad += expect_true(!plan_np.active() && q_chunk_np == 300, "CoW pfx->idx_pool==nullptr fails closed");

        // 6) Unaligned pfx->idx_pool -> fail closed.
        p::QsaKv2Seg pfx_unaligned = pfx_valid;
        pfx_unaligned.idx_pool = reinterpret_cast<const void*>(uintptr_t(pfx_buf_p) + 2u);
        int q_chunk_ua = 300;
        const auto plan_ua = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_ua, &pfx_unaligned);
        bad += expect_true(!plan_ua.active() && q_chunk_ua == 300, "CoW unaligned pfx->idx_pool fails closed");

        // 7) stream_mode == true with CoW -> fail closed.
        int q_chunk_st = 300;
        const auto plan_st = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/true, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_st, &pfx_valid);
        bad += expect_true(!plan_st.active() && q_chunk_st == 300, "CoW stream_mode==true fails closed");

        // 8) Edge case 7: STRATA_METAL_QSA_SCORE_V3=0 (even with m3_u16=1) -> fail closed, never falls to use_m3.
        p::set_qsa_score_v3_for_test(0);
        p::set_qsa_score_m3_u16_for_test(1);
        int q_chunk_v3off = 300;
        const auto plan_v3off = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_v3off, &pfx_valid);
        bad += expect_true(!plan_v3off.active() && q_chunk_v3off == 300,
                           "CoW V3=0 fails closed even with m3_u16=1");
        p::set_qsa_score_m3_u16_for_test(-1);
        p::set_qsa_score_v3_for_test(-1);

        // 9) Edge case 7: STRATA_METAL_AUTOTUNE=0 (when V3 env unset) -> fail closed.
        if (md::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_V3") < 0) {
            md::set_metal_autotune_override_for_test(0);
            int q_chunk_at0 = 300;
            const auto plan_at0 = p::q4_plan_metal_score_u16(
                iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
                kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
                qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_at0, &pfx_valid);
            bad += expect_true(!plan_at0.active() && q_chunk_at0 == 300, "CoW AUTOTUNE=0 fails closed");
            md::set_metal_autotune_override_for_test(-1);
        }

        // 10) STRATA_METAL_FORCE_M3=1 -> cow_ready false and plan fails closed.
        p::set_qsa_score_v3_for_test(1);
        md::set_metal_force_m3_override_for_test(1);
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow_ready(), "force_m3=1 disables cow_ready");
        int q_chunk_fm3 = 300;
        const auto plan_fm3 = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_fm3, &pfx_valid);
        bad += expect_true(!plan_fm3.active() && q_chunk_fm3 == 300, "force_m3=1 disables CoW plan");
        md::set_metal_force_m3_override_for_test(-1);

        // 11) Simulated non-Apple10 (Apple9 M4 16 GiB) -> cow_ready false and CoW plan fails closed.
        md::MetalHwTopo sim_m4{};
        sim_m4.is_apple10 = false;
        sim_m4.gpu_gen = 16;
        sim_m4.gpu_cores = 10;
        sim_m4.host_ram_bytes = uint64_t(16) << 30;
        md::set_hw_topo_override_for_test(&sim_m4);
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow_ready(), "non-Apple10 disables cow_ready");
        int q_chunk_m4 = 300;
        const auto plan_m4 = p::q4_plan_metal_score_u16(
            iq_p, sfx_p, /*pool_f16=*/true, kNRows, kNRows, kIdxHeads, kIdxDim, kIdxBlock,
            kTopBlocks, kMaxBlocks, /*stream_mode=*/false, score_p, kScoreFloats, awork_p, kAworkFloats,
            qraw_p, kBufRows, dummy_ids, dummy_cnt, kSelCap, q_chunk_m4, &pfx_valid);
        bad += expect_true(!plan_m4.active() && q_chunk_m4 == 300, "non-Apple10 fails closed on CoW plan");
        md::set_hw_topo_override_for_test(nullptr);

        // 12) --no-metal-optimize -> cow_ready false.
        g::metal::set_optimize(false);
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow_ready(), "optimize=false disables cow_ready");
        g::metal::set_optimize(true);
        p::set_qsa_score_v3_for_test(-1);
    }

    std::printf("[%s] compile & policy/planning checks (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int verify_u16_bit_exact(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                         int rows, int stride, const char* label) {
    int errs = 0;
    uint32_t max_diff = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < stride; ++c) {
            const size_t idx = size_t(r) * size_t(stride) + size_t(c);
            if (got[idx] != ref[idx]) {
                const uint32_t d = got[idx] > ref[idx] ? (got[idx] - ref[idx]) : (ref[idx] - got[idx]);
                max_diff = std::max(max_diff, d);
                if (errs < 4) {
                    std::printf("[FAIL] %s sc_u16 mismatch r=%d c=%d got=%u ref=%u\n",
                                label, r, c, unsigned(got[idx]), unsigned(ref[idx]));
                }
                ++errs;
            }
        }
    }
    if (errs > 0) {
        std::printf("[FAIL] %s total sc_u16 mismatches=%d max_diff=%u\n", label, errs, max_diff);
    }
    return errs > 0 ? 1 : 0;
}

int verify_topk_exact(const std::vector<int32_t>& got_cnt, const std::vector<int32_t>& got_ids,
                      const std::vector<int32_t>& ref_cnt, const std::vector<int32_t>& ref_ids,
                      int rows, int sel_cap, const char* label) {
    int errs = 0;
    for (int r = 0; r < rows; ++r) {
        if (got_cnt[size_t(r)] != ref_cnt[size_t(r)]) {
            if (errs < 4) {
                std::printf("[FAIL] %s sel_count mismatch r=%d got=%d ref=%d\n",
                            label, r, got_cnt[size_t(r)], ref_cnt[size_t(r)]);
            }
            ++errs;
            continue;
        }
        const int n = ref_cnt[size_t(r)];
        const size_t base = size_t(r) * size_t(sel_cap);
        for (int j = 0; j < n; ++j) {
            if (got_ids[base + size_t(j)] != ref_ids[base + size_t(j)]) {
                if (errs < 4) {
                    std::printf("[FAIL] %s sel_ids mismatch r=%d j=%d got=%d ref=%d\n",
                                label, r, j, got_ids[base + size_t(j)], ref_ids[base + size_t(j)]);
                }
                ++errs;
                break;
            }
        }
    }
    return errs > 0 ? 1 : 0;
}

int test_cow_l1_parity_matrix(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            md::set_qsa_score_v4_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);
    md::set_qsa_score_v4_for_test(1);

    constexpr int kMaxRows = 512;
    constexpr int kMaxBlocks = 512;
    constexpr int kMaxStride = (kMaxBlocks + 7) & ~7;

    std::mt19937 rng(0xB11C0A10u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_iq(size_t(kMaxRows) * kIdxHeads * kIdxDim);
    for (float& x : h_iq) x = dist(rng);
    Buffer d_iq(h_iq);

    std::vector<_Float16> h_pool_f16(size_t(kMaxBlocks) * kIdxDim);
    for (_Float16& h : h_pool_f16) h = _Float16(dist(rng));
    Buffer d_pool_contig(h_pool_f16.size() * 2ULL);
    d_pool_contig.put(h_pool_f16.data(), h_pool_f16.size() * 2ULL);

    const size_t qh_scratch_bytes = size_t((kMaxRows + 63) & ~63) * kIdxHeads * kIdxDim * 2ULL;
    Buffer d_qh_scratch(qh_scratch_bytes);
    Buffer d_sc_ref(size_t(kMaxRows) * kMaxStride * 2ULL);
    Buffer d_sc_cow(size_t(kMaxRows) * kMaxStride * 2ULL);
    Buffer d_ids_ref(size_t(kMaxRows) * kSelCap * 4ULL), d_cnt_ref(size_t(kMaxRows) * 4ULL);
    Buffer d_ids_cow(size_t(kMaxRows) * kSelCap * 4ULL), d_cnt_cow(size_t(kMaxRows) * 4ULL);

    // Direct negative/fail-closed launcher checks
    {
        p::QsaKv2Seg pfx_zero{};
        pfx_zero.idx_pool = d_pool_contig.ptr;
        pfx_zero.pfx_blocks = 0;
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow(
                               d_iq.as(), d_pool_contig.as<uint16_t>(), &pfx_zero, d_sc_cow.as<uint16_t>(),
                               kMaxStride, 128, kIdxHeads, kIdxDim, kIdxBlock, 256, 64, s, nullptr, false,
                               d_qh_scratch.ptr, qh_scratch_bytes),
                           "q4_qsa_score_v3_u16_cow rejects pfx_blocks == 0");
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow(
                               d_iq.as(), d_pool_contig.as<uint16_t>(), nullptr, d_sc_cow.as<uint16_t>(),
                               kMaxStride, 128, kIdxHeads, kIdxDim, kIdxBlock, 256, 64, s, nullptr, false,
                               d_qh_scratch.ptr, qh_scratch_bytes),
                           "q4_qsa_score_v3_u16_cow rejects pfx == nullptr");
        p::QsaKv2Seg pfx_null{};
        pfx_null.idx_pool = nullptr;
        pfx_null.pfx_blocks = 64;
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow(
                               d_iq.as(), d_pool_contig.as<uint16_t>(), &pfx_null, d_sc_cow.as<uint16_t>(),
                               kMaxStride, 128, kIdxHeads, kIdxDim, kIdxBlock, 256, 64, s, nullptr, false,
                               d_qh_scratch.ptr, qh_scratch_bytes),
                           "q4_qsa_score_v3_u16_cow rejects pfx->idx_pool == nullptr");
        p::QsaKv2Seg pfx_ok{};
        pfx_ok.idx_pool = d_pool_contig.ptr;
        pfx_ok.pfx_blocks = 64;
        bad += expect_true(!p::q4_qsa_score_v3_u16_cow(
                               d_iq.as(), nullptr, &pfx_ok, d_sc_cow.as<uint16_t>(),
                               kMaxStride, 128, kIdxHeads, kIdxDim, kIdxBlock, 256, 64, s, nullptr, false,
                               d_qh_scratch.ptr, qh_scratch_bytes),
                           "q4_qsa_score_v3_u16_cow rejects null sfx when max_blocks > pfx_blocks");
        bad += expect_true(!md::q4_qsa_score_v3_u16_cow_raw(
                               d_iq.as(), d_pool_contig.as<uint16_t>(), d_pool_contig.as<uint16_t>(), 65,
                               d_sc_cow.as<uint16_t>(), kMaxStride, 128, kIdxHeads, kIdxDim, kIdxBlock,
                               256, 64, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes, /*force_variant=*/1),
                           "force_variant=1 rejects unaligned pfx_blocks=65");
    }

    int cases = 0;
    const size_t store_before = md::q4_qsa_mpp_store_bytes();

    // Main bit-exact matrix: pfx_blocks in {1, 3, 7, 63, 64, 65, 127, 128, 191, 256},
    // rows in {32, 64, 130, 137, 512}, max_blocks in {80, 260, 512}.
    const std::vector<int> kPfxList = {1, 3, 7, 63, 64, 65, 127, 128, 191, 256};
    const std::vector<int> kRowsList = {32, 64, 130, 137, 512};
    const std::vector<int> kMbList = {80, 260, 512};

    for (int max_blocks : kMbList) {
        const int stride = (max_blocks + 7) & ~7;
        for (int pfx_blocks : kPfxList) {
            if (pfx_blocks > max_blocks) continue;
            const int sfx_blocks = max_blocks - pfx_blocks;
            Buffer d_pfx(size_t(pfx_blocks) * kIdxDim * 2ULL);
            d_pfx.put(h_pool_f16.data(), size_t(pfx_blocks) * kIdxDim * 2ULL);
            std::unique_ptr<Buffer> d_sfx;
            if (sfx_blocks > 0) {
                d_sfx = std::make_unique<Buffer>(size_t(sfx_blocks) * kIdxDim * 2ULL);
                d_sfx->put(h_pool_f16.data() + size_t(pfx_blocks) * kIdxDim, size_t(sfx_blocks) * kIdxDim * 2ULL);
            }
            p::QsaKv2Seg pfx{};
            pfx.idx_pool = d_pfx.ptr;
            pfx.pfx_len = pfx_blocks * kIdxBlock;
            pfx.pfx_blocks = pfx_blocks;

            for (int rows : kRowsList) {
                // Choose pos so rows span active causal blocks across both pfx and sfx (and partial tail nv_eff).
                const int64_t pos = std::max<int64_t>(0, int64_t(max_blocks) * kIdxBlock - rows - 1);
                const std::vector<uint16_t> poison(size_t(rows) * size_t(stride), uint16_t(0xBEEFu));
                d_sc_ref.put(poison.data(), poison.size() * 2ULL);
                d_sc_cow.put(poison.data(), poison.size() * 2ULL);

                const bool ref_ok =
                    p::q4_qsa_score_v3_u16(d_iq.as(), d_pool_contig.ptr, /*pool_f16=*/true,
                                           d_sc_ref.as<uint16_t>(), stride, max_blocks,
                                           kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s,
                                           nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes) &&
                    p::q4_qsa_topk_v3_u16(d_sc_ref.as<uint16_t>(), stride, d_ids_ref.as<int32_t>(), kSelCap,
                                          d_cnt_ref.as<int32_t>(), kTopBlocks, kIdxBlock, pos, rows, s, nullptr, false);

                const bool cow_ok =
                    p::q4_qsa_score_v3_u16_cow(d_iq.as(), d_sfx ? d_sfx->as<uint16_t>() : nullptr, &pfx,
                                               d_sc_cow.as<uint16_t>(), stride, max_blocks,
                                               kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s,
                                               nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes) &&
                    p::q4_qsa_topk_v3_u16(d_sc_cow.as<uint16_t>(), stride, d_ids_cow.as<int32_t>(), kSelCap,
                                          d_cnt_cow.as<int32_t>(), kTopBlocks, kIdxBlock, pos, rows, s, nullptr, false);
                ck(g::stream_synchronize(s));

                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "mb=%d pfx=%d rows=%d pos=%lld",
                              max_blocks, pfx_blocks, rows, static_cast<long long>(pos));
                if (!ref_ok || !cow_ok) {
                    std::printf("[FAIL] %s launch failed ref=%d cow=%d\n", lbl, int(ref_ok), int(cow_ok));
                    ++bad;
                    continue;
                }
                bad += verify_u16_bit_exact(
                    d_sc_cow.read<uint16_t>(size_t(rows) * size_t(stride)),
                    d_sc_ref.read<uint16_t>(size_t(rows) * size_t(stride)),
                    rows, stride, lbl);
                bad += verify_topk_exact(
                    d_cnt_cow.read<int32_t>(size_t(rows)),
                    d_ids_cow.read<int32_t>(size_t(rows) * kSelCap),
                    d_cnt_ref.read<int32_t>(size_t(rows)),
                    d_ids_ref.read<int32_t>(size_t(rows) * kSelCap),
                    rows, kSelCap, lbl);
                ++cases;

                // On aligned pfx_blocks, also verify unaligned kernel variant produces bit-exact identical output.
                if ((pfx_blocks & 63) == 0 && rows == 137) {
                    d_sc_cow.put(poison.data(), poison.size() * 2ULL);
                    const bool ua_ok = md::q4_qsa_score_v3_u16_cow_raw(
                        d_iq.as(), d_sfx ? d_sfx->as<uint16_t>() : nullptr, d_pfx.as<uint16_t>(), pfx_blocks,
                        d_sc_cow.as<uint16_t>(), stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s,
                        nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes, /*force_variant=*/2);
                    ck(g::stream_synchronize(s));
                    char lbl_ua[128];
                    std::snprintf(lbl_ua, sizeof(lbl_ua), "force_unaligned mb=%d pfx=%d rows=%d",
                                  max_blocks, pfx_blocks, rows);
                    bad += expect_true(ua_ok, lbl_ua);
                    bad += verify_u16_bit_exact(
                        d_sc_cow.read<uint16_t>(size_t(rows) * size_t(stride)),
                        d_sc_ref.read<uint16_t>(size_t(rows) * size_t(stride)),
                        rows, stride, lbl_ua);
                    ++cases;
                }
            }
        }
    }

    // Extra edge cases:
    // (a) Partial tail tile straddling boundary: b0=64 < pfx_blocks=65 < nv_eff=75 < b0+64=128
    // (b) Pure-prefix CoW (max_blocks == pfx_blocks, sfx_idx_pool_f16 == nullptr) for aligned (64) and unaligned (65)
    // (c) Small tail rows in {1, 17, 31} vs V4 DevK (force_path=5)
    // (d) Device `at != nullptr` + sub-chunked idx_qh_scratch (64-row scratch forces row_off > 0 + pos_off > 0)
    {
        // (a) Boundary-straddling partial tail: max_blocks=80, pfx_blocks=65, rows=32, pos=75*4-32 -> nv_eff=75
        const int max_blocks = 80;
        const int stride = 80;
        const int pfx_blocks = 65;
        const int rows = 32;
        const int64_t pos = 75 * kIdxBlock - rows;
        Buffer d_pfx(size_t(pfx_blocks) * kIdxDim * 2ULL);
        Buffer d_sfx(size_t(max_blocks - pfx_blocks) * kIdxDim * 2ULL);
        d_pfx.put(h_pool_f16.data(), size_t(pfx_blocks) * kIdxDim * 2ULL);
        d_sfx.put(h_pool_f16.data() + size_t(pfx_blocks) * kIdxDim, size_t(max_blocks - pfx_blocks) * kIdxDim * 2ULL);
        p::QsaKv2Seg pfx{};
        pfx.idx_pool = d_pfx.ptr;
        pfx.pfx_len = pfx_blocks * kIdxBlock;
        pfx.pfx_blocks = pfx_blocks;

        const bool ref_ok = p::q4_qsa_score_v3_u16(
            d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), stride, max_blocks,
            kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
        const bool cow_ok = p::q4_qsa_score_v3_u16_cow(
            d_iq.as(), d_sfx.as<uint16_t>(), &pfx, d_sc_cow.as<uint16_t>(), stride, max_blocks,
            kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
        ck(g::stream_synchronize(s));
        bad += expect_true(ref_ok && cow_ok, "boundary partial tail launch");
        bad += verify_u16_bit_exact(
            d_sc_cow.read<uint16_t>(size_t(rows) * stride),
            d_sc_ref.read<uint16_t>(size_t(rows) * stride), rows, stride, "boundary_tail_nv75");
        ++cases;

        // (b) Pure-prefix null suffix (aligned 64 and unaligned 65)
        for (int pure_pfx : {64, 65}) {
            const int st_p = (pure_pfx + 7) & ~7;
            Buffer d_pp(size_t(pure_pfx) * kIdxDim * 2ULL);
            d_pp.put(h_pool_f16.data(), size_t(pure_pfx) * kIdxDim * 2ULL);
            p::QsaKv2Seg pp{};
            pp.idx_pool = d_pp.ptr;
            pp.pfx_len = pure_pfx * kIdxBlock;
            pp.pfx_blocks = pure_pfx;
            const int64_t p_pos = pure_pfx * kIdxBlock - 32;
            const bool r_ok = p::q4_qsa_score_v3_u16(
                d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), st_p, pure_pfx,
                kIdxHeads, kIdxDim, kIdxBlock, p_pos, 32, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
            const bool c_ok = p::q4_qsa_score_v3_u16_cow(
                d_iq.as(), nullptr, &pp, d_sc_cow.as<uint16_t>(), st_p, pure_pfx,
                kIdxHeads, kIdxDim, kIdxBlock, p_pos, 32, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
            ck(g::stream_synchronize(s));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "pure_pfx_null_sfx_%d", pure_pfx);
            bad += expect_true(r_ok && c_ok, lbl);
            bad += verify_u16_bit_exact(
                d_sc_cow.read<uint16_t>(32ULL * size_t(st_p)),
                d_sc_ref.read<uint16_t>(32ULL * size_t(st_p)), 32, st_p, lbl);
            ++cases;
        }

        // (c) Small tail rows {1, 17, 31} vs V4 DevK (force_path=5)
        for (int small_r : {1, 17, 31}) {
            const int64_t s_pos = max_blocks * kIdxBlock - small_r - 1;
            const bool r_ok = md::q4_qsa_score_v3_raw(
                d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), stride, max_blocks,
                kIdxHeads, kIdxDim, kIdxBlock, s_pos, small_r, s, nullptr, false,
                d_qh_scratch.ptr, qh_scratch_bytes, /*force_path=*/5);
            const bool c_ok = p::q4_qsa_score_v3_u16_cow(
                d_iq.as(), d_sfx.as<uint16_t>(), &pfx, d_sc_cow.as<uint16_t>(), stride, max_blocks,
                kIdxHeads, kIdxDim, kIdxBlock, s_pos, small_r, s, nullptr, false,
                d_qh_scratch.ptr, qh_scratch_bytes);
            ck(g::stream_synchronize(s));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "small_tail_rows_%d", small_r);
            bad += expect_true(r_ok && c_ok, lbl);
            bad += verify_u16_bit_exact(
                d_sc_cow.read<uint16_t>(size_t(small_r) * stride),
                d_sc_ref.read<uint16_t>(size_t(small_r) * stride), small_r, stride, lbl);
            ++cases;
        }

        // (d) Device `at != nullptr` + sub-chunked 64-row scratch (exercises pos_off = row_off > 0)
        const int sub_rows = 137;
        const size_t small_qh_bytes = 64ULL * kIdxHeads * kIdxDim * 2ULL;
        const long long at_val[2] = {static_cast<long long>(max_blocks * kIdxBlock - sub_rows - 1), 0LL};
        Buffer d_at(sizeof(at_val));
        d_at.put(at_val, sizeof(at_val));
        const bool r_at = md::q4_qsa_score_v3_raw(
            d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), stride, max_blocks,
            kIdxHeads, kIdxDim, kIdxBlock, 0, sub_rows, s, d_at.as<long long>(), false,
            d_qh_scratch.ptr, small_qh_bytes, /*force_path=*/5);
        const bool c_at = p::q4_qsa_score_v3_u16_cow(
            d_iq.as(), d_sfx.as<uint16_t>(), &pfx, d_sc_cow.as<uint16_t>(), stride, max_blocks,
            kIdxHeads, kIdxDim, kIdxBlock, 0, sub_rows, s, d_at.as<long long>(), false,
            d_qh_scratch.ptr, small_qh_bytes);
        ck(g::stream_synchronize(s));
        bad += expect_true(r_at && c_at, "device_at_subchunk_launch");
        bad += verify_u16_bit_exact(
            d_sc_cow.read<uint16_t>(size_t(sub_rows) * stride),
            d_sc_ref.read<uint16_t>(size_t(sub_rows) * stride), sub_rows, stride, "device_at_subchunk");
        ++cases;

        // (e) Single-column unaligned (grid_x == 1, max_blocks <= 64, b_bnd == 0):
        // skips non-boundary dispatch completely and runs only 1-column cow_boundary.
        for (int mb_sc : {17, 60, 64}) {
            const int st_sc = (mb_sc + 7) & ~7;
            for (int pfx_sc : {1, 3, 63}) {
                if (pfx_sc > mb_sc) continue;
                const int sfx_sc = mb_sc - pfx_sc;
                Buffer d_pfx_sc(size_t(pfx_sc) * kIdxDim * 2ULL);
                d_pfx_sc.put(h_pool_f16.data(), size_t(pfx_sc) * kIdxDim * 2ULL);
                std::unique_ptr<Buffer> d_sfx_sc;
                if (sfx_sc > 0) {
                    d_sfx_sc = std::make_unique<Buffer>(size_t(sfx_sc) * kIdxDim * 2ULL);
                    d_sfx_sc->put(h_pool_f16.data() + size_t(pfx_sc) * kIdxDim, size_t(sfx_sc) * kIdxDim * 2ULL);
                }
                p::QsaKv2Seg pfx_seg{};
                pfx_seg.idx_pool = d_pfx_sc.ptr;
                pfx_seg.pfx_len = pfx_sc * kIdxBlock;
                pfx_seg.pfx_blocks = pfx_sc;
                for (int r_sc : {1, 17, 64, 130}) {
                    const int64_t pos_sc = std::max<int64_t>(0, int64_t(mb_sc) * kIdxBlock - r_sc - 1);
                    const std::vector<uint16_t> poison(size_t(r_sc) * size_t(st_sc), uint16_t(0xBEEFu));
                    d_sc_ref.put(poison.data(), poison.size() * 2ULL);
                    d_sc_cow.put(poison.data(), poison.size() * 2ULL);
                    const bool r_ok = md::q4_qsa_score_v3_raw(
                        d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), st_sc, mb_sc,
                        kIdxHeads, kIdxDim, kIdxBlock, pos_sc, r_sc, s, nullptr, false,
                        d_qh_scratch.ptr, qh_scratch_bytes, /*force_path=*/5);
                    const uint64_t disp_before = g::metal::stats().dispatches;
                    const bool c_ok = p::q4_qsa_score_v3_u16_cow(
                        d_iq.as(), d_sfx_sc ? d_sfx_sc->as<uint16_t>() : nullptr, &pfx_seg,
                        d_sc_cow.as<uint16_t>(), st_sc, mb_sc, kIdxHeads, kIdxDim, kIdxBlock, pos_sc, r_sc, s,
                        nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
                    const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
                    ck(g::stream_synchronize(s));
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "single_col mb=%d pfx=%d rows=%d", mb_sc, pfx_sc, r_sc);
                    bad += expect_true(r_ok && c_ok, lbl);
                    // Expect exactly 2 dispatches (1 pack_idx_q + 1 cow_boundary; no wasted nonboundary dispatch).
                    bad += expect_true(disp_delta == 2ULL, "single_col skips non-boundary dispatch");
                    bad += verify_u16_bit_exact(
                        d_sc_cow.read<uint16_t>(size_t(r_sc) * size_t(st_sc)),
                        d_sc_ref.read<uint16_t>(size_t(r_sc) * size_t(st_sc)), r_sc, st_sc, lbl);
                    ++cases;
                }
            }
        }

        // (f) pfx_blocks > max_blocks with b_bnd >= grid_x (e.g. max_blocks=100 -> grid_x=2, pfx_blocks=130 -> b_bnd=2)
        // AND pfx_blocks > max_blocks with b_bnd == grid_x - 1 (e.g. max_blocks=100, pfx_blocks=105 -> b_bnd=1).
        for (int pfx_gt : {105, 130, 195}) {
            const int mb_gt = 100;
            const int st_gt = 128;  // score_stride > max_blocks (tail zeroing check!)
            Buffer d_pfx_gt(size_t(pfx_gt) * kIdxDim * 2ULL);
            d_pfx_gt.put(h_pool_f16.data(), size_t(pfx_gt) * kIdxDim * 2ULL);
            p::QsaKv2Seg pfx_seg{};
            pfx_seg.idx_pool = d_pfx_gt.ptr;
            pfx_seg.pfx_len = pfx_gt * kIdxBlock;
            pfx_seg.pfx_blocks = pfx_gt;
            const int r_gt = 130;
            const int64_t pos_gt = int64_t(mb_gt) * kIdxBlock - 10;
            const std::vector<uint16_t> poison(size_t(r_gt) * size_t(st_gt), uint16_t(0xBEEFu));
            d_sc_ref.put(poison.data(), poison.size() * 2ULL);
            d_sc_cow.put(poison.data(), poison.size() * 2ULL);
            const bool r_ok = md::q4_qsa_score_v3_raw(
                d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), st_gt, mb_gt,
                kIdxHeads, kIdxDim, kIdxBlock, pos_gt, r_gt, s, nullptr, false,
                d_qh_scratch.ptr, qh_scratch_bytes, /*force_path=*/5);
            const uint64_t disp_before = g::metal::stats().dispatches;
            const bool c_ok = p::q4_qsa_score_v3_u16_cow(
                d_iq.as(), nullptr, &pfx_seg, d_sc_cow.as<uint16_t>(), st_gt, mb_gt,
                kIdxHeads, kIdxDim, kIdxBlock, pos_gt, r_gt, s, nullptr, false,
                d_qh_scratch.ptr, qh_scratch_bytes);
            const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "pfx_gt_mb mb=%d st=%d pfx=%d", mb_gt, st_gt, pfx_gt);
            bad += expect_true(r_ok && c_ok, lbl);
            const uint64_t want_disp = ((pfx_gt >> 6) >= ((mb_gt + 63) / 64)) ? 2ULL : 3ULL;
            bad += expect_true(disp_delta == want_disp, lbl);
            bad += verify_u16_bit_exact(
                d_sc_cow.read<uint16_t>(size_t(r_gt) * size_t(st_gt)),
                d_sc_ref.read<uint16_t>(size_t(r_gt) * size_t(st_gt)), r_gt, st_gt, lbl);
            ++cases;
        }

        // (g) uniform_committed = true with score_stride > max_blocks and b0 >= nv_max tail zeroing,
        // including boundary column partially valid (nv_max == pfx_blocks == 100, b0_bnd=64 < 100 < 128)
        // and boundary column completely >= nv_max (nv_max = 50 < b0_bnd = 64).
        for (int nv_blocks : {50, 100, 150, 200}) {
            const int mb_uc = 200;
            const int st_uc = 224;  // score_stride > max_blocks (200..223 tail)
            const int pfx_uc = 100;
            const int r_uc = 130;
            Buffer d_pfx_uc(size_t(pfx_uc) * kIdxDim * 2ULL);
            Buffer d_sfx_uc(size_t(mb_uc - pfx_uc) * kIdxDim * 2ULL);
            d_pfx_uc.put(h_pool_f16.data(), size_t(pfx_uc) * kIdxDim * 2ULL);
            d_sfx_uc.put(h_pool_f16.data() + size_t(pfx_uc) * kIdxDim, size_t(mb_uc - pfx_uc) * kIdxDim * 2ULL);
            p::QsaKv2Seg pfx_seg{};
            pfx_seg.idx_pool = d_pfx_uc.ptr;
            pfx_seg.pfx_len = pfx_uc * kIdxBlock;
            pfx_seg.pfx_blocks = pfx_uc;
            const int64_t pos_uc = int64_t(nv_blocks) * kIdxBlock;
            const std::vector<uint16_t> poison(size_t(r_uc) * size_t(st_uc), uint16_t(0xBEEFu));
            d_sc_ref.put(poison.data(), poison.size() * 2ULL);
            d_sc_cow.put(poison.data(), poison.size() * 2ULL);
            const bool r_ok = md::q4_qsa_score_v3_raw(
                d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(), st_uc, mb_uc,
                kIdxHeads, kIdxDim, kIdxBlock, pos_uc, r_uc, s, nullptr, /*uniform_committed=*/true,
                d_qh_scratch.ptr, qh_scratch_bytes, /*force_path=*/5);
            const bool c_ok = p::q4_qsa_score_v3_u16_cow(
                d_iq.as(), d_sfx_uc.as<uint16_t>(), &pfx_seg, d_sc_cow.as<uint16_t>(), st_uc, mb_uc,
                kIdxHeads, kIdxDim, kIdxBlock, pos_uc, r_uc, s, nullptr, /*uniform_committed=*/true,
                d_qh_scratch.ptr, qh_scratch_bytes);
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "uniform_committed mb=%d st=%d pfx=%d nv=%d",
                          mb_uc, st_uc, pfx_uc, nv_blocks);
            bad += expect_true(r_ok && c_ok, lbl);
            bad += verify_u16_bit_exact(
                d_sc_cow.read<uint16_t>(size_t(r_uc) * size_t(st_uc)),
                d_sc_ref.read<uint16_t>(size_t(r_uc) * size_t(st_uc)), r_uc, st_uc, lbl);
            ++cases;
        }

        // (h) Metal graph capture / ICB replay of unaligned split q4_qsa_score_v3_u16_cow + q4_qsa_topk_v3_u16:
        // verifies ParallelScope(nonboundary || boundary) -> top-K hazard barrier is preserved in ICB replay.
        {
            const int mb_icb = 260;
            const int st_icb = (mb_icb + 7) & ~7;
            const int pfx_icb = 127;  // unaligned (b_bnd = 1, grid_x = 5 -> both nonboundary + boundary active)
            const int r_icb = 137;
            const int64_t pos_icb = int64_t(mb_icb) * kIdxBlock - r_icb - 1;
            Buffer d_pfx_icb(size_t(pfx_icb) * kIdxDim * 2ULL);
            Buffer d_sfx_icb(size_t(mb_icb - pfx_icb) * kIdxDim * 2ULL);
            d_pfx_icb.put(h_pool_f16.data(), size_t(pfx_icb) * kIdxDim * 2ULL);
            d_sfx_icb.put(h_pool_f16.data() + size_t(pfx_icb) * kIdxDim, size_t(mb_icb - pfx_icb) * kIdxDim * 2ULL);
            p::QsaKv2Seg pfx_seg{};
            pfx_seg.idx_pool = d_pfx_icb.ptr;
            pfx_seg.pfx_len = pfx_icb * kIdxBlock;
            pfx_seg.pfx_blocks = pfx_icb;

            const std::vector<uint16_t> poison(size_t(r_icb) * size_t(st_icb), uint16_t(0xBEEFu));
            d_sc_ref.put(poison.data(), poison.size() * 2ULL);
            const bool ref_ok =
                p::q4_qsa_score_v3_u16(d_iq.as(), d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(),
                                       st_icb, mb_icb, kIdxHeads, kIdxDim, kIdxBlock, pos_icb, r_icb, s,
                                       nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes) &&
                p::q4_qsa_topk_v3_u16(d_sc_ref.as<uint16_t>(), st_icb, d_ids_ref.as<int32_t>(), kSelCap,
                                      d_cnt_ref.as<int32_t>(), kTopBlocks, kIdxBlock, pos_icb, r_icb, s,
                                      nullptr, false);
            ck(g::stream_synchronize(s));
            bad += expect_true(ref_ok, "icb_cow_split ref launch");
            const auto ref_sc = d_sc_ref.read<uint16_t>(size_t(r_icb) * size_t(st_icb));
            const auto ref_cnt = d_cnt_ref.read<int32_t>(size_t(r_icb));
            const auto ref_ids = d_ids_ref.read<int32_t>(size_t(r_icb) * kSelCap);

            ck(g::begin_capture(s));
            const bool cap_ok =
                p::q4_qsa_score_v3_u16_cow(d_iq.as(), d_sfx_icb.as<uint16_t>(), &pfx_seg,
                                           d_sc_cow.as<uint16_t>(), st_icb, mb_icb, kIdxHeads, kIdxDim, kIdxBlock,
                                           pos_icb, r_icb, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes) &&
                p::q4_qsa_topk_v3_u16(d_sc_cow.as<uint16_t>(), st_icb, d_ids_cow.as<int32_t>(), kSelCap,
                                      d_cnt_cow.as<int32_t>(), kTopBlocks, kIdxBlock, pos_icb, r_icb, s,
                                      nullptr, false);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            bad += expect_true(cap_ok, "icb_cow_split capture");
            if (cap_ok) {
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_sc_cow.ptr, 0xEF, size_t(r_icb) * size_t(st_icb) * 2ULL, s));
                    ck(g::memset_async(d_ids_cow.ptr, 0xFF, size_t(r_icb) * kSelCap * 4ULL, s));
                    ck(g::memset_async(d_cnt_cow.ptr, 0xFF, size_t(r_icb) * 4ULL, s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "icb_cow_split_rep%d", rep);
                    bad += verify_u16_bit_exact(
                        d_sc_cow.read<uint16_t>(size_t(r_icb) * size_t(st_icb)), ref_sc, r_icb, st_icb, lbl);
                    bad += verify_topk_exact(
                        d_cnt_cow.read<int32_t>(size_t(r_icb)),
                        d_ids_cow.read<int32_t>(size_t(r_icb) * kSelCap),
                        ref_cnt, ref_ids, r_icb, kSelCap, lbl);
                }
                ck(g::graph_exec_destroy(ex));
            }
            ck(g::graph_destroy(gr));
            ++cases;
        }
    }

    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    bad += expect_true(store_after == store_before,
                       "idx_qh_scratch reuse must allocate 0 extra bytes in qsa_mpp_store");

    std::printf("[%s] L1 bit-exact CoW parity matrix (%d cases, store_delta=%zu B, %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", cases, store_after - store_before, bad);
    return bad;
}

int test_192k_multichunk_and_bench(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            md::set_qsa_score_v4_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);
    md::set_qsa_score_v4_for_test(1);

    // Real 192K+16K geometry: pfx_blocks = 45440 (181,760 tokens), 4096 suffix query tokens -> max_blocks = 46464.
    // Also tests unaligned pfx_blocks = 45441 AND real 168,971-tok CoW prefix pfx_blocks = 42242
    // across multi-chunk prefill (q_chunk = 968 -> 5 chunks, tail m = 224).
    constexpr int kPfxAligned = 45440;
    constexpr int kPfxUnalignedReal = 42242;  // 168,971-tok CoW prefix (42242 % 64 = 2)
    constexpr int kSuffixRows = 4096;
    constexpr int kQChunk = 968;
    constexpr int kMaxBlocks = kPfxAligned + (kSuffixRows / kIdxBlock);  // 46464
    constexpr int kStride = (kMaxBlocks + 7) & ~7;                        // 46464

    std::mt19937 rng(0x19245440u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> h_iq(size_t(kSuffixRows) * kIdxHeads * kIdxDim);
    for (float& x : h_iq) x = dist(rng);
    Buffer d_iq(h_iq);

    std::vector<_Float16> h_pool(size_t(kMaxBlocks) * kIdxDim);
    for (size_t i = 0; i < h_pool.size(); ++i) h_pool[i] = _Float16(dist(rng));
    Buffer d_pool_contig(h_pool.size() * 2ULL);
    d_pool_contig.put(h_pool.data(), h_pool.size() * 2ULL);

    const size_t qh_scratch_bytes = size_t(kSuffixRows) * kIdxHeads * kIdxDim * 2ULL;
    Buffer d_qh_scratch(qh_scratch_bytes);
    Buffer d_sc_ref(size_t(kQChunk) * kStride * 2ULL);
    Buffer d_sc_cow(size_t(kQChunk) * kStride * 2ULL);
    Buffer d_ids_ref(size_t(kQChunk) * kSelCap * 4ULL), d_cnt_ref(size_t(kQChunk) * 4ULL);
    Buffer d_ids_cow(size_t(kQChunk) * kSelCap * 4ULL), d_cnt_cow(size_t(kQChunk) * 4ULL);

    for (int pfx_blocks : {kPfxAligned, kPfxAligned + 1, kPfxUnalignedReal}) {
        const int sfx_blocks = kMaxBlocks - pfx_blocks;
        Buffer d_pfx(size_t(pfx_blocks) * kIdxDim * 2ULL);
        Buffer d_sfx(size_t(sfx_blocks) * kIdxDim * 2ULL);
        d_pfx.put(h_pool.data(), size_t(pfx_blocks) * kIdxDim * 2ULL);
        d_sfx.put(h_pool.data() + size_t(pfx_blocks) * kIdxDim, size_t(sfx_blocks) * kIdxDim * 2ULL);
        p::QsaKv2Seg pfx{};
        pfx.idx_pool = d_pfx.ptr;
        pfx.pfx_len = pfx_blocks * kIdxBlock;
        pfx.pfx_blocks = pfx_blocks;

        const int64_t pos0 = int64_t(kPfxAligned) * kIdxBlock;
        int chunks_checked = 0;
        for (int off = 0; off < kSuffixRows; off += kQChunk) {
            const int m = std::min(kQChunk, kSuffixRows - off);
            const float* iq_off = d_iq.as() + size_t(off) * kIdxHeads * kIdxDim;
            const bool ref_ok =
                p::q4_qsa_score_v3_u16(iq_off, d_pool_contig.ptr, true, d_sc_ref.as<uint16_t>(),
                                       kStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                                       pos0 + off, m, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes) &&
                p::q4_qsa_topk_v3_u16(d_sc_ref.as<uint16_t>(), kStride, d_ids_ref.as<int32_t>(), kSelCap,
                                      d_cnt_ref.as<int32_t>(), kTopBlocks, kIdxBlock, pos0 + off, m, s, nullptr, false);
            const bool cow_ok =
                p::q4_qsa_score_v3_u16_cow(iq_off, d_sfx.as<uint16_t>(), &pfx, d_sc_cow.as<uint16_t>(),
                                           kStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                                           pos0 + off, m, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes) &&
                p::q4_qsa_topk_v3_u16(d_sc_cow.as<uint16_t>(), kStride, d_ids_cow.as<int32_t>(), kSelCap,
                                      d_cnt_cow.as<int32_t>(), kTopBlocks, kIdxBlock, pos0 + off, m, s, nullptr, false);
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "192k_pfx=%d_off=%d_m=%d", pfx_blocks, off, m);
            bad += expect_true(ref_ok && cow_ok, lbl);
            bad += verify_u16_bit_exact(
                d_sc_cow.read<uint16_t>(size_t(m) * kStride),
                d_sc_ref.read<uint16_t>(size_t(m) * kStride), m, kStride, lbl);
            bad += verify_topk_exact(
                d_cnt_cow.read<int32_t>(size_t(m)),
                d_ids_cow.read<int32_t>(size_t(m) * kSelCap),
                d_cnt_ref.read<int32_t>(size_t(m)),
                d_ids_ref.read<int32_t>(size_t(m) * kSelCap),
                m, kSelCap, lbl);
            ++chunks_checked;
        }
        std::printf("[%s] 192K multi-chunk CoW pfx_blocks=%d (%d chunks, n=%d, q_chunk=%d): bit-exact\n",
                    bad == 0 ? "PASS" : "FAIL", pfx_blocks, chunks_checked, kSuffixRows, kQChunk);

        // Microbenchmark on aligned (45440) AND unaligned (45441, 42242):
        // Compare CoW V4 U16 (q_chunk=968) vs Legacy FP32 CoW (q_chunk=344 from 16M f32 score_).
        if (pfx_blocks == kPfxAligned || pfx_blocks == kPfxAligned + 1 || pfx_blocks == kPfxUnalignedReal) {
            constexpr int kBenchRows = kQChunk;  // 968 rows
            constexpr int kLegacyChunk = 344;    // 16M f32 / 46464 = 344 rows (matches production score_ cap)
            constexpr int kIters = 7;
            Buffer d_score_f32(size_t(kLegacyChunk) * kMaxBlocks * sizeof(float));

            auto run_cow_score = [&]() {
                (void) p::q4_qsa_score_v3_u16_cow(
                    d_iq.as(), d_sfx.as<uint16_t>(), &pfx, d_sc_cow.as<uint16_t>(),
                    kStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                    pos0, kBenchRows, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
            };
            auto run_cow_score_topk = [&]() {
                (void) p::q4_qsa_score_v3_u16_cow(
                    d_iq.as(), d_sfx.as<uint16_t>(), &pfx, d_sc_cow.as<uint16_t>(),
                    kStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                    pos0, kBenchRows, s, nullptr, false, d_qh_scratch.ptr, qh_scratch_bytes);
                (void) p::q4_qsa_topk_v3_u16(
                    d_sc_cow.as<uint16_t>(), kStride, d_ids_cow.as<int32_t>(), kSelCap,
                    d_cnt_cow.as<int32_t>(), kTopBlocks, kIdxBlock, pos0, kBenchRows, s, nullptr, false);
            };
            auto run_legacy_score = [&]() {
                for (int off = 0; off < kBenchRows; off += kLegacyChunk) {
                    const int m = std::min(kLegacyChunk, kBenchRows - off);
                    p::q4_qsa_score_f16(
                        d_iq.as() + size_t(off) * kIdxHeads * kIdxDim, d_sfx.as<uint16_t>(),
                        d_score_f32.as(), kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                        pos0 + off, m, s, nullptr, &pfx, false);
                }
            };
            auto run_legacy_score_topk = [&]() {
                for (int off = 0; off < kBenchRows; off += kLegacyChunk) {
                    const int m = std::min(kLegacyChunk, kBenchRows - off);
                    p::q4_qsa_score_f16(
                        d_iq.as() + size_t(off) * kIdxHeads * kIdxDim, d_sfx.as<uint16_t>(),
                        d_score_f32.as(), kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                        pos0 + off, m, s, nullptr, &pfx, false);
                    p::q4_qsa_topk(
                        d_score_f32.as(), kMaxBlocks, d_ids_ref.as<int32_t>(), kSelCap,
                        d_cnt_ref.as<int32_t>(), kTopBlocks, kIdxBlock, pos0 + off, m, s, nullptr);
                }
            };

            auto time_once_ms = [&](auto&& fn) -> double {
                ck(g::stream_synchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            auto time_median_ms = [&](auto&& fn) -> double {
                std::vector<double> ts;
                ts.reserve(kIters);
                for (int i = 0; i < kIters; ++i) ts.push_back(time_once_ms(fn));
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2];
            };

            // Warm pipelines once (legacy pack_k+64x64 already compiled on first call), then measure cold/median.
            const double legacy_cold_ms = time_once_ms(run_legacy_score);
            const double cow_cold_ms = time_once_ms(run_cow_score);
            const double legacy_score_ms = time_median_ms(run_legacy_score);
            const double cow_score_ms = time_median_ms(run_cow_score);
            const double legacy_st_ms = time_median_ms(run_legacy_score_topk);
            const double cow_st_ms = time_median_ms(run_cow_score_topk);

            const double flops = 2.0 * double(kBenchRows) * double(kMaxBlocks) * double(kIdxHeads) * double(kIdxDim);
            const double legacy_tf = (flops / (legacy_score_ms * 1e-3)) * 1e-12;
            const double cow_tf = (flops / (cow_score_ms * 1e-3)) * 1e-12;
            const char* tag = ((pfx_blocks & 63) == 0) ? "cow_aligned" : "cow_split";
            std::printf("[BENCH] 192K CoW (pfx=%d, mb=%d, rows=%d, path=%s):\n",
                        pfx_blocks, kMaxBlocks, kBenchRows, tag);
            std::printf("  score cold  : %s=%.3f ms vs legacy_f32=%.3f ms (%.2fx)\n",
                        tag, cow_cold_ms, legacy_cold_ms, legacy_cold_ms / std::max(cow_cold_ms, 1e-6));
            std::printf("  score median: %s=%.3f ms (%.1f TF/s) vs legacy_f32=%.3f ms (%.1f TF/s) -> %.2fx\n",
                        tag, cow_score_ms, cow_tf, legacy_score_ms, legacy_tf,
                        legacy_score_ms / std::max(cow_score_ms, 1e-6));
            std::printf("  score+topk  : cow_v4_u16=%.3f ms vs legacy_f32=%.3f ms -> %.2fx\n",
                        cow_st_ms, legacy_st_ms, legacy_st_ms / std::max(cow_st_ms, 1e-6));
        }
    }

    return bad;
}

int test_decoupled_chunks_gpu_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            md::set_qsa_score_v4_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);
    md::set_qsa_score_v4_for_test(1);

    constexpr int kQsaStart = 128;
    constexpr int kRows = 773;  // 256 + 256 + 256 + 5 (non-multiple tail sm=5 < 32!)
    constexpr int kTotalRows = kQsaStart + kRows;
    constexpr int kSubChunk = 256;
    constexpr int kMaxBlocks = 4096;
    constexpr int kStride = (kMaxBlocks + 7) & ~7;
    const int64_t pos0 = int64_t(3000) * kIdxBlock;

    std::mt19937 rng(20261231u);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<float> h_iq(size_t(kTotalRows) * kIdxHeads * kIdxDim);
    for (float& x : h_iq) x = dist(rng);

    std::vector<_Float16> h_full_f16(size_t(kMaxBlocks) * kIdxDim);
    for (_Float16& h : h_full_f16) h = _Float16(dist(rng));

    Buffer d_iq(h_iq.size() * sizeof(float));
    d_iq.put(h_iq.data(), h_iq.size() * sizeof(float));
    const size_t qh_bytes = size_t(kTotalRows) * kIdxHeads * kIdxDim * sizeof(float);
    Buffer d_qh(qh_bytes);
    Buffer d_sc_ref(size_t(kRows) * size_t(kStride) * sizeof(uint16_t));
    Buffer d_sc_sub(size_t(kSubChunk) * size_t(kStride) * sizeof(uint16_t));
    Buffer d_ids_ref(size_t(kRows) * size_t(kSelCap) * sizeof(int32_t));
    Buffer d_cnt_ref(size_t(kRows) * sizeof(int32_t));
    Buffer d_ids_got(size_t(kRows) * size_t(kSelCap) * sizeof(int32_t));
    Buffer d_cnt_got(size_t(kRows) * sizeof(int32_t));
    const std::vector<int32_t> poison_cnt(kRows, -1);

    struct Mode {
        const char* name;
        int pfx_blocks;  // 0 = non-CoW, >0 = CoW (aligned or unaligned)
    };
    const Mode kModes[] = {
        {"non_cow_v3", 0},
        {"cow_aligned", 2048},
        {"cow_unaligned", 2061},
    };

    const float* iq_start = d_iq.as() + size_t(kQsaStart) * kIdxHeads * kIdxDim;
    for (const auto& m : kModes) {
        const bool is_cow = (m.pfx_blocks > 0);
        Buffer d_pfx(is_cow ? size_t(m.pfx_blocks) * kIdxDim * 2ULL : 64ULL);
        const int sfx_blocks = is_cow ? std::max(1, kMaxBlocks - m.pfx_blocks) : kMaxBlocks;
        Buffer d_sfx(size_t(sfx_blocks) * kIdxDim * 2ULL);
        if (is_cow) {
            d_pfx.put(h_full_f16.data(), size_t(m.pfx_blocks) * kIdxDim * 2ULL);
            d_sfx.put(h_full_f16.data() + size_t(m.pfx_blocks) * kIdxDim,
                      size_t(kMaxBlocks - m.pfx_blocks) * kIdxDim * 2ULL);
        } else {
            d_sfx.put(h_full_f16.data(), size_t(kMaxBlocks) * kIdxDim * 2ULL);
        }
        d_cnt_ref.put(poison_cnt.data(), poison_cnt.size() * sizeof(int32_t));
        d_cnt_got.put(poison_cnt.data(), poison_cnt.size() * sizeof(int32_t));

        p::QsaKv2Seg pfx{};
        pfx.idx_pool = is_cow ? d_pfx.ptr : nullptr;
        pfx.pfx_blocks = m.pfx_blocks;
        pfx.pfx_len = m.pfx_blocks * kIdxBlock;

        p::MetalScoreU16Plan pl_ref{};
        pl_ref.sc_u16 = d_sc_ref.as<uint16_t>();
        pl_ref.sc_stride = kStride;
        pl_ref.idx_qh_scratch = d_qh.ptr;
        pl_ref.idx_qh_bytes = qh_bytes;
        pl_ref.score_sub_chunk = 0;
        pl_ref.use_cow = is_cow;
        pl_ref.use_v3 = !is_cow;

        p::MetalScoreU16Plan pl_sub = pl_ref;
        pl_sub.sc_u16 = d_sc_sub.as<uint16_t>();
        pl_sub.score_sub_chunk = kSubChunk;

        const int done_ref = p::q4_run_metal_score_u16_chunks(
            pl_ref, iq_start, d_sfx.ptr, /*pool_f16=*/true, kMaxBlocks, kTopBlocks,
            kIdxHeads, kIdxDim, kIdxBlock, pos0 + kQsaStart, kRows,
            d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(), s, is_cow ? &pfx : nullptr);
        const int done_got = p::q4_run_metal_score_u16_chunks(
            pl_sub, iq_start, d_sfx.ptr, /*pool_f16=*/true, kMaxBlocks, kTopBlocks,
            kIdxHeads, kIdxDim, kIdxBlock, pos0 + kQsaStart, kRows,
            d_ids_got.as<int32_t>(), kSelCap, d_cnt_got.as<int32_t>(), s, is_cow ? &pfx : nullptr);
        ck(g::stream_synchronize(s));

        bad += expect_true(done_ref == kRows && done_got == kRows,
                           "q4_run_metal_score_u16_chunks completed all rows");

        const auto h_cnt_ref = d_cnt_ref.read<int32_t>(kRows);
        const auto h_cnt_got = d_cnt_got.read<int32_t>(kRows);
        int cnt_nonempty_bad = 0;
        for (int r = 0; r < kRows; ++r) {
            if (h_cnt_ref[size_t(r)] < kTopBlocks * kIdxBlock) ++cnt_nonempty_bad;
        }
        bad += expect_true(cnt_nonempty_bad == 0, "all rows populated >= top_blocks*idx_block selected tokens");

        const int e = verify_topk_exact(
            h_cnt_got, d_ids_got.read<int32_t>(size_t(kRows) * kSelCap),
            h_cnt_ref, d_ids_ref.read<int32_t>(size_t(kRows) * kSelCap),
            kRows, kSelCap, m.name);
        bad += e;
        std::printf("[%s] decoupled score+topk chunks GPU parity (%s, qsa_start=%d, rows=%d, sub=%d)\n",
                    e == 0 ? "PASS" : "FAIL", m.name, kQsaStart, kRows, kSubChunk);
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    const auto& topo = md::hw_topo();
    std::printf("poly_qsa_cow_score_a10_parity: is_apple10=%d cores=%d ram_gib=%.1f\n",
                int(topo.is_apple10), topo.gpu_cores, double(topo.host_ram_bytes) / double(1ULL << 30));

    int bad = 0;
    bad += test_compile_and_policy();

    if (topo.is_apple10 && md::mm_backend() == md::MmBackend::Metal4Mpp && !md::metal_force_m3_enabled()) {
        bad += test_cow_l1_parity_matrix(s);
        bad += test_decoupled_chunks_gpu_parity(s);
        bad += test_192k_multichunk_and_bench(s);
    } else {
        std::printf("[SKIP] Apple10 Metal 4 MPP GPU parity/microbench skipped on non-Apple10/M3 host\n");
    }

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL PASS poly_qsa_cow_score_a10_parity (0 failures)\n");
        return 0;
    }
    std::printf("FAIL poly_qsa_cow_score_a10_parity (%d failures)\n", bad);
    return 1;
}
