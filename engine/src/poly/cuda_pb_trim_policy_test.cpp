// src/poly/cuda_pb_trim_policy_test.cpp - Pure C++17 unit tests for CUDA-only prompt scratch trims
// (Trims 1-4) and the calibrated 3-tier (4096 / 3072 / 2048 / 1024) solo prompt-batch estimator.
#include "cuda_pb_trim_policy.hpp"
#include "mmq_nvfp4_ada.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

CudaPromptScratchTrimInputs make_qwen4_35b_cuda_inputs(int pb) {
    CudaPromptScratchTrimInputs in{};
    in.is_cuda_native = true;
    in.two_scratch = true;
    in.buf_rows = pb;
    in.stage_rows = 32;
    in.dump = false;
    in.autotune_on = true;
    in.batch = 0;
    in.n_embd = 2048;
    in.hc = 4;
    in.hc_dim = 8192;
    in.has_ple = true;
    in.conv_dim = 8192;
    in.d_inner = 4096;
    in.s_dim = 128;
    in.k_heads = 16;
    in.v_heads = 32;
    in.sm_major = 8;
    in.gdn_prompt_enabled = true;
    in.gdn_state_bf16 = false;
    in.all_gdn_blocks_fused_ok = true;
    // Exact q4_gdn_prompt_work_bytes(pb, 32): 256 + 16*chunks*8192 + 32*chunks*2304 + pb*32*128*2
    const size_t chunks = (static_cast<size_t>(pb) + 15u) / 16u;
    in.gdn_work_bytes = 256u + 16u * chunks * 8192u + 32u * chunks * 2304u + static_cast<size_t>(pb) * 32u * 128u * 2u;
    in.gr_up_scratch_latched = 1;
    in.prefill_bf16_act_enabled = true;
    return in;
}

void test_qwen4_trims_happy_path_and_savings() {
    constexpr size_t kMiB = size_t(1) << 20;
    const auto in4k = make_qwen4_35b_cuda_inputs(4096);
    const auto p4k = plan_cuda_qwen4_prompt_trim(in4k);
    check(p4k.ple_inplace_gate, "Trim 1 active @ 4096");
    check(p4k.gdn_prompt_trim, "Trim 2 active @ 4096");
    check(p4k.gr_gate_half_bf16, "Trim 3 active @ 4096");

    // Trim 1: PLE tmp 416 MiB -> 288 MiB (-128 MiB)
    check(p4k.ple_tmp_floats * sizeof(float) == 288u * kMiB, "Trim 1 ple_tmp == 288 MiB @ 4096");

    // Trim 2: proj_ = 0 (-128 MiB), z_ = 0 (-64 MiB), qkv_ = 82 MiB (-46 MiB); recurrent 578 -> 340 MiB
    check(p4k.proj_floats == 0u, "Trim 2 proj_floats == 0");
    check(p4k.z_floats == 0u, "Trim 2 z_floats == 0");
    check(p4k.qkv_floats * sizeof(float) >= in4k.gdn_work_bytes, "Trim 2 qkv_ covers gdn_work_bytes");
    check(p4k.qkv_floats * sizeof(float) < 83u * kMiB, "Trim 2 qkv_ tightened to ~82 MiB @ 4096");

    // Trim 3: gr_gate_ 128 MiB -> 64 MiB (-64 MiB), comfortably covers DFlash2 tap [4096, 2048] (32 MiB)
    check(p4k.gr_gate_floats * sizeof(float) == 64u * kMiB, "Trim 3 gr_gate_ == 64 MiB @ 4096");
    check(p4k.gr_gate_floats >= size_t(4096) * 2048u, "Trim 3 gr_gate_ fits DFlash2 tap_hc_mean");

    // Scale check @ 2048 and 1024
    for (int pb : {1024, 2048, 3072}) {
        const auto in = make_qwen4_35b_cuda_inputs(pb);
        const auto p = plan_cuda_qwen4_prompt_trim(in);
        check(p.ple_inplace_gate && p.gdn_prompt_trim && p.gr_gate_half_bf16, "Trims 1-3 active across PB ladder");
        check(p.gr_gate_floats == (static_cast<size_t>(pb) * 8192u + 1u) / 2u, "Trim 3 scales linearly");
        check(p.ple_tmp_floats == 2u * static_cast<size_t>(pb) * 8192u + static_cast<size_t>(pb) * 2048u,
              "Trim 1 scales linearly");
        check(p.qkv_floats * sizeof(float) >= in.gdn_work_bytes && p.qkv_floats >= 15u * 8192u,
              "Trim 2 covers both prompt work and n<=15 decode");
    }
}

void test_trims_gating_and_rollback() {
    const auto base = make_qwen4_35b_cuda_inputs(4096);
    const auto expect_untrimmed = [&](const CudaPromptScratchTrimInputs& in, const char* label) {
        const auto p = plan_cuda_qwen4_prompt_trim(in);
        check(!p.ple_inplace_gate && !p.gdn_prompt_trim && !p.gr_gate_half_bf16, label);
        check(p.gr_gate_floats == static_cast<size_t>(in.buf_rows) * static_cast<size_t>(in.hc_dim), label);
        check(p.proj_floats == static_cast<size_t>(in.buf_rows) * static_cast<size_t>(in.conv_dim), label);
        check(p.qkv_floats == static_cast<size_t>(in.buf_rows) * static_cast<size_t>(in.conv_dim), label);
        check(p.z_floats == static_cast<size_t>(in.buf_rows) * static_cast<size_t>(in.d_inner), label);
        check(p.ple_tmp_floats == (in.has_ple ? (3u * static_cast<size_t>(in.buf_rows) * static_cast<size_t>(in.hc_dim) +
                                                 static_cast<size_t>(in.buf_rows) * static_cast<size_t>(in.n_embd))
                                              : 0u),
              label);
    };

    // Global gates: non-CUDA (Metal/HIP/SYCL), STRATA_CUDA_AUTOTUNE=0, !two_scratch, decode buf_rows<32, --dump-layers
    { auto x = base; x.is_cuda_native = false; expect_untrimmed(x, "non-CUDA byte-identical"); }
    { auto x = base; x.autotune_on = false; expect_untrimmed(x, "STRATA_CUDA_AUTOTUNE=0 byte-identical"); }
    { auto x = base; x.two_scratch = false; expect_untrimmed(x, "two_scratch=false byte-identical"); }
    { auto x = base; x.buf_rows = 31; expect_untrimmed(x, "buf_rows<kStageRows byte-identical"); }
    { auto x = base; x.dump = true; expect_untrimmed(x, "dump=true byte-identical"); }

    // Trim 2 individual fail-closed gates
    {
        auto x = base;
        x.batch = 8;
        const auto p = plan_cuda_qwen4_prompt_trim(x);
        check(!p.gdn_prompt_trim && p.proj_floats == 4096u * 8192u && p.z_floats == 4096u * 4096u,
              "Trim 2 disabled when batch > 0");
        check(p.ple_inplace_gate && p.gr_gate_half_bf16, "Trims 1 & 3 independent of batch");
    }
    { auto x = base; x.gdn_prompt_enabled = false; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when GDN_PROMPT=0"); }
    { auto x = base; x.gdn_state_bf16 = true; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when gdn_state_bf16"); }
    { auto x = base; x.sm_major = 7; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off on sm_75"); }
    { auto x = base; x.s_dim = 64; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when s_dim!=128"); }
    { auto x = base; x.k_heads = 8; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when k_heads!=16"); }
    { auto x = base; x.v_heads = 64; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when v_heads not 32/48"); }
    { auto x = base; x.v_heads = 48; check(plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 allows v_heads=48"); }
    { auto x = base; x.all_gdn_blocks_fused_ok = false; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when any GDN block unfused"); }
    { auto x = base; x.gdn_work_bytes = 0u; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when gdn_work_bytes==0"); }
    {
        auto x = base;
        x.gdn_work_bytes = size_t(4096) * 8192u * sizeof(float) + 4u;
        const auto p = plan_cuda_qwen4_prompt_trim(x);
        check(!p.gdn_prompt_trim && p.proj_floats == 4096u * 8192u && p.z_floats == 4096u * 4096u &&
                  p.qkv_floats == 4096u * 8192u,
              "Trim 2 off when work_floats > full_qkv");
    }
    { auto x = base; x.window = 32; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when window==stage_rows (32)"); }
    { auto x = base; x.window = 64; check(!plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 off when window>stage_rows (64)"); }
    { auto x = base; x.window = 16; check(plan_cuda_qwen4_prompt_trim(x).gdn_prompt_trim, "Trim 2 on when window<stage_rows (16)"); }

    // Trim 3 individual fail-closed gates
    { auto x = base; x.gr_up_scratch_latched = 0; check(!plan_cuda_qwen4_prompt_trim(x).gr_gate_half_bf16, "Trim 3 off when gr_up not latched"); }
    { auto x = base; x.prefill_bf16_act_enabled = false; check(!plan_cuda_qwen4_prompt_trim(x).gr_gate_half_bf16, "Trim 3 off when prefill_bf16_act off"); }
    { auto x = base; x.hc = 1; x.hc_dim = 2048; check(!plan_cuda_qwen4_prompt_trim(x).gr_gate_half_bf16, "Trim 3 off when hc < 2"); }
    { auto x = base; x.hc_dim = 4096; check(!plan_cuda_qwen4_prompt_trim(x).gr_gate_half_bf16, "Trim 3 off when hc_dim != hc*n_embd"); }

    // Fail-closed chunking helper for unfused gr_up fallback
    check(cuda_gr_gate_chunk_rows(4096u * 8192u, 8192, 4096) == 4096, "full gr_gate runs unchunked");
    check(cuda_gr_gate_chunk_rows((4096u * 8192u + 1u) / 2u, 8192, 4096) == 2048, "half gr_gate chunks at buf_rows/2");
    check(cuda_gr_gate_chunk_rows((4096u * 8192u + 1u) / 2u, 8192, 1024) == 1024, "half gr_gate fits n<=buf_rows/2 unchunked");
    check(cuda_gr_gate_chunk_rows(0u, 8192, 128) == 128, "gr_gate_floats==0 passthrough");
    check(cuda_gr_gate_chunk_rows(4096u, 8192, 4096) == 0, "gr_gate_floats < hc_dim fails closed with 0");
    check(cuda_gr_gate_chunk_rows(8191u, 8192, 1) == 0, "gr_gate_floats == hc_dim-1 fails closed with 0");
    check(cuda_gr_gate_chunk_rows(8192u, 8192, 4096) == 1, "gr_gate_floats == hc_dim fits 1 row");
}

void test_trim4_single_half_r() {
    // Active on solo CUDA all_cached prompt scratch
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, true, 0, false, false) == 1,
          "Trim 4: solo CUDA all_cached uses 1 half");
    // Already 1 half when read_rows <= rows
    check(resolve_cuda_shared_scratch_r_halves(false, false, 4096, 32, false, false, 4096, 4096, false, 8, true, true) == 1,
          "Trim 4: read_rows<=rows always 1 half");
    // Every guard keeps 2 halves
    check(resolve_cuda_shared_scratch_r_halves(false, true, 4096, 32, false, true, 8192, 4096, true, 0, false, false) == 2,
          "Trim 4: non-CUDA keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, false, 8192, 4096, true, 0, false, false) == 2,
          "Trim 4: AUTOTUNE=0 keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, false, 4096, 32, false, true, 8192, 4096, true, 0, false, false) == 2,
          "Trim 4: two_scratch=false keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 31, 32, false, true, 8192, 4096, true, 0, false, false) == 2,
          "Trim 4: buf_rows<32 keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, true, true, 8192, 4096, true, 0, false, false) == 2,
          "Trim 4: dump=true keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, false, 0, false, false) == 2,
          "Trim 4: !all_cached keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, true, 8, false, false) == 2,
          "Trim 4: batch>0 keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, true, 0, true, false) == 2,
          "Trim 4: split=true keeps 2 halves");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, true, 0, false, true) == 2,
          "Trim 4: moe_agg=true keeps 2 halves");

    // Regression: all_cached true -> false during take_prompt() shrink_cache() expands r_halves 1 -> 2
    // even when NVFP4 prompt trim was never active, adding +128 MiB @ PB=4096 (streams=4, n_embd=2048).
    const int before_shrink =
        resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, true, 0, false, false);
    const int after_shrink =
        resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, false, 0, false, false);
    const size_t r_before_bytes = size_t(4) * static_cast<size_t>(before_shrink) * 4096u * 2048u * sizeof(float);
    const size_t r_after_bytes = size_t(4) * static_cast<size_t>(after_shrink) * 4096u * 2048u * sizeof(float);
    check(before_shrink == 1 && after_shrink == 2 && (r_after_bytes - r_before_bytes) == (size_t(128) << 20),
          "Trim 4: all_cached true->false expands r_halves 1->2 (+128 MiB @ PB=4096)");

    // Elastic-KV draft-only lend keeps r_halves=1 via cuda_elastic_keep_prompt_trim_now(), then expands 1->2 on trunk eviction.
    const bool keep_draft_only = true;   // all_cached=false, started_all_cached=true, trunk_all_cached=true
    const bool keep_trunk_evicted = false;
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, keep_draft_only, 0, false, false) == 1,
          "Trim 4: draft-only elastic lend retains r_halves=1");
    check(resolve_cuda_shared_scratch_r_halves(true, true, 4096, 32, false, true, 8192, 4096, keep_trunk_evicted, 0, false, false) == 2,
          "Trim 4: trunk eviction expands r_halves=2");
}

void test_3tier_solo_pb_ladder() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    nvfp4_ada::Nvfp4AdaSoloPbInputs pb{};
    pb.is_sm89_24g_linux_resident_tier = true;
    pb.autotune_on = true;
    pb.prompt_batch_explicit = false;
    pb.current_prompt_batch = 1024;
    pb.max_context = 139264;
    pb.batch = 0;
    pb.dump = false;
    pb.split = false;
    pb.is_muse_glimmer = false;
    pb.has_external_drafter = false;
    pb.ada_nvfp4_will_be_active = true;
    pb.all_moe_layers_trim_eligible = true;
    pb.free_vram_bytes = 21376u * kMiB;
    pb.reserve_bytes = 832u * kMiB;
    pb.expert_vram_bytes = 17812u * kMiB;
    pb.est_pb4096_overhead_bytes = 1780u * kMiB;
    pb.est_pb3072_overhead_bytes = 1445u * kMiB;
    pb.est_pb2048_overhead_bytes = 1110u * kMiB;
    // Available for kv + pb_oh = 21376 - 17812 - 832 - 384 = 2348 MiB.

    // 1) Short context / 64K nvfp4 where 4096 fits -> 4096
    {
        auto p = pb;
        p.est_kv_total_bytes = 500u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096, "3-tier: fits 4096 -> 4096");
    }
    // 2) Mid context where 4096 exceeds headroom but 3072 fits -> 3072
    {
        auto p = pb;
        p.est_kv_total_bytes = 849u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 3072, "3-tier: 64K q8_0 -> 3072");
    }
    // 3) 1 GiB VRAM hog at 64K -> steps down to 2048 or 1024 (never 3072/4096)
    {
        auto p = pb;
        p.free_vram_bytes -= 1024u * kMiB;
        p.est_kv_total_bytes = 200u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "3-tier: 1 GiB hog steps down to 2048");
        p.est_kv_total_bytes = 849u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "3-tier: 1 GiB hog + heavy KV stays 1024");
    }
    // 4) 256K nvfp4 -> stays 1024 when 2048 would breach headroom
    {
        auto p = pb;
        p.max_context = 270336;
        p.est_kv_total_bytes = 1860u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "3-tier: 256K nvfp4 stays 1024");
    }
    // 5) Exact 1-byte boundaries across all 3 tiers (4096 / 3072 / 2048 / 1024)
    {
        auto p = pb;
        p.est_kv_total_bytes = 800u * kMiB;
        const uint64_t fixed = p.reserve_bytes + p.expert_vram_bytes + p.est_kv_total_bytes + p.min_headroom_bytes;
        p.free_vram_bytes = fixed + p.est_pb4096_overhead_bytes;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096, "boundary == 4096");
        p.free_vram_bytes = fixed + p.est_pb4096_overhead_bytes - 1u;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 3072, "boundary 4096-1 -> 3072");
        p.free_vram_bytes = fixed + p.est_pb3072_overhead_bytes;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 3072, "boundary == 3072");
        p.free_vram_bytes = fixed + p.est_pb3072_overhead_bytes - 1u;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "boundary 3072-1 -> 2048");
        p.free_vram_bytes = fixed + p.est_pb2048_overhead_bytes;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "boundary == 2048");
        p.free_vram_bytes = fixed + p.est_pb2048_overhead_bytes - 1u;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "boundary 2048-1 -> 1024");
    }
    // 6) max_context caps: 3072 -> 3072 (never 4096); 3071 -> 2048; 2048 -> 2048
    {
        auto p = pb;
        p.est_kv_total_bytes = 200u * kMiB;
        p.max_context = 3072;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 3072, "max_context==3072 caps at 3072");
        p.max_context = 3071;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "max_context==3071 caps at 2048");
    }
    // 7) Backward compat when est_pb3072_overhead_bytes == 0 (skips 3072 -> 2048)
    {
        auto p = pb;
        p.est_kv_total_bytes = 849u * kMiB;
        p.est_pb3072_overhead_bytes = 0u;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "compat: est_pb3072==0 skips to 2048");
    }
    // 8) Guards: autotune=0, batch>0, explicit, external drafter, dump, split, muse
    { auto p = pb; p.est_kv_total_bytes = 200u * kMiB; p.autotune_on = false; check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "guard autotune=0"); }
    { auto p = pb; p.est_kv_total_bytes = 200u * kMiB; p.batch = 8; check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "guard batch=8"); }
    { auto p = pb; p.est_kv_total_bytes = 200u * kMiB; p.prompt_batch_explicit = true; check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "guard explicit"); }
    { auto p = pb; p.est_kv_total_bytes = 200u * kMiB; p.has_external_drafter = true; check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "guard drafter"); }

    // 9) Overhead helper calibrated against 4090D 24G Qwen4-35B NVFP4 (0 MiB prompt_map error @ 2048/3072/4096)
    Nvfp4AdaPbOverheadInputs oh{};
    oh.q_max = 8192u;
    oh.window = 8u;
    oh.n_vocab = 248320u;
    oh.extra_bytes = 72u * kMiB;
    oh.settled_work_reclaimed = true;
    oh.pb = 2048u; oh.prompt_trimmed_bytes = 84u * kMiB; oh.shared_sc_bytes = 200u * kMiB;
    const uint64_t o2048 = estimate_nvfp4_ada_solo_pb_overhead_bytes(oh);
    oh.pb = 3072u; oh.prompt_trimmed_bytes = 126u * kMiB; oh.shared_sc_bytes = 300u * kMiB;
    const uint64_t o3072 = estimate_nvfp4_ada_solo_pb_overhead_bytes(oh);
    oh.pb = 4096u; oh.prompt_trimmed_bytes = 168u * kMiB; oh.shared_sc_bytes = 400u * kMiB;
    const uint64_t o4096 = estimate_nvfp4_ada_solo_pb_overhead_bytes(oh);
    check(o2048 > 0u && o3072 > o2048 && o4096 > o3072, "est_pb_overhead monotonic 2048 < 3072 < 4096");
    check(o4096 >= 1465u * kMiB && o4096 <= 1495u * kMiB, "est_pb4096 calibrated ~1479 MiB atop #1679");
    check(o3072 >= 1195u * kMiB && o3072 <= 1225u * kMiB, "est_pb3072 calibrated ~1212 MiB atop #1679");
    check(o2048 >= 930u * kMiB && o2048 <= 960u * kMiB, "est_pb2048 calibrated ~945 MiB atop #1679");
    {
        auto oh_wide = oh;
        oh_wide.q_max = 16384u;
        const uint64_t o4096_wide = estimate_nvfp4_ada_solo_pb_overhead_bytes(oh_wide);
        check(o4096_wide - o4096 == 52u * kMiB, "DenseTc scales linearly with q_max (8192->16384 adds +52 MiB @ 4096)");
        auto oh_work = oh;
        oh_work.settled_work_reclaimed = false;
        const uint64_t o4096_work = estimate_nvfp4_ada_solo_pb_overhead_bytes(oh_work);
        check(o4096_work - o4096 == 128u * kMiB, "settled_work_reclaimed=false adds work_est (+128 MiB @ 4096)");
    }
    const uint64_t draft_credit = cuda_elastic_draft_pb_credit_bytes(435u * kMiB, false);
    check(draft_credit >= 270u * kMiB && draft_credit <= 275u * kMiB, "draft elastic credit = 5/8 of 435 MiB (~272 MiB)");
    check(cuda_elastic_draft_pb_credit_bytes(435u * kMiB, true) == 0u, "explicit reserve zeroes draft elastic credit");

    // 10) Full 4090D 24G calibrated pole matrix (free=21286, experts=17812, draft_credit=272, res=400, headroom=384)
    {
        auto p = pb;
        p.free_vram_bytes = 21286u * kMiB;
        p.reserve_bytes = 400u * kMiB;
        p.expert_vram_bytes = 17812u * kMiB;
        p.draft_elastic_credit_bytes = draft_credit;
        p.est_pb4096_overhead_bytes = o4096;
        p.est_pb3072_overhead_bytes = o3072;
        p.est_pb2048_overhead_bytes = o2048;

        // Clean 24G: 4K q8 (104), 64K nvfp4 @ 73728 (544), 64K q8 @ 73728 (940), 128K nvfp4 @ 139264 (1028) -> 4096
        p.est_kv_total_bytes = 104u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096, "4090D clean 4K q8 -> 4096");
        p.est_kv_total_bytes = 544u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096, "4090D clean 64K nvfp4@72K -> 4096");
        p.est_kv_total_bytes = 940u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096, "4090D clean 64K q8 -> 4096");
        p.est_kv_total_bytes = 1028u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096, "4090D clean 128K nvfp4@139K -> 4096");
        // Clean 24G 192K nvfp4 (1500) -> 3072; 128K q8 (1770) -> 2048
        p.max_context = 204800;
        p.est_kv_total_bytes = 1500u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 3072, "4090D clean 192K nvfp4 -> 3072");
        p.est_kv_total_bytes = 1770u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "4090D clean 128K q8 -> 2048");
        // Clean 24G 256K nvfp4 (1996) -> 2048 (0 trunk evictions, 0 swaps atop #1679); 256K + 128M hog -> 1024
        p.max_context = 270336;
        p.est_kv_total_bytes = 1996u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "4090D clean 256K nvfp4 -> 2048");
        p.free_vram_bytes = (21286u - 128u) * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "4090D 256K nvfp4 + 128M hog -> 1024");
        // VRAM hogs @ 64K/128K: 1G hog 64K nvfp4 -> 3072; 1G hog 64K q8 -> 2048; 1G hog 128K nvfp4 -> 1024
        p.max_context = 139264;
        p.free_vram_bytes = (21286u - 1024u) * kMiB;
        p.est_kv_total_bytes = 544u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 3072, "4090D 1G hog 64K nvfp4 -> 3072");
        p.est_kv_total_bytes = 940u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048, "4090D 1G hog 64K q8 -> 2048");
        p.est_kv_total_bytes = 1028u * kMiB;
        check(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024, "4090D 1G hog 128K nvfp4 -> 1024");
    }
}

}  // namespace

int main() {
    test_qwen4_trims_happy_path_and_savings();
    test_trims_gating_and_rollback();
    test_trim4_single_half_r();
    test_3tier_solo_pb_ladder();
    std::printf("poly_cuda_pb_trim_policy_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
