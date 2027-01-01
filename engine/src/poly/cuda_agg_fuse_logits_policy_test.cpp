// src/poly/cuda_agg_fuse_logits_policy_test.cpp - Host unit tests for pure C++17
// cuda_agg_fuse_logits_policy.hpp predicates across all backend macro configurations.
#include "cuda_agg_fuse_logits_policy.hpp"
#include "cuda_hw_topo.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_backend_macro_gate() {
    using strata::poly::kCudaAggFuseLastLogitsBackend;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    static_assert(kCudaAggFuseLastLogitsBackend, "CUDA host build must enable backend gate");
    check(kCudaAggFuseLastLogitsBackend, "kCudaAggFuseLastLogitsBackend == true on CUDA");
#else
    static_assert(!kCudaAggFuseLastLogitsBackend, "Metal/HIP/SYCL builds must keep backend gate false");
    check(!kCudaAggFuseLastLogitsBackend, "kCudaAggFuseLastLogitsBackend == false on non-CUDA backend");
#endif
}

void test_can_read_with_logits_exhaustive() {
    using strata::poly::CudaAggFuseLogitsInputs;
    using strata::poly::cuda_agg_can_read_with_logits;
    using strata::poly::cuda_or_hip_can_read_with_logits;

    // Compile-time constexpr sanity checks.
    static_assert(cuda_agg_can_read_with_logits(/*next=*/false, /*split=*/false, /*dump=*/false, /*pass=*/false,
                                                /*block_pass=*/false, /*moe_tiles=*/true, /*cuda_agg_layers_ok=*/true,
                                                /*cuda_moe_agg_enabled=*/true, /*vmm=*/true, /*supports_moe_agg=*/true,
                                                /*all_cached=*/false, /*backend_cuda=*/true),
                  "CUDA partial-cache with all prerequisites -> true");
    static_assert(!cuda_agg_can_read_with_logits(/*next=*/false, /*split=*/false, /*dump=*/false, /*pass=*/false,
                                                 /*block_pass=*/false, /*moe_tiles=*/true, /*cuda_agg_layers_ok=*/true,
                                                 /*cuda_moe_agg_enabled=*/true, /*vmm=*/true, /*supports_moe_agg=*/true,
                                                 /*all_cached=*/false, /*backend_cuda=*/false),
                  "Non-CUDA backend -> always false");
    static_assert(!cuda_agg_can_read_with_logits(/*next=*/false, /*split=*/false, /*dump=*/false, /*pass=*/false,
                                                 /*block_pass=*/false, /*moe_tiles=*/true, /*cuda_agg_layers_ok=*/true,
                                                 /*cuda_moe_agg_enabled=*/true, /*vmm=*/true, /*supports_moe_agg=*/true,
                                                 /*all_cached=*/true, /*backend_cuda=*/true),
                  "all_cached=true -> cuda_agg predicate stays false");
    static_assert(!cuda_agg_can_read_with_logits(/*next=*/false, /*split=*/false, /*dump=*/false, /*pass=*/false,
                                                 /*block_pass=*/false, /*moe_tiles=*/true, /*cuda_agg_layers_ok=*/true,
                                                 /*cuda_moe_agg_enabled=*/false, /*vmm=*/true,
                                                 /*supports_moe_agg=*/true, /*all_cached=*/false,
                                                 /*backend_cuda=*/true),
                  "STRATA_CUDA_AUTOTUNE=0 (cuda_moe_agg_enabled=false) -> false");

    // Exhaustive 12-bit (4,096-state) truth table covering every input combination.
    int partial_true_cuda = 0;
    int partial_true_non_cuda = 0;
    for (int mask = 0; mask < (1 << 12); ++mask) {
        CudaAggFuseLogitsInputs in{};
        in.backend_cuda = (mask & (1 << 0)) != 0;
        in.next = (mask & (1 << 1)) != 0;
        in.split = (mask & (1 << 2)) != 0;
        in.dump = (mask & (1 << 3)) != 0;
        in.pass = (mask & (1 << 4)) != 0;
        in.block_pass = (mask & (1 << 5)) != 0;
        in.moe_tiles = (mask & (1 << 6)) != 0;
        in.cuda_agg_layers_ok = (mask & (1 << 7)) != 0;
        in.cuda_moe_agg_enabled = (mask & (1 << 8)) != 0;
        in.vmm = (mask & (1 << 9)) != 0;
        in.supports_moe_agg = (mask & (1 << 10)) != 0;
        in.all_cached = (mask & (1 << 11)) != 0;

        const bool expect_agg = in.backend_cuda && !in.next && !in.split && !in.dump && !in.pass && !in.block_pass &&
                                in.moe_tiles && in.cuda_agg_layers_ok && in.cuda_moe_agg_enabled && in.vmm &&
                                in.supports_moe_agg && !in.all_cached;
        const bool got_agg = cuda_agg_can_read_with_logits(in);
        check(got_agg == expect_agg, "cuda_agg_can_read_with_logits 4096-state truth table");

        // Combined Engine::can_read_with_logits() decision:
        // - all_cached=true stays byte-identical to `!next && !split`
        // - all_cached=false activates strictly on `expect_agg`
        const bool expect_combined = (!in.next && !in.split && in.all_cached) || expect_agg;
        const bool got_combined = cuda_or_hip_can_read_with_logits(in);
        check(got_combined == expect_combined, "cuda_or_hip_can_read_with_logits 4096-state truth table");

        if (!in.all_cached && got_combined) {
            if (in.backend_cuda) ++partial_true_cuda;
            else ++partial_true_non_cuda;
        }
    }
    check(partial_true_cuda == 1, "exactly 1 partial-cache CUDA state enables fused logits");
    check(partial_true_non_cuda == 0, "0 partial-cache non-CUDA (HIP/Metal/SYCL) states enable fused logits");

    // Exhaustive 5-bit (32-state) truth table for static cuda_agg_shape_ok architecture/activation predicates:
    // reads_by_layer, no_carry (carry_rows()==0), no_gelu (!gelu_), no_situ (situ_beta_<=0), has_moe_routing.
    static_assert(!cuda_agg_can_read_with_logits(false, false, false, false, false, true, true, true, true, true,
                                                 false, true, /*reads_by_layer=*/false, /*no_carry=*/false),
                  "Looped Qwen4 (reads_by_layer=false, carry_rows>0) must disable cuda_agg fused logits");
    static_assert(!cuda_agg_can_read_with_logits(false, false, false, false, false, true, true, true, true, true,
                                                 false, true, true, true, /*no_gelu=*/false),
                  "GELU MoE must disable cuda_agg fused logits");
    static_assert(!cuda_agg_can_read_with_logits(false, false, false, false, false, true, true, true, true, true,
                                                 false, true, true, true, true, /*no_situ=*/false),
                  "SiTU MoE must disable cuda_agg fused logits");
    static_assert(!cuda_agg_can_read_with_logits(false, false, false, false, false, true, true, true, true, true,
                                                 false, true, true, true, true, true, /*has_moe_routing=*/false),
                  "Missing MoE routing (n_used==0 || n_expert==0) must disable cuda_agg fused logits");
    int arch_true_count = 0;
    for (int mask = 0; mask < (1 << 5); ++mask) {
        CudaAggFuseLogitsInputs in{};
        in.backend_cuda = true;
        in.moe_tiles = true;
        in.cuda_agg_layers_ok = true;
        in.cuda_moe_agg_enabled = true;
        in.vmm = true;
        in.supports_moe_agg = true;
        in.all_cached = false;
        in.reads_by_layer = (mask & (1 << 0)) != 0;
        in.no_carry = (mask & (1 << 1)) != 0;
        in.no_gelu = (mask & (1 << 2)) != 0;
        in.no_situ = (mask & (1 << 3)) != 0;
        in.has_moe_routing = (mask & (1 << 4)) != 0;

        const bool expect = in.reads_by_layer && in.no_carry && in.no_gelu && in.no_situ && in.has_moe_routing;
        const bool got = cuda_agg_can_read_with_logits(in);
        check(got == expect, "cuda_agg_can_read_with_logits 5-bit architecture/activation truth table");
        check(cuda_or_hip_can_read_with_logits(in) == expect,
              "partial-cache cuda_or_hip_can_read_with_logits respects all 5 architecture/activation gates");
        if (got) ++arch_true_count;

        // Full-resident all_cached=true path stays untouched even when any of the 5 bits is false.
        in.all_cached = true;
        check(!cuda_agg_can_read_with_logits(in), "all_cached=true keeps cuda_agg predicate false for all arch bits");
        check(cuda_or_hip_can_read_with_logits(in), "all_cached=true preserves fast path regardless of arch bits");
    }
    check(arch_true_count == 1, "exactly 1 of 32 architecture/activation states enables partial-cache fused logits");
}

void test_read_dispatch_gates() {
    using strata::poly::cuda_agg_allows_want_last_logits;
    using strata::poly::cuda_agg_call_major_for_logits;

    // 1. cuda_agg_shape_ok gate for (want_last_logits, n_co, backend_cuda)
    for (bool backend_cuda : {false, true}) {
        for (bool want_last_logits : {false, true}) {
            for (int n_co : {0, 1, 2, 4}) {
                const bool expect = !want_last_logits || (backend_cuda && n_co == 0);
                check(cuda_agg_allows_want_last_logits(want_last_logits, n_co, backend_cuda) == expect,
                      "cuda_agg_allows_want_last_logits truth table");
            }
        }
    }
    // BCO concurrent prefill (n_co > 0) with want_last_logits=true is ALWAYS rejected.
    check(!cuda_agg_allows_want_last_logits(/*want_last_logits=*/true, /*n_co=*/1, /*backend_cuda=*/true),
          "BCO n_co=1 with want_last_logits=true rejected");
    check(!cuda_agg_allows_want_last_logits(/*want_last_logits=*/true, /*n_co=*/4, /*backend_cuda=*/true),
          "BCO n_co=4 with want_last_logits=true rejected");

    // 2. Call-major fallback gate: short prompts (n <= rows_ -> plan_ok=false), n==1, buffer-plan fail,
    //    or non-CUDA backend MUST route want_last_logits=true through call-major eval().
    for (bool backend_cuda : {false, true}) {
        for (bool want_last_logits : {false, true}) {
            for (bool plan_ok : {false, true}) {
                const bool expect_call_major = want_last_logits && !(backend_cuda && plan_ok);
                check(cuda_agg_call_major_for_logits(want_last_logits, plan_ok, backend_cuda) == expect_call_major,
                      "cuda_agg_call_major_for_logits truth table");
            }
        }
    }
    // Default backend overload respects compile-time kCudaAggFuseLastLogitsBackend.
    check(cuda_agg_allows_want_last_logits(true, 0) == strata::poly::kCudaAggFuseLastLogitsBackend,
          "default-backend cuda_agg_allows_want_last_logits(true, 0) matches backend macro");
    check(cuda_agg_call_major_for_logits(true, true) == !strata::poly::kCudaAggFuseLastLogitsBackend,
          "default-backend cuda_agg_call_major_for_logits(true, true) matches backend macro");
}

void test_emit_single_shot_invariants() {
    using strata::poly::cuda_agg_should_emit_last_logits;

    // Simulate Case A (single-window & multi-window) and Case B (layer-outer),
    // with draft_=true (turns = 41) and draft_=false (turns = 40).
    for (bool backend_cuda : {false, true}) {
        for (bool want_last_logits : {false, true}) {
            for (int n_co : {0, 2}) {
                for (int turns : {40, 41}) {
                    for (int n_packs : {2, 5, 16}) {
                        int emits = 0;
                        int emit_k = -1;
                        int emit_p = -1;
                        for (int k = 0; k < turns; ++k) {
                            for (int p = 0; p < n_packs; ++p) {
                                if (cuda_agg_should_emit_last_logits(want_last_logits, n_co, k, turns, p, n_packs,
                                                                     backend_cuda)) {
                                    ++emits;
                                    emit_k = k;
                                    emit_p = p;
                                }
                            }
                        }
                        const bool should_fire = backend_cuda && want_last_logits && n_co == 0;
                        if (should_fire) {
                            check(emits == 1 && emit_k == turns - 1 && emit_p == n_packs - 1,
                                  "cuda_agg_should_emit_last_logits fires exactly once on final turn + final pack");
                        } else {
                            check(emits == 0, "cuda_agg_should_emit_last_logits never fires when disabled/BCO/non-CUDA");
                        }
                    }
                }
            }
        }
    }

    // Mid-read abort (stops before final turn) -> 0 emissions.
    {
        int emits = 0;
        const int turns = 41;
        const int n_packs = 8;
        for (int k = 0; k < turns - 1; ++k) {
            for (int p = 0; p < n_packs; ++p) {
                if (cuda_agg_should_emit_last_logits(true, 0, k, turns, p, n_packs, true)) ++emits;
            }
        }
        check(emits == 0, "mid-read abort before final turn produces 0 logit emissions");
    }

    // Degenerate bounds -> never fire.
    check(!cuda_agg_should_emit_last_logits(true, 0, -1, 0, 0, 1, true), "turns=0 -> false");
    check(!cuda_agg_should_emit_last_logits(true, 0, 0, 1, -1, 0, true), "n_packs=0 -> false");
    check(!cuda_agg_should_emit_last_logits(true, 0, 0, 1, 0, 1, false), "non-CUDA -> false");
}

void test_synthetic_cuda_hw_topo_tiers() {
    using strata::poly::CudaAggFuseLogitsInputs;
    using strata::poly::cuda_agg_can_read_with_logits;
    using strata::poly::cuda_or_hip_can_read_with_logits;
    using namespace strata::poly::cuda_detail;

    auto make_in = [](bool cuda_moe_agg, bool all_cached, bool dump = false, bool split = false) {
        CudaAggFuseLogitsInputs in{};
        in.backend_cuda = true;
        in.next = false;
        in.split = split;
        in.dump = dump;
        in.pass = false;
        in.block_pass = false;
        in.moe_tiles = true;
        in.cuda_agg_layers_ok = true;
        in.cuda_moe_agg_enabled = cuda_moe_agg;
        in.vmm = true;
        in.supports_moe_agg = true;
        in.all_cached = all_cached;
        return in;
    };

    // Synthetic Tier 1: Win11 16 GiB SM89 (RTX 4060 Ti 16G class) partial-cache
    {
        CudaHwTopo t{};
        t.sm_major = 8;
        t.sm_minor = 9;
        t.sm_count = 34;
        t.total_vram_bytes = uint64_t(16) << 30;
        t.host_ram_bytes = uint64_t(64) << 30;
        t.is_windows = true;
        t.is_wddm = true;
        CudaTierContext ctx{};
        ctx.all_cached = false;

        const CudaTierDefaults d_on = cuda_tier_defaults(t, ctx, /*autotune=*/true);
        const CudaTierDefaults d_off = cuda_tier_defaults(t, ctx, /*autotune=*/false);
        check(d_on.cuda_moe_agg, "synthetic 16G SM89 WDDM partial-cache enables cuda_moe_agg");
        check(!d_off.cuda_moe_agg, "STRATA_CUDA_AUTOTUNE=0 disables cuda_moe_agg on 16G SM89");
        check(cuda_agg_can_read_with_logits(make_in(d_on.cuda_moe_agg, false)),
              "16G SM89 partial-cache enables fused last logits");
        check(!cuda_agg_can_read_with_logits(make_in(d_off.cuda_moe_agg, false)),
              "16G SM89 STRATA_CUDA_AUTOTUNE=0 cleanly rolls back fused last logits");
        check(!cuda_agg_can_read_with_logits(make_in(d_on.cuda_moe_agg, false, /*dump=*/true)),
              "16G SM89 --dump disables fused last logits");
        check(!cuda_agg_can_read_with_logits(make_in(d_on.cuda_moe_agg, false, /*dump=*/false, /*split=*/true)),
              "16G SM89 --split disables fused last logits");
    }

    // Synthetic Tier 2: Win11 8 GiB SM120 (RTX 5060 8G WDDM class) partial-cache
    {
        CudaHwTopo t{};
        t.sm_major = 12;
        t.sm_minor = 0;
        t.sm_count = 30;
        t.total_vram_bytes = uint64_t(8) << 30;
        t.host_ram_bytes = uint64_t(32) << 30;
        t.is_windows = true;
        t.is_wddm = true;
        CudaTierContext ctx{};
        ctx.all_cached = false;

        const CudaTierDefaults d_on = cuda_tier_defaults(t, ctx, /*autotune=*/true);
        const CudaTierDefaults d_off = cuda_tier_defaults(t, ctx, /*autotune=*/false);
        check(d_on.cuda_moe_agg, "synthetic 8G SM120 WDDM partial-cache enables cuda_moe_agg");
        check(cuda_agg_can_read_with_logits(make_in(d_on.cuda_moe_agg, false)),
              "8G SM120 WDDM partial-cache enables fused last logits");
        check(!cuda_agg_can_read_with_logits(make_in(d_off.cuda_moe_agg, false)),
              "8G SM120 WDDM STRATA_CUDA_AUTOTUNE=0 cleanly rolls back fused last logits");
    }

    // Synthetic Tier 3: 24 GiB SM89 (RTX 4090 D 24G class) all_cached vs partial-cache
    {
        CudaHwTopo t{};
        t.sm_major = 8;
        t.sm_minor = 9;
        t.sm_count = 114;
        t.total_vram_bytes = uint64_t(24) << 30;
        t.host_ram_bytes = uint64_t(128) << 30;
        t.is_windows = false;
        t.is_wddm = false;

        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        const CudaTierDefaults d_part = cuda_tier_defaults(t, ctx_part, /*autotune=*/true);
        check(d_part.cuda_moe_agg, "synthetic 24G SM89 partial-cache enables cuda_moe_agg");
        check(cuda_agg_can_read_with_logits(make_in(d_part.cuda_moe_agg, false)),
              "24G SM89 partial-cache enables fused last logits");

        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        const CudaTierDefaults d_res = cuda_tier_defaults(t, ctx_res, /*autotune=*/true);
        check(!cuda_agg_can_read_with_logits(make_in(d_res.cuda_moe_agg, /*all_cached=*/true)),
              "24G SM89 all_cached keeps cuda_agg predicate false");
        check(cuda_or_hip_can_read_with_logits(make_in(d_res.cuda_moe_agg, /*all_cached=*/true)),
              "24G SM89 all_cached preserves existing all_cached fast path");
    }
}

}  // namespace

int main() {
    test_backend_macro_gate();
    test_can_read_with_logits_exhaustive();
    test_read_dispatch_gates();
    test_emit_single_shot_invariants();
    test_synthetic_cuda_hw_topo_tiers();
    std::printf("poly_cuda_agg_fuse_logits_policy_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
