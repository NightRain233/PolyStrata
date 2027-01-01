// src/poly/cuda_sm120_decode_opt_policy_test.cpp - Host-only unit tests for cuda_sm120_decode_opt_policy.hpp:
// strict env parsing, default-OFF invariant, override(int) hooks, STRATA_CUDA_AUTOTUNE=0 atomic rollback,
// and unconditional inline-false stubs on Metal / HIP / SYCL builds.
#include "cuda_hw_topo.hpp"
#include "cuda_sm120_decode_opt_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using strata::poly::cuda_draft_chain_graph_enabled;
using strata::poly::cuda_draft_chain_graph_override;
using strata::poly::cuda_low_cta_occ_enabled;
using strata::poly::cuda_low_cta_occ_override;
using strata::poly::cuda_moe_nvfp4_fused_aux_enabled;
using strata::poly::cuda_moe_nvfp4_fused_aux_override;
using strata::poly::cuda_qsa_topk_split_enabled;
using strata::poly::cuda_qsa_topk_split_override;
using strata::poly::cuda_sm120_opt_reset_env_cache_for_test;
using strata::poly::parse_cuda_sm120_opt_flag;
using strata::poly::parse_cuda_sm120_opt_tri;
using strata::poly::resolve_cuda_sm120_opt_flag;

namespace {

static_assert(!parse_cuda_sm120_opt_flag(nullptr));
static_assert(!parse_cuda_sm120_opt_flag(""));
static_assert(!parse_cuda_sm120_opt_flag("0"));
static_assert(!parse_cuda_sm120_opt_flag("false"));
static_assert(!parse_cuda_sm120_opt_flag("off"));
static_assert(!parse_cuda_sm120_opt_flag("no"));
static_assert(!parse_cuda_sm120_opt_flag("2"));
static_assert(!parse_cuda_sm120_opt_flag("1 "));
static_assert(!parse_cuda_sm120_opt_flag(" 1"));
static_assert(!parse_cuda_sm120_opt_flag("auto"));
static_assert(parse_cuda_sm120_opt_flag("1"));
static_assert(parse_cuda_sm120_opt_flag("true"));
static_assert(parse_cuda_sm120_opt_flag("TRUE"));
static_assert(parse_cuda_sm120_opt_flag("on"));
static_assert(parse_cuda_sm120_opt_flag("On"));
static_assert(parse_cuda_sm120_opt_flag("yes"));
static_assert(parse_cuda_sm120_opt_flag("YeS"));

static_assert(!resolve_cuda_sm120_opt_flag("1", false));
static_assert(!resolve_cuda_sm120_opt_flag("true", false));
static_assert(!resolve_cuda_sm120_opt_flag(nullptr, true));
static_assert(!resolve_cuda_sm120_opt_flag("0", true));
static_assert(resolve_cuda_sm120_opt_flag("1", true));
static_assert(resolve_cuda_sm120_opt_flag("ON", true));
static_assert(parse_cuda_sm120_opt_tri(nullptr) == -1);
static_assert(parse_cuda_sm120_opt_tri("") == -1);
static_assert(parse_cuda_sm120_opt_tri("0") == 0);
static_assert(parse_cuda_sm120_opt_tri("false") == 0);
static_assert(parse_cuda_sm120_opt_tri("1") == 1);
static_assert(parse_cuda_sm120_opt_tri("On") == 1);
static_assert(resolve_cuda_sm120_opt_flag(nullptr, true, true));
static_assert(resolve_cuda_sm120_opt_flag("", true, true));
static_assert(!resolve_cuda_sm120_opt_flag("0", true, true));
static_assert(!resolve_cuda_sm120_opt_flag("false", true, true));
static_assert(!resolve_cuda_sm120_opt_flag(nullptr, false, true));
static_assert(!resolve_cuda_sm120_opt_flag("1", false, true));
static_assert(resolve_cuda_sm120_opt_flag("1", true, false));

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "cuda_sm120_decode_opt_policy_test:%d: FAIL: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct EnvRestore {
    const char* name;
    bool had = false;
    std::string prev;
    explicit EnvRestore(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~EnvRestore() {
        if (had) set_env_var(name, prev.c_str());
        else set_env_var(name, nullptr);
    }
};

void test_switch(const char* env_name, bool (*enabled_fn)() noexcept, void (*override_fn)(int) noexcept) {
    EnvRestore restore(env_name);
    set_env_var(env_name, nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    override_fn(-1);

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    CHECK(!enabled_fn());
    set_env_var(env_name, "1");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!enabled_fn());
    override_fn(1);
    CHECK(!enabled_fn());
    override_fn(0);
    CHECK(!enabled_fn());
    override_fn(-1);
#else
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(1);
    CHECK(!enabled_fn());

    set_env_var(env_name, "0");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!enabled_fn());
    set_env_var(env_name, "1");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(enabled_fn());
    set_env_var(env_name, "TrUe");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(enabled_fn());
    set_env_var(env_name, "yes");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(enabled_fn());
    set_env_var(env_name, "on");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(enabled_fn());
    set_env_var(env_name, "2");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!enabled_fn());

    // Caching proof + live STRATA_CUDA_AUTOTUNE=0 atomic rollback on a cached flag:
    // 1) Cache "1", then mutate process env to "0" without resetting cache -> repeated read stays cached (true).
    set_env_var(env_name, "1");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(enabled_fn());
    set_env_var(env_name, "0");
    CHECK(enabled_fn());

    // 2) STRATA_CUDA_AUTOTUNE=0 MUST still disable the cached flag immediately without cache reset.
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
    CHECK(!enabled_fn());

    // Explicit test override(1)/override(0) works deterministically and -1 restores autotune rollback.
    override_fn(1);
    CHECK(enabled_fn());
    override_fn(0);
    CHECK(!enabled_fn());
    override_fn(-1);
    CHECK(!enabled_fn());

    // Restoring autotune=1 restores the cached value (still "1"); resetting cache picks up "0" -> false.
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(1);
    CHECK(enabled_fn());
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!enabled_fn());

    set_env_var(env_name, nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!enabled_fn());
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);
#endif
}

void test_tier_defaults_pinned() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    using namespace strata::poly::cuda_detail;
    constexpr uint64_t kGiB = uint64_t(1) << 30;

    EnvRestore r_faux("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX");
    EnvRestore r_lco("STRATA_POLY_CUDA_LOW_CTA_OCC");
    EnvRestore r_dcg("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH");
    EnvRestore r_qts("STRATA_POLY_CUDA_QSA_TOPK_SPLIT");
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", nullptr);
    set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", nullptr);
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", nullptr);
    set_env_var("STRATA_POLY_CUDA_QSA_TOPK_SPLIT", nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    cuda_moe_nvfp4_fused_aux_override(-1);
    cuda_low_cta_occ_override(-1);
    cuda_draft_chain_graph_override(-1);
    cuda_qsa_topk_split_override(-1);

    // Synthetic topologies (never dependent on build host GPU).
    CudaHwTopo t96{};
    t96.sm_major = 12;
    t96.sm_minor = 0;
    t96.sm_count = 188;
    t96.total_vram_bytes = 96 * kGiB;
    t96.host_ram_bytes = 128 * kGiB;

    CudaHwTopo t89{};
    t89.sm_major = 8;
    t89.sm_minor = 9;
    t89.sm_count = 128;
    t89.total_vram_bytes = 24 * kGiB;
    t89.host_ram_bytes = 64 * kGiB;

    CudaHwTopo tw8{};
    tw8.sm_major = 12;
    tw8.sm_minor = 0;
    tw8.sm_count = 26;
    tw8.total_vram_bytes = 8 * kGiB;
    tw8.host_ram_bytes = 32 * kGiB;
    tw8.is_windows = true;
    tw8.is_wddm = true;

    CudaHwTopo tgb10{};
    tgb10.sm_major = 12;
    tgb10.sm_minor = 1;
    tgb10.sm_count = 48;
    tgb10.total_vram_bytes = 128 * kGiB;
    tgb10.host_ram_bytes = 128 * kGiB;

    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;

    set_cuda_autotune_override_for_test(1);

    // 1. sm120-96g-linux: fused_aux and draft_chain_graph default ON; low_cta_occ and qsa_topk_split stay OFF.
    set_active_cuda_tier_defaults(cuda_tier_defaults(t96, ctx_res, true));
    CHECK(cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(!cuda_low_cta_occ_enabled());
    CHECK(cuda_draft_chain_graph_enabled());
    CHECK(!cuda_qsa_topk_split_enabled());

    // Explicit env=0 rolls back fused_aux and draft_chain_graph on sm120-96g-linux; explicit env=1 opts in low_cta_occ.
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", "0");
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", "0");
    set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", "1");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(!cuda_draft_chain_graph_enabled());
    CHECK(cuda_low_cta_occ_enabled());

    // STRATA_CUDA_AUTOTUNE=0 rolls back tier-default fused_aux, draft_chain_graph, and explicit opt-in low_cta_occ atomically.
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", nullptr);
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(cuda_draft_chain_graph_enabled());
    CHECK(cuda_low_cta_occ_enabled());
    set_cuda_autotune_override_for_test(0);
    CHECK(!cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(!cuda_draft_chain_graph_enabled());
    CHECK(!cuda_low_cta_occ_enabled());
    set_cuda_autotune_override_for_test(1);
    set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!cuda_low_cta_occ_enabled());

    // 2. sm121-gb10-128g-uma non-Muse: fused_aux and draft_chain_graph default ON; low_cta_occ and qsa_topk_split OFF.
    set_active_cuda_tier_defaults(cuda_tier_defaults(tgb10, ctx_res, true));
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", nullptr);
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", nullptr);
    set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(cuda_draft_chain_graph_enabled());
    CHECK(!cuda_low_cta_occ_enabled());
    CHECK(!cuda_qsa_topk_split_enabled());
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", "0");
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", "0");
    cuda_sm120_opt_reset_env_cache_for_test();
    CHECK(!cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(!cuda_draft_chain_graph_enabled());
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", nullptr);
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    set_cuda_autotune_override_for_test(0);
    CHECK(!cuda_moe_nvfp4_fused_aux_enabled());
    CHECK(!cuda_draft_chain_graph_enabled());
    set_cuda_autotune_override_for_test(1);

    // 3. Other tiers (sm89-24g, sm120-8g-wddm, sm121-gb10 Muse & dump): default OFF when env unset, opt-in via env=1.
    CudaTierContext ctx_muse = ctx_res;
    ctx_muse.is_muse_glimmer = true;
    CudaTierContext ctx_dump = ctx_res;
    ctx_dump.dump = true;
    const CudaTierDefaults others[] = {
        cuda_tier_defaults(t89, ctx_res, true),
        cuda_tier_defaults(tw8, ctx_part, true),
        cuda_tier_defaults(tgb10, ctx_muse, true),
        cuda_tier_defaults(tgb10, ctx_dump, true),
    };
    for (const auto& d : others) {
        set_active_cuda_tier_defaults(d);
        set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", nullptr);
        set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", nullptr);
        set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", nullptr);
        cuda_sm120_opt_reset_env_cache_for_test();
        CHECK(!cuda_moe_nvfp4_fused_aux_enabled());
        CHECK(!cuda_draft_chain_graph_enabled());
        CHECK(!cuda_low_cta_occ_enabled());

        set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", "1");
        set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", "1");
        set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", "1");
        cuda_sm120_opt_reset_env_cache_for_test();
        CHECK(cuda_moe_nvfp4_fused_aux_enabled());
        CHECK(cuda_draft_chain_graph_enabled());
        CHECK(cuda_low_cta_occ_enabled());
    }

    reset_active_cuda_tier_defaults();
    set_env_var("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", nullptr);
    set_env_var("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", nullptr);
    set_env_var("STRATA_POLY_CUDA_LOW_CTA_OCC", nullptr);
    cuda_sm120_opt_reset_env_cache_for_test();
    set_cuda_autotune_override_for_test(-1);
#endif
}

}  // namespace

int main() {
    test_switch("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH", cuda_draft_chain_graph_enabled,
                cuda_draft_chain_graph_override);
    test_switch("STRATA_POLY_CUDA_QSA_TOPK_SPLIT", cuda_qsa_topk_split_enabled,
                cuda_qsa_topk_split_override);
    test_switch("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX", cuda_moe_nvfp4_fused_aux_enabled,
                cuda_moe_nvfp4_fused_aux_override);
    test_switch("STRATA_POLY_CUDA_LOW_CTA_OCC", cuda_low_cta_occ_enabled,
                cuda_low_cta_occ_override);
    test_tier_defaults_pinned();

    if (g_failed != 0) {
        std::fprintf(stderr, "cuda_sm120_decode_opt_policy_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("cuda_sm120_decode_opt_policy_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
