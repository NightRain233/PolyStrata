// src/poly/cuda_hw_topo_test.cpp - Host-only unit tests for CudaHwTopo, strict hardware-tier
// whitelist predicates, CudaTierDefaults, lock-free active defaults storage, STRATA_CUDA_AUTOTUNE
// Phase 4c default-ON & rollback, cross-feature static prerequisite/mutual-exclusion guards, and
// policy-header env override precedence.
#include "bell_fast_policy.hpp"
#include "bulk_pin_mirror.hpp"
#include "canon_wkey.hpp"
#include "cuda_agg_defer_save.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_moe_agg.hpp"
#include "cuda_qsa_prefill_plan.hpp"
#include "cuda_qwen4_preload.hpp"
#include "cuda_sm120_solo_decode_policy.hpp"
#include "cuda_step_r64.hpp"
#include "cuda_vmm_inplace_resize.hpp"
#include "dense_tc.hpp"
#include "dense_tc_note_policy.hpp"
#include "draft_head_screen.hpp"
#include "gr_norm_q8_policy.hpp"
#include "gr_q8_pair_policy.hpp"
#include "hc_fp8_gr_opt_policy.hpp"
#include "host_ram_guard_policy.hpp"
#include "kv_compact_helper.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "mtp_draft_tier0.hpp"
#include "nvfp4_down_scatter_policy.hpp"
#include "prefill_slice.hpp"
#include "qsa_tree_shared_pfx.hpp"
#include "qwen4_hk_prefill.hpp"
#include "vram_physical.hpp"
#include "wide_mmvq.hpp"

#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#define TEST_CUDA_POLICY_ACTIVE 1
#else
#define TEST_CUDA_POLICY_ACTIVE 0
#endif

namespace {

using namespace strata::poly;
using namespace strata::poly::cuda_detail;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "cuda_hw_topo_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr uint64_t kGiB = uint64_t(1) << 30;
constexpr uint64_t kMiB = uint64_t(1) << 20;

void test_set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~ScopedEnv() {
        if (had) test_set_env(name.c_str(), prev.c_str());
        else test_set_env(name.c_str(), nullptr);
    }
};

bool defaults_equal(const CudaTierDefaults& a, const CudaTierDefaults& b) noexcept {
    return a.win_mirror_default == b.win_mirror_default &&
           a.win_read_ahead_default == b.win_read_ahead_default &&
           a.draft_cache_boost == b.draft_cache_boost &&
           a.bell_spin_backoff == b.bell_spin_backoff &&
           a.idx_pool_fp16 == b.idx_pool_fp16 &&
           a.idx_pool_fp16_tc == b.idx_pool_fp16_tc &&
           a.demote_reclaim == b.demote_reclaim &&
           a.vmm_big_pool == b.vmm_big_pool &&
           a.stage_rest_coalesce == b.stage_rest_coalesce &&
           a.nvfp4_swiglu_fuse == b.nvfp4_swiglu_fuse &&
           a.ple_global_prefetch == b.ple_global_prefetch &&
           a.qsa_pair_nvfp4 == b.qsa_pair_nvfp4 &&
           a.qsa_pair_q8 == b.qsa_pair_q8 &&
           a.stage_lend_decode == b.stage_lend_decode &&
           a.q8_tma_bk64 == b.q8_tma_bk64 &&
           a.nvfp4_fast == b.nvfp4_fast &&
           a.fast_topp == b.fast_topp &&
           a.pinned_row_ring_mib == b.pinned_row_ring_mib &&
           a.cuda_gr_planes_mma == b.cuda_gr_planes_mma &&
           a.q8p_wide_tc == b.q8p_wide_tc &&
           a.cuda_bf16_wide_gemv == b.cuda_bf16_wide_gemv &&
           a.cuda_moe_tiled == b.cuda_moe_tiled &&
           a.cuda_indirect_graph == b.cuda_indirect_graph &&
           a.lazy_kv_compact == b.lazy_kv_compact &&
           a.cuda_canon_wkey == b.cuda_canon_wkey &&
           a.wide_fast_n32 == b.wide_fast_n32 &&
           a.gpu_topk == b.gpu_topk &&
           a.bco_warm_resume == b.bco_warm_resume &&
           a.cuda_draft_graph == b.cuda_draft_graph &&
           a.cuda_step_r64 == b.cuda_step_r64 &&
           a.cuda_gpu_embed == b.cuda_gpu_embed &&
           a.cuda_bf16_tc_decode == b.cuda_bf16_tc_decode &&
           a.cuda_moe_agg == b.cuda_moe_agg &&
           a.cuda_agg_embed_bcast == b.cuda_agg_embed_bcast &&
           a.cuda_agg_async_return == b.cuda_agg_async_return &&
           a.cuda_agg_defer_save == b.cuda_agg_defer_save &&
           a.nvfp4_down_scatter == b.nvfp4_down_scatter &&
           a.bulk_pin_mirror == b.bulk_pin_mirror &&
           a.bell_prearm == b.bell_prearm &&
           a.draft_graph == b.draft_graph &&
           a.dense_q8_requant == b.dense_q8_requant &&
           a.cuda_gr_prefill_opt == b.cuda_gr_prefill_opt &&
           a.cpu_nvfp4_avx512 == b.cpu_nvfp4_avx512 &&
           a.host_ram_guard_opt == b.host_ram_guard_opt &&
           a.dense_tc_skip_output_note == b.dense_tc_skip_output_note &&
           a.gr_q8_down_inject_pair == b.gr_q8_down_inject_pair &&
           a.gr_norm_q8_fused == b.gr_norm_q8_fused &&
           a.hc_fp8_gr_opt == b.hc_fp8_gr_opt &&
           a.hc_fp8_up_tc == b.hc_fp8_up_tc &&
           a.cuda_kv_cow == b.cuda_kv_cow &&
           a.cuda_copy_seq_batch == b.cuda_copy_seq_batch &&
           a.mtp_bf16_to_q8 == b.mtp_bf16_to_q8 &&
           a.cuda_moe_hybrid_tc == b.cuda_moe_hybrid_tc &&
           a.coalesce_warm_unread == b.coalesce_warm_unread &&
           a.cuda_fuse_sh_gate_wide == b.cuda_fuse_sh_gate_wide &&
           a.wide_fast_n64 == b.wide_fast_n64 &&
           a.cuda_moe_iq3s_tc == b.cuda_moe_iq3s_tc &&
           a.cuda_qsa_topk_v2 == b.cuda_qsa_topk_v2 &&
           a.cuda_qsa_shared_pfx == b.cuda_qsa_shared_pfx &&
           a.cuda_draft_rows_graph == b.cuda_draft_rows_graph &&
           a.bco_cold_prefix_split == b.bco_cold_prefix_split &&
           a.cpu_iq3_fast_vbmi == b.cpu_iq3_fast_vbmi &&
           a.cuda_agg_async_stage == b.cuda_agg_async_stage &&
           a.qsa_gather_epoch_reuse == b.qsa_gather_epoch_reuse &&
           a.cuda_pinned_park == b.cuda_pinned_park &&
           a.win_low_ram_policy == b.win_low_ram_policy &&
           a.align_cache_every == b.align_cache_every &&
           a.nvfp4_gpu_group == b.nvfp4_gpu_group &&
           a.cuda_moe_kquant_tc == b.cuda_moe_kquant_tc &&
           a.win_read_cached_normal == b.win_read_cached_normal &&
           a.cuda_agg_async_overlap == b.cuda_agg_async_overlap &&
           a.cuda_vmm_inplace_resize == b.cuda_vmm_inplace_resize &&
           a.cuda_moe_nvfp4_fused_aux == b.cuda_moe_nvfp4_fused_aux &&
           a.solo_leviathan_dcut == b.solo_leviathan_dcut &&
           a.cuda_agg_bco == b.cuda_agg_bco &&
           a.bco_multi_wave == b.bco_multi_wave &&
           a.bulk_pin_hot_rank == b.bulk_pin_hot_rank &&
           a.direct_bulk_swap == b.direct_bulk_swap &&
           a.cuda_window_full_graph == b.cuda_window_full_graph &&
           a.cuda_shexp_side_overlap == b.cuda_shexp_side_overlap &&
           a.cuda_gdn_mid_chain == b.cuda_gdn_mid_chain &&
           a.prefill_q8_fuse == b.prefill_q8_fuse &&
           a.prefill_bf16_act == b.prefill_bf16_act &&
           a.nvfp4_scatter_strip == b.nvfp4_scatter_strip &&
           a.nvfp4_x2_sm120 == b.nvfp4_x2_sm120 &&
           a.q8_ws_tma_bk128 == b.q8_ws_tma_bk128 &&
           a.muse_kv_cow == b.muse_kv_cow &&
           a.muse_cascade_attn == b.muse_cascade_attn &&
           a.muse_pack_prefill == b.muse_pack_prefill &&
           a.muse_wide_fast == b.muse_wide_fast &&
           a.fast_head_norm_rope == b.fast_head_norm_rope &&
           a.df2_b16_fast == b.df2_b16_fast &&
           a.draft_screen == b.draft_screen &&
           a.df2_gpu_embed == b.df2_gpu_embed &&
           a.muse_nvfp4_d128 == b.muse_nvfp4_d128 &&
           a.nvfp4_keep_scratch == b.nvfp4_keep_scratch &&
           a.muse_df2_gpu_ring == b.muse_df2_gpu_ring &&
           a.df2_ctx_cublas == b.df2_ctx_cublas &&
           a.muse_dcut_low_slope == b.muse_dcut_low_slope &&
           a.muse_q8_decode_v2 == b.muse_q8_decode_v2 &&
           a.nvfp4_no_streamk == b.nvfp4_no_streamk &&
           a.wide_fast_n64_gt32 == b.wide_fast_n64_gt32 &&
           a.cuda_uma_drop == b.cuda_uma_drop &&
           a.dense_solo_full_piece == b.dense_solo_full_piece &&
           a.cuda_muse_batch_df2 == b.cuda_muse_batch_df2 &&
           a.muse_nvfp4_dense == b.muse_nvfp4_dense &&
           a.cuda_muse_batch_df2_nvfp4_only == b.cuda_muse_batch_df2_nvfp4_only &&
           a.cuda_bf16_tc_r128 == b.cuda_bf16_tc_r128 &&
           a.shared_hn_scratch == b.shared_hn_scratch &&
           a.cuda_q80_wide_tc == b.cuda_q80_wide_tc &&
           a.cuda_gdn_ro_wide == b.cuda_gdn_ro_wide &&
           a.cuda_draft_chain_graph == b.cuda_draft_chain_graph &&
           a.cuda_batch_mtp_wide == b.cuda_batch_mtp_wide &&
           a.batch_partial_gdn_ro == b.batch_partial_gdn_ro &&
           a.bulk_pin_cuda_agg_loan == b.bulk_pin_cuda_agg_loan &&
           a.cuda_cpasync_ca == b.cuda_cpasync_ca &&
           a.wide_q6k_cpasync == b.wide_q6k_cpasync &&
           a.cuda_moe_kquant_nt512 == b.cuda_moe_kquant_nt512 &&
           a.cuda_bmtp_r64 == b.cuda_bmtp_r64 &&
           a.cuda_bmtp_gdn_ro == b.cuda_bmtp_gdn_ro &&
           a.win_persistent_mirror == b.win_persistent_mirror &&
           a.q8_tma_bk64_narrow == b.q8_tma_bk64_narrow &&
           a.cuda_moe_nvfp4 == b.cuda_moe_nvfp4 &&
           a.pack_head_batch == b.pack_head_batch &&
           a.bco_fuse_first_step == b.bco_fuse_first_step &&
           a.cuda_bell_fast == b.cuda_bell_fast &&
           a.win_tiered_cold_cache == b.win_tiered_cold_cache &&
           a.coalesce_shared_prefix_bco_auto == b.coalesce_shared_prefix_bco_auto &&
           a.cuda_batch_hk_flat_prefill == b.cuda_batch_hk_flat_prefill &&
           a.cuda_qsa_decoupled_prefill == b.cuda_qsa_decoupled_prefill &&
           a.cuda_qsa_pair_nvfp4_f16pv == b.cuda_qsa_pair_nvfp4_f16pv &&
           a.cuda_batch_hk_seg == b.cuda_batch_hk_seg &&
           a.auto_ple_direct == b.auto_ple_direct &&
           a.wide_mmvq_cg_smemx == b.wide_mmvq_cg_smemx &&
           a.cuda_qsa_pair_q8_f16pv == b.cuda_qsa_pair_q8_f16pv &&
           a.df2_ctx_batch_tc == b.df2_ctx_batch_tc &&
           a.cuda_q8_ldsm_pipe == b.cuda_q8_ldsm_pipe &&
           a.cuda_qsa_bscores_f16acc == b.cuda_qsa_bscores_f16acc &&
           a.cuda_gr_up_mbarrier_overlap == b.cuda_gr_up_mbarrier_overlap &&
           a.cuda_qwen4_lazy_preload == b.cuda_qwen4_lazy_preload &&
           a.q8_ws_tma_layer_scratch == b.q8_ws_tma_layer_scratch &&
           a.cuda_f32_small_tf32 == b.cuda_f32_small_tf32 &&
           a.cuda_agg_bf16_r == b.cuda_agg_bf16_r &&
           a.cuda_q8_ldsm_pipe64 == b.cuda_q8_ldsm_pipe64 &&
           a.cuda_qsa_pair_nvfp4_mxf4qk == b.cuda_qsa_pair_nvfp4_mxf4qk &&
           a.cuda_qsa_score_bf16 == b.cuda_qsa_score_bf16 &&
           a.cuda_hk_regslab_ple_mlock == b.cuda_hk_regslab_ple_mlock &&
           a.cuda_moe_kquant_tc_ext == b.cuda_moe_kquant_tc_ext &&
           a.cuda_moe_iq2_tc == b.cuda_moe_iq2_tc &&
           a.cuda_moe_kquant_dn_strip == b.cuda_moe_kquant_dn_strip &&
           a.cuda_hybrid_cold == b.cuda_hybrid_cold &&
           a.cuda_batch_mtp_auto == b.cuda_batch_mtp_auto &&
           a.coalesce_wave_stabilize_auto == b.coalesce_wave_stabilize_auto &&
           a.cuda_ul_prefill_drain_decode == b.cuda_ul_prefill_drain_decode &&
           a.cuda_cow_pinned_ring == b.cuda_cow_pinned_ring &&
           a.cuda_compact_idx_save == b.cuda_compact_idx_save &&
           a.muse_cascade_wave_align == b.muse_cascade_wave_align &&
           a.muse_fdec_wave_k64 == b.muse_fdec_wave_k64 &&
           a.muse_fattn_mxf4qk == b.muse_fattn_mxf4qk &&
           a.muse_nvfp4_weight_cache == b.muse_nvfp4_weight_cache &&
           a.cuda_muse_co_df2_fair_share == b.cuda_muse_co_df2_fair_share &&
           a.cuda_agg_coread_borrow == b.cuda_agg_coread_borrow &&
           a.cuda_batch_hk_slab_pool == b.cuda_batch_hk_slab_pool &&
           a.cuda_hk_opt_prefill == b.cuda_hk_opt_prefill &&
           a.df2_screen_slice == b.df2_screen_slice &&
           a.cuda_agg_win_outer == b.cuda_agg_win_outer &&
           a.cuda_agg_ring_stage == b.cuda_agg_ring_stage &&
           a.cuda_agg_ring_stage_cap_mib == b.cuda_agg_ring_stage_cap_mib &&
           a.ple_win_stride == b.ple_win_stride &&
           a.partial_writing_chunk == b.partial_writing_chunk &&
           a.cuda_pinned_park_mib == b.cuda_pinned_park_mib &&
           a.win_pvm_stage == b.win_pvm_stage &&
           a.default_prompt_batch == b.default_prompt_batch &&
           a.default_solo_prompt_batch == b.default_solo_prompt_batch &&
           a.q8_prefill_grp == b.q8_prefill_grp &&
           a.mtp_draft_tier0_rows == b.mtp_draft_tier0_rows &&
           a.flash128_v2_mode == b.flash128_v2_mode &&
           a.nvfp4_prefill_mode == b.nvfp4_prefill_mode &&
           a.nvfp4_gu_tile_n == b.nvfp4_gu_tile_n &&
           a.nvfp4_min_rows == b.nvfp4_min_rows &&
           a.muse_prompt_batch == b.muse_prompt_batch &&
           a.cuda_muse_batch_df2_max_c == b.cuda_muse_batch_df2_max_c &&
           a.cuda_muse_batch_df2_max_r == b.cuda_muse_batch_df2_max_r &&
           a.cuda_batch_mtp_k_mode == b.cuda_batch_mtp_k_mode &&
           a.cuda_step_rmax == b.cuda_step_rmax &&
           a.vram_reserve_cap_mib == b.vram_reserve_cap_mib &&
           a.cuda_qsa_score_l2_cap_mib == b.cuda_qsa_score_l2_cap_mib &&
           a.cuda_batch_df2_wide_slots == b.cuda_batch_df2_wide_slots &&
           a.solo_dcut_min_slope == b.solo_dcut_min_slope &&
           a.cuda_agg_async_return_min_tokens == b.cuda_agg_async_return_min_tokens &&
           a.auto_ple_direct_min_mib == b.auto_ple_direct_min_mib &&
           a.cuda_ul_prefill_wave_slots == b.cuda_ul_prefill_wave_slots;
}

CudaHwTopo make_win8g_topo(uint64_t vram_bytes = 8 * kGiB, uint64_t host_ram_bytes = uint64_t(31.3 * double(kGiB)),
                           bool avx512_vnni = true) {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 0;
    t.sm_count = 26;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = true;
    t.is_wddm = true;
    t.cpu_has_avx512_vnni = avx512_vnni;
    t.cuda_runtime_ver = 13000;
    t.cuda_driver_ver = 13000;
    t.device_name = "NVIDIA GeForce RTX 5060 Laptop GPU";
    return t;
}

CudaHwTopo make_linux96g_topo(uint64_t vram_bytes = 96 * kGiB, uint64_t host_ram_bytes = 128 * kGiB) {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 0;
    t.sm_count = 188;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = false;
    t.is_wddm = false;
    t.cpu_has_avx512_vnni = true;
    t.cuda_runtime_ver = 13000;
    t.cuda_driver_ver = 13000;
    t.device_name = "NVIDIA RTX PRO 6000 Blackwell";
    return t;
}

CudaHwTopo make_sm89_24g_linux_topo(uint64_t vram_bytes = 24 * kGiB, uint64_t host_ram_bytes = 64 * kGiB) {
    CudaHwTopo t{};
    t.sm_major = 8;
    t.sm_minor = 9;
    t.sm_count = 128;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = false;
    t.is_wddm = false;
    t.cpu_has_avx512_vnni = true;
    t.cuda_runtime_ver = 12080;
    t.cuda_driver_ver = 12080;
    t.device_name = "NVIDIA GeForce RTX 4090";
    return t;
}

CudaHwTopo make_sm89_16g_wddm_topo(uint64_t vram_bytes = 16 * kGiB, uint64_t host_ram_bytes = 32 * kGiB) {
    CudaHwTopo t{};
    t.sm_major = 8;
    t.sm_minor = 9;
    t.sm_count = 34;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = true;
    t.is_wddm = true;
    t.cpu_has_avx512_vnni = false;
    t.cuda_runtime_ver = 12080;
    t.cuda_driver_ver = 12080;
    t.device_name = "NVIDIA GeForce RTX 4060 Ti";
    return t;
}

CudaHwTopo make_sm121_gb10_topo(uint64_t vram_bytes = 128 * kGiB, uint64_t host_ram_bytes = 128 * kGiB) {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 1;
    t.sm_count = 48;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = false;
    t.is_wddm = false;
    t.cpu_has_avx512_vnni = false;
    t.cuda_runtime_ver = 13000;
    t.cuda_driver_ver = 13000;
    t.device_name = "NVIDIA GB10";
    return t;
}

void test_parse_cuda_autotune_env() {
    // Phase 4c default_on = true when omitted or explicit true; false when default_on = false.
    CHECK(parse_cuda_autotune_env(nullptr));
    CHECK(parse_cuda_autotune_env(""));
    CHECK(parse_cuda_autotune_env(nullptr, true));
    CHECK(parse_cuda_autotune_env("", true));
    CHECK(!parse_cuda_autotune_env(nullptr, false));
    CHECK(!parse_cuda_autotune_env("", false));

    const char* truthy[] = {"1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes", "auto", "AUTO", "Auto"};
    for (const char* v : truthy) {
        CHECK(parse_cuda_autotune_env(v, false));
        CHECK(parse_cuda_autotune_env(v, true));
    }

    const char* falsy[] = {"0", "off", "OFF", "Off", "false", "FALSE", "False", "no", "NO", "No"};
    for (const char* v : falsy) {
        CHECK(!parse_cuda_autotune_env(v, false));
        CHECK(!parse_cuda_autotune_env(v, true));
    }

    const char* invalid[] = {"2", "-1", "maybe", "refresh", " 1", "1 ", "on1", "true1", "y", "n"};
    for (const char* v : invalid) {
        bool threw = false;
        try {
            (void) parse_cuda_autotune_env(v, true);
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "STRATA_CUDA_AUTOTUNE") != nullptr;
        }
        CHECK(threw);
    }
}

void test_parse_cuda_win8g_low_ram_env() {
    CHECK(!parse_cuda_win8g_low_ram_env(nullptr));
    CHECK(!parse_cuda_win8g_low_ram_env(""));
    CHECK(!parse_cuda_win8g_low_ram_env("   "));
    CHECK(!parse_cuda_win8g_low_ram_env("\t\r\n"));

    const char* truthy[] = {
        "1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes",
        " 1 ", "\tYes\n", " TRUE ", "  on\r\n",
    };
    for (const char* v : truthy) {
        CHECK(parse_cuda_win8g_low_ram_env(v));
    }

    const char* falsy[] = {
        "0", "off", "OFF", "Off", "false", "FALSE", "False", "no", "NO", "No",
        " 0 ", "\toff\r", " FALSE ", "  no\n",
    };
    for (const char* v : falsy) {
        CHECK(!parse_cuda_win8g_low_ram_env(v));
    }

    const char* invalid[] = {"auto", "AUTO", " auto ", "2", "-1", "maybe", "on1", "true1", "y", "n", " 2 "};
    for (const char* v : invalid) {
        bool threw = false;
        try {
            (void) parse_cuda_win8g_low_ram_env(v);
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "STRATA_CUDA_WIN8G_LOW_RAM") != nullptr;
        }
        CHECK(threw);
    }
}

void test_parse_optional_bool_str() {
    CHECK(parse_optional_bool_str(nullptr) == -1);
    CHECK(parse_optional_bool_str("") == -1);

    const char* truthy[] = {"1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes"};
    for (const char* v : truthy) CHECK(parse_optional_bool_str(v) == 1);

    const char* falsy[] = {"0", "off", "OFF", "false", "FALSE", "no", "NO", "2", "auto", "invalid", " 1"};
    for (const char* v : falsy) CHECK(parse_optional_bool_str(v) == 0);
}

void test_tier_whitelist_matrix() {
    const CudaTierDefaults baseline{};

    // 1. Verified sm120-8g-wddm-32g (partial cache, non-split)
    {
        const CudaHwTopo topo = make_win8g_topo(8 * kGiB, uint64_t(31.3 * double(kGiB)), /*avx512_vnni=*/true);
        CudaTierContext ctx{};
        ctx.all_cached = false;
        ctx.split = false;
        ctx.ple_direct = false;
        ctx.hc_fp8 = false;
        ctx.batch = 0;
        ctx.kv_block_cache = false;

        CHECK(is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
        CHECK(is_cuda_sm120_8g_wddm_early(topo, false, true));
        CHECK(!is_cuda_sm120_8g_wddm_early(topo, false, false));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm120-8g-wddm-32g") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        // Existing 16 Win8G fields
        CHECK(d.win_mirror_default == 0);
        CHECK(d.win_read_ahead_default == 0);
        CHECK(d.draft_cache_boost == 2.0f);
        CHECK(d.bell_spin_backoff);
        CHECK(d.idx_pool_fp16);
        CHECK(d.idx_pool_fp16_tc);  // ALWAYS coupled with idx_pool_fp16
        CHECK(d.demote_reclaim);
        CHECK(d.vmm_big_pool);
        CHECK(d.stage_rest_coalesce);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(!d.ple_global_prefetch);  // Gated on ctx.ple_direct
        CHECK(d.qsa_pair_nvfp4);
        CHECK(d.qsa_pair_q8);
        CHECK(d.stage_lend_decode);
        CHECK(d.q8_tma_bk64);
        CHECK(d.nvfp4_fast);
        CHECK(d.fast_topp);
        // Phase 4b/4c Win8G Bucket A fields
        CHECK(d.cuda_moe_agg);
        CHECK(d.cuda_agg_win_outer == 32768);
        CHECK(d.cuda_agg_bf16_r);
        CHECK(d.cuda_agg_ring_stage == 3);
        CHECK(d.cuda_agg_ring_stage_cap_mib == 192);
        CHECK(d.cuda_agg_embed_bcast);
        CHECK(!d.cuda_agg_async_return);  // Sync loan return on sm120-8g-wddm-32g avoids R1 DDR5 contention & follow() freeze.
        CHECK(d.cuda_agg_defer_save);
        CHECK(d.nvfp4_down_scatter);
        CHECK(d.bulk_pin_mirror);
        CHECK(d.bulk_pin_hot_rank);
        CHECK(d.direct_bulk_swap);
        CHECK(d.win_persistent_mirror);
        CHECK(d.win_tiered_cold_cache);
        CHECK(d.cuda_bell_fast);
        CHECK(d.bell_prearm);
        CHECK(d.draft_graph);
        CHECK(d.dense_q8_requant);
        CHECK(d.cuda_gr_prefill_opt);
        CHECK(d.cpu_nvfp4_avx512);
        CHECK(d.cpu_iq3_fast_vbmi);
        CHECK(d.cuda_agg_async_stage);
        CHECK(d.qsa_gather_epoch_reuse);
        CHECK(d.host_ram_guard_opt);
        CHECK(d.dense_tc_skip_output_note);
        CHECK(d.gr_q8_down_inject_pair);
        CHECK(d.gr_norm_q8_fused);
        CHECK(d.cuda_moe_iq3s_tc);
        CHECK(d.cuda_moe_kquant_tc);
        CHECK(d.cuda_moe_iq2_tc);
        CHECK(!d.hc_fp8_gr_opt);          // Gated on ctx.hc_fp8
        CHECK(!d.hc_fp8_up_tc);           // Gated on ctx.hc_fp8
        CHECK(d.ple_win_stride == 0);     // Gated on ctx.ple_direct
        CHECK(!d.auto_ple_direct);        // Gated on ctx.ple_direct
        CHECK(d.auto_ple_direct_min_mib == 0);  // Gated on ctx.ple_direct
        CHECK(d.partial_writing_chunk == 0);  // Gated on ctx.batch >= 2 && ctx.kv_block_cache
        CHECK(d.lazy_kv_compact);
        CHECK(d.cuda_canon_wkey);
        // Harvested sm120-8g-wddm-32g-only SM80+ and Cold-R1 switches (strictly OFF on 16G and unmeasured tiers):
        CHECK(d.cuda_gr_planes_mma);
        CHECK(d.wide_fast_n32);
        CHECK(d.cuda_draft_graph);
        CHECK(d.gpu_topk);
        CHECK(d.win_read_cached_normal);
        CHECK(d.cuda_agg_async_overlap);
        CHECK(d.cuda_vmm_inplace_resize);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.cuda_agg_bco);
        CHECK(d.bco_multi_wave);
        CHECK(d.mtp_draft_tier0_rows == 40960);
        CHECK(d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d.cuda_qsa_pair_q8_f16pv);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_qwen4_lazy_preload);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.q8_ws_tma_layer_scratch);
        CHECK(!d.q8_ws_tma_bk128);
        CHECK(d.cuda_f32_small_tf32);
        CHECK(d.cuda_moe_kquant_tc_ext);
        // Tri-state env resolution on sm120-8g-wddm-32g: unset -> ON, explicit =0 -> OFF, =1 -> ON.
        CHECK(resolve_cuda_vmm_inplace_resize(nullptr, d.cuda_vmm_inplace_resize));
        CHECK(!resolve_cuda_vmm_inplace_resize("0", d.cuda_vmm_inplace_resize));
        CHECK(resolve_cuda_vmm_inplace_resize("1", d.cuda_vmm_inplace_resize));

        // Hard anti-traps / non-Win8G fields (and 16G-only fields) must remain strictly OFF on Win8G 32G.
        CHECK(d.win_pvm_stage == 0);
        CHECK(!d.win_low_ram_policy);
        CHECK(d.pinned_row_ring_mib == 0);
        CHECK(!d.q8p_wide_tc);
        CHECK(!d.cuda_bf16_wide_gemv);
        CHECK(!d.cuda_moe_tiled);
        CHECK(!d.cuda_indirect_graph);
        CHECK(!d.bco_warm_resume);
        CHECK(!d.coalesce_warm_unread);
        CHECK(!d.cuda_step_r64);
        CHECK(!d.cuda_gpu_embed);
        CHECK(!d.cuda_bf16_tc_decode);
        CHECK(!d.prefill_q8_fuse);
        CHECK(!d.prefill_bf16_act);
        CHECK(!d.cuda_qsa_topk_v2);
        CHECK(!d.cuda_qsa_shared_pfx);
        CHECK(!d.cuda_draft_rows_graph);
        CHECK(!d.cuda_pinned_park);
        CHECK(d.cuda_pinned_park_mib == 0);
        CHECK(!d.align_cache_every);
        CHECK(!d.nvfp4_gpu_group);
        CHECK(d.default_prompt_batch == 0);

        // Dynamic context gates: cpu_has_avx512_vnni, hc_fp8, ple_direct, batch+kv_block_cache.
        const CudaHwTopo topo_no_vnni = make_win8g_topo(8 * kGiB, uint64_t(31.3 * double(kGiB)), /*avx512_vnni=*/false);
        const CudaTierDefaults d_no_vnni = cuda_tier_defaults(topo_no_vnni, ctx, true);
        CHECK(!d_no_vnni.cpu_nvfp4_avx512);
        CHECK(!d_no_vnni.cpu_iq3_fast_vbmi);
        CHECK(d_no_vnni.cuda_agg_async_stage);
        CHECK(d_no_vnni.qsa_gather_epoch_reuse);
        CHECK(d_no_vnni.win_read_cached_normal);
        CHECK(d_no_vnni.cuda_agg_async_overlap);
        CHECK(d_no_vnni.cuda_vmm_inplace_resize);
        CHECK(d_no_vnni.bco_cold_prefix_split);
        CHECK(d_no_vnni.cuda_agg_bco);
        CHECK(d_no_vnni.bco_multi_wave);
        CHECK(d_no_vnni.bulk_pin_hot_rank);
        CHECK(d_no_vnni.direct_bulk_swap);
        CHECK(d_no_vnni.win_persistent_mirror);
        CHECK(d_no_vnni.win_tiered_cold_cache);
        CHECK(d_no_vnni.cuda_bell_fast);
        CHECK(!d_no_vnni.cuda_agg_async_return);
        CHECK(d_no_vnni.mtp_draft_tier0_rows == 40960);
        CHECK(d_no_vnni.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d_no_vnni.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d_no_vnni.cuda_qsa_pair_q8_f16pv);
        CHECK(d_no_vnni.cuda_qsa_decoupled_prefill);
        CHECK(d_no_vnni.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(d_no_vnni.cuda_qsa_bscores_f16acc);
        CHECK(d_no_vnni.cuda_qsa_score_bf16);
        CHECK(d_no_vnni.cuda_qwen4_lazy_preload);
        CHECK(d_no_vnni.wide_mmvq_cg_smemx);
        CHECK(d_no_vnni.q8_ws_tma_layer_scratch);
        CHECK(d_no_vnni.cuda_f32_small_tf32);
        CHECK(d_no_vnni.cuda_moe_kquant_tc_ext);
        CHECK(d_no_vnni.cuda_moe_iq2_tc);
        CHECK(d_no_vnni.cuda_agg_bf16_r);
        CHECK(count_active_cuda_tier_features(d) == 69);
        CHECK(count_active_cuda_tier_features(d_no_vnni) == 67);

        CudaTierContext ctx_hc = ctx;
        ctx_hc.hc_fp8 = true;
        const CudaTierDefaults d_hc = cuda_tier_defaults(topo, ctx_hc, true);
        CHECK(d_hc.cuda_moe_iq2_tc);
        CHECK(!d_hc.cuda_agg_bf16_r);
        CHECK(d_hc.cuda_moe_kquant_tc_ext);
        CHECK(d_hc.cuda_agg_win_outer == 18432);
        CHECK(d_hc.cuda_qsa_pair_nvfp4_mxf4qk && d_hc.cuda_qsa_pair_q8_f16pv &&
              d_hc.cuda_qsa_decoupled_prefill && d_hc.cuda_qsa_score_l2_cap_mib == 24 &&
              d_hc.cuda_qsa_bscores_f16acc && d_hc.cuda_qsa_score_bf16 &&
              d_hc.cuda_qwen4_lazy_preload && d_hc.wide_mmvq_cg_smemx);
        CHECK(count_active_cuda_tier_features(d_hc) == 70);

        // dump=true, is_muse_glimmer=true, and hc_fp8=true keep cuda_agg_bf16_r strictly OFF and cuda_agg_win_outer == 18432 on sm120-8g-wddm-32g;
        // dump=true and is_muse_glimmer=true also keep all Wave-4 QSA/prefill/decode switches, cuda_moe_kquant_tc_ext, and cuda_moe_iq2_tc strictly OFF.
        {
            CudaTierContext ctx_dump = ctx;
            ctx_dump.dump = true;
            const CudaTierDefaults d_dump = cuda_tier_defaults(topo, ctx_dump, true);
            CHECK(!d_dump.cuda_qsa_pair_nvfp4_f16pv);
            CHECK(!d_dump.cuda_qsa_pair_nvfp4_mxf4qk);
            CHECK(!d_dump.cuda_qsa_pair_q8_f16pv);
            CHECK(!d_dump.cuda_qsa_decoupled_prefill);
            CHECK(d_dump.cuda_qsa_score_l2_cap_mib == 0);
            CHECK(!d_dump.cuda_qsa_bscores_f16acc);
            CHECK(!d_dump.cuda_qsa_score_bf16);
            CHECK(!d_dump.cuda_qwen4_lazy_preload);
            CHECK(!d_dump.wide_mmvq_cg_smemx);
            CHECK(!d_dump.q8_ws_tma_layer_scratch);
            CHECK(!d_dump.cuda_f32_small_tf32);
            CHECK(!d_dump.cuda_moe_kquant_tc_ext);
            CHECK(!d_dump.cuda_moe_iq2_tc);
            CHECK(!d_dump.cuda_agg_bf16_r);
            CHECK(d_dump.cuda_agg_win_outer == 18432);
            CHECK(count_active_cuda_tier_features(d_dump) == 55);

            CudaTierContext ctx_muse = ctx;
            ctx_muse.is_muse_glimmer = true;
            const CudaTierDefaults d_muse = cuda_tier_defaults(topo, ctx_muse, true);
            CHECK(!d_muse.cuda_qsa_pair_nvfp4_f16pv);
            CHECK(!d_muse.cuda_qsa_pair_nvfp4_mxf4qk);
            CHECK(!d_muse.cuda_qsa_pair_q8_f16pv);
            CHECK(!d_muse.cuda_qsa_decoupled_prefill);
            CHECK(d_muse.cuda_qsa_score_l2_cap_mib == 0);
            CHECK(!d_muse.cuda_qsa_bscores_f16acc);
            CHECK(!d_muse.cuda_qsa_score_bf16);
            CHECK(!d_muse.cuda_qwen4_lazy_preload);
            CHECK(!d_muse.wide_mmvq_cg_smemx);
            CHECK(!d_muse.q8_ws_tma_layer_scratch);
            CHECK(!d_muse.cuda_f32_small_tf32);
            CHECK(!d_muse.cuda_moe_kquant_tc_ext);
            CHECK(!d_muse.cuda_moe_iq2_tc);
            CHECK(!d_muse.cuda_agg_bf16_r);
            CHECK(d_muse.cuda_agg_win_outer == 18432);
            CHECK(count_active_cuda_tier_features(d_muse) == 55);
        }

        CudaTierContext ctx_full = ctx;
        ctx_full.ple_direct = true;
        ctx_full.hc_fp8 = true;
        ctx_full.batch = 2;
        ctx_full.kv_block_cache = true;
        const CudaTierDefaults df = cuda_tier_defaults(topo, ctx_full, true);
        CHECK(df.auto_ple_direct);
        CHECK(df.auto_ple_direct_min_mib == 8192);
        CHECK(df.ple_global_prefetch);
        CHECK(df.ple_win_stride == -1);
        CHECK(df.hc_fp8_gr_opt);
        CHECK(df.hc_fp8_up_tc);
        CHECK(df.partial_writing_chunk == 4096);

        // Partial batch/kv_block_cache combinations must keep partial_writing_chunk == 0.
        CudaTierContext ctx_b1 = ctx_full;
        ctx_b1.batch = 1;
        CHECK(cuda_tier_defaults(topo, ctx_b1, true).partial_writing_chunk == 0);
        CudaTierContext ctx_nokv = ctx_full;
        ctx_nokv.kv_block_cache = false;
        CHECK(cuda_tier_defaults(topo, ctx_nokv, true).partial_writing_chunk == 0);

        // autotune = false forces "off" and exact baseline.
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx_full, false), "off") == 0);
        const CudaTierDefaults d_off = cuda_tier_defaults(topo, ctx_full, false);
        CHECK(!d_off.bulk_pin_hot_rank && !d_off.direct_bulk_swap && !d_off.cuda_agg_async_return &&
              !d_off.win_persistent_mirror && !d_off.win_tiered_cold_cache && !d_off.cuda_bell_fast &&
              !d_off.cuda_qsa_pair_nvfp4_f16pv && !d_off.cuda_qsa_pair_nvfp4_mxf4qk &&
              !d_off.cuda_qsa_pair_q8_f16pv && d_off.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_off.cuda_qsa_decoupled_prefill && !d_off.cuda_qsa_bscores_f16acc && !d_off.cuda_qsa_score_bf16 &&
              !d_off.cuda_qwen4_lazy_preload && !d_off.wide_mmvq_cg_smemx && !d_off.q8_ws_tma_layer_scratch &&
              !d_off.cuda_f32_small_tf32 && !d_off.cuda_moe_kquant_tc_ext && !d_off.cuda_moe_iq2_tc &&
              !d_off.cuda_agg_bf16_r && !d_off.auto_ple_direct && d_off.auto_ple_direct_min_mib == 0);
        CHECK(defaults_equal(d_off, baseline));

        // Early defaults on sm120-8g-wddm: active only when partial_cache_expected == true
        // and restricted strictly to pre-fill_expert_cache() fields.
        const CudaTierDefaults de = cuda_tier_defaults_early(topo, false, true, true);
        CHECK(de.win_mirror_default == 0);
        CHECK(de.win_read_ahead_default == 0);
        CHECK(de.draft_cache_boost == 2.0f);
        CHECK(de.idx_pool_fp16 && de.idx_pool_fp16_tc);
        CHECK(de.vmm_big_pool);
        CHECK(de.demote_reclaim);
        CHECK(de.stage_lend_decode);
        CHECK(de.auto_ple_direct);
        CHECK(de.auto_ple_direct_min_mib == 8192);
        CHECK(de.ple_global_prefetch);
        CHECK(de.nvfp4_fast);
        CHECK(de.dense_tc_skip_output_note);
        CHECK(de.gr_norm_q8_fused);
        CHECK(de.hc_fp8_gr_opt);
        CHECK(count_active_cuda_tier_features(de) == 14);
        // Post-cache fields pruned from early defaults must stay OFF/0 until settled defaults publish.
        CHECK(!de.host_ram_guard_opt);
        CHECK(!de.qsa_pair_q8);
        CHECK(!de.cuda_moe_iq3s_tc);
        CHECK(!de.cuda_moe_kquant_tc);
        CHECK(!de.cuda_moe_iq2_tc);
        CHECK(!de.cpu_iq3_fast_vbmi);
        CHECK(!de.cuda_agg_async_stage);
        CHECK(!de.qsa_gather_epoch_reuse);
        CHECK(!de.win_read_cached_normal);
        CHECK(!de.cuda_agg_async_overlap);
        CHECK(!de.cuda_vmm_inplace_resize);
        CHECK(!de.draft_graph);
        CHECK(!de.bell_prearm);
        CHECK(!de.cuda_moe_agg);
        CHECK(de.cuda_agg_win_outer == 0);
        CHECK(de.cuda_agg_ring_stage == 0);
        CHECK(de.cuda_agg_ring_stage_cap_mib == 0);
        CHECK(!de.cuda_agg_embed_bcast);
        CHECK(!de.cuda_agg_async_return);
        CHECK(!de.cuda_agg_defer_save);
        CHECK(!de.bulk_pin_hot_rank);
        CHECK(!de.direct_bulk_swap);
        CHECK(!de.win_persistent_mirror);
        CHECK(!de.win_tiered_cold_cache);
        CHECK(!de.cuda_bell_fast);
        CHECK(!de.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(!de.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(!de.cuda_qsa_pair_q8_f16pv);
        CHECK(!de.cuda_qsa_decoupled_prefill);
        CHECK(de.cuda_qsa_score_l2_cap_mib == 0);
        CHECK(!de.cuda_qsa_bscores_f16acc);
        CHECK(!de.cuda_qsa_score_bf16);
        CHECK(!de.cuda_qwen4_lazy_preload);
        CHECK(!de.wide_mmvq_cg_smemx);
        CHECK(!de.q8_ws_tma_layer_scratch);
        CHECK(!de.cuda_f32_small_tf32);
        CHECK(!de.cuda_moe_kquant_tc_ext);
        CHECK(!de.cuda_agg_bf16_r);
        CHECK(de.ple_win_stride == 0);
        CHECK(!de.align_cache_every);
        CHECK(de.default_prompt_batch == 0);
        CHECK(!de.bco_cold_prefix_split);
        CHECK(!de.cuda_agg_bco);
        CHECK(!de.bco_multi_wave);
        CHECK(de.mtp_draft_tier0_rows == 0);
        CHECK(!de.coalesce_warm_unread);
        CHECK(!de.cuda_bf16_tc_r128);
        CHECK(!de.cuda_gr_planes_mma && !de.cuda_indirect_graph);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, true, false), baseline));
        // Zero leak onto small all_cached models (partial_cache_expected == false).
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, false, true), baseline));

        // 1b. Opt-in sm120-8g-wddm-16g (STRATA_CUDA_WIN8G_LOW_RAM=1) matrix.
        const CudaHwTopo topo16 = make_win8g_topo(8 * kGiB, 16 * kGiB, /*avx512_vnni=*/true);
        // Default OFF on 16 GiB host -> exact baseline.
        CHECK(!is_cuda_sm120_8g_wddm_16g_tier(topo16, ctx, false));
        CHECK(!is_cuda_sm120_8g_wddm_16g_early(topo16, false, true, false));
        CHECK(std::strcmp(cuda_tier_profile_name(topo16, ctx, true, false), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo16, ctx, true, false), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo16, false, true, true, true, false), baseline));

        // Opt-in ON on 16 GiB host -> sm120-8g-wddm-16g.
        CHECK(is_cuda_sm120_8g_wddm_16g_tier(topo16, ctx, true));
        CHECK(is_cuda_sm120_8g_wddm_16g_early(topo16, false, true, true));
        CHECK(!is_cuda_sm120_8g_wddm_16g_early(topo16, false, false, true));
        CHECK(std::strcmp(cuda_tier_profile_name(topo16, ctx, true, true), "sm120-8g-wddm-16g") == 0);

        const CudaTierDefaults d16 = cuda_tier_defaults(topo16, ctx, true, true);
        CHECK(d16.win_mirror_default == 0);
        CHECK(d16.win_read_ahead_default == 0);
        CHECK(d16.draft_cache_boost == 2.0f);
        CHECK(d16.bell_spin_backoff);
        CHECK(d16.idx_pool_fp16 && d16.idx_pool_fp16_tc);
        CHECK(d16.demote_reclaim);
        CHECK(d16.vmm_big_pool);
        CHECK(d16.stage_rest_coalesce);
        CHECK(d16.nvfp4_swiglu_fuse);
        CHECK(!d16.ple_global_prefetch);
        CHECK(d16.qsa_pair_nvfp4);
        CHECK(d16.qsa_pair_q8);
        CHECK(d16.stage_lend_decode);
        CHECK(d16.q8_tma_bk64);
        CHECK(d16.nvfp4_fast);
        CHECK(d16.fast_topp);
        CHECK(d16.cuda_moe_agg);
        CHECK(d16.cuda_agg_win_outer == 17408);
        CHECK(d16.cuda_agg_ring_stage == 3);
        CHECK(d16.cuda_agg_ring_stage_cap_mib == 192);
        CHECK(d16.cuda_agg_embed_bcast);
        CHECK(d16.cuda_agg_async_return);
        CHECK(d16.cuda_agg_defer_save);
        CHECK(d16.nvfp4_down_scatter);
        CHECK(!d16.bulk_pin_mirror);  // Strictly OFF on 16 GiB low-RAM tier!
        CHECK(!d16.bulk_pin_hot_rank);
        CHECK(!d16.direct_bulk_swap);
        CHECK(!d16.win_persistent_mirror);
        CHECK(!d16.win_tiered_cold_cache);
        CHECK(!d16.cuda_bell_fast);
        CHECK(d16.bell_prearm);
        CHECK(d16.draft_graph);
        CHECK(d16.dense_q8_requant);
        CHECK(d16.cuda_gr_prefill_opt);
        CHECK(d16.cpu_nvfp4_avx512);
        CHECK(d16.host_ram_guard_opt);
        CHECK(d16.dense_tc_skip_output_note);
        CHECK(d16.gr_q8_down_inject_pair);
        CHECK(d16.gr_norm_q8_fused);
        CHECK(d16.cuda_moe_iq3s_tc);
        CHECK(!d16.cuda_moe_kquant_tc);  // Strictly OFF on 16 GiB low-RAM tier (zero extrapolation).
        CHECK(!d16.cuda_moe_iq2_tc);     // Strictly OFF on 16 GiB low-RAM tier (zero extrapolation).
        CHECK(!d16.hc_fp8_gr_opt);
        CHECK(!d16.hc_fp8_up_tc);
        CHECK(!d16.auto_ple_direct);
        CHECK(d16.auto_ple_direct_min_mib == 0);
        CHECK(d16.ple_win_stride == 0);
        CHECK(d16.partial_writing_chunk == 0);
        CHECK(d16.lazy_kv_compact);
        CHECK(d16.cuda_canon_wkey);
        // Additional 16G unpinned-staging wins + shared Win8G lossless opts:
        CHECK(d16.cuda_agg_async_stage);
        CHECK(d16.cpu_iq3_fast_vbmi);
        CHECK(d16.qsa_gather_epoch_reuse);
        CHECK(d16.win_pvm_stage == 1);
        CHECK(d16.win_low_ram_policy);
        // Non-Win8G anti-traps stay OFF:
        CHECK(d16.pinned_row_ring_mib == 0);
        CHECK(!d16.cuda_gr_planes_mma && !d16.q8p_wide_tc && !d16.cuda_bf16_wide_gemv);
        CHECK(!d16.cuda_moe_tiled && !d16.cuda_indirect_graph && !d16.wide_fast_n32);
        CHECK(!d16.gpu_topk && !d16.bco_warm_resume && !d16.cuda_draft_graph);
        CHECK(!d16.cuda_step_r64 && !d16.cuda_gpu_embed && !d16.cuda_bf16_tc_decode);
        CHECK(!d16.cuda_qsa_topk_v2 && !d16.cuda_qsa_shared_pfx && !d16.cuda_draft_rows_graph);
        CHECK(!d16.bco_cold_prefix_split && !d16.coalesce_warm_unread && !d16.cuda_pinned_park &&
              d16.cuda_pinned_park_mib == 0);
        CHECK(!d16.align_cache_every && !d16.nvfp4_gpu_group && d16.default_prompt_batch == 0);
        CHECK(!d16.win_read_cached_normal && !d16.cuda_agg_async_overlap && !d16.cuda_vmm_inplace_resize);
        CHECK(!d16.cuda_agg_bco && !d16.bco_multi_wave);
        CHECK(d16.mtp_draft_tier0_rows == 0);
        CHECK(!d16.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(!d16.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(!d16.cuda_qsa_pair_q8_f16pv);
        CHECK(!d16.cuda_qsa_decoupled_prefill);
        CHECK(d16.cuda_qsa_score_l2_cap_mib == 0);
        CHECK(!d16.cuda_qsa_bscores_f16acc);
        CHECK(!d16.cuda_qsa_score_bf16);
        CHECK(!d16.cuda_qwen4_lazy_preload);
        CHECK(!d16.wide_mmvq_cg_smemx);
        CHECK(!d16.q8_ws_tma_layer_scratch);
        CHECK(!d16.cuda_f32_small_tf32);
        CHECK(!d16.cuda_moe_kquant_tc_ext);
        CHECK(!d16.cuda_agg_bf16_r);
        CHECK(!resolve_cuda_vmm_inplace_resize(nullptr, d16.cuda_vmm_inplace_resize));
        CHECK(resolve_cuda_vmm_inplace_resize("1", d16.cuda_vmm_inplace_resize));

        // Exact delta vs sm120-8g-wddm-32g: bulk_pin_mirror + bulk_pin_hot_rank + direct_bulk_swap + win_persistent_mirror + win_tiered_cold_cache + cuda_bell_fast + cuda_qsa_pair_nvfp4_f16pv + cuda_qsa_pair_q8_f16pv + cuda_qsa_score_l2_cap_mib=24 + 6 Wave-4 QSA/prefill/decode switches + q8_ws_tma_layer_scratch + cuda_f32_small_tf32 + cuda_moe_kquant_tc_ext + cuda_moe_iq2_tc + cuda_agg_bf16_r + 4 harvested switches + cuda_moe_kquant_tc + 2 Cold-R1 switches + cuda_vmm_inplace_resize + bco_cold_prefix_split + cuda_agg_bco + bco_multi_wave + mtp_draft_tier0_rows OFF (-32),
        // cuda_agg_async_return + win_pvm_stage=1 + win_low_ram_policy ON (+3) => -29 net features (win_outer stays 17408 vs 32768).
        CHECK(count_active_cuda_tier_features(d16) == count_active_cuda_tier_features(d) - 29);
        CHECK(count_active_cuda_tier_features(d16) == 40);

        // AVX-512 VNNI gate applies to both cpu_nvfp4_avx512 and cpu_iq3_fast_vbmi.
        const CudaHwTopo topo16_no_vnni = make_win8g_topo(8 * kGiB, 16 * kGiB, /*avx512_vnni=*/false);
        const CudaTierDefaults d16_no_vnni = cuda_tier_defaults(topo16_no_vnni, ctx, true, true);
        CHECK(!d16_no_vnni.cpu_nvfp4_avx512);
        CHECK(!d16_no_vnni.cpu_iq3_fast_vbmi);
        CHECK(d16_no_vnni.cuda_agg_async_stage);
        CHECK(d16_no_vnni.qsa_gather_epoch_reuse);
        CHECK(d16_no_vnni.win_pvm_stage == 1);
        CHECK(count_active_cuda_tier_features(d16_no_vnni) == 38);

        // Dynamic context gates on 16G tier:
        const CudaTierDefaults d16_full = cuda_tier_defaults(topo16, ctx_full, true, true);
        CHECK(!d16_full.auto_ple_direct && d16_full.auto_ple_direct_min_mib == 0);
        CHECK(d16_full.ple_global_prefetch && d16_full.ple_win_stride == -1);
        CHECK(d16_full.hc_fp8_gr_opt && d16_full.hc_fp8_up_tc);
        CHECK(d16_full.partial_writing_chunk == 4096);
        CHECK(!d16_full.bulk_pin_mirror && d16_full.cuda_agg_async_stage && d16_full.win_pvm_stage == 1);

        // Explicit low_ram_opt_in=true on >= 28 GiB host activates sm120-8g-wddm-16g (simulated-16G mode);
        // default low_ram_opt_in=false on >= 28 GiB host stays sm120-8g-wddm-32g.
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true, false), "sm120-8g-wddm-32g") == 0);
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true, true), "sm120-8g-wddm-16g") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, true, true), d16));

        // autotune=false ALWAYS returns "off" + baseline even when low_ram_opt_in=true.
        CHECK(std::strcmp(cuda_tier_profile_name(topo16, ctx_full, false, true), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo16, ctx_full, false, true), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo16, false, true, false, true, true), baseline));

        // Early defaults parity with sm120-8g-wddm-32g early defaults, except win_low_ram_policy = true
        // on 16G only and auto_ple_direct / auto_ple_direct_min_mib strictly OFF on 16G.
        CHECK(!de.win_low_ram_policy);
        const CudaTierDefaults de16 = cuda_tier_defaults_early(topo16, false, true, true, true, true);
        CHECK(de16.win_low_ram_policy);
        CHECK(!de16.auto_ple_direct && de16.auto_ple_direct_min_mib == 0);
        CudaTierDefaults expected_de16 = de;
        expected_de16.win_low_ram_policy = true;
        expected_de16.auto_ple_direct = false;
        expected_de16.auto_ple_direct_min_mib = 0;
        CHECK(defaults_equal(de16, expected_de16));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo16, false, false, true, true, true), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo16, true, true, true, true, true), baseline));

        // 16G RAM & hardware boundary rejections even with low_ram_opt_in=true.
        CHECK(is_cuda_sm120_8g_wddm_16g_tier(make_win8g_topo(7 * kGiB, 12 * kGiB), ctx, true));
        CHECK(is_cuda_sm120_8g_wddm_16g_tier(make_win8g_topo(10 * kGiB, 12 * kGiB), ctx, true));
        auto assert_16g_rejected = [&](const CudaHwTopo& bad_t, const CudaTierContext& bad_ctx) {
            CHECK(!is_cuda_sm120_8g_wddm_16g_tier(bad_t, bad_ctx, true));
            CHECK(std::strcmp(cuda_tier_profile_name(bad_t, bad_ctx, true, true), "baseline") == 0);
            CHECK(defaults_equal(cuda_tier_defaults(bad_t, bad_ctx, true, true), baseline));
        };
        assert_16g_rejected(make_win8g_topo(8 * kGiB, 8 * kGiB), ctx);
        assert_16g_rejected(make_win8g_topo(8 * kGiB, 12 * kGiB - 1), ctx);
        CHECK(defaults_equal(cuda_tier_defaults_early(make_win8g_topo(8 * kGiB, 8 * kGiB), false, true, true, true, true),
                             baseline));
        {
            CudaHwTopo tcc16 = topo16;
            tcc16.is_wddm = false;
            assert_16g_rejected(tcc16, ctx);
        }
        {
            CudaHwTopo lin16 = topo16;
            lin16.is_windows = false;
            lin16.is_wddm = false;
            assert_16g_rejected(lin16, ctx);
        }
        {
            CudaHwTopo wsl16 = topo16;
            wsl16.is_windows = false;
            wsl16.is_wddm = true;
            assert_16g_rejected(wsl16, ctx);
        }
        {
            CudaTierContext ctx_ac = ctx;
            ctx_ac.all_cached = true;
            assert_16g_rejected(topo16, ctx_ac);
        }
        {
            CudaTierContext ctx_sp = ctx;
            ctx_sp.split = true;
            assert_16g_rejected(topo16, ctx_sp);
        }
        {
            CudaHwTopo sm89_16 = topo16;
            sm89_16.sm_major = 8;
            sm89_16.sm_minor = 9;
            assert_16g_rejected(sm89_16, ctx);
        }
        {
            CudaHwTopo sm121_16 = topo16;
            sm121_16.sm_minor = 1;
            assert_16g_rejected(sm121_16, ctx);
        }
        assert_16g_rejected(make_win8g_topo(6 * kGiB, 16 * kGiB), ctx);
        assert_16g_rejected(make_win8g_topo(12 * kGiB, 16 * kGiB), ctx);
    }

    // 2. Verified sm120-96g-linux (all_cached, non-split)
    {
        const CudaHwTopo topo = make_linux96g_topo();
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.split = false;
        ctx.dump = false;
        ctx.ple_direct = true;  // must stay false on 96G Linux
        ctx.hc_fp8 = true;      // must stay false on 96G Linux
        ctx.free_vram_bytes = 20 * kGiB;

        CHECK(is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(!is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm120-96g-linux") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        CHECK(d.vmm_big_pool);
        CHECK(d.pinned_row_ring_mib == 64);
        CHECK(d.cuda_gr_planes_mma);
        CHECK(d.q8p_wide_tc);
        CHECK(d.cuda_bf16_wide_gemv);
        CHECK(d.cuda_moe_tiled);
        CHECK(d.cuda_indirect_graph);
        CHECK(d.fast_topp);
        CHECK(d.lazy_kv_compact);
        CHECK(d.cuda_canon_wkey);
        CHECK(d.wide_fast_n32);
        CHECK(d.gpu_topk);
        CHECK(d.bco_warm_resume);
        CHECK(d.cuda_draft_graph);
        CHECK(d.cuda_step_r64);
        CHECK(d.cuda_gpu_embed);
        CHECK(d.cuda_bf16_tc_decode);
        CHECK(d.cuda_kv_cow);
        CHECK(d.cuda_copy_seq_batch);
        CHECK(d.mtp_bf16_to_q8);
        CHECK(d.cuda_moe_hybrid_tc);
        CHECK(d.coalesce_warm_unread);
        CHECK(d.cuda_fuse_sh_gate_wide);
        CHECK(d.wide_fast_n64);
        CHECK(d.cuda_qsa_topk_v2);
        CHECK(d.cuda_qsa_shared_pfx);
        CHECK(d.cuda_draft_rows_graph);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.gr_norm_q8_fused);
        CHECK(d.cuda_gr_prefill_opt);
        CHECK(d.qsa_pair_q8);
        CHECK(d.qsa_pair_nvfp4);
        CHECK(d.q8_tma_bk64);
        CHECK(d.align_cache_every);
        CHECK(d.default_prompt_batch == 8192);
        CHECK(d.default_solo_prompt_batch == 16384);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(d.nvfp4_down_scatter);
        CHECK(d.nvfp4_gpu_group);
        CHECK(d.cuda_moe_nvfp4_fused_aux);
        CHECK(!d.solo_leviathan_dcut);
        CHECK(d.solo_dcut_min_slope == 0.02);
        CHECK(d.cuda_window_full_graph);
        CHECK(d.cuda_shexp_side_overlap);
        CHECK(d.cuda_gdn_mid_chain);
        CHECK(d.prefill_q8_fuse);
        CHECK(d.prefill_bf16_act);
        CHECK(d.nvfp4_scatter_strip);
        CHECK(d.nvfp4_x2_sm120);
        CHECK(d.q8_ws_tma_bk128);
        CHECK(d.cuda_bf16_tc_r128);
        CHECK(d.shared_hn_scratch);
        CHECK(d.cuda_q80_wide_tc);
        CHECK(d.cuda_gdn_ro_wide);
        CHECK(d.cuda_draft_chain_graph);
        CHECK(d.cuda_batch_mtp_wide);
        CHECK(d.cuda_batch_mtp_k_mode == 2);
        CHECK(d.cuda_step_rmax == 256);
        CHECK(d.q8_prefill_grp == 1);
        CHECK(!d.idx_pool_fp16);
        CHECK(d.idx_pool_fp16_tc);
        CHECK(d.cuda_batch_hk_flat_prefill);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_moe_nvfp4);
        CHECK(d.cuda_moe_kquant_tc);
        CHECK(d.cuda_ul_prefill_drain_decode);
        CHECK(d.cuda_ul_prefill_wave_slots == 4);
        CHECK(d.cuda_cow_pinned_ring);
        CHECK(!d.cuda_moe_kquant_tc_ext);
        CHECK(!d.cuda_batch_hk_seg);  // Requires kv_block_cache && batch > 0.
        CHECK(d.cuda_compact_idx_save);
        CHECK(count_active_cuda_tier_features(d) == 71);

        // dump=true on sm120-96g-linux must keep all C64 final-mile & QSA prefill defaults OFF/baseline (settled & early).
        {
            CudaTierContext ctx_dump = ctx;
            ctx_dump.dump = true;
            const CudaTierDefaults d_dump = cuda_tier_defaults(topo, ctx_dump, true);
            CHECK(d_dump.default_prompt_batch == 0);
            CHECK(!d_dump.cuda_bf16_tc_r128);
            CHECK(!d_dump.shared_hn_scratch);
            CHECK(!d_dump.cuda_q80_wide_tc);
            CHECK(!d_dump.cuda_gdn_ro_wide);
            CHECK(!d_dump.cuda_draft_chain_graph);
            CHECK(!d_dump.cuda_batch_mtp_wide);
            CHECK(d_dump.cuda_batch_mtp_k_mode == 0);
            CHECK(d_dump.cuda_step_rmax == 64);
            CHECK(!d_dump.idx_pool_fp16_tc);
            CHECK(!d_dump.cuda_batch_hk_flat_prefill);
            CHECK(!d_dump.cuda_qsa_decoupled_prefill);
            CHECK(!d_dump.cuda_qsa_pair_nvfp4_f16pv);
            CHECK(!d_dump.cuda_qsa_pair_nvfp4_mxf4qk);
            CHECK(!d_dump.cuda_qsa_bscores_f16acc);
            CHECK(!d_dump.cuda_qsa_score_bf16);
            CHECK(!d_dump.cuda_moe_nvfp4);
            CHECK(!d_dump.cuda_moe_kquant_tc);
            const CudaTierDefaults de_dump = cuda_tier_defaults_early(
                topo, false, false, true, true, false, false, false, /*dump=*/true);
            CHECK(de_dump.default_prompt_batch == 0);
            CHECK(!de_dump.cuda_bf16_tc_r128);
            CHECK(!de_dump.shared_hn_scratch);
            CHECK(!de_dump.cuda_batch_mtp_wide);
            CHECK(de_dump.cuda_batch_mtp_k_mode == 0);
            CHECK(de_dump.cuda_step_rmax == 64);
            CHECK(!de_dump.idx_pool_fp16_tc);
            CHECK(!de_dump.cuda_batch_hk_flat_prefill);
            CHECK(!de_dump.cuda_qsa_decoupled_prefill);
            CHECK(!de_dump.cuda_qsa_pair_nvfp4_f16pv);
            CHECK(!de_dump.cuda_qsa_pair_nvfp4_mxf4qk);
            CHECK(!de_dump.cuda_qsa_bscores_f16acc);
            CHECK(!de_dump.cuda_qsa_score_bf16);
            CHECK(!de_dump.cuda_moe_nvfp4);
            CHECK(!de_dump.cuda_moe_kquant_tc);
        }

        // Early defaults on sm120-96g-linux: vmm_big_pool, mtp_bf16_to_q8, cuda_kv_cow,
        // gr_norm_q8_fused, align_cache_every, default_prompt_batch, default_solo_prompt_batch,
        // cuda_bf16_tc_r128, shared_hn_scratch, cuda_batch_mtp_wide, cuda_batch_mtp_k_mode=2,
        // cuda_step_rmax=256, idx_pool_fp16_tc, cuda_batch_hk_flat_prefill, and cuda_moe_nvfp4.
        CHECK(is_cuda_sm120_96g_linux_early(topo, false, /*partial_cache_expected=*/false));
        CHECK(!is_cuda_sm120_96g_linux_early(topo, false, /*partial_cache_expected=*/true));
        CHECK(!is_cuda_sm120_96g_linux_early(topo, true, /*partial_cache_expected=*/false));
        const CudaTierDefaults de96 = cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/false, true);
        CHECK(de96.vmm_big_pool);
        CHECK(de96.mtp_bf16_to_q8);
        CHECK(de96.cuda_kv_cow);
        CHECK(de96.gr_norm_q8_fused);
        CHECK(de96.align_cache_every);
        CHECK(de96.default_prompt_batch == 8192);
        CHECK(de96.default_solo_prompt_batch == 16384);
        CHECK(!de96.idx_pool_fp16);
        CHECK(de96.idx_pool_fp16_tc);
        CHECK(de96.cuda_batch_hk_flat_prefill);
        CHECK(de96.cuda_bf16_tc_r128);
        CHECK(de96.shared_hn_scratch);
        CHECK(de96.cuda_batch_mtp_wide);
        CHECK(de96.cuda_batch_mtp_k_mode == 2);
        CHECK(de96.cuda_step_rmax == 256);
        CHECK(de96.cuda_moe_nvfp4);
        CHECK(!de96.cuda_q80_wide_tc);
        CHECK(!de96.cuda_gdn_ro_wide);
        CHECK(!de96.cuda_draft_chain_graph);
        CHECK(!de96.cuda_qsa_topk_v2);
        CHECK(!de96.cuda_qsa_shared_pfx);
        CHECK(!de96.cuda_draft_rows_graph);
        CHECK(!de96.bco_cold_prefix_split);
        CHECK(!de96.cuda_agg_bco);
        CHECK(!de96.bco_multi_wave);
        CHECK(!de96.cuda_moe_nvfp4_fused_aux);
        CHECK(!de96.solo_leviathan_dcut);
        CHECK(!de96.cuda_window_full_graph);
        CHECK(!de96.cuda_shexp_side_overlap);
        CHECK(!de96.cuda_gdn_mid_chain);
        CHECK(!de96.prefill_q8_fuse);
        CHECK(!de96.prefill_bf16_act);
        CHECK(!de96.nvfp4_scatter_strip);
        CHECK(!de96.nvfp4_x2_sm120);
        CHECK(!de96.q8_ws_tma_bk128);
        CHECK(!de96.cuda_qsa_decoupled_prefill);
        CHECK(!de96.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(!de96.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(!de96.cuda_qsa_bscores_f16acc);
        CHECK(!de96.cuda_qsa_score_bf16);
        CHECK(!de96.cuda_moe_kquant_tc);
        CHECK(de96.q8_prefill_grp == 0);
        CHECK(de96.solo_dcut_min_slope == 0.0);
        CHECK(!de96.cuda_batch_hk_seg);
        CHECK(de96.cuda_compact_idx_save);
        CHECK(count_active_cuda_tier_features(de96) == 16);
        // allow_early_mtp_q8 = false disables only mtp_bf16_to_q8 while keeping the other 15 early fields.
        const CudaTierDefaults de96_no_mtp =
            cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/false, true, /*allow_early_mtp_q8=*/false);
        CHECK(de96_no_mtp.vmm_big_pool);
        CHECK(!de96_no_mtp.mtp_bf16_to_q8);
        CHECK(de96_no_mtp.cuda_kv_cow);
        CHECK(de96_no_mtp.gr_norm_q8_fused);
        CHECK(de96_no_mtp.align_cache_every);
        CHECK(de96_no_mtp.default_prompt_batch == 8192);
        CHECK(de96_no_mtp.default_solo_prompt_batch == 16384);
        CHECK(!de96_no_mtp.idx_pool_fp16 && de96_no_mtp.idx_pool_fp16_tc);
        CHECK(de96_no_mtp.cuda_batch_hk_flat_prefill);
        CHECK(de96_no_mtp.cuda_bf16_tc_r128);
        CHECK(de96_no_mtp.shared_hn_scratch);
        CHECK(de96_no_mtp.cuda_batch_mtp_wide);
        CHECK(de96_no_mtp.cuda_batch_mtp_k_mode == 2);
        CHECK(de96_no_mtp.cuda_step_rmax == 256);
        CHECK(de96_no_mtp.cuda_moe_nvfp4);
        CHECK(de96_no_mtp.cuda_compact_idx_save);
        CHECK(count_active_cuda_tier_features(de96_no_mtp) == 15);
        // partial_cache_expected == true (including --no-expert-cache on a MoE model) MUST suppress all
        // sm120-96g-linux early defaults so resident-only fields never leak into baseline runs.
        const CudaTierDefaults de96_partial =
            cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/true, true, /*allow_early_mtp_q8=*/false);
        CHECK(defaults_equal(de96_partial, baseline));
        CHECK(!de96_partial.cuda_bf16_tc_r128);
        CHECK(!de96_partial.vmm_big_pool);
        CHECK(!de96_partial.cuda_kv_cow);
        CHECK(!de96_partial.mtp_bf16_to_q8);
        CHECK(!de96_partial.gr_norm_q8_fused);
        CHECK(!de96_partial.align_cache_every);
        CHECK(de96_partial.default_prompt_batch == 0);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/true, true), baseline));
        CHECK(!cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/true, true).vmm_big_pool);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, true, /*partial_cache_expected=*/false, true), baseline));
        CHECK(!cuda_tier_defaults_early(topo, true, /*partial_cache_expected=*/false, true).vmm_big_pool);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/false, false), baseline));
        CHECK(!cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/false, false).vmm_big_pool);

        // Win8G / forbidden fields must remain strictly baseline on 96G Linux.
        CHECK(d.win_mirror_default == -1);
        CHECK(d.win_read_ahead_default == -1);
        CHECK(d.draft_cache_boost == 0.0f);
        CHECK(!d.bell_spin_backoff);
        CHECK(!d.idx_pool_fp16);
        CHECK(d.idx_pool_fp16_tc);
        CHECK(d.cuda_batch_hk_flat_prefill);
        CHECK(!de96.idx_pool_fp16);
        CHECK(de96.idx_pool_fp16_tc);
        CHECK(de96.cuda_batch_hk_flat_prefill);
        CHECK(!d.demote_reclaim);
        CHECK(!d.stage_rest_coalesce);
        CHECK(!d.ple_global_prefetch);
        CHECK(!d.cuda_moe_iq3s_tc);
        CHECK(!d.cuda_moe_kquant_tc_ext);
        CHECK(!d.cpu_iq3_fast_vbmi);
        CHECK(!d.cuda_agg_async_stage);
        CHECK(!d.qsa_gather_epoch_reuse);
        CHECK(!d.stage_lend_decode);
        CHECK(!d.dense_q8_requant);
        CHECK(!d.gr_q8_down_inject_pair);
        CHECK(!d.cuda_moe_agg);
        CHECK(!d.bulk_pin_mirror);
        CHECK(!d.bulk_pin_hot_rank);
        CHECK(!d.direct_bulk_swap);
        CHECK(!d.cuda_agg_async_return);
        CHECK(!d.hc_fp8_gr_opt);
        CHECK(!d.hc_fp8_up_tc);
        CHECK(d.cuda_agg_win_outer == 0);
        CHECK(d.cuda_agg_ring_stage == 0);
        CHECK(d.cuda_agg_ring_stage_cap_mib == 0);
        CHECK(d.ple_win_stride == 0);
        CHECK(d.partial_writing_chunk == 0);
        CHECK(!d.cuda_pinned_park);
        CHECK(d.cuda_pinned_park_mib == 0);
        CHECK(!d.win_low_ram_policy);
        CHECK(d.win_pvm_stage == 0);
        CHECK(!d.win_read_cached_normal);
        CHECK(!d.cuda_agg_async_overlap);
        CHECK(!d.cuda_vmm_inplace_resize);
        CHECK(!d.cuda_agg_bco);
        CHECK(!d.bco_multi_wave);
        CHECK(d.mtp_draft_tier0_rows == 0);
        CHECK(!d.win_persistent_mirror);
        CHECK(!d.win_tiered_cold_cache);
        CHECK(!d.cuda_bell_fast);

        // Gate checks on dump and free_vram_bytes (> 512 MiB).
        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(topo, ctx_dump, true);
        CHECK(!d_dump.wide_mmvq_cg_smemx);
        CHECK(!d_dump.cuda_q8_ldsm_pipe);
        CHECK(!d_dump.cuda_step_r64);
        CHECK(!d_dump.cuda_gpu_embed);
        CHECK(!d_dump.mtp_bf16_to_q8);

        CudaTierContext ctx_low_vram = ctx;
        ctx_low_vram.free_vram_bytes = 512 * kMiB;  // exact 512 MiB boundary -> NOT > 512 MiB
        const CudaTierDefaults d_low = cuda_tier_defaults(topo, ctx_low_vram, true);
        CHECK(d_low.cuda_step_r64);
        CHECK(!d_low.cuda_gpu_embed);

        ctx_low_vram.free_vram_bytes = 512 * kMiB + 1;
        CHECK(cuda_tier_defaults(topo, ctx_low_vram, true).cuda_gpu_embed);

        // autotune = false -> "off" + baseline
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, false), baseline));
    }

    // 3. Verified sm89-24g-linux-resident (all_cached == true, !split)
    {
        const CudaHwTopo topo = make_sm89_24g_linux_topo();
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.split = false;
        ctx.dump = false;
        ctx.hc_fp8 = true;
        ctx.ple_direct = true;
        ctx.free_vram_bytes = 4 * kGiB;

        CHECK(is_cuda_sm89_24g_linux_hw(topo));
        CHECK(is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
        CHECK(is_cuda_sm89_24g_linux_early(topo, false));
        CHECK(!is_cuda_sm89_24g_linux_early(topo, true));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm89-24g-linux-resident") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        // Verified Bucket A flags (incl. Ada native NVFP4 MoE + solo decode graph/overlap + Track C prefill
        // fusion/solo prompt_batch=2048 when !is_muse_glimmer && !dump) + bounded pinned park (>=32 GiB RAM):
        CHECK(d.vmm_big_pool);
        CHECK(d.gpu_topk);
        CHECK(d.cuda_gr_planes_mma);
        CHECK(d.bco_warm_resume);
        CHECK(d.lazy_kv_compact);
        CHECK(d.cuda_canon_wkey);
        CHECK(d.fast_topp);
        CHECK(d.cuda_draft_graph);
        CHECK(d.wide_fast_n32);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.cuda_step_r64);
        CHECK(d.cuda_gr_prefill_opt);
        CHECK(d.dense_tc_skip_output_note);
        CHECK(d.dense_q8_requant);
        CHECK(d.q8p_wide_tc);
        CHECK(d.cuda_bf16_wide_gemv);
        CHECK(d.cuda_kv_cow);
        CHECK(d.cuda_indirect_graph);
        CHECK(d.cuda_copy_seq_batch);
        CHECK(d.cuda_moe_iq3s_tc);
        CHECK(d.coalesce_warm_unread);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.nvfp4_gpu_group);
        CHECK(d.nvfp4_down_scatter);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(d.cuda_window_full_graph);
        CHECK(d.cuda_shexp_side_overlap);
        CHECK(d.prefill_q8_fuse);
        CHECK(d.prefill_bf16_act);
        CHECK(d.gr_norm_q8_fused);
        CHECK(d.gr_q8_down_inject_pair);
        CHECK(d.default_solo_prompt_batch == 2048);
        CHECK(d.shared_hn_scratch);
        CHECK(d.coalesce_shared_prefix_bco_auto);
        CHECK(d.qsa_pair_q8);
        CHECK(d.qsa_pair_nvfp4);
        CHECK(d.cuda_qsa_topk_v2);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 56);
        CHECK(d.cuda_qsa_pair_q8_f16pv);
        CHECK(d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d.cuda_q8_ldsm_pipe);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_gr_up_mbarrier_overlap);
        CHECK(d.cuda_qwen4_lazy_preload);
        CHECK(d.cuda_moe_kquant_tc);
        CHECK(d.cuda_moe_kquant_tc_ext);
        CHECK(d.cuda_moe_iq2_tc);
        CHECK(d.cuda_pinned_park);
        CHECK(d.cuda_pinned_park_mib == 1024);
        CHECK(count_active_cuda_tier_features(d) == 51);
        CHECK(format_cuda_info_auto_flags(d) == " coalesce_warm_unread_auto=1 coalesce_shared_prefix_bco_auto=1");

        // Explicit tri-state env rollback checks for bco_cold_prefix_split on sm89-24g-linux-resident:
        CHECK(cuda_bco_cold_prefix_split_enabled_for_env(nullptr, d));
        CHECK(cuda_bco_cold_prefix_split_enabled_for_env("", d));
        CHECK(!cuda_bco_cold_prefix_split_enabled_for_env("0", d));
        CHECK(!cuda_bco_cold_prefix_split_enabled_for_env("false", d));

        // Host RAM gate for bounded pinned park: < 32 GiB RAM keeps pinned park OFF (0 MiB), >= 32 GiB enables it.
        {
            const CudaTierDefaults d_16g = cuda_tier_defaults(make_sm89_24g_linux_topo(24 * kGiB, 16 * kGiB), ctx, true);
            CHECK(d_16g.cuda_kv_cow);
            CHECK(d_16g.cuda_indirect_graph);
            CHECK(d_16g.cuda_copy_seq_batch);
            CHECK(d_16g.cuda_moe_iq3s_tc);
            CHECK(d_16g.coalesce_warm_unread);
            CHECK(d_16g.bco_cold_prefix_split);
            CHECK(d_16g.nvfp4_gpu_group);
            CHECK(d_16g.nvfp4_down_scatter);
            CHECK(d_16g.nvfp4_swiglu_fuse);
            CHECK(d_16g.cuda_window_full_graph);
            CHECK(d_16g.cuda_shexp_side_overlap);
            CHECK(d_16g.prefill_q8_fuse);
            CHECK(d_16g.prefill_bf16_act);
            CHECK(d_16g.gr_norm_q8_fused);
            CHECK(d_16g.gr_q8_down_inject_pair);
            CHECK(d_16g.default_solo_prompt_batch == 2048);
            CHECK(d_16g.shared_hn_scratch);
            CHECK(d_16g.coalesce_shared_prefix_bco_auto);
            CHECK(d_16g.qsa_pair_q8 && d_16g.qsa_pair_nvfp4 && d_16g.cuda_qsa_topk_v2 &&
                  d_16g.cuda_qsa_decoupled_prefill && d_16g.cuda_qsa_score_l2_cap_mib == 56 &&
                  d_16g.cuda_qsa_pair_q8_f16pv && d_16g.cuda_qsa_pair_nvfp4_f16pv &&
                  d_16g.cuda_q8_ldsm_pipe && d_16g.cuda_qsa_bscores_f16acc &&
                  d_16g.cuda_qsa_score_bf16 && d_16g.cuda_qwen4_lazy_preload &&
                  d_16g.cuda_moe_kquant_tc && d_16g.cuda_moe_kquant_tc_ext && d_16g.cuda_moe_iq2_tc);
            CHECK(!d_16g.cuda_pinned_park);
            CHECK(d_16g.cuda_pinned_park_mib == 0);
            CHECK(d_16g.cuda_gr_up_mbarrier_overlap);
            CHECK(count_active_cuda_tier_features(d_16g) == 49);

            const CudaTierDefaults d_below32 =
                cuda_tier_defaults(make_sm89_24g_linux_topo(24 * kGiB, 32 * kGiB - 1), ctx, true);
            CHECK(d_below32.coalesce_warm_unread);
            CHECK(d_below32.bco_cold_prefix_split);
            CHECK(d_below32.shared_hn_scratch);
            CHECK(d_below32.coalesce_shared_prefix_bco_auto);
            CHECK(d_below32.cuda_q8_ldsm_pipe);
            CHECK(!d_below32.cuda_pinned_park);
            CHECK(d_below32.cuda_pinned_park_mib == 0);
            CHECK(count_active_cuda_tier_features(d_below32) == 49);

            const CudaTierDefaults d_at32 =
                cuda_tier_defaults(make_sm89_24g_linux_topo(24 * kGiB, 32 * kGiB), ctx, true);
            CHECK(d_at32.coalesce_warm_unread);
            CHECK(d_at32.bco_cold_prefix_split);
            CHECK(d_at32.shared_hn_scratch);
            CHECK(d_at32.coalesce_shared_prefix_bco_auto);
            CHECK(d_at32.cuda_q8_ldsm_pipe);
            CHECK(d_at32.cuda_pinned_park);
            CHECK(d_at32.cuda_pinned_park_mib == 1024);
            CHECK(count_active_cuda_tier_features(d_at32) == 51);
        }

        // Hard anti-traps / seam-held flags MUST stay strictly false!
        CHECK(!d.idx_pool_fp16);
        CHECK(!d.idx_pool_fp16_tc);
        CHECK(!d.cuda_moe_tiled);
        CHECK(!d.cuda_gpu_embed);
        CHECK(!d.cuda_moe_agg);
        CHECK(!d.q8_tma_bk64);
        CHECK(!d.cuda_gdn_mid_chain);
        CHECK(!d.cuda_moe_nvfp4_fused_aux);
        CHECK(!d.cpu_iq3_fast_vbmi);
        CHECK(!d.cuda_agg_async_stage);
        CHECK(!d.qsa_gather_epoch_reuse);
        CHECK(!d.mtp_bf16_to_q8);
        CHECK(!d.cuda_moe_hybrid_tc);
        CHECK(!d.cuda_fuse_sh_gate_wide);
        CHECK(!d.wide_fast_n64);
        CHECK(!d.cuda_bf16_tc_decode);
        CHECK(!d.cuda_qsa_shared_pfx);
        CHECK(!d.cuda_draft_rows_graph);
        CHECK(!d.hc_fp8_gr_opt);
        CHECK(!d.hc_fp8_up_tc);
        CHECK(!d.bulk_pin_mirror);
        CHECK(!d.bulk_pin_hot_rank);
        CHECK(!d.direct_bulk_swap);
        CHECK(!d.cuda_agg_async_return);
        CHECK(!d.bell_spin_backoff);
        CHECK(!d.stage_lend_decode);
        CHECK(!d.align_cache_every);
        CHECK(d.default_prompt_batch == 0);
        CHECK(d.pinned_row_ring_mib == 0);
        CHECK(!d.win_low_ram_policy);
        CHECK(d.win_pvm_stage == 0);
        CHECK(!d.win_read_cached_normal);
        CHECK(!d.cuda_agg_async_overlap);
        CHECK(!d.cuda_vmm_inplace_resize);
        CHECK(!d.cuda_agg_bco);
        CHECK(!d.bco_multi_wave);
        CHECK(d.mtp_draft_tier0_rows == 0);
        CHECK(!d.win_persistent_mirror);
        CHECK(!d.win_tiered_cold_cache);
        CHECK(!d.cuda_bell_fast);

        // cuda_step_r64, nvfp4_*, cuda_window_full_graph, cuda_shexp_side_overlap, Track C prefill fusion/pb gated on !ctx.dump
        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(topo, ctx_dump, true);
        CHECK(!d_dump.wide_mmvq_cg_smemx);
        CHECK(!d_dump.cuda_q8_ldsm_pipe);
        CHECK(!d_dump.cuda_step_r64);
        CHECK(!d_dump.nvfp4_gpu_group);
        CHECK(!d_dump.nvfp4_down_scatter);
        CHECK(!d_dump.nvfp4_swiglu_fuse);
        CHECK(!d_dump.cuda_window_full_graph);
        CHECK(!d_dump.cuda_shexp_side_overlap);
        CHECK(!d_dump.prefill_q8_fuse);
        CHECK(!d_dump.prefill_bf16_act);
        CHECK(!d_dump.gr_norm_q8_fused);
        CHECK(!d_dump.gr_q8_down_inject_pair);
        CHECK(d_dump.default_solo_prompt_batch == 0);
        CHECK(!d_dump.shared_hn_scratch);
        CHECK(!d_dump.coalesce_shared_prefix_bco_auto);
        CHECK(!d_dump.qsa_pair_q8 && !d_dump.qsa_pair_nvfp4 && !d_dump.cuda_qsa_topk_v2 &&
              !d_dump.cuda_qsa_decoupled_prefill && d_dump.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_dump.cuda_qsa_pair_q8_f16pv && !d_dump.cuda_qsa_pair_nvfp4_f16pv &&
              !d_dump.cuda_qsa_bscores_f16acc && !d_dump.cuda_qsa_score_bf16 && !d_dump.cuda_qwen4_lazy_preload &&
              !d_dump.cuda_moe_kquant_tc && !d_dump.cuda_moe_kquant_tc_ext && !d_dump.cuda_moe_iq2_tc);
        CHECK(format_cuda_info_auto_flags(d_dump) == " coalesce_warm_unread_auto=1");

        // Early defaults on sm89-24g-linux: resident non-Muse gets vmm_big_pool + dense_tc_skip_output_note +
        // cuda_kv_cow + shared_hn_scratch + Track C prefill fusion (4) + default_solo_prompt_batch=2048 (when allow_early_mtp_q8).
        const CudaTierDefaults de_res = cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/false, true);
        CHECK(de_res.vmm_big_pool);
        CHECK(de_res.dense_tc_skip_output_note);
        CHECK(de_res.cuda_kv_cow);
        CHECK(de_res.prefill_q8_fuse);
        CHECK(de_res.prefill_bf16_act);
        CHECK(de_res.gr_norm_q8_fused);
        CHECK(de_res.gr_q8_down_inject_pair);
        CHECK(de_res.default_solo_prompt_batch == 2048);
        CHECK(de_res.shared_hn_scratch);
        CHECK(!de_res.wide_mmvq_cg_smemx);
        CHECK(!de_res.cuda_q8_ldsm_pipe);
        CHECK(!de_res.coalesce_shared_prefix_bco_auto);
        CHECK(!de_res.cuda_bf16_tc_r128);
        CHECK(!de_res.coalesce_warm_unread);
        CHECK(!de_res.bco_cold_prefix_split);
        CHECK(!de_res.cuda_agg_bco);
        CHECK(!de_res.bco_multi_wave);
        CHECK(!de_res.cuda_pinned_park);
        CHECK(de_res.cuda_pinned_park_mib == 0);
        CHECK(!de_res.align_cache_every);
        CHECK(de_res.default_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_res) == 9);
        const CudaTierDefaults de_res_no_mtp = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/false, true, /*allow_early_mtp_q8=*/false);
        CHECK(de_res_no_mtp.prefill_q8_fuse && de_res_no_mtp.prefill_bf16_act && de_res_no_mtp.gr_norm_q8_fused &&
              de_res_no_mtp.gr_q8_down_inject_pair && de_res_no_mtp.shared_hn_scratch &&
              de_res_no_mtp.default_solo_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_res_no_mtp) == 8);
        const CudaTierDefaults de_res_dump = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/false, true, true, false, false, false, /*dump=*/true);
        CHECK(!de_res_dump.prefill_q8_fuse && !de_res_dump.prefill_bf16_act && !de_res_dump.gr_norm_q8_fused &&
              !de_res_dump.gr_q8_down_inject_pair && !de_res_dump.shared_hn_scratch &&
              de_res_dump.default_solo_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_res_dump) == 3);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/false, false), baseline));

        // VRAM bounds check: [20 GiB, 28 GiB] inclusive accepted; autotune=false rolls back to baseline.
        CHECK(is_cuda_sm89_24g_linux_resident_tier(make_sm89_24g_linux_topo(20 * kGiB), ctx));
        CHECK(is_cuda_sm89_24g_linux_resident_tier(make_sm89_24g_linux_topo(28 * kGiB), ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
        const CudaTierDefaults d_off = cuda_tier_defaults(topo, ctx, false);
        CHECK(!d_off.coalesce_warm_unread);
        CHECK(!d_off.bco_cold_prefix_split);
        CHECK(defaults_equal(d_off, baseline));
    }

    // 4. Verified sm89-24g-linux-partial (all_cached == false, !split)
    {
        const CudaHwTopo topo = make_sm89_24g_linux_topo();  // 24 GiB VRAM, 64 GiB RAM
        CudaTierContext ctx{};
        ctx.all_cached = false;
        ctx.split = false;

        CHECK(is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm89-24g-linux-partial") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        // Existing 31 + 17 harvested partial-cache fields ON (at batch=0, 64 GiB RAM, ple_direct=false, hc_fp8=false):
        CHECK(d.vmm_big_pool);
        CHECK(d.bell_spin_backoff);
        CHECK(d.fast_topp);
        CHECK(d.lazy_kv_compact);
        CHECK(d.cuda_canon_wkey);
        CHECK(d.gpu_topk);
        CHECK(d.cuda_gr_planes_mma);
        CHECK(d.cuda_draft_graph);
        CHECK(d.draft_graph);
        CHECK(d.cuda_gr_prefill_opt);
        CHECK(d.q8p_wide_tc);
        CHECK(d.dense_q8_requant);
        CHECK(d.dense_tc_skip_output_note);
        CHECK(d.qsa_gather_epoch_reuse);
        CHECK(d.cuda_vmm_inplace_resize);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.mtp_draft_tier0_rows == 40960);
        CHECK(!d.auto_ple_direct);
        CHECK(!d.ple_global_prefetch);
        CHECK(d.ple_win_stride == 0);
        CHECK(d.cuda_moe_agg);
        CHECK(d.cuda_moe_kquant_tc);
        CHECK(d.cuda_agg_ring_stage == 3);
        CHECK(d.cuda_agg_ring_stage_cap_mib == 128);
        CHECK(d.cuda_agg_win_outer == 32768);
        CHECK(d.cuda_agg_embed_bcast);
        CHECK(d.cuda_agg_defer_save);
        CHECK(d.bulk_pin_mirror);
        CHECK(d.bulk_pin_hot_rank);
        CHECK(d.direct_bulk_swap);
        CHECK(d.stage_rest_coalesce);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.cuda_agg_bco);
        CHECK(d.bco_multi_wave);
        CHECK(d.batch_partial_gdn_ro);
        CHECK(d.bulk_pin_cuda_agg_loan);
        CHECK(d.vram_reserve_cap_mib == 768);
        CHECK(d.prefill_q8_fuse);
        CHECK(d.prefill_bf16_act);
        CHECK(d.gr_norm_q8_fused);
        CHECK(d.gr_q8_down_inject_pair);
        CHECK(d.qsa_pair_q8);
        CHECK(d.cuda_qsa_pair_q8_f16pv);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 56);
        CHECK(d.cuda_qwen4_lazy_preload);
        CHECK(d.cuda_gr_up_mbarrier_overlap);
        CHECK(d.cuda_q8_ldsm_pipe64);
        CHECK(d.cuda_f32_small_tf32);
        CHECK(d.cuda_moe_kquant_dn_strip);
        CHECK(d.nvfp4_gpu_group);
        CHECK(d.nvfp4_down_scatter);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(d.cuda_hybrid_cold);
        CHECK(d.cuda_agg_coread_borrow);
        CHECK(d.q8_prefill_grp == 256);
        CHECK(d.cuda_agg_bf16_r);
        CHECK(d.default_solo_prompt_batch == 0);
        CHECK(d.partial_writing_chunk == 0);  // Gated on ctx.batch >= 2 && ctx.kv_block_cache
        CHECK(count_active_cuda_tier_features(d) == 56);

        // dump=true and is_muse_glimmer=true keep ALL harvested switches OFF on sm89-24g-linux-partial
        // (100% byte-identical to origin/main: 27 active features).
        {
            CudaTierContext ctx_dump = ctx;
            ctx_dump.dump = true;
            const CudaTierDefaults d_dump = cuda_tier_defaults(topo, ctx_dump, true);
            CHECK(!d_dump.prefill_q8_fuse && !d_dump.prefill_bf16_act && !d_dump.gr_norm_q8_fused &&
                  !d_dump.gr_q8_down_inject_pair && !d_dump.draft_graph && !d_dump.dense_q8_requant &&
                  !d_dump.dense_tc_skip_output_note && !d_dump.qsa_gather_epoch_reuse &&
                  !d_dump.cuda_vmm_inplace_resize && !d_dump.wide_mmvq_cg_smemx &&
                  d_dump.mtp_draft_tier0_rows == 0 && !d_dump.ple_global_prefetch && d_dump.ple_win_stride == 0 &&
                  !d_dump.qsa_pair_q8 && !d_dump.cuda_qsa_pair_q8_f16pv && !d_dump.cuda_qsa_bscores_f16acc &&
                  !d_dump.cuda_qsa_score_bf16 &&
                  !d_dump.cuda_qsa_decoupled_prefill && d_dump.cuda_qsa_score_l2_cap_mib == 0 &&
                  !d_dump.cuda_qwen4_lazy_preload && !d_dump.cuda_gr_up_mbarrier_overlap &&
                  !d_dump.cuda_q8_ldsm_pipe64 && !d_dump.cuda_f32_small_tf32 && !d_dump.cuda_moe_kquant_dn_strip &&
                  !d_dump.nvfp4_gpu_group && !d_dump.nvfp4_down_scatter && !d_dump.nvfp4_swiglu_fuse &&
                  !d_dump.cuda_hybrid_cold && !d_dump.cuda_agg_coread_borrow &&
                  !d_dump.cuda_agg_bf16_r && d_dump.q8_prefill_grp == 0 && d_dump.cuda_agg_win_outer == 32768 &&
                  d_dump.default_solo_prompt_batch == 0);
            CHECK(count_active_cuda_tier_features(d_dump) == 27);

            CudaTierContext ctx_muse = ctx;
            ctx_muse.is_muse_glimmer = true;
            const CudaTierDefaults d_muse = cuda_tier_defaults(topo, ctx_muse, true);
            CHECK(!d_muse.prefill_q8_fuse && !d_muse.prefill_bf16_act && !d_muse.gr_norm_q8_fused &&
                  !d_muse.gr_q8_down_inject_pair && !d_muse.draft_graph && !d_muse.dense_q8_requant &&
                  !d_muse.dense_tc_skip_output_note && !d_muse.qsa_gather_epoch_reuse &&
                  !d_muse.cuda_vmm_inplace_resize && !d_muse.wide_mmvq_cg_smemx &&
                  d_muse.mtp_draft_tier0_rows == 0 && !d_muse.ple_global_prefetch && d_muse.ple_win_stride == 0 &&
                  !d_muse.qsa_pair_q8 && !d_muse.cuda_qsa_pair_q8_f16pv && !d_muse.cuda_qsa_bscores_f16acc &&
                  !d_muse.cuda_qsa_score_bf16 &&
                  !d_muse.cuda_qsa_decoupled_prefill && d_muse.cuda_qsa_score_l2_cap_mib == 0 &&
                  !d_muse.cuda_qwen4_lazy_preload && !d_muse.cuda_gr_up_mbarrier_overlap &&
                  !d_muse.cuda_q8_ldsm_pipe64 && !d_muse.cuda_f32_small_tf32 && !d_muse.cuda_moe_kquant_dn_strip &&
                  !d_muse.nvfp4_gpu_group && !d_muse.nvfp4_down_scatter && !d_muse.nvfp4_swiglu_fuse &&
                  !d_muse.cuda_hybrid_cold && !d_muse.cuda_agg_coread_borrow &&
                  !d_muse.cuda_agg_bf16_r && d_muse.q8_prefill_grp == 0 && d_muse.cuda_agg_win_outer == 32768 &&
                  d_muse.default_solo_prompt_batch == 0);
            CHECK(count_active_cuda_tier_features(d_muse) == 27);
            CHECK(defaults_equal(d_dump, d_muse));
        }

        // Hard anti-traps / holds MUST stay strictly false/0!
        CHECK(!d.cuda_bf16_wide_gemv);
        CHECK(!d.wide_fast_n32);
        CHECK(!d.bell_prearm);
        CHECK(!d.draft_screen);
        CHECK(!d.stage_lend_decode);
        CHECK(!d.demote_reclaim);
        CHECK(!d.cuda_indirect_graph);
        CHECK(!d.cuda_kv_cow);
        CHECK(!d.idx_pool_fp16);
        CHECK(!d.idx_pool_fp16_tc);
        CHECK(!d.cuda_moe_tiled);
        CHECK(!d.cuda_gpu_embed);
        CHECK(!d.q8_tma_bk64);
        CHECK(!d.cuda_step_r64);
        CHECK(!d.cuda_qsa_topk_v2);
        CHECK(!d.cuda_qsa_shared_pfx);
        CHECK(!d.cuda_draft_rows_graph);
        CHECK(!d.coalesce_warm_unread);      // Regresses partial-cache decode on 24 GiB SM89
        CHECK(!d.cuda_copy_seq_batch);
        CHECK(!d.cuda_moe_iq3s_tc);
        CHECK(!d.cpu_iq3_fast_vbmi);
        CHECK(!d.cuda_agg_async_stage);      // Regresses partial-cache prefill on 24 GiB SM89
        CHECK(!d.cuda_agg_async_overlap);    // Dead without cuda_agg_async_stage
        CHECK(!d.cuda_pinned_park);
        CHECK(d.cuda_pinned_park_mib == 0);
        CHECK(!d.cuda_agg_async_return);
        CHECK(!d.win_low_ram_policy);
        CHECK(d.win_pvm_stage == 0);
        CHECK(!d.align_cache_every);
        CHECK(d.default_prompt_batch == 0);
        CHECK(!d.win_read_cached_normal);
        CHECK(!d.win_persistent_mirror);
        CHECK(!d.win_tiered_cold_cache);
        CHECK(!d.cuda_bell_fast);
        CHECK(!d.cuda_q8_ldsm_pipe);

        // Dynamic batch / kv_block_cache gate for partial_writing_chunk:
        {
            CudaTierContext ctx_b0_kv = ctx;
            ctx_b0_kv.batch = 0;
            ctx_b0_kv.kv_block_cache = true;
            CHECK(cuda_tier_defaults(topo, ctx_b0_kv, true).partial_writing_chunk == 0);

            CudaTierContext ctx_b1_kv = ctx;
            ctx_b1_kv.batch = 1;
            ctx_b1_kv.kv_block_cache = true;
            CHECK(cuda_tier_defaults(topo, ctx_b1_kv, true).partial_writing_chunk == 0);

            CudaTierContext ctx_b2_nokv = ctx;
            ctx_b2_nokv.batch = 2;
            ctx_b2_nokv.kv_block_cache = false;
            const CudaTierDefaults d_b2_nokv = cuda_tier_defaults(topo, ctx_b2_nokv, true);
            CHECK(d_b2_nokv.partial_writing_chunk == 0);
            CHECK(d_b2_nokv.wide_fast_n32);
            CHECK(d_b2_nokv.cuda_bf16_wide_gemv);
            CHECK(!d_b2_nokv.cuda_batch_hk_seg);
            CHECK(count_active_cuda_tier_features(d_b2_nokv) == 58);

            CudaTierContext ctx_b2_kv = ctx;
            ctx_b2_kv.batch = 2;
            ctx_b2_kv.kv_block_cache = true;
            const CudaTierDefaults d_b2 = cuda_tier_defaults(topo, ctx_b2_kv, true);
            CHECK(d_b2.partial_writing_chunk == 4096);
            CHECK(d_b2.cuda_agg_win_outer == 32768);
            CHECK(d_b2.bulk_pin_cuda_agg_loan);
            CHECK(d_b2.wide_fast_n32);
            CHECK(d_b2.cuda_bf16_wide_gemv);
            CHECK(d_b2.cuda_batch_hk_seg);
            CHECK(d_b2.cuda_batch_hk_slab_pool);
            CHECK(d_b2.cuda_hk_opt_prefill);
            CHECK(count_active_cuda_tier_features(d_b2) == 62);
        }

        // Dynamic host RAM boundary gate (>= 48 GiB) for vram_reserve_cap_mib:
        {
            const CudaHwTopo topo_48g = make_sm89_24g_linux_topo(24 * kGiB, 48 * kGiB);
            const CudaHwTopo topo_48g_minus1 = make_sm89_24g_linux_topo(24 * kGiB, 48 * kGiB - 1);
            const CudaHwTopo topo_32g = make_sm89_24g_linux_topo(24 * kGiB, 32 * kGiB);
            CHECK(cuda_tier_defaults(topo_48g, ctx, true).vram_reserve_cap_mib == 768);
            CHECK(cuda_tier_defaults(topo_48g_minus1, ctx, true).vram_reserve_cap_mib == 0);
            const CudaTierDefaults d_32g = cuda_tier_defaults(topo_32g, ctx, true);
            CHECK(d_32g.vram_reserve_cap_mib == 0);
            CHECK(d_32g.batch_partial_gdn_ro);
            CHECK(d_32g.bulk_pin_cuda_agg_loan);
            CHECK(d_32g.cuda_moe_agg);
            CHECK(count_active_cuda_tier_features(d_32g) == 55);

            // Early defaults mirror the exact >= 48 GiB gate for vram_reserve_cap_mib (plus Track C prefill fusion/pb,
            // dense_tc_skip_output_note, and ple_global_prefetch strictly under !is_muse_glimmer && !dump).
            const CudaTierDefaults de_48g = cuda_tier_defaults_early(topo_48g, false, /*partial_cache_expected=*/true, true);
            CHECK(de_48g.vmm_big_pool && de_48g.dense_tc_skip_output_note && de_48g.ple_global_prefetch &&
                  de_48g.vram_reserve_cap_mib == 768 && de_48g.prefill_q8_fuse && de_48g.prefill_bf16_act &&
                  de_48g.gr_norm_q8_fused && de_48g.gr_q8_down_inject_pair && de_48g.default_solo_prompt_batch == 2048);
            CHECK(count_active_cuda_tier_features(de_48g) == 9);
            const CudaTierDefaults de_48m1 = cuda_tier_defaults_early(topo_48g_minus1, false, /*partial_cache_expected=*/true, true);
            CHECK(de_48m1.vmm_big_pool && de_48m1.dense_tc_skip_output_note && de_48m1.ple_global_prefetch &&
                  de_48m1.vram_reserve_cap_mib == 0 && de_48m1.prefill_q8_fuse && de_48m1.prefill_bf16_act &&
                  de_48m1.gr_norm_q8_fused && de_48m1.gr_q8_down_inject_pair && de_48m1.default_solo_prompt_batch == 2048);
            CHECK(count_active_cuda_tier_features(de_48m1) == 8);
            const CudaTierDefaults de_32g = cuda_tier_defaults_early(topo_32g, false, /*partial_cache_expected=*/true, true);
            CHECK(de_32g.vmm_big_pool && de_32g.dense_tc_skip_output_note && de_32g.ple_global_prefetch &&
                  de_32g.vram_reserve_cap_mib == 0 && de_32g.prefill_q8_fuse && de_32g.prefill_bf16_act &&
                  de_32g.gr_norm_q8_fused && de_32g.gr_q8_down_inject_pair && de_32g.default_solo_prompt_batch == 2048);
            CHECK(count_active_cuda_tier_features(de_32g) == 8);
            const CudaTierDefaults de_dump = cuda_tier_defaults_early(
                topo_48g, false, /*partial_cache_expected=*/true, true, true, false, false, false, /*dump=*/true);
            CHECK(de_dump.vmm_big_pool && !de_dump.dense_tc_skip_output_note && !de_dump.ple_global_prefetch &&
                  !de_dump.gr_norm_q8_fused && de_dump.vram_reserve_cap_mib == 768);
            CHECK(count_active_cuda_tier_features(de_dump) == 2);
            const CudaTierDefaults de_muse = cuda_tier_defaults_early(
                topo_48g, false, /*partial_cache_expected=*/true, true, true, false, /*is_muse_glimmer=*/true);
            CHECK(de_muse.vmm_big_pool && !de_muse.dense_tc_skip_output_note && !de_muse.ple_global_prefetch &&
                  !de_muse.gr_norm_q8_fused && de_muse.vram_reserve_cap_mib == 768);
            CHECK(count_active_cuda_tier_features(de_muse) == 2);
            CHECK(defaults_equal(de_dump, de_muse));
        }

        // autotune=false returns "off" and exact baseline (disabling all features cleanly).
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
        const CudaTierDefaults d_off = cuda_tier_defaults(topo, ctx, false);
        CHECK(!d_off.vmm_big_pool && !d_off.bell_spin_backoff && !d_off.fast_topp &&
              !d_off.lazy_kv_compact && !d_off.cuda_canon_wkey && !d_off.gpu_topk &&
              !d_off.cuda_gr_planes_mma && !d_off.cuda_draft_graph && !d_off.draft_graph &&
              !d_off.cuda_gr_prefill_opt && !d_off.q8p_wide_tc && !d_off.dense_q8_requant &&
              !d_off.dense_tc_skip_output_note && !d_off.qsa_gather_epoch_reuse &&
              !d_off.cuda_vmm_inplace_resize && !d_off.wide_mmvq_cg_smemx && d_off.mtp_draft_tier0_rows == 0 &&
              !d_off.cuda_moe_agg && !d_off.cuda_moe_kquant_tc && !d_off.bulk_pin_mirror &&
              !d_off.batch_partial_gdn_ro && !d_off.bulk_pin_cuda_agg_loan && d_off.vram_reserve_cap_mib == 0 &&
              !d_off.qsa_pair_q8 && !d_off.cuda_qsa_pair_q8_f16pv && !d_off.cuda_qsa_bscores_f16acc &&
              !d_off.cuda_qsa_score_bf16 &&
              !d_off.cuda_qsa_decoupled_prefill && d_off.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_off.cuda_qwen4_lazy_preload && !d_off.cuda_gr_up_mbarrier_overlap &&
              !d_off.cuda_q8_ldsm_pipe64 && !d_off.cuda_f32_small_tf32 && !d_off.cuda_moe_kquant_dn_strip &&
              !d_off.nvfp4_gpu_group && !d_off.nvfp4_down_scatter && !d_off.nvfp4_swiglu_fuse &&
              !d_off.cuda_hybrid_cold && !d_off.cuda_agg_coread_borrow &&
              !d_off.cuda_agg_bf16_r);
        CHECK(count_active_cuda_tier_features(d_off) == 0);
        CHECK(defaults_equal(d_off, baseline));

        // Explicit per-switch env rollback (=0) disables promoted flags on sm89-24g-linux-partial.
        CHECK(resolve_cuda_gpu_topk_enabled(nullptr, d.gpu_topk));
        CHECK(resolve_cuda_gpu_topk_enabled("", d.gpu_topk));
        CHECK(!resolve_cuda_gpu_topk_enabled("0", d.gpu_topk));
        CHECK(!resolve_cuda_gpu_topk_enabled(nullptr, d_off.gpu_topk));

        CHECK(resolve_cuda_gr_planes_mma_enabled(nullptr, d.cuda_gr_planes_mma));
        CHECK(resolve_cuda_gr_planes_mma_enabled("", d.cuda_gr_planes_mma));
        CHECK(!resolve_cuda_gr_planes_mma_enabled("0", d.cuda_gr_planes_mma));
        CHECK(!resolve_cuda_gr_planes_mma_enabled(nullptr, d_off.cuda_gr_planes_mma));

        CHECK(resolve_cuda_draft_graph_enabled(nullptr, d.cuda_draft_graph));
        CHECK(resolve_cuda_draft_graph_enabled("", d.cuda_draft_graph));
        CHECK(!resolve_cuda_draft_graph_enabled("0", d.cuda_draft_graph));
        CHECK(!resolve_cuda_draft_graph_enabled(nullptr, d_off.cuda_draft_graph));

        auto resolve_q8p_wide_tc = [](const char* raw, bool tier_default) noexcept {
            return (raw && *raw) ? (raw[0] != '0') : tier_default;
        };
        CHECK(resolve_q8p_wide_tc(nullptr, d.q8p_wide_tc));
        CHECK(resolve_q8p_wide_tc("", d.q8p_wide_tc));
        CHECK(!resolve_q8p_wide_tc("0", d.q8p_wide_tc));
        CHECK(!resolve_q8p_wide_tc(nullptr, d_off.q8p_wide_tc));

        auto resolve_gr_prefill_opt = [](const char* raw, bool tier_default) noexcept {
            return (raw && *raw) ? (std::strcmp(raw, "1") == 0) : tier_default;
        };
        CHECK(resolve_gr_prefill_opt(nullptr, d.cuda_gr_prefill_opt));
        CHECK(resolve_gr_prefill_opt("", d.cuda_gr_prefill_opt));
        CHECK(!resolve_gr_prefill_opt("0", d.cuda_gr_prefill_opt));
        CHECK(!resolve_gr_prefill_opt(nullptr, d_off.cuda_gr_prefill_opt));

        CHECK(format_cuda_tier_precision_switches(d, [](const char*) noexcept -> const char* { return nullptr; }) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "q8_prefill_grp=256,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_NVFP4_SWIGLU_FUSE") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
                    "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_NVFP4_DOWN_SCATTER") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
                    "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_NVFP4_GPU_GROUP") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
                    "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_CUDA_MOE_KQUANT_TC") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
                    "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,prefill_bf16_act,q8_prefill_grp=256,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_Q8P_WIDE_TC") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
                    "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
                    "q8_prefill_grp=256,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
                    "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_CUDA_GR_PLANES_MMA") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,q8p_wide_tc,dense_q8_requant,"
                    "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_CUDA_PREFILL_FUSE_Q8P") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
                    "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,q8_prefill_grp=256,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                  return std::strcmp(k, "STRATA_POLY_Q8_PREFILL_GRP") == 0 ? "0" : nullptr;
              }) == "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
                    "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
                    "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d_off, [](const char*) noexcept -> const char* { return nullptr; })
                  .empty());

        // Early defaults on sm89-24g-linux partial (>=48 GiB): vmm_big_pool + dense_tc_skip_output_note +
        // ple_global_prefetch (call sites gate on ple_direct_) + vram_reserve_cap_mib=768 + Track C prefill
        // fusion (4) + default_solo_prompt_batch=2048 (gated by allow_early_mtp_q8; KV-aware resolver holds
        // partial-cache models at pb=1024 while allowing resident Qwen4-NVFP4 @ 64K to promote).
        const CudaTierDefaults de_part = cuda_tier_defaults_early(topo, false, /*partial_cache_expected=*/true, true);
        CHECK(de_part.vmm_big_pool);
        CHECK(de_part.dense_tc_skip_output_note);
        CHECK(de_part.ple_global_prefetch);
        CHECK(de_part.vram_reserve_cap_mib == 768);
        CHECK(de_part.prefill_q8_fuse);
        CHECK(de_part.prefill_bf16_act);
        CHECK(de_part.gr_norm_q8_fused);
        CHECK(de_part.gr_q8_down_inject_pair);
        CHECK(de_part.default_solo_prompt_batch == 2048);
        CHECK(!de_part.auto_ple_direct);
        CHECK(!de_part.batch_partial_gdn_ro);
        CHECK(!de_part.bulk_pin_cuda_agg_loan);
        CHECK(!de_part.gpu_topk);
        CHECK(!de_part.cuda_gr_planes_mma);
        CHECK(!de_part.cuda_draft_graph);
        CHECK(!de_part.cuda_gr_prefill_opt);
        CHECK(!de_part.q8p_wide_tc);
        CHECK(!de_part.cuda_moe_agg);
        CHECK(!de_part.cuda_moe_kquant_tc);
        CHECK(!de_part.bulk_pin_mirror);
        CHECK(!de_part.bulk_pin_hot_rank);
        CHECK(!de_part.direct_bulk_swap);
        CHECK(!de_part.stage_rest_coalesce);
        CHECK(!de_part.coalesce_warm_unread);
        CHECK(!de_part.bco_cold_prefix_split);
        CHECK(!de_part.cuda_agg_bco);
        CHECK(!de_part.bco_multi_wave);
        CHECK(!de_part.cuda_kv_cow);
        CHECK(!de_part.cuda_pinned_park);
        CHECK(de_part.cuda_pinned_park_mib == 0);
        CHECK(!de_part.align_cache_every);
        CHECK(de_part.default_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_part) == 9);
        const CudaTierDefaults de_part_b4_hk = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/true, true, true, false, false, false, false, -1, -1,
            /*batch=*/4, /*kv_block_cache=*/true);
        CHECK(de_part_b4_hk.cuda_batch_hk_seg);
        CHECK(de_part_b4_hk.cuda_batch_hk_slab_pool);
        CHECK(de_part_b4_hk.cuda_hk_opt_prefill);
        CHECK(count_active_cuda_tier_features(de_part_b4_hk) == 12);
        const CudaTierDefaults de_part_b4_nokv = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/true, true, true, false, false, false, false, -1, -1,
            /*batch=*/4, /*kv_block_cache=*/false);
        CHECK(!de_part_b4_nokv.cuda_batch_hk_seg);
        const CudaTierDefaults de_part_no_mtp = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/true, true, /*allow_early_mtp_q8=*/false);
        CHECK(de_part_no_mtp.dense_tc_skip_output_note && de_part_no_mtp.ple_global_prefetch &&
              de_part_no_mtp.prefill_q8_fuse && de_part_no_mtp.prefill_bf16_act &&
              de_part_no_mtp.gr_norm_q8_fused && de_part_no_mtp.gr_q8_down_inject_pair &&
              de_part_no_mtp.default_solo_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_part_no_mtp) == 8);
        const CudaTierDefaults de_part_dump = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/true, true, true, false, false, false, /*dump=*/true);
        CHECK(!de_part_dump.dense_tc_skip_output_note && !de_part_dump.ple_global_prefetch &&
              !de_part_dump.prefill_q8_fuse && !de_part_dump.prefill_bf16_act &&
              !de_part_dump.gr_norm_q8_fused && !de_part_dump.gr_q8_down_inject_pair &&
              de_part_dump.default_solo_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_part_dump) == 2);
        const CudaTierDefaults de_part_muse = cuda_tier_defaults_early(
            topo, false, /*partial_cache_expected=*/true, true, true, false, /*is_muse_glimmer=*/true);
        CHECK(!de_part_muse.dense_tc_skip_output_note && !de_part_muse.ple_global_prefetch &&
              !de_part_muse.prefill_q8_fuse && !de_part_muse.prefill_bf16_act &&
              !de_part_muse.gr_norm_q8_fused && !de_part_muse.gr_q8_down_inject_pair &&
              de_part_muse.default_solo_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_part_muse) == 2);
        CHECK(defaults_equal(de_part_dump, de_part_muse));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, true, false), baseline));
    }

    // 4b. Verified sm89-16g-wddm-32g (Windows 11 RTX 4060 Ti 16 GiB WDDM, !all_cached, !split)
    {
        const CudaHwTopo topo = make_sm89_16g_wddm_topo();  // 16 GiB VRAM, 32 GiB RAM
        CudaTierContext ctx{};
        ctx.all_cached = false;
        ctx.split = false;

        CHECK(is_cuda_sm89_16g_wddm_hw(topo));
        CHECK(is_cuda_sm89_16g_wddm_tier(topo, ctx));
        CHECK(is_cuda_sm89_16g_wddm_early(topo, false, true));
        CHECK(!is_cuda_sm89_16g_wddm_early(topo, false, false));
        CHECK(!is_cuda_sm89_16g_wddm_early(topo, true, true));
        CHECK(!is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm120_8g_wddm_16g_tier(topo, ctx, true));
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(!is_cuda_sm121_gb10_128g_uma_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm89-16g-wddm-32g") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        // Exact 58 active fields at batch=0, ple_direct=false, avx512=false
        // (partial_writing_chunk stays 0 until batch >= 2 && kv_block_cache;
        // auto_ple_direct / ple_global_prefetch / ple_win_stride gate on ctx.ple_direct):
        CHECK(d.win_read_ahead_default == 0);
        CHECK(d.vmm_big_pool);
        CHECK(d.bell_spin_backoff);
        CHECK(d.fast_topp);
        CHECK(d.lazy_kv_compact);
        CHECK(d.cuda_canon_wkey);
        CHECK(d.gpu_topk);
        CHECK(d.cuda_draft_graph);
        CHECK(d.draft_graph);
        CHECK(d.cuda_gr_planes_mma);
        CHECK(d.q8p_wide_tc);
        CHECK(d.cuda_gr_prefill_opt);
        CHECK(d.dense_q8_requant);
        CHECK(d.dense_tc_skip_output_note);
        CHECK(d.gr_norm_q8_fused);
        CHECK(d.gr_q8_down_inject_pair);
        CHECK(d.qsa_gather_epoch_reuse);
        CHECK(d.stage_rest_coalesce);
        CHECK(d.host_ram_guard_opt);
        CHECK(d.cuda_vmm_inplace_resize);
        CHECK(d.win_read_cached_normal);
        CHECK(d.win_persistent_mirror);
        CHECK(d.cuda_moe_agg);
        CHECK(d.cuda_moe_kquant_tc);
        CHECK(d.cuda_agg_ring_stage == 3);
        CHECK(d.cuda_agg_ring_stage_cap_mib == 192);
        CHECK(d.cuda_agg_win_outer == 65536);
        CHECK(d.cuda_agg_bf16_r);
        CHECK(d.cuda_agg_embed_bcast);
        CHECK(d.cuda_agg_async_return);
        CHECK(d.cuda_agg_async_return_min_tokens == 32768);
        CHECK(d.cuda_agg_defer_save);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.cuda_agg_bco);
        CHECK(d.bco_multi_wave);
        CHECK(d.partial_writing_chunk == 0);
        CHECK(d.batch_partial_gdn_ro);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.mtp_draft_tier0_rows == 40960);
        CHECK(d.cuda_bell_fast);
        CHECK(d.bell_prearm);
        CHECK(d.nvfp4_gpu_group);
        CHECK(d.nvfp4_down_scatter);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(d.prefill_q8_fuse);
        CHECK(d.prefill_bf16_act);
        CHECK(d.qsa_pair_q8);
        CHECK(d.qsa_pair_nvfp4);
        CHECK(d.cuda_qsa_topk_v2);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(d.cuda_qsa_pair_q8_f16pv);
        CHECK(d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_gr_up_mbarrier_overlap);
        CHECK(d.cuda_qwen4_lazy_preload);
        CHECK(d.cuda_q8_ldsm_pipe64);
        CHECK(d.cuda_f32_small_tf32);
        CHECK(d.nvfp4_fast);
        CHECK(count_active_cuda_tier_features(d) == 58);

        // Explicit negative checks on EVERY held-OFF / regressive / resident-only / conditionally-gated field:
        CHECK(d.win_mirror_default == -1);
        CHECK(!d.bulk_pin_mirror);
        CHECK(!d.bulk_pin_hot_rank);
        CHECK(!d.direct_bulk_swap);
        CHECK(!d.bulk_pin_cuda_agg_loan);
        CHECK(!d.cuda_window_full_graph);
        CHECK(!d.cuda_shexp_side_overlap);
        CHECK(!d.cuda_agg_async_stage);
        CHECK(!d.cuda_agg_async_overlap);
        CHECK(!d.stage_lend_decode);
        CHECK(!d.demote_reclaim);
        CHECK(!d.wide_fast_n32);
        CHECK(!d.idx_pool_fp16);
        CHECK(!d.idx_pool_fp16_tc);
        CHECK(d.draft_cache_boost == 0.0f);
        CHECK(d.q8_prefill_grp == 0);
        CHECK(!d.q8_tma_bk64);
        CHECK(d.vram_reserve_cap_mib == 0);
        CHECK(!d.cuda_moe_iq3s_tc);
        CHECK(!d.cpu_iq3_fast_vbmi);
        CHECK(!d.win_tiered_cold_cache);
        CHECK(!d.cpu_nvfp4_avx512);     // Gated on topo.cpu_has_avx512_vnni
        CHECK(!d.cuda_kv_cow);
        CHECK(!d.coalesce_warm_unread);
        CHECK(!d.win_low_ram_policy);
        CHECK(!d.cuda_pinned_park);
        CHECK(d.cuda_pinned_park_mib == 0);
        CHECK(d.win_pvm_stage == 0);
        CHECK(d.pinned_row_ring_mib == 0);
        CHECK(!d.auto_ple_direct);      // Gated on ctx.ple_direct
        CHECK(d.auto_ple_direct_min_mib == 0);
        CHECK(!d.ple_global_prefetch);  // Gated on ctx.ple_direct
        CHECK(d.ple_win_stride == 0);   // Gated on ctx.ple_direct
        CHECK(!d.hc_fp8_gr_opt);
        CHECK(!d.hc_fp8_up_tc);
        CHECK(!d.cuda_batch_mtp_auto);  // Gated on ctx.batch >= 2
        CHECK(d.cuda_batch_mtp_k_mode == 0);

        // Conditional hardware/context gates on sm89-16g-wddm-32g:
        // - cpu_nvfp4_avx512 follows topo.cpu_has_avx512_vnni
        // - auto_ple_direct / ple_global_prefetch / ple_win_stride follow ctx.ple_direct
        // - unmeasured switches (cpu_iq3_fast_vbmi, hc_fp8_*) stay strictly OFF.
        {
            CudaHwTopo topo_avx = topo;
            topo_avx.cpu_has_avx512_vnni = true;
            const CudaTierDefaults d_avx_only = cuda_tier_defaults(topo_avx, ctx, true);
            CHECK(d_avx_only.cpu_nvfp4_avx512);
            CHECK(!d_avx_only.cpu_iq3_fast_vbmi);
            CHECK(!d_avx_only.auto_ple_direct);
            CHECK(!d_avx_only.ple_global_prefetch);
            CHECK(d_avx_only.ple_win_stride == 0);
            CHECK(count_active_cuda_tier_features(d_avx_only) == 59);

            CudaTierContext ctx_ple = ctx;
            ctx_ple.ple_direct = true;
            const CudaTierDefaults d_ple_only = cuda_tier_defaults(topo, ctx_ple, true);
            CHECK(!d_ple_only.cpu_nvfp4_avx512);
            CHECK(d_ple_only.auto_ple_direct);
            CHECK(d_ple_only.auto_ple_direct_min_mib == 0);
            CHECK(d_ple_only.ple_global_prefetch);
            CHECK(d_ple_only.ple_win_stride == -1);
            CHECK(count_active_cuda_tier_features(d_ple_only) == 61);

            CudaTierContext ctx_extra = ctx_ple;
            ctx_extra.hc_fp8 = true;
            ctx_extra.is_muse_glimmer = false;
            ctx_extra.dump = false;
            const CudaTierDefaults d_extra = cuda_tier_defaults(topo_avx, ctx_extra, true);
            CHECK(d_extra.auto_ple_direct);
            CHECK(d_extra.cuda_bell_fast);
            CHECK(d_extra.bell_prearm);
            CHECK(d_extra.cpu_nvfp4_avx512);
            CHECK(!d_extra.cpu_iq3_fast_vbmi);
            CHECK(d_extra.ple_global_prefetch);
            CHECK(d_extra.ple_win_stride == -1);
            CHECK(!d_extra.hc_fp8_gr_opt);
            CHECK(!d_extra.hc_fp8_up_tc);
            CHECK(!d_extra.muse_nvfp4_d128);
            CHECK(d_extra.nvfp4_gpu_group && d_extra.nvfp4_down_scatter && d_extra.nvfp4_swiglu_fuse);
            CHECK(d_extra.cuda_qsa_bscores_f16acc);
            CHECK(d_extra.cuda_qsa_score_bf16);
            CHECK(d_extra.cuda_agg_async_return);
            CHECK(d_extra.cuda_agg_async_return_min_tokens == 32768);
            CHECK(d_extra.cuda_gr_up_mbarrier_overlap);
            CHECK(d_extra.cuda_qwen4_lazy_preload);
            CHECK(d_extra.cuda_q8_ldsm_pipe64);
            CHECK(d_extra.cuda_f32_small_tf32);
            CHECK(!d_extra.cuda_agg_bf16_r);
            CHECK(d_extra.cuda_agg_win_outer == 18432);
            CHECK(count_active_cuda_tier_features(d_extra) == 61);

            // AUTOTUNE=0 rolls back ALL of them (even with AVX-512 VNNI + ple_direct) to exact baseline.
            const CudaTierDefaults d_extra_off = cuda_tier_defaults(topo_avx, ctx_extra, false);
            CHECK(!d_extra_off.auto_ple_direct && !d_extra_off.cuda_bell_fast && !d_extra_off.bell_prearm);
            CHECK(!d_extra_off.cpu_nvfp4_avx512 && !d_extra_off.ple_global_prefetch && d_extra_off.ple_win_stride == 0);
            CHECK(!d_extra_off.cuda_f32_small_tf32 && !d_extra_off.cuda_agg_bf16_r &&
                  !d_extra_off.cuda_qsa_score_bf16 && !d_extra_off.cuda_agg_async_return &&
                  d_extra_off.cuda_agg_async_return_min_tokens == 0 && d_extra_off.cuda_agg_win_outer == 0);
            CHECK(count_active_cuda_tier_features(d_extra_off) == 0);
            CHECK(defaults_equal(d_extra_off, baseline));
        }

        // Strict !ctx.is_muse_glimmer and !ctx.dump gates on the NVFP4 + prefill fuse + QSA + preload + TF32/BF16-r defaults:
        CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_muse = cuda_tier_defaults(topo, ctx_muse, true);
        CHECK(!d_muse.nvfp4_gpu_group);
        CHECK(!d_muse.nvfp4_down_scatter);
        CHECK(!d_muse.nvfp4_swiglu_fuse);
        CHECK(!d_muse.prefill_q8_fuse && !d_muse.prefill_bf16_act && !d_muse.cuda_qwen4_lazy_preload);
        CHECK(!d_muse.qsa_pair_q8 && !d_muse.qsa_pair_nvfp4 && !d_muse.cuda_qsa_topk_v2 &&
              !d_muse.cuda_qsa_decoupled_prefill && d_muse.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_muse.cuda_qsa_pair_q8_f16pv && !d_muse.cuda_qsa_pair_nvfp4_f16pv &&
              !d_muse.cuda_qsa_bscores_f16acc && !d_muse.cuda_qsa_score_bf16);
        CHECK(!d_muse.cuda_agg_async_return && d_muse.cuda_agg_async_return_min_tokens == 0);
        CHECK(!d_muse.muse_nvfp4_d128);
        CHECK(!d_muse.cuda_window_full_graph && !d_muse.cuda_shexp_side_overlap);
        CHECK(d_muse.win_persistent_mirror);
        CHECK(d_muse.wide_mmvq_cg_smemx);
        CHECK(!d_muse.cuda_gr_up_mbarrier_overlap);
        CHECK(!d_muse.cuda_q8_ldsm_pipe64);
        CHECK(!d_muse.cuda_f32_small_tf32);
        CHECK(!d_muse.cuda_agg_bf16_r);
        CHECK(d_muse.cuda_agg_win_outer == 18432);
        CHECK(count_active_cuda_tier_features(d_muse) == 37);

        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(topo, ctx_dump, true);
        CHECK(!d_dump.nvfp4_gpu_group);
        CHECK(!d_dump.nvfp4_down_scatter);
        CHECK(!d_dump.nvfp4_swiglu_fuse);
        CHECK(!d_dump.prefill_q8_fuse && !d_dump.prefill_bf16_act && !d_dump.cuda_qwen4_lazy_preload);
        CHECK(!d_dump.qsa_pair_q8 && !d_dump.qsa_pair_nvfp4 && !d_dump.cuda_qsa_topk_v2 &&
              !d_dump.cuda_qsa_decoupled_prefill && d_dump.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_dump.cuda_qsa_pair_q8_f16pv && !d_dump.cuda_qsa_pair_nvfp4_f16pv &&
              !d_dump.cuda_qsa_bscores_f16acc && !d_dump.cuda_qsa_score_bf16);
        CHECK(!d_dump.cuda_agg_async_return && d_dump.cuda_agg_async_return_min_tokens == 0);
        CHECK(!d_dump.cuda_window_full_graph && !d_dump.cuda_shexp_side_overlap);
        CHECK(d_dump.win_persistent_mirror);
        CHECK(!d_dump.wide_mmvq_cg_smemx);
        CHECK(!d_dump.cuda_gr_up_mbarrier_overlap);
        CHECK(!d_dump.cuda_q8_ldsm_pipe64);
        CHECK(!d_dump.cuda_f32_small_tf32);
        CHECK(!d_dump.cuda_agg_bf16_r);
        CHECK(d_dump.cuda_agg_win_outer == 18432);
        CHECK(count_active_cuda_tier_features(d_dump) == 36);

        // Dynamic partial_writing_chunk & cuda_batch_mtp_auto gates:
        // - partial_writing_chunk: active iff batch >= 2 && kv_block_cache
        // - cuda_batch_mtp_auto: active iff !is_muse_glimmer && !dump && batch >= 2 (1-step only: cuda_batch_mtp_k_mode == 0)
        {
            CudaTierContext ctx_b0_kv = ctx;
            ctx_b0_kv.batch = 0;
            ctx_b0_kv.kv_block_cache = true;
            const CudaTierDefaults d_b0 = cuda_tier_defaults(topo, ctx_b0_kv, true);
            CHECK(d_b0.partial_writing_chunk == 0);
            CHECK(!d_b0.cuda_batch_mtp_auto);
            CHECK(d_b0.cuda_batch_mtp_k_mode == 0);
            CHECK(d_b0.win_persistent_mirror);
            CHECK(!d_b0.direct_bulk_swap);
            CHECK(count_active_cuda_tier_features(d_b0) == 58);

            CudaTierContext ctx_b1_kv = ctx;
            ctx_b1_kv.batch = 1;
            ctx_b1_kv.kv_block_cache = true;
            const CudaTierDefaults d_b1 = cuda_tier_defaults(topo, ctx_b1_kv, true);
            CHECK(d_b1.partial_writing_chunk == 0);
            CHECK(!d_b1.cuda_batch_mtp_auto);
            CHECK(d_b1.cuda_batch_mtp_k_mode == 0);
            CHECK(d_b1.win_persistent_mirror);
            CHECK(!d_b1.direct_bulk_swap);
            CHECK(count_active_cuda_tier_features(d_b1) == 58);

            CudaTierContext ctx_b2_nokv = ctx;
            ctx_b2_nokv.batch = 2;
            ctx_b2_nokv.kv_block_cache = false;
            const CudaTierDefaults d_b2_nokv = cuda_tier_defaults(topo, ctx_b2_nokv, true);
            CHECK(d_b2_nokv.partial_writing_chunk == 0);
            CHECK(d_b2_nokv.cuda_batch_mtp_auto);
            CHECK(d_b2_nokv.cuda_batch_mtp_k_mode == 0);
            CHECK(d_b2_nokv.win_persistent_mirror);
            CHECK(!d_b2_nokv.direct_bulk_swap);
            CHECK(count_active_cuda_tier_features(d_b2_nokv) == 59);

            CudaTierContext ctx_b2_kv = ctx;
            ctx_b2_kv.batch = 2;
            ctx_b2_kv.kv_block_cache = true;
            const CudaTierDefaults d_b2 = cuda_tier_defaults(topo, ctx_b2_kv, true);
            CHECK(d_b2.partial_writing_chunk == 4096);
            CHECK(d_b2.cuda_batch_mtp_auto);
            CHECK(d_b2.cuda_batch_mtp_k_mode == 0);
            CHECK(d_b2.win_persistent_mirror);
            CHECK(!d_b2.direct_bulk_swap);
            CHECK(count_active_cuda_tier_features(d_b2) == 60);

            // Atomic rollback via autotune=false at full batch context.
            CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx_b2_kv, false), "off") == 0);
            const CudaTierDefaults d_b2_off = cuda_tier_defaults(topo, ctx_b2_kv, false);
            CHECK(!d_b2_off.win_persistent_mirror && !d_b2_off.direct_bulk_swap);
            CHECK(!d_b2_off.auto_ple_direct && !d_b2_off.cuda_bell_fast && !d_b2_off.bell_prearm);
            CHECK(!d_b2_off.cuda_batch_mtp_auto && d_b2_off.cuda_batch_mtp_k_mode == 0);
            CHECK(count_active_cuda_tier_features(d_b2_off) == 0);
            CHECK(defaults_equal(d_b2_off, baseline));
        }

        // VRAM [14 GiB, 18 GiB] and host RAM >= 28 GiB exact boundary checks.
        {
            for (uint64_t ok_vram : {14 * kGiB, 16 * kGiB, 18 * kGiB}) {
                const CudaHwTopo ok_t = make_sm89_16g_wddm_topo(ok_vram, 32 * kGiB);
                CHECK(is_cuda_sm89_16g_wddm_hw(ok_t));
                CHECK(is_cuda_sm89_16g_wddm_tier(ok_t, ctx));
                CHECK(is_cuda_sm89_16g_wddm_early(ok_t, false, true));
                CHECK(std::strcmp(cuda_tier_profile_name(ok_t, ctx, true), "sm89-16g-wddm-32g") == 0);
                CHECK(defaults_equal(cuda_tier_defaults(ok_t, ctx, true), d));
            }
            for (uint64_t bad_vram : {12 * kGiB, 14 * kGiB - 1, 18 * kGiB + 1, 20 * kGiB, 24 * kGiB}) {
                const CudaHwTopo bad_t = make_sm89_16g_wddm_topo(bad_vram, 32 * kGiB);
                CHECK(!is_cuda_sm89_16g_wddm_hw(bad_t));
                CHECK(!is_cuda_sm89_16g_wddm_tier(bad_t, ctx));
                CHECK(!is_cuda_sm89_16g_wddm_early(bad_t, false, true));
                CHECK(std::strcmp(cuda_tier_profile_name(bad_t, ctx, true), "baseline") == 0);
                CHECK(defaults_equal(cuda_tier_defaults(bad_t, ctx, true), baseline));
                CHECK(defaults_equal(cuda_tier_defaults_early(bad_t, false, true, true), baseline));
            }
            {
                const CudaHwTopo ram_28g = make_sm89_16g_wddm_topo(16 * kGiB, 28 * kGiB);
                CHECK(is_cuda_sm89_16g_wddm_hw(ram_28g));
                CHECK(is_cuda_sm89_16g_wddm_tier(ram_28g, ctx));
                CHECK(is_cuda_sm89_16g_wddm_early(ram_28g, false, true));
                CHECK(std::strcmp(cuda_tier_profile_name(ram_28g, ctx, true), "sm89-16g-wddm-32g") == 0);
                CHECK(defaults_equal(cuda_tier_defaults(ram_28g, ctx, true), d));
            }
            for (uint64_t bad_ram : {16 * kGiB, 28 * kGiB - 1}) {
                const CudaHwTopo bad_t = make_sm89_16g_wddm_topo(16 * kGiB, bad_ram);
                CHECK(!is_cuda_sm89_16g_wddm_hw(bad_t));
                CHECK(!is_cuda_sm89_16g_wddm_tier(bad_t, ctx));
                CHECK(!is_cuda_sm89_16g_wddm_early(bad_t, false, true));
                CHECK(std::strcmp(cuda_tier_profile_name(bad_t, ctx, true), "baseline") == 0);
                CHECK(defaults_equal(cuda_tier_defaults(bad_t, ctx, true), baseline));
                CHECK(defaults_equal(cuda_tier_defaults_early(bad_t, false, true, true), baseline));
            }
        }

        // Early defaults checks: 8 non-Muse/non-dump early fields (6 under Muse/--dump) when partial_cache_expected && !split.
        {
            const CudaTierDefaults de = cuda_tier_defaults_early(topo, /*split=*/false,
                                                                 /*partial_cache_expected=*/true, /*autotune=*/true);
            CHECK(de.win_read_ahead_default == 0);
            CHECK(de.vmm_big_pool);
            CHECK(de.dense_tc_skip_output_note);
            CHECK(de.gr_norm_q8_fused);
            CHECK(de.auto_ple_direct);
            CHECK(de.auto_ple_direct_min_mib == 0);
            CHECK(de.ple_global_prefetch);
            CHECK(de.prefill_q8_fuse);
            CHECK(de.prefill_bf16_act);
            CHECK(!de.cuda_qwen4_lazy_preload);
            CHECK(count_active_cuda_tier_features(de) == 8);
            const CudaTierDefaults de_muse = cuda_tier_defaults_early(
                topo, false, true, true, true, false, /*is_muse_glimmer=*/true, false, /*dump=*/false);
            CHECK(!de_muse.prefill_q8_fuse && !de_muse.prefill_bf16_act && !de_muse.cuda_qwen4_lazy_preload);
            CHECK(count_active_cuda_tier_features(de_muse) == 6);
            const CudaTierDefaults de_dump = cuda_tier_defaults_early(
                topo, false, true, true, true, false, /*is_muse_glimmer=*/false, false, /*dump=*/true);
            CHECK(!de_dump.prefill_q8_fuse && !de_dump.prefill_bf16_act && !de_dump.cuda_qwen4_lazy_preload);
            CHECK(count_active_cuda_tier_features(de_dump) == 6);
            // Post-cache & Win8G-only fields stay strictly baseline during early phase.
            CHECK(de.win_mirror_default == -1);
            CHECK(de.draft_cache_boost == 0.0f);
            CHECK(!de.idx_pool_fp16 && !de.idx_pool_fp16_tc);
            CHECK(!de.demote_reclaim && !de.stage_lend_decode);
            CHECK(!de.cuda_moe_agg && !de.cuda_moe_kquant_tc);
            CHECK(de.cuda_agg_ring_stage == 0 && de.cuda_agg_ring_stage_cap_mib == 0 && de.cuda_agg_win_outer == 0);
            CHECK(!de.cuda_f32_small_tf32 && !de.cuda_agg_bf16_r && !de.cuda_qsa_score_bf16 &&
                  !de.cuda_agg_async_return && de.cuda_agg_async_return_min_tokens == 0);
            CHECK(!de.bulk_pin_mirror && !de.cuda_vmm_inplace_resize && !de.win_read_cached_normal);
            CHECK(!de.win_persistent_mirror && !de.direct_bulk_swap);
            CHECK(!de.bco_cold_prefix_split && !de.cuda_agg_bco && !de.bco_multi_wave);
            CHECK(!de.batch_partial_gdn_ro && de.partial_writing_chunk == 0 && de.mtp_draft_tier0_rows == 0);
            CHECK(!de.cuda_bell_fast && !de.bell_prearm && !de.cpu_nvfp4_avx512 && de.ple_win_stride == 0);
            CHECK(!de.nvfp4_gpu_group && !de.nvfp4_down_scatter && !de.nvfp4_swiglu_fuse);
            CHECK(!de.cuda_window_full_graph && !de.cuda_shexp_side_overlap);
            CHECK(de.vram_reserve_cap_mib == 0);

            // partial_cache_expected == false, split == true, autotune == false -> exact baseline (count == 0).
            const CudaTierDefaults de_res = cuda_tier_defaults_early(topo, false, false, true);
            CHECK(count_active_cuda_tier_features(de_res) == 0 && defaults_equal(de_res, baseline));
            const CudaTierDefaults de_split = cuda_tier_defaults_early(topo, true, true, true);
            CHECK(count_active_cuda_tier_features(de_split) == 0 && defaults_equal(de_split, baseline));
            const CudaTierDefaults de_off = cuda_tier_defaults_early(topo, false, true, false);
            CHECK(count_active_cuda_tier_features(de_off) == 0 && defaults_equal(de_off, baseline));
        }

        // Atomic rollback + per-switch env rollback checks.
        {
            CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
            const CudaTierDefaults d_off = cuda_tier_defaults(topo, ctx, false);
            CHECK(!d_off.win_persistent_mirror && !d_off.direct_bulk_swap);
            CHECK(count_active_cuda_tier_features(d_off) == 0);
            CHECK(defaults_equal(d_off, baseline));

            CHECK(resolve_cuda_gpu_topk_enabled(nullptr, d.gpu_topk));
            CHECK(!resolve_cuda_gpu_topk_enabled("0", d.gpu_topk));
            CHECK(!resolve_cuda_gpu_topk_enabled(nullptr, d_off.gpu_topk));

            CHECK(resolve_cuda_gr_planes_mma_enabled(nullptr, d.cuda_gr_planes_mma));
            CHECK(!resolve_cuda_gr_planes_mma_enabled("0", d.cuda_gr_planes_mma));
            CHECK(!resolve_cuda_gr_planes_mma_enabled(nullptr, d_off.cuda_gr_planes_mma));

            CHECK(resolve_cuda_draft_graph_enabled(nullptr, d.cuda_draft_graph));
            CHECK(!resolve_cuda_draft_graph_enabled("0", d.cuda_draft_graph));
            CHECK(!resolve_cuda_draft_graph_enabled(nullptr, d_off.cuda_draft_graph));

            CHECK(resolve_cuda_vmm_inplace_resize(nullptr, d.cuda_vmm_inplace_resize));
            CHECK(!resolve_cuda_vmm_inplace_resize("0", d.cuda_vmm_inplace_resize));
            CHECK(!resolve_cuda_vmm_inplace_resize(nullptr, d_off.cuda_vmm_inplace_resize));

            CHECK(cuda_bco_cold_prefix_split_enabled_for_env(nullptr, d));
            CHECK(!cuda_bco_cold_prefix_split_enabled_for_env("0", d));
            CHECK(!cuda_bco_cold_prefix_split_enabled_for_env(nullptr, d_off));

            CHECK(format_cuda_tier_precision_switches(d, [](const char*) noexcept -> const char* { return nullptr; }) ==
                  "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
                  "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
                  "cuda_moe_kquant_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
                  "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
            CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                      return std::strcmp(k, "STRATA_QSA_SELECT_V2") == 0 ? "2" : nullptr;
                  }) ==
                  "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
                  "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
                  "cuda_moe_kquant_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,"
                  "cuda_f32_small_tf32,cuda_agg_bf16_r");
            CHECK(format_cuda_tier_precision_switches(d, [](const char* k) noexcept -> const char* {
                      return std::strcmp(k, "STRATA_QSA_SELECT_V2") == 0 ? "0" : nullptr;
                  }) ==
                  "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
                  "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
                  "cuda_moe_kquant_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,"
                  "cuda_f32_small_tf32,cuda_agg_bf16_r");
            CHECK(format_cuda_tier_precision_switches(d_off, [](const char*) noexcept -> const char* { return nullptr; })
                      .empty());

            // Synthetic nvfp4_ada::resolve_active() truth table for sm89-16g-wddm-32g:
            // 0-env auto activation on Ada sm_89 when autotune=true, device_ok=true, !x2_built:
            CHECK(nvfp4_ada::resolve_active(-1, nullptr, nullptr, /*autotune_on=*/true, /*device_ok=*/true,
                                            /*x2_built=*/false, d));
            CHECK(nvfp4_ada::resolve_active(-1, "", "", true, true, false, d));
            // STRATA_CUDA_AUTOTUNE=0 rollback (both with `d` and `d_off`):
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, false, true, false, d));
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, false, true, false, d_off));
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_off));
            // Explicit STRATA_POLY_NVFP4_FAST falsy rollback:
            for (const char* falsy : {"0", "false", "off", "no"}) {
                CHECK(!nvfp4_ada::resolve_active(-1, nullptr, falsy, true, true, false, d));
                CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", falsy, true, true, false, d));
            }
            // Explicit STRATA_PREFILL_NVFP4 override precedence:
            for (const char* non_w4a16 : {"off", "fp16", "w4a8", "w4a4x2"}) {
                CHECK(!nvfp4_ada::resolve_active(-1, non_w4a16, nullptr, true, true, false, d));
            }
            CHECK(nvfp4_ada::resolve_active(-1, "w4a16", nullptr, true, true, false, d));
            CHECK(nvfp4_ada::resolve_active(-1, "w4a16", nullptr, false, true, false, d_off));
            // Hardware/build fail-closed guards (x2_built=true or device_ok=false):
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, /*x2_built=*/true, d));
            CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", nullptr, true, true, /*x2_built=*/true, d));
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, /*device_ok=*/false, false, d));
            CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", nullptr, true, /*device_ok=*/false, false, d));
            // is_muse_glimmer=true and dump=true stay strictly OFF under 0-env:
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_muse));
            CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_dump));
            // sm89-24g-linux-partial (!Muse, !dump, autotune=on) enables Ada NVFP4 fusion flags;
            // Muse/--dump/autotune=0 and unmeasured 12G/20G/24G WDDM stay strictly OFF under 0-env:
            {
                const CudaTierDefaults d_89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, true);
                CHECK(nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_89p));
                CudaTierContext ctx_89p_muse = ctx;
                ctx_89p_muse.is_muse_glimmer = true;
                CHECK(!nvfp4_ada::resolve_active(
                    -1, nullptr, nullptr, true, true, false,
                    cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89p_muse, true)));
                CudaTierContext ctx_89p_dump = ctx;
                ctx_89p_dump.dump = true;
                CHECK(!nvfp4_ada::resolve_active(
                    -1, nullptr, nullptr, true, true, false,
                    cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89p_dump, true)));
                CHECK(!nvfp4_ada::resolve_active(
                    -1, nullptr, nullptr, false, true, false,
                    cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, false)));
                for (uint64_t bad_vram : {12 * kGiB, 20 * kGiB, 24 * kGiB}) {
                    const CudaTierDefaults d_bad_vram =
                        cuda_tier_defaults(make_sm89_16g_wddm_topo(bad_vram, 32 * kGiB), ctx, true);
                    CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_bad_vram));
                }
            }
        }

        // Strict zero-extrapolation negative neighbor checks (settled & early -> exact baseline).
        {
            auto assert_sm89_16g_neighbor_baseline = [&](const CudaHwTopo& bad_t, const CudaTierContext& bad_ctx,
                                                         bool early_partial, bool low_ram = false) {
                CHECK(!is_cuda_sm89_16g_wddm_tier(bad_t, bad_ctx));
                CHECK(std::strcmp(cuda_tier_profile_name(bad_t, bad_ctx, true, low_ram), "baseline") == 0);
                const CudaTierDefaults d_bad = cuda_tier_defaults(bad_t, bad_ctx, true, low_ram);
                CHECK(!d_bad.win_persistent_mirror && !d_bad.direct_bulk_swap);
                CHECK(defaults_equal(d_bad, baseline));
                CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_bad));
                const CudaTierDefaults de_bad =
                    cuda_tier_defaults_early(bad_t, bad_ctx.split, early_partial, true, true, low_ram);
                CHECK(!de_bad.win_persistent_mirror && !de_bad.direct_bulk_swap);
                CHECK(defaults_equal(de_bad, baseline));
            };

            // all_cached = true -> baseline (both settled & early with partial_cache_expected=false)
            {
                CudaTierContext ctx_ac = ctx;
                ctx_ac.all_cached = true;
                assert_sm89_16g_neighbor_baseline(topo, ctx_ac, /*early_partial=*/false);
            }
            // split = true -> baseline
            {
                CudaTierContext ctx_sp = ctx;
                ctx_sp.split = true;
                assert_sm89_16g_neighbor_baseline(topo, ctx_sp, /*early_partial=*/true);
            }
            // is_cuda_multi_gpu (--expert-gpu >= 0) -> baseline
            {
                const bool mg = is_cuda_multi_gpu(/*split=*/false, /*expert_gpu=*/1);
                CHECK(mg);
                CudaTierContext ctx_mg = ctx;
                ctx_mg.split = mg;
                assert_sm89_16g_neighbor_baseline(topo, ctx_mg, /*early_partial=*/true);
            }
            // Linux (!is_windows && !is_wddm) -> baseline
            {
                CudaHwTopo lin = topo;
                lin.is_windows = false;
                lin.is_wddm = false;
                assert_sm89_16g_neighbor_baseline(lin, ctx, /*early_partial=*/true);
            }
            // WSL2 (!is_windows && is_wddm) -> baseline
            {
                CudaHwTopo wsl = topo;
                wsl.is_windows = false;
                wsl.is_wddm = true;
                assert_sm89_16g_neighbor_baseline(wsl, ctx, /*early_partial=*/true);
            }
            // Windows TCC (is_windows && !is_wddm) -> baseline
            {
                CudaHwTopo tcc = topo;
                tcc.is_windows = true;
                tcc.is_wddm = false;
                assert_sm89_16g_neighbor_baseline(tcc, ctx, /*early_partial=*/true);
            }
            // sm_120 16 GiB WDDM 32 GiB RAM -> baseline
            {
                CudaHwTopo sm120_16g = topo;
                sm120_16g.sm_major = 12;
                sm120_16g.sm_minor = 0;
                sm120_16g.device_name = "NVIDIA GeForce RTX 5060 Ti";
                assert_sm89_16g_neighbor_baseline(sm120_16g, ctx, /*early_partial=*/true);
            }
            // sm_86 16 GiB WDDM 32 GiB RAM -> baseline
            {
                CudaHwTopo sm86_16g = topo;
                sm86_16g.sm_major = 8;
                sm86_16g.sm_minor = 6;
                sm86_16g.device_name = "NVIDIA RTX A4000";
                assert_sm89_16g_neighbor_baseline(sm86_16g, ctx, /*early_partial=*/true);
            }
            // low_ram_opt_in = true on 16 GiB RAM -> baseline (never sm120-8g-wddm-16g)
            {
                const CudaHwTopo ram16 = make_sm89_16g_wddm_topo(16 * kGiB, 16 * kGiB);
                assert_sm89_16g_neighbor_baseline(ram16, ctx, /*early_partial=*/true, /*low_ram=*/true);
            }
            // low_ram_opt_in = true on 32 GiB RAM -> stays sm89-16g-wddm-32g (never sm120-8g-wddm-16g)
            {
                CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true, /*low_ram_opt_in=*/true),
                                  "sm89-16g-wddm-32g") == 0);
                const CudaTierDefaults d_lr = cuda_tier_defaults(topo, ctx, true, /*low_ram_opt_in=*/true);
                CHECK(defaults_equal(d_lr, d));
                CHECK(!d_lr.win_low_ram_policy);
                const CudaTierDefaults de_lr =
                    cuda_tier_defaults_early(topo, false, true, true, true, /*low_ram_opt_in=*/true);
                CHECK(defaults_equal(de_lr, cuda_tier_defaults_early(topo, false, true, true)));
                CHECK(!de_lr.win_low_ram_policy);
            }
        }
    }

    // 5. Zero-extrapolation rejections (profile == "baseline" and exact pre-Phase-4 defaults)
    {
        auto assert_baseline = [&](const CudaHwTopo& topo, const CudaTierContext& ctx) {
            CHECK(!is_cuda_sm120_8g_wddm_tier(topo, ctx));
            CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx));
            CHECK(!is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
            CHECK(!is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
            CHECK(!is_cuda_sm89_16g_wddm_tier(topo, ctx));
            CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "baseline") == 0);
            const CudaTierDefaults d_base = cuda_tier_defaults(topo, ctx, true);
            CHECK(!d_base.coalesce_warm_unread);
            CHECK(!d_base.bco_cold_prefix_split);
            CHECK(!d_base.cuda_agg_bco);
            CHECK(!d_base.bco_multi_wave);
            CHECK(defaults_equal(d_base, baseline));
            CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
            CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, false), baseline));
        };

        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;

        // SM89 16 GiB (RTX 4080) -> REJECTED
        assert_baseline(make_sm89_24g_linux_topo(16 * kGiB), ctx_res);
        assert_baseline(make_sm89_24g_linux_topo(16 * kGiB), ctx_part);
        // SM89 48 GiB (L40 / RTX 6000 Ada) -> REJECTED
        assert_baseline(make_sm89_24g_linux_topo(48 * kGiB), ctx_res);
        assert_baseline(make_sm89_24g_linux_topo(48 * kGiB), ctx_part);
        // SM89 24 GiB workstation/datacenter cards with < 100 SMs (L4=58, RTX 4500 Ada=60, boundary 99) -> REJECTED
        for (int sm : {58, 60, 99}) {
            CudaHwTopo low_sm = make_sm89_24g_linux_topo(24 * kGiB);
            low_sm.sm_count = sm;
            assert_baseline(low_sm, ctx_res);
            assert_baseline(low_sm, ctx_part);
            CHECK(defaults_equal(cuda_tier_defaults_early(low_sm, false, false, true), baseline));
            CHECK(defaults_equal(cuda_tier_defaults_early(low_sm, false, true, true), baseline));
        }
        // SM89 24 GiB RTX 4090D (114 SMs) and boundary (100 SMs) -> ACCEPTED
        for (int sm : {100, 114}) {
            CudaHwTopo ok_sm = make_sm89_24g_linux_topo(24 * kGiB);
            ok_sm.sm_count = sm;
            CHECK(is_cuda_sm89_24g_linux_hw(ok_sm));
            CHECK(is_cuda_sm89_24g_linux_resident_tier(ok_sm, ctx_res));
            CHECK(is_cuda_sm89_24g_linux_partial_tier(ok_sm, ctx_part));
        }
        // WSL2 (/dev/dxg -> is_windows=false, is_wddm=true) MUST fall back to baseline across ALL tiers
        {
            CudaHwTopo wsl_89 = make_sm89_24g_linux_topo(24 * kGiB);
            wsl_89.is_windows = false;
            wsl_89.is_wddm = true;
            assert_baseline(wsl_89, ctx_res);
            assert_baseline(wsl_89, ctx_part);
            CHECK(defaults_equal(cuda_tier_defaults_early(wsl_89, false, false, true), baseline));
            CHECK(defaults_equal(cuda_tier_defaults_early(wsl_89, false, true, true), baseline));

            CudaHwTopo wsl_96 = make_linux96g_topo(96 * kGiB);
            wsl_96.is_windows = false;
            wsl_96.is_wddm = true;
            assert_baseline(wsl_96, ctx_res);
            assert_baseline(wsl_96, ctx_part);
            CHECK(defaults_equal(cuda_tier_defaults_early(wsl_96, false, false, true), baseline));

            CudaHwTopo wsl_8g = make_win8g_topo();
            wsl_8g.is_windows = false;
            wsl_8g.is_wddm = true;
            assert_baseline(wsl_8g, ctx_part);
            CHECK(defaults_equal(cuda_tier_defaults_early(wsl_8g, false, true, true), baseline));
        }
        // SM89 Windows WDDM (24 GiB and 8 GiB, 32 GiB RAM) -> REJECTED (zero extrapolation)
        {
            CudaHwTopo win4090 = make_sm89_24g_linux_topo(24 * kGiB);
            win4090.is_windows = true;
            win4090.is_wddm = true;
            assert_baseline(win4090, ctx_res);
            assert_baseline(win4090, ctx_part);
            CHECK(defaults_equal(cuda_tier_defaults_early(win4090, false, false, true), baseline));

            CudaHwTopo sm89_win8g = make_win8g_topo(8 * kGiB, 32 * kGiB);
            sm89_win8g.sm_major = 8;
            sm89_win8g.sm_minor = 9;
            sm89_win8g.device_name = "NVIDIA GeForce RTX 4060";
            assert_baseline(sm89_win8g, ctx_part);
            assert_baseline(sm89_win8g, ctx_res);
            CHECK(std::strcmp(cuda_tier_profile_name(sm89_win8g, ctx_part, true, /*low_ram_opt_in=*/true), "baseline") ==
                  0);
            const CudaTierDefaults d_sm89_8g = cuda_tier_defaults(sm89_win8g, ctx_part, true, /*low_ram_opt_in=*/true);
            CHECK(defaults_equal(d_sm89_8g, baseline));
            CHECK(!d_sm89_8g.cuda_gr_planes_mma && !d_sm89_8g.wide_fast_n32 && !d_sm89_8g.cuda_draft_graph &&
                  !d_sm89_8g.gpu_topk && !d_sm89_8g.cuda_moe_kquant_tc && d_sm89_8g.cuda_agg_win_outer == 0 &&
                  !d_sm89_8g.bco_cold_prefix_split && !d_sm89_8g.coalesce_warm_unread);
            CHECK(defaults_equal(cuda_tier_defaults_early(sm89_win8g, false, true, true), baseline));
        }
        // SM89 split -> REJECTED
        {
            CudaTierContext ctx_split = ctx_res;
            ctx_split.split = true;
            assert_baseline(make_sm89_24g_linux_topo(24 * kGiB), ctx_split);
            ctx_split.all_cached = false;
            assert_baseline(make_sm89_24g_linux_topo(24 * kGiB), ctx_split);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_sm89_24g_linux_topo(24 * kGiB), true, false, true),
                                 baseline));
        }
        // SM121 GB10 (sm_major=12, sm_minor=1, >=100 GiB UMA): resident -> sm121-gb10-128g-uma, partial/split -> baseline.
        {
            CudaHwTopo gb10 = make_linux96g_topo(128 * kGiB, 128 * kGiB);
            gb10.sm_minor = 1;
            CHECK(is_cuda_sm121_gb10_128g_uma_tier(gb10, ctx_res));
            CHECK(!is_cuda_sm120_96g_linux_tier(gb10, ctx_res));
            CHECK(std::strcmp(cuda_tier_profile_name(gb10, ctx_res, true), "sm121-gb10-128g-uma") == 0);
            CHECK(cuda_tier_defaults(gb10, ctx_res, true).vmm_big_pool);
            CHECK(cuda_tier_defaults_early(gb10, false, false, true).vmm_big_pool);
            assert_baseline(gb10, ctx_part);
            CHECK(!cuda_tier_defaults(gb10, ctx_part, true).vmm_big_pool);
            CHECK(defaults_equal(cuda_tier_defaults_early(gb10, false, true, true), baseline));
            CudaTierContext ctx_split = ctx_res;
            ctx_split.split = true;
            assert_baseline(gb10, ctx_split);
            CHECK(defaults_equal(cuda_tier_defaults_early(gb10, true, false, true), baseline));
        }
        // SM120 32 GiB / 64 GiB / 79 GiB Linux (unmeasured < 80 GiB) -> REJECTED
        assert_baseline(make_linux96g_topo(32 * kGiB), ctx_res);
        assert_baseline(make_linux96g_topo(32 * kGiB), ctx_part);
        CHECK(!cuda_tier_defaults_early(make_linux96g_topo(32 * kGiB), false, false, true).vmm_big_pool);
        assert_baseline(make_linux96g_topo(64 * kGiB), ctx_res);
        assert_baseline(make_linux96g_topo(64 * kGiB), ctx_part);
        assert_baseline(make_linux96g_topo(79 * kGiB), ctx_res);
        assert_baseline(make_linux96g_topo(79 * kGiB), ctx_part);
        // SM120 96G !all_cached & split & Windows -> REJECTED
        assert_baseline(make_linux96g_topo(96 * kGiB), ctx_part);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(96 * kGiB), ctx_part, true).vmm_big_pool);
        {
            CudaTierContext ctx_split = ctx_res;
            ctx_split.split = true;
            assert_baseline(make_linux96g_topo(96 * kGiB), ctx_split);
            CHECK(!cuda_tier_defaults(make_linux96g_topo(96 * kGiB), ctx_split, true).vmm_big_pool);
            CudaHwTopo win96 = make_linux96g_topo(96 * kGiB);
            win96.is_windows = true;
            assert_baseline(win96, ctx_res);
            CHECK(!cuda_tier_defaults_early(win96, false, false, true).vmm_big_pool);
        }
        // SM80 / SM86 / SM90 -> REJECTED
        for (auto [maj, min, vram] : std::vector<std::tuple<int, int, uint64_t>>{
                 {8, 0, 80 * kGiB}, {8, 6, 24 * kGiB}, {9, 0, 80 * kGiB}}) {
            CudaHwTopo t = make_linux96g_topo(vram);
            t.sm_major = maj;
            t.sm_minor = min;
            assert_baseline(t, ctx_res);
            assert_baseline(t, ctx_part);
            CHECK(!cuda_tier_defaults(t, ctx_res, true).vmm_big_pool);
            CHECK(!cuda_tier_defaults_early(t, false, false, true).vmm_big_pool);
        }
        // Win8G near-misses: < 28 GiB RAM, TCC, all_cached, split, VRAM outside [7, 10] GiB, sm_121
        assert_baseline(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part);
        assert_baseline(make_win8g_topo(8 * kGiB, 28 * kGiB - 1), ctx_part);
        CHECK(is_cuda_sm120_8g_wddm_tier(make_win8g_topo(8 * kGiB, 28 * kGiB), ctx_part));
        {
            CudaHwTopo tcc = make_win8g_topo();
            tcc.is_wddm = false;
            assert_baseline(tcc, ctx_part);
        }
        assert_baseline(make_win8g_topo(), ctx_res);
        {
            CudaTierContext ctx_split = ctx_part;
            ctx_split.split = true;
            assert_baseline(make_win8g_topo(), ctx_split);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_win8g_topo(), true, true, true), baseline));
        }
        assert_baseline(make_win8g_topo(6 * kGiB), ctx_part);
        assert_baseline(make_win8g_topo(12 * kGiB), ctx_part);
        {
            CudaHwTopo sm121 = make_win8g_topo();
            sm121.sm_minor = 1;
            assert_baseline(sm121, ctx_part);
        }
        // Multi-GPU (--layer-split or --expert-gpu >= 0) yields baseline across ALL 4 verified tiers
        // (both settled and early defaults).
        {
            CHECK(!is_cuda_multi_gpu(false, -1));
            CHECK(is_cuda_multi_gpu(true, -1));
            CHECK(is_cuda_multi_gpu(false, 0));
            CHECK(is_cuda_multi_gpu(false, 1));
            CHECK(is_cuda_multi_gpu(true, 1));

            const bool multi_expert_gpu = is_cuda_multi_gpu(/*split=*/false, /*expert_gpu=*/1);
            CHECK(multi_expert_gpu);

            CudaTierContext ctx_w8_mg{};
            ctx_w8_mg.all_cached = false;
            ctx_w8_mg.split = multi_expert_gpu;
            assert_baseline(make_win8g_topo(), ctx_w8_mg);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_win8g_topo(), multi_expert_gpu, true, true), baseline));

            CudaTierContext ctx_96_mg{};
            ctx_96_mg.all_cached = true;
            ctx_96_mg.free_vram_bytes = 20 * kGiB;
            ctx_96_mg.split = multi_expert_gpu;
            assert_baseline(make_linux96g_topo(), ctx_96_mg);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_linux96g_topo(), multi_expert_gpu, false, true),
                                 baseline));

            CudaTierContext ctx_89r_mg{};
            ctx_89r_mg.all_cached = true;
            ctx_89r_mg.split = multi_expert_gpu;
            assert_baseline(make_sm89_24g_linux_topo(), ctx_89r_mg);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_sm89_24g_linux_topo(), multi_expert_gpu, false, true),
                                 baseline));

            CudaTierContext ctx_89p_mg{};
            ctx_89p_mg.all_cached = false;
            ctx_89p_mg.split = multi_expert_gpu;
            assert_baseline(make_sm89_24g_linux_topo(), ctx_89p_mg);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_sm89_24g_linux_topo(), multi_expert_gpu, true, true),
                                 baseline));

            CudaTierContext ctx_121_mg{};
            ctx_121_mg.all_cached = true;
            ctx_121_mg.free_vram_bytes = 64 * kGiB;
            ctx_121_mg.split = multi_expert_gpu;
            assert_baseline(make_sm121_gb10_topo(), ctx_121_mg);
            CHECK(defaults_equal(cuda_tier_defaults_early(make_sm121_gb10_topo(), multi_expert_gpu, false, true),
                                 baseline));
        }
    }
}

void test_active_defaults_roundtrip() {
    const CudaTierDefaults baseline{};
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));

    // Round-trip all 5 tiers (including opt-in sm120-8g-wddm-16g).
    {
        CudaTierContext ctx{};
        ctx.ple_direct = true;
        ctx.hc_fp8 = true;
        ctx.batch = 4;
        ctx.kv_block_cache = true;
        const CudaTierDefaults w8 = cuda_tier_defaults(make_win8g_topo(), ctx, true);
        set_active_cuda_tier_defaults(w8);
        CHECK(defaults_equal(active_cuda_tier_defaults(), w8));

        const CudaTierDefaults w8_16g = cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx, true, true);
        set_active_cuda_tier_defaults(w8_16g);
        CHECK(defaults_equal(active_cuda_tier_defaults(), w8_16g));
    }
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        const CudaTierDefaults l96 = cuda_tier_defaults(make_linux96g_topo(), ctx, true);
        set_active_cuda_tier_defaults(l96);
        CHECK(defaults_equal(active_cuda_tier_defaults(), l96));
    }
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        const CudaTierDefaults s89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, true);
        set_active_cuda_tier_defaults(s89r);
        CHECK(defaults_equal(active_cuda_tier_defaults(), s89r));
    }
    {
        CudaTierContext ctx{};
        ctx.all_cached = false;
        const CudaTierDefaults s89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, true);
        set_active_cuda_tier_defaults(s89p);
        CHECK(defaults_equal(active_cuda_tier_defaults(), s89p));
    }
    {
        CudaTierContext ctx{};
        ctx.all_cached = false;
        const CudaTierDefaults s89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx, true);
        set_active_cuda_tier_defaults(s89_16w);
        CHECK(defaults_equal(active_cuda_tier_defaults(), s89_16w));
        CHECK(active_cuda_tier_defaults().nvfp4_gpu_group && active_cuda_tier_defaults().nvfp4_down_scatter &&
              active_cuda_tier_defaults().nvfp4_swiglu_fuse);
        CHECK(active_cuda_tier_defaults().cuda_qsa_score_bf16);
        CHECK(active_cuda_tier_defaults().cuda_agg_win_outer == 65536);
        CHECK(active_cuda_tier_defaults().cuda_agg_async_return);
        CHECK(active_cuda_tier_defaults().cuda_agg_async_return_min_tokens == 32768);
        CHECK(active_cuda_tier_defaults().win_persistent_mirror);
        CHECK(!active_cuda_tier_defaults().direct_bulk_swap);
        CHECK(!active_cuda_tier_defaults().bulk_pin_mirror);
        CHECK(active_cuda_tier_defaults().win_mirror_default == -1);

        CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults s89_16w_muse = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_muse, true);
        set_active_cuda_tier_defaults(s89_16w_muse);
        CHECK(defaults_equal(active_cuda_tier_defaults(), s89_16w_muse));
        CHECK(!active_cuda_tier_defaults().nvfp4_gpu_group && !active_cuda_tier_defaults().nvfp4_down_scatter &&
              !active_cuda_tier_defaults().nvfp4_swiglu_fuse);
        CHECK(!active_cuda_tier_defaults().cuda_qsa_score_bf16);
        CHECK(active_cuda_tier_defaults().cuda_agg_win_outer == 18432);
        CHECK(!active_cuda_tier_defaults().cuda_agg_async_return);
        CHECK(active_cuda_tier_defaults().cuda_agg_async_return_min_tokens == 0);
        CHECK(active_cuda_tier_defaults().win_persistent_mirror);

        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults s89_16w_dump = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_dump, true);
        set_active_cuda_tier_defaults(s89_16w_dump);
        CHECK(defaults_equal(active_cuda_tier_defaults(), s89_16w_dump));
        CHECK(!active_cuda_tier_defaults().nvfp4_gpu_group && !active_cuda_tier_defaults().nvfp4_down_scatter &&
              !active_cuda_tier_defaults().nvfp4_swiglu_fuse);
        CHECK(!active_cuda_tier_defaults().cuda_qsa_score_bf16);
        CHECK(active_cuda_tier_defaults().cuda_agg_win_outer == 18432);
        CHECK(!active_cuda_tier_defaults().cuda_agg_async_return);
        CHECK(active_cuda_tier_defaults().cuda_agg_async_return_min_tokens == 0);
        CHECK(active_cuda_tier_defaults().win_persistent_mirror);

        ctx.batch = 2;
        ctx.kv_block_cache = true;
        const CudaTierDefaults s89_16w_b2 = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx, true);
        set_active_cuda_tier_defaults(s89_16w_b2);
        CHECK(defaults_equal(active_cuda_tier_defaults(), s89_16w_b2));
        CHECK(active_cuda_tier_defaults().nvfp4_gpu_group && active_cuda_tier_defaults().nvfp4_down_scatter &&
              active_cuda_tier_defaults().nvfp4_swiglu_fuse);
        CHECK(active_cuda_tier_defaults().cuda_qsa_score_bf16);
        CHECK(active_cuda_tier_defaults().cuda_agg_win_outer == 65536);
        CHECK(active_cuda_tier_defaults().cuda_agg_async_return);
        CHECK(active_cuda_tier_defaults().cuda_agg_async_return_min_tokens == 32768);
        CHECK(active_cuda_tier_defaults().win_persistent_mirror);
        CHECK(!active_cuda_tier_defaults().direct_bulk_swap);
    }
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        const CudaTierDefaults gb10_q4 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx, true);
        set_active_cuda_tier_defaults(gb10_q4);
        CHECK(defaults_equal(active_cuda_tier_defaults(), gb10_q4));
    }

    // Exercise EVERY single one of the 131 boolean flags independently (no bit collision or missing pack/unpack).
    bool CudaTierDefaults::*const kBoolFields[] = {
        &CudaTierDefaults::bell_spin_backoff,
        &CudaTierDefaults::idx_pool_fp16,
        &CudaTierDefaults::idx_pool_fp16_tc,
        &CudaTierDefaults::demote_reclaim,
        &CudaTierDefaults::vmm_big_pool,
        &CudaTierDefaults::stage_rest_coalesce,
        &CudaTierDefaults::nvfp4_swiglu_fuse,
        &CudaTierDefaults::ple_global_prefetch,
        &CudaTierDefaults::qsa_pair_nvfp4,
        &CudaTierDefaults::qsa_pair_q8,
        &CudaTierDefaults::stage_lend_decode,
        &CudaTierDefaults::q8_tma_bk64,
        &CudaTierDefaults::nvfp4_fast,
        &CudaTierDefaults::fast_topp,
        &CudaTierDefaults::cuda_gr_planes_mma,
        &CudaTierDefaults::q8p_wide_tc,
        &CudaTierDefaults::cuda_bf16_wide_gemv,
        &CudaTierDefaults::cuda_moe_tiled,
        &CudaTierDefaults::cuda_indirect_graph,
        &CudaTierDefaults::lazy_kv_compact,
        &CudaTierDefaults::cuda_canon_wkey,
        &CudaTierDefaults::wide_fast_n32,
        &CudaTierDefaults::gpu_topk,
        &CudaTierDefaults::bco_warm_resume,
        &CudaTierDefaults::cuda_draft_graph,
        &CudaTierDefaults::cuda_step_r64,
        &CudaTierDefaults::cuda_gpu_embed,
        &CudaTierDefaults::cuda_bf16_tc_decode,
        &CudaTierDefaults::cuda_moe_agg,
        &CudaTierDefaults::cuda_agg_embed_bcast,
        &CudaTierDefaults::cuda_agg_async_return,
        &CudaTierDefaults::cuda_agg_defer_save,
        &CudaTierDefaults::nvfp4_down_scatter,
        &CudaTierDefaults::bulk_pin_mirror,
        &CudaTierDefaults::bell_prearm,
        &CudaTierDefaults::draft_graph,
        &CudaTierDefaults::dense_q8_requant,
        &CudaTierDefaults::cuda_gr_prefill_opt,
        &CudaTierDefaults::cpu_nvfp4_avx512,
        &CudaTierDefaults::host_ram_guard_opt,
        &CudaTierDefaults::dense_tc_skip_output_note,
        &CudaTierDefaults::gr_q8_down_inject_pair,
        &CudaTierDefaults::gr_norm_q8_fused,
        &CudaTierDefaults::hc_fp8_gr_opt,
        &CudaTierDefaults::hc_fp8_up_tc,
        &CudaTierDefaults::cuda_kv_cow,
        &CudaTierDefaults::cuda_copy_seq_batch,
        &CudaTierDefaults::mtp_bf16_to_q8,
        &CudaTierDefaults::cuda_moe_hybrid_tc,
        &CudaTierDefaults::coalesce_warm_unread,
        &CudaTierDefaults::cuda_fuse_sh_gate_wide,
        &CudaTierDefaults::wide_fast_n64,
        &CudaTierDefaults::cuda_moe_iq3s_tc,
        &CudaTierDefaults::cuda_qsa_topk_v2,
        &CudaTierDefaults::cuda_qsa_shared_pfx,
        &CudaTierDefaults::cuda_draft_rows_graph,
        &CudaTierDefaults::bco_cold_prefix_split,
        &CudaTierDefaults::cpu_iq3_fast_vbmi,
        &CudaTierDefaults::cuda_agg_async_stage,
        &CudaTierDefaults::qsa_gather_epoch_reuse,
        &CudaTierDefaults::cuda_pinned_park,
        &CudaTierDefaults::win_low_ram_policy,
        &CudaTierDefaults::align_cache_every,
        &CudaTierDefaults::nvfp4_gpu_group,
        &CudaTierDefaults::cuda_moe_kquant_tc,
        &CudaTierDefaults::win_read_cached_normal,
        &CudaTierDefaults::cuda_agg_async_overlap,
        &CudaTierDefaults::cuda_vmm_inplace_resize,
        &CudaTierDefaults::cuda_moe_nvfp4_fused_aux,
        &CudaTierDefaults::solo_leviathan_dcut,
        &CudaTierDefaults::cuda_agg_bco,
        &CudaTierDefaults::bco_multi_wave,
        &CudaTierDefaults::bulk_pin_hot_rank,
        &CudaTierDefaults::direct_bulk_swap,
        &CudaTierDefaults::cuda_window_full_graph,
        &CudaTierDefaults::cuda_shexp_side_overlap,
        &CudaTierDefaults::cuda_gdn_mid_chain,
        &CudaTierDefaults::prefill_q8_fuse,
        &CudaTierDefaults::prefill_bf16_act,
        &CudaTierDefaults::nvfp4_scatter_strip,
        &CudaTierDefaults::nvfp4_x2_sm120,
        &CudaTierDefaults::q8_ws_tma_bk128,
        &CudaTierDefaults::muse_kv_cow,
        &CudaTierDefaults::muse_cascade_attn,
        &CudaTierDefaults::muse_pack_prefill,
        &CudaTierDefaults::muse_wide_fast,
        &CudaTierDefaults::fast_head_norm_rope,
        &CudaTierDefaults::df2_b16_fast,
        &CudaTierDefaults::draft_screen,
        &CudaTierDefaults::df2_gpu_embed,
        &CudaTierDefaults::muse_nvfp4_d128,
        &CudaTierDefaults::nvfp4_keep_scratch,
        &CudaTierDefaults::muse_df2_gpu_ring,
        &CudaTierDefaults::df2_ctx_cublas,
        &CudaTierDefaults::muse_dcut_low_slope,
        &CudaTierDefaults::muse_q8_decode_v2,
        &CudaTierDefaults::nvfp4_no_streamk,
        &CudaTierDefaults::wide_fast_n64_gt32,
        &CudaTierDefaults::cuda_uma_drop,
        &CudaTierDefaults::dense_solo_full_piece,
        &CudaTierDefaults::cuda_muse_batch_df2,
        &CudaTierDefaults::muse_nvfp4_dense,
        &CudaTierDefaults::cuda_muse_batch_df2_nvfp4_only,
        &CudaTierDefaults::cuda_bf16_tc_r128,
        &CudaTierDefaults::shared_hn_scratch,
        &CudaTierDefaults::cuda_q80_wide_tc,
        &CudaTierDefaults::cuda_gdn_ro_wide,
        &CudaTierDefaults::cuda_draft_chain_graph,
        &CudaTierDefaults::cuda_batch_mtp_wide,
        &CudaTierDefaults::batch_partial_gdn_ro,
        &CudaTierDefaults::bulk_pin_cuda_agg_loan,
        &CudaTierDefaults::cuda_cpasync_ca,
        &CudaTierDefaults::wide_q6k_cpasync,
        &CudaTierDefaults::cuda_moe_kquant_nt512,
        &CudaTierDefaults::cuda_bmtp_r64,
        &CudaTierDefaults::cuda_bmtp_gdn_ro,
        &CudaTierDefaults::win_persistent_mirror,
        &CudaTierDefaults::q8_tma_bk64_narrow,
        &CudaTierDefaults::cuda_moe_nvfp4,
        &CudaTierDefaults::pack_head_batch,
        &CudaTierDefaults::bco_fuse_first_step,
        &CudaTierDefaults::cuda_bell_fast,
        &CudaTierDefaults::win_tiered_cold_cache,
        &CudaTierDefaults::coalesce_shared_prefix_bco_auto,
        &CudaTierDefaults::cuda_batch_hk_flat_prefill,
        &CudaTierDefaults::cuda_qsa_decoupled_prefill,
        &CudaTierDefaults::cuda_qsa_pair_nvfp4_f16pv,
        &CudaTierDefaults::cuda_batch_hk_seg,
        &CudaTierDefaults::auto_ple_direct,
        &CudaTierDefaults::wide_mmvq_cg_smemx,
        &CudaTierDefaults::cuda_qsa_pair_q8_f16pv,
        &CudaTierDefaults::df2_ctx_batch_tc,
        &CudaTierDefaults::cuda_q8_ldsm_pipe,
        &CudaTierDefaults::cuda_qsa_bscores_f16acc,
        &CudaTierDefaults::cuda_gr_up_mbarrier_overlap,
        &CudaTierDefaults::cuda_qwen4_lazy_preload,
        &CudaTierDefaults::q8_ws_tma_layer_scratch,
        &CudaTierDefaults::cuda_f32_small_tf32,
        &CudaTierDefaults::cuda_agg_bf16_r,
        &CudaTierDefaults::cuda_q8_ldsm_pipe64,
        &CudaTierDefaults::cuda_qsa_pair_nvfp4_mxf4qk,
        &CudaTierDefaults::cuda_qsa_score_bf16,
        &CudaTierDefaults::cuda_hk_regslab_ple_mlock,
        &CudaTierDefaults::cuda_moe_kquant_tc_ext,
        &CudaTierDefaults::cuda_moe_iq2_tc,
        &CudaTierDefaults::cuda_moe_kquant_dn_strip,
        &CudaTierDefaults::cuda_hybrid_cold,
        &CudaTierDefaults::cuda_batch_mtp_auto,
        &CudaTierDefaults::coalesce_wave_stabilize_auto,
        &CudaTierDefaults::cuda_ul_prefill_drain_decode,
        &CudaTierDefaults::cuda_cow_pinned_ring,
        &CudaTierDefaults::cuda_compact_idx_save,
        &CudaTierDefaults::muse_cascade_wave_align,
        &CudaTierDefaults::muse_fdec_wave_k64,
        &CudaTierDefaults::muse_fattn_mxf4qk,
        &CudaTierDefaults::muse_nvfp4_weight_cache,
        &CudaTierDefaults::cuda_muse_co_df2_fair_share,
        &CudaTierDefaults::cuda_agg_coread_borrow,
        &CudaTierDefaults::cuda_batch_hk_slab_pool,
        &CudaTierDefaults::cuda_hk_opt_prefill,
        &CudaTierDefaults::df2_screen_slice,
    };
    static_assert(sizeof(kBoolFields) / sizeof(kBoolFields[0]) == 161, "all 161 boolean fields must be tested");
    static_assert(sizeof(kBoolFields) / sizeof(kBoolFields[0]) == cuda_detail::detail::kCudaTierBoolFieldCount,
                  "kBoolFields audit list must match kCudaTierBoolFlags 1-to-1");
    for (auto mem : kBoolFields) {
        bool found_in_table = false;
        for (size_t i = 0; i < cuda_detail::detail::kCudaTierBoolFieldCount; ++i) {
            if (cuda_detail::detail::kCudaTierBoolFlags[i].member == mem) {
                found_in_table = true;
                break;
            }
        }
        CHECK(found_in_table);
        CudaTierDefaults d{};
        d.*mem = !(d.*mem);
        set_active_cuda_tier_defaults(d);
        const CudaTierDefaults got = active_cuda_tier_defaults();
        CHECK(defaults_equal(got, d));
        CHECK(count_active_cuda_tier_features(got) == 1);
    }

    // Verify C64 final-mile flags_hi bits 40..45 pack/unpack distinctly and stay strictly OFF/baseline on non-96g tiers.
    {
        bool CudaTierDefaults::*const kC64Fields[6] = {
            &CudaTierDefaults::cuda_bf16_tc_r128,
            &CudaTierDefaults::shared_hn_scratch,
            &CudaTierDefaults::cuda_q80_wide_tc,
            &CudaTierDefaults::cuda_gdn_ro_wide,
            &CudaTierDefaults::cuda_draft_chain_graph,
            &CudaTierDefaults::cuda_batch_mtp_wide,
        };
        for (int i = 0; i < 6; ++i) {
            CudaTierDefaults dc{};
            dc.*(kC64Fields[i]) = true;
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(dc) == (uint64_t(1) << 11));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(dc) == (uint64_t(1) << (40 + i)));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(dc), unp);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(dc), unp);
            CHECK(defaults_equal(unp, dc));
        }
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        CudaHwTopo tgb10{};
        tgb10.sm_major = 12;
        tgb10.sm_minor = 1;
        tgb10.sm_count = 48;
        tgb10.total_vram_bytes = 128 * kGiB;
        tgb10.host_ram_bytes = 128 * kGiB;
        CudaTierContext ctx_muse = ctx_res;
        ctx_muse.is_muse_glimmer = true;
        CudaTierContext ctx_dump = ctx_res;
        ctx_dump.dump = true;
        // sm89-24g-linux-resident graduates shared_hn_scratch ONLY (other 5 C64 fields stay strictly OFF).
        {
            const CudaTierDefaults d89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true);
            CHECK(d89r.shared_hn_scratch);
            for (auto f : kC64Fields) {
                if (f != &CudaTierDefaults::shared_hn_scratch) CHECK(!(d89r.*f));
            }
            CHECK(d89r.cuda_batch_mtp_k_mode == 0);
            CHECK(d89r.cuda_step_rmax == 64);
        }
        const CudaTierDefaults non_c64[] = {
            cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true),
            cuda_tier_defaults(make_win8g_topo(), ctx_part, true),
            cuda_tier_defaults(tgb10, ctx_muse, true),
            cuda_tier_defaults(tgb10, ctx_dump, true),
            cuda_tier_defaults(tgb10, ctx_res, false),
            cuda_tier_defaults(make_linux96g_topo(), ctx_res, false),
        };
        for (const auto& dn : non_c64) {
            for (auto f : kC64Fields) CHECK(!(dn.*f));
            CHECK(dn.cuda_batch_mtp_k_mode == 0);
            CHECK(dn.cuda_step_rmax == 64);
        }
        // sm121-gb10-128g-uma non-Muse (!dump) graduates 5 of 6 C64 fields (keeping cuda_bf16_tc_r128 OFF).
        const CudaTierDefaults d_gb10_c64 = cuda_tier_defaults(tgb10, ctx_res, true);
        CHECK(!d_gb10_c64.cuda_bf16_tc_r128);
        CHECK(d_gb10_c64.shared_hn_scratch);
        CHECK(d_gb10_c64.cuda_q80_wide_tc);
        CHECK(d_gb10_c64.cuda_gdn_ro_wide);
        CHECK(d_gb10_c64.cuda_draft_chain_graph);
        CHECK(d_gb10_c64.cuda_batch_mtp_wide);
        CHECK(d_gb10_c64.cuda_batch_mtp_k_mode == 2);
        CHECK(d_gb10_c64.cuda_step_rmax == 256);
    }

    // Verify win_low_ram_policy (bit 62), align_cache_every (bit 63), and nvfp4_gpu_group (flags_hi bit 0)
    // occupy distinct bits without colliding with bits 0..61 or each other.
    {
        CudaTierDefaults d_low{};
        d_low.win_low_ram_policy = true;
        const uint64_t packed_low = cuda_detail::detail::pack_cuda_tier_flags(d_low);
        const uint64_t packed_low_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_low);
        CHECK((packed_low & (uint64_t(1) << 62)) != 0);
        CHECK((packed_low & ~(uint64_t(1) << 62)) == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_low_hi == 0);
        CudaTierDefaults unpacked_low{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_low, unpacked_low);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_low_hi, unpacked_low);
        CHECK(defaults_equal(unpacked_low, d_low));

        CudaTierDefaults d_ace{};
        d_ace.align_cache_every = true;
        const uint64_t packed = cuda_detail::detail::pack_cuda_tier_flags(d_ace);
        const uint64_t packed_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_ace);
        CHECK((packed & (uint64_t(1) << 63)) != 0);
        CHECK((packed & ~(uint64_t(1) << 63)) == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_hi == 0);
        CudaTierDefaults unpacked{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed, unpacked);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_hi, unpacked);
        CHECK(defaults_equal(unpacked, d_ace));

        CudaTierDefaults d_grp{};
        d_grp.nvfp4_gpu_group = true;
        const uint64_t packed_grp_lo = cuda_detail::detail::pack_cuda_tier_flags(d_grp);
        const uint64_t packed_grp_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_grp);
        CHECK(packed_grp_lo == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_grp_hi == (uint64_t(1) << 0));
        CudaTierDefaults unpacked_grp{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_grp_lo, unpacked_grp);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_grp_hi, unpacked_grp);
        CHECK(defaults_equal(unpacked_grp, d_grp));

        CudaTierDefaults d_kq{};
        d_kq.cuda_moe_kquant_tc = true;
        const uint64_t packed_kq_lo = cuda_detail::detail::pack_cuda_tier_flags(d_kq);
        const uint64_t packed_kq_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_kq);
        CHECK(packed_kq_lo == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_kq_hi == (uint64_t(1) << 1));
        CudaTierDefaults unpacked_kq{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_kq_lo, unpacked_kq);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_kq_hi, unpacked_kq);
        CHECK(defaults_equal(unpacked_kq, d_kq));

        CudaTierDefaults d_rcn{};
        d_rcn.win_read_cached_normal = true;
        const uint64_t packed_rcn_lo = cuda_detail::detail::pack_cuda_tier_flags(d_rcn);
        const uint64_t packed_rcn_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_rcn);
        CHECK(packed_rcn_lo == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_rcn_hi == (uint64_t(1) << 2));
        CudaTierDefaults unpacked_rcn{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_rcn_lo, unpacked_rcn);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_rcn_hi, unpacked_rcn);
        CHECK(defaults_equal(unpacked_rcn, d_rcn));

        CudaTierDefaults d_ovl{};
        d_ovl.cuda_agg_async_overlap = true;
        const uint64_t packed_ovl_lo = cuda_detail::detail::pack_cuda_tier_flags(d_ovl);
        const uint64_t packed_ovl_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_ovl);
        CHECK(packed_ovl_lo == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_ovl_hi == (uint64_t(1) << 3));
        CudaTierDefaults unpacked_ovl{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_ovl_lo, unpacked_ovl);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_ovl_hi, unpacked_ovl);
        CHECK(defaults_equal(unpacked_ovl, d_ovl));

        CudaTierDefaults d_vmm{};
        d_vmm.cuda_vmm_inplace_resize = true;
        const uint64_t packed_vmm_lo = cuda_detail::detail::pack_cuda_tier_flags(d_vmm);
        const uint64_t packed_vmm_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_vmm);
        CHECK(packed_vmm_lo == (uint64_t(1) << 11));  // baseline nvfp4_fast only
        CHECK(packed_vmm_hi == (uint64_t(1) << 4));
        CudaTierDefaults unpacked_vmm{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_vmm_lo, unpacked_vmm);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_vmm_hi, unpacked_vmm);
        CHECK(defaults_equal(unpacked_vmm, d_vmm));

        CudaTierDefaults d_faux{};
        d_faux.cuda_moe_nvfp4_fused_aux = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_faux) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_faux) == (uint64_t(1) << 5));

        CudaTierDefaults d_ldc{};
        d_ldc.solo_leviathan_dcut = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_ldc) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_ldc) == (uint64_t(1) << 6));

        CudaTierDefaults d_abco{};
        d_abco.cuda_agg_bco = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_abco) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_abco) == (uint64_t(1) << 7));
        {
            CudaTierDefaults unpacked_abco{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(d_abco),
                                                        unpacked_abco);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(d_abco),
                                                           unpacked_abco);
            CHECK(defaults_equal(unpacked_abco, d_abco));
        }

        CudaTierDefaults d_bmw{};
        d_bmw.bco_multi_wave = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_bmw) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bmw) == (uint64_t(1) << 8));
        {
            CudaTierDefaults unpacked_bmw{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(d_bmw),
                                                        unpacked_bmw);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bmw),
                                                           unpacked_bmw);
            CHECK(defaults_equal(unpacked_bmw, d_bmw));
        }

        CudaTierDefaults d_bphr{};
        d_bphr.bulk_pin_hot_rank = true;
        const uint64_t packed_bphr_lo = cuda_detail::detail::pack_cuda_tier_flags(d_bphr);
        const uint64_t packed_bphr_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_bphr);
        CHECK(packed_bphr_lo == (uint64_t(1) << 11));
        CHECK(packed_bphr_hi == (uint64_t(1) << 9));
        CudaTierDefaults unpacked_bphr{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_bphr_lo, unpacked_bphr);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_bphr_hi, unpacked_bphr);
        CHECK(defaults_equal(unpacked_bphr, d_bphr));

        CudaTierDefaults d_dbs{};
        d_dbs.direct_bulk_swap = true;
        const uint64_t packed_dbs_lo = cuda_detail::detail::pack_cuda_tier_flags(d_dbs);
        const uint64_t packed_dbs_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_dbs);
        CHECK(packed_dbs_lo == (uint64_t(1) << 11));
        CHECK(packed_dbs_hi == (uint64_t(1) << 10));
        CudaTierDefaults unpacked_dbs{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_dbs_lo, unpacked_dbs);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_dbs_hi, unpacked_dbs);
        CHECK(defaults_equal(unpacked_dbs, d_dbs));

        CudaTierDefaults d_wfg{};
        d_wfg.cuda_window_full_graph = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_wfg) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_wfg) == (uint64_t(1) << 11));

        CudaTierDefaults d_shs{};
        d_shs.cuda_shexp_side_overlap = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_shs) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_shs) == (uint64_t(1) << 12));

        CudaTierDefaults d_gmc{};
        d_gmc.cuda_gdn_mid_chain = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_gmc) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_gmc) == (uint64_t(1) << 13));

        CudaTierDefaults d_pq8f{};
        d_pq8f.prefill_q8_fuse = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_pq8f) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_pq8f) == (uint64_t(1) << 14));

        CudaTierDefaults d_pbf16{};
        d_pbf16.prefill_bf16_act = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_pbf16) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_pbf16) == (uint64_t(1) << 15));

        CudaTierDefaults d_nvs{};
        d_nvs.nvfp4_scatter_strip = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_nvs) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_nvs) == (uint64_t(1) << 16));

        CudaTierDefaults d_nvx2{};
        d_nvx2.nvfp4_x2_sm120 = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_nvx2) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_nvx2) == (uint64_t(1) << 17));

        CudaTierDefaults d_wstma{};
        d_wstma.q8_ws_tma_bk128 = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_wstma) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_wstma) == (uint64_t(1) << 18));

        CudaTierDefaults d_bpgro{};
        d_bpgro.batch_partial_gdn_ro = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_bpgro) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bpgro) == (uint64_t(1) << 46));
        {
            CudaTierDefaults unpacked_bpgro{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(d_bpgro),
                                                        unpacked_bpgro);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bpgro),
                                                           unpacked_bpgro);
            CHECK(defaults_equal(unpacked_bpgro, d_bpgro));
        }

        CudaTierDefaults d_bpcal{};
        d_bpcal.bulk_pin_cuda_agg_loan = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_bpcal) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bpcal) == (uint64_t(1) << 47));
        {
            CudaTierDefaults unpacked_bpcal{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(d_bpcal),
                                                        unpacked_bpcal);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bpcal),
                                                           unpacked_bpcal);
            CHECK(defaults_equal(unpacked_bpcal, d_bpcal));
        }

        CudaTierDefaults d_cpca{};
        d_cpca.cuda_cpasync_ca = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_cpca) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_cpca) == (uint64_t(1) << 48));

        CudaTierDefaults d_q6ca{};
        d_q6ca.wide_q6k_cpasync = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_q6ca) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_q6ca) == (uint64_t(1) << 49));

        CudaTierDefaults d_kq512{};
        d_kq512.cuda_moe_kquant_nt512 = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_kq512) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_kq512) == (uint64_t(1) << 50));

        CudaTierDefaults d_br64{};
        d_br64.cuda_bmtp_r64 = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_br64) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_br64) == (uint64_t(1) << 51));

        CudaTierDefaults d_bgro{};
        d_bgro.cuda_bmtp_gdn_ro = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_bgro) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bgro) == (uint64_t(1) << 52));

        CudaTierDefaults d_wpm{};
        d_wpm.win_persistent_mirror = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_wpm) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_wpm) == (uint64_t(1) << 53));
        {
            CudaTierDefaults unpacked_wpm{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(d_wpm), unpacked_wpm);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(d_wpm),
                                                           unpacked_wpm);
            CHECK(defaults_equal(unpacked_wpm, d_wpm));
        }

        CudaTierDefaults d_q8n{};
        d_q8n.q8_tma_bk64_narrow = true;
        CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_q8n) == (uint64_t(1) << 11));
        CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_q8n) == (uint64_t(1) << 54));
        {
            CudaTierDefaults unpacked_q8n{};
            cuda_detail::detail::unpack_cuda_tier_flags(cuda_detail::detail::pack_cuda_tier_flags(d_q8n),
                                                        unpacked_q8n);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(cuda_detail::detail::pack_cuda_tier_flags_hi(d_q8n),
                                                           unpacked_q8n);
            CHECK(defaults_equal(unpacked_q8n, d_q8n));
        }

        // sm121-gb10 Qwen4 high-concurrency defaults auto-numbered via STRATA_CUDA_TIER_FLAG_SLOTS
        // (consecutive immediately after q8_tma_bk64_narrow) + multi-word & seqlock round-trip.
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_nvfp4) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::q8_tma_bk64_narrow) + 1u,
                      "cuda_moe_nvfp4 must auto-increment immediately after q8_tma_bk64_narrow");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::pack_head_batch) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_nvfp4) + 1u,
                      "pack_head_batch must auto-increment immediately after cuda_moe_nvfp4");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::bco_fuse_first_step) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::pack_head_batch) + 1u,
                      "bco_fuse_first_step must auto-increment immediately after pack_head_batch");
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_nvfp4);
            CudaTierDefaults d_mnv4{};
            d_mnv4.cuda_moe_nvfp4 = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_mnv4);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_mnv4) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_mnv4) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_mnv4));
            CudaTierDefaults unp_legacy{};
            cuda_detail::detail::unpack_cuda_tier_flags(words[0], unp_legacy);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(words[1], unp_legacy);
            CHECK(defaults_equal(unp_legacy, d_mnv4));
            set_active_cuda_tier_defaults(d_mnv4);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_mnv4));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::pack_head_batch);
            CudaTierDefaults d_phb{};
            d_phb.pack_head_batch = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_phb);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_phb) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_phb) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_phb));
            CudaTierDefaults unp_legacy{};
            cuda_detail::detail::unpack_cuda_tier_flags(words[0], unp_legacy);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(words[1], unp_legacy);
            CHECK(defaults_equal(unp_legacy, d_phb));
            set_active_cuda_tier_defaults(d_phb);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_phb));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::bco_fuse_first_step);
            CudaTierDefaults d_bffs{};
            d_bffs.bco_fuse_first_step = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_bffs);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_bffs) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bffs) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_bffs));
            CudaTierDefaults unp_legacy{};
            cuda_detail::detail::unpack_cuda_tier_flags(words[0], unp_legacy);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(words[1], unp_legacy);
            CHECK(defaults_equal(unp_legacy, d_bffs));
            set_active_cuda_tier_defaults(d_bffs);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_bffs));
        }
        // sm120-8g-wddm-32g Win8G fast doorbell & oversize tiered cache defaults auto-numbered via
        // STRATA_CUDA_TIER_FLAG_SLOTS (consecutive immediately after bco_fuse_first_step) + round-trip.
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_bell_fast) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::bco_fuse_first_step) + 1u,
                      "cuda_bell_fast must auto-increment immediately after bco_fuse_first_step");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::win_tiered_cold_cache) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_bell_fast) + 1u,
                      "win_tiered_cold_cache must auto-increment immediately after cuda_bell_fast");
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_bell_fast);
            CudaTierDefaults d_cbf{};
            d_cbf.cuda_bell_fast = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_cbf);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_cbf) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_cbf) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_cbf));
            CudaTierDefaults unp_legacy{};
            cuda_detail::detail::unpack_cuda_tier_flags(words[0], unp_legacy);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(words[1], unp_legacy);
            CHECK(defaults_equal(unp_legacy, d_cbf));
            set_active_cuda_tier_defaults(d_cbf);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_cbf));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::win_tiered_cold_cache);
            CudaTierDefaults d_wtc{};
            d_wtc.win_tiered_cold_cache = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_wtc);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_wtc) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_wtc) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_wtc));
            CudaTierDefaults unp_legacy{};
            cuda_detail::detail::unpack_cuda_tier_flags(words[0], unp_legacy);
            cuda_detail::detail::unpack_cuda_tier_flags_hi(words[1], unp_legacy);
            CHECK(defaults_equal(unp_legacy, d_wtc));
            set_active_cuda_tier_defaults(d_wtc);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_wtc));
        }
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_flat_prefill) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::coalesce_shared_prefix_bco_auto) + 1u,
                      "cuda_batch_hk_flat_prefill must auto-increment immediately after coalesce_shared_prefix_bco_auto");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_decoupled_prefill) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_flat_prefill) + 1u,
                      "cuda_qsa_decoupled_prefill must auto-increment immediately after cuda_batch_hk_flat_prefill");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_f16pv) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_decoupled_prefill) + 1u,
                      "cuda_qsa_pair_nvfp4_f16pv must auto-increment immediately after cuda_qsa_decoupled_prefill");
        {
            constexpr size_t kBit =
                static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_flat_prefill);
            CudaTierDefaults d_hkf{};
            d_hkf.cuda_batch_hk_flat_prefill = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_hkf);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_hkf) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_hkf) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_hkf));
            set_active_cuda_tier_defaults(d_hkf);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_hkf));
        }
        {
            constexpr size_t kBit =
                static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_decoupled_prefill);
            CudaTierDefaults d_qdec{};
            d_qdec.cuda_qsa_decoupled_prefill = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_qdec);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_qdec) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_qdec) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_qdec));
            set_active_cuda_tier_defaults(d_qdec);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_qdec));
        }
        {
            constexpr size_t kBit =
                static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_f16pv);
            CudaTierDefaults d_f16pv{};
            d_f16pv.cuda_qsa_pair_nvfp4_f16pv = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_f16pv);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_f16pv) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_f16pv) == words[1]);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_f16pv));
            set_active_cuda_tier_defaults(d_f16pv);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_f16pv));
        }
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_seg) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_f16pv) + 1u,
                      "cuda_batch_hk_seg must auto-increment immediately after cuda_qsa_pair_nvfp4_f16pv");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_seg) == 128u,
                      "cuda_batch_hk_seg crosses into word 2 at logical bit 128");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::auto_ple_direct) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_seg) + 1u,
                      "auto_ple_direct must auto-increment immediately after cuda_batch_hk_seg");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::auto_ple_direct) == 129u,
                      "auto_ple_direct must live at logical bit 129 (word 2 bit 1)");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::wide_mmvq_cg_smemx) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::auto_ple_direct) + 1u,
                      "wide_mmvq_cg_smemx must auto-increment immediately after auto_ple_direct");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_q8_f16pv) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::wide_mmvq_cg_smemx) + 1u,
                      "cuda_qsa_pair_q8_f16pv must auto-increment immediately after wide_mmvq_cg_smemx");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::df2_ctx_batch_tc) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_q8_f16pv) + 1u,
                      "df2_ctx_batch_tc must auto-increment immediately after cuda_qsa_pair_q8_f16pv");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::df2_ctx_batch_tc) + 1u,
                      "cuda_q8_ldsm_pipe must auto-increment immediately after df2_ctx_batch_tc");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_bscores_f16acc) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe) + 1u,
                      "cuda_qsa_bscores_f16acc must auto-increment immediately after cuda_q8_ldsm_pipe");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_gr_up_mbarrier_overlap) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_bscores_f16acc) + 1u,
                      "cuda_gr_up_mbarrier_overlap must auto-increment immediately after cuda_qsa_bscores_f16acc");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qwen4_lazy_preload) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_gr_up_mbarrier_overlap) + 1u,
                      "cuda_qwen4_lazy_preload must auto-increment immediately after cuda_gr_up_mbarrier_overlap");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::q8_ws_tma_layer_scratch) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qwen4_lazy_preload) + 1u,
                      "q8_ws_tma_layer_scratch must auto-increment immediately after cuda_qwen4_lazy_preload");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_f32_small_tf32) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::q8_ws_tma_layer_scratch) + 1u,
                      "cuda_f32_small_tf32 must auto-increment immediately after q8_ws_tma_layer_scratch");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_agg_bf16_r) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_f32_small_tf32) + 1u,
                      "cuda_agg_bf16_r must auto-increment immediately after cuda_f32_small_tf32");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe64) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_agg_bf16_r) + 1u,
                      "cuda_q8_ldsm_pipe64 must auto-increment immediately after cuda_agg_bf16_r");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_mxf4qk) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe64) + 1u,
                      "cuda_qsa_pair_nvfp4_mxf4qk must auto-increment immediately after cuda_q8_ldsm_pipe64");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_score_bf16) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_mxf4qk) + 1u,
                      "cuda_qsa_score_bf16 must auto-increment immediately after cuda_qsa_pair_nvfp4_mxf4qk");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_regslab_ple_mlock) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_score_bf16) + 1u,
                      "cuda_hk_regslab_ple_mlock must auto-increment immediately after cuda_qsa_score_bf16");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_kquant_tc_ext) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_regslab_ple_mlock) + 1u,
                      "cuda_moe_kquant_tc_ext must auto-increment immediately after cuda_hk_regslab_ple_mlock");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_iq2_tc) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_kquant_tc_ext) + 1u,
                      "cuda_moe_iq2_tc must auto-increment immediately after cuda_moe_kquant_tc_ext");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_kquant_dn_strip) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_iq2_tc) + 1u,
                      "cuda_moe_kquant_dn_strip must auto-increment immediately after cuda_moe_iq2_tc");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hybrid_cold) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_kquant_dn_strip) + 1u,
                      "cuda_hybrid_cold must auto-increment immediately after cuda_moe_kquant_dn_strip");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_mtp_auto) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hybrid_cold) + 1u,
                      "cuda_batch_mtp_auto must auto-increment immediately after cuda_hybrid_cold");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::coalesce_wave_stabilize_auto) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_mtp_auto) + 1u,
                      "coalesce_wave_stabilize_auto must auto-increment immediately after cuda_batch_mtp_auto");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_ul_prefill_drain_decode) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::coalesce_wave_stabilize_auto) + 1u,
                      "cuda_ul_prefill_drain_decode must auto-increment immediately after coalesce_wave_stabilize_auto");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_cow_pinned_ring) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_ul_prefill_drain_decode) + 1u,
                      "cuda_cow_pinned_ring must auto-increment immediately after cuda_ul_prefill_drain_decode");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_compact_idx_save) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_cow_pinned_ring) + 1u,
                      "cuda_compact_idx_save must auto-increment immediately after cuda_cow_pinned_ring");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_cascade_wave_align) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_compact_idx_save) + 1u,
                      "muse_cascade_wave_align must auto-increment immediately after cuda_compact_idx_save");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_fdec_wave_k64) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_cascade_wave_align) + 1u,
                      "muse_fdec_wave_k64 must auto-increment immediately after muse_cascade_wave_align");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_fattn_mxf4qk) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_fdec_wave_k64) + 1u,
                      "muse_fattn_mxf4qk must auto-increment immediately after muse_fdec_wave_k64");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_nvfp4_weight_cache) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_fattn_mxf4qk) + 1u,
                      "muse_nvfp4_weight_cache must auto-increment immediately after muse_fattn_mxf4qk");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_muse_co_df2_fair_share) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_nvfp4_weight_cache) + 1u,
                      "cuda_muse_co_df2_fair_share must auto-increment immediately after muse_nvfp4_weight_cache");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_agg_coread_borrow) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_muse_co_df2_fair_share) + 1u,
                      "cuda_agg_coread_borrow must auto-increment immediately after cuda_muse_co_df2_fair_share");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_slab_pool) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_agg_coread_borrow) + 1u,
                      "cuda_batch_hk_slab_pool must auto-increment immediately after cuda_agg_coread_borrow");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_opt_prefill) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_slab_pool) + 1u,
                      "cuda_hk_opt_prefill must auto-increment immediately after cuda_batch_hk_slab_pool");
        static_assert(static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::df2_screen_slice) ==
                          static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_opt_prefill) + 1u,
                      "df2_screen_slice must auto-increment immediately after cuda_hk_opt_prefill");
        static_assert(cuda_detail::detail::kCudaTierFlagCount == 162u &&
                          cuda_detail::detail::kCudaTierFlagWords == 3u,
                      "162 logical slots must fit cleanly inside 3 uint64_t words (word 2 bits 0..33)");
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_cascade_wave_align);
            static_assert(kBit == 153u && kBit / 64u == 2u && kBit % 64u == 25u,
                          "muse_cascade_wave_align must live at words[2] bit 25 (logical bit 153)");
            CudaTierDefaults d_cwa{};
            d_cwa.muse_cascade_wave_align = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_cwa);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 25));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_cwa));
            set_active_cuda_tier_defaults(d_cwa);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_cwa));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_bscores_f16acc);
            static_assert(kBit / 64u == 2u && kBit % 64u == 6u,
                          "cuda_qsa_bscores_f16acc must live at words[2] bit 6");
            CudaTierDefaults d_bsf{};
            d_bsf.cuda_qsa_bscores_f16acc = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_bsf);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 6));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_bsf));
            set_active_cuda_tier_defaults(d_bsf);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_bsf));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe);
            static_assert(kBit == 133u && kBit / 64u == 2u && kBit % 64u == 5u,
                          "cuda_q8_ldsm_pipe must live at words[2] bit 5 (logical bit 133)");
            CudaTierDefaults d_q8p{};
            d_q8p.cuda_q8_ldsm_pipe = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_q8p);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 5));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_q8p));
            set_active_cuda_tier_defaults(d_q8p);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_q8p));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::q8_ws_tma_layer_scratch);
            static_assert(kBit / 64u == 2u && kBit % 64u == 9u,
                          "q8_ws_tma_layer_scratch must live at words[2] bit 9");
            CudaTierDefaults d_wls{};
            d_wls.q8_ws_tma_layer_scratch = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_wls);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 9));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_wls));
            set_active_cuda_tier_defaults(d_wls);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_wls));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_agg_bf16_r);
            static_assert(kBit / 64u == 2u && kBit % 64u == 11u,
                          "cuda_agg_bf16_r must live at words[2] bit 11");
            CudaTierDefaults d_bf16r{};
            d_bf16r.cuda_agg_bf16_r = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_bf16r);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 11));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_bf16r));
            set_active_cuda_tier_defaults(d_bf16r);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_bf16r));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_q8_f16pv);
            static_assert(kBit / 64u == 2u && kBit % 64u == 3u,
                          "cuda_qsa_pair_q8_f16pv must live at words[2] bit 3");
            CudaTierDefaults d_q8f{};
            d_q8f.cuda_qsa_pair_q8_f16pv = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_q8f);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 3));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_q8f));
            set_active_cuda_tier_defaults(d_q8f);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_q8f));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::df2_ctx_batch_tc);
            static_assert(kBit / 64u == 2u && kBit % 64u == 4u,
                          "df2_ctx_batch_tc must live at words[2] bit 4");
            CudaTierDefaults d_btc{};
            d_btc.df2_ctx_batch_tc = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_btc);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 4));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_btc));
            set_active_cuda_tier_defaults(d_btc);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_btc));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_seg);
            static_assert(kBit / 64u == 2u && kBit % 64u == 0u,
                          "cuda_batch_hk_seg must live at words[2] bit 0");
            CudaTierDefaults d_bhk{};
            d_bhk.cuda_batch_hk_seg = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_bhk);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 0));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_bhk) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_bhk) == 0u);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_bhk));
            CudaTierDefaults unp_w2{};
            cuda_detail::detail::unpack_cuda_tier_flag_word<2>(words[2], unp_w2);
            CHECK(defaults_equal(unp_w2, d_bhk));
            set_active_cuda_tier_defaults(d_bhk);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_bhk));
        }
        {
            constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::auto_ple_direct);
            static_assert(kBit / 64u == 2u && kBit % 64u == 1u,
                          "auto_ple_direct must live at words[2] bit 1");
            CudaTierDefaults d_apd{};
            d_apd.auto_ple_direct = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_apd);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[1] == 0u);
            CHECK(words[2] == (uint64_t(1) << 1));
            CHECK(cuda_detail::detail::pack_cuda_tier_flags(d_apd) == words[0]);
            CHECK(cuda_detail::detail::pack_cuda_tier_flags_hi(d_apd) == 0u);
            CudaTierDefaults unp{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
            CHECK(defaults_equal(unp, d_apd));
            CudaTierDefaults unp_w2{};
            cuda_detail::detail::unpack_cuda_tier_flag_word<2>(words[2], unp_w2);
            CHECK(defaults_equal(unp_w2, d_apd));
            set_active_cuda_tier_defaults(d_apd);
            CHECK(defaults_equal(active_cuda_tier_defaults(), d_apd));
        }
        reset_active_cuda_tier_defaults();

        CudaTierDefaults d_all_hi{};
        d_all_hi.nvfp4_gpu_group = true;
        d_all_hi.cuda_moe_kquant_tc = true;
        d_all_hi.win_read_cached_normal = true;
        d_all_hi.cuda_agg_async_overlap = true;
        d_all_hi.cuda_vmm_inplace_resize = true;
        d_all_hi.cuda_moe_nvfp4_fused_aux = true;
        d_all_hi.solo_leviathan_dcut = true;
        d_all_hi.cuda_agg_bco = true;
        d_all_hi.bco_multi_wave = true;
        d_all_hi.bulk_pin_hot_rank = true;
        d_all_hi.direct_bulk_swap = true;
        d_all_hi.cuda_window_full_graph = true;
        d_all_hi.cuda_shexp_side_overlap = true;
        d_all_hi.cuda_gdn_mid_chain = true;
        d_all_hi.prefill_q8_fuse = true;
        d_all_hi.prefill_bf16_act = true;
        d_all_hi.nvfp4_scatter_strip = true;
        d_all_hi.nvfp4_x2_sm120 = true;
        d_all_hi.q8_ws_tma_bk128 = true;
        d_all_hi.muse_kv_cow = true;
        d_all_hi.muse_cascade_attn = true;
        d_all_hi.muse_pack_prefill = true;
        d_all_hi.muse_wide_fast = true;
        d_all_hi.fast_head_norm_rope = true;
        d_all_hi.df2_b16_fast = true;
        d_all_hi.draft_screen = true;
        d_all_hi.df2_gpu_embed = true;
        d_all_hi.muse_nvfp4_d128 = true;
        d_all_hi.nvfp4_keep_scratch = true;
        d_all_hi.muse_df2_gpu_ring = true;
        d_all_hi.df2_ctx_cublas = true;
        d_all_hi.muse_dcut_low_slope = true;
        d_all_hi.muse_q8_decode_v2 = true;
        d_all_hi.nvfp4_no_streamk = true;
        d_all_hi.wide_fast_n64_gt32 = true;
        d_all_hi.cuda_uma_drop = true;
        d_all_hi.dense_solo_full_piece = true;
        d_all_hi.cuda_muse_batch_df2 = true;
        d_all_hi.muse_nvfp4_dense = true;
        d_all_hi.cuda_muse_batch_df2_nvfp4_only = true;
        d_all_hi.cuda_bf16_tc_r128 = true;
        d_all_hi.shared_hn_scratch = true;
        d_all_hi.cuda_q80_wide_tc = true;
        d_all_hi.cuda_gdn_ro_wide = true;
        d_all_hi.cuda_draft_chain_graph = true;
        d_all_hi.cuda_batch_mtp_wide = true;
        d_all_hi.batch_partial_gdn_ro = true;
        d_all_hi.bulk_pin_cuda_agg_loan = true;
        d_all_hi.cuda_cpasync_ca = true;
        d_all_hi.wide_q6k_cpasync = true;
        d_all_hi.cuda_moe_kquant_nt512 = true;
        d_all_hi.cuda_bmtp_r64 = true;
        d_all_hi.cuda_bmtp_gdn_ro = true;
        d_all_hi.win_persistent_mirror = true;
        d_all_hi.q8_tma_bk64_narrow = true;
        d_all_hi.cuda_moe_nvfp4 = true;
        d_all_hi.pack_head_batch = true;
        d_all_hi.bco_fuse_first_step = true;
        d_all_hi.cuda_bell_fast = true;
        d_all_hi.win_tiered_cold_cache = true;
        d_all_hi.coalesce_shared_prefix_bco_auto = true;
        d_all_hi.cuda_batch_hk_flat_prefill = true;
        d_all_hi.cuda_qsa_decoupled_prefill = true;
        d_all_hi.cuda_qsa_pair_nvfp4_f16pv = true;
        const uint64_t packed_all_lo = cuda_detail::detail::pack_cuda_tier_flags(d_all_hi);
        const uint64_t packed_all_hi = cuda_detail::detail::pack_cuda_tier_flags_hi(d_all_hi);
        CHECK(packed_all_lo == (uint64_t(1) << 11));
        constexpr size_t kHiBitsCount =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_f16pv) - 64u + 1u;
        static_assert(kHiBitsCount == 64u, "word 1 (bits 64..127) must be completely full");
        constexpr uint64_t kExpectedHiMask =
            (kHiBitsCount >= 64u) ? ~uint64_t(0)
                                  : ((uint64_t(1) << (kHiBitsCount < 64u ? kHiBitsCount : 0u)) - 1u);
        CHECK(packed_all_hi == kExpectedHiMask);
        CHECK(packed_all_hi == ~uint64_t(0));
        CudaTierDefaults unpacked_all{};
        cuda_detail::detail::unpack_cuda_tier_flags(packed_all_lo, unpacked_all);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(packed_all_hi, unpacked_all);
        CHECK(defaults_equal(unpacked_all, d_all_hi));

        // Companion 3-word boundary test: all 64 bits of word 1 + word 2 bits 0..33 (..., cuda_batch_hk_slab_pool, cuda_hk_opt_prefill, df2_screen_slice).
        CudaTierDefaults d_all_hi_and_w2 = d_all_hi;
        d_all_hi_and_w2.cuda_batch_hk_seg = true;
        d_all_hi_and_w2.auto_ple_direct = true;
        d_all_hi_and_w2.wide_mmvq_cg_smemx = true;
        d_all_hi_and_w2.cuda_qsa_pair_q8_f16pv = true;
        d_all_hi_and_w2.df2_ctx_batch_tc = true;
        d_all_hi_and_w2.cuda_q8_ldsm_pipe = true;
        d_all_hi_and_w2.cuda_qsa_bscores_f16acc = true;
        d_all_hi_and_w2.cuda_gr_up_mbarrier_overlap = true;
        d_all_hi_and_w2.cuda_qwen4_lazy_preload = true;
        d_all_hi_and_w2.q8_ws_tma_layer_scratch = true;
        d_all_hi_and_w2.cuda_f32_small_tf32 = true;
        d_all_hi_and_w2.cuda_agg_bf16_r = true;
        d_all_hi_and_w2.cuda_q8_ldsm_pipe64 = true;
        d_all_hi_and_w2.cuda_qsa_pair_nvfp4_mxf4qk = true;
        d_all_hi_and_w2.cuda_qsa_score_bf16 = true;
        d_all_hi_and_w2.cuda_hk_regslab_ple_mlock = true;
        d_all_hi_and_w2.cuda_moe_kquant_tc_ext = true;
        d_all_hi_and_w2.cuda_moe_iq2_tc = true;
        d_all_hi_and_w2.cuda_moe_kquant_dn_strip = true;
        d_all_hi_and_w2.cuda_hybrid_cold = true;
        d_all_hi_and_w2.cuda_batch_mtp_auto = true;
        d_all_hi_and_w2.coalesce_wave_stabilize_auto = true;
        d_all_hi_and_w2.cuda_ul_prefill_drain_decode = true;
        d_all_hi_and_w2.cuda_cow_pinned_ring = true;
        d_all_hi_and_w2.cuda_compact_idx_save = true;
        d_all_hi_and_w2.muse_cascade_wave_align = true;
        d_all_hi_and_w2.muse_fdec_wave_k64 = true;
        d_all_hi_and_w2.muse_fattn_mxf4qk = true;
        d_all_hi_and_w2.muse_nvfp4_weight_cache = true;
        d_all_hi_and_w2.cuda_muse_co_df2_fair_share = true;
        d_all_hi_and_w2.cuda_agg_coread_borrow = true;
        d_all_hi_and_w2.cuda_batch_hk_slab_pool = true;
        d_all_hi_and_w2.cuda_hk_opt_prefill = true;
        d_all_hi_and_w2.df2_screen_slice = true;
        const auto words_all = cuda_detail::detail::pack_cuda_tier_flag_words(d_all_hi_and_w2);
        CHECK(words_all[0] == (uint64_t(1) << 11));
        CHECK(words_all[1] == ~uint64_t(0));
        CHECK(words_all[2] ==
              ((uint64_t(1) << 0) | (uint64_t(1) << 1) | (uint64_t(1) << 2) | (uint64_t(1) << 3) |
               (uint64_t(1) << 4) | (uint64_t(1) << 5) | (uint64_t(1) << 6) | (uint64_t(1) << 7) |
               (uint64_t(1) << 8) | (uint64_t(1) << 9) | (uint64_t(1) << 10) | (uint64_t(1) << 11) |
               (uint64_t(1) << 12) | (uint64_t(1) << 13) | (uint64_t(1) << 14) | (uint64_t(1) << 15) |
               (uint64_t(1) << 16) | (uint64_t(1) << 17) | (uint64_t(1) << 18) | (uint64_t(1) << 19) |
               (uint64_t(1) << 20) | (uint64_t(1) << 21) | (uint64_t(1) << 22) | (uint64_t(1) << 23) |
               (uint64_t(1) << 24) | (uint64_t(1) << 25) | (uint64_t(1) << 26) | (uint64_t(1) << 27) |
               (uint64_t(1) << 28) | (uint64_t(1) << 29) | (uint64_t(1) << 30) | (uint64_t(1) << 31) |
               (uint64_t(1) << 32) | (uint64_t(1) << 33)));
        CudaTierDefaults unpacked_3w{};
        cuda_detail::detail::unpack_cuda_tier_flag_words(words_all, unpacked_3w);
        CHECK(defaults_equal(unpacked_3w, d_all_hi_and_w2));
        set_active_cuda_tier_defaults(d_all_hi_and_w2);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_all_hi_and_w2));
        reset_active_cuda_tier_defaults();
        // Legacy 2-word unpack must leave word-2 fields untouched (no word-1/word-2 bleed).
        CudaTierDefaults legacy_w2_false{};
        cuda_detail::detail::unpack_cuda_tier_flags(words_all[0], legacy_w2_false);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(words_all[1], legacy_w2_false);
        CHECK(!legacy_w2_false.cuda_batch_hk_seg);
        CHECK(!legacy_w2_false.auto_ple_direct);
        CHECK(!legacy_w2_false.wide_mmvq_cg_smemx);
        CHECK(!legacy_w2_false.cuda_qsa_pair_q8_f16pv);
        CHECK(!legacy_w2_false.df2_ctx_batch_tc);
        CHECK(!legacy_w2_false.cuda_q8_ldsm_pipe);
        CHECK(!legacy_w2_false.cuda_qsa_bscores_f16acc);
        CHECK(!legacy_w2_false.cuda_gr_up_mbarrier_overlap);
        CHECK(!legacy_w2_false.cuda_qwen4_lazy_preload);
        CHECK(!legacy_w2_false.q8_ws_tma_layer_scratch);
        CHECK(!legacy_w2_false.cuda_f32_small_tf32);
        CHECK(!legacy_w2_false.cuda_agg_bf16_r);
        CHECK(!legacy_w2_false.cuda_q8_ldsm_pipe64);
        CHECK(!legacy_w2_false.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(!legacy_w2_false.cuda_qsa_score_bf16);
        CHECK(!legacy_w2_false.cuda_hk_regslab_ple_mlock);
        CHECK(!legacy_w2_false.cuda_moe_kquant_tc_ext);
        CHECK(!legacy_w2_false.cuda_moe_iq2_tc);
        CHECK(!legacy_w2_false.cuda_moe_kquant_dn_strip);
        CHECK(!legacy_w2_false.cuda_hybrid_cold);
        CHECK(!legacy_w2_false.cuda_batch_mtp_auto);
        CHECK(!legacy_w2_false.coalesce_wave_stabilize_auto);
        CHECK(!legacy_w2_false.cuda_ul_prefill_drain_decode);
        CHECK(!legacy_w2_false.cuda_cow_pinned_ring);
        CHECK(!legacy_w2_false.cuda_compact_idx_save);
        CHECK(!legacy_w2_false.muse_cascade_wave_align);
        CHECK(!legacy_w2_false.muse_fdec_wave_k64);
        CHECK(!legacy_w2_false.muse_fattn_mxf4qk);
        CHECK(!legacy_w2_false.muse_nvfp4_weight_cache);
        CHECK(!legacy_w2_false.cuda_muse_co_df2_fair_share);
        CHECK(!legacy_w2_false.cuda_agg_coread_borrow);
        CHECK(!legacy_w2_false.cuda_batch_hk_slab_pool);
        CHECK(!legacy_w2_false.cuda_hk_opt_prefill);
        CHECK(!legacy_w2_false.df2_screen_slice);
        CHECK(defaults_equal(legacy_w2_false, d_all_hi));
        CudaTierDefaults legacy_w2_true{};
        legacy_w2_true.cuda_batch_hk_seg = true;
        legacy_w2_true.auto_ple_direct = true;
        legacy_w2_true.wide_mmvq_cg_smemx = true;
        legacy_w2_true.cuda_qsa_pair_q8_f16pv = true;
        legacy_w2_true.df2_ctx_batch_tc = true;
        legacy_w2_true.cuda_q8_ldsm_pipe = true;
        legacy_w2_true.cuda_qsa_bscores_f16acc = true;
        legacy_w2_true.cuda_gr_up_mbarrier_overlap = true;
        legacy_w2_true.cuda_qwen4_lazy_preload = true;
        legacy_w2_true.q8_ws_tma_layer_scratch = true;
        legacy_w2_true.cuda_f32_small_tf32 = true;
        legacy_w2_true.cuda_agg_bf16_r = true;
        legacy_w2_true.cuda_q8_ldsm_pipe64 = true;
        legacy_w2_true.cuda_qsa_pair_nvfp4_mxf4qk = true;
        legacy_w2_true.cuda_qsa_score_bf16 = true;
        legacy_w2_true.cuda_hk_regslab_ple_mlock = true;
        legacy_w2_true.cuda_moe_kquant_tc_ext = true;
        legacy_w2_true.cuda_moe_iq2_tc = true;
        legacy_w2_true.cuda_moe_kquant_dn_strip = true;
        legacy_w2_true.cuda_hybrid_cold = true;
        legacy_w2_true.cuda_batch_mtp_auto = true;
        legacy_w2_true.coalesce_wave_stabilize_auto = true;
        legacy_w2_true.cuda_ul_prefill_drain_decode = true;
        legacy_w2_true.cuda_cow_pinned_ring = true;
        legacy_w2_true.cuda_compact_idx_save = true;
        legacy_w2_true.muse_cascade_wave_align = true;
        legacy_w2_true.muse_fdec_wave_k64 = true;
        legacy_w2_true.muse_fattn_mxf4qk = true;
        legacy_w2_true.muse_nvfp4_weight_cache = true;
        legacy_w2_true.cuda_muse_co_df2_fair_share = true;
        legacy_w2_true.cuda_agg_coread_borrow = true;
        legacy_w2_true.cuda_batch_hk_slab_pool = true;
        legacy_w2_true.cuda_hk_opt_prefill = true;
        legacy_w2_true.df2_screen_slice = true;
        cuda_detail::detail::unpack_cuda_tier_flags(words_all[0], legacy_w2_true);
        cuda_detail::detail::unpack_cuda_tier_flags_hi(words_all[1], legacy_w2_true);
        CHECK(legacy_w2_true.cuda_batch_hk_seg);
        CHECK(legacy_w2_true.auto_ple_direct);
        CHECK(legacy_w2_true.wide_mmvq_cg_smemx);
        CHECK(legacy_w2_true.cuda_qsa_pair_q8_f16pv);
        CHECK(legacy_w2_true.df2_ctx_batch_tc);
        CHECK(legacy_w2_true.cuda_q8_ldsm_pipe);
        CHECK(legacy_w2_true.cuda_qsa_bscores_f16acc);
        CHECK(legacy_w2_true.cuda_gr_up_mbarrier_overlap);
        CHECK(legacy_w2_true.cuda_qwen4_lazy_preload);
        CHECK(legacy_w2_true.q8_ws_tma_layer_scratch);
        CHECK(legacy_w2_true.cuda_f32_small_tf32);
        CHECK(legacy_w2_true.cuda_agg_bf16_r);
        CHECK(legacy_w2_true.cuda_q8_ldsm_pipe64);
        CHECK(legacy_w2_true.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(legacy_w2_true.cuda_qsa_score_bf16);
        CHECK(legacy_w2_true.cuda_hk_regslab_ple_mlock);
        CHECK(legacy_w2_true.cuda_moe_kquant_tc_ext);
        CHECK(legacy_w2_true.cuda_moe_iq2_tc);
        CHECK(legacy_w2_true.cuda_moe_kquant_dn_strip);
        CHECK(legacy_w2_true.cuda_hybrid_cold);
        CHECK(legacy_w2_true.cuda_batch_mtp_auto);
        CHECK(legacy_w2_true.coalesce_wave_stabilize_auto);
        CHECK(legacy_w2_true.cuda_ul_prefill_drain_decode);
        CHECK(legacy_w2_true.cuda_cow_pinned_ring);
        CHECK(legacy_w2_true.cuda_compact_idx_save);
        CHECK(legacy_w2_true.muse_cascade_wave_align);
        CHECK(legacy_w2_true.muse_fdec_wave_k64);
        CHECK(legacy_w2_true.muse_fattn_mxf4qk);
        CHECK(legacy_w2_true.muse_nvfp4_weight_cache);
        CHECK(legacy_w2_true.cuda_muse_co_df2_fair_share);
        CHECK(legacy_w2_true.cuda_agg_coread_borrow);
        CHECK(legacy_w2_true.cuda_batch_hk_slab_pool);
        CHECK(legacy_w2_true.cuda_hk_opt_prefill);
        CHECK(legacy_w2_true.df2_screen_slice);
        CHECK(defaults_equal(legacy_w2_true, d_all_hi_and_w2));
    }

    // Round-trip all integer and floating-point fields with distinct non-default values.
    {
        CudaTierDefaults custom{};
        custom.win_mirror_default = 1;
        custom.win_read_ahead_default = 1;
        custom.draft_cache_boost = 1.75f;
        custom.pinned_row_ring_mib = 32;
        custom.cuda_agg_win_outer = 17408;
        custom.cuda_agg_ring_stage = 3;
        custom.cuda_agg_ring_stage_cap_mib = 192;
        custom.ple_win_stride = -1;
        custom.partial_writing_chunk = 4096;
        custom.cuda_pinned_park_mib = 1024;
        custom.win_pvm_stage = 1;
        custom.default_prompt_batch = 4096;
        custom.default_solo_prompt_batch = 16384;
        custom.q8_prefill_grp = 256;
        custom.mtp_draft_tier0_rows = 40960;
        custom.flash128_v2_mode = 2;
        custom.nvfp4_prefill_mode = 2;
        custom.nvfp4_gu_tile_n = 4096;
        custom.nvfp4_min_rows = 128;
        custom.muse_prompt_batch = 4096;
        custom.cuda_muse_batch_df2_max_c = 8;
        custom.cuda_muse_batch_df2_max_r = 64;
        custom.cuda_batch_mtp_k_mode = 2;
        custom.cuda_step_rmax = 256;
        custom.vram_reserve_cap_mib = 768;
        custom.cuda_qsa_score_l2_cap_mib = 56;
        custom.solo_dcut_min_slope = 0.02;
        custom.cuda_ul_prefill_wave_slots = 4;
        custom.nvfp4_fast = false;
        set_active_cuda_tier_defaults(custom);
        CHECK(defaults_equal(active_cuda_tier_defaults(), custom));
        CHECK(count_active_cuda_tier_features(active_cuda_tier_defaults()) == 29);

        CudaTierDefaults pvm_only{};
        pvm_only.win_pvm_stage = 1;
        set_active_cuda_tier_defaults(pvm_only);
        CHECK(defaults_equal(active_cuda_tier_defaults(), pvm_only));
        CHECK(count_active_cuda_tier_features(pvm_only) == 1);

        CudaTierDefaults grp_only{};
        grp_only.q8_prefill_grp = 128;
        set_active_cuda_tier_defaults(grp_only);
        CHECK(defaults_equal(active_cuda_tier_defaults(), grp_only));
        CHECK(count_active_cuda_tier_features(grp_only) == 1);

        CudaTierDefaults tier0_only{};
        tier0_only.mtp_draft_tier0_rows = 40960;
        set_active_cuda_tier_defaults(tier0_only);
        CHECK(defaults_equal(active_cuda_tier_defaults(), tier0_only));
        CHECK(count_active_cuda_tier_features(tier0_only) == 1);

        CudaTierDefaults slope_only{};
        slope_only.solo_dcut_min_slope = 0.02;
        set_active_cuda_tier_defaults(slope_only);
        CHECK(defaults_equal(active_cuda_tier_defaults(), slope_only));
        CHECK(count_active_cuda_tier_features(slope_only) == 1);
    }

    reset_active_cuda_tier_defaults();
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
}

void test_estimate_partial_cache_expected() {
    const CudaHwTopo sm89 = make_sm89_24g_linux_topo();
    const CudaHwTopo win8g = make_win8g_topo();
    const CudaHwTopo linux96 = make_linux96g_topo();

    // 24 GiB SM89 + 14.5 GiB IQ3_S -> resident (false)
    CHECK(!estimate_partial_cache_expected(sm89, uint64_t(14.5 * double(kGiB)), 23 * kGiB, 0));
    CHECK(!estimate_partial_cache_expected(sm89, uint64_t(14.5 * double(kGiB)), 0, 0));
    // 24 GiB SM89 + 20.5 GiB UD-Q4_K_XL -> partial (true)
    CHECK(estimate_partial_cache_expected(sm89, uint64_t(20.5 * double(kGiB)), 23 * kGiB, 0));
    CHECK(estimate_partial_cache_expected(sm89, uint64_t(20.5 * double(kGiB)), 0, 0));

    // Tightened 8 GiB WDDM boundary: only subtracts max(256 MiB, vram_reserve_bytes) from avail so small
    // models that fit all_cached do NOT false-positive into partial-cache early defaults.
    const uint64_t free_7_2g = uint64_t(7.2 * double(kGiB));
    const uint64_t wddm_budget_default = free_7_2g - 256 * kMiB;  // ~6.95 GiB
    // Small / borderline models that can fit all_cached -> resident (false)
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(2.5 * double(kGiB)), free_7_2g, 0));
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(6.0 * double(kGiB)), free_7_2g, 0));
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(6.8 * double(kGiB)), free_7_2g, 0));
    CHECK(!estimate_partial_cache_expected(win8g, wddm_budget_default, free_7_2g, 0));
    // Models exceeding free_vram - 256 MiB hard reserve floor -> partial (true)
    CHECK(estimate_partial_cache_expected(win8g, wddm_budget_default + 1, free_7_2g, 0));
    CHECK(estimate_partial_cache_expected(win8g, uint64_t(7.0 * double(kGiB)), free_7_2g, 0));
    CHECK(estimate_partial_cache_expected(win8g, 18 * kGiB, free_7_2g, 0));
    // Explicit vram_reserve_bytes on WDDM is NOT double-counted with extra headroom:
    // budget = 7.2 GiB - 512 MiB = 6.7 GiB.
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(6.5 * double(kGiB)), free_7_2g, 512 * kMiB));
    CHECK(estimate_partial_cache_expected(win8g, uint64_t(6.8 * double(kGiB)), free_7_2g, 512 * kMiB));
    // Unknown free_vram (0 -> falls back to total_vram = 8 GiB, budget = 7.75 GiB):
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(6.8 * double(kGiB)), 0, 0));
    CHECK(!estimate_partial_cache_expected(win8g, 8 * kGiB - 256 * kMiB, 0, 0));
    CHECK(estimate_partial_cache_expected(win8g, 8 * kGiB - 256 * kMiB + 1, 0, 0));
    CHECK(estimate_partial_cache_expected(win8g, 18 * kGiB, 0, 0));

    // 96 GiB Linux + 35 GiB UD-Q8_K_XL (with 64 GiB free, 6 GiB reserve) -> resident (false)
    CHECK(!estimate_partial_cache_expected(linux96, 35 * kGiB, 64 * kGiB, 6 * kGiB));
    // Zero / saturating reserve edge cases
    CHECK(!estimate_partial_cache_expected(sm89, 0, 23 * kGiB, 0));
    CHECK(!estimate_partial_cache_expected(CudaHwTopo{}, 10 * kGiB, 0, 0));
    CHECK(estimate_partial_cache_expected(sm89, 1 * kGiB, 23 * kGiB, ~uint64_t(0)));
    CHECK(estimate_partial_cache_expected(win8g, 1 * kGiB, free_7_2g, ~uint64_t(0)));

    // STRATA_GPU_EXPERTS=N (expert_cap) early partial-cache override:
    // Small model that easily fits VRAM still predicts partial cache when expert_cap < total_moe_experts.
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, -1, 160));
    CHECK(estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 0, 160));
    CHECK(estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 40, 160));
    CHECK(estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 159, 160));
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 160, 160));
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 320, 160));
    // Dense model (total_moe_experts == 0) never false-triggers partial cache from expert_cap.
    CHECK(!estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 0, 0));
    // Saturating total_moe_experts never overflows.
    CHECK(estimate_partial_cache_expected(win8g, uint64_t(2.0 * double(kGiB)), free_7_2g, 0, 100, ~uint64_t(0)));
}

void test_static_exclusions_and_policy_wiring() {
    // 1. Pure static exclusion / prerequisite helpers (cross-platform, zero subprocess needed)
    {
        // cuda_step_r64 prerequisite guard (companion switches parse v[0] != '0' as truthy)
        CHECK(resolve_cuda_step_r64_enabled(nullptr, nullptr, nullptr, nullptr, true));
        CHECK(!resolve_cuda_step_r64_enabled(nullptr, nullptr, nullptr, nullptr, false));
        CHECK(!resolve_cuda_step_r64_enabled(nullptr, "0", nullptr, nullptr, true));
        CHECK(!resolve_cuda_step_r64_enabled(nullptr, nullptr, "0", nullptr, true));
        CHECK(!resolve_cuda_step_r64_enabled(nullptr, nullptr, nullptr, "0", true));
        CHECK(resolve_cuda_step_r64_enabled(nullptr, "true", "on", "yes", true));
        CHECK(cuda_step_r64_excluded_by_companions(nullptr, "0", nullptr, nullptr, true));
        CHECK(cuda_step_r64_excluded_by_companions(nullptr, nullptr, "0", nullptr, true));
        CHECK(cuda_step_r64_excluded_by_companions(nullptr, nullptr, nullptr, "0", true));
        CHECK(!cuda_step_r64_excluded_by_companions(nullptr, "true", "on", "yes", true));
        CHECK(!cuda_step_r64_excluded_by_companions("1", "0", nullptr, nullptr, true));
        // Explicit STRATA_POLY_CUDA_STEP_R64=1 wins over partner=0 in step_r64_enabled,
        // while explicit STRATA_POLY_CUDA_STEP_R64=0 disables even when tier default is true.
        CHECK(resolve_cuda_step_r64_enabled("1", "0", "0", "0", false));
        CHECK(resolve_cuda_step_r64_enabled("1", "0", nullptr, nullptr, true));
        CHECK(!resolve_cuda_step_r64_enabled("0", "1", "1", "1", true));

        // Companion readiness honors CudaTierDefaults, v[0] != '0' truthy strings, and explicit =0 rollback
        CudaTierDefaults d96{};
        d96.cuda_gr_planes_mma = true;
        d96.q8p_wide_tc = true;
        d96.cuda_bf16_wide_gemv = true;
        CHECK(resolve_cuda_step_r64_companions_ready(nullptr, nullptr, nullptr, d96));
        CHECK(!resolve_cuda_step_r64_companions_ready("0", nullptr, nullptr, d96));
        CHECK(!resolve_cuda_step_r64_companions_ready(nullptr, "0", nullptr, d96));
        CHECK(!resolve_cuda_step_r64_companions_ready(nullptr, nullptr, "0", d96));
        CHECK(!resolve_cuda_step_r64_companions_ready(nullptr, nullptr, nullptr, CudaTierDefaults{}));
        CHECK(resolve_cuda_step_r64_companions_ready("1", "1", "1", CudaTierDefaults{}));
        CHECK(resolve_cuda_step_r64_companions_ready("true", "on", "yes", CudaTierDefaults{}));

        // cuda_indirect_graph stays compatible with STRATA_POLY_CUDA_KV_COW=1 (cow_mode is keyed in wkey).
        CHECK(resolve_cuda_indirect_graph_enabled(nullptr, nullptr, true));
        CHECK(resolve_cuda_indirect_graph_enabled(nullptr, "0", true));
        CHECK(resolve_cuda_indirect_graph_enabled(nullptr, "1", true));
        CHECK(!resolve_cuda_indirect_graph_enabled(nullptr, "1", false));
        CHECK(resolve_cuda_indirect_graph_enabled("1", "1", true));
        CHECK(resolve_cuda_indirect_graph_enabled("1", "1", false));
        CHECK(!resolve_cuda_indirect_graph_enabled("0", nullptr, true));
        CHECK(!resolve_cuda_indirect_graph_enabled("0", "1", true));

        // idx_pool_fp16 static coupling guard against explicit STRATA_POLY_IDX_POOL_FP16_TC=0
        // and mutual-exclusion yield against explicit STRATA_POLY_CUDA_KV_COW=1.
        CHECK(cuda_idx_pool_fp16_excluded_by_tc(nullptr, "0", true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_tc(nullptr, "1", true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_tc(nullptr, nullptr, true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_tc("1", "0", true));

        CHECK(cuda_idx_pool_fp16_excluded_by_kv_cow(nullptr, "1", true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow(nullptr, "0", true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow(nullptr, "", true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow(nullptr, nullptr, true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow(nullptr, "1", false));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow("1", "1", true));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow("0", "1", true));

        // Pure resolver precedence: auto yields to KV_COW=1 and TC=0; explicit IDX_POOL_FP16=1 wins.
        CHECK(resolve_cuda_idx_pool_fp16_enabled(nullptr, nullptr, nullptr, true));
        CHECK(resolve_cuda_idx_pool_fp16_enabled(nullptr, nullptr, "0", true));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled(nullptr, nullptr, "1", true));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled(nullptr, "0", nullptr, true));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled(nullptr, "0", "1", true));
        CHECK(resolve_cuda_idx_pool_fp16_enabled("1", nullptr, "1", true));
        CHECK(resolve_cuda_idx_pool_fp16_enabled("1", "0", "1", false));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled("0", "1", nullptr, true));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled(nullptr, nullptr, nullptr, false));

        // Pure default-budget resolver for bounded CUDA pinned park arena:
        // zero default_budget_mib stays 0 (solo CLI allocates 0 B); auto-promoted tier caps default
        // min(default_budget_mib, 4096) down to tier_mib; explicit STRATA_POLY_CUDA_PINNED_PARK=1 preserves legacy cap.
        CHECK(resolve_cuda_pinned_park_default_mib(0, nullptr, 1024) == 0);
        CHECK(resolve_cuda_pinned_park_default_mib(-1, nullptr, 1024) == 0);
        CHECK(resolve_cuda_pinned_park_default_mib(0, "1", 1024) == 0);
        CHECK(resolve_cuda_pinned_park_default_mib(512, nullptr, 1024) == 512);
        CHECK(resolve_cuda_pinned_park_default_mib(1024, nullptr, 1024) == 1024);
        CHECK(resolve_cuda_pinned_park_default_mib(2048, nullptr, 1024) == 1024);
        CHECK(resolve_cuda_pinned_park_default_mib(4096, nullptr, 1024) == 1024);
        CHECK(resolve_cuda_pinned_park_default_mib(8192, nullptr, 1024) == 1024);
        CHECK(resolve_cuda_pinned_park_default_mib(4096, "", 1024) == 1024);
        CHECK(resolve_cuda_pinned_park_default_mib(4096, "1", 1024) == 4096);
        CHECK(resolve_cuda_pinned_park_default_mib(8192, "1", 1024) == 4096);
        CHECK(resolve_cuda_pinned_park_default_mib(2048, "1", 1024) == 2048);
        CHECK(resolve_cuda_pinned_park_default_mib(4096, nullptr, 0) == 4096);
        CHECK(resolve_cuda_pinned_park_default_mib(8192, nullptr, 0) == 4096);

        // early=true -> final=baseline transition on 8 GiB WDDM must NEVER drop idx_pool_fp16_tc to SIMT
        // once alloc_caches() has latched FP16+TC, while still honoring explicit STRATA_POLY_IDX_POOL_FP16_TC=0.
        {
            const CudaHwTopo win8g = make_win8g_topo();
            const CudaTierDefaults early_d = cuda_tier_defaults_early(win8g, /*split=*/false,
                                                                      /*partial_cache_expected=*/true,
                                                                      /*autotune=*/true);
            CHECK(early_d.idx_pool_fp16 && early_d.idx_pool_fp16_tc);
            set_active_cuda_tier_defaults(early_d);

            // Simulate Qwen4::alloc_caches() latching FP16 + auto-promoted TC while early defaults are active.
            const bool fp16_latched =
                resolve_cuda_idx_pool_fp16_enabled(nullptr, nullptr, nullptr, active_cuda_tier_defaults().idx_pool_fp16);
            const bool tc_latched =
                should_latch_auto_idx_pool_fp16_tc(fp16_latched, nullptr, active_cuda_tier_defaults().idx_pool_fp16_tc);
            CHECK(fp16_latched && tc_latched);

            // Explicit STRATA_POLY_IDX_POOL_FP16_TC=1 must NOT latch into process-global tier defaults
            // (so baseline/autotune=0 final_d.idx_pool_fp16_tc stays false across engines).
            CHECK(!should_latch_auto_idx_pool_fp16_tc(/*fp16_latched=*/true, "1", /*tier_tc_default=*/false));
            CHECK(!should_latch_auto_idx_pool_fp16_tc(/*fp16_latched=*/true, "1", /*tier_tc_default=*/true));
            CHECK(!should_latch_auto_idx_pool_fp16_tc(/*fp16_latched=*/true, "0", /*tier_tc_default=*/true));
            CHECK(!should_latch_auto_idx_pool_fp16_tc(/*fp16_latched=*/false, nullptr, /*tier_tc_default=*/true));

            // Now fill_expert_cache() settles all_cached == true -> final defaults drop to baseline.
            CudaTierContext final_ctx{};
            final_ctx.all_cached = true;
            CudaTierDefaults final_d = cuda_tier_defaults(win8g, final_ctx, /*autotune=*/true);
            CHECK(!final_d.idx_pool_fp16 && !final_d.idx_pool_fp16_tc);

            // Even BEFORE reconciliation, per-instance tc_latched keeps TC enabled unless env=0.
            CHECK(resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, final_d.idx_pool_fp16_tc, tc_latched));
            CHECK(!resolve_cuda_idx_pool_fp16_tc_enabled("0", final_d.idx_pool_fp16_tc, tc_latched));

            // When autotune == false (or explicit TC=1 was not auto-latched), settled baseline keeps idx_pool_fp16_tc=false.
            {
                const bool autotune_off = false;
                CudaTierDefaults off_d = cuda_tier_defaults(win8g, final_ctx, autotune_off);
                if (autotune_off) reconcile_latched_idx_pool_fp16_tc(off_d, tc_latched);
                CHECK(!off_d.idx_pool_fp16_tc);

                CudaTierDefaults explicit_tc_d = cuda_tier_defaults(win8g, final_ctx, /*autotune=*/true);
                const bool tc_explicit_not_latched =
                    should_latch_auto_idx_pool_fp16_tc(/*fp16_latched=*/true, "1", /*tier_tc_default=*/false);
                reconcile_latched_idx_pool_fp16_tc(explicit_tc_d, tc_explicit_not_latched);
                CHECK(!explicit_tc_d.idx_pool_fp16_tc);
            }

            // Reconciling settled defaults preserves idx_pool_fp16_tc in active_cuda_tier_defaults() too.
            reconcile_latched_idx_pool_fp16_tc(final_d, tc_latched);
            set_active_cuda_tier_defaults(final_d);
            CHECK(active_cuda_tier_defaults().idx_pool_fp16_tc);
            CHECK(resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, active_cuda_tier_defaults().idx_pool_fp16_tc));
            // Explicit STRATA_POLY_IDX_POOL_FP16_TC=0 ALWAYS overrides reconciled & latched state.
            CHECK(!resolve_cuda_idx_pool_fp16_tc_enabled("0", active_cuda_tier_defaults().idx_pool_fp16_tc, tc_latched));

            // When alloc_caches() did NOT latch TC (e.g. baseline or explicit TC=0), reconciliation stays OFF.
            CudaTierDefaults clean_base{};
            reconcile_latched_idx_pool_fp16_tc(clean_base, /*latched_fp16_tc=*/false);
            CHECK(!clean_base.idx_pool_fp16_tc);
            CHECK(!resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, clean_base.idx_pool_fp16_tc, false));
            CHECK(resolve_cuda_idx_pool_fp16_tc_enabled("1", clean_base.idx_pool_fp16_tc, false));

            reset_active_cuda_tier_defaults();
        }

        // Pure tri-state resolvers for the 4 switches graduated into sm120-8g-wddm-32g:
        // verify tier default ON, STRATA_CUDA_AUTOTUNE=0 rollback, 16G/sm_89 zero extrapolation,
        // and explicit =0 override for each of the 4 env vars.
        {
            CudaTierContext ctx_part{};
            ctx_part.all_cached = false;
            const CudaTierDefaults d32 = cuda_tier_defaults(make_win8g_topo(), ctx_part, /*autotune=*/true);
            const CudaTierDefaults d32_off = cuda_tier_defaults(make_win8g_topo(), ctx_part, /*autotune=*/false);
            const CudaTierDefaults d16 =
                cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, /*autotune=*/true,
                                   /*low_ram_opt_in=*/true);
            CudaHwTopo sm89_8g = make_win8g_topo(8 * kGiB, 32 * kGiB);
            sm89_8g.sm_major = 8;
            sm89_8g.sm_minor = 9;
            const CudaTierDefaults d89_8g = cuda_tier_defaults(sm89_8g, ctx_part, /*autotune=*/true);

            // Unset / empty inherits sm120-8g-wddm-32g = true, autotune=0 / 16G / sm_89 8G = false.
            CHECK(resolve_cuda_gr_planes_mma_enabled(nullptr, d32.cuda_gr_planes_mma));
            CHECK(resolve_cuda_gr_planes_mma_enabled("", d32.cuda_gr_planes_mma));
            CHECK(!resolve_cuda_gr_planes_mma_enabled(nullptr, d32_off.cuda_gr_planes_mma));
            CHECK(!resolve_cuda_gr_planes_mma_enabled(nullptr, d16.cuda_gr_planes_mma));
            CHECK(!resolve_cuda_gr_planes_mma_enabled(nullptr, d89_8g.cuda_gr_planes_mma));

            CHECK(resolve_cuda_wide_fast_n32_enabled(nullptr, d32.wide_fast_n32));
            CHECK(resolve_cuda_wide_fast_n32_enabled("", d32.wide_fast_n32));
            CHECK(!resolve_cuda_wide_fast_n32_enabled(nullptr, d32_off.wide_fast_n32));
            CHECK(!resolve_cuda_wide_fast_n32_enabled(nullptr, d16.wide_fast_n32));
            CHECK(!resolve_cuda_wide_fast_n32_enabled(nullptr, d89_8g.wide_fast_n32));

            CHECK(resolve_cuda_draft_graph_enabled(nullptr, d32.cuda_draft_graph));
            CHECK(resolve_cuda_draft_graph_enabled("", d32.cuda_draft_graph));
            CHECK(!resolve_cuda_draft_graph_enabled(nullptr, d32_off.cuda_draft_graph));
            CHECK(!resolve_cuda_draft_graph_enabled(nullptr, d16.cuda_draft_graph));
            CHECK(!resolve_cuda_draft_graph_enabled(nullptr, d89_8g.cuda_draft_graph));

            CHECK(resolve_cuda_gpu_topk_enabled(nullptr, d32.gpu_topk));
            CHECK(resolve_cuda_gpu_topk_enabled("", d32.gpu_topk));
            CHECK(!resolve_cuda_gpu_topk_enabled(nullptr, d32_off.gpu_topk));
            CHECK(!resolve_cuda_gpu_topk_enabled(nullptr, d16.gpu_topk));
            CHECK(!resolve_cuda_gpu_topk_enabled(nullptr, d89_8g.gpu_topk));

            // Explicit =0 overrides cleanly even when sm120-8g-wddm-32g default is true.
            CHECK(!resolve_cuda_gr_planes_mma_enabled("0", d32.cuda_gr_planes_mma));
            CHECK(!resolve_cuda_wide_fast_n32_enabled("0", d32.wide_fast_n32));
            CHECK(!resolve_cuda_draft_graph_enabled("0", d32.cuda_draft_graph));
            CHECK(!resolve_cuda_gpu_topk_enabled("0", d32.gpu_topk));

            // Explicit =1 overrides cleanly even when tier default is false.
            CHECK(resolve_cuda_gr_planes_mma_enabled("1", false));
            CHECK(resolve_cuda_wide_fast_n32_enabled("1", false));
            CHECK(resolve_cuda_draft_graph_enabled("1", false));
            CHECK(resolve_cuda_gpu_topk_enabled("1", false));
            CHECK(resolve_cuda_gpu_topk_enabled("true", false));
            CHECK(resolve_cuda_gpu_topk_enabled("yes", false));
            CHECK(!resolve_cuda_draft_graph_enabled("true", true));
            CHECK(!resolve_cuda_wide_fast_n32_enabled("false", true));
            CHECK(resolve_cuda_gr_planes_mma_enabled("true", false));
        }

        // Pure tri-state resolvers for sm120-96g-linux lossless QSA topk v2, QSA shared prefix, and draft_rows graph.
        {
            // resolve_cuda_qsa_topk_v2_enabled
            CHECK(resolve_cuda_qsa_topk_v2_enabled(nullptr, true));
            CHECK(resolve_cuda_qsa_topk_v2_enabled("", true));
            CHECK(!resolve_cuda_qsa_topk_v2_enabled(nullptr, false));
            CHECK(!resolve_cuda_qsa_topk_v2_enabled("", false));
            for (const char* off : {"0", "false", "FALSE", "off", "OFF", "no", "NO", "2", " 1"}) {
                CHECK(!resolve_cuda_qsa_topk_v2_enabled(off, true));
                CHECK(!resolve_cuda_qsa_topk_v2_enabled(off, false));
            }
            for (const char* on : {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"}) {
                CHECK(resolve_cuda_qsa_topk_v2_enabled(on, false));
                CHECK(resolve_cuda_qsa_topk_v2_enabled(on, true));
            }

            // resolve_cuda_qsa_shared_pfx_enabled
            CHECK(resolve_cuda_qsa_shared_pfx_enabled(nullptr, true));
            CHECK(resolve_cuda_qsa_shared_pfx_enabled("", true));
            CHECK(!resolve_cuda_qsa_shared_pfx_enabled(nullptr, false));
            CHECK(!resolve_cuda_qsa_shared_pfx_enabled("", false));
            for (const char* off : {"0", "false", "FALSE", "off", "OFF", "no", "NO", "2", " 1"}) {
                CHECK(!resolve_cuda_qsa_shared_pfx_enabled(off, true));
                CHECK(!resolve_cuda_qsa_shared_pfx_enabled(off, false));
            }
            for (const char* on : {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"}) {
                CHECK(resolve_cuda_qsa_shared_pfx_enabled(on, false));
                CHECK(resolve_cuda_qsa_shared_pfx_enabled(on, true));
            }

            // resolve_cuda_draft_rows_graph_enabled (2-arg default tier_default=false & 3-arg tri-state)
            CHECK(!resolve_cuda_draft_rows_graph_enabled(nullptr, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("", true));
            CHECK(resolve_cuda_draft_rows_graph_enabled("1", true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("1", false));

            CHECK(resolve_cuda_draft_rows_graph_enabled(nullptr, true, true));
            CHECK(resolve_cuda_draft_rows_graph_enabled("", true, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("0", true, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("false", true, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("true", true, true));
            CHECK(resolve_cuda_draft_rows_graph_enabled("1", true, true));
            CHECK(resolve_cuda_draft_rows_graph_enabled("1", true, false));
            CHECK(!resolve_cuda_draft_rows_graph_enabled(nullptr, true, false));
            // Prerequisite indirect_graph_on == false MUST force false even when tier_default == true or env == "1".
            CHECK(!resolve_cuda_draft_rows_graph_enabled(nullptr, false, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("", false, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("1", false, true));
            CHECK(!resolve_cuda_draft_rows_graph_enabled("1", false, false));

            // Static exclusion helper when STRATA_POLY_CUDA_INDIRECT_GRAPH is explicitly disabled.
            CHECK(cuda_draft_rows_graph_excluded_by_indirect(nullptr, "0", true));
            CHECK(cuda_draft_rows_graph_excluded_by_indirect("", "0", true));
            CHECK(cuda_draft_rows_graph_excluded_by_indirect(nullptr, "false", true));
            CHECK(!cuda_draft_rows_graph_excluded_by_indirect(nullptr, "1", true));
            CHECK(!cuda_draft_rows_graph_excluded_by_indirect(nullptr, nullptr, true));
            CHECK(!cuda_draft_rows_graph_excluded_by_indirect(nullptr, "", true));
            CHECK(!cuda_draft_rows_graph_excluded_by_indirect("1", "0", true));
            CHECK(!cuda_draft_rows_graph_excluded_by_indirect("0", "0", true));
            CHECK(!cuda_draft_rows_graph_excluded_by_indirect(nullptr, "0", false));

            // Pure tri-state resolver for STRATA_POLY_BCO_COLD_PREFIX_SPLIT across verified graduated tiers
            // (sm120-96g-linux, sm120-8g-wddm-32g) and non-graduated tiers; coalesce_warm_unread stays OFF on Win8G.
            {
                CudaTierContext ctx96{};
                ctx96.all_cached = true;
                ctx96.free_vram_bytes = 20 * kGiB;
                const CudaTierDefaults d96_on = cuda_tier_defaults(make_linux96g_topo(), ctx96, /*autotune=*/true);
                const CudaTierDefaults d96_off = cuda_tier_defaults(make_linux96g_topo(), ctx96, /*autotune=*/false);
                CudaTierContext ctx96_part = ctx96;
                ctx96_part.all_cached = false;
                const CudaTierDefaults d96_part = cuda_tier_defaults(make_linux96g_topo(), ctx96_part, true);
                const CudaTierDefaults d89_res = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx96, true);
                const CudaTierDefaults d89_off =
                    cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx96, /*autotune=*/false);
                const CudaTierDefaults d89_part = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx96_part, true);
                const CudaTierDefaults dw8 = cuda_tier_defaults(make_win8g_topo(), ctx96_part, /*autotune=*/true);
                const CudaTierDefaults dw8_off = cuda_tier_defaults(make_win8g_topo(), ctx96_part, /*autotune=*/false);
                const CudaTierDefaults dw8_16g = cuda_tier_defaults(
                    make_win8g_topo(8 * kGiB, 16 * kGiB), ctx96_part, /*autotune=*/true, /*low_ram_opt_in=*/true);
                const CudaTierDefaults dw8_all = cuda_tier_defaults(make_win8g_topo(), ctx96, /*autotune=*/true);
                CudaHwTopo gb10 = make_linux96g_topo(128 * kGiB, 128 * kGiB);
                gb10.sm_minor = 1;
                CudaTierContext ctx96_muse = ctx96;
                ctx96_muse.is_muse_glimmer = true;
                const CudaTierDefaults d_gb10 = cuda_tier_defaults(gb10, ctx96, true);
                const CudaTierDefaults d_gb10_muse = cuda_tier_defaults(gb10, ctx96_muse, true);
                const CudaTierDefaults d_gb10_off = cuda_tier_defaults(gb10, ctx96, /*autotune=*/false);
                const CudaTierDefaults d_gb10_part = cuda_tier_defaults(gb10, ctx96_part, true);

                CHECK(d96_on.bco_cold_prefix_split && d96_on.coalesce_warm_unread);
                CHECK(d89_res.bco_cold_prefix_split && d89_res.coalesce_warm_unread);
                CHECK(d89_part.bco_cold_prefix_split && !d89_part.coalesce_warm_unread);
                CHECK(dw8.bco_cold_prefix_split && !dw8.coalesce_warm_unread);
                CHECK(d_gb10.bco_cold_prefix_split && d_gb10.coalesce_warm_unread);
                CHECK(d_gb10_muse.bco_cold_prefix_split && !d_gb10_muse.coalesce_warm_unread);
                CHECK(!d96_off.bco_cold_prefix_split && !d96_off.coalesce_warm_unread);
                CHECK(!d96_part.bco_cold_prefix_split && !d96_part.coalesce_warm_unread);
                CHECK(!d89_off.bco_cold_prefix_split && !d89_off.coalesce_warm_unread);
                CHECK(!dw8_off.bco_cold_prefix_split && !dw8_off.coalesce_warm_unread);
                CHECK(!dw8_16g.bco_cold_prefix_split && !dw8_16g.coalesce_warm_unread);
                CHECK(!dw8_all.bco_cold_prefix_split && !dw8_all.coalesce_warm_unread);
                CHECK(!d_gb10_off.bco_cold_prefix_split && !d_gb10_off.coalesce_warm_unread);
                CHECK(!d_gb10_part.bco_cold_prefix_split && !d_gb10_part.coalesce_warm_unread);

                // Graduated tiers (sm120-96g-linux, sm89-24g-linux-resident, sm89-24g-linux-partial, sm120-8g-wddm-32g,
                // sm121-gb10-128g-uma): unset/empty/whitespace/unrecognized -> true; falsy -> false; truthy -> true.
                for (const CudaTierDefaults& d_on : {d96_on, d89_res, d89_part, dw8, d_gb10}) {
                    for (const char* fb :
                         {static_cast<const char*>(nullptr), "", "   ", "\t\r\n", "garbage", "maybe", "2"}) {
                        CHECK(cuda_bco_cold_prefix_split_enabled_for_env(fb, d_on));
                    }
                    for (const char* off : {"0", " 0 ", "false", "FALSE", "  false\t", "no", "NO", "off", "OFF"}) {
                        CHECK(!cuda_bco_cold_prefix_split_enabled_for_env(off, d_on));
                    }
                    for (const char* on : {"1", " 1 ", "true", "TRUE", "  yes  ", "YES", "on", "ON"}) {
                        CHECK(cuda_bco_cold_prefix_split_enabled_for_env(on, d_on));
                    }
                }

                // Non-graduated / autotune=0 / 16G / unmeasured tiers (tier default OFF):
                // unset/empty/whitespace/falsy/unrecognized -> false; truthy (incl. trimmed) -> true.
                for (const CudaTierDefaults& d_off :
                     {d96_off, d96_part, d89_off, dw8_off, dw8_16g, dw8_all, d_gb10_off, d_gb10_part}) {
                    for (const char* fb : {static_cast<const char*>(nullptr), "", "   ", "0", "false", "no", "off",
                                           "garbage", "maybe", "2"}) {
                        CHECK(!cuda_bco_cold_prefix_split_enabled_for_env(fb, d_off));
                    }
                    for (const char* on : {"1", " 1 ", "true", "TRUE", "  yes  ", "YES", "on", "ON"}) {
                        CHECK(cuda_bco_cold_prefix_split_enabled_for_env(on, d_off));
                    }
                }
            }
        }
    }

#if TEST_CUDA_POLICY_ACTIVE
#if !defined(_WIN32)
    // 2. Real child-process env tests for static-cached env tri-states.
    // MUST run BEFORE parent invokes any static-cached *_enabled() helper and BEFORE any threads spawn!
    auto run_child = [](auto&& fn) -> bool {
        std::fflush(stdout);
        std::fflush(stderr);
        const pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            const bool ok = fn();
            _exit(ok ? 0 : 1);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0) return false;
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    };

    // Child A: explicit =0 rollback disables every static-cached policy helper even with tier defaults ON
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", "0");
        test_set_env("STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE", "0");
        test_set_env("STRATA_POLY_GR_NORM_Q8_FUSED", "0");
        test_set_env("STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0");
        test_set_env("STRATA_POLY_HC_FP8_GR_OPT", "0");
        test_set_env("STRATA_POLY_NVFP4_DOWN_SCATTER", "0");
        test_set_env("STRATA_POLY_NVFP4_GPU_GROUP", "0");
        test_set_env("STRATA_POLY_CUDA_AGG_DEFER_SAVE", "0");
        test_set_env("STRATA_POLY_LAZY_KV_COMPACT", "0");
        test_set_env("STRATA_POLY_CUDA_CANON_WKEY", "0");
        test_set_env("STRATA_POLY_CUDA_INDIRECT_GRAPH", "0");
        test_set_env("STRATA_POLY_CUDA_STEP_R64", "0");
        test_set_env("STRATA_POLY_CUDA_GPU_EMBED", "0");
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "0");
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "0");

        CudaTierDefaults all_on{};
        all_on.host_ram_guard_opt = true;
        all_on.dense_tc_skip_output_note = true;
        all_on.gr_norm_q8_fused = true;
        all_on.gr_q8_down_inject_pair = true;
        all_on.hc_fp8_gr_opt = true;
        all_on.nvfp4_down_scatter = true;
        all_on.nvfp4_gpu_group = true;
        all_on.cuda_agg_defer_save = true;
        all_on.lazy_kv_compact = true;
        all_on.cuda_canon_wkey = true;
        all_on.cuda_indirect_graph = true;
        all_on.cuda_step_r64 = true;
        all_on.cuda_gpu_embed = true;
        all_on.cuda_qsa_topk_v2 = true;
        all_on.cuda_qsa_shared_pfx = true;
        all_on.cuda_draft_rows_graph = true;
        set_active_cuda_tier_defaults(all_on);

        return !host_ram_guard_opt_enabled() &&
               !dense_tc_skip_output_note_enabled() &&
               !gr_norm_q8_fused_enabled() &&
               !gr_q8_down_inject_pair_enabled() &&
               !hc_fp8_gr_opt_enabled() &&
               !nvfp4_down_scatter_enabled() &&
               !nvfp4_gpu_group_enabled() &&
               !cuda_agg_defer_save_enabled() &&
               !lazy_kv_compact_enabled() &&
               !cuda_canon_wkey_enabled() &&
               !cuda_indirect_graph_enabled() &&
               !cuda_step_r64_enabled() &&
               !cuda_gpu_embed_enabled() &&
               !qsa_shared_pfx_enabled() &&
               !cuda_draft_rows_graph_enabled();
    }));

    // Child B: cuda_step_r64 fails closed on STRATA_POLY_CUDA_GR_PLANES_MMA=0 while unset
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_STEP_R64", nullptr);
        test_set_env("STRATA_POLY_CUDA_GR_PLANES_MMA", "0");
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", nullptr);
        test_set_env("STRATA_POLY_CUDA_BF16_WIDE_GEMV", nullptr);
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx, true));
        return !cuda_step_r64_enabled() && !cuda_step_r64_companions_ready();
    }));

    // Child C: cuda_step_r64 fails closed on STRATA_POLY_Q8P_WIDE_TC=0 while unset
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_STEP_R64", nullptr);
        test_set_env("STRATA_POLY_CUDA_GR_PLANES_MMA", nullptr);
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", "0");
        test_set_env("STRATA_POLY_CUDA_BF16_WIDE_GEMV", nullptr);
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx, true));
        return !cuda_step_r64_enabled() && !cuda_step_r64_companions_ready();
    }));

    // Child D: cuda_step_r64 fails closed on STRATA_POLY_CUDA_BF16_WIDE_GEMV=0 while unset
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_STEP_R64", nullptr);
        test_set_env("STRATA_POLY_CUDA_GR_PLANES_MMA", nullptr);
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", nullptr);
        test_set_env("STRATA_POLY_CUDA_BF16_WIDE_GEMV", "0");
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx, true));
        return !cuda_step_r64_enabled() && !cuda_step_r64_companions_ready();
    }));

    // Child E: explicit STRATA_POLY_CUDA_STEP_R64=1 still wins over partner=0
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_STEP_R64", "1");
        test_set_env("STRATA_POLY_CUDA_GR_PLANES_MMA", "0");
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", nullptr);
        test_set_env("STRATA_POLY_CUDA_BF16_WIDE_GEMV", nullptr);
        reset_active_cuda_tier_defaults();
        return cuda_step_r64_enabled() && !cuda_step_r64_companions_ready();
    }));

    // Child F: cuda_indirect_graph stays active alongside STRATA_POLY_CUDA_KV_COW=1 (cow_mode in wkey)
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_INDIRECT_GRAPH", nullptr);
        test_set_env("STRATA_POLY_CUDA_KV_COW", "1");
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx, true));
        return cuda_indirect_graph_enabled();
    }));

    // Child G: explicit STRATA_POLY_CUDA_INDIRECT_GRAPH=1 activates even when KV_COW=1
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_INDIRECT_GRAPH", "1");
        test_set_env("STRATA_POLY_CUDA_KV_COW", "1");
        reset_active_cuda_tier_defaults();
        return cuda_indirect_graph_env_state() == 1 && cuda_indirect_graph_enabled();
    }));

    // Child H: companion non-'0' truthy strings ("true"/"on"/"yes") stay enabled
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_STEP_R64", nullptr);
        test_set_env("STRATA_POLY_CUDA_GR_PLANES_MMA", "true");
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", "on");
        test_set_env("STRATA_POLY_CUDA_BF16_WIDE_GEMV", "yes");
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx, true));
        return cuda_step_r64_enabled() && cuda_step_r64_companions_ready();
    }));

    // Child I: STRATA_POLY_CUDA_INDIRECT_GRAPH=0 disables cuda_draft_rows_graph_enabled()
    // both on sm120-96g-linux auto default (unset) and with explicit STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH=1.
    CHECK(run_child([]() -> bool {
        test_set_env("STRATA_POLY_CUDA_INDIRECT_GRAPH", "0");
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx, true));
        if (cuda_indirect_graph_enabled() || cuda_draft_rows_graph_enabled()) return false;
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "1");
        return !cuda_draft_rows_graph_enabled();
    }));
#endif

    // 3. Live active_cuda_tier_defaults() integration across all policy headers (unset env)
    {
        // Clear EVERY static-cached and dynamic env var touched below so tests are 100% isolated from parent env.
        static constexpr const char* kCleanEnvs[] = {
            "STRATA_POLY_PARTIAL_WRITING_CHUNK",
            "STRATA_POLY_BULK_PIN_MIRROR",
            "STRATA_POLY_MIRROR",
            "STRATA_POLY_HOST_RAM_GUARD_OPT",
            "STRATA_POLY_CUDA_AGG_EMBED_BCAST",
            "STRATA_POLY_CUDA_AGG_BCO",
            "STRATA_POLY_CUDA_KV_COW",
            "STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE",
            "STRATA_POLY_GR_NORM_Q8_FUSED",
            "STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR",
            "STRATA_POLY_HC_FP8_GR_OPT",
            "STRATA_POLY_NVFP4_DOWN_SCATTER",
            "STRATA_POLY_NVFP4_GPU_GROUP",
            "STRATA_POLY_CUDA_AGG_DEFER_SAVE",
            "STRATA_POLY_LAZY_KV_COMPACT",
            "STRATA_POLY_CUDA_CANON_WKEY",
            "STRATA_POLY_CUDA_INDIRECT_GRAPH",
            "STRATA_POLY_CUDA_STEP_R64",
            "STRATA_POLY_CUDA_GR_PLANES_MMA",
            "STRATA_POLY_Q8P_WIDE_TC",
            "STRATA_POLY_CUDA_BF16_WIDE_GEMV",
            "STRATA_POLY_CUDA_GPU_EMBED",
            "STRATA_POLY_IDX_POOL_FP16",
            "STRATA_POLY_IDX_POOL_FP16_TC",
            "STRATA_POLY_WIDE_FAST_N64",
            "STRATA_POLY_QSA_SHARED_PFX",
            "STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH",
            "STRATA_POLY_QSA_GATHER_EPOCH_REUSE",
        };
        std::vector<ScopedEnv> env_guards;
        env_guards.reserve(sizeof(kCleanEnvs) / sizeof(kCleanEnvs[0]));
        for (const char* name : kCleanEnvs) {
            env_guards.emplace_back(name);
            test_set_env(name, nullptr);
        }

        // Baseline: all newly promoted policy helpers default OFF (0).
        reset_active_cuda_tier_defaults();
        CHECK(PrefillSliceConfig::from_env().partial_writing_chunk == 0);
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!direct_bulk_swap_enabled());
        CHECK(!cuda_agg_embed_bcast_enabled());
        CHECK(!cuda_agg_bco_enabled());
        CHECK(!active_cuda_tier_defaults().cuda_agg_bco);
        CHECK(!active_cuda_tier_defaults().bco_multi_wave);
        CHECK(!host_ram_guard_opt_enabled());
        CHECK(!dense_tc_skip_output_note_enabled());
        CHECK(!gr_norm_q8_fused_enabled());
        CHECK(!gr_q8_down_inject_pair_enabled());
        CHECK(!hc_fp8_gr_opt_enabled());
        CHECK(!nvfp4_down_scatter_enabled());
        CHECK(!nvfp4_gpu_group_enabled());
        CHECK(!cuda_agg_defer_save_enabled());
        CHECK(!lazy_kv_compact_enabled());
        CHECK(!cuda_canon_wkey_enabled());
        CHECK(!cuda_indirect_graph_enabled());
        CHECK(!cuda_step_r64_enabled());
        CHECK(!cuda_gpu_embed_enabled());
        CHECK(!wide_mmvq::wide_fast_n64_enabled());
        CHECK(!qsa_shared_pfx_enabled());
        CHECK(!cuda_draft_rows_graph_enabled());
        CHECK(!active_cuda_tier_defaults().bco_cold_prefix_split);
        CHECK(!active_cuda_tier_defaults().coalesce_warm_unread);
        CHECK(mtp_draft_tier0_default_rows() == 0);
        CHECK(!cuda_bco_cold_prefix_split_enabled_for_env(nullptr, active_cuda_tier_defaults()));
        CHECK(cuda_bco_cold_prefix_split_enabled_for_env("1", active_cuda_tier_defaults()));
        CHECK(!cuda_step_r64_companions_ready());
        CHECK(!resolve_cuda_idx_pool_fp16_auto_env(active_cuda_tier_defaults().idx_pool_fp16));

        // Publish Win8G settled tier (with hc_fp8 + batch>=2 + kv_block_cache):
        CudaTierContext ctx_w8{};
        ctx_w8.all_cached = false;
        ctx_w8.hc_fp8 = true;
        ctx_w8.ple_direct = true;
        ctx_w8.batch = 2;
        ctx_w8.kv_block_cache = true;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_w8, true));

        CHECK(PrefillSliceConfig::from_env().partial_writing_chunk == 4096);
        CHECK(bulk_pin_mirror_enabled());
        CHECK(direct_bulk_swap_enabled());
        CHECK(active_cuda_tier_defaults().bulk_pin_hot_rank);
        CHECK(active_cuda_tier_defaults().win_persistent_mirror);
        CHECK(active_cuda_tier_defaults().win_tiered_cold_cache);
        CHECK(active_cuda_tier_defaults().cuda_bell_fast);
        set_cuda_autotune_override_for_test(1);
        CHECK(cuda_bell_fast_enabled());
        set_cuda_autotune_override_for_test(0);
        CHECK(!cuda_bell_fast_enabled());
        set_cuda_autotune_override_for_test(-1);
        CHECK(!active_cuda_tier_defaults().cuda_agg_async_return);
        CHECK(parse_cuda_agg_async_return_env("1"));
        CHECK(cuda_agg_embed_bcast_enabled());
        CHECK(cuda_agg_bco_enabled());
        CHECK(active_cuda_tier_defaults().cuda_agg_bco);
        CHECK(active_cuda_tier_defaults().bco_multi_wave);
        CHECK(host_ram_guard_opt_enabled());
        CHECK(dense_tc_skip_output_note_enabled());
        CHECK(gr_norm_q8_fused_enabled());
        CHECK(gr_q8_down_inject_pair_enabled());
        CHECK(hc_fp8_gr_opt_enabled());
        CHECK(nvfp4_down_scatter_enabled());
        CHECK(!nvfp4_gpu_group_enabled());
        CHECK(cuda_agg_defer_save_enabled());
        CHECK(qsa_gather_epoch_reuse_enabled());
        CHECK(lazy_kv_compact_enabled());
        CHECK(cuda_canon_wkey_enabled());
        CHECK(!cuda_indirect_graph_enabled());
        CHECK(!cuda_step_r64_enabled());
        CHECK(!cuda_gpu_embed_enabled());
        CHECK(!qsa_shared_pfx_enabled());
        CHECK(!cuda_draft_rows_graph_enabled());
        CHECK(active_cuda_tier_defaults().bco_cold_prefix_split);
        CHECK(!active_cuda_tier_defaults().coalesce_warm_unread);
        CHECK(mtp_draft_tier0_default_rows() == 40960);
        CHECK(cuda_bco_cold_prefix_split_enabled_for_env(nullptr, active_cuda_tier_defaults()));
        CHECK(!cuda_bco_cold_prefix_split_enabled_for_env("0", active_cuda_tier_defaults()));

        // Dynamic STRATA_POLY_CUDA_KV_COW & STRATA_POLY_IDX_POOL_FP16_TC toggles on auto idx_pool_fp16
        // (must never be poisoned by a static cache).
        CHECK(resolve_cuda_idx_pool_fp16_auto_env(active_cuda_tier_defaults().idx_pool_fp16));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow_env(active_cuda_tier_defaults()));
        test_set_env("STRATA_POLY_CUDA_KV_COW", "1");
        CHECK(!resolve_cuda_idx_pool_fp16_auto_env(active_cuda_tier_defaults().idx_pool_fp16));
        CHECK(cuda_idx_pool_fp16_excluded_by_kv_cow_env(active_cuda_tier_defaults()));
        test_set_env("STRATA_POLY_CUDA_KV_COW", nullptr);
        CHECK(resolve_cuda_idx_pool_fp16_auto_env(active_cuda_tier_defaults().idx_pool_fp16));
        CHECK(!cuda_idx_pool_fp16_excluded_by_kv_cow_env(active_cuda_tier_defaults()));
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", "0");
        CHECK(!resolve_cuda_idx_pool_fp16_auto_env(active_cuda_tier_defaults().idx_pool_fp16));
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", nullptr);
        CHECK(resolve_cuda_idx_pool_fp16_auto_env(active_cuda_tier_defaults().idx_pool_fp16));

        // Explicit env overrides for live-env helpers:
        test_set_env("STRATA_POLY_PARTIAL_WRITING_CHUNK", "0");
        CHECK(PrefillSliceConfig::from_env().partial_writing_chunk == 0);
        test_set_env("STRATA_POLY_PARTIAL_WRITING_CHUNK", "2048");
        CHECK(PrefillSliceConfig::from_env().partial_writing_chunk == 2048);
        test_set_env("STRATA_POLY_PARTIAL_WRITING_CHUNK", nullptr);

        test_set_env("STRATA_POLY_BULK_PIN_MIRROR", "0");
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!bulk_pin_mirror_explicit_env_on());
        CHECK(!direct_bulk_swap_enabled());
        test_set_env("STRATA_POLY_BULK_PIN_MIRROR", nullptr);
        CHECK(bulk_pin_mirror_enabled());
        CHECK(!bulk_pin_mirror_explicit_env_on());
        CHECK(direct_bulk_swap_enabled());

        // Explicit STRATA_POLY_MIRROR (both "0" and "1") suppresses auto bulk_pin_mirror (and direct_bulk_swap);
        // explicit STRATA_POLY_BULK_PIN_MIRROR=1 still overrides.
        test_set_env("STRATA_POLY_MIRROR", "0");
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!bulk_pin_mirror_explicit_env_on());
        CHECK(!direct_bulk_swap_enabled());
        test_set_env("STRATA_POLY_MIRROR", "1");
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!bulk_pin_mirror_explicit_env_on());
        CHECK(!direct_bulk_swap_enabled());
        test_set_env("STRATA_POLY_BULK_PIN_MIRROR", "1");
        CHECK(bulk_pin_mirror_enabled());
        CHECK(bulk_pin_mirror_explicit_env_on());
        CHECK(direct_bulk_swap_enabled());
        test_set_env("STRATA_POLY_BULK_PIN_MIRROR", nullptr);
        test_set_env("STRATA_POLY_MIRROR", "");
        CHECK(bulk_pin_mirror_enabled());
        CHECK(direct_bulk_swap_enabled());
        test_set_env("STRATA_POLY_MIRROR", nullptr);
        CHECK(bulk_pin_mirror_enabled());
        CHECK(direct_bulk_swap_enabled());

        // Explicit env check for STRATA_POLY_HOST_RAM_GUARD_OPT (dynamic, independent of tier defaults).
        test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", nullptr);
        CHECK(!host_ram_guard_opt_explicit_env_on());
        test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", "0");
        CHECK(!host_ram_guard_opt_explicit_env_on());
        test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", "1");
        CHECK(host_ram_guard_opt_explicit_env_on());
        test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", "true");
        CHECK(host_ram_guard_opt_explicit_env_on());
        test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", nullptr);
        CHECK(!host_ram_guard_opt_explicit_env_on());

        test_set_env("STRATA_POLY_CUDA_AGG_EMBED_BCAST", "0");
        CHECK(!cuda_agg_embed_bcast_enabled());
        test_set_env("STRATA_POLY_CUDA_AGG_EMBED_BCAST", nullptr);

        test_set_env("STRATA_POLY_CUDA_AGG_BCO", "0");
        CHECK(!cuda_agg_bco_enabled());
        test_set_env("STRATA_POLY_CUDA_AGG_BCO", "off");
        CHECK(!cuda_agg_bco_enabled());
        test_set_env("STRATA_POLY_CUDA_AGG_BCO", nullptr);
        CHECK(cuda_agg_bco_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_w8, /*autotune=*/false));
        CHECK(!cuda_agg_bco_enabled());
        CHECK(!active_cuda_tier_defaults().cuda_agg_bco);
        CHECK(!active_cuda_tier_defaults().bco_multi_wave);
        test_set_env("STRATA_POLY_CUDA_AGG_BCO", "1");
        CHECK(cuda_agg_bco_enabled());
        test_set_env("STRATA_POLY_CUDA_AGG_BCO", nullptr);
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_w8, true));
        CHECK(cuda_agg_bco_enabled());

        test_set_env("STRATA_POLY_QSA_GATHER_EPOCH_REUSE", "0");
        CHECK(!qsa_gather_epoch_reuse_enabled());
        test_set_env("STRATA_POLY_QSA_GATHER_EPOCH_REUSE", nullptr);
        CHECK(qsa_gather_epoch_reuse_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_w8, /*autotune=*/false));
        CHECK(!qsa_gather_epoch_reuse_enabled());
        test_set_env("STRATA_POLY_QSA_GATHER_EPOCH_REUSE", "1");
        CHECK(qsa_gather_epoch_reuse_enabled());
        test_set_env("STRATA_POLY_QSA_GATHER_EPOCH_REUSE", nullptr);
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_w8, true));
        CHECK(qsa_gather_epoch_reuse_enabled());

        // Switch live to sm120-96g-linux:
        CudaTierContext ctx_96{};
        ctx_96.all_cached = true;
        ctx_96.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, true));
        CHECK(lazy_kv_compact_enabled());
        CHECK(cuda_canon_wkey_enabled());
        CHECK(cuda_indirect_graph_env_state() == -1);
        CHECK(cuda_indirect_graph_enabled());
        CHECK(cuda_step_r64_enabled());
        CHECK(cuda_step_r64_companions_ready());
        CHECK(cuda_gpu_embed_enabled());
        CHECK(wide_mmvq::wide_fast_n64_enabled());
        CHECK(qsa_shared_pfx_enabled());
        CHECK(cuda_draft_rows_graph_enabled());
        CHECK(gr_norm_q8_fused_enabled());
        CHECK(active_cuda_tier_defaults().align_cache_every);
        CHECK(active_cuda_tier_defaults().default_prompt_batch == 8192);
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!direct_bulk_swap_enabled());
        CHECK(!active_cuda_tier_defaults().bulk_pin_hot_rank);
        CHECK(nvfp4_down_scatter_enabled());
        CHECK(nvfp4_gpu_group_enabled());
        CHECK(!cuda_agg_defer_save_enabled());
        CHECK(!cuda_agg_bco_enabled());
        CHECK(!active_cuda_tier_defaults().bco_multi_wave);
        CHECK(!qsa_gather_epoch_reuse_enabled());
        CHECK(!hc_fp8_gr_opt_enabled());
        CHECK(mtp_draft_tier0_default_rows() == 0);

        // Verify STRATA_POLY_ALIGN_CACHE_EVERY env override vs sm120-96g-linux tier default
        // (matching both main.cpp env_truthy and qwen4.cpp parse_optional_bool_env paths).
        {
            ScopedEnv g_ace("STRATA_POLY_ALIGN_CACHE_EVERY");
            auto resolve_q4_ace = []() noexcept {
                const int env = parse_optional_bool_env("STRATA_POLY_ALIGN_CACHE_EVERY");
                if (env >= 0) return env != 0;
                return active_cuda_tier_defaults().align_cache_every;
            };
            test_set_env("STRATA_POLY_ALIGN_CACHE_EVERY", nullptr);
            CHECK(resolve_q4_ace());
            CHECK(PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY",
                                                 active_cuda_tier_defaults().align_cache_every));
            CHECK(align_cache_every_for_max_rows(2048, 4096, /*explicit_every=*/false, resolve_q4_ace()) == 4096);

            test_set_env("STRATA_POLY_ALIGN_CACHE_EVERY", "0");
            CHECK(!resolve_q4_ace());
            CHECK(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY",
                                                  active_cuda_tier_defaults().align_cache_every));
            CHECK(align_cache_every_for_max_rows(2048, 4096, /*explicit_every=*/false, resolve_q4_ace()) == 2048);

            test_set_env("STRATA_POLY_ALIGN_CACHE_EVERY", nullptr);
            set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, /*autotune=*/false));
            CHECK(!resolve_q4_ace());
            CHECK(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY",
                                                  active_cuda_tier_defaults().align_cache_every));
            set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, true));
        }

        // Live ScopedEnv + tier transitions (zero stale static caching) for qsa_shared_pfx_enabled().
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "0");
        CHECK(!qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "false");
        CHECK(!qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "1");
        CHECK(qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "");
        CHECK(qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", nullptr);
        CHECK(qsa_shared_pfx_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, /*autotune=*/false));
        CHECK(!qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "true");
        CHECK(qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "YES");
        CHECK(qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", "on");
        CHECK(qsa_shared_pfx_enabled());
        test_set_env("STRATA_POLY_QSA_SHARED_PFX", nullptr);
        CHECK(!qsa_shared_pfx_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, true));
        CHECK(qsa_shared_pfx_enabled());

        // Live ScopedEnv + tier transitions (zero stale static caching) for cuda_draft_rows_graph_enabled().
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "0");
        CHECK(!cuda_draft_rows_graph_enabled());
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "false");
        CHECK(!cuda_draft_rows_graph_enabled());
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "true");
        CHECK(!cuda_draft_rows_graph_enabled());
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "1");
        CHECK(cuda_draft_rows_graph_enabled());
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "");
        CHECK(cuda_draft_rows_graph_enabled());
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);
        CHECK(cuda_draft_rows_graph_enabled());
        // Disabling cuda_indirect_graph prerequisite in active tier disables cuda_draft_rows_graph even if env=1.
        {
            CudaTierDefaults no_ind = cuda_tier_defaults(make_linux96g_topo(), ctx_96, true);
            no_ind.cuda_indirect_graph = false;
            set_active_cuda_tier_defaults(no_ind);
            CHECK(!cuda_indirect_graph_enabled());
            CHECK(!cuda_draft_rows_graph_enabled());
            test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "1");
            CHECK(!cuda_draft_rows_graph_enabled());
            test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);
        }
        // Baseline / autotune=0 rollback disables cuda_draft_rows_graph; explicit env=1 still requires indirect=on.
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, /*autotune=*/false));
        CHECK(!cuda_draft_rows_graph_enabled());
        {
            CudaTierDefaults ind_only{};
            ind_only.cuda_indirect_graph = true;
            set_active_cuda_tier_defaults(ind_only);
            CHECK(!cuda_draft_rows_graph_enabled());
            test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "1");
            CHECK(cuda_draft_rows_graph_enabled());
            test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);
            CHECK(!cuda_draft_rows_graph_enabled());
        }
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, true));
        CHECK(cuda_draft_rows_graph_enabled());

        // Test override and autotune=0 rollback for nvfp4_gpu_group_enabled() / nvfp4_down_scatter_enabled().
        nvfp4_gpu_group_set_override(0);
        CHECK(!nvfp4_gpu_group_enabled());
        nvfp4_gpu_group_set_override(1);
        CHECK(nvfp4_gpu_group_enabled());
        nvfp4_gpu_group_set_override(-1);
        CHECK(nvfp4_gpu_group_enabled());

        // Explicit =0 and autotune=0 rollback for header-only wide_fast_n64_enabled().
        test_set_env("STRATA_POLY_WIDE_FAST_N64", "0");
        CHECK(!wide_mmvq::wide_fast_n64_enabled());
        test_set_env("STRATA_POLY_WIDE_FAST_N64", nullptr);
        CHECK(wide_mmvq::wide_fast_n64_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, /*autotune=*/false));
        CHECK(!wide_mmvq::wide_fast_n64_enabled());
        CHECK(!nvfp4_down_scatter_enabled());
        CHECK(!nvfp4_gpu_group_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_96, true));
        CHECK(wide_mmvq::wide_fast_n64_enabled());
        CHECK(nvfp4_down_scatter_enabled());
        CHECK(nvfp4_gpu_group_enabled());

        // Dynamic STRATA_POLY_CUDA_KV_COW toggle no longer disables auto cuda_indirect_graph (cow_mode keyed in wkey):
        test_set_env("STRATA_POLY_CUDA_KV_COW", "1");
        CHECK(cuda_indirect_graph_enabled());
        test_set_env("STRATA_POLY_CUDA_KV_COW", nullptr);
        CHECK(cuda_indirect_graph_enabled());

        // Switch live to sm89-24g-linux-resident vs sm89-24g-linux-partial:
        CudaTierContext ctx_89r{};
        ctx_89r.all_cached = true;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89r, true));
        CHECK(cuda_indirect_graph_enabled());
        CHECK(active_cuda_tier_defaults().cuda_kv_cow);
        CHECK(active_cuda_tier_defaults().cuda_copy_seq_batch);
        CHECK(active_cuda_tier_defaults().cuda_moe_iq3s_tc);
        CHECK(active_cuda_tier_defaults().coalesce_warm_unread);
        CHECK(active_cuda_tier_defaults().bco_cold_prefix_split);
        CHECK(!cuda_agg_bco_enabled());
        CHECK(!active_cuda_tier_defaults().bco_multi_wave);
        CHECK(active_cuda_tier_defaults().cuda_pinned_park);
        CHECK(active_cuda_tier_defaults().cuda_pinned_park_mib == 1024);

        CudaTierContext ctx_89p{};
        ctx_89p.all_cached = false;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89p, true));
        CHECK(active_cuda_tier_defaults().gpu_topk);
        CHECK(active_cuda_tier_defaults().cuda_gr_planes_mma);
        CHECK(active_cuda_tier_defaults().cuda_draft_graph);
        CHECK(active_cuda_tier_defaults().cuda_gr_prefill_opt);
        CHECK(active_cuda_tier_defaults().q8p_wide_tc);
        CHECK(active_cuda_tier_defaults().cuda_moe_agg);
        CHECK(active_cuda_tier_defaults().cuda_moe_kquant_tc);
        CHECK(active_cuda_tier_defaults().cuda_agg_ring_stage == 3);
        CHECK(active_cuda_tier_defaults().cuda_agg_ring_stage_cap_mib == 128);
        CHECK(active_cuda_tier_defaults().cuda_agg_win_outer == 32768);
        CHECK(active_cuda_tier_defaults().prefill_q8_fuse);
        CHECK(active_cuda_tier_defaults().prefill_bf16_act);
        CHECK(active_cuda_tier_defaults().gr_norm_q8_fused);
        CHECK(active_cuda_tier_defaults().gr_q8_down_inject_pair);
        CHECK(cuda_agg_embed_bcast_enabled());
        CHECK(cuda_agg_defer_save_enabled());
        CHECK(bulk_pin_mirror_enabled());
        CHECK(active_cuda_tier_defaults().bulk_pin_hot_rank);
        CHECK(direct_bulk_swap_enabled());
        CHECK(active_cuda_tier_defaults().stage_rest_coalesce);
        CHECK(active_cuda_tier_defaults().bco_cold_prefix_split);
        CHECK(cuda_agg_bco_enabled());
        CHECK(active_cuda_tier_defaults().bco_multi_wave);
        CHECK(cuda_batch_partial_gdn_ro_enabled());
        CHECK(active_cuda_tier_defaults().bulk_pin_cuda_agg_loan);
        CHECK(active_cuda_tier_defaults().vram_reserve_cap_mib == 768);
        set_cuda_autotune_override_for_test(1);
        CHECK(resolve_cuda_auto_reserve_mib(1024, false) == 768);
        CHECK(resolve_cuda_auto_reserve_mib(1024, false, /*partial_expected=*/false) == 1024);
        CHECK(resolve_cuda_auto_reserve_mib(1024, true) == 1024);
        CHECK(cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, 144 * kMiB, false, false) == 848 * kMiB);
        CHECK(cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, 144 * kMiB, false, false) == 848 * kMiB);
        CHECK(cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, 144 * kMiB, false, true) == 912 * kMiB);
        CHECK(cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, 144 * kMiB, false, true) == 912 * kMiB);
        set_cuda_autotune_override_for_test(0);
        CHECK(resolve_cuda_auto_reserve_mib(1024, false) == 1024);
        set_cuda_autotune_override_for_test(-1);
        CHECK(!cuda_indirect_graph_enabled());
        CHECK(!active_cuda_tier_defaults().cuda_kv_cow);
        CHECK(!active_cuda_tier_defaults().cuda_copy_seq_batch);
        CHECK(!active_cuda_tier_defaults().cuda_moe_iq3s_tc);
        CHECK(!active_cuda_tier_defaults().coalesce_warm_unread);
        CHECK(!active_cuda_tier_defaults().cuda_agg_async_stage);
        CHECK(!active_cuda_tier_defaults().cuda_agg_async_overlap);
        CHECK(!active_cuda_tier_defaults().cuda_pinned_park);
        CHECK(active_cuda_tier_defaults().cuda_pinned_park_mib == 0);

        // Switch live to sm89-16g-wddm-32g: win_persistent_mirror ON, bulk_pin_mirror/direct_bulk_swap OFF.
        CudaTierContext ctx_89_16w{};
        ctx_89_16w.all_cached = false;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_89_16w, true));
        CHECK(active_cuda_tier_defaults().win_persistent_mirror);
        CHECK(active_cuda_tier_defaults().win_mirror_default == -1);
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!active_cuda_tier_defaults().bulk_pin_hot_rank);
        CHECK(!active_cuda_tier_defaults().direct_bulk_swap);
        CHECK(!direct_bulk_swap_enabled());
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_89_16w, /*autotune=*/false));
        CHECK(!active_cuda_tier_defaults().win_persistent_mirror);
        CHECK(!direct_bulk_swap_enabled());

        reset_active_cuda_tier_defaults();
    }
#else
    // Non-CUDA backends (Metal, HIP, SYCL, HIP_GFX906): every compiled runtime CUDA policy getter MUST stay false
    // even when active_cuda_tier_defaults() is populated with all tier features enabled.
    {
        CudaTierDefaults all_on{};
        all_on.bell_spin_backoff = true;
        all_on.idx_pool_fp16 = true;
        all_on.idx_pool_fp16_tc = true;
        all_on.demote_reclaim = true;
        all_on.vmm_big_pool = true;
        all_on.stage_rest_coalesce = true;
        all_on.nvfp4_swiglu_fuse = true;
        all_on.ple_global_prefetch = true;
        all_on.qsa_pair_nvfp4 = true;
        all_on.qsa_pair_q8 = true;
        all_on.stage_lend_decode = true;
        all_on.q8_tma_bk64 = true;
        all_on.fast_topp = true;
        all_on.cuda_gr_planes_mma = true;
        all_on.q8p_wide_tc = true;
        all_on.cuda_bf16_wide_gemv = true;
        all_on.cuda_moe_tiled = true;
        all_on.cuda_indirect_graph = true;
        all_on.lazy_kv_compact = true;
        all_on.cuda_canon_wkey = true;
        all_on.wide_fast_n32 = true;
        all_on.gpu_topk = true;
        all_on.bco_warm_resume = true;
        all_on.cuda_draft_graph = true;
        all_on.cuda_step_r64 = true;
        all_on.cuda_gpu_embed = true;
        all_on.cuda_bf16_tc_decode = true;
        all_on.cuda_moe_agg = true;
        all_on.cuda_agg_embed_bcast = true;
        all_on.cuda_agg_async_return = true;
        all_on.cuda_agg_defer_save = true;
        all_on.nvfp4_down_scatter = true;
        all_on.bulk_pin_mirror = true;
        all_on.bell_prearm = true;
        all_on.draft_graph = true;
        all_on.dense_q8_requant = true;
        all_on.cuda_gr_prefill_opt = true;
        all_on.cpu_nvfp4_avx512 = true;
        all_on.host_ram_guard_opt = true;
        all_on.dense_tc_skip_output_note = true;
        all_on.gr_q8_down_inject_pair = true;
        all_on.gr_norm_q8_fused = true;
        all_on.hc_fp8_gr_opt = true;
        all_on.hc_fp8_up_tc = true;
        all_on.cuda_kv_cow = true;
        all_on.cuda_copy_seq_batch = true;
        all_on.mtp_bf16_to_q8 = true;
        all_on.cuda_moe_hybrid_tc = true;
        all_on.coalesce_warm_unread = true;
        all_on.cuda_fuse_sh_gate_wide = true;
        all_on.wide_fast_n64 = true;
        all_on.cuda_moe_iq3s_tc = true;
        all_on.cuda_qsa_topk_v2 = true;
        all_on.cuda_qsa_shared_pfx = true;
        all_on.cuda_draft_rows_graph = true;
        all_on.bco_cold_prefix_split = true;
        all_on.cpu_iq3_fast_vbmi = true;
        all_on.cuda_agg_async_stage = true;
        all_on.qsa_gather_epoch_reuse = true;
        all_on.cuda_pinned_park = true;
        all_on.align_cache_every = true;
        all_on.nvfp4_gpu_group = true;
        all_on.cuda_moe_kquant_tc = true;
        all_on.cuda_agg_bco = true;
        all_on.bco_multi_wave = true;
        all_on.bulk_pin_hot_rank = true;
        all_on.direct_bulk_swap = true;
        all_on.cuda_pinned_park_mib = 1024;
        all_on.win_low_ram_policy = true;
        all_on.win_pvm_stage = 1;
        all_on.partial_writing_chunk = 4096;
        all_on.default_prompt_batch = 4096;
        all_on.mtp_draft_tier0_rows = 40960;
        all_on.batch_partial_gdn_ro = true;
        all_on.bulk_pin_cuda_agg_loan = true;
        all_on.win_persistent_mirror = true;
        all_on.win_tiered_cold_cache = true;
        all_on.cuda_bell_fast = true;
        all_on.auto_ple_direct = true;
        all_on.vram_reserve_cap_mib = 768;
        set_active_cuda_tier_defaults(all_on);

        CHECK(!cuda_bell_fast_enabled());
        CHECK(!cuda_batch_partial_gdn_ro_enabled());
        CHECK(resolve_cuda_auto_reserve_mib(1024, false) == 1024);
        CHECK(cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, 144 * kMiB, false, false) == 912 * kMiB);
        CHECK(cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, 144 * kMiB, false, false) == 912 * kMiB);
        CHECK(cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, 144 * kMiB, false, true) == 912 * kMiB);
        CHECK(mtp_draft_tier0_default_rows() == 0);
        CHECK(!host_ram_guard_opt_enabled());
        CHECK(!dense_tc_skip_output_note_enabled());
        CHECK(!gr_norm_q8_fused_enabled());
        CHECK(!gr_q8_down_inject_pair_enabled());
        CHECK(!hc_fp8_gr_opt_enabled());
        CHECK(!nvfp4_down_scatter_enabled());
        CHECK(!nvfp4_gpu_group_enabled());
        CHECK(!cuda_agg_embed_bcast_enabled());
        {
            ScopedEnv g_abco("STRATA_POLY_CUDA_AGG_BCO");
            test_set_env("STRATA_POLY_CUDA_AGG_BCO", nullptr);
            CHECK(!cuda_agg_bco_enabled());
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            // On HIP, explicit env=1 still works live while unset never inherits CUDA tier defaults.
            test_set_env("STRATA_POLY_CUDA_AGG_BCO", "1");
            CHECK(cuda_agg_bco_enabled());
            test_set_env("STRATA_POLY_CUDA_AGG_BCO", "0");
            CHECK(!cuda_agg_bco_enabled());
            test_set_env("STRATA_POLY_CUDA_AGG_BCO", nullptr);
            CHECK(!cuda_agg_bco_enabled());
#endif
        }
        CHECK(!cuda_agg_defer_save_enabled());
        CHECK(!qsa_gather_epoch_reuse_enabled());
        CHECK(!lazy_kv_compact_enabled());
        CHECK(!cuda_canon_wkey_enabled());
        CHECK(!cuda_indirect_graph_enabled());
        CHECK(!cuda_draft_rows_graph_enabled());
        CHECK(!cuda_step_r64_enabled());
        CHECK(!cuda_gpu_embed_enabled());
        CHECK(!wide_mmvq::wide_fast_n64_enabled());
        CHECK(!cuda_step_r64_companions_ready());
        CHECK(!resolve_cuda_idx_pool_fp16_auto_env(true));
        {
            ScopedEnv g_spfx("STRATA_POLY_QSA_SHARED_PFX");
            test_set_env("STRATA_POLY_QSA_SHARED_PFX", nullptr);
            CHECK(!qsa_shared_pfx_enabled());
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            // On HIP, explicit env=1 still works live while unset never inherits CUDA tier defaults.
            test_set_env("STRATA_POLY_QSA_SHARED_PFX", "1");
            CHECK(qsa_shared_pfx_enabled());
            test_set_env("STRATA_POLY_QSA_SHARED_PFX", "0");
            CHECK(!qsa_shared_pfx_enabled());
            test_set_env("STRATA_POLY_QSA_SHARED_PFX", nullptr);
            CHECK(!qsa_shared_pfx_enabled());
#endif
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        CHECK(!bulk_pin_mirror_enabled());
        CHECK(!bulk_pin_mirror_explicit_env_on());
#endif
        CHECK(!direct_bulk_swap_enabled());
        {
            ScopedEnv g_hrg("STRATA_POLY_HOST_RAM_GUARD_OPT");
            test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", nullptr);
            CHECK(!host_ram_guard_opt_explicit_env_on());
            test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", "0");
            CHECK(!host_ram_guard_opt_explicit_env_on());
            test_set_env("STRATA_POLY_HOST_RAM_GUARD_OPT", "1");
            CHECK(host_ram_guard_opt_explicit_env_on());
        }
#if !defined(STRATA_GPU_METAL)
        CHECK(PrefillSliceConfig::from_env().partial_writing_chunk == 0);
#endif
        reset_active_cuda_tier_defaults();
    }
#endif
}

void test_overrides_and_probe_safety() {
    // Test autotune override (-1 = env, 0 = off, 1 = on) and low-RAM opt-in override.
    set_cuda_autotune_override_for_test(0);
    CHECK(!cuda_autotune_enabled());
    set_cuda_autotune_override_for_test(1);
    CHECK(cuda_autotune_enabled());
    set_cuda_autotune_override_for_test(-1);
    if (const char* raw = std::getenv("STRATA_CUDA_AUTOTUNE"); !raw || !*raw) {
        // Phase 4c default ON when STRATA_CUDA_AUTOTUNE is unset.
        CHECK(cuda_autotune_enabled());
    }

    set_cuda_win8g_low_ram_override_for_test(1);
    CHECK(cuda_win8g_low_ram_enabled());
    set_cuda_win8g_low_ram_override_for_test(0);
    CHECK(!cuda_win8g_low_ram_enabled());
    set_cuda_win8g_low_ram_override_for_test(-1);
    if (const char* raw = std::getenv("STRATA_CUDA_WIN8G_LOW_RAM"); !raw || !*raw) {
        // Default OFF when STRATA_CUDA_WIN8G_LOW_RAM is unset.
        CHECK(!cuda_win8g_low_ram_enabled());
    }

    // Test topology override and safe fallback to real probe / stub.
    const CudaHwTopo mock = make_win8g_topo();
    set_cuda_hw_topo_override_for_test(&mock);
    const CudaHwTopo& got0 = cuda_hw_topo(0);
    const CudaHwTopo& got1 = cuda_hw_topo(1);
    CHECK(got0.sm_major == 12 && got0.sm_minor == 0 && got0.is_wddm);
    CHECK(got1.device_name == mock.device_name);

    // Clear override and ensure probing (or stubbing on non-CUDA builds) does not throw.
    set_cuda_hw_topo_override_for_test(nullptr);
    const CudaHwTopo& real_topo = cuda_hw_topo(0);
    CHECK(real_topo.sm_major >= 0);
    CHECK(cuda_host_total_ram_bytes() > 0);

    // Exercise log_cuda_hw_topo() across all 4 mock tiers (including exclusion telemetry) and baseline.
    {
        ScopedEnv g_cow("STRATA_POLY_CUDA_KV_COW");
        ScopedEnv g_tc("STRATA_POLY_IDX_POOL_FP16_TC");
        ScopedEnv g_fp16("STRATA_POLY_IDX_POOL_FP16");
        test_set_env("STRATA_POLY_CUDA_KV_COW", nullptr);
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", nullptr);
        test_set_env("STRATA_POLY_IDX_POOL_FP16", nullptr);

        set_cuda_hw_topo_override_for_test(&mock);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx_w8{};
        ctx_w8.all_cached = false;
        log_cuda_hw_topo(0, ctx_w8);
        // Exercise KV CoW exclusion telemetry on Win8G (alone and combined with FP16_TC=0).
        test_set_env("STRATA_POLY_CUDA_KV_COW", "1");
        log_cuda_hw_topo(0, ctx_w8);
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", "0");
        log_cuda_hw_topo(0, ctx_w8);
        test_set_env("STRATA_POLY_CUDA_KV_COW", nullptr);
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", nullptr);

        const CudaHwTopo mock96 = make_linux96g_topo();
        set_cuda_hw_topo_override_for_test(&mock96);
        CudaTierContext ctx_96{};
        ctx_96.all_cached = true;
        ctx_96.free_vram_bytes = 20 * kGiB;
        log_cuda_hw_topo(0, ctx_96);

        const CudaHwTopo mock89 = make_sm89_24g_linux_topo();
        set_cuda_hw_topo_override_for_test(&mock89);
        CudaTierContext ctx_89r{};
        ctx_89r.all_cached = true;
        log_cuda_hw_topo(0, ctx_89r);
        CudaTierContext ctx_89p{};
        ctx_89p.all_cached = false;
        log_cuda_hw_topo(0, ctx_89p);

        set_cuda_hw_topo_override_for_test(nullptr);
        set_cuda_autotune_override_for_test(-1);
        log_cuda_hw_topo(0, CudaTierContext{});
    }

    // Exercise cuda_autotune_validate_env() with valid and invalid STRATA_CUDA_AUTOTUNE / STRATA_CUDA_WIN8G_LOW_RAM.
    {
        ScopedEnv guard("STRATA_CUDA_AUTOTUNE");
        ScopedEnv guard_lr("STRATA_CUDA_WIN8G_LOW_RAM");
        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", nullptr);
        test_set_env("STRATA_CUDA_AUTOTUNE", nullptr);
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_AUTOTUNE", "0");
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_AUTOTUNE", "1");
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_AUTOTUNE", "auto");
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", "0");
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", "1");
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", "true");
        cuda_autotune_validate_env();
        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", "off");
        cuda_autotune_validate_env();

        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", "auto");
        bool threw_lr = false;
        try {
            cuda_autotune_validate_env();
        } catch (const std::runtime_error& e) {
            threw_lr = std::strstr(e.what(), "STRATA_CUDA_WIN8G_LOW_RAM") != nullptr;
        }
        CHECK(threw_lr);
        test_set_env("STRATA_CUDA_WIN8G_LOW_RAM", nullptr);

        test_set_env("STRATA_CUDA_AUTOTUNE", "bogus_val");
        bool threw = false;
        try {
            cuda_autotune_validate_env();
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "STRATA_CUDA_AUTOTUNE") != nullptr;
        }
        CHECK(threw);
    }
}

void test_active_defaults_seqlock_stress() {
    CudaTierContext ctx_w8{};
    ctx_w8.all_cached = false;
    ctx_w8.ple_direct = true;
    ctx_w8.hc_fp8 = true;
    ctx_w8.batch = 4;
    ctx_w8.kv_block_cache = true;
    const CudaTierDefaults w8 = cuda_tier_defaults(make_win8g_topo(), ctx_w8, true);
    CudaTierContext ctx_w8_bf16 = ctx_w8;
    ctx_w8_bf16.hc_fp8 = false;
    const CudaTierDefaults w8_bf16 = cuda_tier_defaults(make_win8g_topo(), ctx_w8_bf16, true);
    const CudaTierDefaults w8_16g = cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_w8, true, true);

    CudaTierContext ctx_96{};
    ctx_96.all_cached = true;
    ctx_96.free_vram_bytes = 20 * kGiB;
    const CudaTierDefaults l96 = cuda_tier_defaults(make_linux96g_topo(), ctx_96, true);
    CudaTierContext ctx_96_bhk = ctx_96;
    ctx_96_bhk.kv_block_cache = true;
    ctx_96_bhk.batch = 64;
    const CudaTierDefaults l96_bhk = cuda_tier_defaults(make_linux96g_topo(), ctx_96_bhk, true);

    CudaTierContext ctx_89r{};
    ctx_89r.all_cached = true;
    const CudaTierDefaults s89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89r, true);

    CudaTierContext ctx_89p{};
    ctx_89p.all_cached = false;
    const CudaTierDefaults s89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89p, true);

    const CudaTierDefaults profiles[7] = {w8, w8_bf16, w8_16g, l96, l96_bhk, s89r, s89p};
    set_active_cuda_tier_defaults(w8);

    std::atomic<bool> done{false};
    std::atomic<uint64_t> torn_reads{0};
    std::atomic<uint64_t> total_reads{0};

    constexpr int kWriters = 2;
    constexpr int kReaders = 4;
    constexpr int kWriteIters = 25000;

    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&]() {
            uint64_t local_reads = 0;
            while (!done.load(std::memory_order_acquire) || local_reads < 1000) {
                const CudaTierDefaults snap = active_cuda_tier_defaults();
                const bool ok = defaults_equal(snap, w8) || defaults_equal(snap, w8_bf16) ||
                                defaults_equal(snap, w8_16g) || defaults_equal(snap, l96) ||
                                defaults_equal(snap, l96_bhk) || defaults_equal(snap, s89r) ||
                                defaults_equal(snap, s89p);
                const bool is_w8 = (snap.cuda_agg_ring_stage_cap_mib == 192 && !snap.win_low_ram_policy);
                const bool is_s89p = (snap.cuda_agg_ring_stage_cap_mib == 128);
                const bool is_l96 = (snap.solo_dcut_min_slope == 0.02);
                if (!ok || snap.solo_leviathan_dcut || (snap.cuda_batch_hk_seg && !is_l96) ||
                    (snap.cuda_moe_agg && snap.cuda_indirect_graph) ||
                    (snap.cuda_agg_bf16_r && (snap.cuda_agg_win_outer != 32768 || snap.hc_fp8_gr_opt)) ||
                    ((snap.cuda_agg_win_outer == 17408 || snap.cuda_agg_win_outer == 18432 ||
                      snap.cuda_agg_win_outer == 32768) &&
                     snap.pinned_row_ring_mib == 64) ||
                    (snap.cuda_moe_kquant_tc !=
                     (is_l96 || snap.cuda_qsa_score_l2_cap_mib == 56 || is_w8)) ||
                    (snap.cuda_agg_bco != (is_w8 || is_s89p)) ||
                    (snap.bco_multi_wave != (is_w8 || is_s89p)) ||
                    (snap.batch_partial_gdn_ro != is_s89p) ||
                    (snap.bulk_pin_cuda_agg_loan != is_s89p) ||
                    ((snap.vram_reserve_cap_mib == 768) != is_s89p) ||
                    ((snap.cuda_agg_ring_stage_cap_mib == 128) != is_s89p) ||
                    ((snap.mtp_draft_tier0_rows == 40960) != (is_w8 || is_s89p)) ||
                    (snap.win_persistent_mirror != is_w8) ||
                    (snap.win_tiered_cold_cache != is_w8) ||
                    (snap.auto_ple_direct != is_w8) ||
                    ((snap.auto_ple_direct_min_mib == 8192) != is_w8) ||
                    (snap.cuda_bell_fast != is_w8) ||
                    (snap.cuda_pinned_park != (snap.cuda_pinned_park_mib == 1024)) ||
                    ((snap.cuda_qsa_score_l2_cap_mib == 24) != is_w8) ||
                    (snap.cuda_qsa_pair_q8_f16pv != (snap.cuda_qsa_score_l2_cap_mib == 56 || is_w8)) ||
                    (snap.cuda_q8_ldsm_pipe != (snap.cuda_qsa_score_l2_cap_mib == 56 && !is_s89p)) ||
                    (snap.cuda_q8_ldsm_pipe64 != is_s89p) ||
                    (snap.cuda_moe_kquant_dn_strip != is_s89p) ||
                    (snap.cuda_hybrid_cold != is_s89p) ||
                    (snap.cuda_agg_coread_borrow != is_s89p) ||
                    (snap.cuda_f32_small_tf32 != (is_w8 || is_s89p)) ||
                    (snap.cuda_qsa_bscores_f16acc !=
                     (is_l96 || snap.cuda_qsa_score_l2_cap_mib == 56 || is_w8)) ||
                    (snap.cuda_qsa_decoupled_prefill !=
                     (is_l96 || snap.cuda_qsa_score_l2_cap_mib == 56 || is_w8)) ||
                    (snap.cuda_qsa_score_bf16 != snap.cuda_qsa_bscores_f16acc) ||
                    (snap.cuda_qwen4_lazy_preload != (snap.cuda_qsa_score_l2_cap_mib == 56 || is_w8)) ||
                    (snap.wide_mmvq_cg_smemx != (snap.cuda_qsa_score_l2_cap_mib == 56 || is_w8)) ||
                    (snap.cuda_moe_kquant_tc_ext != ((snap.cuda_qsa_score_l2_cap_mib == 56 && !is_s89p) || is_w8)) ||
                    (snap.cuda_moe_iq2_tc != ((snap.cuda_qsa_score_l2_cap_mib == 56 && !is_s89p) || is_w8)) ||
                    (snap.coalesce_shared_prefix_bco_auto != snap.cuda_pinned_park) ||
                    (snap.cuda_qsa_pair_nvfp4_mxf4qk != (is_l96 || is_w8)) ||
                    (snap.cuda_moe_nvfp4_fused_aux != is_l96) ||
                    (snap.bulk_pin_hot_rank != snap.direct_bulk_swap) ||
                    (snap.bulk_pin_hot_rank != snap.bulk_pin_mirror) ||
                    (snap.cuda_agg_async_return && snap.bulk_pin_hot_rank) ||
                    (snap.cuda_window_full_graph != (is_l96 || snap.cuda_pinned_park)) ||
                    (snap.cuda_shexp_side_overlap != snap.cuda_window_full_graph) ||
                    (snap.nvfp4_gpu_group != (snap.cuda_window_full_graph || is_s89p)) ||
                    (snap.cuda_gdn_mid_chain != is_l96) ||
                    (snap.bulk_pin_mirror && (snap.win_pvm_stage == 1 || snap.win_low_ram_policy))) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                }
                ++local_reads;
            }
            total_reads.fetch_add(local_reads, std::memory_order_relaxed);
        });
    }

    std::vector<std::thread> writers;
    writers.reserve(kWriters);
    for (int w = 0; w < kWriters; ++w) {
        writers.emplace_back([&, w]() {
            for (int i = 0; i < kWriteIters; ++i) {
                set_active_cuda_tier_defaults(profiles[(i + w) % 7]);
            }
        });
    }

    for (auto& t : writers) t.join();
    done.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();

    CHECK(torn_reads.load() == 0);
    CHECK(total_reads.load() >= uint64_t(kReaders) * 1000u);

    reset_active_cuda_tier_defaults();
    CHECK(defaults_equal(active_cuda_tier_defaults(), CudaTierDefaults{}));
}

void test_format_cuda_tier_precision_switches() {
    auto lookup_from = [](const std::vector<std::pair<const char*, const char*>>& kvs) {
        return [kvs](const char* name) noexcept -> const char* {
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.first, name) == 0) return kv.second;
            }
            return nullptr;
        };
    };
    const auto empty_env = lookup_from({});

    // 1. Baseline (CudaTierDefaults{}, where only pre-Phase-4 nvfp4_fast=true) -> ""
    CHECK(format_cuda_tier_precision_switches(CudaTierDefaults{}, empty_env).empty());

    // 2. sm120-8g-wddm-32g (hc_fp8=false and hc_fp8=true) and sm120-8g-wddm-16g (cuda_gr_planes_mma & cuda_moe_kquant_tc OFF)
    {
        const CudaHwTopo w8 = make_win8g_topo();
        CudaTierContext ctx{};
        ctx.all_cached = false;
        ctx.hc_fp8 = false;
        const CudaTierDefaults d_no_fp8 = cuda_tier_defaults(w8, ctx, true);
        const std::string exp_no_fp8_base =
            "idx_pool_fp16,idx_pool_fp16_tc,qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,"
            "nvfp4_down_scatter,q8_tma_bk64,cuda_gr_planes_mma,dense_q8_requant,gr_norm_q8_fused,"
            "gr_q8_down_inject_pair,cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc";
        const std::string exp_no_fp8_tail_base =
            ",qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
            "q8_ws_tma_layer_scratch,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16";
        const std::string exp_no_fp8_tail_no_q8 =
            ",qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_bscores_f16acc,"
            "q8_ws_tma_layer_scratch,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16";
        const std::string exp_no_fp8_tail = exp_no_fp8_tail_base + ",cuda_moe_kquant_tc_ext";
        const std::string exp_no_fp8 = exp_no_fp8_base + exp_no_fp8_tail;
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, empty_env) == exp_no_fp8);

        // sm120-8g-wddm-16g must NOT include cuda_gr_planes_mma, cuda_moe_kquant_tc, cuda_moe_iq2_tc,
        // qsa_pair_nvfp4_f16pv, qsa_pair_nvfp4_mxf4qk, qsa_pair_q8_f16pv, qsa_bscores_f16acc, q8_ws_tma_layer_scratch,
        // cuda_f32_small_tf32, cuda_agg_bf16_r, qsa_score_bf16, or cuda_moe_kquant_tc_ext (zero extrapolation).
        const CudaTierDefaults d16_no_fp8 =
            cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx, true, /*low_ram_opt_in=*/true);
        const std::string exp_16g_no_fp8 =
            "idx_pool_fp16,idx_pool_fp16_tc,qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,"
            "nvfp4_down_scatter,q8_tma_bk64,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
            "cuda_moe_iq3s_tc";
        CHECK(format_cuda_tier_precision_switches(d16_no_fp8, empty_env) == exp_16g_no_fp8);

        ctx.hc_fp8 = true;
        const CudaTierDefaults d_fp8 = cuda_tier_defaults(w8, ctx, true);
        CHECK(!d_fp8.cuda_agg_bf16_r && d_fp8.cuda_agg_win_outer == 18432);
        const std::string exp_fp8 =
            exp_no_fp8_base +
            ",hc_fp8_gr_opt,hc_fp8_up_tc,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
            "q8_ws_tma_layer_scratch,cuda_f32_small_tf32,qsa_score_bf16,cuda_moe_kquant_tc_ext";
        CHECK(format_cuda_tier_precision_switches(d_fp8, empty_env) == exp_fp8);
        // Synthetic hc_fp8_gr_opt=true + cuda_agg_bf16_r=true must still omit cuda_agg_bf16_r.
        CudaTierDefaults d_fp8_both = d_fp8;
        d_fp8_both.cuda_agg_bf16_r = true;
        CHECK(format_cuda_tier_precision_switches(d_fp8_both, empty_env) == exp_fp8);

        // Exclusions and explicit overrides omit the affected switches:
        const std::string exp_no_idx =
            "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,q8_tma_bk64,"
            "cuda_gr_planes_mma,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
            "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc" +
            exp_no_fp8_tail;
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_CUDA_KV_COW", "1"}})) ==
              exp_no_idx);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_IDX_POOL_FP16_TC", "0"}})) ==
              exp_no_idx);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_IDX_POOL_FP16", "0"}})) ==
              exp_no_idx);
        // Explicit FP16=1 + TC=0 keeps idx_pool_fp16 while omitting idx_pool_fp16_tc.
        CHECK(format_cuda_tier_precision_switches(
                  d_no_fp8, lookup_from({{"STRATA_POLY_IDX_POOL_FP16", "1"}, {"STRATA_POLY_IDX_POOL_FP16_TC", "0"}})) ==
              ("idx_pool_fp16," + exp_no_idx));
        // Explicit CUDA_GR_PLANES_MMA=0 omits cuda_gr_planes_mma only.
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_CUDA_GR_PLANES_MMA", "0"}})) ==
              (exp_16g_no_fp8 + ",cuda_moe_kquant_tc,cuda_moe_iq2_tc" + exp_no_fp8_tail));
        // Explicit DENSE_Q8_REQUANT=0 omits dense_q8_requant only.
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})) ==
              ("idx_pool_fp16,idx_pool_fp16_tc,qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,"
               "nvfp4_down_scatter,q8_tma_bk64,cuda_gr_planes_mma,gr_norm_q8_fused,gr_q8_down_inject_pair,"
               "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc" +
               exp_no_fp8_tail));
        // Explicit QSA_PAIR_Q8=0 (also disables qsa_pair_q8_f16pv), CUDA_MOE_IQ3S_TC=0 (disables both iq3s_tc and iq2_tc), and CUDA_MOE_KQUANT_TC=0 roll back cleanly in precision=[...] (including cuda_moe_kquant_tc_ext).
        CHECK(format_cuda_tier_precision_switches(
                  d_no_fp8, lookup_from({{"STRATA_POLY_QSA_PAIR_Q8", "0"},
                                         {"STRATA_POLY_CUDA_MOE_IQ3S_TC", "0"},
                                         {"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"}})) ==
              ("idx_pool_fp16,idx_pool_fp16_tc,qsa_pair_nvfp4,nvfp4_swiglu_fuse,"
               "nvfp4_down_scatter,q8_tma_bk64,cuda_gr_planes_mma,dense_q8_requant,gr_norm_q8_fused,"
               "gr_q8_down_inject_pair" +
               exp_no_fp8_tail_no_q8));
        // Explicit STRATA_QSA_V3=0 omits qsa_pair_nvfp4_f16pv, qsa_pair_nvfp4_mxf4qk, and qsa_pair_q8_f16pv on sm120-8g-wddm-32g;
        // STRATA_POLY_QSA_PAIR_NVFP4=0 omits only the NVFP4 paired switches while keeping qsa_pair_q8_f16pv.
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_QSA_V3", "0"}})) ==
              (exp_no_fp8_base +
               ",qsa_bscores_f16acc,q8_ws_tma_layer_scratch,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16,cuda_moe_kquant_tc_ext"));
        {
            const std::string p_no_pair = format_cuda_tier_precision_switches(
                d_no_fp8, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "0"}}));
            CHECK(p_no_pair.find("qsa_pair_nvfp4_f16pv") == std::string::npos);
            CHECK(p_no_pair.find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
            CHECK(p_no_pair.find("qsa_pair_q8_f16pv") != std::string::npos);
        }
        // Explicit STRATA_QSA_SELECT_V2=2/0 omits both qsa_bscores_f16acc and qsa_score_bf16 on sm120-8g-wddm-32g;
        // mode 1/3 keeps both.
        const std::string exp_no_sv2 =
            exp_no_fp8_base +
            ",qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,q8_ws_tma_layer_scratch,cuda_f32_small_tf32,cuda_agg_bf16_r,cuda_moe_kquant_tc_ext";
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_QSA_SELECT_V2", "2"}})) ==
              exp_no_sv2);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_QSA_SELECT_V2", "0"}})) ==
              exp_no_sv2);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_QSA_SELECT_V2", "1"}})) ==
              exp_no_fp8);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_QSA_SELECT_V2", "3"}})) ==
              exp_no_fp8);
        // Rollback envs and explicit STRATA_POLY_Q8_PREFILL_GRP modes cleanly omit q8_ws_tma_layer_scratch from precision=[...].
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "32"}})) ==
              (exp_no_fp8_base +
               ",qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16,cuda_moe_kquant_tc_ext"));
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "1"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "row"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "128"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "256"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_TC", "0"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_Q8_TMA_BK64", "0"}}))
                  .find("q8_ws_tma_layer_scratch") == std::string::npos);
        // Explicit STRATA_POLY_DENSE_TC=0 omits both q8_ws_tma_layer_scratch and cuda_f32_small_tf32 on sm120-8g-wddm-32g; =1 preserves both.
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}})) ==
              (exp_no_fp8_base +
               ",qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_agg_bf16_r,qsa_score_bf16,cuda_moe_kquant_tc_ext"));
        CHECK(format_cuda_tier_precision_switches(d_no_fp8, lookup_from({{"STRATA_POLY_DENSE_TC", "1"}})) ==
              exp_no_fp8);
        // Explicit STRATA_POLY_CUDA_PREFILL_BF16_ACT=0 or STRATA_POLY_GR_NORM_Q8_FUSED=0 omits cuda_agg_bf16_r; =1 keeps it.
        CHECK(format_cuda_tier_precision_switches(
                  d_no_fp8, lookup_from({{"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"}})) ==
              (exp_no_fp8_base +
               ",qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc,q8_ws_tma_layer_scratch,cuda_f32_small_tf32,qsa_score_bf16,cuda_moe_kquant_tc_ext"));
        CHECK(format_cuda_tier_precision_switches(
                  d_no_fp8, lookup_from({{"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "1"}})) == exp_no_fp8);
        {
            const std::string no_gr = format_cuda_tier_precision_switches(
                d_no_fp8, lookup_from({{"STRATA_POLY_GR_NORM_Q8_FUSED", "0"}}));
            CHECK(no_gr.find("gr_norm_q8_fused") == std::string::npos);
            CHECK(no_gr.find("cuda_agg_bf16_r") == std::string::npos);
        }
        CHECK(format_cuda_tier_precision_switches(
                  d_no_fp8, lookup_from({{"STRATA_POLY_GR_NORM_Q8_FUSED", "1"}})) == exp_no_fp8);
    }

    // 3. sm120-96g-linux
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        const CudaTierDefaults d96 = cuda_tier_defaults(make_linux96g_topo(), ctx, true);
        CHECK(format_cuda_tier_precision_switches(d96, empty_env) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_bf16_tc_decode,cuda_bf16_tc_r128,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,cuda_fuse_sh_gate_wide,wide_fast_n64,"
              "cuda_moe_nvfp4,prefill_bf16_act,q8_prefill_grp=row,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_bscores_f16acc,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"}}))
                  .find("cuda_moe_kquant_tc") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_bf16_tc_decode,cuda_bf16_tc_r128,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,cuda_fuse_sh_gate_wide,wide_fast_n64,"
              "prefill_bf16_act,q8_prefill_grp=row,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_bscores_f16acc,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "false"}}))
                  .find("cuda_moe_nvfp4") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "true"}}))
                  .find("cuda_moe_nvfp4") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(
                  d96, lookup_from({{"STRATA_POLY_CUDA_BF16_TC_DECODE", "0"},
                                    {"STRATA_POLY_CUDA_BF16_TC_R128", "0"},
                                    {"STRATA_POLY_CUDA_Q80_WIDE_TC", "0"},
                                    {"STRATA_POLY_CUDA_MOE_HYBRID_TC", "0"},
                                    {"STRATA_POLY_GR_NORM_Q8_FUSED", "0"},
                                    {"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"},
                                    {"STRATA_POLY_Q8_TMA_BK64", "0"},
                                    {"STRATA_POLY_QSA_PAIR_Q8", "0"},
                                    {"STRATA_POLY_QSA_PAIR_NVFP4", "0"},
                                    {"STRATA_POLY_NVFP4_GPU_GROUP", "0"},
                                    {"STRATA_POLY_CUDA_MOE_NVFP4", "0"},
                                    {"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"},
                                    {"STRATA_QSA_SELECT_V2", "0"}})) ==
              "nvfp4_swiglu_fuse,nvfp4_down_scatter,"
              "cuda_gr_planes_mma,q8p_wide_tc,mtp_bf16_to_q8,cuda_fuse_sh_gate_wide,wide_fast_n64");
        // Verify qsa_bscores_f16acc is omitted on STRATA_QSA_SELECT_V2=2/0, dump, is_muse_glimmer, and AUTOTUNE=0,
        // while staying present on STRATA_QSA_SELECT_V2=1/3.
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_QSA_SELECT_V2", "2"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_bf16_tc_decode,cuda_bf16_tc_r128,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,cuda_fuse_sh_gate_wide,wide_fast_n64,"
              "cuda_moe_nvfp4,prefill_bf16_act,q8_prefill_grp=row,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk");
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_QSA_SELECT_V2", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_bf16_tc_decode,cuda_bf16_tc_r128,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,cuda_fuse_sh_gate_wide,wide_fast_n64,"
              "cuda_moe_nvfp4,prefill_bf16_act,q8_prefill_grp=row,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk");
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_QSA_SELECT_V2", "1"}}))
                  .find("qsa_bscores_f16acc,qsa_score_bf16") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_QSA_SELECT_V2", "3"}}))
                  .find("qsa_bscores_f16acc,qsa_score_bf16") != std::string::npos);
        {
            CudaTierContext ctx_dump = ctx;
            ctx_dump.dump = true;
            const std::string p_dump = format_cuda_tier_precision_switches(
                cuda_tier_defaults(make_linux96g_topo(), ctx_dump, true), empty_env);
            CHECK(p_dump.find("qsa_bscores_f16acc") == std::string::npos);
            CHECK(p_dump.find("qsa_score_bf16") == std::string::npos);
            CudaTierContext ctx_muse = ctx;
            ctx_muse.is_muse_glimmer = true;
            const std::string p_muse = format_cuda_tier_precision_switches(
                cuda_tier_defaults(make_linux96g_topo(), ctx_muse, true), empty_env);
            CHECK(p_muse.find("qsa_bscores_f16acc") == std::string::npos);
            CHECK(p_muse.find("qsa_score_bf16") == std::string::npos);
        }
        // Verify qsa_pair_nvfp4_f16pv and qsa_pair_nvfp4_mxf4qk are omitted when STRATA_QSA_V3=0,
        // STRATA_POLY_QSA_PAIR_NVFP4=0, parent d.qsa_pair_nvfp4=false (with env unset), or AUTOTUNE=0.
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_QSA_V3", "0"}}))
                  .find("qsa_pair_nvfp4_f16pv") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_QSA_V3", "0"}}))
                  .find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "0"}}))
                  .find("qsa_pair_nvfp4_f16pv") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d96, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "0"}}))
                  .find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
        {
            CudaTierDefaults d_no_pair = d96;
            d_no_pair.qsa_pair_nvfp4 = false;
            CHECK(format_cuda_tier_precision_switches(d_no_pair, empty_env)
                      .find("qsa_pair_nvfp4_f16pv") == std::string::npos);
            CHECK(format_cuda_tier_precision_switches(d_no_pair, empty_env)
                      .find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
            CHECK(format_cuda_tier_precision_switches(d_no_pair, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "1"}}))
                      .find("qsa_pair_nvfp4_f16pv") != std::string::npos);
            CHECK(format_cuda_tier_precision_switches(d_no_pair, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "1"}}))
                      .find("qsa_pair_nvfp4_mxf4qk") != std::string::npos);
        }
        CHECK(format_cuda_tier_precision_switches(cuda_tier_defaults(make_linux96g_topo(), ctx, false), empty_env)
                  .empty());
        // Verify exact per-switch runtime env parser alignment in precision log:
        // - hybrid_tc uses exact "1" ("true" is inactive -> omitted)
        // - fuse_sh_gate_wide / wide_fast_n64 / qsa_pair_* use v[0] != '0' ("false" is active -> still reported)
        // - gr_norm_q8_fused / q8_tma_bk64 use kOptBool ("false" is inactive -> omitted, also suppresses q8_prefill_grp=row)
        // - mtp_bf16_to_q8 trims ASCII whitespace (" 1 " is active -> still reported; "   " is omitted)
        CHECK(format_cuda_tier_precision_switches(
                  d96, lookup_from({{"STRATA_POLY_CUDA_MOE_HYBRID_TC", "true"},
                                    {"STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE", "false"},
                                    {"STRATA_POLY_WIDE_FAST_N64", "false"},
                                    {"STRATA_POLY_GR_NORM_Q8_FUSED", "false"},
                                    {"STRATA_POLY_Q8_TMA_BK64", "false"},
                                    {"STRATA_POLY_MTP_BF16_TO_Q8", " 1 "}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,cuda_bf16_tc_decode,cuda_bf16_tc_r128,cuda_q80_wide_tc,"
              "cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_fuse_sh_gate_wide,wide_fast_n64,cuda_moe_nvfp4,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_bscores_f16acc,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(
                  d96, lookup_from({{"STRATA_POLY_MTP_BF16_TO_Q8", "   "},
                                    {"STRATA_POLY_WIDE_FAST_N64", "0"},
                                    {"STRATA_POLY_Q8_PREFILL_GRP", "256"},
                                    {"STRATA_POLY_CUDA_PREFILL_FUSE_Q8P", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_bf16_tc_decode,cuda_bf16_tc_r128,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,cuda_moe_hybrid_tc,cuda_fuse_sh_gate_wide,cuda_moe_nvfp4,q8_prefill_grp=256,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_bscores_f16acc,qsa_score_bf16");
    }

    // 3b. sm121-gb10-128g-uma (non-Muse Qwen4 reports cuda_q80_wide_tc, cuda_moe_nvfp4, and harvested Blackwell precision flags and honors =0 suppression)
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        ctx.is_muse_glimmer = false;
        const CudaTierDefaults d121 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx, true);
        CHECK(format_cuda_tier_precision_switches(d121, empty_env) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,cuda_moe_nvfp4,"
              "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc");
        CHECK(format_cuda_tier_precision_switches(d121, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,cuda_q80_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,"
              "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc");
        CHECK(format_cuda_tier_precision_switches(d121, lookup_from({{"STRATA_POLY_CUDA_Q80_WIDE_TC", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,cuda_moe_nvfp4,"
              "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc");
        CHECK(format_cuda_tier_precision_switches(
                  d121, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "0"}, {"STRATA_POLY_CUDA_Q80_WIDE_TC", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "q8_tma_bk64,cuda_gr_planes_mma,q8p_wide_tc,"
              "gr_norm_q8_fused,cuda_moe_kquant_tc,mtp_bf16_to_q8,cuda_moe_hybrid_tc,"
              "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc");
        CHECK(format_cuda_tier_precision_switches(d121, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "false"}}))
                  .find("cuda_moe_nvfp4") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d121, lookup_from({{"STRATA_POLY_CUDA_MOE_NVFP4", "true"}}))
                  .find("cuda_moe_nvfp4") != std::string::npos);
        ctx.is_muse_glimmer = true;
        const CudaTierDefaults d121_muse = cuda_tier_defaults(make_sm121_gb10_topo(), ctx, true);
        CHECK(format_cuda_tier_precision_switches(d121_muse, empty_env) == "nvfp4_prefill");
    }

    // 4. sm89-24g-linux-resident
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        const CudaTierDefaults d89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, true);
        CHECK(format_cuda_tier_precision_switches(d89r, empty_env) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,qsa_score_bf16,cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(d89r, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,qsa_score_bf16,cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(d89r, lookup_from({{"STRATA_POLY_QSA_PAIR_Q8", "0"}})) ==
              "qsa_pair_nvfp4,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,"
              "qsa_bscores_f16acc,qsa_score_bf16,cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(d89r, lookup_from({{"STRATA_QSA_V3", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc,prefill_bf16_act,qsa_bscores_f16acc,"
              "qsa_score_bf16,cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(d89r, lookup_from({{"STRATA_QSA_SELECT_V2", "2"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,"
              "qsa_pair_q8_f16pv,cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(
                  d89r, lookup_from({{"STRATA_POLY_GR_NORM_Q8_FUSED", "0"},
                                     {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0"},
                                     {"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,cuda_moe_iq3s_tc,cuda_moe_kquant_tc,"
              "cuda_moe_iq2_tc,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,qsa_score_bf16,"
              "cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(
                  d89r, lookup_from({{"STRATA_POLY_CUDA_PREFILL_FUSE_Q8P", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_iq3s_tc,cuda_moe_kquant_tc,cuda_moe_iq2_tc,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,"
              "qsa_bscores_f16acc,qsa_score_bf16,cuda_moe_kquant_tc_ext");
        CHECK(format_cuda_tier_precision_switches(
                  d89r, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "0"},
                                     {"STRATA_POLY_QSA_PAIR_Q8", "0"},
                                     {"STRATA_POLY_NVFP4_SWIGLU_FUSE", "0"},
                                     {"STRATA_POLY_NVFP4_DOWN_SCATTER", "0"},
                                     {"STRATA_POLY_NVFP4_GPU_GROUP", "0"},
                                     {"STRATA_POLY_DENSE_Q8_REQUANT", "0"},
                                     {"STRATA_POLY_GR_NORM_Q8_FUSED", "0"},
                                     {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0"},
                                     {"STRATA_POLY_CUDA_MOE_IQ3S_TC", "0"},
                                     {"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"},
                                     {"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"},
                                     {"STRATA_QSA_SELECT_V2", "0"}})) ==
              "cuda_gr_planes_mma,q8p_wide_tc");
    }

    // 5. sm89-24g-linux-partial -> 17 verified precision switches + per-switch / hc_fp8 / dump / muse / autotune=0 rollback
    {
        CudaTierContext ctx{};
        ctx.all_cached = false;
        const CudaTierDefaults d89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, true);
        CHECK(format_cuda_tier_precision_switches(d89p, empty_env) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "q8_prefill_grp=256,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_NVFP4_SWIGLU_FUSE", "0"}})) ==
              "qsa_pair_q8,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
              "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_NVFP4_DOWN_SCATTER", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
              "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_NVFP4_GPU_GROUP", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
              "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "32"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_Q8_TC", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_CUDA_GR_PLANES_MMA", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,q8p_wide_tc,dense_q8_requant,"
              "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_Q8P_WIDE_TC", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "q8_prefill_grp=256,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(
                  d89p, lookup_from({{"STRATA_POLY_GR_NORM_Q8_FUSED", "0"},
                                     {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0"},
                                     {"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,cuda_moe_kquant_tc,q8_prefill_grp=256,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_CUDA_PREFILL_FUSE_Q8P", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_GR_NORM_Q8_FUSED", "0"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,q8_prefill_grp=256,"
              "qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_POLY_QSA_PAIR_Q8", "0"}})) ==
              "nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "q8_prefill_grp=256,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89p, lookup_from({{"STRATA_QSA_SELECT_V2", "2"}})) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "q8_prefill_grp=256,qsa_pair_q8_f16pv,cuda_f32_small_tf32,cuda_agg_bf16_r");
        CHECK(format_cuda_tier_precision_switches(
                  d89p, lookup_from({{"STRATA_POLY_QSA_PAIR_Q8", "0"},
                                     {"STRATA_POLY_NVFP4_SWIGLU_FUSE", "0"},
                                     {"STRATA_POLY_NVFP4_DOWN_SCATTER", "0"},
                                     {"STRATA_POLY_NVFP4_GPU_GROUP", "0"},
                                     {"STRATA_POLY_CUDA_GR_PLANES_MMA", "0"},
                                     {"STRATA_POLY_Q8P_WIDE_TC", "0"},
                                     {"STRATA_POLY_DENSE_Q8_REQUANT", "0"},
                                     {"STRATA_POLY_GR_NORM_Q8_FUSED", "0"},
                                     {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0"},
                                     {"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"},
                                     {"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"},
                                     {"STRATA_QSA_SELECT_V2", "2"},
                                     {"STRATA_POLY_DENSE_TC", "0"}}))
                  .empty());
        CudaTierContext ctx_hc = ctx;
        ctx_hc.hc_fp8 = true;
        const CudaTierDefaults d89p_hc = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_hc, true);
        CHECK(format_cuda_tier_precision_switches(d89p_hc, empty_env) ==
              "qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "q8_prefill_grp=256,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,qsa_score_bf16");
        const CudaTierDefaults d89p_off = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, false);
        CHECK(format_cuda_tier_precision_switches(d89p_off, empty_env).empty());
    }

    // 5b. sm89-16g-wddm-32g -> 18 verified precision switches + per-switch =0, hc_fp8, autotune=false, is_muse_glimmer, & dump checks
    {
        CudaTierContext ctx{};
        ctx.all_cached = false;
        const CudaTierDefaults d89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx, true);
        CHECK(format_cuda_tier_precision_switches(d89_16w, empty_env) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_QSA_PAIR_Q8", "0"}})) ==
              "qsa_pair_nvfp4,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_QSA_V3", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc,prefill_bf16_act,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_CUDA_PREFILL_FUSE_Q8P", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_NVFP4_SWIGLU_FUSE", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_NVFP4_DOWN_SCATTER", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_NVFP4_GPU_GROUP", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,cuda_gr_planes_mma,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_CUDA_GR_PLANES_MMA", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,q8p_wide_tc,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_Q8P_WIDE_TC", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "q8p_wide_tc,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_GR_NORM_Q8_FUSED", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "q8p_wide_tc,dense_q8_requant,gr_q8_down_inject_pair,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(
                  d89_16w, lookup_from({{"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,cuda_moe_kquant_tc,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,prefill_bf16_act,"
              "qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_f32_small_tf32,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(d89_16w, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,cuda_gr_planes_mma,"
              "q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,"
              "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,cuda_agg_bf16_r,"
              "qsa_score_bf16");
        CHECK(format_cuda_tier_precision_switches(
                  d89_16w, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "0"},
                                        {"STRATA_POLY_QSA_PAIR_Q8", "0"},
                                        {"STRATA_POLY_NVFP4_SWIGLU_FUSE", "0"},
                                        {"STRATA_POLY_NVFP4_DOWN_SCATTER", "0"},
                                        {"STRATA_POLY_NVFP4_GPU_GROUP", "0"},
                                        {"STRATA_POLY_CUDA_GR_PLANES_MMA", "0"},
                                        {"STRATA_POLY_Q8P_WIDE_TC", "0"},
                                        {"STRATA_POLY_DENSE_Q8_REQUANT", "0"},
                                        {"STRATA_POLY_GR_NORM_Q8_FUSED", "0"},
                                        {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "0"},
                                        {"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"},
                                        {"STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"},
                                        {"STRATA_POLY_DENSE_TC", "0"},
                                        {"STRATA_QSA_SELECT_V2", "2"}}))
                  .empty());
        const CudaTierDefaults d89_16w_off = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx, false);
        CHECK(format_cuda_tier_precision_switches(d89_16w_off, empty_env).empty());

        CudaTierContext ctx_hc = ctx;
        ctx_hc.hc_fp8 = true;
        const CudaTierDefaults d89_16w_hc = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_hc, true);
        CHECK(format_cuda_tier_precision_switches(d89_16w_hc, empty_env) ==
              "qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,"
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc,prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
              "cuda_f32_small_tf32,qsa_score_bf16");

        CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults d89_16w_muse = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_muse, true);
        CHECK(format_cuda_tier_precision_switches(d89_16w_muse, empty_env) ==
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc");

        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults d89_16w_dump = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_dump, true);
        CHECK(format_cuda_tier_precision_switches(d89_16w_dump, empty_env) ==
              "cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,gr_q8_down_inject_pair,"
              "cuda_moe_kquant_tc");
    }

    // 6. Exact per-switch env parser parity ("false" / "true" / "off" / "yes" boundaries across parser kinds):
    //    - kNonZeroFirst (v[0] != '0'): qsa_pair_nvfp4, qsa_pair_q8, cuda_gr_planes_mma, q8p_wide_tc
    //      -> "false" stays ENABLED (first char 'f' != '0'), only "0..." disables.
    //    - kExactOne (strcmp(v, "1") == 0): cuda_bf16_tc_decode, dense_q8_requant
    //      -> "true" is DISABLED (not exact "1"), only "1" stays enabled.
    //    - kOptBool (parse_optional_bool_str == 1): nvfp4_swiglu_fuse, nvfp4_down_scatter, q8_tma_bk64,
    //      gr_norm_q8_fused, gr_q8_down_inject_pair, hc_fp8_gr_opt, hc_fp8_up_tc
    //      -> "false" is DISABLED, "true"/"ON"/"Yes" stays enabled.
    //    - kOnTrueOne ("1"/"true"/"on", ASCII CI): cuda_moe_iq3s_tc
    //      -> "0"/"off"/"false"/"yes" is DISABLED, "1"/"true"/"ON" stays enabled.
    {
        CudaTierDefaults d_nz{};
        d_nz.qsa_pair_nvfp4 = true;
        d_nz.qsa_pair_q8 = true;
        d_nz.cuda_gr_planes_mma = true;
        d_nz.q8p_wide_tc = true;
        CHECK(format_cuda_tier_precision_switches(
                  d_nz, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "false"},
                                     {"STRATA_POLY_QSA_PAIR_Q8", "false"},
                                     {"STRATA_POLY_CUDA_GR_PLANES_MMA", "false"},
                                     {"STRATA_POLY_Q8P_WIDE_TC", "false"}})) ==
              "qsa_pair_nvfp4,qsa_pair_q8,cuda_gr_planes_mma,q8p_wide_tc");
        CHECK(format_cuda_tier_precision_switches(
                  d_nz, lookup_from({{"STRATA_POLY_QSA_PAIR_NVFP4", "0"},
                                     {"STRATA_POLY_QSA_PAIR_Q8", "0"},
                                     {"STRATA_POLY_CUDA_GR_PLANES_MMA", "0"},
                                     {"STRATA_POLY_Q8P_WIDE_TC", "0"}}))
                  .empty());

        CudaTierDefaults d_iq3s{};
        d_iq3s.cuda_moe_iq3s_tc = true;
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "0"}})).empty());
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "off"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "false"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "yes"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "1"}})) ==
              "cuda_moe_iq3s_tc");
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "TRUE"}})) ==
              "cuda_moe_iq3s_tc");
        CHECK(format_cuda_tier_precision_switches(d_iq3s, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "on"}})) ==
              "cuda_moe_iq3s_tc");

        CudaTierDefaults d_kq{};
        d_kq.cuda_moe_kquant_tc = true;
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"}})).empty());
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "off"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "false"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "yes"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "1"}})) ==
              "cuda_moe_kquant_tc");
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "TRUE"}})) ==
              "cuda_moe_kquant_tc");
        CHECK(format_cuda_tier_precision_switches(d_kq, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "on"}})) ==
              "cuda_moe_kquant_tc");

        CudaTierDefaults d_iq2{};
        d_iq2.cuda_moe_iq2_tc = true;
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "0"}})).empty());
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "off"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "false"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "yes"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "1"}})) ==
              "cuda_moe_iq2_tc");
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "TRUE"}})) ==
              "cuda_moe_iq2_tc");
        CHECK(format_cuda_tier_precision_switches(d_iq2, lookup_from({{"STRATA_POLY_CUDA_MOE_IQ3S_TC", "on"}})) ==
              "cuda_moe_iq2_tc");

        CudaTierDefaults d_one{};
        d_one.cuda_bf16_tc_decode = true;
        d_one.dense_q8_requant = true;
        CHECK(format_cuda_tier_precision_switches(
                  d_one, lookup_from({{"STRATA_POLY_CUDA_BF16_TC_DECODE", "true"},
                                      {"STRATA_POLY_DENSE_Q8_REQUANT", "true"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(
                  d_one, lookup_from({{"STRATA_POLY_CUDA_BF16_TC_DECODE", "1"},
                                      {"STRATA_POLY_DENSE_Q8_REQUANT", "1"}})) ==
              "cuda_bf16_tc_decode,dense_q8_requant");

        CudaTierDefaults d_opt{};
        d_opt.nvfp4_swiglu_fuse = true;
        d_opt.nvfp4_down_scatter = true;
        d_opt.nvfp4_gpu_group = true;
        d_opt.q8_tma_bk64 = true;
        d_opt.gr_norm_q8_fused = true;
        d_opt.gr_q8_down_inject_pair = true;
        d_opt.hc_fp8_gr_opt = true;
        d_opt.hc_fp8_up_tc = true;
        CHECK(format_cuda_tier_precision_switches(
                  d_opt, lookup_from({{"STRATA_POLY_NVFP4_SWIGLU_FUSE", "false"},
                                      {"STRATA_POLY_NVFP4_DOWN_SCATTER", "false"},
                                      {"STRATA_POLY_NVFP4_GPU_GROUP", "false"},
                                      {"STRATA_POLY_Q8_TMA_BK64", "false"},
                                      {"STRATA_POLY_GR_NORM_Q8_FUSED", "false"},
                                      {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "false"},
                                      {"STRATA_POLY_HC_FP8_GR_OPT", "false"},
                                      {"STRATA_POLY_HC_FP8_UP_TC", "false"}}))
                  .empty());
        CHECK(format_cuda_tier_precision_switches(
                  d_opt, lookup_from({{"STRATA_POLY_NVFP4_SWIGLU_FUSE", "true"},
                                      {"STRATA_POLY_NVFP4_DOWN_SCATTER", "TRUE"},
                                      {"STRATA_POLY_NVFP4_GPU_GROUP", "yes"},
                                      {"STRATA_POLY_Q8_TMA_BK64", "on"},
                                      {"STRATA_POLY_GR_NORM_Q8_FUSED", "Yes"},
                                      {"STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", "1"},
                                      {"STRATA_POLY_HC_FP8_GR_OPT", "ON"},
                                      {"STRATA_POLY_HC_FP8_UP_TC", "true"}})) ==
              "nvfp4_swiglu_fuse,nvfp4_down_scatter,nvfp4_gpu_group,q8_tma_bk64,gr_norm_q8_fused,"
              "gr_q8_down_inject_pair,hc_fp8_gr_opt,hc_fp8_up_tc");
    }

    // 7. Block-grouped q8_prefill_grp precision switch formatting & env rollbacks (default is 0 on all tiers).
    {
        CudaTierDefaults d_grp{};
        d_grp.dense_q8_requant = true;
        d_grp.q8_prefill_grp = 256;
        CHECK(format_cuda_tier_precision_switches(d_grp, empty_env) == "dense_q8_requant,q8_prefill_grp=256");
        CHECK(format_cuda_tier_precision_switches(d_grp, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "128"}})) ==
              "dense_q8_requant,q8_prefill_grp=128");
        CHECK(format_cuda_tier_precision_switches(d_grp, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "0"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d_grp, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "32"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d_grp, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})).empty());
        CHECK(format_cuda_tier_precision_switches(d_grp, lookup_from({{"STRATA_POLY_Q8_TC", "0"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d_grp, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}})) ==
              "dense_q8_requant");
        // Verify sm120-96g-linux sets q8_prefill_grp=1 (Per-Row) while all other tiers remain strictly 0.
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        CHECK(cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).q8_prefill_grp == 1);
        CudaTierContext ctx_muse = ctx_res;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults no_prefill_fuse_tiers[] = {
            cuda_tier_defaults(make_win8g_topo(), ctx_part, true),
            cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true),
            cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_muse, true),
        };
        for (const auto& td : no_prefill_fuse_tiers) {
            CHECK(!td.prefill_q8_fuse);
            CHECK(!td.prefill_bf16_act);
            CHECK(!td.nvfp4_scatter_strip);
            CHECK(!td.nvfp4_x2_sm120);
            CHECK(!td.q8_ws_tma_bk128);
            CHECK(td.default_solo_prompt_batch == 0);
        }
        // sm89-24g-linux & sm89-16g-wddm-32g non-Muse enable Track C prefill_q8_fuse + prefill_bf16_act
        // (solo pb=2048 on resident; q8_prefill_grp=256 strictly on partial), while keeping Blackwell-only
        // prefill switches strictly OFF.
        {
            const CudaTierDefaults d89_res = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true);
            const CudaTierDefaults d89_part = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true);
            const CudaTierDefaults d89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true);
            CHECK(d89_res.q8_prefill_grp == 0);
            CHECK(d89_part.q8_prefill_grp == 256);
            CHECK(d89_16w.q8_prefill_grp == 0);
            for (const auto& td : {d89_res, d89_part, d89_16w}) {
                CHECK(td.prefill_q8_fuse);
                CHECK(td.prefill_bf16_act);
                CHECK(!td.nvfp4_scatter_strip);
                CHECK(!td.nvfp4_x2_sm120);
                CHECK(!td.q8_ws_tma_bk128);
            }
            CHECK(d89_res.default_solo_prompt_batch == 2048);
            CHECK(d89_part.default_solo_prompt_batch == 0);
            CHECK(d89_16w.default_solo_prompt_batch == 0);
        }
    }

    // 8. nvfp4_prefill and flash128_v2_fp8 precision switch formatting & explicit env rollbacks.
    {
        CudaTierDefaults d_pf{};
        d_pf.nvfp4_prefill_mode = 1;
        d_pf.flash128_v2_mode = 2;
        CHECK(format_cuda_tier_precision_switches(d_pf, empty_env) == "nvfp4_prefill,flash128_v2_fp8");
        CHECK(format_cuda_tier_precision_switches(d_pf, lookup_from({{"STRATA_POLY_NVFP4_PREFILL", "0"}})) ==
              "flash128_v2_fp8");
        CHECK(format_cuda_tier_precision_switches(d_pf, lookup_from({{"STRATA_POLY_NVFP4_PREFILL", "off"}})) ==
              "flash128_v2_fp8");
        CHECK(format_cuda_tier_precision_switches(d_pf, lookup_from({{"STRATA_POLY_NVFP4_PREFILL", "1"}})) ==
              "nvfp4_prefill,flash128_v2_fp8");
        CHECK(format_cuda_tier_precision_switches(d_pf, lookup_from({{"STRATA_POLY_FLASH128_V2", "0"}})) ==
              "nvfp4_prefill");
        CHECK(format_cuda_tier_precision_switches(d_pf, lookup_from({{"STRATA_POLY_FLASH128_V2", "1"}})) ==
              "nvfp4_prefill");
        CHECK(format_cuda_tier_precision_switches(d_pf, lookup_from({{"STRATA_POLY_FLASH128_V2", "2"}})) ==
              "nvfp4_prefill,flash128_v2_fp8");
        CHECK(format_cuda_tier_precision_switches(
                  d_pf, lookup_from({{"STRATA_POLY_NVFP4_PREFILL", "0"}, {"STRATA_POLY_FLASH128_V2", "1"}}))
                  .empty());
    }
}

void test_multi_owner_tier_stack() {
    const CudaTierDefaults baseline{};
    CudaTierContext ctx_96{};
    ctx_96.all_cached = true;
    ctx_96.free_vram_bytes = 20 * kGiB;
    const CudaTierDefaults d96 = cuda_tier_defaults(make_linux96g_topo(), ctx_96, true);

    CudaTierContext ctx_w8{};
    ctx_w8.all_cached = false;
    const CudaTierDefaults dw8 = cuda_tier_defaults(make_win8g_topo(), ctx_w8, true);

    CudaTierContext ctx_89r{};
    ctx_89r.all_cached = true;
    const CudaTierDefaults d89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89r, true);

    const int owner_a = 1;
    const int owner_b = 2;
    const int owner_unknown = 3;

    // 1. Interleaved A(96g) -> B(baseline) -> ~B restores 96g -> ~A restores baseline.
    register_cuda_tier_owner(&owner_a, d96);
    CHECK(defaults_equal(active_cuda_tier_defaults(), d96));
    register_cuda_tier_owner(&owner_b, baseline);
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
    unregister_cuda_tier_owner(&owner_b);
    CHECK(defaults_equal(active_cuda_tier_defaults(), d96));
    unregister_cuda_tier_owner(&owner_a);
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));

    // 2. Same-owner update moves owner to top; unregistering unknown owner is no-op.
    register_cuda_tier_owner(&owner_a, d96);
    register_cuda_tier_owner(&owner_b, dw8);
    CHECK(defaults_equal(active_cuda_tier_defaults(), dw8));
    unregister_cuda_tier_owner(&owner_unknown);
    CHECK(defaults_equal(active_cuda_tier_defaults(), dw8));

    // Lookup A's own defaults while B is on top (for exact same-owner rollback).
    CudaTierDefaults saved_a{};
    CHECK(find_cuda_tier_owner(&owner_a, saved_a) && defaults_equal(saved_a, d96));
    CHECK(!find_cuda_tier_owner(&owner_unknown, saved_a));

    // A updates to d89r (moves A above B), then rolls back to saved_a, then A unregisters -> restores B (dw8).
    register_cuda_tier_owner(&owner_a, d89r);
    CHECK(defaults_equal(active_cuda_tier_defaults(), d89r));
    register_cuda_tier_owner(&owner_a, saved_a);
    CHECK(defaults_equal(active_cuda_tier_defaults(), d96));
    unregister_cuda_tier_owner(&owner_a);
    CHECK(defaults_equal(active_cuda_tier_defaults(), dw8));
    unregister_cuda_tier_owner(&owner_b);
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
}

void test_log_cuda_hw_topo_diagnostics() {
#if !defined(_WIN32)
    auto capture_stderr = [](auto&& fn) -> std::string {
        std::fflush(stderr);
        int fds[2] = {-1, -1};
        if (pipe(fds) != 0) return {};
        const int saved = dup(STDERR_FILENO);
        if (saved < 0) {
            close(fds[0]);
            close(fds[1]);
            return {};
        }
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        fn();
        std::fflush(stderr);
        dup2(saved, STDERR_FILENO);
        close(saved);
        std::string out;
        char buf[512];
        for (;;) {
            const ssize_t n = read(fds[0], buf, sizeof(buf));
            if (n <= 0) break;
            out.append(buf, static_cast<size_t>(n));
        }
        close(fds[0]);
        return out;
    };

    ScopedEnv g_cow("STRATA_POLY_CUDA_KV_COW");
    ScopedEnv g_tc("STRATA_POLY_IDX_POOL_FP16_TC");
    ScopedEnv g_fp16("STRATA_POLY_IDX_POOL_FP16");
    test_set_env("STRATA_POLY_CUDA_KV_COW", nullptr);
    test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", nullptr);
    test_set_env("STRATA_POLY_IDX_POOL_FP16", nullptr);

    // 1. WSL2 logs "wsl2-dxg" and profile=baseline.
    {
        CudaHwTopo wsl = make_sm89_24g_linux_topo();
        wsl.is_windows = false;
        wsl.is_wddm = true;
        set_cuda_hw_topo_override_for_test(&wsl);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx{};
        ctx.all_cached = true;
        const std::string s = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s.find("wsl2-dxg") != std::string::npos);
        CHECK(s.find("profile=baseline") != std::string::npos);
    }

    // 2. Baseline with early-latched FP16+TC logs dedicated early-latched precision line.
    {
        const CudaHwTopo w8 = make_win8g_topo();
        set_cuda_hw_topo_override_for_test(&w8);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;  // Win8G all_cached -> baseline
        const std::string s_latched = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_res, /*latched_fp16_tc=*/true); });
        CHECK(s_latched.find(
                  "strata-poly: CUDA autotune (baseline): early-latched precision=[idx_pool_fp16,idx_pool_fp16_tc] "
                  "(STRATA_CUDA_AUTOTUNE=0 to roll back)") != std::string::npos);
        const std::string s_plain = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_res, /*latched_fp16_tc=*/false); });
        CHECK(s_plain.find("early-latched") == std::string::npos);
    }

    // 3. Win8G eff_active deducts BOTH idx_pool_fp16 and idx_pool_fp16_tc (total 2, never 1 or 3).
    {
        const CudaHwTopo w8 = make_win8g_topo();
        set_cuda_hw_topo_override_for_test(&w8);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx{};
        ctx.all_cached = false;
        const int full_cnt = count_active_cuda_tier_features(cuda_tier_defaults(w8, ctx, true));
        const std::string want_full = std::to_string(full_cnt) + " features active";
        const std::string want_minus2 = std::to_string(full_cnt - 2) + " features active";

        const std::string s_none = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_none.find(want_full) != std::string::npos);

        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", "0");
        const std::string s_tc0 = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_tc0.find(want_minus2) != std::string::npos);

        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", nullptr);
        test_set_env("STRATA_POLY_CUDA_KV_COW", "1");
        const std::string s_cow = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_cow.find(want_minus2) != std::string::npos);

        // Both set simultaneously still deducts exactly 2 (never 3).
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", "0");
        const std::string s_both = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_both.find(want_minus2) != std::string::npos);
        test_set_env("STRATA_POLY_IDX_POOL_FP16_TC", nullptr);
        test_set_env("STRATA_POLY_CUDA_KV_COW", nullptr);
    }

    // 4. Opt-in sm120-8g-wddm-16g logs profile=sm120-8g-wddm-16g when low-RAM opt-in is enabled,
    // and profile=baseline on 16 GiB RAM when low-RAM opt-in is disabled.
    {
        const CudaHwTopo w8_16g = make_win8g_topo(8 * kGiB, 16 * kGiB);
        set_cuda_hw_topo_override_for_test(&w8_16g);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx{};
        ctx.all_cached = false;

        set_cuda_win8g_low_ram_override_for_test(0);
        const std::string s_off = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_off.find("profile=baseline") != std::string::npos);

        set_cuda_win8g_low_ram_override_for_test(1);
        const std::string s_on = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_on.find("profile=sm120-8g-wddm-16g") != std::string::npos);
        CHECK(s_on.find("strata-poly: CUDA autotune (sm120-8g-wddm-16g):") != std::string::npos);

        set_cuda_win8g_low_ram_override_for_test(-1);
    }

    // 5. sm120-96g-linux logs exclusion when STRATA_POLY_CUDA_INDIRECT_GRAPH=0 disables auto cuda_draft_rows_graph.
    {
        ScopedEnv g_ind("STRATA_POLY_CUDA_INDIRECT_GRAPH");
        ScopedEnv g_dr("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH");
        test_set_env("STRATA_POLY_CUDA_INDIRECT_GRAPH", nullptr);
        test_set_env("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);

        const CudaHwTopo l96 = make_linux96g_topo();
        set_cuda_hw_topo_override_for_test(&l96);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx96{};
        ctx96.all_cached = true;
        ctx96.free_vram_bytes = 20 * kGiB;
        const int full_cnt = count_active_cuda_tier_features(cuda_tier_defaults(l96, ctx96, true));
        const std::string want_full = std::to_string(full_cnt) + " features active";
        const std::string want_minus1 = std::to_string(full_cnt - 1) + " features active";

        const std::string s_ok = capture_stderr([&]() { log_cuda_hw_topo(0, ctx96); });
        CHECK(s_ok.find(want_full) != std::string::npos);
        CHECK(s_ok.find("cuda_draft_rows_graph(indirect_graph=0)") == std::string::npos);

        test_set_env("STRATA_POLY_CUDA_INDIRECT_GRAPH", "0");
        const std::string s_excl = capture_stderr([&]() { log_cuda_hw_topo(0, ctx96); });
        CHECK(s_excl.find(want_minus1) != std::string::npos);
        CHECK(s_excl.find("cuda_draft_rows_graph(indirect_graph=0)") != std::string::npos);
    }

    // 6. sm89-16g-wddm-32g startup log prints profile, active count, and exact precision switch list.
    {
        ScopedEnv g_nv4_swi("STRATA_POLY_NVFP4_SWIGLU_FUSE");
        ScopedEnv g_nv4_ds("STRATA_POLY_NVFP4_DOWN_SCATTER");
        ScopedEnv g_nv4_grp("STRATA_POLY_NVFP4_GPU_GROUP");
        ScopedEnv g_gr_mma("STRATA_POLY_CUDA_GR_PLANES_MMA");
        ScopedEnv g_q8p_tc("STRATA_POLY_Q8P_WIDE_TC");
        ScopedEnv g_dense_q8("STRATA_POLY_DENSE_Q8_REQUANT");
        ScopedEnv g_gr_norm("STRATA_POLY_GR_NORM_Q8_FUSED");
        ScopedEnv g_gr_down("STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR");
        ScopedEnv g_moe_kq("STRATA_POLY_CUDA_MOE_KQUANT_TC");
        ScopedEnv g_qsa_nvfp4("STRATA_POLY_QSA_PAIR_NVFP4");
        ScopedEnv g_qsa_q8("STRATA_POLY_QSA_PAIR_Q8");
        ScopedEnv g_qsa_v3("STRATA_QSA_V3");
        ScopedEnv g_qsa_sv2("STRATA_QSA_SELECT_V2");
        ScopedEnv g_pf_fuse("STRATA_POLY_CUDA_PREFILL_FUSE_Q8P");
        ScopedEnv g_pf_bf16("STRATA_POLY_CUDA_PREFILL_BF16_ACT");
        ScopedEnv g_dense_tc("STRATA_POLY_DENSE_TC");
        test_set_env("STRATA_POLY_NVFP4_SWIGLU_FUSE", nullptr);
        test_set_env("STRATA_POLY_NVFP4_DOWN_SCATTER", nullptr);
        test_set_env("STRATA_POLY_NVFP4_GPU_GROUP", nullptr);
        test_set_env("STRATA_POLY_CUDA_GR_PLANES_MMA", nullptr);
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", nullptr);
        test_set_env("STRATA_POLY_DENSE_Q8_REQUANT", nullptr);
        test_set_env("STRATA_POLY_GR_NORM_Q8_FUSED", nullptr);
        test_set_env("STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR", nullptr);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        test_set_env("STRATA_POLY_QSA_PAIR_NVFP4", nullptr);
        test_set_env("STRATA_POLY_QSA_PAIR_Q8", nullptr);
        test_set_env("STRATA_QSA_V3", nullptr);
        test_set_env("STRATA_QSA_SELECT_V2", nullptr);
        test_set_env("STRATA_POLY_CUDA_PREFILL_FUSE_Q8P", nullptr);
        test_set_env("STRATA_POLY_CUDA_PREFILL_BF16_ACT", nullptr);
        test_set_env("STRATA_POLY_DENSE_TC", nullptr);

        const CudaHwTopo s89_16w = make_sm89_16g_wddm_topo();
        set_cuda_hw_topo_override_for_test(&s89_16w);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx_w16{};
        ctx_w16.all_cached = false;

        const std::string s_on = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_w16); });
        CHECK(s_on.find("win-wddm") != std::string::npos);
        CHECK(s_on.find("profile=sm89-16g-wddm-32g") != std::string::npos);
        CHECK(s_on.find("strata-poly: CUDA autotune (sm89-16g-wddm-32g): 58 features active, "
                        "precision=[qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,"
                        "nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
                        "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,"
                        "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
                        "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16]") != std::string::npos);

        CudaTierContext ctx_w16_muse = ctx_w16;
        ctx_w16_muse.is_muse_glimmer = true;
        const std::string s_muse = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_w16_muse); });
        CHECK(s_muse.find("strata-poly: CUDA autotune (sm89-16g-wddm-32g): 37 features active, "
                          "precision=[cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,gr_norm_q8_fused,"
                          "gr_q8_down_inject_pair,cuda_moe_kquant_tc]") != std::string::npos);

        ctx_w16.batch = 2;
        ctx_w16.kv_block_cache = true;
        const std::string s_b2 = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_w16); });
        CHECK(s_b2.find("strata-poly: CUDA autotune (sm89-16g-wddm-32g): 60 features active, "
                        "precision=[qsa_pair_nvfp4,qsa_pair_q8,nvfp4_swiglu_fuse,nvfp4_down_scatter,"
                        "nvfp4_gpu_group,cuda_gr_planes_mma,q8p_wide_tc,dense_q8_requant,"
                        "gr_norm_q8_fused,gr_q8_down_inject_pair,cuda_moe_kquant_tc,"
                        "prefill_bf16_act,qsa_pair_nvfp4_f16pv,qsa_pair_q8_f16pv,qsa_bscores_f16acc,"
                        "cuda_f32_small_tf32,cuda_agg_bf16_r,qsa_score_bf16]") != std::string::npos);

        set_cuda_autotune_override_for_test(0);
        const std::string s_off = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_w16); });
        CHECK(s_off.find("profile=off") != std::string::npos);
        CHECK(s_off.find("CUDA autotune (") == std::string::npos);
    }

    // 7. Integrated Linux UMA formatting: is_integrated=true logs "linux-uma", false logs ", linux,".
    {
        CudaHwTopo uma = make_sm121_gb10_topo();
        uma.is_integrated = true;
        set_cuda_hw_topo_override_for_test(&uma);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        const std::string s_uma = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_uma.find(", linux-uma,") != std::string::npos);
        CHECK(s_uma.find("profile=sm121-gb10-128g-uma") != std::string::npos);

        uma.is_integrated = false;
        set_cuda_hw_topo_override_for_test(&uma);
        const std::string s_lin = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_lin.find(", linux,") != std::string::npos);
        CHECK(s_lin.find("linux-uma") == std::string::npos);

        // WSL2 takes precedence over is_integrated.
        uma.is_integrated = true;
        uma.is_wddm = true;
        set_cuda_hw_topo_override_for_test(&uma);
        const std::string s_wsl = capture_stderr([&]() { log_cuda_hw_topo(0, ctx); });
        CHECK(s_wsl.find(", wsl2-dxg,") != std::string::npos);
        CHECK(s_wsl.find("linux-uma") == std::string::npos);
    }

    set_cuda_hw_topo_override_for_test(nullptr);
    set_cuda_autotune_override_for_test(-1);
#endif
}

void test_resolve_cuda_prompt_batch() {
    // 1. Auto-promotion 1024 -> 4096 when auto_pb == 4096, autotune ON, !dump, !explicit, max_context >= 4096.
    CHECK(resolve_cuda_prompt_batch_value(/*prompt_batch=*/1024, /*prompt_batch_explicit=*/false, /*dump=*/false,
                                          /*max_context=*/4096, /*auto_pb=*/4096, /*autotune_on=*/true) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(/*prompt_batch=*/1024, /*prompt_batch_explicit=*/false, /*dump=*/false,
                                          /*max_context=*/131072, /*auto_pb=*/4096, /*autotune_on=*/true) == 4096);

    // 2. Explicit --prompt-batch ALWAYS preserves caller value (even 1024 or 512 or 2048).
    CHECK(resolve_cuda_prompt_batch_value(1024, /*prompt_batch_explicit=*/true, false, 131072, 4096, true) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(512, /*prompt_batch_explicit=*/true, false, 131072, 4096, true) == 512);
    CHECK(resolve_cuda_prompt_batch_value(2048, /*prompt_batch_explicit=*/true, false, 131072, 4096, true) == 2048);

    // 3. --dump ALWAYS preserves caller value.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, /*dump=*/true, 131072, 4096, true) == 1024);

    // 4. STRATA_CUDA_AUTOTUNE=0 ALWAYS preserves caller value.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, 4096, /*autotune_on=*/false) == 1024);

    // 5. Baseline / unpromoted tiers (auto_pb == 0 or <= prompt_batch) preserve caller value.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, /*auto_pb=*/0, true) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, /*auto_pb=*/1024, true) == 1024);

    // 6. Non-default caller prompt_batch != 1024 (even with explicit=false) preserves caller value.
    CHECK(resolve_cuda_prompt_batch_value(512, false, false, 131072, 4096, true) == 512);
    CHECK(resolve_cuda_prompt_batch_value(2048, false, false, 131072, 4096, true) == 2048);

    // 7. max_context < auto_pb preserves 1024 (including exact boundary 4095).
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, /*max_context=*/4095, 4096, true) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, /*max_context=*/2048, 4096, true) == 1024);

    // 8. End-to-end with early tier defaults across all hardware tiers.
    const CudaTierDefaults de96 =
        cuda_tier_defaults_early(make_linux96g_topo(), /*split=*/false, /*partial_cache_expected=*/false, true);
    CHECK(de96.default_prompt_batch == 8192);
    // With default post_weight_free_bytes == 0 (< 18 GiB floor), auto_pb=8192 gracefully falls back to 4096.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, false) == 1024);
    const CudaTierDefaults de96_part =
        cuda_tier_defaults_early(make_linux96g_topo(), /*split=*/false, /*partial_cache_expected=*/true, true);
    CHECK(de96_part.default_prompt_batch == 0);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96_part.default_prompt_batch, true) == 1024);
    const CudaTierDefaults de96_muse = cuda_tier_defaults_early(
        make_linux96g_topo(), /*split=*/false, /*partial_cache_expected=*/false, true, false, false,
        /*is_muse_glimmer=*/true);
    CHECK(de96_muse.default_prompt_batch == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96_muse.default_prompt_batch, true,
                                          /*batch=*/64, de96_muse.default_solo_prompt_batch, 32 * kGiB) == 4096);
    const CudaTierDefaults de96_dump = cuda_tier_defaults_early(
        make_linux96g_topo(), /*split=*/false, /*partial_cache_expected=*/false, true, true, false, false, false,
        /*dump=*/true);
    CHECK(de96_dump.default_prompt_batch == 0);
    const CudaTierDefaults de8g =
        cuda_tier_defaults_early(make_win8g_topo(), /*split=*/false, /*partial_cache_expected=*/true, true);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de8g.default_prompt_batch, true) == 1024);
    const CudaTierDefaults de89 =
        cuda_tier_defaults_early(make_sm89_24g_linux_topo(), /*split=*/false, /*partial_cache_expected=*/false, true);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de89.default_prompt_batch, true) == 1024);

    // 9. Solo & batched prompt_batch lift on sm120-96g-linux:
    //    - batch == 0 (solo): >=30 GiB -> 16384, >=18 GiB -> 8192, <18 GiB -> 4096 (max_context >= 4096).
    //    - batch > 0 (batched, auto_pb == 8192): >=18 GiB & max_context >= 8192 -> 8192; otherwise gracefully falls
    //      back to 4096 when max_context >= 4096 (never degrades from 4096 down to 1024).
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 37 * kGiB) == 16384);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 262144, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 32 * kGiB) == 16384);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 16384, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 30 * kGiB) == 16384);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 29 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 18 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 16383, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 37 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 17 * kGiB) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 0) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 8191, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 37 * kGiB) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/16, de96.default_solo_prompt_batch, 37 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 311296, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 8192, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 18 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 311296, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 18 * kGiB - 1u) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 311296, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 12 * kGiB) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 8191, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 4096, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 4095, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 2048, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 311296, de96.default_prompt_batch, /*autotune_on=*/false,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, /*dump=*/true, 311296, de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, /*prompt_batch_explicit=*/true, false, 311296,
                                          de96.default_prompt_batch, true,
                                          /*batch=*/64, de96.default_solo_prompt_batch, 32 * kGiB) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, false,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 37 * kGiB) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(4096, true, false, 131072, de96.default_prompt_batch, true,
                                          /*batch=*/0, de96.default_solo_prompt_batch, 37 * kGiB) == 4096);

    // 10. Solo prompt_batch lift on sm121-gb10-128g-uma Qwen4 (non-Muse resident early defaults).
    const CudaTierDefaults de121 =
        cuda_tier_defaults_early(make_sm121_gb10_topo(), /*split=*/false, /*partial_cache_expected=*/false, true);
    CHECK(de121.default_prompt_batch == 4096 && de121.default_solo_prompt_batch == 16384);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de121.default_prompt_batch, true,
                                          /*batch=*/0, de121.default_solo_prompt_batch, 64 * kGiB) == 16384);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de121.default_prompt_batch, true,
                                          /*batch=*/0, de121.default_solo_prompt_batch, 20 * kGiB) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de121.default_prompt_batch, true,
                                          /*batch=*/8, de121.default_solo_prompt_batch, 64 * kGiB) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de121.default_prompt_batch, false,
                                          /*batch=*/0, de121.default_solo_prompt_batch, 64 * kGiB) == 1024);

    // 11. estimate_cuda_early_reserve_bytes() matches engine.cpp::default_reserve_mib() and explicit 256 MiB floor.
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, /*opt_vram_reserve_mib=*/0, false) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, 0, true) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, 128, false) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, 255, true) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, 256, false) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, 512, false) == 512 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(0u, 1024, true) == 1024 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(0u, -1, false) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(0u, -1, true) == 512 * kMiB);
    // Normal (!ram_tight): clamp(total >> 25, 256, 768) MiB.
    CHECK(estimate_cuda_early_reserve_bytes(4 * kGiB, -1, false) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(8 * kGiB, -1, false) == 256 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(16 * kGiB, -1, false) == 512 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, -1, false) == 768 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24564 * kMiB, -1, false) == 767 * kMiB);  // RTX 4090 D 24,564 MiB
    CHECK(estimate_cuda_early_reserve_bytes(96 * kGiB, -1, false) == 768 * kMiB);
    // Tight (ram_tight): clamp(total >> 24, 512, 1024) MiB.
    CHECK(estimate_cuda_early_reserve_bytes(4 * kGiB, -1, true) == 512 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(8 * kGiB, -1, true) == 512 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(12 * kGiB, -1, true) == 768 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(16 * kGiB, -1, true) == 1024 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(24 * kGiB, -1, true) == 1024 * kMiB);
    CHECK(estimate_cuda_early_reserve_bytes(96 * kGiB, -1, true) == 1024 * kMiB);

    // 12. estimate_cuda_early_kv_bytes() exact Qwen4-35B-A3B geometry, QSA idx_pool, and edge/overflow safety.
    // Qwen4-35B-A3B: 11 attn layers (10 trunk + 1 MTP), n_kv=2, k_dim=256, v_dim=256, QSA idx_layers=11, idx_dim=128, idx_block=4.
    const uint64_t kv_64k_q8 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kQ8_0,
                                                            11, 128, 4, 65536, false);
    const uint64_t kv_64k_k8v4 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kK8V4,
                                                              11, 128, 4, 65536, false);
    const uint64_t kv_64k_nv4 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kNvfp4,
                                                             11, 128, 4, 65536, false);
    const uint64_t kv_64k_q4 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kQ4_0,
                                                            11, 128, 4, 65536, false);
    const uint64_t kv_128k_q4 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 131072, EarlyKvFmtKind::kQ4_0,
                                                             11, 128, 4, 131072, false);
    const uint64_t kv_64k_fp16 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kFp16,
                                                              11, 128, 4, 65536, false);
    const uint64_t kv_128k_q8 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 131072, EarlyKvFmtKind::kQ8_0,
                                                             11, 128, 4, 131072, false);
    const uint64_t kv_160k_q8 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 163840, EarlyKvFmtKind::kQ8_0,
                                                             11, 128, 4, 163840, false);
    const uint64_t kv_256k_q8 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 262144, EarlyKvFmtKind::kQ8_0,
                                                             11, 128, 4, 262144, false);
    const uint64_t kv_160k_nv4 = estimate_cuda_early_kv_bytes(11, 2, 256, 256, 163840, EarlyKvFmtKind::kNvfp4,
                                                              11, 128, 4, 163840, false);
    CHECK(kv_64k_q8 == 836 * kMiB);
    CHECK(kv_64k_k8v4 == 836 * kMiB);
    CHECK(kv_64k_nv4 == 484 * kMiB);
    CHECK(kv_64k_q4 == 1232 * kMiB);   // Q4_0 (396 MiB) + dequantized Q8_0 shadow (748 MiB) + QSA idx_pool (88 MiB)
    CHECK(kv_128k_q4 == 2464 * kMiB);
    CHECK(kv_64k_fp16 == 1496 * kMiB);
    CHECK(kv_128k_q8 == 1672 * kMiB);
    CHECK(kv_160k_q8 == 2090 * kMiB);
    CHECK(kv_256k_q8 == 3344 * kMiB);
    CHECK(kv_160k_nv4 == 1210 * kMiB);
    // idx_pool FP16 halves the 88 MiB idx_pool contribution (836 - 44 = 792 MiB); no QSA removes it (748 MiB).
    CHECK(estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kQ8_0,
                                       11, 128, 4, 65536, true) == 792 * kMiB);
    CHECK(estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kQ8_0) == 748 * kMiB);
    // Non-divisible block/dim ceiling math:
    // k_dim=33 -> 2 blocks (33 + 4 = 37 B), v_dim=65 -> 3 blocks (65 + 6 = 71 B) => 108 B/tok (Q8_0);
    // kQ4_0 adds 2*18 + 3*18 = 90 B => 198 B/tok.
    CHECK(estimate_cuda_early_kv_bytes(1, 1, 33, 65, 1, EarlyKvFmtKind::kQ8_0) == 108u);
    CHECK(estimate_cuda_early_kv_bytes(1, 1, 33, 65, 1, EarlyKvFmtKind::kNvfp4) == 90u);
    CHECK(estimate_cuda_early_kv_bytes(1, 1, 33, 65, 1, EarlyKvFmtKind::kQ4_0) == 198u);
    // idx_context_rows=5, idx_block=4 -> ceil(5/4)=2 blocks * 128 * 4 = 1024 B.
    CHECK(estimate_cuda_early_kv_bytes(0, 2, 256, 256, 65536, EarlyKvFmtKind::kQ8_0, 1, 128, 4, 5, false) == 1024u);
    // Zero / negative inputs return 0 safely.
    CHECK(estimate_cuda_early_kv_bytes(0, 2, 256, 256, 65536, EarlyKvFmtKind::kFp16) == 0u);
    CHECK(estimate_cuda_early_kv_bytes(-1, 2, 256, 256, 65536, EarlyKvFmtKind::kQ8_0) == 0u);
    CHECK(estimate_cuda_early_kv_bytes(11, 0, 256, 256, 65536, EarlyKvFmtKind::kQ8_0) == 0u);
    CHECK(estimate_cuda_early_kv_bytes(11, 2, 0, 256, 65536, EarlyKvFmtKind::kQ8_0) == 0u);
    CHECK(estimate_cuda_early_kv_bytes(11, 2, 256, 0, 65536, EarlyKvFmtKind::kQ8_0) == 0u);
    CHECK(estimate_cuda_early_kv_bytes(11, 2, 256, 256, 0, EarlyKvFmtKind::kQ8_0) == 0u);
    CHECK(estimate_cuda_early_kv_bytes(11, 2, 256, 256, 65536, EarlyKvFmtKind::kQ8_0, 11, 128, 0, 65536, false) ==
          748 * kMiB);
    // Overflow saturation: INT_MAX geometry saturates to ~uint64_t(0) without wrap.
    CHECK(estimate_cuda_early_kv_bytes(INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, EarlyKvFmtKind::kFp16,
                                       INT_MAX, INT_MAX, 1, INT_MAX, false) == ~uint64_t(0));
    CHECK(estimate_cuda_early_kv_bytes(INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, EarlyKvFmtKind::kQ8_0) ==
          ~uint64_t(0));
    CHECK(estimate_cuda_early_kv_bytes(INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, EarlyKvFmtKind::kQ4_0) ==
          ~uint64_t(0));

    // 13. KV-aware solo prompt_batch=2048 headroom gating on sm89-24g-linux (RTX 4090 / 4090 D 24 GiB).
    CHECK(de89.default_prompt_batch == 0 && de89.default_solo_prompt_batch == 2048);
    // Qwen4-NVFP4 on 24G Linux triggers partial_cache_expected=true early (19.66 > 19.58 GiB) yet loads 100% resident.
    const CudaTierDefaults de89_part =
        cuda_tier_defaults_early(make_sm89_24g_linux_topo(), /*split=*/false, /*partial_cache_expected=*/true, true);
    CHECK(de89_part.default_prompt_batch == 0 && de89_part.default_solo_prompt_batch == 2048);
    const uint64_t pw_nvfp4 = 2700 * kMiB;  // RTX 4090 D post-weight+reserve headroom for Qwen4-35B-A3B-NVFP4
    for (const CudaTierDefaults& d89e : {de89, de89_part}) {
        // 64K q8_0 (836 MiB KV) & 64K nvfp4 (484 MiB KV) -> post_kv >= 1792 MiB -> promote to 2048.
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_64k_q8) == 2048);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_64k_nv4) == 2048);
        // 64K/128K q4_0 (1232 / 2464 MiB incl. Q8_0 shadow), 128K/160K/256K q8_0, 160K nvfp4, and 64K fp16
        // -> post_kv < 1792 MiB -> stay 1024 (0 evictions, 0 OOM).
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_64k_q4) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_128k_q4) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_128k_q8) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 163840, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_160k_q8) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 262144, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_256k_q8) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 163840, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_160k_nv4) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, pw_nvfp4, kv_64k_fp16) == 1024);
        // Partial-cache models like UD-Q4_K_XL (weights > VRAM -> post_weight_free == 0) stay 1024.
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, d89e.default_prompt_batch, true,
                                              /*batch=*/0, d89e.default_solo_prompt_batch, 0u, kv_64k_q8) == 1024);
    }

    // 14. compute_cuda_early_post_weight_free_bytes(): --max-vram-mib clamp, dg_ weight deduction, reserve floor, overflow.
    {
        const uint64_t rtx4090d_free = 24064 * kMiB;
        const uint64_t rtx4090d_total = 24564 * kMiB;
        const uint64_t qwen4_nvfp4_w = 20131 * kMiB;
        // Default unset reserve (767 MiB) & no max_vram cap: 24064 - 20131 - 767 = 3166 MiB -> 64K q8_0 promotes to 2048.
        const uint64_t pw_default = compute_cuda_early_post_weight_free_bytes(
            rtx4090d_free, rtx4090d_total, qwen4_nvfp4_w, /*draft_weight_bytes=*/0u, -1, 0, false);
        CHECK(pw_default == 3166 * kMiB);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_default, kv_64k_q8) == 2048);

        // --max-vram-mib 16384 clamps 23.5 GiB down to 16 GiB -> 0 post-weight free -> stays 1024.
        const uint64_t pw_cap16g = compute_cuda_early_post_weight_free_bytes(
            rtx4090d_free, rtx4090d_total, qwen4_nvfp4_w, 0u, -1, /*opt_max_vram_mib=*/16384, false);
        CHECK(pw_cap16g == 0u);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_cap16g, kv_64k_q8) == 1024);

        // --max-vram-mib larger than early_free does not raise available VRAM above early_free.
        CHECK(compute_cuda_early_post_weight_free_bytes(
                  rtx4090d_free, rtx4090d_total, qwen4_nvfp4_w, 0u, -1, 32768, false) == pw_default);

        // Loaded draft GGUF (dg_) weight bytes reduce headroom below 1792 MiB post-KV -> stays 1024.
        const uint64_t pw_with_dg = compute_cuda_early_post_weight_free_bytes(
            rtx4090d_free, rtx4090d_total, qwen4_nvfp4_w, /*draft_weight_bytes=*/600 * kMiB, -1, 0, false);
        CHECK(pw_with_dg == 2566 * kMiB);  // >= 2560 MiB post-weight, but 2566 - 836 = 1730 MiB < 1792 MiB post-KV
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_with_dg, kv_64k_q8) == 1024);

        // Explicit --vram-reserve-mib 0 still enforces 256 MiB floor: 24064 - 20131 - 256 = 3677 MiB.
        CHECK(compute_cuda_early_post_weight_free_bytes(
                  rtx4090d_free, rtx4090d_total, qwen4_nvfp4_w, 0u, 0, 0, false) == 3677 * kMiB);

        // Overflow saturation: gpu_weight_bytes + draft_weight_bytes + reserve saturates cleanly -> 0u.
        CHECK(compute_cuda_early_post_weight_free_bytes(
                  rtx4090d_free, rtx4090d_total, ~uint64_t(0) - 100u, 1000u, -1, 0, false) == 0u);
        CHECK(compute_cuda_early_post_weight_free_bytes(
                  ~uint64_t(0), rtx4090d_total, ~uint64_t(0), 1u, 512, 0, false) == 0u);
    }

    // 15. has_cuda_early_external_drafter(): DFlash2 external --draft-model (!dg_), --dmtp-dir, STRATA_POLY_DMTP_DIR.
    {
        // External --draft-model with !dg_, draft enabled, window != 1 -> fail-closed (true).
        CHECK(has_cuda_early_external_drafter(/*has_draft_model_path=*/true, /*has_dg_loaded=*/false,
                                              /*draft_enabled=*/true, /*window=*/0, false, false));
        CHECK(has_cuda_early_external_drafter(true, false, true, 8, false, false));
        // Already loaded via dg_ (deducted via draft_weight_bytes), --no-draft, or --window 1 -> false.
        CHECK(!has_cuda_early_external_drafter(true, /*has_dg_loaded=*/true, true, 0, false, false));
        CHECK(!has_cuda_early_external_drafter(true, false, /*draft_enabled=*/false, 0, false, false));
        CHECK(!has_cuda_early_external_drafter(true, false, true, /*window=*/1, false, false));
        // --dmtp-dir or STRATA_POLY_DMTP_DIR always fail-closed regardless of draft_model / dg_ / draft / window.
        CHECK(has_cuda_early_external_drafter(false, false, false, 1, /*has_dmtp_dir=*/true, false));
        CHECK(has_cuda_early_external_drafter(false, true, true, 0, true, false));
        CHECK(has_cuda_early_external_drafter(false, false, false, 1, false, /*has_dmtp_env=*/true));
        CHECK(has_cuda_early_external_drafter(false, true, true, 0, false, true));
        // No external drafter -> false.
        CHECK(!has_cuda_early_external_drafter(false, false, true, 0, false, false));
        // End-to-end: fail-closed est_kv_bytes = ~uint64_t(0) blocks sm89-24g pb=2048 while leaving sm120-96g unaffected.
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, de89.default_prompt_batch, true,
                                              0, de89.default_solo_prompt_batch, pw_nvfp4, ~uint64_t(0)) == 1024);
        CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                              0, de96.default_solo_prompt_batch, 30 * kGiB, ~uint64_t(0)) == 16384);
    }
    // Exact floor boundaries and edge cases:
    // - est_kv_bytes == 0 requires post_weight_free >= 2560 MiB.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, 2560 * kMiB, 0u) == 2048);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, 2560 * kMiB - 1u, 0u) == 1024);
    // - Exact post_kv_free == 1792 MiB boundary (2700 - 908 == 1792).
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_nvfp4, 908 * kMiB) == 2048);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_nvfp4, 908 * kMiB + 1u) == 1024);
    // - est_kv_bytes > post_weight_free (including UINT64_MAX) never underflows -> 1024.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_nvfp4, pw_nvfp4 + 1u) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, 0, 2048, pw_nvfp4, ~uint64_t(0)) == 1024);
    // - max_context boundary (2048 vs 2047).
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 2048, 0, true, 0, 2048, pw_nvfp4, kv_64k_q8) == 2048);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 2047, 0, true, 0, 2048, pw_nvfp4, kv_64k_q8) == 1024);
    // - batch > 0, dump, explicit prompt_batch, autotune=false all preserve caller value.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, /*batch=*/1, 2048, pw_nvfp4, kv_64k_q8) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, true, /*batch=*/4, 2048, pw_nvfp4, kv_64k_q8) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, /*dump=*/true, 65536, 0, true, 0, 2048, pw_nvfp4, kv_64k_q8) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, /*explicit=*/true, false, 65536, 0, true, 0, 2048, pw_nvfp4, kv_64k_q8) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(4096, /*explicit=*/true, false, 65536, 0, true, 0, 2048, pw_nvfp4, kv_64k_q8) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, 0, /*autotune_on=*/false, 0, 2048, pw_nvfp4, kv_64k_q8) == 1024);
    // - allow_early_mtp_q8 == false keeps default_solo_prompt_batch == 0 -> stays 1024.
    const CudaTierDefaults de89_no_mtp = cuda_tier_defaults_early(
        make_sm89_24g_linux_topo(), false, false, true, /*allow_early_mtp_q8=*/false);
    CHECK(de89_no_mtp.default_solo_prompt_batch == 0);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, de89_no_mtp.default_prompt_batch, true,
                                          0, de89_no_mtp.default_solo_prompt_batch, pw_nvfp4, kv_64k_q8) == 1024);
    // - Zero-extrapolation: sm89-16g-wddm, sm120-8g-wddm, and sm89-24g Muse-Glimmer keep default_solo_prompt_batch == 0;
    //   sm120-96g and sm121-gb10 retain exact 16384/8192/4096 behavior regardless of est_kv_bytes.
    const CudaTierDefaults de89_16w =
        cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, true, true);
    const CudaTierDefaults de89_muse = cuda_tier_defaults_early(
        make_sm89_24g_linux_topo(), false, false, true, true, false, /*is_muse_glimmer=*/true);
    CHECK(de8g.default_solo_prompt_batch == 0);
    CHECK(de89_16w.default_solo_prompt_batch == 0);
    CHECK(de89_muse.default_solo_prompt_batch == 0);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, de8g.default_prompt_batch, true,
                                          0, de8g.default_solo_prompt_batch, pw_nvfp4, kv_64k_q8) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, de89_16w.default_prompt_batch, true,
                                          0, de89_16w.default_solo_prompt_batch, pw_nvfp4, kv_64k_q8) == 1024);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 65536, de89_muse.default_prompt_batch, true,
                                          0, de89_muse.default_solo_prompt_batch, pw_nvfp4, kv_64k_q8) == 1024);
    // sm120-96g / sm121-gb10 branches are unchanged even when est_kv_bytes is passed.
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          0, de96.default_solo_prompt_batch, 30 * kGiB, kv_256k_q8) == 16384);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          0, de96.default_solo_prompt_batch, 18 * kGiB, kv_256k_q8) == 8192);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de96.default_prompt_batch, true,
                                          0, de96.default_solo_prompt_batch, 10 * kGiB, kv_64k_q8) == 4096);
    CHECK(resolve_cuda_prompt_batch_value(1024, false, false, 131072, de121.default_prompt_batch, true,
                                          0, de121.default_solo_prompt_batch, 64 * kGiB, kv_256k_q8) == 16384);
}

void test_wide_mmvq_type_supported() {
    CHECK(wide_mmvq::type_supported(8));   // Q8_0
    CHECK(wide_mmvq::type_supported(10));  // Q2_K
    CHECK(wide_mmvq::type_supported(11));  // Q3_K
    CHECK(wide_mmvq::type_supported(12));  // Q4_K
    CHECK(wide_mmvq::type_supported(13));  // Q5_K
    CHECK(wide_mmvq::type_supported(14));  // Q6_K
    CHECK(wide_mmvq::type_supported(16));  // IQ2_XXS
    CHECK(wide_mmvq::type_supported(17));  // IQ2_XS
    CHECK(wide_mmvq::type_supported(18));  // IQ3_XXS
    CHECK(wide_mmvq::type_supported(21));  // IQ3_S
    CHECK(wide_mmvq::type_supported(22));  // IQ2_S
    CHECK(wide_mmvq::type_supported(23));  // IQ4_XS
    CHECK(wide_mmvq::type_supported(40));  // NVFP4
    CHECK(!wide_mmvq::type_supported(0));   // F32
    CHECK(!wide_mmvq::type_supported(1));   // F16
    CHECK(!wide_mmvq::type_supported(2));   // Q4_0
    CHECK(!wide_mmvq::type_supported(19));  // IQ1_S
    CHECK(!wide_mmvq::type_supported(30));  // BF16

    // Dense Muse-Glimmer ro_step_verify wide-row NVFP4 eligibility (reclaims 2.51 GiB dead Mmq::work halves)
    CHECK(wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, false, true, true, false, true, true));
    CHECK(wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 32, false, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 31, false, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 65, false, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 128, false, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(12, 6656, 64, false, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, true, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, false, false, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, false, true, false, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, false, true, true, true, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, false, true, true, false, false, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 6656, 64, false, true, true, false, true, false));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 128, 64, false, true, true, false, true, true));
    CHECK(!wide_mmvq::nvfp4_ro_step_wide_eligible(40, 0, 64, false, true, true, false, true, true));

#if TEST_CUDA_POLICY_ACTIVE
    {
        ScopedEnv se_n2("STRATA_POLY_WIDE_MMA_FAST_N2");
        wide_mmvq::wide_fast_n2_override(-1);
        set_cuda_autotune_override_for_test(1);
        test_set_env("STRATA_POLY_WIDE_MMA_FAST_N2", nullptr);
        wide_mmvq::wide_fast_n2_reset_env_cache_for_test();
        CHECK(!wide_mmvq::wide_fast_n2_enabled());

        test_set_env("STRATA_POLY_WIDE_MMA_FAST_N2", "1");
        wide_mmvq::wide_fast_n2_reset_env_cache_for_test();
        CHECK(wide_mmvq::wide_fast_n2_enabled());

        // Atomic rollback when STRATA_CUDA_AUTOTUNE=0 (even on cached env=1).
        set_cuda_autotune_override_for_test(0);
        CHECK(!wide_mmvq::wide_fast_n2_enabled());

        // Explicit test override(1)/(0) remains deterministic; -1 restores autotune rollback.
        wide_mmvq::wide_fast_n2_override(1);
        CHECK(wide_mmvq::wide_fast_n2_enabled());
        wide_mmvq::wide_fast_n2_override(0);
        CHECK(!wide_mmvq::wide_fast_n2_enabled());
        wide_mmvq::wide_fast_n2_override(-1);
        CHECK(!wide_mmvq::wide_fast_n2_enabled());

        // Restoring autotune=1 restores cached env=1.
        set_cuda_autotune_override_for_test(1);
        CHECK(wide_mmvq::wide_fast_n2_enabled());

        test_set_env("STRATA_POLY_WIDE_MMA_FAST_N2", nullptr);
        wide_mmvq::wide_fast_n2_reset_env_cache_for_test();
        set_cuda_autotune_override_for_test(-1);
    }
#endif
}

void test_muse_glimmer_sm120_96g_tier_graduation() {
    const CudaTierDefaults baseline{};
    const CudaHwTopo topo96 = make_linux96g_topo();

    auto assert_all_muse_fields_off = [](const CudaTierDefaults& d) {
        CHECK(!d.muse_kv_cow);
        CHECK(!d.muse_fattn_mxf4qk);
        CHECK(!d.muse_cascade_attn);
        CHECK(!d.muse_cascade_wave_align);
        CHECK(!d.muse_pack_prefill);
        CHECK(!d.muse_wide_fast);
        CHECK(!d.fast_head_norm_rope);
        CHECK(!d.df2_b16_fast);
        CHECK(!d.df2_ctx_batch_tc);
        CHECK(!d.draft_screen);
        CHECK(!d.df2_gpu_embed);
        CHECK(!d.muse_nvfp4_d128);
        CHECK(!d.muse_fdec_wave_k64);
        CHECK(!d.nvfp4_keep_scratch);
        CHECK(!d.muse_df2_gpu_ring);
        CHECK(!d.df2_ctx_cublas);
        CHECK(!d.muse_dcut_low_slope);
        CHECK(!d.muse_q8_decode_v2);
        CHECK(!d.dense_solo_full_piece);
        CHECK(!d.cuda_muse_batch_df2);
        CHECK(!d.cuda_muse_co_df2_fair_share);
        CHECK(!d.muse_nvfp4_dense);
        CHECK(!d.cuda_muse_batch_df2_nvfp4_only);
        CHECK(!d.muse_nvfp4_weight_cache);
        CHECK(!d.nvfp4_no_streamk);
        CHECK(!d.wide_fast_n64_gt32);
        CHECK(!d.cuda_uma_drop);
        CHECK(d.flash128_v2_mode == 0);
        CHECK(d.nvfp4_prefill_mode == 0);
        CHECK(d.nvfp4_gu_tile_n == 0);
        CHECK(d.nvfp4_min_rows == 0);
        CHECK(d.muse_prompt_batch == 0);
        CHECK(d.cuda_muse_batch_df2_max_c == 0);
        CHECK(d.cuda_muse_batch_df2_max_r == 0);
    };

    // Centralized SM-count helpers for Muse kernels.
    CHECK(!cuda_muse_nvfp4_high_sm_device(0));
    CHECK(!cuda_muse_nvfp4_high_sm_device(119));
    CHECK(cuda_muse_nvfp4_high_sm_device(120));
    CHECK(cuda_muse_nvfp4_high_sm_device(188));
    CHECK(!cuda_muse_attn_high_sm_device(0));
    CHECK(!cuda_muse_attn_high_sm_device(47));
    CHECK(cuda_muse_attn_high_sm_device(48));
    CHECK(cuda_muse_attn_high_sm_device(128));

    // Pure tri-state resolver truth table for Muse NVFP4-G16 D=128 attention.
    CHECK(resolve_cuda_muse_nvfp4_d128_enabled(1, 0, false));
    CHECK(!resolve_cuda_muse_nvfp4_d128_enabled(0, 1, true));
    CHECK(resolve_cuda_muse_nvfp4_d128_enabled(-1, 1, false));
    CHECK(!resolve_cuda_muse_nvfp4_d128_enabled(-1, 0, true));
    CHECK(resolve_cuda_muse_nvfp4_d128_enabled(-1, -1, true));
    CHECK(!resolve_cuda_muse_nvfp4_d128_enabled(-1, -1, false));

    auto lookup_from = [](const std::vector<std::pair<const char*, const char*>>& kvs) {
        return [kvs](const char* name) noexcept -> const char* {
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.first, name) == 0) return kv.second;
            }
            return nullptr;
        };
    };
    const auto empty_env = lookup_from({});

    // 1. sm120-96g-linux + is_muse_glimmer=false -> all Muse fields remain strictly OFF/0 (byte-identical Qwen4).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        ctx.is_muse_glimmer = false;
        const CudaTierDefaults d_qwen = cuda_tier_defaults(topo96, ctx, true);
        assert_all_muse_fields_off(d_qwen);
        CHECK(!d_qwen.idx_pool_fp16);
        CHECK(d_qwen.idx_pool_fp16_tc);
        CHECK(d_qwen.cuda_batch_hk_flat_prefill);
        CHECK(d_qwen.cuda_qsa_decoupled_prefill);
        CHECK(d_qwen.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d_qwen.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d_qwen.cuda_qsa_bscores_f16acc);
        CHECK(d_qwen.cuda_qsa_score_bf16);
        CHECK(d_qwen.cuda_moe_nvfp4);
        CHECK(d_qwen.cuda_moe_kquant_tc);
        CHECK(!d_qwen.solo_leviathan_dcut);
        CHECK(d_qwen.default_prompt_batch == 8192);
        CHECK(count_active_cuda_tier_features(d_qwen) == 71);
        CHECK(format_cuda_tier_precision_switches(d_qwen, empty_env).find("idx_pool_fp16") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_qwen, empty_env).find("nvfp4_prefill") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_qwen, empty_env).find("flash128_v2_fp8") == std::string::npos);

        const CudaTierDefaults de_qwen = cuda_tier_defaults_early(
            topo96, false, false, true, /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false,
            /*is_muse_glimmer=*/false);
        assert_all_muse_fields_off(de_qwen);
        CHECK(de_qwen.vmm_big_pool && de_qwen.mtp_bf16_to_q8 && de_qwen.cuda_kv_cow && de_qwen.gr_norm_q8_fused &&
              de_qwen.align_cache_every && de_qwen.default_prompt_batch == 8192 &&
              de_qwen.default_solo_prompt_batch == 16384 && !de_qwen.idx_pool_fp16 && de_qwen.idx_pool_fp16_tc &&
              de_qwen.cuda_batch_hk_flat_prefill && de_qwen.cuda_bf16_tc_r128 && de_qwen.shared_hn_scratch &&
              de_qwen.cuda_batch_mtp_wide && de_qwen.cuda_batch_mtp_k_mode == 2 && de_qwen.cuda_step_rmax == 256 &&
              de_qwen.cuda_moe_nvfp4 && de_qwen.cuda_compact_idx_save);
        CHECK(count_active_cuda_tier_features(de_qwen) == 16);
    }

    // 2. sm120-96g-linux + is_muse_glimmer=true + !kv_nvfp4 + !dump -> graduated Muse fields ON, rejected switches OFF.
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = false;
        ctx.dump = false;

        const CudaTierDefaults d_muse = cuda_tier_defaults(topo96, ctx, true);
        CHECK(!d_muse.idx_pool_fp16);
        CHECK(!d_muse.idx_pool_fp16_tc);
        CHECK(!d_muse.cuda_batch_hk_flat_prefill);
        CHECK(d_muse.muse_kv_cow);
        CHECK(d_muse.muse_fattn_mxf4qk);
        CHECK(d_muse.muse_cascade_attn);
        CHECK(!d_muse.muse_cascade_wave_align);
        CHECK(d_muse.muse_pack_prefill);
        CHECK(d_muse.muse_wide_fast);
        CHECK(d_muse.fast_head_norm_rope);
        CHECK(d_muse.df2_b16_fast);
        CHECK(!d_muse.df2_ctx_batch_tc);
        CHECK(d_muse.draft_screen);
        CHECK(d_muse.df2_gpu_embed);
        CHECK(d_muse.muse_nvfp4_d128);
        CHECK(d_muse.muse_fdec_wave_k64);
        CHECK(d_muse.nvfp4_keep_scratch);
        CHECK(d_muse.muse_df2_gpu_ring);
        CHECK(d_muse.df2_ctx_cublas);
        CHECK(d_muse.muse_dcut_low_slope);
        CHECK(d_muse.bco_cold_prefix_split);
        CHECK(d_muse.muse_q8_decode_v2);
        CHECK(d_muse.cuda_gpu_embed);
        CHECK(d_muse.flash128_v2_mode == 1);
        CHECK(d_muse.nvfp4_prefill_mode == 1);
        CHECK(d_muse.nvfp4_min_rows == 128);
        CHECK(d_muse.default_prompt_batch == 4096);
        CHECK(d_muse.muse_prompt_batch == 4096);
        CHECK(d_muse.dense_solo_full_piece);
        // Stage 2 Track P3 C-adaptive gearbox (NVFP4-only BDF2 C<=8, R<=64; protects Q4_K).
        CHECK(d_muse.muse_nvfp4_dense);
        CHECK(d_muse.cuda_muse_batch_df2);
        CHECK(d_muse.cuda_muse_batch_df2_nvfp4_only);
        CHECK(d_muse.cuda_muse_batch_df2_max_c == 8);
        CHECK(d_muse.cuda_muse_batch_df2_max_r == 64);
        CHECK(d_muse.muse_nvfp4_weight_cache);
        // Rejected / sm121-only & Qwen4-only C64 switches stay strictly OFF/0/64 on sm120-96g-linux Muse.
        CHECK(!d_muse.solo_leviathan_dcut);
        CHECK(!d_muse.cuda_bf16_tc_r128);
        CHECK(!d_muse.shared_hn_scratch);
        CHECK(!d_muse.cuda_q80_wide_tc);
        CHECK(!d_muse.cuda_gdn_ro_wide);
        CHECK(!d_muse.cuda_draft_chain_graph);
        CHECK(!d_muse.cuda_batch_mtp_wide);
        CHECK(d_muse.cuda_batch_mtp_k_mode == 0);
        CHECK(d_muse.cuda_step_rmax == 64);
        CHECK(!d_muse.nvfp4_no_streamk);
        CHECK(d_muse.nvfp4_gu_tile_n == 0);
        CHECK(!d_muse.wide_fast_n64_gt32);
        CHECK(!d_muse.cuda_uma_drop);
        CHECK(!d_muse.cuda_qsa_decoupled_prefill);
        CHECK(!d_muse.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(!d_muse.cuda_qsa_bscores_f16acc);
        CHECK(!d_muse.cuda_qsa_score_bf16);
        CHECK(!d_muse.cuda_moe_nvfp4);
        CHECK(count_active_cuda_tier_features(d_muse) == 67);
        // Explicit --max-vram-mib cap clears ONLY muse_nvfp4_weight_cache (0 keeps it ON).
        {
            CudaTierDefaults d_uncapped = d_muse;
            reconcile_muse_nvfp4_weight_cache_cap(d_uncapped, 0);
            CHECK(defaults_equal(d_uncapped, d_muse));
            CudaTierDefaults d_capped = d_muse;
            reconcile_muse_nvfp4_weight_cache_cap(d_capped, 31000 * kMiB);
            CHECK(!d_capped.muse_nvfp4_weight_cache);
            CudaTierDefaults d_expect = d_muse;
            d_expect.muse_nvfp4_weight_cache = false;
            CHECK(defaults_equal(d_capped, d_expect));
            CHECK(count_active_cuda_tier_features(d_capped) == 66);
        }
        // STRATA_CUDA_AUTOTUNE=0 rolls back ALL sm120-96g-linux Muse gearbox fields atomically.
        CHECK(defaults_equal(cuda_tier_defaults(topo96, ctx, false), baseline));

        // Free VRAM boundaries: > 512 MiB (df2_gpu_embed), > 4 GiB (nvfp4_keep_scratch & muse_df2_gpu_ring),
        // > 8 GiB (muse_prompt_batch).
        CudaTierContext ctx_512 = ctx;
        ctx_512.free_vram_bytes = 512 * kMiB;
        CHECK(!cuda_tier_defaults(topo96, ctx_512, true).df2_gpu_embed);
        ctx_512.free_vram_bytes = 512 * kMiB + 1;
        CHECK(cuda_tier_defaults(topo96, ctx_512, true).df2_gpu_embed);

        CudaTierContext ctx_4g = ctx;
        ctx_4g.free_vram_bytes = 4 * kGiB;
        const CudaTierDefaults d_at_4g = cuda_tier_defaults(topo96, ctx_4g, true);
        CHECK(!d_at_4g.nvfp4_keep_scratch);
        CHECK(!d_at_4g.muse_df2_gpu_ring);
        CHECK(d_at_4g.muse_prompt_batch == 0);
        CHECK(d_at_4g.df2_ctx_cublas);
        ctx_4g.free_vram_bytes = 4 * kGiB + 1;
        const CudaTierDefaults d_over_4g = cuda_tier_defaults(topo96, ctx_4g, true);
        CHECK(d_over_4g.nvfp4_keep_scratch);
        CHECK(d_over_4g.muse_df2_gpu_ring);
        CHECK(d_over_4g.muse_prompt_batch == 0);
        CHECK(d_over_4g.df2_ctx_cublas);

        CudaTierContext ctx_8g = ctx;
        ctx_8g.free_vram_bytes = 8 * kGiB;
        const CudaTierDefaults d_at_8g = cuda_tier_defaults(topo96, ctx_8g, true);
        CHECK(d_at_8g.muse_prompt_batch == 0);
        CHECK(d_at_8g.nvfp4_min_rows == 128);
        CHECK(d_at_8g.dense_solo_full_piece);
        ctx_8g.free_vram_bytes = 8 * kGiB + 1;
        const CudaTierDefaults d_over_8g = cuda_tier_defaults(topo96, ctx_8g, true);
        CHECK(d_over_8g.muse_prompt_batch == 4096);
        CHECK(d_over_8g.nvfp4_min_rows == 128);
        CHECK(d_over_8g.dense_solo_full_piece);

        // Precision switch logging: includes nvfp4_prefill, excludes Mode 1 flash128_v2 (lossless).
        const std::string prec_on = format_cuda_tier_precision_switches(d_muse, empty_env);
        CHECK(prec_on.find("nvfp4_prefill") != std::string::npos);
        CHECK(prec_on.find("flash128_v2_fp8") == std::string::npos);
        // Synthetic flash128_v2_mode=2 reports flash128_v2_fp8; nvfp4_prefill_mode=0 omits nvfp4_prefill.
        CudaTierDefaults d_fp8 = d_muse;
        d_fp8.flash128_v2_mode = 2;
        d_fp8.nvfp4_prefill_mode = 0;
        const std::string prec_fp8 = format_cuda_tier_precision_switches(d_fp8, empty_env);
        CHECK(prec_fp8.find("flash128_v2_fp8") != std::string::npos);
        CHECK(prec_fp8.find("nvfp4_prefill") == std::string::npos);

        // Early defaults on sm120-96g-linux for Muse: activate muse_kv_cow, nvfp4_prefill_mode=1,
        // nvfp4_min_rows=128, muse_prompt_batch=4096, df2_b16_fast, draft_screen, muse_wide_fast, and
        // wide_fast_n32 (needed before fill_expert_cache()/alloc() and for early-vs-settled DFlash2 graph
        // capture parity).
        const CudaTierDefaults de_muse = cuda_tier_defaults_early(
            topo96, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
            /*allow_early_mtp_q8=*/false, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/true,
            /*kv_nvfp4=*/false, /*dump=*/false);
        CHECK(de_muse.muse_kv_cow);
        CHECK(!de_muse.muse_fattn_mxf4qk);
        CHECK(de_muse.muse_nvfp4_d128);
        CHECK(!de_muse.muse_fdec_wave_k64);
        CHECK(de_muse.nvfp4_prefill_mode == 1);
        CHECK(de_muse.nvfp4_min_rows == 128);
        CHECK(de_muse.default_prompt_batch == 4096);
        CHECK(de_muse.muse_prompt_batch == 4096);
        CHECK(de_muse.df2_b16_fast);
        CHECK(de_muse.draft_screen);
        CHECK(de_muse.muse_wide_fast);
        CHECK(de_muse.wide_fast_n32);
        CHECK(!de_muse.dense_solo_full_piece);
        CHECK(de_muse.muse_nvfp4_dense);
        CHECK(de_muse.cuda_muse_batch_df2);
        CHECK(de_muse.cuda_muse_batch_df2_nvfp4_only);
        CHECK(de_muse.cuda_muse_batch_df2_max_c == 8);
        CHECK(de_muse.cuda_muse_batch_df2_max_r == 64);
        CHECK(!de_muse.muse_nvfp4_weight_cache);
        CHECK(!de_muse.cuda_bf16_tc_r128);
        CHECK(!de_muse.nvfp4_no_streamk);
        CHECK(de_muse.nvfp4_gu_tile_n == 0);
        CHECK(!de_muse.wide_fast_n64_gt32);
        CHECK(!de_muse.cuda_uma_drop);
        CHECK(!de_muse.nvfp4_keep_scratch);
        CHECK(!de_muse.muse_df2_gpu_ring);
        CHECK(!de_muse.df2_ctx_cublas);
        CHECK(!de_muse.muse_dcut_low_slope);
        CHECK(!de_muse.bco_cold_prefix_split);
        CHECK(!de_muse.muse_q8_decode_v2);
        CHECK(!de_muse.muse_cascade_attn);
        CHECK(!de_muse.muse_cascade_wave_align);
        CHECK(!de_muse.muse_pack_prefill);
        CHECK(!de_muse.fast_head_norm_rope);
        CHECK(!de_muse.df2_gpu_embed);
        CHECK(de_muse.flash128_v2_mode == 0);
        CHECK(!de_muse.cuda_moe_nvfp4);
        CHECK(count_active_cuda_tier_features(de_muse) == 19);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo96, false, false, false, false, false, true, false, false),
                             baseline));

        // Early defaults with kv_nvfp4=true enable muse_nvfp4_d128, muse_kv_cow, nvfp4_min_rows=128, and
        // muse_prompt_batch=4096 under 0-env, and fail closed on muse_kv_cow when env_val==0 or override==0.
        const CudaTierDefaults de_muse_nv4 = cuda_tier_defaults_early(
            topo96, false, false, true, false, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/true,
            /*kv_nvfp4=*/true, /*dump=*/false, /*muse_nvfp4_d128_override=*/-1, /*muse_nvfp4_d128_env=*/-1);
        CHECK(de_muse_nv4.muse_nvfp4_d128);
        CHECK(de_muse_nv4.muse_kv_cow);
        CHECK(!de_muse_nv4.muse_fattn_mxf4qk);
        CHECK(!de_muse_nv4.muse_fdec_wave_k64);
        CHECK(de_muse_nv4.nvfp4_prefill_mode == 1);
        CHECK(de_muse_nv4.nvfp4_min_rows == 128);
        CHECK(de_muse_nv4.muse_prompt_batch == 4096);
        CHECK(de_muse_nv4.df2_b16_fast);
        CHECK(de_muse_nv4.draft_screen);
        CHECK(de_muse_nv4.muse_wide_fast);
        CHECK(de_muse_nv4.wide_fast_n32);
        CHECK(!de_muse_nv4.dense_solo_full_piece);
        CHECK(de_muse_nv4.flash128_v2_mode == 0);
        CHECK(de_muse_nv4.muse_nvfp4_dense);
        CHECK(de_muse_nv4.cuda_muse_batch_df2);
        CHECK(de_muse_nv4.cuda_muse_batch_df2_nvfp4_only);
        CHECK(de_muse_nv4.cuda_muse_batch_df2_max_c == 8);
        CHECK(de_muse_nv4.cuda_muse_batch_df2_max_r == 64);
        CHECK(!de_muse_nv4.muse_nvfp4_weight_cache);
        CHECK(!de_muse_nv4.nvfp4_no_streamk);
        CHECK(de_muse_nv4.nvfp4_gu_tile_n == 0);
        CHECK(!de_muse_nv4.wide_fast_n64_gt32);
        CHECK(!de_muse_nv4.cuda_uma_drop);
        CHECK(count_active_cuda_tier_features(de_muse_nv4) == 19);

        const CudaTierDefaults de_muse_nv4_off = cuda_tier_defaults_early(
            topo96, false, false, true, false, false, /*is_muse_glimmer=*/true, /*kv_nvfp4=*/true,
            /*dump=*/false, /*muse_nvfp4_d128_override=*/-1, /*muse_nvfp4_d128_env=*/0);
        CHECK(de_muse_nv4_off.muse_nvfp4_d128);
        CHECK(!de_muse_nv4_off.muse_kv_cow);
        CHECK(!de_muse_nv4_off.muse_fattn_mxf4qk);
        CHECK(!de_muse_nv4_off.muse_fdec_wave_k64);
        CHECK(de_muse_nv4_off.nvfp4_min_rows == 128);
        CHECK(de_muse_nv4_off.muse_prompt_batch == 4096);

        const CudaTierDefaults de_muse_nv4_ov0 = cuda_tier_defaults_early(
            topo96, false, false, true, false, false, /*is_muse_glimmer=*/true, /*kv_nvfp4=*/true,
            /*dump=*/false, 0, 1);
        CHECK(!de_muse_nv4_ov0.muse_kv_cow);
        CHECK(!de_muse_nv4_ov0.muse_fattn_mxf4qk);
        CHECK(!de_muse_nv4_ov0.muse_fdec_wave_k64);

        const CudaTierDefaults de_muse_nv4_ov1 = cuda_tier_defaults_early(
            topo96, false, false, true, false, false, /*is_muse_glimmer=*/true, /*kv_nvfp4=*/true,
            /*dump=*/false, 1, 0);
        CHECK(de_muse_nv4_ov1.muse_kv_cow);
        CHECK(!de_muse_nv4_ov1.muse_fattn_mxf4qk);
        CHECK(!de_muse_nv4_ov1.muse_fdec_wave_k64);

        // Early defaults with dump=true keep all Muse early fields OFF/0.
        const CudaTierDefaults de_muse_dump = cuda_tier_defaults_early(
            topo96, false, false, true, false, false, /*is_muse_glimmer=*/true, /*kv_nvfp4=*/false, /*dump=*/true);
        assert_all_muse_fields_off(de_muse_dump);
        CHECK(!de_muse_dump.wide_fast_n32);
        CHECK(de_muse_dump.default_prompt_batch == 0);
    }

    // 3. sm120-96g-linux + is_muse_glimmer=true + kv_nvfp4=true:
    //    - flash128_v2_mode stays 1 (SWA Q8_0 layers always benefit from v7a_q8 even under --kv nvfp4)
    //    - muse_kv_cow & muse_cascade_attn follow effective muse_nvfp4_d128 (ON at 0-env, fail-closed at =0).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = true;
        ctx.dump = false;

        const CudaTierDefaults d_nv4 = cuda_tier_defaults(topo96, ctx, true, /*low_ram_opt_in=*/false, -1, -1);
        CHECK(d_nv4.muse_nvfp4_d128);
        CHECK(d_nv4.muse_kv_cow);
        CHECK(d_nv4.muse_fattn_mxf4qk);
        CHECK(d_nv4.muse_cascade_attn);
        CHECK(d_nv4.muse_fdec_wave_k64);
        CHECK(d_nv4.flash128_v2_mode == 1);
        CHECK(d_nv4.muse_pack_prefill);
        CHECK(d_nv4.muse_wide_fast);
        CHECK(d_nv4.fast_head_norm_rope);
        CHECK(d_nv4.df2_b16_fast);
        CHECK(d_nv4.draft_screen);
        CHECK(d_nv4.df2_gpu_embed);
        CHECK(d_nv4.nvfp4_keep_scratch);
        CHECK(d_nv4.muse_df2_gpu_ring);
        CHECK(d_nv4.df2_ctx_cublas);
        CHECK(d_nv4.muse_dcut_low_slope);
        CHECK(d_nv4.bco_cold_prefix_split);
        CHECK(d_nv4.muse_q8_decode_v2);
        CHECK(d_nv4.nvfp4_prefill_mode == 1);
        CHECK(d_nv4.nvfp4_min_rows == 128);
        CHECK(d_nv4.muse_prompt_batch == 4096);
        CHECK(d_nv4.dense_solo_full_piece);
        CHECK(d_nv4.muse_nvfp4_dense);
        CHECK(d_nv4.cuda_muse_batch_df2);
        CHECK(d_nv4.cuda_muse_batch_df2_nvfp4_only);
        CHECK(d_nv4.cuda_muse_batch_df2_max_c == 8);
        CHECK(d_nv4.cuda_muse_batch_df2_max_r == 64);
        CHECK(d_nv4.muse_nvfp4_weight_cache);
        CHECK(!d_nv4.solo_leviathan_dcut);
        CHECK(!d_nv4.nvfp4_no_streamk);
        CHECK(d_nv4.nvfp4_gu_tile_n == 0);
        CHECK(!d_nv4.wide_fast_n64_gt32);
        CHECK(!d_nv4.cuda_uma_drop);
        CHECK(count_active_cuda_tier_features(d_nv4) == 67);

        const CudaTierDefaults d_nv4_off = cuda_tier_defaults(topo96, ctx, true, false, -1, 0);
        CHECK(d_nv4_off.muse_nvfp4_d128);
        CHECK(!d_nv4_off.muse_kv_cow);
        CHECK(!d_nv4_off.muse_fattn_mxf4qk);
        CHECK(!d_nv4_off.muse_cascade_attn);
        CHECK(!d_nv4_off.muse_fdec_wave_k64);
        CHECK(d_nv4_off.flash128_v2_mode == 1);

        const CudaTierDefaults d_nv4_ov1 =
            cuda_tier_defaults(topo96, ctx, true, false, /*muse_nvfp4_d128_override=*/1, /*muse_nvfp4_d128_env=*/0);
        CHECK(d_nv4_ov1.muse_kv_cow);
        CHECK(d_nv4_ov1.muse_fattn_mxf4qk);
        CHECK(d_nv4_ov1.muse_cascade_attn);
        CHECK(d_nv4_ov1.muse_fdec_wave_k64);
        CHECK(d_nv4_ov1.flash128_v2_mode == 1);

        const CudaTierDefaults d_nv4_ov0 =
            cuda_tier_defaults(topo96, ctx, true, false, /*muse_nvfp4_d128_override=*/0, /*muse_nvfp4_d128_env=*/1);
        CHECK(!d_nv4_ov0.muse_kv_cow);
        CHECK(!d_nv4_ov0.muse_fattn_mxf4qk);
        CHECK(!d_nv4_ov0.muse_cascade_attn);
        CHECK(!d_nv4_ov0.muse_fdec_wave_k64);
        CHECK(d_nv4_ov0.flash128_v2_mode == 1);

        CHECK(defaults_equal(cuda_tier_defaults(topo96, ctx, false, false, -1, 1), baseline));
    }

    // 4. sm120-96g-linux + is_muse_glimmer=true + dump=true -> all Muse fields OFF/0.
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        ctx.is_muse_glimmer = true;
        ctx.dump = true;
        assert_all_muse_fields_off(cuda_tier_defaults(topo96, ctx, true));
    }

    // 5. sm120-96g-linux + is_muse_glimmer=true + autotune=false -> 100% baseline rollback.
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        ctx.is_muse_glimmer = true;
        CHECK(defaults_equal(cuda_tier_defaults(topo96, ctx, false), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo96, false, false, false, false, false, true, false, false),
                             baseline));
    }

    // 6. Zero extrapolation: all unmeasured tiers keep all Muse fields OFF/0 even when is_muse_glimmer=true.
    {
        auto check_unmeasured = [&](const CudaHwTopo& topo, bool all_cached, bool split) {
            CudaTierContext ctx{};
            ctx.all_cached = all_cached;
            ctx.split = split;
            ctx.free_vram_bytes = 20 * kGiB;
            ctx.is_muse_glimmer = true;
            assert_all_muse_fields_off(cuda_tier_defaults(topo, ctx, true));
            assert_all_muse_fields_off(cuda_tier_defaults_early(topo, split, !all_cached, true, false, false,
                                                                /*is_muse_glimmer=*/true, false, false));
        };

        check_unmeasured(make_sm89_24g_linux_topo(), false, false);
        check_unmeasured(make_win8g_topo(), false, false);
        check_unmeasured(make_win8g_topo(), true, false);
        check_unmeasured(make_sm121_gb10_topo(64 * kGiB, 64 * kGiB), true, false);
        {
            CudaHwTopo gb10_win = make_sm121_gb10_topo();
            gb10_win.is_windows = true;
            gb10_win.is_wddm = true;
            check_unmeasured(gb10_win, true, false);
        }
        check_unmeasured(make_sm121_gb10_topo(), true, true);
        check_unmeasured(make_sm121_gb10_topo(), false, false);
        {
            CudaHwTopo sm122 = make_sm121_gb10_topo();
            sm122.sm_minor = 2;
            check_unmeasured(sm122, true, false);
        }
        check_unmeasured(topo96, true, true);
        check_unmeasured(topo96, false, false);
        check_unmeasured(make_linux96g_topo(32 * kGiB), true, false);
        // Active non-sm120-96g Muse tiers (sm121, sm89, wddm) must keep muse_nvfp4_weight_cache strictly OFF.
        {
            CudaTierContext ctx_m{};
            ctx_m.all_cached = true;
            ctx_m.free_vram_bytes = 20 * kGiB;
            ctx_m.is_muse_glimmer = true;
            CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_m, true).muse_nvfp4_weight_cache);
            CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_m, true).muse_nvfp4_weight_cache);
            CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_m, true).muse_nvfp4_weight_cache);
            CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_m, true).muse_nvfp4_weight_cache);
        }
    }

    // 7. set_active_cuda_tier_defaults() / active_cuda_tier_defaults() round-trip + header-inline draft_head_screen_enabled().
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 20 * kGiB;
        ctx.is_muse_glimmer = true;
        CudaTierDefaults d1 = cuda_tier_defaults(topo96, ctx, true);
        set_active_cuda_tier_defaults(d1);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d1));

        CudaTierDefaults d2 = d1;
        d2.flash128_v2_mode = 2;
        d2.nvfp4_prefill_mode = 2;
        set_active_cuda_tier_defaults(d2);
        const CudaTierDefaults got2 = active_cuda_tier_defaults();
        CHECK(defaults_equal(got2, d2));
        CHECK(got2.flash128_v2_mode == 2 && got2.nvfp4_prefill_mode == 2);

#if TEST_CUDA_POLICY_ACTIVE
        set_draft_head_screen_for_test(-1);
        if (!std::getenv("STRATA_POLY_DRAFT_SCREEN")) {
            CHECK(draft_head_screen_enabled());
        }
        set_draft_head_screen_for_test(0);
        CHECK(!draft_head_screen_enabled());
        set_draft_head_screen_for_test(-1);
        reset_active_cuda_tier_defaults();
        if (!std::getenv("STRATA_POLY_DRAFT_SCREEN")) {
            CHECK(!draft_head_screen_enabled());
        }
        set_draft_head_screen_for_test(1);
        CHECK(draft_head_screen_enabled());
        set_draft_head_screen_for_test(-1);
#else
        reset_active_cuda_tier_defaults();
#endif
        CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
    }

#if !defined(_WIN32)
    // 8. Gate 1 startup log: log_cuda_hw_topo() reports nvfp4_prefill for Muse on sm120-96g-linux,
    //    and stays unchanged (no nvfp4_prefill) for non-Muse.
    {
        auto capture_stderr = [](auto&& fn) -> std::string {
            std::fflush(stderr);
            int fds[2] = {-1, -1};
            if (pipe(fds) != 0) return {};
            const int saved = dup(STDERR_FILENO);
            if (saved < 0) {
                close(fds[0]);
                close(fds[1]);
                return {};
            }
            dup2(fds[1], STDERR_FILENO);
            close(fds[1]);
            fn();
            std::fflush(stderr);
            dup2(saved, STDERR_FILENO);
            close(saved);
            std::string out;
            char buf[512];
            for (;;) {
                const ssize_t n = read(fds[0], buf, sizeof(buf));
                if (n <= 0) break;
                out.append(buf, static_cast<size_t>(n));
            }
            close(fds[0]);
            return out;
        };

        set_cuda_hw_topo_override_for_test(&topo96);
        set_cuda_autotune_override_for_test(1);
        ScopedEnv g_qsa_sv2("STRATA_QSA_SELECT_V2");
        test_set_env("STRATA_QSA_SELECT_V2", nullptr);

        CudaTierContext ctx_muse{};
        ctx_muse.all_cached = true;
        ctx_muse.free_vram_bytes = 20 * kGiB;
        ctx_muse.is_muse_glimmer = true;
        const std::string s_muse = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_muse); });
        CHECK(s_muse.find("nvfp4_prefill") != std::string::npos);
        CHECK(s_muse.find("qsa_bscores_f16acc") == std::string::npos);
        CHECK(s_muse.find("qsa_score_bf16") == std::string::npos);

        CudaTierContext ctx_non_muse = ctx_muse;
        ctx_non_muse.is_muse_glimmer = false;
        const std::string s_non = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_non_muse); });
        CHECK(s_non.find("nvfp4_prefill") == std::string::npos);
        CHECK(s_non.find("qsa_bscores_f16acc") != std::string::npos);
        CHECK(s_non.find("qsa_score_bf16") != std::string::npos);

        set_cuda_hw_topo_override_for_test(nullptr);
        set_cuda_autotune_override_for_test(-1);
    }
#endif
}

void test_muse_glimmer_sm89_24g_tier_graduation() {
    const CudaTierDefaults baseline{};
    const CudaHwTopo topo89 = make_sm89_24g_linux_topo();

    auto assert_all_muse_fields_off = [](const CudaTierDefaults& d) {
        CHECK(!d.muse_kv_cow);
        CHECK(!d.muse_fattn_mxf4qk);
        CHECK(!d.muse_cascade_attn);
        CHECK(!d.muse_cascade_wave_align);
        CHECK(!d.muse_pack_prefill);
        CHECK(!d.muse_wide_fast);
        CHECK(!d.fast_head_norm_rope);
        CHECK(!d.df2_b16_fast);
        CHECK(!d.df2_ctx_batch_tc);
        CHECK(!d.draft_screen);
        CHECK(!d.df2_gpu_embed);
        CHECK(!d.muse_nvfp4_d128);
        CHECK(!d.muse_fdec_wave_k64);
        CHECK(!d.muse_q8_decode_v2);
        CHECK(!d.dense_solo_full_piece);
        CHECK(!d.cuda_muse_batch_df2);
        CHECK(!d.cuda_muse_co_df2_fair_share);
        CHECK(!d.muse_nvfp4_dense);
        CHECK(!d.muse_nvfp4_weight_cache);
        CHECK(d.muse_prompt_batch == 0);
        CHECK(d.flash128_v2_mode == 0);
        CHECK(d.nvfp4_prefill_mode == 0);
        CHECK(d.q8_prefill_grp == 0);
    };

    auto assert_sm89_killed_fields_off = [](const CudaTierDefaults& d, bool allow_shared_hn_scratch = false) {
        CHECK(!d.df2_ctx_cublas);
        CHECK(!d.muse_df2_gpu_ring);
        CHECK(d.nvfp4_prefill_mode == 0);
        CHECK(!d.nvfp4_keep_scratch);
        CHECK(d.nvfp4_min_rows == 0);
        CHECK(!d.nvfp4_no_streamk);
        CHECK(d.nvfp4_gu_tile_n == 0);
        CHECK(!d.wide_fast_n64);
        CHECK(!d.wide_fast_n64_gt32);
        CHECK(!d.muse_dcut_low_slope);
        CHECK(!d.cuda_uma_drop);
        CHECK(!d.muse_nvfp4_dense);
        CHECK(!d.cuda_muse_batch_df2_nvfp4_only);
        CHECK(!d.muse_nvfp4_weight_cache);
        CHECK(d.cuda_muse_batch_df2_max_c == 0);
        CHECK(d.cuda_muse_batch_df2_max_r == 0);
        CHECK(!d.cuda_moe_nvfp4);
        CHECK(!d.cuda_moe_nvfp4_fused_aux);
        CHECK(!d.pack_head_batch);
        CHECK(!d.bco_fuse_first_step);
        CHECK(!d.coalesce_wave_stabilize_auto);
        if (!allow_shared_hn_scratch) CHECK(!d.shared_hn_scratch);
        CHECK(!d.cuda_q80_wide_tc);
        CHECK(!d.cuda_gdn_ro_wide);
        CHECK(!d.cuda_draft_chain_graph);
        CHECK(!d.cuda_batch_mtp_wide);
        CHECK(d.cuda_batch_mtp_k_mode == 0);
        CHECK(d.cuda_step_rmax == 64);
    };

    auto lookup_from = [](const std::vector<std::pair<const char*, const char*>>& kvs) {
        return [kvs](const char* name) noexcept -> const char* {
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.first, name) == 0) return kv.second;
            }
            return nullptr;
        };
    };
    const auto empty_env = lookup_from({});

    // 1. sm89-24g-linux-resident non-Muse Qwen4 (44 features, zero Muse fields).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 6 * kGiB;
        ctx.batch = 1;
        ctx.is_muse_glimmer = false;
        const CudaTierDefaults d_qwen = cuda_tier_defaults(topo89, ctx, true);
        assert_all_muse_fields_off(d_qwen);
        assert_sm89_killed_fields_off(d_qwen, /*allow_shared_hn_scratch=*/true);
        CHECK(d_qwen.bco_cold_prefix_split);
        CHECK(d_qwen.nvfp4_gpu_group && d_qwen.nvfp4_down_scatter && d_qwen.nvfp4_swiglu_fuse);
        CHECK(d_qwen.cuda_window_full_graph && d_qwen.cuda_shexp_side_overlap && d_qwen.shared_hn_scratch &&
              d_qwen.coalesce_shared_prefix_bco_auto && !d_qwen.cuda_gdn_mid_chain);
        CHECK(d_qwen.prefill_q8_fuse && d_qwen.prefill_bf16_act && d_qwen.gr_norm_q8_fused &&
              d_qwen.gr_q8_down_inject_pair && d_qwen.default_solo_prompt_batch == 2048);
        CHECK(d_qwen.wide_mmvq_cg_smemx);
        CHECK(d_qwen.cuda_q8_ldsm_pipe);
        CHECK(d_qwen.qsa_pair_q8 && d_qwen.qsa_pair_nvfp4 && d_qwen.cuda_qsa_topk_v2 &&
              d_qwen.cuda_qsa_decoupled_prefill && d_qwen.cuda_qsa_score_l2_cap_mib == 56 &&
              d_qwen.cuda_qsa_pair_q8_f16pv && d_qwen.cuda_qsa_pair_nvfp4_f16pv &&
              d_qwen.cuda_qsa_bscores_f16acc && d_qwen.cuda_qsa_score_bf16 && d_qwen.cuda_qwen4_lazy_preload);
        CHECK(d_qwen.cuda_gr_up_mbarrier_overlap);
        CHECK(count_active_cuda_tier_features(d_qwen) == 51);
        const CudaTierDefaults de_qwen = cuda_tier_defaults_early(
            topo89, false, false, true, false, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/false);
        assert_all_muse_fields_off(de_qwen);
        assert_sm89_killed_fields_off(de_qwen, /*allow_shared_hn_scratch=*/true);
        CHECK(de_qwen.vmm_big_pool && de_qwen.dense_tc_skip_output_note && de_qwen.cuda_kv_cow &&
              de_qwen.shared_hn_scratch && de_qwen.prefill_q8_fuse && de_qwen.prefill_bf16_act &&
              de_qwen.gr_norm_q8_fused && de_qwen.gr_q8_down_inject_pair && de_qwen.default_solo_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_qwen) == 8);
    }

    // 2. sm89-24g-linux-resident Muse q8_0 (kv_nvfp4=false, solo batch<=1, >3.5 GiB free VRAM).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.split = false;
        ctx.dump = false;
        ctx.kv_nvfp4 = false;
        ctx.is_muse_glimmer = true;
        ctx.batch = 1;
        ctx.free_vram_bytes = 4 * kGiB;

        const CudaTierDefaults d = cuda_tier_defaults(topo89, ctx, true);
        CHECK(d.dense_q8_requant);
        CHECK(d.muse_nvfp4_d128);
        CHECK(d.muse_kv_cow);
        CHECK(d.muse_cascade_attn);
        CHECK(d.muse_pack_prefill);
        CHECK(d.muse_wide_fast);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.cuda_q8_ldsm_pipe);
        CHECK(d.fast_head_norm_rope);
        CHECK(d.df2_b16_fast);
        CHECK(d.df2_ctx_batch_tc);
        CHECK(d.draft_screen);
        CHECK(d.df2_gpu_embed);
        CHECK(d.flash128_v2_mode == 1);  // lossless mode 1 only, never FP8 mode 2
        CHECK(d.muse_q8_decode_v2);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.dense_solo_full_piece);
        CHECK(d.cuda_muse_batch_df2);
        CHECK(d.cuda_muse_co_df2_fair_share);
        CHECK(d.muse_prompt_batch == 2048);
        CHECK(d.q8_prefill_grp == 256);
        // Non-Muse Ada NVFP4/decode/Track-C/QSA-F16PV flags MUST stay strictly OFF on Muse-Glimmer!
        CHECK(!d.nvfp4_gpu_group && !d.nvfp4_down_scatter && !d.nvfp4_swiglu_fuse);
        CHECK(!d.cuda_window_full_graph && !d.cuda_shexp_side_overlap && !d.cuda_gdn_mid_chain);
        CHECK(!d.prefill_q8_fuse && !d.prefill_bf16_act && !d.gr_norm_q8_fused && !d.gr_q8_down_inject_pair &&
              d.default_solo_prompt_batch == 0);
        CHECK(!d.qsa_pair_q8 && !d.qsa_pair_nvfp4 && !d.cuda_qsa_topk_v2 && !d.cuda_qsa_decoupled_prefill &&
              d.cuda_qsa_score_l2_cap_mib == 0 && !d.cuda_qsa_pair_q8_f16pv && !d.cuda_qsa_pair_nvfp4_f16pv &&
              !d.cuda_qsa_bscores_f16acc && !d.cuda_qsa_score_bf16 && !d.cuda_qwen4_lazy_preload);
        assert_sm89_killed_fields_off(d);
        const std::string prec = format_cuda_tier_precision_switches(d, empty_env);
        CHECK(prec.find("q8_prefill_grp=256") != std::string::npos);
        CHECK(prec.find("nvfp4_prefill") == std::string::npos);
        CHECK(prec.find("flash128_v2_fp8") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "32"}}))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "0"}}))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "128"}}))
                  .find("q8_prefill_grp=128") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}}))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_Q8_TC", "0"}}))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}}))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(cuda_tier_defaults(topo89, ctx, false), empty_env).empty());

        // 24 GiB VRAM guardrail for df2_gpu_embed: solo (batch<=1) && free_vram > 3584 MiB.
        CudaTierContext ctx_b0 = ctx;
        ctx_b0.batch = 0;
        CHECK(cuda_tier_defaults(topo89, ctx_b0, true).df2_gpu_embed);
        CudaTierContext ctx_b4 = ctx;
        ctx_b4.batch = 4;
        ctx_b4.free_vram_bytes = 10 * kGiB;
        CHECK(!cuda_tier_defaults(topo89, ctx_b4, true).df2_gpu_embed);
        CudaTierContext ctx_b2 = ctx;
        ctx_b2.batch = 2;
        CHECK(!cuda_tier_defaults(topo89, ctx_b2, true).df2_gpu_embed);
        CudaTierContext ctx_exact_edge = ctx;
        ctx_exact_edge.free_vram_bytes = 3584 * kMiB;
        CHECK(!cuda_tier_defaults(topo89, ctx_exact_edge, true).df2_gpu_embed);
        ctx_exact_edge.free_vram_bytes = 3584 * kMiB + 1;
        CHECK(cuda_tier_defaults(topo89, ctx_exact_edge, true).df2_gpu_embed);

        // 24 GiB VRAM guardrail for muse_prompt_batch: > 2 GiB free -> 2048, <= 2 GiB free -> 0.
        CudaTierContext ctx_pb = ctx;
        ctx_pb.free_vram_bytes = 2 * kGiB;
        CHECK(cuda_tier_defaults(topo89, ctx_pb, true).muse_prompt_batch == 0);
        ctx_pb.free_vram_bytes = 2 * kGiB + 1;
        CHECK(cuda_tier_defaults(topo89, ctx_pb, true).muse_prompt_batch == 2048);

        // 24 GiB batch guardrails (settled + early).
        for (int b : {0, 1, 4, 5, 8, 9, 16}) {
            CudaTierContext ctx_b = ctx;
            ctx_b.batch = b;
            ctx_b.free_vram_bytes = 4 * kGiB;
            const CudaTierDefaults db = cuda_tier_defaults(topo89, ctx_b, true);
            CHECK(db.muse_prompt_batch == (b <= 4 ? 2048 : 0));
            CHECK(db.cuda_muse_batch_df2 == (b <= 8));
            CHECK(db.cuda_muse_co_df2_fair_share);
            CHECK(db.flash128_v2_mode == 1);
            CHECK(db.muse_q8_decode_v2);
            CHECK(db.bco_cold_prefix_split);
            CHECK(db.dense_solo_full_piece);
            CHECK(db.df2_ctx_batch_tc);
            assert_sm89_killed_fields_off(db);

            const CudaTierDefaults deb = cuda_tier_defaults_early(
                topo89, false, false, true, false, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/true,
                /*kv_nvfp4=*/false, /*dump=*/false, -1, -1, b);
            CHECK(deb.muse_prompt_batch == (b <= 4 ? 2048 : 0));
            CHECK(deb.cuda_muse_batch_df2 == (b <= 8));
            CHECK(!deb.cuda_muse_co_df2_fair_share);
            CHECK(deb.df2_ctx_batch_tc);
            assert_sm89_killed_fields_off(deb);
        }

        // Post-weight/post-drafter pre-alloc headroom floors for runtime prompt_batch promotion.
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(0) == 0);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(-1) == 0);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(1024) == 0);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(1025) == 3 * kGiB);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(2048) == 3 * kGiB);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(4095) == 3 * kGiB);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(4096) == 8 * kGiB);
        CHECK(muse_prompt_batch_prealloc_min_free_bytes(8192) == 8 * kGiB);

        // Early defaults on sm89-24g-linux resident Muse q8_0.
        const CudaTierDefaults de = cuda_tier_defaults_early(
            topo89, false, false, true, false, false, /*is_muse_glimmer=*/true, /*kv_nvfp4=*/false, /*dump=*/false);
        CHECK(de.vmm_big_pool);
        CHECK(de.dense_tc_skip_output_note);
        CHECK(de.muse_nvfp4_d128);
        CHECK(de.muse_kv_cow);
        CHECK(de.df2_b16_fast);
        CHECK(de.df2_ctx_batch_tc);
        CHECK(de.draft_screen);
        CHECK(de.muse_wide_fast);
        CHECK(de.wide_fast_n32);
        CHECK(de.wide_mmvq_cg_smemx);
        CHECK(!de.cuda_q8_ldsm_pipe);
        CHECK(de.muse_prompt_batch == 2048);
        CHECK(de.cuda_muse_batch_df2);
        CHECK(!de.cuda_muse_co_df2_fair_share);
        CHECK(de.flash128_v2_mode == 0);
        CHECK(de.q8_prefill_grp == 0);
        CHECK(!de.df2_gpu_embed);
        CHECK(!de.prefill_q8_fuse && !de.prefill_bf16_act && !de.gr_norm_q8_fused && !de.gr_q8_down_inject_pair &&
              de.default_solo_prompt_batch == 0);
        assert_sm89_killed_fields_off(de);
    }

    // 3. sm89-24g-linux-resident Muse nvfp4 & nvfp4_d128=0 exclusion (early + settled).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = true;
        ctx.batch = 1;
        ctx.free_vram_bytes = 5 * kGiB;

        const CudaTierDefaults d_nv4 = cuda_tier_defaults(topo89, ctx, true, false, -1, -1);
        CHECK(d_nv4.muse_nvfp4_d128);
        CHECK(d_nv4.muse_kv_cow);
        CHECK(!d_nv4.muse_fattn_mxf4qk);
        CHECK(d_nv4.muse_cascade_attn);
        CHECK(!d_nv4.muse_fdec_wave_k64);
        CHECK(d_nv4.flash128_v2_mode == 1);
        CHECK(d_nv4.muse_q8_decode_v2);
        CHECK(d_nv4.bco_cold_prefix_split);
        CHECK(d_nv4.dense_solo_full_piece);
        CHECK(d_nv4.cuda_muse_batch_df2);
        CHECK(d_nv4.cuda_muse_co_df2_fair_share);
        CHECK(d_nv4.muse_prompt_batch == 2048);
        CHECK(d_nv4.q8_prefill_grp == 256);
        CHECK(d_nv4.df2_gpu_embed);
        assert_sm89_killed_fields_off(d_nv4);

        const CudaTierDefaults d_env0 = cuda_tier_defaults(topo89, ctx, true, false, -1, 0);
        CHECK(d_env0.muse_nvfp4_d128);
        CHECK(!d_env0.muse_kv_cow);
        CHECK(!d_env0.muse_cascade_attn);
        CHECK(d_env0.flash128_v2_mode == 1);

        const CudaTierDefaults d_ov0 = cuda_tier_defaults(topo89, ctx, true, false, 0, 1);
        CHECK(!d_ov0.muse_kv_cow);
        CHECK(!d_ov0.muse_cascade_attn);
        CHECK(d_ov0.flash128_v2_mode == 1);

        const CudaTierDefaults d_ov1 = cuda_tier_defaults(topo89, ctx, true, false, 1, 0);
        CHECK(d_ov1.muse_kv_cow);
        CHECK(d_ov1.muse_cascade_attn);
        CHECK(d_ov1.flash128_v2_mode == 1);

        const CudaTierDefaults de_nv4 =
            cuda_tier_defaults_early(topo89, false, false, true, false, false, true, true, false, -1, -1);
        CHECK(de_nv4.muse_nvfp4_d128 && de_nv4.muse_kv_cow && de_nv4.muse_prompt_batch == 2048 &&
              de_nv4.cuda_muse_batch_df2);
        assert_sm89_killed_fields_off(de_nv4);

        const CudaTierDefaults de_env0 =
            cuda_tier_defaults_early(topo89, false, false, true, false, false, true, true, false, -1, 0);
        CHECK(de_env0.muse_nvfp4_d128 && !de_env0.muse_kv_cow);

        const CudaTierDefaults de_ov0 =
            cuda_tier_defaults_early(topo89, false, false, true, false, false, true, true, false, 0, 1);
        CHECK(!de_ov0.muse_kv_cow);
    }

    // 4. dump=true and AUTOTUNE=0 rollback.
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.is_muse_glimmer = true;
        ctx.batch = 1;
        ctx.free_vram_bytes = 5 * kGiB;

        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        assert_all_muse_fields_off(cuda_tier_defaults(topo89, ctx_dump, true));
        const CudaTierDefaults de_dump =
            cuda_tier_defaults_early(topo89, false, false, true, false, false, true, false, /*dump=*/true);
        assert_all_muse_fields_off(de_dump);
        CHECK(!de_dump.wide_fast_n32);
        CHECK(!de_dump.wide_mmvq_cg_smemx);

        CHECK(defaults_equal(cuda_tier_defaults(topo89, ctx, false), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo89, false, false, false, false, false, true, false, false),
                             baseline));
    }

    // 5. Unmeasured Ada variants & partial/split/Windows stay byte-identical baseline (0 Muse fields).
    {
        auto check_no_muse = [&](const CudaHwTopo& topo, bool all_cached, bool split, bool expect_full_baseline) {
            CudaTierContext ctx{};
            ctx.all_cached = all_cached;
            ctx.split = split;
            ctx.is_muse_glimmer = true;
            ctx.batch = 1;
            ctx.free_vram_bytes = 8 * kGiB;
            const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
            const CudaTierDefaults de =
                cuda_tier_defaults_early(topo, split, !all_cached, true, false, false, true, false, false);
            assert_all_muse_fields_off(d);
            assert_all_muse_fields_off(de);
            if (expect_full_baseline) {
                CHECK(defaults_equal(d, baseline));
                CHECK(defaults_equal(de, baseline));
            }
        };

        check_no_muse(topo89, false, false, false);
        CudaHwTopo l4 = topo89;
        l4.sm_count = 58;
        check_no_muse(l4, true, false, true);
        CudaHwTopo rtx4500 = topo89;
        rtx4500.sm_count = 60;
        check_no_muse(rtx4500, true, false, true);
        check_no_muse(topo89, true, true, true);
        CudaHwTopo win89 = topo89;
        win89.is_windows = true;
        win89.is_wddm = true;
        check_no_muse(win89, true, false, true);
        {
            CudaTierContext ctx_sm120{};
            ctx_sm120.all_cached = true;
            ctx_sm120.is_muse_glimmer = true;
            ctx_sm120.batch = 1;
            ctx_sm120.free_vram_bytes = 20 * kGiB;
            CHECK(cuda_tier_defaults(make_linux96g_topo(), ctx_sm120, true).q8_prefill_grp == 0);
            ctx_sm120.all_cached = false;
            CHECK(cuda_tier_defaults(make_win8g_topo(), ctx_sm120, true).q8_prefill_grp == 0);
        }
    }

    // 6. q8_prefill_grp ActiveCudaTierStore round-trip, count_active, and format_cuda_tier_precision_switches.
    {
        CudaTierDefaults d_only{};
        d_only.q8_prefill_grp = 128;
        CHECK(count_active_cuda_tier_features(d_only) == 1);
        CHECK(format_cuda_tier_precision_switches(d_only, empty_env).empty());

        CudaTierDefaults d128{};
        d128.dense_q8_requant = true;
        d128.q8_prefill_grp = 128;
        CHECK(count_active_cuda_tier_features(d128) == 2);
        set_active_cuda_tier_defaults(d128);
        CHECK(active_cuda_tier_defaults().q8_prefill_grp == 128);
        CHECK(format_cuda_tier_precision_switches(d128, empty_env) == "dense_q8_requant,q8_prefill_grp=128");
        CHECK(format_cuda_tier_precision_switches(d128, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "32"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d128, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "0"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d128, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "256"}})) ==
              "dense_q8_requant,q8_prefill_grp=256");
        CHECK(format_cuda_tier_precision_switches(d128, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})).empty());
        CHECK(format_cuda_tier_precision_switches(d128, lookup_from({{"STRATA_POLY_Q8_TC", "0"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d128, lookup_from({{"STRATA_POLY_DENSE_TC", "0"}})) ==
              "dense_q8_requant");

        CudaTierDefaults d256{};
        d256.dense_q8_requant = true;
        d256.q8_prefill_grp = 256;
        set_active_cuda_tier_defaults(d256);
        CHECK(active_cuda_tier_defaults().q8_prefill_grp == 256);
        CHECK(format_cuda_tier_precision_switches(d256, empty_env) == "dense_q8_requant,q8_prefill_grp=256");
        CHECK(format_cuda_tier_precision_switches(d256, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "128"}})) ==
              "dense_q8_requant,q8_prefill_grp=128");
        CHECK(format_cuda_tier_precision_switches(d256, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "invalid"}})) ==
              "dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d256, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})).empty());
        CHECK(format_cuda_tier_precision_switches(d256, lookup_from({{"STRATA_POLY_Q8_TC", "0"}})) ==
              "dense_q8_requant");

        reset_active_cuda_tier_defaults();
        CHECK(active_cuda_tier_defaults().q8_prefill_grp == 0);
    }
}

void test_muse_glimmer_sm121_gb10_tier_graduation() {
    const CudaTierDefaults baseline{};
    const CudaHwTopo topo121 = make_sm121_gb10_topo();

    auto assert_all_muse_fields_off = [](const CudaTierDefaults& d) {
        CHECK(!d.muse_kv_cow);
        CHECK(!d.muse_fattn_mxf4qk);
        CHECK(!d.muse_cascade_attn);
        CHECK(!d.muse_cascade_wave_align);
        CHECK(!d.muse_pack_prefill);
        CHECK(!d.muse_wide_fast);
        CHECK(!d.fast_head_norm_rope);
        CHECK(!d.df2_b16_fast);
        CHECK(!d.df2_ctx_batch_tc);
        CHECK(!d.draft_screen);
        CHECK(!d.df2_gpu_embed);
        CHECK(!d.muse_nvfp4_d128);
        CHECK(!d.muse_fdec_wave_k64);
        CHECK(!d.nvfp4_keep_scratch);
        CHECK(!d.muse_df2_gpu_ring);
        CHECK(!d.df2_ctx_cublas);
        CHECK(!d.muse_dcut_low_slope);
        CHECK(!d.bco_cold_prefix_split);
        CHECK(!d.muse_q8_decode_v2);
        CHECK(!d.nvfp4_no_streamk);
        CHECK(!d.wide_fast_n64_gt32);
        CHECK(!d.cuda_uma_drop);
        CHECK(!d.dense_solo_full_piece);
        CHECK(!d.cuda_muse_batch_df2);
        CHECK(!d.cuda_muse_co_df2_fair_share);
        CHECK(!d.muse_nvfp4_dense);
        CHECK(!d.muse_nvfp4_weight_cache);
        CHECK(d.flash128_v2_mode == 0);
        CHECK(d.nvfp4_prefill_mode == 0);
        CHECK(d.nvfp4_gu_tile_n == 0);
        CHECK(d.nvfp4_min_rows == 0);
        CHECK(d.muse_prompt_batch == 0);
    };

    auto assert_gb10_redlines_off = [](const CudaTierDefaults& d) {
        CHECK(d.pinned_row_ring_mib == 0);
        CHECK(!d.cuda_copy_seq_batch);
        CHECK(!d.coalesce_warm_unread);
        CHECK(!d.cuda_bf16_tc_decode);
        CHECK(!d.cuda_fuse_sh_gate_wide);
        CHECK(!d.wide_fast_n64);
        CHECK(!d.muse_dcut_low_slope);
        CHECK(!d.mtp_bf16_to_q8);
        CHECK(!d.cuda_kv_cow);
        CHECK(!d.cuda_gr_planes_mma);
        CHECK(!d.q8p_wide_tc);
        CHECK(!d.cuda_bf16_wide_gemv);
        CHECK(!d.cuda_moe_tiled);
        CHECK(!d.cuda_step_r64);
        CHECK(!d.cuda_moe_hybrid_tc);
        CHECK(!d.vmm_big_pool);
        CHECK(!d.idx_pool_fp16);
        CHECK(!d.idx_pool_fp16_tc);
        CHECK(d.win_mirror_default == -1);
        CHECK(d.win_read_ahead_default == -1);
        CHECK(d.draft_cache_boost == 0.0f);
        CHECK(d.nvfp4_fast);
        CHECK(!d.q8_tma_bk64_narrow);
        CHECK(!d.cuda_cpasync_ca);
        CHECK(!d.wide_q6k_cpasync);
        CHECK(!d.cuda_moe_kquant_nt512);
        CHECK(!d.cuda_bmtp_r64);
        CHECK(!d.cuda_bmtp_gdn_ro);
        CHECK(!d.q8_tma_bk64);
        CHECK(!d.q8_ws_tma_bk128);
        CHECK(!d.prefill_q8_fuse);
        CHECK(!d.prefill_bf16_act);
        CHECK(!d.nvfp4_swiglu_fuse);
        CHECK(!d.nvfp4_down_scatter);
        CHECK(!d.nvfp4_scatter_strip);
        CHECK(d.default_prompt_batch == 0);
        CHECK(d.default_solo_prompt_batch == 0);
        CHECK(!d.cuda_muse_batch_df2_nvfp4_only);
        CHECK(d.cuda_muse_batch_df2_max_c == 0);
        CHECK(d.cuda_muse_batch_df2_max_r == 0);
        CHECK(!d.cuda_moe_nvfp4);
        CHECK(!d.cuda_moe_nvfp4_fused_aux);
        CHECK(!d.pack_head_batch);
        CHECK(!d.shared_hn_scratch);
        CHECK(!d.cuda_q80_wide_tc);
        CHECK(!d.cuda_gdn_ro_wide);
        CHECK(!d.cuda_draft_chain_graph);
        CHECK(!d.cuda_batch_mtp_wide);
        CHECK(d.cuda_batch_mtp_k_mode == 0);
        CHECK(d.cuda_step_rmax == 64);
    };

    auto lookup_from = [](const std::vector<std::pair<const char*, const char*>>& kvs) {
        return [kvs](const char* name) noexcept -> const char* {
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.first, name) == 0) return kv.second;
            }
            return nullptr;
        };
    };
    const auto empty_env = lookup_from({});

    // 1. sm121-gb10 + is_muse_glimmer=false -> graduated Qwen4 "sm121-gb10-128g-uma" tier (settled & early).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        ctx.is_muse_glimmer = false;
        ctx.dump = false;
        CHECK(is_cuda_sm121_gb10_128g_uma_hw(topo121));
        CHECK(is_cuda_sm121_gb10_128g_uma_tier(topo121, ctx));
        CHECK(is_cuda_sm121_gb10_128g_uma_early(topo121, false, false, false));
        CHECK(is_cuda_sm121_gb10_128g_uma_early(topo121, false, false));
        CHECK(std::strcmp(cuda_tier_profile_name(topo121, ctx, true), "sm121-gb10-128g-uma") == 0);

        const CudaTierDefaults d_qwen = cuda_tier_defaults(topo121, ctx, true);
        // All 66 graduated NVIDIA GB10 Qwen4 features ON:
        CHECK(d_qwen.cuda_uma_drop);
        CHECK(d_qwen.vmm_big_pool);
        CHECK(d_qwen.cuda_gr_planes_mma);
        CHECK(d_qwen.q8p_wide_tc);
        CHECK(d_qwen.cuda_bf16_wide_gemv);
        CHECK(d_qwen.cuda_moe_tiled);
        CHECK(d_qwen.cuda_indirect_graph);
        CHECK(d_qwen.fast_topp);
        CHECK(d_qwen.lazy_kv_compact);
        CHECK(d_qwen.cuda_canon_wkey);
        CHECK(d_qwen.wide_fast_n32);
        CHECK(!d_qwen.wide_fast_n64);
        CHECK(d_qwen.wide_fast_n64_gt32);
        CHECK(d_qwen.gpu_topk);
        CHECK(d_qwen.bco_warm_resume);
        CHECK(d_qwen.bco_cold_prefix_split);
        CHECK(d_qwen.cuda_draft_graph);
        CHECK(d_qwen.cuda_draft_rows_graph);
        CHECK(d_qwen.cuda_step_r64);
        CHECK(d_qwen.cuda_gpu_embed);
        CHECK(d_qwen.cuda_kv_cow);
        CHECK(d_qwen.mtp_bf16_to_q8);
        CHECK(d_qwen.cuda_moe_hybrid_tc);
        CHECK(d_qwen.cuda_qsa_topk_v2);
        CHECK(d_qwen.cuda_qsa_shared_pfx);
        CHECK(d_qwen.draft_screen);
        CHECK(d_qwen.align_cache_every);
        CHECK(d_qwen.default_prompt_batch == 4096);
        CHECK(d_qwen.default_solo_prompt_batch == 16384);
        CHECK(d_qwen.gr_norm_q8_fused);
        CHECK(d_qwen.cuda_gr_prefill_opt);
        CHECK(d_qwen.qsa_pair_q8);
        CHECK(d_qwen.qsa_pair_nvfp4);
        CHECK(d_qwen.q8_tma_bk64);
        CHECK(d_qwen.q8_tma_bk64_narrow);
        CHECK(d_qwen.prefill_q8_fuse);
        CHECK(d_qwen.prefill_bf16_act);
        CHECK(d_qwen.nvfp4_swiglu_fuse);
        CHECK(d_qwen.nvfp4_down_scatter);
        CHECK(d_qwen.nvfp4_scatter_strip);
        CHECK(d_qwen.cuda_cpasync_ca);
        CHECK(d_qwen.wide_q6k_cpasync);
        CHECK(d_qwen.cuda_moe_kquant_nt512);
        CHECK(d_qwen.cuda_bmtp_r64);
        CHECK(d_qwen.cuda_bmtp_gdn_ro);
        CHECK(d_qwen.coalesce_warm_unread);
        CHECK(d_qwen.pack_head_batch);
        CHECK(d_qwen.bco_fuse_first_step);
        CHECK(!d_qwen.coalesce_wave_stabilize_auto);
        CHECK(format_cuda_info_auto_flags(d_qwen) == " coalesce_warm_unread_auto=1");
        CHECK(d_qwen.shared_hn_scratch);
        CHECK(d_qwen.cuda_q80_wide_tc);
        CHECK(d_qwen.cuda_gdn_ro_wide);
        CHECK(d_qwen.cuda_draft_chain_graph);
        CHECK(d_qwen.cuda_batch_mtp_wide);
        CHECK(d_qwen.cuda_batch_mtp_k_mode == 2);
        CHECK(d_qwen.cuda_step_rmax == 256);
        CHECK(d_qwen.cuda_moe_nvfp4);
        CHECK(d_qwen.cuda_moe_nvfp4_fused_aux);
        CHECK(d_qwen.cuda_moe_kquant_tc);
        CHECK(d_qwen.nvfp4_x2_sm120);
        CHECK(d_qwen.nvfp4_gpu_group);
        CHECK(d_qwen.cuda_qsa_decoupled_prefill);
        CHECK(d_qwen.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(d_qwen.cuda_qsa_pair_q8_f16pv);
        CHECK(d_qwen.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d_qwen.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d_qwen.cuda_qsa_bscores_f16acc);
        CHECK(d_qwen.df2_ctx_batch_tc);
        CHECK(d_qwen.nvfp4_fast);
        CHECK(count_active_cuda_tier_features(d_qwen) == 66);

        // Explicitly OFF regressions / neutrals / no-ops on sm_121a 48-SM UMA:
        CHECK(d_qwen.pinned_row_ring_mib == 0);
        CHECK(!d_qwen.cuda_copy_seq_batch);
        CHECK(!d_qwen.cuda_bf16_tc_decode);
        CHECK(!d_qwen.cuda_bf16_tc_r128);
        CHECK(!d_qwen.cuda_fuse_sh_gate_wide);
        CHECK(!d_qwen.wide_fast_n64);
        CHECK(!d_qwen.wide_mmvq_cg_smemx);
        CHECK(!d_qwen.cuda_window_full_graph);
        CHECK(!d_qwen.cuda_shexp_side_overlap);
        CHECK(!d_qwen.cuda_gdn_mid_chain);
        CHECK(!d_qwen.cuda_qsa_score_bf16);
        CHECK(!d_qwen.cuda_moe_kquant_tc_ext);
        CHECK(!d_qwen.solo_leviathan_dcut);
        CHECK(d_qwen.solo_dcut_min_slope == 0.0);
        CHECK(d_qwen.q8_prefill_grp == 0);
        CHECK(!d_qwen.q8_ws_tma_bk128);
        CHECK(!d_qwen.nvfp4_no_streamk);
        CHECK(d_qwen.nvfp4_min_rows == 0);
        CHECK(!d_qwen.batch_partial_gdn_ro);
        CHECK(!d_qwen.bulk_pin_cuda_agg_loan);
        CHECK(d_qwen.vram_reserve_cap_mib == 0);
        CHECK(!d_qwen.idx_pool_fp16 && !d_qwen.idx_pool_fp16_tc);
        CHECK(d_qwen.win_mirror_default == -1 && d_qwen.win_read_ahead_default == -1);
        // All Muse-only fields stay strictly OFF/0 on Qwen4:
        CHECK(!d_qwen.muse_kv_cow && !d_qwen.muse_cascade_attn && !d_qwen.muse_cascade_wave_align &&
              !d_qwen.muse_fdec_wave_k64 && !d_qwen.muse_fattn_mxf4qk && !d_qwen.muse_nvfp4_weight_cache &&
              !d_qwen.muse_pack_prefill && !d_qwen.muse_wide_fast);
        CHECK(!d_qwen.fast_head_norm_rope && !d_qwen.df2_b16_fast && !d_qwen.df2_gpu_embed && !d_qwen.muse_nvfp4_d128);
        CHECK(!d_qwen.nvfp4_keep_scratch && !d_qwen.muse_df2_gpu_ring && !d_qwen.df2_ctx_cublas);
        CHECK(!d_qwen.muse_dcut_low_slope && !d_qwen.muse_q8_decode_v2 && !d_qwen.dense_solo_full_piece);
        CHECK(!d_qwen.cuda_muse_batch_df2 && !d_qwen.muse_nvfp4_dense && !d_qwen.cuda_muse_batch_df2_nvfp4_only);
        CHECK(d_qwen.flash128_v2_mode == 0 && d_qwen.nvfp4_prefill_mode == 0 && d_qwen.nvfp4_gu_tile_n == 0);
        CHECK(d_qwen.muse_prompt_batch == 0 && d_qwen.cuda_muse_batch_df2_max_c == 0 &&
              d_qwen.cuda_muse_batch_df2_max_r == 0);

        // free_vram_bytes exact 512 MiB threshold for cuda_gpu_embed:
        CudaTierContext ctx_512 = ctx;
        ctx_512.free_vram_bytes = 512 * kMiB;
        const CudaTierDefaults d_q512 = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(!d_q512.cuda_gpu_embed);
        CHECK(count_active_cuda_tier_features(d_q512) == 65);
        ctx_512.free_vram_bytes = 512 * kMiB + 1;
        const CudaTierDefaults d_q512p1 = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(d_q512p1.cuda_gpu_embed);
        CHECK(count_active_cuda_tier_features(d_q512p1) == 66);

        // dump=true gating disables all 27 dump-sensitive fields (cuda_step_r64, cuda_gpu_embed, mtp_bf16_to_q8,
        // draft_screen, cuda_bmtp_r64, cuda_bmtp_gdn_ro, pack_head_batch, bco_fuse_first_step, shared_hn_scratch,
        // cuda_q80_wide_tc, cuda_gdn_ro_wide, cuda_draft_chain_graph, cuda_batch_mtp_wide, cuda_batch_mtp_k_mode,
        // cuda_step_rmax, cuda_moe_nvfp4, cuda_moe_nvfp4_fused_aux, cuda_moe_kquant_tc, nvfp4_x2_sm120,
        // nvfp4_gpu_group, cuda_qsa_decoupled_prefill, cuda_qsa_score_l2_cap_mib, cuda_qsa_pair_q8_f16pv,
        // cuda_qsa_pair_nvfp4_f16pv, cuda_qsa_pair_nvfp4_mxf4qk, cuda_qsa_bscores_f16acc, df2_ctx_batch_tc),
        // leaving 39 active features.
        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults d_qdump = cuda_tier_defaults(topo121, ctx_dump, true);
        CHECK(!d_qdump.cuda_step_r64 && !d_qdump.cuda_gpu_embed && !d_qdump.mtp_bf16_to_q8);
        CHECK(!d_qdump.draft_screen && !d_qdump.cuda_bmtp_r64 && !d_qdump.cuda_bmtp_gdn_ro);
        CHECK(!d_qdump.pack_head_batch && !d_qdump.bco_fuse_first_step && !d_qdump.shared_hn_scratch);
        CHECK(!d_qdump.cuda_q80_wide_tc && !d_qdump.cuda_gdn_ro_wide && !d_qdump.cuda_draft_chain_graph);
        CHECK(!d_qdump.cuda_batch_mtp_wide && d_qdump.cuda_batch_mtp_k_mode == 0 && d_qdump.cuda_step_rmax == 64);
        CHECK(!d_qdump.cuda_moe_nvfp4 && !d_qdump.cuda_moe_nvfp4_fused_aux);
        CHECK(!d_qdump.cuda_moe_kquant_tc && !d_qdump.nvfp4_x2_sm120 && !d_qdump.nvfp4_gpu_group);
        CHECK(!d_qdump.cuda_qsa_decoupled_prefill && d_qdump.cuda_qsa_score_l2_cap_mib == 0);
        CHECK(!d_qdump.cuda_qsa_pair_q8_f16pv && !d_qdump.cuda_qsa_pair_nvfp4_f16pv &&
              !d_qdump.cuda_qsa_pair_nvfp4_mxf4qk && !d_qdump.cuda_qsa_bscores_f16acc && !d_qdump.df2_ctx_batch_tc);
        CHECK(d_qdump.coalesce_warm_unread && d_qdump.cuda_uma_drop && d_qdump.vmm_big_pool &&
              d_qdump.q8_tma_bk64_narrow && d_qdump.cuda_cpasync_ca && d_qdump.wide_q6k_cpasync &&
              d_qdump.cuda_moe_kquant_nt512);
        CHECK(count_active_cuda_tier_features(d_qdump) == 39);

        // Early defaults for Qwen4 (!is_muse_glimmer): exact 14 fields when !dump (incl. shared_hn_scratch,
        // cuda_batch_mtp_wide, cuda_batch_mtp_k_mode=2, cuda_step_rmax=256, and cuda_moe_nvfp4 so
        // alloc_step_ro_verify() sees moe_nvfp4_active() before fill_expert_cache() settles).
        const CudaTierDefaults de_qwen = cuda_tier_defaults_early(
            topo121, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
            /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/false,
            /*kv_nvfp4=*/false, /*dump=*/false);
        CHECK(de_qwen.cuda_uma_drop);
        CHECK(de_qwen.vmm_big_pool);
        CHECK(!de_qwen.gpu_topk);
        CHECK(de_qwen.cuda_kv_cow);
        CHECK(de_qwen.draft_screen);
        CHECK(de_qwen.mtp_bf16_to_q8);
        CHECK(!de_qwen.cuda_qsa_topk_v2);
        CHECK(de_qwen.gr_norm_q8_fused);
        CHECK(de_qwen.align_cache_every);
        CHECK(de_qwen.default_prompt_batch == 4096);
        CHECK(de_qwen.default_solo_prompt_batch == 16384);
        CHECK(de_qwen.shared_hn_scratch);
        CHECK(de_qwen.cuda_batch_mtp_wide);
        CHECK(de_qwen.cuda_batch_mtp_k_mode == 2);
        CHECK(de_qwen.cuda_step_rmax == 256);
        CHECK(de_qwen.cuda_moe_nvfp4);
        CHECK(!de_qwen.cuda_moe_nvfp4_fused_aux);
        CHECK(!de_qwen.pack_head_batch && !de_qwen.bco_fuse_first_step && !de_qwen.coalesce_warm_unread);
        CHECK(!de_qwen.cuda_q80_wide_tc && !de_qwen.cuda_gdn_ro_wide && !de_qwen.cuda_draft_chain_graph);
        CHECK(!de_qwen.q8_tma_bk64_narrow && !de_qwen.cuda_cpasync_ca && !de_qwen.wide_q6k_cpasync);
        CHECK(!de_qwen.cuda_moe_kquant_nt512 && !de_qwen.cuda_bmtp_r64 && !de_qwen.cuda_bmtp_gdn_ro);
        CHECK(!de_qwen.muse_kv_cow && !de_qwen.muse_nvfp4_d128 && de_qwen.muse_prompt_batch == 0);
        CHECK(count_active_cuda_tier_features(de_qwen) == 14);

        const CudaTierDefaults de_qwen_nomtp = cuda_tier_defaults_early(
            topo121, false, false, true, /*allow_early_mtp_q8=*/false, false, false, false, /*dump=*/false);
        CHECK(!de_qwen_nomtp.mtp_bf16_to_q8 && de_qwen_nomtp.draft_screen);
        CHECK(de_qwen_nomtp.shared_hn_scratch && de_qwen_nomtp.cuda_batch_mtp_wide &&
              de_qwen_nomtp.cuda_batch_mtp_k_mode == 2 && de_qwen_nomtp.cuda_step_rmax == 256 &&
              de_qwen_nomtp.cuda_moe_nvfp4);
        CHECK(count_active_cuda_tier_features(de_qwen_nomtp) == 13);

        const CudaTierDefaults de_qwen_dump = cuda_tier_defaults_early(
            topo121, false, false, true, /*allow_early_mtp_q8=*/false, false, false, false, /*dump=*/true);
        CHECK(!de_qwen_dump.mtp_bf16_to_q8 && !de_qwen_dump.draft_screen);
        CHECK(!de_qwen_dump.shared_hn_scratch && !de_qwen_dump.cuda_batch_mtp_wide &&
              de_qwen_dump.cuda_batch_mtp_k_mode == 0 && de_qwen_dump.cuda_step_rmax == 64 &&
              !de_qwen_dump.cuda_moe_nvfp4);
        CHECK(de_qwen_dump.cuda_uma_drop && de_qwen_dump.vmm_big_pool && de_qwen_dump.default_prompt_batch == 4096);
        CHECK(count_active_cuda_tier_features(de_qwen_dump) == 7);

        // Zero extrapolation for sm121-gb10 Qwen4 high-concurrency defaults (pack_head_batch, bco_fuse_first_step)
        // and cuda_moe_nvfp4 (graduated strictly on sm121-gb10-128g-uma and sm120-96g-linux Qwen4 !dump):
        // strictly OFF on ALL other tiers, Muse-Glimmer, dump, split, partial cache, and autotune=0.
        {
            CudaTierContext ctx_part{};
            ctx_part.all_cached = false;
            CudaTierContext ctx_split = ctx;
            ctx_split.split = true;
            CudaTierContext ctx_muse = ctx;
            ctx_muse.is_muse_glimmer = true;
            const CudaTierDefaults d96_res = cuda_tier_defaults(make_linux96g_topo(), ctx, true);
            const CudaTierDefaults de96_res =
                cuda_tier_defaults_early(make_linux96g_topo(), false, false, true, true, false, false);
            CHECK(d96_res.cuda_moe_nvfp4_fused_aux && d96_res.cuda_moe_nvfp4 &&
                  !d96_res.pack_head_batch && !d96_res.bco_fuse_first_step &&
                  !d96_res.coalesce_wave_stabilize_auto);
            CHECK(de96_res.cuda_moe_nvfp4 && !de96_res.pack_head_batch && !de96_res.bco_fuse_first_step &&
                  !de96_res.coalesce_wave_stabilize_auto);
            const CudaTierDefaults d121_muse_hc = cuda_tier_defaults(topo121, ctx_muse, true);
            CHECK(!d121_muse_hc.cuda_moe_nvfp4 && !d121_muse_hc.pack_head_batch &&
                  d121_muse_hc.bco_fuse_first_step && d121_muse_hc.coalesce_wave_stabilize_auto);
            const CudaTierDefaults zero_extrap[] = {
                baseline,
                cuda_tier_defaults(make_linux96g_topo(), ctx_muse, true),
                cuda_tier_defaults(make_linux96g_topo(), ctx_dump, true),
                cuda_tier_defaults(make_linux96g_topo(), ctx_part, true),
                cuda_tier_defaults(make_linux96g_topo(), ctx_split, true),
                cuda_tier_defaults(make_linux96g_topo(), ctx, false),
                cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx, true),
                cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_muse, true),
                cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true),
                cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true),
                cuda_tier_defaults(make_win8g_topo(), ctx_part, true),
                cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true),
                cuda_tier_defaults(topo121, ctx_split, true),
                cuda_tier_defaults(topo121, ctx_part, true),
                cuda_tier_defaults(topo121, ctx, false),
                cuda_tier_defaults_early(make_linux96g_topo(), false, false, true, false, false, true),
                cuda_tier_defaults_early(make_linux96g_topo(), false, false, true, true, false, false, false, true),
                cuda_tier_defaults_early(make_linux96g_topo(), false, false, false, true, false, false),
                cuda_tier_defaults_early(make_sm89_24g_linux_topo(), false, false, true, true, false, false),
                cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, true, true),
                cuda_tier_defaults_early(make_win8g_topo(), false, true, true),
                cuda_tier_defaults_early(topo121, false, false, true, true, false, true),
                de_qwen_dump,
            };
            for (const auto& dz : zero_extrap) {
                CHECK(!dz.cuda_moe_nvfp4);
                CHECK(!dz.pack_head_batch);
                CHECK(!dz.bco_fuse_first_step);
                CHECK(!dz.coalesce_wave_stabilize_auto);
            }
        }

        // STRATA_CUDA_AUTOTUNE=0 atomic rollback for Qwen4 (settled & early):
        CHECK(std::strcmp(cuda_tier_profile_name(topo121, ctx, false), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo121, ctx, false), baseline));
        CHECK(defaults_equal(
            cuda_tier_defaults_early(topo121, false, false, false, true, false, false, false, false), baseline));
        // Partial cache or split -> exact baseline for Qwen4 too:
        CHECK(defaults_equal(
            cuda_tier_defaults_early(topo121, false, true, true, true, false, false, false, false), baseline));
        CHECK(defaults_equal(
            cuda_tier_defaults_early(topo121, true, false, true, true, false, false, false, false), baseline));
    }

    // 2. sm121-gb10 + is_muse_glimmer=true + !kv_nvfp4 + !dump -> "sm121-gb10-128g-uma" with exact
    //    safe resident + Muse fields ON and all GB10 redlines strictly OFF.
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = false;
        ctx.dump = false;

        CHECK(is_cuda_sm121_gb10_128g_uma_tier(topo121, ctx));
        CHECK(is_cuda_sm121_gb10_128g_uma_early(topo121, false, false, true));
        CHECK(std::strcmp(cuda_tier_profile_name(topo121, ctx, true), "sm121-gb10-128g-uma") == 0);

        const CudaTierDefaults d_muse = cuda_tier_defaults(topo121, ctx, true);
        CHECK(d_muse.fast_topp);
        CHECK(d_muse.lazy_kv_compact);
        CHECK(d_muse.cuda_canon_wkey);
        CHECK(d_muse.wide_fast_n32);
        CHECK(d_muse.gpu_topk);
        CHECK(d_muse.bco_warm_resume);
        CHECK(d_muse.cuda_draft_graph);
        CHECK(d_muse.cuda_indirect_graph);
        CHECK(d_muse.cuda_gpu_embed);
        CHECK(d_muse.muse_nvfp4_d128);
        CHECK(!d_muse.muse_fdec_wave_k64);
        CHECK(d_muse.muse_kv_cow);
        CHECK(!d_muse.muse_fattn_mxf4qk);
        CHECK(d_muse.muse_cascade_attn);
        CHECK(d_muse.muse_pack_prefill);
        CHECK(d_muse.muse_wide_fast);
        CHECK(d_muse.fast_head_norm_rope);
        CHECK(d_muse.df2_b16_fast);
        CHECK(!d_muse.df2_ctx_batch_tc);
        CHECK(d_muse.draft_screen);
        CHECK(d_muse.df2_gpu_embed);
        CHECK(d_muse.flash128_v2_mode == 1);
        CHECK(d_muse.nvfp4_prefill_mode == 1);
        CHECK(d_muse.nvfp4_keep_scratch);
        CHECK(d_muse.muse_df2_gpu_ring);
        CHECK(d_muse.df2_ctx_cublas);
        CHECK(d_muse.nvfp4_no_streamk);
        CHECK(d_muse.nvfp4_gu_tile_n == 4096);
        CHECK(d_muse.nvfp4_min_rows == 128);
        CHECK(d_muse.muse_prompt_batch == 4096);
        CHECK(d_muse.dense_solo_full_piece);
        CHECK(!d_muse.muse_dcut_low_slope);
        CHECK(d_muse.bco_cold_prefix_split);
        CHECK(d_muse.muse_q8_decode_v2);
        CHECK(!d_muse.wide_fast_n64);
        CHECK(d_muse.wide_fast_n64_gt32);
        CHECK(d_muse.cuda_uma_drop);
        CHECK(d_muse.cuda_muse_batch_df2);
        CHECK(d_muse.muse_nvfp4_dense);
        CHECK(d_muse.bco_fuse_first_step);
        CHECK(d_muse.coalesce_wave_stabilize_auto);
        CHECK(d_muse.muse_cascade_wave_align);
        CHECK(format_cuda_info_auto_flags(d_muse) == " coalesce_wave_stabilize_auto=1");
        assert_gb10_redlines_off(d_muse);
        CHECK(count_active_cuda_tier_features(d_muse) == 37);

        // free_vram_bytes boundaries: 512 MiB (gpu_embed), 4 GiB (keep_scratch/df2_ring), 8 GiB (prompt_batch).
        CudaTierContext ctx_512 = ctx;
        ctx_512.free_vram_bytes = 512 * kMiB;
        const CudaTierDefaults d_512 = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(!d_512.cuda_gpu_embed);
        CHECK(!d_512.df2_gpu_embed);
        CHECK(!d_512.nvfp4_keep_scratch);
        CHECK(!d_512.muse_df2_gpu_ring);
        CHECK(d_512.muse_prompt_batch == 0);
        ctx_512.free_vram_bytes = 512 * kMiB + 1;
        const CudaTierDefaults d_512p1 = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(d_512p1.cuda_gpu_embed);
        CHECK(d_512p1.df2_gpu_embed);
        CHECK(!d_512p1.nvfp4_keep_scratch);
        CHECK(!d_512p1.muse_df2_gpu_ring);
        CHECK(d_512p1.muse_prompt_batch == 0);
        ctx_512.free_vram_bytes = 4 * kGiB;
        const CudaTierDefaults d_4g = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(!d_4g.nvfp4_keep_scratch);
        CHECK(!d_4g.muse_df2_gpu_ring);
        CHECK(d_4g.muse_prompt_batch == 0);
        ctx_512.free_vram_bytes = 4 * kGiB + 1;
        const CudaTierDefaults d_4gp1 = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(d_4gp1.nvfp4_keep_scratch);
        CHECK(d_4gp1.muse_df2_gpu_ring);
        CHECK(d_4gp1.muse_prompt_batch == 0);
        ctx_512.free_vram_bytes = 8 * kGiB;
        const CudaTierDefaults d_8g = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(d_8g.muse_prompt_batch == 0);
        ctx_512.free_vram_bytes = 8 * kGiB + 1;
        const CudaTierDefaults d_8gp1 = cuda_tier_defaults(topo121, ctx_512, true);
        CHECK(d_8gp1.muse_prompt_batch == 4096);

        // Precision log: includes nvfp4_prefill, excludes flash128_v2_fp8 and wide_fast_n64.
        const std::string prec_on = format_cuda_tier_precision_switches(d_muse, empty_env);
        CHECK(prec_on == "nvfp4_prefill");
        CHECK(prec_on.find("flash128_v2_fp8") == std::string::npos);
        CHECK(prec_on.find("wide_fast_n64") == std::string::npos);

        // Early defaults: 14 active fields, no mtp_bf16_to_q8 / cuda_kv_cow / wide_fast_n64.
        const CudaTierDefaults de_muse = cuda_tier_defaults_early(
            topo121, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
            /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/true,
            /*kv_nvfp4=*/false, /*dump=*/false);
        CHECK(de_muse.muse_nvfp4_d128);
        CHECK(de_muse.muse_kv_cow);
        CHECK(de_muse.nvfp4_prefill_mode == 1);
        CHECK(de_muse.nvfp4_no_streamk);
        CHECK(de_muse.nvfp4_gu_tile_n == 4096);
        CHECK(de_muse.nvfp4_min_rows == 128);
        CHECK(de_muse.muse_prompt_batch == 4096);
        CHECK(de_muse.cuda_uma_drop);
        CHECK(de_muse.cuda_muse_batch_df2);
        CHECK(de_muse.muse_nvfp4_dense);
        CHECK(de_muse.df2_b16_fast);
        CHECK(de_muse.draft_screen);
        CHECK(de_muse.muse_wide_fast);
        CHECK(de_muse.wide_fast_n32);
        CHECK(!de_muse.mtp_bf16_to_q8);
        CHECK(!de_muse.cuda_kv_cow);
        CHECK(!de_muse.muse_cascade_attn);
        CHECK(!de_muse.muse_cascade_wave_align);
        CHECK(!de_muse.muse_pack_prefill);
        CHECK(!de_muse.fast_head_norm_rope);
        CHECK(!de_muse.df2_gpu_embed);
        CHECK(!de_muse.cuda_gpu_embed);
        CHECK(de_muse.flash128_v2_mode == 0);
        CHECK(!de_muse.bco_fuse_first_step);
        CHECK(!de_muse.coalesce_wave_stabilize_auto);
        CHECK(format_cuda_info_auto_flags(de_muse).empty());
        assert_gb10_redlines_off(de_muse);
        CHECK(count_active_cuda_tier_features(de_muse) == 14);

        // Header-inline wide_fast_n64_gt32_enabled() resolution (tier default / C++ override / AT=0).
        {
            wide_mmvq::wide_fast_n64_gt32_override(-1);
            set_active_cuda_tier_defaults(d_muse);
            CHECK(!wide_mmvq::wide_fast_n64_enabled());
#if TEST_CUDA_POLICY_ACTIVE
            CHECK(wide_mmvq::wide_fast_n64_gt32_enabled());
            wide_mmvq::wide_fast_n64_gt32_override(0);
            CHECK(!wide_mmvq::wide_fast_n64_gt32_enabled());
            wide_mmvq::wide_fast_n64_gt32_override(1);
            CHECK(wide_mmvq::wide_fast_n64_gt32_enabled());
            wide_mmvq::wide_fast_n64_gt32_override(-1);
            reset_active_cuda_tier_defaults();
            CHECK(!wide_mmvq::wide_fast_n64_gt32_enabled());
#else
            CHECK(!wide_mmvq::wide_fast_n64_gt32_enabled());
            reset_active_cuda_tier_defaults();
#endif
        }

        // Header-inline dense_solo_full_piece_enabled() + batch_dense_solo_piece_max() +
        // batch_byield_min_remaining().
        {
            set_dense_solo_full_piece_for_test(-1);
            set_active_cuda_tier_defaults(d_muse);
#if TEST_CUDA_POLICY_ACTIVE
            CHECK(dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(0);
            CHECK(!dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(1);
            CHECK(dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(-1);
            reset_active_cuda_tier_defaults();
            CHECK(!dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(1);
            CHECK(dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(-1);
#else
            CHECK(!dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(1);
            CHECK(dense_solo_full_piece_enabled());
            set_dense_solo_full_piece_for_test(-1);
            reset_active_cuda_tier_defaults();
#endif
            // Legacy path (allow_solo_full_piece=false) preserves exact 512 cap even when idle.
            CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 0, 0, false) == 512);
            CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 256, 0, 0, false) == 256);
            // Opt-in path (allow_solo_full_piece=true) unlocks full max_rows only when 0 writers and 0 waiters.
            CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 0, 0, true) == 0);
            CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 1, 0, true) == 512);
            CHECK(batch_dense_solo_piece_max(0, false, false, true, 65, 4096, 0, 1, true) == 512);
            // BYIELD yield_min clamp: prevents dropping BYIELD in [512, 4095] when solo full-piece is active.
            PrefillSliceConfig cfg_off{};
            PrefillSliceController ctrl_off(cfg_off);
            CHECK(batch_byield_min_remaining(ctrl_off, 0, 4096, /*is_dense=*/true, /*has_batch_slots=*/true, true) == 512);
            CHECK(batch_byield_min_remaining(ctrl_off, 0, 256, true, true, true) == 256);
            CHECK(batch_byield_min_remaining(ctrl_off, 512, 4096, true, true, true) == 512);
            CHECK(batch_byield_min_remaining(ctrl_off, 0, 4096, /*is_dense=*/false, true, true) == 4096);
            CHECK(batch_byield_min_remaining(ctrl_off, 0, 4096, true, /*has_batch_slots=*/false, true) == 4096);
        }
    }

    // 3. sm121-gb10 + is_muse_glimmer=true + kv_nvfp4=true + !dump.
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = true;
        ctx.dump = false;

        const CudaTierDefaults d_nv4 = cuda_tier_defaults(topo121, ctx, true, false, -1, -1);
        CHECK(d_nv4.muse_nvfp4_d128);
        CHECK(!d_nv4.muse_fdec_wave_k64);
        CHECK(d_nv4.muse_kv_cow);
        CHECK(!d_nv4.muse_fattn_mxf4qk);
        CHECK(d_nv4.muse_cascade_attn);
        CHECK(d_nv4.flash128_v2_mode == 1);
        CHECK(d_nv4.muse_pack_prefill);
        CHECK(d_nv4.muse_wide_fast);
        CHECK(d_nv4.fast_head_norm_rope);
        CHECK(d_nv4.df2_b16_fast);
        CHECK(d_nv4.draft_screen);
        CHECK(d_nv4.df2_gpu_embed);
        CHECK(d_nv4.nvfp4_prefill_mode == 1);
        CHECK(d_nv4.nvfp4_keep_scratch);
        CHECK(d_nv4.muse_df2_gpu_ring);
        CHECK(d_nv4.df2_ctx_cublas);
        CHECK(d_nv4.nvfp4_no_streamk);
        CHECK(d_nv4.nvfp4_gu_tile_n == 4096);
        CHECK(d_nv4.nvfp4_min_rows == 128);
        CHECK(d_nv4.muse_prompt_batch == 4096);
        CHECK(d_nv4.dense_solo_full_piece);
        CHECK(!d_nv4.muse_dcut_low_slope);
        CHECK(d_nv4.bco_cold_prefix_split);
        CHECK(d_nv4.muse_q8_decode_v2);
        CHECK(!d_nv4.wide_fast_n64);
        CHECK(d_nv4.wide_fast_n64_gt32);
        CHECK(d_nv4.cuda_uma_drop);
        CHECK(d_nv4.cuda_muse_batch_df2);
        CHECK(d_nv4.muse_nvfp4_dense);
        CHECK(d_nv4.bco_fuse_first_step);
        CHECK(d_nv4.coalesce_wave_stabilize_auto);
        CHECK(!d_nv4.muse_cascade_wave_align);
        CHECK(format_cuda_info_auto_flags(d_nv4) == " coalesce_wave_stabilize_auto=1");
        assert_gb10_redlines_off(d_nv4);
        CHECK(count_active_cuda_tier_features(d_nv4) == 36);

        const CudaTierDefaults d_nv4_env0 = cuda_tier_defaults(topo121, ctx, true, false, -1, 0);
        CHECK(d_nv4_env0.muse_nvfp4_d128);
        CHECK(!d_nv4_env0.muse_kv_cow);
        CHECK(!d_nv4_env0.muse_cascade_attn);
        CHECK(!d_nv4_env0.muse_cascade_wave_align);
        CHECK(d_nv4_env0.flash128_v2_mode == 1);

        const CudaTierDefaults d_nv4_ov0 = cuda_tier_defaults(topo121, ctx, true, false, 0, 1);
        CHECK(!d_nv4_ov0.muse_kv_cow);
        CHECK(!d_nv4_ov0.muse_cascade_attn);
        CHECK(!d_nv4_ov0.muse_cascade_wave_align);
        CHECK(d_nv4_ov0.flash128_v2_mode == 1);

        const CudaTierDefaults d_nv4_ov1 = cuda_tier_defaults(topo121, ctx, true, false, 1, 0);
        CHECK(d_nv4_ov1.muse_kv_cow);
        CHECK(d_nv4_ov1.muse_cascade_attn);
        CHECK(!d_nv4_ov1.muse_cascade_wave_align);
        CHECK(d_nv4_ov1.flash128_v2_mode == 1);

        // Verify cross-tier Wave-A isolation.
        auto assert_wave_a_off = [](const CudaTierDefaults& d) {
            CHECK(!d.nvfp4_no_streamk);
            CHECK(!d.wide_fast_n64_gt32);
            CHECK(!d.cuda_uma_drop);
            CHECK(!d.dense_solo_full_piece);
            CHECK(!d.cuda_muse_batch_df2);
            CHECK(!d.cuda_muse_co_df2_fair_share);
            CHECK(!d.muse_nvfp4_dense);
            CHECK(!d.cuda_muse_batch_df2_nvfp4_only);
            CHECK(d.cuda_muse_batch_df2_max_c == 0);
            CHECK(d.cuda_muse_batch_df2_max_r == 0);
            CHECK(d.nvfp4_gu_tile_n == 0);
            CHECK(d.nvfp4_min_rows == 0);
            CHECK(d.muse_prompt_batch == 0);
        };
        auto assert_sm121_only_wave_a_off = [](const CudaTierDefaults& d) {
            CHECK(!d.nvfp4_no_streamk);
            CHECK(!d.wide_fast_n64_gt32);
            CHECK(!d.cuda_uma_drop);
            CHECK(d.nvfp4_gu_tile_n == 0);
        };
        {
            const CudaHwTopo topo96 = make_linux96g_topo();
            CudaTierContext ctx96_qwen = ctx;
            ctx96_qwen.is_muse_glimmer = false;
            ctx96_qwen.kv_nvfp4 = false;
            assert_wave_a_off(cuda_tier_defaults(topo96, ctx96_qwen, true));
            assert_wave_a_off(cuda_tier_defaults_early(topo96, false, false, true, true, false, false, false, false));

            CudaTierContext ctx96 = ctx;
            ctx96.kv_nvfp4 = false;
            const CudaTierDefaults d96_q8 = cuda_tier_defaults(topo96, ctx96, true);
            const CudaTierDefaults d96_nv4 = cuda_tier_defaults(topo96, ctx, true);
            const CudaTierDefaults de96_muse =
                cuda_tier_defaults_early(topo96, false, false, true, true, false, true, false, false);
            assert_sm121_only_wave_a_off(d96_q8);
            assert_sm121_only_wave_a_off(d96_nv4);
            assert_sm121_only_wave_a_off(de96_muse);
            CHECK(d96_q8.flash128_v2_mode == 1 && d96_q8.nvfp4_min_rows == 128 &&
                  d96_q8.muse_prompt_batch == 4096 && d96_q8.dense_solo_full_piece &&
                  d96_q8.muse_nvfp4_dense && d96_q8.cuda_muse_batch_df2 &&
                  !d96_q8.cuda_muse_co_df2_fair_share &&
                  d96_q8.cuda_muse_batch_df2_nvfp4_only &&
                  d96_q8.cuda_muse_batch_df2_max_c == 8 && d96_q8.cuda_muse_batch_df2_max_r == 64);
            CHECK(d96_nv4.flash128_v2_mode == 1 && d96_nv4.nvfp4_min_rows == 128 &&
                  d96_nv4.muse_prompt_batch == 4096 && d96_nv4.dense_solo_full_piece &&
                  d96_nv4.muse_nvfp4_dense && d96_nv4.cuda_muse_batch_df2 &&
                  !d96_nv4.cuda_muse_co_df2_fair_share &&
                  d96_nv4.cuda_muse_batch_df2_nvfp4_only &&
                  d96_nv4.cuda_muse_batch_df2_max_c == 8 && d96_nv4.cuda_muse_batch_df2_max_r == 64);
            CHECK(de96_muse.flash128_v2_mode == 0 && de96_muse.nvfp4_min_rows == 128 &&
                  de96_muse.muse_prompt_batch == 4096 && !de96_muse.dense_solo_full_piece &&
                  de96_muse.muse_nvfp4_dense && de96_muse.cuda_muse_batch_df2 &&
                  de96_muse.cuda_muse_batch_df2_nvfp4_only &&
                  de96_muse.cuda_muse_batch_df2_max_c == 8 && de96_muse.cuda_muse_batch_df2_max_r == 64);

            const CudaHwTopo topo89 = make_sm89_24g_linux_topo();
            const CudaTierDefaults d_sm89_muse = cuda_tier_defaults(topo89, ctx96, true);
            CHECK(!d_sm89_muse.nvfp4_no_streamk);
            CHECK(!d_sm89_muse.wide_fast_n64_gt32);
            CHECK(!d_sm89_muse.cuda_uma_drop);
            CHECK(!d_sm89_muse.muse_nvfp4_dense);
            CHECK(d_sm89_muse.nvfp4_gu_tile_n == 0);
            CHECK(d_sm89_muse.nvfp4_min_rows == 0);
            CHECK(d_sm89_muse.dense_solo_full_piece);
            CHECK(d_sm89_muse.cuda_muse_batch_df2);
            CHECK(d_sm89_muse.muse_prompt_batch == 2048);
            CudaTierContext ctx89_qwen = ctx96;
            ctx89_qwen.is_muse_glimmer = false;
            assert_wave_a_off(cuda_tier_defaults(topo89, ctx89_qwen, true));
            CudaTierContext ctx89p = ctx96;
            ctx89p.all_cached = false;
            assert_wave_a_off(cuda_tier_defaults(topo89, ctx89p, true));
            CudaHwTopo topo89_l4 = topo89;
            topo89_l4.sm_count = 58;
            assert_wave_a_off(cuda_tier_defaults(topo89_l4, ctx96, true));

            const CudaHwTopo topo8w = make_win8g_topo();
            assert_wave_a_off(cuda_tier_defaults(topo8w, ctx89p, true));
        }

        const CudaTierDefaults de_nv4 = cuda_tier_defaults_early(
            topo121, false, false, true, true, false, /*is_muse_glimmer=*/true, /*kv_nvfp4=*/true,
            /*dump=*/false, -1, -1);
        CHECK(de_nv4.muse_nvfp4_d128);
        CHECK(de_nv4.muse_kv_cow);
        CHECK(de_nv4.nvfp4_prefill_mode == 1);
        CHECK(de_nv4.cuda_muse_batch_df2);
        CHECK(de_nv4.muse_nvfp4_dense);
        CHECK(de_nv4.df2_b16_fast);
        CHECK(de_nv4.draft_screen);
        CHECK(de_nv4.muse_wide_fast);
        CHECK(de_nv4.wide_fast_n32);
        CHECK(!de_nv4.mtp_bf16_to_q8);
        CHECK(!de_nv4.cuda_kv_cow);

        const CudaTierDefaults de_nv4_env0 =
            cuda_tier_defaults_early(topo121, false, false, true, true, false, true, true, false, -1, 0);
        CHECK(de_nv4_env0.muse_nvfp4_d128);
        CHECK(!de_nv4_env0.muse_kv_cow);

        const CudaTierDefaults de_nv4_ov0 =
            cuda_tier_defaults_early(topo121, false, false, true, true, false, true, true, false, 0, 1);
        CHECK(!de_nv4_ov0.muse_kv_cow);

        const CudaTierDefaults de_nv4_ov1 =
            cuda_tier_defaults_early(topo121, false, false, true, true, false, true, true, false, 1, 0);
        CHECK(de_nv4_ov1.muse_kv_cow);

        CHECK(defaults_equal(cuda_tier_defaults(topo121, ctx, false, false, -1, 1), baseline));
    }

    // 4. dump=true -> all Muse fields OFF/0 and !cuda_gpu_embed (settled and early).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        ctx.is_muse_glimmer = true;
        ctx.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(topo121, ctx, true);
        assert_all_muse_fields_off(d_dump);
        CHECK(!d_dump.cuda_gpu_embed);
        CHECK(!d_dump.bco_fuse_first_step);
        CHECK(!d_dump.coalesce_wave_stabilize_auto);
        CHECK(format_cuda_info_auto_flags(d_dump).empty());
        CHECK(d_dump.fast_topp && d_dump.lazy_kv_compact && d_dump.cuda_canon_wkey && d_dump.wide_fast_n32 &&
              d_dump.gpu_topk && d_dump.bco_warm_resume && d_dump.cuda_draft_graph && d_dump.cuda_indirect_graph);
        assert_gb10_redlines_off(d_dump);
        CHECK(count_active_cuda_tier_features(d_dump) == 8);

        const CudaTierDefaults de_dump = cuda_tier_defaults_early(
            topo121, false, false, true, true, false, /*is_muse_glimmer=*/true, false, /*dump=*/true);
        CHECK(defaults_equal(de_dump, baseline));
    }

    // 5. autotune=false -> 100% baseline rollback ("off").
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.free_vram_bytes = 64 * kGiB;
        ctx.is_muse_glimmer = true;
        CHECK(std::strcmp(cuda_tier_profile_name(topo121, ctx, false), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo121, ctx, false), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(topo121, false, false, false, true, false, true, false, false),
                             baseline));
    }

    // 6. Strict boundary rejections: <100 GiB VRAM, <100 GiB host RAM, Windows, WDDM, split, !all_cached, sm_minor=2.
    {
        auto assert_rejected = [&](const CudaHwTopo& t, bool all_cached, bool split) {
            for (bool is_muse : {true, false}) {
                CudaTierContext ctx{};
                ctx.all_cached = all_cached;
                ctx.split = split;
                ctx.free_vram_bytes = 64 * kGiB;
                ctx.is_muse_glimmer = is_muse;
                CHECK(std::strcmp(cuda_tier_profile_name(t, ctx, true), "baseline") == 0);
                CHECK(defaults_equal(cuda_tier_defaults(t, ctx, true), baseline));
                CHECK(defaults_equal(cuda_tier_defaults_early(t, split, !all_cached, true, true, false,
                                                              is_muse, false, false),
                                     baseline));
            }
        };

        {
            CudaTierContext ctx_ok{};
            ctx_ok.all_cached = true;
            ctx_ok.free_vram_bytes = 64 * kGiB;
            ctx_ok.is_muse_glimmer = true;
            const CudaHwTopo exact100 = make_sm121_gb10_topo(100 * kGiB, 100 * kGiB);
            CHECK(std::strcmp(cuda_tier_profile_name(exact100, ctx_ok, true), "sm121-gb10-128g-uma") == 0);
            CHECK(is_cuda_sm121_gb10_128g_uma_early(exact100, false, false, true));
        }
        assert_rejected(make_sm121_gb10_topo(96 * kGiB, 128 * kGiB), true, false);
        assert_rejected(make_sm121_gb10_topo(100 * kGiB - 1, 128 * kGiB), true, false);
        assert_rejected(make_sm121_gb10_topo(128 * kGiB, 96 * kGiB), true, false);
        assert_rejected(make_sm121_gb10_topo(128 * kGiB, 100 * kGiB - 1), true, false);

        CudaHwTopo win_tcc = make_sm121_gb10_topo();
        win_tcc.is_windows = true;
        win_tcc.is_wddm = false;
        assert_rejected(win_tcc, true, false);

        CudaHwTopo win_wddm = make_sm121_gb10_topo();
        win_wddm.is_windows = true;
        win_wddm.is_wddm = true;
        assert_rejected(win_wddm, true, false);

        CudaHwTopo linux_wddm = make_sm121_gb10_topo();
        linux_wddm.is_windows = false;
        linux_wddm.is_wddm = true;
        assert_rejected(linux_wddm, true, false);

        assert_rejected(topo121, true, true);
        assert_rejected(topo121, false, false);

        CudaHwTopo sm122 = make_sm121_gb10_topo();
        sm122.sm_minor = 2;
        assert_rejected(sm122, true, false);
    }

#if !defined(_WIN32)
    // 7. Startup diagnostic log for sm121-gb10-128g-uma (Muse vs Qwen4) and linux-uma vs linux os_str.
    {
        auto capture_stderr = [](auto&& fn) -> std::string {
            std::fflush(stderr);
            int fds[2] = {-1, -1};
            if (pipe(fds) != 0) return {};
            const int saved = dup(STDERR_FILENO);
            if (saved < 0) {
                close(fds[0]);
                close(fds[1]);
                return {};
            }
            dup2(fds[1], STDERR_FILENO);
            close(fds[1]);
            fn();
            std::fflush(stderr);
            dup2(saved, STDERR_FILENO);
            close(saved);
            std::string out;
            char buf[512];
            for (;;) {
                const ssize_t n = read(fds[0], buf, sizeof(buf));
                if (n <= 0) break;
                out.append(buf, static_cast<size_t>(n));
            }
            close(fds[0]);
            return out;
        };

        CudaHwTopo topo121_uma = topo121;
        topo121_uma.is_integrated = true;
        set_cuda_hw_topo_override_for_test(&topo121_uma);
        set_cuda_autotune_override_for_test(1);

        CudaTierContext ctx_muse{};
        ctx_muse.all_cached = true;
        ctx_muse.free_vram_bytes = 64 * kGiB;
        ctx_muse.is_muse_glimmer = true;
        const std::string s_muse = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_muse); });
        CHECK(s_muse.find(", linux-uma,") != std::string::npos);
        CHECK(s_muse.find("profile=sm121-gb10-128g-uma") != std::string::npos);
        CHECK(s_muse.find("precision=[nvfp4_prefill]") != std::string::npos);
        CHECK(s_muse.find("wide_fast_n64") == std::string::npos);

        CudaTierContext ctx_non_muse = ctx_muse;
        ctx_non_muse.is_muse_glimmer = false;
        const std::string s_non = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_non_muse); });
        CHECK(s_non.find(", linux-uma,") != std::string::npos);
        CHECK(s_non.find("profile=sm121-gb10-128g-uma") != std::string::npos);
        CHECK(s_non.find("66 features active") != std::string::npos);
        CHECK(s_non.find("q8_tma_bk64") != std::string::npos);
        CHECK(s_non.find("cuda_q80_wide_tc") != std::string::npos);
        CHECK(s_non.find("cuda_moe_nvfp4") != std::string::npos);
        CHECK(s_non.find("cuda_moe_kquant_tc") != std::string::npos);
        CHECK(s_non.find("nvfp4_gpu_group") != std::string::npos);
        CHECK(s_non.find("qsa_pair_nvfp4_f16pv") != std::string::npos);
        CHECK(s_non.find("qsa_pair_nvfp4_mxf4qk") != std::string::npos);
        CHECK(s_non.find("qsa_pair_q8_f16pv") != std::string::npos);
        CHECK(s_non.find("qsa_bscores_f16acc") != std::string::npos);
        CHECK(s_non.find("prefill_bf16_act") != std::string::npos);
        CHECK(s_non.find("qsa_score_bf16") == std::string::npos);
        CHECK(s_non.find("nvfp4_prefill") == std::string::npos);
        CHECK(s_non.find("wide_fast_n64") == std::string::npos);
        CHECK(s_non.find("q8_prefill_grp") == std::string::npos);

        set_cuda_hw_topo_override_for_test(&topo121);
        const std::string s_non_disc = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_non_muse); });
        CHECK(s_non_disc.find(", linux,") != std::string::npos);
        CHECK(s_non_disc.find("linux-uma") == std::string::npos);

        set_cuda_hw_topo_override_for_test(nullptr);
        set_cuda_autotune_override_for_test(-1);
    }
#endif
}

void test_cuda_uma_effective_free_bytes() {
    const size_t total = static_cast<size_t>(120 * kGiB);
    const size_t low_free = static_cast<size_t>(3 * kGiB);
    const size_t high_free = static_cast<size_t>(90 * kGiB);
    const uint64_t avail_mid = 72 * kGiB;
    const uint64_t avail_over = 140 * kGiB;

    // 1) uma_guard_on == false: strictly byte-identical to cuda_free_b (discrete GPUs, Windows, opt-in OFF).
    CHECK(cuda_uma_effective_free_bytes(low_free, total, avail_mid, false) == low_free);
    CHECK(cuda_uma_effective_free_bytes(low_free, total, avail_over, false) == low_free);
    CHECK(cuda_uma_effective_free_bytes(high_free, total, avail_mid, false) == high_free);
    CHECK(cuda_uma_effective_free_bytes(low_free, total, std::nullopt, false) == low_free);

    // 2) uma_guard_on == true with MemFree < MemAvailable: floors at MemAvailable.
    CHECK(cuda_uma_effective_free_bytes(low_free, total, avail_mid, true) == static_cast<size_t>(avail_mid));

    // 3) uma_guard_on == true with MemFree > MemAvailable: preserves larger cuda_free_b.
    CHECK(cuda_uma_effective_free_bytes(high_free, total, avail_mid, true) == high_free);

    // 4) uma_guard_on == true with MemAvailable > cuda_total_b: clamps at cuda_total_b.
    CHECK(cuda_uma_effective_free_bytes(low_free, total, avail_over, true) == total);

    // 5) uma_guard_on == true with nullopt or 0 host_avail_b: returns cuda_free_b unchanged.
    CHECK(cuda_uma_effective_free_bytes(low_free, total, std::nullopt, true) == low_free);
    CHECK(cuda_uma_effective_free_bytes(low_free, total, uint64_t(0), true) == low_free);

    // 6) parse_cuda_uma_drop_mode tri-state + fail-closed out-of-range behavior.
    CHECK(parse_cuda_uma_drop_mode(nullptr) == 0);
    CHECK(parse_cuda_uma_drop_mode("") == 0);
    CHECK(parse_cuda_uma_drop_mode("0") == 0);
    CHECK(parse_cuda_uma_drop_mode("off") == 0);
    CHECK(parse_cuda_uma_drop_mode("OFF") == 0);
    CHECK(parse_cuda_uma_drop_mode("false") == 0);
    CHECK(parse_cuda_uma_drop_mode("FALSE") == 0);
    CHECK(parse_cuda_uma_drop_mode("no") == 0);
    CHECK(parse_cuda_uma_drop_mode("1") == 1);
    CHECK(parse_cuda_uma_drop_mode("on") == 1);
    CHECK(parse_cuda_uma_drop_mode("ON") == 1);
    CHECK(parse_cuda_uma_drop_mode("true") == 1);
    CHECK(parse_cuda_uma_drop_mode("TRUE") == 1);
    CHECK(parse_cuda_uma_drop_mode("yes") == 1);
    CHECK(parse_cuda_uma_drop_mode("Yes") == 1);
    CHECK(parse_cuda_uma_drop_mode("2") == 2);
    // Out-of-range / unrecognized tokens fail closed to 0 (default OFF).
    CHECK(parse_cuda_uma_drop_mode("3") == 0);
    CHECK(parse_cuda_uma_drop_mode("-1") == 0);
    CHECK(parse_cuda_uma_drop_mode("auto") == 0);
    CHECK(parse_cuda_uma_drop_mode("1 ") == 0);

    // 7) resolve_cuda_uma_clamp_active: explicit env=0 ALWAYS disables clamping even when force_when_env_unset=true.
    CHECK(!resolve_cuda_uma_clamp_active(0, false, false));
    CHECK(!resolve_cuda_uma_clamp_active(0, true, false));
    CHECK(!resolve_cuda_uma_clamp_active(0, false, true));
    CHECK(!resolve_cuda_uma_clamp_active(0, true, true));
    CHECK(resolve_cuda_uma_clamp_active(1, false, false));
    CHECK(resolve_cuda_uma_clamp_active(2, false, false));
    CHECK(!resolve_cuda_uma_clamp_active(-1, false, false));
    CHECK(resolve_cuda_uma_clamp_active(-1, true, false));
    CHECK(resolve_cuda_uma_clamp_active(-1, false, true));
    CHECK(resolve_cuda_uma_clamp_active(-1, true, true));

    // 8) Verify bits 48..52, 54 (NVIDIA GB10 Qwen4 hooks) activate ONLY on sm121-gb10-128g-uma non-Muse resident
    //    and stay strictly default-OFF across ALL other tiers, Muse-Glimmer, early defaults, and rollback.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 24 * kGiB;
        CudaTierContext ctx_muse = ctx_res;
        ctx_muse.is_muse_glimmer = true;
        CudaTierContext ctx_dump = ctx_res;
        ctx_dump.dump = true;
        CudaTierContext ctx_split = ctx_res;
        ctx_split.split = true;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        CudaHwTopo gb10{};
        gb10.sm_major = 12;
        gb10.sm_minor = 1;
        gb10.sm_count = 48;
        gb10.total_vram_bytes = 128 * kGiB;
        gb10.host_ram_bytes = 128 * kGiB;
        gb10.device_name = "NVIDIA GB10";

        const CudaTierDefaults d_gb10_qwen = cuda_tier_defaults(gb10, ctx_res, true);
        CHECK(d_gb10_qwen.cuda_cpasync_ca);
        CHECK(d_gb10_qwen.wide_q6k_cpasync);
        CHECK(d_gb10_qwen.cuda_moe_kquant_nt512);
        CHECK(d_gb10_qwen.cuda_bmtp_r64);
        CHECK(d_gb10_qwen.cuda_bmtp_gdn_ro);
        CHECK(d_gb10_qwen.q8_tma_bk64_narrow);

        const CudaTierDefaults d_gb10_dump = cuda_tier_defaults(gb10, ctx_dump, true);
        CHECK(d_gb10_dump.cuda_cpasync_ca);
        CHECK(d_gb10_dump.wide_q6k_cpasync);
        CHECK(d_gb10_dump.cuda_moe_kquant_nt512);
        CHECK(!d_gb10_dump.cuda_bmtp_r64);
        CHECK(!d_gb10_dump.cuda_bmtp_gdn_ro);
        CHECK(d_gb10_dump.q8_tma_bk64_narrow);

        const CudaTierDefaults other_tiers[] = {
            CudaTierDefaults{},
            cuda_tier_defaults(make_win8g_topo(), ctx_part, true),
            cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true),
            cuda_tier_defaults(make_linux96g_topo(), ctx_res, true),
            cuda_tier_defaults(make_linux96g_topo(), ctx_muse, true),
            cuda_tier_defaults(gb10, ctx_res, false),
            cuda_tier_defaults(gb10, ctx_part, true),
            cuda_tier_defaults(gb10, ctx_split, true),
            cuda_tier_defaults(gb10, ctx_muse, true),
            cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true),
            cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_muse, true),
            cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true),
            cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true),
            cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, true, true),
            cuda_tier_defaults_early(gb10, false, false, true, true, false, false),
            cuda_tier_defaults_early(gb10, false, false, true, true, false, true),
            cuda_tier_defaults_early(make_linux96g_topo(), false, false, true, true, false, false),
        };
        for (const auto& td : other_tiers) {
            CHECK(!td.cuda_cpasync_ca);
            CHECK(!td.wide_q6k_cpasync);
            CHECK(!td.cuda_moe_kquant_nt512);
            CHECK(!td.cuda_bmtp_r64);
            CHECK(!td.cuda_bmtp_gdn_ro);
            CHECK(!td.q8_tma_bk64_narrow);
        }
        CHECK(count_active_cuda_tier_features(CudaTierDefaults{}) == 0);
    }
}

void test_resolve_cuda_default_dcut_min_slope() {
    // 1. Verified sm120-96g-linux promotes default dcut min_slope to 0.02 when autotune is ON;
    //    STRATA_CUDA_AUTOTUNE=0 rolls back atomically to legacy 0.16.
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    const CudaTierDefaults d96 = cuda_tier_defaults(make_linux96g_topo(), ctx_res, true);
    CHECK(d96.solo_dcut_min_slope == 0.02);
    CHECK(resolve_cuda_default_dcut_min_slope(d96, true) == 0.02);
    CHECK(resolve_cuda_default_dcut_min_slope(d96, false) == 0.16);
    CHECK(resolve_cuda_default_dcut_min_slope(cuda_tier_defaults(make_linux96g_topo(), ctx_res, false), true) == 0.16);

    // 2. Non-96g tiers (sm89-24g, sm120-8g-wddm, sm121-gb10, baseline) MUST stay strictly byte-identical
    //    (all 5 sm120-96g-linux decode defaults OFF and min_slope == 0.16).
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    CudaHwTopo gb10{};
    gb10.sm_major = 12;
    gb10.sm_minor = 1;
    gb10.sm_count = 48;
    gb10.total_vram_bytes = 128 * kGiB;
    gb10.host_ram_bytes = 128 * kGiB;
    gb10.device_name = "NVIDIA GB10";

    CudaTierContext ctx_muse = ctx_res;
    ctx_muse.is_muse_glimmer = true;
    const CudaTierDefaults non96_tiers[] = {
        CudaTierDefaults{},
        cuda_tier_defaults(make_win8g_topo(), ctx_part, true),
        cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true),
        cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true),
        cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true),
        cuda_tier_defaults(gb10, ctx_muse, true),
    };
    for (const auto& td : non96_tiers) {
        CHECK(!td.cuda_moe_nvfp4_fused_aux);
        CHECK(!td.solo_leviathan_dcut);
        CHECK(!td.cuda_window_full_graph);
        CHECK(!td.cuda_shexp_side_overlap);
        CHECK(!td.cuda_gdn_mid_chain);
        CHECK(td.solo_dcut_min_slope == 0.0);
        CHECK(resolve_cuda_default_dcut_min_slope(td, true) == 0.16);
        CHECK(resolve_cuda_default_dcut_min_slope(td, false) == 0.16);
    }
    // sm121-gb10-128g-uma non-Muse graduates cuda_moe_nvfp4 + cuda_moe_nvfp4_fused_aux,
    // while keeping solo dcut / window_full_graph / shexp_side_overlap / gdn_mid_chain strictly OFF.
    {
        const CudaTierDefaults d_gb10_q4 = cuda_tier_defaults(gb10, ctx_res, true);
        CHECK(d_gb10_q4.cuda_moe_nvfp4);
        CHECK(d_gb10_q4.cuda_moe_nvfp4_fused_aux);
        CHECK(!d_gb10_q4.solo_leviathan_dcut);
        CHECK(!d_gb10_q4.cuda_window_full_graph);
        CHECK(!d_gb10_q4.cuda_shexp_side_overlap);
        CHECK(!d_gb10_q4.cuda_gdn_mid_chain);
        CHECK(d_gb10_q4.solo_dcut_min_slope == 0.0);
        CHECK(resolve_cuda_default_dcut_min_slope(d_gb10_q4, true) == 0.16);
        CHECK(resolve_cuda_default_dcut_min_slope(d_gb10_q4, false) == 0.16);
    }
    // sm89-24g-linux-resident enables only verified cuda_window_full_graph + cuda_shexp_side_overlap (NOT gdn_mid_chain/dcut/fused_aux).
    {
        const CudaTierDefaults d89_res = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true);
        CHECK(d89_res.cuda_window_full_graph);
        CHECK(d89_res.cuda_shexp_side_overlap);
        CHECK(!d89_res.cuda_gdn_mid_chain);
        CHECK(!d89_res.cuda_moe_nvfp4_fused_aux);
        CHECK(!d89_res.solo_leviathan_dcut);
        CHECK(d89_res.solo_dcut_min_slope == 0.0);
        CHECK(resolve_cuda_default_dcut_min_slope(d89_res, true) == 0.16);
    }
}

void test_sm120_solo_decode_policy() {
    // 1. Pure parser & resolver truth table (zero new env names; reuses existing registered switches).
    CHECK(parse_cuda_window_full_graph_env(nullptr) == -1);
    CHECK(parse_cuda_window_full_graph_env("") == -1);
    CHECK(parse_cuda_window_full_graph_env("1") == -1);
    CHECK(parse_cuda_window_full_graph_env("0") == 0);
    CHECK(parse_cuda_window_full_graph_env("2") == 1);
    CHECK(parse_cuda_window_full_graph_env("window") == 1);
    CHECK(parse_cuda_window_full_graph_env("WINDOW") == 1);
    CHECK(resolve_cuda_window_full_graph("window", true, false));
    CHECK(!resolve_cuda_window_full_graph("window", false, true));
    CHECK(!resolve_cuda_window_full_graph("0", true, true));
    CHECK(resolve_cuda_window_full_graph("1", true, true));
    CHECK(!resolve_cuda_window_full_graph("1", true, false));

    CHECK(parse_cuda_shexp_side_overlap_env(nullptr) == -1);
    CHECK(parse_cuda_shexp_side_overlap_env("") == -1);
    CHECK(parse_cuda_shexp_side_overlap_env("1") == -1);
    CHECK(parse_cuda_shexp_side_overlap_env("2") == -1);
    CHECK(parse_cuda_shexp_side_overlap_env("0") == 0);
    CHECK(parse_cuda_shexp_side_overlap_env("3") == 1);
    CHECK(parse_cuda_shexp_side_overlap_env("overlap") == 1);
    CHECK(parse_cuda_shexp_side_overlap_env("OVERLAP") == 1);
    CHECK(resolve_cuda_shexp_side_overlap("3", true, false));
    CHECK(!resolve_cuda_shexp_side_overlap("3", false, true));
    CHECK(!resolve_cuda_shexp_side_overlap("0", true, true));
    CHECK(resolve_cuda_shexp_side_overlap("1", true, true));
    CHECK(!resolve_cuda_shexp_side_overlap("2", true, false));

    // STRATA_POLY_SHEXP_FUSED="overlap" must NOT degrade shexp_fused_mode to 0 via atoi("overlap").
    CHECK(parse_shexp_fused_mode_env(nullptr) == 1);
    CHECK(parse_shexp_fused_mode_env("") == 1);
    CHECK(parse_shexp_fused_mode_env("0") == 0);
    CHECK(parse_shexp_fused_mode_env("1") == 1);
    CHECK(parse_shexp_fused_mode_env("2") == 2);
    CHECK(parse_shexp_fused_mode_env("3") == 3);
    CHECK(parse_shexp_fused_mode_env("overlap") == 1);
    CHECK(parse_shexp_fused_mode_env("OVERLAP") == 1);
    CHECK(parse_shexp_fused_mode_env(" -2") == -2);
    CHECK(parse_shexp_fused_mode_env("bogus") == 0);

    CHECK(parse_cuda_gdn_mid_chain_env(nullptr) == -1);
    CHECK(parse_cuda_gdn_mid_chain_env("") == -1);
    CHECK(parse_cuda_gdn_mid_chain_env("0") == -1);
    CHECK(parse_cuda_gdn_mid_chain_env("1") == -1);
    CHECK(parse_cuda_gdn_mid_chain_env("no_midchain") == 0);
    CHECK(parse_cuda_gdn_mid_chain_env("NO_MIDCHAIN") == 0);
    CHECK(parse_cuda_gdn_mid_chain_env("2") == 1);
    CHECK(parse_cuda_gdn_mid_chain_env("midchain") == 1);
    CHECK(parse_cuda_gdn_mid_chain_env("MidChain") == 1);
    CHECK(resolve_cuda_gdn_mid_chain("midchain", true, false));
    CHECK(!resolve_cuda_gdn_mid_chain("midchain", false, true));
    CHECK(!resolve_cuda_gdn_mid_chain("no_midchain", true, true));
    CHECK(resolve_cuda_gdn_mid_chain("0", true, true));
    CHECK(!resolve_cuda_gdn_mid_chain("1", true, false));

    // 2. Non-target tier isolation (split=true, !all_cached, Win8G, SM89).
    {
        CudaTierContext ctx_split{};
        ctx_split.all_cached = true;
        ctx_split.split = true;
        const CudaTierDefaults d_split = cuda_tier_defaults(make_linux96g_topo(), ctx_split, true);
        CHECK(!d_split.cuda_window_full_graph && !d_split.cuda_shexp_side_overlap && !d_split.cuda_gdn_mid_chain);

        CudaTierContext ctx_partial{};
        ctx_partial.all_cached = false;
        ctx_partial.split = false;
        const CudaTierDefaults d_part = cuda_tier_defaults(make_linux96g_topo(), ctx_partial, true);
        CHECK(!d_part.cuda_window_full_graph && !d_part.cuda_shexp_side_overlap && !d_part.cuda_gdn_mid_chain);
    }

#if TEST_CUDA_POLICY_ACTIVE
    {
        ScopedEnv e_fg("STRATA_POLY_FULL_GRAPH");
        ScopedEnv e_sh("STRATA_POLY_SHEXP_FUSED");
        ScopedEnv e_gdn("STRATA_POLY_CUDA_GDN_RO_WIDE");
        test_set_env("STRATA_POLY_FULL_GRAPH", nullptr);
        test_set_env("STRATA_POLY_SHEXP_FUSED", nullptr);
        test_set_env("STRATA_POLY_CUDA_GDN_RO_WIDE", nullptr);
        cuda_sm120_solo_decode_reset_env_cache_for_test();
        cuda_window_full_graph_override(-1);
        cuda_shexp_side_overlap_override(-1);
        cuda_gdn_mid_chain_override(-1);

        // sm89-24g-linux-resident enables window_full_graph & shexp_side_overlap (gdn_mid_chain stays OFF).
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true));
        CHECK(cuda_window_full_graph_enabled());
        CHECK(cuda_shexp_side_overlap_enabled());
        CHECK(!cuda_gdn_mid_chain_enabled());

        // sm89-24g-linux-partial stays all 3 OFF by default; existing registered env opt-ins work when autotune is ON
        // and roll back when autotune=0.
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true));
        CHECK(!cuda_window_full_graph_enabled());
        CHECK(!cuda_shexp_side_overlap_enabled());
        CHECK(!cuda_gdn_mid_chain_enabled());

        test_set_env("STRATA_POLY_FULL_GRAPH", "window");
        test_set_env("STRATA_POLY_SHEXP_FUSED", "3");
        test_set_env("STRATA_POLY_CUDA_GDN_RO_WIDE", "midchain");
        cuda_sm120_solo_decode_reset_env_cache_for_test();
        CHECK(cuda_window_full_graph_enabled());
        CHECK(cuda_shexp_side_overlap_enabled());
        CHECK(cuda_gdn_mid_chain_enabled());

        set_cuda_autotune_override_for_test(0);
        CHECK(!cuda_window_full_graph_enabled());
        CHECK(!cuda_shexp_side_overlap_enabled());
        CHECK(!cuda_gdn_mid_chain_enabled());

        // Verified sm120-96g-linux tier defaults: all 3 ON with unset env, OFF under STRATA_CUDA_AUTOTUNE=0.
        test_set_env("STRATA_POLY_FULL_GRAPH", nullptr);
        test_set_env("STRATA_POLY_SHEXP_FUSED", nullptr);
        test_set_env("STRATA_POLY_CUDA_GDN_RO_WIDE", nullptr);
        cuda_sm120_solo_decode_reset_env_cache_for_test();
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_linux96g_topo(), ctx_res, true));
        CHECK(!cuda_window_full_graph_enabled());
        CHECK(!cuda_shexp_side_overlap_enabled());
        CHECK(!cuda_gdn_mid_chain_enabled());
        set_cuda_autotune_override_for_test(1);
        CHECK(cuda_window_full_graph_enabled());
        CHECK(cuda_shexp_side_overlap_enabled());
        CHECK(cuda_gdn_mid_chain_enabled());

        // Explicit rollback env values disable even on sm120-96g-linux.
        test_set_env("STRATA_POLY_FULL_GRAPH", "0");
        test_set_env("STRATA_POLY_SHEXP_FUSED", "0");
        test_set_env("STRATA_POLY_CUDA_GDN_RO_WIDE", "no_midchain");
        cuda_sm120_solo_decode_reset_env_cache_for_test();
        CHECK(!cuda_window_full_graph_enabled());
        CHECK(!cuda_shexp_side_overlap_enabled());
        CHECK(!cuda_gdn_mid_chain_enabled());

        // C++ override(0)/(1)/(-1) precedence.
        cuda_window_full_graph_override(1);
        cuda_shexp_side_overlap_override(1);
        cuda_gdn_mid_chain_override(1);
        CHECK(cuda_window_full_graph_enabled());
        CHECK(cuda_shexp_side_overlap_enabled());
        CHECK(cuda_gdn_mid_chain_enabled());
        cuda_window_full_graph_override(0);
        cuda_shexp_side_overlap_override(0);
        cuda_gdn_mid_chain_override(0);
        CHECK(!cuda_window_full_graph_enabled());
        CHECK(!cuda_shexp_side_overlap_enabled());
        CHECK(!cuda_gdn_mid_chain_enabled());

        cuda_window_full_graph_override(-1);
        cuda_shexp_side_overlap_override(-1);
        cuda_gdn_mid_chain_override(-1);
        test_set_env("STRATA_POLY_FULL_GRAPH", nullptr);
        test_set_env("STRATA_POLY_SHEXP_FUSED", nullptr);
        test_set_env("STRATA_POLY_CUDA_GDN_RO_WIDE", nullptr);
        cuda_sm120_solo_decode_reset_env_cache_for_test();
        set_cuda_autotune_override_for_test(-1);
        reset_active_cuda_tier_defaults();
    }
#endif
}

void test_sm89_partial_reserve_and_batch_gdn_ro() {
    // 1. resolve_cuda_default_reserve_mib() & reconcile_cuda_settled_reserve_mib() pure policy tests.
    CHECK(resolve_cuda_default_reserve_mib(/*default_mib=*/1024, /*tier_cap_mib=*/768,
                                           /*explicit_reserve=*/false, /*autotune_on=*/true) == 768);
    CHECK(resolve_cuda_default_reserve_mib(1024, 768, false, true, /*partial_expected=*/false) == 1024);
    CHECK(resolve_cuda_default_reserve_mib(768, 768, false, true) == 768);
    CHECK(resolve_cuda_default_reserve_mib(512, 768, false, true) == 512);   // Never raises reserve.
    CHECK(resolve_cuda_default_reserve_mib(1024, 768, true, true) == 1024);  // Explicit --vram-reserve-mib wins.
    CHECK(resolve_cuda_default_reserve_mib(1024, 768, false, false) == 1024);  // STRATA_CUDA_AUTOTUNE=0 rollback.
    CHECK(resolve_cuda_default_reserve_mib(1024, 0, false, true) == 1024);     // 0 = disabled.
    CHECK(resolve_cuda_default_reserve_mib(1024, 255, false, true) == 1024);   // Below 256 MiB floor ignored.
    CHECK(resolve_cuda_default_reserve_mib(512, 256, false, true) == 256);     // Exact 256 MiB boundary.

    // Post-settle rollback: early partial cap (768) settled into resident tier (final_cap=0) restores base_default (1024).
    CHECK(reconcile_cuda_settled_reserve_mib(/*cur=*/768, /*base=*/1024, /*early_cap=*/768, /*final_cap=*/0,
                                             /*all_cached=*/true, /*explicit=*/false) == 1024);
    CHECK(reconcile_cuda_settled_reserve_mib(768, 1024, 768, 768, false, false) == 768);  // Partial stays capped.
    CHECK(reconcile_cuda_settled_reserve_mib(768, 1024, 768, 0, false, false) == 768);    // Not all_cached: untouched.
    CHECK(reconcile_cuda_settled_reserve_mib(768, 1024, 768, 0, true, true) == 768);      // Explicit reserve: untouched.
    CHECK(reconcile_cuda_settled_reserve_mib(384, 768, 0, 0, true, false) == 384);        // No early cap (e.g. WDDM floor): untouched.
    CHECK(reconcile_cuda_settled_reserve_mib(512, 1024, 768, 0, true, false) == 512);     // Non-capped cur value: untouched.
    CHECK(reconcile_cuda_settled_reserve_mib(768, 255, 768, 0, true, false) == 768);      // Invalid base < 256: untouched.

    // 2. resolve_cuda_batch_ro_verify_reserve_margin() pure policy tests (strict zero-extrapolation).
    constexpr size_t kPost = 144 * kMiB;  // graphs(48) + draft(32) + batch(64)
    // Legacy / all_cached / explicit --vram-reserve-mib / tier-off / AUTOTUNE=0 stay byte-identical:
    // max(min_margin, res_bytes) + post_cache.
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, kPost, /*all_cached=*/true,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          912 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, kPost, /*all_cached=*/true,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          912 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/false) ==
          912 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/false) ==
          912 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(128 * kMiB, 384 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/false) ==
          528 * kMiB);
    // Explicit --vram-reserve-mib is NEVER undercut by kMaxSlop even on sm89-24g-linux-partial.
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/true, /*batch_partial_gdn_ro=*/true) ==
          912 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/true, /*batch_partial_gdn_ro=*/true) ==
          912 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 1024 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/true, /*batch_partial_gdn_ro=*/true) ==
          1168 * kMiB);
    // Partial-cache with auto reserve on sm89-24g-linux-partial: allows up to 64 MiB from 768 MiB reserve -> 704 + 144 = 848 MiB.
    const size_t sm89_margin = resolve_cuda_batch_ro_verify_reserve_margin(
        256 * kMiB, 768 * kMiB, kPost, /*all_cached=*/false, /*explicit_reserve=*/false,
        /*batch_partial_gdn_ro=*/true);
    CHECK(sm89_margin == 848 * kMiB);
    // Post-fill_expert_cache free_b (~908 MiB) admits 29.6 MiB GDN RO verify cleanly (908 - 848 = 60 MiB >= 30 MiB).
    CHECK((908 * kMiB) > sm89_margin && ((908 * kMiB) - sm89_margin) >= (30 * kMiB));
    // Partial-cache on sm89-24g-linux-partial with auto reserve + explicit min_margin=128 MiB also yields 848 MiB.
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          848 * kMiB);
    // Floor clamp: never drops below min_margin + post_cache when res_bytes - 64 MiB < min_margin.
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 256 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          400 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 32 * kMiB, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          400 * kMiB);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 0, kPost, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          400 * kMiB);
    // Runtime wrapper check on non-sm89-partial tiers (e.g. Win8G 32G & AUTOTUNE=0): strictly legacy margin even at 128 MiB.
    {
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_part, true));
        CHECK(cuda_batch_ro_verify_reserve_margin(128 * kMiB, 512 * kMiB, kPost, false, false) == 656 * kMiB);
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, /*autotune=*/false));
        CHECK(cuda_batch_ro_verify_reserve_margin(128 * kMiB, 768 * kMiB, kPost, false, false) == 912 * kMiB);
        reset_active_cuda_tier_defaults();
    }
    // Overflow safety when post_cache is near SIZE_MAX.
    constexpr size_t kMaxSz = ~size_t(0);
    CHECK(resolve_cuda_batch_ro_verify_reserve_margin(256 * kMiB, 768 * kMiB, kMaxSz, /*all_cached=*/false,
                                                      /*explicit_reserve=*/false, /*batch_partial_gdn_ro=*/true) ==
          kMaxSz);

    // 3. Zero-extrapolation: other verified tiers keep batch_partial_gdn_ro=false, bulk_pin_cuda_agg_loan=false,
    //    and vram_reserve_cap_mib=0.
    {
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        const CudaTierDefaults d_w8 = cuda_tier_defaults(make_win8g_topo(), ctx_part, true);
        CHECK(!d_w8.batch_partial_gdn_ro && !d_w8.bulk_pin_cuda_agg_loan && d_w8.vram_reserve_cap_mib == 0);
        CHECK(d_w8.win_persistent_mirror);
        CHECK(d_w8.win_tiered_cold_cache);
        CHECK(d_w8.cuda_bell_fast);
        CHECK(!d_w8.auto_ple_direct && d_w8.auto_ple_direct_min_mib == 0);
        {
            const CudaTierDefaults de_w8 = cuda_tier_defaults_early(make_win8g_topo(), false, true, true);
            CHECK(de_w8.auto_ple_direct && de_w8.auto_ple_direct_min_mib == 8192);
        }
        CHECK(!d_w8.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_w8).empty());
        const CudaTierDefaults d_w8_off = cuda_tier_defaults(make_win8g_topo(), ctx_part, false);
        CHECK(!d_w8_off.win_tiered_cold_cache);
        CHECK(!d_w8_off.cuda_bell_fast);
        CHECK(!d_w8_off.auto_ple_direct);
        CHECK(!d_w8_off.coalesce_shared_prefix_bco_auto);
        const CudaTierDefaults d_w8_16 = cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true);
        CHECK(!d_w8_16.batch_partial_gdn_ro && !d_w8_16.bulk_pin_cuda_agg_loan && d_w8_16.vram_reserve_cap_mib == 0);
        CHECK(!d_w8_16.win_persistent_mirror);
        CHECK(!d_w8_16.win_tiered_cold_cache);
        CHECK(!d_w8_16.cuda_bell_fast);
        CHECK(!d_w8_16.auto_ple_direct && d_w8_16.auto_ple_direct_min_mib == 0);
        {
            const CudaTierDefaults de_w8_16 =
                cuda_tier_defaults_early(make_win8g_topo(8 * kGiB, 16 * kGiB), false, true, true, true, true);
            CHECK(!de_w8_16.auto_ple_direct && de_w8_16.auto_ple_direct_min_mib == 0);
        }
        CHECK(!d_w8_16.coalesce_shared_prefix_bco_auto);
        const CudaTierDefaults d_89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true);
        CHECK(d_89_16w.batch_partial_gdn_ro && !d_89_16w.bulk_pin_cuda_agg_loan && d_89_16w.vram_reserve_cap_mib == 0);
        CHECK(d_89_16w.win_persistent_mirror);
        CHECK(!d_89_16w.direct_bulk_swap && !d_89_16w.bulk_pin_mirror && !d_89_16w.bulk_pin_hot_rank &&
              d_89_16w.win_mirror_default == -1);
        CHECK(!cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, true, true).win_persistent_mirror);
        CHECK(cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, true, true).auto_ple_direct);
        CHECK(!d_89_16w.win_tiered_cold_cache);
        CHECK(d_89_16w.cuda_bell_fast);
        CHECK(d_89_16w.bell_prearm);
        CHECK(!d_89_16w.auto_ple_direct);  // Settled auto_ple_direct gates on ctx.ple_direct
        {
            CudaTierContext ctx_part_ple = ctx_part;
            ctx_part_ple.ple_direct = true;
            const CudaTierDefaults d_89_16w_ple = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part_ple, true);
            CHECK(d_89_16w_ple.auto_ple_direct && d_89_16w_ple.auto_ple_direct_min_mib == 0);
            const CudaTierDefaults d_w8_ple = cuda_tier_defaults(make_win8g_topo(), ctx_part_ple, true);
            CHECK(d_w8_ple.auto_ple_direct && d_w8_ple.auto_ple_direct_min_mib == 8192);
            const CudaTierDefaults d_w8_16_ple =
                cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part_ple, true, true);
            CHECK(!d_w8_16_ple.auto_ple_direct && d_w8_16_ple.auto_ple_direct_min_mib == 0);
            const CudaTierDefaults d_89p_ple = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part_ple, true);
            CHECK(!d_89p_ple.auto_ple_direct && d_89p_ple.auto_ple_direct_min_mib == 0);
        }
        CHECK(!d_89_16w.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_89_16w).empty());
        const CudaTierDefaults d_89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true);
        CHECK(!d_89p.win_tiered_cold_cache);
        CHECK(!d_89p.cuda_bell_fast);
        CHECK(!d_89p.auto_ple_direct);
        CHECK(!cuda_tier_defaults_early(make_sm89_24g_linux_topo(), false, true, true).auto_ple_direct);
        CHECK(!d_89p.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_89p).empty());

        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        const CudaTierDefaults d_96 = cuda_tier_defaults(make_linux96g_topo(), ctx_res, true);
        CHECK(!d_96.batch_partial_gdn_ro && !d_96.bulk_pin_cuda_agg_loan && d_96.vram_reserve_cap_mib == 0);
        CHECK(!d_96.win_persistent_mirror);
        CHECK(!d_96.win_tiered_cold_cache);
        CHECK(!d_96.cuda_bell_fast);
        CHECK(!d_96.auto_ple_direct);
        CHECK(!cuda_tier_defaults_early(make_linux96g_topo(), false, false, true).auto_ple_direct);
        CHECK(!d_96.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_96) == " coalesce_warm_unread_auto=1");
        const CudaTierDefaults d_89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true);
        CHECK(!d_89r.batch_partial_gdn_ro && !d_89r.bulk_pin_cuda_agg_loan && d_89r.vram_reserve_cap_mib == 0);
        CHECK(!d_89r.win_persistent_mirror);
        CHECK(!d_89r.win_tiered_cold_cache);
        CHECK(!d_89r.cuda_bell_fast);
        CHECK(!d_89r.auto_ple_direct);
        CHECK(d_89r.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_89r) ==
              " coalesce_warm_unread_auto=1 coalesce_shared_prefix_bco_auto=1");
        const CudaTierDefaults d_89r_off = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, false);
        CHECK(!d_89r_off.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_89r_off).empty());
        CudaTierContext ctx_89r_muse = ctx_res;
        ctx_89r_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_89r_muse = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_89r_muse, true);
        CHECK(!d_89r_muse.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_89r_muse) == " coalesce_warm_unread_auto=1");
        const CudaTierDefaults d_89r_early = cuda_tier_defaults_early(make_sm89_24g_linux_topo(), false, false, true);
        CHECK(!d_89r_early.batch_partial_gdn_ro && !d_89r_early.bulk_pin_cuda_agg_loan &&
              d_89r_early.vram_reserve_cap_mib == 0);
        CHECK(!d_89r_early.win_persistent_mirror);
        CHECK(!d_89r_early.win_tiered_cold_cache);
        CHECK(!d_89r_early.cuda_bell_fast);
        CHECK(!d_89r_early.auto_ple_direct);
        CHECK(!d_89r_early.coalesce_shared_prefix_bco_auto);

        CudaTierContext ctx_gb10 = ctx_res;
        ctx_gb10.is_muse_glimmer = true;
        const CudaTierDefaults d_gb10 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx_gb10, true);
        CHECK(!d_gb10.batch_partial_gdn_ro && !d_gb10.bulk_pin_cuda_agg_loan && d_gb10.vram_reserve_cap_mib == 0);
        CHECK(!d_gb10.win_persistent_mirror);
        CHECK(!d_gb10.win_tiered_cold_cache);
        CHECK(!d_gb10.cuda_bell_fast);
        CHECK(!d_gb10.auto_ple_direct);
        CHECK(!d_gb10.coalesce_shared_prefix_bco_auto);
        const CudaTierDefaults d_gb10_q4 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true);
        CHECK(!d_gb10_q4.batch_partial_gdn_ro && !d_gb10_q4.bulk_pin_cuda_agg_loan &&
              d_gb10_q4.vram_reserve_cap_mib == 0);
        CHECK(!d_gb10_q4.win_persistent_mirror);
        CHECK(!d_gb10_q4.win_tiered_cold_cache);
        CHECK(!d_gb10_q4.cuda_bell_fast);
        CHECK(!d_gb10_q4.auto_ple_direct);
        CHECK(!cuda_tier_defaults_early(make_sm121_gb10_topo(), false, false, true).auto_ple_direct);
        CHECK(!d_gb10_q4.coalesce_shared_prefix_bco_auto);
        CHECK(format_cuda_info_auto_flags(d_gb10_q4) == " coalesce_warm_unread_auto=1");

        // Verify auto-numbered sm120-96g-linux host-KV flat prefill, idx_pool_fp16_tc, and QSA prefill isolation:
        // ON strictly on sm120-96g-linux (!is_muse_glimmer && !dump && autotune), OFF on ALL other tiers.
        {
            constexpr size_t kBit =
                static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_flat_prefill);
            CudaTierDefaults d_hkf{};
            d_hkf.cuda_batch_hk_flat_prefill = true;
            const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_hkf);
            CHECK(words[0] == (uint64_t(1) << 11));
            CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
            CudaTierDefaults unp_hkf{};
            cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp_hkf);
            CHECK(defaults_equal(unp_hkf, d_hkf));
        }

        CHECK(d_96.cuda_batch_hk_flat_prefill && d_96.idx_pool_fp16_tc && !d_96.idx_pool_fp16);
        CHECK(d_96.cuda_qsa_decoupled_prefill && d_96.cuda_qsa_pair_nvfp4_f16pv &&
              d_96.cuda_qsa_pair_nvfp4_mxf4qk &&
              !d_96.cuda_qsa_pair_q8_f16pv && d_96.cuda_qsa_bscores_f16acc && d_96.cuda_qsa_score_bf16 &&
              d_96.cuda_qsa_score_l2_cap_mib == 0);
        const CudaTierDefaults d_96_off = cuda_tier_defaults(make_linux96g_topo(), ctx_res, false);
        CHECK(!d_96_off.cuda_batch_hk_flat_prefill && !d_96_off.idx_pool_fp16_tc && !d_96_off.idx_pool_fp16);
        CHECK(!d_96_off.cuda_qsa_decoupled_prefill && !d_96_off.cuda_qsa_pair_nvfp4_f16pv &&
              !d_96_off.cuda_qsa_pair_nvfp4_mxf4qk &&
              !d_96_off.cuda_qsa_pair_q8_f16pv && !d_96_off.cuda_qsa_bscores_f16acc && !d_96_off.cuda_qsa_score_bf16 &&
              d_96_off.cuda_qsa_score_l2_cap_mib == 0);
        CudaTierContext ctx_96_dump = ctx_res;
        ctx_96_dump.dump = true;
        const CudaTierDefaults d_96_dump = cuda_tier_defaults(make_linux96g_topo(), ctx_96_dump, true);
        CHECK(!d_96_dump.cuda_batch_hk_flat_prefill && !d_96_dump.idx_pool_fp16_tc && !d_96_dump.idx_pool_fp16);
        CHECK(!d_96_dump.cuda_qsa_decoupled_prefill && !d_96_dump.cuda_qsa_pair_nvfp4_f16pv &&
              !d_96_dump.cuda_qsa_pair_nvfp4_mxf4qk &&
              !d_96_dump.cuda_qsa_pair_q8_f16pv && !d_96_dump.cuda_qsa_bscores_f16acc && !d_96_dump.cuda_qsa_score_bf16 &&
              d_96_dump.cuda_qsa_score_l2_cap_mib == 0);
        CudaTierContext ctx_96_muse = ctx_res;
        ctx_96_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_96_muse = cuda_tier_defaults(make_linux96g_topo(), ctx_96_muse, true);
        CHECK(!d_96_muse.cuda_batch_hk_flat_prefill && !d_96_muse.idx_pool_fp16_tc && !d_96_muse.idx_pool_fp16);
        CHECK(!d_96_muse.cuda_qsa_decoupled_prefill && !d_96_muse.cuda_qsa_pair_nvfp4_f16pv &&
              !d_96_muse.cuda_qsa_pair_nvfp4_mxf4qk &&
              !d_96_muse.cuda_qsa_pair_q8_f16pv && !d_96_muse.cuda_qsa_bscores_f16acc && !d_96_muse.cuda_qsa_score_bf16 &&
              d_96_muse.cuda_qsa_score_l2_cap_mib == 0);
        // Verified Ada tiers graduate decoupled QSA prefill + FP16-acc PV (Q8 & NVFP4) + FP16-acc block_scores +
        // BF16 QSA score+Top-K + L2 cap (56/24 MiB), while keeping cuda_batch_hk_flat_prefill strictly OFF.
        CHECK(!d_89r.cuda_batch_hk_flat_prefill && d_89r.cuda_qsa_decoupled_prefill &&
              d_89r.cuda_qsa_pair_nvfp4_f16pv && d_89r.cuda_qsa_pair_q8_f16pv &&
              d_89r.cuda_qsa_bscores_f16acc && d_89r.cuda_qsa_score_bf16 && d_89r.cuda_qsa_score_l2_cap_mib == 56);
        CHECK(!d_89_16w.cuda_batch_hk_flat_prefill && d_89_16w.cuda_qsa_decoupled_prefill &&
              d_89_16w.cuda_qsa_pair_nvfp4_f16pv && d_89_16w.cuda_qsa_pair_q8_f16pv &&
              d_89_16w.cuda_qsa_bscores_f16acc && d_89_16w.cuda_qsa_score_bf16 && d_89_16w.cuda_qsa_score_l2_cap_mib == 24);
        CudaHwTopo base_topo{};
        base_topo.sm_major = 8;
        base_topo.sm_minor = 0;
        base_topo.sm_count = 108;
        base_topo.total_vram_bytes = 80 * kGiB;
        base_topo.host_ram_bytes = 128 * kGiB;
        const CudaTierDefaults d_base = cuda_tier_defaults(base_topo, ctx_res, true);
        // sm120-8g-wddm-32g graduates Wave-4 QSA/prefill/decode switches + paired Q8_0 f16pv + 24 MiB L2 cap
        // (!is_muse_glimmer && !dump && autotune), while keeping cuda_batch_hk_flat_prefill strictly OFF.
        CHECK(!d_w8.cuda_batch_hk_flat_prefill);
        CHECK(d_w8.cuda_qsa_decoupled_prefill);
        CHECK(d_w8.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d_w8.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d_w8.cuda_qsa_bscores_f16acc);
        CHECK(d_w8.cuda_qsa_score_bf16);
        CHECK(d_w8.cuda_qwen4_lazy_preload);
        CHECK(d_w8.wide_mmvq_cg_smemx);
        CHECK(d_w8.cuda_agg_bf16_r);
        CHECK(d_w8.cuda_qsa_pair_q8_f16pv && d_w8.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(!d_w8_off.cuda_qsa_pair_nvfp4_f16pv && !d_w8_off.cuda_qsa_pair_nvfp4_mxf4qk &&
              !d_w8_off.cuda_qsa_pair_q8_f16pv && d_w8_off.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_w8_off.cuda_qsa_decoupled_prefill && !d_w8_off.cuda_qsa_bscores_f16acc &&
              !d_w8_off.cuda_qsa_score_bf16 && !d_w8_off.cuda_qwen4_lazy_preload && !d_w8_off.wide_mmvq_cg_smemx);
        CHECK(!d_w8_off.cuda_agg_bf16_r);
        {
            CudaTierContext ctx_w8_dump = ctx_part;
            ctx_w8_dump.dump = true;
            const CudaTierDefaults d_w8_dump = cuda_tier_defaults(make_win8g_topo(), ctx_w8_dump, true);
            CHECK(!d_w8_dump.cuda_qsa_pair_nvfp4_f16pv && !d_w8_dump.cuda_qsa_pair_nvfp4_mxf4qk &&
                  !d_w8_dump.cuda_qsa_pair_q8_f16pv && d_w8_dump.cuda_qsa_score_l2_cap_mib == 0 &&
                  !d_w8_dump.cuda_qsa_decoupled_prefill && !d_w8_dump.cuda_qsa_bscores_f16acc &&
                  !d_w8_dump.cuda_qsa_score_bf16 && !d_w8_dump.cuda_qwen4_lazy_preload &&
                  !d_w8_dump.wide_mmvq_cg_smemx && !d_w8_dump.cuda_agg_bf16_r);
            CudaTierContext ctx_w8_muse = ctx_part;
            ctx_w8_muse.is_muse_glimmer = true;
            const CudaTierDefaults d_w8_muse = cuda_tier_defaults(make_win8g_topo(), ctx_w8_muse, true);
            CHECK(!d_w8_muse.cuda_qsa_pair_nvfp4_f16pv && !d_w8_muse.cuda_qsa_pair_nvfp4_mxf4qk &&
                  !d_w8_muse.cuda_qsa_pair_q8_f16pv && d_w8_muse.cuda_qsa_score_l2_cap_mib == 0 &&
                  !d_w8_muse.cuda_qsa_decoupled_prefill && !d_w8_muse.cuda_qsa_bscores_f16acc &&
                  !d_w8_muse.cuda_qsa_score_bf16 && !d_w8_muse.cuda_qwen4_lazy_preload &&
                  !d_w8_muse.wide_mmvq_cg_smemx && !d_w8_muse.cuda_agg_bf16_r);
        }
        // sm89-24g-linux-partial graduates decoupled QSA (L2=56), Q8_0 f16pv, bscores f16acc, score_bf16, and cuda_agg_bf16_r
        // while keeping cuda_batch_hk_flat_prefill and cuda_qsa_pair_nvfp4_f16pv strictly OFF.
        CHECK(!d_89p.cuda_batch_hk_flat_prefill);
        CHECK(d_89p.cuda_qsa_decoupled_prefill);
        CHECK(!d_89p.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d_89p.cuda_qsa_pair_q8_f16pv);
        CHECK(d_89p.cuda_qsa_bscores_f16acc);
        CHECK(d_89p.cuda_qsa_score_bf16);
        CHECK(d_89p.cuda_agg_bf16_r);
        CHECK(d_89p.cuda_qsa_score_l2_cap_mib == 56);
        // sm121-gb10-128g-uma non-Muse (!dump) graduates decoupled QSA (L2=24), paired Q8/NVFP4 f16pv + mxf4qk,
        // and bscores f16acc while keeping cuda_batch_hk_flat_prefill, cuda_qsa_score_bf16, and cuda_agg_bf16_r OFF.
        CHECK(!d_gb10_q4.cuda_batch_hk_flat_prefill);
        CHECK(d_gb10_q4.cuda_qsa_decoupled_prefill);
        CHECK(d_gb10_q4.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d_gb10_q4.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d_gb10_q4.cuda_qsa_pair_q8_f16pv);
        CHECK(d_gb10_q4.cuda_qsa_bscores_f16acc);
        CHECK(!d_gb10_q4.cuda_qsa_score_bf16);
        CHECK(!d_gb10_q4.cuda_agg_bf16_r);
        CHECK(d_gb10_q4.cuda_qsa_score_l2_cap_mib == 24);
        const CudaTierDefaults non_target_tiers[] = {
            d_w8_16, d_89r_early, d_gb10, d_base,
        };
        for (const auto& dt : non_target_tiers) {
            CHECK(!dt.cuda_batch_hk_flat_prefill);
            CHECK(!dt.cuda_qsa_decoupled_prefill);
            CHECK(!dt.cuda_qsa_pair_nvfp4_f16pv);
            CHECK(!dt.cuda_qsa_pair_q8_f16pv);
            CHECK(!dt.cuda_qsa_bscores_f16acc);
            CHECK(!dt.cuda_qsa_score_bf16);
            CHECK(!dt.cuda_agg_bf16_r);
            CHECK(dt.cuda_qsa_score_l2_cap_mib == 0);
        }
        CHECK(!d_96.cuda_agg_bf16_r);
        CHECK(!d_89r.cuda_agg_bf16_r);
        CHECK(d_89_16w.cuda_agg_bf16_r && d_89_16w.cuda_agg_win_outer == 65536 &&
              d_89_16w.cuda_agg_async_return && d_89_16w.cuda_agg_async_return_min_tokens == 32768);
    }
}

void test_cuda_bell_fast_policy() {
    cuda_bell_fast_override(-1);
    set_cuda_autotune_override_for_test(-1);
    reset_active_cuda_tier_defaults();

    // Baseline default is OFF everywhere.
    CHECK(!cuda_bell_fast_enabled());

    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;

    // Publish verified sm120-8g-wddm-32g tier: ON iff CUDA backend and autotune enabled.
    set_active_cuda_tier_defaults(cuda_tier_defaults(make_win8g_topo(), ctx_part, true));
    set_cuda_autotune_override_for_test(1);
#if TEST_CUDA_POLICY_ACTIVE
    CHECK(cuda_bell_fast_enabled());
#else
    CHECK(!cuda_bell_fast_enabled());
#endif

    // Atomic STRATA_CUDA_AUTOTUNE=0 rollback forces cuda_bell_fast_enabled() == false even while active snapshot has it true.
    set_cuda_autotune_override_for_test(0);
    CHECK(!cuda_bell_fast_enabled());

    // Explicit test overrides (0/1/-1): honored on CUDA, always false on non-CUDA.
    cuda_bell_fast_override(1);
#if TEST_CUDA_POLICY_ACTIVE
    CHECK(cuda_bell_fast_enabled());
#else
    CHECK(!cuda_bell_fast_enabled());
#endif
    set_cuda_autotune_override_for_test(1);
    cuda_bell_fast_override(0);
    CHECK(!cuda_bell_fast_enabled());
    cuda_bell_fast_override(-1);
#if TEST_CUDA_POLICY_ACTIVE
    CHECK(cuda_bell_fast_enabled());
#else
    CHECK(!cuda_bell_fast_enabled());
#endif

    // Verified sm89-16g-wddm-32g also enables cuda_bell_fast_enabled() on CUDA and rolls back under AUTOTUNE=0.
    {
        const CudaTierDefaults d_89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true);
        CHECK(d_89_16w.cuda_bell_fast);
        set_active_cuda_tier_defaults(d_89_16w);
#if TEST_CUDA_POLICY_ACTIVE
        CHECK(cuda_bell_fast_enabled());
#else
        CHECK(!cuda_bell_fast_enabled());
#endif
        set_cuda_autotune_override_for_test(0);
        CHECK(!cuda_bell_fast_enabled());
        set_cuda_autotune_override_for_test(1);
    }

    // All non-(sm120-8g-wddm-32g | sm89-16g-wddm-32g) tiers must keep cuda_bell_fast_enabled() == false.
    const CudaTierDefaults non_target[] = {
        cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true),  // sm120-8g-wddm-16g
        cuda_tier_defaults(make_linux96g_topo(), ctx_res, true),                          // sm120-96g-linux
        cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true),                    // sm89-24g-linux-resident
        cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true),                   // sm89-24g-linux-partial
        cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true),                        // sm121-gb10-128g-uma
        cuda_tier_defaults(make_win8g_topo(), ctx_part, false),                           // AUTOTUNE=0
        cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, false),                   // AUTOTUNE=0 (sm89-16g)
    };
    for (const auto& td : non_target) {
        CHECK(!td.cuda_bell_fast);
        set_active_cuda_tier_defaults(td);
        CHECK(!cuda_bell_fast_enabled());
    }

    cuda_bell_fast_override(-1);
    set_cuda_autotune_override_for_test(-1);
    reset_active_cuda_tier_defaults();
}

void test_flag_table_auto_bits_and_multiword() {
    namespace dtl = cuda_detail::detail;

    // 1. Fresh startup default state before any set_active_cuda_tier_defaults() write:
    //    must match CudaTierDefaults{} field-for-field (nvfp4_fast == true, all other bools false).
    const CudaTierDefaults baseline{};
    {
        const CudaTierDefaults init = active_cuda_tier_defaults();
        CHECK(defaults_equal(init, baseline));
        CHECK(init.nvfp4_fast);
        CHECK(count_active_cuda_tier_features(init) == 0);

        const dtl::CudaTierFlagWords base_words = dtl::pack_cuda_tier_flag_words(baseline);
        CHECK(base_words[0] == (uint64_t(1) << 11));
        for (size_t w = 1; w < dtl::kCudaTierFlagWords; ++w) {
            CHECK(base_words[w] == 0u);
        }

        dtl::ActiveCudaTierStore fresh_store{};
        CHECK(fresh_store.flag_words[0].load(std::memory_order_relaxed) == (uint64_t(1) << 11));
        for (size_t w = 1; w < dtl::kCudaTierFlagWords; ++w) {
            CHECK(fresh_store.flag_words[w].load(std::memory_order_relaxed) == 0u);
        }
    }

    // 2. Exhaustive single-bit & round-trip sweep over the entire auto-numbered kCudaTierBoolFlags table.
    //    Every live bool field in CudaTierDefaults (with retired legacy gap at bit 13)
    //    must map to its exact (word = bit / 64, offset = bit % 64) with zero collisions and zero omissions.
    static_assert(dtl::kCudaTierFlagCount >= 119u, "expected at least 119 logical flag slots (including retired bit 13)");
    static_assert(dtl::kCudaTierFlagCount == dtl::kCudaTierBoolFieldCount + 1u,
                  "logical flag slot count must equal live bool count + 1 retired gap");
    static_assert(dtl::kCudaTierFlagWords >= 3u, "flag storage must reserve at least 3 uint64_t words (192 bits)");
    static_assert(std::tuple_size<decltype(dtl::ActiveCudaTierStore::flag_words)>::value >= 3u,
                  "ActiveCudaTierStore::flag_words must hold at least 3 words");

    CudaTierDefaults all_false{};
    all_false.nvfp4_fast = false;
    CudaTierDefaults all_true = all_false;
    for (size_t i = 0; i < dtl::kCudaTierBoolFieldCount; ++i) {
        all_true.*(dtl::kCudaTierBoolFlags[i].member) = true;
    }

    // Build expected_full dynamically from kCudaTierFlagCount and reserved_legacy_13 so this test
    // never hardcodes a word-1 bit width or risks `uint64_t(1) << 64` UB across 64/128/192-bit boundaries.
    dtl::CudaTierFlagWords expected_full{};
    for (size_t bit_idx = 0; bit_idx < dtl::kCudaTierFlagCount; ++bit_idx) {
        if (bit_idx == static_cast<size_t>(dtl::CudaTierFlagBit::reserved_legacy_13)) continue;
        dtl::set_cuda_tier_flag_bit(expected_full, bit_idx);
    }

    {
        const dtl::CudaTierFlagWords zero_words = dtl::pack_cuda_tier_flag_words(all_false);
        for (size_t w = 0; w < dtl::kCudaTierFlagWords; ++w) {
            CHECK(zero_words[w] == 0u);
        }
        const dtl::CudaTierFlagWords full_words = dtl::pack_cuda_tier_flag_words(all_true);
        for (size_t w = 0; w < dtl::kCudaTierFlagWords; ++w) {
            CHECK(full_words[w] == expected_full[w]);
        }

        set_active_cuda_tier_defaults(all_true);
        CHECK(defaults_equal(active_cuda_tier_defaults(), all_true));
        set_active_cuda_tier_defaults(all_false);
        CHECK(defaults_equal(active_cuda_tier_defaults(), all_false));
    }

    for (size_t i = 0; i < dtl::kCudaTierBoolFieldCount; ++i) {
        const dtl::CudaTierBoolFlagDesc& desc = dtl::kCudaTierBoolFlags[i];
        const size_t bit_idx = static_cast<size_t>(desc.bit);
        const size_t word_idx = bit_idx / 64u;
        const size_t bit_off = bit_idx % 64u;

        CHECK(desc.member != nullptr);
        CHECK(desc.name != nullptr && desc.name[0] != '\0');
        CHECK(bit_idx < dtl::kCudaTierFlagCount);
        CHECK(bit_idx != static_cast<size_t>(dtl::CudaTierFlagBit::reserved_legacy_13));

        // 2a. Only desc.member == true (all other bools false): exactly (word_idx, bit_off) is set.
        CudaTierDefaults single = all_false;
        single.*(desc.member) = true;
        const dtl::CudaTierFlagWords words = dtl::pack_cuda_tier_flag_words(single);
        for (size_t w = 0; w < dtl::kCudaTierFlagWords; ++w) {
            const uint64_t expected = (w == word_idx) ? (uint64_t(1) << bit_off) : uint64_t(0);
            CHECK(words[w] == expected);
        }
        CHECK(dtl::pack_cuda_tier_flags(single) == words[0]);
        CHECK(dtl::pack_cuda_tier_flags_hi(single) == words[1]);

        // 2b. Unpack multi-word into inverted (all_true) struct proves every bit is explicitly written.
        CudaTierDefaults unp = all_true;
        dtl::unpack_cuda_tier_flag_words(words, unp);
        CHECK(defaults_equal(unp, single));

        // 2c. Backward-compatible word-scoped unpack isolation:
        //     unpack_cuda_tier_flags touches ONLY [0..63]; unpack_cuda_tier_flags_hi touches ONLY [64..127].
        CudaTierDefaults unp_lo = all_true;
        dtl::unpack_cuda_tier_flags(words[0], unp_lo);
        CudaTierDefaults unp_hi = all_true;
        dtl::unpack_cuda_tier_flags_hi(words[1], unp_hi);
        for (size_t j = 0; j < dtl::kCudaTierBoolFieldCount; ++j) {
            const size_t bj = static_cast<size_t>(dtl::kCudaTierBoolFlags[j].bit);
            const bool expect_lo = (bj < 64u) ? (j == i) : true;
            const bool expect_hi = (bj >= 64u && bj < 128u) ? (j == i) : true;
            CHECK((unp_lo.*(dtl::kCudaTierBoolFlags[j].member)) == expect_lo);
            CHECK((unp_hi.*(dtl::kCudaTierBoolFlags[j].member)) == expect_hi);
        }

        // 2d. Active store round-trip: desc.member == true and every other bool == false.
        set_active_cuda_tier_defaults(single);
        const CudaTierDefaults got = active_cuda_tier_defaults();
        CHECK(defaults_equal(got, single));
        CHECK(got.*(desc.member));
        for (size_t j = 0; j < dtl::kCudaTierBoolFieldCount; ++j) {
            if (j != i) CHECK(!(got.*(dtl::kCudaTierBoolFlags[j].member)));
        }

        // 2e. Flipping single field from baseline must register exactly 1 active feature.
        CudaTierDefaults flipped = baseline;
        flipped.*(desc.member) = !(flipped.*(desc.member));
        CHECK(count_active_cuda_tier_features(flipped) == 1);
    }

    // 3. Multi-word capacity, word 2 (bits 128..191), and >192-bit automatic word expansion.
    {
        CHECK(dtl::cuda_tier_flag_word_count(0u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(1u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(64u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(119u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(128u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(129u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(192u) == 3u);
        CHECK(dtl::cuda_tier_flag_word_count(193u) == 4u);
        CHECK(dtl::cuda_tier_flag_word_count(256u) == 4u);
        CHECK(dtl::cuda_tier_flag_word_count(257u) == 5u);

        // Exercise every bit 128..191 in word 2 of CudaTierFlagWords.
        for (size_t bit_idx = 128u; bit_idx < 192u; ++bit_idx) {
            dtl::CudaTierFlagWords w2{};
            dtl::set_cuda_tier_flag_bit(w2, bit_idx);
            CHECK(w2[0] == 0u);
            CHECK(w2[1] == 0u);
            CHECK(w2[2] == (uint64_t(1) << (bit_idx - 128u)));
            for (size_t probe = 0u; probe < 192u; ++probe) {
                CHECK(dtl::test_cuda_tier_flag_bit(w2, probe) == (probe == bit_idx));
            }
        }

        // Verify 4-word automatic expansion beyond 192 bits (bits 192..255 -> word 3).
        constexpr size_t kFourWords = dtl::cuda_tier_flag_word_count(193u);
        static_assert(kFourWords == 4u, "193 bits must auto-expand to 4 uint64_t words");
        std::array<uint64_t, kFourWords> w4{};
        dtl::set_cuda_tier_flag_bit(w4, 128u);
        dtl::set_cuda_tier_flag_bit(w4, 191u);
        dtl::set_cuda_tier_flag_bit(w4, 192u);
        dtl::set_cuda_tier_flag_bit(w4, 255u);
        CHECK(w4[0] == 0u && w4[1] == 0u);
        CHECK(w4[2] == ((uint64_t(1) << 0) | (uint64_t(1) << 63)));
        CHECK(w4[3] == ((uint64_t(1) << 0) | (uint64_t(1) << 63)));
        CHECK(dtl::test_cuda_tier_flag_bit(w4, 128u) && dtl::test_cuda_tier_flag_bit(w4, 191u));
        CHECK(dtl::test_cuda_tier_flag_bit(w4, 192u) && dtl::test_cuda_tier_flag_bit(w4, 255u));
        CHECK(!dtl::test_cuda_tier_flag_bit(w4, 127u) && !dtl::test_cuda_tier_flag_bit(w4, 193u));

        // Unpack immunity against all unassigned/retired bits (noise = ~expected_full across all words).
        dtl::CudaTierFlagWords noise{};
        for (size_t w = 0; w < dtl::kCudaTierFlagWords; ++w) {
            noise[w] = ~expected_full[w];
        }
        CudaTierDefaults unp_noise = all_true;
        dtl::unpack_cuda_tier_flag_words(noise, unp_noise);
        CHECK(defaults_equal(unp_noise, all_false));

        dtl::CudaTierFlagWords base_with_noise = dtl::pack_cuda_tier_flag_words(baseline);
        for (size_t w = 0; w < dtl::kCudaTierFlagWords; ++w) {
            base_with_noise[w] |= noise[w];
        }
        CudaTierDefaults unp_base = all_false;
        dtl::unpack_cuda_tier_flag_words(base_with_noise, unp_base);
        CHECK(defaults_equal(unp_base, baseline));

        // Instantiate word-2 unpack (must compile cleanly under -Wall -Wextra -Werror -Wpedantic
        // even when word 2 has zero assigned slots, and must never perturb fields outside word 2).
        {
            CudaTierDefaults w2_set = baseline;
            dtl::unpack_cuda_tier_flag_word<2>(~uint64_t(0), w2_set);
            CudaTierDefaults w2_clr = all_true;
            dtl::unpack_cuda_tier_flag_word<2>(uint64_t(0), w2_clr);
            for (size_t j = 0; j < dtl::kCudaTierBoolFieldCount; ++j) {
                const size_t bj = static_cast<size_t>(dtl::kCudaTierBoolFlags[j].bit);
                const auto mem = dtl::kCudaTierBoolFlags[j].member;
                if (bj >= 128u && bj < 192u) {
                    CHECK(w2_set.*mem);
                    CHECK(!(w2_clr.*mem));
                } else {
                    CHECK((w2_set.*mem) == (baseline.*mem));
                    CHECK((w2_clr.*mem) == (all_true.*mem));
                }
            }
        }

        // Direct atomic storage capacity check on ActiveCudaTierStore::flag_words[2] (word 2).
        dtl::ActiveCudaTierStore local_store{};
        const uint64_t masks[] = {
            uint64_t(1) << 0,   // logical bit 128
            uint64_t(1) << 31,  // logical bit 159
            uint64_t(1) << 63,  // logical bit 191
            ~uint64_t(0),       // all 64 bits of word 2
        };
        for (uint64_t mask : masks) {
            local_store.flag_words[2].store(mask, std::memory_order_relaxed);
            CHECK(local_store.flag_words[2].load(std::memory_order_relaxed) == mask);
            CHECK(local_store.flag_words[0].load(std::memory_order_relaxed) == (uint64_t(1) << 11));
            CHECK(local_store.flag_words[1].load(std::memory_order_relaxed) == 0u);
        }
    }

    reset_active_cuda_tier_defaults();
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
}

void test_sm89_nvfp4_solo_pb_ladder_and_draft_tolerance() {
    using namespace strata::poly::nvfp4_ada;
    constexpr uint64_t kMiB = uint64_t(1) << 20;

    // 1. Non-NVFP4 MTP draft layer tolerance: Qwen4-35B-A3B-MoE-NVFP4 has blk.0..39 type=40 (NVFP4)
    //    and blk.40 (MTP draft) type=13 (Q5_K). Checking prefill layers [0, 40) MUST pass!
    Nvfp4AdaMoeLayerDesc qwen4_layers[41]{};
    for (int il = 0; il < 40; ++il) {
        qwen4_layers[il] = Nvfp4AdaMoeLayerDesc{true, 40u, 40u, 40u, false, false, false, false};
    }
    qwen4_layers[40] = Nvfp4AdaMoeLayerDesc{true, 13u, 13u, 13u, false, false, false, false};  // Q5_K MTP draft
    CHECK(nvfp4_ada_prefill_moe_layers_ok(qwen4_layers, 41, 0, 40));
    // A non-NVFP4 / mixed / mxfp8_slots layer inside prefill range [0, 40) MUST fail.
    qwen4_layers[19].d_type = 13u;
    CHECK(!nvfp4_ada_prefill_moe_layers_ok(qwen4_layers, 41, 0, 40));
    qwen4_layers[19].d_type = 40u;
    qwen4_layers[19].mixed = true;
    CHECK(!nvfp4_ada_prefill_moe_layers_ok(qwen4_layers, 41, 0, 40));
    qwen4_layers[19].mixed = false;
    qwen4_layers[19].mxfp8_slots = true;
    CHECK(!nvfp4_ada_prefill_moe_layers_ok(qwen4_layers, 41, 0, 40));

    // 1b. nvfp4_ada_prompt_trim_eligible mirrors nvfp4_gpu_group_eligible (incl. down_scatter, pool, pruned, sticky latch).
    {
        Nvfp4AdaPromptTrimInputs t{};
        t.all_cached = true;
        t.ada_active = true;
        t.gpu_group_enabled = true;
        t.down_scatter_enabled = true;
        t.swiglu_fuse_enabled = true;
        t.card_route_ok = true;
        t.n_ff_exp = 512;
        t.n_embd = 2048;
        t.n_expert = 256;
        t.all_moe_layers_nvfp4_ok = true;
        CHECK(nvfp4_ada_prompt_trim_eligible(t));
        { auto x = t; x.down_scatter_enabled = false; CHECK(!nvfp4_ada_prompt_trim_eligible(x)); }
        { auto x = t; x.card_route_ok = false; CHECK(!nvfp4_ada_prompt_trim_eligible(x)); }
        { auto x = t; x.has_pool = true; CHECK(!nvfp4_ada_prompt_trim_eligible(x)); }
        { auto x = t; x.gpu_pruned = true; CHECK(!nvfp4_ada_prompt_trim_eligible(x)); }
        { auto x = t; x.trim_disabled = true; CHECK(!nvfp4_ada_prompt_trim_eligible(x)); }
    }

    // 2. Calibrated 2-tier 4096 -> 2048 -> 1024 solo prompt-batch ladder on RTX 4090D (24 GiB, Qwen4-35B NVFP4).
    //    Measured actual overhead (trimmed prompt_map + work + DenseTc + 278 MiB LM head + base):
    //      pb=4096: ~2,177 MiB (scatter=1); pb=2048: ~1,296 MiB (scatter=1).
    Nvfp4AdaSoloPbInputs pb{};
    CHECK(pb.min_headroom_bytes == (uint64_t(384) << 20));
    pb.is_sm89_24g_linux_resident_tier = true;
    pb.autotune_on = true;
    pb.prompt_batch_explicit = false;
    pb.current_prompt_batch = 1024;
    pb.max_context = 65536;
    pb.batch = 0;
    pb.dump = false;
    pb.split = false;
    pb.is_muse_glimmer = false;
    pb.has_external_drafter = false;
    pb.ada_nvfp4_will_be_active = true;
    pb.all_moe_layers_trim_eligible = true;
    pb.free_vram_bytes = 21376u * kMiB;           // observed post-dense free VRAM on 24G RTX 4090D
    pb.reserve_bytes = 832u * kMiB;               // default_reserve_mib(24G)=752 + 80 MiB post-cache audit
    pb.expert_vram_bytes = 17812u * kMiB;         // 10,496/10,496 resident experts
    pb.est_pb4096_overhead_bytes = 2177u * kMiB;  // calibrated 1,572 prompt_map + 130 work + 57 DenseTc + 278 LM + 140 base
    pb.est_pb2048_overhead_bytes = 1296u * kMiB;  // calibrated 822 prompt_map + 65 work + 31 DenseTc + 278 LM + 100 base

    // Available for kv + pb_oh = 21376 - 17812 - 832 - 384 = 2,348 MiB.
    // 16K q8_0 (209 MiB): 4096 needs 2386 > 2348 (avoids 9-expert eviction!), 2048 needs 1505 <= 2348 -> 2048!
    {
        auto p = pb;
        p.max_context = 16384;
        p.est_kv_total_bytes = 209u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
    }
    // 64K --kv q8_0 (849 MiB): 1296 + 849 = 2145 <= 2348 -> 2048 (0 evictions)
    pb.est_kv_total_bytes = 849u * kMiB;
    CHECK(resolve_nvfp4_ada_solo_prompt_batch(pb) == 2048);

    // 128K --kv nvfp4 (976 MiB): 1296 + 976 = 2272 <= 2348 -> 2048 (0 evictions)
    {
        auto p = pb;
        p.max_context = 131072;
        p.est_kv_total_bytes = 976u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
    }
    // 256K --kv nvfp4 (1860 MiB): 1296 + 1860 = 3156 > 2348 -> stays 1024 (0 evictions)
    {
        auto p = pb;
        p.max_context = 262144;
        p.est_kv_total_bytes = 1860u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
    }
    // Smaller model / larger headroom (free >= 2177 + kv + res + 384): promotes cleanly to 4096!
    {
        auto p = pb;
        p.expert_vram_bytes = 16500u * kMiB;
        p.est_kv_total_bytes = 849u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 4096);
    }
    // Exact min_headroom_bytes boundary: 1 byte below 4096 drops to 2048; 1 byte below 2048 drops to 1024.
    {
        auto p = pb;
        const uint64_t need4096 = p.reserve_bytes + p.expert_vram_bytes + p.est_kv_total_bytes +
                                  p.est_pb4096_overhead_bytes + p.min_headroom_bytes;
        const uint64_t need2048 = p.reserve_bytes + p.expert_vram_bytes + p.est_kv_total_bytes +
                                  p.est_pb2048_overhead_bytes + p.min_headroom_bytes;
        p.free_vram_bytes = need4096;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 4096);
        p.free_vram_bytes = need4096 - 1u;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
        p.free_vram_bytes = need2048;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
        p.free_vram_bytes = need2048 - 1u;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
    }
    // max_context == 2048 promotes 1024 -> 2048 (never 4096); max_context == 1024 stays 1024.
    {
        auto p = pb;
        p.max_context = 2048;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
        p.max_context = 1024;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
    }
    // 3-tier 4096 -> 3072 -> 2048 -> 1024 ladder when est_pb3072_overhead_bytes > 0 (post-trim calibrated).
    {
        auto p = pb;
        p.est_pb4096_overhead_bytes = 1780u * kMiB;
        p.est_pb3072_overhead_bytes = 1445u * kMiB;
        p.est_pb2048_overhead_bytes = 1110u * kMiB;
        p.est_kv_total_bytes = 500u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 4096);
        p.est_kv_total_bytes = 849u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 3072);
        p.est_kv_total_bytes = 1000u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
        p.est_kv_total_bytes = 1860u * kMiB;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
        p.est_kv_total_bytes = 500u * kMiB;
        p.max_context = 3072;
        CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 3072);
    }
    // Guards: batch > 0, explicit, autotune=0, external drafter, Muse, max-vram-mib 16384, est_kv==0 -> stay 1024.
    { auto p = pb; p.batch = 4; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.prompt_batch_explicit = true; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.autotune_on = false; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.has_external_drafter = true; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.is_muse_glimmer = true; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.free_vram_bytes = 13584u * kMiB; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.est_kv_total_bytes = 0u; CHECK(resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }

    // 2b. DenseTc on-the-fly G256 policy: strictly G=256 (G=128/32/1/0/-1 rejected), n >= 1024, Ada sm_89, autotune=1, !recording.
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, -1, true, 2048, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 0, true, 2048, 2048, 2048, false));
    CHECK(strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1024, 2048, 1024, false));
    CHECK(strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 2048, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 512, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1023, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 32, true, 2048, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 128, true, 2048, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 1, true, 2048, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(false, true, 256, true, 1024, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, false, 256, true, 1024, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, false, 1024, 2048, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1024, 2048, 2048, true));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1024, 128, 2048, false));
    CHECK(!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1024, 2048, 512, false));

    // 3. Fixed-head / expandable-tail prompt buffer layout invariance (prevents mid-layer scratch_batch_ shift
    //    when ensure_untrimmed_prompt_buffers() expands prompt_map_ after elastic-KV expert eviction).
    {
        constexpr size_t kCap = 4096u, kUsed = 8u, kRr = kCap * kUsed;
        constexpr size_t kEmbd = 2048u, kFfExp = 512u;
        const auto align256 = [](size_t x) noexcept { return ((x + 255u) / 256u) * 256u; };
        PromptBufferLayoutSpec spec{};
        spec.scratch_batch_bytes = 420u * kMiB + 128u;  // non-256B multiple to verify alignment
        spec.extra_bytes = 16u * kMiB;
        spec.hx_bytes = kRr * kFfExp * sizeof(float);   // 64 MiB
        spec.hf_bytes = kRr * sizeof(float);            // 128 KiB
        spec.mq2_bytes = dense_xq_bytes((int) kRr, (int) kFfExp);
        spec.mqu_bytes = 0;
        spec.mqx_bytes = dense_xq_bytes((int) kCap, 6144);
        spec.mq_full_bytes = dense_xq_bytes((int) kRr, (int) kEmbd);   // ~64.1 MiB
        spec.mq_trim_bytes = dense_xq_bytes((int) kCap, (int) kEmbd);  // ~8.0 MiB
        spec.gu_bytes = kRr * 2u * kFfExp * sizeof(float);             // 128 MiB
        spec.dx_bytes = kRr * kEmbd * sizeof(float);                   // 256 MiB

        const PromptBufferLayout full = compute_prompt_buffer_layout(spec, /*trim_ada=*/false, /*scatter_on=*/true);
        const PromptBufferLayout trim_sc = compute_prompt_buffer_layout(spec, /*trim_ada=*/true, /*scatter_on=*/true);
        const PromptBufferLayout trim_nosc = compute_prompt_buffer_layout(spec, /*trim_ada=*/true, /*scatter_on=*/false);

        CHECK(full.at[0] == 0u && trim_sc.at[0] == 0u && trim_nosc.at[0] == 0u);
        for (int i = 0; i <= 6; ++i) {
            CHECK(trim_sc.at[i] == full.at[i]);
            CHECK(trim_sc.sizes[i] == full.sizes[i]);
            CHECK(trim_nosc.at[i] == full.at[i]);
            CHECK(trim_nosc.sizes[i] == full.sizes[i]);
        }
        // mq_ start offset [7] is also invariant; only its tail grows in place, followed by gu_ [8] and dx_ [9].
        CHECK(trim_sc.at[7] == full.at[7]);
        CHECK(trim_nosc.at[7] == full.at[7]);
        CHECK(trim_sc.sizes[8] == 0u && trim_sc.sizes[9] == 0u);
        CHECK(trim_nosc.sizes[8] == 0u && trim_nosc.sizes[9] == spec.dx_bytes);

        const size_t saved_sc =
            align256(spec.gu_bytes) + align256(spec.dx_bytes) +
            (align256(spec.mq_full_bytes) - align256(spec.mq_trim_bytes));
        const size_t saved_nosc =
            align256(spec.gu_bytes) + (align256(spec.mq_full_bytes) - align256(spec.mq_trim_bytes));
        CHECK(trim_sc.total + saved_sc == full.total);
        CHECK(trim_nosc.total + saved_nosc == full.total);
        CHECK(saved_sc >= 440u * kMiB);
    }
}

void test_sm120_batch_hk_seg_graduation() {
    const CudaTierDefaults baseline{};
    const CudaHwTopo t96 = make_linux96g_topo();

    // 1. Positive activation strictly on sm120-96g-linux && !is_muse_glimmer && !dump && kv_block_cache && batch > 0.
    CudaTierContext ctx_on{};
    ctx_on.all_cached = true;
    ctx_on.split = false;
    ctx_on.dump = false;
    ctx_on.is_muse_glimmer = false;
    ctx_on.kv_block_cache = true;
    ctx_on.batch = 64;
    ctx_on.free_vram_bytes = 20 * kGiB;

    const CudaTierDefaults d_on = cuda_tier_defaults(t96, ctx_on, /*autotune=*/true);
    CHECK(d_on.cuda_batch_hk_seg);
    CHECK(d_on.idx_pool_fp16);
    CHECK(d_on.idx_pool_fp16_tc);
    CHECK(d_on.cuda_hk_regslab_ple_mlock);
    CHECK(d_on.cuda_batch_df2_wide_slots == 32);
    CHECK(count_active_cuda_tier_features(d_on) == 75);

    // batch == 1 boundary also enables cuda_batch_hk_seg + idx_pool_fp16 + cuda_hk_regslab_ple_mlock
    // (wide batch DF2 stays 0 for batch < 4).
    {
        CudaTierContext ctx_b1 = ctx_on;
        ctx_b1.batch = 1;
        const CudaTierDefaults d_b1 = cuda_tier_defaults(t96, ctx_b1, true);
        CHECK(d_b1.cuda_batch_hk_seg);
        CHECK(d_b1.idx_pool_fp16);
        CHECK(d_b1.idx_pool_fp16_tc);
        CHECK(d_b1.cuda_hk_regslab_ple_mlock);
        CHECK(d_b1.cuda_batch_df2_wide_slots == 0);
        CHECK(count_active_cuda_tier_features(d_b1) == 74);
    }

    // Auto-numbered cuda_batch_hk_seg, idx_pool_fp16, and cuda_hk_regslab_ple_mlock bits toggle cleanly
    // vs kv_block_cache == false.
    CudaTierContext ctx_no_kvbc = ctx_on;
    ctx_no_kvbc.kv_block_cache = false;
    const CudaTierDefaults d_no_kvbc = cuda_tier_defaults(t96, ctx_no_kvbc, true);
    CHECK(!d_no_kvbc.cuda_batch_hk_seg);
    CHECK(!d_no_kvbc.idx_pool_fp16);
    CHECK(d_no_kvbc.idx_pool_fp16_tc);
    CHECK(!d_no_kvbc.cuda_hk_regslab_ple_mlock);
    CHECK(d_no_kvbc.cuda_batch_df2_wide_slots == 32);
    CHECK(count_active_cuda_tier_features(d_no_kvbc) == 72);
    {
        constexpr size_t kBitSeg = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_seg);
        constexpr size_t kBitF16 = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::idx_pool_fp16);
        constexpr size_t kBitReg = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_regslab_ple_mlock);
        const auto words_on = cuda_detail::detail::pack_cuda_tier_flag_words(d_on);
        const auto words_off = cuda_detail::detail::pack_cuda_tier_flag_words(d_no_kvbc);
        for (size_t w = 0; w < cuda_detail::detail::kCudaTierFlagWords; ++w) {
            uint64_t expected_xor = 0u;
            if (w == kBitSeg / 64u) expected_xor |= (uint64_t(1) << (kBitSeg % 64u));
            if (w == kBitF16 / 64u) expected_xor |= (uint64_t(1) << (kBitF16 % 64u));
            if (w == kBitReg / 64u) expected_xor |= (uint64_t(1) << (kBitReg % 64u));
            CHECK((words_on[w] ^ words_off[w]) == expected_xor);
        }
        CHECK(cuda_detail::detail::test_cuda_tier_flag_bit(words_on, kBitSeg));
        CHECK(!cuda_detail::detail::test_cuda_tier_flag_bit(words_off, kBitSeg));
        CHECK(cuda_detail::detail::test_cuda_tier_flag_bit(words_on, kBitF16));
        CHECK(!cuda_detail::detail::test_cuda_tier_flag_bit(words_off, kBitF16));
        CHECK(cuda_detail::detail::test_cuda_tier_flag_bit(words_on, kBitReg));
        CHECK(!cuda_detail::detail::test_cuda_tier_flag_bit(words_off, kBitReg));
    }

    // Active runtime defaults round-trip and reset.
    set_active_cuda_tier_defaults(d_on);
    const CudaTierDefaults active_got = active_cuda_tier_defaults();
    CHECK(active_got.cuda_batch_hk_seg);
    CHECK(defaults_equal(active_got, d_on));
    reset_active_cuda_tier_defaults();
    CHECK(!active_cuda_tier_defaults().cuda_batch_hk_seg);

    // 2. Gating negatives on sm120-96g-linux.
    {
        CudaTierContext ctx_b0 = ctx_on;
        ctx_b0.batch = 0;
        const CudaTierDefaults d_b0 = cuda_tier_defaults(t96, ctx_b0, true);
        CHECK(!d_b0.cuda_batch_hk_seg);
        CHECK(count_active_cuda_tier_features(d_b0) == 71);

        CudaTierContext ctx_bneg = ctx_on;
        ctx_bneg.batch = -1;
        CHECK(!cuda_tier_defaults(t96, ctx_bneg, true).cuda_batch_hk_seg);

        CudaTierContext ctx_muse = ctx_on;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, ctx_muse, true).cuda_batch_hk_seg);

        CudaTierContext ctx_dump = ctx_on;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(t96, ctx_dump, true).cuda_batch_hk_seg);

        const CudaTierDefaults d_auto_off = cuda_tier_defaults(t96, ctx_on, /*autotune=*/false);
        CHECK(!d_auto_off.cuda_batch_hk_seg);
        CHECK(defaults_equal(d_auto_off, baseline));

        CudaTierContext ctx_split = ctx_on;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(t96, ctx_split, true).cuda_batch_hk_seg);

        CudaTierContext ctx_part = ctx_on;
        ctx_part.all_cached = false;
        CHECK(!cuda_tier_defaults(t96, ctx_part, true).cuda_batch_hk_seg);

        const CudaTierDefaults d_early =
            cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, false, -1, -1, /*batch=*/64,
                                     /*kv_block_cache=*/true);
        CHECK(!d_early.cuda_batch_hk_seg);
    }

    // 3. Verified sm89-24g-linux-resident only: cuda_batch_hk_seg ON; sm89-24g-linux-partial stays strictly OFF.
    {
        const CudaHwTopo t89 = make_sm89_24g_linux_topo();
        CudaTierContext ctx_part_on = ctx_on;
        ctx_part_on.all_cached = false;

        // Settled: both resident and partial unlock batch host-KV DFlash2 (dual-bell hybrid cold split
        // eliminates partial R=17..31 fallback); wide_slots stays resident-only (0 on partial).
        const CudaTierDefaults d89_res = cuda_tier_defaults(t89, ctx_on, true);
        const CudaTierDefaults d89_part = cuda_tier_defaults(t89, ctx_part_on, true);
        CHECK(d89_res.cuda_batch_hk_seg);
        CHECK(d89_res.cuda_batch_df2_wide_slots == 16);
        CHECK(d89_part.cuda_batch_hk_seg);
        CHECK(d89_part.cuda_batch_df2_wide_slots == 0);

        // Early defaults stay consistent at load time (load_drafter / alloc_step_ro_verify).
        const CudaTierDefaults e89_res =
            cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, false, -1, -1, /*batch=*/4,
                                     /*kv_block_cache=*/true);
        const CudaTierDefaults e89_part =
            cuda_tier_defaults_early(t89, false, true, true, true, false, false, false, false, -1, -1, /*batch=*/4,
                                     /*kv_block_cache=*/true);
        CHECK(e89_res.cuda_batch_hk_seg && e89_res.cuda_batch_df2_wide_slots == 16);
        CHECK(e89_part.cuda_batch_hk_seg && e89_part.cuda_batch_df2_wide_slots == 0);

        // Negatives on sm89-24g-linux-resident: batch=0, !kv_block_cache, Muse, dump, split, autotune=false.
        CudaTierContext ctx_r_b0 = ctx_on;
        ctx_r_b0.batch = 0;
        CHECK(!cuda_tier_defaults(t89, ctx_r_b0, true).cuda_batch_hk_seg);
        CudaTierContext ctx_r_nokv = ctx_on;
        ctx_r_nokv.kv_block_cache = false;
        CHECK(!cuda_tier_defaults(t89, ctx_r_nokv, true).cuda_batch_hk_seg);
        CHECK(!cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, false, -1, -1, /*batch=*/4,
                                        /*kv_block_cache=*/false)
                   .cuda_batch_hk_seg);
        CudaTierContext ctx_r_muse = ctx_on;
        ctx_r_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t89, ctx_r_muse, true).cuda_batch_hk_seg);
        CudaTierContext ctx_r_dump = ctx_on;
        ctx_r_dump.dump = true;
        CHECK(!cuda_tier_defaults(t89, ctx_r_dump, true).cuda_batch_hk_seg);
        CudaTierContext ctx_r_split = ctx_on;
        ctx_r_split.split = true;
        CHECK(!cuda_tier_defaults(t89, ctx_r_split, true).cuda_batch_hk_seg);
        CHECK(!cuda_tier_defaults(t89, ctx_on, false).cuda_batch_hk_seg);
        CHECK(defaults_equal(cuda_tier_defaults(t89, ctx_on, false), baseline));

        // Cross-tier isolation: every other verified & unmeasured tier stays false even with kv_block_cache=true, batch=64.
        // sm89-16g-wddm-32g
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part_on, true).cuda_batch_hk_seg);
        // sm120-8g-wddm-32g & sm120-8g-wddm-16g
        CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part_on, true).cuda_batch_hk_seg);
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part_on, true, /*low_ram_opt_in=*/true)
                   .cuda_batch_hk_seg);
        // sm121-gb10-128g-uma (Qwen4 & Muse)
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_on, true).cuda_batch_hk_seg);
        CudaTierContext ctx_gb10_muse = ctx_on;
        ctx_gb10_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_gb10_muse, true).cuda_batch_hk_seg);
        // Unmeasured sm_90 and sm_100 (resident & partial)
        for (auto [maj, min, vram] : std::vector<std::tuple<int, int, uint64_t>>{
                 {9, 0, 80 * kGiB}, {10, 0, 96 * kGiB}}) {
            CudaHwTopo tu = make_linux96g_topo(vram);
            tu.sm_major = maj;
            tu.sm_minor = min;
            CHECK(!cuda_tier_defaults(tu, ctx_on, true).cuda_batch_hk_seg);
            CHECK(!cuda_tier_defaults(tu, ctx_part_on, true).cuda_batch_hk_seg);
        }
    }

    // 4. Full 18-case truth table for resolve_cuda_batch_hk_seg_enabled(ov, env_tri, tier_def).
    {
        int cases = 0;
        for (int ov : {-1, 0, 1}) {
            for (int env_tri : {-1, 0, 1}) {
                for (bool tier_def : {false, true}) {
                    const bool expected = (ov >= 0) ? (ov != 0) : ((env_tri >= 0) ? (env_tri != 0) : tier_def);
                    CHECK(resolve_cuda_batch_hk_seg_enabled(ov, env_tri, tier_def) == expected);
                    ++cases;
                }
            }
        }
        CHECK(cases == 18);
    }
}

void test_sm120_96g_moe_nvfp4_graduation() {
    // Pure synthetic CudaHwTopo fixtures (never depends on build host live GPU).
    const CudaTierDefaults baseline{};
    const CudaHwTopo t96 = make_linux96g_topo();

    CudaTierContext ctx_q4{};
    ctx_q4.all_cached = true;
    ctx_q4.split = false;
    ctx_q4.dump = false;
    ctx_q4.is_muse_glimmer = false;
    ctx_q4.free_vram_bytes = 20 * kGiB;

    // 1. Positive activation strictly on sm120-96g-linux Qwen4 (!is_muse_glimmer && !dump) — settled & early.
    const CudaTierDefaults d_settled = cuda_tier_defaults(t96, ctx_q4, /*autotune=*/true);
    CHECK(d_settled.cuda_moe_nvfp4);
    CHECK(d_settled.cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(d_settled.cuda_qsa_score_bf16);
    CHECK(d_settled.cuda_moe_kquant_tc);
    CHECK(count_active_cuda_tier_features(d_settled) == 71);

    const CudaTierDefaults d_early = cuda_tier_defaults_early(
        t96, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
        /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/false,
        /*kv_nvfp4=*/false, /*dump=*/false);
    CHECK(d_early.cuda_moe_nvfp4);
    CHECK(count_active_cuda_tier_features(d_early) == 16);

    // Active runtime defaults round-trip and reset.
    set_active_cuda_tier_defaults(d_early);
    CHECK(active_cuda_tier_defaults().cuda_moe_nvfp4);
    set_active_cuda_tier_defaults(d_settled);
    CHECK(active_cuda_tier_defaults().cuda_moe_nvfp4);
    reset_active_cuda_tier_defaults();
    CHECK(!active_cuda_tier_defaults().cuda_moe_nvfp4);

    // 2. Gating negatives on sm120-96g-linux: dump=true, is_muse_glimmer=true, partial cache, split.
    {
        CudaTierContext ctx_dump = ctx_q4;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(t96, ctx_dump, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, /*dump=*/true)
                   .cuda_moe_nvfp4);

        CudaTierContext ctx_muse = ctx_q4;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, ctx_muse, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, false, false, /*is_muse_glimmer=*/true, false, false)
                   .cuda_moe_nvfp4);

        CudaTierContext ctx_part = ctx_q4;
        ctx_part.all_cached = false;
        CHECK(!cuda_tier_defaults(t96, ctx_part, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(t96, false, /*partial_cache_expected=*/true, true).cuda_moe_nvfp4);

        CudaTierContext ctx_split = ctx_q4;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(t96, ctx_split, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(t96, /*split=*/true, false, true).cuda_moe_nvfp4);
    }

    // 3. Rollback controls: STRATA_CUDA_AUTOTUNE=0 (settled & early) and STRATA_POLY_CUDA_MOE_NVFP4=0.
    {
        const CudaTierDefaults d_off = cuda_tier_defaults(t96, ctx_q4, /*autotune=*/false);
        const CudaTierDefaults de_off = cuda_tier_defaults_early(t96, false, false, /*autotune=*/false);
        CHECK(!d_off.cuda_moe_nvfp4);
        CHECK(!de_off.cuda_moe_nvfp4);
        CHECK(defaults_equal(d_off, baseline));
        CHECK(defaults_equal(de_off, baseline));

        // Verify env parser & precision log suppression for STRATA_POLY_CUDA_MOE_NVFP4=0 / false.
        CHECK(parse_optional_bool_str("0") == 0);
        CHECK(parse_optional_bool_str("false") == 0);
        CHECK(parse_optional_bool_str("1") == 1);
        CHECK(parse_optional_bool_str(nullptr) == -1);
        auto env_off = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_CUDA_MOE_NVFP4") == 0 ? "0" : nullptr;
        };
        auto env_none = [](const char*) noexcept -> const char* { return nullptr; };
        CHECK(format_cuda_tier_precision_switches(d_settled, env_none).find("cuda_moe_nvfp4") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_settled, env_off).find("cuda_moe_nvfp4") == std::string::npos);
    }

    // 4. Zero extrapolation on all non-graduated tiers (settled & early).
    {
        CudaTierContext ctx_part = ctx_q4;
        ctx_part.all_cached = false;

        // sm120-8g-wddm-32g
        const CudaHwTopo w8_32 = make_win8g_topo();
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults(w8_32, ctx_q4, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(w8_32, false, false, true).cuda_moe_nvfp4);

        // sm120-8g-wddm-16g
        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults(w8_16, ctx_q4, true, /*low_ram_opt_in=*/true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(w8_16, false, true, true, true, /*low_ram_opt_in=*/true).cuda_moe_nvfp4);

        // sm89-24g-linux (resident & partial)
        const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
        CHECK(!cuda_tier_defaults(s89_24, ctx_q4, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults(s89_24, ctx_part, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true).cuda_moe_nvfp4);

        // sm89-16g-wddm
        const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
        CHECK(!cuda_tier_defaults(s89_16, ctx_part, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults(s89_16, ctx_q4, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(s89_16, false, true, true).cuda_moe_nvfp4);
        CHECK(!cuda_tier_defaults_early(s89_16, false, false, true).cuda_moe_nvfp4);

        // Unmeasured VRAM / SM tiers
        for (uint64_t vram : {32 * kGiB, 64 * kGiB, 79 * kGiB}) {
            const CudaHwTopo t_small = make_linux96g_topo(vram);
            CHECK(!cuda_tier_defaults(t_small, ctx_q4, true).cuda_moe_nvfp4);
            CHECK(!cuda_tier_defaults_early(t_small, false, false, true).cuda_moe_nvfp4);
        }
    }
}

void test_sm89_wide_mmvq_cg_smemx_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

    // 1. Positive activation strictly on sm89-24g-linux-resident (Qwen4 & Muse) and sm89-16g-wddm-32g.
    {
        CudaTierContext ctx_res_qwen{};
        ctx_res_qwen.all_cached = true;
        ctx_res_qwen.free_vram_bytes = 6 * kGiB;
        const CudaTierDefaults d_rq = cuda_tier_defaults(s89_24, ctx_res_qwen, true);
        CHECK(d_rq.wide_mmvq_cg_smemx);
        // Zero-ULP bit-exact: must NOT appear in precision switches.
        CHECK(format_cuda_tier_precision_switches(d_rq, [](const char*) -> const char* { return nullptr; })
                  .find("cg_smemx") == std::string::npos);

        CudaTierContext ctx_res_muse = ctx_res_qwen;
        ctx_res_muse.is_muse_glimmer = true;
        CHECK(cuda_tier_defaults(s89_24, ctx_res_muse, true).wide_mmvq_cg_smemx);
        CHECK(cuda_tier_defaults_early(s89_24, false, false, true, false, false, true, false, false)
                  .wide_mmvq_cg_smemx);

        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;
        CHECK(cuda_tier_defaults(s89_16, ctx_part, true).wide_mmvq_cg_smemx);
        CudaTierContext ctx_part_muse = ctx_part;
        ctx_part_muse.is_muse_glimmer = true;
        CHECK(cuda_tier_defaults(s89_16, ctx_part_muse, true).wide_mmvq_cg_smemx);
    }

    // 2. Atomic rollback on --dump, STRATA_CUDA_AUTOTUNE=0, and split=true.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 6 * kGiB;
        CudaTierContext ctx_dump = ctx_res;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_dump, true).wide_mmvq_cg_smemx);
        ctx_dump.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_dump, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true, false, false, true, false, true)
                   .wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, false).wide_mmvq_cg_smemx);
        CudaTierContext ctx_split = ctx_res;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_split, true).wide_mmvq_cg_smemx);

        CudaTierContext ctx_w16_dump{};
        ctx_w16_dump.all_cached = false;
        ctx_w16_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_w16_dump, true).wide_mmvq_cg_smemx);
        CudaTierContext ctx_w16_part{};
        ctx_w16_part.all_cached = false;
        CHECK(!cuda_tier_defaults(s89_16, ctx_w16_part, false).wide_mmvq_cg_smemx);
    }

    // 3. Zero extrapolation: strictly OFF on every other tier and unmeasured GPUs.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;
        CudaTierContext ctx_res_muse = ctx_res;
        ctx_res_muse.is_muse_glimmer = true;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;

        // sm89-24g-linux-partial graduated wide_mmvq_cg_smemx strictly under !is_muse_glimmer && !dump;
        // early defaults, Muse, and --dump all stay OFF.
        CHECK(cuda_tier_defaults(s89_24, ctx_part, true).wide_mmvq_cg_smemx);
        CudaTierContext ctx_part_muse = ctx_part;
        ctx_part_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_part_muse, true).wide_mmvq_cg_smemx);
        CudaTierContext ctx_part_dump = ctx_part;
        ctx_part_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_part_dump, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true).wide_mmvq_cg_smemx);

        // sm120-96g-linux (Qwen4 & Muse)
        const CudaHwTopo t96 = make_linux96g_topo();
        CHECK(!cuda_tier_defaults(t96, ctx_res, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(t96, ctx_res_muse, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, false, false, true).wide_mmvq_cg_smemx);

        // sm120-8g-wddm: 32g graduated wide_mmvq_cg_smemx strictly under !is_muse_glimmer && !dump;
        // 16g, Muse, --dump, AUTOTUNE=0, and early defaults stay OFF.
        const CudaHwTopo w8_32 = make_win8g_topo(8 * kGiB, 32 * kGiB);
        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(cuda_tier_defaults(w8_32, ctx_part, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part_muse, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part_dump, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, false).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true).wide_mmvq_cg_smemx);

        // sm121-gb10-128g-uma (Qwen4 & Muse)
        const CudaHwTopo gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(gb10, ctx_res, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults(gb10, ctx_res_muse, true).wide_mmvq_cg_smemx);
        CHECK(!cuda_tier_defaults_early(gb10, false, false, true, false, false, true).wide_mmvq_cg_smemx);

        // Unmeasured Ada workstation/datacenter cards (L4=58 SMs, RTX 4500 Ada=60 SMs) & Ampere sm_86
        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_res, true).wide_mmvq_cg_smemx);
        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_res, true).wide_mmvq_cg_smemx);
    }

    // 4. Bit-slot word-2 bit 2 pack/unpack and seqlock snapshot round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::wide_mmvq_cg_smemx);
        static_assert(kBit == 130u && kBit / 64u == 2u && kBit % 64u == 2u,
                      "wide_mmvq_cg_smemx must auto-number to word 2 bit 2 (logical bit 130)");
        CudaTierDefaults d_only{};
        d_only.wide_mmvq_cg_smemx = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 2));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().wide_mmvq_cg_smemx);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().wide_mmvq_cg_smemx);
    }
}

void test_sm89_q8_ldsm_pipe_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

    // 1. Positive activation strictly on verified sm89-24g-linux-resident settled !dump.
    {
        CudaTierContext ctx_res_qwen{};
        ctx_res_qwen.all_cached = true;
        ctx_res_qwen.free_vram_bytes = 6 * kGiB;
        const CudaTierDefaults d_rq = cuda_tier_defaults(s89_24, ctx_res_qwen, true);
        CHECK(d_rq.cuda_q8_ldsm_pipe);
        // Zero-ULP bit-exact: must NOT appear in precision switches.
        CHECK(format_cuda_tier_precision_switches(d_rq, [](const char*) -> const char* { return nullptr; })
                  .find("ldsm_pipe") == std::string::npos);

        CudaTierContext ctx_res_muse = ctx_res_qwen;
        ctx_res_muse.is_muse_glimmer = true;
        CHECK(cuda_tier_defaults(s89_24, ctx_res_muse, true).cuda_q8_ldsm_pipe);

        // Settled tier only: early defaults stay OFF for both Qwen4 and Muse.
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true, false, false, false, false, false)
                   .cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true, false, false, true, false, false)
                   .cuda_q8_ldsm_pipe);
    }

    // 2. Atomic rollback on --dump, STRATA_CUDA_AUTOTUNE=0, and split=true.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 6 * kGiB;
        CudaTierContext ctx_dump = ctx_res;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_dump, true).cuda_q8_ldsm_pipe);
        ctx_dump.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_dump, true).cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, false).cuda_q8_ldsm_pipe);
        CudaTierContext ctx_split = ctx_res;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_split, true).cuda_q8_ldsm_pipe);
    }

    // 3. Zero extrapolation: strictly OFF on every other tier and unmeasured GPUs.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;
        CudaTierContext ctx_res_muse = ctx_res;
        ctx_res_muse.is_muse_glimmer = true;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;

        // sm89-24g-linux-partial stays strictly OFF
        CHECK(!cuda_tier_defaults(s89_24, ctx_part, true).cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true).cuda_q8_ldsm_pipe);

        // sm89-16g-wddm-32g stays strictly OFF (unmeasured on 4060 Ti 16G)
        CHECK(!cuda_tier_defaults(s89_16, ctx_part, true).cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults(s89_16, ctx_res, true).cuda_q8_ldsm_pipe);

        // sm120-96g-linux (Qwen4 & Muse)
        const CudaHwTopo t96 = make_linux96g_topo();
        CHECK(!cuda_tier_defaults(t96, ctx_res, true).cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults(t96, ctx_res_muse, true).cuda_q8_ldsm_pipe);

        // sm120-8g-wddm (32g & 16g)
        const CudaHwTopo w8_32 = make_win8g_topo(32 * kGiB);
        const CudaHwTopo w8_16 = make_win8g_topo(16 * kGiB);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, true).cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true).cuda_q8_ldsm_pipe);

        // sm121-gb10-128g-uma (Qwen4 & Muse)
        const CudaHwTopo gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(gb10, ctx_res, true).cuda_q8_ldsm_pipe);
        CHECK(!cuda_tier_defaults(gb10, ctx_res_muse, true).cuda_q8_ldsm_pipe);

        // Unmeasured Ada workstation/datacenter cards (L4=58 SMs) & Ampere sm_86
        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_res, true).cuda_q8_ldsm_pipe);
        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_res, true).cuda_q8_ldsm_pipe);
    }

    // 4. Bit-slot word-2 bit 5 (logical bit 133) pack/unpack and seqlock snapshot round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe);
        static_assert(kBit == 133u && kBit / 64u == 2u && kBit % 64u == 5u,
                      "cuda_q8_ldsm_pipe must auto-number to word 2 bit 5 (logical bit 133)");
        CudaTierDefaults d_only{};
        d_only.cuda_q8_ldsm_pipe = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 5));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_q8_ldsm_pipe);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_q8_ldsm_pipe);
    }
}

void test_sm89_gr_up_mbarrier_overlap_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

    // 1. Positive activation strictly on settled sm89-24g-linux-resident and sm89-16g-wddm-32g (!Muse, !dump).
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 6 * kGiB;
        const CudaTierDefaults d_rq = cuda_tier_defaults(s89_24, ctx_res, true);
        CHECK(d_rq.cuda_gr_up_mbarrier_overlap);

        CudaTierContext ctx_w16{};
        ctx_w16.all_cached = false;
        ctx_w16.free_vram_bytes = 4 * kGiB;
        const CudaTierDefaults d_w16 = cuda_tier_defaults(s89_16, ctx_w16, true);
        CHECK(d_w16.cuda_gr_up_mbarrier_overlap);
    }

    // 2. Atomic rollback on Muse-Glimmer, --dump, STRATA_CUDA_AUTOTUNE=0, split=true, and early defaults.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 6 * kGiB;
        CudaTierContext ctx_muse = ctx_res;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_muse, true).cuda_gr_up_mbarrier_overlap);
        CudaTierContext ctx_dump = ctx_res;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_dump, true).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, false).cuda_gr_up_mbarrier_overlap);
        CudaTierContext ctx_split = ctx_res;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_split, true).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true).cuda_gr_up_mbarrier_overlap);

        CudaTierContext ctx_w16{};
        ctx_w16.all_cached = false;
        CudaTierContext ctx_w16_muse = ctx_w16;
        ctx_w16_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_w16_muse, true).cuda_gr_up_mbarrier_overlap);
        CudaTierContext ctx_w16_dump = ctx_w16;
        ctx_w16_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_w16_dump, true).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults(s89_16, ctx_w16, false).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults_early(s89_16, false, true, true).cuda_gr_up_mbarrier_overlap);
    }

    // 3. Zero extrapolation: strictly OFF on every other tier and unmeasured GPUs.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;

        CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults(make_win8g_topo(32 * kGiB), ctx_part, true).cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults(make_win8g_topo(16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true)
                   .cuda_gr_up_mbarrier_overlap);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_gr_up_mbarrier_overlap);
        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_res, true).cuda_gr_up_mbarrier_overlap);
        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_res, true).cuda_gr_up_mbarrier_overlap);
    }

    // 4. Bit-slot word-2 bit 7 (logical bit 135) pack/unpack and seqlock snapshot round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_gr_up_mbarrier_overlap);
        static_assert(kBit == 135u && kBit / 64u == 2u && kBit % 64u == 7u,
                      "cuda_gr_up_mbarrier_overlap must auto-number to word 2 bit 7 (logical bit 135)");
        CudaTierDefaults d_only{};
        d_only.cuda_gr_up_mbarrier_overlap = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 7));
        CudaTierDefaults unp{};
        cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
        CHECK(defaults_equal(unp, d_only));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_gr_up_mbarrier_overlap);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_gr_up_mbarrier_overlap);
    }
}

void test_sm89_fuse_and_qwen4_lazy_preload_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

    // 1. Positive activation strictly on verified sm89-24g-linux-resident and sm89-16g-wddm-32g (!Muse && !dump).
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 6 * kGiB;
        const CudaTierDefaults d_24 = cuda_tier_defaults(s89_24, ctx_res, true);
        CHECK(d_24.cuda_qwen4_lazy_preload);
        CHECK(format_cuda_tier_precision_switches(d_24, [](const char*) -> const char* { return nullptr; })
                  .find("lazy_preload") == std::string::npos);

        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;
        const CudaTierDefaults d_16 = cuda_tier_defaults(s89_16, ctx_part, true);
        CHECK(d_16.prefill_q8_fuse);
        CHECK(d_16.prefill_bf16_act);
        CHECK(d_16.cuda_qwen4_lazy_preload);
        const CudaTierDefaults de_16 = cuda_tier_defaults_early(s89_16, false, true, true);
        CHECK(de_16.prefill_q8_fuse && de_16.prefill_bf16_act && !de_16.cuda_qwen4_lazy_preload);
    }

    // 2. Strict rollback on Muse, --dump, split, and STRATA_CUDA_AUTOTUNE=0.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 6 * kGiB;
        CudaTierContext ctx_muse = ctx_res;
        ctx_muse.is_muse_glimmer = true;
        CudaTierContext ctx_dump = ctx_res;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, ctx_muse, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(s89_24, ctx_dump, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, false).cuda_qwen4_lazy_preload);

        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        CudaTierContext ctx_p_muse = ctx_part;
        ctx_p_muse.is_muse_glimmer = true;
        CudaTierContext ctx_p_dump = ctx_part;
        ctx_p_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_p_muse, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(s89_16, ctx_p_dump, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(s89_16, ctx_part, false).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(s89_16, ctx_p_muse, true).prefill_q8_fuse);
        CHECK(!cuda_tier_defaults(s89_16, ctx_p_muse, true).prefill_bf16_act);
        CHECK(!cuda_tier_defaults(s89_16, ctx_p_dump, true).prefill_q8_fuse);
        CHECK(!cuda_tier_defaults(s89_16, ctx_p_dump, true).prefill_bf16_act);
        CHECK(!cuda_tier_defaults(s89_16, ctx_part, false).prefill_q8_fuse);
        CHECK(!cuda_tier_defaults(s89_16, ctx_part, false).prefill_bf16_act);
    }

    // 3. Zero extrapolation: strictly OFF on every other tier and unmeasured GPU.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;

        CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_qwen4_lazy_preload);  // sm89-24g-linux-partial graduated (!Muse && !dump)
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_qwen4_lazy_preload);
        // sm120-8g-wddm-32g graduated cuda_qwen4_lazy_preload (!Muse && !dump), keeping prefill_q8_fuse/bf16_act OFF;
        // sm120-8g-wddm-16g, Muse, --dump, AUTOTUNE=0, and early defaults stay OFF.
        const CudaHwTopo w8_32 = make_win8g_topo(8 * kGiB, 32 * kGiB);
        const CudaTierDefaults d_w8_32 = cuda_tier_defaults(w8_32, ctx_part, true);
        CHECK(d_w8_32.cuda_qwen4_lazy_preload && !d_w8_32.prefill_q8_fuse && !d_w8_32.prefill_bf16_act);
        CudaTierContext ctx_w8_muse = ctx_part;
        ctx_w8_muse.is_muse_glimmer = true;
        CudaTierContext ctx_w8_dump = ctx_part;
        ctx_w8_dump.dump = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_w8_muse, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(w8_32, ctx_w8_dump, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, false).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true).cuda_qwen4_lazy_preload);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_qwen4_lazy_preload);
        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_res, true).cuda_qwen4_lazy_preload);
        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_res, true).cuda_qwen4_lazy_preload);
    }

    // 4. Bit-slot auto-numbering (word 2 bit 4, logical bit 132), seqlock round-trip, & policy resolver.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qwen4_lazy_preload);
        static_assert(kBit == 136u && kBit / 64u == 2u && kBit % 64u == 8u,
                      "cuda_qwen4_lazy_preload must auto-number to word 2 bit 8 (logical bit 136)");
        CudaTierDefaults d_only{};
        d_only.cuda_qwen4_lazy_preload = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 8));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_qwen4_lazy_preload);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));

        // Pure resolver truth table
        static_assert(!strata::poly::resolve_cuda_qwen4_lazy_preload_enabled(-1, false, false));
        static_assert(!strata::poly::resolve_cuda_qwen4_lazy_preload_enabled(-1, false, true));
        static_assert(!strata::poly::resolve_cuda_qwen4_lazy_preload_enabled(-1, true, false));
        static_assert(strata::poly::resolve_cuda_qwen4_lazy_preload_enabled(-1, true, true));
        static_assert(!strata::poly::resolve_cuda_qwen4_lazy_preload_enabled(0, true, true));
        static_assert(strata::poly::resolve_cuda_qwen4_lazy_preload_enabled(1, false, false));

        // Runtime gate + test override + AUTOTUNE=0 rollback
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_NO_GPU)
        set_cuda_autotune_override_for_test(1);
        strata::poly::cuda_qwen4_lazy_preload_override(-1);
        CHECK(strata::poly::cuda_qwen4_lazy_preload_enabled());
        set_cuda_autotune_override_for_test(0);
        CHECK(!strata::poly::cuda_qwen4_lazy_preload_enabled());
        strata::poly::cuda_qwen4_lazy_preload_override(1);
        CHECK(strata::poly::cuda_qwen4_lazy_preload_enabled());
        strata::poly::cuda_qwen4_lazy_preload_override(0);
        set_cuda_autotune_override_for_test(1);
        CHECK(!strata::poly::cuda_qwen4_lazy_preload_enabled());
#else
        CHECK(!strata::poly::cuda_qwen4_lazy_preload_enabled());
#endif

        strata::poly::cuda_qwen4_lazy_preload_override(-1);
        set_cuda_autotune_override_for_test(-1);
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_qwen4_lazy_preload);
    }
}

void test_sm120_8g_f32_small_tf32_graduation() {
    // 1. Pure eligibility predicate boundaries (host-only, cross-backend).
    static_assert(DenseTc::f32_small_tf32_eligible(2048, 32, 32, 128), "ssm_alpha n=128 eligible");
    static_assert(DenseTc::f32_small_tf32_eligible(2048, 32, 32, 1024), "ssm_alpha n=1024 eligible");
    static_assert(DenseTc::f32_small_tf32_eligible(2048, 256, 256, 128), "ffn_gate_inp n=128 eligible");
    static_assert(DenseTc::f32_small_tf32_eligible(2048, 256, 256, 1024), "ffn_gate_inp n=1024 eligible");
    static_assert(DenseTc::f32_small_tf32_eligible(256, 32, 32, 128), "exact lower bounds eligible");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 32, 32, 64), "n=64 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 32, 32, 127), "n=127 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 16, 16, 128), "n_out=16 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 1, 1, 1024), "n_out=1 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 257, 257, 128), "n_out=257 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 512, 512, 128), "n_out=512 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(2048, 64, 32, 128), "per != n_out rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(260, 64, 64, 128), "n_in % 16 != 0 rejected");
    static_assert(!DenseTc::f32_small_tf32_eligible(240, 64, 64, 128), "n_in < 256 rejected");

    // 2. Positive activation strictly on sm120-8g-wddm-32g (!is_muse_glimmer && !dump && autotune).
    const CudaHwTopo w8_32 = make_win8g_topo();
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.free_vram_bytes = 2 * kGiB;
    const CudaTierDefaults d_w8 = cuda_tier_defaults(w8_32, ctx_part, true);
    CHECK(d_w8.cuda_f32_small_tf32);

    // 3. Atomic rollback on --dump, is_muse_glimmer, split, all_cached, STRATA_CUDA_AUTOTUNE=0, and early defaults.
    {
        CudaTierContext ctx_dump = ctx_part;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_dump, true).cuda_f32_small_tf32);

        CudaTierContext ctx_muse = ctx_part;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_muse, true).cuda_f32_small_tf32);

        CudaTierContext ctx_split = ctx_part;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_split, true).cuda_f32_small_tf32);

        CudaTierContext ctx_res = ctx_part;
        ctx_res.all_cached = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_res, true).cuda_f32_small_tf32);

        CHECK(!cuda_tier_defaults(w8_32, ctx_part, false).cuda_f32_small_tf32);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).cuda_f32_small_tf32);
    }

    // 4. Precision switch surfacing and STRATA_POLY_DENSE_TC=0 rollback.
    {
        auto env_none = [](const char*) noexcept -> const char* { return nullptr; };
        auto env_off = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_DENSE_TC") == 0 ? "0" : nullptr;
        };
        auto env_on = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_DENSE_TC") == 0 ? "1" : nullptr;
        };
        CHECK(format_cuda_tier_precision_switches(d_w8, env_none).find("cuda_f32_small_tf32") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_w8, env_off).find("cuda_f32_small_tf32") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_w8, env_on).find("cuda_f32_small_tf32") != std::string::npos);
    }

    // 5. Zero extrapolation on all unverified / non-target tiers.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;

        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true).cuda_f32_small_tf32);

        const CudaHwTopo t96 = make_linux96g_topo();
        CHECK(!cuda_tier_defaults(t96, ctx_res, true).cuda_f32_small_tf32);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true).cuda_f32_small_tf32);

        const CudaHwTopo gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(gb10, ctx_res, true).cuda_f32_small_tf32);

        const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, true).cuda_f32_small_tf32);
        CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_f32_small_tf32);

        // Verified sm89-16g-wddm-32g graduates cuda_f32_small_tf32 (!is_muse_glimmer && !dump && autotune).
        const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
        CHECK(cuda_tier_defaults(s89_16, ctx_part, true).cuda_f32_small_tf32);
    }

    // 6. Auto-numbered bit-slot pack/unpack & lock-free seqlock snapshot round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_f32_small_tf32);
        static_assert(kBit >= 128u && kBit < cuda_detail::detail::kCudaTierFlagWords * 64u,
                      "cuda_f32_small_tf32 must auto-number into word 2+");
        CudaTierDefaults d_only{};
        d_only.cuda_f32_small_tf32 = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[kBit / 64u] == (uint64_t(1) << (kBit % 64u)));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_f32_small_tf32);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_f32_small_tf32);
    }
}

void test_sm89_16g_q8_ldsm_pipe64_graduation() {
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();

    // 1. Positive activation strictly on sm89-16g-wddm-32g settled (!dump && !is_muse_glimmer).
    {
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.split = false;
        ctx_part.dump = false;
        ctx_part.is_muse_glimmer = false;
        const CudaTierDefaults d_on = cuda_tier_defaults(s89_16, ctx_part, true);
        CHECK(d_on.cuda_q8_ldsm_pipe64);
        // Zero-ULP bit-exact: must NOT appear in precision switches.
        CHECK(format_cuda_tier_precision_switches(d_on, [](const char*) -> const char* { return nullptr; })
                  .find("ldsm_pipe64") == std::string::npos);

        // Settled tier only: early defaults stay OFF even on sm89-16g-wddm-32g.
        CHECK(!cuda_tier_defaults_early(s89_16, false, true, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults_early(s89_16, false, false, true).cuda_q8_ldsm_pipe64);
    }

    // 2. Atomic rollback on --dump, is_muse_glimmer=true, all_cached=true, split=true, and STRATA_CUDA_AUTOTUNE=0.
    {
        CudaTierContext ctx{};
        ctx.all_cached = false;

        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_dump, true).cuda_q8_ldsm_pipe64);

        CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_muse, true).cuda_q8_ldsm_pipe64);

        CudaTierContext ctx_ac = ctx;
        ctx_ac.all_cached = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_ac, true).cuda_q8_ldsm_pipe64);

        CudaTierContext ctx_split = ctx;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_split, true).cuda_q8_ldsm_pipe64);

        CHECK(!cuda_tier_defaults(s89_16, ctx, false).cuda_q8_ldsm_pipe64);
    }

    // 3. Zero extrapolation: strictly OFF on every other tier and unmeasured GPUs.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;
        CudaTierContext ctx_res_muse = ctx_res;
        ctx_res_muse.is_muse_glimmer = true;
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 4 * kGiB;

        // sm89-24g-linux: resident keeps pipe64 OFF (uses cuda_q8_ldsm_pipe); partial graduated pipe64 settled !Muse/!dump
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res_muse, true).cuda_q8_ldsm_pipe64);
        CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true).cuda_q8_ldsm_pipe64);

        // sm120-96g-linux (Qwen4 & Muse)
        const CudaHwTopo t96 = make_linux96g_topo();
        CHECK(!cuda_tier_defaults(t96, ctx_res, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults(t96, ctx_res_muse, true).cuda_q8_ldsm_pipe64);

        // sm120-8g-wddm (32g & 16g)
        const CudaHwTopo w8_32 = make_win8g_topo(8 * kGiB, 32 * kGiB);
        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true).cuda_q8_ldsm_pipe64);

        // sm121-gb10-128g-uma (Qwen4 & Muse)
        const CudaHwTopo gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(gb10, ctx_res, true).cuda_q8_ldsm_pipe64);
        CHECK(!cuda_tier_defaults(gb10, ctx_res_muse, true).cuda_q8_ldsm_pipe64);

        // Unmeasured Ada/Ampere variants (Linux 16G, TCC 16G, 16G host RAM, L4, sm_86)
        CudaHwTopo s89_16_lin = s89_16;
        s89_16_lin.is_windows = false;
        s89_16_lin.is_wddm = false;
        CHECK(!cuda_tier_defaults(s89_16_lin, ctx_part, true).cuda_q8_ldsm_pipe64);

        CudaHwTopo s89_16_tcc = s89_16;
        s89_16_tcc.is_wddm = false;
        CHECK(!cuda_tier_defaults(s89_16_tcc, ctx_part, true).cuda_q8_ldsm_pipe64);

        const CudaHwTopo s89_16_ram16 = make_sm89_16g_wddm_topo(16 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(s89_16_ram16, ctx_part, true).cuda_q8_ldsm_pipe64);

        CudaHwTopo sm86_16 = s89_16;
        sm86_16.sm_major = 8;
        sm86_16.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86_16, ctx_part, true).cuda_q8_ldsm_pipe64);
    }

    // 4. Bit-slot word-2 bit 12 (logical bit 140) pack/unpack and seqlock snapshot round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_q8_ldsm_pipe64);
        static_assert(kBit == 140u && kBit / 64u == 2u && kBit % 64u == 12u,
                      "cuda_q8_ldsm_pipe64 must auto-number to word 2 bit 12 (logical bit 140)");
        CudaTierDefaults d_only{};
        d_only.cuda_q8_ldsm_pipe64 = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 12));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_q8_ldsm_pipe64);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_q8_ldsm_pipe64);
    }
}

void test_sm120_96g_qsa_pair_nvfp4_mxf4qk_graduation() {
    const CudaHwTopo t96 = make_linux96g_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.free_vram_bytes = 2 * kGiB;

    // 1. Positive activation strictly on sm120-96g-linux settled (!is_muse_glimmer && !dump && autotune).
    const CudaTierDefaults d96 = cuda_tier_defaults(t96, ctx_res, /*autotune=*/true);
    CHECK(d96.cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(d96.cuda_qsa_pair_nvfp4_f16pv);
    CHECK(count_active_cuda_tier_features(d96) == 71);

    // 2. Gating negatives on sm120-96g-linux: dump, is_muse_glimmer, early, autotune=false, split, partial.
    CHECK(!cuda_tier_defaults(t96, ctx_res, /*autotune=*/false).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults_early(t96, false, false, true).cuda_qsa_pair_nvfp4_mxf4qk);
    {
        CudaTierContext c_dump = ctx_res;
        c_dump.dump = true;
        CHECK(!cuda_tier_defaults(t96, c_dump, true).cuda_qsa_pair_nvfp4_mxf4qk);
        CudaTierContext c_muse = ctx_res;
        c_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, c_muse, true).cuda_qsa_pair_nvfp4_mxf4qk);
        CudaTierContext c_split = ctx_res;
        c_split.split = true;
        CHECK(!cuda_tier_defaults(t96, c_split, true).cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(!cuda_tier_defaults(t96, ctx_part, true).cuda_qsa_pair_nvfp4_mxf4qk);
    }

    // 3. Verified sm120-8g-wddm-32g and sm121-gb10-128g-uma (!Muse && !dump && autotune) graduate mxf4qk too;
    //    zero extrapolation across EVERY other tier (Win8G 16G, Ada 24G/16G, unmeasured sm_80/90/100).
    CHECK(cuda_tier_defaults(make_win8g_topo(), ctx_part, true).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, false).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults_early(make_win8g_topo(), false, true, true).cuda_qsa_pair_nvfp4_mxf4qk);
    {
        CudaTierContext c_w8_dump = ctx_part;
        c_w8_dump.dump = true;
        CHECK(!cuda_tier_defaults(make_win8g_topo(), c_w8_dump, true).cuda_qsa_pair_nvfp4_mxf4qk);
        CudaTierContext c_w8_muse = ctx_part;
        c_w8_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(make_win8g_topo(), c_w8_muse, true).cuda_qsa_pair_nvfp4_mxf4qk);
    }
    CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, false).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults_early(make_sm121_gb10_topo(), false, false, true).cuda_qsa_pair_nvfp4_mxf4qk);
    {
        CudaTierContext c_gb_dump = ctx_res;
        c_gb_dump.dump = true;
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), c_gb_dump, true).cuda_qsa_pair_nvfp4_mxf4qk);
        CudaTierContext c_gb_muse = ctx_res;
        c_gb_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), c_gb_muse, true).cuda_qsa_pair_nvfp4_mxf4qk);
    }
    CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true).cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_qsa_pair_nvfp4_mxf4qk);
    for (auto [maj, min, vram] : std::vector<std::tuple<int, int, uint64_t>>{
             {8, 0, 80 * kGiB}, {9, 0, 80 * kGiB}, {10, 0, 96 * kGiB}}) {
        CudaHwTopo tu = make_linux96g_topo(vram);
        tu.sm_major = maj;
        tu.sm_minor = min;
        CHECK(!cuda_tier_defaults(tu, ctx_res, true).cuda_qsa_pair_nvfp4_mxf4qk);
    }

    // 4. Precision switch telemetry with ScopedEnv guards (STRATA_QSA_V3=0, STRATA_POLY_QSA_PAIR_NVFP4=0, dump, muse, AUTOTUNE=0).
    {
        ScopedEnv g_v3("STRATA_QSA_V3");
        ScopedEnv g_pair("STRATA_POLY_QSA_PAIR_NVFP4");
        test_set_env("STRATA_QSA_V3", nullptr);
        test_set_env("STRATA_POLY_QSA_PAIR_NVFP4", nullptr);
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_pair_nvfp4_mxf4qk") != std::string::npos);

        test_set_env("STRATA_QSA_V3", "0");
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
        test_set_env("STRATA_QSA_V3", nullptr);

        test_set_env("STRATA_POLY_QSA_PAIR_NVFP4", "0");
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
        test_set_env("STRATA_POLY_QSA_PAIR_NVFP4", nullptr);

        CudaTierContext c_dump = ctx_res;
        c_dump.dump = true;
        CHECK(format_cuda_tier_precision_switches(cuda_tier_defaults(t96, c_dump, true)).find("qsa_pair_nvfp4_mxf4qk") ==
              std::string::npos);
        CudaTierContext c_muse = ctx_res;
        c_muse.is_muse_glimmer = true;
        CHECK(format_cuda_tier_precision_switches(cuda_tier_defaults(t96, c_muse, true)).find("qsa_pair_nvfp4_mxf4qk") ==
              std::string::npos);
        CHECK(format_cuda_tier_precision_switches(cuda_tier_defaults(t96, ctx_res, false)).empty());
    }

    // 5. Auto-numbered bit-slot pack/unpack & lock-free seqlock snapshot round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_pair_nvfp4_mxf4qk);
        static_assert(kBit == 141u && kBit / 64u == 2u && kBit % 64u == 13u,
                      "cuda_qsa_pair_nvfp4_mxf4qk must live at words[2] bit 13 (logical bit 141)");
        CudaTierDefaults d_only{};
        d_only.cuda_qsa_pair_nvfp4_mxf4qk = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 13));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_qsa_pair_nvfp4_mxf4qk);
    }
}

void test_sm120_96g_qsa_score_bf16_graduation() {
    const CudaHwTopo t96 = make_linux96g_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.free_vram_bytes = 2 * kGiB;

    // 1. Strictly ON on sm120-96g-linux settled (!dump && !is_muse_glimmer && autotune=true).
    const CudaTierDefaults d96 = cuda_tier_defaults(t96, ctx_res, true);
    CHECK(d96.cuda_qsa_score_bf16);
    CHECK(d96.cuda_qsa_bscores_f16acc);
    CHECK(count_active_cuda_tier_features(d96) == 71);

    // 2. Strictly OFF on dump, is_muse_glimmer, autotune=false, partial cache, split, and early defaults.
    {
        CudaTierContext c_dump = ctx_res;
        c_dump.dump = true;
        CHECK(!cuda_tier_defaults(t96, c_dump, true).cuda_qsa_score_bf16);
        CudaTierContext c_muse = ctx_res;
        c_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, c_muse, true).cuda_qsa_score_bf16);
        CudaTierContext c_split = ctx_res;
        c_split.split = true;
        CHECK(!cuda_tier_defaults(t96, c_split, true).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults(t96, ctx_part, true).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults(t96, ctx_res, false).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true).cuda_qsa_score_bf16);
    }

    // 3. Positive activation on verified sm120-8g-wddm-32g and Ada sm_89 tiers (!dump && !is_muse_glimmer && autotune)
    //    + gating negatives + zero extrapolation to EVERY other verified or unmeasured tier.
    CHECK(cuda_tier_defaults(make_win8g_topo(), ctx_part, true).cuda_qsa_score_bf16);
    CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, false).cuda_qsa_score_bf16);
    CHECK(!cuda_tier_defaults_early(make_win8g_topo(), false, true, true).cuda_qsa_score_bf16);
    {
        CudaTierContext c_w8_dump = ctx_part;
        c_w8_dump.dump = true;
        CHECK(!cuda_tier_defaults(make_win8g_topo(), c_w8_dump, true).cuda_qsa_score_bf16);
        CudaTierContext c_w8_muse = ctx_part;
        c_w8_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(make_win8g_topo(), c_w8_muse, true).cuda_qsa_score_bf16);
    }
    {
        const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
        const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

        const CudaTierDefaults d89r = cuda_tier_defaults(s89_24, ctx_res, true);
        const CudaTierDefaults d89p = cuda_tier_defaults(s89_24, ctx_part, true);
        const CudaTierDefaults d89w = cuda_tier_defaults(s89_16, ctx_part, true);
        CHECK(d89r.cuda_qsa_score_bf16 && d89r.cuda_qsa_bscores_f16acc);
        CHECK(d89p.cuda_qsa_score_bf16 && d89p.cuda_qsa_bscores_f16acc);
        CHECK(d89w.cuda_qsa_score_bf16 && d89w.cuda_qsa_bscores_f16acc);

        // Gating negatives on all 3 Ada tiers: dump, is_muse_glimmer, split, autotune=false, early defaults.
        for (const auto& [topo, base_ctx, partial_early] :
             std::vector<std::tuple<CudaHwTopo, CudaTierContext, bool>>{
                 {s89_24, ctx_res, false}, {s89_24, ctx_part, true}, {s89_16, ctx_part, true}}) {
            CudaTierContext c_dump = base_ctx;
            c_dump.dump = true;
            CHECK(!cuda_tier_defaults(topo, c_dump, true).cuda_qsa_score_bf16);
            CudaTierContext c_muse = base_ctx;
            c_muse.is_muse_glimmer = true;
            CHECK(!cuda_tier_defaults(topo, c_muse, true).cuda_qsa_score_bf16);
            CudaTierContext c_split = base_ctx;
            c_split.split = true;
            CHECK(!cuda_tier_defaults(topo, c_split, true).cuda_qsa_score_bf16);
            CHECK(!cuda_tier_defaults(topo, base_ctx, false).cuda_qsa_score_bf16);
            CHECK(!cuda_tier_defaults_early(topo, false, partial_early, true).cuda_qsa_score_bf16);
        }

        // Unmeasured / non-target tiers stay strictly OFF:
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults(s89_16, ctx_res, true).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(16 * kGiB, 16 * kGiB), ctx_part, true).cuda_qsa_score_bf16);
        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_res, true).cuda_qsa_score_bf16);
        CHECK(!cuda_tier_defaults(l4, ctx_part, true).cuda_qsa_score_bf16);
        CudaHwTopo t90 = make_linux96g_topo(80 * kGiB);
        t90.sm_major = 9;
        t90.sm_minor = 0;
        CHECK(!cuda_tier_defaults(t90, ctx_res, true).cuda_qsa_score_bf16);
    }

    // 4. Bit-slot word-2 bit 14 (logical bit 142) pack/unpack & seqlock round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_qsa_score_bf16);
        static_assert(kBit == 142u && kBit / 64u == 2u && kBit % 64u == 14u,
                      "cuda_qsa_score_bf16 must auto-number to word 2 bit 14 (logical bit 142)");
        CudaTierDefaults d_only{};
        d_only.cuda_qsa_score_bf16 = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 14));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_qsa_score_bf16);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_qsa_score_bf16);
    }

    // 5. Live env precision switch reporting + STRATA_QSA_SELECT_V2=2/0 rollback suppression (ScopedEnv-guarded).
    {
        ScopedEnv g_sv2("STRATA_QSA_SELECT_V2");
        test_set_env("STRATA_QSA_SELECT_V2", nullptr);
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_bscores_f16acc,qsa_score_bf16") != std::string::npos);
        test_set_env("STRATA_QSA_SELECT_V2", "2");
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_score_bf16") == std::string::npos);
        test_set_env("STRATA_QSA_SELECT_V2", "0");
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_score_bf16") == std::string::npos);
        test_set_env("STRATA_QSA_SELECT_V2", "1");
        CHECK(format_cuda_tier_precision_switches(d96).find("qsa_bscores_f16acc,qsa_score_bf16") != std::string::npos);
    }
}

void test_sm89_16g_bf16_r_and_f32_tf32_graduation() {
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

    // 1. Settled !muse && !dump && !hc_fp8 on sm89-16g-wddm-32g:
    //    cuda_f32_small_tf32=true, cuda_agg_bf16_r=true, cuda_agg_win_outer=65536, cuda_qsa_score_bf16=true,
    //    cuda_agg_async_return=true, cuda_agg_async_return_min_tokens=32768, bulk_pin_cuda_agg_loan=false.
    CudaTierContext ctx{};
    ctx.all_cached = false;
    ctx.split = false;
    ctx.dump = false;
    ctx.is_muse_glimmer = false;
    ctx.hc_fp8 = false;
    const CudaTierDefaults d_on = cuda_tier_defaults(s89_16, ctx, true);
    CHECK(d_on.cuda_f32_small_tf32);
    CHECK(d_on.cuda_agg_bf16_r);
    CHECK(d_on.cuda_agg_win_outer == 65536);
    CHECK(d_on.cuda_qsa_score_bf16);
    CHECK(d_on.cuda_agg_async_return);
    CHECK(d_on.cuda_agg_async_return_min_tokens == 32768);
    CHECK(!d_on.bulk_pin_cuda_agg_loan);

    // 2. hc_fp8=true keeps cuda_f32_small_tf32=true, cuda_qsa_score_bf16=true, cuda_agg_async_return=true
    //    (min_tokens=32768), disables cuda_agg_bf16_r, preserves FP32 win_outer=18432, and omits cuda_agg_bf16_r
    //    from precision switches.
    {
        CudaTierContext ctx_hc = ctx;
        ctx_hc.hc_fp8 = true;
        const CudaTierDefaults d_hc = cuda_tier_defaults(s89_16, ctx_hc, true);
        CHECK(d_hc.cuda_f32_small_tf32);
        CHECK(!d_hc.cuda_agg_bf16_r);
        CHECK(d_hc.cuda_agg_win_outer == 18432);
        CHECK(d_hc.cuda_qsa_score_bf16);
        CHECK(d_hc.cuda_agg_async_return);
        CHECK(d_hc.cuda_agg_async_return_min_tokens == 32768);
        const std::string p_hc =
            format_cuda_tier_precision_switches(d_hc, [](const char*) noexcept -> const char* { return nullptr; });
        CHECK(p_hc.find("cuda_f32_small_tf32") != std::string::npos);
        CHECK(p_hc.find("qsa_score_bf16") != std::string::npos);
        CHECK(p_hc.find("cuda_agg_bf16_r") == std::string::npos);
    }

    // 3. dump=true, is_muse_glimmer=true, autotune=false, split=true, all_cached=true, and early defaults.
    {
        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(s89_16, ctx_dump, true);
        CHECK(!d_dump.cuda_f32_small_tf32);
        CHECK(!d_dump.cuda_agg_bf16_r);
        CHECK(!d_dump.cuda_qsa_score_bf16);
        CHECK(!d_dump.cuda_agg_async_return && d_dump.cuda_agg_async_return_min_tokens == 0);
        CHECK(d_dump.cuda_agg_win_outer == 18432);

        CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_muse = cuda_tier_defaults(s89_16, ctx_muse, true);
        CHECK(!d_muse.cuda_f32_small_tf32);
        CHECK(!d_muse.cuda_agg_bf16_r);
        CHECK(!d_muse.cuda_qsa_score_bf16);
        CHECK(!d_muse.cuda_agg_async_return && d_muse.cuda_agg_async_return_min_tokens == 0);
        CHECK(d_muse.cuda_agg_win_outer == 18432);

        const CudaTierDefaults d_off = cuda_tier_defaults(s89_16, ctx, false);
        CHECK(!d_off.cuda_f32_small_tf32);
        CHECK(!d_off.cuda_agg_bf16_r);
        CHECK(!d_off.cuda_qsa_score_bf16);
        CHECK(!d_off.cuda_agg_async_return && d_off.cuda_agg_async_return_min_tokens == 0);
        CHECK(d_off.cuda_agg_win_outer == 0);

        CudaTierContext ctx_split = ctx;
        ctx_split.split = true;
        const CudaTierDefaults d_split = cuda_tier_defaults(s89_16, ctx_split, true);
        CHECK(!d_split.cuda_f32_small_tf32 && !d_split.cuda_agg_bf16_r && !d_split.cuda_qsa_score_bf16 &&
              !d_split.cuda_agg_async_return && d_split.cuda_agg_async_return_min_tokens == 0 &&
              d_split.cuda_agg_win_outer == 0);

        CudaTierContext ctx_ac = ctx;
        ctx_ac.all_cached = true;
        const CudaTierDefaults d_ac = cuda_tier_defaults(s89_16, ctx_ac, true);
        CHECK(!d_ac.cuda_f32_small_tf32 && !d_ac.cuda_agg_bf16_r && !d_ac.cuda_qsa_score_bf16 &&
              !d_ac.cuda_agg_async_return && d_ac.cuda_agg_async_return_min_tokens == 0 &&
              d_ac.cuda_agg_win_outer == 0);

        const CudaTierDefaults de_part = cuda_tier_defaults_early(s89_16, false, true, true);
        CHECK(!de_part.cuda_f32_small_tf32 && !de_part.cuda_agg_bf16_r && !de_part.cuda_qsa_score_bf16 &&
              !de_part.cuda_agg_async_return && de_part.cuda_agg_async_return_min_tokens == 0 &&
              de_part.cuda_agg_win_outer == 0);
        const CudaTierDefaults de_res = cuda_tier_defaults_early(s89_16, false, false, true);
        CHECK(!de_res.cuda_f32_small_tf32 && !de_res.cuda_agg_bf16_r && !de_res.cuda_qsa_score_bf16 &&
              !de_res.cuda_agg_async_return && de_res.cuda_agg_async_return_min_tokens == 0 &&
              de_res.cuda_agg_win_outer == 0);
    }

    // 4. Explicit env rollback on precision switch surfacing.
    {
        auto env_none = [](const char*) noexcept -> const char* { return nullptr; };
        auto env_dense_off = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_DENSE_TC") == 0 ? "0" : nullptr;
        };
        auto env_dense_on = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_DENSE_TC") == 0 ? "1" : nullptr;
        };
        auto env_bf16_off = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_CUDA_PREFILL_BF16_ACT") == 0 ? "0" : nullptr;
        };
        auto env_bf16_on = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_CUDA_PREFILL_BF16_ACT") == 0 ? "1" : nullptr;
        };
        auto env_gr_off = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_GR_NORM_Q8_FUSED") == 0 ? "0" : nullptr;
        };
        auto env_gr_on = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_GR_NORM_Q8_FUSED") == 0 ? "1" : nullptr;
        };

        const std::string p_all = format_cuda_tier_precision_switches(d_on, env_none);
        CHECK(p_all.find("cuda_f32_small_tf32") != std::string::npos);
        CHECK(p_all.find("cuda_agg_bf16_r") != std::string::npos);

        const std::string p_dense_off = format_cuda_tier_precision_switches(d_on, env_dense_off);
        CHECK(p_dense_off.find("cuda_f32_small_tf32") == std::string::npos);
        CHECK(p_dense_off.find("cuda_agg_bf16_r") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_on, env_dense_on).find("cuda_f32_small_tf32") != std::string::npos);

        const std::string p_bf16_off = format_cuda_tier_precision_switches(d_on, env_bf16_off);
        CHECK(p_bf16_off.find("cuda_agg_bf16_r") == std::string::npos);
        CHECK(p_bf16_off.find("cuda_f32_small_tf32") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_on, env_bf16_on).find("cuda_agg_bf16_r") != std::string::npos);

        const std::string p_gr_off = format_cuda_tier_precision_switches(d_on, env_gr_off);
        CHECK(p_gr_off.find("cuda_agg_bf16_r") == std::string::npos);
        CHECK(p_gr_off.find("cuda_f32_small_tf32") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_on, env_gr_on).find("cuda_agg_bf16_r") != std::string::npos);
    }

    // 5. Non-extrapolation: other verified & unmeasured tiers keep both strictly false.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;

        const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
        const CudaTierDefaults d_89r = cuda_tier_defaults(s89_24, ctx_res, true);
        CHECK(!d_89r.cuda_f32_small_tf32 && !d_89r.cuda_agg_bf16_r);

        const CudaTierDefaults d_89p = cuda_tier_defaults(s89_24, ctx, true);
        CHECK(d_89p.cuda_f32_small_tf32 && d_89p.cuda_agg_bf16_r);
        CHECK(d_89p.cuda_agg_win_outer == 32768);

        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        const CudaTierDefaults d_w8_16 = cuda_tier_defaults(w8_16, ctx, true, /*low_ram_opt_in=*/true);
        CHECK(!d_w8_16.cuda_f32_small_tf32 && !d_w8_16.cuda_agg_bf16_r);
        CHECK(d_w8_16.cuda_agg_win_outer == 17408);

        const CudaTierDefaults d_96 = cuda_tier_defaults(make_linux96g_topo(), ctx_res, true);
        CHECK(!d_96.cuda_f32_small_tf32 && !d_96.cuda_agg_bf16_r);

        const CudaTierDefaults d_gb10 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true);
        CHECK(!d_gb10.cuda_f32_small_tf32 && !d_gb10.cuda_agg_bf16_r);

        CudaHwTopo s89_16_lin = s89_16;
        s89_16_lin.is_windows = false;
        s89_16_lin.is_wddm = false;
        const CudaTierDefaults d_lin = cuda_tier_defaults(s89_16_lin, ctx, true);
        CHECK(!d_lin.cuda_f32_small_tf32 && !d_lin.cuda_agg_bf16_r && d_lin.cuda_agg_win_outer == 0);

        const CudaHwTopo s89_16_ram16 = make_sm89_16g_wddm_topo(16 * kGiB, 16 * kGiB);
        const CudaTierDefaults d_ram16 = cuda_tier_defaults(s89_16_ram16, ctx, true);
        CHECK(!d_ram16.cuda_f32_small_tf32 && !d_ram16.cuda_agg_bf16_r && d_ram16.cuda_agg_win_outer == 0);
    }
}

void test_sm89_24g_partial_harvest_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
    const CudaTierDefaults baseline{};

    auto empty_env = [](const char*) noexcept -> const char* { return nullptr; };
    auto env_single = [](const char* key, const char* val) {
        return [key, val](const char* q) noexcept -> const char* {
            return (q && std::strcmp(q, key) == 0) ? val : nullptr;
        };
    };

    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;

    // 1. Settled default sm89-24g-linux-partial (!Muse, !dump, !hc_fp8, !ple_direct, batch=0, 64G RAM):
    {
        const CudaTierDefaults d = cuda_tier_defaults(s89_24, ctx_part, true);
        CHECK(d.draft_graph);
        CHECK(d.dense_q8_requant);
        CHECK(d.dense_tc_skip_output_note);
        CHECK(d.qsa_gather_epoch_reuse);
        CHECK(d.cuda_vmm_inplace_resize);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.mtp_draft_tier0_rows == 40960);
        CHECK(!d.auto_ple_direct && !d.ple_global_prefetch && d.ple_win_stride == 0);
        CHECK(d.cuda_agg_win_outer == 32768);
        CHECK(d.bulk_pin_cuda_agg_loan);
        CHECK(d.qsa_pair_q8);
        CHECK(d.cuda_qsa_pair_q8_f16pv);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 56);
        CHECK(d.cuda_qwen4_lazy_preload);
        CHECK(d.cuda_gr_up_mbarrier_overlap);
        CHECK(d.cuda_q8_ldsm_pipe64);
        CHECK(d.cuda_f32_small_tf32);
        CHECK(d.cuda_moe_kquant_dn_strip);
        CHECK(d.nvfp4_gpu_group);
        CHECK(d.nvfp4_down_scatter);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(d.cuda_hybrid_cold);
        CHECK(d.cuda_agg_coread_borrow);
        CHECK(d.q8_prefill_grp == 256);
        CHECK(d.cuda_agg_bf16_r);
        CHECK(count_active_cuda_tier_features(d) == 56);

        // Documented killed flags stay strictly OFF:
        CHECK(!d.cuda_agg_async_stage && !d.cuda_agg_async_overlap && !d.coalesce_warm_unread &&
              !d.stage_lend_decode && !d.demote_reclaim && !d.wide_fast_n32 && !d.idx_pool_fp16 &&
              !d.idx_pool_fp16_tc && !d.cuda_gpu_embed && !d.bell_prearm && !d.draft_screen &&
              !d.cuda_qsa_topk_v2 && !d.cuda_q8_ldsm_pipe);
    }

    // 2. hc_fp8=true disables cuda_agg_bf16_r while preserving win_outer=32768, cuda_f32_small_tf32, and q8_prefill_grp=256:
    {
        CudaTierContext ctx_hc = ctx_part;
        ctx_hc.hc_fp8 = true;
        const CudaTierDefaults d_hc = cuda_tier_defaults(s89_24, ctx_hc, true);
        CHECK(!d_hc.cuda_agg_bf16_r);
        CHECK(d_hc.cuda_agg_win_outer == 32768);
        CHECK(d_hc.bulk_pin_cuda_agg_loan);
        CHECK(d_hc.cuda_f32_small_tf32);
        CHECK(d_hc.cuda_q8_ldsm_pipe64);
        CHECK(d_hc.cuda_moe_kquant_dn_strip);
        CHECK(d_hc.cuda_hybrid_cold);
        CHECK(d_hc.cuda_agg_coread_borrow);
        CHECK(d_hc.q8_prefill_grp == 256);
        CHECK(d_hc.cuda_qsa_score_bf16);
        CHECK(count_active_cuda_tier_features(d_hc) == 55);
        const std::string p = format_cuda_tier_precision_switches(d_hc, empty_env);
        CHECK(p.find("cuda_agg_bf16_r") == std::string::npos);
        CHECK(p.find("cuda_f32_small_tf32") != std::string::npos);
        CHECK(p.find("q8_prefill_grp=256") != std::string::npos);
        CHECK(p.find("qsa_score_bf16") != std::string::npos);
    }

    // 3. batch >= 2 && kv_block_cache: partial_writing_chunk=4096, bulk_pin_cuda_agg_loan=true & win_outer=32768
    //    so FP32 fallback (when C>=2 disables BF16-R at runtime) stays at 32768, identical to origin/main.
    {
        CudaTierContext ctx_b2 = ctx_part;
        ctx_b2.batch = 2;
        ctx_b2.kv_block_cache = true;
        const CudaTierDefaults d_b2 = cuda_tier_defaults(s89_24, ctx_b2, true);
        CHECK(d_b2.partial_writing_chunk == 4096);
        CHECK(d_b2.batch_partial_gdn_ro);
        CHECK(d_b2.cuda_agg_win_outer == 32768);
        CHECK(d_b2.bulk_pin_cuda_agg_loan);
        CHECK(d_b2.wide_fast_n32);
        CHECK(d_b2.cuda_bf16_wide_gemv);
        CHECK(d_b2.cuda_batch_hk_seg);
        CHECK(d_b2.cuda_batch_hk_slab_pool);
        CHECK(d_b2.cuda_hk_opt_prefill);
        CHECK(count_active_cuda_tier_features(d_b2) == 62);
    }

    // 4. ple_direct gating (--ple-mmap / STRATA_PLE_DIRECT=0 -> ctx.ple_direct=false keeps prefetch/stride OFF;
    //    explicit --ple-direct -> ctx.ple_direct=true enables ple_global_prefetch & ple_win_stride=-1 while
    //    auto_ple_direct stays strictly OFF on Linux; early partial sets ple_global_prefetch for !Muse && !dump
    //    (call sites still gate on ple_direct_) and leaves Muse/dump/resident byte-identical).
    {
        CudaTierContext ctx_ple = ctx_part;
        ctx_ple.ple_direct = true;
        const CudaTierDefaults d_ple = cuda_tier_defaults(s89_24, ctx_ple, true);
        CHECK(!d_ple.auto_ple_direct && d_ple.ple_global_prefetch && d_ple.ple_win_stride == -1);
        CHECK(count_active_cuda_tier_features(d_ple) == 58);

        const CudaTierDefaults de_part = cuda_tier_defaults_early(s89_24, false, /*partial_cache_expected=*/true, true);
        CHECK(de_part.dense_tc_skip_output_note && de_part.ple_global_prefetch);
        CHECK(!de_part.auto_ple_direct && de_part.ple_win_stride == 0);
        CHECK(!de_part.cuda_agg_bf16_r && !de_part.cuda_f32_small_tf32 && !de_part.cuda_q8_ldsm_pipe64 &&
              !de_part.cuda_moe_kquant_dn_strip && !de_part.cuda_hybrid_cold && !de_part.cuda_agg_coread_borrow &&
              !de_part.cuda_qwen4_lazy_preload && !de_part.cuda_gr_up_mbarrier_overlap &&
              !de_part.cuda_qsa_decoupled_prefill && !de_part.cuda_qsa_score_bf16 && !de_part.wide_mmvq_cg_smemx);

        const CudaTierDefaults de_part_dump = cuda_tier_defaults_early(
            s89_24, false, /*partial_cache_expected=*/true, true, true, false, false, false, /*dump=*/true);
        CHECK(!de_part_dump.dense_tc_skip_output_note && !de_part_dump.ple_global_prefetch &&
              !de_part_dump.auto_ple_direct && count_active_cuda_tier_features(de_part_dump) == 2);
        const CudaTierDefaults de_part_muse = cuda_tier_defaults_early(
            s89_24, false, /*partial_cache_expected=*/true, true, true, false, /*is_muse_glimmer=*/true);
        CHECK(!de_part_muse.dense_tc_skip_output_note && !de_part_muse.ple_global_prefetch &&
              !de_part_muse.auto_ple_direct && count_active_cuda_tier_features(de_part_muse) == 2);
    }

    // 5. Atomic rollback on is_muse_glimmer, dump, split, and STRATA_CUDA_AUTOTUNE=0 + per-switch env rollback:
    //    BOTH partial Muse and partial --dump stay 100% byte-identical to origin/main (27 features, all harvested OFF).
    {
        CudaTierContext ctx_muse = ctx_part;
        ctx_muse.is_muse_glimmer = true;
        ctx_muse.ple_direct = true;
        const CudaTierDefaults d_muse = cuda_tier_defaults(s89_24, ctx_muse, true);
        CHECK(!d_muse.draft_graph && !d_muse.dense_q8_requant && !d_muse.dense_tc_skip_output_note &&
              !d_muse.qsa_gather_epoch_reuse && !d_muse.cuda_vmm_inplace_resize && !d_muse.wide_mmvq_cg_smemx &&
              d_muse.mtp_draft_tier0_rows == 0 && !d_muse.ple_global_prefetch && d_muse.ple_win_stride == 0 &&
              !d_muse.qsa_pair_q8 && !d_muse.cuda_qsa_pair_q8_f16pv && !d_muse.cuda_qsa_bscores_f16acc &&
              !d_muse.cuda_qsa_score_bf16 &&
              !d_muse.cuda_qsa_decoupled_prefill && d_muse.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_muse.cuda_qwen4_lazy_preload && !d_muse.cuda_gr_up_mbarrier_overlap &&
              !d_muse.cuda_q8_ldsm_pipe64 && !d_muse.cuda_f32_small_tf32 && !d_muse.cuda_moe_kquant_dn_strip &&
              !d_muse.nvfp4_gpu_group && !d_muse.nvfp4_down_scatter && !d_muse.nvfp4_swiglu_fuse &&
              !d_muse.cuda_agg_coread_borrow &&
              !d_muse.cuda_agg_bf16_r && d_muse.q8_prefill_grp == 0 && d_muse.cuda_agg_win_outer == 32768 &&
              count_active_cuda_tier_features(d_muse) == 27);

        CudaTierContext ctx_dump = ctx_part;
        ctx_dump.dump = true;
        ctx_dump.ple_direct = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(s89_24, ctx_dump, true);
        CHECK(!d_dump.draft_graph && !d_dump.dense_q8_requant && !d_dump.dense_tc_skip_output_note &&
              !d_dump.qsa_gather_epoch_reuse && !d_dump.cuda_vmm_inplace_resize && !d_dump.wide_mmvq_cg_smemx &&
              d_dump.mtp_draft_tier0_rows == 0 && !d_dump.ple_global_prefetch && d_dump.ple_win_stride == 0 &&
              !d_dump.qsa_pair_q8 && !d_dump.cuda_qsa_pair_q8_f16pv && !d_dump.cuda_qsa_bscores_f16acc &&
              !d_dump.cuda_qsa_score_bf16 &&
              !d_dump.cuda_qsa_decoupled_prefill && d_dump.cuda_qsa_score_l2_cap_mib == 0 &&
              !d_dump.cuda_qwen4_lazy_preload && !d_dump.cuda_gr_up_mbarrier_overlap &&
              !d_dump.cuda_q8_ldsm_pipe64 && !d_dump.cuda_f32_small_tf32 && !d_dump.cuda_moe_kquant_dn_strip &&
              !d_dump.nvfp4_gpu_group && !d_dump.nvfp4_down_scatter && !d_dump.nvfp4_swiglu_fuse &&
              !d_dump.cuda_agg_coread_borrow &&
              !d_dump.cuda_agg_bf16_r && d_dump.q8_prefill_grp == 0 && d_dump.cuda_agg_win_outer == 32768 &&
              count_active_cuda_tier_features(d_dump) == 27);
        CHECK(defaults_equal(d_dump, d_muse));

        CudaTierContext ctx_split = ctx_part;
        ctx_split.split = true;
        CHECK(defaults_equal(cuda_tier_defaults(s89_24, ctx_split, true), baseline));
        CHECK(defaults_equal(cuda_tier_defaults(s89_24, ctx_part, false), baseline));

        const CudaTierDefaults d = cuda_tier_defaults(s89_24, ctx_part, true);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_Q8_PREFILL_GRP", "0"))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_Q8_PREFILL_GRP", "32"))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_DENSE_Q8_REQUANT", "0"))
                  .find("q8_prefill_grp=256") != std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_Q8_TC", "0"))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_DENSE_TC", "0"))
                  .find("q8_prefill_grp") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_DENSE_TC", "0"))
                  .find("cuda_f32_small_tf32") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_CUDA_PREFILL_BF16_ACT", "0"))
                  .find("cuda_agg_bf16_r") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_GR_NORM_Q8_FUSED", "0"))
                  .find("cuda_agg_bf16_r") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_QSA_PAIR_Q8", "0"))
                  .find("qsa_pair_q8") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_QSA_SELECT_V2", "2"))
                  .find("qsa_bscores_f16acc") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_QSA_SELECT_V2", "2"))
                  .find("qsa_score_bf16") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d, env_single("STRATA_POLY_DENSE_Q8_REQUANT", "0"))
                  .find("dense_q8_requant") == std::string::npos);
    }

    // 6. Zero extrapolation: sm89-24g-linux-resident and all other tiers remain 100% unchanged.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;

        const CudaTierDefaults d_res = cuda_tier_defaults(s89_24, ctx_res, true);
        CHECK(!d_res.cuda_f32_small_tf32 && !d_res.cuda_agg_bf16_r && !d_res.cuda_q8_ldsm_pipe64 &&
              d_res.q8_prefill_grp == 0 && d_res.mtp_draft_tier0_rows == 0 && !d_res.draft_graph &&
              !d_res.qsa_gather_epoch_reuse && !d_res.cuda_vmm_inplace_resize && !d_res.auto_ple_direct &&
              !d_res.ple_global_prefetch && d_res.ple_win_stride == 0 && d_res.dense_tc_skip_output_note &&
              d_res.cuda_q8_ldsm_pipe);
        const CudaTierDefaults de_res = cuda_tier_defaults_early(s89_24, false, /*partial_cache_expected=*/false, true);
        CHECK(de_res.dense_tc_skip_output_note && de_res.cuda_kv_cow && de_res.shared_hn_scratch &&
              !de_res.ple_global_prefetch && !de_res.cuda_agg_bf16_r && !de_res.cuda_f32_small_tf32 &&
              !de_res.cuda_q8_ldsm_pipe64 && de_res.q8_prefill_grp == 0);
        const CudaTierDefaults de_res_dump = cuda_tier_defaults_early(
            s89_24, false, /*partial_cache_expected=*/false, true, true, false, false, false, /*dump=*/true);
        CHECK(de_res_dump.dense_tc_skip_output_note && de_res_dump.cuda_kv_cow && !de_res_dump.ple_global_prefetch);
        const CudaTierDefaults de_res_muse = cuda_tier_defaults_early(
            s89_24, false, /*partial_cache_expected=*/false, true, true, false, /*is_muse_glimmer=*/true);
        CHECK(de_res_muse.dense_tc_skip_output_note && de_res_muse.cuda_kv_cow && !de_res_muse.ple_global_prefetch);

        const CudaTierDefaults d_16w = cuda_tier_defaults(s89_16, ctx_part, true);
        CHECK(d_16w.cuda_f32_small_tf32 && d_16w.cuda_agg_bf16_r && d_16w.cuda_agg_win_outer == 65536 &&
              d_16w.q8_prefill_grp == 0 && d_16w.cuda_qsa_score_bf16 && d_16w.cuda_agg_async_return &&
              d_16w.cuda_agg_async_return_min_tokens == 32768);

        const CudaTierDefaults d_w8_16 =
            cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true);
        CHECK(!d_w8_16.cuda_f32_small_tf32 && !d_w8_16.cuda_agg_bf16_r && !d_w8_16.cuda_q8_ldsm_pipe64 &&
              d_w8_16.q8_prefill_grp == 0);

        const CudaTierDefaults d_96 = cuda_tier_defaults(make_linux96g_topo(), ctx_res, true);
        CHECK(!d_96.cuda_f32_small_tf32 && !d_96.cuda_agg_bf16_r && !d_96.cuda_q8_ldsm_pipe64 &&
              d_96.q8_prefill_grp == 1);

        const CudaTierDefaults d_gb10 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true);
        CHECK(!d_gb10.cuda_f32_small_tf32 && !d_gb10.cuda_agg_bf16_r && !d_gb10.cuda_q8_ldsm_pipe64 &&
              d_gb10.q8_prefill_grp == 0);

        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(defaults_equal(cuda_tier_defaults(l4, ctx_part, true), baseline));
        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(defaults_equal(cuda_tier_defaults(sm86, ctx_part, true), baseline));
    }
}

void test_sm120_batch_hostkv_idx_pool_fp16() {
    const CudaHwTopo t96 = make_linux96g_topo();

    CudaTierContext ctx_on{};
    ctx_on.all_cached = true;
    ctx_on.split = false;
    ctx_on.dump = false;
    ctx_on.is_muse_glimmer = false;
    ctx_on.kv_block_cache = true;
    ctx_on.batch = 64;
    ctx_on.free_vram_bytes = 20 * kGiB;

    // 1. Positive activation in BOTH early_d and final_d on sm120-96g-linux && !is_muse_glimmer && !dump &&
    //    kv_block_cache && batch > 0 (coupled with idx_pool_fp16_tc).
    const CudaTierDefaults early_on = cuda_tier_defaults_early(
        t96, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
        /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/false,
        /*kv_nvfp4=*/true, /*dump=*/false, -1, -1, /*batch=*/64, /*kv_block_cache=*/true);
    const CudaTierDefaults final_on = cuda_tier_defaults(t96, ctx_on, /*autotune=*/true);
    CHECK(early_on.idx_pool_fp16 && early_on.idx_pool_fp16_tc);
    CHECK(final_on.idx_pool_fp16 && final_on.idx_pool_fp16_tc);

    // batch == 1 boundary also enables idx_pool_fp16 in both early_d and final_d.
    {
        CudaTierContext ctx_b1 = ctx_on;
        ctx_b1.batch = 1;
        const CudaTierDefaults early_b1 = cuda_tier_defaults_early(
            t96, false, false, true, true, false, false, true, false, -1, -1, /*batch=*/1, /*kv_block_cache=*/true);
        const CudaTierDefaults final_b1 = cuda_tier_defaults(t96, ctx_b1, true);
        CHECK(early_b1.idx_pool_fp16 && early_b1.idx_pool_fp16_tc);
        CHECK(final_b1.idx_pool_fp16 && final_b1.idx_pool_fp16_tc);
    }

    // 2. All negative gates on sm120-96g-linux (both early_d and final_d).
    {
        // batch == 0
        CudaTierContext ctx_b0 = ctx_on;
        ctx_b0.batch = 0;
        CHECK(!cuda_tier_defaults(t96, ctx_b0, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, true, false, -1, -1, 0, true)
                   .idx_pool_fp16);

        // batch < 0
        CudaTierContext ctx_bneg = ctx_on;
        ctx_bneg.batch = -1;
        CHECK(!cuda_tier_defaults(t96, ctx_bneg, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, true, false, -1, -1, -1, true)
                   .idx_pool_fp16);

        // !kv_block_cache (including default arg = false)
        CudaTierContext ctx_nokv = ctx_on;
        ctx_nokv.kv_block_cache = false;
        CHECK(!cuda_tier_defaults(t96, ctx_nokv, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, true, false, -1, -1, 64, false)
                   .idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, true, false, -1, -1, 64)
                   .idx_pool_fp16);

        // dump == true
        CudaTierContext ctx_dump = ctx_on;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(t96, ctx_dump, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, true, true, -1, -1, 64, true)
                   .idx_pool_fp16);

        // is_muse_glimmer == true
        CudaTierContext ctx_muse = ctx_on;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, ctx_muse, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, true, true, false, -1, -1, 64, true)
                   .idx_pool_fp16);

        // split == true
        CudaTierContext ctx_split = ctx_on;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(t96, ctx_split, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, true, false, true, true, false, false, true, false, -1, -1, 64, true)
                   .idx_pool_fp16);

        // partial_cache (!all_cached / partial_cache_expected == true)
        CudaTierContext ctx_part = ctx_on;
        ctx_part.all_cached = false;
        CHECK(!cuda_tier_defaults(t96, ctx_part, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, true, true, true, false, false, true, false, -1, -1, 64, true)
                   .idx_pool_fp16);

        // autotune == false
        CHECK(!cuda_tier_defaults(t96, ctx_on, false).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(t96, false, false, false, true, false, false, true, false, -1, -1, 64, true)
                   .idx_pool_fp16);
    }

    // 3. Explicit rollback & cross-feature exclusion checks + format_cuda_tier_precision_switches().
    {
        auto empty_env = [](const char*) noexcept -> const char* { return nullptr; };
        const std::string p_on = format_cuda_tier_precision_switches(final_on, empty_env);
        CHECK(p_on.find("idx_pool_fp16,idx_pool_fp16_tc") == 0u);

        // Non-kv_block_cache or batch == 0 omits idx_pool_fp16 and idx_pool_fp16_tc.
        CudaTierContext ctx_nokv = ctx_on;
        ctx_nokv.kv_block_cache = false;
        const std::string p_nokv = format_cuda_tier_precision_switches(
            cuda_tier_defaults(t96, ctx_nokv, true), empty_env);
        CHECK(p_nokv.find("idx_pool_fp16") == std::string::npos);

        // Explicit STRATA_POLY_IDX_POOL_FP16=0 rolls back cleanly.
        CHECK(!resolve_cuda_idx_pool_fp16_enabled("0", nullptr, nullptr, final_on.idx_pool_fp16));
        auto fp16_off = [](const char* name) noexcept -> const char* {
            return std::strcmp(name, "STRATA_POLY_IDX_POOL_FP16") == 0 ? "0" : nullptr;
        };
        CHECK(format_cuda_tier_precision_switches(final_on, fp16_off).find("idx_pool_fp16") == std::string::npos);

        // Explicit STRATA_POLY_IDX_POOL_FP16_TC=0 excludes auto idx_pool_fp16.
        CHECK(cuda_idx_pool_fp16_excluded_by_tc(nullptr, "0", final_on.idx_pool_fp16));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled(nullptr, "0", nullptr, final_on.idx_pool_fp16));
        auto tc_off = [](const char* name) noexcept -> const char* {
            return std::strcmp(name, "STRATA_POLY_IDX_POOL_FP16_TC") == 0 ? "0" : nullptr;
        };
        CHECK(format_cuda_tier_precision_switches(final_on, tc_off).find("idx_pool_fp16") == std::string::npos);

        // Explicit STRATA_POLY_CUDA_KV_COW=1 excludes auto idx_pool_fp16.
        CHECK(cuda_idx_pool_fp16_excluded_by_kv_cow(nullptr, "1", final_on.idx_pool_fp16));
        CHECK(!resolve_cuda_idx_pool_fp16_enabled(nullptr, nullptr, "1", final_on.idx_pool_fp16));
        auto cow_on = [](const char* name) noexcept -> const char* {
            return std::strcmp(name, "STRATA_POLY_CUDA_KV_COW") == 0 ? "1" : nullptr;
        };
        CHECK(format_cuda_tier_precision_switches(final_on, cow_on).find("idx_pool_fp16") == std::string::npos);
    }

    // 4. Cross-tier isolation: non-Win8G tiers stay !idx_pool_fp16 even with kv_block_cache=true, batch=64.
    {
        CudaTierContext ctx_part_on = ctx_on;
        ctx_part_on.all_cached = false;

        CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_on, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part_on, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(make_sm89_24g_linux_topo(), false, false, true, true, false, false, true,
                                        false, -1, -1, 64, true)
                   .idx_pool_fp16);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part_on, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, true, true, true, false, false, true,
                                        false, -1, -1, 64, true)
                   .idx_pool_fp16);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_on, true).idx_pool_fp16);
        CHECK(!cuda_tier_defaults_early(make_sm121_gb10_topo(), false, false, true, true, false, false, true,
                                        false, -1, -1, 64, true)
                   .idx_pool_fp16);
        CudaTierContext ctx_gb10_muse = ctx_on;
        ctx_gb10_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_gb10_muse, true).idx_pool_fp16);

        for (auto [maj, min, vram] : std::vector<std::tuple<int, int, uint64_t>>{
                 {9, 0, 80 * kGiB}, {10, 0, 96 * kGiB}}) {
            CudaHwTopo tu = make_linux96g_topo(vram);
            tu.sm_major = maj;
            tu.sm_minor = min;
            CHECK(!cuda_tier_defaults(tu, ctx_on, true).idx_pool_fp16);
            CHECK(!cuda_tier_defaults(tu, ctx_part_on, true).idx_pool_fp16);
            CHECK(!cuda_tier_defaults_early(tu, false, false, true, true, false, false, true, false, -1, -1, 64, true)
                       .idx_pool_fp16);
        }
    }
}

void test_sm120_hk_regslab_ple_mlock_graduation() {
    const CudaHwTopo t96 = make_linux96g_topo();

    // 1. Settled positive activation strictly on sm120-96g-linux && !is_muse_glimmer && !dump && kv_block_cache && batch > 0.
    CudaTierContext ctx_on{};
    ctx_on.all_cached = true;
    ctx_on.split = false;
    ctx_on.dump = false;
    ctx_on.is_muse_glimmer = false;
    ctx_on.kv_block_cache = true;
    ctx_on.batch = 64;
    ctx_on.free_vram_bytes = 20 * kGiB;

    const CudaTierDefaults d_on = cuda_tier_defaults(t96, ctx_on, /*autotune=*/true);
    CHECK(d_on.cuda_hk_regslab_ple_mlock);
    // Pure memory management optimization (0-ULP): must NOT appear in precision switches.
    CHECK(format_cuda_tier_precision_switches(d_on, [](const char*) -> const char* { return nullptr; })
              .find("regslab") == std::string::npos);

    // 2. Settled gating negatives on sm120-96g-linux.
    {
        CudaTierContext c = ctx_on;
        c.kv_block_cache = false;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        c = ctx_on;
        c.batch = 0;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        c = ctx_on;
        c.batch = -1;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        c = ctx_on;
        c.dump = true;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        c = ctx_on;
        c.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        c = ctx_on;
        c.split = true;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        c = ctx_on;
        c.all_cached = false;
        CHECK(!cuda_tier_defaults(t96, c, true).cuda_hk_regslab_ple_mlock);

        CHECK(!cuda_tier_defaults(t96, ctx_on, /*autotune=*/false).cuda_hk_regslab_ple_mlock);
    }

    // 3. Early defaults on sm120-96g-linux: enabled iff !split && !partial_cache_expected && autotune &&
    //    !is_muse_glimmer && !dump && batch > 0 (needed before Engine::alloc()'s make_cuda_hk_chunk_ops()).
    {
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, false, -1, -1, 0)
                   .cuda_hk_regslab_ple_mlock);
        CHECK(cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, false, -1, -1, 1)
                  .cuda_hk_regslab_ple_mlock);
        CHECK(cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, false, -1, -1, 64)
                  .cuda_hk_regslab_ple_mlock);
        // Negative gates on early defaults:
        CHECK(!cuda_tier_defaults_early(t96, false, false, false, true, false, false, false, false, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);
        CHECK(!cuda_tier_defaults_early(t96, true, false, true, true, false, false, false, false, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);
        CHECK(!cuda_tier_defaults_early(t96, false, true, true, true, false, false, false, false, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, /*is_muse=*/true, false, false, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, /*dump=*/true, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);
    }

    // 4. Cross-tier isolation (settled & early): strictly OFF on every other tier and unmeasured GPU.
    {
        CudaTierContext ctx_part = ctx_on;
        ctx_part.all_cached = false;

        for (const CudaHwTopo& other : {make_sm89_24g_linux_topo(), make_sm89_16g_wddm_topo(),
                                        make_win8g_topo(8 * kGiB, 32 * kGiB), make_win8g_topo(8 * kGiB, 16 * kGiB),
                                        make_sm121_gb10_topo()}) {
            CHECK(!cuda_tier_defaults(other, ctx_on, true, /*low_ram_opt_in=*/true).cuda_hk_regslab_ple_mlock);
            CHECK(!cuda_tier_defaults(other, ctx_part, true, /*low_ram_opt_in=*/true).cuda_hk_regslab_ple_mlock);
            CHECK(!cuda_tier_defaults_early(other, false, false, true, true, true, false, false, false, -1, -1, 64)
                       .cuda_hk_regslab_ple_mlock);
            CHECK(!cuda_tier_defaults_early(other, false, true, true, true, true, false, false, false, -1, -1, 64)
                       .cuda_hk_regslab_ple_mlock);
        }

        // Unmeasured Windows / WDDM 96G Blackwell or 32G sm_120 Linux must stay OFF.
        CudaHwTopo t96_win = t96;
        t96_win.is_windows = true;
        CHECK(!cuda_tier_defaults(t96_win, ctx_on, true).cuda_hk_regslab_ple_mlock);
        CHECK(!cuda_tier_defaults_early(t96_win, false, false, true, true, false, false, false, false, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);

        CudaHwTopo t32_lin = t96;
        t32_lin.total_vram_bytes = 32 * kGiB;
        CHECK(!cuda_tier_defaults(t32_lin, ctx_on, true).cuda_hk_regslab_ple_mlock);
        CHECK(!cuda_tier_defaults_early(t32_lin, false, false, true, true, false, false, false, false, -1, -1, 64)
                   .cuda_hk_regslab_ple_mlock);
    }

    // 5. Bit-slot word-2 bit 15 (logical bit 143) pack/unpack, seqlock round-trip, and pure resolver.
    {
        constexpr size_t kBit =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_regslab_ple_mlock);
        static_assert(kBit == 143u && kBit / 64u == 2u && kBit % 64u == 15u,
                      "cuda_hk_regslab_ple_mlock must auto-number to word 2 bit 15 (logical bit 143)");
        static_assert(resolve_cuda_hk_regslab_ple_mlock_enabled(-1, true, true));
        static_assert(!resolve_cuda_hk_regslab_ple_mlock_enabled(-1, false, true));
        static_assert(!resolve_cuda_hk_regslab_ple_mlock_enabled(-1, true, false));
        static_assert(!resolve_cuda_hk_regslab_ple_mlock_enabled(0, true, true));
        static_assert(resolve_cuda_hk_regslab_ple_mlock_enabled(1, false, false));

        CudaTierDefaults d_only{};
        d_only.cuda_hk_regslab_ple_mlock = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 15));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_hk_regslab_ple_mlock);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_hk_regslab_ple_mlock);
    }
}

void test_cuda_agg_async_return_min_tokens_field() {
    // 1. Default baseline is 0; graduated strictly on sm89-16g-wddm-32g (!is_muse_glimmer && !dump && autotune),
    //    zero extrapolation across all other tiers and gating negatives.
    const CudaTierDefaults base{};
    CHECK(base.cuda_agg_async_return_min_tokens == 0);

    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;

    const CudaHwTopo w8_32 = make_win8g_topo(8 * kGiB, 32 * kGiB);
    const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
    const CudaHwTopo l96 = make_linux96g_topo();
    const CudaHwTopo gb10 = make_sm121_gb10_topo();

    const CudaTierDefaults d_w8_16 = cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true);
    CHECK(d_w8_16.cuda_agg_async_return);
    CHECK(d_w8_16.cuda_agg_async_return_min_tokens == 0);

    const CudaTierDefaults d_s89_16 = cuda_tier_defaults(s89_16, ctx_part, true);
    CHECK(d_s89_16.cuda_agg_async_return);
    CHECK(d_s89_16.cuda_agg_async_return_min_tokens == 32768);
    CHECK(d_s89_16.cuda_agg_win_outer == 65536);
    CHECK(d_s89_16.cuda_qsa_score_bf16);

    CudaTierContext ctx_part_dump = ctx_part;
    ctx_part_dump.dump = true;
    CudaTierContext ctx_part_muse = ctx_part;
    ctx_part_muse.is_muse_glimmer = true;
    CudaTierContext ctx_part_split = ctx_part;
    ctx_part_split.split = true;

    const CudaTierDefaults zero_min_tokens_tiers[] = {
        cuda_tier_defaults(w8_32, ctx_part, true),
        d_w8_16,
        cuda_tier_defaults(s89_24, ctx_res, true),
        cuda_tier_defaults(s89_24, ctx_part, true),
        cuda_tier_defaults(l96, ctx_res, true),
        cuda_tier_defaults(gb10, ctx_res, true),
        cuda_tier_defaults(s89_16, ctx_part_dump, true),
        cuda_tier_defaults(s89_16, ctx_part_muse, true),
        cuda_tier_defaults(s89_16, ctx_part_split, true),
        cuda_tier_defaults(s89_16, ctx_res, true),
        cuda_tier_defaults(s89_16, ctx_part, false),
        cuda_tier_defaults_early(w8_32, false, true, true),
        cuda_tier_defaults_early(w8_16, false, true, true, true, true),
        cuda_tier_defaults_early(s89_24, false, true, true),
        cuda_tier_defaults_early(s89_16, false, true, true),
    };
    for (const auto& td : zero_min_tokens_tiers) {
        CHECK(td.cuda_agg_async_return_min_tokens == 0);
    }
    CHECK(!cuda_tier_defaults(s89_16, ctx_part_dump, true).cuda_agg_async_return);
    CHECK(!cuda_tier_defaults(s89_16, ctx_part_muse, true).cuda_agg_async_return);
    CHECK(!cuda_tier_defaults(s89_16, ctx_part_split, true).cuda_agg_async_return);
    CHECK(!cuda_tier_defaults(s89_16, ctx_res, true).cuda_agg_async_return);
    CHECK(!cuda_tier_defaults(s89_16, ctx_part, false).cuda_agg_async_return);
    CHECK(!cuda_tier_defaults_early(s89_16, false, true, true).cuda_agg_async_return);

    // 2. count_active_cuda_tier_features() counts non-zero cuda_agg_async_return_min_tokens.
    CudaTierDefaults d_custom{};
    d_custom.cuda_agg_async_return = true;
    d_custom.cuda_agg_async_return_min_tokens = 32768;
    CHECK(count_active_cuda_tier_features(d_custom) == 2);

    // 3. Tear-free seqlock round-trip (custom + full sm89-16g-wddm-32g tier) + multi-threaded stress + reset restore 0.
    set_active_cuda_tier_defaults(d_s89_16);
    {
        const CudaTierDefaults snap_16w = active_cuda_tier_defaults();
        CHECK(snap_16w.cuda_qsa_score_bf16);
        CHECK(snap_16w.cuda_agg_win_outer == 65536);
        CHECK(snap_16w.cuda_agg_async_return);
        CHECK(snap_16w.cuda_agg_async_return_min_tokens == 32768);
        CHECK(defaults_equal(snap_16w, d_s89_16));
    }
    set_active_cuda_tier_defaults(d_custom);
    const CudaTierDefaults snap = active_cuda_tier_defaults();
    CHECK(snap.cuda_agg_async_return);
    CHECK(snap.cuda_agg_async_return_min_tokens == 32768);
    CHECK(defaults_equal(snap, d_custom));

    {
        std::atomic<bool> done{false};
        std::atomic<uint64_t> torn{0};
        const CudaTierDefaults pair[2] = {base, d_custom};
        std::thread readers[2];
        for (int r = 0; r < 2; ++r) {
            readers[r] = std::thread([&]() {
                uint64_t n = 0;
                while (!done.load(std::memory_order_acquire) || n < 500) {
                    const CudaTierDefaults s = active_cuda_tier_defaults();
                    const bool ok = defaults_equal(s, base) || defaults_equal(s, d_custom);
                    if (!ok || (s.cuda_agg_async_return != (s.cuda_agg_async_return_min_tokens == 32768))) {
                        torn.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++n;
                }
            });
        }
        std::thread writers[2];
        for (int w = 0; w < 2; ++w) {
            writers[w] = std::thread([&, w]() {
                for (int i = 0; i < 8000; ++i) {
                    set_active_cuda_tier_defaults(pair[(i + w) & 1]);
                }
            });
        }
        for (auto& t : writers) t.join();
        done.store(true, std::memory_order_release);
        for (auto& t : readers) t.join();
        CHECK(torn.load() == 0);
    }

    reset_active_cuda_tier_defaults();
    CHECK(active_cuda_tier_defaults().cuda_agg_async_return_min_tokens == 0);
}

void test_sm120_8g_moe_kquant_tc_ext_graduation() {
    const CudaHwTopo w8_32 = make_win8g_topo();
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.free_vram_bytes = 2 * kGiB;
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 16 * kGiB;

    // 1. Strictly ON on sm120-8g-wddm-32g settled (!is_muse_glimmer && !dump && autotune=true).
    const CudaTierDefaults d_w8 = cuda_tier_defaults(w8_32, ctx_part, true);
    CHECK(d_w8.cuda_moe_kquant_tc && d_w8.cuda_moe_kquant_tc_ext);
    CHECK(count_active_cuda_tier_features(d_w8) == 69);

    // 2. Strictly OFF on dump, is_muse_glimmer, split, all_cached, autotune=false, and early defaults.
    {
        CudaTierContext c_dump = ctx_part;
        c_dump.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(w8_32, c_dump, true);
        CHECK(d_dump.cuda_moe_kquant_tc && !d_dump.cuda_moe_kquant_tc_ext);

        CudaTierContext c_muse = ctx_part;
        c_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_muse = cuda_tier_defaults(w8_32, c_muse, true);
        CHECK(d_muse.cuda_moe_kquant_tc && !d_muse.cuda_moe_kquant_tc_ext);

        CudaTierContext c_split = ctx_part;
        c_split.split = true;
        CHECK(!cuda_tier_defaults(w8_32, c_split, true).cuda_moe_kquant_tc_ext);

        CHECK(!cuda_tier_defaults(w8_32, ctx_res, true).cuda_moe_kquant_tc_ext);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, false).cuda_moe_kquant_tc_ext);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).cuda_moe_kquant_tc_ext);
    }

    // 3. Verified sm89-24g-linux-resident ON; zero extrapolation to EVERY other unmeasured tier
    //    (including sm89-24g-linux-partial and sm89-16g-wddm-32g where base cuda_moe_kquant_tc is ON).
    {
        const CudaTierDefaults d_w8_16 =
            cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true);
        CHECK(!d_w8_16.cuda_moe_kquant_tc && !d_w8_16.cuda_moe_kquant_tc_ext);

        const CudaTierDefaults d_89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true);
        CHECK(d_89p.cuda_moe_kquant_tc && !d_89p.cuda_moe_kquant_tc_ext);
        const CudaTierDefaults d_89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true);
        CHECK(d_89r.cuda_moe_kquant_tc && d_89r.cuda_moe_kquant_tc_ext);

        const CudaTierDefaults d_89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true);
        CHECK(d_89_16w.cuda_moe_kquant_tc && !d_89_16w.cuda_moe_kquant_tc_ext);

        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_moe_kquant_tc_ext);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_moe_kquant_tc_ext);
        CudaHwTopo t90 = make_linux96g_topo(80 * kGiB);
        t90.sm_major = 9;
        t90.sm_minor = 0;
        CHECK(!cuda_tier_defaults(t90, ctx_res, true).cuda_moe_kquant_tc_ext);
        CudaHwTopo sm86 = make_sm89_24g_linux_topo();
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_part, true).cuda_moe_kquant_tc_ext);
    }

    // 4. Bit-slot word-2 bit 16 (logical bit 144) pack/unpack & seqlock round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_kquant_tc_ext);
        static_assert(kBit == 144u && kBit / 64u == 2u && kBit % 64u == 16u,
                      "cuda_moe_kquant_tc_ext must auto-number to word 2 bit 16 (logical bit 144)");
        CudaTierDefaults d_only{};
        d_only.cuda_moe_kquant_tc_ext = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 16));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_moe_kquant_tc_ext);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_moe_kquant_tc_ext);
    }

    // 5. Precision summary string & STRATA_POLY_CUDA_MOE_KQUANT_TC rollback / base-gate checks.
    {
        ScopedEnv g_kq("STRATA_POLY_CUDA_MOE_KQUANT_TC");
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        CHECK(format_cuda_tier_precision_switches(d_w8).find("cuda_moe_kquant_tc_ext") != std::string::npos);
        for (const char* off_v : {"0", "off", "false", "yes"}) {
            test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", off_v);
            CHECK(format_cuda_tier_precision_switches(d_w8).find("cuda_moe_kquant_tc_ext") == std::string::npos);
        }
        for (const char* on_v : {"1", "TRUE", "on"}) {
            test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", on_v);
            CHECK(format_cuda_tier_precision_switches(d_w8).find("cuda_moe_kquant_tc_ext") != std::string::npos);
        }
        // Synthetic ext=true with base=false: omitted when env unset, included when explicit env=1.
        CudaTierDefaults d_ext_only{};
        d_ext_only.cuda_moe_kquant_tc_ext = true;
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        CHECK(format_cuda_tier_precision_switches(d_ext_only).empty());
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "1");
        CHECK(format_cuda_tier_precision_switches(d_ext_only) == "cuda_moe_kquant_tc_ext");
    }
}

void test_sm120_8g_moe_iq2_tc_graduation() {
    const CudaHwTopo w8_32 = make_win8g_topo();
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.free_vram_bytes = 2 * kGiB;

    // 1. Positive activation strictly on sm120-8g-wddm-32g (!is_muse_glimmer && !dump && autotune),
    //    independent of hc_fp8.
    const CudaTierDefaults d_w8 = cuda_tier_defaults(w8_32, ctx_part, true);
    CHECK(d_w8.cuda_moe_iq2_tc);
    {
        CudaTierContext ctx_hc = ctx_part;
        ctx_hc.hc_fp8 = true;
        CHECK(cuda_tier_defaults(w8_32, ctx_hc, true).cuda_moe_iq2_tc);
    }

    // 2. Atomic rollback on --dump, is_muse_glimmer, split, all_cached, STRATA_CUDA_AUTOTUNE=0, and early defaults.
    {
        CudaTierContext ctx_dump = ctx_part;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_dump, true).cuda_moe_iq2_tc);

        CudaTierContext ctx_muse = ctx_part;
        ctx_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_muse, true).cuda_moe_iq2_tc);

        CudaTierContext ctx_split = ctx_part;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_split, true).cuda_moe_iq2_tc);

        CudaTierContext ctx_res = ctx_part;
        ctx_res.all_cached = true;
        CHECK(!cuda_tier_defaults(w8_32, ctx_res, true).cuda_moe_iq2_tc);

        CHECK(!cuda_tier_defaults(w8_32, ctx_part, false).cuda_moe_iq2_tc);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).cuda_moe_iq2_tc);
    }

    // 3. Precision switch surfacing and STRATA_POLY_CUDA_MOE_IQ3S_TC=0 shared rollback.
    {
        auto env_none = [](const char*) noexcept -> const char* { return nullptr; };
        auto env_off = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_CUDA_MOE_IQ3S_TC") == 0 ? "0" : nullptr;
        };
        auto env_on = [](const char* k) noexcept -> const char* {
            return std::strcmp(k, "STRATA_POLY_CUDA_MOE_IQ3S_TC") == 0 ? "1" : nullptr;
        };
        CHECK(format_cuda_tier_precision_switches(d_w8, env_none).find("cuda_moe_iq2_tc") != std::string::npos);
        const std::string p_off = format_cuda_tier_precision_switches(d_w8, env_off);
        CHECK(p_off.find("cuda_moe_iq2_tc") == std::string::npos);
        CHECK(p_off.find("cuda_moe_iq3s_tc") == std::string::npos);
        CHECK(format_cuda_tier_precision_switches(d_w8, env_on).find("cuda_moe_iq2_tc") != std::string::npos);
    }

    // 4. Verified sm89-24g-linux-resident ON; zero extrapolation to EVERY other tier (including
    //    sm89-24g-linux-partial, sm120-8g-wddm-16g, sm120-96g-linux, sm121-gb10-128g-uma, sm89-16g-wddm-32g, and sm89-8g-wddm).
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;

        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true).cuda_moe_iq2_tc);

        const CudaHwTopo t96 = make_linux96g_topo();
        CHECK(!cuda_tier_defaults(t96, ctx_res, true).cuda_moe_iq2_tc);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true).cuda_moe_iq2_tc);

        const CudaHwTopo gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(gb10, ctx_res, true).cuda_moe_iq2_tc);

        const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
        CHECK(cuda_tier_defaults(s89_24, ctx_res, true).cuda_moe_iq2_tc);
        CHECK(!cuda_tier_defaults(s89_24, ctx_part, true).cuda_moe_iq2_tc);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, false).cuda_moe_iq2_tc);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true).cuda_moe_iq2_tc);

        const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
        CHECK(!cuda_tier_defaults(s89_16, ctx_part, true).cuda_moe_iq2_tc);

        CudaHwTopo s89_8 = make_sm89_16g_wddm_topo();
        s89_8.total_vram_bytes = 8 * kGiB;
        CHECK(!cuda_tier_defaults(s89_8, ctx_part, true).cuda_moe_iq2_tc);
    }

    // 5. Bit-slot word-2 bit 17 (logical bit 145) pack/unpack & active_cuda_tier_defaults seqlock round-trip.
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_iq2_tc);
        static_assert(kBit == 145u && kBit / 64u == 2u && kBit % 64u == 17u,
                      "cuda_moe_iq2_tc must auto-number to word 2 bit 17 (logical bit 145)");

        CudaTierDefaults d_only{};
        d_only.cuda_moe_iq2_tc = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 17));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_moe_iq2_tc);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_moe_iq2_tc);
    }
}

void test_sm89_24g_partial_dn_strip_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;

    // 1. Positive: settled sm89-24g-linux-partial (!is_muse_glimmer && !dump && autotune).
    CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_moe_kquant_dn_strip);

    // 2. Negative gates on sm89-24g-linux-partial: dump, is_muse_glimmer, split, all_cached, autotune=false, early.
    {
        CudaTierContext c = ctx_part;
        c.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_moe_kquant_dn_strip);

        c = ctx_part;
        c.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_moe_kquant_dn_strip);

        c = ctx_part;
        c.split = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_moe_kquant_dn_strip);

        c = ctx_part;
        c.all_cached = true;
        c.free_vram_bytes = 20 * kGiB;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_moe_kquant_dn_strip);

        CHECK(!cuda_tier_defaults(s89_24, ctx_part, /*autotune=*/false).cuda_moe_kquant_dn_strip);
        CHECK(!cuda_tier_defaults_early(s89_24, false, /*partial_cache_expected=*/true, true).cuda_moe_kquant_dn_strip);
        CHECK(!cuda_tier_defaults_early(s89_24, false, /*partial_cache_expected=*/false, true).cuda_moe_kquant_dn_strip);
    }

    // 3. Zero extrapolation across EVERY other verified tier and unmeasured GPU.
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;

        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 32 * kGiB), ctx_part, true).cuda_moe_kquant_dn_strip);
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true)
                   .cuda_moe_kquant_dn_strip);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_moe_kquant_dn_strip);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_moe_kquant_dn_strip);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_moe_kquant_dn_strip);

        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_part, true).cuda_moe_kquant_dn_strip);

        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_part, true).cuda_moe_kquant_dn_strip);
    }

    // 4. Bit-slot word-2 bit 18 (logical bit 146) pack/unpack & seqlock round-trip.
    {
        constexpr size_t kBit =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_moe_kquant_dn_strip);
        static_assert(kBit == 146u && kBit / 64u == 2u && kBit % 64u == 18u,
                      "cuda_moe_kquant_dn_strip must auto-number to word 2 bit 18 (logical bit 146)");
        CudaTierDefaults d_only{};
        d_only.cuda_moe_kquant_dn_strip = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 18));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_moe_kquant_dn_strip);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_moe_kquant_dn_strip);
    }
}

void test_sm89_24g_partial_hybrid_cold_graduation() {
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;

    CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_hybrid_cold);
    {
        CudaTierContext c = ctx_part;
        c.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_hybrid_cold);
        c = ctx_part;
        c.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_hybrid_cold);
        c = ctx_part;
        c.split = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_hybrid_cold);
        c = ctx_part;
        c.all_cached = true;
        c.free_vram_bytes = 20 * kGiB;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults(s89_24, ctx_part, false).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true).cuda_hybrid_cold);
    }
    {
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 32 * kGiB), ctx_part, true).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_hybrid_cold);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_hybrid_cold);
    }
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hybrid_cold);
        static_assert(kBit == 147u && kBit / 64u == 2u && kBit % 64u == 19u,
                      "cuda_hybrid_cold must auto-number to word 2 bit 19 (logical bit 147)");
        CudaTierDefaults d_only{};
        d_only.cuda_hybrid_cold = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 19));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_hybrid_cold);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_hybrid_cold);
    }
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::coalesce_wave_stabilize_auto);
        static_assert(kBit == 149u && kBit / 64u == 2u && kBit % 64u == 21u,
                      "coalesce_wave_stabilize_auto must auto-number to word 2 bit 21 (logical bit 149)");
        CudaTierDefaults d_only{};
        d_only.coalesce_wave_stabilize_auto = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 21));
        CHECK(format_cuda_info_auto_flags(d_only) == " coalesce_wave_stabilize_auto=1");
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().coalesce_wave_stabilize_auto);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().coalesce_wave_stabilize_auto);
    }
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_fdec_wave_k64);
        static_assert(kBit == 154u && kBit / 64u == 2u && kBit % 64u == 26u,
                      "muse_fdec_wave_k64 must auto-number to word 2 bit 26 (logical bit 154)");
        CudaTierDefaults d_only{};
        d_only.muse_fdec_wave_k64 = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 26));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().muse_fdec_wave_k64);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().muse_fdec_wave_k64);

        // Strict hardware-tier whitelist check: sm120-96g-linux Muse (!dump) only; OFF on sm121/sm89/wddm/qwen4/dump/AUTOTUNE=0.
        CudaTierContext ctx_muse{};
        ctx_muse.all_cached = true;
        ctx_muse.free_vram_bytes = 20 * kGiB;
        ctx_muse.is_muse_glimmer = true;
        CHECK(cuda_tier_defaults(make_linux96g_topo(), ctx_muse, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_muse, false).muse_fdec_wave_k64);
        {
            CudaTierContext ctx_dump = ctx_muse;
            ctx_dump.dump = true;
            CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_dump, true).muse_fdec_wave_k64);
            CudaTierContext ctx_qwen = ctx_muse;
            ctx_qwen.is_muse_glimmer = false;
            CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_qwen, true).muse_fdec_wave_k64);
        }
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_muse, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_muse, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_muse, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_muse, true).muse_fdec_wave_k64);
        {
            CudaTierContext ctx_part = ctx_muse;
            ctx_part.all_cached = false;
            CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, true).muse_fdec_wave_k64);
            CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).muse_fdec_wave_k64);
            CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true).muse_fdec_wave_k64);
            CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_part, true).muse_fdec_wave_k64);
        }
        CHECK(!cuda_tier_defaults_early(make_sm121_gb10_topo(), false, false, true, false, false, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults_early(make_sm89_24g_linux_topo(), false, false, true, false, false, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults_early(make_sm89_16g_wddm_topo(), false, false, true, false, false, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults_early(make_win8g_topo(), false, true, true, false, false, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults_early(make_linux96g_topo(), false, false, true, false, false, true).muse_fdec_wave_k64);
        CHECK(!cuda_tier_defaults_early(make_linux96g_topo(), false, false, false, false, false, true).muse_fdec_wave_k64);
    }
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_fattn_mxf4qk);
        static_assert(kBit == 155u && kBit / 64u == 2u && kBit % 64u == 27u,
                      "muse_fattn_mxf4qk must auto-number to word 2 bit 27 (logical bit 155)");
        CudaTierDefaults d_only{};
        d_only.muse_fattn_mxf4qk = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 27));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().muse_fattn_mxf4qk);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().muse_fattn_mxf4qk);

        // Explicit matrix for muse_fattn_mxf4qk: ON strictly on sm120-96g-linux && is_muse_glimmer && !dump
        // (gated on nv4_eff), OFF on qwen4, --dump, sm121, sm89, wddm, !all_cached, split, AUTOTUNE=0,
        // and STRATA_CUDA_MUSE_NVFP4_D128=0 (muse_nvfp4_d128_env=0).
        const CudaHwTopo topo96 = make_linux96g_topo();
        CudaTierContext ctx_ok{};
        ctx_ok.all_cached = true;
        ctx_ok.is_muse_glimmer = true;
        ctx_ok.kv_nvfp4 = true;
        ctx_ok.free_vram_bytes = 20 * kGiB;
        CHECK(cuda_tier_defaults(topo96, ctx_ok, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults_early(topo96, false, false, true, false, false, true, true, false)
                   .muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults(topo96, ctx_ok, false).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults(topo96, ctx_ok, true, false, -1, 0).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults_early(topo96, false, false, true, false, false, true, true, false, -1, 0)
                   .muse_fattn_mxf4qk);

        CudaTierContext ctx_qwen = ctx_ok;
        ctx_qwen.is_muse_glimmer = false;
        CHECK(!cuda_tier_defaults(topo96, ctx_qwen, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults_early(topo96, false, false, true, false, false, false, true, false)
                   .muse_fattn_mxf4qk);

        CudaTierContext ctx_dump = ctx_ok;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(topo96, ctx_dump, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults_early(topo96, false, false, true, false, false, true, true, true)
                   .muse_fattn_mxf4qk);

        CudaTierContext ctx_part = ctx_ok;
        ctx_part.all_cached = false;
        CHECK(!cuda_tier_defaults(topo96, ctx_part, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults_early(topo96, false, true, true, false, false, true, true, false)
                   .muse_fattn_mxf4qk);

        CudaTierContext ctx_split = ctx_ok;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(topo96, ctx_split, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults_early(topo96, true, false, true, false, false, true, true, false)
                   .muse_fattn_mxf4qk);

        CudaHwTopo topo96_wddm = topo96;
        topo96_wddm.is_wddm = true;
        CHECK(!cuda_tier_defaults(topo96_wddm, ctx_ok, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_ok, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_ok, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_ok, true).muse_fattn_mxf4qk);
        CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, true).muse_fattn_mxf4qk);
    }
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::muse_nvfp4_weight_cache);
        static_assert(kBit == 156u && kBit / 64u == 2u && kBit % 64u == 28u,
                      "muse_nvfp4_weight_cache must auto-number to word 2 bit 28 (logical bit 156)");
        CudaTierDefaults d_only{};
        d_only.muse_nvfp4_weight_cache = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 28));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().muse_nvfp4_weight_cache);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().muse_nvfp4_weight_cache);
    }
    {
        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_muse_co_df2_fair_share);
        static_assert(kBit == 157u && kBit / 64u == 2u && kBit % 64u == 29u,
                      "cuda_muse_co_df2_fair_share must auto-number to word 2 bit 29 (logical bit 157)");
        CudaTierDefaults d_only{};
        d_only.cuda_muse_co_df2_fair_share = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 29));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_muse_co_df2_fair_share);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_muse_co_df2_fair_share);
    }
    // Track P4: cuda_agg_coread_borrow strictly scoped to settled sm89-24g-linux-partial (!is_muse_glimmer && !dump).
    {
        CHECK(cuda_tier_defaults(s89_24, ctx_part, true).cuda_agg_coread_borrow);
        CudaTierContext c = ctx_part;
        c.dump = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_agg_coread_borrow);
        c = ctx_part;
        c.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_agg_coread_borrow);
        c = ctx_part;
        c.split = true;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_agg_coread_borrow);
        c = ctx_part;
        c.all_cached = true;
        c.free_vram_bytes = 20 * kGiB;
        CHECK(!cuda_tier_defaults(s89_24, c, true).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults(s89_24, ctx_part, false).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true).cuda_agg_coread_borrow);

        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 32 * kGiB), ctx_part, true).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_agg_coread_borrow);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_agg_coread_borrow);
        CudaHwTopo sm86 = s89_24;
        sm86.sm_major = 8;
        sm86.sm_minor = 6;
        CHECK(!cuda_tier_defaults(sm86, ctx_part, true).cuda_agg_coread_borrow);
        CudaHwTopo l4 = s89_24;
        l4.sm_count = 58;
        CHECK(!cuda_tier_defaults(l4, ctx_part, true).cuda_agg_coread_borrow);

        constexpr size_t kBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_agg_coread_borrow);
        static_assert(kBit == 158u && kBit / 64u == 2u && kBit % 64u == 30u,
                      "cuda_agg_coread_borrow must auto-number to word 2 bit 30 (logical bit 158)");
        CudaTierDefaults d_only{};
        d_only.cuda_agg_coread_borrow = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 30));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_agg_coread_borrow);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_agg_coread_borrow);
    }
}

void test_sm120_8g_w4_qsa_harvest_graduation() {
    const CudaHwTopo w8_32 = make_win8g_topo();
    const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
    const CudaTierDefaults baseline{};

    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;
    ctx_part.dump = false;
    ctx_part.is_muse_glimmer = false;
    ctx_part.hc_fp8 = false;

    // 1. Settled sm120-8g-wddm-32g (!Muse && !dump && autotune): all zero-VRAM Wave-4 switches + paired Q8_0 f16pv
    //    + 24 MiB L2 cap ON, idx_pool_fp16 == true,
    //    and falsified/unverified switches (prefill_q8_fuse, prefill_bf16_act, cuda_qsa_topk_v2) strictly OFF.
    {
        const CudaTierDefaults d = cuda_tier_defaults(w8_32, ctx_part, true);
        CHECK(d.idx_pool_fp16 && d.idx_pool_fp16_tc);
        CHECK(d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(d.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(d.cuda_qsa_pair_q8_f16pv);
        CHECK(d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(d.cuda_qsa_bscores_f16acc);
        CHECK(d.cuda_qsa_score_bf16);
        CHECK(d.cuda_qwen4_lazy_preload);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(!d.prefill_q8_fuse && !d.prefill_bf16_act && !d.cuda_qsa_topk_v2);
        CHECK(!d.cuda_hk_regslab_ple_mlock && d.cuda_agg_async_return_min_tokens == 0);
        CHECK(count_active_cuda_tier_features(d) == 69);

        // Live env precision switch reporting + STRATA_QSA_SELECT_V2=2/0 rollback suppression (ScopedEnv-guarded).
        ScopedEnv g_sv2("STRATA_QSA_SELECT_V2");
        ScopedEnv g_v3("STRATA_QSA_V3");
        ScopedEnv g_pair("STRATA_POLY_QSA_PAIR_NVFP4");
        ScopedEnv g_pair_q8("STRATA_POLY_QSA_PAIR_Q8");
        test_set_env("STRATA_QSA_SELECT_V2", nullptr);
        test_set_env("STRATA_QSA_V3", nullptr);
        test_set_env("STRATA_POLY_QSA_PAIR_NVFP4", nullptr);
        test_set_env("STRATA_POLY_QSA_PAIR_Q8", nullptr);

        const std::string p_on = format_cuda_tier_precision_switches(d);
        CHECK(p_on.find("qsa_pair_nvfp4_f16pv,qsa_pair_nvfp4_mxf4qk,qsa_pair_q8_f16pv,qsa_bscores_f16acc") !=
              std::string::npos);
        CHECK(p_on.find("cuda_agg_bf16_r,qsa_score_bf16") != std::string::npos);
        CHECK(p_on.find("cg_smemx") == std::string::npos);
        CHECK(p_on.find("lazy_preload") == std::string::npos);
        CHECK(p_on.find("decoupled") == std::string::npos);

        test_set_env("STRATA_QSA_SELECT_V2", "2");
        const std::string p_sv2_2 = format_cuda_tier_precision_switches(d);
        CHECK(p_sv2_2.find("qsa_bscores_f16acc") == std::string::npos);
        CHECK(p_sv2_2.find("qsa_score_bf16") == std::string::npos);
        CHECK(p_sv2_2.find("qsa_pair_nvfp4_mxf4qk") != std::string::npos);

        test_set_env("STRATA_QSA_SELECT_V2", "0");
        const std::string p_sv2_0 = format_cuda_tier_precision_switches(d);
        CHECK(p_sv2_0.find("qsa_bscores_f16acc") == std::string::npos);
        CHECK(p_sv2_0.find("qsa_score_bf16") == std::string::npos);

        test_set_env("STRATA_QSA_SELECT_V2", "1");
        const std::string p_sv2_1 = format_cuda_tier_precision_switches(d);
        CHECK(p_sv2_1.find("qsa_bscores_f16acc") != std::string::npos);
        CHECK(p_sv2_1.find("qsa_score_bf16") != std::string::npos);
    }

    // 2. Negative / rollback matrix: sm120-8g-wddm-16g, --dump, is_muse_glimmer, AUTOTUNE=0, split, all_cached, early.
    {
        auto check_all_six_off = [](const CudaTierDefaults& d) {
            CHECK(!d.cuda_qsa_pair_nvfp4_mxf4qk);
            CHECK(!d.cuda_qsa_pair_q8_f16pv);
            CHECK(!d.cuda_qsa_decoupled_prefill);
            CHECK(!d.cuda_qsa_bscores_f16acc);
            CHECK(!d.cuda_qsa_score_bf16);
            CHECK(!d.cuda_qwen4_lazy_preload);
            CHECK(!d.wide_mmvq_cg_smemx);
            CHECK(d.cuda_qsa_score_l2_cap_mib == 0);
        };

        const CudaTierDefaults d16 = cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true);
        check_all_six_off(d16);
        CHECK(count_active_cuda_tier_features(d16) == 40);

        CudaTierContext ctx_dump = ctx_part;
        ctx_dump.dump = true;
        const CudaTierDefaults d_dump = cuda_tier_defaults(w8_32, ctx_dump, true);
        check_all_six_off(d_dump);
        CHECK(count_active_cuda_tier_features(d_dump) == 55);

        CudaTierContext ctx_muse = ctx_part;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_muse = cuda_tier_defaults(w8_32, ctx_muse, true);
        check_all_six_off(d_muse);
        CHECK(count_active_cuda_tier_features(d_muse) == 55);

        const CudaTierDefaults d_off = cuda_tier_defaults(w8_32, ctx_part, false);
        check_all_six_off(d_off);
        CHECK(defaults_equal(d_off, baseline));

        CudaTierContext ctx_split = ctx_part;
        ctx_split.split = true;
        CHECK(defaults_equal(cuda_tier_defaults(w8_32, ctx_split, true), baseline));

        CudaTierContext ctx_res = ctx_part;
        ctx_res.all_cached = true;
        CHECK(defaults_equal(cuda_tier_defaults(w8_32, ctx_res, true), baseline));

        check_all_six_off(cuda_tier_defaults_early(w8_32, false, true, true));

        // Unmeasured 8G Ada/Ampere WDDM stay baseline.
        CudaHwTopo sm89_w8 = w8_32;
        sm89_w8.sm_major = 8;
        sm89_w8.sm_minor = 9;
        CHECK(defaults_equal(cuda_tier_defaults(sm89_w8, ctx_part, true), baseline));
    }
}

void test_cuda_tier_query_bridge() {
    // 1. Every bool field name queried across .cu and policy headers resolves to a valid slot >= 0.
    static constexpr const char* kQueriedBoolFields[] = {
        "cuda_agg_bco", "cuda_agg_embed_bcast", "cuda_batch_hk_seg", "cuda_batch_mtp_wide", "cuda_bell_fast",
        "cuda_bf16_tc_decode", "cuda_bf16_tc_r128", "cuda_bf16_wide_gemv", "cuda_bmtp_gdn_ro", "cuda_bmtp_r64",
        "cuda_cpasync_ca", "cuda_draft_chain_graph", "cuda_fuse_sh_gate_wide", "cuda_gdn_ro_wide", "cuda_gpu_embed",
        "cuda_gr_planes_mma", "cuda_gr_prefill_opt", "cuda_gr_up_mbarrier_overlap", "cuda_moe_agg",
        "cuda_moe_hybrid_tc",
        "cuda_moe_iq2_tc", "cuda_moe_iq3s_tc", "cuda_moe_kquant_dn_strip", "cuda_moe_kquant_nt512",
        "cuda_moe_kquant_tc", "cuda_moe_kquant_tc_ext", "cuda_moe_nvfp4", "cuda_moe_nvfp4_fused_aux",
        "cuda_moe_tiled", "cuda_q80_wide_tc", "cuda_q8_ldsm_pipe", "cuda_q8_ldsm_pipe64", "cuda_qsa_bscores_f16acc",
        "cuda_qsa_pair_nvfp4_f16pv", "cuda_qsa_pair_nvfp4_mxf4qk", "cuda_qsa_pair_q8_f16pv", "cuda_qsa_score_bf16",
        "cuda_qsa_topk_v2", "cuda_step_r64", "dense_q8_requant", "df2_b16_fast", "df2_ctx_batch_tc", "df2_ctx_cublas",
        "draft_screen", "fast_head_norm_rope", "gpu_topk", "hc_fp8_up_tc", "idx_pool_fp16_tc", "muse_cascade_attn",
        "muse_cascade_wave_align", "muse_fattn_mxf4qk", "muse_fdec_wave_k64", "muse_nvfp4_d128", "muse_nvfp4_dense",
        "muse_nvfp4_weight_cache", "muse_q8_decode_v2", "muse_wide_fast", "nvfp4_down_scatter",
        "nvfp4_fast", "nvfp4_gpu_group", "nvfp4_keep_scratch", "nvfp4_no_streamk", "nvfp4_scatter_strip",
        "nvfp4_x2_sm120", "prefill_bf16_act", "prefill_q8_fuse", "q8_tma_bk64", "q8_tma_bk64_narrow",
        "q8_ws_tma_bk128", "q8p_wide_tc", "qsa_pair_nvfp4", "qsa_pair_q8", "wide_fast_n32", "wide_fast_n64",
        "wide_fast_n64_gt32", "wide_mmvq_cg_smemx", "wide_q6k_cpasync",
    };
    for (const char* name : kQueriedBoolFields) {
        CHECK(cuda_tier_bool_slot(name) >= 0);
    }
    CHECK(cuda_tier_bool_slot(nullptr) == -1);
    CHECK(cuda_tier_bool_slot("") == -1);
    CHECK(cuda_tier_bool_slot("no_such_cuda_tier_bool_field") == -1);

    // 2. Every int field name queried across .cu and policy headers resolves to a valid slot >= 0.
    static constexpr const char* kQueriedIntFields[] = {
        "auto_ple_direct_min_mib", "cuda_agg_async_return_min_tokens", "cuda_batch_df2_wide_slots", "cuda_step_rmax",
        "default_prompt_batch", "flash128_v2_mode", "nvfp4_gu_tile_n", "nvfp4_min_rows",
        "nvfp4_prefill_mode", "q8_prefill_grp",
    };
    for (const char* name : kQueriedIntFields) {
        CHECK(cuda_tier_int_slot(name) >= 0);
    }
    CHECK(cuda_tier_int_slot(nullptr) == -1);
    CHECK(cuda_tier_int_slot("") == -1);
    CHECK(cuda_tier_int_slot("no_such_cuda_tier_int_field") == -1);

    // 3. STRATA_CUDA_TIER_BOOL / STRATA_CUDA_TIER_INT reflect live updates & reset cleanly.
    reset_active_cuda_tier_defaults();
    CHECK(STRATA_CUDA_TIER_BOOL_DEFAULT("nvfp4_fast", true));
    CHECK(!STRATA_CUDA_TIER_BOOL("cuda_gr_planes_mma"));    // word 0
    CHECK(!STRATA_CUDA_TIER_BOOL("cuda_bell_fast"));        // word 1
    CHECK(!STRATA_CUDA_TIER_BOOL("wide_mmvq_cg_smemx"));    // word 2
    CHECK(STRATA_CUDA_TIER_INT("cuda_step_rmax", 64) == 64);
    CHECK(STRATA_CUDA_TIER_INT("q8_prefill_grp", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_prefill_mode", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_min_rows", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_gu_tile_n", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("flash128_v2_mode", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("default_prompt_batch", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("cuda_batch_df2_wide_slots", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("auto_ple_direct_min_mib", 0) == 0);

    CudaTierDefaults d{};
    d.nvfp4_fast = false;
    d.cuda_gr_planes_mma = true;
    d.cuda_bell_fast = true;
    d.wide_mmvq_cg_smemx = true;
    d.cuda_step_rmax = 256;
    d.q8_prefill_grp = 1;
    d.nvfp4_prefill_mode = 2;
    d.nvfp4_min_rows = 32;
    d.nvfp4_gu_tile_n = 128;
    d.flash128_v2_mode = 1;
    d.default_prompt_batch = 4096;
    d.cuda_batch_df2_wide_slots = 48;
    d.auto_ple_direct_min_mib = 8192;
    set_active_cuda_tier_defaults(d);

    CHECK(!STRATA_CUDA_TIER_BOOL_DEFAULT("nvfp4_fast", true));
    CHECK(STRATA_CUDA_TIER_BOOL("cuda_gr_planes_mma"));
    CHECK(STRATA_CUDA_TIER_BOOL("cuda_bell_fast"));
    CHECK(STRATA_CUDA_TIER_BOOL("wide_mmvq_cg_smemx"));
    CHECK(STRATA_CUDA_TIER_INT("cuda_step_rmax", 64) == 256);
    CHECK(STRATA_CUDA_TIER_INT("q8_prefill_grp", 0) == 1);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_prefill_mode", 0) == 2);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_min_rows", 0) == 32);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_gu_tile_n", 0) == 128);
    CHECK(STRATA_CUDA_TIER_INT("flash128_v2_mode", 0) == 1);
    CHECK(STRATA_CUDA_TIER_INT("default_prompt_batch", 0) == 4096);
    CHECK(STRATA_CUDA_TIER_INT("cuda_batch_df2_wide_slots", 0) == 48);
    CHECK(STRATA_CUDA_TIER_INT("auto_ple_direct_min_mib", 0) == 8192);

    reset_active_cuda_tier_defaults();
    CHECK(STRATA_CUDA_TIER_BOOL_DEFAULT("nvfp4_fast", true));
    CHECK(!STRATA_CUDA_TIER_BOOL("cuda_gr_planes_mma"));
    CHECK(!STRATA_CUDA_TIER_BOOL("cuda_bell_fast"));
    CHECK(!STRATA_CUDA_TIER_BOOL("wide_mmvq_cg_smemx"));
    CHECK(STRATA_CUDA_TIER_INT("cuda_step_rmax", 64) == 64);
    CHECK(STRATA_CUDA_TIER_INT("q8_prefill_grp", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_prefill_mode", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_min_rows", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("nvfp4_gu_tile_n", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("flash128_v2_mode", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("default_prompt_batch", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("cuda_batch_df2_wide_slots", 0) == 0);
    CHECK(STRATA_CUDA_TIER_INT("auto_ple_direct_min_mib", 0) == 0);

    // 4. Hardware helper bridge wrappers stay in exact parity with cuda_hw_topo.hpp.
    // Calling cuda_tier_query_register_anchor() repeatedly is idempotent and leaves all query bridges populated.
    cuda_tier_query_register_anchor();
    cuda_tier_query_register_anchor();
    {
        const auto& raw = cuda_detail::detail::active_cuda_tier_raw_store();
        CHECK(raw.bool_slot_resolver.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.int_slot_resolver.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.muse_nvfp4_high_sm_fn.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.muse_attn_high_sm_fn.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.is_sm121_gb10_uma_fn.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.is_sm120_96g_linux_hw_fn.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.is_moe_router_sm120_hw_fn.load(std::memory_order_acquire) != nullptr);
        CHECK(raw.uma_clamp_free_fn.load(std::memory_order_acquire) != nullptr);
    }
    for (int sm : {0, 32, 48, 80, 128, 170}) {
        CHECK(cuda_tier_muse_nvfp4_high_sm(sm) == cuda_muse_nvfp4_high_sm_device(sm));
        CHECK(cuda_tier_muse_attn_high_sm(sm) == cuda_muse_attn_high_sm_device(sm));
    }
    CHECK(cuda_tier_is_sm121_gb10_uma() == is_cuda_sm121_gb10_128g_uma_hw(cuda_hw_topo()));
    {
        const CudaHwTopo sm120_topo = make_linux96g_topo();
        const CudaHwTopo sm89_topo = make_sm89_24g_linux_topo();
        set_cuda_hw_topo_override_for_test(&sm120_topo);
        CHECK(cuda_tier_is_sm120_96g_linux_hw(0));
        CHECK(cuda_tier_is_moe_router_sm120_hw(0, /*all_cached=*/true, /*split=*/false));
        CHECK(!cuda_tier_is_moe_router_sm120_hw(0, /*all_cached=*/true, /*split=*/true));
        set_cuda_hw_topo_override_for_test(&sm89_topo);
        CHECK(!cuda_tier_is_sm120_96g_linux_hw(0));
        CHECK(!cuda_tier_is_moe_router_sm120_hw(0, /*all_cached=*/true, /*split=*/false));
        CHECK(cuda_tier_is_moe_router_sm120_hw(0, /*all_cached=*/false, /*split=*/false));
        set_cuda_hw_topo_override_for_test(nullptr);
    }
    CHECK(cuda_tier_uma_clamp_free(40ULL * kGiB, 128ULL * kGiB, false) ==
          cuda_uma_clamp_free_current_device(40ULL * kGiB, 128ULL * kGiB, false));
}

void test_sm120_8g_auto_ple_direct_min_mib() {
    const CudaTierDefaults base{};
    CHECK(!base.auto_ple_direct);
    CHECK(base.auto_ple_direct_min_mib == 0);

    const CudaHwTopo w8_32 = make_win8g_topo();
    const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();
    const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
    const CudaHwTopo l96 = make_linux96g_topo();
    const CudaHwTopo gb10 = make_sm121_gb10_topo();

    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.ple_direct = false;
    CudaTierContext ctx_part_ple = ctx_part;
    ctx_part_ple.ple_direct = true;
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    CudaTierContext ctx_res_ple = ctx_res;
    ctx_res_ple.ple_direct = true;

    // 1. sm120-8g-wddm-32g early & settled (ple_direct=false vs true) + AUTOTUNE=0 rollback.
    {
        const CudaTierDefaults de = cuda_tier_defaults_early(w8_32, /*split=*/false, /*partial_cache_expected=*/true,
                                                             /*autotune=*/true);
        CHECK(de.auto_ple_direct);
        CHECK(de.auto_ple_direct_min_mib == 8192);
        CHECK(de.ple_global_prefetch);
        CHECK(count_active_cuda_tier_features(de) == 14);
        CHECK(defaults_equal(cuda_tier_defaults_early(w8_32, false, true, /*autotune=*/false), base));
        CHECK(defaults_equal(cuda_tier_defaults_early(w8_32, /*split=*/true, true, true), base));
        CHECK(defaults_equal(cuda_tier_defaults_early(w8_32, false, /*partial_cache_expected=*/false, true), base));

        const CudaTierDefaults d_mmap = cuda_tier_defaults(w8_32, ctx_part, true);
        CHECK(!d_mmap.auto_ple_direct);
        CHECK(d_mmap.auto_ple_direct_min_mib == 0);
        CHECK(!d_mmap.ple_global_prefetch);
        CHECK(d_mmap.ple_win_stride == 0);
        CHECK(d_mmap.win_tiered_cold_cache);
        CHECK(count_active_cuda_tier_features(d_mmap) == 69);

        const CudaTierDefaults d_ple = cuda_tier_defaults(w8_32, ctx_part_ple, true);
        CHECK(d_ple.auto_ple_direct);
        CHECK(d_ple.auto_ple_direct_min_mib == 8192);
        CHECK(d_ple.ple_global_prefetch);
        CHECK(d_ple.ple_win_stride == -1);
        CHECK(d_ple.win_tiered_cold_cache);
        CHECK(count_active_cuda_tier_features(d_ple) == 73);

        const CudaTierDefaults d_off = cuda_tier_defaults(w8_32, ctx_part_ple, /*autotune=*/false);
        CHECK(defaults_equal(d_off, base));
        CHECK(count_active_cuda_tier_features(d_off) == 0);
    }

    // 2. sm120-8g-wddm-16g early & settled remain strictly OFF/0 (including simulated-16G on 32 GiB host).
    {
        for (const CudaHwTopo& t16 : {w8_16, w8_32}) {
            const CudaTierDefaults de16 = cuda_tier_defaults_early(t16, false, true, true, true, /*low_ram=*/true);
            CHECK(!de16.auto_ple_direct);
            CHECK(de16.auto_ple_direct_min_mib == 0);
            CHECK(!de16.win_tiered_cold_cache);
            CHECK(de16.win_low_ram_policy);

            const CudaTierDefaults d16_mmap = cuda_tier_defaults(t16, ctx_part, true, /*low_ram=*/true);
            CHECK(!d16_mmap.auto_ple_direct);
            CHECK(d16_mmap.auto_ple_direct_min_mib == 0);
            CHECK(!d16_mmap.win_tiered_cold_cache);

            const CudaTierDefaults d16_ple = cuda_tier_defaults(t16, ctx_part_ple, true, /*low_ram=*/true);
            CHECK(!d16_ple.auto_ple_direct);
            CHECK(d16_ple.auto_ple_direct_min_mib == 0);
            CHECK(!d16_ple.win_tiered_cold_cache);
            CHECK(d16_ple.ple_global_prefetch);
            CHECK(d16_ple.ple_win_stride == -1);
        }
    }

    // 3. sm89-16g-wddm-32g early & settled remain strictly unconditional (auto_ple_direct_min_mib == 0).
    {
        const CudaTierDefaults de89 = cuda_tier_defaults_early(s89_16, false, true, true);
        CHECK(de89.auto_ple_direct);
        CHECK(de89.auto_ple_direct_min_mib == 0);
        CHECK(!de89.win_tiered_cold_cache);
        CHECK(count_active_cuda_tier_features(de89) == 8);

        const CudaTierDefaults d89_mmap = cuda_tier_defaults(s89_16, ctx_part, true);
        CHECK(!d89_mmap.auto_ple_direct);
        CHECK(d89_mmap.auto_ple_direct_min_mib == 0);
        CHECK(!d89_mmap.win_tiered_cold_cache);

        const CudaTierDefaults d89_ple = cuda_tier_defaults(s89_16, ctx_part_ple, true);
        CHECK(d89_ple.auto_ple_direct);
        CHECK(d89_ple.auto_ple_direct_min_mib == 0);
        CHECK(!d89_ple.win_tiered_cold_cache);
    }

    // 4. Zero extrapolation to all other verified tiers (even with ctx.ple_direct=true).
    {
        const CudaTierDefaults non_auto_tiers[] = {
            cuda_tier_defaults_early(s89_24, false, true, true),
            cuda_tier_defaults_early(s89_24, false, false, true),
            cuda_tier_defaults_early(l96, false, false, true),
            cuda_tier_defaults_early(gb10, false, false, true),
            cuda_tier_defaults(s89_24, ctx_part_ple, true),
            cuda_tier_defaults(s89_24, ctx_res_ple, true),
            cuda_tier_defaults(l96, ctx_res_ple, true),
            cuda_tier_defaults(gb10, ctx_res_ple, true),
        };
        for (const auto& td : non_auto_tiers) {
            CHECK(!td.auto_ple_direct);
            CHECK(td.auto_ple_direct_min_mib == 0);
        }
    }

    // 5. count_active_cuda_tier_features() and active_cuda_tier_defaults() round-trip & reset.
    {
        CudaTierDefaults d_only{};
        d_only.auto_ple_direct_min_mib = 8192;
        CHECK(count_active_cuda_tier_features(d_only) == 1);
        d_only.auto_ple_direct = true;
        CHECK(count_active_cuda_tier_features(d_only) == 2);

        const CudaTierDefaults de_w8 = cuda_tier_defaults_early(w8_32, false, true, true);
        set_active_cuda_tier_defaults(de_w8);
        const CudaTierDefaults snap_early = active_cuda_tier_defaults();
        CHECK(snap_early.auto_ple_direct);
        CHECK(snap_early.auto_ple_direct_min_mib == 8192);
        CHECK(defaults_equal(snap_early, de_w8));

        const CudaTierDefaults d_w8_ple = cuda_tier_defaults(w8_32, ctx_part_ple, true);
        set_active_cuda_tier_defaults(d_w8_ple);
        const CudaTierDefaults snap_settled = active_cuda_tier_defaults();
        CHECK(snap_settled.auto_ple_direct);
        CHECK(snap_settled.auto_ple_direct_min_mib == 8192);
        CHECK(defaults_equal(snap_settled, d_w8_ple));

        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().auto_ple_direct);
        CHECK(active_cuda_tier_defaults().auto_ple_direct_min_mib == 0);
    }
}

void test_sm120_8g_qsa_pair_q8_f16pv_and_l2_cap() {
    const CudaHwTopo w8_32 = make_win8g_topo();
    const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;
    ctx_part.dump = false;
    ctx_part.is_muse_glimmer = false;
    ctx_part.hc_fp8 = false;
    ctx_part.free_vram_bytes = 2 * kGiB;

    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 16 * kGiB;

    // 1. Positive activation strictly on settled sm120-8g-wddm-32g (!dump && !is_muse_glimmer && autotune=true).
    const CudaTierDefaults d_w8 = cuda_tier_defaults(w8_32, ctx_part, true);
    CHECK(d_w8.cuda_qsa_pair_q8_f16pv);
    CHECK(d_w8.cuda_qsa_score_l2_cap_mib == 24);
    CHECK(cuda_qsa_score_l2_cap_floats(d_w8.cuda_qsa_score_l2_cap_mib) == (size_t(24) << 20) / 4u);
    // Falsified Gate 0 knobs must stay strictly OFF on sm120-8g-wddm-32g.
    CHECK(!d_w8.cuda_gr_up_mbarrier_overlap);
    CHECK(!d_w8.cuda_moe_kquant_dn_strip);

    // Active-tier L2 cap runtime helper returns 24 MiB / 4 floats on 32 MiB L2 RTX 5060.
    reset_active_cuda_tier_defaults();
    set_active_cuda_tier_defaults(d_w8);
#if TEST_CUDA_POLICY_ACTIVE
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(32) << 20) == (size_t(24) << 20) / 4u);
    CHECK(q4_cuda_qsa_score_l2_cap_floats(0) == (size_t(24) << 20) / 4u);
#else
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(32) << 20) == kCudaQsaScoreL2CapFloats);
#endif
    reset_active_cuda_tier_defaults();
#if TEST_CUDA_POLICY_ACTIVE
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(32) << 20) == (size_t(32) << 20) / (2u * 4u));
#endif

    // Independent of hc_fp8 on sm120-8g-wddm-32g.
    {
        CudaTierContext ctx_hc = ctx_part;
        ctx_hc.hc_fp8 = true;
        const CudaTierDefaults d_hc = cuda_tier_defaults(w8_32, ctx_hc, true);
        CHECK(d_hc.cuda_qsa_pair_q8_f16pv);
        CHECK(d_hc.cuda_qsa_score_l2_cap_mib == 24);
    }

    // 2. Negative / rollback matrix: STRATA_CUDA_AUTOTUNE=0, dump=true, is_muse_glimmer=true,
    //    split=true, all_cached=true, sm120-8g-wddm-16g, and early defaults.
    {
        auto check_off = [](const CudaTierDefaults& d) {
            CHECK(!d.cuda_qsa_pair_q8_f16pv);
            CHECK(d.cuda_qsa_score_l2_cap_mib == 0);
        };

        // Explicit STRATA_CUDA_AUTOTUNE=0 rollback (both parser and runtime autotune gate).
        CHECK(!parse_cuda_autotune_env("0", /*default_on=*/true));
        set_cuda_autotune_override_for_test(0);
        CHECK(!cuda_autotune_enabled());
        check_off(cuda_tier_defaults(w8_32, ctx_part, cuda_autotune_enabled()));
        set_cuda_autotune_override_for_test(-1);
        check_off(cuda_tier_defaults(w8_32, ctx_part, false));

        CudaTierContext c_dump = ctx_part;
        c_dump.dump = true;
        check_off(cuda_tier_defaults(w8_32, c_dump, true));

        CudaTierContext c_muse = ctx_part;
        c_muse.is_muse_glimmer = true;
        check_off(cuda_tier_defaults(w8_32, c_muse, true));

        CudaTierContext c_split = ctx_part;
        c_split.split = true;
        check_off(cuda_tier_defaults(w8_32, c_split, true));

        check_off(cuda_tier_defaults(w8_32, ctx_res, true));
        check_off(cuda_tier_defaults(w8_16, ctx_part, true, /*low_ram_opt_in=*/true));
        check_off(cuda_tier_defaults_early(w8_32, false, true, true));
        check_off(cuda_tier_defaults_early(w8_16, false, true, true, /*low_ram_opt_in=*/true));
    }

    // 3. Unchanged behavior across all other verified & unmeasured tiers.
    {
        const CudaTierDefaults d_89_16w = cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true);
        CHECK(d_89_16w.cuda_qsa_pair_q8_f16pv);
        CHECK(d_89_16w.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(count_active_cuda_tier_features(d_89_16w) == 58);

        const CudaTierDefaults d_89r = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true);
        CHECK(d_89r.cuda_qsa_pair_q8_f16pv);
        CHECK(d_89r.cuda_qsa_score_l2_cap_mib == 56);
        CHECK(count_active_cuda_tier_features(d_89r) == 51);

        const CudaTierDefaults d_89p = cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true);
        CHECK(d_89p.cuda_qsa_pair_q8_f16pv);
        CHECK(d_89p.cuda_qsa_score_l2_cap_mib == 56);
        CHECK(count_active_cuda_tier_features(d_89p) == 56);

        const CudaTierDefaults d_96 = cuda_tier_defaults(make_linux96g_topo(), ctx_res, true);
        CHECK(!d_96.cuda_qsa_pair_q8_f16pv);
        CHECK(d_96.cuda_qsa_score_l2_cap_mib == 0);
        CHECK(count_active_cuda_tier_features(d_96) == 71);

        const CudaTierDefaults d_gb10 = cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true);
        CHECK(d_gb10.cuda_qsa_pair_q8_f16pv);
        CHECK(d_gb10.cuda_qsa_score_l2_cap_mib == 24);
        CHECK(count_active_cuda_tier_features(d_gb10) == 66);
        CudaTierContext ctx_gb10_muse = ctx_res;
        ctx_gb10_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_gb10_muse = cuda_tier_defaults(make_sm121_gb10_topo(), ctx_gb10_muse, true);
        CHECK(!d_gb10_muse.cuda_qsa_pair_q8_f16pv);
        CHECK(d_gb10_muse.cuda_qsa_score_l2_cap_mib == 0);

        CudaHwTopo s89_8 = make_sm89_16g_wddm_topo();
        s89_8.total_vram_bytes = 8 * kGiB;
        const CudaTierDefaults d_89_8 = cuda_tier_defaults(s89_8, ctx_part, true);
        CHECK(!d_89_8.cuda_qsa_pair_q8_f16pv);
        CHECK(d_89_8.cuda_qsa_score_l2_cap_mib == 0);
    }
}

void test_muse_glimmer_sm89_16g_wddm_tier_graduation() {
    const CudaTierDefaults baseline{};
    const CudaHwTopo topo = make_sm89_16g_wddm_topo();  // 16 GiB VRAM, 32 GiB RAM, sm_89, win-wddm

    auto lookup_from = [](const std::vector<std::pair<const char*, const char*>>& kvs) {
        return [kvs](const char* name) noexcept -> const char* {
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.first, name) == 0) return kv.second;
            }
            return nullptr;
        };
    };
    const auto empty_env = lookup_from({});

    auto check_16g_wddm_guardrails_off = [](const CudaTierDefaults& d) {
        // Strict 16 GiB WDDM VRAM guardrails (Pole 4 1 GiB DXGI hog safety):
        CHECK(!d.df2_gpu_embed);
        CHECK(!d.cuda_gpu_embed);
        CHECK(d.muse_prompt_batch == 0);
        CHECK(!d.cuda_muse_batch_df2);
        CHECK(!d.cuda_muse_co_df2_fair_share);
        CHECK(d.vram_reserve_cap_mib == 0);
        CHECK(d.nvfp4_prefill_mode == 0);
        CHECK(!d.muse_nvfp4_dense);
        // Unverified / high-VRAM / Blackwell / GB10 / non-Muse switches stay strictly OFF/0:
        CHECK(!d.nvfp4_keep_scratch);
        CHECK(!d.muse_df2_gpu_ring);
        CHECK(!d.df2_ctx_cublas);
        CHECK(!d.muse_dcut_low_slope);
        CHECK(!d.cuda_uma_drop);
        CHECK(!d.cuda_muse_batch_df2_nvfp4_only);
        CHECK(d.cuda_muse_batch_df2_max_c == 0);
        CHECK(d.cuda_muse_batch_df2_max_r == 0);
        CHECK(!d.nvfp4_no_streamk);
        CHECK(d.nvfp4_gu_tile_n == 0);
        CHECK(d.nvfp4_min_rows == 0);
        CHECK(!d.wide_fast_n64);
        CHECK(!d.wide_fast_n64_gt32);
        CHECK(!d.cuda_pinned_park);
        CHECK(d.cuda_pinned_park_mib == 0);
        CHECK(!d.bco_warm_resume);
        CHECK(!d.bco_cold_prefix_split);
        CHECK(!d.coalesce_warm_unread);
        CHECK(!d.cuda_kv_cow);
        CHECK(!d.cuda_step_r64);
        CHECK(d.cuda_step_rmax == 64);
        CHECK(d.win_mirror_default == -1);
        CHECK(d.win_read_ahead_default == -1);
        CHECK(d.draft_cache_boost == 0.0f);
        CHECK(!d.bell_spin_backoff);
        CHECK(!d.bell_prearm);
        CHECK(!d.cuda_bell_fast);
        CHECK(!d.win_persistent_mirror);
        CHECK(!d.win_read_cached_normal);
        CHECK(!d.win_tiered_cold_cache);
        CHECK(!d.win_low_ram_policy);
        CHECK(d.win_pvm_stage == 0);
        CHECK(!d.bulk_pin_mirror);
        CHECK(!d.bulk_pin_hot_rank);
        CHECK(!d.direct_bulk_swap);
        CHECK(!d.cuda_moe_agg);
        CHECK(d.cuda_agg_win_outer == 0);
        CHECK(d.cuda_agg_ring_stage == 0);
        CHECK(d.cuda_agg_ring_stage_cap_mib == 0);
        CHECK(!d.cuda_agg_bf16_r);
        CHECK(!d.cuda_agg_async_return);
        CHECK(d.cuda_agg_async_return_min_tokens == 0);
        CHECK(!d.cuda_moe_kquant_tc);
        CHECK(!d.cuda_moe_iq3s_tc);
        CHECK(!d.cuda_moe_iq2_tc);
        CHECK(!d.cuda_vmm_inplace_resize);
        CHECK(!d.stage_rest_coalesce);
        CHECK(!d.stage_lend_decode);
        CHECK(!d.demote_reclaim);
        CHECK(!d.host_ram_guard_opt);
        CHECK(!d.auto_ple_direct);
        CHECK(!d.ple_global_prefetch);
        CHECK(d.ple_win_stride == 0);
        CHECK(d.partial_writing_chunk == 0);
        CHECK(!d.batch_partial_gdn_ro);
        CHECK(d.mtp_draft_tier0_rows == 0);
        CHECK(!d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 0);
        CHECK(!d.cuda_qsa_bscores_f16acc);
        CHECK(!d.cuda_qsa_score_bf16);
        CHECK(!d.cuda_qsa_pair_q8_f16pv);
        CHECK(!d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(!d.qsa_pair_q8);
        CHECK(!d.qsa_pair_nvfp4);
        CHECK(!d.cuda_qwen4_lazy_preload);
        CHECK(!d.cuda_q8_ldsm_pipe64);
        CHECK(!d.cuda_f32_small_tf32);
        CHECK(!d.prefill_q8_fuse);
        CHECK(!d.prefill_bf16_act);
        CHECK(!d.gr_norm_q8_fused);
        CHECK(!d.gr_q8_down_inject_pair);
        CHECK(!d.cuda_gr_planes_mma);
        CHECK(!d.cuda_gr_prefill_opt);
        CHECK(!d.cuda_gr_up_mbarrier_overlap);
        CHECK(!d.nvfp4_gpu_group);
        CHECK(!d.nvfp4_down_scatter);
        CHECK(!d.nvfp4_swiglu_fuse);
        CHECK(d.default_prompt_batch == 0);
        CHECK(d.default_solo_prompt_batch == 0);
        CHECK(!d.idx_pool_fp16);
        CHECK(!d.idx_pool_fp16_tc);
    };

    // 1. Positive activation & full field verification for sm89-16g-wddm-muse (settled & early).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.split = false;
        ctx.dump = false;
        ctx.kv_nvfp4 = false;
        ctx.is_muse_glimmer = true;
        ctx.batch = 0;
        ctx.free_vram_bytes = 3 * kGiB;  // > 2560 MiB -> draft_screen=true

        CHECK(is_cuda_sm89_16g_wddm_hw(topo));
        CHECK(is_cuda_sm89_16g_wddm_muse_resident_tier(topo, ctx));
        CHECK(is_cuda_sm89_16g_wddm_muse_resident_early(topo, false, false, true, false));
        CHECK(!is_cuda_sm89_16g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm89_16g_wddm_early(topo, false, false));
        CHECK(!is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm120_8g_wddm_16g_tier(topo, ctx, true));
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(!is_cuda_sm121_gb10_128g_uma_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_resident_tier(topo, ctx));
        CHECK(!is_cuda_sm89_24g_linux_partial_tier(topo, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm89-16g-wddm-muse") == 0);
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true, /*low_ram_opt_in=*/true),
                          "sm89-16g-wddm-muse") == 0);
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        CHECK(d.vmm_big_pool);
        CHECK(d.gpu_topk);
        CHECK(d.fast_topp);
        CHECK(d.lazy_kv_compact);
        CHECK(d.cuda_canon_wkey);
        CHECK(d.cuda_draft_graph);
        CHECK(d.cuda_indirect_graph);
        CHECK(d.cuda_copy_seq_batch);
        CHECK(d.dense_tc_skip_output_note);
        CHECK(d.dense_q8_requant);
        CHECK(d.q8_prefill_grp == 256);
        CHECK(d.q8p_wide_tc);
        CHECK(d.cuda_q8_ldsm_pipe);
        CHECK(d.cuda_bf16_wide_gemv);
        CHECK(d.wide_mmvq_cg_smemx);
        CHECK(d.wide_fast_n32);
        CHECK(d.muse_wide_fast);
        CHECK(d.muse_nvfp4_d128);
        CHECK(d.muse_kv_cow);
        CHECK(d.muse_cascade_attn);
        CHECK(d.muse_pack_prefill);
        CHECK(d.fast_head_norm_rope);
        CHECK(d.df2_b16_fast);
        CHECK(d.df2_ctx_batch_tc);
        CHECK(d.flash128_v2_mode == 1);
        CHECK(d.muse_q8_decode_v2);
        CHECK(d.dense_solo_full_piece);
        CHECK(d.draft_screen);
        CHECK(d.nvfp4_fast);
        CHECK(count_active_cuda_tier_features(d) == 28);
        check_16g_wddm_guardrails_off(d);

        // Even with ample free VRAM (10 GiB), 16G WDDM guardrails must remain strictly OFF/0.
        CudaTierContext ctx_ample = ctx;
        ctx_ample.free_vram_bytes = 10 * kGiB;
        const CudaTierDefaults d_ample = cuda_tier_defaults(topo, ctx_ample, true);
        CHECK(defaults_equal(d_ample, d));
        check_16g_wddm_guardrails_off(d_ample);

        // Precision switch surfacing and env rollback checks.
        CHECK(format_cuda_tier_precision_switches(d, empty_env) == "q8p_wide_tc,dense_q8_requant,q8_prefill_grp=256");
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_Q8_PREFILL_GRP", "32"}})) ==
              "q8p_wide_tc,dense_q8_requant");
        CHECK(format_cuda_tier_precision_switches(d, lookup_from({{"STRATA_POLY_DENSE_Q8_REQUANT", "0"}})) ==
              "q8p_wide_tc");
        CHECK(format_cuda_tier_precision_switches(cuda_tier_defaults(topo, ctx, false), empty_env).empty());

        // Early defaults verification (default trailing arg = 0 -> draft_screen=false; >4352 MiB -> draft_screen=true).
        const CudaTierDefaults de_default = cuda_tier_defaults_early(
            topo, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
            /*allow_early_mtp_q8=*/false, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/true,
            /*kv_nvfp4=*/false, /*dump=*/false);
        CHECK(de_default.vmm_big_pool);
        CHECK(de_default.dense_tc_skip_output_note);
        CHECK(de_default.muse_nvfp4_d128);
        CHECK(de_default.muse_kv_cow);
        CHECK(de_default.df2_b16_fast);
        CHECK(de_default.df2_ctx_batch_tc);
        CHECK(de_default.muse_wide_fast);
        CHECK(de_default.wide_fast_n32);
        CHECK(de_default.wide_mmvq_cg_smemx);
        CHECK(!de_default.draft_screen);
        CHECK(!de_default.cuda_q8_ldsm_pipe);
        CHECK(de_default.flash128_v2_mode == 0);
        CHECK(de_default.q8_prefill_grp == 0);
        CHECK(count_active_cuda_tier_features(de_default) == 9);
        check_16g_wddm_guardrails_off(de_default);

        const CudaTierDefaults de_screen = cuda_tier_defaults_early(
            topo, false, false, true, false, false, true, false, false, -1, -1, 0, false,
            /*early_post_weight_free_bytes=*/5050 * kMiB);
        CHECK(de_screen.draft_screen);
        CHECK(count_active_cuda_tier_features(de_screen) == 10);
        check_16g_wddm_guardrails_off(de_screen);

        // Active defaults seqlock round-trip.
        set_active_cuda_tier_defaults(d);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d));
        reset_active_cuda_tier_defaults();
        CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
    }

    // 2. Exact draft_screen VRAM threshold boundaries (settled > 2560 MiB, early > 4352 MiB).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.is_muse_glimmer = true;

        // Settled boundaries: <= 2560 MiB -> false (27 features); > 2560 MiB -> true (28 features).
        for (uint64_t free_b : {uint64_t(0), 1500 * kMiB, 1800 * kMiB, 2560 * kMiB - 1, 2560 * kMiB}) {
            ctx.free_vram_bytes = free_b;
            const CudaTierDefaults ds = cuda_tier_defaults(topo, ctx, true);
            CHECK(!ds.draft_screen);
            CHECK(count_active_cuda_tier_features(ds) == 27);
            check_16g_wddm_guardrails_off(ds);
        }
        for (uint64_t free_b : {2560 * kMiB + 1, 2800 * kMiB, 4 * kGiB}) {
            ctx.free_vram_bytes = free_b;
            const CudaTierDefaults ds = cuda_tier_defaults(topo, ctx, true);
            CHECK(ds.draft_screen);
            CHECK(count_active_cuda_tier_features(ds) == 28);
            check_16g_wddm_guardrails_off(ds);
        }

        // Early boundaries: <= 4352 MiB -> false (9 features); > 4352 MiB -> true (10 features).
        // Covers default 0, UD-Q3_K_XL (~1.9 GiB), deeper DXGI hogs (~4.0 GiB), exact edge (4352 MiB),
        // exact edge + 1, GSQ-RCO-IQ3_XXS under 1 GiB DXGI hog (~4.3 GiB), and clean GSQ-RCO-IQ3_XXS (~5.3 GiB).
        for (uint64_t early_b : {uint64_t(0), 1900 * kMiB, 4026 * kMiB, 4352 * kMiB - 1, 4352 * kMiB}) {
            const CudaTierDefaults de = cuda_tier_defaults_early(
                topo, false, false, true, false, false, true, false, false, -1, -1, 0, false, early_b);
            CHECK(!de.draft_screen);
            CHECK(count_active_cuda_tier_features(de) == 9);
            check_16g_wddm_guardrails_off(de);
        }
        for (uint64_t early_b : {4352 * kMiB + 1, 4400 * kMiB, 5400 * kMiB, 8 * kGiB}) {
            const CudaTierDefaults de = cuda_tier_defaults_early(
                topo, false, false, true, false, false, true, false, false, -1, -1, 0, false, early_b);
            CHECK(de.draft_screen);
            CHECK(count_active_cuda_tier_features(de) == 10);
            check_16g_wddm_guardrails_off(de);
        }

        // Settled symmetric reconciliation for early-latched draft_screen on sm89-16g-wddm-muse:
        // - true -> true: preserves draft_screen when DFlash2 (1955.8 MiB) + KV cache drop settled free VRAM <= 2560 MiB.
        // - false -> false: clears draft_screen when early load withheld it, even if settled free VRAM > 2560 MiB.
        for (uint64_t low_free : {uint64_t(0), 1 * kGiB, 2560 * kMiB}) {
            ctx.free_vram_bytes = low_free;
            CudaTierDefaults d_reconcile = cuda_tier_defaults(topo, ctx, true);
            CHECK(!d_reconcile.draft_screen);
            CHECK(count_active_cuda_tier_features(d_reconcile) == 27);
            reconcile_cuda_sm89_16g_wddm_muse_draft_screen(d_reconcile, topo, ctx, /*early_draft_screen=*/true);
            CHECK(d_reconcile.draft_screen);
            CHECK(count_active_cuda_tier_features(d_reconcile) == 28);
            check_16g_wddm_guardrails_off(d_reconcile);

            // When early_draft_screen == false, low settled free VRAM keeps draft_screen == false.
            CudaTierDefaults d_no_early = cuda_tier_defaults(topo, ctx, true);
            reconcile_cuda_sm89_16g_wddm_muse_draft_screen(d_no_early, topo, ctx, /*early_draft_screen=*/false);
            CHECK(!d_no_early.draft_screen);
            CHECK(count_active_cuda_tier_features(d_no_early) == 27);
        }

        // Symmetric false -> false: early_draft_screen == false with high settled free VRAM (4 GiB > 2560 MiB)
        // must clear settled draft_screen so active defaults agree with DFlash2 skipping the shortlist table.
        {
            CudaTierContext ctx_high = ctx;
            ctx_high.free_vram_bytes = 4 * kGiB;
            CudaTierDefaults d_high = cuda_tier_defaults(topo, ctx_high, true);
            CHECK(d_high.draft_screen);
            CHECK(count_active_cuda_tier_features(d_high) == 28);
            reconcile_cuda_sm89_16g_wddm_muse_draft_screen(d_high, topo, ctx_high, /*early_draft_screen=*/false);
            CHECK(!d_high.draft_screen);
            CHECK(count_active_cuda_tier_features(d_high) == 27);
            check_16g_wddm_guardrails_off(d_high);

            // Non-matching tier with draft_screen == true (sm89-24g-linux-resident Muse) is left untouched.
            const CudaHwTopo topo_24g = make_sm89_24g_linux_topo();
            CudaTierDefaults d_24g = cuda_tier_defaults(topo_24g, ctx_high, true);
            CHECK(d_24g.draft_screen);
            reconcile_cuda_sm89_16g_wddm_muse_draft_screen(d_24g, topo_24g, ctx_high, /*early_draft_screen=*/false);
            CHECK(d_24g.draft_screen);
        }

        // Batch / kv_block_cache / ple_direct / hc_fp8 sweep on sm89-16g-wddm-muse:
        // 16 GiB guardrails must remain strictly OFF/0 across every combination.
        {
            for (int b : {1, 2, 4, 8, 16}) {
                for (bool kvbc : {false, true}) {
                    for (bool ple : {false, true}) {
                        for (bool hc : {false, true}) {
                            CudaTierContext ctx_sw{};
                            ctx_sw.all_cached = true;
                            ctx_sw.is_muse_glimmer = true;
                            ctx_sw.batch = b;
                            ctx_sw.kv_block_cache = kvbc;
                            ctx_sw.ple_direct = ple;
                            ctx_sw.hc_fp8 = hc;
                            ctx_sw.free_vram_bytes = 10 * kGiB;
                            const CudaTierDefaults d_sw = cuda_tier_defaults(topo, ctx_sw, true);
                            CHECK(count_active_cuda_tier_features(d_sw) == 28);
                            CHECK(!d_sw.cuda_muse_batch_df2);
                            CHECK(d_sw.muse_prompt_batch == 0);
                            CHECK(!d_sw.df2_gpu_embed);
                            CHECK(!d_sw.cuda_gpu_embed);
                            CHECK(d_sw.partial_writing_chunk == 0);
                            CHECK(!d_sw.ple_global_prefetch);
                            CHECK(d_sw.ple_win_stride == 0);
                            CHECK(!d_sw.auto_ple_direct);
                            CHECK(!d_sw.hc_fp8_gr_opt);
                            CHECK(!d_sw.hc_fp8_up_tc);
                            CHECK(d_sw.vram_reserve_cap_mib == 0);
                            CHECK(d_sw.nvfp4_prefill_mode == 0);
                            CHECK(!d_sw.muse_nvfp4_dense);
                            check_16g_wddm_guardrails_off(d_sw);
                        }
                    }
                }
            }
        }

        // Zero leakage: early_draft_screen == true must NEVER flip draft_screen on non-matching settled contexts
        // or other hardware topologies.
        auto check_no_reconcile_leak = [&](const CudaHwTopo& other_topo, const CudaTierContext& other_ctx) {
            CudaTierDefaults d_other = cuda_tier_defaults(other_topo, other_ctx, true);
            CHECK(!d_other.draft_screen);
            reconcile_cuda_sm89_16g_wddm_muse_draft_screen(d_other, other_topo, other_ctx, /*early_draft_screen=*/true);
            CHECK(!d_other.draft_screen);
        };
        {
            CudaTierContext c = ctx;
            c.free_vram_bytes = 1 * kGiB;

            CudaTierContext c_non_muse = c;
            c_non_muse.is_muse_glimmer = false;
            check_no_reconcile_leak(topo, c_non_muse);

            CudaTierContext c_partial = c;
            c_partial.all_cached = false;
            check_no_reconcile_leak(topo, c_partial);

            CudaTierContext c_split = c;
            c_split.split = true;
            check_no_reconcile_leak(topo, c_split);

            CudaTierContext c_dump = c;
            c_dump.dump = true;
            check_no_reconcile_leak(topo, c_dump);

            CudaHwTopo t_linux = topo;
            t_linux.is_windows = false;
            t_linux.is_wddm = false;
            check_no_reconcile_leak(t_linux, c);

            CudaHwTopo t_sm120 = topo;
            t_sm120.sm_major = 12;
            t_sm120.sm_minor = 0;
            check_no_reconcile_leak(t_sm120, c);

            const CudaHwTopo t_ram16 = make_sm89_16g_wddm_topo(16 * kGiB, 16 * kGiB);
            check_no_reconcile_leak(t_ram16, c);
        }
    }

    // 3. kv_nvfp4=true with muse_nvfp4_d128 override/env gating muse_kv_cow & muse_cascade_attn (settled + early).
    {
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.is_muse_glimmer = true;
        ctx.kv_nvfp4 = true;
        ctx.free_vram_bytes = 3 * kGiB;

        const CudaTierDefaults d_nv4 = cuda_tier_defaults(topo, ctx, true, false, -1, -1);
        CHECK(d_nv4.muse_nvfp4_d128);
        CHECK(d_nv4.muse_kv_cow);
        CHECK(!d_nv4.muse_fattn_mxf4qk);
        CHECK(d_nv4.muse_cascade_attn);
        CHECK(!d_nv4.muse_fdec_wave_k64);
        CHECK(d_nv4.flash128_v2_mode == 1);
        CHECK(count_active_cuda_tier_features(d_nv4) == 28);

        const CudaTierDefaults d_ov0 = cuda_tier_defaults(topo, ctx, true, false, /*override=*/0, /*env=*/1);
        CHECK(d_ov0.muse_nvfp4_d128);
        CHECK(!d_ov0.muse_kv_cow);
        CHECK(!d_ov0.muse_cascade_attn);
        CHECK(d_ov0.flash128_v2_mode == 1);
        CHECK(count_active_cuda_tier_features(d_ov0) == 26);

        const CudaTierDefaults d_env0 = cuda_tier_defaults(topo, ctx, true, false, /*override=*/-1, /*env=*/0);
        CHECK(d_env0.muse_nvfp4_d128);
        CHECK(!d_env0.muse_kv_cow);
        CHECK(!d_env0.muse_cascade_attn);
        CHECK(count_active_cuda_tier_features(d_env0) == 26);

        const CudaTierDefaults d_ov1 = cuda_tier_defaults(topo, ctx, true, false, /*override=*/1, /*env=*/0);
        CHECK(d_ov1.muse_nvfp4_d128);
        CHECK(d_ov1.muse_kv_cow);
        CHECK(d_ov1.muse_cascade_attn);
        CHECK(count_active_cuda_tier_features(d_ov1) == 28);

        // When kv_nvfp4=false, muse_nvfp4_d128=0 must not disable Q8/FP16 muse_kv_cow or muse_cascade_attn.
        CudaTierContext ctx_q8 = ctx;
        ctx_q8.kv_nvfp4 = false;
        const CudaTierDefaults d_q8_ov0 = cuda_tier_defaults(topo, ctx_q8, true, false, 0, 0);
        CHECK(d_q8_ov0.muse_kv_cow);
        CHECK(d_q8_ov0.muse_cascade_attn);

        // Early equivalents:
        const CudaTierDefaults de_nv4 = cuda_tier_defaults_early(
            topo, false, false, true, false, false, true, /*kv_nvfp4=*/true, false, -1, -1, 0, false, 5 * kGiB);
        CHECK(de_nv4.muse_nvfp4_d128 && de_nv4.muse_kv_cow && de_nv4.draft_screen);
        CHECK(count_active_cuda_tier_features(de_nv4) == 10);

        const CudaTierDefaults de_ov0 = cuda_tier_defaults_early(
            topo, false, false, true, false, false, true, /*kv_nvfp4=*/true, false, 0, 1, 0, false, 5 * kGiB);
        CHECK(de_ov0.muse_nvfp4_d128 && !de_ov0.muse_kv_cow && de_ov0.draft_screen);
        CHECK(count_active_cuda_tier_features(de_ov0) == 9);

        const CudaTierDefaults de_env0 = cuda_tier_defaults_early(
            topo, false, false, true, false, false, true, /*kv_nvfp4=*/true, false, -1, 0, 0, false, 5 * kGiB);
        CHECK(de_env0.muse_nvfp4_d128 && !de_env0.muse_kv_cow && de_env0.draft_screen);
        CHECK(count_active_cuda_tier_features(de_env0) == 9);

        const CudaTierDefaults de_ov1 = cuda_tier_defaults_early(
            topo, false, false, true, false, false, true, /*kv_nvfp4=*/true, false, 1, 0, 0, false, 5 * kGiB);
        CHECK(de_ov1.muse_nvfp4_d128 && de_ov1.muse_kv_cow && de_ov1.draft_screen);

        const CudaTierDefaults de_q8_ov0 = cuda_tier_defaults_early(
            topo, false, false, true, false, false, true, /*kv_nvfp4=*/false, false, 0, 0, 0, false, 5 * kGiB);
        CHECK(de_q8_ov0.muse_kv_cow);
    }

    // 4. Strict isolation / zero-extrapolation matrix (SM89-16G-WDDM-L05).
    {
        auto assert_muse_neighbor_baseline = [&](const CudaHwTopo& t, const CudaTierContext& c,
                                                 bool autotune = true, bool low_ram = false) {
            if (autotune) CHECK(!is_cuda_sm89_16g_wddm_muse_resident_tier(t, c));
            CHECK(std::strcmp(cuda_tier_profile_name(t, c, autotune, low_ram),
                              autotune ? "baseline" : "off") == 0);
            const CudaTierDefaults d_out = cuda_tier_defaults(t, c, autotune, low_ram);
            CHECK(defaults_equal(d_out, baseline));
            const CudaTierDefaults de_out = cuda_tier_defaults_early(
                t, c.split, !c.all_cached, autotune, false, low_ram, c.is_muse_glimmer, c.kv_nvfp4, c.dump,
                -1, -1, c.batch, c.kv_block_cache, /*early_post_weight_free_bytes=*/10 * kGiB);
            CHECK(defaults_equal(de_out, baseline));
        };

        CudaTierContext ctx_base{};
        ctx_base.all_cached = true;
        ctx_base.is_muse_glimmer = true;
        ctx_base.free_vram_bytes = 10 * kGiB;

        // 4a. Non-Muse all-cached on 4060 Ti 16G WDDM (e.g., Inkling-2-Mini IQ3_S, MiniCPM-o 5.5) -> exact baseline!
        {
            CudaTierContext ctx_non_muse = ctx_base;
            ctx_non_muse.is_muse_glimmer = false;
            CHECK(!is_cuda_sm89_16g_wddm_muse_resident_early(topo, false, false, false, false));
            assert_muse_neighbor_baseline(topo, ctx_non_muse);
        }

        // 4b. Partial-cache on 4060 Ti 16G WDDM (Qwen4-35B-A3B & partial Muse) -> sm89-16g-wddm-32g unchanged!
        {
            CudaTierContext ctx_part{};
            ctx_part.all_cached = false;
            ctx_part.is_muse_glimmer = false;
            CHECK(!is_cuda_sm89_16g_wddm_muse_resident_tier(topo, ctx_part));
            CHECK(is_cuda_sm89_16g_wddm_tier(topo, ctx_part));
            CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx_part, true), "sm89-16g-wddm-32g") == 0);
            const CudaTierDefaults d_part = cuda_tier_defaults(topo, ctx_part, true);
            CHECK(count_active_cuda_tier_features(d_part) == 58);
            CHECK(!d_part.muse_nvfp4_d128 && !d_part.draft_screen);

            CudaTierContext ctx_part_muse = ctx_part;
            ctx_part_muse.is_muse_glimmer = true;
            CHECK(!is_cuda_sm89_16g_wddm_muse_resident_tier(topo, ctx_part_muse));
            CHECK(!is_cuda_sm89_16g_wddm_muse_resident_early(topo, false, true, true, false));
            CHECK(is_cuda_sm89_16g_wddm_tier(topo, ctx_part_muse));
            CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx_part_muse, true), "sm89-16g-wddm-32g") == 0);
            const CudaTierDefaults d_pm = cuda_tier_defaults(topo, ctx_part_muse, true);
            CHECK(count_active_cuda_tier_features(d_pm) == 37);
            CHECK(!d_pm.muse_nvfp4_d128 && !d_pm.draft_screen);
            const CudaTierDefaults de_pm = cuda_tier_defaults_early(
                topo, false, true, true, false, false, true, false, false, -1, -1, 0, false, 10 * kGiB);
            CHECK(count_active_cuda_tier_features(de_pm) == 6);
            CHECK(!de_pm.muse_nvfp4_d128 && !de_pm.draft_screen);
        }

        // 4c. --dump, --layer-split, --expert-gpu >= 0, and STRATA_CUDA_AUTOTUNE=0 -> exact baseline / off!
        {
            CudaTierContext ctx_dump = ctx_base;
            ctx_dump.dump = true;
            CHECK(!is_cuda_sm89_16g_wddm_muse_resident_early(topo, false, false, true, true));
            assert_muse_neighbor_baseline(topo, ctx_dump);

            CudaTierContext ctx_split = ctx_base;
            ctx_split.split = true;
            CHECK(!is_cuda_sm89_16g_wddm_muse_resident_early(topo, true, false, true, false));
            assert_muse_neighbor_baseline(topo, ctx_split);

            CudaTierContext ctx_mg = ctx_base;
            ctx_mg.split = is_cuda_multi_gpu(/*split=*/false, /*expert_gpu=*/0);
            CHECK(ctx_mg.split);
            assert_muse_neighbor_baseline(topo, ctx_mg);

            assert_muse_neighbor_baseline(topo, ctx_base, /*autotune=*/false);
        }

        // 4d. VRAM boundaries: [14 GiB, 18 GiB] accepted; 8G, 12G, 14G-1, 18G+1, 24G WDDM rejected!
        {
            for (uint64_t ok_vram : {14 * kGiB, 16 * kGiB, 18 * kGiB}) {
                const CudaHwTopo ok_t = make_sm89_16g_wddm_topo(ok_vram, 32 * kGiB);
                CHECK(is_cuda_sm89_16g_wddm_muse_resident_tier(ok_t, ctx_base));
                CHECK(is_cuda_sm89_16g_wddm_muse_resident_early(ok_t, false, false, true, false));
                CHECK(std::strcmp(cuda_tier_profile_name(ok_t, ctx_base, true), "sm89-16g-wddm-muse") == 0);
            }
            for (uint64_t bad_vram : {8 * kGiB, 12 * kGiB, 14 * kGiB - 1, 18 * kGiB + 1, 24 * kGiB}) {
                const CudaHwTopo bad_t = make_sm89_16g_wddm_topo(bad_vram, 32 * kGiB);
                assert_muse_neighbor_baseline(bad_t, ctx_base);
            }
        }

        // 4e. Host RAM boundaries: >= 28 GiB accepted; < 28 GiB rejected (even with low_ram_opt_in=true)!
        {
            const CudaHwTopo ram_28g = make_sm89_16g_wddm_topo(16 * kGiB, 28 * kGiB);
            CHECK(is_cuda_sm89_16g_wddm_muse_resident_tier(ram_28g, ctx_base));
            CHECK(std::strcmp(cuda_tier_profile_name(ram_28g, ctx_base, true), "sm89-16g-wddm-muse") == 0);
            for (uint64_t bad_ram : {16 * kGiB, 28 * kGiB - 1}) {
                const CudaHwTopo bad_t = make_sm89_16g_wddm_topo(16 * kGiB, bad_ram);
                assert_muse_neighbor_baseline(bad_t, ctx_base, /*autotune=*/true, /*low_ram=*/false);
                assert_muse_neighbor_baseline(bad_t, ctx_base, /*autotune=*/true, /*low_ram=*/true);
            }
        }

        // 4f. OS / driver / architecture boundaries: Linux, WSL2, TCC, sm_120, sm_86 -> exact baseline!
        {
            CudaHwTopo lin = topo;
            lin.is_windows = false;
            lin.is_wddm = false;
            assert_muse_neighbor_baseline(lin, ctx_base);

            CudaHwTopo wsl = topo;
            wsl.is_windows = false;
            wsl.is_wddm = true;
            assert_muse_neighbor_baseline(wsl, ctx_base);

            CudaHwTopo tcc = topo;
            tcc.is_windows = true;
            tcc.is_wddm = false;
            assert_muse_neighbor_baseline(tcc, ctx_base);

            CudaHwTopo sm120 = topo;
            sm120.sm_major = 12;
            sm120.sm_minor = 0;
            sm120.device_name = "NVIDIA GeForce RTX 5060 Ti";
            assert_muse_neighbor_baseline(sm120, ctx_base);

            CudaHwTopo sm86 = topo;
            sm86.sm_major = 8;
            sm86.sm_minor = 6;
            sm86.device_name = "NVIDIA RTX A4000";
            assert_muse_neighbor_baseline(sm86, ctx_base);
        }
    }

#if !defined(_WIN32)
    // 5. Startup diagnostic log check: profile=sm89-16g-wddm-muse, precision switches, and reconciled active count.
    {
        ScopedEnv g_grp("STRATA_POLY_Q8_PREFILL_GRP");
        ScopedEnv g_dq("STRATA_POLY_DENSE_Q8_REQUANT");
        ScopedEnv g_q8tc("STRATA_POLY_Q8_TC");
        ScopedEnv g_dtc("STRATA_POLY_DENSE_TC");
        ScopedEnv g_q8p("STRATA_POLY_Q8P_WIDE_TC");
        test_set_env("STRATA_POLY_Q8_PREFILL_GRP", nullptr);
        test_set_env("STRATA_POLY_DENSE_Q8_REQUANT", nullptr);
        test_set_env("STRATA_POLY_Q8_TC", nullptr);
        test_set_env("STRATA_POLY_DENSE_TC", nullptr);
        test_set_env("STRATA_POLY_Q8P_WIDE_TC", nullptr);

        auto capture_stderr = [](auto&& fn) -> std::string {
            std::fflush(stderr);
            int fds[2] = {-1, -1};
            if (pipe(fds) != 0) return {};
            const int saved = dup(STDERR_FILENO);
            if (saved < 0) {
                close(fds[0]);
                close(fds[1]);
                return {};
            }
            dup2(fds[1], STDERR_FILENO);
            close(fds[1]);
            fn();
            std::fflush(stderr);
            dup2(saved, STDERR_FILENO);
            close(saved);
            std::string out;
            char buf[512];
            for (;;) {
                const ssize_t n = read(fds[0], buf, sizeof(buf));
                if (n <= 0) break;
                out.append(buf, static_cast<size_t>(n));
            }
            close(fds[0]);
            return out;
        };

        set_cuda_hw_topo_override_for_test(&topo);
        set_cuda_autotune_override_for_test(1);

        CudaTierContext ctx_muse{};
        ctx_muse.all_cached = true;
        ctx_muse.is_muse_glimmer = true;
        ctx_muse.free_vram_bytes = 3 * kGiB;
        const std::string s_muse = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_muse); });
        CHECK(s_muse.find("profile=sm89-16g-wddm-muse") != std::string::npos);
        CHECK(s_muse.find("28 features active") != std::string::npos);
        CHECK(s_muse.find("precision=[q8p_wide_tc,dense_q8_requant,q8_prefill_grp=256]") != std::string::npos);

        // Reconciled early_draft_screen=1 with low settled free VRAM (1 GiB) logs 28 features active.
        CudaTierContext ctx_low_free = ctx_muse;
        ctx_low_free.free_vram_bytes = 1 * kGiB;
        const std::string s_low_unrec = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_low_free); });
        CHECK(s_low_unrec.find("27 features active") != std::string::npos);
        const std::string s_low_rec = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_low_free, false, 1); });
        CHECK(s_low_rec.find("profile=sm89-16g-wddm-muse") != std::string::npos);
        CHECK(s_low_rec.find("28 features active") != std::string::npos);

        // Symmetric reconciled early_draft_screen=0 with high settled free VRAM (4 GiB) logs 27 features active.
        CudaTierContext ctx_high_free = ctx_muse;
        ctx_high_free.free_vram_bytes = 4 * kGiB;
        const std::string s_high_rec = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_high_free, false, 0); });
        CHECK(s_high_rec.find("profile=sm89-16g-wddm-muse") != std::string::npos);
        CHECK(s_high_rec.find("27 features active") != std::string::npos);

        CudaTierContext ctx_non_muse = ctx_muse;
        ctx_non_muse.is_muse_glimmer = false;
        const std::string s_non = capture_stderr([&]() { log_cuda_hw_topo(0, ctx_non_muse); });
        CHECK(s_non.find("profile=baseline") != std::string::npos);

        set_cuda_hw_topo_override_for_test(nullptr);
        set_cuda_autotune_override_for_test(-1);
    }
#endif
}

void test_sm89_16g_wddm_batch_mtp_auto_graduation() {
    const CudaHwTopo s89_16 = make_sm89_16g_wddm_topo();

    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;
    ctx_part.dump = false;
    ctx_part.is_muse_glimmer = false;
    ctx_part.batch = 2;

    // 1. Positive activation strictly on sm89-16g-wddm-32g early & settled when !is_muse_glimmer && !dump && batch >= 2.
    {
        for (int b : {2, 3, 4, 8}) {
            CudaTierContext c = ctx_part;
            c.batch = b;
            const CudaTierDefaults ds = cuda_tier_defaults(s89_16, c, /*autotune=*/true);
            CHECK(ds.cuda_batch_mtp_auto);
            CHECK(ds.cuda_batch_mtp_k_mode == 0);
            CHECK(count_active_cuda_tier_features(ds) == 59);

            const CudaTierDefaults de = cuda_tier_defaults_early(
                s89_16, /*split=*/false, /*partial_cache_expected=*/true, /*autotune=*/true,
                /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/false,
                /*kv_nvfp4=*/false, /*dump=*/false, -1, -1, /*batch=*/b, /*kv_block_cache=*/false);
            CHECK(de.cuda_batch_mtp_auto);
            CHECK(de.cuda_batch_mtp_k_mode == 0);
            CHECK(count_active_cuda_tier_features(de) == 9);
        }
    }

    // 2. Negative checks on sm89-16g-wddm-32g contexts (batch=0/1, is_muse_glimmer, dump, autotune=false, split, all_cached)
    //    and strict zero-extrapolation across ALL other hardware tiers.
    {
        for (int b : {0, 1}) {
            CudaTierContext c = ctx_part;
            c.batch = b;
            CHECK(!cuda_tier_defaults(s89_16, c, true).cuda_batch_mtp_auto);
            CHECK(!cuda_tier_defaults_early(s89_16, false, true, true, true, false, false, false, false, -1, -1, b)
                       .cuda_batch_mtp_auto);
        }
        {
            CudaTierContext c_muse = ctx_part;
            c_muse.is_muse_glimmer = true;
            CHECK(!cuda_tier_defaults(s89_16, c_muse, true).cuda_batch_mtp_auto);
            CHECK(!cuda_tier_defaults_early(s89_16, false, true, true, true, false, /*is_muse_glimmer=*/true, false,
                                            false, -1, -1, 4)
                       .cuda_batch_mtp_auto);
        }
        {
            CudaTierContext c_dump = ctx_part;
            c_dump.dump = true;
            CHECK(!cuda_tier_defaults(s89_16, c_dump, true).cuda_batch_mtp_auto);
            CHECK(!cuda_tier_defaults_early(s89_16, false, true, true, true, false, false, false, /*dump=*/true,
                                            -1, -1, 4)
                       .cuda_batch_mtp_auto);
        }
        {
            CHECK(!cuda_tier_defaults(s89_16, ctx_part, /*autotune=*/false).cuda_batch_mtp_auto);
            CHECK(!cuda_tier_defaults_early(s89_16, false, true, /*autotune=*/false, true, false, false, false, false,
                                            -1, -1, 4)
                       .cuda_batch_mtp_auto);
        }
        {
            CudaTierContext c_split = ctx_part;
            c_split.split = true;
            CHECK(!cuda_tier_defaults(s89_16, c_split, true).cuda_batch_mtp_auto);
            CHECK(!cuda_tier_defaults_early(s89_16, /*split=*/true, true, true, true, false, false, false, false,
                                            -1, -1, 4)
                       .cuda_batch_mtp_auto);
        }
        {
            CudaTierContext c_res = ctx_part;
            c_res.all_cached = true;
            CHECK(!cuda_tier_defaults(s89_16, c_res, true).cuda_batch_mtp_auto);
            CHECK(!cuda_tier_defaults_early(s89_16, false, /*partial_cache_expected=*/false, true, true, false, false,
                                            false, false, -1, -1, 4)
                       .cuda_batch_mtp_auto);
        }

        // All other tiers (settled & early) must keep cuda_batch_mtp_auto == false even at batch=4:
        CudaTierContext ctx_res = ctx_part;
        ctx_res.all_cached = true;
        ctx_res.batch = 4;
        ctx_res.free_vram_bytes = 32 * kGiB;
        CudaTierContext ctx_part4 = ctx_part;
        ctx_part4.batch = 4;

        // sm120-8g-wddm-32g
        const CudaHwTopo w8_32 = make_win8g_topo(8 * kGiB, 32 * kGiB);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part4, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true, true, false, false, false, false, -1, -1, 4)
                   .cuda_batch_mtp_auto);

        // sm120-8g-wddm-16g
        const CudaHwTopo w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(w8_16, ctx_part4, true, /*low_ram_opt_in=*/true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(w8_16, false, true, true, true, /*low_ram_opt_in=*/true, false, false, false,
                                        -1, -1, 4)
                   .cuda_batch_mtp_auto);

        // sm89-24g-linux-partial & sm89-24g-linux-resident
        const CudaHwTopo s89_24 = make_sm89_24g_linux_topo();
        CHECK(!cuda_tier_defaults(s89_24, ctx_part4, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults(s89_24, ctx_res, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(s89_24, false, true, true, true, false, false, false, false, -1, -1, 4)
                   .cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(s89_24, false, false, true, true, false, false, false, false, -1, -1, 4)
                   .cuda_batch_mtp_auto);

        // sm89-16g-wddm-muse
        CudaTierContext ctx_muse_res = ctx_res;
        ctx_muse_res.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(s89_16, ctx_muse_res, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(s89_16, false, false, true, true, false, /*is_muse_glimmer=*/true, false,
                                        false, -1, -1, 4, false, 6 * kGiB)
                   .cuda_batch_mtp_auto);

        // sm120-96g-linux
        const CudaHwTopo l96 = make_linux96g_topo();
        CHECK(!cuda_tier_defaults(l96, ctx_res, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(l96, false, false, true, true, false, false, false, false, -1, -1, 4)
                   .cuda_batch_mtp_auto);

        // sm121-gb10-128g-uma
        const CudaHwTopo gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(gb10, ctx_res, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(gb10, false, false, true, true, false, false, false, false, -1, -1, 4)
                   .cuda_batch_mtp_auto);

        // baseline (e.g. 16 GiB RAM sm89 WDDM, or sm_86, or Linux 16G sm89)
        const CudaHwTopo s89_16_ram16 = make_sm89_16g_wddm_topo(16 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(s89_16_ram16, ctx_part4, true).cuda_batch_mtp_auto);
        CHECK(!cuda_tier_defaults_early(s89_16_ram16, false, true, true, true, false, false, false, false, -1, -1, 4)
                   .cuda_batch_mtp_auto);
        CudaHwTopo s89_16_lin = s89_16;
        s89_16_lin.is_windows = false;
        s89_16_lin.is_wddm = false;
        CHECK(!cuda_tier_defaults(s89_16_lin, ctx_part4, true).cuda_batch_mtp_auto);
    }

    // 3. has_cuda_active_batch_external_drafter() truth table.
    {
        // No external drafter -> false.
        CHECK(!has_cuda_active_batch_external_drafter(false, false, false, false, false, false));
        CHECK(!has_cuda_active_batch_external_drafter(false, false, true, true, false, false));

        // --dflash2 <dir> (!dg_) WITHOUT batch_df2 / hybrid_df2 falls back to embedded MTP -> false!
        CHECK(!has_cuda_active_batch_external_drafter(/*has_draft_model=*/true, /*has_mtp_dg=*/false,
                                                      /*batch_df2_on=*/false, /*hybrid_df2_on=*/false,
                                                      /*has_dmtp_dir=*/false, /*has_dmtp_env=*/false));
        // --dflash2 <dir> (!dg_) WITH batch_df2 or hybrid_df2 -> true (external batch drafter active).
        CHECK(has_cuda_active_batch_external_drafter(true, false, /*batch_df2_on=*/true, false, false, false));
        CHECK(has_cuda_active_batch_external_drafter(true, false, false, /*hybrid_df2_on=*/true, false, false));
        CHECK(has_cuda_active_batch_external_drafter(true, false, true, true, false, false));

        // --draft-model mtp-*.gguf (has_mtp_dg == true) is an MTP sidecar, never an external block drafter -> false.
        CHECK(!has_cuda_active_batch_external_drafter(true, /*has_mtp_dg=*/true, false, false, false, false));
        CHECK(!has_cuda_active_batch_external_drafter(true, /*has_mtp_dg=*/true, true, true, false, false));

        // --dmtp <dir> or STRATA_POLY_DMTP_DIR always fail-closed to true.
        CHECK(has_cuda_active_batch_external_drafter(false, false, false, false, /*has_dmtp_dir=*/true, false));
        CHECK(has_cuda_active_batch_external_drafter(false, false, false, false, false, /*has_dmtp_env=*/true));
        CHECK(has_cuda_active_batch_external_drafter(true, true, false, false, /*has_dmtp_dir=*/true, false));
        CHECK(has_cuda_active_batch_external_drafter(true, true, false, false, false, /*has_dmtp_env=*/true));
    }

    // 4. should_cuda_auto_enable_batch_mtp() truth table (including draft_enabled for --no-draft / --window 1).
    {
        // Valid sm89-16g-wddm-32g configuration enables auto Batch-MTP.
        CHECK(should_cuda_auto_enable_batch_mtp(/*explicit_mode=*/false, /*tier_batch_mtp_auto=*/true,
                                                /*draft_enabled=*/true, /*has_active_batch_external_drafter=*/false,
                                                /*has_loop_adapter=*/false, /*split=*/false, /*dump=*/false,
                                                /*basinkv=*/false, /*batch=*/2));
        CHECK(should_cuda_auto_enable_batch_mtp(false, true, true, false, false, false, false, false, 4));

        // Each exclusion individually fails closed to false.
        CHECK(!should_cuda_auto_enable_batch_mtp(/*explicit_mode=*/true, true, true, false, false, false, false,
                                                 false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, /*tier_batch_mtp_auto=*/false, true, false, false, false,
                                                 false, false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, /*draft_enabled=*/false, false, false, false, false,
                                                 false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, /*has_active_batch_external_drafter=*/true, false,
                                                 false, false, false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, /*has_loop_adapter=*/true, false, false,
                                                 false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, false, /*split=*/true, false, false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, false, false, /*dump=*/true, false, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, false, false, false, /*basinkv=*/true, 4));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, false, false, false, false, /*batch=*/1));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, false, false, false, false, /*batch=*/0));
        CHECK(!should_cuda_auto_enable_batch_mtp(false, true, true, false, false, false, false, false, /*batch=*/-1));
    }

    // 5. resolve_cuda_batch_mtp_effective_max_seqs(), resolve_cuda_batch_mtp_step_rows(), and
    //    resolve_cuda_partial_batch_mtp_gate() truth tables.
    {
        // Non-graduated tiers: always max(1, opt_max_seqs).
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(2, false, false) == 2);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(2, true, false) == 2);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(0, false, false) == 1);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(-3, true, false) == 1);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(6, false, false) == 6);

        // Graduated tier: unmodified default (opt_max_seqs == 2 && !explicit) promotes to 4;
        // any explicit override OR non-default C++ Options::batch_mtp_max_seqs != 2 is honored.
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(2, false, true) == 4);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(1, false, true) == 1);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(0, false, true) == 1);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(3, false, true) == 3);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(4, false, true) == 4);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(6, false, true) == 6);

        // Graduated tier with explicit override: honors max(1, opt_max_seqs) (both narrowing and widening).
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(1, true, true) == 1);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(2, true, true) == 2);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(0, true, true) == 1);
        CHECK(resolve_cuda_batch_mtp_effective_max_seqs(6, true, true) == 6);

        // High-batch step_snap_slots_ VRAM bound check (--batch 16 / --batch 32 cap to 4 unless explicit).
        CHECK(std::min(16 + 1, resolve_cuda_batch_mtp_effective_max_seqs(2, false, true)) == 4);
        CHECK(std::min(32 + 1, resolve_cuda_batch_mtp_effective_max_seqs(2, false, true)) == 4);
        CHECK(std::min(32 + 1, resolve_cuda_batch_mtp_effective_max_seqs(6, true, true)) == 6);
        CHECK(std::min(2 + 1, resolve_cuda_batch_mtp_effective_max_seqs(2, false, true)) == 3);

        // resolve_cuda_batch_mtp_step_rows(): uncapped stays byte-identical 2 * (batch + 1);
        // capped auto bounds high --batch (15..30) strictly below kStageRows (32) so lends/two_scratch_ stay ON.
        CHECK(resolve_cuda_batch_mtp_step_rows(2, 2, false, /*capped_auto=*/false) == 6);
        CHECK(resolve_cuda_batch_mtp_step_rows(4, 2, false, /*capped_auto=*/false) == 10);
        CHECK(resolve_cuda_batch_mtp_step_rows(16, 2, false, /*capped_auto=*/false) == 34);
        CHECK(resolve_cuda_batch_mtp_step_rows(30, 2, false, /*capped_auto=*/false) == 62);

        CHECK(resolve_cuda_batch_mtp_step_rows(2, 2, false, /*capped_auto=*/true) == 6);
        CHECK(resolve_cuda_batch_mtp_step_rows(3, 2, false, /*capped_auto=*/true) == 8);
        CHECK(resolve_cuda_batch_mtp_step_rows(4, 2, false, /*capped_auto=*/true) == 8);
        CHECK(resolve_cuda_batch_mtp_step_rows(8, 2, false, /*capped_auto=*/true) == 9);
        CHECK(resolve_cuda_batch_mtp_step_rows(16, 2, false, /*capped_auto=*/true) == 17);
        CHECK(resolve_cuda_batch_mtp_step_rows(30, 2, false, /*capped_auto=*/true) == 31);
        CHECK(resolve_cuda_batch_mtp_step_rows(32, 2, false, /*capped_auto=*/true) == 33);
        CHECK(resolve_cuda_batch_mtp_step_rows(8, 6, true, /*capped_auto=*/true) == 12);
        CHECK(resolve_cuda_batch_mtp_step_rows(16, 6, true, /*capped_auto=*/true) == 17);
        CHECK(resolve_cuda_batch_mtp_step_rows(2, 1, false, /*capped_auto=*/true) == 3);
        CHECK(resolve_cuda_batch_mtp_step_rows(4, 1, false, /*capped_auto=*/true) == 5);

        // resolve_cuda_batch_mtp_draft_budget():
        // - Capped auto returns 0 whenever active_seqs > eff_max (prevents row-budget truncation from bypassing
        //   should_draft_step() at C = 5..8 on --batch 8 or C = 5..16 on --batch 16).
        // - Uncapped (capped_auto = false) stays byte-identical to max(0, step_cap - active_seqs).
        {
            const int cap_b8 = resolve_cuda_batch_mtp_step_rows(8, 2, false, true);  // 9
            CHECK(cap_b8 == 9);
            for (int c = 1; c <= 4; ++c) {
                CHECK(resolve_cuda_batch_mtp_draft_budget(c, cap_b8, 2, false, true) == cap_b8 - c);
            }
            for (int c = 5; c <= 8; ++c) {
                CHECK(resolve_cuda_batch_mtp_draft_budget(c, cap_b8, 2, false, true) == 0);
            }

            const int cap_b16 = resolve_cuda_batch_mtp_step_rows(16, 2, false, true);  // 17
            CHECK(cap_b16 == 17);
            for (int c = 1; c <= 4; ++c) {
                CHECK(resolve_cuda_batch_mtp_draft_budget(c, cap_b16, 2, false, true) == cap_b16 - c);
            }
            for (int c = 5; c <= 16; ++c) {
                CHECK(resolve_cuda_batch_mtp_draft_budget(c, cap_b16, 2, false, true) == 0);
            }

            const int cap_b4_m1 = resolve_cuda_batch_mtp_step_rows(4, 1, true, true);  // 5
            CHECK(cap_b4_m1 == 5);
            CHECK(resolve_cuda_batch_mtp_draft_budget(1, cap_b4_m1, 1, true, true) == 4);
            for (int c = 2; c <= 4; ++c) {
                CHECK(resolve_cuda_batch_mtp_draft_budget(c, cap_b4_m1, 1, true, true) == 0);
            }

            // Edge cases & uncapped baseline behavior:
            CHECK(resolve_cuda_batch_mtp_draft_budget(0, 9, 2, false, true) == 0);
            CHECK(resolve_cuda_batch_mtp_draft_budget(-1, 9, 2, false, true) == 0);
            CHECK(resolve_cuda_batch_mtp_draft_budget(4, 4, 2, false, true) == 0);
            for (int c = 1; c <= 8; ++c) {
                CHECK(resolve_cuda_batch_mtp_draft_budget(c, 18, 2, false, /*capped_auto=*/false) == 18 - c);
            }
            CHECK(resolve_cuda_batch_mtp_draft_budget(16, 31, 2, false, /*capped_auto=*/false) == 15);
            CHECK(resolve_cuda_batch_mtp_draft_budget(31, 31, 2, false, /*capped_auto=*/false) == 0);
            CHECK(resolve_cuda_batch_mtp_draft_budget(32, 31, 2, false, /*capped_auto=*/false) == 0);
        }

        // Legacy path (tier_auto == false): strictly requires defer_rank >= 0 and active_seqs in [1..max(1, opt_max_seqs)].
        CHECK(!resolve_cuda_partial_batch_mtp_gate(/*active_seqs=*/1, /*defer_rank=*/-1, 2, false, false));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(2, -1, 2, true, false));
        CHECK(resolve_cuda_partial_batch_mtp_gate(1, 0, 2, false, false));
        CHECK(resolve_cuda_partial_batch_mtp_gate(2, 0, 2, false, false));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(3, 0, 2, false, false));
        CHECK(resolve_cuda_partial_batch_mtp_gate(3, 2, 4, true, false));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(0, 0, 2, false, false));
        CHECK(resolve_cuda_partial_batch_mtp_gate(1, 0, 0, false, false));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(2, 0, 0, false, false));

        // Graduated tier (tier_auto == true): allows defer_rank == -1 for active_seqs 1..4 (default max_seqs=4),
        // rejects active_seqs == 5 and active_seqs <= 0.
        CHECK(!resolve_cuda_partial_batch_mtp_gate(0, -1, 2, false, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(-1, -1, 2, false, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(1, -1, 2, false, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(2, -1, 2, false, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(3, -1, 2, false, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(4, -1, 2, false, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(5, -1, 2, false, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(4, 0, 2, false, true));
        // Non-default C++ Options::batch_mtp_max_seqs != 2 (without explicit flag) is honored (both 1 and 6).
        CHECK(resolve_cuda_partial_batch_mtp_gate(1, -1, 1, /*opt_max_seqs_explicit=*/false, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(2, -1, 1, /*opt_max_seqs_explicit=*/false, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(6, -1, 6, /*opt_max_seqs_explicit=*/false, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(7, -1, 6, /*opt_max_seqs_explicit=*/false, true));

        // Explicit opt_max_seqs_explicit == true overrides the tier default 4 (both narrowing and widening).
        CHECK(resolve_cuda_partial_batch_mtp_gate(2, -1, 2, /*opt_max_seqs_explicit=*/true, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(3, -1, 2, /*opt_max_seqs_explicit=*/true, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(1, -1, 1, /*opt_max_seqs_explicit=*/true, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(2, -1, 1, /*opt_max_seqs_explicit=*/true, true));
        CHECK(resolve_cuda_partial_batch_mtp_gate(6, -1, 6, /*opt_max_seqs_explicit=*/true, true));
        CHECK(!resolve_cuda_partial_batch_mtp_gate(7, -1, 6, /*opt_max_seqs_explicit=*/true, true));
    }

    // 6. Bit-slot word-2 bit 20 (logical bit 148), seqlock snapshot round-trip, and reset_active_cuda_tier_defaults().
    {
        constexpr size_t kBit =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_mtp_auto);
        static_assert(kBit == 148u && kBit / 64u == 2u && kBit % 64u == 20u,
                      "cuda_batch_mtp_auto must auto-number to word 2 bit 20 (logical bit 148)");
        CudaTierDefaults d_only{};
        d_only.cuda_batch_mtp_auto = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 20));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_batch_mtp_auto);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_batch_mtp_auto);
    }
}

void test_sm89_24g_resident_moe_tiled_batch_graduation() {
    const CudaHwTopo t89 = make_sm89_24g_linux_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 6 * kGiB;

    // Positive: sm89-24g-linux-resident with concurrent batch >= 4 (!is_muse_glimmer, !dump, !split, autotune).
    for (int b : {4, 8, 16, 32}) {
        CudaTierContext c = ctx_res;
        c.batch = b;
        const CudaTierDefaults d = cuda_tier_defaults(t89, c, true);
        CHECK(d.cuda_moe_tiled);
        CHECK(!d.cuda_moe_kquant_nt512);
    }

    // Solo / low-batch (< 4) stay strictly OFF (zero solo churn).
    for (int b : {0, 1, 2, 3}) {
        CudaTierContext c = ctx_res;
        c.batch = b;
        CHECK(!cuda_tier_defaults(t89, c, true).cuda_moe_tiled);
    }

    // Negative guards on sm89-24g-linux-resident at batch=16: Muse, dump, split, autotune=false, early.
    CudaTierContext ctx_b16 = ctx_res;
    ctx_b16.batch = 16;
    {
        CudaTierContext c_muse = ctx_b16;
        c_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t89, c_muse, true).cuda_moe_tiled);
        CudaTierContext c_dump = ctx_b16;
        c_dump.dump = true;
        CHECK(!cuda_tier_defaults(t89, c_dump, true).cuda_moe_tiled);
        CudaTierContext c_split = ctx_b16;
        c_split.split = true;
        CHECK(!cuda_tier_defaults(t89, c_split, true).cuda_moe_tiled);
        CHECK(!cuda_tier_defaults(t89, ctx_b16, false).cuda_moe_tiled);
        CHECK(!cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, false, -1, -1, 16)
                   .cuda_moe_tiled);
    }

    // Zero extrapolation to unverified tiers at batch=16 (partial, 16G WDDM, 8G WDDM, unmeasured sm_90);
    // already-graduated sm120-96g and sm121-gb10 keep their existing cuda_moe_tiled=true unchanged.
    CudaTierContext ctx_part = ctx_b16;
    ctx_part.all_cached = false;
    CHECK(!cuda_tier_defaults(t89, ctx_part, true).cuda_moe_tiled);
    CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_moe_tiled);
    CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, true).cuda_moe_tiled);
    CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true)
               .cuda_moe_tiled);
    CHECK(cuda_tier_defaults(make_sm121_gb10_topo(), ctx_b16, true).cuda_moe_tiled);
    CHECK(cuda_tier_defaults(make_linux96g_topo(), ctx_b16, true).cuda_moe_tiled);
    {
        CudaHwTopo t90 = make_linux96g_topo(80 * kGiB);
        t90.sm_major = 9;
        t90.sm_minor = 0;
        CHECK(!cuda_tier_defaults(t90, ctx_b16, true).cuda_moe_tiled);
    }
}

void test_sm89_24g_resident_step_rmax256_graduation() {
    const CudaHwTopo t89 = make_sm89_24g_linux_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 6 * kGiB;

    // Positive: sm89-24g-linux-resident (both settled and early) at high concurrency batch >= 32.
    for (int b : {32, 48, 64}) {
        CudaTierContext c = ctx_res;
        c.batch = b;
        CHECK(cuda_tier_defaults(t89, c, true).cuda_step_rmax == 256);
        CHECK(cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, false, -1, -1, b)
                  .cuda_step_rmax == 256);
    }

    // Solo and low/mid concurrency (batch < 32, incl. B=24 DFlash2) stay strictly at 64.
    for (int b : {0, 1, 4, 8, 16, 24, 31}) {
        CudaTierContext c = ctx_res;
        c.batch = b;
        CHECK(cuda_tier_defaults(t89, c, true).cuda_step_rmax == 64);
        CHECK(cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, false, -1, -1, b)
                  .cuda_step_rmax == 64);
    }

    // Negative guards at batch=32: Muse, dump, split, autotune=false, and partial_cache_expected.
    CudaTierContext ctx_b32 = ctx_res;
    ctx_b32.batch = 32;
    {
        CudaTierContext c_muse = ctx_b32;
        c_muse.is_muse_glimmer = true;
        CHECK(cuda_tier_defaults(t89, c_muse, true).cuda_step_rmax == 64);
        CHECK(cuda_tier_defaults_early(t89, false, false, true, true, false, true, false, false, -1, -1, 32)
                  .cuda_step_rmax == 64);

        CudaTierContext c_dump = ctx_b32;
        c_dump.dump = true;
        CHECK(cuda_tier_defaults(t89, c_dump, true).cuda_step_rmax == 64);
        CHECK(cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, /*dump=*/true, -1, -1, 32)
                  .cuda_step_rmax == 64);

        CudaTierContext c_split = ctx_b32;
        c_split.split = true;
        CHECK(cuda_tier_defaults(t89, c_split, true).cuda_step_rmax == 64);
        CHECK(cuda_tier_defaults_early(t89, true, false, true, true, false, false, false, false, -1, -1, 32)
                  .cuda_step_rmax == 64);

        CHECK(cuda_tier_defaults(t89, ctx_b32, false).cuda_step_rmax == 64);
        CHECK(cuda_tier_defaults_early(t89, false, false, false, true, false, false, false, false, -1, -1, 32)
                  .cuda_step_rmax == 64);
        CHECK(cuda_tier_defaults_early(t89, false, true, true, true, false, false, false, false, -1, -1, 32)
                  .cuda_step_rmax == 64);
    }

    // Zero extrapolation to unverified tiers at batch=32 (partial, 16G WDDM, 8G WDDM, unmeasured sm_90);
    // already-graduated sm120-96g and sm121-gb10 keep their existing cuda_step_rmax=256 unchanged.
    CudaTierContext ctx_part = ctx_b32;
    ctx_part.all_cached = false;
    CHECK(cuda_tier_defaults(t89, ctx_part, true).cuda_step_rmax == 64);
    CHECK(cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_step_rmax == 64);
    CHECK(cuda_tier_defaults(make_win8g_topo(), ctx_part, true).cuda_step_rmax == 64);
    CHECK(cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true)
              .cuda_step_rmax == 64);
    CHECK(cuda_tier_defaults(make_linux96g_topo(), ctx_b32, true).cuda_step_rmax == 256);
    CHECK(cuda_tier_defaults(make_sm121_gb10_topo(), ctx_b32, true).cuda_step_rmax == 256);
    {
        CudaHwTopo t90 = make_linux96g_topo(80 * kGiB);
        t90.sm_major = 9;
        t90.sm_minor = 0;
        CHECK(cuda_tier_defaults(t90, ctx_b32, true).cuda_step_rmax == 64);
    }
}

void test_sm121_gb10_blackwell_harvest() {
    const CudaHwTopo gb10 = make_sm121_gb10_topo();
    CudaTierContext ctx{};
    ctx.all_cached = true;
    ctx.split = false;
    ctx.dump = false;
    ctx.is_muse_glimmer = false;
    ctx.free_vram_bytes = 64 * kGiB;

    auto lookup_from = [](const std::vector<std::pair<const char*, const char*>>& kvs) {
        return [kvs](const char* name) noexcept -> const char* {
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.first, name) == 0) return kv.second;
            }
            return nullptr;
        };
    };
    const auto empty_env = lookup_from({});

    auto check_harvest_all_off = [](const CudaTierDefaults& d) {
        CHECK(!d.cuda_moe_kquant_tc);
        CHECK(!d.nvfp4_x2_sm120);
        CHECK(!d.nvfp4_gpu_group);
        CHECK(!d.cuda_qsa_decoupled_prefill);
        CHECK(d.cuda_qsa_score_l2_cap_mib == 0);
        CHECK(!d.cuda_qsa_pair_q8_f16pv);
        CHECK(!d.cuda_qsa_pair_nvfp4_f16pv);
        CHECK(!d.cuda_qsa_pair_nvfp4_mxf4qk);
        CHECK(!d.cuda_qsa_bscores_f16acc);
        CHECK(!d.df2_ctx_batch_tc);
    };

    // 1. All 10 harvested fields ON for sm121-gb10-128g-uma (!is_muse_glimmer && !dump && autotune=true).
    const CudaTierDefaults d_on = cuda_tier_defaults(gb10, ctx, true);
    CHECK(d_on.cuda_moe_kquant_tc);
    CHECK(d_on.nvfp4_x2_sm120);
    CHECK(d_on.nvfp4_gpu_group);
    CHECK(d_on.cuda_qsa_decoupled_prefill);
    CHECK(d_on.cuda_qsa_score_l2_cap_mib == 24);
    CHECK(d_on.cuda_qsa_pair_q8_f16pv);
    CHECK(d_on.cuda_qsa_pair_nvfp4_f16pv);
    CHECK(d_on.cuda_qsa_pair_nvfp4_mxf4qk);
    CHECK(d_on.cuda_qsa_bscores_f16acc);
    CHECK(d_on.df2_ctx_batch_tc);
    CHECK(count_active_cuda_tier_features(d_on) == 66);

    // Active-tier L2 cap runtime helper returns 24 MiB / 4 floats on 24 MiB L2 GB10.
    reset_active_cuda_tier_defaults();
    set_active_cuda_tier_defaults(d_on);
#if TEST_CUDA_POLICY_ACTIVE
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(24) << 20) == (size_t(24) << 20) / 4u);
    CHECK(q4_cuda_qsa_score_l2_cap_floats(0) == (size_t(24) << 20) / 4u);
#else
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(24) << 20) == kCudaQsaScoreL2CapFloats);
#endif
    reset_active_cuda_tier_defaults();

    // 2. Measured-regressive / neutral GB10 switches remain strictly OFF.
    CHECK(!d_on.wide_mmvq_cg_smemx);
    CHECK(!d_on.cuda_qsa_score_bf16);
    CHECK(!d_on.cuda_gdn_mid_chain);
    CHECK(!d_on.cuda_moe_kquant_tc_ext);

    // 3. ctx.dump == true keeps all 10 fields OFF/0.
    {
        CudaTierContext ctx_dump = ctx;
        ctx_dump.dump = true;
        check_harvest_all_off(cuda_tier_defaults(gb10, ctx_dump, true));
    }

    // 4. ctx.is_muse_glimmer == true keeps all 10 fields OFF/0 (Muse branch unchanged).
    {
        CudaTierContext ctx_muse = ctx;
        ctx_muse.is_muse_glimmer = true;
        const CudaTierDefaults d_muse = cuda_tier_defaults(gb10, ctx_muse, true);
        check_harvest_all_off(d_muse);
        CHECK(!d_muse.wide_mmvq_cg_smemx && !d_muse.cuda_qsa_score_bf16 && !d_muse.cuda_gdn_mid_chain &&
              !d_muse.cuda_moe_kquant_tc_ext);
    }

    // 5. autotune_enabled == false (STRATA_CUDA_AUTOTUNE=0) rolls back all 10 fields to OFF/0.
    {
        set_cuda_autotune_override_for_test(0);
        CHECK(!cuda_autotune_enabled());
        check_harvest_all_off(cuda_tier_defaults(gb10, ctx, cuda_autotune_enabled()));
        set_cuda_autotune_override_for_test(-1);
        check_harvest_all_off(cuda_tier_defaults(gb10, ctx, false));
    }

    // 6. Early defaults do not leak any of the 10 settled-only fields.
    check_harvest_all_off(cuda_tier_defaults_early(gb10, false, false, true));

    // 7. format_cuda_tier_precision_switches(d) on non-Muse non-dump GB10 reports all newly enabled precision flags.
    const std::string prec = format_cuda_tier_precision_switches(d_on, empty_env);
    CHECK(prec.find("nvfp4_gpu_group") != std::string::npos);
    CHECK(prec.find("cuda_moe_kquant_tc") != std::string::npos);
    CHECK(prec.find("qsa_pair_nvfp4_f16pv") != std::string::npos);
    CHECK(prec.find("qsa_pair_nvfp4_mxf4qk") != std::string::npos);
    CHECK(prec.find("qsa_pair_q8_f16pv") != std::string::npos);
    CHECK(prec.find("qsa_bscores_f16acc") != std::string::npos);
    CHECK(prec.find("qsa_score_bf16") == std::string::npos);
    CHECK(prec.find("cuda_moe_kquant_tc_ext") == std::string::npos);

    // Explicit env rollbacks suppress the corresponding precision telemetry entries.
    CHECK(format_cuda_tier_precision_switches(d_on, lookup_from({{"STRATA_POLY_NVFP4_GPU_GROUP", "0"}}))
              .find("nvfp4_gpu_group") == std::string::npos);
    CHECK(format_cuda_tier_precision_switches(d_on, lookup_from({{"STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"}}))
              .find("cuda_moe_kquant_tc") == std::string::npos);
    const std::string prec_no_v3 = format_cuda_tier_precision_switches(d_on, lookup_from({{"STRATA_QSA_V3", "0"}}));
    CHECK(prec_no_v3.find("qsa_pair_nvfp4_f16pv") == std::string::npos);
    CHECK(prec_no_v3.find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
    CHECK(prec_no_v3.find("qsa_pair_q8_f16pv") == std::string::npos);
    CHECK(format_cuda_tier_precision_switches(d_on, lookup_from({{"STRATA_QSA_SELECT_V2", "2"}}))
              .find("qsa_bscores_f16acc") == std::string::npos);

    // Non-Muse dump=true drops all 6 newly graduated precision flags from telemetry.
    CudaTierContext ctx_dump = ctx;
    ctx_dump.dump = true;
    const std::string prec_dump = format_cuda_tier_precision_switches(cuda_tier_defaults(gb10, ctx_dump, true), empty_env);
    CHECK(prec_dump.find("nvfp4_gpu_group") == std::string::npos);
    CHECK(prec_dump.find("cuda_moe_kquant_tc") == std::string::npos);
    CHECK(prec_dump.find("qsa_pair_nvfp4_f16pv") == std::string::npos);
    CHECK(prec_dump.find("qsa_pair_nvfp4_mxf4qk") == std::string::npos);
    CHECK(prec_dump.find("qsa_pair_q8_f16pv") == std::string::npos);
    CHECK(prec_dump.find("qsa_bscores_f16acc") == std::string::npos);
}

void test_sm120_96g_ul_wave_cow_ring_graduation() {
    const CudaTierDefaults baseline{};
    CHECK(!baseline.cuda_ul_prefill_drain_decode);
    CHECK(baseline.cuda_ul_prefill_wave_slots == 1);
    CHECK(!baseline.cuda_cow_pinned_ring);

    const CudaHwTopo t96 = make_linux96g_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.free_vram_bytes = 2 * kGiB;

    auto check_all_off = [](const CudaTierDefaults& d) {
        CHECK(!d.cuda_ul_prefill_drain_decode);
        CHECK(d.cuda_ul_prefill_wave_slots == 1);
        CHECK(!d.cuda_cow_pinned_ring);
    };

    // 1. Strictly ON on sm120-96g-linux Qwen4 (!is_muse_glimmer && !dump && autotune=true).
    const CudaTierDefaults d96 = cuda_tier_defaults(t96, ctx_res, /*autotune=*/true);
    CHECK(d96.cuda_ul_prefill_drain_decode);
    CHECK(d96.cuda_ul_prefill_wave_slots == 4);
    CHECK(d96.cuda_cow_pinned_ring);

    // 2. Strictly OFF on Muse-Glimmer, --dump, split, partial, early, and STRATA_CUDA_AUTOTUNE=0.
    {
        CudaTierContext c_muse = ctx_res;
        c_muse.is_muse_glimmer = true;
        check_all_off(cuda_tier_defaults(t96, c_muse, true));

        CudaTierContext c_dump = ctx_res;
        c_dump.dump = true;
        check_all_off(cuda_tier_defaults(t96, c_dump, true));

        CudaTierContext c_split = ctx_res;
        c_split.split = true;
        check_all_off(cuda_tier_defaults(t96, c_split, true));

        check_all_off(cuda_tier_defaults(t96, ctx_part, true));
        check_all_off(cuda_tier_defaults_early(t96, false, false, true));

        const CudaTierDefaults d_off = cuda_tier_defaults(t96, ctx_res, /*autotune=*/false);
        check_all_off(d_off);
        CHECK(defaults_equal(d_off, baseline));
    }

    // 3. Strict zero-extrapolation across ALL other verified & unmeasured tiers (incl. sm121-gb10-128g-uma).
    check_all_off(cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true));
    {
        CudaTierContext c_gb10_muse = ctx_res;
        c_gb10_muse.is_muse_glimmer = true;
        check_all_off(cuda_tier_defaults(make_sm121_gb10_topo(), c_gb10_muse, true));
    }
    check_all_off(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true));
    {
        CudaTierContext c_89_muse = ctx_res;
        c_89_muse.is_muse_glimmer = true;
        check_all_off(cuda_tier_defaults(make_sm89_24g_linux_topo(), c_89_muse, true));
    }
    check_all_off(cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true));
    check_all_off(cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true));
    {
        CudaTierContext c_16w_muse = ctx_res;
        c_16w_muse.is_muse_glimmer = true;
        check_all_off(cuda_tier_defaults(make_sm89_16g_wddm_topo(), c_16w_muse, true));
    }
    check_all_off(cuda_tier_defaults(make_win8g_topo(), ctx_part, true));
    check_all_off(cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, /*low_ram_opt_in=*/true));
    for (auto [maj, min, vram] : std::vector<std::tuple<int, int, uint64_t>>{
             {8, 0, 80 * kGiB}, {9, 0, 80 * kGiB}, {10, 0, 96 * kGiB}}) {
        CudaHwTopo tu = make_linux96g_topo(vram);
        tu.sm_major = maj;
        tu.sm_minor = min;
        check_all_off(cuda_tier_defaults(tu, ctx_res, true));
        check_all_off(cuda_tier_defaults(tu, ctx_part, true));
    }

    // 4. resolve_cuda_cow_pinned_ring_enabled() tri-state precedence matrix.
    for (bool tier_def : {false, true}) {
        for (const char* unset : {static_cast<const char*>(nullptr), "", "   ", "\t\n", "auto", "AUTO",
                                  "2", "invalid", "falsee", "0 1"}) {
            CHECK(resolve_cuda_cow_pinned_ring_enabled(unset, tier_def) == tier_def);
        }
        for (const char* off : {"0", "false", "FALSE", "off", "OFF", "no", "NO", " 0 ", "\t0\n", "\tNO\n"}) {
            CHECK(!resolve_cuda_cow_pinned_ring_enabled(off, tier_def));
        }
        for (const char* on : {"1", "true", "TRUE", "on", "ON", "yes", "YES", " true ", "\t1\n", "\tYES\n"}) {
            CHECK(resolve_cuda_cow_pinned_ring_enabled(on, tier_def));
        }
    }

    // 5. Auto-numbered bit slots, int descriptor lookup, pack/unpack, and snapshot round-trip.
    {
        constexpr size_t kBitDrain =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_ul_prefill_drain_decode);
        constexpr size_t kBitRing =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_cow_pinned_ring);
        static_assert(kBitDrain == 150u && kBitDrain / 64u == 2u && kBitDrain % 64u == 22u,
                      "cuda_ul_prefill_drain_decode must live at words[2] bit 22 (logical bit 150)");
        static_assert(kBitRing == 151u && kBitRing / 64u == 2u && kBitRing % 64u == 23u,
                      "cuda_cow_pinned_ring must live at words[2] bit 23 (logical bit 151)");
        CudaTierDefaults d_only{};
        d_only.cuda_ul_prefill_drain_decode = true;
        d_only.cuda_ul_prefill_wave_slots = 4;
        d_only.cuda_cow_pinned_ring = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == ((uint64_t(1) << 22) | (uint64_t(1) << 23)));
        CudaTierDefaults unpacked{};
        cuda_detail::detail::unpack_cuda_tier_flag_words(words, unpacked);
        CHECK(unpacked.cuda_ul_prefill_drain_decode && unpacked.cuda_cow_pinned_ring && unpacked.nvfp4_fast);
        CHECK(count_active_cuda_tier_features(d_only) == 3);

        set_active_cuda_tier_defaults(d96);
        CHECK(cuda_tier_int_slot("cuda_ul_prefill_wave_slots") >= 0);
        CHECK(STRATA_CUDA_TIER_INT("cuda_ul_prefill_wave_slots", 1) == 4);
        CHECK(STRATA_CUDA_TIER_BOOL("cuda_ul_prefill_drain_decode"));
        CHECK(STRATA_CUDA_TIER_BOOL("cuda_cow_pinned_ring"));
        const CudaTierDefaults snap = active_cuda_tier_defaults();
        CHECK(snap.cuda_ul_prefill_drain_decode && snap.cuda_ul_prefill_wave_slots == 4 && snap.cuda_cow_pinned_ring);
        CHECK(defaults_equal(snap, d96));
        reset_active_cuda_tier_defaults();
        check_all_off(active_cuda_tier_defaults());
        CHECK(STRATA_CUDA_TIER_INT("cuda_ul_prefill_wave_slots", 1) == 1);
    }

    // 6. ScopedEnv override precedence for STRATA_POLY_CUDA_COW_PINNED_RING and PrefillSliceConfig::from_env().
    {
        ScopedEnv g_ring("STRATA_POLY_CUDA_COW_PINNED_RING");
        ScopedEnv g_mix("STRATA_POLY_MIXED_BATCH");
        ScopedEnv g_gap("STRATA_POLY_PREFILL_DECODE_GAP_MS");
        ScopedEnv g_cap("STRATA_POLY_BATCH_DECODE_CAP_MS");
        test_set_env("STRATA_POLY_CUDA_COW_PINNED_RING", nullptr);
        test_set_env("STRATA_POLY_MIXED_BATCH", nullptr);
        test_set_env("STRATA_POLY_PREFILL_DECODE_GAP_MS", nullptr);
        test_set_env("STRATA_POLY_BATCH_DECODE_CAP_MS", nullptr);

        // sm120-96g-linux active snapshot: default ON (wave=4, cow_ring=true).
        set_active_cuda_tier_defaults(d96);
        CHECK(resolve_cuda_cow_pinned_ring_enabled(
            strata::poly::env::env_str("STRATA_POLY_CUDA_COW_PINNED_RING"),
            active_cuda_tier_defaults().cuda_cow_pinned_ring));
        test_set_env("STRATA_POLY_CUDA_COW_PINNED_RING", "0");
        CHECK(!resolve_cuda_cow_pinned_ring_enabled(
            strata::poly::env::env_str("STRATA_POLY_CUDA_COW_PINNED_RING"),
            active_cuda_tier_defaults().cuda_cow_pinned_ring));
        test_set_env("STRATA_POLY_CUDA_COW_PINNED_RING", nullptr);

#if TEST_CUDA_POLICY_ACTIVE
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(cfg.ul_drain.enabled);
            CHECK(cfg.ul_drain.wave_max_slots == 4);
            const PrefillSliceController ctl(cfg);
            CHECK(ctl.ul_drain_enabled());
            CHECK(ul_wave_enabled(ctl.ul_drain_config(), 4));
            CHECK(!ctl.should_drain_before_ul_prefill(true, /*all_cached=*/false, 262144, 262144, false, false));
            CHECK(!ctl.ul_drain_active_between(/*all_cached=*/false, 262144, 200000, 350.0, false, false));
            CHECK(!should_arm_ul_wave_stage(ctl.ul_drain_config(), 4, 0, 0.0, true, false,
                                             /*all_cached=*/false, false, false, false, false, false, false,
                                             false, false, 0, 4, 262144, false));
        }

        // Explicit MIXED_BATCH=1 overrides to disabled & wave_max_slots=1.
        test_set_env("STRATA_POLY_MIXED_BATCH", "1");
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(!cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 1);
            CHECK(!PrefillSliceController(cfg).ul_drain_enabled());
        }
        test_set_env("STRATA_POLY_MIXED_BATCH", nullptr);

        // Explicit PREFILL_DECODE_GAP_MS="0" is treated as off (ul_drain stays ON); >0 overrides to disabled & wave_max_slots=1.
        test_set_env("STRATA_POLY_PREFILL_DECODE_GAP_MS", "0");
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 4);
            CHECK(PrefillSliceController(cfg).ul_drain_enabled());
        }
        test_set_env("STRATA_POLY_PREFILL_DECODE_GAP_MS", "200");
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(!cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 1);
            CHECK(!PrefillSliceController(cfg).ul_drain_enabled());
        }
        test_set_env("STRATA_POLY_PREFILL_DECODE_GAP_MS", nullptr);

        // Explicit BATCH_DECODE_CAP_MS (even "0") overrides to disabled & wave_max_slots=1.
        test_set_env("STRATA_POLY_BATCH_DECODE_CAP_MS", "0");
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(!cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 1);
            CHECK(!PrefillSliceController(cfg).ul_drain_enabled());
        }
        test_set_env("STRATA_POLY_BATCH_DECODE_CAP_MS", "25");
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(!cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 1);
            CHECK(!PrefillSliceController(cfg).ul_drain_enabled());
        }
        test_set_env("STRATA_POLY_BATCH_DECODE_CAP_MS", nullptr);
#endif

        // Non-sm120 tier (sm121-gb10-128g-uma) & baseline / AUTOTUNE=0: default OFF; explicit ring=1 forces ON.
        set_active_cuda_tier_defaults(cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true));
        CHECK(!resolve_cuda_cow_pinned_ring_enabled(
            strata::poly::env::env_str("STRATA_POLY_CUDA_COW_PINNED_RING"),
            active_cuda_tier_defaults().cuda_cow_pinned_ring));
        test_set_env("STRATA_POLY_CUDA_COW_PINNED_RING", "1");
        CHECK(resolve_cuda_cow_pinned_ring_enabled(
            strata::poly::env::env_str("STRATA_POLY_CUDA_COW_PINNED_RING"),
            active_cuda_tier_defaults().cuda_cow_pinned_ring));
        test_set_env("STRATA_POLY_CUDA_COW_PINNED_RING", nullptr);
#if TEST_CUDA_POLICY_ACTIVE
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(!cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 1);
        }
#endif
        reset_active_cuda_tier_defaults();
#if TEST_CUDA_POLICY_ACTIVE
        {
            const PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
            CHECK(!cfg.ul_drain.enabled && cfg.ul_drain.wave_max_slots == 1);
        }
#endif
    }
}

void test_sm120_96g_compact_idx_save_graduation() {
    const CudaHwTopo t96 = make_linux96g_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;

    // 1. Positive activation strictly on sm120-96g-linux settled & early (!is_muse_glimmer && !dump && autotune).
    CHECK(cuda_tier_defaults(t96, ctx_res, /*autotune=*/true).cuda_compact_idx_save);
    {
        // Remains enabled regardless of batch and kv_block_cache (compact_idx_slot() handles idx_pool_fp16 / BasinKV).
        CudaTierContext ctx_hk = ctx_res;
        ctx_hk.batch = 8;
        ctx_hk.kv_block_cache = true;
        CHECK(cuda_tier_defaults(t96, ctx_hk, true).cuda_compact_idx_save);
    }
    CHECK(cuda_tier_defaults_early(t96, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
                                   /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false,
                                   /*is_muse_glimmer=*/false, /*kv_nvfp4=*/false, /*dump=*/false)
              .cuda_compact_idx_save);
    CHECK(cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, false, -1, -1,
                                   /*batch=*/8, /*kv_block_cache=*/true)
              .cuda_compact_idx_save);

    // 2. Gating negatives on sm120-96g-linux: Muse, --dump, split, partial, AUTOTUNE=0.
    {
        CudaTierContext c_muse = ctx_res;
        c_muse.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(t96, c_muse, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, /*is_muse_glimmer=*/true)
                   .cuda_compact_idx_save);

        CudaTierContext c_dump = ctx_res;
        c_dump.dump = true;
        CHECK(!cuda_tier_defaults(t96, c_dump, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t96, false, false, true, true, false, false, false, /*dump=*/true)
                   .cuda_compact_idx_save);

        CudaTierContext c_split = ctx_res;
        c_split.split = true;
        CHECK(!cuda_tier_defaults(t96, c_split, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t96, /*split=*/true, false, true).cuda_compact_idx_save);

        CudaTierContext c_part = ctx_res;
        c_part.all_cached = false;
        CHECK(!cuda_tier_defaults(t96, c_part, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t96, false, /*partial_cache_expected=*/true, true).cuda_compact_idx_save);

        CHECK(!cuda_tier_defaults(t96, ctx_res, /*autotune=*/false).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t96, false, false, /*autotune=*/false).cuda_compact_idx_save);
    }

    // 3. Zero extrapolation to unverified / other tiers.
    {
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 2 * kGiB;

        const CudaHwTopo t_gb10 = make_sm121_gb10_topo();
        CHECK(!cuda_tier_defaults(t_gb10, ctx_res, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t_gb10, false, false, true).cuda_compact_idx_save);

        const CudaHwTopo t_89 = make_sm89_24g_linux_topo();
        CHECK(!cuda_tier_defaults(t_89, ctx_res, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults(t_89, ctx_part, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t_89, false, false, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t_89, false, true, true).cuda_compact_idx_save);

        const CudaHwTopo t_89_16w = make_sm89_16g_wddm_topo();
        CHECK(!cuda_tier_defaults(t_89_16w, ctx_part, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t_89_16w, false, true, true).cuda_compact_idx_save);

        const CudaHwTopo t_w8_32 = make_win8g_topo();
        CHECK(!cuda_tier_defaults(t_w8_32, ctx_part, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t_w8_32, false, true, true).cuda_compact_idx_save);

        const CudaHwTopo t_w8_16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!cuda_tier_defaults(t_w8_16, ctx_part, true, /*low_ram_opt_in=*/true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t_w8_16, false, true, true, true, /*low_ram_opt_in=*/true)
                   .cuda_compact_idx_save);

        CudaHwTopo t90 = make_linux96g_topo(80 * kGiB);
        t90.sm_major = 9;
        t90.sm_minor = 0;
        CHECK(!cuda_tier_defaults(t90, ctx_res, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t90, false, false, true).cuda_compact_idx_save);

        CudaHwTopo t100 = make_linux96g_topo(80 * kGiB);
        t100.sm_major = 10;
        t100.sm_minor = 0;
        CHECK(!cuda_tier_defaults(t100, ctx_res, true).cuda_compact_idx_save);
        CHECK(!cuda_tier_defaults_early(t100, false, false, true).cuda_compact_idx_save);
    }

    // 4. Tri-state word-bool parser matrix (resolve_cuda_compact_idx_save_enabled).
    {
        for (const char* on_tok : {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON", "  true\t", "\n1\r\n"}) {
            CHECK(resolve_cuda_compact_idx_save_enabled(on_tok, false));
            CHECK(resolve_cuda_compact_idx_save_enabled(on_tok, true));
        }
        for (const char* off_tok : {"0", "false", "FALSE", "False", "no", "NO", "off", "OFF", " 0 ", "\toff\n"}) {
            CHECK(!resolve_cuda_compact_idx_save_enabled(off_tok, false));
            CHECK(!resolve_cuda_compact_idx_save_enabled(off_tok, true));
        }
        for (const char* def_tok :
             {static_cast<const char*>(nullptr), "", "   ", "\t\n", "auto", "AUTO", "maybe", "2", "10", "truee"}) {
            CHECK(!resolve_cuda_compact_idx_save_enabled(def_tok, false));
            CHECK(resolve_cuda_compact_idx_save_enabled(def_tok, true));
        }
    }

    // 5. Bit-slot word-2 bit 24 (logical bit 152), pack/unpack round-trip, and reset_active_cuda_tier_defaults().
    {
        constexpr size_t kBit =
            static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_compact_idx_save);
        static_assert(kBit == 152u && kBit / 64u == 2u && kBit % 64u == 24u,
                      "cuda_compact_idx_save must auto-number to word 2 bit 24 (logical bit 152)");
        CudaTierDefaults d_only{};
        d_only.cuda_compact_idx_save = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 24));
        CudaTierDefaults unp{};
        cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
        CHECK(defaults_equal(unp, d_only));
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().cuda_compact_idx_save);
        CHECK(defaults_equal(active_cuda_tier_defaults(), d_only));
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().cuda_compact_idx_save);
    }
}

void test_sm121_gb10_muse_cascade_wave_align() {
    auto empty_env = [](const char*) noexcept -> const char* { return nullptr; };
    const CudaHwTopo gb10 = make_sm121_gb10_topo();
    CudaTierContext ctx_muse{};
    ctx_muse.all_cached = true;
    ctx_muse.free_vram_bytes = 64 * kGiB;
    ctx_muse.is_muse_glimmer = true;
    ctx_muse.kv_nvfp4 = false;
    ctx_muse.dump = false;

    // 1. Positive activation strictly on sm121-gb10-128g-uma Muse-Glimmer (!kv_nvfp4 && !dump, autotune=true),
    //    with zero precision-list change (exact FP32 split-K scheduling only).
    {
        const CudaTierDefaults d_on = cuda_tier_defaults(gb10, ctx_muse, true);
        CHECK(d_on.muse_cascade_wave_align);
        CHECK(d_on.muse_cascade_attn);
        CHECK(format_cuda_tier_precision_switches(d_on, empty_env) == "nvfp4_prefill");
    }

    // 2. Negative checks on GB10: --kv nvfp4, --dump, Qwen4, AUTOTUNE=0, early defaults, split, partial.
    {
        CudaTierContext ctx_nv4 = ctx_muse;
        ctx_nv4.kv_nvfp4 = true;
        const CudaTierDefaults d_nv4 = cuda_tier_defaults(gb10, ctx_nv4, true);
        CHECK(!d_nv4.muse_cascade_wave_align);
        CHECK(format_cuda_tier_precision_switches(d_nv4, empty_env) == "nvfp4_prefill");

        CudaTierContext ctx_dump = ctx_muse;
        ctx_dump.dump = true;
        CHECK(!cuda_tier_defaults(gb10, ctx_dump, true).muse_cascade_wave_align);

        CudaTierContext ctx_q4 = ctx_muse;
        ctx_q4.is_muse_glimmer = false;
        CHECK(!cuda_tier_defaults(gb10, ctx_q4, true).muse_cascade_wave_align);

        CHECK(!cuda_tier_defaults(gb10, ctx_muse, /*autotune=*/false).muse_cascade_wave_align);

        const CudaTierDefaults de_muse = cuda_tier_defaults_early(
            gb10, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
            /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/true,
            /*kv_nvfp4=*/false, /*dump=*/false);
        const CudaTierDefaults de_q4 = cuda_tier_defaults_early(
            gb10, /*split=*/false, /*partial_cache_expected=*/false, /*autotune=*/true,
            /*allow_early_mtp_q8=*/true, /*low_ram_opt_in=*/false, /*is_muse_glimmer=*/false,
            /*kv_nvfp4=*/false, /*dump=*/false);
        CHECK(!de_muse.muse_cascade_wave_align);
        CHECK(!de_q4.muse_cascade_wave_align);

        CudaTierContext ctx_split = ctx_muse;
        ctx_split.split = true;
        CHECK(!cuda_tier_defaults(gb10, ctx_split, true).muse_cascade_wave_align);

        CudaTierContext ctx_part = ctx_muse;
        ctx_part.all_cached = false;
        CHECK(!cuda_tier_defaults(gb10, ctx_part, true).muse_cascade_wave_align);
    }

    // 3. Zero extrapolation across all non-GB10 tiers and baseline.
    {
        CudaTierContext ctx_q4 = ctx_muse;
        ctx_q4.is_muse_glimmer = false;
        CudaTierContext ctx_part = ctx_muse;
        ctx_part.all_cached = false;
        CudaTierContext ctx_part_q4 = ctx_part;
        ctx_part_q4.is_muse_glimmer = false;

        const CudaHwTopo t96 = make_linux96g_topo();
        const CudaHwTopo t89_24 = make_sm89_24g_linux_topo();
        const CudaHwTopo t89_16 = make_sm89_16g_wddm_topo();
        const CudaHwTopo t120_8 = make_win8g_topo();
        const CudaHwTopo t120_8_16g = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CudaHwTopo t90 = make_linux96g_topo(80 * kGiB);
        t90.sm_major = 9;
        t90.sm_minor = 0;

        const CudaTierDefaults non_gb10[] = {
            CudaTierDefaults{},
            cuda_tier_defaults(t96, ctx_muse, true),
            cuda_tier_defaults(t96, ctx_q4, true),
            cuda_tier_defaults(t89_24, ctx_muse, true),
            cuda_tier_defaults(t89_24, ctx_q4, true),
            cuda_tier_defaults(t89_24, ctx_part, true),
            cuda_tier_defaults(t89_24, ctx_part_q4, true),
            cuda_tier_defaults(t89_16, ctx_muse, true),
            cuda_tier_defaults(t89_16, ctx_part, true),
            cuda_tier_defaults(t89_16, ctx_part_q4, true),
            cuda_tier_defaults(t120_8, ctx_part, true),
            cuda_tier_defaults(t120_8, ctx_part_q4, true),
            cuda_tier_defaults(t120_8_16g, ctx_part_q4, true, /*low_ram_opt_in=*/true),
            cuda_tier_defaults(t90, ctx_muse, true),
        };
        for (const auto& d : non_gb10) {
            CHECK(!d.muse_cascade_wave_align);
        }
    }

    // 4. Bit-slot round-trip & schema-free STRATA_CUDA_TIER_BOOL query.
    {
        reset_active_cuda_tier_defaults();
        CHECK(!STRATA_CUDA_TIER_BOOL("muse_cascade_wave_align"));
        CudaTierDefaults d_only{};
        d_only.muse_cascade_wave_align = true;
        set_active_cuda_tier_defaults(d_only);
        CHECK(active_cuda_tier_defaults().muse_cascade_wave_align);
        CHECK(STRATA_CUDA_TIER_BOOL("muse_cascade_wave_align"));
        CHECK(format_cuda_tier_precision_switches(d_only, empty_env).empty());
        reset_active_cuda_tier_defaults();
        CHECK(!active_cuda_tier_defaults().muse_cascade_wave_align);
        CHECK(!STRATA_CUDA_TIER_BOOL("muse_cascade_wave_align"));
    }
}

void test_sm89_24g_hk_slab_and_opt_prefill_gating() {
    const CudaHwTopo t89 = make_sm89_24g_linux_topo();
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.batch = 4;
    ctx_res.kv_block_cache = true;
    CudaTierContext ctx_part = ctx_res;
    ctx_part.all_cached = false;

    // Bit positions 159 (word 2 bit 31) and 160 (word 2 bit 32) round-trip cleanly.
    {
        constexpr size_t kSlabBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_batch_hk_slab_pool);
        constexpr size_t kOptBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::cuda_hk_opt_prefill);
        static_assert(kSlabBit == 159u && kSlabBit / 64u == 2u && kSlabBit % 64u == 31u,
                      "cuda_batch_hk_slab_pool must live at word 2 bit 31 (logical bit 159)");
        static_assert(kOptBit == 160u && kOptBit / 64u == 2u && kOptBit % 64u == 32u,
                      "cuda_hk_opt_prefill must live at word 2 bit 32 (logical bit 160)");
        CudaTierDefaults d_only{};
        d_only.cuda_batch_hk_slab_pool = true;
        d_only.cuda_hk_opt_prefill = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == ((uint64_t(1) << 31) | (uint64_t(1) << 32)));
        CudaTierDefaults unp{};
        cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
        CHECK(defaults_equal(unp, d_only));
    }

    // Active strictly on sm89-24g-linux-resident and sm89-24g-linux-partial (!dump && !muse && kv_block_cache && batch > 0).
    const CudaTierDefaults d89_res = cuda_tier_defaults(t89, ctx_res, true);
    const CudaTierDefaults d89_part = cuda_tier_defaults(t89, ctx_part, true);
    CHECK(d89_res.cuda_batch_hk_slab_pool && d89_res.cuda_hk_opt_prefill);
    CHECK(d89_part.cuda_batch_hk_slab_pool && d89_part.cuda_hk_opt_prefill);
    CHECK(!d89_res.cuda_batch_hk_flat_prefill && !d89_part.cuda_batch_hk_flat_prefill);
    CHECK(!d89_res.cuda_hk_regslab_ple_mlock && !d89_part.cuda_hk_regslab_ple_mlock);

    // Early defaults match settled defaults so make_cuda_hk_chunk_ops() enables HkSlabPool at load time.
    const CudaTierDefaults e89_res =
        cuda_tier_defaults_early(t89, false, false, true, true, false, false, false, false, -1, -1, 4, true);
    const CudaTierDefaults e89_part =
        cuda_tier_defaults_early(t89, false, true, true, true, false, false, false, false, -1, -1, 4, true);
    CHECK(e89_res.cuda_batch_hk_slab_pool && e89_res.cuda_hk_opt_prefill);
    CHECK(e89_part.cuda_batch_hk_slab_pool && e89_part.cuda_hk_opt_prefill);

    // Negatives: dump, muse, batch=0, !kv_block_cache, split, AUTOTUNE=0.
    CudaTierContext ctx_dump = ctx_part;
    ctx_dump.dump = true;
    CHECK(!cuda_tier_defaults(t89, ctx_dump, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_dump, true).cuda_hk_opt_prefill);
    CHECK(!cuda_tier_defaults(t89, ctx_res, false).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_res, false).cuda_hk_opt_prefill);
    CHECK(!cuda_tier_defaults(t89, ctx_part, false).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_part, false).cuda_hk_opt_prefill);
    CudaTierContext ctx_muse = ctx_part;
    ctx_muse.is_muse_glimmer = true;
    CHECK(!cuda_tier_defaults(t89, ctx_muse, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_muse, true).cuda_hk_opt_prefill);
    CudaTierContext ctx_b0 = ctx_res;
    ctx_b0.batch = 0;
    CHECK(!cuda_tier_defaults(t89, ctx_b0, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_b0, true).cuda_hk_opt_prefill);
    CudaTierContext ctx_nokv = ctx_res;
    ctx_nokv.kv_block_cache = false;
    CHECK(!cuda_tier_defaults(t89, ctx_nokv, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_nokv, true).cuda_hk_opt_prefill);
    CudaTierContext ctx_split = ctx_res;
    ctx_split.split = true;
    CHECK(!cuda_tier_defaults(t89, ctx_split, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(t89, ctx_split, true).cuda_hk_opt_prefill);

    // Cross-tier isolation: strictly OFF on sm120-96g, sm89-16g-wddm-32g, sm120-8g-wddm-32g, sm121-gb10-128g-uma.
    CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).cuda_hk_opt_prefill);
    CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).cuda_hk_opt_prefill);
    CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(make_win8g_topo(), ctx_part, true).cuda_hk_opt_prefill);
    CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_batch_hk_slab_pool);
    CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).cuda_hk_opt_prefill);
}

void test_max_vram_sim_32g_partial_cache_p0a() {
    // Synthetic 96 GiB RTX PRO 6000 Blackwell Linux topology with Qwen4 UD-Q4_K_XL (~24.4 GiB weights).
    CudaHwTopo topo96{};
    topo96.sm_major = 12;
    topo96.sm_minor = 0;
    topo96.sm_count = 188;
    topo96.total_vram_bytes = 96 * kGiB;
    topo96.host_ram_bytes = 128 * kGiB;
    topo96.is_windows = false;
    topo96.is_wddm = false;
    topo96.device_name = "NVIDIA RTX PRO 6000 Blackwell";

    const uint64_t qwen4_udq4_weights = 24985 * kMiB;  // ~24.4 GiB
    const uint64_t raw_early_free = 90 * kGiB;
    CHECK(!estimate_partial_cache_expected(topo96, qwen4_udq4_weights, raw_early_free, 0));
    const auto d_uncapped = cuda_tier_defaults_early(topo96, false, /*partial_cache_expected=*/false, true);
    CHECK(d_uncapped.default_prompt_batch == 8192);
    CHECK(d_uncapped.vmm_big_pool);

    // Clamped to --max-vram-mib 31000 (768 MiB CUDA overhead + 768 MiB reserve = 29464 MiB effective cap).
    const uint64_t raw_cap = 31000 * kMiB;
    const uint64_t early_cap = effective_max_vram_budget_bytes(raw_cap, 768 * kMiB, /*is_cuda=*/true);
    CHECK(early_cap == 29464 * kMiB);
    CudaHwTopo eff_topo = topo96;
    eff_topo.total_vram_bytes = std::min(topo96.total_vram_bytes, raw_cap);
    const uint64_t clamped_early_free = std::min(raw_early_free, early_cap);
    CHECK(estimate_partial_cache_expected(eff_topo, qwen4_udq4_weights, clamped_early_free, 0));
    const auto d_capped = cuda_tier_defaults_early(topo96, false, /*partial_cache_expected=*/true, true);
    CHECK(d_capped.default_prompt_batch == 0);
    CHECK(!d_capped.vmm_big_pool);

    // Explicit --vram-reserve-mib 2048 under --max-vram-mib 31000 must NOT be double-subtracted:
    // early_cap = 31000 - 768 - 2048 = 28184 MiB; passing reserve_bytes = 0 leaves headroom = 31000/6 = 5166 MiB
    // so budget = 23018 MiB (22500 MiB fits -> partial=false), whereas double-subtracting 2048 MiB would drop
    // budget to 20970 MiB and falsely return partial=true.
    const uint64_t early_cap_2048 = effective_max_vram_budget_bytes(raw_cap, 2048 * kMiB, /*is_cuda=*/true);
    CHECK(early_cap_2048 == 28184 * kMiB);
    const uint64_t borderline_weights = 22500 * kMiB;
    CHECK(!estimate_partial_cache_expected(eff_topo, borderline_weights, early_cap_2048, /*vram_reserve_bytes=*/0u));
    CHECK(estimate_partial_cache_expected(eff_topo, borderline_weights, early_cap_2048, /*vram_reserve_bytes=*/2048 * kMiB));
}

}  // namespace

void test_sm89_24g_df2_screen_slice_gating() {
    // Bit position 161 (word 2 bit 33) pack/unpack round-trip.
    {
        constexpr size_t kSliceBit = static_cast<size_t>(cuda_detail::detail::CudaTierFlagBit::df2_screen_slice);
        static_assert(kSliceBit == 161u && kSliceBit / 64u == 2u && kSliceBit % 64u == 33u,
                      "df2_screen_slice must live at word 2 bit 33 (logical bit 161)");
        CudaTierDefaults d_only{};
        d_only.df2_screen_slice = true;
        const auto words = cuda_detail::detail::pack_cuda_tier_flag_words(d_only);
        CHECK(words[0] == (uint64_t(1) << 11));
        CHECK(words[1] == 0u);
        CHECK(words[2] == (uint64_t(1) << 33));
        CudaTierDefaults unp{};
        cuda_detail::detail::unpack_cuda_tier_flag_words(words, unp);
        CHECK(defaults_equal(unp, d_only));
    }

    CudaHwTopo t114 = make_sm89_24g_linux_topo();
    t114.sm_count = 114;
    t114.device_name = "NVIDIA GeForce RTX 4090 D";
    const CudaHwTopo t128 = make_sm89_24g_linux_topo();  // sm_count = 128

    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 4 * kGiB;

    // Positive (settled only): sm89-24g-linux-resident mp==114 solo (batch=0 and batch=1).
    // Early defaults stay fail-closed (false) until all_cached settles, avoiding early partial-cache false negatives.
    for (int b : {0, 1}) {
        CudaTierContext c = ctx_res;
        c.batch = b;
        const CudaTierDefaults ds = cuda_tier_defaults(t114, c, true);
        CHECK(ds.draft_screen && ds.df2_screen_slice);
        const CudaTierDefaults de = cuda_tier_defaults_early(
            t114, false, /*partial_cache_expected=*/false, true, true, false, false, false, false, -1, -1, b);
        CHECK(!de.draft_screen && !de.df2_screen_slice);
    }

    // Negative: mp==128 stays OFF (both settled and early).
    {
        const CudaTierDefaults ds = cuda_tier_defaults(t128, ctx_res, true);
        CHECK(!ds.draft_screen && !ds.df2_screen_slice);
        const CudaTierDefaults de = cuda_tier_defaults_early(
            t128, false, /*partial_cache_expected=*/false, true, true, false, false, false, false, -1, -1, 0);
        CHECK(!de.draft_screen && !de.df2_screen_slice);
    }

    // Negative: batch >= 2 stays OFF (both settled and early).
    for (int b : {2, 4}) {
        CudaTierContext c = ctx_res;
        c.batch = b;
        const CudaTierDefaults ds = cuda_tier_defaults(t114, c, true);
        CHECK(!ds.draft_screen && !ds.df2_screen_slice);
        const CudaTierDefaults de = cuda_tier_defaults_early(
            t114, false, /*partial_cache_expected=*/false, true, true, false, false, false, false, -1, -1, b);
        CHECK(!de.draft_screen && !de.df2_screen_slice);
    }

    // Negative: dump=true stays OFF (both settled and early).
    {
        CudaTierContext c = ctx_res;
        c.dump = true;
        const CudaTierDefaults ds = cuda_tier_defaults(t114, c, true);
        CHECK(!ds.draft_screen && !ds.df2_screen_slice);
        const CudaTierDefaults de = cuda_tier_defaults_early(
            t114, false, /*partial_cache_expected=*/false, true, true, false, false, false, /*dump=*/true);
        CHECK(!de.draft_screen && !de.df2_screen_slice);
    }

    // Muse keeps draft_screen=true and df2_screen_slice=false (mp==114 and mp==128, settled and early).
    for (const CudaHwTopo& t : {t114, t128}) {
        CudaTierContext c = ctx_res;
        c.is_muse_glimmer = true;
        const CudaTierDefaults ds = cuda_tier_defaults(t, c, true);
        CHECK(ds.draft_screen && !ds.df2_screen_slice);
        const CudaTierDefaults de = cuda_tier_defaults_early(
            t, false, /*partial_cache_expected=*/false, true, true, false, /*is_muse_glimmer=*/true);
        CHECK(de.draft_screen && !de.df2_screen_slice);
    }

    // Partial cache keeps both OFF (both settled and early).
    {
        CudaTierContext c = ctx_res;
        c.all_cached = false;
        const CudaTierDefaults ds = cuda_tier_defaults(t114, c, true);
        CHECK(!ds.draft_screen && !ds.df2_screen_slice);
        const CudaTierDefaults de = cuda_tier_defaults_early(
            t114, false, /*partial_cache_expected=*/true, true);
        CHECK(!de.draft_screen && !de.df2_screen_slice);
    }

    // Split, Windows, WSL2, sm_120, sm_121, sm89-16g-wddm, and AUTOTUNE=0 stay OFF.
    {
        CudaTierContext c_split = ctx_res;
        c_split.split = true;
        CHECK(!cuda_tier_defaults(t114, c_split, true).draft_screen);
        CHECK(!cuda_tier_defaults(t114, c_split, true).df2_screen_slice);
        CHECK(!cuda_tier_defaults_early(t114, true, false, true).df2_screen_slice);

        CudaHwTopo t_win = t114;
        t_win.is_windows = true;
        t_win.is_wddm = true;
        CHECK(!cuda_tier_defaults(t_win, ctx_res, true).draft_screen);
        CHECK(!cuda_tier_defaults(t_win, ctx_res, true).df2_screen_slice);
        CHECK(!cuda_tier_defaults_early(t_win, false, false, true).df2_screen_slice);

        CudaHwTopo t_wsl = t114;
        t_wsl.is_wddm = true;
        CHECK(!cuda_tier_defaults(t_wsl, ctx_res, true).draft_screen);
        CHECK(!cuda_tier_defaults(t_wsl, ctx_res, true).df2_screen_slice);
        CHECK(!cuda_tier_defaults_early(t_wsl, false, false, true).df2_screen_slice);

        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).df2_screen_slice);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).df2_screen_slice);
        CudaTierContext c_part = ctx_res;
        c_part.all_cached = false;
        CHECK(!cuda_tier_defaults(make_win8g_topo(), c_part, true).df2_screen_slice);
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), c_part, true, true).df2_screen_slice);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), c_part, true).df2_screen_slice);
        CudaTierContext c_m16 = ctx_res;
        c_m16.is_muse_glimmer = true;
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), c_m16, true).df2_screen_slice);

        const CudaTierDefaults d_off = cuda_tier_defaults(t114, ctx_res, false);
        CHECK(!d_off.draft_screen && !d_off.df2_screen_slice);
        const CudaTierDefaults de_off = cuda_tier_defaults_early(t114, false, false, false);
        CHECK(!de_off.draft_screen && !de_off.df2_screen_slice);
    }
}

int main() {
    test_flag_table_auto_bits_and_multiword();  // runs first to verify virgin startup ActiveCudaTierStore state
    test_cuda_tier_query_bridge();
    test_parse_cuda_autotune_env();
    test_parse_cuda_win8g_low_ram_env();
    test_parse_optional_bool_str();
    test_tier_whitelist_matrix();
    test_estimate_partial_cache_expected();
    test_active_defaults_roundtrip();
    test_static_exclusions_and_policy_wiring();  // runs before threads spawn so fork() child tests stay single-threaded
    test_format_cuda_tier_precision_switches();
    test_multi_owner_tier_stack();
    test_log_cuda_hw_topo_diagnostics();
    test_muse_glimmer_sm120_96g_tier_graduation();
    test_muse_glimmer_sm89_24g_tier_graduation();
    test_muse_glimmer_sm89_16g_wddm_tier_graduation();
    test_muse_glimmer_sm121_gb10_tier_graduation();
    test_resolve_cuda_prompt_batch();
    test_resolve_cuda_default_dcut_min_slope();
    test_sm120_solo_decode_policy();
    test_sm89_partial_reserve_and_batch_gdn_ro();
    test_cuda_bell_fast_policy();
    test_sm89_nvfp4_solo_pb_ladder_and_draft_tolerance();
    test_sm120_batch_hk_seg_graduation();
    test_sm120_batch_hostkv_idx_pool_fp16();
    test_sm120_96g_moe_nvfp4_graduation();
    test_sm89_wide_mmvq_cg_smemx_graduation();
    test_sm89_q8_ldsm_pipe_graduation();
    test_sm89_gr_up_mbarrier_overlap_graduation();
    test_sm89_fuse_and_qwen4_lazy_preload_graduation();
    // Track P2B: q8_ws_tma_layer_scratch strictly scoped to sm120-8g-wddm-32g (!dump, !is_muse_glimmer, autotune).
    {
        CudaTierContext ctx_part{};
        ctx_part.all_cached = false;
        ctx_part.free_vram_bytes = 2 * kGiB;
        CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 16 * kGiB;

        const CudaHwTopo w8_32 = make_win8g_topo();
        const CudaTierDefaults d_w8 = cuda_tier_defaults(w8_32, ctx_part, true);
        CHECK(d_w8.q8_ws_tma_layer_scratch && !d_w8.q8_ws_tma_bk128);
        CHECK(!cuda_tier_defaults(w8_32, ctx_part, false).q8_ws_tma_layer_scratch);
        CHECK(!cuda_tier_defaults_early(w8_32, false, true, true).q8_ws_tma_layer_scratch);

        // Zero extrapolation to EVERY other tier:
        CHECK(!cuda_tier_defaults(make_win8g_topo(8 * kGiB, 16 * kGiB), ctx_part, true, true).q8_ws_tma_layer_scratch);
        CHECK(!cuda_tier_defaults(make_linux96g_topo(), ctx_res, true).q8_ws_tma_layer_scratch);
        CHECK(!cuda_tier_defaults(make_sm121_gb10_topo(), ctx_res, true).q8_ws_tma_layer_scratch);
        CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_res, true).q8_ws_tma_layer_scratch);
        CHECK(!cuda_tier_defaults(make_sm89_24g_linux_topo(), ctx_part, true).q8_ws_tma_layer_scratch);
        CHECK(!cuda_tier_defaults(make_sm89_16g_wddm_topo(), ctx_part, true).q8_ws_tma_layer_scratch);
    }
    test_sm120_8g_f32_small_tf32_graduation();
    test_sm89_16g_q8_ldsm_pipe64_graduation();
    test_sm120_96g_qsa_pair_nvfp4_mxf4qk_graduation();
    test_sm120_96g_qsa_score_bf16_graduation();
    test_sm89_16g_bf16_r_and_f32_tf32_graduation();
    test_sm89_24g_partial_harvest_graduation();
    test_sm120_8g_w4_qsa_harvest_graduation();
    test_sm120_hk_regslab_ple_mlock_graduation();
    test_sm120_8g_moe_kquant_tc_ext_graduation();
    test_wide_mmvq_type_supported();
    test_cuda_uma_effective_free_bytes();
    test_overrides_and_probe_safety();
    test_active_defaults_seqlock_stress();
    test_cuda_agg_async_return_min_tokens_field();
    test_sm120_8g_auto_ple_direct_min_mib();
    test_sm120_8g_moe_iq2_tc_graduation();
    test_sm89_24g_partial_dn_strip_graduation();
    test_sm120_8g_qsa_pair_q8_f16pv_and_l2_cap();
    test_sm89_24g_partial_hybrid_cold_graduation();
    test_sm89_16g_wddm_batch_mtp_auto_graduation();
    test_sm89_24g_resident_moe_tiled_batch_graduation();
    test_sm89_24g_resident_step_rmax256_graduation();
    test_sm121_gb10_blackwell_harvest();
    test_sm120_96g_ul_wave_cow_ring_graduation();
    test_sm120_96g_compact_idx_save_graduation();
    test_sm121_gb10_muse_cascade_wave_align();
    test_sm89_24g_hk_slab_and_opt_prefill_gating();
    test_max_vram_sim_32g_partial_cache_p0a();
    test_sm89_24g_df2_screen_slice_gating();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_cuda_hw_topo_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_cuda_hw_topo_test: PASS\n");
    return 0;
}
