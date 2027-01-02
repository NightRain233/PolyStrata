// metal/poly_tests/hw_topo_test.cpp - Unit tests for IOKit Metal physical topology probe,
// closed-form occupancy scaling equations, STRATA_METAL_AUTOTUNE, and STRATA_METAL_TEST_GPU_CORES.
#include "batch_tree16_a10.hpp"
#include "bco_in_pass_mark.hpp"
#include "dense_a10.hpp"
#include "dense_a10_b32.hpp"
#include "dense_a10_b64.hpp"
#include "dense_a10_1pass.hpp"
#include "dflash2_a10_test.hpp"
#include "dflash2_poly.hpp"
#include "df2_attn_cow_pack2.hpp"
#include "df2_batch_a10.hpp"
#include "draft_head_screen.hpp"
#include "gdn_a10.hpp"
#include "gdn_a10_fused.hpp"
#include "gdn_mpp_v2.hpp"
#include "gdn_step_adjoint.hpp"
#include "gpu_topk.hpp"
#include "gr_a10.hpp"
#include "gr_a10_b32.hpp"
#include "gr_mpp_i8.hpp"
#include "guesses.hpp"
#include "hw_topo.hpp"
#include "moe_a10.hpp"
#include "moe_a10_b64.hpp"
#include "moe_mpp_a10.hpp"
#include "qsa_a10.hpp"
#include "qsa_a10_nvfp4_mpp.hpp"
#include "qsa_a10_q8_mpp.hpp"
#include "qsa_score_r256.hpp"
#include "qsa_tree_shared_pfx.hpp"
#include "quantized.hpp"
#include "qwen4_kernels.hpp"
#include "repack.hpp"
#include "solo_tree16_leviathan.hpp"
#include "strata/gpu/metal.hpp"
#include "tree_leviathan.hpp"
#include "wide_cap.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

using namespace strata::poly::metal_detail;

static_assert(noexcept(hw_topo()), "hw_topo() must be noexcept");
static_assert(noexcept(metal_autotune_enabled()), "metal_autotune_enabled() must be noexcept");
static_assert(noexcept(metal_force_m3_enabled()), "metal_force_m3_enabled() must be noexcept");
static_assert(noexcept(set_metal_force_m3_override_for_test(-1)), "set_metal_force_m3_override_for_test() must be noexcept");
static_assert(noexcept(metal_m3_broad_opt_enabled()), "metal_m3_broad_opt_enabled() must be noexcept");
static_assert(noexcept(set_metal_m3_broad_opt_override_for_test(-1)),
              "set_metal_m3_broad_opt_override_for_test() must be noexcept");
static_assert(noexcept(metal_prefill_fuse_enabled()), "metal_prefill_fuse_enabled() must be noexcept");
static_assert(noexcept(metal_serve_warmup_enabled()), "metal_serve_warmup_enabled() must be noexcept");
static_assert(noexcept(metal_tier_defaults(hw_topo(), true)), "metal_tier_defaults() must be noexcept");
static_assert(noexcept(metal_tier_defaults(hw_topo(), true, true)), "metal_tier_defaults(topo, at, broad) must be noexcept");
static_assert(noexcept(metal_tier_defaults(hw_topo(), true, false, true)),
              "metal_tier_defaults(topo, at, broad, is_muse_glimmer) must be noexcept");
static_assert(noexcept(metal_tier_defaults_now()), "metal_tier_defaults_now() must be noexcept");
static_assert(noexcept(metal_muse_glimmer_active()), "metal_muse_glimmer_active() must be noexcept");
static_assert(noexcept(set_metal_muse_glimmer_override_for_test(-1)),
              "set_metal_muse_glimmer_override_for_test() must be noexcept");
static_assert(noexcept(metal_bco_warm_resume_enabled_for_env(nullptr)),
              "metal_bco_warm_resume_enabled_for_env() must be noexcept");
static_assert(noexcept(metal_bco_cold_prefix_split_enabled_for_env(nullptr, MetalTierDefaults{})),
              "metal_bco_cold_prefix_split_enabled_for_env() must be noexcept");
static_assert(noexcept(metal_bco_cold_prefix_split_enabled_now(nullptr)),
              "metal_bco_cold_prefix_split_enabled_now() must be noexcept");
static_assert(noexcept(metal_tier_profile_name(hw_topo(), true)), "metal_tier_profile_name() must be noexcept");
static_assert(noexcept(metal_tier_profile_name(hw_topo(), true, true)),
              "metal_tier_profile_name(topo, at, broad) must be noexcept");
static_assert(noexcept(metal_batch_df2_enabled()), "metal_batch_df2_enabled() must be noexcept");
static_assert(noexcept(metal_draft_screen_tier_default()), "metal_draft_screen_tier_default() must be noexcept");
static_assert(noexcept(metal_batch_prefill_chunk_burst()), "metal_batch_prefill_chunk_burst() must be noexcept");
static_assert(noexcept(metal_ul_prefill_drain_decode_enabled()),
              "metal_ul_prefill_drain_decode_enabled() must be noexcept");
static_assert(noexcept(metal_ul_prefill_wave_slots()),
              "metal_ul_prefill_wave_slots() must be noexcept");
static_assert(noexcept(metal_uma_active_kv_reclaim_enabled()),
              "metal_uma_active_kv_reclaim_enabled() must be noexcept");
static_assert(noexcept(metal_uma_active_kv_reclaim_enabled_for_ram(uint64_t(0))),
              "metal_uma_active_kv_reclaim_enabled_for_ram() must be noexcept");
static_assert(noexcept(metal_linear_guess_slope_defaults(std::declval<double&>(), std::declval<double&>())),
              "metal_linear_guess_slope_defaults() must be noexcept");
static_assert(noexcept(metal_qsa_decode_v4_enabled()),
              "metal_qsa_decode_v4_enabled() must be noexcept");
static_assert(noexcept(a10_serial_fuse_flag_qsa_min_rows()),
              "a10_serial_fuse_flag_qsa_min_rows() must be noexcept");
static_assert(noexcept(strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled()),
              "metal_qsa_a10_solo_nvfp4_v4_enabled() must be noexcept");
static_assert(noexcept(metal_verify_cb_should_submit(true, 1, 40, 16)),
              "metal_verify_cb_should_submit() must be noexcept");
static_assert(noexcept(metal_verify_cb_chunk_enabled()),
              "metal_verify_cb_chunk_enabled() must be noexcept");
static_assert(noexcept(strata::poly::metal_gdn_lazy_commit_enabled()),
              "metal_gdn_lazy_commit_enabled() must be noexcept");
static_assert(noexcept(strata::poly::metal_max_win_graphs()),
              "metal_max_win_graphs() must be noexcept");
static_assert(noexcept(strata::poly::metal_max_win_graphs(false)),
              "metal_max_win_graphs(bool) must be noexcept");
static_assert(noexcept(strata::poly::metal_batch_mini_tree_greedy_enabled()),
              "metal_batch_mini_tree_greedy_enabled() must be noexcept");
static_assert(noexcept(strata::poly::metal_batch_tree16_max_n_act()),
              "metal_batch_tree16_max_n_act() must be noexcept");
static_assert(noexcept(strata::poly::metal_batch_tree16_xlane_max_m()),
              "metal_batch_tree16_xlane_max_m() must be noexcept");
static_assert(noexcept(is_apple10_ultra_96g_tier(hw_topo(), uint64_t(0))),
              "is_apple10_ultra_96g_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple10_ultra_192g_tier(hw_topo())),
              "is_apple10_ultra_192g_tier() must be noexcept");
static_assert(noexcept(is_apple10_ultra_192g_tier(hw_topo(), uint64_t(0))),
              "is_apple10_ultra_192g_tier(topo, ram) must be noexcept");
static_assert(noexcept(metal_large_prompt_batch_scratch_enabled()),
              "metal_large_prompt_batch_scratch_enabled() must be noexcept");
static_assert(noexcept(metal_large_prompt_batch_scratch_enabled(hw_topo(), true, false)),
              "metal_large_prompt_batch_scratch_enabled(topo, at, fm3) must be noexcept");
static_assert(noexcept(metal_large_prompt_batch_scratch_enabled(hw_topo(), true, false, true)),
              "metal_large_prompt_batch_scratch_enabled(topo, at, fm3, is_muse) must be noexcept");
static_assert(noexcept(metal_a10_direct_i8_prefill_enabled_for(hw_topo(), true, false)),
              "metal_a10_direct_i8_prefill_enabled_for(topo, at, fm3) must be noexcept");
static_assert(noexcept(metal_a10_direct_i8_prefill_enabled_for(hw_topo(), true, false, true)),
              "metal_a10_direct_i8_prefill_enabled_for(topo, at, fm3, is_muse) must be noexcept");
static_assert(noexcept(strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(hw_topo(), true, false)),
              "metal_gr_prefill_a10_ultra_fuse_enabled_for(topo, at, fm3) must be noexcept");
static_assert(noexcept(strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(hw_topo(), true, false, true)),
              "metal_gr_prefill_a10_ultra_fuse_enabled_for(topo, at, fm3, is_muse) must be noexcept");
static_assert(noexcept(topo_default_prompt_batch(hw_topo())), "topo_default_prompt_batch() must be noexcept");
static_assert(noexcept(topo_default_prompt_batch(hw_topo(), true)),
              "topo_default_prompt_batch(topo, is_muse) must be noexcept");
static_assert(noexcept(moe_mpp_a10_max_ent_cap(4)), "moe_mpp_a10_max_ent_cap() must be noexcept");
static_assert(noexcept(moe_mpp_a10_resolve_chunk_rows(4, 256, 8, 2048, 512, 16384, false, true)),
              "moe_mpp_a10_resolve_chunk_rows() must be noexcept");
static_assert(noexcept(is_apple10_gen17(hw_topo())), "is_apple10_gen17() must be noexcept");
static_assert(noexcept(is_apple9_gen(hw_topo())), "is_apple9_gen() must be noexcept");
static_assert(noexcept(is_apple7_8_gen(hw_topo())), "is_apple7_8_gen() must be noexcept");
static_assert(noexcept(is_apple7_8_base_tier(hw_topo())), "is_apple7_8_base_tier() must be noexcept");
static_assert(noexcept(is_apple7_8_stream_base_tier(hw_topo())), "is_apple7_8_stream_base_tier() must be noexcept");
static_assert(noexcept(is_apple7_8_stream_base_tier(hw_topo(), uint64_t(0))),
              "is_apple7_8_stream_base_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_metal3_broad_eligible(hw_topo())), "is_metal3_broad_eligible() must be noexcept");
static_assert(noexcept(is_metal3_broad_highram_tier(hw_topo())), "is_metal3_broad_highram_tier() must be noexcept");
static_assert(noexcept(is_metal3_broad_highram_tier(hw_topo(), uint64_t(0))),
              "is_metal3_broad_highram_tier(topo, ram) must be noexcept");
static_assert(noexcept(metal_m3_system_opt_enabled_for(hw_topo(), true, true)),
              "metal_m3_system_opt_enabled_for() must be noexcept");
static_assert(noexcept(metal_m3_system_opt_enabled()), "metal_m3_system_opt_enabled() must be noexcept");
static_assert(noexcept(metal_kv_cold_interleave_policy(-1, true, hw_topo(), true)),
              "metal_kv_cold_interleave_policy() must be noexcept");
static_assert(noexcept(metal_disk_kv_direct_mount_policy(-1, true, hw_topo(), false)),
              "metal_disk_kv_direct_mount_policy() must be noexcept");
static_assert(noexcept(is_apple9_base_tier(hw_topo())), "is_apple9_base_tier() must be noexcept");
static_assert(noexcept(is_apple9_stream_base_tier(hw_topo())), "is_apple9_stream_base_tier() must be noexcept");
static_assert(noexcept(is_apple9_stream_base_tier(hw_topo(), uint64_t(0))), "is_apple9_stream_base_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple10_stream_base_tier(hw_topo())), "is_apple10_stream_base_tier() must be noexcept");
static_assert(noexcept(is_apple10_stream_base_tier(hw_topo(), uint64_t(0))), "is_apple10_stream_base_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple10_highram_base_tier(hw_topo())), "is_apple10_highram_base_tier() must be noexcept");
static_assert(noexcept(is_apple10_highram_base_tier(hw_topo(), uint64_t(0))), "is_apple10_highram_base_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple10_m5_16g_tier(hw_topo())), "is_apple10_m5_16g_tier() must be noexcept");
static_assert(noexcept(is_apple10_m5_16g_tier(hw_topo(), uint64_t(0))), "is_apple10_m5_16g_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple10_pro_64g_tier(hw_topo())), "is_apple10_pro_64g_tier() must be noexcept");
static_assert(noexcept(is_apple10_verified_tier(hw_topo())), "is_apple10_verified_tier() must be noexcept");
static_assert(noexcept(is_apple10_ultra_96g_tier(hw_topo())), "is_apple10_ultra_96g_tier() must be noexcept");
static_assert(noexcept(is_apple9_m4_tier(hw_topo())), "is_apple9_m4_tier() must be noexcept");
static_assert(noexcept(is_apple9_m4_tier(hw_topo(), uint64_t(0))), "is_apple9_m4_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple9_m3_24g_tier(hw_topo())), "is_apple9_m3_24g_tier() must be noexcept");
static_assert(noexcept(is_apple9_m3_24g_tier(hw_topo(), uint64_t(0))), "is_apple9_m3_24g_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple9_verified_tier(hw_topo())), "is_apple9_verified_tier() must be noexcept");
static_assert(noexcept(is_apple9_verified_tier(hw_topo(), uint64_t(0))), "is_apple9_verified_tier(topo, ram) must be noexcept");
static_assert(noexcept(classify_metal_ram_band(uint64_t(0))), "classify_metal_ram_band() must be noexcept");
static_assert(classify_metal_ram_band(0) == MetalRamBand::kUnknown, "classify_metal_ram_band(0) must be constexpr kUnknown");
static_assert(classify_metal_ram_band(uint64_t(24) << 30) == MetalRamBand::kBand24G,
              "classify_metal_ram_band(24 GiB) must be constexpr kBand24G");
static_assert(noexcept(is_verified_metal_16g_memory_tier(hw_topo())),
              "is_verified_metal_16g_memory_tier() must be noexcept");
static_assert(noexcept(is_verified_metal_16g_memory_tier(hw_topo(), uint64_t(0))),
              "is_verified_metal_16g_memory_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_verified_metal_24g_memory_tier(hw_topo())),
              "is_verified_metal_24g_memory_tier() must be noexcept");
static_assert(noexcept(is_verified_metal_24g_memory_tier(hw_topo(), uint64_t(0))),
              "is_verified_metal_24g_memory_tier(topo, ram) must be noexcept");
static_assert(noexcept(metal_m5_decode_enabled()), "metal_m5_decode_enabled() must be noexcept");
static_assert(noexcept(set_m5_decode_for_test(-1)), "set_m5_decode_for_test() must be noexcept");
static_assert(noexcept(metal_iq3_mma_enabled()), "metal_iq3_mma_enabled() must be noexcept");
static_assert(noexcept(set_iq3_mma_for_test(-1)), "set_iq3_mma_for_test() must be noexcept");
static_assert(noexcept(metal_q8_ks4_enabled()), "metal_q8_ks4_enabled() must be noexcept");
static_assert(noexcept(metal_q8_decode_v2_enabled()), "metal_q8_decode_v2_enabled() must be noexcept");
static_assert(noexcept(metal_q568_k1_mode()), "metal_q568_k1_mode() must be noexcept");
static_assert(noexcept(metal_dedup_max_count()), "metal_dedup_max_count() must be noexcept");
static_assert(noexcept(metal_gemm_auto_tile_active()), "metal_gemm_auto_tile_active() must be noexcept");
static_assert(noexcept(metal_gemm_splitk_active()), "metal_gemm_splitk_active() must be noexcept");
static_assert(noexcept(strata::poly::metal_prefill_gr_f16_enabled()),
              "metal_prefill_gr_f16_enabled() must be noexcept");
static_assert(noexcept(strata::poly::q4_metal_qsa_score_v3_stream_enabled()),
              "q4_metal_qsa_score_v3_stream_enabled() must be noexcept");
static_assert(noexcept(dense_a10_q4k_n16_pick_mul_many_kid(hw_topo(), true, 4, 6656, 8704, 12)),
              "dense_a10_q4k_n16_pick_mul_many_kid() must be noexcept");
static_assert(noexcept(dense_a10_q4k_n16_pick_gu_swiglu_kid(hw_topo(), true, 6656, 19968, 32)),
              "dense_a10_q4k_n16_pick_gu_swiglu_kid() must be noexcept");
static_assert(noexcept(dense_a10_q4k_n16_prefer_w4_fused_ffn(64, true)),
              "dense_a10_q4k_n16_prefer_w4_fused_ffn() must be noexcept");
static_assert(noexcept(dense_a10_q4k_n16_prefer_split_ffn(64)),
              "dense_a10_q4k_n16_prefer_split_ffn() must be noexcept");
static_assert(dense_a10_q4k_n16_prefer_w4_fused_ffn(64, true) &&
              !dense_a10_q4k_n16_prefer_w4_fused_ffn(64, false) &&
              !dense_a10_q4k_n16_prefer_w4_fused_ffn(16, true) &&
              !dense_a10_q4k_n16_prefer_w4_fused_ffn(65, true),
              "dense_a10_q4k_n16_prefer_w4_fused_ffn() must be constexpr");
static_assert(dense_a10_q4k_n16_prefer_split_ffn(64) &&
              !dense_a10_q4k_n16_prefer_split_ffn(48),
              "dense_a10_q4k_n16_prefer_split_ffn() must be constexpr");
static_assert(noexcept(strata::poly::metal_gdn_a10_fused_enabled()),
              "metal_gdn_a10_fused_enabled() must be noexcept");
static_assert(noexcept(strata::poly::metal_gdn_a10_fused_set_override(-1)),
              "metal_gdn_a10_fused_set_override() must be noexcept");
static_assert(noexcept(metal_m3_ops_opt_policy(nullptr, true, true, hw_topo())),
              "metal_m3_ops_opt_policy() must be noexcept");
static_assert(noexcept(df2_head_slice_2seg_flag_on()), "df2_head_slice_2seg_flag_on() must be noexcept");
static_assert(noexcept(df2_head_slice_2seg_enabled()), "df2_head_slice_2seg_enabled() must be noexcept");
static_assert(noexcept(df2_head_slice_2seg_set_override(-1)), "df2_head_slice_2seg_set_override() must be noexcept");
static_assert(noexcept(df2_screen_slice_flag_on()), "df2_screen_slice_flag_on() must be noexcept");
static_assert(noexcept(df2_screen_slice_enabled()), "df2_screen_slice_enabled() must be noexcept");
static_assert(noexcept(df2_screen_slice_set_override(-1)), "df2_screen_slice_set_override() must be noexcept");
static_assert(noexcept(metal_m3_ops_opt_policy(nullptr, true, true, hw_topo(), true)),
              "metal_m3_ops_opt_policy(5-arg) must be noexcept");
static_assert(noexcept(df2_gemm_q4_r16_enabled_for(hw_topo(), -1, true, true, true, 16, 6656, true)),
              "df2_gemm_q4_r16_enabled_for() must be noexcept");
static_assert(noexcept(metal_lowbit_mma256_enabled()),
              "metal_lowbit_mma256_enabled() must be noexcept");
static_assert(noexcept(strata::poly::metal_moe_n16_v2_flag_on()),
              "metal_moe_n16_v2_flag_on() must be noexcept");
static_assert(noexcept(strata::poly::metal_moe_n16_v2_enabled()),
              "metal_moe_n16_v2_enabled() must be noexcept");
static_assert(noexcept(strata::poly::metal_moe_n16_v2_set_override(-1)),
              "metal_moe_n16_v2_set_override() must be noexcept");
static_assert(noexcept(strata::poly::metal_q6n8_smallm_enabled()),
              "metal_q6n8_smallm_enabled() must be noexcept");
static_assert(noexcept(q6n8_smallm_flag_on()),
              "q6n8_smallm_flag_on() must be noexcept");
static_assert(noexcept(strata::poly::metal_q6n8_smallm_set_override(-1)),
              "metal_q6n8_smallm_set_override() must be noexcept");
static_assert(noexcept(strata::poly::resolve_metal_muse_batch_df2_caps(
                  -1, strata::poly::MuseBatchDf2EnvSpec{}, false, 0, 0, false)),
              "resolve_metal_muse_batch_df2_caps() must be noexcept");
static_assert(noexcept(strata::poly::metal_muse_batch_df2_resolved_max_c()),
              "metal_muse_batch_df2_resolved_max_c() must be noexcept");
static_assert(noexcept(strata::poly::metal_muse_batch_df2_resolved_max_r()),
              "metal_muse_batch_df2_resolved_max_r() must be noexcept");

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL hw_topo_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

struct ScopedBroadOptOverride {
    explicit ScopedBroadOptOverride(int mode) noexcept {
        set_metal_m3_broad_opt_override_for_test(mode);
    }
    ~ScopedBroadOptOverride() {
        set_metal_m3_broad_opt_override_for_test(-1);
    }
    ScopedBroadOptOverride(const ScopedBroadOptOverride&) = delete;
    ScopedBroadOptOverride& operator=(const ScopedBroadOptOverride&) = delete;
};

void test_live_iokit_probe() {
    const MetalHwTopo& t = hw_topo();
    std::printf("hw_topo live: name='%s' cores=%d from_iokit=%d mgpus=%d gps=%d gen=%d var=%c ram=%.1fGiB apple10=%d sme=%d\n",
                t.device_name.c_str(), t.gpu_cores, int(t.from_iokit), t.num_mgpus, t.num_gps, t.gpu_gen,
                t.gpu_var ? t.gpu_var : '?', double(t.host_ram_bytes) / double(uint64_t(1) << 30),
                int(t.is_apple10), int(t.has_sme));
    CHECK(t.gpu_cores > 0);
    CHECK(t.host_ram_bytes > 0);
#if defined(__APPLE__)
    const char* ov = std::getenv("STRATA_METAL_TEST_GPU_CORES");
    if (!ov || !*ov) {
        CHECK(t.from_iokit);
        CHECK(t.num_mgpus >= 1);
        CHECK(t.gpu_gen > 0);
        CHECK(t.gpu_var != '\0');
    }
#endif
}

void test_closed_form_equations() {
    // 8c (M4), 10c (M5 Base), 16c/20c (Pro), 32c/40c (M4 Max), 64c/80c (M5 Ultra)
    struct Row {
        int cores;
        uint64_t nr4_min;
        uint32_t mma_nt2;
        uint32_t mma_nt1;
        uint32_t fast_mulr2;
        uint64_t gemm_tgs;
    };
    const Row table[] = {
        { 8,  2048,  2048, 2048,    0,  16},
        {10,  2048,  2048, 2048,    0,  20},
        {16,  2048,  2048, 2048,    0,  32},
        {20,  2560,  2560, 2048,    0,  40},
        {32,  4096,  4096, 2048, 1024,  64},
        {40,  5120,  5120, 2560, 1280,  80},
        {64,  8192,  8192, 4096, 2048, 128},
        {80, 10240, 10240, 5120, 2560, 160},
    };
    for (const Row& r : table) {
        CHECK(topo_nr4_min(r.cores) == r.nr4_min);
        CHECK(topo_mma256_nt2_min_no(r.cores) == r.mma_nt2);
        CHECK(topo_mma256_nt1_min_no(r.cores) == r.mma_nt1);
        CHECK(topo_fast_mulr2_min_no(r.cores) == r.fast_mulr2);
        CHECK(topo_gemm_min_tgs(r.cores) == r.gemm_tgs);
    }

    // Edge cases: non-positive cores
    CHECK(topo_nr4_min(0) == 2048);
    CHECK(topo_nr4_min(-4) == 2048);
    CHECK(topo_mma256_nt2_min_no(0) == 2048);
    CHECK(topo_mma256_nt1_min_no(0) == 2048);
    CHECK(topo_fast_mulr2_min_no(0) == 0);
    CHECK(topo_fast_mulr2_min_no(31) == 0);
    CHECK(topo_gemm_min_tgs(0) == 16);
}

void test_autotune_env_and_precedence() {
    CHECK(parse_metal_autotune_env(nullptr));
    CHECK(parse_metal_autotune_env(""));
    for (const char* t : {"1", "on", "ON", "true", "TRUE", "yes", "YES", "auto", "AUTO", "refresh", "REFRESH"}) {
        CHECK(parse_metal_autotune_env(t));
    }
    for (const char* f : {"0", "off", "OFF", "false", "FALSE", "no", "NO"}) {
        CHECK(!parse_metal_autotune_env(f));
    }
    for (const char* bad : {"2", "-1", "maybe", "always", " 1"}) {
        bool threw = false;
        try {
            (void) parse_metal_autotune_env(bad);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_AUTOTUNE") != std::string::npos;
        }
        CHECK(threw);
    }

    // parse_optional_bool_env tri-state semantics
    unsetenv("STRATA_TEST_OPTIONAL_BOOL_PROBE");
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == -1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == -1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "1", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "True", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "0", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 0);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "off", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 0);
    unsetenv("STRATA_TEST_OPTIONAL_BOOL_PROBE");

    // In-process override precedence: autotune=0 disables auto-promotion, autotune=1 enables it.
    const bool prev_opt = strata::gpu::metal::optimize();
    strata::gpu::metal::set_optimize(true);

    set_metal_autotune_override_for_test(0);
    CHECK(!metal_autotune_enabled());
    if (parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE") < 0) {
        CHECK(!metal_prefill_fuse_enabled());
    }
    set_metal_autotune_override_for_test(1);
    CHECK(metal_autotune_enabled());
    if (parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE") < 0) {
        CHECK(metal_prefill_fuse_enabled());
    }

    // Topology override switches Apple9 vs Apple10 behavior dynamically and resets cleanly.
    const MetalHwTopo orig = hw_topo();
    MetalHwTopo fake_a10 = orig;
    fake_a10.gpu_cores = 64;
    fake_a10.gpu_gen = 17;
    fake_a10.is_apple10 = true;
    fake_a10.is_apple11 = false;
    fake_a10.from_iokit = false;
    set_hw_topo_override_for_test(&fake_a10);
    CHECK(hw_topo().gpu_cores == 64);
    CHECK(hw_topo().is_apple10);
    CHECK(is_apple10());
    if (parse_optional_bool_env("STRATA_METAL_MULR16") < 0) {
        set_metal_autotune_override_for_test(1);
        CHECK(metal_mulr16_mode() == 1);
        set_metal_autotune_override_for_test(0);
        CHECK(metal_mulr16_mode() == 0);
    }

    MetalHwTopo fake_a9 = orig;
    fake_a9.gpu_cores = 8;
    fake_a9.gpu_gen = 16;
    fake_a9.is_apple10 = false;
    fake_a9.is_apple11 = false;
    set_hw_topo_override_for_test(&fake_a9);
    CHECK(hw_topo().gpu_cores == 8);
    CHECK(!hw_topo().is_apple10);
    CHECK(!is_apple10());
    if (parse_optional_bool_env("STRATA_METAL_MULR16") < 0) {
        set_metal_autotune_override_for_test(1);
        CHECK(metal_mulr16_mode() == 0);
    }

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
    CHECK(hw_topo().is_apple10 == orig.is_apple10);
}

void test_full_mac_matrix() {
    // Cover M1-M5 x Base/Pro/Max/Ultra x 8 GB-512 GB across closed-form thresholds,
    // sealed metal_dedup_max_count(), and STRATA_METAL_AUTOTUNE=0 rollback.
    struct MacProfile {
        const char* label;
        int cores;
        uint64_t ram_gib;
        int gpu_gen;
        bool is_apple10;
        uint64_t nr4_min;
        uint32_t mma_nt2;
        uint32_t mma_nt1;
        uint32_t fast_mulr2;
        uint64_t gemm_tgs;
        int dedup_autotune_on;
        int dedup_autotune_off;
    };
    const MacProfile profiles[] = {
        {"7c M1 Air 8GB",      7,   8, 13, false,  2048,  2048, 2048,    0,  16,  64,  64},
        {"10c M5 Base 16GB",  10,  16, 17,  true,  2048,  2048, 2048,    0,  20,  64,  64},
        {"16c M4 Pro 24GB",   16,  24, 16, false,  2048,  2048, 2048,    0,  32, 256,  64},
        {"32c M1 Max 64GB",   32,  64, 13, false,  4096,  4096, 2048, 1024,  64,  64,  64},
        {"40c M3 Max 128GB",  40, 128, 15, false,  5120,  5120, 2560, 1280,  80, 256,  64},
        {"64c M5 Ultra 256GB",64, 256, 17,  true,  8192,  8192, 4096, 2048, 128, 256,  64},
        {"80c M3 Ultra 512GB",80, 512, 15, false, 10240, 10240, 5120, 2560, 160, 256,  64},
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    strata::gpu::metal::set_optimize(true);
    const bool dedup_unset = (parse_optional_bool_env("STRATA_METAL_DEDUP_256") < 0);
    const bool mulr16_unset = (parse_optional_bool_env("STRATA_METAL_MULR16") < 0);

    for (const MacProfile& p : profiles) {
        MetalHwTopo fake = orig;
        fake.device_name = p.label;
        fake.gpu_cores = p.cores;
        fake.host_ram_bytes = p.ram_gib << 30;
        fake.gpu_gen = p.gpu_gen;
        fake.is_apple10 = p.is_apple10;
        fake.is_apple11 = false;
        fake.from_iokit = false;
        set_hw_topo_override_for_test(&fake);

        CHECK(hw_topo().gpu_cores == p.cores);
        CHECK(hw_topo().host_ram_bytes == (p.ram_gib << 30));
        CHECK(hw_topo().is_apple10 == p.is_apple10);
        CHECK(topo_nr4_min(p.cores) == p.nr4_min);
        CHECK(topo_mma256_nt2_min_no(p.cores) == p.mma_nt2);
        CHECK(topo_mma256_nt1_min_no(p.cores) == p.mma_nt1);
        CHECK(topo_fast_mulr2_min_no(p.cores) == p.fast_mulr2);
        CHECK(topo_gemm_min_tgs(p.cores) == p.gemm_tgs);

        set_metal_autotune_override_for_test(1);
        CHECK(auto_moe_mpp(fake, true) == p.is_apple10);
        CHECK(!auto_moe_mpp(fake, false));
        if (dedup_unset) CHECK(metal_dedup_max_count() == p.dedup_autotune_on);
        if (mulr16_unset) CHECK(metal_mulr16_mode() == (p.is_apple10 ? 1 : 0));

        set_metal_autotune_override_for_test(0);
        CHECK(!auto_moe_mpp(fake, true));
        if (dedup_unset) CHECK(metal_dedup_max_count() == p.dedup_autotune_off);
        if (mulr16_unset) CHECK(metal_mulr16_mode() == 0);
    }

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
    CHECK(hw_topo().host_ram_bytes == orig.host_ram_bytes);
}

void test_gpu_cores_env_parsing() {
    CHECK(parse_test_gpu_cores_env(nullptr) == 0);
    CHECK(parse_test_gpu_cores_env("") == 0);
    CHECK(parse_test_gpu_cores_env("1") == 1);
    CHECK(parse_test_gpu_cores_env("8") == 8);
    CHECK(parse_test_gpu_cores_env("64") == 64);
    CHECK(parse_test_gpu_cores_env("512") == 512);
    CHECK(parse_test_gpu_cores_env("1024") == 512);  // clamped to 512

    for (const char* bad : {"0", "-1", "-64", "+8", " 8", "abc", "64x", "99999999999999999999999999"}) {
        bool threw = false;
        try {
            (void) parse_test_gpu_cores_env(bad);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_TEST_GPU_CORES") != std::string::npos;
        }
        CHECK(threw);
    }

    // metal_autotune_validate_env() must reject invalid STRATA_METAL_TEST_GPU_CORES and STRATA_METAL_AUTOTUNE
    const char* prev_at = std::getenv("STRATA_METAL_AUTOTUNE");
    const std::string saved_at = prev_at ? prev_at : "";
    const bool had_at = prev_at != nullptr;
    const char* prev_gc = std::getenv("STRATA_METAL_TEST_GPU_CORES");
    const std::string saved_gc = prev_gc ? prev_gc : "";
    const bool had_gc = prev_gc != nullptr;

    setenv("STRATA_METAL_AUTOTUNE", "bogus_val", 1);
    bool threw_at = false;
    try {
        metal_autotune_validate_env();
    } catch (const std::runtime_error& e) {
        threw_at = std::string(e.what()).find("STRATA_METAL_AUTOTUNE") != std::string::npos;
    }
    CHECK(threw_at);
    unsetenv("STRATA_METAL_AUTOTUNE");

    setenv("STRATA_METAL_TEST_GPU_CORES", "0", 1);
    bool threw_gc = false;
    try {
        metal_autotune_validate_env();
    } catch (const std::runtime_error& e) {
        threw_gc = std::string(e.what()).find("STRATA_METAL_TEST_GPU_CORES") != std::string::npos;
    }
    CHECK(threw_gc);

    if (had_at) setenv("STRATA_METAL_AUTOTUNE", saved_at.c_str(), 1);
    else unsetenv("STRATA_METAL_AUTOTUNE");
    if (had_gc) setenv("STRATA_METAL_TEST_GPU_CORES", saved_gc.c_str(), 1);
    else unsetenv("STRATA_METAL_TEST_GPU_CORES");
}

void test_topo_default_prompt_batch() {
    auto make_topo = [](bool is_apple10, bool is_apple11, int gen, uint64_t ram_gib, int cores = 0) {
        MetalHwTopo t{};
        t.is_apple10 = is_apple10;
        t.is_apple11 = is_apple11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    // M1-M4 (non-apple10): always 1024 regardless of RAM or cores
    for (uint64_t gib : {8ULL, 16ULL, 24ULL, 32ULL, 48ULL, 64ULL, 128ULL, 256ULL, 512ULL}) {
        CHECK(topo_default_prompt_batch(make_topo(false, false, 16, gib, 64)) == 1024);
    }
    // Apple10 gen17 < 64 GiB (e.g. M5 16G): stay at 1024
    for (uint64_t gib : {0ULL, 16ULL, 24ULL, 32ULL, 48ULL, 63ULL}) {
        CHECK(topo_default_prompt_batch(make_topo(true, false, 17, gib, 8)) == 1024);
        CHECK(topo_default_prompt_batch(make_topo(true, false, 17, gib, 64)) == 1024);
    }
    // Apple10 gen17 Pro/Max (< 48c) >= 64 GiB: stay at 4096 even at >= 192 GiB
    for (int cores : {0, 16, 20, 40, 47}) {
        for (uint64_t gib : {64ULL, 96ULL, 128ULL, 192ULL, 256ULL, 512ULL}) {
            CHECK(topo_default_prompt_batch(make_topo(true, false, 17, gib, cores)) == 4096);
        }
    }
    // Apple10 Ultra (>= 48c) 64..191 GiB: unmeasured band stays byte-identical at 4096
    for (int cores : {48, 64, 80}) {
        for (uint64_t gib : {64ULL, 96ULL, 128ULL, 191ULL}) {
            CHECK(topo_default_prompt_batch(make_topo(true, false, 17, gib, cores)) == 4096);
        }
        // Exact boundary: 192 GiB - 1 stays 4096
        MetalHwTopo just_under_192 = make_topo(true, false, 17, 192, cores);
        just_under_192.host_ram_bytes = (uint64_t(192) << 30) - 1;
        CHECK(!is_apple10_ultra_192g_tier(just_under_192));
        CHECK(topo_default_prompt_batch(just_under_192) == 4096);

        // Verified >= 192 GiB Ultra band (256 GiB M5 Ultra): promotes non-Muse to 16384; Muse stays 4096
        for (uint64_t gib : {192ULL, 256ULL, 512ULL}) {
            const MetalHwTopo u = make_topo(true, false, 17, gib, cores);
            CHECK(is_apple10_ultra_192g_tier(u));
            CHECK(topo_default_prompt_batch(u) == 16384);
            CHECK(topo_default_prompt_batch(u, /*is_muse_glimmer=*/false) == 16384);
            CHECK(topo_default_prompt_batch(u, /*is_muse_glimmer=*/true) == 4096);
        }
    }
    // Apple11 (is_apple11 or gen >= 18) strictly stays at 1024 even >= 192 GiB / 64c
    for (uint64_t gib : {64ULL, 128ULL, 256ULL}) {
        CHECK(topo_default_prompt_batch(make_topo(true, true, 18, gib, 64)) == 1024);
        CHECK(topo_default_prompt_batch(make_topo(true, false, 18, gib, 64)) == 1024);
        CHECK(topo_default_prompt_batch(make_topo(true, true, 17, gib, 64)) == 1024);
    }
    // Exact boundary: 64 GiB - 1 stays 1024
    MetalHwTopo just_under{};
    just_under.is_apple10 = true;
    just_under.gpu_gen = 17;
    just_under.gpu_cores = 64;
    just_under.host_ram_bytes = (uint64_t(64) << 30) - 1;
    CHECK(topo_default_prompt_batch(just_under) == 1024);
}

void test_large_prompt_batch_scratch_whitelist() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr size_t k64M = size_t(64) << 20;
    constexpr size_t k256M = size_t(256) << 20;
    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            set_hw_topo_override_for_test(nullptr);
            set_metal_autotune_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_muse_glimmer_override_for_test(-1);
        }
    } guard;

    auto make = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    const MetalHwTopo non_192g[] = {
        make(true,  false, 17,  8,  16 * kGiB),           // m5 16G
        make(true,  false, 17, 20,  64 * kGiB),           // pro 64G
        make(true,  false, 17, 40, 256 * kGiB),           // max 256G (< 48c)
        make(true,  false, 17, 64,  96 * kGiB),           // ultra 96G
        make(true,  false, 17, 64, 128 * kGiB),           // ultra 128G
        make(true,  false, 17, 64, 192 * kGiB - 1),       // ultra 192G - 1 B
        make(false, false, 16, 64, 256 * kGiB),           // apple9 256G
        make(true,  true,  18, 64, 256 * kGiB),           // apple11 256G
    };
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    for (const MetalHwTopo& t : non_192g) {
        set_hw_topo_override_for_test(&t);
        CHECK(!metal_large_prompt_batch_scratch_enabled());
        CHECK(dq_store_max_bytes() == k64M);
        CHECK(moe_mpp_a10_max_ent_cap(4) == 65536);
        CHECK(moe_mpp_a10_max_ent_cap(3) == 65536);
        CHECK(moe_mpp_a10_max_ent_cap(2) == 65536);
    }

    // Verified >= 192 GiB Ultra: unlocks 256 MiB DqStore + 131072 mode 3/4 slc4 entries for non-Muse;
    // mode 1/2 FP16, Muse-Glimmer, AUTOTUNE=0, and FORCE_M3=1 stay at 64 MiB / 65536.
    for (uint64_t ram_gib : {192ULL, 256ULL, 512ULL}) {
        const MetalHwTopo u = make(true, false, 17, 64, ram_gib * kGiB);
        set_hw_topo_override_for_test(&u);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        CHECK(metal_large_prompt_batch_scratch_enabled());
        CHECK(dq_store_max_bytes() == k256M);
        CHECK(moe_mpp_a10_max_ent_cap(4) == 131072);
        CHECK(moe_mpp_a10_max_ent_cap(3) == 131072);
        CHECK(moe_mpp_a10_max_ent_cap(2) == 65536);
        CHECK(moe_mpp_a10_max_ent_cap(1) == 65536);
        // Verified slc4 mode=4 runs 16384 rows (131072/8); FP16 fallback (eff_mode=2) clamps back to 65536/n_used.
        CHECK(moe_mpp_a10_resolve_chunk_rows(4, 256, 8, 2048, 512, 16384, false, true) == 16384);
        CHECK(moe_mpp_a10_resolve_chunk_rows(4, 256, 8, 4096, 2048, 16384, false, true) == 8192);
        CHECK(moe_mpp_a10_resolve_chunk_rows(4, 64, 32, 2048, 512, 2064, false, true) == 2048);

        // Muse-Glimmer stays byte-identical (64 MiB / 65536) even on >= 192 GiB Ultra
        CHECK(!metal_large_prompt_batch_scratch_enabled(u, true, false, /*is_muse_glimmer=*/true));
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(!metal_large_prompt_batch_scratch_enabled());
        CHECK(dq_store_max_bytes() == k64M);
        CHECK(moe_mpp_a10_max_ent_cap(4) == 65536);
        CHECK(moe_mpp_a10_max_ent_cap(3) == 65536);
        set_metal_muse_glimmer_override_for_test(0);

        // AUTOTUNE=0 atomic rollback
        set_metal_autotune_override_for_test(0);
        CHECK(!metal_large_prompt_batch_scratch_enabled());
        CHECK(dq_store_max_bytes() == k64M);
        CHECK(moe_mpp_a10_max_ent_cap(4) == 65536);

        // FORCE_M3=1 atomic rollback
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(1);
        CHECK(!metal_large_prompt_batch_scratch_enabled());
        CHECK(dq_store_max_bytes() == k64M);
        CHECK(moe_mpp_a10_max_ent_cap(4) == 65536);
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_serve_warmup_env() {
    CHECK(parse_metal_serve_warmup_env(nullptr) == -1);
    CHECK(parse_metal_serve_warmup_env("") == -1);
    for (const char* t : {"1", "on", "ON", "true", "TRUE", "yes", "YES", "auto", "AUTO"}) {
        CHECK(parse_metal_serve_warmup_env(t) == 1);
    }
    for (const char* f : {"0", "off", "OFF", "false", "FALSE", "no", "NO"}) {
        CHECK(parse_metal_serve_warmup_env(f) == 0);
    }
    for (const char* bad : {"2", "-1", "refresh", "maybe", " 1", "bogus"}) {
        bool threw = false;
        try {
            (void) parse_metal_serve_warmup_env(bad);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_SERVE_WARMUP") != std::string::npos;
        }
        CHECK(threw);
    }

    const char* prev_sw = std::getenv("STRATA_METAL_SERVE_WARMUP");
    const std::string saved_sw = prev_sw ? prev_sw : "";
    const bool had_sw = prev_sw != nullptr;
    const char* prev_at = std::getenv("STRATA_METAL_AUTOTUNE");
    const std::string saved_at = prev_at ? prev_at : "";
    const bool had_at = prev_at != nullptr;
    const char* prev_gc = std::getenv("STRATA_METAL_TEST_GPU_CORES");
    const std::string saved_gc = prev_gc ? prev_gc : "";
    const bool had_gc = prev_gc != nullptr;

    unsetenv("STRATA_METAL_AUTOTUNE");
    unsetenv("STRATA_METAL_TEST_GPU_CORES");

    // Unset follows metal_autotune_enabled()
    unsetenv("STRATA_METAL_SERVE_WARMUP");
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_serve_warmup_enabled());
    set_metal_autotune_override_for_test(1);
    CHECK(metal_serve_warmup_enabled());

    // Empty also follows metal_autotune_enabled()
    setenv("STRATA_METAL_SERVE_WARMUP", "", 1);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_serve_warmup_enabled());
    set_metal_autotune_override_for_test(1);
    CHECK(metal_serve_warmup_enabled());

    // Explicit env overrides metal_autotune_enabled() in both directions
    setenv("STRATA_METAL_SERVE_WARMUP", "1", 1);
    set_metal_autotune_override_for_test(0);
    CHECK(metal_serve_warmup_enabled());
    setenv("STRATA_METAL_SERVE_WARMUP", "auto", 1);
    set_metal_autotune_override_for_test(0);
    CHECK(metal_serve_warmup_enabled());
    setenv("STRATA_METAL_SERVE_WARMUP", "0", 1);
    set_metal_autotune_override_for_test(1);
    CHECK(!metal_serve_warmup_enabled());
    setenv("STRATA_METAL_SERVE_WARMUP", "off", 1);
    set_metal_autotune_override_for_test(1);
    CHECK(!metal_serve_warmup_enabled());

    // Eager startup validation rejects invalid STRATA_METAL_SERVE_WARMUP
    setenv("STRATA_METAL_SERVE_WARMUP", "bogus", 1);
    bool threw_validate = false;
    try {
        metal_autotune_validate_env();
    } catch (const std::runtime_error& e) {
        threw_validate = std::string(e.what()).find("STRATA_METAL_SERVE_WARMUP") != std::string::npos;
    }
    CHECK(threw_validate);
    CHECK(!metal_serve_warmup_enabled());

    set_metal_autotune_override_for_test(-1);
    if (had_sw) setenv("STRATA_METAL_SERVE_WARMUP", saved_sw.c_str(), 1);
    else unsetenv("STRATA_METAL_SERVE_WARMUP");
    if (had_at) setenv("STRATA_METAL_AUTOTUNE", saved_at.c_str(), 1);
    else unsetenv("STRATA_METAL_AUTOTUNE");
    if (had_gc) setenv("STRATA_METAL_TEST_GPU_CORES", saved_gc.c_str(), 1);
    else unsetenv("STRATA_METAL_TEST_GPU_CORES");
}

void test_a10_step_wave_and_widem_verify_gates() {
    ScopedBroadOptOverride broad_off(0);
    using strata::poly::metal_dense_a10_set_override;
    using strata::poly::metal_step_parallel_wave_enabled;
    using strata::poly::metal_step_parallel_wave_set_override;
    using strata::poly::metal_widem_verify_enabled;
    using strata::poly::metal_widem_verify_set_override;

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();

    // Tier-aware defaults when env vars are unset, plus autotune=0 rollback.
    metal_step_parallel_wave_set_override(-1);
    metal_widem_verify_set_override(-1);
    metal_dense_a10_set_override(-1);
    if (parse_optional_bool_env("STRATA_METAL_STEP_PARALLEL_WAVE") < 0) {
        CHECK(step_parallel_wave_flag_on() == metal_tier_defaults_now().step_parallel_wave);
        set_metal_autotune_override_for_test(0);
        CHECK(!step_parallel_wave_flag_on());
        CHECK(!metal_step_parallel_wave_enabled());
        set_metal_autotune_override_for_test(-1);
    }
    if (parse_optional_bool_env("STRATA_METAL_WIDEM_VERIFY") < 0) {
        CHECK(widem_verify_flag_on() == metal_tier_defaults_now().widem_verify);
        set_metal_autotune_override_for_test(0);
        CHECK(!widem_verify_flag_on());
        CHECK(!metal_widem_verify_enabled());
        set_metal_autotune_override_for_test(-1);
    }

    // Strict Apple9 fail-closed: both gates stay false even when overrides and optimize() are ON.
    strata::gpu::metal::set_optimize(true);
    metal_dense_a10_set_override(1);
    metal_step_parallel_wave_set_override(1);
    metal_widem_verify_set_override(1);
    CHECK(step_parallel_wave_flag_on());
    CHECK(widem_verify_flag_on());

    MetalHwTopo fake_a9 = orig;
    fake_a9.is_apple10 = false;
    fake_a9.is_apple11 = false;
    fake_a9.gpu_gen = 16;
    fake_a9.from_iokit = false;
    set_hw_topo_override_for_test(&fake_a9);
    CHECK(!metal_step_parallel_wave_enabled());
    CHECK(!metal_widem_verify_enabled());

    // Fail-closed on inconsistent gen < 17 or !is_apple10.
    MetalHwTopo fake_bad_gen = orig;
    fake_bad_gen.is_apple10 = true;
    fake_bad_gen.is_apple11 = false;
    fake_bad_gen.gpu_gen = 16;
    set_hw_topo_override_for_test(&fake_bad_gen);
    CHECK(!metal_step_parallel_wave_enabled());
    CHECK(!metal_widem_verify_enabled());

    MetalHwTopo fake_bad_arch = orig;
    fake_bad_arch.is_apple10 = false;
    fake_bad_arch.is_apple11 = false;
    fake_bad_arch.gpu_gen = 17;
    set_hw_topo_override_for_test(&fake_bad_arch);
    CHECK(!metal_step_parallel_wave_enabled());
    CHECK(!metal_widem_verify_enabled());

    // Apple10 (is_apple10 && gpu_gen >= 17):
    MetalHwTopo fake_a10 = orig;
    fake_a10.is_apple10 = true;
    fake_a10.is_apple11 = false;
    fake_a10.gpu_gen = 17;
    fake_a10.from_iokit = false;
    set_hw_topo_override_for_test(&fake_a10);

    // optimize() == false must keep both gates OFF.
    strata::gpu::metal::set_optimize(false);
    CHECK(!metal_widem_verify_enabled());
    CHECK(!metal_step_parallel_wave_enabled());

    // optimize() == true: WIDEM_VERIFY turns ON with override=1, OFF with override=0.
    strata::gpu::metal::set_optimize(true);
    CHECK(metal_widem_verify_enabled());
    metal_widem_verify_set_override(0);
    CHECK(!widem_verify_flag_on());
    CHECK(!metal_widem_verify_enabled());

    // STEP_PARALLEL_WAVE requires metal_dense_a10_enabled() (false when dense_a10 override=0).
    metal_dense_a10_set_override(0);
    metal_step_parallel_wave_set_override(1);
    CHECK(!metal_step_parallel_wave_enabled());
    metal_step_parallel_wave_set_override(0);
    CHECK(!step_parallel_wave_flag_on());
    CHECK(!metal_step_parallel_wave_enabled());

    set_hw_topo_override_for_test(nullptr);
    metal_step_parallel_wave_set_override(-1);
    metal_widem_verify_set_override(-1);
    metal_dense_a10_set_override(-1);
    strata::gpu::metal::set_optimize(prev_opt);
}

void test_is_apple9_m4_tier_matrix() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make = [&](bool a10, int gen, int cores, uint64_t ram_gib, bool a11 = false) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };
    // Exact Layer 2 Apple9 M4 16 GiB tier: !apple10, !apple11, gen==16, 8..16 cores, (0, 18] GiB RAM.
    CHECK(is_apple9_m4_tier(make(false, 16, 10, 16)));
    CHECK(is_apple9_m4_tier(make(false, 16, 8, 16)));
    CHECK(is_apple9_m4_tier(make(false, 16, 16, 18)));
    // M4 24 GiB routes to Layer 1 apple9-stream-base (NOT Layer 2 apple9-m4-16g).
    CHECK(!is_apple9_m4_tier(make(false, 16, 16, 24)));
    CHECK(!is_apple9_m4_tier(make(false, 16, 10, 24)));
    CHECK(is_apple9_stream_base_tier(make(false, 16, 16, 24)));
    CHECK(is_apple9_stream_base_tier(make(false, 16, 10, 24)));
    // Out-of-whitelist tiers must remain false for Layer 2 M4.
    CHECK(!is_apple9_m4_tier(make(false, 15, 10, 16)));  // M3 (gpu_gen != 16)
    CHECK(!is_apple9_m4_tier(make(false, 15, 10, 24)));  // M3 24 GiB (disjoint from M4 tier)
    CHECK(!is_apple9_m4_tier(make(false, 16, 10, 32)));  // > 18 GiB RAM
    CHECK(!is_apple9_m4_tier(make(false, 16, 20, 16)));  // > 16 GPU cores (M4 Pro)
    CHECK(!is_apple9_m4_tier(make(false, 16, 7, 16)));   // < 8 GPU cores
    CHECK(!is_apple9_m4_tier(make(false, 16, 10, 0)));   // unknown RAM (0)
    CHECK(!is_apple9_m4_tier(make(false, 16, 10, 16, true)));  // is_apple11=true
    CHECK(!is_apple9_m4_tier(make(true, 17, 10, 16)));   // Apple10 16 GiB
    CHECK(!is_apple9_m4_tier(make(true, 17, 20, 64)));   // Apple10 64 GiB

    // Exact Layer 2 Apple9 M3 24 GiB tier: !apple10, !apple11, gen==15, 8..10 cores, (18, 24] GiB RAM.
    // Unmeasured M3 <= 16 GiB and M3 Pro 14c/18 GiB stay excluded from Layer 2 (covered by Layer 1 apple9-stream-base).
    for (int cores : {8, 10}) {
        const MetalHwTopo t = make(false, 15, cores, 24);
        CHECK(is_apple9_m3_24g_tier(t));
        CHECK(is_apple9_m3_24g_tier(t, 24 * GiB));
        CHECK(is_apple9_verified_tier(t));
        CHECK(is_apple9_verified_tier(t, 24 * GiB));
        CHECK(!is_apple9_m4_tier(t));
    }
    // Exact byte boundaries around 18 GiB and 24 GiB for M3 tier.
    {
        MetalHwTopo just_over_18 = make(false, 15, 10, 18);
        just_over_18.host_ram_bytes = (uint64_t(18) << 30) + 1;
        CHECK(is_apple9_m3_24g_tier(just_over_18));
        CHECK(is_apple9_verified_tier(just_over_18));

        MetalHwTopo just_over_24 = make(false, 15, 10, 24);
        just_over_24.host_ram_bytes = (uint64_t(24) << 30) + 1;
        CHECK(!is_apple9_m3_24g_tier(just_over_24));
        CHECK(!is_apple9_verified_tier(just_over_24));
    }
    // Zero-copy 2-arg ram_bytes override check.
    CHECK(is_apple9_m3_24g_tier(make(false, 15, 10, 16), 24 * GiB));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 24), 18 * GiB));
    CHECK(!is_apple9_verified_tier(make(false, 15, 10, 24), 16 * GiB));
    // Negative boundaries for Layer 2 M3 24 GiB tier.
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 16)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 18)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 14, 18)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 14, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 16, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 18, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 8)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 32)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 7, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 0)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 14, 10, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 16, 10, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(false, 15, 10, 24, true)));  // is_apple11=true
    CHECK(!is_apple9_m3_24g_tier(make(true, 15, 10, 24)));
    CHECK(!is_apple9_m3_24g_tier(make(true, 17, 10, 24)));

    // Union predicate is_apple9_verified_tier() matches Layer 2 M4 <= 18 GiB and M3 24 GiB only.
    CHECK(is_apple9_verified_tier(make(false, 16, 10, 16)));
    CHECK(is_apple9_verified_tier(make(false, 16, 10, 18)));
    CHECK(!is_apple9_verified_tier(make(false, 16, 10, 24)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 10, 16)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 10, 18)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 14, 18)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 14, 24)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 16, 24)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 10, 8)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 10, 32)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 18, 24)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 7, 24)));
    CHECK(!is_apple9_verified_tier(make(false, 15, 10, 0)));
    CHECK(!is_apple9_verified_tier(make(false, 14, 10, 24)));
    CHECK(!is_apple9_verified_tier(make(true, 17, 10, 24)));
}

void check_all_tier_defaults_baseline(const MetalTierDefaults& d) {
    // Zero-VRAM & Load
    CHECK(!d.skip_unused_mmq);
    CHECK(!d.qsa_topk_part_release);
    CHECK(!d.fast_load_auto);
    CHECK(!d.full_graph);
    // Apple10 Decode Core
    CHECK(!d.dense_a10);
    CHECK(!d.dense_a10_pad_arrive);
    CHECK(!d.dense_a10_tn32_hoist);
    CHECK(!d.dense_a10_fast_math);
    CHECK(d.dense_a10_no_sk2_mode == 0);
    CHECK(d.dense_a10_q6k_v2_mode == 0);
    CHECK(!d.dense_a10_bf16);
    CHECK(!d.dense_a10_bf16_k8_r16);
    CHECK(!d.dense_a10_bf16_k8_r32);
    CHECK(!d.dense_a10_tm32_large);
    CHECK(!d.dense_a10_simt_k8);
    CHECK(!d.moe_a10_q3);
    CHECK(d.a10_small_n_mode == 0);
    CHECK(!d.step_parallel_wave);
    CHECK(!d.widem_verify);
    CHECK(!d.gr_a10_v5);
    CHECK(!d.gr_a10_v5_gz2);
    CHECK(!d.gr_a10_pad_arrive);
    CHECK(!d.gr_a10_down_inj_simt_k8);
    CHECK(!d.gr_a10_allow_xq);
    CHECK(!d.router_a10_v3);
    CHECK(!d.route_desc_v3);
    CHECK(d.planar_q8_k8_mode == strata::poly::kPlanarQ8K8Off);
    CHECK(d.planar_q6k_mode == strata::poly::kPlanarQ6KOff);
    CHECK(!d.planar_q6k_tm32_ft1);
    CHECK(!d.df2_head_tile_q6k_n8);
    CHECK(!d.df2_compact_head);
    // Apple10 GDN / DF2 / QSA Decode
    CHECK(d.gdn_a10_mode == 1);
    CHECK(!d.gdn_commit_v2);
    CHECK(!d.gdn_a10_pad_head_done);
    CHECK(!d.gdn_a10_seqs);
    CHECK(!d.gdn_a10_tree_adjoint);
    CHECK(!d.gdn_a10_seqs_adjoint);
    CHECK(!d.gdn_conv_adjoint_fused);
    CHECK(!d.df2_a10);
    CHECK(!d.df2_q8_v2);
    CHECK(!d.df2_conv_vec);
    CHECK(!d.df2_kv_fp16);
    CHECK(!d.qsa_a10_fast);
    CHECK(!d.qsa_a10_fexp);
    CHECK(!d.qsa_a10_merge_v2);
    CHECK(!d.qsa_topk_decode_par);
    CHECK(!d.qsa_decode_shared_pfx);
    CHECK(!d.qsa_decode_u16);
    CHECK(d.qsa_seqs_split_boost == 0);
    CHECK(!d.qsa_a10_cow);
    // Apple10 INT8 / MPP Prefill Suite
    CHECK(!d.prefill_a10);
    CHECK(!d.prefill_gr_f16);
    CHECK(d.prefill_a10_moe_mode == 2);
    CHECK(!d.gr_prefill_i8);
    CHECK(!d.gr_prefill_i8_v2);
    CHECK(!d.gdn_v2_fp16_out);
    CHECK(!d.gdn_wy_v3);
    CHECK(!d.qsa_prefill_v3);
    CHECK(!d.qsa_prefill_v3_fast);
    CHECK(!d.qsa_score_v3);
    CHECK(!d.qsa_score_v4);
    CHECK(!d.qsa_score_v3_stream);
    CHECK(!d.dense_i8_splitk_small_n);
    CHECK(!d.df2_ctx_mpp);
    CHECK(!d.align_cache_every);
    // Apple10 Concurrent Batch DFlash2 + Mini-Tree Suite
    CHECK(!d.batch_df2);
    CHECK(!d.batch_adapt_budget);
    CHECK(!d.batch_df2_adapt_nd);
    CHECK(!d.batch_budget_waterfill);
    CHECK(!d.radix_tail_mark);
    CHECK(!d.prefix_zero_copy);
    CHECK(!d.bco_fuse_first_step);
    CHECK(!d.bco_df2_taps);
    CHECK(!d.pack_head_batch);
    CHECK(!d.pack_qsa_par);
    CHECK(!d.copy_seq_batch);
    CHECK(!d.df2_attn_batch);
    CHECK(!d.batch_overlap);
    CHECK(!d.batch_mini_tree);
    CHECK(!d.batch_tree16_residual);
    CHECK(d.batch_tree16_m == 0);
    CHECK(d.batch_tree16_max_n_act == 6);
    CHECK(d.batch_tree16_xlane_max_m == 0);
    CHECK(d.max_win_graphs == 16u);
    CHECK(d.batch_mini_tree_m == 5);
    CHECK(!d.batch_idx_seqs);
    // Apple9 M4 <= 24 GiB Streaming & Multi-Concurrency Suite
    CHECK(!d.end_read_swap_reclaim);
    CHECK(!d.bell_card_rows);
    CHECK(d.kv_cold_io_threads == 0);
    CHECK(!d.qsa_hk_qkv_overlap);
    CHECK(d.short_read_no_stage_max == 0);
    CHECK(!d.scratch_sized_regrow);
    CHECK(!d.mmq_sized_alloc);
    CHECK(d.stream_warmup_rounds == 0);
    CHECK(d.partial_auto_window == 0);
    CHECK(!d.step_bell);
    CHECK(d.batch_df2_max_rows == 0);
    CHECK(!d.df2_q4);
    CHECK(!d.df2_cb_q4);
    CHECK(!d.end_read_stage_free);
    CHECK(!d.end_read_unclamp);
    CHECK(!d.fast_topp);
    CHECK(!d.bco_warm_resume);
    CHECK(!d.grow_fast_load);
    CHECK(!d.hk_flat_prefill);
    CHECK(!d.bco_multi_wave);
    CHECK(!d.metal_agg_bco);
    CHECK(!d.bco_cold_prefix_split);
    CHECK(!d.aimd_uma);
    CHECK(!d.disk_kv_direct_mount);
    CHECK(!d.pool_uncached_512);
    CHECK(d.moe_agg_window == 0);
    CHECK(!d.auto_ple_direct);
    CHECK(!d.ple_global_prefetch);
    // Apple10 Phase 4B Verified Suite (23 shared Apple10 + 4 Pro-only + 14 Ultra-only; grow_fast_load checked above)
    CHECK(!d.dense_a10_widem);
    CHECK(!d.gr_a10_widem);
    CHECK(!d.gr_a10_sk_fuse);
    CHECK(!d.gr_a10_b32);
    CHECK(!d.dense_a10_b32);
    CHECK(!d.moe_a10_b64);
    CHECK(!d.gdn_wy_batch);
    CHECK(!d.bf16_gemv_wide);
    CHECK(!d.tree16_overlap);
    CHECK(!d.df2_attn_mpp);
    CHECK(!d.df2_select_fast);
    CHECK(!d.df2_batch_a10_mpp);
    CHECK(!d.qsa_v3_cow);
    CHECK(!d.qsa_a10_solo_cow);
    CHECK(!d.qsa_tree_shared_pfx);
    CHECK(!d.gdn_step_adjoint);
    CHECK(!d.qsa_a10_nvfp4_seqs);
    CHECK(!d.qsa_a10_nvfp4_mpp);
    CHECK(!d.qsa_a10_dense_nvfp4);
    CHECK(!d.qsa_nvfp4_pfx_f16);
    CHECK(!d.batch_lev_causal_wf);
    CHECK(!d.pack_head_nvfp4);
    CHECK(!d.pack_head_cow_par);
    CHECK(!d.copy_seq_df2_batch);
    CHECK(!d.batch_df2_in_prefill);
    CHECK(!d.batch_df2_single_in_prefill);
    CHECK(!d.df2_batch_early_commit);
    // Apple10 Pro >= 64 GiB Verified Suite (apple10-64g+ only)
    CHECK(!d.moe_slc4_echunk_auto);
    CHECK(d.batch_prefill_chunk_burst == 0);
    CHECK(d.radix_checkpoints_min == 0);
    CHECK(!d.gr_a10_b32_devlo);
    CHECK(!d.bco_no_split_mark);
    CHECK(!d.gr_a10_down_inj_simt_k8_cap8);
    CHECK(!d.serve_warmup_spec);
    CHECK(!d.planar_moe_n16);
    CHECK(!d.planar_moe_n16_midbatch);
    CHECK(!d.draft_screen);
    CHECK(!d.df2_screen_slice);
    CHECK(!d.dense_a10_pro_tail);
    CHECK(!d.gdn_a10_nax_f32);
    CHECK(!d.gr_a10_sk2_4sg);
    CHECK(!d.moe_n16_v2_ind);
    CHECK(!d.q6n8_smallm);
    // Apple10 Phase 4B Ultra-only High-RAM Suite
    CHECK(!d.tree16_adapt);
    CHECK(!d.step_r64);
    CHECK(!d.step_r256);
    CHECK(!d.dense_i8_wcache);
    CHECK(!d.dense_i8_r256_opt);
    CHECK(!d.df2_large_m);
    CHECK(!d.df2_ring_cache);
    CHECK(!d.gdn_ro_seqs_p8);
    CHECK(!d.gdn_lazy_commit);
    CHECK(!d.qsa_score_r256);
    CHECK(!d.qsa_score_r256_grouped);
    CHECK(!d.df2_attn_1pass);
    CHECK(!d.df2_ring_cow);
    CHECK(!d.moe_a10_b64_indirect);
    CHECK(!d.q6n8_wide_head);
    CHECK(!d.q6n8_wide_head_r256);
    CHECK(!d.df2_head_q6k_n8_wide);
    CHECK(!d.moe_gu_f16_tn16);
    CHECK(!d.moe_gu_f16_k256);
    CHECK(!d.dense_a10_b64);
    CHECK(!d.gr_a10_b32_r127);
    CHECK(!d.qsa_a10_q8_mpp);
    CHECK(!d.df2_large_m_sk);
    CHECK(!d.df2_topk_vec4);
    CHECK(d.a10_serial_fuse_auto_mask == 0);
    CHECK(d.a10_serial_fuse_auto_min_rows == 0);
    CHECK(d.a10_serial_fuse_qsa_auto_min_rows == 0);
    CHECK(!d.a10_1pass_fuse);
    CHECK(!d.gpu_topk);
    CHECK(!d.metal_kv_cow);
    CHECK(!d.df2_causal_trim_blk);
    CHECK(!d.solo_tree16_residual);
    CHECK(!d.want_leviathan);
    CHECK(d.batch_draw_temp_scale == 0.0f);
    CHECK(!d.bco_in_pass_mark);
    CHECK(!d.coalesce_wait_wake);
    CHECK(d.coalesce_wait_ms_auto == 0);
    CHECK(!d.shared_prefix_preindex);
    CHECK(!d.df2_planar_q8_k8);
    CHECK(!d.ul_prefill_drain_decode);
    CHECK(d.ul_prefill_wave_slots == 1);
    CHECK(!d.uma_active_kv_reclaim);
    CHECK(d.linear_guess_unmeasured == 0.0f);
    CHECK(d.linear_guess_clamp_lo == 0.0f);
    CHECK(!d.qsa_decode_v4);
    CHECK(!d.qsa_solo_nvfp4_v4);
    CHECK(!d.verify_cb_chunk);
    // Pure Metal 3 (MSL 3.1) Compute Opt-ins
    CHECK(!d.m3_bf16_f16);
    CHECK(!d.gdn_wy_m3);
    CHECK(!d.qsa_score_m3_u16);
    CHECK(!d.m3_ops_opt);
    CHECK(!d.df2_q4_mma32_r16);
    CHECK(!d.lowbit_mma256);
    CHECK(!d.iq3_mma);
    // Muse-Glimmer-1.5-30B verified Metal defaults (15 shared + 8 Ultra-only)
    CHECK(!d.muse_q4k_mpp);
    CHECK(!d.muse_q4k_m5u);
    CHECK(!d.muse_q4k_wide);
    CHECK(!d.muse_attn_batch);
    CHECK(!d.muse_kv_cow);
    CHECK(!d.muse_batch_df2);
    CHECK(d.muse_batch_df2_max_c == 0);
    CHECK(d.muse_batch_df2_max_r == 0);
    CHECK(!d.df2_a10_q4);
    CHECK(!d.muse_df2_q4);
    CHECK(!d.fp16_slice_gemm);
    CHECK(!d.flash128_gqa_dkv);
    CHECK(!d.attn_q8_mpp);
    CHECK(!d.bco_prefix_restore);
    CHECK(!d.coalesce_warm_unread);
    CHECK(!d.coalesce_shared_prefix);
    CHECK(!d.muse_pack_prefill);
    CHECK(!d.muse_planar_q4k_n16);
    CHECK(!d.muse_planar_q4k_n16_head);
    CHECK(!d.muse_attn_batch_devq);
    CHECK(!d.muse_q4k_w4);
    CHECK(!d.df2_b16_adapt);
    CHECK(d.df2_q4_occ_route == 0);
    CHECK(!d.df2_batch_b_eff);
    CHECK(!d.muse_co_df2);
}

void check_all_tier_defaults_apple10_64g(const MetalTierDefaults& d, bool ultra_96g = false,
                                         bool verified_l2 = true, bool pro_slc_lt_96g = true,
                                         bool is_muse_glimmer = false) {
    // Zero-VRAM & Load
    CHECK(d.skip_unused_mmq);
    CHECK(d.qsa_topk_part_release);
    CHECK(d.fast_load_auto);
    CHECK(d.full_graph);
    // Apple10 Decode Core
    CHECK(d.dense_a10);
    CHECK(d.dense_a10_pad_arrive);
    CHECK(d.dense_a10_tn32_hoist);
    CHECK(d.dense_a10_fast_math);
    CHECK(d.dense_a10_no_sk2_mode == 2);
    CHECK(d.dense_a10_q6k_v2_mode == 1);
    CHECK(d.dense_a10_bf16);
    CHECK(d.dense_a10_bf16_k8_r16);
    CHECK(d.dense_a10_bf16_k8_r32);
    CHECK(d.dense_a10_tm32_large);
    CHECK(d.dense_a10_simt_k8 == verified_l2);
    CHECK(d.moe_a10_q3 == ultra_96g);
    CHECK(d.a10_small_n_mode == 3);
    CHECK(d.step_parallel_wave);
    CHECK(d.widem_verify);
    CHECK(d.gr_a10_v5);
    CHECK(d.gr_a10_v5_gz2);
    CHECK(d.gr_a10_pad_arrive);
    CHECK(d.gr_a10_down_inj_simt_k8 == verified_l2);
    CHECK(d.gr_a10_allow_xq == ultra_96g);
    CHECK(d.router_a10_v3);
    CHECK(d.route_desc_v3);
    CHECK(d.planar_q8_k8_mode == strata::poly::kPlanarQ8K8Dense);
    CHECK(d.planar_q6k_mode == strata::poly::kPlanarQ6KAll);
    CHECK(d.planar_q6k_tm32_ft1);
    CHECK(d.df2_head_tile_q6k_n8);
    CHECK(d.df2_compact_head);
    // Apple10 GDN / DF2 / QSA Decode
    CHECK(d.gdn_a10_mode == 2);
    CHECK(d.gdn_commit_v2);
    CHECK(d.gdn_a10_pad_head_done);
    CHECK(d.gdn_a10_seqs);
    CHECK(d.gdn_a10_tree_adjoint);
    CHECK(d.gdn_a10_seqs_adjoint);
    CHECK(d.gdn_conv_adjoint_fused == verified_l2);
    CHECK(d.df2_a10);
    CHECK(d.df2_q8_v2);
    CHECK(d.df2_conv_vec);
    CHECK(d.df2_kv_fp16);
    CHECK(d.qsa_a10_fast);
    CHECK(d.qsa_a10_fexp);
    CHECK(d.qsa_a10_merge_v2);
    CHECK(d.qsa_topk_decode_par);
    CHECK(d.qsa_decode_shared_pfx);
    CHECK(d.qsa_decode_u16);
    CHECK(d.qsa_seqs_split_boost == 1);
    CHECK(d.qsa_a10_cow);
    // Apple10 INT8 / MPP Prefill Suite
    // Muse on verified apple10-64g+ and apple10-ultra-96g+ disables default lossy INT8 activations
    // (prefill_a10 == false), keeping non-Muse models and Layer-1 base tiers untouched (prefill_a10 == true).
    CHECK(d.prefill_a10 == !(is_muse_glimmer && verified_l2));
    CHECK(!d.prefill_gr_f16);
    CHECK(d.prefill_a10_moe_mode == 4);
    CHECK(d.gr_prefill_i8);
    CHECK(d.gr_prefill_i8_v2);
    CHECK(d.gdn_v2_fp16_out);
    CHECK(d.gdn_wy_v3);
    CHECK(d.qsa_prefill_v3);
    CHECK(d.qsa_prefill_v3_fast);
    CHECK(d.qsa_score_v3);
    CHECK(d.qsa_score_v4);
    CHECK(!d.qsa_score_v3_stream);
    CHECK(d.dense_i8_splitk_small_n);
    CHECK(d.df2_ctx_mpp);
    CHECK(d.align_cache_every);
    // Apple10 Concurrent Batch DFlash2 + Mini-Tree Suite
    CHECK(d.batch_df2);
    CHECK(d.batch_adapt_budget);
    CHECK(d.batch_df2_adapt_nd);
    CHECK(d.batch_budget_waterfill);
    CHECK(d.radix_tail_mark);
    CHECK(d.prefix_zero_copy);
    CHECK(d.bco_fuse_first_step);
    CHECK(d.bco_df2_taps);
    CHECK(d.pack_head_batch);
    CHECK(d.pack_qsa_par);
    CHECK(d.copy_seq_batch);
    CHECK(d.df2_attn_batch);
    CHECK(d.batch_overlap);
    CHECK(d.batch_mini_tree);
    CHECK(d.batch_tree16_residual == ultra_96g);
    CHECK(d.batch_tree16_m == 0);
    CHECK(d.batch_tree16_max_n_act == (ultra_96g ? 4 : 6));
    CHECK(d.batch_tree16_xlane_max_m == (ultra_96g ? 5 : 0));
    CHECK(d.max_win_graphs == (ultra_96g ? 96u : 16u));
    CHECK(d.batch_mini_tree_m == (verified_l2 ? 4 : 5));
    CHECK(d.batch_idx_seqs);
    // Streaming suite stays strictly OFF/0 on apple10 HighRAM profiles; fast_topp is L1-Common ON
    CHECK(!d.end_read_swap_reclaim);
    CHECK(!d.bell_card_rows);
    CHECK(d.kv_cold_io_threads == 0);
    CHECK(!d.qsa_hk_qkv_overlap);
    CHECK(d.short_read_no_stage_max == 0);
    CHECK(!d.scratch_sized_regrow);
    CHECK(!d.mmq_sized_alloc);
    CHECK(d.stream_warmup_rounds == 0);
    CHECK(d.partial_auto_window == 0);
    CHECK(!d.step_bell);
    CHECK(d.batch_df2_max_rows == 0);
    CHECK(!d.df2_q4);
    CHECK(!d.df2_cb_q4);
    CHECK(!d.end_read_stage_free);
    CHECK(!d.end_read_unclamp);
    CHECK(d.fast_topp);
    CHECK(!d.bco_warm_resume);
    const bool pro_64g = verified_l2 && !ultra_96g;
    const bool pro_64g_non_muse = pro_64g && !is_muse_glimmer;
    CHECK(!d.hk_flat_prefill);
    CHECK(!d.bco_multi_wave);
    CHECK(!d.metal_agg_bco);
    CHECK(d.bco_cold_prefix_split == pro_64g_non_muse);
    CHECK(!d.aimd_uma);
    CHECK(!d.disk_kv_direct_mount);
    CHECK(!d.pool_uncached_512);
    CHECK(d.moe_agg_window == 0);
    CHECK(!d.auto_ple_direct);
    CHECK(!d.ple_global_prefetch);
    // Apple10 Phase 4B Verified Suite: 22 Layer-1 HighRAM fields ON + Layer-2 df2_batch_early_commit (verified_l2)
    CHECK(d.gr_a10_widem);
    CHECK(d.gr_a10_sk_fuse);
    CHECK(d.gr_a10_b32);
    CHECK(d.dense_a10_b32);
    CHECK(d.moe_a10_b64);
    CHECK(d.gdn_wy_batch);
    CHECK(d.bf16_gemv_wide);
    CHECK(d.tree16_overlap);
    CHECK(d.df2_attn_mpp);
    CHECK(d.df2_select_fast);
    CHECK(d.df2_batch_a10_mpp);
    CHECK(d.qsa_v3_cow);
    CHECK(d.qsa_a10_solo_cow);
    CHECK(d.qsa_tree_shared_pfx);
    CHECK(d.gdn_step_adjoint);
    CHECK(d.qsa_a10_nvfp4_seqs);
    CHECK(d.qsa_a10_nvfp4_mpp);
    CHECK(d.qsa_a10_dense_nvfp4 == verified_l2);
    CHECK(d.qsa_nvfp4_pfx_f16 == ultra_96g);
    CHECK(d.batch_lev_causal_wf == ultra_96g);
    CHECK(d.pack_head_nvfp4);
    CHECK(d.pack_head_cow_par);
    CHECK(d.copy_seq_df2_batch);
    CHECK(d.batch_df2_in_prefill);
    CHECK(d.batch_df2_single_in_prefill);
    CHECK(d.df2_batch_early_commit == verified_l2);
    // Apple10 Pro >= 64 GiB Verified Suite (apple10-64g+ only: 16..24c, >= 64 GiB;
    // gr_a10_b32_devlo, dense_a10_widem, dense_a10_b64 shared with Ultra)
    CHECK(d.moe_slc4_echunk_auto == (pro_64g && pro_slc_lt_96g));
    CHECK(d.batch_prefill_chunk_burst == ((pro_64g && pro_slc_lt_96g) ? 4096 : 0));
    CHECK(d.radix_checkpoints_min == ((pro_64g && pro_slc_lt_96g) ? 8 : 0));
    CHECK(d.gr_a10_b32_devlo == (pro_64g || ultra_96g));
    CHECK(d.grow_fast_load == pro_64g);
    CHECK(d.bco_no_split_mark == pro_64g);
    CHECK(d.gr_a10_down_inj_simt_k8_cap8 == pro_64g);
    CHECK(d.serve_warmup_spec == pro_64g);
    CHECK(d.planar_moe_n16 == (pro_64g || ultra_96g));
    CHECK(d.planar_moe_n16_midbatch == ultra_96g);
    CHECK(d.draft_screen == pro_64g_non_muse);
    CHECK(d.df2_screen_slice == pro_64g_non_muse);
    CHECK(d.dense_a10_pro_tail == pro_64g_non_muse);
    CHECK(d.gdn_a10_nax_f32 == pro_64g_non_muse);
    CHECK(d.gr_a10_sk2_4sg == pro_64g_non_muse);
    CHECK(d.moe_n16_v2_ind == pro_64g_non_muse);
    CHECK(d.q6n8_smallm == pro_64g_non_muse);
    // Apple10 Phase 4B Ultra-only High-RAM Suite (dense_a10_widem & dense_a10_b64 shared with Pro)
    CHECK(d.dense_a10_widem == (pro_64g || ultra_96g));
    CHECK(d.tree16_adapt == ultra_96g);
    CHECK(d.step_r64 == ultra_96g);
    CHECK(d.step_r256 == ultra_96g);
    CHECK(d.dense_i8_wcache == ultra_96g);
    CHECK(d.dense_i8_r256_opt == ultra_96g);
    CHECK(d.df2_large_m == ultra_96g);
    CHECK(d.df2_ring_cache == (pro_64g || ultra_96g));
    CHECK(d.gdn_ro_seqs_p8 == ultra_96g);
    CHECK(d.gdn_lazy_commit == ultra_96g);
    CHECK(d.qsa_score_r256 == ultra_96g);
    CHECK(d.qsa_score_r256_grouped == ultra_96g);
    CHECK(d.df2_attn_1pass == ultra_96g);
    CHECK(d.df2_ring_cow == (pro_64g || ultra_96g));
    CHECK(d.moe_a10_b64_indirect == ultra_96g);
    CHECK(d.q6n8_wide_head == ultra_96g);
    CHECK(d.q6n8_wide_head_r256 == ultra_96g);
    CHECK(d.df2_head_q6k_n8_wide == ultra_96g);
    CHECK(d.moe_gu_f16_tn16 == ultra_96g);
    CHECK(!d.moe_gu_f16_k256);
    CHECK(d.dense_a10_b64 == (pro_64g || ultra_96g));
    CHECK(d.gr_a10_b32_r127 == ultra_96g);
    CHECK(d.qsa_a10_q8_mpp == ultra_96g);
    CHECK(d.df2_large_m_sk == ultra_96g);
    CHECK(d.df2_topk_vec4 == ultra_96g);
    CHECK(d.a10_serial_fuse_auto_mask == (ultra_96g ? 3 : 0));
    CHECK(d.a10_serial_fuse_auto_min_rows == (ultra_96g ? 32 : 0));
    CHECK(d.a10_serial_fuse_qsa_auto_min_rows == (ultra_96g ? 16 : 0));
    CHECK(d.a10_1pass_fuse == ultra_96g);
    CHECK(d.gpu_topk == (pro_64g || ultra_96g));
    CHECK(d.metal_kv_cow == verified_l2);
    CHECK(d.df2_causal_trim_blk == ultra_96g);
    CHECK(d.solo_tree16_residual == ultra_96g);
    CHECK(d.want_leviathan == ultra_96g);
    CHECK(d.batch_draw_temp_scale == (ultra_96g ? 0.7f : 0.0f));
    CHECK(d.bco_in_pass_mark == ultra_96g);
    CHECK(d.coalesce_wait_wake == (pro_64g_non_muse || ultra_96g));
    CHECK(d.coalesce_wait_ms_auto == ((pro_64g_non_muse || ultra_96g) ? 60 : 0));
    CHECK(d.shared_prefix_preindex == ultra_96g);
    CHECK(d.df2_planar_q8_k8 == (pro_64g_non_muse || ultra_96g));
    CHECK(d.ul_prefill_drain_decode == (pro_64g_non_muse || ultra_96g));
    CHECK(d.ul_prefill_wave_slots == (ultra_96g ? 4 : 1));
    CHECK(d.uma_active_kv_reclaim == ultra_96g);
    CHECK(d.linear_guess_unmeasured == (ultra_96g ? 0.08f : 0.0f));
    CHECK(d.linear_guess_clamp_lo == (ultra_96g ? 0.06f : 0.0f));
    CHECK(d.qsa_decode_v4 == ultra_96g);
    CHECK(d.qsa_solo_nvfp4_v4 == ultra_96g);
    CHECK(d.verify_cb_chunk == ultra_96g);
    // Pure Metal 3 (MSL 3.1) Wave 1 Compute Graduation: apple10-64g+ only (runtime-gated to Metal3Simdgroup)
    CHECK(d.m3_bf16_f16 == pro_64g);
    CHECK(d.gdn_wy_m3 == pro_64g);
    CHECK(!d.qsa_score_m3_u16);
    CHECK(!d.m3_ops_opt);
    CHECK(!d.df2_q4_mma32_r16);
    CHECK(!d.lowbit_mma256);
    CHECK(d.iq3_mma);
    // Muse-Glimmer-1.5-30B verified Metal defaults: strictly scoped to is_muse_glimmer
    // (all 23 Muse defaults ON on verified apple10-64g+ and apple10-ultra-96g+;
    // all 23 OFF when !is_muse_glimmer or !verified_l2).
    const bool muse_l2 = is_muse_glimmer && verified_l2;
    const bool muse_ultra = is_muse_glimmer && ultra_96g;
    CHECK(d.muse_q4k_mpp == muse_l2);
    CHECK(d.df2_a10_q4 == muse_l2);
    CHECK(d.muse_df2_q4 == muse_l2);
    CHECK(d.muse_q4k_m5u == muse_l2);
    CHECK(d.muse_q4k_wide == muse_l2);
    CHECK(d.muse_attn_batch == muse_l2);
    CHECK(d.muse_kv_cow == muse_l2);
    CHECK(d.muse_batch_df2 == muse_l2);
    CHECK(d.muse_batch_df2_max_c == (muse_ultra ? 16 : 0));
    CHECK(d.muse_batch_df2_max_r == (muse_ultra ? 32 : 0));
    CHECK(d.fp16_slice_gemm == muse_l2);
    CHECK(d.flash128_gqa_dkv == muse_l2);
    CHECK(d.attn_q8_mpp == muse_l2);
    CHECK(d.bco_prefix_restore == muse_l2);
    CHECK(d.coalesce_warm_unread == (muse_l2 || pro_64g_non_muse));
    CHECK(d.coalesce_shared_prefix == (muse_l2 || pro_64g_non_muse || ultra_96g));
    CHECK(d.muse_pack_prefill == muse_l2);
    CHECK(d.muse_planar_q4k_n16 == muse_l2);
    CHECK(d.muse_planar_q4k_n16_head == muse_l2);
    CHECK(d.muse_attn_batch_devq == muse_l2);
    CHECK(d.muse_q4k_w4 == muse_l2);
    CHECK(d.df2_b16_adapt == muse_l2);
    CHECK(d.df2_q4_occ_route == (muse_l2 ? 2 : 0));
    CHECK(d.df2_batch_b_eff == muse_l2);
    CHECK(d.muse_co_df2 == muse_l2);
}

void test_gate1_tier_defaults_matrix() {
    ScopedBroadOptOverride broad_off(0);
    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool is_a10) {
        MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = is_a10;
        return t;
    };

    // Synthetic hardware profiles verifying Gate-1 strict zero-extrapolation whitelist:
    const MetalHwTopo m1_16g        = make_topo( 8,  16, 13, false);
    const MetalHwTopo m2_24g        = make_topo(10,  24, 14, false);
    const MetalHwTopo m3_8g         = make_topo(10,   8, 15, false);
    const MetalHwTopo m3_16g        = make_topo(10,  16, 15, false);
    const MetalHwTopo m3_10c_18g    = make_topo(10,  18, 15, false);
    const MetalHwTopo m3_pro_14c_18g= make_topo(14,  18, 15, false);  // M3 Pro 14c / 18 GiB (unmeasured)
    const MetalHwTopo m3_14c_24g    = make_topo(14,  24, 15, false);
    const MetalHwTopo m3_16c_24g    = make_topo(16,  24, 15, false);
    const MetalHwTopo m3_7c_24g     = make_topo( 7,  24, 15, false);
    const MetalHwTopo m3_8c_24g     = make_topo( 8,  24, 15, false);
    const MetalHwTopo m3_10c_24g    = make_topo(10,  24, 15, false);
    const MetalHwTopo m3_18c_24g    = make_topo(18,  24, 15, false);
    const MetalHwTopo m3_32g        = make_topo(10,  32, 15, false);
    const MetalHwTopo m3_36g        = make_topo(10,  36, 15, false);
    const MetalHwTopo m4_16g        = make_topo(10,  16, 16, false);
    const MetalHwTopo m4_32g        = make_topo(10,  32, 16, false);  // unmeasured Apple9 (> 24 GiB) -> apple9-base
    const MetalHwTopo m4_pro_36g    = make_topo(20,  36, 16, false);  // unmeasured Apple9 -> apple9-base
    const MetalHwTopo a10_gen15_24g = make_topo(10,  24, 15, true);   // apple10 flag excludes Apple9 tier
    const MetalHwTopo m5_base_24g   = make_topo(10,  24, 17, true);   // unmeasured Apple10 (<16c, <64G)
    const MetalHwTopo m5_15c_64g    = make_topo(15,  64, 17, true);   // unmeasured Apple10 (<16c)
    const MetalHwTopo m5_unmeas_48g = make_topo(20,  48, 17, true);   // unmeasured Apple10 (<64G)
    const MetalHwTopo m5_25c_64g    = make_topo(25,  64, 17, true);   // unmeasured Apple10 (>24c Pro cap)
    const MetalHwTopo a10_32c_64g   = make_topo(32,  64, 17, true);   // unmeasured M5 Max (32c, 64 GiB)
    const MetalHwTopo a10_40c_128g  = make_topo(40, 128, 17, true);   // unmeasured M5 Max (40c, 128 GiB)
    const MetalHwTopo a10_47c_96g   = make_topo(47,  96, 17, true);   // unmeasured (<48c Ultra floor)
    const MetalHwTopo a10_48c_64g   = make_topo(48,  64, 17, true);   // unmeasured (48c <96 GiB)
    const MetalHwTopo a11_12c_24g   = make_topo(12,  24, 18, true);   // unmeasured Apple11 (12c, 24 GiB)
    const MetalHwTopo a11_20c_64g   = make_topo(20,  64, 18, true);   // unmeasured Apple11 (20c, 64 GiB)
    const MetalHwTopo a11_64c_256g  = make_topo(64, 256, 18, true);   // unmeasured Apple11 (64c, 256 GiB)
    const MetalHwTopo m5_pro_16c_64g= make_topo(16,  64, 17, true);
    const MetalHwTopo m5_pro_64g    = make_topo(20,  64, 17, true);
    const MetalHwTopo m5_pro_24c_64g= make_topo(24,  64, 17, true);
    const MetalHwTopo m5_ultra_96g  = make_topo(48,  96, 17, true);
    const MetalHwTopo m5_ultra_256g = make_topo(64, 256, 17, true);

    // Strict baseline / hard-boundary tiers: ALL OFF (Apple7/8, <8 cores, Apple11, 48 GiB Apple10, mismatched flags)
    for (const MetalHwTopo& t : {m1_16g, m2_24g, m3_7c_24g, a10_gen15_24g,
                                 m5_15c_64g, m5_unmeas_48g, a11_12c_24g, a11_20c_64g, a11_64c_256g}) {
        CHECK(!is_apple9_base_tier(t));
        CHECK(!is_apple9_stream_base_tier(t));
        CHECK(!is_apple10_stream_base_tier(t));
        CHECK(!is_apple10_highram_base_tier(t));
        CHECK(!is_apple9_m4_tier(t));
        CHECK(!is_apple9_m3_24g_tier(t));
        CHECK(!is_apple9_verified_tier(t));
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "baseline") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, true));
        check_all_tier_defaults_baseline(metal_tier_defaults(t, false));
    }

    // Layer 1 Apple9 base-only (no streaming): > 24 GiB or > 16 cores -> "apple9-base" (only 5 L1-Common fields)
    for (const MetalHwTopo& t : {m3_18c_24g, m3_32g, m3_36g, m4_32g, m4_pro_36g}) {
        CHECK(is_apple9_base_tier(t));
        CHECK(!is_apple9_stream_base_tier(t));
        CHECK(!is_apple9_verified_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-base") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(d.skip_unused_mmq && d.qsa_topk_part_release && d.qsa_topk_decode_par &&
              d.radix_tail_mark && d.fast_topp);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.radix_tail_mark = false;
        d.fast_topp = false;
        check_all_tier_defaults_baseline(d);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, false));
    }

    // Layer 1 Apple9 streaming base (non-L2 SKUs): "apple9-stream-base"
    for (const MetalHwTopo& t : {m3_8g, m3_16g, m3_10c_18g, m3_pro_14c_18g, m3_14c_24g, m3_16c_24g}) {
        CHECK(is_apple9_base_tier(t));
        CHECK(is_apple9_stream_base_tier(t));
        CHECK(!is_apple9_verified_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-stream-base") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(d.skip_unused_mmq && d.qsa_topk_part_release && d.qsa_topk_decode_par &&
              d.radix_tail_mark && d.fast_topp);
        CHECK(d.end_read_swap_reclaim && d.kv_cold_io_threads == 24 && d.qsa_hk_qkv_overlap &&
              d.stream_warmup_rounds == 4 && d.step_bell && d.df2_q4 && d.df2_cb_q4 &&
              d.short_read_no_stage_max == 31 && d.scratch_sized_regrow);
        CHECK(!d.bell_card_rows && d.partial_auto_window == 0 && d.batch_df2_max_rows == 0 &&
              !d.mmq_sized_alloc && !d.end_read_stage_free && !d.end_read_unclamp &&
              !d.bco_warm_resume && !d.grow_fast_load);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.radix_tail_mark = false;
        d.fast_topp = false;
        d.end_read_swap_reclaim = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.stream_warmup_rounds = 0;
        d.step_bell = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        check_all_tier_defaults_baseline(d);
    }

    // Layer 1 Apple10 HighRAM base (unmeasured Max / 25c / 47c / 48c 64G): "apple10-base-64g+"
    for (const MetalHwTopo& t : {m5_25c_64g, a10_32c_64g, a10_40c_128g, a10_47c_96g, a10_48c_64g}) {
        CHECK(is_apple10_highram_base_tier(t));
        CHECK(!is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-base-64g+") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        check_all_tier_defaults_apple10_64g(metal_tier_defaults(t, true), /*ultra_96g=*/false, /*verified_l2=*/false);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, false));
    }

    // Layer 1 Apple10 streaming base (10c 24G): "apple10-stream-base"
    CHECK(is_apple10_stream_base_tier(m5_base_24g));
    CHECK(!is_apple10_m5_16g_tier(m5_base_24g));
    CHECK(std::strcmp(metal_tier_profile_name(m5_base_24g, true), "apple10-stream-base") == 0);

    // Verified Apple9 M4 16 GB tier: L1-Common (5) + L1-Stream (9) + L2 M4 overlay (7)
    CHECK(is_apple9_m4_tier(m4_16g));
    CHECK(!is_apple9_m3_24g_tier(m4_16g));
    CHECK(is_apple9_verified_tier(m4_16g));
    CHECK(!is_apple10_verified_tier(m4_16g));
    CHECK(std::strcmp(metal_tier_profile_name(m4_16g, true), "apple9-m4-16g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m4_16g, false), "off") == 0);
    {
        MetalTierDefaults d = metal_tier_defaults(m4_16g, true);
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.fast_load_auto);
        CHECK(d.end_read_swap_reclaim);
        CHECK(d.bell_card_rows);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.short_read_no_stage_max == 31);
        CHECK(d.scratch_sized_regrow);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.batch_df2_max_rows == 6);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.fast_topp);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(d.bco_multi_wave);
        CHECK(d.metal_agg_bco);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(!d.pool_uncached_512);
        CHECK(d.m3_bf16_f16);
        CHECK(d.gdn_wy_m3);
        CHECK(d.prefill_gr_f16);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.qsa_score_v3_stream);
        CHECK(d.qsa_score_m3_u16);
        CHECK(!d.end_read_stage_free);
        CHECK(!d.end_read_unclamp);
        // Clear the L1+L2 fields and confirm every other field is strictly baseline OFF!
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.fast_load_auto = false;
        d.end_read_swap_reclaim = false;
        d.bell_card_rows = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        d.mmq_sized_alloc = false;
        d.stream_warmup_rounds = 0;
        d.partial_auto_window = 0;
        d.step_bell = false;
        d.batch_df2_max_rows = 0;
        d.radix_tail_mark = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.fast_topp = false;
        d.bco_warm_resume = false;
        d.grow_fast_load = false;
        d.hk_flat_prefill = false;
        d.bco_multi_wave = false;
        d.metal_agg_bco = false;
        d.bco_cold_prefix_split = false;
        d.aimd_uma = false;
        d.disk_kv_direct_mount = false;
        d.m3_bf16_f16 = false;
        d.gdn_wy_m3 = false;
        d.prefill_gr_f16 = false;
        d.qsa_score_v3 = false;
        d.qsa_score_v4 = false;
        d.qsa_score_v3_stream = false;
        d.qsa_score_m3_u16 = false;
        check_all_tier_defaults_baseline(d);
    }
    check_all_tier_defaults_baseline(metal_tier_defaults(m4_16g, false));

    // Verified Apple9 M3 24 GiB tier (8c/10c): L1-Common + L1-Stream + L2 M3-24G graduated fields ON;
    // zero Apple10 flags; autotune=false -> "off" and all baseline OFF.
    for (const MetalHwTopo& t : {m3_8c_24g, m3_10c_24g}) {
        CHECK(!is_apple9_m4_tier(t));
        CHECK(is_apple9_m3_24g_tier(t));
        CHECK(is_apple9_verified_tier(t));
        CHECK(!is_apple10_verified_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-m3-24g") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.fast_load_auto);
        CHECK(d.end_read_swap_reclaim);
        CHECK(!d.bell_card_rows);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.short_read_no_stage_max == 31);
        CHECK(d.scratch_sized_regrow);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.batch_df2_max_rows == 6);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.end_read_stage_free);
        CHECK(d.end_read_unclamp);
        CHECK(d.fast_topp);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(!d.bco_multi_wave);
        CHECK(!d.metal_agg_bco);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(!d.pool_uncached_512);
        CHECK(!d.m3_bf16_f16);
        CHECK(!d.prefill_gr_f16);
        CHECK(d.gdn_wy_m3);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.qsa_score_v3_stream);
        CHECK(d.qsa_score_m3_u16);
        CHECK(d.moe_agg_window == 12288);
        CHECK(d.m3_ops_opt);
        CHECK(d.df2_q4_mma32_r16);
        CHECK(d.lowbit_mma256);
        CHECK(d.iq3_mma);
        CHECK(d.auto_ple_direct);
        CHECK(d.ple_global_prefetch);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.fast_load_auto = false;
        d.end_read_swap_reclaim = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        d.mmq_sized_alloc = false;
        d.stream_warmup_rounds = 0;
        d.partial_auto_window = 0;
        d.step_bell = false;
        d.batch_df2_max_rows = 0;
        d.radix_tail_mark = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.end_read_stage_free = false;
        d.end_read_unclamp = false;
        d.fast_topp = false;
        d.bco_warm_resume = false;
        d.grow_fast_load = false;
        d.hk_flat_prefill = false;
        d.aimd_uma = false;
        d.disk_kv_direct_mount = false;
        d.gdn_wy_m3 = false;
        d.qsa_score_v3 = false;
        d.qsa_score_v4 = false;
        d.qsa_score_v3_stream = false;
        d.qsa_score_m3_u16 = false;
        d.moe_agg_window = 0;
        d.m3_ops_opt = false;
        d.df2_q4_mma32_r16 = false;
        d.lowbit_mma256 = false;
        d.iq3_mma = false;
        d.auto_ple_direct = false;
        d.ple_global_prefetch = false;
        check_all_tier_defaults_baseline(d);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, false));
    }

    // Verified Apple10 Pro >= 64 GiB tier (gen=17, 16..24 GPU cores, >= 64 GiB)
    for (const MetalHwTopo& t : {m5_pro_16c_64g, m5_pro_64g, m5_pro_24c_64g}) {
        CHECK(!is_apple9_m4_tier(t));
        CHECK(!is_apple9_m3_24g_tier(t));
        CHECK(!is_apple9_verified_tier(t));
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-64g+") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        check_all_tier_defaults_apple10_64g(metal_tier_defaults(t, true), /*ultra_96g=*/false,
                                            /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
                                            /*is_muse_glimmer=*/false);
        check_all_tier_defaults_apple10_64g(
            metal_tier_defaults(t, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true),
            /*ultra_96g=*/false, /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
            /*is_muse_glimmer=*/true);
        check_all_tier_defaults_baseline(
            metal_tier_defaults(t, false, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true));
    }

    // Verified Apple10 high-RAM Ultra tier (gen=17, >= 48 GPU cores, >= 96 GiB)
    for (const MetalHwTopo& t : {m5_ultra_96g, m5_ultra_256g}) {
        CHECK(!is_apple9_m4_tier(t));
        CHECK(!is_apple9_m3_24g_tier(t));
        CHECK(!is_apple9_verified_tier(t));
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(is_apple10_verified_tier(t));
        CHECK(is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-ultra-96g+") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        check_all_tier_defaults_apple10_64g(metal_tier_defaults(t, true), /*ultra_96g=*/true,
                                            /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
                                            /*is_muse_glimmer=*/false);
        check_all_tier_defaults_apple10_64g(
            metal_tier_defaults(t, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true),
            /*ultra_96g=*/true, /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
            /*is_muse_glimmer=*/true);
        check_all_tier_defaults_baseline(
            metal_tier_defaults(t, false, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true));
    }

    // Live runtime topology + autotune override toggle checks (proves zero static const topology freezing!)
    const MetalHwTopo orig = hw_topo();
    set_hw_topo_override_for_test(&m5_ultra_256g);
    set_metal_autotune_override_for_test(1);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults_now(), /*ultra_96g=*/true);
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_TM32_LARGE") < 0) CHECK(dense_a10_tm32_large_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_SIMT_K8") < 0) CHECK(dense_a10_simt_k8_flag_on());
    if (!std::getenv("STRATA_METAL_DENSE_A10_NO_SK2")) CHECK(dense_a10_no_sk2_flag_val() == 2);
    if (!std::getenv("STRATA_METAL_DENSE_A10_Q6K_V2")) CHECK(dense_a10_q6k_v2_flag_val() == 1);
    if (!std::getenv("STRATA_METAL_A10_SMALL_N")) CHECK(a10_small_n_flag_val() == 3);
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_V5_GZ2") < 0) CHECK(gr_a10_v5_gz2_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8") < 0) CHECK(gr_a10_down_inj_simt_k8_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_ALLOW_XQ") < 0) CHECK(gr_a10_allow_xq_flag_on());
    if (!std::getenv("STRATA_METAL_GDN_A10")) CHECK(strata::poly::metal_gdn_a10_mode() == 2);
    if (parse_optional_bool_env("STRATA_METAL_GDN_STATE_BF16") < 0) CHECK(!gdn_state_bf16_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GDN_A10_TREE_ADJOINT") < 0) CHECK(gdn_a10_tree_adjoint_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GDN_A10_SEQS_ADJOINT") < 0) CHECK(gdn_a10_seqs_adjoint_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GDN_RO_SEQS_P8") < 0) CHECK(gdn_ro_seqs_p8_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256") < 0) CHECK(qsa_score_r256_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256_GROUPED") < 0) CHECK(qsa_score_r256_grouped_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_ATTN_1PASS") < 0) CHECK(df2_attn_1pass_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") < 0) CHECK(df2_ring_cow_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_MOE_A10_B64_INDIRECT") < 0) CHECK(moe_a10_b64_indirect_flag_enabled());
    if (parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD") < 0) CHECK(q6n8_wide_head_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD_R256") < 0) CHECK(q6n8_wide_head_r256_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE") < 0) CHECK(df2_head_q6k_n8_wide_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_TN16") < 0) CHECK(moe_gu_f16_tn16_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_K256") < 0) CHECK(!moe_gu_f16_k256_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64") < 0) CHECK(dense_a10_b64_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32_DEVLO") < 0) CHECK(gr_a10_b32_devlo_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32_R127") < 0) CHECK(gr_a10_b32_r127_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_QSA_A10_Q8_MPP") < 0) CHECK(qsa_a10_q8_mpp_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M_SK") < 0) CHECK(df2_large_m_sk_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_TOPK_VEC4") < 0) CHECK(df2_topk_vec4_enabled());
    if (!std::getenv("STRATA_METAL_A10_SERIAL_FUSE") || !*std::getenv("STRATA_METAL_A10_SERIAL_FUSE")) {
        CHECK(a10_serial_fuse_flag_mask() == 3);
        CHECK(a10_serial_fuse_flag_min_rows() == 32);
        CHECK(a10_serial_fuse_flag_qsa_min_rows() == (metal_mtl4_enabled() ? 16 : 32));
    }
    if (parse_optional_bool_env("STRATA_METAL_A10_1PASS_FUSE") < 0) {
        CHECK(a10_1pass_fuse_flag_on());
    }
    // Verify override=0 disables flag under autotune=1, override=1 enables it, and autotune=0 strictly disables even override=1.
    strata::poly::metal_a10_1pass_fuse_set_override(0);
    CHECK(!a10_1pass_fuse_flag_on());
    strata::poly::metal_a10_1pass_fuse_set_override(1);
    CHECK(a10_1pass_fuse_flag_on());
    strata::poly::metal_a10_1pass_fuse_set_override(-1);
    if (parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_PFX_F16") < 0) {
        CHECK(qsa_a10_nvfp4_pfx_f16_flag_on());
    }
    if (parse_optional_bool_env("STRATA_POLY_GPU_TOPK") < 0) {
        CHECK(strata::poly::gpu_topk_enabled());
    }
    const bool host_is_m4 = (mm_backend() == MmBackend::Metal4Mpp);
    if (!std::getenv("STRATA_METAL_PLANAR_Q8_K8")) {
        CHECK(strata::poly::metal_planar_q8_k8_mode() ==
              (host_is_m4 ? strata::poly::kPlanarQ8K8Dense : strata::poly::kPlanarQ8K8Off));
    }
    if (!std::getenv("STRATA_METAL_PLANAR_Q6K")) {
        CHECK(strata::poly::metal_planar_q6k_mode() ==
              (host_is_m4 ? strata::poly::kPlanarQ6KAll : strata::poly::kPlanarQ6KOff));
    }
    if (parse_optional_bool_env("STRATA_METAL_PLANAR_Q6K_TM32_FT1") < 0) CHECK(planar_q6k_tm32_ft1_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_I8_SPLITK_SMALL_N") < 0) CHECK(dense_i8_splitk_small_n_enabled());
    if (parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8") < 0) CHECK(gr_prefill_i8_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8_V2") < 0) CHECK(gr_prefill_i8_v2_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_IQ4XS_FAST") < 0) CHECK(metal_iq4xs_fast_enabled());
    if (parse_optional_bool_env("STRATA_POLY_BATCH_DF2") < 0) CHECK(metal_batch_df2_enabled());

    // Owner-scoped MuseGlimmer model stack check (nested Muse -> non-Muse -> pop -> Muse -> pop -> false).
    {
        int owner_muse = 0, owner_qwen = 0;
        set_metal_muse_glimmer_override_for_test(-1);
        CHECK(!metal_muse_glimmer_active());
        register_metal_muse_glimmer_owner(&owner_muse, true);
        CHECK(metal_muse_glimmer_active());
        register_metal_muse_glimmer_owner(&owner_qwen, false);
        CHECK(!metal_muse_glimmer_active());
        bool found = false;
        CHECK(find_metal_muse_glimmer_owner(&owner_muse, found) && found);
        CHECK(find_metal_muse_glimmer_owner(&owner_qwen, found) && !found);
        unregister_metal_muse_glimmer_owner(&owner_qwen);
        CHECK(metal_muse_glimmer_active());
        unregister_metal_muse_glimmer_owner(&owner_muse);
        CHECK(!metal_muse_glimmer_active());
        CHECK(!find_metal_muse_glimmer_owner(&owner_muse, found));
    }

    // Non-Muse vs MuseGlimmer on apple10-ultra-96g+ and apple10-64g+ via metal_tier_defaults_now().
    set_metal_muse_glimmer_override_for_test(0);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults_now(), /*ultra_96g=*/true,
                                        /*verified_l2=*/true, /*pro_slc_lt_96g=*/true, /*is_muse_glimmer=*/false);
    set_metal_muse_glimmer_override_for_test(1);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults_now(), /*ultra_96g=*/true,
                                        /*verified_l2=*/true, /*pro_slc_lt_96g=*/true, /*is_muse_glimmer=*/true);
    if (parse_optional_bool_env("STRATA_METAL_PREFILL_A10") < 0) CHECK(!metal_prefill_a10_enabled());

    set_hw_topo_override_for_test(&m5_pro_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_muse_glimmer_override_for_test(0);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults_now(), /*ultra_96g=*/false,
                                        /*verified_l2=*/true, /*pro_slc_lt_96g=*/true, /*is_muse_glimmer=*/false);
    set_metal_muse_glimmer_override_for_test(1);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults_now(), /*ultra_96g=*/false,
                                        /*verified_l2=*/true, /*pro_slc_lt_96g=*/true, /*is_muse_glimmer=*/true);
    if (parse_optional_bool_env("STRATA_METAL_PREFILL_A10") < 0) CHECK(!metal_prefill_a10_enabled());

    // autotune=0 on apple10-64g+ with is_muse_glimmer=true rolls back all Muse flags cleanly.
    set_metal_autotune_override_for_test(0);
    check_all_tier_defaults_baseline(metal_tier_defaults_now());
    set_metal_autotune_override_for_test(1);

    // Unmeasured tiers (M5 Max 36c / Apple11 / M5 16g / M4 16g / M3 24g) keep all 23 Muse flags strictly OFF.
    {
        const MetalHwTopo m5_max_36c_128g = make_topo(36, 128, 17, true);
        const MetalHwTopo m5_base_16g = make_topo(8, 16, 17, true);
        for (const MetalHwTopo& t_un : {m5_max_36c_128g, a11_64c_256g, m5_base_16g, m4_16g, m3_10c_24g}) {
            const MetalTierDefaults d_un =
                metal_tier_defaults(t_un, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true);
            CHECK(!d_un.muse_q4k_mpp && !d_un.muse_q4k_m5u && !d_un.muse_q4k_wide &&
                  !d_un.muse_attn_batch && !d_un.muse_kv_cow && !d_un.muse_batch_df2 &&
                  d_un.muse_batch_df2_max_c == 0 && d_un.muse_batch_df2_max_r == 0 &&
                  !d_un.df2_a10_q4 && !d_un.muse_df2_q4 &&
                  !d_un.fp16_slice_gemm && !d_un.flash128_gqa_dkv && !d_un.attn_q8_mpp &&
                  !d_un.bco_prefix_restore && !d_un.coalesce_warm_unread &&
                  !d_un.coalesce_shared_prefix && !d_un.muse_pack_prefill &&
                  !d_un.muse_planar_q4k_n16 && !d_un.muse_planar_q4k_n16_head &&
                  !d_un.muse_attn_batch_devq && !d_un.muse_q4k_w4 &&
                  !d_un.df2_b16_adapt &&
                  d_un.df2_q4_occ_route == 0 && !d_un.df2_batch_b_eff &&
                  !d_un.muse_co_df2);
        }
    }

    // Restore ultra & reset muse override for following Finding 1 / autotune=0 rollback assertions.
    set_metal_muse_glimmer_override_for_test(-1);
    set_hw_topo_override_for_test(&m5_ultra_256g);

    // Finding 1 regression: disabling DENSE_A10 or GR_A10 on apple10-64g+ must NOT turn on standalone SIMT-K8!
    {
        strata::poly::metal_dense_a10_set_override(0);
        strata::poly::metal_gr_a10_set_override(0);
        const size_t dense_sc_before = dense_a10_scratch_allocated_bytes();
        const size_t dense_simt_before = dense_simt_k8_scratch_allocated_bytes();
        const size_t gr_sc_before = gr_a10_scratch_allocated_bytes();
        const size_t gr_simt_before = gr_simt_k8_scratch_allocated_bytes();
        if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_SIMT_K8") < 0) {
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::warm_dense_a10_pipelines();
            CHECK(dense_a10_scratch_allocated_bytes() == dense_sc_before);
            CHECK(dense_simt_k8_scratch_allocated_bytes() == dense_simt_before);
        }
        if (parse_optional_bool_env("STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8") < 0) {
            CHECK(!strata::poly::metal_gr_simt_k8_standalone_enabled());
            strata::poly::warm_gr_a10_pipelines();
            CHECK(gr_a10_scratch_allocated_bytes() == gr_sc_before);
            CHECK(gr_simt_k8_scratch_allocated_bytes() == gr_simt_before);
        }
        strata::poly::metal_dense_a10_set_override(-1);
        strata::poly::metal_gr_a10_set_override(-1);
    }

    // Flip autotune -> 0 dynamically on the exact same process: every single getter MUST roll back to OFF!
    set_metal_autotune_override_for_test(0);
    check_all_tier_defaults_baseline(metal_tier_defaults_now());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_TM32_LARGE") < 0) CHECK(!dense_a10_tm32_large_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_SIMT_K8") < 0) CHECK(!dense_a10_simt_k8_flag_on());
    if (!std::getenv("STRATA_METAL_DENSE_A10_NO_SK2")) CHECK(dense_a10_no_sk2_flag_val() == 0);
    if (!std::getenv("STRATA_METAL_DENSE_A10_Q6K_V2")) CHECK(dense_a10_q6k_v2_flag_val() == 0);
    if (!std::getenv("STRATA_METAL_A10_SMALL_N")) CHECK(a10_small_n_flag_val() == 0);
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_V5_GZ2") < 0) CHECK(!gr_a10_v5_gz2_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8") < 0) CHECK(!gr_a10_down_inj_simt_k8_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_ALLOW_XQ") < 0) CHECK(!gr_a10_allow_xq_flag_on());
    if (!std::getenv("STRATA_METAL_GDN_A10")) CHECK(strata::poly::metal_gdn_a10_mode() == 1);
    if (parse_optional_bool_env("STRATA_METAL_GDN_STATE_BF16") < 0) CHECK(!gdn_state_bf16_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GDN_A10_TREE_ADJOINT") < 0) CHECK(!gdn_a10_tree_adjoint_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GDN_A10_SEQS_ADJOINT") < 0) CHECK(!gdn_a10_seqs_adjoint_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GDN_RO_SEQS_P8") < 0) CHECK(!gdn_ro_seqs_p8_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256") < 0) CHECK(!qsa_score_r256_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256_GROUPED") < 0) CHECK(!qsa_score_r256_grouped_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_ATTN_1PASS") < 0) CHECK(!df2_attn_1pass_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") < 0) CHECK(!df2_ring_cow_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_MOE_A10_B64_INDIRECT") < 0) CHECK(!moe_a10_b64_indirect_flag_enabled());
    if (parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD") < 0) CHECK(!q6n8_wide_head_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD_R256") < 0) CHECK(!q6n8_wide_head_r256_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE") < 0) CHECK(!df2_head_q6k_n8_wide_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_TN16") < 0) CHECK(!moe_gu_f16_tn16_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_K256") < 0) CHECK(!moe_gu_f16_k256_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64") < 0) CHECK(!dense_a10_b64_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32_DEVLO") < 0) CHECK(!gr_a10_b32_devlo_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32_R127") < 0) CHECK(!gr_a10_b32_r127_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_QSA_A10_Q8_MPP") < 0) CHECK(!qsa_a10_q8_mpp_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M_SK") < 0) CHECK(!df2_large_m_sk_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DF2_TOPK_VEC4") < 0) CHECK(!df2_topk_vec4_enabled());
    if (!std::getenv("STRATA_METAL_A10_SERIAL_FUSE") || !*std::getenv("STRATA_METAL_A10_SERIAL_FUSE")) {
        CHECK(a10_serial_fuse_flag_mask() == 0);
        CHECK(a10_serial_fuse_flag_min_rows() == 0);
        CHECK(a10_serial_fuse_flag_qsa_min_rows() == 0);
    }
    if (parse_optional_bool_env("STRATA_METAL_A10_1PASS_FUSE") < 0) {
        CHECK(!a10_1pass_fuse_flag_on());
    }
    strata::poly::metal_a10_1pass_fuse_set_override(1);
    CHECK(!a10_1pass_fuse_flag_on());  // STRATA_METAL_AUTOTUNE=0 must atomically disable even override=1
    strata::poly::metal_a10_1pass_fuse_set_override(-1);
    if (parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_PFX_F16") < 0) {
        CHECK(!qsa_a10_nvfp4_pfx_f16_flag_on());
    }
    if (parse_optional_bool_env("STRATA_POLY_GPU_TOPK") < 0) {
        CHECK(!strata::poly::gpu_topk_enabled());
    }
    if (!std::getenv("STRATA_METAL_PLANAR_Q8_K8")) CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
    if (!std::getenv("STRATA_METAL_PLANAR_Q6K")) CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KOff);
    if (parse_optional_bool_env("STRATA_METAL_PLANAR_Q6K_TM32_FT1") < 0) CHECK(!planar_q6k_tm32_ft1_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_I8_SPLITK_SMALL_N") < 0) CHECK(!dense_i8_splitk_small_n_enabled());
    if (parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8") < 0) CHECK(!gr_prefill_i8_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8_V2") < 0) CHECK(!gr_prefill_i8_v2_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_IQ4XS_FAST") < 0) CHECK(!metal_iq4xs_fast_enabled());
    if (parse_optional_bool_env("STRATA_POLY_BATCH_DF2") < 0) CHECK(!metal_batch_df2_enabled());

    // Flip topology to M4 16 GB with autotune=1: L1-Common (5) + L1-Stream (9) + L2 M4 overlay; gdn_state_bf16 stays OFF!
    set_hw_topo_override_for_test(&m4_16g);
    set_metal_autotune_override_for_test(1);
    {
        const MetalTierDefaults d = metal_tier_defaults_now();
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.fast_load_auto);
        CHECK(d.end_read_swap_reclaim);
        CHECK(d.bell_card_rows);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.short_read_no_stage_max == 31);
        CHECK(d.scratch_sized_regrow);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.batch_df2_max_rows == 6);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.fast_topp);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(d.bco_multi_wave);
        CHECK(d.metal_agg_bco);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(!d.pool_uncached_512);
        CHECK(d.m3_bf16_f16);
        CHECK(d.gdn_wy_m3);
        CHECK(d.prefill_gr_f16);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.qsa_score_v3_stream);
        CHECK(d.qsa_score_m3_u16);
    }
    if (parse_optional_bool_env("STRATA_METAL_GDN_STATE_BF16") < 0) CHECK(!gdn_state_bf16_flag_on());
    if (!std::getenv("STRATA_METAL_PLANAR_Q6K")) CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KOff);
    if (!std::getenv("STRATA_METAL_PLANAR_Q8_K8")) CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
    if (parse_optional_bool_env("STRATA_POLY_BATCH_DF2") < 0) CHECK(!metal_batch_df2_enabled());

    // Flip topology to M3 10c 24 GiB with autotune=1: L1-Common + L1-Stream + L2 M3-24G graduated fields + IQ4XS_FAST ON,
    // zero Apple10 / weight-duplicating flags; autotune=0 rolls all back cleanly.
    set_hw_topo_override_for_test(&m3_10c_24g);
    set_metal_autotune_override_for_test(1);
    {
        MetalTierDefaults d = metal_tier_defaults_now();
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.fast_load_auto);
        CHECK(d.end_read_swap_reclaim);
        CHECK(!d.bell_card_rows);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.short_read_no_stage_max == 31);
        CHECK(d.scratch_sized_regrow);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.batch_df2_max_rows == 6);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.end_read_stage_free);
        CHECK(d.end_read_unclamp);
        CHECK(d.fast_topp);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(!d.bco_multi_wave);
        CHECK(!d.metal_agg_bco);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(!d.pool_uncached_512);
        CHECK(!d.m3_bf16_f16);
        CHECK(!d.prefill_gr_f16);
        CHECK(d.gdn_wy_m3);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.qsa_score_v3_stream);
        CHECK(d.qsa_score_m3_u16);
        CHECK(d.moe_agg_window == 12288);
        CHECK(d.m3_ops_opt);
        CHECK(d.df2_q4_mma32_r16);
        CHECK(d.lowbit_mma256);
        CHECK(d.iq3_mma);
        CHECK(d.auto_ple_direct);
        CHECK(d.ple_global_prefetch);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.fast_load_auto = false;
        d.end_read_swap_reclaim = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        d.mmq_sized_alloc = false;
        d.stream_warmup_rounds = 0;
        d.partial_auto_window = 0;
        d.step_bell = false;
        d.batch_df2_max_rows = 0;
        d.radix_tail_mark = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.end_read_stage_free = false;
        d.end_read_unclamp = false;
        d.fast_topp = false;
        d.bco_warm_resume = false;
        d.grow_fast_load = false;
        d.hk_flat_prefill = false;
        d.aimd_uma = false;
        d.disk_kv_direct_mount = false;
        d.gdn_wy_m3 = false;
        d.qsa_score_v3 = false;
        d.qsa_score_v4 = false;
        d.qsa_score_v3_stream = false;
        d.qsa_score_m3_u16 = false;
        d.moe_agg_window = 0;
        d.m3_ops_opt = false;
        d.df2_q4_mma32_r16 = false;
        d.lowbit_mma256 = false;
        d.iq3_mma = false;
        d.auto_ple_direct = false;
        d.ple_global_prefetch = false;
        check_all_tier_defaults_baseline(d);
    }
    if (parse_optional_bool_env("STRATA_METAL_IQ4XS_FAST") < 0) CHECK(metal_iq4xs_fast_enabled());
    if (parse_optional_bool_env("STRATA_METAL_GDN_STATE_BF16") < 0) CHECK(!gdn_state_bf16_flag_on());
    if (!std::getenv("STRATA_METAL_PLANAR_Q6K")) CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KOff);
    if (!std::getenv("STRATA_METAL_PLANAR_Q8_K8")) CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
    if (parse_optional_bool_env("STRATA_POLY_BATCH_DF2") < 0) CHECK(!metal_batch_df2_enabled());

    set_metal_autotune_override_for_test(0);
    check_all_tier_defaults_baseline(metal_tier_defaults_now());
    if (parse_optional_bool_env("STRATA_METAL_IQ4XS_FAST") < 0) CHECK(!metal_iq4xs_fast_enabled());
    set_metal_autotune_override_for_test(1);

    // Finding 2 regression: STRATA_METAL_PLANAR_Q8_K8 explicit off disables all TileQ8_0_K8 repacking including hc_*.
    {
        const char* prev_k8 = std::getenv("STRATA_METAL_PLANAR_Q8_K8");
        const std::string saved_k8 = prev_k8 ? prev_k8 : "";
        const bool had_k8 = prev_k8 != nullptr;
        set_hw_topo_override_for_test(&m5_ultra_256g);
        set_metal_autotune_override_for_test(1);
        unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        CHECK(!strata::poly::metal_planar_q8_k8_explicit_off());
        CHECK(strata::poly::metal_planar_q8_k8_mode() ==
              (host_is_m4 ? strata::poly::kPlanarQ8K8Dense : strata::poly::kPlanarQ8K8Off));
        for (const char* off_val : {"0", "off", "false", "no"}) {
            setenv("STRATA_METAL_PLANAR_Q8_K8", off_val, 1);
            CHECK(strata::poly::metal_planar_q8_k8_explicit_off());
            CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
        }
        for (const char* on_val : {"hc", "dense", "all", "1"}) {
            setenv("STRATA_METAL_PLANAR_Q8_K8", on_val, 1);
            CHECK(!strata::poly::metal_planar_q8_k8_explicit_off());
        }
        if (had_k8) setenv("STRATA_METAL_PLANAR_Q8_K8", saved_k8.c_str(), 1);
        else unsetenv("STRATA_METAL_PLANAR_Q8_K8");
    }

    // Safety Fix 1: metal_planar_q6k_allowed() MUST return kPlanarQ6KOff when mm_backend() == MmBackend::None.
    {
        const char* prev_q6k = std::getenv("STRATA_METAL_PLANAR_Q6K");
        const std::string saved_q6k = prev_q6k ? prev_q6k : "";
        const bool had_q6k = prev_q6k != nullptr;
        setenv("STRATA_METAL_PLANAR_Q6K", "all", 1);
        set_mm_backend_for_test(0);  // MmBackend::None (STRATA_METAL_MM=0)
        CHECK(strata::poly::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
              strata::poly::kPlanarQ6KOff);
        set_mm_backend_for_test(-1);
        if (had_q6k) setenv("STRATA_METAL_PLANAR_Q6K", saved_q6k.c_str(), 1);
        else unsetenv("STRATA_METAL_PLANAR_Q6K");
    }

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple9_m4_phase4_dynamic_override_and_rollback() {
    ScopedBroadOptOverride broad_off(0);
    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool is_a10) {
        MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = is_a10;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    const MetalHwTopo m4_16g = make_topo(10, 16, 16, false);
    const MetalHwTopo m3_10c_24g = make_topo(10, 24, 15, false);

    // 1. M4 16 GB + autotune=1 enables the exact L1-Common (5) + L1-Stream (9) + L2 M4 overlay (7) defaults.
    set_hw_topo_override_for_test(&m4_16g);
    set_metal_autotune_override_for_test(1);
    {
        MetalTierDefaults d = metal_tier_defaults_now();
        CHECK(std::strcmp(metal_tier_profile_name(hw_topo(), metal_autotune_enabled()), "apple9-m4-16g") == 0);
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.fast_load_auto);
        CHECK(d.end_read_swap_reclaim);
        CHECK(d.bell_card_rows);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.short_read_no_stage_max == 31);
        CHECK(d.scratch_sized_regrow);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.batch_df2_max_rows == 6);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.fast_topp);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(d.bco_multi_wave);
        CHECK(d.metal_agg_bco);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(!d.pool_uncached_512);
        CHECK(d.m3_bf16_f16);
        CHECK(d.gdn_wy_m3);
        CHECK(d.prefill_gr_f16);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.qsa_score_v3_stream);
        CHECK(d.qsa_score_m3_u16);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.fast_load_auto = false;
        d.end_read_swap_reclaim = false;
        d.bell_card_rows = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        d.mmq_sized_alloc = false;
        d.stream_warmup_rounds = 0;
        d.partial_auto_window = 0;
        d.step_bell = false;
        d.batch_df2_max_rows = 0;
        d.radix_tail_mark = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.fast_topp = false;
        d.bco_warm_resume = false;
        d.grow_fast_load = false;
        d.hk_flat_prefill = false;
        d.bco_multi_wave = false;
        d.metal_agg_bco = false;
        d.bco_cold_prefix_split = false;
        d.aimd_uma = false;
        d.disk_kv_direct_mount = false;
        d.m3_bf16_f16 = false;
        d.gdn_wy_m3 = false;
        d.prefill_gr_f16 = false;
        d.qsa_score_v3 = false;
        d.qsa_score_v4 = false;
        d.qsa_score_v3_stream = false;
        d.qsa_score_m3_u16 = false;
        check_all_tier_defaults_baseline(d);
    }

    // 2. Dynamic autotune=0 on M4 16 GB rolls every field back to exact baseline OFF/0.
    set_metal_autotune_override_for_test(0);
    CHECK(std::strcmp(metal_tier_profile_name(hw_topo(), metal_autotune_enabled()), "off") == 0);
    check_all_tier_defaults_baseline(metal_tier_defaults_now());

    // 3. Dynamic switch to M3 24 GiB + autotune=1 enables the exact L1 + L2 M3-24G graduated fields.
    set_hw_topo_override_for_test(&m3_10c_24g);
    set_metal_autotune_override_for_test(1);
    {
        MetalTierDefaults d = metal_tier_defaults_now();
        CHECK(std::strcmp(metal_tier_profile_name(hw_topo(), metal_autotune_enabled()), "apple9-m3-24g") == 0);
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.fast_load_auto);
        CHECK(d.end_read_swap_reclaim);
        CHECK(!d.bell_card_rows);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.short_read_no_stage_max == 31);
        CHECK(d.scratch_sized_regrow);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.batch_df2_max_rows == 6);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.end_read_stage_free);
        CHECK(d.end_read_unclamp);
        CHECK(d.fast_topp);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(!d.bco_multi_wave);
        CHECK(!d.metal_agg_bco);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(!d.pool_uncached_512);
        CHECK(!d.m3_bf16_f16);
        CHECK(!d.prefill_gr_f16);
        CHECK(d.gdn_wy_m3);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.qsa_score_v3_stream);
        CHECK(d.qsa_score_m3_u16);
        CHECK(d.moe_agg_window == 12288);
        CHECK(d.m3_ops_opt);
        CHECK(d.df2_q4_mma32_r16);
        CHECK(d.lowbit_mma256);
        CHECK(d.iq3_mma);
        CHECK(d.auto_ple_direct);
        CHECK(d.ple_global_prefetch);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.fast_load_auto = false;
        d.end_read_swap_reclaim = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        d.mmq_sized_alloc = false;
        d.stream_warmup_rounds = 0;
        d.partial_auto_window = 0;
        d.step_bell = false;
        d.batch_df2_max_rows = 0;
        d.radix_tail_mark = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.end_read_stage_free = false;
        d.end_read_unclamp = false;
        d.fast_topp = false;
        d.bco_warm_resume = false;
        d.grow_fast_load = false;
        d.hk_flat_prefill = false;
        d.aimd_uma = false;
        d.disk_kv_direct_mount = false;
        d.gdn_wy_m3 = false;
        d.qsa_score_v3 = false;
        d.qsa_score_v4 = false;
        d.qsa_score_v3_stream = false;
        d.qsa_score_m3_u16 = false;
        d.moe_agg_window = 0;
        d.m3_ops_opt = false;
        d.df2_q4_mma32_r16 = false;
        d.lowbit_mma256 = false;
        d.iq3_mma = false;
        d.auto_ple_direct = false;
        d.ple_global_prefetch = false;
        check_all_tier_defaults_baseline(d);
    }
    set_metal_autotune_override_for_test(0);
    CHECK(std::strcmp(metal_tier_profile_name(hw_topo(), metal_autotune_enabled()), "off") == 0);
    check_all_tier_defaults_baseline(metal_tier_defaults_now());
    set_metal_autotune_override_for_test(1);

    // 4. Dynamic switch back to M4 16 GB + autotune=1 re-enables all verified fields cleanly.
    set_hw_topo_override_for_test(&m4_16g);
    {
        const MetalTierDefaults d = metal_tier_defaults_now();
        CHECK(d.fast_load_auto && d.end_read_swap_reclaim && d.bell_card_rows && d.kv_cold_io_threads == 24 &&
              d.qsa_hk_qkv_overlap && d.short_read_no_stage_max == 31 && d.scratch_sized_regrow &&
              d.mmq_sized_alloc && d.stream_warmup_rounds == 4 && d.partial_auto_window == 3 && d.step_bell &&
              d.batch_df2_max_rows == 6 && d.radix_tail_mark && d.df2_q4 && d.df2_cb_q4 &&
              d.fast_topp && d.bco_warm_resume && d.grow_fast_load &&
              d.hk_flat_prefill && d.bco_multi_wave && d.metal_agg_bco && d.bco_cold_prefix_split &&
              d.aimd_uma && d.disk_kv_direct_mount &&
              d.m3_bf16_f16 && d.gdn_wy_m3 && d.prefill_gr_f16 &&
              d.qsa_score_v3 && d.qsa_score_v4 && d.qsa_score_v3_stream && d.qsa_score_m3_u16);
    }

    // 5. Tri-state resolve_metal_bool_override precedence (explicit =0/=1 wins over tier default).
    CHECK(!resolve_metal_bool_override(-1, false));
    CHECK(resolve_metal_bool_override(-1, true));
    CHECK(!resolve_metal_bool_override(0, false));
    CHECK(!resolve_metal_bool_override(0, true));
    CHECK(resolve_metal_bool_override(1, false));
    CHECK(resolve_metal_bool_override(1, true));

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_phase4b_tier_defaults_and_rollback() {
    ScopedBroadOptOverride broad_off(0);
    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool is_a10) {
        MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = is_a10;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    const MetalHwTopo a10_ultra_96g = make_topo(48,  96, 17, true);
    const MetalHwTopo a10_ultra_256g = make_topo(64, 256, 17, true);
    const MetalHwTopo a10_pro_16c_64g = make_topo(16,  64, 17, true);
    const MetalHwTopo a10_pro_64g = make_topo(20,  64, 17, true);
    const MetalHwTopo a10_pro_24c_64g = make_topo(24,  64, 17, true);
    const MetalHwTopo a10_pro_20c_96g = make_topo(20,  96, 17, true);
    const MetalHwTopo a10_pro_20c_32g = make_topo(20,  32, 17, true);
    const MetalHwTopo a10_32c_64g = make_topo(32,  64, 17, true);
    const MetalHwTopo a10_32c_128g = make_topo(32, 128, 17, true);
    const MetalHwTopo a10_40c_64g  = make_topo(40,  64, 17, true);
    const MetalHwTopo a10_40c_128g = make_topo(40, 128, 17, true);
    const MetalHwTopo a10_48c_64g = make_topo(48,  64, 17, true);
    const MetalHwTopo a10_48c_95g = make_topo(48,  95, 17, true);
    const MetalHwTopo a10_47c_96g = make_topo(47,  96, 17, true);
    const MetalHwTopo a11_12c_24g = make_topo(12,  24, 18, true);
    const MetalHwTopo a11_20c_64g = make_topo(20,  64, 18, true);
    const MetalHwTopo a11_64c_256g = make_topo(64, 256, 18, true);
    const MetalHwTopo a10_m5_16g = make_topo(8,  16, 17, true);
    const MetalHwTopo a10_10c_16g = make_topo(10,  16, 17, true);
    const MetalHwTopo a9_m4_16g = make_topo(10,  16, 16, false);
    const MetalHwTopo a9_m3_24g = make_topo(10,  24, 15, false);
    const MetalHwTopo m1_max_64g = make_topo(32,  64, 13, false);
    const MetalHwTopo m2_max_96g = make_topo(38,  96, 14, false);
    const MetalHwTopo m3_max_128g = make_topo(40, 128, 15, false);
    const MetalHwTopo unknown_arch = make_topo(64, 256, 0, false);

    // 1. Predicate boundaries for verified Apple10 tiers:
    //    - Ultra: gen==17, >= 48 cores, >= 96 GiB -> "apple10-ultra-96g+"
    //    - Pro:   gen==17, 16..24 cores, >= 64 GiB -> "apple10-64g+"
    //    - Unmeasured (Max 32..40c, 47c, 48c < 96 GiB, Apple11 gen>=18) -> "baseline" (all OFF)
    for (const MetalHwTopo& t : {a10_ultra_96g, a10_ultra_256g}) {
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(is_apple10_verified_tier(t));
        CHECK(is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-ultra-96g+") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        check_all_tier_defaults_apple10_64g(metal_tier_defaults(t, true), /*ultra_96g=*/true,
                                            /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
                                            /*is_muse_glimmer=*/false);
        check_all_tier_defaults_apple10_64g(
            metal_tier_defaults(t, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true),
            /*ultra_96g=*/true, /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
            /*is_muse_glimmer=*/true);
        check_all_tier_defaults_baseline(
            metal_tier_defaults(t, false, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true));
    }
    // Verified Apple10 Pro (16c/20c/24c, 64 GiB) -> apple10-64g+ (all 6 graduated fields ON; all 14 Ultra-only OFF)
    for (const MetalHwTopo& t : {a10_pro_16c_64g, a10_pro_64g, a10_pro_24c_64g}) {
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-64g+") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        const MetalTierDefaults d = metal_tier_defaults(t, true);
        check_all_tier_defaults_apple10_64g(d, /*ultra_96g=*/false, /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
                                            /*is_muse_glimmer=*/false);
        check_all_tier_defaults_apple10_64g(
            metal_tier_defaults(t, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true),
            /*ultra_96g=*/false, /*verified_l2=*/true, /*pro_slc_lt_96g=*/true,
            /*is_muse_glimmer=*/true);
        CHECK(d.dense_a10_b64 && d.dense_a10_widem && d.serve_warmup_spec && d.planar_moe_n16 &&
              d.metal_kv_cow && d.qsa_a10_dense_nvfp4 && d.gpu_topk &&
              d.df2_ring_cache && d.df2_ring_cow && d.df2_planar_q8_k8 && d.ul_prefill_drain_decode &&
              d.ul_prefill_wave_slots == 1 && d.coalesce_warm_unread && d.coalesce_shared_prefix &&
              d.bco_cold_prefix_split && d.coalesce_wait_wake && d.coalesce_wait_ms_auto == 60);
        // Explicit negative assertion: all remaining Ultra-only switches remain strictly OFF on apple10-64g+
        CHECK(!d.tree16_adapt && !d.step_r64 && !d.step_r256 &&
              !d.dense_i8_wcache && !d.dense_i8_r256_opt && !d.df2_large_m && !d.gdn_ro_seqs_p8 &&
              !d.gdn_lazy_commit &&
              !d.qsa_score_r256 && !d.qsa_score_r256_grouped && !d.df2_attn_1pass &&
              !d.moe_a10_b64_indirect && !d.q6n8_wide_head && !d.q6n8_wide_head_r256 && !d.df2_head_q6k_n8_wide &&
              !d.moe_gu_f16_tn16 && !d.moe_gu_f16_k256 && !d.gr_a10_b32_r127 && !d.qsa_a10_q8_mpp &&
              !d.df2_large_m_sk && !d.df2_topk_vec4 &&
              !d.a10_1pass_fuse && !d.qsa_nvfp4_pfx_f16 &&
              !d.planar_moe_n16_midbatch && !d.df2_causal_trim_blk &&
              !d.solo_tree16_residual && !d.want_leviathan && d.batch_draw_temp_scale == 0.0f &&
              !d.batch_lev_causal_wf && !d.batch_tree16_residual && d.batch_tree16_m == 0 &&
              d.batch_tree16_max_n_act == 6 && d.batch_tree16_xlane_max_m == 0 && d.max_win_graphs == 16u &&
              !d.bco_in_pass_mark &&
              !d.shared_prefix_preindex && !d.uma_active_kv_reclaim &&
              d.linear_guess_unmeasured == 0.0f && d.linear_guess_clamp_lo == 0.0f && !d.qsa_decode_v4 &&
              !d.qsa_solo_nvfp4_v4 && !d.verify_cb_chunk &&
              d.a10_serial_fuse_auto_mask == 0 && d.a10_serial_fuse_auto_min_rows == 0 &&
              d.a10_serial_fuse_qsa_auto_min_rows == 0);
        check_all_tier_defaults_baseline(
            metal_tier_defaults(t, false, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true));
    }
    // Verified Apple10 Pro 20c / 96 GiB: <96 GiB SLC/burst/radix overrides stay OFF/0 (>= 96 GiB), other Pro fields ON, Ultra-only OFF
    {
        CHECK(is_apple10_pro_64g_tier(a10_pro_20c_96g));
        CHECK(is_apple10_verified_tier(a10_pro_20c_96g));
        CHECK(!is_apple10_ultra_96g_tier(a10_pro_20c_96g));
        CHECK(std::strcmp(metal_tier_profile_name(a10_pro_20c_96g, true), "apple10-64g+") == 0);
        const MetalTierDefaults d = metal_tier_defaults(a10_pro_20c_96g, true);
        check_all_tier_defaults_apple10_64g(d, /*ultra_96g=*/false, /*verified_l2=*/true, /*pro_slc_lt_96g=*/false);
        CHECK(!d.moe_slc4_echunk_auto && d.batch_prefill_chunk_burst == 0 && d.radix_checkpoints_min == 0);
        CHECK(d.dense_a10_b64 && d.dense_a10_widem && d.serve_warmup_spec &&
              d.gr_a10_b32_devlo && d.grow_fast_load && d.df2_batch_early_commit &&
              d.bco_no_split_mark && d.gr_a10_down_inj_simt_k8_cap8 && d.planar_moe_n16 &&
              d.metal_kv_cow && d.qsa_a10_dense_nvfp4 && d.gpu_topk &&
              d.df2_ring_cache && d.df2_ring_cow && d.df2_planar_q8_k8 && d.ul_prefill_drain_decode &&
              d.ul_prefill_wave_slots == 1 && d.coalesce_warm_unread && d.coalesce_shared_prefix &&
              d.bco_cold_prefix_split && d.coalesce_wait_wake && d.coalesce_wait_ms_auto == 60);
        CHECK(!d.tree16_adapt && !d.step_r64 && !d.step_r256 &&
              !d.dense_i8_wcache && !d.dense_i8_r256_opt && !d.df2_large_m && !d.gdn_ro_seqs_p8 &&
              !d.gdn_lazy_commit &&
              !d.qsa_score_r256 && !d.qsa_score_r256_grouped && !d.df2_attn_1pass &&
              !d.moe_a10_b64_indirect && !d.q6n8_wide_head && !d.q6n8_wide_head_r256 && !d.df2_head_q6k_n8_wide &&
              !d.moe_gu_f16_tn16 && !d.moe_gu_f16_k256 && !d.gr_a10_b32_r127 && !d.qsa_a10_q8_mpp &&
              !d.df2_large_m_sk && !d.df2_topk_vec4 &&
              !d.a10_1pass_fuse && !d.qsa_nvfp4_pfx_f16 &&
              !d.planar_moe_n16_midbatch && !d.df2_causal_trim_blk &&
              !d.solo_tree16_residual && !d.want_leviathan && d.batch_draw_temp_scale == 0.0f &&
              !d.batch_lev_causal_wf && !d.batch_tree16_residual && d.batch_tree16_m == 0 &&
              d.batch_tree16_max_n_act == 6 && d.batch_tree16_xlane_max_m == 0 && d.max_win_graphs == 16u &&
              !d.bco_in_pass_mark &&
              !d.shared_prefix_preindex && !d.uma_active_kv_reclaim &&
              d.linear_guess_unmeasured == 0.0f && d.linear_guess_clamp_lo == 0.0f && !d.qsa_decode_v4 &&
              !d.qsa_solo_nvfp4_v4 && !d.verify_cb_chunk &&
              d.a10_serial_fuse_auto_mask == 0 && d.a10_serial_fuse_auto_min_rows == 0 &&
              d.a10_serial_fuse_qsa_auto_min_rows == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(a10_pro_20c_96g, false));

        MetalHwTopo pro_just_under_96 = a10_pro_20c_96g;
        pro_just_under_96.host_ram_bytes = (uint64_t(96) << 30) - 1;
        const MetalTierDefaults d_u96 = metal_tier_defaults(pro_just_under_96, true);
        CHECK(d_u96.moe_slc4_echunk_auto && d_u96.batch_prefill_chunk_burst == 4096 && d_u96.radix_checkpoints_min == 8);
    }
    // Exact byte boundaries just under 96 GiB (48c) -> apple10-base-64g+; just under 64 GiB (20c) -> baseline
    {
        MetalHwTopo just_under_96 = a10_ultra_96g;
        just_under_96.host_ram_bytes = (uint64_t(96) << 30) - 1;
        CHECK(!is_apple10_pro_64g_tier(just_under_96));
        CHECK(!is_apple10_verified_tier(just_under_96));
        CHECK(!is_apple10_ultra_96g_tier(just_under_96));
        CHECK(is_apple10_highram_base_tier(just_under_96));
        CHECK(std::strcmp(metal_tier_profile_name(just_under_96, true), "apple10-base-64g+") == 0);
        check_all_tier_defaults_apple10_64g(metal_tier_defaults(just_under_96, true),
                                            /*ultra_96g=*/false, /*verified_l2=*/false);

        MetalHwTopo just_under_64 = a10_pro_64g;
        just_under_64.host_ram_bytes = (uint64_t(64) << 30) - 1;
        CHECK(!is_apple10_pro_64g_tier(just_under_64));
        CHECK(!is_apple10_verified_tier(just_under_64));
        CHECK(!is_apple10_ultra_96g_tier(just_under_64));
        CHECK(!is_apple10_highram_base_tier(just_under_64));
        CHECK(std::strcmp(metal_tier_profile_name(just_under_64, true), "baseline") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(just_under_64, true));
    }
    // Layer 1 Apple10 HighRAM base (Max 32c/40c/47c, 48c 64G/95G): Layer 1A ON, zero Layer 2
    for (const MetalHwTopo& t : {a10_32c_64g, a10_32c_128g, a10_40c_64g, a10_40c_128g, a10_48c_64g, a10_48c_95g, a10_47c_96g}) {
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(is_apple10_highram_base_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-base-64g+") == 0);
        check_all_tier_defaults_apple10_64g(metal_tier_defaults(t, true),
                                            /*ultra_96g=*/false, /*verified_l2=*/false);
    }
    // Layer 2 Apple10 M5 16G (8c 16G) & Layer 1 Apple10 stream base (10c 16G): NO HighRAM / Ultra flags
    CHECK(std::strcmp(metal_tier_profile_name(a10_m5_16g, true), "apple10-m5-16g") == 0);
    {
        const MetalTierDefaults d = metal_tier_defaults(a10_m5_16g, true);
        CHECK(!d.moe_slc4_echunk_auto && d.batch_prefill_chunk_burst == 0 && d.radix_checkpoints_min == 0);
        CHECK(!d.qsa_score_r256 && !d.qsa_score_r256_grouped && !d.df2_attn_1pass && !d.df2_ring_cow &&
              !d.moe_a10_b64_indirect && !d.q6n8_wide_head && !d.q6n8_wide_head_r256 && !d.df2_head_q6k_n8_wide &&
              !d.moe_gu_f16_tn16 && !d.moe_gu_f16_k256 && !d.dense_a10_b64 && !d.gr_a10_b32_devlo && !d.gr_a10_b32_r127 && !d.qsa_a10_q8_mpp &&
              !d.df2_large_m_sk && !d.df2_topk_vec4 &&
              !d.a10_1pass_fuse && !d.qsa_nvfp4_pfx_f16 && !d.gpu_topk &&
              !d.metal_kv_cow && !d.qsa_a10_dense_nvfp4 && !d.qsa_solo_nvfp4_v4 &&
              d.a10_serial_fuse_auto_mask == 0 && d.a10_serial_fuse_auto_min_rows == 0 &&
              d.a10_serial_fuse_qsa_auto_min_rows == 0);
    }
    CHECK(std::strcmp(metal_tier_profile_name(a10_10c_16g, true), "apple10-stream-base") == 0);
    {
        const MetalTierDefaults d = metal_tier_defaults(a10_10c_16g, true);
        CHECK(!d.moe_slc4_echunk_auto && d.batch_prefill_chunk_burst == 0 && d.radix_checkpoints_min == 0 &&
              !d.metal_kv_cow && !d.qsa_a10_dense_nvfp4);
    }
    // Layer 1 Apple9 base (M3 Max 40c 128G): "apple9-base" (only 5 L1-Common fields)
    CHECK(std::strcmp(metal_tier_profile_name(m3_max_128g, true), "apple9-base") == 0);
    // Hard boundaries strictly "baseline": 20c < 64 GiB, Apple11 (gen=18), Apple7/8 (M1/M2 Max), and unknown arch
    for (const MetalHwTopo& t : {a10_pro_20c_32g, a11_12c_24g, a11_20c_64g, a11_64c_256g,
                                 m1_max_64g, m2_max_96g, unknown_arch}) {
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(!is_apple10_highram_base_tier(t));
        CHECK(!is_apple9_base_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "baseline") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, true));
    }
    for (const MetalHwTopo& t : {a9_m4_16g, a9_m3_24g}) {
        CHECK(!is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        const MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(!d.dense_a10_widem && !d.gr_a10_widem && !d.gr_a10_sk_fuse && !d.gr_a10_b32 && !d.dense_a10_b32);
        CHECK(!d.moe_a10_b64 && !d.gdn_wy_batch && !d.bf16_gemv_wide && !d.tree16_overlap);
        CHECK(!d.df2_attn_mpp && !d.df2_select_fast && !d.df2_batch_a10_mpp && !d.qsa_v3_cow && !d.qsa_a10_solo_cow);
        CHECK(!d.qsa_tree_shared_pfx && !d.gdn_step_adjoint && !d.qsa_a10_nvfp4_seqs &&
              !d.qsa_a10_nvfp4_mpp && !d.qsa_a10_dense_nvfp4 && !d.metal_kv_cow);
        CHECK(!d.pack_head_nvfp4 && !d.pack_head_cow_par && !d.copy_seq_df2_batch);
        CHECK(!d.batch_df2_in_prefill && !d.batch_df2_single_in_prefill && !d.df2_batch_early_commit);
        CHECK(!d.moe_slc4_echunk_auto && d.batch_prefill_chunk_burst == 0 && d.radix_checkpoints_min == 0 &&
              !d.gr_a10_b32_devlo && !d.bco_no_split_mark && !d.gr_a10_down_inj_simt_k8_cap8 && !d.serve_warmup_spec &&
              !d.planar_moe_n16);
        CHECK(!d.tree16_adapt && !d.step_r64 && !d.step_r256 && !d.dense_i8_wcache && !d.dense_i8_r256_opt);
        CHECK(!d.df2_large_m && !d.df2_ring_cache && !d.gdn_ro_seqs_p8 && !d.gdn_lazy_commit &&
              !d.qsa_score_r256 && !d.qsa_score_r256_grouped && !d.df2_attn_1pass && !d.df2_ring_cow &&
              !d.moe_a10_b64_indirect && !d.q6n8_wide_head && !d.q6n8_wide_head_r256 && !d.df2_head_q6k_n8_wide &&
              !d.moe_gu_f16_tn16 && !d.moe_gu_f16_k256 && !d.dense_a10_b64 && !d.gr_a10_b32_r127 && !d.qsa_a10_q8_mpp &&
              !d.df2_large_m_sk && !d.df2_topk_vec4 &&
              !d.a10_1pass_fuse && !d.qsa_nvfp4_pfx_f16 && !d.gpu_topk && !d.qsa_solo_nvfp4_v4 &&
              d.a10_serial_fuse_auto_mask == 0 && d.a10_serial_fuse_auto_min_rows == 0 &&
              d.a10_serial_fuse_qsa_auto_min_rows == 0);
    }

    // 2. Dynamic runtime getter verification across apple10-ultra-96g+, apple10-64g+, apple10-base-64g+,
    //    apple9-m4-16g, apple9-m3-24g, Apple11/baseline, and autotune=0
    auto verify_getters = [&](bool expect_a10, bool expect_verified_l2, bool expect_pro,
                              bool expect_pro_slc, bool expect_ultra, bool expect_grow_fast_load,
                              int expect_moe_agg_window = 0) {
        if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_WIDEM") < 0)
            CHECK(dense_a10_widem_flag_on() == (expect_pro || expect_ultra));
        if (parse_optional_bool_env("STRATA_METAL_GR_A10_WIDEM") < 0)
            CHECK(gr_a10_widem_flag_on() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_GR_A10_SK_FUSE") < 0)
            CHECK(gr_a10_sk_fuse_flag_on() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32") < 0)
            CHECK(gr_a10_b32_flag_on() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32_DEVLO") < 0)
            CHECK(gr_a10_b32_devlo_flag_on() == (expect_pro || expect_ultra));
        if (parse_optional_bool_env("STRATA_METAL_GR_A10_B32_R127") < 0)
            CHECK(gr_a10_b32_r127_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B32") < 0)
            CHECK(dense_a10_b32_flag_on() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_MOE_A10_B64") < 0)
            CHECK(moe_a10_b64_flag_enabled() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_DF2_SELECT_FAST") < 0)
            CHECK(df2_select_fast_enabled() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_QSA_V3_COW") < 0)
            CHECK(q4_qsa_v3_cow_enabled() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_PACK_HEAD_COW_PAR") < 0)
            CHECK(q4_pack_head_cow_par_enabled() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_QSA_TREE_SHARED_PFX") < 0)
            CHECK(strata::poly::qsa_tree_shared_pfx_enabled() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_GDN_STEP_ADJOINT") < 0)
            CHECK(strata::poly::gdn_step_adjoint_enabled() == expect_a10);
        if (parse_optional_bool_env("STRATA_METAL_TREE16_ADAPT") < 0)
            CHECK(strata::poly::Guesses::tree16_adapt_enabled() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_STEP_R64") < 0)
            CHECK(strata::poly::metal_step_r64_enabled() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_STEP_R256") < 0)
            CHECK(strata::poly::metal_step_r256_enabled() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DENSE_I8_WCACHE") < 0)
            CHECK(metal_dense_i8_wcache_enabled() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DENSE_I8_R256_OPT") < 0)
            CHECK(metal_dense_i8_r256_opt_enabled() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DF2_RING_CACHE") < 0)
            CHECK(metal_df2_ring_cache_enabled() == (!metal_force_m3_enabled() && (expect_pro || expect_ultra)));
        if (parse_optional_bool_env("STRATA_METAL_GDN_RO_SEQS_P8") < 0)
            CHECK(gdn_ro_seqs_p8_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256") < 0)
            CHECK(qsa_score_r256_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256_GROUPED") < 0)
            CHECK(qsa_score_r256_grouped_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DF2_ATTN_1PASS") < 0)
            CHECK(df2_attn_1pass_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") < 0)
            CHECK(df2_ring_cow_flag_on() == (expect_pro || expect_ultra));
        if (parse_optional_bool_env("STRATA_METAL_MOE_A10_B64_INDIRECT") < 0)
            CHECK(moe_a10_b64_indirect_flag_enabled() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD") < 0)
            CHECK(q6n8_wide_head_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD_R256") < 0)
            CHECK(q6n8_wide_head_r256_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE") < 0)
            CHECK(df2_head_q6k_n8_wide_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_TN16") < 0)
            CHECK(moe_gu_f16_tn16_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_K256") < 0)
            CHECK(!moe_gu_f16_k256_flag_on());
        if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64") < 0)
            CHECK(dense_a10_b64_flag_on() == (expect_pro || expect_ultra));
        if (parse_optional_bool_env("STRATA_METAL_QSA_A10_Q8_MPP") < 0)
            CHECK(qsa_a10_q8_mpp_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M_SK") < 0)
            CHECK(df2_large_m_sk_flag_on() == expect_ultra);
        if (parse_optional_bool_env("STRATA_METAL_DF2_TOPK_VEC4") < 0)
            CHECK(df2_topk_vec4_enabled() == expect_ultra);
        if (!std::getenv("STRATA_METAL_A10_SERIAL_FUSE") || !*std::getenv("STRATA_METAL_A10_SERIAL_FUSE")) {
            CHECK(a10_serial_fuse_flag_mask() == (expect_ultra ? 3 : 0));
            CHECK(a10_serial_fuse_flag_min_rows() == (expect_ultra ? 32 : 0));
            CHECK(a10_serial_fuse_flag_qsa_min_rows() ==
                  (expect_ultra ? (metal_mtl4_enabled() ? 16 : 32) : 0));
        }
        if (parse_optional_bool_env("STRATA_METAL_A10_1PASS_FUSE") < 0) {
            CHECK(a10_1pass_fuse_flag_on() == expect_ultra);
        }
        if (parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_PFX_F16") < 0) {
            CHECK(qsa_a10_nvfp4_pfx_f16_flag_on() == expect_ultra);
        }
        if (parse_optional_bool_env("STRATA_POLY_GPU_TOPK") < 0) {
            CHECK(strata::poly::gpu_topk_enabled() == (expect_pro || expect_ultra));
        }
        CHECK(metal_apple10_64g_fast_enabled() == (expect_pro || expect_ultra));
        const MetalTierDefaults d_now = metal_tier_defaults_now();
        CHECK(d_now.df2_batch_early_commit == expect_verified_l2);
        CHECK(d_now.metal_kv_cow == expect_verified_l2);
        CHECK(d_now.qsa_a10_dense_nvfp4 == expect_verified_l2);
        CHECK(d_now.moe_slc4_echunk_auto == expect_pro_slc);
        CHECK(d_now.batch_prefill_chunk_burst == (expect_pro_slc ? 4096 : 0));
        CHECK(d_now.radix_checkpoints_min == (expect_pro_slc ? 8 : 0));
        CHECK(metal_batch_prefill_chunk_burst() == (expect_pro_slc ? 4096 : 0));
        CHECK(d_now.gr_a10_b32_devlo == (expect_pro || expect_ultra));
        CHECK(d_now.grow_fast_load == expect_grow_fast_load);
        CHECK(d_now.moe_agg_window == expect_moe_agg_window);
        CHECK(d_now.auto_ple_direct == (expect_moe_agg_window != 0));
        CHECK(d_now.ple_global_prefetch == (expect_moe_agg_window != 0));
        CHECK(d_now.bco_no_split_mark == expect_pro);
        CHECK(d_now.gr_a10_down_inj_simt_k8_cap8 == expect_pro);
        CHECK(d_now.serve_warmup_spec == expect_pro);
        CHECK(d_now.planar_moe_n16 == (expect_pro || expect_ultra));
        CHECK(d_now.planar_moe_n16_midbatch == expect_ultra);
        CHECK(d_now.dense_a10_widem == (expect_pro || expect_ultra));
        CHECK(d_now.gdn_ro_seqs_p8 == expect_ultra);
        CHECK(d_now.gdn_lazy_commit == expect_ultra);
        CHECK(d_now.qsa_score_r256 == expect_ultra);
        CHECK(d_now.qsa_score_r256_grouped == expect_ultra);
        CHECK(d_now.df2_attn_1pass == expect_ultra);
        CHECK(d_now.df2_ring_cow == (expect_pro || expect_ultra));
        CHECK(d_now.moe_a10_b64_indirect == expect_ultra);
        CHECK(d_now.q6n8_wide_head == expect_ultra);
        CHECK(d_now.q6n8_wide_head_r256 == expect_ultra);
        CHECK(d_now.df2_head_q6k_n8_wide == expect_ultra);
        CHECK(d_now.moe_gu_f16_tn16 == expect_ultra);
        CHECK(!d_now.moe_gu_f16_k256);
        CHECK(d_now.dense_a10_b64 == (expect_pro || expect_ultra));
        CHECK(d_now.gr_a10_b32_r127 == expect_ultra);
        CHECK(d_now.qsa_a10_q8_mpp == expect_ultra);
        CHECK(d_now.df2_large_m_sk == expect_ultra);
        CHECK(d_now.df2_topk_vec4 == expect_ultra);
        CHECK(d_now.a10_serial_fuse_auto_mask == (expect_ultra ? 3 : 0));
        CHECK(d_now.a10_serial_fuse_auto_min_rows == (expect_ultra ? 32 : 0));
        CHECK(d_now.a10_serial_fuse_qsa_auto_min_rows == (expect_ultra ? 16 : 0));
        CHECK(d_now.qsa_solo_nvfp4_v4 == expect_ultra);
        CHECK(d_now.a10_1pass_fuse == expect_ultra);
        CHECK(d_now.qsa_nvfp4_pfx_f16 == expect_ultra);
        CHECK(d_now.gpu_topk == (expect_pro || expect_ultra));
    };

    set_hw_topo_override_for_test(&a10_ultra_256g);
    set_metal_autotune_override_for_test(1);
    verify_getters(/*a10=*/true, /*l2=*/true, /*pro=*/false, /*slc=*/false, /*ultra=*/true, /*grow=*/false);

    set_hw_topo_override_for_test(&a10_pro_64g);
    set_metal_force_m3_override_for_test(0);
    verify_getters(/*a10=*/true, /*l2=*/true, /*pro=*/true, /*slc=*/true, /*ultra=*/false, /*grow=*/true);
    CHECK(metal_batch_prefill_chunk_burst() == 4096);
    set_metal_force_m3_override_for_test(1);
    CHECK(metal_batch_prefill_chunk_burst() == 0);
    set_metal_force_m3_override_for_test(-1);

    set_hw_topo_override_for_test(&a10_pro_20c_96g);
    verify_getters(/*a10=*/true, /*l2=*/true, /*pro=*/true, /*slc=*/false, /*ultra=*/false, /*grow=*/true);

    set_hw_topo_override_for_test(&a10_40c_64g);
    verify_getters(/*a10=*/true, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a10_40c_128g);
    verify_getters(/*a10=*/true, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a10_48c_95g);
    verify_getters(/*a10=*/true, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a10_m5_16g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/true);

    set_hw_topo_override_for_test(&a10_pro_20c_32g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a11_20c_64g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a11_64c_256g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&unknown_arch);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a9_m4_16g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/true);

    set_hw_topo_override_for_test(&a9_m3_24g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/true,
                   /*agg_win=*/12288);

    set_hw_topo_override_for_test(&a11_12c_24g);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a10_pro_64g);
    set_metal_autotune_override_for_test(0);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(&a10_ultra_256g);
    set_metal_autotune_override_for_test(0);
    verify_getters(/*a10=*/false, /*l2=*/false, /*pro=*/false, /*slc=*/false, /*ultra=*/false, /*grow=*/false);

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_force_m3_env_and_override() {
    set_metal_force_m3_override_for_test(-1);
    const int env_tri = parse_optional_bool_env("STRATA_METAL_FORCE_M3");
    const bool expected_env = (env_tri == 1);
    CHECK(metal_force_m3_enabled() == expected_env);
    if (env_tri < 0) {
        CHECK(!metal_force_m3_enabled());
    }

    set_metal_force_m3_override_for_test(1);
    CHECK(metal_force_m3_enabled());
    set_metal_force_m3_override_for_test(0);
    CHECK(!metal_force_m3_enabled());
    set_metal_force_m3_override_for_test(-1);
    CHECK(metal_force_m3_enabled() == expected_env);

    CHECK(parse_optional_bool_str(nullptr) == -1);
    CHECK(parse_optional_bool_str("") == -1);
    for (const char* t : {"1", "on", "ON", "true", "TRUE", "yes", "YES"}) {
        CHECK(parse_optional_bool_str(t) == 1);
    }
    for (const char* f : {"0", "off", "OFF", "false", "FALSE", "no", "NO", "2", "auto"}) {
        CHECK(parse_optional_bool_str(f) == 0);
    }
}

void test_apple10_m5_16g_tier_matrix() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    const MetalHwTopo m5_8c_16g = make_topo(true, false, 17, 8, 16 * GiB);
    const MetalHwTopo m5_8c_18g = make_topo(true, false, 17, 8, 18 * GiB);
    CHECK(is_apple10_m5_16g_tier(m5_8c_16g));
    CHECK(is_apple10_m5_16g_tier(m5_8c_18g));
    CHECK(is_apple10_m5_16g_tier(m5_8c_16g, 18 * GiB));
    CHECK(!is_apple10_m5_16g_tier(m5_8c_16g, 18 * GiB + 1));
    CHECK(!is_apple10_m5_16g_tier(m5_8c_16g, 0));

    // Strictly disjoint from Apple9 and Apple10 >= 64 GiB / Ultra tiers.
    CHECK(!is_apple9_m4_tier(m5_8c_16g));
    CHECK(!is_apple9_m3_24g_tier(m5_8c_16g));
    CHECK(!is_apple9_verified_tier(m5_8c_16g));
    CHECK(!is_apple10_pro_64g_tier(m5_8c_16g));
    CHECK(!is_apple10_verified_tier(m5_8c_16g));
    CHECK(!is_apple10_ultra_96g_tier(m5_8c_16g));

    // Negative core counts (keep unmeasured 10c/12c/etc. strictly excluded).
    for (int cores : {7, 9, 10, 12, 16, 20, 64}) {
        CHECK(!is_apple10_m5_16g_tier(make_topo(true, false, 17, cores, 16 * GiB)));
    }
    // Negative RAM bands.
    for (uint64_t ram_bytes : {uint64_t(0), 18 * GiB + 1, 24 * GiB, 64 * GiB, 256 * GiB}) {
        CHECK(!is_apple10_m5_16g_tier(make_topo(true, false, 17, 8, ram_bytes)));
    }
    // Negative arch/gen flags.
    CHECK(!is_apple10_m5_16g_tier(make_topo(true, true, 17, 8, 16 * GiB)));   // is_apple11=true
    CHECK(!is_apple10_m5_16g_tier(make_topo(false, false, 17, 8, 16 * GiB))); // is_apple10=false
    CHECK(!is_apple10_m5_16g_tier(make_topo(true, false, 16, 8, 16 * GiB)));  // gen=16
    CHECK(!is_apple10_m5_16g_tier(make_topo(true, false, 18, 8, 16 * GiB)));  // gen=18

    // Profile name and autotune=false rollback.
    CHECK(std::strcmp(metal_tier_profile_name(m5_8c_16g, true), "apple10-m5-16g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m5_8c_18g, true), "apple10-m5-16g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m5_8c_16g, false), "off") == 0);
    check_all_tier_defaults_baseline(metal_tier_defaults(m5_8c_16g, false));

    // Exact verified default field set; every excluded / >= 64G / >= 96G flag stays strictly off/default.
    {
        MetalTierDefaults d = metal_tier_defaults(m5_8c_16g, true);
        // Streaming / Zero-VRAM (Group A)
        CHECK(d.skip_unused_mmq);
        CHECK(d.qsa_topk_part_release);
        CHECK(d.qsa_topk_decode_par);
        CHECK(d.end_read_swap_reclaim);
        CHECK(d.kv_cold_io_threads == 24);
        CHECK(d.qsa_hk_qkv_overlap);
        CHECK(d.mmq_sized_alloc);
        CHECK(d.stream_warmup_rounds == 4);
        CHECK(d.partial_auto_window == 3);
        CHECK(d.step_bell);
        CHECK(d.radix_tail_mark);
        CHECK(d.df2_q4);
        CHECK(d.df2_cb_q4);
        CHECK(d.fast_topp);
        // Zero-VRAM Apple10 Prefill Suite
        CHECK(d.prefill_a10);
        CHECK(d.gr_prefill_i8);
        CHECK(d.gr_prefill_i8_v2);
        CHECK(d.gdn_v2_fp16_out);
        CHECK(d.gdn_wy_v3);
        CHECK(d.qsa_prefill_v3);
        CHECK(d.qsa_prefill_v3_fast);
        CHECK(d.qsa_score_v3);
        CHECK(d.qsa_score_v4);
        CHECK(d.dense_i8_splitk_small_n);
        // Zero-VRAM Apple10 Decode Winners
        CHECK(d.dense_a10);
        CHECK(d.dense_a10_pad_arrive);
        CHECK(d.dense_a10_tn32_hoist);
        CHECK(d.dense_a10_no_sk2_mode == 2);
        CHECK(d.dense_a10_q6k_v2_mode == 1);
        CHECK(d.dense_a10_bf16);
        CHECK(d.a10_small_n_mode == 3);
        CHECK(d.gdn_a10_mode == 2);
        CHECK(d.gdn_commit_v2);
        CHECK(d.gdn_a10_pad_head_done);
        CHECK(d.qsa_a10_fast);
        CHECK(d.qsa_a10_fexp);
        CHECK(d.qsa_a10_merge_v2);
        // Verified Apple10 M5 16 GiB parallel fast-load, elastic-vision refill, row-bell, flat-prefill, BCO, AIMD & direct-mount defaults
        CHECK(d.fast_load_auto);
        CHECK(d.bell_card_rows);
        CHECK(d.bco_warm_resume);
        CHECK(d.grow_fast_load);
        CHECK(d.hk_flat_prefill);
        CHECK(d.bco_multi_wave);
        CHECK(d.metal_agg_bco);
        CHECK(d.bco_cold_prefix_split);
        CHECK(d.aimd_uma);
        CHECK(d.disk_kv_direct_mount);
        CHECK(d.pool_uncached_512);

        // Explicit assertions for excluded flags before exhaustive baseline check.
        CHECK(!d.coalesce_warm_unread);
        CHECK(!d.coalesce_shared_prefix);
        CHECK(!d.df2_compact_head);
        CHECK(d.short_read_no_stage_max == 0);
        CHECK(!d.scratch_sized_regrow);
        CHECK(!d.gr_a10_v5);
        CHECK(!d.gr_a10_v5_gz2);
        CHECK(!d.gr_a10_pad_arrive);
        CHECK(!d.gr_a10_down_inj_simt_k8);
        CHECK(!d.router_a10_v3);
        CHECK(!d.route_desc_v3);
        CHECK(!d.dense_a10_fast_math);
        CHECK(!d.dense_a10_simt_k8);
    CHECK(!d.moe_a10_q3);
        CHECK(d.planar_q8_k8_mode == 0);
        CHECK(d.planar_q6k_mode == 0);
        CHECK(d.prefill_a10_moe_mode == 2);
        CHECK(d.batch_df2_max_rows == 0);

        // Clear the exact 48 enabled fields and confirm every other field (incl. all >= 64G / >= 96G) is baseline.
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.fast_load_auto = false;
        d.end_read_swap_reclaim = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.mmq_sized_alloc = false;
        d.stream_warmup_rounds = 0;
        d.partial_auto_window = 0;
        d.step_bell = false;
        d.radix_tail_mark = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.fast_topp = false;
        d.prefill_a10 = false;
        d.gr_prefill_i8 = false;
        d.gr_prefill_i8_v2 = false;
        d.gdn_v2_fp16_out = false;
        d.gdn_wy_v3 = false;
        d.qsa_prefill_v3 = false;
        d.qsa_prefill_v3_fast = false;
        d.qsa_score_v3 = false;
        d.qsa_score_v4 = false;
        d.dense_i8_splitk_small_n = false;
        d.dense_a10 = false;
        d.dense_a10_pad_arrive = false;
        d.dense_a10_tn32_hoist = false;
        d.dense_a10_no_sk2_mode = 0;
        d.dense_a10_q6k_v2_mode = 0;
        d.dense_a10_bf16 = false;
        d.a10_small_n_mode = 0;
        d.gdn_a10_mode = 1;
        d.gdn_commit_v2 = false;
        d.gdn_a10_pad_head_done = false;
        d.qsa_a10_fast = false;
        d.qsa_a10_fexp = false;
        d.qsa_a10_merge_v2 = false;
        d.bell_card_rows = false;
        d.bco_warm_resume = false;
        d.grow_fast_load = false;
        d.hk_flat_prefill = false;
        d.bco_multi_wave = false;
        d.metal_agg_bco = false;
        d.bco_cold_prefix_split = false;
        d.aimd_uma = false;
        d.disk_kv_direct_mount = false;
        d.pool_uncached_512 = false;
        check_all_tier_defaults_baseline(d);
    }

    // pool_uncached_512 is strictly false under is_muse_glimmer=true and autotune=false on apple10-m5-16g.
    CHECK(!metal_tier_defaults(m5_8c_16g, true, false, /*is_muse_glimmer=*/true).pool_uncached_512);
    CHECK(!metal_tier_defaults(m5_8c_16g, false, false, /*is_muse_glimmer=*/false).pool_uncached_512);

    // Existing tiers remain completely unchanged and excluded from is_apple10_m5_16g_tier.
    const MetalHwTopo m4_16g        = make_topo(false, false, 16, 10,  16 * GiB);
    const MetalHwTopo m3_24g        = make_topo(false, false, 15, 10,  24 * GiB);
    const MetalHwTopo m5_pro_64g    = make_topo(true,  false, 17, 20,  64 * GiB);
    const MetalHwTopo m5_ultra_256g = make_topo(true,  false, 17, 64, 256 * GiB);
    const MetalHwTopo m6_24g        = make_topo(true,  true,  18, 12,  24 * GiB);
    for (const MetalHwTopo& t : {m4_16g, m3_24g, m5_pro_64g, m5_ultra_256g, m6_24g}) {
        CHECK(!is_apple10_m5_16g_tier(t));
        CHECK(!metal_tier_defaults(t, true).pool_uncached_512);
        CHECK(!metal_tier_defaults(t, false).pool_uncached_512);
    }
    CHECK(std::strcmp(metal_tier_profile_name(m4_16g, true), "apple9-m4-16g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m3_24g, true), "apple9-m3-24g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m5_pro_64g, true), "apple10-64g+") == 0);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults(m5_pro_64g, true), /*ultra_96g=*/false);
    CHECK(std::strcmp(metal_tier_profile_name(m5_ultra_256g, true), "apple10-ultra-96g+") == 0);
    check_all_tier_defaults_apple10_64g(metal_tier_defaults(m5_ultra_256g, true), /*ultra_96g=*/true);
    CHECK(std::strcmp(metal_tier_profile_name(m6_24g, true), "baseline") == 0);
    check_all_tier_defaults_baseline(metal_tier_defaults(m6_24g, true));

    // Dynamic override toggle: autotune=1 activates apple10-m5-16g; autotune=0 rolls back to baseline.
    const MetalHwTopo orig = hw_topo();
    set_hw_topo_override_for_test(&m5_8c_16g);
    set_metal_autotune_override_for_test(1);
    CHECK(std::strcmp(metal_tier_profile_name(hw_topo(), metal_autotune_enabled()), "apple10-m5-16g") == 0);
    CHECK(metal_tier_defaults_now().fast_load_auto && metal_tier_defaults_now().dense_a10 &&
          metal_tier_defaults_now().qsa_a10_fast && metal_tier_defaults_now().prefill_a10_moe_mode == 2 &&
          metal_tier_defaults_now().bco_warm_resume && metal_tier_defaults_now().hk_flat_prefill &&
          metal_tier_defaults_now().bco_multi_wave && metal_tier_defaults_now().metal_agg_bco &&
          metal_tier_defaults_now().bco_cold_prefix_split &&
          !metal_tier_defaults_now().coalesce_warm_unread && !metal_tier_defaults_now().coalesce_shared_prefix &&
          metal_tier_defaults_now().aimd_uma && metal_tier_defaults_now().disk_kv_direct_mount &&
          metal_tier_defaults_now().pool_uncached_512 &&
          !metal_tier_defaults_now().gr_a10_v5);
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_autotune_override_for_test(0);
    CHECK(std::strcmp(metal_tier_profile_name(hw_topo(), metal_autotune_enabled()), "off") == 0);
    check_all_tier_defaults_baseline(metal_tier_defaults_now());
    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);

    // Partial-auto-window clamp: allow_wide_partial tracks is_apple10_highram_base_tier(topo).
    // All non-HighRAM Macs (streaming Apple10, 48G Apple10, Apple9, Apple11) clamp to <= 4;
    // HighRAM Apple10 stays unclamped for explicit env even when STRATA_METAL_AUTOTUNE=0.
    {
        auto partial_cap_for = [](int req, const MetalHwTopo& topo) {
            const bool allow_wide_partial = is_apple10_highram_base_tier(topo);
            return strata::poly::resolve_metal_partial_auto_window_cap(req, allow_wide_partial, /*partial_cache=*/true);
        };
        const MetalHwTopo m5_10c_16g = make_topo(true, false, 17, 10, 16 * GiB);
        const MetalHwTopo m5_20c_48g = make_topo(true, false, 17, 20, 48 * GiB);
        const MetalHwTopo m5_max_40c_64g = make_topo(true, false, 17, 40, 64 * GiB);
        CHECK(partial_cap_for(3, m5_8c_16g) == 3);
        CHECK(partial_cap_for(6, m5_8c_16g) == 4);
        CHECK(partial_cap_for(8, m5_8c_16g) == 4);
        CHECK(partial_cap_for(6, m5_10c_16g) == 4);
        CHECK(partial_cap_for(6, m5_20c_48g) == 4);
        CHECK(partial_cap_for(6, m6_24g) == 4);
        CHECK(partial_cap_for(0, m5_pro_64g) == 2);
        CHECK(partial_cap_for(6, m5_pro_64g) == 6);
        CHECK(partial_cap_for(6, m5_max_40c_64g) == 6);
        CHECK(partial_cap_for(8, m5_ultra_256g) == 8);
    }

    // q4_qsa_attend_nvfp4_is_single_dispatch respects the apple10-m5-16g rows > 16 guard,
    // autotune=0 rollback, and explicit STRATA_METAL_QSA_A10_FAST=1 precedence.
    {
        struct QsaDispatchGuard {
            bool prev_opt = false;
            bool had_env = false;
            std::string saved_env;

            QsaDispatchGuard() : prev_opt(strata::gpu::metal::optimize()) {
                if (const char* v = std::getenv("STRATA_METAL_QSA_A10_FAST")) {
                    had_env = true;
                    saved_env = v;
                }
            }
            ~QsaDispatchGuard() {
                strata::poly::metal_qsa_a10_fast_set_override(-1);
                set_mm_backend_for_test(-1);
                set_metal_autotune_override_for_test(-1);
                set_hw_topo_override_for_test(nullptr);
                strata::gpu::metal::set_optimize(prev_opt);
                if (had_env) setenv("STRATA_METAL_QSA_A10_FAST", saved_env.c_str(), 1);
                else unsetenv("STRATA_METAL_QSA_A10_FAST");
            }
        } guard;

        const MetalHwTopo m5_10c_16g = make_topo(true, false, 17, 10, 16 * GiB);
        strata::gpu::metal::set_optimize(true);
        // Force Metal3Simdgroup so v3_active stays false and only the qsa_a10_fast branch is tested.
        set_mm_backend_for_test(int(MmBackend::Metal3Simdgroup));
        unsetenv("STRATA_METAL_QSA_A10_FAST");

        // rows=16 always returns false (decode path).
        set_hw_topo_override_for_test(&m5_8c_16g);
        set_metal_autotune_override_for_test(1);
        strata::poly::metal_qsa_a10_fast_set_override(1);
        CHECK(!strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, 16, false));

        // Probe whether qsa_a10_ready() succeeds on the active host GPU (without freezing static env).
        const bool qsa_fast_avail = strata::poly::metal_qsa_a10_fast_enabled();

        // apple10-m5-16g + autotune=1 + unset env: guarded to single-dispatch for rows=17, 32.
        for (int rows : {17, 32}) {
            CHECK(strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
        }

        // apple10-m5-16g + autotune=0 + override=-1: tier default qsa_a10_fast is false -> single-dispatch.
        set_metal_autotune_override_for_test(0);
        strata::poly::metal_qsa_a10_fast_set_override(-1);
        if (!guard.had_env || guard.saved_env.empty()) {
            for (int rows : {17, 32}) {
                CHECK(strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
            }
        }

        if (qsa_fast_avail) {
            // autotune=0 with override=1 bypasses the apple10-m5-16g guard.
            strata::poly::metal_qsa_a10_fast_set_override(1);
            for (int rows : {17, 32}) {
                CHECK(!strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
            }

            // Explicit STRATA_METAL_QSA_A10_FAST=1 overrides the guard even when autotune=1.
            set_metal_autotune_override_for_test(1);
            setenv("STRATA_METAL_QSA_A10_FAST", "1", 1);
            for (int rows : {17, 32}) {
                CHECK(!strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
            }
            unsetenv("STRATA_METAL_QSA_A10_FAST");

            // 10c M5 streaming (<= 12c) IS also guarded for rows=17, 32; 16c 36G M5 Pro and 64G Pro are NOT.
            set_hw_topo_override_for_test(&m5_10c_16g);
            for (int rows : {17, 32}) {
                CHECK(strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
            }
            const MetalHwTopo m5_16c_36g = make_topo(true, false, 17, 16, 36 * GiB);
            set_hw_topo_override_for_test(&m5_16c_36g);
            for (int rows : {17, 32}) {
                CHECK(!strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
            }
            set_hw_topo_override_for_test(&m5_pro_64g);
            strata::poly::metal_qsa_a10_fast_set_override(-1);
            if (!guard.had_env || guard.saved_env.empty()) {
                for (int rows : {17, 32}) {
                    CHECK(!strata::poly::q4_qsa_attend_nvfp4_is_single_dispatch(256, 16, 2, rows, false));
                }
            }
        }
    }
}

void test_metal3_q8k8_simt_fallback() {
    ScopedBroadOptOverride broad_off(0);
    const MetalHwTopo orig = hw_topo();
    {
        struct ScopeGuard {
            bool prev_opt = false;
            bool had_k8 = false;
            bool had_q6k = false;
            std::string saved_k8;
            std::string saved_q6k;

            ScopeGuard() : prev_opt(strata::gpu::metal::optimize()) {
                if (const char* v = std::getenv("STRATA_METAL_PLANAR_Q8_K8")) {
                    had_k8 = true;
                    saved_k8 = v;
                }
                if (const char* v = std::getenv("STRATA_METAL_PLANAR_Q6K")) {
                    had_q6k = true;
                    saved_q6k = v;
                }
            }
            ~ScopeGuard() {
                strata::poly::metal_dense_a10_set_override(-1);
                strata::poly::metal_dense_a10_simt_k8_set_override(-1);
                set_metal_autotune_override_for_test(-1);
                set_hw_topo_override_for_test(nullptr);
                set_mm_backend_for_test(-1);
                strata::gpu::metal::set_optimize(prev_opt);
                if (had_k8) setenv("STRATA_METAL_PLANAR_Q8_K8", saved_k8.c_str(), 1);
                else unsetenv("STRATA_METAL_PLANAR_Q8_K8");
                if (had_q6k) setenv("STRATA_METAL_PLANAR_Q6K", saved_q6k.c_str(), 1);
                else unsetenv("STRATA_METAL_PLANAR_Q6K");
            }
        } guard;

        auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool is_a10) {
            MetalHwTopo t{};
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            t.gpu_gen = gen;
            t.is_apple10 = is_a10;
            return t;
        };
        const MetalHwTopo m5_pro_64g = make_topo(20, 64, 17, true);
        const MetalHwTopo m4_16g = make_topo(10, 16, 16, false);

        // (a) metal_planar_q8_k8_explicit_on() and Metal 3 planar-repack guard:
        //     unset STRATA_METAL_PLANAR_Q8_K8 / STRATA_METAL_PLANAR_Q6K return tier defaults ONLY under Metal4Mpp,
        //     and strictly Off under Metal3Simdgroup (while explicit env overrides still apply).
        set_hw_topo_override_for_test(&m5_pro_64g);
        set_metal_autotune_override_for_test(1);
        unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        unsetenv("STRATA_METAL_PLANAR_Q6K");
        const bool host_is_m4 = (mm_backend() == MmBackend::Metal4Mpp);
        CHECK(!strata::poly::metal_planar_q8_k8_explicit_on());
        CHECK(strata::poly::metal_planar_q8_k8_mode() ==
              (host_is_m4 ? strata::poly::kPlanarQ8K8Dense : strata::poly::kPlanarQ8K8Off));
        CHECK(strata::poly::metal_planar_q6k_mode() ==
              (host_is_m4 ? strata::poly::kPlanarQ6KAll : strata::poly::kPlanarQ6KOff));

        set_mm_backend_for_test(int(MmBackend::Metal3Simdgroup));
        CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
        CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KOff);
        setenv("STRATA_METAL_PLANAR_Q8_K8", "dense", 1);
        setenv("STRATA_METAL_PLANAR_Q6K", "all", 1);
        CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Dense);
        CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KAll);
        unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        unsetenv("STRATA_METAL_PLANAR_Q6K");
        set_mm_backend_for_test(-1);

        setenv("STRATA_METAL_PLANAR_Q8_K8", "", 1);
        CHECK(!strata::poly::metal_planar_q8_k8_explicit_on());
        for (const char* off_val : {"0", "off", "false", "no"}) {
            setenv("STRATA_METAL_PLANAR_Q8_K8", off_val, 1);
            CHECK(!strata::poly::metal_planar_q8_k8_explicit_on());
        }
        for (const char* on_val : {"dense", "1", "all", "hc", "narrow"}) {
            setenv("STRATA_METAL_PLANAR_Q8_K8", on_val, 1);
            CHECK(strata::poly::metal_planar_q8_k8_explicit_on());
        }
        if (guard.had_k8) setenv("STRATA_METAL_PLANAR_Q8_K8", guard.saved_k8.c_str(), 1);
        else unsetenv("STRATA_METAL_PLANAR_Q8_K8");

        // (b) Simulated apple10-64g+ + autotune=1 + Metal3Simdgroup + optimize=true:
        //     unset STRATA_METAL_PLANAR_Q8_K8 stays Off (0 scratch allocated on warm_dense_a10_pipelines());
        //     explicit STRATA_METAL_PLANAR_Q8_K8=dense activates standalone SIMT-K8 and honors all 4 rollback switches.
        const bool env_dense_unset = (parse_optional_bool_env("STRATA_METAL_DENSE_A10") < 0);
        const bool env_simt_unset = (parse_optional_bool_env("STRATA_METAL_DENSE_A10_SIMT_K8") < 0);
        unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        set_hw_topo_override_for_test(&m5_pro_64g);
        set_metal_autotune_override_for_test(1);
        set_mm_backend_for_test(int(MmBackend::Metal3Simdgroup));
        strata::gpu::metal::set_optimize(true);
        strata::poly::metal_dense_a10_set_override(-1);
        strata::poly::metal_dense_a10_simt_k8_set_override(-1);

        CHECK(!strata::poly::metal_dense_a10_enabled());
        CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
        if (env_dense_unset && env_simt_unset) {
            const size_t scratch_before = dense_simt_k8_scratch_allocated_bytes();

            // Unset STRATA_METAL_PLANAR_Q8_K8 under Metal3Simdgroup must keep standalone SIMT-K8 OFF (0 scratch).
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::warm_dense_a10_pipelines();
            CHECK(dense_simt_k8_scratch_allocated_bytes() == scratch_before);

            // Explicit STRATA_METAL_PLANAR_Q8_K8=dense still honors all 4 rollback switches with 0 scratch.
            setenv("STRATA_METAL_PLANAR_Q8_K8", "dense", 1);

            strata::poly::metal_dense_a10_set_override(0);
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::warm_dense_a10_pipelines();
            CHECK(dense_simt_k8_scratch_allocated_bytes() == scratch_before);
            strata::poly::metal_dense_a10_set_override(-1);

            strata::poly::metal_dense_a10_simt_k8_set_override(0);
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::warm_dense_a10_pipelines();
            CHECK(dense_simt_k8_scratch_allocated_bytes() == scratch_before);
            strata::poly::metal_dense_a10_simt_k8_set_override(-1);

            set_metal_autotune_override_for_test(0);
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::warm_dense_a10_pipelines();
            CHECK(dense_simt_k8_scratch_allocated_bytes() == scratch_before);
            set_metal_autotune_override_for_test(1);

            for (const char* no_dense : {"0", "hc"}) {
                setenv("STRATA_METAL_PLANAR_Q8_K8", no_dense, 1);
                CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
                strata::poly::warm_dense_a10_pipelines();
                CHECK(dense_simt_k8_scratch_allocated_bytes() == scratch_before);
            }

            // Explicit STRATA_METAL_PLANAR_Q8_K8=dense unrolled back activates standalone SIMT-K8 cleanly.
            setenv("STRATA_METAL_PLANAR_Q8_K8", "dense", 1);
            CHECK(strata::poly::metal_dense_simt_k8_standalone_enabled());
            unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        }

        // (c) Simulated apple9-m4-16g + autotune=1 + Metal3Simdgroup:
        //     standalone SIMT-K8 stays OFF even with dense_a10 override=1.
        set_hw_topo_override_for_test(&m4_16g);
        set_metal_autotune_override_for_test(1);
        strata::poly::metal_dense_a10_set_override(-1);
        strata::poly::metal_dense_a10_simt_k8_set_override(-1);
        if (env_simt_unset) {
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::metal_dense_a10_set_override(1);
            CHECK(!strata::poly::metal_dense_simt_k8_standalone_enabled());
            strata::poly::metal_dense_a10_set_override(-1);
        }
    }
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_metal_tier_precision_flags_and_log() {
    ScopedBroadOptOverride broad_off(0);
    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool is_a10) {
        MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = is_a10;
        return t;
    };

    const MetalHwTopo m1_16g        = make_topo( 8,  16, 13, false);
    const MetalHwTopo m4_pro_48g    = make_topo(20,  48, 16, false);
    const MetalHwTopo m4_10c_24g    = make_topo(10,  24, 16, false);
    const MetalHwTopo m3_10c_24g    = make_topo(10,  24, 15, false);
    const MetalHwTopo m4_16g        = make_topo(10,  16, 16, false);
    const MetalHwTopo m5_8c_16g     = make_topo( 8,  16, 17, true);
    const MetalHwTopo m5_10c_24g    = make_topo(10,  24, 17, true);
    const MetalHwTopo m5_10c_32g    = make_topo(10,  32, 17, true);
    const MetalHwTopo m5_20c_48g    = make_topo(20,  48, 17, true);
    const MetalHwTopo a10_40c_128g  = make_topo(40, 128, 17, true);
    const MetalHwTopo a11_64c_256g  = make_topo(64, 256, 18, true);
    const MetalHwTopo m5_pro_64g    = make_topo(20,  64, 17, true);
    const MetalHwTopo m5_ultra_256g = make_topo(64, 256, 17, true);

    const std::string kExpectedM5_16g =
        "df2_q4,df2_cb_q4,qsa_a10_fexp,prefill_a10_i8,gr_prefill_i8,gdn_v2_fp16_out,qsa_score_v3_u16";
    const std::string kExpectedM5_32g =
        "qsa_a10_fexp,prefill_a10_i8,gr_prefill_i8,gdn_v2_fp16_out,qsa_score_v3_u16";
    const std::string kExpectedA10 =
        "dense_a10_fast_math,df2_kv_fp16,qsa_a10_fexp,qsa_decode_u16,"
        "prefill_a10_i8,gr_prefill_i8,gdn_v2_fp16_out,qsa_score_v3_u16,df2_ctx_mpp";

    // Baseline / hard-boundary / apple9-base / autotune=off -> empty string
    CHECK(format_metal_tier_precision_flags(MetalTierDefaults{}).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m1_16g, true)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m4_pro_48g, true)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_20c_48g, true)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(a11_64c_256g, true)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m4_16g, false)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_8c_16g, false)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_pro_64g, false)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_ultra_256g, false)).empty());

    // apple9-stream-base: df2_q4 + df2_cb_q4;
    // apple9-m3-24g adds qsa_score_v3_u16 + qsa_score_m3_u16 (fallback; m3_bf16_f16 stays false);
    // apple9-m4-16g adds qsa_score_v3_u16 + qsa_score_m3_u16 (fallback) + m3_bf16_f16
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m3_10c_24g, false)).empty());
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m3_10c_24g, true)) ==
          "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16");
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m4_16g, true)) ==
          "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16,m3_bf16_f16");
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m4_10c_24g, true)) == "df2_q4,df2_cb_q4");

    // apple10-m5-16g and apple10-stream-base <= 24G vs 32G/36G
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_8c_16g, true)) == kExpectedM5_16g);
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_10c_24g, true)) == kExpectedM5_16g);
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_10c_32g, true)) == kExpectedM5_32g);

    // apple10-base-64g+ and apple10-ultra-96g+: exact Apple10 suite; apple10-64g+ adds Wave 1 m3_bf16_f16
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(a10_40c_128g, true)) == kExpectedA10);
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_pro_64g, true)) == kExpectedA10 + ",m3_bf16_f16");
    CHECK(format_metal_tier_precision_flags(metal_tier_defaults(m5_ultra_256g, true)) == kExpectedA10);

    // Single-flag isolation check including df2_ctx_mpp
    {
        MetalTierDefaults d{};
        d.df2_q4 = true;
        CHECK(format_metal_tier_precision_flags(d) == "df2_q4");
    }
    {
        MetalTierDefaults d{};
        d.df2_ctx_mpp = true;
        CHECK(format_metal_tier_precision_flags(d) == "df2_ctx_mpp");
    }
    {
        MetalTierDefaults d{};
        d.dense_a10_fast_math = true;
        d.qsa_a10_fexp = true;
        CHECK(format_metal_tier_precision_flags(d) == "dense_a10_fast_math,qsa_a10_fexp");
    }

    // Effective runtime precision flags: honor metal_optimize=false, force_m3=true, and env overrides.
    {
        const char* kEnvVars[] = {
            "STRATA_POLY_DF2_QUANT", "STRATA_POLY_DF2_CB_Q4", "STRATA_POLY_DF2_KV_FP16",
            "STRATA_METAL_DENSE_A10", "STRATA_METAL_DENSE_A10_FAST_MATH",
            "STRATA_METAL_QSA_A10_FAST", "STRATA_METAL_QSA_A10_FEXP",
            "STRATA_METAL_QSA_DECODE_U16", "STRATA_METAL_PREFILL_A10",
            "STRATA_METAL_GR_PREFILL_I8", "STRATA_METAL_GDN_V2_FP16_OUT",
            "STRATA_METAL_QSA_SCORE_V3", "STRATA_METAL_QSA_SCORE_M3_U16",
            "STRATA_METAL_DF2_CTX_MPP", "STRATA_METAL_M3_BF16_F16",
        };
        struct EnvGuard {
            const char* const* vars;
            size_t n;
            bool had[15]{};
            std::string saved[15];
            EnvGuard(const char* const* v, size_t cnt) : vars(v), n(cnt) {
                for (size_t i = 0; i < n; ++i) {
                    if (const char* cur = std::getenv(vars[i])) {
                        had[i] = true;
                        saved[i] = cur;
                    }
                    unsetenv(vars[i]);
                }
            }
            ~EnvGuard() {
                for (size_t i = 0; i < n; ++i) {
                    if (had[i]) setenv(vars[i], saved[i].c_str(), 1);
                    else unsetenv(vars[i]);
                }
            }
        } env_guard(kEnvVars, sizeof(kEnvVars) / sizeof(kEnvVars[0]));

        const MetalTierDefaults d_m3 = metal_tier_defaults(m3_10c_24g, true);
        const MetalTierDefaults d_m4 = metal_tier_defaults(m4_16g, true);
        const MetalTierDefaults d_m5_16g = metal_tier_defaults(m5_8c_16g, true);
        const MetalTierDefaults d_a10 = metal_tier_defaults(m5_pro_64g, true);
        const MetalTierDefaults d_a10_muse_pro =
            metal_tier_defaults(m5_pro_64g, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true);
        const MetalTierDefaults d_a10_muse_ultra =
            metal_tier_defaults(m5_ultra_256g, true, /*m3_broad_opt=*/false, /*is_muse_glimmer=*/true);
        const std::string kExpectedA10Muse =
            "dense_a10_fast_math,df2_kv_fp16,qsa_a10_fexp,qsa_decode_u16,qsa_score_v3_u16,df2_ctx_mpp";

        // Clean env + metal_optimize=true + m3_backend=false -> Metal 4 precision flags stay byte-identical on Apple10;
        // apple9-m3-24g and apple9-m4-16g report Metal 4 qsa_score_v3_u16 (suppressing shadowed fallback
        // qsa_score_m3_u16); m3_bf16_f16 stays false on apple9-m3-24g and strictly m3_backend=true on apple9-m4-16g.
        CHECK(format_effective_metal_precision_flags(d_m3, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m5_16g, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/false) ==
              kExpectedM5_16g);
        CHECK(format_effective_metal_precision_flags(d_a10, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/false) ==
              kExpectedA10);
        // MuseGlimmer on apple10-64g+ and apple10-ultra-96g+: lossless FP16 prefill hides prefill_a10_i8
        // (and its prefill_a10-gated sub-flags gr_prefill_i8 / gdn_v2_fp16_out) by default.
        for (const MetalTierDefaults& d_muse : {d_a10_muse_pro, d_a10_muse_ultra}) {
            const std::string eff_muse =
                format_effective_metal_precision_flags(d_muse, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/false);
            CHECK(eff_muse == kExpectedA10Muse);
            CHECK(eff_muse.find("prefill_a10_i8") == std::string::npos);
            CHECK(eff_muse.find("gr_prefill_i8") == std::string::npos);
            CHECK(eff_muse.find("gdn_v2_fp16_out") == std::string::npos);
        }
        // Explicit STRATA_METAL_PREFILL_A10=1 on Muse opts back into prefill_a10_i8 (Apple9 stays unaffected).
        setenv("STRATA_METAL_PREFILL_A10", "1", 1);
        CHECK(format_effective_metal_precision_flags(d_a10_muse_pro, true, false, false) == kExpectedA10);
        CHECK(format_effective_metal_precision_flags(d_a10_muse_ultra, true, false, false) == kExpectedA10);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false, false) ==
              "df2_q4,df2_cb_q4,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false, false) ==
              "df2_q4,df2_cb_q4,qsa_score_v3_u16");
        unsetenv("STRATA_METAL_PREFILL_A10");
        // On Metal 3 backend (m3_backend=true): m3_24g falls back to qsa_score_m3_u16 WITHOUT m3_bf16_f16;
        // m4_16g falls back to qsa_score_m3_u16 and includes m3_bf16_f16; apple10-64g+ includes m3_bf16_f16.
        CHECK(format_effective_metal_precision_flags(d_m3, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_m3, /*metal_optimize=*/true, /*force_m3=*/true, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16,m3_bf16_f16");
        CHECK(format_effective_metal_precision_flags(d_m4, /*metal_optimize=*/true, /*force_m3=*/true, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16,m3_bf16_f16");
        CHECK(format_effective_metal_precision_flags(d_a10, /*metal_optimize=*/true, /*force_m3=*/false, /*m3_backend=*/true) ==
              "df2_kv_fp16,m3_bf16_f16");
        CHECK(format_effective_metal_precision_flags(d_a10, /*metal_optimize=*/true, /*force_m3=*/true, /*m3_backend=*/true) ==
              "df2_kv_fp16,m3_bf16_f16");
        setenv("STRATA_METAL_M3_BF16_F16", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m4, true, false, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_a10, true, false, /*m3_backend=*/true) == "df2_kv_fp16");
        unsetenv("STRATA_METAL_M3_BF16_F16");
        // Disabling STRATA_METAL_QSA_SCORE_V3=0 reveals the Metal 3 fallback qsa_score_m3_u16 cleanly.
        setenv("STRATA_METAL_QSA_SCORE_V3", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        setenv("STRATA_METAL_QSA_SCORE_M3_U16", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4");
        CHECK(format_effective_metal_precision_flags(d_m3, true, false, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false, /*m3_backend=*/true) ==
              "df2_q4,df2_cb_q4,m3_bf16_f16");
        unsetenv("STRATA_METAL_QSA_SCORE_V3");
        CHECK(format_effective_metal_precision_flags(d_m3, true, false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false, /*m3_backend=*/false) ==
              "df2_q4,df2_cb_q4,qsa_score_v3_u16");
        unsetenv("STRATA_METAL_QSA_SCORE_M3_U16");

        // metal_optimize=false (--no-metal-optimize) -> empty on all tiers
        CHECK(format_effective_metal_precision_flags(d_m3, /*metal_optimize=*/false, /*force_m3=*/false).empty());
        CHECK(format_effective_metal_precision_flags(d_m4, /*metal_optimize=*/false, /*force_m3=*/false).empty());
        CHECK(format_effective_metal_precision_flags(d_m5_16g, /*metal_optimize=*/false, /*force_m3=*/false).empty());
        CHECK(format_effective_metal_precision_flags(d_a10, /*metal_optimize=*/false, /*force_m3=*/false).empty());

        // force_m3=true (STRATA_METAL_FORCE_M3=1): suppresses all Metal 4 MPP flags; keeps Metal 3 DF2 & M3 U16 flags
        CHECK(format_effective_metal_precision_flags(d_m3, /*metal_optimize=*/true, /*force_m3=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, /*metal_optimize=*/true, /*force_m3=*/true) ==
              "df2_q4,df2_cb_q4,qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_m5_16g, /*metal_optimize=*/true, /*force_m3=*/true) ==
              "df2_q4,df2_cb_q4");
        CHECK(format_effective_metal_precision_flags(d_a10, /*metal_optimize=*/true, /*force_m3=*/true) ==
              "df2_kv_fp16");

        // Explicit M3/M4 env rollback: STRATA_POLY_DF2_QUANT=q8_0, STRATA_POLY_DF2_CB_Q4=0,
        // STRATA_METAL_QSA_SCORE_V3=0, STRATA_METAL_QSA_SCORE_M3_U16=0
        setenv("STRATA_POLY_DF2_QUANT", "q8_0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false) == "df2_cb_q4,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false) == "df2_cb_q4,qsa_score_v3_u16");
        setenv("STRATA_POLY_DF2_CB_Q4", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false) == "qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false) == "qsa_score_v3_u16");
        setenv("STRATA_METAL_QSA_SCORE_V3", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false) == "qsa_score_m3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false) == "qsa_score_m3_u16");
        setenv("STRATA_METAL_QSA_SCORE_M3_U16", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false).empty());
        CHECK(format_effective_metal_precision_flags(d_m4, true, false).empty());
        unsetenv("STRATA_METAL_QSA_SCORE_V3");
        unsetenv("STRATA_METAL_QSA_SCORE_M3_U16");
        setenv("STRATA_POLY_DF2_QUANT", "q4_0", 1);
        CHECK(format_effective_metal_precision_flags(d_m3, true, false) == "df2_q4,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m4, true, false) == "df2_q4,qsa_score_v3_u16");
        unsetenv("STRATA_POLY_DF2_QUANT");
        unsetenv("STRATA_POLY_DF2_CB_Q4");

        // Explicit Apple10 env overrides: STRATA_POLY_DF2_KV_FP16=0, STRATA_METAL_DF2_CTX_MPP=0, STRATA_METAL_PREFILL_A10=0
        setenv("STRATA_POLY_DF2_KV_FP16", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_a10, true, /*force_m3=*/true).empty());
        setenv("STRATA_METAL_DF2_CTX_MPP", "0", 1);
        setenv("STRATA_METAL_PREFILL_A10", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_a10, true, /*force_m3=*/false) ==
              "dense_a10_fast_math,qsa_a10_fexp,qsa_decode_u16,qsa_score_v3_u16");
        CHECK(format_effective_metal_precision_flags(d_m5_16g, true, /*force_m3=*/false) ==
              "df2_q4,df2_cb_q4,qsa_a10_fexp,qsa_score_v3_u16");
    }

    // Exercise log_metal_hw_topo() across ALL profiles (baseline, apple9-base, apple9-stream-base,
    // apple9-m3-24g, apple9-m4-16g, apple10-stream-base, apple10-m5-16g, apple10-base-64g+,
    // apple10-64g+, apple10-ultra-96g+) plus optimize=off, force_m3=on, and autotune=off.
    const MetalHwTopo orig = hw_topo();
    for (const MetalHwTopo* t : {&m1_16g, &m4_pro_48g, &m4_10c_24g, &m3_10c_24g, &m4_16g,
                                 &m5_10c_24g, &m5_10c_32g, &m5_8c_16g, &a10_40c_128g,
                                 &m5_pro_64g, &m5_ultra_256g, &m5_20c_48g, &a11_64c_256g}) {
        set_hw_topo_override_for_test(t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        log_metal_hw_topo(/*metal_optimize=*/true);
        set_metal_muse_glimmer_override_for_test(1);
        log_metal_hw_topo(/*metal_optimize=*/true);
        set_metal_muse_glimmer_override_for_test(-1);
        log_metal_hw_topo(/*metal_optimize=*/false);
        set_metal_force_m3_override_for_test(1);
        log_metal_hw_topo(/*metal_optimize=*/true);
        set_metal_force_m3_override_for_test(-1);
        set_metal_autotune_override_for_test(0);
        log_metal_hw_topo(/*metal_optimize=*/true);
    }
    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_two_layer_option_a_and_leak_seals() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    // --- 1. Layer 1 Generalization SKUs ---
    // (1a) Apple10 HighRAM base: M5 Max 40c 64G / 128G, 32c 64G, 48c 64G -> "apple10-base-64g+"
    for (const MetalHwTopo& t : {make_topo(true, false, 17, 40, 64),
                                 make_topo(true, false, 17, 40, 128),
                                 make_topo(true, false, 17, 32, 64),
                                 make_topo(true, false, 17, 48, 64)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-base-64g+") == 0);
        const MetalTierDefaults d = metal_tier_defaults(t, true);
        check_all_tier_defaults_apple10_64g(d, /*ultra_96g=*/false, /*verified_l2=*/false);
        // SLC4 chunk limits stay baseline {16, 1} on Layer 1A base profiles (strictly Layer 2 Pro <96G only).
        const auto slc_unset = resolve_slc4_chunk_limits(t, true, nullptr, nullptr);
        CHECK(slc_unset.max_ec_gu == 16 && slc_unset.want_dn_k == 1);
        const auto slc = resolve_slc4_chunk_limits(t, true, "auto", nullptr);
        CHECK(slc.max_ec_gu == 16 && slc.want_dn_k == 1);
    }

    // (1b) Apple10 Stream base <= 24 GiB vs 32/36 GiB -> "apple10-stream-base"
    auto check_a10_stream_base = [&](const MetalHwTopo& t, bool expect_df2_q4) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-stream-base") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(d.skip_unused_mmq && d.qsa_topk_part_release && d.qsa_topk_decode_par &&
              d.radix_tail_mark && d.fast_topp);
        CHECK(d.end_read_swap_reclaim && d.kv_cold_io_threads == 24 && d.qsa_hk_qkv_overlap &&
              d.stream_warmup_rounds == 4 && d.step_bell);
        CHECK(d.df2_q4 == expect_df2_q4 && d.df2_cb_q4 == expect_df2_q4);
        CHECK(!d.df2_compact_head);
        CHECK(!d.mmq_sized_alloc && d.partial_auto_window == 0 && !d.gr_a10_v5 && !d.router_a10_v3 &&
              d.prefill_a10_moe_mode == 2);
        CHECK(d.prefill_a10 && d.gr_prefill_i8 && d.gr_prefill_i8_v2 && d.gdn_v2_fp16_out &&
              d.gdn_wy_v3 && d.qsa_prefill_v3 && d.qsa_prefill_v3_fast && d.qsa_score_v3 &&
              d.qsa_score_v4 && d.dense_i8_splitk_small_n);
        CHECK(d.dense_a10 && d.dense_a10_pad_arrive && d.dense_a10_tn32_hoist &&
              d.dense_a10_no_sk2_mode == 2 && d.dense_a10_q6k_v2_mode == 1 && d.dense_a10_bf16 &&
              d.a10_small_n_mode == 3 && d.gdn_a10_mode == 2 && d.gdn_commit_v2 &&
              d.gdn_a10_pad_head_done && d.qsa_a10_fast && d.qsa_a10_fexp && d.qsa_a10_merge_v2);
        CHECK(d.iq3_mma == (t.gpu_cores >= 16));
        // Clear all expected L1 fields and confirm zero leakage of L2 or HighRAM flags.
        d.skip_unused_mmq = d.qsa_topk_part_release = d.qsa_topk_decode_par = d.radix_tail_mark = d.fast_topp = false;
        d.end_read_swap_reclaim = d.qsa_hk_qkv_overlap = d.step_bell = false;
        d.kv_cold_io_threads = 0;
        d.stream_warmup_rounds = 0;
        d.df2_q4 = d.df2_cb_q4 = false;
        d.prefill_a10 = d.gr_prefill_i8 = d.gr_prefill_i8_v2 = d.gdn_v2_fp16_out = d.gdn_wy_v3 = false;
        d.qsa_prefill_v3 = d.qsa_prefill_v3_fast = d.qsa_score_v3 = d.qsa_score_v4 = d.dense_i8_splitk_small_n = false;
        d.dense_a10 = d.dense_a10_pad_arrive = d.dense_a10_tn32_hoist = d.dense_a10_bf16 = false;
        d.dense_a10_no_sk2_mode = d.dense_a10_q6k_v2_mode = d.a10_small_n_mode = 0;
        d.gdn_a10_mode = 1;
        d.gdn_commit_v2 = d.gdn_a10_pad_head_done = d.qsa_a10_fast = d.qsa_a10_fexp = d.qsa_a10_merge_v2 = false;
        d.iq3_mma = false;
        check_all_tier_defaults_baseline(d);
    };
    check_a10_stream_base(make_topo(true, false, 17, 10, 16), true);
    check_a10_stream_base(make_topo(true, false, 17, 10, 24), true);
    check_a10_stream_base(make_topo(true, false, 17, 10, 32), false);
    check_a10_stream_base(make_topo(true, false, 17, 16, 36), false);

    // (1c) Apple9 Stream base: M3 10c 16G, M4 10c 24G, M3 Pro 14c 18G -> "apple9-stream-base"
    for (const MetalHwTopo& t : {make_topo(false, false, 15, 10, 16),
                                 make_topo(false, false, 16, 10, 24),
                                 make_topo(false, false, 15, 14, 18)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-stream-base") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(d.skip_unused_mmq && d.qsa_topk_part_release && d.qsa_topk_decode_par &&
              d.radix_tail_mark && d.fast_topp);
        CHECK(d.end_read_swap_reclaim && d.kv_cold_io_threads == 24 && d.qsa_hk_qkv_overlap &&
              d.stream_warmup_rounds == 4 && d.step_bell && d.df2_q4 && d.df2_cb_q4 &&
              d.short_read_no_stage_max == 31 && d.scratch_sized_regrow);
        CHECK(!d.bell_card_rows && d.partial_auto_window == 0 && d.batch_df2_max_rows == 0 &&
              !d.mmq_sized_alloc && !d.end_read_stage_free && !d.end_read_unclamp &&
              !d.bco_warm_resume && !d.grow_fast_load);
    }

    // (1d) Apple9 Base-only: M4 Pro 20c 48G, M3 Max 40c 128G, M4 Max 32c 64G -> "apple9-base"
    for (const MetalHwTopo& t : {make_topo(false, false, 16, 20, 48),
                                 make_topo(false, false, 15, 40, 128),
                                 make_topo(false, false, 16, 32, 64)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-base") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(d.skip_unused_mmq && d.qsa_topk_part_release && d.qsa_topk_decode_par &&
              d.radix_tail_mark && d.fast_topp);
        d.skip_unused_mmq = d.qsa_topk_part_release = d.qsa_topk_decode_par = d.radix_tail_mark = d.fast_topp = false;
        check_all_tier_defaults_baseline(d);
    }

    // --- 2. Hard Boundaries strictly "baseline" (ALL OFF) ---
    const MetalHwTopo hard_baselines[] = {
        // Apple11 via is_apple11=true and/or gpu_gen=18
        make_topo(true,  true,  18, 12,  24),
        make_topo(true,  true,  18, 20,  64),
        make_topo(true,  true,  18, 64, 256),
        make_topo(true,  false, 18, 20,  64),
        make_topo(true,  true,  17, 20,  64),
        // Apple7/8 (M1/M2 including 64G/96G Max)
        make_topo(false, false, 13,  8,  16),
        make_topo(false, false, 13, 32,  64),
        make_topo(false, false, 14, 10,  24),
        make_topo(false, false, 14, 38,  96),
        // 48 GiB Apple10 Pro/Max (gap between <= 36 GiB stream and >= 64 GiB HighRAM)
        make_topo(true,  false, 17, 20,  48),
        make_topo(true,  false, 17, 32,  48),
        make_topo(true,  false, 17, 40,  48),
        // < 8 GPU cores across M3/M4/M5
        make_topo(false, false, 15,  7,  16),
        make_topo(false, false, 16,  7,  16),
        make_topo(true,  false, 17,  7,  16),
    };
    for (const MetalHwTopo& t : hard_baselines) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "baseline") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, true));
    }

    // --- 3. Leak-Seal & STRATA_METAL_AUTOTUNE=0 Rollback Verification ---
    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    strata::gpu::metal::set_optimize(true);

    const MetalHwTopo a10_8c_16g   = make_topo(true,  false, 17,  8,  16);
    const MetalHwTopo a10_10c_16g  = make_topo(true,  false, 17, 10,  16);
    const MetalHwTopo a10_16c_36g  = make_topo(true,  false, 17, 16,  36);
    const MetalHwTopo a10_20c_64g  = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo a10_40c_128g = make_topo(true,  false, 17, 40, 128);
    const MetalHwTopo a9_10c_16g   = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo a9_20c_48g   = make_topo(false, false, 16, 20,  48);
    const MetalHwTopo a9_7c_16g    = make_topo(false, false, 16,  7,  16);
    const MetalHwTopo a7_32c_64g   = make_topo(false, false, 13, 32,  64);
    const MetalHwTopo a11_12c_24g  = make_topo(true,  true,  18, 12,  24);
    const MetalHwTopo a11_20c_64g  = make_topo(true,  true,  18, 20,  64);
    const MetalHwTopo a11_64c_256g = make_topo(true,  true,  18, 64, 256);

    auto check_sealed_getters = [&](const MetalHwTopo& t, bool autotune_on,
                                    bool exp_a10_g17, bool exp_iq3_mma, bool exp_dedup_256,
                                    bool exp_a9_base, bool exp_iq4xs) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(autotune_on ? 1 : 0);
        set_m5_decode_for_test(-1);
        set_iq3_mma_for_test(-1);
        set_iq4xs_fast_for_test(-1);
        set_q8_decode_v2_for_test(-1, -1);
        set_gemm_auto_tile_mode(-1, false);
        set_gemm_splitk_mode(-1);
        strata::poly::set_qsa_merge_gate_q8_for_test(-1);
        strata::poly::q4_metal_qsa_score_simt_r_set_override(-1);

        if (parse_optional_bool_env("STRATA_METAL_GEMM_AUTO_TILE") < 0 &&
            parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE") < 0)
            CHECK(metal_gemm_auto_tile_active() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_GEMM_SPLITK") < 0) {
            const bool is_a11 = (t.is_apple11 || t.gpu_gen >= 18);
            CHECK(metal_gemm_splitk_active() == (autotune_on && !is_a11));
        }
        if (parse_optional_bool_env("STRATA_METAL_M5_DECODE") < 0)
            CHECK(metal_m5_decode_enabled() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_IQ3_MMA") < 0)
            CHECK(metal_iq3_mma_enabled() == (autotune_on && exp_iq3_mma));
        if (parse_optional_bool_env("STRATA_METAL_Q8_KS4") < 0)
            CHECK(metal_q8_ks4_enabled() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_Q8_DECODE_V2") < 0)
            CHECK(metal_q8_decode_v2_enabled() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_DEDUP_256") < 0)
            CHECK(metal_dedup_max_count() == ((autotune_on && exp_dedup_256) ? 256 : 64));
        if (!std::getenv("STRATA_METAL_Q568_K1") || !*std::getenv("STRATA_METAL_Q568_K1"))
            CHECK(metal_q568_k1_mode() == ((autotune_on && exp_a10_g17) ? 2 : 0));
        if (!std::getenv("STRATA_METAL_MULR16") || !*std::getenv("STRATA_METAL_MULR16"))
            CHECK(metal_mulr16_mode() == ((autotune_on && exp_a10_g17) ? 1 : 0));
        CHECK(auto_moe_mpp(t, true) == (autotune_on && exp_a10_g17));
        CHECK(!auto_moe_mpp(t, false));
        if (parse_optional_bool_env("STRATA_METAL_GR_FUSED") < 0)
            CHECK(strata::poly::q4_metal_gr_fused_enabled() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_PARALLEL_WAVES") < 0)
            CHECK(strata::poly::q4_metal_parallel_waves_enabled() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_FUSED_EPILOGUE") < 0)
            CHECK(strata::poly::q4_metal_fused_epilogue_enabled() == (autotune_on && exp_a10_g17));
        if (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_SIMT_R") < 0)
            CHECK(strata::poly::q4_metal_qsa_score_simt_r_enabled() == (autotune_on && exp_a9_base));
        if (parse_optional_bool_env("STRATA_METAL_QSA_MERGE_GATE_Q8") < 0 &&
            parse_optional_bool_env("STRATA_METAL_M5_DECODE") < 0)
            CHECK(strata::poly::q4_metal_qsa_merge_gate_q8_enabled() ==
                  (autotune_on && (exp_a10_g17 || exp_a9_base)));
        if (parse_optional_bool_env("STRATA_METAL_IQ4XS_FAST") < 0)
            CHECK(metal_iq4xs_fast_enabled() == (autotune_on && exp_iq4xs));

        // df2_gemm_q8_kernel_name: pure selector checks across gen17, Apple9 base, Apple11, M1/M2, autotune=0
        const char* k8192 = df2_gemm_q8_kernel_name(t, t.host_ram_bytes, -1, autotune_on, true,
                                                    8, 2048, 8192, true);
        const char* k2048 = df2_gemm_q8_kernel_name(t, t.host_ram_bytes, -1, autotune_on, true,
                                                    8, 2048, 2048, true);
        const bool exp_df2_mma64 = autotune_on && (exp_a10_g17 || exp_a9_base);
        const bool exp_df2_mma32 = autotune_on && exp_a9_base;
        CHECK(std::strcmp(k8192, exp_df2_mma64 ? "df2_gemm_q8_mma64" : "df2_gemm_q8_2") == 0);
        CHECK(std::strcmp(k2048, exp_df2_mma32 ? "df2_gemm_q8_mma32" : "df2_gemm_q8_2") == 0);
    };

    for (bool at : {true, false}) {
        //                                       a10g17 iq3    dedup  a9base iq4xs
        check_sealed_getters(a10_8c_16g,   at,   true,  false, false, false, false);
        check_sealed_getters(a10_10c_16g,  at,   true,  false, false, false, false);
        check_sealed_getters(a10_16c_36g,  at,   true,  true,  true,  false, true);
        check_sealed_getters(a10_20c_64g,  at,   true,  true,  true,  false, true);
        check_sealed_getters(a10_40c_128g, at,   true,  true,  true,  false, true);
        check_sealed_getters(a9_10c_16g,   at,   false, false, false, true,  true);
        check_sealed_getters(a9_20c_48g,   at,   false, false, true,  true,  true);
        check_sealed_getters(a9_7c_16g,    at,   false, false, false, false, false);
        check_sealed_getters(a7_32c_64g,   at,   false, false, false, false, false);
        check_sealed_getters(a11_12c_24g,  at,   false, false, false, false, false);
        check_sealed_getters(a11_20c_64g,  at,   false, false, false, false, false);
        check_sealed_getters(a11_64c_256g, at,   false, false, false, false, false);
    }

    // Explicit test overrides for GEMM_AUTO_TILE & GEMM_SPLITK on Apple11 + optimize=false guard on splitk.
    set_hw_topo_override_for_test(&a11_12c_24g);
    set_metal_autotune_override_for_test(1);
    set_gemm_auto_tile_mode(1, false);
    CHECK(metal_gemm_auto_tile_active());
    set_gemm_auto_tile_mode(0, false);
    CHECK(!metal_gemm_auto_tile_active());
    set_gemm_auto_tile_mode(-1, false);
    set_gemm_splitk_mode(1);
    CHECK(metal_gemm_splitk_active());
    strata::gpu::metal::set_optimize(false);
    CHECK(!metal_gemm_splitk_active());
    strata::gpu::metal::set_optimize(true);
    set_gemm_splitk_mode(-1);

    // Explicit env=1 on Apple11 still uses the Apple10 mma64 threshold (8192 -> mma64, 2048 -> _2).
    CHECK(std::strcmp(df2_gemm_q8_kernel_name(a11_64c_256g, 256 * GiB, 1, false, true, 8, 2048, 8192, true),
                      "df2_gemm_q8_mma64") == 0);
    CHECK(std::strcmp(df2_gemm_q8_kernel_name(a11_64c_256g, 256 * GiB, 1, false, true, 8, 2048, 2048, true),
                      "df2_gemm_q8_2") == 0);

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    set_m5_decode_for_test(-1);
    set_iq3_mma_for_test(-1);
    set_iq4xs_fast_for_test(-1);
    set_q8_decode_v2_for_test(-1, -1);
    set_gemm_auto_tile_mode(-1, false);
    set_gemm_splitk_mode(-1);
    strata::poly::set_qsa_merge_gate_q8_for_test(-1);
    strata::poly::q4_metal_qsa_score_simt_r_set_override(-1);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_fast_load_auto_tier_matrix() {
    // Explicit synthetic MetalHwTopo fixtures (zero live-host dependence) verifying
    // fast_load_auto activation strictly on verified apple9-m4-16g, apple9-m3-24g,
    // apple10-m5-16g, and apple10 HighRAM tiers, zero cross-tier extrapolation to
    // unmeasured tiers, and STRATA_METAL_AUTOTUNE=0 rollback.
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](int gpu_gen, bool is_apple10, bool is_apple11, int gpu_cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.gpu_gen = gpu_gen;
        t.is_apple10 = is_apple10;
        t.is_apple11 = is_apple11;
        t.gpu_cores = gpu_cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    // Verified apple9-m4-16g (gen=16, !apple10, 10c, 16 GiB): ON with autotune, OFF when autotune=false.
    const MetalHwTopo m4_16g = make_topo(16, false, false, 10, 16);
    CHECK(std::strcmp(metal_tier_profile_name(m4_16g, true), "apple9-m4-16g") == 0);
    CHECK(metal_tier_defaults(m4_16g, true).fast_load_auto);
    CHECK(!metal_tier_defaults(m4_16g, false).fast_load_auto);

    // Verified apple9-m3-24g (gen=15, !apple10, 8..10c, > 18..<= 24 GiB): ON with autotune, OFF when autotune=false.
    for (const MetalHwTopo& t : {make_topo(15, false, false,  8, 24),
                                 make_topo(15, false, false, 10, 24)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-m3-24g") == 0);
        const MetalTierDefaults d_on = metal_tier_defaults(t, true);
        CHECK(d_on.fast_load_auto);
        CHECK(d_on.disk_kv_direct_mount);
        CHECK(d_on.aimd_uma);
        const MetalTierDefaults d_off = metal_tier_defaults(t, false);
        CHECK(!d_off.fast_load_auto);
        CHECK(!d_off.disk_kv_direct_mount);
        CHECK(!d_off.aimd_uma);
    }

    // Verified apple10-m5-16g (gen=17, apple10, 8c, 16 GiB): ON with autotune, OFF when autotune=false.
    const MetalHwTopo m5_8c_16g = make_topo(17, true, false, 8, 16);
    CHECK(std::strcmp(metal_tier_profile_name(m5_8c_16g, true), "apple10-m5-16g") == 0);
    CHECK(metal_tier_defaults(m5_8c_16g, true).fast_load_auto);
    CHECK(!metal_tier_defaults(m5_8c_16g, false).fast_load_auto);

    // Verified apple10-64g+ and apple10-ultra-96g+: unchanged ON with autotune, OFF when autotune=false.
    const MetalHwTopo m5_pro_64g    = make_topo(17, true, false, 20,  64);
    const MetalHwTopo m5_ultra_96g  = make_topo(17, true, false, 48,  96);
    const MetalHwTopo m5_ultra_256g = make_topo(17, true, false, 64, 256);
    for (const MetalHwTopo& t : {m5_pro_64g, m5_ultra_96g, m5_ultra_256g}) {
        CHECK(metal_tier_defaults(t, true).fast_load_auto);
        CHECK(!metal_tier_defaults(t, false).fast_load_auto);
    }

    // Non-verified / other streaming & unmeasured tiers MUST keep fast_load_auto == false:
    // apple9-stream-base (M3 16G, M3 18G, M3 Pro 14c 24G, M4 24G), unmeasured Apple9 32G/Pro/Max,
    // Apple7/8, unmeasured Apple10 10c 16G/32G / 20c 32G/48G, and Apple11.
    const MetalHwTopo must_be_off[] = {
        make_topo(15, false, false,  8,  16),  // unmeasured Apple9 M3 16G (8c, apple9-stream-base)
        make_topo(15, false, false, 10,  16),  // unmeasured Apple9 M3 16G (10c, apple9-stream-base)
        make_topo(15, false, false, 10,  18),  // unmeasured Apple9 M3 18G boundary (apple9-stream-base)
        make_topo(15, false, false, 14,  24),  // unmeasured Apple9 M3 Pro 14c 24G (apple9-stream-base)
        make_topo(16, false, false, 10,  24),  // unmeasured Apple9 M4 24G (apple9-stream-base)
        make_topo(16, false, false, 10,  32),  // unmeasured Apple9 32G (apple9-base)
        make_topo(16, false, false, 20,  36),  // unmeasured Apple9 M4 Pro 36G (apple9-base)
        make_topo(16, false, false, 20,  48),  // unmeasured Apple9 M4 Pro 48G (apple9-base)
        make_topo(16, false, false, 32,  64),  // unmeasured Apple9 M4 Max 64G (apple9-base)
        make_topo(15, false, false, 40, 128),  // unmeasured Apple9 M3 Max 128G (apple9-base)
        make_topo(13, false, false,  8,  16),  // Apple7 M1 16G (baseline)
        make_topo(14, false, false, 10,  24),  // Apple8 M2 24G (baseline)
        make_topo(17,  true, false, 10,  16),  // unmeasured Apple10 10c 16G (apple10-stream-base)
        make_topo(17,  true, false, 10,  32),  // unmeasured Apple10 10c 32G (apple10-stream-base)
        make_topo(17,  true, false, 20,  32),  // unmeasured Apple10 20c 32G (baseline)
        make_topo(17,  true, false, 20,  48),  // unmeasured Apple10 20c 48G (baseline)
        make_topo(18,  true,  true, 20,  64),  // unmeasured Apple11 (baseline)
    };
    for (const MetalHwTopo& t : must_be_off) {
        CHECK(!metal_tier_defaults(t, true).fast_load_auto);
        CHECK(!metal_tier_defaults(t, false).fast_load_auto);
    }
}

void test_planar_moe_n16_policy_matrix() {
    ScopedBroadOptOverride broad_off(0);
    using strata::poly::metal_planar_moe_n16_allowed;
    using strata::poly::metal_planar_moe_n16_enabled;
    using strata::poly::metal_planar_moe_n16_flag_on;
    using strata::poly::metal_planar_moe_n16_midbatch_flag_on;
    using strata::poly::metal_planar_moe_n16_mode;
    using strata::poly::metal_planar_moe_n16_set_override;

    struct N16PolicyGuard {
        bool had_q6k = false;
        std::string saved_q6k;
        N16PolicyGuard() {
            if (const char* v = std::getenv("STRATA_METAL_PLANAR_Q6K")) {
                had_q6k = true;
                saved_q6k = v;
            }
            unsetenv("STRATA_METAL_PLANAR_Q6K");
        }
        ~N16PolicyGuard() {
            set_mm_backend_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
            set_metal_autotune_override_for_test(-1);
            metal_planar_moe_n16_set_override(-1);
            if (had_q6k) setenv("STRATA_METAL_PLANAR_Q6K", saved_q6k.c_str(), 1);
            else unsetenv("STRATA_METAL_PLANAR_Q6K");
        }
    } guard;

    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo pro_64g_tiers[] = {
        make_topo(true, false, 17, 16, 64),  // Apple10 Pro 16c 64 GiB
        make_topo(true, false, 17, 20, 64),  // Apple10 Pro 20c 64 GiB
        make_topo(true, false, 17, 24, 64),  // Apple10 Pro 24c 64 GiB
        make_topo(true, false, 17, 20, 96),  // Apple10 Pro 20c 96 GiB
    };

    const MetalHwTopo ultra_96g_tiers[] = {
        make_topo(true, false, 17, 48,  96),  // Apple10 Ultra 48c 96 GiB
        make_topo(true, false, 17, 64, 256),  // Apple10 Ultra 64c 256 GiB
        make_topo(true, false, 17, 80, 256),  // Apple10 Ultra 80c 256 GiB
    };

    const MetalHwTopo non_pro_tiers[] = {
        make_topo(false, false, 13,  8,  16),  // Apple7 M1 16 GiB
        make_topo(false, false, 14, 10,  24),  // Apple8 M2 24 GiB
        make_topo(false, false, 15, 10,  24),  // Apple9 M3 24 GiB
        make_topo(false, false, 16, 10,  16),  // Apple9 M4 16 GiB
        make_topo(false, false, 16, 20,  48),  // Apple9 M4 Pro 48 GiB
        make_topo(true,  false, 17,  8,  16),  // Apple10 M5 8c 16 GiB
        make_topo(true,  false, 17, 10,  16),  // Apple10 M5 10c 16 GiB
        make_topo(true,  false, 17, 10,  64),  // Apple10 Base 10c 64 GiB
        make_topo(true,  false, 17, 20,  48),  // Apple10 Pro 20c 48 GiB (< 64 GiB)
        make_topo(true,  false, 17, 40, 128),  // Apple10 Max 40c 128 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 48,  64),  // Apple10 48c 64 GiB (< 96 GiB)
        make_topo(true,  true,  18, 20,  64),  // Apple11 20c 64 GiB
        make_topo(true,  true,  18, 64, 256),  // Apple11 64c 256 GiB
    };

    const bool has_m4 = (mm_backend() == MmBackend::Metal4Mpp);
    const int env_raw = parse_optional_bool_env("STRATA_METAL_PLANAR_MOE_N16");

    // 1. Declarative tier defaults (synthetic fixtures, host-independent):
    //    - apple10-64g+ (Pro): planar_moe_n16=true, planar_moe_n16_midbatch=false
    //    - apple10-ultra-96g+ (Ultra): planar_moe_n16=true, planar_moe_n16_midbatch=true
    //    - autotune=0 and ALL other tiers: both strictly false.
    for (const MetalHwTopo& t : pro_64g_tiers) {
        CHECK(metal_tier_defaults(t, true).planar_moe_n16);
        CHECK(!metal_tier_defaults(t, true).planar_moe_n16_midbatch);
        CHECK(!metal_tier_defaults(t, false).planar_moe_n16);
        CHECK(!metal_tier_defaults(t, false).planar_moe_n16_midbatch);
    }
    for (const MetalHwTopo& t : ultra_96g_tiers) {
        CHECK(metal_tier_defaults(t, true).planar_moe_n16);
        CHECK(metal_tier_defaults(t, true).planar_moe_n16_midbatch);
        CHECK(!metal_tier_defaults(t, false).planar_moe_n16);
        CHECK(!metal_tier_defaults(t, false).planar_moe_n16_midbatch);
    }
    for (const MetalHwTopo& t : non_pro_tiers) {
        CHECK(!metal_tier_defaults(t, true).planar_moe_n16);
        CHECK(!metal_tier_defaults(t, true).planar_moe_n16_midbatch);
        CHECK(!metal_tier_defaults(t, false).planar_moe_n16);
        CHECK(!metal_tier_defaults(t, true, true).planar_moe_n16);
    }

    // 2. Runtime policy when env is unset and override=-1:
    //    - apple10-64g+ + autotune=1: mode == (has_m4 ? 1 : 0), midbatch == false.
    //    - apple10-ultra-96g+ + autotune=1: mode == (has_m4 ? 2 : 0), midbatch == has_m4.
    //    - autotune=0, FORCE_M3=1, non-Metal4Mpp, or explicit STRATA_METAL_PLANAR_Q6K=moe: all 0/false.
    //    - ALL other tiers: all 0/false for both autotune=0 and autotune=1.
    metal_planar_moe_n16_set_override(-1);
    set_metal_force_m3_override_for_test(-1);
    if (env_raw < 0) {
        for (const MetalHwTopo& t : pro_64g_tiers) {
            set_hw_topo_override_for_test(&t);
            set_metal_autotune_override_for_test(1);
            CHECK(metal_planar_moe_n16_mode() == (has_m4 ? 1 : 0));
            CHECK(metal_planar_moe_n16_flag_on() == has_m4);
            CHECK(!metal_planar_moe_n16_midbatch_flag_on());
            CHECK(metal_planar_moe_n16_enabled() == has_m4);
            CHECK(metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false) == has_m4);

            // Explicit STRATA_METAL_PLANAR_Q6K=moe yields the implicit tier default; other values do not.
            for (const char* q6k_moe : {"moe", "MOE", "Moe"}) {
                setenv("STRATA_METAL_PLANAR_Q6K", q6k_moe, 1);
                CHECK(!metal_planar_moe_n16_flag_on());
                CHECK(!metal_planar_moe_n16_enabled());
                CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
            }
            for (const char* q6k_other : {"all", "head", "1", "0"}) {
                setenv("STRATA_METAL_PLANAR_Q6K", q6k_other, 1);
                CHECK(metal_planar_moe_n16_flag_on() == has_m4);
                CHECK(metal_planar_moe_n16_enabled() == has_m4);
            }
            unsetenv("STRATA_METAL_PLANAR_Q6K");

            // FORCE_M3=1 disables flag_on(), enabled(), and allowed() cleanly.
            set_metal_force_m3_override_for_test(1);
            CHECK(!metal_planar_moe_n16_flag_on());
            CHECK(!metal_planar_moe_n16_enabled());
            CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
            set_metal_force_m3_override_for_test(-1);

            // Non-Metal4Mpp backends disable flag_on(), enabled(), and allowed() cleanly.
            for (int be : {int(MmBackend::Metal3Simdgroup), int(MmBackend::None)}) {
                set_mm_backend_for_test(be);
                CHECK(!metal_planar_moe_n16_flag_on());
                CHECK(!metal_planar_moe_n16_enabled());
                CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
            }
            set_mm_backend_for_test(-1);

            // STRATA_METAL_AUTOTUNE=0 atomic rollback.
            set_metal_autotune_override_for_test(0);
            CHECK(!metal_tier_defaults_now().planar_moe_n16);
            CHECK(!metal_planar_moe_n16_flag_on());
            CHECK(!metal_planar_moe_n16_enabled());
            CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
        }

        for (const MetalHwTopo& t : ultra_96g_tiers) {
            set_hw_topo_override_for_test(&t);
            set_metal_autotune_override_for_test(1);
            CHECK(metal_planar_moe_n16_mode() == (has_m4 ? 2 : 0));
            CHECK(metal_planar_moe_n16_flag_on() == has_m4);
            CHECK(metal_planar_moe_n16_midbatch_flag_on() == has_m4);
            CHECK(metal_planar_moe_n16_enabled() == has_m4);
            CHECK(metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false) == has_m4);

            setenv("STRATA_METAL_PLANAR_Q6K", "moe", 1);
            CHECK(metal_planar_moe_n16_mode() == 0);
            unsetenv("STRATA_METAL_PLANAR_Q6K");

            set_metal_force_m3_override_for_test(1);
            CHECK(metal_planar_moe_n16_mode() == 0);
            set_metal_force_m3_override_for_test(-1);

            set_metal_autotune_override_for_test(0);
            CHECK(metal_planar_moe_n16_mode() == 0);
        }

        for (const MetalHwTopo& t : non_pro_tiers) {
            set_hw_topo_override_for_test(&t);
            for (int at : {0, 1}) {
                set_metal_autotune_override_for_test(at);
                CHECK(!metal_tier_defaults_now().planar_moe_n16);
                CHECK(metal_planar_moe_n16_mode() == 0);
                CHECK(!metal_planar_moe_n16_flag_on());
                CHECK(!metal_planar_moe_n16_midbatch_flag_on());
                CHECK(!metal_planar_moe_n16_enabled());
                CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
            }
        }
    }

    // 3. Explicit override=0 stays OFF everywhere including apple10-64g+ and apple10-ultra-96g+ + autotune=1.
    metal_planar_moe_n16_set_override(0);
    set_metal_autotune_override_for_test(1);
    for (const MetalHwTopo& t : ultra_96g_tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(metal_planar_moe_n16_mode() == 0);
        CHECK(!metal_planar_moe_n16_flag_on());
        CHECK(!metal_planar_moe_n16_midbatch_flag_on());
        CHECK(!metal_planar_moe_n16_enabled());
    }
    for (const MetalHwTopo& t : pro_64g_tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(!metal_planar_moe_n16_flag_on());
        CHECK(!metal_planar_moe_n16_enabled());
        CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
    }
    for (const MetalHwTopo& t : non_pro_tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(!metal_planar_moe_n16_flag_on());
        CHECK(!metal_planar_moe_n16_enabled());
        CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
    }

    // 4. Explicit override=1: works on any Apple10 with Metal 4 MPP + !force_m3
    //    (and takes precedence over explicit STRATA_METAL_PLANAR_Q6K=moe).
    metal_planar_moe_n16_set_override(1);
    CHECK(metal_planar_moe_n16_flag_on());
    setenv("STRATA_METAL_PLANAR_Q6K", "moe", 1);
    CHECK(metal_planar_moe_n16_flag_on());
    set_hw_topo_override_for_test(&pro_64g_tiers[1]);
    CHECK(metal_planar_moe_n16_enabled() == (has_m4 && !metal_force_m3_enabled()));
    unsetenv("STRATA_METAL_PLANAR_Q6K");
    for (const MetalHwTopo& t : pro_64g_tiers) {
        set_hw_topo_override_for_test(&t);
        const bool want = has_m4 && !metal_force_m3_enabled();
        CHECK(metal_planar_moe_n16_enabled() == want);
        CHECK(metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false) == want);
    }
    for (const MetalHwTopo& t : non_pro_tiers) {
        set_hw_topo_override_for_test(&t);
        const bool want = t.is_apple10 && has_m4 && !metal_force_m3_enabled();
        CHECK(metal_planar_moe_n16_enabled() == want);
        CHECK(metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false) == want);
    }

    // 5. Individual safety guard rejections on Apple10 + force_m3 rollback.
    const MetalHwTopo a10_64 = make_topo(true, false, 17, 20, 64);
    set_hw_topo_override_for_test(&a10_64);
    CHECK(!metal_planar_moe_n16_allowed(false, true, false, false, true, true, true, false, false));  // !metal_optimize
    CHECK(!metal_planar_moe_n16_allowed(true, false, false, false, true, true, true, false, false));  // !all_cached
    CHECK(!metal_planar_moe_n16_allowed(true, true, true,  false, true, true, true, false, false));   // dense_requant
    CHECK(!metal_planar_moe_n16_allowed(true, true, false, true,  true, true, true, false, false));   // is_split
    CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, false, true, true, false, false));  // !big_ram_ok
    CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, false, true, false, false));  // !moe_a10_ok
    CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, false, false, false));  // !moe_mpp_a10_ok
    CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true,  true,  false));  // has_sme_runner

    set_metal_force_m3_override_for_test(1);
    CHECK(!metal_planar_moe_n16_enabled());
    CHECK(!metal_planar_moe_n16_allowed(true, true, false, false, true, true, true, false, false));
}

void test_metal3_broad_capability_decoupling() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct BroadGuard {
        ~BroadGuard() {
            set_metal_m3_bf16_f16_for_test(-1);
            set_metal_gdn_wy_m3_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    // 1. STRATA_METAL_M3_BROAD_OPT default OFF + test override 0/1/-1.
    set_metal_m3_broad_opt_override_for_test(-1);
    const int broad_env_tri = parse_optional_bool_env("STRATA_METAL_M3_BROAD_OPT");
    const bool expected_broad_env = (broad_env_tri == 1);
    CHECK(metal_m3_broad_opt_enabled() == expected_broad_env);
    if (broad_env_tri < 0) CHECK(!metal_m3_broad_opt_enabled());
    set_metal_m3_broad_opt_override_for_test(1);
    CHECK(metal_m3_broad_opt_enabled());
    set_metal_m3_broad_opt_override_for_test(0);
    CHECK(!metal_m3_broad_opt_enabled());
    set_metal_m3_broad_opt_override_for_test(-1);
    CHECK(metal_m3_broad_opt_enabled() == expected_broad_env);

    // Synthetic topologies spanning Apple7/8/9/10/11, unknown arch, and low-core boundaries.
    const MetalHwTopo m1_air_7c_8g   = make_topo(false, false, 13,  7,   8);
    const MetalHwTopo m2_10c_24g     = make_topo(false, false, 14, 10,  24);
    const MetalHwTopo m2_10c_32g     = make_topo(false, false, 14, 10,  32);
    const MetalHwTopo m1_pro_14c_32g = make_topo(false, false, 13, 14,  32);
    const MetalHwTopo m2_pro_16c_32g = make_topo(false, false, 14, 16,  32);
    const MetalHwTopo m1_max_32c_64g = make_topo(false, false, 13, 32,  64);
    const MetalHwTopo m2_max_38c_96g = make_topo(false, false, 14, 38,  96);
    const MetalHwTopo m2_ult_76c_192g= make_topo(false, false, 14, 76, 192);
    const MetalHwTopo m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo m3_10c_24g     = make_topo(false, false, 15, 10,  24);
    const MetalHwTopo m4_pro_20c_48g = make_topo(false, false, 16, 20,  48);
    const MetalHwTopo m3_max_40c_128g= make_topo(false, false, 15, 40, 128);
    const MetalHwTopo m5_8c_16g      = make_topo(true,  false, 17,  8,  16);
    const MetalHwTopo m5_20c_48g     = make_topo(true,  false, 17, 20,  48);
    const MetalHwTopo m5_pro_20c_64g = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo m5_ult_64c_256g= make_topo(true,  false, 17, 64, 256);
    const MetalHwTopo a11_12c_24g    = make_topo(true,  true,  18, 12,  24);
    const MetalHwTopo a11_20c_64g    = make_topo(true,  true,  18, 20,  64);
    const MetalHwTopo a11_64c_256g   = make_topo(true,  true,  18, 64, 256);
    const MetalHwTopo a11_flag_g17   = make_topo(true,  true,  17, 20,  64);
    const MetalHwTopo a11_gen18_nof  = make_topo(true,  false, 18, 20,  64);
    const MetalHwTopo unknown_arch   = make_topo(false, false,  0, 32,  64);
    const MetalHwTopo m1_6c_16g      = make_topo(false, false, 13,  6,  16);
    const MetalHwTopo m3_7c_16g      = make_topo(false, false, 15,  7,  16);
    const MetalHwTopo m4_7c_16g      = make_topo(false, false, 16,  7,  16);
    const MetalHwTopo m5_7c_16g      = make_topo(true,  false, 17,  7,  16);

    // 2. Zero-change baseline check with m3_broad_opt = false.
    for (const MetalHwTopo& t : {m1_air_7c_8g, m1_max_32c_64g, m2_pro_16c_32g, m2_ult_76c_192g,
                                 m5_20c_48g, a11_12c_24g, a11_64c_256g}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true, false), "baseline") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, true, false));
    }
    for (const MetalHwTopo& t : {m4_10c_16g, m5_pro_20c_64g}) {
        const MetalTierDefaults d = metal_tier_defaults(t, true, false);
        CHECK(d.m3_bf16_f16 && d.gdn_wy_m3);
    }
    {
        const MetalTierDefaults d = metal_tier_defaults(m3_10c_24g, true, false);
        CHECK(!d.m3_bf16_f16 && d.gdn_wy_m3);
    }
    for (const MetalHwTopo& t : {m3_max_40c_128g, m5_8c_16g, m5_ult_64c_256g}) {
        const MetalTierDefaults d = metal_tier_defaults(t, true, false);
        CHECK(!d.m3_bf16_f16 && !d.gdn_wy_m3);
    }

    auto verify_and_clear_common_zero_vram = [](MetalTierDefaults& d) {
        CHECK(d.skip_unused_mmq && d.qsa_topk_part_release && d.qsa_topk_decode_par &&
              d.radix_tail_mark && d.fast_topp);
        d.skip_unused_mmq = false;
        d.qsa_topk_part_release = false;
        d.qsa_topk_decode_par = false;
        d.radix_tail_mark = false;
        d.fast_topp = false;
    };
    auto verify_and_clear_m3_highram_system = [](MetalTierDefaults& d) {
        CHECK(d.fast_load_auto && d.full_graph && d.prefix_zero_copy && d.align_cache_every);
        CHECK(d.df2_conv_vec && d.df2_kv_fp16 && d.df2_select_fast && d.bf16_gemv_wide);
        CHECK(d.batch_df2 && d.batch_adapt_budget && d.batch_df2_adapt_nd && d.batch_budget_waterfill);
        CHECK(d.bco_fuse_first_step && d.bco_df2_taps && d.pack_head_batch && d.pack_qsa_par);
        CHECK(d.copy_seq_batch && d.copy_seq_df2_batch && d.df2_attn_batch && d.batch_overlap);
        CHECK(d.batch_mini_tree && d.batch_mini_tree_m == 5 && d.batch_idx_seqs);
        CHECK(d.batch_df2_in_prefill && d.batch_df2_single_in_prefill && d.pack_head_nvfp4 && d.pack_head_cow_par);
        d.fast_load_auto = false;
        d.full_graph = false;
        d.prefix_zero_copy = false;
        d.align_cache_every = false;
        d.df2_conv_vec = false;
        d.df2_kv_fp16 = false;
        d.df2_select_fast = false;
        d.bf16_gemv_wide = false;
        d.batch_df2 = false;
        d.batch_adapt_budget = false;
        d.batch_df2_adapt_nd = false;
        d.batch_budget_waterfill = false;
        d.bco_fuse_first_step = false;
        d.bco_df2_taps = false;
        d.pack_head_batch = false;
        d.pack_qsa_par = false;
        d.copy_seq_batch = false;
        d.copy_seq_df2_batch = false;
        d.df2_attn_batch = false;
        d.batch_overlap = false;
        d.batch_mini_tree = false;
        d.batch_idx_seqs = false;
        d.batch_df2_in_prefill = false;
        d.batch_df2_single_in_prefill = false;
        d.pack_head_nvfp4 = false;
        d.pack_head_cow_par = false;
    };

    // 3. Broad opt-in (m3_broad_opt = true, autotune = true):
    // (3a) Apple7/8 streaming: M1 Air 7c 8G / M2 10c 24G -> "m3-broad-stream"
    for (const MetalHwTopo& t : {m1_air_7c_8g, m2_10c_24g}) {
        CHECK(is_apple7_8_gen(t) && is_apple7_8_base_tier(t) && is_apple7_8_stream_base_tier(t));
        CHECK(is_metal3_broad_eligible(t) && !is_metal3_broad_highram_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true, true), "m3-broad-stream") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true, true);
        CHECK(!d.full_graph && !d.batch_df2 && !d.prefix_zero_copy && !d.df2_kv_fp16 &&
              !d.dense_a10 && !d.prefill_a10 && !d.df2_a10 && !d.df2_q8_v2);
        verify_and_clear_common_zero_vram(d);
        CHECK(d.fast_load_auto && d.bco_warm_resume && d.m3_bf16_f16 && d.gdn_wy_m3);
        CHECK(d.end_read_swap_reclaim && d.kv_cold_io_threads == 24 && d.qsa_hk_qkv_overlap &&
              d.stream_warmup_rounds == 4 && d.step_bell && d.df2_q4 && d.df2_cb_q4 &&
              d.short_read_no_stage_max == 31 && d.scratch_sized_regrow);
        d.fast_load_auto = false;
        d.bco_warm_resume = false;
        d.m3_bf16_f16 = false;
        d.gdn_wy_m3 = false;
        d.end_read_swap_reclaim = false;
        d.kv_cold_io_threads = 0;
        d.qsa_hk_qkv_overlap = false;
        d.stream_warmup_rounds = 0;
        d.step_bell = false;
        d.df2_q4 = false;
        d.df2_cb_q4 = false;
        d.short_read_no_stage_max = 0;
        d.scratch_sized_regrow = false;
        check_all_tier_defaults_baseline(d);
    }

    // (3b) Broad High-RAM previously-baseline SKUs -> "m3-broad-highram"
    for (const MetalHwTopo& t : {m1_pro_14c_32g, m2_pro_16c_32g, m1_max_32c_64g,
                                 m2_max_38c_96g, m2_ult_76c_192g, m5_20c_48g}) {
        CHECK(is_metal3_broad_eligible(t) && is_metal3_broad_highram_tier(t));
        CHECK(!is_apple7_8_stream_base_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true, true), "m3-broad-highram") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true, true);
        // Explicit negative check on Apple10 MPP/NAX/Ultra-96G fields.
        CHECK(!d.dense_a10 && !d.prefill_a10 && !d.df2_a10 && !d.df2_q8_v2 &&
              !d.qsa_decode_shared_pfx && !d.qsa_tree_shared_pfx && !d.df2_compact_head &&
              !d.df2_topk_vec4 && !d.step_r64 && !d.step_r256 && !d.gr_a10_v5 && !d.moe_a10_b64);
        verify_and_clear_common_zero_vram(d);
        verify_and_clear_m3_highram_system(d);
        CHECK(d.bco_warm_resume && d.m3_bf16_f16 && d.gdn_wy_m3);
        d.bco_warm_resume = false;
        d.m3_bf16_f16 = false;
        d.gdn_wy_m3 = false;
        check_all_tier_defaults_baseline(d);
    }

    // (3c) Non-Pro 32 GiB M2 (10c < 14c, > 24 GiB) -> "m3-broad-base" (no streaming df2_q4, no highram batch/graph)
    {
        CHECK(is_apple7_8_base_tier(m2_10c_32g) && is_metal3_broad_eligible(m2_10c_32g));
        CHECK(!is_apple7_8_stream_base_tier(m2_10c_32g) && !is_metal3_broad_highram_tier(m2_10c_32g));
        CHECK(std::strcmp(metal_tier_profile_name(m2_10c_32g, true, true), "m3-broad-base") == 0);
        MetalTierDefaults d = metal_tier_defaults(m2_10c_32g, true, true);
        CHECK(!d.df2_q4 && !d.df2_cb_q4 && !d.batch_df2 && !d.full_graph && !d.prefix_zero_copy && !d.df2_kv_fp16);
        verify_and_clear_common_zero_vram(d);
        CHECK(d.fast_load_auto && d.bco_warm_resume && d.m3_bf16_f16 && d.gdn_wy_m3);
        d.fast_load_auto = false;
        d.bco_warm_resume = false;
        d.m3_bf16_f16 = false;
        d.gdn_wy_m3 = false;
        check_all_tier_defaults_baseline(d);
    }

    // (3d) Apple9 Pro/Max (M3 Max 40c 128G, M4 Pro 20c 48G) -> canonical "apple9-base" + M3 HighRAM system + compute
    for (const MetalHwTopo& t : {m3_max_40c_128g, m4_pro_20c_48g}) {
        CHECK(is_metal3_broad_eligible(t) && is_metal3_broad_highram_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true, true), "apple9-base") == 0);
        MetalTierDefaults d = metal_tier_defaults(t, true, true);
        CHECK(!d.dense_a10 && !d.prefill_a10 && !d.df2_a10 && !d.df2_q8_v2 && !d.df2_compact_head &&
              !d.qsa_decode_shared_pfx && !d.qsa_tree_shared_pfx && !d.step_r64);
        verify_and_clear_common_zero_vram(d);
        verify_and_clear_m3_highram_system(d);
        CHECK(d.bco_warm_resume && d.m3_bf16_f16 && d.gdn_wy_m3);
        d.bco_warm_resume = false;
        d.m3_bf16_f16 = false;
        d.gdn_wy_m3 = false;
        check_all_tier_defaults_baseline(d);
    }

    // (3e) Apple9 streaming (M4 10c 16G, M3 10c 24G) & Apple10 streaming (M5 8c 16G, M5 Pro 16c 36G):
    //      preserves canonical profile + unlocks fast_load_auto, m3_bf16_f16, gdn_wy_m3, bco_warm_resume;
    //      keeps full_graph, batch_df2, df2_kv_fp16, prefix_zero_copy strictly OFF (including 16c 36G M5 Pro!).
    {
        const MetalHwTopo m5_pro_16c_36g = make_topo(true, false, 17, 16, 36);
        struct StreamCase {
            MetalHwTopo topo;
            const char* name;
            bool expect_broad_highram_pred;
        };
        const StreamCase cases[] = {
            {m4_10c_16g,    "apple9-m4-16g",      false},
            {m3_10c_24g,    "apple9-m3-24g",      false},
            {m5_8c_16g,     "apple10-m5-16g",     false},
            {m5_pro_16c_36g,"apple10-stream-base", true},
        };
        for (const StreamCase& c : cases) {
            CHECK(is_metal3_broad_eligible(c.topo));
            CHECK(is_metal3_broad_highram_tier(c.topo) == c.expect_broad_highram_pred);
            CHECK(std::strcmp(metal_tier_profile_name(c.topo, true, true), c.name) == 0);
            const MetalTierDefaults d = metal_tier_defaults(c.topo, true, true);
            CHECK(d.fast_load_auto && d.m3_bf16_f16 && d.gdn_wy_m3 && d.bco_warm_resume);
            CHECK(!d.full_graph && !d.batch_df2 && !d.df2_kv_fp16 && !d.prefix_zero_copy);
        }
    }

    // (3f) Apple10 High-RAM (M5 Pro 20c 64G, M5 Ultra 64c 256G):
    //      preserves canonical profile + all existing fields + unlocks m3_bf16_f16, gdn_wy_m3, bco_warm_resume.
    {
        CHECK(std::strcmp(metal_tier_profile_name(m5_pro_20c_64g, true, true), "apple10-64g+") == 0);
        MetalTierDefaults d_pro = metal_tier_defaults(m5_pro_20c_64g, true, true);
        CHECK(d_pro.m3_bf16_f16 && d_pro.gdn_wy_m3 && d_pro.bco_warm_resume);
        d_pro.bco_warm_resume = false;
        check_all_tier_defaults_apple10_64g(d_pro, /*ultra_96g=*/false, /*verified_l2=*/true, /*pro_slc_lt_96g=*/true);

        CHECK(std::strcmp(metal_tier_profile_name(m5_ult_64c_256g, true, true), "apple10-ultra-96g+") == 0);
        MetalTierDefaults d_ult = metal_tier_defaults(m5_ult_64c_256g, true, true);
        CHECK(d_ult.m3_bf16_f16 && d_ult.gdn_wy_m3 && d_ult.bco_warm_resume);
        d_ult.m3_bf16_f16 = false;
        d_ult.gdn_wy_m3 = false;
        d_ult.bco_warm_resume = false;
        check_all_tier_defaults_apple10_64g(d_ult, /*ultra_96g=*/true, /*verified_l2=*/true, /*pro_slc_lt_96g=*/false);
    }

    // (3g) Hard fail-closed boundaries even with m3_broad_opt = true:
    //      Apple11, unknown arch (gen=0), <7c Apple7/8, <8c Apple9/10 ALL stay "baseline" with all OFF.
    for (const MetalHwTopo& t : {a11_12c_24g, a11_20c_64g, a11_64c_256g, a11_flag_g17, a11_gen18_nof,
                                 unknown_arch, m1_6c_16g, m3_7c_16g, m4_7c_16g, m5_7c_16g}) {
        CHECK(!is_metal3_broad_eligible(t));
        CHECK(!is_metal3_broad_highram_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true, true), "baseline") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, true, true));
    }

    // (3h) STRATA_METAL_AUTOTUNE=0 rollback even when m3_broad_opt = true: every tier -> "off" + baseline.
    for (const MetalHwTopo& t : {m1_air_7c_8g, m1_max_32c_64g, m2_10c_32g, m3_max_40c_128g,
                                 m4_10c_16g, m5_20c_48g, m5_pro_20c_64g, m5_ult_64c_256g}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, false, true), "off") == 0);
        check_all_tier_defaults_baseline(metal_tier_defaults(t, false, true));
        CHECK(!metal_m3_system_opt_enabled_for(t, false, true));
    }

    // 4. Runtime getter precedence tests (synthetic M1 Max 64G, M3 Max 128G, Apple11 64c 256G).
    {
        const bool bf16_unset = (parse_optional_bool_env("STRATA_METAL_M3_BF16_F16") < 0);
        const bool wy_unset = (parse_optional_bool_env("STRATA_METAL_GDN_WY_M3") < 0);
        const bool gr_unset = (parse_optional_bool_env("STRATA_METAL_GR_FUSED") < 0);
        const bool pw_unset = (parse_optional_bool_env("STRATA_METAL_PARALLEL_WAVES") < 0);
        const bool fe_unset = (parse_optional_bool_env("STRATA_METAL_FUSED_EPILOGUE") < 0);
        const bool bdf2_unset = (parse_optional_bool_env("STRATA_POLY_BATCH_DF2") < 0);

        for (const MetalHwTopo& synth : {m1_max_32c_64g, m3_max_40c_128g}) {
            set_hw_topo_override_for_test(&synth);
            set_metal_m3_bf16_f16_for_test(-1);
            set_metal_gdn_wy_m3_for_test(-1);

            // autotune=1, broad_opt=0 -> all OFF
            set_metal_autotune_override_for_test(1);
            set_metal_m3_broad_opt_override_for_test(0);
            CHECK(!metal_m3_system_opt_enabled());
            if (bf16_unset) CHECK(!metal_m3_bf16_f16_enabled());
            if (wy_unset) CHECK(!metal_gdn_wy_m3_enabled());
            if (gr_unset) CHECK(!strata::poly::q4_metal_gr_fused_enabled());
            if (pw_unset) CHECK(!strata::poly::q4_metal_parallel_waves_enabled());
            if (fe_unset) CHECK(!strata::poly::q4_metal_fused_epilogue_enabled());
            if (bdf2_unset) CHECK(!metal_batch_df2_enabled());

            // autotune=1, broad_opt=1 -> all flip dynamically ON
            set_metal_m3_broad_opt_override_for_test(1);
            CHECK(metal_m3_system_opt_enabled());
            if (bf16_unset) CHECK(metal_m3_bf16_f16_enabled());
            if (wy_unset) CHECK(metal_gdn_wy_m3_enabled());
            if (gr_unset) CHECK(strata::poly::q4_metal_gr_fused_enabled());
            if (pw_unset) CHECK(strata::poly::q4_metal_parallel_waves_enabled());
            if (fe_unset) CHECK(strata::poly::q4_metal_fused_epilogue_enabled());
            if (bdf2_unset) CHECK(metal_batch_df2_enabled());

            // Per-flag override 0 wins over broad_opt=1
            set_metal_m3_bf16_f16_for_test(0);
            set_metal_gdn_wy_m3_for_test(0);
            CHECK(!metal_m3_bf16_f16_enabled());
            CHECK(!metal_gdn_wy_m3_enabled());
            set_metal_m3_bf16_f16_for_test(-1);
            set_metal_gdn_wy_m3_for_test(-1);

            // autotune=0 rolls everything back cleanly even with broad_opt=1
            set_metal_autotune_override_for_test(0);
            CHECK(!metal_m3_system_opt_enabled());
            if (bf16_unset) CHECK(!metal_m3_bf16_f16_enabled());
            if (wy_unset) CHECK(!metal_gdn_wy_m3_enabled());
            if (gr_unset) CHECK(!strata::poly::q4_metal_gr_fused_enabled());
            if (pw_unset) CHECK(!strata::poly::q4_metal_parallel_waves_enabled());
            if (fe_unset) CHECK(!strata::poly::q4_metal_fused_epilogue_enabled());
            if (bdf2_unset) CHECK(!metal_batch_df2_enabled());
        }

        // Apple11 stays OFF even under autotune=1 + broad_opt=1
        set_hw_topo_override_for_test(&a11_64c_256g);
        set_metal_autotune_override_for_test(1);
        set_metal_m3_broad_opt_override_for_test(1);
        CHECK(!metal_m3_system_opt_enabled());
        if (bf16_unset) CHECK(!metal_m3_bf16_f16_enabled());
        if (wy_unset) CHECK(!metal_gdn_wy_m3_enabled());
        if (gr_unset) CHECK(!strata::poly::q4_metal_gr_fused_enabled());
        if (pw_unset) CHECK(!strata::poly::q4_metal_parallel_waves_enabled());
        if (fe_unset) CHECK(!strata::poly::q4_metal_fused_epilogue_enabled());
        if (bdf2_unset) CHECK(!metal_batch_df2_enabled());
    }

    // 5. Precision flags formatting for m3_bf16_f16 + log_metal_hw_topo() under broad_opt=1.
    {
        MetalTierDefaults single{};
        single.m3_bf16_f16 = true;
        CHECK(format_metal_tier_precision_flags(single) == "m3_bf16_f16");

        const char* kVars[] = {"STRATA_METAL_M3_BF16_F16", "STRATA_POLY_DF2_KV_FP16",
                               "STRATA_POLY_DF2_QUANT", "STRATA_POLY_DF2_CB_Q4"};
        struct PrecEnvGuard {
            const char* const* vars;
            size_t n;
            bool had[4]{};
            std::string saved[4];
            PrecEnvGuard(const char* const* v, size_t cnt) : vars(v), n(cnt) {
                for (size_t i = 0; i < n; ++i) {
                    if (const char* cur = std::getenv(vars[i])) {
                        had[i] = true;
                        saved[i] = cur;
                    }
                    unsetenv(vars[i]);
                }
            }
            ~PrecEnvGuard() {
                for (size_t i = 0; i < n; ++i) {
                    if (had[i]) setenv(vars[i], saved[i].c_str(), 1);
                    else unsetenv(vars[i]);
                }
            }
        } env_guard(kVars, 4);

        const MetalTierDefaults d_m1_max = metal_tier_defaults(m1_max_32c_64g, true, true);
        const MetalTierDefaults d_m1_air = metal_tier_defaults(m1_air_7c_8g, true, true);
        CHECK(format_metal_tier_precision_flags(d_m1_max) == "df2_kv_fp16,m3_bf16_f16");
        CHECK(format_metal_tier_precision_flags(d_m1_air) == "df2_q4,df2_cb_q4,m3_bf16_f16");

        // m3_bf16_f16 is reported iff m3_backend=true (hidden on Metal 4 MPP and on FORCE_M3=1 + MM_BACKEND=scalar).
        CHECK(format_effective_metal_precision_flags(d_m1_max, true, /*force_m3=*/false, /*m3_backend=*/false) ==
              "df2_kv_fp16");
        CHECK(format_effective_metal_precision_flags(d_m1_max, true, /*force_m3=*/true, /*m3_backend=*/false) ==
              "df2_kv_fp16");
        CHECK(format_effective_metal_precision_flags(d_m1_max, true, /*force_m3=*/true, /*m3_backend=*/true) ==
              "df2_kv_fp16,m3_bf16_f16");
        CHECK(format_effective_metal_precision_flags(d_m1_max, true, /*force_m3=*/false, /*m3_backend=*/true) ==
              "df2_kv_fp16,m3_bf16_f16");
        CHECK(format_effective_metal_precision_flags(d_m1_max, false, true, true).empty());

        // On macOS 15 / Metal3Simdgroup (force_m3=false, m3_backend=true), Apple10 MPP precision flags are suppressed.
        // Under STRATA_METAL_FORCE_M3=1 + STRATA_METAL_MM_BACKEND=scalar (force_m3=true, m3_backend=false),
        // Apple10 MPP flags stay suppressed while m3_bf16_f16 also stays hidden.
        const MetalTierDefaults d_m5_pro = metal_tier_defaults(m5_pro_20c_64g, true, true);
        CHECK(format_effective_metal_precision_flags(d_m5_pro, true, /*force_m3=*/false, /*m3_backend=*/true) ==
              "df2_kv_fp16,m3_bf16_f16");
        CHECK(format_effective_metal_precision_flags(d_m5_pro, true, /*force_m3=*/true, /*m3_backend=*/false) ==
              "df2_kv_fp16");

        // Explicit STRATA_METAL_M3_BF16_F16=0 hides m3_bf16_f16 even with force_m3=true / m3_backend=true.
        setenv("STRATA_METAL_M3_BF16_F16", "0", 1);
        CHECK(format_effective_metal_precision_flags(d_m1_max, true, true, true) == "df2_kv_fp16");
        CHECK(format_effective_metal_precision_flags(d_m1_air, true, false, true) == "df2_q4,df2_cb_q4");
        unsetenv("STRATA_METAL_M3_BF16_F16");
    }

    // Exercise log_metal_hw_topo() under broad_opt=1 across broad & canonical profiles.
    set_metal_m3_broad_opt_override_for_test(1);
    for (const MetalHwTopo* t : {&m1_air_7c_8g, &m1_max_32c_64g, &m2_10c_32g, &m3_max_40c_128g,
                                 &m4_10c_16g, &m5_20c_48g, &m5_pro_20c_64g, &a11_64c_256g}) {
        set_hw_topo_override_for_test(t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        log_metal_hw_topo(/*metal_optimize=*/true);
        set_metal_force_m3_override_for_test(1);
        log_metal_hw_topo(/*metal_optimize=*/true);
        set_metal_autotune_override_for_test(0);
        log_metal_hw_topo(/*metal_optimize=*/true);
    }

    set_hw_topo_override_for_test(nullptr);
    set_metal_m3_broad_opt_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_qsa_nvfp4_pfx_f16_policy_matrix() {
    using strata::poly::metal_qsa_a10_nvfp4_mpp_set_override;
    using strata::poly::metal_qsa_a10_nvfp4_pfx_f16_enabled;
    using strata::poly::metal_qsa_a10_nvfp4_pfx_f16_set_override;

    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    const MetalHwTopo tiers[] = {
        make_topo(false, false, 13,  8,  16),  // Apple7 M1 16 GiB
        make_topo(false, false, 15, 10,  24),  // Apple9 M3 24 GiB
        make_topo(false, false, 16, 10,  16),  // Apple9 M4 16 GiB
        make_topo(false, false, 16, 20,  48),  // Apple9 M4 Pro 48 GiB
        make_topo(true,  false, 17,  8,  16),  // Apple10 M5 16 GiB
        make_topo(true,  false, 17, 10,  24),  // Apple10 stream-base 24 GiB
        make_topo(true,  false, 17, 20,  64),  // Apple10 Pro 64 GiB
        make_topo(true,  false, 17, 40, 128),  // Apple10 Max 128 GiB
        make_topo(true,  false, 17, 64, 256),  // Apple10 Ultra 256 GiB
        make_topo(true,  true,  18, 64, 256),  // Apple11 256 GiB
    };

    const bool prev_opt = strata::gpu::metal::optimize();
    strata::gpu::metal::set_optimize(true);

    // 1. Strict Apple10 Ultra >= 96 GiB tier default: ON iff apple10-ultra-96g+ && autotune=1; OFF everywhere else.
    metal_qsa_a10_nvfp4_mpp_set_override(-1);
    metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
    const int env_raw = parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_PFX_F16");
    const bool has_m4 = orig.is_apple10 && (mm_backend() == MmBackend::Metal4Mpp);
    for (const MetalHwTopo& t : tiers) {
        const bool expect_ultra = is_apple10_ultra_96g_tier(t);
        CHECK(metal_tier_defaults(t, true).qsa_nvfp4_pfx_f16 == expect_ultra);
        CHECK(!metal_tier_defaults(t, false).qsa_nvfp4_pfx_f16);
        CHECK(metal_tier_defaults(t, true).batch_lev_causal_wf == expect_ultra);
        CHECK(!metal_tier_defaults(t, false).batch_lev_causal_wf);
        if (env_raw < 0) {
            set_hw_topo_override_for_test(&t);
            set_metal_autotune_override_for_test(0);
            CHECK(!qsa_a10_nvfp4_pfx_f16_flag_on());
            CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());

            set_metal_autotune_override_for_test(1);
            CHECK(qsa_a10_nvfp4_pfx_f16_flag_on() == expect_ultra);
            if (!expect_ultra) {
                CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
            } else if (orig.is_apple10) {
                const bool want = has_m4 && !metal_force_m3_enabled() &&
                                  (parse_optional_bool_env("STRATA_METAL_QSA_A10_NVFP4_MPP") != 0);
                CHECK(metal_qsa_a10_nvfp4_pfx_f16_enabled() == want);
            }
        }
    }

    // 2. Explicit override=0 stays OFF everywhere even on Apple10 Ultra 256 GiB + autotune=1.
    metal_qsa_a10_nvfp4_mpp_set_override(1);
    metal_qsa_a10_nvfp4_pfx_f16_set_override(0);
    set_metal_autotune_override_for_test(1);
    for (const MetalHwTopo& t : tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(!qsa_a10_nvfp4_pfx_f16_flag_on());
        CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
    }

    // 3. Explicit override=1 requires nvfp4_mpp_flag_on() && is_apple10 && Metal4Mpp && optimize().
    //    Never invoke Apple10 Metal 4 shader compilation on non-Apple10 hosts (poly_hw_topo_test is a cpu-labeled test).
    metal_qsa_a10_nvfp4_pfx_f16_set_override(1);
    metal_qsa_a10_nvfp4_mpp_set_override(0);
    for (const MetalHwTopo& t : tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(qsa_a10_nvfp4_pfx_f16_flag_on());
        CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());  // short-circuits before shader compile
    }
    // With nvfp4_mpp unset (-1) and autotune=0 (and env unset), nvfp4_mpp tier default is OFF -> short-circuits OFF.
    metal_qsa_a10_nvfp4_mpp_set_override(-1);
    if (parse_optional_bool_env("STRATA_METAL_QSA_A10_NVFP4_MPP") <= 0) {
        set_metal_autotune_override_for_test(0);
        for (const MetalHwTopo& t : tiers) {
            set_hw_topo_override_for_test(&t);
            CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
        }
        set_metal_autotune_override_for_test(1);
    }

    metal_qsa_a10_nvfp4_mpp_set_override(1);
    for (const MetalHwTopo& t : tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(qsa_a10_nvfp4_pfx_f16_flag_on());
        if (!t.is_apple10) {
            CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
        } else if (orig.is_apple10) {
            const bool want = has_m4 && !metal_force_m3_enabled();
            CHECK(metal_qsa_a10_nvfp4_pfx_f16_enabled() == want);
        }
    }

    // 4. Safety gates on Apple10: optimize()=false, force_m3=1, and autotune=0 rollback (override=-1).
    const MetalHwTopo a10_ultra = make_topo(true, false, 17, 64, 256);
    set_hw_topo_override_for_test(&a10_ultra);
    strata::gpu::metal::set_optimize(false);
    CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
    strata::gpu::metal::set_optimize(true);

    set_metal_force_m3_override_for_test(1);
    CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
    set_metal_force_m3_override_for_test(-1);

    metal_qsa_a10_nvfp4_mpp_set_override(-1);
    metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
    set_metal_autotune_override_for_test(0);
    if (env_raw < 0) {
        CHECK(!qsa_a10_nvfp4_pfx_f16_flag_on());
        CHECK(!metal_qsa_a10_nvfp4_pfx_f16_enabled());
    }

    // 5. Calibrated vs baseline split-K heuristics (64c Ultra & 20c Pro).
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test(128, 2, 2048, 64, false) == 2);
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test(128, 2, 2048, 64, true)  == 1);  // 64x4k R=256 -> s=1
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test(192, 2, 2048, 64, false) == 2);
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test(192, 2, 2048, 64, true)  == 1);  // 64x4k R=384 -> s=1
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 64, false) == 8);
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 64, true)  == 4);  // 16x4k/16x32k -> s=4
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 20, false) == 3);
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 20, true)  == 2);  // 20c 16x4k -> s=2
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test(128, 2, 2048, 20, true)  == 1);  // 20c 64x4k -> s=1
    CHECK(qsa_a10_nvfp4_mpp_pick_splits_for_test(  4, 2,   32, 64, true)  == 1);  // sel_cap<=64 -> hi=1

    // 6. Transient FP16 prefix scratch sizing & 16 MiB cap checks.
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(   0, 2) == 0ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(  -1, 2) == 0ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(   1, 2) == 2ULL * 2ULL * 32ULL * 256ULL * 2ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(4077, 2) == 2ULL * 2ULL * 4096ULL * 256ULL * 2ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(4080, 2) == 8ULL * 1024ULL * 1024ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(4096, 2) == 8ULL * 1024ULL * 1024ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(4096, 4) == 16ULL * 1024ULL * 1024ULL);
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(4096, 8) == 0ULL);  // exceeds 16 MiB cap
    CHECK(qsa_a10_nvfp4_mpp_pfx_f16_bytes(4097, 2) == 0ULL);  // exceeds 4096 token cap

    set_metal_force_m3_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    metal_qsa_a10_nvfp4_mpp_set_override(-1);
    metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
    strata::gpu::metal::set_optimize(prev_opt);
}

void test_apple9_m4_16g_flat_prefill_bco_grad_matrix() {
    ScopedBroadOptOverride broad_off(0);
    // Explicit synthetic MetalHwTopo fixtures (zero live-host dependence) verifying
    // bco_multi_wave, metal_agg_bco, and non-Muse bco_cold_prefix_split activate strictly on
    // the verified Layer 2 16 GiB streaming tiers (apple9-m4-16g and apple10-m5-16g),
    // hk_flat_prefill, aimd_uma, and disk_kv_direct_mount activate strictly on apple9-m4-16g,
    // apple9-m3-24g, and apple10-m5-16g, and m3_ops_opt activates strictly on apple9-m3-24g
    // with autotune=true, while all remain strictly false on every other tier and when autotune=false.
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](int gpu_gen, bool is_apple10, bool is_apple11, int gpu_cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.gpu_gen = gpu_gen;
        t.is_apple10 = is_apple10;
        t.is_apple11 = is_apple11;
        t.gpu_cores = gpu_cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](int gpu_gen, bool is_apple10, bool is_apple11, int gpu_cores, uint64_t ram_gib) {
        return make_topo_bytes(gpu_gen, is_apple10, is_apple11, gpu_cores, ram_gib * GiB);
    };

    // Verified Layer 2 apple9-m4-16g (gen=16, !apple10, !apple11, 8..16c, <= 18 GiB): flat-prefill/BCO,
    // aimd_uma, disk_kv_direct_mount, and non-Muse bco_cold_prefix_split ON iff autotune=true;
    // is_muse_glimmer keeps bco_cold_prefix_split/coalesce_* strictly OFF so server muse_glimmer_bco_split_auto()
    // cannot silently enable coalesce_shared_prefix on an unmeasured tier/model pair.
    for (const MetalHwTopo& t : {make_topo(16, false, false,  8, 16),
                                 make_topo(16, false, false, 10, 16),
                                 make_topo(16, false, false, 16, 18)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-m4-16g") == 0);
        const MetalTierDefaults d_on = metal_tier_defaults(t, true);
        CHECK(d_on.bco_warm_resume);
        CHECK(d_on.hk_flat_prefill);
        CHECK(d_on.bco_multi_wave);
        CHECK(d_on.metal_agg_bco);
        CHECK(d_on.bco_cold_prefix_split);
        CHECK(!d_on.coalesce_warm_unread);
        CHECK(!d_on.coalesce_shared_prefix);
        CHECK(d_on.aimd_uma);
        CHECK(d_on.disk_kv_direct_mount);
        CHECK(!d_on.pool_uncached_512);
        CHECK(!d_on.m3_ops_opt);
        CHECK(metal_disk_kv_direct_mount_policy(-1, true, t));
        CHECK(!metal_disk_kv_direct_mount_policy(-1, false, t));
        CHECK(!metal_disk_kv_direct_mount_policy(0, true, t));
        CHECK(metal_disk_kv_direct_mount_policy(1, false, t));
        // Lossless flags must not alter format_metal_tier_precision_flags() beyond graduated df2_q4/cb_q4/qsa_score_{v3,m3}_u16/m3_bf16_f16.
        CHECK(format_metal_tier_precision_flags(d_on) == "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16,m3_bf16_f16");

        // MuseGlimmer scope MUST exclude bco_cold_prefix_split (and coalesce_*) on apple9-m4-16g.
        const MetalTierDefaults d_muse = metal_tier_defaults(t, true, false, /*is_muse_glimmer=*/true);
        CHECK(!d_muse.bco_cold_prefix_split);
        CHECK(!d_muse.coalesce_warm_unread);
        CHECK(!d_muse.coalesce_shared_prefix);
        CHECK(!d_muse.pool_uncached_512);

        const MetalTierDefaults d_off = metal_tier_defaults(t, false);
        CHECK(!d_off.bco_warm_resume);
        CHECK(!d_off.hk_flat_prefill);
        CHECK(!d_off.bco_multi_wave);
        CHECK(!d_off.metal_agg_bco);
        CHECK(!d_off.bco_cold_prefix_split);
        CHECK(!d_off.aimd_uma);
        CHECK(!d_off.disk_kv_direct_mount);
        CHECK(!d_off.pool_uncached_512);
    }

    // Verified Layer 2 apple10-m5-16g (gen=17, apple10, !apple11, 8c, <= 18 GiB): flat-prefill/BCO,
    // aimd_uma, disk_kv_direct_mount, and non-Muse bco_cold_prefix_split + pool_uncached_512 ON iff autotune=true;
    // is_muse_glimmer keeps bco_cold_prefix_split/coalesce_*/pool_uncached_512 strictly OFF so server
    // muse_glimmer_bco_split_auto() cannot silently enable coalesce_shared_prefix on an unmeasured tier/model pair.
    const std::string kExpectedM5_16gPrec =
        "df2_q4,df2_cb_q4,qsa_a10_fexp,prefill_a10_i8,gr_prefill_i8,gdn_v2_fp16_out,qsa_score_v3_u16";
    for (const MetalHwTopo& t : {make_topo(17, true, false, 8, 16),
                                 make_topo(17, true, false, 8, 18)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-m5-16g") == 0);
        const MetalTierDefaults d_on = metal_tier_defaults(t, true);
        CHECK(d_on.bco_warm_resume);
        CHECK(d_on.hk_flat_prefill);
        CHECK(d_on.bco_multi_wave);
        CHECK(d_on.metal_agg_bco);
        CHECK(d_on.bco_cold_prefix_split);
        CHECK(!d_on.coalesce_warm_unread);
        CHECK(!d_on.coalesce_shared_prefix);
        CHECK(d_on.aimd_uma);
        CHECK(d_on.disk_kv_direct_mount);
        CHECK(d_on.pool_uncached_512);
        CHECK(!d_on.m3_ops_opt);
        for (bool broad : {false, true}) {
            CHECK(metal_disk_kv_direct_mount_policy(-1, true, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(-1, false, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0, true, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0, false, t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1, true, t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1, false, t, broad));
        }
        // Lossless flags must not alter format_metal_tier_precision_flags() on apple10-m5-16g.
        CHECK(format_metal_tier_precision_flags(d_on) == kExpectedM5_16gPrec);

        // MuseGlimmer scope MUST exclude bco_cold_prefix_split, coalesce_*, and pool_uncached_512 on apple10-m5-16g.
        const MetalTierDefaults d_muse = metal_tier_defaults(t, true, false, /*is_muse_glimmer=*/true);
        CHECK(!d_muse.bco_cold_prefix_split);
        CHECK(!d_muse.coalesce_warm_unread);
        CHECK(!d_muse.coalesce_shared_prefix);
        CHECK(!d_muse.pool_uncached_512);

        const MetalTierDefaults d_off = metal_tier_defaults(t, false);
        CHECK(!d_off.bco_warm_resume);
        CHECK(!d_off.hk_flat_prefill);
        CHECK(!d_off.bco_multi_wave);
        CHECK(!d_off.metal_agg_bco);
        CHECK(!d_off.bco_cold_prefix_split);
        CHECK(!d_off.aimd_uma);
        CHECK(!d_off.disk_kv_direct_mount);
        CHECK(!d_off.pool_uncached_512);
    }

    // Verified Layer 2 apple9-m3-24g (gen=15, !apple10, !apple11, 8..10c, > 18..<= 24 GiB):
    // fast_load_auto, hk_flat_prefill, m3_ops_opt, aimd_uma, disk_kv_direct_mount, and bco_warm_resume
    // ON iff autotune=true; BCO-multi-wave/agg-BCO/cold-prefix-split stay strictly OFF.
    for (const MetalHwTopo& t : {make_topo(15, false, false,  8, 24),
                                 make_topo(15, false, false, 10, 24),
                                 make_topo_bytes(15, false, false, 10, 18 * GiB + 1)}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-m3-24g") == 0);
        const MetalTierDefaults d_on = metal_tier_defaults(t, true);
        CHECK(d_on.fast_load_auto);
        CHECK(d_on.bco_warm_resume);
        CHECK(d_on.hk_flat_prefill);
        CHECK(d_on.m3_ops_opt);
        CHECK(!d_on.bco_multi_wave);
        CHECK(!d_on.metal_agg_bco);
        CHECK(!d_on.bco_cold_prefix_split);
        CHECK(d_on.aimd_uma);
        CHECK(d_on.disk_kv_direct_mount);
        CHECK(!d_on.pool_uncached_512);
        for (bool broad : {false, true}) {
            CHECK(metal_disk_kv_direct_mount_policy(-1, true, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(-1, false, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0, true, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0, false, t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1, true, t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1, false, t, broad));
        }
        // Lossless flags must not alter format_metal_tier_precision_flags() beyond graduated df2_q4/cb_q4/qsa_score_{v3,m3}_u16.
        CHECK(format_metal_tier_precision_flags(d_on) == "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16");

        // MuseGlimmer scope keeps aimd_uma + disk_kv_direct_mount ON while keeping bco_cold_prefix_split and pool_uncached_512 strictly OFF.
        const MetalTierDefaults d_muse = metal_tier_defaults(t, true, false, /*is_muse_glimmer=*/true);
        CHECK(!d_muse.bco_cold_prefix_split);
        CHECK(d_muse.aimd_uma);
        CHECK(d_muse.disk_kv_direct_mount);
        CHECK(!d_muse.pool_uncached_512);

        const MetalTierDefaults d_off = metal_tier_defaults(t, false);
        CHECK(!d_off.fast_load_auto);
        CHECK(!d_off.bco_warm_resume);
        CHECK(!d_off.hk_flat_prefill);
        CHECK(!d_off.m3_ops_opt);
        CHECK(!d_off.bco_multi_wave);
        CHECK(!d_off.metal_agg_bco);
        CHECK(!d_off.bco_cold_prefix_split);
        CHECK(!d_off.aimd_uma);
        CHECK(!d_off.disk_kv_direct_mount);
        CHECK(!d_off.pool_uncached_512);
    }

    // All other Metal tiers MUST keep hk_flat_prefill, m3_ops_opt, bco_multi_wave, metal_agg_bco,
    // aimd_uma, and disk_kv_direct_mount strictly false (both autotune=true and autotune=false),
    // keep bco_cold_prefix_split strictly false except on non-Muse apple10-64g+ under autotune=true,
    // and keep bco_warm_resume off when !broad.
    const MetalHwTopo must_be_off[] = {
        make_topo(15, false, false,  8,  16),              // apple9-stream-base (M3 8c 16G)
        make_topo(15, false, false, 10,  16),              // apple9-stream-base (M3 10c 16G)
        make_topo(15, false, false, 10,  18),              // apple9-stream-base (M3 10c 18G boundary)
        make_topo(15, false, false, 14,  24),              // apple9-stream-base (M3 Pro 14c 24G)
        make_topo_bytes(16, false, false, 10, 18 * GiB + 1), // apple9-stream-base (10c > 18 GiB boundary)
        make_topo(16, false, false, 10,  24),              // apple9-stream-base (M4 24G)
        make_topo(16, false, false, 10,  32),              // apple9-base (M4 32G)
        make_topo(16, false, false, 20,  48),              // apple9-base (M4 Pro 48G)
        make_topo_bytes(17, true, false, 8, 18 * GiB + 1), // apple10-stream-base (8c > 18 GiB boundary)
        make_topo(17,  true, false,  8,  24),              // apple10-stream-base (8c 24G)
        make_topo(17,  true, false,  7,  16),              // baseline (7c < 8c)
        make_topo(17,  true, false,  9,  16),              // apple10-stream-base (9c 16G)
        make_topo(17,  true, false, 10,  16),              // apple10-stream-base (10c 16G)
        make_topo(17,  true, false, 10,  32),              // apple10-stream-base (10c 32G)
        make_topo(17,  true, false, 40, 128),              // apple10-base-64g+
        make_topo(17,  true, false, 20,  64),              // apple10-64g+
        make_topo(17,  true, false, 48,  96),              // apple10-ultra-96g+
        make_topo(17,  true, false, 64, 256),              // apple10-ultra-96g+
        make_topo(13, false, false,  8,  16),              // baseline (Apple7)
        make_topo(14, false, false, 10,  24),              // baseline (Apple8)
        make_topo(17,  true, false, 20,  48),              // baseline (Apple10 48G)
        make_topo(17,  true,  true,  8,  16),              // baseline (Apple11 flag on 8c 16G)
        make_topo(18,  true,  true,  8,  16),              // baseline (Apple11 gen=18 8c 16G)
        make_topo(18,  true,  true, 20,  64),              // baseline (Apple11)
    };
    for (const MetalHwTopo& t : must_be_off) {
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                const MetalTierDefaults d = metal_tier_defaults(t, at, broad);
                CHECK(!d.hk_flat_prefill);
                CHECK(!d.m3_ops_opt);
                CHECK(!d.bco_multi_wave);
                CHECK(!d.metal_agg_bco);
                CHECK(d.bco_cold_prefix_split == (at && is_apple10_pro_64g_tier(t)));
                CHECK(!d.aimd_uma);
                CHECK(!d.disk_kv_direct_mount);
                CHECK(!d.pool_uncached_512);
                CHECK(!metal_tier_defaults(t, at, broad, /*is_muse_glimmer=*/true).aimd_uma);
                CHECK(!metal_tier_defaults(t, at, broad, /*is_muse_glimmer=*/true).bco_cold_prefix_split);
                CHECK(!metal_tier_defaults(t, at, broad, /*is_muse_glimmer=*/true).pool_uncached_512);
                CHECK(!metal_disk_kv_direct_mount_policy(-1, at, t, broad));
                CHECK(metal_disk_kv_direct_mount_policy(1, at, t, broad));
                CHECK(!metal_disk_kv_direct_mount_policy(0, at, t, broad));
                if (!broad) {
                    CHECK(!d.bco_warm_resume);
                }
            }
        }
    }

    // Dynamic override round-trip through metal_tier_defaults_now().
    const MetalHwTopo orig = hw_topo();
    const MetalHwTopo m4_16g     = make_topo(16, false, false, 10, 16);
    const MetalHwTopo m3_24g     = make_topo(15, false, false, 10, 24);
    const MetalHwTopo m5_8c_16g  = make_topo(17,  true, false,  8, 16);
    const MetalHwTopo m5_10c_16g = make_topo(17,  true, false, 10, 16);
    set_hw_topo_override_for_test(&m4_16g);
    set_metal_autotune_override_for_test(1);
    CHECK(metal_tier_defaults_now().hk_flat_prefill);
    CHECK(metal_tier_defaults_now().bco_multi_wave);
    CHECK(metal_tier_defaults_now().metal_agg_bco);
    CHECK(metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(metal_tier_defaults_now().aimd_uma);
    CHECK(metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    CHECK(metal_tier_defaults_now().bco_warm_resume);
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_tier_defaults_now().hk_flat_prefill);
    CHECK(!metal_tier_defaults_now().bco_multi_wave);
    CHECK(!metal_tier_defaults_now().metal_agg_bco);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(!metal_tier_defaults_now().aimd_uma);
    CHECK(!metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    CHECK(!metal_tier_defaults_now().bco_warm_resume);
    set_hw_topo_override_for_test(&m3_24g);
    set_metal_autotune_override_for_test(1);
    CHECK(metal_tier_defaults_now().fast_load_auto);
    CHECK(metal_tier_defaults_now().hk_flat_prefill);
    CHECK(metal_tier_defaults_now().m3_ops_opt);
    CHECK(!metal_tier_defaults_now().bco_multi_wave);
    CHECK(!metal_tier_defaults_now().metal_agg_bco);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(metal_tier_defaults_now().aimd_uma);
    CHECK(metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    CHECK(metal_tier_defaults_now().bco_warm_resume);
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(metal_tier_defaults_now().aimd_uma);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_tier_defaults_now().fast_load_auto);
    CHECK(!metal_tier_defaults_now().hk_flat_prefill);
    CHECK(!metal_tier_defaults_now().m3_ops_opt);
    CHECK(!metal_tier_defaults_now().aimd_uma);
    CHECK(!metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    CHECK(!metal_tier_defaults_now().bco_warm_resume);
    set_hw_topo_override_for_test(&m5_8c_16g);
    set_metal_autotune_override_for_test(1);
    CHECK(metal_tier_defaults_now().hk_flat_prefill);
    CHECK(metal_tier_defaults_now().bco_multi_wave);
    CHECK(metal_tier_defaults_now().metal_agg_bco);
    CHECK(metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(metal_tier_defaults_now().aimd_uma);
    CHECK(metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(metal_tier_defaults_now().pool_uncached_512);
    CHECK(metal_tier_defaults_now().bco_warm_resume);
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_tier_defaults_now().hk_flat_prefill);
    CHECK(!metal_tier_defaults_now().bco_multi_wave);
    CHECK(!metal_tier_defaults_now().metal_agg_bco);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(!metal_tier_defaults_now().aimd_uma);
    CHECK(!metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    CHECK(!metal_tier_defaults_now().bco_warm_resume);
    set_hw_topo_override_for_test(&m5_10c_16g);
    set_metal_autotune_override_for_test(1);
    CHECK(!metal_tier_defaults_now().hk_flat_prefill);
    CHECK(!metal_tier_defaults_now().bco_multi_wave);
    CHECK(!metal_tier_defaults_now().metal_agg_bco);
    CHECK(!metal_tier_defaults_now().bco_cold_prefix_split);
    CHECK(!metal_tier_defaults_now().aimd_uma);
    CHECK(!metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    CHECK(!metal_tier_defaults_now().bco_warm_resume);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_tier_defaults_now().aimd_uma);
    CHECK(!metal_tier_defaults_now().disk_kv_direct_mount);
    CHECK(!metal_tier_defaults_now().pool_uncached_512);
    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_metal_bco_cold_prefix_split_env_resolver() {
    ScopedBroadOptOverride broad_off(0);
    MetalTierDefaults def_off{};
    def_off.bco_cold_prefix_split = false;
    MetalTierDefaults def_on{};
    def_on.bco_cold_prefix_split = true;

    // Unset, empty, and whitespace-only fall back to defaults.bco_cold_prefix_split.
    for (const char* blank : {static_cast<const char*>(nullptr), "", "  ", "\t", " \r\n\v\f "}) {
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env(blank, def_off));
        CHECK(metal_bco_cold_prefix_split_enabled_for_env(blank, def_on));
    }

    // Explicit truthy tokens (case-insensitive, trimmed ASCII whitespace) -> true regardless of default.
    for (const char* truthy : {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On",
                               " 1 ", "\ttrue\n", "  YES  ", " on ", "\r\nOn\t"}) {
        CHECK(metal_bco_cold_prefix_split_enabled_for_env(truthy, def_off));
        CHECK(metal_bco_cold_prefix_split_enabled_for_env(truthy, def_on));
    }

    // Explicit falsy tokens (case-insensitive, trimmed ASCII whitespace) -> false regardless of default.
    for (const char* falsy : {"0", "false", "FALSE", "False", "no", "NO", "No", "off", "OFF", "Off",
                              " 0 ", "\tfalse\n", "  NO  ", " off ", "\r\nOff\t"}) {
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env(falsy, def_off));
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env(falsy, def_on));
    }

    // Unrecognized tokens (including length <= 5 and length > 5) fall back to defaults.bco_cold_prefix_split.
    for (const char* unknown : {"2", "maybe", "MAYBE", " 2 ", "true1", "fals", "offf", "yes!", "enable", "auto"}) {
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env(unknown, def_off));
        CHECK(metal_bco_cold_prefix_split_enabled_for_env(unknown, def_on));
    }

    // Synthetic tier integration:
    // - apple10-m5-16g and apple9-m4-16g non-Muse default ON under autotune=true and roll back via =0 or autotune=false.
    // - apple10-m5-16g and apple9-m4-16g with is_muse_glimmer=true default OFF (preventing server
    //   muse_glimmer_bco_split_auto() from enabling coalesce_shared_prefix on an unmeasured tier/model pair),
    //   while explicit =1 still opts in.
    // - apple9-m3-24g (gen 15, 24 GiB) and apple9-stream-base (gen 16, 24 GiB) default OFF (strict whitelist,
    //   zero extrapolation) and still opt in via explicit =1.
    constexpr uint64_t GiB = uint64_t(1) << 30;
    MetalHwTopo m5_8c_16g{};
    m5_8c_16g.is_apple10 = true;
    m5_8c_16g.gpu_gen = 17;
    m5_8c_16g.gpu_cores = 8;
    m5_8c_16g.host_ram_bytes = 16 * GiB;
    MetalHwTopo m4_10c_16g{};
    m4_10c_16g.gpu_gen = 16;
    m4_10c_16g.gpu_cores = 10;
    m4_10c_16g.host_ram_bytes = 16 * GiB;
    MetalHwTopo m3_10c_24g{};
    m3_10c_24g.gpu_gen = 15;
    m3_10c_24g.gpu_cores = 10;
    m3_10c_24g.host_ram_bytes = 24 * GiB;
    MetalHwTopo m4_10c_24g{};
    m4_10c_24g.gpu_gen = 16;
    m4_10c_24g.gpu_cores = 10;
    m4_10c_24g.host_ram_bytes = 24 * GiB;

    const MetalTierDefaults d_m5_on = metal_tier_defaults(m5_8c_16g, true);
    const MetalTierDefaults d_m5_muse = metal_tier_defaults(m5_8c_16g, true, false, /*is_muse_glimmer=*/true);
    const MetalTierDefaults d_m5_off = metal_tier_defaults(m5_8c_16g, false);
    const MetalTierDefaults d_m4_on = metal_tier_defaults(m4_10c_16g, true);
    const MetalTierDefaults d_m4_muse = metal_tier_defaults(m4_10c_16g, true, false, /*is_muse_glimmer=*/true);
    const MetalTierDefaults d_m4_off = metal_tier_defaults(m4_10c_16g, false);
    const MetalTierDefaults d_m3_24g_on = metal_tier_defaults(m3_10c_24g, true);
    const MetalTierDefaults d_m4_24g_on = metal_tier_defaults(m4_10c_24g, true);
    CHECK(metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m5_on));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env("0", d_m5_on));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m5_muse));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env("", d_m5_muse));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_m5_muse));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m5_off));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_m5_off));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m4_on));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env("0", d_m4_on));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m4_muse));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env("", d_m4_muse));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_m4_muse));
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m4_off));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_m4_off));
    CHECK(!d_m3_24g_on.bco_cold_prefix_split);
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m3_24g_on));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_m3_24g_on));
    CHECK(!d_m4_24g_on.bco_cold_prefix_split);
    CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_m4_24g_on));
    CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_m4_24g_on));
}

void test_apple9_m3_24g_agg_window_and_grow_fast_load_whitelist() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    // Verified apple9-m3-24g (gen=15, 8..10c, (18, 24] GiB): moe_agg_window=12288, auto_ple_direct=true,
    // ple_global_prefetch=true, grow_fast_load=true, fast_load_auto=true, aimd_uma=true, and
    // disk_kv_direct_mount=true under autotune=true, and 0 / false under autotune=false.
    MetalHwTopo m3_10c_named = make_topo(false, false, 15, 10, 24 * GiB);
    m3_10c_named.device_name = "Apple M3";
    const MetalHwTopo m3_on[] = {
        make_topo(false, false, 15,  8, 24 * GiB),
        m3_10c_named,
        make_topo(false, false, 15, 10, 18 * GiB + 1),
    };
    for (const MetalHwTopo& t : m3_on) {
        CHECK(is_apple9_m3_24g_tier(t));
        const MetalTierDefaults d_on = metal_tier_defaults(t, true);
        CHECK(d_on.fast_load_auto);
        CHECK(d_on.grow_fast_load);
        CHECK(d_on.disk_kv_direct_mount);
        CHECK(d_on.aimd_uma);
        CHECK(metal_tier_defaults(t, true, false, /*is_muse_glimmer=*/true).aimd_uma);
        CHECK(!d_on.pool_uncached_512);
        CHECK(d_on.moe_agg_window == 12288);
        CHECK(d_on.auto_ple_direct);
        CHECK(d_on.ple_global_prefetch);
        CHECK(metal_disk_kv_direct_mount_policy(-1, true, t));
        CHECK(!metal_disk_kv_direct_mount_policy(-1, false, t));
        CHECK(!metal_disk_kv_direct_mount_policy(0, true, t));
        CHECK(metal_disk_kv_direct_mount_policy(1, false, t));
        const MetalTierDefaults d_off = metal_tier_defaults(t, false);
        CHECK(!d_off.fast_load_auto);
        CHECK(!d_off.grow_fast_load);
        CHECK(!d_off.disk_kv_direct_mount);
        CHECK(!d_off.aimd_uma);
        CHECK(!d_off.pool_uncached_512);
        CHECK(d_off.moe_agg_window == 0);
        CHECK(!d_off.auto_ple_direct);
        CHECK(!d_off.ple_global_prefetch);
    }

    // Strict zero-extrapolation negative matrix: every sibling and unmeasured tier keeps
    // moe_agg_window == 0, auto_ple_direct == false, ple_global_prefetch == false, and unchanged
    // grow_fast_load, fast_load_auto, and disk_kv_direct_mount.
    struct ExcludedCase {
        MetalHwTopo topo;
        bool expect_grow_fast_load;
        bool expect_fast_load;
        bool expect_disk_kv_dm;
    };
    const ExcludedCase excluded[] = {
        // M3 <= 16 GiB (and 18 GiB / 32 GiB boundaries)
        {make_topo(false, false, 15,  8, 16 * GiB), false, false, false},
        {make_topo(false, false, 15, 10, 16 * GiB), false, false, false},
        {make_topo(false, false, 15, 10, 18 * GiB), false, false, false},
        {make_topo(false, false, 15, 10, 32 * GiB), false, false, false},
        // M3 Pro (14c / 18c)
        {make_topo(false, false, 15, 14, 18 * GiB), false, false, false},
        {make_topo(false, false, 15, 14, 24 * GiB), false, false, false},
        {make_topo(false, false, 15, 18, 24 * GiB), false, false, false},
        {make_topo(false, false, 15, 18, 36 * GiB), false, false, false},
        // M3 Max (30c / 40c)
        {make_topo(false, false, 15, 30, 36 * GiB), false, false, false},
        {make_topo(false, false, 15, 30, 96 * GiB), false, false, false},
        {make_topo(false, false, 15, 40, 64 * GiB), false, false, false},
        {make_topo(false, false, 15, 40, 128 * GiB), false, false, false},
        // M4 16 GiB (unchanged true), M4 24 GiB, M4 Pro (20c)
        {make_topo(false, false, 16, 10, 16 * GiB), true,  true,  true},
        {make_topo(false, false, 16, 10, 24 * GiB), false, false, false},
        {make_topo(false, false, 16, 20, 24 * GiB), false, false, false},
        {make_topo(false, false, 16, 20, 48 * GiB), false, false, false},
        // Apple10 M5 16 GiB (8c unchanged true, 10c false), Apple10 Pro 64 GiB, Apple10 Ultra 256 GiB
        {make_topo(true,  false, 17,  8, 16 * GiB), true,  true,  true},
        {make_topo(true,  false, 17, 10, 16 * GiB), false, false, false},
        {make_topo(true,  false, 17, 20, 64 * GiB), true,  true,  false},
        {make_topo(true,  false, 17, 64, 256 * GiB), false, true,  false},
        // Apple11 M6 24 GiB
        {make_topo(true,  true,  18, 12, 24 * GiB), false, false, false},
        // M1 / M2 (gen=13 / 14)
        {make_topo(false, false, 13,  8, 16 * GiB), false, false, false},
        {make_topo(false, false, 13,  8, 24 * GiB), false, false, false},
        {make_topo(false, false, 14, 10, 16 * GiB), false, false, false},
        {make_topo(false, false, 14, 10, 24 * GiB), false, false, false},
    };
    for (const ExcludedCase& c : excluded) {
        CHECK(!is_apple9_m3_24g_tier(c.topo));
        const MetalTierDefaults d_on = metal_tier_defaults(c.topo, true);
        CHECK(d_on.moe_agg_window == 0);
        CHECK(!d_on.auto_ple_direct);
        CHECK(!d_on.ple_global_prefetch);
        CHECK(d_on.grow_fast_load == c.expect_grow_fast_load);
        CHECK(d_on.fast_load_auto == c.expect_fast_load);
        CHECK(d_on.disk_kv_direct_mount == c.expect_disk_kv_dm);
        CHECK(d_on.aimd_uma == (is_apple9_m4_tier(c.topo) || is_apple10_m5_16g_tier(c.topo)));
        CHECK(d_on.pool_uncached_512 == is_apple10_m5_16g_tier(c.topo));
        const MetalTierDefaults d_broad = metal_tier_defaults(c.topo, true, /*m3_broad_opt=*/true);
        CHECK(!d_broad.auto_ple_direct);
        CHECK(!d_broad.ple_global_prefetch);
        const MetalTierDefaults d_off = metal_tier_defaults(c.topo, false);
        CHECK(!d_off.fast_load_auto);
        CHECK(!d_off.grow_fast_load);
        CHECK(!d_off.disk_kv_direct_mount);
        CHECK(!d_off.aimd_uma);
        CHECK(!d_off.pool_uncached_512);
        CHECK(d_off.moe_agg_window == 0);
        CHECK(!d_off.auto_ple_direct);
        CHECK(!d_off.ple_global_prefetch);
    }
}

void test_metal3_wave1_compute_graduation_and_m4_isolation() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct Wave1Guard {
        bool had_k8 = false;
        bool had_q6k = false;
        std::string saved_k8;
        std::string saved_q6k;

        Wave1Guard() {
            if (const char* v = std::getenv("STRATA_METAL_PLANAR_Q8_K8")) {
                had_k8 = true;
                saved_k8 = v;
            }
            if (const char* v = std::getenv("STRATA_METAL_PLANAR_Q6K")) {
                had_q6k = true;
                saved_q6k = v;
            }
        }
        ~Wave1Guard() {
            set_hw_topo_override_for_test(nullptr);
            set_metal_autotune_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_mm_backend_for_test(-1);
            set_metal_m3_bf16_f16_for_test(-1);
            set_metal_gdn_wy_m3_for_test(-1);
            if (had_k8) setenv("STRATA_METAL_PLANAR_Q8_K8", saved_k8.c_str(), 1);
            else unsetenv("STRATA_METAL_PLANAR_Q8_K8");
            if (had_q6k) setenv("STRATA_METAL_PLANAR_Q6K", saved_q6k.c_str(), 1);
            else unsetenv("STRATA_METAL_PLANAR_Q6K");
        }
    } guard;

    // 1. Tier defaults whitelist (m3_broad_opt=false):
    //    - apple9-m4-16g and apple10-64g+: both m3_bf16_f16 and gdn_wy_m3 ON under autotune=true.
    //    - apple9-m3-24g (8c/10c): gdn_wy_m3 ON under autotune=true while m3_bf16_f16 stays false.
    const MetalHwTopo graduated[] = {
        make_topo(false, false, 16,  8, 16),  // apple9-m4-16g (8c)
        make_topo(false, false, 16, 10, 16),  // apple9-m4-16g (10c)
        make_topo(false, false, 16, 16, 18),  // apple9-m4-16g (16c <= 18G)
        make_topo(true,  false, 17, 16, 64),  // apple10-64g+ (16c)
        make_topo(true,  false, 17, 20, 64),  // apple10-64g+ (20c)
        make_topo(true,  false, 17, 24, 64),  // apple10-64g+ (24c)
        make_topo(true,  false, 17, 20, 96),  // apple10-64g+ (20c 96G)
    };
    for (const MetalHwTopo& t : graduated) {
        const MetalTierDefaults d_on = metal_tier_defaults(t, /*autotune=*/true, /*m3_broad_opt=*/false);
        CHECK(d_on.m3_bf16_f16 && d_on.gdn_wy_m3);
        const MetalTierDefaults d_off = metal_tier_defaults(t, /*autotune=*/false, /*m3_broad_opt=*/false);
        CHECK(!d_off.m3_bf16_f16 && !d_off.gdn_wy_m3);
    }
    for (const MetalHwTopo& t : {make_topo(false, false, 15,  8, 24),
                                 make_topo(false, false, 15, 10, 24)}) {
        const MetalTierDefaults d_on = metal_tier_defaults(t, /*autotune=*/true, /*m3_broad_opt=*/false);
        CHECK(!d_on.m3_bf16_f16 && d_on.gdn_wy_m3);
        const MetalTierDefaults d_off = metal_tier_defaults(t, /*autotune=*/false, /*m3_broad_opt=*/false);
        CHECK(!d_off.m3_bf16_f16 && !d_off.gdn_wy_m3);
    }

    // Strictly OFF on ALL unmeasured tiers (zero extrapolation) and when autotune=false.
    const MetalHwTopo unmeasured[] = {
        make_topo(false, false, 15, 10,  16),  // apple9-stream-base (M3 16G)
        make_topo(false, false, 16, 10,  24),  // apple9-stream-base (M4 24G)
        make_topo(false, false, 15, 14,  18),  // apple9-stream-base (M3 Pro 18G)
        make_topo(false, false, 16, 10,  32),  // apple9-base (M4 32G)
        make_topo(false, false, 16, 20,  48),  // apple9-base (M4 Pro 48G)
        make_topo(false, false, 15, 40, 128),  // apple9-base (M3 Max 128G)
        make_topo(true,  false, 17,  8,  16),  // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),  // apple10-stream-base (10c 16G)
        make_topo(true,  false, 17, 10,  24),  // apple10-stream-base (10c 24G)
        make_topo(true,  false, 17, 16,  36),  // apple10-stream-base (16c 36G)
        make_topo(true,  false, 17, 32,  64),  // apple10-base-64g+ (32c)
        make_topo(true,  false, 17, 40, 128),  // apple10-base-64g+ (40c)
        make_topo(true,  false, 17, 48,  64),  // apple10-base-64g+ (48c <96G)
        make_topo(true,  false, 17, 48,  96),  // apple10-ultra-96g+ (48c)
        make_topo(true,  false, 17, 64, 256),  // apple10-ultra-96g+ (64c)
        make_topo(false, false, 13,  8,  16),  // Apple7 M1 16G
        make_topo(false, false, 13, 32,  64),  // Apple7 M1 Max 64G
        make_topo(false, false, 14, 10,  24),  // Apple8 M2 24G
        make_topo(true,  false, 17, 20,  48),  // Apple10 48G baseline
        make_topo(true,  true,  18, 12,  24),  // Apple11 24G
        make_topo(true,  true,  18, 20,  64),  // Apple11 64G
        make_topo(true,  true,  18, 64, 256),  // Apple11 256G
    };
    for (const MetalHwTopo& t : unmeasured) {
        for (bool at : {true, false}) {
            const MetalTierDefaults d = metal_tier_defaults(t, at, /*m3_broad_opt=*/false);
            CHECK(!d.m3_bf16_f16 && !d.gdn_wy_m3);
        }
    }

    // 2. Shared gdn_wy_m3 backend eligibility predicate + runtime getter isolation:
    //    - Metal3Simdgroup: m3_bf16_f16 active on apple9-m4-16g & apple10-64g+ (false on apple9-m3-24g);
    //      gdn_wy_m3 active on apple9-m4-16g, apple9-m3-24g, and apple10-64g+.
    //    - Metal4Mpp: m3_bf16_f16 stays strictly OFF on all tiers (mm_gemm_ex only dispatches it under Metal3Simdgroup);
    //      metal_gdn_wy_m3_backend_eligible() and runtime gdn_wy_m3 are ON strictly on verified Apple9 tiers
    //      (apple9-m4-16g and apple9-m3-24g, where Apple10 Metal 4 gdn_mpp is OFF) and strictly OFF on unmeasured
    //      Apple9, apple10-64g+ (zero Apple10 Metal 4 leak!), and all other tiers.
    //    - Scalar (MmBackend::None): both strictly OFF on all tiers.
    const MetalHwTopo m4_16g = make_topo(false, false, 16, 10, 16);
    const MetalHwTopo m3_8c_24g = make_topo(false, false, 15, 8, 24);
    const MetalHwTopo m3_10c_24g = make_topo(false, false, 15, 10, 24);
    const MetalHwTopo m5_pro_64g = make_topo(true, false, 17, 20, 64);
    const MetalHwTopo m5_ult_64c_256g = make_topo(true, false, 17, 64, 256);

    for (const MetalHwTopo& a9_verified : {m4_16g, m3_8c_24g, m3_10c_24g}) {
        CHECK(metal_gdn_wy_m3_backend_eligible(a9_verified, /*m3=*/true, /*m4=*/false));
        CHECK(metal_gdn_wy_m3_backend_eligible(a9_verified, /*m3=*/false, /*m4=*/true));
        CHECK(!metal_gdn_wy_m3_backend_eligible(a9_verified, /*m3=*/false, /*m4=*/false));
    }
    for (const MetalHwTopo& non_a9_verified : {m5_pro_64g, m5_ult_64c_256g,
                                               make_topo(false, false, 15, 10, 16),  // apple9-m3-16g
                                               make_topo(false, false, 15, 10, 18),  // apple9-m3-18g
                                               make_topo(false, false, 15, 14, 24),  // apple9-m3-pro-14c-24g
                                               make_topo(false, false, 16, 10, 24),  // apple9-m4-24g
                                               make_topo(true,  false, 17,  8, 16),  // apple10-m5-16g
                                               make_topo(false, false, 13,  8, 16),  // Apple7 M1 16G
                                               make_topo(true,  true,  18, 20, 64)}) { // Apple11
        CHECK(metal_gdn_wy_m3_backend_eligible(non_a9_verified, /*m3=*/true, /*m4=*/false));
        CHECK(!metal_gdn_wy_m3_backend_eligible(non_a9_verified, /*m3=*/false, /*m4=*/true));
        CHECK(!metal_gdn_wy_m3_backend_eligible(non_a9_verified, /*m3=*/false, /*m4=*/false));
    }

    const bool bf16_env_unset = (parse_optional_bool_env("STRATA_METAL_M3_BF16_F16") < 0);
    const bool wy_env_unset = (parse_optional_bool_env("STRATA_METAL_GDN_WY_M3") < 0);

    set_metal_m3_broad_opt_override_for_test(0);
    set_metal_autotune_override_for_test(1);
    set_metal_m3_bf16_f16_for_test(-1);
    set_metal_gdn_wy_m3_for_test(-1);

    for (const MetalHwTopo& t : {m4_16g, m3_8c_24g, m3_10c_24g, m5_pro_64g}) {
        set_hw_topo_override_for_test(&t);
        const bool expect_bf16_m3_on = !is_apple9_m3_24g_tier(t);

        // Under Metal3Simdgroup: gdn_wy_m3 turns ON on all 4; m3_bf16_f16 ON on m4_16g & m5_pro_64g (OFF on m3_24g).
        set_mm_backend_for_test(int(MmBackend::Metal3Simdgroup));
        if (mm_backend() == MmBackend::Metal3Simdgroup) {
            if (bf16_env_unset) CHECK(metal_m3_bf16_f16_enabled() == expect_bf16_m3_on);
            if (wy_env_unset) CHECK(metal_gdn_wy_m3_enabled());

            set_metal_m3_bf16_f16_for_test(0);
            set_metal_gdn_wy_m3_for_test(0);
            CHECK(!metal_m3_bf16_f16_enabled());
            CHECK(!metal_gdn_wy_m3_enabled());
            set_metal_m3_bf16_f16_for_test(-1);
            set_metal_gdn_wy_m3_for_test(-1);

            set_metal_autotune_override_for_test(0);
            if (bf16_env_unset) CHECK(!metal_m3_bf16_f16_enabled());
            if (wy_env_unset) CHECK(!metal_gdn_wy_m3_enabled());
            set_metal_autotune_override_for_test(1);
        }

        // Under Metal4Mpp: m3_bf16_f16 stays strictly OFF on all tiers (mm_gemm_ex only uses it under Metal3Simdgroup);
        // gdn_wy_m3 is ON strictly on verified Apple9 tiers (apple9-m4-16g, apple9-m3-24g) and strictly OFF on apple10-64g+.
        set_mm_backend_for_test(int(MmBackend::Metal4Mpp));
        if (mm_backend() == MmBackend::Metal4Mpp) {
            const bool expect_wy_m4_on = is_apple9_verified_tier(t);
            if (bf16_env_unset) CHECK(!metal_m3_bf16_f16_enabled());
            if (wy_env_unset) CHECK(metal_gdn_wy_m3_enabled() == expect_wy_m4_on);
            if (expect_wy_m4_on) {
                set_metal_gdn_wy_m3_for_test(0);
                CHECK(!metal_gdn_wy_m3_enabled());
                set_metal_gdn_wy_m3_for_test(-1);

                set_metal_autotune_override_for_test(0);
                if (wy_env_unset) CHECK(!metal_gdn_wy_m3_enabled());
                set_metal_autotune_override_for_test(1);
            }
        }

        // Under scalar (MmBackend::None): BOTH must stay strictly OFF.
        set_mm_backend_for_test(0);
        if (bf16_env_unset) CHECK(!metal_m3_bf16_f16_enabled());
        if (wy_env_unset) CHECK(!metal_gdn_wy_m3_enabled());
    }

    // 2b. STRATA_METAL_QSA_SCORE_M3_U16 strict verified Apple9 (apple9-m4-16g, apple9-m3-24g) whitelist & rollback.
    {
        struct QsaM3Guard {
            ~QsaM3Guard() { strata::poly::set_qsa_score_m3_u16_for_test(-1); }
        } qsa_m3_guard;
        const bool qsa_m3_env_unset = (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_M3_U16") < 0);
        for (const MetalHwTopo& t : {make_topo(false, false, 16,  8, 16),
                                     make_topo(false, false, 16, 10, 16),
                                     make_topo(false, false, 16, 16, 18),
                                     m3_8c_24g,
                                     m3_10c_24g}) {
            CHECK(metal_tier_defaults(t, true, false).qsa_score_m3_u16);
            CHECK(metal_tier_defaults(t, true, true).qsa_score_m3_u16);
            CHECK(!metal_tier_defaults(t, false, false).qsa_score_m3_u16);
            CHECK(!metal_tier_defaults(t, false, true).qsa_score_m3_u16);
        }
        for (const MetalHwTopo& t : unmeasured) {
            CHECK(!metal_tier_defaults(t, true, false).qsa_score_m3_u16);
            CHECK(!metal_tier_defaults(t, true, true).qsa_score_m3_u16);
            CHECK(!metal_tier_defaults(t, false, false).qsa_score_m3_u16);
        }
        for (const MetalHwTopo& t : {make_topo(true, false, 17, 16, 64),
                                     make_topo(true, false, 17, 20, 64),
                                     make_topo(true, false, 17, 24, 64),
                                     make_topo(true, false, 17, 20, 96)}) {
            CHECK(!metal_tier_defaults(t, true, false).qsa_score_m3_u16);
            CHECK(!metal_tier_defaults(t, true, true).qsa_score_m3_u16);
        }

        for (const MetalHwTopo& verified : {m4_16g, m3_8c_24g, m3_10c_24g}) {
            set_hw_topo_override_for_test(&verified);
            set_metal_autotune_override_for_test(1);
            set_metal_m3_broad_opt_override_for_test(0);
            strata::poly::set_qsa_score_m3_u16_for_test(-1);
            if (qsa_m3_env_unset) CHECK(strata::poly::q4_metal_qsa_score_m3_u16_enabled());
            strata::poly::set_qsa_score_m3_u16_for_test(0);
            CHECK(!strata::poly::q4_metal_qsa_score_m3_u16_enabled());
            strata::poly::set_qsa_score_m3_u16_for_test(1);
            CHECK(strata::poly::q4_metal_qsa_score_m3_u16_enabled());
            strata::poly::set_qsa_score_m3_u16_for_test(-1);
            set_metal_autotune_override_for_test(0);
            if (qsa_m3_env_unset) CHECK(!strata::poly::q4_metal_qsa_score_m3_u16_enabled());
            set_metal_autotune_override_for_test(1);
        }

        for (const MetalHwTopo& non_ver : {m5_pro_64g, m5_ult_64c_256g,
                                           make_topo(false, false, 15, 10, 16),
                                           make_topo(false, false, 16, 10, 24)}) {
            set_hw_topo_override_for_test(&non_ver);
            if (qsa_m3_env_unset) CHECK(!strata::poly::q4_metal_qsa_score_m3_u16_enabled());
        }
    }

    // 2c. Verified Apple9 whitelist & rollback for prefill_gr_f16, qsa_score_v3/v4, qsa_score_v3_stream, qsa_score_m3_u16:
    //     - apple9-m4-16g: all 5 ON under autotune=true; OFF under autotune=false.
    //     - apple9-m3-24g (8c/10c): qsa_score_v3/v4/v3_stream/m3_u16 ON and prefill_gr_f16 strictly OFF under autotune=true;
    //       all 5 OFF under autotune=false.
    {
        struct QsaV3Guard {
            ~QsaV3Guard() {
                strata::poly::set_qsa_score_v3_for_test(-1);
                set_qsa_score_v4_for_test(-1);
            }
        } qsa_v3_guard;
        const bool qsa_v3_env_unset = (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_V3") < 0);
        const bool qsa_v4_env_unset = (parse_optional_bool_env("STRATA_METAL_QSA_SCORE_V4") < 0);
        for (const MetalHwTopo& t : {make_topo(false, false, 16,  8, 16),
                                     make_topo(false, false, 16, 10, 16),
                                     make_topo(false, false, 16, 16, 18)}) {
            const MetalTierDefaults d_on = metal_tier_defaults(t, true, false);
            const MetalTierDefaults d_broad = metal_tier_defaults(t, true, true);
            const MetalTierDefaults d_off = metal_tier_defaults(t, false, false);
            const MetalTierDefaults d_off_b = metal_tier_defaults(t, false, true);
            CHECK(d_on.prefill_gr_f16 && d_on.qsa_score_v3 && d_on.qsa_score_v4 &&
                  d_on.qsa_score_v3_stream && d_on.qsa_score_m3_u16);
            CHECK(d_broad.prefill_gr_f16 && d_broad.qsa_score_v3 && d_broad.qsa_score_v4 &&
                  d_broad.qsa_score_v3_stream && d_broad.qsa_score_m3_u16);
            CHECK(!d_off.prefill_gr_f16 && !d_off.qsa_score_v3 && !d_off.qsa_score_v4 &&
                  !d_off.qsa_score_v3_stream && !d_off.qsa_score_m3_u16);
            CHECK(!d_off_b.prefill_gr_f16 && !d_off_b.qsa_score_v3 && !d_off_b.qsa_score_v4 &&
                  !d_off_b.qsa_score_v3_stream && !d_off_b.qsa_score_m3_u16);
        }
        for (const MetalHwTopo& t : {m3_8c_24g, m3_10c_24g}) {
            const MetalTierDefaults d_on = metal_tier_defaults(t, true, false);
            const MetalTierDefaults d_broad = metal_tier_defaults(t, true, true);
            const MetalTierDefaults d_off = metal_tier_defaults(t, false, false);
            const MetalTierDefaults d_off_b = metal_tier_defaults(t, false, true);
            CHECK(!d_on.prefill_gr_f16 && d_on.qsa_score_v3 && d_on.qsa_score_v4 &&
                  d_on.qsa_score_v3_stream && d_on.qsa_score_m3_u16);
            CHECK(!d_broad.prefill_gr_f16 && d_broad.qsa_score_v3 && d_broad.qsa_score_v4 &&
                  d_broad.qsa_score_v3_stream && d_broad.qsa_score_m3_u16);
            CHECK(!d_off.prefill_gr_f16 && !d_off.qsa_score_v3 && !d_off.qsa_score_v4 &&
                  !d_off.qsa_score_v3_stream && !d_off.qsa_score_m3_u16);
            CHECK(!d_off_b.prefill_gr_f16 && !d_off_b.qsa_score_v3 && !d_off_b.qsa_score_v4 &&
                  !d_off_b.qsa_score_v3_stream && !d_off_b.qsa_score_m3_u16);
        }
        // Strictly OFF on ALL non-verified tiers (including apple10-m5-16g, apple10-64g+, apple10-ultra-96g+,
        // apple9-stream-base [M3 16G, M4 24G, M3 Pro 18G], Apple7/8, Apple11).
        for (const MetalHwTopo& t : unmeasured) {
            for (bool broad : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad);
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad);
                CHECK(!d_on.prefill_gr_f16 && !d_on.qsa_score_v3_stream);
                CHECK(!d_off.prefill_gr_f16 && !d_off.qsa_score_v3_stream);
                if (!t.is_apple10) {
                    CHECK(!d_on.qsa_score_v3);
                    CHECK(!d_on.qsa_score_v4);
                }
            }
        }
        for (const MetalHwTopo& t : {make_topo(true, false, 17, 16, 64),
                                     make_topo(true, false, 17, 20, 64),
                                     make_topo(true, false, 17, 24, 64),
                                     make_topo(true, false, 17, 20, 96)}) {
            CHECK(!metal_tier_defaults(t, true, false).prefill_gr_f16);
            CHECK(!metal_tier_defaults(t, true, true).prefill_gr_f16);
            CHECK(!metal_tier_defaults(t, true, false).qsa_score_v3_stream);
            CHECK(!metal_tier_defaults(t, true, true).qsa_score_v3_stream);
        }

        // Dynamic runtime getter verification for qsa_score_v3, qsa_score_v3_stream, and qsa_score_v4 on verified Apple9.
        for (const MetalHwTopo& verified : {m4_16g, m3_8c_24g, m3_10c_24g}) {
            set_hw_topo_override_for_test(&verified);
            set_metal_autotune_override_for_test(1);
            set_metal_m3_broad_opt_override_for_test(0);
            strata::poly::set_qsa_score_v3_for_test(-1);
            set_qsa_score_v4_for_test(-1);
            if (qsa_v3_env_unset) {
                CHECK(strata::poly::q4_metal_qsa_score_v3_enabled());
                CHECK(strata::poly::q4_metal_qsa_score_v3_stream_enabled());
            }
            if (qsa_v4_env_unset) CHECK(qsa_score_v4_enabled());
            strata::poly::set_qsa_score_v3_for_test(0);
            CHECK(!strata::poly::q4_metal_qsa_score_v3_enabled());
            CHECK(!strata::poly::q4_metal_qsa_score_v3_stream_enabled());
            strata::poly::set_qsa_score_v3_for_test(1);
            CHECK(strata::poly::q4_metal_qsa_score_v3_stream_enabled());
            strata::poly::set_qsa_score_v3_for_test(-1);
            set_metal_autotune_override_for_test(0);
            if (qsa_v3_env_unset) {
                CHECK(!strata::poly::q4_metal_qsa_score_v3_enabled());
                CHECK(!strata::poly::q4_metal_qsa_score_v3_stream_enabled());
            }
            if (qsa_v4_env_unset) CHECK(!qsa_score_v4_enabled());
            set_metal_autotune_override_for_test(1);
        }

        // Zero leakage onto non-verified tiers (apple10-*, apple9-m3-16g, apple9-m4-24g).
        const MetalHwTopo m5_8c_16g = make_topo(true, false, 17, 8, 16);
        for (const MetalHwTopo& non_ver : {m5_8c_16g, m5_pro_64g, m5_ult_64c_256g,
                                           make_topo(false, false, 15, 10, 16),
                                           make_topo(false, false, 16, 10, 24)}) {
            set_hw_topo_override_for_test(&non_ver);
            strata::poly::set_qsa_score_v3_for_test(-1);
            CHECK(!strata::poly::q4_metal_qsa_score_v3_stream_enabled());
            strata::poly::set_qsa_score_v3_for_test(1);
            CHECK(!strata::poly::q4_metal_qsa_score_v3_stream_enabled());
        }
        strata::poly::set_qsa_score_v3_for_test(-1);
    }

    // 3. Planar repack Metal 3 guard on apple10-64g+ and apple10-ultra-96g+.
    for (const MetalHwTopo& t : {m5_pro_64g, m5_ult_64c_256g}) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        unsetenv("STRATA_METAL_PLANAR_Q6K");

        // Unset env under Metal3Simdgroup and scalar -> strictly Off.
        for (int be : {int(MmBackend::Metal3Simdgroup), int(MmBackend::None)}) {
            set_mm_backend_for_test(be);
            CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
            CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KOff);
        }

        // Unset env under Metal4Mpp (when supported by host OS) -> tier defaults active; autotune=0 rolls back.
        set_mm_backend_for_test(int(MmBackend::Metal4Mpp));
        if (mm_backend() == MmBackend::Metal4Mpp) {
            CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Dense);
            CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KAll);
            set_metal_autotune_override_for_test(0);
            CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Off);
            CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KOff);
            set_metal_autotune_override_for_test(1);
        }

        // Explicit env overrides remain honored even under Metal3Simdgroup.
        set_mm_backend_for_test(int(MmBackend::Metal3Simdgroup));
        setenv("STRATA_METAL_PLANAR_Q8_K8", "dense", 1);
        setenv("STRATA_METAL_PLANAR_Q6K", "all", 1);
        CHECK(strata::poly::metal_planar_q8_k8_mode() == strata::poly::kPlanarQ8K8Dense);
        CHECK(strata::poly::metal_planar_q6k_mode() == strata::poly::kPlanarQ6KAll);
        unsetenv("STRATA_METAL_PLANAR_Q8_K8");
        unsetenv("STRATA_METAL_PLANAR_Q6K");
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_b64_widem_serve_warmup_graduation() {
    ScopedBroadOptOverride broad_off(0);
    auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib, bool a11 = false) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const MetalHwTopo a10_pro_20c_64g = make_topo(true, 17, 20, 64);
    const MetalHwTopo a10_m5_16g      = make_topo(true, 17, 8, 16);
    const MetalHwTopo a9_m4_16g       = make_topo(false, 16, 10, 16);
    const MetalHwTopo a9_m3_24g       = make_topo(false, 15, 10, 24);
    const MetalHwTopo a10_pro_20c_48g = make_topo(true, 17, 20, 48);
    const MetalHwTopo a10_12c_64g     = make_topo(true, 17, 12, 64);
    const MetalHwTopo a10_max_32c_64g = make_topo(true, 17, 32, 64);
    const MetalHwTopo a10_ultra_96g   = make_topo(true, 17, 64, 96);

    // 1. apple10-64g+ (20c, 64 GiB): dense_a10_b64, dense_a10_widem, and serve_warmup_spec ON under autotune=1.
    {
        CHECK(std::strcmp(metal_tier_profile_name(a10_pro_20c_64g, true), "apple10-64g+") == 0);
        const MetalTierDefaults d = metal_tier_defaults(a10_pro_20c_64g, true);
        CHECK(d.dense_a10_b64);
        CHECK(d.dense_a10_widem);
        CHECK(d.serve_warmup_spec);
    }

    // 2. STRATA_METAL_AUTOTUNE=0 rolls all three back to false.
    {
        const MetalTierDefaults d_off = metal_tier_defaults(a10_pro_20c_64g, false);
        CHECK(!d_off.dense_a10_b64);
        CHECK(!d_off.dense_a10_widem);
        CHECK(!d_off.serve_warmup_spec);
    }

    // 3. Unmeasured and non-Pro tiers stay strictly isolated:
    //    - apple10-m5-16g, apple9-m4-16g, apple9-m3-24g, 48G, 12c, and apple10-base-64g+ (32c) keep all three false.
    for (const MetalHwTopo& t : {a10_m5_16g, a9_m4_16g, a9_m3_24g, a10_pro_20c_48g, a10_12c_64g, a10_max_32c_64g}) {
        const MetalTierDefaults d = metal_tier_defaults(t, true);
        CHECK(!d.dense_a10_b64);
        CHECK(!d.dense_a10_widem);
        CHECK(!d.serve_warmup_spec);
    }

    //    - apple10-ultra-96g+ preserves its existing dense_a10_b64=true / dense_a10_widem=true and keeps serve_warmup_spec=false.
    {
        CHECK(std::strcmp(metal_tier_profile_name(a10_ultra_96g, true), "apple10-ultra-96g+") == 0);
        const MetalTierDefaults d = metal_tier_defaults(a10_ultra_96g, true);
        CHECK(d.dense_a10_b64);
        CHECK(d.dense_a10_widem);
        CHECK(!d.serve_warmup_spec);
    }

    // 4. Runtime getters reflect synthetic topology override and STRATA_METAL_AUTOTUNE=0 rollback cleanly.
    const MetalHwTopo orig = hw_topo();
    struct ResetGuard {
        ~ResetGuard() {
            set_hw_topo_override_for_test(nullptr);
            set_metal_autotune_override_for_test(-1);
        }
    } reset_guard;

    set_hw_topo_override_for_test(&a10_pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64") < 0) CHECK(dense_a10_b64_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_WIDEM") < 0) CHECK(dense_a10_widem_flag_on());
    CHECK(metal_tier_defaults_now().serve_warmup_spec);

    set_metal_autotune_override_for_test(0);
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64") < 0) CHECK(!dense_a10_b64_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_WIDEM") < 0) CHECK(!dense_a10_widem_flag_on());
    CHECK(!metal_tier_defaults_now().serve_warmup_spec);

    set_hw_topo_override_for_test(&a10_max_32c_64g);
    set_metal_autotune_override_for_test(1);
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64") < 0) CHECK(!dense_a10_b64_flag_on());
    if (parse_optional_bool_env("STRATA_METAL_DENSE_A10_WIDEM") < 0) CHECK(!dense_a10_widem_flag_on());
    CHECK(!metal_tier_defaults_now().serve_warmup_spec);

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_ultra_harvest_3switch_defaults() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            strata::poly::gpu_topk_set_override(-1);
            strata::poly::metal_a10_1pass_fuse_set_override(-1);
            strata::poly::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
            set_hw_topo_override_for_test(nullptr);
            set_metal_autotune_override_for_test(-1);
        }
    } guard;

    // 1. Exhaustive synthetic MetalHwTopo tier-default matrix (zero live-host dependence).
    //    Positive: strictly apple10-ultra-96g+ (gpu_gen == 17, is_apple10, !is_apple11, >= 48c, >= 96 GiB).
    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64,  96),
        make_topo(true, false, 17, 64, 256),
        make_topo(true, false, 17, 80, 512),
    };
    const std::string kExpectedA10Prec =
        "dense_a10_fast_math,df2_kv_fp16,qsa_a10_fexp,qsa_decode_u16,"
        "prefill_a10_i8,gr_prefill_i8,gdn_v2_fp16_out,qsa_score_v3_u16,df2_ctx_mpp";
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-ultra-96g+") == 0);
        const MetalTierDefaults d_on = metal_tier_defaults(t, true, false);
        CHECK(d_on.a10_1pass_fuse);
        CHECK(d_on.qsa_nvfp4_pfx_f16);
        CHECK(d_on.gpu_topk);
        // All 3 harvested switches are lossless -> precision flags remain unchanged.
        CHECK(format_metal_tier_precision_flags(d_on) == kExpectedA10Prec);

        // STRATA_METAL_AUTOTUNE=0 rolls all 3 back to false.
        const MetalTierDefaults d_off = metal_tier_defaults(t, false, false);
        CHECK(!d_off.a10_1pass_fuse && !d_off.qsa_nvfp4_pfx_f16 && !d_off.gpu_topk);
    }

    //    Negative: zero extrapolation across ALL non-Ultra tiers, exact boundaries, and broad opt-in.
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(true,  false, 17, 47,  96),              // 47c (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1),// 48c (96 GiB - 1 byte)
        make_topo(true,  false, 17, 48,  64),              // 48c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 40, 128),              // apple10-base-64g+ (40c Max)
        make_topo(true,  false, 17, 32,  64),              // apple10-base-64g+ (32c Max)
        make_topo(true,  false, 17, 16,  64),              // apple10-64g+ (16c Pro)
        make_topo(true,  false, 17, 20,  64),              // apple10-64g+ (20c Pro)
        make_topo(true,  false, 17, 24,  64),              // apple10-64g+ (24c Pro)
        make_topo(true,  false, 17, 20,  96),              // apple10-64g+ (20c Pro 96G)
        make_topo(true,  false, 17, 20,  48),              // baseline (20c 48G)
        make_topo(true,  false, 17,  8,  16),              // apple10-m5-16g
        make_topo(true,  false, 17, 10,  24),              // apple10-stream-base
        make_topo(false, false, 16, 10,  16),              // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),              // apple9-m3-24g
        make_topo(false, false, 15, 40, 128),              // apple9-base
        make_topo(false, false, 13,  8,  16),              // Apple7 baseline
        make_topo(false, false, 14, 10,  24),              // Apple8 baseline
        make_topo(true,  true,  17, 64, 256),              // Apple11 flag
        make_topo(true,  false, 18, 64, 256),              // Apple11 gen=18
        make_topo(true,  true,  18, 64, 256),              // Apple11 flag + gen=18
        make_topo(false, false, 17, 64, 256),              // !is_apple10
    };
    for (const MetalHwTopo& t : non_ultra_tiers) {
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                const MetalTierDefaults d = metal_tier_defaults(t, at, broad);
                CHECK(!d.a10_1pass_fuse);
                CHECK(!d.qsa_nvfp4_pfx_f16);
                CHECK(d.gpu_topk == (at && is_apple10_pro_64g_tier(t)));
                CHECK(metal_apple10_64g_fast_enabled(t, at) == (at && is_apple10_pro_64g_tier(t)));
            }
        }
    }

    // 2. gpu_topk_enabled() Metal tri-state precedence (override > explicit env > tier default).
    const MetalHwTopo a10_ultra = make_topo(true, false, 17, 64, 256);
    const MetalHwTopo a10_pro   = make_topo(true, false, 17, 20,  64);
    const MetalHwTopo a9_m4     = make_topo(false, false, 16, 10, 16);
    strata::poly::gpu_topk_set_override(-1);
    if (parse_optional_bool_env("STRATA_POLY_GPU_TOPK") < 0) {
        for (const MetalHwTopo& t_on : {a10_ultra, a10_pro}) {
            set_metal_autotune_override_for_test(1);
            set_hw_topo_override_for_test(&t_on);
            CHECK(strata::poly::gpu_topk_enabled());
            CHECK(metal_apple10_64g_fast_enabled());
            set_metal_autotune_override_for_test(0);
            CHECK(!strata::poly::gpu_topk_enabled());
            CHECK(!metal_apple10_64g_fast_enabled());
        }
        set_metal_autotune_override_for_test(1);

        for (const MetalHwTopo& t : {a9_m4, make_topo(true, false, 17, 8, 16),
                                     make_topo(true, false, 17, 40, 128),
                                     make_topo(true, false, 17, 20, 48),
                                     make_topo(true, true, 18, 64, 256)}) {
            set_hw_topo_override_for_test(&t);
            CHECK(!strata::poly::gpu_topk_enabled());
            CHECK(!metal_apple10_64g_fast_enabled());
        }
    }
    set_hw_topo_override_for_test(&a10_ultra);
    set_metal_autotune_override_for_test(1);
    strata::poly::gpu_topk_set_override(0);
    CHECK(!strata::poly::gpu_topk_enabled());
    strata::poly::gpu_topk_set_override(1);
    CHECK(strata::poly::gpu_topk_enabled());
    set_hw_topo_override_for_test(&a9_m4);
    set_metal_autotune_override_for_test(0);
    CHECK(strata::poly::gpu_topk_enabled());
    strata::poly::gpu_topk_set_override(0);
    CHECK(!strata::poly::gpu_topk_enabled());
    strata::poly::gpu_topk_set_override(-1);

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_ultra_0env_graduation() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct EnvBackup {
        const char* name;
        bool had = false;
        std::string val;
        explicit EnvBackup(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                val = v;
            }
        }
        void unset() const { unsetenv(name); }
        void set(const char* v) const { setenv(name, v, 1); }
        ~EnvBackup() {
            if (had) setenv(name, val.c_str(), 1);
            else unsetenv(name);
        }
    };
    EnvBackup bco_env("STRATA_POLY_IN_PASS_MARK");
    EnvBackup tree_env("STRATA_METAL_TREE_VERIFY");
    struct Guard {
        ~Guard() {
            strata::poly::metal_batch_tree16_m_set_override(-1);
            strata::poly::metal_batch_mini_tree_set_override(-1);
            strata::poly::metal_planar_moe_n16_set_override(-1);
            strata::poly::metal_df2_causal_trim_blk_set_override(-1);
            strata::poly::metal_df2_planar_q8_k8_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const MetalHwTopo ultra_80c_512g = make_topo(true,  false, 17, 80, 512);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_20c_96g    = make_topo(true,  false, 17, 20,  96);
    const MetalHwTopo max_40c_128g   = make_topo(true,  false, 17, 40, 128);
    const MetalHwTopo edge_47c_96g   = make_topo(true,  false, 17, 47,  96);
    const MetalHwTopo edge_48c_lt96g = make_topo_bytes(true, false, 17, 48, 96 * GiB - 1);
    const MetalHwTopo m5_8c_16g      = make_topo(true,  false, 17,  8,  16);
    const MetalHwTopo m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo m3_10c_24g     = make_topo(false, false, 15, 10,  24);
    const MetalHwTopo m1_8c_16g      = make_topo(false, false, 13,  8,  16);
    const MetalHwTopo a11_64c_256g   = make_topo(true,  true,  18, 64, 256);

    // 1. Exact Ultra-only graduation matrix across graduated defaults (zero extrapolation;
    //    metal_kv_cow & qsa_a10_dense_nvfp4 are shared Layer 2 verified defaults on apple10-64g+ & apple10-ultra-96g+).
    for (const MetalHwTopo& t : {ultra_48c_96g, ultra_64c_256g, ultra_80c_512g}) {
        const MetalTierDefaults d = metal_tier_defaults(t, true, false, false);
        CHECK(d.metal_kv_cow);
        CHECK(d.qsa_a10_dense_nvfp4);
        CHECK(d.planar_moe_n16 && d.planar_moe_n16_midbatch);
        CHECK(d.df2_causal_trim_blk);
        CHECK(d.solo_tree16_residual);
        CHECK(d.want_leviathan && d.batch_draw_temp_scale == 0.7f);
        CHECK(d.batch_lev_causal_wf);
        CHECK(d.batch_tree16_residual && d.batch_tree16_m == 0);
        CHECK(d.batch_tree16_max_n_act == 4 && d.batch_tree16_xlane_max_m == 5 && d.max_win_graphs == 96u);
        CHECK(d.df2_batch_early_commit && d.batch_mini_tree && d.batch_mini_tree_m == 4);
        CHECK(d.bco_in_pass_mark);
        CHECK(d.coalesce_shared_prefix && d.coalesce_wait_wake && d.coalesce_wait_ms_auto == 60 &&
              d.shared_prefix_preindex);
        CHECK(d.df2_planar_q8_k8);
        CHECK(d.uma_active_kv_reclaim);
        CHECK(d.linear_guess_unmeasured == 0.08f);
        CHECK(d.linear_guess_clamp_lo == 0.06f);

        // STRATA_METAL_AUTOTUNE=0 rolls back all graduated defaults cleanly.
        const MetalTierDefaults d_off = metal_tier_defaults(t, false, false, false);
        check_all_tier_defaults_baseline(d_off);
    }

    for (const MetalHwTopo& t : {pro_20c_64g, pro_20c_96g, max_40c_128g, edge_47c_96g, edge_48c_lt96g,
                                 m5_8c_16g, m4_10c_16g, m3_10c_24g, m1_8c_16g, a11_64c_256g}) {
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    const bool expect_pro_l2 = at && is_apple10_pro_64g_tier(t);
                    CHECK(d.metal_kv_cow == expect_pro_l2);
                    CHECK(d.qsa_a10_dense_nvfp4 == expect_pro_l2);
                    CHECK(!d.planar_moe_n16_midbatch);
                    CHECK(!d.df2_causal_trim_blk);
                    CHECK(!d.solo_tree16_residual);
                    CHECK(!d.want_leviathan);
                    CHECK(d.batch_draw_temp_scale == 0.0f);
                    CHECK(!d.batch_lev_causal_wf);
                    CHECK(!d.batch_tree16_residual);
                    CHECK(d.batch_tree16_m == 0);
                    CHECK(d.batch_tree16_max_n_act == 6);
                    CHECK(d.batch_tree16_xlane_max_m == 0);
                    CHECK(d.max_win_graphs == 16u);
                    const bool expect_pro_non_muse = expect_pro_l2 && !muse;
                    CHECK(!d.bco_in_pass_mark);
                    CHECK(d.coalesce_wait_wake == expect_pro_non_muse);
                    CHECK(d.coalesce_wait_ms_auto == (expect_pro_non_muse ? 60 : 0));
                    CHECK(!d.shared_prefix_preindex);
                    CHECK(d.df2_planar_q8_k8 == expect_pro_non_muse);
                    CHECK(!d.uma_active_kv_reclaim);
                    CHECK(d.linear_guess_unmeasured == 0.0f);
                    CHECK(d.linear_guess_clamp_lo == 0.0f);
                    // Pro (both Muse and non-Muse) enables coalesce_shared_prefix and coalesce_warm_unread; non-Pro stays false.
                    CHECK(d.coalesce_shared_prefix == expect_pro_l2);
                    CHECK(d.coalesce_warm_unread == expect_pro_l2);
                }
            }
        }
    }

    // 2. Runtime bco_in_pass_mark_active(): Ultra + AUTOTUNE=1 + !FORCE_M3 -> true; explicit env overrides.
    bco_env.unset();
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_hw_topo_override_for_test(&ultra_64c_256g);
    CHECK(strata::poly::bco_in_pass_mark_active());
    set_metal_force_m3_override_for_test(1);
    CHECK(!strata::poly::bco_in_pass_mark_active());
    set_metal_force_m3_override_for_test(0);
    set_metal_autotune_override_for_test(0);
    CHECK(!strata::poly::bco_in_pass_mark_active());
    set_metal_autotune_override_for_test(1);
    for (const MetalHwTopo& t : {pro_20c_64g, max_40c_128g, m4_10c_16g, a11_64c_256g}) {
        set_hw_topo_override_for_test(&t);
        CHECK(!strata::poly::bco_in_pass_mark_active());
    }
    set_hw_topo_override_for_test(&ultra_64c_256g);
    for (const char* off_v : {"0", "1", "off", "false"}) {
        bco_env.set(off_v);
        CHECK(!strata::poly::bco_in_pass_mark_active());
    }
    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(0);
    for (const char* on_v : {"2", "bco", "BCO"}) {
        bco_env.set(on_v);
        CHECK(strata::poly::bco_in_pass_mark_active());
    }
    bco_env.unset();

    // 3. Runtime resolve_metal_tree_verify_mode() & metal_tree_verify_residual_active().
    tree_env.unset();
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_hw_topo_override_for_test(&ultra_64c_256g);
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kResidual);
    CHECK(strata::poly::metal_tree_verify_residual_active());
    set_metal_force_m3_override_for_test(1);
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kOff);
    CHECK(!strata::poly::metal_tree_verify_residual_active());
    set_metal_force_m3_override_for_test(0);
    set_metal_autotune_override_for_test(0);
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kOff);
    set_metal_autotune_override_for_test(1);
    for (const MetalHwTopo& t : {pro_20c_64g, max_40c_128g, m4_10c_16g, a11_64c_256g}) {
        set_hw_topo_override_for_test(&t);
        CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kOff);
        CHECK(!strata::poly::metal_tree_verify_residual_active());
    }
    set_hw_topo_override_for_test(&ultra_64c_256g);
    tree_env.set("0");
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kOff);
    tree_env.set("1");
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kGreedyOnly);
    CHECK(!strata::poly::metal_tree_verify_residual_active());
    tree_env.set("   ");  // whitespace-only falls back to tier default
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kResidual);
    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(0);
    tree_env.set("2");
    CHECK(strata::poly::resolve_metal_tree_verify_mode() == strata::poly::SoloTree16Mode::kResidual);
    CHECK(strata::poly::metal_tree_verify_residual_active());
    tree_env.unset();

    // 4. Runtime metal_df2_causal_trim_blk_enabled(), metal_df2_planar_q8_k8_flag_on(),
    //    metal_batch_mini_tree_mode(), and metal_batch_tree16_m() (backing Qwen4::batch_tree16_m_env()).
    //    Note: Ultra keeps solo_tree16_residual=true alongside mode==1 batch_mini_tree=true;
    //    Qwen4::ensure_ro_step_mini_tree() safely invalidates recorded solo Tree16 ICBs before
    //    growing the 16-row QSA stash buffers to 32 rows on first T=0 greedy batch mini-tree step.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    if (parse_optional_bool_env("STRATA_METAL_DF2_CAUSAL_TRIM_BLK") < 0) {
        strata::poly::metal_df2_causal_trim_blk_set_override(-1);
        set_hw_topo_override_for_test(&ultra_64c_256g);
        CHECK(strata::poly::metal_df2_causal_trim_blk_enabled());
        set_metal_force_m3_override_for_test(1);
        CHECK(!strata::poly::metal_df2_causal_trim_blk_enabled());
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(!strata::poly::metal_df2_causal_trim_blk_enabled());
        set_metal_autotune_override_for_test(1);
        set_hw_topo_override_for_test(&pro_20c_64g);
        CHECK(!strata::poly::metal_df2_causal_trim_blk_enabled());
        set_hw_topo_override_for_test(&ultra_64c_256g);
        strata::poly::metal_df2_causal_trim_blk_set_override(0);
        CHECK(!strata::poly::metal_df2_causal_trim_blk_enabled());
        strata::poly::metal_df2_causal_trim_blk_set_override(-1);
    }
    if (parse_optional_bool_env("STRATA_METAL_DF2_PLANAR_Q8_K8") < 0) {
        strata::poly::metal_df2_planar_q8_k8_set_override(-1);
        set_metal_muse_glimmer_override_for_test(0);
        set_hw_topo_override_for_test(&ultra_64c_256g);
        CHECK(strata::poly::metal_df2_planar_q8_k8_flag_on());
        set_metal_force_m3_override_for_test(1);
        CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
        set_metal_autotune_override_for_test(1);
        set_hw_topo_override_for_test(&pro_20c_64g);
        CHECK(strata::poly::metal_df2_planar_q8_k8_flag_on());
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
        set_metal_muse_glimmer_override_for_test(0);
        set_hw_topo_override_for_test(&max_40c_128g);
        CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
        set_hw_topo_override_for_test(&ultra_64c_256g);
        strata::poly::metal_df2_planar_q8_k8_set_override(0);
        CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
        strata::poly::metal_df2_planar_q8_k8_set_override(-1);
        set_metal_muse_glimmer_override_for_test(-1);
    }
    if (const char* mt = std::getenv("STRATA_POLY_BATCH_MINI_TREE"); !mt || !*mt) {
        strata::poly::metal_batch_mini_tree_set_override(-1);
        set_hw_topo_override_for_test(&ultra_64c_256g);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 2);
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 4);
        strata::poly::metal_batch_mini_tree_set_override(2);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 2);
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        strata::poly::metal_batch_mini_tree_set_override(1);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 1);
        strata::poly::metal_batch_mini_tree_set_override(-1);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 2);
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 4);
        set_metal_force_m3_override_for_test(1);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 1);  // pure-MSL-3 mini-tree preserved on FORCE_M3=1
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 0);
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        set_metal_autotune_override_for_test(1);
        set_hw_topo_override_for_test(&pro_20c_64g);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 1);
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        set_hw_topo_override_for_test(&m4_10c_16g);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 0);
        CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
    }
    if (const char* mtm = std::getenv("STRATA_POLY_BATCH_MINI_TREE_M"); !mtm || !*mtm) {
        strata::poly::metal_batch_tree16_m_set_override(-1);
        set_hw_topo_override_for_test(&ultra_64c_256g);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
        strata::poly::metal_batch_tree16_m_set_override(6);
        CHECK(strata::poly::metal_batch_tree16_m() == 6);
        strata::poly::metal_batch_tree16_m_set_override(0);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
        strata::poly::metal_batch_tree16_m_set_override(-1);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
        set_metal_force_m3_override_for_test(1);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
        set_metal_autotune_override_for_test(1);
        set_hw_topo_override_for_test(&pro_20c_64g);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
        set_hw_topo_override_for_test(&m4_10c_16g);
        CHECK(strata::poly::metal_batch_tree16_m() == 0);
    }
    {
        // Pure STRATA_POLY_BATCH_MINI_TREE_M (mode == 2) env parser + resolver precedence.
        CHECK(strata::poly::parse_batch_tree16_m_env(nullptr) == -1);
        CHECK(strata::poly::parse_batch_tree16_m_env("") == -1);
        CHECK(strata::poly::parse_batch_tree16_m_env(" \t ") == -1);
        CHECK(strata::poly::parse_batch_tree16_m_env("0") == 0);
        CHECK(strata::poly::parse_batch_tree16_m_env("1") == 4);
        CHECK(strata::poly::parse_batch_tree16_m_env("6") == 6);
        CHECK(strata::poly::parse_batch_tree16_m_env("20") == 16);
        CHECK(strata::poly::parse_batch_tree16_m_env("12x") == 0);
        CHECK(strata::poly::resolve_batch_tree16_m(-1, false, 0) == 0);
        CHECK(strata::poly::resolve_batch_tree16_m(-1, false, 6) == 6);
        CHECK(strata::poly::resolve_batch_tree16_m(-1, true, 6) == 0);
        CHECK(strata::poly::resolve_batch_tree16_m(0, false, 6) == 0);
        CHECK(strata::poly::resolve_batch_tree16_m(8, true, 0) == 8);
    }

    // 5. Pure CLI Leviathan + draw_temp_scale precedence resolver.
    {
        const MetalTierDefaults d_ult = metal_tier_defaults(ultra_64c_256g, true);
        const MetalTierDefaults d_pro = metal_tier_defaults(pro_20c_64g, true);
        const MetalTierDefaults d_off = metal_tier_defaults(ultra_64c_256g, false);

        // Ultra 0-env: want_leviathan=true, draw_temp_scale=0.7f, draw_temp_explicit=false (keeps solo Tree16 1.0x!)
        const auto u0 = resolve_metal_cli_spec_defaults(-1, false, true, false, false, 0.4f, false, d_ult);
        CHECK(u0.want_leviathan && u0.draw_temp_scale == 0.7f && !u0.draw_temp_explicit);
        // Ultra explicit STRATA_POLY_LEVIATHAN=0 disables even with solo_tree16_residual active.
        const auto u_lev0 = resolve_metal_cli_spec_defaults(0, false, true, false, false, 0.4f, false, d_ult);
        CHECK(!u_lev0.want_leviathan && u_lev0.draw_temp_scale == 0.7f && !u_lev0.draw_temp_explicit);
        // Ultra explicit STRATA_POLY_DRAW_TEMP=0.4 overrides and marks draw_temp_explicit=true.
        const auto u_dt = resolve_metal_cli_spec_defaults(-1, false, true, true, true, 0.4f, false, d_ult);
        CHECK(u_dt.want_leviathan && u_dt.draw_temp_scale == 0.4f && u_dt.draw_temp_explicit);
        // Ultra explicit STRATA_POLY_DRAW_TEMP=0 overrides to 0.0f and marks draw_temp_explicit=true.
        const auto u_dt0 = resolve_metal_cli_spec_defaults(-1, false, true, true, true, 0.0f, false, d_ult);
        CHECK(u_dt0.draw_temp_scale == 0.0f && u_dt0.draw_temp_explicit);
        // Ultra FORCE_M3=1 and AUTOTUNE=0 roll back to baseline (false, 0.4f, false).
        const auto u_m3 = resolve_metal_cli_spec_defaults(-1, false, false, false, false, 0.4f, true, d_ult);
        CHECK(!u_m3.want_leviathan && u_m3.draw_temp_scale == 0.4f && !u_m3.draw_temp_explicit);
        const auto u_off = resolve_metal_cli_spec_defaults(-1, false, false, false, false, 0.4f, false, d_off);
        CHECK(!u_off.want_leviathan && u_off.draw_temp_scale == 0.4f && !u_off.draw_temp_explicit);
        // Pro 0-env remains baseline; Pro explicit TREE_VERIFY=2 still enables want_leviathan.
        const auto p0 = resolve_metal_cli_spec_defaults(-1, false, false, false, false, 0.4f, false, d_pro);
        CHECK(!p0.want_leviathan && p0.draw_temp_scale == 0.4f && !p0.draw_temp_explicit);
        const auto p_tv2 = resolve_metal_cli_spec_defaults(-1, false, true, false, false, 0.4f, false, d_pro);
        CHECK(p_tv2.want_leviathan && p_tv2.draw_temp_scale == 0.4f && !p_tv2.draw_temp_explicit);
    }

    // 6. format_metal_info_auto_flags(): Ultra emits its 4 auto keys (5 on Ultra Muse); Pro non-Muse emits
    //    coalesce_warm_unread + coalesce_shared_prefix + coalesce_wait_wake + coalesce_wait_ms_auto=60;
    //    Pro Muse untouched; AUTOTUNE=0 and FORCE_M3=1 emit empty string.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_hw_topo_override_for_test(&ultra_64c_256g);
    set_metal_muse_glimmer_override_for_test(0);
    CHECK(format_metal_info_auto_flags() ==
          " coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60 shared_prefix_preindex_auto=1");
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(format_metal_info_auto_flags() ==
          " coalesce_warm_unread_auto=1 coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60 shared_prefix_preindex_auto=1");
    set_metal_force_m3_override_for_test(1);
    CHECK(format_metal_info_auto_flags().empty());
    set_metal_force_m3_override_for_test(0);
    set_metal_autotune_override_for_test(0);
    CHECK(format_metal_info_auto_flags().empty());
    set_metal_autotune_override_for_test(1);
    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_muse_glimmer_override_for_test(0);
    CHECK(format_metal_info_auto_flags_for_bco_env(nullptr) ==
          " coalesce_warm_unread_auto=1 coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60");
    if (const char* bco_raw = std::getenv("STRATA_POLY_BCO_COLD_PREFIX_SPLIT"); !bco_raw || !*bco_raw) {
        CHECK(format_metal_info_auto_flags() ==
              " coalesce_warm_unread_auto=1 coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60");
    }
    set_metal_force_m3_override_for_test(1);
    CHECK(format_metal_info_auto_flags().empty());
    CHECK(format_metal_info_auto_flags_for_bco_env(nullptr).empty());
    set_metal_force_m3_override_for_test(0);
    set_metal_autotune_override_for_test(0);
    CHECK(format_metal_info_auto_flags().empty());
    set_metal_autotune_override_for_test(1);
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(format_metal_info_auto_flags() ==
          " coalesce_warm_unread_auto=1 coalesce_shared_prefix_auto=1");

    set_metal_muse_glimmer_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_ultra_ul_prefill_drain_decode_whitelist() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64,  96),
        make_topo(true, false, 17, 64, 256),
        make_topo(true, false, 17, 80, 512),
    };
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(true,  false, 17, 47,  96),               // 47c (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // 48c (96 GiB - 1 byte)
        make_topo(true,  false, 17, 48,  64),               // 48c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 40, 128),               // 40c Max 128 GiB
        make_topo(true,  false, 17, 20,  64),               // 64G M5 Pro (apple10-64g+)
        make_topo(true,  false, 17, 20,  96),               // 96G M5 Pro (apple10-64g+)
        make_topo(true,  false, 17,  8,  16),               // 16G M5 (apple10-m5-16g)
        make_topo(false, false, 16, 10,  16),               // 16G M4 (apple9-m4-16g)
        make_topo(false, false, 15, 10,  24),               // 24G M3 (apple9-m3-24g)
        make_topo(true,  true,  18, 10,  24),               // 24G M6 / Apple11
        make_topo(true,  true,  18, 64, 256),               // 256G Apple11
        make_topo(true,  false, 18, 64, 256),               // gen=18
        make_topo(true,  true,  17, 64, 256),               // is_apple11 flag
        make_topo(false, false, 13,  8,  16),               // Apple7
        make_topo(false, false, 14, 10,  24),               // Apple8
    };

    // Positive: strictly apple10-ultra-96g+ with autotune=1 and !force_m3.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(d_on.ul_prefill_drain_decode);
                CHECK(d_on.ul_prefill_wave_slots == 4);
                CHECK(!d_off.ul_prefill_drain_decode);
                CHECK(d_off.ul_prefill_wave_slots == 1);
            }
        }
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        CHECK(metal_ul_prefill_drain_decode_enabled());
        CHECK(metal_ul_prefill_wave_slots() == 4);
        // STRATA_METAL_FORCE_M3=1 must disable cleanly.
        set_metal_force_m3_override_for_test(1);
        CHECK(!metal_ul_prefill_drain_decode_enabled());
        CHECK(metal_ul_prefill_wave_slots() == 1);
        // STRATA_METAL_AUTOTUNE=0 must disable cleanly.
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(!metal_ul_prefill_drain_decode_enabled());
        CHECK(metal_ul_prefill_wave_slots() == 1);
    }

    // Non-Ultra tiers: ul_prefill_drain_decode is strictly ON on apple10-64g+ non-Muse under autotune=1
    // (with ul_prefill_wave_slots strictly 1), and strictly OFF on Pro Muse and all other non-Ultra tiers.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    for (const MetalHwTopo& t : non_ultra_tiers) {
        CHECK(!is_apple10_ultra_96g_tier(t));
        const bool is_pro = is_apple10_pro_64g_tier(t);
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(d.ul_prefill_drain_decode == (at && is_pro && !muse));
                    CHECK(d.ul_prefill_wave_slots == 1);
                }
            }
        }
        set_hw_topo_override_for_test(&t);
        set_metal_muse_glimmer_override_for_test(0);
        CHECK(metal_ul_prefill_drain_decode_enabled() == is_pro);
        CHECK(metal_ul_prefill_wave_slots() == 1);
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(!metal_ul_prefill_drain_decode_enabled());
        CHECK(metal_ul_prefill_wave_slots() == 1);
        set_metal_muse_glimmer_override_for_test(-1);
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_uma_active_kv_reclaim_tier_matrix() {
    const MetalHwTopo orig = hw_topo();
    auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    const MetalHwTopo m4_16g = make_topo(false, false, 16, 10, 16);
    const MetalHwTopo m5_16g = make_topo(true, false, 17, 8, 16);
    const MetalHwTopo m3_24g = make_topo(false, false, 15, 10, 24);
    const MetalHwTopo m6_24g = make_topo(false, true, 18, 10, 24);
    const MetalHwTopo a11_ultra_256g = make_topo(false, true, 18, 64, 256);
    const MetalHwTopo m5_pro_64g = make_topo(true, false, 17, 20, 64);
    const MetalHwTopo m5_max_128g = make_topo(true, false, 17, 40, 128);
    const MetalHwTopo m5_ultra_64g = make_topo(true, false, 17, 48, 64);
    const MetalHwTopo m5_ultra_96g = make_topo(true, false, 17, 48, 96);
    const MetalHwTopo m5_ultra_256g = make_topo(true, false, 17, 64, 256);

    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_m3_broad_opt_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);

    // Strictly OFF on all non-Ultra tiers (even with broad_opt=1 or Muse=1).
    for (const MetalHwTopo& t : {m4_16g, m5_16g, m3_24g, m6_24g, a11_ultra_256g,
                                 m5_pro_64g, m5_max_128g, m5_ultra_64g}) {
        set_hw_topo_override_for_test(&t);
        for (int broad : {0, 1}) {
            set_metal_m3_broad_opt_override_for_test(broad);
            for (int muse : {0, 1}) {
                set_metal_muse_glimmer_override_for_test(muse);
                CHECK(!metal_tier_defaults_now().uma_active_kv_reclaim);
                CHECK(!metal_uma_active_kv_reclaim_enabled());
                CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram(t.host_ram_bytes));
                CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram(uint64_t(256) << 30));
            }
        }
    }

    // Strictly ON on apple10-ultra-96g+ (48c 96G and 64c 256G) under autotune=1 && !FORCE_M3.
    set_metal_m3_broad_opt_override_for_test(0);
    for (const MetalHwTopo& t : {m5_ultra_96g, m5_ultra_256g}) {
        set_hw_topo_override_for_test(&t);
        for (int muse : {0, 1}) {
            set_metal_muse_glimmer_override_for_test(muse);
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(0);
            CHECK(metal_tier_defaults_now().uma_active_kv_reclaim);
            CHECK(metal_uma_active_kv_reclaim_enabled());
            CHECK(metal_uma_active_kv_reclaim_enabled_for_ram(t.host_ram_bytes));
            // Mock < 96 GiB RAM override (e.g. 16 GiB test fixture running on 256 GiB host) stays OFF!
            CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram(uint64_t(16) << 30));
            CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram((uint64_t(96) << 30) - 1));
            CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram(0));

            // STRATA_METAL_FORCE_M3=1 disables runtime active UMA reclaim.
            set_metal_force_m3_override_for_test(1);
            CHECK(!metal_uma_active_kv_reclaim_enabled());
            CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram(t.host_ram_bytes));

            // STRATA_METAL_AUTOTUNE=0 disables tier default and runtime active UMA reclaim.
            set_metal_force_m3_override_for_test(0);
            set_metal_autotune_override_for_test(0);
            CHECK(!metal_tier_defaults_now().uma_active_kv_reclaim);
            CHECK(!metal_uma_active_kv_reclaim_enabled());
            CHECK(!metal_uma_active_kv_reclaim_enabled_for_ram(t.host_ram_bytes));
        }
    }

    set_metal_autotune_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_m3_broad_opt_override_for_test(-1);
    set_metal_muse_glimmer_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_kv_cow_and_dense_nvfp4_graduation() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    // 1. Verified apple10-64g+ (16c/20c/24c >= 64 GiB): metal_kv_cow & qsa_a10_dense_nvfp4 ON under autotune=true,
    //    OFF under autotune=false; all Ultra-only fields remain strictly OFF.
    const MetalHwTopo pro_tiers[] = {
        make_topo(true, false, 17, 16, 64),
        make_topo(true, false, 17, 20, 64),
        make_topo(true, false, 17, 24, 64),
        make_topo(true, false, 17, 20, 96),
    };
    for (const MetalHwTopo& t : pro_tiers) {
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(is_apple10_verified_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-64g+") == 0);
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad);
            CHECK(d_on.metal_kv_cow);
            CHECK(d_on.qsa_a10_dense_nvfp4);
            CHECK(!d_on.planar_moe_n16_midbatch);
            CHECK(!d_on.df2_causal_trim_blk);
            CHECK(!d_on.solo_tree16_residual);
            CHECK(!d_on.want_leviathan);
            CHECK(!d_on.batch_lev_causal_wf);
            CHECK(!d_on.batch_tree16_residual);
            CHECK(!d_on.bco_in_pass_mark);
            CHECK(d_on.coalesce_warm_unread);
            CHECK(d_on.coalesce_shared_prefix);
            CHECK(d_on.bco_cold_prefix_split);
            CHECK(d_on.coalesce_wait_wake);
            CHECK(d_on.coalesce_wait_ms_auto == 60);
            CHECK(!d_on.shared_prefix_preindex);
            CHECK(d_on.df2_ring_cache);
            CHECK(d_on.df2_planar_q8_k8);
            CHECK(!d_on.a10_1pass_fuse);
            CHECK(!d_on.qsa_nvfp4_pfx_f16);
            CHECK(d_on.gpu_topk);
            CHECK(d_on.df2_ring_cow);
            CHECK(d_on.ul_prefill_drain_decode);
            CHECK(d_on.ul_prefill_wave_slots == 1);
            CHECK(!d_on.uma_active_kv_reclaim);
            CHECK(d_on.linear_guess_unmeasured == 0.0f);
            CHECK(d_on.linear_guess_clamp_lo == 0.0f);
            CHECK(!d_on.qsa_decode_v4);
            CHECK(!d_on.qsa_solo_nvfp4_v4);
            CHECK(d_on.a10_serial_fuse_qsa_auto_min_rows == 0);
            CHECK(!d_on.verify_cb_chunk);
            CHECK(!d_on.gdn_lazy_commit);

            const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad);
            CHECK(!d_off.metal_kv_cow);
            CHECK(!d_off.qsa_a10_dense_nvfp4);
            check_all_tier_defaults_baseline(d_off);
        }
    }

    // 2. Verified apple10-ultra-96g+ (48c 96G, 64c 128G, 64c 256G): both ON under autotune=true, OFF under autotune=false.
    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64, 128),
        make_topo(true, false, 17, 64, 256),
    };
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(is_apple10_ultra_96g_tier(t));
        CHECK(is_apple10_verified_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple10-ultra-96g+") == 0);
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad);
            CHECK(d_on.metal_kv_cow);
            CHECK(d_on.qsa_a10_dense_nvfp4);

            const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad);
            CHECK(!d_off.metal_kv_cow);
            CHECK(!d_off.qsa_a10_dense_nvfp4);
            check_all_tier_defaults_baseline(d_off);
        }
    }

    // 3. Unmeasured and non-whitelisted tiers stay strictly OFF even under autotune=true and m3_broad_opt=true.
    const MetalHwTopo unmeasured_tiers[] = {
        make_topo(true,  false, 17, 32,  64),  // apple10-base-64g+ (32c Max)
        make_topo(true,  false, 17, 40, 128),  // apple10-base-64g+ (40c Max)
        make_topo(true,  false, 17, 14,  64),  // baseline (< 16c)
        make_topo(true,  false, 17,  8,  16),  // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),  // apple10-stream-base
        make_topo(false, false, 16, 10,  16),  // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),  // apple9-m3-24g
        make_topo(true,  true,  18, 20,  64),  // apple11 (gen=18, 20c)
        make_topo(true,  true,  18, 64, 256),  // apple11 (gen=18, 64c)
        make_topo(true,  false, 18, 20,  64),  // apple11 (gen=18, flag=false)
        make_topo(false, false, 13,  8,  16),  // apple7
        make_topo(false, false, 14, 32,  64),  // apple8
    };
    for (const MetalHwTopo& t : unmeasured_tiers) {
        CHECK(!is_apple10_verified_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                const MetalTierDefaults d = metal_tier_defaults(t, at, broad);
                CHECK(!d.metal_kv_cow);
                CHECK(!d.qsa_a10_dense_nvfp4);
            }
        }
    }

    // 4. Dynamic metal_tier_defaults_now() toggle across synthetic tiers and autotune=0 rollback.
    set_metal_m3_broad_opt_override_for_test(0);
    set_metal_autotune_override_for_test(1);
    set_hw_topo_override_for_test(&pro_tiers[1]);  // 20c 64 GiB
    CHECK(metal_tier_defaults_now().metal_kv_cow && metal_tier_defaults_now().qsa_a10_dense_nvfp4);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_tier_defaults_now().metal_kv_cow && !metal_tier_defaults_now().qsa_a10_dense_nvfp4);
    set_metal_autotune_override_for_test(1);
    set_hw_topo_override_for_test(&ultra_tiers[1]);  // 64c 128 GiB
    CHECK(metal_tier_defaults_now().metal_kv_cow && metal_tier_defaults_now().qsa_a10_dense_nvfp4);
    set_hw_topo_override_for_test(&unmeasured_tiers[0]);  // 32c 64 GiB Max
    CHECK(!metal_tier_defaults_now().metal_kv_cow && !metal_tier_defaults_now().qsa_a10_dense_nvfp4);
    set_hw_topo_override_for_test(&unmeasured_tiers[3]);  // 8c 16 GiB apple10-m5-16g
    CHECK(!metal_tier_defaults_now().metal_kv_cow && !metal_tier_defaults_now().qsa_a10_dense_nvfp4);

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    set_metal_m3_broad_opt_override_for_test(-1);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_muse_q4k_n16_proposal2_picker_tier_matrix() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            strata::poly::metal_muse_q4k_w4_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_20c_48g    = make_topo(true,  false, 17, 20,  48);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const MetalHwTopo ultra_48c_64g  = make_topo(true,  false, 17, 48,  64);
    const MetalHwTopo m5_10c_16g     = make_topo(true,  false, 17, 10,  16);
    const MetalHwTopo m5_8c_16g      = make_topo(true,  false, 17,  8,  16);
    const MetalHwTopo max_32c_64g    = make_topo(true,  false, 17, 32,  64);
    const MetalHwTopo max_40c_128g   = make_topo(true,  false, 17, 40, 128);
    const MetalHwTopo m3_10c_24g     = make_topo(false, false, 15, 10,  24);
    const MetalHwTopo m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo a11_64c_256g   = make_topo(true,  true,  18, 64, 256);

    // 1. Default muse_q4k_w4 graduation & rollback (AUTOTUNE=0, FORCE_M3=1, non-Muse, unmeasured tiers).
    CHECK(metal_tier_defaults(pro_20c_64g, true, false, true).muse_q4k_w4);
    CHECK(metal_tier_defaults(ultra_64c_256g, true, false, true).muse_q4k_w4);
    CHECK(!metal_tier_defaults(pro_20c_64g, false, false, true).muse_q4k_w4);
    CHECK(!metal_tier_defaults(ultra_64c_256g, false, false, true).muse_q4k_w4);
    CHECK(!metal_tier_defaults(pro_20c_64g, true, false, false).muse_q4k_w4);
    CHECK(!metal_tier_defaults(ultra_64c_256g, true, false, false).muse_q4k_w4);
    for (const MetalHwTopo& un : {pro_20c_48g, ultra_48c_64g, m5_10c_16g, m5_8c_16g, max_32c_64g,
                                  max_40c_128g, m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
        CHECK(!metal_tier_defaults(un, true, false, true).muse_q4k_w4);
        CHECK(!metal_tier_defaults(un, false, false, true).muse_q4k_w4);
    }

    if (parse_optional_bool_env("STRATA_METAL_MUSE_Q4K_W4") < 0) {
        strata::poly::metal_muse_q4k_w4_set_override(-1);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(1);
        for (const MetalHwTopo& ver : {pro_20c_64g, ultra_64c_256g}) {
            set_hw_topo_override_for_test(&ver);
            CHECK(strata::poly::metal_muse_q4k_w4_flag_on());
            set_metal_autotune_override_for_test(0);
            CHECK(!strata::poly::metal_muse_q4k_w4_flag_on());
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(1);
            CHECK(!strata::poly::metal_muse_q4k_w4_flag_on());
            set_metal_force_m3_override_for_test(0);
            set_metal_muse_glimmer_override_for_test(0);
            CHECK(!strata::poly::metal_muse_q4k_w4_flag_on());
            set_metal_muse_glimmer_override_for_test(1);
        }
        for (const MetalHwTopo& un : {pro_20c_48g, ultra_48c_64g, m5_10c_16g, m5_8c_16g, max_32c_64g,
                                      max_40c_128g, m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
            set_hw_topo_override_for_test(&un);
            CHECK(!strata::poly::metal_muse_q4k_w4_flag_on());
        }
    }

    struct MuseShape {
        int count;
        int n_in;
        int64_t total_no;
    };
    const MuseShape kQkvg{4, 6656, 8704};
    const MuseShape kWo{1, 4096, 6656};
    const MuseShape kDown{1, 19968, 6656};
    const MuseShape kHead{1, 6656, 202048};
    const MuseShape kWkv{2, 6656, 512};
    const int kAllR[] = {1, 2, 8, 10, 11, 12, 13, 16, 17, 24, 25, 26, 27, 32, 33, 47, 48, 63, 64};

    auto pick_gemm = [](const MetalHwTopo& t, bool w4, const MuseShape& sh, int R, int* base = nullptr) {
        return dense_a10_q4k_n16_pick_mul_many_kid(t, w4, sh.count, sh.n_in, sh.total_no, R, base);
    };
    auto pick_gu = [](const MetalHwTopo& t, bool w4, int R, int* base = nullptr) {
        return dense_a10_q4k_n16_pick_gu_swiglu_kid(t, w4, 6656, 19968, R, base);
    };

    // 2. Apple10 Pro (20c / 64G) exact Gate 0 validated routing table.
    {
        const bool w4 = metal_tier_defaults(pro_20c_64g, true, false, true).muse_q4k_w4;
        CHECK(w4);
        for (int R : {2, 8, 10, 11, 12, 13, 16}) {
            CHECK(pick_gemm(pro_20c_64g, w4, kQkvg, R) == 10);  // rw_16x16_k64_k6_fast (eliminates R<=12 non-W4)
            CHECK(pick_gemm(pro_20c_64g, w4, kWo,   R) == 15);  // rw_16x16_k64_k8_magic
            CHECK(pick_gemm(pro_20c_64g, w4, kDown, R) == 10);  // rw_16x16_k64_k6_fast
            CHECK(pick_gemm(pro_20c_64g, w4, kHead, R) ==  9);  // rw_16x16_k64_k4_fast
            CHECK(pick_gemm(pro_20c_64g, w4, kWkv,  R) ==  4);  // unchanged baseline
        }
        for (int R : {17, 24, 25, 26, 27, 28, 32}) {
            CHECK(pick_gemm(pro_20c_64g, w4, kQkvg, R) == 13);  // rw_32x16_k64_k4_fast
            CHECK(pick_gemm(pro_20c_64g, w4, kWo,   R) == 13);  // rw_32x16_k64_k4_fast
            CHECK(pick_gemm(pro_20c_64g, w4, kDown, R) == 13);  // rw_32x16_k64_k4_fast
            CHECK(pick_gemm(pro_20c_64g, w4, kHead, R) == 12);  // rw_32x16_k64_k2 (lm_head)
            CHECK(pick_gemm(pro_20c_64g, w4, kWkv,  R) ==  6);  // unchanged baseline rw_32x16_k64_k8
        }
        for (int R : {33, 48, 63}) {
            CHECK(pick_gemm(pro_20c_64g, w4, kWo,   R) == 12);
            CHECK(pick_gemm(pro_20c_64g, w4, kHead, R) == 12);
            CHECK(pick_gemm(pro_20c_64g, w4, kDown, R) ==  7);  // base rw_64x16_k64_k4 (beats 32x16_k2 by 3.54 ms)
            CHECK(pick_gemm(pro_20c_64g, w4, kQkvg, R) == ((R <= 48) ? 12 : 7));
            CHECK(pick_gemm(pro_20c_64g, w4, kWkv,  R) ==  5);
        }
        // R == 64 and R in [65..384] on Pro 64G+: multi-m_tile esg<4> BK=128 (LM head stays non-esg4)
        CHECK(strata::poly::metal_dense_a10_q4k_n16_max_rows(pro_20c_64g, true, false) == 384);
        CHECK(strata::poly::metal_dense_a10_q4k_n16_max_rows(pro_20c_64g, false, false) == 64);
        CHECK(strata::poly::metal_dense_a10_q4k_n16_max_rows(pro_20c_64g, true, true) == 64);
        CHECK(strata::poly::metal_dense_a10_q4k_n16_max_rows(ultra_64c_256g, true, false) == 64);
        CHECK(pick_gemm(pro_20c_64g, w4, kWo,   64) == 17);  // esg4_64x64_k128
        CHECK(pick_gemm(pro_20c_64g, w4, kQkvg, 64) == 17);  // esg4_64x64_k128
        CHECK(pick_gemm(pro_20c_64g, w4, kDown, 64) == 17);  // esg4_64x64_k128
        CHECK(pick_gemm(pro_20c_64g, w4, kWkv,  64) == 17);  // esg4_64x64_k128
        CHECK(pick_gemm(pro_20c_64g, w4, kHead, 64) == 12);  // lm_head never touches esg4
        for (int R : {65, 96}) {
            CHECK(pick_gemm(pro_20c_64g, w4, kQkvg, R) == 16);  // esg4_32x64_k128
            CHECK(pick_gemm(pro_20c_64g, w4, kWo,   R) == 16);
            CHECK(pick_gemm(pro_20c_64g, w4, kDown, R) == 16);
            CHECK(pick_gemm(pro_20c_64g, w4, kHead, R) ==  0);
        }
        for (int R : {97, 119, 128, 237, 384}) {
            CHECK(pick_gemm(pro_20c_64g, w4, kQkvg, R) == 17);  // esg4_64x64_k128
            CHECK(pick_gemm(pro_20c_64g, w4, kWo,   R) == 17);
            CHECK(pick_gemm(pro_20c_64g, w4, kDown, R) == 17);
            CHECK(pick_gemm(pro_20c_64g, w4, kHead, R) ==  0);
        }
        // Pro fused GU SwiGLU
        CHECK(pick_gu(pro_20c_64g, w4, 1) == 1);
        for (int R : {2, 8, 10})     CHECK(pick_gu(pro_20c_64g, w4, R) == 6);  // gu_16x16_k64_kh4_fast
        for (int R : {11, 12, 13, 16}) CHECK(pick_gu(pro_20c_64g, w4, R) == 4);  // gu_16x16_k64_kh2
        for (int R : {17, 24, 25, 26}) CHECK(pick_gu(pro_20c_64g, w4, R) == 5);  // gu_32x16_k64_kh3
        for (int R : {27, 32, 33, 48, 63}) CHECK(pick_gu(pro_20c_64g, w4, R) == 7);  // gu_32x16_k64_kh2
        CHECK(pick_gu(pro_20c_64g, w4, 64) == 9);  // gu_esg4_64x32_k128
        for (int R : {65, 96}) CHECK(pick_gu(pro_20c_64g, w4, R) == 8);  // gu_esg4_32x32_k128
        for (int R : {97, 119, 128, 237, 384}) CHECK(pick_gu(pro_20c_64g, w4, R) == 9);  // gu_esg4_64x32_k128
    }

    // 3. Apple10 Ultra (64c / 256G): GEMM routing and GU R<=32 stay byte-identical;
    //    GU R=33..64 routes to gu_32x16_k64_kh2 (kid=7), with zero kid=6 / kid=15 leakage.
    {
        const bool w4 = metal_tier_defaults(ultra_64c_256g, true, false, true).muse_q4k_w4;
        CHECK(w4);
        CHECK(pick_gemm(ultra_64c_256g, w4, kQkvg, 1) == 2);
        CHECK(pick_gemm(ultra_64c_256g, w4, kWo,   1) == 2);
        CHECK(pick_gemm(ultra_64c_256g, w4, kDown, 1) == 1);
        CHECK(pick_gemm(ultra_64c_256g, w4, kHead, 1) == 1);
        CHECK(pick_gemm(ultra_64c_256g, w4, kWkv,  1) == 2);
        for (int R : {2, 8, 10, 11, 12}) {
            CHECK(pick_gemm(ultra_64c_256g, w4, kQkvg, R) ==  4);  // base_16x16_k8
            CHECK(pick_gemm(ultra_64c_256g, w4, kWo,   R) ==  9);  // rw_16x16_k64_k4_fast
            CHECK(pick_gemm(ultra_64c_256g, w4, kDown, R) == 11);  // rw_16x16_k64_k8_fast U8 (R<=12 unchanged)
            CHECK(pick_gemm(ultra_64c_256g, w4, kHead, R) == 10);  // rw_16x16_k64_k6_fast
            CHECK(pick_gemm(ultra_64c_256g, w4, kWkv,  R) ==  4);  // base_16x16_k8
        }
        for (int R : {13, 16}) {
            CHECK(pick_gemm(ultra_64c_256g, w4, kQkvg, R) ==  3);  // base_16x16_k4 (cb15eb418 exact)
            CHECK(pick_gemm(ultra_64c_256g, w4, kWo,   R) ==  9);  // rw_16x16_k64_k4_fast
            CHECK(pick_gemm(ultra_64c_256g, w4, kDown, R) == 10);  // rw_16x16_k64_k6_fast
            CHECK(pick_gemm(ultra_64c_256g, w4, kHead, R) ==  8);  // rw_16x16_k64_k2
            CHECK(pick_gemm(ultra_64c_256g, w4, kWkv,  R) ==  4);  // base_16x16_k8
        }
        for (int R : {17, 24, 25, 26, 27, 32}) {
            CHECK(pick_gemm(ultra_64c_256g, w4, kQkvg, R) == 13);  // rw_32x16_k64_k4_fast
            CHECK(pick_gemm(ultra_64c_256g, w4, kDown, R) == 13);  // rw_32x16_k64_k4_fast
            CHECK(pick_gemm(ultra_64c_256g, w4, kWo,   R) == ((R <= 24) ? 14 : 13));
            CHECK(pick_gemm(ultra_64c_256g, w4, kHead, R) == 12);  // rw_32x16_k64_k2
            CHECK(pick_gemm(ultra_64c_256g, w4, kWkv,  R) ==  6);  // rw_32x16_k64_k8
        }
        for (int R : {33, 47, 48, 63, 64}) {
            CHECK(pick_gemm(ultra_64c_256g, w4, kQkvg, R) == 7);   // base_64x16_k4
            CHECK(pick_gemm(ultra_64c_256g, w4, kWo,   R) == 7);   // base_64x16_k4
            CHECK(pick_gemm(ultra_64c_256g, w4, kDown, R) == 7);   // base_64x16_k4
            CHECK(pick_gemm(ultra_64c_256g, w4, kHead, R) == 7);   // base_64x16_k4
            CHECK(pick_gemm(ultra_64c_256g, w4, kWkv,  R) == 5);   // base_32x16_k4
        }
        // Ultra fused GU SwiGLU: R<=32 unchanged (1/2/4/5), R=33..64 -> 7 (gu_32x16_k64_kh2)
        CHECK(pick_gu(ultra_64c_256g, w4, 1) == 1);
        for (int R : {2, 8, 10, 11, 12})          CHECK(pick_gu(ultra_64c_256g, w4, R) == 2);  // base gu_16x16_kh4
        for (int R : {13, 16})                    CHECK(pick_gu(ultra_64c_256g, w4, R) == 4);  // gu_16x16_k64_kh2
        for (int R : {17, 24, 25, 26, 27, 32})    CHECK(pick_gu(ultra_64c_256g, w4, R) == 5);  // gu_32x16_k64_kh3
        for (int R : {33, 47, 48, 63, 64})        CHECK(pick_gu(ultra_64c_256g, w4, R) == 7);  // gu_32x16_k64_kh2
        for (int R : {33, 47, 48, 63, 64}) {
            int gu_base = -1;
            CHECK(pick_gu(ultra_64c_256g, false, R, &gu_base) == 3 && gu_base == 3);
        }
        for (int R : kAllR) {
            for (const MuseShape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
                CHECK(pick_gemm(ultra_64c_256g, w4, sh, R) != 15);
            }
            const int gk = pick_gu(ultra_64c_256g, w4, R);
            CHECK(gk != 6);
            if (R <= 32) CHECK(gk != 7);
        }

        // RAM-boundary negative fixture: 48c / 64 GiB (< 96 GiB) is not apple10-ultra-96g+.
        CHECK(!metal_tier_defaults(ultra_48c_64g, true, false, true).muse_q4k_w4);
        CHECK(pick_gu(ultra_48c_64g, false, 48) == 3);
        for (int R : kAllR) {
            const int gk = pick_gu(ultra_48c_64g, true, R);
            CHECK(gk != 6 && gk != 7);
            if (R >= 17) CHECK(gk == 5);
        }
    }

    // 4. AUTOTUNE=0 rollback & unmeasured tiers (Ultra 48c/64G, M5 10c/16G, M5 8c/16G, Max 40c/128G,
    //    M3 10c/24G, M4 10c/16G, Apple11 64c/256G): zero Proposal 2 leakage; 100% byte-identical to baseline.
    for (const MetalHwTopo& t : {pro_20c_64g, pro_20c_48g, ultra_64c_256g, ultra_48c_64g, m5_10c_16g,
                                 m5_8c_16g, max_32c_64g, max_40c_128g, m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
        const bool w4_off = metal_tier_defaults(t, false, false, true).muse_q4k_w4;
        CHECK(!w4_off);
        for (int R : kAllR) {
            for (const MuseShape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
                int base = -1;
                CHECK(pick_gemm(t, w4_off, sh, R, &base) == base);
            }
            int gu_base = -1;
            CHECK(pick_gu(t, w4_off, R, &gu_base) == gu_base);
        }
    }
    // Unmeasured tiers under AUTOTUNE=1 + Muse: w4_default == false -> base_kid everywhere.
    for (const MetalHwTopo& un : {pro_20c_48g, ultra_48c_64g, m5_10c_16g, m5_8c_16g, max_32c_64g,
                                  max_40c_128g, m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
        const bool w4_def = metal_tier_defaults(un, true, false, true).muse_q4k_w4;
        CHECK(!w4_def);
        for (int R : kAllR) {
            for (const MuseShape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
                int base = -1;
                CHECK(pick_gemm(un, w4_def, sh, R, &base) == base);
            }
            int gu_base = -1;
            CHECK(pick_gu(un, w4_def, R, &gu_base) == gu_base);
        }
    }
    // Even if W4 is forcibly enabled (STRATA_METAL_MUSE_Q4K_W4=1), Apple9 & Apple11 stay on base_kid,
    // and unmeasured Apple10 tiers stay byte-identical to pre-Proposal-2 Wave 5A (never emit kid=15/6/7).
    for (const MetalHwTopo& non_a10 : {m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
        for (int R : kAllR) {
            for (const MuseShape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
                int base = -1;
                CHECK(pick_gemm(non_a10, true, sh, R, &base) == base);
            }
            int gu_base = -1;
            CHECK(pick_gu(non_a10, true, R, &gu_base) == gu_base);
        }
    }
    for (const MetalHwTopo& un_a10 : {pro_20c_48g, ultra_48c_64g, m5_10c_16g, m5_8c_16g, max_32c_64g, max_40c_128g}) {
        for (int R : kAllR) {
            for (const MuseShape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
                CHECK(pick_gemm(un_a10, true, sh, R) != 15);
            }
            const int gk = pick_gu(un_a10, true, R);
            CHECK(gk != 6 && gk != 7);
        }
        // Spot-check exact pre-Proposal-2 Wave 5A equivalence on unmeasured Apple10 tiers:
        CHECK(pick_gemm(un_a10, true, kQkvg,  8) ==  4);
        CHECK(pick_gemm(un_a10, true, kQkvg, 12) ==  4);
        CHECK(pick_gemm(un_a10, true, kWo,    8) == 11);
        CHECK(pick_gemm(un_a10, true, kQkvg, 24) == 14);
        CHECK(pick_gemm(un_a10, true, kDown, 24) == 14);
        CHECK(pick_gemm(un_a10, true, kQkvg, 32) == 13);
        CHECK(pick_gemm(un_a10, true, kDown, 32) == 13);
        CHECK(pick_gu(un_a10, true,  8) == 2);
        CHECK(pick_gu(un_a10, true, 12) == 2);
        CHECK(pick_gu(un_a10, true, 32) == 5);
        CHECK(pick_gu(un_a10, true, 48) == 5);
    }

    // 5. Fused W4 vs split FFN dispatch routing helpers (Engine::try_dense_ffn_fused_muse):
    //    verifies R=49..64 on Apple10 Ultra is NOT bypassed by prefer_split when W4 is active,
    //    and falls back cleanly to split (17..32, 49..64) or base fused kid=3 (33..48) on rollback.
    {
        const int kFfnR[] = {1, 16, 17, 32, 33, 48, 49, 64, 65};
        // Ultra (w4=true): R in {17, 32, 33, 48, 49, 64} all prefer W4 fused (never bypassed by split).
        const bool w4_ultra = metal_tier_defaults(ultra_64c_256g, true, false, true).muse_q4k_w4;
        CHECK(w4_ultra);
        for (int R : kFfnR) {
            const bool want_w4 = (R >= 17 && R <= 64);
            const bool want_split = (R >= 17 && R <= 32) || (R >= 49 && R <= 64);
            CHECK(dense_a10_q4k_n16_prefer_w4_fused_ffn(R, w4_ultra) == want_w4);
            CHECK(dense_a10_q4k_n16_prefer_split_ffn(R) == want_split);
            if (R >= 17 && R <= 32) {
                CHECK(pick_gu(ultra_64c_256g, w4_ultra, R) == 5);
            } else if (R >= 33 && R <= 64) {
                CHECK(pick_gu(ultra_64c_256g, w4_ultra, R) == 7);
            }
        }

        // Ultra rollback (w4=false via AUTOTUNE=0 / FORCE_M3=1 / W4=0):
        // prefer_w4_fused_ffn is false for all R; R in {17, 32, 49, 64} -> split, R in {33, 48} -> base fused kid=3.
        const bool w4_ultra_off = metal_tier_defaults(ultra_64c_256g, false, false, true).muse_q4k_w4;
        CHECK(!w4_ultra_off);
        for (int R : kFfnR) {
            CHECK(!dense_a10_q4k_n16_prefer_w4_fused_ffn(R, w4_ultra_off));
            const bool split = dense_a10_q4k_n16_prefer_split_ffn(R);
            if (R == 17 || R == 32 || R == 49 || R == 64) {
                CHECK(split);
            } else {
                CHECK(!split);
                if (R == 33 || R == 48) {
                    int base = -1;
                    CHECK(pick_gu(ultra_64c_256g, w4_ultra_off, R, &base) == 3 && base == 3);
                }
            }
        }
        // Verify override=0 / AUTOTUNE=0 / FORCE_M3=1 all produce w4=false on Ultra.
        set_hw_topo_override_for_test(&ultra_64c_256g);
        set_metal_muse_glimmer_override_for_test(1);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        strata::poly::metal_muse_q4k_w4_set_override(0);
        CHECK(!dense_a10_q4k_n16_prefer_w4_fused_ffn(64, strata::poly::metal_muse_q4k_w4_flag_on()));
        strata::poly::metal_muse_q4k_w4_set_override(-1);
        if (parse_optional_bool_env("STRATA_METAL_MUSE_Q4K_W4") < 0) {
            set_metal_autotune_override_for_test(0);
            CHECK(!dense_a10_q4k_n16_prefer_w4_fused_ffn(64, strata::poly::metal_muse_q4k_w4_flag_on()));
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(1);
            CHECK(!dense_a10_q4k_n16_prefer_w4_fused_ffn(64, strata::poly::metal_muse_q4k_w4_flag_on()));
            set_metal_force_m3_override_for_test(0);
        }

        // Pro (w4=true): R=17 -> 5, R=32..63 -> 7, R=64 -> 9 (gu_esg4_64x32_k128), R=65 -> 8 (gu_esg4_32x32_k128).
        const bool w4_pro = metal_tier_defaults(pro_20c_64g, true, false, true).muse_q4k_w4;
        CHECK(w4_pro);
        for (int R : kFfnR) {
            CHECK(dense_a10_q4k_n16_prefer_w4_fused_ffn(R, w4_pro) == (R >= 17 && R <= 64));
            if (R == 17) {
                CHECK(pick_gu(pro_20c_64g, w4_pro, R) == 5);
            } else if (R >= 32 && R <= 63) {
                CHECK(pick_gu(pro_20c_64g, w4_pro, R) == 7);
            } else if (R == 64) {
                CHECK(pick_gu(pro_20c_64g, w4_pro, R) == 9);
            } else if (R == 65) {
                CHECK(pick_gu(pro_20c_64g, w4_pro, R) == 8);
            }
        }

        // Unmeasured tiers (w4=false default): never prefer W4 fused; split / base fused fallback unchanged.
        for (const MetalHwTopo& un : {pro_20c_48g, ultra_48c_64g, m5_10c_16g, m5_8c_16g, max_32c_64g,
                                      max_40c_128g, m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
            const bool w4_un = metal_tier_defaults(un, true, false, true).muse_q4k_w4;
            CHECK(!w4_un);
            for (int R : kFfnR) {
                CHECK(!dense_a10_q4k_n16_prefer_w4_fused_ffn(R, w4_un));
                if (R == 33 || R == 48) {
                    CHECK(!dense_a10_q4k_n16_prefer_split_ffn(R));
                    int base = -1;
                    CHECK(pick_gu(un, w4_un, R, &base) == 3 && base == 3);
                } else if (R == 17 || R == 32 || R == 49 || R == 64) {
                    CHECK(dense_a10_q4k_n16_prefer_split_ffn(R));
                }
            }
        }
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_qwen4_4sw_graduation() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            strata::poly::set_draft_head_screen_for_test(-1);
            strata::poly::metal_dense_a10_pro_tail_set_override(-1);
            strata::poly::metal_gdn_a10_nax_f32_set_override(-1);
            strata::poly::metal_gr_a10_sk2_4sg_set_override(-1);
            strata::poly::metal_head_q6k_n16_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo pro_16c_64g    = make_topo(true,  false, 17, 16,  64);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_24c_64g    = make_topo(true,  false, 17, 24,  64);
    const MetalHwTopo pro_20c_96g    = make_topo(true,  false, 17, 20,  96);
    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const MetalHwTopo m5_10c_16g     = make_topo(true,  false, 17, 10,  16);
    const MetalHwTopo m5_8c_16g      = make_topo(true,  false, 17,  8,  16);
    const MetalHwTopo max_40c_128g   = make_topo(true,  false, 17, 40, 128);
    const MetalHwTopo base_32c_64g   = make_topo(true,  false, 17, 32,  64);
    const MetalHwTopo pro_20c_48g    = make_topo(true,  false, 17, 20,  48);
    const MetalHwTopo m3_10c_24g     = make_topo(false, false, 15, 10,  24);
    const MetalHwTopo m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo a11_64c_256g   = make_topo(true,  true,  18, 64, 256);
    const MetalHwTopo a11_20c_64g    = make_topo(true,  true,  18, 20,  64);

    // 1. Pure tier matrix: strictly ON on apple10-64g+ && !ultra && !is_muse_glimmer && autotune=true.
    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_qwen = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/false);
            CHECK(d_qwen.draft_screen);
            CHECK(d_qwen.dense_a10_pro_tail);
            CHECK(d_qwen.gdn_a10_nax_f32);
            CHECK(d_qwen.gr_a10_sk2_4sg);

            const MetalTierDefaults d_muse = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/true);
            CHECK(!d_muse.draft_screen);
            CHECK(!d_muse.dense_a10_pro_tail);
            CHECK(!d_muse.gdn_a10_nax_f32);
            CHECK(!d_muse.gr_a10_sk2_4sg);

            for (bool muse : {false, true}) {
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.draft_screen);
                CHECK(!d_off.dense_a10_pro_tail);
                CHECK(!d_off.gdn_a10_nax_f32);
                CHECK(!d_off.gr_a10_sk2_4sg);
                check_all_tier_defaults_baseline(d_off);
            }
        }
    }

    // 2. All non-Pro tiers (Ultra, M5 10c/8c 16G, Max 40c 128G, Base 32c 64G, Pro 48G, M3 24G, M4 16G, Apple11)
    //    must keep all 4 fields strictly OFF across autotune/broad/muse combinations.
    const MetalHwTopo non_pro_tiers[] = {
        ultra_48c_96g, ultra_64c_256g, m5_10c_16g, m5_8c_16g, max_40c_128g,
        base_32c_64g, pro_20c_48g, m3_10c_24g, m4_10c_16g, a11_64c_256g, a11_20c_64g,
    };
    for (const MetalHwTopo& t : non_pro_tiers) {
        CHECK(!is_apple10_pro_64g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(!d.draft_screen);
                    CHECK(!d.dense_a10_pro_tail);
                    CHECK(!d.gdn_a10_nax_f32);
                    CHECK(!d.gr_a10_sk2_4sg);
                }
            }
        }
    }

    // 3. Dynamic runtime gate checks (metal_draft_screen_tier_default + 4 flag gates + HEAD_Q6K_N16 stays OFF).
    const bool env_ds_unset   = (parse_optional_bool_env("STRATA_POLY_DRAFT_SCREEN") < 0);
    const bool env_pt_unset   = (parse_optional_bool_env("STRATA_METAL_DENSE_A10_PRO_TAIL") < 0);
    const bool env_nax_unset  = (parse_optional_bool_env("STRATA_METAL_GDN_A10_NAX_F32") < 0);
    const bool env_sk2_unset  = (parse_optional_bool_env("STRATA_METAL_GR_A10_SK2_4SG") < 0);
    const bool env_hn16_unset = (parse_optional_bool_env("STRATA_METAL_HEAD_Q6K_N16") < 0);

    strata::poly::set_draft_head_screen_for_test(-1);
    strata::poly::metal_dense_a10_pro_tail_set_override(-1);
    strata::poly::metal_gdn_a10_nax_f32_set_override(-1);
    strata::poly::metal_gr_a10_sk2_4sg_set_override(-1);
    strata::poly::metal_head_q6k_n16_set_override(-1);

    auto check_gates = [&](bool expect_on) {
        CHECK(metal_draft_screen_tier_default() == expect_on);
        if (env_ds_unset)  CHECK(strata::poly::draft_head_screen_enabled() == expect_on);
        if (env_pt_unset)  CHECK(dense_a10_pro_tail_flag_on() == expect_on);
        if (env_nax_unset) CHECK(gdn_a10_nax_f32_flag_on() == expect_on);
        if (env_sk2_unset) CHECK(gr_a10_sk2_4sg_flag_on() == expect_on);
        // HEAD_Q6K_N16 was explicitly dropped by leave-one-out ablation and must remain OFF on every tier.
        if (env_hn16_unset) {
            CHECK(!strata::poly::metal_head_q6k_n16_flag_on());
            CHECK(!strata::poly::metal_head_q6k_n16_enabled());
        }
    };

    // Pro 20c 64G: ON only when autotune=1 && force_m3=0 && muse=0.
    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    check_gates(true);

    // FORCE_M3=1 disables all 4.
    set_metal_force_m3_override_for_test(1);
    check_gates(false);
    set_metal_force_m3_override_for_test(0);

    // AUTOTUNE=0 disables all 4.
    set_metal_autotune_override_for_test(0);
    check_gates(false);
    set_metal_autotune_override_for_test(1);

    // MuseGlimmer disables all 4.
    set_metal_muse_glimmer_override_for_test(1);
    check_gates(false);
    set_metal_muse_glimmer_override_for_test(0);

    // All non-Pro tiers keep all 4 OFF dynamically.
    for (const MetalHwTopo& t : {ultra_64c_256g, m5_10c_16g, m5_8c_16g, max_40c_128g,
                                 base_32c_64g, m3_10c_24g, m4_10c_16g, a11_64c_256g}) {
        set_hw_topo_override_for_test(&t);
        check_gates(false);
    }

    // 4. Explicit test overrides =0 / =1 always take precedence over tier default.
    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    strata::poly::set_draft_head_screen_for_test(0);
    strata::poly::metal_dense_a10_pro_tail_set_override(0);
    strata::poly::metal_gdn_a10_nax_f32_set_override(0);
    strata::poly::metal_gr_a10_sk2_4sg_set_override(0);
    CHECK(!strata::poly::draft_head_screen_enabled());
    CHECK(!dense_a10_pro_tail_flag_on());
    CHECK(!gdn_a10_nax_f32_flag_on());
    CHECK(!gr_a10_sk2_4sg_flag_on());

    set_hw_topo_override_for_test(&ultra_64c_256g);
    set_metal_autotune_override_for_test(0);
    set_metal_force_m3_override_for_test(1);
    set_metal_muse_glimmer_override_for_test(1);
    strata::poly::set_draft_head_screen_for_test(1);
    strata::poly::metal_dense_a10_pro_tail_set_override(1);
    strata::poly::metal_gdn_a10_nax_f32_set_override(1);
    strata::poly::metal_gr_a10_sk2_4sg_set_override(1);
    CHECK(strata::poly::draft_head_screen_enabled());
    CHECK(dense_a10_pro_tail_flag_on());
    CHECK(gdn_a10_nax_f32_flag_on());
    CHECK(gr_a10_sk2_4sg_flag_on());

    strata::poly::set_draft_head_screen_for_test(-1);
    strata::poly::metal_dense_a10_pro_tail_set_override(-1);
    strata::poly::metal_gdn_a10_nax_f32_set_override(-1);
    strata::poly::metal_gr_a10_sk2_4sg_set_override(-1);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}


void test_gdn_conv_adjoint_fused_tier_matrix() {
    auto make_topo = [](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    struct Guard {
        bool prev_opt;
        ~Guard() {
            strata::poly::metal_gdn_a10_fused_set_override(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
            strata::gpu::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    // 1. Verified Apple10 Pro >= 64 GiB and Apple10 Ultra >= 96 GiB: ON under autotune=true, OFF under autotune=false.
    const MetalHwTopo pro_tiers[] = {
        make_topo(true, false, 17, 16, 64),
        make_topo(true, false, 17, 20, 64),
        make_topo(true, false, 17, 24, 64),
        make_topo(true, false, 17, 20, 96),
    };
    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64, 128),
        make_topo(true, false, 17, 64, 256),
    };
    for (const MetalHwTopo& t : pro_tiers) {
        for (bool broad : {false, true}) {
            CHECK(metal_tier_defaults(t, true, broad).gdn_conv_adjoint_fused);
            CHECK(!metal_tier_defaults(t, false, broad).gdn_conv_adjoint_fused);
        }
        CHECK(gdn_a10_fused_solo_select_p(t) == 4);
        CHECK(gdn_a10_fused_seqs_select_p(2, t) == 1);
        CHECK(gdn_a10_fused_seqs_select_p(4, t) == 1);
        CHECK(gdn_a10_fused_seqs_select_p(8, t) == 1);
        CHECK(gdn_a10_fused_seqs_select_p(16, t) == 1);
    }
    for (const MetalHwTopo& t : ultra_tiers) {
        for (bool broad : {false, true}) {
            CHECK(metal_tier_defaults(t, true, broad).gdn_conv_adjoint_fused);
            CHECK(!metal_tier_defaults(t, false, broad).gdn_conv_adjoint_fused);
        }
        CHECK(gdn_a10_fused_solo_select_p(t) == 8);
        CHECK(gdn_a10_fused_seqs_select_p(2, t) == 4);
        CHECK(gdn_a10_fused_seqs_select_p(4, t) == 4);
        CHECK(gdn_a10_fused_seqs_select_p(8, t) == 4);
        CHECK(gdn_a10_fused_seqs_select_p(9, t) == 1);
        CHECK(gdn_a10_fused_seqs_select_p(16, t) == 1);
    }

    // 2. Non-whitelisted tiers must stay strictly FALSE regardless of autotune or m3_broad_opt.
    const MetalHwTopo off_tiers[] = {
        make_topo(true,  false, 17,  8,  16),  // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),  // apple10-stream-base
        make_topo(true,  false, 17, 20,  48),  // apple10 < 64G
        make_topo(true,  false, 17, 32,  64),  // apple10-base-64g+ (M5 Max unmeasured)
        make_topo(true,  false, 17, 40, 128),  // apple10-base-64g+ (M5 Max unmeasured)
        make_topo(true,  false, 17, 48,  64),  // apple10-base-64g+ (< 96G Ultra floor)
        make_topo(false, false, 16, 10,  16),  // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),  // apple9-m3-24g
        make_topo(true,  true,  18, 20,  64),  // apple11
        make_topo(true,  true,  18, 64, 256),  // apple11
        make_topo(false, false, 13,  8,  16),  // apple7
    };
    for (const MetalHwTopo& t : off_tiers) {
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                CHECK(!metal_tier_defaults(t, at, broad).gdn_conv_adjoint_fused);
            }
        }
    }

    // 3. Dynamic policy checks: optimize, AUTOTUNE=0, FORCE_M3=1, and test override.
    strata::poly::metal_gdn_a10_fused_set_override(-1);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    strata::gpu::metal::set_optimize(true);

    set_hw_topo_override_for_test(&pro_tiers[1]);  // apple10-pro-64g+
    CHECK(gdn_a10_fused_policy_enabled());
    set_metal_force_m3_override_for_test(1);
    CHECK(!gdn_a10_fused_policy_enabled());
    set_metal_force_m3_override_for_test(0);
    set_metal_autotune_override_for_test(0);
    CHECK(!gdn_a10_fused_policy_enabled());
    set_metal_autotune_override_for_test(1);
    strata::gpu::metal::set_optimize(false);
    CHECK(!gdn_a10_fused_policy_enabled());
    strata::gpu::metal::set_optimize(true);

    set_hw_topo_override_for_test(&ultra_tiers[2]);  // apple10-ultra-96g+
    CHECK(gdn_a10_fused_policy_enabled());
    strata::poly::metal_gdn_a10_fused_set_override(0);
    CHECK(!gdn_a10_fused_policy_enabled());
    strata::poly::metal_gdn_a10_fused_set_override(-1);

    for (const MetalHwTopo& t : {off_tiers[0], off_tiers[6], off_tiers[7]}) {
        set_hw_topo_override_for_test(&t);
        CHECK(!gdn_a10_fused_policy_enabled());
    }
    strata::poly::metal_gdn_a10_fused_set_override(1);
    CHECK(gdn_a10_fused_policy_enabled());

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple9_m3_24g_hk_flat_and_m3_ops_opt_graduation() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    // 1. Positive whitelist: verified apple9-m3-24g (gen=15, !a10, !a11, 8..10c, (18, 24] GiB).
    const MetalHwTopo m3_24g_tiers[] = {
        make_topo(false, false, 15,  8, 18 * GiB + 1),
        make_topo(false, false, 15,  8, 24 * GiB),
        make_topo(false, false, 15,  9, 20 * GiB),
        make_topo(false, false, 15, 10, 18 * GiB + 1),
        make_topo(false, false, 15, 10, 24 * GiB),
    };
    for (const MetalHwTopo& t : m3_24g_tiers) {
        CHECK(is_apple9_m3_24g_tier(t));
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-m3-24g") == 0);
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                CHECK(d_on.hk_flat_prefill);
                CHECK(d_on.m3_ops_opt);
                CHECK(!d_on.bco_multi_wave);
                CHECK(!d_on.metal_agg_bco);
                CHECK(metal_m3_system_opt_enabled_for(t, true, broad) == broad);
                if (!broad) {
                    CHECK(format_metal_tier_precision_flags(d_on) ==
                          "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16");
                }
                // STRATA_METAL_AUTOTUNE=0 atomic rollback
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.hk_flat_prefill);
                CHECK(!d_off.m3_ops_opt);
                CHECK(!d_off.bco_multi_wave);
                CHECK(!d_off.metal_agg_bco);
                CHECK(!metal_m3_system_opt_enabled_for(t, false, broad));
            }
            // Pure metal_m3_ops_opt_policy() checks on apple9-m3-24g
            CHECK(metal_m3_ops_opt_policy(nullptr, true, true, t, broad) == MetalM3OpsMode::Direct);
            CHECK(metal_m3_ops_opt_policy("", true, true, t, broad) == MetalM3OpsMode::Direct);
            for (const char* off_v : {"0", "off", "OFF", "false", "FALSE", "no", "NO", "garbage"}) {
                CHECK(metal_m3_ops_opt_policy(off_v, true, true, t, broad) == MetalM3OpsMode::Off);
            }
            for (const char* dir_v : {"1", "on", "true", "yes", "direct", "DIRECT"}) {
                CHECK(metal_m3_ops_opt_policy(dir_v, true, true, t, broad) == MetalM3OpsMode::Direct);
            }
            for (const char* ban_v : {"2", "bandit", "BANDIT", "auto", "AUTO"}) {
                CHECK(metal_m3_ops_opt_policy(ban_v, true, true, t, broad) == MetalM3OpsMode::Bandit);
            }
            // Fail closed on optimize=false or autotune=false even with explicit env
            CHECK(metal_m3_ops_opt_policy(nullptr, false, true, t, broad) == MetalM3OpsMode::Off);
            CHECK(metal_m3_ops_opt_policy("1", false, true, t, broad) == MetalM3OpsMode::Off);
            CHECK(metal_m3_ops_opt_policy("2", false, true, t, broad) == MetalM3OpsMode::Off);
            CHECK(metal_m3_ops_opt_policy(nullptr, true, false, t, broad) == MetalM3OpsMode::Off);
            CHECK(metal_m3_ops_opt_policy("1", true, false, t, broad) == MetalM3OpsMode::Off);
            CHECK(metal_m3_ops_opt_policy("2", true, false, t, broad) == MetalM3OpsMode::Off);
        }
    }

    // 2. Strict zero-extrapolation negative matrix across all other Apple Silicon SKUs
    //    (including m3_broad_opt=true): m3_ops_opt MUST stay false everywhere else, and
    //    hk_flat_prefill MUST remain unchanged everywhere else (true only on apple9-m4-16g & apple10-m5-16g).
    struct NegCase {
        MetalHwTopo topo;
        bool expect_hk_flat_when_at;
    };
    const NegCase neg_cases[] = {
        // M3 <= 18 GiB (exact 18 GiB boundary & below)
        {make_topo(false, false, 15,  8,  8 * GiB), false},
        {make_topo(false, false, 15,  8, 16 * GiB), false},
        {make_topo(false, false, 15, 10, 16 * GiB), false},
        {make_topo(false, false, 15, 10, 18 * GiB), false},
        // M3 core / RAM boundaries outside (8..10c, (18, 24] GiB)
        {make_topo(false, false, 15,  7, 24 * GiB), false},
        {make_topo(false, false, 15, 11, 24 * GiB), false},
        {make_topo(false, false, 15, 10, 24 * GiB + 1), false},
        {make_topo(false, false, 15, 10, 32 * GiB), false},
        // M3 Pro / Max / Ultra
        {make_topo(false, false, 15, 14, 18 * GiB), false},
        {make_topo(false, false, 15, 14, 24 * GiB), false},
        {make_topo(false, false, 15, 18, 24 * GiB), false},
        {make_topo(false, false, 15, 18, 36 * GiB), false},
        {make_topo(false, false, 15, 30, 36 * GiB), false},
        {make_topo(false, false, 15, 40, 64 * GiB), false},
        {make_topo(false, false, 15, 40, 128 * GiB), false},
        {make_topo(false, false, 15, 80, 512 * GiB), false},
        // M4 16G (hk_flat unchanged true), M4 24G, M4 Pro 48G
        {make_topo(false, false, 16,  8, 16 * GiB), true},
        {make_topo(false, false, 16, 10, 16 * GiB), true},
        {make_topo(false, false, 16, 10, 24 * GiB), false},
        {make_topo(false, false, 16, 20, 48 * GiB), false},
        // M5 8c 16G (hk_flat unchanged true), M5 10c 16G/24G, M5 Pro 64G, M5 Ultra 96G/256G
        {make_topo(true,  false, 17,  8, 16 * GiB), true},
        {make_topo(true,  false, 17, 10, 16 * GiB), false},
        {make_topo(true,  false, 17, 10, 24 * GiB), false},
        {make_topo(true,  false, 17, 20, 64 * GiB), false},
        {make_topo(true,  false, 17, 48, 96 * GiB), false},
        {make_topo(true,  false, 17, 64, 256 * GiB), false},
        // M1 / M2 (gen 13 / 14)
        {make_topo(false, false, 13,  7,  8 * GiB), false},
        {make_topo(false, false, 13,  8, 16 * GiB), false},
        {make_topo(false, false, 13, 32, 64 * GiB), false},
        {make_topo(false, false, 14, 10, 24 * GiB), false},
        {make_topo(false, false, 14, 76, 192 * GiB), false},
        // Apple11 & mismatched is_apple10 on gen=15
        {make_topo(false, true,  15, 10, 24 * GiB), false},
        {make_topo(true,  false, 15, 10, 24 * GiB), false},
        {make_topo(true,  true,  18, 12, 24 * GiB), false},
        {make_topo(true,  true,  18, 64, 256 * GiB), false},
    };
    for (const NegCase& c : neg_cases) {
        CHECK(!is_apple9_m3_24g_tier(c.topo));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                const MetalTierDefaults d = metal_tier_defaults(c.topo, at, broad);
                CHECK(!d.m3_ops_opt);
                CHECK(d.hk_flat_prefill == (at && c.expect_hk_flat_when_at));
                CHECK(metal_m3_ops_opt_policy(nullptr, true, at, c.topo, broad) == MetalM3OpsMode::Off);
                CHECK(metal_m3_ops_opt_policy("", true, at, c.topo, broad) == MetalM3OpsMode::Off);
                if (c.topo.is_apple11) {
                    CHECK(metal_m3_ops_opt_policy("1", true, at, c.topo, broad) == MetalM3OpsMode::Off);
                    CHECK(metal_m3_ops_opt_policy("2", true, at, c.topo, broad) == MetalM3OpsMode::Off);
                } else {
                    CHECK(metal_m3_ops_opt_policy("1", true, at, c.topo, broad) ==
                          (at ? MetalM3OpsMode::Direct : MetalM3OpsMode::Off));
                    CHECK(metal_m3_ops_opt_policy("2", true, at, c.topo, broad) ==
                          (at ? MetalM3OpsMode::Bandit : MetalM3OpsMode::Off));
                }
            }
        }
    }
}

void test_linear_guess_slope_bounds_tier_matrix() {
    auto make_topo = [](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    // 1. Whitelisted apple10-ultra-96g+ tiers: (0.08f, 0.06f) when autotune=true, (0.0f, 0.0f) when autotune=false.
    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64, 128),
        make_topo(true, false, 17, 64, 256),
        make_topo(true, false, 17, 80, 512),
    };
    for (const MetalHwTopo& t : ultra_tiers) {
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                CHECK(d_on.linear_guess_unmeasured == 0.08f);
                CHECK(d_on.linear_guess_clamp_lo == 0.06f);
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(d_off.linear_guess_unmeasured == 0.0f);
                CHECK(d_off.linear_guess_clamp_lo == 0.0f);
            }
        }
    }

    // 2. All non-Ultra tiers stay strictly (0.0f, 0.0f) across autotune/broad/muse combinations.
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(true,  false, 17, 16,  64),  // apple10-64g+ Pro
        make_topo(true,  false, 17, 20,  64),  // apple10-64g+ Pro
        make_topo(true,  false, 17, 24,  64),  // apple10-64g+ Pro
        make_topo(true,  false, 17, 20,  96),  // apple10-64g+ Pro 96G
        make_topo(true,  false, 17,  8,  16),  // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),  // apple10-stream-base
        make_topo(true,  false, 17, 20,  48),  // apple10 unmeasured 48G
        make_topo(true,  false, 17, 32,  64),  // apple10-base-64g+ unmeasured
        make_topo(true,  false, 17, 40, 128),  // apple10-base-64g+ unmeasured
        make_topo(true,  false, 17, 47,  96),  // apple10-base-64g+ (< 48c Ultra floor)
        make_topo(true,  false, 17, 48,  64),  // apple10-base-64g+ (< 96G Ultra floor)
        make_topo(false, false, 16, 10,  16),  // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),  // apple9-m3-24g
        make_topo(false, false, 15, 10,  16),  // apple9-stream-base
        make_topo(false, false, 16, 20,  36),  // apple9-base
        make_topo(false, false, 13,  8,  16),  // apple7 baseline
        make_topo(true,  true,  18, 64, 256),  // apple11 unmeasured
        make_topo(true,  false, 18, 64, 256),  // gpu_gen>=18 unmeasured
    };
    for (const MetalHwTopo& t : non_ultra_tiers) {
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(d.linear_guess_unmeasured == 0.0f);
                    CHECK(d.linear_guess_clamp_lo == 0.0f);
                }
            }
        }
    }

    // 3. Runtime metal_linear_guess_slope_defaults() + Guesses::configure_priors() matrix.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_m3_broad_opt_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);

    set_hw_topo_override_for_test(&ultra_tiers[2]);  // apple10-ultra-96g+ (64c 256G)
    {
        // Default-constructed Guesses never reads host topology; remains baseline (0.35, 0.20).
        strata::poly::Guesses g;
        CHECK(g.linear_unmeasured() == strata::poly::Guesses::kUnmeasured);
        CHECK(g.linear_clamp_lo() == strata::poly::Guesses::kSlopeClampLo);

        double u = -1.0, lo = -1.0;
        CHECK(metal_linear_guess_slope_defaults(u, lo));
        CHECK(std::fabs(u - 0.08) < 1e-6);
        CHECK(std::fabs(lo - 0.06) < 1e-6);

        // all_cached=true activates (0.08, 0.06); all_cached=false resets to (0.35, 0.20).
        g.configure_priors(0.16, false, /*all_cached=*/true);
        CHECK(std::fabs(g.linear_unmeasured() - 0.08) < 1e-6);
        CHECK(std::fabs(g.linear_clamp_lo() - 0.06) < 1e-6);

        g.configure_priors(0.16, false, /*all_cached=*/false);
        CHECK(g.linear_unmeasured() == strata::poly::Guesses::kUnmeasured);
        CHECK(g.linear_clamp_lo() == strata::poly::Guesses::kSlopeClampLo);

        // FORCE_M3=1 disables linear slope bounds even on apple10-ultra-96g+ with all_cached=true.
        g.configure_priors(0.16, false, /*all_cached=*/true);
        set_metal_force_m3_override_for_test(1);
        CHECK(!metal_linear_guess_slope_defaults(u, lo));
        CHECK(u == 0.0 && lo == 0.0);
        g.configure_priors(0.16, false, /*all_cached=*/true);
        CHECK(g.linear_unmeasured() == strata::poly::Guesses::kUnmeasured);
        CHECK(g.linear_clamp_lo() == strata::poly::Guesses::kSlopeClampLo);
        set_metal_force_m3_override_for_test(0);

        // AUTOTUNE=0 disables linear slope bounds even on apple10-ultra-96g+ with all_cached=true.
        g.configure_priors(0.16, false, /*all_cached=*/true);
        set_metal_autotune_override_for_test(0);
        CHECK(!metal_linear_guess_slope_defaults(u, lo));
        CHECK(u == 0.0 && lo == 0.0);
        g.configure_priors(0.16, false, /*all_cached=*/true);
        CHECK(g.linear_unmeasured() == strata::poly::Guesses::kUnmeasured);
        CHECK(g.linear_clamp_lo() == strata::poly::Guesses::kSlopeClampLo);
        set_metal_autotune_override_for_test(1);
    }

    // Non-Ultra tiers keep runtime helper false and configure_priors at baseline (0.35, 0.20).
    for (const MetalHwTopo& t : {non_ultra_tiers[1], non_ultra_tiers[4], non_ultra_tiers[11],
                                 non_ultra_tiers[12], non_ultra_tiers[16]}) {
        set_hw_topo_override_for_test(&t);
        double u = -1.0, lo = -1.0;
        CHECK(!metal_linear_guess_slope_defaults(u, lo));
        CHECK(u == 0.0 && lo == 0.0);
        strata::poly::Guesses g;
        g.set_linear_slope_bounds(0.08, 0.06);
        g.configure_priors(0.16, false, /*all_cached=*/true);
        CHECK(g.linear_unmeasured() == strata::poly::Guesses::kUnmeasured);
        CHECK(g.linear_clamp_lo() == strata::poly::Guesses::kSlopeClampLo);
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_ultra_qsa_decode_v4_whitelist() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            strata::poly::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            set_metal_qsa_decode_v4_override_for_test(-1);
            set_metal_mtl4_override_for_test(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64,  96),
        make_topo(true, false, 17, 64, 128),
        make_topo(true, false, 17, 64, 256),
        make_topo(true, false, 17, 80, 512),
    };

    // 20 non-Ultra synthetic topologies (covering all 18+ non-Ultra tiers & exact boundary edges).
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(false, false, 13,  8,  16),               // Apple7 M1 16 GiB
        make_topo(false, false, 14, 10,  24),               // Apple8 M2 24 GiB
        make_topo(false, false, 14, 32,  64),               // Apple8 M2 Max 64 GiB
        make_topo(false, false, 15, 10,  24),               // Apple9 M3 24 GiB (apple9-m3-24g)
        make_topo(false, false, 16, 10,  16),               // Apple9 M4 16 GiB (apple9-m4-16g)
        make_topo(false, false, 16, 20,  48),               // Apple9 M4 Pro 48 GiB
        make_topo(false, false, 16, 40, 128),               // Apple9 M4 Max 128 GiB
        make_topo(true,  false, 17,  8,  16),               // Apple10 M5 Air 8c 16 GiB (apple10-m5-16g)
        make_topo(true,  false, 17, 10,  16),               // Apple10 10c 16 GiB (apple10-stream-base)
        make_topo(true,  false, 17, 10,  24),               // Apple10 10c 24 GiB (apple10-stream-base)
        make_topo(true,  false, 17, 16,  64),               // Apple10 Pro 16c 64 GiB (apple10-64g+)
        make_topo(true,  false, 17, 20,  48),               // Apple10 Pro 20c 48 GiB (< 64 GiB)
        make_topo(true,  false, 17, 20,  64),               // Apple10 Pro 20c 64 GiB (apple10-64g+)
        make_topo(true,  false, 17, 24,  96),               // Apple10 Pro 24c 96 GiB (apple10-64g+)
        make_topo(true,  false, 17, 32,  64),               // Apple10 Max 32c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 40, 128),               // Apple10 Max 40c 128 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 47,  96),               // Apple10 47c 96 GiB (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // Apple10 48c (96 GiB - 1 B)
        make_topo(true,  false, 17, 48,  64),               // Apple10 48c 64 GiB (< 96 GiB floor)
        make_topo(true,  true,  18, 64, 256),               // Apple11 64c 256 GiB
        make_topo(true,  false, 18, 64, 256),               // gen=18 64c 256 GiB
        make_topo(true,  true,  17, 64, 256),               // is_apple11 flag set
    };

    // 1. Positive: strictly apple10-ultra-96g+ under autotune=true && !FORCE_M3.
    const bool sf_env_unset =
        (!std::getenv("STRATA_METAL_A10_SERIAL_FUSE") || !*std::getenv("STRATA_METAL_A10_SERIAL_FUSE"));
    set_metal_qsa_decode_v4_override_for_test(-1);
    strata::poly::metal_qsa_a10_nvfp4_mpp_set_override(-1);
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(d_on.qsa_decode_v4);
                CHECK(d_on.qsa_solo_nvfp4_v4);
                CHECK(d_on.a10_serial_fuse_auto_min_rows == 32);
                CHECK(d_on.a10_serial_fuse_qsa_auto_min_rows == 16);
                CHECK(!d_off.qsa_decode_v4);
                CHECK(!d_off.qsa_solo_nvfp4_v4);
                CHECK(d_off.a10_serial_fuse_auto_min_rows == 0);
                CHECK(d_off.a10_serial_fuse_qsa_auto_min_rows == 0);
            }
        }
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_mtl4_override_for_test(1);
        CHECK(metal_qsa_decode_v4_enabled());
        CHECK(strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled() ==
              strata::poly::metal_qsa_a10_nvfp4_mpp_enabled());
        if (sf_env_unset) {
            CHECK(a10_serial_fuse_flag_min_rows() == 32);
            CHECK(a10_serial_fuse_flag_qsa_min_rows() == 16);
        }
        // STRATA_METAL_MTL4=0 disables solo V4 cleanly and rolls QSA min_rows back to 32.
        set_metal_mtl4_override_for_test(0);
        CHECK(!strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled());
        if (sf_env_unset) {
            CHECK(a10_serial_fuse_flag_qsa_min_rows() == 32);
        }
        set_metal_mtl4_override_for_test(1);
        // STRATA_METAL_QSA_A10_NVFP4_MPP=0 disables solo V4 cleanly.
        strata::poly::metal_qsa_a10_nvfp4_mpp_set_override(0);
        CHECK(!strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled());
        strata::poly::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        // STRATA_METAL_FORCE_M3=1 disables cleanly.
        set_metal_force_m3_override_for_test(1);
        CHECK(!metal_qsa_decode_v4_enabled());
        CHECK(!strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled());
        // STRATA_METAL_AUTOTUNE=0 disables cleanly.
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(!metal_qsa_decode_v4_enabled());
        CHECK(!strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled());
        // Test override=0 disables on Ultra even under autotune=1 && !FORCE_M3.
        set_metal_autotune_override_for_test(1);
        set_metal_qsa_decode_v4_override_for_test(0);
        CHECK(!metal_qsa_decode_v4_enabled());
        CHECK(!strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled());
        set_metal_qsa_decode_v4_override_for_test(-1);
        set_metal_mtl4_override_for_test(-1);
    }

    // 2. Negative: zero extrapolation on ALL non-Ultra tiers across autotune/broad/muse.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_mtl4_override_for_test(1);
    set_metal_qsa_decode_v4_override_for_test(-1);
    strata::poly::metal_qsa_a10_nvfp4_mpp_set_override(-1);
    for (const MetalHwTopo& t : non_ultra_tiers) {
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(!d.qsa_decode_v4);
                    CHECK(!d.qsa_solo_nvfp4_v4);
                    CHECK(d.a10_serial_fuse_auto_min_rows == 0);
                    CHECK(d.a10_serial_fuse_qsa_auto_min_rows == 0);
                }
            }
        }
        set_hw_topo_override_for_test(&t);
        CHECK(!metal_qsa_decode_v4_enabled());
        CHECK(!strata::poly::metal_qsa_a10_solo_nvfp4_v4_enabled());
    }
    set_metal_mtl4_override_for_test(-1);

    // 3. Test override=1 enables policy predicate cleanly (for unit parity tests on any host).
    set_hw_topo_override_for_test(&non_ultra_tiers[4]);  // Apple9 M4 16 GiB
    set_metal_qsa_decode_v4_override_for_test(1);
    CHECK(metal_qsa_decode_v4_enabled());
    set_metal_qsa_decode_v4_override_for_test(-1);
    CHECK(!metal_qsa_decode_v4_enabled());

    // 4. V4 split-count heuristic (64c Ultra, n_kv=2, sel_cap=2048):
    //    R<=16 -> s16, 17<=R<=24 -> s12, 25<=R<=32 -> s8, R=64 -> s4, R=128 -> s2, R=256 -> s1.
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/16, /*ng=*/8,   /*n_kv=*/2, 2048, 64) == 16);
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/24, /*ng=*/12,  /*n_kv=*/2, 2048, 64) == 12);
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/32, /*ng=*/16,  /*n_kv=*/2, 2048, 64) == 8);
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/64, /*ng=*/32,  /*n_kv=*/2, 2048, 64) == 4);
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/128,/*ng=*/64,  /*n_kv=*/2, 2048, 64) == 2);
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/256,/*ng=*/128, /*n_kv=*/2, 2048, 64) == 1);
    CHECK(qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(/*rows=*/16, /*ng=*/8,   /*n_kv=*/2, 128,  64) == 2);

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_ultra_verify_cb_chunk_policy() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),  // exact lower bound (48c / 96 GiB)
        make_topo(true, false, 17, 64,  96),
        make_topo(true, false, 17, 64, 256),  // measured Apple10 Ultra 64c / 256 GiB
        make_topo(true, false, 17, 80, 512),
    };
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(true,  false, 17, 47,  96),               // 47c (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // 48c (96 GiB - 1 byte)
        make_topo(true,  false, 17, 48,  64),               // 48c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 32,  64),               // 32c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 20,  64),               // 20c 64 GiB (apple10-64g+)
        make_topo(true,  false, 17, 20,  96),               // 20c 96 GiB (apple10-64g+)
        make_topo(true,  false, 17,  8,  16),               // 8c 16 GiB (apple10-m5-16g)
        make_topo(false, false, 16, 10,  16),               // 10c 16 GiB (apple9-m4-16g)
        make_topo(false, false, 15, 10,  24),               // 10c 24 GiB (apple9-m3-24g)
        make_topo(true,  true,  18, 64, 256),               // Apple11 gen 18 64c 256 GiB
        make_topo(true,  false, 18, 64, 256),               // gen 18 without is_apple11
        make_topo(true,  true,  17, 64, 256),               // is_apple11 flag on gen 17
        make_topo(false, false, 13,  8,  16),               // Apple7
        make_topo(false, false, 14, 10,  24),               // Apple8
        make_topo(false, false,  0, 64, 256),               // unknown gen 0
    };

    // 1. Positive tier & rollback matrix: strictly apple10-ultra-96g+ with autotune=1 and !force_m3.
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                CHECK(metal_tier_defaults(t, true, broad, muse).verify_cb_chunk);
                CHECK(!metal_tier_defaults(t, false, broad, muse).verify_cb_chunk);
            }
        }
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        CHECK(metal_verify_cb_chunk_enabled());
        // STRATA_METAL_FORCE_M3=1 disables cleanly.
        set_metal_force_m3_override_for_test(1);
        CHECK(!metal_verify_cb_chunk_enabled());
        // STRATA_METAL_AUTOTUNE=0 disables cleanly.
        set_metal_force_m3_override_for_test(0);
        set_metal_autotune_override_for_test(0);
        CHECK(!metal_verify_cb_chunk_enabled());
        // Both off/forced disables cleanly.
        set_metal_force_m3_override_for_test(1);
        CHECK(!metal_verify_cb_chunk_enabled());
    }

    // 2. Negative tier matrix: zero extrapolation on ALL non-Ultra / unmeasured tiers.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    for (const MetalHwTopo& t : non_ultra_tiers) {
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    CHECK(!metal_tier_defaults(t, at, broad, muse).verify_cb_chunk);
                }
            }
        }
        set_hw_topo_override_for_test(&t);
        CHECK(!metal_verify_cb_chunk_enabled());
    }

    // 3. Schedule boundary checks for metal_verify_cb_should_submit(enabled, rel, span, n).
    // Disabled must always return false.
    for (int rel : {-1, 0, 1, 6, 16, 28, 39, 40}) {
        CHECK(!metal_verify_cb_should_submit(false, rel, 40, 16));
    }
    // Full 40-layer span across valid decode verify batch sizes n in {1, 8, 16, 64, 256}.
    for (int n : {1, 8, 16, 64, 256}) {
        for (int rel = -1; rel <= 41; ++rel) {
            const bool expect = (rel == 1 || rel == 6 || rel == 16 || rel == 28);
            CHECK(metal_verify_cb_should_submit(true, rel, 40, n) == expect);
        }
    }
    // Out-of-range batch sizes n <= 0 or n > 256 always return false.
    for (int n : {-8, 0, 257, 512}) {
        for (int rel : {1, 6, 16, 28}) {
            CHECK(!metal_verify_cb_should_submit(true, rel, 40, n));
        }
    }
    // Short spans (< 32) always return false.
    for (int span : {-1, 0, 1, 16, 31}) {
        for (int rel : {1, 6, 16, 28}) {
            CHECK(!metal_verify_cb_should_submit(true, rel, span, 16));
        }
    }
    // Exact lower-bound span == 32: submits at {1, 6, 16, 28}, never at rel <= 0 or rel >= 32.
    for (int rel = 0; rel <= 33; ++rel) {
        const bool expect = (rel == 1 || rel == 6 || rel == 16 || rel == 28);
        CHECK(metal_verify_cb_should_submit(true, rel, 32, 16) == expect);
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_w4_prefill_harvest() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    // 1. Positive tiers: verified Apple10 >= 64 GiB (Pro 16..24c >= 64 GiB and Ultra >= 48c >= 96 GiB).
    const MetalHwTopo pro_tiers[] = {
        make_topo(true, false, 17, 16, 64),
        make_topo(true, false, 17, 20, 64),
        make_topo(true, false, 17, 24, 64),
        make_topo(true, false, 17, 20, 96),
    };
    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),
        make_topo(true, false, 17, 64, 256),
    };

    auto check_positive = [&](const MetalHwTopo& t) {
        CHECK(is_apple10_verified_tier(t));
        // 3-arg default (non-Muse) and 4-arg explicit non-Muse -> ON under autotune && !force_m3.
        CHECK(metal_a10_direct_i8_prefill_enabled_for(t, true, false));
        CHECK(metal_a10_direct_i8_prefill_enabled_for(t, true, false, false));
        CHECK(strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, true, false));
        CHECK(strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, true, false, false));
        // Muse-Glimmer stays strictly OFF on both Pro and Ultra.
        CHECK(!metal_a10_direct_i8_prefill_enabled_for(t, true, false, true));
        CHECK(!strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, true, false, true));
        // STRATA_METAL_AUTOTUNE=0 and STRATA_METAL_FORCE_M3=1 rollbacks stay strictly OFF.
        for (bool muse : {false, true}) {
            CHECK(!metal_a10_direct_i8_prefill_enabled_for(t, false, false, muse));
            CHECK(!metal_a10_direct_i8_prefill_enabled_for(t, true,  true,  muse));
            CHECK(!metal_a10_direct_i8_prefill_enabled_for(t, false, true,  muse));
            CHECK(!strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, false, false, muse));
            CHECK(!strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, true,  true,  muse));
            CHECK(!strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, false, true,  muse));
        }
    };
    for (const MetalHwTopo& t : pro_tiers) check_positive(t);
    for (const MetalHwTopo& t : ultra_tiers) check_positive(t);

    // 2. Negative tiers: zero extrapolation across all unverified / sibling / legacy / future tiers.
    const MetalHwTopo negative_tiers[] = {
        make_topo(true,  false, 17,  8,  16),               // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),               // apple10-stream-base 10c/16G
        make_topo(true,  false, 17, 10,  24),               // apple10-stream-base 10c/24G
        make_topo(true,  false, 17, 15,  64),               // < 16c Pro floor
        make_topo(true,  false, 17, 20,  48),               // < 64 GiB Pro floor
        make_topo_bytes(true, false, 17, 20, 64 * GiB - 1), // exact 64 GiB - 1 B boundary
        make_topo(true,  false, 17, 25,  64),               // > 24c Pro ceiling
        make_topo(true,  false, 17, 32,  64),               // unmeasured 32c Max
        make_topo(true,  false, 17, 40, 128),               // unmeasured 40c Max
        make_topo(true,  false, 17, 47,  96),               // < 48c Ultra floor
        make_topo(true,  false, 17, 48,  64),               // < 96 GiB Ultra floor
        make_topo(false, false, 16, 10,  16),               // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),               // apple9-m3-24g
        make_topo(false, false, 13,  8,  16),               // apple7
        make_topo(false, false, 14, 76, 192),               // apple8
        make_topo(true,  true,  17, 20,  64),               // is_apple11 flag set
        make_topo(true,  true,  18, 64, 256),               // apple11 gen=18
        make_topo(true,  false, 18, 20,  64),               // gen=18 without is_apple11
        make_topo(false, false,  0, 64, 256),               // unknown arch (gen=0)
    };
    for (const MetalHwTopo& t : negative_tiers) {
        CHECK(!is_apple10_verified_tier(t));
        CHECK(!metal_a10_direct_i8_prefill_enabled_for(t, true, false));
        CHECK(!strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, true, false));
        for (bool at : {true, false}) {
            for (bool fm3 : {false, true}) {
                for (bool muse : {false, true}) {
                    CHECK(!metal_a10_direct_i8_prefill_enabled_for(t, at, fm3, muse));
                    CHECK(!strata::poly::metal_gr_prefill_a10_ultra_fuse_enabled_for(t, at, fm3, muse));
                }
            }
        }
    }

    // 3. Non-graduated Ultra-only features stay strictly OFF on apple10-pro-64g.
    for (const MetalHwTopo& t : pro_tiers) {
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(d.linear_guess_unmeasured == 0.0f && d.linear_guess_clamp_lo == 0.0f);
                    CHECK(!d.qsa_decode_v4);
                    CHECK(!d.qsa_solo_nvfp4_v4);
                    CHECK(d.a10_serial_fuse_qsa_auto_min_rows == 0);
                }
            }
        }
        CHECK(!metal_large_prompt_batch_scratch_enabled(t, true, false, false));
        CHECK(!metal_large_prompt_batch_scratch_enabled(t, true, false, true));
        CHECK(topo_default_prompt_batch(t, false) == 4096);
        CHECK(topo_default_prompt_batch(t, true) == 4096);
    }
}

void test_apple10_ultra_routeB_burst_tree16_whitelist() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };
    struct Guard {
        ~Guard() {
            strata::poly::metal_max_win_graphs_set_override_for_test(-1);
            strata::poly::metal_batch_tree16_m_set_override(-1);
            strata::poly::metal_batch_mini_tree_set_override(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const MetalHwTopo ultra_80c_512g = make_topo(true,  false, 17, 80, 512);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo non_ultra[] = {
        make_topo(true,  false, 17, 16,  64),  // apple10-64g+ (Pro 16c)
        pro_20c_64g,                           // apple10-64g+ (Pro 20c)
        make_topo(true,  false, 17, 24,  96),  // apple10-64g+ (Pro 24c 96G)
        make_topo(true,  false, 17, 40, 128),  // apple10-base-64g+ (Max 40c)
        make_topo(true,  false, 17,  8,  16),  // apple10-m5-16g
        m4_10c_16g,                            // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),  // apple9-m3-24g
        make_topo(false, false, 13,  8,  16),  // apple7-m1-16g
        make_topo(true,  true,  18, 64, 256),  // apple11 (gen 18)
    };

    // 1. Pure resolvers for max_n_act, xlane_max_m, greedy mini-tree preservation, and per-step budget config.
    CHECK(strata::poly::resolve_batch_tree16_max_n_act(-1, false, 4) == 4);
    CHECK(strata::poly::resolve_batch_tree16_max_n_act(-1, true,  4) == 6);
    CHECK(strata::poly::resolve_batch_tree16_max_n_act( 2, false, 4) == 6);
    CHECK(strata::poly::resolve_batch_tree16_max_n_act( 1, false, 4) == 4);
    CHECK(strata::poly::resolve_batch_tree16_xlane_max_m(-1, false, 5) == 5);
    CHECK(strata::poly::resolve_batch_tree16_xlane_max_m(-1, true,  5) == 0);
    CHECK(strata::poly::resolve_batch_tree16_xlane_max_m( 4, false, 5) == 0);
    CHECK(strata::poly::resolve_batch_tree16_xlane_max_m( 0, false, 5) == 0);
    // Greedy mini-tree resolver: 5 combinations (default Ultra, FORCE_M3/mode=1, AUTOTUNE=0, env=0, explicit env=2).
    CHECK(strata::poly::resolve_batch_mini_tree_greedy_enabled(-1, 2, true));
    CHECK(!strata::poly::resolve_batch_mini_tree_greedy_enabled(-1, 2, false));
    CHECK(strata::poly::resolve_batch_mini_tree_greedy_enabled(-1, 1, true));
    CHECK(strata::poly::resolve_batch_mini_tree_greedy_enabled( 1, 1, false));
    CHECK(!strata::poly::resolve_batch_mini_tree_greedy_enabled(-1, 0, false));
    CHECK(!strata::poly::resolve_batch_mini_tree_greedy_enabled( 0, 0, true));
    CHECK(!strata::poly::resolve_batch_mini_tree_greedy_enabled( 2, 2, true));

    {
        const auto c4 = strata::poly::resolve_batch_tree16_budget(true, 4, 0, 5);
        CHECK(c4.m_target == 4 && c4.xlane_max_m == 5 && c4.nd_m == 5);
        const auto c3 = strata::poly::resolve_batch_tree16_budget(true, 3, 0, 5);
        CHECK(c3.m_target == 5 && c3.xlane_max_m == 0 && c3.nd_m == 5);
        const auto c2 = strata::poly::resolve_batch_tree16_budget(true, 2, 0, 5);
        CHECK(c2.m_target == 8 && c2.xlane_max_m == 0 && c2.nd_m == 8);
        const auto c4_ov = strata::poly::resolve_batch_tree16_budget(true, 4, 6, 0);
        CHECK(c4_ov.m_target == 6 && c4_ov.xlane_max_m == 0 && c4_ov.nd_m == 6);
        const auto off = strata::poly::resolve_batch_tree16_budget(false, 4, 0, 5);
        CHECK(off.m_target == 0 && off.xlane_max_m == 0 && off.nd_m == 0);
    }

    // 2. Live centralized resolvers across Ultra vs non-Ultra, AUTOTUNE=0, FORCE_M3=1, and explicit env overrides.
    strata::poly::metal_max_win_graphs_set_override_for_test(0);  // ignore ambient STRATA_METAL_MAX_WIN_GRAPHS
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    strata::poly::metal_batch_mini_tree_set_override(-1);
    strata::poly::metal_batch_tree16_m_set_override(-1);

    const bool mt_unset = (std::getenv("STRATA_POLY_BATCH_MINI_TREE") == nullptr ||
                           !*std::getenv("STRATA_POLY_BATCH_MINI_TREE"));
    const bool mtm_unset = (std::getenv("STRATA_POLY_BATCH_MINI_TREE_M") == nullptr ||
                            !*std::getenv("STRATA_POLY_BATCH_MINI_TREE_M"));

    for (const MetalHwTopo& u : {ultra_48c_96g, ultra_64c_256g, ultra_80c_512g}) {
        set_hw_topo_override_for_test(&u);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        if (mt_unset) {
            CHECK(strata::poly::metal_batch_mini_tree_mode() == 2);
            CHECK(strata::poly::metal_batch_mini_tree_greedy_enabled());
            CHECK(strata::poly::metal_batch_tree16_max_n_act() == 4);
            // max_win_graphs=96 ONLY when allow_tier_promo (n <= max_n_act) AND mode == 2.
            CHECK(strata::poly::metal_max_win_graphs(true) == 96u);
            CHECK(strata::poly::metal_max_win_graphs(false) == 16u);
        }
        // Atomic rollback under STRATA_POLY_BATCH_MINI_TREE=0 / =1 / explicit =2.
        strata::poly::metal_batch_mini_tree_set_override(0);
        CHECK(strata::poly::metal_max_win_graphs(true) == 16u);
        CHECK(!strata::poly::metal_batch_mini_tree_greedy_enabled());
        strata::poly::metal_batch_mini_tree_set_override(1);
        CHECK(strata::poly::metal_max_win_graphs(true) == 16u);
        CHECK(strata::poly::metal_batch_mini_tree_greedy_enabled());
        strata::poly::metal_batch_mini_tree_set_override(2);
        CHECK(strata::poly::metal_max_win_graphs(true) == 96u);
        CHECK(strata::poly::metal_max_win_graphs(false) == 16u);
        CHECK(!strata::poly::metal_batch_mini_tree_greedy_enabled());
        strata::poly::metal_batch_mini_tree_set_override(-1);

        if (mtm_unset) {
            CHECK(strata::poly::metal_batch_tree16_m() == 0);
            CHECK(strata::poly::metal_batch_tree16_xlane_max_m() == 5);
            // Explicit M override disables xlane waterfill.
            strata::poly::metal_batch_tree16_m_set_override(4);
            CHECK(strata::poly::metal_batch_tree16_xlane_max_m() == 0);
            strata::poly::metal_batch_tree16_m_set_override(-1);
            CHECK(strata::poly::metal_batch_tree16_xlane_max_m() == 5);
        }

        // STRATA_METAL_AUTOTUNE=0 reverts all Route B fields to baseline.
        set_metal_autotune_override_for_test(0);
        CHECK(strata::poly::metal_max_win_graphs(true) == 16u);
        if (mt_unset) {
            CHECK(strata::poly::metal_batch_mini_tree_mode() == 0);
            CHECK(!strata::poly::metal_batch_mini_tree_greedy_enabled());
            CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        }
        if (mtm_unset) {
            CHECK(strata::poly::metal_batch_tree16_xlane_max_m() == 0);
        }

        // STRATA_METAL_FORCE_M3=1 reverts Route B fields to pure-MSL-3 (mode=1, greedy=true, max_win=16).
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(1);
        CHECK(strata::poly::metal_max_win_graphs(true) == 16u);
        if (mt_unset) {
            CHECK(strata::poly::metal_batch_mini_tree_mode() == 1);
            CHECK(strata::poly::metal_batch_mini_tree_greedy_enabled());
            CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        }
        if (mtm_unset) {
            CHECK(strata::poly::metal_batch_tree16_xlane_max_m() == 0);
        }
        set_metal_force_m3_override_for_test(0);
    }

    // Explicit STRATA_METAL_MAX_WIN_GRAPHS override beats AUTOTUNE=0, FORCE_M3=1, mode=0, and allow_tier_promo=false.
    set_hw_topo_override_for_test(&ultra_64c_256g);
    strata::poly::metal_max_win_graphs_set_override_for_test(48);
    set_metal_autotune_override_for_test(0);
    CHECK(strata::poly::metal_max_win_graphs(true) == 48u);
    CHECK(strata::poly::metal_max_win_graphs(false) == 48u);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(1);
    CHECK(strata::poly::metal_max_win_graphs(true) == 48u);
    strata::poly::metal_batch_mini_tree_set_override(0);
    CHECK(strata::poly::metal_max_win_graphs(false) == 48u);
    strata::poly::metal_batch_mini_tree_set_override(-1);
    strata::poly::metal_max_win_graphs_set_override_for_test(0);
    set_metal_force_m3_override_for_test(0);

    // Non-Ultra tiers stay byte-identical to baseline (Pro keeps greedy mini-tree, M4 keeps both off).
    for (const MetalHwTopo& t : non_ultra) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        CHECK(strata::poly::metal_max_win_graphs(true) == 16u);
        if (mt_unset) {
            CHECK(strata::poly::metal_batch_mini_tree_mode() != 2);
            CHECK(strata::poly::metal_batch_tree16_max_n_act() == 6);
        }
        if (mtm_unset) {
            CHECK(strata::poly::metal_batch_tree16_xlane_max_m() == 0);
        }
    }
    if (mt_unset) {
        set_hw_topo_override_for_test(&pro_20c_64g);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 1);
        CHECK(strata::poly::metal_batch_mini_tree_greedy_enabled());
        set_hw_topo_override_for_test(&m4_10c_16g);
        CHECK(strata::poly::metal_batch_mini_tree_mode() == 0);
        CHECK(!strata::poly::metal_batch_mini_tree_greedy_enabled());
    }
}

}  // namespace

void test_apple10_verified_mtl4_default_and_rollback() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            set_metal_mtl4_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const bool env_unset = (parse_optional_bool_env("STRATA_METAL_MTL4") < 0);
    const MetalHwTopo verified_tiers[] = {
        make_topo(true, false, 17, 16,  64),  // Pro lower bound (16c / 64 GiB)
        make_topo(true, false, 17, 20,  64),  // measured M5 Pro (20c / 64 GiB)
        make_topo(true, false, 17, 24,  64),  // Pro upper bound (24c / 64 GiB)
        make_topo(true, false, 17, 48,  96),  // Ultra lower bound (48c / 96 GiB)
        make_topo(true, false, 17, 64, 256),  // measured M5 Ultra (64c / 256 GiB)
    };
    const MetalHwTopo unmeasured_tiers[] = {
        make_topo(true,  false, 17, 15,  64),               // 15c (< 16c Pro floor)
        make_topo(true,  false, 17, 25,  64),               // 25c (> 24c Pro ceiling)
        make_topo_bytes(true, false, 17, 20, 64 * GiB - 1), // 20c (64 GiB - 1 byte)
        make_topo(true,  false, 17, 20,  48),               // 20c / 48 GiB
        make_topo(true,  false, 17, 32,  64),               // Max 32c / 64 GiB
        make_topo(true,  false, 17, 40, 128),               // Max 40c / 128 GiB
        make_topo(true,  false, 17, 10,  16),               // M5 10c / 16 GiB
        make_topo(true,  false, 17,  8,  16),               // M5 8c / 16 GiB
        make_topo(true,  false, 17, 64,  64),               // 64c / 64 GiB (< 96 GiB Ultra floor)
        make_topo(true,  false, 17, 47,  96),               // 47c (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // 48c (96 GiB - 1 byte)
        make_topo(false, false, 16, 10,  16),               // Apple9 M4 10c / 16 GiB
        make_topo(false, false, 15, 10,  24),               // Apple9 M3 10c / 24 GiB
        make_topo(false, false, 16, 40, 128),               // Apple9 40c / 128 GiB
        make_topo(true,  true,  17, 20,  64),               // Apple11 flag with gen 17
        make_topo(true,  true,  18, 20,  64),               // Apple11 Pro gen 18
        make_topo(true,  true,  18, 64, 256),               // Apple11 Ultra gen 18
        make_topo(true,  false, 18, 20,  64),               // apple10 + gen 18
        make_topo(false, false, 17, 20,  64),               // !apple10 + gen 17
        make_topo(true,  false,  0, 20,  64),               // IOKit fallback gen 0
    };

    for (const MetalHwTopo& t : verified_tiers) {
        CHECK(metal_mtl4_tier_eligible(t));
        set_hw_topo_override_for_test(&t);
        if (env_unset) {
            set_metal_mtl4_override_for_test(-1);
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(0);
            CHECK(metal_mtl4_enabled());
            set_metal_autotune_override_for_test(0);
            CHECK(!metal_mtl4_enabled());
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(1);
            CHECK(!metal_mtl4_enabled());
        }
        // Rollback #1: STRATA_METAL_MTL4=0 disables even with autotune=1.
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_mtl4_override_for_test(0);
        CHECK(!metal_mtl4_enabled());
        // Explicit STRATA_METAL_MTL4=1 overrides STRATA_METAL_AUTOTUNE=0 on verified tiers.
        set_metal_autotune_override_for_test(0);
        set_metal_force_m3_override_for_test(0);
        set_metal_mtl4_override_for_test(1);
        CHECK(metal_mtl4_enabled());
        // Rollback #3: STRATA_METAL_FORCE_M3=1 hard-blocks even explicit STRATA_METAL_MTL4=1.
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(1);
        set_metal_mtl4_override_for_test(1);
        CHECK(!metal_mtl4_enabled());
    }

    // Zero extrapolation on all unmeasured tiers (both default and explicit =1).
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    for (const MetalHwTopo& t : unmeasured_tiers) {
        CHECK(!metal_mtl4_tier_eligible(t));
        set_hw_topo_override_for_test(&t);
        set_metal_mtl4_override_for_test(-1);
        CHECK(!metal_mtl4_enabled());
        set_metal_mtl4_override_for_test(1);
        CHECK(!metal_mtl4_enabled());
    }

    set_metal_mtl4_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_ultra_gdn_lazy_commit_policy() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    struct Guard {
        bool prev_opt;
        ~Guard() {
            strata::poly::metal_gdn_lazy_commit_set_override(-1);
            strata::poly::metal_gdn_ro_seqs_p8_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
            strata::gpu::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),  // exact lower bound (48c / 96 GiB)
        make_topo(true, false, 17, 64,  96),
        make_topo(true, false, 17, 64, 256),  // measured Apple10 Ultra 64c / 256 GiB
        make_topo(true, false, 17, 80, 512),
    };
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(true,  false, 17, 47,  96),               // 47c (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // 48c (96 GiB - 1 byte)
        make_topo(true,  false, 17, 48,  64),               // 48c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 32,  64),               // 32c 64 GiB (apple10-base-64g+)
        make_topo(true,  false, 17, 20,  64),               // 20c 64 GiB (apple10-64g+)
        make_topo(true,  false, 17, 20,  96),               // 20c 96 GiB (apple10-64g+)
        make_topo(true,  false, 17,  8,  16),               // 8c 16 GiB (apple10-m5-16g)
        make_topo(true,  false, 17, 10,  24),               // 10c 24 GiB (apple10-stream-base)
        make_topo(false, false, 16, 10,  16),               // 10c 16 GiB (apple9-m4-16g)
        make_topo(false, false, 15, 10,  24),               // 10c 24 GiB (apple9-m3-24g)
        make_topo(false, false, 14, 30,  64),               // M2 Max 30c 64 GiB (m3-broad-highram)
        make_topo(false, false, 16, 40, 128),               // M4 Max 40c 128 GiB (m3-broad-highram)
        make_topo(true,  true,  18, 64, 256),               // Apple11 gen 18 64c 256 GiB
        make_topo(true,  false, 18, 64, 256),               // gen 18 without is_apple11
        make_topo(true,  true,  17, 64, 256),               // is_apple11 flag on gen 17
        make_topo(false, false, 13,  8,  16),               // Apple7
        make_topo(false, false,  0, 64, 256),               // baseline / unknown gen 0
    };

    const bool p8_env_unset = (parse_optional_bool_env("STRATA_METAL_GDN_RO_SEQS_P8") < 0);

    // 1. Positive tier & atomic rollback matrix: strictly apple10-ultra-96g+ with autotune=1, !force_m3,
    //    optimize=true, and metal_gdn_ro_seqs_p8_enabled().
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                CHECK(metal_tier_defaults(t, true, broad, muse).gdn_lazy_commit);
                CHECK(!metal_tier_defaults(t, false, broad, muse).gdn_lazy_commit);
            }
        }
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        strata::gpu::metal::set_optimize(true);
        strata::poly::metal_gdn_lazy_commit_set_override(-1);
        strata::poly::metal_gdn_ro_seqs_p8_set_override(-1);
        if (p8_env_unset) {
            CHECK(strata::poly::metal_gdn_lazy_commit_enabled());
        }
        // Explicit p8=1 enables cleanly regardless of ambient env.
        strata::poly::metal_gdn_ro_seqs_p8_set_override(1);
        CHECK(strata::poly::metal_gdn_lazy_commit_enabled());
        // Atomic rollback 1: STRATA_METAL_GDN_RO_SEQS_P8=0 disables cleanly.
        strata::poly::metal_gdn_ro_seqs_p8_set_override(0);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        strata::poly::metal_gdn_ro_seqs_p8_set_override(1);
        // Atomic rollback 2: STRATA_METAL_FORCE_M3=1 disables cleanly.
        set_metal_force_m3_override_for_test(1);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        set_metal_force_m3_override_for_test(0);
        // Atomic rollback 3: STRATA_METAL_AUTOTUNE=0 disables cleanly.
        set_metal_autotune_override_for_test(0);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        set_metal_autotune_override_for_test(1);
        // gpu::metal::optimize()==false fails closed.
        strata::gpu::metal::set_optimize(false);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        strata::gpu::metal::set_optimize(true);
        // Test override(0) disables cleanly.
        strata::poly::metal_gdn_lazy_commit_set_override(0);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        strata::poly::metal_gdn_lazy_commit_set_override(-1);
    }

    // 2. Negative tier matrix: zero extrapolation on ALL non-Ultra / unmeasured tiers.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    strata::gpu::metal::set_optimize(true);
    strata::poly::metal_gdn_lazy_commit_set_override(-1);
    strata::poly::metal_gdn_ro_seqs_p8_set_override(-1);
    for (const MetalHwTopo& t : non_ultra_tiers) {
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    CHECK(!metal_tier_defaults(t, at, broad, muse).gdn_lazy_commit);
                }
            }
        }
        set_hw_topo_override_for_test(&t);
        strata::poly::metal_gdn_ro_seqs_p8_set_override(-1);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        // Even with STRATA_METAL_GDN_RO_SEQS_P8 forced ON, non-Ultra tiers keep gdn_lazy_commit OFF.
        strata::poly::metal_gdn_ro_seqs_p8_set_override(1);
        CHECK(!strata::poly::metal_gdn_lazy_commit_enabled());
        strata::poly::metal_gdn_ro_seqs_p8_set_override(-1);
    }

    strata::poly::metal_gdn_lazy_commit_set_override(-1);
    strata::poly::metal_gdn_ro_seqs_p8_set_override(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_df2_head_slice_2seg_whitelist() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    struct Guard {
        bool prev_opt;
        ~Guard() {
            df2_head_slice_2seg_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
            strata::gpu::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    const MetalHwTopo ultra_tiers[] = {
        make_topo(true, false, 17, 48,  96),  // apple10-ultra-96g+ lower bound
        make_topo(true, false, 17, 64, 256),  // apple10-ultra-96g+ 64c / 256 GiB
        make_topo(true, false, 17, 80, 512),  // apple10-ultra-96g+ 80c / 512 GiB
    };
    const MetalHwTopo non_ultra_tiers[] = {
        make_topo(true,  false, 17, 20,  64),                // apple10-64g+
        make_topo(true,  false, 17, 24, 128),                // apple10-64g+ 24c
        make_topo(true,  false, 17, 40, 128),                // apple10-base-64g+ (< 48c)
        make_topo(true,  false, 17, 47, 256),                // 47c (< 48c Ultra floor)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1),  // 48c (96 GiB - 1 B)
        make_topo(true,  false, 17,  8,  16),                // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),                // apple10-stream-base
        make_topo(false, false, 16, 10,  16),                // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),                // apple9-m3-24g
        make_topo(false, false, 16, 40, 128),                // apple9 40c 128g
        make_topo(true,  true,  18, 10,  24),                // apple11-m6-24g
        make_topo(true,  true,  18, 64, 256),                // apple11 64c 256g
        make_topo(true,  false, 18, 64, 256),                // gen 18 excluded
        make_topo(false, false, 17, 64, 256),                // !is_apple10 excluded
    };

    // Pure MetalTierDefaults matrix
    for (const MetalHwTopo& t : ultra_tiers) {
        CHECK(metal_tier_defaults(t, true, false, false).df2_head_slice_2seg);
        CHECK(metal_tier_defaults(t, true, true,  false).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, true, false, true).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, true, true,  true).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, false, false, false).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, false, true,  false).df2_head_slice_2seg);
    }
    for (const MetalHwTopo& t : non_ultra_tiers) {
        CHECK(!metal_tier_defaults(t, true, false, false).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, true, true,  false).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, true, false, true).df2_head_slice_2seg);
        CHECK(!metal_tier_defaults(t, false, false, false).df2_head_slice_2seg);
    }

    // Live runtime policy & atomic rollback paths
    set_metal_m3_broad_opt_override_for_test(0);
    df2_head_slice_2seg_set_override(-1);
    for (const MetalHwTopo& t : ultra_tiers) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        strata::gpu::metal::set_optimize(true);
        CHECK(df2_head_slice_2seg_flag_on());
        CHECK(df2_head_slice_2seg_enabled());

        // Atomic rollback #1: STRATA_METAL_AUTOTUNE=0
        set_metal_autotune_override_for_test(0);
        CHECK(!df2_head_slice_2seg_flag_on());
        CHECK(!df2_head_slice_2seg_enabled());
        set_metal_autotune_override_for_test(1);

        // Atomic rollback #2: STRATA_METAL_FORCE_M3=1
        set_metal_force_m3_override_for_test(1);
        CHECK(!df2_head_slice_2seg_flag_on());
        CHECK(!df2_head_slice_2seg_enabled());
        set_metal_force_m3_override_for_test(0);

        // Atomic rollback #3: --no-metal-optimize
        strata::gpu::metal::set_optimize(false);
        CHECK(df2_head_slice_2seg_flag_on());
        CHECK(!df2_head_slice_2seg_enabled());
        strata::gpu::metal::set_optimize(true);

        // Muse exclusion even on Ultra
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(!df2_head_slice_2seg_flag_on());
        CHECK(!df2_head_slice_2seg_enabled());
        set_metal_muse_glimmer_override_for_test(0);

        // C++ test override (0 forces off on Ultra; 1 forces on when optimize=true)
        df2_head_slice_2seg_set_override(0);
        CHECK(!df2_head_slice_2seg_flag_on());
        CHECK(!df2_head_slice_2seg_enabled());
        df2_head_slice_2seg_set_override(1);
        CHECK(df2_head_slice_2seg_flag_on());
        CHECK(df2_head_slice_2seg_enabled());
        strata::gpu::metal::set_optimize(false);
        CHECK(!df2_head_slice_2seg_enabled());
        strata::gpu::metal::set_optimize(true);
        df2_head_slice_2seg_set_override(-1);
    }

    for (const MetalHwTopo& t : non_ultra_tiers) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        strata::gpu::metal::set_optimize(true);
        df2_head_slice_2seg_set_override(-1);
        CHECK(!df2_head_slice_2seg_flag_on());
        CHECK(!df2_head_slice_2seg_enabled());
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_df2_screen_slice_whitelist() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    struct Guard {
        bool prev_opt;
        ~Guard() {
            df2_screen_slice_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
            strata::gpu::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    const MetalHwTopo pro_tiers[] = {
        make_topo(true, false, 17, 16,  64),  // apple10-64g+ lower bound
        make_topo(true, false, 17, 20,  64),  // apple10-64g+ 20c / 64 GiB
        make_topo(true, false, 17, 24,  64),  // apple10-64g+ 24c / 64 GiB
        make_topo(true, false, 17, 24, 128),  // apple10-64g+ 24c / 128 GiB
    };
    const MetalHwTopo non_pro_tiers[] = {
        make_topo(true,  false, 17, 48,  96),                // apple10-ultra-96g+ lower bound
        make_topo(true,  false, 17, 64, 256),                // apple10-ultra-96g+ 64c / 256 GiB
        make_topo(true,  false, 17, 80, 512),                // apple10-ultra-96g+ 80c / 512 GiB
        make_topo(true,  false, 17, 25,  64),                // apple10-base-64g+ (> 24c)
        make_topo(true,  false, 17, 40, 128),                // apple10-base-64g+ 40c
        make_topo(true,  false, 17, 15,  64),                // < 16c excluded
        make_topo_bytes(true, false, 17, 20, 64 * GiB - 1),  // 20c (64 GiB - 1 B)
        make_topo(true,  false, 17, 20,  48),                // 48 GiB Apple10 excluded
        make_topo(true,  false, 17, 16,  36),                // apple10-stream-base 36 GiB
        make_topo(true,  false, 17, 10,  24),                // <= 24 GiB Apple10
        make_topo(true,  false, 17,  8,  16),                // apple10-m5-16g
        make_topo(false, false, 16, 10,  16),                // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),                // apple9-m3-24g
        make_topo(false, false, 16, 20,  64),                // apple9 20c 64g
        make_topo(false, false, 16, 40, 128),                // apple9 40c 128g
        make_topo(false, false, 14, 20,  64),                // apple8 20c 64g
        make_topo(true,  true,  18, 20,  64),                // apple11 20c 64g
        make_topo(true,  true,  18, 64, 256),                // apple11 64c 256g
        make_topo(true,  false, 18, 20,  64),                // gen 18 excluded
        make_topo(false, false, 17, 20,  64),                // !is_apple10 excluded
    };

    // Pure MetalTierDefaults matrix
    for (const MetalHwTopo& t : pro_tiers) {
        CHECK(metal_tier_defaults(t, true, false, false).df2_screen_slice);
        CHECK(metal_tier_defaults(t, true, true,  false).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, true, false, true).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, true, true,  true).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, false, false, false).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, false, true,  false).df2_screen_slice);
    }
    for (const MetalHwTopo& t : non_pro_tiers) {
        CHECK(!metal_tier_defaults(t, true, false, false).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, true, true,  false).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, true, false, true).df2_screen_slice);
        CHECK(!metal_tier_defaults(t, false, false, false).df2_screen_slice);
    }

    // Live runtime policy, atomic rollback paths, and test override (-1 / 0 / 1)
    set_metal_m3_broad_opt_override_for_test(0);
    df2_screen_slice_set_override(-1);
    for (const MetalHwTopo& t : pro_tiers) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        strata::gpu::metal::set_optimize(true);
        CHECK(df2_screen_slice_flag_on());
        CHECK(df2_screen_slice_enabled());

        // Atomic rollback #1: STRATA_METAL_AUTOTUNE=0
        set_metal_autotune_override_for_test(0);
        CHECK(!df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
        set_metal_autotune_override_for_test(1);

        // Atomic rollback #2: STRATA_METAL_FORCE_M3=1
        set_metal_force_m3_override_for_test(1);
        CHECK(!df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
        set_metal_force_m3_override_for_test(0);

        // Atomic rollback #3: --no-metal-optimize
        strata::gpu::metal::set_optimize(false);
        CHECK(df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
        strata::gpu::metal::set_optimize(true);

        // Muse exclusion even on Apple10 Pro 64G
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(!df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
        set_metal_muse_glimmer_override_for_test(0);

        // C++ test override (0 forces off on Pro; 1 forces on unless !optimize or FORCE_M3=1)
        df2_screen_slice_set_override(0);
        CHECK(!df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
        df2_screen_slice_set_override(1);
        CHECK(df2_screen_slice_flag_on());
        CHECK(df2_screen_slice_enabled());
        strata::gpu::metal::set_optimize(false);
        CHECK(!df2_screen_slice_enabled());
        strata::gpu::metal::set_optimize(true);
        set_metal_force_m3_override_for_test(1);
        CHECK(!df2_screen_slice_enabled());
        set_metal_force_m3_override_for_test(0);
        df2_screen_slice_set_override(-1);
    }

    for (const MetalHwTopo& t : non_pro_tiers) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        strata::gpu::metal::set_optimize(true);
        df2_screen_slice_set_override(-1);
        CHECK(!df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
    }

    // Override 1 enables on non-Pro tier when optimize=true && !FORCE_M3, and -1 restores OFF.
    {
        const MetalHwTopo ultra = make_topo(true, false, 17, 64, 256);
        set_hw_topo_override_for_test(&ultra);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        strata::gpu::metal::set_optimize(true);
        df2_screen_slice_set_override(1);
        CHECK(df2_screen_slice_flag_on());
        CHECK(df2_screen_slice_enabled());
        df2_screen_slice_set_override(-1);
        CHECK(!df2_screen_slice_flag_on());
        CHECK(!df2_screen_slice_enabled());
    }

    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_orthogonal_ram_band_memory_and_compute_layers() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    // 1. Chip-agnostic classify_metal_ram_band() boundary matrix (aligned with metal_aimd_is_24gb_band (18, 28] GiB).
    CHECK(classify_metal_ram_band(0) == MetalRamBand::kUnknown);
    CHECK(classify_metal_ram_band(1) == MetalRamBand::kBand16G);
    CHECK(classify_metal_ram_band(16 * GiB) == MetalRamBand::kBand16G);
    CHECK(classify_metal_ram_band(18 * GiB) == MetalRamBand::kBand16G);
    CHECK(classify_metal_ram_band(18 * GiB + 1) == MetalRamBand::kBand24G);
    CHECK(classify_metal_ram_band(24 * GiB) == MetalRamBand::kBand24G);
    CHECK(classify_metal_ram_band(28 * GiB) == MetalRamBand::kBand24G);
    CHECK(classify_metal_ram_band(28 * GiB + 1) == MetalRamBand::kBand32G);
    CHECK(classify_metal_ram_band(32 * GiB) == MetalRamBand::kBand32G);
    CHECK(classify_metal_ram_band(36 * GiB) == MetalRamBand::kBand32G);
    CHECK(classify_metal_ram_band(48 * GiB) == MetalRamBand::kBand32G);
    CHECK(classify_metal_ram_band(64 * GiB - 1) == MetalRamBand::kBand32G);
    CHECK(classify_metal_ram_band(64 * GiB) == MetalRamBand::kBand64G);
    CHECK(classify_metal_ram_band(96 * GiB - 1) == MetalRamBand::kBand64G);
    CHECK(classify_metal_ram_band(96 * GiB) == MetalRamBand::kBand96GPlus);
    CHECK(classify_metal_ram_band(192 * GiB) == MetalRamBand::kBand96GPlus);
    CHECK(classify_metal_ram_band(256 * GiB) == MetalRamBand::kBand96GPlus);

    // 2. Strict whitelist predicates: is_verified_metal_16g_memory_tier & is_verified_metal_24g_memory_tier.
    const MetalHwTopo m4_16g  = make_topo(false, false, 16, 10, 16);
    const MetalHwTopo m5_16g  = make_topo(true,  false, 17,  8, 16);
    const MetalHwTopo m3_24g  = make_topo(false, false, 15, 10, 24);
    const MetalHwTopo m3_8c24 = make_topo(false, false, 15,  8, 24);
    const MetalHwTopo m3_16g  = make_topo(false, false, 15, 10, 16);
    const MetalHwTopo m5_64g  = make_topo(true,  false, 17, 20, 64);

    CHECK(is_verified_metal_16g_memory_tier(m4_16g));
    CHECK(is_verified_metal_16g_memory_tier(m4_16g, 18 * GiB));
    CHECK(!is_verified_metal_16g_memory_tier(m4_16g, 18 * GiB + 1));
    CHECK(!is_verified_metal_16g_memory_tier(m4_16g, 0));
    CHECK(is_verified_metal_16g_memory_tier(m5_16g));
    CHECK(is_verified_metal_16g_memory_tier(m5_16g, 18 * GiB));
    CHECK(!is_verified_metal_16g_memory_tier(m5_16g, 24 * GiB));
    CHECK(!is_verified_metal_24g_memory_tier(m4_16g));
    CHECK(!is_verified_metal_24g_memory_tier(m5_16g));

    CHECK(is_verified_metal_24g_memory_tier(m3_24g));
    CHECK(is_verified_metal_24g_memory_tier(m3_8c24));
    CHECK(is_verified_metal_24g_memory_tier(m3_16g, 24 * GiB));
    CHECK(is_verified_metal_24g_memory_tier(m3_24g, 18 * GiB + 1));
    CHECK(!is_verified_metal_24g_memory_tier(m3_24g, 18 * GiB));
    CHECK(!is_verified_metal_24g_memory_tier(m3_24g, 24 * GiB + 1));
    CHECK(!is_verified_metal_24g_memory_tier(m3_16g));
    CHECK(!is_verified_metal_16g_memory_tier(m3_24g));
    CHECK(!is_verified_metal_16g_memory_tier(m5_64g));
    CHECK(!is_verified_metal_24g_memory_tier(m5_64g));

    // 3. Unmeasured 24 GB SKUs MUST remain strictly baseline (zero extrapolation for 24G closed-loop memory layer).
    const MetalHwTopo unmeasured_24g[] = {
        make_topo(false, false, 16, 10, 24),  // M4 24GB
        make_topo(false, false, 16, 16, 24),  // M4 Pro 16c 24GB
        make_topo(false, false, 16, 20, 24),  // M4 Pro 20c 24GB
        make_topo(true,  false, 17, 10, 24),  // M5 10c 24GB
        make_topo(true,  false, 17,  8, 24),  // M5 8c 24GB
        make_topo(false, false, 15, 14, 24),  // M3 Pro 14c 24GB
        make_topo(false, false, 15, 18, 24),  // M3 Pro 18c 24GB
        make_topo(false, false, 14, 10, 24),  // M2 24GB
        make_topo(true,  true,  18, 12, 24),  // Apple11 24GB
    };
    for (const MetalHwTopo& t : unmeasured_24g) {
        CHECK(classify_metal_ram_band(t.host_ram_bytes) == MetalRamBand::kBand24G);
        CHECK(!is_verified_metal_16g_memory_tier(t));
        CHECK(!is_verified_metal_24g_memory_tier(t));
        for (bool muse : {false, true}) {
            const MetalTierDefaults d = metal_tier_defaults(t, /*autotune=*/true, /*m3_broad_opt=*/false, muse);
            CHECK(!d.aimd_uma);
            CHECK(!d.disk_kv_direct_mount);
            CHECK(!d.auto_ple_direct);
            CHECK(!d.ple_global_prefetch);
            CHECK(!d.fast_load_auto);
            CHECK(!d.grow_fast_load);
            CHECK(!d.hk_flat_prefill);
            CHECK(!d.mmq_sized_alloc);
            CHECK(!d.bco_warm_resume);
            CHECK(!d.end_read_stage_free);
            CHECK(!d.end_read_unclamp);
            CHECK(d.partial_auto_window == 0);
            CHECK(d.moe_agg_window == 0);
            CHECK(!d.m3_ops_opt);
            CHECK(!d.df2_q4_mma32_r16);
            CHECK(!d.lowbit_mma256);
            CHECK(!d.iq3_mma);
        }
    }

    // 4. Verified apple9-m3-24g: full orthogonal 24G memory layer + Apple9 M3 compute layer + atomic rollback.
    for (const MetalHwTopo& t : {m3_8c24, m3_24g}) {
        CHECK(std::strcmp(metal_tier_profile_name(t, true), "apple9-m3-24g") == 0);
        CHECK(std::strcmp(metal_tier_profile_name(t, false), "off") == 0);
        for (bool muse : {false, true}) {
            const MetalTierDefaults d = metal_tier_defaults(t, true, false, muse);
            // 24G memory layer
            CHECK(d.aimd_uma);
            CHECK(d.disk_kv_direct_mount);
            CHECK(d.auto_ple_direct);
            CHECK(d.ple_global_prefetch);
            CHECK(d.fast_load_auto);
            CHECK(d.grow_fast_load);
            CHECK(d.hk_flat_prefill);
            CHECK(d.mmq_sized_alloc);
            CHECK(d.end_read_stage_free);
            CHECK(d.end_read_unclamp);
            CHECK(d.bco_warm_resume);
            CHECK(d.partial_auto_window == 3);
            CHECK(d.moe_agg_window == 12288);
            // Apple9 M3 compute layer
            CHECK(d.batch_df2_max_rows == 6);
            CHECK(d.gdn_wy_m3);
            CHECK(d.qsa_score_v3);
            CHECK(d.qsa_score_v4);
            CHECK(d.qsa_score_v3_stream);
            CHECK(d.qsa_score_m3_u16);
            CHECK(d.m3_ops_opt);
            CHECK(d.df2_q4_mma32_r16);
            CHECK(d.lowbit_mma256);
            CHECK(d.iq3_mma);
            // Non-M3 / 16G-only fields stay false
            CHECK(!d.bell_card_rows);
            CHECK(!d.bco_multi_wave);
            CHECK(!d.metal_agg_bco);
            CHECK(!d.bco_cold_prefix_split);
            CHECK(!d.m3_bf16_f16);
            CHECK(!d.prefill_gr_f16);
            CHECK(!d.pool_uncached_512);

            // STRATA_METAL_AUTOTUNE=0 atomic rollback to all-zero baseline
            const MetalTierDefaults off = metal_tier_defaults(t, false, false, muse);
            CHECK(!off.aimd_uma && !off.disk_kv_direct_mount && !off.auto_ple_direct && !off.ple_global_prefetch);
            CHECK(!off.fast_load_auto && !off.grow_fast_load && !off.hk_flat_prefill && !off.mmq_sized_alloc);
            CHECK(!off.end_read_stage_free && !off.end_read_unclamp && !off.bco_warm_resume);
            CHECK(off.partial_auto_window == 0 && off.moe_agg_window == 0 && off.batch_df2_max_rows == 0);
            CHECK(!off.gdn_wy_m3 && !off.qsa_score_v3 && !off.qsa_score_v4 && !off.qsa_score_v3_stream);
            CHECK(!off.qsa_score_m3_u16 && !off.m3_ops_opt && !off.df2_q4_mma32_r16 && !off.lowbit_mma256 &&
                  !off.iq3_mma && !off.skip_unused_mmq && !off.end_read_swap_reclaim);
        }
    }

    // 5. Verified apple9-m4-16g, apple10-m5-16g, and apple10-64g+ remain byte-identical after orthogonal split.
    CHECK(std::strcmp(metal_tier_profile_name(m4_16g, true), "apple9-m4-16g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m5_16g, true), "apple10-m5-16g") == 0);
    CHECK(std::strcmp(metal_tier_profile_name(m5_64g, true), "apple10-64g+") == 0);

    for (bool muse : {false, true}) {
        const MetalTierDefaults dm4 = metal_tier_defaults(m4_16g, true, false, muse);
        CHECK(dm4.fast_load_auto && dm4.bell_card_rows && dm4.mmq_sized_alloc && dm4.partial_auto_window == 3);
        CHECK(dm4.bco_warm_resume && dm4.grow_fast_load && dm4.hk_flat_prefill && dm4.bco_multi_wave);
        CHECK(dm4.metal_agg_bco && dm4.bco_cold_prefix_split == !muse && dm4.aimd_uma && dm4.disk_kv_direct_mount);
        CHECK(dm4.batch_df2_max_rows == 6 && dm4.m3_bf16_f16 && dm4.gdn_wy_m3 && dm4.prefill_gr_f16);
        CHECK(dm4.qsa_score_v3 && dm4.qsa_score_v4 && dm4.qsa_score_v3_stream && dm4.qsa_score_m3_u16);
        CHECK(!dm4.pool_uncached_512 && !dm4.auto_ple_direct && !dm4.ple_global_prefetch && !dm4.m3_ops_opt &&
              !dm4.df2_q4_mma32_r16 && !dm4.lowbit_mma256 && !dm4.iq3_mma);
        CHECK(!dm4.end_read_stage_free && !dm4.end_read_unclamp && dm4.moe_agg_window == 0);

        const MetalTierDefaults dm5 = metal_tier_defaults(m5_16g, true, false, muse);
        CHECK(dm5.fast_load_auto && dm5.bell_card_rows && dm5.mmq_sized_alloc && dm5.partial_auto_window == 3);
        CHECK(dm5.bco_warm_resume && dm5.grow_fast_load && dm5.hk_flat_prefill && dm5.bco_multi_wave);
        CHECK(dm5.metal_agg_bco && dm5.bco_cold_prefix_split == !muse && dm5.aimd_uma && dm5.disk_kv_direct_mount);
        CHECK(dm5.pool_uncached_512 == !muse);
        CHECK(dm5.prefill_a10 && dm5.dense_a10 && dm5.gdn_a10_mode == 2);
        CHECK(!dm5.prefill_gr_f16 && !dm5.gdn_wy_m3 && !dm5.m3_ops_opt && !dm5.df2_q4_mma32_r16 &&
              !dm5.lowbit_mma256 && !dm5.iq3_mma && dm5.batch_df2_max_rows == 0);
        CHECK(!dm5.auto_ple_direct && !dm5.ple_global_prefetch && dm5.moe_agg_window == 0);

        const MetalTierDefaults d64 = metal_tier_defaults(m5_64g, true, false, muse);
        CHECK(d64.fast_load_auto && d64.grow_fast_load && d64.full_graph && d64.dense_a10_b64 && d64.dense_a10_widem);
        CHECK(d64.metal_kv_cow && d64.qsa_a10_dense_nvfp4 && d64.planar_moe_n16 && d64.gdn_conv_adjoint_fused);
        CHECK(d64.prefill_a10 == !muse && d64.draft_screen == !muse && d64.df2_screen_slice == !muse);
        CHECK(!d64.aimd_uma && !d64.disk_kv_direct_mount && !d64.auto_ple_direct && !d64.ple_global_prefetch &&
              !d64.df2_q4_mma32_r16 && !d64.lowbit_mma256 && d64.iq3_mma);
    }
}

void test_df2_q4_mma32_r16_whitelist() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    // 1. Positive whitelist: strictly apple9-m3-24g (gen=15, !a10, !a11, 8..10c, (18, 24] GiB).
    const MetalHwTopo m3_24g_cases[] = {
        make_topo(false, false, 15,  8, 18 * GiB + 1),
        make_topo(false, false, 15,  8, 24 * GiB),
        make_topo(false, false, 15, 10, 24 * GiB),
    };
    for (const MetalHwTopo& t : m3_24g_cases) {
        CHECK(is_apple9_m3_24g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                CHECK(d_on.df2_q4_mma32_r16);
                if (!broad) {
                    CHECK(format_metal_tier_precision_flags(d_on) ==
                          "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16");
                }
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.df2_q4_mma32_r16);
            }
        }
        // Dispatch policy on apple9-m3-24g: ON for ncols in [9,16], n_in % 256 == 0, all_mult8
        for (int ncols : {9, 12, 15, 16}) {
            CHECK(df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, ncols, 6656, true));
            CHECK(df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, ncols, 256, true));
        }
        // Atomic rollback switches: AUTOTUNE=0, DF2_MMA=0, DF2_Q4_FAST=0, optimize=false
        CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, false, true, true, 16, 6656, true));
        CHECK(!df2_gemm_q4_r16_enabled_for(t,  0, true,  true, true, 16, 6656, true));
        CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, true,  true, false, 16, 6656, true));
        CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, true,  false, true, 16, 6656, true));
        // Shape guards: ncols outside [9,16], n_in < 256 or not % 256, !all_mult8
        for (int bad_c : {1, 4, 8, 17, 32}) {
            CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, bad_c, 6656, true));
        }
        for (int bad_k : {0, 64, 128, 320, 384}) {
            CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, 16, bad_k, true));
        }
        CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, 16, 6656, false));
    }

    // 2. Strict zero-extrapolation negative matrix across all non-whitelisted Apple Silicon SKUs.
    const MetalHwTopo neg_cases[] = {
        make_topo(false, false, 15,  8, 16 * GiB),        // M3 8c 16G
        make_topo(false, false, 15, 10, 16 * GiB),        // M3 10c 16G
        make_topo(false, false, 15, 10, 18 * GiB),        // M3 10c 18G boundary
        make_topo(false, false, 15,  7, 24 * GiB),        // M3 7c 24G
        make_topo(false, false, 15, 11, 24 * GiB),        // M3 11c 24G
        make_topo(false, false, 15, 10, 24 * GiB + 1),    // M3 >24G
        make_topo(false, false, 15, 14, 24 * GiB),        // M3 Pro 14c 24G
        make_topo(false, false, 15, 18, 36 * GiB),        // M3 Pro 18c 36G
        make_topo(false, false, 15, 40, 64 * GiB),        // M3 Max 40c 64G
        make_topo(false, false, 16,  8, 16 * GiB),        // M4 8c 16G
        make_topo(false, false, 16, 10, 16 * GiB),        // M4 10c 16G
        make_topo(false, false, 16, 10, 24 * GiB),        // M4 10c 24G
        make_topo(false, false, 16, 20, 48 * GiB),        // M4 Pro 20c 48G
        make_topo(true,  false, 17,  8, 16 * GiB),        // M5 8c 16G
        make_topo(true,  false, 17, 10, 24 * GiB),        // M5 10c 24G
        make_topo(true,  false, 17, 20, 64 * GiB),        // M5 Pro 20c 64G
        make_topo(true,  false, 17, 64, 256 * GiB),       // M5 Ultra 64c 256G
        make_topo(false, false, 13,  8, 16 * GiB),        // M1 8c 16G
        make_topo(false, false, 14, 10, 24 * GiB),        // M2 10c 24G
        make_topo(false, true,  15, 10, 24 * GiB),        // Apple11 gen=15
        make_topo(true,  false, 15, 10, 24 * GiB),        // mismatched is_apple10
        make_topo(true,  true,  18, 64, 256 * GiB),       // Apple11 64c 256G
    };
    for (const MetalHwTopo& t : neg_cases) {
        CHECK(!is_apple9_m3_24g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    CHECK(!metal_tier_defaults(t, at, broad, muse).df2_q4_mma32_r16);
                }
            }
            // Default env (-1) stays OFF (byte-identical to origin/main)
            CHECK(!df2_gemm_q4_r16_enabled_for(t, -1, at, true, true, 16, 6656, true));
            CHECK(!df2_gemm_q4_r16_enabled_for(t,  0, at, true, true, 16, 6656, true));
            // Explicit STRATA_METAL_DF2_MMA=1 allows opt-in testing on any Apple GPU (still respecting fast/opt/shape)
            CHECK(df2_gemm_q4_r16_enabled_for(t, 1, at, true, true, 16, 6656, true));
            CHECK(!df2_gemm_q4_r16_enabled_for(t, 1, at, true, false, 16, 6656, true));
            CHECK(!df2_gemm_q4_r16_enabled_for(t, 1, at, false, true, 16, 6656, true));
        }
    }
}

void test_apple9_m3_24g_lowbit_mma256_whitelist() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };
    const int lowbit_types[] = {10, 11, 16, 17, 19, 22, 29};
    const bool prev_opt = strata::gpu::metal::optimize();
    const bool env_unset = (std::getenv("STRATA_METAL_M3_OPS_OPT") == nullptr);
    const bool iq3_env_unset = (parse_optional_bool_env("STRATA_METAL_IQ3_MMA") < 0);
    set_iq3_mma_for_test(-1);

    // 1. Positive whitelist: apple9-m3-24g (8c/10c 24 GiB) -> lowbit_mma256=true by default;
    //    AUTOTUNE=0, M3_OPS_OPT=0, and optimize=false atomically roll back to false / NT=0.
    for (const MetalHwTopo& t : {make_topo(false, false, 15, 8, 24),
                                 make_topo(false, false, 15, 10, 24)}) {
        CHECK(is_apple9_m3_24g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                CHECK(metal_tier_defaults(t, true, broad, muse).lowbit_mma256);
                CHECK(!metal_tier_defaults(t, false, broad, muse).lowbit_mma256);
            }
        }
        set_hw_topo_override_for_test(&t);
        strata::gpu::metal::set_optimize(true);
        set_metal_autotune_override_for_test(1);
        set_metal_m3_ops_opt_for_test(-1);
        set_iq3_mma_for_test(-1);

        if (env_unset) {
            CHECK(metal_lowbit_mma256_enabled());
            for (int tp : lowbit_types) {
                for (int r : {2, 3, 4, 7, 8}) {
                    CHECK(metal_mma256_nt_for_test(tp, r, 19968u, 6656) == 2);
                    CHECK(metal_mma256_nt_for_test(tp, r, 6656u, 6656) == 2);
                    CHECK(metal_mma256_nt_for_test(tp, r, 4096u, 512) == 2);
                    CHECK(metal_mma256_nt_for_test(tp, r, 2048u, 512) == 2);
                    CHECK(metal_mma256_nt_for_test(tp, r, 512u, 512) == 1);
                    CHECK(metal_mma256_nt_for_test(tp, r, 300u, 512) == 1);
                    CHECK(metal_mma256_nt_for_test(tp, r, 260u, 512) == 1);
                    CHECK(metal_mma256_nt_for_test(tp, r, 256u, 256) == 1);
                    CHECK(metal_mma256_nt_for_test(tp, r, 128u, 512) == 0);
                    CHECK(metal_mma256_nt_for_test(tp, r, 4096u, 128) == 0);
                }
                CHECK(metal_mma256_nt_for_test(tp, 1, 19968u, 6656) == 0);
                CHECK(metal_mma256_nt_for_test(tp, 9, 19968u, 6656) == 0);
            }
            // IQ3_XXS(18) / IQ3_S(21) follow the independent STRATA_METAL_IQ3_MMA gate (#1855):
            // default ON on apple9-m3-24g alongside lowbit_mma256.
            if (iq3_env_unset) {
                CHECK(metal_mma256_nt_for_test(18, 4, 4096u, 2048) == 2);
                CHECK(metal_mma256_nt_for_test(21, 4, 4096u, 2048) == 2);
            }
        }

        // Proving lowbit_mma256 / M3_OPS_OPT never touches IQ3 when IQ3 MMA is disabled.
        set_iq3_mma_for_test(0);
        if (env_unset) {
            CHECK(metal_lowbit_mma256_enabled());
            CHECK(metal_mma256_nt_for_test(18, 4, 4096u, 2048) == 0);
            CHECK(metal_mma256_nt_for_test(21, 4, 4096u, 2048) == 0);
        }
        set_metal_m3_ops_opt_for_test(1);
        CHECK(metal_lowbit_mma256_enabled());
        CHECK(metal_mma256_nt_for_test(18, 4, 4096u, 2048) == 0);
        CHECK(metal_mma256_nt_for_test(21, 4, 4096u, 2048) == 0);
        set_iq3_mma_for_test(-1);

        // Atomic rollback via M3_OPS_OPT=0
        set_metal_m3_ops_opt_for_test(0);
        CHECK(!metal_lowbit_mma256_enabled());
        for (int tp : lowbit_types) {
            CHECK(metal_mma256_nt_for_test(tp, 4, 19968u, 6656) == 0);
            CHECK(metal_mma256_nt_for_test(tp, 8, 512u, 512) == 0);
        }

        // Atomic rollback via AUTOTUNE=0 (even with explicit M3_OPS_OPT=1)
        set_metal_m3_ops_opt_for_test(1);
        set_metal_autotune_override_for_test(0);
        CHECK(!metal_lowbit_mma256_enabled());
        for (int tp : lowbit_types) CHECK(metal_mma256_nt_for_test(tp, 4, 19968u, 6656) == 0);

        // Atomic rollback via optimize=false
        set_metal_autotune_override_for_test(1);
        strata::gpu::metal::set_optimize(false);
        CHECK(!metal_lowbit_mma256_enabled());
        strata::gpu::metal::set_optimize(true);
    }

    // 2. Strict zero-extrapolation negative matrix: every non-whitelisted SKU stays lowbit_mma256=false by default;
    //    explicit M3_OPS_OPT=1 allows opt-in testing on Apple7..10 while Apple11 stays strictly false.
    const MetalHwTopo neg_skus[] = {
        make_topo(false, false, 15,  8, 16),
        make_topo(false, false, 15, 10, 16),
        make_topo(false, false, 15, 10, 18),
        make_topo(false, false, 15, 14, 24),
        make_topo(false, false, 15, 30, 36),
        make_topo(false, false, 16, 10, 16),
        make_topo(false, false, 16, 10, 24),
        make_topo(false, false, 16, 20, 48),
        make_topo(false, false, 13,  8, 16),
        make_topo(false, false, 14, 10, 24),
        make_topo(true,  false, 17,  8, 16),
        make_topo(true,  false, 17, 20, 64),
        make_topo(true,  false, 17, 64, 256),
        make_topo(true,  true,  18, 20, 64),
    };
    for (const MetalHwTopo& t : neg_skus) {
        CHECK(!is_apple9_m3_24g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    CHECK(!metal_tier_defaults(t, at, broad, muse).lowbit_mma256);
                }
            }
        }
        set_hw_topo_override_for_test(&t);
        strata::gpu::metal::set_optimize(true);
        set_metal_autotune_override_for_test(1);
        set_metal_m3_ops_opt_for_test(-1);
        set_iq3_mma_for_test(-1);
        if (env_unset) {
            CHECK(!metal_lowbit_mma256_enabled());
            for (int tp : lowbit_types) CHECK(metal_mma256_nt_for_test(tp, 4, 19968u, 6656) == 0);
        }
        // Explicit opt-in via M3_OPS_OPT=1
        set_metal_m3_ops_opt_for_test(1);
        CHECK(metal_lowbit_mma256_enabled() == !t.is_apple11);
        for (int tp : lowbit_types) {
            CHECK(metal_mma256_nt_for_test(tp, 4, 19968u, 6656) == (t.is_apple11 ? 0 : 2));
            CHECK(metal_mma256_nt_for_test(tp, 4, 512u, 512) == (t.is_apple11 ? 0 : 1));
        }
        if (iq3_env_unset && !t.is_apple10) {
            CHECK(metal_mma256_nt_for_test(18, 4, 4096u, 2048) == 0);
            CHECK(metal_mma256_nt_for_test(21, 4, 4096u, 2048) == 0);
        }
    }

    set_iq3_mma_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    set_metal_m3_ops_opt_for_test(-1);
    strata::gpu::metal::set_optimize(prev_opt);
}

void test_apple9_m3_24g_iq3_mma_tier_and_dispatch() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    const bool iq3_env_unset = (parse_optional_bool_env("STRATA_METAL_IQ3_MMA") < 0);
    strata::gpu::metal::set_optimize(true);

    // 1. Positive Apple9 whitelist: strictly apple9-m3-24g (gen=15, 8..10c, (18, 24] GiB).
    const MetalHwTopo m3_10c_24g = make_topo(false, false, 15, 10, 24 * GiB);
    const MetalHwTopo m3_8c_24g  = make_topo(false, false, 15,  8, 24 * GiB);
    for (const MetalHwTopo& t : {m3_10c_24g, m3_8c_24g}) {
        CHECK(is_apple9_m3_24g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                CHECK(d_on.iq3_mma);
                if (!broad) {
                    CHECK(format_metal_tier_precision_flags(d_on) ==
                          "df2_q4,df2_cb_q4,qsa_score_v3_u16,qsa_score_m3_u16");
                }
                CHECK(!metal_tier_defaults(t, false, broad, muse).iq3_mma);
            }
        }

        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_m5_decode_for_test(-1);
        set_metal_m3_ops_opt_for_test(-1);
        set_iq3_mma_for_test(-1);

        if (iq3_env_unset) {
            CHECK(metal_iq3_mma_enabled());
            // Pure Metal 3 kernels stay active under STRATA_METAL_FORCE_M3=1.
            set_metal_force_m3_override_for_test(1);
            CHECK(metal_iq3_mma_enabled());
            set_metal_force_m3_override_for_test(0);

            // Dense mma256_nt unlocks IQ3_S (21) and IQ3_XXS (18) on apple9-m3-24g.
            for (int tp : {18, 21}) {
                CHECK(metal_mma256_nt_for_test(tp, 4, 4096, 2048) == 2);
                CHECK(metal_mma256_nt_for_test(tp, 3, 2048, 2048) == 2);
                CHECK(metal_mma256_nt_for_test(tp, 2, 2048, 2048) == 1);
                CHECK(metal_mma256_nt_for_test(tp, 4,  512, 2048) == 1);
                CHECK(metal_mma256_nt_for_test(tp, 1, 4096, 2048) == 0);
                CHECK(metal_mma256_nt_for_test(tp, 4,  256, 2048) == 0);
            }

            // MoE gu_swiglu_q8: grouped uses _k1g_gu_swiglu_q8_mma (128t), ungrouped MUST stay on _k1_gu_swiglu_q8 (256t)!
            uint32_t th = 0;
            CHECK(metal_gu_swiglu_q8_kernel_for_test(21, true, 2048, &th) == "poly_mul_iq3_s_k1g_gu_swiglu_q8_mma");
            CHECK(th == 128u);
            CHECK(metal_gu_swiglu_q8_kernel_for_test(18, true, 2048, &th) == "poly_mul_iq3_xxs_k1g_gu_swiglu_q8_mma");
            CHECK(th == 128u);
            CHECK(metal_gu_swiglu_q8_kernel_for_test(21, false, 2048, &th) == "poly_mul_iq3_s_k1_gu_swiglu_q8");
            CHECK(th == 256u);
            CHECK(metal_gu_swiglu_q8_kernel_for_test(18, false, 2048, &th) == "poly_mul_iq3_xxs_k1_gu_swiglu_q8");
            CHECK(th == 256u);

            // STRATA_METAL_AUTOTUNE=0 atomic rollback turns IQ3 MMA completely OFF.
            set_metal_autotune_override_for_test(0);
            CHECK(!metal_iq3_mma_enabled());
            CHECK(metal_mma256_nt_for_test(21, 4, 4096, 2048) == 0);
            CHECK(metal_mma256_nt_for_test(18, 4, 4096, 2048) == 0);
            CHECK(metal_gu_swiglu_q8_kernel_for_test(21, true, 2048, &th) == "poly_mul_iq3_s_k1g_gu_swiglu_q8");
            CHECK(th == 256u);
            set_metal_autotune_override_for_test(1);
        }

        // Explicit 0 override forces OFF even on apple9-m3-24g.
        set_iq3_mma_for_test(0);
        CHECK(!metal_iq3_mma_enabled());
        CHECK(metal_mma256_nt_for_test(21, 4, 4096, 2048) == 0);
        CHECK(metal_mma256_nt_for_test(18, 4, 4096, 2048) == 0);
        set_iq3_mma_for_test(-1);
    }

    // 2. Strict zero-extrapolation negative tiers: ALL other Apple9, Apple7/8, Apple11, and Apple10 <16c stay OFF by default,
    //    and opt-in override=1 unlocks IQ3 MMA while keeping ungrouped Apple9 strictly on _k1_gu_swiglu_q8.
    const MetalHwTopo neg_tiers[] = {
        make_topo(false, false, 16, 10, 16 * GiB),     // apple9-m4-16g
        make_topo(false, false, 16, 10, 24 * GiB),     // unmeasured apple9-m4-24g
        make_topo(false, false, 15, 10, 16 * GiB),     // unmeasured apple9-m3-16g
        make_topo(false, false, 15, 10, 18 * GiB),     // apple9-m3-18g boundary
        make_topo(false, false, 15, 14, 24 * GiB),     // apple9-m3-pro-14c-24g
        make_topo(false, false, 16, 20, 48 * GiB),     // apple9-m4-pro-20c-48g
        make_topo(true,  false, 17, 10, 16 * GiB),     // apple10-m5-10c-16g
        make_topo(true,  false, 17,  8, 16 * GiB),     // apple10-m5-8c-16g
        make_topo(false, false, 13,  8, 16 * GiB),     // Apple7 M1
        make_topo(false, false, 14, 10, 24 * GiB),     // Apple8 M2
        make_topo(true,  true,  18, 20, 64 * GiB),     // Apple11
    };
    for (const MetalHwTopo& t : neg_tiers) {
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                CHECK(!metal_tier_defaults(t, at, broad).iq3_mma);
            }
        }
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_m3_ops_opt_for_test(1);
        set_iq3_mma_for_test(-1);
        if (iq3_env_unset) {
            CHECK(!metal_iq3_mma_enabled());
            CHECK(metal_mma256_nt_for_test(21, 4, 4096, 2048) == 0);
            CHECK(metal_mma256_nt_for_test(18, 4, 4096, 2048) == 0);
        }

        // Explicit opt-in override = 1 unlocks pure Metal 3 IQ3 MMA on any Apple GPU,
        // while preserving the Apple9 ungrouped guard (!is_apple10() -> _k1_gu_swiglu_q8).
        set_iq3_mma_for_test(1);
        CHECK(metal_iq3_mma_enabled());
        CHECK(metal_mma256_nt_for_test(21, 4, 4096, 2048) > 0);
        CHECK(metal_mma256_nt_for_test(18, 4, 4096, 2048) > 0);
        uint32_t th = 0;
        CHECK(metal_gu_swiglu_q8_kernel_for_test(21, true, 2048, &th) == "poly_mul_iq3_s_k1g_gu_swiglu_q8_mma");
        CHECK(th == 128u);
        const std::string ung21 = metal_gu_swiglu_q8_kernel_for_test(21, false, 2048, &th);
        const std::string ung18 = metal_gu_swiglu_q8_kernel_for_test(18, false, 2048, &th);
        if (t.is_apple10) {
            CHECK(ung21 == "poly_mul_iq3_s_k1c_gu_swiglu_q8");
            CHECK(ung18 == "poly_mul_iq3_xxs_k1c_gu_swiglu_q8");
        } else {
            CHECK(ung21 == "poly_mul_iq3_s_k1_gu_swiglu_q8");
            CHECK(ung18 == "poly_mul_iq3_xxs_k1_gu_swiglu_q8");
        }
        CHECK(th == 256u);
        set_iq3_mma_for_test(-1);
    }

    // 3. Apple10 >= 16c stays byte-identical: iq3_mma ON under autotune, OFF under AUTOTUNE=0,
    //    and ungrouped gu_swiglu_q8 stays on _k1c_gu_swiglu_q8.
    const MetalHwTopo m5_pro_64g   = make_topo(true, false, 17, 20,  64 * GiB);
    const MetalHwTopo m5_ultra_256g = make_topo(true, false, 17, 64, 256 * GiB);
    const MetalHwTopo m5_16c_36g   = make_topo(true, false, 17, 16,  36 * GiB);
    const MetalHwTopo m5_20c_48g   = make_topo(true, false, 17, 20,  48 * GiB);
    CHECK(metal_tier_defaults(m5_pro_64g, true).iq3_mma);
    CHECK(!metal_tier_defaults(m5_pro_64g, false).iq3_mma);
    CHECK(metal_tier_defaults(m5_ultra_256g, true).iq3_mma);
    CHECK(metal_tier_defaults(m5_16c_36g, true).iq3_mma);
    for (const MetalHwTopo& t : {m5_pro_64g, m5_ultra_256g, m5_16c_36g, m5_20c_48g}) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_m5_decode_for_test(-1);
        set_metal_m3_ops_opt_for_test(-1);
        set_iq3_mma_for_test(-1);
        if (iq3_env_unset) {
            CHECK(metal_iq3_mma_enabled());
            CHECK(metal_mma256_nt_for_test(21, 4, 8192, 2048) > 0);
            CHECK(metal_mma256_nt_for_test(18, 4, 8192, 2048) > 0);
            uint32_t th = 0;
            CHECK(metal_gu_swiglu_q8_kernel_for_test(21, true, 2048, &th) == "poly_mul_iq3_s_k1g_gu_swiglu_q8_mma");
            CHECK(th == 128u);
            CHECK(metal_gu_swiglu_q8_kernel_for_test(21, false, 2048, &th) == "poly_mul_iq3_s_k1c_gu_swiglu_q8");
            CHECK(th == 256u);
            CHECK(metal_gu_swiglu_q8_kernel_for_test(18, false, 2048, &th) == "poly_mul_iq3_xxs_k1c_gu_swiglu_q8");
            CHECK(th == 256u);

            set_metal_autotune_override_for_test(0);
            CHECK(!metal_iq3_mma_enabled());
            set_metal_autotune_override_for_test(1);
        }
    }

    set_iq3_mma_for_test(-1);
    set_metal_m3_ops_opt_for_test(-1);
    set_m5_decode_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_df2_ring_planar_ul_drain_whitelist() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    struct EnvBackup {
        const char* name;
        bool had = false;
        std::string val;
        explicit EnvBackup(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                val = v;
            }
        }
        void unset() const { unsetenv(name); }
        void set(const char* v) const { setenv(name, v, 1); }
        ~EnvBackup() {
            if (had) setenv(name, val.c_str(), 1);
            else unsetenv(name);
        }
    };
    EnvBackup ring_env("STRATA_METAL_DF2_RING_CACHE");
    struct Guard {
        ~Guard() {
            set_metal_df2_ring_cache_for_test(-1);
            strata::poly::metal_df2_planar_q8_k8_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo pro_16c_64g    = make_topo(true,  false, 17, 16,  64);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_24c_64g    = make_topo(true,  false, 17, 24,  64);
    const MetalHwTopo pro_20c_96g    = make_topo(true,  false, 17, 20,  96);
    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);

    const MetalHwTopo non_whitelisted[] = {
        make_topo(true,  false, 17, 32,  64),               // apple10-base-64g+ (32c)
        make_topo(true,  false, 17, 40, 128),               // apple10-base-64g+ (40c)
        make_topo(true,  false, 17, 48,  64),               // apple10-base-64g+ (48c < 96G)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // apple10-base-64g+ (48c 96G-1B)
        make_topo(true,  false, 17,  8,  16),               // apple10-m5-16g
        make_topo(true,  false, 17, 10,  16),               // apple10-stream-base
        make_topo(false, false, 16, 10,  16),               // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),               // apple9-m3-24g
        make_topo(true,  true,  18, 20,  64),               // apple11 Pro
        make_topo(true,  true,  18, 64, 256),               // apple11 Ultra
        make_topo(true,  false, 17, 20,  48),               // baseline (48G)
        make_topo_bytes(true, false, 17, 20, 64 * GiB - 1), // exact byte boundary (20c 64GiB-1B)
        make_topo(false, false,  0,  8,  64),               // baseline unknown arch
    };

    // 1. apple10-64g+ non-Muse (16c/20c/24c, 64 GiB & 96 GiB): all 3 ON + df2_ring_cow ON, ul_prefill_wave_slots == 1.
    //    apple10-64g+ Muse: df2_ring_cache & df2_ring_cow ON; df2_planar_q8_k8 & ul_prefill_drain_decode strictly OFF.
    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_qwen = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/false);
            CHECK(d_qwen.df2_ring_cache);
            CHECK(d_qwen.df2_ring_cow);
            CHECK(d_qwen.df2_planar_q8_k8);
            CHECK(d_qwen.ul_prefill_drain_decode);
            CHECK(d_qwen.ul_prefill_wave_slots == 1);

            const MetalTierDefaults d_muse = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/true);
            CHECK(d_muse.df2_ring_cache);
            CHECK(d_muse.df2_ring_cow);
            CHECK(!d_muse.df2_planar_q8_k8);
            CHECK(!d_muse.ul_prefill_drain_decode);
            CHECK(d_muse.ul_prefill_wave_slots == 1);

            for (bool muse : {false, true}) {
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.df2_ring_cache);
                CHECK(!d_off.df2_ring_cow);
                CHECK(!d_off.df2_planar_q8_k8);
                CHECK(!d_off.ul_prefill_drain_decode);
                CHECK(d_off.ul_prefill_wave_slots == 1);
                check_all_tier_defaults_baseline(d_off);
            }
        }
    }

    // 2. apple10-ultra-96g+ (both non-Muse and Muse): unchanged (all 3 ON, ul_prefill_wave_slots == 4).
    for (const MetalHwTopo& t : {ultra_48c_96g, ultra_64c_256g}) {
        CHECK(is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, muse);
                CHECK(d_on.df2_ring_cache);
                CHECK(d_on.df2_planar_q8_k8);
                CHECK(d_on.ul_prefill_drain_decode);
                CHECK(d_on.ul_prefill_wave_slots == 4);

                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.df2_ring_cache);
                CHECK(!d_off.df2_planar_q8_k8);
                CHECK(!d_off.ul_prefill_drain_decode);
                CHECK(d_off.ul_prefill_wave_slots == 1);
            }
        }
    }

    // 3. All unmeasured/constrained tiers: all 3 strictly OFF and ul_prefill_wave_slots == 1.
    for (const MetalHwTopo& t : non_whitelisted) {
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(!d.df2_ring_cache);
                    CHECK(!d.df2_planar_q8_k8);
                    CHECK(!d.ul_prefill_drain_decode);
                    CHECK(d.ul_prefill_wave_slots == 1);
                }
            }
        }
    }

    // 4. Runtime gates & atomic rollback (autotune=0, force_m3=1, muse=1, per-switch env & overrides).
    ring_env.unset();
    const bool env_planar_unset = (parse_optional_bool_env("STRATA_METAL_DF2_PLANAR_Q8_K8") < 0);
    set_metal_df2_ring_cache_for_test(-1);
    strata::poly::metal_df2_planar_q8_k8_set_override(-1);

    auto check_runtime = [&](bool expect_ring_planar_drain, int expect_wave) {
        CHECK(metal_df2_ring_cache_enabled() == expect_ring_planar_drain);
        if (env_planar_unset) CHECK(strata::poly::metal_df2_planar_q8_k8_flag_on() == expect_ring_planar_drain);
        CHECK(metal_ul_prefill_drain_decode_enabled() == expect_ring_planar_drain);
        CHECK(metal_ul_prefill_wave_slots() == expect_wave);
    };

    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        check_runtime(true, 1);

        // Muse-Glimmer keeps df2_ring_cache ON on apple10-64g+ while disabling planar_q8_k8 & ul_prefill_drain_decode.
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(metal_df2_ring_cache_enabled());
        if (env_planar_unset) CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
        CHECK(!metal_ul_prefill_drain_decode_enabled());
        CHECK(metal_ul_prefill_wave_slots() == 1);
        set_metal_muse_glimmer_override_for_test(0);

        // STRATA_METAL_FORCE_M3=1 atomically disables all 3.
        set_metal_force_m3_override_for_test(1);
        check_runtime(false, 1);
        set_metal_force_m3_override_for_test(0);

        // STRATA_METAL_AUTOTUNE=0 atomically disables all 3.
        set_metal_autotune_override_for_test(0);
        check_runtime(false, 1);
        set_metal_autotune_override_for_test(1);
    }

    // Ultra runtime: ON for both non-Muse and Muse with wave=4; rolls back cleanly on force_m3=1 / autotune=0.
    set_hw_topo_override_for_test(&ultra_64c_256g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    check_runtime(true, 4);
    set_metal_muse_glimmer_override_for_test(1);
    check_runtime(true, 4);
    set_metal_force_m3_override_for_test(1);
    check_runtime(false, 1);
    set_metal_force_m3_override_for_test(0);
    set_metal_autotune_override_for_test(0);
    check_runtime(false, 1);

    // Unmeasured/constrained tiers stay strictly OFF dynamically.
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    for (const MetalHwTopo& t : non_whitelisted) {
        set_hw_topo_override_for_test(&t);
        check_runtime(false, 1);
    }

    // Per-switch overrides & explicit env precedence on apple10-64g+.
    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);

    set_metal_df2_ring_cache_for_test(0);
    CHECK(!metal_df2_ring_cache_enabled());
    set_metal_df2_ring_cache_for_test(-1);
    CHECK(metal_df2_ring_cache_enabled());

    ring_env.set("0");
    CHECK(!metal_df2_ring_cache_enabled());
    // Explicit STRATA_METAL_DF2_RING_CACHE=1 and test override=1 still work under force_m3=1 (when RAM >= 64 GiB).
    set_metal_force_m3_override_for_test(1);
    set_metal_autotune_override_for_test(0);
    ring_env.set("1");
    CHECK(metal_df2_ring_cache_enabled());
    ring_env.unset();
    CHECK(!metal_df2_ring_cache_enabled());
    set_metal_df2_ring_cache_for_test(1);
    CHECK(metal_df2_ring_cache_enabled());
    // Explicit override=1 still fails closed below the 64 GiB RAM floor.
    const MetalHwTopo pro_under_64g = make_topo_bytes(true, false, 17, 20, 64 * GiB - 1);
    set_hw_topo_override_for_test(&pro_under_64g);
    CHECK(!metal_df2_ring_cache_enabled());
    set_metal_df2_ring_cache_for_test(-1);

    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    strata::poly::metal_df2_planar_q8_k8_set_override(0);
    CHECK(!strata::poly::metal_df2_planar_q8_k8_flag_on());
    set_metal_force_m3_override_for_test(1);
    set_metal_autotune_override_for_test(0);
    strata::poly::metal_df2_planar_q8_k8_set_override(1);
    CHECK(strata::poly::metal_df2_planar_q8_k8_flag_on());
    strata::poly::metal_df2_planar_q8_k8_set_override(-1);

    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_moe_v2_and_q6n8_smallm_whitelist() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    const MetalHwTopo orig = hw_topo();
    struct Guard {
        ~Guard() {
            strata::poly::metal_moe_n16_v2_set_override(-1);
            strata::poly::metal_moe_n16_adaptive_set_override(-1);
            strata::poly::metal_q6n8_smallm_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo pro_16c_64g    = make_topo(true,  false, 17, 16,  64);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_24c_64g    = make_topo(true,  false, 17, 24,  64);
    const MetalHwTopo pro_20c_96g    = make_topo(true,  false, 17, 20,  96);
    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const MetalHwTopo base_25c_64g   = make_topo(true,  false, 17, 25,  64);
    const MetalHwTopo base_32c_64g   = make_topo(true,  false, 17, 32,  64);
    const MetalHwTopo base_40c_128g  = make_topo(true,  false, 17, 40, 128);
    const MetalHwTopo base_47c_96g   = make_topo(true,  false, 17, 47,  96);
    const MetalHwTopo base_48c_64g   = make_topo(true,  false, 17, 48,  64);
    const MetalHwTopo pro_20c_48g    = make_topo(true,  false, 17, 20,  48);
    const MetalHwTopo m5_10c_24g     = make_topo(true,  false, 17, 10,  24);
    const MetalHwTopo m5_10c_16g     = make_topo(true,  false, 17, 10,  16);
    const MetalHwTopo m5_8c_16g      = make_topo(true,  false, 17,  8,  16);
    const MetalHwTopo m3_10c_24g     = make_topo(false, false, 15, 10,  24);
    const MetalHwTopo m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const MetalHwTopo m4_40c_128g    = make_topo(false, false, 16, 40, 128);
    const MetalHwTopo a11_20c_64g    = make_topo(true,  true,  18, 20,  64);
    const MetalHwTopo a11_64c_256g   = make_topo(true,  true,  18, 64, 256);
    const MetalHwTopo a11_gen18_only = make_topo(true,  false, 18, 20,  64);

    // 1. Pure MetalTierDefaults matrix: strictly ON on apple10-64g+ && !ultra && !muse && autotune.
    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_on = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/false);
            CHECK(d_on.moe_n16_v2_ind);
            CHECK(d_on.q6n8_smallm);

            const MetalTierDefaults d_muse = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/true);
            CHECK(!d_muse.moe_n16_v2_ind);
            CHECK(!d_muse.q6n8_smallm);

            for (bool muse : {false, true}) {
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.moe_n16_v2_ind);
                CHECK(!d_off.q6n8_smallm);
                check_all_tier_defaults_baseline(d_off);
            }
        }
    }

    // 2. All non-Pro tiers (Ultra, apple10-base-64g+, <64 GiB, Apple9, Apple11) stay strictly OFF.
    const MetalHwTopo non_pro_tiers[] = {
        ultra_48c_96g, ultra_64c_256g, base_25c_64g, base_32c_64g, base_40c_128g,
        base_47c_96g, base_48c_64g, pro_20c_48g, m5_10c_24g, m5_10c_16g, m5_8c_16g,
        m3_10c_24g, m4_10c_16g, m4_40c_128g, a11_20c_64g, a11_64c_256g, a11_gen18_only,
    };
    for (const MetalHwTopo& t : non_pro_tiers) {
        CHECK(!is_apple10_pro_64g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    CHECK(!d.moe_n16_v2_ind);
                    CHECK(!d.q6n8_smallm);
                }
            }
        }
    }

    // 3. Dynamic runtime gates, atomic rollbacks, precedence, and test overrides (-1/0/1).
    strata::poly::metal_moe_n16_v2_set_override(-1);
    strata::poly::metal_moe_n16_adaptive_set_override(0);
    strata::poly::metal_q6n8_smallm_set_override(-1);

    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    CHECK(strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(q6n8_smallm_flag_on());
    if (strata::poly::metal_planar_pack_a10_available()) {
        CHECK(strata::poly::metal_q6n8_smallm_enabled());
    }

    // Pro Muse -> both OFF.
    set_metal_muse_glimmer_override_for_test(1);
    CHECK(!strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(!q6n8_smallm_flag_on());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());
    set_metal_muse_glimmer_override_for_test(0);

    // AUTOTUNE=0 -> both OFF.
    set_metal_autotune_override_for_test(0);
    CHECK(!strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(!q6n8_smallm_flag_on());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());
    set_metal_autotune_override_for_test(1);

    // FORCE_M3=1 -> both OFF (and hardware-gated *_enabled() stay OFF even with override=1).
    set_metal_force_m3_override_for_test(1);
    CHECK(!strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(!strata::poly::metal_moe_n16_v2_enabled());
    CHECK(!q6n8_smallm_flag_on());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());
    strata::poly::metal_moe_n16_v2_set_override(1);
    strata::poly::metal_q6n8_smallm_set_override(1);
    CHECK(!strata::poly::metal_moe_n16_v2_enabled());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());
    strata::poly::metal_moe_n16_v2_set_override(-1);
    strata::poly::metal_q6n8_smallm_set_override(-1);
    set_metal_force_m3_override_for_test(0);

    // Explicit STRATA_METAL_MOE_N16_ADAPTIVE=1 takes precedence over moe_n16_v2_ind (leaves q6n8_smallm ON).
    strata::poly::metal_moe_n16_adaptive_set_override(1);
    CHECK(!strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(q6n8_smallm_flag_on());
    strata::poly::metal_moe_n16_adaptive_set_override(0);

    // Non-Pro tiers dynamically OFF.
    for (const MetalHwTopo& t : non_pro_tiers) {
        set_hw_topo_override_for_test(&t);
        CHECK(!strata::poly::metal_moe_n16_v2_flag_on());
        CHECK(!q6n8_smallm_flag_on());
        CHECK(!strata::poly::metal_q6n8_smallm_enabled());
    }

    // Fail-closed hardware guard on non-Apple10 for metal_moe_n16_v2_enabled() and metal_q6n8_smallm_enabled().
    set_hw_topo_override_for_test(&m4_10c_16g);
    strata::poly::metal_moe_n16_v2_set_override(1);
    strata::poly::metal_q6n8_smallm_set_override(1);
    CHECK(strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(q6n8_smallm_flag_on());
    CHECK(!strata::poly::metal_moe_n16_v2_enabled());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());
    strata::poly::metal_moe_n16_v2_set_override(-1);
    strata::poly::metal_q6n8_smallm_set_override(-1);

    // Test overrides 0 / 1 / -1.
    set_hw_topo_override_for_test(&pro_20c_64g);
    strata::poly::metal_moe_n16_v2_set_override(0);
    strata::poly::metal_q6n8_smallm_set_override(0);
    CHECK(!strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(!q6n8_smallm_flag_on());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());

    set_hw_topo_override_for_test(&ultra_64c_256g);
    set_metal_autotune_override_for_test(0);
    set_metal_force_m3_override_for_test(1);
    set_metal_muse_glimmer_override_for_test(1);
    strata::poly::metal_moe_n16_v2_set_override(1);
    strata::poly::metal_q6n8_smallm_set_override(1);
    CHECK(strata::poly::metal_moe_n16_v2_flag_on());
    CHECK(q6n8_smallm_flag_on());
    CHECK(!strata::poly::metal_moe_n16_v2_enabled());
    CHECK(!strata::poly::metal_q6n8_smallm_enabled());

    strata::poly::metal_moe_n16_v2_set_override(-1);
    strata::poly::metal_moe_n16_adaptive_set_override(-1);
    strata::poly::metal_q6n8_smallm_set_override(-1);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_muse_batch_df2_caps_tier_matrix() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };

    struct Fixture {
        MetalHwTopo topo;
        bool is_ultra;
        bool is_verified_muse;
    };
    const Fixture fixtures[] = {
        {make_topo(true,  false, 17, 64, 256), true,  true},   // ultra_64c_256g
        {make_topo(true,  false, 17, 48,  96), true,  true},   // ultra_48c_96g
        {make_topo(true,  false, 17, 48,  64), false, false},  // ultra_48c_64g (<96 GiB)
        {make_topo(true,  false, 17, 20,  64), false, true},   // pro_20c_64g
        {make_topo(true,  false, 17, 20,  48), false, false},  // pro_20c_48g (<64 GiB)
        {make_topo(true,  false, 17, 32,  64), false, false},  // max_32c_64g
        {make_topo(true,  false, 17, 40, 128), false, false},  // max_40c_128g
        {make_topo(true,  false, 17, 10,  16), false, false},  // m5_10c_16g
        {make_topo(false, false, 16, 10,  16), false, false},  // m4_10c_16g
        {make_topo(false, false, 15, 10,  24), false, false},  // m3_10c_24g
        {make_topo(true,  true,  18, 64, 256), false, false},  // a11_64c_256g
    };

    struct EnvCase {
        const char* raw;
        int exp_enabled;
        int exp_c;
        int exp_r;
    };
    const EnvCase env_cases[] = {
        {nullptr, -1,  0,  0},
        {"",      -1,  0,  0},
        {"0",      0,  0,  0},
        {"1",      1,  8, 64},
        {"8",      1,  8, 64},
        {"16",     1, 16, 64},
        {"16:32",  1, 16, 32},
        {"16:48",  1, 16, 48},
        {"16:64",  1, 16, 64},
        {"bad",    0,  0,  0},
    };

    // 1. Full pure Cartesian matrix: fixtures x is_muse x autotune x force_m3 x env x override_mode.
    for (const Fixture& fx : fixtures) {
        CHECK(is_apple10_ultra_96g_tier(fx.topo) == fx.is_ultra);
        for (bool is_muse : {false, true}) {
            for (bool autotune : {false, true}) {
                const MetalTierDefaults td =
                    metal_tier_defaults(fx.topo, autotune, /*m3_broad_opt=*/false, is_muse);
                const bool expect_ultra_caps = autotune && is_muse && fx.is_ultra;
                CHECK(td.muse_batch_df2 == (autotune && is_muse && fx.is_verified_muse));
                CHECK(td.muse_batch_df2_max_c == (expect_ultra_caps ? 16 : 0));
                CHECK(td.muse_batch_df2_max_r == (expect_ultra_caps ? 32 : 0));

                for (bool force_m3 : {false, true}) {
                    for (const EnvCase& ec : env_cases) {
                        const auto spec = strata::poly::parse_metal_muse_batch_df2_env(ec.raw);
                        CHECK(spec.enabled == ec.exp_enabled);

                        // override_mode == 0 -> always {0, 0}
                        const auto off_caps = strata::poly::resolve_metal_muse_batch_df2_caps(
                            0, spec, td.muse_batch_df2, td.muse_batch_df2_max_c,
                            td.muse_batch_df2_max_r, force_m3);
                        CHECK(off_caps.max_c == 0 && off_caps.max_r == 0);

                        // override_mode == -1 (env > tier default)
                        const auto def_caps = strata::poly::resolve_metal_muse_batch_df2_caps(
                            -1, spec, td.muse_batch_df2, td.muse_batch_df2_max_c,
                            td.muse_batch_df2_max_r, force_m3);
                        if (ec.exp_enabled == 0) {
                            CHECK(def_caps.max_c == 0 && def_caps.max_r == 0);
                        } else if (ec.exp_enabled > 0) {
                            CHECK(def_caps.max_c == ec.exp_c && def_caps.max_r == ec.exp_r);
                        } else if (!force_m3 && expect_ultra_caps) {
                            CHECK(def_caps.max_c == 16 && def_caps.max_r == 32);
                        } else {
                            CHECK(def_caps.max_c == 8 && def_caps.max_r == 64);
                        }

                        // override_mode == 1 (forced ON)
                        const auto on_caps = strata::poly::resolve_metal_muse_batch_df2_caps(
                            1, spec, td.muse_batch_df2, td.muse_batch_df2_max_c,
                            td.muse_batch_df2_max_r, force_m3);
                        if (ec.exp_enabled > 0) {
                            CHECK(on_caps.max_c == ec.exp_c && on_caps.max_r == ec.exp_r);
                        } else if (!force_m3 && expect_ultra_caps) {
                            CHECK(on_caps.max_c == 16 && on_caps.max_r == 32);
                        } else {
                            CHECK(on_caps.max_c == 8 && on_caps.max_r == 64);
                        }
                    }
                }
            }
        }
    }

    // Clamping bounds on pure resolver.
    {
        const strata::poly::MuseBatchDf2EnvSpec unset{};
        const auto hi = strata::poly::resolve_metal_muse_batch_df2_caps(-1, unset, true, 100, 128, false);
        CHECK(hi.max_c == 65 && hi.max_r == 64);
        const auto lo = strata::poly::resolve_metal_muse_batch_df2_caps(-1, unset, true, 1, 4, false);
        CHECK(lo.max_c == 1 && lo.max_r == 16);
    }

    // 2. Runtime resolved_max_c() / resolved_max_r() under ScopedHwTopo + overrides
    //    (only when host process STRATA_METAL_MUSE_BATCH_DF2 is unset/empty).
    const char* host_env = std::getenv("STRATA_METAL_MUSE_BATCH_DF2");
    if (!host_env || !*host_env) {
        const MetalHwTopo orig = hw_topo();
        struct ScopedHwTopo {
            explicit ScopedHwTopo(const MetalHwTopo& t) { set_hw_topo_override_for_test(&t); }
            ~ScopedHwTopo() { set_hw_topo_override_for_test(nullptr); }
            ScopedHwTopo(const ScopedHwTopo&) = delete;
            ScopedHwTopo& operator=(const ScopedHwTopo&) = delete;
        };
        struct RuntimeGuard {
            ~RuntimeGuard() {
                strata::poly::set_metal_muse_batch_df2_for_test(-1);
                set_metal_muse_glimmer_override_for_test(-1);
                set_metal_force_m3_override_for_test(-1);
                set_metal_autotune_override_for_test(-1);
                set_hw_topo_override_for_test(nullptr);
            }
        } rguard;

        strata::poly::set_metal_muse_batch_df2_for_test(-1);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);

        for (const Fixture& fx : fixtures) {
            ScopedHwTopo topo_guard(fx.topo);

            // Muse active, autotune=1, force_m3=0
            set_metal_muse_glimmer_override_for_test(1);
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(0);
            CHECK(strata::poly::metal_muse_batch_df2_enabled() == fx.is_verified_muse);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == (fx.is_ultra ? 16 : 8));
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == (fx.is_ultra ? 32 : 64));

            // Non-Muse -> disabled and baseline 8/64 caps
            set_metal_muse_glimmer_override_for_test(0);
            CHECK(!strata::poly::metal_muse_batch_df2_enabled());
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == 8);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == 64);

            // Muse + AUTOTUNE=0 -> rollback OFF and baseline 8/64 caps
            set_metal_muse_glimmer_override_for_test(1);
            set_metal_autotune_override_for_test(0);
            CHECK(!strata::poly::metal_muse_batch_df2_enabled());
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == 8);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == 64);

            // Muse + FORCE_M3=1 -> rollback OFF and baseline 8/64 caps
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(1);
            CHECK(!strata::poly::metal_muse_batch_df2_enabled());
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == 8);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == 64);
            set_metal_force_m3_override_for_test(0);
        }

        // Test override 0 / 1 / -1 on Ultra vs Pro
        {
            ScopedHwTopo topo_guard(fixtures[0].topo);  // ultra_64c_256g
            set_metal_muse_glimmer_override_for_test(1);
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(0);
            strata::poly::set_metal_muse_batch_df2_for_test(0);
            CHECK(!strata::poly::metal_muse_batch_df2_enabled());
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == 0);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == 0);
            strata::poly::set_metal_muse_batch_df2_for_test(1);
            CHECK(strata::poly::metal_muse_batch_df2_enabled());
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == 16);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == 32);
            strata::poly::set_metal_muse_batch_df2_for_test(-1);
        }
        {
            ScopedHwTopo topo_guard(fixtures[3].topo);  // pro_20c_64g
            set_metal_muse_glimmer_override_for_test(1);
            set_metal_autotune_override_for_test(1);
            set_metal_force_m3_override_for_test(0);
            strata::poly::set_metal_muse_batch_df2_for_test(1);
            CHECK(strata::poly::metal_muse_batch_df2_enabled());
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_c() == 8);
            CHECK(strata::poly::metal_muse_batch_df2_resolved_max_r() == 64);
            strata::poly::set_metal_muse_batch_df2_for_test(-1);
        }

        CHECK(hw_topo().gpu_cores == orig.gpu_cores);
    }
}

void test_apple10_pro_64g_muse_df2_ring_cow_whitelist() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };
    const MetalHwTopo orig = hw_topo();

    struct EnvBackup {
        const char* name;
        bool had = false;
        std::string val;
        explicit EnvBackup(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                val = v;
            }
        }
        void unset() const { unsetenv(name); }
        ~EnvBackup() {
            if (had) setenv(name, val.c_str(), 1);
            else unsetenv(name);
        }
    };
    EnvBackup ring_env("STRATA_METAL_DF2_RING_CACHE");
    struct Guard {
        ~Guard() {
            set_metal_df2_ring_cache_for_test(-1);
            strata::poly::metal_df2_ring_cow_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const MetalHwTopo pro_16c_64g    = make_topo(true,  false, 17, 16,  64);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_24c_64g    = make_topo(true,  false, 17, 24,  64);
    const MetalHwTopo pro_20c_96g    = make_topo(true,  false, 17, 20,  96);
    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);

    const MetalHwTopo non_whitelisted[] = {
        make_topo(true,  false, 17,  8,  16),               // apple10-m5-16g
        make_topo(true,  false, 17, 10,  24),               // apple10-stream-base 24G
        make_topo(false, false, 16, 10,  16),               // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),               // apple9-m3-24g
        make_topo(true,  false, 17, 20,  48),               // apple10 48G
        make_topo_bytes(true, false, 17, 20, 64 * GiB - 1), // apple10 64GiB-1B
        make_topo(true,  false, 17, 32,  64),               // apple10-base-64g+ (32c)
        make_topo(true,  false, 17, 40, 128),               // apple10-base-64g+ (40c)
        make_topo(true,  true,  18, 20,  64),               // apple11 Pro
        make_topo(true,  true,  18, 64, 256),               // apple11 Ultra
    };

    // 1. apple10-pro-64g Muse & non-Muse: both df2_ring_cache and df2_ring_cow ON; autotune=false -> baseline.
    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_muse = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/true);
            CHECK(d_muse.df2_ring_cache);
            CHECK(d_muse.df2_ring_cow);
            const MetalTierDefaults d_qwen = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/false);
            CHECK(d_qwen.df2_ring_cache);
            CHECK(d_qwen.df2_ring_cow);
            const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, /*is_muse_glimmer=*/true);
            CHECK(!d_off.df2_ring_cache);
            CHECK(!d_off.df2_ring_cow);
            check_all_tier_defaults_baseline(d_off);
        }
    }

    // 2. Ultra stays ON for both Muse and non-Muse (unchanged).
    for (const MetalHwTopo& t : {ultra_48c_96g, ultra_64c_256g}) {
        for (bool muse : {false, true}) {
            const MetalTierDefaults d_on = metal_tier_defaults(t, true, false, muse);
            CHECK(d_on.df2_ring_cache);
            CHECK(d_on.df2_ring_cow);
            const MetalTierDefaults d_off = metal_tier_defaults(t, false, false, muse);
            CHECK(!d_off.df2_ring_cache);
            CHECK(!d_off.df2_ring_cow);
        }
    }

    // 3. All unmeasured / constrained tiers stay strictly OFF for both Muse and non-Muse.
    for (const MetalHwTopo& t : non_whitelisted) {
        for (bool at : {true, false}) {
            for (bool muse : {false, true}) {
                const MetalTierDefaults d = metal_tier_defaults(t, at, false, muse);
                CHECK(!d.df2_ring_cache);
                CHECK(!d.df2_ring_cow);
            }
        }
    }

    // 4. Runtime gates & atomic rollback on apple10-pro-64g Muse (autotune=0, FORCE_M3=1).
    ring_env.unset();
    const bool env_cow_unset = (parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") < 0);
    set_metal_df2_ring_cache_for_test(-1);
    strata::poly::metal_df2_ring_cow_set_override(-1);

    set_hw_topo_override_for_test(&pro_20c_64g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);

    set_metal_muse_glimmer_override_for_test(1);
    CHECK(metal_df2_ring_cache_enabled());
    if (env_cow_unset) CHECK(df2_ring_cow_flag_on());

    // Non-Muse on apple10-pro-64g also has df2_ring_cache and df2_ring_cow ON.
    set_metal_muse_glimmer_override_for_test(0);
    CHECK(metal_df2_ring_cache_enabled());
    if (env_cow_unset) CHECK(df2_ring_cow_flag_on());

    // Atomic rollback via AUTOTUNE=0 and FORCE_M3=1 on apple10-pro-64g Muse.
    set_metal_muse_glimmer_override_for_test(1);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_df2_ring_cache_enabled());
    if (env_cow_unset) CHECK(!df2_ring_cow_flag_on());
    set_metal_autotune_override_for_test(1);

    set_metal_force_m3_override_for_test(1);
    CHECK(!metal_df2_ring_cache_enabled());
    CHECK(!strata::poly::metal_df2_ring_cow_enabled());
    set_metal_force_m3_override_for_test(0);

    set_metal_df2_ring_cache_for_test(-1);
    strata::poly::metal_df2_ring_cow_set_override(-1);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

void test_apple10_pro_64g_coal_df2_cow_graduation() {
    ScopedBroadOptOverride broad_off(0);
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo_bytes = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_bytes) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_bytes;
        return t;
    };
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        return make_topo_bytes(a10, a11, gen, cores, ram_gib * GiB);
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    struct Guard {
        bool prev_opt;
        ~Guard() {
            strata::poly::metal_df2_ring_cow_set_override(-1);
            set_metal_muse_glimmer_override_for_test(-1);
            set_metal_force_m3_override_for_test(-1);
            set_metal_m3_broad_opt_override_for_test(-1);
            set_metal_autotune_override_for_test(-1);
            set_hw_topo_override_for_test(nullptr);
            strata::gpu::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};
    strata::gpu::metal::set_optimize(true);

    const MetalHwTopo pro_16c_64g    = make_topo(true,  false, 17, 16,  64);
    const MetalHwTopo pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const MetalHwTopo pro_24c_64g    = make_topo(true,  false, 17, 24,  64);
    const MetalHwTopo pro_20c_96g    = make_topo(true,  false, 17, 20,  96);
    const MetalHwTopo ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const MetalHwTopo ultra_64c_256g = make_topo(true,  false, 17, 64, 256);

    const MetalHwTopo non_pro_non_ultra[] = {
        make_topo(true,  false, 17, 15,  64),               // 15c < 16c Pro floor
        make_topo(true,  false, 17, 25,  64),               // 25c > 24c Pro ceiling (apple10-base-64g+)
        make_topo(true,  false, 17, 32,  64),               // apple10-base-64g+ (32c Max 64G)
        make_topo(true,  false, 17, 40, 128),               // apple10-base-64g+ (40c Max 128G)
        make_topo(true,  false, 17, 47,  96),               // apple10-base-64g+ (47c < 48c Ultra)
        make_topo(true,  false, 17, 48,  64),               // apple10-base-64g+ (48c < 96G Ultra)
        make_topo_bytes(true, false, 17, 48, 96 * GiB - 1), // apple10-base-64g+ (48c 96G - 1 B)
        make_topo(true,  false, 17, 20,  48),               // baseline (20c 48G < 64G)
        make_topo_bytes(true, false, 17, 20, 64 * GiB - 1), // exact byte boundary (20c 64G - 1 B)
        make_topo(true,  false, 17, 10,  16),               // apple10-stream-base (10c 16G)
        make_topo(true,  false, 17, 10,  24),               // apple10-stream-base (10c 24G)
        make_topo(true,  false, 17,  8,  16),               // apple10-m5-16g (8c 16G)
        make_topo(false, false, 16, 10,  16),               // apple9-m4-16g
        make_topo(false, false, 15, 10,  24),               // apple9-m3-24g
        make_topo(false, false, 16, 10,  24),               // apple9-stream-base (M4 24G)
        make_topo(false, false, 16, 40, 128),               // apple9-base (M4 Max 128G)
        make_topo(false, false, 13,  8,  16),               // baseline (Apple7)
        make_topo(false, false, 14, 32,  64),               // baseline (Apple8)
        make_topo(true,  true,  18, 20,  64),               // baseline (Apple11 Pro)
        make_topo(true,  false, 18, 20,  64),               // baseline (Apple11 gen=18 only)
        make_topo(true,  true,  17, 20,  64),               // baseline (Apple11 flag only)
        make_topo(true,  true,  18, 64, 256),               // baseline (Apple11 Ultra)
        make_topo(false, false,  0, 20,  64),               // baseline (unknown arch)
    };

    const std::string kExpectedProNonMuseInfo =
        " coalesce_warm_unread_auto=1 coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60";
    const std::string kExpectedProMuseInfo =
        " coalesce_warm_unread_auto=1 coalesce_shared_prefix_auto=1";
    const std::string kExpectedUltraNonMuseInfo =
        " coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60 shared_prefix_preindex_auto=1";

    // 1. apple10-pro-64g non-Muse (Qwen4): all 6 fields ON; Muse preserves #1980 df2_ring_{cache,cow}=true
    //    while keeping bco_cold_prefix_split/coalesce_wait_wake/coalesce_wait_ms_auto OFF/0; autotune=false -> baseline.
    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        CHECK(is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_qwen = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/false);
            CHECK(d_qwen.coalesce_warm_unread);
            CHECK(d_qwen.coalesce_shared_prefix);
            CHECK(d_qwen.bco_cold_prefix_split);
            CHECK(d_qwen.coalesce_wait_wake);
            CHECK(d_qwen.coalesce_wait_ms_auto == 60);
            CHECK(d_qwen.df2_ring_cache);
            CHECK(d_qwen.df2_ring_cow);
            CHECK(!d_qwen.shared_prefix_preindex);

            // Explicit bco_cold_prefix_split env resolver on apple10-pro-64g non-Muse.
            CHECK(metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_qwen));
            CHECK(metal_bco_cold_prefix_split_enabled_for_env("", d_qwen));
            for (const char* off_v : {"0", "off", "false", "no", " 0 "}) {
                CHECK(!metal_bco_cold_prefix_split_enabled_for_env(off_v, d_qwen));
            }

            // apple10-pro-64g WITH is_muse_glimmer == true preserves #1980 (df2_ring_cache & df2_ring_cow ON)
            // while keeping Qwen4-only BCO split & wait-wake flags strictly OFF/0.
            const MetalTierDefaults d_muse = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/true);
            CHECK(d_muse.coalesce_warm_unread);
            CHECK(d_muse.coalesce_shared_prefix);
            CHECK(!d_muse.bco_cold_prefix_split);
            CHECK(!d_muse.coalesce_wait_wake);
            CHECK(d_muse.coalesce_wait_ms_auto == 0);
            CHECK(d_muse.df2_ring_cache);
            CHECK(d_muse.df2_ring_cow);
            CHECK(!d_muse.shared_prefix_preindex);
            CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_muse));
            CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_muse));

            for (bool muse : {false, true}) {
                const MetalTierDefaults d_off = metal_tier_defaults(t, false, broad, muse);
                CHECK(!d_off.coalesce_warm_unread);
                CHECK(!d_off.coalesce_shared_prefix);
                CHECK(!d_off.bco_cold_prefix_split);
                CHECK(!d_off.coalesce_wait_wake);
                CHECK(d_off.coalesce_wait_ms_auto == 0);
                CHECK(!d_off.df2_ring_cache);
                CHECK(!d_off.df2_ring_cow);
                CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_off));
                CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_off));
                check_all_tier_defaults_baseline(d_off);
            }
        }
    }

    // 2. apple10-ultra-96g+ non-Muse remains 100% unchanged.
    for (const MetalHwTopo& t : {ultra_48c_96g, ultra_64c_256g}) {
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(is_apple10_ultra_96g_tier(t));
        for (bool broad : {false, true}) {
            const MetalTierDefaults d_qwen = metal_tier_defaults(t, true, broad, /*is_muse_glimmer=*/false);
            CHECK(!d_qwen.coalesce_warm_unread);
            CHECK(!d_qwen.bco_cold_prefix_split);
            CHECK(d_qwen.coalesce_shared_prefix);
            CHECK(d_qwen.coalesce_wait_wake);
            CHECK(d_qwen.coalesce_wait_ms_auto == 60);
            CHECK(d_qwen.shared_prefix_preindex);
            CHECK(d_qwen.df2_ring_cow);
            CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, d_qwen));
            CHECK(metal_bco_cold_prefix_split_enabled_for_env("1", d_qwen));
        }
    }

    // 3. Unmeasured Apple10 SKUs, Apple10-M5-16G, Apple9, Apple7/8, Apple11, and unknown arch stay byte-identical.
    for (const MetalHwTopo& t : non_pro_non_ultra) {
        CHECK(!is_apple10_pro_64g_tier(t));
        CHECK(!is_apple10_ultra_96g_tier(t));
        for (bool at : {true, false}) {
            for (bool broad : {false, true}) {
                for (bool muse : {false, true}) {
                    const MetalTierDefaults d = metal_tier_defaults(t, at, broad, muse);
                    const bool expect_16g_bco_split =
                        at && !muse && (is_apple9_m4_tier(t) || is_apple10_m5_16g_tier(t));
                    CHECK(!d.coalesce_warm_unread);
                    CHECK(!d.coalesce_shared_prefix);
                    CHECK(d.bco_cold_prefix_split == expect_16g_bco_split);
                    CHECK(!d.coalesce_wait_wake);
                    CHECK(d.coalesce_wait_ms_auto == 0);
                    CHECK(!d.df2_ring_cow);
                    CHECK(!d.shared_prefix_preindex);
                }
            }
        }
    }

    // 4. Runtime format_metal_info_auto_flags(), format_metal_info_auto_flags_for_bco_env(),
    //    metal_bco_cold_prefix_split_enabled_now(), df2_ring_cow_flag_on(), and metal_df2_ring_cow_enabled()
    //    across apple10-pro-64g, Muse, Ultra, 16 GiB streaming, unmeasured tiers, AUTOTUNE=0, FORCE_M3=1, and env/override rollback.
    const std::string kExpectedProNonMuseInfoNoSharedPfx =
        " coalesce_warm_unread_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60";
    const int cow_env = parse_optional_bool_env("STRATA_METAL_DF2_RING_COW");
    const char* ambient_bco_env = std::getenv("STRATA_POLY_BCO_COLD_PREFIX_SPLIT");
    strata::poly::metal_df2_ring_cow_set_override(-1);

    for (const MetalHwTopo& t : {pro_16c_64g, pro_20c_64g, pro_24c_64g, pro_20c_96g}) {
        set_hw_topo_override_for_test(&t);
        set_metal_autotune_override_for_test(1);
        set_metal_force_m3_override_for_test(0);
        set_metal_muse_glimmer_override_for_test(0);
        CHECK(format_metal_info_auto_flags_for_bco_env(nullptr) == kExpectedProNonMuseInfo);
        CHECK(format_metal_info_auto_flags_for_bco_env("") == kExpectedProNonMuseInfo);
        CHECK(format_metal_info_auto_flags_for_bco_env("1") == kExpectedProNonMuseInfo);
        for (const char* off_v : {"0", "off", "false", "no", " 0 "}) {
            CHECK(format_metal_info_auto_flags_for_bco_env(off_v) == kExpectedProNonMuseInfoNoSharedPfx);
        }
        CHECK(format_metal_info_auto_flags() == format_metal_info_auto_flags_for_bco_env(ambient_bco_env));
        CHECK(metal_bco_cold_prefix_split_enabled_for_env(nullptr, metal_tier_defaults_now()));
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env("0", metal_tier_defaults_now()));
        CHECK(metal_bco_cold_prefix_split_enabled_now(nullptr));
        CHECK(!metal_bco_cold_prefix_split_enabled_now("0"));
        if (cow_env < 0) {
            CHECK(df2_ring_cow_flag_on());
            // Never invoke Apple10 Metal 4 shader compilation on non-Apple10 hosts (poly_hw_topo_test is cpu-labeled).
            if (orig.is_apple10) {
                const bool expect_hw = (mm_backend() == MmBackend::Metal4Mpp) &&
                                       strata::poly::metal_df2_batch_attn_adapt_ready();
                CHECK(strata::poly::metal_df2_ring_cow_enabled() == expect_hw);
            }
        } else if (cow_env == 0) {
            CHECK(!df2_ring_cow_flag_on());
            CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        }

        // In-process override = 0 disables df2_ring_cow cleanly.
        strata::poly::metal_df2_ring_cow_set_override(0);
        CHECK(!df2_ring_cow_flag_on());
        CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        strata::poly::metal_df2_ring_cow_set_override(-1);

        // Muse-Glimmer on apple10-pro-64g: INFO flags untouched (even with BCO split =0), bco_cold_prefix_split OFF,
        // and #1980 df2_ring_cow remains ON.
        set_metal_muse_glimmer_override_for_test(1);
        CHECK(format_metal_info_auto_flags() == kExpectedProMuseInfo);
        CHECK(format_metal_info_auto_flags_for_bco_env(nullptr) == kExpectedProMuseInfo);
        CHECK(format_metal_info_auto_flags_for_bco_env("0") == kExpectedProMuseInfo);
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, metal_tier_defaults_now()));
        CHECK(!metal_bco_cold_prefix_split_enabled_now(nullptr));
        CHECK(metal_bco_cold_prefix_split_enabled_now("1"));
        if (cow_env < 0) {
            CHECK(df2_ring_cow_flag_on());
            if (orig.is_apple10) {
                const bool expect_hw = (mm_backend() == MmBackend::Metal4Mpp) &&
                                       strata::poly::metal_df2_batch_attn_adapt_ready();
                CHECK(strata::poly::metal_df2_ring_cow_enabled() == expect_hw);
            }
        } else if (cow_env == 0) {
            CHECK(!df2_ring_cow_flag_on());
            CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        }
        set_metal_muse_glimmer_override_for_test(0);

        // STRATA_METAL_FORCE_M3=1 suppresses INFO auto flags, apple10-pro-64g default bco_cold_prefix_split
        // (preserving explicit =1 opt-in), and metal_df2_ring_cow_enabled() (even override=1).
        set_metal_force_m3_override_for_test(1);
        CHECK(format_metal_info_auto_flags().empty());
        CHECK(format_metal_info_auto_flags_for_bco_env(nullptr).empty());
        CHECK(format_metal_info_auto_flags_for_bco_env("1").empty());
        CHECK(!metal_bco_cold_prefix_split_enabled_now(nullptr));
        CHECK(!metal_bco_cold_prefix_split_enabled_now(""));
        CHECK(metal_bco_cold_prefix_split_enabled_now("1"));
        CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        strata::poly::metal_df2_ring_cow_set_override(1);
        CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        strata::poly::metal_df2_ring_cow_set_override(-1);
        set_metal_force_m3_override_for_test(0);

        // STRATA_METAL_AUTOTUNE=0 rolls back INFO auto flags, bco_cold_prefix_split, and df2_ring_cow.
        set_metal_autotune_override_for_test(0);
        CHECK(format_metal_info_auto_flags().empty());
        CHECK(format_metal_info_auto_flags_for_bco_env(nullptr).empty());
        CHECK(!metal_bco_cold_prefix_split_enabled_for_env(nullptr, metal_tier_defaults_now()));
        CHECK(!metal_bco_cold_prefix_split_enabled_now(nullptr));
        CHECK(metal_bco_cold_prefix_split_enabled_now("1"));
        if (cow_env < 0) {
            CHECK(!df2_ring_cow_flag_on());
            CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        }
        set_metal_autotune_override_for_test(1);
    }

    // Pure Metal 3 16 GiB streaming tiers (apple9-m4-16g, apple10-m5-16g) keep bco_cold_prefix_split ON under FORCE_M3=1.
    for (const MetalHwTopo& t16 : {make_topo(false, false, 16, 10, 16), make_topo(true, false, 17, 8, 16)}) {
        set_hw_topo_override_for_test(&t16);
        set_metal_autotune_override_for_test(1);
        set_metal_muse_glimmer_override_for_test(0);
        set_metal_force_m3_override_for_test(1);
        CHECK(metal_bco_cold_prefix_split_enabled_now(nullptr));
        CHECK(!metal_bco_cold_prefix_split_enabled_now("0"));
        set_metal_force_m3_override_for_test(0);
    }

    // Ultra non-Muse INFO flags remain unchanged (even with BCO split =0).
    set_hw_topo_override_for_test(&ultra_64c_256g);
    set_metal_autotune_override_for_test(1);
    set_metal_force_m3_override_for_test(0);
    set_metal_muse_glimmer_override_for_test(0);
    CHECK(format_metal_info_auto_flags() == kExpectedUltraNonMuseInfo);
    CHECK(format_metal_info_auto_flags_for_bco_env(nullptr) == kExpectedUltraNonMuseInfo);
    CHECK(format_metal_info_auto_flags_for_bco_env("0") == kExpectedUltraNonMuseInfo);
    if (cow_env < 0) CHECK(df2_ring_cow_flag_on());

    // Unmeasured tiers keep INFO auto flags empty and df2_ring_cow OFF dynamically.
    for (const MetalHwTopo& t : non_pro_non_ultra) {
        set_hw_topo_override_for_test(&t);
        CHECK(format_metal_info_auto_flags().empty());
        if (cow_env < 0) {
            CHECK(!df2_ring_cow_flag_on());
            CHECK(!strata::poly::metal_df2_ring_cow_enabled());
        }
    }

    strata::poly::metal_df2_ring_cow_set_override(-1);
    set_metal_muse_glimmer_override_for_test(-1);
    set_metal_force_m3_override_for_test(-1);
    set_metal_autotune_override_for_test(-1);
    set_hw_topo_override_for_test(nullptr);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
}

int main() {
    test_live_iokit_probe();
    test_closed_form_equations();
    test_autotune_env_and_precedence();
    test_force_m3_env_and_override();
    test_full_mac_matrix();
    test_gpu_cores_env_parsing();
    test_topo_default_prompt_batch();
    test_large_prompt_batch_scratch_whitelist();
    test_serve_warmup_env();
    test_a10_step_wave_and_widem_verify_gates();
    test_is_apple9_m4_tier_matrix();
    test_gate1_tier_defaults_matrix();
    test_apple9_m4_phase4_dynamic_override_and_rollback();
    test_apple10_phase4b_tier_defaults_and_rollback();
    test_apple10_m5_16g_tier_matrix();
    test_metal3_q8k8_simt_fallback();
    test_metal_tier_precision_flags_and_log();
    test_two_layer_option_a_and_leak_seals();
    test_fast_load_auto_tier_matrix();
    test_planar_moe_n16_policy_matrix();
    test_metal3_broad_capability_decoupling();
    test_qsa_nvfp4_pfx_f16_policy_matrix();
    test_apple9_m4_16g_flat_prefill_bco_grad_matrix();
    test_metal_bco_cold_prefix_split_env_resolver();
    test_apple9_m3_24g_agg_window_and_grow_fast_load_whitelist();
    test_metal3_wave1_compute_graduation_and_m4_isolation();
    test_apple10_pro_64g_b64_widem_serve_warmup_graduation();
    test_apple10_ultra_harvest_3switch_defaults();
    test_apple10_ultra_0env_graduation();
    test_apple10_ultra_ul_prefill_drain_decode_whitelist();
    test_uma_active_kv_reclaim_tier_matrix();
    test_apple10_pro_64g_kv_cow_and_dense_nvfp4_graduation();
    test_muse_q4k_n16_proposal2_picker_tier_matrix();
    test_apple10_pro_64g_qwen4_4sw_graduation();
    test_gdn_conv_adjoint_fused_tier_matrix();
    test_apple9_m3_24g_hk_flat_and_m3_ops_opt_graduation();
    test_linear_guess_slope_bounds_tier_matrix();
    test_apple10_ultra_qsa_decode_v4_whitelist();
    test_apple10_ultra_verify_cb_chunk_policy();
    test_apple10_pro_64g_w4_prefill_harvest();
    test_apple10_ultra_routeB_burst_tree16_whitelist();
    test_apple10_verified_mtl4_default_and_rollback();
    test_apple10_ultra_gdn_lazy_commit_policy();
    test_df2_head_slice_2seg_whitelist();
    test_apple10_pro_64g_df2_screen_slice_whitelist();
    test_orthogonal_ram_band_memory_and_compute_layers();
    test_df2_q4_mma32_r16_whitelist();
    test_apple9_m3_24g_lowbit_mma256_whitelist();
    test_apple9_m3_24g_iq3_mma_tier_and_dispatch();
    test_apple10_pro_64g_df2_ring_planar_ul_drain_whitelist();
    test_apple10_pro_64g_moe_v2_and_q6n8_smallm_whitelist();
    test_muse_batch_df2_caps_tier_matrix();
    test_apple10_pro_64g_muse_df2_ring_cow_whitelist();
    test_apple10_pro_64g_coal_df2_cow_graduation();
    if (g_fail != 0) {
        std::fprintf(stderr, "hw_topo_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("hw_topo_test: OK\n");
    return 0;
}
