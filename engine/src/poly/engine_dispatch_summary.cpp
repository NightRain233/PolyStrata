// src/poly/engine_dispatch_summary.cpp - Engine dispatch telemetry and active kernel path summary.
#include "engine.hpp"
#include "bf16_tc_decode.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_sm120_solo_decode_policy.hpp"
#include "gr_norm_q8_policy.hpp"
#include "poly_env.hpp"
#include "runtime.hpp"
#include "ttrace.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "canon_wkey.hpp"
#include "dense_tc.hpp"
#include "hc_fp8.hpp"
#include "moe_grouped.hpp"
#include "prefill_q8_gemm.hpp"
#endif
#if defined(STRATA_GPU_METAL)
#include "kv_cold_io_pool.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/metal_repack.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/moe_mpp.hpp"
#include "../../metal/src/poly/moe_mpp_a10.hpp"
#include "../../metal/src/poly/muse_attn_batch_a10.hpp"
#include "../../metal/src/poly/quantized.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

void Engine::collect_arch_dispatch_paths(std::vector<DispatchPathState>& paths) const {
    GrNormQ8DispatchInputs in{};
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(__HIPCC__)
    in.is_cuda = true;
    in.enabled_by_env = gr_norm_q8_fused_enabled();
    in.is_qwen4 = false;
#else
    in.is_cuda = false;
#endif
    paths.push_back(evaluate_gr_norm_q8_dispatch(in));
}

DispatchSummary Engine::collect_dispatch_summary(int batch_slots) {
    DispatchSummary ds{};
#if defined(STRATA_GPU_METAL)
    ds.backend = "metal";
    const auto& topo = metal_detail::hw_topo();
    ds.device = topo.device_name;
    if (ds.device.empty()) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) ds.device = prop.name;
    }
    ds.autotune_enabled = opt_.metal_optimize && metal_detail::metal_autotune_enabled();
    ds.autotune_tier = metal_detail::metal_tier_profile_name(topo, ds.autotune_enabled);
    ds.gpu_cores = topo.gpu_cores;
    ds.gpu_gen = topo.gpu_gen;
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    ds.backend = "hip";
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) ds.device = prop.name;
    }
    ds.autotune_enabled = false;
    ds.autotune_tier = "default";
#elif defined(STRATA_GPU_SYCL)
    ds.backend = "sycl";
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) ds.device = prop.name;
    }
    ds.autotune_enabled = false;
    ds.autotune_tier = "default";
#else
    ds.backend = "cuda";
    {
        const cuda_detail::CudaHwTopo& topo = cuda_detail::cuda_hw_topo(device_);
        ds.device = topo.device_name;
        if (ds.device.empty()) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) ds.device = prop.name;
        }
        size_t cur_free = 0, cur_total = 0;
        if (cudaMemGetInfo(&cur_free, &cur_total) != cudaSuccess) {
            (void) cudaGetLastError();
            cur_free = 0;
        }
        cuda_detail::CudaTierContext ctx{};
        ctx.all_cached = all_cached();
        ctx.split = cuda_detail::is_cuda_multi_gpu(split_, opt_.expert_gpu);
        ctx.dump = opt_.dump;
        ctx.kv_nvfp4 = (opt_.kv_format == KvFmt::kNvfp4);
        ctx.kv_block_cache = (opt_.kv_block_cache > 0 || kv_staged_);
        ctx.hc_fp8 = hc_fp8_on_;
        ctx.ple_direct = ple_direct_active();
        const MetaValue* ds_arch = gg_ ? gg_->get("general.architecture") : nullptr;
        ctx.is_muse_glimmer = ds_arch && (ds_arch->s == "muse-glimmer" || ds_arch->s == "muse_glimmer");
        ctx.batch = opt_.batch;
        ctx.free_vram_bytes = static_cast<uint64_t>(cur_free);
        ds.autotune_enabled = cuda_detail::cuda_autotune_enabled();
        ds.autotune_tier = cuda_detail::cuda_tier_profile_name(topo, ctx, ds.autotune_enabled,
                                                               cuda_detail::cuda_win8g_low_ram_enabled());
        ds.gpu_cores = topo.sm_count;
        ds.gpu_gen = topo.sm_major * 10 + topo.sm_minor;
    }
#endif
    ds.cached_experts = cached_experts();
    ds.total_experts = total_experts();
    ds.all_cached = (ds.total_experts == 0 || ds.cached_experts >= ds.total_experts);
    ds.batch_slots = batch_slots;

    auto join_detail = [](std::string& dst, const char* part) {
        if (!part || !*part) return;
        if (!dst.empty()) dst.push_back(',');
        dst += part;
    };

    // 1. graphs
    {
        DispatchPathState st{};
        st.name = "graphs";
        st.active = opt_.graphs && !opt_.dump;
        if (st.active) {
            st.reason = "ok";
        } else if (opt_.dump) {
            st.reason = "disabled_by_option";
            st.detail = "dump";
            st.is_downgrade = true;
        } else {
            st.reason = "disabled_by_no_graphs";
            st.is_downgrade = true;
        }
        ds.paths.push_back(std::move(st));
    }

    // 2. icb
    {
        DispatchPathState st{};
        st.name = "icb";
#if defined(STRATA_GPU_METAL)
        const bool icb_env_off =
            !strata::poly::env::env_flag_default("STRATA_METAL_ICB", true, strata::poly::env::BoolParse::NonZeroFirst);
        const bool prof_off = gpu::metal::prof_level() >= 2;
        if (!opt_.graphs) {
            st.reason = "disabled_by_no_graphs";
            st.is_downgrade = true;
        } else if (opt_.dump || !opt_.metal_optimize) {
            st.reason = "disabled_by_option";
            st.is_downgrade = true;
        } else if (icb_env_off) {
            st.reason = "disabled_by_env";
            st.is_downgrade = true;
        } else if (prof_off) {
            st.reason = "disabled_by_prof";
            st.is_downgrade = true;
        } else {
            st.active = true;
            st.reason = "ok";
        }
#else
        st.reason = "unsupported_backend";
#endif
        ds.paths.push_back(std::move(st));
    }

    // 3. doorbell
    {
        DispatchPathState st{};
        st.name = "doorbell";
        const bool bell1 = bell_on(1);
        bool bell2 = false;
        if (opt_.batch > 0 || batch_slots > 0) {
            struct InStepGuard {
                bool& flag;
                bool prev;
                explicit InStepGuard(bool& f) noexcept : flag(f), prev(f) { flag = true; }
                ~InStepGuard() noexcept { flag = prev; }
            } in_step_guard(in_step_);
            bell2 = bell_on(2);
        }
        st.active = bell1 || bell2;
        if (st.active) {
            st.reason = "ok";
            if (bell1 && bell2) st.detail = "solo+batch";
            else if (bell1) st.detail = "solo";
            else st.detail = "batch";
        } else {
#if defined(STRATA_GPU_SYCL)
            st.reason = "unsupported_backend";
#elif defined(STRATA_GPU_METAL)
            const bool bell_env_off = metal_detail::parse_optional_bool_env("STRATA_METAL_BELL") == 0;
            const char* pool_bell = pool_ ? strata::poly::env::env_str("STRATA_POLY_BELL") : nullptr;
            if (ds.all_cached || all_cached()) {
                st.reason = "all_cached";
            } else if (split_) {
                st.reason = "split_gpu";
                st.is_downgrade = true;
            } else if (opt_.dump || !opt_.metal_optimize) {
                st.reason = "disabled_by_option";
                st.is_downgrade = true;
            } else if (bell_env_off ||
                       (pool_bell && std::strcmp(pool_bell, "nopool") == 0)) {
                st.reason = "disabled_by_env";
                st.is_downgrade = true;
            } else if (gpu::metal::prof_level() >= 2) {
                st.reason = "disabled_by_prof";
                st.is_downgrade = true;
            } else if (!metal_bell_cache_ok()) {
                st.reason = "cache_floor_not_met";
                st.is_downgrade = true;
            } else if (!bell1 && metal_bell_adapt_active_ && !metal_bell_adapt_.bell_enabled) {
                st.reason = "adaptive_cold_streaming";
                st.is_downgrade = false;
            } else {
                st.reason = "ineligible";
                st.is_downgrade = true;
            }
#else
            const char* lb = strata::poly::env::env_str("CUDA_LAUNCH_BLOCKING");
            const char* pool_bell = pool_ ? strata::poly::env::env_str("STRATA_POLY_BELL") : nullptr;
            if (ds.all_cached || all_cached() || (!bell_retain_ && started_all_cached_)) {
                st.reason = "all_cached";
            } else if (split_ && !split_elastic_) {
                st.reason = "split_gpu";
                st.is_downgrade = true;
            } else if (opt_.dump) {
                st.reason = "disabled_by_option";
                st.is_downgrade = true;
            } else if ((lb && *lb && std::strcmp(lb, "0") != 0) ||
                       (pool_bell && std::strcmp(pool_bell, "nopool") == 0)) {
                st.reason = "disabled_by_env";
                st.is_downgrade = true;
            } else {
                st.reason = "ineligible";
                st.is_downgrade = true;
            }
#endif
        }
        ds.paths.push_back(std::move(st));
    }

    // 4. dual_queue_overlap
    {
        DispatchPathState st{};
        st.name = "dual_queue_overlap";
#if defined(STRATA_GPU_METAL)
        const bool batch_ov = metal_batch_overlap_enabled();
        const char* qsa_ov_raw = strata::poly::env::env_nonempty_str("STRATA_METAL_QSA_HK_QKV_OVERLAP");
        const bool qsa_ov = qsa_ov_raw
                                ? parse_qsa_hk_qkv_overlap_env(qsa_ov_raw)
                                : metal_detail::metal_tier_defaults_now().qsa_hk_qkv_overlap;
        const bool tree16_ov = strata::poly::env::env_flag_default("STRATA_METAL_TREE16_OVERLAP", false, strata::poly::env::BoolParse::OneFirst);
        if (batch_ov) join_detail(st.detail, "batch_overlap");
        if (qsa_ov) join_detail(st.detail, "qsa_hk_qkv_overlap");
        if (tree16_ov) join_detail(st.detail, "tree16_overlap");
        st.active = batch_ov || qsa_ov || tree16_ov;
        st.reason = st.active ? "ok" : "disabled_by_env";
#elif defined(STRATA_GPU_SYCL)
        st.reason = "unsupported_backend";
#else
#if defined(STRATA_POLY_HIP_F16_WMMA)
        const bool has_side = (side_st_ != nullptr);
#else
        const bool has_side = (side_st_ != nullptr) && cuda_shexp_side_overlap_enabled();
#endif
        const bool defer_save = cuda_agg_defer_save_enabled();
        if (has_side) join_detail(st.detail, "side_stream");
        if (defer_save) join_detail(st.detail, "agg_defer_save");
        st.active = has_side || defer_save;
        st.reason = st.active ? "ok" : "ineligible";
#endif
        ds.paths.push_back(std::move(st));
    }

    // 5. dflash2
    {
        DispatchPathState st{};
        st.name = "dflash2";
        if (guesses_at_once() && !is_dmtp_active()) {
            st.active = true;
            st.reason = "ok";
        } else if (is_dmtp_active()) {
            st.reason = "dmtp_active";
            st.detail = "dmtp";
        } else if (drafts()) {
            st.reason = "mtp_only";
        } else {
            st.reason = "no_drafter";
        }
        ds.paths.push_back(std::move(st));
    }

    // 6. batch_df2
    {
        DispatchPathState st{};
        st.name = "batch_df2";
        const bool bdf2 = batch_df2_active() || steps_windows();
        if (bdf2) {
            st.active = true;
            st.reason = "ok";
            st.detail = steps_windows() ? "step_windows" : "step_batch";
        } else if (opt_.batch <= 0 && batch_slots <= 0) {
            st.reason = "no_batch";
        } else if (split_ || next_) {
            st.reason = "split_gpu";
            st.is_downgrade = true;
        } else if (!drafts() || (!guesses_at_once() && !has_own_blocks())) {
            st.reason = "no_dflash2";
        } else {
            st.reason = "disabled_by_env";
        }
        ds.paths.push_back(std::move(st));
    }

    // 7. batch_mtp
    {
        DispatchPathState st{};
        st.name = "batch_mtp";
        if (steps_guesses()) {
            st.active = true;
            st.reason = "ok";
            st.detail = "k=" + std::to_string(batch_mtp_chain_k());
        } else if (opt_.batch <= 0 && batch_slots <= 0) {
            st.reason = "no_batch";
        } else if (!batch_mtp_enabled()) {
            st.reason = "disabled_by_option";
        } else if (split_ || next_) {
            st.reason = "split_gpu";
            st.is_downgrade = true;
        } else if (!drafts()) {
            st.reason = "no_draft_block";
        } else {
            st.reason = "ineligible";
            st.is_downgrade = true;
        }
        ds.paths.push_back(std::move(st));
    }

    // 8. kv_cow
    {
        DispatchPathState st{};
        st.name = "kv_cow";
        const bool kv2 = supports_kv_cow_prefix();
        const bool bkv = supports_cow_prefix();
        if (kv2 || bkv) {
            st.active = true;
            st.reason = "ok";
            if (kv2) join_detail(st.detail, "2seg");
            if (bkv) join_detail(st.detail, "basinkv_cow");
        } else {
#if defined(STRATA_GPU_METAL)
            const char* park = strata::poly::env::env_str("STRATA_PARK_VRAM_MIB");
            const bool park_zero = (park != nullptr && park[0] == '0' && park[1] == '\0');
            const MetaValue* cow_arch = gg_ ? gg_->get("general.architecture") : nullptr;
            const bool is_muse_glimmer =
                cow_arch && (cow_arch->s == "muse-glimmer" || cow_arch->s == "muse_glimmer");
            if (is_muse_glimmer) {
                if (!park_zero && poly::metal_muse_kv_cow_flag_on()) {
                    st.reason = "ineligible";
                    st.is_downgrade = true;
                } else {
                    st.reason = "disabled_by_env";
                }
            } else {
                const char* v = strata::poly::env::env_nonempty_str("STRATA_METAL_KV_COW");
                const bool env_set = (v != nullptr);
                const bool env_on = !park_zero && env_set && std::strcmp(v, "1") == 0;
                const bool tier_on = !park_zero && !env_set &&
                                     !metal_detail::metal_force_m3_enabled() &&
                                     metal_detail::metal_tier_defaults_now().metal_kv_cow;
                if (env_on) {
                    st.reason = "ineligible";
                    st.is_downgrade = true;
                } else if (tier_on) {
                    st.reason = "ineligible";
                    st.is_downgrade = false;
                } else {
                    st.reason = "disabled_by_env";
                }
            }
#elif defined(STRATA_USE_HIP) || defined(STRATA_GPU_SYCL)
            st.reason = "unsupported_backend";
#else
            const char* park = strata::poly::env::env_str("STRATA_PARK_VRAM_MIB");
            const bool park_zero = (park != nullptr && park[0] == '0' && park[1] == '\0');
            const MetaValue* cow_arch = gg_ ? gg_->get("general.architecture") : nullptr;
            const bool is_muse_glimmer =
                cow_arch && (cow_arch->s == "muse-glimmer" || cow_arch->s == "muse_glimmer");
            const char* v = is_muse_glimmer
                                ? strata::poly::env::env_nonempty_str("STRATA_POLY_MUSE_KV_COW")
                                : strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_KV_COW");
            const bool env_set = (v != nullptr);
            const bool env_on = !park_zero && env_set && std::strcmp(v, "1") == 0;
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
            const auto td = cuda_detail::active_cuda_tier_defaults();
            const bool tier_on = !park_zero && !env_set && (is_muse_glimmer ? td.muse_kv_cow : td.cuda_kv_cow);
#else
            const bool tier_on = false;
#endif
            if (env_on) {
                st.reason = "ineligible";
                st.is_downgrade = true;
            } else if (tier_on) {
                st.reason = "ineligible";
                st.is_downgrade = false;
            } else {
                st.reason = "disabled_by_env";
            }
#endif
        }
        ds.paths.push_back(std::move(st));
    }

    // 8b. state_arena
    {
        DispatchPathState st{};
        st.name = "state_arena";
        const StateArenaTelemetry sa = state_arena_telemetry();
        st.active = (sa.tier == "vram_cow" || sa.tier == "host_ram");
        st.reason = sa.tier;
        if (sa.vram_park_mib > 0) {
            const std::string s = "park_vram_mib=" + std::to_string(sa.vram_park_mib);
            join_detail(st.detail, s.c_str());
        } else if (sa.tier == "host_ram") {
            join_detail(st.detail, "park_vram_mib=0");
        }
        ds.paths.push_back(std::move(st));
    }

    // 9. hybrid_tc
    {
        DispatchPathState st{};
        st.name = "hybrid_tc";
#if defined(STRATA_GPU_METAL)
        const bool da10 = poly::metal_dense_a10_enabled();
        const bool pa10 = metal_detail::metal_prefill_a10_enabled();
        const bool mpp = metal_detail::moe_mpp_enabled() || poly::metal_moe_mpp_a10_enabled();
        if (da10) join_detail(st.detail, "dense_a10");
        if (pa10) join_detail(st.detail, "prefill_a10");
        if (mpp) join_detail(st.detail, "moe_mpp");
        st.active = da10 || pa10 || mpp;
        if (st.active) {
            st.reason = "ok";
        } else if (!topo.is_apple10) {
            st.reason = "ineligible";
        } else {
            st.reason = "disabled_by_env";
        }
#elif defined(STRATA_GPU_SYCL)
        st.reason = "unsupported_backend";
#else
        if (is_pre_sm80()) {
            st.reason = "pre_sm80";
            st.is_downgrade = true;
        } else {
            const bool dtc =
                dense_tc_ != nullptr &&
                dense_tc_->supported(kTypeBF16, 256, 256, std::max(32, DenseTc::min_rows()));
            const bool bf16_dec = cuda_bf16_tc_decode_enabled();
            const bool mfused = poly_moe_fused_enabled();
            const bool mtiled = poly_moe_fused_tiled_enabled();
            const bool hcup = hc_fp8::up_tc_enabled();
            const bool q8w = prefill_q8::q8p_wide_tc_enabled();
            if (dtc) join_detail(st.detail, "dense_tc");
            if (bf16_dec) join_detail(st.detail, "bf16_tc_decode");
            if (mfused) join_detail(st.detail, "moe_fused");
            if (mtiled) join_detail(st.detail, "moe_tiled");
            if (hcup) join_detail(st.detail, "hc_fp8_up_tc");
            if (q8w) join_detail(st.detail, "q8p_wide_tc");
            st.active = dtc || bf16_dec || mfused || mtiled || hcup || q8w;
            st.reason = st.active ? "ok" : "disabled_by_env";
        }
#endif
        ds.paths.push_back(std::move(st));
    }

    // 10. planar_repack
    {
        DispatchPathState st{};
        st.name = "planar_repack";
#if defined(STRATA_GPU_METAL)
        const int q8k8 = poly::metal_planar_q8_k8_mode();
        const int q6k = poly::metal_planar_q6k_mode();
        const bool n16_req = poly::metal_planar_moe_n16_flag_on();
        const bool head_n16_req = poly::metal_head_q6k_n16_flag_on();
        bool any_q6_moe = false;
        bool any_n16_moe = false;
        for (const Layer& L : layers_) {
            if (L.planar_q6_n8) any_q6_moe = true;
            if (L.planar_moe_n16) any_n16_moe = true;
        }
        const bool q8k8_active = (q8k8 != kPlanarQ8K8Off) && opt_.metal_optimize && opt_.dense_requant.empty();
        const bool any_active =
            output_planar_q6_n8_ || output_planar_q6_n16_ || any_q6_moe || any_n16_moe || q8k8_active;
        const bool any_requested =
            q8k8 != kPlanarQ8K8Off || q6k != kPlanarQ6KOff || n16_req || head_n16_req;
        if (q8k8 != kPlanarQ8K8Off) {
            const std::string s = "q8_k8=" + std::to_string(q8k8);
            join_detail(st.detail, s.c_str());
        }
        if (q6k != kPlanarQ6KOff) {
            const std::string s = "q6k=" + std::to_string(q6k);
            join_detail(st.detail, s.c_str());
        }
        if (n16_req) join_detail(st.detail, "planar_moe_n16=1");
        if (head_n16_req) join_detail(st.detail, "head_q6k_n16=1");
        if (output_planar_q6_n16_) join_detail(st.detail, "out_q6_n16");
        else if (output_planar_q6_n8_) join_detail(st.detail, "out_q6");
        if (any_q6_moe) join_detail(st.detail, "moe_q6");
        if (any_n16_moe) join_detail(st.detail, "moe_n16");
        if (any_active) {
            st.active = true;
            st.reason = "ok";
        } else if (!any_requested) {
            st.reason = "disabled_by_env";
        } else if (!opt_.metal_optimize) {
            st.reason = "disabled_by_option";
            st.is_downgrade = true;
        } else if (!opt_.dense_requant.empty()) {
            st.reason = "excluded_by_dense_requant";
            st.is_downgrade = true;
        } else if (((q6k & kPlanarQ6KMoe) != 0 || n16_req) && !ds.all_cached) {
            st.reason = "excluded_by_not_all_cached";
            st.is_downgrade = true;
        } else {
            st.reason = "ineligible";
            st.is_downgrade = true;
        }
#elif defined(STRATA_GPU_SYCL)
        st.reason = "unsupported_backend";
#else
        bool any_mxfp8 = false;
        for (const Layer& L : layers_) {
            if (L.mxfp8_slots) {
                any_mxfp8 = true;
                break;
            }
        }
        const bool q8p = prefill_q8::q8_planes_enabled();
        if (any_mxfp8) join_detail(st.detail, "mxfp8_slots");
        if (q8p) join_detail(st.detail, "q8_planes");
        st.active = any_mxfp8 || q8p;
        st.reason = st.active ? "ok" : "disabled_by_env";
#endif
        ds.paths.push_back(std::move(st));
    }

    // 11. moe_agg
    {
        DispatchPathState st{};
        st.name = "moe_agg";
#if defined(STRATA_GPU_METAL)
        MetalMoeAggDispatchInputs in{};
        in.total_experts = ds.total_experts;
        in.supports_moe_agg = supports_moe_agg();
        in.opt_moe_agg = opt_.moe_agg;
        const bool agg_env_set = (strata::poly::env::env_nonempty_str("STRATA_METAL_MOE_AGG") != nullptr);
        in.explicit_req = (agg_env_set || opt_.moe_agg_explicit) && opt_.moe_agg;
        in.opt_dump = opt_.dump;
        in.split_gpu = (split_ || next_ != nullptr);
        in.reads_by_layer = reads_by_layer();
        in.mm_rows_ok = mm_rows_active(n_embd_) && mm_rows_active(n_ff_exp_) && (n_embd_ % 64 == 0);
        const bool mq_avail = (mq_ != nullptr) || metal_moe_mmq_deferred_.load(std::memory_order_acquire);
        in.has_mmq = (moe_tiles_ && mq_avail);
        in.read_rows_gt_rows = (read_rows_ > rows_);
        in.all_cached = ds.all_cached;
        st = evaluate_metal_moe_agg_dispatch(in);
#elif defined(STRATA_USE_HIP) || defined(STRATA_GPU_SYCL)
        st.reason = "unsupported_backend";
#else
        if (!cuda_moe_agg_enabled_) {
            st.reason = "disabled_by_env";
        } else if (ds.total_experts == 0 || !supports_moe_agg()) {
            st.reason = "ineligible";
            st.is_downgrade = true;
        } else if (split_ || next_) {
            st.reason = "split_gpu";
            st.is_downgrade = true;
        } else if (opt_.dump) {
            st.reason = "disabled_by_option";
            st.detail = "dump";
            st.is_downgrade = true;
        } else if (!moe_tiles_ || !vmm_) {
            st.reason = !vmm_ ? "no_vmm_or_grow" : "ineligible";
            st.detail = !vmm_ ? "no_vmm" : "no_mmq";
            st.is_downgrade = true;
        } else {
            st.active = true;
            st.reason = "ok";
        }
#endif
        ds.paths.push_back(std::move(st));
    }

    // 12. bco
    {
        BcoDispatchInputs in{};
        in.has_batch = (opt_.batch > 0 || batch_slots > 0);
        in.co_reads_ok = co_reads();
        in.split_gpu = (next_ != nullptr || split_);
        in.reads_by_layer_ok = reads_by_layer();
#if defined(STRATA_GPU_METAL)
        const char* wr_raw = strata::poly::env::env_str("STRATA_POLY_BCO_WARM_RESUME");
        in.warm_resume_req = (metal_detail::parse_optional_bool_str(wr_raw) == 1);
        in.warm_resume_active = metal_detail::metal_bco_warm_resume_enabled_for_env(wr_raw);
#else
        const char* wr_raw = strata::poly::env::env_nonempty_str("STRATA_POLY_BCO_WARM_RESUME");
        const bool wr_env_set = (wr_raw != nullptr);
        in.warm_resume_req = wr_env_set && parse_ttrace_bool_env(wr_raw);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        in.warm_resume_active =
            wr_env_set ? in.warm_resume_req : cuda_detail::active_cuda_tier_defaults().bco_warm_resume;
#else
        in.warm_resume_active = in.warm_resume_req;
#endif
#endif
#if defined(STRATA_GPU_METAL)
        const int fuse_env = metal_detail::parse_optional_bool_env("STRATA_POLY_BCO_FUSE_FIRST_STEP");
        in.fuse_first_step_req = (fuse_env == 1);
        in.fuse_first_step_active =
            (fuse_env >= 0) ? (fuse_env != 0) : metal_detail::metal_tier_defaults_now().bco_fuse_first_step;
#else
        const char* fuse_raw = strata::poly::env::env_nonempty_str("STRATA_POLY_BCO_FUSE_FIRST_STEP");
        const bool fuse_env_set = (fuse_raw != nullptr);
        in.fuse_first_step_req = fuse_env_set && (fuse_raw[0] == '1');
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        in.fuse_first_step_active =
            fuse_env_set ? in.fuse_first_step_req : cuda_detail::active_cuda_tier_defaults().bco_fuse_first_step;
#else
        in.fuse_first_step_active = in.fuse_first_step_req;
#endif
#endif
        ds.paths.push_back(evaluate_bco_dispatch(in));
    }

    // 13. qsa_cow_fast
    {
        QsaCowFastDispatchInputs in{};
#if defined(STRATA_GPU_METAL)
        in.is_metal = true;
        in.kv_cow_active = supports_kv_cow_prefix();
        in.is_apple10 = topo.is_apple10;
        in.metal_optimize = opt_.metal_optimize && gpu::metal::optimize();
        const int cow_env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_COW");
        in.a10_cow_env_req = (cow_env == 1);
        in.a10_cow_tier_default = (cow_env < 0) && metal_detail::metal_tier_defaults_now().qsa_a10_cow;
        if (in.kv_cow_active) {
            in.a10_cow_active = metal_qsa_a10_cow_enabled();
            if (in.a10_cow_active) {
                in.a10_solo_cow_active = metal_qsa_a10_solo_cow_enabled();
            } else if ((in.a10_cow_env_req || in.a10_cow_tier_default) && in.is_apple10 && in.metal_optimize) {
                in.a10_fast_active = metal_qsa_a10_fast_enabled();
            }
        }
#else
        in.is_metal = false;
#endif
        ds.paths.push_back(evaluate_qsa_cow_fast_dispatch(in));
    }

    // 14+. Model-specific dispatch paths (e.g. Qwen4 gr_norm_q8_fused).
    collect_arch_dispatch_paths(ds.paths);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    // 15. CUDA Phase 4 static prerequisite / mutual-exclusion guards
    {
        const cuda_detail::CudaTierDefaults tier_d = cuda_detail::active_cuda_tier_defaults();
        {
            DispatchPathState st{};
            st.name = "cuda_indirect_graph";
            if (cuda_indirect_graph_enabled()) {
                st.active = true;
                st.reason = "ok";
            } else {
                st.reason = "disabled_by_env";
            }
            ds.paths.push_back(std::move(st));
        }
        {
            DispatchPathState st{};
            st.name = "cuda_step_r64_prereq";
            if (cuda_step_r64_active()) {
                st.active = true;
                st.reason = "ok";
            } else if (cuda_detail::cuda_step_r64_excluded_by_companions_env(tier_d)) {
                st.reason = "excluded_by_companion_env";
                st.detail = "wide_row_partner=0";
                st.is_downgrade = true;
            } else if (cuda_step_r64_enabled()) {
                st.reason = "ineligible";
            } else {
                st.reason = "disabled_by_env";
            }
            ds.paths.push_back(std::move(st));
        }
        {
            static constexpr const char* kFp16Env = "STRATA_POLY_IDX_POOL_FP16";
            const bool fp16_env_unset = (strata::poly::env::env_nonempty_str(kFp16Env) == nullptr);
            if (cuda_detail::cuda_idx_pool_fp16_excluded_by_tc_env(tier_d)) {
                DispatchPathState st{};
                st.name = "cuda_idx_pool_fp16";
                st.active = false;
                st.reason = "excluded_by_fp16_tc_off";
                st.detail = "STRATA_POLY_IDX_POOL_FP16_TC=0";
                st.is_downgrade = true;
                ds.paths.push_back(std::move(st));
            } else if ((tier_d.idx_pool_fp16 && fp16_env_unset && supports_kv_cow_prefix()) ||
                       cuda_detail::cuda_idx_pool_fp16_excluded_by_kv_cow_env(tier_d)) {
                DispatchPathState st{};
                st.name = "cuda_idx_pool_fp16";
                st.active = false;
                st.reason = "excluded_by_kv_cow";
                st.detail = "STRATA_POLY_CUDA_KV_COW=1";
                st.is_downgrade = true;
                ds.paths.push_back(std::move(st));
            }
        }
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__)
    {
        DispatchPathState st{};
        st.name = "gpu_topk";
        if (gpu_topk_enabled() && d_topk_ != nullptr && d_topk_part_ != nullptr) {
            st.active = true;
            st.reason = "ok";
        } else if (gpu_topk_enabled() && !split_ && !next_) {
            st.reason = "no_topk_buffers";
            st.is_downgrade = true;
        } else if (gpu_topk_enabled()) {
            st.reason = "split_gpu";
            st.is_downgrade = true;
        } else {
            st.reason = "disabled_by_env";
        }
        ds.paths.push_back(std::move(st));
    }
#endif

    return ds;
}

#if !defined(STRATA_GPU_METAL)
bool bco_in_pass_mark_active() noexcept {
    return bco_in_pass_mark_tri_env() == 1;
}
#endif

}  // namespace strata::poly
