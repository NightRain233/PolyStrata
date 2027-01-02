// metal/src/poly/hw_topo.cpp - IOKit AGXAccelerator topology probe and STRATA_METAL_AUTOTUNE policy.
#include "hw_topo.hpp"
#include "bco_in_pass_mark.hpp"
#include "pipeline_cache.hpp"
#include "poly_env.hpp"
#include "quantized.hpp"
#include "solo_tree16_leviathan.hpp"
#include "strata/gpu/metal.hpp"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>
#endif

namespace strata::poly::metal_detail {
namespace {

std::mutex g_topo_mu;
MetalHwTopo g_topo_override_storage;
std::atomic<const MetalHwTopo*> g_topo_override{nullptr};
std::atomic<int> g_autotune_override{-1};  // -1 = env, 0 = off, 1 = on
std::atomic<int> g_force_m3_override{-1};  // -1 = env, 0 = off, 1 = on
std::atomic<int> g_mtl4_override{-1};      // -1 = env, 0 = off, 1 = on
std::atomic<int> g_m3_broad_opt_override{-1}; // -1 = env, 0 = off, 1 = on
std::mutex g_muse_owner_mu;
std::vector<std::pair<const void*, bool>> g_muse_owners;
std::atomic<bool> g_muse_active{false};
std::atomic<int> g_muse_override{-1};      // -1 = owner stack, 0 = false, 1 = true
std::atomic<int> g_m5_decode_override{-1}; // -1 = env/auto, 0 = off, 1 = on
std::atomic<int> g_qsa_decode_v4_override{-1}; // -1 = tier policy, 0 = off, 1 = on

std::string lower_copy(const char* raw) {
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

#if defined(__APPLE__)
bool cf_to_int(CFTypeRef ref, int& out) noexcept {
    if (!ref) return false;
    const CFTypeID tid = CFGetTypeID(ref);
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v)) {
            out = static_cast<int>(v);
            return true;
        }
        return false;
    }
    if (tid == CFDataGetTypeID()) {
        auto data = static_cast<CFDataRef>(ref);
        const CFIndex len = CFDataGetLength(data);
        const UInt8* bytes = CFDataGetBytePtr(data);
        if (!bytes) return false;
        if (len == 4) {
            uint32_t v = 0;
            std::memcpy(&v, bytes, sizeof(v));
            out = static_cast<int>(v);
            return true;
        }
        if (len == 8) {
            uint64_t v = 0;
            std::memcpy(&v, bytes, sizeof(v));
            out = static_cast<int>(v);
            return true;
        }
    }
    return false;
}

bool cf_to_char(CFTypeRef ref, char& out) noexcept {
    if (!ref) return false;
    const CFTypeID tid = CFGetTypeID(ref);
    if (tid == CFStringGetTypeID()) {
        char buf[16]{};
        if (CFStringGetCString(static_cast<CFStringRef>(ref), buf, sizeof(buf), kCFStringEncodingUTF8) &&
            buf[0] != '\0') {
            out = buf[0];
            return true;
        }
        return false;
    }
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v) && v >= 32 && v <= 126) {
            out = static_cast<char>(v);
            return true;
        }
    }
    return false;
}

void probe_iokit_agx(MetalHwTopo& topo) noexcept {
    CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
    if (!match) return;
    io_iterator_t iter = 0;
#if defined(kIOMainPortDefault)
    const mach_port_t port = kIOMainPortDefault;
#else
    const mach_port_t port = 0;
#endif
    // IOServiceGetMatchingServices always consumes one reference to `match`.
    if (IOServiceGetMatchingServices(port, match, &iter) != KERN_SUCCESS) return;
    for (io_object_t svc = IOIteratorNext(iter); svc != 0; svc = IOIteratorNext(iter)) {
        bool got_cores = false;
        if (CFTypeRef cc = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) {
            int v = 0;
            if (cf_to_int(cc, v) && v > 0) {
                topo.gpu_cores = v;
                topo.from_iokit = true;
                got_cores = true;
            }
            CFRelease(cc);
        }
        if (CFTypeRef cfg =
                IORegistryEntryCreateCFProperty(svc, CFSTR("GPUConfigurationVariable"), kCFAllocatorDefault, 0)) {
            if (CFGetTypeID(cfg) == CFDictionaryGetTypeID()) {
                auto dict = static_cast<CFDictionaryRef>(cfg);
                int v = 0;
                if (cf_to_int(CFDictionaryGetValue(dict, CFSTR("num_mgpus")), v) && v > 0) topo.num_mgpus = v;
                if (cf_to_int(CFDictionaryGetValue(dict, CFSTR("num_gps")), v) && v > 0) topo.num_gps = v;
                if (cf_to_int(CFDictionaryGetValue(dict, CFSTR("gpu_gen")), v) && v > 0) topo.gpu_gen = v;
                char ch = '\0';
                if (cf_to_char(CFDictionaryGetValue(dict, CFSTR("gpu_var")), ch)) topo.gpu_var = ch;
            }
            CFRelease(cfg);
        }
        IOObjectRelease(svc);
        if (got_cores) break;
    }
    IOObjectRelease(iter);
}
#endif

MetalHwTopo probe_hw_topo() noexcept {
    MetalHwTopo topo{};
    try {
        gpu::DeviceProp prop{};
        if (gpu::get_device_properties(&prop, 0) == gpu::kSuccess) {
            topo.working_set_bytes = prop.totalGlobalMem;
            topo.is_apple10 = (std::strcmp(prop.gcnArchName, "apple10") == 0);
            topo.device_name = prop.name;
        }
        topo.is_apple11 = metal_device_supports_apple11();
#if defined(__APPLE__)
        {
            uint64_t mem = 0;
            size_t len = sizeof(mem);
            if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && len == sizeof(mem)) {
                topo.host_ram_bytes = mem;
            }
        }
        {
            int sme = 0;
            size_t len = sizeof(sme);
            if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &len, nullptr, 0) == 0 && len == sizeof(sme)) {
                topo.has_sme = (sme != 0);
            }
        }
        probe_iokit_agx(topo);
#endif
        int ov_cores = 0;
        try {
            ov_cores = parse_test_gpu_cores_env(std::getenv("STRATA_METAL_TEST_GPU_CORES"));
        } catch (...) {
            ov_cores = 0;
        }
        if (ov_cores > 0) {
            topo.gpu_cores = ov_cores;
            topo.from_iokit = false;
        } else if (topo.gpu_cores <= 0) {
            topo.gpu_cores = topo.is_apple10 ? 10 : 8;
            topo.from_iokit = false;
        }
    } catch (...) {
        if (topo.gpu_cores <= 0) {
            topo.gpu_cores = topo.is_apple10 ? 10 : 8;
            topo.from_iokit = false;
        }
    }
    return topo;
}

}  // namespace

int parse_test_gpu_cores_env(const char* raw) {
    if (!raw || !*raw) return 0;
    if (std::isspace(static_cast<unsigned char>(raw[0])) || raw[0] == '-' || raw[0] == '+') {
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_TEST_GPU_CORES (expected positive integer 1..512): ") + raw);
    }
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || parsed <= 0) {
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_TEST_GPU_CORES (expected positive integer 1..512): ") + raw);
    }
    return static_cast<int>(std::clamp<long long>(parsed, 1LL, 512LL));
}

bool parse_metal_autotune_env(const char* raw) {
    if (!raw || !*raw) return true;
    const std::string s = lower_copy(raw);
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto" || s == "refresh") return true;
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    throw std::runtime_error(
        std::string("invalid STRATA_METAL_AUTOTUNE (expected 0/1/off/on/auto/refresh): ") + raw);
}

bool metal_autotune_enabled() noexcept {
    const int ov = g_autotune_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() noexcept {
        try {
            return parse_metal_autotune_env(std::getenv("STRATA_METAL_AUTOTUNE"));
        } catch (...) {
            return false;
        }
    }();
    return env_on;
}

int parse_metal_serve_warmup_env(const char* raw) {
    if (!raw || !*raw) return -1;
    const std::string s = lower_copy(raw);
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto") return 1;
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    throw std::runtime_error(
        std::string("invalid STRATA_METAL_SERVE_WARMUP (expected 0/1/off/on/true/false/yes/no/auto): ") + raw);
}

bool metal_serve_warmup_enabled() noexcept {
    try {
        const int env = parse_metal_serve_warmup_env(std::getenv("STRATA_METAL_SERVE_WARMUP"));
        if (env >= 0) return env != 0;
    } catch (...) {
        return false;
    }
    return metal_autotune_enabled();
}

void metal_autotune_validate_env() {
    (void) parse_metal_autotune_env(std::getenv("STRATA_METAL_AUTOTUNE"));
    (void) parse_test_gpu_cores_env(std::getenv("STRATA_METAL_TEST_GPU_CORES"));
    (void) parse_metal_serve_warmup_env(std::getenv("STRATA_METAL_SERVE_WARMUP"));
}

void set_metal_autotune_override_for_test(int mode) {
    g_autotune_override.store(mode, std::memory_order_release);
}

bool metal_force_m3_enabled() noexcept {
    const int ov = g_force_m3_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = (parse_optional_bool_env("STRATA_METAL_FORCE_M3") == 1);
    return env_on;
}

void set_metal_force_m3_override_for_test(int mode) noexcept {
    g_force_m3_override.store(mode, std::memory_order_release);
}

bool metal_mtl4_tier_eligible(const MetalHwTopo& topo) noexcept {
    return is_apple10_verified_tier(topo);
}

bool metal_mtl4_enabled() noexcept {
    const MetalHwTopo& topo = hw_topo();
    if (!metal_mtl4_tier_eligible(topo) || metal_force_m3_enabled()) return false;
    const int ov = g_mtl4_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) {
        return ov != 0;
    }
    static const int env_mode = []() noexcept -> int {
        const char* raw = strata::poly::env::env_str("STRATA_METAL_MTL4");
        if (!raw || !*raw) return -1;
        auto eq = [raw](const char* lit) noexcept {
            for (size_t i = 0;; ++i) {
                unsigned char a = static_cast<unsigned char>(raw[i]);
                unsigned char b = static_cast<unsigned char>(lit[i]);
                if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                if (a != b) return false;
                if (b == 0) return true;
            }
        };
        if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
        if (eq("0") || eq("off") || eq("false") || eq("no")) return 0;
        std::fprintf(stderr,
                     "strata-poly: warning: unrecognized STRATA_METAL_MTL4='%s' "
                     "(expected 0/1/off/on/false/true/no/yes); treating as 0 (Metal 3)\n",
                     raw);
        return 0;
    }();
    if (env_mode >= 0) return env_mode != 0;
    return metal_autotune_enabled();
}

void set_metal_mtl4_override_for_test(int mode) noexcept {
    g_mtl4_override.store(mode, std::memory_order_release);
}

bool metal_m3_broad_opt_enabled() noexcept {
    const int ov = g_m3_broad_opt_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = (parse_optional_bool_env("STRATA_METAL_M3_BROAD_OPT") == 1);
    return env_on;
}

void set_metal_m3_broad_opt_override_for_test(int mode) noexcept {
    g_m3_broad_opt_override.store(mode, std::memory_order_release);
}

int parse_optional_bool_env(const char* name) noexcept {
    if (!name || !*name) return -1;
    return parse_optional_bool_str(std::getenv(name));
}

bool metal_prefill_fuse_enabled() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE");
    if (env >= 0) return env != 0;
    return metal_autotune_enabled();
}

void set_m5_decode_for_test(int mode) noexcept {
    g_m5_decode_override.store(mode, std::memory_order_release);
}

bool metal_m5_decode_enabled() noexcept {
    const int ov = g_m5_decode_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_M5_DECODE");
    if (env >= 0) return env != 0;
    return metal_autotune_enabled() && is_apple10_gen17(hw_topo());
}

const MetalHwTopo& hw_topo() noexcept {
    if (const MetalHwTopo* ov = g_topo_override.load(std::memory_order_acquire)) return *ov;
    static const MetalHwTopo base = probe_hw_topo();
    return base;
}

void set_hw_topo_override_for_test(const MetalHwTopo* topo) {
    std::lock_guard<std::mutex> lk(g_topo_mu);
    if (!topo) {
        g_topo_override.store(nullptr, std::memory_order_release);
    } else {
        g_topo_override_storage = *topo;
        g_topo_override.store(&g_topo_override_storage, std::memory_order_release);
    }
}

bool auto_moe_mpp(const MetalHwTopo& topo, bool optimize) noexcept {
    return optimize && is_apple10_gen17(topo) && metal_autotune_enabled();
}

void register_metal_muse_glimmer_owner(const void* owner, bool is_muse) noexcept {
    if (!owner) {
        g_muse_active.store(is_muse, std::memory_order_release);
        return;
    }
    try {
        std::lock_guard<std::mutex> lk(g_muse_owner_mu);
        for (auto it = g_muse_owners.begin(); it != g_muse_owners.end(); ++it) {
            if (it->first == owner) {
                g_muse_owners.erase(it);
                break;
            }
        }
        g_muse_owners.emplace_back(owner, is_muse);
        g_muse_active.store(is_muse, std::memory_order_release);
    } catch (...) {
        g_muse_active.store(is_muse, std::memory_order_release);
    }
}

void unregister_metal_muse_glimmer_owner(const void* owner) noexcept {
    if (!owner) return;
    try {
        std::lock_guard<std::mutex> lk(g_muse_owner_mu);
        for (auto it = g_muse_owners.begin(); it != g_muse_owners.end(); ++it) {
            if (it->first == owner) {
                g_muse_owners.erase(it);
                break;
            }
        }
        g_muse_active.store(g_muse_owners.empty() ? false : g_muse_owners.back().second,
                            std::memory_order_release);
    } catch (...) {
    }
}

bool find_metal_muse_glimmer_owner(const void* owner, bool& out) noexcept {
    if (!owner) return false;
    try {
        std::lock_guard<std::mutex> lk(g_muse_owner_mu);
        for (const auto& entry : g_muse_owners) {
            if (entry.first == owner) {
                out = entry.second;
                return true;
            }
        }
    } catch (...) {
    }
    return false;
}

bool metal_muse_glimmer_active() noexcept {
    const int ov = g_muse_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return g_muse_active.load(std::memory_order_acquire);
}

void set_metal_muse_glimmer_override_for_test(int mode) noexcept {
    g_muse_override.store(mode, std::memory_order_release);
}

namespace {

// ---- Layer 1 composable base helpers (architectural invariants only; zero SKU-fitted thresholds) ----

void apply_common_zero_vram(MetalTierDefaults& d) noexcept {
    d.skip_unused_mmq = true;
    d.qsa_topk_part_release = true;
    d.qsa_topk_decode_par = true;
    d.radix_tail_mark = true;
    d.fast_topp = true;
}

void apply_stream_zero_vram_base(MetalTierDefaults& d, bool is_non_a10_stream, uint64_t ram_bytes) noexcept {
    d.end_read_swap_reclaim = true;
    d.kv_cold_io_threads = 24;
    d.qsa_hk_qkv_overlap = true;
    d.stream_warmup_rounds = 4;
    d.step_bell = true;
    if (ram_bytes <= (uint64_t(24) << 30)) {
        d.df2_q4 = true;
        d.df2_cb_q4 = true;
    }
    if (is_non_a10_stream) {
        d.short_read_no_stage_max = 31;
        d.scratch_sized_regrow = true;
    }
}

void apply_metal3_highram_system_base(MetalTierDefaults& d) noexcept {
    // Load, Graph & Prefix Cache (runtime self-gated on all_cached / RAM headroom)
    d.fast_load_auto = true;
    d.full_graph = true;
    d.prefix_zero_copy = true;
    d.align_cache_every = true;

    // Pure-MSL-3 DFlash2 / GEMV decode helpers (zero matmul2d, zero is_apple10)
    d.df2_conv_vec = true;
    d.df2_kv_fp16 = true;
    d.df2_select_fast = true;
    d.bf16_gemv_wide = true;

    // Pure-MSL-3 Concurrent Batch DFlash2 + Mini-Tree Suite (keep batch_mini_tree_m = 5 safe default)
    d.batch_df2 = true;
    d.batch_adapt_budget = true;
    d.batch_df2_adapt_nd = true;
    d.batch_budget_waterfill = true;
    d.bco_fuse_first_step = true;
    d.bco_df2_taps = true;
    d.pack_head_batch = true;
    d.pack_qsa_par = true;
    d.copy_seq_batch = true;
    d.copy_seq_df2_batch = true;
    d.df2_attn_batch = true;
    d.batch_overlap = true;
    d.batch_mini_tree = true;
    d.batch_idx_seqs = true;
    d.batch_df2_in_prefill = true;
    d.batch_df2_single_in_prefill = true;
    d.pack_head_nvfp4 = true;
    d.pack_head_cow_par = true;
}

void apply_metal3_compute_opt(MetalTierDefaults& d) noexcept {
    d.m3_bf16_f16 = true;
    d.gdn_wy_m3 = true;
}

void apply_apple10_stream_compute(MetalTierDefaults& d) noexcept {
    // Zero-VRAM Apple10 Prefill Suite (keep prefill_a10_moe_mode at legacy 2)
    d.prefill_a10 = true;
    d.gr_prefill_i8 = true;
    d.gr_prefill_i8_v2 = true;
    d.gdn_v2_fp16_out = true;
    d.gdn_wy_v3 = true;
    d.qsa_prefill_v3 = true;
    d.qsa_prefill_v3_fast = true;
    d.qsa_score_v3 = true;
    d.qsa_score_v4 = true;
    d.dense_i8_splitk_small_n = true;

    // Zero-VRAM Apple10 Decode Suite (keep df2_compact_head = false on streaming)
    d.dense_a10 = true;
    d.dense_a10_pad_arrive = true;
    d.dense_a10_tn32_hoist = true;
    d.dense_a10_no_sk2_mode = 2;
    d.dense_a10_q6k_v2_mode = 1;
    d.dense_a10_bf16 = true;
    d.a10_small_n_mode = 3;
    d.gdn_a10_mode = 2;
    d.gdn_commit_v2 = true;
    d.gdn_a10_pad_head_done = true;
    d.qsa_a10_fast = true;
    d.qsa_a10_fexp = true;
    d.qsa_a10_merge_v2 = true;
    d.df2_compact_head = false;
}

void apply_apple10_highram_base(MetalTierDefaults& d) noexcept {
    apply_metal3_highram_system_base(d);
    apply_apple10_stream_compute(d);

    // Apple10 Decode Core (all-cached architectural invariants; Layer 2 fields stay baseline here)
    d.dense_a10_fast_math = true;
    d.dense_a10_bf16_k8_r16 = true;
    d.dense_a10_bf16_k8_r32 = true;
    d.dense_a10_tm32_large = true;
    d.step_parallel_wave = true;
    d.widem_verify = true;
    d.gr_a10_v5 = true;
    d.gr_a10_v5_gz2 = true;
    d.gr_a10_pad_arrive = true;
    d.router_a10_v3 = true;
    d.route_desc_v3 = true;
    d.planar_q8_k8_mode = 2;          // kPlanarQ8K8Dense
    d.planar_q6k_mode = 3;            // kPlanarQ6KAll
    d.planar_q6k_tm32_ft1 = true;
    d.df2_head_tile_q6k_n8 = true;
    d.df2_compact_head = true;

    // Apple10 GDN / DF2 / QSA Decode
    d.gdn_a10_seqs = true;
    d.gdn_a10_tree_adjoint = true;
    d.gdn_a10_seqs_adjoint = true;
    d.df2_a10 = true;
    d.df2_q8_v2 = true;
    d.qsa_decode_shared_pfx = true;
    d.qsa_decode_u16 = true;
    d.qsa_seqs_split_boost = 1;
    d.qsa_a10_cow = true;

    // Apple10 INT8 / MPP Prefill Suite
    d.prefill_a10_moe_mode = 4;
    d.df2_ctx_mpp = true;

    // Apple10 High-RAM Verified Compute & Batch Suite
    d.gr_a10_widem = true;
    d.gr_a10_sk_fuse = true;
    d.gr_a10_b32 = true;
    d.dense_a10_b32 = true;
    d.moe_a10_b64 = true;
    d.gdn_wy_batch = true;
    d.tree16_overlap = true;
    d.df2_attn_mpp = true;
    d.df2_batch_a10_mpp = true;
    d.qsa_v3_cow = true;
    d.qsa_a10_solo_cow = true;
    d.qsa_tree_shared_pfx = true;
    d.gdn_step_adjoint = true;
    d.qsa_a10_nvfp4_seqs = true;
    d.qsa_a10_nvfp4_mpp = true;
    d.iq3_mma = true;
}

void apply_metal3_broad_overlay(MetalTierDefaults& d, const MetalHwTopo& topo) noexcept {
    apply_common_zero_vram(d);
    apply_metal3_compute_opt(d);
    d.fast_load_auto = true;
    d.bco_warm_resume = true;
    if (is_apple7_8_stream_base_tier(topo)) {
        apply_stream_zero_vram_base(d, /*is_non_a10_stream=*/true, topo.host_ram_bytes);
    } else if (is_metal3_broad_highram_tier(topo) && !is_apple10_highram_base_tier(topo) &&
               !is_apple10_stream_base_tier(topo)) {
        apply_metal3_highram_system_base(d);
    }
}

// ---- Layer 2 orthogonal streaming layers: chip-agnostic memory layers x chip-specific compute layers ----

void apply_verified_metal_16g_memory_layer(MetalTierDefaults& d, bool is_muse_glimmer) noexcept {
    // Shared <= 18 GiB closed-loop memory layer verified on 16 GiB M4 and 16 GiB M5 Air
    // (metal_fast_load.hpp enforces PerSlabMsync on <= 24 GiB; swap_delta <= 0.5 MiB).
    d.fast_load_auto = true;
    d.bell_card_rows = true;
    d.mmq_sized_alloc = true;
    d.partial_auto_window = 3;
    d.bco_warm_resume = true;
    d.grow_fast_load = true;
    d.hk_flat_prefill = true;
    d.bco_multi_wave = true;
    d.metal_agg_bco = true;
    d.bco_cold_prefix_split = !is_muse_glimmer;
    d.aimd_uma = true;
    d.disk_kv_direct_mount = true;
}

void apply_verified_metal_24g_memory_layer(MetalTierDefaults& d) noexcept {
    // Chip-agnostic 24 GiB closed-loop adaptive memory layer (AIMD UMA 24 GiB ceiling, .bcs
    // direct-mount, auto --ple-direct + prefetch, PerSlabMsync fast-load, grow-fast-load,
    // HK flat prefill, end-read stage-free/unclamp, MoE agg window 12288).
    // Strictly gated by is_verified_metal_24g_memory_tier() (currently apple9-m3-24g only).
    d.fast_load_auto = true;
    d.mmq_sized_alloc = true;
    d.partial_auto_window = 3;
    d.end_read_stage_free = true;
    d.end_read_unclamp = true;
    d.bco_warm_resume = true;
    d.grow_fast_load = true;
    d.hk_flat_prefill = true;
    d.aimd_uma = true;
    d.disk_kv_direct_mount = true;
    d.moe_agg_window = 12288;
    d.auto_ple_direct = true;
    d.ple_global_prefetch = true;
}

void apply_apple9_m3_compute_layer(MetalTierDefaults& d) noexcept {
    // Hardware-verified prefill/decode compute kernels on Apple9 M3 (0.0 MiB swap):
    // - gdn_wy_m3 (m3_bf16_f16 & prefill_gr_f16 stay false on M3)
    // - qsa_score_v3 + v4 + v3_stream + pure Metal 3 fallback qsa_score_m3_u16
    // - m3_ops_opt + df2_q4_mma32_r16 + lowbit_mma256 + iq3_mma + batch_df2_max_rows=6
    d.batch_df2_max_rows = 6;
    d.gdn_wy_m3 = true;
    d.qsa_score_v3 = true;
    d.qsa_score_v4 = true;
    d.qsa_score_v3_stream = true;
    d.qsa_score_m3_u16 = true;
    d.m3_ops_opt = true;
    d.df2_q4_mma32_r16 = true;
    d.lowbit_mma256 = true;
    d.iq3_mma = true;
}

void apply_apple9_m4_compute_layer(MetalTierDefaults& d) noexcept {
    d.batch_df2_max_rows = 6;
    apply_metal3_compute_opt(d);
    d.prefill_gr_f16 = true;
    d.qsa_score_v3 = true;
    d.qsa_score_v4 = true;
    d.qsa_score_v3_stream = true;
    d.qsa_score_m3_u16 = true;
}

void apply_apple10_m5_16g_compute_layer(MetalTierDefaults& d, bool is_muse_glimmer) noexcept {
    // Verified beneficial on 16 GiB M5 Air (non-Muse); falsified and excluded on 16 GiB M4.
    d.pool_uncached_512 = !is_muse_glimmer;
}

void apply_exact_apple10_verified_64g(MetalTierDefaults& d) noexcept {
    d.dense_a10_simt_k8 = true;
    d.gr_a10_down_inj_simt_k8 = true;
    d.batch_mini_tree_m = 4;
    d.df2_batch_early_commit = true;
    d.metal_kv_cow = true;
    d.qsa_a10_dense_nvfp4 = true;
}

void apply_exact_apple10_pro_64g(MetalTierDefaults& d, uint64_t host_ram_bytes) noexcept {
    if (host_ram_bytes < (uint64_t(96) << 30)) {
        d.moe_slc4_echunk_auto = true;
        d.batch_prefill_chunk_burst = 4096;
        d.radix_checkpoints_min = 8;
    }
    d.dense_a10_b64 = true;
    d.dense_a10_widem = true;
    d.serve_warmup_spec = true;
    d.gr_a10_b32_devlo = true;
    d.grow_fast_load = true;
    d.bco_no_split_mark = true;
    d.gr_a10_down_inj_simt_k8_cap8 = true;
    d.planar_moe_n16 = true;
    d.gdn_conv_adjoint_fused = true;
    d.gpu_topk = true;
    apply_metal3_compute_opt(d);
}

void apply_exact_apple10_ultra_96g(MetalTierDefaults& d) noexcept {
    d.dense_a10_widem = true;
    d.gr_a10_allow_xq = true;
    d.moe_a10_q3 = true;
    d.tree16_adapt = true;
    d.step_r64 = true;
    d.step_r256 = true;
    d.dense_i8_wcache = true;
    d.dense_i8_r256_opt = true;
    d.df2_large_m = true;
    d.df2_ring_cache = true;
    d.gdn_ro_seqs_p8 = true;
    d.gdn_lazy_commit = true;
    d.gdn_conv_adjoint_fused = true;
    d.qsa_score_r256 = true;
    d.qsa_score_r256_grouped = true;
    d.df2_attn_1pass = true;
    d.df2_ring_cow = true;
    d.moe_a10_b64_indirect = true;
    d.q6n8_wide_head = true;
    d.q6n8_wide_head_r256 = true;
    d.df2_head_q6k_n8_wide = true;
    d.moe_gu_f16_tn16 = true;
    // Disabled by default: eliminates T=0 non-determinism and sampled accuracy degradation on M5 Ultra;
    // explicit STRATA_METAL_MOE_GU_F16_K256=1 opt-in remains supported.
    d.moe_gu_f16_k256 = false;
    d.dense_a10_b64 = true;
    d.gr_a10_b32_devlo = true;
    d.gr_a10_b32_r127 = true;
    d.qsa_a10_q8_mpp = true;
    d.df2_large_m_sk = true;
    d.df2_topk_vec4 = true;
    d.a10_serial_fuse_auto_mask = 3;
    d.a10_serial_fuse_auto_min_rows = 32;
    d.a10_serial_fuse_qsa_auto_min_rows = 16;
    d.a10_1pass_fuse = true;
    d.qsa_nvfp4_pfx_f16 = true;
    d.gpu_topk = true;
    d.planar_moe_n16 = true;
    d.planar_moe_n16_midbatch = true;
    d.df2_causal_trim_blk = true;
    d.solo_tree16_residual = true;
    d.want_leviathan = true;
    d.batch_draw_temp_scale = 0.7f;
    d.batch_lev_causal_wf = true;
    d.batch_tree16_residual = true;
    d.batch_tree16_m = 0;            // auto clamp(16 / n_act, 4, 8): C=4->4 (R=16), C=3->5 (R=15), C=2->8 (R=16)
    d.batch_tree16_max_n_act = 4;    // strictly C=2..4 so C>=5 (8x64k/16x32k/64x4k) stays linear + 0.7*T
    d.batch_tree16_xlane_max_m = 5;  // fixed-R=16 cross-lane waterfill n_i in [3, 5] (D=16 single LM-head tile)
    d.max_win_graphs = 96;           // prevents 19-shape LRU thrashing across 4 slot rotations
    d.bco_in_pass_mark = true;
    d.coalesce_shared_prefix = true;
    d.coalesce_wait_wake = true;
    d.coalesce_wait_ms_auto = 60;
    d.shared_prefix_preindex = true;
    d.df2_planar_q8_k8 = true;
    d.ul_prefill_drain_decode = true;
    d.ul_prefill_wave_slots = 4;
    d.uma_active_kv_reclaim = true;
    d.linear_guess_unmeasured = 0.08f;
    d.linear_guess_clamp_lo = 0.06f;
    d.qsa_decode_v4 = true;
    d.qsa_solo_nvfp4_v4 = true;
    d.verify_cb_chunk = true;
    d.df2_head_slice_2seg = true;
}

}  // namespace

MetalTierDefaults metal_tier_defaults(const MetalHwTopo& topo, bool autotune, bool m3_broad_opt,
                                      bool is_muse_glimmer) noexcept {
    MetalTierDefaults d{};
    if (!autotune) return d;

    if (is_apple10_highram_base_tier(topo)) {
        apply_common_zero_vram(d);
        apply_apple10_highram_base(d);
        if (is_apple10_verified_tier(topo)) {
            apply_exact_apple10_verified_64g(d);
            // Muse-Glimmer-1.5-30B verified defaults on apple10-64g+ (20c 64 GiB) and apple10-ultra-96g+ (64c 256 GiB),
            // strictly scoped to is_muse_glimmer (all 23 Muse defaults ON + prefill_a10=false for lossless FP16 prefill;
            // non-Muse models and unmeasured tiers remain untouched).
            if (is_muse_glimmer) {
                d.muse_q4k_mpp = true;
                d.df2_a10_q4 = true;
                d.muse_df2_q4 = true;
                d.muse_q4k_m5u = true;
                d.muse_q4k_wide = true;
                d.muse_attn_batch = true;
                d.muse_kv_cow = true;
                d.muse_batch_df2 = true;
                d.prefill_a10 = false;
                d.fp16_slice_gemm = true;
                d.flash128_gqa_dkv = true;
                d.attn_q8_mpp = true;
                d.bco_prefix_restore = true;
                d.coalesce_warm_unread = true;
                d.coalesce_shared_prefix = true;
                d.muse_pack_prefill = true;
                d.muse_planar_q4k_n16 = true;
                d.muse_planar_q4k_n16_head = true;
                d.muse_attn_batch_devq = true;
                d.muse_q4k_w4 = true;
                d.df2_b16_adapt = true;
                d.df2_q4_occ_route = 2;
                d.df2_batch_b_eff = true;
                d.muse_co_df2 = true;
            }
        }
        if (is_apple10_pro_64g_tier(topo)) apply_exact_apple10_pro_64g(d, topo.host_ram_bytes);
        if (is_apple10_ultra_96g_tier(topo)) apply_exact_apple10_ultra_96g(d);
        if (is_muse_glimmer) {
            d.df2_head_slice_2seg = false;
            if (is_apple10_ultra_96g_tier(topo)) {
                d.muse_batch_df2_max_c = 16;
                d.muse_batch_df2_max_r = 32;
            }
        }
        if (is_apple10_pro_64g_tier(topo) && !is_apple10_ultra_96g_tier(topo) && !is_muse_glimmer) {
            d.draft_screen = true;
            d.df2_screen_slice = true;
            d.dense_a10_pro_tail = true;
            d.gdn_a10_nax_f32 = true;
            d.gr_a10_sk2_4sg = true;
            d.df2_ring_cache = true;
            d.df2_planar_q8_k8 = true;
            d.ul_prefill_drain_decode = true;
            d.moe_n16_v2_ind = true;
            d.q6n8_smallm = true;
            d.coalesce_warm_unread = true;
            d.coalesce_shared_prefix = true;
            d.bco_cold_prefix_split = true;
            d.coalesce_wait_wake = true;
            d.coalesce_wait_ms_auto = 60;
            d.df2_ring_cow = true;
        }
        if (is_apple10_pro_64g_tier(topo) && !is_apple10_ultra_96g_tier(topo) && is_muse_glimmer) {
            d.df2_ring_cache = true;
            d.df2_ring_cow = true;
        }
    } else if (is_apple10_stream_base_tier(topo)) {
        apply_common_zero_vram(d);
        apply_stream_zero_vram_base(d, /*is_non_a10_stream=*/false, topo.host_ram_bytes);
        apply_apple10_stream_compute(d);
        if (topo.gpu_cores >= 16) d.iq3_mma = true;
    } else if (is_apple9_base_tier(topo)) {
        apply_common_zero_vram(d);
        if (is_apple9_stream_base_tier(topo)) {
            apply_stream_zero_vram_base(d, /*is_non_a10_stream=*/true, topo.host_ram_bytes);
        }
    }

    // Orthogonal Layer 2 streaming composition:
    // 1) Chip-agnostic RAM-band memory layer (strictly gated by verified hardware whitelists).
    if (is_verified_metal_16g_memory_tier(topo)) {
        apply_verified_metal_16g_memory_layer(d, is_muse_glimmer);
    } else if (is_verified_metal_24g_memory_tier(topo)) {
        apply_verified_metal_24g_memory_layer(d);
    }
    // 2) Chip-specific compute layer.
    if (is_apple9_m4_tier(topo)) {
        apply_apple9_m4_compute_layer(d);
    } else if (is_apple9_m3_24g_tier(topo)) {
        apply_apple9_m3_compute_layer(d);
    } else if (is_apple10_m5_16g_tier(topo)) {
        apply_apple10_m5_16g_compute_layer(d, is_muse_glimmer);
    }

    if (m3_broad_opt && is_metal3_broad_eligible(topo)) {
        apply_metal3_broad_overlay(d, topo);
    }
    return d;
}

MetalTierDefaults metal_tier_defaults(const MetalHwTopo& topo, bool autotune) noexcept {
    return metal_tier_defaults(topo, autotune, false, false);
}

MetalTierDefaults metal_tier_defaults_now() noexcept {
    return metal_tier_defaults(hw_topo(), metal_autotune_enabled(), metal_m3_broad_opt_enabled(),
                               metal_muse_glimmer_active());
}

bool metal_disk_kv_direct_mount_policy(int env_override, bool autotune_enabled,
                                       const MetalHwTopo& topo, bool m3_broad_opt) noexcept {
    if (env_override >= 0) return env_override != 0;
    if (!autotune_enabled) return false;
    return metal_tier_defaults(topo, autotune_enabled, m3_broad_opt).disk_kv_direct_mount;
}

const char* metal_tier_profile_name(const MetalHwTopo& topo, bool autotune, bool m3_broad_opt) noexcept {
    if (!autotune) return "off";
    if (is_apple10_ultra_96g_tier(topo)) return "apple10-ultra-96g+";
    if (is_apple10_pro_64g_tier(topo)) return "apple10-64g+";
    if (is_apple10_highram_base_tier(topo)) return "apple10-base-64g+";
    if (is_apple10_m5_16g_tier(topo)) return "apple10-m5-16g";
    if (is_apple10_stream_base_tier(topo)) return "apple10-stream-base";
    if (is_apple9_m4_tier(topo)) return "apple9-m4-16g";
    if (is_apple9_m3_24g_tier(topo)) return "apple9-m3-24g";
    if (is_apple9_stream_base_tier(topo)) return "apple9-stream-base";
    if (is_apple9_base_tier(topo)) return "apple9-base";
    if (m3_broad_opt && is_metal3_broad_eligible(topo)) {
        if (is_metal3_broad_highram_tier(topo)) return "m3-broad-highram";
        if (is_apple7_8_stream_base_tier(topo)) return "m3-broad-stream";
        return "m3-broad-base";
    }
    return "baseline";
}

const char* metal_tier_profile_name(const MetalHwTopo& topo, bool autotune) noexcept {
    return metal_tier_profile_name(topo, autotune, false);
}

std::string format_metal_tier_precision_flags(const MetalTierDefaults& d) {
    std::string out;
    auto add = [&](const char* name) {
        if (!out.empty()) out.push_back(',');
        out += name;
    };
    if (d.df2_q4) add("df2_q4");
    if (d.df2_cb_q4) add("df2_cb_q4");
    if (d.dense_a10_fast_math) add("dense_a10_fast_math");
    if (d.df2_kv_fp16) add("df2_kv_fp16");
    if (d.qsa_a10_fexp) add("qsa_a10_fexp");
    if (d.qsa_decode_u16) add("qsa_decode_u16");
    if (d.prefill_a10) add("prefill_a10_i8");
    if (d.gr_prefill_i8) add("gr_prefill_i8");
    if (d.gdn_v2_fp16_out) add("gdn_v2_fp16_out");
    if (d.qsa_score_v3) add("qsa_score_v3_u16");
    if (d.qsa_score_m3_u16) add("qsa_score_m3_u16");
    if (d.df2_ctx_mpp) add("df2_ctx_mpp");
    if (d.m3_bf16_f16) add("m3_bf16_f16");
    return out;
}

std::string format_effective_metal_precision_flags(const MetalTierDefaults& d,
                                                   bool metal_optimize,
                                                   bool force_m3,
                                                   bool m3_backend) {
    if (!metal_optimize) return {};
    auto eff_bool = [](bool tier_default, const char* env_name) noexcept -> bool {
        if (!tier_default) return false;
        const int ev = parse_optional_bool_env(env_name);
        return (ev >= 0) ? (ev != 0) : tier_default;
    };
    MetalTierDefaults eff{};
    if (d.df2_q4) {
        if (const char* e = std::getenv("STRATA_POLY_DF2_QUANT"); e && *e) {
            eff.df2_q4 = (std::strcmp(e, "q4_0") == 0 || std::strcmp(e, "Q4_0") == 0 || std::strcmp(e, "q4") == 0);
        } else {
            eff.df2_q4 = true;
        }
    }
    eff.df2_cb_q4 = eff_bool(d.df2_cb_q4, "STRATA_POLY_DF2_CB_Q4");
    eff.df2_kv_fp16 = eff_bool(d.df2_kv_fp16, "STRATA_POLY_DF2_KV_FP16");
    eff.m3_bf16_f16 = m3_backend && eff_bool(d.m3_bf16_f16, "STRATA_METAL_M3_BF16_F16");
    if (!force_m3 && !m3_backend) {
        const bool dense_a10_allowed = (parse_optional_bool_env("STRATA_METAL_DENSE_A10") != 0);
        const bool qsa_fast_allowed = (parse_optional_bool_env("STRATA_METAL_QSA_A10_FAST") != 0);
        const int prefill_env = parse_optional_bool_env("STRATA_METAL_PREFILL_A10");
        const bool prefill_a10_tier_capable = d.prefill_a10 || d.gr_prefill_i8 || d.gdn_v2_fp16_out;
        eff.dense_a10_fast_math =
            dense_a10_allowed && eff_bool(d.dense_a10_fast_math, "STRATA_METAL_DENSE_A10_FAST_MATH");
        eff.qsa_a10_fexp =
            qsa_fast_allowed && eff_bool(d.qsa_a10_fexp, "STRATA_METAL_QSA_A10_FEXP");
        eff.qsa_decode_u16 = eff_bool(d.qsa_decode_u16, "STRATA_METAL_QSA_DECODE_U16");
        eff.prefill_a10 = prefill_a10_tier_capable
                              ? ((prefill_env >= 0) ? (prefill_env != 0) : d.prefill_a10)
                              : false;
        const bool prefill_a10_allowed = (prefill_env >= 0) ? (prefill_env != 0) : eff.prefill_a10;
        eff.gr_prefill_i8 =
            prefill_a10_allowed && eff_bool(d.gr_prefill_i8, "STRATA_METAL_GR_PREFILL_I8");
        eff.gdn_v2_fp16_out =
            prefill_a10_allowed && eff_bool(d.gdn_v2_fp16_out, "STRATA_METAL_GDN_V2_FP16_OUT");
        eff.qsa_score_v3 = eff_bool(d.qsa_score_v3, "STRATA_METAL_QSA_SCORE_V3");
        eff.df2_ctx_mpp = eff_bool(d.df2_ctx_mpp, "STRATA_METAL_DF2_CTX_MPP");
    }
    eff.qsa_score_m3_u16 = eff_bool(d.qsa_score_m3_u16, "STRATA_METAL_QSA_SCORE_M3_U16") && !eff.qsa_score_v3;
    return format_metal_tier_precision_flags(eff);
}

bool metal_batch_df2_enabled() noexcept {
    static const int env = parse_optional_bool_env("STRATA_POLY_BATCH_DF2");
    if (env >= 0) return env != 0;
    return metal_tier_defaults_now().batch_df2;
}

bool metal_draft_screen_tier_default() noexcept {
    return !metal_force_m3_enabled() && metal_tier_defaults_now().draft_screen;
}

int metal_batch_prefill_chunk_burst() noexcept {
    return metal_force_m3_enabled() ? 0 : metal_tier_defaults_now().batch_prefill_chunk_burst;
}

bool metal_ul_prefill_drain_decode_enabled() noexcept {
    return !metal_force_m3_enabled() && metal_tier_defaults_now().ul_prefill_drain_decode;
}

int metal_ul_prefill_wave_slots() noexcept {
    return metal_force_m3_enabled() ? 1 : metal_tier_defaults_now().ul_prefill_wave_slots;
}

bool metal_uma_active_kv_reclaim_enabled() noexcept {
    return !metal_force_m3_enabled() && metal_tier_defaults_now().uma_active_kv_reclaim;
}

bool metal_uma_active_kv_reclaim_enabled_for_ram(uint64_t ram_bytes) noexcept {
    return metal_uma_active_kv_reclaim_enabled() && is_apple10_ultra_96g_tier(hw_topo(), ram_bytes);
}

bool metal_linear_guess_slope_defaults(double& unmeasured, double& clamp_lo) noexcept {
    unmeasured = 0.0;
    clamp_lo = 0.0;
    if (metal_force_m3_enabled()) return false;
    const MetalTierDefaults d = metal_tier_defaults_now();
    if (d.linear_guess_unmeasured > 0.0f && d.linear_guess_clamp_lo > 0.0f) {
        unmeasured = static_cast<double>(d.linear_guess_unmeasured);
        clamp_lo = static_cast<double>(d.linear_guess_clamp_lo);
        return true;
    }
    return false;
}

void set_metal_qsa_decode_v4_override_for_test(int mode) noexcept {
    g_qsa_decode_v4_override.store(mode, std::memory_order_release);
}

bool metal_qsa_decode_v4_enabled() noexcept {
    const int ov = g_qsa_decode_v4_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    return !metal_force_m3_enabled() && metal_tier_defaults_now().qsa_decode_v4;
}

std::string format_metal_info_auto_flags_for_bco_env(const char* bco_split_env) {
    if (metal_force_m3_enabled()) return {};
    const MetalTierDefaults md = metal_tier_defaults_now();
    std::string out;
    if (md.coalesce_warm_unread) out += " coalesce_warm_unread_auto=1";
    const bool emit_shared_prefix =
        md.coalesce_shared_prefix &&
        (!md.bco_cold_prefix_split || metal_bco_cold_prefix_split_enabled_for_env(bco_split_env, md));
    if (emit_shared_prefix) out += " coalesce_shared_prefix_auto=1";
    if (md.coalesce_wait_wake) out += " coalesce_wait_wake_auto=1";
    if (md.coalesce_wait_ms_auto > 0) {
        out += " coalesce_wait_ms_auto=" + std::to_string(md.coalesce_wait_ms_auto);
    }
    if (md.shared_prefix_preindex) out += " shared_prefix_preindex_auto=1";
    return out;
}

std::string format_metal_info_auto_flags() {
    return format_metal_info_auto_flags_for_bco_env(
        strata::poly::env::env_str("STRATA_POLY_BCO_COLD_PREFIX_SPLIT"));
}

void print_metal_info_auto_flags() noexcept {
    try {
        const std::string flags = format_metal_info_auto_flags();
        if (!flags.empty()) std::fputs(flags.c_str(), stdout);
    } catch (...) {
    }
}

void log_metal_hw_topo(bool metal_optimize) {
    const MetalHwTopo& t = hw_topo();
    gpu::DeviceProp prop{};
    const bool ok = (gpu::get_device_properties(&prop, 0) == gpu::kSuccess);
    const char* arch = (ok && prop.gcnArchName[0]) ? prop.gcnArchName : (t.is_apple10 ? "apple10" : "apple");
    const char* name = !t.device_name.empty() ? t.device_name.c_str() : "Apple GPU";
    const char* src_note = "";
    if (!t.from_iokit) {
        const char* ov = std::getenv("STRATA_METAL_TEST_GPU_CORES");
        src_note = (ov && *ov) ? " (override)" : " (fallback)";
    }
    const char var_ch = (t.gpu_var >= 32 && t.gpu_var <= 126) ? t.gpu_var : '?';
    const bool at = metal_autotune_enabled();
    const bool fm3 = metal_force_m3_enabled();
    const bool broad = metal_m3_broad_opt_enabled();
    const char* profile = metal_tier_profile_name(t, at, broad);
    std::fprintf(stderr,
                 "strata-poly: Metal topology: %s (%s, %d GPU cores%s, %d mGPUs, gen=%d, var=%c, RAM=%.1f GiB, autotune=%s, profile=%s%s%s%s)\n",
                 name, arch, t.gpu_cores, src_note, t.num_mgpus, t.gpu_gen, var_ch,
                 double(t.host_ram_bytes) / double(uint64_t(1) << 30),
                 at ? "on" : "off",
                 profile,
                 metal_optimize ? "" : ", optimize=off",
                 fm3 ? ", force_m3=on" : "",
                 broad ? ", m3_broad_opt=on" : "");
    if (at && metal_optimize && std::strcmp(profile, "off") != 0 && std::strcmp(profile, "baseline") != 0) {
        const MetalTierDefaults d = metal_tier_defaults(t, at, broad, metal_muse_glimmer_active());
        const bool m3_backend = (mm_backend() == MmBackend::Metal3Simdgroup);
        const std::string prec = format_effective_metal_precision_flags(d, metal_optimize, fm3, m3_backend);
        std::fprintf(stderr,
                     "strata-poly: Metal autotune (%s): precision=[%s] (STRATA_METAL_AUTOTUNE=0 to roll back)\n",
                     profile, prec.empty() ? "none" : prec.c_str());
    }
}

}  // namespace strata::poly::metal_detail

namespace strata::poly {

bool bco_in_pass_mark_active() noexcept {
    const int tri = bco_in_pass_mark_tri_env();
    if (tri >= 0) return tri == 1;
    return !metal_detail::metal_force_m3_enabled() && metal_detail::metal_tier_defaults_now().bco_in_pass_mark;
}

SoloTree16Mode resolve_metal_tree_verify_mode() noexcept {
    const int tri = parse_metal_tree_verify_tri_env(strata::poly::env::env_str("STRATA_METAL_TREE_VERIFY"));
    if (tri >= 0) return static_cast<SoloTree16Mode>(tri);
    return (!metal_detail::metal_force_m3_enabled() && metal_detail::metal_tier_defaults_now().solo_tree16_residual)
               ? SoloTree16Mode::kResidual
               : SoloTree16Mode::kOff;
}

bool metal_tree_verify_residual_active() noexcept {
    return resolve_metal_tree_verify_mode() == SoloTree16Mode::kResidual;
}

}  // namespace strata::poly
