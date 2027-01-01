// src/poly/cuda_hw_topo.cpp - CUDA physical topology probe, x86 AVX-512 VNNI CPUID detection,
// and STRATA_CUDA_AUTOTUNE escape hatch. Compiles cleanly as a safe stub on non-CUDA builds.
#include "cuda_hw_topo.hpp"
#include "vram_physical.hpp"

#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_CUDA_HW_TOPO_NO_CUDA)
#define STRATA_CUDA_HW_TOPO_HAS_CUDA 1
#include <cuda_runtime.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define STRATA_CUDA_TOPO_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace strata::poly::cuda_detail {
namespace {

constexpr int kMaxCachedDevices = 64;

std::mutex g_topo_mu;
CudaHwTopo g_topo_override_storage;
std::atomic<const CudaHwTopo*> g_topo_override{nullptr};
std::atomic<int> g_win8g_low_ram_override{-1};  // -1 = env, 0 = off, 1 = on

std::array<std::once_flag, kMaxCachedDevices> g_dev_once;
std::array<CudaHwTopo, kMaxCachedDevices> g_dev_cache;

struct CudaTierOwnerEntry {
    const void* owner = nullptr;
    CudaTierDefaults defaults{};
};

std::mutex g_owner_mu;
std::vector<CudaTierOwnerEntry> g_tier_owners;

uint64_t probe_host_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullTotalPhys);
    return 0;
#elif defined(__linux__)
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        return static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
    }
    return 0;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && len == sizeof(mem)) return mem;
    return 0;
#else
    return 0;
#endif
}

#if defined(STRATA_CUDA_TOPO_X86)
void x86_cpuid(unsigned leaf, unsigned sub, unsigned r[4]) noexcept {
#if defined(_MSC_VER)
    int a[4] = {0, 0, 0, 0};
    __cpuidex(a, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(a[i]);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

uint64_t x86_xgetbv0() noexcept {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(_xgetbv(0));
#else
    unsigned eax = 0;
    unsigned edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | static_cast<uint64_t>(eax);
#endif
}

bool probe_cpu_avx512_vnni() noexcept {
    unsigned r[4] = {0, 0, 0, 0};
    x86_cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7u) return false;
    x86_cpuid(1, 0, r);
    const bool osxsave = ((r[2] >> 27) & 1u) != 0u;
    if (!osxsave) return false;
    const uint64_t xcr0 = x86_xgetbv0();
    // Require OS-enabled XMM/YMM (bits 1..2) and opmask/ZMM (bits 5..7).
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    x86_cpuid(7, 0, r);
    const unsigned ebx = r[1];
    const unsigned ecx = r[2];
    const bool avx512_base = ((ebx >> 16) & 1u) != 0u &&  // AVX-512F
                             ((ebx >> 17) & 1u) != 0u &&  // AVX-512DQ
                             ((ebx >> 30) & 1u) != 0u &&  // AVX-512BW
                             ((ebx >> 31) & 1u) != 0u;    // AVX-512VL
    const bool avx512_vnni = ((ecx >> 11) & 1u) != 0u;    // AVX-512VNNI
    return avx512_base && avx512_vnni;
}
#else
bool probe_cpu_avx512_vnni() noexcept { return false; }
#endif

CudaHwTopo probe_cuda_hw_topo(int device) noexcept {
    CudaHwTopo topo{};
    try {
#if defined(_WIN32)
        topo.is_windows = true;
#else
        topo.is_windows = false;
#if defined(__linux__)
        topo.is_wddm = (::access("/dev/dxg", F_OK) == 0);
#endif
#endif
        topo.host_ram_bytes = probe_host_ram_bytes();
        topo.cpu_has_avx512_vnni = probe_cpu_avx512_vnni();
#if defined(STRATA_CUDA_HW_TOPO_HAS_CUDA)
        if (device < 0) device = 0;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            topo.sm_major = prop.major;
            topo.sm_minor = prop.minor;
            topo.sm_count = prop.multiProcessorCount;
            topo.total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
            topo.is_integrated = (prop.integrated != 0);
            topo.device_name = prop.name;
#if defined(_WIN32)
            int tcc = 0;
            if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device) == cudaSuccess) {
                topo.is_wddm = (tcc == 0);
            } else {
                (void) cudaGetLastError();
                topo.is_wddm = (prop.tccDriver == 0);
            }
#endif
        } else {
            (void) cudaGetLastError();
        }
        int rt_ver = 0;
        if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess) {
            topo.cuda_runtime_ver = rt_ver;
        } else {
            (void) cudaGetLastError();
        }
        int drv_ver = 0;
        if (cudaDriverGetVersion(&drv_ver) == cudaSuccess) {
            topo.cuda_driver_ver = drv_ver;
        } else {
            (void) cudaGetLastError();
        }
#else
        (void) device;
#endif
    } catch (...) {
        // Never throw out of topology probing; fall back to zeroed/partial topo (baseline tier).
    }
    return topo;
}

}  // namespace

bool parse_cuda_win8g_low_ram_env(const char* raw) {
    if (!raw) return false;
    const char* b = raw;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') ++b;
    const char* e = b + std::strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return false;
    std::string s(b, static_cast<size_t>(e - b));
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    throw std::runtime_error(
        std::string("invalid STRATA_CUDA_WIN8G_LOW_RAM (expected 0/1/off/on/true/false/yes/no): ") + raw);
}

bool cuda_win8g_low_ram_enabled() noexcept {
    const int ov = g_win8g_low_ram_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() noexcept {
        try {
            return parse_cuda_win8g_low_ram_env(std::getenv("STRATA_CUDA_WIN8G_LOW_RAM"));
        } catch (...) {
            return false;
        }
    }();
    return env_on;
}

void cuda_autotune_validate_env() {
    (void) parse_cuda_autotune_env(std::getenv("STRATA_CUDA_AUTOTUNE"), /*default_on=*/true);
    (void) parse_cuda_win8g_low_ram_env(std::getenv("STRATA_CUDA_WIN8G_LOW_RAM"));
}

uint64_t cuda_host_total_ram_bytes() noexcept {
    return probe_host_ram_bytes();
}

const CudaHwTopo& cuda_hw_topo(int device) noexcept {
    if (const CudaHwTopo* ov = g_topo_override.load(std::memory_order_acquire)) return *ov;
    const int slot = (device >= 0 && device < kMaxCachedDevices) ? device : 0;
    std::call_once(g_dev_once[static_cast<size_t>(slot)], [slot]() noexcept {
        g_dev_cache[static_cast<size_t>(slot)] = probe_cuda_hw_topo(slot);
    });
    return g_dev_cache[static_cast<size_t>(slot)];
}

void register_cuda_tier_owner(const void* owner, const CudaTierDefaults& d) noexcept {
    if (!owner) {
        set_active_cuda_tier_defaults(d);
        return;
    }
    try {
        std::lock_guard<std::mutex> lk(g_owner_mu);
        for (auto it = g_tier_owners.begin(); it != g_tier_owners.end(); ++it) {
            if (it->owner == owner) {
                g_tier_owners.erase(it);
                break;
            }
        }
        g_tier_owners.push_back(CudaTierOwnerEntry{owner, d});
        set_active_cuda_tier_defaults(d);
    } catch (...) {
        set_active_cuda_tier_defaults(d);
    }
}

void unregister_cuda_tier_owner(const void* owner) noexcept {
    if (!owner) return;
    try {
        std::lock_guard<std::mutex> lk(g_owner_mu);
        for (auto it = g_tier_owners.begin(); it != g_tier_owners.end(); ++it) {
            if (it->owner == owner) {
                g_tier_owners.erase(it);
                break;
            }
        }
        if (!g_tier_owners.empty()) {
            set_active_cuda_tier_defaults(g_tier_owners.back().defaults);
        } else {
            reset_active_cuda_tier_defaults();
        }
    } catch (...) {
    }
}

bool find_cuda_tier_owner(const void* owner, CudaTierDefaults& out) noexcept {
    if (!owner) return false;
    try {
        std::lock_guard<std::mutex> lk(g_owner_mu);
        for (const auto& entry : g_tier_owners) {
            if (entry.owner == owner) {
                out = entry.defaults;
                return true;
            }
        }
    } catch (...) {
    }
    return false;
}

void set_cuda_hw_topo_override_for_test(const CudaHwTopo* topo) {
    std::lock_guard<std::mutex> lk(g_topo_mu);
    if (!topo) {
        g_topo_override.store(nullptr, std::memory_order_release);
    } else {
        g_topo_override_storage = *topo;
        g_topo_override.store(&g_topo_override_storage, std::memory_order_release);
    }
}

void set_cuda_win8g_low_ram_override_for_test(int mode) {
    g_win8g_low_ram_override.store(mode, std::memory_order_release);
}

void log_cuda_hw_topo(int device, const CudaTierContext& ctx, bool latched_fp16_tc, int early_draft_screen) {
    const CudaHwTopo& t = cuda_hw_topo(device);
    const bool at = cuda_autotune_enabled();
    const bool low_ram = cuda_win8g_low_ram_enabled();
    const char* name = !t.device_name.empty() ? t.device_name.c_str() : "CUDA GPU";
    const char* os_str = t.is_windows ? (t.is_wddm ? "win-wddm" : "win-tcc")
                                      : (t.is_wddm ? "wsl2-dxg" : (t.is_integrated ? "linux-uma" : "linux"));
    const char* profile = cuda_tier_profile_name(t, ctx, at, low_ram);
    std::fprintf(stderr,
                 "strata-poly: CUDA topology: %s (sm_%d%d, %d SMs, VRAM=%.1f GiB, RAM=%.1f GiB, %s, "
                 "cuda=%d/%d, all_cached=%s, autotune=%s, profile=%s)\n",
                 name, t.sm_major, t.sm_minor, t.sm_count,
                 double(t.total_vram_bytes) / double(uint64_t(1) << 30),
                 double(t.host_ram_bytes) / double(uint64_t(1) << 30),
                 os_str, t.cuda_runtime_ver, t.cuda_driver_ver,
                 ctx.all_cached ? "yes" : "no",
                 at ? "on" : "off",
                 profile);
    if (at && std::strcmp(profile, "off") != 0 && std::strcmp(profile, "baseline") != 0) {
        CudaTierDefaults d = cuda_tier_defaults(t, ctx, at, low_ram);
        if (early_draft_screen >= 0) {
            reconcile_cuda_sm89_16g_wddm_muse_draft_screen(d, t, ctx, early_draft_screen != 0);
        }
        const int active_count = count_active_cuda_tier_features(d);
        int excl_count = 0;
        std::string excl;
        auto add_excl = [&](const char* item) {
            if (!excl.empty()) excl += ",";
            excl += item;
            ++excl_count;
        };
        if (cuda_step_r64_excluded_by_companions_env(d)) add_excl("cuda_step_r64(companion=0)");
        if (cuda_draft_rows_graph_excluded_by_indirect_env(d)) add_excl("cuda_draft_rows_graph(indirect_graph=0)");
        const bool fp16_excl_tc = cuda_idx_pool_fp16_excluded_by_tc_env(d);
        const bool fp16_excl_cow = cuda_idx_pool_fp16_excluded_by_kv_cow_env(d);
        if (fp16_excl_tc) add_excl("idx_pool_fp16(fp16_tc=0)");
        if (fp16_excl_cow) {
            if (!excl.empty()) excl += ",";
            excl += "idx_pool_fp16(kv_cow=1)";
            if (!fp16_excl_tc) ++excl_count;
        }
        if ((fp16_excl_tc || fp16_excl_cow) && d.idx_pool_fp16_tc) {
            ++excl_count;
        }
        const std::string prec = format_cuda_tier_precision_switches(d);
        const char* prec_str = prec.empty() ? "none" : prec.c_str();
        const int eff_active = active_count > excl_count ? (active_count - excl_count) : 0;
        if (!excl.empty()) {
            std::fprintf(stderr,
                         "strata-poly: CUDA autotune (%s): %d features active, precision=[%s], exclusions=[%s] "
                         "(STRATA_CUDA_AUTOTUNE=0 to roll back)\n",
                         profile, eff_active, prec_str, excl.c_str());
        } else {
            std::fprintf(stderr,
                         "strata-poly: CUDA autotune (%s): %d features active, precision=[%s] "
                         "(STRATA_CUDA_AUTOTUNE=0 to roll back)\n",
                         profile, eff_active, prec_str);
        }
    } else if (at && std::strcmp(profile, "baseline") == 0 && latched_fp16_tc) {
        std::fprintf(stderr,
                     "strata-poly: CUDA autotune (baseline): early-latched precision=[idx_pool_fp16,idx_pool_fp16_tc] "
                     "(STRATA_CUDA_AUTOTUNE=0 to roll back)\n");
    }
}

namespace {
#if defined(__linux__) && defined(STRATA_CUDA_HW_TOPO_HAS_CUDA)
int cuda_uma_drop_env_mode() noexcept {
    static const int env_mode = []() noexcept {
        const char* v = std::getenv("STRATA_POLY_CUDA_UMA_DROP");
        if (!v || !*v) return -1;
        return parse_cuda_uma_drop_mode(v);
    }();
    return env_mode;
}
#endif
}  // namespace

int cuda_uma_drop_mode() noexcept {
#if defined(__linux__) && defined(STRATA_CUDA_HW_TOPO_HAS_CUDA)
    const int env_mode = cuda_uma_drop_env_mode();
    if (env_mode >= 0) return env_mode;
    return active_cuda_tier_defaults().cuda_uma_drop ? 1 : 0;
#else
    return 0;
#endif
}

bool is_cuda_uma(int dev) noexcept {
#if defined(__linux__) && defined(STRATA_CUDA_HW_TOPO_HAS_CUDA)
    static std::atomic<int> cache[kMaxCachedDevices];  // 0 = unknown, 1 = discrete, 2 = integrated UMA
    if (dev >= 0 && dev < kMaxCachedDevices) {
        const int c = cache[dev].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    int integrated = 0;
    bool uma = false;
    if (dev >= 0 && cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess) {
        uma = (integrated != 0);
    } else {
        (void) cudaGetLastError();
    }
    if (dev >= 0 && dev < kMaxCachedDevices) {
        cache[dev].store(uma ? 2 : 1, std::memory_order_relaxed);
    }
    return uma;
#else
    (void) dev;
    return false;
#endif
}

size_t cuda_uma_clamp_free_current_device(size_t free_b, size_t total_b, bool force_when_env_unset) noexcept {
#if defined(__linux__) && defined(STRATA_CUDA_HW_TOPO_HAS_CUDA)
    if (strata::poly::vram_physical_on()) return free_b;
    if (!resolve_cuda_uma_clamp_active(cuda_uma_drop_env_mode(), active_cuda_tier_defaults().cuda_uma_drop,
                                       force_when_env_unset)) {
        return free_b;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return free_b;
    }
    if (!is_cuda_uma(dev)) return free_b;
    std::optional<uint64_t> avail_b;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line + 13, "%llu", &kb) == 1 && kb > 0) {
                    avail_b = static_cast<uint64_t>(kb) * 1024ULL;
                }
                break;
            }
        }
        std::fclose(f);
    }
    return cuda_uma_effective_free_bytes(free_b, total_b, avail_b, true);
#else
    (void) total_b;
    (void) force_when_env_unset;
    return free_b;
#endif
}

namespace {

bool is_sm121_gb10_uma_current_hw() noexcept {
    return is_cuda_sm121_gb10_128g_uma_hw(cuda_hw_topo());
}

bool is_sm120_96g_linux_hw_dev(int dev) noexcept {
    const CudaHwTopo& t = cuda_hw_topo(dev);
    return !t.is_windows && !t.is_wddm &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(80) << 30);
}

bool is_moe_router_sm120_hw_dev(int dev, bool all_cached, bool split) noexcept {
    if (split) return false;
    const CudaHwTopo& topo = cuda_hw_topo(dev);
    CudaTierContext ctx{};
    ctx.all_cached = all_cached;
    ctx.split = split;
    return is_cuda_sm120_96g_linux_tier(topo, ctx) ||
           is_cuda_sm121_gb10_128g_uma_tier(topo, ctx) ||
           is_cuda_sm89_24g_linux_partial_tier(topo, ctx) ||
           is_cuda_sm89_16g_wddm_tier(topo, ctx) ||
           is_cuda_sm120_8g_wddm_tier(topo, ctx);
}

void ensure_cuda_tier_query_registered() noexcept {
    static std::once_flag once;
    std::call_once(once, []() noexcept {
        detail::ActiveCudaTierRawStore& raw = detail::active_cuda_tier_raw_store();
        raw.muse_nvfp4_high_sm_fn.store(&cuda_muse_nvfp4_high_sm_device, std::memory_order_release);
        raw.muse_attn_high_sm_fn.store(&cuda_muse_attn_high_sm_device, std::memory_order_release);
        raw.is_sm121_gb10_uma_fn.store(&is_sm121_gb10_uma_current_hw, std::memory_order_release);
        raw.is_sm120_96g_linux_hw_fn.store(&is_sm120_96g_linux_hw_dev, std::memory_order_release);
        raw.is_moe_router_sm120_hw_fn.store(&is_moe_router_sm120_hw_dev, std::memory_order_release);
        raw.uma_clamp_free_fn.store(&cuda_uma_clamp_free_current_device, std::memory_order_release);
        detail::sync_cuda_tier_raw_store(active_cuda_tier_defaults());
    });
}

struct CudaTierQueryRegistrar {
    CudaTierQueryRegistrar() noexcept {
        ensure_cuda_tier_query_registered();
    }
};

const CudaTierQueryRegistrar g_cuda_tier_query_registrar{};

}  // namespace

void cuda_tier_query_register_anchor() noexcept {
    ensure_cuda_tier_query_registered();
    (void) &g_cuda_tier_query_registrar;
}

}  // namespace strata::poly::cuda_detail
