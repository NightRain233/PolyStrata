// engine/sycl/src/poly/xe_caps.hpp - pure C++ capability policy for Xe2 2D block I/O & SG16 DPAS (#775).
// Kept free of SYCL headers so host-only unit tests can include and verify it without a SYCL toolchain.
#pragma once

#include <cstdlib>
#include <cstring>

namespace strata::poly::xe_caps {

// Mirrors strata::gpu::IntelGpuGen without requiring SYCL headers.
enum class IntelGpuGen : int { Unknown = 0, Alchemist = 1, Battlemage = 2 };

// Classify an Intel GPU device name string (PCI ID "[0x....]" or marketing name like "Arc(TM) A770" / "B580").
inline IntelGpuGen classify_intel_gpu_name(const char* name) noexcept {
    if (!name || !std::strstr(name, "Intel")) return IntelGpuGen::Unknown;
    if (const char* b = std::strstr(name, "[0x")) {
        char* end = nullptr;
        const unsigned long id = std::strtoul(b + 1, &end, 16);
        if (end && end > b + 3) {
            if (id >= 0xE200ul && id <= 0xE2FFul) return IntelGpuGen::Battlemage;                  // BMG-G21 / G31
            if ((id >= 0x5690ul && id <= 0x56BFul) || id == 0x56C0ul || id == 0x56C1ul)
                return IntelGpuGen::Alchemist;                                                     // DG2 / ACM
        }
    }
    if (std::strstr(name, "Battlemage")) return IntelGpuGen::Battlemage;
    if (std::strstr(name, "Alchemist")) return IntelGpuGen::Alchemist;
    const size_t len = std::strlen(name);
    for (size_t i = 0; i + 2 < len; ++i) {
        if ((i > 0 && name[i - 1] != ' ') || (name[i] != 'A' && name[i] != 'B')) continue;
        size_t j = i + 1;
        while (j < len && name[j] >= '0' && name[j] <= '9') ++j;
        const size_t digits = j - i - 1;
        if (digits < 2 || digits > 3) continue;
        if (j < len && (name[j] == 'M' || name[j] == 'm')) ++j;
        if (j < len && name[j] != ' ' && name[j] != '(') continue;
        return name[i] == 'B' ? IntelGpuGen::Battlemage : IntelGpuGen::Alchemist;
    }
    return IntelGpuGen::Unknown;
}

// Parse optional STRATA_INTEL_GEN override ("battlemage" / "alchemist" / "unknown"); returns -1 when unset/invalid.
inline int parse_intel_gen_override(const char* env_val) noexcept {
    if (!env_val || env_val[0] == '\0') return -1;
    if (std::strcmp(env_val, "battlemage") == 0) return (int) IntelGpuGen::Battlemage;
    if (std::strcmp(env_val, "alchemist") == 0) return (int) IntelGpuGen::Alchemist;
    if (std::strcmp(env_val, "unknown") == 0) return (int) IntelGpuGen::Unknown;
    return -1;
}

// Xe2+ (Battlemage / Lunar Lake / Panther Lake / PVC) supports SPV_INTEL_2d_block_io (__spirv_Subgroup2DBlockLoad*)
// and sub-group-16 DPAS (nsize == 16). Intel Arc Alchemist (DG2 / ACM-G10/G11/G12) lacks 2D block I/O hardware and
// uses SG8 DPAS (nsize == 8), so any Xe2 2D-block / SG16-DPAS kernel must be disabled on Alchemist and on unknown
// GPUs lacking SG16 DPAS.
constexpr bool xe2_2d_block_supported(IntelGpuGen gen, bool has_sg16_dpas) noexcept {
    if (gen == IntelGpuGen::Alchemist) return false;
    return gen == IntelGpuGen::Battlemage || has_sg16_dpas;
}

// Default-on Xe2 path (fused attention, MMQ XMX, dense DPAS, chunked GDN): "0" disables; otherwise requires Xe2/SG16.
inline bool resolve_default_on_xe2(const char* env_val, IntelGpuGen gen, bool has_sg16_dpas) noexcept {
    if (env_val && env_val[0] == '0') return false;
    return xe2_2d_block_supported(gen, has_sg16_dpas);
}

// Opt-in Xe2 path (Q4 pattn, Q4 dec tile, Q4 idx XMX): requires both "1" and Xe2/SG16 hardware support.
inline bool resolve_opt_in_xe2(const char* env_val, IntelGpuGen gen, bool has_sg16_dpas) noexcept {
    if (!(env_val && env_val[0] == '1')) return false;
    return xe2_2d_block_supported(gen, has_sg16_dpas);
}

}  // namespace strata::poly::xe_caps
