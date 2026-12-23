// engine/src/poly/sycl_xe_caps_test.cpp - host-only unit tests for SYCL Xe2 / Alchemist capability policy (#775).
#include "xe_caps.hpp"

#include <cstdio>

using namespace strata::poly::xe_caps;

namespace {
int checks = 0;
int failed = 0;

void expect(bool cond, const char* msg) {
    ++checks;
    if (!cond) {
        ++failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}
}  // namespace

int main() {
    // 1. Alchemist never supports Xe2 2D block I/O / SG16 DPAS, even if a driver reports nsize == 16.
    expect(!xe2_2d_block_supported(IntelGpuGen::Alchemist, false), "Alchemist + no SG16 -> false");
    expect(!xe2_2d_block_supported(IntelGpuGen::Alchemist, true), "Alchemist + SG16 reported -> still false");

    // 2. Battlemage supports Xe2 2D block I/O / SG16 DPAS; Unknown requires SG16 DPAS.
    expect(xe2_2d_block_supported(IntelGpuGen::Battlemage, true), "Battlemage + SG16 -> true");
    expect(xe2_2d_block_supported(IntelGpuGen::Battlemage, false), "Battlemage -> true");
    expect(xe2_2d_block_supported(IntelGpuGen::Unknown, true), "Unknown (PVC / Xe3) + SG16 -> true");
    expect(!xe2_2d_block_supported(IntelGpuGen::Unknown, false), "Unknown + no SG16 -> false");

    // 3. Default-on and opt-in env resolvers.
    expect(!resolve_default_on_xe2(nullptr, IntelGpuGen::Alchemist, false),
           "default-on unset on Alchemist -> auto-disabled");
    expect(!resolve_default_on_xe2("1", IntelGpuGen::Alchemist, true),
           "default-on =1 on Alchemist -> still disabled (no 2D block HW)");
    expect(resolve_default_on_xe2(nullptr, IntelGpuGen::Battlemage, true),
           "default-on unset on Battlemage -> enabled");
    expect(!resolve_default_on_xe2("0", IntelGpuGen::Battlemage, true),
           "default-on =0 on Battlemage -> disabled by user");
    expect(!resolve_opt_in_xe2(nullptr, IntelGpuGen::Battlemage, true),
           "opt-in unset on Battlemage -> disabled");
    expect(resolve_opt_in_xe2("1", IntelGpuGen::Battlemage, true),
           "opt-in =1 on Battlemage -> enabled");
    expect(!resolve_opt_in_xe2("1", IntelGpuGen::Alchemist, false),
           "opt-in =1 on Alchemist -> disabled");

    // 4. Intel GPU name / PCI ID classification.
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) A770 Graphics") == IntelGpuGen::Alchemist,
           "Arc A770 -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) A750 Graphics") == IntelGpuGen::Alchemist,
           "Arc A750 -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) A770M Graphics") == IntelGpuGen::Alchemist,
           "Mobile Arc A770M -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) A730M Graphics") == IntelGpuGen::Alchemist,
           "Mobile Arc A730M -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) A550M Graphics") == IntelGpuGen::Alchemist,
           "Mobile Arc A550M -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) A370M Graphics") == IntelGpuGen::Alchemist,
           "Mobile Arc A370M -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) Pro A30M Graphics") == IntelGpuGen::Alchemist,
           "Mobile Arc Pro A30M -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Graphics [0x56a0]") == IntelGpuGen::Alchemist,
           "PCI 0x56a0 (ACM-G10) -> Alchemist");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) B580 Graphics") == IntelGpuGen::Battlemage,
           "Arc B580 -> Battlemage");
    expect(classify_intel_gpu_name("Intel(R) Arc(TM) Pro B70 Graphics [0xe223]") == IntelGpuGen::Battlemage,
           "Arc Pro B70 / PCI 0xe223 -> Battlemage");
    expect(classify_intel_gpu_name("Intel(R) Data Center GPU Max 1550") == IntelGpuGen::Unknown,
           "PVC Max 1550 -> Unknown (uses SG16 DPAS probe)");
    expect(classify_intel_gpu_name("NVIDIA GeForce RTX 5060") == IntelGpuGen::Unknown,
           "Non-Intel GPU -> Unknown");

    // 5. STRATA_INTEL_GEN override parser.
    expect(parse_intel_gen_override("alchemist") == (int) IntelGpuGen::Alchemist, "override alchemist");
    expect(parse_intel_gen_override("battlemage") == (int) IntelGpuGen::Battlemage, "override battlemage");
    expect(parse_intel_gen_override("unknown") == (int) IntelGpuGen::Unknown, "override unknown");
    expect(parse_intel_gen_override(nullptr) == -1 && parse_intel_gen_override("bogus") == -1,
           "unset/invalid override -> -1");

    std::printf("poly_sycl_xe_caps_test: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
