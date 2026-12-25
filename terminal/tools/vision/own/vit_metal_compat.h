// tools/vision/own/vit_metal_compat.h - macOS 15 SDK Metal 4 availability helper and STRATA_METAL_FORCE_M3 parser.
#pragma once

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdlib>

namespace strata_vit {

inline bool vit_dev_supports_metal4(id<MTLDevice> dev) {
    if (@available(macOS 26.0, *)) {
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
        return [dev supportsFamily:MTLGPUFamilyMetal4];
#else
        // MTLGPUFamilyMetal4 == 5002 (introduced in macOS 26.0 SDK).
        return [dev supportsFamily:static_cast<MTLGPUFamily>(5002)];
#endif
    }
    return false;
}

inline bool vit_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    auto eq = [&](const char* lit) {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(v[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    return eq("1") || eq("on") || eq("true") || eq("yes");
}

}  // namespace strata_vit
