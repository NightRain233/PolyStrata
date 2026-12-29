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

inline bool vit_dev_supports_apple10(id<MTLDevice> dev) {
    if (@available(macOS 26.0, *)) {
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
        return [dev supportsFamily:MTLGPUFamilyApple10];
#else
        // MTLGPUFamilyApple10 == 1010 (introduced in macOS 26.0 SDK).
        return [dev supportsFamily:static_cast<MTLGPUFamily>(1010)];
#endif
    }
    return false;
}

inline bool vit_str_ieq(const char* v, const char* lit) {
    if (!v) return false;
    for (size_t i = 0;; ++i) {
        unsigned char a = static_cast<unsigned char>(v[i]);
        unsigned char b = static_cast<unsigned char>(lit[i]);
        if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
        if (a != b) return false;
        if (b == 0) return true;
    }
}

inline bool vit_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return vit_str_ieq(v, "1") || vit_str_ieq(v, "on") || vit_str_ieq(v, "true") || vit_str_ieq(v, "yes");
}

inline bool vit_env_falsy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return vit_str_ieq(v, "0") || vit_str_ieq(v, "off") || vit_str_ieq(v, "false") || vit_str_ieq(v, "no");
}

}  // namespace strata_vit
