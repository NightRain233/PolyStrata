#pragma once
#include "strata/gpu/metal.hpp"
#include "pipeline_cache.hpp"
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <climits>
#include <cstdint>
#include <cstdlib>
#endif
namespace strata::poly::metal_detail {
// `name` in the folder metal/ beside the running program (its real path), or empty where that is not known
inline std::string beside_program(const std::string& name) {
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string raw(size + 1, '\0');
    if (_NSGetExecutablePath(raw.data(), &size) != 0) return {};
    char real[PATH_MAX];
    if (!realpath(raw.c_str(), real)) return {};
    const std::string exe(real);
    return exe.substr(0, exe.find_last_of('/') + 1) + "metal/" + name;
#else
    (void) name;
    return {};
#endif
}
// A kernel's source at the path compiled in (the source tree an engine is built in, as setup builds it), else the file
// of the same name in metal/ beside the program: a packaged engine keeps its sources there.
inline std::string read_source(const char* path) {
    std::ifstream f(path);
    std::string other;
    if (!f) {
        const std::string p(path);
        other = beside_program(p.substr(p.find_last_of('/') + 1));
        if (!other.empty()) f.open(other);
    }
    if (!f)
        throw std::runtime_error(std::string("cannot read Metal kernel: ") + path + (other.empty() ? "" : " or " + other));
    return std::string(std::istreambuf_iterator<char>(f), {});
}
template<class Args>
void resolve_default_resources(const Args& args, gpu::metal::Resources& resources) {
    auto has_indirect_table2 = [](const auto& r) -> bool {
        if constexpr (requires { r.indirect_table2; }) return r.indirect_table2 != nullptr;
        else return false;
    };
    if (!resources.complete && !resources.indirect_table && !has_indirect_table2(resources)) {
        if constexpr (requires { args.p; }) resources = {args.p, std::size(args.p), true};
    }
}
template<class Args>
void dispatch_with_pipeline(MTL::ComputePipelineState* p, const Args& args, void* stream,
                            gpu::metal::Grid groups, uint32_t threads, gpu::metal::Resources resources = {},
                            size_t threadgroup_bytes = 0) {
    resolve_default_resources(args, resources);
    auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), p, &args, sizeof(args), groups, {threads,1,1},
                                   threadgroup_bytes, resources);
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
}
template<class Args>
gpu::Error dispatch_indirect_with_pipeline(MTL::ComputePipelineState* p, const Args& args, void* stream,
                                           const void* indirect_buf, size_t indirect_offset,
                                           uint32_t threads, gpu::metal::Resources resources = {},
                                           size_t threadgroup_bytes = 0) {
    resolve_default_resources(args, resources);
    return gpu::metal::dispatch_indirect(static_cast<gpu::Stream>(stream), p, &args, sizeof(args),
                                         indirect_buf, indirect_offset, {threads, 1, 1},
                                         threadgroup_bytes, resources);
}
template<class Args>
gpu::Error try_dispatch_indirect(const char* library, const std::string& source, const char* name,
                                 const Args& args, void* stream,
                                 const void* indirect_buf, size_t indirect_offset,
                                 uint32_t threads, gpu::metal::Resources resources = {},
                                 size_t threadgroup_bytes = 0, bool fast_math = false) {
    std::string error;
    auto* p = strata::poly::metal_detail::pipeline(library, source.c_str(), name, error, fast_math);
    if (!p) return gpu::kErrorUnsupported;
    return dispatch_indirect_with_pipeline(p, args, stream, indirect_buf, indirect_offset,
                                           threads, resources, threadgroup_bytes);
}
template<class Args>
void dispatch(const char* library, const std::string& source, const char* name, const Args& args,
              void* stream, gpu::metal::Grid groups, uint32_t threads, gpu::metal::Resources resources = {},
              size_t threadgroup_bytes = 0, bool fast_math = false) {
    std::string error;
    auto* p = strata::poly::metal_detail::pipeline(library, source.c_str(), name, error, fast_math);
    if (!p) throw std::runtime_error(error);
    dispatch_with_pipeline(p, args, stream, groups, threads, resources, threadgroup_bytes);
}
template<class Args>
void dispatch_msl41(const char* library, const std::string& source, const char* name, const Args& args,
                    void* stream, gpu::metal::Grid groups, uint32_t threads, gpu::metal::Resources resources = {},
                    size_t threadgroup_bytes = 0, bool fast_math = false) {
    std::string error;
    auto* p = strata::poly::metal_detail::pipeline_msl41(library, source.c_str(), name, error, fast_math);
    if (!p) throw std::runtime_error(error);
    dispatch_with_pipeline(p, args, stream, groups, threads, resources, threadgroup_bytes);
}
}
