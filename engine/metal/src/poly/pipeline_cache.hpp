// metal/src/poly/pipeline_cache.hpp - Opt-in persistent MTLBinaryArchive cache for strata-poly Metal pipelines.
#pragma once

#include <cstdint>
#include <string>

namespace MTL {
class ComputePipelineState;
}  // namespace MTL

namespace strata::poly::metal_detail {

/// Compile or retrieve a Metal compute pipeline state for strata-poly.
/// When STRATA_METAL_ARCHIVE_DIR is unset/empty (default OFF) or STRATA_METAL_PROF > 0,
/// delegates directly to gpu::metal::pipeline(...) for a byte-identical default path and full profiler names.
MTL::ComputePipelineState* pipeline(const char* source_name, const char* source, const char* function,
                                    std::string& err, bool fast_math = false);

/// True iff the active Metal device supports Apple GPU family 11 (Apple11 / Metal 4.1).
/// Process-cached; never throws.
bool metal_device_supports_apple11() noexcept;

/// Compile or retrieve a Metal 4.1 (MTLLanguageVersion4_1) compute pipeline state for strata-poly.
/// Fails closed (returns nullptr and sets `err`) if !metal_device_supports_apple11().
/// Caches libraries/pipelines in-memory (and in MTLBinaryArchive when STRATA_METAL_ARCHIVE_DIR is active)
/// under distinct "msl41" keys so MSL 4.0 and MSL 4.1 artifacts never collide.
MTL::ComputePipelineState* pipeline_msl41(const char* source_name, const char* source, const char* function,
                                          std::string& err, bool fast_math = false);

/// Atomically persist any dirty MTLBinaryArchive entries to disk. Never throws.
void flush_pipeline_archives() noexcept;

/// True iff persistent Metal binary archive caching is currently active (archive dir set and prof_level() == 0).
bool pipeline_archive_enabled() noexcept;

struct PipelineArchiveStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t archives_loaded = 0;
    uint64_t archives_saved = 0;
    uint64_t corrupt_recovered = 0;
    uint64_t save_errors = 0;
};

PipelineArchiveStats pipeline_archive_stats() noexcept;

/// Test-only runtime override for STRATA_METAL_ARCHIVE_DIR.
/// Pass nullptr to restore environment-variable mode, "" to force OFF, or a directory path to enable.
/// Clears in-memory library/archive/pipeline tables and resets stats so one test binary can simulate
/// Cold Boot -> Flush -> Warm Boot cleanly while keeping previously returned pipeline pointers alive.
void set_pipeline_archive_dir_for_test(const char* dir);

/// Test-only deterministic SHA-256 hex digest helper matching production archive key derivation.
std::string compute_pipeline_archive_key_for_test(const char* source_name, const char* source, bool fast_math,
                                                  bool icb_on, const char* dev_name, const char* arch_name,
                                                  const char* os_ver, const char* os_rel,
                                                  bool msl41 = false);

}  // namespace strata::poly::metal_detail
