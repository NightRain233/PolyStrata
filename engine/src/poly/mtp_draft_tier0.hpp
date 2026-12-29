// src/poly/mtp_draft_tier0.hpp - Pure C++17 policy helpers for 2-tier curated MTP draft vocabulary
// (zero extra VRAM, exact Tier-1 fallback when Tier-0 confidence is below threshold).
#pragma once

#include "cuda_hw_topo.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::poly {

inline constexpr float kMtpDraftTier0FallbackThresh = 0.35f;
inline constexpr int kMtpDraftTier0MinRows = 1024;

/// Length of the initial strictly-ascending base vocabulary prefix `[0 .. prefix_len)` in `ids`.
/// Extended multi-script `draft_vocab*.bin` files store `base + added`, where `[0 .. prefix_len)`
/// is the strictly-ascending English+code+control base (`40,525` rows) and `[prefix_len .. size)`
/// holds appended script blocks.
inline int draft_vocab_base_prefix_len(const std::vector<int32_t>& ids) noexcept {
    if (ids.empty()) return 0;
    size_t len = 1;
    while (len < ids.size() && ids[len] > ids[len - 1]) ++len;
    return static_cast<int>(len);
}

/// Resolve the active Tier-0 curated MTP draft row count for a single `draft_step()`.
/// Returns `0` (full curated vocabulary) whenever any eligibility gate fails or `last_token`
/// is not a member of the strictly-ascending Tier-0 base prefix `[0 .. tier0)` (immediate
/// full-vocab bypass for appended CJK / multilingual / rare tokens).
inline int resolve_mtp_draft_tier0_rows(int tier_default_rows, int head_rows, bool curated_indexed,
                                        bool has_sub, bool has_dmtp, bool stoch_active,
                                        int base_prefix_len, int32_t last_token,
                                        const std::vector<int32_t>& vocab_ids) noexcept {
    if (tier_default_rows <= 0 || head_rows <= 0 || !curated_indexed || has_sub || has_dmtp || stoch_active ||
        vocab_ids.empty() || base_prefix_len < kMtpDraftTier0MinRows) {
        return 0;
    }
    const int vocab_size =
        vocab_ids.size() > static_cast<size_t>(std::numeric_limits<int>::max())
            ? std::numeric_limits<int>::max()
            : static_cast<int>(vocab_ids.size());
    const int max_prefix = std::min(base_prefix_len, vocab_size);
    const int tier0 = std::min(tier_default_rows, max_prefix);
    if (tier0 < kMtpDraftTier0MinRows || tier0 >= head_rows || last_token < 0) return 0;
    if (!std::binary_search(vocab_ids.begin(), vocab_ids.begin() + tier0, last_token)) return 0;
    return tier0;
}

/// True when the Tier-0 softmax top-1 probability is non-finite or strictly below `thresh`,
/// requiring exact scoring of the remaining Tier-1 slice `[tier0 .. head_rows)`.
inline bool mtp_draft_tier0_needs_fallback(float tier0_prob,
                                           float thresh = kMtpDraftTier0FallbackThresh) noexcept {
    return !std::isfinite(tier0_prob) || tier0_prob < thresh;
}

/// Active CUDA tier default for 2-tier curated MTP draft vocabulary Tier-0 rows.
/// Returns `0` unconditionally on Metal, HIP, and SYCL, and on unpromoted/rolled-back CUDA tiers.
inline int mtp_draft_tier0_default_rows() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().mtp_draft_tier0_rows;
#else
    return 0;
#endif
}

}  // namespace strata::poly
