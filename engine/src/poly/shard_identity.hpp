// src/poly/shard_identity.hpp - lightweight per-shard identity span (size + head/tail up to 1 MiB).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Non-owning view of one model shard's identity bytes (size + first/last `edge` bytes, up to 1 MiB).
/// Remains valid even after `Shards::release_single_tensor_shard()` unmaps a dedicated PLE shard.
struct ModelShardIdentity {
    uint64_t size = 0;
    const uint8_t* head = nullptr;
    const uint8_t* tail = nullptr;
    size_t edge = 0;
};

}  // namespace strata::poly
