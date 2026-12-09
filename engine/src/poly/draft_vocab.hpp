// src/poly/draft_vocab.hpp - opt-in curated draft vocabulary loader for strata-poly.
//
// Reads a raw little-endian int32 token-ID list (such as `terminal/data/draft_vocab.bin`, 106,299 EN+CJK tokens)
// and strictly validates alignment, bounds, and uniqueness while preserving exact file order (so argmax tie-breaking
// matches the lowest draft index).
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace strata::poly {

/// Loads and strictly validates a raw little-endian int32 draft vocabulary file (such as `terminal/data/draft_vocab.bin`).
/// Fails with a descriptive message in `err` when the file is missing, empty, misaligned, exceeds `n_vocab`,
/// contains out-of-range IDs, or contains duplicate token IDs. Preserves exact file order in `out`.
inline bool load_draft_vocab_file(const std::string& path, int64_t n_vocab, std::vector<int32_t>& out,
                                  std::string& err) {
    out.clear();
    if (path.empty()) {
        err = "draft vocab file path is empty";
        return false;
    }
    if (n_vocab <= 0) {
        err = "invalid model vocabulary size " + std::to_string(n_vocab);
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open draft vocabulary file '" + path + "'";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) {
        err = "draft vocabulary file '" + path + "' is empty";
        return false;
    }
    if ((sz % 4) != 0) {
        err = "draft vocabulary file '" + path + "' has size " + std::to_string((long long) sz) +
              " bytes (must be a non-empty multiple of 4)";
        return false;
    }
    const int64_t count = (int64_t) (sz / 4);
    if (count > n_vocab) {
        err = "draft vocabulary file '" + path + "' has " + std::to_string(count) +
              " entries, exceeding model vocabulary size " + std::to_string(n_vocab);
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t) sz);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        err = "failed reading draft vocabulary file '" + path + "'";
        return false;
    }
    std::vector<int32_t> ids((size_t) count);
    std::vector<uint8_t> seen((size_t) n_vocab, 0u);
    for (int64_t i = 0; i < count; ++i) {
        const size_t o = (size_t) i * 4u;
        const uint32_t u = (uint32_t) raw[o] | ((uint32_t) raw[o + 1] << 8) | ((uint32_t) raw[o + 2] << 16) |
                           ((uint32_t) raw[o + 3] << 24);
        const int32_t id = static_cast<int32_t>(u);
        if (id < 0 || (int64_t) id >= n_vocab) {
            err = "draft vocabulary file '" + path + "' contains out-of-range token id " + std::to_string(id) +
                  " at index " + std::to_string(i) + " (vocab size " + std::to_string(n_vocab) + ")";
            return false;
        }
        if (seen[(size_t) id]) {
            err = "draft vocabulary file '" + path + "' contains duplicate token id " + std::to_string(id) +
                  " at index " + std::to_string(i);
            return false;
        }
        seen[(size_t) id] = 1u;
        ids[(size_t) i] = id;
    }
    out = std::move(ids);
    return true;
}

}  // namespace strata::poly
