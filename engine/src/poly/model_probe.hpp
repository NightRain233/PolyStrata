// src/poly/model_probe.hpp - Fast, read-only GGUF header inspection for `strata-poly --probe-model`.
//
// Pure host C++20 header with zero GPU/CUDA/Metal/HIP/SYCL initialization, allocation, or weight reads.
// Uses only lightweight headers (no <filesystem>, <iostream>, <chrono>, or <regex>) so nvcc/clang/MSVC
// compile times stay fast. Supports single-file and multi-shard GGUFs (`-00001-of-0000N.gguf` / `split.count`),
// aligns tensor classification with `engine.cpp` and `terminal/serve/models.py`, and emits schema v1 JSON.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#else
#include <sys/stat.h>
#endif

namespace strata::poly {

inline constexpr int kModelProbeSchemaVersion = 1;
inline constexpr int kModelProbeMaxSplits = 4096;

struct ModelProbeResult {
    bool valid_gguf = false;  // false when input file is missing, unreadable, corrupt, or not GGUF (exit 2)
    int schema_version = kModelProbeSchemaVersion;
    bool supported = false;
    std::string reason;
    std::string arch;
    std::string backend;
    uint64_t total_file_bytes = 0;
    uint64_t dense_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t ple_bytes = 0;
    int64_t n_layer = 0;
    int64_t n_ctx_train = 0;
    int64_t expert_count = 0;
    int64_t expert_used_count = 0;
    bool has_mtp = false;
    uint64_t kv_per_token_f16_bytes = 0;
    std::vector<std::string> supported_kv_formats;
    std::string default_kv_format;
    bool ple_direct_supported = false;
    uint64_t min_working_set_bytes = 0;
    int split_count = 1;
    bool split_complete = true;
};

inline const char* compile_time_backend_name() noexcept {
#if defined(STRATA_GPU_METAL)
    return "metal";
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return "hip";
#elif defined(STRATA_GPU_SYCL)
    return "sycl";
#elif defined(STRATA_NO_GPU)
    return "cpu";
#else
    return "cuda";
#endif
}

inline uint64_t probe_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return a > (std::numeric_limits<uint64_t>::max)() - b ? (std::numeric_limits<uint64_t>::max)() : a + b;
}

inline uint64_t probe_sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    if (a > (std::numeric_limits<uint64_t>::max)() / b) return (std::numeric_limits<uint64_t>::max)();
    return a * b;
}

/// Escape an arbitrary byte string as an RFC 8259 JSON string body (without surrounding quotes).
/// Preserves valid UTF-8 sequences and replaces invalid byte sequences with `\ufffd`.
inline std::string probe_json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 8);
    const size_t n = raw.size();
    const auto is_cont = [](unsigned char b) noexcept { return (b & 0xC0u) == 0x80u; };

    for (size_t i = 0; i < n;) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < 0x80u) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            ++i;
            continue;
        }
        // Valid 2-byte UTF-8: C2..DF, 80..BF
        if (c >= 0xC2u && c <= 0xDFu && i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
            if (is_cont(c1)) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                i += 2;
                continue;
            }
        }
        // Valid 3-byte UTF-8 (rejects overlong E0 80..9F and UTF-16 surrogates ED A0..BF)
        if (c >= 0xE0u && c <= 0xEFu && i + 2 < n) {
            const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
            const bool c1_ok = (c == 0xE0u)   ? (c1 >= 0xA0u && c1 <= 0xBFu)
                               : (c == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                              : is_cont(c1);
            if (c1_ok && is_cont(c2)) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                i += 3;
                continue;
            }
        }
        // Valid 4-byte UTF-8 (rejects overlong F0 80..8F and codepoints > U+10FFFF)
        if (c >= 0xF0u && c <= 0xF4u && i + 3 < n) {
            const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(raw[i + 3]);
            const bool c1_ok = (c == 0xF0u)   ? (c1 >= 0x90u && c1 <= 0xBFu)
                               : (c == 0xF4u) ? (c1 >= 0x80u && c1 <= 0x8Fu)
                                              : is_cont(c1);
            if (c1_ok && is_cont(c2) && is_cont(c3)) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                out.push_back(static_cast<char>(c3));
                i += 4;
                continue;
            }
        }
        // Invalid UTF-8 byte: replace with JSON escape for U+FFFD and advance 1 byte.
        out += "\\ufffd";
        ++i;
    }
    return out;
}

inline bool is_ple_tensor_name(const std::string& name) noexcept {
    return name.find("per_layer_token_embd") != std::string::npos;
}

inline bool is_routed_expert_tensor_name(const std::string& name) noexcept {
    static constexpr const char* kDotPatterns[] = {
        ".ffn_gate_exps.",
        ".ffn_up_exps.",
        ".ffn_down_exps.",
        ".ffn_gate_up_exps.",
    };
    for (const char* pat : kDotPatterns) {
        if (name.find(pat) != std::string::npos) return true;
    }
    static constexpr const char* kTailPatterns[] = {
        ".ffn_gate_exps",
        ".ffn_up_exps",
        ".ffn_down_exps",
        ".ffn_gate_up_exps",
    };
    for (const char* pat : kTailPatterns) {
        const size_t n = std::strlen(pat);
        if (name.size() >= n && name.compare(name.size() - n, n, pat) == 0) return true;
    }
    return false;
}

/// Parse llama.cpp split suffix `...-NNNNN-of-MMMMM.gguf`.
/// On match, sets `num_pos` (offset of the 5-digit shard number), `shard_no` (1..shard_count), `shard_count`.
inline bool parse_split_gguf_filename(const std::string& path, size_t& num_pos, int& shard_no,
                                      int& shard_count) noexcept {
    static constexpr char kTag[] = "-of-";
    const size_t at = path.rfind(kTag);
    if (at == std::string::npos || at < 6 || path[at - 6] != '-' || path.size() != at + 4 + 5 + 5 ||
        path.compare(at + 9, 5, ".gguf") != 0) {
        return false;
    }
    int no = 0;
    int cnt = 0;
    for (size_t i = 0; i < 5; ++i) {
        const char a = path[at - 5 + i];
        const char b = path[at + 4 + i];
        if (a < '0' || a > '9' || b < '0' || b > '9') return false;
        no = no * 10 + (a - '0');
        cnt = cnt * 10 + (b - '0');
    }
    if (cnt < 1 || no < 1 || no > cnt) return false;
    num_pos = at - 5;
    shard_no = no;
    shard_count = cnt;
    return true;
}

inline std::string replace_split_shard_number(const std::string& templ, size_t num_pos, int shard_index_1based) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%05d", shard_index_1based);
    std::string out = templ;
    out.replace(num_pos, 5, buf);
    return out;
}

namespace probe_detail {

inline bool meta_is_uint_or_int(const strata::MetaValue* v) noexcept {
    if (!v || !v->is_num()) return false;
    return v->type != strata::MetaType::F32 && v->type != strata::MetaType::F64 && v->type != strata::MetaType::BOOL;
}

inline int64_t meta_int_scalar(const strata::GgufFile& g, const std::string& key, int64_t def = 0) noexcept {
    const strata::MetaValue* v = g.get(key);
    if (!meta_is_uint_or_int(v)) return def;
    return static_cast<int64_t>(v->u);
}

inline int64_t meta_int_scalar_alias(const strata::GgufFile& g, const std::string& prefix,
                                     const char* primary, const char* fallback, int64_t def = 0) noexcept {
    if (const strata::MetaValue* v = g.get(prefix + primary); meta_is_uint_or_int(v)) {
        return static_cast<int64_t>(v->u);
    }
    if (fallback) {
        if (const strata::MetaValue* v = g.get(prefix + fallback); meta_is_uint_or_int(v)) {
            return static_cast<int64_t>(v->u);
        }
    }
    return def;
}

inline int64_t meta_int_first_positive(const strata::GgufFile& g, const std::string& key, int64_t def = 0) noexcept {
    const strata::MetaValue* v = g.get(key);
    if (!v) return def;
    if (meta_is_uint_or_int(v)) {
        const int64_t x = static_cast<int64_t>(v->u);
        return x > 0 ? x : def;
    }
    if (v->type == strata::MetaType::ARRAY) {
        for (const auto& item : v->items) {
            if (meta_is_uint_or_int(&item)) {
                const int64_t x = static_cast<int64_t>(item.u);
                if (x > 0) return x;
            }
        }
    }
    return def;
}

inline int64_t meta_layer_val(const strata::MetaValue* v, int64_t il, int64_t def = 0) noexcept {
    if (!v) return def;
    if (v->type == strata::MetaType::ARRAY) {
        if (il < 0 || static_cast<size_t>(il) >= v->items.size()) return def;
        const auto& item = v->items[static_cast<size_t>(il)];
        return item.is_num() ? static_cast<int64_t>(item.u) : def;
    }
    return v->is_num() ? static_cast<int64_t>(v->u) : def;
}

inline bool is_arch_supported_on_backend(const std::string& arch, const std::string& backend,
                                         std::string& reason_out) {
    if (backend == "cpu") {
        reason_out = "no GPU backend compiled (backend=cpu)";
        return false;
    }
    if (arch.empty()) {
        reason_out = "missing general.architecture in GGUF metadata";
        return false;
    }
    // Mirrors Engine::open() dispatch in engine/src/poly/engine.cpp.
    const bool all_backends =
        (arch == "glm5-next" || arch == "glm5next" || arch == "qwen35moe" || arch == "clover_moe" ||
         arch == "gemma4" || arch == "deepseek4" || arch == "lfm2moe" || arch == "flint" ||
         arch == "kolibri1" || arch == "inkling2_loop" || arch == "inkling2" || arch == "qwen4exp" ||
         arch == "muse-glimmer" || arch == "muse_glimmer");
    if (all_backends) return true;

    if (arch == "nemochonk") {
        if (backend == "sycl") {
            reason_out = "architecture 'nemochonk' is not supported on sycl backend";
            return false;
        }
        return true;
    }
    if (arch == "qwen3next") {
        if (backend == "metal" || backend == "sycl") {
            reason_out = "architecture 'qwen3next' is not supported on " + backend + " backend";
            return false;
        }
        return true;
    }
    if (arch == "laguna") {
        if (backend == "metal") {
            reason_out = "architecture 'laguna' is not supported on metal backend";
            return false;
        }
        return true;
    }
    reason_out = "unsupported architecture '" + arch + "' for strata-poly";
    return false;
}

struct KvGeomInfo {
    int64_t n_head = 0;
    int64_t n_kv = 0;
    int64_t head_dim = 0;
    int64_t v_dim = 0;
    int64_t head_dim_swa = 0;        // gemma4 attention.key_length_swa (0 if absent)
    int64_t n_rel = 0;               // inkling2 attention.relative_length (0 if absent)
    bool q35_metal_auto_q8 = false;  // matches engine.cpp:14416-14424 (scalar heads/key/value)
    bool muse_metal_auto_q8 = false; // matches engine_muse_ops.cpp:817-832
};

inline void populate_kv_format_support(const std::string& arch, const std::string& backend, bool arch_supported,
                                       const KvGeomInfo& g, std::vector<std::string>& supported_out,
                                       std::string& default_out) {
    supported_out.clear();
    default_out.clear();
    if (!arch_supported) return;

    // On Intel SYCL, quantized KV store kernels (q8_0/q4_0/int8/k8v4/nvfp4) are unported.
    if (backend == "sycl") {
        supported_out.push_back("fp16");
        default_out = "fp16";
        return;
    }

    const bool q8_geom_ok = (g.head_dim <= 0 || g.n_kv <= 0)
                                ? true
                                : (((g.n_kv * g.head_dim) % 32 == 0) && (g.v_dim <= 0 || g.v_dim == g.head_dim));
    const bool q4_geom_ok = q8_geom_ok;
    const bool head_dim_32_ok = (g.head_dim <= 0) ? true : ((g.head_dim % 32 == 0) && (g.v_dim <= 0 || g.v_dim == g.head_dim));
    const bool nvfp4_geom_ok =
        (g.head_dim <= 0)
            ? true
            : ((g.head_dim % 16 == 0) && g.head_dim <= 256 && (g.v_dim <= 0 || g.v_dim == g.head_dim) &&
               (g.n_head <= 0 || g.n_kv <= 0 || ((g.n_head % g.n_kv == 0) && (g.n_head / g.n_kv) <= 16)));
    const auto gemma_dim_ok = [](int64_t d) noexcept {
        return d <= 0 || (d % 32 == 0 && (d == 64 || d >= 128));
    };
    const bool gemma_int8_geom_ok = gemma_dim_ok(g.head_dim) && gemma_dim_ok(g.head_dim_swa);
    const bool ink_kv8_geom_ok = (g.head_dim <= 0 || g.head_dim == 128) && (g.n_rel <= 0 || g.n_rel == 16);

    supported_out.push_back("fp16");
    default_out = "fp16";

    const bool is_qwen4 = (arch == "qwen4exp");
    const bool is_qwen35 = (arch == "qwen35moe" || arch == "clover_moe");
    const bool is_muse = (arch == "muse-glimmer" || arch == "muse_glimmer");
    const bool is_inkling = (arch == "inkling2_loop" || arch == "inkling2");

    if (is_qwen4) {
        if (q8_geom_ok) supported_out.push_back("q8_0");
        if (q4_geom_ok) supported_out.push_back("q4_0");
        if ((backend == "cuda" || backend == "metal") && nvfp4_geom_ok) supported_out.push_back("nvfp4");
        if (q8_geom_ok) supported_out.push_back("k8v4");
    } else if (is_qwen35) {
        if (q8_geom_ok) supported_out.push_back("q8_0");
        if (q4_geom_ok) supported_out.push_back("q4_0");
        // Exact parity with engine.cpp:14416-14424 (qwen35moe only, not clover_moe; Metal only).
        if (backend == "metal" && arch == "qwen35moe" && g.q35_metal_auto_q8) {
            default_out = "q8_0";
        }
    } else if (is_muse) {
        if (head_dim_32_ok) supported_out.push_back("q8_0");
        if ((backend == "cuda" || backend == "metal") && nvfp4_geom_ok) supported_out.push_back("nvfp4");
        // Exact parity with engine_muse_ops.cpp:817-832 (Metal only).
        if (backend == "metal" && g.muse_metal_auto_q8 && head_dim_32_ok) {
            default_out = "q8_0";
        }
    } else if (arch == "gemma4") {
        // Gemma 4 int8/int8k KV kernels are CUDA/HIP only (unported on Metal).
        if ((backend == "cuda" || backend == "hip") && gemma_int8_geom_ok) {
            supported_out.push_back("int8");
            supported_out.push_back("int8k");
        }
    } else if (is_inkling) {
        if (head_dim_32_ok) supported_out.push_back("q8_0");
        if ((backend == "cuda" || backend == "metal") && head_dim_32_ok && ink_kv8_geom_ok) {
            supported_out.push_back("q4_0");
            supported_out.push_back("fp8");
        }
    } else if (arch == "kolibri1" || arch == "flint" || arch == "lfm2moe" || arch == "nemochonk" ||
               arch == "laguna") {
        if (q8_geom_ok) supported_out.push_back("q8_0");
    }
}

inline uint64_t estimate_kv_per_token_f16_bytes(const strata::GgufFile& meta, const std::string& arch,
                                                int64_t n_layer, const std::unordered_set<std::string>& tensor_names,
                                                KvGeomInfo& g_out) noexcept {
    g_out = KvGeomInfo{};
    if (arch.empty() || n_layer <= 0) return 0;

    const std::string p = arch + ".";
    const int64_t n_embd = meta_int_scalar(meta, p + "embedding_length", 0);
    const int64_t n_head = meta_int_first_positive(meta, p + "attention.head_count", 0);
    const int64_t n_kv = meta_int_first_positive(meta, p + "attention.head_count_kv", n_head);
    int64_t head_dim = meta_int_scalar(meta, p + "attention.key_length", 0);
    if (head_dim <= 0 && n_embd > 0 && n_head > 0) head_dim = n_embd / n_head;
    int64_t v_dim = meta_int_scalar(meta, p + "attention.value_length", head_dim);
    if (v_dim <= 0) v_dim = head_dim;

    g_out.n_head = n_head;
    g_out.n_kv = n_kv;
    g_out.head_dim = head_dim;
    g_out.v_dim = v_dim;
    g_out.head_dim_swa = meta_int_scalar(meta, p + "attention.key_length_swa", 0);
    g_out.n_rel = meta_int_scalar(meta, p + "attention.relative_length", 0);

    if (arch == "qwen35moe") {
        const strata::MetaValue* heads = meta.get("qwen35moe.attention.head_count_kv");
        const strata::MetaValue* key = meta.get("qwen35moe.attention.key_length");
        const strata::MetaValue* val = meta.get("qwen35moe.attention.value_length");
        g_out.q35_metal_auto_q8 = meta_is_uint_or_int(heads) && heads->u > 0 &&
                                  meta_is_uint_or_int(key) && key->u > 0 && (key->u % 32 == 0) &&
                                  meta_is_uint_or_int(val) && val->u == key->u;
    } else if (arch == "muse-glimmer" || arch == "muse_glimmer") {
        g_out.muse_metal_auto_q8 = n_kv > 0 && head_dim > 0 && (head_dim % 32 == 0) && v_dim == head_dim;
    }

    const auto has_tensor = [&](int64_t il, const char* suf) -> bool {
        return tensor_names.find("blk." + std::to_string(il) + "." + suf) != tensor_names.end();
    };

    // Architecture-specific formulas matching each Engine subclass's FP16 card_row_bytes().
    if (arch == "glm5-next" || arch == "glm5next") {
        const int64_t kv_rank = meta_int_scalar(meta, p + "attention.kv_lora_rank", 0);
        const int64_t idx_dim = meta_int_scalar(meta, p + "attention.indexer.key_length", 0);
        int64_t n_dsa = 0;
        for (int64_t il = 0; il < n_layer; ++il) {
            if (has_tensor(il, "attn_q_a.weight")) ++n_dsa;
        }
        if (n_dsa == 0) {
            const int64_t iv = meta_int_scalar(meta, p + "full_attention_interval", 0);
            n_dsa = iv >= 2 ? (n_layer / iv) : n_layer;
        }
        const uint64_t per_layer = probe_sat_add_u64(
            probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, kv_rank)), 2ULL),
            probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, idx_dim)), 4ULL));
        return probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, n_dsa)), per_layer);
    }

    if (arch == "deepseek4") {
        const int64_t idx_dim = meta_int_scalar(meta, p + "attention.indexer.key_length", 0);
        const strata::MetaValue* ratios = meta.get(p + "attention.compress_ratios");
        uint64_t total = 0;
        if (ratios && ratios->type == strata::MetaType::ARRAY && !ratios->items.empty()) {
            const int64_t limit = (std::min<int64_t>)(n_layer, static_cast<int64_t>(ratios->items.size()));
            for (int64_t il = 0; il < limit; ++il) {
                const int64_t r = meta_layer_val(ratios, il, 0);
                if (r == 0) continue;
                total = probe_sat_add_u64(
                    total, probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, head_dim)), 2ULL));
                if (r == 4 && idx_dim > 0) {
                    total = probe_sat_add_u64(total, probe_sat_mul_u64(static_cast<uint64_t>(idx_dim), 2ULL));
                }
            }
            return total;
        }
        if (head_dim <= 0) return 0;
        return probe_sat_mul_u64(static_cast<uint64_t>(n_layer),
                                 probe_sat_mul_u64(static_cast<uint64_t>(head_dim), 2ULL));
    }

    if (arch == "qwen4exp") {
        if (n_kv <= 0 || head_dim <= 0) return 0;
        int64_t n_attn = 0;
        const strata::MetaValue* rec = meta.get(p + "attention.recurrent_layers");
        if (rec && rec->type == strata::MetaType::ARRAY && static_cast<int64_t>(rec->items.size()) >= n_layer) {
            for (int64_t il = 0; il < n_layer; ++il) {
                if (meta_layer_val(rec, il, 0) == 0) ++n_attn;
            }
        } else {
            const int64_t iv = meta_int_scalar(meta, p + "full_attention_interval", 4);
            if (iv >= 2) {
                for (int64_t il = 0; il < n_layer; ++il) {
                    if (((il + 1) % iv) == 0) ++n_attn;
                }
            } else {
                n_attn = n_layer;
            }
        }
        const uint64_t per_layer =
            probe_sat_mul_u64(static_cast<uint64_t>(n_kv),
                              probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
        uint64_t total = probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, n_attn)), per_layer);
        const int64_t idx_dim = meta_int_scalar(meta, p + "attention.indexer.key_length", 0);
        const strata::MetaValue* cr = meta.get(p + "attention.compress_ratios");
        if (idx_dim > 0 && cr && cr->type == strata::MetaType::ARRAY && !cr->items.empty()) {
            const int64_t limit = (std::min<int64_t>)(n_layer, static_cast<int64_t>(cr->items.size()));
            for (int64_t il = 0; il < limit; ++il) {
                const int64_t r = meta_layer_val(cr, il, 0);
                if (r > 0) {
                    const uint64_t idx_elems = static_cast<uint64_t>((std::max<int64_t>)(1, idx_dim / r));
                    total = probe_sat_add_u64(total, probe_sat_mul_u64(idx_elems, 4ULL));
                }
            }
        }
        return total;
    }

    if (arch == "qwen35moe" || arch == "clover_moe" || arch == "qwen3next") {
        if (n_kv <= 0 || head_dim <= 0) return 0;
        int64_t n_attn = 0;
        const strata::MetaValue* kv_arr = meta.get(p + "attention.head_count_kv");
        if (kv_arr && kv_arr->type == strata::MetaType::ARRAY &&
            static_cast<int64_t>(kv_arr->items.size()) >= n_layer) {
            bool any_zero = false;
            for (int64_t il = 0; il < n_layer; ++il) {
                if (meta_layer_val(kv_arr, il, 0) > 0) ++n_attn;
                else any_zero = true;
            }
            if (!any_zero) {
                const int64_t iv = meta_int_scalar(meta, p + "full_attention_interval", 0);
                if (iv >= 2) {
                    n_attn = 0;
                    for (int64_t il = 0; il < n_layer; ++il) {
                        if (((il + 1) % iv) == 0) ++n_attn;
                    }
                }
            }
        } else {
            const int64_t iv = meta_int_scalar(meta, p + "full_attention_interval", 4);
            if (iv >= 2) {
                for (int64_t il = 0; il < n_layer; ++il) {
                    if (((il + 1) % iv) == 0) ++n_attn;
                }
            } else {
                n_attn = n_layer;
            }
        }
        const uint64_t per_layer =
            probe_sat_mul_u64(static_cast<uint64_t>(n_kv),
                              probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
        return probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, n_attn)), per_layer);
    }

    if (arch == "gemma4") {
        if (head_dim <= 0) return 0;
        const strata::MetaValue* pat = meta.get(p + "attention.sliding_window_pattern");
        const strata::MetaValue* kv_v = meta.get(p + "attention.head_count_kv");
        uint64_t total = 0;
        for (int64_t il = 0; il < n_layer; ++il) {
            const bool is_swa = pat ? (meta_layer_val(pat, il, 0) != 0) : false;
            if (is_swa) continue;
            const int64_t l_kv = kv_v ? meta_layer_val(kv_v, il, n_kv) : n_kv;
            if (l_kv <= 0) continue;
            const uint64_t row = probe_sat_mul_u64(static_cast<uint64_t>(l_kv),
                                                   probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
            total = probe_sat_add_u64(total, row);
        }
        return total;
    }

    if (arch == "lfm2moe") {
        if (head_dim <= 0) return 0;
        const strata::MetaValue* kv_v = meta.get(p + "attention.head_count_kv");
        uint64_t total = 0;
        for (int64_t il = 0; il < n_layer; ++il) {
            const int64_t l_kv = kv_v ? meta_layer_val(kv_v, il, 0) : n_kv;
            if (l_kv <= 0) continue;
            const uint64_t row = probe_sat_mul_u64(static_cast<uint64_t>(l_kv),
                                                   probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
            total = probe_sat_add_u64(total, row);
        }
        return total;
    }

    if (arch == "nemochonk") {
        if (head_dim <= 0) return 0;
        const strata::MetaValue* kv_v = meta.get(p + "attention.head_count_kv");
        const int64_t idx_dim = meta_int_scalar(meta, p + "attention.indexer.key_length", 0);
        int64_t n_attn = 0;
        if (kv_v && kv_v->type == strata::MetaType::ARRAY) {
            const int64_t limit = (std::min<int64_t>)(n_layer, static_cast<int64_t>(kv_v->items.size()));
            for (int64_t il = 0; il < limit; ++il) {
                if (meta_layer_val(kv_v, il, 0) > 0) ++n_attn;
            }
        } else {
            n_attn = n_layer;
        }
        const uint64_t kv_row =
            probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(1, n_kv)),
                              probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
        const uint64_t idx_row = probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, idx_dim)), 2ULL);
        return probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, n_attn)),
                                 probe_sat_add_u64(kv_row, idx_row));
    }

    if (arch == "inkling2_loop" || arch == "inkling2") {
        if (n_kv <= 0 || head_dim <= 0) return 0;
        const int64_t core_start = meta_int_scalar_alias(meta, p, "loop.start", "loop.core_start", 0);
        const int64_t core_end = meta_int_scalar_alias(meta, p, "loop.end", "loop.core_end", 0);
        const int64_t n_pass =
            (std::max<int64_t>)(1, meta_int_scalar_alias(meta, p, "loop.count", "num_loops", 1));
        const bool unsloth = (arch == "inkling2");
        const strata::MetaValue* pat = meta.get(p + "attention.sliding_window_pattern");
        int64_t n_full_slots = 0;
        for (int64_t il = 0; il < n_layer; ++il) {
            const bool in_core = (core_end > core_start && il >= core_start && il < core_end);
            const int64_t passes = in_core ? n_pass : 1;
            const int64_t pat_idx =
                (unsloth && il >= core_end && core_end > core_start)
                    ? (il + (n_pass - 1) * (core_end - core_start))
                    : il;
            const bool is_swa = pat ? (meta_layer_val(pat, pat_idx, 0) != 0) : false;
            if (!is_swa) n_full_slots += passes;
        }
        const uint64_t per_slot =
            probe_sat_mul_u64(static_cast<uint64_t>(n_kv),
                              probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
        return probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, n_full_slots)), per_slot);
    }

    if (arch == "flint" || arch == "kolibri1" || arch == "laguna" || arch == "muse-glimmer" ||
        arch == "muse_glimmer") {
        if (n_kv <= 0 || head_dim <= 0) return 0;
        const int64_t window = meta_int_scalar(meta, p + "attention.sliding_window", 0);
        const strata::MetaValue* pat = meta.get(p + "attention.sliding_window_pattern");
        int64_t n_full = 0;
        if (pat && pat->type == strata::MetaType::ARRAY) {
            for (int64_t il = 0; il < n_layer; ++il) {
                if (meta_layer_val(pat, il, 0) == 0) ++n_full;
            }
        } else if (pat && meta_is_uint_or_int(pat) && pat->u > 0) {
            const uint64_t period = pat->u;
            for (int64_t il = 0; il < n_layer; ++il) {
                if ((static_cast<uint64_t>(il + 1) % period) == 0) ++n_full;
            }
        } else if (window > 0 && (arch == "muse-glimmer" || arch == "muse_glimmer")) {
            for (int64_t il = 0; il < n_layer; ++il) {
                if (((il + 1) % 4) == 0) ++n_full;
            }
        } else if (window > 0 && arch == "laguna") {
            for (int64_t il = 0; il < n_layer; ++il) {
                if ((il % 4) == 0) ++n_full;
            }
        } else {
            n_full = n_layer;
        }
        const uint64_t per_layer =
            probe_sat_mul_u64(static_cast<uint64_t>(n_kv),
                              probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
        return probe_sat_mul_u64(static_cast<uint64_t>((std::max<int64_t>)(0, n_full)), per_layer);
    }

    // Generic / dense fallback for any other architecture.
    if (n_kv <= 0 || head_dim <= 0) return 0;
    const uint64_t per_layer =
        probe_sat_mul_u64(static_cast<uint64_t>(n_kv),
                          probe_sat_mul_u64(static_cast<uint64_t>(head_dim + v_dim), 2ULL));
    return probe_sat_mul_u64(static_cast<uint64_t>(n_layer), per_layer);
}

inline uint64_t compute_min_working_set_bytes(const ModelProbeResult& r) noexcept {
    constexpr uint64_t kRuntimeOverheadBytes = uint64_t(512) << 20;      // 512 MiB GPU scratch/context floor
    constexpr uint64_t kMinKvFloorBytes = uint64_t(64) << 20;            // 64 MiB minimum KV/recurrent floor
    constexpr uint64_t kMinExpertFloorBytes = uint64_t(256) << 20;       // 256 MiB minimum MoE cache/stage floor
    constexpr uint64_t kMaxExpertFloorBytes = uint64_t(2048) << 20;      // 2 GiB cap on min expert cache floor
    constexpr uint64_t kMinCtxTokens = 4096;

    const uint64_t min_ctx =
        (r.n_ctx_train > 0) ? (std::min<uint64_t>)(static_cast<uint64_t>(r.n_ctx_train), kMinCtxTokens)
                            : kMinCtxTokens;
    const uint64_t kv_for_ctx = probe_sat_mul_u64(min_ctx, r.kv_per_token_f16_bytes);
    const uint64_t min_kv_floor = (std::max<uint64_t>)(kv_for_ctx, r.n_layer > 0 ? kMinKvFloorBytes : 0ULL);

    uint64_t min_expert_floor = 0;
    if (r.expert_bytes > 0) {
        const uint64_t share = r.expert_bytes / 16;
        const uint64_t target = std::clamp<uint64_t>(share, kMinExpertFloorBytes, kMaxExpertFloorBytes);
        min_expert_floor = (std::min<uint64_t>)(r.expert_bytes, target);
    }

    const uint64_t non_streamed_ple = r.ple_direct_supported ? 0ULL : r.ple_bytes;
    uint64_t total = probe_sat_add_u64(r.dense_bytes, non_streamed_ple);
    total = probe_sat_add_u64(total, min_kv_floor);
    total = probe_sat_add_u64(total, kRuntimeOverheadBytes);
    total = probe_sat_add_u64(total, min_expert_floor);
    return total;
}

/// Check that `path` resolves (following symlinks, e.g. HuggingFace snapshots) to an existing regular file.
inline bool is_regular_readable_file(const std::string& path, std::string& err_out) {
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &fad)) {
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) {
            err_out = "file does not exist: " + path;
        } else {
            err_out = "cannot stat " + path + " (win32 error " + std::to_string(e) + ")";
        }
        return false;
    }
    if ((fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        err_out = "not a regular file: " + path;
        return false;
    }
    return true;
#else
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) {
            err_out = "file does not exist: " + path;
        } else {
            err_out = "cannot stat " + path + ": " + std::strerror(errno);
        }
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err_out = "not a regular file: " + path;
        return false;
    }
    return true;
#endif
}

inline void write_stream_or_stdio(std::ostream* s, std::FILE* fallback, const std::string& text) {
    if (s) {
        (*s) << text;
        s->flush();
    } else if (fallback) {
        if (!text.empty()) (void) std::fwrite(text.data(), 1, text.size(), fallback);
        std::fflush(fallback);
    }
}

}  // namespace probe_detail

/// Fast header-only read-only GGUF inspection. Never touches CUDA/Metal/HIP/SYCL.
inline ModelProbeResult probe_model_file(const std::string& path,
                                         const std::vector<std::string>& extra_shards = {},
                                         const std::string& ple_gguf = {},
                                         const std::string& backend_override = {}) {
    ModelProbeResult res;
    res.schema_version = kModelProbeSchemaVersion;
    res.backend = backend_override.empty() ? std::string(compile_time_backend_name()) : backend_override;

    if (path.empty()) {
        res.valid_gguf = false;
        res.supported = false;
        res.reason = "empty model path";
        return res;
    }

    std::string stat_err;
    if (!probe_detail::is_regular_readable_file(path, stat_err)) {
        res.valid_gguf = false;
        res.supported = false;
        res.reason = stat_err;
        return res;
    }

    std::unique_ptr<strata::GgufFile> primary;
    try {
        primary = std::make_unique<strata::GgufFile>(path);
    } catch (const std::exception& e) {
        res.valid_gguf = false;
        res.supported = false;
        res.reason = e.what();
        return res;
    }

    res.valid_gguf = true;

    std::vector<std::unique_ptr<strata::GgufFile>> opened_shards;
    std::string split_err;
    bool split_complete = true;
    int split_count = 1;
    const strata::GgufFile* meta_file = primary.get();

    size_t num_pos = 0;
    int file_shard_no = 1;
    int file_shard_count = 1;
    const bool has_split_name = parse_split_gguf_filename(path, num_pos, file_shard_no, file_shard_count);
    const int64_t meta_split_count = probe_detail::meta_int_scalar(*primary, "split.count", 0);

    if (!extra_shards.empty()) {
        opened_shards.push_back(std::move(primary));
        split_count = static_cast<int>(1 + extra_shards.size());
        for (size_t idx = 0; idx < extra_shards.size(); ++idx) {
            const std::string& sp = extra_shards[idx];
            std::string serr;
            if (!probe_detail::is_regular_readable_file(sp, serr)) {
                split_complete = false;
                if (split_err.empty()) {
                    split_err = "missing explicit shard " + std::to_string(idx + 2) + " of " +
                                std::to_string(split_count) + ": " + sp;
                }
                continue;
            }
            try {
                opened_shards.push_back(std::make_unique<strata::GgufFile>(sp));
            } catch (const std::exception& e) {
                split_complete = false;
                if (split_err.empty()) {
                    split_err = "corrupt shard " + sp + ": " + e.what();
                }
            }
        }
        meta_file = opened_shards[0].get();
    } else if (has_split_name && (file_shard_count > 1 || meta_split_count > 1)) {
        const int64_t expected_i64 = (std::max<int64_t>)(file_shard_count, meta_split_count);
        if (expected_i64 > kModelProbeMaxSplits) {
            split_count = kModelProbeMaxSplits;
            split_complete = false;
            split_err = "implausible split.count (" + std::to_string(expected_i64) + ")";
            opened_shards.push_back(std::move(primary));
            meta_file = opened_shards[0].get();
        } else {
            split_count = static_cast<int>(expected_i64);
            if (meta_split_count > 0 && meta_split_count != file_shard_count) {
                split_complete = false;
                split_err = "split.count (" + std::to_string(meta_split_count) +
                            ") disagrees with filename shard count (" + std::to_string(file_shard_count) + ")";
            }
            const strata::GgufFile* shard1_ptr = nullptr;
            const strata::GgufFile* primary_raw = primary.get();
            for (int i = 1; i <= split_count; ++i) {
                if (i == file_shard_no && i <= file_shard_count) {
                    if (i == 1) shard1_ptr = primary.get();
                    opened_shards.push_back(std::move(primary));
                    continue;
                }
                if (i > file_shard_count) {
                    split_complete = false;
                    continue;
                }
                const std::string cand = replace_split_shard_number(path, num_pos, i);
                std::string serr;
                if (!probe_detail::is_regular_readable_file(cand, serr)) {
                    // For qwen4exp with an explicit --ple-gguf, the final PLE shard may be omitted.
                    const bool allow_tail_ple =
                        !ple_gguf.empty() && i == split_count &&
                        ((shard1_ptr && shard1_ptr->get("general.architecture") &&
                          shard1_ptr->get("general.architecture")->s == "qwen4exp") ||
                         (primary_raw && primary_raw->get("general.architecture") &&
                          primary_raw->get("general.architecture")->s == "qwen4exp"));
                    if (allow_tail_ple) continue;
                    split_complete = false;
                    if (split_err.empty()) {
                        split_err = "missing model shard " + std::to_string(i) + " of " +
                                    std::to_string(split_count) + ": " + cand;
                    }
                    continue;
                }
                try {
                    auto f = std::make_unique<strata::GgufFile>(cand);
                    if (i == 1) shard1_ptr = f.get();
                    opened_shards.push_back(std::move(f));
                } catch (const std::exception& e) {
                    split_complete = false;
                    if (split_err.empty()) {
                        split_err = "unreadable model shard " + std::to_string(i) + " of " +
                                    std::to_string(split_count) + " (" + cand + "): " + e.what();
                    }
                }
            }
            if (primary) opened_shards.push_back(std::move(primary));
            meta_file = shard1_ptr;
            if (!meta_file) {
                for (const auto& f : opened_shards) {
                    if (f && f->get("general.architecture")) {
                        meta_file = f.get();
                        break;
                    }
                }
            }
            if (!meta_file && !opened_shards.empty()) meta_file = opened_shards[0].get();
        }
    } else if (meta_split_count > 1) {
        split_count = static_cast<int>((std::min<int64_t>)(meta_split_count, kModelProbeMaxSplits));
        split_complete = false;
        split_err = "incomplete split GGUF: metadata declares split.count=" + std::to_string(meta_split_count) +
                    " but sibling shards cannot be derived from filename";
        opened_shards.push_back(std::move(primary));
        meta_file = opened_shards[0].get();
    } else {
        split_count = 1;
        split_complete = true;
        opened_shards.push_back(std::move(primary));
        meta_file = opened_shards[0].get();
    }

    res.split_count = split_count;
    res.split_complete = split_complete;

    // Extract architecture first so --ple-gguf can be validated against arch before reading/accounting it.
    if (meta_file) {
        if (const strata::MetaValue* arch_v = meta_file->get("general.architecture");
            arch_v && arch_v->type == strata::MetaType::STRING) {
            res.arch = arch_v->s;
        }
    }

    // Optional standalone --ple-gguf table inspection (qwen4exp only).
    std::unique_ptr<strata::GgufFile> ple_file;
    std::string ple_err;
    if (!ple_gguf.empty()) {
        if (!res.arch.empty() && res.arch != "qwen4exp") {
            ple_err = "--ple-gguf is supported only for qwen4exp; this is a '" + res.arch + "' model";
        } else {
            std::string serr;
            if (!probe_detail::is_regular_readable_file(ple_gguf, serr)) {
                ple_err = "missing --ple-gguf file: " + ple_gguf;
            } else {
                try {
                    ple_file = std::make_unique<strata::GgufFile>(ple_gguf);
                } catch (const std::exception& e) {
                    ple_err = "unreadable --ple-gguf (" + ple_gguf + "): " + e.what();
                }
            }
        }
    }

    // Scan file sizes and tensor payloads across all loaded shards.
    std::unordered_set<std::string> seen_tensors;
    bool has_nextn_tensor = false;
    for (const auto& f : opened_shards) {
        if (!f) continue;
        res.total_file_bytes = probe_sat_add_u64(res.total_file_bytes, f->file_size());
        for (const strata::TensorInfo& t : f->tensors()) {
            if (!seen_tensors.insert(t.name).second) continue;
            if (t.name.find(".nextn.eh_proj.weight") != std::string::npos ||
                t.name.find(".nextn.enorm.weight") != std::string::npos) {
                has_nextn_tensor = true;
            }
            const uint64_t bytes = strata::tensor_payload_bytes(t);
            if (is_ple_tensor_name(t.name)) {
                res.ple_bytes = probe_sat_add_u64(res.ple_bytes, bytes);
            } else if (is_routed_expert_tensor_name(t.name)) {
                res.expert_bytes = probe_sat_add_u64(res.expert_bytes, bytes);
            } else {
                res.dense_bytes = probe_sat_add_u64(res.dense_bytes, bytes);
            }
        }
    }
    if (ple_file) {
        res.total_file_bytes = probe_sat_add_u64(res.total_file_bytes, ple_file->file_size());
        uint64_t ple_override_bytes = 0;
        for (const strata::TensorInfo& t : ple_file->tensors()) {
            if (!is_ple_tensor_name(t.name)) continue;
            ple_override_bytes = probe_sat_add_u64(ple_override_bytes, strata::tensor_payload_bytes(t));
        }
        // --ple-gguf overrides any shadowed PLE table tensors from the model shards.
        if (ple_override_bytes > 0) res.ple_bytes = ple_override_bytes;
    }

    // Metadata extraction from the metadata shard (shard 1).
    if (meta_file && !res.arch.empty()) {
        const std::string p = res.arch + ".";
        const int64_t raw_blocks = probe_detail::meta_int_scalar(*meta_file, p + "block_count", 0);
        const int64_t nextn_meta = probe_detail::meta_int_scalar(*meta_file, p + "nextn_predict_layers", 0);
        int64_t effective_nextn = 0;
        if (nextn_meta > 0 && raw_blocks > 0 && nextn_meta <= raw_blocks) {
            const int64_t cand = raw_blocks - nextn_meta;
            const std::string pfx = "blk." + std::to_string(cand) + ".";
            if (seen_tensors.count(pfx + "nextn.eh_proj.weight") ||
                seen_tensors.count(pfx + "nextn.enorm.weight")) {
                effective_nextn = nextn_meta;
            }
        }
        int64_t n_layer = (std::max<int64_t>)(0, raw_blocks - effective_nextn);
        if (res.arch == "inkling2") {
            const int64_t passes = probe_detail::meta_int_scalar_alias(*meta_file, p, "loop.count", "num_loops", 0);
            const int64_t core_start =
                probe_detail::meta_int_scalar_alias(*meta_file, p, "loop.start", "loop.core_start", 0);
            const int64_t core_end =
                probe_detail::meta_int_scalar_alias(*meta_file, p, "loop.end", "loop.core_end", 0);
            const int64_t core = core_end - core_start;
            if (passes >= 2 && core > 0 && n_layer > (passes - 1) * core) {
                n_layer -= (passes - 1) * core;
            }
        }
        res.n_layer = n_layer;
        res.n_ctx_train =
            (std::max<int64_t>)(0, probe_detail::meta_int_scalar(*meta_file, p + "context_length", 0));
        res.expert_count =
            (std::max<int64_t>)(0, probe_detail::meta_int_scalar(*meta_file, p + "expert_count", 0));
        res.expert_used_count =
            (std::max<int64_t>)(0, probe_detail::meta_int_scalar(*meta_file, p + "expert_used_count", 0));
        res.has_mtp = has_nextn_tensor || (nextn_meta > 0 && (!split_complete || seen_tensors.empty()));
    }

    std::string arch_reason;
    const bool arch_ok = probe_detail::is_arch_supported_on_backend(res.arch, res.backend, arch_reason);

    probe_detail::KvGeomInfo kv_geom{};
    if (meta_file) {
        res.kv_per_token_f16_bytes = probe_detail::estimate_kv_per_token_f16_bytes(
            *meta_file, res.arch, res.n_layer, seen_tensors, kv_geom);
    }

    probe_detail::populate_kv_format_support(res.arch, res.backend, arch_ok, kv_geom,
                                             res.supported_kv_formats, res.default_kv_format);

    res.ple_direct_supported =
        (res.arch == "qwen4exp") && (res.ple_bytes > 0 || !res.split_complete || (!ple_gguf.empty() && ple_err.empty()));
    res.min_working_set_bytes = probe_detail::compute_min_working_set_bytes(res);

    if (!res.split_complete) {
        res.supported = false;
        res.reason = split_err.empty() ? "incomplete split GGUF: missing one or more model shards" : split_err;
    } else if (!ple_err.empty()) {
        res.supported = false;
        res.reason = ple_err;
    } else if (!arch_ok) {
        res.supported = false;
        res.reason = arch_reason;
    } else {
        res.supported = true;
        res.reason.clear();
    }

    return res;
}

inline std::string format_probe_error_json(const std::string& reason) {
    std::ostringstream oss;
    oss << "{\"schema_version\":" << kModelProbeSchemaVersion << ",\"supported\":false,\"reason\":\""
        << probe_json_escape(reason) << "\"}";
    return oss.str();
}

inline std::string format_probe_json(const ModelProbeResult& r) {
    if (!r.valid_gguf) return format_probe_error_json(r.reason);
    std::ostringstream oss;
    oss << "{"
        << "\"schema_version\":" << r.schema_version << ","
        << "\"supported\":" << (r.supported ? "true" : "false") << ","
        << "\"reason\":\"" << probe_json_escape(r.reason) << "\","
        << "\"arch\":\"" << probe_json_escape(r.arch) << "\","
        << "\"backend\":\"" << probe_json_escape(r.backend) << "\","
        << "\"total_file_bytes\":" << r.total_file_bytes << ","
        << "\"dense_bytes\":" << r.dense_bytes << ","
        << "\"expert_bytes\":" << r.expert_bytes << ","
        << "\"ple_bytes\":" << r.ple_bytes << ","
        << "\"n_layer\":" << r.n_layer << ","
        << "\"n_ctx_train\":" << r.n_ctx_train << ","
        << "\"expert_count\":" << r.expert_count << ","
        << "\"expert_used_count\":" << r.expert_used_count << ","
        << "\"has_mtp\":" << (r.has_mtp ? "true" : "false") << ","
        << "\"kv_per_token_f16_bytes\":" << r.kv_per_token_f16_bytes << ","
        << "\"supported_kv_formats\":[";
    for (size_t i = 0; i < r.supported_kv_formats.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << probe_json_escape(r.supported_kv_formats[i]) << "\"";
    }
    oss << "],"
        << "\"default_kv_format\":\"" << probe_json_escape(r.default_kv_format) << "\","
        << "\"ple_direct_supported\":" << (r.ple_direct_supported ? "true" : "false") << ","
        << "\"min_working_set_bytes\":" << r.min_working_set_bytes << ","
        << "\"split_count\":" << r.split_count << ","
        << "\"split_complete\":" << (r.split_complete ? "true" : "false") << "}";
    return oss.str();
}

inline std::string format_probe_summary(const ModelProbeResult& r) {
    std::ostringstream oss;
    const auto mib = [](uint64_t b) -> double { return static_cast<double>(b) / (1024.0 * 1024.0); };
    oss << std::fixed << std::setprecision(1)
        << "arch=" << (r.arch.empty() ? "unknown" : r.arch)
        << " backend=" << r.backend
        << " supported=" << (r.supported ? "true" : "false")
        << " split=" << r.split_count << "(" << (r.split_complete ? "complete" : "incomplete") << ")"
        << " layers=" << r.n_layer
        << " ctx=" << r.n_ctx_train
        << " experts=" << r.expert_used_count << "/" << r.expert_count
        << " mtp=" << (r.has_mtp ? "true" : "false")
        << " total_mib=" << mib(r.total_file_bytes)
        << " dense_mib=" << mib(r.dense_bytes)
        << " expert_mib=" << mib(r.expert_bytes)
        << " ple_mib=" << mib(r.ple_bytes)
        << " kv_f16_b=" << r.kv_per_token_f16_bytes
        << " default_kv=" << (r.default_kv_format.empty() ? "none" : r.default_kv_format)
        << " ple_direct=" << (r.ple_direct_supported ? "true" : "false")
        << " min_wset_mib=" << mib(r.min_working_set_bytes);
    if (!r.reason.empty()) oss << " reason=\"" << r.reason << "\"";
    return oss.str();
}

/// Fast-path CLI handler for `--probe-model`.
/// Returns -1 if `--probe-model` is not present in `argv` (caller proceeds with normal CLI).
/// Otherwise executes header-only GGUF inspection with zero GPU initialization and returns exit code (0 or 2).
inline int maybe_run_probe_model_cli(int argc, char** argv, void (*usage_fn)() = nullptr,
                                     std::ostream* out_stream = nullptr, std::ostream* err_stream = nullptr,
                                     const std::string& backend_override = {}) {
    bool has_probe = false;
    bool want_json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--probe-model" || a.rfind("--probe-model=", 0) == 0) has_probe = true;
        else if (a == "--json") want_json = true;
    }
    if (!has_probe) return -1;

    std::string model_path;
    std::vector<std::string> shards;
    std::string ple_gguf;

    auto emit_cli_error = [&](const std::string& msg) -> int {
        if (want_json) {
            probe_detail::write_stream_or_stdio(out_stream, stdout, format_probe_error_json(msg) + "\n");
        } else {
            probe_detail::write_stream_or_stdio(err_stream, stderr, "strata-poly: " + msg + "\n");
        }
        return 2;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            if (usage_fn) usage_fn();
            return 2;
        }
        if (a == "--probe-model") {
            if (i + 1 >= argc) return emit_cli_error("--probe-model needs a file path");
            model_path = argv[++i];
        } else if (a.rfind("--probe-model=", 0) == 0) {
            model_path = a.substr(sizeof("--probe-model=") - 1);
            if (model_path.empty()) return emit_cli_error("--probe-model needs a non-empty file path");
        } else if (a == "--json") {
            want_json = true;
        } else if (a == "--shard") {
            if (i + 1 >= argc) return emit_cli_error("--shard needs a file path");
            shards.push_back(argv[++i]);
        } else if (a == "--ple-gguf") {
            if (i + 1 >= argc) return emit_cli_error("--ple-gguf needs a file path");
            ple_gguf = argv[++i];
        } else {
            return emit_cli_error("unknown or unsupported option with --probe-model: " + a);
        }
    }

    if (model_path.empty()) return emit_cli_error("--probe-model needs a file path");

    const ModelProbeResult res = probe_model_file(model_path, shards, ple_gguf, backend_override);
    if (!res.valid_gguf) {
        if (want_json) {
            probe_detail::write_stream_or_stdio(out_stream, stdout, format_probe_error_json(res.reason) + "\n");
        } else {
            probe_detail::write_stream_or_stdio(err_stream, stderr, "strata-poly: --probe-model: " + res.reason + "\n");
        }
        return 2;
    }

    if (want_json) {
        probe_detail::write_stream_or_stdio(out_stream, stdout, format_probe_json(res) + "\n");
    } else {
        probe_detail::write_stream_or_stdio(out_stream, stdout, format_probe_summary(res) + "\n");
    }
    return 0;
}

}  // namespace strata::poly
