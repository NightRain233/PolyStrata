// src/poly/model_probe_test.cpp - Standalone host unit tests for `strata-poly --probe-model`.
#include "model_probe.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define POLY_TEST_PID() _getpid()
#else
#include <unistd.h>
#define POLY_TEST_PID() getpid()
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

// Minimal synthetic GGUF v3 binary writer for deterministic header-only tests.
struct GgufWriter {
    struct Kv {
        std::string key;
        uint32_t type = 0;
        uint64_t uval = 0;
        std::string sval;
        uint32_t arr_elem = 0;
        std::vector<uint32_t> arr_u32;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type = 0;
        uint64_t offset = 0;
    };

    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    void add_str(const std::string& k, const std::string& v) {
        Kv kv;
        kv.key = k;
        kv.type = 8;  // STRING
        kv.sval = v;
        kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv;
        kv.key = k;
        kv.type = 4;  // U32
        kv.uval = v;
        kvs.push_back(std::move(kv));
    }
    void add_u64(const std::string& k, uint64_t v) {
        Kv kv;
        kv.key = k;
        kv.type = 10;  // U64
        kv.uval = v;
        kvs.push_back(std::move(kv));
    }
    void add_u32_array(const std::string& k, const std::vector<uint32_t>& vals) {
        Kv kv;
        kv.key = k;
        kv.type = 9;      // ARRAY
        kv.arr_elem = 4;  // U32
        kv.arr_u32 = vals;
        kvs.push_back(std::move(kv));
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type) {
        Tensor t;
        t.name = name;
        t.shape = shape;
        t.type = type;
        t.offset = 0;
        tensors.push_back(std::move(t));
    }

    static void put_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    template <class T>
    static void put(std::vector<uint8_t>& buf, T v) {
        put_bytes(buf, &v, sizeof(T));
    }
    static void put_str(std::vector<uint8_t>& buf, const std::string& s) {
        put<uint64_t>(buf, static_cast<uint64_t>(s.size()));
        put_bytes(buf, s.data(), s.size());
    }

    void write_to(const std::filesystem::path& p, size_t extra_payload_bytes = 64) const {
        std::vector<uint8_t> buf;
        put<uint32_t>(buf, 0x46554747u);  // "GGUF"
        put<uint32_t>(buf, 3u);           // v3
        put<uint64_t>(buf, static_cast<uint64_t>(tensors.size()));
        put<uint64_t>(buf, static_cast<uint64_t>(kvs.size()));

        for (const auto& kv : kvs) {
            put_str(buf, kv.key);
            put<uint32_t>(buf, kv.type);
            if (kv.type == 8) {
                put_str(buf, kv.sval);
            } else if (kv.type == 4) {
                put<uint32_t>(buf, static_cast<uint32_t>(kv.uval));
            } else if (kv.type == 10) {
                put<uint64_t>(buf, kv.uval);
            } else if (kv.type == 9) {
                put<uint32_t>(buf, kv.arr_elem);
                put<uint64_t>(buf, static_cast<uint64_t>(kv.arr_u32.size()));
                for (uint32_t x : kv.arr_u32) put<uint32_t>(buf, x);
            }
        }
        uint64_t cur_off = 0;
        for (const auto& t : tensors) {
            put_str(buf, t.name);
            put<uint32_t>(buf, static_cast<uint32_t>(t.shape.size()));
            for (uint64_t d : t.shape) put<uint64_t>(buf, d);
            put<uint32_t>(buf, t.type);
            put<uint64_t>(buf, cur_off);
            cur_off += 32;
        }
        const size_t align = 32;
        const size_t data_start = (buf.size() + align - 1) / align * align;
        buf.resize(data_start + extra_payload_bytes, 0);

        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("cannot write " + p.string());
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        ofs.close();
    }
};

// Strict RFC 8259 JSON parser for structural verification of probe JSON outputs.
struct JsonVal {
    enum class Kind { Null, Bool, Int, Str, Arr, Obj };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    uint64_t u = 0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t'))
            ++pos;
    }
    bool eof() {
        skip_ws();
        return pos >= src.size();
    }
    char peek() {
        skip_ws();
        return pos < src.size() ? src[pos] : '\0';
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            unsigned char c = static_cast<unsigned char>(src[pos++]);
            if (c == '"') return true;
            if (c < 0x20u) return false;  // unescaped control char is invalid JSON
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos >= src.size()) return false;
            char esc = src[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > src.size()) return false;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = src[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + (h - 'a'));
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + (h - 'A'));
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool parse_value(JsonVal& out) {
        char c = peek();
        if (c == '"') {
            out.kind = JsonVal::Kind::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            ++pos;
            out.kind = JsonVal::Kind::Obj;
            out.obj.clear();
            if (peek() == '}') {
                ++pos;
                return true;
            }
            for (;;) {
                std::string k;
                if (!parse_string(k)) return false;
                if (peek() != ':') return false;
                ++pos;
                JsonVal v;
                if (!parse_value(v)) return false;
                out.obj[k] = std::move(v);
                char sep = peek();
                if (sep == ',') {
                    ++pos;
                    continue;
                }
                if (sep == '}') {
                    ++pos;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            ++pos;
            out.kind = JsonVal::Kind::Arr;
            out.arr.clear();
            if (peek() == ']') {
                ++pos;
                return true;
            }
            for (;;) {
                JsonVal v;
                if (!parse_value(v)) return false;
                out.arr.push_back(std::move(v));
                char sep = peek();
                if (sep == ',') {
                    ++pos;
                    continue;
                }
                if (sep == ']') {
                    ++pos;
                    return true;
                }
                return false;
            }
        }
        if (src.compare(pos, 4, "true") == 0) {
            pos += 4;
            out.kind = JsonVal::Kind::Bool;
            out.b = true;
            return true;
        }
        if (src.compare(pos, 5, "false") == 0) {
            pos += 5;
            out.kind = JsonVal::Kind::Bool;
            out.b = false;
            return true;
        }
        if (src.compare(pos, 4, "null") == 0) {
            pos += 4;
            out.kind = JsonVal::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos;
            if (src[pos] == '-') ++pos;
            if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') return false;
            while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            out.kind = JsonVal::Kind::Int;
            std::string num = src.substr(start, pos - start);
            if (num[0] == '-') {
                out.i = std::stoll(num);
                out.u = 0;
            } else {
                out.u = std::stoull(num);
                out.i = static_cast<int64_t>(out.u);
            }
            return true;
        }
        return false;
    }
};

bool parse_strict_json(const std::string& text, JsonVal& out) {
    JsonParser p{text, 0};
    return p.parse_value(out) && p.eof();
}

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("strata_model_probe_test_" + std::to_string(POLY_TEST_PID()) + "_" + std::to_string(now));
        std::filesystem::create_directories(dir);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void test_qwen4exp_moe_full(const std::filesystem::path& dir) {
    const auto p = dir / "qwen4_moe.gguf";
    GgufWriter w;
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", 41);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);
    w.add_u32("qwen4exp.context_length", 262144);
    w.add_u32("qwen4exp.expert_count", 256);
    w.add_u32("qwen4exp.expert_used_count", 8);
    w.add_u32("qwen4exp.attention.head_count", 24);
    w.add_u32("qwen4exp.attention.head_count_kv", 2);
    w.add_u32("qwen4exp.attention.key_length", 256);
    w.add_u32("qwen4exp.attention.value_length", 256);
    w.add_u32("qwen4exp.full_attention_interval", 4);

    // PLE table: I8 (type 24), 256 * 1024 = 262144 B
    w.add_tensor("per_layer_token_embd.weight", {256, 1024}, 24);
    // Routed experts:
    //   Q4_0 (type 2): 32 elems -> 18 bytes
    //   [256, 64, 4] -> 256/32*18 * 64 * 4 = 36864 B each
    w.add_tensor("blk.0.ffn_gate_exps.weight", {256, 64, 4}, 2);
    w.add_tensor("blk.0.ffn_up_exps.weight", {256, 64, 4}, 2);
    w.add_tensor("blk.0.ffn_down_exps.weight", {64, 256, 4}, 2);
    //   F32 scale (type 0): 4 * 4 = 16 B
    w.add_tensor("blk.0.ffn_down_exps.scale", {4}, 0);
    //   Q8_0 fused gate_up (type 8): 32 elems -> 34 bytes; [256, 32, 2] -> 8*34 * 32 * 2 = 17408 B
    w.add_tensor("blk.1.ffn_gate_up_exps.weight", {256, 32, 2}, 8);
    // Dense weights:
    //   token_embd: F16 (type 1): 256 * 128 * 2 = 65536 B
    w.add_tensor("token_embd.weight", {256, 128}, 1);
    //   attn_q: F16: 256 * 256 * 2 = 131072 B
    w.add_tensor("blk.0.attn_q.weight", {256, 256}, 1);
    //   shared expert (MUST be dense, NOT routed expert!): F16: 256 * 64 * 2 = 32768 B
    w.add_tensor("blk.0.ffn_gate_shexp.weight", {256, 64}, 1);
    //   nextn block at blk.40: F16: 512 * 256 * 2 = 262144 B
    w.add_tensor("blk.40.nextn.eh_proj.weight", {512, 256}, 1);

    w.write_to(p);

    const uint64_t expected_ple = 262144;
    const uint64_t expected_exp = 36864 * 3 + 16 + 17408;
    const uint64_t expected_dense = 65536 + 131072 + 32768 + 262144;

    const auto r_metal = strata::poly::probe_model_file(p.string(), {}, {}, "metal");
    CHECK(r_metal.valid_gguf);
    CHECK(r_metal.schema_version == 1);
    CHECK(r_metal.supported);
    CHECK(r_metal.reason.empty());
    CHECK(r_metal.arch == "qwen4exp");
    CHECK(r_metal.backend == "metal");
    CHECK(r_metal.total_file_bytes == std::filesystem::file_size(p));
    CHECK(r_metal.ple_bytes == expected_ple);
    CHECK(r_metal.expert_bytes == expected_exp);
    CHECK(r_metal.dense_bytes == expected_dense);
    CHECK(r_metal.n_layer == 40);
    CHECK(r_metal.n_ctx_train == 262144);
    CHECK(r_metal.expert_count == 256);
    CHECK(r_metal.expert_used_count == 8);
    CHECK(r_metal.has_mtp);
    // 40 layers / interval 4 = 10 full-attention layers; each: 2 kv heads * (256+256) * 2 = 2048 B -> 20480 B/tok
    CHECK(r_metal.kv_per_token_f16_bytes == 20480);
    // Bare engine default without --kv is fp16 for qwen4exp on every backend (parity with Engine::load()).
    CHECK(r_metal.default_kv_format == "fp16");
    CHECK(r_metal.supported_kv_formats ==
          (std::vector<std::string>{"fp16", "q8_0", "q4_0", "nvfp4", "k8v4"}));
    CHECK(r_metal.ple_direct_supported);
    CHECK(r_metal.min_working_set_bytes > r_metal.dense_bytes);
    CHECK(r_metal.split_count == 1);
    CHECK(r_metal.split_complete);

    // Backend KV format matrix for qwen4exp:
    const auto r_cuda = strata::poly::probe_model_file(p.string(), {}, {}, "cuda");
    CHECK(r_cuda.supported);
    CHECK(r_cuda.default_kv_format == "fp16");
    CHECK(r_cuda.supported_kv_formats ==
          (std::vector<std::string>{"fp16", "q8_0", "q4_0", "nvfp4", "k8v4"}));

    const auto r_hip = strata::poly::probe_model_file(p.string(), {}, {}, "hip");
    CHECK(r_hip.supported);
    CHECK(r_hip.default_kv_format == "fp16");
    CHECK(r_hip.supported_kv_formats == (std::vector<std::string>{"fp16", "q8_0", "q4_0", "k8v4"}));

    const auto r_sycl = strata::poly::probe_model_file(p.string(), {}, {}, "sycl");
    CHECK(r_sycl.supported);
    CHECK(r_sycl.default_kv_format == "fp16");
    CHECK(r_sycl.supported_kv_formats == (std::vector<std::string>{"fp16"}));

    // CLI --probe-model <path> --json output validation:
    std::ostringstream out_ss, err_ss;
    std::string a0 = "strata-poly", a1 = "--probe-model", a2 = p.string(), a3 = "--json";
    char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data()};
    const int rc = strata::poly::maybe_run_probe_model_cli(4, argv, nullptr, &out_ss, &err_ss, "metal");
    CHECK(rc == 0);
    CHECK(err_ss.str().empty());

    JsonVal j;
    CHECK(parse_strict_json(out_ss.str(), j));
    CHECK(j.kind == JsonVal::Kind::Obj);
    CHECK(j.obj.size() == 21);
    CHECK(j.obj.at("schema_version").u == 1);
    CHECK(j.obj.at("supported").b == true);
    CHECK(j.obj.at("reason").s.empty());
    CHECK(j.obj.at("arch").s == "qwen4exp");
    CHECK(j.obj.at("backend").s == "metal");
    CHECK(j.obj.at("dense_bytes").u == expected_dense);
    CHECK(j.obj.at("expert_bytes").u == expected_exp);
    CHECK(j.obj.at("ple_bytes").u == expected_ple);
    CHECK(j.obj.at("n_layer").u == 40);
    CHECK(j.obj.at("n_ctx_train").u == 262144);
    CHECK(j.obj.at("expert_count").u == 256);
    CHECK(j.obj.at("expert_used_count").u == 8);
    CHECK(j.obj.at("has_mtp").b == true);
    CHECK(j.obj.at("kv_per_token_f16_bytes").u == 20480);
    CHECK(j.obj.at("default_kv_format").s == "fp16");
    CHECK(j.obj.at("ple_direct_supported").b == true);
    CHECK(j.obj.at("split_count").u == 1);
    CHECK(j.obj.at("split_complete").b == true);
    CHECK(j.obj.at("supported_kv_formats").arr.size() == 5);

#if !defined(_WIN32)
    // Symlinked GGUF (HuggingFace cache layout) must remain readable via stat() (not lstat()).
    const auto sym = dir / "qwen4_symlink.gguf";
    std::filesystem::create_symlink(p, sym);
    const auto r_sym = strata::poly::probe_model_file(sym.string(), {}, {}, "metal");
    CHECK(r_sym.valid_gguf && r_sym.supported && r_sym.arch == "qwen4exp" && r_sym.dense_bytes == expected_dense);
#endif
}

void test_dense_model(const std::filesystem::path& dir) {
    const auto p = dir / "muse_dense.gguf";
    GgufWriter w;
    w.add_str("general.architecture", "muse-glimmer");
    w.add_u32("muse-glimmer.block_count", 16);
    w.add_u32("muse-glimmer.context_length", 32768);
    w.add_u32("muse-glimmer.attention.head_count", 16);
    w.add_u32("muse-glimmer.attention.head_count_kv", 4);
    w.add_u32("muse-glimmer.attention.key_length", 128);
    w.add_u32("muse-glimmer.attention.value_length", 128);
    w.add_u32("muse-glimmer.attention.sliding_window", 4096);
    // Dense tensors only: F16 1024*1024*2 = 2 MiB
    w.add_tensor("token_embd.weight", {1024, 1024}, 1);
    w.add_tensor("blk.0.ffn_gate.weight", {1024, 1024}, 1);
    w.write_to(p);

    const auto r = strata::poly::probe_model_file(p.string(), {}, {}, "cuda");
    CHECK(r.valid_gguf);
    CHECK(r.supported);
    CHECK(r.arch == "muse-glimmer");
    CHECK(r.expert_count == 0);
    CHECK(r.expert_bytes == 0);
    CHECK(r.ple_bytes == 0);
    CHECK(r.dense_bytes == (uint64_t(4) << 20));
    CHECK(!r.ple_direct_supported);
    CHECK(!r.has_mtp);
    // 16 layers, sliding_window > 0 default pattern every 4th is full -> 4 full layers
    // each: 4 kv * (128+128) * 2 = 2048 B -> 8192 B/tok
    CHECK(r.kv_per_token_f16_bytes == 8192);
    // Dense min_working_set = dense_bytes + max(4096*8192, 64 MiB) + 512 MiB + 0 expert floor
    const uint64_t expected_min_ws = r.dense_bytes + (uint64_t(64) << 20) + (uint64_t(512) << 20);
    CHECK(r.min_working_set_bytes == expected_min_ws);
    // Parity with Engine::load() / resolve_metal_muse_kv_format(): CUDA default is fp16, Metal is q8_0, SYCL is fp16-only.
    CHECK(r.default_kv_format == "fp16");
    const auto rm = strata::poly::probe_model_file(p.string(), {}, {}, "metal");
    CHECK(rm.supported && rm.default_kv_format == "q8_0");
    const auto rs = strata::poly::probe_model_file(p.string(), {}, {}, "sycl");
    CHECK(rs.supported && rs.default_kv_format == "fp16" && rs.supported_kv_formats == (std::vector<std::string>{"fp16"}));
}

void test_unsupported_and_backend_matrix(const std::filesystem::path& dir) {
    // 1. Unknown arch: valid GGUF, supported=false, exit code 0
    {
        const auto p = dir / "unknown_arch.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "unknown_arch");
        w.add_u32("unknown_arch.block_count", 12);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p);

        const auto r = strata::poly::probe_model_file(p.string(), {}, {}, "cuda");
        CHECK(r.valid_gguf);
        CHECK(!r.supported);
        CHECK(!r.reason.empty());
        CHECK(r.reason.find("unknown_arch") != std::string::npos);
        CHECK(r.supported_kv_formats.empty());
        CHECK(r.default_kv_format.empty());

        std::ostringstream out_ss, err_ss;
        std::string a0 = "strata-poly", a1 = "--probe-model", a2 = p.string(), a3 = "--json";
        char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data()};
        const int rc = strata::poly::maybe_run_probe_model_cli(4, argv, nullptr, &out_ss, &err_ss, "cuda");
        CHECK(rc == 0);
        JsonVal j;
        CHECK(parse_strict_json(out_ss.str(), j));
        CHECK(j.obj.at("supported").b == false);
        CHECK(!j.obj.at("reason").s.empty());
    }

    // 2. Metal-unsupported qwen3next & laguna vs CUDA supported
    {
        const auto p_q3n = dir / "qwen3next.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "qwen3next");
        w.add_u32("qwen3next.block_count", 8);
        w.add_u32("qwen3next.attention.head_count", 8);
        w.add_u32("qwen3next.attention.head_count_kv", 2);
        w.add_u32("qwen3next.attention.key_length", 128);
        w.add_u32("qwen3next.attention.value_length", 128);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p_q3n);

        const auto rm = strata::poly::probe_model_file(p_q3n.string(), {}, {}, "metal");
        const auto rc = strata::poly::probe_model_file(p_q3n.string(), {}, {}, "cuda");
        const auto rh = strata::poly::probe_model_file(p_q3n.string(), {}, {}, "hip");
        const auto rs = strata::poly::probe_model_file(p_q3n.string(), {}, {}, "sycl");
        CHECK(rm.valid_gguf && !rm.supported && rm.reason.find("metal") != std::string::npos);
        CHECK(rs.valid_gguf && !rs.supported && rs.reason.find("sycl") != std::string::npos);
        CHECK(rc.valid_gguf && rc.supported);
        CHECK(rh.valid_gguf && rh.supported);
    }
    {
        const auto p_lag = dir / "laguna.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "laguna");
        w.add_u32("laguna.block_count", 8);
        w.add_u32("laguna.attention.head_count", 8);
        w.add_u32("laguna.attention.head_count_kv", 2);
        w.add_u32("laguna.attention.key_length", 128);
        w.add_u32("laguna.attention.value_length", 128);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p_lag);

        const auto rm = strata::poly::probe_model_file(p_lag.string(), {}, {}, "metal");
        const auto rc = strata::poly::probe_model_file(p_lag.string(), {}, {}, "cuda");
        const auto rs = strata::poly::probe_model_file(p_lag.string(), {}, {}, "sycl");
        CHECK(rm.valid_gguf && !rm.supported && rm.reason.find("metal") != std::string::npos);
        CHECK(rc.valid_gguf && rc.supported);
        CHECK(rs.valid_gguf && rs.supported);
    }
    {
        const auto p_nemo = dir / "nemochonk.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "nemochonk");
        w.add_u32("nemochonk.block_count", 4);
        w.add_u32("nemochonk.attention.head_count", 8);
        w.add_u32_array("nemochonk.attention.head_count_kv", {0, 1, 0, 1});
        w.add_u32("nemochonk.attention.key_length", 128);
        w.add_u32("nemochonk.attention.value_length", 128);
        w.add_u32("nemochonk.attention.indexer.key_length", 128);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p_nemo);

        const auto rm = strata::poly::probe_model_file(p_nemo.string(), {}, {}, "metal");
        const auto rc = strata::poly::probe_model_file(p_nemo.string(), {}, {}, "cuda");
        const auto rs = strata::poly::probe_model_file(p_nemo.string(), {}, {}, "sycl");
        const auto rcpu = strata::poly::probe_model_file(p_nemo.string(), {}, {}, "cpu");
        CHECK(rm.valid_gguf && rm.supported);
        CHECK(rc.valid_gguf && rc.supported);
        CHECK(rs.valid_gguf && !rs.supported && rs.reason.find("sycl") != std::string::npos);
        CHECK(rcpu.valid_gguf && !rcpu.supported);
        // 2 attn layers * (2*1*128*2 + 128*2) = 2 * (512 + 256) = 1536
        CHECK(rc.kv_per_token_f16_bytes == 1536);
    }
}

void test_multi_shard_complete_and_missing(const std::filesystem::path& dir) {
    const auto s1 = dir / "q4split-00001-of-00002.gguf";
    const auto s2 = dir / "q4split-00002-of-00002.gguf";

    GgufWriter w1;
    w1.add_str("general.architecture", "qwen4exp");
    w1.add_u32("split.no", 0);
    w1.add_u32("split.count", 2);
    w1.add_u32("qwen4exp.block_count", 8);
    w1.add_u32("qwen4exp.context_length", 65536);
    w1.add_u32("qwen4exp.expert_count", 16);
    w1.add_u32("qwen4exp.expert_used_count", 4);
    w1.add_u32("qwen4exp.attention.head_count", 8);
    w1.add_u32("qwen4exp.attention.head_count_kv", 2);
    w1.add_u32("qwen4exp.attention.key_length", 128);
    w1.add_u32("qwen4exp.attention.value_length", 128);
    w1.add_tensor("token_embd.weight", {128, 128}, 1);  // 32768 B dense
    w1.write_to(s1);

    GgufWriter w2;
    w2.add_u32("split.no", 1);
    w2.add_u32("split.count", 2);
    w2.add_tensor("blk.0.ffn_gate_exps.weight", {128, 64, 4}, 2);  // 128/32*18 * 64 * 4 = 18432 B expert
    w2.add_tensor("per_layer_token_embd.weight", {128, 256}, 24);  // 32768 B ple
    w2.write_to(s2);

    const uint64_t both_files = std::filesystem::file_size(s1) + std::filesystem::file_size(s2);

    // Probing from shard 1:
    const auto r1 = strata::poly::probe_model_file(s1.string(), {}, {}, "metal");
    CHECK(r1.valid_gguf);
    CHECK(r1.supported);
    CHECK(r1.split_count == 2);
    CHECK(r1.split_complete);
    CHECK(r1.total_file_bytes == both_files);
    CHECK(r1.dense_bytes == 32768);
    CHECK(r1.expert_bytes == 18432);
    CHECK(r1.ple_bytes == 32768);
    CHECK(r1.ple_direct_supported);

    // Probing from shard 2 resolves sibling shard 1 metadata as well:
    const auto r2 = strata::poly::probe_model_file(s2.string(), {}, {}, "metal");
    CHECK(r2.valid_gguf);
    CHECK(r2.supported);
    CHECK(r2.arch == "qwen4exp");
    CHECK(r2.split_count == 2);
    CHECK(r2.split_complete);
    CHECK(r2.total_file_bytes == both_files);
    CHECK(r2.dense_bytes == 32768);
    CHECK(r2.expert_bytes == 18432);
    CHECK(r2.ple_bytes == 32768);

    // Remove shard 2 -> missing shard reported cleanly, valid_gguf=true, exit 0, supported=false
    std::filesystem::remove(s2);
    const auto r_missing = strata::poly::probe_model_file(s1.string(), {}, {}, "metal");
    CHECK(r_missing.valid_gguf);
    CHECK(!r_missing.supported);
    CHECK(r_missing.split_count == 2);
    CHECK(!r_missing.split_complete);
    CHECK(r_missing.reason.find("missing") != std::string::npos);
    CHECK(r_missing.reason.find("00002-of-00002") != std::string::npos);

    std::ostringstream out_ss, err_ss;
    std::string a0 = "strata-poly", a1 = "--probe-model", a2 = s1.string(), a3 = "--json";
    char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data()};
    const int rc = strata::poly::maybe_run_probe_model_cli(4, argv, nullptr, &out_ss, &err_ss, "metal");
    CHECK(rc == 0);
    JsonVal j;
    CHECK(parse_strict_json(out_ss.str(), j));
    CHECK(j.obj.at("split_count").u == 2);
    CHECK(j.obj.at("split_complete").b == false);
    CHECK(j.obj.at("supported").b == false);

    // Single file declaring split.count=2 without -00001-of-00002.gguf suffix:
    const auto renamed = dir / "renamed_split.gguf";
    w1.write_to(renamed);
    const auto r_ren = strata::poly::probe_model_file(renamed.string(), {}, {}, "metal");
    CHECK(r_ren.valid_gguf);
    CHECK(!r_ren.supported);
    CHECK(r_ren.split_count == 2);
    CHECK(!r_ren.split_complete);
}

void test_corrupt_missing_non_gguf(const std::filesystem::path& dir) {
    auto check_cli_error = [](const std::string& path) {
        std::ostringstream out_ss, err_ss;
        std::string a0 = "strata-poly", a1 = "--probe-model", a2 = path, a3 = "--json";
        char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data()};
        const int rc = strata::poly::maybe_run_probe_model_cli(4, argv, nullptr, &out_ss, &err_ss, "cuda");
        CHECK(rc == 2);
        JsonVal j;
        CHECK(parse_strict_json(out_ss.str(), j));
        CHECK(j.kind == JsonVal::Kind::Obj);
        CHECK(j.obj.at("schema_version").u == 1);
        CHECK(j.obj.at("supported").b == false);
        CHECK(!j.obj.at("reason").s.empty());
    };

    // Missing file
    check_cli_error((dir / "does_not_exist.gguf").string());

    // Directory path
    check_cli_error(dir.string());

    // Empty file (0 bytes)
    const auto empty_p = dir / "empty.gguf";
    { std::ofstream ofs(empty_p, std::ios::binary); }
    check_cli_error(empty_p.string());

    // Non-GGUF file
    const auto txt_p = dir / "not_gguf.gguf";
    {
        std::ofstream ofs(txt_p, std::ios::binary);
        ofs << "this is definitely not a gguf file";
    }
    check_cli_error(txt_p.string());

    // Corrupt / truncated GGUF header (valid magic + v3, truncated kv count)
    const auto trunc_p = dir / "truncated.gguf";
    {
        std::ofstream ofs(trunc_p, std::ios::binary);
        const uint32_t hdr[2] = {0x46554747u, 3u};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }
    check_cli_error(trunc_p.string());
}

void test_hostile_json_escaping(const std::filesystem::path& dir) {
    // 1. Hostile arch string with quotes, backslashes, newline, tab, control char 0x01
    const std::string hostile_arch = std::string("bad\"arch\\with\nline\ttab") + std::string(1, '\x01') + "end";
    const auto p = dir / "hostile_meta.gguf";
    GgufWriter w;
    w.add_str("general.architecture", hostile_arch);
    w.add_tensor("token_embd.weight", {32, 32}, 1);
    w.write_to(p);

    std::ostringstream out_ss, err_ss;
    std::string a0 = "strata-poly", a1 = "--probe-model", a2 = p.string(), a3 = "--json";
    char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data()};
    const int rc = strata::poly::maybe_run_probe_model_cli(4, argv, nullptr, &out_ss, &err_ss, "metal");
    CHECK(rc == 0);
    JsonVal j;
    CHECK(parse_strict_json(out_ss.str(), j));
    CHECK(j.obj.at("arch").s == hostile_arch);
    CHECK(j.obj.at("supported").b == false);
    CHECK(j.obj.at("reason").s.find(hostile_arch) != std::string::npos);

    // 2. Hostile missing path containing quotes, backslashes, newline
    const std::string hostile_path = (dir / "no\"such\\file\nname.gguf").string();
    std::ostringstream out2, err2;
    std::string b2 = hostile_path;
    char* argv2[] = {a0.data(), a1.data(), b2.data(), a3.data()};
    const int rc2 = strata::poly::maybe_run_probe_model_cli(4, argv2, nullptr, &out2, &err2, "metal");
    CHECK(rc2 == 2);
    JsonVal j2;
    CHECK(parse_strict_json(out2.str(), j2));
    CHECK(j2.obj.at("supported").b == false);
    CHECK(j2.obj.at("reason").s.find(hostile_path) != std::string::npos);

    // 3. Invalid UTF-8 high bytes are replaced with \ufffd while valid UTF-8 is preserved verbatim.
    const std::string valid_utf8 = "\xE6\xA8\xA1\xE5\x9E\x8B\xF0\x9F\x9A\x80";  // "模型🚀"
    const std::string invalid_seq =
        valid_utf8 + std::string("\x80\xFF\xE2\x82\xC0\xAF\xED\xA0\x80", 9) + "ok";
    const std::string escaped = strata::poly::probe_json_escape(invalid_seq);
    CHECK(escaped.find(valid_utf8) == 0);
    CHECK(escaped.find("\\ufffd") != std::string::npos);
    JsonVal j3;
    CHECK(parse_strict_json("{\"s\":\"" + escaped + "\"}", j3));
    CHECK(j3.obj.at("s").s.rfind(valid_utf8, 0) == 0);
    CHECK(j3.obj.at("s").s.find("\xEF\xBF\xBD") != std::string::npos);
    CHECK(j3.obj.at("s").s.size() >= valid_utf8.size() + 2);
    CHECK(j3.obj.at("s").s.substr(j3.obj.at("s").s.size() - 2) == "ok");
}

void test_qwen35moe_array_kv_and_cli_passthrough(const std::filesystem::path& dir) {
    const auto p = dir / "qwen35.gguf";
    GgufWriter w;
    w.add_str("general.architecture", "qwen35moe");
    w.add_u32("qwen35moe.block_count", 8);
    w.add_u32("qwen35moe.context_length", 131072);
    w.add_u32("qwen35moe.attention.head_count", 16);
    w.add_u32_array("qwen35moe.attention.head_count_kv", {0, 0, 0, 2, 0, 0, 0, 2});
    w.add_u32("qwen35moe.attention.key_length", 256);
    w.add_u32("qwen35moe.attention.value_length", 256);
    w.add_tensor("token_embd.weight", {64, 64}, 1);
    w.write_to(p);

    const auto r = strata::poly::probe_model_file(p.string(), {}, {}, "metal");
    CHECK(r.valid_gguf);
    CHECK(r.supported);
    // 2 full-attention layers * 2 kv heads * 512 * 2 = 4096 B/tok
    CHECK(r.kv_per_token_f16_bytes == 4096);
    // Array head_count_kv does not satisfy engine.cpp:14421 scalar heads->u > 0 check -> fp16 default on Metal
    CHECK(r.default_kv_format == "fp16");

    // Scalar qwen35moe on Metal -> default_kv_format == "q8_0"; on CUDA -> "fp16"; on SYCL -> fp16-only
    const auto p_scalar = dir / "qwen35_scalar.gguf";
    GgufWriter ws;
    ws.add_str("general.architecture", "qwen35moe");
    ws.add_u32("qwen35moe.block_count", 8);
    ws.add_u32("qwen35moe.attention.head_count", 16);
    ws.add_u32("qwen35moe.attention.head_count_kv", 2);
    ws.add_u32("qwen35moe.attention.key_length", 256);
    ws.add_u32("qwen35moe.attention.value_length", 256);
    ws.add_u32("qwen35moe.full_attention_interval", 4);
    ws.add_tensor("token_embd.weight", {64, 64}, 1);
    ws.write_to(p_scalar);
    const auto rs_metal = strata::poly::probe_model_file(p_scalar.string(), {}, {}, "metal");
    const auto rs_cuda = strata::poly::probe_model_file(p_scalar.string(), {}, {}, "cuda");
    const auto rs_sycl = strata::poly::probe_model_file(p_scalar.string(), {}, {}, "sycl");
    CHECK(rs_metal.supported && rs_metal.default_kv_format == "q8_0");
    CHECK(rs_cuda.supported && rs_cuda.default_kv_format == "fp16");
    CHECK(rs_sycl.supported && rs_sycl.default_kv_format == "fp16" &&
          rs_sycl.supported_kv_formats == (std::vector<std::string>{"fp16"}));

    // clover_moe on Metal -> default_kv_format == "fp16" (engine.cpp only auto-promotes arch == "qwen35moe")
    const auto p_clover = dir / "clover.gguf";
    GgufWriter wc;
    wc.add_str("general.architecture", "clover_moe");
    wc.add_u32("clover_moe.block_count", 8);
    wc.add_u32("clover_moe.attention.head_count", 16);
    wc.add_u32("clover_moe.attention.head_count_kv", 2);
    wc.add_u32("clover_moe.attention.key_length", 256);
    wc.add_u32("clover_moe.attention.value_length", 256);
    wc.add_tensor("token_embd.weight", {64, 64}, 1);
    wc.write_to(p_clover);
    const auto rclover = strata::poly::probe_model_file(p_clover.string(), {}, {}, "metal");
    CHECK(rclover.supported && rclover.default_kv_format == "fp16");

    // Without --json: emits concise summary and exits 0
    std::ostringstream out_ss, err_ss;
    std::string a0 = "strata-poly", a1 = "--probe-model", a2 = p.string();
    char* argv[] = {a0.data(), a1.data(), a2.data()};
    const int rc = strata::poly::maybe_run_probe_model_cli(3, argv, nullptr, &out_ss, &err_ss, "metal");
    CHECK(rc == 0);
    CHECK(out_ss.str().find("arch=qwen35moe") != std::string::npos);
    CHECK(out_ss.str().find("supported=true") != std::string::npos);

    // Without --probe-model: returns -1 so normal CLI runs unchanged
    std::string n0 = "strata-poly", n1 = "--model", n2 = p.string(), n3 = "--serve";
    char* navgv[] = {n0.data(), n1.data(), n2.data(), n3.data()};
    const int nrc = strata::poly::maybe_run_probe_model_cli(4, navgv, nullptr, &out_ss, &err_ss, "metal");
    CHECK(nrc == -1);
}

void test_ple_gguf_override(const std::filesystem::path& dir) {
    // 1. Standalone --ple-gguf overrides shadowed PLE tensor and sums all PLE tensors in the override file.
    const auto base_p = dir / "q4_with_shadow_ple.gguf";
    GgufWriter wb;
    wb.add_str("general.architecture", "qwen4exp");
    wb.add_u32("qwen4exp.block_count", 8);
    wb.add_u32("qwen4exp.context_length", 65536);
    wb.add_u32("qwen4exp.attention.head_count", 8);
    wb.add_u32("qwen4exp.attention.head_count_kv", 2);
    wb.add_u32("qwen4exp.attention.key_length", 128);
    wb.add_u32("qwen4exp.attention.value_length", 128);
    wb.add_tensor("token_embd.weight", {128, 64}, 1);             // 16384 B dense
    wb.add_tensor("per_layer_token_embd.weight", {128, 32}, 24);  // 4096 B shadowed PLE
    wb.write_to(base_p);

    const auto ple_p = dir / "ple_override.gguf";
    GgufWriter wp;
    wp.add_tensor("per_layer_token_embd.weight", {128, 512}, 24);  // 65536 B
    wp.add_tensor("per_layer_token_embd.scale", {512}, 0);         // 2048 B
    wp.write_to(ple_p);

    const auto r = strata::poly::probe_model_file(base_p.string(), {}, ple_p.string(), "metal");
    CHECK(r.valid_gguf);
    CHECK(r.supported);
    CHECK(r.dense_bytes == 16384);
    CHECK(r.ple_bytes == 65536 + 2048);
    CHECK(r.ple_direct_supported);
    CHECK(r.total_file_bytes == std::filesystem::file_size(base_p) + std::filesystem::file_size(ple_p));

    // CLI --probe-model ... --ple-gguf ... --json
    std::ostringstream out_ss, err_ss;
    std::string a0 = "strata-poly", a1 = "--probe-model", a2 = base_p.string(),
                a3 = "--ple-gguf", a4 = ple_p.string(), a5 = "--json";
    char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data()};
    const int rc = strata::poly::maybe_run_probe_model_cli(6, argv, nullptr, &out_ss, &err_ss, "metal");
    CHECK(rc == 0);
    JsonVal j;
    CHECK(parse_strict_json(out_ss.str(), j));
    CHECK(j.obj.at("ple_bytes").u == 65536 + 2048);
    CHECK(j.obj.at("supported").b == true);

    // 2. Split qwen4exp with omitted tail shard + --ple-gguf supplying PLE table
    const auto s1 = dir / "q4ple-00001-of-00002.gguf";
    GgufWriter ws1;
    ws1.add_str("general.architecture", "qwen4exp");
    ws1.add_u32("split.no", 0);
    ws1.add_u32("split.count", 2);
    ws1.add_u32("qwen4exp.block_count", 8);
    ws1.add_u32("qwen4exp.attention.head_count", 8);
    ws1.add_u32("qwen4exp.attention.head_count_kv", 2);
    ws1.add_u32("qwen4exp.attention.key_length", 128);
    ws1.add_u32("qwen4exp.attention.value_length", 128);
    ws1.add_tensor("token_embd.weight", {128, 64}, 1);
    ws1.write_to(s1);

    const auto r_split_ple = strata::poly::probe_model_file(s1.string(), {}, ple_p.string(), "cuda");
    CHECK(r_split_ple.valid_gguf);
    CHECK(r_split_ple.supported);
    CHECK(r_split_ple.split_complete);
    CHECK(r_split_ple.ple_bytes == 65536 + 2048);

    // 3. --ple-gguf with non-qwen4exp model -> supported=false, ple_file size NOT added to total_file_bytes
    const auto non_q4 = dir / "qwen35_non_q4.gguf";
    GgufWriter wq35;
    wq35.add_str("general.architecture", "qwen35moe");
    wq35.add_u32("qwen35moe.block_count", 4);
    wq35.add_tensor("token_embd.weight", {64, 64}, 1);
    wq35.write_to(non_q4);

    const auto r_bad_ple = strata::poly::probe_model_file(non_q4.string(), {}, ple_p.string(), "cuda");
    CHECK(r_bad_ple.valid_gguf);
    CHECK(!r_bad_ple.supported);
    CHECK(r_bad_ple.reason.find("--ple-gguf") != std::string::npos);
    CHECK(r_bad_ple.reason.find("qwen4exp") != std::string::npos);
    CHECK(r_bad_ple.total_file_bytes == std::filesystem::file_size(non_q4));
    CHECK(r_bad_ple.ple_bytes == 0);
    CHECK(!r_bad_ple.ple_direct_supported);
}

void test_gemma4_and_inkling2_kv_gating_and_unsloth_aliases(const std::filesystem::path& dir) {
    // 1. gemma4 KV gating: int8/int8k on CUDA/HIP only (not Metal/SYCL), validating both key_length & key_length_swa
    {
        const auto p = dir / "gemma4_ok.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "gemma4");
        w.add_u32("gemma4.block_count", 4);
        w.add_u32("gemma4.attention.head_count", 16);
        w.add_u32_array("gemma4.attention.head_count_kv", {4, 4, 4, 4});
        w.add_u32_array("gemma4.attention.sliding_window_pattern", {1, 1, 1, 0});
        w.add_u32("gemma4.attention.key_length", 256);
        w.add_u32("gemma4.attention.value_length", 256);
        w.add_u32("gemma4.attention.key_length_swa", 128);
        w.add_u32("gemma4.attention.value_length_swa", 128);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p);

        const auto rc = strata::poly::probe_model_file(p.string(), {}, {}, "cuda");
        const auto rh = strata::poly::probe_model_file(p.string(), {}, {}, "hip");
        const auto rm = strata::poly::probe_model_file(p.string(), {}, {}, "metal");
        const auto rs = strata::poly::probe_model_file(p.string(), {}, {}, "sycl");
        CHECK(rc.supported && rc.supported_kv_formats == (std::vector<std::string>{"fp16", "int8", "int8k"}));
        CHECK(rh.supported && rh.supported_kv_formats == (std::vector<std::string>{"fp16", "int8", "int8k"}));
        CHECK(rm.supported && rm.supported_kv_formats == (std::vector<std::string>{"fp16"}));
        CHECK(rs.supported && rs.supported_kv_formats == (std::vector<std::string>{"fp16"}));
        CHECK(rc.default_kv_format == "fp16" && rm.default_kv_format == "fp16");
    }
    {
        // key_length_swa = 96 fails Gemma 4 int8 rule (must be 64 or >= 128)
        const auto p = dir / "gemma4_bad_swa.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "gemma4");
        w.add_u32("gemma4.block_count", 4);
        w.add_u32("gemma4.attention.head_count", 16);
        w.add_u32("gemma4.attention.head_count_kv", 4);
        w.add_u32("gemma4.attention.key_length", 256);
        w.add_u32("gemma4.attention.value_length", 256);
        w.add_u32("gemma4.attention.key_length_swa", 96);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p);

        const auto rc = strata::poly::probe_model_file(p.string(), {}, {}, "cuda");
        CHECK(rc.supported && rc.supported_kv_formats == (std::vector<std::string>{"fp16"}));
    }

    // 2. Unsloth inkling2 metadata aliases (loop.core_start, loop.core_end, num_loops) + relative_length gating
    {
        const auto p = dir / "inkling2_unsloth.gguf";
        GgufWriter w;
        w.add_str("general.architecture", "inkling2");
        w.add_u32("inkling2.block_count", 48);      // 24 weight layers with 12-layer core x 3 passes = 48 apps
        w.add_u32("inkling2.loop.core_start", 4);
        w.add_u32("inkling2.loop.core_end", 16);
        w.add_u32("inkling2.num_loops", 3);
        w.add_u32("inkling2.attention.head_count", 16);
        w.add_u32("inkling2.attention.head_count_kv", 8);
        w.add_u32("inkling2.attention.key_length", 128);
        w.add_u32("inkling2.attention.value_length", 128);
        w.add_u32("inkling2.attention.relative_length", 16);
        // 48-entry sliding_window_pattern: make every 4th entry full (0), others SWA (1).
        // Pre-core il in [0..3]: 1 full (il=3) x 1 = 1 slot
        // Core il in [4..15]: 3 full (il=7,11,15) x 3 passes = 9 slots
        // Post-core il in [16..23] -> pat_idx in [40..47]: 2 full (pat_idx=43,47) x 1 = 2 slots
        // Total full slots = 12; per slot = 8 * (128+128) * 2 = 4096 B -> 49152 B/tok
        std::vector<uint32_t> pat(48, 1);
        for (size_t i = 3; i < 48; i += 4) pat[i] = 0;
        w.add_u32_array("inkling2.attention.sliding_window_pattern", pat);
        w.add_tensor("token_embd.weight", {64, 64}, 1);
        w.write_to(p);

        const auto rc = strata::poly::probe_model_file(p.string(), {}, {}, "cuda");
        const auto rm = strata::poly::probe_model_file(p.string(), {}, {}, "metal");
        const auto rh = strata::poly::probe_model_file(p.string(), {}, {}, "hip");
        const auto rs = strata::poly::probe_model_file(p.string(), {}, {}, "sycl");
        CHECK(rc.supported);
        CHECK(rc.n_layer == 24);
        CHECK(rc.kv_per_token_f16_bytes == 49152);
        CHECK(rc.supported_kv_formats == (std::vector<std::string>{"fp16", "q8_0", "q4_0", "fp8"}));
        CHECK(rm.supported_kv_formats == (std::vector<std::string>{"fp16", "q8_0", "q4_0", "fp8"}));
        CHECK(rh.supported_kv_formats == (std::vector<std::string>{"fp16", "q8_0"}));
        CHECK(rs.supported_kv_formats == (std::vector<std::string>{"fp16"}));
    }
    {
        // inkling2_loop with head_dim=64 or relative_length=8 -> q4_0 & fp8 MUST be gated off
        const auto p_rel = dir / "inkling2_rel8.gguf";
        GgufWriter w1;
        w1.add_str("general.architecture", "inkling2_loop");
        w1.add_u32("inkling2_loop.block_count", 8);
        w1.add_u32("inkling2_loop.attention.head_count", 16);
        w1.add_u32("inkling2_loop.attention.head_count_kv", 8);
        w1.add_u32("inkling2_loop.attention.key_length", 128);
        w1.add_u32("inkling2_loop.attention.value_length", 128);
        w1.add_u32("inkling2_loop.attention.relative_length", 8);
        w1.add_tensor("token_embd.weight", {64, 64}, 1);
        w1.write_to(p_rel);

        const auto r_rel = strata::poly::probe_model_file(p_rel.string(), {}, {}, "cuda");
        CHECK(r_rel.supported && r_rel.supported_kv_formats == (std::vector<std::string>{"fp16", "q8_0"}));

        const auto p_d64 = dir / "inkling2_d64.gguf";
        GgufWriter w2;
        w2.add_str("general.architecture", "inkling2_loop");
        w2.add_u32("inkling2_loop.block_count", 8);
        w2.add_u32("inkling2_loop.attention.head_count", 16);
        w2.add_u32("inkling2_loop.attention.head_count_kv", 8);
        w2.add_u32("inkling2_loop.attention.key_length", 64);
        w2.add_u32("inkling2_loop.attention.value_length", 64);
        w2.add_u32("inkling2_loop.attention.relative_length", 16);
        w2.add_tensor("token_embd.weight", {64, 64}, 1);
        w2.write_to(p_d64);

        const auto r_d64 = strata::poly::probe_model_file(p_d64.string(), {}, {}, "metal");
        CHECK(r_d64.supported && r_d64.supported_kv_formats == (std::vector<std::string>{"fp16", "q8_0"}));
    }
}

}  // namespace

int main() {
    TempDir td;
    test_qwen4exp_moe_full(td.dir);
    test_dense_model(td.dir);
    test_unsupported_and_backend_matrix(td.dir);
    test_multi_shard_complete_and_missing(td.dir);
    test_corrupt_missing_non_gguf(td.dir);
    test_hostile_json_escaping(td.dir);
    test_qwen35moe_array_kv_and_cli_passthrough(td.dir);
    test_ple_gguf_override(td.dir);
    test_gemma4_and_inkling2_kv_gating_and_unsloth_aliases(td.dir);

    if (g_failures == 0) {
        std::printf("poly_model_probe_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "poly_model_probe_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
