// src/poly/omni_wire.hpp - SP3D binary wire parser, pos3d= spec decoder, prefix salt, and shared serve wire parsers.
#pragma once

#include "pos3d_map.hpp"
#include "vision_pictures.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

constexpr uint32_t kSp3dMagic = 0x44335053u;   // 'S', 'P', '3', 'D' little-endian
constexpr uint32_t kSp3dVersion = 1u;
constexpr uint32_t kSp3dMaxSpans = 4096u;
constexpr int64_t kSp3dMaxTotalRows = 1LL << 20;
constexpr size_t kSp3dMaxInlineBytes = 4u << 20;
constexpr size_t kSp3dMaxFileBytes = 16u << 20;

inline bool parse_sp3d_bytes(const uint8_t* data, size_t len, std::vector<Pos3dSpan>& out, std::string& err) {
    out.clear();
    err.clear();
    if (!data || len < 12) {
        err = "pos3d: truncated SP3D header";
        return false;
    }
    uint32_t hdr[3] = {0, 0, 0};
    std::memcpy(hdr, data, sizeof hdr);
    if (hdr[0] != kSp3dMagic) {
        err = "pos3d: bad SP3D magic";
        return false;
    }
    if (hdr[1] != kSp3dVersion) {
        err = "pos3d: unsupported SP3D version";
        return false;
    }
    if (hdr[2] > kSp3dMaxSpans) {
        err = "pos3d: too many spans";
        return false;
    }
    const uint32_t n_spans = hdr[2];
    std::vector<Pos3dSpan> spans;
    spans.reserve(n_spans);
    size_t off = 12;
    int64_t total_rows = 0;
    for (uint32_t s = 0; s < n_spans; ++s) {
        if (len - off < 24) {
            err = "pos3d: truncated span header";
            return false;
        }
        int64_t shdr[3] = {0, 0, 0};
        std::memcpy(shdr, data + off, sizeof shdr);
        off += 24;
        const int64_t at = shdr[0];
        const int64_t n = shdr[1];
        const int64_t after_pos = shdr[2];
        if (at < 0 || n < 1 || after_pos < 0 || n > kSp3dMaxTotalRows - total_rows) {
            err = "pos3d: invalid span bounds";
            return false;
        }
        total_rows += n;
        const size_t n_coords = static_cast<size_t>(n) * 3u;
        const size_t thw_bytes = n_coords * sizeof(int32_t);
        if (len - off < thw_bytes) {
            err = "pos3d: truncated span coordinates";
            return false;
        }
        Pos3dSpan sp;
        sp.at = at;
        sp.n = n;
        sp.after_pos = after_pos;
        sp.thw.resize(n_coords);
        std::memcpy(sp.thw.data(), data + off, thw_bytes);
        off += thw_bytes;
        spans.push_back(std::move(sp));
    }
    if (off != len) {
        err = "pos3d: trailing bytes after SP3D payload";
        return false;
    }
    try {
        Pos3dMap validator;
        validator.set(std::move(spans));
        out = validator.spans();
    } catch (const std::logic_error& e) {
        err = e.what();
        return false;
    }
    return true;
}

inline std::vector<uint8_t> encode_sp3d_bytes(const std::vector<Pos3dSpan>& spans) {
    Pos3dMap validator;
    validator.set(spans);
    if (spans.size() > kSp3dMaxSpans) throw std::logic_error("pos3d: too many spans");
    size_t total_bytes = 12;
    int64_t total_rows = 0;
    for (const auto& sp : spans) {
        if (sp.n > kSp3dMaxTotalRows - total_rows) throw std::logic_error("pos3d: too many rows");
        total_rows += sp.n;
        total_bytes += 24 + sp.thw.size() * sizeof(int32_t);
    }
    std::vector<uint8_t> buf(total_bytes);
    const uint32_t hdr[3] = {kSp3dMagic, kSp3dVersion, static_cast<uint32_t>(spans.size())};
    std::memcpy(buf.data(), hdr, sizeof hdr);
    size_t off = 12;
    for (const auto& sp : spans) {
        const int64_t shdr[3] = {sp.at, sp.n, sp.after_pos};
        std::memcpy(buf.data() + off, shdr, sizeof shdr);
        off += 24;
        const size_t thw_bytes = sp.thw.size() * sizeof(int32_t);
        if (thw_bytes) {
            std::memcpy(buf.data() + off, sp.thw.data(), thw_bytes);
            off += thw_bytes;
        }
    }
    return buf;
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(kTbl[(v >> 6) & 0x3Fu]);
        out.push_back(kTbl[v & 0x3Fu]);
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(kTbl[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

inline bool base64_decode_strict(const std::string& in, size_t max_decoded, std::vector<uint8_t>& out,
                                 std::string& err) {
    out.clear();
    err.clear();
    if (in.empty() || (in.size() % 4u) != 0) {
        err = "pos3d: bad base64 length";
        return false;
    }
    auto val = [](unsigned char c) noexcept -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
        if (c >= '0' && c <= '9') return 52 + (c - '0');
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    const size_t groups = in.size() / 4u;
    size_t pad = 0;
    if (in[in.size() - 1] == '=') ++pad;
    if (in[in.size() - 2] == '=') ++pad;
    if (groups * 3u - pad > max_decoded) {
        err = "pos3d: inline payload exceeds size limit";
        return false;
    }
    out.reserve(groups * 3u - pad);
    for (size_t g = 0; g < groups; ++g) {
        const size_t base = g * 4u;
        const bool last = (g + 1u == groups);
        const unsigned char c0 = static_cast<unsigned char>(in[base]);
        const unsigned char c1 = static_cast<unsigned char>(in[base + 1]);
        const unsigned char c2 = static_cast<unsigned char>(in[base + 2]);
        const unsigned char c3 = static_cast<unsigned char>(in[base + 3]);
        const int v0 = val(c0), v1 = val(c1);
        if (v0 < 0 || v1 < 0) {
            err = "pos3d: invalid base64 character";
            return false;
        }
        if (c2 == '=' || c3 == '=') {
            if (!last) {
                err = "pos3d: unexpected base64 padding";
                return false;
            }
            if (c2 == '=' && c3 == '=') {
                if ((v1 & 0x0F) != 0) {
                    err = "pos3d: non-zero base64 padding bits";
                    return false;
                }
                out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
            } else if (c2 != '=' && c3 == '=') {
                const int v2 = val(c2);
                if (v2 < 0) {
                    err = "pos3d: invalid base64 character";
                    return false;
                }
                if ((v2 & 0x03) != 0) {
                    err = "pos3d: non-zero base64 padding bits";
                    return false;
                }
                out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
                out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
            } else {
                err = "pos3d: malformed base64 padding";
                return false;
            }
        } else {
            const int v2 = val(c2), v3 = val(c3);
            if (v2 < 0 || v3 < 0) {
                err = "pos3d: invalid base64 character";
                return false;
            }
            out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
            out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
            out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
        }
    }
    return true;
}

inline bool parse_pos3d_spec(const std::string& spec, std::vector<Pos3dSpan>& out, std::string& err) {
    out.clear();
    err.clear();
    if (spec.rfind("inline:", 0) == 0) {
        std::vector<uint8_t> raw;
        if (!base64_decode_strict(spec.substr(7), kSp3dMaxInlineBytes, raw, err)) return false;
        return parse_sp3d_bytes(raw.data(), raw.size(), out, err);
    }
    if (spec.rfind("file:", 0) == 0) {
        std::string fpath;
        if (!percent_decode_path(spec.substr(5), fpath)) {
            err = "pos3d: bad file path";
            return false;
        }
        std::FILE* f = std::fopen(fpath.c_str(), "rb");
        if (!f) {
            err = "pos3d: cannot open " + fpath;
            return false;
        }
        std::vector<uint8_t> raw;
        uint8_t chunk[16384];
        for (;;) {
            const size_t got = std::fread(chunk, 1, sizeof chunk, f);
            if (got > 0) {
                if (raw.size() + got > kSp3dMaxFileBytes) {
                    std::fclose(f);
                    err = "pos3d: file exceeds size limit";
                    return false;
                }
                raw.insert(raw.end(), chunk, chunk + got);
            }
            if (got < sizeof chunk) {
                if (std::ferror(f)) {
                    std::fclose(f);
                    err = "pos3d: read error on " + fpath;
                    return false;
                }
                break;
            }
        }
        std::fclose(f);
        return parse_sp3d_bytes(raw.data(), raw.size(), out, err);
    }
    err = "pos3d: expected inline:<base64> or file:<path>";
    return false;
}

/// Mixes sparse 3D coordinates into already-patched negative image token IDs so prefix caches never alias
/// identical image bytes placed at different Canvas coordinates. 0-op when `spans` is empty.
inline void apply_pos3d_prefix_salt(std::vector<int32_t>& ids, const std::vector<Pos3dSpan>& spans) noexcept {
    if (spans.empty()) return;
    for (const auto& sp : spans) {
        for (int64_t j = 0; j < sp.n; ++j) {
            const int64_t idx = sp.at + j;
            if (idx < 0 || static_cast<size_t>(idx) >= ids.size()) continue;
            const int32_t old_id = ids[static_cast<size_t>(idx)];
            if (old_id >= 0) continue;
            const size_t off = static_cast<size_t>(j) * 3u;
            struct SaltInput {
                int32_t old_id;
                int32_t t;
                int32_t h;
                int32_t w;
                int64_t at;
                int64_t after_pos;
            };
            const SaltInput in{old_id, sp.thw[off], sp.thw[off + 1], sp.thw[off + 2], sp.at, sp.after_pos};
            const uint64_t h = picture_fnv1a(&in, sizeof in);
            const uint32_t folded = static_cast<uint32_t>(((h >> 34) ^ h) & 0x3FFFFFFFull);
            ids[static_cast<size_t>(idx)] = -1 - static_cast<int32_t>(folded);
        }
    }
}

// ---- Wire-parsing helpers shared with serve protocol (main.cpp) ----

inline bool parse_img_keys(const char* v, std::vector<uint64_t>& out) {
    out.clear();
    if (!v || !*v) return false;
    const char* s = v;
    while (*s != '\0') {
        char* end = nullptr;
        const unsigned long long val = std::strtoull(s, &end, 16);
        if (end == s) return false;
        out.push_back(static_cast<uint64_t>(val));
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') return false;
        } else if (*s != '\0') {
            return false;
        }
    }
    return !out.empty();
}

inline bool parse_extra_marks(const char* v, std::vector<int64_t>& out) {
    out.clear();
    if (!v || !*v) return false;
    const char* s = v;
    while (*s != '\0') {
        if (out.size() >= 4) return false;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        errno = 0;
        const long long val = std::strtoll(s, &end, 10);
        if (errno != 0 || end == s || val <= 0) return false;
        out.push_back(static_cast<int64_t>(val));
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') return false;
        } else if (*s != '\0') {
            return false;
        }
    }
    return !out.empty();
}

inline std::string sanitize_proto_err(std::string msg) {
    for (char& c : msg) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return msg.empty() ? std::string("error") : msg;
}

struct GrammarFrame {
    static constexpr uint64_t kMaxPayload = 512 * 1024;
    static constexpr uint64_t kHardMaxDrain = 4ULL << 20;
    std::string gid, kind, payload;
    uint64_t stop_seq = 0;
    uint64_t length = 0;
    bool valid = false;
    bool strict = false;

    bool read(const std::string& line) {
        std::istringstream header(line.substr(6));
        std::string flag, len, extra;
        if (!(header >> gid >> kind >> flag >> len) || (header >> extra)) return true;
        const auto end = len.data() + len.size();
        const auto result = std::from_chars(len.data(), end, length);
        if (result.ec != std::errc{} || result.ptr != end) return true;
        if (length > kHardMaxDrain) {
            std::fprintf(stderr, "strata-poly: GCOMP payload too large (%llu); closing\n",
                         static_cast<unsigned long long>(length));
            return false;
        }
        valid = (flag == "0" || flag == "1");
        strict = flag == "1";
        const bool keep = valid && length <= kMaxPayload;
        if (keep) payload.resize(static_cast<size_t>(length));
        char discard[16384];
        for (uint64_t offset = 0; offset < length;) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(length - offset, sizeof discard));
            char* dst = keep ? payload.data() + offset : discard;
            const size_t got = std::fread(dst, 1, chunk, stdin);
            if (got == 0) return false;
            offset += got;
        }
        return true;
    }
};

inline bool is_valid_pin_name(const std::string& name) {
    if (name.empty() || name.size() > 64 || name == "." || name == "..") return false;
    return std::all_of(name.begin(), name.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '-' || c == '_' || c == '.';
    });
}

inline bool is_prefix_bin_name(const std::string& name) {
    return name.size() > 11 && name.rfind("prefix-", 0) == 0 && name.compare(name.size() - 4, 4, ".bin") == 0;
}

inline bool is_prefix_part_name(const std::string& name) {
    return name.size() > 12 && name.rfind("prefix-", 0) == 0 && name.compare(name.size() - 5, 5, ".part") == 0;
}

inline bool parse_prefix_part_pid(const std::string& name, unsigned long& pid_out) {
    if (!is_prefix_part_name(name)) return false;
    const size_t bin_dot = name.rfind(".bin.");
    const size_t part_pos = name.size() - 5;
    if (bin_dot == std::string::npos || bin_dot <= 7 || bin_dot + 5 >= part_pos) return false;
    const std::string pid_str = name.substr(bin_dot + 5, part_pos - (bin_dot + 5));
    for (char c : pid_str)
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long v = std::strtoul(pid_str.c_str(), &end, 10);
    if (errno == ERANGE || end == pid_str.c_str() || *end != '\0' || v == 0) return false;
    pid_out = v;
    return true;
}

inline bool parse_vram_cmd(const std::string& line, long long& reserve, bool& vision_return, bool& defer_grow) {
    reserve = -1;
    vision_return = false;
    defer_grow = false;
    const size_t arg_pos = line.find_first_not_of(' ', 4);
    if (arg_pos == std::string::npos) return true;
    auto consume_vision_tokens = [&](size_t pos) -> bool {
        if (pos == std::string::npos) return true;
        const char* tok = line.c_str() + pos;
        if (std::strncmp(tok, "vision-return", 13) != 0 || (tok[13] != '\0' && tok[13] != ' ')) return false;
        vision_return = true;
        const size_t next = line.find_first_not_of(' ', pos + 13);
        if (next == std::string::npos) return true;
        const char* q = line.c_str() + next;
        if (std::strncmp(q, "defer-grow", 10) != 0 || (q[10] != '\0' && q[10] != ' ')) return false;
        defer_grow = true;
        return line.find_first_not_of(' ', next + 10) == std::string::npos;
    };
    const char* p = line.c_str() + arg_pos;
    if (std::strncmp(p, "vision-return", 13) == 0 && (p[13] == '\0' || p[13] == ' ')) {
        return consume_vision_tokens(arg_pos);
    }
    char* end = nullptr;
    errno = 0;
    reserve = std::strtoll(p, &end, 10);
    if (errno != 0 || end == p || (*end != '\0' && *end != ' ') || reserve < 0 || reserve > (1LL << 24)) {
        return false;
    }
    return consume_vision_tokens(line.find_first_not_of(' ', static_cast<size_t>(end - line.c_str())));
}

}   // namespace strata::poly
