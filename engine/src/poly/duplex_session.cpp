// src/poly/duplex_session.cpp - model-agnostic streaming multimodal duplex session controller (--serve S* verbs).
#include "duplex_session.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool match_verb(const std::string& line, const char* verb, size_t len) noexcept {
    return line.size() >= len && line.compare(0, len, verb) == 0 && (line.size() == len || line[len] == ' ');
}

std::vector<std::string> split_ws_tokens(const std::string& s, size_t start) {
    std::vector<std::string> out;
    size_t i = start;
    const size_t n = s.size();
    while (i < n) {
        while (i < n && s[i] == ' ') ++i;
        if (i >= n) break;
        const size_t begin = i;
        while (i < n && s[i] != ' ') ++i;
        out.emplace_back(s, begin, i - begin);
    }
    return out;
}

bool parse_bool01(const std::string& v, bool& out) noexcept {
    if (v == "0") {
        out = false;
        return true;
    }
    if (v == "1") {
        out = true;
        return true;
    }
    return false;
}

bool parse_i64_strict(const std::string& v, int64_t lo, int64_t hi, int64_t& out) noexcept {
    if (v.empty()) return false;
    const unsigned char c0 = static_cast<unsigned char>(v[0]);
    if (!std::isdigit(c0) && !(c0 == '-' && v.size() > 1 && std::isdigit(static_cast<unsigned char>(v[1])))) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(v.c_str(), &end, 10);
    if (errno != 0 || end != v.c_str() + v.size() || val < lo || val > hi) return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool parse_u64_strict(const std::string& v, uint64_t& out) noexcept {
    if (v.empty() || !std::isdigit(static_cast<unsigned char>(v[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(v.c_str(), &end, 10);
    if (errno != 0 || end != v.c_str() + v.size()) return false;
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_f32_strict(const std::string& v, float& out) noexcept {
    if (v.empty() || std::isspace(static_cast<unsigned char>(v[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const float val = std::strtof(v.c_str(), &end);
    if (errno == ERANGE || end != v.c_str() + v.size() || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool parse_id_csv(const std::string& v, int n_vocab, std::vector<int32_t>& out, std::string& err, const char* label) {
    out.clear();
    if (v.empty()) {
        err = std::string("empty ") + label + " token list";
        return false;
    }
    const char* p = v.c_str();
    while (*p != '\0') {
        if (!std::isdigit(static_cast<unsigned char>(*p))) {
            err = std::string("invalid ") + label + " token id";
            out.clear();
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const long long id = std::strtoll(p, &end, 10);
        if (errno != 0 || end == p || id < 0 || id > INT32_MAX || (n_vocab > 0 && id >= n_vocab)) {
            err = std::string(label) + " token id out of range";
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(id));
        p = end;
        if (*p == ',') {
            ++p;
            if (*p == '\0') {
                err = std::string("trailing comma in ") + label;
                out.clear();
                return false;
            }
        } else if (*p != '\0') {
            err = std::string("malformed ") + label + " token list";
            out.clear();
            return false;
        }
    }
    return !out.empty();
}

#ifndef _WIN32
bool open_shm_view_auto_size(const std::string& shm_name, strata::vision_shm::ShmView& out, std::string& err) {
    if (!strata::vision_shm::is_valid_shm_name(shm_name)) {
        err = "invalid shared memory name: " + shm_name;
        return false;
    }
    const int fd = ::shm_open(shm_name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        err = "shm_open(" + shm_name + ") failed (" + std::string(std::strerror(errno)) + ")";
        return false;
    }
    struct stat st{};
    const int rc = ::fstat(fd, &st);
    const int saved_err = errno;
    ::close(fd);
    if (rc != 0) {
        err = "fstat(" + shm_name + ") failed (" + std::string(std::strerror(saved_err)) + ")";
        return false;
    }
    if (st.st_size < 20 || static_cast<uint64_t>(st.st_size) > (1ULL << 31)) {
        err = "shared memory " + shm_name + " has invalid size";
        return false;
    }
    return strata::vision_shm::ShmView::open(shm_name, static_cast<size_t>(st.st_size), out, err);
}
#endif

}   // namespace

bool is_valid_duplex_tag(const std::string& tag) noexcept {
    if (tag.empty() || tag.size() > 64) return false;
    for (unsigned char c : tag) {
        if (c < 0x21 || c > 0x7E) return false;
    }
    return true;
}

bool parse_sopen(const std::string& line, SopenReq& out, std::string& err) {
    out = SopenReq{};
    err.clear();
    if (!match_verb(line, "SOPEN", 5)) {
        err = "expected SOPEN";
        return false;
    }
    const auto toks = split_ws_tokens(line, 5);
    for (const std::string& tok : toks) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0) {
            err = "bad SOPEN argument: " + tok;
            return false;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "hidden") {
            if (!parse_bool01(val, out.hidden)) {
                err = "bad hidden (expected 0 or 1)";
                return false;
            }
        } else if (key == "snap_slots") {
            int64_t v = 0;
            if (!parse_i64_strict(val, 0, DuplexSession::kMaxSnapSlots, v)) {
                err = "bad snap_slots (expected 0..4)";
                return false;
            }
            out.snap_slots = static_cast<int>(v);
        } else if (key == "hidden_shm") {
            std::string decoded;
            if (!percent_decode_path(val, decoded)) {
                err = "bad hidden_shm path";
                return false;
            }
            out.hidden_shm = std::move(decoded);
        } else {
            err = "unknown SOPEN option: " + key;
            return false;
        }
    }
    return true;
}

bool parse_sfeed(const std::string& line, int n_vocab, SfeedReq& out, std::string& err) {
    out = SfeedReq{};
    err.clear();
    if (!match_verb(line, "SFEED", 5)) {
        err = "expected SFEED";
        return false;
    }
    const auto toks = split_ws_tokens(line, 5);
    if (toks.empty()) {
        err = "SFEED requires token ids";
        return false;
    }
    size_t idx = 0;
    while (idx < toks.size()) {
        const std::string& tok = toks[idx];
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) break;
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "pos3d") {
            if (val.empty()) {
                err = "bad pos3d";
                return false;
            }
            out.pos3d = val;
        } else if (key == "emb") {
            if (val.empty()) {
                err = "bad emb";
                return false;
            }
            out.emb = val;
        } else if (key == "pad") {
            int64_t v = -1;
            const int64_t max_id = n_vocab > 0 ? static_cast<int64_t>(n_vocab - 1) : static_cast<int64_t>(INT32_MAX);
            if (!parse_i64_strict(val, 0, max_id, v)) {
                err = "bad pad token id";
                return false;
            }
            out.pad = static_cast<int32_t>(v);
        } else if (key == "want_logits") {
            if (!parse_bool01(val, out.want_logits)) {
                err = "bad want_logits (expected 0 or 1)";
                return false;
            }
        } else if (key == "snap") {
            if (!is_valid_duplex_tag(val)) {
                err = "bad snap tag";
                return false;
            }
            out.snap = val;
        } else {
            err = "unknown SFEED option: " + key;
            return false;
        }
        ++idx;
    }
    if (idx >= toks.size()) {
        err = "SFEED requires token ids";
        return false;
    }
    if (idx + 1 != toks.size()) {
        err = "unexpected trailing arguments after SFEED token ids";
        return false;
    }
    if (!parse_id_csv(toks[idx], n_vocab, out.ids, err, "SFEED")) return false;
    if (!out.emb.empty() && out.pad < 0) {
        err = "SFEED emb requires pad=<id>";
        return false;
    }
    return true;
}

bool parse_ssnap(const std::string& line, SsnapReq& out, std::string& err) {
    out = SsnapReq{};
    err.clear();
    if (!match_verb(line, "SSNAP", 5)) {
        err = "expected SSNAP";
        return false;
    }
    const auto toks = split_ws_tokens(line, 5);
    if (toks.size() != 1 || !is_valid_duplex_tag(toks[0])) {
        err = "expected: SSNAP <tag>";
        return false;
    }
    out.tag = toks[0];
    return true;
}

bool parse_srestore(const std::string& line, SrestoreReq& out, std::string& err) {
    out = SrestoreReq{};
    err.clear();
    if (!match_verb(line, "SRESTORE", 8)) {
        err = "expected SRESTORE";
        return false;
    }
    const auto toks = split_ws_tokens(line, 8);
    if (toks.size() != 1 || !is_valid_duplex_tag(toks[0])) {
        err = "expected: SRESTORE <tag>";
        return false;
    }
    out.tag = toks[0];
    return true;
}

bool parse_sgen(const std::string& line, int n_vocab, SgenReq& out, std::string& err) {
    out = SgenReq{};
    err.clear();
    if (!match_verb(line, "SGEN", 4)) {
        err = "expected SGEN";
        return false;
    }
    const auto toks = split_ws_tokens(line, 4);
    if (toks.empty()) {
        err = "expected: SGEN <max_new> [options...]";
        return false;
    }
    if (!parse_i64_strict(toks[0], 1, 1LL << 20, out.max_new)) {
        err = "bad SGEN max_new";
        return false;
    }
    for (size_t i = 1; i < toks.size(); ++i) {
        const std::string& tok = toks[i];
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0) {
            err = "bad SGEN argument: " + tok;
            return false;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "temperature") {
            if (!parse_f32_strict(val, out.temperature) || out.temperature < 0.0f) {
                err = "bad temperature";
                return false;
            }
        } else if (key == "top_p") {
            if (!parse_f32_strict(val, out.top_p) || out.top_p <= 0.0f || out.top_p > 1.0f) {
                err = "bad top_p";
                return false;
            }
        } else if (key == "top_k") {
            int64_t v = 0;
            if (!parse_i64_strict(val, 0, INT32_MAX, v)) {
                err = "bad top_k";
                return false;
            }
            out.top_k = static_cast<int>(v);
        } else if (key == "seed") {
            if (!parse_u64_strict(val, out.seed)) {
                err = "bad seed";
                return false;
            }
            out.has_seed = true;
        } else if (key == "stop") {
            if (!parse_id_csv(val, n_vocab, out.stop, err, "stop")) return false;
        } else if (key == "ban") {
            if (!parse_id_csv(val, n_vocab, out.ban, err, "ban")) return false;
        } else if (key == "hidden") {
            if (!parse_bool01(val, out.hidden)) {
                err = "bad hidden (expected 0 or 1)";
                return false;
            }
            out.has_hidden = true;
        } else {
            err = "unknown SGEN option: " + key;
            return false;
        }
    }
    return true;
}

bool parse_sslide(const std::string& line, SslideReq& out, std::string& err) {
    out = SslideReq{};
    err.clear();
    if (!match_verb(line, "SSLIDE", 6)) {
        err = "expected SSLIDE";
        return false;
    }
    const auto toks = split_ws_tokens(line, 6);
    if (toks.empty()) {
        err = "expected: SSLIDE keep=<n> drop_end=<m>";
        return false;
    }
    bool has_keep = false;
    bool has_drop_end = false;
    for (const std::string& tok : toks) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0) {
            err = "bad SSLIDE argument: " + tok;
            return false;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "keep") {
            if (has_keep) {
                err = "duplicate keep";
                return false;
            }
            if (!parse_i64_strict(val, 0, std::numeric_limits<int64_t>::max(), out.keep)) {
                err = "bad keep (expected non-negative integer)";
                return false;
            }
            has_keep = true;
        } else if (key == "drop_end") {
            if (has_drop_end) {
                err = "duplicate drop_end";
                return false;
            }
            if (!parse_i64_strict(val, 1, std::numeric_limits<int64_t>::max(), out.drop_end)) {
                err = "bad drop_end (expected positive integer)";
                return false;
            }
            has_drop_end = true;
        } else {
            err = "unknown SSLIDE option: " + key;
            return false;
        }
    }
    if (!has_keep || !has_drop_end) {
        err = "expected: SSLIDE keep=<n> drop_end=<m>";
        return false;
    }
    if (out.drop_end <= out.keep) {
        err = "SSLIDE requires drop_end > keep";
        return false;
    }
    return true;
}

std::string load_duplex_sve1(const std::string& spec, int32_t pad, int n_embd, int64_t base_pos,
                             const std::vector<int32_t>& ids, DuplexEmbeddings& out) {
    out.release();
    if (n_embd <= 0) return "invalid embedding width";
    if (base_pos < 0) return "invalid base position";
    if (spec.empty()) return "empty emb spec";

    struct Record {
        int n = 0;
        int nx = 0;
        size_t off = 0;
        const float* ptr = nullptr;
        bool is_file = false;
    };
    std::vector<Record> records;

    const auto read_sve_file = [&](const std::string& fpath) -> std::string {
#ifdef _WIN32
        const std::wstring wfpath = strata::vision_shm::utf8_to_wide(fpath);
        std::FILE* f = wfpath.empty() ? nullptr : _wfopen(wfpath.c_str(), L"rb");
#else
        std::FILE* f = std::fopen(fpath.c_str(), "rb");
#endif
        if (!f) return "cannot open " + fpath;
        std::string err;
        int rec_cnt = 0;
        for (;;) {
            int32_t hdr[5] = {0, 0, 0, 0, 0};
            const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
            if (got == 0) break;
            if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > (1 << 20) || hdr[2] < 1 || hdr[3] < 1 ||
                static_cast<int64_t>(hdr[2]) * static_cast<int64_t>(hdr[3]) != hdr[1] || hdr[4] != n_embd) {
                err = "bad SVE1 embeddings file (expected width " + std::to_string(n_embd) + ")";
                break;
            }
            const size_t off = out.rows.size();
            const size_t count = static_cast<size_t>(hdr[1]) * static_cast<size_t>(n_embd);
            out.rows.resize(off + count);
            if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
                err = "short SVE1 embeddings file";
                break;
            }
            records.push_back({hdr[1], hdr[2], off, nullptr, true});
            ++rec_cnt;
        }
        std::fclose(f);
        if (!err.empty()) return err;
        if (rec_cnt == 0) return "empty SVE1 embeddings file " + fpath;
        return {};
    };

    const auto read_shm_segment = [&](const std::string& shm_seg) -> std::string {
        strata::vision_shm::ShmView view;
        std::string verr;
        const size_t col = shm_seg.rfind(':');
        std::string name;
        size_t nbytes = 0;
        bool auto_sized = false;
        if (col != std::string::npos) {
            if (col == 0 || col + 1 >= shm_seg.size()) return "bad shm emb segment: " + shm_seg;
            name = shm_seg.substr(0, col);
            const std::string bstr = shm_seg.substr(col + 1);
            uint64_t nbytes_u64 = 0;
            if (!parse_u64_strict(bstr, nbytes_u64) || nbytes_u64 < 20 || nbytes_u64 > (1ULL << 31)) {
                return "bad shm emb byte count: " + shm_seg;
            }
            nbytes = static_cast<size_t>(nbytes_u64);
            if (!strata::vision_shm::ShmView::open(name, nbytes, view, verr)) return verr;
            nbytes = std::min(nbytes, view.size);
        } else {
#ifdef _WIN32
            return "shm emb segment requires :<nbytes> on Windows: " + shm_seg;
#else
            name = shm_seg;
            if (!open_shm_view_auto_size(name, view, verr)) return verr;
            nbytes = view.size;
            auto_sized = true;
#endif
        }
        const uint8_t* base = static_cast<const uint8_t*>(view.ptr);
        const auto tail_all_zero = [&](size_t from) noexcept {
            for (size_t k = from; k < nbytes; ++k) {
                if (base[k] != 0u) return false;
            }
            return true;
        };
        int rec_cnt = 0;
        size_t off = 0;
        while (off < nbytes) {
            if (nbytes - off < 20) {
                // macOS shm_open rounds fstat().st_size up to 16 KiB pages, zero-padding the tail.
                if (auto_sized && rec_cnt > 0 && tail_all_zero(off)) break;
                return "truncated SVE1 header in shm " + name;
            }
            int32_t hdr[5] = {0, 0, 0, 0, 0};
            std::memcpy(hdr, base + off, sizeof hdr);
            if (auto_sized && rec_cnt > 0 && hdr[0] == 0 && tail_all_zero(off)) break;
            if (hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > (1 << 20) || hdr[2] < 1 || hdr[3] < 1 ||
                static_cast<int64_t>(hdr[2]) * static_cast<int64_t>(hdr[3]) != hdr[1] || hdr[4] != n_embd) {
                return "bad SVE1 embeddings shm (expected width " + std::to_string(n_embd) + ")";
            }
            const size_t fbytes = static_cast<size_t>(hdr[1]) * static_cast<size_t>(n_embd) * sizeof(float);
            if (nbytes - off - 20 < fbytes) return "short SVE1 embeddings shm " + name;
            records.push_back({hdr[1], hdr[2], 0, reinterpret_cast<const float*>(base + off + 20), false});
            ++rec_cnt;
            off += 20 + fbytes;
        }
        if (rec_cnt == 0) return "empty SVE1 embeddings shm " + name;
        out.views.push_back(std::move(view));
        return {};
    };

    if (spec.rfind("file:", 0) == 0) {
        std::string fpath;
        if (!percent_decode_path(spec.substr(5), fpath)) return "bad file emb path";
        if (std::string err = read_sve_file(fpath); !err.empty()) {
            out.release();
            return err;
        }
    } else if (spec.rfind("shm:", 0) == 0 || spec.rfind("mix:", 0) == 0) {
        const bool is_mix = spec.rfind("mix:", 0) == 0;
        const std::string body = spec.substr(4);
        if (body.empty()) return is_mix ? "empty mix emb spec" : "empty shm emb spec";
        size_t pos = 0;
        while (pos <= body.size()) {
            const size_t comma = body.find(',', pos);
            const std::string seg = comma == std::string::npos ? body.substr(pos) : body.substr(pos, comma - pos);
            if (seg.empty()) {
                out.release();
                return "empty emb segment";
            }
            std::string serr;
            if (seg.rfind("meta:", 0) == 0) {
                serr = "meta emb segments are not supported in SFEED";
            } else if (is_mix && seg.rfind("file:", 0) == 0) {
                std::string fpath;
                if (!percent_decode_path(seg.substr(5), fpath)) {
                    serr = "bad file emb segment: " + seg;
                } else {
                    serr = read_sve_file(fpath);
                }
            } else {
                const std::string shm_seg = (is_mix && seg.rfind("shm:", 0) == 0) ? seg.substr(4) : seg;
                serr = read_shm_segment(shm_seg);
            }
            if (!serr.empty()) {
                out.release();
                return serr;
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        std::string fpath;
        if (!percent_decode_path(spec, fpath)) return "bad file emb path";
        if (std::string err = read_sve_file(fpath); !err.empty()) {
            out.release();
            return err;
        }
    }

    out.spans.reserve(records.size());
    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j) {
            if (i + static_cast<size_t>(j) >= ids.size() || ids[i + static_cast<size_t>(j)] != pad) {
                out.release();
                return "embedding span " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and delta has fewer pad places for it";
            }
        }
        const float* rows_ptr = r.is_file ? (out.rows.data() + r.off) : r.ptr;
        out.spans.push_back({base_pos + static_cast<int64_t>(i), r.n, r.nx, rows_ptr});
        i += static_cast<size_t>(r.n);
    }
    if (std::find(ids.begin() + static_cast<std::ptrdiff_t>(i), ids.end(), pad) != ids.end()) {
        out.release();
        return "delta has more pad runs than SVE1 spans";
    }
    return {};
}

bool HiddenRingShm::open(const std::string& path, int n_embd, std::string& err) {
    close();
    err.clear();
    if (path.empty()) {
        err = "hidden_shm: empty path";
        return false;
    }
    if (n_embd <= 0) {
        err = "hidden_shm: invalid embedding width";
        return false;
    }
    const size_t slot_floats = static_cast<size_t>(n_embd);
    if (slot_floats > (std::numeric_limits<size_t>::max() / sizeof(float)) / kRingSlots) {
        err = "hidden_shm: ring size overflow";
        return false;
    }
    const size_t total = static_cast<size_t>(kRingSlots) * slot_floats * sizeof(float);

#ifdef _WIN32
    const std::wstring wpath = strata::vision_shm::utf8_to_wide(path);
    if (wpath.empty()) {
        err = "hidden_shm: cannot convert path to UTF-16";
        return false;
    }
    HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "hidden_shm: CreateFileW failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(total);
    if (!SetFilePointerEx(hf, li, nullptr, FILE_BEGIN) || !SetEndOfFile(hf)) {
        const DWORD gle = GetLastError();
        CloseHandle(hf);
        err = "hidden_shm: resize failed (error " + std::to_string(gle) + ")";
        return false;
    }
    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READWRITE, static_cast<DWORD>(static_cast<uint64_t>(total) >> 32),
                                   static_cast<DWORD>(total & 0xFFFFFFFFu), nullptr);
    if (!hm) {
        const DWORD gle = GetLastError();
        CloseHandle(hf);
        err = "hidden_shm: CreateFileMappingW failed (error " + std::to_string(gle) + ")";
        return false;
    }
    void* p = MapViewOfFile(hm, FILE_MAP_ALL_ACCESS, 0, 0, total);
    if (!p) {
        const DWORD gle = GetLastError();
        CloseHandle(hm);
        CloseHandle(hf);
        err = "hidden_shm: MapViewOfFile failed (error " + std::to_string(gle) + ")";
        return false;
    }
    std::memset(p, 0, total);
    win_file_ = static_cast<void*>(hf);
    win_map_ = static_cast<void*>(hm);
    ptr_ = static_cast<float*>(p);
    bytes_ = total;
    n_embd_ = n_embd;
    return true;
#else
    int flags = O_CREAT | O_RDWR;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags, 0600);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        err = "hidden_shm: open(" + path + ") failed (" + std::string(std::strerror(errno)) + ")";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        err = "hidden_shm: fstat failed (" + std::string(std::strerror(e)) + ")";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "hidden_shm: target is not a regular file";
        return false;
    }
    int tr = -1;
    do {
        tr = ::ftruncate(fd, static_cast<off_t>(total));
    } while (tr < 0 && errno == EINTR);
    if (tr < 0) {
        const int e = errno;
        ::close(fd);
        err = "hidden_shm: ftruncate failed (" + std::string(std::strerror(e)) + ")";
        return false;
    }
    void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        const int e = errno;
        ::close(fd);
        err = "hidden_shm: mmap failed (" + std::string(std::strerror(e)) + ")";
        return false;
    }
    std::memset(p, 0, total);
    fd_ = fd;
    ptr_ = static_cast<float*>(p);
    bytes_ = total;
    n_embd_ = n_embd;
    return true;
#endif
}

void HiddenRingShm::close() noexcept {
#ifdef _WIN32
    if (ptr_) {
        UnmapViewOfFile(ptr_);
        ptr_ = nullptr;
    }
    if (win_map_) {
        CloseHandle(static_cast<HANDLE>(win_map_));
        win_map_ = nullptr;
    }
    if (win_file_) {
        CloseHandle(static_cast<HANDLE>(win_file_));
        win_file_ = nullptr;
    }
#else
    if (ptr_ && bytes_ > 0) {
        ::munmap(ptr_, bytes_);
        ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    bytes_ = 0;
    n_embd_ = 0;
}

uint32_t HiddenRingShm::write_slot(uint64_t cursor, const float* src) noexcept {
    const uint32_t slot = static_cast<uint32_t>(cursor % kRingSlots);
    if (ptr_ && src && n_embd_ > 0) {
        float* dst = ptr_ + static_cast<size_t>(slot) * static_cast<size_t>(n_embd_);
        std::memcpy(dst, src, static_cast<size_t>(n_embd_) * sizeof(float));
        std::atomic_thread_fence(std::memory_order_release);
    }
    return slot;
}

const float* HiddenRingShm::slot_ptr(uint32_t slot_idx) const noexcept {
    if (!ptr_ || slot_idx >= kRingSlots || n_embd_ <= 0) return nullptr;
    return ptr_ + static_cast<size_t>(slot_idx) * static_cast<size_t>(n_embd_);
}

DuplexSession::DuplexSession(DuplexBackend& backend, std::mt19937_64& rng, std::FILE* out)
    : backend_(backend), rng_(rng), out_(out ? out : stdout) {}

DuplexSession::~DuplexSession() { close_quiet(); }

bool DuplexSession::is_duplex_command(const std::string& line) noexcept {
    return match_verb(line, "SOPEN", 5) || match_verb(line, "SFEED", 5) || match_verb(line, "SSNAP", 5) ||
           match_verb(line, "SRESTORE", 8) || match_verb(line, "SGEN", 4) || match_verb(line, "SSLIDE", 6) ||
           match_verb(line, "SCLOSE", 6);
}

bool DuplexSession::handle_command(const std::string& line) {
    if (match_verb(line, "SOPEN", 5)) {
        handle_sopen(line);
        return true;
    }
    if (match_verb(line, "SFEED", 5)) {
        handle_sfeed(line);
        return true;
    }
    if (match_verb(line, "SSNAP", 5)) {
        handle_ssnap(line);
        return true;
    }
    if (match_verb(line, "SRESTORE", 8)) {
        handle_srestore(line);
        return true;
    }
    if (match_verb(line, "SGEN", 4)) {
        handle_sgen(line);
        return true;
    }
    if (match_verb(line, "SSLIDE", 6)) {
        handle_sslide(line);
        return true;
    }
    if (match_verb(line, "SCLOSE", 6)) {
        handle_sclose(line);
        return true;
    }
    return false;
}

void DuplexSession::close_quiet() noexcept {
    const bool was_active = active_;
    slots_.clear();
    ring_shm_.close();
    logits_buf_.clear();
    active_ = false;
    capture_hidden_ = false;
    has_logits_ = false;
    ring_cursor_ = 0;
    backend_.release_fast_snap_slots();
    if (!was_active) return;
    try {
        backend_.set_capture_last_hidden(false);
        backend_.clear_pos3d();
        backend_.set_images(nullptr, 0);
        backend_.reset();
    } catch (...) {
    }
}

void DuplexSession::emit_serr(const std::string& msg) {
    std::fprintf(out_, "SERR %s\n", sanitize_proto_err(msg).c_str());
    std::fflush(out_);
}

int DuplexSession::find_snap_slot(const std::string& tag) const noexcept {
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].pos >= 0 && slots_[i].tag == tag) return static_cast<int>(i);
    }
    return -1;
}

int DuplexSession::find_or_alloc_snap_slot(const std::string& tag) const noexcept {
    const int existing = find_snap_slot(tag);
    if (existing >= 0) return existing;
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].pos < 0) return static_cast<int>(i);
    }
    return -1;
}

bool DuplexSession::save_snapshot_to_slot(int idx, const std::string& tag, int64_t& saved_pos_out, std::string& err) {
    if (idx < 0 || static_cast<size_t>(idx) >= slots_.size()) {
        err = "snap slots full";
        return false;
    }
    SnapSlot& sl = slots_[static_cast<size_t>(idx)];
    const size_t sb = backend_.state_bytes();
    try {
        if (sb > 0 && backend_.save_state_slot_fast(idx, sb)) {
            sl.gdn.clear();
            sl.fast = true;
        } else {
            sl.fast = false;
            sl.gdn.resize(sb);
            if (sb > 0) backend_.save_state(sl.gdn.data());
        }
        sl.pos = backend_.pos();
        sl.tag = tag;
        saved_pos_out = sl.pos;
        return true;
    } catch (const std::exception& e) {
        sl.pos = -1;
        sl.tag.clear();
        sl.fast = false;
        if (backend_.is_fatal_error(e)) throw;
        err = e.what();
        return false;
    }
}

void DuplexSession::handle_sopen(const std::string& line) {
    SopenReq req;
    std::string err;
    if (!parse_sopen(line, req, err)) {
        emit_serr(err);
        return;
    }
    if (active_) close_quiet();
    backend_.release_fast_snap_slots();

    if (std::string derr = backend_.detach_conversations(); !derr.empty()) {
        emit_serr(derr);
        return;
    }
    if (req.hidden && !req.hidden_shm.empty()) {
        if (!ring_shm_.open(req.hidden_shm, backend_.n_embd(), err)) {
            emit_serr(err);
            return;
        }
    }
    try {
        backend_.reset();
        backend_.clear_pos3d();
        backend_.set_images(nullptr, 0);
        backend_.set_capture_last_hidden(req.hidden);
    } catch (const std::exception& e) {
        ring_shm_.close();
        backend_.set_capture_last_hidden(false);
        if (backend_.is_fatal_error(e)) throw;
        emit_serr(e.what());
        return;
    }

    slots_.assign(static_cast<size_t>(req.snap_slots), SnapSlot{});
    active_ = true;
    capture_hidden_ = req.hidden;
    has_logits_ = false;
    ring_cursor_ = 0;

    std::fprintf(out_, "SOPENED pos=0 embd=%d state_bytes=%zu ring=%u max_ctx=%d\n", backend_.n_embd(),
                 backend_.state_bytes(), ring_shm_.slots(), backend_.max_context());
    std::fflush(out_);
}

void DuplexSession::handle_sfeed(const std::string& line) {
    if (!active_) {
        emit_serr("no active duplex session");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    SfeedReq req;
    std::string err;
    if (!parse_sfeed(line, backend_.n_vocab(), req, err)) {
        emit_serr(err);
        return;
    }
    const int64_t base_pos = backend_.pos();
    const int64_t delta_n = static_cast<int64_t>(req.ids.size());
    if (base_pos + delta_n > static_cast<int64_t>(backend_.max_context())) {
        emit_serr("context full");
        return;
    }
    int snap_idx = -1;
    if (!req.snap.empty()) {
        snap_idx = find_or_alloc_snap_slot(req.snap);
        if (snap_idx < 0) {
            emit_serr("snap slots full");
            return;
        }
    }

    DuplexEmbeddings emb;
    if (!req.emb.empty()) {
        if (!backend_.sees()) {
            emit_serr("model does not support multimodal embeddings");
            return;
        }
        err = load_duplex_sve1(req.emb, req.pad, backend_.n_embd(), base_pos, req.ids, emb);
        if (!err.empty()) {
            emit_serr(err);
            return;
        }
    }

    std::vector<Pos3dSpan> delta_spans;
    if (!req.pos3d.empty()) {
        if (!parse_pos3d_spec(req.pos3d, delta_spans, err)) {
            emit_serr(err.empty() ? "bad pos3d" : err);
            return;
        }
        int64_t min_at = base_pos;
        const Pos3dMap& existing = backend_.pos3d_map();
        if (!existing.spans().empty()) {
            const Pos3dSpan& back = existing.spans().back();
            min_at = std::max(min_at, back.at + back.n);
        }
        const int64_t end_pos = base_pos + delta_n;
        for (const Pos3dSpan& sp : delta_spans) {
            if (sp.at < min_at) {
                emit_serr("pos3d span must be monotonic and at or after current pos");
                return;
            }
            if (sp.at + sp.n > end_pos) {
                emit_serr("pos3d span exceeds SFEED delta length");
                return;
            }
            min_at = sp.at + sp.n;
        }
    }

    // Declare ImagesGuard AFTER `emb` so `set_images(nullptr, 0)` always runs BEFORE `emb` frees its buffers.
    struct ImagesGuard {
        DuplexBackend& b;
        bool armed = true;
        ~ImagesGuard() noexcept {
            if (!armed) return;
            try {
                b.set_images(nullptr, 0);
            } catch (...) {
            }
        }
    } img_guard{backend_, true};

    try {
        for (Pos3dSpan& sp : delta_spans) backend_.append_pos3d(std::move(sp));
        if (!emb.spans.empty()) {
            backend_.set_images(emb.spans.data(), static_cast<int>(emb.spans.size()));
        } else {
            backend_.set_images(nullptr, 0);
        }
        const int64_t max_rows = std::max(1, backend_.max_rows());
        for (int64_t off = 0; off < delta_n;) {
            const int64_t rem = delta_n - off;
            const int64_t chunk64 = backend_.whole(backend_.pos(), std::min<int64_t>(rem, max_rows));
            if (chunk64 < 1 || chunk64 > rem) {
                throw std::runtime_error("invalid SFEED eval chunk size from backend whole()");
            }
            const int chunk = static_cast<int>(chunk64);
            const bool last_chunk = (off + chunk64 == delta_n);
            backend_.eval(req.ids.data() + off, chunk, req.want_logits && last_chunk);
            off += chunk64;
        }
        backend_.set_images(nullptr, 0);
        img_guard.armed = false;
        emb.release();
    } catch (const std::exception& e) {
        has_logits_ = false;
        backend_.invalidate_last_hidden();
        try {
            backend_.truncate_pos3d(backend_.pos());
        } catch (...) {
        }
        if (backend_.is_fatal_error(e)) throw;
        emit_serr(e.what());
        return;
    }

    has_logits_ = req.want_logits;
    if (snap_idx >= 0) {
        int64_t saved_pos = -1;
        if (!save_snapshot_to_slot(snap_idx, req.snap, saved_pos, err)) {
            emit_serr(err);
            return;
        }
    }

    std::fprintf(out_, "SFEED_DONE pos=%lld ms=%.2f\n", static_cast<long long>(backend_.pos()), elapsed_ms(t0));
    std::fflush(out_);
}

void DuplexSession::handle_ssnap(const std::string& line) {
    if (!active_) {
        emit_serr("no active duplex session");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    SsnapReq req;
    std::string err;
    if (!parse_ssnap(line, req, err)) {
        emit_serr(err);
        return;
    }
    const int idx = find_or_alloc_snap_slot(req.tag);
    if (idx < 0) {
        emit_serr("snap slots full");
        return;
    }
    int64_t saved_pos = -1;
    if (!save_snapshot_to_slot(idx, req.tag, saved_pos, err)) {
        emit_serr(err);
        return;
    }
    std::fprintf(out_, "SSNAP_DONE tag=%s pos=%lld ms=%.2f\n", req.tag.c_str(), static_cast<long long>(saved_pos),
                 elapsed_ms(t0));
    std::fflush(out_);
}

void DuplexSession::handle_srestore(const std::string& line) {
    if (!active_) {
        emit_serr("no active duplex session");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    SrestoreReq req;
    std::string err;
    if (!parse_srestore(line, req, err)) {
        emit_serr(err);
        return;
    }
    const int idx = find_snap_slot(req.tag);
    if (idx < 0) {
        emit_serr("unknown snap tag");
        return;
    }
    const SnapSlot& sl = slots_[static_cast<size_t>(idx)];
    try {
        if (sl.fast) {
            if (!backend_.load_state_slot_fast(idx, sl.pos)) {
                throw std::runtime_error("fast snapshot restore failed");
            }
        } else {
            const uint8_t* src = sl.gdn.empty() ? nullptr : sl.gdn.data();
            backend_.load_state(src, sl.pos);
        }
        backend_.truncate_pos3d(sl.pos);
        backend_.set_images(nullptr, 0);
        backend_.invalidate_last_hidden();
        has_logits_ = false;
    } catch (const std::exception& e) {
        has_logits_ = false;
        backend_.invalidate_last_hidden();
        if (backend_.is_fatal_error(e)) throw;
        emit_serr(e.what());
        return;
    }
    std::fprintf(out_, "SRESTORE_DONE tag=%s pos=%lld ms=%.2f\n", req.tag.c_str(),
                 static_cast<long long>(backend_.pos()), elapsed_ms(t0));
    std::fflush(out_);
}

void DuplexSession::handle_sgen(const std::string& line) {
    if (!active_) {
        emit_serr("no active duplex session");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    SgenReq req;
    std::string err;
    if (!parse_sgen(line, backend_.n_vocab(), req, err)) {
        emit_serr(err);
        return;
    }
    if (!has_logits_) {
        emit_serr("logits not ready");
        return;
    }
    if (req.has_hidden && req.hidden && (!ring_shm_.mapped() || !backend_.capture_last_hidden())) {
        emit_serr("hidden capture not enabled; pass hidden=1 hidden_shm=... on SOPEN");
        return;
    }
    if (req.has_seed && req.seed != 0) rng_.seed(req.seed);

    const int n_vocab = backend_.n_vocab();
    const bool want_hidden = req.has_hidden ? req.hidden : (capture_hidden_ && ring_shm_.mapped());
    const DuplexSampleParams sp{req.temperature, req.top_p, req.top_k};

    const auto is_stop_tok = [&](int32_t tok) noexcept {
        return std::find(req.stop.begin(), req.stop.end(), tok) != req.stop.end();
    };

    int64_t produced = 0;
    const char* finish = "length";
    try {
        while (produced < req.max_new) {
            if (backend_.is_stopped()) {
                finish = "cancelled";
                break;
            }
            if (backend_.pos() >= static_cast<int64_t>(backend_.max_context())) {
                finish = "length";
                break;
            }
            const float* raw_logits = backend_.logits();
            if (!raw_logits) {
                has_logits_ = false;
                emit_serr("logits unavailable");
                return;
            }
            const float* sample_logits = raw_logits;
            if (!req.ban.empty()) {
                logits_buf_.assign(raw_logits, raw_logits + static_cast<size_t>(n_vocab));
                for (int32_t b : req.ban) {
                    if (b >= 0 && b < n_vocab) logits_buf_[static_cast<size_t>(b)] = -INFINITY;
                }
                sample_logits = logits_buf_.data();
            }
            const int32_t tok = backend_.sample_token(sample_logits, n_vocab, sp, rng_);
            backend_.eval(&tok, 1, /*want_logits=*/true);
            ++produced;

            int32_t slot_out = -1;
            if (want_hidden && backend_.last_hidden_valid() && backend_.last_hidden() != nullptr && ring_shm_.mapped()) {
                slot_out = static_cast<int32_t>(ring_shm_.write_slot(ring_cursor_++, backend_.last_hidden()));
            }
            std::fprintf(out_, "ST %d %d\n", static_cast<int>(tok), static_cast<int>(slot_out));
            std::fflush(out_);

            if (is_stop_tok(tok)) {
                finish = "stop";
                break;
            }
            if (produced >= req.max_new || backend_.pos() >= static_cast<int64_t>(backend_.max_context())) {
                finish = "length";
                break;
            }
            if (backend_.is_stopped()) {
                finish = "cancelled";
                break;
            }
        }
    } catch (const std::exception& e) {
        has_logits_ = false;
        backend_.invalidate_last_hidden();
        if (backend_.is_fatal_error(e)) throw;
        emit_serr(e.what());
        return;
    }

    std::fprintf(out_, "SDONE produced=%lld pos=%lld finish=%s ms=%.2f\n", static_cast<long long>(produced),
                 static_cast<long long>(backend_.pos()), finish, elapsed_ms(t0));
    std::fflush(out_);
}

void DuplexSession::handle_sslide(const std::string& line) {
    if (!active_) {
        emit_serr("no active duplex session");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    SslideReq req;
    std::string err;
    if (!parse_sslide(line, req, err)) {
        emit_serr(err);
        return;
    }
    if (req.keep < 0 || req.drop_end <= req.keep || req.drop_end > backend_.pos()) {
        emit_serr("SSLIDE range out of bounds");
        return;
    }
    bool ok = false;
    try {
        ok = backend_.compact_kv(req.keep, req.drop_end, err);
    } catch (const std::exception& e) {
        if (backend_.is_fatal_error(e)) throw;
        emit_serr(e.what());
        return;
    }
    if (!ok) {
        emit_serr(err.empty() ? "SSLIDE failed" : err);
        return;
    }
    for (auto& sl : slots_) {
        sl.pos = -1;
        sl.tag.clear();
        sl.fast = false;
    }
    backend_.set_images(nullptr, 0);
    backend_.invalidate_last_hidden();
    has_logits_ = false;

    const int64_t dropped = req.drop_end - req.keep;
    std::fprintf(out_, "SSLIDE_DONE pos=%lld dropped=%lld ms=%.2f\n", static_cast<long long>(backend_.pos()),
                 static_cast<long long>(dropped), elapsed_ms(t0));
    std::fflush(out_);
}

void DuplexSession::handle_sclose(const std::string& line) {
    const auto toks = split_ws_tokens(line, 6);
    if (!toks.empty()) {
        emit_serr("unexpected arguments to SCLOSE");
        return;
    }
    close_quiet();
    std::fprintf(out_, "SCLOSED\n");
    std::fflush(out_);
}

}   // namespace strata::poly
