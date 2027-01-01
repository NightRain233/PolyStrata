// terminal/tools/omni/omni_main.cpp - strata-omni: standalone native companion daemon for MiniCPM-o 5.5
// (Audio Whisper encoder + 20L Llama TTS semantic-to-S3 + O5 Token2Wav Conformer/DiT/HiFT).
//
// Usage:
//   strata-omni [--audio <audio-gguf>] [--tts <tts-gguf>] [--projector <proj-gguf>]
//               [--t2w-dir <t2w-gguf-dir>] [--cpu] [--serve]
//
// Line protocol (stdin -> stdout, errors return "ERR <msg>"):
//   Startup:
//     READY audio=<0|1> tts=<0|1> t2w=<0|1> backend=<metal|cuda|cpu> pcm16=1
//   Commands:
//     AUDIO_ENCODE <pcm_f32_path|pcm16:path|wav:path> <n_samples> <out_sve1_path> [reset=0|1] [fixed_floor=0|1]
//       -> AUDIO_OK tokens=<N> kv_len=<kv_len> ms=<elapsed_ms>
//     AUDIO_RESET
//       -> AUDIO_RESET_OK
//     TTS_STEP <n_tok> <hidden_f32_path|-> <hidden_slot_csv_or_offset|-> <tok_ids_csv|-> <max_audio_toks>
//              [temp=<f>] [top_k=<i>] [min_p=<f>] [rep_penalty=<f>] [penalty_last_n=<i>] [seed=<u>] [reset=0|1] [text_eos=0|1]
//       -> TTS_OK count=<k> eos=<0|1> ms=<elapsed_ms> codes=<c0,c1,...>
//     TTS_RESET
//       -> TTS_RESET_OK
//     T2W_STEP <codes_csv|-> <out_pcm16_path> [final=0|1] [flush=0|1] [reset=0|1]
//       -> T2W_OK samples=<N> sr=24000 ms=<total_ms> conf_ms=<c> dit_ms=<d> hift_ms=<h>
//     T2W_RESET
//       -> T2W_RESET_OK
//     QUIT
//       -> BYE
#include "audio_whisper.hpp"
#include "token2wav.hpp"
#include "tts_llama.hpp"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#define OMNI_FSEEK _fseeki64
#define OMNI_FTELL _ftelli64
#else
#define OMNI_FSEEK fseeko
#define OMNI_FTELL ftello
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void reply_line(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

void reply_err(const std::string& msg) {
    std::string clean = msg;
    for (char& c : clean) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    reply_line("ERR " + clean);
}

std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> toks;
    size_t i = 0;
    const size_t n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i;
        if (i >= n) break;
        const size_t start = i;
        while (i < n && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '\n') ++i;
        toks.push_back(line.substr(start, i - start));
    }
    return toks;
}

// Decodes percent-encoded file paths (%XX) so paths containing spaces (e.g. Windows / TMPDIR)
// round-trip safely through the whitespace-delimited wire protocol while keeping plain paths unchanged.
bool percent_decode_path(const std::string& in, std::string& out) {
    out.clear();
    if (in.empty()) return false;
    out.reserve(in.size());
    auto hex = [](unsigned char c) -> int {
        if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<int>(10 + (c - 'a'));
        if (c >= 'A' && c <= 'F') return static_cast<int>(10 + (c - 'A'));
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%') {
            if (i + 2 >= in.size()) return false;
            const int hi = hex(static_cast<unsigned char>(in[i + 1]));
            const int lo = hex(static_cast<unsigned char>(in[i + 2]));
            if (hi < 0 || lo < 0) return false;
            const unsigned char b = static_cast<unsigned char>((hi << 4) | lo);
            if (b == 0) return false;
            out.push_back(static_cast<char>(b));
            i += 2;
        } else {
            out.push_back(in[i]);
        }
    }
    return !out.empty();
}

bool parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_f32_strict(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = static_cast<float>(v);
    return true;
}

bool parse_bool01(const std::string& s, bool& out) {
    if (s == "0") { out = false; return true; }
    if (s == "1") { out = true; return true; }
    return false;
}

bool parse_u64_csv(const std::string& s, std::vector<uint64_t>& out) {
    out.clear();
    if (s.empty()) return false;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string part = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        uint64_t v = 0;
        if (!parse_u64_strict(part, v)) return false;
        out.push_back(v);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

bool parse_i32_csv(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    if (s.empty()) return false;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string part = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        int64_t v = 0;
        if (!parse_i64_strict(part, v) || v < 0 || v > std::numeric_limits<int32_t>::max()) return false;
        out.push_back(static_cast<int32_t>(v));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

bool read_pcm_input(const std::string& spec, int64_t n_samples, std::vector<float>& pcm, std::string& err) {
    pcm.clear();
    if (spec.rfind("wav:", 0) == 0) {
        std::string wpath;
        if (!percent_decode_path(spec.substr(4), wpath)) {
            err = "bad wav: path encoding";
            return false;
        }
        if (!strata_omni::read_wav_16k_mono(wpath, pcm, err)) return false;
        if (n_samples < 0) {
            err = "invalid n_samples";
            return false;
        }
        if (n_samples > 0) {
            if (static_cast<int64_t>(pcm.size()) < n_samples) {
                err = "WAV has fewer samples (" + std::to_string(pcm.size()) +
                      ") than requested (" + std::to_string(n_samples) + ")";
                return false;
            }
            pcm.resize(static_cast<size_t>(n_samples));
        }
        return true;
    }

    if (spec.rfind("pcm16:", 0) == 0) {
        if (n_samples < 1600 || n_samples > (1LL << 28)) {
            err = "invalid n_samples for raw pcm16 PCM (need >= 1600)";
            return false;
        }
        std::string fpath;
        if (!percent_decode_path(spec.substr(6), fpath)) {
            err = "bad pcm16: path encoding";
            return false;
        }
        std::FILE* f = std::fopen(fpath.c_str(), "rb");
        if (!f) {
            err = "cannot open PCM16 file: " + fpath;
            return false;
        }
        const size_t n = static_cast<size_t>(n_samples);
        std::vector<uint8_t> raw(n * 2u);
        const size_t got_bytes = std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        if (got_bytes != raw.size()) {
            err = "short read on PCM16 file " + fpath + " (got " + std::to_string(got_bytes / 2u) +
                  " samples, expected " + std::to_string(n_samples) + ")";
            return false;
        }
        pcm.resize(n);
        constexpr float kScale = 1.0f / 32768.0f;
        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = static_cast<uint16_t>(raw[2u * i]) |
                               static_cast<uint16_t>(static_cast<uint16_t>(raw[2u * i + 1u]) << 8);
            const int16_t s = static_cast<int16_t>(u);
            pcm[i] = static_cast<float>(s) * kScale;
        }
        return true;
    }

    if (n_samples < 1600 || n_samples > (1LL << 28)) {
        err = "invalid n_samples for raw float32 PCM (need >= 1600)";
        return false;
    }
    std::string fpath;
    if (!percent_decode_path(spec, fpath)) {
        err = "bad PCM path encoding";
        return false;
    }
    std::FILE* f = std::fopen(fpath.c_str(), "rb");
    if (!f) {
        err = "cannot open PCM file: " + fpath;
        return false;
    }
    pcm.resize(static_cast<size_t>(n_samples));
    const size_t got = std::fread(pcm.data(), sizeof(float), static_cast<size_t>(n_samples), f);
    std::fclose(f);
    if (got != static_cast<size_t>(n_samples)) {
        err = "short read on PCM file " + fpath + " (got " + std::to_string(got) +
              " floats, expected " + std::to_string(n_samples) + ")";
        return false;
    }
    return true;
}

bool read_hidden_slots(const std::string& path,
                       const std::vector<uint64_t>& slots,
                       int n_tok,
                       int hidden_dim,
                       std::vector<float>& out,
                       std::string& err) {
    out.clear();
    if (n_tok < 1 || hidden_dim < 1) {
        err = "invalid hidden shape";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open hidden file: " + path;
        return false;
    }
    if (OMNI_FSEEK(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        err = "cannot seek hidden file: " + path;
        return false;
    }
    const int64_t fsz = static_cast<int64_t>(OMNI_FTELL(f));
    if (fsz < 0) {
        std::fclose(f);
        err = "cannot determine size of hidden file: " + path;
        return false;
    }

    const uint64_t row_bytes = static_cast<uint64_t>(hidden_dim) * sizeof(float);
    out.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(hidden_dim));

    for (int i = 0; i < n_tok; ++i) {
        const uint64_t slot = (slots.size() == 1) ? (slots[0] + static_cast<uint64_t>(i))
                                                  : slots[static_cast<size_t>(i)];
        if (slot > (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / row_bytes)) {
            std::fclose(f);
            err = "hidden slot offset overflow";
            return false;
        }
        const uint64_t off = slot * row_bytes;
        if (off > static_cast<uint64_t>(fsz) || row_bytes > static_cast<uint64_t>(fsz) - off) {
            std::fclose(f);
            err = "hidden slot " + std::to_string(slot) + " lies past end of " + path;
            return false;
        }
        if (OMNI_FSEEK(f, static_cast<long long>(off), SEEK_SET) != 0) {
            std::fclose(f);
            err = "seek failed on hidden file: " + path;
            return false;
        }
        float* dst = out.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden_dim);
        if (std::fread(dst, sizeof(float), static_cast<size_t>(hidden_dim), f) !=
            static_cast<size_t>(hidden_dim)) {
            std::fclose(f);
            err = "short read on hidden file: " + path;
            return false;
        }
    }
    std::fclose(f);
    return true;
}

void print_usage() {
    std::fprintf(stderr,
                 "usage: strata-omni [--audio <audio-gguf>] [--tts <tts-gguf>] "
                 "[--projector <proj-gguf>] [--t2w-dir <t2w-gguf-dir>] [--cpu] [--serve]\n");
}

bool is_cuda_oom_err(const std::string& e) {
    std::string lower;
    lower.reserve(e.size());
    for (char c : e) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return lower.find("out of memory") != std::string::npos ||
           lower.find("memory allocation") != std::string::npos ||
           lower.find("cudaerrormemoryallocation") != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
    std::string audio_path;
    std::string tts_path;
    std::string proj_path;
    std::string t2w_dir;
    bool force_cpu = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* opt) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s requires a value\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--audio") audio_path = next("--audio");
        else if (a == "--tts") tts_path = next("--tts");
        else if (a == "--projector") proj_path = next("--projector");
        else if (a == "--t2w-dir") t2w_dir = next("--t2w-dir");
        else if (a == "--cpu") force_cpu = true;
        else if (a == "--serve") { /* default daemon loop */ }
        else if (a == "--version") {
            std::printf("strata-omni\n");
            return 0;
        } else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            print_usage();
            return 2;
        }
    }

    const bool use_metal = !force_cpu && strata_omni::AudioWhisper::metal_available();
    const bool use_cuda = !force_cpu && !use_metal && strata_omni::AudioWhisper::cuda_available();
    strata_omni::AudioWhisper audio;
    strata_omni::TtsLlama tts;
    strata_omni::Token2Wav t2w;
    std::string err;

    if (!audio_path.empty()) {
        bool ok = use_cuda ? audio.load_cuda(audio_path, err)
                           : audio.load(audio_path, use_metal, err);
        if (!ok && use_cuda && is_cuda_oom_err(err)) {
            std::fprintf(stderr,
                         "strata-omni: CUDA out of memory loading audio (%s); falling back to CPU\n",
                         err.c_str());
            std::fflush(stderr);
            err.clear();
            ok = audio.load(audio_path, /*use_metal=*/false, err);
        }
        if (!ok) {
            reply_err("audio load failed: " + err);
            return 1;
        }
    }
    if (!tts_path.empty()) {
        bool ok = use_cuda ? tts.load_cuda(tts_path, proj_path, err)
                           : tts.load(tts_path, proj_path, use_metal, err);
        if (!ok && use_cuda && is_cuda_oom_err(err)) {
            std::fprintf(stderr,
                         "strata-omni: CUDA out of memory loading tts (%s); falling back to CPU\n",
                         err.c_str());
            std::fflush(stderr);
            err.clear();
            ok = tts.load(tts_path, proj_path, /*use_metal=*/false, err);
        }
        if (!ok) {
            reply_err("tts load failed: " + err);
            return 1;
        }
    }
    if (!t2w_dir.empty()) {
        if (use_cuda) {
            std::fprintf(stderr, "strata-omni: full CUDA pipeline (AudioWhisper + TtsLlama + Token2Wav Conformer/DiT/HiFT)\n");
            std::fflush(stderr);
        }
        bool ok = use_cuda ? t2w.load_cuda(t2w_dir, err)
                           : t2w.load(t2w_dir, use_metal, err);
        if (!ok && use_cuda && is_cuda_oom_err(err)) {
            std::fprintf(stderr,
                         "strata-omni: CUDA out of memory loading t2w (%s); falling back to CPU\n",
                         err.c_str());
            std::fflush(stderr);
            err.clear();
            ok = t2w.load(t2w_dir, /*use_metal=*/false, err);
        }
        if (!ok) {
            reply_err("t2w load failed: " + err);
            return 1;
        }
    }

    {
        char ready[160];
        const bool using_cuda_rt = audio.using_cuda() || tts.using_cuda() || t2w.using_cuda();
        const char* backend = use_metal ? "metal" : (using_cuda_rt ? "cuda" : "cpu");
        std::snprintf(ready, sizeof(ready), "READY audio=%d tts=%d t2w=%d backend=%s pcm16=1",
                      audio.is_loaded() ? 1 : 0,
                      tts.is_loaded() ? 1 : 0,
                      t2w.is_loaded() ? 1 : 0,
                      backend);
        reply_line(ready);
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        const auto toks = split_ws(line);
        if (toks.empty()) continue;

        const std::string& cmd = toks[0];
        if (cmd == "QUIT") {
            reply_line("BYE");
            return 0;
        }

        if (cmd == "AUDIO_RESET") {
            if (!audio.is_loaded()) {
                reply_err("audio encoder not loaded");
                continue;
            }
            audio.reset();
            reply_line("AUDIO_RESET_OK");
            continue;
        }

        if (cmd == "AUDIO_ENCODE") {
            if (!audio.is_loaded()) {
                reply_err("audio encoder not loaded");
                continue;
            }
            if (toks.size() < 4) {
                reply_err("usage: AUDIO_ENCODE <pcm_f32_path|pcm16:path|wav:path> <n_samples> <out_sve1_path> [reset=0|1]");
                continue;
            }
            int64_t n_samples = 0;
            if (!parse_i64_strict(toks[2], n_samples)) {
                reply_err("bad n_samples: " + toks[2]);
                continue;
            }
            bool do_reset = false;
            strata_omni::MelOptions mel_opts;
            bool opt_ok = true;
            for (size_t i = 4; i < toks.size(); ++i) {
                const size_t eq = toks[i].find('=');
                if (eq == std::string::npos) {
                    reply_err("bad AUDIO_ENCODE option: " + toks[i]);
                    opt_ok = false;
                    break;
                }
                const std::string k = toks[i].substr(0, eq);
                const std::string v = toks[i].substr(eq + 1);
                if (k == "reset") {
                    if (!parse_bool01(v, do_reset)) {
                        reply_err("bad reset value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "fixed_floor") {
                    if (!parse_bool01(v, mel_opts.fixed_floor)) {
                        reply_err("bad fixed_floor value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else {
                    reply_err("unknown AUDIO_ENCODE option: " + k);
                    opt_ok = false;
                    break;
                }
            }
            if (!opt_ok) continue;

            std::string out_sve_path;
            if (!percent_decode_path(toks[3], out_sve_path)) {
                reply_err("bad out_sve1_path encoding");
                continue;
            }
            const auto t0 = Clock::now();
            std::vector<float> pcm;
            if (!read_pcm_input(toks[1], n_samples, pcm, err)) {
                reply_err(err);
                continue;
            }
            if (do_reset) audio.reset();

            std::vector<float> embd;
            int n_audio_toks = 0;
            if (!audio.encode(pcm.data(), static_cast<int>(pcm.size()), embd, n_audio_toks, err, mel_opts)) {
                reply_err(err);
                continue;
            }
            if (!strata_omni::write_sve1_file(out_sve_path, n_audio_toks, n_audio_toks, 1,
                                              audio.config().out_dim, embd.data(), err)) {
                reply_err(err);
                continue;
            }
            char resp[160];
            std::snprintf(resp, sizeof(resp), "AUDIO_OK tokens=%d kv_len=%d ms=%.2f",
                          n_audio_toks, audio.kv_len(), elapsed_ms(t0));
            reply_line(resp);
            continue;
        }

        if (cmd == "TTS_RESET") {
            if (!tts.is_loaded()) {
                reply_err("tts model not loaded");
                continue;
            }
            tts.reset();
            reply_line("TTS_RESET_OK");
            continue;
        }

        if (cmd == "TTS_STEP") {
            if (!tts.is_loaded()) {
                reply_err("tts model not loaded");
                continue;
            }
            if (toks.size() < 6) {
                reply_err("usage: TTS_STEP <n_tok> <hidden_f32_path> <slots> <tok_ids> <max_audio_toks> [opts]");
                continue;
            }
            int64_t n_tok_64 = 0;
            int64_t max_audio_64 = 0;
            if (!parse_i64_strict(toks[1], n_tok_64) || n_tok_64 < 0 || n_tok_64 >= tts.config().n_ctx) {
                reply_err("bad n_tok: " + toks[1]);
                continue;
            }
            if (!parse_i64_strict(toks[5], max_audio_64) || max_audio_64 < 1 || max_audio_64 > tts.config().n_ctx) {
                reply_err("bad max_audio_toks: " + toks[5]);
                continue;
            }
            const int n_tok = static_cast<int>(n_tok_64);
            const int max_audio_toks = static_cast<int>(max_audio_64);

            std::vector<uint64_t> slots;
            std::vector<int32_t> tok_ids;
            if (n_tok > 0) {
                if (!parse_u64_csv(toks[3], slots) ||
                    (slots.size() != 1 && slots.size() != static_cast<size_t>(n_tok))) {
                    reply_err("bad hidden_slot_csv_or_offset: " + toks[3]);
                    continue;
                }
                if (!parse_i32_csv(toks[4], tok_ids) || tok_ids.size() != static_cast<size_t>(n_tok)) {
                    reply_err("bad tok_ids_csv: " + toks[4]);
                    continue;
                }
            }

            strata_omni::TtsSampleParams sp;
            bool do_reset = false;
            bool append_text_eos = false;
            bool opt_ok = true;
            for (size_t i = 6; i < toks.size(); ++i) {
                const size_t eq = toks[i].find('=');
                if (eq == std::string::npos) {
                    reply_err("bad TTS_STEP option: " + toks[i]);
                    opt_ok = false;
                    break;
                }
                const std::string k = toks[i].substr(0, eq);
                const std::string v = toks[i].substr(eq + 1);
                if (k == "temp") {
                    if (!parse_f32_strict(v, sp.temp) || sp.temp < 0.0f) {
                        reply_err("bad temp: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "top_k") {
                    int64_t tk = 0;
                    if (!parse_i64_strict(v, tk) || tk < 0 || tk > 1000000) {
                        reply_err("bad top_k: " + v);
                        opt_ok = false;
                        break;
                    }
                    sp.top_k = static_cast<int>(tk);
                } else if (k == "min_p") {
                    if (!parse_f32_strict(v, sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
                        reply_err("bad min_p: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "rep_penalty") {
                    if (!parse_f32_strict(v, sp.rep_penalty) || sp.rep_penalty <= 0.0f) {
                        reply_err("bad rep_penalty: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "penalty_last_n") {
                    int64_t pn = 0;
                    if (!parse_i64_strict(v, pn) || pn < 0 || pn > 100000) {
                        reply_err("bad penalty_last_n: " + v);
                        opt_ok = false;
                        break;
                    }
                    sp.penalty_last_n = static_cast<int>(pn);
                } else if (k == "seed") {
                    if (!parse_u64_strict(v, sp.seed)) {
                        reply_err("bad seed: " + v);
                        opt_ok = false;
                        break;
                    }
                    sp.has_seed = true;
                } else if (k == "reset") {
                    if (!parse_bool01(v, do_reset)) {
                        reply_err("bad reset value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "text_eos") {
                    if (!parse_bool01(v, append_text_eos)) {
                        reply_err("bad text_eos value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else {
                    reply_err("unknown TTS_STEP option: " + k);
                    opt_ok = false;
                    break;
                }
            }
            if (!opt_ok) continue;
            if (n_tok == 0 && !append_text_eos) {
                reply_err("bad n_tok: " + toks[1]);
                continue;
            }

            const auto t0 = Clock::now();
            std::vector<float> hidden;
            if (n_tok > 0) {
                std::string hidden_path;
                if (!percent_decode_path(toks[2], hidden_path)) {
                    reply_err("bad hidden_f32_path encoding");
                    continue;
                }
                if (!read_hidden_slots(hidden_path, slots, n_tok, tts.config().llm_hidden_dim, hidden, err)) {
                    reply_err(err);
                    continue;
                }
            }
            if (do_reset) tts.reset();

            strata_omni::TtsStepResult res;
            if (!tts.step(n_tok > 0 ? tok_ids.data() : nullptr,
                          n_tok > 0 ? hidden.data() : nullptr,
                          n_tok, max_audio_toks, sp, res, err,
                          /*record_logits=*/false, append_text_eos)) {
                reply_err(err);
                continue;
            }

            std::string codes_str;
            codes_str.reserve(res.codes.size() * 6);
            for (size_t i = 0; i < res.codes.size(); ++i) {
                if (i > 0) codes_str.push_back(',');
                codes_str += std::to_string(res.codes[i]);
            }
            char hdr[160];
            std::snprintf(hdr, sizeof(hdr), "TTS_OK count=%zu eos=%d ms=%.2f codes=",
                          res.codes.size(), res.hit_eos ? 1 : 0, elapsed_ms(t0));
            reply_line(std::string(hdr) + codes_str);
            continue;
        }

        if (cmd == "T2W_RESET") {
            if (!t2w.is_loaded()) {
                reply_err("t2w not loaded");
                continue;
            }
            t2w.reset();
            reply_line("T2W_RESET_OK");
            continue;
        }

        if (cmd == "T2W_STEP") {
            if (!t2w.is_loaded()) {
                reply_err("t2w not loaded");
                continue;
            }
            if (toks.size() < 3) {
                reply_err("usage: T2W_STEP <codes_csv|-> <out_pcm16_path> [final=0|1] [flush=0|1] [reset=0|1]");
                continue;
            }
            std::vector<int32_t> codes;
            if (toks[1] != "-") {
                if (!parse_i32_csv(toks[1], codes)) {
                    reply_err("bad T2W_STEP codes_csv: " + toks[1]);
                    continue;
                }
            }
            std::string out_pcm_path;
            if (!percent_decode_path(toks[2], out_pcm_path)) {
                reply_err("bad out_pcm16_path encoding");
                continue;
            }
            bool is_final = false;
            bool do_flush = true;
            bool do_reset = false;
            bool opt_ok = true;
            for (size_t i = 3; i < toks.size(); ++i) {
                const size_t eq = toks[i].find('=');
                if (eq == std::string::npos) {
                    reply_err("bad T2W_STEP option: " + toks[i]);
                    opt_ok = false;
                    break;
                }
                const std::string k = toks[i].substr(0, eq);
                const std::string v = toks[i].substr(eq + 1);
                if (k == "final") {
                    if (!parse_bool01(v, is_final)) {
                        reply_err("bad final value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "flush") {
                    if (!parse_bool01(v, do_flush)) {
                        reply_err("bad flush value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else if (k == "reset") {
                    if (!parse_bool01(v, do_reset)) {
                        reply_err("bad reset value: " + v);
                        opt_ok = false;
                        break;
                    }
                } else {
                    reply_err("unknown T2W_STEP option: " + k);
                    opt_ok = false;
                    break;
                }
            }
            if (!opt_ok) continue;

            const auto t0 = Clock::now();
            if (do_reset) t2w.reset();

            std::vector<float> pcm_f32;
            strata_omni::Token2Wav::StepStats stats;
            if (!t2w.feed_unit(codes.empty() ? nullptr : codes.data(),
                               static_cast<int>(codes.size()),
                               do_flush, is_final, pcm_f32, err, &stats)) {
                reply_err(err);
                continue;
            }
            if (!strata_omni::write_pcm16_file(out_pcm_path, pcm_f32, err)) {
                reply_err(err);
                continue;
            }
            char resp[256];
            std::snprintf(resp, sizeof(resp),
                          "T2W_OK samples=%zu sr=%d ms=%.2f conf_ms=%.2f dit_ms=%.2f hift_ms=%.2f",
                          pcm_f32.size(), t2w.sample_rate(), elapsed_ms(t0),
                          stats.conformer_ms, stats.dit_ms, stats.hift_ms);
            reply_line(resp);
            continue;
        }

        reply_err("unknown command: " + cmd);
    }
    return 0;
}
