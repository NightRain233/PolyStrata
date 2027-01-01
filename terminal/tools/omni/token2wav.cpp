// terminal/tools/omni/token2wav.cpp - MiniCPM-o 5.5 O5 streaming Token2Wav pipeline implementation.
#include "token2wav.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata_omni {

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kWindowMaxTokens = 28;
constexpr size_t kWindowConsumeMax = 25;
constexpr size_t kLookaheadTokens = 3;
constexpr size_t kForceFlushMinTokens = 10;
constexpr size_t kFirstChunkLeadZeros = 3840;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), -1, &w[0], n) <= 0) return {};
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr) <= 0) return {};
    return s;
}
#endif

std::FILE* open_file_wb(const std::string& path) {
#if defined(_WIN32)
    const std::wstring wp = utf8_to_wide(path);
    if (!wp.empty()) {
        if (std::FILE* f = _wfopen(wp.c_str(), L"wb")) return f;
    }
#endif
    return std::fopen(path.c_str(), "wb");
}

void f32_to_pcm16(const std::vector<float>& pcm_f32, std::vector<int16_t>& out) {
    out.resize(pcm_f32.size());
    for (size_t i = 0; i < pcm_f32.size(); ++i) {
        float x = pcm_f32[i];
        if (!std::isfinite(x)) x = 0.0f;
        x = std::max(-1.0f, std::min(1.0f, x));
        const float y = x * 32767.0f;
        if (y >= 32767.0f) {
            out[i] = static_cast<int16_t>(32767);
        } else if (y <= -32768.0f) {
            out[i] = static_cast<int16_t>(-32768);
        } else {
            out[i] = static_cast<int16_t>(std::lrintf(y));
        }
    }
}

}  // namespace

bool write_pcm16_file(const std::string& path,
                      const std::vector<float>& pcm_f32,
                      std::string& err) {
    err.clear();
    std::FILE* f = open_file_wb(path);
    if (!f) {
        err = "cannot open output PCM16 file: " + path;
        return false;
    }
    std::vector<int16_t> pcm16;
    f32_to_pcm16(pcm_f32, pcm16);
    bool ok = true;
    if (!pcm16.empty()) {
        ok = (std::fwrite(pcm16.data(), sizeof(int16_t), pcm16.size(), f) == pcm16.size());
    }
    const int rc = std::fclose(f);
    if (!ok || rc != 0) {
        err = "short write to PCM16 file: " + path;
        return false;
    }
    return true;
}

bool write_wav_24k_mono_i16(const std::string& path,
                            const std::vector<float>& pcm_f32,
                            std::string& err) {
    err.clear();
    if (pcm_f32.size() > (static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 36u) / 2u) {
        err = "WAV payload exceeds 4 GiB RIFF limit";
        return false;
    }
    std::vector<int16_t> pcm16;
    f32_to_pcm16(pcm_f32, pcm16);

    const uint32_t data_bytes = static_cast<uint32_t>(pcm16.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    const uint32_t fmt_size = 16u;
    const uint16_t audio_fmt = 1u;
    const uint16_t channels = 1u;
    const uint32_t sample_rate = static_cast<uint32_t>(Token2Wav::kSampleRate);
    const uint16_t bits_per_sample = 16u;
    const uint16_t block_align = channels * (bits_per_sample / 8u);
    const uint32_t byte_rate = sample_rate * block_align;

    std::FILE* f = open_file_wb(path);
    if (!f) {
        err = "cannot open output WAV file: " + path;
        return false;
    }
    auto w = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    bool ok = w("RIFF", 4) && w(&riff_size, 4) && w("WAVE", 4) &&
              w("fmt ", 4) && w(&fmt_size, 4) && w(&audio_fmt, 2) &&
              w(&channels, 2) && w(&sample_rate, 4) && w(&byte_rate, 4) &&
              w(&block_align, 2) && w(&bits_per_sample, 2) &&
              w("data", 4) && w(&data_bytes, 4);
    if (ok && !pcm16.empty()) {
        ok = (std::fwrite(pcm16.data(), sizeof(int16_t), pcm16.size(), f) == pcm16.size());
    }
    const int rc = std::fclose(f);
    if (!ok || rc != 0) {
        err = "short write to WAV file: " + path;
        return false;
    }
    return true;
}

namespace {

bool load_token2wav_impl(const std::string& t2w_dir,
                         bool use_metal,
                         bool use_cuda,
                         T2wConformer& conformer,
                         T2wDit& dit,
                         T2wHift& hift,
                         std::string& err) {
    if (t2w_dir.empty()) {
        err = "Token2Wav: empty t2w_dir";
        return false;
    }
#if defined(_WIN32)
    const std::wstring wdir = utf8_to_wide(t2w_dir);
    const std::filesystem::path dir = wdir.empty() ? std::filesystem::path(t2w_dir)
                                                   : std::filesystem::path(wdir);
    auto join_utf8 = [&](const char* leaf) -> std::string {
        const std::filesystem::path p = dir / leaf;
        const std::string u8 = wide_to_utf8(p.wstring());
        return u8.empty() ? p.string() : u8;
    };
#else
    const std::filesystem::path dir(t2w_dir);
    auto join_utf8 = [&](const char* leaf) -> std::string {
        return (dir / leaf).string();
    };
#endif
    const std::string enc_path   = join_utf8("encoder.gguf");
    const std::string extra_path = join_utf8("flow_extra.gguf");
    const std::string cache_path = join_utf8("prompt_cache.gguf");
    const std::string dit_path   = join_utf8("flow_matching.gguf");
    const std::string hift_path  = join_utf8("causal_hift.gguf");

    const bool conf_ok = use_cuda ? conformer.load_cuda(enc_path, extra_path, cache_path, err)
                                  : conformer.load(enc_path, extra_path, cache_path, err);
    if (!conf_ok) {
        return false;
    }
    const bool dit_ok = use_cuda ? dit.load_cuda(dit_path, err)
                                 : dit.load(dit_path, use_metal, err);
    if (!dit_ok) {
        return false;
    }
    const T2wPromptCacheInfo& info = conformer.prompt_info();
    if (!dit.init_prompt_cache(info.est_cnn_cache.data(), info.est_cnn_cache.size(),
                               info.est_att_cache.data(), info.est_att_cache.size(),
                               info.prompt_frames, info.n_timesteps, err)) {
        return false;
    }
    conformer.release_estimator_caches();
    const bool hift_ok = use_cuda ? hift.load_cuda(hift_path, err)
                                  : hift.load(hift_path, use_metal, err);
    return hift_ok;
}

}  // namespace

bool Token2Wav::load(const std::string& t2w_dir, bool use_metal, std::string& err) {
    err.clear();
    loaded_ = false;
    pending_.clear();
    first_chunk_ = true;
    if (!load_token2wav_impl(t2w_dir, use_metal, /*use_cuda=*/false,
                             conformer_, dit_, hift_, err)) {
        conformer_.unload();
        dit_.unload();
        hift_.unload();
        return false;
    }
    loaded_ = true;
    return true;
}

bool Token2Wav::load_cuda(const std::string& t2w_dir, std::string& err) {
    err.clear();
    loaded_ = false;
    pending_.clear();
    first_chunk_ = true;
    if (!load_token2wav_impl(t2w_dir, /*use_metal=*/false, /*use_cuda=*/true,
                             conformer_, dit_, hift_, err)) {
        conformer_.unload();
        dit_.unload();
        hift_.unload();
        return false;
    }
    loaded_ = true;
    return true;
}

void Token2Wav::reset(uint32_t seed) {
    pending_.clear();
    first_chunk_ = true;
    if (!loaded_) return;
    conformer_.reset_to_prompt();
    dit_.reset_to_prompt(seed);
    hift_.reset(seed);
}

bool Token2Wav::run_window(const int32_t* tokens,
                           int n_tokens,
                           bool is_final,
                           float temperature,
                           std::vector<float>& pcm_out,
                           StepStats* stats,
                           std::string& err) {
    std::vector<float> mu_tc;
    std::vector<float> mel_ct;
    int mel_frames = 0;

    if (n_tokens > 0) {
        const auto t_c0 = Clock::now();
        if (!conformer_.encode_chunk(tokens, n_tokens, is_final, mu_tc, mel_frames, err)) {
            return false;
        }
        if (stats) stats->conformer_ms += elapsed_ms(t_c0);

        if (mel_frames > 0) {
            const auto t_d0 = Clock::now();
            if (!dit_.run_chunk(mu_tc.data(), mel_frames,
                                conformer_.prompt_info().spk_proj.data(),
                                temperature, mel_ct, err)) {
                return false;
            }
            if (stats) {
                stats->dit_ms += elapsed_ms(t_d0);
                stats->mel_frames += mel_frames;
            }
        }
    }

    std::vector<float> chunk_pcm;
    const auto t_h0 = Clock::now();
    if (!hift_.stream(mel_frames > 0 ? mel_ct.data() : nullptr, mel_frames, is_final, chunk_pcm, err)) {
        return false;
    }
    if (stats) stats->hift_ms += elapsed_ms(t_h0);

    if (first_chunk_ && !chunk_pcm.empty()) {
        first_chunk_ = false;
        if (!is_final) {
            chunk_pcm.insert(chunk_pcm.begin(), kFirstChunkLeadZeros, 0.0f);
        }
    }
    if (!chunk_pcm.empty()) {
        pcm_out.insert(pcm_out.end(), chunk_pcm.begin(), chunk_pcm.end());
        if (stats) stats->pcm_samples += static_cast<int>(chunk_pcm.size());
    }
    return true;
}

bool Token2Wav::feed_unit(const int32_t* tokens,
                          int n_tokens,
                          bool force_flush,
                          bool final,
                          std::vector<float>& pcm_out,
                          std::string& err,
                          StepStats* stats,
                          float temperature) {
    err.clear();
    pcm_out.clear();
    if (stats) *stats = StepStats{};

    if (!std::isfinite(temperature) || temperature < 0.0f) {
        err = "token2wav: invalid temperature";
        return false;
    }
    if (!loaded_) {
        err = "Token2Wav: model not loaded";
        return false;
    }
    if (n_tokens < 0 || (n_tokens > 0 && !tokens)) {
        err = "Token2Wav: invalid token buffer";
        return false;
    }
    if (hift_.finalized() && (n_tokens > 0 || !final)) {
        err = "Token2Wav: stream already finalized; call reset() first";
        return false;
    }
    if (hift_.finalized() && n_tokens == 0 && final) {
        return true;
    }

    const int vocab = conformer_.vocab_size();
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab) {
            err = "Token2Wav: S3 token out of range: " + std::to_string(tokens[i]) +
                  " (vocab=" + std::to_string(vocab) + ")";
            return false;
        }
    }
    if (n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    const size_t minimum = force_flush ? kForceFlushMinTokens : kWindowMaxTokens;
    while (pending_.size() >= minimum) {
        const size_t count = std::min<size_t>(kWindowMaxTokens, pending_.size());
        if (!run_window(pending_.data(), static_cast<int>(count), /*is_final=*/false,
                        temperature, pcm_out, stats, err)) {
            return false;
        }
        const size_t consumed = std::min<size_t>(kWindowConsumeMax, count - kLookaheadTokens);
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(consumed));
    }

    if (final) {
        // After the streaming loop above, pending_.size() < minimum <= 28, so one final window
        // handles both remaining tokens and the final HiFT lookahead flush (even when pending_ is empty).
        if (!run_window(pending_.empty() ? nullptr : pending_.data(),
                        static_cast<int>(pending_.size()), /*is_final=*/true,
                        temperature, pcm_out, stats, err)) {
            return false;
        }
        pending_.clear();
    }
    return true;
}

}  // namespace strata_omni
