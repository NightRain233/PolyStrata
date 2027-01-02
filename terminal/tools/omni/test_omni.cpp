// terminal/tools/omni/test_omni.cpp - L1 unit tests and real-model CPU vs Metal parity suite for strata-omni.
//
// Usage:
//   test_omni                                                   # synthetic unit tests only (no GGUF needed)
//   test_omni --audio <audio.gguf> [--wav <16k.wav>] \
//             --tts <tts.gguf> [--projector <proj.gguf>]        # synthetic + real-model CPU vs Metal parity
#include "audio_whisper.hpp"
#include "t2w_conformer.hpp"
#include "t2w_dit.hpp"
#include "t2w_hift.hpp"
#include "token2wav.hpp"
#include "tts_llama.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define OMNI_GETPID _getpid
#else
#include <unistd.h>
#define OMNI_GETPID getpid
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

std::vector<float> make_test_mel_filters(int n_mel, int n_fft) {
    std::vector<float> f(static_cast<size_t>(n_mel) * n_fft, 0.0f);
    auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
    const double sr = 16000.0;
    const double m0 = hz_to_mel(0.0), m1 = hz_to_mel(sr * 0.5);
    std::vector<double> pts(static_cast<size_t>(n_mel) + 2);
    for (int i = 0; i < n_mel + 2; ++i) pts[static_cast<size_t>(i)] = mel_to_hz(m0 + (m1 - m0) * i / (n_mel + 1));
    for (int m = 0; m < n_mel; ++m) {
        const double fl = pts[static_cast<size_t>(m)];
        const double fc = pts[static_cast<size_t>(m) + 1];
        const double fr = pts[static_cast<size_t>(m) + 2];
        for (int k = 0; k < n_fft; ++k) {
            const double fk = (sr * 0.5) * k / (n_fft - 1);
            double w = 0.0;
            if (fk >= fl && fk <= fc && fc > fl) w = (fk - fl) / (fc - fl);
            else if (fk > fc && fk <= fr && fr > fc) w = (fr - fk) / (fr - fc);
            f[static_cast<size_t>(m) * n_fft + k] = static_cast<float>(w);
        }
    }
    return f;
}

std::vector<float> make_speech_like_pcm(int n_samples) {
    std::vector<float> pcm(static_cast<size_t>(n_samples));
    constexpr double kTwoPi = 6.28318530717958647692;
    for (int i = 0; i < n_samples; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        const double env = 0.5 + 0.5 * std::sin(kTwoPi * 3.0 * t);
        const double sig = 0.35 * std::sin(kTwoPi * 220.0 * t) +
                           0.25 * std::sin(kTwoPi * 440.0 * t + 0.3) +
                           0.18 * std::sin(kTwoPi * 880.0 * t + 0.7) +
                           0.10 * std::sin(kTwoPi * 1760.0 * t + 1.1);
        pcm[static_cast<size_t>(i)] = static_cast<float>(env * sig);
    }
    return pcm;
}

bool test_mel_stft() {
    const int n_mel = 80, n_fft = 201;
    const auto filters = make_test_mel_filters(n_mel, n_fft);
    constexpr double kTwoPi = 6.28318530717958647692;

    // 1. 440 Hz sine wave (1.0s = 16000 samples)
    std::vector<float> sine(16000);
    for (int i = 0; i < 16000; ++i) {
        sine[static_cast<size_t>(i)] = static_cast<float>(0.5 * std::sin(kTwoPi * 440.0 * i / 16000.0));
    }
    std::vector<float> mel;
    int n_frames = 0;
    std::string err;
    CHECK(strata_omni::compute_log_mel_spectrogram(sine.data(), 16000, filters.data(), n_mel, n_fft,
                                                   {}, mel, n_frames, err),
          ("mel failed: " + err).c_str());
    CHECK(n_frames == 100, "expected 100 mel frames for 1.0s audio");
    CHECK(mel.size() == 100u * 80u, "expected mel size 8000");

    float mn = mel[0], mx = mel[0];
    for (float v : mel) {
        CHECK(std::isfinite(v), "mel contains NaN/Inf");
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    CHECK((mx - mn) <= 2.0f + 1e-4f, "Whisper dynamic range clamping must keep max-min <= 2.0");

    // Verify energy peak of 440 Hz sine sits in the lower-mid mel band (bins 10..22)
    int best_bin = 0;
    float best_val = -1e9f;
    for (int m = 0; m < n_mel; ++m) {
        const float v = mel[static_cast<size_t>(50) * n_mel + m];
        if (v > best_val) { best_val = v; best_bin = m; }
    }
    CHECK(best_bin >= 10 && best_bin <= 22, "440 Hz sine peak mel bin out of expected range [10..22]");

    // 2. Fixed-floor streaming option
    strata_omni::MelOptions fopts;
    fopts.fixed_floor = true;
    fopts.floor_val = -6.0f;
    std::vector<float> mel_ff;
    int nf_ff = 0;
    CHECK(strata_omni::compute_log_mel_spectrogram(sine.data(), 16000, filters.data(), n_mel, n_fft,
                                                   fopts, mel_ff, nf_ff, err),
          "fixed_floor mel failed");
    const float expected_min = (-6.0f + 4.0f) * 0.25f;
    for (float v : mel_ff) {
        CHECK(v >= expected_min - 1e-5f, "fixed_floor mel value below floor");
    }

    // 3. Silence must produce exact -1.5f with no NaN
    std::vector<float> silence(16000, 0.0f);
    CHECK(strata_omni::compute_log_mel_spectrogram(silence.data(), 16000, filters.data(), n_mel, n_fft,
                                                   {}, mel, n_frames, err),
          "silence mel failed");
    for (float v : mel) {
        CHECK(std::fabs(v - (-1.5f)) < 1e-5f, "silence mel expected -1.5f");
    }

    // 4. Short audio (< 1600 samples) must be rejected cleanly
    CHECK(!strata_omni::compute_log_mel_spectrogram(silence.data(), 800, filters.data(), n_mel, n_fft,
                                                    {}, mel, n_frames, err),
          "short audio should fail cleanly");

    std::printf("[PASS] test_mel_stft (100x80, peak_bin=%d, range=[%.3f, %.3f])\n", best_bin, mn, mx);
    return true;
}

bool test_sve1_and_wav_roundtrip() {
    const std::string pid = std::to_string(OMNI_GETPID());
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string sve_path = (tmp_dir / ("strata_omni_test_" + pid + ".sve1")).string();
    const std::string wav_path = (tmp_dir / ("strata_omni_test_" + pid + ".wav")).string();

    const int n_tok = 10, n_embd = 2048;
    std::vector<float> data(static_cast<size_t>(n_tok) * n_embd);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 97) - 48) * 0.03125f;
    }

    std::string err;
    CHECK(strata_omni::write_sve1_file(sve_path, n_tok, n_tok, 1, n_embd, data.data(), err),
          ("write_sve1_file failed: " + err).c_str());

    std::FILE* f = std::fopen(sve_path.c_str(), "rb");
    CHECK(f != nullptr, "cannot reopen written SVE1 file");
    std::fseek(f, 0, SEEK_END);
    const long fsz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    const long expected_sz = static_cast<long>(20 + data.size() * sizeof(float));
    CHECK(fsz == expected_sz, "SVE1 file size mismatch");

    char magic[4] = {};
    int32_t hdr[5] = {};
    CHECK(std::fread(hdr, sizeof(int32_t), 5, f) == 5, "short read SVE1 header");
    std::memcpy(magic, &hdr[0], 4);
    CHECK(std::memcmp(magic, "SVE1", 4) == 0 && hdr[0] == 0x31455653, "SVE1 magic bytes mismatch");
    CHECK(hdr[1] == n_tok && hdr[2] == n_tok && hdr[3] == 1 && hdr[4] == n_embd,
          "SVE1 header fields mismatch (must match vision_pictures.hpp)");

    std::vector<float> read_back(data.size());
    CHECK(std::fread(read_back.data(), sizeof(float), data.size(), f) == data.size(), "short read SVE1 payload");
    std::fclose(f);
    std::remove(sve_path.c_str());
    CHECK(std::memcmp(read_back.data(), data.data(), data.size() * sizeof(float)) == 0,
          "SVE1 payload bit mismatch");

    // Test 16 kHz mono 16-bit PCM WAV with an extra JUNK chunk before data
    {
        std::FILE* wf = std::fopen(wav_path.c_str(), "wb");
        CHECK(wf != nullptr, "cannot open temp WAV");
        const uint32_t n_samp = 1600;
        const uint32_t data_bytes = n_samp * 2u;
        const uint32_t junk_bytes = 6u;
        const uint32_t riff_size = 4u + (8u + 16u) + (8u + junk_bytes) + (8u + data_bytes);
        auto w_u16 = [&](uint16_t v) { std::fwrite(&v, 2, 1, wf); };
        auto w_u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, wf); };
        std::fwrite("RIFF", 1, 4, wf); w_u32(riff_size); std::fwrite("WAVE", 1, 4, wf);
        std::fwrite("fmt ", 1, 4, wf); w_u32(16);
        w_u16(1); w_u16(1); w_u32(16000); w_u32(32000); w_u16(2); w_u16(16);
        std::fwrite("JUNK", 1, 4, wf); w_u32(junk_bytes); std::fwrite("abcdef", 1, 6, wf);
        std::fwrite("data", 1, 4, wf); w_u32(data_bytes);
        for (uint32_t i = 0; i < n_samp; ++i) {
            const int16_t s = static_cast<int16_t>((static_cast<int>(i) % 200) * 100 - 10000);
            std::fwrite(&s, 2, 1, wf);
        }
        std::fclose(wf);

        std::vector<float> pcm;
        CHECK(strata_omni::read_wav_16k_mono(wav_path, pcm, err), ("read_wav failed: " + err).c_str());
        std::remove(wav_path.c_str());
        CHECK(pcm.size() == n_samp, "WAV sample count mismatch");
        CHECK(std::fabs(pcm[0] - (-10000.0f / 32768.0f)) < 1e-6f, "WAV sample 0 mismatch");
        CHECK(std::fabs(pcm[100] - 0.0f) < 1e-6f, "WAV sample 100 mismatch");
    }

    std::printf("[PASS] test_sve1_and_wav_roundtrip (20-byte SVE1 header exact + chunked WAV)\n");
    return true;
}

bool test_projector_l2norm_relu() {
    // 2 tokens, llm_dim=4, proj_dim=3, out_dim=2
    const float x[8] = {
        1.0f, -2.0f, 3.0f, 0.5f,   // tok 0
        0.0f,  0.0f, 0.0f, 0.0f    // tok 1 (zero -> zero after L2Norm, no NaN)
    };
    const float w1[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,    // row 0 -> 1.0 + 0.0 = 1.0 -> ReLU = 1.0
        0.0f, 1.0f, 0.0f, 0.0f,    // row 1 -> -2.0 + 0.0 = -2.0 -> ReLU = 0.0
        0.0f, 0.0f, 1.0f, 2.0f     // row 2 -> 3.0 + 1.0 = 4.0 -> ReLU = 4.0
    };
    const float b1[3] = {0.0f, 0.0f, 0.0f};
    const float w2[6] = {
        3.0f, 5.0f, 0.0f,          // out 0 -> 3 * 1.0 + 5 * 0.0 = 3.0
        0.0f, 7.0f, 1.0f           // out 1 -> 1 * 4.0 = 4.0
    };
    const float b2[2] = {0.0f, 0.0f};
    float out[4] = {};

    strata_omni::tts_project_and_l2norm(x, 2, 4, 3, 2, w1, b1, w2, b2, out);
    // tok 0: p = (3, 4), ||p|| = 5 -> (0.6, 0.8)
    CHECK(std::fabs(out[0] - 0.6f) < 1e-5f, "projector out[0] expected 0.6");
    CHECK(std::fabs(out[1] - 0.8f) < 1e-5f, "projector out[1] expected 0.8");
    // tok 1: p = (0, 0) -> (0, 0) finite
    CHECK(std::isfinite(out[2]) && std::isfinite(out[3]) && out[2] == 0.0f && out[3] == 0.0f,
          "projector zero input must stay finite 0.0");

    std::printf("[PASS] test_projector_l2norm_relu (exact ReLU + L2Norm verified)\n");
    return true;
}

bool test_whisper_kv_wrap_and_parity() {
    strata_omni::AudioWhisperConfig cfg;
    cfg.d_model = 64;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.head_dim = 16;
    cfg.ffn_dim = 128;
    cfg.n_mel = 80;
    cfg.n_fft = 201;
    cfg.n_audio_ctx = 1500;
    cfg.pool_step = 5;
    cfg.proj_hidden = 128;
    cfg.out_dim = 128;

    strata_omni::AudioWhisper cpu_m;
    std::string err;
    CHECK(cpu_m.load_synthetic(cfg, false, 12345ULL, err), ("synthetic audio CPU load failed: " + err).c_str());

    const auto pcm1 = make_speech_like_pcm(16000);  // 1.0s -> T_tok = 50 -> 10 tokens
    std::vector<float> out_first, out_cur;
    int n_tok = 0;

    // 30 chunks * 50 frames = 1500 frames (fills 30s context completely)
    for (int i = 0; i < 30; ++i) {
        CHECK(cpu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), out_cur, n_tok, err),
              ("synthetic audio encode failed: " + err).c_str());
        CHECK(n_tok == 10, "expected 10 pooled audio tokens per 1.0s chunk");
        CHECK(cpu_m.kv_len() == (i + 1) * 50, "kv_len mismatch during 30s accumulation");
        if (i == 0) out_first = out_cur;
    }
    CHECK(cpu_m.kv_len() == 1500, "kv_len expected 1500 at 30s boundary");

    // 31st chunk: 1500 + 50 > 1500 -> automatic wrap-reset to 0 before encoding!
    CHECK(cpu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), out_cur, n_tok, err),
          ("31st chunk wrap encode failed: " + err).c_str());
    CHECK(cpu_m.kv_len() == 50, "kv_len must wrap to 50 after 30s boundary");
    CHECK(max_abs_diff(out_first.data(), out_cur.data(), out_first.size()) < 1e-6f,
          "wrapped chunk output must match fresh chunk 0");

    // Synthetic CPU vs Metal parity (when Metal is available)
    if (strata_omni::AudioWhisper::metal_available()) {
        strata_omni::AudioWhisper mtl_m;
        CHECK(mtl_m.load_synthetic(cfg, true, 12345ULL, err), ("synthetic audio Metal load failed: " + err).c_str());
        CHECK(mtl_m.using_metal() && mtl_m.gpu_alloc_bytes() > 0, "AudioWhisper Metal state invalid");
        cpu_m.reset();
        std::vector<float> c1, c2, m1, m2;
        int nc = 0, nm = 0;
        CHECK(cpu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), c1, nc, err), err.c_str());
        CHECK(mtl_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), m1, nm, err), err.c_str());
        CHECK(nc == nm && nc == 10, "synthetic audio token count mismatch");
        const double cos1 = cosine_sim(c1.data(), m1.data(), c1.size());
        CHECK(cos1 >= 0.9999, "synthetic audio chunk 1 CPU vs Metal cosine < 0.9999");

        CHECK(cpu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), c2, nc, err), err.c_str());
        CHECK(mtl_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), m2, nm, err), err.c_str());
        const double cos2 = cosine_sim(c2.data(), m2.data(), c2.size());
        CHECK(cos2 >= 0.9999, "synthetic audio chunk 2 (kv=100) CPU vs Metal cosine < 0.9999");

        // Verify Metal KV cache scales at FP16 (2 B/elem), not FP32 (4 B/elem).
        strata_omni::AudioWhisperConfig cfg_sm = cfg;
        cfg_sm.n_audio_ctx = 500;
        strata_omni::AudioWhisper mtl_sm;
        CHECK(mtl_sm.load_synthetic(cfg_sm, true, 12345ULL, err), ("synthetic audio small Metal load failed: " + err).c_str());
        const size_t delta_ctx = static_cast<size_t>(cfg.n_audio_ctx - cfg_sm.n_audio_ctx);
        const size_t delta_pos_f32 = delta_ctx * static_cast<size_t>(cfg.d_model) * sizeof(float);
        const size_t delta_kv_f16 = 2u * static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_heads) *
                                    delta_ctx * static_cast<size_t>(cfg.head_dim) * sizeof(uint16_t);
        const size_t actual_delta = mtl_m.gpu_alloc_bytes() - mtl_sm.gpu_alloc_bytes();
        CHECK(actual_delta >= delta_pos_f32 + delta_kv_f16 &&
              actual_delta <= delta_pos_f32 + delta_kv_f16 + 512u,
              "AudioWhisper Metal KV cache allocation exceeded FP16 upper bound (regressed to FP32?)");

        std::printf("[PASS] test_whisper_kv_wrap_and_parity (30s wrap exact, synth cos1=%.6f cos2=%.6f, alloc=%zu B kv_delta=%zu B)\n",
                    cos1, cos2, mtl_m.gpu_alloc_bytes(), actual_delta - delta_pos_f32);
    } else if (strata_omni::AudioWhisper::cuda_available()) {
        strata_omni::AudioWhisper cu_m;
        CHECK(cu_m.load_synthetic_cuda(cfg, 12345ULL, err), ("synthetic audio CUDA load failed: " + err).c_str());
        CHECK(cu_m.using_cuda() && cu_m.gpu_alloc_bytes() > 0, "AudioWhisper CUDA state invalid");
        cpu_m.reset();
        std::vector<float> c1, c2, g1, g2;
        int nc = 0, ng = 0;
        CHECK(cpu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), c1, nc, err), err.c_str());
        CHECK(cu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), g1, ng, err), err.c_str());
        CHECK(nc == ng && nc == 10, "synthetic audio CUDA token count mismatch");
        const double cos1 = cosine_sim(c1.data(), g1.data(), c1.size());
        CHECK(cos1 >= 0.9999, "synthetic audio chunk 1 CPU vs CUDA cosine < 0.9999");

        CHECK(cpu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), c2, nc, err), err.c_str());
        CHECK(cu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), g2, ng, err), err.c_str());
        CHECK(cu_m.kv_len() == 100 && cpu_m.kv_len() == 100, "synthetic audio CUDA kv_len mismatch");
        const double cos2 = cosine_sim(c2.data(), g2.data(), c2.size());
        CHECK(cos2 >= 0.9999, "synthetic audio chunk 2 (kv=50) CPU vs CUDA cosine < 0.9999");

        // Odd n_frames check: 16160 samples -> 101 mel frames -> T_tok=51 -> out_toks=10
        const auto pcm_odd = make_speech_like_pcm(16160);
        cpu_m.reset();
        cu_m.reset();
        std::vector<float> c_odd, g_odd;
        int nco = 0, ngo = 0;
        CHECK(cpu_m.encode(pcm_odd.data(), static_cast<int>(pcm_odd.size()), c_odd, nco, err), err.c_str());
        CHECK(cu_m.encode(pcm_odd.data(), static_cast<int>(pcm_odd.size()), g_odd, ngo, err), err.c_str());
        CHECK(nco == ngo && nco == 10, "synthetic audio odd n_frames token count mismatch");
        CHECK(cu_m.kv_len() == 51 && cpu_m.kv_len() == 51, "synthetic audio odd n_frames kv_len mismatch");
        const double cos_odd = cosine_sim(c_odd.data(), g_odd.data(), c_odd.size());
        CHECK(cos_odd >= 0.9999, "synthetic audio odd n_frames CPU vs CUDA cosine < 0.9999");

        // Reset reproducibility check
        cu_m.reset();
        std::vector<float> g1_again;
        int ng_again = 0;
        CHECK(cu_m.encode(pcm1.data(), static_cast<int>(pcm1.size()), g1_again, ng_again, err), err.c_str());
        CHECK(max_abs_diff(g1.data(), g1_again.data(), g1.size()) < 1e-5f,
              "synthetic audio CUDA reset reproducibility failed");

        std::printf("[PASS] test_whisper_kv_wrap_and_parity (30s wrap exact, CUDA cos1=%.6f cos2=%.6f odd=%.6f, alloc=%zu B)\n",
                    cos1, cos2, cos_odd, cu_m.gpu_alloc_bytes());
    } else {
        std::printf("[PASS] test_whisper_kv_wrap_and_parity (30s wrap exact, Metal/CUDA skipped)\n");
    }
    std::fflush(stdout);
    return true;
}

bool test_tts_sampler_and_synthetic_parity() {
    // 1. Sampler unit tests
    {
        std::mt19937_64 rng(7);
        const float logits[8] = {1.0f, 5.0f, 3.0f, -2.0f, 4.0f, 0.5f, 2.0f, -1.0f};
        const std::vector<int32_t> hist = {1, 1, 3};

        // Strict argmax when temp == 0
        strata_omni::TtsSampleParams p_greedy;
        p_greedy.temp = 0.0f;
        p_greedy.rep_penalty = 10.0f;
        CHECK(strata_omni::tts_sample_logits(logits, 8, p_greedy, hist, rng) == 1,
              "temp==0 must pick strict argmax");

        // Repetition penalty: unique within last penalty_last_n
        std::vector<float> pen(logits, logits + 8);
        const std::vector<int32_t> hist2 = {4, 1, 1, 3};  // token 4 is outside last 3!
        strata_omni::tts_apply_rep_penalty(pen.data(), 8, hist2, 2.0f, 3);
        CHECK(std::fabs(pen[1] - 2.5f) < 1e-6f, "positive logit rep_penalty should divide once");
        CHECK(std::fabs(pen[3] - (-4.0f)) < 1e-6f, "negative logit rep_penalty should multiply once");
        CHECK(std::fabs(pen[4] - 4.0f) < 1e-6f, "token older than penalty_last_n must stay unchanged");

        // Top-k = 3: only indices {1, 4, 2} allowed
        strata_omni::TtsSampleParams p_topk;
        p_topk.temp = 1.0f;
        p_topk.top_k = 3;
        p_topk.min_p = 0.0f;
        p_topk.rep_penalty = 1.0f;
        const std::set<int32_t> allowed = {1, 4, 2};
        for (int i = 0; i < 200; ++i) {
            const int32_t s = strata_omni::tts_sample_logits(logits, 8, p_topk, {}, rng);
            CHECK(allowed.count(s) == 1, "top_k=3 sampled outside top-3");
        }

        // min_p = 0.5: max_l=5.0 -> exp(4-5)=0.368 < 0.5, so ONLY token 1 survives
        strata_omni::TtsSampleParams p_minp;
        p_minp.temp = 1.0f;
        p_minp.top_k = 8;
        p_minp.min_p = 0.5f;
        p_minp.rep_penalty = 1.0f;
        for (int i = 0; i < 50; ++i) {
            CHECK(strata_omni::tts_sample_logits(logits, 8, p_minp, {}, rng) == 1,
                  "min_p=0.5 should filter out all tokens with exp(l-max) < 0.5");
        }
    }

    // 2. Synthetic TtsLlama forward, reset reproducibility, KV wrap, and CPU vs Metal parity
    strata_omni::TtsLlamaConfig cfg;
    cfg.n_layers = 2;
    cfg.n_embd = 64;
    cfg.n_ff = 128;
    cfg.n_head = 4;
    cfg.n_kv_head = 4;
    cfg.head_dim = 16;
    cfg.n_ctx = 64;
    cfg.audio_vocab = 128;
    cfg.audio_eos_token_id = 127;
    cfg.text_vocab = 256;
    cfg.audio_bos_token_id = 200;
    cfg.llm_hidden_dim = 128;
    cfg.proj_hidden_dim = 64;

    strata_omni::TtsLlama cpu_t;
    std::string err;
    CHECK(cpu_t.load_synthetic(cfg, false, 67890ULL, err), ("synthetic TTS CPU load failed: " + err).c_str());

    const int32_t tok_ids[4] = {10, 20, 30, 40};
    std::vector<float> hidden(4u * cfg.llm_hidden_dim);
    for (size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = std::sin(static_cast<float>(i) * 0.13f);
    }

    strata_omni::TtsSampleParams sp;
    sp.temp = 0.0f;
    strata_omni::TtsStepResult r1, r2;
    CHECK(cpu_t.step(tok_ids, hidden.data(), 4, 10, sp, r1, err, true),
          ("synthetic TTS step 1 failed: " + err).c_str());
    CHECK(!r1.step_logits.empty(), "synthetic TTS produced no steps");

    // Reset reproducibility
    cpu_t.reset();
    CHECK(cpu_t.n_past() == 0, "TTS reset must zero n_past");
    CHECK(cpu_t.step(tok_ids, hidden.data(), 4, 10, sp, r2, err, true),
          ("synthetic TTS step 2 failed: " + err).c_str());
    CHECK(r1.codes == r2.codes && r1.hit_eos == r2.hit_eos, "TTS reset did not reproduce identical codes");
    CHECK(max_abs_diff(r1.step_logits[0].data(), r2.step_logits[0].data(), cfg.audio_vocab) < 1e-6f,
          "TTS reset did not reproduce identical logits");

    // Auto-reset on n_ctx overflow
    for (int iter = 0; iter < 6; ++iter) {
        strata_omni::TtsStepResult r_loop;
        CHECK(cpu_t.step(tok_ids, hidden.data(), 4, 10, sp, r_loop, err, false),
              ("synthetic TTS KV wrap step failed: " + err).c_str());
        CHECK(cpu_t.n_past() <= cfg.n_ctx, "TTS n_past exceeded n_ctx");
    }

    if (strata_omni::TtsLlama::metal_available()) {
        strata_omni::TtsLlama mtl_t;
        CHECK(mtl_t.load_synthetic(cfg, true, 67890ULL, err), ("synthetic TTS Metal load failed: " + err).c_str());
        CHECK(mtl_t.using_metal() && mtl_t.gpu_alloc_bytes() > 0, "TtsLlama Metal state invalid");
        strata_omni::TtsStepResult rm;
        CHECK(mtl_t.step(tok_ids, hidden.data(), 4, 10, sp, rm, err, true),
              ("synthetic TTS Metal step failed: " + err).c_str());
        CHECK(rm.codes == r1.codes && rm.hit_eos == r1.hit_eos,
              "synthetic TTS CPU vs Metal greedy codes mismatch");
        double min_cos = 1.0;
        for (size_t s = 0; s < r1.step_logits.size(); ++s) {
            const double c = cosine_sim(r1.step_logits[s].data(), rm.step_logits[s].data(), cfg.audio_vocab);
            if (c < min_cos) min_cos = c;
        }
        CHECK(min_cos >= 0.9999, "synthetic TTS CPU vs Metal logits cosine < 0.9999");

        // Verify Metal KV cache scales at FP16 (2 B/elem), not FP32 (4 B/elem).
        strata_omni::TtsLlamaConfig cfg_big = cfg;
        cfg_big.n_ctx = 1024;
        strata_omni::TtsLlama mtl_big;
        CHECK(mtl_big.load_synthetic(cfg_big, true, 67890ULL, err), ("synthetic TTS big Metal load failed: " + err).c_str());
        const size_t expected_kv_f16_delta = 2u * static_cast<size_t>(cfg.n_layers) *
                                             static_cast<size_t>(cfg.n_kv_head) *
                                             static_cast<size_t>(cfg_big.n_ctx - cfg.n_ctx) *
                                             static_cast<size_t>(cfg.head_dim) * sizeof(uint16_t);
        const size_t actual_kv_delta = mtl_big.gpu_alloc_bytes() - mtl_t.gpu_alloc_bytes();
        CHECK(actual_kv_delta == expected_kv_f16_delta,
              "TtsLlama Metal KV cache allocation delta did not match exact FP16 size");

        std::printf("[PASS] test_tts_sampler_and_synthetic_parity (steps=%zu, codes exact, min_cos=%.6f, alloc=%zu B kv_delta=%zu B)\n",
                    r1.step_logits.size(), min_cos, mtl_t.gpu_alloc_bytes(), actual_kv_delta);
    } else if (strata_omni::TtsLlama::cuda_available()) {
        auto check_case = [&](const char* label,
                              const strata_omni::TtsLlamaConfig& ccfg,
                              int n_tok_case,
                              int max_new,
                              uint64_t seed) -> bool {
            strata_omni::TtsLlama c_mod, g_mod;
            std::string cerr;
            CHECK(c_mod.load_synthetic(ccfg, false, seed, cerr), (std::string(label) + " CPU load: " + cerr).c_str());
            CHECK(g_mod.load_synthetic_cuda(ccfg, seed, cerr), (std::string(label) + " CUDA load: " + cerr).c_str());
            CHECK(g_mod.using_cuda() && g_mod.gpu_alloc_bytes() > 0, (std::string(label) + " CUDA state invalid").c_str());

            std::vector<int32_t> tids(static_cast<size_t>(n_tok_case));
            std::vector<float> hid(static_cast<size_t>(n_tok_case) * ccfg.llm_hidden_dim);
            for (int i = 0; i < n_tok_case; ++i) tids[static_cast<size_t>(i)] = (i * 17 + 10) % ccfg.text_vocab;
            for (size_t i = 0; i < hid.size(); ++i) hid[i] = std::sin(static_cast<float>(i) * 0.13f);

            strata_omni::TtsStepResult rc, rg;
            CHECK(c_mod.step(n_tok_case > 0 ? tids.data() : nullptr,
                             n_tok_case > 0 ? hid.data() : nullptr,
                             n_tok_case, max_new, sp, rc, cerr, true),
                  (std::string(label) + " CPU step: " + cerr).c_str());
            CHECK(g_mod.step(n_tok_case > 0 ? tids.data() : nullptr,
                             n_tok_case > 0 ? hid.data() : nullptr,
                             n_tok_case, max_new, sp, rg, cerr, true),
                  (std::string(label) + " CUDA step: " + cerr).c_str());
            CHECK(rg.codes == rc.codes && rg.hit_eos == rc.hit_eos,
                  (std::string(label) + " CPU vs CUDA greedy codes mismatch").c_str());
            CHECK(g_mod.n_past() == c_mod.n_past(),
                  (std::string(label) + " n_past mismatch").c_str());
            double min_cos = 1.0;
            for (size_t s = 0; s < rc.step_logits.size(); ++s) {
                const double c = cosine_sim(rc.step_logits[s].data(), rg.step_logits[s].data(), ccfg.audio_vocab);
                if (c < min_cos) min_cos = c;
            }
            CHECK(min_cos >= 0.9999, (std::string(label) + " CPU vs CUDA cosine < 0.9999").c_str());
            std::printf("[INFO] tts_cuda %s: n_tok=%d M=%d steps=%zu min_cos=%.6f alloc=%zu B\n",
                        label, n_tok_case, n_tok_case + 1, rc.step_logits.size(), min_cos, g_mod.gpu_alloc_bytes());
            std::fflush(stdout);
            return true;
        };

        // Case A: n_tok=4 (M=5, matvec path)
        if (!check_case("matvec_m5", cfg, 4, 10, 67890ULL)) return false;
        // Case B: n_tok=20 (M=21, cuBLAS prefill branch M > 16)
        if (!check_case("cublas_m21", cfg, 20, 10, 67890ULL)) return false;
        // Case C: GQA (n_head=4, n_kv_head=2)
        strata_omni::TtsLlamaConfig gqa_cfg = cfg;
        gqa_cfg.n_kv_head = 2;
        if (!check_case("gqa_h4_kv2", gqa_cfg, 4, 10, 24680ULL)) return false;
        // Case D: n_tok=0 (Audio BOS only, M=1)
        if (!check_case("bos_only_m1", cfg, 0, 8, 13579ULL)) return false;
        // Case E: K % 4 != 0 scalar fallback in tts_matvec_f16_f32 (down_w has K=n_ff=70)
        strata_omni::TtsLlamaConfig odd_cfg = cfg;
        odd_cfg.n_embd = 36;
        odd_cfg.n_head = 2;
        odd_cfg.n_kv_head = 2;
        odd_cfg.head_dim = 18;
        odd_cfg.n_ff = 70;
        odd_cfg.proj_hidden_dim = 36;
        if (!check_case("odd_k70", odd_cfg, 4, 6, 97531ULL)) return false;

        // Case F: HD == 64 multi-warp decode attention + CUDA Graph lifecycle
        // (1) multi-step M == 1 decode parity, (2) reset() + d_n_past rewind reproducibility
        // including k_end=1..8 boundary, (3) n_tok=70 prefill forcing ensure_scratch(71)
        // reallocation & graph invalidation + M == 1 decode recapture parity.
        {
            strata_omni::TtsLlamaConfig hd64_cfg = cfg;
            hd64_cfg.n_layers = 2;
            hd64_cfg.n_embd = 256;
            hd64_cfg.n_ff = 512;
            hd64_cfg.n_head = 4;
            hd64_cfg.n_kv_head = 4;
            hd64_cfg.head_dim = 64;
            hd64_cfg.n_ctx = 128;
            hd64_cfg.audio_vocab = 128;
            hd64_cfg.audio_eos_token_id = 127;
            hd64_cfg.proj_hidden_dim = 128;

            strata_omni::TtsLlama c_hd, g_hd;
            std::string cerr;
            CHECK(c_hd.load_synthetic(hd64_cfg, false, 314159ULL, cerr),
                  ("hd64_graph_lifecycle CPU load: " + cerr).c_str());
            CHECK(g_hd.load_synthetic_cuda(hd64_cfg, 314159ULL, cerr),
                  ("hd64_graph_lifecycle CUDA load: " + cerr).c_str());

            auto make_inputs = [&](int n_t, float phase, std::vector<int32_t>& tids, std::vector<float>& hid) {
                tids.resize(static_cast<size_t>(n_t));
                hid.resize(static_cast<size_t>(n_t) * hd64_cfg.llm_hidden_dim);
                for (int i = 0; i < n_t; ++i) tids[static_cast<size_t>(i)] = (i * 19 + 7) % hd64_cfg.text_vocab;
                for (size_t i = 0; i < hid.size(); ++i) hid[i] = std::sin(static_cast<float>(i) * 0.11f + phase);
            };
            auto min_logits_cos = [&](const strata_omni::TtsStepResult& a, const strata_omni::TtsStepResult& b) {
                double mc = 1.0;
                for (size_t s = 0; s < a.step_logits.size(); ++s) {
                    const double c = cosine_sim(a.step_logits[s].data(), b.step_logits[s].data(), hd64_cfg.audio_vocab);
                    if (c < mc) mc = c;
                }
                return mc;
            };

            // (1) Multi-step M == 1 decode parity vs CPU
            std::vector<int32_t> tids4;
            std::vector<float> hid4;
            make_inputs(4, 0.0f, tids4, hid4);
            strata_omni::TtsStepResult rc1, rg1;
            CHECK(c_hd.step(tids4.data(), hid4.data(), 4, 12, sp, rc1, cerr, true),
                  ("hd64_graph_lifecycle step1 CPU: " + cerr).c_str());
            CHECK(g_hd.step(tids4.data(), hid4.data(), 4, 12, sp, rg1, cerr, true),
                  ("hd64_graph_lifecycle step1 CUDA: " + cerr).c_str());
            CHECK(rc1.codes.size() >= 2, "hd64_graph_lifecycle step1 expected >= 2 decoded codes");
            CHECK(rg1.codes == rc1.codes && rg1.hit_eos == rc1.hit_eos,
                  "hd64_graph_lifecycle step1 greedy codes mismatch");
            CHECK(g_hd.n_past() == c_hd.n_past(), "hd64_graph_lifecycle step1 n_past mismatch");
            const double cos1 = min_logits_cos(rc1, rg1);
            CHECK(cos1 >= 0.9999, "hd64_graph_lifecycle step1 cosine < 0.9999");

            // (2) reset() + reproducibility (d_n_past rewind without graph recapture) + BOS-only M == 1 (k_end=1..8)
            c_hd.reset();
            g_hd.reset();
            strata_omni::TtsStepResult rc2, rg2;
            CHECK(c_hd.step(tids4.data(), hid4.data(), 4, 12, sp, rc2, cerr, true),
                  ("hd64_graph_lifecycle step2 CPU: " + cerr).c_str());
            CHECK(g_hd.step(tids4.data(), hid4.data(), 4, 12, sp, rg2, cerr, true),
                  ("hd64_graph_lifecycle step2 CUDA: " + cerr).c_str());
            CHECK(rg2.codes == rg1.codes && rg2.hit_eos == rg1.hit_eos,
                  "hd64_graph_lifecycle reset did not reproduce identical CUDA codes");
            CHECK(rg2.codes == rc2.codes && rg2.hit_eos == rc2.hit_eos,
                  "hd64_graph_lifecycle step2 CPU vs CUDA codes mismatch");
            for (size_t s = 0; s < rg1.step_logits.size(); ++s) {
                CHECK(max_abs_diff(rg1.step_logits[s].data(), rg2.step_logits[s].data(), hd64_cfg.audio_vocab) < 1e-5f,
                      "hd64_graph_lifecycle reset did not reproduce identical CUDA logits");
            }
            const double cos2 = min_logits_cos(rc2, rg2);
            CHECK(cos2 >= 0.9999, "hd64_graph_lifecycle step2 cosine < 0.9999");

            c_hd.reset();
            g_hd.reset();
            strata_omni::TtsStepResult rc_bos, rg_bos;
            CHECK(c_hd.step(nullptr, nullptr, 0, 8, sp, rc_bos, cerr, true),
                  ("hd64_graph_lifecycle bos CPU: " + cerr).c_str());
            CHECK(g_hd.step(nullptr, nullptr, 0, 8, sp, rg_bos, cerr, true),
                  ("hd64_graph_lifecycle bos CUDA: " + cerr).c_str());
            CHECK(rg_bos.codes == rc_bos.codes && rg_bos.hit_eos == rc_bos.hit_eos,
                  "hd64_graph_lifecycle bos greedy codes mismatch");
            const double cos_bos = min_logits_cos(rc_bos, rg_bos);
            CHECK(cos_bos >= 0.9999, "hd64_graph_lifecycle bos cosine < 0.9999");

            // (3) Large prefill n_tok=70 (M=71 > 64 initial scratch_cap) forcing ensure_scratch(71) reallocation
            // and graph invalidation, followed by M == 1 decode graph recapture parity vs CPU.
            c_hd.reset();
            g_hd.reset();
            std::vector<int32_t> tids70;
            std::vector<float> hid70;
            make_inputs(70, 0.7f, tids70, hid70);
            strata_omni::TtsStepResult rc3, rg3;
            CHECK(c_hd.step(tids70.data(), hid70.data(), 70, 10, sp, rc3, cerr, true),
                  ("hd64_graph_lifecycle step3 CPU: " + cerr).c_str());
            CHECK(g_hd.step(tids70.data(), hid70.data(), 70, 10, sp, rg3, cerr, true),
                  ("hd64_graph_lifecycle step3 CUDA: " + cerr).c_str());
            CHECK(rc3.codes.size() >= 2, "hd64_graph_lifecycle step3 expected >= 2 decoded codes");
            CHECK(rg3.codes == rc3.codes && rg3.hit_eos == rc3.hit_eos,
                  "hd64_graph_lifecycle step3 (post-realloc) greedy codes mismatch");
            CHECK(g_hd.n_past() == c_hd.n_past(), "hd64_graph_lifecycle step3 n_past mismatch");
            const double cos3 = min_logits_cos(rc3, rg3);
            CHECK(cos3 >= 0.9999, "hd64_graph_lifecycle step3 cosine < 0.9999");

            std::printf("[INFO] tts_cuda hd64_graph_lifecycle: cos1=%.6f cos2=%.6f cos_bos=%.6f cos3=%.6f alloc=%zu B\n",
                        cos1, cos2, cos_bos, cos3, g_hd.gpu_alloc_bytes());
            std::fflush(stdout);

            // (4) Kill-switch STRATA_OMNI_TTS_CUDA_GRAPH=0 eager parity vs CPU (restores env on scope exit)
            {
                struct ScopedEnvGuard {
                    const char* name;
                    bool had_old = false;
                    std::string old_val;
                    ScopedEnvGuard(const char* n, const char* v) : name(n) {
                        if (const char* cur = std::getenv(name)) {
                            had_old = true;
                            old_val = cur;
                        }
#if defined(_WIN32)
                        _putenv_s(name, v ? v : "");
#else
                        if (v) setenv(name, v, 1);
                        else unsetenv(name);
#endif
                    }
                    ~ScopedEnvGuard() {
#if defined(_WIN32)
                        _putenv_s(name, had_old ? old_val.c_str() : "");
#else
                        if (had_old) setenv(name, old_val.c_str(), 1);
                        else unsetenv(name);
#endif
                    }
                } eager_env("STRATA_OMNI_TTS_CUDA_GRAPH", "0");

                strata_omni::TtsLlama g_eager;
                CHECK(g_eager.load_synthetic_cuda(hd64_cfg, 314159ULL, cerr),
                      ("hd64_eager_killswitch CUDA load: " + cerr).c_str());
                strata_omni::TtsStepResult re1, re3;
                CHECK(g_eager.step(tids4.data(), hid4.data(), 4, 12, sp, re1, cerr, true),
                      ("hd64_eager_killswitch step1: " + cerr).c_str());
                CHECK(re1.codes == rc1.codes && re1.hit_eos == rc1.hit_eos,
                      "hd64_eager_killswitch step1 greedy codes mismatch");
                const double cos_e1 = min_logits_cos(rc1, re1);
                CHECK(cos_e1 >= 0.9999, "hd64_eager_killswitch step1 cosine < 0.9999");

                g_eager.reset();
                CHECK(g_eager.step(tids70.data(), hid70.data(), 70, 10, sp, re3, cerr, true),
                      ("hd64_eager_killswitch step3: " + cerr).c_str());
                CHECK(re3.codes == rc3.codes && re3.hit_eos == rc3.hit_eos,
                      "hd64_eager_killswitch step3 greedy codes mismatch");
                const double cos_e3 = min_logits_cos(rc3, re3);
                CHECK(cos_e3 >= 0.9999, "hd64_eager_killswitch step3 cosine < 0.9999");
                std::printf("[INFO] tts_cuda hd64_eager_killswitch: cos_e1=%.6f cos_e3=%.6f\n", cos_e1, cos_e3);
                std::fflush(stdout);
            }

            // Case G: HD == 64 GQA (n_head=4, n_kv_head=2)
            strata_omni::TtsLlamaConfig hd64_gqa_cfg = hd64_cfg;
            hd64_gqa_cfg.n_kv_head = 2;
            if (!check_case("hd64_gqa_h4_kv2", hd64_gqa_cfg, 4, 10, 271828ULL)) return false;
        }

        std::printf("[PASS] test_tts_sampler_and_synthetic_parity (sampler + CPU reset/wrap + CUDA A..G OK)\n");
    } else {
        std::printf("[PASS] test_tts_sampler_and_synthetic_parity (sampler + CPU reset/wrap OK, Metal/CUDA skipped)\n");
    }
    std::fflush(stdout);
    return true;
}

bool test_tts_text_eos_synthetic() {
    CHECK(strata_omni::TtsLlamaConfig{}.text_eos_token_id == 248101,
          "TtsLlamaConfig default text_eos_token_id must be 248101");

    strata_omni::TtsLlamaConfig cfg;
    cfg.n_layers = 2;
    cfg.n_embd = 64;
    cfg.n_ff = 128;
    cfg.n_head = 4;
    cfg.n_kv_head = 4;
    cfg.head_dim = 16;
    cfg.n_ctx = 64;
    cfg.audio_vocab = 128;
    cfg.audio_eos_token_id = 127;
    cfg.text_vocab = 256;
    cfg.audio_bos_token_id = 200;
    cfg.text_eos_token_id = 201;
    cfg.llm_hidden_dim = 128;
    cfg.proj_hidden_dim = 64;

    const int32_t tok_ids[4] = {10, 20, 30, 40};
    std::vector<float> hidden(4u * static_cast<size_t>(cfg.llm_hidden_dim));
    for (size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = std::sin(static_cast<float>(i) * 0.17f);
    }

    strata_omni::TtsSampleParams sp;
    sp.temp = 0.0f;

    auto run_backend = [&](bool use_metal,
                           bool use_cuda,
                           strata_omni::TtsStepResult& res_eos_out,
                           strata_omni::TtsStepResult& res_flush_out) -> bool {
        auto load_syn = [](strata_omni::TtsLlama& m, const strata_omni::TtsLlamaConfig& c,
                           bool um, bool uc, std::string& e) {
            return uc ? m.load_synthetic_cuda(c, 248101ULL, e) : m.load_synthetic(c, um, 248101ULL, e);
        };
        strata_omni::TtsLlama m;
        std::string err;
        CHECK(load_syn(m, cfg, use_metal, use_cuda, err),
              ("synthetic TTS text_eos load failed: " + err).c_str());

        strata_omni::TtsStepResult r_no_eos;
        CHECK(m.step(tok_ids, hidden.data(), 4, 4, sp, r_no_eos, err, true, false),
              ("TTS step(append_text_eos=false) failed: " + err).c_str());
        const int cond_no_eos = m.n_past() - static_cast<int>(r_no_eos.codes.size());
        CHECK(cond_no_eos == 5, "append_text_eos=false must consume n_tok + 1 condition tokens");

        // Follow-up 0-token text_eos=true flush right after an n_tok > 0 chunk must advance n_past by 2 + codes.size().
        const int past_before_flush = m.n_past();
        CHECK(m.step(nullptr, nullptr, 0, 8, sp, res_flush_out, err, false, true),
              ("TTS step(n_tok=0, append_text_eos=true) flush failed: " + err).c_str());
        CHECK(m.n_past() == past_before_flush + 2 + static_cast<int>(res_flush_out.codes.size()),
              "0-token append_text_eos=true flush must advance n_past by 2 + res.codes.size()");

        m.reset();
        CHECK(m.step(tok_ids, hidden.data(), 4, 4, sp, res_eos_out, err, true, true),
              ("TTS step(append_text_eos=true) failed: " + err).c_str());
        const int cond_with_eos = m.n_past() - static_cast<int>(res_eos_out.codes.size());
        CHECK(cond_with_eos == 6 && cond_with_eos == cond_no_eos + 1,
              "append_text_eos=true must consume exactly 1 more condition token than false");
        CHECK(!r_no_eos.step_logits.empty() && !res_eos_out.step_logits.empty(),
              "TTS text_eos test produced empty logits");
        CHECK(max_abs_diff(r_no_eos.step_logits[0].data(), res_eos_out.step_logits[0].data(),
                           static_cast<size_t>(cfg.audio_vocab)) > 1e-6f,
              "append_text_eos=true must affect prefill logits");

        // Bounds check: out-of-range text_eos_token_id (>= text_vocab) rejected cleanly on true, ignored on false.
        strata_omni::TtsLlamaConfig bad_hi = cfg;
        bad_hi.text_eos_token_id = cfg.text_vocab;
        strata_omni::TtsLlama m_hi;
        CHECK(load_syn(m_hi, bad_hi, use_metal, use_cuda, err), err.c_str());
        strata_omni::TtsStepResult r_tmp;
        CHECK(m_hi.step(tok_ids, hidden.data(), 4, 2, sp, r_tmp, err, false, false),
              "out-of-range text_eos_token_id must not fail when append_text_eos=false");
        const int past_before = m_hi.n_past();
        err.clear();
        CHECK(!m_hi.step(tok_ids, hidden.data(), 4, 2, sp, r_tmp, err, false, true) && !err.empty(),
              "out-of-range high text_eos_token_id must fail cleanly when append_text_eos=true");
        CHECK(m_hi.n_past() == past_before,
              "failed text_eos bounds check must not mutate n_past");

        // Bounds check: negative text_eos_token_id rejected cleanly.
        strata_omni::TtsLlamaConfig bad_neg = cfg;
        bad_neg.text_eos_token_id = -1;
        strata_omni::TtsLlama m_neg;
        CHECK(load_syn(m_neg, bad_neg, use_metal, use_cuda, err), err.c_str());
        err.clear();
        CHECK(!m_neg.step(tok_ids, hidden.data(), 4, 2, sp, r_tmp, err, false, true) && !err.empty(),
              "negative text_eos_token_id must fail cleanly when append_text_eos=true");

        // n_ctx guard must use actual n_cond (n_tok + 2 when append_text_eos=true).
        strata_omni::TtsLlamaConfig tight = cfg;
        tight.n_ctx = 6;
        strata_omni::TtsLlama m_tight;
        CHECK(load_syn(m_tight, tight, use_metal, use_cuda, err), err.c_str());
        CHECK(m_tight.step(tok_ids, hidden.data(), 4, 1, sp, r_tmp, err, false, false),
              "tight n_ctx=6 with n_tok=4 must succeed for append_text_eos=false (n_cond=5)");
        m_tight.reset();
        err.clear();
        CHECK(!m_tight.step(tok_ids, hidden.data(), 4, 1, sp, r_tmp, err, false, true) && !err.empty(),
              "tight n_ctx=6 with n_tok=4 must fail for append_text_eos=true (n_cond=6 >= n_ctx)");
        return true;
    };

    strata_omni::TtsStepResult cpu_eos, cpu_flush;
    if (!run_backend(false, false, cpu_eos, cpu_flush)) return false;

    if (strata_omni::TtsLlama::metal_available()) {
        strata_omni::TtsStepResult mtl_eos, mtl_flush;
        if (!run_backend(true, false, mtl_eos, mtl_flush)) return false;
        CHECK(mtl_eos.codes == cpu_eos.codes && mtl_eos.hit_eos == cpu_eos.hit_eos,
              "synthetic TTS text_eos CPU vs Metal greedy codes mismatch");
        CHECK(mtl_flush.codes == cpu_flush.codes && mtl_flush.hit_eos == cpu_flush.hit_eos,
              "synthetic TTS 0-token text_eos flush CPU vs Metal greedy codes mismatch");
        double min_cos = 1.0;
        for (size_t s = 0; s < cpu_eos.step_logits.size(); ++s) {
            const double c = cosine_sim(cpu_eos.step_logits[s].data(), mtl_eos.step_logits[s].data(),
                                        static_cast<size_t>(cfg.audio_vocab));
            if (c < min_cos) min_cos = c;
        }
        CHECK(min_cos >= 0.9999, "synthetic TTS text_eos CPU vs Metal logits cosine < 0.9999");
        std::printf("[PASS] test_tts_text_eos_synthetic (CPU + Metal +1 n_past, 0-tok flush, bounds & parity min_cos=%.6f)\n",
                    min_cos);
    } else if (strata_omni::TtsLlama::cuda_available()) {
        strata_omni::TtsStepResult cu_eos, cu_flush;
        if (!run_backend(false, true, cu_eos, cu_flush)) return false;
        CHECK(cu_eos.codes == cpu_eos.codes && cu_eos.hit_eos == cpu_eos.hit_eos,
              "synthetic TTS text_eos CPU vs CUDA greedy codes mismatch");
        CHECK(cu_flush.codes == cpu_flush.codes && cu_flush.hit_eos == cpu_flush.hit_eos,
              "synthetic TTS 0-token text_eos flush CPU vs CUDA greedy codes mismatch");
        double min_cos = 1.0;
        for (size_t s = 0; s < cpu_eos.step_logits.size(); ++s) {
            const double c = cosine_sim(cpu_eos.step_logits[s].data(), cu_eos.step_logits[s].data(),
                                        static_cast<size_t>(cfg.audio_vocab));
            if (c < min_cos) min_cos = c;
        }
        CHECK(min_cos >= 0.9999, "synthetic TTS text_eos CPU vs CUDA logits cosine < 0.9999");
        std::printf("[PASS] test_tts_text_eos_synthetic (CPU + CUDA +1 n_past, 0-tok flush, bounds & parity min_cos=%.6f)\n",
                    min_cos);
    } else {
        std::printf("[PASS] test_tts_text_eos_synthetic (CPU +1 n_past, 0-tok flush & bounds OK, GPU skipped)\n");
    }
    return true;
}

bool test_real_audio_parity(const std::string& audio_gguf, const std::string& wav_path) {
    std::vector<float> pcm;
    std::string err;
    if (!wav_path.empty()) {
        CHECK(strata_omni::read_wav_16k_mono(wav_path, pcm, err), ("WAV load failed: " + err).c_str());
        if (pcm.size() > 480000u) pcm.resize(480000u);  // cap to 30s
    } else {
        pcm = make_speech_like_pcm(16000);
    }

    strata_omni::AudioWhisper cpu_m;
    CHECK(cpu_m.load(audio_gguf, false, err), ("AudioWhisper CPU load failed: " + err).c_str());

    std::vector<float> cpu_out1, cpu_out2;
    int cpu_toks = 0;
    const auto t_c0 = Clock::now();
    CHECK(cpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), cpu_out1, cpu_toks, err),
          ("AudioWhisper CPU encode failed: " + err).c_str());
    const double cpu_ms = elapsed_ms(t_c0);
    CHECK(cpu_toks > 0, "AudioWhisper produced 0 tokens");

    const int out_dim = cpu_m.config().out_dim;
    if (!strata_omni::AudioWhisper::metal_available() && !strata_omni::AudioWhisper::cuda_available()) {
        std::printf("[PASS] real_audio (CPU only: tokens=%d, out_dim=%d, %.2f ms)\n", cpu_toks, out_dim, cpu_ms);
        std::fflush(stdout);
        return true;
    }

    const bool use_cuda = !strata_omni::AudioWhisper::metal_available();
    const char* bname = use_cuda ? "cuda" : "metal";
    size_t vram_free_before = 0, vram_total = 0, vram_free_after = 0;
    if (use_cuda) (void)strata_omni::omni_cuda_mem_info(vram_free_before, vram_total);

    strata_omni::AudioWhisper gpu_m;
    const bool loaded_ok = use_cuda ? gpu_m.load_cuda(audio_gguf, err)
                                    : gpu_m.load(audio_gguf, true, err);
    CHECK(loaded_ok, (std::string("AudioWhisper ") + bname + " load failed: " + err).c_str());

    // Warmup + reset so steady-state timing excludes first-call JIT/paging
    std::vector<float> gpu_out1, gpu_out2;
    int gpu_toks = 0;
    CHECK(gpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), gpu_out1, gpu_toks, err),
          (std::string("AudioWhisper ") + bname + " warmup failed: " + err).c_str());
    gpu_m.reset();

    if (use_cuda) {
        (void)strata_omni::omni_cuda_mem_info(vram_free_after, vram_total);
        const long long vram_delta = static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after);
        std::printf("[INFO] real_audio cuda vram_delta=%lld B (alloc_bytes=%zu B, total=%zu B)\n",
                    vram_delta, gpu_m.gpu_alloc_bytes(), vram_total);
        std::fflush(stdout);
    } else {
        std::printf("[INFO] real_audio metal alloc_bytes=%zu B\n", gpu_m.gpu_alloc_bytes());
        std::fflush(stdout);
    }

    const auto t_m0 = Clock::now();
    CHECK(gpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), gpu_out1, gpu_toks, err),
          (std::string("AudioWhisper ") + bname + " encode failed: " + err).c_str());
    const double gpu_ms = elapsed_ms(t_m0);

    CHECK(gpu_toks == cpu_toks && gpu_out1.size() == cpu_out1.size(), "AudioWhisper CPU vs GPU shape mismatch");

    double min_cos = 1.0, sum_cos = 0.0;
    for (int t = 0; t < cpu_toks; ++t) {
        const double c = cosine_sim(cpu_out1.data() + static_cast<size_t>(t) * out_dim,
                                    gpu_out1.data() + static_cast<size_t>(t) * out_dim,
                                    static_cast<size_t>(out_dim));
        if (c < min_cos) min_cos = c;
        sum_cos += c;
    }
    const double mean_cos = sum_cos / cpu_toks;
    const float mad = max_abs_diff(cpu_out1.data(), gpu_out1.data(), cpu_out1.size());
    std::printf("[INFO] real_audio chunk1: tokens=%d dim=%d cpu=%.2f ms %s=%.2f ms min_cos=%.6f mean_cos=%.6f max_abs=%.5f\n",
                cpu_toks, out_dim, cpu_ms, bname, gpu_ms, min_cos, mean_cos, mad);
    std::fflush(stdout);
    CHECK(min_cos >= 0.9995 && mean_cos >= 0.99995, "AudioWhisper CPU vs GPU parity below threshold");

    // Chunk 2 streaming KV parity (when chunk fits twice inside 30s)
    if (cpu_m.kv_len() * 2 <= cpu_m.config().n_audio_ctx) {
        int c2_toks = 0, g2_toks = 0;
        CHECK(cpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), cpu_out2, c2_toks, err), err.c_str());
        CHECK(gpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), gpu_out2, g2_toks, err), err.c_str());
        double min_cos2 = 1.0, sum_cos2 = 0.0;
        for (int t = 0; t < c2_toks; ++t) {
            const double c = cosine_sim(cpu_out2.data() + static_cast<size_t>(t) * out_dim,
                                        gpu_out2.data() + static_cast<size_t>(t) * out_dim,
                                        static_cast<size_t>(out_dim));
            if (c < min_cos2) min_cos2 = c;
            sum_cos2 += c;
        }
        const double mean_cos2 = sum_cos2 / c2_toks;
        std::printf("[INFO] real_audio chunk2 (kv_len=%d): min_cos=%.6f mean_cos=%.6f\n", gpu_m.kv_len(), min_cos2, mean_cos2);
        std::fflush(stdout);
        CHECK(min_cos2 >= 0.9995 && mean_cos2 >= 0.9999, "AudioWhisper streaming chunk 2 CPU vs GPU parity below threshold");
    }

    // Reset reproducibility check
    gpu_m.reset();
    std::vector<float> gpu_again;
    int gpu_again_toks = 0;
    CHECK(gpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), gpu_again, gpu_again_toks, err), err.c_str());
    CHECK(max_abs_diff(gpu_out1.data(), gpu_again.data(), gpu_out1.size()) < 1e-5f,
          "AudioWhisper GPU reset reproducibility failed");

    std::printf("[PASS] test_real_audio_parity (%s)\n", bname);
    std::fflush(stdout);
    return true;
}

bool test_real_tts_parity(const std::string& tts_gguf, const std::string& proj_gguf) {
    strata_omni::TtsLlama cpu_t;
    std::string err;
    CHECK(cpu_t.load(tts_gguf, proj_gguf, false, err), ("TtsLlama CPU load failed: " + err).c_str());

    const auto& cfg = cpu_t.config();
    const int n_tok = 4;
    const int max_steps = 25;
    const int32_t tok_ids[4] = {100, 200, 300, 400};
    std::vector<float> hidden(static_cast<size_t>(n_tok) * cfg.llm_hidden_dim);
    std::mt19937_64 h_rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : hidden) v = nd(h_rng);

    strata_omni::TtsSampleParams greedy;
    greedy.temp = 0.0f;

    strata_omni::TtsStepResult cpu_res;
    const auto t_c0 = Clock::now();
    CHECK(cpu_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, cpu_res, err, true),
          ("TtsLlama CPU step failed: " + err).c_str());
    const double cpu_ms = elapsed_ms(t_c0);

    if (!strata_omni::TtsLlama::metal_available() && !strata_omni::TtsLlama::cuda_available()) {
        std::printf("[PASS] real_tts (CPU only: codes=%zu, eos=%d, %.2f ms)\n",
                    cpu_res.codes.size(), cpu_res.hit_eos ? 1 : 0, cpu_ms);
        std::fflush(stdout);
        return true;
    }

    const bool use_cuda = !strata_omni::TtsLlama::metal_available();
    const char* bname = use_cuda ? "cuda" : "metal";
    size_t vram_free_before = 0, vram_total = 0, vram_free_after = 0;
    if (use_cuda) (void)strata_omni::omni_cuda_mem_info(vram_free_before, vram_total);

    strata_omni::TtsLlama gpu_t;
    const bool loaded_ok = use_cuda ? gpu_t.load_cuda(tts_gguf, proj_gguf, err)
                                    : gpu_t.load(tts_gguf, proj_gguf, true, err);
    CHECK(loaded_ok, (std::string("TtsLlama ") + bname + " load failed: " + err).c_str());

    // Warmup + reset for steady-state timing
    strata_omni::TtsStepResult gpu_warm, gpu_res, gpu_res2;
    CHECK(gpu_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, gpu_warm, err, false),
          (std::string("TtsLlama ") + bname + " warmup failed: " + err).c_str());
    gpu_t.reset();

    if (use_cuda) {
        (void)strata_omni::omni_cuda_mem_info(vram_free_after, vram_total);
        const long long vram_delta = static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after);
        std::printf("[INFO] real_tts cuda vram_delta=%lld B (alloc_bytes=%zu B, total=%zu B)\n",
                    vram_delta, gpu_t.gpu_alloc_bytes(), vram_total);
        std::fflush(stdout);
    } else {
        std::printf("[INFO] real_tts metal alloc_bytes=%zu B\n", gpu_t.gpu_alloc_bytes());
        std::fflush(stdout);
    }

    const auto t_m0 = Clock::now();
    CHECK(gpu_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, gpu_res, err, true),
          (std::string("TtsLlama ") + bname + " step failed: " + err).c_str());
    const double gpu_ms = elapsed_ms(t_m0);

    const size_t min_steps = std::min(cpu_res.step_logits.size(), gpu_res.step_logits.size());
    double min_cos = 1.0, sum_cos = 0.0;
    for (size_t s = 0; s < min_steps; ++s) {
        const double c = cosine_sim(cpu_res.step_logits[s].data(),
                                    gpu_res.step_logits[s].data(),
                                    static_cast<size_t>(cfg.audio_vocab));
        if (c < min_cos) min_cos = c;
        sum_cos += c;
    }
    const double mean_cos = (min_steps == 0) ? 1.0 : (sum_cos / min_steps);

    size_t matched = 0;
    const size_t min_len = std::min(cpu_res.codes.size(), gpu_res.codes.size());
    for (size_t i = 0; i < min_len; ++i) {
        if (cpu_res.codes[i] == gpu_res.codes[i]) ++matched;
    }
    std::printf("[INFO] real_tts (steps=%zu/%zu, eos=%d/%d): cpu=%.2f ms %s=%.2f ms min_cos=%.6f mean_cos=%.6f codes_match=%zu/%zu\n",
                cpu_res.step_logits.size(), gpu_res.step_logits.size(),
                cpu_res.hit_eos ? 1 : 0, gpu_res.hit_eos ? 1 : 0,
                cpu_ms, bname, gpu_ms, min_cos, mean_cos, matched, cpu_res.codes.size());
    std::fflush(stdout);

    CHECK(gpu_res.step_logits.size() == cpu_res.step_logits.size(),
          "TtsLlama CPU vs GPU generated step count mismatch");
    CHECK(min_cos >= 0.999, "TtsLlama CPU vs GPU logits min_cos < 0.999");
    CHECK(gpu_res.hit_eos == cpu_res.hit_eos && gpu_res.codes == cpu_res.codes,
          "TtsLlama CPU vs GPU greedy argmax S3 codes diverged");

    // TTS_RESET reproducibility check
    gpu_t.reset();
    CHECK(gpu_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, gpu_res2, err, true),
          (std::string("TtsLlama ") + bname + " post-reset step failed: " + err).c_str());
    CHECK(gpu_res2.codes == gpu_res.codes && gpu_res2.hit_eos == gpu_res.hit_eos,
          "TtsLlama GPU reset reproducibility codes mismatch");
    for (size_t s = 0; s < gpu_res.step_logits.size(); ++s) {
        CHECK(max_abs_diff(gpu_res.step_logits[s].data(), gpu_res2.step_logits[s].data(),
                           static_cast<size_t>(cfg.audio_vocab)) < 1e-5f,
              "TtsLlama GPU reset reproducibility logits mismatch");
    }

    // Real-weight M > 16 prefill check (exercises cuBLAS FP16-activation branch on CUDA)
    {
        const int n_tok_p = 20;
        const int max_steps_p = 5;
        std::vector<int32_t> tok_ids_p(static_cast<size_t>(n_tok_p));
        for (int i = 0; i < n_tok_p; ++i) {
            tok_ids_p[static_cast<size_t>(i)] = (i * 37 + 100) % cfg.text_vocab;
        }
        std::vector<float> hidden_p(static_cast<size_t>(n_tok_p) * cfg.llm_hidden_dim);
        std::mt19937_64 hp_rng(2027);
        std::normal_distribution<float> hp_nd(0.0f, 1.0f);
        for (float& v : hidden_p) v = hp_nd(hp_rng);

        strata_omni::TtsStepResult cpu_p, gpu_p_warm, gpu_p;
        cpu_t.reset();
        const auto tp_c0 = Clock::now();
        CHECK(cpu_t.step(tok_ids_p.data(), hidden_p.data(), n_tok_p, max_steps_p, greedy, cpu_p, err, true),
              ("TtsLlama CPU M=21 prefill step failed: " + err).c_str());
        const double cpu_p_ms = elapsed_ms(tp_c0);

        gpu_t.reset();
        CHECK(gpu_t.step(tok_ids_p.data(), hidden_p.data(), n_tok_p, max_steps_p, greedy, gpu_p_warm, err, false),
              (std::string("TtsLlama ") + bname + " M=21 warmup failed: " + err).c_str());
        gpu_t.reset();
        const auto tp_g0 = Clock::now();
        CHECK(gpu_t.step(tok_ids_p.data(), hidden_p.data(), n_tok_p, max_steps_p, greedy, gpu_p, err, true),
              (std::string("TtsLlama ") + bname + " M=21 prefill step failed: " + err).c_str());
        const double gpu_p_ms = elapsed_ms(tp_g0);

        const size_t min_sp = std::min(cpu_p.step_logits.size(), gpu_p.step_logits.size());
        double min_cosp = 1.0, sum_cosp = 0.0;
        for (size_t s = 0; s < min_sp; ++s) {
            const double c = cosine_sim(cpu_p.step_logits[s].data(),
                                        gpu_p.step_logits[s].data(),
                                        static_cast<size_t>(cfg.audio_vocab));
            if (c < min_cosp) min_cosp = c;
            sum_cosp += c;
        }
        const double mean_cosp = (min_sp == 0) ? 1.0 : (sum_cosp / min_sp);
        size_t matched_p = 0;
        const size_t min_lp = std::min(cpu_p.codes.size(), gpu_p.codes.size());
        for (size_t i = 0; i < min_lp; ++i) {
            if (cpu_p.codes[i] == gpu_p.codes[i]) ++matched_p;
        }
        std::printf("[INFO] real_tts_prefill_m21 (steps=%zu/%zu, eos=%d/%d): cpu=%.2f ms %s=%.2f ms min_cos=%.6f mean_cos=%.6f codes_match=%zu/%zu\n",
                    cpu_p.step_logits.size(), gpu_p.step_logits.size(),
                    cpu_p.hit_eos ? 1 : 0, gpu_p.hit_eos ? 1 : 0,
                    cpu_p_ms, bname, gpu_p_ms, min_cosp, mean_cosp, matched_p, cpu_p.codes.size());
        std::fflush(stdout);

        CHECK(gpu_p.step_logits.size() == cpu_p.step_logits.size(),
              "TtsLlama CPU vs GPU M=21 step count mismatch");
        CHECK(min_cosp >= 0.999, "TtsLlama CPU vs GPU M=21 logits min_cos < 0.999");
        CHECK(gpu_p.hit_eos == cpu_p.hit_eos && gpu_p.codes == cpu_p.codes,
              "TtsLlama CPU vs GPU M=21 greedy argmax S3 codes diverged");
    }

    std::printf("[PASS] test_real_tts_parity (%s, reset reproducible + M=21 prefill)\n", bname);
    std::fflush(stdout);
    return true;
}

struct MiniGgufKvU32 {
    std::string key;
    uint32_t val;
};

struct MiniGgufKvF32Arr {
    std::string key;
    std::vector<float> vals;
};

struct MiniGgufTensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type = 0;  // 0 = F32, 1 = F16
};

uint16_t test_f32_to_f16_bits(float f) {
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (abs_x < 0x38800000u) return static_cast<uint16_t>(sign);
    const uint32_t exp = (abs_x >> 23) - 127u + 15u;
    const uint32_t man = abs_x & 0x007fffffu;
    uint32_t mant = man >> 13;
    const uint32_t rem = man & 0x00001fffu;
    if (rem > 0x00001000u || (rem == 0x00001000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) return static_cast<uint16_t>(sign | ((exp + 1u) << 10));
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

bool write_minimal_gguf(const std::string& path,
                        const std::vector<MiniGgufKvU32>& u32s,
                        const std::vector<MiniGgufKvF32Arr>& arrs,
                        const std::vector<MiniGgufTensor>& tensors,
                        uint64_t fill_seed = 0) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto w = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto w_u32 = [&](uint32_t v) { return w(&v, 4); };
    auto w_u64 = [&](uint64_t v) { return w(&v, 8); };
    auto w_str = [&](const std::string& s) {
        return w_u64(static_cast<uint64_t>(s.size())) && (s.empty() || w(s.data(), s.size()));
    };

    bool ok = w("GGUF", 4) && w_u32(3u) &&
              w_u64(static_cast<uint64_t>(tensors.size())) &&
              w_u64(static_cast<uint64_t>(u32s.size() + arrs.size()));
    for (const auto& kv : u32s) {
        ok = ok && w_str(kv.key) && w_u32(4u) && w_u32(kv.val);  // GV_UINT32 = 4
    }
    for (const auto& kv : arrs) {
        ok = ok && w_str(kv.key) && w_u32(9u) && w_u32(6u) &&  // GV_ARRAY = 9, GV_FLOAT32 = 6
             w_u64(static_cast<uint64_t>(kv.vals.size())) &&
             (kv.vals.empty() || w(kv.vals.data(), kv.vals.size() * sizeof(float)));
    }
    uint64_t data_off = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        offsets.push_back(data_off);
        ok = ok && w_str(t.name) && w_u32(static_cast<uint32_t>(t.ne.size()));
        uint64_t nelem = 1;
        for (uint64_t d : t.ne) {
            ok = ok && w_u64(d);
            nelem *= d;
        }
        const uint64_t elem_sz = (t.type == 1u) ? 2ull : 4ull;
        const uint64_t nbytes = nelem * elem_sz;
        ok = ok && w_u32(t.type) && w_u64(data_off);
        data_off = (data_off + nbytes + 31ull) & ~31ull;
    }
    const long pos = std::ftell(f);
    if (pos < 0) ok = false;
    if (ok) {
        const size_t pad = (32u - (static_cast<size_t>(pos) % 32u)) % 32u;
        std::vector<uint8_t> payload(pad + static_cast<size_t>(data_off), 0u);
        if (fill_seed != 0) {
            std::mt19937_64 rng(fill_seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (size_t i = 0; i < tensors.size(); ++i) {
                const auto& t = tensors[i];
                uint64_t nelem = 1;
                for (uint64_t d : t.ne) nelem *= d;
                const bool is_ln_w = (t.name.find("ln") != std::string::npos &&
                                      t.name.find(".weight") != std::string::npos);
                const bool is_kbias = (t.name.find("key.bias") != std::string::npos);
                const float base = is_ln_w ? 1.0f : 0.0f;
                const float scale = is_kbias ? 0.5f : (is_ln_w ? 0.05f : 0.08f);
                uint8_t* dst = payload.data() + pad + static_cast<size_t>(offsets[i]);
                if (t.type == 1u) {
                    for (uint64_t k = 0; k < nelem; ++k) {
                        const uint16_t h = test_f32_to_f16_bits(base + nd(rng) * scale);
                        std::memcpy(dst + k * 2u, &h, 2u);
                    }
                } else {
                    for (uint64_t k = 0; k < nelem; ++k) {
                        const float v = base + nd(rng) * scale;
                        std::memcpy(dst + k * 4u, &v, 4u);
                    }
                }
            }
        }
        if (!payload.empty()) ok = w(payload.data(), payload.size());
    }
    const int rc = std::fclose(f);
    return ok && rc == 0;
}

bool test_malformed_gguf_rejection() {
    const std::string pid = std::to_string(OMNI_GETPID());
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string p = (tmp_dir / ("strata_omni_malformed_" + pid + ".gguf")).string();
    struct RemoveGuard {
        std::string path;
        ~RemoveGuard() { std::remove(path.c_str()); }
    } guard{p};

    const std::vector<float> filters_80x201(80u * 201u, 0.0f);
    const std::vector<MiniGgufTensor> audio_base_tensors = {
        {"encoder.conv1.weight", {3, 80, 64}, 1},
        {"encoder.conv1.bias", {64}, 0},
        {"encoder.conv2.weight", {3, 64, 64}, 1},
        {"encoder.conv2.bias", {64}, 0},
        {"encoder.positional_embedding", {64, 1500}, 0},
        {"audio_projector.linear1.weight", {64, 64}, 1},
        {"audio_projector.linear1.bias", {64}, 0},
        {"audio_projector.linear2.weight", {64, 64}, 1},
        {"audio_projector.linear2.bias", {64}, 0},
    };

    // 1. Audio GGUF with n_heads = 0 (must not divide-by-zero)
    {
        CHECK(write_minimal_gguf(p,
                                 {{"d_model", 64}, {"encoder_layers", 1}, {"encoder_attention_heads", 0},
                                  {"encoder_ffn_dim", 128}, {"n_mel", 80}, {"n_fft", 201}, {"audio_pool_step", 5}},
                                 {{"filters", filters_80x201}}, audio_base_tensors),
              "failed writing malformed audio gguf (n_heads=0)");
        strata_omni::AudioWhisper aw;
        std::string err;
        CHECK(!aw.load(p, false, err) && !err.empty(), "AudioWhisper::load must reject n_heads=0");
    }

    // 2. Audio GGUF with pool_step = 0 (must not divide-by-zero)
    {
        CHECK(write_minimal_gguf(p,
                                 {{"d_model", 64}, {"encoder_layers", 1}, {"encoder_attention_heads", 4},
                                  {"encoder_ffn_dim", 128}, {"n_mel", 80}, {"n_fft", 201}, {"audio_pool_step", 0}},
                                 {{"filters", filters_80x201}}, audio_base_tensors),
              "failed writing malformed audio gguf (pool_step=0)");
        strata_omni::AudioWhisper aw;
        std::string err;
        CHECK(!aw.load(p, false, err) && !err.empty(), "AudioWhisper::load must reject pool_step=0");
    }

    // 3. Audio GGUF where metadata n_mel=80 matches filters(80*201), but conv1.weight has ne[1]=160 (OOB guard)
    {
        std::vector<MiniGgufTensor> bad_conv = audio_base_tensors;
        bad_conv[0].ne = {3, 160, 64};
        CHECK(write_minimal_gguf(p,
                                 {{"d_model", 64}, {"encoder_layers", 1}, {"encoder_attention_heads", 4},
                                  {"encoder_ffn_dim", 128}, {"n_mel", 80}, {"n_fft", 201}, {"audio_pool_step", 5}},
                                 {{"filters", filters_80x201}}, bad_conv),
              "failed writing malformed audio gguf (filters vs conv1 n_mel mismatch)");
        strata_omni::AudioWhisper aw;
        std::string err;
        CHECK(!aw.load(p, false, err) && !err.empty(),
              "AudioWhisper::load must reject filters vs conv1.weight n_mel mismatch");
    }

    // 4. Audio GGUF with uint32 overflow (>= 2^31) in encoder_layers
    {
        CHECK(write_minimal_gguf(p,
                                 {{"d_model", 64}, {"encoder_layers", 0xFFFFFFFFu}, {"encoder_attention_heads", 4},
                                  {"encoder_ffn_dim", 128}, {"n_mel", 80}, {"n_fft", 201}, {"audio_pool_step", 5}},
                                 {{"filters", filters_80x201}}, audio_base_tensors),
              "failed writing malformed audio gguf (layers overflow)");
        strata_omni::AudioWhisper aw;
        std::string err;
        CHECK(!aw.load(p, false, err) && !err.empty(), "AudioWhisper::load must reject uint32 layers overflow");
    }

    const std::vector<MiniGgufTensor> tts_base_tensors = {
        {"emb_text.weight", {64, 256}, 1},
        {"emb_code.0.weight", {64, 128}, 1},
        {"head_code.0.weight", {64, 128}, 1},
        {"output_norm.weight", {64}, 0},
        {"blk.0.attn_k.weight", {64, 64}, 1},
        {"blk.0.ffn_gate.weight", {64, 128}, 1},
    };

    // 5. TTS GGUF with n_ctx = 0
    {
        CHECK(write_minimal_gguf(p,
                                 {{"llama.block_count", 1}, {"llama.embedding_length", 64},
                                  {"llama.feed_forward_length", 128}, {"llama.attention.head_count", 4},
                                  {"llama.attention.head_count_kv", 4}, {"llama.context_length", 0}},
                                 {}, tts_base_tensors),
              "failed writing malformed tts gguf (n_ctx=0)");
        strata_omni::TtsLlama tl;
        std::string err;
        CHECK(!tl.load(p, "", false, err) && !err.empty(), "TtsLlama::load must reject n_ctx=0");
    }

    // 6. TTS GGUF with n_kv_head = 0
    {
        CHECK(write_minimal_gguf(p,
                                 {{"llama.block_count", 1}, {"llama.embedding_length", 64},
                                  {"llama.feed_forward_length", 128}, {"llama.attention.head_count", 4},
                                  {"llama.attention.head_count_kv", 0}, {"llama.context_length", 256}},
                                 {}, tts_base_tensors),
              "failed writing malformed tts gguf (n_kv_head=0)");
        strata_omni::TtsLlama tl;
        std::string err;
        CHECK(!tl.load(p, "", false, err) && !err.empty(), "TtsLlama::load must reject n_kv_head=0");
    }

    // 7. TTS GGUF with n_head = 0 and uint32 block_count overflow
    {
        CHECK(write_minimal_gguf(p,
                                 {{"llama.block_count", 1}, {"llama.embedding_length", 64},
                                  {"llama.feed_forward_length", 128}, {"llama.attention.head_count", 0},
                                  {"llama.attention.head_count_kv", 4}, {"llama.context_length", 256}},
                                 {}, tts_base_tensors),
              "failed writing malformed tts gguf (n_head=0)");
        strata_omni::TtsLlama tl;
        std::string err;
        CHECK(!tl.load(p, "", false, err) && !err.empty(), "TtsLlama::load must reject n_head=0");
    }
    {
        CHECK(write_minimal_gguf(p,
                                 {{"llama.block_count", 0xFFFFFFFFu}, {"llama.embedding_length", 64},
                                  {"llama.feed_forward_length", 128}, {"llama.attention.head_count", 4},
                                  {"llama.attention.head_count_kv", 4}, {"llama.context_length", 256}},
                                 {}, tts_base_tensors),
              "failed writing malformed tts gguf (block_count overflow)");
        strata_omni::TtsLlama tl;
        std::string err;
        CHECK(!tl.load(p, "", false, err) && !err.empty(), "TtsLlama::load must reject uint32 block_count overflow");
    }

    std::printf("[PASS] test_malformed_gguf_rejection (8 malformed audio/tts GGUF cases cleanly rejected)\n");
    std::fflush(stdout);
    return true;
}

bool test_whisper_cuda_kbias_gguf() {
    if (!strata_omni::AudioWhisper::cuda_available()) return true;
    const std::string pid = std::to_string(OMNI_GETPID());
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string p = (tmp_dir / ("strata_omni_kbias_" + pid + ".gguf")).string();
    struct RemoveGuard {
        std::string path;
        ~RemoveGuard() { std::remove(path.c_str()); }
    } guard{p};

    const std::vector<float> filters_80x201 = make_test_mel_filters(80, 201);
    const std::vector<MiniGgufTensor> tensors = {
        {"encoder.conv1.weight", {3, 80, 64}, 1},
        {"encoder.conv1.bias", {64}, 0},
        {"encoder.conv2.weight", {3, 64, 64}, 1},
        {"encoder.conv2.bias", {64}, 0},
        {"encoder.positional_embedding", {64, 1500}, 0},
        {"encoder.blocks.0.attn_ln.weight", {64}, 0},
        {"encoder.blocks.0.attn_ln.bias", {64}, 0},
        {"encoder.blocks.0.attn.query.weight", {64, 64}, 1},
        {"encoder.blocks.0.attn.query.bias", {64}, 0},
        {"encoder.blocks.0.attn.key.weight", {64, 64}, 1},
        {"encoder.blocks.0.attn.key.bias", {64}, 0},
        {"encoder.blocks.0.attn.value.weight", {64, 64}, 1},
        {"encoder.blocks.0.attn.value.bias", {64}, 0},
        {"encoder.blocks.0.attn.out.weight", {64, 64}, 1},
        {"encoder.blocks.0.attn.out.bias", {64}, 0},
        {"encoder.blocks.0.mlp_ln.weight", {64}, 0},
        {"encoder.blocks.0.mlp_ln.bias", {64}, 0},
        {"encoder.blocks.0.mlp.0.weight", {64, 128}, 1},
        {"encoder.blocks.0.mlp.0.bias", {128}, 0},
        {"encoder.blocks.0.mlp.2.weight", {128, 64}, 1},
        {"encoder.blocks.0.mlp.2.bias", {64}, 0},
        {"encoder.ln_post.weight", {64}, 0},
        {"encoder.ln_post.bias", {64}, 0},
        {"audio_projector.linear1.weight", {64, 64}, 1},
        {"audio_projector.linear1.bias", {64}, 0},
        {"audio_projector.linear2.weight", {64, 64}, 1},
        {"audio_projector.linear2.bias", {64}, 0},
    };
    CHECK(write_minimal_gguf(p,
                             {{"d_model", 64}, {"encoder_layers", 1}, {"encoder_attention_heads", 4},
                              {"encoder_ffn_dim", 128}, {"n_mel", 80}, {"n_fft", 201}, {"audio_pool_step", 5}},
                             {{"filters", filters_80x201}}, tensors, 424242ULL),
          "failed writing k_bias audio gguf");
    strata_omni::AudioWhisper aw_cpu, aw_cu;
    std::string err;
    CHECK(aw_cpu.load(p, false, err), ("AudioWhisper::load CPU with k_bias failed: " + err).c_str());
    CHECK(aw_cu.load_cuda(p, err), ("AudioWhisper::load_cuda with k_bias failed: " + err).c_str());
    const auto pcm = make_speech_like_pcm(16000);
    std::vector<float> out_cpu, out_cu;
    int nc = 0, ng = 0;
    CHECK(aw_cpu.encode(pcm.data(), static_cast<int>(pcm.size()), out_cpu, nc, err),
          ("AudioWhisper CPU k_bias encode failed: " + err).c_str());
    CHECK(aw_cu.encode(pcm.data(), static_cast<int>(pcm.size()), out_cu, ng, err),
          ("AudioWhisper CUDA k_bias encode failed: " + err).c_str());
    CHECK(nc == 10 && ng == 10 && out_cpu.size() == 10u * 64u && out_cu.size() == 10u * 64u,
          "k_bias output shape mismatch");
    double norm_sq = 0.0;
    for (size_t i = 0; i < out_cu.size(); ++i) {
        CHECK(std::isfinite(out_cpu[i]) && std::isfinite(out_cu[i]), "k_bias output contains NaN/Inf");
        norm_sq += static_cast<double>(out_cu[i]) * out_cu[i];
    }
    CHECK(norm_sq > 1e-4, "k_bias output unexpectedly near zero");
    double min_cos = 1.0;
    for (int t = 0; t < nc; ++t) {
        const double c = cosine_sim(out_cpu.data() + static_cast<size_t>(t) * 64u,
                                    out_cu.data() + static_cast<size_t>(t) * 64u,
                                    64u);
        if (c < min_cos) min_cos = c;
    }
    const float mad = max_abs_diff(out_cpu.data(), out_cu.data(), out_cpu.size());
    CHECK(min_cos >= 0.9999, "AudioWhisper CUDA k_bias GGUF CPU vs CUDA min_cos < 0.9999");
    std::printf("[PASS] test_whisper_cuda_kbias_gguf (has_k_bias=true non-zero, min_cos=%.6f max_abs=%.6f)\n",
                min_cos, mad);
    std::fflush(stdout);
    return true;
}

bool test_t2w_malformed_rejection() {
    const std::string pid = std::to_string(OMNI_GETPID());
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string p_bad = (tmp_dir / ("strata_omni_t2w_bad_" + pid + ".gguf")).string();
    const std::string p_pcm = (tmp_dir / ("strata_omni_t2w_pcm_" + pid + ".pcm16")).string();
    const std::string p_empty = (tmp_dir / ("strata_omni_t2w_empty_" + pid + ".pcm16")).string();
    struct RemoveGuard {
        std::vector<std::string> paths;
        ~RemoveGuard() {
            for (const auto& s : paths) std::remove(s.c_str());
        }
    } guard{{p_bad, p_pcm, p_empty}};

    // 1. Malformed encoder.gguf (bad embed.weight shape / missing tensors)
    {
        CHECK(write_minimal_gguf(p_bad, {{"vocab_size", 6561}}, {}, {{"embed.weight", {16, 16}, 0}}),
              "failed writing malformed t2w encoder gguf");
        strata_omni::T2wConformer conf;
        std::string err;
        CHECK(!conf.load(p_bad, p_bad, p_bad, err) && !err.empty(),
              "T2wConformer::load must reject malformed encoder gguf");
    }

    // 2. Malformed flow_matching.gguf (missing DiT weights / wrong dims)
    {
        CHECK(write_minimal_gguf(p_bad, {}, {}, {{"input_embed.proj.weight", {16, 16}, 0}}),
              "failed writing malformed t2w dit gguf");
        strata_omni::T2wDit dit;
        std::string err;
        CHECK(!dit.load(p_bad, false, err) && !err.empty(),
              "T2wDit::load must reject malformed flow_matching gguf");
    }

    // 3. Malformed causal_hift.gguf (missing metadata / invalid conv_pre.weight dims)
    {
        CHECK(write_minimal_gguf(p_bad, {}, {}, {{"conv_pre.weight", {3, 16, 16}, 0}}),
              "failed writing malformed t2w hift gguf");
        strata_omni::T2wHift hift;
        std::string err;
        CHECK(!hift.load(p_bad, err) && !err.empty(),
              "T2wHift::load must reject malformed causal_hift gguf");
    }

    // 4. Token2Wav::load on incomplete / missing directory + invalid temperature guard
    {
        strata_omni::Token2Wav t2w;
        std::string err;
        const std::string missing_dir = (tmp_dir / ("strata_omni_nonexistent_" + pid)).string();
        CHECK(!t2w.load(missing_dir, false, err) && !err.empty(),
              "Token2Wav::load must reject nonexistent directory");
        std::vector<float> dummy_pcm;
        CHECK(!t2w.feed_unit(nullptr, 0, true, false, dummy_pcm, err, nullptr, -0.5f) &&
                  err.find("temperature") != std::string::npos,
              "Token2Wav::feed_unit must reject negative temperature");
        CHECK(!t2w.feed_unit(nullptr, 0, true, false, dummy_pcm, err, nullptr,
                             std::numeric_limits<float>::quiet_NaN()) &&
                  err.find("temperature") != std::string::npos,
              "Token2Wav::feed_unit must reject NaN temperature");
    }

    // 5. write_pcm16_file empty (0 bytes) + clipping + NaN->0 round-trip
    {
        std::string err;
        const std::vector<float> empty_pcm;
        CHECK(strata_omni::write_pcm16_file(p_empty, empty_pcm, err),
              ("write_pcm16_file empty failed: " + err).c_str());
        std::FILE* ef = std::fopen(p_empty.c_str(), "rb");
        CHECK(ef != nullptr, "empty pcm16 file was not created");
        std::fseek(ef, 0, SEEK_END);
        const long esz = std::ftell(ef);
        std::fclose(ef);
        CHECK(esz == 0, "empty pcm16 file must be 0 bytes");

        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> vals = {0.0f, 1.5f, -1.5f, nan_v, 0.5f};
        CHECK(strata_omni::write_pcm16_file(p_pcm, vals, err),
              ("write_pcm16_file failed: " + err).c_str());
        std::FILE* pf = std::fopen(p_pcm.c_str(), "rb");
        CHECK(pf != nullptr, "cannot reopen pcm16 file");
        int16_t out[5] = {};
        CHECK(std::fread(out, sizeof(int16_t), 5, pf) == 5, "short read on pcm16 file");
        std::fclose(pf);
        CHECK(out[0] == 0 && out[1] == 32767 && out[2] == -32767 && out[3] == 0 &&
                  std::abs(static_cast<int>(out[4]) - 16384) <= 1,
              "write_pcm16_file values/clipping/NaN mismatch");
    }

    std::printf("[PASS] test_t2w_malformed_rejection (encoder/dit/hift/dir rejection + pcm16 roundtrip)\n");
    return true;
}

bool test_t2w_dit_synthetic_metal_parity() {
    if (!strata_omni::T2wDit::metal_available()) return true;
    const std::string pid = std::to_string(OMNI_GETPID());
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string p_dit = (tmp_dir / ("strata_omni_synth_dit_" + pid + ".gguf")).string();
    struct RemoveGuard {
        std::string path;
        ~RemoveGuard() { std::remove(path.c_str()); }
    } guard{p_dit};

    std::vector<MiniGgufTensor> tensors = {
        {"estimator.t_embedder.mlp.0.weight", {256, 512}, 1},
        {"estimator.t_embedder.mlp.0.bias", {512}, 0},
        {"estimator.t_embedder.mlp.2.weight", {512, 512}, 1},
        {"estimator.t_embedder.mlp.2.bias", {512}, 0},
        {"estimator.in_proj.weight", {320, 512}, 1},
        {"estimator.in_proj.bias", {512}, 0},
        {"estimator.final_layer.adaLN_modulation.1.weight", {512, 1024}, 1},
        {"estimator.final_layer.adaLN_modulation.1.bias", {1024}, 0},
        {"estimator.final_layer.linear.weight", {512, 80}, 1},
        {"estimator.final_layer.linear.bias", {80}, 0},
    };
    for (int l = 0; l < 16; ++l) {
        const std::string lp = "estimator.blocks." + std::to_string(l) + ".";
        tensors.push_back({lp + "adaLN_modulation.1.weight", {512, 4608}, 1});
        tensors.push_back({lp + "adaLN_modulation.1.bias", {4608}, 0});
        tensors.push_back({lp + "attn.to_q.weight", {512, 512}, 1});
        tensors.push_back({lp + "attn.to_q.bias", {512}, 0});
        tensors.push_back({lp + "attn.to_k.weight", {512, 512}, 1});
        tensors.push_back({lp + "attn.to_k.bias", {512}, 0});
        tensors.push_back({lp + "attn.to_v.weight", {512, 512}, 1});
        tensors.push_back({lp + "attn.to_v.bias", {512}, 0});
        tensors.push_back({lp + "attn.q_norm.weight", {64}, 0});
        tensors.push_back({lp + "attn.q_norm.bias", {64}, 0});
        tensors.push_back({lp + "attn.k_norm.weight", {64}, 0});
        tensors.push_back({lp + "attn.k_norm.bias", {64}, 0});
        tensors.push_back({lp + "attn.proj.weight", {512, 512}, 1});
        tensors.push_back({lp + "attn.proj.bias", {512}, 0});
        tensors.push_back({lp + "conv.block.1.weight", {3, 512, 512}, 1});
        tensors.push_back({lp + "conv.block.1.bias", {512}, 0});
        tensors.push_back({lp + "conv.block.3.weight", {512}, 0});
        tensors.push_back({lp + "conv.block.3.bias", {512}, 0});
        tensors.push_back({lp + "conv.block.6.weight", {3, 512, 512}, 1});
        tensors.push_back({lp + "conv.block.6.bias", {512}, 0});
        tensors.push_back({lp + "mlp.fc1.weight", {512, 2048}, 1});
        tensors.push_back({lp + "mlp.fc1.bias", {2048}, 0});
        tensors.push_back({lp + "mlp.fc2.weight", {2048, 512}, 1});
        tensors.push_back({lp + "mlp.fc2.bias", {512}, 0});
    }

    // Stream synthetic F16/F32 GGUF using a prime-period precomputed tile (fast, minimal host RAM).
    {
        std::FILE* f = std::fopen(p_dit.c_str(), "wb");
        CHECK(f != nullptr, "failed creating synthetic DiT GGUF");
        auto w = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
        auto w_u32 = [&](uint32_t v) { return w(&v, 4); };
        auto w_u64 = [&](uint64_t v) { return w(&v, 8); };
        auto w_str = [&](const std::string& s) {
            return w_u64(static_cast<uint64_t>(s.size())) && (s.empty() || w(s.data(), s.size()));
        };
        bool ok = w("GGUF", 4) && w_u32(3u) &&
                  w_u64(static_cast<uint64_t>(tensors.size())) && w_u64(0ull);
        uint64_t data_off = 0;
        std::vector<uint64_t> nbytes_list;
        nbytes_list.reserve(tensors.size());
        for (const auto& t : tensors) {
            ok = ok && w_str(t.name) && w_u32(static_cast<uint32_t>(t.ne.size()));
            uint64_t nelem = 1;
            for (uint64_t d : t.ne) {
                ok = ok && w_u64(d);
                nelem *= d;
            }
            const uint64_t nb = nelem * ((t.type == 1u) ? 2ull : 4ull);
            nbytes_list.push_back(nb);
            ok = ok && w_u32(t.type) && w_u64(data_off);
            data_off = (data_off + nb + 31ull) & ~31ull;
        }
        const long pos = std::ftell(f);
        CHECK(ok && pos >= 0, "failed writing synthetic DiT GGUF header");
        const size_t pad0 = (32u - (static_cast<size_t>(pos) % 32u)) % 32u;
        const uint8_t zeros[32] = {};
        if (pad0 > 0) ok = ok && w(zeros, pad0);

        constexpr size_t kTile = 4097u;
        std::mt19937_64 rng(9001ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> tile_f16(2u * kTile);
        std::vector<float> tile_f32_w(2u * kTile);
        std::vector<float> tile_f32_ln(2u * kTile);
        for (size_t i = 0; i < kTile; ++i) {
            const float v = nd(rng) * 0.02f;
            tile_f16[i] = tile_f16[i + kTile] = test_f32_to_f16_bits(v);
            tile_f32_w[i] = tile_f32_w[i + kTile] = v;
            tile_f32_ln[i] = tile_f32_ln[i + kTile] = 1.0f + nd(rng) * 0.05f;
        }
        for (size_t ti = 0; ti < tensors.size() && ok; ++ti) {
            const auto& t = tensors[ti];
            uint64_t nelem = 1;
            for (uint64_t d : t.ne) nelem *= d;
            const size_t start = (ti * 137u) % kTile;
            const bool is_norm_w = (t.name.find("norm.weight") != std::string::npos ||
                                    t.name.find("conv.block.3.weight") != std::string::npos);
            uint64_t rem = nelem;
            size_t cur = start;
            while (rem > 0 && ok) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, kTile));
                if (t.type == 1u) {
                    ok = w(tile_f16.data() + cur, chunk * sizeof(uint16_t));
                } else if (is_norm_w) {
                    ok = w(tile_f32_ln.data() + cur, chunk * sizeof(float));
                } else {
                    ok = w(tile_f32_w.data() + cur, chunk * sizeof(float));
                }
                rem -= chunk;
                cur = (cur + chunk) % kTile;
            }
            const size_t pad = static_cast<size_t>(((nbytes_list[ti] + 31ull) & ~31ull) - nbytes_list[ti]);
            if (pad > 0) ok = ok && w(zeros, pad);
        }
        CHECK(std::fclose(f) == 0 && ok, "failed writing synthetic DiT GGUF payload");
    }

    constexpr int kPromptFrames = 16;
    constexpr int kTimesteps = 2;
    constexpr int kT = 32;
    constexpr int kNumChunks = 5;  // hist_len: 0 -> 32 -> 64 -> 96 -> 100 (ring-shift!) -> 100 (reads shifted + shifts!)
    const size_t num_slots = static_cast<size_t>(kTimesteps) * 16u;
    std::vector<float> cnn_cache(1024u * 2u * num_slots * 2u);
    std::vector<float> att_cache(128u * static_cast<size_t>(kPromptFrames) * num_slots * 8u * 2u);
    std::mt19937_64 prng(202701ULL);
    std::normal_distribution<float> pnd(0.0f, 0.4f);
    for (float& v : cnn_cache) v = pnd(prng);
    for (float& v : att_cache) v = pnd(prng);

    std::vector<float> spk(80u);
    for (float& v : spk) v = pnd(prng);
    std::vector<std::vector<float>> mus(kNumChunks, std::vector<float>(static_cast<size_t>(kT) * 80u));
    std::vector<std::vector<float>> noises(kNumChunks, std::vector<float>(static_cast<size_t>(kT) * 80u));
    for (int c = 0; c < kNumChunks; ++c) {
        for (float& v : mus[static_cast<size_t>(c)]) v = pnd(prng);
        for (float& v : noises[static_cast<size_t>(c)]) v = pnd(prng);
    }

    strata_omni::T2wDit cpu_dit, mtl_dit;
    std::string err;
    CHECK(cpu_dit.load(p_dit, /*use_metal=*/false, err), ("synthetic T2wDit CPU load failed: " + err).c_str());
    CHECK(mtl_dit.load(p_dit, /*use_metal=*/true, err), ("synthetic T2wDit Metal load failed: " + err).c_str());
    CHECK(mtl_dit.using_metal() && mtl_dit.gpu_alloc_bytes() > 0u, "synthetic T2wDit Metal state invalid");

    const size_t alloc_before_prompt = mtl_dit.gpu_alloc_bytes();
    CHECK(cpu_dit.init_prompt_cache(cnn_cache.data(), cnn_cache.size(),
                                    att_cache.data(), att_cache.size(),
                                    kPromptFrames, kTimesteps, err),
          ("synthetic T2wDit CPU init_prompt_cache failed: " + err).c_str());
    CHECK(mtl_dit.init_prompt_cache(cnn_cache.data(), cnn_cache.size(),
                                    att_cache.data(), att_cache.size(),
                                    kPromptFrames, kTimesteps, err),
          ("synthetic T2wDit Metal init_prompt_cache failed: " + err).c_str());
    const size_t alloc_after_prompt = mtl_dit.gpu_alloc_bytes();
    // Verify FP16 att_cache allocation size (2 bytes/elem instead of 4 bytes/elem).
    const size_t expected_att_f16_bytes = num_slots * 16u * static_cast<size_t>(kPromptFrames + 100) * 128u * 2u;
    const size_t prompt_delta = alloc_after_prompt - alloc_before_prompt;
    CHECK(prompt_delta > expected_att_f16_bytes && prompt_delta < expected_att_f16_bytes * 2u,
          "T2wDit Metal prompt cache allocation is not FP16-sized");

    std::vector<float> mtl_c0, mtl_c0_reset;
    double min_chunk_cos = 1.0;
    for (int c = 0; c < kNumChunks; ++c) {
        std::vector<float> cpu_out, mtl_out;
        CHECK(cpu_dit.run_chunk(mus[static_cast<size_t>(c)].data(), kT, spk.data(), 1.0f,
                                cpu_out, err, noises[static_cast<size_t>(c)].data()),
              ("synthetic T2wDit CPU chunk failed: " + err).c_str());
        CHECK(mtl_dit.run_chunk(mus[static_cast<size_t>(c)].data(), kT, spk.data(), 1.0f,
                                mtl_out, err, noises[static_cast<size_t>(c)].data()),
              ("synthetic T2wDit Metal chunk failed: " + err).c_str());
        const double cs = cosine_sim(cpu_out.data(), mtl_out.data(), cpu_out.size());
        if (cs < min_chunk_cos) min_chunk_cos = cs;
        CHECK(cs >= 0.9999, "synthetic T2wDit Metal chunk (incl. FP16 ring-shift) CPU vs Metal cosine < 0.9999");
        if (c == 0) mtl_c0 = std::move(mtl_out);
    }
    CHECK(mtl_dit.current_cache_frames() == kPromptFrames + 100,
          "T2wDit Metal must saturate kHistoryFrames=100 to exercise ring-shift path");

    mtl_dit.reset_to_prompt(42u);
    CHECK(mtl_dit.run_chunk(mus[0].data(), kT, spk.data(), 1.0f, mtl_c0_reset, err, noises[0].data()),
          ("synthetic T2wDit Metal reset chunk 0 failed: " + err).c_str());
    const float reset_diff = max_abs_diff(mtl_c0.data(), mtl_c0_reset.data(), mtl_c0.size());
    CHECK(reset_diff < 1e-5f, "synthetic T2wDit Metal reset_to_prompt reproducibility failed");

    std::printf("[PASS] test_t2w_dit_synthetic_metal_parity (chunks=%d T=%d min_cos=%.6f reset_diff=%.6f alloc=%zu B prompt_delta=%zu B)\n",
                kNumChunks, kT, min_chunk_cos, reset_diff, alloc_after_prompt, prompt_delta);
    std::fflush(stdout);
    return true;
}

static constexpr int32_t kOfficialT2wTokens[94] = {
    1493, 4299, 4218, 2049, 528,  2752, 4850, 4569, 4575, 6372, 2127, 4068, 2312, 4993, 4769, 2300,
    226,  2175, 2160, 2152, 6311, 6065, 4859, 5102, 4615, 6534, 6426, 1763, 2249, 2209, 5938, 1725,
    6048, 3816, 6058, 958,  63,   4460, 5914, 2379, 735,  5319, 4593, 2328, 890,  35,   751,  1483,
    1484, 1483, 2112, 303,  4753, 2301, 5507, 5588, 5261, 5744, 5501, 2341, 2001, 2252, 2344, 1860,
    2031, 414,  4366, 4366, 6059, 5300, 4814, 5092, 5100, 1923, 3054, 4320, 4296, 2148, 4371, 5831,
    5084, 5027, 4946, 4946, 2678, 575,  575,  521,  518,  638,  1367, 2804, 3402, 4299,
};

bool test_real_t2w_conformer_parity(const std::string& t2w_dir) {
    if (!strata_omni::T2wConformer::cuda_available()) return true;
    const std::filesystem::path dir(t2w_dir);
    const std::string enc_path = (dir / "encoder.gguf").string();
    const std::string extra_path = (dir / "flow_extra.gguf").string();
    const std::string cache_path = (dir / "prompt_cache.gguf").string();
    std::string err;

    strata_omni::T2wConformer cpu_conf;
    CHECK(cpu_conf.load(enc_path, extra_path, cache_path, err),
          ("T2wConformer CPU load failed: " + err).c_str());

    size_t vram_free_before = 0, vram_total = 0, vram_free_after = 0;
    (void)strata_omni::omni_cuda_mem_info(vram_free_before, vram_total);

    strata_omni::T2wConformer cu_conf;
    CHECK(cu_conf.load_cuda(enc_path, extra_path, cache_path, err),
          ("T2wConformer CUDA load failed: " + err).c_str());
    CHECK(cu_conf.using_cuda() && cu_conf.gpu_alloc_bytes() > 0u,
          "T2wConformer CUDA state invalid");
    (void)strata_omni::omni_cuda_mem_info(vram_free_after, vram_total);
    const long long vram_delta =
        static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after);

    // Warmup eager + reset so steady-state CUDA eager timing excludes first-call cuBLAS JIT/paging.
    cu_conf.set_cuda_graph_enabled(false);
    std::vector<float> warm_mu;
    int warm_frames = 0;
    CHECK(cu_conf.encode_chunk(kOfficialT2wTokens, 28, /*is_final=*/false, warm_mu, warm_frames, err),
          ("T2wConformer CUDA warmup failed: " + err).c_str());
    cu_conf.reset_to_prompt();

    struct ChunkSpec {
        int off;
        int n;
        bool is_final;
    };
    const ChunkSpec chunks[4] = {
        {0, 28, false},
        {25, 28, false},
        {50, 28, false},
        {75, 19, true},
    };
    const int prompt_mel = cpu_conf.prompt_info().prompt_frames;
    bool saw_trim = false;
    std::vector<std::vector<float>> cpu_chunks(4);
    std::vector<std::vector<float>> eager_chunks(4);
    std::vector<int> cpu_chunk_frames(4, 0);
    std::vector<int> cpu_post_mel(4, 0);
    double sum_cpu_ms = 0.0, sum_eager_ms = 0.0;

    auto frame_min_mean_cos = [](const std::vector<float>& a, const std::vector<float>& b,
                                 int n_frames, double& min_c, double& mean_c) {
        min_c = 1.0;
        double sum_c = 0.0;
        for (int t = 0; t < n_frames; ++t) {
            const double c = cosine_sim(a.data() + static_cast<size_t>(t) * 80u,
                                        b.data() + static_cast<size_t>(t) * 80u,
                                        80u);
            if (c < min_c) min_c = c;
            sum_c += c;
        }
        mean_c = sum_c / static_cast<double>(n_frames);
    };

    for (int ci = 0; ci < 4; ++ci) {
        const ChunkSpec& cs = chunks[ci];
        std::vector<float> cpu_mu, cu_mu;
        int cpu_f = 0, cu_f = 0;
        const int pre_mel = cpu_conf.current_mel_cache_frames();

        const auto tc0 = Clock::now();
        CHECK(cpu_conf.encode_chunk(kOfficialT2wTokens + cs.off, cs.n, cs.is_final, cpu_mu, cpu_f, err),
              ("T2wConformer CPU chunk failed: " + err).c_str());
        const double cpu_ms = elapsed_ms(tc0);

        const auto tg0 = Clock::now();
        CHECK(cu_conf.encode_chunk(kOfficialT2wTokens + cs.off, cs.n, cs.is_final, cu_mu, cu_f, err),
              ("T2wConformer CUDA eager chunk failed: " + err).c_str());
        const double cu_ms = elapsed_ms(tg0);

        sum_cpu_ms += cpu_ms;
        sum_eager_ms += cu_ms;

        CHECK(cu_f == cpu_f && cu_mu.size() == cpu_mu.size(),
              "T2wConformer CPU vs CUDA eager output shape mismatch");
        CHECK(cu_conf.current_mel_cache_frames() == cpu_conf.current_mel_cache_frames(),
              "T2wConformer CPU vs CUDA eager mel cache length mismatch");
        if (pre_mel + cpu_f > prompt_mel + 100 && cpu_conf.current_mel_cache_frames() == prompt_mel + 100) {
            saw_trim = true;
        }
        for (float v : cu_mu) CHECK(std::isfinite(v), "T2wConformer CUDA eager output contains NaN/Inf");

        double min_cos = 1.0, mean_cos = 1.0;
        frame_min_mean_cos(cpu_mu, cu_mu, cpu_f, min_cos, mean_cos);
        const float mad = max_abs_diff(cpu_mu.data(), cu_mu.data(), cpu_mu.size());
        std::printf("[INFO] real_t2w_conformer cuda eager chunk%d (n=%d final=%d T=%d mel_cache=%d->%d): "
                    "cpu=%.2f ms eager=%.2f ms min_cos=%.6f mean_cos=%.6f max_abs=%.6f\n",
                    ci, cs.n, cs.is_final ? 1 : 0, cpu_f, pre_mel, cu_conf.current_mel_cache_frames(),
                    cpu_ms, cu_ms, min_cos, mean_cos, mad);
        std::fflush(stdout);
        CHECK(min_cos >= 0.9999, "T2wConformer CPU vs CUDA eager min_cos < 0.9999");

        cpu_chunks[static_cast<size_t>(ci)] = std::move(cpu_mu);
        eager_chunks[static_cast<size_t>(ci)] = std::move(cu_mu);
        cpu_chunk_frames[static_cast<size_t>(ci)] = cpu_f;
        cpu_post_mel[static_cast<size_t>(ci)] = cpu_conf.current_mel_cache_frames();
    }
    CHECK(saw_trim, "T2wConformer parity test did not trigger maybe_trim_o5_cache()");
    CHECK(cu_conf.cuda_graph_cache_size() == 0u,
          "T2wConformer CUDA graph cache must stay empty while disabled");

    // CUDA Graph parity across 3 streaming sessions after reset_to_prompt() (including O5 KV cache trim):
    //   Pass 0 warms shape keys, Pass 1 captures + launches graphs, Pass 2 replays cached graphs.
    cu_conf.set_cuda_graph_enabled(true);
    std::vector<std::vector<float>> graph_pass1(4);
    double sum_graph_cap_ms = 0.0, sum_graph_ms = 0.0;
    double graph_min_cpu_cos = 1.0, graph_min_eg_cos = 1.0;
    float graph_replay_max_diff = 0.0f;

    for (int pass = 0; pass < 3; ++pass) {
        cu_conf.reset_to_prompt();
        double pass_ms = 0.0;
        for (int ci = 0; ci < 4; ++ci) {
            const size_t cidx = static_cast<size_t>(ci);
            const ChunkSpec& cs = chunks[ci];
            std::vector<float> g_mu;
            int g_f = 0;
            const auto tg0 = Clock::now();
            CHECK(cu_conf.encode_chunk(kOfficialT2wTokens + cs.off, cs.n, cs.is_final, g_mu, g_f, err),
                  ("T2wConformer CUDA graph chunk failed: " + err).c_str());
            pass_ms += elapsed_ms(tg0);

            CHECK(g_f == cpu_chunk_frames[cidx] && g_mu.size() == eager_chunks[cidx].size(),
                  "T2wConformer CUDA graph output shape mismatch");
            CHECK(cu_conf.current_mel_cache_frames() == cpu_post_mel[cidx],
                  "T2wConformer CUDA graph mel cache length mismatch");
            for (float v : g_mu) CHECK(std::isfinite(v), "T2wConformer CUDA graph output contains NaN/Inf");

            double c_min = 1.0, c_mean = 1.0, eg_min = 1.0, eg_mean = 1.0;
            frame_min_mean_cos(cpu_chunks[cidx], g_mu, g_f, c_min, c_mean);
            frame_min_mean_cos(eager_chunks[cidx], g_mu, g_f, eg_min, eg_mean);
            if (c_min < graph_min_cpu_cos) graph_min_cpu_cos = c_min;
            if (eg_min < graph_min_eg_cos) graph_min_eg_cos = eg_min;
            CHECK(c_min >= 0.9999, "T2wConformer CPU vs CUDA graph min_cos < 0.9999");
            CHECK(eg_min >= 0.99999, "T2wConformer CUDA eager vs graph min_cos < 0.99999");

            if (pass == 1) {
                graph_pass1[cidx] = std::move(g_mu);
            } else if (pass == 2) {
                const float d = max_abs_diff(graph_pass1[cidx].data(), g_mu.data(), g_mu.size());
                if (d > graph_replay_max_diff) graph_replay_max_diff = d;
                CHECK(d < 1e-5f, "T2wConformer CUDA graph replay determinism failed");
            }
        }
        if (pass == 1) {
            sum_graph_cap_ms = pass_ms;
            CHECK(cu_conf.cuda_graph_cache_size() > 0u,
                  "T2wConformer CUDA graph capture produced 0 cached graphs on pass 1");
        }
        if (pass == 2) {
            sum_graph_ms = pass_ms;
            CHECK(cu_conf.cuda_graph_cache_size() > 0u,
                  "T2wConformer CUDA graph cache unexpectedly empty after replay pass 2");
        }
    }
    const size_t conf_graphs_cached = cu_conf.cuda_graph_cache_size();
    std::printf("[INFO] real_t2w_conformer cuda graph (3 passes, trim+final): "
                "eager=%.2f ms graph_cap=%.2f ms graph=%.2f ms graphs=%zu "
                "min_cpu_cos=%.6f min_eg_cos=%.9f replay_diff=%.7f\n",
                sum_eager_ms, sum_graph_cap_ms, sum_graph_ms, conf_graphs_cached,
                graph_min_cpu_cos, graph_min_eg_cos, graph_replay_max_diff);
    std::fflush(stdout);

    const std::vector<float>& cu_chunk0 = eager_chunks[0];

    // Large chunk (n=80, is_final=false, T=154) right after trim (mel_cache = prompt_mel + 100):
    // L_mel = prompt_mel + 254 > initial mel_cap (prompt_mel + 228), exercising ensure_kv_cap()
    // (cudaMemcpy2DAsync preserving [0..cur_len)), ensure_pe(), ensure_scratch() growth, and
    // automatic invalidation of previously cached CUDA Graphs on pointer reallocation.
    {
        const size_t pre_grow_alloc = cu_conf.gpu_alloc_bytes();
        const int pre_mel = cpu_conf.current_mel_cache_frames();
        std::vector<int32_t> big_toks(80u);
        for (size_t i = 0; i < big_toks.size(); ++i) {
            big_toks[i] = kOfficialT2wTokens[i % 94u];
        }
        std::vector<float> cm, gm;
        int cf = 0, gf = 0;
        const auto tc0 = Clock::now();
        CHECK(cpu_conf.encode_chunk(big_toks.data(), 80, /*is_final=*/false, cm, cf, err),
              ("T2wConformer CPU large chunk failed: " + err).c_str());
        const double cpu_ms = elapsed_ms(tc0);
        const auto tg0 = Clock::now();
        CHECK(cu_conf.encode_chunk(big_toks.data(), 80, /*is_final=*/false, gm, gf, err),
              ("T2wConformer CUDA large chunk failed: " + err).c_str());
        const double cu_ms = elapsed_ms(tg0);
        CHECK(pre_mel + cf > prompt_mel + 228,
              "large chunk did not exceed initial mel_cap (prompt_mel + 228)");
        CHECK(cu_conf.gpu_alloc_bytes() > pre_grow_alloc,
              "large chunk did not grow CUDA KV/PE/scratch buffers");
        CHECK(cf == 154 && gf == cf && gm.size() == cm.size(),
              "T2wConformer large chunk shape mismatch");
        CHECK(cu_conf.current_mel_cache_frames() == cpu_conf.current_mel_cache_frames(),
              "T2wConformer large chunk mel cache length mismatch");
        double min_c = 1.0, mean_c = 1.0;
        frame_min_mean_cos(cm, gm, cf, min_c, mean_c);
        const float mad = max_abs_diff(cm.data(), gm.data(), cm.size());
        std::printf("[INFO] real_t2w_conformer cuda large_n80 (mel_cache=%d+%d->%d): "
                    "cpu=%.2f ms cuda=%.2f ms min_cos=%.6f mean_cos=%.6f max_abs=%.6f "
                    "alloc=%zu->%zu B\n",
                    pre_mel, cf, cu_conf.current_mel_cache_frames(),
                    cpu_ms, cu_ms, min_c, mean_c, mad,
                    pre_grow_alloc, cu_conf.gpu_alloc_bytes());
        std::fflush(stdout);
        CHECK(min_c >= 0.9999, "T2wConformer large chunk min_cos < 0.9999");
        CHECK(cu_conf.cuda_graph_cache_size() == 0u,
              "T2wConformer CUDA graph cache must invalidate after KV/PE/scratch reallocation");
    }

    // Reset reproducibility check (verifies reset_to_prompt() + graph re-capture after KV buffer growth)
    float reset_diff = 0.0f;
    for (int rep = 0; rep < 2; ++rep) {
        cu_conf.reset_to_prompt();
        std::vector<float> cu_chunk0_rep;
        int rep_f = 0;
        CHECK(cu_conf.encode_chunk(kOfficialT2wTokens, 28, /*is_final=*/false, cu_chunk0_rep, rep_f, err),
              ("T2wConformer CUDA post-reset chunk 0 failed: " + err).c_str());
        CHECK(cu_chunk0_rep.size() == cu_chunk0.size(), "T2wConformer CUDA reset output size mismatch");
        const float d = max_abs_diff(cu_chunk0.data(), cu_chunk0_rep.data(), cu_chunk0.size());
        if (d > reset_diff) reset_diff = d;
        CHECK(d < 1e-5f, "T2wConformer CUDA reset reproducibility failed");
    }
    CHECK(cu_conf.cuda_graph_cache_size() > 0u,
          "T2wConformer CUDA graph failed to re-capture after buffer growth");

    // Verify disabling CUDA graphs destroys cached graphs.
    cu_conf.set_cuda_graph_enabled(false);
    CHECK(cu_conf.cuda_graph_cache_size() == 0u,
          "T2wConformer set_cuda_graph_enabled(false) did not clear graph cache");
    cu_conf.set_cuda_graph_enabled(true);

    // Edge case: minimum non-final chunk (n=4, is_final=false -> T=2)
    {
        cpu_conf.reset_to_prompt();
        cu_conf.reset_to_prompt();
        std::vector<float> cm, gm;
        int cf = 0, gf = 0;
        CHECK(cpu_conf.encode_chunk(kOfficialT2wTokens, 4, /*is_final=*/false, cm, cf, err), err.c_str());
        CHECK(cu_conf.encode_chunk(kOfficialT2wTokens, 4, /*is_final=*/false, gm, gf, err), err.c_str());
        CHECK(cf == 2 && gf == cf && gm.size() == cm.size(),
              "T2wConformer n=4 non-final shape mismatch");
        CHECK(cu_conf.current_mel_cache_frames() == cpu_conf.current_mel_cache_frames(),
              "T2wConformer n=4 non-final cache length mismatch");
        double min_c = 1.0, mean_c = 1.0;
        frame_min_mean_cos(cm, gm, cf, min_c, mean_c);
        CHECK(min_c >= 0.9999, "T2wConformer n=4 non-final min_cos < 0.9999");
    }

    // Edge case: small is_final=true chunks (T_in = 1, 2, 3)
    for (int small_n = 1; small_n <= 3; ++small_n) {
        cpu_conf.reset_to_prompt();
        cu_conf.reset_to_prompt();
        std::vector<float> cm, gm;
        int cf = 0, gf = 0;
        CHECK(cpu_conf.encode_chunk(kOfficialT2wTokens, small_n, /*is_final=*/true, cm, cf, err), err.c_str());
        CHECK(cu_conf.encode_chunk(kOfficialT2wTokens, small_n, /*is_final=*/true, gm, gf, err), err.c_str());
        CHECK(cf == 2 * small_n && gf == cf && gm.size() == cm.size(),
              "T2wConformer small is_final shape mismatch");
        CHECK(cu_conf.current_mel_cache_frames() == cpu_conf.current_mel_cache_frames(),
              "T2wConformer small is_final cache length mismatch");
        double min_c = 1.0, mean_c = 1.0;
        frame_min_mean_cos(cm, gm, cf, min_c, mean_c);
        CHECK(min_c >= 0.9999, "T2wConformer small is_final min_cos < 0.9999");
    }

    const double speedup = (sum_graph_ms > 0.0) ? (sum_cpu_ms / sum_graph_ms) : 0.0;
    std::printf("[INFO] real_t2w_conformer cuda summary: total_cpu=%.2f ms total_eager=%.2f ms "
                "total_graph=%.2f ms speedup=%.2fx reset_diff=%.7f alloc=%zu B vram_delta=%lld B\n",
                sum_cpu_ms, sum_eager_ms, sum_graph_ms, speedup, reset_diff,
                cu_conf.gpu_alloc_bytes(), vram_delta);

    cu_conf.unload();
    CHECK(!cu_conf.is_loaded() && !cu_conf.using_cuda() && cu_conf.gpu_alloc_bytes() == 0u,
          "T2wConformer CUDA unload did not clear state");

    std::printf("[PASS] test_real_t2w_conformer_parity (cuda, eager+graph+trim+final+small+reset+unload)\n");
    std::fflush(stdout);
    return true;
}

bool test_real_t2w_dit_parity(const std::string& t2w_dir) {
    const std::filesystem::path dir(t2w_dir);
    std::string err;

    strata_omni::T2wConformer conf;
    CHECK(conf.load((dir / "encoder.gguf").string(),
                    (dir / "flow_extra.gguf").string(),
                    (dir / "prompt_cache.gguf").string(), err),
          ("T2wConformer load failed: " + err).c_str());

    std::vector<float> mu_tc;
    int T = 0;
    CHECK(conf.encode_chunk(kOfficialT2wTokens, 28, /*is_final=*/false, mu_tc, T, err),
          ("T2wConformer encode_chunk failed: " + err).c_str());
    CHECK(T == 50, "expected 50 mel frames for 28 non-final tokens");

    // Fixed deterministic noise in GGML [C=80, T] layout
    std::vector<float> noise(static_cast<size_t>(T) * 80u);
    std::mt19937 nrng(12345u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : noise) v = nd(nrng);

    const auto& pinfo = conf.prompt_info();
    const std::string dit_path = (dir / "flow_matching.gguf").string();

    strata_omni::T2wDit cpu_dit;
    CHECK(cpu_dit.load(dit_path, false, err), ("T2wDit CPU load failed: " + err).c_str());
    CHECK(cpu_dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                                    pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                                    pinfo.prompt_frames, pinfo.n_timesteps, err),
          ("T2wDit CPU init_prompt_cache failed: " + err).c_str());

    std::vector<float> cpu_mel_ct;
    const auto t_c0 = Clock::now();
    CHECK(cpu_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                            cpu_mel_ct, err, noise.data()),
          ("T2wDit CPU run_chunk failed: " + err).c_str());
    const double cpu_ms = elapsed_ms(t_c0);
    CHECK(cpu_mel_ct.size() == static_cast<size_t>(T) * 80u, "T2wDit CPU output size mismatch");
    for (float v : cpu_mel_ct) CHECK(std::isfinite(v), "T2wDit CPU output contains NaN/Inf");

    if (!strata_omni::T2wDit::metal_available() && !strata_omni::T2wDit::cuda_available()) {
        std::printf("[PASS] test_real_t2w_dit_parity (CPU only: T=%d, %.2f ms)\n", T, cpu_ms);
        return true;
    }

    if (strata_omni::T2wDit::cuda_available() && !strata_omni::T2wDit::metal_available()) {
        // Prepare chunk 2 inputs from Conformer so we verify multi-chunk CUDA Graph & cache update.
        std::vector<float> mu_tc2;
        int T2 = 0;
        CHECK(conf.encode_chunk(kOfficialT2wTokens + 25, 28, /*is_final=*/false, mu_tc2, T2, err),
              ("T2wConformer encode_chunk 2 failed: " + err).c_str());
        CHECK(T2 == 50, "expected 50 mel frames for chunk 2");
        std::vector<float> noise2(static_cast<size_t>(T2) * 80u);
        std::mt19937 nrng2(54321u);
        std::normal_distribution<float> nd2(0.0f, 1.0f);
        for (float& v : noise2) v = nd2(nrng2);

        size_t vram_free_before = 0, vram_total = 0, vram_free_after = 0;
        (void)strata_omni::omni_cuda_mem_info(vram_free_before, vram_total);

        strata_omni::T2wDit cu_dit;
        CHECK(cu_dit.load_cuda(dit_path, err), ("T2wDit CUDA load failed: " + err).c_str());
        CHECK(cu_dit.using_cuda(), "T2wDit CUDA load must report using_cuda");
        CHECK(cu_dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                                       pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                                       pinfo.prompt_frames, pinfo.n_timesteps, err),
              ("T2wDit CUDA init_prompt_cache failed: " + err).c_str());
        (void)strata_omni::omni_cuda_mem_info(vram_free_after, vram_total);
        const long long vram_delta =
            static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after);

        // Warmup eager chunk 1 & reset for steady-state eager timing.
        cu_dit.set_cuda_graph_enabled(false);
        std::vector<float> cu_warm, cu_eager_1, cu_eager_2, cu_graph_1, cu_graph_2, cu_graph_1_rep;
        CHECK(cu_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                               cu_warm, err, noise.data()),
              ("T2wDit CUDA eager warmup failed: " + err).c_str());
        cu_dit.reset_to_prompt(42u);

        const auto t_e0 = Clock::now();
        CHECK(cu_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                               cu_eager_1, err, noise.data()),
              ("T2wDit CUDA eager chunk 1 failed: " + err).c_str());
        const double eager_ms = elapsed_ms(t_e0);
        const int t_cache_1 = pinfo.prompt_frames;
        const int t_cache_2 = cu_dit.current_cache_frames();
        CHECK(cu_dit.run_chunk(mu_tc2.data(), T2, pinfo.spk_proj.data(), 1.0f,
                               cu_eager_2, err, noise2.data()),
              ("T2wDit CUDA eager chunk 2 failed: " + err).c_str());

        // Capture + run CUDA Graph for chunk 1 and chunk 2.
        cu_dit.reset_to_prompt(42u);
        cu_dit.set_cuda_graph_enabled(true);
        const auto t_cap0 = Clock::now();
        CHECK(cu_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                               cu_graph_1, err, noise.data()),
              ("T2wDit CUDA graph chunk 1 (capture+run) failed: " + err).c_str());
        const double capture_ms = elapsed_ms(t_cap0);
        CHECK(cu_dit.run_chunk(mu_tc2.data(), T2, pinfo.spk_proj.data(), 1.0f,
                               cu_graph_2, err, noise2.data()),
              ("T2wDit CUDA graph chunk 2 (capture+run) failed: " + err).c_str());

        // Steady-state CUDA Graph replay timing + reset reproducibility.
        cu_dit.reset_to_prompt(42u);
        const auto t_g0 = Clock::now();
        CHECK(cu_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                               cu_graph_1_rep, err, noise.data()),
              ("T2wDit CUDA graph replay chunk 1 failed: " + err).c_str());
        const double graph_ms = elapsed_ms(t_g0);

        CHECK(cu_graph_1.size() == cpu_mel_ct.size(), "T2wDit CUDA output size mismatch");
        for (float v : cu_graph_1) CHECK(std::isfinite(v), "T2wDit CUDA output contains NaN/Inf");
        for (float v : cu_graph_2) CHECK(std::isfinite(v), "T2wDit CUDA chunk 2 output contains NaN/Inf");

        auto per_frame_cos = [](const std::vector<float>& a, const std::vector<float>& b,
                                int n_frames, double& min_c, double& mean_c) {
            min_c = 1.0;
            double sum_c = 0.0;
            std::vector<float> fa(80), fb(80);
            for (int t = 0; t < n_frames; ++t) {
                for (int c = 0; c < 80; ++c) {
                    fa[static_cast<size_t>(c)] = a[static_cast<size_t>(c) * n_frames + t];
                    fb[static_cast<size_t>(c)] = b[static_cast<size_t>(c) * n_frames + t];
                }
                const double cs = cosine_sim(fa.data(), fb.data(), 80u);
                if (cs < min_c) min_c = cs;
                sum_c += cs;
            }
            mean_c = sum_c / static_cast<double>(n_frames);
        };

        double min_cos = 1.0, mean_cos = 1.0;
        double eg_min1 = 1.0, eg_mean1 = 1.0, eg_min2 = 1.0, eg_mean2 = 1.0;
        per_frame_cos(cpu_mel_ct, cu_graph_1, T, min_cos, mean_cos);
        per_frame_cos(cu_eager_1, cu_graph_1, T, eg_min1, eg_mean1);
        per_frame_cos(cu_eager_2, cu_graph_2, T2, eg_min2, eg_mean2);
        const float mad = max_abs_diff(cpu_mel_ct.data(), cu_graph_1.data(), cpu_mel_ct.size());
        const float eg_mad1 = max_abs_diff(cu_eager_1.data(), cu_graph_1.data(), cu_eager_1.size());
        const float eg_mad2 = max_abs_diff(cu_eager_2.data(), cu_graph_2.data(), cu_eager_2.size());
        const float rep_diff = max_abs_diff(cu_graph_1.data(), cu_graph_1_rep.data(), cu_graph_1.size());

        std::printf("[INFO] real_t2w_dit cuda: T=%d T_cache1=%d T_cache2=%d cpu=%.2f ms eager=%.2f ms graph_capture=%.2f ms graph=%.2f ms "
                    "min_cos=%.6f mean_cos=%.6f max_abs=%.5f eg1_min_cos=%.9f eg1_max_abs=%.6f "
                    "eg2_min_cos=%.9f eg2_max_abs=%.6f reset_diff=%.6f alloc=%zu B vram_delta=%lld B\n",
                    T, t_cache_1, t_cache_2, cpu_ms, eager_ms, capture_ms, graph_ms,
                    min_cos, mean_cos, mad, eg_min1, eg_mad1, eg_min2, eg_mad2, rep_diff,
                    cu_dit.gpu_alloc_bytes(), vram_delta);
        std::fflush(stdout);

        CHECK(min_cos >= 0.999, "T2wDit CPU vs CUDA min_cos < 0.999");
        CHECK(mean_cos >= 0.9995, "T2wDit CPU vs CUDA mean_cos < 0.9995");
        CHECK(eg_min1 >= 0.999999, "T2wDit CUDA eager vs graph chunk 1 min_cos < 0.999999");
        CHECK(eg_min2 >= 0.999999, "T2wDit CUDA eager vs graph chunk 2 min_cos < 0.999999");
        CHECK(rep_diff < 1e-5f, "T2wDit CUDA reset_to_prompt reproducibility failed");

        // Post-release init_prompt_cache regression checks on CUDA:
        CHECK(cu_dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                                       pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                                       pinfo.prompt_frames, pinfo.n_timesteps, err),
              ("T2wDit CUDA same-n_timesteps re-init failed: " + err).c_str());

        const int alt_ts = pinfo.n_timesteps + 1;
        const size_t alt_slots = static_cast<size_t>(alt_ts) * 16u;
        std::vector<float> alt_cnn(1024u * 2u * alt_slots * 2u, 0.0f);
        std::vector<float> alt_att(128u * 1u * alt_slots * 8u * 2u, 0.0f);
        std::string alt_err;
        CHECK(!cu_dit.init_prompt_cache(alt_cnn.data(), alt_cnn.size(),
                                        alt_att.data(), alt_att.size(),
                                        1, alt_ts, alt_err),
              "T2wDit CUDA init_prompt_cache with different n_timesteps must fail after adaLN release");
        CHECK(!alt_err.empty(), "T2wDit CUDA rejected re-init must populate err");

        cu_dit.reset_to_prompt(42u);
        std::vector<float> cu_mel_reinit;
        CHECK(cu_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                               cu_mel_reinit, err, noise.data()),
              ("T2wDit CUDA run_chunk after rejected re-init failed: " + err).c_str());
        CHECK(cu_mel_reinit.size() == cu_graph_1.size(), "T2wDit CUDA post-reinit output size mismatch");
        CHECK(max_abs_diff(cu_graph_1.data(), cu_mel_reinit.data(), cu_graph_1.size()) < 1e-4f,
              "T2wDit CUDA post-reinit output drifted");

        std::printf("[PASS] test_real_t2w_dit_parity (cuda)\n");
        std::fflush(stdout);
        return true;
    }

    strata_omni::T2wDit mtl_dit;
    CHECK(mtl_dit.load(dit_path, true, err), ("T2wDit Metal load failed: " + err).c_str());
    CHECK(mtl_dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                                    pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                                    pinfo.prompt_frames, pinfo.n_timesteps, err),
          ("T2wDit Metal init_prompt_cache failed: " + err).c_str());

    // Warmup + reset for steady-state timing
    std::vector<float> mtl_mel_ct;
    CHECK(mtl_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                            mtl_mel_ct, err, noise.data()),
          ("T2wDit Metal warmup failed: " + err).c_str());
    mtl_dit.reset_to_prompt(42u);

    const auto t_m0 = Clock::now();
    CHECK(mtl_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                            mtl_mel_ct, err, noise.data()),
          ("T2wDit Metal run_chunk failed: " + err).c_str());
    const double mtl_ms = elapsed_ms(t_m0);

    CHECK(mtl_mel_ct.size() == cpu_mel_ct.size(), "T2wDit Metal output size mismatch");
    for (float v : mtl_mel_ct) CHECK(std::isfinite(v), "T2wDit Metal output contains NaN/Inf");

    // Per-frame cosine over all T frames (mel_ct is [80, T] channel-major: [c * T + t])
    double min_cos = 1.0, sum_cos = 0.0;
    std::vector<float> fc(80), fm(80);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 80; ++c) {
            fc[static_cast<size_t>(c)] = cpu_mel_ct[static_cast<size_t>(c) * T + t];
            fm[static_cast<size_t>(c)] = mtl_mel_ct[static_cast<size_t>(c) * T + t];
        }
        const double cs = cosine_sim(fc.data(), fm.data(), 80u);
        if (cs < min_cos) min_cos = cs;
        sum_cos += cs;
    }
    const double mean_cos = sum_cos / T;
    const float mad = max_abs_diff(cpu_mel_ct.data(), mtl_mel_ct.data(), cpu_mel_ct.size());
    std::printf("[INFO] real_t2w_dit: T=%d cpu=%.2f ms metal=%.2f ms min_cos=%.6f mean_cos=%.6f max_abs=%.5f alloc=%zu B\n",
                T, cpu_ms, mtl_ms, min_cos, mean_cos, mad, mtl_dit.gpu_alloc_bytes());

    CHECK(min_cos >= 0.999, "T2wDit CPU vs Metal min_cos < 0.999");
    CHECK(mean_cos >= 0.9995, "T2wDit CPU vs Metal mean_cos < 0.9995");

    // Post-release init_prompt_cache regression checks:
    //   1) Re-initializing with the same n_timesteps succeeds by reusing cached adaLN projections.
    CHECK(mtl_dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                                    pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                                    pinfo.prompt_frames, pinfo.n_timesteps, err),
          ("T2wDit Metal same-n_timesteps re-init failed: " + err).c_str());

    //   2) Re-initializing with a different n_timesteps fails cleanly without corrupting state.
    const int alt_ts = pinfo.n_timesteps + 1;
    const size_t alt_slots = static_cast<size_t>(alt_ts) * 16u;
    std::vector<float> alt_cnn(1024u * 2u * alt_slots * 2u, 0.0f);
    std::vector<float> alt_att(128u * 1u * alt_slots * 8u * 2u, 0.0f);
    std::string alt_err;
    CHECK(!mtl_dit.init_prompt_cache(alt_cnn.data(), alt_cnn.size(),
                                     alt_att.data(), alt_att.size(),
                                     1, alt_ts, alt_err),
          "T2wDit Metal init_prompt_cache with different n_timesteps must fail after adaLN release");
    CHECK(!alt_err.empty(), "T2wDit Metal rejected re-init must populate err");

    //   3) Existing cached state remains usable after the rejected call.
    mtl_dit.reset_to_prompt(42u);
    std::vector<float> mtl_mel_reinit;
    CHECK(mtl_dit.run_chunk(mu_tc.data(), T, pinfo.spk_proj.data(), 1.0f,
                            mtl_mel_reinit, err, noise.data()),
          ("T2wDit Metal run_chunk after rejected re-init failed: " + err).c_str());
    CHECK(mtl_mel_reinit.size() == mtl_mel_ct.size(), "T2wDit Metal post-reinit output size mismatch");
    CHECK(max_abs_diff(mtl_mel_ct.data(), mtl_mel_reinit.data(), mtl_mel_ct.size()) < 1e-4f,
          "T2wDit Metal post-reinit output drifted");

    std::printf("[PASS] test_real_t2w_dit_parity\n");
    return true;
}

struct T2wMelChunk {
    std::vector<float> mel_ct;
    int n_frames = 0;
    bool is_final = false;
};

bool generate_official_mel_chunks(const std::string& t2w_dir,
                                  bool use_metal,
                                  bool use_cuda,
                                  std::vector<T2wMelChunk>& chunks,
                                  size_t& total_mel_frames,
                                  std::string& err) {
    chunks.clear();
    total_mel_frames = 0;
    const std::filesystem::path dir(t2w_dir);

    strata_omni::T2wConformer conf;
    if (!conf.load((dir / "encoder.gguf").string(),
                   (dir / "flow_extra.gguf").string(),
                   (dir / "prompt_cache.gguf").string(), err)) {
        return false;
    }

    const auto& pinfo = conf.prompt_info();
    strata_omni::T2wDit dit;
    const std::string dit_path = (dir / "flow_matching.gguf").string();
    const bool dit_ok = use_cuda ? dit.load_cuda(dit_path, err)
                                 : dit.load(dit_path, use_metal, err);
    if (!dit_ok ||
        !dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                               pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                               pinfo.prompt_frames, pinfo.n_timesteps, err)) {
        return false;
    }
    dit.reset_to_prompt(42u);

    std::vector<int32_t> pending;
    auto push_window = [&](const int32_t* toks, int n_toks, bool is_final) -> bool {
        T2wMelChunk mc;
        mc.is_final = is_final;
        if (n_toks > 0) {
            std::vector<float> mu_tc;
            if (!conf.encode_chunk(toks, n_toks, is_final, mu_tc, mc.n_frames, err)) return false;
            if (mc.n_frames > 0) {
                if (!dit.run_chunk(mu_tc.data(), mc.n_frames, pinfo.spk_proj.data(), 1.0f,
                                   mc.mel_ct, err)) {
                    return false;
                }
                total_mel_frames += static_cast<size_t>(mc.n_frames);
            }
        }
        chunks.push_back(std::move(mc));
        return true;
    };

    constexpr int kTotal = 94;
    constexpr int kUnit = 25;
    for (int pos = 0; pos < kTotal; pos += kUnit) {
        const int cnt = std::min(kUnit, kTotal - pos);
        const bool is_final = (pos + cnt >= kTotal);
        pending.insert(pending.end(), kOfficialT2wTokens + pos, kOfficialT2wTokens + pos + cnt);
        while (pending.size() >= 10u) {
            const size_t wcnt = std::min<size_t>(28u, pending.size());
            if (!push_window(pending.data(), static_cast<int>(wcnt), /*is_final=*/false)) return false;
            const size_t consumed = std::min<size_t>(25u, wcnt - 3u);
            pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(consumed));
        }
        if (is_final) {
            if (!push_window(pending.empty() ? nullptr : pending.data(),
                             static_cast<int>(pending.size()), /*is_final=*/true)) {
                return false;
            }
            pending.clear();
        }
    }
    return true;
}

bool test_real_t2w_hift_metal_parity(const std::string& t2w_dir) {
    const std::filesystem::path dir(t2w_dir);
    std::string err;
    std::vector<T2wMelChunk> chunks;
    size_t total_mel_frames = 0;
    CHECK(generate_official_mel_chunks(t2w_dir, strata_omni::T2wDit::metal_available(),
                                       /*use_cuda=*/false, chunks, total_mel_frames, err),
          ("mel generation failed: " + err).c_str());
    CHECK(total_mel_frames > 0u, "expected non-empty mel frames for HiFT parity test");

    auto stream_all = [&](strata_omni::T2wHift& voc, std::vector<float>& pcm_all, double& ms_out) -> bool {
        pcm_all.clear();
        const auto t0 = Clock::now();
        for (const auto& mc : chunks) {
            std::vector<float> part;
            if (!voc.stream(mc.n_frames > 0 ? mc.mel_ct.data() : nullptr, mc.n_frames,
                            mc.is_final, part, err)) {
                return false;
            }
            pcm_all.insert(pcm_all.end(), part.begin(), part.end());
        }
        ms_out = elapsed_ms(t0);
        return true;
    };

    auto compute_rms = [](const std::vector<float>& v, bool& all_fin) -> float {
        double sq = 0.0;
        all_fin = true;
        for (float x : v) {
            if (!std::isfinite(x)) { all_fin = false; continue; }
            sq += static_cast<double>(x) * x;
        }
        return v.empty() ? 0.0f : static_cast<float>(std::sqrt(sq / static_cast<double>(v.size())));
    };

    const std::string hift_path = (dir / "causal_hift.gguf").string();
    strata_omni::T2wHift cpu_hift;
    CHECK(cpu_hift.load(hift_path, /*use_metal=*/false, err),
          ("T2wHift CPU load failed: " + err).c_str());
    CHECK(!cpu_hift.using_metal(), "T2wHift CPU load should not report using_metal");
    cpu_hift.reset(42u);

    std::vector<float> cpu_pcm;
    double cpu_ms = 0.0;
    CHECK(stream_all(cpu_hift, cpu_pcm, cpu_ms), ("T2wHift CPU stream failed: " + err).c_str());
    bool cpu_fin = false;
    const float rms_cpu = compute_rms(cpu_pcm, cpu_fin);
    CHECK(cpu_fin, "T2wHift CPU PCM contains NaN/Inf");
    CHECK(cpu_pcm.size() == total_mel_frames * static_cast<size_t>(strata_omni::T2wHift::kHop),
          "T2wHift CPU PCM sample count mismatch");
    CHECK(rms_cpu > 0.02f, "T2wHift CPU PCM RMS <= 0.02");

    if (!strata_omni::T2wHift::metal_available()) {
        std::printf("[PASS] test_real_t2w_hift_metal_parity (CPU only: samples=%zu, %.2f ms)\n",
                    cpu_pcm.size(), cpu_ms);
        return true;
    }

    strata_omni::T2wHift mtl_hift;
    CHECK(mtl_hift.load(hift_path, /*use_metal=*/true, err),
          ("T2wHift Metal load failed: " + err).c_str());
    CHECK(mtl_hift.using_metal(), "T2wHift Metal load must report using_metal");

    // Warmup + reset for steady-state latency and deterministic seed=42 parity.
    std::vector<float> mtl_warm, mtl_pcm, mtl_pcm2;
    double warm_ms = 0.0, mtl_ms = 0.0, mtl_ms2 = 0.0;
    mtl_hift.reset(42u);
    CHECK(stream_all(mtl_hift, mtl_warm, warm_ms), ("T2wHift Metal warmup failed: " + err).c_str());

    mtl_hift.reset(42u);
    CHECK(stream_all(mtl_hift, mtl_pcm, mtl_ms), ("T2wHift Metal run 1 failed: " + err).c_str());

    mtl_hift.reset(42u);
    CHECK(stream_all(mtl_hift, mtl_pcm2, mtl_ms2), ("T2wHift Metal run 2 failed: " + err).c_str());

    bool mtl_fin = false, mtl_fin2 = false;
    const float rms_mtl = compute_rms(mtl_pcm, mtl_fin);
    (void) compute_rms(mtl_pcm2, mtl_fin2);
    CHECK(mtl_fin && mtl_fin2, "T2wHift Metal PCM contains NaN/Inf");
    CHECK(mtl_pcm.size() == cpu_pcm.size(), "T2wHift Metal vs CPU sample count mismatch");
    CHECK(mtl_pcm2.size() == mtl_pcm.size(), "T2wHift Metal reset sample count mismatch");

    const double cos = cosine_sim(cpu_pcm.data(), mtl_pcm.data(), cpu_pcm.size());
    const float mad = max_abs_diff(cpu_pcm.data(), mtl_pcm.data(), cpu_pcm.size());
    const float det_diff = max_abs_diff(mtl_pcm.data(), mtl_pcm2.data(), mtl_pcm.size());
    const double speedup = (mtl_ms > 0.0) ? (cpu_ms / mtl_ms) : 0.0;
    std::printf("[INFO] real_t2w_hift: samples=%zu cpu=%.2f ms metal=%.2f ms speedup=%.2fx cos=%.6f rms_cpu=%.5f rms_mtl=%.5f max_abs=%.5f reset_diff=%.6f\n",
                cpu_pcm.size(), cpu_ms, mtl_ms, speedup, cos, rms_cpu, rms_mtl, mad, det_diff);

    CHECK(cos >= 0.995, "T2wHift CPU vs Metal cos < 0.995");
    CHECK(det_diff < 1e-4f, "T2wHift Metal reset max_diff >= 1e-4");
    std::printf("[PASS] test_real_t2w_hift_metal_parity\n");
    return true;
}

bool test_real_t2w_hift_parity(const std::string& t2w_dir) {
    if (!strata_omni::T2wHift::cuda_available()) return true;
    const std::filesystem::path dir(t2w_dir);
    std::string err;
    std::vector<T2wMelChunk> chunks;
    size_t total_mel_frames = 0;
    CHECK(generate_official_mel_chunks(t2w_dir, /*use_metal=*/false, /*use_cuda=*/true,
                                       chunks, total_mel_frames, err),
          ("mel generation (CUDA) failed: " + err).c_str());
    CHECK(total_mel_frames > 0u, "expected non-empty mel frames for HiFT CUDA parity test");

    auto stream_all = [&](strata_omni::T2wHift& voc, std::vector<float>& pcm_all,
                          std::vector<size_t>& chunk_sizes, double& ms_out) -> bool {
        pcm_all.clear();
        chunk_sizes.clear();
        const auto t0 = Clock::now();
        for (const auto& mc : chunks) {
            std::vector<float> part;
            if (!voc.stream(mc.n_frames > 0 ? mc.mel_ct.data() : nullptr, mc.n_frames,
                            mc.is_final, part, err)) {
                return false;
            }
            chunk_sizes.push_back(part.size());
            pcm_all.insert(pcm_all.end(), part.begin(), part.end());
        }
        ms_out = elapsed_ms(t0);
        return true;
    };

    auto compute_rms = [](const std::vector<float>& v, bool& all_fin) -> float {
        double sq = 0.0;
        all_fin = true;
        for (float x : v) {
            if (!std::isfinite(x)) { all_fin = false; continue; }
            sq += static_cast<double>(x) * x;
        }
        return v.empty() ? 0.0f : static_cast<float>(std::sqrt(sq / static_cast<double>(v.size())));
    };

    const std::string hift_path = (dir / "causal_hift.gguf").string();
    strata_omni::T2wHift cpu_hift;
    CHECK(cpu_hift.load(hift_path, /*use_metal=*/false, err),
          ("T2wHift CPU load failed: " + err).c_str());
    cpu_hift.reset(42u);
    std::vector<float> cpu_pcm;
    std::vector<size_t> cpu_sizes;
    double cpu_ms = 0.0;
    CHECK(stream_all(cpu_hift, cpu_pcm, cpu_sizes, cpu_ms), ("T2wHift CPU stream failed: " + err).c_str());
    bool cpu_fin = false;
    const float rms_cpu = compute_rms(cpu_pcm, cpu_fin);
    CHECK(cpu_fin, "T2wHift CPU PCM contains NaN/Inf");
    CHECK(cpu_pcm.size() == total_mel_frames * static_cast<size_t>(strata_omni::T2wHift::kHop),
          "T2wHift CPU PCM sample count mismatch");

    size_t vram_free_before = 0, vram_total = 0, vram_free_after = 0;
    (void)strata_omni::omni_cuda_mem_info(vram_free_before, vram_total);
    strata_omni::T2wHift cu_hift;
    CHECK(cu_hift.load_cuda(hift_path, err), ("T2wHift CUDA load failed: " + err).c_str());
    CHECK(cu_hift.using_cuda() && cu_hift.gpu_alloc_bytes() > 0u, "T2wHift CUDA state invalid");

    // 1. CUDA eager (GPU STFT16 + decoder + GPU ISTFT16) vs CPU reference.
    cu_hift.set_cuda_graph_enabled(false);
    std::vector<float> cu_warm, cu_eager_pcm;
    std::vector<size_t> warm_sizes, eager_sizes;
    double warm_ms = 0.0, eager_ms = 0.0;
    cu_hift.reset(42u);
    CHECK(stream_all(cu_hift, cu_warm, warm_sizes, warm_ms), ("T2wHift CUDA eager warmup failed: " + err).c_str());
    (void)strata_omni::omni_cuda_mem_info(vram_free_after, vram_total);
    const long long vram_delta =
        static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after);

    cu_hift.reset(42u);
    CHECK(stream_all(cu_hift, cu_eager_pcm, eager_sizes, eager_ms), ("T2wHift CUDA eager run failed: " + err).c_str());

    bool eager_fin = false;
    const float rms_eager = compute_rms(cu_eager_pcm, eager_fin);
    CHECK(eager_fin, "T2wHift CUDA eager PCM contains NaN/Inf");
    CHECK(cu_eager_pcm.size() == cpu_pcm.size() && eager_sizes == cpu_sizes,
          "T2wHift CUDA eager vs CPU sample count mismatch");
    const double cos_cpu_eager = cosine_sim(cpu_pcm.data(), cu_eager_pcm.data(), cpu_pcm.size());
    const float mad_cpu_eager = max_abs_diff(cpu_pcm.data(), cu_eager_pcm.data(), cpu_pcm.size());
    CHECK(cos_cpu_eager >= 0.9999, "T2wHift CPU vs CUDA eager (GPU STFT/ISTFT) min_cos < 0.9999");
    CHECK(cu_hift.cuda_graph_cache_size() == 0u,
          "T2wHift CUDA graph cache must stay empty while disabled");

    // 2. CUDA Graph (STFT16 + decoder + ISTFT16 in single graph):
    //    Pass 1 warms shape keys, Pass 2 captures & launches, Pass 3 replays cached graphs.
    cu_hift.set_cuda_graph_enabled(true);
    std::vector<float> cu_graph_p1, cu_graph_pcm, cu_graph_pcm2;
    std::vector<size_t> g1_sizes, g2_sizes, g3_sizes;
    double g1_ms = 0.0, g2_ms = 0.0, g3_ms = 0.0;
    cu_hift.reset(42u);
    CHECK(stream_all(cu_hift, cu_graph_p1, g1_sizes, g1_ms), ("T2wHift CUDA graph pass 1 failed: " + err).c_str());
    cu_hift.reset(42u);
    CHECK(stream_all(cu_hift, cu_graph_pcm, g2_sizes, g2_ms), ("T2wHift CUDA graph pass 2 failed: " + err).c_str());
    const size_t hift_graphs_p2 = cu_hift.cuda_graph_cache_size();
    CHECK(hift_graphs_p2 > 0u, "T2wHift CUDA graph capture produced 0 cached graphs on pass 2");
    cu_hift.reset(42u);
    CHECK(stream_all(cu_hift, cu_graph_pcm2, g3_sizes, g3_ms), ("T2wHift CUDA graph pass 3 failed: " + err).c_str());
    const size_t hift_graphs_p3 = cu_hift.cuda_graph_cache_size();
    CHECK(hift_graphs_p3 > 0u, "T2wHift CUDA graph cache unexpectedly empty after replay pass 3");

    bool g1_fin = false, g2_fin = false, g3_fin = false;
    (void)compute_rms(cu_graph_p1, g1_fin);
    const float rms_cu = compute_rms(cu_graph_pcm, g2_fin);
    (void)compute_rms(cu_graph_pcm2, g3_fin);
    CHECK(g1_fin && g2_fin && g3_fin, "T2wHift CUDA graph PCM contains NaN/Inf");
    CHECK(cu_graph_p1.size() == cpu_pcm.size() && g1_sizes == cpu_sizes &&
          cu_graph_pcm.size() == cpu_pcm.size() && g2_sizes == cpu_sizes &&
          cu_graph_pcm2.size() == cpu_pcm.size() && g3_sizes == cpu_sizes,
          "T2wHift CUDA graph vs CPU sample count mismatch");

    const double cos_cpu_graph = cosine_sim(cpu_pcm.data(), cu_graph_pcm.data(), cpu_pcm.size());
    const double cos_eg_p1 = cosine_sim(cu_eager_pcm.data(), cu_graph_p1.data(), cu_eager_pcm.size());
    const double cos_eg_g = cosine_sim(cu_eager_pcm.data(), cu_graph_pcm.data(), cu_eager_pcm.size());
    const double cos_eg_g2 = cosine_sim(cu_eager_pcm.data(), cu_graph_pcm2.data(), cu_eager_pcm.size());
    const float eg_mad = max_abs_diff(cu_eager_pcm.data(), cu_graph_pcm.data(), cu_eager_pcm.size());
    const float det_diff = max_abs_diff(cu_graph_pcm.data(), cu_graph_pcm2.data(), cu_graph_pcm.size());
    const double speedup = (g3_ms > 0.0) ? (cpu_ms / g3_ms) : 0.0;
    std::printf("[INFO] real_t2w_hift cuda: samples=%zu cpu=%.2f ms eager=%.2f ms graph_cap=%.2f ms "
                "graph=%.2f ms graphs=%zu speedup=%.2fx cpu_vs_eager_cos=%.6f cpu_vs_graph_cos=%.6f "
                "eager_vs_graph_cos=%.9f rms_cpu=%.5f rms_eager=%.5f rms_graph=%.5f "
                "cpu_max_abs=%.5f eg_max_abs=%.6f reset_diff=%.6f alloc=%zu B vram_delta=%lld B\n",
                cpu_pcm.size(), cpu_ms, eager_ms, g2_ms, g3_ms, hift_graphs_p3, speedup,
                cos_cpu_eager, cos_cpu_graph, cos_eg_g, rms_cpu, rms_eager, rms_cu,
                mad_cpu_eager, eg_mad, det_diff, cu_hift.gpu_alloc_bytes(), vram_delta);
    std::fflush(stdout);

    CHECK(cos_cpu_graph >= 0.9999, "T2wHift CPU vs CUDA graph min_cos < 0.9999");
    CHECK(cos_eg_p1 >= 0.99999 && cos_eg_g >= 0.99999 && cos_eg_g2 >= 0.99999,
          "T2wHift CUDA eager vs graph min_cos < 0.99999");
    CHECK(det_diff < 1e-4f, "T2wHift CUDA graph reset max_diff >= 1e-4");
    cu_hift.set_cuda_graph_enabled(false);
    CHECK(cu_hift.cuda_graph_cache_size() == 0u,
          "T2wHift set_cuda_graph_enabled(false) did not clear graph cache");
    std::printf("[PASS] test_real_t2w_hift_parity (cuda, gpu_stft_istft+eager+graph)\n");
    std::fflush(stdout);
    return true;
}

bool test_real_t2w_end_to_end(const std::string& t2w_dir, const std::string& out_wav) {
    strata_omni::Token2Wav t2w;
    std::string err;
    const bool use_metal = strata_omni::T2wDit::metal_available();
    const bool use_cuda = !use_metal && strata_omni::T2wDit::cuda_available();
    const bool loaded_ok = use_cuda ? t2w.load_cuda(t2w_dir, err)
                                    : t2w.load(t2w_dir, use_metal, err);
    CHECK(loaded_ok, ("Token2Wav load failed: " + err).c_str());

    auto run_stream = [&](std::vector<float>& pcm_all,
                          strata_omni::Token2Wav::StepStats& total_st,
                          double& total_ms) -> bool {
        pcm_all.clear();
        total_st = strata_omni::Token2Wav::StepStats{};
        const auto t0 = Clock::now();
        constexpr int kTotal = 94;
        constexpr int kUnit = 25;
        for (int pos = 0; pos < kTotal; pos += kUnit) {
            const int cnt = std::min(kUnit, kTotal - pos);
            const bool is_final = (pos + cnt >= kTotal);
            std::vector<float> chunk;
            strata_omni::Token2Wav::StepStats st;
            if (!t2w.feed_unit(kOfficialT2wTokens + pos, cnt, /*force_flush=*/true, is_final,
                               chunk, err, &st)) {
                return false;
            }
            pcm_all.insert(pcm_all.end(), chunk.begin(), chunk.end());
            total_st.conformer_ms += st.conformer_ms;
            total_st.dit_ms += st.dit_ms;
            total_st.hift_ms += st.hift_ms;
            total_st.mel_frames += st.mel_frames;
            total_st.pcm_samples += st.pcm_samples;
        }
        total_ms = elapsed_ms(t0);
        return true;
    };

    // Warmup + reset for steady-state latency and deterministic seed=42
    std::vector<float> pcm_warm, pcm1, pcm2;
    strata_omni::Token2Wav::StepStats st_warm, st1, st2;
    double ms_warm = 0.0, ms1 = 0.0, ms2 = 0.0;
    CHECK(run_stream(pcm_warm, st_warm, ms_warm), ("Token2Wav warmup failed: " + err).c_str());

    t2w.reset(42u);
    CHECK(run_stream(pcm1, st1, ms1), ("Token2Wav run 1 failed: " + err).c_str());

    auto compute_rms_peak = [](const std::vector<float>& v, float& rms_out, float& peak_out, bool& all_fin) {
        double sq = 0.0;
        float pk = 0.0f;
        all_fin = true;
        for (float x : v) {
            if (!std::isfinite(x)) { all_fin = false; continue; }
            sq += static_cast<double>(x) * x;
            const float ax = std::fabs(x);
            if (ax > pk) pk = ax;
        }
        rms_out = v.empty() ? 0.0f : static_cast<float>(std::sqrt(sq / static_cast<double>(v.size())));
        peak_out = pk;
    };

    float rms1 = 0.0f, peak1 = 0.0f;
    bool fin1 = false;
    compute_rms_peak(pcm1, rms1, peak1, fin1);
    const double audio_s = static_cast<double>(pcm1.size()) / static_cast<double>(t2w.sample_rate());
    const double rtf = (audio_s > 0.0) ? ((ms1 / 1000.0) / audio_s) : 0.0;
    const char* t2w_bname = t2w.using_metal() ? "metal" : (t2w.using_cuda() ? "cuda" : "cpu");
    std::printf("[INFO] real_t2w_e2e (%s): samples=%zu audio_s=%.3f conf=%.2f ms dit=%.2f ms hift=%.2f ms total=%.2f ms RTF=%.4f rms=%.5f peak=%.5f alloc=%zu B\n",
                t2w_bname,
                pcm1.size(), audio_s, st1.conformer_ms, st1.dit_ms, st1.hift_ms, ms1, rtf, rms1, peak1,
                t2w.gpu_alloc_bytes());
    std::fflush(stdout);

    CHECK(pcm1.size() >= 48000u, "Token2Wav synthesized audio shorter than 2.0s (< 48000 samples)");
    CHECK(fin1, "Token2Wav output contains NaN/Inf");
    CHECK(rms1 > 0.02f, "Token2Wav output RMS <= 0.02 (near silence)");
    CHECK(peak1 > 0.1f && peak1 <= 1.0f, "Token2Wav output peak outside (0.1, 1.0]");

    // Deterministic reset reproducibility check
    t2w.reset(42u);
    CHECK(run_stream(pcm2, st2, ms2), ("Token2Wav post-reset run 2 failed: " + err).c_str());
    float rms2 = 0.0f, peak2 = 0.0f;
    bool fin2 = false;
    compute_rms_peak(pcm2, rms2, peak2, fin2);
    CHECK(fin2 && pcm2.size() == pcm1.size(), "Token2Wav reset sample count mismatch");
    const float diff = max_abs_diff(pcm1.data(), pcm2.data(), pcm1.size());
    std::printf("[INFO] real_t2w_e2e reset check: rms1=%.5f rms2=%.5f max_diff=%.6f\n", rms1, rms2, diff);
    CHECK(std::fabs(rms1 - rms2) < 1e-5f, "Token2Wav reset RMS mismatch");
    CHECK(diff < 1e-4f, "Token2Wav reset max_diff >= 1e-4");

    if (!out_wav.empty()) {
        CHECK(strata_omni::write_wav_24k_mono_i16(out_wav, pcm1, err),
              ("write_wav_24k_mono_i16 failed: " + err).c_str());
        std::printf("[INFO] real_t2w_e2e wrote WAV: %s\n", out_wav.c_str());
    }

    std::printf("[PASS] test_real_t2w_end_to_end\n");
    return true;
}

bool test_tts_cap_apple_tight_uma_ctx() {
    constexpr uint64_t GiB = uint64_t(1) << 30;
    // 1. Strict Apple10 <= 18 GiB UMA whitelist with autotune=true caps n_ctx > 1024 to 1024.
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 16ULL * GiB, true, true, true) == 1024,
          "Apple10 16 GiB UMA autotune=true must cap n_ctx=4096 to 1024");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(2048, 16ULL * GiB, true, true, true) == 1024,
          "Apple10 16 GiB UMA autotune=true must cap n_ctx=2048 to 1024");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(1025, 16ULL * GiB, true, true, true) == 1024,
          "Apple10 16 GiB UMA autotune=true must cap n_ctx=1025 to 1024");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 18ULL * GiB, true, true, true) == 1024,
          "Apple10 18 GiB UMA boundary autotune=true must cap n_ctx=4096 to 1024");

    // 2. Atomic STRATA_METAL_AUTOTUNE=0 rollback keeps 4096 unchanged on Apple10 16 GiB UMA.
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 16ULL * GiB, true, true, false) == 4096,
          "Apple10 16 GiB UMA autotune=false must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 18ULL * GiB, true, true, false) == 4096,
          "Apple10 18 GiB UMA autotune=false must keep n_ctx=4096");

    // 3. Zero-extrapolation: non-Apple10 (M1/M2/M3/M4 16 GiB) and non-UMA stay byte-identical at 4096.
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 16ULL * GiB, true, false, true) == 4096,
          "non-Apple10 (M1..M4) 16 GiB UMA must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 18ULL * GiB, true, false, true) == 4096,
          "non-Apple10 18 GiB UMA must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 16ULL * GiB, false, true, true) == 4096,
          "non-UMA (has_unified_memory=false) must keep n_ctx=4096");

    // 4. > 18 GiB Apple10 (24 GiB, 32 GiB, 64 GiB) and 0 (unknown) stay byte-identical.
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 18ULL * GiB + 1ULL, true, true, true) == 4096,
          "Apple10 18 GiB + 1 B must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 24ULL * GiB, true, true, true) == 4096,
          "Apple10 24 GiB must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 32ULL * GiB, true, true, true) == 4096,
          "Apple10 32 GiB must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 64ULL * GiB, true, true, true) == 4096,
          "Apple10 64 GiB must keep n_ctx=4096");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 0ULL, true, true, true) == 4096,
          "unknown physical memory (0) must keep n_ctx=4096");

    // 5. gguf_n_ctx <= 1024 stays untouched even on Apple10 16 GiB UMA with autotune=true.
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(1024, 16ULL * GiB, true, true, true) == 1024,
          "Apple10 16 GiB must preserve n_ctx=1024");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(512, 16ULL * GiB, true, true, true) == 512,
          "Apple10 16 GiB must preserve n_ctx=512");
    CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(0, 16ULL * GiB, true, true, true) == 0,
          "Apple10 16 GiB must preserve n_ctx=0");

    // 6. Live STRATA_METAL_AUTOTUNE env helper (unset / truthy vs 0/off/false/no rollback).
    {
        struct ScopedEnvGuard {
            const char* name;
            bool had_old = false;
            std::string old_val;
            explicit ScopedEnvGuard(const char* n) : name(n) {
                if (const char* cur = std::getenv(name)) {
                    had_old = true;
                    old_val = cur;
                }
            }
            void set(const char* v) const {
#if defined(_WIN32)
                _putenv_s(name, v ? v : "");
#else
                if (v) setenv(name, v, 1);
                else unsetenv(name);
#endif
            }
            ~ScopedEnvGuard() { set(had_old ? old_val.c_str() : nullptr); }
        } env_guard("STRATA_METAL_AUTOTUNE");

        env_guard.set(nullptr);
        CHECK(strata_omni::tts_metal_autotune_enabled(), "unset STRATA_METAL_AUTOTUNE must be enabled");
        CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 16ULL * GiB, true, true,
                                                       strata_omni::tts_metal_autotune_enabled()) == 1024,
              "unset STRATA_METAL_AUTOTUNE must cap Apple10 16 GiB to 1024");

        for (const char* on_val : {"", "1", "on", "TRUE", "yes", "auto"}) {
            env_guard.set(on_val);
            CHECK(strata_omni::tts_metal_autotune_enabled(),
                  "empty/truthy STRATA_METAL_AUTOTUNE must stay enabled");
        }
        for (const char* off_val : {"0", "off", "OFF", "false", "False", "no", "NO"}) {
            env_guard.set(off_val);
            CHECK(!strata_omni::tts_metal_autotune_enabled(),
                  "falsy STRATA_METAL_AUTOTUNE must disable cap");
            CHECK(strata_omni::cap_apple_tight_uma_tts_ctx(4096, 16ULL * GiB, true, true,
                                                           strata_omni::tts_metal_autotune_enabled()) == 4096,
                  "STRATA_METAL_AUTOTUNE falsy must keep Apple10 16 GiB at 4096");
        }
    }

    // 7. Synthetic n_ctx=1024 boundary wrap-reset check: fits up to 1024 without reset, then cleanly
    //    auto-resets on overflow and reproduces identical greedy output.
    {
        strata_omni::TtsLlamaConfig wcfg;
        wcfg.n_layers = 1;
        wcfg.n_embd = 32;
        wcfg.n_ff = 64;
        wcfg.n_head = 2;
        wcfg.n_kv_head = 2;
        wcfg.head_dim = 16;
        wcfg.n_ctx = 1024;
        wcfg.audio_vocab = 64;
        wcfg.audio_eos_token_id = 63;
        wcfg.text_vocab = 128;
        wcfg.audio_bos_token_id = 100;
        wcfg.text_eos_token_id = 101;
        wcfg.llm_hidden_dim = 32;
        wcfg.proj_hidden_dim = 32;

        strata_omni::TtsLlama wrap_m;
        std::string err;
        const bool use_mtl = strata_omni::TtsLlama::metal_available();
        CHECK(wrap_m.load_synthetic(wcfg, use_mtl, 20270102ULL, err),
              ("n_ctx=1024 wrap synthetic load failed: " + err).c_str());

        const int n_tok = 500;  // n_cond = 501
        std::vector<int32_t> tids(static_cast<size_t>(n_tok));
        std::vector<float> hid(static_cast<size_t>(n_tok) * static_cast<size_t>(wcfg.llm_hidden_dim));
        for (int i = 0; i < n_tok; ++i) tids[static_cast<size_t>(i)] = (i * 7 + 3) % wcfg.text_vocab;
        for (size_t i = 0; i < hid.size(); ++i) hid[i] = std::sin(static_cast<float>(i) * 0.09f);

        strata_omni::TtsSampleParams sp;
        sp.temp = 0.0f;
        strata_omni::TtsStepResult r1, r2, r3;
        CHECK(wrap_m.step(tids.data(), hid.data(), n_tok, 10, sp, r1, err, false),
              ("n_ctx=1024 step 1 failed: " + err).c_str());
        const int p1 = wrap_m.n_past();
        CHECK(p1 >= 501 && p1 <= 511, "n_ctx=1024 step 1 n_past out of expected [501, 511]");

        // Step 2: p1 + 501 + 10 <= 1022 <= 1024 -> fits inside 1024 without auto-reset.
        CHECK(wrap_m.step(tids.data(), hid.data(), n_tok, 10, sp, r2, err, false),
              ("n_ctx=1024 step 2 failed: " + err).c_str());
        const int p2 = wrap_m.n_past();
        CHECK(p2 > p1 && p2 <= 1024, "n_ctx=1024 step 2 must accumulate within 1024 without premature reset");

        // Step 3: p2 + 501 + 10 > 1024 -> triggers auto-reset and reproduces step 1 identically.
        CHECK(wrap_m.step(tids.data(), hid.data(), n_tok, 10, sp, r3, err, false),
              ("n_ctx=1024 step 3 wrap failed: " + err).c_str());
        CHECK(wrap_m.n_past() == p1, "n_ctx=1024 step 3 wrap must reset n_past back to p1");
        CHECK(r3.codes == r1.codes && r3.hit_eos == r1.hit_eos,
              "n_ctx=1024 step 3 wrap must reproduce step 1 greedy codes");
    }

    std::printf("[PASS] test_tts_cap_apple_tight_uma_ctx (Apple10<=18G UMA whitelist + STRATA_METAL_AUTOTUNE rollback + n_ctx=1024 wrap)\n");
    std::fflush(stdout);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string audio_gguf;
    std::string wav_path;
    std::string tts_gguf;
    std::string proj_gguf;
    std::string t2w_dir;
    std::string out_wav;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* opt) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s requires a value\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--audio") audio_gguf = next("--audio");
        else if (a == "--wav") wav_path = next("--wav");
        else if (a == "--tts") tts_gguf = next("--tts");
        else if (a == "--projector") proj_gguf = next("--projector");
        else if (a == "--t2w-dir") t2w_dir = next("--t2w-dir");
        else if (a == "--out-wav") out_wav = next("--out-wav");
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    std::printf("[INFO] backend_avail: metal=%d cuda=%d\n",
                strata_omni::AudioWhisper::metal_available() ? 1 : 0,
                strata_omni::AudioWhisper::cuda_available() ? 1 : 0);
    std::fflush(stdout);

    test_mel_stft();
    test_sve1_and_wav_roundtrip();
    test_projector_l2norm_relu();
    test_whisper_kv_wrap_and_parity();
    test_tts_sampler_and_synthetic_parity();
    test_tts_text_eos_synthetic();
    test_tts_cap_apple_tight_uma_ctx();
    test_malformed_gguf_rejection();
    test_whisper_cuda_kbias_gguf();
    test_t2w_malformed_rejection();
    test_t2w_dit_synthetic_metal_parity();

    if (!audio_gguf.empty()) {
        test_real_audio_parity(audio_gguf, wav_path);
    }
    if (!tts_gguf.empty()) {
        test_real_tts_parity(tts_gguf, proj_gguf);
    }
    if (!t2w_dir.empty()) {
        test_real_t2w_conformer_parity(t2w_dir);
        test_real_t2w_dit_parity(t2w_dir);
        if (strata_omni::T2wHift::metal_available() || !strata_omni::T2wHift::cuda_available()) {
            test_real_t2w_hift_metal_parity(t2w_dir);
        }
        test_real_t2w_hift_parity(t2w_dir);
        test_real_t2w_end_to_end(t2w_dir, out_wav);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "test_omni FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("test_omni ALL PASSED\n");
    return 0;
}
