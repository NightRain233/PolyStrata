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

        std::printf("[PASS] test_whisper_kv_wrap_and_parity (30s wrap exact, synth cos1=%.6f cos2=%.6f)\n",
                    cos1, cos2);
    } else {
        std::printf("[PASS] test_whisper_kv_wrap_and_parity (30s wrap exact, Metal skipped)\n");
    }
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
        std::printf("[PASS] test_tts_sampler_and_synthetic_parity (steps=%zu, codes exact, min_cos=%.6f)\n",
                    r1.step_logits.size(), min_cos);
    } else {
        std::printf("[PASS] test_tts_sampler_and_synthetic_parity (sampler + CPU reset/wrap OK, Metal skipped)\n");
    }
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
                           strata_omni::TtsStepResult& res_eos_out,
                           strata_omni::TtsStepResult& res_flush_out) -> bool {
        strata_omni::TtsLlama m;
        std::string err;
        CHECK(m.load_synthetic(cfg, use_metal, 248101ULL, err),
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
        CHECK(m_hi.load_synthetic(bad_hi, use_metal, 248101ULL, err), err.c_str());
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
        CHECK(m_neg.load_synthetic(bad_neg, use_metal, 248101ULL, err), err.c_str());
        err.clear();
        CHECK(!m_neg.step(tok_ids, hidden.data(), 4, 2, sp, r_tmp, err, false, true) && !err.empty(),
              "negative text_eos_token_id must fail cleanly when append_text_eos=true");

        // n_ctx guard must use actual n_cond (n_tok + 2 when append_text_eos=true).
        strata_omni::TtsLlamaConfig tight = cfg;
        tight.n_ctx = 6;
        strata_omni::TtsLlama m_tight;
        CHECK(m_tight.load_synthetic(tight, use_metal, 248101ULL, err), err.c_str());
        CHECK(m_tight.step(tok_ids, hidden.data(), 4, 1, sp, r_tmp, err, false, false),
              "tight n_ctx=6 with n_tok=4 must succeed for append_text_eos=false (n_cond=5)");
        m_tight.reset();
        err.clear();
        CHECK(!m_tight.step(tok_ids, hidden.data(), 4, 1, sp, r_tmp, err, false, true) && !err.empty(),
              "tight n_ctx=6 with n_tok=4 must fail for append_text_eos=true (n_cond=6 >= n_ctx)");
        return true;
    };

    strata_omni::TtsStepResult cpu_eos, cpu_flush;
    if (!run_backend(false, cpu_eos, cpu_flush)) return false;

    if (strata_omni::TtsLlama::metal_available()) {
        strata_omni::TtsStepResult mtl_eos, mtl_flush;
        if (!run_backend(true, mtl_eos, mtl_flush)) return false;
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
    } else {
        std::printf("[PASS] test_tts_text_eos_synthetic (CPU +1 n_past, 0-tok flush & bounds OK, Metal skipped)\n");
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
    if (!strata_omni::AudioWhisper::metal_available()) {
        std::printf("[PASS] real_audio (CPU only: tokens=%d, out_dim=%d, %.2f ms)\n", cpu_toks, out_dim, cpu_ms);
        return true;
    }

    strata_omni::AudioWhisper mtl_m;
    CHECK(mtl_m.load(audio_gguf, true, err), ("AudioWhisper Metal load failed: " + err).c_str());

    // Warmup + reset so steady-state timing excludes first-call Metal JIT/paging
    std::vector<float> mtl_out1, mtl_out2;
    int mtl_toks = 0;
    CHECK(mtl_m.encode(pcm.data(), static_cast<int>(pcm.size()), mtl_out1, mtl_toks, err),
          ("AudioWhisper Metal warmup failed: " + err).c_str());
    mtl_m.reset();

    const auto t_m0 = Clock::now();
    CHECK(mtl_m.encode(pcm.data(), static_cast<int>(pcm.size()), mtl_out1, mtl_toks, err),
          ("AudioWhisper Metal encode failed: " + err).c_str());
    const double mtl_ms = elapsed_ms(t_m0);

    CHECK(mtl_toks == cpu_toks && mtl_out1.size() == cpu_out1.size(), "AudioWhisper CPU vs Metal shape mismatch");

    double min_cos = 1.0, sum_cos = 0.0;
    for (int t = 0; t < cpu_toks; ++t) {
        const double c = cosine_sim(cpu_out1.data() + static_cast<size_t>(t) * out_dim,
                                    mtl_out1.data() + static_cast<size_t>(t) * out_dim,
                                    static_cast<size_t>(out_dim));
        if (c < min_cos) min_cos = c;
        sum_cos += c;
    }
    const double mean_cos = sum_cos / cpu_toks;
    const float mad = max_abs_diff(cpu_out1.data(), mtl_out1.data(), cpu_out1.size());
    std::printf("[INFO] real_audio chunk1: tokens=%d dim=%d cpu=%.2f ms metal=%.2f ms min_cos=%.6f mean_cos=%.6f max_abs=%.5f\n",
                cpu_toks, out_dim, cpu_ms, mtl_ms, min_cos, mean_cos, mad);
    CHECK(min_cos >= 0.9995 && mean_cos >= 0.99995, "AudioWhisper CPU vs Metal parity below threshold");

    // Chunk 2 streaming KV parity (when chunk fits twice inside 30s)
    if (cpu_m.kv_len() * 2 <= cpu_m.config().n_audio_ctx) {
        int c2_toks = 0, m2_toks = 0;
        CHECK(cpu_m.encode(pcm.data(), static_cast<int>(pcm.size()), cpu_out2, c2_toks, err), err.c_str());
        CHECK(mtl_m.encode(pcm.data(), static_cast<int>(pcm.size()), mtl_out2, m2_toks, err), err.c_str());
        double min_cos2 = 1.0, sum_cos2 = 0.0;
        for (int t = 0; t < c2_toks; ++t) {
            const double c = cosine_sim(cpu_out2.data() + static_cast<size_t>(t) * out_dim,
                                        mtl_out2.data() + static_cast<size_t>(t) * out_dim,
                                        static_cast<size_t>(out_dim));
            if (c < min_cos2) min_cos2 = c;
            sum_cos2 += c;
        }
        const double mean_cos2 = sum_cos2 / c2_toks;
        std::printf("[INFO] real_audio chunk2 (kv_len=%d): min_cos=%.6f mean_cos=%.6f\n", mtl_m.kv_len(), min_cos2, mean_cos2);
        CHECK(min_cos2 >= 0.9995 && mean_cos2 >= 0.9999, "AudioWhisper streaming chunk 2 CPU vs Metal parity below threshold");
    }

    // Reset reproducibility check
    mtl_m.reset();
    std::vector<float> mtl_again;
    int mtl_again_toks = 0;
    CHECK(mtl_m.encode(pcm.data(), static_cast<int>(pcm.size()), mtl_again, mtl_again_toks, err), err.c_str());
    CHECK(max_abs_diff(mtl_out1.data(), mtl_again.data(), mtl_out1.size()) < 1e-5f,
          "AudioWhisper Metal reset reproducibility failed");

    std::printf("[PASS] test_real_audio_parity\n");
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

    if (!strata_omni::TtsLlama::metal_available()) {
        std::printf("[PASS] real_tts (CPU only: codes=%zu, eos=%d, %.2f ms)\n",
                    cpu_res.codes.size(), cpu_res.hit_eos ? 1 : 0, cpu_ms);
        return true;
    }

    strata_omni::TtsLlama mtl_t;
    CHECK(mtl_t.load(tts_gguf, proj_gguf, true, err), ("TtsLlama Metal load failed: " + err).c_str());

    // Warmup + reset for steady-state timing
    strata_omni::TtsStepResult mtl_warm, mtl_res, mtl_res2;
    CHECK(mtl_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, mtl_warm, err, false),
          ("TtsLlama Metal warmup failed: " + err).c_str());
    mtl_t.reset();

    const auto t_m0 = Clock::now();
    CHECK(mtl_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, mtl_res, err, true),
          ("TtsLlama Metal step failed: " + err).c_str());
    const double mtl_ms = elapsed_ms(t_m0);

    const size_t min_steps = std::min(cpu_res.step_logits.size(), mtl_res.step_logits.size());
    double min_cos = 1.0, sum_cos = 0.0;
    for (size_t s = 0; s < min_steps; ++s) {
        const double c = cosine_sim(cpu_res.step_logits[s].data(),
                                    mtl_res.step_logits[s].data(),
                                    static_cast<size_t>(cfg.audio_vocab));
        if (c < min_cos) min_cos = c;
        sum_cos += c;
    }
    const double mean_cos = (min_steps == 0) ? 1.0 : (sum_cos / min_steps);

    size_t matched = 0;
    const size_t min_len = std::min(cpu_res.codes.size(), mtl_res.codes.size());
    for (size_t i = 0; i < min_len; ++i) {
        if (cpu_res.codes[i] == mtl_res.codes[i]) ++matched;
    }
    std::printf("[INFO] real_tts (steps=%zu/%zu, eos=%d/%d): cpu=%.2f ms metal=%.2f ms min_cos=%.6f mean_cos=%.6f codes_match=%zu/%zu\n",
                cpu_res.step_logits.size(), mtl_res.step_logits.size(),
                cpu_res.hit_eos ? 1 : 0, mtl_res.hit_eos ? 1 : 0,
                cpu_ms, mtl_ms, min_cos, mean_cos, matched, cpu_res.codes.size());

    CHECK(mtl_res.step_logits.size() == cpu_res.step_logits.size(),
          "TtsLlama CPU vs Metal generated step count mismatch");
    CHECK(min_cos >= 0.999, "TtsLlama CPU vs Metal logits min_cos < 0.999");
    CHECK(mtl_res.hit_eos == cpu_res.hit_eos && mtl_res.codes == cpu_res.codes,
          "TtsLlama CPU vs Metal greedy argmax S3 codes diverged");

    // TTS_RESET reproducibility check
    mtl_t.reset();
    CHECK(mtl_t.step(tok_ids, hidden.data(), n_tok, max_steps, greedy, mtl_res2, err, true),
          ("TtsLlama Metal post-reset step failed: " + err).c_str());
    CHECK(mtl_res2.codes == mtl_res.codes && mtl_res2.hit_eos == mtl_res.hit_eos,
          "TtsLlama Metal reset reproducibility codes mismatch");
    for (size_t s = 0; s < mtl_res.step_logits.size(); ++s) {
        CHECK(max_abs_diff(mtl_res.step_logits[s].data(), mtl_res2.step_logits[s].data(),
                           static_cast<size_t>(cfg.audio_vocab)) < 1e-5f,
              "TtsLlama Metal reset reproducibility logits mismatch");
    }

    std::printf("[PASS] test_real_tts_parity (reset reproducible)\n");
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

bool write_minimal_gguf(const std::string& path,
                        const std::vector<MiniGgufKvU32>& u32s,
                        const std::vector<MiniGgufKvF32Arr>& arrs,
                        const std::vector<MiniGgufTensor>& tensors) {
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
    for (const auto& t : tensors) {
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
        const std::vector<uint8_t> zeros(pad + static_cast<size_t>(data_off), 0u);
        if (!zeros.empty()) ok = w(zeros.data(), zeros.size());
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

static constexpr int32_t kOfficialT2wTokens[94] = {
    1493, 4299, 4218, 2049, 528,  2752, 4850, 4569, 4575, 6372, 2127, 4068, 2312, 4993, 4769, 2300,
    226,  2175, 2160, 2152, 6311, 6065, 4859, 5102, 4615, 6534, 6426, 1763, 2249, 2209, 5938, 1725,
    6048, 3816, 6058, 958,  63,   4460, 5914, 2379, 735,  5319, 4593, 2328, 890,  35,   751,  1483,
    1484, 1483, 2112, 303,  4753, 2301, 5507, 5588, 5261, 5744, 5501, 2341, 2001, 2252, 2344, 1860,
    2031, 414,  4366, 4366, 6059, 5300, 4814, 5092, 5100, 1923, 3054, 4320, 4296, 2148, 4371, 5831,
    5084, 5027, 4946, 4946, 2678, 575,  575,  521,  518,  638,  1367, 2804, 3402, 4299,
};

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

    if (!strata_omni::T2wDit::metal_available()) {
        std::printf("[PASS] test_real_t2w_dit_parity (CPU only: T=%d, %.2f ms)\n", T, cpu_ms);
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
    std::printf("[INFO] real_t2w_dit: T=%d cpu=%.2f ms metal=%.2f ms min_cos=%.6f mean_cos=%.6f max_abs=%.5f\n",
                T, cpu_ms, mtl_ms, min_cos, mean_cos, mad);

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

bool test_real_t2w_hift_metal_parity(const std::string& t2w_dir) {
    const std::filesystem::path dir(t2w_dir);
    std::string err;

    strata_omni::T2wConformer conf;
    CHECK(conf.load((dir / "encoder.gguf").string(),
                    (dir / "flow_extra.gguf").string(),
                    (dir / "prompt_cache.gguf").string(), err),
          ("T2wConformer load failed: " + err).c_str());

    const auto& pinfo = conf.prompt_info();
    strata_omni::T2wDit dit;
    CHECK(dit.load((dir / "flow_matching.gguf").string(), strata_omni::T2wDit::metal_available(), err),
          ("T2wDit load failed: " + err).c_str());
    CHECK(dit.init_prompt_cache(pinfo.est_cnn_cache.data(), pinfo.est_cnn_cache.size(),
                                pinfo.est_att_cache.data(), pinfo.est_att_cache.size(),
                                pinfo.prompt_frames, pinfo.n_timesteps, err),
          ("T2wDit init_prompt_cache failed: " + err).c_str());
    dit.reset_to_prompt(42u);

    // Generate the exact chunked streaming mel sequence matching Token2Wav::feed_unit on 94 tokens.
    struct MelChunk {
        std::vector<float> mel_ct;
        int n_frames = 0;
        bool is_final = false;
    };
    std::vector<MelChunk> chunks;
    std::vector<int32_t> pending;
    size_t total_mel_frames = 0;
    auto push_window = [&](const int32_t* toks, int n_toks, bool is_final) -> bool {
        MelChunk mc;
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
            CHECK(push_window(pending.data(), static_cast<int>(wcnt), /*is_final=*/false),
                  ("mel generation failed: " + err).c_str());
            const size_t consumed = std::min<size_t>(25u, wcnt - 3u);
            pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(consumed));
        }
        if (is_final) {
            CHECK(push_window(pending.empty() ? nullptr : pending.data(),
                              static_cast<int>(pending.size()), /*is_final=*/true),
                  ("final mel generation failed: " + err).c_str());
            pending.clear();
        }
    }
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

bool test_real_t2w_end_to_end(const std::string& t2w_dir, const std::string& out_wav) {
    strata_omni::Token2Wav t2w;
    std::string err;
    const bool use_metal = strata_omni::T2wDit::metal_available();
    CHECK(t2w.load(t2w_dir, use_metal, err), ("Token2Wav load failed: " + err).c_str());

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
    std::printf("[INFO] real_t2w_e2e (%s): samples=%zu audio_s=%.3f conf=%.2f ms dit=%.2f ms hift=%.2f ms total=%.2f ms RTF=%.4f rms=%.5f peak=%.5f\n",
                t2w.using_metal() ? "metal" : "cpu",
                pcm1.size(), audio_s, st1.conformer_ms, st1.dit_ms, st1.hift_ms, ms1, rtf, rms1, peak1);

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

    test_mel_stft();
    test_sve1_and_wav_roundtrip();
    test_projector_l2norm_relu();
    test_whisper_kv_wrap_and_parity();
    test_tts_sampler_and_synthetic_parity();
    test_tts_text_eos_synthetic();
    test_malformed_gguf_rejection();
    test_t2w_malformed_rejection();

    if (!audio_gguf.empty()) {
        test_real_audio_parity(audio_gguf, wav_path);
    }
    if (!tts_gguf.empty()) {
        test_real_tts_parity(tts_gguf, proj_gguf);
    }
    if (!t2w_dir.empty()) {
        test_real_t2w_dit_parity(t2w_dir);
        test_real_t2w_hift_metal_parity(t2w_dir);
        test_real_t2w_end_to_end(t2w_dir, out_wav);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "test_omni FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("test_omni ALL PASSED\n");
    return 0;
}
