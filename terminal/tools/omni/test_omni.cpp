// terminal/tools/omni/test_omni.cpp - L1 unit tests and real-model CPU vs Metal parity suite for strata-omni.
//
// Usage:
//   test_omni                                                   # synthetic unit tests only (no GGUF needed)
//   test_omni --audio <audio.gguf> [--wav <16k.wav>] \
//             --tts <tts.gguf> [--projector <proj.gguf>]        # synthetic + real-model CPU vs Metal parity
#include "audio_whisper.hpp"
#include "tts_llama.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

}  // namespace

int main(int argc, char** argv) {
    std::string audio_gguf;
    std::string wav_path;
    std::string tts_gguf;
    std::string proj_gguf;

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
    test_malformed_gguf_rejection();

    if (!audio_gguf.empty()) {
        test_real_audio_parity(audio_gguf, wav_path);
    }
    if (!tts_gguf.empty()) {
        test_real_tts_parity(tts_gguf, proj_gguf);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "test_omni FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("test_omni ALL PASSED\n");
    return 0;
}
