#include "strata/poly/kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace g = strata::gpu;
namespace p = strata::poly;
void ck(g::Error e) { if(e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
struct Dev {
    void* ptr;
    explicit Dev(size_t n) { ck(g::malloc_device_raw(&ptr, n)); }
    ~Dev() { g::free_device(ptr); }
    float* f() { return static_cast<float*>(ptr); }
    int32_t* i32() { return static_cast<int32_t*>(ptr); }
    void put(const void* x,size_t n) { ck(g::memcpy_sync(ptr,x,n,g::kHostToDevice)); }
    std::vector<float> read(size_t n) { std::vector<float> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
    std::vector<int32_t> read_i32(size_t n) { std::vector<int32_t> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
};
bool near(float a, double b) { return std::isfinite(a) && std::abs(a-b) <= 3e-5 * (1+std::abs(b)); }

// Exact CPU reference matching Engine::route_cached() (engine.cpp:6470-6477) for gate == 4 (kGateSoftmaxLogitAdd):
// Top-K selected by `logits * in_scale + bias` (lower expert index wins ties), final weights are softmax over ONLY
// the chosen `n_used` unbiased scaled logits `exp(raw[id_k] - mx_chosen) / sum`, then optional norm / escale / w_scale.
static void cpu_route_gate4(const float* logits, int n_expert, int n_used, int rows, float in_scale,
                            const float* bias, const float* escale, bool norm, float w_scale,
                            std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
    for (int r = 0; r < rows; ++r) {
        const float* lg = logits + size_t(r) * size_t(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            raw[size_t(e)] = lg[e] * in_scale;
            pick[size_t(e)] = raw[size_t(e)] + (bias ? bias[e] : 0.0f);
        }
        int32_t* rid = ids.data() + size_t(r) * size_t(n_used);
        float* rw = w.data() + size_t(r) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e) {
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            }
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        float mx = raw[size_t(rid[0])];
        for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            rw[k] = std::exp(raw[size_t(rid[k])] - mx);
            sum += rw[k];
        }
        for (int k = 0; k < n_used; ++k) {
            if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
            if (escale) rw[k] *= escale[rid[k]];
            if (w_scale != 0.0f) rw[k] *= w_scale;
        }
    }
}

static int check_route_gate4_case(g::Stream stream, const char* label, const std::vector<float>& logits,
                                  int n_expert, int n_used, int rows, float in_scale,
                                  const std::vector<float>* bias, const std::vector<float>* escale,
                                  bool norm, float w_scale) {
    Dev d_lg(logits.size() * sizeof(float));
    d_lg.put(logits.data(), logits.size() * sizeof(float));
    Dev d_bias(std::max<size_t>(1, bias ? bias->size() : 1) * sizeof(float));
    if (bias) d_bias.put(bias->data(), bias->size() * sizeof(float));
    Dev d_es(std::max<size_t>(1, escale ? escale->size() : 1) * sizeof(float));
    if (escale) d_es.put(escale->data(), escale->size() * sizeof(float));
    Dev d_ids(size_t(rows) * size_t(n_used) * sizeof(int32_t));
    Dev d_w(size_t(rows) * size_t(n_used) * sizeof(float));

    p::route_rows(d_lg.f(), n_expert, n_used, rows, p::kGateSoftmaxLogitAdd, in_scale,
                  bias ? d_bias.f() : nullptr, escale ? d_es.f() : nullptr, norm, w_scale,
                  d_ids.i32(), d_w.f(), stream);
    ck(g::stream_synchronize(stream));

    const auto gpu_ids = d_ids.read_i32(size_t(rows) * size_t(n_used));
    const auto gpu_w = d_w.read(size_t(rows) * size_t(n_used));
    std::vector<int32_t> ref_ids;
    std::vector<float> ref_w;
    cpu_route_gate4(logits.data(), n_expert, n_used, rows, in_scale,
                    bias ? bias->data() : nullptr, escale ? escale->data() : nullptr, norm, w_scale,
                    ref_ids, ref_w);

    int case_fails = 0;
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (gpu_ids[i] != ref_ids[i] || !near(gpu_w[i], ref_w[i])) {
            if (case_fails < 4) {
                std::fprintf(stderr, "route gate=4 mismatch [%s] idx=%zu: gpu=(%d, %.8g) ref=(%d, %.8g)\n",
                             label, i, gpu_ids[i], gpu_w[i], ref_ids[i], ref_w[i]);
            }
            ++case_fails;
        }
    }
    return case_fails;
}

static int test_route_gate4(g::Stream stream) {
    int fails = 0;
    // 1. Grid sweep: n_expert in {64, 128, 256}, n_used = 8, rows in {1, 2, 4, 8},
    //    cache_bias in {0.0, 0.5, 1.0, 8.0, 16.0} with partial cache (~35% cached).
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 4, 8}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r) {
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 131 + e * 17 + ne * 3);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.5 * std::sin(x * 0.23) + 2.25 * std::cos(x * 0.71) - 0.015 * double(e % 29));
                }
            }
            for (float cb : {0.0f, 0.5f, 1.0f, 8.0f, 16.0f}) {
                std::vector<float> bias(size_t(ne), 0.0f);
                for (int e = 0; e < ne; ++e) {
                    if ((e * 7 + 3) % 10 < 3) bias[size_t(e)] = cb;
                }
                fails += check_route_gate4_case(stream, "grid-partial", logits, ne, n_used, rows,
                                                1.0f, &bias, nullptr, true, 0.0f);
            }
            // Also verify bias == nullptr and 0-cached / all-cached match gate == 0 exactly!
            std::vector<float> zero_bias(size_t(ne), 0.0f);
            std::vector<float> all_bias(size_t(ne), 8.0f);
            fails += check_route_gate4_case(stream, "null-bias", logits, ne, n_used, rows,
                                            1.0f, nullptr, nullptr, true, 0.0f);
            fails += check_route_gate4_case(stream, "zero-cached", logits, ne, n_used, rows,
                                            1.0f, &zero_bias, nullptr, true, 0.0f);
            fails += check_route_gate4_case(stream, "all-cached", logits, ne, n_used, rows,
                                            1.0f, &all_bias, nullptr, true, 0.0f);

            // Compare gate=4 (0-cached and all-cached) directly against GPU gate=0 (unbiased softmax).
            Dev d_lg(logits.size() * sizeof(float)), d_all(all_bias.size() * sizeof(float));
            d_lg.put(logits.data(), logits.size() * sizeof(float));
            d_all.put(all_bias.data(), all_bias.size() * sizeof(float));
            Dev id0(size_t(rows) * n_used * 4), w0(size_t(rows) * n_used * 4);
            Dev id4(size_t(rows) * n_used * 4), w4(size_t(rows) * n_used * 4);
            p::route_rows(d_lg.f(), ne, n_used, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f, id0.i32(), w0.f(), stream);
            p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_all.f(), nullptr, true, 0.0f,
                          id4.i32(), w4.f(), stream);
            ck(g::stream_synchronize(stream));
            const auto g_id0 = id0.read_i32(size_t(rows) * n_used), g_id4 = id4.read_i32(size_t(rows) * n_used);
            const auto g_w0 = w0.read(size_t(rows) * n_used), g_w4 = w4.read(size_t(rows) * n_used);
            for (size_t i = 0; i < g_id0.size(); ++i) {
                if (g_id0[i] != g_id4[i] || !near(g_w0[i], g_w4[i])) ++fails;
            }
        }
    }

    // 2. Extreme logit gaps (-120 vs +10) with cache_bias = 16.0 and huge bias = 150.0:
    //    Must never produce NaN or 0-sum underflow, and must match CPU route_cached().
    {
        const int ne = 256, n_used = 8, rows = 4;
        std::vector<float> logits(size_t(rows) * size_t(ne), -135.0f);
        std::vector<float> bias16(size_t(ne), 0.0f);
        std::vector<float> bias150(size_t(ne), 0.0f);
        for (int e = 0; e < 8; ++e) {
            const int id = 11 + e * 29;
            bias16[size_t(id)] = 16.0f;
            bias150[size_t(id)] = 150.0f;
        }
        // Row 0: cached experts at -120, uncached experts at +10 (cache_bias=16 selects uncached +10 + 7 cached;
        //        bias=150 selects ALL 8 cached -120 experts over +10, where global exp(-120-10) would underflow to 0!)
        for (int r = 0; r < rows; ++r) {
            float* lg = logits.data() + size_t(r) * size_t(ne);
            lg[3] = 10.0f;
            if (r == 1) { lg[7] = 10.0f; lg[9] = 9.5f; }
            for (int e = 0; e < 8; ++e) {
                const int id = 11 + e * 29;
                lg[id] = (r == 2) ? (-120.0f - 0.25f * float(e)) : -120.0f;
            }
            if (r == 3) {
                // Uncached experts at -105, cached at -120 -> with cache_bias=16, -120+16=-104 beats -105!
                for (int e = 0; e < ne; ++e) lg[e] = -105.0f;
                for (int e = 0; e < 8; ++e) lg[11 + e * 29] = -120.0f;
            }
        }
        fails += check_route_gate4_case(stream, "extreme-bias16", logits, ne, n_used, rows,
                                        1.0f, &bias16, nullptr, true, 0.0f);
        fails += check_route_gate4_case(stream, "extreme-bias150-all-low", logits, ne, n_used, rows,
                                        1.0f, &bias150, nullptr, true, 0.0f);
    }

    // 3. Exact tie-breaking: lower expert index MUST win on equal biased score (both equal raw logits and
    //    cross-boundary cached vs uncached exact ties where unbiased weights differ!).
    {
        const int ne = 128, n_used = 8, rows = 2;
        std::vector<float> logits(size_t(rows) * size_t(ne), -5.0f);
        std::vector<float> bias(size_t(ne), 0.0f);
        // Row 0: 12 experts all have biased score == 3.0f, alternating cached (raw=2.0, bias=1.0) and uncached (raw=3.0, bias=0.0).
        const int tied[12] = {5, 19, 31, 32, 33, 63, 64, 65, 95, 96, 111, 127};
        for (int i = 0; i < 12; ++i) {
            const int e = tied[i];
            if ((i & 1) == 0) {
                logits[size_t(e)] = 2.0f;
                bias[size_t(e)] = 1.0f;
            } else {
                logits[size_t(e)] = 3.0f;
                bias[size_t(e)] = 0.0f;
            }
        }
        // Row 1: all 128 experts tied at biased score 0.0f (cached at -1.0f, uncached at 0.0f) -> experts 0..7 must win!
        for (int e = 0; e < ne; ++e) {
            logits[size_t(ne) + size_t(e)] = (bias[size_t(e)] > 0.0f) ? -1.0f : 0.0f;
        }
        fails += check_route_gate4_case(stream, "tie-break", logits, ne, n_used, rows,
                                        1.0f, &bias, nullptr, true, 0.0f);
    }

    // 4. Non-unit in_scale, escale, and w_scale with gate == 4.
    {
        const int ne = 64, n_used = 8, rows = 2;
        std::vector<float> logits(size_t(rows) * size_t(ne)), bias(size_t(ne), 0.0f), escale(static_cast<size_t>(ne));
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = float(std::sin(double(i) * 0.41) * 3.0);
        for (int e = 0; e < ne; ++e) {
            bias[size_t(e)] = (e % 3 == 0) ? 0.75f : 0.0f;
            escale[size_t(e)] = 0.5f + 0.02f * float(e);
        }
        fails += check_route_gate4_case(stream, "scaled", logits, ne, n_used, rows,
                                        0.5f, &bias, &escale, true, 2.5f);
    }

    // 5. Invalid gate validation: gate < 0 and gate > 4 must still throw std::invalid_argument.
    {
        Dev d_lg(64 * 4), d_ids(8 * 4), d_w(8 * 4);
        for (int bad_gate : {-1, 5}) {
            bool threw = false;
            try {
                p::route_rows(d_lg.f(), 64, 8, 1, bad_gate, 1.0f, nullptr, nullptr, true, 0.0f,
                              d_ids.i32(), d_w.f(), stream);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) ++fails;
        }
    }
    return fails;
}

static void cpu_route_rank_gated(const float* logits, int n_expert, int n_used, int rows, float in_scale,
                                 const float* bias, int bias_from_rank, bool norm, float w_scale,
                                 std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    const int k0 = std::clamp(bias_from_rank, 0, n_used);
    std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
    for (int r = 0; r < rows; ++r) {
        const float* lg = logits + size_t(r) * size_t(n_expert);
        for (int e = 0; e < n_expert; ++e) raw[size_t(e)] = lg[e] * in_scale;
        int32_t* rid = ids.data() + size_t(r) * size_t(n_used);
        float* rw = w.data() + size_t(r) * size_t(n_used);
        pick = raw;
        for (int k = 0; k < k0; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e)
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        for (int e = 0; e < n_expert; ++e) pick[size_t(e)] = raw[size_t(e)] + (bias ? bias[e] : 0.0f);
        for (int k = 0; k < k0; ++k) pick[size_t(rid[k])] = -INFINITY;
        for (int k = k0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e)
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        if (k0 > 0 && k0 < n_used) {
            std::sort(rid + k0, rid + n_used, [&](int32_t a, int32_t b) {
                return raw[size_t(a)] != raw[size_t(b)] ? raw[size_t(a)] > raw[size_t(b)] : a < b;
            });
        }
        float mx = raw[size_t(rid[0])];
        for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            rw[k] = std::exp(raw[size_t(rid[k])] - mx);
            sum += rw[k];
        }
        for (int k = 0; k < n_used; ++k) {
            if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
            if (w_scale != 0.0f) rw[k] *= w_scale;
        }
    }
}

static void cpu_route_consensus(const float* logits, const std::vector<uint8_t>& in_vram, int n_expert, int n_used,
                                int rows, float in_scale, float vram_bias, float consensus_bias, int bias_from_rank,
                                bool norm, float w_scale, std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    const int k0 = std::clamp(bias_from_rank, 0, n_used);
    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int m = std::min(16, rows - r0);
        std::vector<uint8_t> forced(size_t(n_expert), 0);
        std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
        for (int t = 0; t < m; ++t) {
            const float* lg = logits + size_t(r0 + t) * size_t(n_expert);
            for (int e = 0; e < n_expert; ++e) pick[size_t(e)] = lg[e] * in_scale;
            int32_t* rid = ids.data() + size_t(r0 + t) * size_t(n_used);
            for (int k = 0; k < k0; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e)
                    if (pick[size_t(e)] > pick[size_t(best)]) best = e;
                rid[k] = best;
                pick[size_t(best)] = -INFINITY;
                if (!in_vram[size_t(best)]) forced[size_t(best)] = 1;
            }
        }
        for (int t = 0; t < m; ++t) {
            const float* lg = logits + size_t(r0 + t) * size_t(n_expert);
            int32_t* rid = ids.data() + size_t(r0 + t) * size_t(n_used);
            float* rw = w.data() + size_t(r0 + t) * size_t(n_used);
            for (int e = 0; e < n_expert; ++e) {
                raw[size_t(e)] = lg[e] * in_scale;
                const float bonus = in_vram[size_t(e)] ? vram_bias : (forced[size_t(e)] ? consensus_bias : 0.0f);
                pick[size_t(e)] = raw[size_t(e)] + bonus;
            }
            for (int k = 0; k < k0; ++k) pick[size_t(rid[k])] = -INFINITY;
            for (int k = k0; k < n_used; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e)
                    if (pick[size_t(e)] > pick[size_t(best)]) best = e;
                rid[k] = best;
                pick[size_t(best)] = -INFINITY;
            }
            if (k0 < n_used) {
                std::sort(rid + k0, rid + n_used, [&](int32_t a, int32_t b) {
                    return raw[size_t(a)] != raw[size_t(b)] ? raw[size_t(a)] > raw[size_t(b)] : a < b;
                });
            }
            float mx = raw[size_t(rid[0])];
            for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
            float sum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                rw[k] = std::exp(raw[size_t(rid[k])] - mx);
                sum += rw[k];
            }
            for (int k = 0; k < n_used; ++k) {
                if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
                if (w_scale != 0.0f) rw[k] *= w_scale;
            }
        }
    }
}

static int test_route_rank_gated_and_consensus(g::Stream stream) {
    int fails = 0;
    // 1. Rank-Gated cache-bias sweep: Top-K strictly matches unbiased gate=0, tail re-sorted & matches CPU ref.
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 4, 8}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r)
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 137 + e * 19 + ne * 5);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.0 * std::sin(x * 0.29) + 2.0 * std::cos(x * 0.67) - 0.01 * double(e % 31));
                }
            Dev d_lg(logits.size() * 4), d_id0(size_t(rows) * n_used * 4), d_w0(size_t(rows) * n_used * 4);
            d_lg.put(logits.data(), logits.size() * 4);
            p::route_rows(d_lg.f(), ne, n_used, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f, d_id0.i32(), d_w0.f(), stream);
            ck(g::stream_synchronize(stream));
            const auto unb_ids = d_id0.read_i32(size_t(rows) * n_used);

            for (float cb : {0.5f, 1.5f, 16.0f}) {
                std::vector<float> bias(size_t(ne), 0.0f);
                for (int e = 0; e < ne; ++e)
                    if ((e * 7 + 1) % 10 < 3) bias[size_t(e)] = cb;
                Dev d_bias(size_t(ne) * 4), d_ids(size_t(rows) * n_used * 4), d_w(size_t(rows) * n_used * 4);
                d_bias.put(bias.data(), bias.size() * 4);
                for (int k0 : {0, 1, 2, 4, 8}) {
                    p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_bias.f(), nullptr,
                                  true, 0.0f, d_ids.i32(), d_w.f(), stream, k0);
                    ck(g::stream_synchronize(stream));
                    const auto gpu_ids = d_ids.read_i32(size_t(rows) * n_used);
                    const auto gpu_w = d_w.read(size_t(rows) * n_used);
                    std::vector<int32_t> ref_ids;
                    std::vector<float> ref_w;
                    cpu_route_rank_gated(logits.data(), ne, n_used, rows, 1.0f, bias.data(), k0, true, 0.0f, ref_ids, ref_w);
                    for (int r = 0; r < rows; ++r) {
                        for (int k = 0; k < k0; ++k)
                            if (gpu_ids[size_t(r) * n_used + k] != unb_ids[size_t(r) * n_used + k]) ++fails;
                        float wsum = 0.0f;
                        for (int k = 0; k < n_used; ++k) {
                            const size_t idx = size_t(r) * n_used + k;
                            if (gpu_ids[idx] != ref_ids[idx] || !near(gpu_w[idx], ref_w[idx])) ++fails;
                            if (k0 > 0 && k > 0 && gpu_w[idx] > gpu_w[idx - 1] + 1e-5f) ++fails;
                            for (int j = 0; j < k; ++j)
                                if (gpu_ids[idx] == gpu_ids[size_t(r) * n_used + j]) ++fails;
                            wsum += gpu_w[idx];
                        }
                        if (!near(wsum, 1.0)) ++fails;
                    }
                }
            }
        }
    }

    // 2. Two-pass Batch-Consensus grid sweep (rows in {1, 2, 3, 4, 8, 16}, partial/zero/full VRAM, pure & combined).
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 3, 4, 8, 16}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r)
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 193 + e * 23 + ne * 7);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.2 * std::sin(x * 0.27) + 1.8 * std::cos(x * 0.83) - 0.012 * double(e % 29));
                }
            // Plant exact ties across cached & cold experts on row 0.
            logits[5] = logits[9] = 9.0f;
            logits[12] = logits[15] = 3.0f;

            Dev d_lg(logits.size() * 4), d_ids(size_t(rows) * n_used * 4), d_w(size_t(rows) * n_used * 4);
            d_lg.put(logits.data(), logits.size() * 4);

            for (int mask_mode = 0; mask_mode < 3; ++mask_mode) {
                std::vector<uint8_t> in_vram(size_t(ne), 0);
                std::vector<uint64_t> slots_u64(size_t(ne), 0);
                for (int e = 0; e < ne; ++e) {
                    const bool v = mask_mode == 1 ? false : mask_mode == 2 ? true : ((e * 7 + 3) % 10 < 3);
                    in_vram[size_t(e)] = v ? 1 : 0;
                    slots_u64[size_t(e)] = v ? (0x100000ULL + uint64_t(e) * 64ULL) : 0ULL;
                }
                Dev d_slots(size_t(ne) * sizeof(uint64_t));
                d_slots.put(slots_u64.data(), slots_u64.size() * sizeof(uint64_t));

                const std::pair<float, float> pairs[] = {{0.0f, 1.2f}, {1.0f, 0.8f}, {1.0f, 1.0f}, {16.0f, 16.0f}};
                for (const auto& [vb, cb] : pairs) {
                    for (int k0 : {1, 2, 3}) {
                        p::route_rows_consensus(d_lg.f(), static_cast<const void* const*>(d_slots.ptr), ne, n_used, rows,
                                                1.0f, vb, cb, k0, true, 0.0f, d_ids.i32(), d_w.f(), stream);
                        ck(g::stream_synchronize(stream));
                        const auto gpu_ids = d_ids.read_i32(size_t(rows) * n_used);
                        const auto gpu_w = d_w.read(size_t(rows) * n_used);
                        std::vector<int32_t> ref_ids;
                        std::vector<float> ref_w;
                        cpu_route_consensus(logits.data(), in_vram, ne, n_used, rows, 1.0f, vb, cb, k0, true, 0.0f,
                                            ref_ids, ref_w);
                        for (size_t i = 0; i < ref_ids.size(); ++i) {
                            if (gpu_ids[i] != ref_ids[i] || !near(gpu_w[i], ref_w[i])) ++fails;
                        }
                    }
                }
            }
        }
    }

    // 3. Explicit convergence proof: Row 0's unbiased Top-2 forces cold expert e_c=42; rows 1..3 rank e_c=42 at #9
    //    (just below Top-8). With consensus_bias=1.5, rows 1..3 MUST pull e_c=42 into their tail while keeping Top-2 exact!
    {
        const int ne = 64, n_used = 8, rows = 4, e_c = 42;
        std::vector<float> logits(size_t(rows) * size_t(ne), -10.0f);
        std::vector<uint64_t> slots_u64(size_t(ne), 0);
        for (int e = 0; e < 8; ++e) slots_u64[size_t(e)] = 0x200000ULL + uint64_t(e) * 64ULL; // 0..7 cached
        // Row 0: Top-2 = {42 (cold), 0 (VRAM)}, tail = {1..7 (VRAM)}
        logits[e_c] = 10.0f;
        logits[0] = 9.0f;
        for (int e = 1; e < 8; ++e) logits[size_t(e)] = 4.0f - 0.1f * float(e);
        // Rows 1..3: Top-2 = {10+r, 20+r} (cold), next 6 = {30..35} (cold, logits 3.0..2.5), e_c=42 at logit 2.0 (#9!)
        for (int r = 1; r < rows; ++r) {
            float* lg = logits.data() + size_t(r) * size_t(ne);
            lg[10 + r] = 10.0f;
            lg[20 + r] = 9.0f;
            for (int j = 0; j < 6; ++j) lg[30 + j] = 3.0f - 0.1f * float(j);
            lg[e_c] = 2.0f;
        }
        Dev d_lg(logits.size() * 4), d_slots(size_t(ne) * 8), d_ids(size_t(rows) * n_used * 4), d_w(size_t(rows) * n_used * 4);
        d_lg.put(logits.data(), logits.size() * 4);
        d_slots.put(slots_u64.data(), slots_u64.size() * 8);
        p::route_rows_consensus(d_lg.f(), static_cast<const void* const*>(d_slots.ptr), ne, n_used, rows, 1.0f,
                                0.0f, 1.5f, 2, true, 0.0f, d_ids.i32(), d_w.f(), stream);
        ck(g::stream_synchronize(stream));
        const auto ids = d_ids.read_i32(size_t(rows) * n_used);
        for (int r = 1; r < rows; ++r) {
            const int32_t* rid = ids.data() + size_t(r) * n_used;
            if (rid[0] != 10 + r || rid[1] != 20 + r) ++fails; // Top-2 strictly unbiased!
            bool has_ec = false;
            for (int k = 2; k < n_used; ++k) if (rid[k] == e_c) has_ec = true;
            if (!has_ec) ++fails; // e_c=42 MUST converge into tail!
        }
    }

    // 4. Invalid shape validation for route_rows(bias_from_rank) and route_rows_consensus().
    {
        Dev d_lg(64 * 4), d_ids(8 * 4), d_w(8 * 4);
        for (int bad_k : {-1, 9}) {
            bool t1 = false, t2 = false;
            try {
                p::route_rows(d_lg.f(), 64, 8, 1, p::kGateSoftmaxLogitAdd, 1.0f, nullptr, nullptr, true, 0.0f,
                              d_ids.i32(), d_w.f(), stream, bad_k);
            } catch (const std::invalid_argument&) { t1 = true; }
            try {
                p::route_rows_consensus(d_lg.f(), nullptr, 64, 8, 2, 1.0f, 0.5f, 0.5f, bad_k, true, 0.0f,
                                        d_ids.i32(), d_w.f(), stream);
            } catch (const std::invalid_argument&) { t2 = true; }
            if (!t1 || !t2) ++fails;
        }
    }
    return fails;
}

// Parallel 256-thread poly_route_256_{1,2} (optimize=true) vs 32-thread poly_route (optimize=false) parity:
// Covers experts in {64, 128, 256, 257, 384, 512}, gate in {0, 1, 2, 3, 4}, norm in {false, true},
// bias/escale/in_scale/w_scale, bias_from_rank, cross-SG & PER=2 ties, and non-finite logits (-inf, +inf, NaN).
static int test_route_parallel_parity(g::Stream stream) {
    int fails = 0;
    auto check_pair = [&](const char* label, const std::vector<float>& logits, int ne, int n_used, int rows,
                          int gate, float in_scale, const std::vector<float>* bias,
                          const std::vector<float>* escale, bool norm, float w_scale, int bias_from_rank = 0) {
        Dev d_lg(logits.size() * 4);
        d_lg.put(logits.data(), logits.size() * 4);
        Dev d_bias(std::max<size_t>(1, bias ? bias->size() : 1) * 4);
        if (bias) d_bias.put(bias->data(), bias->size() * 4);
        Dev d_es(std::max<size_t>(1, escale ? escale->size() : 1) * 4);
        if (escale) d_es.put(escale->data(), escale->size() * 4);
        const size_t out_n = size_t(rows) * size_t(n_used);
        Dev id_ref(out_n * 4), w_ref(out_n * 4), id_par(out_n * 4), w_par(out_n * 4);

        g::metal::set_optimize(false);
        p::route_rows(d_lg.f(), ne, n_used, rows, gate, in_scale, bias ? d_bias.f() : nullptr,
                      escale ? d_es.f() : nullptr, norm, w_scale, id_ref.i32(), w_ref.f(), stream, bias_from_rank);
        g::metal::set_optimize(true);
        p::route_rows(d_lg.f(), ne, n_used, rows, gate, in_scale, bias ? d_bias.f() : nullptr,
                      escale ? d_es.f() : nullptr, norm, w_scale, id_par.i32(), w_par.f(), stream, bias_from_rank);
        ck(g::stream_synchronize(stream));

        const auto ir = id_ref.read_i32(out_n), ip = id_par.read_i32(out_n);
        const auto wr = w_ref.read(out_n), wp = w_par.read(out_n);
        int local_bad = 0;
        for (size_t i = 0; i < out_n; ++i) {
            if (ir[i] != ip[i] || !near(wp[i], wr[i])) {
                if (local_bad < 4) {
                    std::fprintf(stderr, "route_256 mismatch [%s] idx=%zu: par=(%d, %.8g) ref=(%d, %.8g)\n",
                                 label, i, ip[i], wp[i], ir[i], wr[i]);
                }
                ++local_bad;
            }
        }
        fails += local_bad;
    };

    for (int ne : {64, 128, 256, 257, 384, 512}) {
        const int n_used = 8, rows = 4;
        std::vector<float> logits(size_t(rows) * size_t(ne));
        std::vector<float> bias(static_cast<size_t>(ne)), escale(static_cast<size_t>(ne));
        for (int r = 0; r < rows; ++r) {
            for (int e = 0; e < ne; ++e) {
                const double x = double(r * 173 + e * 19 + ne * 7);
                logits[size_t(r) * size_t(ne) + size_t(e)] =
                    float(3.8 * std::sin(x * 0.27) + 1.9 * std::cos(x * 0.63) - 0.005 * double(e % 37));
            }
        }
        for (int e = 0; e < ne; ++e) {
            bias[size_t(e)] = ((e * 5 + 1) % 7 < 3) ? (0.4f + 0.05f * float(e % 5)) : 0.0f;
            escale[size_t(e)] = 0.6f + 0.01f * float(e % 23);
        }
        // Row 1: deliberate cross-SG and PER=2 exact ties (including 32 vs 256 when ne > 256!)
        for (int e = 0; e < ne; ++e) logits[size_t(ne) + size_t(e)] = -4.0f;
        const int tie_candidates[] = {0, 31, 32, 63, 64, 127, 128, 255, 256, 288, 383, 511};
        for (int idx : tie_candidates) {
            if (idx < ne) logits[size_t(ne) + size_t(idx)] = 5.25f;
        }
        // Row 2: all-equal logits (must pick 0..7 when bias=nullptr)
        for (int e = 0; e < ne; ++e) logits[size_t(2) * size_t(ne) + size_t(e)] = 1.5f;
        // Row 3: non-finite logits (-inf, +inf, NaN) mixed with finite values
        for (int e = 0; e < ne; ++e) logits[size_t(3) * size_t(ne) + size_t(e)] = -INFINITY;
        logits[size_t(3) * size_t(ne) + 3] = NAN;
        logits[size_t(3) * size_t(ne) + 17] = 2.0f;
        logits[size_t(3) * size_t(ne) + (ne - 1)] = 3.5f;
        logits[size_t(3) * size_t(ne) + (ne / 2)] = INFINITY;

        for (int gate : {0, 1, 2, 3, 4}) {
            for (bool norm : {false, true}) {
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "ne=%d gate=%d norm=%d plain", ne, gate, int(norm));
                check_pair(lbl, logits, ne, n_used, rows, gate, 1.0f, nullptr, nullptr, norm, 0.0f);
                std::snprintf(lbl, sizeof(lbl), "ne=%d gate=%d norm=%d scaled", ne, gate, int(norm));
                check_pair(lbl, logits, ne, n_used, rows, gate, 0.75f, &bias, &escale, norm, 1.8f);
            }
            if (gate == 4) {
                for (int k0 : {1, 2, 4}) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "ne=%d gate=4 k0=%d", ne, k0);
                    check_pair(lbl, logits, ne, n_used, rows, gate, 1.0f, &bias, nullptr, true, 0.0f, k0);
                }
            }
        }
    }
    g::metal::set_optimize(true);
    return fails;
}

static int test_moe_gather_add(g::Stream stream) {
    int fails = 0;
    auto near_1e5 = [](float a, double b) {
        return std::isfinite(a) && std::abs(double(a) - b) <= 1e-5 * (1.0 + std::abs(b));
    };

    // 1. Vectorized v4 (n_embd = 256, 2048) AND scalar fallback (n_embd = 259, plus optimize=false):
    //    Includes multi-expert collisions on same token, an empty token (tok_off[i] == tok_off[i+1]),
    //    non-contiguous permuted tok_ids, untouched tokens in acc, and 3 sequential sub-batches onto pre-populated acc.
    const int acc_rows = 37;
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n_embd : {256, 259, 2048}) {
            std::vector<float> acc_init(size_t(acc_rows) * size_t(n_embd));
            std::vector<double> ref(acc_init.size());
            for (size_t i = 0; i < acc_init.size(); ++i) {
                acc_init[i] = float(0.4 * std::cos(double(i) * 0.11 + n_embd));
                ref[i] = double(acc_init[i]);
            }
            Dev d_acc(acc_init.size() * sizeof(float));
            d_acc.put(acc_init.data(), acc_init.size() * sizeof(float));

            // Simulate moe_shared (pre-populated acc) + 3 sequential sub-batches with overlapping & non-contiguous tok_ids.
            // Keep sub-batch device buffers alive until stream_synchronize so all 3 launches execute back-to-back in-flight.
            std::vector<std::unique_ptr<Dev>> live_bufs;
            live_bufs.reserve(15);
            for (int sb = 0; sb < 3; ++sb) {
                // Non-contiguous permuted unique token IDs; slot 2 is an explicit empty token (tok_off[2] == tok_off[3])
                const std::vector<int32_t> tok_ids = (sb == 0)
                    ? std::vector<int32_t>{31, 4, 19, 0, 27, 11}
                    : (sb == 1)
                    ? std::vector<int32_t>{11, 35, 2, 31, 14}
                    : std::vector<int32_t>{0, 36, 19, 4, 22, 31, 8};
                const int n_tok = (int) tok_ids.size();
                std::vector<int32_t> tok_off(size_t(n_tok + 1), 0);
                std::vector<int32_t> row_idx;
                std::vector<float> row_w;
                // Deterministic multiplicity: 1..5 expert collisions per token, and 0 for i == 2 (empty token)
                const int n_rows_total = 28 + sb * 5;
                int cursor = 0;
                for (int i = 0; i < n_tok; ++i) {
                    tok_off[size_t(i)] = cursor;
                    const int deg = (i == 2) ? 0 : (1 + ((i * 3 + sb * 2) % 5));
                    for (int k = 0; k < deg; ++k) {
                        // Permuted row indices inside [0, n_rows_total)
                        const int r = (cursor * 7 + k * 3 + sb * 5) % n_rows_total;
                        row_idx.push_back(r);
                        row_w.push_back(0.08f + 0.13f * float((i + k + sb) % 7) - 0.04f * float(k & 1));
                        ++cursor;
                    }
                }
                tok_off[size_t(n_tok)] = cursor;
                const int n_rows = std::max(n_rows_total, cursor);

                std::vector<float> dx(size_t(n_rows) * size_t(n_embd));
                for (size_t i = 0; i < dx.size(); ++i)
                    dx[i] = float(std::sin(double(i) * 0.19 + sb * 1.7 + n_embd * 0.01));

                auto& d_dx = *live_bufs.emplace_back(std::make_unique<Dev>(dx.size() * sizeof(float)));
                auto& d_tok_ids = *live_bufs.emplace_back(std::make_unique<Dev>(tok_ids.size() * sizeof(int32_t)));
                auto& d_tok_off = *live_bufs.emplace_back(std::make_unique<Dev>(tok_off.size() * sizeof(int32_t)));
                auto& d_row_idx = *live_bufs.emplace_back(std::make_unique<Dev>(std::max<size_t>(1, row_idx.size()) * sizeof(int32_t)));
                auto& d_row_w = *live_bufs.emplace_back(std::make_unique<Dev>(std::max<size_t>(1, row_w.size()) * sizeof(float)));
                d_dx.put(dx.data(), dx.size() * sizeof(float));
                d_tok_ids.put(tok_ids.data(), tok_ids.size() * sizeof(int32_t));
                d_tok_off.put(tok_off.data(), tok_off.size() * sizeof(int32_t));
                d_row_idx.put(row_idx.data(), row_idx.size() * sizeof(int32_t));
                d_row_w.put(row_w.data(), row_w.size() * sizeof(float));

                p::moe_gather_add(d_dx.f(), d_tok_ids.i32(), d_tok_off.i32(), d_row_idx.i32(), d_row_w.f(),
                                  d_acc.f(), n_embd, n_tok, n_rows, acc_rows, stream);

                for (int i = 0; i < n_tok; ++i) {
                    const int t = tok_ids[size_t(i)];
                    for (int p_idx = tok_off[size_t(i)]; p_idx < tok_off[size_t(i + 1)]; ++p_idx) {
                        const int r = row_idx[size_t(p_idx)];
                        const double w = double(row_w[size_t(p_idx)]);
                        for (int c = 0; c < n_embd; ++c) {
                            ref[size_t(t) * size_t(n_embd) + size_t(c)] +=
                                w * double(dx[size_t(r) * size_t(n_embd) + size_t(c)]);
                        }
                    }
                }
            }
            ck(g::stream_synchronize(stream));
            live_bufs.clear();
            const auto got = d_acc.read(acc_init.size());
            int local_bad = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!near_1e5(got[i], ref[i])) {
                    if (local_bad < 4) {
                        std::fprintf(stderr, "moe_gather_add mismatch (opt=%d n_embd=%d idx=%zu): got=%.8g ref=%.8g\n",
                                     int(opt), n_embd, i, got[i], ref[i]);
                    }
                    ++local_bad;
                }
            }
            fails += local_bad;
        }
    }
    // 2. Unaligned sub-pointer fallback check (n_embd = 256, acc shifted by +1 float -> must take scalar kernel cleanly)
    g::metal::set_optimize(true);
    {
        const int n_embd = 256, n_tok = 3, n_rows = 5, acc_r = 6;
        std::vector<float> acc_raw(size_t(acc_r) * n_embd + 4, 0.25f);
        std::vector<float> dx_raw(size_t(n_rows) * n_embd + 4);
        for (size_t i = 0; i < dx_raw.size(); ++i) dx_raw[i] = float(std::sin(double(i) * 0.29));
        const std::vector<int32_t> tok_ids = {5, 1, 3};
        const std::vector<int32_t> tok_off = {0, 2, 2, 5};
        const std::vector<int32_t> row_idx = {4, 0, 2, 1, 3};
        const std::vector<float> row_w = {0.3f, 0.7f, 0.2f, 0.5f, 0.1f};
        Dev d_dx(dx_raw.size() * 4), d_acc(acc_raw.size() * 4);
        Dev d_ids(tok_ids.size() * 4), d_off(tok_off.size() * 4), d_ri(row_idx.size() * 4), d_rw(row_w.size() * 4);
        d_dx.put(dx_raw.data(), dx_raw.size() * 4);
        d_acc.put(acc_raw.data(), acc_raw.size() * 4);
        d_ids.put(tok_ids.data(), tok_ids.size() * 4);
        d_off.put(tok_off.data(), tok_off.size() * 4);
        d_ri.put(row_idx.data(), row_idx.size() * 4);
        d_rw.put(row_w.data(), row_w.size() * 4);
        p::moe_gather_add(d_dx.f() + 1, d_ids.i32(), d_off.i32(), d_ri.i32(), d_rw.f(),
                          d_acc.f() + 1, n_embd, n_tok, n_rows, acc_r, stream);
        // Zero-work early returns must be no-ops
        p::moe_gather_add(d_dx.f(), d_ids.i32(), d_off.i32(), d_ri.i32(), d_rw.f(), d_acc.f(), n_embd, 0, n_rows, acc_r, stream);
        p::moe_gather_add(d_dx.f(), d_ids.i32(), d_off.i32(), d_ri.i32(), d_rw.f(), d_acc.f(), n_embd, n_tok, 0, acc_r, stream);
        ck(g::stream_synchronize(stream));
        const auto got = d_acc.read(acc_raw.size());
        std::vector<double> ref(acc_raw.begin(), acc_raw.end());
        for (int i = 0; i < n_tok; ++i) {
            const int t = tok_ids[size_t(i)];
            for (int p_idx = tok_off[size_t(i)]; p_idx < tok_off[size_t(i + 1)]; ++p_idx) {
                const int r = row_idx[size_t(p_idx)];
                for (int c = 0; c < n_embd; ++c)
                    ref[1 + size_t(t) * n_embd + c] += double(row_w[size_t(p_idx)]) * double(dx_raw[1 + size_t(r) * n_embd + c]);
            }
        }
        for (size_t i = 0; i < ref.size(); ++i) fails += !near_1e5(got[i], ref[i]);
    }
    return fails;
}

static int test_gather_half(g::Stream stream) {
    int fails = 0;
    // 1. Vectorized v8 (n_embd=256, 2048, opt=true) and scalar f16 (n_embd=259 or opt=false), permuted + duplicate row_ids.
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n_embd : {256, 259, 2048}) {
            const int src_rows = 31;
            const int n_rows = 45;
            std::vector<uint16_t> src(size_t(src_rows) * size_t(n_embd));
            for (size_t i = 0; i < src.size(); ++i) {
                src[i] = static_cast<uint16_t>((i * 131u + uint32_t(n_embd) * 17u + (opt ? 7u : 3u)) & 0xFFFFu);
            }
            std::vector<int32_t> row_ids(static_cast<size_t>(n_rows));
            for (int r = 0; r < n_rows; ++r) {
                row_ids[size_t(r)] = (r * 13 + (r / 5) * 3) % src_rows; // permuted + duplicate indices
            }
            row_ids[0] = src_rows - 1;
            row_ids[1] = 0;
            row_ids[2] = src_rows - 1; // explicit duplicate
            row_ids[3] = 0;            // explicit duplicate

            const size_t kPad = 16;
            const uint16_t kGuard = 0xA55Au;
            std::vector<uint16_t> dst_init(size_t(n_rows) * size_t(n_embd) + kPad, kGuard);
            Dev d_src(src.size() * 2), d_ids(row_ids.size() * 4), d_dst(dst_init.size() * 2);
            d_src.put(src.data(), src.size() * 2);
            d_ids.put(row_ids.data(), row_ids.size() * 4);
            d_dst.put(dst_init.data(), dst_init.size() * 2);

            p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, n_embd, n_rows, src_rows, stream);
            ck(g::stream_synchronize(stream));

            std::vector<uint16_t> got(dst_init.size());
            ck(g::memcpy_sync(got.data(), d_dst.ptr, got.size() * 2, g::kDeviceToHost));
            for (int r = 0; r < n_rows; ++r) {
                const int sr = row_ids[size_t(r)];
                const size_t doff = size_t(r) * size_t(n_embd);
                const size_t soff = size_t(sr) * size_t(n_embd);
                if (std::memcmp(got.data() + doff, src.data() + soff, size_t(n_embd) * 2) != 0) ++fails;
            }
            for (size_t k = 0; k < kPad; ++k) {
                if (got[size_t(n_rows) * size_t(n_embd) + k] != kGuard) ++fails;
            }
        }
    }

    // 2. Unaligned +1 half sub-pointer scalar fallback (with optimize=true and n_embd%8==0) + zero-work early returns.
    {
        g::metal::set_optimize(true);
        const int n_embd = 64, src_rows = 9, n_rows = 11;
        const uint16_t kGuard = 0x5AA5u;
        std::vector<uint16_t> src_raw(size_t(src_rows) * size_t(n_embd) + 2, kGuard);
        for (size_t i = 0; i < size_t(src_rows) * size_t(n_embd); ++i) {
            src_raw[1 + i] = static_cast<uint16_t>((i * 257u + 19u) & 0xFFFFu);
        }
        std::vector<int32_t> row_ids = {8, 0, 5, 5, 2, 7, 1, 8, 3, 4, 6};
        std::vector<uint16_t> dst_raw(size_t(n_rows) * size_t(n_embd) + 2, kGuard);
        Dev d_src(src_raw.size() * 2), d_ids(row_ids.size() * 4), d_dst(dst_raw.size() * 2);
        d_src.put(src_raw.data(), src_raw.size() * 2);
        d_ids.put(row_ids.data(), row_ids.size() * 4);
        d_dst.put(dst_raw.data(), dst_raw.size() * 2);

        const uint16_t* src_u1 = static_cast<const uint16_t*>(d_src.ptr) + 1;
        uint16_t* dst_u1 = static_cast<uint16_t*>(d_dst.ptr) + 1;
        p::gather_half(src_u1, d_ids.i32(), dst_u1, n_embd, n_rows, src_rows, stream);
        // Zero-work early returns must be no-ops (even with null pointers / zero src_rows).
        p::gather_half(nullptr, nullptr, nullptr, n_embd, 0, 0, stream);
        p::gather_half(nullptr, nullptr, nullptr, 0, n_rows, 0, stream);
        p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, n_embd, 0, src_rows, stream);
        p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, 0, n_rows, src_rows, stream);
        ck(g::stream_synchronize(stream));

        std::vector<uint16_t> got(dst_raw.size());
        ck(g::memcpy_sync(got.data(), d_dst.ptr, got.size() * 2, g::kDeviceToHost));
        if (got.front() != kGuard || got.back() != kGuard) ++fails;
        for (int r = 0; r < n_rows; ++r) {
            const int sr = row_ids[size_t(r)];
            if (std::memcmp(got.data() + 1 + size_t(r) * size_t(n_embd),
                            src_raw.data() + 1 + size_t(sr) * size_t(n_embd), size_t(n_embd) * 2) != 0)
                ++fails;
        }

        // Invalid args must throw std::invalid_argument.
        bool threw_src = false, threw_null = false;
        try { p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, n_embd, 1, 0, stream); }
        catch (const std::invalid_argument&) { threw_src = true; }
        try { p::gather_half(nullptr, d_ids.i32(), d_dst.ptr, n_embd, 1, src_rows, stream); }
        catch (const std::invalid_argument&) { threw_null = true; }
        if (!threw_src || !threw_null) ++fails;
    }
    return fails;
}

int main() {
    int fails = 0;
    g::Stream stream; ck(g::stream_create(&stream));
    for(int n : {17,256,769,4096}) {
        const int rows=3, outputs=12, group=4, stride=n+7;
        std::vector<float> x(rows*3*n), w(outputs*n), scale(n), bias(n);
        for(size_t i=0;i<x.size();++i) x[i]=std::sin(double(i)*.37f);
        for(size_t i=0;i<w.size();++i) w[i]=std::cos(double(i)*.21f)*.03f;
        for(int i=0;i<n;++i) { scale[i]=.7f+.01f*(i%7); bias[i]=.01f*(i%3); }
        Dev dx(x.size()*4), dw(w.size()*4), ds(n*4), db(n*4), dy(rows*stride*4);
        dx.put(x.data(),x.size()*4); dw.put(w.data(),w.size()*4); ds.put(scale.data(),n*4); db.put(bias.data(),n*4);
        for(int kind=0;kind<2;++kind) {
            if(kind) p::layer_norm(dx.f(),ds.f(),db.f(),dy.f(),n,rows,1e-5,stream);
            else p::rms_norm(dx.f(),ds.f(),dy.f(),n,rows,1e-5,stream,stride);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*stride);
            for(int r=0;r<rows;++r) {
                double mean=0,ss=0;
                if(kind) { for(int i=0;i<n;++i) mean+=x[r*n+i]; mean/=n; }
                for(int i=0;i<n;++i) { double z=x[r*n+i]-mean; ss+=z*z; }
                for(int i=0;i<n;++i) fails+=!near(y[r*(kind?n:stride)+i],(x[r*n+i]-mean)/std::sqrt(ss/n+1e-5)*scale[i]+(kind?bias[i]:0));
            }
        }
        for(int bf=0;bf<2;++bf) {
            std::vector<uint16_t> bits(w.size()); std::vector<float> weights=w;
            if(bf) {
                for(size_t i=0;i<w.size();++i) { uint32_t v; std::memcpy(&v,&w[i],4); bits[i]=v>>16; v &= 0xffff0000; std::memcpy(&weights[i],&v,4); }
                dw.put(bits.data(),bits.size()*2);
                p::gemv_bf16(static_cast<uint16_t*>(dw.ptr),dx.f(),dy.f(),n,outputs,group,rows,stream);
            } else p::gemv_f32(dw.f(),dx.f(),dy.f(),n,outputs,group,rows,stream);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*outputs);
            for(int r=0;r<rows;++r) for(int o=0;o<outputs;++o) {
                double sum=0; for(int i=0;i<n;++i) sum+=double(weights[o*n+i])*x[(r*3+o/group)*n+i];
                fails+=!near(y[r*outputs+o],sum);
            }
        }
        p::axpy(dx.f(),.25f,dy.f(),n,false,stream); p::axpy(dx.f(),.5f,dy.f(),n,true,stream);
        p::add_bias(db.f(),dy.f(),n,1,stream); p::softcap(dy.f(),n,2,stream);
        ck(g::stream_synchronize(stream)); auto y=dy.read(n);
        for(int i=0;i<n;++i) fails+=!near(y[i],2*std::tanh((.75*x[i]+bias[i])/2));
    }
    fails += test_route_gate4(stream);
    // Extended parity: poly_gemv_v4_{1,r2,r4,r8} (split-K, no=257) and poly_gemv_v4_sg_{1,r2,r4,r8}
    // (barrier-free multi-row, no=513 at ni=256 and ni=2048) with NaN-initialized output
    for (auto [ni, no] : {std::pair{2048, 257}, std::pair{256, 513}, std::pair{2048, 513}}) {
        std::vector<float> wf(size_t(no) * ni);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::cos(double(i) * 0.17 + ni) * 0.025f;
        std::vector<uint16_t> wbf(wf.size());
        std::vector<float> wf_bf(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            uint32_t u; std::memcpy(&u, &wf[i], 4);
            wbf[i] = uint16_t(u >> 16);
            u &= 0xffff0000u;
            std::memcpy(&wf_bf[i], &u, 4);
        }
        Dev dwf(wf.size() * 4), dwbf(wbf.size() * 2);
        dwf.put(wf.data(), wf.size() * 4);
        dwbf.put(wbf.data(), wbf.size() * 2);
        for (bool opt : {false, true}) {
            g::metal::set_optimize(opt);
            for (int rows : {1, 2, 3, 4, 5, 8}) {
                std::vector<float> x(size_t(rows) * ni);
                for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.31 + rows);
                std::vector<float> nan_y(size_t(rows) * no, NAN);
                Dev dx(x.size() * 4), dy(nan_y.size() * 4);
                dx.put(x.data(), x.size() * 4);
                for (int bf = 0; bf < 2; ++bf) {
                    dy.put(nan_y.data(), nan_y.size() * 4);
                    if (bf) p::gemv_bf16(static_cast<uint16_t*>(dwbf.ptr), dx.f(), dy.f(), ni, no, no, rows, stream);
                    else p::gemv_f32(dwf.f(), dx.f(), dy.f(), ni, no, no, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto y = dy.read(size_t(rows) * no);
                    const auto& wr = bf ? wf_bf : wf;
                    for (int r = 0; r < rows; ++r) {
                        for (int o = 0; o < no; ++o) {
                            double sum = 0;
                            for (int i = 0; i < ni; ++i) sum += double(wr[size_t(o) * ni + i]) * x[size_t(r) * ni + i];
                            fails += !near(y[size_t(r) * no + o], sum);
                        }
                    }
                }
            }
        }
        g::metal::set_optimize(true);
    }
    // Extended parity: moe_sum (vectorized poly_moe_sum_v4 K=8 fast path, general K, and scalar fallback)
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n : {17, 256, 2048}) {
            for (int used : {1, 4, 8, 10}) {
                for (int rows : {1, 2, 4}) {
                    std::vector<float> x(size_t(rows) * used * n);
                    std::vector<float> w(size_t(rows) * used);
                    std::vector<float> acc0(size_t(rows) * n);
                    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.23 + used);
                    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.1f + 0.07f * std::cos(double(i) * 0.51);
                    for (size_t i = 0; i < acc0.size(); ++i) acc0[i] = std::cos(double(i) * 0.13) * 0.5f;
                    Dev dx(x.size() * 4), dw(w.size() * 4), dacc(acc0.size() * 4);
                    dx.put(x.data(), x.size() * 4);
                    dw.put(w.data(), w.size() * 4);
                    dacc.put(acc0.data(), acc0.size() * 4);
                    p::moe_sum(dx.f(), dw.f(), dacc.f(), n, used, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto got = dacc.read(acc0.size());
                    for (int r = 0; r < rows; ++r) {
                        for (int c = 0; c < n; ++c) {
                            double ref = acc0[size_t(r) * n + c];
                            for (int k = 0; k < used; ++k)
                                ref += double(w[size_t(r) * used + k]) * x[size_t(r * used + k) * n + c];
                            fails += !near(got[size_t(r) * n + c], ref);
                        }
                    }
                }
            }
        }
    }
    fails += test_route_rank_gated_and_consensus(stream);
    fails += test_route_parallel_parity(stream);
    fails += test_moe_gather_add(stream);
    fails += test_gather_half(stream);
    // Indexed-row GEMV (gemv_f32_indexed / gemv_bf16_indexed) and likeliest_remap / likeliest_rows_remap parity
    {
        const int total_rows = 1024, no = 257, kPad = 32;
        const float kGuard = -54321.5f;
        std::vector<int32_t> rids(static_cast<size_t>(no));
        for (int o = 0; o < no; ++o)
            rids[size_t(o)] = int((uint64_t(o) * 733ULL + 1023ULL) % uint64_t(total_rows));
        Dev d_rids(size_t(no) * sizeof(int32_t));
        d_rids.put(rids.data(), size_t(no) * sizeof(int32_t));

        for (int ni : {256, 512}) {
            std::vector<float> wf(size_t(total_rows) * ni);
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::cos(double(i) * 0.13 + ni) * 0.03f;
            std::vector<uint16_t> wbf(wf.size());
            std::vector<float> wf_bf(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) {
                uint32_t u; std::memcpy(&u, &wf[i], 4);
                wbf[i] = uint16_t(u >> 16);
                u &= 0xffff0000u;
                std::memcpy(&wf_bf[i], &u, 4);
            }
            std::vector<float> wf_gath(size_t(no) * ni);
            std::vector<uint16_t> wbf_gath(size_t(no) * ni);
            for (int o = 0; o < no; ++o) {
                const int src = rids[size_t(o)];
                std::memcpy(wf_gath.data() + size_t(o) * ni, wf.data() + size_t(src) * ni, size_t(ni) * 4);
                std::memcpy(wbf_gath.data() + size_t(o) * ni, wbf.data() + size_t(src) * ni, size_t(ni) * 2);
            }
            Dev dwf(wf.size() * 4), dwbf(wbf.size() * 2);
            Dev dwf_g(wf_gath.size() * 4), dwbf_g(wbf_gath.size() * 2);
            dwf.put(wf.data(), wf.size() * 4);
            dwbf.put(wbf.data(), wbf.size() * 2);
            dwf_g.put(wf_gath.data(), wf_gath.size() * 4);
            dwbf_g.put(wbf_gath.data(), wbf_gath.size() * 2);

            for (bool opt : {false, true}) {
                g::metal::set_optimize(opt);
                for (int rows : {1, 2, 4, 8, 9}) {
                    std::vector<float> x(size_t(rows) * ni);
                    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.27 + rows + ni);
                    const size_t out_n = size_t(rows) * size_t(no);
                    std::vector<float> init(out_n + kPad, NAN);
                    for (int k = 0; k < kPad; ++k) init[out_n + size_t(k)] = kGuard;
                    Dev dx(x.size() * 4), dy_idx(init.size() * 4), dy_ref(out_n * 4);
                    dx.put(x.data(), x.size() * 4);
                    for (int bf = 0; bf < 2; ++bf) {
                        dy_idx.put(init.data(), init.size() * 4);
                        dy_ref.put(init.data(), out_n * 4);
                        if (bf) {
                            p::gemv_bf16_indexed(static_cast<uint16_t*>(dwbf.ptr), d_rids.i32(), dx.f(), dy_idx.f(),
                                                 ni, no, rows, stream);
                            p::gemv_bf16(static_cast<uint16_t*>(dwbf_g.ptr), dx.f(), dy_ref.f(), ni, no, no, rows,
                                         stream);
                        } else {
                            p::gemv_f32_indexed(dwf.f(), d_rids.i32(), dx.f(), dy_idx.f(), ni, no, rows, stream);
                            p::gemv_f32(dwf_g.f(), dx.f(), dy_ref.f(), ni, no, no, rows, stream);
                        }
                        ck(g::stream_synchronize(stream));
                        auto got = dy_idx.read(init.size());
                        auto ref = dy_ref.read(out_n);
                        for (int k = 0; k < kPad; ++k) fails += (got[out_n + size_t(k)] != kGuard);
                        if (std::memcmp(got.data(), ref.data(), out_n * sizeof(float)) != 0) ++fails;
                        const auto& wr = bf ? wf_bf : wf;
                        for (int r = 0; r < rows; ++r) {
                            for (int o = 0; o < no; ++o) {
                                double sum = 0.0;
                                const int src = rids[size_t(o)];
                                for (int i = 0; i < ni; ++i)
                                    sum += double(wr[size_t(src) * ni + i]) * x[size_t(r) * ni + i];
                                fails += !near(got[size_t(r) * no + o], sum);
                            }
                        }
                    }
                }
            }
        }
        g::metal::set_optimize(true);

        // likeliest_remap & likeliest_rows_remap: high-ID remap, unsorted vocab tie-breaking preservation, null remap
        const int n_log = 1029, n_rows = 5;
        std::vector<int32_t> vocab(static_cast<size_t>(n_log));
        for (int i = 0; i < n_log; ++i) vocab[size_t(i)] = 248000 - i * 17;  // strictly descending high IDs!
        vocab[3] = 248044;
        vocab[517] = 7;
        Dev d_vocab(size_t(n_log) * sizeof(int32_t));
        d_vocab.put(vocab.data(), size_t(n_log) * sizeof(int32_t));

        std::vector<float> logits(size_t(n_rows) * n_log, -5.0f);
        // Row 0: tie between draft index 3 (vocab[3]=248044) and draft index 517 (vocab[517]=7); must pick draft index 3!
        logits[3] = 9.25f;
        logits[517] = 9.25f;
        // Row 1: distinct winner at last index n_log - 1
        logits[size_t(1) * n_log + (n_log - 1)] = 11.5f;
        // Row 2: distinct winner at index 0
        logits[size_t(2) * n_log + 0] = 8.0f;
        // Row 3: multi-way tie across SIMD groups (indices 41, 319, 999); must pick index 41!
        logits[size_t(3) * n_log + 41] = 6.5f;
        logits[size_t(3) * n_log + 319] = 6.5f;
        logits[size_t(3) * n_log + 999] = 6.5f;
        // Row 4: all negative, winner at index 700
        logits[size_t(4) * n_log + 700] = -0.25f;

        const int expected_idx[n_rows] = {3, n_log - 1, 0, 41, 700};
        Dev d_logits(logits.size() * 4);
        d_logits.put(logits.data(), logits.size() * 4);
        Dev d_out1(sizeof(p::Likeliest)), d_outm(size_t(n_rows) * sizeof(p::Likeliest));
        Dev d_out1_null(sizeof(p::Likeliest)), d_outm_null(size_t(n_rows) * sizeof(p::Likeliest));

        p::likeliest_remap(d_logits.f(), n_log, d_vocab.i32(), static_cast<p::Likeliest*>(d_out1.ptr), stream);
        p::likeliest_rows_remap(d_logits.f(), n_log, n_rows, d_vocab.i32(), static_cast<p::Likeliest*>(d_outm.ptr),
                                stream);
        p::likeliest_remap(d_logits.f(), n_log, nullptr, static_cast<p::Likeliest*>(d_out1_null.ptr), stream);
        p::likeliest_rows_remap(d_logits.f(), n_log, n_rows, nullptr, static_cast<p::Likeliest*>(d_outm_null.ptr),
                                stream);
        ck(g::stream_synchronize(stream));

        p::Likeliest out1{}, out1_null{};
        std::vector<p::Likeliest> outm(static_cast<size_t>(n_rows)), outm_null(static_cast<size_t>(n_rows));
        ck(g::memcpy_sync(&out1, d_out1.ptr, sizeof(p::Likeliest), g::kDeviceToHost));
        ck(g::memcpy_sync(&out1_null, d_out1_null.ptr, sizeof(p::Likeliest), g::kDeviceToHost));
        ck(g::memcpy_sync(outm.data(), d_outm.ptr, size_t(n_rows) * sizeof(p::Likeliest), g::kDeviceToHost));
        ck(g::memcpy_sync(outm_null.data(), d_outm_null.ptr, size_t(n_rows) * sizeof(p::Likeliest), g::kDeviceToHost));

        auto cpu_prob = [&](int r, int best) {
            const float* row = logits.data() + size_t(r) * n_log;
            const float mx = row[best];
            double s = 0.0;
            for (int i = 0; i < n_log; ++i)
                if (row[i] > mx - 20.0f) s += std::exp(double(row[i] - mx));
            return 1.0 / s;
        };
        fails += (out1.token != vocab[size_t(expected_idx[0])]);
        fails += !near(out1.prob, cpu_prob(0, expected_idx[0]));
        fails += (out1_null.token != expected_idx[0]);
        fails += !near(out1_null.prob, cpu_prob(0, expected_idx[0]));
        for (int r = 0; r < n_rows; ++r) {
            fails += (outm[size_t(r)].token != vocab[size_t(expected_idx[r])]);
            fails += !near(outm[size_t(r)].prob, cpu_prob(r, expected_idx[r]));
            fails += (outm_null[size_t(r)].token != expected_idx[r]);
            fails += !near(outm_null[size_t(r)].prob, cpu_prob(r, expected_idx[r]));
        }

        // Large-n odd-stride vectorized poly_likeliest check (n=16387 -> multiple packed_float4 iters + scalar tail,
        // rows 1 & 3 start on odd float offsets verifying 4-byte packed_float4 alignment safety).
        {
            const int big_n = 16387, big_rows = 4;
            std::vector<float> bl(size_t(big_rows) * big_n, -6.0f);
            const int exp_big[big_rows] = {16386, 4099, 0, 8193};
            bl[size_t(0) * big_n + 16386] = 10.25f;
            bl[size_t(1) * big_n + 4099] = 9.0f;
            bl[size_t(1) * big_n + 12345] = 9.0f;  // tie across float4 chunks -> must pick 4099
            bl[size_t(2) * big_n + 0] = 7.5f;
            bl[size_t(2) * big_n + 16384] = 7.5f;  // tie with tail -> must pick 0
            bl[size_t(3) * big_n + 8193] = 11.0f;
            Dev d_bl(bl.size() * 4), d_bo(size_t(big_rows) * sizeof(p::Likeliest));
            d_bl.put(bl.data(), bl.size() * 4);
            p::likeliest_rows_remap(d_bl.f(), big_n, big_rows, nullptr, static_cast<p::Likeliest*>(d_bo.ptr), stream);
            ck(g::stream_synchronize(stream));
            std::vector<p::Likeliest> bo(static_cast<size_t>(big_rows));
            ck(g::memcpy_sync(bo.data(), d_bo.ptr, size_t(big_rows) * sizeof(p::Likeliest), g::kDeviceToHost));
            for (int r = 0; r < big_rows; ++r) {
                const float* row = bl.data() + size_t(r) * big_n;
                const float mx = row[exp_big[r]];
                double s = 0.0;
                for (int i = 0; i < big_n; ++i)
                    if (row[i] > mx - 20.0f) s += std::exp(double(row[i] - mx));
                fails += (bo[size_t(r)].token != exp_big[r]);
                fails += !near(bo[size_t(r)].prob, 1.0 / s);
            }
        }
    }
    // swiglu_clamp_half parity (separate gate & up buffers -> FP16 output, both finite clamp and +inf)
    {
        const int sn = 1024;
        std::vector<float> sg(sn), su(sn);
        for (int i = 0; i < sn; ++i) {
            sg[size_t(i)] = std::sin(0.17f * float(i)) * 4.5f;
            su[size_t(i)] = std::cos(0.23f * float(i)) * 4.5f;
        }
        Dev dg(sn * 4), du(sn * 4), d_ref(sn * 4), d_h(sn * 2), d_h_f32(sn * 4);
        dg.put(sg.data(), sn * 4);
        du.put(su.data(), sn * 4);
        for (float lim : {3.0f, std::numeric_limits<float>::infinity()}) {
            p::swiglu_clamp(dg.f(), du.f(), d_ref.f(), sn, lim, stream);
            const bool ok = p::swiglu_clamp_half(dg.f(), du.f(), d_h.ptr, sn, lim, stream);
            p::f16_to_f32(static_cast<const uint16_t*>(d_h.ptr), d_h_f32.f(), size_t(sn), stream);
            ck(g::stream_synchronize(stream));
            if (!ok) ++fails;
            const auto ref = d_ref.read(size_t(sn));
            const auto got = d_h_f32.read(size_t(sn));
            for (int i = 0; i < sn; ++i) {
                const float tol = 2e-3f + 2e-3f * std::fabs(ref[size_t(i)]);
                if (!(std::fabs(got[size_t(i)] - ref[size_t(i)]) <= tol)) ++fails;
            }
        }
    }
    g::metal::set_optimize(true);
    ck(g::stream_destroy(stream));
    std::printf("poly basic CPU-reference mismatches: %d\n",fails);
    return fails ? 1 : 0;
}
