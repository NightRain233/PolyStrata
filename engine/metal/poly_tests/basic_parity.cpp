#include "strata/poly/kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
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
    uint32_t* u32() { return static_cast<uint32_t*>(ptr); }
    void put(const void* x,size_t n) { ck(g::memcpy_sync(ptr,x,n,g::kHostToDevice)); }
    std::vector<float> read(size_t n) { std::vector<float> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
    std::vector<int32_t> read_i32(size_t n) { std::vector<int32_t> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
    std::vector<uint32_t> read_u32(size_t n) { std::vector<uint32_t> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
};
bool near(float a, double b) { return std::isfinite(a) && std::abs(a-b) <= 3e-5 * (1+std::abs(b)); }

int test_route_pruning(g::Stream stream) {
    int fails = 0;
    const int n_expert = 64, n_used = 8, rows = 4;
    const float w_scale = 8.0f;

    // Test 1: Default byte-identical across gates 0..3
    for (int gate : {0, 1, 2, 3}) {
        std::vector<float> logits((size_t) rows * n_expert), bias(n_expert), escale(n_expert);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin(float(i) * 0.43f + float(gate)) * 2.5f;
        for (int e = 0; e < n_expert; ++e) {
            bias[e] = 0.05f * std::cos(float(e) * 0.31f);
            escale[e] = 0.8f + 0.01f * (e % 11);
        }
        Dev dl(logits.size() * 4), db(bias.size() * 4), de(escale.size() * 4);
        Dev di0((size_t) rows * n_used * 4), dw0((size_t) rows * n_used * 4);
        Dev di1((size_t) rows * n_used * 4), dw1((size_t) rows * n_used * 4);
        dl.put(logits.data(), logits.size() * 4);
        db.put(bias.data(), bias.size() * 4);
        de.put(escale.data(), escale.size() * 4);
        const float* pb = gate == 0 ? nullptr : db.f();
        const float* pe = gate == 0 ? de.f() : nullptr;
        const bool norm = gate != 3;
        const float ws = gate == 1 ? w_scale : 0.0f;
        p::route_rows(dl.f(), n_expert, n_used, rows, gate, 1.0f, pb, pe, norm, ws, di0.i32(), dw0.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, rows, gate, 1.0f, pb, pe, norm, ws, di1.i32(), dw1.f(), stream,
                      0, 0.0f, 2, false, nullptr);
        ck(g::stream_synchronize(stream));
        auto id0 = di0.read_i32((size_t) rows * n_used), id1 = di1.read_i32((size_t) rows * n_used);
        auto wt0 = dw0.read((size_t) rows * n_used), wt1 = dw1.read((size_t) rows * n_used);
        for (size_t i = 0; i < id0.size(); ++i) {
            if (id0[i] != id1[i] || std::memcmp(&wt0[i], &wt1[i], 4) != 0) ++fails;
        }
    }

    // Test 2A: Skewed logits with gpu_skip_weight = 0.10, gpu_skip_min = 2, tail_renorm = true/false + telemetry
    {
        // Construct 2 rows with clearly skewed sigmoid weights:
        // top 3 experts have large positive logits -> sigmoid ~0.95..0.99; remaining experts have logits ~ -4 -> sigmoid ~0.018
        // Sum of top 8 ~ 2.95 + 5*0.018 = 3.04 -> rel_0..2 ~ 0.32 >= 0.10, rel_3..7 ~ 0.006 < 0.10
        const int r2 = 2;
        std::vector<float> logits((size_t) r2 * n_expert, -4.0f);
        logits[3] = 4.5f;  logits[17] = 3.5f; logits[41] = 2.8f;
        logits[n_expert + 5] = 4.2f; logits[n_expert + 22] = 3.1f; logits[n_expert + 60] = 2.6f;
        Dev dl(logits.size() * 4), di_base(r2 * n_used * 4), dw_base(r2 * n_used * 4);
        Dev di_pr(r2 * n_used * 4), dw_pr(r2 * n_used * 4), di_rn(r2 * n_used * 4), dw_rn(r2 * n_used * 4);
        Dev dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, r2, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_base.i32(), dw_base.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, r2, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_pr.i32(), dw_pr.f(), stream, 0, 0.10f, 2, false, nullptr);
        p::route_rows(dl.f(), n_expert, n_used, r2, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_rn.i32(), dw_rn.f(), stream, 0, 0.10f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto id_b = di_base.read_i32(r2 * n_used), id_p = di_pr.read_i32(r2 * n_used), id_r = di_rn.read_i32(r2 * n_used);
        auto wt_b = dw_base.read(r2 * n_used), wt_p = dw_pr.read(r2 * n_used), wt_r = dw_rn.read(r2 * n_used);
        auto cnt = dcnt.read_u32(2);
        for (int r = 0; r < r2; ++r) {
            float sum_rn = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                const int idx = r * n_used + k;
                if (k < 3) {
                    if (id_p[idx] != id_b[idx] || id_r[idx] != id_b[idx]) ++fails;
                    if (std::abs(wt_p[idx] - wt_b[idx]) > 1e-5f) ++fails;
                    sum_rn += wt_r[idx];
                } else {
                    if (id_p[idx] != -1 || wt_p[idx] != 0.0f) ++fails;
                    if (id_r[idx] != -1 || wt_r[idx] != 0.0f) ++fails;
                }
            }
            if (std::abs(sum_rn - w_scale) > 1e-5f) ++fails;
        }
        // 5 weak experts dropped per row across 2 rows => 10 skipped of 16 total
        if (cnt[0] != 10u || cnt[1] != 16u) ++fails;
    }

    // Test 2B: Flat logits (all equal -> rel = 1/8 = 0.125) with gpu_skip_weight = 0.50, gpu_skip_min = 2 -> MUST keep 2
    {
        std::vector<float> logits(n_expert, 0.0f);
        Dev dl(logits.size() * 4), di(n_used * 4), dw(n_used * 4), dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, 1, 0, 1.0f, nullptr, nullptr, true, w_scale,
                      di.i32(), dw.f(), stream, 0, 0.50f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto ids = di.read_i32(n_used);
        auto wts = dw.read(n_used);
        auto cnt = dcnt.read_u32(2);
        int kept = 0;
        float sum_w = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (ids[k] >= 0) {
                ++kept;
                sum_w += wts[k];
            } else if (ids[k] != -1 || wts[k] != 0.0f) {
                ++fails;
            }
        }
        if (kept != 2) ++fails;
        if (std::abs(sum_w - w_scale) > 1e-5f) ++fails;
        if (cnt[0] != 6u || cnt[1] != 8u) ++fails;
    }

    // Test 2C: gpu_route_top = 4 -> keeps top 4, marks 4..7 with ids = -1, wts = 0.0f
    {
        std::vector<float> logits(n_expert);
        for (int e = 0; e < n_expert; ++e) logits[e] = std::sin(float(e) * 0.71f) * 2.0f;
        Dev dl(logits.size() * 4), di_b(n_used * 4), dw_b(n_used * 4), di_t(n_used * 4), dw_t(n_used * 4), dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, 1, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_b.i32(), dw_b.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, 1, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_t.i32(), dw_t.f(), stream, 4, 0.0f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto id_b = di_b.read_i32(n_used), id_t = di_t.read_i32(n_used);
        auto wt_t = dw_t.read(n_used);
        auto cnt = dcnt.read_u32(2);
        float sum_w = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (k < 4) {
                if (id_t[k] != id_b[k]) ++fails;
                sum_w += wt_t[k];
            } else {
                if (id_t[k] != -1 || wt_t[k] != 0.0f) ++fails;
            }
        }
        if (std::abs(sum_w - w_scale) > 1e-5f) ++fails;
        if (cnt[0] != 4u || cnt[1] != 8u) ++fails;
    }

    // Test 2D: moe_sum + expert_weights + swiglu_clamp_rows + geglu_rows hostile NaN & OOB safety
    {
        const int n = 256, n_exp = 8;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const int32_t ids[n_exp] = {3, -1, 7, -1, 1, -1, -1, -1};
        const float wts_init[n_exp] = {0.5f, 0.0f, 0.3f, 0.0f, 0.2f, 0.0f, 0.0f, 0.0f};
        std::vector<float> scale(n_exp), x(n_exp * n, qnan), acc_in(n), gu(n_exp * 2 * n, qnan);
        for (int e = 0; e < n_exp; ++e) scale[e] = 1.1f + 0.1f * float(e);
        for (int i = 0; i < n; ++i) acc_in[i] = 0.25f * std::sin(float(i));
        for (int k : {0, 2, 4}) {
            for (int i = 0; i < n; ++i) {
                x[k * n + i] = std::cos(float(k * n + i) * 0.13f);
                gu[k * 2 * n + i] = 0.5f * std::sin(float(k * n + i) * 0.07f);
                gu[k * 2 * n + n + i] = 0.7f * std::cos(float(k * n + i) * 0.11f);
            }
        }
        Dev dx(x.size() * 4), dw(n_exp * 4), ds(n_exp * 4), di(n_exp * 4), dacc(n * 4);
        Dev dgu(gu.size() * 4), dsw(n_exp * n * 4), dge(n_exp * n * 4);
        dx.put(x.data(), x.size() * 4);
        dw.put(wts_init, sizeof(wts_init));
        ds.put(scale.data(), scale.size() * 4);
        di.put(ids, sizeof(ids));
        dacc.put(acc_in.data(), acc_in.size() * 4);
        dgu.put(gu.data(), gu.size() * 4);

        // expert_weights must zero pruned slots without reading scale[-1]
        p::expert_weights(dw.f(), ds.f(), di.i32(), n_exp, stream);
        // moe_sum must skip w == 0.0f slots without reading NaN rows in dx
        p::moe_sum(dx.f(), dw.f(), dacc.f(), n, n_exp, 1, stream);
        // swiglu_clamp_rows & geglu_rows with ExpertScales::ids must skip ids[row] < 0 without reading scale[-1]
        p::ExpertScales es;
        es.gate = ds.f();
        es.up = ds.f();
        es.ids = di.i32();
        p::swiglu_clamp_rows(dgu.f(), dsw.f(), n, n_exp, 7.0f, stream, &es);
        p::geglu_rows(dgu.f(), dge.f(), n, n_exp, stream, &es);
        ck(g::stream_synchronize(stream));

        auto got_w = dw.read(n_exp);
        for (int k = 0; k < n_exp; ++k) {
            if (ids[k] < 0) {
                if (got_w[k] != 0.0f) ++fails;
            } else {
                if (!near(got_w[k], double(wts_init[k]) * scale[ids[k]])) ++fails;
            }
        }
        auto got_acc = dacc.read(n);
        for (int i = 0; i < n; ++i) {
            double ref = acc_in[i];
            for (int k : {0, 2, 4}) ref += double(wts_init[k] * scale[ids[k]]) * double(x[k * n + i]);
            if (!std::isfinite(got_acc[i]) || !near(got_acc[i], ref)) ++fails;
        }
        auto got_sw = dsw.read(n_exp * n), got_ge = dge.read(n_exp * n);
        for (int k : {0, 2, 4}) {
            const float sc = scale[ids[k]];
            for (int i = 0; i < n; ++i) {
                const float gv = gu[k * 2 * n + i] * sc, uv = gu[k * 2 * n + n + i] * sc;
                const double sw_ref = (double(std::min(gv, 7.0f)) / (1.0 + std::exp(-double(std::min(gv, 7.0f))))) *
                                      double(std::clamp(uv, -7.0f, 7.0f));
                const double ge_ref = 0.5 * gv * (1.0 + std::tanh(0.7978845608028654 * gv * (1.0 + 0.044715 * gv * gv))) * uv;
                if (!near(got_sw[k * n + i], sw_ref)) ++fails;
                if (!near(got_ge[k * n + i], ge_ref)) ++fails;
            }
        }
    }

    // Test 2E: Non-uniform escale (Gemma 4 ordering) with skip_weight > 0 + tail_renorm = true/false.
    // Verifies pre-scale rel & sum_kept followed by post-scale escale[id], and parity with host raw_prob recovery.
    {
        const int r2 = 2;
        const float in_scale = 1.0f / std::sqrt(256.0f);
        const float skip_w = 0.10f;
        const int skip_min = 2;
        std::vector<float> logits((size_t) r2 * n_expert, -16.0f);
        // Row 0: 3 strong experts (4, 19, 45) -> pre-scale rel ~0.40, 0.31, 0.24; weak experts rel ~0.007 < 0.10
        logits[4] = 48.0f;  logits[19] = 44.0f; logits[45] = 40.0f;
        // Row 1: 4 strong experts (7, 23, 38, 52) -> pre-scale rel ~0.31, 0.28, 0.22, 0.17; weak experts rel ~0.006 < 0.10
        logits[n_expert + 7] = 48.0f;  logits[n_expert + 23] = 46.0f;
        logits[n_expert + 38] = 42.0f; logits[n_expert + 52] = 38.0f;

        std::vector<float> escale(n_expert);
        for (int e = 0; e < n_expert; ++e) escale[e] = 0.7f + 0.05f * float(e % 9);
        // Wildly non-uniform scales: huge scales on weak experts (must still be pruned!),
        // tiny and negative scales on kept experts (must NOT be pruned, and must preserve sign/scale after renorm!).
        escale[0] = 100.0f;  escale[1] = 80.0f;  escale[2] = -50.0f;
        escale[4] = 3.7f;    escale[19] = -2.5f; escale[45] = 0.05f;
        escale[7] = 0.04f;   escale[23] = -1.8f; escale[38] = 4.2f;   escale[52] = 0.02f;

        Dev dl(logits.size() * 4), de(escale.size() * 4);
        Dev di_base(r2 * n_used * 4), dw_base(r2 * n_used * 4);
        Dev di_pr(r2 * n_used * 4), dw_pr(r2 * n_used * 4);
        Dev di_rn(r2 * n_used * 4), dw_rn(r2 * n_used * 4);
        Dev dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        de.put(escale.data(), escale.size() * 4);
        dcnt.put(zero2, sizeof(zero2));

        p::route_rows(dl.f(), n_expert, n_used, r2, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_base.i32(), dw_base.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, r2, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_pr.i32(), dw_pr.f(), stream, 0, skip_w, skip_min, false, nullptr);
        p::route_rows(dl.f(), n_expert, n_used, r2, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_rn.i32(), dw_rn.f(), stream, 0, skip_w, skip_min, true, dcnt.u32());
        ck(g::stream_synchronize(stream));

        auto id_b = di_base.read_i32(r2 * n_used), id_p = di_pr.read_i32(r2 * n_used), id_r = di_rn.read_i32(r2 * n_used);
        auto wt_b = dw_base.read(r2 * n_used), wt_p = dw_pr.read(r2 * n_used), wt_r = dw_rn.read(r2 * n_used);
        auto cnt = dcnt.read_u32(2);

        const int expect_kept[2] = {3, 4};
        for (int r = 0; r < r2; ++r) {
            // Direct CPU pre-scale softmax reference matching Gemma4::route + poly_route
            std::vector<float> probs(n_expert);
            float mx = logits[r * n_expert] * in_scale;
            for (int e = 1; e < n_expert; ++e) mx = std::max(mx, logits[r * n_expert + e] * in_scale);
            double all = 0.0;
            for (int e = 0; e < n_expert; ++e) all += probs[e] = std::exp(logits[r * n_expert + e] * in_scale - mx);
            const float inv = float(1.0 / all);
            std::vector<int> ref_ids(n_used);
            std::vector<float> ref_p(n_used);
            float sum_all = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e) if (probs[e] > probs[best]) best = e;
                ref_ids[k] = best;
                ref_p[k] = probs[best] * inv;
                sum_all += ref_p[k];
                probs[best] = -1.0f;
            }
            const float denom_all = std::max(sum_all, 6.103515625e-5f);
            float sum_kept = 0.0f;
            std::vector<bool> keep(n_used, true);
            int n_kept = 0;
            for (int k = 0; k < n_used; ++k) {
                const float rel = ref_p[k] / denom_all;
                if (k >= skip_min && rel < skip_w) keep[k] = false;
                else { sum_kept += ref_p[k]; ++n_kept; }
            }
            if (n_kept != expect_kept[r]) ++fails;

            // Host moe()/moe_defer() recovery from post-escale baseline weights wt_b
            const auto raw_prob = [&](int id, float wk) -> float {
                if (id >= 0 && id < n_expert) {
                    const float s = escale[(size_t) id];
                    return s != 0.0f ? (wk / s) : 0.0f;
                }
                return wk;
            };
            float h_all = 0.0f, h_kept = 0.0f;
            bool h_pruned = false;
            for (int k = 0; k < n_used; ++k) h_all += raw_prob(id_b[r * n_used + k], wt_b[r * n_used + k]);
            std::vector<bool> h_keep(n_used, true);
            for (int k = 0; k < n_used; ++k) {
                const int idx = r * n_used + k;
                const float rk = raw_prob(id_b[idx], wt_b[idx]);
                const float rel = h_all > 0.0f ? rk / h_all : 1.0f;
                if (k >= skip_min && rel < skip_w) { h_keep[k] = false; h_pruned = true; }
                else { h_kept += rk; }
            }
            const float h_scale = (h_pruned && h_kept > 0.0f && h_all > 0.0f) ? (h_all / h_kept) : 1.0f;

            for (int k = 0; k < n_used; ++k) {
                const int idx = r * n_used + k;
                if (keep[k] != h_keep[k]) ++fails;
                if (keep[k]) {
                    const double want_pr = (double(ref_p[k]) / double(denom_all)) * double(escale[ref_ids[k]]);
                    const double want_rn = (double(ref_p[k]) / double(std::max(sum_kept, 6.103515625e-5f))) * double(escale[ref_ids[k]]);
                    const double want_host = double(wt_b[idx]) * double(h_scale);
                    if (id_p[idx] != ref_ids[k] || id_r[idx] != ref_ids[k]) ++fails;
                    if (!near(wt_p[idx], want_pr)) ++fails;
                    if (!near(wt_r[idx], want_rn)) ++fails;
                    if (!near(wt_r[idx], want_host)) ++fails;
                } else {
                    if (id_p[idx] != -1 || wt_p[idx] != 0.0f) ++fails;
                    if (id_r[idx] != -1 || wt_r[idx] != 0.0f) ++fails;
                }
            }
        }
        // Row 0 drops 5, Row 1 drops 4 => 9 skipped of 16 total
        if (cnt[0] != 9u || cnt[1] != 16u) ++fails;

        // Zero escale edge case: must stay finite (0.0f) without NaN/Inf on GPU or host raw_prob
        escale[45] = 0.0f;
        de.put(escale.data(), escale.size() * 4);
        p::route_rows(dl.f(), n_expert, n_used, 1, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_rn.i32(), dw_rn.f(), stream, 0, skip_w, skip_min, true, nullptr);
        ck(g::stream_synchronize(stream));
        auto id_z = di_rn.read_i32(n_used), id_zb = di_base.read_i32(n_used);
        auto wt_z = dw_rn.read(n_used);
        for (int k = 0; k < n_used; ++k) {
            if (!std::isfinite(wt_z[k])) ++fails;
            if (k < 3 && id_z[k] != id_zb[k]) ++fails;
            if (k < 3 && id_z[k] == 45 && wt_z[k] != 0.0f) ++fails;
            if (k >= 3 && (id_z[k] != -1 || wt_z[k] != 0.0f)) ++fails;
        }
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
    fails += test_route_pruning(stream);
    ck(g::stream_destroy(stream));
    std::printf("poly basic CPU-reference mismatches: %d\n",fails);
    return fails ? 1 : 0;
}
