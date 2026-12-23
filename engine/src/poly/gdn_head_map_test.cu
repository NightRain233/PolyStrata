// Which key head a value head reads (gdn_head_map.hpp), checked on the GPU against double recurrences.
// The modulo's parity against the kernel is poly_gdn_mma_test.cu's job; this file proves the three things the
// port promises: the mapped call at the modulo is the plain call's bits (so no architecture that never asked
// for a map can notice this file exists), the mapped call at the interleave matches the pairing llama.cpp's
// qwen3next graph gives (a wrong map is a wrong answer, not an error, so nothing else would catch it), and a
// wrong map is visibly wrong: the interleave output must differ from the modulo's reference.
// CUDA only, like gdn_mma_test.cu; the HIP build compiles the same template instantiations from kernels.cu.
#include "strata/poly/kernels.hpp"
#include "gdn_head_map.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
using namespace strata::poly;
namespace {
constexpr int D = 128, H = 32, K = 16, Q = (2 * K + H) * D, O = H * D, S = H * D * D;
constexpr float eps = 1e-6f;   // H / K == 2, so the interleave maps value head h to key head h / 2
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Device {
    float* p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, n * sizeof(float))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<float>& v) { ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); }
    std::vector<float> get(size_t n) { std::vector<float> v(n); ck(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
};
struct Data {
    int n; std::vector<float> qkv, g, beta, z, dt, dec, w, state;   // names as gdn_mma_test.cu's Data
    Data(int rows, bool nonzero, unsigned seed) : n(rows), qkv(n * Q), g(n * H), beta(n * H), z(n * O),
                                                  dt(H), dec(H), w(D), state(S) {
        std::mt19937 rng(seed + n);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < K * D; ++i) { qkv[t * Q + i] = u(rng) * .01f; qkv[t * Q + K * D + i] = u(rng) * .1f; }
            for (int i = 0; i < O; ++i) qkv[t * Q + 2 * K * D + i] = u(rng) * .2f;
        }
        for (float& x : g) x = -.05f - .01f * std::abs(u(rng));
        for (float& x : beta) x = .5f + .2f * u(rng);
        for (float& x : z) x = u(rng);
        for (int h = 0; h < H; ++h) { dt[h] = -.1f * (1 + h % 3); dec[h] = -.5f - .4f * std::abs(u(rng)); }   // a < 0: exp(softplus * a) decays
        for (float& x : w) x = 1.f + .2f * u(rng);
        if (nonzero) for (float& x : state) x = u(rng) * .1f;
    }
};
struct Walk { std::vector<float> out, final; std::vector<std::vector<float>> snaps; };
/// gdn_step()'s formula over rows [a, a + rows) in double, from `initial`, the key head read through
/// gdn_key_head() - the very function the kernels compile.  `snaps` is the bitmask snap_of() takes: each bit
/// marks a row whose state, as it is after that row, is kept in the tokens' order.
Walk walk(const Data& d, GdnHeadMap map, int a, int rows, const std::vector<float>& initial, unsigned snaps = 0) {
    std::vector<double> st(initial.begin(), initial.end());
    Walk w; w.out.assign(rows * O, 0.f);
    double q[K][D], k[K][D];
    for (int t = a; t < a + rows; ++t) {
        for (int h = 0; h < K; ++h) {   // the call's own normalization, as gdn_mma_test.cu's reference does
            double qs = eps, ks = eps;
            for (int i = 0; i < D; ++i) { qs += double(d.qkv[t * Q + h * D + i]) * d.qkv[t * Q + h * D + i]; ks += double(d.qkv[t * Q + K * D + h * D + i]) * d.qkv[t * Q + K * D + h * D + i]; }
            for (int i = 0; i < D; ++i) { q[h][i] = d.qkv[t * Q + h * D + i] / std::sqrt(qs * D); k[h][i] = d.qkv[t * Q + K * D + h * D + i] / std::sqrt(ks); }
        }
        for (int h = 0; h < H; ++h) {
            const int hk = gdn_key_head(h, H, K, map);
            double gate = double(d.g[t * H + h]) + d.dt[h];
            double dc = std::exp((gate > 20 ? gate : std::log1p(std::exp(gate))) * d.dec[h]);
            double b = 1 / (1 + std::exp(-double(d.beta[t * H + h]))), sum = eps;
            double row[D];
            for (int j = 0; j < D; ++j) {
                double* col = st.data() + (h * D + j) * D; double sk = 0, o = 0;
                for (int i = 0; i < D; ++i) sk += col[i] * dc * k[hk][i];
                double delta = (d.qkv[t * Q + 2 * K * D + h * D + j] - sk) * b;
                for (int i = 0; i < D; ++i) { col[i] = col[i] * dc + k[hk][i] * delta; o += col[i] * q[hk][i]; }
                row[j] = o; sum += o * o / D;
            }
            for (int j = 0; j < D; ++j) { double z = d.z[t * O + h * D + j]; w.out[(t - a) * O + h * D + j] = float(row[j] / std::sqrt(sum) * d.w[j] * (z / (1 + std::exp(-z)))); }
        }
        if (snaps >> (t - a) & 1u) w.snaps.emplace_back(st.begin(), st.end());
    }
    w.final.assign(st.begin(), st.end());
    return w;
}
void compare(const char* label, const std::vector<float>& x, const std::vector<float>& y, double absolute,
             bool exact = false) {
    if (x.size() != y.size()) throw std::runtime_error("size");
    double err = 0, base = 0, mx = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) throw std::runtime_error("nonfinite");
        double e = double(x[i]) - y[i]; err += e * e; base += double(y[i]) * y[i]; mx = std::max(mx, std::abs(e));
    }
    double rel = std::sqrt(err / std::max(base, 1e-30));
    std::printf("%s L2=%.9g max=%.9g\n", label, rel, mx);
    if ((exact && mx != 0) || rel > 5e-4 || mx > absolute) throw std::runtime_error(label);
}
void differ(const char* label, const std::vector<float>& x, const std::vector<float>& y) {
    if (x.size() != y.size()) throw std::runtime_error("size");
    double err = 0, base = 0;
    for (size_t i = 0; i < x.size(); ++i) { double e = double(x[i]) - y[i]; err += e * e; base += double(y[i]) * y[i]; }
    double rel = std::sqrt(err / std::max(base, 1e-30));
    std::printf("%s L2=%.9g (must be far from 0)\n", label, rel);
    if (rel < 1e-3) throw std::runtime_error(label);   // the map made no difference: it is not threaded
}
struct Run { std::vector<float> out, state, snap; };
/// One call over a fresh copy of the data (qkv, alpha and beta are overwritten): the plain gdn_step() when
/// `mode` is 0, gdn_step_mapped() with the map otherwise (1 = modulo, 2 = interleave).
Run step(const Data& d, int mode, unsigned snaps = 0) {
    Device q(d.n * Q), g(d.n * H), b(d.n * H), z(d.n * O), dt(H), dec(H), w(D), s(S), out(d.n * O), snap(3 * S);
    q.put(d.qkv); g.put(d.g); b.put(d.beta); z.put(d.z); dt.put(d.dt); dec.put(d.dec); w.put(d.w); s.put(d.state);
    if (mode) gdn_step_mapped(q.p, g.p, b.p, dt.p, dec.p, s.p, z.p, w.p, out.p, D, H, K, d.n, eps, nullptr,
                              snaps ? snap.p : nullptr, S, snaps, 0, nullptr,
                              mode == 1 ? GdnHeadMap::modulo : GdnHeadMap::interleave);
    else gdn_step(q.p, g.p, b.p, dt.p, dec.p, s.p, z.p, w.p, out.p, D, H, K, d.n, eps, nullptr,
                  snaps ? snap.p : nullptr, S, snaps);
    ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
    return {out.get(d.n * O), s.get(S), snaps ? snap.get(3 * S) : std::vector<float>{}};
}
/// The two-sequence call: sequence k has rows [first, first + rows) and its own state.  Plain
/// gdn_step_seqs() when `mode` is 0; Run::state is the first sequence's, Run::snap the second's.
Run seqs(const Data& d, int mode, const std::vector<float>& state1) {
    const int n0 = d.n / 2, n1 = d.n - n0;
    SeqStates sq; sq.n = 2; sq.first[0] = 0; sq.rows[0] = n0; sq.first[1] = n0; sq.rows[1] = n1;
    Device q(d.n * Q), g(d.n * H), b(d.n * H), z(d.n * O), dt(H), dec(H), w(D), s0(S), s1(S), out(d.n * O);
    sq.state[0] = s0.p; sq.state[1] = s1.p;
    q.put(d.qkv); g.put(d.g); b.put(d.beta); z.put(d.z); dt.put(d.dt); dec.put(d.dec); w.put(d.w);
    s0.put(d.state); s1.put(state1);
    if (mode) gdn_step_seqs_mapped(q.p, g.p, b.p, dt.p, dec.p, sq, z.p, w.p, out.p, D, H, K, d.n, eps, nullptr,
                                   mode == 1 ? GdnHeadMap::modulo : GdnHeadMap::interleave);
    else gdn_step_seqs(q.p, g.p, b.p, dt.p, dec.p, sq, z.p, w.p, out.p, D, H, K, d.n, eps, nullptr);
    ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
    return {out.get(d.n * O), s0.get(S), s1.get(S)};
}

void mapped_modulo_is_the_plain_call() {
    std::puts("CASE mapped modulo == gdn_step(), bits"); std::fflush(stdout);
    for (int n : {1, 8, 64}) {
        Data d(n, true, 900);
        auto plain = step(d, 0), mapped = step(d, 1);
        compare("output", mapped.out, plain.out, 0, true);
        compare("state", mapped.state, plain.state, 0, true);
    }
}
void interleave_matches_the_graph() {
    std::puts("CASE mapped interleave == the qwen3next pairing, double"); std::fflush(stdout);
    for (int n : {1, 8, 64}) for (bool nz : {false, true}) {
        std::printf("rows=%d state=%d\n", n, nz); std::fflush(stdout);
        Data d(n, nz, 1400);
        auto gpu = step(d, 2);
        auto ref = walk(d, GdnHeadMap::interleave, 0, n, d.state);
        compare("interleave output", gpu.out, ref.out, .003);
        compare("interleave state", gpu.state, ref.final, .001);
        auto wrong = walk(d, GdnHeadMap::modulo, 0, n, d.state);   // the pairing the other architectures use
        differ("interleave vs modulo reference (must differ)", gpu.out, wrong.out);
    }
}
void seqs_mapped_modulo_is_the_plain_call() {
    std::puts("CASE seqs mapped modulo == gdn_step_seqs(), bits"); std::fflush(stdout);
    Data d(8, true, 2200);
    std::vector<float> state1(S); std::mt19937 rng(7); std::uniform_real_distribution<float> u(-.1f, .1f);
    for (float& x : state1) x = u(rng);
    auto plain = seqs(d, 0, state1), mapped = seqs(d, 1, state1);
    compare("output", mapped.out, plain.out, 0, true);
    compare("state 0", mapped.state, plain.state, 0, true);
    compare("state 1", mapped.snap, plain.snap, 0, true);
}
void seqs_interleave_matches_the_graph() {
    std::puts("CASE seqs mapped interleave == the qwen3next pairing, double"); std::fflush(stdout);
    Data d(8, true, 2400);
    std::vector<float> state1(S); std::mt19937 rng(9); std::uniform_real_distribution<float> u(-.1f, .1f);
    for (float& x : state1) x = u(rng);
    auto gpu = seqs(d, 2, state1);
    auto r0 = walk(d, GdnHeadMap::interleave, 0, d.n / 2, d.state);
    auto r1 = walk(d, GdnHeadMap::interleave, d.n / 2, d.n - d.n / 2, state1);
    std::vector<float> both = r0.out; both.insert(both.end(), r1.out.begin(), r1.out.end());
    compare("output", gpu.out, both, .003);
    compare("state 0", gpu.state, r0.final, .001);
    compare("state 1", gpu.snap, r1.final, .001);
}
void snapshots_after_the_row() {
    std::puts("CASE interleave snapshots == the state after the row"); std::fflush(stdout);
    Data d(8, true, 3100);
    const unsigned bits = 0b00001001;   // rows 0 and 3 leave a state, in the tokens' order
    auto gpu = step(d, 2, bits);
    auto ref = walk(d, GdnHeadMap::interleave, 0, d.n, d.state, bits);
    if (ref.snaps.size() != 2) throw std::runtime_error("snaps");
    std::vector<float> slot(ref.snaps[0].begin(), ref.snaps[0].end());
    compare("snap after row 0", std::vector<float>(gpu.snap.begin(), gpu.snap.begin() + S), slot, .001);
    compare("snap after row 3", std::vector<float>(gpu.snap.begin() + S, gpu.snap.begin() + 2 * S),
            ref.snaps[1], .001);
    auto plain = step(d, 0, bits), mapped = step(d, 1, bits);
    compare("modulo snap plain vs mapped", mapped.snap, plain.snap, 0, true);
}
}   // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::puts("SKIP head map test: no CUDA device"); return 77;
        }
        mapped_modulo_is_the_plain_call();
        interleave_matches_the_graph();
        seqs_mapped_modulo_is_the_plain_call();
        seqs_interleave_matches_the_graph();
        snapshots_after_the_row();
        std::puts("poly_gdn_head_map_test: ok");
    } catch (const std::exception& e) {
        std::printf("poly_gdn_head_map_test: FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
