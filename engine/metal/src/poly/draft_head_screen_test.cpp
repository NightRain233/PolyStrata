// metal/src/poly/draft_head_screen_test.cpp - Parity, policy, and 3x ICB graph replay tests
// for Metal 4 Apple10 register-direct `rw` 2-bit DraftHeadScreen + exact Q6_K rescore.
#include "df2_head_slice_policy.hpp"
#include "draft_head_screen.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace g = strata::gpu;
namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr uint32_t kTypeQ6K = 14u;

#define CK(call)                                                                      \
    do {                                                                              \
        g::Error _e = (call);                                                         \
        if (_e != g::kSuccess) {                                                      \
            std::fprintf(stderr, "Metal GPU error at %s:%d: %s\n", __FILE__, __LINE__,\
                         g::error_string(_e));                                        \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool registered = false;

    DevBuf() = default;
    explicit DevBuf(size_t b) : bytes(b) {
        if (b > 0) CK(g::malloc_device(&ptr, b));
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void reset() {
        if (registered && ptr) {
            p::metal_planar_pack_unregister_range(ptr, bytes);
            registered = false;
        }
        if (ptr) {
            g::free_device(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }

    void upload(const void* src, size_t n) {
        if (n > 0) CK(g::memcpy_sync(ptr, src, n, g::kHostToDevice));
    }
    void download(void* dst, size_t n) const {
        if (n > 0) CK(g::memcpy_sync(dst, ptr, n, g::kDeviceToHost));
    }
};

struct ResetOverrides {
    bool prev_opt = g::metal::optimize();
    ~ResetOverrides() {
        p::set_draft_head_screen_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_mm_backend_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
        md::set_metal_m3_broad_opt_override_for_test(-1);
        g::metal::set_optimize(prev_opt);
    }
};

inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = static_cast<__fp16>(std::clamp(f, -65504.0f, 65504.0f));
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

// Quantize one FP32 row [n_in] into GGUF Q6_K (210 B per 256 weights) and write exact dequantized FP32 values.
void quantize_q6k_row(const float* src, int n_in, uint8_t* dst, float* deq) {
    const int nsb = n_in / 256;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* x = src + sb * 256;
        uint8_t* blk = dst + size_t(sb) * 210u;
        std::memset(blk, 0, 210u);

        float sc_f[16];
        float max_sc = 0.0f;
        for (int g16 = 0; g16 < 16; ++g16) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[g16 * 16 + l]));
            sc_f[g16] = amax / 31.0f;
            max_sc = std::max(max_sc, sc_f[g16]);
        }
        const uint16_t d16 = f32_to_f16_bits(max_sc / 127.0f);
        const float d = f16_bits_to_f32(d16);
        blk[208] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[209] = static_cast<uint8_t>(d16 >> 8u);

        for (int g16 = 0; g16 < 16; ++g16) {
            int isc = (d > 0.0f) ? static_cast<int>(std::lrint(sc_f[g16] / d)) : 0;
            isc = std::clamp(isc, -127, 127);
            blk[192 + g16] = static_cast<uint8_t>(static_cast<int8_t>(isc));
            const float ds = d * static_cast<float>(isc);

            const int hlf = g16 >> 3;
            const int sub = g16 & 7;
            const int quad = sub >> 1;
            const int lshift = (quad & 2) ? 4 : 0;
            const int hshift = 2 * quad;
            uint8_t* ql = blk + hlf * 64 + ((quad & 1) ? 32 : 0);
            uint8_t* qh = blk + 128 + hlf * 32;

            for (int l = 0; l < 16; ++l) {
                const int l32 = (sub & 1) * 16 + l;
                int q = (ds != 0.0f) ? static_cast<int>(std::lrint(x[g16 * 16 + l] / ds)) + 32 : 32;
                q = std::clamp(q, 0, 63);
                ql[l32] |= static_cast<uint8_t>((q & 0xF) << lshift);
                qh[l32] |= static_cast<uint8_t>(((q >> 4) & 3) << hshift);
                deq[sb * 256 + g16 * 16 + l] = ds * static_cast<float>(q - 32);
            }
        }
    }
}

struct SynthHead {
    int n_in = 0;
    int src_rows = 0;
    size_t row_bytes = 0;
    std::vector<uint8_t> raw_q6k;
    std::vector<float> deq;
};

SynthHead make_synth_q6k_head(int n_in, int src_rows, uint32_t seed) {
    SynthHead h;
    h.n_in = n_in;
    h.src_rows = src_rows;
    h.row_bytes = size_t(n_in / 256) * 210u;
    h.raw_q6k.resize(size_t(src_rows) * h.row_bytes);
    h.deq.resize(size_t(src_rows) * size_t(n_in));

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.06f);
    std::vector<float> tmp(static_cast<size_t>(n_in));
    for (int r = 0; r < src_rows; ++r) {
        for (int i = 0; i < n_in; ++i) tmp[size_t(i)] = nd(rng);
        quantize_q6k_row(tmp.data(), n_in,
                         h.raw_q6k.data() + size_t(r) * h.row_bytes,
                         h.deq.data() + size_t(r) * size_t(n_in));
    }
    return h;
}

// Build realistic query hidden states: small Gaussian noise + 24 scattered Zipfian vocab spikes.
std::vector<float> make_zipf_queries(const SynthHead& h, const std::vector<int32_t>& vocab,
                                     int ncols, uint32_t seed) {
    const int n_rows = vocab.empty() ? h.src_rows : static_cast<int>(vocab.size());
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> row_dist(0, n_rows - 1);
    std::normal_distribution<float> noise(0.0f, 0.02f);

    std::vector<float> x(size_t(ncols) * size_t(h.n_in), 0.0f);
    for (int c = 0; c < ncols; ++c) {
        float* xc = x.data() + size_t(c) * size_t(h.n_in);
        for (int i = 0; i < h.n_in; ++i) xc[i] = noise(rng);
        const int n_spikes = std::min(24, n_rows);
        for (int j = 0; j < n_spikes; ++j) {
            const int r = row_dist(rng);
            const int sr = vocab.empty() ? r : vocab[size_t(r)];
            const float* w = h.deq.data() + size_t(sr) * size_t(h.n_in);
            const float amp = 1.6f / std::pow(static_cast<float>(j + 1), 0.35f);
            for (int i = 0; i < h.n_in; ++i) xc[i] += amp * w[i];
        }
    }
    return x;
}

struct RefTopK {
    std::vector<float> val;     // [ncols * k]
    std::vector<int32_t> tok;   // [ncols * k]
    std::vector<double> all;    // [ncols * n_rows]
};

RefTopK compute_ref_topk(const SynthHead& h, const std::vector<int32_t>& vocab,
                         const std::vector<float>& x, int ncols, int k, float head_scale) {
    const int n_rows = vocab.empty() ? h.src_rows : static_cast<int>(vocab.size());
    RefTopK out;
    out.val.assign(size_t(ncols) * size_t(k), -INFINITY);
    out.tok.assign(size_t(ncols) * size_t(k), -1);
    out.all.resize(size_t(ncols) * size_t(n_rows));

    for (int c = 0; c < ncols; ++c) {
        const float* xc = x.data() + size_t(c) * size_t(h.n_in);
        std::vector<std::pair<double, int>> pairs(static_cast<size_t>(n_rows));
        for (int r = 0; r < n_rows; ++r) {
            const int sr = vocab.empty() ? r : vocab[size_t(r)];
            const float* w = h.deq.data() + size_t(sr) * size_t(h.n_in);
            double acc = 0.0;
            for (int i = 0; i < h.n_in; ++i) acc += double(w[i]) * double(xc[i]);
            const double v = acc * double(head_scale);
            out.all[size_t(c) * size_t(n_rows) + size_t(r)] = v;
            pairs[size_t(r)] = {v, r};
        }
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const int lim = std::min(k, n_rows);
        for (int j = 0; j < lim; ++j) {
            out.val[size_t(c) * size_t(k) + size_t(j)] = static_cast<float>(pairs[size_t(j)].first);
            const int r = pairs[size_t(j)].second;
            out.tok[size_t(c) * size_t(k) + size_t(j)] = vocab.empty() ? r : vocab[size_t(r)];
        }
    }
    return out;
}

int test_policy_gating() {
    int bad = 0;
    ResetOverrides guard;

    const bool real_m4 = (md::hw_topo().is_apple10 && md::mm_backend() == md::MmBackend::Metal4Mpp);
    const uintptr_t fake_addr = 0x10000000ULL;
    const void* fake_ptr = reinterpret_cast<const void*>(fake_addr);

    // Non-Apple10 must fail closed.
    {
        md::MetalHwTopo t = md::hw_topo();
        t.is_apple10 = false;
        t.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&t);
        if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, fake_ptr)) {
            std::printf("FAIL policy: non-Apple10 returned available=true\n");
            ++bad;
        }
    }
    md::set_hw_topo_override_for_test(nullptr);

    // Force-M3, --no-metal-optimize (optimize=false), and non-M4 backends must fail closed.
    g::metal::set_optimize(false);
    if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, fake_ptr)) {
        std::printf("FAIL policy: optimize=false returned available=true\n");
        ++bad;
    }
    g::metal::set_optimize(true);

    md::set_metal_force_m3_override_for_test(1);
    if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, fake_ptr)) {
        std::printf("FAIL policy: force_m3=1 returned available=true\n");
        ++bad;
    }
    md::set_metal_force_m3_override_for_test(-1);

    md::set_mm_backend_for_test(1);  // M3
    if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, fake_ptr)) {
        std::printf("FAIL policy: Metal3Simdgroup returned available=true\n");
        ++bad;
    }
    md::set_mm_backend_for_test(0);  // Scalar
    if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, fake_ptr)) {
        std::printf("FAIL policy: Scalar returned available=true\n");
        ++bad;
    }
    md::set_mm_backend_for_test(-1);

    // Unsupported types & widths must fail closed.
    for (uint32_t bt : {0u, 1u, 8u, 12u, 13u, 30u}) {
        if (p::metal_draft_head_screen_available(bt, 2048, fake_ptr)) {
            std::printf("FAIL policy: unsupported type %u returned available=true\n", bt);
            ++bad;
        }
    }
    for (int bw : {0, -256, 128, 256, 768, 4096}) {
        if (p::metal_draft_head_screen_available(kTypeQ6K, bw, fake_ptr)) {
            std::printf("FAIL policy: unsupported n_in=%d returned available=true\n", bw);
            ++bad;
        }
    }

    if (real_m4) {
        for (int gw : {512, 1024, 2048, 3072}) {
            if (!p::metal_draft_head_screen_available(kTypeQ6K, gw, fake_ptr)) {
                std::printf("FAIL policy: Apple10 M4 Q6_K n_in=%d returned available=false\n", gw);
                ++bad;
            }
        }
        // Check planar format whitelist: Q6_K_N8 and Q6_K_N16 allowed, Q8_0_K8 and Q4_K_N16 rejected.
        DevBuf dummy(4096);
        p::metal_planar_pack_register(dummy.ptr, 4096, p::PlanarPackFormat::Q6_K_N8, 2048, 64);
        if (!p::metal_draft_head_screen_available(kTypeQ6K, 2048, dummy.ptr)) {
            std::printf("FAIL policy: Q6_K_N8 rejected\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(dummy.ptr, 4096);

        p::metal_planar_pack_register(dummy.ptr, 4096, p::PlanarPackFormat::Q6_K_N16, 2048, 64);
        if (!p::metal_draft_head_screen_available(kTypeQ6K, 2048, dummy.ptr)) {
            std::printf("FAIL policy: Q6_K_N16 (n_out=64) rejected\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(dummy.ptr, 4096);

        // Non-16-multiple (and 0) Q6_K_N16 must fail closed in metal_draft_head_screen_available.
        for (int64_t bad_no : {int64_t(0), int64_t(70)}) {
            p::metal_planar_pack_register(dummy.ptr, 4096, p::PlanarPackFormat::Q6_K_N16, 2048, bad_no);
            if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, dummy.ptr)) {
                std::printf("FAIL policy: Q6_K_N16 non-16-multiple n_out=%lld accepted\n", (long long) bad_no);
                ++bad;
            }
            p::metal_planar_pack_unregister_range(dummy.ptr, 4096);
        }

        p::metal_planar_pack_register(dummy.ptr, 4096, p::PlanarPackFormat::Q4_K_N16, 2048, 64);
        if (p::metal_draft_head_screen_available(kTypeQ6K, 2048, dummy.ptr)) {
            std::printf("FAIL policy: Q4_K_N16 accepted\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(dummy.ptr, 4096);
    }

    // Tier default & override policy for draft_head_screen_enabled() / metal_draft_screen_tier_default().
    {
        auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.is_apple11 = a11;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const md::MetalHwTopo pro_20c_64g = make_topo(true, false, 17, 20, 64);
        const md::MetalHwTopo ultra_64c_256g = make_topo(true, false, 17, 64, 256);
        const md::MetalHwTopo m5_8c_16g = make_topo(true, false, 17, 8, 16);
        const md::MetalHwTopo m4_10c_16g = make_topo(false, false, 16, 10, 16);
        const bool env_unset = (md::parse_optional_bool_env("STRATA_POLY_DRAFT_SCREEN") < 0);

        p::set_draft_head_screen_for_test(-1);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_muse_glimmer_override_for_test(0);
        md::set_hw_topo_override_for_test(&pro_20c_64g);
        if (!md::metal_draft_screen_tier_default() || (env_unset && !p::draft_head_screen_enabled())) {
            std::printf("FAIL policy: apple10-64g+ non-Muse must default draft_screen ON\n");
            ++bad;
        }
        md::set_metal_muse_glimmer_override_for_test(1);
        if (md::metal_draft_screen_tier_default() || (env_unset && p::draft_head_screen_enabled())) {
            std::printf("FAIL policy: MuseGlimmer on apple10-64g+ must keep draft_screen OFF\n");
            ++bad;
        }
        md::set_metal_muse_glimmer_override_for_test(0);
        md::set_metal_force_m3_override_for_test(1);
        if (md::metal_draft_screen_tier_default() || (env_unset && p::draft_head_screen_enabled())) {
            std::printf("FAIL policy: FORCE_M3=1 must keep draft_screen OFF\n");
            ++bad;
        }
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_autotune_override_for_test(0);
        if (md::metal_draft_screen_tier_default() || (env_unset && p::draft_head_screen_enabled())) {
            std::printf("FAIL policy: AUTOTUNE=0 must keep draft_screen OFF\n");
            ++bad;
        }
        md::set_metal_autotune_override_for_test(1);
        for (const md::MetalHwTopo& non_pro : {ultra_64c_256g, m5_8c_16g, m4_10c_16g}) {
            md::set_hw_topo_override_for_test(&non_pro);
            if (md::metal_draft_screen_tier_default() || (env_unset && p::draft_head_screen_enabled())) {
                std::printf("FAIL policy: non-Pro tier must keep draft_screen OFF\n");
                ++bad;
            }
        }
        md::set_hw_topo_override_for_test(&pro_20c_64g);
        p::set_draft_head_screen_for_test(0);
        if (p::draft_head_screen_enabled()) {
            std::printf("FAIL policy: test override 0 must disable draft_head_screen_enabled()\n");
            ++bad;
        }
        md::set_hw_topo_override_for_test(&ultra_64c_256g);
        p::set_draft_head_screen_for_test(1);
        if (!p::draft_head_screen_enabled()) {
            std::printf("FAIL policy: test override 1 must enable draft_head_screen_enabled()\n");
            ++bad;
        }
        p::set_draft_head_screen_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
    }

    if (bad == 0) std::printf("PASS policy_gating (real_m4=%d)\n", int(real_m4));
    return bad;
}

const char* fmt_name(p::PlanarPackFormat fmt) {
    switch (fmt) {
    case p::PlanarPackFormat::None:     return "raw_Q6_K";
    case p::PlanarPackFormat::Q6_K_N8:  return "Q6_K_N8";
    case p::PlanarPackFormat::Q6_K_N16: return "Q6_K_N16";
    default: return "other";
    }
}

int run_format_case(g::Stream s, p::PlanarPackFormat fmt, int n_in, int src_rows,
                    const std::vector<int32_t>& vocab, const std::vector<int>& ncols_list,
                    const std::vector<int>& k_list, float head_scale,
                    bool run_top1, bool run_icb, uint32_t seed) {
    int bad = 0;
    const int out_rows = vocab.empty() ? src_rows : static_cast<int>(vocab.size());
    const SynthHead h = make_synth_q6k_head(n_in, src_rows, seed);

    DevBuf d_head(h.raw_q6k.size());
    d_head.upload(h.raw_q6k.data(), h.raw_q6k.size());

    if (fmt == p::PlanarPackFormat::Q6_K_N8) {
        p::repack_q6_k_to_n8_inplace_gpu(d_head.ptr, n_in, src_rows, s);
        CK(g::stream_synchronize(s));
        p::metal_planar_pack_register(d_head.ptr, d_head.bytes, p::PlanarPackFormat::Q6_K_N8, n_in, src_rows);
        d_head.registered = true;
    } else if (fmt == p::PlanarPackFormat::Q6_K_N16) {
        p::repack_q6_k_to_n16_inplace_gpu(d_head.ptr, n_in, src_rows, s);
        CK(g::stream_synchronize(s));
        p::metal_planar_pack_register(d_head.ptr, d_head.bytes, p::PlanarPackFormat::Q6_K_N16, n_in, src_rows);
        d_head.registered = true;
    }

    DevBuf d_vocab(vocab.size() * sizeof(int32_t));
    if (!vocab.empty()) {
        d_vocab.upload(vocab.data(), d_vocab.bytes);
    }

    const size_t tbl_bytes = p::draft_head_screen_bytes(n_in, out_rows);
    DevBuf d_screen(tbl_bytes);
    p::draft_head_screen_pack(d_head.ptr, kTypeQ6K, n_in, src_rows,
                              vocab.empty() ? nullptr : static_cast<const int32_t*>(d_vocab.ptr),
                              out_rows, d_screen.ptr, s);
    CK(g::stream_synchronize(s));

    const int max_cols = *std::max_element(ncols_list.begin(), ncols_list.end());
    const int max_k = *std::max_element(k_list.begin(), k_list.end());
    DevBuf d_scratch(p::draft_head_screen_topk_scratch_bytes(out_rows, max_cols));
    DevBuf d_x(size_t(max_cols) * size_t(n_in) * sizeof(float));
    DevBuf d_val(size_t(max_cols) * size_t(max_k) * sizeof(float));
    DevBuf d_tok(size_t(max_cols) * size_t(max_k) * sizeof(int32_t));

    // Build lookup from remapped token ID -> internal row index for exact rescore checking.
    std::vector<int> tok_to_row;
    if (!vocab.empty()) {
        tok_to_row.assign(size_t(src_rows), -1);
        for (int r = 0; r < out_rows; ++r) tok_to_row[size_t(vocab[size_t(r)])] = r;
    }

    int total_recall_hits = 0;
    int total_recall_den = 0;
    double worst_rescore_err = 0.0;

    for (int ncols : ncols_list) {
        const auto x_host = make_zipf_queries(h, vocab, ncols, seed + uint32_t(ncols * 97));
        d_x.upload(x_host.data(), x_host.size() * sizeof(float));

        for (int k : k_list) {
            const RefTopK ref = compute_ref_topk(h, vocab, x_host, ncols, k, head_scale);

            CK(g::memset_async(d_val.ptr, 0, size_t(ncols) * size_t(k) * sizeof(float), s));
            CK(g::memset_async(d_tok.ptr, 0xFF, size_t(ncols) * size_t(k) * sizeof(int32_t), s));
            p::draft_head_screen_topk(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_x.ptr), n_in, out_rows, ncols, k,
                                      head_scale,
                                      vocab.empty() ? nullptr : static_cast<const int32_t*>(d_vocab.ptr),
                                      d_scratch.ptr,
                                      static_cast<float*>(d_val.ptr),
                                      static_cast<int32_t*>(d_tok.ptr), s);
            CK(g::stream_synchronize(s));

            std::vector<float> got_val(size_t(ncols) * size_t(k));
            std::vector<int32_t> got_tok(size_t(ncols) * size_t(k));
            d_val.download(got_val.data(), got_val.size() * sizeof(float));
            d_tok.download(got_tok.data(), got_tok.size() * sizeof(int32_t));

            for (int c = 0; c < ncols; ++c) {
                for (int j = 0; j < k; ++j) {
                    const size_t idx = size_t(c) * size_t(k) + size_t(j);
                    const float gv = got_val[idx];
                    const int32_t gt = got_tok[idx];
                    if (j < out_rows) {
                        if (!std::isfinite(gv) || gt < 0 || gt >= src_rows) {
                            std::printf("FAIL %s ni=%d rows=%d nc=%d k=%d c=%d j=%d: bad val=%g tok=%d\n",
                                        fmt_name(fmt), n_in, out_rows, ncols, k, c, j, gv, gt);
                            ++bad;
                            continue;
                        }
                        if (j > 0) {
                            const float prev_v = got_val[idx - 1];
                            if (gv > prev_v) {
                                std::printf("FAIL %s ni=%d rows=%d nc=%d k=%d c=%d j=%d: not descending (%g > %g)\n",
                                            fmt_name(fmt), n_in, out_rows, ncols, k, c, j, gv, prev_v);
                                ++bad;
                            }
                        }
                        const int r = vocab.empty() ? gt : tok_to_row[size_t(gt)];
                        if (r < 0 || r >= out_rows) {
                            std::printf("FAIL %s ni=%d rows=%d nc=%d k=%d c=%d j=%d: unmapped tok=%d\n",
                                        fmt_name(fmt), n_in, out_rows, ncols, k, c, j, gt);
                            ++bad;
                            continue;
                        }
                        const double rv = ref.all[size_t(c) * size_t(out_rows) + size_t(r)];
                        const double err = std::fabs(double(gv) - rv);
                        worst_rescore_err = std::max(worst_rescore_err, err);
                        if (err >= 1e-4) {
                            std::printf("FAIL %s ni=%d rows=%d nc=%d k=%d c=%d j=%d: rescore err=%.3e (got=%g ref=%g)\n",
                                        fmt_name(fmt), n_in, out_rows, ncols, k, c, j, err, gv, rv);
                            ++bad;
                        }
                    } else {
                        if (gt != -1 || gv != -INFINITY) {
                            std::printf("FAIL %s pad mismatch at j=%d: tok=%d val=%g\n", fmt_name(fmt), j, gt, gv);
                            ++bad;
                        }
                    }
                }
                // Check recall on top-min(k, 16, out_rows)
                const int r_lim = std::min({k, 16, out_rows});
                for (int j = 0; j < r_lim; ++j) {
                    const int32_t want_tok = ref.tok[size_t(c) * size_t(k) + size_t(j)];
                    bool found = false;
                    for (int m = 0; m < k; ++m) {
                        if (got_tok[size_t(c) * size_t(k) + size_t(m)] == want_tok) {
                            found = true;
                            break;
                        }
                    }
                    if (found) ++total_recall_hits;
                    ++total_recall_den;
                }
            }

            // 3x Metal ICB graph capture & bit-exact replay check on key shapes
            if (run_icb && k == 16 && (ncols == 7 || ncols == 20)) {
                CK(g::begin_capture(s));
                p::draft_head_screen_topk(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                          static_cast<const float*>(d_x.ptr), n_in, out_rows, ncols, k,
                                          head_scale,
                                          vocab.empty() ? nullptr : static_cast<const int32_t*>(d_vocab.ptr),
                                          d_scratch.ptr,
                                          static_cast<float*>(d_val.ptr),
                                          static_cast<int32_t*>(d_tok.ptr), s);
                g::Graph gr{};
                CK(g::end_capture(s, &gr));
                g::GraphExec ex{};
                CK(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    CK(g::memset_async(d_val.ptr, 0, size_t(ncols) * size_t(k) * sizeof(float), s));
                    CK(g::memset_async(d_tok.ptr, 0xFF, size_t(ncols) * size_t(k) * sizeof(int32_t), s));
                    CK(g::graph_launch(ex, s));
                    CK(g::stream_synchronize(s));
                    std::vector<float> rep_val(got_val.size());
                    std::vector<int32_t> rep_tok(got_tok.size());
                    d_val.download(rep_val.data(), rep_val.size() * sizeof(float));
                    d_tok.download(rep_tok.data(), rep_tok.size() * sizeof(int32_t));
                    if (std::memcmp(rep_val.data(), got_val.data(), got_val.size() * sizeof(float)) != 0 ||
                        std::memcmp(rep_tok.data(), got_tok.data(), got_tok.size() * sizeof(int32_t)) != 0) {
                        std::printf("FAIL %s ICB topk replay mismatch (ni=%d rows=%d nc=%d rep=%d)\n",
                                    fmt_name(fmt), n_in, out_rows, ncols, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    const double recall_pct = (total_recall_den > 0) ? (100.0 * double(total_recall_hits) / double(total_recall_den)) : 100.0;
    if (recall_pct < 99.0) {
        std::printf("FAIL %s ni=%d rows=%d vocab=%zu scale=%.2f: recall=%.2f%% < 99.0%%\n",
                    fmt_name(fmt), n_in, out_rows, vocab.size(), head_scale, recall_pct);
        ++bad;
    }

    // Single-column draft_head_screen_top1 + 3x ICB replay
    if (run_top1) {
        const auto x1_host = make_zipf_queries(h, vocab, 1, seed + 777u);
        d_x.upload(x1_host.data(), x1_host.size() * sizeof(float));
        const RefTopK ref1 = compute_ref_topk(h, vocab, x1_host, 1, 1, head_scale);

        // Full-vocab FP64 softmax probability for argmax
        double max_l = -INFINITY;
        for (int r = 0; r < out_rows; ++r) max_l = std::max(max_l, ref1.all[size_t(r)]);
        double sum_e = 0.0;
        for (int r = 0; r < out_rows; ++r) sum_e += std::exp(ref1.all[size_t(r)] - max_l);
        const double ref_prob = 1.0 / sum_e;

        DevBuf d_scr1(p::draft_head_screen_top1_scratch_bytes(out_rows));
        DevBuf d_id(sizeof(int32_t));
        DevBuf d_logit(sizeof(float));
        DevBuf d_prob(sizeof(float));

        p::draft_head_screen_top1(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                  static_cast<const float*>(d_x.ptr), n_in, out_rows, head_scale,
                                  vocab.empty() ? nullptr : static_cast<const int32_t*>(d_vocab.ptr),
                                  d_scr1.ptr,
                                  static_cast<int32_t*>(d_id.ptr),
                                  static_cast<float*>(d_logit.ptr),
                                  static_cast<float*>(d_prob.ptr), s);
        CK(g::stream_synchronize(s));

        int32_t got_id = -1;
        float got_logit = 0.0f, got_prob = 0.0f;
        d_id.download(&got_id, sizeof(int32_t));
        d_logit.download(&got_logit, sizeof(float));
        d_prob.download(&got_prob, sizeof(float));

        const double l_err = std::fabs(double(got_logit) - double(ref1.val[0]));
        if (got_id != ref1.tok[0] || l_err >= 1e-4 || !(got_prob > 0.0f && got_prob <= 1.0001f) ||
            std::fabs(double(got_prob) - ref_prob) > 0.15) {
            std::printf("FAIL %s top1 ni=%d rows=%d: got=(id=%d, logit=%g, prob=%g) ref=(id=%d, logit=%g, prob=%g)\n",
                        fmt_name(fmt), n_in, out_rows, got_id, got_logit, got_prob,
                        ref1.tok[0], ref1.val[0], ref_prob);
            ++bad;
        }

        if (run_icb) {
            CK(g::begin_capture(s));
            p::draft_head_screen_top1(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_x.ptr), n_in, out_rows, head_scale,
                                      vocab.empty() ? nullptr : static_cast<const int32_t*>(d_vocab.ptr),
                                      d_scr1.ptr,
                                      static_cast<int32_t*>(d_id.ptr),
                                      static_cast<float*>(d_logit.ptr),
                                      static_cast<float*>(d_prob.ptr), s);
            g::Graph gr{};
            CK(g::end_capture(s, &gr));
            g::GraphExec ex{};
            CK(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                CK(g::memset_async(d_id.ptr, 0xFF, sizeof(int32_t), s));
                CK(g::memset_async(d_logit.ptr, 0, sizeof(float), s));
                CK(g::memset_async(d_prob.ptr, 0, sizeof(float), s));
                CK(g::graph_launch(ex, s));
                CK(g::stream_synchronize(s));
                int32_t rid = -1;
                float rlogit = 0.0f, rprob = 0.0f;
                d_id.download(&rid, sizeof(int32_t));
                d_logit.download(&rlogit, sizeof(float));
                d_prob.download(&rprob, sizeof(float));
                if (rid != got_id ||
                    std::memcmp(&rlogit, &got_logit, sizeof(float)) != 0 ||
                    std::memcmp(&rprob, &got_prob, sizeof(float)) != 0) {
                    std::printf("FAIL %s ICB top1 replay mismatch rep=%d\n", fmt_name(fmt), rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    if (bad == 0) {
        std::printf("PASS %s ni=%d src=%d out=%d vocab=%zu scale=%.2f: recall=%.2f%% (%d/%d) max_rescore_err=%.2e%s\n",
                    fmt_name(fmt), n_in, src_rows, out_rows, vocab.size(), head_scale,
                    recall_pct, total_recall_hits, total_recall_den, worst_rescore_err,
                    run_icb ? " [ICB 3x bit-exact]" : "");
    }
    return bad;
}

int test_edge_cases(g::Stream s) {
    int bad = 0;
    // 1. Small n_rows=96 (n_cands = 8 < k_cand = 128) + padding beyond out_rows when k=32
    const int n_in = 256;
    const int n_rows = 96;
    const int ncols = 4;
    const int k = 16;
    const SynthHead h = make_synth_q6k_head(n_in, n_rows, 4242u);
    DevBuf d_head(h.raw_q6k.size());
    d_head.upload(h.raw_q6k.data(), h.raw_q6k.size());
    DevBuf d_screen(p::draft_head_screen_bytes(n_in, n_rows));
    p::draft_head_screen_pack(d_head.ptr, kTypeQ6K, n_in, n_rows, nullptr, n_rows, d_screen.ptr, s);
    CK(g::stream_synchronize(s));

    // Zero input: all scores tie at 0.0f -> deterministic smallest rows [0..k-1]
    std::vector<float> zero_x(size_t(ncols) * size_t(n_in), 0.0f);
    DevBuf d_x(zero_x.size() * sizeof(float));
    d_x.upload(zero_x.data(), d_x.bytes);
    DevBuf d_scratch(p::draft_head_screen_topk_scratch_bytes(n_rows, ncols));
    DevBuf d_val(size_t(ncols) * size_t(k) * sizeof(float));
    DevBuf d_tok(size_t(ncols) * size_t(k) * sizeof(int32_t));

    p::draft_head_screen_topk(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                              static_cast<const float*>(d_x.ptr), n_in, n_rows, ncols, k, 1.0f,
                              nullptr, d_scratch.ptr,
                              static_cast<float*>(d_val.ptr),
                              static_cast<int32_t*>(d_tok.ptr), s);
    CK(g::stream_synchronize(s));

    std::vector<float> gv(size_t(ncols) * size_t(k));
    std::vector<int32_t> gt(size_t(ncols) * size_t(k));
    d_val.download(gv.data(), gv.size() * sizeof(float));
    d_tok.download(gt.data(), gt.size() * sizeof(int32_t));

    // Every TG emits top-4 smallest rows: tg0 -> 0,1,2,3; tg1 -> 64,65,66,67 (total 8 valid candidates)
    const int32_t expect_tok[8] = {0, 1, 2, 3, 64, 65, 66, 67};
    for (int c = 0; c < ncols; ++c) {
        for (int j = 0; j < 8; ++j) {
            if (gt[size_t(c) * size_t(k) + size_t(j)] != expect_tok[j] ||
                gv[size_t(c) * size_t(k) + size_t(j)] != 0.0f) {
                std::printf("FAIL edge zero-tie c=%d j=%d: got=(%d, %g) expect=(%d, 0)\n",
                            c, j, gt[size_t(c) * size_t(k) + size_t(j)],
                            gv[size_t(c) * size_t(k) + size_t(j)], expect_tok[j]);
                ++bad;
            }
        }
        for (int j = 8; j < k; ++j) {
            if (gt[size_t(c) * size_t(k) + size_t(j)] != -1 ||
                gv[size_t(c) * size_t(k) + size_t(j)] != -INFINITY) {
                std::printf("FAIL edge zero-tie pad c=%d j=%d: got=(%d, %g)\n",
                            c, j, gt[size_t(c) * size_t(k) + size_t(j)],
                            gv[size_t(c) * size_t(k) + size_t(j)]);
                ++bad;
            }
        }
    }

    // 2. Non-16-multiple Q6_K_N16 must throw std::invalid_argument consistently across pack/topk/top1.
    {
        DevBuf d_bad_n16(h.raw_q6k.size());
        p::metal_planar_pack_register(d_bad_n16.ptr, d_bad_n16.bytes, p::PlanarPackFormat::Q6_K_N16, n_in, 70);
        bool pack_threw = false, topk_threw = false, top1_threw = false;
        try {
            p::draft_head_screen_pack(d_bad_n16.ptr, kTypeQ6K, n_in, 70, nullptr, 70, d_screen.ptr, s);
        } catch (const std::invalid_argument&) {
            pack_threw = true;
        }
        try {
            p::draft_head_screen_topk(d_screen.ptr, d_bad_n16.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_x.ptr), n_in, 70, 1, 1, 1.0f,
                                      nullptr, d_scratch.ptr,
                                      static_cast<float*>(d_val.ptr),
                                      static_cast<int32_t*>(d_tok.ptr), s);
        } catch (const std::invalid_argument&) {
            topk_threw = true;
        }
        DevBuf d_t1_scr(p::draft_head_screen_top1_scratch_bytes(70));
        DevBuf d_t1_id(sizeof(int32_t));
        DevBuf d_t1_val(sizeof(float));
        DevBuf d_t1_prob(sizeof(float));
        try {
            p::draft_head_screen_top1(d_screen.ptr, d_bad_n16.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_x.ptr), n_in, 70, 1.0f,
                                      nullptr, d_t1_scr.ptr,
                                      static_cast<int32_t*>(d_t1_id.ptr),
                                      static_cast<float*>(d_t1_val.ptr),
                                      static_cast<float*>(d_t1_prob.ptr), s);
        } catch (const std::invalid_argument&) {
            top1_threw = true;
        }
        p::metal_planar_pack_unregister_range(d_bad_n16.ptr, d_bad_n16.bytes);
        if (!pack_threw || !topk_threw || !top1_threw) {
            std::printf("FAIL edge non-16 Q6_K_N16 throw: pack=%d topk=%d top1=%d\n",
                        int(pack_threw), int(topk_threw), int(top1_threw));
            ++bad;
        }
    }

    // 3. Large head_scale top1 softmax stability (verifies m_ref shift prevents +Inf - Inf = NaN).
    {
        std::vector<float> big_x(size_t(n_in), 0.0f);
        for (int j = 0; j < n_in; ++j) {
            big_x[size_t(j)] = h.deq[size_t(17) * size_t(n_in) + size_t(j)] * 20.0f;
        }
        DevBuf d_bx(big_x.size() * sizeof(float));
        d_bx.upload(big_x.data(), d_bx.bytes);
        DevBuf d_t1_scr(p::draft_head_screen_top1_scratch_bytes(n_rows));
        DevBuf d_t1_id(sizeof(int32_t));
        DevBuf d_t1_val(sizeof(float));
        DevBuf d_t1_prob(sizeof(float));

        for (float scale : {25.0f, 100.0f}) {
            p::draft_head_screen_top1(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_bx.ptr), n_in, n_rows, scale,
                                      nullptr, d_t1_scr.ptr,
                                      static_cast<int32_t*>(d_t1_id.ptr),
                                      static_cast<float*>(d_t1_val.ptr),
                                      static_cast<float*>(d_t1_prob.ptr), s);
            CK(g::stream_synchronize(s));
            int32_t tid_out = -1;
            float val_out = NAN;
            float prob_out = NAN;
            d_t1_id.download(&tid_out, sizeof(tid_out));
            d_t1_val.download(&val_out, sizeof(val_out));
            d_t1_prob.download(&prob_out, sizeof(prob_out));
            if (tid_out < 0 || tid_out >= n_rows || !std::isfinite(val_out) ||
                !std::isfinite(prob_out) || !(prob_out > 0.0f) || prob_out > 1.0f) {
                std::printf("FAIL edge top1 large scale=%.1f: id=%d val=%g prob=%g\n",
                            scale, tid_out, val_out, prob_out);
                ++bad;
            }
        }
    }

    if (bad == 0) std::printf("PASS edge_cases (n_rows=96, n_cands<128, zero-input ties, non-16 N16, top1 large-scale)\n");
    return bad;
}

std::vector<float> make_sliced_queries(const SynthHead& h, int ncols,
                                       int32_t tier0_head, int32_t tier1_head, int32_t tail_start,
                                       uint32_t seed) {
    const int n_rows = h.src_rows;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> row_dist(0, n_rows - 1);
    std::normal_distribution<float> noise(0.0f, 0.02f);

    std::vector<float> x(size_t(ncols) * size_t(h.n_in), 0.0f);
    for (int c = 0; c < ncols; ++c) {
        float* xc = x.data() + size_t(c) * size_t(h.n_in);
        for (int i = 0; i < h.n_in; ++i) xc[i] = noise(rng);
        auto add_peak = [&](int row, float amp) {
            const float* w = h.deq.data() + size_t(row) * size_t(h.n_in);
            for (int i = 0; i < h.n_in; ++i) xc[i] += amp * w[i];
        };
        // Band A: Tier 0 head [0, tier0_head)
        add_peak((17 + c * 31) % tier0_head, 2.6f);
        add_peak(tier0_head - 1 - (c % 16), 2.1f);
        add_peak((512 + c * 7) % tier0_head, 1.7f);
        // Band B: Tier 1 Han gap [tier0_head, tier1_head) — excluded in Tier 0, included in Tier 1 & Full
        add_peak(tier0_head + (c % 64), 5.0f);
        add_peak(tier1_head - 1 - (c % 16), 4.6f);
        // Band C: Middle skipped gap [tier1_head, tail_start) — excluded in Tier 0 & Tier 1, top-2 in Full
        add_peak(tier1_head + (c % 64), 7.5f);
        add_peak(tail_start - 1 - (c % 16), 7.0f);
        // Band D: Tail special-token band [tail_start, n_rows) — included in ALL tiers with exact full-vocab IDs
        const int tail_len = n_rows - tail_start;
        add_peak(tail_start + (c % std::min(64, tail_len)), 3.2f);
        add_peak(tail_start + std::min(256, tail_len - 1) - (c % 16), 2.4f);
        add_peak(n_rows - 1 - (c % std::min(16, tail_len)), 1.9f);
        // Background Zipfian spikes across the vocabulary
        for (int j = 0; j < 12; ++j) {
            add_peak(row_dist(rng), 0.9f / std::pow(static_cast<float>(j + 1), 0.35f));
        }
    }
    return x;
}

RefTopK compute_ref_topk_sliced(const SynthHead& h, const std::vector<float>& x, int ncols, int k,
                                float head_scale, int32_t head_rows, int32_t tail_start) {
    const int n_rows = h.src_rows;
    const bool sliced = (head_rows > 0 && tail_start > head_rows && tail_start < n_rows);
    RefTopK out;
    out.val.assign(size_t(ncols) * size_t(k), -INFINITY);
    out.tok.assign(size_t(ncols) * size_t(k), -1);
    out.all.resize(size_t(ncols) * size_t(n_rows));

    for (int c = 0; c < ncols; ++c) {
        const float* xc = x.data() + size_t(c) * size_t(h.n_in);
        std::vector<std::pair<double, int>> pairs;
        pairs.reserve(static_cast<size_t>(n_rows));
        for (int r = 0; r < n_rows; ++r) {
            const float* w = h.deq.data() + size_t(r) * size_t(h.n_in);
            double acc = 0.0;
            for (int i = 0; i < h.n_in; ++i) acc += double(w[i]) * double(xc[i]);
            const double v = acc * double(head_scale);
            out.all[size_t(c) * size_t(n_rows) + size_t(r)] = v;
            if (!sliced || r < head_rows || r >= tail_start) {
                pairs.emplace_back(v, r);
            }
        }
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const int lim = std::min<int>(k, static_cast<int>(pairs.size()));
        for (int j = 0; j < lim; ++j) {
            out.val[size_t(c) * size_t(k) + size_t(j)] = static_cast<float>(pairs[size_t(j)].first);
            out.tok[size_t(c) * size_t(k) + size_t(j)] = pairs[size_t(j)].second;
        }
    }
    return out;
}

int test_draft_head_screen_topk_sliced_parity(g::Stream s) {
    int bad = 0;
    // Verify 64-row TG alignment of Qwen4 screen slice specs.
    {
        const auto s0 = md::df2_screen_slice_spec(md::kTierEnCode);
        const auto s1 = md::df2_screen_slice_spec(md::kTierEnZh);
        const auto s2 = md::df2_screen_slice_spec(md::kTierFull);
        if (s0.n0 != 95744 || s0.v_tail != 247744 || s0.n1 != 576 ||
            s1.n0 != 148480 || s1.v_tail != 247744 || s1.n1 != 576 ||
            s2.n0 != 248320 || s2.n1 != 0) {
            std::printf("FAIL sliced_parity: unexpected df2_screen_slice_spec constants\n");
            ++bad;
        }
    }

    const int n_in = 512;
    const int n_rows = 5120;         // 80 * 64 TGs
    const int32_t tier0_head = 2048; // 32 * 64 TGs -> active_tgs = 40, n_cands = 160 >= 128
    const int32_t tier1_head = 3072; // 48 * 64 TGs -> active_tgs = 56, n_cands = 224 >= 128
    const int32_t tail_start = 4608; // 72 * 64 TGs -> tail = 512 = 8 * 64 rows
    const int k = 16;
    const float head_scale = 0.75f;
    const std::vector<int> ncols_list = {1, 4, 8, 12, 20};  // covers m8 (<=8), m16 (9..16), and multi-chunk (>16)
    const int max_cols = 20;

    const SynthHead h = make_synth_q6k_head(n_in, n_rows, 5501u);

    for (p::PlanarPackFormat fmt : {p::PlanarPackFormat::None, p::PlanarPackFormat::Q6_K_N8}) {
        const int bad0 = bad;
        DevBuf d_head(h.raw_q6k.size());
        d_head.upload(h.raw_q6k.data(), h.raw_q6k.size());
        if (fmt == p::PlanarPackFormat::Q6_K_N8) {
            p::repack_q6_k_to_n8_inplace_gpu(d_head.ptr, n_in, n_rows, s);
            CK(g::stream_synchronize(s));
            p::metal_planar_pack_register(d_head.ptr, d_head.bytes, p::PlanarPackFormat::Q6_K_N8, n_in, n_rows);
            d_head.registered = true;
        }

        DevBuf d_screen(p::draft_head_screen_bytes(n_in, n_rows));
        p::draft_head_screen_pack(d_head.ptr, kTypeQ6K, n_in, n_rows, nullptr, n_rows, d_screen.ptr, s);
        CK(g::stream_synchronize(s));

        DevBuf d_scratch(p::draft_head_screen_topk_scratch_bytes(n_rows, max_cols));
        DevBuf d_x(size_t(max_cols) * size_t(n_in) * sizeof(float));
        DevBuf d_val(size_t(max_cols) * size_t(k) * sizeof(float));
        DevBuf d_tok(size_t(max_cols) * size_t(k) * sizeof(int32_t));

        struct SliceTierCase {
            const char* name;
            int32_t head_rows;
            int32_t tail_start;
        };
        const SliceTierCase tier_cases[] = {
            {"tier0", tier0_head, tail_start},
            {"tier1", tier1_head, tail_start},
            {"full",  0,          0},
        };

        // 1. Exact sliced parity across ncols={1, 4, 8, 12, 20} (m8 + m16 + multi-chunk) for Tier 0, Tier 1, and Full.
        int total_hits = 0;
        int total_den = 0;
        double worst_err = 0.0;
        for (int ncols : ncols_list) {
            const auto x_host = make_sliced_queries(h, ncols, tier0_head, tier1_head, tail_start,
                                                    6100u + uint32_t(ncols * 19));
            d_x.upload(x_host.data(), x_host.size() * sizeof(float));

            for (const auto& tc : tier_cases) {
                const RefTopK ref = compute_ref_topk_sliced(h, x_host, ncols, k, head_scale,
                                                            tc.head_rows, tc.tail_start);
                CK(g::memset_async(d_val.ptr, 0, size_t(ncols) * size_t(k) * sizeof(float), s));
                CK(g::memset_async(d_tok.ptr, 0xFF, size_t(ncols) * size_t(k) * sizeof(int32_t), s));
                p::draft_head_screen_topk_sliced(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                                 static_cast<const float*>(d_x.ptr), n_in, n_rows, ncols, k,
                                                 head_scale, nullptr, d_scratch.ptr,
                                                 static_cast<float*>(d_val.ptr),
                                                 static_cast<int32_t*>(d_tok.ptr), s,
                                                 tc.head_rows, tc.tail_start);
                CK(g::stream_synchronize(s));

                std::vector<float> gv(size_t(ncols) * size_t(k));
                std::vector<int32_t> gt(size_t(ncols) * size_t(k));
                d_val.download(gv.data(), gv.size() * sizeof(float));
                d_tok.download(gt.data(), gt.size() * sizeof(int32_t));

                const bool sliced = (tc.head_rows > 0);
                for (int c = 0; c < ncols; ++c) {
                    bool saw_head = false;
                    bool saw_tail = false;
                    bool saw_mid_gap = false;
                    for (int j = 0; j < k; ++j) {
                        const size_t idx = size_t(c) * size_t(k) + size_t(j);
                        const float v = gv[idx];
                        const int32_t t = gt[idx];
                        if (!std::isfinite(v) || t < 0 || t >= n_rows) {
                            std::printf("FAIL sliced %s %s nc=%d c=%d j=%d: bad val=%g tok=%d\n",
                                        fmt_name(fmt), tc.name, ncols, c, j, v, t);
                            ++bad;
                            continue;
                        }
                        if (j > 0 && v > gv[idx - 1]) {
                            std::printf("FAIL sliced %s %s nc=%d c=%d j=%d: not descending (%g > %g)\n",
                                        fmt_name(fmt), tc.name, ncols, c, j, v, gv[idx - 1]);
                            ++bad;
                        }
                        if (sliced) {
                            if (t >= tc.head_rows && t < tc.tail_start) {
                                std::printf("FAIL sliced %s %s nc=%d c=%d j=%d: leaked skipped-gap tok=%d in [%d,%d)\n",
                                            fmt_name(fmt), tc.name, ncols, c, j, t, tc.head_rows, tc.tail_start);
                                ++bad;
                            }
                            if (t < tc.head_rows) saw_head = true;
                            if (t >= tc.tail_start) saw_tail = true;
                        } else {
                            if (t >= tier1_head && t < tail_start) saw_mid_gap = true;
                        }
                        const double rv = ref.all[size_t(c) * size_t(n_rows) + size_t(t)];
                        const double err = std::fabs(double(v) - rv);
                        worst_err = std::max(worst_err, err);
                        if (err >= 1e-4) {
                            std::printf("FAIL sliced %s %s nc=%d c=%d j=%d: rescore err=%.3e (got=%g ref=%g)\n",
                                        fmt_name(fmt), tc.name, ncols, c, j, err, v, rv);
                            ++bad;
                        }
                    }
                    if (sliced && (!saw_head || !saw_tail)) {
                        std::printf("FAIL sliced %s %s nc=%d c=%d: missing head/tail peaks (head=%d tail=%d)\n",
                                    fmt_name(fmt), tc.name, ncols, c, int(saw_head), int(saw_tail));
                        ++bad;
                    }
                    if (!sliced && !saw_mid_gap) {
                        std::printf("FAIL sliced %s full nc=%d c=%d: expected mid-gap peaks in full mode\n",
                                    fmt_name(fmt), ncols, c);
                        ++bad;
                    }
                    // Verify top-1 exact match (planted top peak in allowed band) + top-k recall.
                    if (gt[size_t(c) * size_t(k)] != ref.tok[size_t(c) * size_t(k)]) {
                        std::printf("FAIL sliced %s %s nc=%d c=%d: top1 mismatch got=%d ref=%d\n",
                                    fmt_name(fmt), tc.name, ncols, c,
                                    gt[size_t(c) * size_t(k)], ref.tok[size_t(c) * size_t(k)]);
                        ++bad;
                    }
                    for (int j = 0; j < k; ++j) {
                        const int32_t want = ref.tok[size_t(c) * size_t(k) + size_t(j)];
                        bool found = false;
                        for (int m = 0; m < k; ++m) {
                            if (gt[size_t(c) * size_t(k) + size_t(m)] == want) {
                                found = true;
                                break;
                            }
                        }
                        if (found) ++total_hits;
                        ++total_den;
                    }
                }
            }
        }
        const double recall_pct = (total_den > 0) ? (100.0 * double(total_hits) / double(total_den)) : 100.0;
        if (recall_pct < 99.0) {
            std::printf("FAIL sliced %s: recall=%.2f%% < 99.0%%\n", fmt_name(fmt), recall_pct);
            ++bad;
        }

        // 2. Invalid / unaligned slice args MUST fail closed bit-identically to full draft_head_screen_topk.
        for (int ncols : {4, 12}) {
            const auto x_host = make_sliced_queries(h, ncols, tier0_head, tier1_head, tail_start,
                                                    7200u + uint32_t(ncols));
            d_x.upload(x_host.data(), x_host.size() * sizeof(float));

            std::vector<float> full_val(size_t(ncols) * size_t(k));
            std::vector<int32_t> full_tok(size_t(ncols) * size_t(k));
            p::draft_head_screen_topk(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_x.ptr), n_in, n_rows, ncols, k,
                                      head_scale, nullptr, d_scratch.ptr,
                                      static_cast<float*>(d_val.ptr),
                                      static_cast<int32_t*>(d_tok.ptr), s);
            CK(g::stream_synchronize(s));
            d_val.download(full_val.data(), full_val.size() * sizeof(float));
            d_tok.download(full_tok.data(), full_tok.size() * sizeof(int32_t));

            const std::pair<int32_t, int32_t> bad_slices[] = {
                {tier0_head + 32, tail_start},     // unaligned head_rows
                {tier0_head,      tail_start + 32},// unaligned tail_start
                {tail_start,      tier0_head},     // head > tail
                {tier0_head,      tier0_head},     // head == tail
                {tier0_head,      n_rows},         // tail >= n_rows
                {64,              n_rows - 64},    // active_tgs*4 = 8 < kScreenTopCand (128)
                {-64,             tail_start},     // negative head_rows
            };
            for (const auto& bs : bad_slices) {
                CK(g::memset_async(d_val.ptr, 0, size_t(ncols) * size_t(k) * sizeof(float), s));
                CK(g::memset_async(d_tok.ptr, 0xFF, size_t(ncols) * size_t(k) * sizeof(int32_t), s));
                p::draft_head_screen_topk_sliced(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                                 static_cast<const float*>(d_x.ptr), n_in, n_rows, ncols, k,
                                                 head_scale, nullptr, d_scratch.ptr,
                                                 static_cast<float*>(d_val.ptr),
                                                 static_cast<int32_t*>(d_tok.ptr), s,
                                                 bs.first, bs.second);
                CK(g::stream_synchronize(s));
                std::vector<float> gv(full_val.size());
                std::vector<int32_t> gt(full_tok.size());
                d_val.download(gv.data(), gv.size() * sizeof(float));
                d_tok.download(gt.data(), gt.size() * sizeof(int32_t));
                if (std::memcmp(gv.data(), full_val.data(), full_val.size() * sizeof(float)) != 0 ||
                    std::memcmp(gt.data(), full_tok.data(), full_tok.size() * sizeof(int32_t)) != 0) {
                    std::printf("FAIL sliced %s fail-closed nc=%d (%d, %d) did not match full bit-exactly\n",
                                fmt_name(fmt), ncols, bs.first, bs.second);
                    ++bad;
                }
            }
        }

        // Non-null vocab_dev MUST fail closed to full mode.
        {
            const int sub_rows = 4096;
            std::vector<int32_t> vsub(static_cast<size_t>(n_rows));
            std::iota(vsub.begin(), vsub.end(), 0);
            std::mt19937 vrng(8821u);
            std::shuffle(vsub.begin(), vsub.end(), vrng);
            vsub.resize(size_t(sub_rows));
            DevBuf d_vocab(vsub.size() * sizeof(int32_t));
            d_vocab.upload(vsub.data(), d_vocab.bytes);
            DevBuf d_vscr(p::draft_head_screen_bytes(n_in, sub_rows));
            p::draft_head_screen_pack(d_head.ptr, kTypeQ6K, n_in, n_rows,
                                      static_cast<const int32_t*>(d_vocab.ptr), sub_rows, d_vscr.ptr, s);
            CK(g::stream_synchronize(s));

            const int ncols = 4;
            const auto x_host = make_sliced_queries(h, ncols, tier0_head, tier1_head, tail_start, 8822u);
            d_x.upload(x_host.data(), x_host.size() * sizeof(float));

            std::vector<float> full_val(size_t(ncols) * size_t(k));
            std::vector<int32_t> full_tok(size_t(ncols) * size_t(k));
            p::draft_head_screen_topk(d_vscr.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                      static_cast<const float*>(d_x.ptr), n_in, sub_rows, ncols, k,
                                      head_scale, static_cast<const int32_t*>(d_vocab.ptr), d_scratch.ptr,
                                      static_cast<float*>(d_val.ptr), static_cast<int32_t*>(d_tok.ptr), s);
            CK(g::stream_synchronize(s));
            d_val.download(full_val.data(), full_val.size() * sizeof(float));
            d_tok.download(full_tok.data(), full_tok.size() * sizeof(int32_t));

            CK(g::memset_async(d_val.ptr, 0, full_val.size() * sizeof(float), s));
            CK(g::memset_async(d_tok.ptr, 0xFF, full_tok.size() * sizeof(int32_t), s));
            p::draft_head_screen_topk_sliced(d_vscr.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                             static_cast<const float*>(d_x.ptr), n_in, sub_rows, ncols, k,
                                             head_scale, static_cast<const int32_t*>(d_vocab.ptr), d_scratch.ptr,
                                             static_cast<float*>(d_val.ptr), static_cast<int32_t*>(d_tok.ptr), s,
                                             2048, 3584);
            CK(g::stream_synchronize(s));
            std::vector<float> gv(full_val.size());
            std::vector<int32_t> gt(full_tok.size());
            d_val.download(gv.data(), gv.size() * sizeof(float));
            d_tok.download(gt.data(), gt.size() * sizeof(int32_t));
            if (std::memcmp(gv.data(), full_val.data(), full_val.size() * sizeof(float)) != 0 ||
                std::memcmp(gt.data(), full_tok.data(), full_tok.size() * sizeof(int32_t)) != 0) {
                std::printf("FAIL sliced %s vocab_dev fail-closed mismatch\n", fmt_name(fmt));
                ++bad;
            }
        }

        // 3. 3x Metal ICB graph capture/replay parity across Tier 0 -> Tier 1 -> Full transitions (m8, m16, multi-chunk).
        for (int ncols : {7, 12, 20}) {
            const auto x_host = make_sliced_queries(h, ncols, tier0_head, tier1_head, tail_start,
                                                    9100u + uint32_t(ncols));
            d_x.upload(x_host.data(), x_host.size() * sizeof(float));

            std::vector<float> eager_val[3];
            std::vector<int32_t> eager_tok[3];
            g::Graph grs[3]{};
            g::GraphExec exs[3]{};

            for (int ti = 0; ti < 3; ++ti) {
                const auto& tc = tier_cases[ti];
                eager_val[ti].resize(size_t(ncols) * size_t(k));
                eager_tok[ti].resize(size_t(ncols) * size_t(k));
                p::draft_head_screen_topk_sliced(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                                 static_cast<const float*>(d_x.ptr), n_in, n_rows, ncols, k,
                                                 head_scale, nullptr, d_scratch.ptr,
                                                 static_cast<float*>(d_val.ptr),
                                                 static_cast<int32_t*>(d_tok.ptr), s,
                                                 tc.head_rows, tc.tail_start);
                CK(g::stream_synchronize(s));
                d_val.download(eager_val[ti].data(), eager_val[ti].size() * sizeof(float));
                d_tok.download(eager_tok[ti].data(), eager_tok[ti].size() * sizeof(int32_t));

                CK(g::begin_capture(s));
                p::draft_head_screen_topk_sliced(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                                 static_cast<const float*>(d_x.ptr), n_in, n_rows, ncols, k,
                                                 head_scale, nullptr, d_scratch.ptr,
                                                 static_cast<float*>(d_val.ptr),
                                                 static_cast<int32_t*>(d_tok.ptr), s,
                                                 tc.head_rows, tc.tail_start);
                CK(g::end_capture(s, &grs[ti]));
                CK(g::graph_instantiate(&exs[ti], grs[ti]));
            }

            // Transition sequence: Tier 0 (3x) -> Tier 1 (3x) -> Full (3x) -> Tier 0 (1x)
            const int seq_tiers[4] = {0, 1, 2, 0};
            const int seq_reps[4] = {3, 3, 3, 1};
            for (int step = 0; step < 4; ++step) {
                const int ti = seq_tiers[step];
                for (int rep = 0; rep < seq_reps[step]; ++rep) {
                    CK(g::memset_async(d_val.ptr, 0, eager_val[ti].size() * sizeof(float), s));
                    CK(g::memset_async(d_tok.ptr, 0xFF, eager_tok[ti].size() * sizeof(int32_t), s));
                    CK(g::graph_launch(exs[ti], s));
                    CK(g::stream_synchronize(s));
                    std::vector<float> rv(eager_val[ti].size());
                    std::vector<int32_t> rt(eager_tok[ti].size());
                    d_val.download(rv.data(), rv.size() * sizeof(float));
                    d_tok.download(rt.data(), rt.size() * sizeof(int32_t));
                    if (std::memcmp(rv.data(), eager_val[ti].data(), rv.size() * sizeof(float)) != 0 ||
                        std::memcmp(rt.data(), eager_tok[ti].data(), rt.size() * sizeof(int32_t)) != 0) {
                        std::printf("FAIL sliced %s ICB transition step=%d tier=%s nc=%d rep=%d mismatch\n",
                                    fmt_name(fmt), step, tier_cases[ti].name, ncols, rep);
                        ++bad;
                    }
                }
            }

            for (int ti = 0; ti < 3; ++ti) {
                g::graph_exec_destroy(exs[ti]);
                g::graph_destroy(grs[ti]);
            }
        }

        if (bad == bad0) {
            std::printf("PASS sliced_parity %s ni=%d rows=%d: recall=%.2f%% (%d/%d) max_rescore_err=%.2e "
                        "[m8+m16+chunk20, fail-closed, 3x ICB T0->T1->Full]\n",
                        fmt_name(fmt), n_in, n_rows, recall_pct, total_hits, total_den, worst_err);
        }
    }

    // 4. Non-64-multiple n_rows (5136 = 80*64 + 16; tail [4608, 5136) ends in a partial 16-row TG at mapped_tg=80)
    //    verifying tail-TG bounds handling across m8 (ncols=7) and multi-chunk >16 (ncols=20).
    {
        const int bad0 = bad;
        const int n_rows_odd = 5136;
        const SynthHead h_odd = make_synth_q6k_head(n_in, n_rows_odd, 9501u);
        DevBuf d_head(h_odd.raw_q6k.size());
        d_head.upload(h_odd.raw_q6k.data(), h_odd.raw_q6k.size());
        p::repack_q6_k_to_n8_inplace_gpu(d_head.ptr, n_in, n_rows_odd, s);
        CK(g::stream_synchronize(s));
        p::metal_planar_pack_register(d_head.ptr, d_head.bytes, p::PlanarPackFormat::Q6_K_N8, n_in, n_rows_odd);
        d_head.registered = true;

        DevBuf d_screen(p::draft_head_screen_bytes(n_in, n_rows_odd));
        p::draft_head_screen_pack(d_head.ptr, kTypeQ6K, n_in, n_rows_odd, nullptr, n_rows_odd, d_screen.ptr, s);
        CK(g::stream_synchronize(s));

        DevBuf d_scratch(p::draft_head_screen_topk_scratch_bytes(n_rows_odd, max_cols));
        DevBuf d_x(size_t(max_cols) * size_t(n_in) * sizeof(float));
        DevBuf d_val(size_t(max_cols) * size_t(k) * sizeof(float));
        DevBuf d_tok(size_t(max_cols) * size_t(k) * sizeof(int32_t));

        struct OddTierCase {
            const char* name;
            int32_t head_rows;
            int32_t tail_start;
        };
        const OddTierCase odd_tiers[] = {
            {"tier0", tier0_head, tail_start},
            {"tier1", tier1_head, tail_start},
            {"full",  0,          0},
        };

        for (int ncols : {7, 20}) {
            auto x_host = make_sliced_queries(h_odd, ncols, tier0_head, tier1_head, tail_start,
                                              9600u + uint32_t(ncols));
            // Plant a strong peak inside the partial final 16-row TG [5120, 5136) for every column.
            for (int c = 0; c < ncols; ++c) {
                const int partial_row = 5120 + (c % 16);
                const float* w = h_odd.deq.data() + size_t(partial_row) * size_t(n_in);
                float* xc = x_host.data() + size_t(c) * size_t(n_in);
                for (int i = 0; i < n_in; ++i) xc[i] += 3.8f * w[i];
            }
            d_x.upload(x_host.data(), x_host.size() * sizeof(float));

            for (const auto& tc : odd_tiers) {
                const RefTopK ref = compute_ref_topk_sliced(h_odd, x_host, ncols, k, head_scale,
                                                            tc.head_rows, tc.tail_start);
                CK(g::memset_async(d_val.ptr, 0, size_t(ncols) * size_t(k) * sizeof(float), s));
                CK(g::memset_async(d_tok.ptr, 0xFF, size_t(ncols) * size_t(k) * sizeof(int32_t), s));
                p::draft_head_screen_topk_sliced(d_screen.ptr, d_head.ptr, kTypeQ6K, nullptr,
                                                 static_cast<const float*>(d_x.ptr), n_in, n_rows_odd, ncols, k,
                                                 head_scale, nullptr, d_scratch.ptr,
                                                 static_cast<float*>(d_val.ptr),
                                                 static_cast<int32_t*>(d_tok.ptr), s,
                                                 tc.head_rows, tc.tail_start);
                CK(g::stream_synchronize(s));

                std::vector<float> gv(size_t(ncols) * size_t(k));
                std::vector<int32_t> gt(size_t(ncols) * size_t(k));
                d_val.download(gv.data(), gv.size() * sizeof(float));
                d_tok.download(gt.data(), gt.size() * sizeof(int32_t));

                const bool sliced = (tc.head_rows > 0);
                for (int c = 0; c < ncols; ++c) {
                    const int partial_row = 5120 + (c % 16);
                    bool saw_partial_tg_row = false;
                    for (int j = 0; j < k; ++j) {
                        const size_t idx = size_t(c) * size_t(k) + size_t(j);
                        const float v = gv[idx];
                        const int32_t t = gt[idx];
                        if (!std::isfinite(v) || t < 0 || t >= n_rows_odd) {
                            std::printf("FAIL sliced_odd %s nc=%d c=%d j=%d: bad val=%g tok=%d (n_rows=%d)\n",
                                        tc.name, ncols, c, j, v, t, n_rows_odd);
                            ++bad;
                            continue;
                        }
                        if (sliced && t >= tc.head_rows && t < tc.tail_start) {
                            std::printf("FAIL sliced_odd %s nc=%d c=%d j=%d: leaked skipped-gap tok=%d\n",
                                        tc.name, ncols, c, j, t);
                            ++bad;
                        }
                        if (t == partial_row) saw_partial_tg_row = true;
                        const double rv = ref.all[size_t(c) * size_t(n_rows_odd) + size_t(t)];
                        if (std::fabs(double(v) - rv) >= 1e-4) {
                            std::printf("FAIL sliced_odd %s nc=%d c=%d j=%d: rescore mismatch got=%g ref=%g\n",
                                        tc.name, ncols, c, j, v, rv);
                            ++bad;
                        }
                    }
                    if (!saw_partial_tg_row) {
                        std::printf("FAIL sliced_odd %s nc=%d c=%d: missed planted partial-TG tail row %d\n",
                                    tc.name, ncols, c, partial_row);
                        ++bad;
                    }
                    if (gt[size_t(c) * size_t(k)] != ref.tok[size_t(c) * size_t(k)]) {
                        std::printf("FAIL sliced_odd %s nc=%d c=%d: top1 mismatch got=%d ref=%d\n",
                                    tc.name, ncols, c,
                                    gt[size_t(c) * size_t(k)], ref.tok[size_t(c) * size_t(k)]);
                        ++bad;
                    }
                }
            }
        }
        if (bad == bad0) {
            std::printf("PASS sliced_parity_non64 Q6_K_N8 ni=%d rows=%d tail=%d..%d [partial final TG, nc=7+20]\n",
                        n_in, n_rows_odd, tail_start, n_rows_odd);
        }
    }

    return bad;
}

}  // namespace

int main() {
    g::metal::set_optimize(true);
    struct OptReset {
        ~OptReset() { g::metal::set_optimize(false); }
    } opt_reset;

    int bad = 0;
    bad += test_policy_gating();

    if (!md::hw_topo().is_apple10 || md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 Apple10 DraftHeadScreen GPU parity requires Apple10 + Metal4Mpp "
                    "(device=%s, is_apple10=%d, mm_backend=%s)\n",
                    md::hw_topo().device_name.c_str(), int(md::hw_topo().is_apple10), md::mm_backend_name());
        return bad == 0 ? 0 : 1;
    }

    std::string cerr;
    if (!md::verify_draft_head_screen_pipelines_compile(&cerr)) {
        std::printf("FAIL compile_all_pipelines: %s\n", cerr.c_str());
        return 1;
    }
    std::printf("PASS compile_all_pipelines (13/13 Metal 4 draft_head_screen pipelines)\n");

    g::Stream s = nullptr;
    CK(g::stream_create(&s));

    // Curated vocab subset (2048 unique rows out of 4112, shuffled)
    std::vector<int32_t> vocab_sub(4112);
    std::iota(vocab_sub.begin(), vocab_sub.end(), 0);
    std::mt19937 vrng(9911u);
    std::shuffle(vocab_sub.begin(), vocab_sub.end(), vrng);
    vocab_sub.resize(2048);

    // 1. Raw Q6_K: n_in=256 and n_in=2048, non-64-multiple (4112) & 4096, ncols=1,4,7,8,12,20, k=1,16,32, scale=0.5 & 1.0, vocab_dev, ICB
    bad += run_format_case(s, p::PlanarPackFormat::None, 256, 4112, {}, {1, 4, 7, 8, 12, 20}, {1, 16, 32},
                           1.0f, /*top1=*/true, /*icb=*/true, 1001u);
    bad += run_format_case(s, p::PlanarPackFormat::None, 2048, 4096, {}, {1, 7, 12, 20}, {1, 16, 32},
                           0.5f, /*top1=*/true, /*icb=*/true, 1002u);
    bad += run_format_case(s, p::PlanarPackFormat::None, 2048, 4112, vocab_sub, {7, 20}, {16},
                           0.5f, /*top1=*/true, /*icb=*/false, 1003u);

    // 2. Planar Q6_K_N8 (including non-8-multiple tail 4103 + non-64-multiple 4112 + vocab_dev + ICB)
    bad += run_format_case(s, p::PlanarPackFormat::Q6_K_N8, 256, 4103, {}, {1, 7, 12, 20}, {1, 16, 32},
                           1.0f, /*top1=*/true, /*icb=*/true, 2001u);
    bad += run_format_case(s, p::PlanarPackFormat::Q6_K_N8, 2048, 4112, {}, {4, 7, 8, 12, 20}, {1, 16},
                           0.5f, /*top1=*/true, /*icb=*/true, 2002u);
    bad += run_format_case(s, p::PlanarPackFormat::Q6_K_N8, 2048, 4112, vocab_sub, {7, 12}, {16, 32},
                           0.5f, /*top1=*/true, /*icb=*/false, 2003u);

    // 3. Planar Q6_K_N16 (n_rows % 16 == 0: 4112 non-64-multiple & 4096 + vocab_dev + ICB)
    bad += run_format_case(s, p::PlanarPackFormat::Q6_K_N16, 256, 4112, {}, {1, 4, 7, 8, 12, 20}, {1, 16, 32},
                           1.0f, /*top1=*/true, /*icb=*/true, 3001u);
    bad += run_format_case(s, p::PlanarPackFormat::Q6_K_N16, 2048, 4096, {}, {7, 12, 20}, {1, 16},
                           0.5f, /*top1=*/true, /*icb=*/true, 3002u);
    bad += run_format_case(s, p::PlanarPackFormat::Q6_K_N16, 2048, 4112, vocab_sub, {7, 20}, {16},
                           0.5f, /*top1=*/true, /*icb=*/false, 3003u);

    // 4. Edge cases (n_cands < 128, zero-input deterministic ties + pad)
    bad += test_edge_cases(s);

    // 5. 2-segment sliced draft_head_screen_topk_sliced parity, fail-closed validation, and 3x ICB Tier0->Tier1->Full replay
    bad += test_draft_head_screen_topk_sliced_parity(s);

    CK(g::stream_destroy(s));

    if (bad != 0) {
        std::printf("FAILED poly_draft_head_screen_test (%d failures)\n", bad);
        return 1;
    }
    std::printf("ALL PASS poly_draft_head_screen_test\n");
    return 0;
}
