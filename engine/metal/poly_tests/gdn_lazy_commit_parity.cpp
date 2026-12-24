// metal/poly_tests/gdn_lazy_commit_parity.cpp
// Standalone synthetic Metal parity, validation, policy, and microbenchmark suite for
// opt-in fused lazy GDN commit (`q4_gdn_decode_fused_ro_seqs_lazy`).
//
// Tests:
//   1. Policy gate: default OFF, Apple10 + host_ram_bytes >= 96 GiB gate via hw_topo override.
//   2. 0-ULP bit-exact FP32 3-step chain (segs.n = 4 and segs.n = 16, varying m and keep in 0..4).
//   3. 0-ULP bit-exact path-aware chain (has_path = 1, non-identity paths & n_keep = 8).
//   4. Mixed batch (prev n_keep == 0 alongside linear and path-aware prev n_keep > 0; sentinel check).
//   5. 0-ULP bit-exact STATE_BF16 = true across linear, path-aware, and mixed batches.
//   6. 30-layer uncommitted multi-layer parity (zero sync between layers, FP32 & BF16) guarding inline args.
//   7. Negative validation checks (aliasing prev vs past/state/ro/out/out_xq, duplicate past/state,
//      n_keep > 8, row_off < 0, bad path byte, null active bank, stream_capturing throw).
//   8. Microbenchmark (30L x 16S m=3 keep=2 always; 30L x 64S m=3 keep=2 when host RAM >= 32 GiB).
#include "test_utils.hpp"
#include "hw_topo.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kSDim = 128;

uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

uint64_t pack_path8(const std::vector<int>& path) {
    uint64_t packed = 0;
    for (size_t i = 0; i < path.size() && i < 8; ++i) {
        packed |= uint64_t(uint8_t(path[i])) << (8u * i);
    }
    return packed;
}

size_t q8_bytes(int cols, int rows) {
    return size_t(cols >> 5) * 36ULL * size_t(rows);
}

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<uint8_t> init_state_bytes(std::mt19937& rng, size_t elems, bool state_bf16) {
    const std::vector<float> f = rand_vec(rng, elems, 0.25f);
    if (!state_bf16) {
        std::vector<uint8_t> raw(elems * sizeof(float));
        std::memcpy(raw.data(), f.data(), raw.size());
        return raw;
    }
    std::vector<uint16_t> b(elems);
    for (size_t i = 0; i < elems; ++i) b[i] = f32_to_bf16_rne(f[i]);
    std::vector<uint8_t> raw(elems * sizeof(uint16_t));
    std::memcpy(raw.data(), b.data(), raw.size());
    return raw;
}

void compare_bytes_exact(const void* got, const void* ref, size_t bytes, const char* label, bool as_f32) {
    if (std::memcmp(got, ref, bytes) == 0) return;
    size_t first_bad = 0;
    const auto* gptr = static_cast<const uint8_t*>(got);
    const auto* rptr = static_cast<const uint8_t*>(ref);
    for (size_t i = 0; i < bytes; ++i) {
        if (gptr[i] != rptr[i]) {
            first_bad = i;
            break;
        }
    }
    if (as_f32 && (bytes % 4) == 0) {
        const auto* gf = static_cast<const float*>(got);
        const auto* rf = static_cast<const float*>(ref);
        float max_diff = 0.0f;
        uint32_t max_ulp = 0;
        const size_t n = bytes / 4;
        for (size_t i = 0; i < n; ++i) {
            uint32_t gu = 0, ru = 0;
            std::memcpy(&gu, &gf[i], 4);
            std::memcpy(&ru, &rf[i], 4);
            if (gu != ru) {
                const float d = std::abs(gf[i] - rf[i]);
                if (d > max_diff) max_diff = d;
                const uint32_t ulp = (gu > ru) ? (gu - ru) : (ru - gu);
                if (ulp > max_ulp) max_ulp = ulp;
            }
        }
        std::fprintf(stderr, "FAIL %s: first byte diff at %zu/%zu, max_abs_diff=%e, max_ulp=%u\n",
                     label, first_bad, bytes, max_diff, max_ulp);
    } else {
        std::fprintf(stderr, "FAIL %s: first byte diff at %zu/%zu (got=0x%02x ref=0x%02x)\n",
                     label, first_bad, bytes, gptr[first_bad], rptr[first_bad]);
    }
    throw std::runtime_error(std::string("bit-exact mismatch in ") + label);
}

void compare_buf_exact(const Buffer& got, const Buffer& ref, size_t bytes, const char* label, bool as_f32 = true) {
    const auto g_v = got.read<uint8_t>(bytes);
    const auto r_v = ref.read<uint8_t>(bytes);
    compare_bytes_exact(g_v.data(), r_v.data(), bytes, label, as_f32);
}

void test_policy_gate() {
    struct Guard {
        ~Guard() {
            p::metal_gdn_lazy_commit_set_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const char* env_raw = std::getenv("STRATA_METAL_GDN_LAZY_COMMIT");
    if (!env_raw || !*env_raw) {
        p::metal_gdn_lazy_commit_set_override(-1);
        if (p::metal_gdn_lazy_commit_enabled())
            throw std::runtime_error("policy: expected default OFF when env unset");
    }

    p::metal_gdn_lazy_commit_set_override(0);
    md::MetalHwTopo a10_96g{};
    a10_96g.is_apple10 = true;
    a10_96g.gpu_gen = 17;
    a10_96g.gpu_cores = 40;
    a10_96g.host_ram_bytes = 96ULL << 30;
    md::set_hw_topo_override_for_test(&a10_96g);
    if (p::metal_gdn_lazy_commit_enabled())
        throw std::runtime_error("policy: override=0 must disable even on Apple10 96 GiB");
    if (!p::metal_gdn_lazy_commit_allowed(false))
        throw std::runtime_error("policy: allowed() must be true on Apple10 96 GiB");

    p::metal_gdn_lazy_commit_set_override(1);
    if (!p::metal_gdn_lazy_commit_enabled())
        throw std::runtime_error("policy: override=1 must enable on Apple10 96 GiB");

    md::MetalHwTopo a10_64g = a10_96g;
    a10_64g.host_ram_bytes = 64ULL << 30;
    md::set_hw_topo_override_for_test(&a10_64g);
    if (p::metal_gdn_lazy_commit_allowed(false) || p::metal_gdn_lazy_commit_enabled())
        throw std::runtime_error("policy: Apple10 64 GiB must stay disallowed");

    md::MetalHwTopo a10_below = a10_96g;
    a10_below.host_ram_bytes = (96ULL << 30) - 1ULL;
    md::set_hw_topo_override_for_test(&a10_below);
    if (p::metal_gdn_lazy_commit_allowed(false) || p::metal_gdn_lazy_commit_enabled())
        throw std::runtime_error("policy: Apple10 96 GiB - 1 B must stay disallowed");

    md::MetalHwTopo a9_128g = a10_96g;
    a9_128g.is_apple10 = false;
    a9_128g.gpu_gen = 16;
    a9_128g.host_ram_bytes = 128ULL << 30;
    md::set_hw_topo_override_for_test(&a9_128g);
    if (p::metal_gdn_lazy_commit_allowed(false) || p::metal_gdn_lazy_commit_enabled())
        throw std::runtime_error("policy: non-Apple10 128 GiB must stay disallowed");

    std::printf("PASS Test 1: policy gate (default OFF, Apple10 + >=96 GiB)\n");
}

struct ChainStepSpec {
    std::vector<int> rows;
    std::vector<int> keep;
    std::vector<std::vector<int>> paths;  // empty => linear
    bool use_path = false;
};

void run_chain_case(const char* name, g::Stream s, uint32_t seed, int k_heads, int v_heads,
                    const std::vector<ChainStepSpec>& steps, bool state_bf16) {
    std::mt19937 rng(seed);
    const int n_seqs = int(steps[0].rows.size());
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kSDim;
    const int d_inner = v_heads * kSDim;
    const size_t past_elems = size_t(conv_dim) * 3ULL;
    const size_t st_elems = size_t(v_heads) * size_t(kSDim) * size_t(kSDim);
    const size_t st_bytes = st_elems * (state_bf16 ? 2ULL : 4ULL);
    const float eps = 1e-5f;

    int max_total_rows = 0;
    for (const auto& st : steps) {
        int tot = 0;
        for (int r : st.rows) tot += r;
        max_total_rows = std::max(max_total_rows, tot);
    }

    const std::vector<float> cw = rand_vec(rng, size_t(conv_dim) * 4ULL, 0.25f);
    const std::vector<float> dt = rand_vec(rng, size_t(v_heads), 0.2f);
    const std::vector<float> av = rand_vec(rng, size_t(v_heads), -0.5f);
    const std::vector<float> on = rand_vec(rng, size_t(kSDim), 1.0f);
    Buffer d_cw(cw), d_dt(dt), d_av(av), d_on(on);

    std::vector<float> init_past = rand_vec(rng, size_t(n_seqs) * past_elems, 0.2f);
    const std::vector<uint8_t> init_st = init_state_bytes(rng, size_t(n_seqs) * st_elems, state_bf16);

    Buffer ref_past(init_past), lazy_past(init_past);
    Buffer ref_st(size_t(n_seqs) * st_bytes), lazy_st(size_t(n_seqs) * st_bytes);
    ref_st.put(init_st.data(), init_st.size());
    lazy_st.put(init_st.data(), init_st.size());

    struct RoBank {
        Buffer raw_qkv, qkv, alpha, beta;
        RoBank(int max_rows, int cd, int vh)
            : raw_qkv(size_t(max_rows) * size_t(cd) * 4ULL),
              qkv(size_t(max_rows) * size_t(cd) * 4ULL),
              alpha(size_t(max_rows) * size_t(vh) * 4ULL),
              beta(size_t(max_rows) * size_t(vh) * 4ULL) {}
    };

    RoBank ref_bank[2] = {RoBank(max_total_rows, conv_dim, v_heads), RoBank(max_total_rows, conv_dim, v_heads)};
    RoBank lazy_bank[2] = {RoBank(max_total_rows, conv_dim, v_heads), RoBank(max_total_rows, conv_dim, v_heads)};
    Buffer ref_out(size_t(max_total_rows) * size_t(d_inner) * 4ULL);
    Buffer lazy_out(size_t(max_total_rows) * size_t(d_inner) * 4ULL);
    Buffer ref_xq(q8_bytes(d_inner, max_total_rows));
    Buffer lazy_xq(q8_bytes(d_inner, max_total_rows));

    std::vector<int> prev_first(n_seqs, 0);
    std::vector<int> prev_keep(n_seqs, 0);
    std::vector<uint64_t> prev_path(n_seqs, 0);
    bool prev_has_path = false;
    int prev_bank_idx = -1;

    for (size_t step_i = 0; step_i < steps.size(); ++step_i) {
        const auto& sp = steps[step_i];
        int total_rows = 0;
        std::vector<int> first(n_seqs, 0);
        for (int si = 0; si < n_seqs; ++si) {
            first[si] = total_rows;
            total_rows += sp.rows[si];
        }
        const std::vector<float> qg = rand_vec(rng, size_t(total_rows) * size_t(conv_dim + d_inner), 0.35f);
        const std::vector<float> ba = rand_vec(rng, size_t(total_rows) * size_t(2 * v_heads), 0.35f);
        Buffer d_qg(qg), d_ba(ba);

        const int cur_bank_idx = int(step_i & 1u);
        p::Q4GdnRoSeqs ref_segs{}, lazy_segs{};
        ref_segs.n = lazy_segs.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            ref_segs.first[si] = lazy_segs.first[si] = first[si];
            ref_segs.rows[si] = lazy_segs.rows[si] = sp.rows[si];
            ref_segs.past[si] = ref_past.as<float>() + size_t(si) * past_elems;
            ref_segs.state[si] = reinterpret_cast<float*>(ref_st.as<uint8_t>() + size_t(si) * st_bytes);
            lazy_segs.past[si] = lazy_past.as<float>() + size_t(si) * past_elems;
            lazy_segs.state[si] = reinterpret_cast<float*>(lazy_st.as<uint8_t>() + size_t(si) * st_bytes);
        }

        // Reference: ro(t) (using state already committed at end of t-1)
        p::q4_gdn_decode_fused_ro_seqs(
            d_qg.as(), d_ba.as(), d_cw.as(), ref_segs,
            ref_bank[cur_bank_idx].raw_qkv.as(), ref_bank[cur_bank_idx].qkv.as(),
            ref_bank[cur_bank_idx].alpha.as(), ref_bank[cur_bank_idx].beta.as(),
            d_dt.as(), d_av.as(), d_on.as(), ref_out.as(), ref_xq.ptr,
            kSDim, v_heads, k_heads, total_rows, eps, s, state_bf16);

        // Lazy: step 0 uses baseline ro; step >= 1 fuses previous wave's commit into ro(t).
        if (step_i == 0) {
            p::q4_gdn_decode_fused_ro_seqs(
                d_qg.as(), d_ba.as(), d_cw.as(), lazy_segs,
                lazy_bank[cur_bank_idx].raw_qkv.as(), lazy_bank[cur_bank_idx].qkv.as(),
                lazy_bank[cur_bank_idx].alpha.as(), lazy_bank[cur_bank_idx].beta.as(),
                d_dt.as(), d_av.as(), d_on.as(), lazy_out.as(), lazy_xq.ptr,
                kSDim, v_heads, k_heads, total_rows, eps, s, state_bf16);
        } else {
            const RoBank& pb = lazy_bank[prev_bank_idx];
            p::Q4GdnRoLazyPrevBank prev_bank{};
            prev_bank.raw_qkv = pb.raw_qkv.as();
            prev_bank.qkv = pb.qkv.as();
            prev_bank.alpha = pb.alpha.as();
            prev_bank.beta = pb.beta.as();
            for (int si = 0; si < n_seqs; ++si) {
                prev_bank.row_off[si] = prev_first[si];
                prev_bank.n_keep[si] = uint8_t(prev_keep[si]);
                if (prev_has_path && prev_keep[si] > 0) {
                    prev_bank.has_path_mask |= (1ULL << uint64_t(si));
                    prev_bank.path_packed[si] = prev_path[si];
                }
            }
            p::q4_gdn_decode_fused_ro_seqs_lazy(
                d_qg.as(), d_ba.as(), d_cw.as(), lazy_segs, prev_bank,
                lazy_bank[cur_bank_idx].raw_qkv.as(), lazy_bank[cur_bank_idx].qkv.as(),
                lazy_bank[cur_bank_idx].alpha.as(), lazy_bank[cur_bank_idx].beta.as(),
                d_dt.as(), d_av.as(), d_on.as(), lazy_out.as(), lazy_xq.ptr,
                kSDim, v_heads, k_heads, total_rows, eps, s, state_bf16);
        }

        ck(g::stream_synchronize(s));
        const std::string pfx = std::string(name) + " step" + std::to_string(step_i);
        compare_buf_exact(lazy_out, ref_out, size_t(total_rows) * size_t(d_inner) * 4ULL, (pfx + ".out").c_str());
        compare_buf_exact(lazy_xq, ref_xq, q8_bytes(d_inner, total_rows), (pfx + ".xq").c_str(), false);
        compare_buf_exact(lazy_bank[cur_bank_idx].raw_qkv, ref_bank[cur_bank_idx].raw_qkv,
                          size_t(total_rows) * size_t(conv_dim) * 4ULL, (pfx + ".ro_raw_qkv").c_str());
        compare_buf_exact(lazy_bank[cur_bank_idx].qkv, ref_bank[cur_bank_idx].qkv,
                          size_t(total_rows) * size_t(conv_dim) * 4ULL, (pfx + ".ro_qkv").c_str());
        compare_buf_exact(lazy_bank[cur_bank_idx].alpha, ref_bank[cur_bank_idx].alpha,
                          size_t(total_rows) * size_t(v_heads) * 4ULL, (pfx + ".ro_alpha").c_str());
        compare_buf_exact(lazy_bank[cur_bank_idx].beta, ref_bank[cur_bank_idx].beta,
                          size_t(total_rows) * size_t(v_heads) * 4ULL, (pfx + ".ro_beta").c_str());

        const auto commit_bank = [&](const RoBank& rb, Buffer& past, Buffer& st) {
            if (sp.use_path) {
                std::vector<p::Q4GdnRoCommitPathItem> items(n_seqs);
                for (int si = 0; si < n_seqs; ++si) {
                    items[si] = p::Q4GdnRoCommitPathItem{
                        past.as<float>() + size_t(si) * past_elems,
                        reinterpret_cast<float*>(st.as<uint8_t>() + size_t(si) * st_bytes),
                        rb.raw_qkv.as() + size_t(first[si]) * size_t(conv_dim),
                        rb.qkv.as() + size_t(first[si]) * size_t(conv_dim),
                        rb.alpha.as() + size_t(first[si]) * size_t(v_heads),
                        rb.beta.as() + size_t(first[si]) * size_t(v_heads),
                        sp.keep[si] > 0 ? pack_path8(sp.paths[si]) : 0ULL,
                        sp.keep[si],
                        0,
                    };
                }
                p::q4_gdn_commit_all_layers_seqs_path(items.data(), n_seqs, kSDim, v_heads, k_heads, s, state_bf16);
            } else {
                std::vector<p::Q4GdnRoCommitItem> items(n_seqs);
                for (int si = 0; si < n_seqs; ++si) {
                    items[si] = p::Q4GdnRoCommitItem{
                        past.as<float>() + size_t(si) * past_elems,
                        reinterpret_cast<float*>(st.as<uint8_t>() + size_t(si) * st_bytes),
                        rb.raw_qkv.as() + size_t(first[si]) * size_t(conv_dim),
                        rb.qkv.as() + size_t(first[si]) * size_t(conv_dim),
                        rb.alpha.as() + size_t(first[si]) * size_t(v_heads),
                        rb.beta.as() + size_t(first[si]) * size_t(v_heads),
                        sp.keep[si],
                        0,
                    };
                }
                p::q4_gdn_commit_all_layers_seqs(items.data(), n_seqs, kSDim, v_heads, k_heads, s, state_bf16);
            }
        };

        commit_bank(ref_bank[cur_bank_idx], ref_past, ref_st);
        if (step_i + 1 == steps.size()) {
            commit_bank(lazy_bank[cur_bank_idx], lazy_past, lazy_st);
        }
        ck(g::stream_synchronize(s));

        prev_first = first;
        prev_keep = sp.keep;
        prev_has_path = sp.use_path;
        prev_path.assign(n_seqs, 0);
        if (sp.use_path) {
            for (int si = 0; si < n_seqs; ++si) {
                if (sp.keep[si] > 0) prev_path[si] = pack_path8(sp.paths[si]);
            }
        }
        prev_bank_idx = cur_bank_idx;
    }

    compare_buf_exact(lazy_past, ref_past, size_t(n_seqs) * past_elems * 4ULL,
                      (std::string(name) + ".final_past").c_str());
    compare_buf_exact(lazy_st, ref_st, size_t(n_seqs) * st_bytes,
                      (std::string(name) + ".final_state").c_str(), !state_bf16);
    std::printf("PASS %s: 0-ULP (0.0e+00) across %zu steps\n", name, steps.size());
}

void test_mixed_batch(g::Stream s, uint32_t seed, bool state_bf16) {
    std::mt19937 rng(seed);
    constexpr int n_seqs = 6;
    constexpr int k_heads = 4;
    constexpr int v_heads = 8;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kSDim;
    const int d_inner = v_heads * kSDim;
    const size_t past_elems = size_t(conv_dim) * 3ULL;
    const size_t st_elems = size_t(v_heads) * size_t(kSDim) * size_t(kSDim);
    const size_t st_bytes = st_elems * (state_bf16 ? 2ULL : 4ULL);
    const float eps = 1e-5f;

    const std::vector<int> prev_rows = {4, 4, 5, 5, 3, 8};
    const std::vector<int> prev_keep = {0, 2, 0, 3, 0, 8};
    const std::vector<int> prev_has_path = {0, 0, 0, 1, 0, 1};
    const std::vector<std::vector<int>> prev_paths = {
        {}, {}, {}, {0, 2, 4}, {}, {0, 1, 2, 3, 4, 5, 6, 7},
    };
    const std::vector<int> cur_rows = {2, 3, 1, 4, 2, 3};

    int prev_total = 0, cur_total = 0;
    std::vector<int> prev_first(n_seqs), cur_first(n_seqs);
    for (int si = 0; si < n_seqs; ++si) {
        prev_first[si] = prev_total;
        prev_total += prev_rows[si];
        cur_first[si] = cur_total;
        cur_total += cur_rows[si];
    }

    const std::vector<float> cw = rand_vec(rng, size_t(conv_dim) * 4ULL, 0.25f);
    const std::vector<float> dt = rand_vec(rng, size_t(v_heads), 0.2f);
    const std::vector<float> av = rand_vec(rng, size_t(v_heads), -0.5f);
    const std::vector<float> on = rand_vec(rng, size_t(kSDim), 1.0f);
    const std::vector<float> prev_raw = rand_vec(rng, size_t(prev_total) * size_t(conv_dim), 0.3f);
    const std::vector<float> prev_qkv = rand_vec(rng, size_t(prev_total) * size_t(conv_dim), 0.3f);
    const std::vector<float> prev_alpha = rand_vec(rng, size_t(prev_total) * size_t(v_heads), 0.4f);
    const std::vector<float> prev_beta = rand_vec(rng, size_t(prev_total) * size_t(v_heads), 0.4f);
    const std::vector<float> qg = rand_vec(rng, size_t(cur_total) * size_t(conv_dim + d_inner), 0.35f);
    const std::vector<float> ba = rand_vec(rng, size_t(cur_total) * size_t(2 * v_heads), 0.35f);

    std::vector<float> init_past = rand_vec(rng, size_t(n_seqs) * past_elems, 0.2f);
    const std::vector<uint8_t> init_st = init_state_bytes(rng, size_t(n_seqs) * st_elems, state_bf16);

    Buffer d_cw(cw), d_dt(dt), d_av(av), d_on(on);
    Buffer d_praw(prev_raw), d_pqkv(prev_qkv), d_pa(prev_alpha), d_pb(prev_beta);
    Buffer d_qg(qg), d_ba(ba);
    Buffer ref_past(init_past), lazy_past(init_past);
    Buffer ref_st(size_t(n_seqs) * st_bytes), lazy_st(size_t(n_seqs) * st_bytes);
    ref_st.put(init_st.data(), init_st.size());
    lazy_st.put(init_st.data(), init_st.size());
    Buffer ref_raw(size_t(cur_total) * size_t(conv_dim) * 4ULL);
    Buffer ref_qkv(size_t(cur_total) * size_t(conv_dim) * 4ULL);
    Buffer ref_a(size_t(cur_total) * size_t(v_heads) * 4ULL);
    Buffer ref_b(size_t(cur_total) * size_t(v_heads) * 4ULL);
    Buffer lazy_raw(size_t(cur_total) * size_t(conv_dim) * 4ULL);
    Buffer lazy_qkv(size_t(cur_total) * size_t(conv_dim) * 4ULL);
    Buffer lazy_a(size_t(cur_total) * size_t(v_heads) * 4ULL);
    Buffer lazy_b(size_t(cur_total) * size_t(v_heads) * 4ULL);
    Buffer ref_out(size_t(cur_total) * size_t(d_inner) * 4ULL);
    Buffer lazy_out(size_t(cur_total) * size_t(d_inner) * 4ULL);
    Buffer ref_xq(q8_bytes(d_inner, cur_total));
    Buffer lazy_xq(q8_bytes(d_inner, cur_total));

    std::vector<p::Q4GdnRoCommitItem> lin_items;
    std::vector<p::Q4GdnRoCommitPathItem> path_items;
    for (int si = 0; si < n_seqs; ++si) {
        if (prev_keep[si] <= 0) continue;
        if (prev_has_path[si]) {
            path_items.push_back(p::Q4GdnRoCommitPathItem{
                ref_past.as() + size_t(si) * past_elems,
                reinterpret_cast<float*>(ref_st.as<uint8_t>() + size_t(si) * st_bytes),
                d_praw.as() + size_t(prev_first[si]) * size_t(conv_dim),
                d_pqkv.as() + size_t(prev_first[si]) * size_t(conv_dim),
                d_pa.as() + size_t(prev_first[si]) * size_t(v_heads),
                d_pb.as() + size_t(prev_first[si]) * size_t(v_heads),
                pack_path8(prev_paths[si]),
                prev_keep[si],
                0,
            });
        } else {
            lin_items.push_back(p::Q4GdnRoCommitItem{
                ref_past.as() + size_t(si) * past_elems,
                reinterpret_cast<float*>(ref_st.as<uint8_t>() + size_t(si) * st_bytes),
                d_praw.as() + size_t(prev_first[si]) * size_t(conv_dim),
                d_pqkv.as() + size_t(prev_first[si]) * size_t(conv_dim),
                d_pa.as() + size_t(prev_first[si]) * size_t(v_heads),
                d_pb.as() + size_t(prev_first[si]) * size_t(v_heads),
                prev_keep[si],
                0,
            });
        }
    }
    p::q4_gdn_commit_all_layers_seqs(lin_items.data(), int(lin_items.size()), kSDim, v_heads, k_heads, s, state_bf16);
    p::q4_gdn_commit_all_layers_seqs_path(path_items.data(), int(path_items.size()), kSDim, v_heads, k_heads, s, state_bf16);

    p::Q4GdnRoSeqs ref_segs{}, lazy_segs{};
    ref_segs.n = lazy_segs.n = n_seqs;
    p::Q4GdnRoLazyPrevBank prev_bank{};
    prev_bank.raw_qkv = d_praw.as();
    prev_bank.qkv = d_pqkv.as();
    prev_bank.alpha = d_pa.as();
    prev_bank.beta = d_pb.as();
    for (int si = 0; si < n_seqs; ++si) {
        ref_segs.first[si] = lazy_segs.first[si] = cur_first[si];
        ref_segs.rows[si] = lazy_segs.rows[si] = cur_rows[si];
        ref_segs.past[si] = ref_past.as() + size_t(si) * past_elems;
        ref_segs.state[si] = reinterpret_cast<float*>(ref_st.as<uint8_t>() + size_t(si) * st_bytes);
        lazy_segs.past[si] = lazy_past.as() + size_t(si) * past_elems;
        lazy_segs.state[si] = reinterpret_cast<float*>(lazy_st.as<uint8_t>() + size_t(si) * st_bytes);
        prev_bank.row_off[si] = prev_first[si];
        prev_bank.n_keep[si] = uint8_t(prev_keep[si]);
        if (prev_has_path[si]) {
            prev_bank.has_path_mask |= (1ULL << uint64_t(si));
            prev_bank.path_packed[si] = pack_path8(prev_paths[si]);
        }
    }

    p::q4_gdn_decode_fused_ro_seqs(
        d_qg.as(), d_ba.as(), d_cw.as(), ref_segs,
        ref_raw.as(), ref_qkv.as(), ref_a.as(), ref_b.as(),
        d_dt.as(), d_av.as(), d_on.as(), ref_out.as(), ref_xq.ptr,
        kSDim, v_heads, k_heads, cur_total, eps, s, state_bf16);

    p::q4_gdn_decode_fused_ro_seqs_lazy(
        d_qg.as(), d_ba.as(), d_cw.as(), lazy_segs, prev_bank,
        lazy_raw.as(), lazy_qkv.as(), lazy_a.as(), lazy_b.as(),
        d_dt.as(), d_av.as(), d_on.as(), lazy_out.as(), lazy_xq.ptr,
        kSDim, v_heads, k_heads, cur_total, eps, s, state_bf16);
    ck(g::stream_synchronize(s));

    const std::string tag = state_bf16 ? "mixed_bf16" : "mixed_fp32";
    compare_buf_exact(lazy_out, ref_out, size_t(cur_total) * size_t(d_inner) * 4ULL, (tag + ".out").c_str());
    compare_buf_exact(lazy_xq, ref_xq, q8_bytes(d_inner, cur_total), (tag + ".xq").c_str(), false);
    compare_buf_exact(lazy_past, ref_past, size_t(n_seqs) * past_elems * 4ULL, (tag + ".past").c_str());
    compare_buf_exact(lazy_st, ref_st, size_t(n_seqs) * st_bytes, (tag + ".state").c_str(), !state_bf16);

    const auto got_past = lazy_past.read<uint8_t>(size_t(n_seqs) * past_elems * 4ULL);
    const auto got_st = lazy_st.read<uint8_t>(size_t(n_seqs) * st_bytes);
    for (int si = 0; si < n_seqs; ++si) {
        if (prev_keep[si] != 0) continue;
        compare_bytes_exact(got_past.data() + size_t(si) * past_elems * 4ULL,
                            reinterpret_cast<const uint8_t*>(init_past.data()) + size_t(si) * past_elems * 4ULL,
                            past_elems * 4ULL, (tag + ".unchanged_past").c_str(), true);
        compare_bytes_exact(got_st.data() + size_t(si) * st_bytes,
                            init_st.data() + size_t(si) * st_bytes,
                            st_bytes, (tag + ".unchanged_state").c_str(), !state_bf16);
    }
    std::printf("PASS Test mixed (%s): 0-ULP (0.0e+00), keep=0 seqs untouched\n", tag.c_str());
}

// Reproduces the exact multi-layer uncommitted pattern (30 layers enqueued back-to-back with ZERO
// stream_synchronize between layers) so any shared table-ring overwrite fails immediately.
void test_30_layer_uncommitted(g::Stream s, uint32_t seed, bool state_bf16) {
    std::mt19937 rng(seed);
    constexpr int n_layers = 30;
    constexpr int n_seqs = 4;
    constexpr int k_heads = 2;
    constexpr int v_heads = 4;
    constexpr int prev_m = 4;
    constexpr int cur_m = 3;
    constexpr int prev_total = n_seqs * prev_m;
    constexpr int cur_total = n_seqs * cur_m;
    const int conv_dim = (2 * k_heads + v_heads) * kSDim;
    const int d_inner = v_heads * kSDim;
    const size_t past_elems = size_t(conv_dim) * 3ULL;
    const size_t st_elems = size_t(v_heads) * size_t(kSDim) * size_t(kSDim);
    const size_t st_bytes = st_elems * (state_bf16 ? 2ULL : 4ULL);
    const size_t prev_qkv_elems = size_t(prev_total) * size_t(conv_dim);
    const size_t prev_ab_elems = size_t(prev_total) * size_t(v_heads);
    const size_t cur_qkv_elems = size_t(cur_total) * size_t(conv_dim);
    const size_t cur_ab_elems = size_t(cur_total) * size_t(v_heads);
    const size_t out_elems = size_t(cur_total) * size_t(d_inner);
    const size_t xq_b = q8_bytes(d_inner, cur_total);
    const float eps = 1e-5f;

    const std::vector<float> cw = rand_vec(rng, size_t(conv_dim) * 4ULL, 0.25f);
    const std::vector<float> dt = rand_vec(rng, size_t(v_heads), 0.2f);
    const std::vector<float> av = rand_vec(rng, size_t(v_heads), -0.5f);
    const std::vector<float> on = rand_vec(rng, size_t(kSDim), 1.0f);
    const std::vector<float> qg = rand_vec(rng, size_t(cur_total) * size_t(conv_dim + d_inner), 0.3f);
    const std::vector<float> ba = rand_vec(rng, size_t(cur_total) * size_t(2 * v_heads), 0.3f);
    Buffer d_cw(cw), d_dt(dt), d_av(av), d_on(on), d_qg(qg), d_ba(ba);

    // Distinct per-layer prev data so any cross-layer args overwrite causes an unmistakable mismatch.
    Buffer d_praw(rand_vec(rng, size_t(n_layers) * prev_qkv_elems, 0.4f));
    Buffer d_pqkv(rand_vec(rng, size_t(n_layers) * prev_qkv_elems, 0.4f));
    Buffer d_pa(rand_vec(rng, size_t(n_layers) * prev_ab_elems, 0.45f));
    Buffer d_pb(rand_vec(rng, size_t(n_layers) * prev_ab_elems, 0.45f));

    const std::vector<float> init_past = rand_vec(rng, size_t(n_layers) * size_t(n_seqs) * past_elems, 0.2f);
    const std::vector<uint8_t> init_st = init_state_bytes(rng, size_t(n_layers) * size_t(n_seqs) * st_elems, state_bf16);

    Buffer ref_past(init_past), lazy_past(init_past);
    Buffer ref_st(size_t(n_layers) * size_t(n_seqs) * st_bytes);
    Buffer lazy_st(size_t(n_layers) * size_t(n_seqs) * st_bytes);
    ref_st.put(init_st.data(), init_st.size());
    lazy_st.put(init_st.data(), init_st.size());

    Buffer ref_raw(size_t(n_layers) * cur_qkv_elems * 4ULL);
    Buffer ref_qkv(size_t(n_layers) * cur_qkv_elems * 4ULL);
    Buffer ref_a(size_t(n_layers) * cur_ab_elems * 4ULL);
    Buffer ref_b(size_t(n_layers) * cur_ab_elems * 4ULL);
    Buffer lazy_raw(size_t(n_layers) * cur_qkv_elems * 4ULL);
    Buffer lazy_qkv(size_t(n_layers) * cur_qkv_elems * 4ULL);
    Buffer lazy_a(size_t(n_layers) * cur_ab_elems * 4ULL);
    Buffer lazy_b(size_t(n_layers) * cur_ab_elems * 4ULL);
    Buffer ref_out(size_t(n_layers) * out_elems * 4ULL);
    Buffer lazy_out(size_t(n_layers) * out_elems * 4ULL);
    Buffer ref_xq(size_t(n_layers) * xq_b);
    Buffer lazy_xq(size_t(n_layers) * xq_b);

    std::vector<p::Q4GdnRoSeqs> ref_segs(n_layers), lazy_segs(n_layers);
    std::vector<p::Q4GdnRoLazyPrevBank> prev_banks(n_layers);
    std::vector<p::Q4GdnRoCommitItem> lin_items;
    std::vector<p::Q4GdnRoCommitPathItem> path_items;

    for (int il = 0; il < n_layers; ++il) {
        ref_segs[il].n = lazy_segs[il].n = n_seqs;
        auto& pb = prev_banks[il];
        pb.raw_qkv = d_praw.as() + size_t(il) * prev_qkv_elems;
        pb.qkv = d_pqkv.as() + size_t(il) * prev_qkv_elems;
        pb.alpha = d_pa.as() + size_t(il) * prev_ab_elems;
        pb.beta = d_pb.as() + size_t(il) * prev_ab_elems;

        for (int si = 0; si < n_seqs; ++si) {
            const int row_off = si * prev_m;
            const int keep = (il + si) % 4;  // cycles through 0, 1, 2, 3 across layers & seqs
            const bool use_path = (((il + si) & 1) != 0) && (keep > 0);
            const uint64_t path = use_path ? pack_path8(keep == 1 ? std::vector<int>{0}
                                                        : keep == 2 ? std::vector<int>{0, 3}
                                                                    : std::vector<int>{0, 2, 3})
                                           : 0ULL;

            float* rp = ref_past.as() + (size_t(il) * size_t(n_seqs) + size_t(si)) * past_elems;
            float* rs = reinterpret_cast<float*>(
                ref_st.as<uint8_t>() + (size_t(il) * size_t(n_seqs) + size_t(si)) * st_bytes);
            float* lp = lazy_past.as() + (size_t(il) * size_t(n_seqs) + size_t(si)) * past_elems;
            float* ls = reinterpret_cast<float*>(
                lazy_st.as<uint8_t>() + (size_t(il) * size_t(n_seqs) + size_t(si)) * st_bytes);

            ref_segs[il].first[si] = lazy_segs[il].first[si] = si * cur_m;
            ref_segs[il].rows[si] = lazy_segs[il].rows[si] = cur_m;
            ref_segs[il].past[si] = rp;
            ref_segs[il].state[si] = rs;
            lazy_segs[il].past[si] = lp;
            lazy_segs[il].state[si] = ls;

            pb.row_off[si] = row_off;
            pb.n_keep[si] = uint8_t(keep);
            if (use_path) {
                pb.has_path_mask |= (1ULL << uint64_t(si));
                pb.path_packed[si] = path;
            }
            if (keep > 0) {
                if (use_path) {
                    path_items.push_back(p::Q4GdnRoCommitPathItem{
                        rp, rs,
                        pb.raw_qkv + size_t(row_off) * size_t(conv_dim),
                        pb.qkv + size_t(row_off) * size_t(conv_dim),
                        pb.alpha + size_t(row_off) * size_t(v_heads),
                        pb.beta + size_t(row_off) * size_t(v_heads),
                        path, keep, 0,
                    });
                } else {
                    lin_items.push_back(p::Q4GdnRoCommitItem{
                        rp, rs,
                        pb.raw_qkv + size_t(row_off) * size_t(conv_dim),
                        pb.qkv + size_t(row_off) * size_t(conv_dim),
                        pb.alpha + size_t(row_off) * size_t(v_heads),
                        pb.beta + size_t(row_off) * size_t(v_heads),
                        keep, 0,
                    });
                }
            }
        }
    }

    // Reference: commit all 30 layers first, then enqueue 30 baseline RO launches without intermediate sync.
    if (!lin_items.empty()) {
        p::q4_gdn_commit_all_layers_seqs(lin_items.data(), int(lin_items.size()),
                                         kSDim, v_heads, k_heads, s, state_bf16);
    }
    if (!path_items.empty()) {
        p::q4_gdn_commit_all_layers_seqs_path(path_items.data(), int(path_items.size()),
                                              kSDim, v_heads, k_heads, s, state_bf16);
    }
    for (int il = 0; il < n_layers; ++il) {
        p::q4_gdn_decode_fused_ro_seqs(
            d_qg.as(), d_ba.as(), d_cw.as(), ref_segs[il],
            ref_raw.as() + size_t(il) * cur_qkv_elems,
            ref_qkv.as() + size_t(il) * cur_qkv_elems,
            ref_a.as() + size_t(il) * cur_ab_elems,
            ref_b.as() + size_t(il) * cur_ab_elems,
            d_dt.as(), d_av.as(), d_on.as(),
            ref_out.as() + size_t(il) * out_elems,
            ref_xq.as<uint8_t>() + size_t(il) * xq_b,
            kSDim, v_heads, k_heads, cur_total, eps, s, state_bf16);
    }
    ck(g::stream_synchronize(s));

    // Lazy: enqueue all 30 fused lazy launches back-to-back with ZERO sync between layers!
    for (int il = 0; il < n_layers; ++il) {
        p::q4_gdn_decode_fused_ro_seqs_lazy(
            d_qg.as(), d_ba.as(), d_cw.as(), lazy_segs[il], prev_banks[il],
            lazy_raw.as() + size_t(il) * cur_qkv_elems,
            lazy_qkv.as() + size_t(il) * cur_qkv_elems,
            lazy_a.as() + size_t(il) * cur_ab_elems,
            lazy_b.as() + size_t(il) * cur_ab_elems,
            d_dt.as(), d_av.as(), d_on.as(),
            lazy_out.as() + size_t(il) * out_elems,
            lazy_xq.as<uint8_t>() + size_t(il) * xq_b,
            kSDim, v_heads, k_heads, cur_total, eps, s, state_bf16);
    }
    ck(g::stream_synchronize(s));

    const std::string tag = state_bf16 ? "Test 6 (30L uncommitted BF16)" : "Test 6 (30L uncommitted FP32)";
    compare_buf_exact(lazy_out, ref_out, size_t(n_layers) * out_elems * 4ULL, (tag + ".out").c_str());
    compare_buf_exact(lazy_xq, ref_xq, size_t(n_layers) * xq_b, (tag + ".xq").c_str(), false);
    compare_buf_exact(lazy_past, ref_past, size_t(n_layers) * size_t(n_seqs) * past_elems * 4ULL,
                      (tag + ".past").c_str());
    compare_buf_exact(lazy_st, ref_st, size_t(n_layers) * size_t(n_seqs) * st_bytes,
                      (tag + ".state").c_str(), !state_bf16);
    std::printf("PASS %s: 0-ULP (0.0e+00) across all 30 layers\n", tag.c_str());
}

template <class Err>
void expect_throw(const char* label, auto&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const Err&) {
        threw = true;
    }
    if (!threw) throw std::runtime_error(std::string("validation failed: ") + label);
}

void test_validation(g::Stream s) {
    constexpr int n_seqs = 2;
    constexpr int k_heads = 2;
    constexpr int v_heads = 4;
    constexpr int total_rows = 4;
    const int conv_dim = (2 * k_heads + v_heads) * kSDim;
    const int d_inner = v_heads * kSDim;
    const size_t past_elems = size_t(conv_dim) * 3ULL;
    const size_t st_elems = size_t(v_heads) * size_t(kSDim) * size_t(kSDim);

    Buffer d_qg(size_t(total_rows) * size_t(conv_dim + d_inner) * 4ULL);
    Buffer d_ba(size_t(total_rows) * size_t(2 * v_heads) * 4ULL);
    Buffer d_cw(size_t(conv_dim) * 16ULL);
    Buffer d_dt(size_t(v_heads) * 4ULL), d_av(size_t(v_heads) * 4ULL), d_on(size_t(kSDim) * 4ULL);
    Buffer d_past(size_t(n_seqs) * past_elems * 4ULL);
    Buffer d_st(size_t(n_seqs) * st_elems * 4ULL);
    Buffer d_ro_raw(size_t(total_rows) * size_t(conv_dim) * 4ULL);
    Buffer d_ro_qkv(size_t(total_rows) * size_t(conv_dim) * 4ULL);
    Buffer d_ro_a(size_t(total_rows) * size_t(v_heads) * 4ULL);
    Buffer d_ro_b(size_t(total_rows) * size_t(v_heads) * 4ULL);
    Buffer d_praw(size_t(total_rows) * size_t(conv_dim) * 4ULL);
    Buffer d_pqkv(size_t(total_rows) * size_t(conv_dim) * 4ULL);
    Buffer d_pa(size_t(total_rows) * size_t(v_heads) * 4ULL);
    Buffer d_pb(size_t(total_rows) * size_t(v_heads) * 4ULL);
    Buffer d_out(size_t(total_rows) * size_t(d_inner) * 4ULL);
    Buffer d_xq(q8_bytes(d_inner, total_rows));

    auto make_segs = [&]() {
        p::Q4GdnRoSeqs segs{};
        segs.n = n_seqs;
        segs.first[0] = 0; segs.rows[0] = 2;
        segs.first[1] = 2; segs.rows[1] = 2;
        segs.past[0] = d_past.as(); segs.past[1] = d_past.as() + past_elems;
        segs.state[0] = d_st.as(); segs.state[1] = d_st.as() + st_elems;
        return segs;
    };
    auto make_prev = [&]() {
        p::Q4GdnRoLazyPrevBank b{};
        b.raw_qkv = d_praw.as();
        b.qkv = d_pqkv.as();
        b.alpha = d_pa.as();
        b.beta = d_pb.as();
        for (int si = 0; si < n_seqs; ++si) {
            b.row_off[si] = 0;
            b.n_keep[si] = 1;
        }
        return b;
    };
    auto call = [&](const p::Q4GdnRoSeqs& segs, const p::Q4GdnRoLazyPrevBank& prev, void* out_xq = nullptr) {
        p::q4_gdn_decode_fused_ro_seqs_lazy(
            d_qg.as(), d_ba.as(), d_cw.as(), segs, prev,
            d_ro_raw.as(), d_ro_qkv.as(), d_ro_a.as(), d_ro_b.as(),
            d_dt.as(), d_av.as(), d_on.as(), d_out.as(), out_xq,
            kSDim, v_heads, k_heads, total_rows, 1e-5f, s, false);
    };

    expect_throw<std::invalid_argument>("prev.raw_qkv aliases past[0]", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.raw_qkv = segs.past[0];
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("prev.qkv aliases state[1]", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.qkv = segs.state[1];
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("prev.raw_qkv aliases ro_raw_qkv", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.raw_qkv = d_ro_raw.as();
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("prev.qkv aliases ro_qkv", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.qkv = d_ro_qkv.as();
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("prev.alpha aliases ro_alpha", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.alpha = d_ro_a.as();
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("prev.beta aliases out", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.beta = d_out.as();
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("prev.raw_qkv aliases out_xq", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.raw_qkv = d_xq.as();
        call(segs, prev, d_xq.ptr);
    });
    expect_throw<std::invalid_argument>("duplicate past across active seqs", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.n_keep[1] = 0;
        segs.past[1] = segs.past[0];
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("duplicate state across active seqs", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.n_keep[0] = 0;
        segs.state[0] = segs.state[1];
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("n_keep > 8", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.n_keep[0] = 9;
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("row_off < 0", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.row_off[0] = -1;
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("path byte >= 8", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.has_path_mask = 1ULL;
        prev.path_packed[0] = 8ULL;
        call(segs, prev);
    });
    expect_throw<std::invalid_argument>("null prev.raw_qkv in active bank", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        prev.raw_qkv = nullptr;
        call(segs, prev);
    });

    // stream_capturing guard: reject lazy call with active prev while capturing a Metal graph.
    g::Graph graph = nullptr;
    ck(g::begin_capture(s));
    struct EndCap {
        g::Stream st;
        g::Graph* gr;
        bool active = true;
        ~EndCap() {
            if (active) {
                (void) g::end_capture(st, gr);
                if (*gr) (void) g::graph_destroy(*gr);
            }
        }
    } cap_guard{s, &graph};
    expect_throw<std::logic_error>("stream_capturing with active prev", [&] {
        auto segs = make_segs(); auto prev = make_prev();
        call(segs, prev);
    });
    cap_guard.active = false;
    (void) g::end_capture(s, &graph);
    if (graph) ck(g::graph_destroy(graph));

    std::printf("PASS Test 7: 14 negative validation checks (including out_xq, row_off, stream_capturing)\n");
}

void bench_shape(g::Stream s, int n_layers, int n_seqs, int m, int keep, bool state_bf16) {
    constexpr int k_heads = 16;
    constexpr int v_heads = 32;
    const int conv_dim = (2 * k_heads + v_heads) * kSDim;
    const int d_inner = v_heads * kSDim;
    const int total_rows = n_seqs * m;
    const size_t past_elems = size_t(conv_dim) * 3ULL;
    const size_t st_elems = size_t(v_heads) * size_t(kSDim) * size_t(kSDim);
    const size_t st_bytes = st_elems * (state_bf16 ? 2ULL : 4ULL);

    Buffer d_qg(values(size_t(total_rows) * size_t(conv_dim + d_inner), 0.1f));
    Buffer d_ba(values(size_t(total_rows) * size_t(2 * v_heads), 0.1f));
    Buffer d_cw(values(size_t(conv_dim) * 4ULL, 0.1f));
    Buffer d_dt(values(size_t(v_heads), 0.1f));
    Buffer d_av(values(size_t(v_heads), -0.25f));
    Buffer d_on(values(size_t(kSDim), 1.0f));
    Buffer d_out(size_t(total_rows) * size_t(d_inner) * 4ULL);

    const size_t past_total_elems = size_t(n_layers) * size_t(n_seqs) * past_elems;
    Buffer d_past(past_total_elems * 4ULL);
    Buffer d_st(size_t(n_layers) * size_t(n_seqs) * st_bytes);
    {
        const std::vector<float> fill_past = values(size_t(n_seqs) * past_elems, 0.05f);
        for (int il = 0; il < n_layers; ++il) {
            ck(g::memcpy_sync(d_past.as() + size_t(il) * fill_past.size(), fill_past.data(),
                              fill_past.size() * 4ULL, g::kHostToDevice));
        }
        const std::vector<float> fill_st_f = values(st_elems, 0.05f);
        std::vector<uint8_t> fill_st;
        if (state_bf16) {
            fill_st.resize(st_elems * 2ULL);
            auto* b = reinterpret_cast<uint16_t*>(fill_st.data());
            for (size_t i = 0; i < st_elems; ++i) b[i] = f32_to_bf16_rne(fill_st_f[i]);
        } else {
            fill_st.resize(st_elems * 4ULL);
            std::memcpy(fill_st.data(), fill_st_f.data(), fill_st.size());
        }
        for (int il = 0; il < n_layers; ++il) {
            for (int si = 0; si < n_seqs; ++si) {
                uint8_t* dst = d_st.as<uint8_t>() + (size_t(il) * size_t(n_seqs) + size_t(si)) * st_bytes;
                ck(g::memcpy_sync(dst, fill_st.data(), st_bytes, g::kHostToDevice));
            }
        }
    }

    const size_t bank_layer_elems = (2ULL * size_t(total_rows) * size_t(conv_dim)) +
                                    (2ULL * size_t(total_rows) * size_t(v_heads));
    Buffer bank0(size_t(n_layers) * bank_layer_elems * 4ULL);
    Buffer bank1(size_t(n_layers) * bank_layer_elems * 4ULL);
    {
        const std::vector<float> fill_bank = values(bank_layer_elems, 0.05f);
        for (int il = 0; il < n_layers; ++il) {
            ck(g::memcpy_sync(bank0.as() + size_t(il) * bank_layer_elems, fill_bank.data(),
                              bank_layer_elems * 4ULL, g::kHostToDevice));
            ck(g::memcpy_sync(bank1.as() + size_t(il) * bank_layer_elems, fill_bank.data(),
                              bank_layer_elems * 4ULL, g::kHostToDevice));
        }
    }

    auto layer_ptrs = [&](const Buffer& bank, int il, float*& raw, float*& qkv, float*& a, float*& b) {
        float* base = bank.as() + size_t(il) * bank_layer_elems;
        raw = base;
        qkv = raw + size_t(total_rows) * size_t(conv_dim);
        a = qkv + size_t(total_rows) * size_t(conv_dim);
        b = a + size_t(total_rows) * size_t(v_heads);
    };

    std::vector<p::Q4GdnRoSeqs> segs(n_layers);
    std::vector<p::Q4GdnRoCommitItem> citems(size_t(n_layers) * size_t(n_seqs));
    std::vector<p::Q4GdnRoLazyPrevBank> prev0(n_layers), prev1(n_layers);

    for (int il = 0; il < n_layers; ++il) {
        segs[il].n = n_seqs;
        float *r0, *q0, *a0, *b0, *r1, *q1, *a1, *b1;
        layer_ptrs(bank0, il, r0, q0, a0, b0);
        layer_ptrs(bank1, il, r1, q1, a1, b1);
        prev0[il].raw_qkv = r0; prev0[il].qkv = q0; prev0[il].alpha = a0; prev0[il].beta = b0;
        prev1[il].raw_qkv = r1; prev1[il].qkv = q1; prev1[il].alpha = a1; prev1[il].beta = b1;
        for (int si = 0; si < n_seqs; ++si) {
            float* past_p = d_past.as() + (size_t(il) * size_t(n_seqs) + size_t(si)) * past_elems;
            float* st_p = reinterpret_cast<float*>(
                d_st.as<uint8_t>() + (size_t(il) * size_t(n_seqs) + size_t(si)) * st_bytes);
            segs[il].first[si] = si * m;
            segs[il].rows[si] = m;
            segs[il].past[si] = past_p;
            segs[il].state[si] = st_p;
            const size_t off_q = size_t(si * m) * size_t(conv_dim);
            const size_t off_a = size_t(si * m) * size_t(v_heads);
            citems[size_t(il) * size_t(n_seqs) + size_t(si)] = p::Q4GdnRoCommitItem{
                past_p, st_p, r0 + off_q, q0 + off_q, a0 + off_a, b0 + off_a, keep, 0};
            prev0[il].row_off[si] = si * m;
            prev0[il].n_keep[si] = uint8_t(keep);
            prev1[il].row_off[si] = si * m;
            prev1[il].n_keep[si] = uint8_t(keep);
        }
    }

    auto run_ref = [&]() {
        for (int il = 0; il < n_layers; ++il) {
            float *r0, *q0, *a0, *b0;
            layer_ptrs(bank0, il, r0, q0, a0, b0);
            p::q4_gdn_decode_fused_ro_seqs(
                d_qg.as(), d_ba.as(), d_cw.as(), segs[il], r0, q0, a0, b0,
                d_dt.as(), d_av.as(), d_on.as(), d_out.as(), nullptr,
                kSDim, v_heads, k_heads, total_rows, 1e-5f, s, state_bf16);
        }
        p::q4_gdn_commit_all_layers_seqs(citems.data(), int(citems.size()),
                                         kSDim, v_heads, k_heads, s, state_bf16);
    };
    auto run_lazy = [&](int wave) {
        const Buffer& dst_bank = (wave & 1) ? bank1 : bank0;
        const auto& prev = (wave & 1) ? prev0 : prev1;
        for (int il = 0; il < n_layers; ++il) {
            float *rd, *qd, *ad, *bd;
            layer_ptrs(dst_bank, il, rd, qd, ad, bd);
            p::q4_gdn_decode_fused_ro_seqs_lazy(
                d_qg.as(), d_ba.as(), d_cw.as(), segs[il], prev[il],
                rd, qd, ad, bd, d_dt.as(), d_av.as(), d_on.as(), d_out.as(), nullptr,
                kSDim, v_heads, k_heads, total_rows, 1e-5f, s, state_bf16);
        }
    };

    for (int i = 0; i < 3; ++i) run_ref();
    ck(g::stream_synchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int i = 0; i < kIters; ++i) run_ref();
    ck(g::stream_synchronize(s));
    const auto t1 = std::chrono::steady_clock::now();

    for (int i = 0; i < 3; ++i) run_lazy(i);
    ck(g::stream_synchronize(s));
    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) run_lazy(i);
    ck(g::stream_synchronize(s));
    const auto t3 = std::chrono::steady_clock::now();

    const double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    const double lazy_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / kIters;
    std::printf("BENCH %dL x %dS m=%d keep=%d %s: ro+cm=%.3f ms/wave, lazy_ro=%.3f ms/wave, delta=%.3f ms, speedup=%.3fx\n",
                n_layers, n_seqs, m, keep, state_bf16 ? "BF16" : "FP32",
                ref_ms, lazy_ms, lazy_ms - ref_ms, lazy_ms > 0.0 ? (ref_ms / lazy_ms) : 0.0);
}

}  // namespace

int main() {
    test_policy_gate();

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    try {
        auto make_linear_steps = [](int n_seqs, uint32_t seed) {
            std::mt19937 rng(seed);
            std::vector<ChainStepSpec> steps(3);
            for (int t = 0; t < 3; ++t) {
                steps[t].rows.resize(n_seqs);
                steps[t].keep.resize(n_seqs);
                for (int si = 0; si < n_seqs; ++si) {
                    const int m = 1 + int(rng() % 5u);
                    const int k = int(rng() % uint32_t(std::min(m, 4) + 1));
                    steps[t].rows[si] = m;
                    steps[t].keep[si] = k;
                }
            }
            return steps;
        };

        // Test 2: FP32 linear 3-step chain (4 seqs and 16 seqs).
        run_chain_case("Test 2a (FP32 linear 4S)", s, 101u, 4, 8, make_linear_steps(4, 102u), false);
        run_chain_case("Test 2b (FP32 linear 16S)", s, 201u, 4, 8, make_linear_steps(16, 202u), false);

        // Test 3: FP32 path-aware 3-step chain (non-identity paths).
        auto make_path_steps = []() {
            return std::vector<ChainStepSpec>{
                {{5, 6, 4, 8}, {3, 3, 2, 8}, {{0, 2, 3}, {0, 1, 4}, {0, 3}, {0, 1, 2, 3, 4, 5, 6, 7}}, true},
                {{4, 5, 6, 4}, {2, 3, 3, 0}, {{0, 2}, {0, 2, 4}, {0, 1, 5}, {}}, true},
                {{3, 4, 3, 2}, {2, 3, 1, 2}, {{0, 2}, {0, 1, 3}, {0}, {0, 1}}, true},
            };
        };
        run_chain_case("Test 3 (FP32 path 4S)", s, 301u, 4, 8, make_path_steps(), false);

        // Test 4: FP32 mixed batch (keep=0 alongside linear and path-aware).
        test_mixed_batch(s, 401u, false);

        // Test 5: BF16 state parity (linear, path-aware, mixed).
        run_chain_case("Test 5a (BF16 linear 4S)", s, 501u, 4, 8, make_linear_steps(4, 502u), true);
        run_chain_case("Test 5b (BF16 linear 16S)", s, 511u, 4, 8, make_linear_steps(16, 512u), true);
        run_chain_case("Test 5c (BF16 path 4S)", s, 521u, 4, 8, make_path_steps(), true);
        test_mixed_batch(s, 531u, true);

        // Test 6: 30-layer uncommitted back-to-back parity (guards inline setBytes args, FP32 & BF16).
        test_30_layer_uncommitted(s, 601u, false);
        test_30_layer_uncommitted(s, 611u, true);

        // Test 7: Negative validation checks (incl. out_xq, row_off < 0, stream_capturing).
        test_validation(s);

        // Test 8: Microbenchmark (30L x 16S always; 30L x 64S only on >= 32 GiB RAM hosts).
        bench_shape(s, 30, 16, 3, 2, false);
        bench_shape(s, 30, 16, 3, 2, true);
        if (md::hw_topo().host_ram_bytes >= (32ULL << 30)) {
            bench_shape(s, 30, 64, 3, 2, false);
            bench_shape(s, 30, 64, 3, 2, true);
        } else {
            std::printf("SKIP BENCH 30L x 64S (host_ram_bytes=%.1f GiB < 32 GiB)\n",
                        double(md::hw_topo().host_ram_bytes) / double(1ULL << 30));
        }
    } catch (...) {
        g::stream_destroy(s);
        throw;
    }
    ck(g::stream_destroy(s));
    std::printf("ALL gdn_lazy_commit_parity TESTS PASSED\n");
    return 0;
}
