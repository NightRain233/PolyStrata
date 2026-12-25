// metal/poly_tests/tree16_fuse_next_parity.cpp - Unit & parity tests for opt-in Apple10 GPU-resident
// Tree16 fused accept + device-driven commit + DF2 meta staging (STRATA_METAL_TREE16_FUSE_NEXT).
#include "test_utils.hpp"
#include "gdn_a10.hpp"
#include "hw_topo.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace p = strata::poly;
namespace g = strata::gpu;
namespace md = strata::poly::metal_detail;

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Build a valid pre-order DFS PolyTreeSpec16 from parent[] (parent[0] == -1, parent[i] < i).
p::PolyTreeSpec16 make_tree16(const std::vector<int>& parents) {
    p::PolyTreeSpec16 tr{};
    const int n = static_cast<int>(parents.size());
    tr.n = static_cast<uint8_t>(n);
    int is_lin = 1;
    int ch_cnt[16] = {};
    for (int i = 1; i < n; ++i) ch_cnt[parents[size_t(i)]]++;
    int next_slot = 0;
    for (int i = 0; i < 16; ++i) {
        if (i >= n) {
            tr.parent[i] = -1;
            tr.depth[i] = 0;
            tr.branch_slot[i] = -1;
            tr.mask[i] = 0;
            continue;
        }
        tr.parent[i] = static_cast<int8_t>(parents[size_t(i)]);
        if (i == 0) {
            tr.depth[0] = 0;
            tr.mask[0] = 1u;
            tr.anc[0][0] = 0;
        } else {
            const int par = parents[size_t(i)];
            if (par != i - 1) is_lin = 0;
            tr.depth[i] = static_cast<uint8_t>(tr.depth[par] + 1);
            tr.mask[i] = static_cast<uint16_t>(tr.mask[par] | (1u << i));
            for (int d = 0; d < tr.depth[i]; ++d) tr.anc[i][d] = tr.anc[par][d];
            tr.anc[i][tr.depth[i]] = static_cast<uint8_t>(i);
        }
        tr.branch_slot[i] = (ch_cnt[i] >= 2) ? static_cast<int8_t>(next_slot++) : static_cast<int8_t>(-1);
        const int dep = int(tr.depth[i]);
        tr.gdn_anc[i][0] = (dep >= 3) ? static_cast<int8_t>(tr.anc[i][dep - 3]) : static_cast<int8_t>(dep - 3);
        tr.gdn_anc[i][1] = (dep >= 2) ? static_cast<int8_t>(tr.anc[i][dep - 2]) : static_cast<int8_t>(dep - 2);
        tr.gdn_anc[i][2] = (dep >= 1) ? static_cast<int8_t>(tr.anc[i][dep - 1]) : static_cast<int8_t>(dep - 1);
        tr.ple_anc[i][0] = (dep >= 9) ? static_cast<int8_t>(tr.anc[i][dep - 9]) : static_cast<int8_t>(dep - 9);
        tr.ple_anc[i][1] = (dep >= 6) ? static_cast<int8_t>(tr.anc[i][dep - 6]) : static_cast<int8_t>(dep - 6);
        tr.ple_anc[i][2] = (dep >= 3) ? static_cast<int8_t>(tr.anc[i][dep - 3]) : static_cast<int8_t>(dep - 3);
    }
    tr.is_linear = static_cast<uint8_t>(is_lin);
    tr.max_branch_slot = static_cast<uint8_t>(next_slot);
    return tr;
}

void cpu_eval_accept_tree16(const p::Likeliest* picks, const int32_t* win_tok, const p::PolyTreeSpec16& tree,
                            int t, int64_t pos0, int32_t epoch, int32_t mask_tok,
                            const int32_t* stop_toks, int n_stop,
                            int32_t meta_out[32], int32_t acc_out[16]) {
    int path[8] = {};
    path[0] = 0;
    int cur = 0;
    int n_acc = 1;
    int32_t picked = picks[0].token;
    while (n_acc < 8) {
        bool is_stop = false;
        for (int s = 0; s < n_stop; ++s) {
            if (picked == stop_toks[s]) {
                is_stop = true;
                break;
            }
        }
        if (is_stop) break;
        int matched = -1;
        for (int bi = cur + 1; bi < t; ++bi) {
            if (int(tree.parent[bi]) == cur && win_tok[bi] == picked) {
                matched = bi;
                break;
            }
        }
        if (matched < 0) break;
        path[n_acc] = matched;
        ++n_acc;
        cur = matched;
        picked = picks[cur].token;
    }

    int need_compact = 0;
    uint64_t path_lo = 0;
    uint64_t path_hi = 0;
    for (int i = 0; i < n_acc; ++i) {
        if (i > 0 && path[i] != i) need_compact = 1;
        path_lo |= uint64_t(uint8_t(path[i])) << uint32_t(i * 8);
    }

    const int32_t right = n_acc - 1;
    const int32_t next_s = static_cast<int32_t>(pos0 + n_acc);
    acc_out[0] = right;
    acc_out[1] = picked;
    acc_out[2] = n_acc;
    acc_out[3] = need_compact;
    acc_out[4] = static_cast<int32_t>(uint32_t(path_lo & 0xFFFFFFFFull));
    acc_out[5] = static_cast<int32_t>(uint32_t(path_lo >> 32));
    acc_out[6] = static_cast<int32_t>(uint32_t(path_hi & 0xFFFFFFFFull));
    acc_out[7] = static_cast<int32_t>(uint32_t(path_hi >> 32));
    for (int i = 8; i < 16; ++i) acc_out[i] = 0;

    for (int i = 0; i < 8; ++i) meta_out[i] = (i < n_acc) ? static_cast<int32_t>(pos0 + i) : -1;
    for (int i = 0; i < 8; ++i) meta_out[8 + i] = next_s + i;
    meta_out[16] = picked;
    meta_out[17] = next_s;
    meta_out[18] = epoch;
    for (int i = 19; i < 24; ++i) meta_out[i] = 0;
    meta_out[24] = picked;
    for (int i = 1; i < 8; ++i) meta_out[24 + i] = mask_tok;
}

void fill_acc_state(p::Q4Tree16AccState& st, int n_keep, const p::Q4CommitPath& path, int32_t anchor = 42) {
    std::memset(&st, 0, sizeof(st));
    st.right = n_keep - 1;
    st.anchor = anchor;
    st.n_acc = n_keep;
    int need_compact = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
    for (int i = 0; i < n_keep; ++i) {
        if (i > 0 && int(path.idx[i]) != i) need_compact = 1;
        if (i < 8) lo |= uint64_t(uint8_t(path.idx[i])) << uint32_t(i * 8);
        else hi |= uint64_t(uint8_t(path.idx[i])) << uint32_t((i - 8) * 8);
    }
    st.need_compact = need_compact;
    st.path_lo = lo;
    st.path_hi = hi;
}

// ---- Test 1: Default-OFF & Apple10-only policy ----
int test_policy_default_off() {
    int bad = 0;
    const size_t bytes0 = g::metal::current_allocated_bytes();
    const auto stats0 = g::metal::stats();

    // Default (unset env, no override) MUST be 0 regardless of hardware.
    p::metal_tree16_fuse_next_set_override(-1);
    if (p::metal_tree16_fuse_next_mode() != 0) {
        std::printf("FAIL test_policy: default mode != 0 (got %d)\n", p::metal_tree16_fuse_next_mode());
        ++bad;
    }

    // Non-Apple10 must ALWAYS return 0 even with override 1 or 2.
    md::MetalHwTopo a9{};
    a9.is_apple10 = false;
    a9.gpu_gen = 16;
    a9.gpu_cores = 10;
    a9.host_ram_bytes = uint64_t(16) << 30;
    md::set_hw_topo_override_for_test(&a9);
    for (int ov : {-1, 0, 1, 2}) {
        p::metal_tree16_fuse_next_set_override(ov);
        if (p::metal_tree16_fuse_next_mode() != 0) {
            std::printf("FAIL test_policy: non-Apple10 ov=%d returned %d\n", ov, p::metal_tree16_fuse_next_mode());
            ++bad;
        }
    }

    // Apple10 with optimize() == false must return 0 even with override 1 or 2.
    md::MetalHwTopo a10{};
    a10.is_apple10 = true;
    a10.gpu_gen = 17;
    a10.gpu_cores = 40;
    a10.host_ram_bytes = uint64_t(128) << 30;
    md::set_hw_topo_override_for_test(&a10);
    const bool orig_opt = g::metal::optimize();
    g::metal::set_optimize(false);
    for (int ov : {1, 2}) {
        p::metal_tree16_fuse_next_set_override(ov);
        if (p::metal_tree16_fuse_next_mode() != 0) {
            std::printf("FAIL test_policy: Apple10 optimize=false ov=%d returned %d\n",
                        ov, p::metal_tree16_fuse_next_mode());
            ++bad;
        }
    }

    // Apple10 with optimize() == true: default OFF (-1 -> 0), 0 -> 0, 1 -> 1, 2 -> 2, invalid 3 -> 0.
    g::metal::set_optimize(true);
    p::metal_tree16_fuse_next_set_override(-1);
    if (p::metal_tree16_fuse_next_mode() != 0) {
        std::printf("FAIL test_policy: Apple10 default (-1) returned %d\n", p::metal_tree16_fuse_next_mode());
        ++bad;
    }
    p::metal_tree16_fuse_next_set_override(0);
    if (p::metal_tree16_fuse_next_mode() != 0) {
        std::printf("FAIL test_policy: Apple10 ov=0 returned %d\n", p::metal_tree16_fuse_next_mode());
        ++bad;
    }
    p::metal_tree16_fuse_next_set_override(1);
    if (p::metal_tree16_fuse_next_mode() != 1) {
        std::printf("FAIL test_policy: Apple10 ov=1 returned %d\n", p::metal_tree16_fuse_next_mode());
        ++bad;
    }
    p::metal_tree16_fuse_next_set_override(2);
    if (p::metal_tree16_fuse_next_mode() != 2) {
        std::printf("FAIL test_policy: Apple10 ov=2 returned %d\n", p::metal_tree16_fuse_next_mode());
        ++bad;
    }
    p::metal_tree16_fuse_next_set_override(3);
    if (p::metal_tree16_fuse_next_mode() != 0) {
        std::printf("FAIL test_policy: Apple10 ov=3 returned %d\n", p::metal_tree16_fuse_next_mode());
        ++bad;
    }

    // Restore original settings.
    p::metal_tree16_fuse_next_set_override(-1);
    g::metal::set_optimize(orig_opt);
    md::set_hw_topo_override_for_test(nullptr);

    const size_t bytes1 = g::metal::current_allocated_bytes();
    const auto stats1 = g::metal::stats();
    if (bytes1 != bytes0 || stats1.dispatches != stats0.dispatches) {
        std::printf("FAIL test_policy: unexpected GPU alloc/dispatch when OFF (bytes %zu->%zu, disp %llu->%llu)\n",
                    bytes0, bytes1, (unsigned long long) stats0.dispatches, (unsigned long long) stats1.dispatches);
        ++bad;
    }
    std::printf("test_policy_default_off: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 2: q4_df2_eval_accept_tree16 parity across 24+ tree shapes ----
int test_eval_accept_tree16_parity(g::Stream s) {
    int bad = 0;
    struct Case {
        const char* name;
        std::vector<int> parents;
        std::vector<int32_t> win_tok;
        std::vector<int32_t> pick_tok;
        std::vector<int32_t> stop_toks;
        int64_t pos0;
        int32_t epoch;
        int32_t mask_tok;
    };

    std::vector<Case> cases;
    // 1. N=4 branching, root-only accept (no child matches)
    cases.push_back({"n4_root_only", {-1, 0, 1, 0}, {10, 20, 30, 40}, {99, 30, 50, 60}, {2}, 100, 3, 151665});
    // 2. N=4 branching, off-spine branch accept (0 -> 3)
    cases.push_back({"n4_off_spine", {-1, 0, 1, 0}, {10, 20, 30, 40}, {40, 30, 50, 77}, {2}, 105, 4, 151665});
    // 3. N=4 linear spine full accept (need_compact == 0)
    cases.push_back({"n4_linear_full", {-1, 0, 1, 2}, {10, 20, 30, 40}, {20, 30, 40, 55}, {}, 0, 1, 999});
    // 4. N=8 branching, linear spine accept (0 -> 1 -> 2 -> 3)
    cases.push_back({"n8_spine_4", {-1, 0, 1, 2, 1, 0, 5, 6}, {1, 2, 3, 4, 5, 6, 7, 8},
                     {2, 3, 4, 99, 10, 7, 8, 11}, {151645}, 256, 7, 151665});
    // 5. N=8 branching, deep off-spine branch (0 -> 5 -> 6 -> 7, need_compact == 1)
    cases.push_back({"n8_deep_off_spine", {-1, 0, 1, 2, 1, 0, 5, 6}, {1, 2, 3, 4, 5, 6, 7, 8},
                     {6, 3, 4, 99, 10, 7, 8, 888}, {151645}, 512, 8, 151665});
    // 6. N=8 sibling tie-break: two siblings under root (bi=1 and bi=5) share win_tok=42 -> lowest bi=1 wins!
    cases.push_back({"n8_sibling_tiebreak", {-1, 0, 1, 2, 1, 0, 5, 6}, {10, 42, 100, 101, 200, 42, 300, 301},
                     {42, 100, 101, 777, 999, 300, 301, 888}, {}, 300, 2, 151665});
    // 7. N=8 EOS stop at root BEFORE matching child (child bi=1 HAS win_tok == eos!)
    cases.push_back({"n8_eos_at_root", {-1, 0, 1, 2, 1, 0, 5, 6}, {10, 151645, 30, 40, 50, 60, 70, 80},
                     {151645, 30, 40, 50, 60, 70, 80, 90}, {151643, 151645}, 400, 5, 151665});
    // 8. N=8 EOS stop mid-tree BEFORE matching child (0 -> 5 accepted, pick[5] == eos == win_tok[6] -> stop at n_acc=2!)
    cases.push_back({"n8_eos_mid_tree", {-1, 0, 1, 2, 1, 0, 5, 6}, {10, 20, 30, 40, 50, 60, 151643, 80},
                     {60, 30, 40, 50, 60, 151643, 80, 90}, {151643, 151645, 151646}, 401, 6, 151665});
    // 9. N=12 branching, off-spine path of length 6 (0 -> 1 -> 5 -> 6 -> 10 -> 11)
    cases.push_back({"n12_branch_6",
                     {-1, 0, 1, 2, 3, 1, 5, 6, 0, 8, 6, 10},
                     {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21},
                     {11, 15, 13, 14, 99, 16, 20, 99, 19, 99, 21, 777},
                     {2, 3, 4, 5, 6, 7, 8, 9}, 1024, 12, 151665});
    // 10. N=12 8 stop tokens, hits 8th stop token mid-path
    cases.push_back({"n12_8_stops_hit_last",
                     {-1, 0, 1, 2, 3, 1, 5, 6, 0, 8, 6, 10},
                     {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 900, 21},
                     {11, 15, 13, 14, 99, 16, 900, 99, 19, 99, 21, 777},
                     {100, 200, 300, 400, 500, 600, 700, 900}, 2048, 13, 151665});
    // 11. N=12 pure linear chain > 8 nodes -> MUST cap at n_acc == 8!
    cases.push_back({"n12_max_depth8_cap",
                     {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                     {}, 4096, 20, 151665});
    // 12. N=16 deep branching tree accepting length 8 off-spine (0 -> 2 -> 4 -> 6 -> 8 -> 10 -> 12 -> 14)
    cases.push_back({"n16_offspine_len8",
                     {-1, 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14},
                     {100, 1, 200, 3, 400, 5, 600, 7, 800, 9, 1000, 11, 1200, 13, 1400, 1500},
                     {200, 0, 400, 0, 600, 0, 800, 0, 1000, 0, 1200, 0, 1400, 0, 1500, 9999},
                     {}, 8192, 33, 151665});
    // 13. N=16 wide fanout at root (w0=8) + depth-2 branches
    cases.push_back({"n16_wide_fanout",
                     {-1, 0, 1, 0, 3, 0, 5, 0, 7, 0, 9, 0, 11, 0, 13, 0},
                     {10, 21, 22, 31, 32, 41, 42, 51, 52, 61, 62, 71, 72, 81, 82, 91},
                     {81, 22, 0, 32, 0, 42, 0, 52, 0, 62, 0, 72, 0, 82, 555, 0},
                     {2}, 9000, 34, 151665});
    // 14. N=2 minimal tree, accept 2
    cases.push_back({"n2_accept_2", {-1, 0}, {5, 6}, {6, 7}, {}, 1, 1, 151665});
    // 15. N=2 minimal tree, reject (accept 1)
    cases.push_back({"n2_accept_1", {-1, 0}, {5, 6}, {9, 7}, {}, 1, 1, 151665});

    // 16..27: 12 pseudo-random diverse Tree16 cases (N in {4, 6, 8, 10, 12, 16})
    std::mt19937 rng(20261225u);
    const int ns[12] = {4, 6, 8, 8, 10, 12, 12, 14, 16, 16, 16, 16};
    for (int ci = 0; ci < 12; ++ci) {
        const int n = ns[ci];
        Case c;
        c.name = "rand_tree16";
        c.parents.resize(size_t(n));
        c.parents[0] = -1;
        std::vector<int> dep(size_t(n), 0);
        for (int i = 1; i < n; ++i) {
            // Keep max depth <= 7
            int par = 0;
            for (int tries = 0; tries < 16; ++tries) {
                int cand = int(rng() % uint32_t(i));
                if (dep[size_t(cand)] < 7) {
                    par = cand;
                    break;
                }
            }
            c.parents[size_t(i)] = par;
            dep[size_t(i)] = dep[size_t(par)] + 1;
        }
        c.win_tok.resize(size_t(n));
        c.pick_tok.resize(size_t(n));
        for (int i = 0; i < n; ++i) c.win_tok[size_t(i)] = 100 + int(rng() % 12u);
        for (int i = 0; i < n; ++i) {
            // 70% chance pick matches one of its children, 30% mismatch
            std::vector<int> kids;
            for (int j = i + 1; j < n; ++j) if (c.parents[size_t(j)] == i) kids.push_back(j);
            if (!kids.empty() && (rng() % 10u) < 7u) {
                c.pick_tok[size_t(i)] = c.win_tok[size_t(kids[rng() % kids.size()])];
            } else {
                c.pick_tok[size_t(i)] = 500 + i;
            }
        }
        const int n_st = int(rng() % 4u);
        for (int si = 0; si < n_st; ++si) c.stop_toks.push_back(100 + int(rng() % 12u));
        c.pos0 = int64_t(rng() % 65536u);
        c.epoch = 1 + int32_t(rng() % 50u);
        c.mask_tok = 151665;
        cases.push_back(std::move(c));
    }

    Buffer d_picks(16u * sizeof(p::Likeliest));
    Buffer d_win(16u * sizeof(int32_t));
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    Buffer d_meta(32u * sizeof(int32_t));
    Buffer d_acc(sizeof(p::Q4Tree16AccState));

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        const int t = static_cast<int>(c.parents.size());
        const p::PolyTreeSpec16 tree = make_tree16(c.parents);
        std::vector<p::Likeliest> h_picks(static_cast<size_t>(t));
        for (int i = 0; i < t; ++i) {
            h_picks[size_t(i)].token = c.pick_tok[size_t(i)];
            h_picks[size_t(i)].prob = 0.75f - 0.02f * float(i);
        }
        d_picks.put(h_picks.data(), size_t(t) * sizeof(p::Likeliest));
        d_win.put(c.win_tok.data(), size_t(t) * sizeof(int32_t));
        d_tree.put(&tree, sizeof(tree));

        // Poison output buffers first to prove every word is written.
        std::vector<int32_t> poison_meta(32, -777);
        std::vector<int32_t> poison_acc(16, -888);
        d_meta.put(poison_meta.data(), 32u * sizeof(int32_t));
        d_acc.put(poison_acc.data(), 16u * sizeof(int32_t));

        p::q4_df2_eval_accept_tree16(
            d_picks.as<p::Likeliest>(), d_win.as<int32_t>(), d_tree.as<p::PolyTreeSpec16>(),
            d_meta.as<int32_t>(), d_acc.as<int32_t>(), t, c.pos0, c.epoch, c.mask_tok,
            c.stop_toks.empty() ? nullptr : c.stop_toks.data(), static_cast<int>(c.stop_toks.size()), s);
        ck(g::stream_synchronize(s));

        const auto got_meta = d_meta.read<int32_t>(32);
        const auto got_acc = d_acc.read<int32_t>(16);
        int32_t ref_meta[32] = {};
        int32_t ref_acc[16] = {};
        cpu_eval_accept_tree16(h_picks.data(), c.win_tok.data(), tree, t, c.pos0, c.epoch, c.mask_tok,
                               c.stop_toks.empty() ? nullptr : c.stop_toks.data(),
                               static_cast<int>(c.stop_toks.size()), ref_meta, ref_acc);

        bool ok = true;
        for (int i = 0; i < 16; ++i) {
            if (got_acc[size_t(i)] != ref_acc[i]) {
                std::printf("FAIL eval_accept case %zu (%s) acc[%d]: got %d ref %d\n",
                            ci, c.name, i, got_acc[size_t(i)], ref_acc[i]);
                ok = false;
            }
        }
        for (int i = 0; i < 32; ++i) {
            if (got_meta[size_t(i)] != ref_meta[i]) {
                std::printf("FAIL eval_accept case %zu (%s) meta[%d]: got %d ref %d\n",
                            ci, c.name, i, got_meta[size_t(i)], ref_meta[i]);
                ok = false;
            }
        }
        if (!ok) ++bad;
    }

    std::printf("test_eval_accept_tree16_parity (%zu cases): %s\n", cases.size(), bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3A: q4_compact_rows_f32_dev vs q4_compact_rows_f32 ----
int test_compact_rows_dev_parity(g::Stream s) {
    int bad = 0;
    const size_t row_floats = 5 * 2048;
    const int rows = 16;
    const auto init = values(size_t(rows) * row_floats, 1.0f);

    struct SubCase {
        const char* name;
        int n_keep;
        std::vector<int8_t> idx;
    };
    const std::vector<SubCase> cases = {
        {"root_only_noop", 1, {0}},
        {"linear_noop", 5, {0, 1, 2, 3, 4}},
        {"offspine_compact", 6, {0, 2, 5, 7, 11, 14}},
        {"partial_offspine", 4, {0, 1, 6, 9}},
    };

    Buffer d_acc(sizeof(p::Q4Tree16AccState));
    for (const auto& c : cases) {
        p::Q4CommitPath path{};
        for (int i = 0; i < c.n_keep; ++i) path.idx[i] = c.idx[size_t(i)];
        p::Q4Tree16AccState acc{};
        fill_acc_state(acc, c.n_keep, path);
        d_acc.put(&acc, sizeof(acc));

        Buffer d_ref(init);
        Buffer d_dev(init);
        p::q4_compact_rows_f32(d_ref.as<float>(), row_floats, c.n_keep, path, s);
        p::q4_compact_rows_f32_dev(d_dev.as<float>(), row_floats, d_acc.as<int32_t>(), s);
        ck(g::stream_synchronize(s));

        const auto ref = d_ref.read<float>(init.size());
        const auto got = d_dev.read<float>(init.size());
        if (std::memcmp(ref.data(), got.data(), init.size() * sizeof(float)) != 0) {
            std::printf("FAIL q4_compact_rows_f32_dev (%s): mismatch\n", c.name);
            ++bad;
        }
    }
    std::printf("test_compact_rows_dev_parity: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3B: q4_gdn_commit_all_layers_dev (FP32/BF16, V2/fallback) vs q4_gdn_commit_all_layers ----
int test_gdn_commit_dev_parity(g::Stream s) {
    int bad = 0;
    const int n_layers = 4;
    const int s_dim = 128;
    const int v_heads = 16;
    const int k_heads = 8;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int max_rows = 16;

    const auto past_init = values(size_t(conv_dim) * 3u, 0.5f);
    const auto state_f32_init = values(size_t(v_heads) * s_dim * s_dim, 0.25f);
    std::vector<uint16_t> state_bf16_init(state_f32_init.size());
    for (size_t i = 0; i < state_f32_init.size(); ++i) state_bf16_init[i] = f32_to_bf16(state_f32_init[i]);

    const auto raw_qkv = values(size_t(max_rows) * conv_dim, 0.4f);
    const auto qkv = values(size_t(max_rows) * conv_dim, 0.2f);
    std::vector<float> alpha(size_t(max_rows) * v_heads);
    std::vector<float> beta(size_t(max_rows) * v_heads);
    for (size_t i = 0; i < alpha.size(); ++i) {
        alpha[i] = 0.85f + 0.10f * std::sin(float(i) * 0.21f);
        beta[i] = 0.20f + 0.15f * std::cos(float(i) * 0.31f);
    }

    p::Q4CommitPath path{};
    const int n_keep = 6;
    const int8_t pidx[6] = {0, 2, 5, 7, 10, 14};
    for (int i = 0; i < n_keep; ++i) path.idx[i] = pidx[i];
    p::Q4Tree16AccState acc{};
    fill_acc_state(acc, n_keep, path);
    Buffer d_acc(sizeof(acc));
    d_acc.put(&acc, sizeof(acc));

    for (int bf16_i = 0; bf16_i < 2; ++bf16_i) {
        const bool state_bf16 = (bf16_i != 0);
        const size_t state_bytes = state_bf16 ? state_bf16_init.size() * sizeof(uint16_t)
                                              : state_f32_init.size() * sizeof(float);

        for (int v2_i = 0; v2_i < 2; ++v2_i) {
            const bool try_v2 = (v2_i != 0);

            std::vector<std::unique_ptr<Buffer>> ref_past, ref_state, dev_past, dev_state, bufs_ro;
            std::vector<p::Q4GdnRoLayer> h_ref(static_cast<size_t>(n_layers));
            std::vector<p::Q4GdnRoLayer> h_dev(static_cast<size_t>(n_layers));
            for (int l = 0; l < n_layers; ++l) {
                auto b_raw = std::make_unique<Buffer>(raw_qkv);
                auto b_qkv = std::make_unique<Buffer>(qkv);
                auto b_a = std::make_unique<Buffer>(alpha);
                auto b_b = std::make_unique<Buffer>(beta);
                auto rp = std::make_unique<Buffer>(past_init);
                auto dp = std::make_unique<Buffer>(past_init);
                auto rs = std::make_unique<Buffer>(state_bytes);
                auto ds = std::make_unique<Buffer>(state_bytes);
                if (state_bf16) {
                    rs->put(state_bf16_init.data(), state_bytes);
                    ds->put(state_bf16_init.data(), state_bytes);
                } else {
                    rs->put(state_f32_init.data(), state_bytes);
                    ds->put(state_f32_init.data(), state_bytes);
                }
                h_ref[size_t(l)] = {rp->as<float>(), rs->as<float>(), b_raw->as<float>(), b_qkv->as<float>(),
                                    b_a->as<float>(), b_b->as<float>()};
                h_dev[size_t(l)] = {dp->as<float>(), ds->as<float>(), b_raw->as<float>(), b_qkv->as<float>(),
                                    b_a->as<float>(), b_b->as<float>()};
                ref_past.push_back(std::move(rp));
                ref_state.push_back(std::move(rs));
                dev_past.push_back(std::move(dp));
                dev_state.push_back(std::move(ds));
                bufs_ro.push_back(std::move(b_raw));
                bufs_ro.push_back(std::move(b_qkv));
                bufs_ro.push_back(std::move(b_a));
                bufs_ro.push_back(std::move(b_b));
            }
            Buffer d_ref_tbl(size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
            Buffer d_dev_tbl(size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
            d_ref_tbl.put(h_ref.data(), size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
            d_dev_tbl.put(h_dev.data(), size_t(n_layers) * sizeof(p::Q4GdnRoLayer));

            // Compare host-path commit vs device-path commit (both V2 and fallback!).
            if (try_v2) {
                md::q4_gdn_commit_all_layers_v2_raw(d_ref_tbl.as<p::Q4GdnRoLayer>(), n_layers,
                                                    s_dim, v_heads, k_heads, n_keep, &path, s, state_bf16);
            } else {
                p::q4_gdn_commit_all_layers(d_ref_tbl.as<p::Q4GdnRoLayer>(), n_layers,
                                            s_dim, v_heads, k_heads, n_keep, &path, s, state_bf16);
            }
            md::q4_gdn_commit_all_layers_dev_raw(d_dev_tbl.as<p::Q4GdnRoLayer>(), n_layers,
                                                 s_dim, v_heads, k_heads, d_acc.as<int32_t>(), s,
                                                 try_v2, state_bf16);
            ck(g::stream_synchronize(s));

            float max_past_err = 0.0f;
            float max_state_err = 0.0f;
            for (int l = 0; l < n_layers; ++l) {
                const auto rp = ref_past[size_t(l)]->read<float>(past_init.size());
                const auto dp = dev_past[size_t(l)]->read<float>(past_init.size());
                for (size_t i = 0; i < rp.size(); ++i) {
                    max_past_err = std::max(max_past_err, std::abs(rp[i] - dp[i]));
                }
                if (state_bf16) {
                    const auto rs = ref_state[size_t(l)]->read<uint16_t>(state_bf16_init.size());
                    const auto ds = dev_state[size_t(l)]->read<uint16_t>(state_bf16_init.size());
                    for (size_t i = 0; i < rs.size(); ++i) {
                        max_state_err = std::max(max_state_err, std::abs(bf16_to_f32(rs[i]) - bf16_to_f32(ds[i])));
                    }
                } else {
                    const auto rs = ref_state[size_t(l)]->read<float>(state_f32_init.size());
                    const auto ds = dev_state[size_t(l)]->read<float>(state_f32_init.size());
                    for (size_t i = 0; i < rs.size(); ++i) {
                        max_state_err = std::max(max_state_err, std::abs(rs[i] - ds[i]));
                    }
                }
            }
            const char* tag = state_bf16 ? (try_v2 ? "bf16_v2" : "bf16_fb") : (try_v2 ? "f32_v2" : "f32_fb");
            if (!(max_past_err <= 1e-6f && max_state_err <= 1e-6f)) {
                std::printf("FAIL q4_gdn_commit_all_layers_dev (%s): past_err=%g state_err=%g\n",
                            tag, max_past_err, max_state_err);
                ++bad;
            }
        }
    }
    std::printf("test_gdn_commit_dev_parity: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3C: q4_ple_hist_commit_dev vs q4_ple_hist_commit ----
int test_ple_hist_commit_dev_parity(g::Stream s) {
    int bad = 0;
    const int channels = 2048;
    const int conv_k = 4;
    const int dil = 3;
    const int hlen = (conv_k - 1) * dil;
    const auto ro_in = values(16u * size_t(channels), 1.0f);
    const auto hist_init = values(size_t(channels) * size_t(hlen), 0.7f);
    Buffer d_ro(ro_in);
    Buffer d_acc(sizeof(p::Q4Tree16AccState));

    const std::vector<std::vector<int8_t>> paths = {
        {0},
        {0, 1, 2, 3},
        {0, 3, 7, 11, 15},
        {0, 1, 4, 5, 9, 12, 13, 14},
    };
    for (size_t ci = 0; ci < paths.size(); ++ci) {
        const int n_keep = static_cast<int>(paths[ci].size());
        p::Q4CommitPath path{};
        for (int i = 0; i < n_keep; ++i) path.idx[i] = paths[ci][size_t(i)];
        p::Q4Tree16AccState acc{};
        fill_acc_state(acc, n_keep, path);
        d_acc.put(&acc, sizeof(acc));

        Buffer d_ref(hist_init);
        Buffer d_dev(hist_init);
        p::q4_ple_hist_commit(d_ro.as<float>(), d_ref.as<float>(), channels, conv_k, dil, n_keep, &path, s);
        p::q4_ple_hist_commit_dev(d_ro.as<float>(), d_dev.as<float>(), channels, conv_k, dil,
                                  d_acc.as<int32_t>(), s);
        ck(g::stream_synchronize(s));

        const auto ref = d_ref.read<float>(hist_init.size());
        const auto got = d_dev.read<float>(hist_init.size());
        if (std::memcmp(ref.data(), got.data(), hist_init.size() * sizeof(float)) != 0) {
            std::printf("FAIL q4_ple_hist_commit_dev case %zu: mismatch\n", ci);
            ++bad;
        }
    }
    std::printf("test_ple_hist_commit_dev_parity: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3D: q4_kv_compact_all_layers_dev (FP16, Q8_0, NVFP4, Q4_0) vs q4_kv_compact_all_layers ----
int test_kv_compact_dev_parity(g::Stream s) {
    int bad = 0;
    const int n_layers = 4;
    const int n_kv = 4;
    const int head_dim = 256;
    const size_t stride = size_t(n_kv) * size_t(head_dim);
    const size_t q8_rs = stride;
    const int total_rows = 32;
    const int64_t pos0 = 8;

    std::mt19937 rng(12345u);
    auto make_bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(rng() & 0xFFu);
        return v;
    };

    const std::vector<std::vector<int8_t>> paths = {
        {0, 1, 2, 3},          // need_compact == 0 (early exit)
        {0, 3, 6, 9, 12, 15},  // need_compact == 1 (off-spine)
    };
    Buffer d_acc(sizeof(p::Q4Tree16AccState));

    for (int kv_mode : {0, 1, 2, 3}) {
        const size_t nb = stride / 32u;
        const size_t nvfp4_row_b = size_t(n_kv) * (size_t(head_dim / 2) + size_t(head_dim / 16));
        const size_t pri_bytes = (kv_mode == 0) ? size_t(total_rows) * stride * 2u
                                 : (kv_mode == 2) ? size_t(total_rows) * nvfp4_row_b
                                                  : size_t(total_rows) * q8_rs;
        const size_t aux_bytes = (kv_mode == 1 || kv_mode == 3) ? size_t(total_rows) * nb * 2u : 0u;
        const size_t q4_bytes = (kv_mode == 3) ? size_t(total_rows) * nb * 18u : 0u;

        for (size_t pi = 0; pi < paths.size(); ++pi) {
            const int n_keep = static_cast<int>(paths[pi].size());
            p::Q4CommitPath path{};
            for (int i = 0; i < n_keep; ++i) path.idx[i] = paths[pi][size_t(i)];
            p::Q4Tree16AccState acc{};
            fill_acc_state(acc, n_keep, path);
            d_acc.put(&acc, sizeof(acc));

            std::vector<std::unique_ptr<Buffer>> ref_kp, ref_vp, ref_ka, ref_va, ref_kq, ref_vq;
            std::vector<std::unique_ptr<Buffer>> dev_kp, dev_vp, dev_ka, dev_va, dev_kq, dev_vq;
            std::vector<p::Q4KvCompactLayer> h_ref(static_cast<size_t>(n_layers));
            std::vector<p::Q4KvCompactLayer> h_dev(static_cast<size_t>(n_layers));

            for (int l = 0; l < n_layers; ++l) {
                const auto kp0 = make_bytes(pri_bytes);
                const auto vp0 = make_bytes(pri_bytes);
                auto rkp = std::make_unique<Buffer>(pri_bytes); rkp->put(kp0.data(), pri_bytes);
                auto dkp = std::make_unique<Buffer>(pri_bytes); dkp->put(kp0.data(), pri_bytes);
                auto rvp = std::make_unique<Buffer>(pri_bytes); rvp->put(vp0.data(), pri_bytes);
                auto dvp = std::make_unique<Buffer>(pri_bytes); dvp->put(vp0.data(), pri_bytes);
                h_ref[size_t(l)] = {rkp->ptr, rvp->ptr, nullptr, nullptr, nullptr, nullptr};
                h_dev[size_t(l)] = {dkp->ptr, dvp->ptr, nullptr, nullptr, nullptr, nullptr};
                ref_kp.push_back(std::move(rkp)); dev_kp.push_back(std::move(dkp));
                ref_vp.push_back(std::move(rvp)); dev_vp.push_back(std::move(dvp));

                if (aux_bytes > 0) {
                    const auto ka0 = make_bytes(aux_bytes);
                    const auto va0 = make_bytes(aux_bytes);
                    auto rka = std::make_unique<Buffer>(aux_bytes); rka->put(ka0.data(), aux_bytes);
                    auto dka = std::make_unique<Buffer>(aux_bytes); dka->put(ka0.data(), aux_bytes);
                    auto rva = std::make_unique<Buffer>(aux_bytes); rva->put(va0.data(), aux_bytes);
                    auto dva = std::make_unique<Buffer>(aux_bytes); dva->put(va0.data(), aux_bytes);
                    h_ref[size_t(l)].k_aux = rka->ptr; h_ref[size_t(l)].v_aux = rva->ptr;
                    h_dev[size_t(l)].k_aux = dka->ptr; h_dev[size_t(l)].v_aux = dva->ptr;
                    ref_ka.push_back(std::move(rka)); dev_ka.push_back(std::move(dka));
                    ref_va.push_back(std::move(rva)); dev_va.push_back(std::move(dva));
                }
                if (q4_bytes > 0) {
                    const auto kq0 = make_bytes(q4_bytes);
                    const auto vq0 = make_bytes(q4_bytes);
                    auto rkq = std::make_unique<Buffer>(q4_bytes); rkq->put(kq0.data(), q4_bytes);
                    auto dkq = std::make_unique<Buffer>(q4_bytes); dkq->put(kq0.data(), q4_bytes);
                    auto rvq = std::make_unique<Buffer>(q4_bytes); rvq->put(vq0.data(), q4_bytes);
                    auto dvq = std::make_unique<Buffer>(q4_bytes); dvq->put(vq0.data(), q4_bytes);
                    h_ref[size_t(l)].k_q4 = rkq->ptr; h_ref[size_t(l)].v_q4 = rvq->ptr;
                    h_dev[size_t(l)].k_q4 = dkq->ptr; h_dev[size_t(l)].v_q4 = dvq->ptr;
                    ref_kq.push_back(std::move(rkq)); dev_kq.push_back(std::move(dkq));
                    ref_vq.push_back(std::move(rvq)); dev_vq.push_back(std::move(dvq));
                }
            }

            Buffer d_ref_tbl(size_t(n_layers) * sizeof(p::Q4KvCompactLayer));
            Buffer d_dev_tbl(size_t(n_layers) * sizeof(p::Q4KvCompactLayer));
            d_ref_tbl.put(h_ref.data(), size_t(n_layers) * sizeof(p::Q4KvCompactLayer));
            d_dev_tbl.put(h_dev.data(), size_t(n_layers) * sizeof(p::Q4KvCompactLayer));

            p::q4_kv_compact_all_layers(d_ref_tbl.as<p::Q4KvCompactLayer>(), n_layers, kv_mode,
                                        n_kv, head_dim, q8_rs, pos0, n_keep, path, s, 0);
            p::q4_kv_compact_all_layers_dev(d_dev_tbl.as<p::Q4KvCompactLayer>(), n_layers, kv_mode,
                                            n_kv, head_dim, q8_rs, pos0, d_acc.as<int32_t>(), s, 0);
            ck(g::stream_synchronize(s));

            for (int l = 0; l < n_layers; ++l) {
                auto eq = [](const Buffer& a, const Buffer& b, size_t n) {
                    const auto va = a.read<uint8_t>(n);
                    const auto vb = b.read<uint8_t>(n);
                    return std::memcmp(va.data(), vb.data(), n) == 0;
                };
                bool ok = eq(*ref_kp[size_t(l)], *dev_kp[size_t(l)], pri_bytes) &&
                          eq(*ref_vp[size_t(l)], *dev_vp[size_t(l)], pri_bytes);
                if (aux_bytes > 0) {
                    ok = ok && eq(*ref_ka[size_t(l)], *dev_ka[size_t(l)], aux_bytes) &&
                               eq(*ref_va[size_t(l)], *dev_va[size_t(l)], aux_bytes);
                }
                if (q4_bytes > 0) {
                    ok = ok && eq(*ref_kq[size_t(l)], *dev_kq[size_t(l)], q4_bytes) &&
                               eq(*ref_vq[size_t(l)], *dev_vq[size_t(l)], q4_bytes);
                }
                if (!ok) {
                    std::printf("FAIL q4_kv_compact_all_layers_dev mode=%d path=%zu layer=%d\n", kv_mode, pi, l);
                    ++bad;
                }
            }
        }
    }
    std::printf("test_kv_compact_dev_parity: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3E: q4_tree16_idx_commit_all_layers_dev (10 layers, FP32 & FP16 pool) vs 10x q4_tree16_idx_commit ----
int test_idx_commit_all_layers_dev_parity(g::Stream s) {
    int bad = 0;
    const int n_layers = 10;
    const int idx_dim = 128;
    const int idx_block = 4;
    const int n_rot = 64;
    const float theta_scale = 1.0f / std::log(1000000.0f);
    const float eps = 1e-6f;
    const int max_blocks = 32;
    const int kIdxRawRing = 128;

    p::Q4CommitPath path{};
    const int n_keep = 6;
    const int8_t pidx[6] = {0, 2, 5, 8, 11, 14};
    for (int i = 0; i < n_keep; ++i) path.idx[i] = pidx[i];
    p::Q4Tree16AccState acc{};
    fill_acc_state(acc, n_keep, path);
    Buffer d_acc(sizeof(acc));
    d_acc.put(&acc, sizeof(acc));

    for (int f16_i = 0; f16_i < 2; ++f16_i) {
        const bool pool_f16 = (f16_i != 0);
        const size_t pool_bytes = size_t(max_blocks) * size_t(idx_dim) * (pool_f16 ? 2u : 4u);

        for (int64_t pos0 : {int64_t(2), int64_t(7), int64_t(15)}) {
            const int64_t turn0 = pos0 + 3;
            std::vector<std::unique_ptr<Buffer>> kraw_b, wnorm_b, ref_ring, ref_pool, dev_ring, dev_pool;
            std::vector<p::Q4Tree16IdxCommitLayer> h_dev(static_cast<size_t>(n_layers));

            for (int l = 0; l < n_layers; ++l) {
                auto kraw = values(16u * size_t(idx_dim), 0.5f + 0.05f * float(l));
                auto wnorm = values(size_t(idx_dim), 1.0f + 0.02f * float(l));
                auto ring0 = values(size_t(kIdxRawRing) * size_t(idx_dim), 0.3f + 0.03f * float(l));
                auto bk = std::make_unique<Buffer>(kraw);
                auto bw = std::make_unique<Buffer>(wnorm);
                auto rr = std::make_unique<Buffer>(ring0);
                auto dr = std::make_unique<Buffer>(ring0);
                auto rp = std::make_unique<Buffer>(pool_bytes);
                auto dp = std::make_unique<Buffer>(pool_bytes);
                std::vector<uint8_t> zeros(pool_bytes, 0);
                rp->put(zeros.data(), pool_bytes);
                dp->put(zeros.data(), pool_bytes);

                h_dev[size_t(l)] = {bk->as<float>(), bw->as<float>(), dr->as<float>(), dp->ptr};
                kraw_b.push_back(std::move(bk));
                wnorm_b.push_back(std::move(bw));
                ref_ring.push_back(std::move(rr));
                dev_ring.push_back(std::move(dr));
                ref_pool.push_back(std::move(rp));
                dev_pool.push_back(std::move(dp));
            }

            // Reference: 10 individual host-path dispatches
            for (int l = 0; l < n_layers; ++l) {
                p::q4_tree16_idx_commit(kraw_b[size_t(l)]->as<float>(), wnorm_b[size_t(l)]->as<float>(),
                                        ref_ring[size_t(l)]->as<float>(), ref_pool[size_t(l)]->ptr, pool_f16,
                                        idx_dim, idx_block, n_rot, theta_scale, eps, pos0, turn0,
                                        n_keep, path, s, 0);
            }
            // Device-path: 1 batched dispatch across all 10 layers
            p::q4_tree16_idx_commit_all_layers_dev(h_dev.data(), n_layers, pool_f16, idx_dim, idx_block, n_rot,
                                                   theta_scale, eps, pos0, turn0, d_acc.as<int32_t>(), s, 0);
            ck(g::stream_synchronize(s));

            for (int l = 0; l < n_layers; ++l) {
                const auto rr = ref_ring[size_t(l)]->read<float>(size_t(kIdxRawRing) * size_t(idx_dim));
                const auto dr = dev_ring[size_t(l)]->read<float>(size_t(kIdxRawRing) * size_t(idx_dim));
                if (std::memcmp(rr.data(), dr.data(), rr.size() * sizeof(float)) != 0) {
                    std::printf("FAIL idx_commit_dev ring mismatch pool_f16=%d pos0=%lld layer=%d\n",
                                f16_i, (long long) pos0, l);
                    ++bad;
                }
                const auto rp = ref_pool[size_t(l)]->read<uint8_t>(pool_bytes);
                const auto dp = dev_pool[size_t(l)]->read<uint8_t>(pool_bytes);
                if (std::memcmp(rp.data(), dp.data(), pool_bytes) != 0) {
                    std::printf("FAIL idx_commit_dev pool mismatch pool_f16=%d pos0=%lld layer=%d\n",
                                f16_i, (long long) pos0, l);
                    ++bad;
                }
            }
        }
    }
    std::printf("test_idx_commit_all_layers_dev_parity: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3F: 3x Metal graph / ICB replay with varying GPU-computed d_acc between replays ----
int test_icb_replay_varying_d_acc(g::Stream s) {
    int bad = 0;
    const int n_gdn = 2;
    const int s_dim = 128, v_heads = 8, k_heads = 4;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const size_t tap_floats = 2 * 1024;
    const int ple_ch = 1024, ple_k = 4, ple_dil = 3, ple_hlen = 9;
    const int n_kv_layers = 2, n_kv = 2, head_dim = 256;
    const size_t kv_stride = size_t(n_kv) * size_t(head_dim);
    const int kv_rows = 32;
    const int64_t pos0 = 6;
    const int n_idx = 2, idx_dim = 128, idx_block = 4, n_rot = 64, kIdxRawRing = 128, max_blocks = 16;
    const float theta_scale = 1.0f / std::log(1000000.0f);
    const float eps = 1e-6f;

    // Static buffers reused across 3 graph replays (reset to initial state before each replay).
    const auto tap_init = values(16u * tap_floats, 0.9f);
    const auto past_init = values(size_t(conv_dim) * 3u, 0.4f);
    const auto state_init = values(size_t(v_heads) * s_dim * s_dim, 0.2f);
    const auto raw_qkv = values(16u * conv_dim, 0.3f);
    const auto qkv = values(16u * conv_dim, 0.2f);
    std::vector<float> alpha(16u * v_heads, 0.9f), beta(16u * v_heads, 0.25f);
    const auto ple_ro = values(16u * ple_ch, 0.8f);
    const auto ple_hist_init = values(size_t(ple_ch) * ple_hlen, 0.5f);
    std::vector<uint16_t> kv_init(size_t(kv_rows) * kv_stride);
    for (size_t i = 0; i < kv_init.size(); ++i) kv_init[i] = static_cast<uint16_t>((i * 131u + 7u) & 0xFFFFu);
    const auto idx_kraw = values(16u * idx_dim, 0.6f);
    const auto idx_wnorm = values(size_t(idx_dim), 1.0f);
    const auto idx_ring_init = values(size_t(kIdxRawRing) * idx_dim, 0.25f);
    const std::vector<float> idx_pool_zero(size_t(max_blocks) * idx_dim, 0.0f);

    Buffer d_picks(16u * sizeof(p::Likeliest));
    Buffer d_win(16u * sizeof(int32_t));
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    Buffer d_meta(32u * sizeof(int32_t));
    Buffer d_acc(sizeof(p::Q4Tree16AccState));

    Buffer d_tap_dev(tap_init), d_tap_ref(tap_init);
    Buffer d_ple_ro(ple_ro), d_ple_dev(ple_hist_init), d_ple_ref(ple_hist_init);

    std::vector<std::unique_ptr<Buffer>> g_raw, g_qkv, g_a, g_b, g_dp, g_ds, g_rp, g_rs;
    std::vector<p::Q4GdnRoLayer> hg_dev(n_gdn), hg_ref(n_gdn);
    for (int l = 0; l < n_gdn; ++l) {
        g_raw.push_back(std::make_unique<Buffer>(raw_qkv));
        g_qkv.push_back(std::make_unique<Buffer>(qkv));
        g_a.push_back(std::make_unique<Buffer>(alpha));
        g_b.push_back(std::make_unique<Buffer>(beta));
        g_dp.push_back(std::make_unique<Buffer>(past_init));
        g_ds.push_back(std::make_unique<Buffer>(state_init));
        g_rp.push_back(std::make_unique<Buffer>(past_init));
        g_rs.push_back(std::make_unique<Buffer>(state_init));
        hg_dev[size_t(l)] = {g_dp[size_t(l)]->as<float>(), g_ds[size_t(l)]->as<float>(),
                             g_raw[size_t(l)]->as<float>(), g_qkv[size_t(l)]->as<float>(),
                             g_a[size_t(l)]->as<float>(), g_b[size_t(l)]->as<float>()};
        hg_ref[size_t(l)] = {g_rp[size_t(l)]->as<float>(), g_rs[size_t(l)]->as<float>(),
                             g_raw[size_t(l)]->as<float>(), g_qkv[size_t(l)]->as<float>(),
                             g_a[size_t(l)]->as<float>(), g_b[size_t(l)]->as<float>()};
    }
    Buffer d_gdn_dev_tbl(size_t(n_gdn) * sizeof(p::Q4GdnRoLayer));
    Buffer d_gdn_ref_tbl(size_t(n_gdn) * sizeof(p::Q4GdnRoLayer));
    d_gdn_dev_tbl.put(hg_dev.data(), size_t(n_gdn) * sizeof(p::Q4GdnRoLayer));
    d_gdn_ref_tbl.put(hg_ref.data(), size_t(n_gdn) * sizeof(p::Q4GdnRoLayer));

    std::vector<std::unique_ptr<Buffer>> kv_dk, kv_dv, kv_rk, kv_rv;
    std::vector<p::Q4KvCompactLayer> hk_dev(n_kv_layers), hk_ref(n_kv_layers);
    for (int l = 0; l < n_kv_layers; ++l) {
        kv_dk.push_back(std::make_unique<Buffer>(kv_init.size() * 2u));
        kv_dv.push_back(std::make_unique<Buffer>(kv_init.size() * 2u));
        kv_rk.push_back(std::make_unique<Buffer>(kv_init.size() * 2u));
        kv_rv.push_back(std::make_unique<Buffer>(kv_init.size() * 2u));
        hk_dev[size_t(l)] = {kv_dk[size_t(l)]->ptr, kv_dv[size_t(l)]->ptr, nullptr, nullptr, nullptr, nullptr};
        hk_ref[size_t(l)] = {kv_rk[size_t(l)]->ptr, kv_rv[size_t(l)]->ptr, nullptr, nullptr, nullptr, nullptr};
    }
    Buffer d_kv_dev_tbl(size_t(n_kv_layers) * sizeof(p::Q4KvCompactLayer));
    Buffer d_kv_ref_tbl(size_t(n_kv_layers) * sizeof(p::Q4KvCompactLayer));
    d_kv_dev_tbl.put(hk_dev.data(), size_t(n_kv_layers) * sizeof(p::Q4KvCompactLayer));
    d_kv_ref_tbl.put(hk_ref.data(), size_t(n_kv_layers) * sizeof(p::Q4KvCompactLayer));

    std::vector<std::unique_ptr<Buffer>> ix_k, ix_w, ix_dr, ix_dp, ix_rr, ix_rp;
    std::vector<p::Q4Tree16IdxCommitLayer> hi_dev(n_idx);
    for (int l = 0; l < n_idx; ++l) {
        ix_k.push_back(std::make_unique<Buffer>(idx_kraw));
        ix_w.push_back(std::make_unique<Buffer>(idx_wnorm));
        ix_dr.push_back(std::make_unique<Buffer>(idx_ring_init));
        ix_dp.push_back(std::make_unique<Buffer>(idx_pool_zero));
        ix_rr.push_back(std::make_unique<Buffer>(idx_ring_init));
        ix_rp.push_back(std::make_unique<Buffer>(idx_pool_zero));
        hi_dev[size_t(l)] = {ix_k[size_t(l)]->as<float>(), ix_w[size_t(l)]->as<float>(),
                             ix_dr[size_t(l)]->as<float>(), ix_dp[size_t(l)]->ptr};
    }

    // Capture the device-driven commit graph ONCE!
    ck(g::begin_capture(s));
    p::q4_compact_rows_f32_dev(d_tap_dev.as<float>(), tap_floats, d_acc.as<int32_t>(), s);
    {
        g::metal::ParallelScope par(s, true);
        p::q4_gdn_commit_all_layers_dev(d_gdn_dev_tbl.as<p::Q4GdnRoLayer>(), n_gdn, s_dim, v_heads, k_heads,
                                        d_acc.as<int32_t>(), s, false);
        p::q4_ple_hist_commit_dev(d_ple_ro.as<float>(), d_ple_dev.as<float>(), ple_ch, ple_k, ple_dil,
                                  d_acc.as<int32_t>(), s);
        p::q4_kv_compact_all_layers_dev(d_kv_dev_tbl.as<p::Q4KvCompactLayer>(), n_kv_layers, 0, n_kv, head_dim,
                                        0, pos0, d_acc.as<int32_t>(), s, 0);
        p::q4_tree16_idx_commit_all_layers_dev(hi_dev.data(), n_idx, false, idx_dim, idx_block, n_rot,
                                               theta_scale, eps, pos0, pos0, d_acc.as<int32_t>(), s, 0);
    }
    g::Graph gr = nullptr;
    ck(g::end_capture(s, &gr));
    g::GraphExec gx = nullptr;
    ck(g::graph_instantiate(&gx, gr));
    ck(g::graph_destroy(gr));

    // 3 replays with 3 completely different GPU-computed acceptance paths on the SAME captured graph!
    const p::PolyTreeSpec16 tree = make_tree16({-1, 0, 1, 2, 3, 1, 5, 6, 0, 8, 6, 10});
    d_tree.put(&tree, sizeof(tree));
    const std::vector<int32_t> win_tok = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    d_win.put(win_tok.data(), win_tok.size() * sizeof(int32_t));

    struct ReplaySpec {
        const char* name;
        std::vector<int32_t> picks;
    };
    const std::vector<ReplaySpec> replays = {
        // Replay 1: root-only (n_acc = 1, need_compact = 0)
        {"replay1_root_only", {999, 12, 13, 14, 0, 16, 20, 0, 19, 0, 21, 0}},
        // Replay 2: deep off-spine (0 -> 1 -> 5 -> 6 -> 10 -> 11, n_acc = 6, need_compact = 1)
        {"replay2_off_spine_6", {11, 15, 13, 14, 0, 16, 20, 0, 19, 0, 21, 777}},
        // Replay 3: linear spine (0 -> 1 -> 2 -> 3 -> 4, n_acc = 5, need_compact = 0)
        {"replay3_linear_5", {11, 12, 13, 14, 888, 16, 20, 0, 19, 0, 21, 0}},
    };

    for (const auto& rep : replays) {
        // Reset all mutable state buffers to identical initial contents.
        d_tap_dev.put(tap_init.data(), tap_init.size() * 4u);
        d_tap_ref.put(tap_init.data(), tap_init.size() * 4u);
        d_ple_dev.put(ple_hist_init.data(), ple_hist_init.size() * 4u);
        d_ple_ref.put(ple_hist_init.data(), ple_hist_init.size() * 4u);
        for (int l = 0; l < n_gdn; ++l) {
            g_dp[size_t(l)]->put(past_init.data(), past_init.size() * 4u);
            g_rp[size_t(l)]->put(past_init.data(), past_init.size() * 4u);
            g_ds[size_t(l)]->put(state_init.data(), state_init.size() * 4u);
            g_rs[size_t(l)]->put(state_init.data(), state_init.size() * 4u);
        }
        for (int l = 0; l < n_kv_layers; ++l) {
            kv_dk[size_t(l)]->put(kv_init.data(), kv_init.size() * 2u);
            kv_dv[size_t(l)]->put(kv_init.data(), kv_init.size() * 2u);
            kv_rk[size_t(l)]->put(kv_init.data(), kv_init.size() * 2u);
            kv_rv[size_t(l)]->put(kv_init.data(), kv_init.size() * 2u);
        }
        for (int l = 0; l < n_idx; ++l) {
            ix_dr[size_t(l)]->put(idx_ring_init.data(), idx_ring_init.size() * 4u);
            ix_rr[size_t(l)]->put(idx_ring_init.data(), idx_ring_init.size() * 4u);
            ix_dp[size_t(l)]->put(idx_pool_zero.data(), idx_pool_zero.size() * 4u);
            ix_rp[size_t(l)]->put(idx_pool_zero.data(), idx_pool_zero.size() * 4u);
        }

        std::vector<p::Likeliest> hp(12);
        for (int i = 0; i < 12; ++i) hp[size_t(i)] = {rep.picks[size_t(i)], 0.8f};
        d_picks.put(hp.data(), hp.size() * sizeof(p::Likeliest));

        // GPU side: eval_accept_tree16 -> replay captured graph!
        p::q4_df2_eval_accept_tree16(d_picks.as<p::Likeliest>(), d_win.as<int32_t>(),
                                     d_tree.as<p::PolyTreeSpec16>(), d_meta.as<int32_t>(),
                                     d_acc.as<int32_t>(), 12, pos0, 1, 151665, nullptr, 0, s);
        ck(g::graph_launch(gx, s));
        ck(g::stream_synchronize(s));

        // Compute CPU reference path and run host-path reference commits.
        int32_t ref_meta[32] = {}, ref_acc[16] = {};
        cpu_eval_accept_tree16(hp.data(), win_tok.data(), tree, 12, pos0, 1, 151665, nullptr, 0,
                               ref_meta, ref_acc);
        const int n_keep = ref_acc[2];
        const uint64_t plo = uint64_t(uint32_t(ref_acc[4])) | (uint64_t(uint32_t(ref_acc[5])) << 32);
        p::Q4CommitPath path{};
        for (int i = 0; i < n_keep; ++i) path.idx[i] = static_cast<int8_t>((plo >> (i * 8)) & 0xFFu);

        p::q4_compact_rows_f32(d_tap_ref.as<float>(), tap_floats, n_keep, path, s);
        p::q4_gdn_commit_all_layers(d_gdn_ref_tbl.as<p::Q4GdnRoLayer>(), n_gdn, s_dim, v_heads, k_heads,
                                    n_keep, &path, s, false);
        p::q4_ple_hist_commit(d_ple_ro.as<float>(), d_ple_ref.as<float>(), ple_ch, ple_k, ple_dil, n_keep, &path, s);
        p::q4_kv_compact_all_layers(d_kv_ref_tbl.as<p::Q4KvCompactLayer>(), n_kv_layers, 0, n_kv, head_dim,
                                    0, pos0, n_keep, path, s, 0);
        for (int l = 0; l < n_idx; ++l) {
            p::q4_tree16_idx_commit(ix_k[size_t(l)]->as<float>(), ix_w[size_t(l)]->as<float>(),
                                    ix_rr[size_t(l)]->as<float>(), ix_rp[size_t(l)]->ptr, false,
                                    idx_dim, idx_block, n_rot, theta_scale, eps, pos0, pos0, n_keep, path, s, 0);
        }
        ck(g::stream_synchronize(s));

        auto eq_f = [](const Buffer& a, const Buffer& b, size_t n, float tol = 1e-6f) {
            const auto va = a.read<float>(n);
            const auto vb = b.read<float>(n);
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(va[i]) || std::abs(va[i] - vb[i]) > tol) return false;
            }
            return true;
        };
        bool ok = eq_f(d_tap_dev, d_tap_ref, tap_init.size(), 0.0f) &&
                  eq_f(d_ple_dev, d_ple_ref, ple_hist_init.size(), 0.0f);
        for (int l = 0; l < n_gdn; ++l) {
            ok = ok && eq_f(*g_dp[size_t(l)], *g_rp[size_t(l)], past_init.size(), 1e-6f) &&
                       eq_f(*g_ds[size_t(l)], *g_rs[size_t(l)], state_init.size(), 1e-6f);
        }
        for (int l = 0; l < n_kv_layers; ++l) {
            const auto ak = kv_dk[size_t(l)]->read<uint16_t>(kv_init.size());
            const auto bk = kv_rk[size_t(l)]->read<uint16_t>(kv_init.size());
            const auto av = kv_dv[size_t(l)]->read<uint16_t>(kv_init.size());
            const auto bv = kv_rv[size_t(l)]->read<uint16_t>(kv_init.size());
            ok = ok && (ak == bk) && (av == bv);
        }
        for (int l = 0; l < n_idx; ++l) {
            ok = ok && eq_f(*ix_dr[size_t(l)], *ix_rr[size_t(l)], idx_ring_init.size(), 0.0f) &&
                       eq_f(*ix_dp[size_t(l)], *ix_rp[size_t(l)], idx_pool_zero.size(), 1e-6f);
        }
        if (!ok) {
            std::printf("FAIL test_icb_replay_varying_d_acc (%s)\n", rep.name);
            ++bad;
        }
    }

    ck(g::graph_exec_destroy(gx));
    std::printf("test_icb_replay_varying_d_acc: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3G: Multi-idx_block cache isolation (idx_block=4 & idx_block=8 interleaved, 0 thrash) ----
int test_idx_commit_multi_block_cache_parity(g::Stream s) {
    int bad = 0;
    const int idx_dim = 128;
    const int n_rot = 64;
    const float theta_scale = 1.0f / std::log(1000000.0f);
    const float eps = 1e-6f;
    const int max_blocks = 32;
    const int kIdxRawRing = 128;

    struct Group {
        int idx_block = 0;
        int n_layers = 0;
        std::vector<std::unique_ptr<Buffer>> kraw_b, wnorm_b, ref_ring, ref_pool, dev_ring, dev_pool;
        std::vector<p::Q4Tree16IdxCommitLayer> h_dev;
        std::vector<std::vector<float>> ring_init;
    };

    auto make_group = [&](int idx_block, int n_layers, float seed) {
        Group grp;
        grp.idx_block = idx_block;
        grp.n_layers = n_layers;
        grp.h_dev.resize(static_cast<size_t>(n_layers));
        const size_t pool_floats = size_t(max_blocks) * size_t(idx_dim);
        const std::vector<float> pool_zero(pool_floats, 0.0f);
        for (int l = 0; l < n_layers; ++l) {
            auto kraw = values(16u * size_t(idx_dim), seed + 0.07f * float(l));
            auto wnorm = values(size_t(idx_dim), 1.0f + 0.03f * float(l));
            auto ring0 = values(size_t(kIdxRawRing) * size_t(idx_dim), seed + 0.11f * float(l));
            grp.ring_init.push_back(ring0);
            auto bk = std::make_unique<Buffer>(kraw);
            auto bw = std::make_unique<Buffer>(wnorm);
            auto rr = std::make_unique<Buffer>(ring0);
            auto dr = std::make_unique<Buffer>(ring0);
            auto rp = std::make_unique<Buffer>(pool_zero);
            auto dp = std::make_unique<Buffer>(pool_zero);
            grp.h_dev[size_t(l)] = {bk->as<float>(), bw->as<float>(), dr->as<float>(), dp->ptr};
            grp.kraw_b.push_back(std::move(bk));
            grp.wnorm_b.push_back(std::move(bw));
            grp.ref_ring.push_back(std::move(rr));
            grp.dev_ring.push_back(std::move(dr));
            grp.ref_pool.push_back(std::move(rp));
            grp.dev_pool.push_back(std::move(dp));
        }
        return grp;
    };

    Group g4 = make_group(4, 2, 0.4f);
    Group g8 = make_group(8, 2, 0.8f);

    // Pre-warm both per-idx_block caches outside ParallelScope.
    p::q4_tree16_idx_commit_all_layers_dev_prepare(g4.h_dev.data(), g4.n_layers, g4.idx_block, s);
    p::q4_tree16_idx_commit_all_layers_dev_prepare(g8.h_dev.data(), g8.n_layers, g8.idx_block, s);
    const uint64_t misses_after_prepare = md::q4_tree16_idx_commit_cache_misses_for_test();

    const int n_keep = 5;
    p::Q4CommitPath path{};
    const int8_t pidx[5] = {0, 2, 5, 9, 13};
    for (int i = 0; i < n_keep; ++i) path.idx[i] = pidx[i];
    p::Q4Tree16AccState acc{};
    fill_acc_state(acc, n_keep, path);
    Buffer d_acc(sizeof(acc));
    d_acc.put(&acc, sizeof(acc));

    const size_t pool_floats = size_t(max_blocks) * size_t(idx_dim);
    const std::vector<float> pool_zero(pool_floats, 0.0f);

    // Interleave idx_block=4 and idx_block=8 across 3 rounds inside ParallelScope.
    for (int round = 0; round < 3; ++round) {
        const int64_t pos0 = 3 + round * 5;
        const int64_t turn0 = pos0 + 2;
        for (Group* grp : {&g4, &g8}) {
            for (int l = 0; l < grp->n_layers; ++l) {
                grp->ref_ring[size_t(l)]->put(grp->ring_init[size_t(l)].data(),
                                              grp->ring_init[size_t(l)].size() * 4u);
                grp->dev_ring[size_t(l)]->put(grp->ring_init[size_t(l)].data(),
                                              grp->ring_init[size_t(l)].size() * 4u);
                grp->ref_pool[size_t(l)]->put(pool_zero.data(), pool_floats * 4u);
                grp->dev_pool[size_t(l)]->put(pool_zero.data(), pool_floats * 4u);
            }
        }
        {
            g::metal::ParallelScope par(s, true);
            p::q4_tree16_idx_commit_all_layers_dev(g4.h_dev.data(), g4.n_layers, false, idx_dim, g4.idx_block,
                                                   n_rot, theta_scale, eps, pos0, turn0, d_acc.as<int32_t>(), s, 0);
            p::q4_tree16_idx_commit_all_layers_dev(g8.h_dev.data(), g8.n_layers, false, idx_dim, g8.idx_block,
                                                   n_rot, theta_scale, eps, pos0, turn0, d_acc.as<int32_t>(), s, 0);
        }
        for (Group* grp : {&g4, &g8}) {
            for (int l = 0; l < grp->n_layers; ++l) {
                p::q4_tree16_idx_commit(grp->kraw_b[size_t(l)]->as<float>(), grp->wnorm_b[size_t(l)]->as<float>(),
                                        grp->ref_ring[size_t(l)]->as<float>(), grp->ref_pool[size_t(l)]->ptr, false,
                                        idx_dim, grp->idx_block, n_rot, theta_scale, eps, pos0, turn0,
                                        n_keep, path, s, 0);
            }
        }
        ck(g::stream_synchronize(s));

        for (Group* grp : {&g4, &g8}) {
            for (int l = 0; l < grp->n_layers; ++l) {
                const auto rr = grp->ref_ring[size_t(l)]->read<float>(size_t(kIdxRawRing) * size_t(idx_dim));
                const auto dr = grp->dev_ring[size_t(l)]->read<float>(size_t(kIdxRawRing) * size_t(idx_dim));
                if (std::memcmp(rr.data(), dr.data(), rr.size() * 4u) != 0) {
                    std::printf("FAIL multi_block ring mismatch idx_block=%d round=%d layer=%d\n",
                                grp->idx_block, round, l);
                    ++bad;
                }
                const auto rp = grp->ref_pool[size_t(l)]->read<float>(pool_floats);
                const auto dp = grp->dev_pool[size_t(l)]->read<float>(pool_floats);
                if (std::memcmp(rp.data(), dp.data(), rp.size() * 4u) != 0) {
                    std::printf("FAIL multi_block pool mismatch idx_block=%d round=%d layer=%d\n",
                                grp->idx_block, round, l);
                    ++bad;
                }
            }
        }
    }

    const uint64_t misses_after_runs = md::q4_tree16_idx_commit_cache_misses_for_test();
    if (misses_after_runs != misses_after_prepare) {
        std::printf("FAIL multi_block cache thrash: misses before=%llu after=%llu\n",
                    (unsigned long long) misses_after_prepare, (unsigned long long) misses_after_runs);
        ++bad;
    }
    std::printf("test_idx_commit_multi_block_cache_parity: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// ---- Test 3H: Hostile d_acc[2] clamp safety (99 -> 16, -5 -> 0 no-op across all *_dev kernels) ----
int test_hostile_n_keep_clamp(g::Stream s) {
    int bad = 0;
    // Construct valid non-trivial ascending 16-entry path (indices 0..15, path[step] >= step).
    p::Q4CommitPath path16{};
    const int8_t p16[16] = {0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15};
    for (int i = 0; i < 16; ++i) path16.idx[i] = p16[i];

    p::Q4Tree16AccState acc_16{};
    fill_acc_state(acc_16, 16, path16);
    acc_16.need_compact = 1;

    p::Q4Tree16AccState acc_99 = acc_16;
    acc_99.n_acc = 99;
    acc_99.need_compact = 1;

    p::Q4Tree16AccState acc_neg = acc_16;
    acc_neg.n_acc = -5;
    acc_neg.need_compact = 1;

    Buffer d_acc_16(sizeof(acc_16)), d_acc_99(sizeof(acc_99)), d_acc_neg(sizeof(acc_neg));
    d_acc_16.put(&acc_16, sizeof(acc_16));
    d_acc_99.put(&acc_99, sizeof(acc_99));
    d_acc_neg.put(&acc_neg, sizeof(acc_neg));

    // 1. q4_compact_rows_f32_dev
    {
        const size_t row_floats = 1024;
        const auto init = values(16u * row_floats, 0.7f);
        Buffer b16(init), b99(init), bneg(init);
        p::q4_compact_rows_f32_dev(b16.as<float>(), row_floats, d_acc_16.as<int32_t>(), s);
        p::q4_compact_rows_f32_dev(b99.as<float>(), row_floats, d_acc_99.as<int32_t>(), s);
        p::q4_compact_rows_f32_dev(bneg.as<float>(), row_floats, d_acc_neg.as<int32_t>(), s);
        ck(g::stream_synchronize(s));
        const auto v16 = b16.read<float>(init.size());
        const auto v99 = b99.read<float>(init.size());
        const auto vneg = bneg.read<float>(init.size());
        if (std::memcmp(v16.data(), v99.data(), init.size() * 4u) != 0) {
            std::printf("FAIL hostile clamp: compact_rows acc=99 != acc=16\n");
            ++bad;
        }
        if (std::memcmp(init.data(), vneg.data(), init.size() * 4u) != 0) {
            std::printf("FAIL hostile clamp: compact_rows acc=-5 modified buffer\n");
            ++bad;
        }
    }

    // 2. q4_gdn_commit_all_layers_dev_raw (V2 & fallback, FP32 & BF16)
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const size_t past_n = size_t(conv_dim) * 3u;
        const size_t st_n = size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
        const auto past0 = values(past_n, 0.5f);
        const auto st0_f32 = values(st_n, 0.25f);
        std::vector<uint16_t> st0_bf16(st_n);
        for (size_t i = 0; i < st_n; ++i) st0_bf16[i] = f32_to_bf16(st0_f32[i]);
        const auto raw_qkv = values(16u * size_t(conv_dim), 0.3f);
        const auto qkv = values(16u * size_t(conv_dim), 0.2f);
        const std::vector<float> alpha(16u * size_t(v_heads), 0.9f);
        const std::vector<float> beta(16u * size_t(v_heads), 0.2f);

        Buffer b_raw(raw_qkv), b_qkv(qkv), b_a(alpha), b_b(beta);
        for (int v2_i = 0; v2_i < 2; ++v2_i) {
            for (int bf_i = 0; bf_i < 2; ++bf_i) {
                const bool try_v2 = (v2_i != 0);
                const bool state_bf16 = (bf_i != 0);
                const size_t st_bytes = st_n * (state_bf16 ? 2u : 4u);
                Buffer p16_b(past0), p99_b(past0), pneg_b(past0);
                Buffer s16_b(st_bytes), s99_b(st_bytes), sneg_b(st_bytes);
                if (state_bf16) {
                    s16_b.put(st0_bf16.data(), st_bytes);
                    s99_b.put(st0_bf16.data(), st_bytes);
                    sneg_b.put(st0_bf16.data(), st_bytes);
                } else {
                    s16_b.put(st0_f32.data(), st_bytes);
                    s99_b.put(st0_f32.data(), st_bytes);
                    sneg_b.put(st0_f32.data(), st_bytes);
                }
                p::Q4GdnRoLayer l16{p16_b.as<float>(), s16_b.as<float>(), b_raw.as<float>(),
                                    b_qkv.as<float>(), b_a.as<float>(), b_b.as<float>()};
                p::Q4GdnRoLayer l99{p99_b.as<float>(), s99_b.as<float>(), b_raw.as<float>(),
                                    b_qkv.as<float>(), b_a.as<float>(), b_b.as<float>()};
                p::Q4GdnRoLayer lneg{pneg_b.as<float>(), sneg_b.as<float>(), b_raw.as<float>(),
                                     b_qkv.as<float>(), b_a.as<float>(), b_b.as<float>()};
                Buffer t16(sizeof(l16)), t99(sizeof(l99)), tneg(sizeof(lneg));
                t16.put(&l16, sizeof(l16));
                t99.put(&l99, sizeof(l99));
                tneg.put(&lneg, sizeof(lneg));

                md::q4_gdn_commit_all_layers_dev_raw(t16.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads,
                                                     d_acc_16.as<int32_t>(), s, try_v2, state_bf16);
                md::q4_gdn_commit_all_layers_dev_raw(t99.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads,
                                                     d_acc_99.as<int32_t>(), s, try_v2, state_bf16);
                md::q4_gdn_commit_all_layers_dev_raw(tneg.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads,
                                                     d_acc_neg.as<int32_t>(), s, try_v2, state_bf16);
                ck(g::stream_synchronize(s));

                const auto vp16 = p16_b.read<float>(past_n);
                const auto vp99 = p99_b.read<float>(past_n);
                const auto vpneg = pneg_b.read<float>(past_n);
                const auto vs16 = s16_b.read<uint8_t>(st_bytes);
                const auto vs99 = s99_b.read<uint8_t>(st_bytes);
                const auto vsneg = sneg_b.read<uint8_t>(st_bytes);
                if (std::memcmp(vp16.data(), vp99.data(), past_n * 4u) != 0 ||
                    std::memcmp(vs16.data(), vs99.data(), st_bytes) != 0) {
                    std::printf("FAIL hostile clamp: gdn v2=%d bf16=%d acc=99 != acc=16\n", v2_i, bf_i);
                    ++bad;
                }
                const void* st0_ptr = state_bf16 ? static_cast<const void*>(st0_bf16.data())
                                                 : static_cast<const void*>(st0_f32.data());
                if (std::memcmp(past0.data(), vpneg.data(), past_n * 4u) != 0 ||
                    std::memcmp(st0_ptr, vsneg.data(), st_bytes) != 0) {
                    std::printf("FAIL hostile clamp: gdn v2=%d bf16=%d acc=-5 modified state\n", v2_i, bf_i);
                    ++bad;
                }
            }
        }
    }

    // 3. q4_ple_hist_commit_dev
    {
        const int ch = 1024, k = 4, dil = 3, hlen = 9;
        const auto ro = values(16u * size_t(ch), 0.6f);
        const auto h0 = values(size_t(ch) * size_t(hlen), 0.4f);
        Buffer bro(ro), h16(h0), h99(h0), hneg(h0);
        p::q4_ple_hist_commit_dev(bro.as<float>(), h16.as<float>(), ch, k, dil, d_acc_16.as<int32_t>(), s);
        p::q4_ple_hist_commit_dev(bro.as<float>(), h99.as<float>(), ch, k, dil, d_acc_99.as<int32_t>(), s);
        p::q4_ple_hist_commit_dev(bro.as<float>(), hneg.as<float>(), ch, k, dil, d_acc_neg.as<int32_t>(), s);
        ck(g::stream_synchronize(s));
        const auto v16 = h16.read<float>(h0.size());
        const auto v99 = h99.read<float>(h0.size());
        const auto vneg = hneg.read<float>(h0.size());
        if (std::memcmp(v16.data(), v99.data(), h0.size() * 4u) != 0) {
            std::printf("FAIL hostile clamp: ple_hist acc=99 != acc=16\n");
            ++bad;
        }
        if (std::memcmp(h0.data(), vneg.data(), h0.size() * 4u) != 0) {
            std::printf("FAIL hostile clamp: ple_hist acc=-5 modified buffer\n");
            ++bad;
        }
    }

    // 4. q4_kv_compact_all_layers_dev (FP16)
    {
        const int n_kv = 2, head_dim = 256, kv_rows = 32;
        const int64_t pos0 = 4;
        const size_t n_u16 = size_t(kv_rows) * size_t(n_kv) * size_t(head_dim);
        std::vector<uint16_t> kv0(n_u16);
        for (size_t i = 0; i < n_u16; ++i) kv0[i] = static_cast<uint16_t>((i * 97u + 13u) & 0xFFFFu);
        Buffer k16(n_u16 * 2u), v16(n_u16 * 2u), k99(n_u16 * 2u), v99(n_u16 * 2u), kneg(n_u16 * 2u), vneg(n_u16 * 2u);
        k16.put(kv0.data(), n_u16 * 2u); v16.put(kv0.data(), n_u16 * 2u);
        k99.put(kv0.data(), n_u16 * 2u); v99.put(kv0.data(), n_u16 * 2u);
        kneg.put(kv0.data(), n_u16 * 2u); vneg.put(kv0.data(), n_u16 * 2u);
        p::Q4KvCompactLayer l16{k16.ptr, v16.ptr, nullptr, nullptr, nullptr, nullptr};
        p::Q4KvCompactLayer l99{k99.ptr, v99.ptr, nullptr, nullptr, nullptr, nullptr};
        p::Q4KvCompactLayer lneg{kneg.ptr, vneg.ptr, nullptr, nullptr, nullptr, nullptr};
        Buffer t16(sizeof(l16)), t99(sizeof(l99)), tneg(sizeof(lneg));
        t16.put(&l16, sizeof(l16)); t99.put(&l99, sizeof(l99)); tneg.put(&lneg, sizeof(lneg));
        p::q4_kv_compact_all_layers_dev(t16.as<p::Q4KvCompactLayer>(), 1, 0, n_kv, head_dim, 0, pos0,
                                        d_acc_16.as<int32_t>(), s, 0);
        p::q4_kv_compact_all_layers_dev(t99.as<p::Q4KvCompactLayer>(), 1, 0, n_kv, head_dim, 0, pos0,
                                        d_acc_99.as<int32_t>(), s, 0);
        p::q4_kv_compact_all_layers_dev(tneg.as<p::Q4KvCompactLayer>(), 1, 0, n_kv, head_dim, 0, pos0,
                                        d_acc_neg.as<int32_t>(), s, 0);
        ck(g::stream_synchronize(s));
        if (k16.read<uint16_t>(n_u16) != k99.read<uint16_t>(n_u16) ||
            v16.read<uint16_t>(n_u16) != v99.read<uint16_t>(n_u16)) {
            std::printf("FAIL hostile clamp: kv_compact acc=99 != acc=16\n");
            ++bad;
        }
        if (kneg.read<uint16_t>(n_u16) != kv0 || vneg.read<uint16_t>(n_u16) != kv0) {
            std::printf("FAIL hostile clamp: kv_compact acc=-5 modified buffer\n");
            ++bad;
        }
    }

    // 5. q4_tree16_idx_commit_all_layers_dev
    {
        const int idx_dim = 128, idx_block = 4, n_rot = 64, kIdxRawRing = 128, max_blocks = 32;
        const float theta_scale = 1.0f / std::log(1000000.0f);
        const float eps = 1e-6f;
        const int64_t pos0 = 4, turn0 = 6;
        const auto kraw = values(16u * size_t(idx_dim), 0.5f);
        const auto wnorm = values(size_t(idx_dim), 1.0f);
        const auto ring0 = values(size_t(kIdxRawRing) * size_t(idx_dim), 0.2f);
        const std::vector<float> pool0(size_t(max_blocks) * size_t(idx_dim), 0.0f);
        Buffer bk(kraw), bw(wnorm), r16(ring0), r99(ring0), rneg(ring0), p16_b(pool0), p99_b(pool0), pneg_b(pool0);
        p::Q4Tree16IdxCommitLayer l16{bk.as<float>(), bw.as<float>(), r16.as<float>(), p16_b.ptr};
        p::Q4Tree16IdxCommitLayer l99{bk.as<float>(), bw.as<float>(), r99.as<float>(), p99_b.ptr};
        p::Q4Tree16IdxCommitLayer lneg{bk.as<float>(), bw.as<float>(), rneg.as<float>(), pneg_b.ptr};
        p::q4_tree16_idx_commit_all_layers_dev(&l16, 1, false, idx_dim, idx_block, n_rot, theta_scale, eps,
                                               pos0, turn0, d_acc_16.as<int32_t>(), s, 0);
        p::q4_tree16_idx_commit_all_layers_dev(&l99, 1, false, idx_dim, idx_block, n_rot, theta_scale, eps,
                                               pos0, turn0, d_acc_99.as<int32_t>(), s, 0);
        p::q4_tree16_idx_commit_all_layers_dev(&lneg, 1, false, idx_dim, idx_block, n_rot, theta_scale, eps,
                                               pos0, turn0, d_acc_neg.as<int32_t>(), s, 0);
        ck(g::stream_synchronize(s));
        const auto vr16 = r16.read<float>(ring0.size());
        const auto vr99 = r99.read<float>(ring0.size());
        const auto vrneg = rneg.read<float>(ring0.size());
        const auto vp16 = p16_b.read<float>(pool0.size());
        const auto vp99 = p99_b.read<float>(pool0.size());
        const auto vpneg = pneg_b.read<float>(pool0.size());
        if (std::memcmp(vr16.data(), vr99.data(), ring0.size() * 4u) != 0 ||
            std::memcmp(vp16.data(), vp99.data(), pool0.size() * 4u) != 0) {
            std::printf("FAIL hostile clamp: idx_commit acc=99 != acc=16\n");
            ++bad;
        }
        if (std::memcmp(ring0.data(), vrneg.data(), ring0.size() * 4u) != 0 ||
            std::memcmp(pool0.data(), vpneg.data(), pool0.size() * 4u) != 0) {
            std::printf("FAIL hostile clamp: idx_commit acc=-5 modified buffer\n");
            ++bad;
        }
    }

    std::printf("test_hostile_n_keep_clamp: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_policy_default_off();
    bad += test_eval_accept_tree16_parity(s);
    bad += test_compact_rows_dev_parity(s);
    bad += test_gdn_commit_dev_parity(s);
    bad += test_ple_hist_commit_dev_parity(s);
    bad += test_kv_compact_dev_parity(s);
    bad += test_idx_commit_all_layers_dev_parity(s);
    bad += test_icb_replay_varying_d_acc(s);
    bad += test_idx_commit_multi_block_cache_parity(s);
    bad += test_hostile_n_keep_clamp(s);
    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL poly_tree16_fuse_next_parity tests PASSED\n");
        return 0;
    }
    std::printf("FAILED poly_tree16_fuse_next_parity (%d failures)\n", bad);
    return 1;
}
