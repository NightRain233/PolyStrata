// src/poly/cuda_elastic_evict_policy_test.cpp - Host unit tests for cuda_elastic_evict_policy.hpp
// and Qwen4 arena GR/GDN/awork scratch layout invariants.
#include "cuda_elastic_evict_policy.hpp"
#include "q35_scratch_arena.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using strata::poly::CudaElasticEvictDecision;
using strata::poly::Qwen4CudaScratchTrimDecision;
using strata::poly::Qwen4CudaScratchTrimInputs;
using strata::poly::cuda_elastic_evict_policy;
using strata::poly::cuda_elastic_keep_prompt_trim;
using strata::poly::cuda_elastic_stay_call_major;
using strata::poly::qwen4_cuda_scratch_trim_policy;

int g_checks = 0;
int g_failed = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

constexpr Qwen4CudaScratchTrimInputs base_qwen4_cuda_trim(int buf_rows) noexcept {
    Qwen4CudaScratchTrimInputs in{};
    in.is_cuda_native = true;
    in.sm80_plus = true;
    in.buf_rows = buf_rows;
    in.stage_rows = 32;
    in.dump = false;
    in.gdn_prompt_enabled = true;
    in.all_gdn_blocks_fused = true;
    in.s_dim = 128;
    in.k_heads = 16;
    in.v_heads = 32;
    in.batch = 0;
    in.window = 2;
    in.two_scratch = true;
    in.gdn_state_bf16 = false;
    in.snap_f32 = true;
    in.multi_seg_attn_enabled = true;
    in.fattn_enabled = true;
    in.kv_ring_active = false;
    in.basinkv_on = false;
    in.nvfp4_kv = false;
    in.head_dim = 256;
    in.n_head = 16;
    in.n_kv = 2;
    return in;
}

// Compile-time checks for core predicates.
static_assert(cuda_elastic_evict_policy(true, true, true, true, 10454, 10496, true).draft_evict_first);
static_assert(cuda_elastic_evict_policy(true, true, true, true, 10454, 10496, true).suppress_transient_ranker);
static_assert(!cuda_elastic_evict_policy(false, true, true, true, 10454, 10496, true).draft_evict_first);
static_assert(!cuda_elastic_evict_policy(true, false, true, true, 10454, 10496, true).draft_evict_first);
static_assert(!cuda_elastic_evict_policy(true, true, false, true, 10454, 10496, true).draft_evict_first);
static_assert(!cuda_elastic_evict_policy(true, true, true, false, 900, 1000, false).draft_evict_first);
static_assert(cuda_elastic_evict_policy(true, true, true, false, 900, 1000, false).suppress_transient_ranker);
static_assert(!cuda_elastic_evict_policy(true, true, true, true, 899, 1000, false).suppress_transient_ranker);

static_assert(cuda_elastic_stay_call_major(true, true, false, true, 10240, 10496));
static_assert(cuda_elastic_stay_call_major(true, true, false, false, 900, 1000));
static_assert(!cuda_elastic_stay_call_major(true, true, false, false, 899, 1000));
static_assert(!cuda_elastic_stay_call_major(true, true, true, true, 10240, 10496));
static_assert(!cuda_elastic_stay_call_major(true, false, false, false, 950, 1000));
static_assert(!cuda_elastic_stay_call_major(false, true, false, true, 10240, 10496));

static_assert(cuda_elastic_keep_prompt_trim(true, false, false, false));
static_assert(cuda_elastic_keep_prompt_trim(false, true, true, true));
static_assert(!cuda_elastic_keep_prompt_trim(false, true, true, false));
static_assert(!cuda_elastic_keep_prompt_trim(false, true, false, true));
static_assert(!cuda_elastic_keep_prompt_trim(false, false, true, true));

static_assert(qwen4_cuda_scratch_trim_policy(base_qwen4_cuda_trim(2048)).omit_gdn_split_bufs);
static_assert(qwen4_cuda_scratch_trim_policy(base_qwen4_cuda_trim(2048)).omit_awork);

void test_evict_and_residency_policies() {
    // 0.4% eviction of blk.40 on 41-layer Qwen4-35B (10496 total, 10240 trunk, 42 evicted from blk.40).
    {
        const CudaElasticEvictDecision d =
            cuda_elastic_evict_policy(true, true, true, true, 10454, 10496, true);
        expect(d.draft_evict_first, "evict: draft_evict_first ON during resident-started CUDA read()");
        expect(d.suppress_transient_ranker, "evict: suppress_transient_ranker ON while trunk all cached");
    }
    // All 256 blk.40 experts evicted, trunk still 100% resident (10240/10496 = 97.6%).
    {
        const CudaElasticEvictDecision d =
            cuda_elastic_evict_policy(true, true, true, true, 10240, 10496, true);
        expect(d.draft_evict_first && d.suppress_transient_ranker,
               "evict: full blk.40 eviction still keeps draft_evict_first & suppresses transient ranker");
        expect(cuda_elastic_keep_prompt_trim(false, true, true, true),
               "keep_prompt_trim: true when only blk.40 evicted");
        expect(cuda_elastic_stay_call_major(true, true, false, true, 10240, 10496),
               "stay_call_major: true when trunk resident and cuda_agg off");
    }
    // Trunk loses 1 expert (10239/10496 = 97.5% >= 90%): prompt trim must fail-closed, call-major & ranker hold.
    {
        expect(!cuda_elastic_keep_prompt_trim(false, true, true, false),
               "keep_prompt_trim: false as soon as any trunk expert is evicted");
        expect(cuda_elastic_stay_call_major(true, true, false, false, 10239, 10496),
               "stay_call_major: true at 97.5% resident-started when cuda_agg off");
        const CudaElasticEvictDecision d =
            cuda_elastic_evict_policy(true, true, true, true, 10239, 10496, false);
        expect(d.suppress_transient_ranker, "evict: suppress_transient_ranker holds at >=90%");
    }
    // Boundary around 90% (900/1000 vs 899/1000) and overflow-safe int64 math.
    {
        expect(cuda_elastic_stay_call_major(true, true, false, false, 900, 1000),
               "stay_call_major: exact 90.0% stays call-major");
        expect(!cuda_elastic_stay_call_major(true, true, false, false, 899, 1000),
               "stay_call_major: 89.9% exits call-major");
        expect(!cuda_elastic_evict_policy(true, true, true, true, 899, 1000, false).suppress_transient_ranker,
               "evict: 89.9% without trunk_all_cached does not suppress ranker");
        expect(cuda_elastic_stay_call_major(true, true, false, false, 300000000, 333333333),
               "stay_call_major: int64 multiply avoids 32-bit overflow");
        expect(!cuda_elastic_stay_call_major(true, true, false, false, 0, 0),
               "stay_call_major: total_experts==0 returns false");
        expect(!cuda_elastic_evict_policy(true, true, true, true, 0, 0, false).suppress_transient_ranker,
               "evict: total_experts==0 without trunk_all_cached does not suppress ranker");
    }
    // Partial-cache GPUs (4060 Ti 16G / 5060 8G): started_all_cached == false, trunk_all_cached == false.
    {
        expect(!cuda_elastic_stay_call_major(true, false, false, false, 7000, 10496),
               "partial-cache GPU: never forces call-major");
        expect(!cuda_elastic_stay_call_major(true, false, true, false, 7000, 10496),
               "partial-cache GPU with cuda_agg: never forces call-major");
        const CudaElasticEvictDecision d =
            cuda_elastic_evict_policy(true, false, true, true, 7000, 10496, false);
        expect(!d.draft_evict_first && !d.suppress_transient_ranker,
               "partial-cache GPU: eviction policy stays inactive");
    }
    // Shrink-cache ordering check: draft_evict_first strictly ranks trunk above blk.40 regardless of prior/recent.
    {
        struct Held { float recent; int64_t prior; int il; int e; bool trunk; };
        const auto make_more = [](bool draft_first) {
            return [draft_first](const Held& a, const Held& b) {
                if (draft_first && a.trunk != b.trunk) return a.trunk > b.trunk;
                return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
            };
        };
        const Held trunk_cold{0.0f, 1, 12, 5, true};
        const Held draft_hot{99.0f, 100000, 40, 0, false};
        const auto more_on = make_more(true);
        expect(more_on(trunk_cold, draft_hot), "shrink_cache order: trunk beats hot blk.40 when draft_evict_first=true");
        expect(!more_on(draft_hot, trunk_cold), "shrink_cache order: asymmetric");
        expect(!more_on(trunk_cold, trunk_cold), "shrink_cache order: irreflexive");
        std::vector<Held> low = {trunk_cold, draft_hot};
        std::sort(low.begin(), low.end(), [&](const Held& a, const Held& b) { return more_on(b, a); });
        expect(!low.front().trunk, "shrink_cache low[]: blk.40 sacrificed first");
        const auto more_off = make_more(false);
        expect(more_off(draft_hot, trunk_cold), "shrink_cache order: baseline preserves recent/prior when off");
    }
}

void test_qwen4_scratch_trim_policy() {
    // Solo PB=1024, 2048, 3072, 32.
    for (int pb : {32, 1024, 2048, 3072}) {
        const Qwen4CudaScratchTrimDecision d = qwen4_cuda_scratch_trim_policy(base_qwen4_cuda_trim(pb));
        expect(d.omit_gdn_split_bufs && d.omit_awork, "scratch_trim: solo Qwen4 SM80+ omits both proj_/z_ and awork_");
    }
    // --batch 8 with snap_f32 && multi_seg_attn_enabled.
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.batch = 8;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && d.omit_awork, "scratch_trim: --batch 8 with F32 snap & multi_seg omits both");
    }
    // Solo DFlash2 (--window 16..31 with exact two_scratch_==true).
    for (int win : {16, 31}) {
        auto in = base_qwen4_cuda_trim(2048);
        in.window = win;
        in.two_scratch = true;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && d.omit_awork,
               "scratch_trim: window=16..31 with two_scratch=true omits both");
    }
    // Larger Qwen4 variant (v_heads=48, GQA 16: n_head=32, n_kv=2).
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.v_heads = 48;
        in.n_head = 32;
        in.n_kv = 2;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && d.omit_awork, "scratch_trim: v_heads=48 and GQA 16 omits both");
    }
    // Negative cases: non-CUDA, Turing, buf_rows < 32, dump.
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.is_cuda_native = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && !d.omit_awork, "scratch_trim: non-CUDA (Metal/HIP/SYCL) omits neither");
    }
    {
        auto in = base_qwen4_cuda_trim(31);
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && !d.omit_awork, "scratch_trim: buf_rows < kStageRows omits neither");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.dump = true;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && !d.omit_awork, "scratch_trim: --dump omits neither");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.sm80_plus = false;
        in.fattn_enabled = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && !d.omit_awork, "scratch_trim: Turing sm_75 omits neither");
    }
    // Negative cases for omit_gdn_split_bufs only (omit_awork stays true).
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.gdn_prompt_enabled = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && d.omit_awork, "scratch_trim: gdn_prompt_enabled=false keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.all_gdn_blocks_fused = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && d.omit_awork, "scratch_trim: unfused GDN block keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.s_dim = 64;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs, "scratch_trim: s_dim!=128 keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.k_heads = 8;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs, "scratch_trim: k_heads!=16 keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.v_heads = 64;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs, "scratch_trim: v_heads!=32/48 keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.batch = 8;
        in.snap_f32 = false;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs,
               "scratch_trim: batch>0 with --snap-dtype fp16/bf16 keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.batch = 8;
        in.multi_seg_attn_enabled = false;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs,
               "scratch_trim: batch>0 without multi_seg keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.batch = 64;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs,
               "scratch_trim: batch>=64 (exceeds Q4GdnSegs::kMax) keeps proj_/z_");
    }
    for (int win : {16, 31}) {
        auto in = base_qwen4_cuda_trim(2048);
        in.window = win;
        in.two_scratch = false;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs,
               "scratch_trim: window=16..31 with two_scratch=false (e.g. --no-gpu-experts) keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.window = 16;
        in.batch = 8;
        in.two_scratch = false;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs,
               "scratch_trim: window>=16 with batch>0 and two_scratch=false keeps proj_/z_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.gdn_state_bf16 = true;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(!d.omit_gdn_split_bufs && d.omit_awork,
               "scratch_trim: gdn_state_bf16=true keeps proj_/z_ (fail-closed if ensure_gdn_mma_f32_s OOMs)");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.window = 32;
        in.two_scratch = true;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_gdn_split_bufs,
               "scratch_trim: window>=kStageRows keeps proj_/z_");
    }
    // Negative cases for omit_awork only.
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.fattn_enabled = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && !d.omit_awork, "scratch_trim: fattn_enabled=false keeps awork_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.kv_ring_active = true;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && !d.omit_awork,
               "scratch_trim: !nvfp4_kv && kv_ring_active (--kv-resident -> attn_piece) keeps awork_");
    }
    // BasinKV calls attn_piece() -> attend_batch(..., awork_, ...) even when kv_ring_active==false or nvfp4_kv==true.
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.basinkv_on = true;
        in.nvfp4_kv = true;
        in.fattn_enabled = true;
        in.kv_ring_active = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && !d.omit_awork,
               "scratch_trim: basinkv_on=true forces omit_awork=false even with nvfp4_kv & fattn_enabled");
    }
    // --kv nvfp4 --kv-block-cache (!basinkv_on && nvfp4_kv && kv_ring_active): attn_stream_dense never calls attend_batch.
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.basinkv_on = false;
        in.nvfp4_kv = true;
        in.kv_ring_active = true;
        in.fattn_enabled = false;
        const auto d = qwen4_cuda_scratch_trim_policy(in);
        expect(d.omit_gdn_split_bufs && d.omit_awork,
               "scratch_trim: !basinkv_on && nvfp4_kv && kv_ring_active omits awork_ even without fattn");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.head_dim = 128;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_awork, "scratch_trim: head_dim!=256 keeps awork_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.n_head = 8;
        in.n_kv = 2;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_awork, "scratch_trim: GQA ratio 4 keeps awork_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.n_head = 17;
        in.n_kv = 2;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_awork, "scratch_trim: non-divisible n_head%n_kv keeps awork_");
    }
    {
        auto in = base_qwen4_cuda_trim(2048);
        in.n_kv = 0;
        expect(!qwen4_cuda_scratch_trim_policy(in).omit_awork, "scratch_trim: n_kv==0 keeps awork_");
    }
}

void test_gr_tmp_alignment_and_vram_savings() {
    constexpr size_t hc = 4, n_embd = 2048, hc_dim = hc * n_embd, hc_lr = 256;
    constexpr size_t conv_dim = 8192, d_inner = 4096, v_heads = 32;
    constexpr size_t n_head = 16, n_kv = 2, head_dim = 256;
    constexpr size_t idx_heads = 4, idx_dim = 128, qsa_sel_cap = 2048;

    // Alignment and non-overlap across decode and prefill row counts.
    for (size_t n : {size_t(1), size_t(31), size_t(32), size_t(1024), size_t(2048), size_t(3072)}) {
        for (bool alloc_gr_up : {false, true}) {
            const std::array<size_t, 6> gr_tmp = {
                std::max<size_t>(n, 2) * hc_dim,
                n * (hc_lr + hc),
                n * hc_lr,
                alloc_gr_up ? n * hc : 0,
                alloc_gr_up ? (n * hc_lr + 1) / 2 : 0,
                alloc_gr_up ? (hc_dim * hc_lr + 1) / 2 : 0,
            };
            std::array<size_t, 6> gr_at{};
            const size_t total = poly_scratch::offsets(gr_tmp, gr_at);
            for (size_t i = 0; i < gr_tmp.size(); ++i) {
                expect((gr_at[i] & 63u) == 0u, "gr_tmp: every slot offset is 64-float (256B -> 16B) aligned");
                if (i + 1 < gr_tmp.size()) {
                    expect(gr_at[i] + gr_tmp[i] <= gr_at[i + 1], "gr_tmp: adjacent slots never overlap");
                } else {
                    expect(gr_at[i] + gr_tmp[i] <= total, "gr_tmp: last slot fits within total");
                }
            }
        }
    }

    // Verify exact VRAM savings for Qwen4-35B-A3B at PB=1024, 2048, 3072.
    const auto compute_saved_mib = [&](size_t n) -> double {
        const size_t heads = n * n_head * head_dim;
        const size_t kv = n * n_kv * head_dim;
        const size_t idx_q_sz = n * idx_heads * idx_dim;
        const size_t idx_k_sz = n * idx_dim;
        const size_t sel_sz = n * qsa_sel_cap;
        const std::array<size_t, 6> gr_tmp = {
            std::max<size_t>(n, 2) * hc_dim, n * (hc_lr + hc), n * hc_lr,
            n * hc, (n * hc_lr + 1) / 2, (hc_dim * hc_lr + 1) / 2,
        };
        std::array<size_t, 6> gr_at{};
        const size_t gr_total = poly_scratch::offsets(gr_tmp, gr_at);
        const std::array<size_t, 8> rec_old = {
            n * (conv_dim + d_inner), n * conv_dim, n * conv_dim, n * d_inner,
            n * (2 * v_heads), n * v_heads, n * v_heads, n * d_inner,
        };
        const std::array<size_t, 8> rec_new = {
            n * (conv_dim + d_inner), 0, n * conv_dim, 0,
            n * (2 * v_heads), n * v_heads, n * v_heads, n * d_inner,
        };
        const std::array<size_t, 12> att_old = {
            2 * heads, heads, kv, kv, kv, heads,
            heads + heads / 2 + 1 + 3 * n * n_head,
            idx_q_sz, idx_q_sz, idx_k_sz, sel_sz, n,
        };
        const std::array<size_t, 12> att_new = {
            2 * heads, heads, kv, kv, kv, heads, 0,
            idx_q_sz, idx_q_sz, idx_k_sz, sel_sz, n,
        };
        const size_t old_floats = gr_total + poly_scratch::plan(rec_old, att_old).total;
        const size_t new_floats = std::max(poly_scratch::plan(rec_new, att_new).total, gr_total);
        return static_cast<double>((old_floats - new_floats) * sizeof(float)) / (1024.0 * 1024.0);
    };

    const double save_1024 = compute_saved_mib(1024);
    const double save_2048 = compute_saved_mib(2048);
    const double save_3072 = compute_saved_mib(3072);
    expect(save_1024 >= 84.0 && save_1024 <= 88.0, "vram savings @ PB=1024 is ~85-86 MiB");
    expect(save_2048 >= 167.0 && save_2048 <= 171.0, "vram savings @ PB=2048 is ~169 MiB");
    expect(save_3072 >= 250.0 && save_3072 <= 255.0, "vram savings @ PB=3072 is ~252 MiB");
}

}  // namespace

int main() {
    test_evict_and_residency_policies();
    test_qwen4_scratch_trim_policy();
    test_gr_tmp_alignment_and_vram_savings();
    std::printf("poly_cuda_elastic_evict_policy_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
