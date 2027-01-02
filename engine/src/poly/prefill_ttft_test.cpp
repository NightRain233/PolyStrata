#include "engine.hpp"
#include "mmq.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "temp_mmap_buf.hpp"
#if defined(STRATA_GPU_METAL)
#include "sampler.hpp"
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/gr_mpp_i8.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/moe_mpp_a10.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include <unistd.h>
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

using strata::poly::Engine;
using strata::poly::Layer;
using strata::poly::Workers;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "prefill_ttft_test FAILED: %s\n", what);
        std::exit(1);
    }
}

class PrefillTestEngine final : public Engine {
public:
    PrefillTestEngine() {
        n_expert_ = 8;
        n_used_ = 4;
        n_moe_ = 1;
        cached_ = 2;
        layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].moe_cache = true;
        layers_[0].slot.assign(8, nullptr);
        dummy_vram_.assign(2, 1);
        layers_[0].slot[0] = &dummy_vram_[0];
        layers_[0].slot[1] = &dummy_vram_[1];
    }

    void set_opts(float pbias, int pbias_max, float skip_w, float pf_skip_w, bool tail_renorm) {
        opt_.prefill_cache_bias = pbias;
        opt_.prefill_cache_bias_max = pbias_max;
        opt_.skip_weight = skip_w;
        opt_.prefill_skip_weight = pf_skip_w;
        opt_.tail_renorm = tail_renorm;
    }
    void set_all_cached(bool v) { cached_ = v ? n_expert_ : 2; }
    void set_block_pass(bool v) { block_pass_ = v; }
    void set_in_step(bool v) { in_step_ = v; }

    void set_prefill_prefetch(bool v) { opt_.prefill_prefetch = v; }
    void set_cache_bias_from_rank(int k) { opt_.cache_bias_from_rank = k; }
    void set_stage_ahead(int v) { opt_.stage_ahead = v; }
    void set_shared_ahead(bool v) { shared_ahead_ = v; }
    void set_host_pages_dropped(bool v) { host_pages_dropped_.store(v, std::memory_order_relaxed); }
    void set_stage_uncached(bool v) { stage_uncached_ = v; }
    void set_kept(std::vector<uint8_t> v) { kept_ = std::move(v); }
    bool test_stage_expert_uncached(int il, size_t e) const noexcept { return stage_expert_uncached(il, e); }

    bool test_pbias_active(int n) const { return prefill_bias_active(n); }
    bool test_moe_rows_ahead(int n) const { return moe_rows_ahead(n); }
    bool test_read_cross_layer_prefetch(int all) const { return read_cross_layer_prefetch(all); }
    void call_prefetch_layer(int il) const { prefetch_layer_cold_experts(il); }
    static int test_adaptive_swap_trade_cap(int base_cap, std::optional<uint64_t> avail_bytes,
                                            uint64_t min_free_bytes, int in_flight = 0) noexcept {
        return adaptive_swap_trade_cap(base_cap, avail_bytes, min_free_bytes, in_flight);
    }
    void set_pos_and_max_context(int64_t pos, int max_ctx) {
        pos_ = pos;
        opt_.max_context = max_ctx;
    }
    int test_room(int n) const { return room(n); }
    int test_room_key(int n) const { return room_key(n); }
    void set_draft_state(bool draft, float boost, bool explicit_boost, int expert_cap = -1) {
        draft_ = draft;
        opt_.draft_cache_boost = boost;
        opt_.draft_cache_boost_explicit = explicit_boost;
        expert_cap_ = expert_cap;
    }
    float test_effective_draft_cache_boost() const noexcept { return effective_draft_cache_boost(); }

    void test_pool_read_fused_and_unfused_parity() {
        namespace fs = std::filesystem;
        const fs::path tmp = fs::temp_directory_path() / "polystrata_prefill_ttft_pool_read_test.bin";
        struct Cleanup {
            fs::path p;
            ~Cleanup() {
                std::error_code ec;
                fs::remove(p, ec);
            }
        } cleanup{tmp};

        constexpr int ne = 4;
        constexpr size_t gu = 192;
        constexpr size_t u_same = 192;
        constexpr size_t u_mixed = 128;
        constexpr size_t dn = 160;
        // Build a synthetic file holding:
        //   [0 .. fused_gu_end): fused gate|up (4 experts * (192 + 192) = 1536 bytes)
        //   [off_gate ..):       unfused gate  (4 experts * 192 = 768 bytes)
        //   [off_up ..):         unfused up    (4 experts * 192 = 768 bytes)
        //   [off_up_mix ..):     mixed up      (4 experts * 128 = 512 bytes)
        //   [off_down ..):       down          (4 experts * 160 = 640 bytes)
        const size_t off_fused = 0;
        const size_t off_gate = off_fused + (size_t) ne * (gu + u_same);
        const size_t off_up = off_gate + (size_t) ne * gu;
        const size_t off_up_mix = off_up + (size_t) ne * u_same;
        const size_t off_down = off_up_mix + (size_t) ne * u_mixed;
        const size_t total = off_down + (size_t) ne * dn;

        std::vector<uint8_t> backing(total, 0);
        for (int e = 0; e < ne; ++e) {
            for (size_t i = 0; i < gu; ++i) {
                const uint8_t b = (uint8_t) ((e * 37 + i * 3 + 11) & 0xFF);
                backing[off_fused + (size_t) e * (gu + u_same) + i] = b;
                backing[off_gate + (size_t) e * gu + i] = b;
            }
            for (size_t i = 0; i < u_same; ++i) {
                const uint8_t b = (uint8_t) ((e * 53 + i * 5 + 29) & 0xFF);
                backing[off_fused + (size_t) e * (gu + u_same) + gu + i] = b;
                backing[off_up + (size_t) e * u_same + i] = b;
            }
            for (size_t i = 0; i < u_mixed; ++i) {
                backing[off_up_mix + (size_t) e * u_mixed + i] = (uint8_t) ((e * 71 + i * 7 + 43) & 0xFF);
            }
            for (size_t i = 0; i < dn; ++i) {
                backing[off_down + (size_t) e * dn + i] = (uint8_t) ((e * 97 + i * 11 + 61) & 0xFF);
            }
        }
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(backing.data()), (std::streamsize) backing.size());
            require(out.good(), "failed to write temp backing file for pool_read parity test");
        }

        views_.clear();
        views_.push_back(FileView{backing.data(), backing.size(), tmp.string()});
        const size_t slot_sz = gu + u_same + dn;
        std::vector<uint8_t> pool_buf(2 * slot_sz, 0xA5);
        pool_base_ = pool_buf.data();
        pool_sizes_.assign(1, PoolSize{slot_sz, 0, 0, 2, 0, 0, 0});
        pool_uncached_ = false;

        Layer L_fused{};
        L_fused.exp_gate = backing.data() + off_fused;
        L_fused.exp_up = L_fused.exp_gate + gu;
        L_fused.exp_down = backing.data() + off_down;
        L_fused.gu_bytes = gu;
        L_fused.u_bytes = u_same;
        L_fused.d_bytes = dn;
        L_fused.gu_stride = gu + u_same;
        L_fused.u_stride = gu + u_same;
        require(L_fused.fused_gate_up(), "fused gate+up layer must report fused_gate_up() == true");

        Layer L_unfused{};
        L_unfused.exp_gate = backing.data() + off_gate;
        L_unfused.exp_up = backing.data() + off_up;
        L_unfused.exp_down = backing.data() + off_down;
        L_unfused.gu_bytes = gu;
        L_unfused.u_bytes = u_same;
        L_unfused.d_bytes = dn;
        L_unfused.gu_stride = gu;
        L_unfused.u_stride = u_same;
        require(!L_unfused.fused_gate_up(), "unfused gate+up layer must report fused_gate_up() == false");

        for (size_t e : {size_t(0), size_t(1), size_t(3)}) {
            std::fill(pool_buf.begin(), pool_buf.end(), 0xCC);
            PoolRead r_fused{e, 0, false};
            PoolRead r_unfused{e, 1, false};
            pool_read(L_fused, r_fused);
            pool_read(L_unfused, r_unfused);
            require(r_fused.ok && r_unfused.ok, "pool_read must succeed for both fused and unfused layouts");
            require(std::memcmp(pool_buf.data(), pool_buf.data() + slot_sz, slot_sz) == 0,
                    "fused pool_read must be bit-identical to unfused pool_read");
        }

        // Mixed-size unfused layout (u_bytes != gu_bytes, u_stride != gu_stride)
        Layer L_mixed{};
        L_mixed.exp_gate = backing.data() + off_gate;
        L_mixed.exp_up = backing.data() + off_up_mix;
        L_mixed.exp_down = backing.data() + off_down;
        L_mixed.gu_bytes = gu;
        L_mixed.u_bytes = u_mixed;
        L_mixed.d_bytes = dn;
        L_mixed.gu_stride = gu;
        L_mixed.u_stride = u_mixed;
        require(!L_mixed.fused_gate_up(), "mixed gate+up layer must report fused_gate_up() == false");
        {
            std::fill(pool_buf.begin(), pool_buf.end(), 0x5A);
            PoolRead r_mix{2, 0, false};
            pool_read(L_mixed, r_mix);
            require(r_mix.ok, "mixed pool_read must succeed");
            require(std::memcmp(pool_buf.data(), backing.data() + off_gate + 2 * gu, gu) == 0,
                    "mixed pool_read gate bytes mismatch");
            require(std::memcmp(pool_buf.data() + gu, backing.data() + off_up_mix + 2 * u_mixed, u_mixed) == 0,
                    "mixed pool_read up bytes mismatch");
            require(std::memcmp(pool_buf.data() + gu + u_mixed, backing.data() + off_down + 2 * dn, dn) == 0,
                    "mixed pool_read down bytes mismatch");
        }

        // Guard edge cases for fused_gate_up(): adjacent 1-expert unfused (gu_stride < gu2()), null, zero bytes
        Layer L_adj = L_unfused;
        L_adj.exp_up = L_adj.exp_gate + L_adj.gu_bytes;   // adjacent in memory, but gu_stride == gu_bytes < gu2()
        require(!L_adj.fused_gate_up(), "adjacent unfused layout with gu_stride < gu2() must not fuse");
        Layer L_null = L_fused;
        L_null.exp_gate = nullptr;
        require(!L_null.fused_gate_up(), "null exp_gate must not fuse");
        Layer L_zero = L_fused;
        L_zero.gu_bytes = 0;
        require(!L_zero.fused_gate_up(), "zero gu_bytes must not fuse");

        pool_base_ = nullptr;
        pool_sizes_.clear();
        views_.clear();
    }

    void test_async_rank_prefix_monotonicity_and_validation() {
        const auto pairs_bit_equal = [](const std::vector<SwapPair>& a, const std::vector<SwapPair>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].in_il != b[i].in_il || a[i].in_e != b[i].in_e || a[i].out_il != b[i].out_il ||
                    a[i].out_e != b[i].out_e)
                    return false;
                if (std::memcmp(&a[i].gain, &b[i].gain, sizeof(float)) != 0) return false;
            }
            return true;
        };
        const auto build_resident = [&]() {
            const size_t ne = (size_t) n_expert_;
            std::vector<uint8_t> res(layers_.size() * ne, 0);
            for (size_t il = 0; il < layers_.size(); ++il) {
                if (layers_[il].trade < 0) continue;
                for (size_t e = 0; e < ne; ++e)
                    if (layers_[il].slot[e]) res[il * ne + e] = 1;
            }
            return res;
        };

        // Scenario A: deterministic multi-trade setup with Phase 1 (cand), Phase 2 (once), prior ties,
        // skipped trade=-1 layer, and boosted draft layer (blk.40) crossing thresholds.
        {
            stop_async_ranker();
            n_layer_ = 4;
            draft_ = true;
            n_expert_ = 32;
            n_moe_ = 5;
            n_trade_ = 3;
            n_swap_ = 8;
            warm_trades_ = 8;
            async_swap_ = true;
            freeze_experts_ = false;
            card_far_ = false;
            opt_.draft_cache_boost = 2.0f;
            opt_.draft_cache_boost_explicit = true;
            expert_cap_ = -1;
            async_rank_hits_ = 0;
            async_rank_misses_ = 0;

            const size_t nl = 6;   // layers 0..3 trunk, layer 4 draft (blk.40), layer 5 skipped (trade=-1)
            const size_t ne = (size_t) n_expert_;
            layers_.assign(nl, Layer{});
            dummy_vram_.assign(nl * ne, 1);
            cached_ = 0;
            const int trades[nl] = {0, 0, 1, 1, 2, -1};
            for (size_t il = 0; il < nl; ++il) {
                layers_[il].moe = (il != 5);
                layers_[il].moe_cache = (il != 5);
                layers_[il].trade = trades[il];
                layers_[il].slot.assign(ne, nullptr);
                if (trades[il] >= 0) {
                    // First 10 experts resident per tradeable layer (cold victims), rest non-resident.
                    for (size_t e = 0; e < 10; ++e) {
                        layers_[il].slot[e] = &dummy_vram_[il * ne + e];
                        ++cached_;
                    }
                }
            }
            recent_.assign(nl * ne, 0.f);
            prior_.assign(nl * ne, 0);
            coming_.assign(nl * ne, 0);
            use_.assign(nl * ne, 0);

            // Keep 2 victims per layer warm so only the coldest victims are picked, and add prior ties.
            for (size_t il = 0; il < 5; ++il) {
                recent_[il * ne + 0] = 0.0f;
                prior_[il * ne + 0] = 50;
                recent_[il * ne + 1] = 0.0f;
                prior_[il * ne + 1] = 10;   // colder prior tie-breaker
                recent_[il * ne + 2] = 0.1f;
                prior_[il * ne + 2] = 5;
                recent_[il * ne + 3] = 0.2f;
                prior_[il * ne + 3] = 5;
                for (size_t e = 4; e < 10; ++e) recent_[il * ne + e] = 10.0f;
            }
            // Phase 1 (cand, r >= kSwapMin=3.0 after decay) candidates (exactly 3 eligible pairs across trades 0, 1, 2):
            // Note written=2 with swap_half=64 -> keep = exp2(-2/64) ~= 0.97857.
            recent_[0 * ne + 10] = 8.0f;    // trade 0 cand #1
            prior_[0 * ne + 10] = 100;
            recent_[1 * ne + 11] = 8.0f;    // trade 0 tie on recent, higher prior -> picked before (0, 10)
            prior_[1 * ne + 11] = 200;
            recent_[4 * ne + 12] = 2.0f;    // layer 4 (draft, trade 2): 2.0 * 0.97857 * 2.0 = 3.914 >= kSwapMin!
            prior_[4 * ne + 12] = 30;
            // Phase 2 (once, 1.0 <= r < kSwapMin after decay) candidates across trades 0, 1, 2 (6 eligible):
            recent_[0 * ne + 15] = 2.4f;    // trade 0 once
            recent_[1 * ne + 16] = 2.2f;    // trade 0 once
            recent_[2 * ne + 17] = 2.6f;    // trade 1 once (highest once gain)
            recent_[3 * ne + 18] = 2.1f;    // trade 1 once
            recent_[4 * ne + 19] = 0.75f;   // layer 4 (draft, trade 2): 0.75 * 0.97857 * 2.0 = 1.468 in once!
            recent_[4 * ne + 20] = 0.65f;   // layer 4 (draft, trade 2): 0.65 * 0.97857 * 2.0 = 1.272 in once!

            start_async_ranker();
            const int written = 2;
            kick_async_rank(written);

            // Apply follow()'s exact decay before take_async_rank().
            const float keep = std::exp2(-(float) written / (float) swap_half());
            for (float& r : recent_) r *= keep;
            const std::vector<uint8_t> resident = build_resident();

            std::vector<SwapPair> full_ref;
            rank_swaps_fast(recent_, resident, coming_, 8, full_ref);
            require(full_ref.size() == 8, "Scenario A must produce all 8 pairs (3 Phase-1 + 5 Phase-2)");
            // Confirm Phase-1 draft boost picked (4, 12) in first 3 pairs and Phase-2 filled pairs 4..8.
            bool saw_draft_cand = false;
            bool saw_draft_once = false;
            for (size_t i = 0; i < full_ref.size(); ++i) {
                if (i < 3 && full_ref[i].in_il == 4 && full_ref[i].in_e == 12) saw_draft_cand = true;
                if (i >= 3 && full_ref[i].in_il == 4 && (full_ref[i].in_e == 19 || full_ref[i].in_e == 20))
                    saw_draft_once = true;
            }
            require(saw_draft_cand, "Scenario A must exercise boosted draft cand in Phase 1");
            require(saw_draft_once, "Scenario A must exercise boosted draft once in Phase 2");

            // Every prefix k in 1..8 must HIT and match rank_swaps_fast(..., k) bit-for-bit.
            int64_t expected_hits = 0;
            for (int k = 1; k <= 8; ++k) {
                std::vector<SwapPair> async_out, ref_out;
                const bool hit = take_async_rank(written, k, async_out);
                require(hit, "take_async_rank must hit for every prefix k in 1..req_n_free");
                ++expected_hits;
                require(async_rank_hits_ == expected_hits && async_rank_misses_ == 0,
                        "hit/miss counters mismatch during prefix checks");
                rank_swaps_fast(recent_, resident, coming_, k, ref_out);
                require(pairs_bit_equal(async_out, ref_out),
                        "take_async_rank prefix slice must match rank_swaps_fast bit-for-bit");
            }

            // Miss cases: k = 0, k = 9 (> req_n_free), mismatched written, mutated recent_, coming_, resident.
            std::vector<SwapPair> miss_out;
            int64_t expected_misses = 0;
            require(!take_async_rank(written, 0, miss_out), "k=0 must miss");
            require(async_rank_misses_ == ++expected_misses, "k=0 must increment misses");
            require(!take_async_rank(written, 9, miss_out), "k=9 > req_n_free must miss");
            require(async_rank_misses_ == ++expected_misses, "k=9 must increment misses");
            require(!take_async_rank(written + 1, 4, miss_out), "mismatched written must miss");
            require(async_rank_misses_ == ++expected_misses, "mismatched written must increment misses");

            // Mutated blk.40 recent_ must miss.
            const float saved_r = recent_[4 * ne + 12];
            recent_[4 * ne + 12] += 1.0f;
            require(!take_async_rank(written, 4, miss_out), "mutated recent_ must miss");
            require(async_rank_misses_ == ++expected_misses, "mutated recent_ must increment misses");
            recent_[4 * ne + 12] = saved_r;

            // Unsettled in-flight coming_ must miss.
            coming_[0 * ne + 10] = 1;
            require(!take_async_rank(written, 4, miss_out), "non-zero coming_ must miss");
            require(async_rank_misses_ == ++expected_misses, "non-zero coming_ must increment misses");
            coming_[0 * ne + 10] = 0;

            // Residency mismatch must miss.
            uint8_t* saved_slot = layers_[0].slot[0];
            layers_[0].slot[0] = nullptr;
            require(!take_async_rank(written, 4, miss_out), "residency change must miss");
            require(async_rank_misses_ == ++expected_misses, "residency change must increment misses");
            layers_[0].slot[0] = saved_slot;
            require(async_rank_hits_ == expected_hits, "misses must not increment hits");
        }

        // Scenario B: Randomized prefix-monotonicity fuzz across 50 seeds with req_n_free = 24 (> kOnceCap = 16).
        {
            stop_async_ranker();
            n_layer_ = 3;
            draft_ = true;
            n_expert_ = 64;
            n_moe_ = 4;
            n_swap_ = 24;
            warm_trades_ = 24;
            async_swap_ = true;
            freeze_experts_ = false;
            card_far_ = false;
            async_rank_hits_ = 0;
            async_rank_misses_ = 0;

            uint64_t rng = 0x517cc1b727220a95ULL;
            const auto next_u32 = [&]() -> uint32_t {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return (uint32_t) ((rng * 2685821657736338717ULL) >> 32);
            };

            const size_t nl = 4;
            const size_t ne = (size_t) n_expert_;
            layers_.assign(nl, Layer{});
            dummy_vram_.assign(nl * ne, 1);
            recent_.assign(nl * ne, 0.f);
            prior_.assign(nl * ne, 0);
            coming_.assign(nl * ne, 0);
            use_.assign(nl * ne, 0);
            start_async_ranker();

            const int writtens[4] = {1, 2, 4, 8};
            for (int seed = 0; seed < 50; ++seed) {
                n_trade_ = 1 + (seed % 3);
                opt_.draft_cache_boost = (seed & 1) ? 2.0f : 1.0f;
                opt_.draft_cache_boost_explicit = true;
                cached_ = 0;
                for (size_t il = 0; il < nl; ++il) {
                    layers_[il].moe = true;
                    layers_[il].moe_cache = true;
                    layers_[il].trade = (int) (il % (size_t) n_trade_);
                    layers_[il].slot.assign(ne, nullptr);
                    for (size_t e = 0; e < ne; ++e) {
                        const bool is_res = (next_u32() % 100) < 45;
                        if (is_res) {
                            layers_[il].slot[e] = &dummy_vram_[il * ne + e];
                            ++cached_;
                        }
                        const uint32_t bucket = next_u32() % 10;
                        float rv = 0.0f;
                        if (bucket < 3) rv = 0.0f;
                        else if (bucket < 5) rv = 0.25f * (float) (next_u32() % 4);
                        else if (bucket < 8) rv = 1.0f + 0.5f * (float) (next_u32() % 5);
                        else rv = 3.5f + 1.0f * (float) (next_u32() % 10);
                        recent_[il * ne + e] = rv;
                        prior_[il * ne + e] = (int64_t) (next_u32() % 8);   // frequent ties
                        coming_[il * ne + e] = 0;
                    }
                }
                const int w = writtens[seed % 4];
                kick_async_rank(w);
                const float keep = std::exp2(-(float) w / (float) swap_half());
                for (float& r : recent_) r *= keep;
                const std::vector<uint8_t> resident = build_resident();

                for (int k = 1; k <= 24; ++k) {
                    std::vector<SwapPair> async_out, ref_out;
                    require(take_async_rank(w, k, async_out), "fuzz take_async_rank must hit for k in 1..24");
                    rank_swaps_fast(recent_, resident, coming_, k, ref_out);
                    require(pairs_bit_equal(async_out, ref_out),
                            "fuzz take_async_rank prefix must match rank_swaps_fast bit-for-bit across kOnceCap=16");
                }
            }
            require(async_rank_hits_ == 50 * 24 && async_rank_misses_ == 0,
                    "fuzz must achieve 1200 hits and 0 misses");

            // Scenario C: Dual-window speculation (w_break, w_cont) hits BOTH outcomes bit-exact from one kick.
            async_rank_hits_ = 0;
            async_rank_misses_ = 0;
            const std::vector<float> base_recent = recent_;
            const std::vector<uint8_t> resident = build_resident();
            const int dual_cases[3][2] = {{1, 2}, {2, 3}, {7, 8}};
            int64_t dual_hits = 0;
            int64_t dual_misses = 0;
            for (const auto& dc : dual_cases) {
                const int w_break = dc[0];
                const int w_cont = dc[1];
                recent_ = base_recent;
                kick_async_rank(w_break, w_cont);

                // Outcome 1: early break (written == w_break)
                const float keep_break = std::exp2(-(float) w_break / (float) swap_half());
                recent_.resize(base_recent.size());
                for (size_t idx = 0; idx < base_recent.size(); ++idx) recent_[idx] = base_recent[idx] * keep_break;
                for (int k : {1, 4, 16, 24}) {
                    std::vector<SwapPair> async_out, ref_out;
                    require(take_async_rank(w_break, k, async_out),
                            "dual-window take_async_rank must hit for w_break");
                    ++dual_hits;
                    rank_swaps_fast(recent_, resident, coming_, k, ref_out);
                    require(pairs_bit_equal(async_out, ref_out),
                            "dual-window w_break must match rank_swaps_fast bit-for-bit");
                }

                // Outcome 2: continue (written == w_cont) from the exact same kick
                const float keep_cont = std::exp2(-(float) w_cont / (float) swap_half());
                for (size_t idx = 0; idx < base_recent.size(); ++idx) recent_[idx] = base_recent[idx] * keep_cont;
                for (int k : {1, 4, 16, 24}) {
                    std::vector<SwapPair> async_out, ref_out;
                    require(take_async_rank(w_cont, k, async_out),
                            "dual-window take_async_rank must hit for w_cont");
                    ++dual_hits;
                    rank_swaps_fast(recent_, resident, coming_, k, ref_out);
                    require(pairs_bit_equal(async_out, ref_out),
                            "dual-window w_cont must match rank_swaps_fast bit-for-bit");
                }

                // Unmatched window misses cleanly
                std::vector<SwapPair> miss_out;
                require(!take_async_rank(w_cont + 1, 4, miss_out),
                        "dual-window unmatched written must miss");
                ++dual_misses;
            }
            // Deduplicated single-slot case (w_break == w_cont == 8)
            recent_ = base_recent;
            kick_async_rank(8, 8);
            const float keep8 = std::exp2(-8.0f / (float) swap_half());
            for (size_t idx = 0; idx < base_recent.size(); ++idx) recent_[idx] = base_recent[idx] * keep8;
            {
                std::vector<SwapPair> async_out, ref_out;
                require(take_async_rank(8, 24, async_out), "deduplicated (8,8) must hit written=8");
                ++dual_hits;
                rank_swaps_fast(recent_, resident, coming_, 24, ref_out);
                require(pairs_bit_equal(async_out, ref_out),
                        "deduplicated (8,8) must match rank_swaps_fast bit-for-bit");
                require(!take_async_rank(7, 24, async_out), "deduplicated (8,8) must miss written=7");
                ++dual_misses;
            }
            require(async_rank_hits_ == dual_hits && async_rank_misses_ == dual_misses,
                    "dual-window hit/miss counters mismatch");

            // Scenario D: Rapid back-to-back superseded kicks (non-blocking latest-wins + early abort of stale slot 1).
            async_rank_hits_ = 0;
            async_rank_misses_ = 0;
            std::vector<float> final_recent = base_recent;
            for (int iter = 0; iter < 64; ++iter) {
                recent_ = base_recent;
                recent_[(size_t) (iter % (int) recent_.size())] += 0.5f * (float) (iter + 1);
                kick_async_rank(1, 2);
                recent_[(size_t) ((iter + 7) % (int) recent_.size())] += 1.0f;
                kick_async_rank(2, 3);
                if (iter == 63) final_recent = recent_;
            }
            // Superseded window 1 (from (1,2)) must fast-miss against latest (2,3).
            {
                std::vector<SwapPair> miss_out;
                require(!take_async_rank(1, 24, miss_out),
                        "superseded kick window=1 must fast-miss against latest (2,3)");
                require(async_rank_misses_ == 1, "superseded window=1 must record 1 miss");
            }
            // Latest (2,3) must hit BOTH slot 0 (written=2) and slot 1 (written=3) bit-exactly.
            for (int w_final : {2, 3}) {
                const float keep_f = std::exp2(-(float) w_final / (float) swap_half());
                recent_.resize(final_recent.size());
                for (size_t idx = 0; idx < final_recent.size(); ++idx) recent_[idx] = final_recent[idx] * keep_f;
                std::vector<SwapPair> async_out, ref_out;
                require(take_async_rank(w_final, 24, async_out),
                        "latest superseded kick must hit take_async_rank without deadlock");
                rank_swaps_fast(recent_, resident, coming_, 24, ref_out);
                require(pairs_bit_equal(async_out, ref_out),
                        "latest superseded kick must match rank_swaps_fast bit-for-bit");
            }
            require(async_rank_hits_ == 2 && async_rank_misses_ == 1,
                    "rapid superseded kick counters mismatch");

            // Shutdown with in-flight kick must join cleanly without deadlock.
            recent_ = final_recent;
            kick_async_rank(1, 2);
            stop_async_ranker();
            n_swap_ = 0;
        }
    }

    void test_async_rank_step_draft_follow_lifecycle() {
        const auto pairs_bit_equal = [](const std::vector<SwapPair>& a, const std::vector<SwapPair>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].in_il != b[i].in_il || a[i].in_e != b[i].in_e || a[i].out_il != b[i].out_il ||
                    a[i].out_e != b[i].out_e)
                    return false;
                if (std::memcmp(&a[i].gain, &b[i].gain, sizeof(float)) != 0) return false;
            }
            return true;
        };
        const auto build_resident = [&]() {
            const size_t ne = (size_t) n_expert_;
            std::vector<uint8_t> res(layers_.size() * ne, 0);
            for (size_t il = 0; il < layers_.size(); ++il) {
                if (layers_[il].trade < 0) continue;
                for (size_t e = 0; e < ne; ++e)
                    if (layers_[il].slot[e]) res[il * ne + e] = 1;
            }
            return res;
        };

        stop_async_ranker();
        n_layer_ = 3;
        n_expert_ = 32;
        n_moe_ = 4;
        n_trade_ = 2;
        n_swap_ = 8;
        warm_trades_ = 8;
        async_swap_ = true;
        freeze_experts_ = false;
        card_far_ = false;
        opt_.swap_adaptive = true;
        opt_.window = 4;
        opt_.draft_cache_boost = 2.0f;
        opt_.draft_cache_boost_explicit = true;
        async_rank_hits_ = 0;
        async_rank_misses_ = 0;
        async_rank_last_written_ = 0;

        const size_t nl = 4;   // layers 0..2 trunk, layer 3 = blk.40 MoE draft
        const size_t ne = (size_t) n_expert_;
        layers_.assign(nl, Layer{});
        dummy_vram_.assign(nl * ne, 1);
        cached_ = 0;
        for (size_t il = 0; il < nl; ++il) {
            layers_[il].moe = true;
            layers_[il].moe_cache = true;
            layers_[il].trade = (il == 3) ? 1 : 0;
            layers_[il].slot.assign(ne, nullptr);
            for (size_t e = 0; e < 12; ++e) {
                layers_[il].slot[e] = &dummy_vram_[il * ne + e];
                ++cached_;
            }
        }
        recent_.assign(nl * ne, 0.f);
        prior_.assign(nl * ne, 0);
        coming_.assign(nl * ne, 0);
        use_.assign(nl * ne, 0);

        // Verify draft_has_moe() transitions cleanly.
        draft_ = false;
        require(!draft_has_moe(), "draft_has_moe() must be false when draft_ == false");
        draft_ = true;
        layers_[3].moe = false;
        layers_[3].moe_cache = false;
        require(!draft_has_moe(), "draft_has_moe() must be false when draft layer has !moe");
        layers_[3].moe = true;
        layers_[3].moe_cache = true;
        require(draft_has_moe(), "draft_has_moe() must be true for MoE draft layer");

        start_async_ranker();

        // Simulate 14 decode turns:
        //   Turns 0..7:   serve --batch-mtp (draft_many mutates blk.40 + kicks -> step_impl follow(2) with
        //                 swap_adaptive clamping n_free in {1, 2, 4, 6, 8} -> trunk mutates recent_ + kicks)
        //   Turn 8:       skipped-draft transition (!should_draft_step, R = 2 -> R = 1): expected single
        //                 transition miss (req_written 2 != 1), then step_impl sets last_written = 1 and kicks 1
        //   Turn 9:       steady undrafted serve turn (R = 1, no draft_many) -> HIT off turn 8's step_impl kick
        //   Turn 10:      re-enter drafted serve (R = 1 -> R = 2): draft_many max(1, 2) = 2 -> immediate HIT
        //   Turns 11..12: CLI/solo MTP multi-step draft(i=0,1,2) mutating blk.40 + kicking min(i+2, window)=4 ->
        //                 window(t=4) follow(4) with swap_adaptive n_free -> HIT
        //   Turn 13:      DMTP block_guess_ path via real Engine::draft(0, 0, &prob) -> guess_block() mutates blk.40
        //                 and sets block_n_=3 -> Engine::draft() kicks 1+block_n_=4 -> window(t=4) follow(4) -> HIT
        const int adaptive_caps[14] = {1, 2, 4, 6, 8, 2, 1, 4, 2, 2, 4, 2, 8, 2};
        for (int turn = 0; turn < 14; ++turn) {
            int written = 2;
            bool expect_hit = true;
            if (turn <= 7 || turn == 10) {
                // draft_many(): mutates blk.40 recent_ and kicks predicted written = max(last_written, n + rows).
                recent_[(size_t) n_layer_ * ne + (size_t) (12 + (turn % 16))] += 2.0f;
                recent_[(size_t) n_layer_ * ne + (size_t) (13 + (turn % 15))] += 1.0f;
                const int pred = std::max(async_rank_last_written_, 1 + 1);
                require(pred == 2, "draft_many predicted written must be 2 for 1 seq + 1 draft");
                kick_async_rank(pred);
            } else if (turn == 8) {
                // Skipped-draft transition: R drops 2 -> 1 with no draft_many(); 1 transition miss is expected.
                written = 1;
                expect_hit = false;
            } else if (turn == 9) {
                // Steady undrafted turn: recent_ untouched since turn 8's step_impl kick(1) -> must HIT!
                written = 1;
            } else if (turn <= 12) {
                // CLI/solo multi-step draft(token, i) for i = 0, 1, 2 -> window(t = 4).
                written = 4;
                for (int i = 0; i < 3; ++i) {
                    recent_[(size_t) n_layer_ * ne + (size_t) (14 + ((turn + i) % 14))] += 1.0f;
                    const int pred = std::max(1, std::min(i + 2, std::max(1, opt_.window)));
                    kick_async_rank(pred);
                }
            } else {
                // DMTP block_guess_ early-return path inside real Engine::draft(token, 0, &prob).
                written = 4;
                strata::poly::Likeliest mock_block[4] = {};
                n_vocab_ = 16;
                pos_ = 0;
                opt_.max_context = 64;
                h_block_ = mock_block;
                block_guess_ = true;
                mock_guess_block_on_ = true;
                mock_guess_block_calls_ = 0;
                float p0 = 0.f, p1 = 0.f;
                const int32_t t0 = draft(0, 0, &p0);
                const int32_t t1 = draft(0, 1, &p1);
                require(mock_guess_block_calls_ == 1, "Engine::draft() must invoke guess_block() only on i == 0");
                require(t0 == 7 && p0 == 0.9f && t1 == 8 && p1 == 0.8f,
                        "Engine::draft() block_guess_ must return h_block_[i]");
                mock_guess_block_on_ = false;
                block_guess_ = false;
                h_block_ = nullptr;
            }

            // follow(written): decays recent_ and takes async rank with adaptive n_free <= req_n_free (8).
            const float keep = std::exp2(-(float) written / (float) swap_half());
            for (float& r : recent_) r *= keep;
            const int n_free = adaptive_caps[turn];
            std::vector<SwapPair> async_out, ref_out;
            const bool hit = take_async_rank(written, n_free, async_out);
            require(hit == expect_hit,
                    expect_hit ? "step/window follow() must HIT async ranker after draft/step kick"
                               : "R=2->R=1 skipped-draft transition must miss once and fall back cleanly");
            const std::vector<uint8_t> resident = build_resident();
            rank_swaps_fast(recent_, resident, coming_, n_free, ref_out);
            const std::vector<SwapPair>& chosen = hit ? async_out : ref_out;
            if (hit) {
                require(pairs_bit_equal(async_out, ref_out),
                        "lifecycle take_async_rank output must match rank_swaps_fast bit-for-bit");
            }

            // Apply dispatched swaps and mark them settled before next step.
            for (const SwapPair& sp : chosen) {
                uint8_t*& out_slot = layers_[(size_t) sp.out_il].slot[(size_t) sp.out_e];
                require(out_slot != nullptr, "evicted victim slot must be resident");
                layers_[(size_t) sp.in_il].slot[(size_t) sp.in_e] = out_slot;
                out_slot = nullptr;
            }

            // Trunk forward pass mutates layers 0..2 recent_, then step_impl()/window() kicks with written.
            for (int il = 0; il < n_layer_; ++il) {
                recent_[(size_t) il * ne + (size_t) (12 + ((turn + il) % 16))] += 3.5f;
                recent_[(size_t) il * ne + (size_t) (16 + ((turn * 3 + il) % 12))] += 1.5f;
            }
            async_rank_last_written_ = written;
            kick_async_rank(written);
        }

        require(async_swap_rank_hits() == 13, "lifecycle test must record 13 async ranker hits");
        require(async_swap_rank_misses() == 1,
                "lifecycle test must record exactly 1 miss (R=2->R=1 skipped-draft transition)");
        require(async_rank_last_written_ == 4, "async_rank_last_written_ should track last decode written");
        end_read();
        require(async_rank_last_written_ == 0, "end_read() must reset async_rank_last_written_ to 0");
        stop_async_ranker();
        n_swap_ = 0;
    }

    void guess_block(int32_t) override {
        if (!mock_guess_block_on_) return;
        ++mock_guess_block_calls_;
        recent_[(size_t) n_layer_ * (size_t) n_expert_ + 20] += 3.0f;
        block_n_ = 3;
        h_block_[0] = {7, 0.9f};
        h_block_[1] = {8, 0.8f};
        h_block_[2] = {9, 0.7f};
    }

    bool mock_guess_block_on_ = false;
    int mock_guess_block_calls_ = 0;
    float test_eff_skip(bool pb) const { return effective_prefill_skip_weight(pb); }
    int64_t test_prune(int n, int32_t* ids, float* w, float thresh = -1.f) const {
        return prune_prefill_tail_cold(layers_[0], 0, n, ids, w, thresh);
    }
    void test_route_pbias(const float* scores, float bias, int* ids, float* w) const {
        std::vector<float> tmp(2 * (size_t) n_expert_, 0.f);
        std::vector<float> bbuf((size_t) n_expert_, 0.f);
        route_prefill_cached(layers_[0], 0, scores, 0, bias, ids, w, tmp.data(), bbuf.data());
    }

#if defined(STRATA_GPU_METAL)
    static bool test_parse_stage_sort(const char* raw) { return parse_metal_stage_sort_env(raw); }
    static int test_parse_stagers(const char* raw) { return parse_metal_stagers_env(raw); }

    void test_stage_copy_parity() {
        Layer& L = layers_[0];
        const int ne = 16;
        n_expert_ = ne;
        L.slot.assign((size_t) ne, nullptr);
        L.gu_bytes = 64;
        L.u_bytes = 64;
        L.d_bytes = 96;
        L.gu_stride = 64;
        L.u_stride = 64;
        L.gu_step = 128;
        std::vector<uint8_t> g((size_t) ne * L.gu_bytes);
        std::vector<uint8_t> u((size_t) ne * L.u_bytes);
        std::vector<uint8_t> d((size_t) ne * L.d_bytes);
        for (size_t i = 0; i < g.size(); ++i) g[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
        for (size_t i = 0; i < u.size(); ++i) u[i] = (uint8_t) ((i * 11 + 5) & 0xFF);
        for (size_t i = 0; i < d.size(); ++i) d[i] = (uint8_t) ((i * 13 + 9) & 0xFF);
        L.exp_gate = g.data();
        L.exp_up = u.data();
        L.exp_down = d.data();
        opt_.ram_experts_mib = -1;
        bounded_pinned_ = false;
        pool_.reset();

        const int32_t experts[] = {11, 2, 15, 0, 7, 4, 9, 1};
        const int m = 8;
        const size_t down_at = (size_t(m) * L.gu_step + 255) & ~size_t(255);
        const size_t total = down_at + (size_t) m * L.d_bytes + 4096;
        std::vector<uint8_t> dst_unsorted(total, 0xCC);
        std::vector<uint8_t> dst_sorted(total, 0xDD);
        std::vector<StageCopyItem> scratch;
        Workers w1(1), w4(4);

        metal_stage_sort_ = false;
        metal_stage_copy(L, 0, experts, m, dst_unsorted.data(), w1, scratch);

        metal_stage_sort_ = true;
        metal_stage_copy(L, 0, experts, m, dst_sorted.data(), w4, scratch);

        require(std::memcmp(dst_unsorted.data(), dst_sorted.data(), down_at + (size_t) m * L.d_bytes) == 0,
                "STRATA_METAL_STAGE_SORT=1 must produce bit-identical staged buffer");
        // Verify sorted scratch order is ascending by expert_id.
        for (size_t i = 1; i < scratch.size(); ++i)
            require(scratch[i - 1].expert <= scratch[i].expert, "stage_order not sorted ascending");
    }

    void test_stage_copy_fused_and_coalesced() {
        using strata::poly::kTail;
        using strata::poly::pad;

        struct TempFile {
            std::string path;
            explicit TempFile(const std::vector<uint8_t>& data) {
                char tmpl[] = "/tmp/strata_stage_test_XXXXXX";
                const int fd = ::mkstemp(tmpl);
                require(fd >= 0, "mkstemp failed for stage copy test");
                path = tmpl;
                size_t done = 0;
                while (done < data.size()) {
                    const ssize_t w = ::write(fd, data.data() + done, data.size() - done);
                    require(w > 0, "write failed for stage copy test");
                    done += (size_t) w;
                }
                ::close(fd);
            }
            ~TempFile() {
                if (!path.empty()) ::unlink(path.c_str());
            }
        };

        auto fill_pattern = [](uint8_t* dst, size_t n, uint8_t tag, uint8_t seed) {
            for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t) ((tag * 37u + seed * 17u + (i * 13u) + (i >> 8)) & 0xFFu);
        };

        Workers w1(1), w4(4);
        std::vector<StageCopyItem> scratch;

        // 1. Fused contiguous gate_up layout (half-16KiB gu_bytes=24KiB -> gu2=48KiB aligned, d_bytes=16KiB):
        //    Test BOTH real uncached file-backed coalesced reads (distinct from mmap sentinel) AND fallback path.
        {
            Layer& L = layers_[0];
            const int ne = 12;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 24576;   // 1.5 * 16 KiB (unaligned alone; gu2 = 48 KiB = 3 * 16 KiB)
            L.u_bytes = 24576;
            L.d_bytes = 16384;
            L.gu_stride = L.gu2();
            L.u_stride = L.gu2();
            L.gu_step = L.gu2();
            const size_t gu_region = (size_t) ne * L.gu_stride;
            const size_t down_off = gu_region;
            const size_t file_size = down_off + (size_t) ne * L.d_bytes;

            std::vector<uint8_t> file_bytes(file_size, 0);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x11, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x22, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x33, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            // Distinct sentinel in mapped backing proves uncached read_file() actually read from the temp file.
            std::vector<uint8_t> mapped_sentinel(file_size, 0xEE);
            L.exp_gate = mapped_sentinel.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mapped_sentinel.data() + down_off;
            views_ = {{mapped_sentinel.data(), mapped_sentinel.size(), tf.path}};
            opt_.ram_experts_mib = -1;
            bounded_pinned_ = false;
            pool_.reset();
            kept_.clear();
            stage_uncached_ = true;

            // Contiguous runs {0,1,2,3} and {6,7,8,9} + single {11}
            const int32_t experts[] = {0, 1, 2, 3, 6, 7, 8, 9, 11};
            const int m = (int) (sizeof(experts) / sizeof(experts[0]));
            const size_t down_at = pad((size_t) m * L.gu_step);
            const size_t used_bytes = down_at + (size_t) m * L.d_bytes;
            const size_t total = used_bytes + kTail;

            // Allocate 16 KiB-aligned staging buffers to exercise zero-bounce direct read_uncached().
            std::vector<uint8_t> raw_unsorted(total + 16384, 0xCC);
            std::vector<uint8_t> raw_sorted(total + 16384, 0xDD);
            auto align16k = [](uint8_t* p) -> uint8_t* {
                const uintptr_t u = (uintptr_t) p;
                return reinterpret_cast<uint8_t*>((u + 16383u) & ~uintptr_t(16383u));
            };
            uint8_t* dst_unsorted = align16k(raw_unsorted.data());
            uint8_t* dst_sorted = align16k(raw_sorted.data());

            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_unsorted, w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_sorted, w4, scratch);

            require(std::memcmp(dst_unsorted, dst_sorted, used_bytes) == 0,
                    "fused contiguous unsorted vs sorted/coalesced must be bit-identical");
            for (int j = 0; j < m; ++j) {
                const size_t e = (size_t) experts[j];
                require(std::memcmp(dst_sorted + (size_t) j * L.gu_step,
                                    file_bytes.data() + e * L.gu_stride, L.gu2()) == 0,
                        "fused contiguous gate_up must match uncached file bytes (not mmap sentinel)");
                require(std::memcmp(dst_sorted + down_at + (size_t) j * L.d_bytes,
                                    file_bytes.data() + down_off + e * L.d_bytes, L.d_bytes) == 0,
                        "fused contiguous down must match uncached file bytes");
            }
            for (size_t k = 0; k < kTail; ++k) {
                require(dst_unsorted[used_bytes + k] == 0 && dst_sorted[used_bytes + k] == 0,
                        "fused contiguous kTail must be zeroed");
            }

            // Fallback path when read_file() returns false (empty views_): must still match bit-for-bit.
            views_.clear();
            L.exp_gate = file_bytes.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = file_bytes.data() + down_off;
            std::vector<uint8_t> dst_fb_unsorted(total, 0xAA);
            std::vector<uint8_t> dst_fb_sorted(total, 0xBB);
            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_fb_unsorted.data(), w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_fb_sorted.data(), w4, scratch);
            require(std::memcmp(dst_fb_unsorted.data(), dst_sorted, used_bytes) == 0 &&
                        std::memcmp(dst_fb_sorted.data(), dst_sorted, used_bytes) == 0,
                    "fused coalesced read_file()==false fallback must be bit-identical");
        }

        // 2a. Fused layout with destination inter-expert padding (gu_step > gu2()):
        //     single-expert fused read works and does NOT erroneously coalesce across padding.
        {
            Layer& L = layers_[0];
            const int ne = 8;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 64;
            L.u_bytes = 64;
            L.d_bytes = 96;
            L.gu_stride = 128;   // == gu2()
            L.u_stride = 128;
            L.gu_step = 192;     // > gu2() (64 bytes of inter-expert padding in dst)
            const size_t down_off = (size_t) ne * L.gu_stride;
            std::vector<uint8_t> file_bytes(down_off + (size_t) ne * L.d_bytes, 0);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x41, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x42, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x43, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            std::vector<uint8_t> mapped_sentinel(file_bytes.size(), 0xEE);
            L.exp_gate = mapped_sentinel.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mapped_sentinel.data() + down_off;
            views_ = {{mapped_sentinel.data(), mapped_sentinel.size(), tf.path}};
            pool_.reset();
            kept_.clear();
            stage_uncached_ = true;

            const int32_t experts[] = {0, 1, 2, 3};
            const int m = 4;
            const size_t down_at = pad((size_t) m * L.gu_step);
            const size_t total = down_at + (size_t) m * L.d_bytes + kTail;
            std::vector<uint8_t> dst_u(total, 0xA5);
            std::vector<uint8_t> dst_s(total, 0xA5);

            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_u.data(), w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_s.data(), w4, scratch);

            require(std::memcmp(dst_u.data(), dst_s.data(), down_at + (size_t) m * L.d_bytes) == 0,
                    "gu_step > gu2() unsorted vs sorted must be bit-identical");
            for (int j = 0; j < m; ++j) {
                const size_t e = (size_t) experts[j];
                require(std::memcmp(dst_s.data() + (size_t) j * L.gu_step,
                                    file_bytes.data() + e * L.gu_stride, L.gu2()) == 0,
                        "gu_step > gu2() gate_up bytes mismatch");
                for (size_t p = L.gu2(); p < L.gu_step; ++p)
                    require(dst_s[(size_t) j * L.gu_step + p] == 0xA5,
                            "gu_step > gu2() must not overwrite destination inter-expert padding");
                require(std::memcmp(dst_s.data() + down_at + (size_t) j * L.d_bytes,
                                    file_bytes.data() + down_off + e * L.d_bytes, L.d_bytes) == 0,
                        "gu_step > gu2() down bytes mismatch");
            }
            views_.clear();
        }

        // 2b. Fused layout with source inter-expert stride padding (gu_stride > gu2()):
        //     single-expert fused read works and does NOT erroneously coalesce across source padding.
        {
            Layer& L = layers_[0];
            const int ne = 8;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 64;
            L.u_bytes = 64;
            L.d_bytes = 96;
            L.gu_stride = 192;   // > gu2() (64 bytes of inter-expert padding in source)
            L.u_stride = 192;
            L.gu_step = 128;     // == gu2()
            const size_t down_off = (size_t) ne * L.gu_stride;
            std::vector<uint8_t> file_bytes(down_off + (size_t) ne * L.d_bytes, 0x77);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x51, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x52, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x53, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            std::vector<uint8_t> mapped_sentinel(file_bytes.size(), 0xEE);
            L.exp_gate = mapped_sentinel.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mapped_sentinel.data() + down_off;
            views_ = {{mapped_sentinel.data(), mapped_sentinel.size(), tf.path}};
            pool_.reset();
            kept_.clear();
            stage_uncached_ = true;

            const int32_t experts[] = {0, 1, 2, 3};
            const int m = 4;
            const size_t down_at = pad((size_t) m * L.gu_step);
            const size_t total = down_at + (size_t) m * L.d_bytes + kTail;
            std::vector<uint8_t> dst_u(total, 0xC1);
            std::vector<uint8_t> dst_s(total, 0xC2);

            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_u.data(), w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_s.data(), w4, scratch);

            require(std::memcmp(dst_u.data(), dst_s.data(), down_at + (size_t) m * L.d_bytes) == 0,
                    "gu_stride > gu2() unsorted vs sorted must be bit-identical");
            for (int j = 0; j < m; ++j) {
                const size_t e = (size_t) experts[j];
                require(std::memcmp(dst_s.data() + (size_t) j * L.gu_step,
                                    file_bytes.data() + e * L.gu_stride, L.gu2()) == 0,
                        "gu_stride > gu2() must read each expert without coalescing across stride padding");
                require(std::memcmp(dst_s.data() + down_at + (size_t) j * L.d_bytes,
                                    file_bytes.data() + down_off + e * L.d_bytes, L.d_bytes) == 0,
                        "gu_stride > gu2() down bytes mismatch");
            }
            views_.clear();
        }

        // 3. Contiguous runs mixed with non-contiguous gaps, pooled experts, kept experts, and non-monotonic inputs.
        {
            Layer& L = layers_[0];
            const int ne = 16;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 64;
            L.u_bytes = 64;
            L.d_bytes = 96;
            L.gu_stride = 128;
            L.u_stride = 128;
            L.gu_step = 128;
            const size_t down_off = (size_t) ne * L.gu_stride;
            std::vector<uint8_t> file_bytes(down_off + (size_t) ne * L.d_bytes, 0);
            std::vector<uint8_t> mmap_bytes(down_off + (size_t) ne * L.d_bytes, 0);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x61, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x62, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x63, (uint8_t) e);

                fill_pattern(mmap_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x71, (uint8_t) e);
                fill_pattern(mmap_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x72, (uint8_t) e);
                fill_pattern(mmap_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x73, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            L.exp_gate = mmap_bytes.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mmap_bytes.data() + down_off;
            views_ = {{mmap_bytes.data(), mmap_bytes.size(), tf.path}};
            stage_uncached_ = true;

            // Mark expert 10 as kept_ (uses mmap_bytes and breaks uncached coalescing).
            kept_.assign((size_t) ne, 0);
            kept_[10] = 1;

            // Populate pool_ with experts 3 (slot 0) and 8 (slot 1) using distinct bytes in [gate, up, down] layout.
            const size_t slot_bytes = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            pool_ = std::make_unique<uint8_t[]>(2 * slot_bytes);
            pool_base_ = pool_.get();
            pool_sizes_ = {{slot_bytes, 0, 0, 2, 0, 0, 0}};
            pool_size_of_.assign(layers_.size(), 0);
            pool_of_.assign((size_t) ne, -1);
            pool_of_[3] = 0;
            pool_of_[8] = 1;
            pool_state_ = std::make_unique<std::atomic<uint8_t>[]>(2);
            pool_state_[0].store(0, std::memory_order_relaxed);
            pool_state_[1].store(0, std::memory_order_relaxed);
            fill_pattern(pool_at(0), L.gu_bytes, 0x81, 3);
            fill_pattern(pool_at(0) + L.gu_bytes, L.u_bytes, 0x82, 3);
            fill_pattern(pool_at(0) + L.gu2(), L.d_bytes, 0x83, 3);
            fill_pattern(pool_at(1), L.gu_bytes, 0x81, 8);
            fill_pattern(pool_at(1) + L.gu_bytes, L.u_bytes, 0x82, 8);
            fill_pattern(pool_at(1) + L.gu2(), L.d_bytes, 0x83, 8);

            auto verify_list = [&](const std::vector<int32_t>& ex_list, const char* label) {
                const int m = (int) ex_list.size();
                const size_t down_at = pad((size_t) m * L.gu_step);
                const size_t total = down_at + (size_t) m * L.d_bytes + kTail;
                std::vector<uint8_t> dst_u(total, 0xCC);
                std::vector<uint8_t> dst_s(total, 0xDD);

                metal_stage_sort_ = false;
                metal_stage_copy(L, 0, ex_list.data(), m, dst_u.data(), w1, scratch);
                metal_stage_sort_ = true;
                metal_stage_copy(L, 0, ex_list.data(), m, dst_s.data(), w4, scratch);

                require(std::memcmp(dst_u.data(), dst_s.data(), down_at + (size_t) m * L.d_bytes) == 0, label);
                for (int j = 0; j < m; ++j) {
                    const int e = ex_list[(size_t) j];
                    const uint8_t* exp_gu = nullptr;
                    const uint8_t* exp_dn = nullptr;
                    if (const uint8_t* p = pool_has(0, e)) {
                        exp_gu = p;
                        exp_dn = p + L.gu2();
                    } else if (kept_[(size_t) e]) {
                        exp_gu = mmap_bytes.data() + (size_t) e * L.gu_stride;
                        exp_dn = mmap_bytes.data() + down_off + (size_t) e * L.d_bytes;
                    } else {
                        exp_gu = file_bytes.data() + (size_t) e * L.gu_stride;
                        exp_dn = file_bytes.data() + down_off + (size_t) e * L.d_bytes;
                    }
                    require(std::memcmp(dst_s.data() + (size_t) j * L.gu_step, exp_gu, L.gu2()) == 0,
                            "mixed runs gate_up byte mismatch");
                    require(std::memcmp(dst_s.data() + down_at + (size_t) j * L.d_bytes, exp_dn, L.d_bytes) == 0,
                            "mixed runs down byte mismatch");
                }
            };

            // Ascending list with coalesced runs {1,2}, {11,12}, pooled {3,8}, kept {10}, and gaps.
            verify_list({1, 2, 3, 4, 7, 8, 9, 10, 11, 12},
                        "mixed contiguous/gaps/pooled/kept unsorted vs sorted must be bit-identical");
            // Non-monotonic order where sorted experts are adjacent but destination indices j are not.
            verify_list({12, 11, 4, 2, 3, 1, 8, 10},
                        "non-monotonic mixed experts unsorted vs sorted must be bit-identical");

            views_.clear();
            pool_.reset();
            pool_base_ = nullptr;
            pool_sizes_.clear();
            pool_of_.clear();
            pool_state_.reset();
            kept_.clear();
            stage_uncached_ = false;
        }

        // 4. plan_ahead() with non-monotonic prior_ weights:
        //    Half 0 holds exact top-half hottest experts sorted ascending by ID;
        //    Half 1 holds exact next hottest experts sorted ascending by ID;
        //    non-ring mode holds exact top-cap hottest experts sorted ascending by ID.
        {
            PrefillTestEngine pa;
            const int ne = 16;
            const size_t gu = 1024, d = 2048;   // step = 2048, down = 2048
            const size_t one_half_4 = pad(pad(4 * (2 * gu)) + 4 * d + kTail);
            const size_t stage_bytes = 2 * one_half_4;
            pa.init_ring_test(gu, d, stage_bytes, /*metal_ring=*/true);
            pa.n_expert_ = ne;
            Layer& L = pa.layers_[0];
            L.slot.assign((size_t) ne, nullptr);
            pa.dummy_vram_.assign(2, 1);
            L.slot[0] = &pa.dummy_vram_[0];   // VRAM-cached
            L.slot[5] = &pa.dummy_vram_[1];   // VRAM-cached
            pa.create_ring_events(/*with_up=*/false);
            int half = 0;
            require(pa.ring_plan_for(L, &half) && half == 4, "plan_ahead test expects half == 4");

            // Non-monotonic weights across the 14 uncached experts:
            // Top 4 (Half 0): 14(1000), 2(900), 11(800), 6(700) -> sorted ascending: {2, 6, 11, 14}
            // Next 4 (Half 1): 15(600), 3(500), 12(400), 1(300) -> sorted ascending: {1, 3, 12, 15}
            // Cooler 6: 4(60), 13(50), 7(40), 10(30), 8(20), 9(10)
            pa.prior_.assign((size_t) ne, 0);
            pa.prior_[0] = 9999;   // cached -> excluded
            pa.prior_[5] = 8888;   // cached -> excluded
            pa.prior_[14] = 1000;
            pa.prior_[2] = 900;
            pa.prior_[11] = 800;
            pa.prior_[6] = 700;
            pa.prior_[15] = 600;
            pa.prior_[3] = 500;
            pa.prior_[12] = 400;
            pa.prior_[1] = 300;
            pa.prior_[4] = 60;
            pa.prior_[13] = 50;
            pa.prior_[7] = 40;
            pa.prior_[10] = 30;
            pa.prior_[8] = 20;
            pa.prior_[9] = 10;

            pa.plan_ahead(L, 0);
            const std::vector<int32_t> expected_ring = {2, 6, 11, 14, 1, 3, 12, 15};
            require(L.ahead == expected_ring,
                    "plan_ahead ring mode must place top-half in Half 0 and next-half in Half 1, each sorted ascending");

            // Partial Half 1 (only 6 uncached experts remaining): Half 0 has top 4 ascending, Half 1 has remaining 2 ascending.
            pa.dummy_vram_.assign(10, 1);
            L.slot[0] = &pa.dummy_vram_[0];
            L.slot[5] = &pa.dummy_vram_[1];
            for (int e : {4, 7, 8, 9, 10, 13, 1, 12}) L.slot[(size_t) e] = &pa.dummy_vram_[2];
            pa.plan_ahead(L, 0);
            const std::vector<int32_t> expected_partial = {2, 6, 11, 14, 3, 15};
            require(L.ahead == expected_partial,
                    "plan_ahead partial Half 1 must keep Half 0 and partial Half 1 each sorted ascending");

            // Non-ring mode (single staging buffer): entire top-cap sorted ascending by expert ID.
            L.slot.assign((size_t) ne, nullptr);
            L.slot[0] = &pa.dummy_vram_[0];
            L.slot[5] = &pa.dummy_vram_[1];
            pa.set_metal_stage_ring(false);
            pa.set_opt_stage_ring(false);
            pa.set_stage_bytes(6 * (L.gu_step + L.d_bytes));   // cap = 6
            pa.plan_ahead(L, 0);
            // Top 6 hottest: 14, 2, 11, 6, 15, 3 -> sorted ascending: {2, 3, 6, 11, 14, 15}
            const std::vector<int32_t> expected_non_ring = {2, 3, 6, 11, 14, 15};
            require(L.ahead == expected_non_ring,
                    "plan_ahead non-ring mode must sort all top-cap experts ascending by ID");
        }

        std::printf("  [PASS] test_stage_copy_fused_and_coalesced\n");
    }

#if defined(STRATA_HAS_METAL_SME)
    using Engine::SmePrefillEnv;
    static SmePrefillEnv test_parse_sme(const char* en, bool has_sme, const char* sh,
                                        const char* mr, const char* f32, const char* lng) {
        return parse_sme_prefill_env(en, has_sme, sh, mr, f32, lng);
    }
    bool test_sme_eligible(const SmePrefillEnv& cfg, int n, bool pb, bool ahead) const {
        return sme_prefill_eligible_for(cfg, n, pb, ahead, 8, 8, 8);   // Q8_0
    }
    int test_select_sme_cold_only() {
        Layer& L = layers_[0];
        n_expert_ = 32;
        L.slot.assign(32, nullptr);
        dummy_vram_.assign(4, 1);
        // Experts 0..3 are VRAM-hot; 4..7 are in L.ahead; 8..31 are disk-only cold.
        for (int e = 0; e < 4; ++e) L.slot[(size_t) e] = &dummy_vram_[(size_t) e];
        L.ahead = {4, 5, 6, 7};
        dummy_exp_.assign(64, 1);
        L.exp_gate = dummy_exp_.data();
        L.exp_up = dummy_exp_.data();
        L.exp_down = dummy_exp_.data();
        count_.assign(32, 10);
        SmePrefillEnv env = parse_sme_prefill_env(nullptr, true, "0.8", "4", nullptr, "1");
        const int rows = select_sme_prefill_experts(L, 0, env, 320, 4);
        for (int e = 0; e < 8; ++e)
            require(on_sme_[(size_t) e] == 0, "cold-only SME_LONG must never select VRAM-hot or L.ahead experts");
        // Disk-only cap: <= 16 experts and <= target_rows / 2 rows
        require((int) sme_experts_.size() <= 16, "cold-only SME_LONG must cap disk-only experts at 16");
        return rows;
    }
#endif
#endif

    static constexpr int kRingExperts = 32;

    void init_gpu_stream() {
        if (!st_) {
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            st_ = s;
        }
    }

    Layer& layer_mut(int il) { return layers_[(size_t) il]; }

    void init_ring_test(size_t gu_bytes, size_t d_bytes, size_t stage_bytes, bool metal_ring) {
        if (!workers_) workers_ = std::make_unique<Workers>(2);
        n_expert_ = kRingExperts;
        cached_ = 0;
        for (Layer& L : layers_) {
            L.moe = true;
            L.moe_cache = true;
            L.slot.assign((size_t) kRingExperts, nullptr);
            L.gu_bytes = gu_bytes;
            L.u_bytes = gu_bytes;
            L.gu_stride = gu_bytes;
            L.u_stride = gu_bytes;
            L.gu_step = 2 * gu_bytes;
            L.d_bytes = d_bytes;
        }
        metal_stage_ring_ = metal_ring;
        stage_bytes_ = stage_bytes;
        ring_for_ = 0;
        ring_half_ = 0;
        ring_stride_ = 0;
        ring_seq_ = 0;
        ring_il_ = -1;
    }

    void set_stage_bytes(size_t b) { stage_bytes_ = b; }
    void set_metal_stage_ring(bool on) { metal_stage_ring_ = on; }
    void set_opt_stage_ring(bool on) { opt_.stage_ring = on; }
    void create_ring_events(bool with_up) {
        for (void** e : {&ev_free_, &ev_slot_free_[0], &ev_slot_free_[1], &ev_slot_ready_[0], &ev_slot_ready_[1]}) {
            if (!*e) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
                    throw std::runtime_error("cudaEventCreateWithFlags failed");
                *e = ev;
            }
        }
        if (with_up && !up_) {
            cudaStream_t u = nullptr;
            if (cudaStreamCreateWithFlags(&u, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            up_ = u;
        }
    }
    void drop_slot_event(int idx) {
        if (ev_slot_free_[idx]) {
            cudaEventDestroy((cudaEvent_t) ev_slot_free_[idx]);
            ev_slot_free_[idx] = nullptr;
        }
    }
    bool call_ring_plan(int* half) { return ring_plan(half); }
    size_t get_ring_stride() const { return ring_stride_; }
    void call_plan_ahead(int il) { plan_ahead(layers_[(size_t) il], il); }
    void alloc_stage_buf() { stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + strata::poly::kTail, "test stage"); }
    uint8_t* stage_ptr() const { return stage_; }
    void call_stage_ring(int il, const int32_t* ex, int m, unsigned slot) {
        ring_stage(layers_[(size_t) il], ex, m, st_, false, slot);
    }
    void call_stage_non_ring(int il, const int32_t* ex, int m) {
        ring_staging_ = false;
        stage(layers_[(size_t) il], ex, m, st_, false, 0);
    }
    void set_ring_il(int il) { ring_il_ = il; }
    int get_ring_il() const { return ring_il_; }
    bool is_ring_staging() const { return ring_staging_; }
    void* ev_slot_free(int slot) const { return ev_slot_free_[slot]; }
    void* ev_free() const { return ev_free_; }

    void* test_dmalloc(size_t bytes) { return dmalloc(bytes, "test"); }
    void test_h2d(void* dst, const void* src, size_t bytes) { h2d(dst, src, bytes); }
    void* stream() const { return st_; }

protected:
    void route(int, const float* scores, int32_t, int* ids, float* w, float*) const override {
        std::vector<int> ord((size_t) n_expert_);
        for (int i = 0; i < n_expert_; ++i) ord[(size_t) i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        float mx = scores[ord[0]], sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            ids[k] = ord[(size_t) k];
            w[k] = std::exp(scores[ids[k]] - mx);
            sum += w[k];
        }
        for (int k = 0; k < n_used_; ++k) w[k] /= sum;
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> dummy_vram_;
    std::vector<uint8_t> dummy_exp_;
};

namespace {
void test_metal_stage_ring_plan_and_lifecycle() {
    using strata::poly::kTail;
    using strata::poly::pad;

    // 1. ring_plan() sizing & edge cases (0 / 1 / 2+ experts per half, resize, event/stream guards)
    {
        PrefillTestEngine eng;
        const size_t gu = 1024, d = 2048;   // step = 2048, one expert = 4096
        const size_t one_half_1 = pad(pad(2048) + 2048 + kTail);
        eng.init_ring_test(gu, d, 4096, /*metal_ring=*/true);

        // Pure CPU/logic checks (no GPU device required):
        // Without ring events -> ring_plan must return false while still computing half/stride sizing
        int half = -1;
        require(!eng.call_ring_plan(&half) && half == 0 && eng.get_ring_stride() == 0,
                "ring_plan must be false without ev_slot_free_ when buffer holds < 2 experts");
        eng.set_stage_bytes(2 * one_half_1);
        require(!eng.call_ring_plan(&half) && half == 1 && eng.get_ring_stride() == one_half_1,
                "ring_plan must compute half==1 and stride without events while returning false");
        eng.set_stage_bytes(10 * 4096);
        require(!eng.call_ring_plan(&half) && half >= 4,
                "ring_plan must recompute half>=4 after stage_bytes_ resize without events");

        // Event-backed ring_plan checks (always runs on Metal; guarded by has_gpu on non-Metal CI)
        bool has_gpu = true;
#if !defined(STRATA_GPU_METAL)
        int dev_count = 0;
        has_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
#endif
        if (has_gpu) {
            eng.create_ring_events(/*with_up=*/false);
            // stage_bytes_ = 4096 holds only 1 expert total -> half == 0 -> false
            eng.set_stage_bytes(4096);
            require(!eng.call_ring_plan(&half) && half == 0 && eng.get_ring_stride() == 0,
                    "ring_plan must fail when buffer holds < 2 experts");

            // stage_bytes_ = 2 * one_half_1 -> holds 1 expert per half; metal_stage_ring_ works even without up_
            eng.set_stage_bytes(2 * one_half_1);
            require(eng.call_ring_plan(&half) && half == 1, "ring_plan must succeed with half==1 on Metal without up_");
            require(eng.get_ring_stride() == one_half_1, "ring_stride_ must match padded 1-expert half");
            require(2 * eng.get_ring_stride() <= 2 * one_half_1 + 256 + kTail, "two halves must fit stage buffer");

            // Non-Metal (metal_stage_ring_ == false) without up_ must return false
            eng.set_metal_stage_ring(false);
            require(!eng.call_ring_plan(&half), "ring_plan without metal_stage_ring_ requires up_");
            eng.set_metal_stage_ring(true);
            require(eng.call_ring_plan(&half), "ring_plan with metal_stage_ring_ succeeds again");

            // Resize larger -> recomputes half >= 4
            eng.set_stage_bytes(10 * 4096);
            require(eng.call_ring_plan(&half) && half >= 4, "ring_plan must recompute after stage_bytes_ resize");
            require(2 * eng.get_ring_stride() <= 10 * 4096 + 256 + kTail, "resized two halves must fit stage buffer");

            // plan_ahead() must cap L.ahead to 2 * ring_half_ when metal_stage_ring_ is true (even if opt_.stage_ring is false)
            eng.set_opt_stage_ring(false);
            eng.call_plan_ahead(0);
            require(eng.layer_mut(0).ahead.size() == (size_t) (2 * half),
                    "plan_ahead must cap L.ahead to 2 * ring_half_ under metal_stage_ring_");

            // Dropping ev_slot_free_[1] must disable ring_plan()
            eng.drop_slot_event(1);
            require(!eng.call_ring_plan(&half), "ring_plan must require both ev_slot_free_[0] and [1]");
        }
    }

#if defined(STRATA_GPU_METAL)
    // 2. Metal UMA ping-pong ring lifecycle: 0 rounds, 1 round, 2 rounds, and 4 rounds with GPU consumer on st_
    {
        PrefillTestEngine eng;
        eng.init_gpu_stream();
        const size_t gu = 1024, d = 2048;   // step = 2048, down = 2048
        const size_t stage_bytes = 64 * 1024;
        eng.init_ring_test(gu, d, stage_bytes, /*metal_ring=*/true);
        eng.create_ring_events(/*with_up=*/true);
        int half = 0;
        require(eng.call_ring_plan(&half) && half >= 4, "Metal lifecycle test expects half >= 4");
        eng.alloc_stage_buf();
        const size_t stride = eng.get_ring_stride();

        // Synthetic mapped expert arrays with distinct deterministic byte patterns per expert
        constexpr int kE = PrefillTestEngine::kRingExperts;
        std::vector<uint8_t> exp_g((size_t) kE * gu);
        std::vector<uint8_t> exp_u((size_t) kE * gu);
        std::vector<uint8_t> exp_d((size_t) kE * d);
        for (int e = 0; e < kE; ++e) {
            std::memset(exp_g.data() + (size_t) e * gu, (uint8_t) (0x10 + (e & 0x3F)), gu);
            std::memset(exp_u.data() + (size_t) e * gu, (uint8_t) (0x50 + (e & 0x3F)), gu);
            std::memset(exp_d.data() + (size_t) e * d,  (uint8_t) (0x90 + (e & 0x3F)), d);
        }
        Layer& L = eng.layer_mut(0);
        L.exp_gate = exp_g.data();
        L.exp_up = exp_u.data();
        L.exp_down = exp_d.data();

        // Exception safety of Engine::ring_stage(): throwing inside stage() must unwind ring_staging_ -> false
        // via RAII and eagerly invalidate ring_il_ -> -1 without manual recovery.
        eng.set_ring_il(0);
        bool threw_bad_off = false;
        int32_t one_e = 0;
        try {
            eng.call_stage_ring(0, &one_e, 1, /*slot=*/2u);
        } catch (const std::logic_error&) {
            threw_bad_off = true;
        }
        require(threw_bad_off, "Metal ring_stage() must reject offset != 0 && offset != ring_stride_");
        require(!eng.is_ring_staging(), "ring_stage() exception must reset ring_staging_ via RAII");
        require(eng.get_ring_il() == -1, "ring_stage() must eagerly reset ring_il_ to -1 before stage()");

        // GPU consumer destination buffers (one per round) to verify GPU reads exact staged half without CPU overwrite race
        const int per_round = std::min(half, 3);
        const size_t round_bytes = pad((size_t) per_round * L.gu_step) + (size_t) per_round * d + kTail;
        require(round_bytes <= stride, "round_bytes fits in ring half");
        const int max_rounds = 4;
        std::vector<uint8_t*> d_out(max_rounds, nullptr);
        for (int r = 0; r < max_rounds; ++r) d_out[(size_t) r] = (uint8_t*) eng.test_dmalloc(round_bytes);

        auto verify_round_buf = [&](const uint8_t* got, const int32_t* ex, int m) {
            const size_t down_at = pad((size_t) m * L.gu_step);
            for (int j = 0; j < m; ++j) {
                const int e = ex[j];
                const uint8_t eg = (uint8_t) (0x10 + (e & 0x3F));
                const uint8_t eu = (uint8_t) (0x50 + (e & 0x3F));
                const uint8_t ed = (uint8_t) (0x90 + (e & 0x3F));
                for (size_t k = 0; k < gu; ++k) {
                    require(got[(size_t) j * L.gu_step + k] == eg, "staged gate byte mismatch");
                    require(got[(size_t) j * L.gu_step + gu + k] == eu, "staged up byte mismatch");
                }
                for (size_t k = 0; k < d; ++k)
                    require(got[down_at + (size_t) j * d + k] == ed, "staged down byte mismatch");
            }
            for (size_t k = 0; k < kTail; ++k)
                require(got[down_at + (size_t) m * d + k] == 0, "staged kTail must be zeroed");
        };

        // Transition test: non-ring stage -> GPU read -> record ev_slot_free_[0..1] -> ring rounds (0, 1, 2, 4 rounds)
        int32_t non_ring_ex[2] = {30, 31};
        eng.call_stage_non_ring(0, non_ring_ex, 2);
        const size_t nr_bytes = pad(2 * L.gu_step) + 2 * d + kTail;
        strata::poly::copy2(eng.stage_ptr(), d_out[0], (int) (nr_bytes / 4), nullptr, nullptr, 0, eng.stream());
        require(cudaEventRecord((cudaEvent_t) eng.ev_free(), (cudaStream_t) eng.stream()) == cudaSuccess, "record ev_free");
        require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free(0), (cudaStream_t) eng.stream()) == cudaSuccess, "record slot0");
        require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free(1), (cudaStream_t) eng.stream()) == cudaSuccess, "record slot1");

        unsigned ring_seq = 0;
        for (int n_rounds : {0, 1, 2, 4}) {
            std::vector<std::vector<int32_t>> round_ex((size_t) n_rounds);
            for (int r = 0; r < n_rounds; ++r) {
                const unsigned slot = (ring_seq + (unsigned) r) & 1u;
                for (int j = 0; j < per_round; ++j)
                    round_ex[(size_t) r].push_back((r * per_round + j + n_rounds * 7) % kE);
                eng.call_stage_ring(0, round_ex[(size_t) r].data(), per_round, slot);
                const uint8_t* sb = eng.stage_ptr() + (size_t) slot * stride;
                strata::poly::copy2(sb, d_out[(size_t) r], (int) (round_bytes / 4), nullptr, nullptr, 0, eng.stream());
                require(strata::gpu::metal::submit((strata::gpu::Stream) eng.stream()) == strata::gpu::kSuccess,
                        "metal submit round");
                require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free((int) slot), (cudaStream_t) eng.stream()) ==
                            cudaSuccess,
                        "record ev_slot_free");
            }
            ring_seq += (unsigned) n_rounds;
            require(cudaStreamSynchronize((cudaStream_t) eng.stream()) == cudaSuccess, "sync rounds");
            if (n_rounds == 0) {
                // Non-ring read from prior step must be intact
                const uint8_t* nr_host = static_cast<const uint8_t*>(strata::gpu::host_view(d_out[0]));
                require(nr_host != nullptr, "host_view d_out[0]");
                verify_round_buf(nr_host, non_ring_ex, 2);
            }
            for (int r = 0; r < n_rounds; ++r) {
                const uint8_t* h = static_cast<const uint8_t*>(strata::gpu::host_view(d_out[(size_t) r]));
                require(h != nullptr, "host_view round output");
                verify_round_buf(h, round_ex[(size_t) r].data(), per_round);
            }
        }
    }
#endif

    std::printf("  [PASS] test_metal_stage_ring_plan_and_lifecycle\n");
}

#if defined(STRATA_GPU_METAL)
class MetalCoverBudgetTestEngine final : public Engine {
public:
    struct KvBufSpec {
        size_t bytes = 8;
        int per = 1;
        bool draft = false;
    };

    std::optional<uint64_t> mock_host = uint64_t(16) << 30;
    std::optional<uint64_t> mock_small_host;
    uint64_t mock_total_ram = uint64_t(16) << 30;
    size_t mock_non_cache_metal = 0;
    size_t mock_host_extra = 0;
    MetalVmStats mock_vm{0, 0, 0, 0, true, 1, 0};
    std::vector<MetalVmStats> mock_vm_seq;
    mutable size_t mock_vm_seq_idx = 0;
    mutable unsigned vm_stats_calls = 0;
    uint64_t mock_now_ms = 100000;
    unsigned resizes = 0;
    size_t last_resize_limit = 0;
    std::vector<size_t> resize_limits;
    std::function<void(size_t)> on_resize;
    std::function<void()> on_drop_recordings_cb;
    bool fail_alloc_caches_once = false;
    bool fail_drop_recordings_once = false;
    unsigned alloc_caches_calls = 0;

    explicit MetalCoverBudgetTestEngine(std::vector<KvBufSpec> specs = {{8, 1, false}}, int max_ctx = 16384)
        : specs_(std::move(specs)) {
        opt_.metal_balanced = true;
        opt_.kv_grow = true;
        opt_.max_context = max_ctx;
        opt_.gpu_experts = false;
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        st_ = s;
        layers_.resize(1);
        alloc_caches();
        cover(1);
        sync_st("init test caches");
    }

    void attach_mock_exp(size_t cache_bytes) {
        opt_.gpu_experts = true;
        n_moe_ = 1;
        n_expert_ = 2;
        cached_ = 1;
        if (!exp_) exp_ = static_cast<uint8_t*>(dmalloc(256, "test mock expert allocation"));
        metal_cache_bytes_ = cache_bytes;
        freeze_experts_ = false;
    }

    void grow(int64_t rows) { cover(rows); }
    int64_t covered() const { return kv_rows_; }
    size_t cache_bytes() const { return metal_cache_bytes_; }
    size_t test_small_ram_cap() const { return metal_small_ram_cap(); }
    std::optional<uint64_t> test_host_avail_for_budget(size_t small_cap) const {
        return metal_host_avail_for_budget(small_cap);
    }
    size_t test_host_headroom() { return metal_host_headroom(); }
    size_t test_compute_target(bool for_runtime_mind) {
        return metal_compute_target_cache_bytes(for_runtime_mind);
    }
    void set_pending_free(const strata::poly::MetalPendingFreeSnapshot& snap) { metal_pending_free_ = snap; }
    size_t pending_freed_bytes() const { return metal_pending_free_.freed_bytes; }
    size_t pending_pageable_freed_bytes() const { return metal_pending_free_.pageable_freed_bytes; }
    size_t buf_count() const { return bufs_.size(); }
    void* buf_ptr(size_t i) const { return bufs_[i].p; }
    size_t buf_cap(size_t i) const { return bufs_[i].capacity; }
    void* bound_ptr(size_t i) const { return bound_ptrs_[i]; }
    size_t dev_alloc_count() const { return dev_allocs_.size(); }
    uint64_t dev_alloc_bytes() const { return dev_alloc_bytes_; }
    void set_metal_kv_opts(bool balanced, bool kv_grow) {
        opt_.metal_balanced = balanced;
        opt_.kv_grow = kv_grow;
    }
    void set_frozen(bool f) { freeze_experts_ = f; }
    void set_all_cached_mock(bool all) {
        cached_ = all ? n_moe_ * n_expert_ : (n_moe_ * n_expert_ > 0 ? 1 : 0);
    }
    void clear_mock_exp_ptr() {
        exp_ = nullptr;
        metal_cache_bytes_ = 0;
        cached_ = 0;
    }
    void attach_mock_prompt_h_res(size_t tracked_bytes, bool pinned = true) {
        free_h_res();
        if (pinned) {
            void* p = nullptr;
            require(cudaMallocHost(&p, 64) == cudaSuccess && p != nullptr, "mock pinned h_res cudaMallocHost failed");
            h_res_buf_.ptr = static_cast<float*>(p);
        } else {
            h_res_buf_.ptr = static_cast<float*>(std::malloc(64));
            require(h_res_buf_.ptr != nullptr, "mock pageable h_res malloc failed");
        }
        h_res_buf_.rows = 8192;
        h_res_buf_.pinned = pinned;
        h_res_buf_.bytes = tracked_bytes;
    }
    bool has_h_res() const { return h_res_buf_.ptr != nullptr; }
    uint64_t last_grow_ms() const { return metal_last_grow_ms_; }
    uint64_t last_mid_poll_ms() const { return metal_last_mid_poll_ms_; }
    void set_swap_baseline(uint64_t prev_swap, uint64_t low_swap, uint64_t swapout_win_base) {
        metal_swap_prev_bytes_ = prev_swap;
        metal_swap_low_bytes_ = low_swap;
        metal_swapout_prev_bytes_ = swapout_win_base;
        metal_swapout_window_base_bytes_ = swapout_win_base;
    }
    uint64_t swap_prev_bytes() const { return metal_swap_prev_bytes_; }
    uint64_t swapout_prev_bytes() const { return metal_swapout_prev_bytes_; }
    uint64_t swapout_window_base_bytes() const { return metal_swapout_window_base_bytes_; }
    uint64_t swap_used_win_base_bytes() const { return metal_swap_used_win_base_bytes_; }
    uint64_t comp_ops_prev_bytes() const { return metal_comp_ops_prev_bytes_; }
    uint64_t test_aimd_rate_anchor_ms() const { return metal_aimd_rate_anchor_ms_; }
    uint64_t test_aimd_swapout_win_start_ms() const { return metal_swapout_win_start_ms_; }
    bool test_aimd_uma_enabled() const { return metal_aimd_uma_enabled(); }
    void test_aimd_ensure_init() { metal_aimd_ensure_init(); }
    size_t test_aimd_cap_bytes() const { return metal_aimd_.cap_bytes; }
    size_t test_aimd_ssthresh_bytes() const { return metal_aimd_.ssthresh_bytes; }
    size_t test_aimd_calm_cap_bytes() const { return metal_aimd_env_.calm_cap_bytes; }
    size_t test_aimd_start_cap_bytes() const { return metal_aimd_env_.start_cap_bytes; }
    uint32_t test_aimd_calm_streak() const { return metal_aimd_.calm_streak; }
    bool test_aimd_idle_ai_pending() const { return metal_aimd_.idle_ai_pending; }
    uint64_t test_aimd_known_os_wired_bytes() const { return metal_aimd_.known_os_wired_bytes; }
    uint64_t test_aimd_idle_wired_min_bytes() const { return metal_aimd_.idle_wired_min_bytes; }
    bool test_aimd_was_unwired_idle() const { return metal_aimd_was_unwired_idle_; }
    void set_aimd_idle_ai_pending_for_test(bool on) { metal_aimd_.idle_ai_pending = on; }
    void set_last_shrink_ms_for_test(uint64_t ms) { metal_last_shrink_ms_ = ms; }
    bool test_aimd_24g_fixes_enabled() const { return metal_aimd_24g_fixes_enabled(); }
    strata::poly::MetalPendingFreeSnapshot test_effective_pending_free() const {
        return metal_effective_pending_free();
    }
    strata::poly::MetalPendingFreeSnapshot test_raw_pending_free() const { return metal_pending_free_; }
    size_t test_aimd_eff_proc_fp(const MetalVmStats& vm, size_t alloc, size_t host) const {
        return metal_aimd_eff_proc_fp(vm, alloc, host);
    }
    void set_mock_cache_bytes_direct(size_t b) { metal_cache_bytes_ = b; }
    size_t test_stage_alloc_bytes() const { return metal_stage_alloc_bytes(); }
    void set_mock_stage_for_test(uint8_t* p, size_t bytes) { stage_ = p; stage_bytes_ = bytes; }
    void set_mock_scratch_for_test(float* p) { scratch_ = p; }
    bool test_predict_partial_cache() const { return metal_predict_partial_cache(); }
    void setup_predict_moe_layer_for_test(int n_exp, int n_cached, size_t gu_b, size_t u_b, size_t d_b) {
        constexpr uint32_t kTypeQ8_0 = 8;
        opt_.gpu_experts = true;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = n_cached;
        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.moe_cache = true;
        L.gu_type = L.u_type = L.d_type = kTypeQ8_0;
        L.gu_bytes = gu_b;
        L.u_bytes = u_b;
        L.d_bytes = d_b;
    }
    size_t test_aimd_safe_floor_bytes() const { return metal_aimd_env_.safe_floor_bytes; }
    size_t test_aimd_active_cap_bytes() const { return metal_aimd_active_cap_bytes(); }
    void set_aimd_cap_for_test(size_t cap) { metal_aimd_.cap_bytes = cap; }
    void set_hk_flat_prefill_active_for_test(bool on) { metal_hk_flat_prefill_active_ = on; }
    void set_prompt_active_for_test(bool on) { metal_prompt_active_ = on; }
    void set_in_read_for_test(bool on) { in_read_ = on; }
    bool test_prompt_active_flag() const { return metal_prompt_active_; }
    void test_alloc_h_res(int need_rows, size_t r_bytes) {
        read_rows_ = std::max(read_rows_, need_rows);
        alloc_h_res(need_rows, r_bytes);
    }
    void test_free_h_res() noexcept { free_h_res(); }
    void test_proactive_prompt_headroom(size_t need_bytes) { metal_proactive_prompt_headroom(need_bytes); }
    void set_aimd_baselines(uint64_t anchor_ms, uint64_t swapout, uint64_t swapout_win_base,
                            uint64_t comp_ops, uint64_t decomp_ops, uint64_t comp_pool,
                            uint64_t proc_fp, uint64_t swap_used = UINT64_MAX,
                            uint64_t swap_used_win_base = UINT64_MAX) {
        metal_aimd_rate_anchor_ms_ = anchor_ms;
        metal_swapout_win_start_ms_ = anchor_ms;
        metal_swapout_prev_bytes_ = swapout;
        metal_swapout_window_base_bytes_ = swapout_win_base;
        if (swap_used != UINT64_MAX) {
            metal_swap_prev_bytes_ = swap_used;
            metal_swap_low_bytes_ = swap_used;
            metal_swap_used_win_base_bytes_ =
                (swap_used_win_base != UINT64_MAX) ? swap_used_win_base : swap_used;
        }
        metal_comp_ops_prev_bytes_ = comp_ops;
        metal_decomp_ops_prev_bytes_ = decomp_ops;
        metal_comp_pool_prev_bytes_ = comp_pool;
        metal_proc_fp_prev_bytes_ = proc_fp;
        metal_proc_fp_low_bytes_ = proc_fp;
        metal_aimd_was_unwired_idle_ = false;
    }
    size_t test_evictable_cache_bytes() const { return metal_evictable_cache_bytes(); }
    bool test_mind_memory(bool allow_grow, bool mid_gen) { return metal_mind_memory(allow_grow, mid_gen); }
    MetalHeadroomBreakdown test_headroom_breakdown(bool for_kv_admission) {
        return metal_host_headroom_breakdown(for_kv_admission);
    }
    void set_planar_q6_n8_for_test(bool on) {
        if (layers_.empty()) layers_.resize(1);
        layers_[0].planar_q6_n8 = on;
    }
    void set_reseed_test_cfg(bool uncached, int inplace_env, uint64_t min_free_bytes) {
        pool_uncached_ = uncached;
        metal_pool_reseed_inplace_env_ = inplace_env;
        host_min_free_bytes_ = min_free_bytes;
    }
    void test_rekeep() { rekeep(); }
    void test_pool_reseed() { pool_reseed(); }
    bool test_rekeep_backed_off() const { return rekeep_backed_off_; }
    const char* test_rekeep_backoff_reason() const { return rekeep_backoff_reason_; }
    uint64_t test_pool_reseed_skips() const { return pool_reseed_skips_; }
    void set_end_read_unclamp_env(int v) { metal_end_read_unclamp_env_ = v; }
    void add_mock_cache_bytes(size_t delta) { metal_cache_bytes_ += delta; }
    bool mock_resize_noop = false;

    size_t run_fit_metal_stage_case(uint64_t ram_bytes, int n_exp, int n_cached, size_t step, size_t down,
                                    bool ring_on, size_t stage_min, size_t fit_cap) {
        mock_total_ram = ram_bytes;
        mock_vm = {0, 0, 0, 0, true, 1, 0};
        opt_.metal_balanced = true;
        opt_.stage_fit = true;
        opt_.stage_mib = 0;
        opt_.stage_ring = ring_on;
        metal_stage_ring_ = ring_on;
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        moe_tiles_ = true;
        stage_ = nullptr;
        stage_bytes_ = stage_narrow_ = stage_wide_ = stage_min;
        metal_stage_fit_cap_ = fit_cap;
        n_layer_ = 1;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = n_cached;
        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.moe_cache = true;
        L.gu_step = step;
        L.d_bytes = down;
        L.slot.assign((size_t) n_exp, nullptr);
        dummy_slots_.assign((size_t) std::max(0, n_cached), 1);
        for (int e = 0; e < n_cached && e < n_exp; ++e) L.slot[(size_t) e] = &dummy_slots_[(size_t) e];
        fit_metal_stage();
        return stage_bytes_;
    }

private:
    std::vector<uint8_t> dummy_slots_;

protected:
    MetalVmStats metal_vm_stats() const override {
        ++vm_stats_calls;
        if (!mock_vm_seq.empty()) {
            const size_t i = std::min(mock_vm_seq_idx, mock_vm_seq.size() - 1);
            if (mock_vm_seq_idx + 1 < mock_vm_seq.size()) ++mock_vm_seq_idx;
            return mock_vm_seq[i];
        }
        return mock_vm;
    }
    uint64_t metal_now_ms() const override { return mock_now_ms; }
    uint32_t metal_end_read_settle_sleep_ms() const noexcept override { return 0; }
    std::optional<uint64_t> metal_host_available() const override { return mock_host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override {
        return mock_small_host ? mock_small_host : mock_host;
    }
    uint64_t metal_host_total_bytes() const override { return mock_total_ram; }
    size_t metal_current_allocated_bytes() const override {
        return mock_non_cache_metal + metal_cache_bytes_ + (h_res_buf_.pinned ? h_res_buf_.bytes : 0);
    }
    size_t host_extra_bytes() const override { return mock_host_extra; }
    void metal_resize_cache(size_t limit) override {
        ++resizes;
        last_resize_limit = limit;
        resize_limits.push_back(limit);
        if (!mock_resize_noop && limit != SIZE_MAX) metal_cache_bytes_ = limit;
        if (on_resize) on_resize(limit);
    }
    void on_drop_recordings() override {
        if (on_drop_recordings_cb) on_drop_recordings_cb();
        if (fail_drop_recordings_once) {
            fail_drop_recordings_once = false;
            throw std::runtime_error("injected drop_recordings failure");
        }
    }
    void alloc_caches() override {
        ++alloc_caches_calls;
        if (fail_alloc_caches_once) {
            fail_alloc_caches_once = false;
            throw std::runtime_error("injected alloc_caches failure");
        }
        bound_ptrs_.clear();
        bound_ptrs_.reserve(specs_.size());
        for (const KvBufSpec& s : specs_) {
            alloc_for_draft_ = s.draft;
            void* p = s.per > 0 ? kv_alloc(s.bytes, s.per) : seq_alloc(s.bytes, "test seq buf");
            alloc_for_draft_ = false;
            bound_ptrs_.push_back(p);
        }
    }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<KvBufSpec> specs_;
    std::vector<void*> bound_ptrs_;
};

struct ScopedMetalAimdOffGuard {
    bool had = false;
    std::string prev;
    ScopedMetalAimdOffGuard() {
        if (const char* v = std::getenv("STRATA_METAL_AIMD_UMA")) {
            had = true;
            prev = v;
        }
        setenv("STRATA_METAL_AIMD_UMA", "0", 1);
    }
    ~ScopedMetalAimdOffGuard() {
        if (had) setenv("STRATA_METAL_AIMD_UMA", prev.c_str(), 1);
        else unsetenv("STRATA_METAL_AIMD_UMA");
    }
    ScopedMetalAimdOffGuard(const ScopedMetalAimdOffGuard&) = delete;
    ScopedMetalAimdOffGuard& operator=(const ScopedMetalAimdOffGuard&) = delete;
};
#endif

void test_metal_cover_budget_shrink() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Engine::compute_metal_cover_shrink_target() unit invariants (all platforms)
    // (a) room == 0 with existing overage (budget_target < held_bytes): clears overage + peak instead of only min_cut.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 200 * MiB, 256 * MiB, 3506 * MiB) == 3306 * MiB,
            "room==0 with overage must shrink to budget_target - peak (3306 MiB), not held - min_cut (3894 MiB)");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 200 * MiB, 512 * MiB, 3506 * MiB) == 3306 * MiB,
            "room==0 with overage must shrink to 3306 MiB even with 512 MiB min_cut");

    // (b) Normal case without overage (budget_target >= held_bytes): respects min_cut hysteresis.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 100 * MiB, 200 * MiB, 512 * MiB, 4150 * MiB) ==
                3638 * MiB,
            "normal case without overage must respect min_cut hysteresis");
    require(Engine::compute_metal_cover_shrink_target(400 * MiB, 16 * KiB, 80 * KiB, 0, 400 * MiB + 16 * KiB) ==
                (400 * MiB - 64 * KiB),
            "small cache with min_cut==0 cuts exact peak - room");

    // (c) peak >= budget_target (or delta_cut >= held_bytes) clamps cleanly to 0 without underflow.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 300 * MiB) == 0,
            "budget_target == peak must clamp cleanly to 0");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 150 * MiB) == 0,
            "peak > budget_target must clamp cleanly to 0 without underflow");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 0) == 0,
            "budget_target == 0 must clamp cleanly to 0");
    require(Engine::compute_metal_cover_shrink_target(128 * MiB, 0, 200 * MiB, 256 * MiB, 4000 * MiB) == 0,
            "delta_cut >= held_bytes must clamp cleanly to 0 without underflow");

    // (d) room >= peak returns held_bytes unchanged even if budget_target < held_bytes.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 200 * MiB, 200 * MiB, 512 * MiB, 1000 * MiB) ==
                4150 * MiB,
            "room == peak must return held_bytes unchanged");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 500 * MiB, 200 * MiB, 512 * MiB, 0) == 4150 * MiB,
            "room > peak must return held_bytes unchanged");

    // 1b. Engine::compute_metal_cover_sequential_peak() unit invariants (all platforms)
    {
        using GrowthItem = Engine::MetalCoverGrowthItem;
        using SeqPlan = Engine::MetalCoverSequentialPlan;

        const SeqPlan empty = Engine::compute_metal_cover_sequential_peak({});
        require(empty.peak_bytes == 0 && empty.net_delta_bytes == 0 && empty.transient_freed_bytes == 0,
                "empty growth list must yield zero plan");

        const SeqPlan no_grow = Engine::compute_metal_cover_sequential_peak({
            {64 * MiB, 64 * MiB},
            {64 * MiB, 32 * MiB},
        });
        require(no_grow.peak_bytes == 0 && no_grow.net_delta_bytes == 0 && no_grow.transient_freed_bytes == 0,
                "non-growing buffers must yield zero plan");

        // Single-buffer grow (matches existing MetalCoverBudgetTestEngine 32 KiB -> 64 KiB): peak == new_cap.
        const SeqPlan single = Engine::compute_metal_cover_sequential_peak({{32 * KiB, 64 * KiB}});
        require(single.peak_bytes == 64 * KiB && single.net_delta_bytes == 32 * KiB &&
                    single.transient_freed_bytes == 32 * KiB,
                "single-buffer grow must have peak == new_cap");

        // Qwen4 11-layer NVFP4 252K -> 256K: 22 K/V planes (70.875 -> 72.000 MiB) + 11 idx_pool (31.500 -> 32.000 MiB).
        // Pass idx_pool first (worst-case input order) to verify descending-old-capacity ordering minimizes peak.
        std::vector<GrowthItem> q4_252_to_256_unsorted;
        for (int i = 0; i < 11; ++i) q4_252_to_256_unsorted.push_back({32256 * KiB, 32768 * KiB});
        for (int i = 0; i < 22; ++i) q4_252_to_256_unsorted.push_back({72576 * KiB, 73728 * KiB});
        std::vector<GrowthItem> q4_252_to_256_interleaved;
        for (int i = 0; i < 11; ++i) {
            q4_252_to_256_interleaved.push_back({72576 * KiB, 73728 * KiB});
            q4_252_to_256_interleaved.push_back({72576 * KiB, 73728 * KiB});
            q4_252_to_256_interleaved.push_back({32256 * KiB, 32768 * KiB});
        }
        const size_t q4_all_at_once = 22 * 72 * MiB + 11 * 32 * MiB;  // 1936 MiB
        const SeqPlan p252 = Engine::compute_metal_cover_sequential_peak(q4_252_to_256_unsorted);
        const SeqPlan p252_inter = Engine::compute_metal_cover_sequential_peak(q4_252_to_256_interleaved);
        require(p252.peak_bytes == 97920 * KiB, "252K->256K sequential peak must be 95.625 MiB (vs 1936 MiB sum)");
        require(p252.net_delta_bytes == 30976 * KiB, "252K->256K net_delta must be 30.25 MiB");
        require(p252.transient_freed_bytes == 66944 * KiB, "252K->256K transient_freed must be 65.375 MiB");
        require(p252.transient_freed_bytes < strata::poly::kMetalGrowthMarginBytes,
                "252K->256K transient_freed must stay below 512 MiB refill threshold");
        require(p252.peak_bytes * 20 < q4_all_at_once, "252K->256K sequential peak must achieve >20x reduction");
        require(p252_inter.peak_bytes == p252.peak_bytes && p252_inter.net_delta_bytes == p252.net_delta_bytes &&
                    p252_inter.transient_freed_bytes == p252.transient_freed_bytes,
                "sequential plan must be order-independent due to descending old-capacity sorting");

        // Qwen4 11-layer NVFP4 128K -> 256K jump: 22 K/V (36 -> 72 MiB) + 11 idx_pool (16 -> 32 MiB).
        std::vector<GrowthItem> q4_128_to_256;
        for (int i = 0; i < 11; ++i) q4_128_to_256.push_back({16 * MiB, 32 * MiB});
        for (int i = 0; i < 22; ++i) q4_128_to_256.push_back({36 * MiB, 72 * MiB});
        const SeqPlan p128 = Engine::compute_metal_cover_sequential_peak(q4_128_to_256);
        require(p128.peak_bytes == 984 * MiB, "128K->256K sequential peak must be 984 MiB");
        require(p128.peak_bytes < q4_all_at_once, "128K->256K sequential peak must be strictly below sum(new_cap)");
        require(p128.net_delta_bytes == 968 * MiB, "128K->256K net_delta must be 968 MiB");
        require(p128.transient_freed_bytes == 16 * MiB, "128K->256K transient_freed must be 16 MiB");

        // Large single-buffer transient peak exceeding 512 MiB refill margin.
        const SeqPlan huge_single = Engine::compute_metal_cover_sequential_peak({{600 * MiB, 640 * MiB}});
        require(huge_single.peak_bytes == 640 * MiB && huge_single.net_delta_bytes == 40 * MiB &&
                    huge_single.transient_freed_bytes == 600 * MiB &&
                    huge_single.transient_freed_bytes >= strata::poly::kMetalGrowthMarginBytes,
                "huge single-buffer grow must report >= 512 MiB transient_freed");

        // Overflow guards must throw std::runtime_error.
        for (const std::vector<GrowthItem>& ovf : {
                 std::vector<GrowthItem>{{1024, SIZE_MAX - 1024}, {512, 4096}},
                 std::vector<GrowthItem>{{0, SIZE_MAX / 2 + 1}, {0, SIZE_MAX / 2 + 1}},
             }) {
            bool threw_ovf = false;
            try {
                (void) Engine::compute_metal_cover_sequential_peak(ovf);
            } catch (const std::runtime_error&) {
                threw_ovf = true;
            }
            require(threw_ovf, "sequential peak overflow must throw std::runtime_error");
        }
    }

#if defined(STRATA_GPU_METAL)
    ScopedMetalAimdOffGuard aimd_off;
    // 2. Engine::metal_host_avail_for_budget() pending-free credit in both headroom and target budget.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t small_cap = eng.test_small_ram_cap();
        require(small_cap != SIZE_MAX, "16 GiB must have finite small_cap");

        // Without pending free: small_cap != SIZE_MAX uses metal_small_ram_host_avail(), SIZE_MAX uses metal_host_available().
        eng.mock_host = 1200 * MiB;
        eng.mock_small_host = 2000 * MiB;
        eng.set_pending_free({});
        const auto no_pf_small = eng.test_host_avail_for_budget(small_cap);
        const auto no_pf_large = eng.test_host_avail_for_budget(SIZE_MAX);
        require(no_pf_small && *no_pf_small == 2000 * MiB, "small_cap without pending free uses small_ram_host_avail");
        require(no_pf_large && *no_pf_large == 1200 * MiB, "SIZE_MAX without pending free uses host_available");

        // With pending free (1024 MiB just freed, XNU host_statistics64 completely lagging):
        eng.mock_small_host.reset();
        const strata::poly::MetalVmSample stale_vm{7500 * MiB, 3500 * MiB, 1200 * MiB, 2000 * MiB, true, 2, 0};
        eng.mock_vm = stale_vm;
        eng.mock_host = 1200 * MiB; // below 1536 MiB 16 GiB host reserve
        eng.attach_mock_exp(2000 * MiB);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;

        // Before crediting pending free: headroom is 0 and target_cache_bytes is clamped below held (1664 MiB < 2000 MiB).
        require(eng.test_host_headroom() == 0, "stale 1200 MiB host without pending free must yield 0 headroom");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) == (1200 + 2000 - 1536) * MiB,
                "stale 1200 MiB host without pending free clamps target to 1664 MiB");

        // After crediting 1024 MiB pending free: avail rises to 2224 MiB, headroom rises to 688 MiB,
        // and metal_compute_target_cache_bytes() credits the pending free instead of suppressing refill.
        const strata::poly::MetalPendingFreeSnapshot snap{1024 * MiB, 1200 * MiB, stale_vm};
        eng.set_pending_free(snap);
        const auto pf_avail = eng.test_host_avail_for_budget(small_cap);
        require(pf_avail && *pf_avail == 2224 * MiB,
                "pending free must credit full unreclaimed 1024 MiB against lagging XNU counters");
        require(eng.test_host_headroom() == (2224 - 1536) * MiB,
                "metal_host_headroom() must reflect pending-free credit");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) ==
                    (2224 + 2000 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes,
                "metal_compute_target_cache_bytes() must reflect pending-free credit");

        // Partial XNU reclaim (400 MiB reclaimed via wired drop + reclaimable rise): only remaining 624 MiB credited.
        eng.mock_vm.wired_bytes = 7100 * MiB;
        eng.mock_vm.reclaimable_bytes = 1600 * MiB;
        eng.mock_host = 1500 * MiB;
        const auto partial_avail = eng.test_host_avail_for_budget(small_cap);
        require(partial_avail && *partial_avail == 2224 * MiB,
                "partial XNU reclaim must not double-count reclaimed bytes");

        // Full XNU reclaim (>= 1024 MiB reclaimed): 0 extra credited.
        eng.mock_vm.wired_bytes = 6400 * MiB;
        eng.mock_vm.reclaimable_bytes = 2400 * MiB;
        eng.mock_host = 2300 * MiB;
        const auto full_avail = eng.test_host_avail_for_budget(small_cap);
        require(full_avail && *full_avail == 2400 * MiB,
                "full XNU reclaim must add 0 pending-free credit");
        eng.set_pending_free({});
    }

    // 3. Engine::metal_cover() end-to-end 16 GiB overage + complete XNU lag (no false KvFull).
    {
        MetalCoverBudgetTestEngine cov;
        cov.mock_total_ram = uint64_t(16) << 30;
        cov.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        cov.mock_host = 1500 * MiB; // < 1536 MiB reserve and deliberately stays stale across shrink (XNU lag)
        const size_t cap16 = cov.test_small_ram_cap();
        cov.attach_mock_exp(4150 * MiB);
        cov.mock_non_cache_metal = 3200 * MiB;
        // Set host_extra so non-cache total leaves budget_target = 3506 MiB (644 MiB overage above eff_small_cap).
        cov.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);

        cov.grow(4097); // grows 4096 -> 8192 rows (peak = 64 KiB)
        require(cov.covered() == 8192, "16 GiB overage + XNU lag metal_cover() must grow KV without false KvFull");
        require(cov.resizes == 1 && cov.cache_bytes() == (3506 * MiB - 64 * KiB),
                "metal_cover() must shrink directly to budget_target - peak in 1 resize");
        require(cov.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
    }

    // 4. Engine::metal_cover() bounded retry loop handles residual deficit when 1st shrink leaves room < peak.
    {
        MetalCoverBudgetTestEngine retry;
        retry.mock_total_ram = uint64_t(16) << 30;
        retry.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        retry.mock_host = 1500 * MiB;
        const size_t cap16 = retry.test_small_ram_cap();
        retry.attach_mock_exp(4150 * MiB);
        retry.mock_non_cache_metal = 3200 * MiB;
        retry.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);
        retry.on_resize = [&](size_t) {
            if (retry.resizes == 1) {
                // Concurrent +40 KiB pressure during 1st shrink leaves room = 24 KiB < peak = 64 KiB.
                retry.mock_host_extra += 40 * KiB;
            }
        };

        retry.grow(4097);
        require(retry.covered() == 8192, "metal_cover() retry loop must recover from residual deficit");
        require(retry.resizes == 2 && retry.cache_bytes() == (3506 * MiB - 104 * KiB),
                "metal_cover() retry loop must shrink by exact residual need_more (40 KiB) on 2nd pass");
        require(retry.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ after retry");
    }

    // 5. Unrecoverable memory exhaustion still throws KvFull cleanly and restores metal_pending_free_.
    {
        MetalCoverBudgetTestEngine oom;
        oom.mock_total_ram = uint64_t(16) << 30;
        oom.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        oom.mock_host = 1500 * MiB;
        const size_t cap16 = oom.test_small_ram_cap();
        oom.attach_mock_exp(512 * MiB);
        oom.mock_non_cache_metal = cap16 + 100 * MiB; // non-cache alone exceeds eff_small_cap even after shrinking to 0
        oom.mock_host_extra = 0;

        bool threw_kvfull = false;
        try {
            oom.grow(4097);
        } catch (const strata::poly::KvFull&) {
            threw_kvfull = true;
        }
        require(threw_kvfull, "unrecoverable exhaustion must still throw KvFull");
        require(oom.covered() == 4096, "failed metal_cover() must preserve existing kv_rows_");
        require(oom.cache_bytes() == 0, "failed metal_cover() must have exhausted evictable expert cache first");
        require(oom.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ on KvFull");
    }

    // 6. Multi-buffer (33 KV + 1 non-growing seq_alloc) sequential metal_cover() on simulated 16 GiB:
    //    succeeds when headroom lies strictly between sequential peak (4.625 MiB) and all-at-once sum (55 MiB),
    //    preserves every byte across all buffers, zeroes draft tail, leaves per==0 untouched, and leaks 0 buffers.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        std::vector<Spec> specs;
        specs.push_back({4096, 0, false});  // index 0: fixed seq_alloc (per == 0), must never be reallocated
        for (int i = 0; i < 11; ++i) specs.push_back({16, 1, false});  // 11 smaller idx_pool buffers first
        for (int i = 0; i < 21; ++i) specs.push_back({32, 1, false});  // 21 larger K/V buffers
        specs.push_back({32, 1, true});                                // 1 draft K/V buffer (tail must be zeroed)

        MetalCoverBudgetTestEngine seq(specs, /*max_ctx=*/65536);
        seq.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = seq.test_small_ram_cap();
        seq.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        seq.mock_host = 6000 * MiB;
        seq.mock_non_cache_metal = 1000 * MiB;
        seq.mock_host_extra = 0;

        // First advance to 61440 rows with ample headroom.
        seq.grow(57345);
        require(seq.covered() == 61440, "setup grow must reach 61440 rows");

        // Stamp every buffer (all 33 KV buffers + fixed seq buffer) with distinct deterministic bytes.
        std::vector<size_t> old_caps(seq.buf_count());
        void* const fixed_ptr_before = seq.buf_ptr(0);
        for (size_t i = 0; i < seq.buf_count(); ++i) {
            old_caps[i] = seq.buf_cap(i);
            uint8_t* hv = static_cast<uint8_t*>(strata::gpu::host_view(seq.buf_ptr(i)));
            require(hv != nullptr, "host_view of KV buffer before sequential grow");
            const size_t len = (i == 0) ? 4096u : old_caps[i];
            for (size_t k = 0; k < len; ++k) hv[k] = static_cast<uint8_t>(((i * 31u + k * 7u + 13u) & 0xFFu));
        }

        // Now clamp 16 GiB headroom to 10 MiB with NO evictable experts:
        // 61440 -> 65536 sequential peak = 4.625 MiB <= 10 MiB < 55 MiB old all-at-once sum (previously KvFull!).
        seq.mock_non_cache_metal = cap16 - 10 * MiB;
        seq.mock_host_extra = 0;
        const size_t allocs_before = seq.dev_alloc_count();

        seq.grow(61441);  // grows 61440 -> 65536 rows
        require(seq.covered() == 65536,
                "sequential metal_cover() must succeed with 10 MiB headroom (peak 4.625 MiB vs old 55 MiB sum)");
        require(seq.dev_alloc_count() == allocs_before, "sequential metal_cover() must not leak device allocations");
        require(seq.buf_ptr(0) == fixed_ptr_before && seq.bound_ptr(0) == fixed_ptr_before,
                "per==0 seq_alloc buffer must stay untouched across metal_cover()");

        for (size_t i = 0; i < seq.buf_count(); ++i) {
            require(seq.bound_ptr(i) == seq.buf_ptr(i), "alloc_caches() must rebind every buffer pointer");
            const uint8_t* hv = static_cast<const uint8_t*>(strata::gpu::host_view(seq.buf_ptr(i)));
            require(hv != nullptr, "host_view of KV buffer after sequential grow");
            const size_t check_len = (i == 0) ? 4096u : old_caps[i];
            for (size_t k = 0; k < check_len; ++k) {
                require(hv[k] == static_cast<uint8_t>(((i * 31u + k * 7u + 13u) & 0xFFu)),
                        "sequential migration must preserve every old buffer byte");
            }
            if (i == seq.buf_count() - 1) {
                require(seq.buf_cap(i) > old_caps[i], "draft buffer must have grown");
                for (size_t k = old_caps[i]; k < seq.buf_cap(i); ++k)
                    require(hv[k] == 0, "draft buffer newly grown tail must be zeroed");
            }
        }
    }

    // 7. Multi-buffer shrink on simulated 16 GiB does NOT trigger spurious metal_resize_cache(SIZE_MAX)
    //    double-reload when transient_freed < 512 MiB.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        std::vector<Spec> specs;
        for (int i = 0; i < 11; ++i) specs.push_back({16, 1, false});
        for (int i = 0; i < 22; ++i) specs.push_back({32, 1, false});

        MetalCoverBudgetTestEngine shrink(specs, /*max_ctx=*/65536);
        shrink.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = shrink.test_small_ram_cap();
        shrink.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        shrink.mock_host = 6000 * MiB;
        shrink.mock_non_cache_metal = 1000 * MiB;
        shrink.grow(57345);  // 61440 rows

        // Attach 2000 MiB expert cache and leave only 2 MiB headroom (< 4.625 MiB sequential peak).
        shrink.attach_mock_exp(2000 * MiB);
        shrink.mock_non_cache_metal = cap16 - 2002 * MiB;
        shrink.mock_host_extra = 0;

        shrink.grow(61441);  // 61440 -> 65536 rows: peak = 4.625 MiB, transient_freed = 1.1875 MiB < 512 MiB
        require(shrink.covered() == 65536, "multi-buffer shrink grow must reach 65536 rows");
        require(shrink.resizes == 1 && shrink.resize_limits.size() == 1,
                "transient_freed < 512 MiB must NOT trigger a spurious refill resize");
        require(shrink.resize_limits[0] == (2000 * MiB - strata::poly::kMetalShrinkHysteresisBytes),
                "shrink without overage must respect 512 MiB hysteresis cut");
        require(shrink.cache_bytes() == (2000 * MiB - strata::poly::kMetalShrinkHysteresisBytes),
                "cache_bytes must equal single hysteresis shrink target");
        require(shrink.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
    }

    // 8. Failure rollback & alloc_caches() rebind consistency in sequential metal_cover():
    //    (a) step-0 failure inside metal_invalidate_graphs() frees the new allocation with zero leaks and
    //        leaves bufs_ / kv_rows_ completely untouched;
    //    (b) post-migration failure inside alloc_caches() triggers recovery rebind to live bufs_ pointers,
    //        leaves kv_rows_ unchanged, preserves all data, and permits a clean retry.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        std::vector<Spec> specs;
        for (int i = 0; i < 4; ++i) specs.push_back({16, 1, false});
        for (int i = 0; i < 4; ++i) specs.push_back({32, 1, i == 3});

        MetalCoverBudgetTestEngine fail(specs, /*max_ctx=*/16384);
        fail.mock_total_ram = uint64_t(16) << 30;
        fail.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        fail.mock_host = 6000 * MiB;
        fail.mock_non_cache_metal = 1000 * MiB;

        std::vector<void*> ptrs_before(fail.buf_count());
        std::vector<size_t> caps_before(fail.buf_count());
        for (size_t i = 0; i < fail.buf_count(); ++i) {
            ptrs_before[i] = fail.buf_ptr(i);
            caps_before[i] = fail.buf_cap(i);
            uint8_t* hv = static_cast<uint8_t*>(strata::gpu::host_view(fail.buf_ptr(i)));
            require(hv != nullptr, "host_view before failure test");
            for (size_t k = 0; k < caps_before[i]; ++k)
                hv[k] = static_cast<uint8_t>(((i * 19u + k * 5u + 3u) & 0xFFu));
        }
        const size_t allocs_before = fail.dev_alloc_count();
        const uint64_t bytes_before = fail.dev_alloc_bytes();

        // (a) Step-0 throw inside metal_invalidate_graphs() (via on_drop_recordings).
        fail.fail_drop_recordings_once = true;
        bool threw_drop = false;
        try {
            fail.grow(4097);
        } catch (const std::runtime_error&) {
            threw_drop = true;
        }
        require(threw_drop, "injected drop_recordings failure must propagate");
        require(fail.covered() == 4096, "step-0 failure must leave kv_rows_ unchanged");
        require(fail.dev_alloc_count() == allocs_before && fail.dev_alloc_bytes() == bytes_before,
                "step-0 failure must free replacement buffer without leaking device memory");
        for (size_t i = 0; i < fail.buf_count(); ++i) {
            require(fail.buf_ptr(i) == ptrs_before[i] && fail.buf_cap(i) == caps_before[i] &&
                        fail.bound_ptr(i) == ptrs_before[i],
                    "step-0 failure must leave bufs_ and bound pointers completely unchanged");
        }

        // (b) Post-migration throw inside alloc_caches(): catch block must rebind live bufs_ pointers.
        const unsigned calls_before = fail.alloc_caches_calls;
        fail.fail_alloc_caches_once = true;
        bool threw_rebind = false;
        try {
            fail.grow(4097);
        } catch (const std::runtime_error&) {
            threw_rebind = true;
        }
        require(threw_rebind, "injected alloc_caches failure must propagate");
        require(fail.covered() == 4096, "rebind failure must leave kv_rows_ at old value");
        require(fail.alloc_caches_calls == calls_before + 2,
                "catch block must run recovery alloc_caches() after migrating buffers");
        require(fail.dev_alloc_count() == allocs_before, "rebind failure must not leak old or new buffers");
        for (size_t i = 0; i < fail.buf_count(); ++i) {
            require(fail.bound_ptr(i) == fail.buf_ptr(i),
                    "recovery alloc_caches() must rebind every architecture pointer to live bufs_");
            const uint8_t* hv = static_cast<const uint8_t*>(strata::gpu::host_view(fail.bound_ptr(i)));
            require(hv != nullptr, "host_view after recovery rebind");
            for (size_t k = 0; k < caps_before[i]; ++k) {
                require(hv[k] == static_cast<uint8_t>(((i * 19u + k * 5u + 3u) & 0xFFu)),
                        "recovery rebind must preserve every byte of 0..old_cap");
            }
        }

        // Subsequent retry of the same grow(4097) sees all capacities already >= target and completes cleanly.
        fail.grow(4097);
        require(fail.covered() == 8192, "retry after recovery rebind must advance kv_rows_ cleanly");
        require(fail.dev_alloc_count() == allocs_before, "retry must not leak device allocations");
    }

    // 9. Post-migration refill branch (transient_freed >= kMetalGrowthMarginBytes) is strictly grow-only:
    //    (a) when XNU has faulted the newly-copied KV pages while lagging on frees, refill_target < held
    //        and metal_cover() must NOT trigger a spurious second shrink;
    //    (b) when XNU has reclaimed the net freed bytes, grow-only refill grows cache_bytes() back cleanly.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        // Single buffer: 132 KiB/row, max_ctx=4097 -> 4096 rows = 528 MiB -> 4097 rows = 528 MiB + 132 KiB.
        // peak = 528 MiB + 132 KiB, net_delta = 132 KiB, transient_freed = 528 MiB >= 512 MiB.
        constexpr size_t kRowBytes = 132 * KiB;
        constexpr size_t kOldCap = 4096 * kRowBytes;  // 528 MiB
        constexpr size_t kPeak = 4097 * kRowBytes;    // 528 MiB + 132 KiB
        const std::vector<Spec> specs = {{kRowBytes, 1, false}};

        // (a) XNU charges the newly-faulted KV copy pages while lagging on frees -> NO second shrink.
        {
            MetalCoverBudgetTestEngine lag(specs, /*max_ctx=*/4097);
            lag.mock_total_ram = uint64_t(16) << 30;
            lag.mock_vm = {4000 * MiB, 1000 * MiB, 1536 * MiB, 0, true, 2, 0};
            lag.mock_host = 1536 * MiB;  // exact 16 GiB host reserve -> room == 0
            lag.attach_mock_exp(2000 * MiB);
            lag.mock_non_cache_metal = 2000 * MiB;
            lag.mock_host_extra = 0;

            lag.on_drop_recordings_cb = [&]() {
                // Newly-copied KV pages (kPeak) faulted in XNU while expert + old-KV frees still lag.
                lag.mock_host = 1536 * MiB - kPeak;
                lag.mock_vm.reclaimable_bytes = 1536 * MiB - kPeak;
                lag.mock_vm.wired_bytes = 4000 * MiB + kPeak;
            };

            lag.grow(4097);
            require(lag.covered() == 4097, "transient_freed >= 512 MiB lag case must grow to 4097 rows");
            require(lag.resizes == 1 && lag.resize_limits.size() == 1,
                    "lagging XNU after KV copy page-faults must NOT trigger a spurious second shrink");
            require(lag.resize_limits[0] == (2000 * MiB - kPeak) && lag.cache_bytes() == (2000 * MiB - kPeak),
                    "cache_bytes must stay at initial shrink target without second shrink");
            require(lag.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
        }

        // (b) XNU has caught up and reclaimed the net freed bytes (+528 MiB) -> grow-only refill grows cache back.
        {
            MetalCoverBudgetTestEngine refill(specs, /*max_ctx=*/4097);
            refill.mock_total_ram = uint64_t(16) << 30;
            refill.mock_vm = {4000 * MiB, 1000 * MiB, 1536 * MiB, 0, true, 2, 0};
            refill.mock_host = 1536 * MiB;  // room == 0
            refill.attach_mock_exp(2000 * MiB);
            refill.mock_non_cache_metal = 2000 * MiB;
            refill.mock_host_extra = 0;

            refill.on_drop_recordings_cb = [&]() {
                // XNU reclaimed the net freed bytes (cache_freed - net_delta = kOldCap = 528 MiB).
                refill.mock_host = 1536 * MiB + kOldCap;
                refill.mock_vm.reclaimable_bytes = 1536 * MiB + kOldCap;
                refill.mock_vm.wired_bytes = 4000 * MiB - kOldCap;
            };

            refill.grow(4097);
            const size_t shrunk_to = 2000 * MiB - kPeak;
            const size_t expected_refill = (2000 * MiB - kRowBytes) - strata::poly::kMetalRefillCushionBytes;
            require(refill.covered() == 4097, "transient_freed >= 512 MiB refill case must grow to 4097 rows");
            require(refill.resizes == 2 && refill.resize_limits.size() == 2,
                    "caught-up XNU with transient_freed >= 512 MiB must perform grow-only refill");
            require(refill.resize_limits[0] == shrunk_to, "1st resize must shrink to budget_target - peak");
            require(refill.resize_limits[1] == expected_refill && refill.resize_limits[1] > shrunk_to,
                    "2nd resize must grow cache to expected cushion-damped refill target");
            require(refill.cache_bytes() == expected_refill, "cache_bytes must reflect grow-only refill");
            require(refill.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
        }

        // (c) Partial slab growth before refill throws STILL refreshes VM baseline while restoring metal_pending_free_.
        {
            MetalCoverBudgetTestEngine partial(specs, /*max_ctx=*/4097);
            partial.mock_total_ram = uint64_t(16) << 30;
            partial.mock_vm = {4000 * MiB, 1000 * MiB, 1536 * MiB, 1000 * MiB, true, 2, 50 * MiB};
            partial.mock_host = 1536 * MiB;
            partial.attach_mock_exp(2000 * MiB);
            partial.mock_non_cache_metal = 2000 * MiB;
            partial.mock_host_extra = 0;

            partial.on_drop_recordings_cb = [&]() {
                partial.mock_host = 1536 * MiB + kOldCap;
                partial.mock_vm.reclaimable_bytes = 1536 * MiB + kOldCap;
                partial.mock_vm.wired_bytes = 4000 * MiB - kOldCap;
            };
            partial.on_resize = [&](size_t) {
                if (partial.resizes == 2) {
                    // Simulate swap/swapout moving during partial slab reload before throwing.
                    partial.mock_vm.swap_used_bytes = 1040 * MiB;
                    partial.mock_vm.swapout_bytes = 75 * MiB;
                    throw std::runtime_error("injected post-cover partial refill throw");
                }
            };

            partial.grow(4097);
            require(partial.covered() == 4097 && partial.resizes == 2,
                    "partial post-cover refill throw must preserve completed KV growth");
            require(partial.pending_freed_bytes() == 0,
                    "partial post-cover refill throw must restore metal_pending_free_");
            require(partial.swap_prev_bytes() == 1040 * MiB && partial.swapout_window_base_bytes() == 75 * MiB,
                    "partial post-cover refill throw must still refresh VM swap baseline");
        }
    }
#endif

    std::printf("  [PASS] test_metal_cover_budget_shrink\n");
}

void test_metal_prepare_prompt_kv() {
#if defined(STRATA_GPU_METAL)
    ScopedMetalAimdOffGuard aimd_off;
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Out-of-range / already-covered hints are defensive no-ops and never throw.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 8000 * MiB, 0, true, 1, 0};
        eng.mock_host = 8000 * MiB;
        require(eng.covered() == 4096, "initial cover(1) must cover 4096 rows");

        eng.prepare_prompt_kv(-1);
        eng.prepare_prompt_kv(0);
        eng.prepare_prompt_kv(1024);
        eng.prepare_prompt_kv(4096);
        eng.prepare_prompt_kv(eng.max_context() + 1);
        require(eng.covered() == 4096, "non-positive, already-covered, and > max_context hints must be no-ops");
        require(eng.resizes == 0, "no-op prepare_prompt_kv() must not resize expert cache");

        // Disabled metal_balanced or kv_grow -> no-op.
        eng.set_metal_kv_opts(/*balanced=*/false, /*kv_grow=*/true);
        eng.prepare_prompt_kv(12000);
        require(eng.covered() == 4096, "prepare_prompt_kv() must no-op when metal_balanced is false");
        eng.set_metal_kv_opts(/*balanced=*/true, /*kv_grow=*/false);
        eng.prepare_prompt_kv(12000);
        require(eng.covered() == 4096, "prepare_prompt_kv() must no-op when kv_grow is false");
        eng.set_metal_kv_opts(/*balanced=*/true, /*kv_grow=*/true);

        // 2. Single-shot growth to kv_rows_for(end); subsequent chunk covers become no-ops.
        eng.prepare_prompt_kv(12000);
        require(eng.covered() == 16384, "prepare_prompt_kv(12000) must grow directly to kv_rows_for(12000)=16384");
        eng.grow(8192);
        eng.grow(12000);
        eng.prepare_prompt_kv(12000);
        eng.prepare_prompt_kv(16384);
        require(eng.covered() == 16384, "subsequent chunk cover() / prepare_prompt_kv() must stay at 16384");
    }

    // 3. Single-shot growth under 16 GiB budget shrinks expert cache at most once before chunk loop.
    {
        MetalCoverBudgetTestEngine cov;
        cov.mock_total_ram = uint64_t(16) << 30;
        cov.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        cov.mock_host = 1500 * MiB;
        const size_t cap16 = cov.test_small_ram_cap();
        cov.attach_mock_exp(4150 * MiB);
        cov.mock_non_cache_metal = 3200 * MiB;
        cov.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);

        cov.prepare_prompt_kv(16384);
        require(cov.covered() == 16384, "single-shot prepare_prompt_kv(16384) must cover full prompt");
        require(cov.resizes == 1, "single-shot prepare_prompt_kv(16384) must shrink expert cache only once");
        // Multi-chunk loop afterwards must trigger 0 additional covers or resizes.
        cov.grow(8192);
        cov.grow(12288);
        cov.grow(16384);
        require(cov.resizes == 1, "subsequent prompt chunks after prepare_prompt_kv() must trigger 0 resizes");
        require(cov.pending_freed_bytes() == 0, "prepare_prompt_kv() must leave pending_free cleared");
    }
#endif
    std::printf("  [PASS] test_metal_prepare_prompt_kv\n");
}

void test_metal_end_read_reclaim() {
#if defined(STRATA_GPU_METAL)
    ScopedMetalAimdOffGuard aimd_off;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t kPromptFreed = 492 * MiB;
    constexpr size_t kHeld = 2360 * MiB;
    constexpr size_t kBaseMetal = 4500 * MiB;

    // 1. 16 GiB prompt-buffer reclamation with lagging XNU counters + idempotency on 2nd end_read().
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        // Stale XNU counters: without 492 MiB pending-free credit, host_target = 1500 + 2360 - 1536 = 2324 MiB < 2360 MiB.
        // With 492 MiB pending-free credit, eff_avail = 1992 MiB -> host_target = 2816 MiB, cap_target = 2852 MiB,
        // minus kMetalRefillCushionBytes (256 MiB) -> target = 2560 MiB (+200 MiB grow).
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        size_t observed_pending = 0;
        eng.on_resize = [&](size_t) { observed_pending = eng.pending_freed_bytes(); };

        eng.end_read();
        const size_t expected_target = (1500 + 492 + 2360 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes;
        require(!eng.has_h_res(), "end_read() must free prompt h_res_buf_");
        require(eng.resizes == 1, "end_read() must invoke metal_resize_cache() once after freeing >= 64 MiB");
        require(observed_pending == kPromptFreed,
                "MetalPendingFreeGuard must credit exact freed prompt bytes during end_read() resize");
        require(eng.last_resize_limit == expected_target && eng.cache_bytes() == expected_target,
                "end_read() must grow cache to exact pending-free-credited target");
        require(eng.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ to 0");
        require(eng.last_grow_ms() == eng.mock_now_ms, "end_read() refill must stamp metal_last_grow_ms_");
        require(eng.last_mid_poll_ms() == eng.mock_now_ms,
                "end_read() refill must stamp metal_last_mid_poll_ms_ to let XNU reclaim retired buffers");

        // 2nd end_read() (simulating main.cpp before last token + after prompt loop) must be a no-op.
        eng.end_read();
        require(eng.resizes == 1, "2nd end_read() must be idempotent and not call metal_resize_cache()");
        require(eng.cache_bytes() == expected_target, "2nd end_read() must preserve cache_bytes");
        require(eng.pending_freed_bytes() == 0, "2nd end_read() must leave metal_pending_free_ at 0");
    }

    // 2. freeze_experts_ == true: frees prompt buffers without resizing expert cache.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.set_frozen(true);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "frozen end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "frozen end_read() must never call metal_resize_cache()");
        require(eng.pending_freed_bytes() == 0, "frozen end_read() must leave metal_pending_free_ at 0");
    }

    // 3. all_cached() == true: frees prompt buffers without resizing expert cache.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.set_all_cached_mock(true);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "all_cached end_read() must still free prompt buffers on small-RAM Mac");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "all_cached end_read() must never call metal_resize_cache()");
    }

    // 4. XNU CRITICAL pressure: frees prompt buffers without shrinking or growing expert cache.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {6000 * MiB, 2000 * MiB, 5000 * MiB, 0, true, strata::poly::kMetalVmPressureCritical, 0};
        eng.mock_host = 5000 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "CRITICAL pressure end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "CRITICAL pressure end_read() must not grow or shrink expert cache");
        require(eng.pending_freed_bytes() == 0, "CRITICAL pressure end_read() must leave metal_pending_free_ at 0");
    }

    // 5. External pressure lowers target < held: end_read() frees prompt buffers without shrinking.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1000 * MiB, 0, true, 2, 0};
        eng.mock_host = 1000 * MiB; // even with +492 MiB pending free: 1492 + 2360 - 1536 = 2316 MiB < 2360 MiB
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "tight-host end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "end_read() must never shrink expert cache when target < held");
        require(eng.pending_freed_bytes() == 0, "tight-host end_read() must restore metal_pending_free_ to 0");
    }

    // 6. Freed prompt buffer below 64 MiB threshold: frees buffer without triggering resize churn.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(32 * MiB);

        eng.end_read();
        require(!eng.has_h_res(), "small-buffer end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "freed_prompt < 64 MiB must not trigger end_read() cache resize");
    }

    // 7a. Cache shrunk all the way to 0 slabs (exp_ == nullptr): regrows with kMetalRefillCushionBytes cliff guard.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB; // below 1536 MiB reserve; +492 MiB -> 456 MiB raw, minus 256 MiB cushion -> 200 MiB
        eng.attach_mock_exp(0);
        eng.clear_mock_exp_ptr();
        eng.mock_non_cache_metal = 5500 * MiB;
        eng.mock_host_extra = cap16 - (5500 * MiB + kPromptFreed);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        const size_t expected_zero_target = (1500 + 492 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes;
        require(!eng.has_h_res(), "zero-cache end_read() must free prompt buffers");
        require(eng.resizes == 1 && eng.cache_bytes() == expected_zero_target,
                "zero-cache end_read() must regrow with kMetalRefillCushionBytes cliff margin");
        require(eng.last_mid_poll_ms() == eng.mock_now_ms,
                "zero-cache end_read() regrow must stamp metal_last_mid_poll_ms_");
        require(eng.pending_freed_bytes() == 0, "zero-cache end_read() must restore metal_pending_free_ to 0");
    }

    // 7b. Cliff-edge held == 0 with pre_file_backed far below host_reserve: cushion leaves < 32 MiB -> skips regrow.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1300 * MiB, 0, true, 2, 0};
        eng.mock_host = 1300 * MiB; // +492 MiB -> 1792 - 1536 = 256 MiB raw, minus 256 MiB cushion = 0 < 32 MiB
        eng.attach_mock_exp(0);
        eng.clear_mock_exp_ptr();
        eng.mock_non_cache_metal = 5500 * MiB;
        eng.mock_host_extra = cap16 - (5500 * MiB + kPromptFreed);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "cliff-edge zero-cache end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == 0,
                "cliff-edge zero-cache end_read() must skip regrow to avoid emergency_zero flip-flop");
    }

    // 8. Pageable h_res_buf_ fallback (pinned == false): freed_prompt == 0 Metal bytes -> frees buffer without refill.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(kPromptFreed, /*pinned=*/false);

        eng.end_read();
        require(!eng.has_h_res(), "pageable h_res_buf_ end_read() must free buffer");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "pageable h_res_buf_ releases 0 Metal bytes and must not trigger Metal refill");
    }

    // 9a. STRATA_METAL_END_READ_UNCLAMP=0 rollback (16 GiB) and ungraduated >18 GiB default (24 GiB M3 Pro)
    //     clamp strictly to held + freed_prompt even when unrelated headroom is much larger.
    for (int mode = 0; mode < 2; ++mode) {
        namespace md = strata::poly::metal_detail;
        md::MetalHwTopo m3_pro_24g{};
        m3_pro_24g.is_apple10 = false;
        m3_pro_24g.gpu_gen = 15;
        m3_pro_24g.gpu_cores = 14;
        m3_pro_24g.host_ram_bytes = uint64_t(24) << 30;
        struct TopoReset {
            ~TopoReset() { md::set_hw_topo_override_for_test(nullptr); }
        } topo_reset;
        if (mode == 1) md::set_hw_topo_override_for_test(&m3_pro_24g);
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = mode == 0 ? (uint64_t(16) << 30) : (uint64_t(24) << 30);
        eng.set_end_read_unclamp_env(mode == 0 ? 0 : -1);
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        const size_t small_held = 1000 * MiB;
        const size_t freed_200 = 200 * MiB;
        eng.attach_mock_exp(small_held);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(freed_200);

        eng.end_read();
        require(!eng.has_h_res(), "clamped end_read() must free prompt buffers");
        require(eng.resizes == 1 && eng.last_resize_limit == small_held + freed_200 &&
                    eng.cache_bytes() == small_held + freed_200,
                "clamped end_read() (UNCLAMP=0 or >18 GiB default) must clamp refill target strictly to held + freed_prompt");
    }

    // 9b. <= 18 GiB default (STRATA_METAL_END_READ_UNCLAMP auto ON) skips held + freed_prompt truncation
    //     and grows to full safe target bounded by eff_small_cap / host_reserve / refill cushion.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        const size_t small_held = 1000 * MiB;
        const size_t freed_200 = 200 * MiB;
        eng.attach_mock_exp(small_held);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(freed_200);

        eng.end_read();
        require(!eng.has_h_res(), "unclamped end_read() must free prompt buffers");
        require(eng.resizes == 1 && eng.last_resize_limit > small_held + freed_200 &&
                    eng.cache_bytes() == eng.last_resize_limit,
                "<= 18 GiB unclamped end_read() must grow beyond held + freed_prompt to safe Decode headroom");
    }

    // 10. Active swap_growing (swapout jump against window base) suppresses end_read() refill.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(3000 * MiB, 3000 * MiB, 100 * MiB);
        // swapout_bytes jumped +100 MiB (> 32 MiB kMetalSwapJumpBytes) over swapout_window_base_bytes_
        eng.mock_vm = {6500 * MiB, 2500 * MiB, 2500 * MiB, 3000 * MiB, true, 2, 200 * MiB};
        eng.mock_host = 2500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "swap-thrashing end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "active swap_growing must suppress end_read() refill");
        require(eng.swap_prev_bytes() == 3000 * MiB && eng.swapout_window_base_bytes() == 100 * MiB,
                "suppressed end_read() must preserve VM swap baseline");
    }

    // 11. Target growth below 32 MiB min-grow deadband suppresses end_read() resize.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        const size_t freed_280 = 280 * MiB;
        // host_avail + freed = 1536 + 280 = 1816; host_target = 1816 + 2360 - 1536 = 2640;
        // minus 256 MiB cushion = 2384 MiB -> delta = +24 MiB < 32 MiB min-grow.
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1536 * MiB, 0, true, 2, 0};
        eng.mock_host = 1536 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + freed_280 + kHeld);
        eng.attach_mock_prompt_h_res(freed_280);

        eng.end_read();
        require(!eng.has_h_res(), "deadband end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "target - held < 32 MiB must suppress end_read() resize");
    }

    // 12. 0-slab no-op metal_resize_cache() must NOT wipe VM swap baseline or stamp grow timestamps.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(1000 * MiB, 900 * MiB, 50 * MiB);
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 1010 * MiB, true, 2, 60 * MiB};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);
        eng.mock_resize_noop = true;

        eng.end_read();
        require(eng.resizes == 1 && eng.cache_bytes() == kHeld, "no-op mock resize should run once without growth");
        require(eng.swap_prev_bytes() == 1000 * MiB && eng.swapout_window_base_bytes() == 50 * MiB,
                "0-slab no-op resize must NOT wipe VM swap baseline");
        require(eng.last_grow_ms() == UINT64_MAX && eng.last_mid_poll_ms() == UINT64_MAX,
                "0-slab no-op resize must NOT stamp grow or mid-poll timestamps");
    }

    // 13a. metal_resize_cache() throwing before growing restores metal_pending_free_ and preserves VM baseline.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(1000 * MiB, 900 * MiB, 50 * MiB);
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 1010 * MiB, true, 2, 60 * MiB};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);
        eng.mock_resize_noop = true;
        eng.on_resize = [&](size_t) { throw std::runtime_error("injected resize failure"); };

        eng.end_read();
        require(!eng.has_h_res(), "throwing end_read() must still have freed prompt buffers");
        require(eng.resizes == 1 && eng.cache_bytes() == kHeld, "throwing resize left cache unchanged");
        require(eng.pending_freed_bytes() == 0, "throwing resize must restore metal_pending_free_ to 0");
        require(eng.swap_prev_bytes() == 1000 * MiB && eng.swapout_window_base_bytes() == 50 * MiB,
                "0-growth throw must NOT wipe VM swap baseline");
        require(eng.last_grow_ms() == UINT64_MAX && eng.last_mid_poll_ms() == UINT64_MAX,
                "0-growth throw must NOT stamp grow or mid-poll timestamps");
    }

    // 13b. Partial growth before throw DOES refresh VM baseline and timestamps while restoring metal_pending_free_.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(1000 * MiB, 900 * MiB, 50 * MiB);
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 1010 * MiB, true, 2, 60 * MiB};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);
        eng.mock_resize_noop = true;
        eng.on_resize = [&](size_t) {
            eng.add_mock_cache_bytes(64 * MiB);
            throw std::runtime_error("injected partial-grow failure");
        };

        eng.end_read();
        require(eng.resizes == 1 && eng.cache_bytes() == kHeld + 64 * MiB,
                "partial-growth throw keeps committed slabs");
        require(eng.pending_freed_bytes() == 0, "partial-growth throw must restore metal_pending_free_ to 0");
        require(eng.swap_prev_bytes() == 1010 * MiB && eng.swapout_window_base_bytes() == 60 * MiB,
                "partial-growth throw must refresh VM swap baseline");
        require(eng.last_grow_ms() == eng.mock_now_ms && eng.last_mid_poll_ms() == eng.mock_now_ms,
                "partial-growth throw must stamp grow and mid-poll timestamps");
    }

    // 14. end_read(false) (BYIELD / error recovery) frees prompt buffers without refilling.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read(/*allow_refill=*/false);
        require(!eng.has_h_res(), "end_read(false) must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "end_read(false) must skip expert-cache refill");
        require(eng.pending_freed_bytes() == 0, "end_read(false) must leave metal_pending_free_ at 0");
    }

    // 15. Monotonic single-cushion regression for raw_target in (512 MiB, 768 MiB] under both
    //     held == 0 and pre_below_reserve == true (guards against double-deducting kMetalRefillCushion).
    {
        // 15a. held == 0, raw_target = 540 MiB -> must yield 284 MiB (single 256 MiB cushion, NOT 28 MiB / skipped).
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t freed = 600 * MiB;
            eng.mock_vm = {8000 * MiB, 4000 * MiB, 1476 * MiB, 0, true, 2, 0};
            eng.mock_host = 1476 * MiB; // 1476 + 600 - 1536 = 540 MiB raw
            eng.attach_mock_exp(0);
            eng.clear_mock_exp_ptr();
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 284 * MiB && eng.cache_bytes() == 284 * MiB,
                    "15a: held == 0 at raw_target 540 MiB must apply cushion once (-> 284 MiB)");
        }

        // 15b. held == 0, raw_target = 768 MiB -> must yield 512 MiB (single 256 MiB cushion, NOT 256 MiB).
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t freed = 800 * MiB;
            eng.mock_vm = {8500 * MiB, 4000 * MiB, 1504 * MiB, 0, true, 2, 0};
            eng.mock_host = 1504 * MiB; // 1504 + 800 - 1536 = 768 MiB raw
            eng.attach_mock_exp(0);
            eng.clear_mock_exp_ptr();
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 512 * MiB && eng.cache_bytes() == 512 * MiB,
                    "15b: held == 0 at raw_target 768 MiB must apply cushion once (-> 512 MiB)");
        }

        // 15c. pre_below_reserve == true (held = 100 MiB < 1536 - 1336 = 200 MiB), raw_target = 540 MiB -> 284 MiB.
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t held = 100 * MiB;
            const size_t freed = 640 * MiB;
            eng.mock_vm = {8500 * MiB, 4000 * MiB, 1336 * MiB, 0, true, 2, 0};
            eng.mock_host = 1336 * MiB; // 1336 + 640 + 100 - 1536 = 540 MiB raw
            eng.attach_mock_exp(held);
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 284 * MiB && eng.cache_bytes() == 284 * MiB,
                    "15c: pre_below_reserve at raw_target 540 MiB must apply cushion once (-> 284 MiB)");
        }

        // 15d. pre_below_reserve == true (held = 100 MiB < 1536 - 1336 = 200 MiB), raw_target = 768 MiB -> 512 MiB.
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t held = 100 * MiB;
            const size_t freed = 868 * MiB;
            eng.mock_vm = {8500 * MiB, 4000 * MiB, 1336 * MiB, 0, true, 2, 0};
            eng.mock_host = 1336 * MiB; // 1336 + 868 + 100 - 1536 = 768 MiB raw
            eng.attach_mock_exp(held);
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 512 * MiB && eng.cache_bytes() == 512 * MiB,
                    "15d: pre_below_reserve at raw_target 768 MiB must apply cushion once (-> 512 MiB)");
        }
    }

    // 16. Nested metal_pending_free_ composition in end_read() preserves outer wired + pageable credits and restores them.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {8500 * MiB, 4000 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        strata::poly::MetalPendingFreeSnapshot outer{};
        outer.freed_bytes = 100 * MiB;
        outer.pageable_freed_bytes = 50 * MiB;
        outer.pre_file_backed = 1500 * MiB;
        outer.pre_vm = eng.mock_vm;
        eng.set_pending_free(outer);

        size_t observed_wired = 0;
        size_t observed_pageable = 0;
        eng.on_resize = [&](size_t) {
            observed_wired = eng.pending_freed_bytes();
            observed_pageable = eng.pending_pageable_freed_bytes();
        };

        eng.end_read();
        require(eng.resizes == 1, "16: nested end_read() must still refill");
        require(observed_wired == outer.freed_bytes + kPromptFreed &&
                    observed_pageable == outer.pageable_freed_bytes,
                "16: end_read() must compose freed_prompt onto outer wired + pageable pending-free snapshot");
        require(eng.pending_freed_bytes() == outer.freed_bytes &&
                    eng.pending_pageable_freed_bytes() == outer.pageable_freed_bytes,
                "16: end_read() must restore exact outer metal_pending_free_ snapshot on exit");
    }

    // 17. Opt-in STRATA_METAL_END_READ_SWAP_RECLAIM: strictly default-OFF, net-negative cap under
    //     transient swap_growing or brief CRITICAL -> WARN settle, and fail-closed safety guards.
    {
        constexpr const char* kSwapReclaimEnv = "STRATA_METAL_END_READ_SWAP_RECLAIM";
        const char* orig_env = std::getenv(kSwapReclaimEnv);
        struct SwapReclaimEnvGuard {
            const char* key;
            bool had;
            std::string val;
            ~SwapReclaimEnvGuard() {
                if (had) setenv(key, val.c_str(), 1);
                else unsetenv(key);
            }
        } env_guard{kSwapReclaimEnv, orig_env != nullptr, orig_env ? std::string(orig_env) : std::string()};

        constexpr size_t kFreed1117 = 1117 * MiB;
        constexpr size_t kExpectedGrow1117 = kFreed1117 - (kFreed1117 / 4);
        constexpr uint64_t GiB = uint64_t(1) << 30;

        auto setup_swap_eng = [&](MetalCoverBudgetTestEngine& eng, size_t freed_bytes,
                                  const strata::poly::MetalVmSample& vm,
                                  uint64_t base_swap = 4 * GiB, uint64_t base_swapout = 100 * MiB) {
            eng.mock_total_ram = 16 * GiB;
            eng.set_swap_baseline(base_swap, base_swap, base_swapout);
            eng.mock_vm = vm;
            eng.mock_vm_seq.clear();
            eng.mock_vm_seq_idx = 0;
            eng.vm_stats_calls = 0;
            eng.mock_host = 6000 * MiB;
            eng.attach_mock_exp(kHeld);
            eng.mock_non_cache_metal = 2000 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed_bytes);
        };

        // 17a. With autotune=0 (baseline tier), unset, "0", and invalid values keep exact legacy veto under swap_growing=true.
        {
            struct AutotuneOffGuard {
                AutotuneOffGuard() { strata::poly::metal_detail::set_metal_autotune_override_for_test(0); }
                ~AutotuneOffGuard() { strata::poly::metal_detail::set_metal_autotune_override_for_test(-1); }
            } at_guard;
            for (const char* v : {static_cast<const char*>(nullptr), "0", "invalid"}) {
                if (v) setenv(kSwapReclaimEnv, v, 1);
                else unsetenv(kSwapReclaimEnv);
                MetalCoverBudgetTestEngine eng;
                const strata::poly::MetalVmSample vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                     strata::poly::kMetalVmPressureWarn, 200 * MiB};
                setup_swap_eng(eng, kFreed1117, vm);

                eng.end_read();
                require(!eng.has_h_res(), "17a: blocked end_read() must still free prompt buffers");
                require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                        "17a: STRATA_METAL_END_READ_SWAP_RECLAIM unset/0/invalid must keep legacy swap_growing veto");
                require(eng.swap_prev_bytes() == 4 * GiB && eng.swapout_window_base_bytes() == 100 * MiB,
                        "17a: blocked end_read() must preserve VM swap baseline");
            }
        }

        // 17b. =1 with swap_growing=true and 1117 MiB freed grows strictly within net-negative cap and refreshes VM baseline.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB + 64 * MiB, true,
                                                 strata::poly::kMetalVmPressureWarn, 250 * MiB};
            setup_swap_eng(eng, kFreed1117, vm);

            eng.end_read();
            require(!eng.has_h_res(), "17b: swap-reclaim end_read() must free prompt buffers");
            require(eng.resizes == 1 && eng.last_resize_limit == kHeld + kExpectedGrow1117 &&
                        eng.cache_bytes() == kHeld + kExpectedGrow1117,
                    "17b: STRATA_METAL_END_READ_SWAP_RECLAIM=1 must grow to exact net-negative cap for 1117 MiB freed");
            require(eng.swap_prev_bytes() == vm.swap_used_bytes &&
                        eng.swapout_window_base_bytes() == vm.swapout_bytes,
                    "17b: successful swap-reclaim grow must refresh VM swap baseline");
            require(eng.last_grow_ms() == eng.mock_now_ms && eng.last_mid_poll_ms() == eng.mock_now_ms,
                    "17b: successful swap-reclaim grow must stamp grow and mid-poll timestamps");
            require(eng.pending_freed_bytes() == 0, "17b: must restore metal_pending_free_ to 0");
        }

        // 17c. =1 with 600 MiB freed leaves >= 256 MiB returned to XNU (cap = held + 344 MiB).
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                 strata::poly::kMetalVmPressureWarn, 250 * MiB};
            setup_swap_eng(eng, 600 * MiB, vm);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == kHeld + 344 * MiB &&
                        eng.cache_bytes() == kHeld + 344 * MiB,
                    "17c: 600 MiB freed must leave >= 256 MiB returned to XNU (cap = held + 344 MiB)");
        }

        // 17d. =1 with transient CRITICAL -> unknown(0) -> WARN settles on attempt 2 (unknown must not clear
        //      CRITICAL) and grows strictly within net-negative cap even when swap_growing is false.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample crit_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                      strata::poly::kMetalVmPressureCritical, 100 * MiB};
            const strata::poly::MetalVmSample unknown_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                         0u, 100 * MiB};
            const strata::poly::MetalVmSample warn_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                      strata::poly::kMetalVmPressureWarn, 100 * MiB};
            setup_swap_eng(eng, kFreed1117, crit_vm);
            // [0] want_free_prompt, [1] pre_vm, [2] post_vm, [3] attempt 0 (CRITICAL),
            // [4] attempt 1 (unknown=0, must keep polling), [5] attempt 2 (WARN, settles!).
            eng.mock_vm_seq = {crit_vm, crit_vm, crit_vm, crit_vm, unknown_vm, warn_vm};

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == kHeld + kExpectedGrow1117 &&
                        eng.cache_bytes() == kHeld + kExpectedGrow1117,
                    "17d: transient CRITICAL -> unknown -> WARN settle must grow strictly within net-negative cap");
            require(eng.vm_stats_calls >= 6 && eng.mock_vm_seq_idx == eng.mock_vm_seq.size() - 1,
                    "17d: settle loop must continue past unknown(0) poll to confirmed WARN poll");
        }

        // 17e. =1 with persistent CRITICAL across all 3 settle polls stays blocked.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample crit_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                      strata::poly::kMetalVmPressureCritical, 100 * MiB};
            setup_swap_eng(eng, kFreed1117, crit_vm);

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "17e: persistent CRITICAL must remain blocked even with STRATA_METAL_END_READ_SWAP_RECLAIM=1");
            require(eng.vm_stats_calls == 6,
                    "17e: persistent CRITICAL must poll metal_vm_stats() for want_free_prompt + pre_vm + post_vm + 3 settle attempts");
        }

        // 17f. =1 with swap_used >= 12 GiB calm ceiling stays blocked.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample high_swap{4000 * MiB, 2000 * MiB, 6000 * MiB, 12 * GiB, true,
                                                        strata::poly::kMetalVmPressureWarn, 250 * MiB};
            setup_swap_eng(eng, kFreed1117, high_swap, /*base_swap=*/11 * GiB, /*base_swapout=*/100 * MiB);

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "17f: swap_used >= 12 GiB calm ceiling must stay blocked");
            require(eng.swap_prev_bytes() == 11 * GiB && eng.swapout_window_base_bytes() == 100 * MiB,
                    "17f: swap-ceiling veto must preserve VM swap baseline");
        }

        // 17g. =1 with freed_prompt < 512 MiB stays blocked under swap_growing=true.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                 strata::poly::kMetalVmPressureWarn, 250 * MiB};
            setup_swap_eng(eng, 511 * MiB, vm);

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "17g: freed_prompt < 512 MiB must stay blocked under swap_growing=true");
            require(eng.swap_prev_bytes() == 4 * GiB && eng.swapout_window_base_bytes() == 100 * MiB,
                    "17g: below-512MiB veto must preserve VM swap baseline");
        }

        // 17h. =1 with invalid VM samples across all 3 CRITICAL settle polls stays CRITICAL and blocked.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample crit_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                      strata::poly::kMetalVmPressureCritical, 100 * MiB};
            const strata::poly::MetalVmSample bad_vm{0, 0, 0, 0, false, 0, 0};
            setup_swap_eng(eng, kFreed1117, crit_vm);
            eng.mock_vm_seq = {crit_vm, crit_vm, crit_vm, bad_vm, bad_vm, bad_vm};

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "17h: invalid VM samples during CRITICAL settle must stay blocked");
            require(eng.vm_stats_calls == 6,
                    "17h: invalid VM samples must exhaust all 3 settle polls without clearing CRITICAL");
        }

        // 17i. =1 with unknown pressure (valid=true, pressure=0, sysctl failure) across all 3 settle polls stays blocked.
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample crit_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                      strata::poly::kMetalVmPressureCritical, 100 * MiB};
            const strata::poly::MetalVmSample unknown_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                         0u, 100 * MiB};
            setup_swap_eng(eng, kFreed1117, crit_vm);
            eng.mock_vm_seq = {crit_vm, crit_vm, crit_vm, unknown_vm, unknown_vm, unknown_vm};

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "17i: unknown pressure (sysctl failure) must never clear CRITICAL");
            require(eng.vm_stats_calls == 6,
                    "17i: unknown pressure must exhaust all 3 settle polls without entering reclaim");
        }

        // 17j. =1 settled CRITICAL -> WARN with swap_growing=false and swap_used >= 12 GiB short-circuits
        //      at can_attempt_reclaim without entering metal_compute_target_cache_bytes().
        {
            setenv(kSwapReclaimEnv, "1", 1);
            MetalCoverBudgetTestEngine eng;
            const strata::poly::MetalVmSample crit_vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 12 * GiB, true,
                                                      strata::poly::kMetalVmPressureCritical, 100 * MiB};
            const strata::poly::MetalVmSample high_swap_warn{4000 * MiB, 2000 * MiB, 6000 * MiB, 12 * GiB, true,
                                                             strata::poly::kMetalVmPressureWarn, 100 * MiB};
            setup_swap_eng(eng, kFreed1117, crit_vm, /*base_swap=*/12 * GiB, /*base_swapout=*/100 * MiB);
            eng.mock_vm_seq = {crit_vm, crit_vm, crit_vm, high_swap_warn};

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "17j: settled CRITICAL with swap_used >= 12 GiB must stay blocked");
            require(eng.vm_stats_calls == 4,
                    "17j: settled CRITICAL at swap ceiling must skip metal_compute_target_cache_bytes()");
        }

        // 17k. Tier-default graduation strictly on apple9-m4-16g under autotune=1, with explicit =0 / autotune=0
        //      rollback and zero extrapolation to apple9-m3-24g.
        {
            namespace md = strata::poly::metal_detail;
            struct TopoAutotuneGuard {
                TopoAutotuneGuard() { md::set_metal_m3_broad_opt_override_for_test(0); }
                ~TopoAutotuneGuard() {
                    md::set_hw_topo_override_for_test(nullptr);
                    md::set_metal_autotune_override_for_test(-1);
                    md::set_metal_m3_broad_opt_override_for_test(-1);
                }
            } topo_guard;

            md::MetalHwTopo m4_16g{};
            m4_16g.is_apple10 = false;
            m4_16g.gpu_gen = 16;
            m4_16g.gpu_cores = 10;
            m4_16g.host_ram_bytes = 16 * GiB;

            md::MetalHwTopo m3_24g{};
            m3_24g.is_apple10 = false;
            m3_24g.gpu_gen = 15;
            m3_24g.gpu_cores = 10;
            m3_24g.host_ram_bytes = 24 * GiB;

            const strata::poly::MetalVmSample vm{4000 * MiB, 2000 * MiB, 6000 * MiB, 4 * GiB, true,
                                                 strata::poly::kMetalVmPressureWarn, 200 * MiB};

            // (i) Unset env on m4_16g with autotune=1 enables swap-reclaim cleanly.
            unsetenv(kSwapReclaimEnv);
            md::set_hw_topo_override_for_test(&m4_16g);
            md::set_metal_autotune_override_for_test(1);
            {
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 1 && eng.last_resize_limit == kHeld + kExpectedGrow1117 &&
                            eng.cache_bytes() == kHeld + kExpectedGrow1117,
                        "17k: unset STRATA_METAL_END_READ_SWAP_RECLAIM on m4_16g (autotune=1) must enable reclaim");
            }

            // (ii) Explicit =0 (and invalid) overrides m4_16g tier default back to legacy veto.
            for (const char* off_v : {"0", "invalid"}) {
                setenv(kSwapReclaimEnv, off_v, 1);
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                        "17k: explicit STRATA_METAL_END_READ_SWAP_RECLAIM=0/invalid must disable reclaim on m4_16g");
            }

            // (iii) autotune=0 disables tier default on m4_16g when env is unset.
            unsetenv(kSwapReclaimEnv);
            md::set_metal_autotune_override_for_test(0);
            {
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                        "17k: autotune=0 must disable swap-reclaim on m4_16g when env is unset");
            }

            // (iv) m3_24g with autotune=1 and unset env graduates swap-reclaim ON; explicit =0 / autotune=0 roll back.
            md::set_hw_topo_override_for_test(&m3_24g);
            md::set_metal_autotune_override_for_test(1);
            {
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 1 && eng.last_resize_limit == kHeld + kExpectedGrow1117 &&
                            eng.cache_bytes() == kHeld + kExpectedGrow1117,
                        "17k: unset STRATA_METAL_END_READ_SWAP_RECLAIM on m3_24g (autotune=1) must enable reclaim");
            }
            for (const char* off_v : {"0", "invalid"}) {
                setenv(kSwapReclaimEnv, off_v, 1);
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                        "17k: explicit STRATA_METAL_END_READ_SWAP_RECLAIM=0/invalid must disable reclaim on m3_24g");
            }
            unsetenv(kSwapReclaimEnv);
            md::set_metal_autotune_override_for_test(0);
            {
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                        "17k: autotune=0 must disable swap-reclaim on m3_24g when env is unset");
            }

            // (v) Layer 1 apple9-stream-base (m3_pro_14c_24g) enables swap-reclaim, while non-streaming
            //     apple9-base (m4_pro_20c_48g), Apple8 (M2), and Apple11 keep legacy veto!
            md::MetalHwTopo m3_pro_14c_24g{};
            m3_pro_14c_24g.is_apple10 = false;
            m3_pro_14c_24g.gpu_gen = 15;
            m3_pro_14c_24g.gpu_cores = 14;
            m3_pro_14c_24g.host_ram_bytes = 24 * GiB;
            md::set_hw_topo_override_for_test(&m3_pro_14c_24g);
            md::set_metal_autotune_override_for_test(1);
            {
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 1 && eng.last_resize_limit == kHeld + kExpectedGrow1117 &&
                            eng.cache_bytes() == kHeld + kExpectedGrow1117,
                        "17k: m3_pro_14c_24g (apple9-stream-base) with unset swap-reclaim must enable reclaim");
            }
            md::MetalHwTopo m4_pro_20c_48g{};
            m4_pro_20c_48g.is_apple10 = false;
            m4_pro_20c_48g.gpu_gen = 16;
            m4_pro_20c_48g.gpu_cores = 20;
            m4_pro_20c_48g.host_ram_bytes = 48 * GiB;
            md::MetalHwTopo m2_10c_24g{};
            m2_10c_24g.is_apple10 = false;
            m2_10c_24g.gpu_gen = 14;
            m2_10c_24g.gpu_cores = 10;
            m2_10c_24g.host_ram_bytes = 24 * GiB;
            md::MetalHwTopo m6_12c_24g{};
            m6_12c_24g.is_apple10 = true;
            m6_12c_24g.is_apple11 = true;
            m6_12c_24g.gpu_gen = 18;
            m6_12c_24g.gpu_cores = 12;
            m6_12c_24g.host_ram_bytes = 24 * GiB;
            for (const md::MetalHwTopo* off_t : {&m4_pro_20c_48g, &m2_10c_24g, &m6_12c_24g}) {
                md::set_hw_topo_override_for_test(off_t);
                MetalCoverBudgetTestEngine eng;
                setup_swap_eng(eng, kFreed1117, vm);
                eng.end_read();
                require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                        "17k: non-streaming / Apple8 / Apple11 must keep legacy swap-reclaim veto");
            }
        }
    }
#endif
    std::printf("  [PASS] test_metal_end_read_reclaim\n");
}

void test_metal_aimd_uma_engine() {
#if defined(STRATA_GPU_METAL)
    constexpr size_t MiB = size_t(1) << 20;
    constexpr uint64_t GiB = uint64_t(1) << 30;
    constexpr const char* kAimdEnv = "STRATA_METAL_AIMD_UMA";

    const char* orig_env = std::getenv(kAimdEnv);
    struct AimdEnvAutotuneGuard {
        const char* key;
        bool had;
        std::string val;
        ~AimdEnvAutotuneGuard() {
            if (had) setenv(key, val.c_str(), 1);
            else unsetenv(key);
            strata::poly::metal_detail::set_hw_topo_override_for_test(nullptr);
            strata::poly::metal_detail::set_metal_autotune_override_for_test(-1);
        }
    } guard{kAimdEnv, orig_env != nullptr, orig_env ? std::string(orig_env) : std::string()};

    auto make_aimd_vm = [](uint64_t wired, uint64_t comp_pool, uint64_t reclaim, uint64_t swap_used,
                           uint32_t pressure, uint64_t swapout, uint64_t fp, uint64_t comp_ops,
                           uint64_t decomp_ops) {
        strata::poly::MetalVmSample vm{};
        vm.wired_bytes = wired;
        vm.compressor_bytes = comp_pool;
        vm.reclaimable_bytes = reclaim;
        vm.swap_used_bytes = swap_used;
        vm.valid = true;
        vm.pressure_level = pressure;
        vm.swapout_bytes = swapout;
        vm.proc_phys_footprint_bytes = fp;
        vm.proc_phys_footprint_valid = true;
        vm.compressions_bytes = comp_ops;
        vm.decompressions_bytes = decomp_ops;
        return vm;
    };

    // 1. Layer-2 verified apple9-m4-16g, apple9-m3-24g, and apple10-m5-16g default-ON whitelist,
    //    all other tiers default-OFF, explicit =0/=1 overrides, and atomic STRATA_METAL_AUTOTUNE=0 rollback.
    {
        namespace md = strata::poly::metal_detail;
        auto make_topo = [&](bool is_a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = is_a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib * GiB;
            return t;
        };
        const md::MetalHwTopo m4_16g      = make_topo(false, 16, 10, 16);
        const md::MetalHwTopo m3_24g      = make_topo(false, 15, 10, 24);
        const md::MetalHwTopo m5_8c_16g   = make_topo(true,  17,  8, 16);
        const md::MetalHwTopo m5_8c_18g   = make_topo(true,  17,  8, 18);
        const md::MetalHwTopo m3_16g      = make_topo(false, 15, 10, 16);
        const md::MetalHwTopo m3_pro_24g  = make_topo(false, 15, 14, 24);
        const md::MetalHwTopo m5_10c_16g  = make_topo(true,  17, 10, 16);
        const md::MetalHwTopo m5_8c_24g   = make_topo(true,  17,  8, 24);
        const md::MetalHwTopo m5_pro_64g  = make_topo(true,  17, 20, 64);

        MetalCoverBudgetTestEngine eng;
        for (const md::MetalHwTopo* t : {&m4_16g, &m3_24g, &m5_8c_16g, &m5_8c_18g}) {
            md::set_hw_topo_override_for_test(t);
            md::set_metal_autotune_override_for_test(1);
            unsetenv(kAimdEnv);
            require(eng.test_aimd_uma_enabled(),
                    "AIMD-1: unset STRATA_METAL_AIMD_UMA must default ON on verified apple9-m4-16g / apple9-m3-24g / apple10-m5-16g");
            setenv(kAimdEnv, "0", 1);
            require(!eng.test_aimd_uma_enabled(),
                    "AIMD-1: STRATA_METAL_AIMD_UMA=0 must roll back to OFF on verified Layer 2 tiers");
            unsetenv(kAimdEnv);
            md::set_metal_autotune_override_for_test(0);
            require(!eng.test_aimd_uma_enabled(),
                    "AIMD-1: STRATA_METAL_AUTOTUNE=0 must atomically disable AIMD on verified Layer 2 tiers");
            setenv(kAimdEnv, "1", 1);
            require(!eng.test_aimd_uma_enabled(),
                    "AIMD-1: STRATA_METAL_AUTOTUNE=0 must atomically disable AIMD even when STRATA_METAL_AIMD_UMA=1");
        }
        for (const md::MetalHwTopo* t : {&m3_16g, &m3_pro_24g, &m5_10c_16g, &m5_8c_24g, &m5_pro_64g}) {
            md::set_hw_topo_override_for_test(t);
            md::set_metal_autotune_override_for_test(1);
            unsetenv(kAimdEnv);
            require(!eng.test_aimd_uma_enabled(),
                    "AIMD-1: unset STRATA_METAL_AIMD_UMA must stay OFF outside verified apple9-m4-16g / apple9-m3-24g / apple10-m5-16g");
            setenv(kAimdEnv, "0", 1);
            require(!eng.test_aimd_uma_enabled(), "AIMD-1: STRATA_METAL_AIMD_UMA=0 must be OFF");
            setenv(kAimdEnv, "1", 1);
            require(eng.test_aimd_uma_enabled(),
                    "AIMD-1: STRATA_METAL_AIMD_UMA=1 with autotune=1 must enable AIMD on opt-in tiers");
            md::set_metal_autotune_override_for_test(0);
            require(!eng.test_aimd_uma_enabled(),
                    "AIMD-1: STRATA_METAL_AUTOTUNE=0 must atomically disable AIMD even when STRATA_METAL_AIMD_UMA=1");
        }
        md::set_hw_topo_override_for_test(nullptr);
    }

    setenv(kAimdEnv, "1", 1);
    strata::poly::metal_detail::set_metal_autotune_override_for_test(1);

    // 2. 1s idle polling comp_ops accumulation (no false Calm AI) + 500ms mid_gen heavy swapout burst shrink.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.mock_now_ms = 100000;
        eng.mock_host = 4000 * MiB;
        eng.mock_vm = make_aimd_vm(5000 * MiB, 1000 * MiB, 6000 * MiB, 2 * GiB,
                                   strata::poly::kMetalVmPressureWarn, 100 * MiB, 4000 * MiB,
                                   500 * MiB, 200 * MiB);
        eng.test_aimd_ensure_init();
        const size_t cap0 = eng.test_aimd_cap_bytes();
        const size_t held = std::min<size_t>(size_t(3000) * MiB, cap0 / 2);
        const size_t non_cache = cap0 > held + size_t(600) * MiB ? cap0 - held - size_t(600) * MiB : size_t(512) * MiB;
        eng.attach_mock_exp(held);
        eng.mock_non_cache_metal = non_cache;
        const uint64_t fp0 = uint64_t(non_cache + held);
        eng.mock_vm.wired_bytes = fp0 + 200 * MiB; // active (!unwired_idle)
        eng.mock_vm.proc_phys_footprint_bytes = fp0;
        eng.set_aimd_baselines(100000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1000 * MiB, fp0, 2 * GiB, 2 * GiB);

        // 1s idle polls at t+1s..t+4s adding +150 MiB/s comp_ops: rate anchor must stay pinned at 100000
        // so accumulated comp_ops reaches Hold (>=256M) instead of resetting to Calm every second!
        for (int sec = 1; sec <= 4; ++sec) {
            eng.mock_now_ms = 100000 + uint64_t(sec) * 1000;
            eng.mock_vm.compressions_bytes = 500 * MiB + uint64_t(sec) * 150 * MiB;
            const bool did_resize = eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false);
            require(!did_resize && eng.resizes == 0 && eng.test_aimd_cap_bytes() == cap0,
                    "AIMD-2: 1s idle comp_ops +150 MiB/s must not trigger false Calm AI grow");
            require(eng.test_aimd_rate_anchor_ms() == 100000,
                    "AIMD-2: intermediate <5s poll must keep rate anchor pinned");
        }
        // At t+5s (dt == 5000ms): rate window rolls forward cleanly.
        eng.mock_now_ms = 105000;
        eng.mock_vm.compressions_bytes = 1250 * MiB;
        require(!eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false),
                "AIMD-2: t+5s window boundary under Hold must not resize");
        require(eng.test_aimd_rate_anchor_ms() == 105000 && eng.comp_ops_prev_bytes() == 1250 * MiB,
                "AIMD-2: dt>=5000ms must advance rate anchor and per-step baselines");

        // 500ms mid_gen swapout burst: +150M/+120M at 105500 (Severe non-heavy -> deferred),
        // then +300M/+240M at 106000 (heavy_severe -> immediate mid_gen shrink!).
        eng.mock_now_ms = 105500;
        eng.mock_vm.swapout_bytes = 250 * MiB;
        eng.mock_vm.swap_used_bytes = 2 * GiB + 120 * MiB;
        require(!eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/true) && eng.resizes == 0,
                "AIMD-2: non-heavy mid_gen swapout at 500ms must defer while preserving rate anchor");
        require(eng.test_aimd_rate_anchor_ms() == 105000 && eng.test_aimd_cap_bytes() == cap0,
                "AIMD-2: deferred mid_gen poll must keep rate anchor pinned");

        eng.mock_now_ms = 106000;
        eng.mock_vm.swapout_bytes = 400 * MiB; // +300 MiB > 256M
        eng.mock_vm.swap_used_bytes = 2 * GiB + 240 * MiB; // +240 MiB > 192M -> heavy_severe!
        require(eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/true),
                "AIMD-2: accumulated heavy_severe mid_gen swapout burst at 1000ms must trigger immediate shrink");
        require(eng.resizes == 1 && eng.cache_bytes() < held && eng.test_aimd_cap_bytes() < cap0,
                "AIMD-2: mid_gen heavy_severe burst must shrink cache and cut AIMD cap");
        require(eng.swapout_window_base_bytes() == 400 * MiB &&
                    eng.swap_used_win_base_bytes() == 2 * GiB + 240 * MiB &&
                    eng.test_aimd_rate_anchor_ms() == 106000,
                "AIMD-2: mid_gen shrink must refresh swapout/swap_used window base and rate anchor");
    }

    // 3. No-op MD (mock_resize_noop) on Severe swap-win (>192M/>96M) must reset rolling window once,
    //    preserve ssthresh on 1st external MD (proc_fp_growing==false), and NEVER cascade to safe_floor.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.mock_now_ms = 200000;
        eng.mock_host = 4000 * MiB;
        eng.mock_vm = make_aimd_vm(5000 * MiB, 1000 * MiB, 6000 * MiB, 2 * GiB + 120 * MiB,
                                   strata::poly::kMetalVmPressureWarn, 320 * MiB, 4000 * MiB,
                                   500 * MiB, 200 * MiB);
        eng.test_aimd_ensure_init();
        const size_t cap0 = eng.test_aimd_cap_bytes();
        const size_t held = std::min<size_t>(size_t(3000) * MiB, cap0 / 2);
        const size_t non_cache = cap0 > held + size_t(400) * MiB ? cap0 - held - size_t(400) * MiB : size_t(512) * MiB;
        eng.attach_mock_exp(held);
        eng.mock_non_cache_metal = non_cache;
        eng.mock_resize_noop = true;
        const uint64_t fp0 = uint64_t(non_cache + held);
        eng.mock_vm.wired_bytes = fp0 + 200 * MiB; // active (!unwired_idle)
        eng.mock_vm.proc_phys_footprint_bytes = fp0;
        eng.set_aimd_baselines(200000, 320 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1000 * MiB, fp0,
                               2 * GiB + 120 * MiB, 2 * GiB);

        // First poll sees win_so = 220M > 192M && win_sw_u = 120M > 96M -> Severe ("swap-win") MD cut.
        eng.mock_now_ms = 201000;
        require(!eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false),
                "AIMD-3: no-op shrink returns false when cache bytes did not change");
        const size_t cap1 = eng.test_aimd_cap_bytes();
        const size_t ssthresh1 = eng.test_aimd_ssthresh_bytes();
        require(cap1 < cap0 && ssthresh1 == cap0,
                "AIMD-3: 1st external Severe must cut cap_bytes once while preserving ssthresh at prev_cap");
        require(eng.swapout_window_base_bytes() == 320 * MiB &&
                    eng.swap_used_win_base_bytes() == 2 * GiB + 120 * MiB &&
                    eng.test_aimd_rate_anchor_ms() == 201000,
                "AIMD-3: no-op MD must still reset rolling swap window and rate anchor");

        // 5 consecutive quiet 1s polls with 0 new swapout must NOT cascade cap_bytes or ssthresh further!
        for (int sec = 1; sec <= 5; ++sec) {
            eng.mock_now_ms = 201000 + uint64_t(sec) * 1000;
            (void) eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false);
            require(eng.test_aimd_cap_bytes() == cap1 && eng.test_aimd_ssthresh_bytes() == ssthresh1,
                    "AIMD-3: quiet polls after no-op MD must keep cap_bytes and ssthresh flat (no floor cascade)");
        }
    }

    // 4. end_read() under AIMD: (a) transient CRITICAL -> unknown -> WARN settles to Mild net-negative reclaim;
    //    (b) persistent CRITICAL pauses refill and advances per-step baselines while preserving swapout_window_base.
    {
        constexpr size_t kHeld = size_t(2000) * MiB;
        constexpr size_t kFreed = size_t(1000) * MiB;
        constexpr size_t kNonCache = size_t(1000) * MiB;
        constexpr size_t kNetGrow = kFreed - size_t(256) * MiB; // 744 MiB

        // 4a. Transient CRITICAL -> unknown(0) -> WARN settles cleanly.
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = 16 * GiB;
            eng.mock_now_ms = 300000;
            eng.mock_host = 4000 * MiB;
            const auto base_vm = make_aimd_vm(5000 * MiB, 1000 * MiB, 6000 * MiB, 2 * GiB,
                                              strata::poly::kMetalVmPressureWarn, 100 * MiB,
                                              uint64_t(kNonCache + kHeld + kFreed), 500 * MiB, 200 * MiB);
            eng.mock_vm = base_vm;
            eng.test_aimd_ensure_init();
            eng.attach_mock_exp(kHeld);
            eng.mock_non_cache_metal = kNonCache;
            eng.attach_mock_prompt_h_res(kFreed);
            eng.set_aimd_baselines(300000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1000 * MiB,
                                   uint64_t(kNonCache + kHeld + kFreed), 2 * GiB, 2 * GiB);

            auto crit_vm = base_vm;
            crit_vm.pressure_level = strata::poly::kMetalVmPressureCritical;
            auto unk_vm = base_vm;
            unk_vm.pressure_level = 0u;
            // [0] pre_vm, [1] post_vm (CRITICAL), [2] poll 0 (CRITICAL), [3] poll 1 (unknown=0), [4] poll 2 (WARN).
            eng.mock_vm_seq = {crit_vm, crit_vm, crit_vm, unk_vm, base_vm};
            eng.mock_vm_seq_idx = 0;
            eng.vm_stats_calls = 0;

            eng.end_read();
            require(!eng.has_h_res(), "AIMD-4a: end_read must free prompt buffers");
            require(eng.resizes == 1 && eng.last_resize_limit == kHeld + kNetGrow &&
                        eng.cache_bytes() == kHeld + kNetGrow,
                    "AIMD-4a: settled CRITICAL -> WARN must promote to Mild net-negative reclaim (+744 MiB)");
        }

        // 4b. Persistent CRITICAL pauses refill, updates per-step snapshots, preserves swapout_window_base.
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = 16 * GiB;
            eng.mock_now_ms = 310000;
            eng.mock_host = 4000 * MiB;
            const auto init_vm = make_aimd_vm(5000 * MiB, 1000 * MiB, 6000 * MiB, 2 * GiB,
                                              strata::poly::kMetalVmPressureWarn, 100 * MiB,
                                              uint64_t(kNonCache + kHeld + kFreed), 500 * MiB, 200 * MiB);
            eng.mock_vm = init_vm;
            eng.test_aimd_ensure_init();
            eng.attach_mock_exp(kHeld);
            eng.mock_non_cache_metal = kNonCache;
            eng.attach_mock_prompt_h_res(kFreed);
            eng.set_aimd_baselines(300000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1000 * MiB,
                                   uint64_t(kNonCache + kHeld + kFreed), 2 * GiB, 2 * GiB);

            auto crit_post = init_vm;
            crit_post.pressure_level = strata::poly::kMetalVmPressureCritical;
            crit_post.compressions_bytes = 2000 * MiB;
            crit_post.swapout_bytes = 150 * MiB;
            crit_post.swap_used_bytes = 2 * GiB + 80 * MiB;
            eng.mock_vm = crit_post;
            eng.vm_stats_calls = 0;

            eng.end_read();
            require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                    "AIMD-4b: persistent CRITICAL must pause end_read refill");
            require(eng.vm_stats_calls == 5,
                    "AIMD-4b: persistent CRITICAL must poll pre_vm + post_vm + 3 settle attempts");
            require(eng.comp_ops_prev_bytes() == 2000 * MiB && eng.swapout_prev_bytes() == 150 * MiB &&
                        eng.swap_prev_bytes() == 2 * GiB + 80 * MiB && eng.test_aimd_rate_anchor_ms() == 310000,
                    "AIMD-4b: paused end_read must refresh per-step baselines and rate anchor");
            require(eng.swapout_window_base_bytes() == 100 * MiB && eng.swap_used_win_base_bytes() == 2 * GiB,
                    "AIMD-4b: paused end_read must preserve swapout/swap_used window bases");
        }
    }

    // 5. rekeep() and pool_reseed() under AIMD: allow above legacy 55%/65% cliff when Calm, deny on Severe.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.mock_now_ms = 400000;
        eng.mock_host = 500 * MiB;
        // wired=58% (9502 MiB > 55% cliff), comp=10% (1638 MiB -> w+c=68% > 65% cliff), reclaimable=4500 MiB.
        eng.mock_vm = make_aimd_vm(9502 * MiB, 1638 * MiB, 4500 * MiB, 4 * GiB,
                                   strata::poly::kMetalVmPressureWarn, 100 * MiB, 7000 * MiB,
                                   500 * MiB, 200 * MiB);
        eng.test_aimd_ensure_init();
        eng.attach_mock_exp(2000 * MiB);
        eng.set_aimd_baselines(400000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1638 * MiB, 7000 * MiB,
                               4 * GiB, 4 * GiB);
        eng.set_reseed_test_cfg(/*uncached=*/true, /*inplace_env=*/0, uint64_t(2560) << 20);

        eng.test_rekeep();
        require(!eng.test_rekeep_backed_off(),
                "AIMD-5: rekeep() at wired=58%/w+c=68% Calm with 4500 MiB reclaimable must succeed");
        eng.test_pool_reseed();
        require(eng.test_pool_reseed_skips() == 0,
                "AIMD-5: pool_reseed() at wired=58%/w+c=68% Calm must succeed");

        // Active Severe swap-step (+100M swapout && +80M swap_used under WARN) denies rekeep & pool_reseed.
        eng.set_reseed_test_cfg(/*uncached=*/true, /*inplace_env=*/1, uint64_t(2560) << 20);
        eng.mock_vm.swapout_bytes = 200 * MiB;
        eng.mock_vm.swap_used_bytes = 4 * GiB + 80 * MiB;
        eng.test_rekeep();
        require(eng.test_rekeep_backed_off() && eng.test_rekeep_backoff_reason() &&
                    std::strcmp(eng.test_rekeep_backoff_reason(), "aimd-pressure") == 0,
                "AIMD-5: rekeep() under Severe must back off with aimd-pressure");
        eng.test_pool_reseed();
        require(eng.test_pool_reseed_skips() == 1,
                "AIMD-5: pool_reseed() under Severe must skip even with in_place=1");
    }

    // 6. Non-evictable planar_q6_n8 cache: evictable_cache==0 relaxes Layer-2 KV admission to calm_cap
    //    and suppresses metal_resize_cache() shrink spam in metal_mind_memory().
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 32 * GiB;
        eng.mock_now_ms = 500000;
        eng.mock_host = 16 * GiB;
        eng.mock_vm = make_aimd_vm(5000 * MiB, 1000 * MiB, 16 * GiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 100 * MiB, 5000 * MiB,
                                   500 * MiB, 200 * MiB);
        eng.test_aimd_ensure_init();
        const size_t calm_cap = eng.test_aimd_calm_cap_bytes();
        const size_t safe_floor = eng.test_aimd_safe_floor_bytes();
        const size_t soft_cap = std::max(safe_floor, calm_cap - size_t(2048) * MiB);
        const size_t eff_fp = soft_cap + (calm_cap - soft_cap) / 2;
        const size_t held = std::min<size_t>(size_t(2048) * MiB, eff_fp / 2);
        const size_t non_cache = eff_fp - held;

        eng.attach_mock_exp(held);
        eng.mock_non_cache_metal = non_cache;
        eng.mock_vm.wired_bytes = uint64_t(eff_fp); // active (!unwired_idle)
        eng.mock_vm.proc_phys_footprint_bytes = uint64_t(eff_fp);
        eng.set_aimd_cap_for_test(soft_cap);
        eng.set_aimd_baselines(500000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1000 * MiB, uint64_t(eff_fp), 0, 0);

        // Evictable cache (planar_q6_n8 == false): enforces soft_cap -> cap_room == 0.
        eng.set_planar_q6_n8_for_test(false);
        require(eng.test_evictable_cache_bytes() == held, "AIMD-6: normal cache must be evictable");
        const auto hb_evict = eng.test_headroom_breakdown(/*for_kv_admission=*/true);
        require(hb_evict.cap_room == 0,
                "AIMD-6: evictable cache above soft cap must report cap_room==0 so experts evict first");

        // Non-evictable planar_q6_n8 == true: relaxes KV admission to calm_cap -> cap_room == calm_cap - eff_fp > 0!
        eng.set_planar_q6_n8_for_test(true);
        require(eng.test_evictable_cache_bytes() == 0, "AIMD-6: planar_q6_n8 cache must report 0 evictable bytes");
        const auto hb_planar = eng.test_headroom_breakdown(/*for_kv_admission=*/true);
        require(hb_planar.cap_room == (calm_cap - eff_fp) && hb_planar.cap_room > 0,
                "AIMD-6: non-evictable planar_q6_n8 must relax KV admission to calm_cap");

        // Active Severe swap-step (+150M swapout && +120M swap_used) updates cap_bytes cleanly without resize spam.
        eng.mock_now_ms = 501000;
        eng.mock_vm.swapout_bytes = 250 * MiB;
        eng.mock_vm.swap_used_bytes = 120 * MiB;
        require(!eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false),
                "AIMD-6: non-evictable planar_q6_n8 shrink must return false");
        require(eng.resizes == 0,
                "AIMD-6: non-evictable planar_q6_n8 must skip metal_resize_cache() to avoid shrink spam");
        require(eng.test_aimd_cap_bytes() < soft_cap && eng.swapout_window_base_bytes() == 250 * MiB,
                "AIMD-6: non-evictable shrink must still cut cap and reset swapout_window_base");
    }

    // 7. XNU unwired-idle swap compaction (-1223M) + wakeup_rewire transition:
    //    0 false MD cuts while idle, and wakeup transition advances per-step baselines cleanly.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.mock_now_ms = 600000;
        eng.mock_host = 4000 * MiB;
        eng.mock_vm = make_aimd_vm(5000 * MiB, 3000 * MiB, 5000 * MiB, 4 * GiB,
                                   strata::poly::kMetalVmPressureNormal, 100 * MiB, 4000 * MiB,
                                   500 * MiB, 200 * MiB);
        eng.test_aimd_ensure_init();
        const size_t cap0 = eng.test_aimd_cap_bytes();
        const size_t held = std::min<size_t>(size_t(3000) * MiB, cap0 / 2);
        const size_t non_cache = cap0 > held + size_t(600) * MiB ? cap0 - held - size_t(600) * MiB : size_t(1024) * MiB;
        eng.attach_mock_exp(held);
        eng.mock_non_cache_metal = non_cache;
        const uint64_t fp0 = uint64_t(non_cache + held);
        eng.mock_vm.proc_phys_footprint_bytes = fp0;
        eng.set_aimd_baselines(600000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 3000 * MiB, fp0, 4 * GiB, 4 * GiB);

        // Poll 1 (t+1s): XNU unwires idle Metal buffers (wired 2600M < m_alloc), raises compressor +1000M,
        // and compacts swap (-1223M).
        eng.mock_now_ms = 601000;
        eng.mock_vm.wired_bytes = 2600 * MiB;
        eng.mock_vm.compressor_bytes = 4000 * MiB; // +1000M while idle
        eng.mock_vm.swapout_bytes = 340 * MiB; // +240M compaction swapout
        eng.mock_vm.swap_used_bytes = 4 * GiB - 1223 * MiB;
        eng.mock_vm.compressions_bytes = 2500 * MiB; // +2000M
        require(!eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false),
                "AIMD-7: unwired_idle swap compaction must NOT shrink");
        require(eng.resizes == 0 && eng.test_aimd_cap_bytes() == cap0,
                "AIMD-7: unwired_idle swap compaction must keep cap_bytes untouched");

        // Poll 2 (t+2s): Request wakes up GPU buffers (unwired_idle true -> false) returning compressor back
        // to baseline 3000M (comp_pool_drop == 0 vs prev_comp_pool == 3000M!) with dco=+2000M && ddc=+2000M:
        // was_unwired_idle transition MUST shield churn/swap-steady AND advance rate anchor!
        eng.mock_now_ms = 602000;
        eng.mock_vm.wired_bytes = fp0 + 200 * MiB;
        eng.mock_vm.compressor_bytes = 3000 * MiB; // returned to 3000M -> comp_pool_drop == 0!
        eng.mock_vm.decompressions_bytes = 2200 * MiB; // +2000M decomp
        require(!eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/false),
                "AIMD-7: wakeup_rewire transition with comp_pool_drop==0 must NOT shrink");
        require(eng.resizes == 0 && eng.test_aimd_cap_bytes() == cap0,
                "AIMD-7: wakeup_rewire transition with comp_pool_drop==0 must keep cap_bytes untouched");
        require(eng.test_aimd_rate_anchor_ms() == 602000 && eng.comp_ops_prev_bytes() == 2500 * MiB,
                "AIMD-7: unwired_idle -> active transition must advance rate anchor and per-step baselines");
    }

    // 8. Quiet periods advance rolling swapout_win_start_ms_ so a swap ramp starting at t=27s
    //    after 27s of silence is NOT dropped at t=30.1s (zero late-window expiry blind spot).
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.mock_now_ms = 700000;
        eng.mock_host = 4000 * MiB;
        eng.mock_vm = make_aimd_vm(5000 * MiB, 1000 * MiB, 6000 * MiB, 2 * GiB,
                                   strata::poly::kMetalVmPressureWarn, 100 * MiB, 4000 * MiB,
                                   500 * MiB, 200 * MiB);
        eng.test_aimd_ensure_init();
        const size_t cap0 = eng.test_aimd_cap_bytes();
        const size_t held = std::min<size_t>(size_t(3000) * MiB, cap0 / 2);
        const size_t non_cache = cap0 > held + size_t(400) * MiB ? cap0 - held - size_t(400) * MiB : size_t(512) * MiB;
        eng.attach_mock_exp(held);
        eng.mock_non_cache_metal = non_cache;
        const uint64_t fp0 = uint64_t(non_cache + held);
        eng.mock_vm.wired_bytes = fp0 + 200 * MiB;
        eng.mock_vm.proc_phys_footprint_bytes = fp0;
        eng.set_aimd_baselines(700000, 100 * MiB, 100 * MiB, 500 * MiB, 200 * MiB, 1000 * MiB, fp0, 2 * GiB, 2 * GiB);

        // 27s of quiet polls keep advancing swapout_win_start_ms_ to 727000.
        for (uint64_t t : {705000ULL, 710000ULL, 715000ULL, 720000ULL, 725000ULL, 727000ULL}) {
            eng.mock_now_ms = t;
            require(!eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/false),
                    "AIMD-8: quiet poll must not resize");
        }
        require(eng.test_aimd_swapout_win_start_ms() == 727000,
                "AIMD-8: quiet polls must advance swapout_win_start_ms_ to latest quiet timestamp");

        // Swap ramp begins at t=728s..730s (+55M/+30M per second, mid_gen=true so per-step rolls at 730s).
        eng.mock_now_ms = 728000;
        eng.mock_vm.swapout_bytes = 155 * MiB;
        eng.mock_vm.swap_used_bytes = 2 * GiB + 30 * MiB;
        require(!eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/true), "AIMD-8: t=728s ramp step 1");

        eng.mock_now_ms = 729000;
        eng.mock_vm.swapout_bytes = 210 * MiB;
        eng.mock_vm.swap_used_bytes = 2 * GiB + 60 * MiB;
        require(!eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/true), "AIMD-8: t=729s ramp step 2");

        eng.mock_now_ms = 730000;
        eng.mock_vm.swapout_bytes = 265 * MiB;
        eng.mock_vm.swap_used_bytes = 2 * GiB + 90 * MiB;
        require(!eng.test_mind_memory(/*allow_grow=*/false, /*mid_gen=*/true), "AIMD-8: t=730s ramp step 3");
        require(eng.test_aimd_swapout_win_start_ms() == 727000 && eng.swapout_window_base_bytes() == 100 * MiB,
                "AIMD-8: 30s window must NOT expire at t=730s since ramp started at t=727s");

        // At t=730.1s (request boundary): step is only +55M/+30M (Mild), but rolling window is +220M/+120M
        // over 3.1s (<= 30s) -> fires Severe ("swap-win") and cuts cap by >= 512 MiB!
        eng.mock_now_ms = 730100;
        eng.mock_vm.swapout_bytes = 320 * MiB;
        eng.mock_vm.swap_used_bytes = 2 * GiB + 120 * MiB;
        require(eng.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false),
                "AIMD-8: ramp crossing 192M/96M at t=730.1s must still trigger Severe swap-win shrink");
        require(eng.resizes == 1 && eng.test_aimd_cap_bytes() <= cap0 - size_t(512) * MiB,
                "AIMD-8: Severe swap-win must cut cap by >= 512 MiB (not expired to Mild)");
    }

    // 9. AIMD x prompt-prefill seam fix (4K + 64K/200K flat prefill):
    //    - RAII in_read_ gate prevents decode (burst_window / step*) from arming or inheriting prefill cap.
    //    - Untrimmed 48% + 256 MiB (8,120 MiB) prefill cap ignores legacy static swap-trim even at 7 GiB swap.
    //    - High-swap (>= 4 GiB) boot initial cap guard clamps 16 GiB start_cap cleanly to 8,120 MiB.
    //    - First-call proactive headroom arming, alloc_h_res() guard, and immediate end_read rebound.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.mock_now_ms = 800000;
        eng.mock_host = 6000 * MiB;
        eng.mock_vm = make_aimd_vm(5000 * MiB, 500 * MiB, 8000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 5000 * MiB, 0, 0);
        eng.test_aimd_ensure_init();
        const size_t full_cap = size_t(8614) * MiB;
        eng.set_aimd_cap_for_test(full_cap);
        const size_t untrimmed_small_cap =
            strata::poly::metal_small_ram_cap_for_calc(16 * GiB, 0, false, strata::poly::kMetalVmPressureNormal);
        const size_t expected_prefill_cap = untrimmed_small_cap + strata::poly::kMetalAimdFlatPrefillExtraBytes;
        require(expected_prefill_cap < full_cap, "AIMD-9: 16 GiB prefill cap must sit below 8614 MiB start_cap");

        eng.attach_mock_exp(2000 * MiB);
        eng.mock_non_cache_metal = 6000 * MiB; // total = 8000 MiB
        eng.mock_vm.proc_phys_footprint_bytes = 8000 * MiB;

        // (a) Decode / burst_window / step* (in_read_ == false):
        //     - Even if metal_prompt_active_ is stale-true, in_read_ == false keeps full AIMD cap!
        //     - Calling metal_proactive_prompt_headroom() when in_read_ == false must NOT arm metal_prompt_active_
        //       and must evaluate against full_cap (no spurious shrink at 8520 < 8614 MiB).
        eng.set_in_read_for_test(false);
        eng.set_hk_flat_prefill_active_for_test(false);
        eng.set_prompt_active_for_test(true);
        require(eng.test_aimd_active_cap_bytes() == full_cap,
                "AIMD-9: in_read_==false must keep full AIMD cap even if metal_prompt_active_ is true");
        require(eng.test_headroom_breakdown(/*for_kv_admission=*/false).cap_room == full_cap - 8000 * MiB,
                "AIMD-9: decode headroom breakdown must use full AIMD cap");

        eng.set_prompt_active_for_test(false);
        eng.attach_mock_exp(1000 * MiB);
        eng.mock_non_cache_metal = expected_prefill_cap - 1100 * MiB; // total = expected_prefill_cap - 100 MiB (~8020 MiB)
        eng.mock_vm.proc_phys_footprint_bytes = expected_prefill_cap - 100 * MiB;
        eng.resizes = 0;
        eng.test_proactive_prompt_headroom(500 * MiB); // projected ~8520 MiB < full_cap 8614 MiB
        require(!eng.test_prompt_active_flag(),
                "AIMD-9: metal_proactive_prompt_headroom() with in_read_==false must NOT arm metal_prompt_active_");
        require(eng.resizes == 0 && eng.cache_bytes() == 1000 * MiB,
                "AIMD-9: metal_proactive_prompt_headroom() with in_read_==false must use full AIMD cap");

        // (b) 4K prefill (in_read_ == true, metal_prompt_active_ == true, metal_hk_flat_prefill_active_ == false)
        //     with 7 GiB historical desktop swap:
        //     - Legacy metal_small_ram_cap() trims -1 GiB to ~6840 MiB, but AIMD prefill cap MUST stay at
        //       untrimmed 8,120 MiB (never dropping to 7,096 MiB!).
        eng.mock_vm.swap_used_bytes = 7 * GiB;
        eng.mock_vm.pressure_level = strata::poly::kMetalVmPressureWarn;
        require(eng.test_small_ram_cap() < untrimmed_small_cap,
                "AIMD-9: sanity check that legacy small_ram_cap() trims at 7 GiB swap");
        eng.attach_mock_exp(2000 * MiB);
        eng.mock_non_cache_metal = 6000 * MiB;
        eng.mock_vm.proc_phys_footprint_bytes = 8000 * MiB;
        eng.set_in_read_for_test(true);
        eng.set_prompt_active_for_test(true);
        require(eng.test_aimd_active_cap_bytes() == expected_prefill_cap,
                "AIMD-9: 4K prefill with 7 GiB swap must enforce untrimmed 8120 MiB cap (not swap-trimmed 7096 MiB)");
        require(eng.test_headroom_breakdown(/*for_kv_admission=*/false).cap_room == expected_prefill_cap - 8000 * MiB,
                "AIMD-9: 4K prefill headroom breakdown must enforce untrimmed 8120 MiB cap");
        eng.attach_mock_exp(2500 * MiB);
        eng.mock_vm.proc_phys_footprint_bytes = 8500 * MiB;
        require(eng.test_compute_target(/*for_runtime_mind=*/false) == expected_prefill_cap - 6000 * MiB,
                "AIMD-9: 4K prefill target cache bytes must enforce untrimmed 8120 MiB cap");
        eng.set_prompt_active_for_test(false);
        require(eng.test_aimd_active_cap_bytes() == full_cap,
                "AIMD-9: clearing metal_prompt_active_ must immediately restore full AIMD cap");

        // (c) First prefill allocation inside read() (in_read_ == true, both prompt flags initially false):
        //     metal_proactive_prompt_headroom() must arm metal_prompt_active_ BEFORE reading eff_cap so
        //     projected (~8520 MiB < full_cap 8614 MiB) still evicts 400 MiB against 8,120 MiB!
        eng.attach_mock_exp(1000 * MiB);
        eng.mock_non_cache_metal = expected_prefill_cap - 1100 * MiB;
        eng.mock_vm.proc_phys_footprint_bytes = expected_prefill_cap - 100 * MiB;
        eng.resizes = 0;
        eng.test_proactive_prompt_headroom(500 * MiB);
        require(eng.test_prompt_active_flag(),
                "AIMD-9: first metal_proactive_prompt_headroom() inside in_read_ must arm metal_prompt_active_");
        require(eng.resizes == 1 && eng.cache_bytes() == 600 * MiB,
                "AIMD-9: first metal_proactive_prompt_headroom() inside in_read_ must enforce 8120 MiB cap (evict 400 MiB)");

        // (d) Active flat prefill with held_cache > 0 (even if in_read_ == false during prepare_prompt_kv):
        //     caps headroom, KV admission, and target cache at untrimmed 8,120 MiB.
        eng.set_in_read_for_test(false);
        eng.set_prompt_active_for_test(false);
        eng.mock_vm.swap_used_bytes = 0;
        eng.mock_vm.pressure_level = strata::poly::kMetalVmPressureNormal;
        eng.attach_mock_exp(2000 * MiB);
        eng.mock_non_cache_metal = 6000 * MiB;
        eng.mock_vm.proc_phys_footprint_bytes = 8000 * MiB;
        eng.set_hk_flat_prefill_active_for_test(true);
        require(eng.test_aimd_active_cap_bytes() == expected_prefill_cap,
                "AIMD-9: active flat prefill must cap active AIMD cap to untrimmed 8120 MiB");
        require(eng.test_headroom_breakdown(/*for_kv_admission=*/false).cap_room == expected_prefill_cap - 8000 * MiB,
                "AIMD-9: active normal headroom breakdown must enforce flat-prefill cap");
        require(eng.test_headroom_breakdown(/*for_kv_admission=*/true).cap_room == expected_prefill_cap - 8000 * MiB,
                "AIMD-9: active KV admission with held_cache>0 must enforce flat-prefill cap so experts evict");
        // With held (2500 MiB) > cap_target (expected_prefill_cap - 6000 MiB), no refill cushion applies.
        eng.attach_mock_exp(2500 * MiB);
        eng.mock_vm.proc_phys_footprint_bytes = 8500 * MiB;
        require(eng.test_compute_target(/*for_runtime_mind=*/false) == expected_prefill_cap - 6000 * MiB,
                "AIMD-9: active target cache bytes must enforce flat-prefill cap");

        // Two-layer KV admission: once held_cache == 0, for_kv_admission still relaxes to calm_cap (no spurious KvFull).
        eng.attach_mock_exp(0);
        eng.mock_vm.proc_phys_footprint_bytes = 6000 * MiB;
        require(eng.test_headroom_breakdown(/*for_kv_admission=*/true).cap_room ==
                    eng.test_aimd_calm_cap_bytes() - 6000 * MiB,
                "AIMD-9: active KV admission with held_cache==0 must still relax to calm_cap");

        // (e) Proactive alloc_h_res() guard under prefill cap (inside read()):
        eng.set_in_read_for_test(true);
        eng.attach_mock_exp(500 * MiB);
        eng.mock_non_cache_metal = expected_prefill_cap - 501 * MiB; // total = expected_prefill_cap - 1 MiB
        eng.mock_vm.proc_phys_footprint_bytes = expected_prefill_cap - 1 * MiB;
        eng.resizes = 0;
        eng.test_alloc_h_res(/*need_rows=*/4096, /*r_bytes=*/1024); // 4 MiB pinned -> deficit 3 MiB
        require(eng.resizes == 1 && eng.cache_bytes() == 497 * MiB,
                "AIMD-9: fresh alloc_h_res must proactively shrink expert cache by exact deficit (3 MiB)");
        eng.mock_vm.proc_phys_footprint_bytes = expected_prefill_cap;
        eng.test_alloc_h_res(/*need_rows=*/2048, /*r_bytes=*/1024); // already covered -> 0 delta
        require(eng.resizes == 1 && eng.cache_bytes() == 497 * MiB,
                "AIMD-9: covered alloc_h_res must not shrink expert cache");
        eng.test_alloc_h_res(/*need_rows=*/8192, /*r_bytes=*/1024); // 8 MiB total, +4 MiB delta -> deficit 4 MiB
        require(eng.resizes == 2 && eng.cache_bytes() == 493 * MiB,
                "AIMD-9: growing alloc_h_res must proactively shrink expert cache by exact delta (4 MiB)");
        eng.test_free_h_res();

        // Exiting read() / flat prefill immediately rebounds to full AIMD cap!
        eng.set_hk_flat_prefill_active_for_test(false);
        eng.set_in_read_for_test(false);
        eng.set_prompt_active_for_test(false);
        require(eng.test_aimd_active_cap_bytes() == full_cap,
                "AIMD-9: exiting read() / flat prefill must immediately restore full AIMD cap");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) > expected_prefill_cap - eng.mock_non_cache_metal,
                "AIMD-9: post-prefill target cache must rebound beyond temporary prefill cap");

        // (f) High-swap (>= 4 GiB) boot init on 16 GiB clamps initial cap_bytes to at most untrimmed 8,120 MiB
        //     (strictly below a clean-host boot whenever the host envelope's start_cap exceeds 8,120 MiB).
        {
            MetalCoverBudgetTestEngine clean;
            clean.mock_total_ram = 16 * GiB;
            clean.mock_now_ms = 810000;
            clean.mock_host = 6000 * MiB;
            clean.mock_vm = make_aimd_vm(3000 * MiB, 500 * MiB, 10000 * MiB, 1 * GiB,
                                         strata::poly::kMetalVmPressureNormal, 0, 2000 * MiB, 0, 0);
            clean.mock_non_cache_metal = 2000 * MiB;
            clean.test_aimd_ensure_init();

            MetalCoverBudgetTestEngine hs;
            hs.mock_total_ram = 16 * GiB;
            hs.mock_now_ms = 810000;
            hs.mock_host = 6000 * MiB;
            hs.mock_vm = make_aimd_vm(3000 * MiB, 500 * MiB, 10000 * MiB, 7 * GiB,
                                      strata::poly::kMetalVmPressureWarn, 0, 2000 * MiB, 0, 0);
            hs.mock_non_cache_metal = 2000 * MiB;
            hs.test_aimd_ensure_init();
            require(hs.test_aimd_cap_bytes() == std::min(clean.test_aimd_cap_bytes(), expected_prefill_cap),
                    "AIMD-9: 16 GiB boot with 7 GiB swap must clamp initial AIMD cap to min(clean_start_cap, 8120 MiB)");
        }
    }

    // 10. 24 GiB (> 18 GiB) AIMD UMA wiring:
    //     - 6-arg metal_aimd_active_cap_bytes(): 24 GiB non-flat preserves live cap; flat caps at start_cap.
    //     - Prompt pending-free net-accounting, read-side !in_read_ + 2000 ms TTL gating, cross-TTL
    //       baseline capture during shrink, end_read() force-clear, and outer guard protection.
    //     - 16 GiB (<= 18 GiB) stays strictly byte-identical (metal_aimd_24g_fixes_enabled() == false).
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = 24 * GiB;
        eng.mock_now_ms = 900000;
        eng.mock_host = 10000 * MiB;
        eng.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB, 0, 0);
        eng.test_aimd_ensure_init();
        require(eng.test_aimd_24g_fixes_enabled(), "AIMD-10: 24 GiB with AIMD must enable >18 GiB fixes");

        const size_t start_cap = eng.test_aimd_start_cap_bytes();
        const size_t calm_cap = eng.test_aimd_calm_cap_bytes();
        require(start_cap != SIZE_MAX && start_cap >= 1900 * MiB && calm_cap > start_cap,
                "AIMD-10: 24 GiB envelope must have start_cap < calm_cap");
        eng.set_aimd_cap_for_test(calm_cap);

        // (a) 24 GiB metal_aimd_active_cap_bytes(): non-flat prompt keeps calm_cap; flat prompt caps at start_cap.
        eng.set_in_read_for_test(true);
        eng.set_prompt_active_for_test(true);
        eng.set_hk_flat_prefill_active_for_test(false);
        require(eng.test_aimd_active_cap_bytes() == calm_cap,
                "AIMD-10: 24 GiB non-flat prompt must preserve live calm_cap (no 48%+256 MiB cliff)");
        eng.set_hk_flat_prefill_active_for_test(true);
        require(eng.test_aimd_active_cap_bytes() == start_cap,
                "AIMD-10: 24 GiB flat prefill must cap calm_cap smoothly to start_cap");
        eng.set_hk_flat_prefill_active_for_test(false);

        // (b) 24 GiB proactive prompt shrink with whole-slab over-eviction (800 MiB freed for 500 MiB need):
        //     net_add = 300 MiB, prompt_owned=true; read-side effective view enforces !in_read_ and 2000 ms TTL.
        eng.set_aimd_cap_for_test(start_cap);
        constexpr size_t kCache0 = 1500 * MiB;
        eng.attach_mock_exp(kCache0);
        eng.mock_non_cache_metal = start_cap - kCache0 - 200 * MiB; // tracked = start_cap - 200 MiB
        eng.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 200 * MiB);
        eng.on_resize = [&](size_t /*limit*/) {
            eng.set_mock_cache_bytes_direct(kCache0 - 800 * MiB); // 700 MiB left
        };
        eng.test_proactive_prompt_headroom(500 * MiB); // projected = start_cap + 300M -> deficit 300M
        const auto raw1 = eng.test_raw_pending_free();
        require(raw1.prompt_owned && raw1.prompt_ts_ms == 900000 && raw1.freed_bytes == 300 * MiB,
                "AIMD-10: 24 GiB whole-slab over-eviction must record net 300 MiB prompt-owned pending free");
        require(eng.test_effective_pending_free().freed_bytes == 300 * MiB,
                "AIMD-10: effective pending free must return 300 MiB while in_read && < 2000 ms");
        const size_t tracked_after_1 = eng.mock_non_cache_metal + (kCache0 - 800 * MiB) + 500 * MiB;
        require(eng.test_aimd_eff_proc_fp(eng.mock_vm, tracked_after_1, 0) == tracked_after_1,
                "AIMD-10: metal_aimd_eff_proc_fp must reconcile stale proc_fp using prompt pending free");

        // Flipping in_read_ to false (e.g. InReadGuard exit before end_read()) immediately hides prompt pending free!
        eng.set_in_read_for_test(false);
        require(!eng.test_effective_pending_free().has_pending(),
                "AIMD-10: !in_read_ must hide prompt-owned pending free even before end_read()");
        require(eng.test_aimd_eff_proc_fp(eng.mock_vm, tracked_after_1, 0) ==
                    size_t(eng.mock_vm.proc_phys_footprint_bytes),
                "AIMD-10: !in_read_ must stop applying prompt pending free in metal_aimd_eff_proc_fp()");
        eng.set_in_read_for_test(true);

        // (c) Cross-TTL-boundary shrink: old snapshot installed at 900000, shrink #2 starts at 901990 (< 2000 ms)
        //     and finishes at 902015 (>= 2000 ms); newly installed snapshot MUST carry valid pre_file_backed & pre_vm!
        eng.mock_now_ms = 901990;
        eng.mock_host = 8888 * MiB;
        eng.mock_non_cache_metal = start_cap - (kCache0 - 800 * MiB) - 100 * MiB;
        eng.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 100 * MiB);
        eng.on_resize = [&](size_t /*limit*/) {
            eng.mock_now_ms = 902015; // crosses 2000 ms TTL during metal_resize_cache()
            eng.set_mock_cache_bytes_direct((kCache0 - 800 * MiB) - 600 * MiB); // 100 MiB left
        };
        eng.test_proactive_prompt_headroom(400 * MiB); // projected = start_cap + 300M -> deficit 300M
        const auto raw2 = eng.test_raw_pending_free();
        require(raw2.prompt_owned && raw2.prompt_ts_ms == 902015 && raw2.freed_bytes == 200 * MiB,
                "AIMD-10: cross-TTL shrink must expire old 300 MiB and record fresh 200 MiB");
        require(raw2.pre_file_backed && *raw2.pre_file_backed == 8888 * MiB && raw2.pre_vm.valid &&
                    raw2.pre_vm.proc_phys_footprint_bytes == uint64_t(start_cap - 100 * MiB),
                "AIMD-10: cross-TTL shrink must preserve valid pre_file_backed and pre_vm baseline");

        // (d) end_read() clears prompt-owned pending free while preserving outer non-prompt snapshots.
        eng.on_resize = {};
        eng.set_in_read_for_test(false);
        eng.end_read(/*allow_refill=*/false);
        require(!eng.test_raw_pending_free().has_pending() && !eng.test_raw_pending_free().prompt_owned,
                "AIMD-10: end_read() must clear prompt-owned pending free");

        strata::poly::MetalPendingFreeSnapshot outer{};
        outer.freed_bytes = 333 * MiB;
        outer.pre_file_backed = 5000 * MiB;
        outer.pre_vm = eng.mock_vm;
        eng.set_pending_free(outer);
        eng.end_read(/*allow_refill=*/false);
        require(eng.test_raw_pending_free().freed_bytes == 333 * MiB && !eng.test_raw_pending_free().prompt_owned,
                "AIMD-10: end_read() must NOT clear outer non-prompt pending free snapshot");
        eng.set_pending_free({});

        // (e) 16 GiB (<= 18 GiB) stays strictly byte-identical (no prompt pending-free recording).
        MetalCoverBudgetTestEngine eng16;
        eng16.mock_total_ram = 16 * GiB;
        eng16.mock_now_ms = 900000;
        eng16.mock_host = 6000 * MiB;
        eng16.mock_vm = make_aimd_vm(5000 * MiB, 500 * MiB, 8000 * MiB, 0,
                                     strata::poly::kMetalVmPressureNormal, 0, 8000 * MiB, 0, 0);
        eng16.test_aimd_ensure_init();
        require(!eng16.test_aimd_24g_fixes_enabled(),
                "AIMD-10: 16 GiB must keep >18 GiB AIMD fixes disabled (byte-identical)");
        eng16.attach_mock_exp(2000 * MiB);
        eng16.mock_non_cache_metal = 6000 * MiB;
        eng16.set_in_read_for_test(true);
        eng16.on_resize = [&](size_t /*limit*/) { eng16.set_mock_cache_bytes_direct(2000 * MiB - 1024 * MiB); };
        eng16.test_proactive_prompt_headroom(500 * MiB);
        require(!eng16.test_raw_pending_free().has_pending() && !eng16.test_raw_pending_free().prompt_owned,
                "AIMD-10: 16 GiB whole-slab shrink must leave metal_pending_free_ untouched");
    }
#endif
    std::printf("  [PASS] test_metal_aimd_uma_engine\n");
}

#if defined(STRATA_GPU_METAL)
class MetalEndReadTestEngine final : public Engine {
public:
    std::optional<uint64_t> mock_host = uint64_t(10) << 30;
    uint64_t mock_total_ram = uint64_t(16) << 30;
    size_t mock_non_cache_metal = size_t(2000) << 20;
    MetalVmStats mock_vm{uint64_t(3) << 30, uint64_t(2) << 30, uint64_t(10) << 30, uint64_t(1) << 30, true, 1, 0};
    uint64_t mock_now_ms = 200000;
    bool use_real_alloc_delta = false;
    size_t mock_extra_wired = 0;

    MetalEndReadTestEngine() {
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = false;
        opt_.expert_swaps = 0;
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        st_ = s;
        workers_ = std::make_shared<Workers>(2);
    }

    void setup_temp_stage_fixture(size_t stage_bytes, uint64_t ram_bytes, int env_mode) {
        mock_total_ram = ram_bytes;
        metal_end_read_stage_free_env_ = env_mode;
        metal_stage_temp_released_ = false;
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        moe_tiles_ = true;
        n_moe_ = 1;
        n_layer_ = 1;
        n_expert_ = 4;
        cached_ = 1;
        ahead_slots_ = 0;
        card_far_ = false;
        stage_bytes_ = stage_narrow_ = stage_wide_ = stage_bytes;
        layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].moe_cache = true;
        layers_[0].slot.assign(4, nullptr);
    }

    void call_ensure_stage() { ensure_stage(); }
    void set_stage_sizes(size_t b) { stage_bytes_ = stage_narrow_ = stage_wide_ = b; }
    uint8_t* stage_ptr() const { return stage_; }
    bool stage_temp_enabled() const { return metal_end_read_stage_free_enabled(); }
    bool stage_temp_released() const { return metal_stage_temp_released_; }
    bool end_read_unclamp_enabled() const { return metal_end_read_unclamp_enabled(); }
    size_t small_ram_cap() const { return metal_small_ram_cap(); }
    float recent_of(int il, int e) const {
        const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
        return idx < recent_.size() ? recent_[idx] : 0.f;
    }
    void set_ahead_slots(int n) { ahead_slots_ = n; }
    void set_stage_temp_env(int v) { metal_end_read_stage_free_env_ = v; }
    void set_unclamp_env(int v) { metal_end_read_unclamp_env_ = v; }
    void set_short_read_no_stage_max(int v) { metal_short_read_no_stage_max_env_ = v; }
    int test_short_read_no_stage_max() const noexcept { return metal_short_read_no_stage_max(); }
    void set_scratch_sized_regrow_env(int v) { metal_scratch_sized_regrow_env_ = v; }
    bool test_scratch_sized_regrow_enabled() const noexcept { return metal_scratch_sized_regrow_enabled(); }
    void set_mmq_sized_alloc_env(int v) { metal_mmq_sized_alloc_env_ = v; }
    bool test_mmq_sized_alloc_enabled() const noexcept { return metal_mmq_sized_alloc_enabled(); }
    int test_mmq_target_rows(int need_rows) const noexcept { return metal_mmq_target_rows(need_rows); }
    size_t test_mmq_bytes_for_rows(int cap_rows) const noexcept { return metal_moe_mmq_bytes_for_rows(cap_rows); }
    static bool test_bell_card_rows_enabled() noexcept { return Engine::metal_bell_card_rows_enabled(); }
    static bool test_step_bell_enabled() noexcept { return Engine::metal_step_bell_enabled(); }
    void set_stage_ahead(int v) { opt_.stage_ahead = v; }
    void set_host_pool_bytes(size_t b) { pool_bytes_ = b; }
    void set_external_reserve_mib(int asked_mib, int vram_res_mib) {
        asked_reserve_mib_ = asked_mib;
        opt_.vram_reserve_mib = vram_res_mib;
    }
    void set_max_vram_mib(int mib) { opt_.max_vram_mib = mib; }
    void* stream_ptr() const { return st_; }
    static bool test_skip_unused_mmq_enabled() noexcept { return Engine::metal_skip_unused_mmq_enabled(); }
    static bool test_scratch_shrink_enabled() noexcept { return Engine::metal_scratch_shrink_enabled(); }
    void setup_deferred_mmq_fixture(size_t total_bytes, bool has_mqx = true) {
        constexpr size_t kStep = 4096;
        metal_moe_mmq_total_ = total_bytes;
        for (size_t i = 0; i < 7; ++i) {
            metal_moe_mmq_at_[i] =
                std::min(i * kStep, total_bytes > kStep ? total_bytes - kStep : 0);
        }
        metal_moe_mmq_mixed_ = true;
        metal_moe_mmq_has_mqx_ = has_mqx;
        metal_moe_mmq_custom_moe_ = false;
        metal_moe_mmq_full_mqx_bytes_ = has_mqx ? kStep : 0;
        metal_moe_mmq_cur_bytes_.store(0, std::memory_order_release);
        metal_moe_mmq_cap_rows_.store(0, std::memory_order_release);
        metal_moe_mmq_captured_.store(false, std::memory_order_release);
        metal_moe_mmq_base_ = nullptr;
        gu_ = hx_ = dx_ = nullptr;
        mq_ = mq2_ = mqu_ = nullptr;
        if (has_mqx) mqx_ = nullptr;
        mqx_bytes_ = kStep;
        metal_moe_mmq_deferred_.store(total_bytes > 0, std::memory_order_release);
    }
    void setup_sized_deferred_mmq_fixture(int prompt_rows, int n_used, int64_t n_embd, int64_t n_ff_exp,
                                          int64_t q_max, bool custom_moe = false, bool mixed_tiles = false,
                                          bool has_mqx = true) {
        rows_ = prompt_rows;
        n_used_ = n_used;
        n_embd_ = (int) n_embd;
        n_ff_exp_ = (int) n_ff_exp;
        prompt_q_max_ = (int) q_max;
        const Engine::MetalMoeMmqLayout full = Engine::compute_metal_moe_mmq_layout(
            prompt_rows, n_used, n_embd, n_ff_exp, q_max, custom_moe, mixed_tiles, has_mqx);
        metal_moe_mmq_total_ = full.total;
        for (size_t i = 0; i < 7; ++i) metal_moe_mmq_at_[i] = full.at[i];
        metal_moe_mmq_mixed_ = mixed_tiles;
        metal_moe_mmq_has_mqx_ = has_mqx;
        metal_moe_mmq_custom_moe_ = custom_moe;
        metal_moe_mmq_full_mqx_bytes_ =
            has_mqx ? full.mqx_bytes : (q_max > 0 ? strata::poly::Mmq::q8_bytes(prompt_rows, q_max) : 0);
        metal_moe_mmq_cur_bytes_.store(0, std::memory_order_release);
        metal_moe_mmq_cap_rows_.store(0, std::memory_order_release);
        metal_moe_mmq_captured_.store(false, std::memory_order_release);
        metal_moe_mmq_base_ = nullptr;
        gu_ = hx_ = dx_ = nullptr;
        mq_ = mq2_ = mqu_ = nullptr;
        if (has_mqx) {
            mqx_ = nullptr;
            mqx_bytes_ = metal_moe_mmq_full_mqx_bytes_;
        }
        metal_moe_mmq_deferred_.store(full.total > 0, std::memory_order_release);
    }
    void set_mqx_resident_for_test(void* p, size_t bytes = 0) {
        mqx_ = p;
        if (bytes > 0) mqx_bytes_ = bytes;
    }
    void* mqx_ptr() const { return mqx_; }
    size_t mqx_bytes_val() const { return mqx_bytes_; }
    void set_held_x_for_test(const float* x, const void* xq) {
        held_x_ = x;
        held_xq_ = xq;
    }
    const void* held_xq_ptr() const { return held_xq_; }
    void call_ensure_deferred_mmq(int min_rows = 0) { ensure_metal_moe_mmq_buffers(min_rows); }
    void call_ensure_mqx(int min_rows = 0) { ensure_metal_mqx_buffer(min_rows); }
    void call_release_deferred_mmq() { release_metal_moe_mmq_buffers(); }
    void call_invalidate_graphs() { metal_invalidate_graphs(); }
    void set_deferred_mmq_captured(bool v) { metal_moe_mmq_captured_.store(v, std::memory_order_release); }
    bool deferred_mmq_captured() const { return metal_moe_mmq_captured_.load(std::memory_order_acquire); }
    bool deferred_mmq_flag() const { return metal_moe_mmq_deferred_.load(std::memory_order_acquire); }
    int deferred_mmq_cap_rows() const { return metal_moe_mmq_cap_rows_.load(std::memory_order_acquire); }
    size_t deferred_mmq_cur_bytes() const { return metal_moe_mmq_cur_bytes_.load(std::memory_order_acquire); }
    size_t deferred_mmq_total_bytes() const { return metal_moe_mmq_total_; }
    void* deferred_mmq_base() const { return metal_moe_mmq_base_; }
    bool deferred_mmq_ptrs_match_layout(const Engine::MetalMoeMmqLayout& lay) const {
        auto* const base = static_cast<uint8_t*>(metal_moe_mmq_base_);
        if (!base) return false;
        const bool mqu_ok = metal_moe_mmq_mixed_ ? (mqu_ == base + lay.at[5]) : (mqu_ == nullptr);
        const bool mqx_ok = !metal_moe_mmq_has_mqx_ || (mqx_ == base + lay.at[6] && mqx_bytes_ == lay.mqx_bytes);
        return reinterpret_cast<uint8_t*>(gu_) == base + lay.at[0] &&
               reinterpret_cast<uint8_t*>(hx_) == base + lay.at[1] &&
               reinterpret_cast<uint8_t*>(dx_) == base + lay.at[2] &&
               mq_ == base + lay.at[3] &&
               mq2_ == base + lay.at[4] &&
               mqu_ok && mqx_ok;
    }
    bool deferred_mmq_ptrs_cleared() const {
        return gu_ == nullptr && hx_ == nullptr && dx_ == nullptr &&
               mq_ == nullptr && mq2_ == nullptr && mqu_ == nullptr &&
               (!metal_moe_mmq_has_mqx_ || mqx_ == nullptr);
    }
    bool deferred_mmq_ptrs_populated() const {
        return gu_ != nullptr && hx_ != nullptr && dx_ != nullptr &&
               mq_ != nullptr && mq2_ != nullptr && mqu_ != nullptr &&
               (!metal_moe_mmq_has_mqx_ || mqx_ != nullptr);
    }

    // Scratch shrink/regrow fixture state (mirrors Qwen4::assign_scratch() batch-only pointers + score_floats_).
    bool scratch_fixture_on = false;
    bool fail_next_batch_scratch_alloc = false;
    bool fail_next_non_few_scratch_alloc = false;
    bool fail_next_few_scratch_alloc = false;
    bool fail_all_scratch_alloc = false;
    bool mock_bells = false;
    int fail_drop_recordings_on_call = 0;  // 1-based call index to throw inside on_drop_recordings(); 0 = disabled
    int drop_recordings_calls = 0;
    size_t test_score_floats = 0;
    float* test_score = nullptr;
    float* test_awork = nullptr;
    float* test_q8w = nullptr;
    size_t test_work_halves = 0;
    std::vector<float> test_tok_embd_;
    std::vector<std::pair<int64_t, int>> eval_done_calls;
    std::vector<int64_t> saved_mark_positions;
    static constexpr size_t kTestBatchScoreFloats = 16384;
    static constexpr size_t kTestFewScoreFloats = 2048;

    void setup_scratch_shrink_fixture(int prompt_rows, uint64_t ram_bytes, int max_read_rows = 0) {
        scratch_fixture_on = true;
        opt_.metal_balanced = true;
        opt_.metal_optimize = true;
        opt_.dump = false;
        opt_.window = 8;
        opt_.batch = 0;
        mock_total_ram = ram_bytes;
        rows_ = prompt_rows;
        read_rows_ = (max_read_rows > 0) ? max_read_rows : prompt_rows;
        n_embd_ = 64;
        n_ff_ = 128;
        n_ff_exp_ = 64;
        n_ff_shexp_ = 64;
        n_expert_ = 6;
        n_used_ = 2;
        n_vocab_ = 256;
        bf16_max_ = 4096;
        h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "test h_logits");

        // Dry-count batch layout
        buf_rows_ = rows_;
        scratch_ = nullptr;
        scratch_at_ = 0;
        shared_scratch();
        assign_scratch();
        const size_t batch_floats = scratch_at_;

        // Dry-count few layout
        buf_rows_ = strata::poly::kStageRows - 1;
        scratch_ = nullptr;
        scratch_at_ = 0;
        shared_scratch();
        assign_scratch();
        const size_t few_floats = scratch_at_;

        metal_scratch_batch_floats_ = batch_floats;
        metal_scratch_few_floats_ = few_floats;
        metal_scratch_cur_floats_ = batch_floats;
        metal_scratch_shrink_eligible_ = (batch_floats > few_floats);
        metal_scratch_is_few_ = false;

        // Allocate initial full batch scratch_ (0 Turn-1 peak increase).
        buf_rows_ = rows_;
        scratch_ = static_cast<float*>(metal_alloc_scratch(batch_floats * sizeof(float)));
        scratch_at_ = 0;
        shared_scratch();
        assign_scratch();
        refresh_metal_logits_host();
    }
    void setup_short_read_fixture(int prompt_rows, uint64_t ram_bytes, int max_read_rows = 0) {
        setup_scratch_shrink_fixture(prompt_rows, ram_bytes, max_read_rows);
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        moe_tiles_ = true;
        metal_end_read_stage_free_env_ = 1;
        mock_bells = false;
        opt_.max_context = 4096;
        kv_rows_ = 4096;
        pos_ = 0;
        state_n_ = 1;
        lo_ = 0;
        hi_ = 1;
        n_layer_ = 1;
        n_moe_ = 1;
        n_expert_ = 6;
        cached_ = 2;  // partial-cache (!all_cached()) -> moe_stage_min_rows() == 17
        ahead_slots_ = 0;
        card_far_ = false;
        prompt_lends_ = false;
        freeze_experts_ = true;
        layers_.clear();
        layers_.resize(1);
        layers_[0].moe = false;
        test_tok_embd_.assign((size_t) n_vocab_ * (size_t) n_embd_, 0.f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(test_tok_embd_.data());
        tok_type_ = 0;
        tok_row_ = (size_t) n_embd_ * sizeof(float);
        h_r_ = (float*) hmalloc((size_t) rows_ * (size_t) n_embd_ * sizeof(float), "test h_r");
        setup_deferred_mmq_fixture(128 * 1024, /*has_mqx=*/true);
    }
    void call_take_prompt(int need_rows) { take_prompt(need_rows); }
    void set_in_read_for_test(bool on) { in_read_ = on; }
    int cur_buf_rows() const { return buf_rows_; }
    float* scratch_ptr() const { return scratch_; }
    float* r_ptr() const { return r_; }
    float* wf_ptr() const { return wf_; }
    float* logits_ptr() const { return logits_; }
    const float* logits_host_ptr() const { return logits_host_; }
    const float* h_logits_ptr() const { return h_logits_; }
    bool scratch_is_few() const { return metal_scratch_is_few_; }
    size_t scratch_batch_bytes() const { return metal_scratch_batch_floats_ * sizeof(float); }
    size_t scratch_few_bytes() const { return metal_scratch_few_floats_ * sizeof(float); }
    size_t scratch_cur_bytes() const { return metal_scratch_cur_floats_ * sizeof(float); }
    int test_scratch_target_rows(int need_rows) const { return metal_scratch_target_rows(need_rows); }
    void set_rows_for_target_test(int r) { rows_ = r; }
    uint64_t tracked_dev_bytes() const { return dev_alloc_bytes_; }
    bool prompt_active_flag() const { return metal_prompt_active_; }
    size_t prompt_shrunk_bytes_val() const { return metal_prompt_shrunk_bytes_; }
    bool is_dev_tracked(void* p) const {
        return std::find(dev_allocs_.begin(), dev_allocs_.end(), p) != dev_allocs_.end() ||
               dev_alloc_sizes_.find(p) != dev_alloc_sizes_.end();
    }
    size_t test_compute_target(bool for_runtime_mind) {
        return metal_compute_target_cache_bytes(for_runtime_mind);
    }
    void set_prompt_shrink(bool active, size_t shrunk_bytes) {
        metal_prompt_active_ = active;
        metal_prompt_shrunk_bytes_ = shrunk_bytes;
    }
    size_t slab_count() const { return metal_slabs_.size(); }
    size_t cache_bytes() const { return metal_cache_bytes_; }
    bool test_all_cached() const { return all_cached(); }
    void test_aimd_ensure_init() { metal_aimd_ensure_init(); }
    size_t test_aimd_start_cap_bytes() const { return metal_aimd_env_.start_cap_bytes; }
    size_t test_aimd_cap_bytes() const { return metal_aimd_.cap_bytes; }
    size_t test_aimd_active_cap_bytes() const { return metal_aimd_active_cap_bytes(); }
    uint32_t test_aimd_calm_streak() const { return metal_aimd_.calm_streak; }
    bool test_aimd_idle_ai_pending() const { return metal_aimd_.idle_ai_pending; }
    uint64_t test_aimd_known_os_wired_bytes() const { return metal_aimd_.known_os_wired_bytes; }
    uint64_t test_aimd_idle_wired_min_bytes() const { return metal_aimd_.idle_wired_min_bytes; }
    bool test_aimd_was_unwired_idle() const { return metal_aimd_was_unwired_idle_; }
    bool test_mind_memory(bool allow_grow = true, bool mid_gen = false) {
        return metal_mind_memory(allow_grow, mid_gen);
    }
    void set_aimd_cap_for_test(size_t cap) { metal_aimd_.cap_bytes = cap; }
    void set_aimd_idle_ai_pending_for_test(bool on) { metal_aimd_.idle_ai_pending = on; }
    void set_aimd_idle_wired_min_for_test(uint64_t v) { metal_aimd_.idle_wired_min_bytes = v; }
    void set_aimd_was_unwired_idle_for_test(bool on) { metal_aimd_was_unwired_idle_ = on; }
    void set_last_shrink_ms_for_test(uint64_t ms) { metal_last_shrink_ms_ = ms; }
    void set_prompt_active_for_test(bool on) { metal_prompt_active_ = on; }
    void set_stage_fit_for_test(bool on) { opt_.stage_fit = on; }
    void set_stage_temp_released_for_test(bool on) { metal_stage_temp_released_ = on; }
    void set_chunk_bytes_for_test(size_t b) { chunk_bytes_ = b; }
    size_t test_stage_alloc_bytes() const { return metal_stage_alloc_bytes(); }
    strata::poly::MetalPendingFreeSnapshot test_raw_pending_free() const { return metal_pending_free_; }
    void set_pending_free(const strata::poly::MetalPendingFreeSnapshot& snap) { metal_pending_free_ = snap; }
    void test_proactive_prompt_headroom(size_t need_bytes) { metal_proactive_prompt_headroom(need_bytes); }
    void test_consume_prompt_pending_free(size_t need_bytes) { metal_consume_prompt_pending_free(need_bytes); }
    void test_shrink_cache_for_prompt(size_t target, size_t alloc_need) {
        metal_shrink_cache_for_prompt(target, alloc_need);
    }
    bool slots_dirty() const { return slots_table_dirty_; }
    void clear_slots_dirty() { slots_table_dirty_ = false; }
    int64_t pool_prompt_rows() const { return prompt_rows_; }
    const std::vector<float>& pool_prompt_use() const { return prompt_use_; }
    Layer& layer_mut(int il) { return layers_[(size_t) il]; }

    void add_broken_file_view(const uint8_t* base, size_t bytes) {
        views_.push_back({base, bytes, "/nonexistent/strata_test_pread_fail_must_not_exist.gguf"});
    }
    void clear_file_views() { views_.clear(); }

    void setup_reclaim_and_reseed_layers(bool with_draft) {
        constexpr uint32_t kTypeQ8_0 = 8;
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        moe_tiles_ = true;
        opt_.gpu_experts = true;
        opt_.draft_cache_boost = 4.0f;
        draft_ = with_draft;
        n_layer_ = 1;
        n_moe_ = with_draft ? 2 : 1;
        n_expert_ = 6;
        n_trade_ = with_draft ? 2 : 1;
        layers_.clear();
        layers_.resize((size_t) n_moe_);

        const size_t l0_gu = 4096, l0_u = 4096, l0_d = 4096;
        const size_t l0_slot = 16384;  // >= 4096 + 4096 + 4096 + 256 (kTail)
        const size_t l1_gu = 8192, l1_u = 8192, l1_d = 8192;
        const size_t l1_slot = 32768;  // distinct trade class 1
        slot_max_ = with_draft ? l1_slot : l0_slot;

        l0_backing_.assign((size_t) n_expert_ * (l0_gu + l0_u + l0_d), 0);
        for (int e = 0; e < n_expert_; ++e) {
            uint8_t* g = l0_backing_.data() + (size_t) e * l0_gu;
            uint8_t* u = l0_backing_.data() + (size_t) n_expert_ * l0_gu + (size_t) e * l0_u;
            uint8_t* d = l0_backing_.data() + (size_t) n_expert_ * (l0_gu + l0_u) + (size_t) e * l0_d;
            std::memset(g, (int) (0x10 + e), l0_gu);
            std::memset(u, (int) (0x30 + e), l0_u);
            std::memset(d, (int) (0x50 + e), l0_d);
        }
        {
            Layer& L0 = layers_[0];
            L0.moe = true;
            L0.moe_cache = true;
            L0.gu_type = L0.u_type = L0.d_type = kTypeQ8_0;
            L0.gu_bytes = L0.gu_stride = l0_gu;
            L0.u_bytes = L0.u_stride = l0_u;
            L0.d_bytes = l0_d;
            L0.gu_step = l0_gu + l0_u;
            L0.slot_bytes = l0_slot;
            L0.trade = 0;
            L0.exp_gate = l0_backing_.data();
            L0.exp_up = l0_backing_.data() + (size_t) n_expert_ * l0_gu;
            L0.exp_down = l0_backing_.data() + (size_t) n_expert_ * (l0_gu + l0_u);
            L0.slot.assign((size_t) n_expert_, nullptr);
        }

        if (with_draft) {
            l1_backing_.assign((size_t) n_expert_ * (l1_gu + l1_u + l1_d), 0);
            for (int e = 0; e < n_expert_; ++e) {
                uint8_t* g = l1_backing_.data() + (size_t) e * l1_gu;
                uint8_t* u = l1_backing_.data() + (size_t) n_expert_ * l1_gu + (size_t) e * l1_u;
                uint8_t* d = l1_backing_.data() + (size_t) n_expert_ * (l1_gu + l1_u) + (size_t) e * l1_d;
                std::memset(g, (int) (0x70 + e), l1_gu);
                std::memset(u, (int) (0x90 + e), l1_u);
                std::memset(d, (int) (0xB0 + e), l1_d);
            }
            Layer& L1 = layers_[1];
            L1.moe = true;
            L1.moe_cache = true;
            L1.gu_type = L1.u_type = L1.d_type = kTypeQ8_0;
            L1.gu_bytes = L1.gu_stride = l1_gu;
            L1.u_bytes = L1.u_stride = l1_u;
            L1.d_bytes = l1_d;
            L1.gu_step = l1_gu + l1_u;
            L1.slot_bytes = l1_slot;
            L1.trade = 1;
            L1.exp_gate = l1_backing_.data();
            L1.exp_up = l1_backing_.data() + (size_t) n_expert_ * l1_gu;
            L1.exp_down = l1_backing_.data() + (size_t) n_expert_ * (l1_gu + l1_u);
            L1.slot.assign((size_t) n_expert_, nullptr);
        }

        const size_t total_slots = layers_.size() * (size_t) n_expert_;
        use_.assign(total_slots, 0);
        prior_.assign(total_slots, 0);
        recent_.assign(total_slots, 0.f);
        coming_.assign(total_slots, 0);
        prompt_use_.assign(total_slots, 77.f);
        prompt_rows_ = 4096;
        metal_free_slots_.assign((size_t) n_trade_, {});
        metal_slabs_.clear();
        metal_cache_bytes_ = 0;
        exp_ = nullptr;
        exp_at_ = 0;
        cached_ = 0;
    }

    void populate_slab(int il, const std::vector<int>& experts) {
        Layer& L = layers_[(size_t) il];
        const size_t cap = experts.size() * L.slot_bytes + strata::poly::kTail;
        uint8_t* base = (uint8_t*) dmalloc(cap, "test metal slab");
        MetalExpertSlab slab{base, cap, 0};
        for (int e : experts) {
            uint8_t* dst = slab.base + slab.used;
            slab.used += L.slot_bytes;
            uint8_t* hv = static_cast<uint8_t*>(strata::gpu::host_view(dst));
            require(hv != nullptr, "test slab host_view must be non-null");
            std::memcpy(hv, L.exp_gate + (size_t) e * L.gu_stride, L.gu_bytes);
            std::memcpy(hv + L.gu_bytes, L.exp_up + (size_t) e * L.u_stride, L.u_bytes);
            std::memcpy(hv + L.gu2(), L.exp_down + (size_t) e * L.d_bytes, L.d_bytes);
            L.slot[(size_t) e] = dst;
            ++cached_;
            exp_at_ += L.slot_bytes;
        }
        metal_slabs_.push_back(slab);
        metal_cache_bytes_ += cap;
        if (!exp_) exp_ = base;
    }

    const uint8_t* l0_backing_ptr() const { return l0_backing_.data(); }
    size_t l0_backing_bytes() const { return l0_backing_.size(); }

protected:
    MetalVmStats metal_vm_stats() const override { return mock_vm; }
    uint64_t metal_now_ms() const override { return mock_now_ms; }
    uint32_t metal_end_read_settle_sleep_ms() const noexcept override { return 0; }
    std::optional<uint64_t> metal_host_available() const override { return mock_host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override { return mock_host; }
    uint64_t metal_host_total_bytes() const override { return mock_total_ram; }
    size_t metal_current_allocated_bytes() const override {
        if (use_real_alloc_delta) return mock_non_cache_metal + metal_cache_bytes_ + mock_extra_wired + (size_t) dev_alloc_bytes_;
        return mock_non_cache_metal + metal_cache_bytes_;
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void* metal_alloc_scratch(size_t bytes) override {
        if (fail_all_scratch_alloc) {
            throw std::runtime_error("injected double OOM for Metal scratch");
        }
        if (fail_next_batch_scratch_alloc && bytes == metal_scratch_batch_floats_ * sizeof(float)) {
            fail_next_batch_scratch_alloc = false;
            throw std::runtime_error("injected OOM for Metal batch scratch regrow");
        }
        if (fail_next_non_few_scratch_alloc && bytes != metal_scratch_few_floats_ * sizeof(float)) {
            fail_next_non_few_scratch_alloc = false;
            throw std::runtime_error("injected OOM for Metal sized scratch regrow");
        }
        if (fail_next_few_scratch_alloc && bytes == metal_scratch_few_floats_ * sizeof(float)) {
            fail_next_few_scratch_alloc = false;
            throw std::runtime_error("injected OOM for Metal few scratch shrink");
        }
        return dmalloc(bytes, "scratch");
    }
    bool bells() const override { return mock_bells; }
    void on_eval_done(int64_t pos0, int n) override { eval_done_calls.push_back({pos0, n}); }
    void on_drop_recordings() override {
        ++drop_recordings_calls;
        if (fail_drop_recordings_on_call > 0 && drop_recordings_calls == fail_drop_recordings_on_call) {
            fail_drop_recordings_on_call = 0;
            throw std::runtime_error("injected shrink failure inside metal_proactive_prompt_headroom");
        }
    }
    bool scratch_layouts() const override { return scratch_fixture_on; }
    void assign_scratch() override {
        if (!scratch_fixture_on) return;
        const size_t sf = (buf_rows_ >= strata::poly::kStageRows) ? kTestBatchScoreFloats : kTestFewScoreFloats;
        test_score = fbuf(sf);
        if (scratch_ != nullptr) test_score_floats = sf;
        if (buf_rows_ >= strata::poly::kStageRows) {
            test_awork = fbuf((size_t) buf_rows_ * 64);
            test_work_halves = 2048;
            test_q8w = fbuf(test_work_halves);
        } else {
            test_awork = nullptr;
            test_q8w = nullptr;
            test_work_halves = 0;
        }
    }
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t pos, uint8_t*) override { saved_mark_positions.push_back(pos); }

private:
    std::vector<uint8_t> l0_backing_;
    std::vector<uint8_t> l1_backing_;
};

void test_metal_temp_stage_reclaim_and_reseed() {
    ScopedMetalAimdOffGuard aimd_off;
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr uint64_t GiB = uint64_t(1) << 30;

    // 1. STRATA_METAL_END_READ_STAGE_FREE lifecycle: release in end_read(), 0 double-count in
    //    post_cache_vram_breakdown(), lazy re-alloc in ensure_stage(), and opt-out / >18 GiB / ahead_slots_ guards.
    {
        namespace md = strata::poly::metal_detail;
        struct TopoGuard {
            ~TopoGuard() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
            }
        } topo_guard;
        // Pin an unmeasured non-M3 topology so block 1 validates the <=18 GiB rule on every host (M3 or M4).
        md::MetalHwTopo m4_pro_20c_24g{};
        m4_pro_20c_24g.is_apple10 = false;
        m4_pro_20c_24g.gpu_gen = 16;
        m4_pro_20c_24g.gpu_cores = 20;
        m4_pro_20c_24g.host_ram_bytes = 24 * GiB;
        md::set_hw_topo_override_for_test(&m4_pro_20c_24g);
        md::set_metal_autotune_override_for_test(1);

        MetalEndReadTestEngine eng;
        const size_t st_bytes = 256 * KiB;
        eng.setup_temp_stage_fixture(st_bytes, 16 * GiB, /*env_mode=*/-1);
        require(eng.stage_temp_enabled(), "16 GiB balanced Metal auto-enables temp stage_");
        eng.mock_total_ram = 18 * GiB;
        require(eng.stage_temp_enabled(), "18 GiB (<= 16 GB tier max) auto-enables temp stage_");
        eng.mock_total_ram = 16 * GiB;
        require(eng.end_read_unclamp_enabled(), "16 GiB balanced Metal auto-enables end-read unclamp");
        eng.mock_total_ram = 24 * GiB;
        require(!eng.end_read_unclamp_enabled(), "24 GiB (> 18 GiB whitelist) defaults end-read unclamp OFF");
        eng.set_unclamp_env(1);
        require(eng.end_read_unclamp_enabled(), "STRATA_METAL_END_READ_UNCLAMP=1 opts in on > 18 GiB");
        eng.set_unclamp_env(0);
        eng.mock_total_ram = 16 * GiB;
        require(!eng.end_read_unclamp_enabled(), "STRATA_METAL_END_READ_UNCLAMP=0 rolls back on 16 GiB");
        eng.set_unclamp_env(-1);

        // Before initial ensure_stage(): post_cache_vram_breakdown() still reserves stage_narrow_.
        require(eng.stage_ptr() == nullptr && !eng.stage_temp_released(), "initial stage_ is null and not released");
        require(eng.post_cache_vram_breakdown().stage == st_bytes + 256 + strata::poly::kTail,
                "pre-load post_cache_vram_breakdown must reserve stage_narrow_");

        // Allocate stage_ (like load()), verify tracked in dev_allocs_ and breakdown.stage == 0.
        eng.call_ensure_stage();
        uint8_t* first_ptr = eng.stage_ptr();
        require(first_ptr != nullptr && !eng.stage_temp_released(), "ensure_stage allocates stage_");
        require(eng.is_dev_tracked(first_ptr), "stage_ must be tracked in dev_allocs_/dev_alloc_sizes_");
        require(eng.post_cache_vram_breakdown().stage == 0, "allocated stage_ must not be double-counted");

        // Release in end_read(): removed from dev_allocs_, stage_==nullptr, AND breakdown.stage MUST stay 0!
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "end_read must release temp stage_ on 16 GiB");
        require(!eng.is_dev_tracked(first_ptr), "released stage_ must be removed from dev_allocs_ and dev_alloc_sizes_");
        require(eng.post_cache_vram_breakdown().stage == 0,
                "post_cache_vram_breakdown().stage must be 0 when stage_ is intentionally released for Decode");

        // Verify metal_compute_target_cache_bytes() does NOT deduct stage_narrow_ after release!
        const size_t target_released = eng.test_compute_target(/*for_runtime_mind=*/false);
        // Re-allocate lazily on Turn 2 prefill via ensure_stage().
        eng.call_ensure_stage();
        uint8_t* second_ptr = eng.stage_ptr();
        require(second_ptr != nullptr && !eng.stage_temp_released(), "Turn 2 ensure_stage re-allocates stage_");
        require(eng.is_dev_tracked(second_ptr), "re-allocated stage_ must be tracked in dev_allocs_");
        const size_t target_allocated = eng.test_compute_target(/*for_runtime_mind=*/false);
        require(target_released >= target_allocated,
                "target cache bytes after temp stage_ release must never be lower due to stage double-counting");

        // STRATA_METAL_END_READ_STAGE_FREE=0 keeps stage_ resident across end_read().
        eng.set_stage_temp_env(0);
        require(!eng.stage_temp_enabled(), "STRATA_METAL_END_READ_STAGE_FREE=0 must disable temp stage_");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr && !eng.stage_temp_released(),
                "STRATA_METAL_END_READ_STAGE_FREE=0 must keep stage_ resident");

        // > 18 GiB (including 24 GiB and 36 GiB) keeps stage_ resident by default (-1), and releases when opted in (1).
        eng.mock_total_ram = 24 * GiB;
        eng.set_stage_temp_env(-1);
        require(!eng.stage_temp_enabled(), "24 GiB (> 18 GiB whitelist) must keep stage_ resident by default");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr, "24 GiB default must not release stage_");

        eng.mock_total_ram = 36 * GiB;
        require(!eng.stage_temp_enabled(), "36 GiB must keep stage_ resident by default");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr, "36 GiB default must not release stage_");

        eng.set_stage_temp_env(1);
        require(eng.stage_temp_enabled(), "STRATA_METAL_END_READ_STAGE_FREE=1 opts in on > 18 GiB");
        // ahead_slots_ > 0 must block temp release even when env=1!
        eng.set_ahead_slots(4);
        require(!eng.stage_temp_enabled(), "ahead_slots_ > 0 must block temp stage_ release");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr, "ahead_slots_ > 0 must never null stage_");
        eng.set_ahead_slots(0);
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(),
                "explicit STRATA_METAL_END_READ_STAGE_FREE=1 releases stage_ when ahead_slots_==0");
    }

    // 1a. Targeted 18 GiB threshold bypass for apple9-m3-24g (end_read_stage_free & end_read_unclamp).
    {
        namespace md = strata::poly::metal_detail;
        struct TopoGuard {
            TopoGuard() { md::set_metal_m3_broad_opt_override_for_test(0); }
            ~TopoGuard() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
                md::set_metal_m3_broad_opt_override_for_test(-1);
            }
        } topo_guard;
        auto make_topo = [&](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib * GiB;
            return t;
        };
        const md::MetalHwTopo m3_8c_24 = make_topo(false, 15, 8, 24);
        const md::MetalHwTopo m3_10c_24 = make_topo(false, 15, 10, 24);
        const md::MetalHwTopo m3_10c_18g = make_topo(false, 15, 10, 18);
        const md::MetalHwTopo m3_10c_16g = make_topo(false, 15, 10, 16);
        const md::MetalHwTopo m3_pro_14c_24g = make_topo(false, 15, 14, 24);
        const md::MetalHwTopo m4_pro_20c_24g = make_topo(false, 16, 20, 24);
        const md::MetalHwTopo a10_64g = make_topo(true, 17, 20, 64);
        const md::MetalHwTopo m4_16g = make_topo(false, 16, 10, 16);

        MetalEndReadTestEngine eng;
        eng.setup_temp_stage_fixture(256 * KiB, 24 * GiB, /*env_mode=*/-1);
        eng.set_unclamp_env(-1);

        // m3_8c_24 and m3_10c_24 + 24 GiB + autotune=1 + unset env -> both true.
        for (const md::MetalHwTopo* t : {&m3_8c_24, &m3_10c_24}) {
            md::set_hw_topo_override_for_test(t);
            md::set_metal_autotune_override_for_test(1);
            require(eng.stage_temp_enabled() && eng.end_read_unclamp_enabled(),
                    "1a: m3_8c_24 / m3_10c_24 (24 GiB, autotune=1, unset env) must bypass <=18 GiB cap");
        }

        // m3_10c_18g: tier defaults remain false while engine methods still return true via <= 18 GiB cap.
        md::set_hw_topo_override_for_test(&m3_10c_18g);
        md::set_metal_autotune_override_for_test(1);
        eng.mock_total_ram = 18 * GiB;
        {
            const md::MetalTierDefaults d18 = md::metal_tier_defaults_now();
            require(!d18.end_read_stage_free && !d18.end_read_unclamp,
                    "1a: m3_10c_18g tier defaults for end_read_stage_free and end_read_unclamp must stay false");
        }
        require(eng.stage_temp_enabled() && eng.end_read_unclamp_enabled(),
                "1a: m3_10c_18g engine methods still return true via <= 18 GiB cap");
        eng.mock_total_ram = 24 * GiB;

        // m3_10c_16g topo with mismatched mock_total_ram=24 GiB -> fails closed (false).
        md::set_hw_topo_override_for_test(&m3_10c_16g);
        md::set_metal_autotune_override_for_test(1);
        require(!eng.stage_temp_enabled() && !eng.end_read_unclamp_enabled(),
                "1a: m3_10c_16g with mismatched mock_total_ram=24 GiB must fail closed");

        // m3_10c_24 + autotune=0 -> both false.
        md::set_hw_topo_override_for_test(&m3_10c_24);
        md::set_metal_autotune_override_for_test(0);
        require(!eng.stage_temp_enabled() && !eng.end_read_unclamp_enabled(),
                "1a: m3_10c_24 with autotune=0 must return false for stage_free and unclamp");

        // m3_10c_24 + explicit env=0 -> both false even when autotune=1.
        md::set_metal_autotune_override_for_test(1);
        eng.set_stage_temp_env(0);
        eng.set_unclamp_env(0);
        require(!eng.stage_temp_enabled() && !eng.end_read_unclamp_enabled(),
                "1a: m3_10c_24 with explicit env=0 must return false for stage_free and unclamp");
        eng.set_stage_temp_env(-1);
        eng.set_unclamp_env(-1);

        // m3_10c_24 + mocked 32 GiB -> both false (honors metal_host_total_bytes()).
        eng.mock_total_ram = 32 * GiB;
        require(!eng.stage_temp_enabled() && !eng.end_read_unclamp_enabled(),
                "1a: m3_10c_24 with mock_total_ram=32 GiB must return false for stage_free and unclamp");

        // Unmeasured / non-M3 tiers stay strictly false > 18 GiB.
        for (const md::MetalHwTopo& t : {m3_pro_14c_24g, m4_pro_20c_24g, a10_64g}) {
            md::set_hw_topo_override_for_test(&t);
            eng.mock_total_ram = t.host_ram_bytes;
            require(!eng.stage_temp_enabled() && !eng.end_read_unclamp_enabled(),
                    "1a: m3_pro_14c_24g / m4_pro_20c_24g / a10_64g must return false for stage_free and unclamp");
        }

        // m4_16g graduates mmq_sized_alloc == true while staying byte-identical on <= 18 GiB rule.
        md::set_hw_topo_override_for_test(&m4_16g);
        eng.set_mmq_sized_alloc_env(-1);
        require(eng.test_mmq_sized_alloc_enabled(), "1a: m4_16g graduates mmq_sized_alloc == true");
        eng.mock_total_ram = 16 * GiB;
        require(eng.stage_temp_enabled() && eng.end_read_unclamp_enabled(),
                "1a: m4_16g (16 GiB) stays true via <=18 GiB cap");
        eng.mock_total_ram = 24 * GiB;
        require(!eng.stage_temp_enabled() && !eng.end_read_unclamp_enabled(),
                "1a: m4_16g with mock_total_ram=24 GiB stays false (no M3 bypass)");

        // Direct Metal runtime branch matrix for STRATA_POLY_FAST_TOPP and STRATA_POLY_BCO_WARM_RESUME.
        auto check_fast_and_bco_matrix = [&](const char* label, const md::MetalHwTopo& topo, int at_mode,
                                             bool expect_fast_topp, bool expect_bco_warm) {
            md::set_hw_topo_override_for_test(&topo);
            md::set_metal_autotune_override_for_test(at_mode);
            for (const char* unset_v : {(const char*) nullptr, ""}) {
                require(strata::poly::Sampler::fast_topp_enabled_for_env(unset_v) == expect_fast_topp, label);
                require(md::metal_bco_warm_resume_enabled_for_env(unset_v) == expect_bco_warm, label);
            }
            for (const char* on_v : {"1", "on", "ON", "true", "TRUE", "yes", "YES"}) {
                require(strata::poly::Sampler::fast_topp_enabled_for_env(on_v), label);
                require(md::metal_bco_warm_resume_enabled_for_env(on_v), label);
            }
            for (const char* off_v : {"0", "off", "OFF", "false", "FALSE", "no", "NO", "invalid", "2", "trueish"}) {
                require(!strata::poly::Sampler::fast_topp_enabled_for_env(off_v), label);
                require(!md::metal_bco_warm_resume_enabled_for_env(off_v), label);
            }
        };
        const md::MetalHwTopo m2_10c_24g = make_topo(false, 14, 10, 24);
        check_fast_and_bco_matrix("1a: m3_10c_24 autotune=1", m3_10c_24, 1, true, true);
        check_fast_and_bco_matrix("1a: m3_8c_24 autotune=1", m3_8c_24, 1, true, true);
        check_fast_and_bco_matrix("1a: m3_10c_24 autotune=0", m3_10c_24, 0, false, false);
        check_fast_and_bco_matrix("1a: m4_16g autotune=1", m4_16g, 1, true, true);
        check_fast_and_bco_matrix("1a: m4_16g autotune=0", m4_16g, 0, false, false);
        check_fast_and_bco_matrix("1a: m3_pro_14c_24g autotune=1", m3_pro_14c_24g, 1, true, false);
        check_fast_and_bco_matrix("1a: m2_10c_24g autotune=1", m2_10c_24g, 1, false, false);
    }

    // 1b. Proactive headroom check in ensure_stage(): when cur + need > small_cap on 16 GiB with
    //     metal_stage_temp_released_ == true, ensure_stage() shrinks slabs BEFORE dmalloc without recursing.
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        require(eng.slab_count() == 2 && eng.cached_experts() == 4, "two slabs populated before proactive check");
        const size_t st_bytes = 256 * KiB;
        eng.set_stage_sizes(st_bytes);
        eng.call_ensure_stage();
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "temp stage_ released before Turn 2");

        const size_t cap = eng.small_ram_cap();
        require(cap != SIZE_MAX, "16 GiB must have finite small_ram_cap()");
        // Set mock_non_cache_metal so cur + stage_need exceeds small_cap by ~1 slab.
        eng.use_real_alloc_delta = false;
        eng.mock_non_cache_metal = cap - eng.cache_bytes() - 64 * KiB;
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr && !eng.stage_temp_released(), "ensure_stage() re-allocates stage_ cleanly");
        require(eng.slab_count() < 2 && eng.cached_experts() < 4,
                "ensure_stage() must proactively shrink expert slabs when cur + need > small_cap");
    }

    // 1c. Proactive headroom check in ensure_stage() accounts for metal_host_footprint_bytes() AND
    //     metal_external_reserve_bytes() even when cur + need <= small_cap!
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        const size_t st_bytes = 256 * KiB;
        eng.set_stage_sizes(st_bytes);
        eng.call_ensure_stage();
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "temp stage_ released before 1c check");

        const size_t cap = eng.small_ram_cap();
        const size_t host_own = 512 * MiB;
        const size_t ext_res = 256 * MiB;
        eng.set_host_pool_bytes(host_own);
        eng.set_external_reserve_mib(/*asked_mib=*/256, /*vram_res_mib=*/512);  // ext_res = 256 MiB
        eng.use_real_alloc_delta = false;
        // cur + need is well below small_cap (by ~768 MiB - stage), yet cur + host_own + need > small_cap - ext_res!
        eng.mock_non_cache_metal = cap - ext_res - host_own - eng.cache_bytes() - 64 * KiB;
        const size_t cur = eng.mock_non_cache_metal + eng.cache_bytes();
        require(cur + st_bytes + 256 + strata::poly::kTail <= cap,
                "precondition: cur + need must be <= raw small_cap");
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr && !eng.stage_temp_released(), "1c ensure_stage() re-allocates cleanly");
        require(eng.slab_count() < 2 && eng.cached_experts() < 4,
                "ensure_stage() must proactively shrink when cur + host_own + need > small_cap - ext_res");
    }

    // 1d. Proactive headroom check in ensure_stage() enforces opt_.max_vram_mib even on > 24 GiB (small_cap==SIZE_MAX).
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 36 * GiB;
        eng.set_stage_temp_env(1);
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        const size_t st_bytes = 256 * KiB;
        eng.set_stage_sizes(st_bytes);
        eng.call_ensure_stage();
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "temp stage_ released before 1d check");
        require(eng.small_ram_cap() == SIZE_MAX, "36 GiB must have SIZE_MAX small_ram_cap()");

        const int vram_cap_mib = 4096;
        const size_t vram_cap = size_t(vram_cap_mib) << 20;
        eng.set_max_vram_mib(vram_cap_mib);
        eng.use_real_alloc_delta = false;
        eng.mock_non_cache_metal = vram_cap - eng.cache_bytes() - 64 * KiB;
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr && !eng.stage_temp_released(), "1d ensure_stage() re-allocates cleanly");
        require(eng.slab_count() < 2 && eng.cached_experts() < 4,
                "ensure_stage() must proactively shrink when cur + need > max_vram_mib");
    }

    // 2. end_read(allow_refill) unclamped safe reclaim + allow_refill=false skip (cancel / BYIELD).
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});  // 2 of 6 experts resident
        eng.set_stage_sizes(64 * KiB);
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr, "stage_ allocated before cancel test");

        // (a) Cancel / BYIELD (allow_refill=false): releases temp stage_, MUST NOT grow expert cache!
        eng.set_prompt_shrink(/*active=*/true, size_t(2157) * MiB);
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr, "end_read(false) must still release temp stage_");
        require(eng.cached_experts() == 2, "end_read(false) must NEVER stall on SSD expert reload");

        // (b) Normal completion (allow_refill=true): shrunk_during_prompt (2157 MiB) > freed_prompt (~64 KiB)
        //     reclaims all 4 remaining experts cleanly up to unclamped safe target!
        eng.call_ensure_stage();
        eng.set_prompt_shrink(/*active=*/true, size_t(2157) * MiB);
        eng.end_read(/*allow_refill=*/true);
        require(eng.stage_ptr() == nullptr, "end_read(true) releases temp stage_");
        require(eng.cached_experts() == 6,
                "end_read(true) must grow back up to unclamped safe target after mid-prefill shrink");
    }

    // 4. DqStore release helper tier gate + end_read() lease safety + deferred MMQ Turn-2 cycle / capture guard.
    {
        namespace md = strata::poly::metal_detail;
        struct OverrideGuard {
            ~OverrideGuard() {
                md::set_dq_store_release_for_test(-1);
                md::set_hw_topo_override_for_test(nullptr);
            }
        } ov_guard;

        md::MetalHwTopo topo = md::hw_topo();

        md::set_dq_store_release_for_test(-1);
        topo.host_ram_bytes = 16 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        require(md::dq_store_release_on_end_read_enabled(), "16 GiB defaults dq_store_release ON");

        topo.host_ram_bytes = 18 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        require(md::dq_store_release_on_end_read_enabled(), "18 GiB defaults dq_store_release ON");

        topo.host_ram_bytes = 24 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        const bool legacy_955 = strata::poly::metal_moe_mpp_a10_mode() >= 3 ||
                                md::dense_i8_splitk_small_n_enabled() ||
                                strata::poly::metal_gr_prefill_i8_enabled() ||
                                md::metal_gdn_wy_m3_enabled();
        require(md::dq_store_release_on_end_read_enabled() == legacy_955,
                "24 GiB unset preserves #955 dq_store_release condition");

        md::set_dq_store_release_for_test(1);
        require(md::dq_store_release_on_end_read_enabled(), "override=1 enables dq_store_release on 24 GiB");

        topo.host_ram_bytes = 16 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        md::set_dq_store_release_for_test(0);
        require(!md::dq_store_release_on_end_read_enabled(), "override=0 disables dq_store_release on 16 GiB");

        // Verify active RAII lease blocks end_read() release and unleased end_read() releases cleanly.
        md::set_dq_store_release_for_test(1);
        MetalEndReadTestEngine eng;
        eng.setup_temp_stage_fixture(256 * KiB, 16 * GiB, /*env_mode=*/0);
        md::DqStoreLease lease = md::dq_store_ensure_leased(2 * MiB, eng.stream_ptr());
        require(static_cast<bool>(lease) && md::dq_store_cap_bytes() >= 2 * MiB,
                "dq_store_ensure_leased allocates DqStore");
        eng.end_read(/*allow_refill=*/false);
        require(md::dq_store_cap_bytes() >= 2 * MiB, "active DqStoreLease must block end_read() release");
        lease.reset();
        eng.end_read(/*allow_refill=*/false);
        require(md::dq_store_cap_bytes() == 0 && md::dq_store_retired_bytes() == 0,
                "unleased end_read() must release DqStore");

        // Verify deferred MMQ (7-slot incl. mqx_) materialize -> end_read() release -> Turn-2 re-materialize -> capture pin guard.
        eng.setup_deferred_mmq_fixture(64 * KiB, /*has_mqx=*/true);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.mqx_ptr() == nullptr,
                "deferred MMQ (7-slot) fixture starts unmaterialized with mqx_==nullptr");
        eng.call_ensure_mqx();
        void* mmq_p1 = eng.deferred_mmq_base();
        require(!eng.deferred_mmq_flag() && mmq_p1 != nullptr && eng.deferred_mmq_ptrs_populated(),
                "Turn-1 ensure_metal_mqx_buffer() materializes and populates all 7 pointers incl. mqx_");
        require(eng.is_dev_tracked(mmq_p1), "materialized deferred MMQ base must be tracked");
        // Populate held_xq_ pointing to mqx_ and verify end_read() drops held_xq_ to avoid dangling pointer.
        const float dummy_x = 1.0f;
        eng.set_held_x_for_test(&dummy_x, eng.mqx_ptr());
        eng.end_read(/*allow_refill=*/false);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.deferred_mmq_ptrs_cleared(),
                "end_read() releases uncaptured deferred MMQ and resets deferred flag/pointers incl. mqx_");
        require(eng.held_xq_ptr() == nullptr, "release_metal_moe_mmq_buffers() must clear held_xq_ when freeing mqx_");
        require(!eng.is_dev_tracked(mmq_p1), "released deferred MMQ base must be untracked");

        eng.call_ensure_deferred_mmq();
        void* mmq_p2 = eng.deferred_mmq_base();
        require(!eng.deferred_mmq_flag() && mmq_p2 != nullptr && eng.deferred_mmq_ptrs_populated(),
                "Turn-2 ensure_metal_moe_mmq_buffers() re-materializes cleanly");
        eng.set_deferred_mmq_captured(true);
        eng.end_read(/*allow_refill=*/false);
        require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() == mmq_p2 && eng.deferred_mmq_ptrs_populated(),
                "captured deferred MMQ must stay resident across end_read()");
        eng.set_deferred_mmq_captured(false);
        eng.call_release_deferred_mmq();
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.deferred_mmq_ptrs_cleared(),
                "uncaptured release_metal_moe_mmq_buffers() frees deferred MMQ after clearing capture flag");

        // Verify already-materialized mqx_ gets pinned when ensure_metal_mqx_buffer() runs during stream capture,
        // stays pinned across end_read(), and gets unpinned after metal_invalidate_graphs() so end_read() frees it.
        eng.call_ensure_deferred_mmq();
        void* mmq_p3 = eng.deferred_mmq_base();
        require(!eng.deferred_mmq_flag() && mmq_p3 != nullptr && !eng.deferred_mmq_captured(),
                "already-materialized MMQ starts uncaptured before capture");
        {
            auto s = static_cast<strata::gpu::Stream>(eng.stream_ptr());
            require(strata::gpu::begin_capture(s) == strata::gpu::kSuccess, "begin_capture for mqx pin check");
            eng.call_ensure_mqx();
            strata::gpu::Graph gr{};
            require(strata::gpu::end_capture(s, &gr) == strata::gpu::kSuccess, "end_capture for mqx pin check");
            if (gr) strata::gpu::graph_destroy(gr);
        }
        require(eng.deferred_mmq_captured(),
                "already-materialized mqx_ must be pinned when ensure_metal_mqx_buffer() runs during stream capture");
        eng.end_read(/*allow_refill=*/false);
        require(eng.deferred_mmq_base() == mmq_p3 && eng.deferred_mmq_ptrs_populated(),
                "pinned already-materialized MMQ must stay resident across end_read()");
        eng.call_invalidate_graphs();
        require(!eng.deferred_mmq_captured(),
                "metal_invalidate_graphs() must clear metal_moe_mmq_captured_ once all graphs are destroyed");
        eng.end_read(/*allow_refill=*/false);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.deferred_mmq_ptrs_cleared(),
                "end_read() after metal_invalidate_graphs() must reclaim unpinned MMQ scratch");

        // Verify 6-slot Apple10 moe_mpp_a10 mode (has_mqx=false): ensure_metal_mqx_buffer() is a no-op and
        // NEVER materializes unused MoE MMQ buffers while resident mqx_ stays untouched.
        int dummy_resident_mqx = 42;
        eng.set_mqx_resident_for_test(&dummy_resident_mqx);
        eng.setup_deferred_mmq_fixture(64 * KiB, /*has_mqx=*/false);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.mqx_ptr() == &dummy_resident_mqx,
                "6-slot A10 fixture keeps mqx_ resident and defers only 6 MoE buffers");
        eng.call_ensure_mqx();
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr,
                "ensure_metal_mqx_buffer() must not materialize 6-slot MoE MMQ when has_mqx==false");
        eng.set_mqx_resident_for_test(nullptr);
    }

    // 5. Policy matrix for STRATA_METAL_SKIP_UNUSED_MMQ & STRATA_METAL_SCRATCH_SHRINK (verified Apple9 tiers: M4 <= 24 GiB, M3 24 GiB).
    {
        namespace md = strata::poly::metal_detail;
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            const char* v = std::getenv(k);
            return {v != nullptr, v ? std::string(v) : std::string()};
        };
        const auto saved_mmq = save_env("STRATA_METAL_SKIP_UNUSED_MMQ");
        const auto saved_scr = save_env("STRATA_METAL_SCRATCH_SHRINK");
        struct EnvGuard {
            std::pair<bool, std::string> mmq, scr;
            EnvGuard(std::pair<bool, std::string> m, std::pair<bool, std::string> s)
                : mmq(std::move(m)), scr(std::move(s)) {
                md::set_metal_m3_broad_opt_override_for_test(0);
            }
            ~EnvGuard() {
                md::set_metal_m3_broad_opt_override_for_test(-1);
                md::set_metal_autotune_override_for_test(-1);
                md::set_hw_topo_override_for_test(nullptr);
                if (mmq.first) setenv("STRATA_METAL_SKIP_UNUSED_MMQ", mmq.second.c_str(), 1);
                else unsetenv("STRATA_METAL_SKIP_UNUSED_MMQ");
                if (scr.first) setenv("STRATA_METAL_SCRATCH_SHRINK", scr.second.c_str(), 1);
                else unsetenv("STRATA_METAL_SCRATCH_SHRINK");
            }
        } eg{saved_mmq, saved_scr};

        auto make_topo = [&](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib * GiB;
            return t;
        };
        const md::MetalHwTopo m4_16 = make_topo(false, 16, 10, 16);
        const md::MetalHwTopo m4_24 = make_topo(false, 16, 10, 24);
        const md::MetalHwTopo m3_8c_24 = make_topo(false, 15, 8, 24);
        const md::MetalHwTopo m3_10c_24 = make_topo(false, 15, 10, 24);
        const md::MetalHwTopo m3_16 = make_topo(false, 15, 10, 16);
        const md::MetalHwTopo m3_10c_18 = make_topo(false, 15, 10, 18);
        const md::MetalHwTopo m3_pro_14c_18 = make_topo(false, 15, 14, 18);
        const md::MetalHwTopo m3_14c_24 = make_topo(false, 15, 14, 24);
        const md::MetalHwTopo m3_16c_24 = make_topo(false, 15, 16, 24);
        const md::MetalHwTopo m3_18c_24 = make_topo(false, 15, 18, 24);
        const md::MetalHwTopo m3_32 = make_topo(false, 15, 10, 32);
        const md::MetalHwTopo m2_24 = make_topo(false, 14, 10, 24);
        const md::MetalHwTopo m4_32 = make_topo(false, 16, 10, 32);
        const md::MetalHwTopo m4_pro = make_topo(false, 16, 20, 24);
        const md::MetalHwTopo a10_48 = make_topo(true, 17, 20, 48);
        const md::MetalHwTopo a10_64 = make_topo(true, 17, 20, 64);

        unsetenv("STRATA_METAL_SKIP_UNUSED_MMQ");
        unsetenv("STRATA_METAL_SCRATCH_SHRINK");
        md::set_metal_autotune_override_for_test(1);

        md::set_hw_topo_override_for_test(&m4_16);
        require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "M4-16G default SKIP_UNUSED_MMQ ON");
        require(MetalEndReadTestEngine::test_scratch_shrink_enabled(), "M4-16G default SCRATCH_SHRINK ON");

        md::set_hw_topo_override_for_test(&m4_24);
        require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "M4-24G default SKIP_UNUSED_MMQ ON");
        require(MetalEndReadTestEngine::test_scratch_shrink_enabled(), "M4-24G default SCRATCH_SHRINK ON");

        // Verified Apple9 M3 24 GiB tier (8c/10c) defaults both ON, with clean AUTOTUNE=0 rollback.
        for (const md::MetalHwTopo* m3_on : {&m3_8c_24, &m3_10c_24}) {
            md::set_hw_topo_override_for_test(m3_on);
            require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "M3-24G default SKIP_UNUSED_MMQ ON");
            require(MetalEndReadTestEngine::test_scratch_shrink_enabled(), "M3-24G default SCRATCH_SHRINK ON");
        }
        md::set_hw_topo_override_for_test(&m3_10c_24);
        md::set_metal_autotune_override_for_test(0);
        require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "M3-24G AUTOTUNE=0 disables SKIP_UNUSED_MMQ");
        require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(), "M3-24G AUTOTUNE=0 disables SCRATCH_SHRINK");
        md::set_metal_autotune_override_for_test(1);

        // STRATA_METAL_AUTOTUNE=0 rolls both back cleanly on M4-16G.
        md::set_hw_topo_override_for_test(&m4_16);
        md::set_metal_autotune_override_for_test(0);
        require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "AUTOTUNE=0 disables SKIP_UNUSED_MMQ");
        require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(), "AUTOTUNE=0 disables SCRATCH_SHRINK");
        md::set_metal_autotune_override_for_test(1);

        // Layer 1 Apple9 streaming tiers (m3_16..m3_16c_24) enable both SKIP_UNUSED_MMQ & SCRATCH_SHRINK.
        for (const md::MetalHwTopo* stream_t : {&m3_16, &m3_10c_18, &m3_pro_14c_18, &m3_14c_24, &m3_16c_24}) {
            md::set_hw_topo_override_for_test(stream_t);
            require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(),
                    "apple9-stream-base must default SKIP_UNUSED_MMQ ON");
            require(MetalEndReadTestEngine::test_scratch_shrink_enabled(),
                    "apple9-stream-base must default SCRATCH_SHRINK ON");
        }
        // Layer 1 Apple9 base-only (>16c or >24G) enables SKIP_UNUSED_MMQ only; SCRATCH_SHRINK stays OFF.
        for (const md::MetalHwTopo* base_t : {&m3_18c_24, &m3_32, &m4_32, &m4_pro}) {
            md::set_hw_topo_override_for_test(base_t);
            require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(),
                    "apple9-base must default SKIP_UNUSED_MMQ ON");
            require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(),
                    "apple9-base (>16c/>24G) must default SCRATCH_SHRINK OFF");
        }
        // Hard boundaries (Apple8 M2, Apple10 48 GiB, Apple11) MUST keep both OFF.
        md::MetalHwTopo a11_24_mut = make_topo(true, 18, 12, 24);
        a11_24_mut.is_apple11 = true;
        const md::MetalHwTopo& a11_24 = a11_24_mut;
        for (const md::MetalHwTopo* off_t : {&m2_24, &a10_48, &a11_24}) {
            md::set_hw_topo_override_for_test(off_t);
            require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(),
                    "baseline Apple8 / Apple10-48G / Apple11 must default SKIP_UNUSED_MMQ OFF");
            require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(),
                    "baseline Apple8 / Apple10-48G / Apple11 must default SCRATCH_SHRINK OFF");
        }

        // Verified Apple10 >= 64 GiB defaults SKIP_UNUSED_MMQ ON (with AUTOTUNE=0 rollback), SCRATCH_SHRINK OFF.
        md::set_hw_topo_override_for_test(&a10_64);
        require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "A10-64G default SKIP_UNUSED_MMQ ON");
        require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(), "A10-64G default SCRATCH_SHRINK OFF");
        md::set_metal_autotune_override_for_test(0);
        require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "A10-64G AUTOTUNE=0 disables SKIP_UNUSED_MMQ");
        md::set_metal_autotune_override_for_test(1);

        // Explicit =1 enables on unmeasured Apple10 / Apple10-64G; explicit =0 disables on M4-16G / M3-24G / Apple10-64G.
        md::set_hw_topo_override_for_test(&a10_48);
        setenv("STRATA_METAL_SKIP_UNUSED_MMQ", "1", 1);
        require(MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "explicit =1 forces SKIP_UNUSED_MMQ on A10-48G");
        md::set_hw_topo_override_for_test(&a10_64);
        setenv("STRATA_METAL_SCRATCH_SHRINK", "1", 1);
        require(MetalEndReadTestEngine::test_scratch_shrink_enabled(), "explicit =1 forces SCRATCH_SHRINK on A10-64G");
        setenv("STRATA_METAL_SKIP_UNUSED_MMQ", "0", 1);
        require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "explicit =0 disables SKIP_UNUSED_MMQ on A10-64G");

        md::set_hw_topo_override_for_test(&m4_16);
        setenv("STRATA_METAL_SKIP_UNUSED_MMQ", "0", 1);
        setenv("STRATA_METAL_SCRATCH_SHRINK", "0", 1);
        require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "explicit =0 rolls back SKIP_UNUSED_MMQ on M4");
        require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(), "explicit =0 rolls back SCRATCH_SHRINK on M4");

        md::set_hw_topo_override_for_test(&m3_10c_24);
        require(!MetalEndReadTestEngine::test_skip_unused_mmq_enabled(), "explicit =0 rolls back SKIP_UNUSED_MMQ on M3-24G");
        require(!MetalEndReadTestEngine::test_scratch_shrink_enabled(), "explicit =0 rolls back SCRATCH_SHRINK on M3-24G");
    }

    // 6. Metal scratch_ 512 -> 31 shrink at end_read(), safe Turn-2 regrow at take_prompt(),
    //    17..31 non-regrow, proactive cache shrink above cap, and OOM rollback.
    {
        MetalEndReadTestEngine eng;
        eng.setup_scratch_shrink_fixture(/*prompt_rows=*/512, 16 * GiB);
        const size_t batch_b = eng.scratch_batch_bytes();
        const size_t few_b = eng.scratch_few_bytes();
        require(batch_b > few_b, "512-row batch scratch must exceed 31-row few scratch");
        float* const orig_scratch = eng.scratch_ptr();
        const float* const orig_logits_host = eng.logits_host_ptr();
        require(orig_scratch != nullptr && !eng.scratch_is_few() && eng.cur_buf_rows() == 512,
                "initial scratch_ starts at 512 rows");
        require(eng.wf_ptr() != nullptr && eng.test_awork != nullptr && eng.test_q8w != nullptr,
                "initial 512-row scratch populates wf_, awork_, q8w_");
        require(eng.test_score_floats == MetalEndReadTestEngine::kTestBatchScoreFloats,
                "initial score_floats_ matches batch layout");
        require(orig_logits_host == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                "initial logits_host_ matches host_view(logits_)");

        // (a) end_read() shrinks 512 -> 31, frees exact (batch_b - few_b), updates logits_host_, nulls batch ptrs.
        const uint64_t dev_before = eng.tracked_dev_bytes();
        eng.end_read(/*allow_refill=*/false);
        const uint64_t dev_after = eng.tracked_dev_bytes();
        float* const few_scratch = eng.scratch_ptr();
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                "end_read() shrinks scratch_ to kStageRows - 1 (31)");
        require(few_scratch != nullptr && eng.is_dev_tracked(few_scratch),
                "shrunk 31-row scratch_ must be allocated and tracked");
        require(orig_scratch == few_scratch || !eng.is_dev_tracked(orig_scratch),
                "old 512-row scratch_ must be untracked after dfree_tracked");
        require(dev_before - dev_after == (uint64_t) (batch_b - few_b),
                "end_read() scratch shrink must free exact (batch_bytes - few_bytes)");
        require(eng.test_score_floats == MetalEndReadTestEngine::kTestFewScoreFloats,
                "shrink updates score_floats_ to few layout");
        require(eng.wf_ptr() == nullptr && eng.test_awork == nullptr && eng.test_q8w == nullptr &&
                    eng.test_work_halves == 0,
                "shrink must clear dangling batch-only pointers (wf_, awork_, q8w_, work_halves_)");
        require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                "shrink must refresh logits_host_ to new buffer's host_view(logits_)");

        // (b) take_prompt(need_rows) for need_rows in 17..31 must NOT regrow scratch_!
        for (int nr : {17, 24, 31}) {
            eng.call_take_prompt(nr);
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_ptr() == few_scratch,
                    "take_prompt(17..31) must keep 31-row scratch_ without regrowing");
        }

        // (c) Turn-2 take_prompt(512) triggers proactive cache shrink when used + batch_b > eff_small_cap,
        //     regrows 31 -> 512, and restores wf_/awork_/q8w_/score_floats_/logits_host_.
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        const size_t slabs_before = eng.slab_count();
        const size_t cache_before = eng.cache_bytes();
        const size_t cap = eng.small_ram_cap();
        require(cap != SIZE_MAX && slabs_before == 2, "16 GiB cap and 2 slabs ready for Turn-2 regrow");
        eng.use_real_alloc_delta = false;
        // Position non-cache usage so cur + batch_b exceeds cap by ~1 slab.
        eng.mock_non_cache_metal = cap - cache_before - (batch_b > 64 * KiB ? batch_b - 64 * KiB : 0);
        eng.set_prompt_shrink(/*active=*/false, 0);

        eng.set_in_read_for_test(true);
        eng.call_take_prompt(512);
        eng.set_in_read_for_test(false);
        require(!eng.scratch_is_few() && eng.cur_buf_rows() == 512 && eng.scratch_ptr() != nullptr,
                "Turn-2 take_prompt(512) must regrow scratch_ back to 512 rows");
        require(eng.is_dev_tracked(eng.scratch_ptr()), "regrown 512-row scratch_ must be tracked");
        require(eng.wf_ptr() != nullptr && eng.test_awork != nullptr && eng.test_q8w != nullptr &&
                    eng.test_work_halves == 2048,
                "regrow must restore wf_, awork_, q8w_, work_halves_");
        require(eng.test_score_floats == MetalEndReadTestEngine::kTestBatchScoreFloats,
                "regrow must restore batch score_floats_");
        require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                "regrow must refresh logits_host_ to regrown buffer's host_view(logits_)");
        require(eng.slab_count() < slabs_before && eng.cache_bytes() < cache_before,
                "Turn-2 regrow above small_cap must proactively shrink expert cache slabs");
        require(eng.prompt_active_flag() && eng.prompt_shrunk_bytes_val() == (cache_before - eng.cache_bytes()),
                "Turn-2 regrow cache shrink must set metal_prompt_active_ and record exact shrunk bytes once");

        // (d) OOM rollback on failed Turn-2 batch regrow restores valid 31-row scratch_ and propagates exception.
        eng.end_read(/*allow_refill=*/false);
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                "re-shrunk to 31 rows before OOM rollback check");
        eng.mock_non_cache_metal = 0;  // keep slabs untouched during OOM check
        eng.fail_next_batch_scratch_alloc = true;
        bool threw_oom = false;
        try {
            eng.call_take_prompt(512);
        } catch (const std::runtime_error&) {
            threw_oom = true;
        }
        require(threw_oom, "injected batch scratch OOM must propagate out of take_prompt()");
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                "OOM rollback must restore metal_scratch_is_few_==true and buf_rows_==31");
        require(eng.scratch_ptr() != nullptr && eng.is_dev_tracked(eng.scratch_ptr()),
                "OOM rollback must leave a valid tracked 31-row scratch_");
        require(eng.wf_ptr() == nullptr && eng.test_awork == nullptr && eng.test_q8w == nullptr,
                "OOM rollback must keep batch-only pointers cleared");
        require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                "OOM rollback must refresh logits_host_ to restored 31-row buffer");

        // Verify engine recovers cleanly on a subsequent retry once memory is available.
        eng.call_take_prompt(512);
        require(!eng.scratch_is_few() && eng.cur_buf_rows() == 512 && eng.scratch_ptr() != nullptr,
                "subsequent take_prompt(512) after OOM rollback must regrow cleanly");

        // (e) Turn-2 short prompt take_prompt(20) (17..31): must proactively shrink expert cache headroom
        //     and materialize deferred MMQ WITHOUT regrowing scratch_ from 31 to 512.
        eng.end_read(/*allow_refill=*/false);
        float* const few_short = eng.scratch_ptr();
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                "31-row scratch ready before 17..31 short-prompt MMQ headroom check");
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        const size_t mmq_short_b = 128 * KiB;
        eng.setup_deferred_mmq_fixture(mmq_short_b, /*has_mqx=*/true);
        const size_t short_slabs_before = eng.slab_count();
        const size_t short_cache_before = eng.cache_bytes();
        eng.use_real_alloc_delta = false;
        eng.mock_non_cache_metal = cap - short_cache_before - 64 * KiB;  // cur + 128 KiB exceeds cap by 64 KiB
        eng.set_prompt_shrink(/*active=*/false, 0);
        eng.call_take_prompt(20);
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                    eng.scratch_ptr() == few_short,
                "take_prompt(20) must keep 31-row scratch_ without regrowing");
        require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr && eng.deferred_mmq_ptrs_populated(),
                "take_prompt(20) must materialize deferred MMQ before Layer 0 moe_rows()");
        require(eng.slab_count() < short_slabs_before && eng.cache_bytes() < short_cache_before,
                "take_prompt(20) above cap must proactively shrink expert cache headroom for deferred MMQ");
        eng.end_read(/*allow_refill=*/false);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr,
                "end_read() releases short-prompt deferred MMQ cleanly");

        // (f) Rollback when headroom shrink throws inside regrow_metal_scratch_to_batch():
        //     call #1 of on_drop_recordings() is regrow's pre-free metal_invalidate_graphs();
        //     call #2 is inside metal_proactive_prompt_headroom() -> metal_shrink_cache() -> metal_invalidate_graphs().
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        eng.setup_deferred_mmq_fixture(0, /*has_mqx=*/false);
        eng.use_real_alloc_delta = false;
        eng.mock_non_cache_metal = cap - eng.cache_bytes() - (batch_b > 64 * KiB ? batch_b - 64 * KiB : 0);
        eng.drop_recordings_calls = 0;
        eng.fail_drop_recordings_on_call = 2;
        bool threw_shrink = false;
        try {
            eng.call_take_prompt(512);
        } catch (const std::runtime_error&) {
            threw_shrink = true;
        }
        require(threw_shrink, "throw inside metal_proactive_prompt_headroom() must propagate");
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                "headroom-shrink failure must roll back to valid 31-row scratch_");
        require(eng.scratch_ptr() != nullptr && eng.is_dev_tracked(eng.scratch_ptr()),
                "headroom-shrink rollback must leave a valid tracked 31-row scratch_");
        require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                "headroom-shrink rollback must refresh logits_host_");

        // (g) Explicit STRATA_METAL_SCRATCH_SHRINK=1 on > 24 GiB && all_cached() shrinks via !want_free_prompt fallback.
        eng.mock_non_cache_metal = 0;
        eng.call_take_prompt(512);
        require(!eng.scratch_is_few() && eng.cur_buf_rows() == 512, "512-row scratch active before >24 GiB fallback check");
        eng.mock_total_ram = 64 * GiB;
        eng.populate_slab(0, {4, 5});  // all 6 experts resident -> all_cached() == true, small_ram_cap() == SIZE_MAX
        require(eng.small_ram_cap() == SIZE_MAX, "64 GiB must have SIZE_MAX small_ram_cap()");
        eng.end_read(/*allow_refill=*/false);
        require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                "explicit opt-in scratch shrink must also shrink on >24 GiB && all_cached() via fallback branch");

        // (h) Double-OOM during regrow zeroes ALL derived scratch pointers (no dangling r_/logits_/score_/awork_).
        eng.fail_all_scratch_alloc = true;
        bool threw_double_oom = false;
        try {
            eng.call_take_prompt(512);
        } catch (const std::runtime_error&) {
            threw_double_oom = true;
        }
        eng.fail_all_scratch_alloc = false;
        require(threw_double_oom, "double-OOM must propagate");
        require(eng.scratch_ptr() == nullptr && eng.r_ptr() == nullptr && eng.wf_ptr() == nullptr &&
                    eng.logits_ptr() == nullptr && eng.test_score == nullptr && eng.test_awork == nullptr &&
                    eng.test_q8w == nullptr && eng.logits_host_ptr() == eng.h_logits_ptr(),
                "double-OOM must zero all derived scratch pointers and fall logits_host_ back to h_logits_");
    }

    // 7. Short-turn Metal read() optimization:
    //    (a) env parsers for STRATA_METAL_SHORT_READ_NO_STAGE_MAX & STRATA_METAL_SCRATCH_SIZED_REGROW,
    //    (b) Bugfix #1: all=29, n_marks=1, !prompt_lends_ does NOT regrow scratch_,
    //    (c) Part 2: STRATA_METAL_SHORT_READ_NO_STAGE_MAX=64 overrides layer-major path even when read_rows_ > rows_,
    //        all >= stage_ahead, and !bells(), skipping regrow/MMQ/stage & preserving marks for all=29 & 64,
    //        while all=65 uses normal path,
    //    (d) Part 3: STRATA_METAL_SCRATCH_SIZED_REGROW=1 bucketed regrow (106->128, 200->256, 0->rows_),
    //        read_rows_ > rows_ eval & layer-major paths at buf_rows_==128 < rows_, end_read() shrink back to 31,
    //        initial & upgrade-phase regrow OOM rollback, shrink rollback to prev_bytes (128-row), and double-OOM recovery.
    {
        // (a) Env parser validation (including tri-state -1 unset vs 0 explicit-off)
        require(Engine::parse_metal_short_read_no_stage_max_env(nullptr) == -1,
                "unset STRATA_METAL_SHORT_READ_NO_STAGE_MAX returns -1 (auto/off)");
        require(Engine::parse_metal_short_read_no_stage_max_env("") == -1,
                "empty STRATA_METAL_SHORT_READ_NO_STAGE_MAX returns -1 (auto/off)");
        require(Engine::parse_metal_short_read_no_stage_max_env("0") == 0, "0 -> 0");
        require(Engine::parse_metal_short_read_no_stage_max_env("31") == 31, "31 -> 31");
        require(Engine::parse_metal_short_read_no_stage_max_env("64") == 64, "64 -> 64");
        require(Engine::parse_metal_short_read_no_stage_max_env("256") == 256, "256 -> 256");
        for (const char* bad : {"-1", "257", "abc", " 64", "64x"}) {
            bool threw = false;
            try {
                (void) Engine::parse_metal_short_read_no_stage_max_env(bad);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "invalid STRATA_METAL_SHORT_READ_NO_STAGE_MAX must throw std::runtime_error");
        }
        {
            namespace md = strata::poly::metal_detail;
            auto save_env = [](const char* k) {
                const char* v = std::getenv(k);
                return std::pair<bool, std::string>(v != nullptr, v ? std::string(v) : std::string());
            };
            const auto saved_bcr = save_env("STRATA_METAL_BELL_CARD_ROWS");
            const auto saved_sb = save_env("STRATA_METAL_STEP_BELL");
            struct TierPolicyGuard {
                std::pair<bool, std::string> bcr, sb;
                ~TierPolicyGuard() {
                    md::set_hw_topo_override_for_test(nullptr);
                    md::set_metal_autotune_override_for_test(-1);
                    if (bcr.first) setenv("STRATA_METAL_BELL_CARD_ROWS", bcr.second.c_str(), 1);
                    else unsetenv("STRATA_METAL_BELL_CARD_ROWS");
                    if (sb.first) setenv("STRATA_METAL_STEP_BELL", sb.second.c_str(), 1);
                    else unsetenv("STRATA_METAL_STEP_BELL");
                }
            } guard{saved_bcr, saved_sb};

            md::MetalHwTopo m4_16g{};
            m4_16g.is_apple10 = false;
            m4_16g.gpu_gen = 16;
            m4_16g.gpu_cores = 10;
            m4_16g.host_ram_bytes = 16 * GiB;

            md::MetalHwTopo m3_24g{};
            m3_24g.is_apple10 = false;
            m3_24g.gpu_gen = 15;
            m3_24g.gpu_cores = 10;
            m3_24g.host_ram_bytes = 24 * GiB;

            MetalEndReadTestEngine env_eng;
            // With autotune=0 (baseline), unset (-1) resolves to 0 / false.
            md::set_metal_autotune_override_for_test(0);
            env_eng.set_short_read_no_stage_max(-1);
            env_eng.set_scratch_sized_regrow_env(-1);
            require(env_eng.test_short_read_no_stage_max() == 0,
                    "unset (-1) with autotune=0 resolves to 0 (baseline OFF)");
            require(!env_eng.test_scratch_sized_regrow_enabled(),
                    "unset (-1) sized_regrow with autotune=0 resolves to false (baseline OFF)");
            env_eng.set_short_read_no_stage_max(0);
            require(env_eng.test_short_read_no_stage_max() == 0, "explicit 0 resolves to 0");
            env_eng.set_short_read_no_stage_max(31);
            require(env_eng.test_short_read_no_stage_max() == 31, "explicit 31 resolves to 31");

            // On m4_16g + autotune=1, unset (-1) resolves to tier defaults 31 / true; explicit =0 and autotune=0 roll back.
            md::set_hw_topo_override_for_test(&m4_16g);
            md::set_metal_autotune_override_for_test(1);
            env_eng.set_short_read_no_stage_max(-1);
            env_eng.set_scratch_sized_regrow_env(-1);
            require(env_eng.test_short_read_no_stage_max() == 31,
                    "m4_16g unset (-1) short_read_no_stage_max resolves to tier default 31");
            require(env_eng.test_scratch_sized_regrow_enabled(),
                    "m4_16g unset (-1) scratch_sized_regrow resolves to tier default true");
            env_eng.set_short_read_no_stage_max(0);
            env_eng.set_scratch_sized_regrow_env(0);
            require(env_eng.test_short_read_no_stage_max() == 0,
                    "m4_16g explicit 0 overrides short_read_no_stage_max back to 0");
            require(!env_eng.test_scratch_sized_regrow_enabled(),
                    "m4_16g explicit 0 overrides scratch_sized_regrow back to false");
            env_eng.set_short_read_no_stage_max(-1);
            env_eng.set_scratch_sized_regrow_env(-1);
            md::set_metal_autotune_override_for_test(0);
            require(env_eng.test_short_read_no_stage_max() == 0,
                    "m4_16g autotune=0 rolls back short_read_no_stage_max to 0");
            require(!env_eng.test_scratch_sized_regrow_enabled(),
                    "m4_16g autotune=0 rolls back scratch_sized_regrow to false");

            // On m3_24g + autotune=1, unset (-1) resolves to tier defaults 31 / true; explicit =0 and autotune=0 roll back.
            md::set_hw_topo_override_for_test(&m3_24g);
            md::set_metal_autotune_override_for_test(1);
            require(env_eng.test_short_read_no_stage_max() == 31,
                    "m3_24g unset (-1) short_read_no_stage_max resolves to tier default 31");
            require(env_eng.test_scratch_sized_regrow_enabled(),
                    "m3_24g unset (-1) scratch_sized_regrow resolves to tier default true");
            env_eng.set_short_read_no_stage_max(0);
            env_eng.set_scratch_sized_regrow_env(0);
            require(env_eng.test_short_read_no_stage_max() == 0,
                    "m3_24g explicit 0 overrides short_read_no_stage_max back to 0");
            require(!env_eng.test_scratch_sized_regrow_enabled(),
                    "m3_24g explicit 0 overrides scratch_sized_regrow back to false");
            env_eng.set_short_read_no_stage_max(-1);
            env_eng.set_scratch_sized_regrow_env(-1);
            md::set_metal_autotune_override_for_test(0);
            require(env_eng.test_short_read_no_stage_max() == 0,
                    "m3_24g autotune=0 rolls back short_read_no_stage_max to 0");
            require(!env_eng.test_scratch_sized_regrow_enabled(),
                    "m3_24g autotune=0 rolls back scratch_sized_regrow to false");

            // Layer 1 apple9-stream-base (m3_pro_14c_24g) gets short_read_no_stage_max=31 & scratch_sized_regrow=true;
            // non-streaming apple9-base (m4_pro_20c_48g) and Apple8 (m2_10c_24g) stay 0 / false.
            md::MetalHwTopo m3_pro_14c_24g{};
            m3_pro_14c_24g.is_apple10 = false;
            m3_pro_14c_24g.gpu_gen = 15;
            m3_pro_14c_24g.gpu_cores = 14;
            m3_pro_14c_24g.host_ram_bytes = 24 * GiB;
            md::set_hw_topo_override_for_test(&m3_pro_14c_24g);
            md::set_metal_autotune_override_for_test(1);
            require(env_eng.test_short_read_no_stage_max() == 31,
                    "m3_pro_14c_24g (apple9-stream-base) short_read_no_stage_max resolves to 31");
            require(env_eng.test_scratch_sized_regrow_enabled(),
                    "m3_pro_14c_24g (apple9-stream-base) scratch_sized_regrow resolves to true");

            md::MetalHwTopo m4_pro_20c_48g{};
            m4_pro_20c_48g.is_apple10 = false;
            m4_pro_20c_48g.gpu_gen = 16;
            m4_pro_20c_48g.gpu_cores = 20;
            m4_pro_20c_48g.host_ram_bytes = 48 * GiB;
            md::set_hw_topo_override_for_test(&m4_pro_20c_48g);
            require(env_eng.test_short_read_no_stage_max() == 0,
                    "m4_pro_20c_48g (apple9-base) unset short_read_no_stage_max stays 0");
            require(!env_eng.test_scratch_sized_regrow_enabled(),
                    "m4_pro_20c_48g (apple9-base) unset scratch_sized_regrow stays false");

            // Bell card-rows (Layer 2 m4_16g only) & step-bell (Layer 1 stream-base) tier defaults + rollback.
            unsetenv("STRATA_METAL_BELL_CARD_ROWS");
            unsetenv("STRATA_METAL_STEP_BELL");
            md::set_hw_topo_override_for_test(&m4_16g);
            md::set_metal_autotune_override_for_test(1);
            require(MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m4_16g unset STRATA_METAL_BELL_CARD_ROWS resolves to true");
            require(MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m4_16g unset STRATA_METAL_STEP_BELL resolves to true");
            for (const char* off_v : {"0", "invalid"}) {
                setenv("STRATA_METAL_BELL_CARD_ROWS", off_v, 1);
                setenv("STRATA_METAL_STEP_BELL", off_v, 1);
                require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                        "m4_16g explicit 0/invalid rolls back STRATA_METAL_BELL_CARD_ROWS");
                require(!MetalEndReadTestEngine::test_step_bell_enabled(),
                        "m4_16g explicit 0/invalid rolls back STRATA_METAL_STEP_BELL");
            }
            unsetenv("STRATA_METAL_BELL_CARD_ROWS");
            unsetenv("STRATA_METAL_STEP_BELL");
            md::set_metal_autotune_override_for_test(0);
            require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m4_16g autotune=0 rolls back STRATA_METAL_BELL_CARD_ROWS");
            require(!MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m4_16g autotune=0 rolls back STRATA_METAL_STEP_BELL");
            md::set_hw_topo_override_for_test(&m3_24g);
            md::set_metal_autotune_override_for_test(1);
            require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m3_24g unset STRATA_METAL_BELL_CARD_ROWS stays false");
            require(MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m3_24g unset STRATA_METAL_STEP_BELL resolves to true");
            setenv("STRATA_METAL_BELL_CARD_ROWS", "1", 1);
            require(MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m3_24g explicit =1 enables STRATA_METAL_BELL_CARD_ROWS");
            for (const char* off_v : {"0", "invalid"}) {
                setenv("STRATA_METAL_BELL_CARD_ROWS", off_v, 1);
                setenv("STRATA_METAL_STEP_BELL", off_v, 1);
                require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                        "m3_24g explicit 0/invalid disables STRATA_METAL_BELL_CARD_ROWS");
                require(!MetalEndReadTestEngine::test_step_bell_enabled(),
                        "m3_24g explicit 0/invalid rolls back STRATA_METAL_STEP_BELL");
            }
            unsetenv("STRATA_METAL_BELL_CARD_ROWS");
            unsetenv("STRATA_METAL_STEP_BELL");
            md::set_metal_autotune_override_for_test(0);
            require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m3_24g autotune=0 keeps STRATA_METAL_BELL_CARD_ROWS false");
            require(!MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m3_24g autotune=0 rolls back STRATA_METAL_STEP_BELL");
            md::set_hw_topo_override_for_test(&m3_pro_14c_24g);
            md::set_metal_autotune_override_for_test(1);
            require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m3_pro_14c_24g unset STRATA_METAL_BELL_CARD_ROWS stays false (Layer 2 M4-16G only)");
            require(MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m3_pro_14c_24g (apple9-stream-base) unset STRATA_METAL_STEP_BELL resolves to true");
            md::set_hw_topo_override_for_test(&m4_pro_20c_48g);
            require(!MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m4_pro_20c_48g (apple9-base) unset STRATA_METAL_BELL_CARD_ROWS stays false");
            require(!MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m4_pro_20c_48g (apple9-base) unset STRATA_METAL_STEP_BELL stays false");
            setenv("STRATA_METAL_BELL_CARD_ROWS", "1", 1);
            setenv("STRATA_METAL_STEP_BELL", "1", 1);
            require(MetalEndReadTestEngine::test_bell_card_rows_enabled(),
                    "m4_pro_20c_48g explicit =1 enables STRATA_METAL_BELL_CARD_ROWS");
            require(MetalEndReadTestEngine::test_step_bell_enabled(),
                    "m4_pro_20c_48g explicit =1 enables STRATA_METAL_STEP_BELL");
        }

        require(Engine::parse_metal_scratch_sized_regrow_env(nullptr) == -1,
                "unset STRATA_METAL_SCRATCH_SIZED_REGROW returns -1 (auto/off)");
        require(Engine::parse_metal_scratch_sized_regrow_env("") == -1,
                "empty STRATA_METAL_SCRATCH_SIZED_REGROW returns -1 (auto/off)");
        require(Engine::parse_metal_scratch_sized_regrow_env("0") == 0, "0 -> 0");
        require(Engine::parse_metal_scratch_sized_regrow_env("false") == 0, "false -> 0");
        require(Engine::parse_metal_scratch_sized_regrow_env("off") == 0, "off -> 0");
        require(Engine::parse_metal_scratch_sized_regrow_env("1") == 1, "1 -> 1");
        require(Engine::parse_metal_scratch_sized_regrow_env("true") == 1, "true -> 1");
        require(Engine::parse_metal_scratch_sized_regrow_env("on") == 1, "on -> 1");
        for (const char* bad : {"2", "-1", "auto", "yes"}) {
            bool threw = false;
            try {
                (void) Engine::parse_metal_scratch_sized_regrow_env(bad);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "invalid STRATA_METAL_SCRATCH_SIZED_REGROW must throw std::runtime_error");
        }

        // (b) Bugfix #1: all=29, n_marks=1, !prompt_lends_ with NO_STAGE_MAX=0 must NOT regrow scratch_.
        {
            MetalEndReadTestEngine eng;
            eng.setup_short_read_fixture(/*prompt_rows=*/512, 16 * GiB);
            eng.set_short_read_no_stage_max(0);
            eng.set_scratch_sized_regrow_env(0);
            eng.end_read(/*allow_refill=*/false);
            float* const few_ptr = eng.scratch_ptr();
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1,
                    "7b: shrunk to 31 rows before all=29 marked read");

            std::vector<int32_t> toks(29, 1);
            std::vector<uint8_t> mark_buf(eng.raw_state_bytes(), 0);
            Engine::Mark mark{5, mark_buf.data()};
            eng.eval_done_calls.clear();
            eng.saved_mark_positions.clear();

            require(eng.read(toks.data(), 29, &mark, 1), "7b: read(29, mark=5) succeeds");
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_ptr() == few_ptr,
                    "7b: Bugfix #1 — all=29, n_marks=1, !prompt_lends_ must NOT regrow scratch_");
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr,
                    "7b: with NO_STAGE_MAX=0, all=29 still materializes deferred MMQ");
            require(eng.eval_done_calls.size() == 2 &&
                        eng.eval_done_calls[0].second == 5 && eng.eval_done_calls[1].second == 24,
                    "7b: marked read splits into {5, 24} calls");
            require(eng.saved_mark_positions.size() == 1 && eng.saved_mark_positions[0] == 5,
                    "7b: mark checkpoint saved at exact position 5");
            eng.end_read(/*allow_refill=*/false);
        }

        // (c) Part 2: STRATA_METAL_SHORT_READ_NO_STAGE_MAX=64
        //     Use read_rows_ (1024) > rows_ (512), stage_ahead = 16 (so all >= stage_ahead), and bells() == false
        //     to prove short_no_stage_read overrides the layer-major path and does NOT require bells().
        {
            MetalEndReadTestEngine eng;
            eng.setup_short_read_fixture(/*prompt_rows=*/512, 16 * GiB, /*max_read_rows=*/1024);
            eng.set_short_read_no_stage_max(64);
            eng.set_scratch_sized_regrow_env(0);
            eng.set_stage_ahead(16);
            eng.mock_bells = false;
            eng.end_read(/*allow_refill=*/false);
            float* const few_ptr = eng.scratch_ptr();
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.deferred_mmq_flag() && eng.stage_ptr() == nullptr,
                    "7c: starting with few scratch, deferred MMQ, and null stage_");

            // all=29 with mark at 5 -> overrides layer-major path into eval() chunks {5, 16, 8}, no regrow/MMQ/stage
            {
                std::vector<int32_t> toks(29, 2);
                std::vector<uint8_t> mark_buf(eng.raw_state_bytes(), 0);
                Engine::Mark mark{5, mark_buf.data()};
                eng.eval_done_calls.clear();
                eng.saved_mark_positions.clear();
                require(eng.read(toks.data(), 29, &mark, 1), "7c: read(29, mark=5) succeeds");
                require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                            eng.scratch_ptr() == few_ptr,
                        "7c: all=29 skips scratch regrow");
                require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.stage_ptr() == nullptr,
                        "7c: all=29 skips deferred MMQ materialization and stage_ alloc");
                require(eng.eval_done_calls.size() == 3 &&
                            eng.eval_done_calls[0].second == 5 &&
                            eng.eval_done_calls[1].second == 16 &&
                            eng.eval_done_calls[2].second == 8,
                        "7c: all=29 overrides layer-major into <=16 non-staged eval() calls {5, 16, 8}");
                require(eng.saved_mark_positions.size() == 1 && eng.saved_mark_positions[0] == 5,
                        "7c: all=29 preserves mark at pos 5");
                eng.end_read(/*allow_refill=*/false);
            }

            // all=64 with mark at 5 -> overrides layer-major path into eval() chunks {5, 16, 16, 16, 11}, no regrow/MMQ/stage
            {
                const int64_t pos0 = eng.pos();
                std::vector<int32_t> toks(64, 3);
                std::vector<uint8_t> mark_buf(eng.raw_state_bytes(), 0);
                Engine::Mark mark{5, mark_buf.data()};
                eng.eval_done_calls.clear();
                eng.saved_mark_positions.clear();
                require(eng.read(toks.data(), 64, &mark, 1), "7c: read(64, mark=5) succeeds");
                require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                            eng.scratch_ptr() == few_ptr,
                        "7c: all=64 skips scratch regrow");
                require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.stage_ptr() == nullptr,
                        "7c: all=64 skips deferred MMQ materialization and stage_ alloc");
                require(eng.eval_done_calls.size() == 5 &&
                            eng.eval_done_calls[0].second == 5 &&
                            eng.eval_done_calls[1].second == 16 &&
                            eng.eval_done_calls[2].second == 16 &&
                            eng.eval_done_calls[3].second == 16 &&
                            eng.eval_done_calls[4].second == 11,
                        "7c: all=64 overrides layer-major into <=16 non-staged eval() calls {5, 16, 16, 16, 11}");
                require(eng.saved_mark_positions.size() == 1 && eng.saved_mark_positions[0] == pos0 + 5,
                        "7c: all=64 preserves mark at pos0 + 5");
                eng.end_read(/*allow_refill=*/false);
            }

            // all=65 (>64) with mark at 5 -> normal path: regrows scratch_, materializes MMQ, chunks {5, 60}
            {
                eng.set_stage_ahead(1024);
                const int64_t pos0 = eng.pos();
                std::vector<int32_t> toks(65, 4);
                std::vector<uint8_t> mark_buf(eng.raw_state_bytes(), 0);
                Engine::Mark mark{5, mark_buf.data()};
                eng.eval_done_calls.clear();
                eng.saved_mark_positions.clear();
                require(eng.read(toks.data(), 65, &mark, 1), "7c: read(65, mark=5) succeeds");
                require(!eng.scratch_is_few() && eng.cur_buf_rows() == 512,
                        "7c: all=65 exceeds NO_STAGE_MAX=64 and regrows scratch_ via normal path");
                require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr,
                        "7c: all=65 materializes deferred MMQ via normal path");
                require(eng.eval_done_calls.size() == 2 &&
                            eng.eval_done_calls[0].second == 5 &&
                            eng.eval_done_calls[1].second == 60,
                        "7c: all=65 uses normal call sizing {5, 60} instead of <=16 non-staged chunks");
                require(eng.saved_mark_positions.size() == 1 && eng.saved_mark_positions[0] == pos0 + 5,
                        "7c: all=65 preserves mark at pos0 + 5");
                eng.end_read(/*allow_refill=*/false);
            }
        }

        // (d) Part 3: STRATA_METAL_SCRATCH_SIZED_REGROW=1 (with read_rows_ = 1024 > rows_ = 512)
        {
            MetalEndReadTestEngine eng;
            eng.setup_short_read_fixture(/*prompt_rows=*/512, 16 * GiB, /*max_read_rows=*/1024);
            eng.set_short_read_no_stage_max(0);

            // Bucket helper matrix (rows_=1024 temporarily, then restored to 512)
            eng.set_rows_for_target_test(1024);
            eng.set_scratch_sized_regrow_env(0);
            require(eng.test_scratch_target_rows(106) == 1024, "sized_regrow=0 always returns rows_");
            eng.set_scratch_sized_regrow_env(1);
            require(eng.test_scratch_target_rows(0) == 1024, "need_rows=0 returns rows_");
            require(eng.test_scratch_target_rows(32) == 128, "32 -> 128");
            require(eng.test_scratch_target_rows(106) == 128, "106 -> 128");
            require(eng.test_scratch_target_rows(128) == 128, "128 -> 128");
            require(eng.test_scratch_target_rows(129) == 256, "129 -> 256");
            require(eng.test_scratch_target_rows(200) == 256, "200 -> 256");
            require(eng.test_scratch_target_rows(256) == 256, "256 -> 256");
            require(eng.test_scratch_target_rows(257) == 512, "257 -> 512");
            require(eng.test_scratch_target_rows(512) == 512, "512 -> 512");
            require(eng.test_scratch_target_rows(513) == 1024, "513 -> 1024");
            require(eng.test_scratch_target_rows(1024) == 1024, "1024 -> 1024");
            eng.set_rows_for_target_test(512);

            const size_t batch_b = eng.scratch_batch_bytes();
            const size_t few_b = eng.scratch_few_bytes();
            eng.end_read(/*allow_refill=*/false);
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_cur_bytes() == few_b,
                    "7d: shrunk to 31-row few scratch");

            // take_prompt(106) -> buf_rows_ == 128, smaller alloc than 512-row batch
            const uint64_t dev_at_few = eng.tracked_dev_bytes();
            eng.call_take_prompt(106);
            const size_t b128 = eng.scratch_cur_bytes();
            float* const p128 = eng.scratch_ptr();
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && p128 != nullptr,
                    "7d: take_prompt(106) regrows to buf_rows_==128");
            require(b128 > few_b && b128 < batch_b,
                    "7d: 128-row scratch is strictly between few and full 512-row batch");
            require(eng.wf_ptr() != nullptr && eng.test_awork != nullptr && eng.test_q8w != nullptr,
                    "7d: 128-row scratch populates batch-only pointers");
            require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                    "7d: 128-row scratch refreshes logits_host_");

            // Subsequent take_prompt(100) <= 128 keeps existing 128-row scratch without reallocating
            eng.call_take_prompt(100);
            require(eng.cur_buf_rows() == 128 && eng.scratch_ptr() == p128,
                    "7d: take_prompt(100) reuses 128-row scratch without regrow");

            // Subsequent take_prompt(200) upgrades 128 -> 256
            eng.call_take_prompt(200);
            const size_t b256 = eng.scratch_cur_bytes();
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 256 && eng.scratch_ptr() != nullptr,
                    "7d: subsequent take_prompt(200) upgrades buf_rows_ 128 -> 256");
            require(b256 > b128 && b256 < batch_b,
                    "7d: 256-row scratch is strictly between 128-row and 512-row batch");
            require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                    "7d: 256-row upgrade refreshes logits_host_");

            // Subsequent take_prompt(0) upgrades 256 -> rows_ (512)
            eng.call_take_prompt(0);
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 512 &&
                        eng.scratch_cur_bytes() == batch_b,
                    "7d: take_prompt(0) upgrades 256 -> rows_ (512)");

            // end_read() shrinks back to 31 (few) and releases deferred MMQ
            eng.end_read(/*allow_refill=*/false);
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_cur_bytes() == few_b && eng.tracked_dev_bytes() == dev_at_few,
                    "7d: end_read() shrinks back to 31 rows with exact tracked dev_alloc_bytes_");

            // Engine::read(106, mark=5) with SIZED_REGROW=1 and read_rows_ > rows_ (eval path + layer-major path)
            {
                eng.set_stage_ahead(1024);
                std::vector<int32_t> toks(106, 5);
                std::vector<uint8_t> mark_buf(eng.raw_state_bytes(), 0);
                Engine::Mark mark{5, mark_buf.data()};
                eng.eval_done_calls.clear();
                require(eng.read(toks.data(), 106, &mark, 1), "7d: read(106, mark=5) eval path succeeds with sized regrow");
                require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && eng.scratch_cur_bytes() == b128,
                        "7d: read(106, mark=5) regrows to 128 rows (not 512)");
                require(eng.eval_done_calls.size() == 2 &&
                            eng.eval_done_calls[0].second == 5 &&
                            eng.eval_done_calls[1].second == 101,
                        "7d: read(106, mark=5) runs {5, 101} within 128-row cap");
                eng.end_read(/*allow_refill=*/false);
                require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                            eng.scratch_cur_bytes() == few_b && eng.tracked_dev_bytes() == dev_at_few,
                        "7d: end_read() after 128-row read shrinks 128 -> 31 cleanly");

                // Layer-major path with read_rows_ > rows_ AND buf_rows_ == 128 < rows_ (n_packs == 2 ping-pong r_)
                eng.set_stage_ahead(16);
                const int64_t pos0 = eng.pos();
                eng.eval_done_calls.clear();
                eng.saved_mark_positions.clear();
                require(eng.read(toks.data(), 106, &mark, 1),
                        "7d: layer-major read(106, mark=5) succeeds with read_rows_ > rows_ and buf_rows_==128");
                require(eng.eval_done_calls.empty(), "7d: stage_ahead=16 genuinely took layer-major path");
                require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && eng.scratch_cur_bytes() == b128,
                        "7d: layer-major read(106) keeps 128-row sized scratch");
                require(eng.pos() == pos0 + 106, "7d: layer-major read(106) advances pos_ by 106");
                require(eng.saved_mark_positions.size() == 1 && eng.saved_mark_positions[0] == pos0 + 5,
                        "7d: layer-major read(106) saves mark at pos0 + 5");
                eng.set_stage_ahead(1024);
                eng.end_read(/*allow_refill=*/false);
            }

            // OOM rollback during initial sized regrow (31 -> 128) restores valid 31-row few scratch
            eng.fail_next_non_few_scratch_alloc = true;
            bool threw_sized_oom = false;
            try {
                eng.call_take_prompt(106);
            } catch (const std::runtime_error&) {
                threw_sized_oom = true;
            }
            require(threw_sized_oom, "7d: injected OOM during 128-row sized regrow must propagate");
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_cur_bytes() == few_b,
                    "7d: sized-regrow OOM rollback restores metal_scratch_is_few_==true, buf_rows_==31, few_b");
            require(eng.scratch_ptr() != nullptr && eng.is_dev_tracked(eng.scratch_ptr()) &&
                        eng.wf_ptr() == nullptr && eng.test_awork == nullptr && eng.test_q8w == nullptr,
                    "7d: sized-regrow OOM rollback leaves valid tracked few scratch and cleared batch pointers");
            require(eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                    "7d: sized-regrow OOM rollback refreshes logits_host_");

            // Upgrade-phase OOM (128 -> 256 fails on take_prompt(200)) rolls back cleanly to valid 31-row few scratch
            eng.call_take_prompt(106);
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && eng.scratch_cur_bytes() == b128,
                    "7d: 128-row scratch active before upgrade-phase OOM check");
            eng.fail_next_non_few_scratch_alloc = true;
            bool threw_upgrade_oom = false;
            try {
                eng.call_take_prompt(200);
            } catch (const std::runtime_error&) {
                threw_upgrade_oom = true;
            }
            require(threw_upgrade_oom, "7d: injected OOM during 128->256 upgrade must propagate");
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_cur_bytes() == few_b && eng.scratch_ptr() != nullptr &&
                        eng.is_dev_tracked(eng.scratch_ptr()) && eng.wf_ptr() == nullptr &&
                        eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                    "7d: upgrade-phase OOM rollback restores valid tracked 31-row few scratch");

            // shrink_metal_scratch_to_few() single-OOM from buf_rows_==128 rolls back to prev_bytes (128-row, not 512-row)
            eng.call_take_prompt(106);
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && eng.scratch_cur_bytes() == b128,
                    "7d: 128-row scratch active before shrink rollback check");
            eng.fail_next_few_scratch_alloc = true;
            bool threw_shrink_oom = false;
            try {
                eng.end_read(/*allow_refill=*/false);
            } catch (const std::runtime_error&) {
                threw_shrink_oom = true;
            }
            require(threw_shrink_oom, "7d: injected OOM during 128->31 shrink must propagate");
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && eng.scratch_cur_bytes() == b128 &&
                        eng.scratch_ptr() != nullptr && eng.is_dev_tracked(eng.scratch_ptr()) &&
                        eng.wf_ptr() != nullptr &&
                        eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                    "7d: shrink OOM from 128-row must roll back to 128-row prev_bytes (not 512-row)");

            // shrink_metal_scratch_to_few() double-OOM zeroes pointers & sets is_few=true/buf_rows=31/cur=0,
            // and subsequent take_prompt() recovers cleanly via scratch_ == nullptr check.
            eng.fail_all_scratch_alloc = true;
            bool threw_shrink_double_oom = false;
            try {
                eng.end_read(/*allow_refill=*/false);
            } catch (const std::runtime_error&) {
                threw_shrink_double_oom = true;
            }
            eng.fail_all_scratch_alloc = false;
            require(threw_shrink_double_oom, "7d: double-OOM during shrink must propagate");
            require(eng.scratch_ptr() == nullptr && eng.scratch_is_few() &&
                        eng.cur_buf_rows() == strata::poly::kStageRows - 1 && eng.scratch_cur_bytes() == 0 &&
                        eng.wf_ptr() == nullptr && eng.logits_host_ptr() == eng.h_logits_ptr(),
                    "7d: shrink double-OOM must zero pointers and reset buf_rows_=31, is_few_=true, cur_floats_=0");
            eng.call_take_prompt(106);
            require(!eng.scratch_is_few() && eng.cur_buf_rows() == 128 && eng.scratch_cur_bytes() == b128 &&
                        eng.scratch_ptr() != nullptr && eng.is_dev_tracked(eng.scratch_ptr()) &&
                        eng.logits_host_ptr() == static_cast<const float*>(strata::gpu::host_view(eng.logits_ptr())),
                    "7d: take_prompt(106) after shrink double-OOM recovers cleanly to 128-row scratch");
            eng.end_read(/*allow_refill=*/false);
            require(eng.scratch_is_few() && eng.cur_buf_rows() == strata::poly::kStageRows - 1 &&
                        eng.scratch_cur_bytes() == few_b,
                    "7d: final end_read() shrinks back to 31-row few scratch");
        }
    }

    // 8. Proportional Metal deferred MMQ/mqx sizing (STRATA_METAL_MMQ_SIZED_ALLOC; default ON on apple9-m4-16g,
    //    apple9-m3-24g, and apple10-m5-16g under STRATA_METAL_AUTOTUNE, OFF on ungraduated tiers):
    //    (a) env parser + tier policy matrix across graduated & ungraduated tiers,
    //    (b) compute_metal_moe_mmq_layout exact byte proportionality & flag combinations,
    //    (c) metal_mmq_target_rows bucketing & independence from scratch_sized_regrow,
    //    (d) Default-OFF invariance on ungraduated tiers (always allocates full rows_),
    //    (e) Sized materialize (64 -> 128, exact 1/8 full & mqx_bytes_),
    //    (f) In-prompt safe regrow (64 -> 200 -> 600 => 128 -> 256 -> 1024, drops held_xq_, 0 leak),
    //    (g) Release + re-materialize smaller on next turn (1024 -> release -> 64 -> 128),
    //    (h) take_prompt() delta proactive headroom avoids unnecessary slab evictions,
    //    (i) Capture safety (unmaterialized capture allocates full rows_ & pins; regrow during capture throws),
    //    (j) 6-slot (has_mqx=false) sized materialize + eager (total==0) no-op guard.
    {
        namespace md = strata::poly::metal_detail;

        // (a) Env parser + tier policy matrix across graduated & ungraduated tiers
        require(Engine::parse_metal_mmq_sized_alloc_env(nullptr) == -1,
                "8a: unset STRATA_METAL_MMQ_SIZED_ALLOC returns -1");
        require(Engine::parse_metal_mmq_sized_alloc_env("") == -1,
                "8a: empty STRATA_METAL_MMQ_SIZED_ALLOC returns -1");
        require(Engine::parse_metal_mmq_sized_alloc_env("0") == 0, "8a: 0 -> 0");
        require(Engine::parse_metal_mmq_sized_alloc_env("false") == 0, "8a: false -> 0");
        require(Engine::parse_metal_mmq_sized_alloc_env("OFF") == 0, "8a: OFF -> 0");
        require(Engine::parse_metal_mmq_sized_alloc_env("1") == 1, "8a: 1 -> 1");
        require(Engine::parse_metal_mmq_sized_alloc_env("true") == 1, "8a: true -> 1");
        require(Engine::parse_metal_mmq_sized_alloc_env("ON") == 1, "8a: ON -> 1");
        for (const char* bad : {"2", "-1", "auto", "bogus", " 1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_metal_mmq_sized_alloc_env(bad);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "8a: invalid STRATA_METAL_MMQ_SIZED_ALLOC must throw std::runtime_error");
        }
        {
            struct TopoGuard {
                TopoGuard() { md::set_metal_m3_broad_opt_override_for_test(0); }
                ~TopoGuard() {
                    md::set_hw_topo_override_for_test(nullptr);
                    md::set_metal_autotune_override_for_test(-1);
                    md::set_metal_m3_broad_opt_override_for_test(-1);
                }
            } guard;
            md::MetalHwTopo m4_16g{};
            m4_16g.is_apple10 = false;
            m4_16g.gpu_gen = 16;
            m4_16g.gpu_cores = 10;
            m4_16g.host_ram_bytes = 16 * GiB;
            md::MetalHwTopo m4_32g{};
            m4_32g.is_apple10 = false;
            m4_32g.gpu_gen = 16;
            m4_32g.gpu_cores = 10;
            m4_32g.host_ram_bytes = 32 * GiB;
            md::MetalHwTopo m3_16g{};
            m3_16g.is_apple10 = false;
            m3_16g.gpu_gen = 15;
            m3_16g.gpu_cores = 10;
            m3_16g.host_ram_bytes = 16 * GiB;
            md::MetalHwTopo m3_24g{};
            m3_24g.is_apple10 = false;
            m3_24g.gpu_gen = 15;
            m3_24g.gpu_cores = 10;
            m3_24g.host_ram_bytes = 24 * GiB;
            md::MetalHwTopo m3_pro_14c_24g{};
            m3_pro_14c_24g.is_apple10 = false;
            m3_pro_14c_24g.gpu_gen = 15;
            m3_pro_14c_24g.gpu_cores = 14;
            m3_pro_14c_24g.host_ram_bytes = 24 * GiB;
            md::MetalHwTopo a10_64g{};
            a10_64g.is_apple10 = true;
            a10_64g.gpu_gen = 17;
            a10_64g.gpu_cores = 20;
            a10_64g.host_ram_bytes = 64 * GiB;
            md::MetalHwTopo m5_8c_16g{};
            m5_8c_16g.is_apple10 = true;
            m5_8c_16g.gpu_gen = 17;
            m5_8c_16g.gpu_cores = 8;
            m5_8c_16g.host_ram_bytes = 16 * GiB;
            md::MetalHwTopo m5_10c_16g{};
            m5_10c_16g.is_apple10 = true;
            m5_10c_16g.gpu_gen = 17;
            m5_10c_16g.gpu_cores = 10;
            m5_10c_16g.host_ram_bytes = 16 * GiB;
            md::MetalHwTopo a11_20c_64g{};
            a11_20c_64g.is_apple10 = true;
            a11_20c_64g.is_apple11 = true;
            a11_20c_64g.gpu_gen = 18;
            a11_20c_64g.gpu_cores = 20;
            a11_20c_64g.host_ram_bytes = 64 * GiB;

            MetalEndReadTestEngine env_eng;
            env_eng.set_mmq_sized_alloc_env(-1);
            for (const md::MetalHwTopo& t : {m3_16g, m3_pro_14c_24g, m4_32g, a10_64g, m5_10c_16g, a11_20c_64g}) {
                md::set_hw_topo_override_for_test(&t);
                md::set_metal_autotune_override_for_test(1);
                require(!env_eng.test_mmq_sized_alloc_enabled(),
                        "8a: unset STRATA_METAL_MMQ_SIZED_ALLOC must stay strictly Default-OFF on non-graduated tiers");
                md::set_metal_autotune_override_for_test(0);
                require(!env_eng.test_mmq_sized_alloc_enabled(),
                        "8a: autotune=0 keeps STRATA_METAL_MMQ_SIZED_ALLOC OFF");
            }
            for (const md::MetalHwTopo& t : {m5_8c_16g, m3_24g, m4_16g}) {
                env_eng.set_mmq_sized_alloc_env(-1);
                md::set_hw_topo_override_for_test(&t);
                md::set_metal_autotune_override_for_test(1);
                require(env_eng.test_mmq_sized_alloc_enabled(),
                        "8a: unset STRATA_METAL_MMQ_SIZED_ALLOC resolves to true on graduated Layer 2 tier (autotune=1)");
                md::set_metal_autotune_override_for_test(0);
                require(!env_eng.test_mmq_sized_alloc_enabled(),
                        "8a: autotune=0 rolls back STRATA_METAL_MMQ_SIZED_ALLOC on graduated Layer 2 tier");
                md::set_metal_autotune_override_for_test(1);
                env_eng.set_mmq_sized_alloc_env(0);
                require(!env_eng.test_mmq_sized_alloc_enabled(),
                        "8a: explicit =0 disables STRATA_METAL_MMQ_SIZED_ALLOC on graduated Layer 2 tier");
            }
            env_eng.set_mmq_sized_alloc_env(1);
            md::set_hw_topo_override_for_test(&m3_pro_14c_24g);
            md::set_metal_autotune_override_for_test(1);
            require(env_eng.test_mmq_sized_alloc_enabled(),
                    "8a: explicit =1 enables mmq_sized_alloc on non-graduated tier");
            env_eng.set_mmq_sized_alloc_env(0);
            require(!env_eng.test_mmq_sized_alloc_enabled(), "8a: explicit =0 disables mmq_sized_alloc");

            // Direct Metal runtime branch matrix for STRATA_POLY_FAST_TOPP (Layer 1 common) and
            // STRATA_POLY_BCO_WARM_RESUME (Layer 2 apple9-m4-16g, apple9-m3-24g & apple10-m5-16g) via shared production resolvers.
            auto check_fast_and_bco_matrix = [&](const char* label, const md::MetalHwTopo& topo, int at_mode,
                                                 bool expect_fast_topp, bool expect_bco_warm) {
                md::set_hw_topo_override_for_test(&topo);
                md::set_metal_autotune_override_for_test(at_mode);
                for (const char* unset_v : {(const char*) nullptr, ""}) {
                    require(strata::poly::Sampler::fast_topp_enabled_for_env(unset_v) == expect_fast_topp, label);
                    require(md::metal_bco_warm_resume_enabled_for_env(unset_v) == expect_bco_warm, label);
                }
                for (const char* on_v : {"1", "on", "ON", "true", "TRUE", "yes", "YES"}) {
                    require(strata::poly::Sampler::fast_topp_enabled_for_env(on_v), label);
                    require(md::metal_bco_warm_resume_enabled_for_env(on_v), label);
                }
                for (const char* off_v : {"0", "off", "OFF", "false", "FALSE", "no", "NO", "invalid", "2", "trueish"}) {
                    require(!strata::poly::Sampler::fast_topp_enabled_for_env(off_v), label);
                    require(!md::metal_bco_warm_resume_enabled_for_env(off_v), label);
                }
            };
            check_fast_and_bco_matrix("8a: m4_16g autotune=1", m4_16g, 1, true, true);
            check_fast_and_bco_matrix("8a: m4_16g autotune=0", m4_16g, 0, false, false);
            check_fast_and_bco_matrix("8a: m3_24g autotune=1", m3_24g, 1, true, true);
            check_fast_and_bco_matrix("8a: m3_24g autotune=0", m3_24g, 0, false, false);
            check_fast_and_bco_matrix("8a: m3_16g autotune=1", m3_16g, 1, true, false);
            check_fast_and_bco_matrix("8a: m3_pro_14c_24g autotune=1", m3_pro_14c_24g, 1, true, false);
            check_fast_and_bco_matrix("8a: m4_32g autotune=1", m4_32g, 1, true, false);
            check_fast_and_bco_matrix("8a: a10_64g autotune=1", a10_64g, 1, true, false);
            check_fast_and_bco_matrix("8a: m5_8c_16g autotune=1", m5_8c_16g, 1, true, true);
            check_fast_and_bco_matrix("8a: m5_8c_16g autotune=0", m5_8c_16g, 0, false, false);
            check_fast_and_bco_matrix("8a: m5_10c_16g autotune=1", m5_10c_16g, 1, true, false);
            check_fast_and_bco_matrix("8a: a11_20c_64g autotune=1", a11_20c_64g, 1, false, false);
        }

        // (b) compute_metal_moe_mmq_layout proportionality & flag matrix
        {
            const auto l128 = Engine::compute_metal_moe_mmq_layout(128, 8, 2048, 512, 8192, false, false, true);
            const auto l256 = Engine::compute_metal_moe_mmq_layout(256, 8, 2048, 512, 8192, false, false, true);
            const auto l512 = Engine::compute_metal_moe_mmq_layout(512, 8, 2048, 512, 8192, false, false, true);
            const auto l1024 = Engine::compute_metal_moe_mmq_layout(1024, 8, 2048, 512, 8192, false, false, true);
            require(l128.total > 0 && l128.mqx_bytes > 0, "8b: 128-row layout must be non-zero");
            require(l256.total == 2 * l128.total && l512.total == 4 * l128.total && l1024.total == 8 * l128.total,
                    "8b: 128/256/512/1024 layouts must scale exactly 1:2:4:8");
            require(l256.mqx_bytes == 2 * l128.mqx_bytes && l512.mqx_bytes == 4 * l128.mqx_bytes &&
                        l1024.mqx_bytes == 8 * l128.mqx_bytes,
                    "8b: mqx_bytes must scale exactly 1:2:4:8");
            for (int k = 0; k < 7; ++k) {
                require((l128.at[k] & 255u) == 0, "8b: every slot offset must be 256-byte aligned");
                if (k > 0) require(l128.at[k] >= l128.at[k - 1], "8b: offsets must be non-decreasing");
            }
            require(l128.at[5] == l128.at[6], "8b: non-mixed_tiles has 0-byte slot 5 (mqu_)");

            const auto l128_mix = Engine::compute_metal_moe_mmq_layout(128, 8, 2048, 512, 8192, false, true, true);
            const auto l1024_mix = Engine::compute_metal_moe_mmq_layout(1024, 8, 2048, 512, 8192, false, true, true);
            require(l128_mix.total > l128.total && l128_mix.at[6] > l128_mix.at[5],
                    "8b: mixed_tiles reserves non-zero slot 5 (mqu_)");
            require(l1024_mix.total == 8 * l128_mix.total, "8b: mixed_tiles layout scales 1:8");

            const auto l128_nomqx = Engine::compute_metal_moe_mmq_layout(128, 8, 2048, 512, 8192, false, false, false);
            require(l128_nomqx.mqx_bytes == 0 && l128_nomqx.at[6] == 0 &&
                        l128_nomqx.total == l128.at[6],
                    "8b: defer_mqx=false excludes slot 6 and sets mqx_bytes=0");

            const auto l128_cmoe = Engine::compute_metal_moe_mmq_layout(128, 8, 2048, 512, 8192, true, false, true);
            require(l128_cmoe.at[6] == 0 && l128_cmoe.mqx_bytes == l128.mqx_bytes &&
                        l128_cmoe.total == ((l128.mqx_bytes + 255) / 256 * 256),
                    "8b: custom_moe=true, mixed=false, defer_mqx=true allocates only mqx_");

            const auto l128_cmoe_mix = Engine::compute_metal_moe_mmq_layout(128, 8, 2048, 512, 8192, true, true, true);
            require(l128_cmoe_mix.at[5] == 0 && l128_cmoe_mix.at[6] > 0 &&
                        l128_cmoe_mix.total == l128_cmoe_mix.at[6] + l128_cmoe.total,
                    "8b: custom_moe=true, mixed=true, defer_mqx=true allocates mqu_ + mqx_");

            const auto l128_empty = Engine::compute_metal_moe_mmq_layout(128, 8, 2048, 512, 8192, true, false, false);
            require(l128_empty.total == 0 && l128_empty.mqx_bytes == 0,
                    "8b: custom_moe=true, mixed=false, defer_mqx=false has total==0");

            const auto l0 = Engine::compute_metal_moe_mmq_layout(0, 8, 2048, 512, 8192, false, false, true);
            require(l0.total == 0 && l0.mqx_bytes == 0, "8b: cap_rows==0 produces empty layout");
        }

        // (c) metal_mmq_target_rows bucketing & independence from scratch_sized_regrow
        {
            MetalEndReadTestEngine eng;
            eng.set_rows_for_target_test(1024);
            eng.set_scratch_sized_regrow_env(1);
            eng.set_mmq_sized_alloc_env(0);
            require(eng.test_mmq_target_rows(64) == 1024,
                    "8c: mmq_sized_alloc=0 returns rows_ even when scratch_sized_regrow=1");

            eng.set_scratch_sized_regrow_env(0);
            eng.set_mmq_sized_alloc_env(1);
            require(eng.test_mmq_target_rows(0) == 1024, "8c: need_rows=0 -> rows_");
            require(eng.test_mmq_target_rows(-1) == 1024, "8c: need_rows<0 -> rows_");
            require(eng.test_mmq_target_rows(17) == 128, "8c: 17 -> 128");
            require(eng.test_mmq_target_rows(64) == 128, "8c: 64 -> 128 (independent of scratch_sized_regrow=0)");
            require(eng.test_mmq_target_rows(128) == 128, "8c: 128 -> 128");
            require(eng.test_mmq_target_rows(129) == 256, "8c: 129 -> 256");
            require(eng.test_mmq_target_rows(200) == 256, "8c: 200 -> 256");
            require(eng.test_mmq_target_rows(256) == 256, "8c: 256 -> 256");
            require(eng.test_mmq_target_rows(257) == 512, "8c: 257 -> 512");
            require(eng.test_mmq_target_rows(512) == 512, "8c: 512 -> 512");
            require(eng.test_mmq_target_rows(513) == 1024, "8c: 513 -> 1024");
            require(eng.test_mmq_target_rows(1024) == 1024, "8c: 1024 -> 1024");
            require(eng.test_mmq_target_rows(2048) == 1024, "8c: 2048 -> 1024");

            eng.set_rows_for_target_test(64);
            require(eng.test_mmq_target_rows(40) == 64, "8c: rows_=64 clamps bucket 128 to rows_=64");
        }

        // (d)-(g) Default-OFF invariance, sized materialize, in-prompt safe regrow, release & re-materialize smaller
        {
            // Small proportional dimensions (128..1024 rows) so real Metal dmalloc stays < 2 MiB on test hardware.
            constexpr int kRows = 1024;
            constexpr int kUsed = 2;
            constexpr int64_t kEmbd = 64;
            constexpr int64_t kFfExp = 64;
            constexpr int64_t kQMax = 128;
            const auto l128 = Engine::compute_metal_moe_mmq_layout(128, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l256 = Engine::compute_metal_moe_mmq_layout(256, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l1024 = Engine::compute_metal_moe_mmq_layout(kRows, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            require(l1024.total == 8 * l128.total && l256.total == 2 * l128.total,
                    "8d: test fixture dimensions scale 1:2:8");

            MetalEndReadTestEngine eng;
            eng.setup_temp_stage_fixture(256 * KiB, 16 * GiB, /*env_mode=*/0);
            eng.setup_sized_deferred_mmq_fixture(kRows, kUsed, kEmbd, kFfExp, kQMax,
                                                 /*custom_moe=*/false, /*mixed_tiles=*/true, /*has_mqx=*/true);
            const uint64_t dev_base = eng.tracked_dev_bytes();

            // (d) Default-OFF invariance on non-graduated tier (m3_pro_14c_24g: unset -1 and explicit 0 both allocate
            //     full rows_=1024 even for min_rows=64)
            {
                md::MetalHwTopo m3_pro_14c_24g{};
                m3_pro_14c_24g.is_apple10 = false;
                m3_pro_14c_24g.gpu_gen = 15;
                m3_pro_14c_24g.gpu_cores = 14;
                m3_pro_14c_24g.host_ram_bytes = 24 * GiB;
                struct TopoReset {
                    ~TopoReset() { md::set_hw_topo_override_for_test(nullptr); }
                } topo_reset;
                md::set_hw_topo_override_for_test(&m3_pro_14c_24g);
                for (int off_env : {-1, 0}) {
                    eng.set_mmq_sized_alloc_env(off_env);
                    eng.call_ensure_deferred_mmq(64);
                    require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr &&
                                eng.deferred_mmq_ptrs_populated(),
                            "8d: Default-OFF materializes deferred MMQ");
                    require(eng.deferred_mmq_cap_rows() == kRows &&
                                eng.deferred_mmq_cur_bytes() == l1024.total &&
                                eng.mqx_bytes_val() == l1024.mqx_bytes,
                            "8d: Default-OFF allocates full rows_=1024 even when min_rows=64");
                    require(eng.tracked_dev_bytes() == dev_base + (uint64_t) l1024.total,
                            "8d: Default-OFF tracks exact full allocation bytes");
                    eng.end_read(/*allow_refill=*/false);
                    require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                                eng.deferred_mmq_cap_rows() == 0 && eng.deferred_mmq_cur_bytes() == 0 &&
                                eng.tracked_dev_bytes() == dev_base,
                            "8d: Default-OFF end_read() frees back to dev_base");
                }
            }

            // (e) Sized materialize (min_rows=64 -> cap_rows=128, exact 1/8 full & mqx_bytes_)
            eng.set_mmq_sized_alloc_env(1);
            eng.call_ensure_deferred_mmq(64);
            void* const p128 = eng.deferred_mmq_base();
            require(!eng.deferred_mmq_flag() && p128 != nullptr && eng.deferred_mmq_ptrs_populated(),
                    "8e: min_rows=64 materializes 128-row deferred MMQ");
            require(eng.deferred_mmq_cap_rows() == 128 &&
                        eng.deferred_mmq_cur_bytes() == l128.total &&
                        eng.deferred_mmq_cur_bytes() * 8 == l1024.total &&
                        eng.mqx_bytes_val() == l128.mqx_bytes,
                    "8e: 128-row materialize has exact 1/8 bytes and exact mqx_bytes_");
            require(eng.tracked_dev_bytes() == dev_base + (uint64_t) l128.total,
                    "8e: tracked dev_alloc_bytes_ equals exact 128-row layout");

            // Fast-path reuse when subsequent call fits in 128-row bucket
            eng.call_ensure_mqx(100);
            require(eng.deferred_mmq_base() == p128 && eng.deferred_mmq_cap_rows() == 128,
                    "8e: min_rows=100 reuses 128-row buffer without realloc");

            // (f) In-prompt safe regrow (64 -> 200 -> 600 => 128 -> 256 -> 1024, drops held_xq_, no leak)
            const float dummy_x = 1.0f;
            eng.set_held_x_for_test(&dummy_x, eng.mqx_ptr());
            eng.call_ensure_mqx(200);
            void* const p256 = eng.deferred_mmq_base();
            require(p256 != nullptr && eng.deferred_mmq_ptrs_populated(), "8f: 128->256 regrow populates all 7 ptrs");
            require(eng.deferred_mmq_cap_rows() == 256 &&
                        eng.deferred_mmq_cur_bytes() == l256.total &&
                        eng.mqx_bytes_val() == l256.mqx_bytes,
                    "8f: 200-row call regrows to 256-row bucket with exact bytes and mqx_bytes_");
            require(eng.held_xq_ptr() == nullptr, "8f: 128->256 regrow must drop held_xq_");
            require(eng.is_dev_tracked(p256) && (p128 == p256 || !eng.is_dev_tracked(p128)),
                    "8f: old 128-row buffer untracked and new 256-row buffer tracked");
            require(eng.tracked_dev_bytes() == dev_base + (uint64_t) l256.total,
                    "8f: 128->256 regrow leaves zero leaked bytes");

            eng.set_held_x_for_test(&dummy_x, eng.mqx_ptr());
            eng.call_ensure_deferred_mmq(600);
            void* const p1024 = eng.deferred_mmq_base();
            require(p1024 != nullptr && eng.deferred_mmq_ptrs_populated(),
                    "8f: 256->1024 regrow populates all 7 ptrs");
            require(eng.deferred_mmq_cap_rows() == kRows &&
                        eng.deferred_mmq_cur_bytes() == l1024.total &&
                        eng.mqx_bytes_val() == l1024.mqx_bytes,
                    "8f: 600-row call regrows to full 1024-row bucket with exact bytes and mqx_bytes_");
            require(eng.held_xq_ptr() == nullptr, "8f: 256->1024 regrow must drop held_xq_");
            require(eng.is_dev_tracked(p1024) && (p256 == p1024 || !eng.is_dev_tracked(p256)),
                    "8f: old 256-row buffer untracked and new 1024-row buffer tracked");
            require(eng.tracked_dev_bytes() == dev_base + (uint64_t) l1024.total,
                    "8f: 256->1024 regrow leaves zero leaked bytes");

            // Smaller call while at 1024 must NOT shrink mid-turn
            eng.call_ensure_deferred_mmq(64);
            require(eng.deferred_mmq_base() == p1024 && eng.deferred_mmq_cap_rows() == kRows,
                    "8f: smaller min_rows=64 while at 1024 is a no-op");

            // (g) Release + re-materialize smaller on next turn (1024 -> release -> 64 -> 128)
            eng.end_read(/*allow_refill=*/false);
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.deferred_mmq_ptrs_cleared() && eng.deferred_mmq_cap_rows() == 0 &&
                        eng.deferred_mmq_cur_bytes() == 0 && eng.mqx_bytes_val() == l1024.mqx_bytes &&
                        eng.tracked_dev_bytes() == dev_base,
                    "8g: end_read() frees 1024-row MMQ, resets cap/cur=0, restores full mqx_bytes_, zero leak");

            eng.call_ensure_mqx(64);
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr &&
                        eng.deferred_mmq_cap_rows() == 128 &&
                        eng.deferred_mmq_cur_bytes() == l128.total &&
                        eng.mqx_bytes_val() == l128.mqx_bytes &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l128.total,
                    "8g: next turn min_rows=64 re-materializes smaller 128-row bucket");
            eng.call_release_deferred_mmq();
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.tracked_dev_bytes() == dev_base,
                    "8g: release frees 128-row buffer cleanly");

            // (i) Capture safety
            //   (i.1) Unmaterialized during capture: allocates FULL rows_ (1024) and pins captured=true;
            //         release / end_read must NOT free pinned buffer until metal_invalidate_graphs().
            {
                auto s = static_cast<strata::gpu::Stream>(eng.stream_ptr());
                require(strata::gpu::begin_capture(s) == strata::gpu::kSuccess,
                        "8i: begin_capture for unmaterialized MMQ check");
                eng.call_ensure_deferred_mmq(64);
                strata::gpu::Graph gr{};
                require(strata::gpu::end_capture(s, &gr) == strata::gpu::kSuccess,
                        "8i: end_capture for unmaterialized MMQ check");
                if (gr) strata::gpu::graph_destroy(gr);
            }
            void* const p_cap = eng.deferred_mmq_base();
            require(!eng.deferred_mmq_flag() && p_cap != nullptr && eng.deferred_mmq_captured() &&
                        eng.deferred_mmq_cap_rows() == kRows &&
                        eng.deferred_mmq_cur_bytes() == l1024.total &&
                        eng.mqx_bytes_val() == l1024.mqx_bytes,
                    "8i: ensure_metal_moe_mmq_buffers(64) during capture allocates full rows_ and pins captured=true");
            eng.end_read(/*allow_refill=*/false);
            require(eng.deferred_mmq_base() == p_cap && eng.deferred_mmq_ptrs_populated(),
                    "8i: end_read() must NOT free capture-pinned MMQ buffer");
            eng.call_release_deferred_mmq();
            require(eng.deferred_mmq_base() == p_cap && eng.deferred_mmq_ptrs_populated(),
                    "8i: release_metal_moe_mmq_buffers() must NOT free capture-pinned MMQ buffer");
            eng.call_invalidate_graphs();
            require(!eng.deferred_mmq_captured(), "8i: metal_invalidate_graphs() unpins captured MMQ");
            eng.end_read(/*allow_refill=*/false);
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.tracked_dev_bytes() == dev_base,
                    "8i: end_read() after metal_invalidate_graphs() reclaims unpinned MMQ cleanly");

            //   (i.2) Already materialized at 128 < rows_: capture calls with min_rows <= cap_rows (32, 64)
            //         MUST reuse the same buffer without throwing and pin captured=true (so release skips freeing);
            //         larger min_rows (200 > 128) during capture MUST throw std::logic_error and preserve p128_live;
            //         a subsequent non-capturing regrow (200) cleanly unpins & upgrades 128 -> 256.
            eng.call_ensure_deferred_mmq(64);
            void* const p128_live = eng.deferred_mmq_base();
            require(p128_live != nullptr && eng.deferred_mmq_cap_rows() == 128 && !eng.deferred_mmq_captured(),
                    "8i: 128-row buffer live and uncaptured before capture-reuse check");
            {
                auto s = static_cast<strata::gpu::Stream>(eng.stream_ptr());
                require(strata::gpu::begin_capture(s) == strata::gpu::kSuccess,
                        "8i: begin_capture for capture-reuse check");
                eng.call_ensure_deferred_mmq(32);
                eng.call_ensure_mqx(64);
                strata::gpu::Graph gr{};
                require(strata::gpu::end_capture(s, &gr) == strata::gpu::kSuccess,
                        "8i: end_capture for capture-reuse check");
                if (gr) strata::gpu::graph_destroy(gr);
            }
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() == p128_live &&
                        eng.deferred_mmq_cap_rows() == 128 && eng.deferred_mmq_cur_bytes() == l128.total &&
                        eng.deferred_mmq_captured() && eng.deferred_mmq_ptrs_match_layout(l128),
                    "8i: capture with min_rows<=cap_rows reuses 128-row buffer and pins captured=true");
            eng.call_release_deferred_mmq();
            eng.end_read(/*allow_refill=*/false);
            require(eng.deferred_mmq_base() == p128_live && eng.deferred_mmq_captured() &&
                        eng.deferred_mmq_cap_rows() == 128,
                    "8i: capture-pinned 128-row buffer must NOT be freed by release or end_read");

            bool threw_cap_regrow = false;
            {
                auto s = static_cast<strata::gpu::Stream>(eng.stream_ptr());
                require(strata::gpu::begin_capture(s) == strata::gpu::kSuccess,
                        "8i: begin_capture for regrow-during-capture guard");
                try {
                    eng.call_ensure_deferred_mmq(200);
                } catch (const std::logic_error&) {
                    threw_cap_regrow = true;
                }
                strata::gpu::Graph gr{};
                require(strata::gpu::end_capture(s, &gr) == strata::gpu::kSuccess,
                        "8i: end_capture for regrow-during-capture guard");
                if (gr) strata::gpu::graph_destroy(gr);
            }
            require(threw_cap_regrow, "8i: regrow during stream capture must throw std::logic_error");
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() == p128_live &&
                        eng.deferred_mmq_cap_rows() == 128 && eng.deferred_mmq_cur_bytes() == l128.total &&
                        eng.deferred_mmq_captured() && eng.deferred_mmq_ptrs_match_layout(l128),
                    "8i: failed regrow during capture must leave pinned 128-row buffer intact");

            // Non-capturing upgrade from capture-pinned 128 -> 256 invalidates graphs, unpins, and regrows cleanly.
            eng.call_ensure_deferred_mmq(200);
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr &&
                        !eng.deferred_mmq_captured() && eng.deferred_mmq_cap_rows() == 256 &&
                        eng.deferred_mmq_cur_bytes() == l256.total &&
                        eng.deferred_mmq_ptrs_match_layout(l256) &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l256.total,
                    "8i: non-capturing regrow from pinned 128 -> 256 invalidates graphs and upgrades cleanly");
            eng.end_read(/*allow_refill=*/false);
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.deferred_mmq_cap_rows() == 0 && eng.mqx_bytes_val() == l1024.mqx_bytes &&
                        eng.tracked_dev_bytes() == dev_base,
                    "8i: cleanup after capture-reuse & regrow-guard check");
        }

        // (k) Regrow failure & recovery hygiene:
        //     (1) Headroom-shrink throw during 128 -> 256 regrow leaves previous 128-row buffer & pointers intact,
        //         and subsequent retry recovers cleanly.
        //     (2) Full 128 -> 256 -> 512 -> 1024 -> release -> 128 -> release cycle maintains exact layout offsets
        //         and mqx_bytes_ consistency with zero leaked bytes.
        {
            constexpr int kRows = 1024;
            constexpr int kUsed = 2;
            constexpr int64_t kEmbd = 64;
            constexpr int64_t kFfExp = 64;
            constexpr int64_t kQMax = 128;
            const auto l128 = Engine::compute_metal_moe_mmq_layout(128, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l256 = Engine::compute_metal_moe_mmq_layout(256, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l512 = Engine::compute_metal_moe_mmq_layout(512, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l1024 = Engine::compute_metal_moe_mmq_layout(kRows, kUsed, kEmbd, kFfExp, kQMax, false, true, true);

            MetalEndReadTestEngine eng;
            eng.setup_temp_stage_fixture(256 * KiB, 16 * GiB, /*env_mode=*/0);
            eng.setup_sized_deferred_mmq_fixture(kRows, kUsed, kEmbd, kFfExp, kQMax,
                                                 /*custom_moe=*/false, /*mixed_tiles=*/true, /*has_mqx=*/true);
            eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
            eng.populate_slab(0, {0, 1});
            eng.populate_slab(0, {2, 3});
            eng.set_mmq_sized_alloc_env(1);
            const uint64_t dev_base = eng.tracked_dev_bytes();

            eng.call_ensure_deferred_mmq(64);
            void* const p128 = eng.deferred_mmq_base();
            require(p128 != nullptr && eng.deferred_mmq_ptrs_match_layout(l128),
                    "8k: initial 128-row pointers & mqx_bytes_ match layout");
            const float dummy_x = 1.0f;
            eng.set_held_x_for_test(&dummy_x, eng.mqx_ptr());

            // Inject throw on 2nd on_drop_recordings() call (inside metal_proactive_prompt_headroom -> shrink_cache).
            const size_t cap = eng.small_ram_cap();
            eng.use_real_alloc_delta = false;
            eng.mock_non_cache_metal = cap - eng.cache_bytes() - (l256.total - l128.total) + 32 * KiB;
            eng.drop_recordings_calls = 0;
            eng.fail_drop_recordings_on_call = 2;
            bool threw_headroom = false;
            try {
                eng.call_ensure_deferred_mmq(200);
            } catch (const std::runtime_error&) {
                threw_headroom = true;
            }
            eng.fail_drop_recordings_on_call = 0;
            require(threw_headroom, "8k: headroom-shrink failure during regrow must propagate");
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() == p128 &&
                        eng.deferred_mmq_cap_rows() == 128 && eng.deferred_mmq_cur_bytes() == l128.total &&
                        eng.deferred_mmq_ptrs_match_layout(l128) && eng.held_xq_ptr() == nullptr &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l128.total,
                    "8k: headroom-shrink failure must leave previous 128-row buffer & pointers intact with 0 leak");

            // Recovery & full bucket ladder pointer/mqx_bytes_ verification: 128 -> 256 -> 512 -> 1024 -> release -> 128 -> release
            eng.mock_non_cache_metal = 0;
            eng.call_ensure_deferred_mmq(200);
            require(eng.deferred_mmq_cap_rows() == 256 && eng.deferred_mmq_cur_bytes() == l256.total &&
                        eng.deferred_mmq_ptrs_match_layout(l256) &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l256.total,
                    "8k: retry after headroom failure recovers cleanly to 256-row layout");
            eng.call_ensure_deferred_mmq(400);
            require(eng.deferred_mmq_cap_rows() == 512 && eng.deferred_mmq_cur_bytes() == l512.total &&
                        eng.deferred_mmq_ptrs_match_layout(l512) &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l512.total,
                    "8k: 256 -> 512 regrow matches exact 512-row layout & mqx_bytes_");
            eng.call_ensure_deferred_mmq(900);
            require(eng.deferred_mmq_cap_rows() == kRows && eng.deferred_mmq_cur_bytes() == l1024.total &&
                        eng.deferred_mmq_ptrs_match_layout(l1024) &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l1024.total,
                    "8k: 512 -> 1024 regrow matches exact full layout & mqx_bytes_");
            eng.call_release_deferred_mmq();
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.deferred_mmq_ptrs_cleared() && eng.deferred_mmq_cap_rows() == 0 &&
                        eng.deferred_mmq_cur_bytes() == 0 && eng.mqx_bytes_val() == l1024.mqx_bytes &&
                        eng.tracked_dev_bytes() == dev_base,
                    "8k: release clears all pointers, restores full mqx_bytes_, and returns to dev_base");
            eng.call_ensure_mqx(64);
            require(eng.deferred_mmq_cap_rows() == 128 && eng.deferred_mmq_cur_bytes() == l128.total &&
                        eng.deferred_mmq_ptrs_match_layout(l128) &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l128.total,
                    "8k: re-materialize after release restores exact 128-row layout & mqx_bytes_");
            eng.call_release_deferred_mmq();
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.mqx_bytes_val() == l1024.mqx_bytes && eng.tracked_dev_bytes() == dev_base,
                    "8k: final release returns cleanly to dev_base");
        }

        // (h) take_prompt() proactive headroom uses sized target & delta bytes (avoids unnecessary evictions)
        {
            constexpr int kRows = 1024;
            constexpr int kUsed = 2;
            constexpr int64_t kEmbd = 64;
            constexpr int64_t kFfExp = 64;
            constexpr int64_t kQMax = 128;
            const auto l128 = Engine::compute_metal_moe_mmq_layout(128, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l256 = Engine::compute_metal_moe_mmq_layout(256, kUsed, kEmbd, kFfExp, kQMax, false, true, true);
            const auto l1024 = Engine::compute_metal_moe_mmq_layout(kRows, kUsed, kEmbd, kFfExp, kQMax, false, true, true);

            MetalEndReadTestEngine eng;
            eng.setup_scratch_shrink_fixture(/*prompt_rows=*/kRows, 16 * GiB, /*max_read_rows=*/kRows);
            eng.set_short_read_no_stage_max(0);
            eng.set_scratch_sized_regrow_env(0);  // keep scratch at 31 few rows for take_prompt(20)
            eng.set_mmq_sized_alloc_env(1);
            eng.end_read(/*allow_refill=*/false);  // shrinks scratch to 31 rows
            eng.setup_sized_deferred_mmq_fixture(kRows, kUsed, kEmbd, kFfExp, kQMax,
                                                 /*custom_moe=*/false, /*mixed_tiles=*/true, /*has_mqx=*/true);
            eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
            eng.populate_slab(0, {0, 1});
            eng.populate_slab(0, {2, 3});
            const size_t cap = eng.small_ram_cap();
            const size_t slabs_before = eng.slab_count();
            const size_t cache_before = eng.cache_bytes();
            require(cap != SIZE_MAX && slabs_before == 2, "8h: 16 GiB cap and 2 slabs ready");

            // Keep scratch at few (31 rows) and test take_prompt(20) (in 17..31 -> no scratch regrow, MMQ only!):
            // Leave headroom strictly between l128.total and l1024.total so sized MMQ fits with 0 evictions!
            const size_t room_above_128 = l128.total + 64 * KiB;
            require(room_above_128 < l1024.total, "8h: 128-row + 64 KiB must be strictly below 1024-row total");
            eng.use_real_alloc_delta = false;
            eng.mock_non_cache_metal = cap - cache_before - room_above_128;
            eng.set_prompt_shrink(/*active=*/false, 0);

            eng.call_take_prompt(20);
            void* const tp128 = eng.deferred_mmq_base();
            require(!eng.deferred_mmq_flag() && tp128 != nullptr &&
                        eng.deferred_mmq_cap_rows() == 128 &&
                        eng.deferred_mmq_cur_bytes() == l128.total,
                    "8h: take_prompt(20) with mmq_sized_alloc=1 materializes 128-row MMQ");
            require(eng.slab_count() == slabs_before && eng.cache_bytes() == cache_before,
                    "8h: take_prompt(20) sized MMQ fits in headroom with 0 slab evictions (vs full 1024 evicting)");

            // Repeat take_prompt(25) stays inside 128-row bucket with 0 realloc and 0 evictions.
            eng.call_take_prompt(25);
            require(eng.deferred_mmq_base() == tp128 && eng.deferred_mmq_cap_rows() == 128 &&
                        eng.slab_count() == slabs_before,
                    "8h: take_prompt(25) reuses 128-row MMQ with 0 evictions");

            // Tighten headroom so delta (l256 - l128) exceeds remaining room by 32 KiB and verify take_prompt(200)
            // triggers proactive shrink and upgrades 128 -> 256 cleanly (with scratch also regrown).
            eng.set_scratch_sized_regrow_env(1);
            eng.mock_non_cache_metal = cap - cache_before - (l256.total - l128.total) + 32 * KiB;
            eng.call_take_prompt(200);
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_cap_rows() == 256 &&
                        eng.deferred_mmq_cur_bytes() == l256.total &&
                        eng.mqx_bytes_val() == l256.mqx_bytes,
                    "8h: take_prompt(200) upgrades MMQ 128 -> 256 cleanly");
            require(eng.slab_count() < slabs_before && eng.cache_bytes() < cache_before,
                    "8h: take_prompt(200) proactively shrinks cache when delta exceeds cap");
            eng.end_read(/*allow_refill=*/false);
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.deferred_mmq_cap_rows() == 0,
                    "8h: end_read() releases 256-row MMQ cleanly");

            // Contrast under identical room_above_128 with Default-OFF (0): full 1024-row MMQ evicts slabs!
            eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
            eng.populate_slab(0, {0, 1});
            eng.populate_slab(0, {2, 3});
            const size_t off_slabs_before = eng.slab_count();
            const size_t off_cache_before = eng.cache_bytes();
            eng.set_mmq_sized_alloc_env(0);
            eng.mock_non_cache_metal = cap - off_cache_before - room_above_128;
            eng.call_take_prompt(20);
            require(eng.deferred_mmq_cap_rows() == kRows && eng.deferred_mmq_cur_bytes() == l1024.total,
                    "8h: Default-OFF take_prompt(20) allocates full 1024-row MMQ");
            require(eng.slab_count() < off_slabs_before && eng.cache_bytes() < off_cache_before,
                    "8h: Default-OFF take_prompt(20) evicts slabs under identical headroom");
            eng.end_read(/*allow_refill=*/false);
        }

        // (j) 6-slot (has_mqx=false) sized materialize + eager (total==0) no-op guard
        {
            constexpr int kRows = 1024;
            const auto l128_6 = Engine::compute_metal_moe_mmq_layout(128, 2, 64, 64, 128, false, true, false);
            MetalEndReadTestEngine eng;
            eng.setup_temp_stage_fixture(256 * KiB, 16 * GiB, /*env_mode=*/0);
            int dummy_mqx = 77;
            eng.set_mqx_resident_for_test(&dummy_mqx, 9999);
            eng.setup_sized_deferred_mmq_fixture(kRows, 2, 64, 64, 128,
                                                 /*custom_moe=*/false, /*mixed_tiles=*/true, /*has_mqx=*/false);
            eng.set_mmq_sized_alloc_env(1);
            const uint64_t dev_base = eng.tracked_dev_bytes();

            eng.call_ensure_mqx(64);
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.mqx_ptr() == &dummy_mqx && eng.mqx_bytes_val() == 9999,
                    "8j: 6-slot ensure_metal_mqx_buffer(64) is a no-op and leaves resident mqx_ untouched");

            eng.call_ensure_deferred_mmq(64);
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() != nullptr &&
                        eng.deferred_mmq_cap_rows() == 128 &&
                        eng.deferred_mmq_cur_bytes() == l128_6.total &&
                        eng.mqx_ptr() == &dummy_mqx && eng.mqx_bytes_val() == 9999 &&
                        eng.tracked_dev_bytes() == dev_base + (uint64_t) l128_6.total,
                    "8j: 6-slot sized materialize allocates 128-row MoE MMQ without touching resident mqx_");
            eng.call_release_deferred_mmq();
            require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.mqx_ptr() == &dummy_mqx && eng.mqx_bytes_val() == 9999 &&
                        eng.tracked_dev_bytes() == dev_base,
                    "8j: 6-slot release preserves resident mqx_ and frees back to dev_base");
            eng.set_mqx_resident_for_test(nullptr);

            // Eager mode (metal_moe_mmq_total_ == 0) with mmq_sized_alloc=1 must be a total no-op
            eng.setup_deferred_mmq_fixture(0, /*has_mqx=*/false);
            eng.set_mmq_sized_alloc_env(1);
            eng.call_ensure_deferred_mmq(64);
            eng.call_ensure_mqx(64);
            require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr &&
                        eng.deferred_mmq_cap_rows() == 0 && eng.tracked_dev_bytes() == dev_base,
                    "8j: eager mode (total==0) with mmq_sized_alloc=1 is an instant no-op");
        }
    }

    std::printf("  [PASS] test_metal_temp_stage_reclaim_and_reseed\n");
}

void test_metal_aimd_24g_reentrant_and_refill_fixes() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr uint64_t GiB = uint64_t(1) << 30;
    constexpr const char* kAimdEnv = "STRATA_METAL_AIMD_UMA";

    const char* orig_env = std::getenv(kAimdEnv);
    struct AimdEnvGuard {
        const char* key;
        bool had;
        std::string val;
        ~AimdEnvGuard() {
            if (had) setenv(key, val.c_str(), 1);
            else unsetenv(key);
        }
    } env_guard{kAimdEnv, orig_env != nullptr, orig_env ? std::string(orig_env) : std::string()};
    setenv(kAimdEnv, "1", 1);

    auto make_aimd_vm = [](uint64_t wired, uint64_t comp_pool, uint64_t reclaim, uint64_t swap_used,
                           uint32_t pressure, uint64_t swapout, uint64_t fp) {
        strata::poly::MetalVmSample vm{};
        vm.wired_bytes = wired;
        vm.compressor_bytes = comp_pool;
        vm.reclaimable_bytes = reclaim;
        vm.swap_used_bytes = swap_used;
        vm.valid = true;
        vm.pressure_level = pressure;
        vm.swapout_bytes = swapout;
        vm.proc_phys_footprint_bytes = fp;
        vm.proc_phys_footprint_valid = true;
        return vm;
    };

    // Fix #1a: Re-entrant metal_proactive_prompt_headroom() -> metal_shrink_cache() (all_cached -> partial)
    //          -> ensure_stage() sees the retired slab via MetalPendingFreeGuard, keeps Slab #2, and deducts stage_alloc.
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 24 * GiB;
        eng.mock_now_ms = 950000;
        eng.mock_host = 10000 * MiB;
        eng.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB);
        eng.test_aimd_ensure_init();
        const size_t start_cap = eng.test_aimd_start_cap_bytes();
        eng.set_aimd_cap_for_test(start_cap);
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        eng.populate_slab(0, {4, 5});
        constexpr size_t kSlabCap = 2 * 16384 + strata::poly::kTail;
        require(eng.slab_count() == 3 && eng.cache_bytes() == 3 * kSlabCap && eng.test_all_cached(),
                "Fix #1a: setup must start all_cached across 3 real slabs");

        constexpr size_t kStageBytes = 8192;
        constexpr size_t kStageAlloc = kStageBytes + 256 + strata::poly::kTail;
        eng.set_stage_sizes(kStageBytes);
        eng.set_chunk_bytes_for_test(4096);
        eng.set_stage_fit_for_test(false);
        eng.set_stage_temp_released_for_test(true);
        eng.set_in_read_for_test(true);
        eng.mock_non_cache_metal = start_cap - eng.cache_bytes() - 4000;
        eng.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 4000);

        constexpr size_t kNeed = 10000;
        eng.test_proactive_prompt_headroom(kNeed);
        require(eng.slab_count() == 2 && eng.cache_bytes() == 2 * kSlabCap,
                "Fix #1a: shrink_stage_guard must stop ensure_stage() from falsely evicting Slab #2");
        require(eng.stage_ptr() != nullptr && eng.test_stage_alloc_bytes() == kStageAlloc,
                "Fix #1a: ensure_stage() must materialize stage_ cleanly");
        const auto raw = eng.test_raw_pending_free();
        require(raw.prompt_owned && raw.freed_bytes == kSlabCap - (kNeed + kStageAlloc),
                "Fix #1a: outer pending free must deduct both need_bytes and newly allocated stage_alloc");
        require(eng.prompt_shrunk_bytes_val() == kSlabCap,
                "Fix #1a: metal_prompt_shrunk_bytes_ must still track actual retired cache bytes");
    }

    // Fix #1b: When ensure_stage() genuinely needs a 2nd slab even after Slab #3 credit,
    //          shrink_stage_guard restores outer state so outer counts Slabs #3 + #2 once (zero double-count).
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 24 * GiB;
        eng.mock_now_ms = 951000;
        eng.mock_host = 10000 * MiB;
        eng.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB);
        eng.test_aimd_ensure_init();
        const size_t start_cap = eng.test_aimd_start_cap_bytes();
        eng.set_aimd_cap_for_test(start_cap);
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        eng.populate_slab(0, {4, 5});
        constexpr size_t kSlabCap = 2 * 16384 + strata::poly::kTail;

        constexpr size_t kStageBytes = 40000;
        constexpr size_t kStageAlloc = kStageBytes + 256 + strata::poly::kTail;  // 40512 > kSlabCap (33024)
        eng.set_stage_sizes(kStageBytes);
        eng.set_chunk_bytes_for_test(4096);
        eng.set_stage_fit_for_test(false);
        eng.set_stage_temp_released_for_test(true);
        eng.set_in_read_for_test(true);
        eng.mock_non_cache_metal = start_cap - eng.cache_bytes() - 4000;
        eng.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 4000);

        constexpr size_t kNeed = 10000;
        eng.test_proactive_prompt_headroom(kNeed);
        require(eng.slab_count() == 1 && eng.cache_bytes() == kSlabCap,
                "Fix #1b: ensure_stage() must legitimately retire Slab #2 when stage_alloc exceeds Slab #3");
        const auto raw = eng.test_raw_pending_free();
        require(raw.prompt_owned && raw.freed_bytes == (2 * kSlabCap) - (kNeed + kStageAlloc),
                "Fix #1b: outer must count Slabs #3 + #2 exactly once with zero double-count");
        require(eng.prompt_shrunk_bytes_val() == 2 * kSlabCap,
                "Fix #1b: metal_prompt_shrunk_bytes_ must track exact 2 retired slabs");
    }

    // Fix #1c + Fix #2: metal_cover() post-cover refill deducts (refilled_bytes - net_wired_freed)
    //                   from outer prompt_owned pending free, and accounts stage_alloc in wired pending + refill.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        constexpr size_t kRowBytes = 132 * KiB;
        const std::vector<Spec> specs = {{kRowBytes, 1, false}};

        // (2a) stage_alloc == 0: refill grows 750 MiB against net_wired_freed = 600 MiB - 132 KiB
        //      -> deducts 150 MiB + 132 KiB from outer 500 MiB prompt_owned pending free.
        {
            MetalCoverBudgetTestEngine cov(specs, /*max_ctx=*/4097);
            cov.mock_total_ram = 24 * GiB;
            cov.mock_now_ms = 960000;
            cov.mock_host = 10000 * MiB;
            cov.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                       strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB);
            cov.test_aimd_ensure_init();
            const size_t start_cap = cov.test_aimd_start_cap_bytes();
            cov.set_aimd_cap_for_test(start_cap);
            cov.set_in_read_for_test(true);
            cov.attach_mock_exp(2000 * MiB);
            cov.mock_non_cache_metal = start_cap - 2000 * MiB - 100 * MiB;
            cov.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 100 * MiB + 500 * MiB);

            strata::poly::MetalPendingFreeSnapshot outer{};
            outer.freed_bytes = 500 * MiB;
            outer.prompt_owned = true;
            outer.prompt_ts_ms = 960000;
            outer.pre_file_backed = cov.mock_host;
            outer.pre_vm = cov.mock_vm;
            cov.set_pending_free(outer);

            cov.mock_resize_noop = true;
            cov.on_resize = [&](size_t /*limit*/) {
                if (cov.resizes == 1) cov.set_mock_cache_bytes_direct(1400 * MiB);
                else if (cov.resizes == 2) cov.set_mock_cache_bytes_direct(2150 * MiB);
            };
            cov.grow(4097);
            require(cov.covered() == 4097 && cov.resizes == 2,
                    "Fix #2a: metal_cover() must complete shrink + post-cover refill");
            const auto after = cov.test_raw_pending_free();
            require(after.prompt_owned && after.prompt_ts_ms == 960000 &&
                        after.freed_bytes == 500 * MiB - (150 * MiB + kRowBytes),
                    "Fix #2a: post-cover refill must deduct (refilled - net_wired_freed) from outer prompt_owned");
        }

        // (2b) stage_alloc == 200 MiB during shrink: net_wired_freed subtracts (net_delta + stage_alloc),
        //      and post-cover refill deducts the exact outer excess.
        {
            MetalCoverBudgetTestEngine cov(specs, /*max_ctx=*/4097);
            uint8_t dummy_stage = 0;
            struct StageReset {
                MetalCoverBudgetTestEngine& e;
                ~StageReset() { e.set_mock_stage_for_test(nullptr, 0); }
            } stage_reset{cov};

            cov.mock_total_ram = 24 * GiB;
            cov.mock_now_ms = 961000;
            cov.mock_host = 10000 * MiB;
            cov.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                       strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB);
            cov.test_aimd_ensure_init();
            const size_t start_cap = cov.test_aimd_start_cap_bytes();
            cov.set_aimd_cap_for_test(start_cap);
            cov.set_in_read_for_test(true);
            cov.attach_mock_exp(2000 * MiB);
            cov.mock_non_cache_metal = start_cap - 2000 * MiB - 100 * MiB;
            cov.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 100 * MiB + 500 * MiB);

            strata::poly::MetalPendingFreeSnapshot outer{};
            outer.freed_bytes = 500 * MiB;
            outer.prompt_owned = true;
            outer.prompt_ts_ms = 961000;
            outer.pre_file_backed = cov.mock_host;
            outer.pre_vm = cov.mock_vm;
            cov.set_pending_free(outer);

            size_t refill_guard_freed = 0;
            cov.mock_resize_noop = true;
            cov.on_resize = [&](size_t /*limit*/) {
                if (cov.resizes == 1) {
                    // Shrink 800 MiB while allocating 200 MiB stage_ -> net_cache_freed = 600 MiB.
                    cov.set_mock_cache_bytes_direct(1200 * MiB);
                    cov.set_mock_stage_for_test(&dummy_stage, 200 * MiB - 512);
                    cov.mock_non_cache_metal += 200 * MiB;
                } else if (cov.resizes == 2) {
                    refill_guard_freed = cov.test_raw_pending_free().freed_bytes;
                    cov.set_mock_cache_bytes_direct(1950 * MiB);  // refilled_bytes = 750 MiB
                }
            };
            cov.grow(4097);
            require(cov.covered() == 4097 && cov.resizes == 2,
                    "Fix #2b: metal_cover() with stage_alloc must shrink + refill cleanly");
            require(refill_guard_freed == 500 * MiB + (600 * MiB - kRowBytes),
                    "Fix #2b: kv_free_guard net_wired_freed must subtract both net_delta and stage_alloc");
            const auto after = cov.test_raw_pending_free();
            require(after.prompt_owned && after.prompt_ts_ms == 961000 &&
                        after.freed_bytes == 500 * MiB - (150 * MiB + kRowBytes),
                    "Fix #2b: post-cover refill with stage_alloc must deduct exact outer excess");
        }
    }

    // Fix #3: ensure_stage() shrinks pass alloc_need=0 and post-try deducts alloc_need once on success,
    //         keeping exact net accounting for P0 == 0, 0 < P0 < alloc_need, and P0 > alloc_need (plus
    //         real call_ensure_stage() first-try success with excess > 0).
    {
        constexpr size_t kSlabCap = 2 * 16384 + strata::poly::kTail;
        constexpr size_t kStageBytes = 8192;
        constexpr size_t kAllocNeed = kStageBytes + 256 + strata::poly::kTail;  // 8704

        auto run_retry_case = [&](size_t p0, size_t expected_after, const char* label) {
            MetalEndReadTestEngine eng;
            eng.mock_total_ram = 24 * GiB;
            eng.mock_now_ms = 965000;
            eng.mock_host = 10000 * MiB;
            eng.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                       strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB);
            eng.test_aimd_ensure_init();
            eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
            eng.populate_slab(0, {0, 1});
            eng.populate_slab(0, {2, 3});
            eng.set_in_read_for_test(true);

            if (p0 > 0) {
                strata::poly::MetalPendingFreeSnapshot seed{};
                seed.freed_bytes = p0;
                seed.prompt_owned = true;
                seed.prompt_ts_ms = eng.mock_now_ms;
                seed.pre_file_backed = eng.mock_host;
                seed.pre_vm = eng.mock_vm;
                eng.set_pending_free(seed);
            }
            // Catch shrink passes alloc_need=0; post-try deducts kAllocNeed once after dmalloc succeeds.
            eng.test_shrink_cache_for_prompt(kSlabCap, /*alloc_need=*/0);
            eng.test_consume_prompt_pending_free(kAllocNeed);
            require(eng.slab_count() == 1 && eng.test_raw_pending_free().prompt_owned &&
                        eng.test_raw_pending_free().freed_bytes == expected_after,
                    label);
        };

        run_retry_case(/*p0=*/0, kSlabCap - kAllocNeed,
                       "Fix #3: P0==0 OOM-retry must leave kSlabCap - alloc_need (no +alloc_need over-credit)");
        run_retry_case(/*p0=*/3000, 3000 + kSlabCap - kAllocNeed,
                       "Fix #3: 0<P0<alloc_need OOM-retry must leave P0 + kSlabCap - alloc_need");
        run_retry_case(/*p0=*/15000, 15000 + kSlabCap - kAllocNeed,
                       "Fix #3: P0>alloc_need OOM-retry must leave P0 + kSlabCap - alloc_need");

        // Real ensure_stage() first-try success with excess > 0 and P0 == 0: pre-try shrinks with alloc_need=0,
        // dmalloc allocates stage_, and post-try deducts kAllocNeed once -> kSlabCap - kAllocNeed.
        MetalEndReadTestEngine live;
        live.mock_total_ram = 24 * GiB;
        live.mock_now_ms = 966000;
        live.mock_host = 10000 * MiB;
        live.mock_vm = make_aimd_vm(9000 * MiB, 500 * MiB, 10000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 12000 * MiB);
        live.test_aimd_ensure_init();
        const size_t start_cap = live.test_aimd_start_cap_bytes();
        live.set_aimd_cap_for_test(start_cap);
        live.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        live.populate_slab(0, {0, 1});
        live.populate_slab(0, {2, 3});  // partial cache (4 of 6)
        live.set_stage_sizes(kStageBytes);
        live.set_stage_temp_released_for_test(true);
        live.set_in_read_for_test(true);
        live.mock_non_cache_metal = start_cap - live.cache_bytes() - 2000;  // projected = start_cap + 6704 > start_cap
        live.mock_vm.proc_phys_footprint_bytes = uint64_t(start_cap - 2000);
        live.call_ensure_stage();
        require(live.stage_ptr() != nullptr && live.slab_count() == 1 &&
                    live.test_raw_pending_free().prompt_owned &&
                    live.test_raw_pending_free().freed_bytes == kSlabCap - kAllocNeed,
                "Fix #3: real ensure_stage() pre-try shrink + post-try consume must leave kSlabCap - alloc_need");
    }

    // Fix #4: post-fill metal_predict_partial_cache() with n_moe_ > 0 && all_cached() && stage_ == nullptr
    //         must NOT deduct stage_bytes_, whereas !all_cached() && stage_ == nullptr still deducts it.
    {
        MetalCoverBudgetTestEngine eng;
        float dummy_scratch = 0.f;
        uint8_t dummy_stage = 0;
        struct PtrReset {
            MetalCoverBudgetTestEngine& e;
            ~PtrReset() {
                e.set_mock_scratch_for_test(nullptr);
                e.set_mock_stage_for_test(nullptr, 0);
            }
        } ptr_reset{eng};

        eng.mock_total_ram = 24 * GiB;
        eng.mock_now_ms = 970000;
        eng.mock_host = 10000 * MiB;
        eng.mock_vm = make_aimd_vm(2000 * MiB, 0, 10000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 756 * MiB);
        eng.test_aimd_ensure_init();
        eng.setup_predict_moe_layer_for_test(/*n_exp=*/4, /*n_cached=*/4, 16 * MiB, 16 * MiB, 32 * MiB);
        eng.set_mock_scratch_for_test(&dummy_scratch);
        eng.set_mock_stage_for_test(nullptr, 330 * MiB);
        eng.set_mock_cache_bytes_direct(256 * MiB);
        eng.mock_non_cache_metal = 500 * MiB;
        eng.set_aimd_cap_for_test(500 * MiB + 256 * MiB + 100 * MiB);  // +100 MiB margin; -230 MiB if stage deducted

        require(!eng.test_predict_partial_cache(),
                "Fix #4: post-fill n_moe_>0 && all_cached() && stage_==nullptr must not falsely deduct stage_bytes_");
        eng.set_all_cached_mock(false);
        require(eng.test_predict_partial_cache(),
                "Fix #4: partial-cache (!all_cached()) && stage_==nullptr must still deduct stage_bytes_");
        eng.set_mock_stage_for_test(&dummy_stage, 330 * MiB);
        require(!eng.test_predict_partial_cache(),
                "Fix #4: partial-cache with stage_!=nullptr must not double-deduct stage_bytes_");
    }

    // Fix #5: 24 GiB AIMD Engine::end_read() turn-boundary recovery (including short/prefix-hit turns with
    //         freed_prompt == 0), boot OS wired seeding, stale idle_wired_min_bytes reset, growth_cooldown,
    //         non-Calm calm_streak reset, and 16 GiB invariance.
    {
        // (5a) 24 GiB short/prefix-hit turn recovery from depressed cap under partial unwire.
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 24 * GiB;
        eng.mock_now_ms = 980000;
        eng.mock_host = 6000 * MiB;
        // Boot VM before GPU submits: wired_bytes=3217M with 3000M unwired boot alloc -> known_os_wired=3217M.
        eng.mock_non_cache_metal = 3000 * MiB;
        eng.mock_vm = make_aimd_vm(3217 * MiB, 500 * MiB, 10000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 3000 * MiB);
        eng.test_aimd_ensure_init();
        require(eng.test_aimd_known_os_wired_bytes() == 3217 * MiB &&
                    eng.test_aimd_idle_wired_min_bytes() == UINT64_MAX,
                "Fix #5a: boot init must seed known_os_wired_bytes directly from vm.wired_bytes");

        const size_t start_cap = eng.test_aimd_start_cap_bytes();
        const size_t depressed = start_cap - 1024 * MiB;
        eng.set_aimd_cap_for_test(depressed);
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});  // 2 of 6 experts resident (!all_cached)
        eng.set_stage_temp_env(0);     // keep stage_ off so freed_prompt == 0 (short/prefix-hit path)

        // Partial unwire (m_alloc=6000M, eff_wired=5500M, cp=8000M, known_os_wired=3217M):
        // old double-counted projected_wc = 19500M > 76% -> Hold; new projected_wc = 17217M < 76% -> Calm.
        // Stale idle_wired_min_bytes=2500M + was_unwired_idle=true from a prior idle stretch MUST reset before
        // end_read() classification so Turn 1 still classifies Calm.
        eng.mock_non_cache_metal = 6000 * MiB - eng.cache_bytes();
        eng.mock_vm = make_aimd_vm(5500 * MiB, 8000 * MiB, 6000 * MiB, 0,
                                   strata::poly::kMetalVmPressureNormal, 0, 6000 * MiB);
        eng.set_aimd_idle_ai_pending_for_test(true);
        eng.set_aimd_idle_wired_min_for_test(2500 * MiB);
        eng.set_aimd_was_unwired_idle_for_test(true);

        // Turn 1 (short/prefix-hit, freed_prompt == 0): clears idle_ai_pending, seeds idle_wired_min_bytes=5500M
        // and syncs metal_aimd_was_unwired_idle_=true for the upcoming idle stretch, and confirms streak=1.
        eng.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng.end_read(/*allow_refill=*/true);
        require(!eng.test_aimd_idle_ai_pending() && eng.test_aimd_idle_wired_min_bytes() == 5500 * MiB &&
                    eng.test_aimd_was_unwired_idle() &&
                    eng.test_aimd_calm_streak() == 1 && eng.test_aimd_cap_bytes() == depressed,
                "Fix #5a: short calm turn must clear idle_ai_pending, seed idle_wired_min_bytes, and advance streak 0 -> 1");

        // Turn 2 (+5000 ms): steps cap up by +512 MiB, grows expert cache into expanded cap, and
        // metal_refresh_vm_baseline() re-seeds idle_wired_min_bytes = 5500M while unwired_idle.
        eng.mock_now_ms += 5000;
        eng.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng.end_read(/*allow_refill=*/true);
        require(eng.test_aimd_cap_bytes() == depressed + 512 * MiB && eng.test_aimd_idle_ai_pending(),
                "Fix #5a: second spaced calm short turn must step AIMD cap up +512 MiB");
        require(eng.cached_experts() == 6 && eng.test_aimd_was_unwired_idle() &&
                    eng.test_aimd_idle_wired_min_bytes() == 5500 * MiB,
                "Fix #5a: end_read() cap step-up must grow expert cache and preserve seeded idle_wired_min_bytes");

        // (5b) growth_cooldown, non-Calm streak reset, and allow_refill=false on 24 GiB.
        MetalEndReadTestEngine eng2;
        eng2.mock_total_ram = 24 * GiB;
        eng2.mock_now_ms = 990000;
        eng2.mock_host = 6000 * MiB;
        eng2.mock_non_cache_metal = 3000 * MiB;
        eng2.mock_vm = make_aimd_vm(3217 * MiB, 500 * MiB, 10000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 3000 * MiB);
        eng2.test_aimd_ensure_init();
        const size_t cap2 = eng2.test_aimd_start_cap_bytes() - 1024 * MiB;
        eng2.set_aimd_cap_for_test(cap2);
        eng2.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng2.populate_slab(0, {0, 1});
        eng2.set_stage_temp_env(0);
        eng2.mock_non_cache_metal = 6000 * MiB - eng2.cache_bytes();
        eng2.mock_vm = make_aimd_vm(5500 * MiB, 8000 * MiB, 6000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 6000 * MiB);

        // Under growth_cooldown: clears idle_ai_pending, does NOT advance calm_streak or raise cap.
        eng2.set_last_shrink_ms_for_test(988000);
        eng2.set_aimd_idle_ai_pending_for_test(true);
        eng2.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng2.end_read(/*allow_refill=*/true);
        require(!eng2.test_aimd_idle_ai_pending() && eng2.test_aimd_calm_streak() == 0 &&
                    eng2.test_aimd_cap_bytes() == cap2,
                "Fix #5b: growth_cooldown must pause end_read() AI without advancing calm_streak");

        // After cooldown: Calm turn sets calm_streak=1, then Hold turn resets calm_streak=0!
        eng2.set_last_shrink_ms_for_test(UINT64_MAX);
        eng2.mock_now_ms += 5000;
        eng2.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng2.end_read(/*allow_refill=*/true);
        require(eng2.test_aimd_calm_streak() == 1 && eng2.test_aimd_cap_bytes() == cap2,
                "Fix #5b: post-cooldown calm turn must confirm streak=1");

        eng2.mock_vm.compressor_bytes = 10000 * MiB; // projected_wc = 19217M > 76% -> Hold
        eng2.mock_now_ms += 5000;
        eng2.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng2.end_read(/*allow_refill=*/true);
        require(eng2.test_aimd_calm_streak() == 0 && eng2.test_aimd_cap_bytes() == cap2,
                "Fix #5b: non-Calm end_read() turn must reset calm_streak to 0");

        // allow_refill=false (cancel): clears idle_ai_pending, does NOT step cap or advance calm_streak.
        eng2.mock_vm.compressor_bytes = 8000 * MiB;
        eng2.set_aimd_idle_ai_pending_for_test(true);
        eng2.mock_now_ms += 5000;
        eng2.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng2.end_read(/*allow_refill=*/false);
        require(!eng2.test_aimd_idle_ai_pending() && eng2.test_aimd_calm_streak() == 0 &&
                    eng2.test_aimd_cap_bytes() == cap2,
                "Fix #5b: allow_refill=false must pause AI recovery cleanly");

        // (5c) 16 GiB (<= 18 GiB): end_read() short turn is a 100% byte-identical no-op on AIMD state.
        MetalEndReadTestEngine eng16;
        eng16.mock_total_ram = 16 * GiB;
        eng16.mock_now_ms = 995000;
        eng16.mock_host = 5000 * MiB;
        eng16.mock_non_cache_metal = 2000 * MiB;
        eng16.mock_vm = make_aimd_vm(2500 * MiB, 500 * MiB, 6000 * MiB, 0,
                                     strata::poly::kMetalVmPressureNormal, 0, 2000 * MiB);
        eng16.test_aimd_ensure_init();
        const size_t cap16 = eng16.test_aimd_start_cap_bytes() - 768 * MiB;
        eng16.set_aimd_cap_for_test(cap16);
        eng16.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng16.populate_slab(0, {0, 1});
        eng16.set_stage_temp_env(0);
        eng16.set_aimd_idle_ai_pending_for_test(true);
        eng16.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng16.end_read(/*allow_refill=*/true);
        require(eng16.test_aimd_cap_bytes() == cap16 && eng16.test_aimd_idle_ai_pending() &&
                    eng16.test_aimd_calm_streak() == 0,
                "Fix #5c: 16 GiB end_read() must remain byte-identical (no 24 GiB AI recovery step)");

        // (5d) end_read() unwired_idle seed -> immediate idle poll #1 concurrent GPU app wired growth -> Hold,
        //      plus external_reserve > 0 (vision) & untracked short-turn prompt free guards on known_os_wired_bytes.
        MetalEndReadTestEngine eng3;
        eng3.mock_total_ram = 24 * GiB;
        eng3.mock_now_ms = 1010000;
        eng3.mock_host = 6000 * MiB;
        eng3.mock_non_cache_metal = 3000 * MiB;
        eng3.mock_vm = make_aimd_vm(3200 * MiB, 500 * MiB, 10000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 3000 * MiB);
        eng3.test_aimd_ensure_init();
        const size_t cap3 = eng3.test_aimd_start_cap_bytes() - 1024 * MiB;
        eng3.set_aimd_cap_for_test(cap3);
        eng3.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng3.populate_slab(0, {0, 1});
        eng3.set_stage_temp_env(0);

        // end_read() finishes unwired_idle (eff_wired=3200M, m_alloc=6000M, cp=7000M -> projected_wc=16200M < 76% -> Calm):
        // seeds idle_wired_min_bytes=3200M, syncs was_unwired_idle=true, advances calm_streak=1.
        eng3.mock_non_cache_metal = 6000 * MiB - eng3.cache_bytes();
        eng3.mock_vm = make_aimd_vm(3200 * MiB, 7000 * MiB, 6000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 6000 * MiB);
        eng3.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng3.end_read(/*allow_refill=*/true);
        require(eng3.test_aimd_calm_streak() == 1 && eng3.test_aimd_was_unwired_idle() &&
                    eng3.test_aimd_idle_wired_min_bytes() == 3200 * MiB,
                "Fix #5d: end_read() must seed idle_wired_min_bytes and sync was_unwired_idle");

        // Immediate idle poll #1: concurrent GPU app wires +2700M (eff_wired=5900M < 6000M, still unwired_idle):
        // idle_ext_wired_growth=2700M -> projected_wc = 5900 + 6000 + 7000 = 18900M (76.9% > 76%) -> Hold!
        // MUST reset calm_streak to 0 (no AI climb) and keep idle_wired_min_bytes == 3200M (NOT 5900M)!
        eng3.mock_now_ms += 5000;
        eng3.mock_vm.wired_bytes = 5900 * MiB;
        (void) eng3.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false);
        require(eng3.test_aimd_calm_streak() == 0 && eng3.test_aimd_cap_bytes() == cap3 &&
                    eng3.test_aimd_idle_wired_min_bytes() == 3200 * MiB,
                "Fix #5d: idle poll #1 after end_read() must catch concurrent GPU wired growth and keep min=3200M");

        // External reserve > 0 (e.g. concurrent vision encoder) active frame MUST NOT raise known_os_wired_bytes,
        // while still resetting idle_wired_min_bytes = UINT64_MAX on !unwired_idle.
        eng3.set_external_reserve_mib(/*asked_mib=*/256, /*vram_res_mib=*/768);
        eng3.mock_now_ms += 5000;
        eng3.mock_vm.wired_bytes = (6000 + 5000) * MiB;
        (void) eng3.test_mind_memory(/*allow_grow=*/true, /*mid_gen=*/false);
        require(eng3.test_aimd_known_os_wired_bytes() == 3200 * MiB &&
                    eng3.test_aimd_idle_wired_min_bytes() == UINT64_MAX,
                "Fix #5d: external_reserve > 0 active frame must not inflate known_os_wired_bytes");
        eng3.set_external_reserve_mib(/*asked_mib=*/256, /*vram_res_mib=*/256);

        // Short-turn end_read(allow_refill=false) releasing untracked prompt scratch (deferred MMQ) while
        // vm.wired_bytes still reflects pre-free wired bytes MUST NOT inflate known_os_wired_bytes.
        eng3.setup_deferred_mmq_fixture(64 * KiB, /*has_mqx=*/true);
        eng3.call_ensure_deferred_mmq();
        require(eng3.deferred_mmq_base() != nullptr, "Fix #5d: deferred MMQ materialized before cancel end_read");
        eng3.mock_now_ms += 5000;
        eng3.mock_vm.wired_bytes = (6000 + 5000) * MiB;
        eng3.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng3.end_read(/*allow_refill=*/false);
        require(eng3.deferred_mmq_base() == nullptr && eng3.test_aimd_known_os_wired_bytes() == 3200 * MiB,
                "Fix #5d: untracked prompt free in end_read(false) must not inflate known_os_wired_bytes");

        // Clean active end_read with no freed prompt and external_reserve == 0 raises known_os_wired_bytes monotonically.
        eng3.mock_now_ms += 5000;
        eng3.mock_vm.wired_bytes = (6000 + 3800) * MiB;
        eng3.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng3.end_read(/*allow_refill=*/true);
        require(eng3.test_aimd_known_os_wired_bytes() == 3800 * MiB && !eng3.test_aimd_was_unwired_idle() &&
                    eng3.test_aimd_idle_wired_min_bytes() == UINT64_MAX,
                "Fix #5d: clean active end_read() must raise known_os_wired_bytes monotonically");

        // (5e) Post-external-pressure shrink cooldown (30 s) + 2 short-prompt end_read() turns 15 s apart
        //      (>= kMetalGrowthSampleSpacingMs = 5 s): advances calm_streak 0 -> 1 -> 2, raises cap +512 MiB,
        //      and immediately grows the expert cache.
        MetalEndReadTestEngine eng4;
        eng4.mock_total_ram = 24 * GiB;
        eng4.mock_now_ms = 1100000;
        eng4.mock_host = 6000 * MiB;
        eng4.mock_non_cache_metal = 3000 * MiB;
        eng4.mock_vm = make_aimd_vm(3200 * MiB, 500 * MiB, 10000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 3000 * MiB);
        eng4.test_aimd_ensure_init();
        const size_t cap4 = eng4.test_aimd_start_cap_bytes() - 1024 * MiB;
        eng4.set_aimd_cap_for_test(cap4);
        eng4.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng4.populate_slab(0, {0, 1});
        eng4.set_stage_temp_env(0);
        eng4.mock_non_cache_metal = 6000 * MiB - eng4.cache_bytes();
        eng4.mock_vm = make_aimd_vm(5500 * MiB, 8000 * MiB, 6000 * MiB, 0,
                                    strata::poly::kMetalVmPressureNormal, 0, 6000 * MiB);
        // Simulate external pressure shrink at t=1100s; desktop calms and 30 s cooldown elapses at t=1130s.
        eng4.set_last_shrink_ms_for_test(1100000);
        eng4.mock_now_ms = 1130000; // exact cooldown boundary (30 s elapsed -> allow_grow=true)
        eng4.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng4.end_read(/*allow_refill=*/true);
        require(eng4.test_aimd_calm_streak() == 1 && eng4.test_aimd_cap_bytes() == cap4,
                "Fix #5e: post-cooldown short-prompt Turn 1 must advance calm_streak 0 -> 1");

        // Turn 2 arrives 15 s later (>= 5 s kMetalGrowthSampleSpacingMs): calm_streak 1 -> 2 -> +512 MiB + grow!
        eng4.mock_now_ms += 15000;
        eng4.set_prompt_shrink(/*active=*/true, /*shrunk_bytes=*/0);
        eng4.end_read(/*allow_refill=*/true);
        require(eng4.test_aimd_cap_bytes() == cap4 + 512 * MiB && eng4.test_aimd_calm_streak() == 0 &&
                    eng4.cached_experts() == 6,
                "Fix #5e: post-cooldown short-prompt Turn 2 (15 s later) must step cap +512 MiB and grow cache");

        // (5f) 4K main path (freed_prompt >= 64 MiB -> end_free_guard -> run_aimd_end_read_step ->
        //      metal_evaluate_aimd_end_read_reclaim_calc -> metal_resize_cache -> metal_refresh_vm_baseline):
        //      after external pressure shrink and 30 s cooldown, 2 consecutive 4K end_read() turns 15 s apart
        //      advance calm_streak 0 -> 1 -> 2, step cap +512 MiB, and trigger refill growth under active
        //      end_free_guard before refreshing VM baselines.
        {
            constexpr size_t kHeld = 2000 * MiB;
            constexpr size_t kPromptFreed = 256 * MiB;  // >= kMetalEndReadMinFreedBytes (64 MiB)
            MetalCoverBudgetTestEngine eng5;
            eng5.mock_total_ram = 24 * GiB;
            eng5.mock_now_ms = 1200000;
            eng5.mock_host = 6000 * MiB;
            eng5.mock_non_cache_metal = 3000 * MiB;
            eng5.mock_vm = make_aimd_vm(3200 * MiB, 500 * MiB, 10000 * MiB, 0,
                                        strata::poly::kMetalVmPressureNormal, 0, 3000 * MiB);
            eng5.test_aimd_ensure_init();
            require(eng5.test_aimd_known_os_wired_bytes() == 3200 * MiB,
                    "Fix #5f: boot init must seed known_os_wired_bytes=3200M");

            const size_t start_cap5 = eng5.test_aimd_start_cap_bytes();
            const size_t depressed5 = start_cap5 - 1024 * MiB;
            eng5.set_aimd_cap_for_test(depressed5);
            eng5.attach_mock_exp(kHeld);
            eng5.mock_non_cache_metal = depressed5 - kHeld;
            // Lagging VM counters after free_h_res(): unret.wired_bytes == kPromptFreed (256M),
            // so eff_wired == 5500M (< depressed5 -> unwired_idle), cp == 1000M:
            // old double-counted projected_wc >= 19.5 GiB (> 76% -> Hold), Fix 1A projected_wc <= 17.3 GiB (< 76% -> Calm).
            eng5.mock_vm = make_aimd_vm(5500 * MiB + kPromptFreed, 1000 * MiB, 6000 * MiB, 0,
                                        strata::poly::kMetalVmPressureNormal, 0, depressed5 + kPromptFreed);

            // Simulate external pressure shrink at t=1200s; desktop calms and 30 s cooldown elapses at t=1230s.
            eng5.set_last_shrink_ms_for_test(1200000);
            eng5.mock_now_ms = 1230000;
            eng5.attach_mock_prompt_h_res(kPromptFreed);
            eng5.set_prompt_active_for_test(true);
            eng5.set_aimd_idle_ai_pending_for_test(true);
            eng5.end_read(/*allow_refill=*/true);
            require(!eng5.has_h_res() && eng5.pending_freed_bytes() == 0,
                    "Fix #5f: Turn 1 must free h_res_buf_ and clear end_free_guard");
            require(!eng5.test_aimd_idle_ai_pending() && eng5.test_aimd_calm_streak() == 1 &&
                        eng5.test_aimd_cap_bytes() == depressed5 && eng5.resizes == 0 &&
                        eng5.cache_bytes() == kHeld && eng5.test_aimd_was_unwired_idle() &&
                        eng5.test_aimd_idle_wired_min_bytes() == UINT64_MAX,
                    "Fix #5f: Turn 1 (4K main path) must clear idle_ai_pending, guard idle_wired_min under pending free, and advance streak 0 -> 1");

            // Turn 2 arrives 15 s later: calm_streak 1 -> 2 -> cap +512 MiB -> main-path refill grows +256 MiB
            // (+512 MiB cap delta minus 256 MiB kMetalRefillCushionBytes) while end_free_guard is active, then
            // metal_refresh_vm_baseline() updates timestamps and unwired_idle baseline.
            size_t observed_pending = 0;
            eng5.on_resize = [&](size_t) { observed_pending = eng5.pending_freed_bytes(); };
            eng5.mock_now_ms += 15000;
            eng5.attach_mock_prompt_h_res(kPromptFreed);
            eng5.set_prompt_active_for_test(true);
            eng5.end_read(/*allow_refill=*/true);
            const size_t expected_cache = kHeld + (512 * MiB - strata::poly::kMetalRefillCushionBytes);
            require(!eng5.has_h_res() && eng5.pending_freed_bytes() == 0,
                    "Fix #5f: Turn 2 must free h_res_buf_ and restore pending_free to 0");
            require(eng5.test_aimd_cap_bytes() == depressed5 + 512 * MiB &&
                        eng5.test_aimd_calm_streak() == 0 && eng5.test_aimd_idle_ai_pending(),
                    "Fix #5f: Turn 2 (4K main path, +15 s) must advance calm_streak 1 -> 2 and step cap +512 MiB");
            require(eng5.resizes == 1 && observed_pending == kPromptFreed &&
                        eng5.last_resize_limit == expected_cache && eng5.cache_bytes() == expected_cache,
                    "Fix #5f: Turn 2 must trigger main-path refill growth under active end_free_guard");
            require(eng5.last_grow_ms() == eng5.mock_now_ms && eng5.last_mid_poll_ms() == eng5.mock_now_ms &&
                        eng5.test_aimd_was_unwired_idle() &&
                        eng5.test_aimd_idle_wired_min_bytes() == 5500 * MiB + kPromptFreed,
                    "Fix #5f: Turn 2 main-path growth must stamp timers and refresh VM unwired_idle baseline");
        }
    }

    std::printf("  [PASS] test_metal_aimd_24g_reentrant_and_refill_fixes\n");
}
#endif

}  // namespace

int main() {
    PrefillTestEngine eng;

    // 1. prefill_bias_active & --prefill-cache-bias-max 0 (unlimited)
    eng.set_opts(0.f, 256, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(64);
    require(!eng.test_pbias_active(64), "pbias off by default");

    eng.set_opts(1.0f, 256, 0.f, -1.f, false);
    require(eng.test_pbias_active(64), "pbias active for 64 <= 256");
    require(!eng.test_pbias_active(1), "pbias inactive for n=1");
    require(!eng.test_pbias_active(16), "pbias inactive for n=16");
#if defined(STRATA_GPU_METAL)
    require(eng.test_pbias_active(17), "Metal pbias active at n=17");
    require(eng.test_pbias_active(26), "Metal pbias active at n=26");
    require(eng.test_pbias_active(31), "Metal pbias active at n=31");
#else
    require(!eng.test_pbias_active(31), "non-Metal pbias inactive below kStageRows");
#endif
    require(eng.test_pbias_active(32), "pbias active at kStageRows=32");
    eng.set_prefill_request_tokens(256);
    require(eng.test_pbias_active(256), "pbias active at scope == max");
    eng.set_prefill_request_tokens(257);
    require(!eng.test_pbias_active(256), "pbias inactive at scope == max + 1");
    eng.set_opts(1.0f, 4096, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(4096);
    require(eng.test_pbias_active(256), "pbias active at scope == 4096 with max=4096");
    eng.set_prefill_request_tokens(4097);
    require(!eng.test_pbias_active(256), "pbias inactive at scope == 4097 with max=4096");
    eng.set_prefill_request_tokens(12000);
    require(!eng.test_pbias_active(26), "chunked long prompt (n=26) must deactivate pbias");
    require(!eng.test_pbias_active(32), "chunked long prompt (n=32) must deactivate pbias");
    require(!eng.test_pbias_active(64), "chunked long prompt (n=64) must deactivate pbias");
    eng.set_opts(1.0f, 256, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(300);
    require(!eng.test_pbias_active(64), "pbias inactive for 300 > 256");
    eng.set_opts(1.0f, 0, 0.f, -1.f, false);
    require(eng.test_pbias_active(64), "pbias_max == 0 must allow unlimited unread tokens");
    eng.set_all_cached(true);
    require(!eng.test_pbias_active(64), "pbias inactive when all_cached");
    eng.set_all_cached(false);
    eng.set_block_pass(true);
    require(!eng.test_pbias_active(64), "pbias inactive in block_pass");
    eng.set_block_pass(false);
    eng.set_in_step(true);
    require(!eng.test_pbias_active(64), "pbias inactive in_step");
    eng.set_in_step(false);

    // 2. route_prefill_cached keeps weights unbiased
    {
        const float scores[8] = {1.0f, 1.0f, 2.0f, 1.5f, 0.2f, 0.1f, 0.0f, -0.5f};
        int ids[4] = {};
        float w[4] = {};
        eng.test_route_pbias(scores, 4.0f, ids, w);
        require((ids[0] == 0 && ids[1] == 1) || (ids[0] == 1 && ids[1] == 0),
                "high pbias must pull VRAM experts 0,1 into top picks");
        float sum = 0.f;
        for (int k = 0; k < 4; ++k) sum += w[k];
        require(std::fabs(sum - 1.0f) < 1e-5f, "unbiased weights must sum to 1");
        // Expert 2 has higher raw score (2.0) than expert 0 (1.0), so its unbiased weight must be larger!
        float w0 = 0.f, w2 = 0.f;
        for (int k = 0; k < 4; ++k) {
            if (ids[k] == 0) w0 = w[k];
            if (ids[k] == 2) w2 = w[k];
        }
        require(w2 > w0, "weights must be computed from unbiased scores");
    }

    // 3. effective_prefill_skip_weight + prune_prefill_tail_cold (Top-2 protected, tail_renorm preserves sum)
    eng.set_opts(0.f, 256, 0.10f, -1.f, true);
    require(eng.test_eff_skip(false) == 0.f, "default -1 must not prune when pbias=false");
    require(std::fabs(eng.test_eff_skip(true) - 0.10f) < 1e-6f, "default -1 inherits skip_weight when pbias=true");
    eng.set_opts(0.f, 256, 0.10f, 0.f, true);
    require(eng.test_eff_skip(true) == 0.f, "prefill_skip_weight == 0 disables pruning even with pbias");
    eng.set_opts(0.f, 256, 0.f, 0.15f, true);
    require(std::fabs(eng.test_eff_skip(false) - 0.15f) < 1e-6f, "explicit prefill_skip_weight > 0 applies unconditionally");

    {
        // Token 0: ranks 0,1 are cold (id=2,3) -> Top-2 MUST be protected!
        // rank 2 is VRAM-hot (id=0, w=0.05) -> hot MUST NOT be pruned!
        // rank 3 is cold (id=4, w=0.05 < 0.15) -> MUST be pruned & renormalized!
        int32_t ids[4] = {2, 3, 0, 4};
        float w[4] = {0.50f, 0.40f, 0.05f, 0.05f};
        const int64_t dropped = eng.test_prune(1, ids, w, 0.15f);
        require(dropped == 1, "expected exactly 1 cold tail expert pruned");
        require(ids[0] == 2 && ids[1] == 3 && ids[2] == 0 && ids[3] == -1, "unexpected pruned ids");
        require(w[3] == 0.f, "pruned weight must be 0");
        const float renorm_sum = w[0] + w[1] + w[2];
        require(std::fabs(renorm_sum - 1.0f) < 1e-5f, "tail_renorm must restore weight sum to 1.0");
    }

#if defined(STRATA_GPU_METAL)
    // 4. STRATA_METAL_STAGE_SORT + STRATA_METAL_STAGERS parsing & bit-identical staging
    require(!PrefillTestEngine::test_parse_stage_sort(nullptr), "null stage_sort defaults false");
    require(!PrefillTestEngine::test_parse_stage_sort("0"), "0 stage_sort false");
    require(PrefillTestEngine::test_parse_stage_sort("1"), "1 stage_sort true");
    require(PrefillTestEngine::test_parse_stage_sort("on"), "on stage_sort true");
    bool bad = false;
    try { (void) PrefillTestEngine::test_parse_stage_sort("2"); } catch (const std::runtime_error&) { bad = true; }
    require(bad, "invalid stage_sort must throw");

    require(PrefillTestEngine::test_parse_stagers(nullptr) == 4, "null stagers defaults 4");
    require(PrefillTestEngine::test_parse_stagers("1") == 1, "stagers=1");
    require(PrefillTestEngine::test_parse_stagers("16") == 16, "stagers=16");
    for (const char* bad_s : {"0", "17", "abc", "-1"}) {
        bool threw = false;
        try { (void) PrefillTestEngine::test_parse_stagers(bad_s); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "invalid stagers must throw");
    }
    eng.test_stage_copy_parity();
    {
        PrefillTestEngine fused_eng;
        fused_eng.test_stage_copy_fused_and_coalesced();
    }

#if defined(STRATA_HAS_METAL_SME)
    // 5. Cold-only STRATA_METAL_SME_LONG=1 on top of upstream STRATA_POLY_SME_PREFILL
    {
        const auto def = PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, nullptr);
        require(!def.enabled, "SME must stay opt-in (off by default)");
        const auto lng = PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "1");
        require(lng.enabled && lng.auto_mode && lng.long_prefill, "SME_LONG=1 enables cold-only auto_mode on FEAT_SME");
        require(eng.test_sme_eligible(lng, 64, false, true), "SME_LONG=1 eligible on long ahead=true prefill (n >= 64)");
        require(!eng.test_sme_eligible(lng, 32, false, true), "SME_LONG=1 not eligible for n < 64");
        const auto no_hw = PrefillTestEngine::test_parse_sme(nullptr, false, nullptr, nullptr, nullptr, "1");
        require(!no_hw.enabled, "SME_LONG=1 stays off without FEAT_SME");
        const auto kill = PrefillTestEngine::test_parse_sme("0", true, nullptr, nullptr, nullptr, "1");
        require(!kill.enabled, "STRATA_POLY_SME_PREFILL=0 overrides SME_LONG=1");
        bool bad_lng = false;
        try { (void) PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "2"); }
        catch (const std::runtime_error&) { bad_lng = true; }
        require(bad_lng, "invalid STRATA_METAL_SME_LONG must throw");
        require(eng.test_select_sme_cold_only() > 0, "cold-only SME_LONG should select cold experts");
    }
#endif
#endif

    test_metal_stage_ring_plan_and_lifecycle();

    // 6. Bias starting at rank zero suppresses stage-ahead and speculative cross-layer prefetch.
    //    Check out-of-range layers and host_pages_dropped_ as well.
    {
        PrefillTestEngine pf_eng;
        pf_eng.set_stage_ahead(256);
        pf_eng.set_opts(1.0f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_prefetch(true);

        pf_eng.set_prefill_request_tokens(384);
        pf_eng.set_shared_ahead(false);
        require(pf_eng.test_pbias_active(384), "384-tok scope <= 2048 must activate pbias");
        require(!pf_eng.test_moe_rows_ahead(384), "pbias-active single-pack read must not stage ahead");
        require(!pf_eng.test_read_cross_layer_prefetch(384),
                "pbias-active read must skip speculative cross-layer prefetch");

        pf_eng.set_prefill_request_tokens(1024);
        pf_eng.set_shared_ahead(true);
        require(pf_eng.test_pbias_active(512), "512-tok pack within 1024 scope <= 2048 must activate pbias");
        require(!pf_eng.test_moe_rows_ahead(512),
                "pbias-active multi-pack read must not force ahead via shared_ahead_");
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "pbias-active multi-pack read must skip speculative cross-layer prefetch");

        pf_eng.set_prefill_request_tokens(4096);
        pf_eng.set_shared_ahead(true);
        require(!pf_eng.test_pbias_active(512), "scope 4096 > 2048 must deactivate pbias");
        require(pf_eng.test_moe_rows_ahead(512), "long cold read (> max) must enable ahead + shared_ahead_ reuse");
        require(pf_eng.test_read_cross_layer_prefetch(4096),
                "long cold read (> max) with --prefill-prefetch must enable cross-layer prefetch");

        pf_eng.set_opts(0.f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_request_tokens(1024);
        require(pf_eng.test_moe_rows_ahead(512), "unbiased multi-pack read must enable ahead");
        require(pf_eng.test_read_cross_layer_prefetch(1024),
                "unbiased read with --prefill-prefetch must enable cross-layer prefetch");
        pf_eng.set_host_pages_dropped(true);
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "host_pages_dropped_ must disable cross-layer prefetch");
        pf_eng.set_host_pages_dropped(false);
        pf_eng.set_prefill_prefetch(false);
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "--prefill-prefetch off must disable cross-layer prefetch");

        // Bounds & guard checks for prefetch_layer_cold_experts().
        pf_eng.set_prefill_prefetch(true);
        pf_eng.call_prefetch_layer(-1);
        pf_eng.call_prefetch_layer(0);
        pf_eng.call_prefetch_layer(1);
        pf_eng.call_prefetch_layer(999);
        pf_eng.set_host_pages_dropped(true);
        pf_eng.call_prefetch_layer(0);
        pf_eng.set_host_pages_dropped(false);

        // When --cache-bias-from-rank > 0 (e.g. Qwen4 Top-2 unbiased), pbias stays active on warm turns
        // while still keeping moe_rows_ahead() and read_cross_layer_prefetch() enabled.
        pf_eng.set_opts(1.0f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_prefetch(true);
        pf_eng.set_cache_bias_from_rank(2);
        pf_eng.set_prefill_request_tokens(384);
        pf_eng.set_shared_ahead(false);
        require(pf_eng.test_pbias_active(384), "cache_bias_from_rank=2 must still activate pbias");
        require(pf_eng.test_moe_rows_ahead(384),
                "cache_bias_from_rank=2 must NOT disable moe_rows_ahead() on warm turns");
        require(pf_eng.test_read_cross_layer_prefetch(384),
                "cache_bias_from_rank=2 must NOT disable read_cross_layer_prefetch() on warm turns");
        pf_eng.set_prefill_request_tokens(1024);
        pf_eng.set_shared_ahead(true);
        require(pf_eng.test_pbias_active(512), "cache_bias_from_rank=2 multi-pack must activate pbias");
        require(pf_eng.test_moe_rows_ahead(512),
                "cache_bias_from_rank=2 multi-pack must keep moe_rows_ahead() enabled");
        require(pf_eng.test_read_cross_layer_prefetch(1024),
                "cache_bias_from_rank=2 multi-pack must keep read_cross_layer_prefetch() enabled");
    }

    // 7. PrefillTestEngine::test_adaptive_swap_trade_cap() opt-in host-RAM swap throttling curve
    {
        constexpr uint64_t MiB = uint64_t(1) << 20;
        require(!strata::poly::Options{}.swap_adaptive, "Options::swap_adaptive must default to false");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(0, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap=0 must return 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(-4, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap<0 must return 0");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 0) == 8, "nullopt cap with base=64");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(4, std::nullopt, 1024 * MiB, 0) == 4, "nullopt respects smaller base");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 5) == 3, "nullopt subtracts in_flight");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 8) == 0, "nullopt saturated at 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 12) == 0, "nullopt clamps over-cap");

        const uint64_t f1024 = 1024 * MiB;
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, uint64_t(0), f1024, 0) == 0, "avail=0 < floor -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 512 * MiB, f1024, 0) == 0, "avail=512 MiB < floor -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB - 1, f1024, 0) == 0, "avail=floor-1 -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB, f1024, 0) == 2, "avail==floor -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB - 1, f1024, 0) == 2, "avail==soft_mid-1 -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(1, 1500 * MiB, f1024, 0) == 1, "mid respects base_cap=1");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 1) == 1, "mid subtracts in_flight=1");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 2) == 0, "mid saturates at in_flight=2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 10) == 0, "mid clamps in_flight>cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB, f1024, 0) == 6, "avail==soft_mid -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB - 1, f1024, 0) == 6, "avail==soft_hi-1 -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(4, 2048 * MiB, f1024, 0) == 4, "hi respects base_cap=4");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 2) == 4, "hi subtracts in_flight=2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 6) == 0, "hi saturates at in_flight=6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, f1024, 0) == 64, "avail==soft_hi -> base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 0) == 64, "avail=8 GiB -> base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 10) == 54, "plentiful subtracts in_flight");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 64) == 0, "plentiful saturates at base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, -3) == 64, "negative in_flight treated as 0");

        const uint64_t f2560 = 2560 * MiB;
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB - 1, f2560, 0) == 0, "scaled floor-1 -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, f2560, 0) == 2, "scaled floor -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 3840 * MiB - 1, f2560, 0) == 2, "scaled soft_mid-1 -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 3840 * MiB, f2560, 0) == 6, "scaled soft_mid -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 5120 * MiB - 1, f2560, 0) == 6, "scaled soft_hi-1 -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 5120 * MiB, f2560, 0) == 64, "scaled soft_hi -> base_cap");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB - 1, 0, 0) == 0, "min_free=0 enforces 1024 MiB floor");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB, 0, 0) == 6, "min_free=0 enforces 1792 MiB soft_mid");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, 0, 0) == 64, "min_free=0 enforces 2560 MiB soft_hi");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, UINT64_MAX - 1, UINT64_MAX, 0) == 0, "huge floor saturates cleanly");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, UINT64_MAX, UINT64_MAX, 0) == 64, "huge avail==UINT64_MAX");
    }

    // 8. Universal memory-proportional Metal read_rows cap and cyclic-scan uncached cold-expert staging
    {
        constexpr size_t MiB = size_t(1) << 20;
        constexpr uint64_t GiB = uint64_t(1) << 30;
        constexpr size_t kLegacyRead = size_t(2048) << 20;

        // 8a. compute_metal_read_bytes_cap: auto proportional scaling (default RAM/64; wide-read RAM/32) + floor/ceiling clamp + explicit overrides
        for (const char* auto_v : {static_cast<const char*>(nullptr), "", "auto", "AUTO", "Auto"}) {
            // Default (allow_wide_read = false): standard Metal tiers keep total_ram / 64
            require(Engine::compute_metal_read_bytes_cap(auto_v, 0) == kLegacyRead,
                    "auto with unknown total RAM keeps legacy 2048 MiB (allow_wide_read=false)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 2 * GiB) == 64 * MiB,
                    "auto clamps tiny RAM to 64 MiB floor (allow_wide_read=false)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 8 * GiB) == 128 * MiB,
                    "auto on 8 GiB allow_wide_read=false -> 128 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 16 * GiB) == 256 * MiB,
                    "auto on 16 GiB allow_wide_read=false -> 256 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 24 * GiB) == 384 * MiB,
                    "auto on 24 GiB allow_wide_read=false -> 384 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 32 * GiB) == 512 * MiB,
                    "auto on 32 GiB allow_wide_read=false -> 512 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 64 * GiB) == 1024 * MiB,
                    "auto on 64 GiB allow_wide_read=false -> 1024 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 128 * GiB) == kLegacyRead,
                    "auto on 128 GiB allow_wide_read=false -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 256 * GiB) == kLegacyRead,
                    "auto on 256 GiB allow_wide_read=false clamps to 2048 MiB");

            // Wide-read (allow_wide_read = true, Apple10 high-RAM >= 64 GiB under autotune): widens auto cap to total_ram / 32
            require(Engine::compute_metal_read_bytes_cap(auto_v, 0, kLegacyRead, true) == kLegacyRead,
                    "auto with unknown total RAM keeps legacy 2048 MiB (allow_wide_read=true)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 2 * GiB, kLegacyRead, true) == 64 * MiB,
                    "auto clamps tiny RAM to 64 MiB floor (allow_wide_read=true)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 8 * GiB, kLegacyRead, true) == 256 * MiB,
                    "auto on 8 GiB allow_wide_read=true -> 256 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 16 * GiB, kLegacyRead, true) == 512 * MiB,
                    "auto on 16 GiB allow_wide_read=true -> 512 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 24 * GiB, kLegacyRead, true) == 768 * MiB,
                    "auto on 24 GiB allow_wide_read=true -> 768 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 32 * GiB, kLegacyRead, true) == 1024 * MiB,
                    "auto on 32 GiB allow_wide_read=true -> 1024 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 64 * GiB, kLegacyRead, true) == kLegacyRead,
                    "auto on 64 GiB allow_wide_read=true -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 128 * GiB, kLegacyRead, true) == kLegacyRead,
                    "auto on 128 GiB allow_wide_read=true -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 256 * GiB, kLegacyRead, true) == kLegacyRead,
                    "auto on 256 GiB allow_wide_read=true clamps to 2048 MiB");
        }
        for (bool allow_wide : {false, true}) {
            require(Engine::compute_metal_read_bytes_cap("0", 16 * GiB, kLegacyRead, allow_wide) == kLegacyRead,
                    "STRATA_METAL_MAX_READ_MIB=0 rolls back to full 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap("64", 16 * GiB, kLegacyRead, allow_wide) == 64 * MiB,
                    "explicit 64 MiB cap");
            require(Engine::compute_metal_read_bytes_cap("128", 64 * GiB, kLegacyRead, allow_wide) == 128 * MiB,
                    "explicit 128 MiB cap");
            require(Engine::compute_metal_read_bytes_cap("256", 16 * GiB, kLegacyRead, allow_wide) == 256 * MiB,
                    "explicit 256 MiB cap rolls back 16 GiB to 8K");
            require(Engine::compute_metal_read_bytes_cap("512", 16 * GiB, kLegacyRead, allow_wide) == 512 * MiB,
                    "explicit 512 MiB cap");
            require(Engine::compute_metal_read_bytes_cap("1024", 16 * GiB, kLegacyRead, allow_wide) == 1024 * MiB,
                    "explicit 1024 MiB cap enables 32K FP32 Layer-Outer on 16 GiB");
            require(Engine::compute_metal_read_bytes_cap("2048", 16 * GiB, kLegacyRead, allow_wide) == 2048 * MiB,
                    "explicit 2048 MiB cap");
            for (const char* bad_cap :
                 {"32", "4096", "-1", "abc", "256m", " 128", "+128", "00", "99999999999999999999999"}) {
                bool threw = false;
                try {
                    (void) Engine::compute_metal_read_bytes_cap(bad_cap, 16 * GiB, kLegacyRead, allow_wide);
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                require(threw, "invalid STRATA_METAL_MAX_READ_MIB must throw std::runtime_error");
            }
        }

        // 8b. compute_read_rows invariants
        const int r_q4_256 = Engine::compute_read_rows(256, 65536, 32768, 256 * MiB);
        require(r_q4_256 == 8192 && r_q4_256 > 256, "4-stream 32 KiB/tok rows=256 under 256 MiB -> 8192 (co_reads ok)");
        require(Engine::compute_read_rows(1024, 65536, 32768, 256 * MiB) == 8192,
                "4-stream 32 KiB/tok rows=1024 under 256 MiB -> 8192");
        require(Engine::compute_read_rows(512, 262144, 32768, 512 * MiB) == 16384,
                "4-stream 32 KiB/tok rows=512 under 512 MiB (16 GiB auto) -> 16384 (2x 8K Layer-Outer)");
        require(Engine::compute_read_rows(512, 262144, 32768, 1024 * MiB) == 32768,
                "4-stream 32 KiB/tok rows=512 under 1024 MiB (opt-in 32K) -> 32768 (4x 8K Layer-Outer)");
        // Single-buffer invariant: when read_rows_ == rows_ (e.g. STRATA_METAL_MAX_READ_MIB=64 with rows=2048),
        // shared_scratch() allocates only one r_ buffer and Engine::read() routes n_marks >= 1 through eval().
        require(Engine::compute_read_rows(2048, 65536, 32768, 64 * MiB) == 2048,
                "STRATA_METAL_MAX_READ_MIB=64 with rows=2048 r_bytes=32768 max_context=65536 -> read_rows == 2048 == rows");
        require(Engine::compute_read_rows(4096, 65536, 32768, 64 * MiB) == 4096,
                "rows=4096 under 64 MiB cap clamps safely to >= rows");
        require(Engine::compute_read_rows(16, 65536, 32768, 256 * MiB) == 16,
                "rows < kStageRows returns rows");
        require(Engine::compute_read_rows(256, 512, 32768, 256 * MiB) == 512,
                "max_context=512 bounds read_rows");
        require(Engine::compute_read_rows(256, 65536, 8192, 256 * MiB) == 32768,
                "1-stream 8 KiB/tok rows=256 under 256 MiB -> 32768");
        require(Engine::compute_read_rows(1024, 65536, 32768, kLegacyRead) == 65536,
                "256 GiB host (2048 MiB cap) preserves 65536 read_rows");
        require(Engine::compute_read_rows(0, 65536, 32768, 256 * MiB) == 1,
                "rows <= 0 returns 1");
        require(Engine::compute_read_rows(256, 0, 32768, 256 * MiB) == 256,
                "max_context <= 0 returns rows");
        require(Engine::compute_read_rows(256, 65536, 0, 256 * MiB) == 256,
                "r_bytes == 0 returns rows");

        // 8c. parse_stage_uncached_env
        require(Engine::parse_stage_uncached_env(nullptr) == -1, "null -> auto (-1)");
        require(Engine::parse_stage_uncached_env("") == -1, "empty -> auto (-1)");
        require(Engine::parse_stage_uncached_env("auto") == -1, "auto -> -1");
        require(Engine::parse_stage_uncached_env("AUTO") == -1, "AUTO -> -1");
        require(Engine::parse_stage_uncached_env("0") == 0, "0 -> 0");
        require(Engine::parse_stage_uncached_env("false") == 0, "false -> 0");
        require(Engine::parse_stage_uncached_env("FALSE") == 0, "FALSE -> 0");
        require(Engine::parse_stage_uncached_env("off") == 0, "off -> 0");
        require(Engine::parse_stage_uncached_env("OFF") == 0, "OFF -> 0");
        require(Engine::parse_stage_uncached_env("1") == 1, "1 -> 1");
        require(Engine::parse_stage_uncached_env("true") == 1, "true -> 1");
        require(Engine::parse_stage_uncached_env("TRUE") == 1, "TRUE -> 1");
        require(Engine::parse_stage_uncached_env("on") == 1, "on -> 1");
        require(Engine::parse_stage_uncached_env("ON") == 1, "ON -> 1");
        for (const char* bad_su : {"2", "-1", "yes", "no", " 1", "auto1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_stage_uncached_env(bad_su);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "invalid STRATA_POLY_STAGE_UNCACHED must throw std::runtime_error");
        }

        // 8d. compute_stage_uncached
        constexpr size_t kHeadroom = size_t(4) << 30;
        constexpr size_t kOutside14G = size_t(14) << 30;
        constexpr size_t kAvail8G = size_t(8) << 30;
        constexpr size_t kAvail32G = size_t(32) << 30;

        // No OS uncached support -> always false even when forced on
        require(!Engine::compute_stage_uncached(1, /*has_nocache=*/false, true, false, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "!has_nocache must return false even when forced 1");
        // Explicit disable (0) -> always false
        require(!Engine::compute_stage_uncached(0, true, true, false, false, true, kOutside14G, kAvail8G, kHeadroom),
                "mode=0 must disable uncached staging");
        // Explicit force (1) -> true iff !all_cached && outside_bytes > 0 (works on non-Metal too)
        require(Engine::compute_stage_uncached(1, true, /*is_unified_metal=*/false, false, false, false, kOutside14G,
                                               kAvail32G, kHeadroom),
                "mode=1 enables uncached staging whenever !all_cached && outside_bytes > 0");
        require(!Engine::compute_stage_uncached(1, true, true, /*all_cached=*/true, false, false, kOutside14G,
                                                kAvail8G, kHeadroom),
                "mode=1 returns false when all_cached");
        require(!Engine::compute_stage_uncached(1, true, true, false, false, false, /*outside_bytes=*/0, kAvail8G,
                                                kHeadroom),
                "mode=1 returns false when outside_bytes == 0");
        // Auto (-1) invariants
        require(!Engine::compute_stage_uncached(-1, true, /*is_unified_metal=*/false, false, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false on non-Metal");
        require(!Engine::compute_stage_uncached(-1, true, true, /*all_cached=*/true, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false when all_cached");
        require(!Engine::compute_stage_uncached(-1, true, true, false, /*lock_experts=*/true, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false when lock_experts");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, true, /*outside_bytes=*/0, kAvail8G,
                                                kHeadroom),
                "auto returns false when outside_bytes == 0");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                                kAvail32G, kHeadroom),
                "auto returns false when !has_ram_pool and outside + headroom <= ram_avail");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                                /*ram_avail=*/0, kHeadroom),
                "auto returns false when !has_ram_pool and ram_avail == 0");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/true, kOutside14G,
                                               kAvail32G, kHeadroom),
                "auto returns true on Metal UMA when !all_cached and bounded RAM pool active");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                               kAvail8G, kHeadroom),
                "auto returns true on Metal UMA when !all_cached and outside + headroom > ram_avail");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, SIZE_MAX,
                                               kAvail32G, kHeadroom),
                "auto handles outside_bytes == SIZE_MAX without overflow");

        // 8e. read_cross_layer_prefetch gated by stage_uncached_
        PrefillTestEngine su_eng;
        su_eng.set_opts(0.f, 2048, 0.f, -1.f, false);
        su_eng.set_prefill_prefetch(true);
        su_eng.set_host_pages_dropped(false);
        su_eng.set_stage_uncached(false);
        require(su_eng.test_read_cross_layer_prefetch(4096),
                "read_cross_layer_prefetch must be true when stage_uncached_ is false");
        su_eng.set_stage_uncached(true);
        require(!su_eng.test_read_cross_layer_prefetch(4096),
                "read_cross_layer_prefetch must be false when stage_uncached_ is true");
        su_eng.call_prefetch_layer(0);

        // 8f. stage_expert_uncached respects stage_uncached_ and kept_
        su_eng.set_kept({0, 1, 0, 0, 0, 0, 0, 0});
        su_eng.set_stage_uncached(false);
        require(!su_eng.test_stage_expert_uncached(0, 0), "stage_uncached=false -> never uncached");
        require(!su_eng.test_stage_expert_uncached(0, 1), "stage_uncached=false -> kept never uncached");
        su_eng.set_stage_uncached(true);
        require(su_eng.test_stage_expert_uncached(0, 0), "stage_uncached=true -> unkept expert uses uncached I/O");
        require(!su_eng.test_stage_expert_uncached(0, 1), "stage_uncached=true -> kept expert stays cached/mapped");

#if defined(STRATA_GPU_METAL)
        // 8g. fit_metal_stage() small-RAM ring sizing prevents n_round=3 cliff when 256K KV shrinks VRAM experts
        {
            MetalCoverBudgetTestEngine eng;
            const size_t iq3_step = 802816;
            const size_t iq3_down = 401408;
            const size_t min_stage = 128 * MiB;
            const size_t cap_fit = 512 * MiB;

            // 16 GiB balanced + ring ON + startup 86/256 cached (cold=170): sizes for n_expert=256 so 256K cold=241..256 stays n_round<=2.
            const size_t got_16g_ring =
                eng.run_fit_metal_stage_case(16 * GiB, 256, 86, iq3_step, iq3_down, true, min_stage, cap_fit);
            const size_t want_256_ring =
                Engine::metal_stage_fit_bytes(iq3_step, iq3_down, 256, true, min_stage, cap_fit);
            require(got_16g_ring == want_256_ring,
                    "16 GiB balanced ring fit_metal_stage() must size for n_expert=256");
            const int h_16g =
                Engine::metal_ring_half_for_layer(Engine::metal_ring_half_bytes(got_16g_ring), iq3_step, iq3_down);
            require(2 * h_16g >= 256 && (241 + h_16g - 1) / h_16g <= 2,
                    "16 GiB fit_metal_stage() must keep n_round<=2 even after 256K KV shrinks experts to cold=241..256");

            // 16 GiB with tight metal_stage_fit_cap_ respects safety cap.
            const size_t tight_cap = 220 * MiB;
            const size_t got_16g_cap =
                eng.run_fit_metal_stage_case(16 * GiB, 256, 86, iq3_step, iq3_down, true, min_stage, tight_cap);
            require(got_16g_cap == tight_cap, "16 GiB fit_metal_stage() must obey metal_stage_fit_cap_");

            // 16 GiB with ring OFF preserves cold + 24 headroom (194).
            const size_t got_16g_noring =
                eng.run_fit_metal_stage_case(16 * GiB, 256, 86, iq3_step, iq3_down, false, min_stage, cap_fit);
            const size_t want_194_noring =
                Engine::metal_stage_fit_bytes(iq3_step, iq3_down, 194, false, min_stage, cap_fit);
            require(got_16g_noring == want_194_noring,
                    "16 GiB non-ring fit_metal_stage() must preserve cold+24 headroom");

            // 64 GiB (metal_small_ram_cap == SIZE_MAX) preserves startup cold=170 sizing.
            const size_t got_64g_ring =
                eng.run_fit_metal_stage_case(64 * GiB, 256, 86, iq3_step, iq3_down, true, min_stage, cap_fit);
            const size_t want_170_ring =
                Engine::metal_stage_fit_bytes(iq3_step, iq3_down, 170, true, min_stage, cap_fit);
            require(got_64g_ring == want_170_ring,
                    "64 GiB fit_metal_stage() must preserve exact cold sizing");
        }
#endif
    }

    test_metal_cover_budget_shrink();
    test_metal_prepare_prompt_kv();
    test_metal_end_read_reclaim();
    test_metal_aimd_uma_engine();

    // 9. Engine::parse_metal_basinkv_qsa_prefill_env (default OFF / opt-in on Metal)
    {
        for (const char* off_v :
             {static_cast<const char*>(nullptr), "", "0", "off", "OFF", "false", "False", "FALSE", "no", "NO", "auto",
              "Auto", "AUTO"}) {
            require(!Engine::parse_metal_basinkv_qsa_prefill_env(off_v),
                    "STRATA_METAL_BASINKV_QSA_PREFILL unset/empty/0/off/false/no/auto must return false");
        }
        for (const char* on_v : {"1", "on", "ON", "true", "TRUE", "yes", "YES"}) {
            require(Engine::parse_metal_basinkv_qsa_prefill_env(on_v),
                    "STRATA_METAL_BASINKV_QSA_PREFILL 1/on/true/yes must return true");
        }
        for (const char* bad_v : {"2", "maybe", "-1", " 1", "auto1", "on1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_metal_basinkv_qsa_prefill_env(bad_v);
            } catch (const std::runtime_error& ex) {
                threw = std::strstr(ex.what(), "STRATA_METAL_BASINKV_QSA_PREFILL") != nullptr;
            }
            require(threw, "invalid STRATA_METAL_BASINKV_QSA_PREFILL must throw std::runtime_error");
        }
    }

    // 10. Metal moe_rows_agg wider rr_cap headroom policy & Apple10 long-prompt defaults
    {
        constexpr uint64_t GiB = uint64_t(1) << 30;
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t kRow32K = 32768;

        // 9a. compute_metal_agg_rr_cap
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 4096,
                "16 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 24 * GiB, 18 * GiB, true, kRow32K) == 4096,
                "24 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 32 * GiB - 1, 24 * GiB, true, kRow32K) == 4096,
                "<32 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 48 * GiB, false, kRow32K) == 4096,
                "!all_cached stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 32 * GiB, 20 * GiB, true, kRow32K) == 16384,
                "32 GiB all-cached Mac widens rr_cap to 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 32768,
                "64 GiB all-cached Mac widens rr_cap to 32768");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 128 * GiB, 80 * GiB, true, kRow32K) == 32768,
                "128 GiB all-cached Mac caps rr_cap at 32768");
        // Headroom throttling with 4 GiB reserve (at 32 KiB/row: 32768 rows = 1 GiB, 16384 = 512 MiB, 8192 = 256 MiB)
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 5 * GiB, true, kRow32K) == 32768,
                "exact 4 GiB reserve + 1 GiB need allows 32768");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 5 * GiB - 1, true, kRow32K) == 16384,
                "just below 5 GiB steps down cleanly from 32768 to 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 512 * MiB, true, kRow32K) == 16384,
                "4 GiB + 512 MiB allows 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 512 * MiB - 1, true, kRow32K) == 8192,
                "below 4 GiB + 512 MiB steps down to 8192");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 256 * MiB - 1, true, kRow32K) == 4096,
                "below 4 GiB + 256 MiB steps down to base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB, true, kRow32K) == 4096,
                "avail == 4 GiB reserve stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 0, true, kRow32K) == 4096,
                "avail == 0 stays at base_rr_cap");
        // Clamp to win_rows * n_used and safe handling of zero/negative/overflow inputs
        require(Engine::compute_metal_agg_rr_cap(4096, 1024, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 8192,
                "win_rows * n_used < target clamps to 8192");
        require(Engine::compute_metal_agg_rr_cap(4096, 256, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "win_rows * n_used <= base_rr_cap returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(0, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 1,
                "base_rr_cap == 0 clamps to 1");
        require(Engine::compute_metal_agg_rr_cap(-8, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 1,
                "negative base_rr_cap clamps to 1");
        require(Engine::compute_metal_agg_rr_cap(4096, 0, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "win_rows == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, -1, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "negative win_rows returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 0, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "n_used == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 64 * GiB, 40 * GiB, true, 0) == 4096,
                "bytes_per_row == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 40 * GiB, true, SIZE_MAX) == 4096,
                "huge bytes_per_row avoids overflow and returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, INT_MAX, INT_MAX, 64 * GiB, 40 * GiB, true, kRow32K) == 32768,
                "huge win_rows * n_used avoids overflow and clamps to 32768");

        // 9b. compute_metal_moe_i8_rr_cap
        constexpr size_t kDq64M = size_t(64) << 20;
        {
            const int q4_cap = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 2048, 512, 1024);
            require(q4_cap > 4096 && q4_cap < 16384, "2048/512 INT8 cap reserves >= half dq_store plus scales");
            require(size_t(q4_cap) * 2048u + size_t(q4_cap) * 4u + 1024u * 2048u + 1024u * 4u <= kDq64M,
                    "2048/512 INT8 cap fits gu x_i8 + w_gu_one in dq_store");

            // n_ff_exp > n_embd (2048 / 4096 / 8192): down activation row (4096 + k256 scales) bounds cap
            const int wide_ff = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 2048, 4096, 8192);
            require(wide_ff > 4096 && wide_ff <= 8192, "n_ff_exp > n_embd must cap by n_ff_exp, not n_embd");
            const size_t down_x_need = size_t(wide_ff) * 4096u + size_t(wide_ff) * (4096u / 256u) * 4u + 512u;
            const size_t down_w_need = 2048u * 4096u + 2048u * (4096u / 256u) * 4u + 512u;
            require(down_x_need + down_w_need <= kDq64M, "n_ff_exp > n_embd INT8 cap fits down in dq_store");

            // w_one > dq_max / 2 (4096 / 4096 / 8192 -> w_gu_raw = 32 MiB + scales > 32 MiB)
            const int big_w = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 4096, 4096, 8192);
            require(big_w > 4096 && big_w < 8192, "w_one > dq_max/2 must reserve full w_one before sizing x_i8");
            const size_t gu_x_need = size_t(big_w) * 4096u + size_t(big_w) * 4u + 512u;
            const size_t gu_w_need = 8192u * 4096u + 8192u * 4u + 512u;
            require(gu_x_need + gu_w_need <= kDq64M, "w_one > dq_max/2 INT8 cap fits gu x_i8 + 1 expert in dq_store");

            // Expert weight alone exceeds dq_max -> fallback to base_rr_cap
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 4096, 8192, 16384) == 4096,
                    "oversized expert falls back to base_rr_cap");
            // Small wide_rr_cap clamp & invalid inputs
            require(Engine::compute_metal_moe_i8_rr_cap(8192, 4096, kDq64M, 2048, 512, 1024) == 8192,
                    "INT8 cap never exceeds wide_rr_cap");
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, 0, 2048, 512, 1024) == 4096,
                    "dq_max == 0 returns base_rr_cap");
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 0, 512, 1024) == 4096,
                    "n_embd == 0 returns base_rr_cap");
        }

        // 9c. prefer_metal_agg_over_mpp
        require(!Engine::prefer_metal_agg_over_mpp(0, 64 * GiB, true, false, true), "all=0 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(4096, 64 * GiB, true, false, true), "all=4096 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8191, 64 * GiB, true, false, true), "all=8191 -> false");
        require(Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, false, true), "all=8192 64 GiB Apple10 -> true");
        require(Engine::prefer_metal_agg_over_mpp(32768, 32 * GiB, true, false, true), "all=32768 32 GiB Apple10 -> true");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 24 * GiB, true, false, true), "24 GiB Apple10 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 32 * GiB - 1, true, false, true), "<32 GiB Apple10 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, false, false, true), "non-Apple10 (M4) -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, true, true), "explicit STRATA_METAL_MOE_MPP -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, false, false), "autotune=0 disables auto agg switch");

        // 9c-2. prefer_metal_agg_over_mpp_layers
        for (bool any_a10 : {false, true}) {
            for (bool any_planar_n16 : {false, true}) {
                require(!Engine::prefer_metal_agg_over_mpp_layers(false, any_a10, any_planar_n16),
                        "want_agg_long=false -> false in all cases");
            }
        }
        require(!Engine::prefer_metal_agg_over_mpp_layers(true, true),
                "any A10 MoE layer -> false");
        require(Engine::prefer_metal_agg_over_mpp_layers(true, false),
                "no A10 MoE layer -> true");
        // Unconditional agg ban when any MoE layer holds Tile*K_N16 weights.
        for (bool want_agg : {false, true}) {
            for (bool any_a10 : {false, true}) {
                require(!Engine::prefer_metal_agg_over_mpp_layers(
                            want_agg, any_a10, /*any_planar_moe_n16=*/true),
                        "any_planar_moe_n16=true must disable Metal agg unconditionally");
            }
        }

        // 9d. effective_metal_agg_window
        require(Engine::effective_metal_agg_window(8192, true, true, 64 * GiB, true, true) == 8192,
                "explicit env 8192 wins on 64 GiB Apple10");
        require(Engine::effective_metal_agg_window(4096, true, true, 32 * GiB, true, true) == 4096,
                "explicit env 4096 wins on 32 GiB Apple10");
        require(Engine::effective_metal_agg_window(16384, true, false, 16 * GiB, false, false) == 16384,
                "explicit env 16384 wins even when autotune=0");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, true) == 32768,
                "64 GiB Apple10 all_cached -> 32768");
        require(Engine::effective_metal_agg_window(8192, false, true, 128 * GiB, true, true) == 32768,
                "128 GiB Apple10 all_cached -> 32768");
        require(Engine::effective_metal_agg_window(8192, false, true, 32 * GiB, true, true) == 16384,
                "32 GiB Apple10 all_cached -> 16384");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB - 1, true, true) == 16384,
                "64 GiB - 1 Apple10 all_cached -> 16384");
        require(Engine::effective_metal_agg_window(8192, false, true, 24 * GiB, true, true) == 8192,
                "24 GiB Apple10 stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 16 * GiB, true, true) == 8192,
                "16 GiB Apple10 stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, false, 64 * GiB, true, true) == 8192,
                "!all_cached stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, false, true) == 8192,
                "non-Apple10 (M4) stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, false) == 8192,
                "autotune=0 disables auto window upgrade");
        require(Engine::effective_metal_agg_window(8192, false, false, 24 * GiB, false, true, 12288) == 12288,
                "tier_agg_window=12288 activates on 24 GiB when !all_cached");
        require(Engine::effective_metal_agg_window(8192, false, true, 24 * GiB, false, true, 12288) == 12288,
                "tier_agg_window=12288 activates on 24 GiB when all_cached");
        require(Engine::effective_metal_agg_window(8192, true, false, 24 * GiB, false, true, 12288) == 8192,
                "explicit env 8192 overrides tier_agg_window=12288");
        require(Engine::effective_metal_agg_window(8192, true, true, 24 * GiB, false, true, 12288) == 8192,
                "explicit env 8192 overrides tier_agg_window=12288 when all_cached");
        require(Engine::effective_metal_agg_window(8192, false, false, 24 * GiB, false, false, 12288) == 8192,
                "autotune=0 rolls back tier_agg_window=12288 to 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, true, 12288) == 32768,
                "64 GiB Apple10 all_cached keeps 32768 precedence over tier_agg_window");
        require(Engine::effective_metal_agg_window(8192, false, true, 32 * GiB, true, true, 12288) == 16384,
                "32 GiB Apple10 all_cached keeps 16384 precedence over tier_agg_window");
        require(Engine::effective_metal_agg_window(8192, false, false, 24 * GiB, false, true, 0) == 8192,
                "tier_agg_window=0 keeps configured_window 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 24 * GiB, false, true, 0) == 8192,
                "tier_agg_window=0 keeps configured_window 8192 when all_cached");
        require(Engine::effective_metal_agg_window(8192, false, false, 24 * GiB, false, true, 2048) == 8192,
                "tier_agg_window < 4096 is ignored");
        require(Engine::effective_metal_agg_window(8192, false, false, 24 * GiB, false, true, 40960) == 8192,
                "tier_agg_window > 32768 is ignored");
        require(Engine::effective_metal_agg_window(8192, false, false, 24 * GiB, false, true, 10000) == 8192,
                "unaligned tier_agg_window is ignored");

        // 9e. default_metal_moe_dq_min_rows
        require(Engine::default_metal_moe_dq_min_rows(0, true, true, 64 * GiB, true, true, 16384) == 0,
                "explicit STRATA_METAL_MOE_DQ_MIN_ROWS=0 always wins");
        require(Engine::default_metal_moe_dq_min_rows(256, true, true, 16 * GiB, false, false, 16384) == 256,
                "explicit STRATA_METAL_MOE_DQ_MIN_ROWS=256 wins even on 16 GiB / autotune=0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 32 * GiB, true, true, 8192) == 128,
                "32 GiB Apple10 all_cached n=8192 defaults to 128");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, true, 32768) == 128,
                "64 GiB Apple10 all_cached n=32768 defaults to 128");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 16 * GiB, true, true, 16384) == 0,
                "16 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 24 * GiB, true, true, 16384) == 0,
                "24 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 32 * GiB - 1, true, true, 16384) == 0,
                "<32 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, false, 16384) == 0,
                "autotune=0 disables auto moe_dq_min_rows");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, true, 8191) == 0,
                "Apple10 all_cached n=8191 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, false, 64 * GiB, true, true, 16384) == 0,
                "!all_cached stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, false, true, 16384) == 0,
                "non-Apple10 (M4) stays 0");
    }

    // 11. 32K intermediate room() steps, fused gate+up pool_read, and MTP draft cache boost
    {
        // 11a. room() / room_key() powers of 2 <= 128K, 32K steps 128K..256K, doubling > 256K
        PrefillTestEngine rm_eng;
        struct RoomCase {
            int64_t pos;
            int n;
            int max_ctx;
            int want_key;
            int want_room;
        };
        const RoomCase room_cases[] = {
            {0, 1, 1048576, 0, 1024},
            {1023, 1, 1048576, 0, 1024},
            {1024, 1, 1048576, 1, 2048},
            {65535, 1, 1048576, 6, 65536},
            {131071, 1, 1048576, 7, 131072},
            {131072, 1, 1048576, 8, 163840},
            {163839, 1, 1048576, 8, 163840},
            {163840, 1, 1048576, 9, 196608},
            {196607, 1, 1048576, 9, 196608},
            {199999, 1, 1048576, 10, 229376},   // 200K -> 224K (229,376) instead of 256K
            {229375, 1, 1048576, 10, 229376},
            {229376, 1, 1048576, 11, 262144},
            {262143, 1, 1048576, 11, 262144},
            {262144, 1, 1048576, 12, 524288},
            {524287, 1, 1048576, 12, 524288},
            {524288, 1, 1048576, 13, 1048576},
            {200000, 1, 210000, 10, 210000},    // clamps to opt_.max_context
        };
        int prev_key = -1;
        int prev_room = 0;
        for (size_t i = 0; i < sizeof(room_cases) / sizeof(room_cases[0]); ++i) {
            const RoomCase& c = room_cases[i];
            rm_eng.set_pos_and_max_context(c.pos, c.max_ctx);
            const int k = rm_eng.test_room_key(c.n);
            const int r = rm_eng.test_room(c.n);
            require(k == c.want_key, "room_key() mismatch");
            require(r == c.want_room, "room() mismatch");
            require(k >= 0 && k < 30, "room_key() must stay strictly below BasinKV sentinel 30");
            if (c.max_ctx == 1048576) {
                require(k >= prev_key && r >= prev_room, "room_key() and room() must be monotonic");
                prev_key = k;
                prev_room = r;
            }
        }

        // 11b. Layer::fused_gate_up() & Engine::pool_read() fused/unfused/mixed parity
        rm_eng.test_pool_read_fused_and_unfused_parity();

        // 11c. Embedded MTP draft cache boost and unprofiled draft seed
        rm_eng.set_draft_state(/*draft=*/false, 1.0f, false);
        require(rm_eng.test_effective_draft_cache_boost() == 1.0f, "no draft -> boost 1.0");
        rm_eng.set_draft_state(/*draft=*/true, 1.0f, /*explicit=*/true);
        require(rm_eng.test_effective_draft_cache_boost() == 1.0f, "explicit --draft-cache-boost 1.0 must be honored");
        rm_eng.set_draft_state(/*draft=*/true, 3.0f, /*explicit=*/true);
        require(rm_eng.test_effective_draft_cache_boost() == 3.0f, "explicit --draft-cache-boost 3.0 must be honored");
        rm_eng.set_draft_state(/*draft=*/true, 1.0f, /*explicit=*/false, /*expert_cap=*/2);
        require(rm_eng.test_effective_draft_cache_boost() == 1.0f, "STRATA_GPU_EXPERTS pins default boost to 1.0");
#if defined(STRATA_GPU_METAL)
        rm_eng.set_draft_state(/*draft=*/true, 1.0f, /*explicit=*/false, /*expert_cap=*/-1);
        require(rm_eng.test_effective_draft_cache_boost() == 2.0f, "Metal partial-cache draft auto-boosts to 2.0");
#endif
        require(Engine::compute_unprofiled_draft_seed({}) == 0.0, "empty trunk values -> 0 seed");
        require(Engine::compute_unprofiled_draft_seed({0.0, -1.0, NAN}) == 0.0, "non-positive/NaN trunk -> 0 seed");
        require(Engine::compute_unprofiled_draft_seed({10.0, 40.0, 20.0, 30.0}) == 40.0,
                "75th-percentile trunk seed of 4 values");
        require(Engine::compute_unprofiled_draft_seed({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}) == 7.0,
                "75th-percentile trunk seed of 8 values");

        // (a) Explicit draft_cache_boost = 1.0f (or non-Metal default 1.0f) disables both boost and unprofiled seeding.
        constexpr size_t kSlotBytes = 1024;
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 0, /*draft_boost=*/1.0, /*explicit_boost=*/true,
                                                      /*has_prior=*/true, /*draft_unprofiled=*/true, 40.0) == 0.0,
                "draft_boost=1.0 must disable unprofiled p75 draft seeding");
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 0, /*draft_boost=*/1.0, /*explicit_boost=*/true,
                                                      /*has_prior=*/false, /*draft_unprofiled=*/false, 0.0) == 0.0,
                "draft_boost=1.0 must disable prior_.empty() 1e-6 draft seeding");
        require(Engine::compute_draft_candidate_value(100.0, kSlotBytes, 0, /*draft_boost=*/1.0, /*explicit_boost=*/true,
                                                      /*has_prior=*/true, /*draft_unprofiled=*/false, 0.0) ==
                    100.0 / (double) kSlotBytes,
                "draft_boost=1.0 must keep raw used/bytes");

        // (b) Auto Metal boost (draft_boost=2.0, !explicit_boost) with prior_.empty() seeds ONLY kDraftWarmExperts (16),
        //     not all 256 draft experts ahead of trunk experts.
        int auto_empty_seeded = 0;
        for (int e = 0; e < 256; ++e) {
            const double v = Engine::compute_draft_candidate_value(0.0, kSlotBytes, e, /*draft_boost=*/2.0,
                                                                   /*explicit_boost=*/false, /*has_prior=*/false,
                                                                   /*draft_unprofiled=*/false, 0.0);
            if (e < Engine::kDraftWarmExperts) {
                require(v > 0.0, "auto boost with prior_.empty() must seed e < kDraftWarmExperts");
                ++auto_empty_seeded;
            } else {
                require(v == 0.0, "auto boost with prior_.empty() must NOT seed e >= kDraftWarmExperts");
            }
        }
        require(auto_empty_seeded == Engine::kDraftWarmExperts, "expected exactly 16 auto-seeded draft experts");

        // Explicit --draft-cache-boost > 1.0 with prior_.empty() still seeds all draft experts as requested.
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 255, /*draft_boost=*/2.0,
                                                      /*explicit_boost=*/true, /*has_prior=*/false,
                                                      /*draft_unprofiled=*/false, 0.0) > 0.0,
                "explicit draft_cache_boost > 1.0 with prior_.empty() preserves full draft layer tie-breaker");

        // Unprofiled draft with !prior_.empty() under draft_boost > 1.0 seeds only e < kDraftWarmExperts with p75 seed.
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 0, /*draft_boost=*/2.0, /*explicit_boost=*/false,
                                                      /*has_prior=*/true, /*draft_unprofiled=*/true, 40.0) == 40.0,
                "unprofiled draft e=0 gets trunk p75 seed under draft_boost > 1.0");
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, Engine::kDraftWarmExperts - 1,
                                                      /*draft_boost=*/2.0, /*explicit_boost=*/false, /*has_prior=*/true,
                                                      /*draft_unprofiled=*/true, 40.0) == 40.0,
                "unprofiled draft e=15 gets trunk p75 seed under draft_boost > 1.0");
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, Engine::kDraftWarmExperts,
                                                      /*draft_boost=*/2.0, /*explicit_boost=*/false, /*has_prior=*/true,
                                                      /*draft_unprofiled=*/true, 40.0) == 0.0,
                "unprofiled draft e=16 gets 0.0");
        // Profiled draft counts multiply by draft_boost cleanly.
        require(Engine::compute_draft_candidate_value(100.0, kSlotBytes, 200, /*draft_boost=*/2.0,
                                                      /*explicit_boost=*/false, /*has_prior=*/true,
                                                      /*draft_unprofiled=*/false, 0.0) == 200.0 / (double) kSlotBytes,
                "profiled draft expert multiplies raw_used by draft_boost");

        // 11d. Async swap ranker prefix monotonicity (Phase 1 + Phase 2 + kOnceCap=16 + draft boost) & miss guards
        rm_eng.test_async_rank_prefix_monotonicity_and_validation();

        // 11e. Simulated step + draft_many / draft + swap_adaptive + follow lifecycle (100% hit rate)
        rm_eng.test_async_rank_step_draft_follow_lifecycle();
    }

#if defined(STRATA_GPU_METAL)
    test_metal_temp_stage_reclaim_and_reseed();
    test_metal_aimd_24g_reentrant_and_refill_fixes();
#endif

    // 10. TempMmapBuf: anonymous mmap backing for >= 256 KiB staging buffers on Apple (avoids XZone malloc retention)
    {
        strata::poly::TempMmapBuf<uint16_t> buf;
        require(buf.empty() && buf.size() == 0 && !buf.is_mmap(), "default TempMmapBuf is empty");

        // Small allocation (< 256 KiB): stays on vector fast path.
        buf.resize_discard(1024);
        require(buf.size() == 1024 && !buf.is_mmap(), "2 KiB allocation stays non-mmap");
        buf[0] = 0x1234u;
        buf[1023] = 0x5678u;
        require(buf[0] == 0x1234u && buf[1023] == 0x5678u, "small buffer read/write");

        // Large allocation (>= 256 KiB): uses anonymous mmap on Apple, vector elsewhere.
        constexpr size_t kLargeElems = (size_t(512) << 10) / sizeof(uint16_t);
        buf.resize_discard(kLargeElems);
        require(buf.size() == kLargeElems && buf.data() != nullptr, "512 KiB allocation succeeds");
#if defined(__APPLE__)
        require(buf.is_mmap(), "512 KiB allocation on Apple must use anonymous mmap");
#else
        require(!buf.is_mmap(), "512 KiB allocation on non-Apple stays on vector");
#endif
        require(buf[0] == 0u && buf[kLargeElems - 1] == 0u, "fresh large buffer is zero-initialized");
        buf[0] = 0xABCDu;
        buf[kLargeElems - 1] = 0xBEEFu;

        // Shrinking reuses existing mmap without unmapping; growing remaps cleanly.
        const uint16_t* prev_ptr = buf.data();
        buf.resize_discard(4096);
        require(buf.size() == 4096, "shrink preserves size");
#if defined(__APPLE__)
        require(buf.is_mmap() && buf.data() == prev_ptr, "shrink reuses existing mmap region");
#endif
        (void) prev_ptr;

        constexpr size_t kBiggerElems = (size_t(1024) << 10) / sizeof(uint16_t);
        buf.resize_discard(kBiggerElems);
        require(buf.size() == kBiggerElems && buf[kBiggerElems - 1] == 0u, "grow to 1 MiB succeeds and zero-inits");
        buf[kBiggerElems - 1] = 0xCAFEu;

        // Move semantics transfer ownership cleanly without double-unmap.
        strata::poly::TempMmapBuf<uint16_t> moved(std::move(buf));
        require(buf.empty() && !buf.is_mmap(), "moved-from TempMmapBuf is empty");
        require(moved.size() == kBiggerElems && moved[kBiggerElems - 1] == 0xCAFEu, "moved-to preserves data");

        moved.release();
        require(moved.empty() && !moved.is_mmap(), "release() unmaps and resets TempMmapBuf");

        // Overflow protection throws std::bad_alloc.
        bool threw_bad_alloc = false;
        try {
            strata::poly::TempMmapBuf<uint32_t> bad_buf(SIZE_MAX / sizeof(uint32_t) + 1);
            (void) bad_buf;
        } catch (const std::bad_alloc&) {
            threw_bad_alloc = true;
        }
        require(threw_bad_alloc, "TempMmapBuf overflow must throw std::bad_alloc");
    }

    std::puts("prefill_ttft_test: ALL PASSED");
    return 0;
}
