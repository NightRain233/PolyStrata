#include "engine.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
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
    void set_stage_ahead(int v) { opt_.stage_ahead = v; }
    void set_shared_ahead(bool v) { shared_ahead_ = v; }
    void set_host_pages_dropped(bool v) { host_pages_dropped_ = v; }

    bool test_pbias_active(int n) const { return prefill_bias_active(n); }
    bool test_moe_rows_ahead(int n) const { return moe_rows_ahead(n); }
    bool test_read_cross_layer_prefetch(int all) const { return read_cross_layer_prefetch(all); }
    void call_prefetch_layer(int il) const { prefetch_layer_cold_experts(il); }
    static int test_adaptive_swap_trade_cap(int base_cap, std::optional<uint64_t> avail_bytes,
                                            uint64_t min_free_bytes, int in_flight = 0) noexcept {
        return adaptive_swap_trade_cap(base_cap, avail_bytes, min_free_bytes, in_flight);
    }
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
    strata::poly::metal_detail::set_metal_autotune_override_for_test(1);
    require(PrefillTestEngine::test_parse_stage_sort(nullptr), "null stage_sort defaults true with autotune");
    require(!PrefillTestEngine::test_parse_stage_sort("0"), "0 stage_sort false");
    require(PrefillTestEngine::test_parse_stage_sort("1"), "1 stage_sort true");
    require(PrefillTestEngine::test_parse_stage_sort("on"), "on stage_sort true");
    bool bad = false;
    try { (void) PrefillTestEngine::test_parse_stage_sort("2"); } catch (const std::runtime_error&) { bad = true; }
    require(bad, "invalid stage_sort must throw");

    const unsigned hc = std::thread::hardware_concurrency();
    const int want_stagers = hc > 0 ? std::clamp((int) hc, 4, 8) : 8;
    require(PrefillTestEngine::test_parse_stagers(nullptr) == want_stagers,
            "null stagers defaults to clamp(hw_concurrency, 4, 8) with autotune");
    require(PrefillTestEngine::test_parse_stagers("1") == 1, "stagers=1");
    require(PrefillTestEngine::test_parse_stagers("16") == 16, "stagers=16");
    for (const char* bad_s : {"0", "17", "abc", "-1"}) {
        bool threw = false;
        try { (void) PrefillTestEngine::test_parse_stagers(bad_s); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "invalid stagers must throw");
    }
    strata::poly::metal_detail::set_metal_autotune_override_for_test(0);
    require(!PrefillTestEngine::test_parse_stage_sort(nullptr), "null stage_sort defaults false with autotune=0");
    require(PrefillTestEngine::test_parse_stagers(nullptr) == 4, "null stagers defaults 4 with autotune=0");
    strata::poly::metal_detail::set_metal_autotune_override_for_test(-1);
    eng.test_stage_copy_parity();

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

    // 6. pbias-active reads stay off blind stage-ahead and speculative cross-layer prefetch;
    //    prefetch_layer_cold_experts() handles out-of-range layers and host_pages_dropped_ safely.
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

    std::puts("prefill_ttft_test: ALL PASSED");
    return 0;
}
