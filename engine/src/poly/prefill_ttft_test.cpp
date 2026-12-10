// src/poly/prefill_ttft_test.cpp - Unit tests for opt-in short-increment prefill TTFT optimizations
// (--prefill-cache-bias, --prefill-cache-bias-max, --prefill-prefetch).
#include "engine.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

using strata::poly::Engine;
using strata::poly::Layer;
using strata::poly::Workers;
using strata::poly::kStageRows;

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "prefill_ttft_test FAILED: %s\n", what);
        std::exit(1);
    }
}

class PrefillTestEngine final : public Engine {
public:
    static constexpr int kExperts = 64;
    static constexpr int kUsed = 8;

    int slots_moved_calls = 0;
    bool fail_next_slots_moved = false;
    std::vector<float> mock_route_scale;

    PrefillTestEngine() {
        n_layer_ = 2;
        lo_ = 0;
        hi_ = 2;
        n_moe_ = 2;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        cached_ = 16;   // partial VRAM cache (16 of 128)
        layers_.resize(2);
        for (Layer& L : layers_) {
            L.moe = true;
            L.slot.assign(kExperts, nullptr);
        }
        bias_rl_.assign(kExperts, 0.f);
    }

    void set_options(float pf_bias, int pf_max, bool pf_prefetch, float dec_bias = 0.f, int bias_from_rank = 0) {
        opt_.prefill_cache_bias = pf_bias;
        opt_.prefill_cache_bias_max = pf_max;
        opt_.prefill_prefetch = pf_prefetch;
        opt_.cache_bias = dec_bias;
        opt_.cache_bias_from_rank = bias_from_rank;
    }
    void set_skip_weight(float sw, bool renorm = true, int from_rank = 2, float pf_sw = -1.f) {
        opt_.skip_weight = sw;
        opt_.prefill_skip_weight = pf_sw;
        opt_.tail_renorm = renorm;
        opt_.cache_bias_from_rank = from_rank;
    }
    float check_effective_prefill_skip_weight(bool pbias) const {
        return effective_prefill_skip_weight(pbias);
    }
    int64_t call_prune_prefill_tail_cold(int il, int n, int32_t* ids, float* w, float threshold = -1.f) const {
        return prune_prefill_tail_cold(layers_[(size_t) il], il, n, ids, w, threshold);
    }
#if defined(STRATA_GPU_METAL)
    static bool test_parse_stage_sort(const char* raw) { return parse_metal_stage_sort_env(raw); }
    static int test_parse_stagers(const char* raw) { return parse_metal_stagers_env(raw); }
    void set_metal_stage_sort(bool on) { metal_stage_sort_ = on; }
    void call_metal_stage_copy(const Layer& L, int il, const int32_t* experts, int m, uint8_t* dst, Workers& pool) {
        metal_stage_copy(L, il, experts, m, dst, pool, stage_order_);
    }
#endif
    static bool check_spare_cpu(bool sme_eligible, bool ahead, float cpu_share,
                                bool all_cached, bool metal_ring) {
        return prefill_spare_cpu_enabled(sme_eligible, ahead, cpu_share, all_cached, metal_ring);
    }

    void set_cached(int c) { cached_ = c; }
    void set_block_pass(bool v) { block_pass_ = v; }
    void set_in_step(bool v) { in_step_ = v; }
    void set_next(std::unique_ptr<Engine> nx) { next_ = std::move(nx); }
    Engine* next_ptr() const { return next_.get(); }

    Layer& layer_mut(int il) { return layers_[(size_t) il]; }
    bool check_active(int n) const { return prefill_bias_active(n); }
    bool check_moe_rows_ahead(int n) const { return moe_rows_ahead(n); }
    bool check_read_cross_layer_prefetch(int all) const { return read_cross_layer_prefetch(all); }
    void set_stage_ahead(int v) { opt_.stage_ahead = v; }
    void set_shared_ahead(bool v) { shared_ahead_ = v; }
    void call_sync_prefill_bias() { sync_prefill_bias(); }

    void call_route_cached(const Layer& L, int il, const float* scores, int* ids, float* w, float* tmp) {
        route_cached(L, il, scores, -1, ids, w, tmp);
    }

    void call_route_prefill_cached(const Layer& L, int il, const float* scores, float bias, int* ids, float* w,
                                   float* tmp, float* bbuf) const {
        route_prefill_cached(L, il, scores, -1, bias, ids, w, tmp, bbuf);
    }

    void add_view(const uint8_t* base, size_t bytes, const std::string& path) {
        views_.push_back({base, bytes, path});
    }
    void clear_views() { views_.clear(); }
    void call_prefetch(const Layer& L, const int32_t* experts, int m) const {
        prefetch_expert_pages(L, experts, m);
    }
    void call_prefetch_layer(int il) const { prefetch_layer_cold_experts(il); }
    void set_host_pages_dropped(bool v) { host_pages_dropped_ = v; }
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    static SmePrefillEnv test_parse_sme(const char* en, bool has_sme,
                                        const char* sh = nullptr, const char* mr = nullptr,
                                        const char* f32 = nullptr, const char* lng = nullptr) {
        return parse_sme_prefill_env(en, has_sme, sh, mr, f32, lng);
    }
    bool test_sme_eligible(const SmePrefillEnv& cfg, int n, bool pbias, bool ahead, int qtype = 8) const {
        return sme_prefill_eligible_for(cfg, n, pbias, ahead, qtype, qtype, qtype);
    }
    void setup_sme_select_fixture(int il, const std::vector<int>& counts, const std::vector<int>& ram_cold_ids) {
        count_ = counts;
        mirror_of_.assign(layers_.size() * (size_t) n_expert_, nullptr);
        static uint8_t dummy_ram = 1;
        for (int e : ram_cold_ids) mirror_of_[(size_t) il * (size_t) n_expert_ + (size_t) e] = &dummy_ram;
        Layer& L = layers_[(size_t) il];
        static uint8_t dummy_disk = 2;
        L.exp_gate = L.exp_up = L.exp_down = &dummy_disk;
    }
    int call_select_sme(int il, const SmePrefillEnv& cfg, int rr, int n_ahead = 0) {
        return select_sme_prefill_experts(layers_[(size_t) il], il, cfg, rr, n_ahead);
    }
    const std::vector<uint8_t>& get_on_sme() const { return on_sme_; }
    const std::vector<int32_t>& get_sme_experts() const { return sme_experts_; }
#endif

    void init_gpu_stream() {
        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) throw std::runtime_error("cudaStreamCreate failed");
        st_ = s;
    }

    void* test_dmalloc(size_t bytes) { return dmalloc(bytes, "test"); }
    void test_h2d(void* dst, const void* src, size_t bytes) { h2d(dst, src, bytes); }
    void* stream() const { return st_; }

protected:
    void load_geometry() override {}
    void load_layer(int) override {}
    const float* expert_route_scale(int) const override {
        return mock_route_scale.empty() ? nullptr : mock_route_scale.data();
    }
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override {}
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 64; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void slots_moved() override {
        ++slots_moved_calls;
        if (fail_next_slots_moved) {
            fail_next_slots_moved = false;
            throw std::runtime_error("injected slots_moved failure");
        }
    }

    // Same softmax top-k router math as Qwen35 / Qwen4.
    void route(int, const float* logits, int32_t, int* ids, float* w, float* tmp) const override {
        float mx = logits[0];
        for (int e = 1; e < kExperts; ++e) mx = std::max(mx, logits[e]);
        float sum = 0.f;
        for (int e = 0; e < kExperts; ++e) sum += tmp[e] = std::exp(logits[e] - mx);
        const float inv = 1.f / sum;
        float wsum = 0.f;
        for (int k = 0; k < kUsed; ++k) {
            int best = 0;
            for (int e = 1; e < kExperts; ++e)
                if (tmp[e] > tmp[best]) best = e;
            ids[k] = best;
            w[k] = tmp[best] * inv;
            wsum += w[k];
            tmp[best] = -1.f;
        }
        const float denom = std::max(wsum, 6.103515625e-5f);
        for (int k = 0; k < kUsed; ++k) w[k] /= denom;
    }
};

void test_prefill_bias_active_predicate() {
    PrefillTestEngine eng;

    // 1. Default off (prefill_cache_bias == 0.f) -> ALWAYS false
    eng.set_options(0.f, 256, false);
    eng.set_prefill_scope(80);
    require(!eng.check_active(64), "default prefill_cache_bias==0 must be false");
    require(!eng.check_active(kStageRows), "default prefill_cache_bias==0 at kStageRows must be false");

    // 2. Active in [min_rows, prefill_cache_bias_max] when request scope <= max
    //    (On Metal, min_rows is kMetalBellMaxRows + 1 = 17 so 17..31 prompts route through moe_rows().)
    eng.set_options(0.75f, 256, false);
    eng.set_prefill_scope(80);
    require(!eng.check_active(1), "n=1 must be false");
    require(!eng.check_active(16), "n=16 must be false");
#if defined(STRATA_GPU_METAL)
    require(eng.check_active(17), "Metal n=17 within scope must be true");
    require(eng.check_active(26), "Metal n=26 within scope must be true");
    require(eng.check_active(kStageRows - 1), "Metal n=kStageRows-1 within scope must be true");
#else
    require(!eng.check_active(kStageRows - 1), "n=kStageRows-1 must be false");
#endif
    require(eng.check_active(kStageRows), "n=kStageRows within scope must be true");
    require(eng.check_active(80), "n=80 within scope=80 <= 256 must be true");

    // 3. Exact boundary prefill_request_tokens_ == prefill_cache_bias_max (including 4096 max)
    eng.set_prefill_scope(256);
    require(eng.check_active(256), "scope == max must be true");
    eng.set_prefill_scope(257);
    require(!eng.check_active(256), "scope == max + 1 must be false");
    eng.set_options(0.75f, 4096, false);
    eng.set_prefill_scope(4096);
    require(eng.check_active(256), "scope == 4096 with max=4096 must be true");
    eng.set_prefill_scope(4097);
    require(!eng.check_active(256), "scope == 4097 with max=4096 must be false");
    eng.set_options(0.75f, 256, false);

    // 4. Chunked long prompt (12,000 tokens chunked into 26/32/64/256-token calls) -> FALSE on every chunk!
    eng.set_prefill_scope(12000);
    require(!eng.check_active(26), "chunked long prompt (n=26) must be false");
    require(!eng.check_active(kStageRows), "chunked long prompt (n=32) must be false");
    require(!eng.check_active(64), "chunked long prompt (n=64) must be false");
    require(!eng.check_active(256), "chunked long prompt (n=256) must be false");

    // 5. Unset scope (0) -> FALSE
    eng.set_prefill_scope(0);
    require(!eng.check_active(64), "scope=0 must be false");

    // 6. all_cached() -> FALSE
    eng.set_prefill_scope(80);
    eng.set_cached(2 * PrefillTestEngine::kExperts);
    require(!eng.check_active(64), "all_cached() must be false");
    eng.set_cached(16);
    require(eng.check_active(64), "partial cache restored must be true");

    // 7. block_pass_ -> FALSE
    eng.set_block_pass(true);
    require(!eng.check_active(64), "block_pass_ must be false");
    eng.set_block_pass(false);

    // 8. in_step_ -> FALSE (decode batch step must never trigger prefill bias)
    eng.set_in_step(true);
    require(!eng.check_active(64), "in_step_ must be false");
    eng.set_in_step(false);
    require(eng.check_active(64), "restored normal state must be true");

    std::printf("  [PASS] test_prefill_bias_active_predicate\n");
}

void test_prefill_scope_raii_and_multigpu() {
    PrefillTestEngine card0;
    auto card1_u = std::make_unique<PrefillTestEngine>();
    auto card2_u = std::make_unique<PrefillTestEngine>();
    PrefillTestEngine* card1 = card1_u.get();
    PrefillTestEngine* card2 = card2_u.get();
    card1->set_next(std::move(card2_u));
    card0.set_next(std::move(card1_u));

    card0.set_options(0.5f, 256, false);
    card1->set_options(0.5f, 256, false);
    card2->set_options(0.5f, 256, false);

    require(card0.prefill_scope() == 0 && card1->prefill_scope() == 0 && card2->prefill_scope() == 0,
            "initial scope must be 0 across cards");
    {
        Engine::PrefillScope outer(card0, 12000);
        require(card0.prefill_scope() == 12000, "card0 outer scope");
        require(card1->prefill_scope() == 12000, "card1 propagated outer scope");
        require(card2->prefill_scope() == 12000, "card2 propagated outer scope");
        require(!card0.check_active(64) && !card1->check_active(64) && !card2->check_active(64),
                "chunked long prompt inactive on all cards");
        {
            Engine::PrefillScope inner(card0, 80);
            require(card0.prefill_scope() == 80 && card1->prefill_scope() == 80 && card2->prefill_scope() == 80,
                    "nested scope propagates");
            require(card0.check_active(64) && card1->check_active(64) && card2->check_active(64),
                    "short inner scope active on all cards");
        }
        require(card0.prefill_scope() == 12000 && card1->prefill_scope() == 12000 && card2->prefill_scope() == 12000,
                "nested scope unwinds to 12000");
    }
    require(card0.prefill_scope() == 0 && card1->prefill_scope() == 0 && card2->prefill_scope() == 0,
            "outer scope unwinds to 0");

    // Exception safety
    bool caught = false;
    try {
        Engine::PrefillScope guard(card0, 96);
        require(card1->prefill_scope() == 96, "exception test scope set");
        throw std::runtime_error("boom");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    require(caught, "exception caught");
    require(card0.prefill_scope() == 0 && card1->prefill_scope() == 0 && card2->prefill_scope() == 0,
            "scope restored after exception");

    std::printf("  [PASS] test_prefill_scope_raii_and_multigpu\n");
}

void test_sync_prefill_bias_dirty_tracking() {
    PrefillTestEngine eng;
    uint8_t dummy = 1;
    eng.layer_mut(0).slot[0] = &dummy;
    eng.layer_mut(1).slot[3] = &dummy;

    // Default off -> never calls slots_moved()
    eng.set_options(0.f, 256, false);
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 0, "prefill_cache_bias==0 must not call slots_moved()");

    // Enabled -> first call syncs
    eng.set_options(0.8f, 256, false);
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 1, "first sync must call slots_moved()");

    // Unchanged slots -> no-op
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 1, "unchanged slots must not re-upload");

    // Slot swap -> detects change and re-syncs
    eng.layer_mut(0).slot[0] = nullptr;
    eng.layer_mut(0).slot[7] = &dummy;
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 2, "mutated slot must re-sync");
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 2, "stable after re-sync");

    // Exception-safe rollback: if slots_moved() throws, mask must NOT be committed so next call retries
    eng.layer_mut(0).slot[7] = nullptr;
    eng.layer_mut(0).slot[9] = &dummy;
    eng.fail_next_slots_moved = true;
    bool threw = false;
    try {
        eng.call_sync_prefill_bias();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "injected slots_moved failure must propagate");
    require(eng.slots_moved_calls == 3, "failing slots_moved was invoked once");
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 4, "sync_prefill_bias must retry after failed slots_moved()");
    eng.call_sync_prefill_bias();
    require(eng.slots_moved_calls == 4, "committed after retry succeeds");

    std::printf("  [PASS] test_sync_prefill_bias_dirty_tracking\n");
}

void test_host_routing_parity_and_thread_safety() {
    PrefillTestEngine eng;
    const float bias = 1.25f;
    eng.set_options(bias, 256, false, bias);

    uint8_t dummy = 1;
    Layer& L = eng.layer_mut(0);
    // Mark every 4th expert as resident in VRAM
    for (int e = 0; e < PrefillTestEngine::kExperts; e += 4) L.slot[(size_t) e] = &dummy;

    constexpr int kRows = 128;
    std::vector<float> scores((size_t) kRows * PrefillTestEngine::kExperts);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double u = double((rng >> 11) & ((1ull << 53) - 1)) / double(1ull << 53);
        return float((u - 0.5) * 4.0);
    };
    for (float& x : scores) x = next_f();

    // Sequential reference via Engine::route_cached
    std::vector<int32_t> ref_ids((size_t) kRows * PrefillTestEngine::kUsed);
    std::vector<float> ref_w((size_t) kRows * PrefillTestEngine::kUsed);
    std::vector<float> tmp_seq(2 * PrefillTestEngine::kExperts, 0.f);
    int cached_picks_biased = 0;
    for (int t = 0; t < kRows; ++t) {
        eng.call_route_cached(L, 0, scores.data() + (size_t) t * PrefillTestEngine::kExperts,
                              ref_ids.data() + (size_t) t * PrefillTestEngine::kUsed,
                              ref_w.data() + (size_t) t * PrefillTestEngine::kUsed, tmp_seq.data());
        float wsum = 0.f;
        for (int k = 0; k < PrefillTestEngine::kUsed; ++k) {
            const int id = ref_ids[(size_t) t * PrefillTestEngine::kUsed + (size_t) k];
            if (L.slot[(size_t) id]) ++cached_picks_biased;
            wsum += ref_w[(size_t) t * PrefillTestEngine::kUsed + (size_t) k];
        }
        require(std::fabs(wsum - 1.f) < 1e-5f, "route_cached weights must sum to 1");
    }

    // Compare unbiased pick count to ensure bias actually shifts selections toward cached experts
    eng.set_options(0.f, 256, false, 0.f);
    int cached_picks_unbiased = 0;
    std::vector<int32_t> unb_ids(PrefillTestEngine::kUsed);
    std::vector<float> unb_w(PrefillTestEngine::kUsed);
    for (int t = 0; t < kRows; ++t) {
        eng.call_route_cached(L, 0, scores.data() + (size_t) t * PrefillTestEngine::kExperts,
                              unb_ids.data(), unb_w.data(), tmp_seq.data());
        for (int k = 0; k < PrefillTestEngine::kUsed; ++k)
            if (L.slot[(size_t) unb_ids[(size_t) k]]) ++cached_picks_unbiased;
    }
    require(cached_picks_biased > cached_picks_unbiased,
            "positive prefill_cache_bias must increase cached expert selections");

    // Parallel execution across 8 worker threads using per-worker scratch buffers
    Workers workers(8);
    constexpr int kParts = 8;
    std::vector<float> route_tmp((size_t) kParts * 2 * PrefillTestEngine::kExperts, 0.f);
    std::vector<float> bias_tmp((size_t) kParts * PrefillTestEngine::kExperts, 0.f);
    std::vector<int32_t> par_ids((size_t) kRows * PrefillTestEngine::kUsed, -1);
    std::vector<float> par_w((size_t) kRows * PrefillTestEngine::kUsed, 0.f);

    for (int iter = 0; iter < 16; ++iter) {
        std::fill(par_ids.begin(), par_ids.end(), -1);
        std::fill(par_w.begin(), par_w.end(), 0.f);
        workers.run(kParts, [&](int p) {
            float* tmp = route_tmp.data() + (size_t) p * 2 * PrefillTestEngine::kExperts;
            float* bbuf = bias_tmp.data() + (size_t) p * PrefillTestEngine::kExperts;
            const int end = (int) ((int64_t) kRows * (p + 1) / kParts);
            for (int t = (int) ((int64_t) kRows * p / kParts); t < end; ++t) {
                eng.call_route_prefill_cached(L, 0, scores.data() + (size_t) t * PrefillTestEngine::kExperts, bias,
                                              par_ids.data() + (size_t) t * PrefillTestEngine::kUsed,
                                              par_w.data() + (size_t) t * PrefillTestEngine::kUsed, tmp, bbuf);
            }
        });
        for (size_t i = 0; i < ref_ids.size(); ++i) {
            require(par_ids[i] == ref_ids[i], "parallel route_prefill_cached id mismatch vs route_cached");
            require(par_w[i] == ref_w[i], "parallel route_prefill_cached weight mismatch vs route_cached");
        }
    }

    // Also verify GPU route_rows(..., kGateSoftmaxLogitAdd, ...) parity for n = 64 (>= kStageRows)
    bool has_gpu = true;
#if !defined(STRATA_GPU_METAL)
    int dev_count = 0;
    has_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
#endif
    if (has_gpu) {
        eng.init_gpu_stream();
        constexpr int kGpuRows = 64;
        static_assert(kGpuRows >= kStageRows, "GPU parity test must run with n >= kStageRows");
        std::vector<float> h_bias(PrefillTestEngine::kExperts, 0.f);
        for (int e = 0; e < PrefillTestEngine::kExperts; ++e)
            if (L.slot[(size_t) e]) h_bias[(size_t) e] = bias;
        float* d_logits = static_cast<float*>(eng.test_dmalloc((size_t) kGpuRows * PrefillTestEngine::kExperts * sizeof(float)));
        float* d_bias = static_cast<float*>(eng.test_dmalloc(PrefillTestEngine::kExperts * sizeof(float)));
        int32_t* d_ids = static_cast<int32_t*>(eng.test_dmalloc((size_t) kGpuRows * PrefillTestEngine::kUsed * sizeof(int32_t)));
        float* d_w = static_cast<float*>(eng.test_dmalloc((size_t) kGpuRows * PrefillTestEngine::kUsed * sizeof(float)));
        eng.test_h2d(d_logits, scores.data(), (size_t) kGpuRows * PrefillTestEngine::kExperts * sizeof(float));
        eng.test_h2d(d_bias, h_bias.data(), PrefillTestEngine::kExperts * sizeof(float));
        strata::poly::route_rows(d_logits, PrefillTestEngine::kExperts, PrefillTestEngine::kUsed, kGpuRows,
                                 strata::poly::kGateSoftmaxLogitAdd, 1.f, d_bias, nullptr, true, 0.f, d_ids, d_w,
                                 eng.stream());
        std::vector<int32_t> gpu_ids((size_t) kGpuRows * PrefillTestEngine::kUsed);
        std::vector<float> gpu_w((size_t) kGpuRows * PrefillTestEngine::kUsed);
        require(cudaMemcpyAsync(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                (cudaStream_t) eng.stream()) == cudaSuccess,
                "gpu_ids D2H");
        require(cudaMemcpyAsync(gpu_w.data(), d_w, gpu_w.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                (cudaStream_t) eng.stream()) == cudaSuccess,
                "gpu_w D2H");
        require(cudaStreamSynchronize((cudaStream_t) eng.stream()) == cudaSuccess, "gpu sync");
        for (size_t i = 0; i < gpu_ids.size(); ++i) {
            require(gpu_ids[i] == ref_ids[i], "GPU route_rows kGateSoftmaxLogitAdd id mismatch vs host reference");
            require(std::fabs(gpu_w[i] - ref_w[i]) < 1e-4f,
                    "GPU route_rows kGateSoftmaxLogitAdd weight mismatch vs host reference");
        }
    }

    std::printf("  [PASS] test_host_routing_parity_and_thread_safety (cached picks %d -> %d)\n",
                cached_picks_unbiased, cached_picks_biased);
}

void test_prefetch_expert_pages_safety() {
    PrefillTestEngine eng;
    Layer& L = eng.layer_mut(0);

    // Null / empty safety
    int32_t dummy_ids[4] = {0, 1, -1, 999};
    eng.call_prefetch(L, nullptr, 4);
    eng.call_prefetch(L, dummy_ids, 0);
    eng.call_prefetch(L, dummy_ids, 4);

#if !defined(_WIN32)
    // Real mmap'd temporary file backing 80 synthetic experts (> 64 cap)
    namespace fs = std::filesystem;
    const fs::path tmp_path = fs::temp_directory_path() / ("strata_prefetch_test_" + std::to_string(::getpid()) + ".bin");
    constexpr size_t kExpertBytes = 16384;   // 4096 gate + 4096 up + 8192 down
    constexpr size_t kTotalBytes = 80 * kExpertBytes;
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        std::vector<char> page(kExpertBytes, 0x5A);
        for (int e = 0; e < 80; ++e) out.write(page.data(), (std::streamsize) page.size());
    }
    const int fd = ::open(tmp_path.c_str(), O_RDONLY);
    require(fd >= 0, "open temp prefetch file");
    void* map = ::mmap(nullptr, kTotalBytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    require(map != MAP_FAILED, "mmap temp prefetch file");

    const uint8_t* base = static_cast<const uint8_t*>(map);
    eng.add_view(base, kTotalBytes, tmp_path.string());

    // Merged gate+up layout
    L.gu_bytes = 4096;
    L.u_bytes = 4096;
    L.gu_stride = 8192;
    L.u_stride = 8192;
    L.d_bytes = 8192;
    L.exp_gate = base;
    L.exp_up = base + 4096;
    L.exp_down = base + 64 * 8192;
    uint8_t vram_dummy = 1;
    L.slot[0] = &vram_dummy;   // cached -> skipped

    std::vector<int32_t> batch_ids;
    batch_ids.push_back(-1);   // invalid -> skipped
    for (int e = 0; e < PrefillTestEngine::kExperts; ++e) batch_ids.push_back(e);
    batch_ids.push_back(999);  // out-of-range -> skipped
    eng.call_prefetch(L, batch_ids.data(), (int) batch_ids.size());

    // Separate gate/up layout
    L.exp_gate = base;
    L.gu_stride = 4096;
    L.exp_up = base + 64 * 4096;
    L.u_stride = 4096;
    L.exp_down = base + 64 * 8192;
    eng.call_prefetch(L, batch_ids.data(), (int) batch_ids.size());

    // Cross-layer lookahead prefetch_layer_cold_experts() safety: bounds, opt flag, host_pages_dropped_ guard
    eng.set_options(0.f, 256, true);
    eng.call_prefetch_layer(-1);
    eng.call_prefetch_layer(0);
    eng.call_prefetch_layer(1);   // uninitialized layer 1 pointers -> safely skipped
    eng.call_prefetch_layer(999);
    eng.set_host_pages_dropped(true);
    eng.call_prefetch_layer(0);   // host_pages_dropped_ -> safely skipped
    eng.set_host_pages_dropped(false);

    eng.clear_views();
    ::munmap(map, kTotalBytes);
    std::error_code ec;
    fs::remove(tmp_path, ec);
#endif

    std::printf("  [PASS] test_prefetch_expert_pages_safety\n");
}

void test_prefill_bias_rank_gated_seam() {
    PrefillTestEngine eng;
    constexpr float kBias = 6.0f;
    constexpr int kRank = 2;
    constexpr int kRows = 64;
    static_assert(kRows >= kStageRows, "rank-gated prefill bias test must cover n >= kStageRows");

    uint8_t dummy = 1;
    Layer& L = eng.layer_mut(0);
    // Mark every even expert as VRAM-resident, odd experts as cold.
    for (int e = 0; e < PrefillTestEngine::kExperts; e += 2) L.slot[(size_t) e] = &dummy;

    std::vector<float> scores((size_t) kRows * PrefillTestEngine::kExperts, 0.f);
    uint64_t rng = 0xD1B54A32D192ED03ull;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double u = double((rng >> 11) & ((1ull << 53) - 1)) / double(1ull << 53);
        return float((u - 0.5) * 2.0);
    };
    for (int t = 0; t < kRows; ++t) {
        float* row = scores.data() + (size_t) t * PrefillTestEngine::kExperts;
        for (int e = 0; e < PrefillTestEngine::kExperts; ++e) row[e] = next_f();
        // Force two COLD experts to be the unmistakable Top-2 unbiased picks (still < hot + 6.0f),
        // and one cold expert slightly above hot experts for rank 2 to prove bias shifts tail ranks!
        const int cold0 = 1 + 2 * (t % 10);
        const int cold1 = 3 + 2 * ((t + 3) % 10);
        const int cold2 = 5 + 2 * ((t + 6) % 10);
        row[cold0] = 3.5f;
        row[cold1] = (t == 0) ? 3.5f : 3.0f;   // Row 0 exercises exact Top-2 tie-breaking (lower id first)
        row[cold2] = 2.0f;
        if (t == 1) {
            // Row 1 exercises exact tie-breaking inside tail [kRank..kUsed-1]
            row[0] = 1.5f;
            row[2] = 1.5f;
        }
    }

    std::vector<float> tmp_seq(2 * PrefillTestEngine::kExperts, 0.f);
    std::vector<float> bbuf_seq(PrefillTestEngine::kExperts, 0.f);

    // 1. Sanity check: flat bias (cache_bias_from_rank == 0) displaces cold Top-2 experts.
    eng.set_options(kBias, 256, false, kBias, 0);
    int flat_displaced = 0;
    for (int t = 0; t < kRows; ++t) {
        int32_t ids[PrefillTestEngine::kUsed] = {};
        float w[PrefillTestEngine::kUsed] = {};
        eng.call_route_prefill_cached(L, 0, scores.data() + (size_t) t * PrefillTestEngine::kExperts, kBias, ids, w,
                                      tmp_seq.data(), bbuf_seq.data());
        if (L.slot[(size_t) ids[0]] || L.slot[(size_t) ids[1]]) ++flat_displaced;
    }
    require(flat_displaced == kRows, "flat prefill_cache_bias=6.0 must displace cold Top-2 experts");

    // 2. Rank-gated prefill_cache_bias + cache_bias_from_rank=2:
    //    - Top-2 [0..1] strictly unbiased (protects cold Top-2 experts, lower index on ties)
    //    - Tail [2..7] biased by prefill_cache_bias toward VRAM experts, sorted descending by unbiased score
    //    - Weights are exact unbiased softmax over selected ids[0..7]
    eng.set_options(kBias, 256, false, kBias, kRank);
    std::vector<int32_t> expected_ids((size_t) kRows * PrefillTestEngine::kUsed, -1);
    std::vector<float> expected_w((size_t) kRows * PrefillTestEngine::kUsed, 0.f);
    std::vector<int32_t> dec_ids((size_t) kRows * PrefillTestEngine::kUsed, -1);
    std::vector<float> dec_w((size_t) kRows * PrefillTestEngine::kUsed, 0.f);

    int tail_hot_picks = 0;
    for (int t = 0; t < kRows; ++t) {
        const float* sc = scores.data() + (size_t) t * PrefillTestEngine::kExperts;
        int32_t* eid = expected_ids.data() + (size_t) t * PrefillTestEngine::kUsed;
        float* ew = expected_w.data() + (size_t) t * PrefillTestEngine::kUsed;

        // Independent reference calculation
        std::vector<int> order(PrefillTestEngine::kExperts);
        for (int e = 0; e < PrefillTestEngine::kExperts; ++e) order[(size_t) e] = e;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
        eid[0] = order[0];
        eid[1] = order[1];
        require(!L.slot[(size_t) eid[0]] && !L.slot[(size_t) eid[1]],
                "test setup invariant: unbiased Top-2 experts are cold");

        std::vector<int> tail_cand;
        for (int e = 0; e < PrefillTestEngine::kExperts; ++e)
            if (e != eid[0] && e != eid[1]) tail_cand.push_back(e);
        std::stable_sort(tail_cand.begin(), tail_cand.end(), [&](int a, int b) {
            const float sa = sc[a] + (L.slot[(size_t) a] ? kBias : 0.f);
            const float sb = sc[b] + (L.slot[(size_t) b] ? kBias : 0.f);
            return sa > sb;
        });
        for (int k = kRank; k < PrefillTestEngine::kUsed; ++k) eid[k] = tail_cand[(size_t) (k - kRank)];
        std::sort(eid + kRank, eid + PrefillTestEngine::kUsed, [&](int a, int b) {
            return sc[a] != sc[b] ? sc[a] > sc[b] : a < b;
        });
        for (int k = kRank; k < PrefillTestEngine::kUsed; ++k)
            if (L.slot[(size_t) eid[k]]) ++tail_hot_picks;

        float mx = sc[eid[0]], sum = 0.f;
        for (int k = 1; k < PrefillTestEngine::kUsed; ++k) mx = std::max(mx, sc[eid[k]]);
        for (int k = 0; k < PrefillTestEngine::kUsed; ++k) sum += ew[k] = std::exp(sc[eid[k]] - mx);
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int k = 0; k < PrefillTestEngine::kUsed; ++k) ew[k] /= denom;

        // Decode route_cached reference with same rank gating
        eng.call_route_cached(L, 0, sc, dec_ids.data() + (size_t) t * PrefillTestEngine::kUsed,
                              dec_w.data() + (size_t) t * PrefillTestEngine::kUsed, tmp_seq.data());
    }
    require(tail_hot_picks == kRows * (PrefillTestEngine::kUsed - kRank),
            "prefill_cache_bias=6.0 must bias all tail slots [2..7] toward VRAM experts");

    // Verify Row 0 Top-2 tie-breaking explicitly (cold0=1, cold1=9 both 3.5f -> id 1 before 9)
    require(expected_ids[0] == 1 && expected_ids[1] == 9, "Row 0 Top-2 tie-breaking picks lower id first");

    // Verify parallel host route_prefill_cached matches BOTH independent reference and route_cached bit-for-bit!
    Workers workers(8);
    constexpr int kParts = 8;
    std::vector<float> route_tmp((size_t) kParts * 2 * PrefillTestEngine::kExperts, 0.f);
    std::vector<float> bias_tmp((size_t) kParts * PrefillTestEngine::kExperts, 0.f);
    std::vector<int32_t> par_ids((size_t) kRows * PrefillTestEngine::kUsed, -1);
    std::vector<float> par_w((size_t) kRows * PrefillTestEngine::kUsed, 0.f);

    workers.run(kParts, [&](int p) {
        float* tmp = route_tmp.data() + (size_t) p * 2 * PrefillTestEngine::kExperts;
        float* bbuf = bias_tmp.data() + (size_t) p * PrefillTestEngine::kExperts;
        const int end = (int) ((int64_t) kRows * (p + 1) / kParts);
        for (int t = (int) ((int64_t) kRows * p / kParts); t < end; ++t) {
            eng.call_route_prefill_cached(L, 0, scores.data() + (size_t) t * PrefillTestEngine::kExperts, kBias,
                                          par_ids.data() + (size_t) t * PrefillTestEngine::kUsed,
                                          par_w.data() + (size_t) t * PrefillTestEngine::kUsed, tmp, bbuf);
        }
    });

    for (size_t i = 0; i < expected_ids.size(); ++i) {
        require(par_ids[i] == expected_ids[i], "rank-gated route_prefill_cached id mismatch vs reference");
        require(par_w[i] == expected_w[i], "rank-gated route_prefill_cached weight mismatch vs unbiased softmax");
        require(par_ids[i] == dec_ids[i], "rank-gated route_prefill_cached id mismatch vs route_cached");
        require(par_w[i] == dec_w[i], "rank-gated route_prefill_cached weight mismatch vs route_cached");
    }

    // Verify GPU route_rows(..., kGateSoftmaxLogitAdd, ..., /*bias_from_rank=*/2) parity for n = 64 >= kStageRows!
    bool has_gpu = true;
#if !defined(STRATA_GPU_METAL)
    int dev_count = 0;
    has_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
#endif
    if (has_gpu) {
        eng.init_gpu_stream();
        std::vector<float> h_bias(PrefillTestEngine::kExperts, 0.f);
        for (int e = 0; e < PrefillTestEngine::kExperts; ++e)
            if (L.slot[(size_t) e]) h_bias[(size_t) e] = kBias;
        float* d_logits = static_cast<float*>(eng.test_dmalloc((size_t) kRows * PrefillTestEngine::kExperts * sizeof(float)));
        float* d_bias = static_cast<float*>(eng.test_dmalloc(PrefillTestEngine::kExperts * sizeof(float)));
        int32_t* d_ids = static_cast<int32_t*>(eng.test_dmalloc((size_t) kRows * PrefillTestEngine::kUsed * sizeof(int32_t)));
        float* d_w = static_cast<float*>(eng.test_dmalloc((size_t) kRows * PrefillTestEngine::kUsed * sizeof(float)));
        eng.test_h2d(d_logits, scores.data(), (size_t) kRows * PrefillTestEngine::kExperts * sizeof(float));
        eng.test_h2d(d_bias, h_bias.data(), PrefillTestEngine::kExperts * sizeof(float));
        strata::poly::route_rows(d_logits, PrefillTestEngine::kExperts, PrefillTestEngine::kUsed, kRows,
                                 strata::poly::kGateSoftmaxLogitAdd, 1.f, d_bias, nullptr, true, 0.f, d_ids, d_w,
                                 eng.stream(), kRank);
        std::vector<int32_t> gpu_ids((size_t) kRows * PrefillTestEngine::kUsed);
        std::vector<float> gpu_w((size_t) kRows * PrefillTestEngine::kUsed);
        require(cudaMemcpyAsync(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                (cudaStream_t) eng.stream()) == cudaSuccess,
                "rank-gated gpu_ids D2H");
        require(cudaMemcpyAsync(gpu_w.data(), d_w, gpu_w.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                (cudaStream_t) eng.stream()) == cudaSuccess,
                "rank-gated gpu_w D2H");
        require(cudaStreamSynchronize((cudaStream_t) eng.stream()) == cudaSuccess, "rank-gated gpu sync");
        for (size_t i = 0; i < gpu_ids.size(); ++i) {
            require(gpu_ids[i] == expected_ids[i],
                    "GPU route_rows kGateSoftmaxLogitAdd bias_from_rank=2 id mismatch vs host route_prefill_cached");
            require(std::fabs(gpu_w[i] - expected_w[i]) < 1e-4f,
                    "GPU route_rows kGateSoftmaxLogitAdd bias_from_rank=2 weight mismatch vs host route_prefill_cached");
        }
    }

    std::printf("  [PASS] test_prefill_bias_rank_gated_seam\n");
}

void test_pbias_disables_blind_ahead_and_cross_layer_prefetch() {
    PrefillTestEngine eng;
    eng.set_stage_ahead(256);
    eng.set_options(/*pf_bias=*/1.0f, /*pf_max=*/2048, /*pf_prefetch=*/true);

    // 1. Short/medium pbias-active read in [stage_ahead, prefill_cache_bias_max] (e.g. 384 or 1024 tokens):
    //    even when shared_ahead_ is true in layer-major read(), moe_rows_ahead() MUST remain false so
    //    plan_ahead() never blindly stages cold experts before biased routing, and cross-layer cold prefetch
    //    MUST stay off so F_RDADVISE does not pull avoided cold experts into page cache.
    eng.set_prefill_scope(384);
    eng.set_shared_ahead(false);
    require(eng.check_active(384), "384-tok scope <= 2048 must activate pbias");
    require(!eng.check_moe_rows_ahead(384), "pbias-active single-pack read must not stage ahead");
    require(!eng.check_read_cross_layer_prefetch(384), "pbias-active read must skip speculative cross-layer prefetch");

    eng.set_prefill_scope(1024);
    eng.set_shared_ahead(true);
    require(eng.check_active(512), "512-tok pack within 1024 scope <= 2048 must activate pbias");
    require(!eng.check_moe_rows_ahead(512), "pbias-active multi-pack read must not force ahead via shared_ahead_");
    require(!eng.check_read_cross_layer_prefetch(1024),
            "pbias-active multi-pack read must skip speculative cross-layer prefetch");

    // 2. Long cold read (> prefill_cache_bias_max): pbias is inactive -> BOTH ahead + cross-layer prefetch active.
    eng.set_prefill_scope(4096);
    eng.set_shared_ahead(true);
    require(!eng.check_active(512), "scope 4096 > 2048 must deactivate pbias");
    require(eng.check_moe_rows_ahead(512), "long cold read (> max) must enable ahead + shared_ahead_ reuse");
    require(eng.check_read_cross_layer_prefetch(4096),
            "long cold read (> max) with --prefill-prefetch must enable cross-layer prefetch");

    // 3. --prefill-cache-bias 0 with --prefill-prefetch: pbias inactive -> ahead + cross-layer prefetch active;
    //    host_pages_dropped_ or --prefill-prefetch off still disables cross-layer prefetch.
    eng.set_options(/*pf_bias=*/0.f, /*pf_max=*/2048, /*pf_prefetch=*/true);
    eng.set_prefill_scope(1024);
    require(eng.check_moe_rows_ahead(512), "unbiased multi-pack read must enable ahead");
    require(eng.check_read_cross_layer_prefetch(1024), "unbiased read with --prefill-prefetch must enable cross-layer prefetch");
    eng.set_host_pages_dropped(true);
    require(!eng.check_read_cross_layer_prefetch(1024), "host_pages_dropped_ must disable cross-layer prefetch");
    eng.set_host_pages_dropped(false);
    eng.set_options(/*pf_bias=*/0.f, /*pf_max=*/2048, /*pf_prefetch=*/false);
    require(!eng.check_read_cross_layer_prefetch(1024), "--prefill-prefetch off must disable cross-layer prefetch");

    std::printf("  [PASS] test_pbias_disables_blind_ahead_and_cross_layer_prefetch\n");
}

void test_metal_auto_sme_prefill_gating() {
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    // 1. Env parsing: unset / "auto" enables auto_mode (share=0.15) ONLY on FEAT_SME hardware;
    //    "0" always off; "1" / "<float>" forced non-auto mode even on non-SME CPUs.
    const auto m4_def = PrefillTestEngine::test_parse_sme(nullptr, /*has_sme=*/true);
    require(m4_def.enabled && m4_def.auto_mode && std::fabs(m4_def.share - 0.15f) < 1e-6f,
            "unset STRATA_METAL_SME_PREFILL on FEAT_SME=1 must enable auto mode with share=0.15");
    const auto m4_auto = PrefillTestEngine::test_parse_sme("auto", /*has_sme=*/true);
    require(m4_auto.enabled && m4_auto.auto_mode && std::fabs(m4_auto.share - 0.15f) < 1e-6f,
            "STRATA_METAL_SME_PREFILL=auto on FEAT_SME=1 must enable auto mode with share=0.15");
    const auto m3_def = PrefillTestEngine::test_parse_sme(nullptr, /*has_sme=*/false);
    require(!m3_def.enabled && !m3_def.auto_mode, "unset STRATA_METAL_SME_PREFILL on M1-M3 must stay OFF");
    const auto m3_auto = PrefillTestEngine::test_parse_sme("auto", /*has_sme=*/false);
    require(!m3_auto.enabled && !m3_auto.auto_mode, "auto on M1-M3 (FEAT_SME=0) must stay OFF");
    const auto off = PrefillTestEngine::test_parse_sme("0", /*has_sme=*/true);
    require(!off.enabled, "STRATA_METAL_SME_PREFILL=0 must force OFF even on M4");
    const auto forced = PrefillTestEngine::test_parse_sme("0.25", /*has_sme=*/true);
    require(forced.enabled && !forced.auto_mode && std::fabs(forced.share - 0.25f) < 1e-6f,
            "STRATA_METAL_SME_PREFILL=0.25 must force non-auto mode with share=0.25");
    const auto forced1 = PrefillTestEngine::test_parse_sme("1", /*has_sme=*/false);
    require(forced1.enabled && !forced1.auto_mode && std::fabs(forced1.share - 0.25f) < 1e-6f,
            "STRATA_METAL_SME_PREFILL=1 must force non-auto mode");

    // 2. Per-request gating in auto mode: ON for <= 1024 pbias-active !ahead (n >= 24), OFF for 4.2K ahead / > 1024.
    PrefillTestEngine eng;
    eng.set_options(/*pf_bias=*/1.0f, /*pf_max=*/2048, /*pf_prefetch=*/true);
    eng.set_stage_ahead(1024);

    // 406-tok pbias increment -> auto ON
    eng.set_prefill_scope(406);
    require(eng.test_sme_eligible(m4_auto, /*n=*/405, /*pbias=*/true, /*ahead=*/false),
            "auto SME must activate for 406-tok pbias !ahead prefill");
    // 26-tok pbias probe (n=25 >= 24) -> auto ON
    eng.set_prefill_scope(26);
    require(eng.test_sme_eligible(m4_auto, /*n=*/25, /*pbias=*/true, /*ahead=*/false),
            "auto SME must allow n=25 >= 24 pbias !ahead prefill");
    require(!eng.test_sme_eligible(m4_auto, /*n=*/23, /*pbias=*/true, /*ahead=*/false),
            "auto SME must not activate below n=24");
    // Exact 1024 boundary ON, 1025 OFF
    eng.set_prefill_scope(1024);
    require(eng.test_sme_eligible(m4_auto, /*n=*/512, /*pbias=*/true, /*ahead=*/false),
            "auto SME must activate at prefill_request_tokens_ == 1024");
    eng.set_prefill_scope(1025);
    require(!eng.test_sme_eligible(m4_auto, /*n=*/512, /*pbias=*/true, /*ahead=*/false),
            "auto SME must NOT activate above 1024 tokens");
    // 4,262-tok cold prefill (ahead=true, pbias=false) -> auto OFF, forced 0.25 ON
    eng.set_prefill_scope(4262);
    require(!eng.test_sme_eligible(m4_auto, /*n=*/512, /*pbias=*/false, /*ahead=*/true),
            "auto SME must NOT activate on 4,262-tok cold ahead prefill");
    require(eng.test_sme_eligible(forced, /*n=*/512, /*pbias=*/false, /*ahead=*/true),
            "forced STRATA_METAL_SME_PREFILL=0.25 must still activate on 4,262-tok prefill");
    // pbias=false or ahead=true -> auto OFF; STRATA_METAL_SME_PREFILL=0 -> always OFF
    eng.set_prefill_scope(406);
    require(!eng.test_sme_eligible(m4_auto, /*n=*/405, /*pbias=*/false, /*ahead=*/false),
            "auto SME must require pbias=true");
    require(!eng.test_sme_eligible(m4_auto, /*n=*/405, /*pbias=*/true, /*ahead=*/true),
            "auto SME must require ahead=false");
    require(!eng.test_sme_eligible(off, /*n=*/405, /*pbias=*/true, /*ahead=*/false),
            "STRATA_METAL_SME_PREFILL=0 must always stay OFF");
    require(!eng.test_sme_eligible(m3_def, /*n=*/405, /*pbias=*/true, /*ahead=*/false),
            "non-SME CPU (FEAT_SME=0) must always stay OFF");

    std::printf("  [PASS] test_metal_auto_sme_prefill_gating\n");
#endif
}

void test_adaptive_swap_trade_cap() {
    constexpr uint64_t MiB = uint64_t(1) << 20;

    // Default opt-in invariant: swap_adaptive must default OFF.
    require(!strata::poly::Options{}.swap_adaptive, "Options::swap_adaptive must default to false");

    // Non-positive base_cap always yields 0.
    require(Engine::adaptive_swap_trade_cap(0, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap=0 must return 0");
    require(Engine::adaptive_swap_trade_cap(-4, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap<0 must return 0");

    // Unavailable host RAM (nullopt): conservative cap min(base_cap, 8), minus in_flight.
    require(Engine::adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 0) == 8, "nullopt cap with base=64");
    require(Engine::adaptive_swap_trade_cap(4, std::nullopt, 1024 * MiB, 0) == 4, "nullopt cap respects smaller base");
    require(Engine::adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 5) == 3, "nullopt subtracts in_flight");
    require(Engine::adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 8) == 0, "nullopt saturated at 0");
    require(Engine::adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 12) == 0, "nullopt clamps over-cap in_flight");

    // Standard 16 GB floor (min_free_bytes = 1024 MiB -> floor=1024, soft_mid=1792, soft_hi=2560 MiB).
    const uint64_t f1024 = 1024 * MiB;
    require(Engine::adaptive_swap_trade_cap(64, uint64_t(0), f1024, 0) == 0, "avail=0 < floor -> 0");
    require(Engine::adaptive_swap_trade_cap(64, 512 * MiB, f1024, 0) == 0, "avail=512 MiB < floor -> 0");
    require(Engine::adaptive_swap_trade_cap(64, 1024 * MiB - 1, f1024, 0) == 0, "avail=floor-1 -> 0");
    require(Engine::adaptive_swap_trade_cap(64, 1024 * MiB, f1024, 0) == 2, "avail==floor -> 2");
    require(Engine::adaptive_swap_trade_cap(64, 1792 * MiB - 1, f1024, 0) == 2, "avail==soft_mid-1 -> 2");
    require(Engine::adaptive_swap_trade_cap(1, 1500 * MiB, f1024, 0) == 1, "mid respects base_cap=1");
    require(Engine::adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 1) == 1, "mid subtracts in_flight=1");
    require(Engine::adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 2) == 0, "mid saturates at in_flight=2");
    require(Engine::adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 10) == 0, "mid clamps in_flight>cap");
    require(Engine::adaptive_swap_trade_cap(64, 1792 * MiB, f1024, 0) == 6, "avail==soft_mid -> 6");
    require(Engine::adaptive_swap_trade_cap(64, 2560 * MiB - 1, f1024, 0) == 6, "avail==soft_hi-1 -> 6");
    require(Engine::adaptive_swap_trade_cap(4, 2048 * MiB, f1024, 0) == 4, "hi respects base_cap=4");
    require(Engine::adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 2) == 4, "hi subtracts in_flight=2");
    require(Engine::adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 6) == 0, "hi saturates at in_flight=6");
    require(Engine::adaptive_swap_trade_cap(64, 2560 * MiB, f1024, 0) == 64, "avail==soft_hi -> base_cap");
    require(Engine::adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 0) == 64, "avail=8 GiB -> base_cap");
    require(Engine::adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 10) == 54, "plentiful subtracts in_flight");
    require(Engine::adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 64) == 0, "plentiful saturates at base_cap");
    require(Engine::adaptive_swap_trade_cap(64, 8192 * MiB, f1024, -3) == 64, "negative in_flight treated as 0");

    // Larger min_free_bytes scales thresholds: min_free=2560 MiB -> floor=2560, soft_mid=3840, soft_hi=5120 MiB.
    const uint64_t f2560 = 2560 * MiB;
    require(Engine::adaptive_swap_trade_cap(64, 2560 * MiB - 1, f2560, 0) == 0, "scaled floor-1 -> 0");
    require(Engine::adaptive_swap_trade_cap(64, 2560 * MiB, f2560, 0) == 2, "scaled floor -> 2");
    require(Engine::adaptive_swap_trade_cap(64, 3840 * MiB - 1, f2560, 0) == 2, "scaled soft_mid-1 -> 2");
    require(Engine::adaptive_swap_trade_cap(64, 3840 * MiB, f2560, 0) == 6, "scaled soft_mid -> 6");
    require(Engine::adaptive_swap_trade_cap(64, 5120 * MiB - 1, f2560, 0) == 6, "scaled soft_hi-1 -> 6");
    require(Engine::adaptive_swap_trade_cap(64, 5120 * MiB, f2560, 0) == 64, "scaled soft_hi -> base_cap");

    // Zero min_free_bytes still enforces minimum floors (1024 / 1792 / 2560 MiB).
    require(Engine::adaptive_swap_trade_cap(64, 1024 * MiB - 1, 0, 0) == 0, "min_free=0 enforces 1024 MiB floor");
    require(Engine::adaptive_swap_trade_cap(64, 1792 * MiB, 0, 0) == 6, "min_free=0 enforces 1792 MiB soft_mid");
    require(Engine::adaptive_swap_trade_cap(64, 2560 * MiB, 0, 0) == 64, "min_free=0 enforces 2560 MiB soft_hi");

    // Saturating arithmetic safety for huge min_free_bytes.
    require(Engine::adaptive_swap_trade_cap(64, UINT64_MAX - 1, UINT64_MAX, 0) == 0, "huge floor saturates cleanly");
    require(Engine::adaptive_swap_trade_cap(64, UINT64_MAX, UINT64_MAX, 0) == 64, "huge avail==UINT64_MAX -> base_cap");

    std::printf("  [PASS] test_adaptive_swap_trade_cap\n");
}

void test_auto_sme_never_steals_hot_and_cold_thresholds() {
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    PrefillTestEngine eng;
    Layer& L = eng.layer_mut(0);
    // Use real Metal device buffers for cached hot experts so gpu::host_view(L.slot[e]) != nullptr,
    // proving auto_mode skips L.slot[e] on principle (not because host_view was null!).
    void* dev_slot = eng.test_dmalloc(64);
    for (int e = 0; e < 8; ++e) L.slot[(size_t) e] = static_cast<uint8_t*>(dev_slot);

    std::vector<int> counts((size_t) PrefillTestEngine::kExperts, 0);
    // Hot VRAM experts 0..7 have huge row counts (50 each -> 400 rows).
    for (int e = 0; e < 8; ++e) counts[(size_t) e] = 50;
    // RAM-resident cold experts: e=10 (count=1, skipped), e=11 (count=2, picked!), e=12 (count=3, picked!).
    counts[10] = 1;
    counts[11] = 2;
    counts[12] = 3;
    // Disk-only cold experts: e=20 (count=2, skipped), e=21 (count=3, skipped), e=22 (count=4, picked!), e=23 (count=10, picked!).
    counts[20] = 2;
    counts[21] = 3;
    counts[22] = 4;
    counts[23] = 10;
    // Add 20 more disk-only cold experts with count=5 to exercise disk_row_cap & disk_exp_cap.
    for (int e = 30; e < 50; ++e) counts[(size_t) e] = 5;

    eng.setup_sme_select_fixture(0, counts, {10, 11, 12});

    const auto auto_cfg = PrefillTestEngine::test_parse_sme("auto", /*has_sme=*/true);
    // rr = 1376 (172 * 8) -> target_rows = 206, disk_row_cap = 103, disk_exp_cap = 16.
    const int picked_rows = eng.call_select_sme(0, auto_cfg, /*rr=*/1376, /*n_ahead=*/0);
    const auto& on_sme = eng.get_on_sme();
    const auto& exps = eng.get_sme_experts();
    require(picked_rows > 0, "auto SME must pick eligible cold experts");
    // 1. NEVER steal VRAM-cached hot experts 0..7!
    for (int e = 0; e < 8; ++e) {
        require(on_sme[(size_t) e] == 0, "auto SME MUST NEVER steal VRAM-cached hot expert L.slot[e]");
    }
    // 2. RAM-resident cold experts: e=10 (count=1) skipped, e=11 (count=2) & e=12 (count=3) picked FIRST!
    require(on_sme[10] == 0, "RAM cold count=1 skipped under default auto min_rows");
    require(on_sme[11] == 1 && on_sme[12] == 1, "RAM cold count=2,3 must be selected in auto mode");
    require(exps.size() >= 2 && exps[0] == 12 && exps[1] == 11,
            "RAM cold experts must be prioritized before disk-only cold experts, largest count first");
    // 3. Disk-only cold experts: count=2,3 skipped; count=4,10 eligible; capped by disk_row_cap (103) and <= 16 experts!
    require(on_sme[20] == 0 && on_sme[21] == 0, "disk-only cold experts with count < 4 must be skipped");
    require(on_sme[23] == 1, "disk-only cold expert with count=10 must be selected");
    int disk_exps_picked = 0;
    int disk_rows_picked = 0;
    for (int32_t e : exps) {
        if (e != 11 && e != 12) {
            ++disk_exps_picked;
            disk_rows_picked += counts[(size_t) e];
        }
    }
    require(disk_exps_picked <= 16, "auto SME must cap disk-only cold experts <= 16 per layer");
    require(disk_rows_picked <= 103 + 10, "auto SME must bound disk-only cold rows by target_rows/2");

    // 4. When ONLY hot VRAM experts have rows, auto_mode picks ZERO experts (never falls back to stealing VRAM!).
    std::vector<int> hot_only((size_t) PrefillTestEngine::kExperts, 0);
    for (int e = 0; e < 8; ++e) hot_only[(size_t) e] = 60;
    eng.setup_sme_select_fixture(0, hot_only, {});
    require(eng.call_select_sme(0, auto_cfg, /*rr=*/480, /*n_ahead=*/0) == 0 && eng.get_sme_experts().empty(),
            "auto SME must select 0 experts when only VRAM-cached experts have rows");

    // 5. Explicit forced STRATA_METAL_SME_PREFILL=0.25 keeps existing behavior (can pick hot VRAM experts).
    const auto forced_cfg = PrefillTestEngine::test_parse_sme("0.25", /*has_sme=*/true);
    require(eng.call_select_sme(0, forced_cfg, /*rr=*/480, /*n_ahead=*/0) > 0,
            "forced non-auto SME must preserve existing ability to pick high-row hot experts");

    std::printf("  [PASS] test_auto_sme_never_steals_hot_and_cold_thresholds\n");
#endif
}

void test_pbias_prefill_skip_weight_and_tail_renorm() {
    PrefillTestEngine eng;
    Layer& L = eng.layer_mut(0);
    uint8_t dummy_slot = 1;
    // Mark experts 0, 2, 4 as VRAM-cached; odd experts & >= 6 are cold.
    L.slot[0] = &dummy_slot;
    L.slot[2] = &dummy_slot;
    L.slot[4] = &dummy_slot;

    // 1. skip_weight == 0 -> byte-identical no-op.
    {
        eng.set_skip_weight(0.f, /*renorm=*/true, /*from_rank=*/2);
        std::vector<int32_t> ids = {1, 3, 2, 5, 4, 7, 9, 11};
        std::vector<float> w = {0.01f, 0.01f, 0.02f, 0.50f, 0.01f, 0.40f, 0.03f, 0.02f};
        const auto ids_orig = ids;
        const auto w_orig = w;
        require(eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data()) == 0,
                "skip_weight == 0 must prune 0 experts");
        require(ids == ids_orig && w == w_orig, "skip_weight == 0 must leave ids and weights byte-identical");
    }

    // 2. skip_weight == 0.05, cache_bias_from_rank == 2, tail_renorm == true:
    //    - ranks 0, 1 (cold ids 1, 3) have rel 0.01 < 0.05 -> PROTECTED (Top-2 NEVER dropped!)
    //    - rank 2 (cached id 2) has rel 0.02 < 0.05 -> KEPT (VRAM-cached never dropped!)
    //    - rank 3 (cold id 5) has rel 0.50 >= 0.05 -> KEPT
    //    - rank 4 (cached id 4) has rel 0.01 < 0.05 -> KEPT (VRAM-cached!)
    //    - rank 5 (cold id 7) has rel 0.40 >= 0.05 -> KEPT
    //    - ranks 6, 7 (cold ids 9, 11) have rel 0.03, 0.02 < 0.05 -> DROPPED (-1, 0.f)!
    //    - Kept weight sum before renorm = 0.95 -> renormalized back to 1.00!
    {
        eng.set_skip_weight(0.05f, /*renorm=*/true, /*from_rank=*/2);
        std::vector<int32_t> ids = {1, 3, 2, 5, 4, 7, 9, 11};
        std::vector<float> w = {0.01f, 0.01f, 0.02f, 0.50f, 0.01f, 0.40f, 0.03f, 0.02f};
        const int64_t dropped = eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data());
        require(dropped == 2, "must drop exactly 2 low-weight cold tail experts at ranks 6, 7");
        require(ids[0] == 1 && ids[1] == 3, "Top-2 cold experts must NEVER be dropped even when rel < skip_weight");
        require(ids[2] == 2 && ids[4] == 4, "VRAM-cached experts must NEVER be dropped");
        require(ids[3] == 5 && ids[5] == 7, "high-weight cold experts >= skip_weight must be kept");
        require(ids[6] == -1 && ids[7] == -1 && w[6] == 0.f && w[7] == 0.f,
                "dropped tail cold experts must become id=-1, w=0.f");
        float sum = 0.f;
        for (float v : w) sum += v;
        require(std::fabs(sum - 1.0f) < 1e-5f, "tail_renorm must preserve original total weight sum");
        require(std::fabs(w[3] - (0.50f / 0.95f)) < 1e-5f, "tail_renorm must scale kept weights proportionally");
    }

    // 3. tail_renorm == false: drops same 2 slots without rescaling kept weights.
    {
        eng.set_skip_weight(0.05f, /*renorm=*/false, /*from_rank=*/2);
        std::vector<int32_t> ids = {1, 3, 2, 5, 4, 7, 9, 11};
        std::vector<float> w = {0.01f, 0.01f, 0.02f, 0.50f, 0.01f, 0.40f, 0.03f, 0.02f};
        const int64_t dropped = eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data());
        require(dropped == 2 && ids[6] == -1 && ids[7] == -1, "tail_renorm=false still drops cold tail picks");
        require(std::fabs(w[3] - 0.50f) < 1e-6f && std::fabs(w[5] - 0.40f) < 1e-6f,
                "tail_renorm=false must leave kept weights unscaled");
    }

    // 4. cache_bias_from_rank == 0 still enforces Top-2 protection (min_rank = max(2, 0) = 2),
    //    and cache_bias_from_rank == 4 protects ranks 0..3.
    {
        eng.set_skip_weight(0.99f, /*renorm=*/true, /*from_rank=*/0);
        std::vector<int32_t> ids = {1, 3, 5, 7, 9, 11, 13, 15};
        std::vector<float> w = {0.20f, 0.20f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        const int64_t dropped = eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data());
        require(dropped == 6 && ids[0] == 1 && ids[1] == 3,
                "from_rank=0 must still protect Top-2 and never drop all experts of a token");
        require(std::fabs((w[0] + w[1]) - 1.0f) < 1e-5f, "Top-2 remaining weights must renorm to 1.0");

        eng.set_skip_weight(0.99f, /*renorm=*/true, /*from_rank=*/4);
        ids = {1, 3, 5, 7, 9, 11, 13, 15};
        w = {0.20f, 0.20f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        require(eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data()) == 4 &&
                    ids[0] == 1 && ids[1] == 3 && ids[2] == 5 && ids[3] == 7,
                "from_rank=4 must protect ranks 0..3");
    }

    // 5. expert_route_scale(il) (e.g. Gemma 4 escale): relative weight & renorm use pre-scale probabilities!
    {
        eng.mock_route_scale.assign((size_t) PrefillTestEngine::kExperts, 1.f);
        eng.mock_route_scale[9] = 10.f;  // raw prob = 0.20 / 10 = 0.02 < 0.05 -> must be dropped despite scaled w=0.20!
        eng.set_skip_weight(0.05f, /*renorm=*/true, /*from_rank=*/2);
        std::vector<int32_t> ids = {0, 2, 4, 5, 7, 11, 13, 9};
        std::vector<float> w = {0.30f, 0.20f, 0.15f, 0.10f, 0.10f, 0.07f, 0.06f, 0.20f};
        // Pre-scale sum = 0.98 + 0.02 = 1.00; id=9 has rel 0.02 < 0.05 -> dropped; ratio = 1.00 / 0.98.
        const int64_t dropped = eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data());
        require(dropped == 1 && ids[7] == -1 && w[7] == 0.f,
                "expert_route_scale must evaluate relative weight on pre-scale probabilities");
        require(std::fabs(w[0] - (0.30f / 0.98f)) < 1e-5f,
                "tail_renorm with expert_route_scale must scale by pre-scale w_orig / w_kept");
        eng.mock_route_scale.clear();
    }

    std::printf("  [PASS] test_pbias_prefill_skip_weight_and_tail_renorm\n");
}

void test_metal_ring_disables_legacy_spare() {
    // Auto cpu_share (< 0) under Metal metal_ring must disable legacy scalar `spare` CPU split.
    require(!PrefillTestEngine::check_spare_cpu(/*sme=*/false, /*ahead=*/false, /*cpu_share=*/-1.f,
                                                /*all_cached=*/false, /*metal_ring=*/true),
            "metal_ring with auto cpu_share (< 0) must disable legacy scalar spare");
    // Explicit user --cpu-share > 0 is still honored under metal_ring.
    require(PrefillTestEngine::check_spare_cpu(/*sme=*/false, /*ahead=*/false, /*cpu_share=*/0.25f,
                                               /*all_cached=*/false, /*metal_ring=*/true),
            "metal_ring must still honor explicit --cpu-share > 0");
    // Non-metal_ring keeps auto cpu_share (< 0) enabled as before.
    require(PrefillTestEngine::check_spare_cpu(/*sme=*/false, /*ahead=*/false, /*cpu_share=*/-1.f,
                                               /*all_cached=*/false, /*metal_ring=*/false),
            "non-metal_ring must preserve existing auto spare behavior");
    // Existing guards stay intact.
    require(!PrefillTestEngine::check_spare_cpu(true, false, 0.25f, false, false), "sme_eligible disables spare");
    require(!PrefillTestEngine::check_spare_cpu(false, true, 0.25f, false, false), "ahead disables spare");
    require(!PrefillTestEngine::check_spare_cpu(false, false, 0.f, false, false), "cpu_share=0 disables spare");
    require(!PrefillTestEngine::check_spare_cpu(false, false, 0.25f, true, false), "all_cached disables spare");
    std::printf("  [PASS] test_metal_ring_disables_legacy_spare\n");
}

void test_metal_stage_sort_and_stagers() {
#if defined(STRATA_GPU_METAL)
    // 1. Env parsers: valid defaults/values + invalid throw
    require(!PrefillTestEngine::test_parse_stage_sort(nullptr), "unset STAGE_SORT -> false");
    require(!PrefillTestEngine::test_parse_stage_sort(""), "empty STAGE_SORT -> false");
    require(!PrefillTestEngine::test_parse_stage_sort("0"), "STAGE_SORT=0 -> false");
    require(!PrefillTestEngine::test_parse_stage_sort("off"), "STAGE_SORT=off -> false");
    require(!PrefillTestEngine::test_parse_stage_sort("FALSE"), "STAGE_SORT=FALSE -> false");
    require(PrefillTestEngine::test_parse_stage_sort("1"), "STAGE_SORT=1 -> true");
    require(PrefillTestEngine::test_parse_stage_sort("on"), "STAGE_SORT=on -> true");
    require(PrefillTestEngine::test_parse_stage_sort("True"), "STAGE_SORT=True -> true");
    for (const char* bad : {"2", "-1", "yes", "abc"}) {
        bool threw = false;
        try { (void) PrefillTestEngine::test_parse_stage_sort(bad); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "invalid STRATA_METAL_STAGE_SORT must throw");
    }

    require(PrefillTestEngine::test_parse_stagers(nullptr) == 4, "unset STAGERS -> 4");
    require(PrefillTestEngine::test_parse_stagers("") == 4, "empty STAGERS -> 4");
    require(PrefillTestEngine::test_parse_stagers("1") == 1, "STAGERS=1 -> 1");
    require(PrefillTestEngine::test_parse_stagers("8") == 8, "STAGERS=8 -> 8");
    require(PrefillTestEngine::test_parse_stagers("16") == 16, "STAGERS=16 -> 16");
    for (const char* bad : {"0", "-1", "17", "100", "abc", "4x"}) {
        bool threw = false;
        try { (void) PrefillTestEngine::test_parse_stagers(bad); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "invalid STRATA_METAL_STAGERS must throw");
    }

    // 2. Bit-identical staging output: unsorted vs sorted across m=0, m=1, random order + duplicate expert IDs,
    //    with 1, 4, and 8 worker threads!
    PrefillTestEngine eng;
    Layer& L = eng.layer_mut(0);
    L.gu_bytes = 512;
    L.u_bytes = 512;
    L.d_bytes = 768;
    L.gu_stride = 512;
    L.u_stride = 512;
    L.gu_step = 1024;
    std::vector<uint8_t> gate_mem((size_t) PrefillTestEngine::kExperts * L.gu_stride);
    std::vector<uint8_t> up_mem((size_t) PrefillTestEngine::kExperts * L.u_stride);
    std::vector<uint8_t> down_mem((size_t) PrefillTestEngine::kExperts * L.d_bytes);
    for (size_t i = 0; i < gate_mem.size(); ++i) gate_mem[i] = (uint8_t) ((i * 131 + 17) & 0xFF);
    for (size_t i = 0; i < up_mem.size(); ++i) up_mem[i] = (uint8_t) ((i * 73 + 53) & 0xFF);
    for (size_t i = 0; i < down_mem.size(); ++i) down_mem[i] = (uint8_t) ((i * 29 + 97) & 0xFF);
    L.exp_gate = gate_mem.data();
    L.exp_up = up_mem.data();
    L.exp_down = down_mem.data();

    const std::vector<std::vector<int32_t>> cases = {
        {},
        {7},
        {31, 3, 19, 0, 63, 12, 3, 45, 7, 19, 2, 58},   // unsorted + duplicate expert IDs (3, 19)
    };
    for (int n_th : {1, 4, 8}) {
        Workers pool(n_th);
        for (const auto& ex : cases) {
            const int m = (int) ex.size();
            const size_t down_at = (((size_t) m * L.gu_step) + 255) / 256 * 256;
            const size_t buf_sz = down_at + (size_t) m * L.d_bytes + strata::poly::kTail;
            std::vector<uint8_t> ref(buf_sz, 0xCC), sorted(buf_sz, 0xCC);
            eng.set_metal_stage_sort(false);
            eng.call_metal_stage_copy(L, 0, ex.data(), m, ref.data(), pool);
            eng.set_metal_stage_sort(true);
            eng.call_metal_stage_copy(L, 0, ex.data(), m, sorted.data(), pool);
            require(ref == sorted, "STRATA_METAL_STAGE_SORT=1 must produce bit-identical staged buffer");
            // Tail kTail zero padding check
            for (size_t z = down_at + (size_t) m * L.d_bytes; z < buf_sz; ++z) {
                require(sorted[z] == 0, "kTail padding after staged down matrices must be zeroed");
            }
        }
    }
    std::printf("  [PASS] test_metal_stage_sort_and_stagers\n");
#endif
}

void test_long_prefill_bias_max_and_prefill_skip_weight() {
    PrefillTestEngine eng;
    Layer& L = eng.layer_mut(0);
    uint8_t dummy_slot = 1;
    L.slot[0] = &dummy_slot;
    L.slot[2] = &dummy_slot;

    // 1. --prefill-cache-bias-max 0 (unlimited) and 1048576
    eng.set_options(/*pf_bias=*/1.0f, /*pf_max=*/0, /*pf_prefetch=*/false);
    eng.set_prefill_scope(100000);
    require(eng.check_active(512), "prefill_cache_bias_max=0 must activate pbias for unlimited unread tokens");
    eng.set_prefill_scope(0);
    require(!eng.check_active(512), "prefill_scope=0 must still keep pbias inactive even when max=0");

    eng.set_options(/*pf_bias=*/1.0f, /*pf_max=*/Engine::kPrefillBiasMaxTokens, /*pf_prefetch=*/false);
    eng.set_prefill_scope(Engine::kPrefillBiasMaxTokens);
    require(eng.check_active(512), "scope == 1048576 with max=1048576 must activate pbias");
    eng.set_prefill_scope(Engine::kPrefillBiasMaxTokens + 1);
    require(!eng.check_active(512), "scope == 1048577 with max=1048576 must deactivate pbias");

    // 2. effective_prefill_skip_weight(pbias):
    //    -1 (default) inherits skip_weight ONLY when pbias==true;
    //    0 disables prefill pruning even when pbias==true and skip_weight > 0;
    //    >0 enables prefill pruning on ALL batched prefills (pbias==true AND pbias==false).
    eng.set_skip_weight(/*sw=*/0.05f, /*renorm=*/true, /*from_rank=*/2, /*pf_sw=*/-1.f);
    require(std::fabs(eng.check_effective_prefill_skip_weight(true) - 0.05f) < 1e-6f,
            "default prefill_skip_weight=-1 must inherit skip_weight when pbias active");
    require(eng.check_effective_prefill_skip_weight(false) == 0.f,
            "default prefill_skip_weight=-1 must stay 0 on unbiased long prefill (byte-identical)");

    eng.set_skip_weight(/*sw=*/0.05f, /*renorm=*/true, /*from_rank=*/2, /*pf_sw=*/0.f);
    require(eng.check_effective_prefill_skip_weight(true) == 0.f &&
                eng.check_effective_prefill_skip_weight(false) == 0.f,
            "prefill_skip_weight=0 must disable prefill pruning even when skip_weight > 0");

    eng.set_skip_weight(/*sw=*/0.f, /*renorm=*/true, /*from_rank=*/2, /*pf_sw=*/0.04f);
    require(std::fabs(eng.check_effective_prefill_skip_weight(true) - 0.04f) < 1e-6f &&
                std::fabs(eng.check_effective_prefill_skip_weight(false) - 0.04f) < 1e-6f,
            "explicit prefill_skip_weight > 0 must activate on both pbias and long unbiased prefills");

    // Explicit threshold passed into prune_prefill_tail_cold works even when opt_.skip_weight == 0!
    std::vector<int32_t> ids = {1, 3, 0, 5, 2, 7, 9, 11};
    std::vector<float> w = {0.01f, 0.01f, 0.02f, 0.50f, 0.01f, 0.40f, 0.03f, 0.02f};
    const int64_t dropped = eng.call_prune_prefill_tail_cold(0, 1, ids.data(), w.data(), 0.04f);
    require(dropped == 2 && ids[0] == 1 && ids[1] == 3 && ids[2] == 0 && ids[4] == 2 &&
                ids[6] == -1 && ids[7] == -1 && w[6] == 0.f && w[7] == 0.f,
            "prune_prefill_tail_cold(threshold=0.04) must prune tail cold picks while protecting Top-2 & VRAM");
    float sum = 0.f;
    for (float v : w) sum += v;
    require(std::fabs(sum - 1.0f) < 1e-5f, "tail_renorm must preserve total weight sum with prefill_skip_weight");
    std::printf("  [PASS] test_long_prefill_bias_max_and_prefill_skip_weight\n");
}

void test_metal_sme_long_prefill() {
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    // 1. Env parsing
    const auto def_cfg = PrefillTestEngine::test_parse_sme(nullptr, /*has_sme=*/true);
    require(def_cfg.enabled && def_cfg.auto_mode && !def_cfg.long_prefill, "default SME_LONG must be false");
    const auto lng_cfg = PrefillTestEngine::test_parse_sme(nullptr, /*has_sme=*/true, nullptr, nullptr, nullptr, "1");
    require(lng_cfg.enabled && lng_cfg.auto_mode && lng_cfg.long_prefill, "SME_LONG=1 on M4 must enable long_prefill");
    const auto lng_off_sme0 = PrefillTestEngine::test_parse_sme("0", /*has_sme=*/true, nullptr, nullptr, nullptr, "1");
    require(!lng_off_sme0.enabled, "STRATA_METAL_SME_PREFILL=0 must override STRATA_METAL_SME_LONG=1");
    const auto lng_m3 = PrefillTestEngine::test_parse_sme(nullptr, /*has_sme=*/false, nullptr, nullptr, nullptr, "1");
    require(!lng_m3.enabled, "non-SME M1-M3 must stay OFF even with STRATA_METAL_SME_LONG=1");
    bool threw = false;
    try { (void) PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "2"); }
    catch (const std::runtime_error&) { threw = true; }
    require(threw, "invalid STRATA_METAL_SME_LONG must throw");

    // 2. Eligibility for long prefills (n >= 64, including ahead==true & scope > 1024)
    PrefillTestEngine eng;
    eng.set_prefill_scope(10000);
    // Default (long_prefill=false): long unbiased / ahead prefill stays ineligible
    require(!eng.test_sme_eligible(def_cfg, /*n=*/256, /*pbias=*/false, /*ahead=*/true, /*IQ3_XXS=*/18),
            "default auto-SME must stay off for 10K ahead prefill");
    // SME_LONG=1: eligible for n >= 64 (incl. IQ3_XXS = 18, ahead = true, pbias = false)
    require(eng.test_sme_eligible(lng_cfg, /*n=*/64, /*pbias=*/false, /*ahead=*/true, /*IQ3_XXS=*/18),
            "SME_LONG=1 must activate at n=64 on IQ3_XXS ahead prefill");
    require(eng.test_sme_eligible(lng_cfg, /*n=*/512, /*pbias=*/false, /*ahead=*/true, /*IQ3_XXS=*/18),
            "SME_LONG=1 must activate at n=512 on IQ3_XXS ahead prefill");
    require(!eng.test_sme_eligible(lng_cfg, /*n=*/63, /*pbias=*/false, /*ahead=*/true, /*IQ3_XXS=*/18),
            "SME_LONG=1 must stay off below n=64 when !pbias");

    // 3. Selection with n_ahead > 0:
    //    - NEVER steals hot VRAM experts L.slot[e] (0..7)
    //    - Strictly excludes ALL L.ahead experts (both RAM-cold e=10 and disk-only e=20)
    //    - Prioritizes RAM-cold spillover (e=11,12) before disk-only spillover (e=21..45)
    //    - Enforces disk_exp_cap <= 16 and disk_row_cap <= target_rows / 2
    Layer& L = eng.layer_mut(0);
    void* dev_slot = eng.test_dmalloc(64);
    for (int e = 0; e < 8; ++e) L.slot[(size_t) e] = static_cast<uint8_t*>(dev_slot);
    L.ahead = {10, 20};   // e=10 is RAM-cold in L.ahead; e=20 is disk-only in L.ahead
    std::vector<int> counts((size_t) PrefillTestEngine::kExperts, 0);
    for (int e = 0; e < 8; ++e) counts[(size_t) e] = 80;
    counts[10] = 30;  // RAM-cold IN L.ahead -> must be excluded
    counts[11] = 4;   // RAM-cold spillover -> picked 2nd
    counts[12] = 9;   // RAM-cold spillover -> picked 1st
    counts[20] = 40;  // disk-only IN L.ahead -> must be excluded
    for (int e = 25; e < 50; ++e) counts[(size_t) e] = 8;   // 25 disk-only spillover experts

    eng.setup_sme_select_fixture(0, counts, {10, 11, 12});
    // rr = 4096 (512 * 8) -> target_rows = 614, disk_row_cap = 307, disk_exp_cap = 16
    const int picked = eng.call_select_sme(0, lng_cfg, /*rr=*/4096, /*n_ahead=*/2);
    const auto& on_sme = eng.get_on_sme();
    const auto& exps = eng.get_sme_experts();
    require(picked > 0, "SME_LONG selection must pick spillover cold experts");
    for (int e = 0; e < 8; ++e) require(on_sme[(size_t) e] == 0, "SME_LONG MUST NEVER steal hot VRAM expert");
    require(on_sme[10] == 0 && on_sme[20] == 0, "SME_LONG MUST exclude all L.ahead experts");
    require(exps.size() >= 2 && exps[0] == 12 && exps[1] == 11,
            "SME_LONG must prioritize RAM-cold spillover before disk-only spillover, largest count first");
    int disk_exps = 0;
    for (int32_t e : exps) {
        if (e != 11 && e != 12) ++disk_exps;
    }
    require(disk_exps <= 16, "SME_LONG must cap disk-only spillover experts <= 16 per layer");
    std::printf("  [PASS] test_metal_sme_long_prefill\n");
#endif
}

}  // namespace

int main() {
    test_prefill_bias_active_predicate();
    test_prefill_scope_raii_and_multigpu();
    test_sync_prefill_bias_dirty_tracking();
    test_host_routing_parity_and_thread_safety();
    test_prefetch_expert_pages_safety();
    test_prefill_bias_rank_gated_seam();
    test_pbias_disables_blind_ahead_and_cross_layer_prefetch();
    test_metal_auto_sme_prefill_gating();
    test_adaptive_swap_trade_cap();
    test_auto_sme_never_steals_hot_and_cold_thresholds();
    test_pbias_prefill_skip_weight_and_tail_renorm();
    test_metal_ring_disables_legacy_spare();
    test_metal_stage_sort_and_stagers();
    test_long_prefill_bias_max_and_prefill_skip_weight();
    test_metal_sme_long_prefill();
    std::printf("prefill_ttft_test: ALL PASSED\n");
    return 0;
}
