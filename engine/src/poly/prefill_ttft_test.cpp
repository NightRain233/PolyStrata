// src/poly/prefill_ttft_test.cpp - Unit tests for opt-in short-increment prefill TTFT optimizations
// (--prefill-cache-bias, --prefill-cache-bias-max, --prefill-prefetch).
#include "engine.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#endif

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

    void set_cached(int c) { cached_ = c; }
    void set_block_pass(bool v) { block_pass_ = v; }
    void set_in_step(bool v) { in_step_ = v; }
    void set_next(std::unique_ptr<Engine> nx) { next_ = std::move(nx); }
    Engine* next_ptr() const { return next_.get(); }

    Layer& layer_mut(int il) { return layers_[(size_t) il]; }
    bool check_active(int n) const { return prefill_bias_active(n); }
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

    void init_gpu_stream() {
        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) throw std::runtime_error("cudaStreamCreate failed");
        st_ = s;
    }

    void init_ring_test(size_t gu_bytes, size_t d_bytes, size_t stage_bytes, bool metal_ring) {
        if (!workers_) workers_ = std::make_unique<Workers>(2);
        for (Layer& L : layers_) {
            L.moe = true;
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
    void load_geometry() override {}
    void load_layer(int) override {}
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

    // 2. Active in [kStageRows, prefill_cache_bias_max] when request scope <= max
    eng.set_options(0.75f, 256, false);
    eng.set_prefill_scope(80);
    require(!eng.check_active(1), "n=1 < kStageRows must be false");
    require(!eng.check_active(16), "n=16 < kStageRows must be false");
    require(!eng.check_active(kStageRows - 1), "n=kStageRows-1 must be false");
    require(eng.check_active(kStageRows), "n=kStageRows within scope must be true");
    require(eng.check_active(80), "n=80 within scope=80 <= 256 must be true");

    // 3. Exact boundary prefill_request_tokens_ == prefill_cache_bias_max
    eng.set_prefill_scope(256);
    require(eng.check_active(256), "scope == max must be true");
    eng.set_prefill_scope(257);
    require(!eng.check_active(256), "scope == max + 1 must be false");

    // 4. Chunked long prompt (12,000 tokens chunked into 64/256-token calls) -> FALSE on every chunk!
    eng.set_prefill_scope(12000);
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
    // Low: < floor -> 0
    require(Engine::adaptive_swap_trade_cap(64, uint64_t(0), f1024, 0) == 0, "avail=0 < floor -> 0");
    require(Engine::adaptive_swap_trade_cap(64, 512 * MiB, f1024, 0) == 0, "avail=512 MiB < floor -> 0");
    require(Engine::adaptive_swap_trade_cap(64, 1024 * MiB - 1, f1024, 0) == 0, "avail=floor-1 -> 0");
    // Mid: [floor, soft_mid) -> min(base_cap, 2)
    require(Engine::adaptive_swap_trade_cap(64, 1024 * MiB, f1024, 0) == 2, "avail==floor -> 2");
    require(Engine::adaptive_swap_trade_cap(64, 1792 * MiB - 1, f1024, 0) == 2, "avail==soft_mid-1 -> 2");
    require(Engine::adaptive_swap_trade_cap(1, 1500 * MiB, f1024, 0) == 1, "mid respects base_cap=1");
    require(Engine::adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 1) == 1, "mid subtracts in_flight=1");
    require(Engine::adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 2) == 0, "mid saturates at in_flight=2");
    require(Engine::adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 10) == 0, "mid clamps in_flight>cap");
    // Hi: [soft_mid, soft_hi) -> min(base_cap, 6)
    require(Engine::adaptive_swap_trade_cap(64, 1792 * MiB, f1024, 0) == 6, "avail==soft_mid -> 6");
    require(Engine::adaptive_swap_trade_cap(64, 2560 * MiB - 1, f1024, 0) == 6, "avail==soft_hi-1 -> 6");
    require(Engine::adaptive_swap_trade_cap(4, 2048 * MiB, f1024, 0) == 4, "hi respects base_cap=4");
    require(Engine::adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 2) == 4, "hi subtracts in_flight=2");
    require(Engine::adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 6) == 0, "hi saturates at in_flight=6");
    // Plentiful: >= soft_hi -> base_cap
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
        constexpr int kE = PrefillTestEngine::kExperts;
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
    test_prefill_bias_active_predicate();
    test_prefill_scope_raii_and_multigpu();
    test_sync_prefill_bias_dirty_tracking();
    test_host_routing_parity_and_thread_safety();
    test_prefetch_expert_pages_safety();
    test_prefill_bias_rank_gated_seam();
    test_adaptive_swap_trade_cap();
    test_metal_stage_ring_plan_and_lifecycle();
    std::printf("prefill_ttft_test: ALL PASSED\n");
    return 0;
}
