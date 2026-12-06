#include "engine.hpp"
#include "gguf_types.hpp"
#include "inkling2.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace g = strata::gpu;
using strata::poly::Layer;
static void ck(g::Error e) { if (e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
static constexpr uint32_t kTestQ8_0 = 8; // GGML_TYPE_Q8_0

// Exercise the real engine allocation, sequence and graph machinery without a model or memory-pressure
// dependency. Only the host-memory reading and architecture-specific operations are replaced.
class MemoryEngine final : public strata::poly::Engine {
public:
    std::optional<uint64_t> host = uint64_t(64) << 30;
    bool fail_rebind = false;
    bool mock_cache = false;
    bool bell_defer_ok = true;
    unsigned resizes = 0;
    size_t resized_to = 0;
    void *key = nullptr, *value = nullptr, *ring = nullptr;

    explicit MemoryEngine(bool balanced = true, bool whole = false) {
        opt_.metal_balanced = balanced;
        opt_.kv_grow = !whole;
        opt_.max_context = 12288;
        opt_.gpu_experts = false;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        state_n_ = 4;
        state_ = static_cast<float*>(dmalloc(16, "test state"));
        layers_.resize(1);
        alloc_caches(); cover(1); seqs_.resize(1);
    }
    void grow(int64_t rows) { cover(rows); }
    size_t capacity() const { return bufs_[0].capacity; }
    size_t allocations() const { return dev_allocs_.size(); }
    int64_t covered() const { return kv_rows_; }
    size_t headroom() { return metal_host_headroom(); }
    void policy_fixture() {
        mock_cache = true; opt_.gpu_experts = true; n_moe_ = 1; n_expert_ = 2;
        cached_ = 0; metal_cache_bytes_ = size_t(1) << 20;
    }
    bool mind() { return metal_mind_memory(); }
    void freeze_policy() { freeze_experts_ = true; }
    void bell_fixture() {
        opt_.metal_optimize = true;
        opt_.gpu_experts = true;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        n_moe_ = 1;
        n_expert_ = 2;
        cached_ = 1;
        n_used_ = 2;
        buf_rows_ = 32;
        metal_bell_ready_ = true;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(dmalloc(sizeof(strata::poly::MetalBellSlot), "test bell"));
        d_slots_ = static_cast<void**>(dmalloc(2 * sizeof(void*), "test slots"));
    }
    void set_bell_cache(int n_moe, int n_expert, int cached) {
        n_moe_ = n_moe;
        n_expert_ = n_expert;
        cached_ = cached;
    }
    int test_bell_chunk() const { return metal_bell_chunk_size(); }
    void set_defer_rank(int r) { opt_.defer_rank = r; }
    bool test_bell_on(int n) const { return bell_on(n); }
    bool metal_bell_defer_ok() const override { return bell_defer_ok; }
    void fill(unsigned char byte) {
        for (const auto& b : bufs_) ck(g::memset_async(b.p, byte, b.capacity, static_cast<g::Stream>(st_)));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void check_prefix(size_t key_bytes, unsigned char byte) {
        std::vector<unsigned char> result(key_bytes);
        ck(g::memcpy_sync(result.data(), key, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "old KV contents changed");
        result.resize(17);
        ck(g::memcpy_sync(result.data(), ring, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "fixed ring changed");
    }
    void add_sequence() {
        seqs_.resize(2); park_bound(); bound_ = 1; pos_ = kv_rows_ = kv_reach_ = 0;
        state_ = static_cast<float*>(dmalloc(16, "test sequence state"));
        alloc_caches(); cover(1); park_bound(); take_bound(0);
    }
    void select(int seq) { hold(seq); }
    void set_position(int64_t pos) { pos_ = pos; }
    void check_other_capacity() {
        bool rejected = false;
        try { (void) seq_buf(1, static_cast<char*>(key) + 5000 * 8); }
        catch (const std::logic_error&) { rejected = true; }
        require(rejected, "seq_buf accepted an offset past destination allocation");
    }
    void cache_graph(void* resource = nullptr) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph; g::GraphExec exec;
        ck(g::begin_capture(s)); ck(g::memset_async(resource ? resource : key, 9, 8, s)); ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph)); ck(g::graph_destroy(graph)); graphs_.push_back(exec);
        auto& l = layers_[0];
        l.heads = l.shared = l.tail = l.card_moe = {exec}; l.rows_heads[{1}] = exec;
        passes_[{1}] = exec; tail_ = exec;
        metal_bell_chunk_slots_[exec] = {0, 1};
        for (auto& q : seqs_) { q.heads = {{exec}}; q.passes[{1}] = exec; q.tail = exec; }
    }
    void check_graphs_empty() {
        require(graphs_.empty() && passes_.empty() && metal_bell_chunk_slots_.empty() && !tail_,
                "engine graph survived relocation");
        const auto& l = layers_[0];
        require(l.heads.empty() && l.shared.empty() && l.tail.empty() && l.card_moe.empty() && l.rows_heads.empty(),
                "layer graph survived relocation");
        for (const auto& q : seqs_) require(q.heads.empty() && q.passes.empty() && !q.tail, "parked graph survived relocation");
    }
    void freeze_with_cache() {
        exp_ = static_cast<uint8_t*>(dmalloc(256, "test frozen expert allocation"));
        metal_cache_bytes_ = 256; freeze_experts_ = true;
    }
    void legacy_cache_fixture() {
        // A valid empty GGUF supplies only the file-size query in fill_expert_cache(); no weights are loaded.
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-memory-growth-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true; n_moe_ = n_expert_ = cached_ = 1;
        exp_ = static_cast<uint8_t*>(dmalloc(1024, "test legacy expert allocation"));
        metal_cache_bytes_ = 1024; layers_[0].slot = {exp_};
        cache_graph(exp_);
    }
protected:
    std::optional<uint64_t> metal_host_available() const override { return host; }
    void metal_resize_cache(size_t limit) override {
        if (!mock_cache) { Engine::metal_resize_cache(limit); return; }
        ++resizes; resized_to = limit; metal_cache_bytes_ = limit;
    }
    void alloc_caches() override {
        key = kv_alloc(8, 1);
        if (fail_rebind && again_ != SIZE_MAX) { fail_rebind = false; throw std::runtime_error("injected rebind failure"); }
        value = kv_alloc(4, 2);
        ring = seq_alloc(17, "test fixed ring");
    }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 4; }
    size_t card_row_bytes() const override { return 10; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    bool bells() const override { return true; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

// Minimal real-Engine fixture with 12 layers (layer 0 dense, layers 1..10 MoE, layer 11 dense) and real Q8_0
// experts (50% cached in VRAM, 50% cold on CPU) to verify bounded chunked Metal Doorbell recording, replay,
// --defer-rank cross-chunk deferral, whole_first_layers(), invalidation, rec_short_ fallback, bell_pending_
// unwinding, and STRATA_METAL_BELL=0 fallback.
class BellChunkEngine final : public strata::poly::Engine {
public:
    static constexpr int kEmbd = 64, kFf = 64, kExperts = 4, kUsed = 2, kLayers = 12, kMoeLayers = 10;
    static constexpr size_t kQ8RowBytes = (kEmbd / 32) * 34;          // 2 blocks * 34 B = 68 B
    static constexpr size_t kMatBytes = size_t(kFf) * kQ8RowBytes;    // 64 * 68 = 4352 B
    static constexpr size_t kSlotBytes = ((3 * kMatBytes + 256 + 7) / 8) * 8;
    int first_layers_ = 0;

    BellChunkEngine() {
        opt_.metal_optimize = true;
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = true;
        opt_.max_context = 64;
        opt_.window = 4;
        opt_.expert_swaps = 0;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        freeze_experts_ = true;

        n_embd_ = kEmbd;
        n_ff_exp_ = kFf;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        n_vocab_ = 16;
        n_layer_ = kLayers;
        lo_ = 0;
        hi_ = kLayers;
        rows_ = 4;
        buf_rows_ = 32;
        n_moe_ = kMoeLayers;

        workers_ = std::make_shared<strata::poly::Workers>(2);
        aside_ = std::make_unique<strata::poly::Aside>();
        defer_aside_ = std::make_unique<strata::poly::Aside>();
        route_tmp_.resize(size_t(2 * kExperts));
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        g::Event ev; ck(g::event_create(&ev, g::kEventDisableTiming)); ev_ = ev;
        ev_row_[0] = ev;

        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(n_vocab_) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.05f * std::sin(float(i) * 0.37f + 0.13f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        r_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell r"));
        xn_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell xn"));
        fo_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell fo"));
        g_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * 2 * kFf * sizeof(float), "bell g"));
        h_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kFf * sizeof(float), "bell h"));
        d_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kEmbd * sizeof(float), "bell d"));
        rl_ = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "bell rl"));
        xq_ = dmalloc(size_t(rows_) * strata::kernels::native_q8_1_bytes(kEmbd), "bell xq");
        q8_ = dmalloc(size_t(rows_) * kUsed * strata::kernels::native_q8_1_bytes(kFf), "bell q8");
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "bell ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * sizeof(float), "bell wts"));
        d_slots_ = static_cast<void**>(dmalloc(size_t(kLayers) * kExperts * sizeof(void*), "bell slots"));
        at_ = static_cast<long long*>(dmalloc(size_t(rows_) * 2 * sizeof(long long), "bell at"));
        h_at_ = static_cast<long long*>(hmalloc(size_t(rows_) * 2 * sizeof(long long), "bell h_at"));
        h_r_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_r"));
        h_rl_ = static_cast<float*>(hmalloc(size_t(rows_) * kExperts * sizeof(float), "bell h_rl"));
        h_x_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_x"));
        h_cpu_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_cpu"));
        for (int p = 0; p < 2; ++p) {
            h_x_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_x_def"));
            h_cpu_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_cpu_def"));
        }

        metal_bell_slots_ = kMoeLayers;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot), "bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot));
        d_bell_ids_ = static_cast<int32_t*>(dmalloc(size_t(strata::poly::kMetalBellMaxJobs) * sizeof(int32_t), "bell fids"));
        const size_t bell_row_bytes = size_t(strata::poly::kMetalBellMaxRows) * kEmbd * sizeof(float);
        for (int p = 0; p < 2; ++p) {
            d_bell_x_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "bell x"));
            h_bell_x_[p] = static_cast<float*>(g::host_view(d_bell_x_[p]));
            d_bell_cpu_def_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "bell def"));
            h_bell_cpu_def_[p] = static_cast<float*>(g::host_view(d_bell_cpu_def_[p]));
        }
        d_bell_cpu_ = static_cast<float*>(dmalloc(bell_row_bytes, "bell cpu"));
        h_bell_cpu_ = static_cast<float*>(g::host_view(d_bell_cpu_));
        metal_bell_ready_ = true;

        auto fill_q8_matrix = [](uint8_t* dst, int seed) {
            const uint16_t fp16_small = 0x2400; // 2^-6 = 0.015625
            for (int row = 0; row < kFf; ++row) {
                for (int blk = 0; blk < kEmbd / 32; ++blk) {
                    uint8_t* b = dst + (size_t(row) * (kEmbd / 32) + size_t(blk)) * 34;
                    std::memcpy(b, &fp16_small, 2);
                    for (int q = 0; q < 32; ++q) {
                        const int v = ((seed * 17 + row * 7 + blk * 13 + q * 3) % 15) - 7;
                        b[2 + q] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
        };

        host_exp_.assign(size_t(kLayers) * kExperts * 3 * kMatBytes, 0);
        const size_t total_cached = size_t(kMoeLayers) * 2;
        exp_ = static_cast<uint8_t*>(dmalloc(total_cached * kSlotBytes + 256, "bell exp arena"));
        std::memset(g::host_view(exp_), 0, total_cached * kSlotBytes + 256);

        layers_.resize(kLayers);
        clamp_exp_.assign(kLayers, INFINITY);
        clamp_shexp_.assign(kLayers, INFINITY);
        use_.assign(size_t(kLayers) * kExperts, 0);
        dense_bias_.resize(kLayers, nullptr);
        route_logits_.resize(kLayers, nullptr);
        route_logits_host_.resize(kLayers);

        size_t arena_off = 0;
        for (int il = 0; il < kLayers; ++il) {
            Layer& L = layers_[il];
            L.fixed = true;
            std::vector<float> bias(kEmbd);
            for (int i = 0; i < kEmbd; ++i) bias[i] = 0.01f * float(il + 1) * std::cos(float(i) * 0.29f + float(il));
            dense_bias_[il] = static_cast<float*>(dmalloc(kEmbd * sizeof(float), "bell dense bias"));
            std::memcpy(g::host_view(dense_bias_[il]), bias.data(), kEmbd * sizeof(float));

            if (il == 0 || il == kLayers - 1) {
                L.moe = false;
                continue;
            }
            L.moe = true;
            L.gu_type = L.u_type = L.d_type = kTestQ8_0;
            L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
            L.gu_stride = L.u_stride = kMatBytes;
            L.slot_bytes = kSlotBytes;
            L.slot.assign(kExperts, nullptr);

            uint8_t* layer_base = host_exp_.data() + size_t(il) * kExperts * 3 * kMatBytes;
            L.exp_gate = layer_base;
            L.exp_up = layer_base + size_t(kExperts) * kMatBytes;
            L.exp_down = layer_base + size_t(2 * kExperts) * kMatBytes;

            for (int e = 0; e < kExperts; ++e) {
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_gate) + size_t(e) * kMatBytes, il * 31 + e * 3 + 1);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_up) + size_t(e) * kMatBytes, il * 31 + e * 3 + 2);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_down) + size_t(e) * kMatBytes, il * 31 + e * 3 + 3);
            }
            for (int e = 0; e < 2; ++e) {
                uint8_t* dst = exp_ + arena_off;
                arena_off += kSlotBytes;
                uint8_t* hv = static_cast<uint8_t*>(g::host_view(dst));
                std::memcpy(hv, L.exp_gate + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + kMatBytes, L.exp_up + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + 2 * kMatBytes, L.exp_down + size_t(e) * kMatBytes, kMatBytes);
                L.slot[e] = dst;
                ++cached_;
            }

            route_logits_host_[il].resize(size_t(rows_) * kExperts);
            for (int r = 0; r < rows_; ++r) {
                const bool odd = ((il + r) & 1) != 0;
                float* row = route_logits_host_[il].data() + size_t(r) * kExperts;
                row[0] = odd ? 1.0f : 4.0f;
                row[1] = odd ? 4.0f : 1.0f;
                row[2] = odd ? 0.5f : 3.0f;
                row[3] = odd ? 3.0f : 0.5f;
            }
            route_logits_[il] = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "bell rlogits"));
            std::memcpy(g::host_view(route_logits_[il]), route_logits_host_[il].data(),
                        size_t(rows_) * kExperts * sizeof(float));
        }
        seqs_.resize(1);
    }

    std::vector<float> run_and_read(int32_t tok, int defer_rank, int first_layers = 0) {
        opt_.defer_rank = defer_rank;
        eval_wants_logits_ = true;
        first_layers_ = first_layers;
        const int32_t tokens[1] = {tok};
        run(tokens, 1);
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        std::vector<float> out(kEmbd);
        ck(g::memcpy_sync(out.data(), r_, out.size() * sizeof(float), g::kDeviceToHost));
        return out;
    }
    size_t pass_count() const { return passes_.size(); }
    size_t chunk_slot_count() const { return metal_bell_chunk_slots_.size(); }
    std::vector<std::pair<int, int>> sorted_chunk_slots() const {
        std::vector<std::pair<int, int>> out;
        for (const auto& [gptr, range] : metal_bell_chunk_slots_) out.push_back(range);
        std::sort(out.begin(), out.end());
        return out;
    }
    void invalidate() { metal_invalidate_graphs(); }
    void reset_stats() { stats_ = {}; }
    void set_rec_short(bool v) {
        rec_short_ = v;
        if (!v) rec_off_ = 0;
    }
    void set_fail_after_first_chunk(bool v) { fail_after_first_chunk_ = v; }
    void set_throw_on_launch(int nth) { throw_on_launch_ = nth; launch_count_ = 0; saw_bell_pending_on_throw_ = false; }
    bool saw_bell_pending_on_throw() const { return saw_bell_pending_on_throw_; }
    bool test_bell_pending() const { return bell_pending(); }
    bool has_null_pass() const {
        for (const auto& [k, g] : passes_)
            if (!g) return true;
        return false;
    }
    size_t graph_count() const { return graphs_.size(); }

protected:
    void on_end_capture() override {
        if (fail_after_first_chunk_) {
            rec_short_ = true;
            fail_after_first_chunk_ = false;
        }
    }
    void on_graph_launch() override {
        ++launch_count_;
        if (throw_on_launch_ > 0 && launch_count_ == throw_on_launch_) {
            saw_bell_pending_on_throw_ = bell_pending();
            throw_on_launch_ = 0;
            throw std::runtime_error("injected mid-pass launch failure");
        }
    }
    int whole_first_layers() const override { return first_layers_; }
    bool bells() const override { return true; }
    bool metal_bell_defer_ok() const override { return true; }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return kEmbd; }
    int streams() const override { return 1; }
    void output_rows(int, int, float*) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

    void layer_head(Layer& L, int il, int n) override {
        if (!L.moe) {
            for (int r = 0; r < n; ++r)
                strata::poly::axpy(dense_bias_[il], 1.0f, r_ + size_t(r) * kEmbd, kEmbd, true, st_);
            return;
        }
        strata::poly::copy2(r_, xn_, n * kEmbd, route_logits_[il], rl_, n * kExperts, st_);
        strata::kernels::native_quantize_q8_1(xn_, xq_, kEmbd, n, st_);
        if (!(whole_rec_ && bell_)) {
            strata::poly::copy2(rl_, h_rl_, n * kExperts, xn_, h_x_, n * kEmbd, st_);
        }
    }
    bool route_card(int, int n, int32_t* ids, float* w) override {
        strata::poly::route_rows(rl_, kExperts, kUsed, n, /*gate=*/0, 1.0f, nullptr, nullptr, true, 1.0f, ids, w, st_);
        return true;
    }
    void route(int, const float* logits, int32_t, int* ids, float* w, float*) const override {
        float mx = logits[0];
        for (int e = 1; e < kExperts; ++e) mx = std::max(mx, logits[e]);
        float p[kExperts];
        float sum = 0.f;
        for (int e = 0; e < kExperts; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
        for (int e = 0; e < kExperts; ++e) p[e] /= sum;
        int ord[kExperts] = {0, 1, 2, 3};
        std::sort(ord, ord + kExperts, [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float wsum = 0.f;
        for (int k = 0; k < kUsed; ++k) { ids[k] = ord[k]; w[k] = p[ord[k]]; wsum += w[k]; }
        for (int k = 0; k < kUsed; ++k) w[k] /= wsum;
    }
    void moe_shared(const Layer&, int, int n) override {
        ck(g::memset_async(fo_, 0, size_t(n) * kEmbd * sizeof(float), static_cast<g::Stream>(st_)));
    }
    void layer_tail(Layer&, int, int n) override {
        strata::poly::axpy(fo_, 1.0f, r_, n * kEmbd, true, st_);
    }

private:
    bool fail_after_first_chunk_ = false;
    int throw_on_launch_ = 0;
    int launch_count_ = 0;
    bool saw_bell_pending_on_throw_ = false;
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    std::vector<float*> dense_bias_;
    std::vector<float*> route_logits_;
    std::vector<std::vector<float>> route_logits_host_;
};

int main() {
    try {
        g::metal::set_scoped_residency(true);
        {
            MemoryEngine e;
            require(e.capacity() == 4096 * 8 && e.covered() == 4096, "balanced KV is not initially 4096 rows");
            e.fill(23); e.add_sequence(); e.cache_graph();
            auto old_key = e.key, old_ring = e.ring;
            e.grow(4097);
            require(e.capacity() == 8192 * 8 && e.covered() == 8192 && e.key != old_key, "KV did not relocate to 8192 rows");
            require(e.ring == old_ring, "fixed allocation relocated");
            e.check_prefix(4096 * 8, 23); e.check_graphs_empty(); e.check_other_capacity();
            e.set_position(6000); e.copy_seq(0, 1); e.select(1);
            require(e.capacity() == 8192 * 8, "copied sequence did not grow");
            e.check_prefix(4096 * 8, 23);
            e.select(0); require(e.key != old_key, "sequence rebind restored retired pointer");
        }
        {
            MemoryEngine e; e.fill(31);
            const auto old = e.key; const size_t count = e.allocations();
            e.fail_rebind = true;
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.capacity() == 4096 * 8 && e.covered() == 4096,
                    "failed relocation changed the live KV allocation");
            require(e.allocations() == count, "failed relocation leaked allocations");
            e.check_prefix(4096 * 8, 31);
            e.grow(4097); e.check_prefix(4096 * 8, 31);
        }
        {
            MemoryEngine e; e.fill(29);
            const auto old = e.key; const size_t count = e.allocations();
            const auto allocated = g::metal::testing::allocated_bytes();
            g::metal::testing::fail_allocation_after(1); // first new KV succeeds, the second fails
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            g::metal::testing::fail_allocation_after(-1);
            require(failed && e.key == old && e.covered() == 4096, "allocation failure changed live KV");
            require(e.allocations() == count && g::metal::testing::allocated_bytes() == allocated,
                    "allocation failure leaked a replacement buffer");
            e.check_prefix(4096 * 8, 29);
        }
        {
            MemoryEngine e; e.fill(17); e.freeze_with_cache(); e.host = uint64_t(4) << 30;
            const auto old = e.key; bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.covered() == 4096, "frozen cache OOM changed old pointers");
            e.check_prefix(4096 * 8, 17);
            require(e.headroom() == 0, "host reserve was not applied");
            e.host = (uint64_t(4) << 30) + 123;
            require(e.headroom() == 123, "host reserve was counted twice");
            e.host.reset(); require(e.headroom() == SIZE_MAX, "unknown memory did not use GPU fallback");
        }
        {
            MemoryEngine e; e.policy_fixture();
            e.host = (uint64_t(4) << 30) - (uint64_t(512) << 10);
            require(e.mind() && e.resizes == 1 && e.resized_to == (size_t(512) << 10),
                    "pressure did not immediately shrink by the host reserve deficit");
            e.host = (uint64_t(4) << 30) + (uint64_t(640) << 20);
            require(!e.mind() && !e.mind() && e.resizes == 1,
                    "growth margin ignored the refill cushion");
            e.host = (uint64_t(4) << 30) + (uint64_t(768) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "cache grew on its first high-headroom observation");
            e.host = (uint64_t(4) << 30) + (uint64_t(64) << 10);
            require(!e.mind(), "small headroom changed the cache");
            e.host = (uint64_t(4) << 30) + (uint64_t(768) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "low headroom did not reset growth hysteresis");
            require(e.mind() && e.resizes == 2, "two high-headroom boundaries did not grow the cache");
            e.freeze_policy(); e.host = 0;
            require(!e.mind() && e.resizes == 2, "memory pressure resized frozen experts");
        }
        {
            MemoryEngine legacy(false), whole(true, true);
            require(legacy.capacity() == 12288 * 8 && whole.capacity() == 12288 * 8, "legacy/whole KV changed");
            const auto before = g::metal::testing::allocated_bytes();
            legacy.legacy_cache_fixture(); legacy.resize_cache(-1); legacy.check_graphs_empty();
            require(g::metal::testing::allocated_bytes() == before, "legacy cache resize retained the retired arena");
        }
        {
            // Metal doorbell --defer-rank gating: Inkling2 defaults to exact deferral (defer_inject_fo_==false),
            // so metal_bell_defer_ok() must return false and prevent bell_on() from hijacking Inkling2 onto fo_.
            strata::poly::Inkling2 ink;
            strata::poly::Qwen4 q4;
            require(!static_cast<const strata::poly::Engine&>(ink).metal_bell_defer_ok(),
                    "Inkling2 default exact deferral must not report metal_bell_defer_ok()");
            require(static_cast<const strata::poly::Engine&>(q4).metal_bell_defer_ok(),
                    "Qwen4 must report metal_bell_defer_ok()");

            MemoryEngine e;
            e.bell_fixture();
            e.set_defer_rank(-1);
            e.bell_defer_ok = false;
            require(e.test_bell_on(1) && e.test_bell_on(8),
                    "bell_on() must stay enabled when --defer-rank is off even if metal_bell_defer_ok() is false");
            e.set_defer_rank(0);
            require(!e.test_bell_on(1) && !e.test_bell_on(8),
                    "bell_on() must be disabled when --defer-rank >= 0 and metal_bell_defer_ok() is false");
            e.set_defer_rank(1);
            require(!e.test_bell_on(1) && !e.test_bell_on(8),
                    "bell_on() must be disabled for --defer-rank=1 when metal_bell_defer_ok() is false");
            e.bell_defer_ok = true;
            require(e.test_bell_on(1) && e.test_bell_on(8),
                    "bell_on() must stay enabled when --defer-rank >= 0 and metal_bell_defer_ok() is true");
        }
        {
            // Metal Doorbell cache-coverage floor (>= 10% cached) + STRATA_METAL_BELL / FORCE / CHUNK env guards.
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE"), g_chunk("STRATA_METAL_BELL_CHUNK");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");
            unsetenv("STRATA_METAL_BELL_CHUNK");

            MemoryEngine e;
            e.bell_fixture();
            e.set_bell_cache(10, 10, 0);
            require(!e.test_bell_on(1) && !e.test_bell_on(8), "0 cached experts must disable Metal doorbell");
            e.set_bell_cache(10, 10, 9);
            require(!e.test_bell_on(1), "< 10% cached experts (9/100) must disable Metal doorbell");
            e.set_bell_cache(10, 10, 10);
            require(e.test_bell_on(1) && e.test_bell_on(8), "10% cached experts (10/100) must enable Metal doorbell");
            e.set_bell_cache(10, 10, 100);
            require(!e.test_bell_on(1), "100% cached experts (all_cached) must disable Metal doorbell");
            e.set_bell_cache(0, 10, 0);
            require(!e.test_bell_on(1), "n_moe_ == 0 must disable Metal doorbell");

            // STRATA_METAL_BELL_FORCE=1 bypasses cache floor (even at 0 cached experts)
            e.set_bell_cache(10, 10, 0);
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            require(e.test_bell_on(1), "STRATA_METAL_BELL_FORCE=1 did not bypass cache-coverage floor");

            // STRATA_METAL_BELL=0 unconditionally disables doorbell, even with FORCE=1 and 50% cached
            e.set_bell_cache(10, 10, 50);
            setenv("STRATA_METAL_BELL", "0", 1);
            require(!e.test_bell_on(1), "STRATA_METAL_BELL=0 did not override FORCE=1 and cached experts");
            unsetenv("STRATA_METAL_BELL_FORCE");
            require(!e.test_bell_on(1), "STRATA_METAL_BELL=0 did not disable Metal doorbell");
            unsetenv("STRATA_METAL_BELL");
            require(e.test_bell_on(1), "unsetting STRATA_METAL_BELL did not re-enable Metal doorbell");

            // STRATA_METAL_BELL_CHUNK adaptive default (>= 25% cached -> 20, < 25% cached -> 8) & env parsing/clamping
            e.set_bell_cache(0, 100, 0);
            require(e.test_bell_chunk() == 8, "n_moe == 0 default STRATA_METAL_BELL_CHUNK must be 8");
            e.set_bell_cache(10, 100, 100);
            require(e.test_bell_chunk() == 8, "10% cached default STRATA_METAL_BELL_CHUNK must be 8");
            e.set_bell_cache(10, 100, 249);
            require(e.test_bell_chunk() == 8, "< 25% cached (249/1000) default STRATA_METAL_BELL_CHUNK must be 8");
            e.set_bell_cache(10, 100, 250);
            require(e.test_bell_chunk() == 20, "== 25% cached (250/1000) default STRATA_METAL_BELL_CHUNK must be 20");
            e.set_bell_cache(10, 100, 500);
            require(e.test_bell_chunk() == 20, "> 25% cached (500/1000) default STRATA_METAL_BELL_CHUNK must be 20");

            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            require(e.test_bell_chunk() == 0, "STRATA_METAL_BELL_CHUNK=0 must disable chunking");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            require(e.test_bell_chunk() == 4, "STRATA_METAL_BELL_CHUNK=4 must return 4");
            setenv("STRATA_METAL_BELL_CHUNK", "1", 1);
            require(e.test_bell_chunk() == 1, "STRATA_METAL_BELL_CHUNK=1 must return 1");
            setenv("STRATA_METAL_BELL_CHUNK", "64", 1);
            require(e.test_bell_chunk() == 64, "STRATA_METAL_BELL_CHUNK=64 must return 64");
            setenv("STRATA_METAL_BELL_CHUNK", "256", 1);
            require(e.test_bell_chunk() == 64, "STRATA_METAL_BELL_CHUNK > 64 must clamp to 64");
            setenv("STRATA_METAL_BELL_CHUNK", "-5", 1);
            require(e.test_bell_chunk() == 20, "negative STRATA_METAL_BELL_CHUNK must fall back to adaptive default 20");
            setenv("STRATA_METAL_BELL_CHUNK", "bad", 1);
            require(e.test_bell_chunk() == 20, "invalid STRATA_METAL_BELL_CHUNK must fall back to adaptive default 20");
            e.set_bell_cache(10, 100, 249);
            require(e.test_bell_chunk() == 8, "invalid STRATA_METAL_BELL_CHUNK (< 25% cached) must fall back to 8");
        }
        {
            // End-to-end Engine::run() bounded chunked Metal Doorbell parity (with non-MoE layers,
            // --defer-rank cross-chunk deferral, whole_first_layers() > 0, replay, rec_short_ fallback,
            // bell_pending_ unwind recovery, invalidation, and STRATA_METAL_BELL=0 fallback).
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE"), g_chunk("STRATA_METAL_BELL_CHUNK");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");

            auto vec_exact = [](const std::vector<float>& a, const std::vector<float>& b) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (a[i] != b[i]) return false;
                return true;
            };
            auto vec_close = [](const std::vector<float>& a, const std::vector<float>& b, float tol) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > tol) return false;
                return true;
            };

            BellChunkEngine eng;
            const auto warm = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after warmup");
            require(std::any_of(warm.begin(), warm.end(), [](float v) { return v != 0.f; }),
                    "BellChunkEngine warmup produced all zeros");

            // Reference: unchunked single-CB doorbell (STRATA_METAL_BELL_CHUNK=0) for defer_rank=-1 and defer_rank=1.
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            const auto ref_nodef = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after unchunked doorbell");
            const auto ref_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after unchunked deferred doorbell");
            require(vec_close(warm, ref_nodef, 1e-5f), "unchunked whole-pass doorbell diverged from layer-by-layer");

            // Chunked doorbell (STRATA_METAL_BELL_CHUNK=4 -> 3 chunks for 10 MoE layers: [0,4), [4,8), [8,10)).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk_nodef_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after chunked doorbell");
            require(eng.took_record(), "chunked doorbell did not record on first whole pass");
            require(eng.pass_count() == 3 && eng.chunk_slot_count() == 3,
                    "10 MoE layers with chunk=4 did not record 3 chunk graphs");
            const std::vector<std::pair<int, int>> want_slots = {{0, 4}, {4, 8}, {8, 10}};
            require(eng.sorted_chunk_slots() == want_slots,
                    "chunked doorbell slot ranges did not match [0,4), [4,8), [8,10)");
            require(vec_exact(chunk_nodef_1, ref_nodef),
                    "chunked doorbell (defer_rank=-1) was not bit-exact with unchunked doorbell");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 0,
                    "chunked doorbell (defer_rank=-1) expert stats mismatch");

            const auto chunk_nodef_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending(),
                    "chunked doorbell replay re-recorded or left bell_pending_ set");
            require(vec_exact(chunk_nodef_2, ref_nodef),
                    "chunked doorbell replay was not bit-exact with unchunked doorbell");

            // Mid-pass throw while chunk 0's final slot is still pending (bell_pending_ == true):
            // BellOff must invoke bell_unwind() so AGX never wedges and bell_pending_ clears cleanly.
            eng.set_throw_on_launch(2);
            bool threw_mid = false;
            try {
                (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            } catch (const std::runtime_error&) {
                threw_mid = true;
            }
            require(threw_mid && eng.saw_bell_pending_on_throw(),
                    "mid-pass throw did not observe bell_pending_ == true before unwind");
            require(!eng.test_bell_pending(), "bell_pending_ remained set after BellOff unwind");
            const auto after_unwind = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && vec_exact(after_unwind, ref_nodef),
                    "chunked doorbell after mid-pass unwind was not bit-exact");

            // Cross-chunk --defer-rank=1 deferral across boundaries 3->4 and 7->8 (bit-exact with unchunked!).
            eng.reset_stats();
            const auto chunk_def_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(eng.took_record() && !eng.test_bell_pending(), "chunked deferred doorbell did not record cleanly");
            require(vec_exact(chunk_def_1, ref_def),
                    "chunked doorbell (--defer-rank=1) was not bit-exact with unchunked doorbell");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 9,
                    "chunked doorbell (--defer-rank=1) deferred expert accounting mismatch");
            const auto chunk_def_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.took_record() && !eng.test_bell_pending() && vec_exact(chunk_def_2, ref_def),
                    "chunked doorbell (--defer-rank=1) replay mismatch");

            // Single-slot chunk edge case (STRATA_METAL_BELL_CHUNK=1 -> s1 - s0 == 1 for every chunk).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "1", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk1_nodef_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record() && !eng.test_bell_pending(), "chunk=1 doorbell did not record cleanly");
            require(eng.pass_count() == 10 && eng.chunk_slot_count() == 10 && !eng.has_null_pass(),
                    "10 MoE layers with chunk=1 did not record 10 single-slot chunk graphs");
            std::vector<std::pair<int, int>> want_single_slots;
            for (int s = 0; s < 10; ++s) want_single_slots.emplace_back(s, s + 1);
            require(eng.sorted_chunk_slots() == want_single_slots,
                    "chunk=1 slot ranges did not match [0,1)..[9,10)");
            require(vec_exact(chunk1_nodef_1, ref_nodef),
                    "chunk=1 doorbell (defer_rank=-1) was not bit-exact with unchunked doorbell");
            const auto chunk1_nodef_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && vec_exact(chunk1_nodef_2, ref_nodef),
                    "chunk=1 doorbell (defer_rank=-1) replay mismatch");

            eng.reset_stats();
            const auto chunk1_def_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(eng.took_record(), "chunk=1 deferred doorbell did not record");
            require(vec_exact(chunk1_def_1, ref_def),
                    "chunk=1 doorbell (--defer-rank=1) was not bit-exact with unchunked doorbell");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 9,
                    "chunk=1 doorbell (--defer-rank=1) deferred expert accounting mismatch");
            const auto chunk1_def_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.took_record() && vec_exact(chunk1_def_2, ref_def),
                    "chunk=1 doorbell (--defer-rank=1) replay mismatch");

            // Safe OOM / rec_short_ fallback in chunk_pass (both before chunk 0 and mid-loop after chunk 0).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            const size_t graphs_before_oom = eng.graph_count();

            eng.set_rec_short(true);
            const auto fallback_initial = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending(),
                    "rec_short_=true unexpectedly recorded chunk graphs or left bell_pending_ set");
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_pass(),
                    "rec_short_=true left stale or null entries in passes_/metal_bell_chunk_slots_");
            require(eng.graph_count() == graphs_before_oom,
                    "rec_short_=true leaked recorded graphs");
            require(vec_close(fallback_initial, ref_nodef, 1e-5f),
                    "rec_short_=true run_direct fallback diverged from unchunked doorbell");

            eng.set_rec_short(false);
            eng.set_fail_after_first_chunk(true);
            const auto fallback_mid = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "mid-loop rec_short_ left bell_pending_ set");
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_pass(),
                    "mid-loop rec_short_ left stale or null entries in passes_/metal_bell_chunk_slots_");
            require(eng.graph_count() == graphs_before_oom,
                    "mid-loop rec_short_ leaked partial chunk graph");
            require(vec_close(fallback_mid, ref_nodef, 1e-5f),
                    "mid-loop rec_short_ run_direct fallback diverged from unchunked doorbell");

            eng.set_rec_short(false);
            (void) eng.took_record();
            const auto recovered = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record() && !eng.test_bell_pending(), "clearing rec_short_ did not resume chunked recording");
            require(eng.pass_count() == 3 && eng.chunk_slot_count() == 3 && !eng.has_null_pass(),
                    "resumed chunked doorbell did not record 3 chunk graphs");
            require(eng.sorted_chunk_slots() == want_slots,
                    "resumed chunked doorbell slot ranges did not match [0,4), [4,8), [8,10)");
            require(vec_exact(recovered, ref_nodef),
                    "resumed chunked doorbell was not bit-exact with unchunked doorbell");

            // first > 0 (whole_first_layers() == 3) with bell_ == true serves per chunk and stays bit-exact.
            eng.invalidate();
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0,
                    "metal_invalidate_graphs() did not clear chunk slot metadata");
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/1, /*first_layers=*/3);
            const auto first_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1, /*first_layers=*/3);
            require(!eng.test_bell_pending(), "whole_first_layers > 0 left bell_pending_ set");
            require(eng.pass_count() == 4 && eng.chunk_slot_count() == 4,
                    "12 layers with whole_first_layers=3 did not record 4 chunk graphs");
            require(vec_exact(first_def, ref_def),
                    "whole_first_layers > 0 per-chunk doorbell serve was not bit-exact");

            // STRATA_METAL_BELL=0 falls back cleanly to standard synchronous host routing.
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto nobell_nodef = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(vec_close(nobell_nodef, ref_nodef, 1e-5f),
                    "STRATA_METAL_BELL=0 synchronous host fallback diverged from doorbell");
            const auto nobell_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(vec_close(nobell_def, ref_def, 1e-5f),
                    "STRATA_METAL_BELL=0 deferred host fallback diverged from deferred doorbell");
        }
        std::puts("Metal KV growth, rollback, graphs, sequences and memory reserve: OK");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
