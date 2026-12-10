#include "basinkv.hpp"
#include "draft_vocab.hpp"
#include "engine.hpp"
#include "gguf_types.hpp"
#include "inkling2.hpp"
#include "mmq.hpp"
#include "qwen35.hpp"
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
#include <tuple>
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
    std::optional<uint64_t> small_host;
    MetalVmStats mock_vm_stats{};
    uint64_t total_ram = uint64_t(64) << 30;
    std::optional<size_t> mock_metal_used;
    size_t mock_host_extra = 0;
    bool fail_rebind = false;
    bool mock_cache = false;
    bool bell_defer_ok = true;
    bool supports_card_cache_bias = false;
    unsigned resizes = 0;
    size_t resized_to = 0;
    void *key = nullptr, *value = nullptr, *ring = nullptr;
    std::vector<uint8_t> dummy_exp_backing;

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
    size_t host_reserve() const { return metal_host_reserve(); }
    size_t small_cap() const { return metal_small_ram_cap(); }
    size_t host_footprint() const { return metal_host_footprint_bytes(); }
    size_t planned_pool() const { return metal_planned_pool_bytes(); }
    int64_t auto_ram_mib(size_t budget_bytes) const { return metal_auto_ram_experts_mib(budget_bytes); }
    int test_default_stage_mib(bool lend) const { return default_stage_mib(lend); }
    int test_moe_stage_min_rows() const { return moe_stage_min_rows(); }
    bool test_batched(int n) const { return batched(layers_[0], n); }
    void set_pool_bytes(size_t b) { pool_bytes_ = b; }
    void set_cold_lut_bytes(size_t b) { cold_lut_bytes_ = b; }
    void set_ram_experts_mib(int64_t m) { opt_.ram_experts_mib = m; }
    void set_pool_uncached(bool v) { opt_.pool_uncached = v; pool_uncached_ = v; }
    void set_stage_mib(int m) { opt_.stage_mib = m; }
    std::pair<size_t, size_t> test_plan_pool_sizes(size_t want, const std::vector<size_t>& cls_bytes,
                                                   const std::vector<size_t>& outside_cnt) {
        pool_sizes_.clear();
        std::vector<size_t> outside_bytes;
        outside_bytes.reserve(cls_bytes.size());
        for (size_t c = 0; c < cls_bytes.size(); ++c) {
            pool_sizes_.push_back({cls_bytes[c], 0, 0, 0, 0, 0, 0});
            outside_bytes.push_back(cls_bytes[c] * outside_cnt[c]);
        }
        size_t slots = 0, bytes = 0;
        plan_pool_sizes(want, outside_bytes, outside_cnt, slots, bytes);
        return {slots, bytes};
    }
    const std::vector<PoolSize>& test_pool_sizes() const { return pool_sizes_; }
    void set_stage_ring_opt(int v) { opt_.stage_ring = v; }
    void set_metal_optimize(bool v) { opt_.metal_optimize = v; }
    bool test_stage_ring_enabled() const { return stage_ring_enabled(); }
    size_t test_small_ram_cap() const { return metal_small_ram_cap(); }
    void set_batched_fixture(bool enable_mmq, bool in_step, bool windowed, bool block_pass, bool all_cached = false) {
        if (enable_mmq && !mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        if (!enable_mmq) mmq_.reset();
        n_moe_ = 1;
        n_expert_ = 4;
        cached_ = all_cached ? 4 : 1;
        layers_[0].moe = true;
        layers_[0].mmq = enable_mmq;
        in_step_ = in_step;
        windowed_ = windowed;
        block_pass_ = block_pass;
    }
    bool test_predict_partial_cache() const { return metal_predict_partial_cache(); }
    bool test_ram_experts_conflict() const { return metal_ram_experts_conflict(); }
    void configure_auto_window_fixture(int n_exp, size_t mat_bytes, int expert_cap = -1) {
        opt_.gpu_experts = true;
        n_moe_ = 1;
        n_expert_ = n_exp;
        expert_cap_ = expert_cap;
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = mat_bytes;
        L.gu_stride = L.u_stride = mat_bytes;
    }
    void configure_ram_conflict_fixture(bool explicit_all, int cached, int total, size_t outside_bytes,
                                        uint64_t soft_floor_bytes) {
        ram_experts_explicit_all_ = explicit_all;
        n_moe_ = 1;
        n_expert_ = total;
        cached_ = cached;
        outside_bytes_ = outside_bytes;
        host_min_free_bytes_ = soft_floor_bytes;
    }
    static std::optional<uint64_t> eval_small_ram_vm(std::optional<uint64_t> file_backed,
                                                     uint64_t total,
                                                     uint64_t wired,
                                                     uint64_t reclaim,
                                                     uint64_t comp = 0,
                                                     uint64_t swap = 0) {
        return metal_small_ram_avail_from_vm(file_backed, total, wired, reclaim, comp, swap);
    }
    using Engine::MetalVmStats;
    static size_t eval_small_ram_cap_for(uint64_t total, uint64_t swap, bool growing = true) {
        return metal_small_ram_cap_for(total, swap, growing);
    }
    static bool eval_swap_is_growing(const MetalVmStats& vm, uint64_t prev_swap, uint64_t low_swap) {
        return metal_swap_is_growing(vm, prev_swap, low_swap);
    }
    static bool eval_pool_reseed_allowed(bool backed_off, size_t avail, size_t min_free, uint64_t total_ram,
                                         const MetalVmStats& vm, uint64_t prev_swap, uint64_t low_swap,
                                         const char** reason_out = nullptr) {
        return metal_pool_reseed_allowed(backed_off, avail, min_free, total_ram, vm, prev_swap, low_swap, reason_out);
    }
    void set_reseed_fixture(size_t min_free, int64_t prows) {
        host_min_free_bytes_ = min_free;
        prompt_rows_ = prows;
        n_expert_ = 4;
        if (layers_.empty()) layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].slot.assign(4, nullptr);
        prompt_use_.assign(4, 10.f);
        pool_uncached_ = true;
        rekeep_backed_off_ = false;
    }
    void setup_bounded_reseed_pool(size_t min_free, size_t n_slots, size_t slot_bytes) {
        set_reseed_fixture(min_free, 4096);
        n_expert_ = (int) n_slots;
        layers_[0].slot.assign(n_slots, nullptr);
        layers_[0].gu_bytes = slot_bytes / 3;
        layers_[0].u_bytes = slot_bytes / 3;
        layers_[0].d_bytes = slot_bytes - 2 * (slot_bytes / 3);
        layers_[0].gu_stride = layers_[0].gu_bytes;
        layers_[0].u_stride = layers_[0].u_bytes;
        dummy_exp_backing.assign(n_slots * slot_bytes, 0x5A);
        layers_[0].exp_gate = dummy_exp_backing.data();
        layers_[0].exp_up = dummy_exp_backing.data();
        layers_[0].exp_down = dummy_exp_backing.data();
        prompt_use_.assign(n_slots, 0.f);
        for (size_t e = 0; e < n_slots; ++e) prompt_use_[e] = float(100 - e);
        pool_sizes_.clear();
        pool_sizes_.push_back({slot_bytes, 0, 0, n_slots, 0, 0, n_slots});
        pool_size_of_.assign(layers_.size(), 0);
        pool_bytes_ = n_slots * slot_bytes;
        pool_ = std::make_unique<uint8_t[]>(pool_bytes_);
        pool_of_.assign(layers_.size() * n_slots, -1);
        pool_who_.assign(n_slots, -1);
        pool_prot_.assign(n_slots, 0);
        pool_pin_.assign(n_slots, 0);
        pool_tick_.assign(n_slots, 0);
        pool_ref_.assign(n_slots, 0);
        pool_state_ = std::make_unique<std::atomic<uint8_t>[]>(n_slots);
        for (size_t i = 0; i < n_slots; ++i) pool_state_[i].store(0, std::memory_order_relaxed);
        if (!workers_) workers_ = std::make_shared<strata::poly::Workers>(1);
    }
    void set_swap_baseline(uint64_t prev_swap, uint64_t low_swap) {
        metal_swap_prev_bytes_ = prev_swap;
        metal_swap_low_bytes_ = low_swap;
    }
    uint64_t swap_prev() const { return metal_swap_prev_bytes_; }
    uint64_t swap_low() const { return metal_swap_low_bytes_; }
    bool rekeep_backed_off_flag() const { return rekeep_backed_off_; }
    size_t last_reseed_fills() const { return last_pool_reseed_fills_; }
    size_t last_reseed_bytes() const { return last_pool_reseed_bytes_; }
    void call_rekeep() { rekeep(); }
    void call_pool_reseed() { pool_reseed(); }
    uint64_t reseed_skips() const { return pool_reseed_skips_; }
    int64_t current_prompt_rows() const { return prompt_rows_; }
    void set_cache_bytes(size_t b) { metal_cache_bytes_ = b; }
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
        h_wts_ = static_cast<float*>(hmalloc(32 * sizeof(float), "test h_wts"));
    }
    void set_bell_cache(int n_moe, int n_expert, int cached) {
        n_moe_ = n_moe;
        n_expert_ = n_expert;
        cached_ = cached;
    }
    int test_bell_chunk() const { return metal_bell_chunk_size(); }
    void set_defer_rank(int r) { opt_.defer_rank = r; }
    void set_cache_bias(float b) { opt_.cache_bias = b; }
    bool test_bell_on(int n) const { return bell_on(n); }
    bool test_picks_like_alone() const { return picks_like_alone(); }
    bool metal_bell_defer_ok() const override { return bell_defer_ok; }
    bool card_cache_bias() const override { return supports_card_cache_bias; }
    void small_cache_fill_fixture(int n_exp, size_t mat_bytes, size_t fake_scratch_floats = 0,
                                  size_t fake_state_floats = 4, bool alloc_h_state = false, int swaps = 0) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-small-cache-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true;
        opt_.expert_swaps = swaps;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = 0;
        exp_at_ = 0;
        scratch_at_ = fake_scratch_floats;
        state_n_ = fake_state_floats;
        if (alloc_h_state && !h_state_) {
            h_state_bytes_ = 16;
            h_state_ = static_cast<uint8_t*>(hmalloc(h_state_bytes_, "test h_state"));
        }
        recorded_ = false;
        metal_cache_limit_ = SIZE_MAX;
        metal_cache_bytes_ = 0;
        dummy_exp_backing.assign((size_t) n_exp * mat_bytes, 0);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = mat_bytes;
        L.gu_stride = L.u_stride = mat_bytes;
        L.exp_gate = dummy_exp_backing.data();
        L.exp_up = dummy_exp_backing.data();
        L.exp_down = dummy_exp_backing.data();
        L.slot.assign((size_t) n_exp, nullptr);
        use_.assign((size_t) n_exp, 0);
        fill_expert_cache();
    }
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
    std::optional<uint64_t> metal_small_ram_host_avail() const override { return small_host ? small_host : host; }
    MetalVmStats metal_vm_stats() const override { return mock_vm_stats; }
    uint64_t metal_host_total_bytes() const override { return total_ram; }
    size_t metal_current_allocated_bytes() const override {
        return mock_metal_used ? *mock_metal_used : Engine::metal_current_allocated_bytes();
    }
    size_t host_extra_bytes() const override { return mock_host_extra; }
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
// --defer-rank cross-chunk deferral, whole_first_layers(), invalidation, and STRATA_METAL_BELL=0 fallback.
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

        // Token table: 16 rows of F32 embeddings.
        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(n_vocab_) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.05f * std::sin(float(i) * 0.37f + 0.13f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        // Scratch & host buffers used by Engine::run(), moe_card(), and moe().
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

        // Metal doorbell buffers for kMoeLayers slots.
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

        // Synthetic Q8_0 expert weights (deterministic, small values so output stays well-scaled across 10 layers).
        // Each Q8_0 block is 2 bytes fp16 scale + 32 int8 quants.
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
            // Per-layer bias (used by non-MoE layers 0 and 11 so skipping or duplicating them changes output).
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
            // Cache experts 0 and 1 in VRAM; leave experts 2 and 3 cold on CPU (50% cached >= 10%).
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

            // Deterministic router logits: alternating cached rank-0 (0 or 1) + cold rank-1 (2 or 3).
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
    void reset_use() { std::fill(use_.begin(), use_.end(), 0); }
    int64_t total_use(int e) const {
        int64_t s = 0;
        for (int il = 0; il < kLayers; ++il)
            if (layers_[il].moe) s += use_[size_t(il) * kExperts + size_t(e)];
        return s;
    }
    void set_rec_short(bool v) {
        rec_short_ = v;
        if (!v) rec_off_ = 0;
    }
    void set_fail_after_first_chunk(bool v) { fail_after_first_chunk_ = v; }
    void set_workers(int threads) { workers_ = std::make_shared<strata::poly::Workers>(threads); }
    bool test_in_step_bell_on(int n, int defer_rank) {
        const int prev_defer = opt_.defer_rank;
        const bool prev_step = in_step_;
        opt_.defer_rank = defer_rank;
        in_step_ = true;
        const bool ok = bell_on(n);
        in_step_ = prev_step;
        opt_.defer_rank = prev_defer;
        return ok;
    }
    bool has_null_pass() const {
        for (const auto& [k, g] : passes_)
            if (!g) return true;
        return false;
    }
    size_t graph_count() const { return graphs_.size(); }
    void set_cache_bias(float cb) {
        opt_.cache_bias = cb;
        if (cb > 0.f) bias_rl_.assign(kExperts, 0.f);
        else bias_rl_.clear();
    }
    const float* cache_bias_ptr() const { return cache_b_; }
    bool test_bell_on(int n) const { return bell_on(n); }
    void swap_cached_to_high_pair() {
        size_t arena_off = 0;
        for (int il = 0; il < kLayers; ++il) {
            Layer& L = layers_[il];
            if (!L.moe) continue;
            L.slot[0] = nullptr;
            L.slot[1] = nullptr;
            for (int e = 2; e < 4; ++e) {
                uint8_t* dst = exp_ + arena_off;
                arena_off += kSlotBytes;
                uint8_t* hv = static_cast<uint8_t*>(g::host_view(dst));
                std::memcpy(hv, L.exp_gate + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + kMatBytes, L.exp_up + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + 2 * kMatBytes, L.exp_down + size_t(e) * kMatBytes, kMatBytes);
                L.slot[e] = dst;
            }
        }
    }

protected:
    void on_end_capture() override {
        if (fail_after_first_chunk_) {
            rec_short_ = true;
            fail_after_first_chunk_ = false;
        }
    }
    int whole_first_layers() const override { return first_layers_; }
    bool bells() const override { return true; }
    bool metal_bell_defer_ok() const override { return true; }
    bool card_cache_bias() const override { return true; }
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = size_t(n_expert_);
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "bell cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return guesses_ready_ ? kEmbd : 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return kEmbd; }
    int streams() const override { return 1; }
    void output_rows(int, int, float*) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

    void layer_head(Layer& L, int il, int n) override {
        if (il == 0) {
            last_in_step_guesses_ = in_step_guesses_;
            if (guesses_ready_ && rows_of_) {
                for (int r = 0; r < n; ++r) {
                    float* st_dst = seq_state(rows_of_[r].seq, state_);
                    strata::poly::copy2(r_ + size_t(r) * kEmbd, st_dst, kEmbd, nullptr, nullptr, 0, st_);
                    if (rows_of_[r].snap) {
                        strata::poly::copy2(st_dst, rows_of_[r].snap, kEmbd, nullptr, nullptr, 0, st_);
                    }
                }
            } else if (guesses_ready_ && !rows_of_ && snap_bits_ != 0 && snap_at_ != nullptr &&
                       snap_dtype_ == strata::poly::SnapDtype::kFP16 && tok_fp16_dev_ && tok_) {
                halves_snap_at_seen_.push_back(snap_at_);
                size_t slot = 0;
                for (int r = 0; r < n; ++r) {
                    if ((snap_bits_ >> r) & 1u) {
                        void* dst = snap_ptr(snap_at_, slot * snap_stride_);
                        ck(g::memcpy_async(dst, tok_fp16_dev_ + size_t(tok_[r]) * kEmbd,
                                           size_t(kEmbd) * sizeof(uint16_t), g::kDeviceToDevice,
                                           static_cast<g::Stream>(st_)));
                        ++slot;
                    }
                }
            }
        }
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
    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (consensus_routing_active(il, n) && d_slots_ && !h_slots_.empty()) {
            strata::poly::route_rows_consensus(rl_, d_slots_ + size_t(il) * kExperts, kExperts, kUsed, n, 1.0f,
                                               opt_.cache_bias, opt_.consensus_bias, opt_.cache_bias_from_rank, true,
                                               0.0f, ids, w, st_);
            return true;
        }
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, kExperts, kUsed, n, strata::poly::kGateSoftmaxLogitAdd, 1.0f,
                                     cache_b_ + size_t(il) * kExperts, nullptr, true, 0.0f, ids, w, st_,
                                     opt_.cache_bias_from_rank);
            return true;
        }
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
    bool guesses_ready_ = false;
    bool can_record_multi_ = true;
    bool last_in_step_guesses_ = false;
    mutable int last_can_record_n_ = 0;
    int before_direct_bell_calls_ = 0;
    float* cache_b_ = nullptr;
    uint16_t* tok_fp16_dev_ = nullptr;
    std::vector<const void*> halves_snap_at_seen_;
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    std::vector<float*> dense_bias_;
    std::vector<float*> route_logits_;
    std::vector<std::vector<float>> route_logits_host_;
};

// Minimal real-Engine fixture for Track R4-2: 1-slot Metal Doorbell in draft_step() for il = n_layer_
// with partial VRAM cache (8/16 experts cached, n_used = 8), exercising 0 misses, partial misses, all 8 misses,
// chained i = 0/1/2 draft steps, il = n_layer_ stats/use/recent bounds, metal_bell_ring_layer failure fallback,
// and exception-safety bell_unwind() before bell_serve().
class DraftBellEngine final : public strata::poly::Engine {
public:
    static constexpr int kEmbd = 64, kFf = 64, kExperts = 16, kUsed = 8, kTrunkLayers = 2, kDraftLayer = 2, kVocab = 16;
    static constexpr size_t kQ8RowBytes = (kEmbd / 32) * 34;
    static constexpr size_t kMatBytes = size_t(kFf) * kQ8RowBytes;
    static constexpr size_t kSlotBytes = ((3 * kMatBytes + 256 + 7) / 8) * 8;

    bool fail_route_card = false;
    bool throw_after_moe_card = false;
    bool last_used_bell = false;

    ~DraftBellEngine() override { n_swap_ = 0; }

    DraftBellEngine() {
        opt_.metal_optimize = true;
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = false;
        opt_.max_context = 64;
        opt_.window = 4;
        opt_.draft = true;
        opt_.draft_vocab = kVocab;
        opt_.expert_swaps = 0;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        freeze_experts_ = true;

        n_embd_ = kEmbd;
        n_ff_exp_ = kFf;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        n_vocab_ = kVocab;
        n_layer_ = kTrunkLayers;
        lo_ = 0;
        hi_ = kTrunkLayers;
        rows_ = 4;
        buf_rows_ = 32;
        n_moe_ = kTrunkLayers + 1;
        draft_ = true;
        block_layer_ = true;
        kv_rows_ = 64;

        workers_ = std::make_shared<strata::poly::Workers>(2);
        aside_ = std::make_unique<strata::poly::Aside>();
        route_tmp_.resize(size_t(2 * kExperts));
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        g::Event ev; ck(g::event_create(&ev, g::kEventDisableTiming)); ev_ = ev;
        ev_row_[0] = ev;

        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(kVocab) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.08f * std::sin(float(i) * 0.41f + 0.17f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        // State + hn_ (row 0 = model output, row 1 = draft own output).
        rec_n_ = 0;
        state_n_ = kEmbd;
        state_ = static_cast<float*>(dmalloc(size_t(1 + rows_) * kEmbd * sizeof(float), "draft state"));
        hn_ = state_;
        float* h_hn = static_cast<float*>(g::host_view(hn_));
        for (int i = 0; i < kEmbd; ++i) h_hn[i] = 0.04f * std::cos(float(i) * 0.23f + 0.3f);
        h_guess_ = static_cast<strata::poly::Likeliest*>(hmalloc(sizeof(strata::poly::Likeliest), "draft guess"));

        cur_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft cur"));
        r_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft r"));
        xn_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft xn"));
        fo_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft fo"));
        g_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * 2 * kFf * sizeof(float), "draft g"));
        h_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kFf * sizeof(float), "draft h"));
        d_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kEmbd * sizeof(float), "draft d"));
        rl_ = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "draft rl"));
        logits_ = static_cast<float*>(dmalloc(size_t(kVocab) * sizeof(float), "draft logits"));
        xq_ = dmalloc(size_t(rows_) * strata::kernels::native_q8_1_bytes(kEmbd), "draft xq");
        q8_ = dmalloc(size_t(rows_) * kUsed * strata::kernels::native_q8_1_bytes(kFf), "draft q8");
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "draft ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * sizeof(float), "draft wts"));
        d_slots_ = static_cast<void**>(dmalloc(size_t(kTrunkLayers + 1) * kExperts * sizeof(void*), "draft slots"));
        h_r_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft h_r"));
        h_rl_ = static_cast<float*>(hmalloc(size_t(rows_) * kExperts * sizeof(float), "draft h_rl"));
        h_x_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft h_x"));
        h_cpu_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft h_cpu"));

        // Shared-expert contribution vector (non-zero so we verify shared + GPU + CPU accumulation into fo_).
        shared_vec_ = static_cast<float*>(dmalloc(kEmbd * sizeof(float), "draft shared"));
        float* h_sh = static_cast<float*>(g::host_view(shared_vec_));
        for (int i = 0; i < kEmbd; ++i) h_sh[i] = 0.03f * std::sin(float(i) * 0.19f - 0.5f);

        // Output head matrix [kEmbd, kVocab] F32.
        float* head_w = static_cast<float*>(dmalloc(size_t(kVocab) * kEmbd * sizeof(float), "draft head"));
        float* h_head = static_cast<float*>(g::host_view(head_w));
        for (int v = 0; v < kVocab; ++v)
            for (int c = 0; c < kEmbd; ++c)
                h_head[size_t(v) * kEmbd + c] = 0.15f * std::cos(float(v * 11 + c * 3) * 0.17f);
        output_ = {head_w, 0u, kEmbd, kVocab, 1.0f};

        // Metal doorbell buffers (>= 1 slot).
        metal_bell_slots_ = kTrunkLayers;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(metal_bell_slots_) * sizeof(strata::poly::MetalBellSlot), "draft bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(metal_bell_slots_) * sizeof(strata::poly::MetalBellSlot));
        d_bell_ids_ = static_cast<int32_t*>(dmalloc(size_t(strata::poly::kMetalBellMaxJobs) * sizeof(int32_t), "draft bell ids"));
        const size_t bell_row_bytes = size_t(strata::poly::kMetalBellMaxRows) * kEmbd * sizeof(float);
        for (int p = 0; p < 2; ++p) {
            d_bell_x_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "draft bell x"));
            h_bell_x_[p] = static_cast<float*>(g::host_view(d_bell_x_[p]));
            d_bell_cpu_def_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "draft bell def"));
            h_bell_cpu_def_[p] = static_cast<float*>(g::host_view(d_bell_cpu_def_[p]));
        }
        d_bell_cpu_ = static_cast<float*>(dmalloc(bell_row_bytes, "draft bell cpu"));
        h_bell_cpu_ = static_cast<float*>(g::host_view(d_bell_cpu_));
        metal_bell_ready_ = true;

        auto fill_q8_matrix = [](uint8_t* dst, int seed) {
            const uint16_t fp16_small = 0x2400; // 2^-6 = 0.015625
            for (int row = 0; row < kFf; ++row) {
                for (int blk = 0; blk < kEmbd / 32; ++blk) {
                    uint8_t* b = dst + (size_t(row) * (kEmbd / 32) + size_t(blk)) * 34;
                    std::memcpy(b, &fp16_small, 2);
                    for (int q = 0; q < 32; ++q) {
                        const int v = ((seed * 19 + row * 7 + blk * 11 + q * 5) % 15) - 7;
                        b[2 + q] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
        };

        const size_t n_layers_total = size_t(kTrunkLayers + 1);
        host_exp_.assign(n_layers_total * kExperts * 3 * kMatBytes, 0);
        const size_t total_cached = n_layers_total * 8; // 8/16 experts cached per layer (50%)
        exp_ = static_cast<uint8_t*>(dmalloc(total_cached * kSlotBytes + 256, "draft exp arena"));
        std::memset(g::host_view(exp_), 0, total_cached * kSlotBytes + 256);

        layers_.resize(n_layers_total);
        clamp_exp_.assign(n_layers_total, INFINITY);
        clamp_shexp_.assign(n_layers_total, INFINITY);
        use_.assign(n_layers_total * kExperts, 0);
        recent_.assign(n_layers_total * kExperts, 0.f);
        n_swap_ = 1; // verify recent_ bounds & updates alongside use_

        size_t arena_off = 0;
        for (int il = 0; il < (int) n_layers_total; ++il) {
            Layer& L = layers_[(size_t) il];
            L.fixed = true;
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
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_gate) + size_t(e) * kMatBytes, il * 53 + e * 3 + 1);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_up) + size_t(e) * kMatBytes, il * 53 + e * 3 + 2);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_down) + size_t(e) * kMatBytes, il * 53 + e * 3 + 3);
            }
            for (int e = 0; e < 8; ++e) {
                uint8_t* dst = exp_ + arena_off;
                arena_off += kSlotBytes;
                uint8_t* hv = static_cast<uint8_t*>(g::host_view(dst));
                std::memcpy(hv, L.exp_gate + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + kMatBytes, L.exp_up + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + 2 * kMatBytes, L.exp_down + size_t(e) * kMatBytes, kMatBytes);
                L.slot[(size_t) e] = dst;
                ++cached_;
            }
        }
        draft_rl_ = static_cast<float*>(dmalloc(kExperts * sizeof(float), "draft rl src"));
        seqs_.resize(1);
    }

    // Configure draft router logits to select `n_cold` cold experts (8..8+n_cold-1) and `8 - n_cold` cached (0..).
    void set_draft_misses(int n_cold) {
        float* dst = static_cast<float*>(g::host_view(draft_rl_));
        for (int e = 0; e < kExperts; ++e) dst[e] = -4.0f - 0.05f * float(e);
        const int n_cached = kUsed - n_cold;
        for (int i = 0; i < n_cached; ++i) dst[i] = 5.0f - 0.1f * float(i);
        for (int i = 0; i < n_cold; ++i) dst[8 + i] = 4.5f - 0.1f * float(i);
    }
    void reset_counters() {
        stats_ = {};
        std::fill(use_.begin(), use_.end(), 0);
        std::fill(recent_.begin(), recent_.end(), 0.f);
    }
    void shrink_use_and_recent_to_trunk() {
        use_.assign(size_t(kTrunkLayers) * kExperts, 0);
        recent_.assign(size_t(kTrunkLayers) * kExperts, 0.f);
    }
    void restore_use_and_recent_full() {
        use_.assign(size_t(kTrunkLayers + 1) * kExperts, 0);
        recent_.assign(size_t(kTrunkLayers + 1) * kExperts, 0.f);
    }
    void reset_draft_card() { layers_[kDraftLayer].card = -1; }
    int8_t draft_card_state() const { return layers_[kDraftLayer].card; }
    int64_t use_at(int il, int e) const { return use_[size_t(il) * kExperts + size_t(e)]; }
    float recent_at(int il, int e) const { return recent_[size_t(il) * kExperts + size_t(e)]; }
    bool all_trunk_use_zero() const {
        for (size_t i = 0; i < size_t(kTrunkLayers) * kExperts; ++i)
            if (use_[i] != 0 || recent_[i] != 0.f) return false;
        return true;
    }
    bool bell_state_clean() const {
        return !draft_bell_pending_ && !bell_ && !bell_defer_ &&
               metal_bell_slot_ == -1 && metal_bell_prev_slot_ == -1 && metal_bell_active_slots_ == 0;
    }
    int64_t ahead_pos() const { return ahead_pos_; }
    int32_t ahead_tok() const { return ahead_tok_; }
    std::vector<float> read_logits() const {
        std::vector<float> out(kVocab);
        ck(g::memcpy_sync(out.data(), logits_, out.size() * sizeof(float), g::kDeviceToHost));
        return out;
    }

protected:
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
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

    bool route_card(int, int n, int32_t* ids, float* w) override {
        if (fail_route_card) return false;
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
        int ord[kExperts];
        for (int e = 0; e < kExperts; ++e) ord[e] = e;
        std::sort(ord, ord + kExperts, [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float wsum = 0.f;
        for (int k = 0; k < kUsed; ++k) { ids[k] = ord[k]; w[k] = p[ord[k]]; wsum += w[k]; }
        for (int k = 0; k < kUsed; ++k) w[k] /= wsum;
    }
    void moe_shared(const Layer&, int, int) override {
        strata::poly::copy2(shared_vec_, fo_, kEmbd, nullptr, nullptr, 0, st_);
    }

    // Mirrors Qwen4::draft_step() 1-slot Metal Doorbell ordering & fallback protocol directly on Engine::draft().
    void draft_step(int32_t token, int i) override {
        last_used_bell = false;
        Layer& L = layers_[(size_t) n_layer_];
        float* own = hn_ + kEmbd;
        float* direct_cur = static_cast<float*>(g::host_view(cur_));
        input(token, pos_ + i, direct_cur);
        // Combine token embedding + previous residual (hn_ for i==0, own for i>0) into r_ and xn_.
        strata::poly::copy2(cur_, r_, kEmbd, nullptr, nullptr, 0, st_);
        strata::poly::axpy(i == 0 ? hn_ : own, 0.5f, r_, kEmbd, true, st_);
        strata::poly::copy2(r_, xn_, kEmbd, draft_rl_, rl_, kExperts, st_);
        strata::kernels::native_quantize_q8_1(xn_, xq_, kEmbd, 1, st_);
        strata::poly::copy2(rl_, h_rl_, kExperts, xn_, h_x_, kEmbd, st_);

        const bool draft_bell = !all_cached() && bell_on(1) && card_moe(1) && L.card != 0 &&
                                metal_bell_slots_ >= 1 &&
                                strata::kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                strata::kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                strata::kernels::native_mmvq_ids_supported((int) L.d_type);
        const bool draft_card = (all_cached() && card_moe(1) && L.card != 0 &&
                                 strata::kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                 strata::kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                 strata::kernels::native_mmvq_ids_supported((int) L.d_type)) || draft_bell;
        if (draft_bell) {
            bell_ = true;
            bell_defer_ = false;
            metal_bell_base_ = g::metal::bell_begin_pass(static_cast<g::Stream>(st_), 1);
            metal_bell_active_slots_ = 1;
            if (metal_bell_ring_layer(L, n_layer_, 1, 0, /*defer_cur=*/false)) {
                metal_bell_slot_ = 0;
                metal_bell_prev_slot_ = -1;
                draft_bell_pending_ = true;
                bell_counts_ |= true;
                last_used_bell = true;
                moe_shared(L, n_layer_, 1);
                tok_ = nullptr;
                moe_card(L, n_layer_, 1);
                metal_bell_slot_ = -1;
                metal_bell_prev_slot_ = -1;
                if (throw_after_moe_card) throw std::runtime_error("injected draft_step failure before bell_serve");
            } else {
                metal_bell_active_slots_ = 0;
                bell_ = false;
                draft_bell_pending_ = false;
                ck(g::event_record(static_cast<g::Event>(ev_), static_cast<g::Stream>(st_)));
                moe_shared(L, n_layer_, 1);
                tok_ = nullptr;
                if (moe(L, n_layer_, 1)) moe_add(1);
            }
        } else {
            if (!draft_card) ck(g::event_record(static_cast<g::Event>(ev_), static_cast<g::Stream>(st_)));
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            if (!(draft_card && moe_card(L, n_layer_, 1))) {
                if (draft_card) ck(g::event_record(static_cast<g::Event>(ev_), static_cast<g::Stream>(st_)));
                if (moe(L, n_layer_, 1)) moe_add(1);
            }
        }
        strata::poly::axpy(fo_, 1.0f, r_, kEmbd, true, st_);
        strata::poly::copy2(r_, own, kEmbd, nullptr, nullptr, 0, st_);
        lin(output_, r_, logits_, 1);
    }

private:
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    float* shared_vec_ = nullptr;
    float* draft_rl_ = nullptr;
};

// Minimal real-Engine fixture for Engine::step() Metal Doorbell: 12 layers (0 dense, 1..10 MoE, 11 dense),
// 4 sequences, real Q8_0 experts (50% cached in VRAM, 50% cold on CPU), verifying chunked & unchunked whole-pass
// recording, direct fallback on recording failure, bell_defer_ on vs off, GPU --cache-bias, and trim_step_graphs()
// eviction cleanup + partial chunk eviction recovery.
class StepBellEngine : public strata::poly::Engine {
public:
    static constexpr int kEmbd = 64, kFf = 64, kExperts = 4, kUsed = 2, kLayers = 12, kMoeLayers = 10;
    static constexpr int kVocab = 16, kSeqs = 4;
    static constexpr size_t kQ8RowBytes = (kEmbd / 32) * 34;
    static constexpr size_t kMatBytes = size_t(kFf) * kQ8RowBytes;
    static constexpr size_t kSlotBytes = ((3 * kMatBytes + 256 + 7) / 8) * 8;

    bool tail_by_rows_flag = false;
    bool bell_defer_ok_flag = true;

    StepBellEngine() {
        opt_.metal_optimize = true;
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = true;
        opt_.max_context = 64;
        opt_.window = 4;
        opt_.batch = kSeqs - 1;
        opt_.expert_swaps = 0;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        freeze_experts_ = true;

        n_embd_ = kEmbd;
        n_ff_exp_ = kFf;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        n_vocab_ = kVocab;
        n_layer_ = kLayers;
        lo_ = 0;
        hi_ = kLayers;
        rows_ = 8;
        buf_rows_ = 32;
        n_moe_ = kMoeLayers;
        kv_rows_ = 64;

        workers_ = std::make_shared<strata::poly::Workers>(2);
        aside_ = std::make_unique<strata::poly::Aside>();
        defer_aside_ = std::make_unique<strata::poly::Aside>();
        route_tmp_.resize(size_t(2 * kExperts));
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        for (int k = 0; k < 2; ++k) {
            g::Event ev; ck(g::event_create(&ev, g::kEventDisableTiming));
            ev_row_[k] = ev;
        }
        ev_ = ev_row_[0];

        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(kVocab) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.05f * std::sin(float(i) * 0.37f + 0.13f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        r_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "step r"));
        xn_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "step xn"));
        fo_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "step fo"));
        g_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * 2 * kFf * sizeof(float), "step g"));
        h_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kFf * sizeof(float), "step h"));
        d_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kEmbd * sizeof(float), "step d"));
        rl_ = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "step rl"));
        xq_ = dmalloc(size_t(rows_) * strata::kernels::native_q8_1_bytes(kEmbd), "step xq");
        q8_ = dmalloc(size_t(rows_) * kUsed * strata::kernels::native_q8_1_bytes(kFf), "step q8");
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "step ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * sizeof(float), "step wts"));
        d_slots_ = static_cast<void**>(dmalloc(size_t(kLayers) * kExperts * sizeof(void*), "step slots"));
        at_ = static_cast<long long*>(dmalloc(size_t(rows_) * 2 * sizeof(long long), "step at"));
        h_at_stride_ = size_t(rows_) * 2;
        h_at_ = static_cast<long long*>(hmalloc(2 * h_at_stride_ * sizeof(long long), "step h_at"));
        h_r_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_r"));
        h_rl_ = static_cast<float*>(hmalloc(size_t(rows_) * kExperts * sizeof(float), "step h_rl"));
        h_x_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_x"));
        h_cpu_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_cpu"));
        h_ids_ = static_cast<int32_t*>(hmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "step h_ids"));
        h_wts_ = static_cast<float*>(hmalloc(size_t(rows_) * kUsed * sizeof(float), "step h_wts"));
        for (int p = 0; p < 2; ++p) {
            h_x_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_x_def"));
            h_cpu_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_cpu_def"));
        }

        wlogits_rows_ = rows_;
        wlogits_ = static_cast<float*>(dmalloc(size_t(rows_) * kVocab * sizeof(float), "step wlogits"));
        h_wlogits_ = static_cast<float*>(hmalloc(size_t(rows_) * kVocab * sizeof(float), "step h_wlogits"));
        logits_ = static_cast<float*>(dmalloc(size_t(kVocab) * sizeof(float), "step logits"));
        h_logits_ = static_cast<float*>(hmalloc(size_t(kVocab) * sizeof(float), "step h_logits"));
        d_picks_ = static_cast<strata::poly::Likeliest*>(
            dmalloc(size_t(rows_) * sizeof(strata::poly::Likeliest), "step d_picks"));
        h_picks_ = static_cast<strata::poly::Likeliest*>(
            hmalloc(size_t(rows_) * sizeof(strata::poly::Likeliest), "step h_picks"));

        float* head_w = static_cast<float*>(dmalloc(size_t(kVocab) * kEmbd * sizeof(float), "step head"));
        float* h_head = static_cast<float*>(g::host_view(head_w));
        for (int v = 0; v < kVocab; ++v)
            for (int c = 0; c < kEmbd; ++c)
                h_head[size_t(v) * kEmbd + c] = 0.12f * std::cos(float(v * 7 + c * 5) * 0.19f + 0.1f);
        output_ = {head_w, 0u, kEmbd, kVocab, 1.0f};

        metal_bell_slots_ = kMoeLayers;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot), "step bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot));
        d_bell_ids_ = static_cast<int32_t*>(
            dmalloc(size_t(strata::poly::kMetalBellMaxJobs) * sizeof(int32_t), "step bell ids"));
        const size_t bell_row_bytes = size_t(strata::poly::kMetalBellMaxRows) * kEmbd * sizeof(float);
        for (int p = 0; p < 2; ++p) {
            d_bell_x_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "step bell x"));
            h_bell_x_[p] = static_cast<float*>(g::host_view(d_bell_x_[p]));
            d_bell_cpu_def_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "step bell def"));
            h_bell_cpu_def_[p] = static_cast<float*>(g::host_view(d_bell_cpu_def_[p]));
        }
        d_bell_cpu_ = static_cast<float*>(dmalloc(bell_row_bytes, "step bell cpu"));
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
        exp_ = static_cast<uint8_t*>(dmalloc(total_cached * kSlotBytes + 256, "step exp arena"));
        std::memset(g::host_view(exp_), 0, total_cached * kSlotBytes + 256);

        layers_.resize(kLayers);
        clamp_exp_.assign(kLayers, INFINITY);
        clamp_shexp_.assign(kLayers, INFINITY);
        use_.assign(size_t(kLayers) * kExperts, 0);
        dense_bias_.resize(kLayers, nullptr);
        route_logits_.resize(kLayers, nullptr);

        size_t arena_off = 0;
        for (int il = 0; il < kLayers; ++il) {
            Layer& L = layers_[il];
            L.fixed = true;
            std::vector<float> bias(kEmbd);
            for (int i = 0; i < kEmbd; ++i) bias[i] = 0.01f * float(il + 1) * std::cos(float(i) * 0.29f + float(il));
            dense_bias_[il] = static_cast<float*>(dmalloc(kEmbd * sizeof(float), "step dense bias"));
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

            std::vector<float> rl(size_t(rows_) * kExperts);
            for (int r = 0; r < rows_; ++r) {
                const bool odd = ((il + r) & 1) != 0;
                float* row = rl.data() + size_t(r) * kExperts;
                row[0] = odd ? 1.0f : 4.0f;
                row[1] = odd ? 4.0f : 1.0f;
                row[2] = odd ? 0.5f : 3.0f;
                row[3] = odd ? 3.0f : 0.5f;
            }
            route_logits_[il] = static_cast<float*>(dmalloc(rl.size() * sizeof(float), "step rlogits"));
            std::memcpy(g::host_view(route_logits_[il]), rl.data(), rl.size() * sizeof(float));
        }
        seqs_.resize(kSeqs);
        for (int s = 0; s < kSeqs; ++s) {
            seqs_[s].pos = 0;
            seqs_[s].kv_rows = 64;
            seqs_[s].kv_reach = 0;
        }
    }

    void reset_positions() {
        pos_ = 0;
        for (auto& q : seqs_) q.pos = 0;
    }

    std::vector<float> step_and_read(const std::vector<int>& seqs, const std::vector<int32_t>& toks, int defer_rank) {
        reset_positions();
        opt_.defer_rank = defer_rank;
        step(seqs.data(), toks.data(), int(seqs.size()));
        std::vector<float> out(seqs.size() * kVocab);
        for (size_t i = 0; i < seqs.size(); ++i)
            std::memcpy(out.data() + i * kVocab, logits_of(int(i)), kVocab * sizeof(float));
        return out;
    }

    void invalidate() { metal_invalidate_graphs(); }
    void reset_stats() { stats_ = {}; }
    void reset_use() { std::fill(use_.begin(), use_.end(), 0); }
    int64_t total_use(int e) const {
        int64_t s = 0;
        for (int il = 0; il < kLayers; ++il)
            if (layers_[il].moe) s += use_[size_t(il) * kExperts + size_t(e)];
        return s;
    }
    void set_rec_short(bool v) {
        rec_short_ = v;
        if (!v) rec_off_ = 0;
    }
    void set_fail_after_first_chunk(bool v) { fail_after_first_chunk_ = v; }
    void set_workers(int threads) { workers_ = std::make_shared<strata::poly::Workers>(threads); }
    bool test_in_step_bell_on(int n, int defer_rank) {
        const int prev_defer = opt_.defer_rank;
        const bool prev_step = in_step_;
        opt_.defer_rank = defer_rank;
        in_step_ = true;
        const bool ok = bell_on(n);
        in_step_ = prev_step;
        opt_.defer_rank = prev_defer;
        return ok;
    }
    void set_cache_bias(float cb, int from_rank = 0, float cons_bias = 0.f) {
        opt_.cache_bias = cb;
        opt_.cache_bias_from_rank = from_rank;
        opt_.consensus_bias = cons_bias;
        if (cb > 0.f || cons_bias > 0.f) bias_rl_.assign(kExperts, 0.f);
        else bias_rl_.clear();
        if (cb > 0.f) slots_moved();
    }
    bool test_consensus_active(int il, int n, bool in_step, bool in_step_guesses) {
        const bool prev_s = in_step_, prev_g = in_step_guesses_;
        in_step_ = in_step;
        in_step_guesses_ = in_step_guesses;
        const bool ok = consensus_routing_active(il, n);
        in_step_ = prev_s;
        in_step_guesses_ = prev_g;
        return ok;
    }
    void set_consensus_test_logits(bool enable) {
        for (int il = 0; il < kLayers; ++il) {
            if (!layers_[il].moe) continue;
            std::vector<float> rl(size_t(rows_) * kExperts);
            for (int r = 0; r < rows_; ++r) {
                float* row = rl.data() + size_t(r) * kExperts;
                if (enable) {
                    if (r == 0) {
                        // Row 0: cold e2 (5.0) is Top-1 -> enters C_forced; VRAM e0 (3.5) is #2.
                        row[0] = 3.5f; row[1] = 1.0f; row[2] = 5.0f; row[3] = 0.5f;
                    } else {
                        // Rows 1..3: VRAM e0 (5.0) is Top-1; cold e3 (3.0) beats cold e2 (2.0) without consensus,
                        // but with consensus_bias=1.5 e2 gets 3.5 > 3.0 and converges onto row 0's forced e2!
                        row[0] = 5.0f; row[1] = 0.5f; row[2] = 2.0f; row[3] = 3.0f;
                    }
                } else {
                    const bool odd = ((il + r) & 1) != 0;
                    row[0] = odd ? 1.0f : 4.0f;
                    row[1] = odd ? 4.0f : 1.0f;
                    row[2] = odd ? 0.5f : 3.0f;
                    row[3] = odd ? 3.0f : 0.5f;
                }
            }
            std::memcpy(g::host_view(route_logits_[il]), rl.data(), rl.size() * sizeof(float));
        }
    }
    size_t step_pass_count() const { return step_passes_.size(); }
    size_t step_used_count() const { return step_used_.size(); }
    size_t chunk_slot_count() const { return metal_bell_chunk_slots_.size(); }
    size_t graph_count() const { return graphs_.size(); }
    bool has_null_step_pass() const {
        for (const auto& [k, g] : step_passes_)
            if (!g) return true;
        return false;
    }
    std::vector<std::pair<int, int>> sorted_chunk_slots() const {
        std::vector<std::pair<int, int>> out;
        for (const auto& [gptr, range] : metal_bell_chunk_slots_) out.push_back(range);
        std::sort(out.begin(), out.end());
        return out;
    }
    void run_trim_step_graphs(size_t keep, bool all) { trim_step_graphs(keep, all); }
    // Simulate partial chunk corruption: drop one chunk from step_passes_ (destroying it) or erase a slot entry.
    void corrupt_remove_middle_chunk() {
        for (auto it = step_passes_.begin(); it != step_passes_.end(); ++it) {
            if (!it->second) continue;
            auto sit = metal_bell_chunk_slots_.find(it->second);
            if (sit != metal_bell_chunk_slots_.end() && sit->second.first > 0) {
                void* g = it->second;
                step_passes_.erase(it);
                graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
                rec_made_.erase(g);
                step_used_.erase(g);
                metal_bell_chunk_slots_.erase(g);
                ck(g::graph_exec_destroy(static_cast<g::GraphExec>(g)));
                return;
            }
        }
    }
    void corrupt_erase_one_chunk_slot() {
        if (!metal_bell_chunk_slots_.empty()) metal_bell_chunk_slots_.erase(metal_bell_chunk_slots_.begin());
    }

    // Opt-in helper to test --batch-mtp + --defer-rank >= 0 + direct chunked Metal doorbell + rollback.
    void enable_batch_mtp_for_test() {
        if (guesses_ready_) return;
        opt_.batch_mtp = true;
        opt_.batch_mtp_mode = strata::poly::BatchMtpMode::kOn;
        draft_ = true;
        rec_n_ = kEmbd;
        state_n_ = rec_n_ + kEmbd;
        const size_t state_floats = state_n_ + size_t(rows_) * kEmbd;
        for (int s = 0; s < kSeqs; ++s) {
            seqs_[s].state = static_cast<float*>(dmalloc(state_floats * sizeof(float), "step seq state"));
            std::memset(g::host_view(seqs_[s].state), 0, state_floats * sizeof(float));
        }
        state_ = seqs_[0].state;
        hn_ = state_ + rec_n_;
        snap_dtype_ = strata::poly::SnapDtype::kF32;
        snap_stride_ = rec_n_;
        step_snap_slots_ = kSeqs;
        step_snap_ = static_cast<float*>(dmalloc(size_t(kSeqs) * snap_stride_ * sizeof(float), "step snap"));
        snap_ = step_snap_;
        step_h_ = static_cast<float*>(dmalloc(size_t(2 * kSeqs) * kEmbd * sizeof(float), "step h"));
        h_guesses_ = static_cast<strata::poly::Likeliest*>(
            hmalloc(size_t(kSeqs) * sizeof(strata::poly::Likeliest), "step guesses"));
        guesses_ready_ = true;
    }
    std::vector<float> step_guesses_and_read(const std::vector<int>& seqs, const std::vector<int32_t>& toks,
                                             const std::vector<int32_t>& guesses, int defer_rank,
                                             const std::vector<int>& kept) {
        reset_positions();
        opt_.defer_rank = defer_rank;
        step(seqs.data(), toks.data(), int(seqs.size()), guesses.data());
        int total_rows = 0;
        for (int32_t gtok : guesses) total_rows += (gtok >= 0 ? 2 : 1);
        std::vector<float> out(size_t(total_rows) * kVocab);
        for (int r = 0; r < total_rows; ++r)
            std::memcpy(out.data() + size_t(r) * kVocab, logits_of(r), kVocab * sizeof(float));
        if (!kept.empty()) {
            keep_step(kept.data());
            ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        }
        return out;
    }
    std::vector<float> read_seq_state_rec(int seq) {
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        std::vector<float> v(kEmbd);
        const float* p = (seq == bound_) ? state_ : seqs_[size_t(seq)].state;
        std::memcpy(v.data(), g::host_view(p), size_t(kEmbd) * sizeof(float));
        return v;
    }
    std::vector<float> tok_embed_ref(int32_t tok) const {
        std::vector<float> v(kEmbd);
        std::memcpy(v.data(), tok_table_.data() + size_t(tok) * kEmbd, size_t(kEmbd) * sizeof(float));
        return v;
    }
    void set_can_record_multi(bool v) { can_record_multi_ = v; }
    void set_can_direct_bell(bool v) { can_direct_bell_flag_ = v; }
    void set_image_lookback(int lb) { image_lookback_ = lb; }
    void set_test_image(int64_t at, int n) {
        img_rows_.resize(size_t(n) * kEmbd);
        for (size_t i = 0; i < img_rows_.size(); ++i)
            img_rows_[i] = 0.06f * std::cos(float(i) * 0.27f + 0.11f);
        images_.clear();
        images_.push_back({at, n, n, img_rows_.data()});
        ++images_set_;
    }
    void clear_test_images() {
        images_.clear();
        ++images_set_;
    }
    void set_pos_for_test(int64_t p) { pos_ = p; }
    void set_fixed_layer_override(int il) {
        if (fixed_layer_override_ >= 0 && fixed_layer_override_ < kLayers)
            layers_[size_t(fixed_layer_override_)].fixed = true;
        fixed_layer_override_ = il;
        if (fixed_layer_override_ >= 0 && fixed_layer_override_ < kLayers)
            layers_[size_t(fixed_layer_override_)].fixed = false;
    }
    void set_throw_at_layer(int il) { throw_at_layer_ = il; }
    int throw_at_layer() const { return throw_at_layer_; }
    void set_graphs(bool v) { opt_.graphs = v; }
    void set_defer_rank(int r) { opt_.defer_rank = r; }
    void set_snap_places(int p) { snap_places_ = p; }
    void set_win_for_test(int w) { win_ = w; }
    void clear_step_seqs_for_test() { step_seqs_.clear(); step_snap_idx_.clear(); }
    bool last_in_step_guesses() const { return last_in_step_guesses_; }
    int last_can_record_n() const { return last_can_record_n_; }
    int before_direct_bell_calls() const { return before_direct_bell_calls_; }
    int last_direct_bell_tokens_per_seq() const { return last_direct_bell_tokens_per_seq_; }
    void reset_direct_bell_calls() {
        before_direct_bell_calls_ = 0;
        last_direct_bell_tokens_per_seq_ = -1;
    }
    int keep_replay_calls() const { return keep_replay_calls_; }
    void reset_keep_replay_calls() { keep_replay_calls_ = 0; }
    bool bell_state_clean() const {
        return !bell_ && !bell_defer_ && metal_bell_active_slots_ == 0 &&
               metal_bell_slot_ == -1 && metal_bell_prev_slot_ == -1;
    }
    void configure_window_snapshots(strata::poly::SnapDtype dtype, int places) {
        enable_batch_mtp_for_test();
        snap_places_ = places;
        snap_dtype_ = dtype;
        if (dtype == strata::poly::SnapDtype::kFP16) {
            snap_stride_ = (rec_n_ + 15u) & ~size_t(15u);
            const size_t slots = size_t(std::max(places, kSeqs));
            snap_ = static_cast<float*>(dmalloc(slots * snap_stride_ * sizeof(uint16_t), "win fp16 snap"));
            if (!tok_fp16_dev_) {
                tok_fp16_dev_ = static_cast<uint16_t*>(
                    dmalloc(size_t(kVocab) * kEmbd * sizeof(uint16_t), "tok fp16 table"));
                uint16_t* hv = static_cast<uint16_t*>(g::host_view(tok_fp16_dev_));
                for (size_t i = 0; i < tok_table_.size(); ++i) {
                    const _Float16 h = static_cast<_Float16>(tok_table_[i]);
                    std::memcpy(hv + i, &h, sizeof(uint16_t));
                }
            }
        } else {
            snap_stride_ = rec_n_;
            const size_t slots = size_t(std::max(places, kSeqs));
            snap_ = static_cast<float*>(dmalloc(slots * snap_stride_ * sizeof(float), "win f32 snap"));
        }
        step_snap_ = snap_;
    }
    std::vector<float> window_and_read(const std::vector<int32_t>& toks, int defer_rank, int keep_n = 0) {
        bind(0);
        reset_positions();
        opt_.defer_rank = defer_rank;
        window(toks.data(), int(toks.size()));
        std::vector<float> out(toks.size() * kVocab);
        for (size_t i = 0; i < toks.size(); ++i)
            std::memcpy(out.data() + i * kVocab, logits_of(int(i)), kVocab * sizeof(float));
        if (keep_n > 0) {
            keep(keep_n);
            ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        } else {
            win_ = 0;
        }
        return out;
    }
    std::vector<float> eval_and_read(const std::vector<int32_t>& toks, bool want_logits, int defer_rank) {
        bind(0);
        reset_positions();
        opt_.defer_rank = defer_rank;
        eval(toks.data(), int(toks.size()), want_logits);
        if (!want_logits) {
            ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
            return {};
        }
        std::vector<float> out(kVocab);
        std::memcpy(out.data(), logits(), kVocab * sizeof(float));
        return out;
    }

    // Test Engine::run() window() halves branch with 16-bit FP16 snapshots (tight 3 * snap_stride_ * 2B allocation).
    std::vector<float> test_window_halves_fp16(const std::vector<int32_t>& toks4, int keep_n) {
        enable_batch_mtp_for_test();
        metal_invalidate_graphs();
        bind(0);
        reset_positions();
        opt_.defer_rank = -1;
        opt_.window = 4;
        snap_places_ = 3;
        snap_dtype_ = strata::poly::SnapDtype::kFP16;
        snap_stride_ = (rec_n_ + 15u) & ~size_t(15u);
        const size_t tight_bytes = size_t(snap_places_) * snap_stride_ * sizeof(uint16_t);
        snap_ = static_cast<float*>(dmalloc(tight_bytes, "tight fp16 win snap"));
        step_snap_ = snap_;
        if (!tok_fp16_dev_) {
            tok_fp16_dev_ = static_cast<uint16_t*>(
                dmalloc(size_t(kVocab) * kEmbd * sizeof(uint16_t), "tok fp16 table"));
            uint16_t* hv = static_cast<uint16_t*>(g::host_view(tok_fp16_dev_));
            for (size_t i = 0; i < tok_table_.size(); ++i) {
                const _Float16 h = static_cast<_Float16>(tok_table_[i]);
                std::memcpy(hv + i, &h, sizeof(uint16_t));
            }
        }
        halves_ = true;
        halves_snap_at_seen_.clear();
        window(toks4.data(), int(toks4.size()));
        keep(keep_n);
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        halves_ = false;
        snap_dtype_ = strata::poly::SnapDtype::kF32;
        snap_stride_ = rec_n_;
        snap_ = static_cast<float*>(dmalloc(size_t(kSeqs) * snap_stride_ * sizeof(float), "step snap restore"));
        step_snap_ = snap_;
        return read_seq_state_rec(0);
    }
    const std::vector<const void*>& halves_snap_at_seen() const { return halves_snap_at_seen_; }
    size_t fp16_snap_stride_bytes() const { return ((kEmbd + 15u) & ~size_t(15u)) * sizeof(uint16_t); }
    std::vector<float> tok_embed_fp16_ref(int32_t tok) const {
        std::vector<float> v(kEmbd);
        for (int i = 0; i < kEmbd; ++i)
            v[i] = static_cast<float>(static_cast<_Float16>(tok_table_[size_t(tok) * kEmbd + i]));
        return v;
    }

protected:
    void on_end_capture() override {
        if (fail_after_first_chunk_) {
            rec_short_ = true;
            fail_after_first_chunk_ = false;
        }
    }
    bool bells() const override { return true; }
    bool batch_heads() const override { return true; }
    bool rows_snaps() const override { return guesses_ready_; }
    bool tail_by_rows() const override { return tail_by_rows_flag; }
    bool metal_bell_defer_ok() const override { return bell_defer_ok_flag; }
    bool card_cache_bias() const override { return true; }
    bool can_record(int n) const override {
        last_can_record_n_ = n;
        return n <= 1 || can_record_multi_;
    }
    bool can_direct_bell(int n = 1) const override {
        if (!can_direct_bell_flag_) return false;
        if (!in_step_ && image_lookback_ > 0 && !images_.empty()) {
            const bool hits_image = std::any_of(images_.begin(), images_.end(), [&](const strata::poly::Image& im) {
                return im.at < pos_ + n && im.at + im.n > pos_ - image_lookback_;
            });
            if (hits_image) return false;
        }
        return true;
    }
    void on_before_direct_bell(const int*, int, int tokens_per_seq = 2) override {
        ++before_direct_bell_calls_;
        last_direct_bell_tokens_per_seq_ = tokens_per_seq;
    }
    void on_keep_replay(bool active) override {
        in_keep_replay_ = active;
        if (active) ++keep_replay_calls_;
    }
    void draft_rows(const int32_t*, int, int) override {}
    void draft_rows_of(const Row*, const int32_t*, int, strata::poly::Likeliest*) override {}
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = size_t(n_expert_);
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "step cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return guesses_ready_ ? kEmbd : 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return kEmbd; }
    int streams() const override { return 1; }
    void output_rows(int r0, int m, float* dst) override {
        strata::poly::copy2(r_ + size_t(r0) * kEmbd, dst, m * kEmbd, nullptr, nullptr, 0, st_);
    }
    void save_layer(int, int64_t, uint8_t*) override {}

    void layer_head(Layer& L, int il, int n) override {
        if (throw_at_layer_ == il) throw std::runtime_error("injected layer_head failure");
        if (il == 0) {
            last_in_step_guesses_ = in_step_guesses_;
            if (guesses_ready_ && rows_of_) {
                for (int r = 0; r < n; ++r) {
                    float* st_dst = seq_state(rows_of_[r].seq, state_);
                    strata::poly::copy2(r_ + size_t(r) * kEmbd, st_dst, kEmbd, nullptr, nullptr, 0, st_);
                    if (rows_of_[r].snap) {
                        strata::poly::copy2(st_dst, rows_of_[r].snap, kEmbd, nullptr, nullptr, 0, st_);
                    }
                }
            } else if (guesses_ready_ && !rows_of_) {
                strata::poly::copy2(r_ + size_t(n - 1) * kEmbd, state_, kEmbd, nullptr, nullptr, 0, st_);
                if (snap_bits_ != 0 && snap_at_ != nullptr) {
                    if (snap_dtype_ == strata::poly::SnapDtype::kFP16 && tok_fp16_dev_ && tok_) {
                        halves_snap_at_seen_.push_back(snap_at_);
                        size_t slot = 0;
                        for (int r = 0; r < n; ++r) {
                            if ((snap_bits_ >> r) & 1u) {
                                void* dst = snap_ptr(snap_at_, slot * snap_stride_);
                                ck(g::memcpy_async(dst, tok_fp16_dev_ + size_t(tok_[r]) * kEmbd,
                                                   size_t(kEmbd) * sizeof(uint16_t), g::kDeviceToDevice,
                                                   static_cast<g::Stream>(st_)));
                                ++slot;
                            }
                        }
                    } else if (snap_dtype_ == strata::poly::SnapDtype::kF32) {
                        size_t slot = 0;
                        for (int r = 0; r < n; ++r) {
                            if ((snap_bits_ >> r) & 1u) {
                                float* dst = static_cast<float*>(snap_ptr(snap_at_, slot * snap_stride_));
                                strata::poly::copy2(r_ + size_t(r) * kEmbd, dst, kEmbd, nullptr, nullptr, 0, st_);
                                ++slot;
                            }
                        }
                    }
                }
            }
        }
        if (!L.moe) {
            for (int r = 0; r < n; ++r)
                strata::poly::axpy(dense_bias_[il], 1.0f, r_ + size_t(r) * kEmbd, kEmbd, true, st_);
            return;
        }
        if (il == 2 && !in_step_ && !images_.empty()) {
            // Simulate Qwen4::turns() / block_turns() synchronous stream sync when images overlap lookback window:
            // would deadlock Metal GPU if direct bell had not been safely rejected!
            const bool hits_image = std::any_of(images_.begin(), images_.end(), [&](const strata::poly::Image& im) {
                return im.at < pos_ + n && im.at + im.n > pos_ - image_lookback_;
            });
            if (hits_image) ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        }
        const int r0 = (rows_of_ && n_rows_of_ > 0 && rows_of_[0].seq >= 0 && rows_of_[0].seq + n <= rows_)
                           ? rows_of_[0].seq
                           : 0;
        strata::poly::copy2(r_, xn_, n * kEmbd, route_logits_[il] + size_t(r0) * kExperts, rl_, n * kExperts, st_);
        strata::kernels::native_quantize_q8_1(xn_, xq_, kEmbd, n, st_);
        if (!((whole_rec_ || metal_bell_in_pass()) && bell_)) {
            strata::poly::copy2(rl_, h_rl_, n * kExperts, xn_, h_x_, n * kEmbd, st_);
        }
    }
    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (consensus_routing_active(il, n) && d_slots_ && !h_slots_.empty()) {
            strata::poly::route_rows_consensus(rl_, d_slots_ + size_t(il) * kExperts, kExperts, kUsed, n, 1.0f,
                                               opt_.cache_bias, opt_.consensus_bias, opt_.cache_bias_from_rank, true,
                                               0.0f, ids, w, st_);
            return true;
        }
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, kExperts, kUsed, n, strata::poly::kGateSoftmaxLogitAdd, 1.0f,
                                     cache_b_ + size_t(il) * kExperts, nullptr, true, 0.0f, ids, w, st_,
                                     opt_.cache_bias_from_rank);
            return true;
        }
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

protected:
    bool in_keep_replay_ = false;

private:
    bool fail_after_first_chunk_ = false;
    bool guesses_ready_ = false;
    bool can_record_multi_ = true;
    bool can_direct_bell_flag_ = true;
    int image_lookback_ = 0;
    int fixed_layer_override_ = -1;
    int throw_at_layer_ = -1;
    bool last_in_step_guesses_ = false;
    mutable int last_can_record_n_ = 0;
    int before_direct_bell_calls_ = 0;
    int last_direct_bell_tokens_per_seq_ = -1;
    int keep_replay_calls_ = 0;
    float* cache_b_ = nullptr;
    uint16_t* tok_fp16_dev_ = nullptr;
    std::vector<const void*> halves_snap_at_seen_;
    std::vector<float> img_rows_;
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    std::vector<float*> dense_bias_;
    std::vector<float*> route_logits_;
};

// Extension of StepBellEngine wired to a real paged UVA BasinKvPool (res=64, max_seq_len=256)
// across two attention+MoE layers in separate doorbell chunks, verifying zero-sync Contract S2 short- and
// long-context block-boundary crossings, real attend() parity, CoW eviction on on_after_keep(), and stale
// truncation recovery under Engine::run() direct chunked Metal Doorbell.
class BasinRunDirectBellEngine final : public StepBellEngine {
public:
    static constexpr int kAttnLayer0 = 3;
    static constexpr int kAttnLayer1 = 7;
    static constexpr int kBkvLayers = 2;
    static constexpr int kHeadQ = 4;
    static constexpr int kHeadKv = 2;
    static constexpr int kHeadDim = 32;
    static constexpr int kBlockSize = 16;
    static constexpr int kSinkBlocks = 1;
    static constexpr int kSparseBlocks = 1;
    static constexpr int kLocalBlocks = 2;
    static constexpr int kMaxSeqLen = 256;
    static constexpr int kPoolBlocks = 32;

    explicit BasinRunDirectBellEngine(int pool_blocks = kPoolBlocks) {
        opt_.max_context = kMaxSeqLen;
        kv_rows_ = kMaxSeqLen;
        for (auto& q : seqs_) q.kv_rows = kMaxSeqLen;
        configure_window_snapshots(strata::poly::SnapDtype::kF32, 3);
        set_can_record_multi(false);

        strata::poly::BasinKvConfig cfg;
        cfg.n_seqs = 1;
        cfg.n_layers = kBkvLayers;
        cfg.n_head_q = kHeadQ;
        cfg.n_head_kv = kHeadKv;
        cfg.head_dim = kHeadDim;
        cfg.block_size = kBlockSize;
        cfg.sink_blocks = kSinkBlocks;
        cfg.sparse_blocks = kSparseBlocks;
        cfg.local_blocks = kLocalBlocks;
        cfg.max_seq_len = kMaxSeqLen;
        cfg.pool_blocks = pool_blocks;
        basinkv_ = std::make_unique<strata::poly::BasinKvPool>();
        basinkv_->init(cfg);

        const size_t q_floats = size_t(rows_) * kHeadQ * kHeadDim;
        const size_t kv_floats = size_t(rows_) * kHeadKv * kHeadDim;
        d_bkv_q_ = static_cast<float*>(dmalloc(q_floats * sizeof(float), "bkv test q"));
        d_bkv_k_ = static_cast<float*>(dmalloc(kv_floats * sizeof(float), "bkv test k"));
        d_bkv_v_ = static_cast<float*>(dmalloc(kv_floats * sizeof(float), "bkv test v"));
        for (int bl = 0; bl < kBkvLayers; ++bl)
            d_bkv_att_[bl] = static_cast<float*>(dmalloc(q_floats * sizeof(float), "bkv test att"));
        float* hq = static_cast<float*>(g::host_view(d_bkv_q_));
        float* hk = static_cast<float*>(g::host_view(d_bkv_k_));
        float* hv = static_cast<float*>(g::host_view(d_bkv_v_));
        for (size_t i = 0; i < q_floats; ++i) hq[i] = 0.25f * std::sin(float(i) * 0.13f + 0.2f);
        for (size_t i = 0; i < kv_floats; ++i) {
            hk[i] = 0.20f * std::cos(float(i) * 0.17f + 0.1f);
            hv[i] = 0.20f * std::sin(float(i) * 0.19f - 0.3f);
        }
    }

    ~BasinRunDirectBellEngine() override {
        if (st_) (void) g::stream_synchronize(static_cast<g::Stream>(st_));
        if (basinkv_) basinkv_->destroy();
    }

    bool basinkv_paged_uva() const { return basinkv_ && basinkv_->is_paged() && basinkv_->is_using_uva(); }
    int32_t basinkv_resident_tokens() const { return basinkv_->resident_tokens(); }
    int32_t basinkv_seq_len(int bl) const { return basinkv_->seq_len_seq(0, bl); }
    void check_basinkv_oom() { basinkv_->check_pool_oom(st_); }
    uint64_t capture_cow(int32_t prefix_len) { return basinkv_->capture_prefix_cow(0, prefix_len, st_); }
    bool has_cow(uint64_t snap_id) const { return basinkv_->has_prefix_cow(snap_id); }
    int32_t free_blocks() { return basinkv_->pool_free_blocks(st_); }
    int bell_segmented_calls() const { return bell_segmented_calls_; }
    void reset_bell_segmented_calls() { bell_segmented_calls_ = 0; }
    void sync_stream() { ck(g::stream_synchronize(static_cast<g::Stream>(st_))); }

    std::vector<float> read_att_out(int bl, int n) {
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        std::vector<float> out(size_t(n) * kHeadQ * kHeadDim);
        ck(g::memcpy_sync(out.data(), d_bkv_att_[bl], out.size() * sizeof(float), g::kDeviceToHost));
        return out;
    }

    void prefill_tokens(int count) {
        std::vector<int32_t> chunk;
        for (int done = 0; done < count;) {
            const int m = std::min(rows_, count - done);
            chunk.resize(size_t(m));
            for (int i = 0; i < m; ++i) chunk[size_t(i)] = (done + i) % kVocab;
            eval(chunk.data(), m, /*want_logits=*/false);
            done += m;
        }
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }

protected:
    bool can_direct_bell(int n = 1) const override {
        return StepBellEngine::can_direct_bell(n) && basinkv_ && basinkv_->is_using_uva();
    }

    void on_before_direct_bell(const int* seqs, int n, int tokens_per_seq = 2) override {
        StepBellEngine::on_before_direct_bell(seqs, n, tokens_per_seq);
        if (!basinkv_) return;
        basinkv_->join_all_pending(st_);
        basinkv_->sync_host_state(st_);
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int64_t s_pos = (s == bound_) ? pos_ : seqs_[size_t(s)].pos;
            for (int bl = 0; bl < kBkvLayers; ++bl) {
                if (basinkv_->seq_len_seq(s, bl) > static_cast<int32_t>(s_pos))
                    basinkv_->truncate_layer_seq(s, bl, static_cast<int32_t>(s_pos), st_);
            }
        }
        basinkv_->ensure_decode_headroom(seqs, n, std::max(1, tokens_per_seq), st_);
    }

    void on_keep_truncate(int64_t new_pos, int, int) override {
        if (!basinkv_) return;
        for (int bl = 0; bl < kBkvLayers; ++bl)
            basinkv_->truncate_layer_seq(bound_, bl, static_cast<int32_t>(new_pos), st_);
    }

    void on_after_keep(int64_t) override {
        if (!basinkv_) return;
        if (basinkv_->is_paged() && !metal_bell_in_pass()) {
            const int32_t s = bound_;
            basinkv_->ensure_decode_headroom(&s, 1, 1, st_, /*allow_sync=*/true);
        }
    }

    void on_reset() override {
        if (basinkv_) basinkv_->reset_seq(bound_, st_);
    }

    void layer_head(Layer& L, int il, int n) override {
        if (throw_at_layer() == il) throw std::runtime_error("injected layer_head failure");
        const int bl = (il == kAttnLayer0) ? 0 : ((il == kAttnLayer1) ? 1 : -1);
        if (bl >= 0 && basinkv_) {
            const int res = basinkv_->resident_tokens();
            const size_t kv_stride = size_t(kHeadKv) * kHeadDim;
            const size_t hq_stride = size_t(kHeadQ) * kHeadDim;
            const float scale = 1.f / std::sqrt(float(kHeadDim));
            uint16_t* hk = basinkv_->hot_k_seq(bound_, bl);
            uint16_t* hv = basinkv_->hot_v_seq(bound_, bl);
            if (n == 1) {
                basinkv_->append_decode_token_seq_f32(bound_, bl, d_bkv_k_, d_bkv_v_, static_cast<int32_t>(pos_), st_);
                const int64_t epos = basinkv_->effective_pos(pos_);
                strata::poly::attend(d_bkv_q_, hk, hv, epos, 1, nullptr, 1, d_bkv_att_[bl],
                                     kHeadDim, kHeadQ, kHeadKv, scale, st_);
                basinkv_->submit_lookahead_seq_f32(bound_, bl, d_bkv_q_, st_);
            } else if (pos_ + n <= res && !metal_bell_in_pass()) {
                basinkv_->append_prefill_chunk_seq_f32(bound_, bl, d_bkv_k_, d_bkv_v_, static_cast<int32_t>(pos_), n, st_);
                strata::poly::attend(d_bkv_q_, hk, hv, pos_, n, nullptr, n, d_bkv_att_[bl],
                                     kHeadDim, kHeadQ, kHeadKv, scale, st_);
            } else if (windowed_ || in_keep_replay_) {
                if (metal_bell_in_pass()) ++bell_segmented_calls_;
                for (int off = 0; off < n;) {
                    const int64_t cur_pos = pos_ + off;
                    const int rem_in_blk = kBlockSize - int(cur_pos % kBlockSize);
                    const int seg_n = std::min(n - off, rem_in_blk);
                    for (int t = 0; t < seg_n; ++t) {
                        const size_t row_off = size_t(off + t) * kv_stride;
                        basinkv_->append_decode_token_seq_f32(bound_, bl, d_bkv_k_ + row_off, d_bkv_v_ + row_off,
                                                              static_cast<int32_t>(cur_pos + t), st_);
                    }
                    const int64_t epos = basinkv_->effective_pos(cur_pos);
                    strata::poly::attend(d_bkv_q_ + size_t(off) * hq_stride, hk, hv, epos, seg_n, nullptr, seg_n,
                                         d_bkv_att_[bl] + size_t(off) * hq_stride,
                                         kHeadDim, kHeadQ, kHeadKv, scale, st_);
                    off += seg_n;
                }
                basinkv_->submit_lookahead_seq_f32(bound_, bl, d_bkv_q_ + size_t(n - 1) * hq_stride, st_);
            } else {
                basinkv_->append_prefill_chunk_seq_f32(bound_, bl, d_bkv_k_, d_bkv_v_, static_cast<int32_t>(pos_), n, st_);
                basinkv_->submit_lookahead_seq_f32(bound_, bl, d_bkv_q_ + size_t(n - 1) * hq_stride, st_);
            }
        }
        StepBellEngine::layer_head(L, il, n);
    }

private:
    std::unique_ptr<strata::poly::BasinKvPool> basinkv_;
    float* d_bkv_q_ = nullptr;
    float* d_bkv_k_ = nullptr;
    float* d_bkv_v_ = nullptr;
    float* d_bkv_att_[kBkvLayers] = {};
    int bell_segmented_calls_ = 0;
};

// Looped next_layer() subclass (Inkling2-like): core layers [2, 6) run 2 passes (14 MoE visits, 16 total visits),
// verifying direct bell execution across loop passes AND non-short-circuiting direct_ok scan on !L.fixed.
class LoopedDirectBellEngine final : public StepBellEngine {
public:
    static constexpr int kCoreStart = 2;
    static constexpr int kCoreEnd = 6;
    static constexpr int kNumPasses = 2;
    static constexpr int kTotalMoeVisits = 14;
    static constexpr int kTotalLayerVisits = 16;

    LoopedDirectBellEngine() {
        metal_bell_slots_ = kTotalMoeVisits;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(kTotalMoeVisits) * sizeof(strata::poly::MetalBellSlot), "looped bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(kTotalMoeVisits) * sizeof(strata::poly::MetalBellSlot));
        configure_window_snapshots(strata::poly::SnapDtype::kF32, 3);
        set_can_record_multi(false);
    }

    int loop_pass() const { return loop_pass_; }
    int layer_head_visits() const { return layer_head_visits_; }
    void reset_layer_head_visits() { layer_head_visits_ = 0; }

protected:
    int next_layer(int il) override {
        if (il == kCoreEnd - 1) {
            if (loop_pass_ + 1 < kNumPasses) {
                ++loop_pass_;
                return kCoreStart;
            }
            loop_pass_ = 0;
        }
        return il + 1;
    }
    int current_pass() const override { return loop_pass_; }
    void layer_head(Layer& L, int il, int n) override {
        ++layer_head_visits_;
        StepBellEngine::layer_head(L, il, n);
    }

private:
    int loop_pass_ = 0;
    int layer_head_visits_ = 0;
};

// Minimal fixture verifying Engine::alloc() --batch-mtp buffer gating (supports_batch_mtp()),
// at_ / step_h_ sizing, and moe_card() scratch sizing (g_, h_, q8_) when card_rows() > buf_rows_.
class BatchMtpAllocEngine final : public strata::poly::Engine {
public:
    struct Config {
        bool from_residual = true;
        bool can_batch_mtp = false;
        bool enable_batch_mtp = true;
        bool can_snap16 = false;
        strata::poly::BatchMtpMode batch_mtp_mode = strata::poly::BatchMtpMode::kOff;
        strata::poly::SnapDtype snap_dtype = strata::poly::SnapDtype::kF32;
        int batch_mtp_max_seqs = 2;
        float batch_mtp_min_hit = 0.60f;
        int defer_rank = -1;
        int window = 4;
        int batch = 3;
        int n_used = 1;
        int n_ff_exp = 64;
        int prompt_batch = 8;
        int hc = 1;
    };
    Config cfg;
    explicit BatchMtpAllocEngine(const Config& c) : cfg(c) {
        opt_.batch_mtp = cfg.enable_batch_mtp;
        opt_.batch_mtp_mode = cfg.batch_mtp_mode;
        opt_.batch_mtp_max_seqs = cfg.batch_mtp_max_seqs;
        opt_.batch_mtp_min_hit = cfg.batch_mtp_min_hit;
        opt_.snap_dtype = cfg.snap_dtype;
        opt_.defer_rank = cfg.defer_rank;
        opt_.batch = cfg.batch;
        opt_.window = cfg.window;
        opt_.max_context = 64;
        opt_.prompt_batch = cfg.prompt_batch;
        opt_.gpu_experts = false;
        opt_.metal_balanced = true;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        n_embd_ = 64;
        n_ff_ = 64;
        n_ff_exp_ = cfg.n_ff_exp;
        n_ff_shexp_ = 64;
        n_expert_ = std::max(2, cfg.n_used);
        n_used_ = cfg.n_used;
        n_vocab_ = 16;
        n_layer_ = 1;
        n_moe_ = 1;
        lo_ = 0;
        hi_ = 1;
        draft_ = true;
        layers_.resize(1);
        alloc();
    }
    bool has_step_snap() const { return step_snap_ != nullptr; }
    bool has_snap() const { return snap_ != nullptr; }
    bool snap_is_shared() const { return snap_ != nullptr && step_snap_ != nullptr && snap_ == step_snap_; }
    size_t snap_alloc_bytes() const { return snap_alloc_bytes_; }
    strata::poly::SnapDtype actual_snap_dtype() const { return snap_dtype_; }
    int step_snap_slots() const { return step_snap_slots_; }
    uint64_t snap_ovf_fallbacks() const { return snap_ovf_fallbacks_; }
    bool has_snap_ovf_buf() const { return d_snap_ovf_ != nullptr && h_snap_ovf_ != nullptr; }
    const void* snap_base_ptr() const { return step_snap_ ? step_snap_ : snap_; }
    void simulate_snap_ovf_and_check() {
        if (h_snap_ovf_) *h_snap_ovf_ = 1u;
        check_snap_overflow_and_fallback();
    }
    uint32_t read_snap_ovf() const { return h_snap_ovf_ ? *h_snap_ovf_ : 0u; }
    void set_all_cached_for_test(bool all) { cached_ = all ? (n_moe_ * n_expert_) : 0; }
    void set_defer_rank_for_test(int r) { opt_.defer_rank = r; }
    bool test_should_draft(int active_seqs) { return should_draft_step(active_seqs); }
    void test_record_step(int64_t d_gpu, int64_t d_cpu, double d_cpu_ms, double step_ms) {
        record_gate_step_stats(d_gpu, d_cpu, d_cpu_ms, step_ms);
    }
    void test_record_accept(int offered, int accepted) { record_gate_accept(offered, accepted); }
    bool has_step_h() const { return step_h_ != nullptr; }
    bool has_h_guesses() const { return h_guesses_ != nullptr; }
    int logit_rows_alloc() const { return wlogits_rows_; }
    int card_rows_alloc() const { return card_rows(); }
    size_t g_floats() const { return size_t(u_ - g_); }
    size_t h_floats() const { return size_t(d_ - h_); }
    bool check_at_rows(size_t rows) {
        for (size_t i = 0; i < rows * 2; ++i) h_at_[i] = (long long) i;
        return g::memcpy_sync(at_, h_at_, rows * 2 * sizeof(long long), g::kHostToDevice) == g::kSuccess;
    }
    bool check_step_h_rows(size_t rows) {
        if (!step_h_) return false;
        return g::memset_device(step_h_, 0, rows * size_t(draft_h_floats()) * sizeof(float)) == g::kSuccess;
    }
    bool check_q8_bytes(size_t bytes) {
        return g::memset_device(q8_, 0, bytes) == g::kSuccess;
    }

protected:
    bool draft_h_from_residual() const override { return cfg.from_residual; }
    bool supports_batch_mtp() const override { return cfg.can_batch_mtp; }
    bool supports_snap16() const override { return cfg.can_snap16; }
    int draft_h_floats() const override { return cfg.hc * n_embd_; }
    size_t recurrent_floats() const override { return 128; }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return std::max(64, cfg.hc * n_embd_); }
    int streams() const override { return cfg.hc; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

// Minimal Engine subclass verifying frequency-aware gradual shrink_host_ram(target_bytes) and Metal
// unified-memory direct zero-blit Engine::stage().
class HostShrinkEngine final : public strata::poly::Engine {
public:
    static constexpr int kExperts = 6;
    static constexpr size_t kMatBytes = size_t(64) << 10;   // 64 KiB per matrix (4 macOS pages)
    static constexpr size_t kExpBytes = 3 * kMatBytes;      // 192 KiB per expert

    HostShrinkEngine() {
        opt_.gpu_experts = true;
        opt_.ram_experts_mib = -2;
        n_embd_ = 64;
        n_ff_exp_ = 64;
        n_expert_ = kExperts;
        n_used_ = 2;
        n_layer_ = 1;
        n_moe_ = 1;
        lo_ = 0;
        hi_ = 1;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        workers_ = std::make_shared<strata::poly::Workers>(2);

        backing_.resize((size_t) kExperts * kExpBytes);
        for (int e = 0; e < kExperts; ++e) {
            std::memset(backing_.data() + (size_t) e * kMatBytes, 0x10 + e, kMatBytes);
            std::memset(backing_.data() + (size_t) (kExperts + e) * kMatBytes, 0x30 + e, kMatBytes);
            std::memset(backing_.data() + (size_t) (2 * kExperts + e) * kMatBytes, 0x50 + e, kMatBytes);
        }

        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
        L.gu_stride = L.u_stride = kMatBytes;
        L.gu_step = L.gu2();
        L.exp_gate = backing_.data();
        L.exp_up = backing_.data() + (size_t) kExperts * kMatBytes;
        L.exp_down = backing_.data() + (size_t) (2 * kExperts) * kMatBytes;
        L.slot.assign(kExperts, nullptr);
        L.slot[4] = static_cast<uint8_t*>(dmalloc(256, "test vram slot"));   // VRAM-cached: must never be dropped

        // Distinct scores: coldest -> hottest among droppable {0..3}: e=2 (0.005), e=1 (0.2), e=3 (2.0), e=0 (5.01).
        // e=4 is VRAM-cached and e=5 is locked (both have score 0.0f so any bug ignoring slot/locked would pick them first).
        recent_ = {5.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
        use_ = {10, 200, 5, 0, 0, 0};
        locked_ = {0, 0, 0, 0, 0, 1};
        locks_ready_.store(true, std::memory_order_release);

        stage_bytes_ = 2 * kExpBytes;
        stage_ = static_cast<uint8_t*>(dmalloc(stage_bytes_ + 256 + strata::poly::kTail, "test stage"));
        seqs_.resize(1);
    }

    bool pages_dropped_latched() const { return host_pages_dropped_; }
    bool host_dropped_empty() const { return host_dropped_.empty(); }
    uint8_t dropped_at(int e) const {
        return (size_t) e < host_dropped_.size() ? host_dropped_[(size_t) e] : 0;
    }
    void set_kept_all() { kept_.assign(kExperts, 1); }
    void clear_kept() { kept_.clear(); }
    void mark_reused(int il, size_t e) { clear_host_dropped(il, e); }
    void run_stage(const int32_t* experts, int m) {
        std::memset(g::host_view(stage_), 0xAA, stage_bytes_ + 256 + strata::poly::kTail);
        stage(layers_[0], experts, m, st_);
    }
    const uint8_t* stage_host_bytes() const { return static_cast<const uint8_t*>(g::host_view(stage_)); }
    bool has_stage_pins() const { return h_stage_[0] != nullptr || h_stage_[1] != nullptr; }
    size_t layer_gu_step() const { return layers_[0].gu_step; }

protected:
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 64; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> backing_;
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
            // Sub-512 MiB shrink deficit is absorbed by shrink hysteresis; >= 512 MiB (or target == 0) shrinks immediately.
            e.set_cache_bytes(size_t(1024) << 20);
            e.host = (uint64_t(4) << 30) - (uint64_t(256) << 20);
            require(!e.mind() && e.resizes == 0, "sub-512 MiB deficit should not thrash cache");
            e.host = (uint64_t(4) << 30) - (uint64_t(600) << 20);
            require(e.mind() && e.resizes == 1 && e.resized_to == (size_t(424) << 20),
                    "pressure >= 512 MiB did not immediately shrink by the host reserve deficit");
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
            // Adaptive <= 24 GiB balanced Metal budget: 1.5 GiB reserve on <= 16 GiB, total_ram/8 on (16, 24] GiB,
            // 48% hard Metal working-set cap on <= 24 GiB, and 100% unchanged 4 GiB / no cap above 24 GiB or unknown.
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            MemoryEngine e;
            e.total_ram = 0;
            require(e.host_reserve() == 4 * kGiB && e.small_cap() == SIZE_MAX,
                    "unknown RAM did not keep 4 GiB reserve and uncapped working set");
            e.total_ram = 24 * kGiB + 1;
            require(e.host_reserve() == 4 * kGiB && e.small_cap() == SIZE_MAX,
                    ">24 GiB RAM did not keep 4 GiB reserve and uncapped working set");

            // 16 GiB Apple Silicon Mac
            const size_t cap16 = size_t((16 * kGiB / 100) * 48 + ((16 * kGiB % 100) * 48) / 100);
            e.total_ram = 16 * kGiB;
            require(e.host_reserve() == 1536 * kMiB, "16 GiB Mac host reserve is not 1.5 GiB");
            require(e.small_cap() == cap16, "16 GiB Mac working-set cap is not 48% of RAM");

            // Busy 16 GB desktop (~2.6 GiB dense+KV used, ~3.5 GiB available host): gets 2.0 GiB headroom (not 0!)
            const size_t used_dense = size_t(2600) * kMiB;
            e.mock_metal_used = used_dense;
            e.host = 3584 * kMiB;
            require(e.headroom() == 3584 * kMiB - 1536 * kMiB,
                    "16 GiB busy desktop did not apply 1.5 GiB host reserve");

            // Quiet 16 GB desktop (~9 GiB available host): clamped to 48% hard Metal cap (7.68 GiB - 2.6 GiB)
            e.host = 9 * kGiB;
            require(e.headroom() == cap16 - used_dense,
                    "16 GiB quiet desktop was not clamped by 48% Metal working-set cap");

            // Over-cap Metal usage: 0 headroom even with ample host RAM
            e.mock_metal_used = 8 * kGiB;
            e.host = 6 * kGiB;
            require(e.headroom() == 0, "16 GiB over-cap Metal usage did not yield 0 headroom");

            // Host reading unavailable on 16 GiB Mac still enforces the 48% cap
            e.mock_metal_used = used_dense;
            e.host.reset();
            require(e.headroom() == cap16 - used_dense,
                    "16 GiB unknown host memory did not enforce 48% Metal working-set cap");

            // metal_mind_memory() on 16 GiB Mac: host-reserve shrink (with 512 MiB hysteresis), 48%-cap shrink, and capped 2-sample growth
            MemoryEngine p16;
            p16.total_ram = 16 * kGiB;
            p16.policy_fixture();
            p16.set_cache_bytes(size_t(1024) * kMiB);
            p16.mock_metal_used = used_dense + size_t(1024) * kMiB;
            p16.host = 1536 * kMiB - 256 * kMiB;
            require(!p16.mind() && p16.resizes == 0, "16 GiB sub-512 MiB dip should not thrash cache");
            p16.host = 1536 * kMiB - 600 * kMiB;
            require(p16.mind() && p16.resizes == 1 && p16.resized_to == (size_t(424) * kMiB),
                    "16 GiB pressure >= 512 MiB did not shrink by 1.5 GiB host-reserve deficit");

            // Exceeding 48% cap by >= 512 MiB shrinks cache immediately even when host memory looks plentiful
            // (while small < 512 MiB overshoot stays quiet to avoid SSD reload ping-pong).
            p16.set_cache_bytes(size_t(5500) * kMiB);
            p16.mock_metal_used = used_dense + size_t(5500) * kMiB;
            p16.host = 6 * kGiB;
            require(!p16.mind() && p16.resizes == 1, "16 GiB small (<512 MiB) cap overshoot should not thrash cache");
            const size_t over_cache = size_t(5900) * kMiB;
            p16.set_cache_bytes(over_cache);
            p16.mock_metal_used = used_dense + over_cache;
            require(p16.mind() && p16.resizes == 2 && p16.resized_to == cap16 - used_dense,
                    "16 GiB metal_mind_memory did not shrink cache to 48% cap");

            // Small fluctuation (< 1 GiB gap, e.g. 850 MiB) on 16 GiB Mac still requires 2 consecutive samples
            // (and resets on dip) so normal headroom jitter never causes cache thrashing.
            const size_t small_gap_cache = (cap16 - used_dense) - size_t(850) * kMiB;
            p16.set_cache_bytes(small_gap_cache);
            p16.mock_metal_used = used_dense + small_gap_cache;
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 2,
                    "16 GiB cache grew on first sample for small (< 1 GiB) gap");
            p16.host = 1536 * kMiB + 64 * kMiB; // dip below growth margin resets debounce
            require(!p16.mind() && p16.resizes == 2, "16 GiB low headroom should not resize");
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 2, "16 GiB dip did not reset 2-sample growth debounce");
            require(p16.mind() && p16.resizes == 3 && p16.resized_to == cap16 - used_dense,
                    "16 GiB cache did not grow cleanly to 48% cap on second consecutive sample");

            // Severe under-fill (>= 1 GiB gap, e.g. 2.7 GiB held vs 5.26 GiB cap) recovers IMMEDIATELY on the
            // 1st healthy sample so Request #1 does not stay stuck at 2,550 experts.
            const size_t underfilled_cache = size_t(2700) * kMiB;
            p16.set_cache_bytes(underfilled_cache);
            p16.mock_metal_used = used_dense + underfilled_cache;
            p16.host = 8 * kGiB;
            require(p16.mind() && p16.resizes == 4 && p16.resized_to == cap16 - used_dense,
                    "16 GiB severe under-fill (>= 1 GiB gap) did not recover on 1st healthy sample");
            // Post-refill cushion (256 MiB below cap) stays quiet without thrashing.
            p16.set_cache_bytes((cap16 - used_dense) - size_t(256) * kMiB);
            p16.mock_metal_used = used_dense + ((cap16 - used_dense) - size_t(256) * kMiB);
            require(!p16.mind() && p16.resizes == 4, "post-refill cushion triggered spurious resize");

            // 24 GiB Apple Silicon Mac: host reserve = 24 / 8 = 3 GiB, cap = 48% of 24 GiB (~11.52 GiB)
            const size_t cap24 = size_t((24 * kGiB / 100) * 48 + ((24 * kGiB % 100) * 48) / 100);
            e.total_ram = 24 * kGiB;
            e.mock_metal_used = 3 * kGiB;
            require(e.host_reserve() == 3 * kGiB, "24 GiB Mac host reserve is not 3 GiB");
            require(e.small_cap() == cap24, "24 GiB Mac working-set cap is not 48% of RAM");
            e.host = 5 * kGiB;
            require(e.headroom() == 2 * kGiB, "24 GiB Mac did not apply 3 GiB host reserve");
            e.host = 14 * kGiB;
            require(e.headroom() == cap24 - 3 * kGiB, "24 GiB Mac was not clamped by 48% cap");

            // STRATA_METAL_HOST_RESERVE_MIB override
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
            } env_guard("STRATA_METAL_HOST_RESERVE_MIB");
            e.total_ram = 16 * kGiB;
            setenv("STRATA_METAL_HOST_RESERVE_MIB", "2048", 1);
            require(e.host_reserve() == 2 * kGiB, "STRATA_METAL_HOST_RESERVE_MIB override was ignored");
            unsetenv("STRATA_METAL_HOST_RESERVE_MIB");
            require(e.host_reserve() == 1536 * kMiB, "unsetting STRATA_METAL_HOST_RESERVE_MIB did not restore 1.5 GiB");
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
            // Bug B: <= 24 GiB balanced Metal small-RAM availability helper (wired <= 55% vs > 55% guard),
            // fill_expert_cache() reduced 128 MiB initial cushion, and metal_mind_memory() consistency.
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            const uint64_t total16 = 16 * kGiB;
            const uint64_t wired55 = (total16 / 100) * 55 + ((total16 % 100) * 55) / 100;

            // Healthy 16 GiB Mac (wired 18% <= 55%): uses reclaimable (free + purgeable + inactive + speculative).
            const auto healthy = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 2932 * kMiB, 4062 * kMiB);
            require(healthy && *healthy == 4062 * kMiB,
                    "healthy <= 24 GiB Mac did not count reclaimable inactive pages");

            // Exact 55% boundary still allows reclaimable; 55% + 1 byte triggers strict file-backed fallback.
            const auto at55 = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, wired55, 4062 * kMiB);
            require(at55 && *at55 == 4062 * kMiB, "wired == 55% wrongly triggered fallback");
            const auto over55 = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, wired55 + 1, 4062 * kMiB);
            require(over55 && *over55 == 1200 * kMiB,
                    "wired > 55% did not fall back strictly to conservative file-backed availability");

            // Overlapping reclaimable pages cannot exceed non_wired (total - wired).
            const auto clamped = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 8 * kGiB, 10 * kGiB);
            require(clamped && *clamped == 8 * kGiB, "reclaimable was not bounded by non_wired");

            // Unknown conservative availability stays unknown (triggers 48% cap fallback).
            const auto unknown = MemoryEngine::eval_small_ram_vm(std::nullopt, total16, 2 * kGiB, 4 * kGiB);
            require(!unknown.has_value(), "unknown file-backed availability did not stay unknown");

            // Consistency between metal_host_headroom() and metal_mind_memory() on 16 GiB Mac:
            // conservative file-backed is below 1.5 GiB reserve (would have given 0 headroom / shrunk cache),
            // while small-RAM reclaimable is healthy (4,062 MiB).
            MemoryEngine s16;
            s16.total_ram = total16;
            s16.mock_metal_used = 2939 * kMiB;
            s16.host = 1200 * kMiB;
            s16.small_host = 4062 * kMiB;
            require(s16.headroom() == 4062 * kMiB - 1536 * kMiB,
                    "16 GiB headroom did not use metal_small_ram_host_avail()");

            MemoryEngine m16;
            m16.total_ram = total16;
            m16.policy_fixture();
            const size_t held = 2000 * kMiB;
            m16.set_cache_bytes(held);
            m16.mock_metal_used = 2939 * kMiB + held;
            m16.host = 300 * kMiB;        // conservative file-backed would demand immediate shrink!
            m16.small_host = 1600 * kMiB; // reclaimable stays above 1,536 MiB reserve
            require(!m16.mind() && m16.resizes == 0,
                    "16 GiB metal_mind_memory() inconsistently shrank cache using conservative host_available()");

            // Small-RAM dip < 512 MiB (336 MiB) stays quiet via shrink hysteresis; >= 512 MiB (636 MiB) shrinks immediately.
            m16.small_host = 1200 * kMiB;
            require(!m16.mind() && m16.resizes == 0,
                    "16 GiB metal_mind_memory() thrashed cache on 336 MiB (<512 MiB) dip");
            m16.small_host = 900 * kMiB;
            require(m16.mind() && m16.resizes == 1 && m16.resized_to == (900 * kMiB + held - 1536 * kMiB),
                    "16 GiB metal_mind_memory() did not shrink under >= 512 MiB small-RAM pressure");

            // > 24 GiB Macs stay 100% unchanged: ignore small_host and use metal_host_available() strictly.
            MemoryEngine big;
            big.total_ram = 32 * kGiB;
            big.host = 5 * kGiB;
            big.small_host = 12 * kGiB;
            require(big.headroom() == 1 * kGiB, "> 24 GiB Mac wrongly used small-RAM availability");

            // fill_expert_cache() reduced 128 MiB initial cushion on <= 24 GiB vs unchanged 512 MiB on > 24 GiB:
            // with 200 MiB headroom and 384 MiB total experts (above 128 MiB, below 512 MiB, triggering arena < all),
            // 16 GiB caches experts (~72 MiB arena -> 1 expert) while 32 GiB leaves 0.
            MemoryEngine f16;
            f16.total_ram = total16;
            f16.mock_metal_used = 2 * kGiB;
            f16.host = 1000 * kMiB;
            f16.small_host = (1536 + 200) * kMiB; // headroom = 200 MiB
            f16.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20);
            require(f16.cached_experts() == 1,
                    "16 GiB fill_expert_cache() did not apply reduced 128 MiB initial cushion");

            MemoryEngine f32;
            f32.total_ram = 32 * kGiB;
            f32.host = (4096 + 200) * kMiB; // headroom = 200 MiB (< 512 MiB >24 GiB cushion)
            f32.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20);
            require(f32.cached_experts() == 0,
                    "> 24 GiB fill_expert_cache() did not preserve 512 MiB initial cushion");

            // Fix 1: fill_expert_cache() must NOT double-count already-allocated scratch_ / state_ and must
            // reserve kSwapPins (2) swap buffers instead of 64 * slot_max_. With 300 MiB headroom, 400 MiB
            // already-allocated scratch_, 60 MiB already-allocated state_ (h_state_ already allocated), and
            // default swaps (-1 -> 64), the old double-count subtracted > 1,000 MiB and cached 0 experts;
            // fixed code reserves only 2 * 48 MiB + 128 MiB = 224 MiB -> fits 1 expert (48 MiB).
            MemoryEngine f_nodbl;
            f_nodbl.total_ram = total16;
            f_nodbl.mock_metal_used = 2 * kGiB;
            f_nodbl.host = 1000 * kMiB;
            f_nodbl.small_host = (1536 + 300) * kMiB; // headroom = 300 MiB
            f_nodbl.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20,
                                             /*fake_scratch_floats=*/size_t(100) << 20, // 400 MiB already allocated
                                             /*fake_state_floats=*/size_t(15) << 20,    // 60 MiB already allocated
                                             /*alloc_h_state=*/true, /*swaps=*/-1);
            require(f_nodbl.cached_experts() == 1,
                    "fill_expert_cache() double-counted scratch_/state_ or over-reserved 64 swap pins");

            // Fix 1b: default stage_mib caps at 128 MiB on <= 24 GiB balanced Metal, honors explicit --stage-mib,
            // and leaves > 24 GiB and legacy Metal unchanged (2048 MiB).
            {
                MemoryEngine s16_d(true), s24_d(true), s32_d(true), s16_leg(false);
                s16_d.total_ram = 16 * kGiB;
                s24_d.total_ram = 24 * kGiB;
                s32_d.total_ram = 32 * kGiB;
                s16_leg.total_ram = 16 * kGiB;
                require(s16_d.test_default_stage_mib(false) == 128,
                        "16 GiB balanced Metal default stage_mib should be 128");
                require(s24_d.test_default_stage_mib(false) == 128,
                        "24 GiB balanced Metal default stage_mib should be 128");
                require(s32_d.test_default_stage_mib(false) == 2048,
                        "> 24 GiB balanced Metal default stage_mib must stay 2048");
                require(s16_leg.test_default_stage_mib(false) == 2048,
                        "legacy Metal default stage_mib must stay 2048");
                s16_d.set_stage_mib(64);
                require(s16_d.test_default_stage_mib(false) == 64,
                        "explicit --stage-mib 64 must override balanced Metal default");
                s16_d.set_stage_mib(256);
                require(s16_d.test_default_stage_mib(false) == 256,
                        "explicit --stage-mib 256 must override balanced Metal default");
            }

            // Fix 2: <= 24 GiB cap accounts for strata-poly's non-Metal host buffers (pool_ + PLE cache + cold_lut)
            // and bounds auto ram_experts_mib so total process footprint stays <= 48% RAM.
            {
                const size_t cap16 = size_t((16 * kGiB / 100) * 48 + ((16 * kGiB % 100) * 48) / 100);
                MemoryEngine h16;
                h16.total_ram = 16 * kGiB;
                h16.mock_metal_used = 2200 * kMiB;
                h16.set_pool_bytes(128 * kMiB);
                h16.mock_host_extra = 76 * kMiB; // Qwen4 PleReader row cache
                h16.host = 9 * kGiB;
                h16.small_host = 9 * kGiB;
                require(h16.host_footprint() == 204 * kMiB, "metal_host_footprint_bytes mismatch");
                require(h16.headroom() == cap16 - (2200 + 204) * kMiB,
                        "16 GiB headroom did not deduct pool_ + PLE host footprint from 48% cap");

                // metal_mind_memory() shrinks cache when Metal + host footprint exceeds 48% cap by >= 512 MiB.
                h16.policy_fixture();
                h16.set_cache_bytes(5600 * kMiB);
                h16.mock_metal_used = 2200 * kMiB + 5600 * kMiB; // 140 MiB overshoot (<512 MiB deadband)
                require(!h16.mind() && h16.resizes == 0, "140 MiB cap overshoot should be absorbed by shrink hysteresis");
                const size_t big_cache = 6000 * kMiB;
                h16.set_cache_bytes(big_cache);
                h16.mock_metal_used = 2200 * kMiB + big_cache; // 540 MiB overshoot (>= 512 MiB)
                require(h16.mind() && h16.resizes == 1 && h16.resized_to == cap16 - (2200 + 204) * kMiB,
                        "16 GiB metal_mind_memory() did not shrink to keep Metal + host footprint <= 48% cap");

                // Auto ram_experts_mib bounds on <= 16 GiB, 24 GiB, and > 24 GiB.
                require(h16.auto_ram_mib(0) == 512, "16 GiB default auto ram_experts_mib should be 512 MiB");
                h16.set_pool_uncached(true);
                require(h16.auto_ram_mib(0) == 256, "16 GiB uncached auto ram_experts_mib should be 256 MiB");
                h16.set_pool_uncached(false);

                h16.total_ram = 24 * kGiB;
                require(h16.auto_ram_mib(0) == 512 && h16.auto_ram_mib(4 * kGiB) == 1024,
                        "24 GiB auto ram_experts_mib should clamp to [512, 1024] MiB");
                h16.set_pool_uncached(true);
                require(h16.auto_ram_mib(4 * kGiB) == 512,
                        "24 GiB uncached auto ram_experts_mib should cap at 512 MiB");
                h16.set_pool_uncached(false);

                h16.total_ram = 32 * kGiB;
                require(h16.auto_ram_mib(0) == 1024 && h16.auto_ram_mib(4 * kGiB) == 4096,
                        "> 24 GiB auto ram_experts_mib must remain unchanged");

                // Mixed-quant multi-size-class pool_bytes_ must stay bounded near `want` (~128 MiB for
                // ram_experts_mib=512) instead of multiplying 64 slots * 12 classes (~890 MiB), while
                // keeping >= 1 slot per class so dynamic VRAM shrinks never leave a class with 0 pool slots.
                {
                    const size_t want_128 = 128 * kMiB;
                    // 12 mixed-quant classes (~0.95..1.50 MiB, like Qwen4 GSQ-RCO-IQ3_XXS), including
                    // classes with 0 outside experts, tiny outside counts, and large outside counts.
                    const std::vector<size_t> cls12 = {
                        970 * 1024,  1024 * 1024, 1080 * 1024, 1120 * 1024, 1160 * 1024, 1200 * 1024,
                        1240 * 1024, 1280 * 1024, 1340 * 1024, 1400 * 1024, 1460 * 1024, 1520 * 1024,
                    };
                    const std::vector<size_t> out12 = {0, 0, 2, 10, 400, 500, 600, 700, 800, 900, 1000, 1100};
                    auto [slots12, bytes12] = h16.test_plan_pool_sizes(want_128, cls12, out12);
                    require(bytes12 > 0 && bytes12 <= want_128,
                            "12-class mixed-quant pool_bytes_ must stay <= 128 MiB (no 64*12=890 MiB overshoot)");
                    require(bytes12 >= 100 * kMiB && slots12 >= 60,
                            "12-class mixed-quant pool should still utilize its ~128 MiB budget");
                    for (size_t c = 0; c < cls12.size(); ++c) {
                        const auto& z = h16.test_pool_sizes()[c];
                        require(z.n >= 4 && z.prot_max <= z.n,
                                "each mixed-quant class must keep >= 4 shrink-safe slots with valid prot_max");
                    }
                    // Classes fully in VRAM (outside == 0) must stay at the floor (no wasted extra budget).
                    require(h16.test_pool_sizes()[0].n == 5 && h16.test_pool_sizes()[1].n == 5,
                            "0-outside classes in 12-class model should receive only the shrink-safe floor");

                    // Single-class model must preserve exact legacy 64-slot floor even for tiny want.
                    auto [slots1_tiny, bytes1_tiny] = h16.test_plan_pool_sizes(16 * kMiB, {1160 * 1024}, {500});
                    require(slots1_tiny == 64 && bytes1_tiny == 64 * 1160 * 1024,
                            "single-class pool must keep exact legacy 64-slot floor");
                    auto [slots1_128, bytes1_128] = h16.test_plan_pool_sizes(want_128, {1160 * 1024}, {500});
                    require(slots1_128 == want_128 / (1160 * 1024) && bytes1_128 <= want_128,
                            "single-class pool with 128 MiB want must match want / slot_bytes");

                    // Extreme 32-class model with 128 MiB want must step floor down (>= 1 slot/class) to stay <= want.
                    std::vector<size_t> cls32(32, 1500 * 1024);
                    std::vector<size_t> out32(32, 200);
                    auto [slots32, bytes32] = h16.test_plan_pool_sizes(want_128, cls32, out32);
                    require(bytes32 <= want_128 && slots32 >= 32,
                            "32-class mixed-quant pool must step down floor to stay <= 128 MiB");
                    for (const auto& z : h16.test_pool_sizes())
                        require(z.n >= 1 && z.prot_max <= z.n, "every class must retain >= 1 slot for shrink safety");
                }
            }

            // Fix 4: 17..31 token prompt routing on Metal avoids the pure-CPU Engine::moe() cliff by entering
            // batched() / moe_rows() for prefill while keeping 1..16 on GPU doorbell and decode/step/window/block at 32.
            {
                MemoryEngine b;
                b.set_batched_fixture(/*enable_mmq=*/true, /*in_step=*/false, /*windowed=*/false, /*block_pass=*/false);
                require(b.test_moe_stage_min_rows() == strata::poly::kMetalBellMaxRows + 1,
                        "Metal prefill moe_stage_min_rows() must be kMetalBellMaxRows + 1 (17)");
                require(!b.test_batched(1) && !b.test_batched(8) && !b.test_batched(16),
                        "1..16 tokens must stay on Metal doorbell / decode path");
                require(b.test_batched(17) && b.test_batched(26) && b.test_batched(31) && b.test_batched(32),
                        "17..32 prompt tokens must route to batched moe_rows() on Metal");

                // in_step_, windowed_, block_pass_, and all_cached() must stay at kStageRows (32).
                b.set_batched_fixture(true, /*in_step=*/true, false, false);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26) && b.test_batched(32),
                        "in_step_ must keep kStageRows (32) threshold");
                b.set_batched_fixture(true, false, /*windowed=*/true, false);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26),
                        "windowed_ must keep kStageRows (32) threshold");
                b.set_batched_fixture(true, false, false, /*block_pass=*/true);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26),
                        "block_pass_ must keep kStageRows (32) threshold");
                b.set_batched_fixture(true, false, false, false, /*all_cached=*/true);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26) && b.test_batched(32),
                        "all_cached() must keep kStageRows (32) threshold");
                b.set_batched_fixture(/*enable_mmq=*/false, false, false, false);
                require(!b.test_batched(26) && !b.test_batched(32),
                        "disabled mmq_ must keep batched() false");
            }
        }
        {
            // Bug A.1: Metal Doorbell cache-coverage floor (>= 10% cached) + STRATA_METAL_BELL / FORCE / CHUNK env guards.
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
            // Bug A.2: End-to-end Engine::run() bounded chunked Metal Doorbell parity (with non-MoE layers,
            // --defer-rank cross-chunk deferral, whole_first_layers() > 0, replay, invalidation, and BELL=0 fallback).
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
            // Warmup call (first token discovers L.card = 1 layer-by-layer; subsequent tokens record whole pass).
            const auto warm = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(std::any_of(warm.begin(), warm.end(), [](float v) { return v != 0.f; }),
                    "BellChunkEngine warmup produced all zeros");

            // Reference: unchunked single-CB doorbell (STRATA_METAL_BELL_CHUNK=0) for defer_rank=-1 and defer_rank=1.
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            const auto ref_nodef = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            const auto ref_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(vec_close(warm, ref_nodef, 1e-5f), "unchunked whole-pass doorbell diverged from layer-by-layer");

            // Chunked doorbell (STRATA_METAL_BELL_CHUNK=4 -> 3 chunks for 10 MoE layers: [0,4), [4,8), [8,10)).
            // metal_invalidate_graphs() resets L.card = -1, so one warmup call rediscovers L.card = 1 before whole-pass recording.
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk_nodef_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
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

            // Replay of recorded chunk graphs (no re-recording, still bit-exact).
            const auto chunk_nodef_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record(), "chunked doorbell unexpectedly re-recorded on replay");
            require(vec_exact(chunk_nodef_2, ref_nodef),
                    "chunked doorbell replay was not bit-exact with unchunked doorbell");

            // Cross-chunk --defer-rank=1 deferral across boundaries 3->4 and 7->8 (bit-exact with unchunked!).
            eng.reset_stats();
            const auto chunk_def_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(eng.took_record(), "chunked deferred doorbell did not record");
            require(vec_exact(chunk_def_1, ref_def),
                    "chunked doorbell (--defer-rank=1) was not bit-exact with unchunked doorbell");
            // Layers 1..9 defer rank-1 miss (9 deferred), layer 10 is last MoE so runs immediate (1 immediate).
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 9,
                    "chunked doorbell (--defer-rank=1) deferred expert accounting mismatch");
            const auto chunk_def_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.took_record() && vec_exact(chunk_def_2, ref_def),
                    "chunked doorbell (--defer-rank=1) replay mismatch");

            // Single-slot chunk edge case (STRATA_METAL_BELL_CHUNK=1 -> s1 - s0 == 1 for every chunk).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "1", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1); // rediscover L.card = 1
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk1_nodef_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record(), "chunk=1 doorbell did not record");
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

            // Safe OOM / rec_short_ fallback in chunk_pass (both before chunk 0 and mid-loop after chunk 0):
            // falls back cleanly to run_direct(), stores zero nullptr in passes_, leaks zero graphs, matches output,
            // and resumes normal chunked recording once rec_short_ is cleared.
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1); // rediscover L.card = 1
            (void) eng.took_record();
            const size_t graphs_before_oom = eng.graph_count();

            eng.set_rec_short(true);
            const auto fallback_initial = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record(), "rec_short_=true unexpectedly recorded chunk graphs");
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_pass(),
                    "rec_short_=true left stale or null entries in passes_/metal_bell_chunk_slots_");
            require(eng.graph_count() == graphs_before_oom,
                    "rec_short_=true leaked recorded graphs");
            require(vec_close(fallback_initial, ref_nodef, 1e-5f),
                    "rec_short_=true run_direct fallback diverged from unchunked doorbell");

            // Mid-loop recording failure: chunk 0 records, then rec_short_ fires before chunk 1 -> chunk 0 is destroyed.
            eng.set_rec_short(false);
            eng.set_fail_after_first_chunk(true);
            const auto fallback_mid = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_pass(),
                    "mid-loop rec_short_ left stale or null entries in passes_/metal_bell_chunk_slots_");
            require(eng.graph_count() == graphs_before_oom,
                    "mid-loop rec_short_ leaked partial chunk graph");
            require(vec_close(fallback_mid, ref_nodef, 1e-5f),
                    "mid-loop rec_short_ run_direct fallback diverged from unchunked doorbell");

            // Clearing rec_short_ restores normal chunked recording on the subsequent call.
            eng.set_rec_short(false);
            (void) eng.took_record();
            const auto recovered = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record(), "clearing rec_short_ did not resume chunked recording");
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
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/1, /*first_layers=*/3); // rediscover L.card = 1
            const auto first_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1, /*first_layers=*/3);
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

            // Track R4-1: GPU-side --cache-bias gating on bell_on() & picks_like_alone() and end-to-end
            // Metal Doorbell parity + in-place slots_moved() update on dynamic expert swap.
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_CHUNK");
            require(eng.cache_bias_ptr() == nullptr,
                    "cache_bias == 0.0f unexpectedly allocated cache_b_");

            {
                strata::poly::Qwen4 q4;
                strata::poly::Qwen35 q35;
                strata::poly::Inkling2 ink;
                require(static_cast<const strata::poly::Engine&>(q4).card_cache_bias(),
                        "Qwen4 must report card_cache_bias() == true");
                require(static_cast<const strata::poly::Engine&>(q35).card_cache_bias(),
                        "Qwen35 must report card_cache_bias() == true");
                require(static_cast<const strata::poly::Engine&>(ink).card_cache_bias(),
                        "Inkling2 must report card_cache_bias() == true");

                MemoryEngine e;
                e.bell_fixture();
                require(!static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                        "base Engine / non-supporting mock must report card_cache_bias() == false");
                e.set_cache_bias(0.0f);
                require(e.test_bell_on(1) && e.test_bell_on(8) && e.test_picks_like_alone(),
                        "bell_on() / picks_like_alone() must stay true when cache_bias == 0");

                e.set_cache_bias(0.5f);
                require(!e.test_bell_on(1) && !e.test_bell_on(8) && !e.test_picks_like_alone(),
                        "bell_on() / picks_like_alone() must stay false with cache_bias > 0 when card_cache_bias() is false");

                e.supports_card_cache_bias = true;
                require(e.test_bell_on(1) && e.test_bell_on(8) && e.test_picks_like_alone(),
                        "bell_on() / picks_like_alone() must be true with cache_bias = 0.5f when card_cache_bias() is true");
            }

            // End-to-end BellChunkEngine with cache_bias = 2.5f:
            // - flips cold rank-1 expert to cached -> 20 GPU hits / 0 CPU misses (vs 10/10 unbiased)
            // - matches STRATA_METAL_BELL=0 synchronous CPU route_cached()
            // - dynamic expert swap updates cache_b_ IN PLACE (same GPU pointer) and replays cleanly!
            eng.invalidate();
            eng.set_cache_bias(2.5f);
            require(eng.test_bell_on(1), "BellChunkEngine with card_cache_bias()==true must allow bell_on(1) at cache_bias=2.5f");

            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto cb_cpu_ref_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.stats().gpu_experts == 20 && eng.stats().cpu_experts == 0,
                    "CPU route_cached() with cache_bias=2.5f did not shift picks to cached experts");
            require(!vec_close(cb_cpu_ref_1, ref_nodef, 1e-6f),
                    "cache_bias=2.5f did not alter routing relative to unbiased baseline");

            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1); // rediscover L.card = 1 & allocate cache_b_
            const float* cb_ptr_before = eng.cache_bias_ptr();
            require(cb_ptr_before != nullptr, "slots_moved() did not allocate cache_b_ for cache_bias > 0");
            eng.reset_stats();
            const auto cb_bell_rec = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record(), "cache_bias doorbell did not record chunked pass");
            require(vec_close(cb_bell_rec, cb_cpu_ref_1, 1e-6f),
                    "cache_bias Metal Doorbell diverged from CPU route_cached()");
            require(eng.stats().gpu_experts == 20 && eng.stats().cpu_experts == 0,
                    "cache_bias=2.5f did not shift cold rank-1 picks onto cached GPU experts");

            // Replay recorded chunked pass with cache_bias active.
            const auto cb_bell_rep = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && vec_exact(cb_bell_rep, cb_bell_rec),
                    "cache_bias Metal Doorbell replay mismatch");

            // Dynamic expert swap: move cached experts from {0,1} to {2,3}.
            // slots_moved() must update cache_b_ in place (same GPU address) so recorded graphs stay valid!
            eng.swap_cached_to_high_pair();
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto cb_cpu_ref_swap = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10,
                    "post-swap CPU route_cached() expert hit/miss accounting mismatch");
            require(!vec_close(cb_cpu_ref_swap, cb_cpu_ref_1, 1e-6f),
                    "dynamic expert swap did not change cache-biased routing output");

            unsetenv("STRATA_METAL_BELL");
            eng.reset_stats();
            const auto cb_bell_swap = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record(), "dynamic expert swap unexpectedly invalidated recorded graphs");
            require(eng.cache_bias_ptr() == cb_ptr_before,
                    "slots_moved() reallocated cache_b_ instead of updating in place");
            require(vec_close(cb_bell_swap, cb_cpu_ref_swap, 1e-6f),
                    "post-swap cache_bias Metal Doorbell replay diverged from CPU route_cached()");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10,
                    "post-swap cache_bias=2.5f expert hit/miss accounting mismatch");
        }
        {
            // Track R4-2: 1-slot Metal Doorbell in draft_step() for partial VRAM cache (il = n_layer_).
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
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");

            auto vec_close = [](const std::vector<float>& a, const std::vector<float>& b, float tol) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > tol) return false;
                return true;
            };

            DraftBellEngine eng;
            // 1) 0 misses, partial misses (4/8), and all 8 misses: parity vs STRATA_METAL_BELL=0 + stats/use/recent.
            for (const int n_cold : {0, 4, 8}) {
                eng.set_draft_misses(n_cold);
                setenv("STRATA_METAL_BELL", "0", 1);
                eng.reset_counters();
                float p_ref = 0.f;
                const int32_t tok_ref = eng.draft(5, 0, &p_ref);
                require(!eng.last_used_bell && eng.bell_state_clean(),
                        "STRATA_METAL_BELL=0 unexpectedly used draft doorbell");
                const auto logits_ref = eng.read_logits();

                unsetenv("STRATA_METAL_BELL");
                eng.reset_counters();
                float p_bell = 0.f;
                const int32_t tok_bell = eng.draft(5, 0, &p_bell);
                require(eng.last_used_bell && eng.bell_state_clean(),
                        "1-slot draft doorbell did not run or left bell state dirty");
                const auto logits_bell = eng.read_logits();
                require(vec_close(logits_bell, logits_ref, 1e-4f),
                        "1-slot draft doorbell logits diverged from synchronous moe() reference");
                require(tok_bell == tok_ref && std::fabs(p_bell - p_ref) < 1e-4f,
                        "1-slot draft doorbell token/prob diverged from synchronous moe() reference");
                require(eng.stats().gpu_experts == (DraftBellEngine::kUsed - n_cold) &&
                            eng.stats().cpu_experts == n_cold && eng.stats().deferred_experts == 0,
                        "1-slot draft doorbell expert stats mismatch");
                require(eng.all_trunk_use_zero(), "draft doorbell touched trunk use_/recent_ entries");
                const int n_cached = DraftBellEngine::kUsed - n_cold;
                for (int e = 0; e < DraftBellEngine::kExperts; ++e) {
                    const bool picked = (e < n_cached) || (e >= 8 && e < 8 + n_cold);
                    require(eng.use_at(DraftBellEngine::kDraftLayer, e) == (picked ? 1 : 0) &&
                                eng.recent_at(DraftBellEngine::kDraftLayer, e) == (picked ? 1.f : 0.f),
                            "draft doorbell il=n_layer_ use_/recent_ accounting mismatch");
                }
            }

            // 2) Chained multi-step draft(i = 0, 1, 2): skips pre-sync on i > 0 cleanly and matches BELL=0.
            int32_t ref_chain[3] = {}, bell_chain[3] = {};
            float ref_p[3] = {}, bell_p[3] = {};
            std::vector<float> ref_l[3], bell_l[3];
            const int chain_misses[3] = {0, 4, 8};

            setenv("STRATA_METAL_BELL", "0", 1);
            int32_t cur_tok = 3;
            for (int step = 0; step < 3; ++step) {
                eng.set_draft_misses(chain_misses[step]);
                cur_tok = eng.draft(cur_tok, step, &ref_p[step]);
                ref_chain[step] = cur_tok;
                ref_l[step] = eng.read_logits();
            }

            unsetenv("STRATA_METAL_BELL");
            eng.reset_counters();
            cur_tok = 3;
            for (int step = 0; step < 3; ++step) {
                eng.set_draft_misses(chain_misses[step]);
                cur_tok = eng.draft(cur_tok, step, &bell_p[step]);
                bell_chain[step] = cur_tok;
                bell_l[step] = eng.read_logits();
                require(eng.last_used_bell && eng.bell_state_clean(),
                        "chained draft doorbell step failed or left dirty bell state");
                require(vec_close(bell_l[step], ref_l[step], 1e-4f) &&
                            bell_chain[step] == ref_chain[step] &&
                            std::fabs(bell_p[step] - ref_p[step]) < 1e-4f,
                        "chained draft doorbell step diverged from reference");
            }
            require(eng.ahead_pos() == 0 && eng.ahead_tok() == 3,
                    "chained draft did not preserve i==0 ahead_pos_/ahead_tok_");
            require(eng.stats().gpu_experts == 12 && eng.stats().cpu_experts == 12,
                    "chained 3-step draft doorbell cumulative expert stats mismatch");

            // 3) Under-sized use_/recent_ (n_layer_ * n_expert_ only): il = n_layer_ bounds check prevents OOB write.
            eng.shrink_use_and_recent_to_trunk();
            eng.set_draft_misses(4);
            float p_oob = 0.f;
            const int32_t tok_oob = eng.draft(3, 0, &p_oob);
            require(eng.last_used_bell && eng.bell_state_clean() && eng.all_trunk_use_zero(),
                    "under-sized use_/recent_ bounds check failed on il=n_layer_");
            require(std::isfinite(p_oob) && tok_oob >= 0 && tok_oob < DraftBellEngine::kVocab,
                    "under-sized use_/recent_ draft produced invalid token/prob");
            eng.restore_use_and_recent_full();

            // 4) metal_bell_ring_layer() failure fallback: falls back cleanly to moe() with matching output.
            eng.set_draft_misses(4);
            setenv("STRATA_METAL_BELL", "0", 1);
            float p_fb_ref = 0.f;
            const int32_t tok_fb_ref = eng.draft(7, 0, &p_fb_ref);
            const auto logits_fb_ref = eng.read_logits();

            unsetenv("STRATA_METAL_BELL");
            eng.reset_draft_card();
            eng.fail_route_card = true;
            float p_fb = 0.f;
            const int32_t tok_fb = eng.draft(7, 0, &p_fb);
            require(!eng.last_used_bell && eng.bell_state_clean() && eng.draft_card_state() == 0,
                    "metal_bell_ring_layer failure did not fall back cleanly");
            require(vec_close(eng.read_logits(), logits_fb_ref, 1e-4f) && tok_fb == tok_fb_ref,
                    "metal_bell_ring_layer fallback output diverged from reference");
            eng.fail_route_card = false;
            eng.reset_draft_card();

            // 5) Exception-safety: throw after draft_bell_pending_=true and bell_record_wait(2), before bell_serve().
            //    DraftBellOff must call bell_unwind() so GPU never deadlocks, and subsequent draft() must succeed!
            eng.set_draft_misses(4);
            eng.throw_after_moe_card = true;
            bool caught = false;
            try {
                float p_err = 0.f;
                (void) eng.draft(7, 0, &p_err);
            } catch (const std::runtime_error&) {
                caught = true;
            }
            eng.throw_after_moe_card = false;
            require(caught && eng.bell_state_clean(),
                    "exception before bell_serve() did not unwind draft doorbell cleanly");

            // Immediate normal draft() after unwind verifies shared event monotonicity and parity.
            float p_after = 0.f;
            const int32_t tok_after = eng.draft(7, 0, &p_after);
            require(eng.last_used_bell && eng.bell_state_clean(),
                    "draft doorbell did not recover cleanly after bell_unwind()");
            require(vec_close(eng.read_logits(), logits_fb_ref, 1e-4f) && tok_after == tok_fb_ref,
                    "post-unwind draft doorbell output diverged from reference");
        }
        {
            // Engine::step() Metal Doorbell: chunked & unchunked whole-pass recording, direct fallback on recording
            // failure, bell_defer_ on vs off, GPU --cache-bias, and trim_step_graphs() eviction cleanup.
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

            const std::vector<int> seqs4 = {0, 1, 2, 3};
            const std::vector<int32_t> toks4 = {1, 3, 5, 7};
            const std::vector<int> seqs2 = {0, 2};
            const std::vector<int32_t> toks2 = {2, 6};

            StepBellEngine eng;
            // 0) Verify in_step_ Metal Doorbell gating without STRATA_METAL_BELL_FORCE=1 (< 12 workers vs >= 12 vs defer):
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "in_step_ bell_on(2) must be false when defer_rank < 0 and workers < 12 without FORCE=1");
            require(eng.test_in_step_bell_on(2, /*defer_rank=*/0),
                    "in_step_ bell_on(2) must be true when defer_rank >= 0, !tail_by_rows(), and metal_bell_defer_ok()");
            eng.tail_by_rows_flag = true;
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/0),
                    "in_step_ bell_on(2) must be false when tail_by_rows() is true and workers < 12");
            eng.tail_by_rows_flag = false;
            eng.bell_defer_ok_flag = false;
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/0),
                    "in_step_ bell_on(2) must be false when metal_bell_defer_ok() is false");
            eng.bell_defer_ok_flag = true;
            eng.set_workers(12);
            require(eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "in_step_ bell_on(2) must be true when workers >= 12 even with defer_rank < 0");
            eng.set_workers(2);
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            require(eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "STRATA_METAL_BELL_FORCE=1 must enable in_step_ bell_on(2) for < 12 workers");
            setenv("STRATA_METAL_BELL", "0", 1);
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "STRATA_METAL_BELL=0 must still override STRATA_METAL_BELL_FORCE=1 during in_step_");

            // Synchronous CPU references (STRATA_METAL_BELL=0) for defer_rank=-1 and defer_rank=1.
            unsetenv("STRATA_METAL_BELL_FORCE");
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto cpu_nodef = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            const auto cpu_def = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(std::any_of(cpu_nodef.begin(), cpu_nodef.end(), [](float v) { return v != 0.f; }),
                    "StepBellEngine CPU reference produced all zeros");

            // 1) Unchunked Metal Doorbell in step() (STRATA_METAL_BELL_CHUNK=0): Step 1 warmup -> Step 2 record -> Step 3 replay.
            //    Set STRATA_METAL_BELL_FORCE=1 to exercise non-deferred step() Metal Doorbell with 2 workers.
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            eng.invalidate();
            eng.reset_stats();
            const auto warm = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(vec_close(warm, cpu_nodef, 1e-4f), "step() layer-by-layer Metal doorbell diverged from CPU reference");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() layer-by-layer Metal doorbell stats mismatch");

            (void) eng.took_record();
            eng.reset_stats();
            const auto unchunk_nodef = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && eng.step_pass_count() == 1 && eng.chunk_slot_count() == 0,
                    "step() unchunked Metal doorbell did not record single whole pass");
            require(vec_close(unchunk_nodef, cpu_nodef, 1e-4f), "step() unchunked doorbell diverged from CPU reference");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() unchunked doorbell stats mismatch");

            const auto unchunk_nodef_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && vec_exact(unchunk_nodef_rep, unchunk_nodef),
                    "step() unchunked doorbell replay mismatch");

            // Unchunked with bell_defer_ ON (--defer-rank 1): 9 layers defer rank-1 misses across 4 rows (36 deferred).
            eng.reset_stats();
            const auto unchunk_def = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(eng.took_record(), "step() unchunked deferred doorbell did not record");
            require(vec_close(unchunk_def, cpu_def, 1e-4f), "step() unchunked deferred doorbell diverged from CPU reference");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 36,
                    "step() unchunked deferred doorbell stats mismatch");

            // 2) Chunked Metal Doorbell in step() (STRATA_METAL_BELL_CHUNK=4 -> 3 chunks: [0,4), [4,8), [8,10)).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1); // rediscover L.card = 1
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk_nodef = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record(), "step() chunked doorbell did not record");
            require(eng.step_pass_count() == 3 && eng.chunk_slot_count() == 3 && !eng.has_null_step_pass(),
                    "step() chunked doorbell did not record 3 chunk graphs");
            const std::vector<std::pair<int, int>> want_slots = {{0, 4}, {4, 8}, {8, 10}};
            require(eng.sorted_chunk_slots() == want_slots,
                    "step() chunked doorbell slot ranges did not match [0,4), [4,8), [8,10)");
            require(vec_exact(chunk_nodef, unchunk_nodef),
                    "step() chunked doorbell (defer_rank=-1) was not bit-exact with unchunked");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() chunked doorbell (defer_rank=-1) stats mismatch");

            const auto chunk_nodef_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && vec_exact(chunk_nodef_rep, unchunk_nodef),
                    "step() chunked doorbell replay mismatch");

            // Chunked with bell_defer_ ON (--defer-rank 1): runs without STRATA_METAL_BELL_FORCE=1 even with 2 workers!
            unsetenv("STRATA_METAL_BELL_FORCE");
            eng.reset_stats();
            const auto chunk_def = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(eng.took_record(), "step() chunked deferred doorbell did not record");
            require(vec_exact(chunk_def, unchunk_def),
                    "step() chunked doorbell (--defer-rank=1) was not bit-exact with unchunked");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 36,
                    "step() chunked doorbell (--defer-rank=1) stats mismatch");
            const auto chunk_def_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(!eng.took_record() && vec_exact(chunk_def_rep, unchunk_def),
                    "step() chunked doorbell (--defer-rank=1) replay mismatch");
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);

            // 3) Direct fallback on recording failure (initial rec_short_ and mid-loop failure after chunk 0).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1); // rediscover L.card = 1
            (void) eng.took_record();
            const size_t graphs_before_fail = eng.graph_count();

            eng.set_rec_short(true);
            eng.reset_stats();
            const auto fb_init = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && eng.step_pass_count() == 0 && eng.chunk_slot_count() == 0 &&
                        !eng.has_null_step_pass() && eng.graph_count() == graphs_before_fail,
                    "step() initial rec_short_ fallback leaked graphs or left stale entries");
            require(vec_close(fb_init, unchunk_nodef, 1e-5f),
                    "step() initial rec_short_ direct fallback diverged from unchunked doorbell");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() initial rec_short_ direct fallback stats mismatch");

            eng.set_rec_short(false);
            eng.set_fail_after_first_chunk(true);
            eng.reset_stats();
            const auto fb_mid = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.step_pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_step_pass() &&
                        eng.graph_count() == graphs_before_fail,
                    "step() mid-loop recording failure leaked partial chunk graph");
            require(vec_close(fb_mid, unchunk_nodef, 1e-5f),
                    "step() mid-loop direct fallback diverged from unchunked doorbell");

            // Unchunked direct fallback when rec_short_ == true.
            (void) eng.took_record();   // clear sticky recorded_ from fb_mid's chunk 0 capture
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            eng.set_rec_short(true);
            eng.reset_stats();
            const auto fb_unchunk = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && eng.step_pass_count() == 0 && !eng.has_null_step_pass() &&
                        eng.graph_count() == graphs_before_fail,
                    "step() unchunked rec_short_ fallback leaked graphs or stored null pass");
            require(vec_close(fb_unchunk, unchunk_nodef, 1e-5f),
                    "step() unchunked direct fallback diverged from unchunked doorbell");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40,
                    "step() unchunked direct fallback stats mismatch");

            // Recovery after clearing rec_short_.
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.set_rec_short(false);
            (void) eng.took_record();
            const auto recovered = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && eng.step_pass_count() == 3 && eng.chunk_slot_count() == 3 &&
                        vec_exact(recovered, unchunk_nodef),
                    "step() did not resume chunked recording cleanly after rec_short_ cleared");

            // 4) GPU --cache-bias in Engine::step() with Metal Doorbell.
            eng.invalidate();
            eng.set_cache_bias(2.5f);
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto cb_cpu = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.stats().gpu_experts == 80 && eng.stats().cpu_experts == 0,
                    "step() CPU cache_bias did not shift cold picks onto cached experts");

            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1); // rediscover L.card = 1
            eng.reset_stats();
            const auto cb_bell = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && eng.stats().gpu_experts == 80 && eng.stats().cpu_experts == 0,
                    "step() Metal doorbell cache_bias did not shift cold picks onto cached GPU experts");
            require(vec_close(cb_bell, cb_cpu, 1e-4f),
                    "step() Metal doorbell cache_bias diverged from CPU route_cached()");

            // 4b) Rank-Gated --cache-bias-from-rank 1 + Two-Pass Batch-Consensus (--consensus-bias) + Contract S1!
            eng.set_consensus_test_logits(true);
            // Rank-gated: cache_bias=3.0 from_rank=1 keeps Row 0's cold Top-1 (e2=5.0) unbiased while shifting
            // rows 1..3's tail slot from cold e3 (3.0) to VRAM e1 (0.5 + 3.0 = 3.5): 10 layers * (1 cold + 7 VRAM).
            eng.invalidate();
            eng.set_cache_bias(3.0f, /*from_rank=*/1, /*cons_bias=*/0.f);
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto rg_cpu = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.stats().gpu_experts == 70 && eng.stats().cpu_experts == 10,
                    "step() CPU rank-gated cache_bias did not protect Row 0 cold Top-1");

            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            eng.reset_stats();
            const auto rg_bell = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && eng.stats().gpu_experts == 70 && eng.stats().cpu_experts == 10,
                    "step() Metal doorbell rank-gated cache_bias did not protect Row 0 cold Top-1");
            require(vec_close(rg_bell, rg_cpu, 1e-4f),
                    "step() Metal doorbell rank-gated cache_bias diverged from CPU route_cached()");

            // Pure batch-consensus: cache_bias=0.0, from_rank=1, consensus_bias=1.5 -> Row 0 forces e2 into C_forced,
            // pulling rows 1..3's tail from e3 to e2 (proves exact expert-count convergence on both CPU & Metal GPU).
            eng.invalidate();
            eng.set_cache_bias(0.f, /*from_rank=*/0, /*cons_bias=*/0.f);
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_use();
            const auto unb_cons_logits = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.total_use(0) == 40 && eng.total_use(2) == 10 && eng.total_use(3) == 30,
                    "step() unbiased consensus baseline expert counts mismatch");

            eng.invalidate();
            eng.set_cache_bias(0.f, /*from_rank=*/1, /*cons_bias=*/1.5f);
            require(eng.test_consensus_active(1, 4, /*in_step=*/true, /*in_step_guesses=*/false),
                    "consensus_routing_active must be true for in_step_ && !in_step_guesses_ && R>=2");
            require(!eng.test_consensus_active(1, 4, /*in_step=*/true, /*in_step_guesses=*/true),
                    "Contract S1 violated: consensus_routing_active must be false when in_step_guesses_ is true");
            require(!eng.test_consensus_active(1, 1, /*in_step=*/true, /*in_step_guesses=*/false),
                    "consensus_routing_active must be false for R == 1");
            require(!eng.test_consensus_active(1, 4, /*in_step=*/false, /*in_step_guesses=*/false),
                    "consensus_routing_active must be false outside step()");
            require(!eng.test_consensus_active(12, 4, /*in_step=*/true, /*in_step_guesses=*/false),
                    "consensus_routing_active must be false for draft layer il >= n_layer_");

            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            eng.reset_use();
            const auto cons_cpu = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.total_use(0) == 40 && eng.total_use(2) == 40 && eng.total_use(3) == 0 &&
                        !vec_exact(cons_cpu, unb_cons_logits),
                    "step() CPU batch-consensus routing did not redirect rows 1..3 onto C_forced");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40,
                    "step() CPU batch-consensus stats mismatch");

            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            eng.reset_stats();
            eng.reset_use();
            const auto cons_bell = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 &&
                        eng.total_use(0) == 40 && eng.total_use(2) == 40 && eng.total_use(3) == 0,
                    "step() Metal doorbell batch-consensus did not converge rows 1..3 onto C_forced");
            require(vec_close(cons_bell, cons_cpu, 1e-4f),
                    "step() Metal doorbell batch-consensus diverged from CPU route_consensus()");
            const auto cons_bell_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && vec_exact(cons_bell_rep, cons_bell),
                    "step() Metal doorbell batch-consensus replay mismatch");

            eng.set_consensus_test_logits(false);
            eng.set_cache_bias(0.f, 0, 0.f);

            // 5) tail_by_rows() == true: bell_defer_ stays off, record_step()/step_used_ tracks chunks,
            //    trim_step_graphs() evicts chunk sets atomically + erases metal_bell_chunk_slots_,
            //    and partial eviction/missing slot metadata recovers cleanly without throwing or leaking.
            eng.invalidate();
            eng.tail_by_rows_flag = true;
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/1); // rediscover L.card = 1
            eng.run_trim_step_graphs(0, /*all=*/true);                // clear warmup rows_heads/rows_tails from step_used_
            eng.reset_stats();
            const auto tbr_4 = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(eng.stats().deferred_experts == 0 && eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40,
                    "step() with tail_by_rows() unexpectedly enabled bell_defer_");
            require(vec_exact(tbr_4, unchunk_nodef), "step() tail_by_rows() chunked doorbell diverged");
            require(eng.step_pass_count() == 3 && eng.step_used_count() == 3 && eng.chunk_slot_count() == 3,
                    "step() tail_by_rows() did not track chunk graphs in step_used_ and metal_bell_chunk_slots_");

            // Record a second 3-chunk pass for seqs2 (total 6 chunks across 2 passes).
            const auto tbr_2 = eng.step_and_read(seqs2, toks2, /*defer_rank=*/-1);
            require(eng.step_pass_count() == 6 && eng.step_used_count() == 6 && eng.chunk_slot_count() == 6,
                    "step() tail_by_rows() did not record second 3-chunk pass");

            // trim_step_graphs(keep=4, all=false) tries to evict 2 of the older 3-chunk pass -> atomic sibling
            // eviction must drop all 3 chunks of the older pass and clean metal_bell_chunk_slots_ completely!
            eng.run_trim_step_graphs(4, /*all=*/false);
            require(eng.step_pass_count() == 3 && eng.step_used_count() == 3 && eng.chunk_slot_count() == 3,
                    "trim_step_graphs() did not evict older chunk set atomically and clean metal_bell_chunk_slots_");

            // Partial chunk corruption (missing middle chunk): step() must purge remaining chunks and re-record cleanly!
            eng.corrupt_remove_middle_chunk();
            require(eng.step_pass_count() == 2 && eng.chunk_slot_count() == 2,
                    "test setup did not remove middle chunk");
            const auto tbr_2_rebuilt = eng.step_and_read(seqs2, toks2, /*defer_rank=*/-1);
            require(vec_exact(tbr_2_rebuilt, tbr_2) && eng.step_pass_count() == 3 && eng.chunk_slot_count() == 3 &&
                        eng.step_used_count() == 3,
                    "step() did not cleanly recover from partial chunk eviction");

            // Missing metal_bell_chunk_slots_ entry: step() must purge and re-record cleanly without throwing!
            eng.corrupt_erase_one_chunk_slot();
            const auto tbr_2_rebuilt2 = eng.step_and_read(seqs2, toks2, /*defer_rank=*/-1);
            require(vec_exact(tbr_2_rebuilt2, tbr_2) && eng.step_pass_count() == 3 && eng.chunk_slot_count() == 3 &&
                        eng.step_used_count() == 3,
                    "step() did not cleanly recover from missing metal_bell_chunk_slots_ metadata");

            // Full trim_step_graphs(0, all=true) must leave every step graph table empty.
            eng.run_trim_step_graphs(0, /*all=*/true);
            require(eng.step_pass_count() == 0 && eng.step_used_count() == 0 && eng.chunk_slot_count() == 0,
                    "trim_step_graphs(0, true) left stale entries in step_passes_/step_used_/metal_bell_chunk_slots_");

            // 6) Track P1-B.1: step() with guesses != nullptr + --defer-rank 0 across whole Metal Doorbell,
            //    !whole direct chunked Metal Doorbell (simulating BasinKV + guesses), and STRATA_METAL_BELL=0
            //    (moe_defer); Contract S1 (in_step_guesses_), Contract S2 (on_before_direct_bell), rollback
            //    accept/reject equivalence, rsnap_slot graph key safety, and win_/step_seqs_ mutual exclusion.
            eng.tail_by_rows_flag = false;
            eng.invalidate();
            eng.enable_batch_mtp_for_test();
            const std::vector<int32_t> g_both = {7, 9};
            const std::vector<int32_t> g_skip = {-1, -1};
            const std::vector<int32_t> g_left = {7, -1};
            const std::vector<int32_t> g_right = {-1, 9};

            // Host moe_defer reference (STRATA_METAL_BELL=0)
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto g_ref = eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2});
            require(eng.stats().deferred_experts > 0,
                    "step(guesses) with --defer-rank 0 and STRATA_METAL_BELL=0 did not defer CPU misses");
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])),
                    "step(guesses) moe_defer reject (k=1) did not restore seq 0 t=0 state");
            require(vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(g_both[1])),
                    "step(guesses) moe_defer accept (k=2) did not preserve seq 1 t=1 state");

            // Recorded chunked Metal Doorbell (whole == true) with guesses + --defer-rank 0
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.invalidate();
            (void) eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2}); // rediscover L.card = 1
            eng.reset_stats();
            const auto g_bell_out = eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2});
            require(eng.stats().deferred_experts > 0,
                    "step(guesses) recorded Metal Doorbell with --defer-rank 0 did not defer CPU misses");
            require(vec_close(g_bell_out, g_ref, 1e-4f),
                    "step(guesses) recorded Metal Doorbell diverged from host moe_defer");
            require(eng.last_in_step_guesses() && eng.last_can_record_n() == 2,
                    "Contract S1: active guesses did not set in_step_guesses_=true / can_record(2)");
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])) &&
                        vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(g_both[1])),
                    "step(guesses) recorded Metal Doorbell accept/reject rollback mismatch");

            // Contract S1: all-skipped guesses {-1, -1} must keep in_step_guesses_=false and query can_record(1)
            (void) eng.step_guesses_and_read(seqs2, toks2, g_skip, /*defer_rank=*/0, {1, 1});
            require(!eng.last_in_step_guesses() && eng.last_can_record_n() == 1,
                    "Contract S1: all-skipped guesses={-1,-1} unexpectedly set in_step_guesses_=true or can_record(2)");

            // rsnap_slot graph key safety: alternate {7, -1} and {-1, 9} with replay ON; both must restore cleanly
            (void) eng.step_guesses_and_read(seqs2, toks2, g_left, /*defer_rank=*/0, {1, 1});
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])),
                    "rsnap_slot graph key: {7,-1} rollback failed for seq 0");
            (void) eng.step_guesses_and_read(seqs2, toks2, g_right, /*defer_rank=*/0, {1, 1});
            require(vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(toks2[1])),
                    "rsnap_slot graph key: {-1,9} rollback failed for seq 1");
            (void) eng.step_guesses_and_read(seqs2, toks2, g_left, /*defer_rank=*/0, {1, 1});
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])),
                    "rsnap_slot graph key replay: {7,-1} rollback failed after {-1,9}");

            // Direct chunked Metal Doorbell (!whole: can_record(2) == false, simulating --basinkv + guesses)
            eng.set_can_record_multi(false);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            const auto g_direct = eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2});
            require(eng.before_direct_bell_calls() == 1,
                    "Contract S2: !whole direct chunked Metal Doorbell did not invoke on_before_direct_bell()");
            require(eng.stats().deferred_experts > 0,
                    "!whole direct chunked Metal Doorbell did not defer CPU misses");
            require(vec_close(g_direct, g_ref, 1e-4f),
                    "!whole direct chunked Metal Doorbell diverged from host moe_defer");
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])) &&
                        vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(g_both[1])),
                    "!whole direct chunked Metal Doorbell accept/reject rollback mismatch");
            eng.set_can_record_multi(true);

            // Mutual exclusion between window() (win_ > 0) and step() with guesses (!step_seqs_.empty())
            eng.set_win_for_test(2);
            bool threw_win = false;
            try {
                eng.step(seqs2.data(), toks2.data(), 2, g_both.data());
            } catch (const std::logic_error&) {
                threw_win = true;
            }
            eng.set_win_for_test(0);
            require(threw_win, "step() did not throw while win_ > 0 (shared snap_ mutual exclusion)");

            (void) eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, /*kept=*/{});
            bool threw_step = false;
            try {
                eng.window(toks2.data(), 2);
            } catch (const std::logic_error&) {
                threw_step = true;
            }
            eng.clear_step_seqs_for_test();
            require(threw_step, "window() did not throw while step_seqs_ non-empty (shared snap_ mutual exclusion)");

            // Window halves + --snap-dtype fp16: second half (at=2) must advance snap_at_ by 2 * snap_stride_ * 2B
            // (not 2 * rec_n_ * 4B which would overflow the tight 3-slot FP16 allocation) and keep(3) restores slot 2.
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto halves_restored = eng.test_window_halves_fp16(toks4, /*keep_n=*/3);
            require(eng.halves_snap_at_seen().size() == 2,
                    "window() halves test did not execute both halves on layer 0");
            const ptrdiff_t half_delta = static_cast<const uint8_t*>(eng.halves_snap_at_seen()[1]) -
                                         static_cast<const uint8_t*>(eng.halves_snap_at_seen()[0]);
            require(half_delta == ptrdiff_t(2 * eng.fp16_snap_stride_bytes()),
                    "Engine::run() halves snap_at_ did not use 16-bit snap_ptr/snap_stride_ byte stride");
            require(vec_exact(halves_restored, eng.tok_embed_fp16_ref(toks4[2])),
                    "window() halves FP16 keep(3) did not restore exact FP16 slot 2 state");
            unsetenv("STRATA_METAL_BELL");
        }
        {
            // 1) Residual model without supports_batch_mtp() + --batch-mtp ON skips --batch-mtp buffers.
            BatchMtpAllocEngine::Config c_unsup{};
            c_unsup.from_residual = true;
            c_unsup.can_batch_mtp = false;
            c_unsup.enable_batch_mtp = true;
            c_unsup.window = 4;
            c_unsup.batch = 3;
            BatchMtpAllocEngine res_unsup(c_unsup);
            require(!res_unsup.has_step_snap() && !res_unsup.has_step_h() && !res_unsup.has_h_guesses() &&
                        res_unsup.logit_rows_alloc() == 4,
                    "residual model without supports_batch_mtp() still allocated unused --batch-mtp buffers");

            // 2) Qwen4-like (residual + supports_batch_mtp() + hc=4) + --batch-mtp ON with window=1, batch=3,
            //    prompt_batch=8, n_used=8, n_ff_exp=512 (card_rows=64 > buf_rows=8) allocates all --batch-mtp
            //    buffers, 2*(batch+1) at_/step_h_ rows, and card_rows()-sized g_/h_/q8_ scratch.
            BatchMtpAllocEngine::Config c_q4_on{};
            c_q4_on.from_residual = true;
            c_q4_on.can_batch_mtp = true;
            c_q4_on.enable_batch_mtp = true;
            c_q4_on.window = 1;
            c_q4_on.batch = 3;
            c_q4_on.n_used = 8;
            c_q4_on.n_ff_exp = 512;
            c_q4_on.prompt_batch = 8;
            c_q4_on.hc = 4;
            BatchMtpAllocEngine q4_on(c_q4_on);
            const size_t card_r = (size_t) q4_on.card_rows_alloc();
            require(card_r == 64 && q4_on.has_step_snap() && q4_on.has_step_h() && q4_on.has_h_guesses() &&
                        q4_on.logit_rows_alloc() == 8,
                    "Qwen4-like --batch-mtp ON model failed to allocate --batch-mtp buffers");
            require(q4_on.g_floats() >= card_r * 2 * (size_t) c_q4_on.n_ff_exp &&
                        q4_on.h_floats() >= card_r * (size_t) c_q4_on.n_ff_exp,
                    "moe_card() scratch g_/h_ undersized when card_rows() > buf_rows_");
            require(q4_on.check_q8_bytes(card_r * strata::kernels::native_q8_1_bytes(c_q4_on.n_ff_exp)),
                    "moe_card() scratch q8_ undersized when card_rows() > buf_rows_");
            require(q4_on.check_at_rows(8) && q4_on.check_step_h_rows(8),
                    "Qwen4-like --batch-mtp ON at_ or step_h_ undersized for 2*(batch+1) rows");

            // 3) Qwen4-like + --batch-mtp OFF stays strictly opt-in (allocates none of the --batch-mtp buffers).
            BatchMtpAllocEngine::Config c_q4_off = c_q4_on;
            c_q4_off.enable_batch_mtp = false;
            BatchMtpAllocEngine q4_off(c_q4_off);
            require(!q4_off.has_step_snap() && !q4_off.has_step_h() && !q4_off.has_h_guesses() &&
                        q4_off.logit_rows_alloc() == 4,
                    "Qwen4-like --batch-mtp OFF unexpectedly allocated --batch-mtp buffers");

            // 4) Standard non-residual model + --batch-mtp ON allocates all buffers.
            BatchMtpAllocEngine::Config c_std{};
            c_std.from_residual = false;
            c_std.can_batch_mtp = true;
            c_std.enable_batch_mtp = true;
            c_std.window = 4;
            c_std.batch = 3;
            BatchMtpAllocEngine standard_mtp(c_std);
            require(standard_mtp.has_step_snap() && standard_mtp.has_step_h() && standard_mtp.has_h_guesses() &&
                        standard_mtp.logit_rows_alloc() == 8 && standard_mtp.check_at_rows(8) &&
                        standard_mtp.check_step_h_rows(8),
                    "non-residual MTP model failed to allocate --batch-mtp buffers");
            require(standard_mtp.snap_is_shared(),
                    "snap_ and step_snap_ did not share one unified rollback snapshot allocation");

            // 5) P1-B.2: --snap-dtype fp16/bf16 halves rollback snapshot bytes on supports_snap16() models,
            //    falls back to f32 when unsupported, and FP16 overflow triggers zero-realloc switch to bf16.
            BatchMtpAllocEngine::Config c_f32 = c_std;
            c_f32.can_snap16 = true;
            c_f32.snap_dtype = strata::poly::SnapDtype::kF32;
            BatchMtpAllocEngine snap_f32(c_f32);

            BatchMtpAllocEngine::Config c_fp16 = c_f32;
            c_fp16.snap_dtype = strata::poly::SnapDtype::kFP16;
            BatchMtpAllocEngine snap_fp16(c_fp16);
            require(snap_fp16.actual_snap_dtype() == strata::poly::SnapDtype::kFP16 &&
                        snap_fp16.snap_alloc_bytes() * 2 == snap_f32.snap_alloc_bytes() &&
                        snap_fp16.has_snap_ovf_buf(),
                    "--snap-dtype fp16 did not halve snapshot allocation or allocate overflow detector");
            const void* fp16_ptr_before = snap_fp16.snap_base_ptr();
            snap_fp16.simulate_snap_ovf_and_check();
            require(snap_fp16.actual_snap_dtype() == strata::poly::SnapDtype::kBF16 &&
                        snap_fp16.snap_base_ptr() == fp16_ptr_before &&
                        snap_fp16.snap_ovf_fallbacks() == 1 && snap_fp16.read_snap_ovf() == 0u,
                    "FP16 overflow did not lazily auto-switch to BF16 with zero reallocation");

            BatchMtpAllocEngine::Config c_bf16 = c_f32;
            c_bf16.snap_dtype = strata::poly::SnapDtype::kBF16;
            BatchMtpAllocEngine snap_bf16(c_bf16);
            require(snap_bf16.actual_snap_dtype() == strata::poly::SnapDtype::kBF16 &&
                        snap_bf16.snap_alloc_bytes() * 2 == snap_f32.snap_alloc_bytes() &&
                        !snap_bf16.has_snap_ovf_buf(),
                    "--snap-dtype bf16 did not halve snapshot allocation");

            BatchMtpAllocEngine::Config c_unsup16 = c_fp16;
            c_unsup16.can_snap16 = false;
            BatchMtpAllocEngine snap_unsup16(c_unsup16);
            require(snap_unsup16.actual_snap_dtype() == strata::poly::SnapDtype::kF32 &&
                        snap_unsup16.snap_alloc_bytes() == snap_f32.snap_alloc_bytes(),
                    "unsupported architecture did not fall back --snap-dtype fp16 to f32");

            // 6) P1-B.3: adaptive --batch-mtp auto gate hysteresis, preconditions, cooldown & 64-step re-probe
            BatchMtpAllocEngine::Config c_auto = c_f32;
            c_auto.enable_batch_mtp = true;
            c_auto.batch_mtp_mode = strata::poly::BatchMtpMode::kAuto;
            c_auto.batch_mtp_max_seqs = 2;
            c_auto.batch_mtp_min_hit = 0.60f;
            c_auto.defer_rank = -1;
            BatchMtpAllocEngine gate(c_auto);
            gate.set_all_cached_for_test(true);
            require(gate.test_should_draft(4),
                    "--batch-mtp auto with all_cached() did not allow drafting regardless of defer_rank/active_seqs");

            gate.set_all_cached_for_test(false);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto partial-cache with defer_rank=-1 unexpectedly allowed drafting");
            gate.set_defer_rank_for_test(0);
            require(gate.test_should_draft(2),
                    "--batch-mtp auto partial-cache with defer_rank=0 and active_seqs=2 should start ON");
            require(!gate.test_should_draft(3),
                    "--batch-mtp auto partial-cache with active_seqs=3 > max_seqs=2 did not skip drafting");
            require(gate.test_should_draft(2),
                    "transient active_seqs > max_seqs unexpectedly latched gate OFF when returning to active_seqs=2");

            // Low VRAM hit rate trips gate OFF after warmup, holds 8 steps, then recovers when hit_ema >= 0.60
            for (int i = 0; i < 12; ++i) gate.test_record_step(/*d_gpu=*/30, /*d_cpu=*/70, /*d_cpu_ms=*/20.0, 100.0);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto did not turn OFF on sustained low VRAM hit rate (< 0.55)");
            for (int i = 0; i < 20; ++i) gate.test_record_step(/*d_gpu=*/90, /*d_cpu=*/10, /*d_cpu_ms=*/5.0, 100.0);
            for (int h = 0; h < 8; ++h)
                require(!gate.test_should_draft(2), "--batch-mtp auto did not honor 8-step hysteresis cooldown");
            require(gate.test_should_draft(2),
                    "--batch-mtp auto did not recover ON once hit_ema >= min_hit after cooldown");
            // Burn the 8-step ON cooldown
            for (int h = 0; h < 8; ++h) require(gate.test_should_draft(2), "ON cooldown unexpectedly flipped OFF");

            // Low acceptance rate trips gate OFF, triggers 1-step re-probe on step 64, and recovers on good probe
            for (int i = 0; i < 12; ++i) gate.test_record_accept(2, 0);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto did not turn OFF on sustained low acceptance (< 0.25)");
            for (int h = 0; h < 8; ++h) require(!gate.test_should_draft(2), "OFF cooldown did not hold");
            for (int s_off = 0; s_off < 63; ++s_off)
                require(!gate.test_should_draft(2), "re-probe fired too early before 64 skipped steps");
            require(gate.test_should_draft(2), "--batch-mtp auto did not fire 1-step re-probe on step 64");
            gate.test_record_accept(2, 2);   // 100% accepted probe with fast recovery alpha=0.50 -> accept_ema >= 0.50
            require(gate.test_should_draft(2), "--batch-mtp auto did not recover ON after successful re-probe");
            for (int h = 0; h < 8; ++h) require(gate.test_should_draft(2), "ON cooldown after re-probe failed");

            // Healthy high-overlap CPU ratio (~0.88-0.91 under Metal bell_defer_) must NOT false-trip gate OFF.
            for (int i = 0; i < 25; ++i) gate.test_record_step(/*d_gpu=*/75, /*d_cpu=*/25, /*d_cpu_ms=*/90.0, 100.0);
            require(gate.test_should_draft(2),
                    "--batch-mtp auto falsely tripped OFF on healthy 0.90 overlapped CPU ratio");

            // Saturated CPU bottleneck ratio (> 0.94) trips gate OFF even with good hit/accept, recovers below 0.88
            for (int i = 0; i < 30; ++i) gate.test_record_step(/*d_gpu=*/75, /*d_cpu=*/25, /*d_cpu_ms=*/98.0, 100.0);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto did not turn OFF when cpu_ratio_ema > 0.94");
            for (int i = 0; i < 30; ++i) gate.test_record_step(/*d_gpu=*/75, /*d_cpu=*/25, /*d_cpu_ms=*/40.0, 100.0);
            for (int h = 0; h < 8; ++h) require(!gate.test_should_draft(2), "CPU-ratio OFF cooldown failed");
            require(gate.test_should_draft(2),
                    "--batch-mtp auto did not recover ON when cpu_ratio_ema dropped below 0.88");
        }
        {
            // Verify frequency-aware gradual Engine::shrink_host_ram(target_bytes) and Metal direct zero-blit stage().
            HostShrinkEngine eng;
            constexpr size_t kE = HostShrinkEngine::kExpBytes;
            constexpr size_t kM = HostShrinkEngine::kMatBytes;

            // target == 0 must be a no-op.
            require(eng.shrink_host_ram(0) == 0 && eng.host_dropped_empty() && !eng.pages_dropped_latched(),
                    "shrink_host_ram(0) unexpectedly dropped pages or mutated state");

            // Partial shrink (> 1 expert) drops ONLY the 2 coldest experts (e=2 then e=1), leaving hottest untouched.
            const size_t f1 = eng.shrink_host_ram(kE + 1);
            require(f1 == 2 * kE, "first partial shrink_host_ram did not free exactly 2 coldest experts");
            require(eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0 &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "first partial shrink_host_ram dropped wrong expert set");
            require(!eng.pages_dropped_latched(),
                    "partial shrink_host_ram prematurely latched host_pages_dropped_");

            // Second partial shrink drops the next coldest (e=3) without re-dropping e=2 or e=1.
            const size_t f2 = eng.shrink_host_ram(kE);
            require(f2 == kE, "second partial shrink_host_ram freed wrong byte count");
            require(eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 && eng.dropped_at(3) == 1 &&
                        eng.dropped_at(0) == 0 && eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "second partial shrink_host_ram did not advance to next coldest expert");
            require(!eng.pages_dropped_latched(),
                    "second partial shrink_host_ram latched before hottest expert was dropped");

            // Third partial shrink drops the last droppable expert (e=0) and latches host_pages_dropped_.
            const size_t f3 = eng.shrink_host_ram(kE);
            require(f3 == kE && eng.dropped_at(0) == 1 && eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0 &&
                        eng.pages_dropped_latched(),
                    "final partial shrink_host_ram did not drop last droppable expert and latch");
            require(eng.shrink_host_ram(kE) == 0,
                    "latched mild shrink_host_ram unexpectedly dropped pages again");

            // Emergency SIZE_MAX shrink bypasses host_pages_dropped_ and host_dropped_ to drop all 4 eligible experts
            // (covering OS mmap readahead / re-faulted pages), while still respecting L.slot[4] and locked_[5].
            const size_t f_emerg = eng.shrink_host_ram(SIZE_MAX);
            require(f_emerg == 4 * kE && eng.pages_dropped_latched() &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "emergency shrink_host_ram(SIZE_MAX) did not bypass latch/host_dropped_");

            // clear_host_dropped(il, e) after host_pages_dropped_ == true resets the latch so a subsequent mild
            // shrink can drop the re-faulted expert again.
            eng.mark_reused(0, 1);
            require(!eng.pages_dropped_latched() && eng.dropped_at(1) == 0,
                    "clear_host_dropped() did not reset host_pages_dropped_ and host_dropped_[1]");
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(1) == 1 && eng.pages_dropped_latched(),
                    "mild shrink_host_ram after clear_host_dropped() did not drop re-faulted expert and re-latch");

            // Metal direct zero-blit Engine::stage() writes directly to host_view(stage_) with no h_stage_ bounce
            // buffers, zeroes kTail, and clears host_dropped_ for staged experts.
            const int32_t stage_ids[2] = {2, 0};
            eng.run_stage(stage_ids, 2);
            require(!eng.has_stage_pins(), "Metal direct stage() unexpectedly allocated h_stage_ bounce buffers");
            require(eng.dropped_at(2) == 0 && eng.dropped_at(0) == 0 && !eng.pages_dropped_latched(),
                    "stage() did not clear host_dropped_ and unlatch for re-staged experts");
            const uint8_t* sb = eng.stage_host_bytes();
            const size_t step = eng.layer_gu_step();
            const size_t down_at = strata::poly::pad(2 * step);
            auto all_eq = [](const uint8_t* p, size_t n, uint8_t v) {
                for (size_t i = 0; i < n; ++i)
                    if (p[i] != v) return false;
                return true;
            };
            require(all_eq(sb + 0 * step, kM, 0x10 + 2) &&
                        all_eq(sb + 0 * step + kM, kM, 0x30 + 2) &&
                        all_eq(sb + 1 * step, kM, 0x10 + 0) &&
                        all_eq(sb + 1 * step + kM, kM, 0x30 + 0) &&
                        all_eq(sb + down_at + 0 * kM, kM, 0x50 + 2) &&
                        all_eq(sb + down_at + 1 * kM, kM, 0x50 + 0) &&
                        all_eq(sb + down_at + 2 * kM, strata::poly::kTail, 0),
                    "Metal direct stage() output bytes or zeroed kTail mismatch");

            // note_host_ram_ok() clears host_dropped_ and resets latch; full SIZE_MAX drops all 4 droppable experts
            // while respecting VRAM-cached L.slot[4] and locked_[5], and mild shrink afterwards returns 0.
            eng.note_host_ram_ok();
            require(eng.host_dropped_empty() && !eng.pages_dropped_latched(),
                    "note_host_ram_ok() did not clear host_dropped_ and host_pages_dropped_");
            const size_t f_all = eng.shrink_host_ram(SIZE_MAX);
            require(f_all == 4 * kE && eng.pages_dropped_latched(),
                    "shrink_host_ram(SIZE_MAX) did not drop all 4 droppable experts while respecting slot/locked");
            require(eng.shrink_host_ram(kE) == 0,
                    "mild shrink_host_ram after SIZE_MAX did not respect host_pages_dropped_ latch");

            // Also verify kept_ branch (without pool_) orders coldest-first without re-dropping on mild shrink,
            // while emergency SIZE_MAX bypasses host_dropped_ and drops all 4 eligible experts.
            eng.note_host_ram_ok();
            eng.set_kept_all();
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(2) == 1 && eng.dropped_at(1) == 0 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0,
                    "kept_ gradual shrink did not drop coldest expert first");
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0,
                    "kept_ gradual shrink did not advance to second coldest expert");
            require(eng.shrink_host_ram(SIZE_MAX) == 4 * kE &&
                        eng.dropped_at(0) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(2) == 1 && eng.dropped_at(3) == 1 &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "kept_ emergency shrink_host_ram(SIZE_MAX) did not drop all 4 eligible experts");
            eng.clear_kept();
        }
        {
            // WHI-1413: Metal partial-cache auto-window and --ram-experts-mib -1 tight-unified-RAM conflict guard.
            using strata::poly::Engine;
            require(Engine::metal_auto_window(8, true, true, true) == 2,
                    "metal_auto_window should reduce recurrent partial-cache default 8 -> 2 (Qwen4/Qwen3.5)");
            require(Engine::metal_auto_window(8, true, false, true) == 8,
                    "metal_auto_window must keep 8 when all experts fit in VRAM");
            require(Engine::metal_auto_window(4, true, true, true) == 2,
                    "metal_auto_window should reduce recurrent partial-cache default 4 -> 2 (GLM5/Inkling2)");
            require(Engine::metal_auto_window(4, true, false, true) == 4,
                    "metal_auto_window must keep 4 when all experts fit in VRAM");
            require(Engine::metal_auto_window(4, true, true, false) == 4,
                    "metal_auto_window must keep 4 when STRATA_AUTO_WINDOW=0");
            require(Engine::metal_auto_window(8, false, true, true) == 8,
                    "metal_auto_window must keep 8 when model has no recurrent state");
            require(Engine::metal_auto_window(1, true, true, true) == 1,
                    "metal_auto_window must never raise window 1");

            MemoryEngine eng(true);
            constexpr uint64_t GiB = uint64_t(1) << 30;
            // Small-RAM 16 GiB balanced cap (48% = ~7.68 GiB): 6 GiB used + 4 GiB experts -> partial cache.
            eng.total_ram = 16 * GiB;
            eng.mock_metal_used = size_t(6) * GiB;
            eng.configure_auto_window_fixture(4, size_t(350) << 20);  // ~4.1 GiB total experts > ~1.68 GiB room
            require(eng.test_predict_partial_cache(),
                    "16 GiB balanced Metal with 4 GiB experts > 1.68 GiB cap room should predict partial cache");
            // Same experts with plenty of cap room on 64 GiB (no small_cap): tiny experts -> all cached.
            eng.total_ram = 64 * GiB;
            eng.host = 40 * GiB;
            eng.mock_metal_used.reset();
            eng.configure_auto_window_fixture(4, size_t(1) << 20);
            require(!eng.test_predict_partial_cache(),
                    "64 GiB Metal with 12 MiB experts and 40 GiB available should predict all-cached");
            // > 24 GiB balanced Metal with tight live host headroom (4 GiB reserve leaves only 8 MiB < 12 MiB experts).
            eng.host = 4 * GiB + (size_t(8) << 20);
            require(eng.test_predict_partial_cache(),
                    "64 GiB balanced Metal with tightened host headroom should predict partial cache");
            eng.host = 40 * GiB;
            // Explicit STRATA_GPU_EXPERTS cap below total experts -> partial cache; equal -> all cached.
            eng.configure_auto_window_fixture(4, size_t(1) << 20, 2);
            require(eng.test_predict_partial_cache(), "expert_cap_ < total should predict partial cache");
            eng.configure_auto_window_fixture(4, size_t(1) << 20, 4);
            require(!eng.test_predict_partial_cache(), "expert_cap_ == total should predict all-cached");

            // Conflict guard: --ram-experts-mib -1 on tight unified RAM.
            eng.total_ram = 16 * GiB;
            eng.host = 5 * GiB;
            // Explicit -1, partial cache, 8 GiB outside + 1.25 GiB soft floor > 8 GiB (total/2) -> conflict!
            eng.configure_ram_conflict_fixture(true, 2, 10, size_t(8) * GiB, uint64_t(1280) << 20);
            require(eng.test_ram_experts_conflict(),
                    "explicit --ram-experts-mib -1 with 8 GiB cold on 16 GiB RAM should warn");
            // Not explicit (-2 auto) -> no conflict warning.
            eng.configure_ram_conflict_fixture(false, 2, 10, size_t(8) * GiB, uint64_t(1280) << 20);
            require(!eng.test_ram_experts_conflict(), "auto ram_experts_mib must not trigger explicit -1 warning");
            // All cached -> no conflict warning.
            eng.configure_ram_conflict_fixture(true, 10, 10, size_t(8) * GiB, uint64_t(1280) << 20);
            require(!eng.test_ram_experts_conflict(), "all-cached model must not trigger -1 warning");
            // Plenty of RAM (64 GiB total, 40 GiB available) -> no conflict warning.
            eng.total_ram = 64 * GiB;
            eng.host = 40 * GiB;
            eng.configure_ram_conflict_fixture(true, 2, 10, size_t(8) * GiB, uint64_t(3072) << 20);
            require(!eng.test_ram_experts_conflict(), "64 GiB RAM with 40 GiB free must not trigger -1 warning");
            // 64 GiB total but only 6 GiB available right now -> tight_avail triggers warning.
            eng.host = 6 * GiB;
            require(eng.test_ram_experts_conflict(),
                    "64 GiB RAM with only 6 GiB available vs 8+3 GiB need should trigger tight_avail warning");
        }
        // Track B: Zero-copy indexed-row --draft-vocab-file (Qwen4 single-stream MTP, --batch-mtp on/auto,
        // STRATA_QWEN4_DRAFT_VOCAB_FILE, F32 & Q8_0 heads, fast-fail validation, and zero GPU alloc when disabled).
        {
            namespace fs = std::filesystem;
            using strata::poly::BatchMtpMode;
            using strata::poly::Engine;
            using strata::poly::Options;
            using strata::poly::Qwen4;

            struct ScopedEnv {
                std::string key, old_val;
                bool had = false;
                ScopedEnv(const char* k, const char* v) : key(k) {
                    if (const char* cur = std::getenv(k)) { had = true; old_val = cur; }
                    if (v) setenv(key.c_str(), v, 1);
                    else unsetenv(key.c_str());
                }
                ~ScopedEnv() {
                    if (had) setenv(key.c_str(), old_val.c_str(), 1);
                    else unsetenv(key.c_str());
                }
            };

            struct TempDir {
                fs::path path;
                TempDir() {
                    path = fs::temp_directory_path() / ("poly_metal_draft_vocab_" + std::to_string(getpid()));
                    fs::remove_all(path);
                    fs::create_directories(path);
                }
                ~TempDir() {
                    std::error_code ec;
                    fs::remove_all(path, ec);
                }
            } tmp;

            // Minimal self-contained GGUF v3 builder (mirrors poly_regression_test.cpp)
            struct MiniGguf {
                struct Kv { std::string k; uint32_t t; std::vector<uint8_t> v; };
                struct Tensor { std::string n; std::vector<uint64_t> dims; uint32_t t; std::vector<uint8_t> raw; };
                std::vector<Kv> kvs;
                std::vector<Tensor> tensors;

                static void put_u32(std::vector<uint8_t>& b, uint32_t x) {
                    const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &x, 4);
                }
                static void put_u64(std::vector<uint8_t>& b, uint64_t x) {
                    const size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &x, 8);
                }
                static void put_f32(std::vector<uint8_t>& b, float x) {
                    const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &x, 4);
                }
                static void put_str(std::vector<uint8_t>& b, const std::string& s) {
                    put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end());
                }
                void add_str(const std::string& k, const std::string& s) {
                    std::vector<uint8_t> v; put_str(v, s); kvs.push_back({k, 8u, std::move(v)});
                }
                void add_u32(const std::string& k, uint32_t x) {
                    std::vector<uint8_t> v; put_u32(v, x); kvs.push_back({k, 4u, std::move(v)});
                }
                void add_f32(const std::string& k, float x) {
                    std::vector<uint8_t> v; put_f32(v, x); kvs.push_back({k, 6u, std::move(v)});
                }
                void add_u32_arr(const std::string& k, const std::vector<uint32_t>& xs) {
                    std::vector<uint8_t> v; put_u32(v, 4u); put_u64(v, xs.size());
                    for (uint32_t x : xs) put_u32(v, x);
                    kvs.push_back({k, 9u, std::move(v)});
                }
                void add_f32_tensor(const std::string& n, std::vector<uint64_t> dims, float fill) {
                    size_t cnt = 1; for (uint64_t d : dims) cnt *= (size_t) d;
                    std::vector<float> vals(cnt, fill);
                    add_f32_data(n, std::move(dims), vals);
                }
                void add_f32_data(const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& vals) {
                    std::vector<uint8_t> raw(vals.size() * 4);
                    if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
                    tensors.push_back({n, std::move(dims), 0u, std::move(raw)});
                }
                void add_q8_0_zero(const std::string& n, std::vector<uint64_t> dims) {
                    size_t rows = 1; for (size_t i = 1; i < dims.size(); ++i) rows *= (size_t) dims[i];
                    const size_t nb = (size_t) dims[0] / 32u;
                    tensors.push_back({n, std::move(dims), 8u, std::vector<uint8_t>(rows * nb * 34u, 0u)});
                }
                void add_q8_0_data(const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& vals) {
                    const size_t ni = (size_t) dims[0];
                    size_t rows = 1; for (size_t i = 1; i < dims.size(); ++i) rows *= (size_t) dims[i];
                    const size_t nb = ni / 32u;
                    std::vector<uint8_t> raw(rows * nb * 34u, 0u);
                    for (size_t r = 0; r < rows; ++r) {
                        for (size_t b = 0; b < nb; ++b) {
                            const float* xp = vals.data() + r * ni + b * 32u;
                            float amax = 0.0f;
                            for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(xp[i]));
                            const float d = amax / 127.0f;
                            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                            const _Float16 dh = _Float16(d);
                            uint8_t* dst = raw.data() + (r * nb + b) * 34u;
                            std::memcpy(dst, &dh, 2);
                            for (size_t i = 0; i < 32u; ++i) {
                                const int q = std::max(-127, std::min(127, (int) std::lrintf(xp[i] * inv)));
                                dst[2 + i] = (uint8_t) (int8_t) q;
                            }
                        }
                    }
                    tensors.push_back({n, std::move(dims), 8u, std::move(raw)});
                }
                void write(const fs::path& out_path) const {
                    std::vector<uint8_t> hdr;
                    put_u32(hdr, 0x46554747u);
                    put_u32(hdr, 3u);
                    put_u64(hdr, tensors.size());
                    put_u64(hdr, kvs.size());
                    for (const auto& kv : kvs) {
                        put_str(hdr, kv.k); put_u32(hdr, kv.t);
                        hdr.insert(hdr.end(), kv.v.begin(), kv.v.end());
                    }
                    auto align32 = [](uint64_t x) { return (x + 31u) & ~uint64_t(31u); };
                    uint64_t off = 0;
                    for (const auto& t : tensors) {
                        put_str(hdr, t.n); put_u32(hdr, (uint32_t) t.dims.size());
                        for (uint64_t d : t.dims) put_u64(hdr, d);
                        put_u32(hdr, t.t); put_u64(hdr, off);
                        off = align32(off + t.raw.size());
                    }
                    while ((hdr.size() & 31u) != 0) hdr.push_back(0u);
                    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
                    require(bool(f), "failed to create synthetic GGUF");
                    f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
                    uint64_t pos = 0;
                    for (const auto& t : tensors) {
                        if (!t.raw.empty()) f.write(reinterpret_cast<const char*>(t.raw.data()), (std::streamsize) t.raw.size());
                        pos += t.raw.size();
                        const uint64_t pad = align32(pos) - pos;
                        if (pad) {
                            const uint8_t zeros[32] = {};
                            f.write(reinterpret_cast<const char*>(zeros), (std::streamsize) pad);
                            pos += pad;
                        }
                    }
                    require(bool(f), "failed writing synthetic GGUF");
                }
            };

            auto write_synth_qwen4 = [&](const fs::path& model_path, bool q8_head) {
                constexpr uint32_t kTrunk = 1, kNextn = 1, kAll = kTrunk + kNextn;
                constexpr uint32_t kEmbd = 256, kVocab = 512, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 64;
                constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfShexp = 64;
                constexpr uint32_t kHead = 2, kKv = 1, kDim = 64;
                MiniGguf m;
                m.add_str("general.architecture", "qwen4exp");
                m.add_u32("qwen4exp.block_count", kAll);
                m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
                m.add_u32("qwen4exp.embedding_length", kEmbd);
                m.add_u32("qwen4exp.vocab_size", kVocab);
                m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
                m.add_u32("qwen4exp.hyper_connection.count", kHc);
                m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
                m.add_u32("qwen4exp.expert_count", kExp);
                m.add_u32("qwen4exp.expert_used_count", kUsed);
                m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
                m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfShexp);
                m.add_u32("qwen4exp.attention.head_count", kHead);
                m.add_u32("qwen4exp.attention.head_count_kv", kKv);
                m.add_u32("qwen4exp.attention.key_length", kDim);
                m.add_u32("qwen4exp.attention.value_length", kDim);
                m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
                m.add_u32("qwen4exp.ssm.conv_kernel", 4u);
                m.add_u32("qwen4exp.ssm.state_size", 32u);
                m.add_u32("qwen4exp.ssm.group_count", 1u);
                m.add_u32("qwen4exp.ssm.time_step_rank", 1u);
                m.add_u32("qwen4exp.ssm.inner_size", 32u);
                m.add_u32_arr("qwen4exp.attention.recurrent_layers", {0u, 0u});
                m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});

                std::vector<float> emb((size_t) kVocab * kEmbd, 0.25f);
                m.add_f32_data("token_embd.weight", {kEmbd, kVocab}, emb);

                std::vector<float> out_w((size_t) kVocab * kEmbd, 0.0f);
                for (uint32_t i = 0; i < kEmbd; ++i) {
                    out_w[(size_t) 17 * kEmbd + i] = 2.0f;    // global winner (full/prefix vocab)
                    out_w[(size_t) 411 * kEmbd + i] = 1.25f;  // high-ID winner (>= n_vocab/2) when 17 absent
                    out_w[(size_t) 5 * kEmbd + i] = 0.40f;    // low-ID runner-up
                }
                if (q8_head) m.add_q8_0_data("output.weight", {kEmbd, kVocab}, out_w);
                else m.add_f32_data("output.weight", {kEmbd, kVocab}, out_w);

                auto add_gr = [&](const std::string& prefix, bool need_inject) {
                    m.add_f32_tensor(prefix + "_norm.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(prefix + "_down.weight", {kHcDim, kHcLr}, 0.0f);
                    m.add_f32_tensor(prefix + "_up.weight", {kHcLr, kHcDim}, 0.0f);
                    if (need_inject) m.add_f32_tensor(prefix + "_inject.weight", {kHcDim, kHc}, 0.0f);
                };
                add_gr("output_hc", false);
                for (uint32_t il = 0; il < kAll; ++il) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    add_gr(p + "hc_attn", true);
                    add_gr(p + "hc_ffn", true);
                    m.add_q8_0_zero(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim});
                    m.add_q8_0_zero(p + "attn_k.weight", {kEmbd, kKv * kDim});
                    m.add_q8_0_zero(p + "attn_v.weight", {kEmbd, kKv * kDim});
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_zero(p + "attn_output.weight", {kHead * kDim, kEmbd});
                    m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
                    m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.0f);
                    m.add_q8_0_zero(p + "ffn_gate_shexp.weight", {kEmbd, kFfShexp});
                    m.add_q8_0_zero(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp});
                    m.add_q8_0_zero(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd});
                    m.add_q8_0_zero(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp});
                    m.add_q8_0_zero(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
                }
                const std::string mp = "blk." + std::to_string(kTrunk) + ".";
                std::vector<float> eh((size_t) kEmbd * (2u * kEmbd), 0.0f);
                for (uint32_t i = 0; i < kEmbd; ++i) eh[(size_t) i * (2u * kEmbd) + i] = 1.0f;
                m.add_f32_data(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, eh);
                m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
                m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
                add_gr(mp + "nextn.hc_head", false);
                m.write(model_path);
            };

            auto write_synth_non_qwen4 = [&](const fs::path& model_path) {
                constexpr uint32_t kEmbd = 64, kVocab = 64, kExp = 2, kUsed = 1, kFf = 32, kHead = 2, kKv = 1, kDim = 32;
                MiniGguf m;
                m.add_str("general.architecture", "qwen35moe");
                m.add_u32("qwen35moe.block_count", 1u);
                m.add_u32("qwen35moe.embedding_length", kEmbd);
                m.add_u32("qwen35moe.vocab_size", kVocab);
                m.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
                m.add_u32("qwen35moe.expert_count", kExp);
                m.add_u32("qwen35moe.expert_used_count", kUsed);
                m.add_u32("qwen35moe.expert_feed_forward_length", kFf);
                m.add_u32("qwen35moe.expert_shared_feed_forward_length", kFf);
                m.add_u32("qwen35moe.attention.head_count", kHead);
                m.add_u32("qwen35moe.attention.head_count_kv", kKv);
                m.add_u32("qwen35moe.attention.key_length", kDim);
                m.add_u32("qwen35moe.attention.value_length", kDim);
                m.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
                m.add_u32_arr("qwen35moe.rope.dimension_sections", {8u, 8u, 8u});
                m.add_u32("qwen35moe.full_attention_interval", 1u);
                m.add_u32("qwen35moe.ssm.conv_kernel", 4u);
                m.add_u32("qwen35moe.ssm.state_size", 32u);
                m.add_u32("qwen35moe.ssm.group_count", 1u);
                m.add_u32("qwen35moe.ssm.time_step_rank", 1u);
                m.add_u32("qwen35moe.ssm.inner_size", 32u);
                m.add_f32_tensor("token_embd.weight", {kEmbd, kVocab}, 0.1f);
                m.write(model_path);
            };

            auto write_ids = [](const fs::path& p, const std::vector<int32_t>& ids) {
                std::ofstream f(p, std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize) (ids.size() * sizeof(int32_t)));
            };

            const fs::path q4_f32_path = tmp.path / "qwen4_f32.gguf";
            const fs::path q4_q8_path = tmp.path / "qwen4_q8.gguf";
            const fs::path non_q4_path = tmp.path / "qwen35_tiny.gguf";
            write_synth_qwen4(q4_f32_path, false);
            write_synth_qwen4(q4_q8_path, true);
            write_synth_non_qwen4(non_q4_path);

            // Unsorted non-contiguous curated vocab: excludes global winner 17, includes high-ID 411 (>= 256) & runner-up 5.
            const std::vector<int32_t> cur_ids = {500, 411, 5, 0, 1, 2, 3, 4, 10, 20, 300, 511};
            const fs::path vocab_cur = tmp.path / "curated.bin";
            const fs::path vocab_empty = tmp.path / "empty.bin";
            const fs::path vocab_mis = tmp.path / "misaligned.bin";
            const fs::path vocab_big = tmp.path / "toobig.bin";
            const fs::path vocab_neg = tmp.path / "neg.bin";
            const fs::path vocab_oob = tmp.path / "oob.bin";
            const fs::path vocab_dup = tmp.path / "dup.bin";
            write_ids(vocab_cur, cur_ids);
            { std::ofstream f(vocab_empty, std::ios::binary | std::ios::trunc); }
            { std::ofstream f(vocab_mis, std::ios::binary | std::ios::trunc); const char b[5] = {1, 0, 0, 0, 2}; f.write(b, 5); }
            { std::vector<int32_t> big(513); for (int i = 0; i < 513; ++i) big[(size_t) i] = i % 512; write_ids(vocab_big, big); }
            write_ids(vocab_neg, {0, -1, 5});
            write_ids(vocab_oob, {0, 5, 512});
            write_ids(vocab_dup, {0, 411, 5, 411});

            // 1. Direct loader validation + order preservation (must NOT sort!)
            {
                std::vector<int32_t> loaded;
                std::string err;
                require(strata::poly::load_draft_vocab_file(vocab_cur.string(), 512, loaded, err),
                        "load_draft_vocab_file must accept valid curated file");
                require(loaded == cur_ids, "load_draft_vocab_file must preserve exact file order (never sort)");
                require(!strata::poly::load_draft_vocab_file("", 512, loaded, err), "reject empty path");
                require(!strata::poly::load_draft_vocab_file(vocab_cur.string(), 0, loaded, err), "reject n_vocab <= 0");
                require(!strata::poly::load_draft_vocab_file((tmp.path / "missing.bin").string(), 512, loaded, err), "reject missing");
                require(!strata::poly::load_draft_vocab_file(vocab_empty.string(), 512, loaded, err), "reject empty file");
                require(!strata::poly::load_draft_vocab_file(vocab_mis.string(), 512, loaded, err), "reject misaligned file");
                require(!strata::poly::load_draft_vocab_file(vocab_big.string(), 512, loaded, err), "reject > n_vocab entries");
                require(!strata::poly::load_draft_vocab_file(vocab_neg.string(), 512, loaded, err), "reject negative token id");
                require(!strata::poly::load_draft_vocab_file(vocab_oob.string(), 512, loaded, err), "reject >= n_vocab token id");
                require(!strata::poly::load_draft_vocab_file(vocab_dup.string(), 512, loaded, err), "reject duplicate token id");

                // Validate real repo terminal/data/draft_vocab.bin if reachable
                const fs::path repo_vocab = fs::path(__FILE__).parent_path().parent_path().parent_path().parent_path() /
                                            "terminal" / "data" / "draft_vocab.bin";
                if (fs::exists(repo_vocab)) {
                    std::vector<int32_t> real_ids;
                    require(strata::poly::load_draft_vocab_file(repo_vocab.string(), 248320, real_ids, err),
                            "in-repo terminal/data/draft_vocab.bin must validate cleanly for Qwen4 n_vocab=248320");
                    require(real_ids.size() == 106299, "draft_vocab.bin must contain 106,299 entries");
                }
            }

            ScopedEnv e_vf("STRATA_QWEN4_DRAFT_VOCAB_FILE", nullptr);
            ScopedEnv e_dv("STRATA_POLY_DF2_VOCAB", nullptr);

            // 2. Test BOTH F32 and Q8_0 target output.weight E2E on Metal Qwen4 MTP (single-stream & --batch-mtp on/auto)
            for (bool q8_head : {false, true}) {
                const fs::path& mp = q8_head ? q4_q8_path : q4_f32_path;
                auto base_opts = [&]() {
                    Options o;
                    o.model = mp.string();
                    o.metal_balanced = false;
                    o.max_context = 64;
                    o.prompt_batch = 32;
                    o.graphs = false;
                    o.kv_grow = false;
                    o.window = 4;
                    return o;
                };

                // Baseline: --no-draft vs default-OFF MTP must be bit-exact on target eval() logits
                std::vector<float> base_logits;
                int32_t base_pick = -1;
                {
                    Options o = base_opts();
                    o.draft = false;
                    auto eng = Engine::open(o);
                    const int32_t toks[2] = {1, 2};
                    eng->eval(toks, 2, true);
                    base_logits.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    base_pick = strata::poly::most_likely(base_logits.data(), (int) base_logits.size());
                    require(base_pick == 17, "synthetic Qwen4 baseline target pick must be 17");
                }
                {
                    Options o = base_opts();
                    require(o.draft_vocab_file.empty(), "Options::draft_vocab_file must default empty (OFF)");
                    auto eng = Engine::open(o);
                    const int32_t toks[2] = {1, 2};
                    eng->eval(toks, 2, true);
                    require(std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0,
                            "default-OFF Qwen4 MTP target logits must be bit-exact with --no-draft");
                    float prob = 0.f;
                    const int32_t g = eng->draft(base_pick, 0, &prob);
                    require(g == 17, "default-OFF Qwen4 MTP must draft token 17");
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    require(q4 && q4->mtp_curated_vocab_rows() == 0, "default-OFF MTP must not allocate mtp_dvocab_");
                }

                // Single-stream MTP with --draft-vocab-file: target logits bit-exact, MTP remaps to high-ID 411
                {
                    Options o = base_opts();
                    o.draft_vocab_file = vocab_cur.string();
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    require(q4 && q4->mtp_curated_vocab_rows() == (int) cur_ids.size(),
                            "--draft-vocab-file must populate mtp_dvocab_ with curated row count");
                    const int32_t toks[2] = {1, 2};
                    eng->eval(toks, 2, true);
                    require(std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0,
                            "--draft-vocab-file must keep target eval() logits 100% bit-exact");
                    float prob0 = 0.f, prob1 = 0.f;
                    const int32_t g0 = eng->draft(base_pick, 0, &prob0);
                    const int32_t g1 = eng->draft(g0, 1, &prob1);
                    require(g0 == 411 && g1 == 411 && prob0 > 0.f && prob1 > 0.f,
                            "--draft-vocab-file single-stream MTP must remap draft picks to high-ID 411");
                }

                // Single-stream MTP with STRATA_QWEN4_DRAFT_VOCAB_FILE env var + CLI precedence over env var
                {
                    ScopedEnv sv("STRATA_QWEN4_DRAFT_VOCAB_FILE", vocab_cur.string().c_str());
                    Options o = base_opts();
                    auto eng = Engine::open(o);
                    const int32_t toks[2] = {1, 2};
                    eng->eval(toks, 2, true);
                    require(std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0,
                            "STRATA_QWEN4_DRAFT_VOCAB_FILE must keep target logits bit-exact");
                    float prob = 0.f;
                    require(eng->draft(base_pick, 0, &prob) == 411,
                            "STRATA_QWEN4_DRAFT_VOCAB_FILE must remap single-stream MTP to 411");
                }
                {
                    // CLI --draft-vocab-file takes precedence over STRATA_QWEN4_DRAFT_VOCAB_FILE
                    ScopedEnv sv("STRATA_QWEN4_DRAFT_VOCAB_FILE", (tmp.path / "nonexistent_env.bin").string().c_str());
                    Options o = base_opts();
                    o.draft_vocab_file = vocab_cur.string();
                    auto eng = Engine::open(o);
                    const int32_t toks[2] = {1, 2};
                    eng->eval(toks, 2, true);
                    float prob = 0.f;
                    require(eng->draft(base_pick, 0, &prob) == 411,
                            "CLI --draft-vocab-file must take precedence over STRATA_QWEN4_DRAFT_VOCAB_FILE");
                }

                // --batch-mtp on AND --batch-mtp auto with --draft-vocab-file and STRATA_QWEN4_DRAFT_VOCAB_FILE
                for (BatchMtpMode mode : {BatchMtpMode::kOn, BatchMtpMode::kAuto}) {
                    for (bool use_env : {false, true}) {
                        ScopedEnv sv("STRATA_QWEN4_DRAFT_VOCAB_FILE", use_env ? vocab_cur.string().c_str() : nullptr);
                        Options o = base_opts();
                        o.batch = 2;
                        o.batch_mtp = true;
                        o.batch_mtp_mode = mode;
                        if (!use_env) o.draft_vocab_file = vocab_cur.string();
                        auto eng = Engine::open(o);
                        require(eng->steps_guesses(), "Qwen4 --batch-mtp on/auto must report steps_guesses() == true");
                        const int32_t toks[2] = {1, 2};
                        eng->bind(0); eng->eval(toks, 2, true);
                        require(std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0,
                                "--batch-mtp curated vocab seq 0 target logits must be bit-exact");
                        eng->bind(1); eng->eval(toks, 2, true);
                        require(std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0,
                                "--batch-mtp curated vocab seq 1 target logits must be bit-exact");
                        const int seqs[2] = {0, 1};
                        const int32_t cur_toks[2] = {base_pick, base_pick};
                        int32_t guesses[2] = {-1, -1};
                        eng->draft_many(seqs, cur_toks, 2, guesses);
                        require(guesses[0] == 411 && guesses[1] == 411,
                                "--batch-mtp draft_many() must remap both sequences to high-ID 411");
                        // Exercise step() with guesses + keep_step() end-to-end
                        eng->step(seqs, cur_toks, 2, guesses);
                        const int kept[2] = {1, 2};
                        eng->keep_step(kept);
                    }
                }

                // Partial-cache Metal doorbell path (STRATA_GPU_EXPERTS=1, defer_rank=0) with curated vocab:
                // covers both single-stream draft() and --batch-mtp auto draft_many() single-submit doorbell ordering.
                if (q8_head) {
                    ScopedEnv sge("STRATA_GPU_EXPERTS", "1");
                    {
                        Options o = base_opts();
                        o.draft_vocab_file = vocab_cur.string();
                        o.defer_rank = 0;
                        auto eng = Engine::open(o);
                        const int32_t toks[2] = {1, 2};
                        eng->eval(toks, 2, true);
                        require(std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0,
                                "partial-cache doorbell single-stream target logits must be bit-exact");
                        float prob = 0.f;
                        require(eng->draft(base_pick, 0, &prob) == 411 && prob > 0.f,
                                "partial-cache doorbell single-stream draft() must remap to 411");
                    }
                    {
                        Options o = base_opts();
                        o.batch = 2;
                        o.batch_mtp = true;
                        o.batch_mtp_mode = BatchMtpMode::kAuto;
                        o.defer_rank = 0;
                        o.draft_vocab_file = vocab_cur.string();
                        auto eng = Engine::open(o);
                        const int32_t toks[2] = {1, 2};
                        eng->bind(0); eng->eval(toks, 2, true);
                        eng->bind(1); eng->eval(toks, 2, true);
                        const int seqs[2] = {0, 1};
                        const int32_t cur_toks[2] = {base_pick, base_pick};
                        int32_t guesses[2] = {-1, -1};
                        eng->draft_many(seqs, cur_toks, 2, guesses);
                        require(guesses[0] == 411 && guesses[1] == 411,
                                "partial-cache doorbell --batch-mtp auto draft_many() must remap both seqs to 411");
                    }
                }
            }

            // 3. Zero GPU allocation when --no-draft or --window 1 with valid --draft-vocab-file
            {
                auto measure_used = [](const Options& o) -> size_t {
                    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
                    ck(g::device_synchronize());
                    ck(g::mem_get_info(&free0, &tot0));
                    auto eng = Engine::open(o);
                    auto* q4 = dynamic_cast<Qwen4*>(eng.get());
                    require(q4 && q4->mtp_curated_vocab_rows() == 0,
                            "--no-draft / --window 1 must NOT allocate mtp_dvocab_");
                    ck(g::device_synchronize());
                    ck(g::mem_get_info(&free1, &tot1));
                    const size_t used0 = tot0 > free0 ? tot0 - free0 : 0;
                    const size_t used1 = tot1 > free1 ? tot1 - free1 : 0;
                    return used1 > used0 ? used1 - used0 : 0;
                };
                for (bool use_no_draft : {true, false}) {
                    Options o0;
                    o0.model = q4_f32_path.string();
                    o0.metal_balanced = false;
                    o0.max_context = 64; o0.prompt_batch = 32; o0.graphs = false; o0.kv_grow = false;
                    if (use_no_draft) { o0.draft = false; o0.window = 4; }
                    else { o0.draft = true; o0.window = 1; }
                    Options o1 = o0;
                    o1.draft_vocab_file = vocab_cur.string();
                    const size_t b0 = measure_used(o0);
                    const size_t b1 = measure_used(o1);
                    require(b1 == b0, "valid --draft-vocab-file with --no-draft / --window 1 must allocate 0 extra GPU bytes");
                }
            }

            // 4. Fast-fail checks: non-qwen4exp, flag/env conflicts, invalid files (including with --no-draft / --window 1)
            auto expect_reject = [&](const Options& o, const char* substr, const char* label) {
                bool ok = false;
                try {
                    (void) Engine::open(o);
                } catch (const std::exception& e) {
                    ok = std::string(e.what()).find(substr) != std::string::npos;
                    if (!ok) std::fprintf(stderr, "unexpected error for %s: %s\n", label, e.what());
                }
                require(ok, label);
            };
            {
                Options o;
                o.model = non_q4_path.string();
                o.max_context = 64; o.prompt_batch = 32; o.graphs = false; o.kv_grow = false;
                o.draft_vocab_file = vocab_cur.string();
                expect_reject(o, "supported only for qwen4exp", "reject --draft-vocab-file on non-qwen4exp");
            }
            {
                Options o;
                o.model = q4_f32_path.string();
                o.max_context = 64; o.prompt_batch = 32; o.graphs = false; o.kv_grow = false;
                o.draft_vocab_file = vocab_cur.string();
                o.draft_vocab = 128;
                expect_reject(o, "cannot be combined with --draft-vocab", "reject --draft-vocab-file + --draft-vocab");
            }
            {
                ScopedEnv sdv("STRATA_POLY_DF2_VOCAB", "128");
                Options o;
                o.model = q4_f32_path.string();
                o.max_context = 64; o.prompt_batch = 32; o.graphs = false; o.kv_grow = false;
                o.draft_vocab_file = vocab_cur.string();
                expect_reject(o, "cannot be combined with STRATA_POLY_DF2_VOCAB",
                              "reject --draft-vocab-file + STRATA_POLY_DF2_VOCAB");
            }
            for (auto [bad_path, substr, label] : std::vector<std::tuple<std::string, const char*, const char*>>{
                     {(tmp.path / "missing.bin").string(), "cannot open draft vocabulary file", "reject missing file"},
                     {vocab_empty.string(), "is empty", "reject empty file"},
                     {vocab_mis.string(), "multiple of 4", "reject misaligned file"},
                     {vocab_big.string(), "exceeding model vocabulary size", "reject too-large file"},
                     {vocab_neg.string(), "out-of-range token id", "reject negative id"},
                     {vocab_oob.string(), "out-of-range token id", "reject OOB id"},
                     {vocab_dup.string(), "duplicate token id", "reject duplicate id"}}) {
                for (int mode = 0; mode < 3; ++mode) {
                    Options o;
                    o.model = q4_f32_path.string();
                    o.max_context = 64; o.prompt_batch = 32; o.graphs = false; o.kv_grow = false;
                    o.draft_vocab_file = bad_path;
                    if (mode == 1) o.draft = false;      // must still fast-fail under --no-draft!
                    else if (mode == 2) o.window = 1;    // must still fast-fail under --window 1!
                    expect_reject(o, substr, label);
                }
            }
        }
        {
            // Engine::run() !whole direct chunked Metal Doorbell with Expert Deferral (bell_defer_):
            // 1) Parity & chunking (t=2,3,4; CHUNK=2,1,0 vs host moe_defer and recorded whole Metal Doorbell)
            // 2) Rollback & keep() internal replay exclusion (F32 + FP16 snapshots, from == n and from < n)
            // 3) Guards (--defer-rank -1, can_direct_bell=false, L.fixed=false, n==1 no-graphs eval, prefill eval)
            // 4) Exception / BellOff unwind safety (chunk 0 & chunk 1 throws + clean post-unwind recovery)
            // 5) Real paged UVA BasinKvPool integration (short-context pos+n<=res & long-context pos+n>res)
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

            const std::vector<int32_t> toks2 = {2, 6};
            const std::vector<int32_t> toks3 = {1, 4, 9};
            const std::vector<int32_t> toks4 = {1, 3, 5, 7};
            const std::vector<int32_t> tok1 = {5};

            StepBellEngine eng;
            eng.configure_window_snapshots(strata::poly::SnapDtype::kF32, 3);

            // 1) Parity & Chunking: t = 2, 3, 4 across STRATA_METAL_BELL_CHUNK = 2, 1, 0
            //    vs host moe_defer (STRATA_METAL_BELL=0) AND vs recorded whole Metal Doorbell.
            std::vector<float> host_ref4;
            for (const std::vector<int32_t>& toks : {toks2, toks3, toks4}) {
                const int t = int(toks.size());

                // Host moe_defer reference (STRATA_METAL_BELL=0)
                setenv("STRATA_METAL_BELL", "0", 1);
                eng.set_can_record_multi(false);
                eng.reset_stats();
                const auto host_ref = eng.window_and_read(toks, /*defer_rank=*/0, /*keep_n=*/1);
                require(eng.stats().deferred_experts > 0,
                        "run() host moe_defer reference did not defer CPU misses");
                if (t == 4) host_ref4 = host_ref;

                // Recorded whole Metal Doorbell reference (can_record_multi_ = true)
                unsetenv("STRATA_METAL_BELL");
                setenv("STRATA_METAL_BELL_CHUNK", "2", 1);
                eng.invalidate();
                eng.set_can_record_multi(true);
                (void) eng.window_and_read(toks, /*defer_rank=*/0, /*keep_n=*/1); // warmup: discover L.card = 1
                (void) eng.took_record();
                eng.reset_direct_bell_calls();
                eng.reset_stats();
                const auto whole_ref = eng.window_and_read(toks, /*defer_rank=*/0, /*keep_n=*/1);
                require(eng.took_record() && eng.before_direct_bell_calls() == 0,
                        "run() recorded whole Metal Doorbell did not record or unexpectedly called on_before_direct_bell");
                require(vec_close(whole_ref, host_ref, 1e-4f),
                        "run() recorded whole Metal Doorbell diverged from host moe_defer");

                // Direct chunked Metal Doorbell (!whole: can_record_multi_ = false) for CHUNK = 2, 1, 0
                eng.set_can_record_multi(false);
                for (const char* chunk_str : {"2", "1", "0"}) {
                    setenv("STRATA_METAL_BELL_CHUNK", chunk_str, 1);
                    eng.reset_direct_bell_calls();
                    eng.reset_stats();
                    const auto direct_out = eng.window_and_read(toks, /*defer_rank=*/0, /*keep_n=*/1);
                    require(eng.before_direct_bell_calls() == 1 && eng.last_direct_bell_tokens_per_seq() == t,
                            "run() direct bell did not invoke on_before_direct_bell once with tokens_per_seq == t");
                    require(eng.stats().deferred_experts > 0 && eng.stats().deferred_experts == 9 * t &&
                                eng.stats().gpu_experts == 10 * t && eng.stats().cpu_experts == 10 * t,
                            "run() direct bell expert / deferral accounting mismatch");
                    require(vec_close(direct_out, host_ref, 1e-4f),
                            "run() direct chunked Metal Doorbell diverged from host moe_defer reference");
                    require(vec_close(direct_out, whole_ref, 1e-6f),
                            "run() direct chunked Metal Doorbell diverged from recorded whole Metal Doorbell");
                }
            }

            // 2) Rollback & keep() Replay Exclusion (both F32 and FP16 snapshots)
            setenv("STRATA_METAL_BELL_CHUNK", "2", 1);
            eng.set_can_record_multi(false);
            for (const auto dtype : {strata::poly::SnapDtype::kF32, strata::poly::SnapDtype::kFP16}) {
                // Full snapshot places (3): keep(1), keep(2), keep(3), keep(4) exact restored state
                eng.configure_window_snapshots(dtype, /*places=*/3);
                for (int k = 1; k <= 4; ++k) {
                    eng.reset_direct_bell_calls();
                    eng.reset_keep_replay_calls();
                    (void) eng.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/k);
                    require(eng.before_direct_bell_calls() == 1 && eng.last_direct_bell_tokens_per_seq() == 4,
                            "run() direct bell rollback test did not invoke on_before_direct_bell once");
                    require(eng.keep_replay_calls() == 0,
                            "full-snapshot keep() unexpectedly triggered replay");
                    const auto want = (dtype == strata::poly::SnapDtype::kFP16 && k < 4)
                                          ? eng.tok_embed_fp16_ref(toks4[size_t(k - 1)])
                                          : eng.tok_embed_ref(toks4[size_t(k - 1)]);
                    require(vec_exact(eng.read_seq_state_rec(0), want),
                            "run() direct bell window() + keep(k) did not restore exact snapshot state");
                }

                // Spread snapshot places (2 -> from=2 < 3 replays 1 token; 1 -> from=1 < 3 replays 2 tokens):
                // verify keep() internal replay runs cleanly and does NOT trigger on_before_direct_bell.
                for (int places : {2, 1}) {
                    eng.configure_window_snapshots(dtype, places);
                    eng.reset_direct_bell_calls();
                    eng.reset_keep_replay_calls();
                    (void) eng.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/3);
                    require(eng.keep_replay_calls() == 1,
                            "spread-snapshot keep(3) did not exercise internal replay (from < n)");
                    require(eng.before_direct_bell_calls() == 1 && eng.last_direct_bell_tokens_per_seq() == 4,
                            "keep() internal replay unexpectedly triggered on_before_direct_bell");
                    require(vec_exact(eng.read_seq_state_rec(0), eng.tok_embed_ref(toks4[2])),
                            "spread-snapshot keep(3) replay did not reconstruct exact token-2 state");
                }
            }
            eng.configure_window_snapshots(strata::poly::SnapDtype::kF32, /*places=*/3);

            // 3) Guards
            // 3a) --defer-rank -1 (default): direct bell stays off and zero experts deferred
            eng.set_can_record_multi(false);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            const auto nodef_ref4 = eng.window_and_read(toks4, /*defer_rank=*/-1, /*keep_n=*/1);
            require(eng.before_direct_bell_calls() == 0 && eng.stats().deferred_experts == 0,
                    "run() with --defer-rank -1 unexpectedly entered direct bell or deferred experts");

            // 3b) can_direct_bell() == false: falls back cleanly to non-deferred layer-by-layer doorbell
            eng.set_can_direct_bell(false);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            const auto no_direct_out = eng.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
            require(eng.before_direct_bell_calls() == 0 && eng.stats().deferred_experts == 0,
                    "can_direct_bell()==false unexpectedly invoked direct bell or deferred experts");
            require(vec_close(no_direct_out, nodef_ref4, 1e-4f),
                    "can_direct_bell()==false fallback diverged from non-deferred reference");
            eng.set_can_direct_bell(true);

            // 3c) L.fixed == false on one layer: falls back cleanly to non-deferred layer-by-layer doorbell
            eng.set_fixed_layer_override(5);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            const auto nonfixed_out = eng.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
            require(eng.before_direct_bell_calls() == 0 && eng.stats().deferred_experts == 0,
                    "L.fixed==false on one layer unexpectedly invoked direct bell or deferred experts");
            require(vec_close(nonfixed_out, nodef_ref4, 1e-4f),
                    "L.fixed==false fallback diverged from non-deferred reference");
            eng.set_fixed_layer_override(-1);

            // 3f) Multimodal images_ & QSA lookback guard: direct bell must be skipped whenever images overlap
            //     [pos_ - lookback, pos_ + n) so turns()/block_turns() stream_synchronize() cannot deadlock Metal GPU.
            eng.set_can_record_multi(false);
            eng.set_defer_rank(0);
            eng.set_test_image(/*at=*/4, /*n=*/4); // image spans [4, 8)
            eng.set_image_lookback(0);
            // Overlapping window [2, 6): rejected by engine-level has_images guard
            eng.bind(0);
            eng.set_pos_for_test(2);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            eng.window(toks4.data(), 4);
            eng.keep(1);
            require(eng.before_direct_bell_calls() == 0 && eng.stats().deferred_experts == 0,
                    "run() direct bell did not reject window overlapping images_");

            // Pure-text decode right after image with QSA idx_block=4 lookback (lookback=3):
            // [8, 12) and [10, 14) do not overlap [4, 8) directly, but pos - 3 < 8 -> rejected by can_direct_bell(n).
            eng.set_image_lookback(3);
            for (int64_t p : {int64_t(8), int64_t(10)}) {
                eng.set_pos_for_test(p);
                eng.reset_direct_bell_calls();
                eng.reset_stats();
                eng.window(toks4.data(), 4);
                eng.keep(1);
                require(eng.before_direct_bell_calls() == 0 && eng.stats().deferred_experts == 0,
                        "run() direct bell did not honor QSA image lookback window");
            }
            // Past lookback (pos=11 -> 11 - 3 == 8 >= im.at + im.n): direct bell re-enables cleanly!
            eng.set_pos_for_test(11);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            eng.window(toks4.data(), 4);
            eng.keep(1);
            require(eng.before_direct_bell_calls() == 1 && eng.last_direct_bell_tokens_per_seq() == 4 &&
                        eng.stats().deferred_experts > 0,
                    "run() direct bell did not re-enable once pos moved past image lookback window");
            eng.set_image_lookback(0);
            eng.clear_test_images();

            // 3d) n == 1 with opt_.graphs = false and eval(tok, 1, want_logits=true) + --defer-rank 0
            eng.set_graphs(false);
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto eval1_ref = eng.eval_and_read(tok1, /*want_logits=*/true, /*defer_rank=*/0);
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "2", 1);
            eng.reset_direct_bell_calls();
            eng.reset_stats();
            const auto eval1_out = eng.eval_and_read(tok1, /*want_logits=*/true, /*defer_rank=*/0);
            require(eng.before_direct_bell_calls() == 1 && eng.last_direct_bell_tokens_per_seq() == 1,
                    "n==1 --no-graphs eval(want_logits=true) did not invoke on_before_direct_bell with tokens_per_seq==1");
            require(eng.stats().deferred_experts > 0 && vec_close(eval1_out, eval1_ref, 1e-4f),
                    "n==1 --no-graphs eval(want_logits=true) direct bell did not defer or diverged from reference");
            eng.set_graphs(true);

            // 3e) Prefill eval(toks4, 4, want_logits=false) with --defer-rank 0: must NOT trigger direct bell
            eng.reset_direct_bell_calls();
            (void) eng.eval_and_read(toks4, /*want_logits=*/false, /*defer_rank=*/0);
            require(eng.before_direct_bell_calls() == 0,
                    "prefill eval(toks4, 4, want_logits=false) unexpectedly triggered direct bell");

            // 4) Exception / Unwind Safety: throw in chunk 0 (layers 1 & 2) and chunk 1 (layer 3)
            setenv("STRATA_METAL_BELL_CHUNK", "2", 1);
            eng.set_can_record_multi(false);
            for (int fail_layer : {1, 2, 3}) {
                eng.set_throw_at_layer(fail_layer);
                eng.reset_direct_bell_calls();
                bool caught = false;
                try {
                    (void) eng.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
                } catch (const std::runtime_error&) {
                    caught = true;
                }
                eng.set_throw_at_layer(-1);
                require(caught && eng.bell_state_clean(),
                        "run() direct bell exception did not unwind cleanly via BellOff / bell_unwind()");

                // Immediate subsequent window(toks4, 4) must succeed with exact parity and zero deadlock.
                eng.reset_direct_bell_calls();
                eng.reset_stats();
                const auto after_unwind = eng.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
                require(eng.before_direct_bell_calls() == 1 && eng.last_direct_bell_tokens_per_seq() == 4 &&
                            eng.bell_state_clean() && eng.stats().deferred_experts > 0 &&
                            vec_close(after_unwind, host_ref4, 1e-4f),
                        "run() direct bell did not recover cleanly after exception unwind");
            }

            // 5) Real Paged UVA BasinKvPool + Engine::run() Direct Bell Integration
            {
                setenv("STRATA_METAL_BELL_CHUNK", "2", 1);
                BasinRunDirectBellEngine bkv;
                require(bkv.basinkv_paged_uva() && bkv.basinkv_resident_tokens() == 64,
                        "BasinRunDirectBellEngine did not initialize paged UVA BasinKvPool with res=64");
                bkv.set_defer_rank(0);

                // 5a) Short context (pos + n <= res) real attend() parity + block-boundary crossing:
                //     First run !metal_bell_in_pass() reference (defer_rank=-1 -> append_prefill_chunk_seq_f32 + attend),
                //     then run direct-bell segmented path (defer_rank=0 -> append_decode_token_seq_f32 + segmented attend)
                //     and verify attention outputs match within 1e-4f across both attention layers.
                bkv.set_defer_rank(-1);
                bkv.prefill_tokens(14);
                bkv.window(toks4.data(), 4);
                const auto att_ref0 = bkv.read_att_out(0, 4);
                const auto att_ref1 = bkv.read_att_out(1, 4);
                require(std::any_of(att_ref0.begin(), att_ref0.end(), [](float v) { return v != 0.f; }) &&
                            std::any_of(att_ref1.begin(), att_ref1.end(), [](float v) { return v != 0.f; }),
                        "BasinKV short-context attend() reference produced all zeros");
                bkv.keep(1);
                bkv.reset();
                bkv.sync_stream();

                bkv.set_defer_rank(0);
                bkv.reset_direct_bell_calls();
                bkv.reset_bell_segmented_calls();
                bkv.prefill_tokens(14);
                require(bkv.pos() == 14 && bkv.basinkv_seq_len(0) == 14 && bkv.basinkv_seq_len(1) == 14 &&
                            bkv.before_direct_bell_calls() == 0,
                        "BasinKV short-context prefill(14) tracking mismatch or unexpected direct bell");

                bkv.reset_stats();
                bkv.window(toks4.data(), 4);
                bkv.check_basinkv_oom();
                const auto att_bell0 = bkv.read_att_out(0, 4);
                const auto att_bell1 = bkv.read_att_out(1, 4);
                require(vec_close(att_bell0, att_ref0, 1e-4f) && vec_close(att_bell1, att_ref1, 1e-4f),
                        "BasinKV short-context direct bell segmented attend() diverged from prefill-chunk attend()");
                require(bkv.before_direct_bell_calls() == 1 && bkv.last_direct_bell_tokens_per_seq() == 4 &&
                            bkv.bell_segmented_calls() == 2 && bkv.stats().deferred_experts > 0 &&
                            bkv.basinkv_seq_len(0) == 18 && bkv.basinkv_seq_len(1) == 18,
                        "BasinKV short-context window(4) crossing pos=16 failed direct bell / seq_len checks");

                bkv.keep(2);
                bkv.sync_stream();
                bkv.check_basinkv_oom();
                require(bkv.pos() == 16 && bkv.basinkv_seq_len(0) == 16 && bkv.basinkv_seq_len(1) == 16,
                        "BasinKV short-context keep(2) did not truncate seq_len back to 16");

                bkv.window(toks4.data(), 4);
                bkv.check_basinkv_oom();
                require(bkv.before_direct_bell_calls() == 2 && bkv.last_direct_bell_tokens_per_seq() == 4 &&
                            bkv.bell_segmented_calls() == 4 &&
                            bkv.basinkv_seq_len(0) == 20 && bkv.basinkv_seq_len(1) == 20,
                        "BasinKV short-context second window(4) failed direct bell / seq_len checks");

                bkv.keep(4);
                bkv.sync_stream();
                bkv.check_basinkv_oom();
                require(bkv.pos() == 20 && bkv.basinkv_seq_len(0) == 20 && bkv.basinkv_seq_len(1) == 20,
                        "BasinKV short-context keep(4) did not advance pos/seq_len to 20");

                // 5b) Short-to-long transition (pos < res < pos + n) + exact boundary keep(2) -> pos == res (64):
                //     prefill 62 -> window(toks4, 4) straddling pos=64 -> keep(2) to pos=64 -> next window(toks4, 4).
                bkv.reset();
                bkv.sync_stream();
                bkv.reset_direct_bell_calls();
                bkv.reset_bell_segmented_calls();
                bkv.reset_stats();
                bkv.prefill_tokens(62);
                bkv.check_basinkv_oom();
                require(bkv.pos() == 62 && bkv.basinkv_seq_len(0) == 62 && bkv.basinkv_seq_len(1) == 62,
                        "BasinKV straddle prefill(62) seq_len mismatch");

                bkv.window(toks4.data(), 4);
                bkv.check_basinkv_oom();
                require(bkv.before_direct_bell_calls() == 1 && bkv.last_direct_bell_tokens_per_seq() == 4 &&
                            bkv.bell_segmented_calls() == 2 && bkv.stats().deferred_experts > 0 &&
                            bkv.basinkv_seq_len(0) == 66 && bkv.basinkv_seq_len(1) == 66,
                        "BasinKV short-to-long straddle window(4) across pos=64 failed");

                bkv.keep(2);
                bkv.sync_stream();
                bkv.check_basinkv_oom();
                require(bkv.pos() == 64 && bkv.basinkv_seq_len(0) == 64 && bkv.basinkv_seq_len(1) == 64,
                        "BasinKV exact-boundary keep(2) did not truncate seq_len to res=64");

                bkv.window(toks4.data(), 4);
                bkv.check_basinkv_oom();
                require(bkv.before_direct_bell_calls() == 2 && bkv.bell_segmented_calls() == 4 &&
                            bkv.basinkv_seq_len(0) == 68 && bkv.basinkv_seq_len(1) == 68,
                        "BasinKV post-boundary window(4) from pos=64 failed");
                bkv.keep(4);
                bkv.sync_stream();
                bkv.check_basinkv_oom();
                require(bkv.pos() == 68 && bkv.basinkv_seq_len(0) == 68 && bkv.basinkv_seq_len(1) == 68,
                        "BasinKV post-boundary keep(4) seq_len mismatch");

                // 5c) Long context (pos + n > res): prefill 78 -> window(toks4, 4) crossing pos=80 -> keep(3).
                bkv.reset();
                bkv.sync_stream();
                bkv.reset_direct_bell_calls();
                bkv.reset_bell_segmented_calls();
                bkv.reset_stats();
                bkv.prefill_tokens(78);
                bkv.check_basinkv_oom();
                require(bkv.pos() == 78 && bkv.basinkv_seq_len(0) == 78 && bkv.basinkv_seq_len(1) == 78 &&
                            bkv.before_direct_bell_calls() == 0,
                        "BasinKV long-context prefill(78) tracking mismatch or unexpected direct bell");

                bkv.window(toks4.data(), 4);
                bkv.check_basinkv_oom();
                require(bkv.before_direct_bell_calls() == 1 && bkv.last_direct_bell_tokens_per_seq() == 4 &&
                            bkv.bell_segmented_calls() == 2 && bkv.stats().deferred_experts > 0 &&
                            bkv.basinkv_seq_len(0) == 82 && bkv.basinkv_seq_len(1) == 82,
                        "BasinKV long-context window(4) crossing pos=80 failed direct bell / seq_len checks");

                bkv.keep(3);
                bkv.sync_stream();
                bkv.check_basinkv_oom();
                require(bkv.pos() == 81 && bkv.basinkv_seq_len(0) == 81 && bkv.basinkv_seq_len(1) == 81,
                        "BasinKV long-context keep(3) did not truncate seq_len back to 81");

                // 5d) Mid-pass BasinKV throw recovery: throw at kAttnLayer1 (chunk 3) AFTER chunk 1 already appended
                //     4 tokens to bl=0; verify BellOff unwind leaves bell clean and next window() truncates stale bl=0.
                bkv.reset();
                bkv.sync_stream();
                bkv.prefill_tokens(14);
                bkv.set_throw_at_layer(BasinRunDirectBellEngine::kAttnLayer1);
                bool bkv_caught = false;
                try {
                    bkv.window(toks4.data(), 4);
                } catch (const std::runtime_error&) {
                    bkv_caught = true;
                }
                bkv.set_throw_at_layer(-1);
                require(bkv_caught && bkv.bell_state_clean() && bkv.pos() == 14 &&
                            bkv.basinkv_seq_len(0) == 18 && bkv.basinkv_seq_len(1) == 14,
                        "BasinKV mid-pass throw did not unwind cleanly or leave expected partial stale bl=0");
                bkv.reset_direct_bell_calls();
                bkv.window(toks4.data(), 4);
                bkv.check_basinkv_oom();
                require(bkv.before_direct_bell_calls() == 1 && bkv.bell_state_clean() &&
                            bkv.basinkv_seq_len(0) == 18 && bkv.basinkv_seq_len(1) == 18,
                        "BasinKV post-throw window() did not truncate stale bl=0 and recover cleanly");
                bkv.keep(2);
                bkv.sync_stream();
                bkv.check_basinkv_oom();
                require(bkv.pos() == 16 && bkv.basinkv_seq_len(0) == 16 && bkv.basinkv_seq_len(1) == 16,
                        "BasinKV post-throw keep(2) seq_len mismatch");

                // 5e) Tight paged pool headroom + CoW eviction in on_after_keep() when keep(win_) skips on_keep_truncate:
                //     pool_blocks=8: capture CoW of 32 tokens (4 blocks held by snap), reset, prefill 30 tokens
                //     (2 blocks used -> 2 free = exact headroom for 1 crossing), window(4) crossing pos=32 drains
                //     free to 0 -> keep(4) triggers on_after_keep() ensure_decode_headroom(..., allow_sync=true)
                //     which evicts CoW snapshot (free -> 4), allowing subsequent crossing at pos=48 with zero OOM.
                BasinRunDirectBellEngine bkv_tight(/*pool_blocks=*/8);
                bkv_tight.set_defer_rank(0);
                bkv_tight.prefill_tokens(32);
                const uint64_t cow_snap = bkv_tight.capture_cow(32);
                require(cow_snap != 0 && bkv_tight.has_cow(cow_snap),
                        "BasinKV tight-pool test failed to capture CoW prefix snapshot");
                bkv_tight.reset();
                bkv_tight.sync_stream();
                bkv_tight.prefill_tokens(30); // 1 sealed block/layer (2 blocks) + 4 snap blocks = 6/8 used, 2 free
                require(bkv_tight.free_blocks() == 2 && bkv_tight.has_cow(cow_snap),
                        "BasinKV tight-pool test did not reach exact 2-block headroom before window");
                bkv_tight.reset_direct_bell_calls();
                bkv_tight.window(toks4.data(), 4); // crosses pos=32 -> drains free from 2 to 0 on GPU
                require(bkv_tight.before_direct_bell_calls() == 1 && bkv_tight.has_cow(cow_snap),
                        "BasinKV tight-pool window(4) should not evict CoW before crossing consumes last 2 blocks");
                bkv_tight.keep(4); // full keep skips on_keep_truncate -> on_after_keep() refreshes headroom & evicts CoW!
                bkv_tight.sync_stream();
                bkv_tight.check_basinkv_oom();
                require(!bkv_tight.has_cow(cow_snap) && bkv_tight.free_blocks() == 4 &&
                            bkv_tight.pos() == 34 && bkv_tight.basinkv_seq_len(0) == 34 && bkv_tight.basinkv_seq_len(1) == 34,
                        "BasinKV on_after_keep() did not evict CoW prefix to restore decode headroom");
                bkv_tight.prefill_tokens(12); // pos=46
                bkv_tight.window(toks4.data(), 4); // crosses pos=48 cleanly using reclaimed blocks
                bkv_tight.keep(4);
                bkv_tight.sync_stream();
                bkv_tight.check_basinkv_oom();
                require(bkv_tight.pos() == 50 && bkv_tight.basinkv_seq_len(0) == 50 && bkv_tight.basinkv_seq_len(1) == 50,
                        "BasinKV subsequent boundary crossing after CoW eviction failed");
            }

            // 6) Looped next_layer() (Inkling2-like, 2 passes over core [2,6) -> 14 MoE visits, 16 total visits):
            //    verify (i) direct bell executes all 14 MoE visits across loop passes and leaves loop_pass == 0,
            //    and (ii) !direct_ok fallback (L.fixed=false inside core) finishes scan cleanly with loop_pass == 0.
            {
                LoopedDirectBellEngine looped;
                setenv("STRATA_METAL_BELL", "0", 1);
                const auto loop_host_ref = looped.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
                require(looped.loop_pass() == 0, "looped host moe_defer did not leave loop_pass == 0");

                unsetenv("STRATA_METAL_BELL");
                setenv("STRATA_METAL_BELL_CHUNK", "3", 1);
                const auto loop_nodef_ref = looped.window_and_read(toks4, /*defer_rank=*/-1, /*keep_n=*/1);
                require(looped.loop_pass() == 0, "looped non-deferred baseline did not leave loop_pass == 0");

                // (i) Direct chunked Metal Doorbell across 2 loop passes (14 MoE visits -> 13 deferred, 1 immediate)
                looped.reset_direct_bell_calls();
                looped.reset_layer_head_visits();
                looped.reset_stats();
                const auto loop_direct = looped.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
                require(looped.before_direct_bell_calls() == 1 && looped.last_direct_bell_tokens_per_seq() == 4 &&
                            looped.loop_pass() == 0 &&
                            looped.layer_head_visits() == LoopedDirectBellEngine::kTotalLayerVisits,
                        "looped direct bell did not run all 16 layer visits or left loop_pass != 0");
                require(looped.stats().gpu_experts == 14 * 4 && looped.stats().cpu_experts == 14 * 4 &&
                            looped.stats().deferred_experts == 13 * 4,
                        "looped direct bell expert / deferral accounting mismatch");
                require(vec_close(loop_direct, loop_host_ref, 1e-4f),
                        "looped direct bell diverged from looped host moe_defer");

                // (ii) !direct_ok with L.fixed=false on layer 3 (inside core): direct_ok scan must finish loop
                //      without short-circuiting so fallback starts at pass 0 and visits all 16 layers cleanly!
                looped.set_fixed_layer_override(3);
                looped.reset_direct_bell_calls();
                looped.reset_layer_head_visits();
                looped.reset_stats();
                const auto loop_fb = looped.window_and_read(toks4, /*defer_rank=*/0, /*keep_n=*/1);
                looped.set_fixed_layer_override(-1);
                require(looped.before_direct_bell_calls() == 0 && looped.loop_pass() == 0 &&
                            looped.layer_head_visits() == LoopedDirectBellEngine::kTotalLayerVisits &&
                            looped.stats().deferred_experts == 0,
                        "looped !direct_ok scan short-circuited pass_ or failed fallback visit count");
                require(vec_close(loop_fb, loop_nodef_ref, 1e-4f),
                        "looped !direct_ok fallback diverged from non-deferred baseline");
            }

            // 7) Metal stage_ring auto default policy (-1 => metal_optimize, 0 => off, 1 => on)
            {
                MemoryEngine sr;
                sr.set_metal_optimize(true);
                sr.set_stage_ring_opt(-1);
                require(sr.test_stage_ring_enabled(), "Metal stage_ring auto (-1) must default ON when metal_optimize=true");
                sr.set_metal_optimize(false);
                require(!sr.test_stage_ring_enabled(), "Metal stage_ring auto (-1) must be OFF when metal_optimize=false");
                sr.set_stage_ring_opt(1);
                require(sr.test_stage_ring_enabled(), "Explicit stage_ring=1 must enable regardless of metal_optimize");
                sr.set_metal_optimize(true);
                sr.set_stage_ring_opt(0);
                require(!sr.test_stage_ring_enabled(), "Explicit stage_ring=0 must disable Metal async staging ring");
            }

            // 8) 16 GiB M4 2-slot BasinKV + QSA + WHT-INT4 + Q8_0 hot + 320 MiB pool + FP16 snap budget audit:
            //    verify basinkv_resolve_pool_blocks(), basinkv_estimate_footprint(), plan_pool_sizes(), and
            //    16 GiB balanced Metal footprint cap leave >= 4,500 VRAM experts while keeping total footprint <= 7.9 GiB.
            {
                using namespace strata::poly;
                BasinKvConfig cfg{};
                cfg.n_seqs = 3;                // --batch 2 => 3 sequences (seq 0 + 2 slots)
                cfg.n_layers = 11;             // Qwen4 35B: 10 trunk attention layers + 1 MTP draft layer
                cfg.n_head_q = 16;
                cfg.n_head_kv = 2;
                cfg.head_dim = 256;
                cfg.rope_dim = 64;
                cfg.block_size = 16;
                basinkv_partition_window(2048, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
                cfg.max_seq_len = 32768;
                cfg.transfer_cap = 8;
                cfg.index_mode = basinkv_parse_index_mode("sphere");
                cfg.host_quant = BasinHostQuant::kWhtInt4;
                cfg.hot_quant = BasinHotQuant::kQ8_0;
                cfg.external_scores = true;    // --basinkv-qsa
                cfg.summary_first_layer = 10;  // layers 0..9 use QSA; only draft layer 10 uses Sphere summary
                cfg.pool_mib = 320;            // --basinkv-pool-mib 320

                const int32_t pool_blks = basinkv_resolve_pool_blocks(cfg);
                require(pool_blks > 20000, "320 MiB WHT-INT4 paged pool must resolve > 20,000 physical blocks");
                const BasinKvFootprint fp = basinkv_estimate_footprint(cfg);
                const size_t basinkv_total = fp.gpu_total_bytes + fp.host_pinned_bytes;
                require(fp.host_pinned_bytes <= (size_t(320) << 20), "BasinKV paged cold pool exceeded 320 MiB cap");
                require(basinkv_total <= (size_t(450) << 20), "2-slot BasinKV total GPU+pinned footprint unexpectedly large");

                // Add Qwen4 35B 2-slot fixed + recurrent + FP16 snap + QSA idx_pool + stage(128 MiB) + host PLE(76 MiB)
                // + bounded plan_pool_sizes() (~120 MiB for 12 mixed-quant classes):
                MemoryEngine te;
                const std::vector<size_t> q4_cls_bytes(12, size_t(1150) << 10);
                const std::vector<size_t> q4_out_cnt(12, 460);
                const auto [pool_slots, pool_bytes] = te.test_plan_pool_sizes(size_t(120) << 20, q4_cls_bytes, q4_out_cnt);
                require(pool_slots >= 96 && pool_bytes <= (size_t(120) << 20),
                        "12-class mixed-quant plan_pool_sizes must stay within 120 MiB budget");

                const size_t cap_16g = size_t(7864) << 20;               // 48% of 16 GiB unified RAM
                const size_t fixed_non_kv = size_t(1750) << 20;          // dense weights + embed + scratch + 128 MiB stage
                const size_t gdn_states_3seq = 3 * (size_t(66) << 20);   // 3 sequences GDN recurrent state (198 MiB)
                const size_t snap_fp16_3slot = 3 * (size_t(33) << 20);   // --snap-dtype fp16 rollback buffer (99 MiB)
                const size_t qsa_idx_3seq = 3 * 10 * (size_t(4) << 20);  // 3 seqs x 10 QSA layers x 4 MiB @ 32K (120 MiB)
                const size_t ple_cache_host = size_t(76) << 20;          // PleReader host row cache
                const size_t host_total = pool_bytes + ple_cache_host;
                const size_t metal_non_cache = fixed_non_kv + gdn_states_3seq + snap_fp16_3slot + qsa_idx_3seq + basinkv_total;
                const size_t vram_for_experts = cap_16g > (metal_non_cache + host_total)
                                                    ? (cap_16g - metal_non_cache - host_total)
                                                    : 0;
                const size_t avg_expert_bytes = size_t(1100) << 10;      // ~1.07 MiB avg for Qwen4 35B GSQ-RCO-IQ3_XXS
                const size_t est_vram_experts = vram_for_experts / avg_expert_bytes;
                require(est_vram_experts >= 4500, "2-slot BasinKV fp16 16 GiB budget must leave >= 4,500 VRAM experts");
                require(metal_non_cache + vram_for_experts + host_total <= (size_t(7900) << 20),
                        "2-slot BasinKV fp16 16 GiB total process footprint must stay <= 7.9 GiB");
            }

            // 9) Phase B.2: Anti-swap Metal budget (compressor + vm.swapusage), 512 MiB shrink hysteresis,
            //    growth-block under swap/compressor pressure, severe-swap cap, and pool_reseed() pressure skip.
            {
                constexpr uint64_t kGiB = uint64_t(1) << 30;
                constexpr uint64_t kMiB = uint64_t(1) << 20;
                const uint64_t total16 = 16 * kGiB;
                const uint64_t limit65 = (total16 / 100) * 65 + ((total16 % 100) * 65) / 100;
                const size_t cap16 = size_t((total16 / 100) * 48 + ((total16 % 100) * 48) / 100);

                // 9a. metal_small_ram_avail_from_vm(): wired > 55% OR wired + compressor > 65% OR swap >= 6.5 GiB ->
                //     strict file_backed; calm static desktop swap up to 6.4 GiB keeps non_pinned-bounded reclaimable.
                const uint64_t calm_ceil = (uint64_t(65) << 30) / 10;
                const auto ok_clean =
                    MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 2500 * kMiB, 4062 * kMiB, 1000 * kMiB, 512 * kMiB);
                require(ok_clean && *ok_clean == 4062 * kMiB, "clean 16 GiB Mac with low compressor/swap must keep reclaimable");
                const auto ok_dev_desktop =
                    MemoryEngine::eval_small_ram_vm(2200 * kMiB, total16, 2500 * kMiB, 4062 * kMiB, 6360 * kMiB, 3500 * kMiB);
                require(ok_dev_desktop && *ok_dev_desktop == 4062 * kMiB,
                        "normal 16 GiB dev Mac (54% wired+comp, 3.5 GiB static swap) must keep non_pinned-bounded reclaimable");
                const auto ok_calm_64 =
                    MemoryEngine::eval_small_ram_vm(2300 * kMiB, total16, 2659 * kMiB, 5100 * kMiB, 1921 * kMiB, 6550 * kMiB);
                require(ok_calm_64 && *ok_calm_64 == 5100 * kMiB,
                        "calm 6.40 GiB static swap (28% wired+comp) must keep non_pinned-bounded reclaimable");
                const auto at_edge =
                    MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, limit65 - 2 * kGiB, 4062 * kMiB, 2 * kGiB, calm_ceil - 1);
                require(at_edge && *at_edge == 4062 * kMiB, "exact 65% wired+comp and <6.5 GiB swap must still allow reclaimable");
                const auto comp_high =
                    MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 2500 * kMiB, 4062 * kMiB, 8500 * kMiB, 0);
                require(comp_high && *comp_high == 1200 * kMiB,
                        "wired + compressor > 65% did not fall back strictly to conservative file_backed");
                const auto swap_65g =
                    MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 2000 * kMiB, 4062 * kMiB, 500 * kMiB, calm_ceil);
                require(swap_65g && *swap_65g == 1200 * kMiB,
                        "swap >= 6.5 GiB did not fall back strictly to conservative file_backed");

                // 9b. metal_small_ram_cap_for(): zero change < 4 GiB swap; gentle <= 768 MiB trim for calm static
                //     [4, 6.5) GiB swap; full 1..2 GiB trim when swap_growing == true or swap >= 6.5 GiB.
                require(MemoryEngine::eval_small_ram_cap_for(total16, 0) == cap16, "0 swap cap must equal 48%");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 4 * kGiB - 1) == cap16,
                        "< 4 GiB swap cap must remain unchanged at 48%");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 4 * kGiB, /*growing=*/true) == cap16 - kGiB,
                        "4 GiB growing swap cap must trim by 1 GiB");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 5500 * kMiB, /*growing=*/true) == cap16 - 2 * kGiB,
                        "5.5 GiB growing swap cap must trim by full 2 GiB");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 4 * kGiB, /*growing=*/false) == cap16,
                        "4.0 GiB calm static swap cap must trim by 0");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 5 * kGiB, /*growing=*/false) == cap16 - 512 * kMiB,
                        "5.0 GiB calm static swap cap must trim gently by 512 MiB");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 5500 * kMiB, /*growing=*/false) == cap16 - 702 * kMiB,
                        "5500 MiB (5.37 GiB) calm static swap cap must trim smoothly by 702 MiB");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 5632 * kMiB, /*growing=*/false) == cap16 - 768 * kMiB,
                        "5.5 GiB (5632 MiB) calm static swap cap must trim gently by 768 MiB (~7,096 MiB cap)");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 6 * kGiB, /*growing=*/false) == cap16 - 768 * kMiB,
                        "6.0 GiB calm static swap cap must stay capped at 768 MiB gentle trim");
                require(MemoryEngine::eval_small_ram_cap_for(total16, calm_ceil - 1, /*growing=*/false) == cap16 - 768 * kMiB,
                        "just below 6.5 GiB calm static swap must still use gentle 768 MiB trim");
                require(MemoryEngine::eval_small_ram_cap_for(total16, calm_ceil, /*growing=*/false) == cap16 - 2 * kGiB,
                        "at 6.5 GiB swap ceiling even calm swap must use full 2 GiB trim");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 7500 * kMiB, /*growing=*/false) == cap16 - 2 * kGiB,
                        "7.5 GiB swap cap must trim by max 2 GiB");
                const size_t floor8 = size_t(((8 * kGiB) / 100) * 30 + (((8 * kGiB) % 100) * 30) / 100);
                require(MemoryEngine::eval_small_ram_cap_for(8 * kGiB, 7500 * kMiB) == floor8,
                        "8 GiB severe-swap trim must clamp at 30% floor");
                require(MemoryEngine::eval_small_ram_cap_for(32 * kGiB, 8 * kGiB) == SIZE_MAX,
                        "> 24 GiB cap must stay SIZE_MAX regardless of swap");

                // 9c. metal_mind_memory(): blocks growth under actively growing swap, severe swap (>= 5 GiB), or
                //     wired+comp > 50%; allows calm static mid-swap [2, 5) GiB recovery on 2nd non-growing sample;
                //     allows clean (< 2 GiB) severe-underfill recovery on 1st sample; applies severe-swap ceiling.
                MemoryEngine sw;
                sw.total_ram = total16;
                sw.policy_fixture();
                const size_t dense_b = 2200 * kMiB;
                sw.set_cache_bytes(3000 * kMiB);
                sw.mock_metal_used = dense_b + 3000 * kMiB;
                sw.host = 8 * kGiB;
                sw.small_host = 8 * kGiB;
                // Actively growing swap (+64 MiB/sample in [2, 5) GiB): growth MUST be blocked!
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 2048 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "1st mid-swap sample must wait for calm confirmation");
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 2112 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while swap jumped +64 MiB");
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 2240 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while swap crept upward");
                // Heavy swap (>= 6.5 GiB) even when flat: growth MUST be blocked!
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, calm_ceil, true};
                require(!sw.mind() && !sw.mind() && !sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while swap >= 6.5 GiB");
                // Under wired + compressor > 65% (even with 0 swap): growth MUST be blocked!
                sw.mock_vm_stats = {3 * kGiB, 8 * kGiB, 8 * kGiB, 0, true};
                require(!sw.mind() && !sw.mind() && !sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while wired + compressor > 65% RAM");
                // Clean Mac (swap < 2 GiB, wired + compressor <= 50%): severe underfill recovers on 1st sample!
                sw.mock_vm_stats = {2500 * kMiB, 1000 * kMiB, 8 * kGiB, 512 * kMiB, true};
                require(sw.mind() && sw.resizes == 1 && sw.resized_to == cap16 - dense_b,
                        "clean 16 GiB Mac did not recover expert cache after pressure cleared");
                // Severe swap (7.5 GiB): trims cap by 2 GiB -> shrinks cleanly once, then stays stable.
                sw.mock_metal_used = dense_b + sw.resized_to;
                sw.mock_vm_stats = {2500 * kMiB, 6500 * kMiB, 8 * kGiB, 7500 * kMiB, true};
                const size_t expect_sw_target = (cap16 - 2 * kGiB) - dense_b;
                require(sw.mind() && sw.resizes == 2 && sw.resized_to == expect_sw_target,
                        "severe 7.5 GiB swap did not trim working-set cap smoothly");
                // Static flat/falling mid-swap (3.5 GiB, wired+comp <= 50%): waits 1 calm sample, then recovers!
                sw.set_cache_bytes(3000 * kMiB);
                sw.mock_metal_used = dense_b + 3000 * kMiB;
                sw.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 3584 * kMiB, true};
                require(!sw.mind() && sw.resizes == 2,
                        "static 3.5 GiB swap must require 2 calm samples before growing");
                sw.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 3520 * kMiB, true};
                require(sw.mind() && sw.resizes == 3 && sw.resized_to == cap16 - dense_b,
                        "static falling 3.5 GiB swap did not recover expert cache on 2nd calm sample");
                // Target == 0 always shrinks immediately even if held < 512 MiB!
                sw.set_cache_bytes(100 * kMiB);
                sw.mock_metal_used = dense_b + 100 * kMiB;
                sw.small_host = 0;
                sw.host = 0;
                require(sw.mind() && sw.resizes == 4 && sw.resized_to == 0,
                        "target == 0 must shrink immediately even when held < 512 MiB");

                // 9c2. Calm static 6.4 GiB (6550 MiB) swap in metal_mind_memory() recovers to gentle 768 MiB cap
                //      (~7,096 MiB total) on 2nd calm sample and holds steady; active +64 MiB jump slashes to -2 GiB!
                MemoryEngine calm;
                calm.total_ram = total16;
                calm.policy_fixture();
                const size_t calm_cache = (cap16 - 768 * kMiB) - dense_b;
                calm.set_cache_bytes(2500 * kMiB);
                calm.mock_metal_used = dense_b + 2500 * kMiB;
                calm.host = 8 * kGiB;
                calm.small_host = 8 * kGiB;
                calm.mock_vm_stats = {2659 * kMiB, 1921 * kMiB, 8 * kGiB, 6550 * kMiB, true};
                require(!calm.mind() && calm.resizes == 0,
                        "1st calm 6.4 GiB swap sample must wait for 2nd calm confirmation");
                require(calm.mind() && calm.resizes == 1 && calm.resized_to == calm_cache,
                        "2nd calm 6.4 GiB swap sample must recover cache to gentle 768 MiB-trimmed cap");
                calm.mock_metal_used = dense_b + calm_cache;
                require(!calm.mind() && calm.resizes == 1,
                        "calm flat 6.4 GiB swap must preserve gentle 768 MiB cap without slashing cache");
                // Active +64 MiB swap jump -> swap_growing == true -> immediately slashes to full -2 GiB cap!
                calm.mock_vm_stats = {2659 * kMiB, 1921 * kMiB, 8 * kGiB, 6614 * kMiB, true};
                require(calm.mind() && calm.resizes == 2 && calm.resized_to == (cap16 - 2 * kGiB) - dense_b,
                        "growing 6.4 GiB swap must immediately enforce full -2 GiB trim");

                // 9d. metal_pool_reseed_allowed() + rekeep()/pool_reseed() calm-swap alignment (89d1e5c):
                //     allows calm static desktop swap < 6.5 GiB with reclaimable small_ram avail; blocks active swap
                //     growth (+32 MiB jump / +128 MiB creep), >= 6.5 GiB ceiling, wired>55%, wired+comp>65%, low RAM,
                //     and rekeep backoff; never mutates metal_swap_{prev,low}_bytes_; bounds fill bytes by RAM floor.
                {
                    const uint64_t wired55 = (total16 / 100) * 55 + ((total16 % 100) * 55) / 100;
                    const char* why = nullptr;
                    // Pure helper truth table
                    const MemoryEngine::MetalVmStats vm_calm55 = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, 5500 * kMiB, true};
                    require(MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_calm55,
                                                                   UINT64_MAX, UINT64_MAX, &why) && why == nullptr,
                            "calm 5.5 GiB swap with no baseline must allow pool_reseed");
                    const MemoryEngine::MetalVmStats vm_calm64 = {2659 * kMiB, 1921 * kMiB, 5 * kGiB, calm_ceil - 1, true};
                    require(MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_calm64,
                                                                   calm_ceil - 1, calm_ceil - 1, &why),
                            "flat 6.5 GiB - 1 calm static swap must allow pool_reseed");
                    // Exact 6.5 GiB ceiling -> blocked
                    const MemoryEngine::MetalVmStats vm_ceil65 = {2 * kGiB, 1 * kGiB, 5 * kGiB, calm_ceil, true};
                    require(!MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_ceil65,
                                                                    calm_ceil, calm_ceil, &why) &&
                                why && std::strcmp(why, "swap>=6.5GiB") == 0,
                            "swap >= 6.5 GiB must block pool_reseed");
                    // Active +32 MiB jump boundary (exact +32 MiB allowed, +32 MiB + 1 blocked)
                    const MemoryEngine::MetalVmStats vm_j32 = {2 * kGiB, 1 * kGiB, 5 * kGiB, 4 * kGiB + 32 * kMiB, true};
                    require(MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_j32,
                                                                   4 * kGiB, 4 * kGiB, &why),
                            "exact +32 MiB swap delta must stay allowed");
                    const MemoryEngine::MetalVmStats vm_j32p = {2 * kGiB, 1 * kGiB, 5 * kGiB, 4 * kGiB + 32 * kMiB + 1, true};
                    require(!MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_j32p,
                                                                    4 * kGiB, 4 * kGiB, &why) &&
                                why && std::strcmp(why, "swap-growing") == 0,
                            "+32 MiB + 1 swap jump must block pool_reseed");
                    // Active +128 MiB creep boundary (exact +128 MiB allowed, +128 MiB + 1 blocked)
                    const MemoryEngine::MetalVmStats vm_c128 = {2 * kGiB, 1 * kGiB, 5 * kGiB, 4 * kGiB + 128 * kMiB, true};
                    require(MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_c128,
                                                                   4 * kGiB + 128 * kMiB, 4 * kGiB, &why),
                            "exact +128 MiB swap creep must stay allowed");
                    const MemoryEngine::MetalVmStats vm_c128p = {2 * kGiB, 1 * kGiB, 5 * kGiB, 4 * kGiB + 128 * kMiB + 1, true};
                    require(!MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_c128p,
                                                                    4 * kGiB + 128 * kMiB + 1, 4 * kGiB, &why) &&
                                why && std::strcmp(why, "swap-growing") == 0,
                            "+128 MiB + 1 swap creep must block pool_reseed");
                    // Overflow safety on UINT64_MAX - 10 baselines
                    const MemoryEngine::MetalVmStats vm_ovf = {2 * kGiB, 1 * kGiB, 5 * kGiB, 4 * kGiB, true};
                    require(!MemoryEngine::eval_swap_is_growing(vm_ovf, UINT64_MAX - 10, UINT64_MAX - 10),
                            "swap growth check must not overflow near UINT64_MAX");
                    // wired > 55% and wired + comp > 65%
                    const MemoryEngine::MetalVmStats vm_w55 = {wired55 + 1, 0, 5 * kGiB, 0, true};
                    require(!MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_w55,
                                                                    0, 0, &why) &&
                                why && std::strcmp(why, "vm-pressure") == 0,
                            "wired > 55% must block pool_reseed");
                    const MemoryEngine::MetalVmStats vm_p65 = {limit65 - 2 * kGiB, 2 * kGiB + 1, 5 * kGiB, 0, true};
                    require(!MemoryEngine::eval_pool_reseed_allowed(false, 4000 * kMiB, 1280 * kMiB, total16, vm_p65,
                                                                    0, 0, &why) &&
                                why && std::strcmp(why, "vm-pressure") == 0,
                            "wired + comp > 65% must block pool_reseed");
                    // low-ram and rekeep-shrunk
                    require(!MemoryEngine::eval_pool_reseed_allowed(false, 854 * kMiB, 1280 * kMiB, total16, vm_calm55,
                                                                    UINT64_MAX, UINT64_MAX, &why) &&
                                why && std::strcmp(why, "low-ram") == 0,
                            "avail < floor must block pool_reseed");
                    require(!MemoryEngine::eval_pool_reseed_allowed(true, 4000 * kMiB, 1280 * kMiB, total16, vm_calm55,
                                                                    UINT64_MAX, UINT64_MAX, &why) &&
                                why && std::strcmp(why, "rekeep-shrunk") == 0,
                            "rekeep_backed_off must block pool_reseed");
                }

                // Live MemoryEngine rekeep() + pool_reseed() checks
                MemoryEngine rs;
                rs.total_ram = total16;
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.host = 854 * kMiB;   // low file-backed AND no small_host override -> below 1280 MiB floor
                rs.mock_vm_stats = {2 * kGiB, 1 * kGiB, 4 * kGiB, 0, true};
                rs.call_pool_reseed();
                require(rs.current_prompt_rows() == 0 && rs.reseed_skips() == 1,
                        "pool_reseed() did not skip when avail < host_min_free_bytes_");
                require(rs.swap_prev() == UINT64_MAX && rs.swap_low() == UINT64_MAX,
                        "pool_reseed() must never seed or mutate metal_swap_{prev,low}_bytes_");

                // Calm 5.5 GiB static desktop swap with low file-backed host (850 MiB) but healthy small_ram avail
                // (4000 MiB): BOTH rekeep() and pool_reseed() MUST succeed without skipping or mutating swap baseline!
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.host = 850 * kMiB;
                rs.small_host = 4000 * kMiB;
                rs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, 5500 * kMiB, true};
                rs.call_rekeep();
                require(!rs.rekeep_backed_off_flag(),
                        "rekeep() must allow calm 5.5 GiB desktop swap with healthy small_ram avail");
                rs.call_pool_reseed();
                require(rs.current_prompt_rows() == 0 && rs.reseed_skips() == 1,
                        "pool_reseed() must NOT skip under calm 5.5 GiB desktop swap");
                require(rs.swap_prev() == UINT64_MAX && rs.swap_low() == UINT64_MAX,
                        "allowed pool_reseed() must not mutate metal_swap_{prev,low}_bytes_");

                // Swap >= 6.5 GiB blocks BOTH rekeep() and pool_reseed().
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.small_host = 4000 * kMiB;
                rs.mock_vm_stats = {2 * kGiB, 1 * kGiB, 5 * kGiB, calm_ceil, true};
                rs.call_rekeep();
                require(rs.rekeep_backed_off_flag(), "rekeep() must back off under swap >= 6.5 GiB");
                rs.call_pool_reseed();
                require(rs.reseed_skips() == 2, "pool_reseed() must skip under swap >= 6.5 GiB");

                // Actively growing swap (+64 MiB over baseline) blocks BOTH rekeep() and pool_reseed() without
                // mutating the baseline (so metal_mind_memory() still observes the jump!).
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.set_swap_baseline(4 * kGiB, 4 * kGiB);
                rs.small_host = 4000 * kMiB;
                rs.mock_vm_stats = {2 * kGiB, 1 * kGiB, 5 * kGiB, 4 * kGiB + 64 * kMiB, true};
                rs.call_rekeep();
                require(rs.rekeep_backed_off_flag(), "rekeep() must back off under active swap growth");
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.call_pool_reseed();
                require(rs.reseed_skips() == 3, "pool_reseed() must skip under active swap growth");
                require(rs.swap_prev() == 4 * kGiB && rs.swap_low() == 4 * kGiB,
                        "pool_reseed() must leave swap baseline untouched for metal_mind_memory()");

                // wired + compressor > 65% blocks BOTH rekeep() and pool_reseed() even at 0 swap.
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.set_swap_baseline(0, 0);
                rs.small_host = 4000 * kMiB;
                rs.mock_vm_stats = {2500 * kMiB, 8500 * kMiB, 5 * kGiB, 0, true};
                rs.call_rekeep();
                require(rs.rekeep_backed_off_flag(), "rekeep() must back off when wired + comp > 65%");
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.call_pool_reseed();
                require(rs.reseed_skips() == 4, "pool_reseed() must skip when wired + comp > 65%");

                // rekeep() shrinking under low RAM sets backoff flag so subsequent pool_reseed() skips even if
                // avail momentarily bounces above floor right after shrink_host_ram()!
                rs.set_reseed_fixture(/*min_free=*/1280 * kMiB, /*prows=*/4096);
                rs.small_host = std::nullopt;
                rs.host = 854 * kMiB;
                rs.mock_vm_stats = {2 * kGiB, 1 * kGiB, 4 * kGiB, 0, true};
                rs.call_rekeep();
                require(rs.rekeep_backed_off_flag(), "rekeep() must set backoff on low RAM");
                rs.host = 1400 * kMiB; // rebounded right after shrink_host_ram()
                rs.call_pool_reseed();
                require(rs.current_prompt_rows() == 0 && rs.reseed_skips() == 5,
                        "pool_reseed() ran right after rekeep() backed off under host RAM pressure");

                // Bounded fill test: avail - sum(fill_bytes) >= host_min_free_bytes_!
                // 4 slots x 1 MiB each, floor = 1280 MiB, small_host = 1282 MiB -> fill_budget = 2 MiB -> fills <= 2!
                MemoryEngine bf;
                bf.total_ram = total16;
                bf.setup_bounded_reseed_pool(/*min_free=*/1280 * kMiB, /*n_slots=*/4, /*slot_bytes=*/size_t(1) << 20);
                bf.host = 850 * kMiB;
                bf.small_host = 1282 * kMiB;
                bf.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, 5500 * kMiB, true};
                bf.call_pool_reseed();
                require(bf.reseed_skips() == 0, "bounded calm-swap pool_reseed() must not skip");
                require(bf.last_reseed_fills() == 2 && bf.last_reseed_bytes() == (size_t(2) << 20),
                        "pool_reseed() must cap fill bytes so avail - fill_bytes >= host_min_free_bytes_");

                // 9e. 16 GiB Metal --prompt-batch 512 permanent scratch/MMQ/pinned budget audit (Qwen4-35B-A3B):
                //     Metal has vmm_=false (prompt_lends_=false, two_scratch_=false), so rows_=512 adds ~148-151 MiB
                //     permanent scratch over rows_=256 (alloc() precedes fill_expert_cache(), so metal_small_ram_cap
                //     accounts for it automatically). Verify clean & calm-6.4 GiB-swap expert counts stay healthy.
                {
                    const size_t n256 = 256, n512 = 512;
                    // Per-token permanent Qwen4-35B-A3B Metal scratch/MMQ/pinned bytes:
                    // shared_scratch (~109 KiB/tok) + Qwen4::assign_scratch (~218.5 KiB/tok)
                    // + MMQ prompt bufs (~166 KiB/tok worst-case mixed) + state/xq/q8/h_* (~106 KiB/tok) ~= 600 KiB/tok.
                    const size_t bytes_per_tok = size_t(600) << 10;
                    const size_t delta_512 = (n512 - n256) * bytes_per_tok;   // ~150 MiB
                    require(delta_512 <= (size_t(155) << 20), "--prompt-batch 512 delta exceeded 155 MiB");
                    const size_t fixed_non_kv_512 = (size_t(1750) << 20) + delta_512;
                    const size_t non_expert_512 = fixed_non_kv_512 + 3 * (size_t(66) << 20) + 3 * (size_t(33) << 20) +
                                                  30 * (size_t(4) << 20) + (size_t(450) << 20) + (size_t(196) << 20);
                    const size_t avg_exp = size_t(1100) << 10;
                    const size_t clean_vram_exp = (cap16 > non_expert_512 ? cap16 - non_expert_512 : 0) / avg_exp;
                    const size_t calm64_cap = MemoryEngine::eval_small_ram_cap_for(total16, calm_ceil - 1, false);
                    const size_t calm64_vram_exp =
                        (calm64_cap > non_expert_512 ? calm64_cap - non_expert_512 : 0) / avg_exp;
                    require(clean_vram_exp >= 4350,
                            "--prompt-batch 512 on clean 16 GiB Mac must leave >= 4,350 VRAM experts");
                    require(calm64_vram_exp >= 3650,
                            "--prompt-batch 512 under calm 6.4 GiB swap must leave >= 3,650 VRAM experts");
                }
            }
        }
        std::puts("Metal KV growth, rollback, graphs, sequences and memory reserve: OK");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
