#include "engine.hpp"
#include "inkling2.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace g = strata::gpu;
using strata::poly::Layer;
static void ck(g::Error e) { if (e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

// Exercise the real engine allocation, sequence and graph machinery without a model or memory-pressure
// dependency. Only the host-memory reading and architecture-specific operations are replaced.
class MemoryEngine final : public strata::poly::Engine {
public:
    std::optional<uint64_t> host = uint64_t(64) << 30;
    uint64_t total_ram = uint64_t(64) << 30;
    std::optional<size_t> mock_metal_used;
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
    size_t host_reserve() const { return metal_host_reserve(); }
    size_t small_cap() const { return metal_small_ram_cap(); }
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
        cached_ = 0;
        n_used_ = 2;
        buf_rows_ = 32;
        metal_bell_ready_ = true;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(dmalloc(sizeof(strata::poly::MetalBellSlot), "test bell"));
        d_slots_ = static_cast<void**>(dmalloc(2 * sizeof(void*), "test slots"));
    }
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
        for (auto& q : seqs_) { q.heads = {{exec}}; q.passes[{1}] = exec; q.tail = exec; }
    }
    void check_graphs_empty() {
        require(graphs_.empty() && passes_.empty() && !tail_, "engine graph survived relocation");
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
    uint64_t metal_host_total_bytes() const override { return total_ram; }
    size_t metal_current_allocated_bytes() const override {
        return mock_metal_used ? *mock_metal_used : Engine::metal_current_allocated_bytes();
    }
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

            // metal_mind_memory() on 16 GiB Mac: host-reserve shrink, 48%-cap shrink, and capped 2-sample growth
            MemoryEngine p16;
            p16.total_ram = 16 * kGiB;
            p16.policy_fixture();
            p16.mock_metal_used = used_dense + (size_t(1) << 20);
            p16.host = 1536 * kMiB - (uint64_t(512) << 10);
            require(p16.mind() && p16.resizes == 1 && p16.resized_to == (size_t(512) << 10),
                    "16 GiB pressure did not shrink by 1.5 GiB host-reserve deficit");

            // Exceeding 48% cap shrinks cache immediately even when host memory looks plentiful
            const size_t over_cache = size_t(5500) * kMiB;
            p16.set_cache_bytes(over_cache);
            p16.mock_metal_used = used_dense + over_cache;
            p16.host = 6 * kGiB;
            require(p16.mind() && p16.resizes == 2 && p16.resized_to == cap16 - used_dense,
                    "16 GiB metal_mind_memory did not shrink cache to 48% cap");

            // Growing from 1 GiB cache on quiet 16 GiB Mac respects 2-sample hysteresis and stops at 48% cap
            const size_t small_cache = size_t(1) * kGiB;
            p16.set_cache_bytes(small_cache);
            p16.mock_metal_used = used_dense + small_cache;
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 2, "16 GiB cache grew on first high-headroom sample");
            require(p16.mind() && p16.resizes == 3 && p16.resized_to == cap16 - used_dense,
                    "16 GiB cache did not grow cleanly to 48% cap on second sample");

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
        std::puts("Metal KV growth, rollback, graphs, sequences and memory reserve: OK");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
