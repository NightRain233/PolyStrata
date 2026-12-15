#include "strata/poly/kernels.hpp"
#include "../../../src/poly/qwen4_kernels.hpp"
#include "launch.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace strata::poly {
namespace {
const std::string& recurrent_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_RECURRENT_SOURCE);
    return src;
}
std::atomic<int> g_gdn_mpp_mode{-1}; // -1 = read env, 0 = off, 1 = on
std::atomic<bool> g_gdn_mpp_force{false};
std::atomic<int> g_gdn_mpp_strip_override{0};  // 0 = env/auto, >0 = forced strip rows (clamped to [64, 2048])
std::atomic<int> g_gdn_mpp_fuse_norm_mode{-1}; // -1 = env (default ON when MPP=1), 0 = off, 1 = on

bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    std::string s;
    for (const char* p = v; *p; ++p) s.push_back(char(std::tolower(static_cast<unsigned char>(*p))));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

bool is_apple10_device() {
    return metal_detail::hw_topo().is_apple10;
}

int parse_gdn_chunk_env_tristate(const char* raw);

bool gdn_mpp_enabled() {
    const int mode = g_gdn_mpp_mode.load(std::memory_order_acquire);
    bool want = false;
    bool force = false;
    if (mode >= 0) {
        want = (mode != 0);
        force = g_gdn_mpp_force.load(std::memory_order_acquire);
    } else {
        static const int env_on = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_MPP");
        static const bool env_force = env_truthy("STRATA_METAL_GDN_MPP_FORCE");
        if (env_on >= 0) {
            want = (env_on != 0);
        } else {
            int chunk_env = -1;
            try {
                chunk_env = parse_gdn_chunk_env_tristate(std::getenv("STRATA_METAL_GDN_CHUNK"));
            } catch (...) {
                chunk_env = -1;
            }
            if (chunk_env == 1) return false;
            want = metal_detail::metal_autotune_enabled() && is_apple10_device();
        }
        force = env_force;
    }
    return want && (is_apple10_device() || force);
}

constexpr int kGdnMppGC = 64;

int clamp_gdn_mpp_strip(int v) {
    const int c = std::clamp(v, kGdnMppGC, 2048);
    return (c / kGdnMppGC) * kGdnMppGC;
}

int gdn_mpp_max_strip_rows() {
    const int ov = g_gdn_mpp_strip_override.load(std::memory_order_acquire);
    if (ov > 0) return clamp_gdn_mpp_strip(ov);
    static const int resolved = [] {
        if (const char* v = std::getenv("STRATA_METAL_GDN_MPP_STRIP"); v && *v) {
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end != v) return clamp_gdn_mpp_strip(int(std::clamp<long>(parsed, 64L, 2048L)));
        }
        gpu::DeviceProp prop{};
        const bool ok = (gpu::get_device_properties(&prop, 0) == gpu::kSuccess);
        // recommendedMaxWorkingSetSize >= 32 GiB covers 48-256 GB Macs (~36 MiB scratch at strip=1024);
        // <=24 GB (and 32 GB) Macs stay at strip=512 (~18 MiB scratch ceiling).
        return (ok && prop.totalGlobalMem >= (size_t(32ULL) << 30)) ? 1024 : 512;
    }();
    return resolved;
}

bool gdn_mpp_fuse_norm_enabled() {
    const int mode = g_gdn_mpp_fuse_norm_mode.load(std::memory_order_acquire);
    if (mode >= 0) return mode != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_METAL_GDN_MPP_FUSE_NORM");
        if (!v || !*v) return true; // default ON when STRATA_METAL_GDN_MPP=1
        return env_truthy("STRATA_METAL_GDN_MPP_FUSE_NORM");
    }();
    return env_on;
}

struct GdnMppArgs {
    const void* p[14];
    int heads, keys, strip_rows, row_off;
    int nc, flags;
    float eps;
    int pad2;
};
static_assert(sizeof(GdnMppArgs) == 144);

struct GdnMppScratchLayout {
    size_t off_qh, off_kh, off_kk, off_qk, off_uh, off_wh, off_mh, off_lgo, off_uscale;
    size_t total;
};

GdnMppScratchLayout gdn_mpp_layout(int heads, int keys, int max_nc) {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~size_t(255ULL); };
    const size_t kc = size_t(keys) * size_t(max_nc);
    const size_t hc = size_t(heads) * size_t(max_nc);
    GdnMppScratchLayout l{};
    size_t cur = 0;
    l.off_qh = cur; cur = align256(cur + kc * 64ULL * 128ULL * 2ULL);
    l.off_kh = cur; cur = align256(cur + kc * 64ULL * 128ULL * 2ULL);
    l.off_kk = cur; cur = align256(cur + kc * 64ULL * 64ULL * 4ULL);
    l.off_qk = cur; cur = align256(cur + kc * 64ULL * 64ULL * 4ULL);
    l.off_uh = cur; cur = align256(cur + hc * 64ULL * 128ULL * 2ULL);
    l.off_wh = cur; cur = align256(cur + hc * 64ULL * 128ULL * 2ULL);
    l.off_mh = cur; cur = align256(cur + hc * 64ULL * 64ULL * 2ULL);
    l.off_lgo = cur; cur = align256(cur + hc * 64ULL * 8ULL);
    l.off_uscale = cur; cur = align256(cur + hc * 8ULL);
    l.total = cur;
    return l;
}

struct GdnMppPipelines {
    std::once_flag once;
    std::string source;
    bool ready = false;
};

GdnMppPipelines& gdn_mpp_pipelines() {
    static GdnMppPipelines p;
    return p;
}

// Per-stream monotonic process-lifetime scratch buffers (never freed mid-graph so captured graphs keep valid pointers).
struct GdnMppScratch {
    struct StreamScratch {
        void* base = nullptr;
        size_t cap = 0;
        std::vector<void*> retired;
    };
    std::mutex mu;
    std::unordered_map<void*, StreamScratch> by_stream;

    void* acquire(void* stream, size_t need) {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~size_t(255ULL); };
        const size_t aligned = align256(need);
        std::lock_guard<std::mutex> lk(mu);
        StreamScratch& ss = by_stream[stream];
        if (aligned <= ss.cap && ss.base) return ss.base;
        const size_t grow = (ss.cap == 0)
            ? aligned
            : std::max(aligned, std::max(ss.cap * size_t(2), size_t(1) << 20));
        void* nb = nullptr;
        if (gpu::malloc_device_raw(&nb, grow) != gpu::kSuccess || !nb) {
            (void)gpu::get_last_error();
            nb = nullptr;
            if (grow == aligned || gpu::malloc_device_raw(&nb, aligned) != gpu::kSuccess || !nb) {
                (void)gpu::get_last_error();
                return nullptr;
            }
            if (ss.base) ss.retired.push_back(ss.base);
            ss.base = nb;
            ss.cap = aligned;
            return ss.base;
        }
        if (ss.base) ss.retired.push_back(ss.base);
        ss.base = nb;
        ss.cap = grow;
        return ss.base;
    }
};

GdnMppScratch& gdn_mpp_scratch() {
    static GdnMppScratch s;
    return s;
}

bool try_gdn_mpp_scan(const float* qkv, const float* alpha, const float* beta, float* state, float* out,
                      int heads, int keys, int rows, float eps, bool fuse_norm, void* s) {
    auto& mp = gdn_mpp_pipelines();
    std::call_once(mp.once, [&] {
        try {
            mp.source = metal_detail::read_source(STRATA_POLY_RECURRENT_MPP_SOURCE);
            std::string err;
            auto* p1 = gpu::metal::pipeline("poly_recurrent_mpp", mp.source.c_str(), "poly_gdn_cprep_qk_64", err);
            auto* p2 = p1 ? gpu::metal::pipeline("poly_recurrent_mpp", mp.source.c_str(), "poly_gdn_cprep_wu_64", err) : nullptr;
            auto* p3 = p2 ? gpu::metal::pipeline("poly_recurrent_mpp", mp.source.c_str(), "poly_gdn_cstate_mpp_64", err) : nullptr;
            if (!p1 || !p2 || !p3) {
                std::fprintf(stderr, "strata metal: GDN MPP unavailable, falling back to scan: %s\n", err.c_str());
                return;
            }
            if (gpu::metal::max_threads(p1) < 128 || gpu::metal::max_threads(p2) < 128 ||
                gpu::metal::max_threads(p3) < 128) {
                std::fprintf(stderr, "strata metal: GDN MPP pipeline max_threads < 128, falling back to scan\n");
                return;
            }
            mp.ready = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata metal: GDN MPP init failed, falling back to scan: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "strata metal: GDN MPP init failed, falling back to scan\n");
        }
    });
    if (!mp.ready) return false;

    const int max_strip = gdn_mpp_max_strip_rows();
    const int max_nc_alloc = max_strip / kGdnMppGC;
    const GdnMppScratchLayout lay = gdn_mpp_layout(heads, keys, max_nc_alloc);
    void* scr = gdn_mpp_scratch().acquire(s, lay.total);
    if (!scr) return false;

    const uint8_t* sb = static_cast<const uint8_t*>(scr);
    const void* p_qh = sb + lay.off_qh;
    const void* p_kh = sb + lay.off_kh;
    const void* p_kk = sb + lay.off_kk;
    const void* p_qk = sb + lay.off_qk;
    const void* p_uh = sb + lay.off_uh;
    const void* p_wh = sb + lay.off_wh;
    const void* p_mh = sb + lay.off_mh;
    const void* p_lgo = sb + lay.off_lgo;
    const void* p_uscale = sb + lay.off_uscale;

    const size_t row_n = size_t(2 * keys + heads) * 128ULL;
    const size_t state_b = 4ULL * size_t(heads) * 128ULL * 128ULL;
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);

    for (int row_off = 0; row_off < rows; row_off += max_strip) {
        const int strip_rows = std::min(max_strip, rows - row_off);
        const int nc = (strip_rows + kGdnMppGC - 1) / kGdnMppGC;

        GdnMppArgs ma{
            {qkv, alpha, beta, state, out, p_qh, p_kh, p_kk, p_qk, p_uh, p_wh, p_mh, p_lgo, p_uscale},
            heads, keys, strip_rows, row_off, nc, fuse_norm ? 1 : 0, eps, 0};

        const void* qkv_strip = qkv + size_t(row_off) * row_n;
        const void* alpha_strip = alpha + size_t(row_off) * size_t(heads);
        const void* beta_strip = beta + size_t(row_off) * size_t(heads);
        const void* out_strip = out + size_t(row_off) * size_t(heads) * 128ULL;

        const size_t qkv_strip_b = 4ULL * size_t(strip_rows) * row_n;
        const size_t gate_strip_b = 4ULL * size_t(strip_rows) * size_t(heads);
        const size_t out_strip_b = 4ULL * size_t(strip_rows) * size_t(heads) * 128ULL;
        const size_t qh_b = 2ULL * size_t(keys) * size_t(nc) * 64ULL * 128ULL;
        const size_t kh_b = qh_b;
        const size_t kk_b = 4ULL * size_t(keys) * size_t(nc) * 64ULL * 64ULL;
        const size_t qk_b = kk_b;
        const size_t uh_b = 2ULL * size_t(heads) * size_t(nc) * 64ULL * 128ULL;
        const size_t wh_b = uh_b;
        const size_t mh_b = 2ULL * size_t(heads) * size_t(nc) * 64ULL * 64ULL;
        const size_t lgo_b = 8ULL * size_t(heads) * size_t(nc) * 64ULL;
        const size_t uscale_b = 8ULL * size_t(heads) * size_t(nc);

        if (prof) {
            const uint64_t bytes = 4ULL * uint64_t(strip_rows) * uint64_t(2 * keys) * 128ULL + qh_b + kh_b + kk_b + qk_b;
            const uint64_t norm_fl = fuse_norm ? (4ULL * uint64_t(strip_rows) * uint64_t(2 * keys) * 128ULL) : 0ULL;
            const uint64_t flops = 4ULL * uint64_t(keys) * uint64_t(nc) * 64ULL * 64ULL * 128ULL + norm_fl;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
        }
        {
            const void* r[5] = {qkv_strip, p_qh, p_kh, p_kk, p_qk};
            const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[5] = {qkv_strip_b, qh_b, kh_b, kk_b, qk_b};
            metal_detail::dispatch("poly_recurrent_mpp", mp.source, "poly_gdn_cprep_qk_64", ma, s,
                                   {uint32_t(keys), uint32_t(nc), 1}, 128, {r, 5, true, nullptr, m, sz});
        }

        if (prof) {
            const uint64_t bytes = 4ULL * uint64_t(strip_rows) * uint64_t(heads) * 128ULL + 2ULL * gate_strip_b +
                                   kh_b + kk_b + qk_b + uh_b + wh_b + mh_b + lgo_b + uscale_b;
            const uint64_t flops = uint64_t(heads) * uint64_t(nc) * (170000ULL + 4ULL * 64ULL * 128ULL * 64ULL);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
        }
        {
            const void* r[11] = {qkv_strip, alpha_strip, beta_strip, p_kh, p_kk, p_qk, p_uh, p_wh, p_mh, p_lgo, p_uscale};
            const gpu::metal::Access m[11] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                              gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[11] = {qkv_strip_b, gate_strip_b, gate_strip_b, kh_b, kk_b, qk_b,
                                   uh_b, wh_b, mh_b, lgo_b, uscale_b};
            metal_detail::dispatch("poly_recurrent_mpp", mp.source, "poly_gdn_cprep_wu_64", ma, s,
                                   {uint32_t(heads), uint32_t(nc), 1}, 128, {r, 11, true, nullptr, m, sz});
        }

        if (prof) {
            const uint64_t bytes = 2ULL * state_b + out_strip_b + qh_b + kh_b + uh_b + wh_b + mh_b + lgo_b + uscale_b;
            const uint64_t flops = uint64_t(heads) * uint64_t(nc) * (2ULL * 64ULL * 128ULL * (128ULL + 128ULL + 64ULL + 128ULL));
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
        }
        {
            const void* r[9] = {state, out_strip, p_qh, p_kh, p_uh, p_wh, p_mh, p_lgo, p_uscale};
            const gpu::metal::Access m[9] = {gpu::metal::Access::RW, gpu::metal::Access::W,
                                             gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R};
            const size_t sz[9] = {state_b, out_strip_b, qh_b, kh_b, uh_b, wh_b, mh_b, lgo_b, uscale_b};
            metal_detail::dispatch("poly_recurrent_mpp", mp.source, "poly_gdn_cstate_mpp_64", ma, s,
                                   {uint32_t(heads * 4), 1, 1}, 128, {r, 9, true, nullptr, m, sz});
        }
    }
    return true;
}
int parse_gdn_chunk_env_tristate(const char* raw) {
    if (!raw || !*raw) return -1;
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "1" || s == "true" || s == "on" || s == "yes") return 1;
    if (s == "0" || s == "false" || s == "off" || s == "no") return 0;
    throw std::runtime_error(std::string("invalid STRATA_METAL_GDN_CHUNK (expected 0/1/false/true/off/on): ") + raw);
}
bool parse_gdn_chunk_bool(const char* raw) {
    const int v = parse_gdn_chunk_env_tristate(raw);
    if (v >= 0) return v != 0;
    return metal_detail::metal_autotune_enabled() && !is_apple10_device();
}
int parse_gdn_chunk_jt_override(const char* raw) {
    if (!raw || !*raw) return 0;
    const std::string_view sv(raw);
    if (sv == "16") return 16;
    if (sv == "32") return 32;
    throw std::runtime_error(std::string("invalid STRATA_METAL_GDN_CHUNK_JT (expected 16 or 32): ") + raw);
}
int parse_gdn_chunk_jt(const char* raw) {
    const int ov = parse_gdn_chunk_jt_override(raw);
    return ov > 0 ? ov : metal_detail::topo_gdn_chunk_jt(metal_detail::hw_topo().gpu_cores);
}
bool gdn_chunk_enabled() {
    static const int env = parse_gdn_chunk_env_tristate(std::getenv("STRATA_METAL_GDN_CHUNK"));
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && !is_apple10_device();
}
int gdn_chunk_jt() {
    static const int env_jt = parse_gdn_chunk_jt_override(std::getenv("STRATA_METAL_GDN_CHUNK_JT"));
    return env_jt > 0 ? env_jt : metal_detail::topo_gdn_chunk_jt(metal_detail::hw_topo().gpu_cores);
}
int gdn_chunk_super_rows() {
    static const int cap = [] {
        gpu::DeviceProp prop{};
        if (gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
            prop.totalGlobalMem > (size_t(32) << 30)) {
            return 1024;
        }
        return 512;
    }();
    return cap;
}
struct GdnChunkScratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~GdnChunkScratch() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    // A grown scratch's old buffer is freed before the caller encodes anything with the new one.  free_device()
    // first flushes every stream's pending command buffer and waits for all submitted work (synchronize_all), so
    // nothing in flight still reads it; and an allocation a recorded graph's dispatch names stays held by that graph
    // (the runtime disposes it only when the graph lets go).  While `stream` is capturing, the old buffers stay in
    // `retired` and are freed at the next call outside a capture.  Growth happens a few times a process.
    void* ensure(size_t need, void* stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
        }
        if (!retired.empty() && !gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            for (void* p : retired) gpu::free_device(p);
            retired.clear();
        }
        return buf;
    }
};
GdnChunkScratch& gdn_chunk_scratch() {
    static GdnChunkScratch s;
    return s;
}
struct GdnChunkArgs {
    const void* p[9]{};
    int heads = 0, keys = 0, rows = 0, pad = 0;
};
static_assert(sizeof(GdnChunkArgs) == 88);
bool try_gdn_chunk(const std::string& source, float* qkv, float* alpha, float* beta, float* state, float* out,
                   int dim, int heads, int keys, int rows, void* s, void* snap, unsigned snaps) {
    // Opt-in WY/UT chunked GDN (FP32 simdgroup_float8x8, works on Apple9 and Apple10).
    if (!gdn_chunk_enabled() || !gpu::metal::optimize() || dim != 128 || rows < 32 || (snap && snaps)) return false;
    const int super_rows = gdn_chunk_super_rows();
    const int max_chunk = std::min(rows, super_rows);
    const size_t max_nc = size_t((max_chunk + 31) / 32);
    const size_t uw_bytes = 4ULL * size_t(heads) * max_nc * 32ULL * 128ULL;
    const size_t lgo_bytes = ((4ULL * size_t(heads) * max_nc * 32ULL) + 255ULL) & ~255ULL;
    const size_t mo_bytes = 4ULL * size_t(heads) * max_nc * 32ULL * 32ULL;
    const size_t total_bytes = uw_bytes * 2ULL + lgo_bytes + mo_bytes;
    uint8_t* base = static_cast<uint8_t*>(gdn_chunk_scratch().ensure(total_bytes, s));
    if (!base) return false;
    float* u_buf = reinterpret_cast<float*>(base);
    float* w_buf = reinterpret_cast<float*>(base + uw_bytes);
    float* lgo_buf = reinterpret_cast<float*>(base + 2ULL * uw_bytes);
    float* mo_buf = reinterpret_cast<float*>(base + 2ULL * uw_bytes + lgo_bytes);

    const size_t row_n = size_t(2 * keys + heads) * 128ULL;
    const size_t inner = size_t(heads) * 128ULL;
    const size_t state_b = 4ULL * size_t(heads) * 128ULL * 128ULL;
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    const int jt = gdn_chunk_jt();
    const char* cstate_k = (jt == 16) ? "poly_gdn_cstate_16" : "poly_gdn_cstate_32";
    const uint32_t ntg_h = uint32_t(128 / jt);

    for (int r0 = 0; r0 < rows; r0 += super_rows) {
        const int chunk = std::min(super_rows, rows - r0);
        const uint32_t nc = uint32_t((chunk + 31) / 32);
        const size_t qkv_b = 4ULL * size_t(chunk) * row_n;
        const size_t gate_b = 4ULL * size_t(chunk) * size_t(heads);
        const size_t out_b = 4ULL * size_t(chunk) * inner;
        const size_t cur_uw_b = 4ULL * size_t(heads) * size_t(nc) * 32ULL * 128ULL;
        const size_t cur_lgo_b = 4ULL * size_t(heads) * size_t(nc) * 32ULL;
        const size_t cur_mo_b = 4ULL * size_t(heads) * size_t(nc) * 32ULL * 32ULL;

        GdnChunkArgs ca{};
        ca.p[0] = qkv + size_t(r0) * row_n;
        ca.p[1] = alpha + size_t(r0) * size_t(heads);
        ca.p[2] = beta + size_t(r0) * size_t(heads);
        ca.p[3] = state;
        ca.p[4] = out + size_t(r0) * inner;
        ca.p[5] = u_buf;
        ca.p[6] = w_buf;
        ca.p[7] = lgo_buf;
        ca.p[8] = mo_buf;
        ca.heads = heads;
        ca.keys = keys;
        ca.rows = chunk;

        if (prof) {
            const uint64_t b = qkv_b + 2ULL * gate_b + 2ULL * cur_uw_b + cur_lgo_b + cur_mo_b;
            const uint64_t fl = uint64_t(heads) * uint64_t(nc) * (2ULL * 32ULL * 32ULL * 128ULL + 32ULL * 32ULL * 256ULL);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, b, fl});
        }
        {
            const void* rp[7] = {ca.p[0], ca.p[1], ca.p[2], ca.p[5], ca.p[6], ca.p[7], ca.p[8]};
            const gpu::metal::Access mp[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
            };
            const size_t sp[7] = {qkv_b, gate_b, gate_b, cur_uw_b, cur_uw_b, cur_lgo_b, cur_mo_b};
            metal_detail::dispatch("poly_recurrent", source, "poly_gdn_cprep", ca, s,
                                   {uint32_t(heads), nc, 1}, 128u, {rp, 7, true, nullptr, mp, sp});
        }

        if (prof) {
            const uint64_t b = qkv_b + 2ULL * state_b + out_b + 2ULL * cur_uw_b + cur_lgo_b + cur_mo_b;
            const uint64_t fl = 6ULL * uint64_t(chunk) * uint64_t(heads) * 128ULL * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, b, fl});
        }
        {
            const void* rs[7] = {ca.p[0], ca.p[3], ca.p[4], ca.p[5], ca.p[6], ca.p[7], ca.p[8]};
            const gpu::metal::Access ms[7] = {
                gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
            };
            const size_t ss[7] = {qkv_b, state_b, out_b, cur_uw_b, cur_uw_b, cur_lgo_b, cur_mo_b};
            metal_detail::dispatch("poly_recurrent", source, cstate_k, ca, s,
                                   {uint32_t(heads) * ntg_h, 1, 1}, 128u, {rs, 7, true, nullptr, ms, ss});
        }
    }
    return true;
}

struct GdnGatesStridedArgs {
    const void* ba_raw;
    const void* dt;
    const void* a;
    void* alpha_out;
    void* beta_out;
    int ba_stride, heads, rows, pad;
};
static_assert(sizeof(GdnGatesStridedArgs) == 56);

struct GdnOutStridedArgs {
    const void* z;
    const void* norm;
    void* out_f32;
    void* out_f16;
    int z_stride, dim, heads, rows;
    float eps;
    int write_f32;
};
static_assert(sizeof(GdnOutStridedArgs) == 56);

void gdn_step_impl(float* qkv,float* alpha,float* beta,const float* beta_alpha_raw,int ba_stride,
                   const float* dt,const float* a,float* state,const float* z,int z_stride,
                   const float* norm,float* out,void* out_f16,int dim,int heads,int keys,int rows,float eps,void* s,
                   void* snap,size_t stride,unsigned snaps,bool sigmoid_gate,int snap_fmt,uint32_t* snap_ovf) {
    if(dim<=0 || dim>256 || dim%32 || heads<=0 || keys<=0 || heads%keys) throw std::invalid_argument("Metal GDN shape");
    if(rows<=0) return;
    if(beta_alpha_raw && ba_stride < 2 * heads) throw std::invalid_argument("Metal GDN ba_stride < 2 * heads");
    if(z_stride > 0 && z_stride < heads * dim) throw std::invalid_argument("Metal GDN z_stride < heads * dim");
    if((z_stride > 0 || out_f16 != nullptr) && !sigmoid_gate)
        throw std::invalid_argument("Metal strided/f16 gdn_out requires sigmoid_gate");
    void* ovf = (snap && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    struct Args { const void* p[11]; uint64_t stride; int dim,heads,keys,rows; float eps; unsigned snaps; int snap_fmt, pad; }
        args{{qkv,alpha,beta,dt,a,state,z,norm,out,snap,ovf},stride,dim,heads,keys,rows,eps,snaps,snap_fmt,0};
    static_assert(sizeof(Args)==128);
    const auto& source = recurrent_source();
    static const int env_gdn_tb = [] {
        if (const char* e = std::getenv("STRATA_METAL_POLY_GDN_TB"); e && *e) {
            const int tb = std::atoi(e);
            if (tb == 4 || tb == 8 || tb == 16) return tb;
        }
        return 0;
    }();
    const int scan_tb = env_gdn_tb > 0
        ? env_gdn_tb
        : metal_detail::topo_gdn_scan_tb(metal_detail::hw_topo().gpu_cores, heads, dim);
    const char* scan_128 = scan_tb == 8 ? "poly_gdn_scan_128_tb8"
                         : (scan_tb == 4 ? "poly_gdn_scan_128_tb4" : "poly_gdn_scan_128");
    const size_t qkv_b=4ULL*size_t(rows)*size_t(2*keys+heads)*size_t(dim);
    const size_t gate_b=4ULL*size_t(rows)*size_t(heads);
    const size_t head_b=4ULL*size_t(heads);
    const size_t state_b=4ULL*size_t(heads)*size_t(dim)*size_t(dim);
    const size_t out_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t norm_b=4ULL*size_t(dim);
    auto run=[&](const char* kernel,uint32_t groups,uint32_t threads,const gpu::metal::Resources& res) {
        metal_detail::dispatch("poly_recurrent",source,kernel,args,s,{groups,1,1},threads,res);
    };
    const bool prof=__builtin_expect(gpu::metal::prof_level()>0,0);
    // a prompt batch: opt-in Apple10 Metal 4 tensor-core chunked prefill (GC=64) when STRATA_METAL_GDN_MPP=1
    // (dim==128, rows>=128, no snapshots), else WY/UT chunked GDN when STRATA_METAL_GDN_CHUNK=1 (dim==128, rows>=32,
    // no snapshots); otherwise a lane to each state column and SIMD groups to its rows (poly_gdn_scan), or a SIMD group per column
    const bool use_mpp = (gpu::metal::optimize() && dim == 128 && rows >= 128 && (!snap || snaps == 0) &&
                          heads > 0 && keys > 0 && (heads % keys) == 0 && gdn_mpp_enabled());
    const bool fuse_norm = use_mpp && gdn_mpp_fuse_norm_enabled();
    auto run_norm = [&]() {
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,4ULL*uint64_t(rows)*keys*dim*3ULL,4ULL*uint64_t(rows)*keys*dim});
        const void* r[1]={qkv};
        const gpu::metal::Access m[1]={gpu::metal::Access::RW};
        const size_t sz[1]={qkv_b};
        run("poly_gdn_norm",uint32_t(rows*keys),32,{r,1,true,nullptr,m,sz});
    };
    if(!fuse_norm) {
        run_norm();
    }
    if(beta_alpha_raw) {
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads+8ULL*uint64_t(heads),8ULL*uint64_t(rows)*heads});
        const GdnGatesStridedArgs ga{beta_alpha_raw,dt,a,alpha,beta,ba_stride,heads,rows,0};
        const size_t ba_b = (rows > 1)
            ? 4ULL * (size_t(rows - 1) * size_t(ba_stride) + size_t(2 * heads))
            : 4ULL * size_t(2 * heads);
        const void* r[5]={beta_alpha_raw,dt,a,alpha,beta};
        const gpu::metal::Access m[5]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                       gpu::metal::Access::W,gpu::metal::Access::W};
        const size_t sz[5]={ba_b,head_b,head_b,gate_b,gate_b};
        const uint32_t total = uint32_t(rows) * uint32_t(heads);
        const uint32_t threads = (total >= 128u) ? 128u : 32u;
        metal_detail::dispatch("poly_recurrent",source,"poly_gdn_gates_strided",ga,s,
                               {(total + threads - 1u) / threads, 1, 1}, threads,
                               {r,5,true,nullptr,m,sz});
    } else {
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads,8ULL*uint64_t(rows)*heads});
        const void* r[4]={alpha,beta,dt,a};
        const gpu::metal::Access m[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sz[4]={gate_b,gate_b,head_b,head_b};
        run("poly_gdn_gates",(rows*heads+31)/32,32,{r,4,true,nullptr,m,sz});
    }
    const bool mpp_ran = use_mpp && try_gdn_mpp_scan(qkv, alpha, beta, state, out, heads, keys, rows, eps, fuse_norm, s);
    if (!mpp_ran) {
        if (fuse_norm) {
            // MPP failed (e.g. scratch OOM or pipeline unavailable): normalize Q/K before chunk/scan fallback.
            run_norm();
        }
        if (!try_gdn_chunk(source, qkv, alpha, beta, state, out, dim, heads, keys, rows, s, snap, snaps)) {
            if(prof) {
                const uint64_t b=4ULL*(uint64_t(heads)*dim*dim*2ULL+uint64_t(rows)*(2ULL*keys*dim+2ULL*heads*dim));
                const uint64_t fl=6ULL*uint64_t(rows)*heads*dim*dim;
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,fl});
            }
            const void* r[7]={qkv,alpha,beta,state,out,snap,ovf};
            const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                           gpu::metal::Access::RW,gpu::metal::Access::W,gpu::metal::Access::W,
                                           gpu::metal::Access::RW};
            const size_t sz[7]={qkv_b,gate_b,gate_b,state_b,out_b,0,ovf?4ULL:0ULL};
            const gpu::metal::Resources scan_res{r,ovf?7u:(snap?6u:5u),true,nullptr,m,sz};
            if(rows>=8 && dim==128) run(scan_128,heads*dim/32,128,scan_res);
            else if(rows>=8 && dim==64) run("poly_gdn_scan_64",heads*dim/32,64,scan_res);
            else run("poly_gdn_state",heads*dim,32,scan_res);
        }
    }
    if(z_stride > 0 || out_f16 != nullptr) {
        const int eff_z_stride = (z_stride > 0) ? z_stride : (heads * dim);
        const int write_f32 = (out_f16 == nullptr) ? 1 : 0;
        const GdnOutStridedArgs oa{z,norm,out,out_f16,eff_z_stride,dim,heads,rows,eps,write_f32};
        const size_t z_b = (rows > 1)
            ? 4ULL * (size_t(rows - 1) * size_t(eff_z_stride) + size_t(heads) * size_t(dim))
            : 4ULL * size_t(heads) * size_t(dim);
        const size_t out_f16_b = out_f16 ? (2ULL * size_t(rows) * size_t(heads) * size_t(dim)) : 0ULL;
        if(prof) {
            const uint64_t b = (write_f32 ? 12ULL : 10ULL) * uint64_t(rows) * uint64_t(heads) * uint64_t(dim) + norm_b;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, b, 4ULL * uint64_t(rows) * uint64_t(heads) * uint64_t(dim)});
        }
        const bool vec4_ok = ((dim & 3) == 0) && ((eff_z_stride & 3) == 0) &&
                             ((reinterpret_cast<uintptr_t>(z) |
                               reinterpret_cast<uintptr_t>(norm) |
                               reinterpret_cast<uintptr_t>(out)) & 15u) == 0 &&
                             (!out_f16 || (reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0);
        const char* kname = vec4_ok ? "poly_gdn_out_sigmoid_strided_vec4" : "poly_gdn_out_sigmoid_strided";
        const int total_heads = rows * heads;
        const uint32_t sgs = uint32_t(std::min<int>(4, total_heads));
        const uint32_t threads = sgs * 32u;
        const uint32_t groups = uint32_t((total_heads + int(sgs) - 1) / int(sgs));
        if(out_f16) {
            const void* r[4]={z,norm,out,out_f16};
            const gpu::metal::Access m[4]={gpu::metal::Access::R,gpu::metal::Access::R,
                                           gpu::metal::Access::R,gpu::metal::Access::W};
            const size_t sz[4]={z_b,norm_b,out_b,out_f16_b};
            metal_detail::dispatch("poly_recurrent",source,kname,oa,s,{groups,1,1},threads,{r,4,true,nullptr,m,sz});
        } else {
            const void* r[3]={z,norm,out};
            const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
            const size_t sz[3]={z_b,norm_b,out_b};
            metal_detail::dispatch("poly_recurrent",source,kname,oa,s,{groups,1,1},threads,{r,3,true,nullptr,m,sz});
        }
    } else {
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,12ULL*uint64_t(rows)*heads*dim,4ULL*uint64_t(rows)*heads*dim});
        const void* r[3]={z,norm,out};
        const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
        const size_t sz[3]={out_b,norm_b,out_b};
        run(sigmoid_gate?"poly_gdn_out_sigmoid":"poly_gdn_out",rows*heads,32,{r,3,true,nullptr,m,sz});
    }
}
}
namespace metal_detail {
void set_gdn_mpp_mode(int mode, bool force) {
    g_gdn_mpp_force.store(force, std::memory_order_release);
    g_gdn_mpp_mode.store(mode, std::memory_order_release);
}
void set_gdn_mpp_strip(int strip_rows) {
    g_gdn_mpp_strip_override.store(strip_rows, std::memory_order_release);
}
void set_gdn_mpp_fuse_norm(int mode) {
    g_gdn_mpp_fuse_norm_mode.store(mode, std::memory_order_release);
}
int get_gdn_mpp_strip() {
    return gdn_mpp_max_strip_rows();
}
bool get_gdn_mpp_fuse_norm() {
    return gdn_mpp_fuse_norm_enabled();
}
void warm_gdn_chunk_pipelines() {
    if (!gdn_chunk_enabled()) return;
    const auto& src = recurrent_source();
    std::string err;
    gpu::metal::pipeline("poly_recurrent", src.c_str(), "poly_gdn_cprep", err);
    gpu::metal::pipeline("poly_recurrent", src.c_str(),
                         gdn_chunk_jt() == 16 ? "poly_gdn_cstate_16" : "poly_gdn_cstate_32", err);
}
}
void gdn_chunk_validate_env() {
    (void) parse_gdn_chunk_bool(std::getenv("STRATA_METAL_GDN_CHUNK"));
    (void) parse_gdn_chunk_jt(std::getenv("STRATA_METAL_GDN_CHUNK_JT"));
}
void gdn_step(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
              const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
              void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,nullptr,0,dt,a,state,z,0,norm,out,nullptr,dim,heads,keys,rows,eps,s,snap,stride,snaps,false,snap_fmt,snap_ovf);
}
void gdn_step_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                      const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                      void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,nullptr,0,dt,a,state,z,0,norm,out,nullptr,dim,heads,keys,rows,eps,s,snap,stride,snaps,true,snap_fmt,snap_ovf);
}
void q4_gdn_step_sigmoid_strided(float* qkv, float* alpha, float* beta,
                                 const float* beta_alpha_raw, int ba_stride,
                                 const float* dt, const float* a, float* state,
                                 const float* z, int z_stride,
                                 const float* norm, float* out_f32, void* out_f16,
                                 int dim, int heads, int keys, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (z_stride < heads * dim) throw std::invalid_argument("q4_gdn_step_sigmoid_strided: z_stride < heads * dim");
    gdn_step_impl(qkv, alpha, beta, beta_alpha_raw, ba_stride, dt, a, state, z, z_stride,
                  norm, out_f32, out_f16, dim, heads, keys, rows, eps, stream,
                  nullptr, 0, 0, true, 0, nullptr);
}
void gdn_step_seqs_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,const SeqStates& seqs,
                           const float* z,const float* norm,float* out,int dim,int heads,int keys,int rows,
                           float eps,void* s) {
    if(seqs.n<1 || seqs.n>SeqStates::kMax) throw std::invalid_argument("gdn_step_seqs_sigmoid: 1 to 32 sequences");
    if(rows<=0) return;
    const size_t row_n=size_t(2*keys+heads)*size_t(dim),inner=size_t(heads)*size_t(dim);
    for(int k=0;k<seqs.n;++k) {
        const size_t f=size_t(seqs.first[k]);
        gdn_step_impl(qkv+f*row_n,alpha+f*size_t(heads),beta+f*size_t(heads),nullptr,0,dt,a,seqs.state[k],z+f*inner,0,norm,
                      out+f*inner,nullptr,dim,heads,keys,seqs.rows[k],eps,s,seqs.snap[k],0,seqs.snap[k]?1u:0u,true,
                      seqs.snap_fmt,seqs.snap_ovf);
    }
}
}
