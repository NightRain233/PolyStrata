// metal/src/poly/moe_mpp.cpp - Apple10 Metal 4 MPP COOP_K4 runtime probe, zero-sync GPU-planned MoE,
// and direct-dequant dense/verify GEMM launchers for strata-poly.
#include "moe_mpp.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"
#include "launch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace strata::poly::metal_detail {
namespace {

std::atomic<int> g_override_moe_mpp{-1};
std::atomic<int> g_override_qsa_mpp{-1};
std::atomic<int> g_override_mpp_verify{-1};
std::atomic<int> g_override_moe_min{-1};

bool env_flag_default0(const char* name) {
    const char* v = std::getenv(name);
    return v && std::string_view(v) == "1";
}

int moe_verify_min_rows() {
    const int ov = g_override_moe_min.load(std::memory_order_relaxed);
    if (ov > 0) return std::clamp(ov, 4, 64);
    static const int val = [] {
        const char* v = std::getenv("STRATA_METAL_MPP_MOE_MIN");
        if (v && *v) {
            const int parsed = std::atoi(v);
            if (parsed >= 4 && parsed <= 64) return parsed;
        }
        return 16;
    }();
    return val;
}

const char* mpp_type_name(int t) noexcept {
    switch (t) {
    case 2:  return "q4_0";
    case 6:  return "q5_0";
    case 7:  return "q5_1";
    case 8:  return "q8_0";
    case 10: return "q2_K";
    case 11: return "q3_K";
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 16: return "iq2_xxs";
    case 17: return "iq2_xs";
    case 18: return "iq3_xxs";
    case 20: return "iq4_nl";
    case 21: return "iq3_s";
    case 22: return "iq2_s";
    case 23: return "iq4_xs";
    case 40: return "nvfp4";
    default: return nullptr;
    }
}

const std::string& moe_mpp_source() {
    static const std::string src =
        "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n" +
        read_source(STRATA_POLY_QUANT_COMMON) + read_source(STRATA_POLY_MOE_MPP_SOURCE);
    return src;
}

bool moe_mpp_ready() {
    static const bool ok = [] {
        std::string err;
        return gpu::metal::pipeline("poly_moe_mpp", moe_mpp_source().c_str(), "poly_moe_plan_scan", err) != nullptr;
    }();
    return ok;
}

const char* kCoopProbeSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct CoopProbeArgs { device int* out; };
template <int TN>
kernel void poly_coop_layout(constant CoopProbeArgs& a [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(16, TN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    const int cap = int(r.get_capacity());
    for (uint16_t i = 0; i < r.get_capacity() && i < 128; ++i) {
        const auto ix = r.get_multidimensional_index(i);
        device int* o = a.out + (int(lane) * 128 + int(i)) * 4;
        o[0] = ix[0];
        o[1] = ix[1];
        o[2] = cap;
        o[3] = 0;
    }
}
template [[host_name("poly_coop_layout_16")]] kernel decltype(poly_coop_layout<16>) poly_coop_layout<16>;
template [[host_name("poly_coop_layout_32")]] kernel decltype(poly_coop_layout<32>) poly_coop_layout<32>;
template [[host_name("poly_coop_layout_64")]] kernel decltype(poly_coop_layout<64>) poly_coop_layout<64>;
)MSL";

bool probe_coop_k4_hw() {
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
    std::string err;
    const char* tiles[3] = {"poly_coop_layout_16", "poly_coop_layout_32", "poly_coop_layout_64"};
    MTL::ComputePipelineState* pipes[3]{};
    for (int t = 0; t < 3; ++t) {
        pipes[t] = gpu::metal::pipeline("poly_coop_probe", kCoopProbeSource, tiles[t], err);
        if (!pipes[t]) return false;
    }
    constexpr size_t kInts = 32 * 128 * 4;
    void* dev_buf = nullptr;
    if (gpu::malloc_device_raw(&dev_buf, kInts * sizeof(int)) != gpu::kSuccess) return false;
    gpu::Stream st = nullptr;
    if (gpu::stream_create(&st) != gpu::kSuccess) {
        gpu::free_device(dev_buf);
        return false;
    }
    struct CoopProbeArgs { const void* out; };
    std::vector<int> host(kInts, 0);
    bool ok = true;
    for (int t = 0; t < 3 && ok; ++t) {
        if (gpu::memset_async(dev_buf, 0, kInts * sizeof(int), st) != gpu::kSuccess) {
            ok = false;
            break;
        }
        CoopProbeArgs a{dev_buf};
        const void* ptrs[1] = {dev_buf};
        const gpu::metal::Access modes[1] = {gpu::metal::Access::W};
        const size_t sizes[1] = {kInts * sizeof(int)};
        if (gpu::metal::dispatch(st, pipes[t], &a, sizeof(a), {1, 1, 1}, {32, 1, 1}, 0,
                                 {ptrs, 1, true, nullptr, modes, sizes}) != gpu::kSuccess ||
            gpu::stream_synchronize(st) != gpu::kSuccess ||
            gpu::memcpy_sync(host.data(), dev_buf, kInts * sizeof(int), gpu::kDeviceToHost) != gpu::kSuccess) {
            ok = false;
            break;
        }
        for (int l = 0; l < 32 && ok; ++l) {
            const int* q = host.data() + l * 128 * 4;
            const int cap = q[2];
            if (cap <= 0 || cap > 128 || (cap % 8) != 0) {
                ok = false;
                break;
            }
            for (int i = 0; i + 3 < cap && ok; i += 4) {
                if ((q[i * 4] & 3) != 0) {
                    ok = false;
                    break;
                }
                for (int j = 1; j < 4; ++j) {
                    if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) {
                        ok = false;
                        break;
                    }
                }
            }
            for (int i = 0; i < cap / 2 && ok; i += 4) {
                if (q[(i + cap / 2) * 4] != q[i * 4] + 16 ||
                    q[(i + cap / 2) * 4 + 1] != q[i * 4 + 1] ||
                    (q[i * 4] & 31) >= 16) {
                    ok = false;
                    break;
                }
            }
        }
    }
    gpu::stream_destroy(st);
    gpu::free_device(dev_buf);
    return ok;
}

struct MoeMppScratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~MoeMppScratch() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
        }
        return buf;
    }
};

MoeMppScratch& moe_mpp_scratch() {
    static MoeMppScratch s;
    return s;
}

bool is_small_mem_mac() {
    static const bool small = [] {
        gpu::DeviceProp prop{};
        return gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
               prop.totalGlobalMem <= (size_t(24) << 30);
    }();
    return small;
}

struct MoePlanArgs {
    const void* p[10]{};
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t ms = 1;
    uint32_t n_blocks = 0;
    uint32_t block_th = 1024;
    uint32_t n_embd = 0;
    uint32_t max_rows = 0;
};
static_assert(sizeof(MoePlanArgs) == 112);

struct MoeMppArgs {
    const void* p[6]{};
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint32_t gu_row = 0;
    uint32_t d_row = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    float clamp_limit = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeMppArgs) == 88);

struct MmK4Args {
    const void* p[4]{};
    uint64_t row_bytes = 0;
    uint64_t ld = 0;
    int ni = 0, no = 0, rows = 0, pad = 0;
};
static_assert(sizeof(MmK4Args) == 64);

static size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

bool run_moe_mpp_chunk(const void* const* table, int gu_type, int d_type,
                       size_t up_off, size_t down_off, int n_expert, int n_used,
                       int n_embd, int n_ff, int n, float clamp_limit,
                       const float* xn, const int32_t* ids, float* dx, void* stream) {
    const int64_t n_ent64 = int64_t(n) * int64_t(n_used);
    if (n_ent64 <= 0 || n_ent64 > 65536) return false;
    const uint32_t n_ent = uint32_t(n_ent64);
    const uint32_t ms = (n > 64) ? 4u : 1u;
    const uint32_t block_th = (n_ent <= 256u) ? 256u : 1024u;
    const uint32_t n_blocks = (n_ent + block_th - 1u) / block_th;
    const uint32_t act_exp_max = std::min<uint32_t>(uint32_t(n_expert), n_ent);
    const uint32_t max_rows = ((n_ent + 15u * act_exp_max + 15u) / 16u) * 16u;
    const uint32_t max_tiles = act_exp_max + n_ent / (16u * ms) + 1u;

    const size_t bcnt_b = align256(size_t(n_blocks) * size_t(n_expert) * sizeof(uint32_t));
    const size_t boff_b = bcnt_b;
    const size_t eoff_b = align256(size_t(n_expert) * sizeof(uint32_t));
    const size_t tiles_b = align256(size_t(max_tiles) * 2ULL * sizeof(int32_t));
    const size_t meta_b = 256ULL;
    const size_t stok_b = align256(size_t(max_rows) * sizeof(int32_t));
    const size_t sent_b = stok_b;
    const size_t xs_b = align256(size_t(max_rows) * size_t(n_embd) * sizeof(uint16_t));
    const size_t hs_b = align256(size_t(max_rows) * size_t(n_ff) * sizeof(uint16_t));
    const size_t total_b = bcnt_b + boff_b + eoff_b + tiles_b + meta_b + stok_b + sent_b + xs_b + hs_b;

    uint8_t* base = static_cast<uint8_t*>(moe_mpp_scratch().ensure(total_b));
    if (!base) return false;
    size_t off = 0;
    auto take = [&](size_t sz) -> void* { void* p = base + off; off += sz; return p; };
    void* bcnt = take(bcnt_b);
    void* boff = take(boff_b);
    void* eoff = take(eoff_b);
    void* tiles = take(tiles_b);
    void* meta = take(meta_b);
    void* srt_tok = take(stok_b);
    void* srt_ent = take(sent_b);
    void* xs = take(xs_b);
    void* hs = take(hs_b);

    const auto& src = moe_mpp_source();
    MoePlanArgs pa{};
    pa.p[0] = ids;
    pa.p[1] = bcnt;
    pa.p[2] = boff;
    pa.p[3] = eoff;
    pa.p[4] = tiles;
    pa.p[5] = meta;
    pa.p[6] = srt_tok;
    pa.p[7] = srt_ent;
    pa.p[8] = xn;
    pa.p[9] = xs;
    pa.n_ent = n_ent;
    pa.topk = uint32_t(n_used);
    pa.n_expert = uint32_t(n_expert);
    pa.ms = ms;
    pa.n_blocks = n_blocks;
    pa.block_th = block_th;
    pa.n_embd = uint32_t(n_embd);
    pa.max_rows = max_rows;

    const size_t ids_b = size_t(n_ent) * sizeof(int32_t);
    const size_t xn_b = size_t(n) * size_t(n_embd) * sizeof(float);
    const size_t dx_b = size_t(n_ent) * size_t(n_embd) * sizeof(float);
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);

    // 1. poly_moe_plan_hist
    {
        const void* r[2] = {ids, bcnt};
        const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[2] = {ids_b, bcnt_b};
        dispatch("poly_moe_mpp", src, "poly_moe_plan_hist", pa, stream,
                 {n_blocks, 1u, 1u}, block_th, {r, 2, true, nullptr, m, sz});
    }
    // 2. poly_moe_plan_scan
    {
        const uint32_t scan_th = std::min<uint32_t>(1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
        const void* r[5] = {bcnt, boff, eoff, tiles, meta};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[5] = {bcnt_b, boff_b, eoff_b, tiles_b, meta_b};
        dispatch("poly_moe_mpp", src, "poly_moe_plan_scan", pa, stream,
                 {1u, 1u, 1u}, scan_th, {r, 5, true, nullptr, m, sz});
    }
    // 3a. poly_moe_clear_tok
    {
        const void* r[3] = {meta, srt_tok, srt_ent};
        const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[3] = {meta_b, stok_b, sent_b};
        dispatch("poly_moe_mpp", src, "poly_moe_clear_tok", pa, stream,
                 {(max_rows + 255u) / 256u, 1u, 1u}, 256u, {r, 3, true, nullptr, m, sz});
    }
    // 3b. poly_moe_plan_place
    {
        const void* r[5] = {ids, boff, eoff, srt_tok, srt_ent};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[5] = {ids_b, boff_b, eoff_b, stok_b, sent_b};
        dispatch("poly_moe_mpp", src, "poly_moe_plan_place", pa, stream,
                 {n_blocks, 1u, 1u}, block_th, {r, 5, true, nullptr, m, sz});
    }
    // 4. poly_moe_gather_f16
    if (prof) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,
                                    uint64_t(n_ent) * uint64_t(n_embd) * 6ULL, 0ULL});
    }
    {
        const void* r[4] = {meta, srt_tok, xn, xs};
        const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[4] = {meta_b, stok_b, xn_b, xs_b};
        dispatch("poly_moe_mpp", src, "poly_moe_gather_f16", pa, stream,
                 {max_rows, 1u, 1u}, 256u, {r, 4, true, nullptr, m, sz});
    }

    const uint32_t gu_row = uint32_t(quant::row_bytes(gu_type, n_embd));
    const uint32_t d_row = uint32_t(quant::row_bytes(d_type, n_ff));
    const uint32_t gu_tn = 16u, gu_sg = (ms == 4u) ? 4u : 2u;
    const uint32_t dn_tn = 32u, dn_sg = (ms == 4u) ? 4u : 2u;

    // 5. poly_moe_gu6 (fused Gate + Up + SwiGLU -> HS fp16)
    {
        MoeMppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = xs;
        ma.p[2] = hs;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = srt_ent;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        if (prof) {
            const uint64_t est_e = std::min<uint64_t>(uint64_t(n_expert), uint64_t(n_ent));
            const uint64_t b = 2ULL * uint64_t(gu_row) * uint64_t(n_ff) * est_e +
                               2ULL * uint64_t(n_ent) * uint64_t(n_embd) +
                               2ULL * uint64_t(n_ent) * uint64_t(n_ff);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b,
                                        4ULL * uint64_t(n_ent) * uint64_t(n_ff) * uint64_t(n_embd)});
        }
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[5] = {size_t(n_expert) * sizeof(void*), xs_b, hs_b, tiles_b, meta_b};
        const std::string kname = std::string("poly_moe_gu6_") + mpp_type_name(gu_type) + "_" +
                                  std::to_string(ms) + "_" + std::to_string(gu_tn) + "_" + std::to_string(gu_sg);
        const uint32_t gx = (uint32_t(n_ff) + gu_tn * gu_sg - 1u) / (gu_tn * gu_sg);
        dispatch("poly_moe_mpp", src, kname.c_str(), ma, stream,
                 {gx, max_tiles, 1u}, gu_sg * 32u, {ma.p, 5, true, table, m, sz, true});
    }

    // 6. poly_moe_down6 (Down -> valid rows scattered directly into dx_)
    {
        MoeMppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = hs;
        ma.p[2] = dx;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = srt_ent;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        if (prof) {
            const uint64_t est_e = std::min<uint64_t>(uint64_t(n_expert), uint64_t(n_ent));
            const uint64_t b = uint64_t(d_row) * uint64_t(n_embd) * est_e +
                               2ULL * uint64_t(n_ent) * uint64_t(n_ff) +
                               4ULL * uint64_t(n_ent) * uint64_t(n_embd);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b,
                                        2ULL * uint64_t(n_ent) * uint64_t(n_embd) * uint64_t(n_ff)});
        }
        const gpu::metal::Access m[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[6] = {size_t(n_expert) * sizeof(void*), hs_b, dx_b, tiles_b, meta_b, sent_b};
        const std::string kname = std::string("poly_moe_down6_") + mpp_type_name(d_type) + "_" +
                                  std::to_string(ms) + "_" + std::to_string(dn_tn) + "_" + std::to_string(dn_sg);
        const uint32_t gx = (uint32_t(n_embd) + dn_tn * dn_sg - 1u) / (dn_tn * dn_sg);
        dispatch("poly_moe_mpp", src, kname.c_str(), ma, stream,
                 {gx, max_tiles, 1u}, dn_sg * 32u, {ma.p, 6, true, table, m, sz, true});
    }
    return true;
}

}  // namespace

bool coop_k4() {
    static const bool ok = probe_coop_k4_hw();
    return ok;
}

bool moe_mpp_enabled() {
    const int ov = g_override_moe_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = env_flag_default0("STRATA_METAL_MOE_MPP");
    return on;
}

bool qsa_mpp_enabled() {
    const int ov = g_override_qsa_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = env_flag_default0("STRATA_METAL_QSA_MPP");
    return on;
}

bool mpp_verify_enabled() {
    const int ov = g_override_mpp_verify.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = env_flag_default0("STRATA_METAL_MPP_VERIFY");
    return on;
}

void set_mpp_overrides_for_test(int moe_mpp, int qsa_mpp, int mpp_verify, int moe_min_rows) {
    g_override_moe_mpp.store(moe_mpp, std::memory_order_relaxed);
    g_override_qsa_mpp.store(qsa_mpp, std::memory_order_relaxed);
    g_override_mpp_verify.store(mpp_verify, std::memory_order_relaxed);
    g_override_moe_min.store(moe_min_rows, std::memory_order_relaxed);
}

bool mpp_k4_type_supported(int t) noexcept { return mpp_type_name(t) != nullptr; }

bool mpp_verify_can_chunk16(int type, int ni, int no, int rows) noexcept {
    if (rows <= 8 || !mpp_verify_enabled() || !gpu::metal::optimize() || !coop_k4() || !moe_mpp_ready())
        return false;
    if (!mpp_k4_type_supported(type) || ni <= 0 || no <= 0 || (ni % 32) != 0) return false;
    const auto* info = quant::type_info(type);
    return info != nullptr && (ni % info->blck) == 0;
}

bool mpp_verify_mmvq(int type, const QArgs& a, void* stream, size_t w_bytes) {
    if (!mpp_verify_enabled() || !gpu::metal::optimize() || !coop_k4() || !moe_mpp_ready()) return false;
    if (a.kind != 0 || a.rows < 4 || a.rows > 16 || a.ni <= 0 || a.no <= 0 || (a.ni % 32) != 0) return false;
    const char* tname = mpp_type_name(type);
    if (!tname) return false;
    const auto* info = quant::type_info(type);
    if (!info || (a.ni % info->blck) != 0) return false;

    const uint32_t tn = (a.no > 2048) ? 32u : 16u;
    const uint32_t sg = (a.no <= 1024) ? 1u : 2u;
    const uint32_t out_per_tg = tn * sg;
    const uint32_t gx = (uint32_t(a.no) + out_per_tg - 1u) / out_per_tg;
    const bool indexed = a.p[3] != nullptr;

    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t sizes[4] = {
        indexed ? 0ULL : w_bytes,
        size_t(a.ni / 32) * 36ULL * size_t(a.rows),
        4ULL * ((size_t(std::max(a.rows, 1) - 1) * size_t(a.ystride)) + size_t(a.no)),
        indexed ? 4ULL * size_t(a.no) : 0ULL
    };
    const std::string kname = std::string("poly_mm_k4_q8_") + tname + "_" + std::to_string(tn) + "_" + std::to_string(sg);
    dispatch("poly_moe_mpp", moe_mpp_source(), kname.c_str(), a, stream,
             {gx, 1u, 1u}, sg * 32u, {a.p, indexed ? 4u : 3u, true, nullptr, modes, sizes, true});
    return true;
}

bool mpp_verify_mmvq_many(int type, const kernels::NativeMmvqMany& m, int ni, int rows, void* stream) {
    if (!mpp_verify_enabled() || !gpu::metal::optimize() || !coop_k4() || !moe_mpp_ready()) return false;
    if (rows < 4 || rows > 16 || m.count < 1 || m.count > 8 || ni <= 0 || (ni % 32) != 0) return false;
    const char* tname = mpp_type_name(type);
    if (!tname) return false;
    const auto* info = quant::type_info(type);
    if (!info || (ni % info->blck) != 0) return false;

    QArgs q{};
    q.ni = ni;
    q.rows = rows;
    q.count = m.count;
    q.kind = 9;
    uint64_t packed[4]{};
    uint32_t total_no = 0;
    for (int j = 0; j < m.count; ++j) {
        q.p[3 * j] = m.w[j];
        q.p[3 * j + 1] = m.x_q8_1[j];
        q.p[3 * j + 2] = m.y[j];
        packed[j / 2] |= uint64_t(uint32_t(m.n_out[j])) << (32 * (j % 2));
        total_no += uint32_t(m.n_out[j]);
    }
    q.stride = packed[0];
    q.xstride = packed[1];
    q.ystride = packed[2];
    q.offset = packed[3];

    const uint32_t tn = (total_no > 2048u) ? 32u : 16u;
    const uint32_t sg = (total_no <= 1024u) ? 1u : 2u;
    uint32_t total_sg = 0;
    for (int j = 0; j < m.count; ++j) total_sg += (uint32_t(m.n_out[j]) + tn - 1u) / tn;
    const uint32_t gx = (total_sg + sg - 1u) / sg;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(quant::row_bytes(type, ni)) * total_no +
                           kernels::native_q8_1_bytes(ni, rows) * uint64_t(m.count) +
                           4ULL * uint64_t(total_no) * uint64_t(rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, b, 2ULL * uint64_t(rows) * uint64_t(ni) * total_no});
    }
    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    const size_t x_b = kernels::native_q8_1_bytes(ni, rows);
    for (int j = 0; j < m.count; ++j) {
        modes[3 * j] = gpu::metal::Access::R;
        modes[3 * j + 1] = gpu::metal::Access::R;
        modes[3 * j + 2] = gpu::metal::Access::W;
        sizes[3 * j] = 0;
        sizes[3 * j + 1] = x_b;
        sizes[3 * j + 2] = 4ULL * size_t(m.n_out[j]) * size_t(rows);
    }
    const std::string kname = std::string("poly_mm_k4_q8_") + tname + "_" + std::to_string(tn) + "_" + std::to_string(sg);
    dispatch("poly_moe_mpp", moe_mpp_source(), kname.c_str(), q, stream,
             {gx, 1u, 1u}, sg * 32u, {q.p, size_t(3 * m.count), true, nullptr, modes, sizes, true});
    return true;
}

bool mpp_dense_mul_f16(const void* w, int type, int64_t nr, int64_t nc, const void* x_f16,
                       const int32_t* ids, int64_t total, float* y, int64_t ld, void* stream) {
    if (!mpp_verify_enabled() || !gpu::metal::optimize() || !coop_k4() || !moe_mpp_ready()) return false;
    if (nr <= 0 || nc <= 0 || total <= 0 || (nc % 32) != 0) return false;
    const char* tname = mpp_type_name(type);
    if (!tname) return false;
    const auto* info = quant::type_info(type);
    if (!info || (nc % info->blck) != 0) return false;

    const int ms = (total <= 16) ? 1 : ((total <= 32) ? 2 : 4);
    int tn = 16, sg = 2;
    if (ms == 4) {
        if (nr <= 1024) { tn = 16; sg = 1; }
        else if (nr <= 2048) { tn = 16; sg = 2; }
        else { tn = 32; sg = 2; }
    }
    MmK4Args a{};
    a.p[0] = w;
    a.p[1] = x_f16;
    a.p[2] = y;
    a.p[3] = ids;
    a.row_bytes = quant::row_bytes(type, nc);
    a.ld = uint64_t(ld);
    a.ni = int(nc);
    a.no = int(nr);
    a.rows = int(total);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(a.row_bytes) * uint64_t(nr) + 2ULL * uint64_t(total) * uint64_t(nc) +
                           4ULL * uint64_t(total) * uint64_t(nr);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, 2ULL * uint64_t(total) * uint64_t(nr) * uint64_t(nc)});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t y_b = ids ? 0ULL : (4ULL * ((size_t(total - 1) * size_t(ld)) + size_t(nr)));
    const size_t sizes[4] = {
        size_t(a.row_bytes) * size_t(nr),
        2ULL * size_t(total) * size_t(nc),
        y_b,
        ids ? 4ULL * size_t(total) : 0ULL
    };
    const std::string kname = std::string("poly_mm_k4_f16_") + tname + "_" + std::to_string(ms) + "_" +
                              std::to_string(tn) + "_" + std::to_string(sg);
    const uint32_t gx = uint32_t((nr + int64_t(tn * sg) - 1) / int64_t(tn * sg));
    const uint32_t gy = uint32_t((total + int64_t(ms * 16) - 1) / int64_t(ms * 16));
    dispatch("poly_moe_mpp", moe_mpp_source(), kname.c_str(), a, stream,
             {gx, gy, 1u}, uint32_t(sg * 32), {a.p, ids ? 4u : 3u, true, nullptr, modes, sizes});
    return true;
}

}  // namespace strata::poly::metal_detail

namespace strata::poly {

bool mpp_verify_chunk16(int ggml_type, int n_in, int n_out, int rows) noexcept {
    return metal_detail::mpp_verify_can_chunk16(ggml_type, n_in, n_out, rows);
}

bool metal_moe_mpp_ready_for(int gu_type, int d_type, int n_expert, int n_embd, int n_ff) noexcept {
    if (!metal_detail::moe_mpp_enabled() || !gpu::metal::optimize() || !metal_detail::coop_k4() ||
        !metal_detail::moe_mpp_ready())
        return false;
    if (n_expert <= 0 || n_expert > 1024 || n_embd <= 0 || (n_embd % 32) != 0 || n_ff <= 0 || (n_ff % 16) != 0)
        return false;
    if (!metal_detail::mpp_k4_type_supported(gu_type) || !metal_detail::mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    return gi && di && (n_embd % gi->blck) == 0 && (n_ff % di->blck) == 0;
}

bool metal_moe_mpp_run(const void* const* table, int gu_type, int d_type,
                       size_t up_off, size_t down_off, int n_expert, int n_used,
                       int n_embd, int n_ff, int n, float clamp_limit,
                       const float* xn, const int32_t* ids, float* dx, void* stream) {
    if (!metal_detail::moe_mpp_enabled() || !gpu::metal::optimize() || !metal_detail::coop_k4() ||
        !metal_detail::moe_mpp_ready())
        return false;
    if (!table || !xn || !ids || !dx || n <= 0 || n_used <= 0 || n_expert <= 0 || n_expert > 1024) return false;
    if (n_embd <= 0 || (n_embd % 32) != 0 || n_ff <= 0 || (n_ff % 16) != 0) return false;
    if (!metal_detail::mpp_k4_type_supported(gu_type) || !metal_detail::mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    if (!gi || !di || (n_embd % gi->blck) != 0 || (n_ff % di->blck) != 0) return false;

    // On <= 24 GiB Apple10 Macs, sub-chunk n to keep MoeMppScratch bounded (<= 24 MiB) with 0 CPU syncs.
    const int max_n = metal_detail::is_small_mem_mac() ? 256 : std::max(1, 65536 / std::max(1, n_used));
    for (int off = 0; off < n; off += max_n) {
        const int m = std::min(max_n, n - off);
        if (!metal_detail::run_moe_mpp_chunk(table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                                             n_embd, n_ff, m, clamp_limit,
                                             xn + size_t(off) * size_t(n_embd),
                                             ids + size_t(off) * size_t(n_used),
                                             dx + size_t(off) * size_t(n_used) * size_t(n_embd), stream)) {
            return false;
        }
    }
    return true;
}

bool metal_moe_mpp_verify_run(const void* const* table, int gu_type, int d_type,
                              size_t up_off, size_t down_off, int n_expert, int n_used,
                              int n_embd, int n_ff, int n, float clamp_limit,
                              const float* xn, const int32_t* ids, float* dx, void* stream) {
    if (!metal_detail::mpp_verify_enabled() || n < metal_detail::moe_verify_min_rows()) return false;
    if (!gpu::metal::optimize() || !metal_detail::coop_k4() || !metal_detail::moe_mpp_ready()) return false;
    if (!table || !xn || !ids || !dx || n_used <= 0 || n_expert <= 0 || n_expert > 1024) return false;
    if (n_embd <= 0 || (n_embd % 32) != 0 || n_ff <= 0 || (n_ff % 16) != 0) return false;
    if (!metal_detail::mpp_k4_type_supported(gu_type) || !metal_detail::mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    if (!gi || !di || (n_embd % gi->blck) != 0 || (n_ff % di->blck) != 0) return false;

    return metal_detail::run_moe_mpp_chunk(table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                                           n_embd, n_ff, n, clamp_limit, xn, ids, dx, stream);
}

}  // namespace strata::poly
