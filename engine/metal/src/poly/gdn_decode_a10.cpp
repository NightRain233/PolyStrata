// metal/src/poly/gdn_decode_a10.cpp - Apple10 2-dispatch coalesced float4 fused GDN+Conv decode launcher.
#include "gdn_decode_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gdn_decode_a10";
// P=8 activates strictly when n_seqs * v_heads < 128, so (si * v_heads + h) is strictly in [0, 127].
// 128 slots * 32 uint32s (128B cacheline padding) = 16 KiB.
constexpr size_t kHeadDoneSlots = 128u;
constexpr size_t kHeadDoneStride = 32u;
constexpr size_t kHeadDoneBytes = kHeadDoneSlots * kHeadDoneStride * sizeof(uint32_t);

struct GdnDecA10Args {
    const float* proj = nullptr;
    const float* conv_w = nullptr;
    float* qkv = nullptr;
    float* alpha = nullptr;
    float* beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* z = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* q8_out = nullptr;
    uint32_t* head_done = nullptr;
    float* past[32]{};
    float* snap_past[32]{};
    float* state[32]{};
    float* snap_state[32]{};
    int32_t first[32]{};
    int32_t rows[32]{};
    uint32_t snap_bits[32]{};
    uint64_t snap_stride = 0;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    int32_t map_repeat = 0;
    int32_t sigmoid_gate = 0;
    float eps = 0.0f;
};
static_assert(sizeof(GdnDecA10Args) == 1544, "GdnDecA10Args size mismatch");
static_assert(sizeof(GdnDecA10Args) < 4096, "GdnDecA10Args exceeds Metal setBytes limit");

inline size_t q8_bytes_for(int cols, int rows) noexcept {
    return size_t(rows) * size_t(cols >> 5) * 36ULL;
}

inline gpu::metal::Access merge_access(gpu::metal::Access a, gpu::metal::Access b) noexcept {
    if (a == b) return a;
    return gpu::metal::Access::RW;
}

inline void append_unique_ref(const void** refs, gpu::metal::Access* modes, size_t* sizes, size_t& nr,
                              const void* ptr, gpu::metal::Access mode, size_t sz) noexcept {
    if (!ptr) return;
    for (size_t i = 0; i < nr; ++i) {
        if (refs[i] == ptr) {
            modes[i] = merge_access(modes[i], mode);
            sizes[i] = (sizes[i] == 0 || sz == 0) ? 0ULL : std::max(sizes[i], sz);
            return;
        }
    }
    refs[nr] = ptr;
    modes[nr] = mode;
    sizes[nr] = sz;
    ++nr;
}

const std::string& gdn_decode_a10_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_GDN_DECODE_A10_SOURCE);
    return src;
}

struct GdnDecA10Pipelines {
    MTL::ComputePipelineState* conv_norm_gates = nullptr;
    MTL::ComputePipelineState* p8_f32 = nullptr;
    MTL::ComputePipelineState* p8_q8 = nullptr;
    MTL::ComputePipelineState* p1_f32 = nullptr;
    MTL::ComputePipelineState* p1_q8 = nullptr;
    bool ready = false;
};

const GdnDecA10Pipelines& gdn_dec_a10_pipelines() noexcept {
    static const GdnDecA10Pipelines pipes = [] {
        GdnDecA10Pipelines out;
        try {
            const std::string& src = gdn_decode_a10_source();
            auto get = [&](const char* fn) -> MTL::ComputePipelineState* {
                std::string err;
                auto* p = metal_detail::pipeline(kLibName, src.c_str(), fn, err, /*fast_math=*/false);
                return (p != nullptr && gpu::metal::max_threads(p) >= 128u) ? p : nullptr;
            };
            out.conv_norm_gates = get("poly_gdn_dec_a10_conv_norm_gates");
            out.p8_f32          = get("poly_gdn_dec_a10_state_out_p8_f32");
            out.p8_q8           = get("poly_gdn_dec_a10_state_out_p8_q8");
            out.p1_f32          = get("poly_gdn_dec_a10_state_out_p1_f32");
            out.p1_q8           = get("poly_gdn_dec_a10_state_out_p1_q8");
            out.ready = out.conv_norm_gates && out.p8_f32 && out.p8_q8 && out.p1_f32 && out.p1_q8;
        } catch (...) {
            out = {};
        }
        return out;
    }();
    return pipes;
}

// Per-stream lazy zero-initialized head_done scratch (16 KiB/stream; 0 B when unused; never allocates inside capture).
struct GdnDecA10Scratch {
    std::mutex mu;
    std::unordered_map<void*, uint32_t*> slots;

    ~GdnDecA10Scratch() {
        bool any = false;
        for (const auto& kv : slots) {
            if (kv.second) any = true;
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : slots) {
                if (kv.second) gpu::free_device(kv.second);
            }
        }
        slots.clear();
    }

    uint32_t* ensure_head_done(void* stream) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        auto it = slots.find(stream);
        if (it != slots.end() && it->second != nullptr) return it->second;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kHeadDoneBytes) != gpu::kSuccess || !p) {
            (void) gpu::get_last_error();
            return nullptr;
        }
        if (gpu::memset_device(p, 0, kHeadDoneBytes) != gpu::kSuccess) {
            (void) gpu::get_last_error();
            gpu::free_device(p);
            return nullptr;
        }
        auto* hd = static_cast<uint32_t*>(p);
        try {
            slots[stream] = hd;
        } catch (...) {
            gpu::free_device(p);
            return nullptr;
        }
        return hd;
    }

    void release_stream(void* stream) noexcept {
        if (stream == nullptr || gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = slots.find(stream);
        if (it == slots.end()) return;
        if (it->second) {
            gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            gpu::free_device(it->second);
        }
        slots.erase(it);
    }
};

GdnDecA10Scratch& gdn_dec_a10_scratch() {
    static GdnDecA10Scratch sc;
    return sc;
}

}  // namespace

void metal_gdn_decode_a10_warm(void* stream) noexcept {
    if (!metal_detail::metal_apple10_64g_fast_enabled() || !gpu::metal::optimize()) return;
    const auto& pipes = gdn_dec_a10_pipelines();
    if (!pipes.ready) return;
    (void) gdn_dec_a10_scratch().ensure_head_done(stream);
}

void metal_gdn_decode_a10_release_stream(void* stream) noexcept {
    gdn_dec_a10_scratch().release_stream(stream);
}

bool metal_gdn_decode_a10_try(
    const float* proj, const float* conv_w, float* qkv,
    float* alpha, float* beta, const float* dt, const float* a_vec,
    const GdnDecodeA10Seqs& seqs,
    const float* z, const float* o_norm,
    float* gated_io, void* q8_out,
    int s_dim, int v_heads, int k_heads, int total_rows,
    float eps, bool map_repeat, bool sigmoid_gate, void* stream) {
    if (!metal_detail::metal_apple10_64g_fast_enabled() || !gpu::metal::optimize()) return false;
    if (s_dim != 128 || v_heads <= 0 || v_heads > 64 || k_heads <= 0 || (v_heads % k_heads) != 0) return false;
    if (seqs.n_seqs < 1 || seqs.n_seqs > GdnDecodeA10Seqs::kMaxSeqs || total_rows < 1 || total_rows > 64) return false;
    if (!proj || !conv_w || !qkv || !alpha || !beta || !dt || !a_vec || !z || !o_norm) return false;

    const bool quant_q8 = (q8_out != nullptr);
    if (!gated_io && !quant_q8) return false;
    bool use_p8 = (seqs.n_seqs * v_heads < 128) && (gated_io != nullptr);

    if ((reinterpret_cast<uintptr_t>(qkv) & 15ULL) != 0ULL) return false;
    if (quant_q8 && (reinterpret_cast<uintptr_t>(q8_out) & 15ULL) != 0ULL) return false;

    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;

    GdnDecA10Args a;
    a.proj = proj;
    a.conv_w = conv_w;
    a.qkv = qkv;
    a.alpha = alpha;
    a.beta = beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.z = z;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.q8_out = q8_out;
    a.snap_stride = seqs.snap_stride;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = seqs.n_seqs;
    a.conv_dim = conv_dim;
    a.map_repeat = map_repeat ? 1 : 0;
    a.sigmoid_gate = sigmoid_gate ? 1 : 0;
    a.eps = eps;

    int active_rows = 0;
    for (int si = 0; si < seqs.n_seqs; ++si) {
        if (!seqs.past[si] || !seqs.state[si]) return false;
        if (seqs.rows[si] < 1 || seqs.rows[si] > 4) return false;
        if (seqs.first[si] < 0 || seqs.first[si] + seqs.rows[si] > total_rows) return false;
        if ((reinterpret_cast<uintptr_t>(seqs.state[si]) & 15ULL) != 0ULL) return false;
        if (seqs.snap_state[si] && (reinterpret_cast<uintptr_t>(seqs.snap_state[si]) & 15ULL) != 0ULL) return false;
        if (seqs.snap_state[si] && seqs.snap_bits[si] != 0u && (seqs.snap_stride & 3ULL) != 0ULL) return false;
        a.past[si] = seqs.past[si];
        a.snap_past[si] = seqs.snap_past[si];
        a.state[si] = seqs.state[si];
        a.snap_state[si] = seqs.snap_state[si];
        a.first[si] = seqs.first[si];
        a.rows[si] = seqs.rows[si];
        a.snap_bits[si] = seqs.snap_bits[si];
        active_rows += seqs.rows[si];
    }

    const auto& pipes = gdn_dec_a10_pipelines();
    if (!pipes.ready) return false;

    uint32_t* head_done = nullptr;
    if (use_p8) {
        head_done = gdn_dec_a10_scratch().ensure_head_done(stream);
        if (head_done) {
            a.head_done = head_done;
        } else {
            // Seamless degradation to zero-atomic P=1 (e.g., unwarmed capture or transient OOM).
            use_p8 = false;
        }
    }

    const bool prof_on = __builtin_expect(strata::poly::metal_prof_any_active(), 0);
    auto st = static_cast<gpu::Stream>(stream);

    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t conv_w_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t state_b = 4ULL * size_t(v_heads) * 128ULL * 128ULL;
    const size_t inner_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t q8_b = quant_q8 ? q8_bytes_for(d_inner, total_rows) : 0ULL;

    // Dispatch 1: Conv4+SiLU + past update/snap + Q/K L2-norm + alpha/beta gates.
    {
        const void* refs1[80]{};
        gpu::metal::Access modes1[80]{};
        size_t sizes1[80]{};
        size_t nr1 = 0;
        append_unique_ref(refs1, modes1, sizes1, nr1, proj, gpu::metal::Access::R, qkv_b);
        append_unique_ref(refs1, modes1, sizes1, nr1, conv_w, gpu::metal::Access::R, conv_w_b);
        append_unique_ref(refs1, modes1, sizes1, nr1, dt, gpu::metal::Access::R, vh_b);
        append_unique_ref(refs1, modes1, sizes1, nr1, a_vec, gpu::metal::Access::R, vh_b);
        append_unique_ref(refs1, modes1, sizes1, nr1, qkv, gpu::metal::Access::W, qkv_b);
        append_unique_ref(refs1, modes1, sizes1, nr1, alpha, gpu::metal::Access::RW, ab_b);
        append_unique_ref(refs1, modes1, sizes1, nr1, beta, gpu::metal::Access::RW, ab_b);
        for (int si = 0; si < seqs.n_seqs; ++si) {
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.past[si], gpu::metal::Access::RW, past_b);
            if (seqs.snap_past[si] && seqs.snap_bits[si] != 0u) {
                append_unique_ref(refs1, modes1, sizes1, nr1, seqs.snap_past[si], gpu::metal::Access::W, 0ULL);
            }
        }
        if (prof_on) {
            const uint64_t bytes = 2ULL * uint64_t(qkv_b) + uint64_t(conv_w_b) +
                                   2ULL * uint64_t(seqs.n_seqs) * uint64_t(past_b) + 4ULL * uint64_t(ab_b);
            const uint64_t flops = 10ULL * uint64_t(active_rows) * uint64_t(conv_dim);
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::ConvMix, bytes, flops);
        }
        const uint32_t head_blks = uint32_t(2 * k_heads + v_heads);
        const auto rc = gpu::metal::dispatch(
            st, pipes.conv_norm_gates, &a, sizeof(a),
            {head_blks, uint32_t(seqs.n_seqs), 1u}, {128u, 1u, 1u}, 0,
            {refs1, nr1, true, nullptr, modes1, sizes1});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }

    // Dispatch 2: Coalesced float4 GDN state recurrence + fused RMSNorm * o_norm * gate(z) (-> f32 or Q8_1).
    {
        const void* refs2[80]{};
        gpu::metal::Access modes2[80]{};
        size_t sizes2[80]{};
        size_t nr2 = 0;
        append_unique_ref(refs2, modes2, sizes2, nr2, qkv, gpu::metal::Access::R, qkv_b);
        append_unique_ref(refs2, modes2, sizes2, nr2, alpha, gpu::metal::Access::R, ab_b);
        append_unique_ref(refs2, modes2, sizes2, nr2, beta, gpu::metal::Access::R, ab_b);
        append_unique_ref(refs2, modes2, sizes2, nr2, z, gpu::metal::Access::R, inner_b);
        append_unique_ref(refs2, modes2, sizes2, nr2, o_norm, gpu::metal::Access::R, 128ULL * sizeof(float));
        if (use_p8) {
            append_unique_ref(refs2, modes2, sizes2, nr2, gated_io, gpu::metal::Access::RW, inner_b);
            append_unique_ref(refs2, modes2, sizes2, nr2, head_done, gpu::metal::Access::RW, kHeadDoneBytes);
            if (quant_q8) {
                append_unique_ref(refs2, modes2, sizes2, nr2, q8_out, gpu::metal::Access::W, q8_b);
            }
        } else {
            if (quant_q8) {
                append_unique_ref(refs2, modes2, sizes2, nr2, q8_out, gpu::metal::Access::W, q8_b);
            } else {
                append_unique_ref(refs2, modes2, sizes2, nr2, gated_io, gpu::metal::Access::W, inner_b);
            }
        }
        for (int si = 0; si < seqs.n_seqs; ++si) {
            append_unique_ref(refs2, modes2, sizes2, nr2, seqs.state[si], gpu::metal::Access::RW, state_b);
            if (seqs.snap_state[si] && seqs.snap_bits[si] != 0u) {
                append_unique_ref(refs2, modes2, sizes2, nr2, seqs.snap_state[si], gpu::metal::Access::W, 0ULL);
            }
        }
        if (prof_on) {
            const uint64_t bytes = 2ULL * uint64_t(seqs.n_seqs) * uint64_t(state_b) + uint64_t(qkv_b) +
                                   uint64_t(inner_b) + uint64_t(quant_q8 ? q8_b : inner_b);
            const uint64_t flops = 6ULL * uint64_t(active_rows) * uint64_t(v_heads) * 128ULL * 128ULL;
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
        }
        MTL::ComputePipelineState* const p2 =
            use_p8 ? (quant_q8 ? pipes.p8_q8 : pipes.p8_f32)
                   : (quant_q8 ? pipes.p1_q8 : pipes.p1_f32);
        const uint32_t gx = use_p8 ? uint32_t(v_heads * 8) : uint32_t(v_heads);
        const auto rc = gpu::metal::dispatch(
            st, p2, &a, sizeof(a),
            {gx, uint32_t(seqs.n_seqs), 1u}, {128u, 1u, 1u}, 0,
            {refs2, nr2, true, nullptr, modes2, sizes2});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }

    return true;
}

}  // namespace strata::poly
