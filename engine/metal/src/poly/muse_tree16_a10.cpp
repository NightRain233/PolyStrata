// metal/src/poly/muse_tree16_a10.cpp - Pure Metal 3 single-dispatch 52-layer Muse-Glimmer KV compaction.
#include "muse_tree16_a10.hpp"

#include "launch.hpp"
#include "poly_prof.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kMuseTree16LibName = "poly_muse_tree16_a10";
constexpr const char* kMuseTree16CompactKernel = "muse_kv_compact_all_layers_kernel";

const char* kMuseTree16MslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MuseKvCompactLayer {
    device void* k_buf;
    device void* k_scale;
    device void* v_buf;
    device void* v_scale;
    long         pfx_len;
    int          ring;
    int          kv_mode;
};
static_assert(sizeof(MuseKvCompactLayer) == 48, "MuseKvCompactLayer size mismatch");

struct MuseKvCompactArgs {
    device const MuseKvCompactLayer* layers;
    long  pos0;
    int   n_layers;
    int   n_kv;
    int   head_dim;
    int   n_keep;
    uchar path[16];
};
static_assert(sizeof(MuseKvCompactArgs) == 48, "MuseKvCompactArgs size mismatch");

// Single-dispatch multi-layer KV row compaction for B<=16 pre-order DFS speculative trees.
// Grid: {n_layers, 1, 1}, Threads: {256, 1, 1}.
// Precondition: 0 <= path[0] < path[1] < ... < path[n_keep-1] < 16 (and ring == 0 || ring >= 16).
// Each thread owns a disjoint set of column indices (i = tid + m*256) and compacts each column
// sequentially across k = 0..n_keep-1 in program order, so zero cross-thread or device barriers
// are needed.
kernel void muse_kv_compact_all_layers_kernel(constant MuseKvCompactArgs& a [[buffer(0)]],
                                              uint tg [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]]) {
    const int il = int(tg);
    if (il >= a.n_layers) return;
    const MuseKvCompactLayer L = a.layers[il];
    const ulong elems = ulong(a.n_kv) * ulong(a.head_dim);
    const ulong n_scales = elems >> 5;
    const ulong nv4_bytes = ulong(a.n_kv) * ulong((a.head_dim >> 1) + (a.head_dim >> 4));

    if (L.kv_mode == 1) {
        device uchar* kb = static_cast<device uchar*>(L.k_buf);
        device uchar* vb = static_cast<device uchar*>(L.v_buf);
        for (ulong i = ulong(tid); i < elems; i += 256ul) {
            for (int k = 0; k < a.n_keep; ++k) {
                const int src_i = int(a.path[k]);
                if (src_i == k) continue;
                const long src_slot = (L.ring > 0) ? ((a.pos0 + long(src_i)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(src_i));
                const long dst_slot = (L.ring > 0) ? ((a.pos0 + long(k)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(k));
                kb[ulong(dst_slot) * elems + i] = kb[ulong(src_slot) * elems + i];
                vb[ulong(dst_slot) * elems + i] = vb[ulong(src_slot) * elems + i];
            }
        }
        device ushort* ks = static_cast<device ushort*>(L.k_scale);
        device ushort* vs = static_cast<device ushort*>(L.v_scale);
        for (ulong i = ulong(tid); i < n_scales; i += 256ul) {
            for (int k = 0; k < a.n_keep; ++k) {
                const int src_i = int(a.path[k]);
                if (src_i == k) continue;
                const long src_slot = (L.ring > 0) ? ((a.pos0 + long(src_i)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(src_i));
                const long dst_slot = (L.ring > 0) ? ((a.pos0 + long(k)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(k));
                ks[ulong(dst_slot) * n_scales + i] = ks[ulong(src_slot) * n_scales + i];
                vs[ulong(dst_slot) * n_scales + i] = vs[ulong(src_slot) * n_scales + i];
            }
        }
    } else if (L.kv_mode == 2) {
        device uchar* kb = static_cast<device uchar*>(L.k_buf);
        device uchar* vb = static_cast<device uchar*>(L.v_buf);
        for (ulong i = ulong(tid); i < nv4_bytes; i += 256ul) {
            for (int k = 0; k < a.n_keep; ++k) {
                const int src_i = int(a.path[k]);
                if (src_i == k) continue;
                const long src_slot = (L.ring > 0) ? ((a.pos0 + long(src_i)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(src_i));
                const long dst_slot = (L.ring > 0) ? ((a.pos0 + long(k)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(k));
                kb[ulong(dst_slot) * nv4_bytes + i] = kb[ulong(src_slot) * nv4_bytes + i];
                vb[ulong(dst_slot) * nv4_bytes + i] = vb[ulong(src_slot) * nv4_bytes + i];
            }
        }
    } else {
        device ushort* kb = static_cast<device ushort*>(L.k_buf);
        device ushort* vb = static_cast<device ushort*>(L.v_buf);
        for (ulong i = ulong(tid); i < elems; i += 256ul) {
            for (int k = 0; k < a.n_keep; ++k) {
                const int src_i = int(a.path[k]);
                if (src_i == k) continue;
                const long src_slot = (L.ring > 0) ? ((a.pos0 + long(src_i)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(src_i));
                const long dst_slot = (L.ring > 0) ? ((a.pos0 + long(k)) % long(L.ring))
                                                   : (a.pos0 - L.pfx_len + long(k));
                kb[ulong(dst_slot) * elems + i] = kb[ulong(src_slot) * elems + i];
                vb[ulong(dst_slot) * elems + i] = vb[ulong(src_slot) * elems + i];
            }
        }
    }
}
)MSL";

struct MuseKvCompactArgs {
    const MuseKvCompactLayer* layers = nullptr;
    int64_t pos0 = 0;
    int32_t n_layers = 0;
    int32_t n_kv = 0;
    int32_t head_dim = 0;
    int32_t n_keep = 0;
    uint8_t path[16]{};
};
static_assert(sizeof(MuseKvCompactArgs) == 48, "MuseKvCompactArgs size mismatch");

MTL::ComputePipelineState* muse_kv_compact_pipeline() {
    static MTL::ComputePipelineState* const pipe = []() -> MTL::ComputePipelineState* {
        std::string err;
        auto* p = metal_detail::pipeline(
            kMuseTree16LibName, kMuseTree16MslSource, kMuseTree16CompactKernel, err, /*fast_math=*/false);
        if (!p || gpu::metal::max_threads(p) < 256u) {
            return nullptr;
        }
        return p;
    }();
    return pipe;
}

struct MuseKvCompactTableRing {
    enum { kSlots = 8 };
    std::mutex mu;
    void* tbl[kSlots]{};
    size_t cap[kSlots]{};
    int next = 0;
    std::vector<const void*> refs;
    std::vector<gpu::metal::Access> modes;
    std::unordered_map<const void*, size_t> seen;

    ~MuseKvCompactTableRing() {
        bool any = false;
        for (void* p : tbl) {
            if (p) any = true;
        }
        if (any) {
            (void) gpu::device_synchronize();
            for (void* p : tbl) {
                if (p) (void) gpu::free_device(p);
            }
        }
    }

    MuseKvCompactLayer* acquire(int n_layers, void* stream, void*& out_dev_tbl) {
        (void) stream;
        const int slot = next++ & (kSlots - 1);
        const size_t need = size_t(n_layers) * sizeof(MuseKvCompactLayer);
        if (!tbl[slot] || cap[slot] < need) {
            if (tbl[slot]) {
                // Shared singleton ring may be read by another engine stream; drain device before freeing.
                (void) gpu::device_synchronize();
                (void) gpu::free_device(tbl[slot]);
                tbl[slot] = nullptr;
                cap[slot] = 0;
            }
            void* p = nullptr;
            const size_t alloc_b = std::max<size_t>(need, 64u * sizeof(MuseKvCompactLayer));
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess || !p) {
                throw std::runtime_error("muse_kv_compact_all_layers: Metal descriptor table alloc failed");
            }
            tbl[slot] = p;
            cap[slot] = alloc_b;
        }
        out_dev_tbl = tbl[slot];
        refs.clear();
        modes.clear();
        seen.clear();
        seen.reserve(1u + size_t(n_layers) * 4u);
        add_ref(tbl[slot], gpu::metal::Access::R);
        return static_cast<MuseKvCompactLayer*>(gpu::host_view(tbl[slot]));
    }

    void add_ref(const void* ptr, gpu::metal::Access acc) {
        if (!ptr) return;
        auto [it, inserted] = seen.emplace(ptr, refs.size());
        if (inserted) {
            refs.push_back(ptr);
            modes.push_back(acc);
        } else if (acc == gpu::metal::Access::RW || modes[it->second] != acc) {
            modes[it->second] = gpu::metal::Access::RW;
        }
    }
};

MuseKvCompactTableRing& compact_table_ring() {
    static MuseKvCompactTableRing ring;
    return ring;
}

}  // namespace

void muse_kv_compact_all_layers(const MuseKvCompactLayer* layers, int n_layers,
                                int n_kv, int head_dim, int64_t pos0, int n_keep,
                                const PolyCommitPath& path, void* stream) {
    if (!layers || n_layers < 1) {
        throw std::invalid_argument("muse_kv_compact_all_layers: invalid layers or n_layers");
    }
    if (n_keep < 1 || n_keep > 16) {
        throw std::invalid_argument("muse_kv_compact_all_layers: n_keep must be in 1..16");
    }
    if (n_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0) {
        throw std::invalid_argument("muse_kv_compact_all_layers: invalid n_kv or head_dim");
    }
    if (pos0 < 0) {
        throw std::invalid_argument("muse_kv_compact_all_layers: negative pos0");
    }

    int prev = -1;
    bool need_compact = false;
    MuseKvCompactArgs a{};
    a.pos0 = pos0;
    a.n_layers = n_layers;
    a.n_kv = n_kv;
    a.head_dim = head_dim;
    a.n_keep = n_keep;
    for (int k = 0; k < n_keep; ++k) {
        const int idx = static_cast<int>(path.idx[k]);
        if (idx < 0 || idx >= 16 || idx <= prev) {
            throw std::invalid_argument("muse_kv_compact_all_layers: path.idx must be strictly increasing in 0..15");
        }
        if (idx != k) need_compact = true;
        prev = idx;
        a.path[k] = static_cast<uint8_t>(idx);
    }

    for (int il = 0; il < n_layers; ++il) {
        const MuseKvCompactLayer& L = layers[il];
        if (L.kv_mode < 0 || L.kv_mode > 2) {
            throw std::invalid_argument("muse_kv_compact_all_layers: invalid kv_mode");
        }
        if (L.ring < 0 || (L.ring > 0 && L.ring < 16)) {
            throw std::invalid_argument("muse_kv_compact_all_layers: ring must be 0 or >= 16");
        }
        if (L.pfx_len < 0) {
            throw std::invalid_argument("muse_kv_compact_all_layers: negative pfx_len");
        }
        if (L.ring == 0 && L.pfx_len > 0 && pos0 < L.pfx_len) {
            throw std::invalid_argument("muse_kv_compact_all_layers: pos0 < pfx_len on linear layer");
        }
        if (!L.k_buf || !L.v_buf) {
            throw std::invalid_argument("muse_kv_compact_all_layers: null k_buf or v_buf");
        }
        if (L.kv_mode == 1 && (!L.k_scale || !L.v_scale)) {
            throw std::invalid_argument("muse_kv_compact_all_layers: Q8_0 layer missing k_scale or v_scale");
        }
    }

    if (!need_compact) return;

    MTL::ComputePipelineState* pipe = muse_kv_compact_pipeline();
    if (!pipe) {
        throw std::runtime_error("muse_kv_compact_all_layers: failed to compile Metal pipeline");
    }

    auto& ring = compact_table_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    MuseKvCompactLayer* dst = ring.acquire(n_layers, stream, dev_tbl);
    if (!dst) {
        throw std::runtime_error("muse_kv_compact_all_layers: descriptor table has no Metal host_view");
    }
    auto map_p = [](void* ptr) -> void* {
        if (!ptr) return nullptr;
        void* m = nullptr;
        auto rc = gpu::host_device_pointer_raw(&m, ptr);
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
        return m;
    };
    for (int il = 0; il < n_layers; ++il) {
        MuseKvCompactLayer mapped = layers[il];
        mapped.k_buf = map_p(layers[il].k_buf);
        mapped.v_buf = map_p(layers[il].v_buf);
        mapped.k_scale = (layers[il].kv_mode == 1) ? map_p(layers[il].k_scale) : nullptr;
        mapped.v_scale = (layers[il].kv_mode == 1) ? map_p(layers[il].v_scale) : nullptr;
        dst[il] = mapped;
        ring.add_ref(layers[il].k_buf, gpu::metal::Access::RW);
        ring.add_ref(layers[il].v_buf, gpu::metal::Access::RW);
        if (layers[il].kv_mode == 1) {
            ring.add_ref(layers[il].k_scale, gpu::metal::Access::RW);
            ring.add_ref(layers[il].v_scale, gpu::metal::Access::RW);
        }
    }
    a.layers = static_cast<const MuseKvCompactLayer*>(dev_tbl);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t row_b = uint64_t(n_kv) * uint64_t(head_dim) * 2ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::KvCopy,
                                      uint64_t(n_layers) * uint64_t(n_keep) * row_b * 2ULL, 0ULL);
    }

    auto rc = gpu::metal::dispatch(
        static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
        {uint32_t(n_layers), 1u, 1u}, {256u, 1u, 1u}, 0u,
        {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
    if (rc != gpu::kSuccess) {
        throw std::runtime_error(gpu::error_string(rc));
    }
}

}  // namespace strata::poly
